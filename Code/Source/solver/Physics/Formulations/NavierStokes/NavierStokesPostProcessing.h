/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_POSTPROCESSING_H
#define SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_POSTPROCESSING_H

/**
 * @file NavierStokesPostProcessing.h
 * @brief What the Navier-Stokes formulation states besides its residual
 *
 * The energy declarations of the free surfaces and of the external boundary,
 * the residual-work channels (exact additive groups of the installed
 * residual, each its own operator) and the opt-in diagnostic operators (the
 * conservative split and the pressure-row parts).  The module and the BC
 * factories collect the groups while they state the terms and pass them in.
 */

#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Options/NavierStokesOptionRules.h"

#include "FE/Analysis/ConstraintRangeCertificate.h"
#include "FE/Analysis/RowContributionObserver.h"
#include "FE/Core/FEException.h"
#include "FE/Core/LogRecord.h"
#include "FE/Core/Types.h"
#include "FE/Forms/BoundaryConditions.h"
#include "FE/Forms/FormExpr.h"
#include "FE/Forms/IntegrationDomain.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/Geometry/CutQuadrature.h"
#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "FE/LevelSet/EnergyBalanceStepParticipant.h"
#include "FE/LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "FE/Systems/DiagnosticRegistry.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/FormulationBuilder.h"
#include "FE/Systems/FunctionalFormEvaluator.h"
#include "FE/Systems/FunctionalForms.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace svmp {
namespace Physics {
namespace formulations {
namespace navier_stokes {
namespace post {

/// A log record of the formulation: "IncompressibleNavierStokesVMSModule: <message> key=value ...".
[[nodiscard]] inline FE::LogRecord navierStokesLog(std::string message = {}, FE::LogLevel level = FE::LogLevel::INFO)
{
    return FE::LogRecord("IncompressibleNavierStokesVMSModule", std::move(message), level);
}

// ---------------------------------------------------------------------------
// The groups the module and the BC factories collect while they state the terms
// ---------------------------------------------------------------------------

/// The forms of the residual-work channels: exact additive groups of the
/// installed residual.
struct FreeSurfaceResidualWorkForms {
    FE::forms::FormExpr convection;                 // moving control volume + convection
    FE::forms::FormExpr pressure;                   // -p div v
    FE::forms::FormExpr continuity;                 // q div u
    FE::forms::FormExpr nonconservative_body_force; // forcing minus its constant part
    FE::forms::FormExpr weak_boundary_momentum;     // weak velocity Nitsche rows
    FE::forms::FormExpr weak_boundary_continuity;
    FE::forms::FormExpr vms_momentum;               // VMS minus Galerkin
    FE::forms::FormExpr vms_continuity;
    FE::forms::FormExpr vms_pspg_pressure_gradient;
    FE::forms::FormExpr ghost_penalty;              // cut-facet pressure penalty
};

struct FreeSurfaceResidualWorkApplicability {
    bool include_mcv{false};
    bool has_nonconservative_body_force{false};
    bool enable_vms{true};
};

/// The forms of the conservative split, collected where the formulation states
/// them (only when the diagnostic is requested and supported).
struct ConservativeBalanceForms {
    FE::forms::FormExpr pressure;                 // -p div v on the liquid, + p_ext n.v on Gamma
    FE::forms::FormExpr external_pressure;        // p_ext n.v on Gamma
    FE::forms::FormExpr surface_energy;           // gamma P:grad v, Young wall energy
    FE::forms::FormExpr gravitational_potential;  // -rho g.v on the liquid
};

/// Adds a free-surface part to the split (@p balance may be null).
inline void addExteriorPressure(ConservativeBalanceForms* balance, const FE::forms::FormExpr& form)
{
    if (balance != nullptr) {
        balance->pressure = FE::forms::sumOf(balance->pressure, form);
        balance->external_pressure = FE::forms::sumOf(balance->external_pressure, form);
    }
}
inline void addSurfaceEnergy(ConservativeBalanceForms* balance, const FE::forms::FormExpr& form)
{
    if (balance != nullptr) {
        balance->surface_energy = FE::forms::sumOf(balance->surface_energy, form);
    }
}

// ---------------------------------------------------------------------------
// Energy declarations of the free surfaces for the accepted-stage energy ledger:
// the discrete surface, wall (Young) and Ren-E functionals of the unfitted free
// surfaces (kind and coefficients) with their preflight, and the applicability
// of the external boundary energy.
// ---------------------------------------------------------------------------

/// The reference point x_ref of the gravitational energy -rho g.(x - x_ref):
/// the declaration of the records and the declared form both read it.
inline constexpr std::array<FE::Real, 3> kGravitationalReferencePoint{{FE::Real{0.0}, FE::Real{0.0}, FE::Real{0.0}}};

// ---------------------------------------------------------------------------
// The declared free-surface functional group (FE level_set
// AcceptedInterfaceRecords): the record catalogue of its accepted values, with
// its checks and the admissibility of its declarations, the catalogue of its
// accepted contact stages, and the positions of their entries
// ---------------------------------------------------------------------------

/// FE::level_set::FunctionalGroupRecord::values: the table row of the functional-group catalogue, in declared order.
/// The endpoint-difference work group's eight printed entries keep their printed (pre-rename) key names.
struct FreeSurfaceFunctionalChannel {
    enum : std::size_t {
        liquid_volume, liquid_gas_area, wetted_wall_area, contact_measure, liquid_gas_surface_energy,
        young_wall_energy, volume_constraint_potential, total_potential,
        endpoint_liquid_volume_power, endpoint_liquid_gas_area_power, endpoint_wetted_wall_area_power,
        endpoint_liquid_gas_surface_energy_power, endpoint_young_wall_energy_power, endpoint_volume_constraint_power,
        endpoint_total_functional_power,
        active_volume_qpoints, active_volume_liquid_measure, kinetic_energy, gravitational_energy,
        gravitational_potential_power, active_volume_total_energy,
        active_volume_dissipation_qpoints, active_volume_dissipation_liquid_measure, bulk_viscous_dissipation_rate,
        exterior_pressure_surface_qpoints, exterior_pressure_surface_area, exterior_pressure_outward_liquid_flux_rate,
        exterior_pressure_power,
        endpoint_difference_previous_velocity_revision, endpoint_difference_endpoint_velocity_revision,
        endpoint_difference_qpoints, endpoint_difference_liquid_measure,
        endpoint_difference_kinetic_before_on_endpoint_domain, endpoint_difference_kinetic_after,
        endpoint_difference_kinetic_change_on_endpoint_domain, endpoint_difference_step_integrated_inertia_work,
        endpoint_difference_time_discretization_loss, endpoint_difference_kinetic_identity_residual,
        energy_law_kinetic_after_on_sample_domain, energy_law_energy_after, energy_law_energy_before,
        energy_law_remainder, energy_law_pairing_sum_square, energy_law_pairing_difference_square,
        energy_law_identity_left, energy_law_kinetic_transport_input, energy_law_sample_qpoints,
        count
    };
};
/// GroupBoundaryRow::values of a record: the instance row of the functional-group catalogue.
struct FreeSurfaceFunctionalBoundaryChannel {
    enum : std::size_t {
        wall_wetted_area, wall_contact_measure, wall_young_energy, wall_wetted_area_power, wall_young_energy_power,
        count
    };
};
/// AcceptedInterfaceStage::values: the table row of the contact-stage catalogue.
struct FreeSurfaceContactStageChannel {
    enum : std::size_t {
        contact_stage_measure, contact_stage_wetted_wall_measure, contact_stage_line_friction_dissipation,
        contact_stage_wall_slip_dissipation, contact_stage_total_dissipation, count
    };
};
/// GroupBoundaryRow::values of a stage block: the instance row of the contact-stage catalogue.
struct FreeSurfaceContactStageBoundaryChannel {
    enum : std::size_t {
        contact_qpoints, contact_advancing_qpoints, contact_receding_qpoints, contact_stationary_qpoints,
        contact_measure, contact_dynamic_angle_integral, contact_dynamic_cosine_integral,
        contact_speed_integral, contact_speed_squared_integral, contact_constitutive_residual_integral,
        contact_absolute_constitutive_residual_integral, contact_line_friction_dissipation,
        contact_wetted_wall_qpoints, contact_wetted_wall_measure, contact_wall_slip_speed_integral,
        contact_wall_slip_speed_squared_integral, contact_wall_slip_dissipation,
        contact_wall_tangential_velocity_integral, contact_position_integral,
        contact_wall_normal_integral, contact_footprint_direction_integral,
        contact_line_tangent_integral, contact_mean_dynamic_angle_radians, contact_mean_dynamic_cosine,
        contact_mean_speed, contact_mean_constitutive_residual, contact_mean_absolute_constitutive_residual,
        contact_mean_wall_slip_speed, contact_mean_wall_tangential_velocity, contact_mean_position,
        contact_mean_wall_normal, contact_mean_footprint_direction, contact_mean_contact_line_tangent, contact_motion,
        count
    };
};
/// FunctionalGroupDeclaration::coefficients (coefficient_specs order) and GroupBoundaryDeclaration::coefficients
/// (boundary_coefficient_specs order); each enumerator is spelled as its Spec::key.
struct FreeSurfaceFunctionalCoefficient {
    enum : std::size_t {
        surface_tension, volume_multiplier, density, gravitational_acceleration, gravitational_reference_point,
        dynamic_viscosity, external_pressure, count
    };
};
struct FreeSurfaceBoundaryCoefficient {
    enum : std::size_t { equilibrium_contact_angle_radians, mobility, slip_length, dynamic_viscosity, count };
};
/// The point law of a contact stage (Factories::ContactLaw::pointLaw): its coefficients, the group's surface tension
/// then the wall's in FreeSurfaceBoundaryCoefficient order, and its outputs.
struct FreeSurfaceContactLawCoefficient {
    enum : std::size_t { surface_tension, equilibrium_contact_angle_radians, mobility, slip_length, dynamic_viscosity };
};
struct FreeSurfaceContactLawOutput {
    enum : std::uint16_t { constitutive_residual, line_friction_density, slip_dissipation_density, count };
};
/// FunctionalGroupDeclaration::selectors and ::fields, in the order the fill writes them (it writes every entry).
struct FreeSurfaceFunctionalSelector {
    enum : std::size_t { capillary_balance_method, capillary_balance_qualification, count };
};
struct FreeSurfaceFunctionalSlot {
    enum : std::size_t { velocity_field, count };
};
/// The switch word's bits; bit i is RecordCatalogue::switch_names[i].
enum FreeSurfaceFunctionalSwitch : std::uint32_t {
    active_volume_energy_switch = 1u << 0,
    static_conservative_body_force_switch = 1u << 1,
    active_volume_dissipation_switch = 1u << 2,
    external_pressure_power_switch = 1u << 3,
    endpoint_functional_power_switch = 1u << 4
};

/// The functional-group catalogue: the accepted values of one free surface (table row) and of each wall it meets
/// (instance row), the record's checks as ordered calls with their texts, the declaration's coefficient specs,
/// selectors, switches and wall tags.  Each identity row keeps the operand order of the recorder it replaces and agrees
/// within finiteValuesAgree(..., 512); a check against zero reads the constant term +0.0.
[[nodiscard]] inline const std::shared_ptr<const FE::systems::RecordCatalogue>& freeSurfaceFunctionalGroupCatalogue()
{
    using FE::params::Spec;
    using FE::params::ValueType;
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Read = FE::systems::ChannelFactor::Read;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    using free_surface::StageConstrained;
    using free_surface::StageEvaluated;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    static const std::shared_ptr<const FE::systems::RecordCatalogue> catalogue =
        std::make_shared<const FE::systems::RecordCatalogue>(FE::systems::RecordCatalogue{
            .subject = "free-surface functional group",
            .channels = {
                // The record's table row: the eight values, then each optional group in today's producer order.
                {.name = "liquid_volume", .nonnegative = true},
                {.name = "liquid_gas_area", .nonnegative = true},
                {.name = "wetted_wall_area", .nonnegative = true},
                {.name = "contact_measure", .nonnegative = true},
                {.name = "liquid_gas_surface_energy"},
                {.name = "young_wall_energy"},
                {.name = "volume_constraint_potential"},
                {.name = "total_potential"},
                {.name = "endpoint_liquid_volume_power", .presence = kOptional, .step_mean = true},
                {.name = "endpoint_liquid_gas_area_power", .presence = kOptional, .step_mean = true},
                {.name = "endpoint_wetted_wall_area_power", .presence = kOptional},
                {.name = "endpoint_liquid_gas_surface_energy_power", .presence = kOptional},
                {.name = "endpoint_young_wall_energy_power", .presence = kOptional},
                {.name = "endpoint_volume_constraint_power", .presence = kOptional},
                {.name = "endpoint_total_functional_power", .presence = kOptional},
                {.name = "active_volume_qpoints", .presence = kOptional},
                {.name = "active_volume_liquid_measure", .nonnegative = true, .presence = kOptional},
                {.name = "kinetic_energy", .nonnegative = true, .presence = kOptional},
                {.name = "gravitational_energy", .presence = kOptional},
                {.name = "gravitational_potential_power", .presence = kOptional, .step_mean = true},
                {.name = "active_volume_total_energy", .presence = kOptional},
                {.name = "active_volume_dissipation_qpoints", .presence = kOptional},
                {.name = "active_volume_dissipation_liquid_measure", .nonnegative = true, .presence = kOptional},
                {.name = "bulk_viscous_dissipation_rate", .nonnegative = true, .presence = kOptional,
                 .step_mean = true},
                {.name = "exterior_pressure_surface_qpoints", .presence = kOptional},
                {.name = "exterior_pressure_surface_area", .nonnegative = true, .presence = kOptional},
                {.name = "exterior_pressure_outward_liquid_flux_rate", .presence = kOptional, .step_mean = true},
                {.name = "exterior_pressure_power", .presence = kOptional, .step_mean = true},
                {.name = "backward_euler_previous_velocity_revision", .positive = true, .presence = kOptional},
                {.name = "backward_euler_endpoint_velocity_revision", .positive = true, .presence = kOptional},
                {.name = "endpoint_difference_qpoints", .presence = kOptional},
                {.name = "endpoint_difference_liquid_measure", .nonnegative = true, .presence = kOptional},
                {.name = "backward_euler_kinetic_before_on_endpoint_domain", .nonnegative = true,
                 .presence = kOptional},
                {.name = "backward_euler_kinetic_after", .nonnegative = true, .presence = kOptional},
                {.name = "backward_euler_kinetic_change_on_endpoint_domain", .presence = kOptional},
                {.name = "backward_euler_step_integrated_inertia_work", .presence = kOptional},
                {.name = "backward_euler_time_discretization_loss", .presence = kOptional},
                {.name = "backward_euler_kinetic_identity_residual", .presence = kOptional},
                {.name = "energy_law_kinetic_after_on_sample_domain", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_energy_after", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_energy_before", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_remainder", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_pairing_sum_square", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_pairing_difference_square", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_identity_left", .nonnegative = true, .presence = kOptional},
                {.name = "energy_law_kinetic_transport_input", .presence = kOptional},
                {.name = "energy_law_sample_qpoints", .presence = kOptional},
                // A wall's instance row.
                {.name = "{}wall_wetted_area", .nonnegative = true},
                {.name = "{}wall_contact_measure", .nonnegative = true},
                {.name = "{}wall_young_energy"},
                {.name = "{}wall_wetted_area_power", .presence = kOptional, .step_mean = true},
                {.name = "{}wall_young_energy_power", .presence = kOptional, .step_mean = true},
            },
            // The rows of the ordered steps S2-S14 (S1 has none), in step order; check_steps gives each step's count.
            .checks = {
                // S2 (2 rows): each wall, then its Young energy against its declared angle.
                {.rule = Rule::IntegerSum, .operands = {"{}out_of_order"}},
                {.rule = Rule::LinearCombination, .operands = {"{}wall_young_energy"},
                 .terms = {{.factors = {{"{}expected_wall_young_energy"}}}}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "per-wall Young energy is inconsistent"},
                // S3 (8 rows): the declared walls, the totals and the endpoint power's presence.
                {.rule = Rule::IntegerSum, .operands = {"listed_declared_boundary_count", "declared_boundary_count"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "a configured Young wall is absent from the state"},
                {.rule = Rule::SumOverInstances, .operands = {"wetted_wall_area"}, .input = "boundary_rows",
                 .terms = {{.factors = {{"{}wall_wetted_area"}}}}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "total wetted-wall area is inconsistent"},
                {.rule = Rule::SumOverInstances, .operands = {"contact_measure"}, .input = "boundary_rows",
                 .terms = {{.factors = {{"{}wall_contact_measure"}}}}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "total contact measure is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"liquid_gas_surface_energy"},
                 .terms = {{.factors = {{"declared.surface_tension"}, {"liquid_gas_area"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "liquid-gas surface energy is inconsistent"},
                {.rule = Rule::SumOverInstances, .operands = {"young_wall_energy"}, .input = "boundary_rows",
                 .terms = {{.factors = {{"{}wall_young_energy"}}}}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "total Young wall energy is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"volume_constraint_potential"},
                 .terms = {{.factors = {{"declared.volume_multiplier"}, {"liquid_volume"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "volume-constraint potential is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"total_potential"},
                 .terms = {{.factors = {{"liquid_gas_surface_energy"}}}, {.factors = {{"young_wall_energy"}}},
                           {.factors = {{"volume_constraint_potential"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "total potential is inconsistent"},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_liquid_volume_power", "declared.endpoint_functional_power"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint functional-power presence does not match the capillary balance method"},
                // S4 (6 rows): the endpoint functional power, all or none.
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_liquid_gas_area_power", "endpoint_liquid_volume_power"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_wetted_wall_area_power", "endpoint_liquid_volume_power"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_liquid_gas_surface_energy_power", "endpoint_liquid_volume_power"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_young_wall_energy_power", "endpoint_liquid_volume_power"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_volume_constraint_power", "endpoint_liquid_volume_power"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_total_functional_power", "endpoint_liquid_volume_power"}},
                // S5 (2 rows): each wall's endpoint power.
                {.rule = Rule::PresentIff, .operands = {"{}wall_wetted_area_power", "endpoint_liquid_volume_power"}},
                {.rule = Rule::PresentIff, .operands = {"{}wall_young_energy_power", "endpoint_liquid_volume_power"}},
                // S6 (6 rows): the endpoint power's identities and the active-volume energy's presence.
                {.rule = Rule::SumOverInstances, .operands = {"endpoint_wetted_wall_area_power"},
                 .input = "boundary_rows", .terms = {{.factors = {{"{}wall_wetted_area_power"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint wetted-wall area power is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"endpoint_liquid_gas_surface_energy_power"},
                 .terms = {{.factors = {{"declared.surface_tension"}, {"endpoint_liquid_gas_area_power"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint liquid-gas surface-energy power is inconsistent"},
                {.rule = Rule::SumOverInstances, .operands = {"endpoint_young_wall_energy_power"},
                 .input = "boundary_rows", .terms = {{.factors = {{"{}wall_young_energy_power"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint Young wall-energy power is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"endpoint_volume_constraint_power"},
                 .terms = {{.factors = {{"declared.volume_multiplier"}, {"endpoint_liquid_volume_power"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint volume-constraint power is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"endpoint_total_functional_power"},
                 .terms = {{.factors = {{"endpoint_liquid_gas_surface_energy_power"}}},
                           {.factors = {{"endpoint_young_wall_energy_power"}}},
                           {.factors = {{"endpoint_volume_constraint_power"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint total functional power is inconsistent"},
                {.rule = Rule::PresentIff, .operands = {"active_volume_qpoints", "declared.active_volume_energy"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume energy presence does not match the declaration"},
                // S7 (5 rows): the active-volume energy, all or none.
                {.rule = Rule::PresentIff, .operands = {"active_volume_liquid_measure", "active_volume_qpoints"}},
                {.rule = Rule::PresentIff, .operands = {"kinetic_energy", "active_volume_qpoints"}},
                {.rule = Rule::PresentIff, .operands = {"gravitational_energy", "active_volume_qpoints"}},
                {.rule = Rule::PresentIff, .operands = {"gravitational_potential_power", "active_volume_qpoints"}},
                {.rule = Rule::PresentIff, .operands = {"active_volume_total_energy", "active_volume_qpoints"}},
                // S8 (3 rows): its identities and the dissipation's presence.
                {.rule = Rule::LinearCombination, .operands = {"active_volume_liquid_measure"},
                 .terms = {{.factors = {{"liquid_volume"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"active_volume_qpoints", "active_volume_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume energy liquid measure is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"active_volume_total_energy"},
                 .terms = {{.factors = {{"kinetic_energy"}}}, {.factors = {{"gravitational_energy"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume total energy is inconsistent"},
                {.rule = Rule::PresentIff,
                 .operands = {"active_volume_dissipation_qpoints", "declared.active_volume_dissipation"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume dissipation presence does not match the declaration"},
                // S9 (2 rows): the active-volume dissipation, all or none.
                {.rule = Rule::PresentIff,
                 .operands = {"active_volume_dissipation_liquid_measure", "active_volume_dissipation_qpoints"}},
                {.rule = Rule::PresentIff,
                 .operands = {"bulk_viscous_dissipation_rate", "active_volume_dissipation_qpoints"}},
                // S10 (4 rows): its identities and the exterior-pressure power's presence.
                {.rule = Rule::LinearCombination, .operands = {"active_volume_dissipation_liquid_measure"},
                 .terms = {{.factors = {{"liquid_volume"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"active_volume_dissipation_qpoints",
                                               "active_volume_dissipation_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume dissipation liquid measure is inconsistent"},
                {.rule = Rule::IntegerSum, .operands = {"active_volume_dissipation_qpoints", "active_volume_qpoints"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume energy and dissipation quadrature coverage differ",
                 .when = "declared.active_volume_energy"},
                {.rule = Rule::LinearCombination, .operands = {"active_volume_dissipation_liquid_measure"},
                 .terms = {{.factors = {{"active_volume_liquid_measure"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"active_volume_dissipation_qpoints", "active_volume_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume energy/dissipation liquid measure is inconsistent",
                 .when = "declared.active_volume_energy"},
                {.rule = Rule::PresentIff,
                 .operands = {"exterior_pressure_surface_qpoints", "declared.external_pressure_power"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "exterior-pressure power presence does not match the declaration"},
                // S11 (3 rows): the exterior-pressure power, all or none.
                {.rule = Rule::PresentIff,
                 .operands = {"exterior_pressure_surface_area", "exterior_pressure_surface_qpoints"}},
                {.rule = Rule::PresentIff,
                 .operands = {"exterior_pressure_outward_liquid_flux_rate", "exterior_pressure_surface_qpoints"}},
                {.rule = Rule::PresentIff,
                 .operands = {"exterior_pressure_power", "exterior_pressure_surface_qpoints"}},
                // S12 (3 rows): its identities and the endpoint-difference work's declaration.
                {.rule = Rule::LinearCombination, .operands = {"exterior_pressure_surface_area"},
                 .terms = {{.factors = {{"liquid_gas_area"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"exterior_pressure_surface_qpoints",
                                               "exterior_pressure_surface_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "exterior-pressure surface measure is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"exterior_pressure_power"},
                 .terms = {{.factors = {{"declared.external_pressure"},
                                        {"exterior_pressure_outward_liquid_flux_rate"}}}},
                 .signs = {-1}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "exterior-pressure power identity is inconsistent"},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_previous_velocity_revision", "declared.active_volume_energy"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler kinetic work requires a declared active-volume energy",
                 .when_not = "declared.active_volume_energy"},
                // S13 (10 rows): the endpoint-difference work's coverage, then all or none.
                {.rule = Rule::IntegerSum, .operands = {"endpoint_difference_qpoints", "active_volume_qpoints"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_endpoint_velocity_revision",
                              "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_difference_qpoints", "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"endpoint_difference_liquid_measure", "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_kinetic_before_on_endpoint_domain",
                              "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_kinetic_after", "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_kinetic_change_on_endpoint_domain",
                              "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_step_integrated_inertia_work",
                              "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_time_discretization_loss", "backward_euler_previous_velocity_revision"}},
                {.rule = Rule::PresentIff,
                 .operands = {"backward_euler_kinetic_identity_residual", "backward_euler_previous_velocity_revision"}},
                // The energy law's kinetic terms, on a step of nonzero length.
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_kinetic_after_on_sample_domain", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_energy_after", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_energy_before", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_remainder", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_pairing_sum_square", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_pairing_difference_square", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_identity_left", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_kinetic_transport_input", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                {.rule = Rule::PresentIff,
                 .operands = {"energy_law_sample_qpoints", "backward_euler_previous_velocity_revision"},
                 .when = "step_length"},
                // S14 (9 rows): its identities, and on a zero-duration step its baseline.
                {.rule = Rule::LinearCombination, .operands = {"endpoint_difference_liquid_measure"},
                 .terms = {{.factors = {{"liquid_volume"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"endpoint_difference_qpoints", "endpoint_difference_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler kinetic-work liquid measure is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"endpoint_difference_liquid_measure"},
                 .terms = {{.factors = {{"active_volume_liquid_measure"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"endpoint_difference_qpoints", "active_volume_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler and stored-energy liquid measures is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"backward_euler_kinetic_after"},
                 .terms = {{.factors = {{"kinetic_energy"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"endpoint_difference_qpoints", "active_volume_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler endpoint kinetic energy is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"backward_euler_kinetic_change_on_endpoint_domain"},
                 .terms = {{.factors = {{"energy_law_kinetic_after_on_sample_domain"}}},
                           {.factors = {{"backward_euler_kinetic_before_on_endpoint_domain"}}}},
                 .signs = {1, -1}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler endpoint-domain kinetic-energy change is inconsistent",
                 .when = "step_length"},
                // The law's identity: two sums of nonnegative values, P + E_before against the halves, E_after, D.
                {.rule = Rule::LinearCombination, .operands = {"energy_law_identity_left"},
                 .terms = {{.factors = {{"energy_law_pairing_difference_square"}}},
                           {.factors = {{"energy_law_energy_after"}}}, {.factors = {{"energy_law_remainder"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"energy_law_sample_qpoints", "energy_law_sample_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler kinetic identity is inconsistent",
                 .when = "step_length"},
                {.rule = Rule::IntegerSum,
                 .operands = {"backward_euler_previous_velocity_revision", "backward_euler_endpoint_velocity_revision"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "zero-duration kinetic baseline endpoint revisions differ",
                 .when_not = "step_length"},
                {.rule = Rule::LinearCombination, .operands = {"backward_euler_kinetic_before_on_endpoint_domain"},
                 .terms = {{.factors = {{"backward_euler_kinetic_after"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"endpoint_difference_qpoints", "endpoint_difference_qpoints"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "zero-duration kinetic baseline is inconsistent",
                 .when_not = "step_length"},
                {.rule = Rule::LinearCombination, .operands = {"backward_euler_step_integrated_inertia_work"},
                 .terms = {{.scale = 0.0}}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "zero-duration inertia work is inconsistent",
                 .when_not = "step_length"},
                {.rule = Rule::LinearCombination, .operands = {"backward_euler_time_discretization_loss"},
                 .terms = {{.scale = 0.0}}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "zero-duration time-discretization loss is inconsistent",
                 .when_not = "step_length"},
            },
            // The declaration's coefficients, selectors, switches, walls and field slot.
            .coefficient_specs = {
                Spec{.key = "surface_tension", .type = ValueType::Real, .lower_bound = 0.0, .require_finite = true},
                Spec{.key = "volume_multiplier", .type = ValueType::Real, .require_finite = true},
                Spec{.key = "density", .type = ValueType::Real, .required = false},
                Spec{.key = "gravitational_acceleration", .type = ValueType::Vec3, .required = false},
                Spec{.key = "gravitational_reference_point", .type = ValueType::Vec3, .required = false},
                Spec{.key = "dynamic_viscosity", .type = ValueType::Real, .required = false},
                Spec{.key = "external_pressure", .type = ValueType::Real, .required = false},
            },
            .coefficient_conditions = {
                {.key = "density",
                 .when = active_volume_energy_switch,
                 .spec = Spec{.key = "density", .type = ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                              .require_finite = true}},
                {.key = "density", .when = 0u, .spec = std::nullopt},
                {.key = "gravitational_acceleration",
                 .when = active_volume_energy_switch,
                 .spec = Spec{.key = "gravitational_acceleration", .type = ValueType::Vec3, .require_finite = true}},
                {.key = "gravitational_acceleration", .when = 0u, .spec = std::nullopt},
                {.key = "gravitational_reference_point",
                 .when = active_volume_energy_switch,
                 .spec = Spec{.key = "gravitational_reference_point", .type = ValueType::Vec3, .require_finite = true}},
                {.key = "gravitational_reference_point", .when = 0u, .spec = std::nullopt},
                {.key = "dynamic_viscosity",
                 .when = active_volume_dissipation_switch,
                 .spec = Spec{.key = "dynamic_viscosity", .type = ValueType::Real, .lower_bound = 0.0,
                              .lower_bound_open = true, .require_finite = true}},
                {.key = "dynamic_viscosity", .when = 0u, .spec = std::nullopt},
                {.key = "external_pressure",
                 .when = external_pressure_power_switch,
                 .spec = Spec{.key = "external_pressure", .type = ValueType::Real, .require_finite = true}},
                {.key = "external_pressure", .when = 0u, .spec = std::nullopt},
            },
            .boundary_coefficient_specs = {
                Spec{.key = "equilibrium_contact_angle_radians", .type = ValueType::Real, .lower_bound = 0.0,
                     .upper_bound = FE::Real{3.141592653589793238462643383279502884}, .lower_bound_open = true,
                     .upper_bound_open = true, .require_finite = true},
                Spec{.key = "mobility", .type = ValueType::Real, .required = false,
                     .default_value = FE::params::Value{FE::Real{0.0}}},
                Spec{.key = "slip_length", .type = ValueType::Real, .required = false,
                     .default_value = FE::params::Value{FE::Real{0.0}}},
                Spec{.key = "dynamic_viscosity", .type = ValueType::Real, .required = false,
                     .default_value = FE::params::Value{FE::Real{0.0}}},
            },
            .boundary_coefficient_conditions = {
                {.key = "mobility",
                 .when = StageConstrained,
                 .spec = Spec{.key = "mobility", .type = ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                              .require_finite = true}},
                {.key = "mobility", .when = 0u, .spec = std::nullopt},
                {.key = "slip_length",
                 .when = StageEvaluated,
                 .spec = Spec{.key = "slip_length", .type = ValueType::Real, .lower_bound = 0.0,
                              .lower_bound_open = true, .require_finite = true}},
                {.key = "slip_length", .when = 0u, .spec = std::nullopt},
                {.key = "dynamic_viscosity",
                 .when = StageEvaluated,
                 .spec = Spec{.key = "dynamic_viscosity", .type = ValueType::Real, .lower_bound = 0.0,
                              .lower_bound_open = true, .require_finite = true}},
                {.key = "dynamic_viscosity", .when = 0u, .spec = std::nullopt},
            },
            .admissible_boundary_tags = {0u, StageEvaluated, StageEvaluated | StageConstrained},
            .selectors = {{.name = "capillary_balance_method", .value = 2u},
                          {.name = "capillary_balance_qualification", .value = 3u}},
            .admissible_selections = {
                {{.name = "capillary_balance_method", .value = 0u},
                 {.name = "capillary_balance_qualification", .value = 0u}},
                {{.name = "capillary_balance_method",
                  .value = static_cast<std::uint32_t>(
                      free_surface::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity)},
                 {.name = "capillary_balance_qualification",
                  .value = static_cast<std::uint32_t>(
                      free_surface::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)}},
            },
            .switch_dependencies = {{static_conservative_body_force_switch, active_volume_energy_switch}},
            .selector_dependencies = {{endpoint_functional_power_switch, "capillary_balance_method"}},
            .single_owner_switches = active_volume_energy_switch | active_volume_dissipation_switch,
            .slot_needs = {{.slot = "velocity_field",
                            .switches = active_volume_energy_switch | active_volume_dissipation_switch |
                                        external_pressure_power_switch | endpoint_functional_power_switch,
                            .boundary_tags = StageEvaluated}},
            // S1-S14: each step's flags, its row count in checks and its text.
            .check_steps = {
                // S1: the record's values.
                {.flags = {"liquid_volume", "liquid_gas_area", "wetted_wall_area", "contact_measure",
                           "liquid_gas_surface_energy", "young_wall_energy", "volume_constraint_potential",
                           "total_potential"},
                 .rows = 0u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "state contains a non-finite value or a negative measure"},
                // S2: each wall.
                {.flags = {"{}wall_wetted_area", "{}wall_contact_measure", "{}wall_young_energy"},
                 .rows = 2u,
                 .instances = "boundary_rows",
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "wall states must be finite, nonnegative in measure, unique, and sorted by marker"},
                // S3: the declared walls, the totals and the endpoint power's presence.
                {.rows = 8u},
                // S4: the endpoint functional power.
                {.flags = {"endpoint_liquid_volume_power", "endpoint_liquid_gas_area_power",
                           "endpoint_wetted_wall_area_power", "endpoint_liquid_gas_surface_energy_power",
                           "endpoint_young_wall_energy_power", "endpoint_volume_constraint_power",
                           "endpoint_total_functional_power"},
                 .rows = 6u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint functional power is inconsistent or non-finite"},
                // S5: each wall's endpoint power.
                {.flags = {"{}wall_wetted_area_power", "{}wall_young_energy_power"},
                 .rows = 2u,
                 .instances = "boundary_rows",
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "endpoint wall-functional power is inconsistent or non-finite"},
                // S6: the endpoint power's identities and the active-volume energy's presence.
                {.rows = 6u},
                // S7: the active-volume energy.
                {.flags = {"active_volume_liquid_measure", "kinetic_energy", "gravitational_energy",
                           "gravitational_potential_power", "active_volume_total_energy"},
                 .rows = 5u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume energy does not match its declaration or geometry revision"},
                // S8: its identities and the dissipation's presence.
                {.rows = 3u},
                // S9: the active-volume dissipation.
                {.flags = {"active_volume_dissipation_liquid_measure", "bulk_viscous_dissipation_rate"},
                 .rows = 2u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "active-volume dissipation does not match its declaration or geometry revision"},
                // S10: its identities and the exterior-pressure power's presence.
                {.rows = 4u},
                // S11: the exterior-pressure power.
                {.flags = {"exterior_pressure_surface_area", "exterior_pressure_outward_liquid_flux_rate",
                           "exterior_pressure_power"},
                 .rows = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "exterior-pressure power does not match its declaration or geometry revision"},
                // S12: its identities and the endpoint-difference work's declaration.
                {.rows = 3u},
                // S13: the endpoint-difference work.
                {.flags = {"backward_euler_previous_velocity_revision", "backward_euler_endpoint_velocity_revision",
                           "endpoint_difference_liquid_measure", "backward_euler_kinetic_before_on_endpoint_domain",
                           "backward_euler_kinetic_after", "backward_euler_kinetic_change_on_endpoint_domain",
                           "backward_euler_step_integrated_inertia_work", "backward_euler_time_discretization_loss",
                           "backward_euler_kinetic_identity_residual", "energy_law_kinetic_after_on_sample_domain",
                           "energy_law_energy_after", "energy_law_energy_before", "energy_law_remainder",
                           "energy_law_pairing_sum_square", "energy_law_pairing_difference_square",
                           "energy_law_identity_left", "energy_law_kinetic_transport_input"},
                 .rows = 19u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "backward-Euler kinetic work does not match its declaration or contains an invalid value"},
                // S14: its identities, and on a zero-duration step its baseline.
                {.rows = 9u},
            },
            .switch_names = {"active_volume_energy", "static_conservative_body_force_complete",
                             "active_volume_dissipation", "external_pressure_power", "endpoint_functional_power"},
            .tag_names = {"stage_evaluated", "stage_constrained"},
            .stage_boundary_tags = StageEvaluated,
            .instance_group = "walls",
            // The Young energy each wall's declared angle gives it: -((gamma * cos(theta)) * A), exactly +0.0 on a
            // wall without a declared angle.
            .check_derives = {
                {.name = "{}expected_wall_young_energy",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"declared.surface_tension"},
                                                     {"{}declared.equilibrium_contact_angle_radians", Read::Cosine},
                                                     {"{}wall_wetted_area"}}}},
                              .signs = {-1},
                              .when = "{}declared.equilibrium_contact_angle_radians"}},
            },
        });
    return catalogue;
}

/// The contact-stage catalogue: one accepted contact stage of a free surface (table row) and each contact wall
/// (instance row), with the stage's checks as ordered calls; the walls' declared coefficients and tags are the
/// functional group's.  The integral bounds agree within (1024 * epsilon) * max(1, scale), each identity within
/// finiteValuesAgree(..., 512).
[[nodiscard]] inline const std::shared_ptr<const FE::systems::RecordCatalogue>& freeSurfaceContactStageCatalogue()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Read = FE::systems::ChannelFactor::Read;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    static const std::shared_ptr<const FE::systems::RecordCatalogue> catalogue =
        std::make_shared<const FE::systems::RecordCatalogue>(FE::systems::RecordCatalogue{
            .subject = "free-surface contact stage",
            .channels = {
                // The stage's table row.
                {.name = "contact_stage_measure", .nonnegative = true},
                {.name = "contact_stage_wetted_wall_measure", .nonnegative = true},
                {.name = "contact_stage_line_friction_dissipation", .nonnegative = true, .step_mean = true},
                {.name = "contact_stage_wall_slip_dissipation", .nonnegative = true, .step_mean = true},
                {.name = "contact_stage_total_dissipation", .nonnegative = true},
                // A contact wall's instance row: counts, integrals, then means.
                {.name = "{}contact_qpoints"},
                {.name = "{}contact_advancing_qpoints"},
                {.name = "{}contact_receding_qpoints"},
                {.name = "{}contact_stationary_qpoints"},
                {.name = "{}contact_measure", .nonnegative = true},
                {.name = "{}contact_dynamic_angle_integral"},
                {.name = "{}contact_dynamic_cosine_integral"},
                {.name = "{}contact_speed_integral"},
                {.name = "{}contact_speed_squared_integral", .nonnegative = true},
                {.name = "{}contact_constitutive_residual_integral"},
                {.name = "{}contact_absolute_constitutive_residual_integral", .nonnegative = true},
                {.name = "{}contact_line_friction_dissipation", .nonnegative = true},
                {.name = "{}contact_wetted_wall_qpoints"},
                {.name = "{}contact_wetted_wall_measure", .nonnegative = true},
                {.name = "{}contact_wall_slip_speed_integral", .nonnegative = true},
                {.name = "{}contact_wall_slip_speed_squared_integral", .nonnegative = true},
                {.name = "{}contact_wall_slip_dissipation", .nonnegative = true},
                {.name = "{}contact_wall_tangential_velocity_integral", .components = 3u},
                {.name = "{}contact_position_integral", .components = 3u},
                {.name = "{}contact_wall_normal_integral", .components = 3u},
                {.name = "{}contact_footprint_direction_integral", .components = 3u},
                {.name = "{}contact_line_tangent_integral", .components = 3u},
                {.name = "{}contact_mean_dynamic_angle_radians", .presence = kOptional},
                {.name = "{}contact_mean_dynamic_cosine", .presence = kOptional},
                {.name = "{}contact_mean_speed", .presence = kOptional},
                {.name = "{}contact_mean_constitutive_residual", .presence = kOptional},
                {.name = "{}contact_mean_absolute_constitutive_residual", .presence = kOptional},
                {.name = "{}contact_mean_wall_slip_speed", .presence = kOptional},
                {.name = "{}contact_mean_wall_tangential_velocity", .components = 3u},
                {.name = "{}contact_mean_position", .components = 3u},
                {.name = "{}contact_mean_wall_normal", .components = 3u},
                {.name = "{}contact_mean_footprint_direction", .components = 3u},
                {.name = "{}contact_mean_contact_line_tangent", .components = 3u},
                {.name = "{}contact_motion"},
            },
            // The rows of the ordered steps T1-T3, in step order; check_steps gives each step's count.
            .checks = {
                // T1 (1 row): the stage's walls against the declared contact walls.
                {.rule = Rule::IntegerSum, .operands = {"boundary_row_count", "declared_boundary_count"}},
                // T2 (39 rows): each wall.  Order and point counts.
                {.rule = Rule::IntegerSum, .operands = {"{}out_of_order"}},
                {.rule = Rule::IntegerSum,
                 .operands = {"{}contact_qpoints", "{}contact_advancing_qpoints", "{}contact_receding_qpoints",
                              "{}contact_stationary_qpoints"}},
                {.rule = Rule::PresentIffPositive, .operands = {"{}contact_qpoints"},
                 .terms = {{.factors = {{"{}contact_measure"}}}}},
                {.rule = Rule::PresentIffPositive, .operands = {"{}contact_wetted_wall_qpoints"},
                 .terms = {{.factors = {{"{}contact_wetted_wall_measure"}}}}},
                // The integral bounds: the angle in [0, pi] and the cosine in [-1, 1] per unit measure, the three
                // frames, the speed and wall-slip moments and the constitutive residual's magnitude.
                {.rule = Rule::RangePerMeasure, .operands = {"{}contact_dynamic_angle_integral", "{}contact_measure"},
                 .terms = {{.scale = 0.0}, {.scale = FE::Real{3.141592653589793238462643383279502884}}},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::RangePerMeasure, .operands = {"{}contact_dynamic_cosine_integral", "{}contact_measure"},
                 .terms = {{.scale = -1.0}, {.scale = 1.0}}, .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::UnitVectorPerMeasure,
                 .operands = {"{}contact_wall_normal_integral", "{}contact_measure"},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::UnitVectorPerMeasure,
                 .operands = {"{}contact_footprint_direction_integral", "{}contact_measure"},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::UnitVectorPerMeasure,
                 .operands = {"{}contact_line_tangent_integral", "{}contact_measure"},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::BoundedDifference,
                 .terms = {{.factors = {{"{}contact_speed_squared_integral"}, {"{}contact_measure"}}},
                           {.factors = {{"{}contact_speed_integral"}, {"{}contact_speed_integral"}}},
                           {.factors = {{"{}contact_speed_squared_integral"}, {"{}contact_measure"}}, .absolute = true},
                           {.factors = {{"{}contact_speed_integral"}, {"{}contact_speed_integral"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}contact_constitutive_residual_integral"}}, .absolute = true},
                           {.factors = {{"{}contact_absolute_constitutive_residual_integral"}}}},
                 .tolerance = {Tolerance::MomentBound, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::BoundedDifference,
                 .terms = {{.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_slip_speed_integral"},
                                        {"{}contact_wall_slip_speed_integral"}}},
                           {.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_slip_speed_integral"},
                                        {"{}contact_wall_slip_speed_integral"}}},
                           {.factors = {{"{}contact_wall_tangential_velocity_integral", Read::Norm},
                                        {"{}contact_wall_tangential_velocity_integral", Read::Norm}}}},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                {.rule = Rule::BoundedDifference,
                 .terms = {{.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_tangential_velocity_integral", Read::Norm},
                                        {"{}contact_wall_tangential_velocity_integral", Read::Norm}}},
                           {.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_slip_speed_integral"},
                                        {"{}contact_wall_slip_speed_integral"}}},
                           {.factors = {{"{}contact_wall_tangential_velocity_integral", Read::Norm},
                                        {"{}contact_wall_tangential_velocity_integral", Read::Norm}}}},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage integral bounds are inconsistent"},
                // The law's three identities.
                {.rule = Rule::LinearCombination, .operands = {"{}contact_constitutive_residual_integral"},
                 .terms = {{.factors = {{"{}line_friction_residual"}}},
                           {.factors = {{"declared.surface_tension"}, {"{}cosine_deficit"}}}},
                 .signs = {1, -1}, .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage law residual integral is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_line_friction_dissipation"},
                 .terms = {{.factors = {{"{}expected_line_friction_dissipation"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage line-friction dissipation identity is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_wall_slip_dissipation"},
                 .terms = {{.factors = {{"{}declared.dynamic_viscosity"},
                                        {"{}contact_wall_slip_speed_squared_integral"}},
                            .divisors = {{"{}declared.slip_length"}},
                            .leading_factors = 1u}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage wall-slip dissipation identity is inconsistent"},
                // The scalar means: present exactly on a wall with measure, each the integral per unit measure.
                {.rule = Rule::PresentIffPositive,
                 .operands = {"{}contact_mean_dynamic_angle_radians", "{}contact_measure"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage mean presence does not match its measure"},
                {.rule = Rule::PresentIffPositive, .operands = {"{}contact_mean_dynamic_cosine", "{}contact_measure"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage mean presence does not match its measure"},
                {.rule = Rule::PresentIffPositive, .operands = {"{}contact_mean_speed", "{}contact_measure"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage mean presence does not match its measure"},
                {.rule = Rule::PresentIffPositive,
                 .operands = {"{}contact_mean_constitutive_residual", "{}contact_measure"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage mean presence does not match its measure"},
                {.rule = Rule::PresentIffPositive,
                 .operands = {"{}contact_mean_absolute_constitutive_residual", "{}contact_measure"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage mean presence does not match its measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_dynamic_angle_radians"},
                 .terms = {{.factors = {{"{}contact_dynamic_angle_integral"}, {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean dynamic contact angle is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_dynamic_cosine"},
                 .terms = {{.factors = {{"{}contact_dynamic_cosine_integral"}, {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean dynamic contact cosine is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_speed"},
                 .terms = {{.factors = {{"{}contact_speed_integral"}, {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean contact speed is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_constitutive_residual"},
                 .terms = {{.factors = {{"{}contact_constitutive_residual_integral"}, {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean contact constitutive residual is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_absolute_constitutive_residual"},
                 .terms = {{.factors = {{"{}contact_absolute_constitutive_residual_integral"},
                                        {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean absolute contact constitutive residual is inconsistent"},
                // The vector means, component by component (k outer), on a wall with measure; zero without it.
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_position"},
                 .terms = {{.factors = {{"{}contact_position_integral", Read::Component},
                                        {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean contact position is inconsistent",
                 .when = "{}contact_measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_wall_normal"},
                 .terms = {{.factors = {{"{}contact_wall_normal_integral", Read::Component},
                                        {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean contact wall frame is inconsistent",
                 .when = "{}contact_measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_footprint_direction"},
                 .terms = {{.factors = {{"{}contact_footprint_direction_integral", Read::Component},
                                        {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean contact footprint frame is inconsistent",
                 .when = "{}contact_measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_contact_line_tangent"},
                 .terms = {{.factors = {{"{}contact_line_tangent_integral", Read::Component},
                                        {"{}inverse_contact_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean oriented contact-line tangent is inconsistent",
                 .when = "{}contact_measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_position"}, .terms = {{.scale = 0.0}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "absent contact position is inconsistent",
                 .when_not = "{}contact_measure", .separate_run = true},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_wall_normal"}, .terms = {{.scale = 0.0}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "absent contact wall frame is inconsistent",
                 .when_not = "{}contact_measure", .separate_run = true},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_footprint_direction"},
                 .terms = {{.scale = 0.0}}, .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "absent contact footprint frame is inconsistent",
                 .when_not = "{}contact_measure", .separate_run = true},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_contact_line_tangent"},
                 .terms = {{.scale = 0.0}}, .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "absent oriented contact-line tangent is inconsistent",
                 .when_not = "{}contact_measure", .separate_run = true},
                // The wall-slip means, on a wall with sharp wetted-wall measure.
                {.rule = Rule::PresentIffPositive,
                 .operands = {"{}contact_mean_wall_slip_speed", "{}contact_wetted_wall_measure"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage wall-slip mean presence does not match its sharp wetted-wall measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_wall_slip_speed"},
                 .terms = {{.factors = {{"{}contact_wall_slip_speed_integral"}, {"{}inverse_wetted_wall_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean wall-slip speed is inconsistent",
                 .when = "{}contact_wetted_wall_measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_wall_tangential_velocity"},
                 .terms = {{.factors = {{"{}contact_wall_tangential_velocity_integral", Read::Component},
                                        {"{}inverse_wetted_wall_measure"}}}},
                 .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "mean wall-tangential velocity is inconsistent",
                 .when = "{}contact_wetted_wall_measure"},
                {.rule = Rule::LinearCombination, .operands = {"{}contact_mean_wall_tangential_velocity"},
                 .terms = {{.scale = 0.0}}, .tolerance = {Tolerance::Agree, 512.0}, .components = 3u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "absent wall-tangential velocity is inconsistent",
                 .when_not = "{}contact_wetted_wall_measure", .separate_run = true},
                // The motion label.
                {.rule = Rule::SignCensusLabel,
                 .operands = {"{}contact_motion", "{}contact_measure", "{}contact_advancing_qpoints",
                              "{}contact_receding_qpoints"},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage motion label is inconsistent"},
                // T3 (5 rows): the stage's totals are the sums of its walls.
                {.rule = Rule::SumOverInstances, .operands = {"contact_stage_measure"}, .input = "boundary_rows",
                 .terms = {{.factors = {{"{}contact_measure"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"boundary_row_count", "boundary_row_count"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage total measure is inconsistent"},
                {.rule = Rule::SumOverInstances, .operands = {"contact_stage_line_friction_dissipation"},
                 .input = "boundary_rows", .terms = {{.factors = {{"{}contact_line_friction_dissipation"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"boundary_row_count", "boundary_row_count"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage line-friction dissipation is inconsistent"},
                {.rule = Rule::SumOverInstances, .operands = {"contact_stage_wetted_wall_measure"},
                 .input = "boundary_rows", .terms = {{.factors = {{"{}contact_wetted_wall_measure"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"boundary_row_count", "boundary_row_count"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage sharp wetted-wall measure is inconsistent"},
                {.rule = Rule::SumOverInstances, .operands = {"contact_stage_wall_slip_dissipation"},
                 .input = "boundary_rows", .terms = {{.factors = {{"{}contact_wall_slip_dissipation"}}}},
                 .tolerance = {.kind = Tolerance::Summation,
                               .term_counts = {"boundary_row_count", "boundary_row_count"}},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage wall-slip dissipation is inconsistent"},
                {.rule = Rule::LinearCombination, .operands = {"contact_stage_total_dissipation"},
                 .terms = {{.factors = {{"contact_stage_line_friction_dissipation"}}},
                           {.factors = {{"contact_stage_wall_slip_dissipation"}}}},
                 .tolerance = {Tolerance::Agree, 512.0},
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage total contact and wall dissipation is inconsistent"},
            },
            // T1-T3: each step's flags, its row count in checks and its text.
            .check_steps = {
                // T1: the stage's totals and its walls against the declared contact walls.
                {.flags = {"contact_stage_measure", "contact_stage_wetted_wall_measure",
                           "contact_stage_line_friction_dissipation", "contact_stage_wall_slip_dissipation",
                           "contact_stage_total_dissipation"},
                 .rows = 1u,
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage coefficients do not match the declaration"},
                // T2: each wall.
                {.flags = {"{}contact_measure", "{}contact_dynamic_angle_integral", "{}contact_dynamic_cosine_integral",
                           "{}contact_speed_integral", "{}contact_speed_squared_integral",
                           "{}contact_constitutive_residual_integral",
                           "{}contact_absolute_constitutive_residual_integral", "{}contact_line_friction_dissipation",
                           "{}contact_wetted_wall_measure", "{}contact_wall_slip_speed_integral",
                           "{}contact_wall_slip_speed_squared_integral", "{}contact_wall_slip_dissipation",
                           "{}contact_wall_tangential_velocity_integral", "{}contact_position_integral",
                           "{}contact_wall_normal_integral", "{}contact_footprint_direction_integral",
                           "{}contact_line_tangent_integral"},
                 .rows = 39u,
                 .instances = "boundary_rows",
                 .failure = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                            "contact-stage wall state is inconsistent or non-finite"},
                // T3: the stage's totals are the sums of its walls.
                {.rows = 5u},
            },
            .instance_group = "contact_walls",
            // The derives the wall's identities read: cos(theta) A - int cos theta_d; the line-friction residual
            // int s / M and dissipation int s^2 / M of a constrained wall (exactly +0.0 otherwise); 1 / A and 1 / A_w.
            .check_derives = {
                {.name = "{}cosine_deficit",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}declared.equilibrium_contact_angle_radians", Read::Cosine},
                                                     {"{}contact_measure"}}},
                                        {.factors = {{"{}contact_dynamic_cosine_integral"}}}},
                              .signs = {1, -1}}},
                {.name = "{}line_friction_residual",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}contact_speed_integral"}},
                                         .divisors = {{"{}declared.mobility"}}}},
                              .when = "{}declared.stage_constrained"}},
                {.name = "{}expected_line_friction_dissipation",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}contact_speed_squared_integral"}},
                                         .divisors = {{"{}declared.mobility"}}}},
                              .when = "{}declared.stage_constrained"}},
                {.name = "{}inverse_contact_measure",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.divisors = {{"{}contact_measure"}}}},
                              .when = "{}contact_measure"}},
                {.name = "{}inverse_wetted_wall_measure",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.divisors = {{"{}contact_wetted_wall_measure"}}}},
                              .when = "{}contact_wetted_wall_measure"}},
            },
        });
    return catalogue;
}

/// How a contact stage is evaluated (FE::level_set::evaluateAcceptedInterfaceStages): the velocity samples of each
/// contact wall under the point law, as the contact-stage catalogue's wall channels; the wall's checks (a flag or a
/// row without its own text: invalid additive data; the two wall-slip measure bounds, failing when
/// s2 A - m < -((1024 eps) max(1, s2 A, s1 s1))); the line friction int s^2 / M of a constrained wall (exactly +0.0
/// otherwise) and the wall slip (mu / l) int |u_t|^2, both replacing their sampled integrals; the stage's totals, each
/// summed from +0.0 in wall order, and their finiteness; the declared wall-slip functional in place of the wall slip.
[[nodiscard]] inline const std::shared_ptr<const FE::level_set::InterfaceStageData>& freeSurfaceContactStageEvaluation()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Read = FE::systems::ChannelFactor::Read;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    using Q = FE::interfaces::SnapshotFrameQuantity;
    using K = FE::interfaces::SampleMomentKind;
    using FE::interfaces::frameQuantity;
    using FE::interfaces::lawOutput;
    constexpr auto subset = FE::interfaces::SnapshotFrameKind::BoundarySubset;
    constexpr auto exterior = FE::interfaces::SnapshotFrameKind::ExteriorBoundary;
    using Output = FreeSurfaceContactLawOutput;
    static const std::shared_ptr<const FE::level_set::InterfaceStageData> data =
        std::make_shared<const FE::level_set::InterfaceStageData>(FE::level_set::InterfaceStageData{
            .field_slot = "velocity_field",
            .law_group_coefficients = {FreeSurfaceFunctionalCoefficient::surface_tension},
            .law_output_count = Output::count,
            .moments = {
                {{subset, frameQuantity(Q::InteriorAngle), K::Integral},
                 "{}contact_dynamic_angle_integral", "{}contact_mean_dynamic_angle_radians"},
                {{subset, frameQuantity(Q::InteriorCosine), K::Integral},
                 "{}contact_dynamic_cosine_integral", "{}contact_mean_dynamic_cosine"},
                {{subset, frameQuantity(Q::ConormalComponent), K::Integral}, "{}contact_speed_integral",
                 "{}contact_mean_speed"},
                {{subset, frameQuantity(Q::ConormalComponent), K::SquaredNorm}, "{}contact_speed_squared_integral", ""},
                {{subset, lawOutput(Output::constitutive_residual), K::Integral},
                 "{}contact_constitutive_residual_integral", "{}contact_mean_constitutive_residual"},
                {{subset, lawOutput(Output::constitutive_residual), K::AbsoluteIntegral},
                 "{}contact_absolute_constitutive_residual_integral", "{}contact_mean_absolute_constitutive_residual"},
                {{subset, lawOutput(Output::line_friction_density), K::Integral},
                 "{}contact_line_friction_dissipation", ""},
                {{subset, frameQuantity(Q::Point), K::Integral}, "{}contact_position_integral",
                 "{}contact_mean_position"},
                {{subset, frameQuantity(Q::BoundaryNormal), K::Integral}, "{}contact_wall_normal_integral",
                 "{}contact_mean_wall_normal"},
                {{subset, frameQuantity(Q::Conormal), K::Integral}, "{}contact_footprint_direction_integral",
                 "{}contact_mean_footprint_direction"},
                {{subset, frameQuantity(Q::Tangent), K::Integral}, "{}contact_line_tangent_integral",
                 "{}contact_mean_contact_line_tangent"},
                {{exterior, frameQuantity(Q::TangentialMagnitude), K::Integral},
                 "{}contact_wall_slip_speed_integral", "{}contact_mean_wall_slip_speed"},
                {{exterior, frameQuantity(Q::TangentialSquared), K::Integral},
                 "{}contact_wall_slip_speed_squared_integral", ""},
                {{exterior, lawOutput(Output::slip_dissipation_density), K::Integral},
                 "{}contact_wall_slip_dissipation", ""},
                {{exterior, frameQuantity(Q::TangentialPart), K::Integral},
                 "{}contact_wall_tangential_velocity_integral", "{}contact_mean_wall_tangential_velocity"},
            },
            .frames = {{{"{}contact_qpoints", "{}contact_measure"},
                        {"{}contact_wetted_wall_qpoints", "{}contact_wetted_wall_measure"}}},
            .census_quantity = frameQuantity(Q::ConormalComponent),
            .census_frame = subset,
            .census_above = "{}contact_advancing_qpoints",
            .census_below = "{}contact_receding_qpoints",
            .census_remainder = "{}contact_stationary_qpoints",
            .census_label = "{}contact_motion",
            .coefficients_admissible = "{}coefficients_admissible",
            .boundary_flags = {
                {.name = "{}coefficients_admissible", .positive = true},
                {.name = "{}contact_measure", .nonnegative = true},
                {.name = "{}contact_dynamic_angle_integral"},
                {.name = "{}contact_dynamic_cosine_integral"},
                {.name = "{}contact_speed_integral"},
                {.name = "{}contact_speed_squared_integral", .nonnegative = true},
                {.name = "{}contact_constitutive_residual_integral"},
                {.name = "{}contact_absolute_constitutive_residual_integral", .nonnegative = true},
                {.name = "{}contact_line_friction_dissipation", .nonnegative = true},
                {.name = "{}contact_wetted_wall_measure", .nonnegative = true},
                {.name = "{}contact_wall_slip_speed_integral", .nonnegative = true},
                {.name = "{}contact_wall_slip_speed_squared_integral", .nonnegative = true},
                {.name = "{}contact_wall_slip_dissipation", .nonnegative = true},
                {.name = "{}contact_wall_tangential_velocity_integral", .components = 3u},
                {.name = "{}contact_position_integral", .components = 3u},
                {.name = "{}contact_wall_normal_integral", .components = 3u},
                {.name = "{}contact_footprint_direction_integral", .components = 3u},
                {.name = "{}contact_line_tangent_integral", .components = 3u},
            },
            .boundary_checks = {
                {.rule = Rule::IntegerSum,
                 .operands = {"{}contact_qpoints", "{}contact_advancing_qpoints", "{}contact_receding_qpoints",
                              "{}contact_stationary_qpoints"}},
                {.rule = Rule::PresentIffPositive, .operands = {"{}contact_qpoints"},
                 .terms = {{.factors = {{"{}contact_measure"}}}}},
                {.rule = Rule::PresentIffPositive, .operands = {"{}contact_wetted_wall_qpoints"},
                 .terms = {{.factors = {{"{}contact_wetted_wall_measure"}}}}},
                {.rule = Rule::BoundedDifference,
                 .terms = {{.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_slip_speed_integral"}, {"{}contact_wall_slip_speed_integral"}}},
                           {.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_slip_speed_integral"}, {"{}contact_wall_slip_speed_integral"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "free-surface dynamic-contact wall-slip integrals violate their measure bounds"},
                {.rule = Rule::BoundedDifference,
                 .terms = {{.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_tangential_velocity_integral", Read::SquaredNorm}}},
                           {.factors = {{"{}contact_wall_slip_speed_squared_integral"},
                                        {"{}contact_wetted_wall_measure"}}},
                           {.factors = {{"{}contact_wall_slip_speed_integral"}, {"{}contact_wall_slip_speed_integral"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "free-surface dynamic-contact wall-slip integrals violate their measure bounds"},
            },
            .boundary_derives = {
                {.name = "{}contact_line_friction_dissipation",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}contact_speed_squared_integral"}},
                                         .divisors = {{"{}declared.mobility"}}}},
                              .when = "{}declared.stage_constrained",
                              .replaces = true}},
                {.name = "{}contact_wall_slip_dissipation",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}declared.dynamic_viscosity"},
                                                     {"{}contact_wall_slip_speed_squared_integral"}},
                                         .divisors = {{"{}declared.slip_length"}},
                                         .leading_factors = 1u}},
                              .replaces = true}},
            },
            .totals = {
                {.name = "contact_stage_measure",
                 .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                              .terms = {{.factors = {{"{}contact_measure"}}}}}},
                {.name = "contact_stage_wetted_wall_measure",
                 .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                              .terms = {{.factors = {{"{}contact_wetted_wall_measure"}}}}}},
                {.name = "contact_stage_line_friction_dissipation",
                 .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                              .terms = {{.factors = {{"{}contact_line_friction_dissipation"}}}}}},
                {.name = "contact_stage_wall_slip_dissipation",
                 .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                              .terms = {{.factors = {{"{}contact_wall_slip_dissipation"}}}}}},
                {.name = "contact_stage_total_dissipation",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"contact_stage_line_friction_dissipation"}}},
                                        {.factors = {{"contact_stage_wall_slip_dissipation"}}}}}},
            },
            .total_flags = {{.name = "contact_stage_measure"},
                            {.name = "contact_stage_wetted_wall_measure"},
                            {.name = "contact_stage_line_friction_dissipation"},
                            {.name = "contact_stage_wall_slip_dissipation"},
                            {.name = "contact_stage_total_dissipation"}},
            .boundary_functionals = {{"wall_slip_dissipation", "{}contact_wall_slip_dissipation"}},
            .identity_factor = 512.0,
            .texts = free_surface::contactStageEvaluationTexts,
        });
    return data;
}

[[nodiscard]] inline bool shouldDeclareFreeSurfaceDiscreteFunctional(
    const FreeSurfaceBoundary& boundary)
{
    return isExteriorOnePhaseBoundary(boundary) &&
           isUnfittedLevelSet(boundary) &&
           boundary.active_domain != FreeSurfaceActiveDomain::None;
}

inline void validateFreeSurfaceDiscreteFunctionalPreflight(
    std::span<const FreeSurfaceBoundary> free_surfaces,
    const FE::systems::FESystem& system)
{
    const bool has_pending_declaration = std::any_of(
        free_surfaces.begin(),
        free_surfaces.end(),
        shouldDeclareFreeSurfaceDiscreteFunctional);
    if (!has_pending_declaration) {
        return;
    }
    const auto groups = FE::level_set::functionalGroupHistory(system);
    if (!groups.history().empty()) {
        throw std::invalid_argument(
            "IncompressibleNavierStokesVMSModule: free-surface discrete-functional declarations cannot be installed after accepted history has begun");
    }

    const auto existing = groups.declarations();
    for (const auto& boundary : free_surfaces) {
        if (!shouldDeclareFreeSurfaceDiscreteFunctional(boundary)) {
            continue;
        }
        const auto conflict = std::find_if(
            existing.begin(),
            existing.end(),
            [&](const auto& declaration) {
                return declaration.interface.interface_marker ==
                       boundary.interface_marker;
            });
        if (conflict != existing.end()) {
            throw std::invalid_argument(
                "IncompressibleNavierStokesVMSModule: free-surface interface marker " +
                std::to_string(boundary.interface_marker) +
                " already has discrete-functional owner '" +
                conflict->owner + "'");
        }
    }
}

[[nodiscard]] inline std::string freeSurfaceFunctionalName(int interface_marker, std::string_view quantity);

inline void declareFreeSurfaceDiscreteFunctionals(
    const std::vector<FreeSurfaceBoundary>& free_surfaces,
    std::span<const PreparedSurfaceIdentity> identities,
    FE::systems::FESystem& system,
    FE::FieldId velocity_field,
    FE::Real density,
    const std::array<FE::Real, 3>& gravitational_acceleration,
    bool static_conservative_body_force_complete,
    FE::Real dynamic_viscosity,
    bool has_constant_dynamic_viscosity,
    FE::interfaces::SnapshotPointLaw contact_law)
{
    using Coefficient = FreeSurfaceFunctionalCoefficient;
    using Wall = FreeSurfaceBoundaryCoefficient;
    using free_surface::FreeSurfaceContactLaw;
    for (std::size_t index = 0; index < free_surfaces.size(); ++index) {
        const auto& bc = free_surfaces[index];
        if (!shouldDeclareFreeSurfaceDiscreteFunctional(bc)) {
            continue;
        }
        const auto& geometry = identities[index].geometry.value();
        FE::level_set::FunctionalGroupDeclaration declaration{
            .interface = {.level_set_field = geometry.levelSetField(),
                          .domain_id = bc.generated_interface_domain_id,
                          .isovalue = geometry.isovalue(),
                          .interface_marker = bc.interface_marker},
            .active_side = bc.active_domain == FreeSurfaceActiveDomain::LevelSetPositive
                               ? FE::geometry::CutIntegrationSide::Positive
                               : FE::geometry::CutIntegrationSide::Negative,
            .fields = {FE::level_set::FieldSlot{
                .name = "velocity_field",
                .requirement = {.field = velocity_field, .required = FE::assembly::RequiredData::SolutionValues},
                .shape = FE::systems::FieldShapeKind::VectorField,
                .scope = FE::systems::FieldScope::VolumeCell,
                .in_unknown_vector = true}},
            .coefficients = std::vector<std::optional<FE::params::Value>>(Coefficient::count),
            .selectors = {{.name = "capillary_balance_method",
                           .value = static_cast<std::uint32_t>(
                               free_surface::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity)},
                          {.name = "capillary_balance_qualification",
                           .value = static_cast<std::uint32_t>(
                               free_surface::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)}},
            .prefix = freeSurfaceFunctionalName(bc.interface_marker, ""),
            .owner = "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary",
            .catalogue = freeSurfaceFunctionalGroupCatalogue(),
            .stage_catalogue = freeSurfaceContactStageCatalogue(),
            .stage_evaluation = freeSurfaceContactStageEvaluation(),
        };
        auto& coefficients = declaration.coefficients;
        coefficients[Coefficient::surface_tension] = constantScalarValueOrThrow(
            bc.surface_tension,
            "free-surface discrete-functional surface tension");
        // The pressure unknown is spatially varying and is not the scalar
        // volume multiplier in the capillary functional.  Preserve V_h as a
        // separately reported measure until a scalar multiplier is declared.
        coefficients[Coefficient::volume_multiplier] = FE::Real{0.0};
        for (const auto& contact_line : bc.contact_lines) {
            const auto kind = contactLineKind(contact_line);
            if (kind != ContactLineKind::PrescribedAngle &&
                kind != ContactLineKind::DynamicRenE) {
                continue;
            }
            auto& wall = declaration.boundaries.emplace_back(FE::level_set::GroupBoundaryDeclaration{
                .marker = contactLineWallBoundaryMarker(contact_line),
                .coefficients = std::vector<std::optional<FE::params::Value>>(Wall::count)});
            wall.coefficients[Wall::equilibrium_contact_angle_radians] =
                constantScalarValueOrThrow(
                    contactLineAngleRadians(contact_line),
                    "free-surface discrete-functional equilibrium "
                    "contact angle");
            if (kind == ContactLineKind::DynamicRenE ||
                contactLineHasNavierSlip(contact_line)) {
                const bool dynamic_law =
                    kind == ContactLineKind::DynamicRenE;
                wall.tags = static_cast<std::uint32_t>(
                    dynamic_law ? FreeSurfaceContactLaw::DynamicRenE : FreeSurfaceContactLaw::PrescribedAngle);
                wall.point_law = contact_law;
                wall.coefficients[Wall::mobility] =
                    dynamic_law ? std::optional<FE::params::Value>(constantScalarValueOrThrow(
                                      contactLineMobility(contact_line),
                                      "free-surface discrete-functional dynamic "
                                      "contact mobility"))
                                : std::nullopt;
                wall.coefficients[Wall::slip_length] = constantScalarValueOrThrow(
                    contactLineSlipLength(contact_line),
                    "free-surface discrete-functional Navier slip "
                    "length");
                wall.coefficients[Wall::dynamic_viscosity] = dynamic_viscosity;
            }
        }
        const auto* external_pressure = std::get_if<FE::Real>(&bc.external_pressure);
        declaration.switches = active_volume_energy_switch | endpoint_functional_power_switch |
                               (static_conservative_body_force_complete ? static_conservative_body_force_switch : 0u) |
                               (has_constant_dynamic_viscosity ? active_volume_dissipation_switch : 0u) |
                               (external_pressure != nullptr ? external_pressure_power_switch : 0u);
        coefficients[Coefficient::density] = density;
        coefficients[Coefficient::gravitational_acceleration] = gravitational_acceleration;
        coefficients[Coefficient::gravitational_reference_point] = kGravitationalReferencePoint;
        if (has_constant_dynamic_viscosity) {
            coefficients[Coefficient::dynamic_viscosity] = dynamic_viscosity;
        }
        if (external_pressure != nullptr) {
            coefficients[Coefficient::external_pressure] = *external_pressure;
        }
        FE::level_set::functionalGroupHistory(system).declare(std::move(declaration),
                                                              free_surface::freeSurfaceFunctionalGroupTexts());
    }
}

/// Applicability of the external boundary energy of a free-surface system:
/// imposed traction, open-boundary flux, homogeneous velocity data, pressure
/// Dirichlet data.
inline void declareFreeSurfaceExternalBoundaryEnergy(
    FE::systems::FESystem& system,
    const IncompressibleNavierStokesVMSOptions& options)
{
    const auto velocity_data_are_homogeneous = [](const auto& bcs) {
        return std::all_of(
            bcs.begin(), bcs.end(), [](const auto& bc) {
                for (std::size_t component = 0u;
                     component < bc.active_components.size();
                     ++component) {
                    if (bc.active_components[component] &&
                        !FE::forms::bc::isZeroConstantScalarValue(
                            bc.value[component])) {
                        return false;
                    }
                }
                return true;
            });
    };
    const bool homogeneous_velocity_data =
        velocity_data_are_homogeneous(
            options.velocity_dirichlet) &&
        velocity_data_are_homogeneous(
            options.velocity_dirichlet_weak);
    const bool imposed_traction_absent =
        options.traction_neumann.empty() &&
        options.traction_robin.empty();
    const bool open_boundary_flux_absent =
        options.pressure_outflow.empty() &&
        options.coupled_outflow_rcr.empty() &&
        options.coupled_outflow_rcrcr.empty();
    FE::level_set::functionalGroupHistory(system).declareExternalWorkCoverage(FE::systems::ExternalWorkCoverage{
        .channels = {{"imposed_traction", imposed_traction_absent ? FE::systems::EnergyChannelApplicability::NotApplicable
                                                                  : FE::systems::EnergyChannelApplicability::Unspecified},
                     {"open_boundary_flux", open_boundary_flux_absent ? FE::systems::EnergyChannelApplicability::NotApplicable
                                                                      : FE::systems::EnergyChannelApplicability::Unspecified}},
        .facts = {{"homogeneous_velocity_data", homogeneous_velocity_data},
                  {"pressure_dirichlet_absent", options.pressure_dirichlet.empty()}},
        .owner = "IncompressibleNavierStokesVMSModule.boundary_energy_coverage",
    }, free_surface::freeSurfaceExternalBoundaryEnergyTexts());
}

// ---------------------------------------------------------------------------
// Residual-work channels of the free-surface energy ledger.  Each channel is an
// exact additive group of the installed residual, installed as its own operator
// and declared to the FESystem; pairing its constrained residual with the
// converged state times -dt gives the signed work of that group in one
// accepted step.
// ---------------------------------------------------------------------------

/// The bulk channels from the integrands and the volume forms M, C on @p liquid
/// (before any boundary term is added); @p conservative_body_force_residual is
/// the constant-gravity part -rho g.v of the forcing.
[[nodiscard]] inline FreeSurfaceResidualWorkForms bulkResidualWork(
    const NavierStokesVMSIntegrands& integrands,
    const FE::forms::FormExpr& momentum_form,
    const FE::forms::FormExpr& continuity_form,
    const FE::forms::FormExpr& vms_pspg_pressure_gradient_form,
    const FE::forms::FormExpr& conservative_body_force_residual,
    bool has_nonconservative_body_force,
    bool enable_vms,
    const FE::forms::VolumeDomain& liquid)
{
    FreeSurfaceResidualWorkForms work;
    work.convection = integrands.convection.dx(liquid);
    work.pressure = integrands.pressure.dx(liquid);
    work.continuity = integrands.galerkin_continuity.dx(liquid);
    if (has_nonconservative_body_force) {
        work.nonconservative_body_force =
            (integrands.forcing - conservative_body_force_residual).dx(liquid);
    }
    if (enable_vms) {
        work.vms_momentum = momentum_form - integrands.galerkin_momentum.dx(liquid);
        work.vms_continuity = continuity_form - work.continuity;
        work.vms_pspg_pressure_gradient = vms_pspg_pressure_gradient_form;
    }
    return work;
}

/// Installs every produced channel as its own operator (F.workChannel: the
/// operator tag + the suffix of FreeSurfaceResidualWorkOperatorSuffixes, with
/// the builder's options) and declares produced and inapplicable channels.
/// The momentum rows are tested with the velocity, the continuity rows with
/// the pressure (and read the velocity); only the weak-boundary momentum rows
/// keep the generated-boundary Nitsche trace requests.
inline void installResidualWork(FE::systems::FormulationBuilder& F,
                                const IncompressibleNavierStokesVMSOptions& options,
                                FE::FieldId u_id,
                                FE::FieldId p_id,
                                const FreeSurfaceResidualWorkForms& work,
                                const FreeSurfaceResidualWorkApplicability& applicability)
{
    namespace fs = FE::systems;
    using Channel = free_surface::FreeSurfaceResidualWorkChannel;
    using Suffix = FreeSurfaceResidualWorkOperatorSuffixes;
    using FE::forms::FormExpr;
    const auto declare = [&](Channel channel, fs::OperatorTag operator_tag) {
        const bool produced = !operator_tag.empty();
        const std::string name(free_surface::residualWorkChannelNames[static_cast<std::size_t>(channel)]);
        FE::level_set::functionalGroupHistory(F.system()).declareResidualWork(
            fs::ResidualWorkDeclaration{
                .channel = name,
                .source = {.applicability = produced ? fs::EnergyChannelApplicability::Produced
                                                     : fs::EnergyChannelApplicability::NotApplicable,
                           .owner = "IncompressibleNavierStokesVMSModule." + name},
                .operator_tag = std::move(operator_tag),
            },
            free_surface::residualWorkChannelNames, free_surface::freeSurfaceResidualWorkTexts());
    };
    const auto produce = [&](Channel channel, std::string_view suffix, const FormExpr& momentum,
                             const FormExpr& continuity, const FormExpr& supplemental_continuity = {},
                             bool keep_trace_requests = false) {
        auto operator_tag =
            F.workChannel(suffix, {{.test_field = u_id, .form = momentum,
                                    .keep_generated_boundary_nitsche_trace_requests = keep_trace_requests},
                                   {.test_field = p_id, .form = continuity, .extra_trial_fields = {u_id}},
                                   {.test_field = p_id, .form = supplemental_continuity, .extra_trial_fields = {u_id}}});
        FE_THROW_IF(
            operator_tag.empty(),
            FE::InvalidArgumentException,
            "IncompressibleNavierStokesVMSModule: produced free-surface residual-work channel has no form component");
        declare(channel, std::move(operator_tag));
    };

    if (options.enable_convection || applicability.include_mcv) {
        produce(Channel::Convection, Suffix::convection, work.convection, {});
    } else {
        declare(Channel::Convection, {});
    }
    produce(Channel::PressureContinuity, Suffix::pressure_continuity, work.pressure, work.continuity);
    if (applicability.has_nonconservative_body_force) {
        produce(Channel::NonconservativeBodyForce, Suffix::nonconservative_body_force,
                work.nonconservative_body_force, {});
    } else {
        declare(Channel::NonconservativeBodyForce, {});
    }
    if (work.weak_boundary_momentum.isValid() || work.weak_boundary_continuity.isValid()) {
        produce(Channel::WeakBoundary, Suffix::weak_boundary, work.weak_boundary_momentum,
                work.weak_boundary_continuity, {}, /*keep_trace_requests=*/true);
    } else {
        declare(Channel::WeakBoundary, {});
    }
    if (applicability.enable_vms) {
        produce(Channel::VmsPspg, Suffix::vms_pspg, work.vms_momentum, work.vms_continuity,
                work.vms_pspg_pressure_gradient);
    } else {
        declare(Channel::VmsPspg, {});
    }
    declare(Channel::CutStabilization, {});
    if (work.ghost_penalty.isValid()) {
        produce(Channel::GhostPenalty, Suffix::ghost_penalty, {}, work.ghost_penalty);
    } else {
        declare(Channel::GhostPenalty, {});
    }
    F.log(navierStokesLog("residual work operators")
              .diagnostic("free_surface_residual_work_operators")
              .text("status", "declared")
              .text("channels", "convection|pressure_continuity|nonconservative_body_force|weak_boundary|vms_pspg|"
                                "cut_stabilization|ghost_penalty")
              .text("contract", "negative_dt_times_constrained_operator_stage_pairing"));
}

// ---------------------------------------------------------------------------
// Opt-in diagnostic operators of the residual, installed after the production
// operators, only when requested: the conservative split read by the
// static-capillary certificate, by the options (conservative_balance_diagnostics,
// set for the static-capillary initialization) or the environment switch
// SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC; the continuity-row parts
// used by the cut-stability tests, by the environment switch
// SVMP_NS_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC.
// ---------------------------------------------------------------------------

/// The diagnostic sets of the module (FE::systems::DiagnosticRegistry).
inline constexpr std::string_view kPressureRowContributionDiagnostics =
    "navier_stokes_pressure_row_contribution";
inline constexpr std::string_view kConservativeBalanceDiagnostics =
    "navier_stokes_free_surface_conservative_balance";

/// The continuity-row operators of the pressure-row set, in sampling order.
struct PressureRowContributionDiagnosticOperators {
    inline static constexpr std::string_view galerkin_continuity{"equations_diagnostic_ns_galerkin_continuity"};
    inline static constexpr std::string_view active_continuity{"equations_diagnostic_ns_active_continuity"};
    inline static constexpr std::string_view vms_pspg{"equations_diagnostic_ns_vms_pspg"};
    inline static constexpr std::string_view vms_pspg_pressure_gradient{
        "equations_diagnostic_ns_vms_pspg_pressure_gradient"};
    inline static constexpr std::string_view vms_pspg_nonpressure{"equations_diagnostic_ns_vms_pspg_nonpressure"};
    inline static constexpr std::string_view pressure_ghost_penalty{
        "equations_diagnostic_ns_pressure_ghost_penalty"};
};

/// Declares both sets with their environment switches, and what the
/// consumers of their operators read: the constraint-range certificate of
/// the velocity/pressure pair and the pressure-row contributions (whether
/// or not the operators are installed).
inline void declareDiagnosticSets(FE::systems::DiagnosticRegistry& registry, FE::FieldId u_id, FE::FieldId p_id)
{
    registry.declareSet(
        std::string(kPressureRowContributionDiagnostics),
        FE::analysis::rowContributionSwitches(free_surface::rowContributionAliases), free_surface::environmentRegistry);
    // The equilibrium spellings remain explicit compatibility aliases for
    // qualification scripts written while the diagnostic was being designed.
    registry.declareSet(
        std::string(kConservativeBalanceDiagnostics),
        FE::analysis::constraintRangeObserveSwitches(free_surface::conservativeBalanceAliases),
        free_surface::environmentRegistry);

    using Balance = FreeSurfaceConservativeBalanceDiagnosticOperators;
    const auto balance = [&](std::string_view tag) {
        return registry.handle(kConservativeBalanceDiagnostics, std::string(tag));
    };
    registry.declare(kConservativeBalanceDiagnostics,
                     FE::analysis::ConstraintRangeDeclaration{
                         .primary_field = u_id,
                         .constraint_field = p_id,
                         .constraint_work = balance(Balance::pressure_virtual_work),
                         .potential_work_parts = {balance(Balance::surface_energy_virtual_work),
                                                  balance(Balance::gravitational_potential_virtual_work)},
                         .potential_work = balance(Balance::physical_potential_virtual_work),
                         .load = balance(Balance::pressure_representability_load_virtual_work),
                         .balance = balance(Balance::conservative_balance),
                         .pair = balance(Balance::pressure_representability_pair)});

    using Rows = PressureRowContributionDiagnosticOperators;
    FE::analysis::RowContributionDeclaration rows{.row_field_name = "Pressure", .coupling_field_name = "Velocity"};
    for (const auto tag : {Rows::galerkin_continuity, Rows::active_continuity, Rows::vms_pspg,
                           Rows::vms_pspg_pressure_gradient, Rows::vms_pspg_nonpressure, Rows::pressure_ghost_penalty}) {
        rows.operators.push_back(registry.handle(kPressureRowContributionDiagnostics, std::string(tag)));
    }
    registry.declare(kPressureRowContributionDiagnostics, std::move(rows));
}

/// The conservative-balance diagnostic is requested (by the options or the
/// environment switch) and every free surface has a discrete-energy traction
/// with a constant nonzero gamma (warns when it is requested but not
/// supported).
[[nodiscard]] inline bool conservativeBalanceDiagnosticSupported(
    const FE::systems::DiagnosticRegistry& registry,
    const std::vector<FreeSurfaceBoundary>& effective_free_surfaces,
    bool has_exterior_free_surface,
    bool requested_by_options)
{
    // The environment switch only adds observation: it cannot withdraw the
    // operators that the configured static-capillary certificate reads.
    const bool conservative_balance_diagnostic_requested =
        requested_by_options ||
        registry.enabled(kConservativeBalanceDiagnostics);
    const bool conservative_balance_has_surface_energy =
        std::any_of(
            effective_free_surfaces.begin(),
            effective_free_surfaces.end(),
            [](const FreeSurfaceBoundary& bc) {
                return isExteriorOnePhaseBoundary(bc) &&
                       FE::forms::bc::isConstantScalarValue(
                           bc.surface_tension) &&
                       !FE::forms::bc::isZeroConstantScalarValue(
                           bc.surface_tension);
            });
    const bool conservative_balance_all_discrete_energy_tractions =
        has_exterior_free_surface &&
        std::all_of(
            effective_free_surfaces.begin(),
            effective_free_surfaces.end(),
            [](const FreeSurfaceBoundary& bc) {
                return isInternalMaterialInterfaceVolume(bc) ||
                       FE::forms::bc::isConstantScalarValue(
                           bc.surface_tension);
            });
    const bool conservative_balance_diagnostic_supported =
        conservative_balance_diagnostic_requested &&
        conservative_balance_has_surface_energy &&
        conservative_balance_all_discrete_energy_tractions;
    if (!conservative_balance_diagnostic_supported &&
        conservative_balance_diagnostic_requested) {
        FE::logRecord(
            navierStokesLog("conservative balance operators", FE::LogLevel::WARNING)
                .diagnostic("navier_stokes_free_surface_conservative_balance_operators")
                .text("status", "skipped")
                .text("reason",
                      "requires_all_free_surfaces_discrete_energy_traction_and_nonzero_constant_surface_tension"));
    }
    return conservative_balance_diagnostic_supported;
}

/// The operators of the conservative split
/// (FreeSurfaceConservativeBalanceDiagnosticOperators), on the production rules.
inline void installConservativeBalanceDiagnosticOperators(
    FE::systems::FormulationBuilder& F,
    FE::FieldId u_id,
    FE::FieldId p_id,
    const FE::forms::FormExpr& free_surface_conservative_pressure_form,
    const FE::forms::FormExpr& free_surface_conservative_external_pressure_form,
    const FE::forms::FormExpr& free_surface_conservative_surface_energy_form,
    const FE::forms::FormExpr&
        free_surface_conservative_gravitational_potential_form,
    const FE::forms::FormExpr& pressure,
    const FE::forms::FormExpr& u,
    const FE::forms::FormExpr& q,
    const FE::forms::VolumeDomain& liquid)
{
    using namespace svmp::FE::forms;
    FE_THROW_IF(
        !free_surface_conservative_pressure_form.isValid() ||
            !free_surface_conservative_external_pressure_form.isValid() ||
            !free_surface_conservative_surface_energy_form.isValid() ||
            !free_surface_conservative_gravitational_potential_form
                 .isValid(),
        FE::InvalidArgumentException,
        "IncompressibleNavierStokesVMSModule: requested free-surface conservative-balance diagnostics did not construct pressure, prescribed exterior-pressure, surface-energy, and gravitational-potential virtual-work forms");

    const auto physical_potential_form =
        free_surface_conservative_surface_energy_form +
        free_surface_conservative_gravitational_potential_form;
    const auto pressure_representability_load_form =
        free_surface_conservative_external_pressure_form +
        physical_potential_form;
    const auto conservative_balance_form =
        free_surface_conservative_pressure_form +
        physical_potential_form;
    // This deliberately contains only the pressure/velocity adjoint pair.
    // With pressure = -p*div(v), the two blocks are
    //   -int p div(v)  and  -int q div(u),
    // hence the assembled matrix is symmetric with identically zero
    // velocity-velocity and pressure-pressure blocks.  That symmetry is
    // the backend-independent transpose action used by the matrix-free
    // LSQR representability diagnostic in NewtonSolver.
    const auto pressure_representability_pair_form =
        pressure.dx(liquid) - (q * div(u)).dx(liquid);
    const auto install_diagnostic =
        [&](std::string_view operator_tag,
            const FormExpr& diagnostic_form) {
            (void)F.diagnostic(
                kConservativeBalanceDiagnostics,
                std::string(operator_tag),
                {u_id},
                diagnostic_form,
                {.source_component_tag = std::string(operator_tag)});
        };
    install_diagnostic(
        FreeSurfaceConservativeBalanceDiagnosticOperators::
            pressure_virtual_work,
        free_surface_conservative_pressure_form);
    install_diagnostic(
        FreeSurfaceConservativeBalanceDiagnosticOperators::
            surface_energy_virtual_work,
        free_surface_conservative_surface_energy_form);
    install_diagnostic(
        FreeSurfaceConservativeBalanceDiagnosticOperators::
            gravitational_potential_virtual_work,
        free_surface_conservative_gravitational_potential_form);
    install_diagnostic(
        FreeSurfaceConservativeBalanceDiagnosticOperators::
            physical_potential_virtual_work,
        physical_potential_form);
    install_diagnostic(
        FreeSurfaceConservativeBalanceDiagnosticOperators::
            pressure_representability_load_virtual_work,
        pressure_representability_load_form);
    install_diagnostic(
        FreeSurfaceConservativeBalanceDiagnosticOperators::
            conservative_balance,
        conservative_balance_form);

    // The pair is intentionally only a pressure/velocity operator.
    // Generated geometry is frozen external state for this diagnostic;
    // inherited level-set/curvature/ALE extra trial fields would add blocks
    // that are outside [0,G;G^T,0].
    (void)F.diagnostic(
        kConservativeBalanceDiagnostics,
        std::string(
            FreeSurfaceConservativeBalanceDiagnosticOperators::
                pressure_representability_pair),
        {u_id, p_id},
        pressure_representability_pair_form,
        {.source_component_tag = std::string(
             FreeSurfaceConservativeBalanceDiagnosticOperators::
                 pressure_representability_pair),
         .clear_extra_trial_fields = true});

    using Operators = FreeSurfaceConservativeBalanceDiagnosticOperators;
    F.log(navierStokesLog("conservative balance operators")
              .diagnostic("navier_stokes_free_surface_conservative_balance_operators")
              .text("status", "installed")
              .quoted("pressure_operator", Operators::pressure_virtual_work)
              .quoted("surface_energy_operator", Operators::surface_energy_virtual_work)
              .quoted("gravitational_potential_operator", Operators::gravitational_potential_virtual_work)
              .quoted("physical_potential_operator", Operators::physical_potential_virtual_work)
              .quoted("pressure_representability_load_operator",
                      Operators::pressure_representability_load_virtual_work)
              .quoted("balance_operator", Operators::conservative_balance)
              .quoted("pressure_representability_pair_operator", Operators::pressure_representability_pair)
              .text("pressure_terms", "active_volume_minus_p_div_v_plus_external_pressure_n_dot_v")
              .text("surface_energy_terms", "surface_area_variation_plus_young_wall_energy")
              .text("gravitational_potential_terms", "active_volume_minus_density_g_dot_v")
              .text("pressure_representability_load_terms",
                    "prescribed_external_pressure_plus_surface_energy_plus_gravitational_potential")
              .text("excluded_terms", "line_friction_and_wetted_wall_navier_dissipation")
              .text("scope", "pressure_and_physical_potential_first_variations_only")
              .text("total_momentum_equilibrium_claimed", "0")
              .text("qualification", "diagnostic_only_no_time_discrete_energy_claim"));
}

/// The continuity-row parts used by the cut-stability tests
/// (equations_diagnostic_ns_*), on @p liquid.
inline void installPressureRowContributionDiagnosticOperators(
    FE::systems::FormulationBuilder& F,
    FE::FieldId u_id,
    FE::FieldId p_id,
    const FE::forms::FormExpr& galerkin_continuity_integrand,
    const FE::forms::FormExpr& active_continuity_diagnostic_form,
    const FE::forms::FormExpr& vms_pspg_continuity_integrand,
    const FE::forms::FormExpr& vms_pspg_pressure_gradient_integrand,
    const FE::forms::FormExpr& vms_pspg_nonpressure_integrand,
    const FE::forms::FormExpr& pressure_ghost_penalty_form,
    const FE::forms::VolumeDomain& liquid)
{
    const auto install_row = [&](std::string_view operator_tag, const FE::forms::FormExpr& form) {
        (void)F.diagnostic(kPressureRowContributionDiagnostics, std::string(operator_tag), {p_id}, form,
                           {.extra_trial_fields = {u_id}});
    };
    using Rows = PressureRowContributionDiagnosticOperators;
    F.log(navierStokesLog("pressure-row contribution operators")
              .diagnostic("navier_stokes_pressure_row_contribution_operators")
              .text("installing", "1")
              .text("ops", "equations_diagnostic_ns_galerkin_continuity|equations_diagnostic_ns_active_continuity|"
                           "equations_diagnostic_ns_vms_pspg|equations_diagnostic_ns_vms_pspg_pressure_gradient|"
                           "equations_diagnostic_ns_vms_pspg_nonpressure|equations_diagnostic_ns_pressure_ghost_penalty"));
    install_row(Rows::galerkin_continuity, galerkin_continuity_integrand.dx(liquid));
    install_row(Rows::active_continuity, active_continuity_diagnostic_form);
    if (vms_pspg_continuity_integrand.isValid()) {
        install_row(Rows::vms_pspg, vms_pspg_continuity_integrand.dx(liquid));
    }
    if (vms_pspg_pressure_gradient_integrand.isValid()) {
        install_row(Rows::vms_pspg_pressure_gradient, vms_pspg_pressure_gradient_integrand.dx(liquid));
    }
    if (vms_pspg_nonpressure_integrand.isValid()) {
        install_row(Rows::vms_pspg_nonpressure, vms_pspg_nonpressure_integrand.dx(liquid));
    }
    if (pressure_ghost_penalty_form.isValid()) {
        install_row(Rows::pressure_ghost_penalty, pressure_ghost_penalty_form);
    }
}

/// The opt-in diagnostic operators, after the production operators, with the
/// builder's options on the system's diagnostic registry: the conservative
/// split when @p balance is set, and the pressure-row parts when their set is
/// switched on.  @p liquid is the volume the residual is integrated on.
inline void installDiagnosticOperators(FE::systems::FormulationBuilder& F,
                                       FE::FieldId u_id,
                                       FE::FieldId p_id,
                                       const NavierStokesVMSIntegrands& integrands,
                                       const ConservativeBalanceForms* balance,
                                       const FE::forms::FormExpr& active_continuity,
                                       const FE::forms::FormExpr& pressure_ghost_penalty_form,
                                       const FE::forms::FormExpr& u,
                                       const FE::forms::FormExpr& q,
                                       const FE::forms::VolumeDomain& liquid)
{
    const auto& r = integrands;
    if (balance != nullptr) {
        installConservativeBalanceDiagnosticOperators(
            F, u_id, p_id, balance->pressure, balance->external_pressure, balance->surface_energy,
            balance->gravitational_potential, r.pressure, u, q, liquid);
    }
    if (F.diagnostics().enabled(kPressureRowContributionDiagnostics)) {
        const auto vms_pspg = r.pspg_pressure_gradient.isValid()
                                  ? r.pspg_pressure_gradient + r.pspg_without_pressure_gradient
                                  : FE::forms::FormExpr{};
        installPressureRowContributionDiagnosticOperators(
            F, u_id, p_id, r.galerkin_continuity, active_continuity, vms_pspg, r.pspg_pressure_gradient,
            r.pspg_without_pressure_gradient, pressure_ghost_penalty_form, liquid);
    }
}

// ---------------------------------------------------------------------------
// D49 step E3: the energies, powers, dissipation rates and measures of an
// unfitted free surface as measured 0-forms, declared on the system with the
// forms and names that E2 calibrated against the pointwise evaluators
// (svmp-dev-refactor-moves/logs/e2-e8dad540).  The accepted-functional records
// read their values (E1's evaluator, exact reduction) instead of the
// pointwise sums; the static-capillary minimizer keeps the pointwise path
// until E4.  The record's other copies come from the same forms:
// active_liquid_volume = active_measure, and the endpoint-difference kinetic
// work evaluates kinetic_energy on the accepted, the previous and the difference
// states (kinetic_energy_after, kinetic_energy_before_on_endpoint_domain,
// time_discretization_loss).  The per-wall quantities (wetted wall area,
// contact measure, solid-liquid wall energy) live on the generated domains
// of the walls the interface meets, so they are integrated over the
// snapshot's wall domains with the declaration's wall coefficients.  Totals
// stay sums of channels; the volume-constraint potential is zero while no
// multiplier is declared.
//
// The contact-line channels (the contact-line part of the wall power, the
// line friction and the Navier slip) are wall functionals: integrands with
// the rule's wall normal (FormExpr::boundaryNormal()) that the evaluators
// integrate over each wall's domains in the snapshot (freeSurfaceWallFunctionals).
// The records log the wall rates and the contact stage the wall slip from
// them (calibrated by E2b); the line friction stays pointwise until a deck
// with a nonzero friction calibrates it.
// ---------------------------------------------------------------------------

/// What one unfitted free surface declares as its energy functionals (the
/// data of its declared functional group, FE::level_set::FunctionalGroupDeclaration).
struct FreeSurfaceEnergyStatement {
    int interface_marker{-1};
    FE::forms::CutVolumeSide active_side{FE::forms::CutVolumeSide::Negative};
    FE::FieldId velocity_field{FE::INVALID_FIELD_ID};
    const FE::spaces::FunctionSpace* velocity_space{nullptr};
    int dimension{0};
    FE::Real surface_tension{0.0};
    FE::Real density{0.0};
    std::array<FE::Real, 3> gravitational_acceleration{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> gravitational_reference_point{kGravitationalReferencePoint};
    std::optional<FE::Real> dynamic_viscosity{};   ///< constant: the bulk viscous dissipation
    std::optional<FE::Real> external_pressure{};   ///< constant: the exterior-pressure power
    bool endpoint_functional_power{false};         ///< the area and volume rates
};

/// "free_surface.<interface marker>.<quantity>".
[[nodiscard]] inline std::string freeSurfaceFunctionalName(int interface_marker, std::string_view quantity)
{
    return "free_surface." + std::to_string(interface_marker) + "." + std::string(quantity);
}

/// The energy functionals of one free surface, in this order:
///   active_measure                  Measure          int_L 1
///   liquid_gas_area                Measure          int_Gamma 1
///   liquid_gas_surface_energy      Stored           int_Gamma gamma
///   kinetic_energy                 Stored           int_L rho/2 u.u
///   gravitational_energy           Stored           -int_L rho g.(x - x_ref)
///   gravitational_potential_power  Power            -int_L rho g.u
///   bulk_viscous_dissipation_rate  DissipationRate  int_L 2 mu eps(u):eps(u)      (constant mu)
///   external_pressure_power        Power            -p_ext int_Gamma u.n_L        (constant p_ext)
///   liquid_volume_flux             Power            int_Gamma u.n_L               (constant p_ext)
///   liquid_gas_area_rate           Power            int_Gamma div_Gamma u         (SurfaceStress)
///   liquid_volume_rate             Power            int_Gamma u.n_L               (SurfaceStress)
/// with L the liquid side of the interface, n_L = s n the rule normal turned
/// out of the liquid (s = +1 for a negative liquid, -1 for a positive one).
[[nodiscard]] inline std::vector<FE::systems::FunctionalFormDeclaration> freeSurfaceEnergyFunctionals(
    const FreeSurfaceEnergyStatement& statement)
{
    using namespace FE::forms;
    using Kind = FE::systems::FunctionalKind;
    const std::string owner = "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary";
    const int m = statement.interface_marker;
    const auto side = statement.active_side;
    const FE::Real orientation = side == CutVolumeSide::Negative ? FE::Real{1.0} : FE::Real{-1.0};
    const auto one = FormExpr::constant(1.0);
    const auto n = FormExpr::normal();
    const auto u = FormExpr::discreteField(statement.velocity_field, *statement.velocity_space, "u");
    const auto x = FormExpr::coordinate();
    const int dim = statement.dimension;
    const int velocity_components = std::min(dim, statement.velocity_space->value_dimension());
    const auto& g = statement.gravitational_acceleration;
    const auto& x_ref = statement.gravitational_reference_point;
    const FE::Real rho = statement.density;

    std::vector<FE::systems::FunctionalFormDeclaration> out;
    const auto add = [&](std::string_view quantity, Kind kind, FormExpr form) {
        out.push_back(FE::systems::FunctionalFormDeclaration{
            .name = freeSurfaceFunctionalName(m, quantity), .kind = kind, .form = std::move(form), .owner = owner});
    };

    FormExpr potential = FormExpr::constant(0.0);
    FormExpr g_dot_u = FormExpr::constant(0.0);
    for (int i = 0; i < dim; ++i) {
        const auto component = static_cast<std::size_t>(i);
        potential = potential + FormExpr::constant(g[component]) *
                                    (x.component(i) - FormExpr::constant(x_ref[component]));
        if (i < velocity_components) {
            g_dot_u = g_dot_u + FormExpr::constant(g[component]) * u.component(i);
        }
    }
    add("liquid_volume", Kind::Measure, one.dCutVolume(m, side));
    add("liquid_gas_area", Kind::Measure, one.dI(m));
    add("liquid_gas_surface_energy", Kind::Stored, FormExpr::constant(statement.surface_tension).dI(m));
    add("kinetic_energy", Kind::Stored, (FormExpr::constant(0.5 * rho) * inner(u, u)).dCutVolume(m, side));
    add("gravitational_energy", Kind::Stored, (FormExpr::constant(-rho) * potential).dCutVolume(m, side));
    add("gravitational_potential_power", Kind::Power, (FormExpr::constant(-rho) * g_dot_u).dCutVolume(m, side));
    if (statement.dynamic_viscosity.has_value()) {
        const auto strain = symgrad(u);
        add("bulk_viscous_dissipation_rate", Kind::DissipationRate,
            (FormExpr::constant(2.0 * *statement.dynamic_viscosity) * strain.doubleContraction(strain))
                .dCutVolume(m, side));
    }
    if (statement.external_pressure.has_value()) {
        const auto flux = FormExpr::constant(orientation) * inner(u, n);
        add("external_pressure_power", Kind::Power,
            (FormExpr::constant(-*statement.external_pressure) * flux).dI(m));
        add("liquid_volume_flux", Kind::Power, flux.dI(m));
    }
    if (statement.endpoint_functional_power) {
        add("liquid_gas_area_rate", Kind::Power, surfaceDivergence(u, n).dI(m));
        add("liquid_volume_rate", Kind::Power, (FormExpr::constant(orientation) * inner(u, n)).dI(m));
    }
    return out;
}

/// The statement of the free surface that @p declaration declares (the
/// record declaration of declareFreeSurfaceDiscreteFunctionals), with the
/// velocity space of its velocity field.
[[nodiscard]] inline FreeSurfaceEnergyStatement freeSurfaceEnergyStatement(
    const FE::level_set::FunctionalGroupDeclaration& declaration,
    const FE::spaces::FunctionSpace& velocity_space,
    int dimension)
{
    using Coefficient = FreeSurfaceFunctionalCoefficient;
    const auto& coefficients = declaration.coefficients;
    const auto real = [&](std::size_t k) { return FE::params::get<FE::Real>(*coefficients[k]).value(); };
    const auto vector = [&](std::size_t k) { return FE::params::get<FE::params::Vector3>(*coefficients[k]).value(); };
    FreeSurfaceEnergyStatement statement;
    statement.interface_marker = declaration.interface.interface_marker;
    statement.active_side = declaration.active_side == FE::geometry::CutIntegrationSide::Positive
                                ? FE::forms::CutVolumeSide::Positive
                                : FE::forms::CutVolumeSide::Negative;
    statement.velocity_field = declaration.fields[FreeSurfaceFunctionalSlot::velocity_field].requirement.field;
    statement.velocity_space = &velocity_space;
    statement.dimension = dimension;
    statement.surface_tension = real(Coefficient::surface_tension);
    if ((declaration.switches & active_volume_energy_switch) != 0u) {
        statement.density = real(Coefficient::density);
        statement.gravitational_acceleration = vector(Coefficient::gravitational_acceleration);
        statement.gravitational_reference_point = vector(Coefficient::gravitational_reference_point);
    }
    if ((declaration.switches & active_volume_dissipation_switch) != 0u) {
        statement.dynamic_viscosity = real(Coefficient::dynamic_viscosity);
    }
    if ((declaration.switches & external_pressure_power_switch) != 0u) {
        statement.external_pressure = real(Coefficient::external_pressure);
    }
    statement.endpoint_functional_power = (declaration.switches & endpoint_functional_power_switch) != 0u;
    return statement;
}

/// One wall that the contact lines of a free surface meet, with the
/// coefficients of the discrete-functional declaration.
struct FreeSurfaceContactWallStatement {
    int boundary_marker{-1};
    std::optional<FE::Real> equilibrium_contact_angle_radians{};  ///< a Young wall
    std::optional<FE::Real> line_friction{};                      ///< 1/M of a Ren-E wall
    std::optional<FE::Real> slip_friction{};                      ///< mu/l_s of a dynamic-contact wall
};

/// The walls of @p declaration by boundary marker: every declared wall (a Young wall), with the line friction of
/// a constrained (Ren-E) wall and the Navier-slip friction of a wall evaluated at the contact stage.
[[nodiscard]] inline std::vector<FreeSurfaceContactWallStatement> freeSurfaceContactWallStatements(
    const FE::level_set::FunctionalGroupDeclaration& declaration)
{
    using Wall = FreeSurfaceBoundaryCoefficient;
    std::vector<FreeSurfaceContactWallStatement> walls;
    for (const auto& boundary : declaration.boundaries) {
        const auto real = [&](std::size_t k) { return FE::params::get<FE::Real>(*boundary.coefficients[k]).value(); };
        FreeSurfaceContactWallStatement wall;
        wall.boundary_marker = boundary.marker;
        wall.equilibrium_contact_angle_radians = real(Wall::equilibrium_contact_angle_radians);
        if ((boundary.tags & free_surface::StageConstrained) != 0u) {
            wall.line_friction = FE::Real{1.0} / real(Wall::mobility);
        }
        if ((boundary.tags & free_surface::StageEvaluated) != 0u) {
            wall.slip_friction = real(Wall::dynamic_viscosity) / real(Wall::slip_length);
        }
        walls.push_back(std::move(wall));
    }
    std::sort(walls.begin(), walls.end(),
              [](const auto& a, const auto& b) { return a.boundary_marker < b.boundary_marker; });
    return walls;
}

/// The wall functionals of one free surface (Systems/FunctionalForms.h),
/// named "free_surface.<m>.wall.<b>.<quantity>" for every wall b the
/// interface meets, in this order:
///   wetted_area_rate                   Power            int_CL u.m_b                        (every wall)
///   young_energy_rate                  Power            -gamma cos(theta_b) int_CL u.m_b    (Young walls)
///   contact_line_friction_dissipation  DissipationRate  (1/M_b) int_CL (u.m_b)^2            (Ren-E walls)
///   wall_slip_dissipation              DissipationRate  (mu/l_s) int_W |u - (u.n_w) n_w|^2 (dynamic-contact walls)
/// with CL the wall's contact lines, W its wetted part, n_w the rule's wall
/// normal (FormExpr::boundaryNormal(): it follows a curved wall; on a flat
/// wall it is the configured normal), n_L the rule normal turned out of the
/// liquid and m_b = conormal(n_L, n_w), the direction along the wall out of
/// the wetted footprint.  The first two are the contact-line part of the wall
/// power, on the accepted state; the dissipations are evaluated on the
/// accepted contact-stage state (its stage velocity), as the contact stage
/// is.  A channel without a wall that states it is not declared.
[[nodiscard]] inline std::vector<FE::systems::WallFunctionalFormDeclaration> freeSurfaceWallFunctionals(
    const FreeSurfaceEnergyStatement& statement,
    std::span<const FreeSurfaceContactWallStatement> walls)
{
    using namespace FE::forms;
    using Kind = FE::systems::FunctionalKind;
    using Measure = FE::systems::WallMeasure;
    const std::string owner = "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary";
    const std::string prefix = freeSurfaceFunctionalName(statement.interface_marker, "");
    const FE::Real orientation =
        statement.active_side == CutVolumeSide::Negative ? FE::Real{1.0} : FE::Real{-1.0};
    const auto u = FormExpr::discreteField(statement.velocity_field, *statement.velocity_space, "u");
    const auto n_wall = FormExpr::boundaryNormal();
    const auto footprint = conormal(FormExpr::constant(orientation) * FormExpr::normal(), n_wall);
    const auto contact_speed = inner(u, footprint);
    const auto slip_velocity = u - inner(u, n_wall) * n_wall;

    std::vector<std::pair<int, FormExpr>> young;
    std::vector<std::pair<int, FormExpr>> friction;
    std::vector<std::pair<int, FormExpr>> slip;
    for (const auto& wall : walls) {
        const int b = wall.boundary_marker;
        if (wall.equilibrium_contact_angle_radians.has_value()) {
            const FE::Real coefficient =
                -statement.surface_tension * std::cos(*wall.equilibrium_contact_angle_radians);
            young.emplace_back(b, FormExpr::constant(coefficient) * contact_speed);
        }
        if (wall.line_friction.has_value()) {
            friction.emplace_back(b, FormExpr::constant(*wall.line_friction) * contact_speed * contact_speed);
        }
        if (wall.slip_friction.has_value()) {
            slip.emplace_back(b, FormExpr::constant(*wall.slip_friction) * inner(slip_velocity, slip_velocity));
        }
    }

    std::vector<FE::systems::WallFunctionalFormDeclaration> out;
    const auto add = [&](std::string quantity, Kind kind, Measure measure, FormExpr every_wall,
                         std::vector<std::pair<int, FormExpr>> by_wall) {
        if (!every_wall.isValid() && by_wall.empty()) {
            return;
        }
        out.push_back(FE::systems::WallFunctionalFormDeclaration{.prefix = prefix,
                                                                 .quantity = std::move(quantity),
                                                                 .kind = kind,
                                                                 .measure = measure,
                                                                 .integrand = std::move(every_wall),
                                                                 .by_wall = std::move(by_wall),
                                                                 .owner = owner});
    };
    add("wetted_area_rate", Kind::Power, Measure::ContactLines, contact_speed, {});
    add("young_energy_rate", Kind::Power, Measure::ContactLines, FormExpr{}, std::move(young));
    add("contact_line_friction_dissipation", Kind::DissipationRate, Measure::ContactLines, FormExpr{},
        std::move(friction));
    add("wall_slip_dissipation", Kind::DissipationRate, Measure::ActiveBoundarySubset, FormExpr{}, std::move(slip));
    return out;
}

/// The measures of the walls a free surface meets (Systems/FunctionalForms.h),
/// named "free_surface.<m>.wall.<b>.<quantity>", in this order:
///   wetted_area      Measure  int_{W_L} 1                      (every wall)
///   young_energy     Stored   -gamma cos(theta_b) int_{W_L} 1  (Young walls)
///   contact_measure  Measure  int_CL 1                          (every wall)
/// with W_L the wall's part on the liquid side and CL its contact lines.  They
/// read no field, so a declaration without a velocity space states them too.
[[nodiscard]] inline std::vector<FE::systems::WallFunctionalFormDeclaration> freeSurfaceWallMeasureFunctionals(
    int interface_marker, FE::Real surface_tension, std::span<const FreeSurfaceContactWallStatement> walls)
{
    using FE::forms::FormExpr;
    using Kind = FE::systems::FunctionalKind;
    using Measure = FE::systems::WallMeasure;
    const std::string owner = "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary";
    const std::string prefix = freeSurfaceFunctionalName(interface_marker, "");
    const auto one = FormExpr::constant(1.0);
    std::vector<std::pair<int, FormExpr>> young;
    for (const auto& wall : walls) {
        if (wall.equilibrium_contact_angle_radians.has_value()) {
            young.emplace_back(wall.boundary_marker,
                               FormExpr::constant(-surface_tension * std::cos(*wall.equilibrium_contact_angle_radians)));
        }
    }
    std::vector<FE::systems::WallFunctionalFormDeclaration> out{
        {.prefix = prefix, .quantity = "wetted_area", .kind = Kind::Measure, .measure = Measure::ActiveBoundarySubset,
         .integrand = one, .owner = owner}};
    if (!young.empty()) {
        out.push_back({.prefix = prefix, .quantity = "young_energy", .kind = Kind::Stored,
                       .measure = Measure::ActiveBoundarySubset, .by_wall = std::move(young), .owner = owner});
    }
    out.push_back({.prefix = prefix, .quantity = "contact_measure", .kind = Kind::Measure,
                   .measure = Measure::ContactLines, .integrand = one, .owner = owner});
    return out;
}

/// The wall measures the named sums of a free surface read (FE::systems::evaluateNamedFunctionalSums): the
/// quantities of freeSurfaceWallMeasureFunctionals on one wall and their totals over the snapshot's walls.
[[nodiscard]] inline FE::systems::NamedFunctionalSumNames freeSurfaceNamedFunctionalSumNames()
{
    static constexpr std::array<std::string_view, 3> wall_quantities{"wetted_area", "young_energy", "contact_measure"};
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 3> totals{
        {{"wetted_wall_area", "wetted_area"}, {"young_wall_energy", "young_energy"}, {"contact_measure", "contact_measure"}}};
    return {.boundary_quantities = wall_quantities, .totals = totals};
}

/// Declares energies and wall functionals from the registered declarations.
/// Boundary selection and order follow this module's free surfaces. All selected
/// records must already exist; check that invariant before declaring any forms.
inline void declareFreeSurfaceEnergyFunctionals(FE::systems::FormulationBuilder& F,
                                                const std::vector<FreeSurfaceBoundary>& free_surfaces,
                                                const FE::spaces::FunctionSpace& velocity_space,
                                                int dimension)
{
    const auto records = FE::level_set::functionalGroupHistory(std::as_const(F.system())).declarations();
    std::vector<const FE::level_set::FunctionalGroupDeclaration*> selected;
    for (const auto& bc : free_surfaces) {
        if (!shouldDeclareFreeSurfaceDiscreteFunctional(bc)) {
            continue;
        }
        const auto record = std::find_if(records.begin(), records.end(), [&](const auto& declaration) {
            return declaration.interface.interface_marker == bc.interface_marker;
        });
        if (record == records.end()) {
            throw std::logic_error(
                "IncompressibleNavierStokesVMSModule: missing free-surface discrete-functional declaration for interface marker " +
                std::to_string(bc.interface_marker));
        }
        selected.push_back(&*record);
    }
    for (const auto* record : selected) {
        const auto statement = freeSurfaceEnergyStatement(*record, velocity_space, dimension);
        for (auto& declaration : freeSurfaceEnergyFunctionals(statement)) {
            (void)F.quantity(std::move(declaration.name), declaration.kind, std::move(declaration.form),
                             std::move(declaration.owner));
        }
        const auto walls = freeSurfaceContactWallStatements(*record);
        for (auto& declaration : freeSurfaceWallFunctionals(statement, walls)) {
            F.wallFunctional(std::move(declaration));
        }
        for (auto& declaration : freeSurfaceWallMeasureFunctionals(statement.interface_marker,
                                                                   statement.surface_tension, walls)) {
            F.wallFunctional(std::move(declaration));
        }
    }
}

// ---------------------------------------------------------------------------
// The two-fluid accepted-stage group (FE::level_set::TwoSidedStageDeclaration): its coefficients, its point law's
// coefficients and outputs, the record catalogue of map entry R1.9 with its staging checks, and how the volume of
// each phase and the interface are evaluated (the field slots are the module's TwoFluidStageSlot)
// ---------------------------------------------------------------------------

/// TwoSidedStageDeclaration::coefficients (coefficient_specs order); each enumerator is spelled as its Spec::key.
struct TwoFluidStageCoefficient {
    enum : std::size_t {
        dimension, negative_density, positive_density, negative_viscosity, positive_viscosity, nitsche_gamma,
        surface_tension, include_transient_penalty, pressure_stabilization_coefficient, prescribed_pressure_jump,
        prescribed_viscous_traction_jump, body_force, count
    };
};
/// The point law's coefficients (FE::interfaces::SnapshotLawInputs::coefficients): the reals of the declaration's
/// coefficients in TwoFluidStageCoefficient order, each vector as its three components, then the time word (the
/// effective step of the transient penalty).
struct TwoFluidLawCoefficient {
    enum : std::size_t {
        dimension, negative_density, positive_density, negative_viscosity, positive_viscosity, nitsche_gamma,
        surface_tension, include_transient_penalty, pressure_stabilization_coefficient, prescribed_pressure_jump,
        prescribed_viscous_traction_jump, body_force = prescribed_viscous_traction_jump + 3,
        effective_dt = body_force + 3
    };
};
/// The point law's outputs: at a volume point its phase's hydrostatic residual; at an interface point each phase's
/// traction and viscous traction and their jumps (three components each), the surface-energy, Nitsche consistency,
/// adjoint and penalty densities and the squared errors against the prescribed jumps.
struct TwoFluidLawOutput {
    enum : std::uint16_t {
        hydrostatic_residual = 0, negative_traction = 3, positive_traction = 6, traction_jump = 9,
        negative_viscous_traction = 12, positive_viscous_traction = 15, viscous_traction_jump = 18,
        surface_energy_density = 21, nitsche_consistency_density, nitsche_adjoint_density, nitsche_penalty_density,
        prescribed_pressure_jump_error_squared, prescribed_viscous_traction_jump_error_squared,
        prescribed_stress_jump_residual_squared, count
    };
};

/// The record catalogue of an accepted two-fluid interface (map entry R1.9): the interface values (table row) and
/// each phase's values (instance row, "{}" taking the phase name), the declaration's coefficients and switches, and
/// the staging checks over the values with the declared coefficients ("declared.<key>") and the stage's rate stencil
/// time ("level.rate_stencil_time"): the interface values' flags and identities, then the phases', under the texts of
/// a supplied state; the jump integrals against their phase differences and the three prescribed-jump errors against
/// their raw moments, finiteValuesAgree(..., 1024), each with its own text.
[[nodiscard]] inline const std::shared_ptr<const FE::systems::RecordCatalogue>& twoFluidStageCatalogue()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    using Read = FE::systems::ChannelFactor::Read;
    using FE::params::Spec;
    using FE::params::ValueType;
    constexpr auto Optional = FE::systems::ChannelPresence::Optional;
    static const std::shared_ptr<const FE::systems::RecordCatalogue> catalogue =
        std::make_shared<const FE::systems::RecordCatalogue>(FE::systems::RecordCatalogue{
            .subject = "two-fluid accepted interface record",
            .channels = {
                {.name = "snapshot_revision"},
                {.name = "interface_quadrature_points", .positive = true},
                {.name = "interface_measure", .positive = true},
                {.name = "velocity_jump_sq", .nonnegative = true},
                {.name = "velocity_jump_normal_sq", .nonnegative = true},
                {.name = "velocity_jump_tangential_sq", .nonnegative = true},
                {.name = "traction_jump_sq", .nonnegative = true},
                {.name = "viscous_traction_jump_sq", .nonnegative = true},
                {.name = "pressure_jump_sq", .nonnegative = true},
                {.name = "nitsche_penalty_work", .nonnegative = true},
                {.name = "negative_normal_flux"},
                {.name = "positive_normal_flux"},
                {.name = "normal_flux_jump"},
                {.name = "negative_mass_flux"},
                {.name = "positive_mass_flux"},
                {.name = "traction_jump_normal_integral"},
                {.name = "pressure_jump_integral"},
                {.name = "mean_pressure_jump"},
                {.name = "surface_energy_work"},
                {.name = "nitsche_consistency_work"},
                {.name = "nitsche_adjoint_work"},
                {.name = "interface_normal_integral", .components = 3},
                {.name = "negative_traction_integral", .components = 3},
                {.name = "positive_traction_integral", .components = 3},
                {.name = "traction_jump_integral", .components = 3},
                {.name = "negative_viscous_traction_integral", .components = 3},
                {.name = "positive_viscous_traction_integral", .components = 3},
                {.name = "viscous_traction_jump_integral", .components = 3},
                {.name = "transient_penalty_effective_dt", .positive = true, .presence = Optional},
                {.name = "prescribed_pressure_jump_error_sq", .nonnegative = true, .presence = Optional},
                {.name = "prescribed_stress_jump_residual_sq", .nonnegative = true, .presence = Optional},
                {.name = "prescribed_viscous_traction_jump_error_sq", .nonnegative = true, .presence = Optional},
                {.name = "prescribed_pressure_jump_target", .presence = Optional},
                {.name = "prescribed_viscous_traction_jump_target", .components = 3, .presence = Optional},
                {.name = "{}.quadrature_point_count", .positive = true},
                {.name = "{}.density"},
                {.name = "{}.volume", .positive = true},
                {.name = "{}.mass"},
                {.name = "{}.pressure_integral"},
                {.name = "{}.mean_pressure"},
                {.name = "{}.maximum_quadrature_speed", .nonnegative = true},
                {.name = "{}.kinetic_energy", .nonnegative = true},
                {.name = "{}.pressure_squared_integral", .nonnegative = true},
                {.name = "{}.hydrostatic_residual_squared", .nonnegative = true},
                {.name = "{}.momentum", .components = 3},
                {.name = "{}.mean_velocity", .components = 3},
                {.name = "{}.pressure_gradient_integral", .components = 3},
                {.name = "{}.body_force_density_integral", .components = 3},
                {.name = "{}.hydrostatic_residual_integral", .components = 3},
            },
            .checks = {
                // The interface values.
                {.rule = Rule::LinearCombination, .operands = {"velocity_jump_sq"},
                 .terms = {{.factors = {{"velocity_jump_normal_sq"}}}, {.factors = {{"velocity_jump_tangential_sq"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::LinearCombination, .operands = {"normal_flux_jump"},
                 .terms = {{.factors = {{"negative_normal_flux"}}}, {.factors = {{"positive_normal_flux"}}}},
                 .signs = {1, -1}, .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::LinearCombination, .operands = {"negative_mass_flux"},
                 .terms = {{.factors = {{"declared.negative_density"}, {"negative_normal_flux"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::LinearCombination, .operands = {"positive_mass_flux"},
                 .terms = {{.factors = {{"declared.positive_density"}, {"positive_normal_flux"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::LinearCombination, .operands = {"mean_pressure_jump"},
                 .terms = {{.factors = {{"pressure_jump_integral"}}, .divisors = {{"interface_measure"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::PresentIff,
                 .operands = {"transient_penalty_effective_dt", "declared.include_transient_penalty"}},
                {.rule = Rule::LinearCombination, .operands = {"transient_penalty_effective_dt"},
                 .terms = {{.factors = {{"level.rate_stencil_time"}}}}, .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"normal_flux_jump"}, {"normal_flux_jump"}}},
                           {.factors = {{"interface_measure"}, {"velocity_jump_normal_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"pressure_jump_integral"}, {"pressure_jump_integral"}}},
                           {.factors = {{"interface_measure"}, {"pressure_jump_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"traction_jump_integral", Read::SquaredNorm}}},
                           {.factors = {{"interface_measure"}, {"traction_jump_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"interface_normal_integral", Read::SquaredNorm}}},
                           {.factors = {{"interface_measure"}, {"interface_measure"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"viscous_traction_jump_integral", Read::SquaredNorm}}},
                           {.factors = {{"interface_measure"}, {"viscous_traction_jump_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::PresentIff,
                 .operands = {"prescribed_pressure_jump_error_sq", "prescribed_pressure_jump_target"}},
                {.rule = Rule::PresentIff,
                 .operands = {"prescribed_viscous_traction_jump_error_sq", "prescribed_viscous_traction_jump_target"}},
                {.rule = Rule::PresentIff,
                 .operands = {"prescribed_stress_jump_residual_sq", "prescribed_pressure_jump_target",
                              "prescribed_viscous_traction_jump_target"}},
                // The values of a phase ("{}" takes the phase name).
                {.rule = Rule::LinearCombination, .operands = {"{}.density"},
                 .terms = {{.factors = {{"declared.{}_density"}}}}, .tolerance = {Tolerance::Exact}},
                {.rule = Rule::LinearCombination, .operands = {"{}.mass"},
                 .terms = {{.factors = {{"declared.{}_density"}, {"{}.volume"}}}}, .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::LinearCombination, .operands = {"{}.mean_pressure"},
                 .terms = {{.factors = {{"{}.pressure_integral"}}, .divisors = {{"{}.volume"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.mean_velocity", Read::SquaredNorm}}},
                           {.factors = {{"{}.maximum_quadrature_speed"}, {"{}.maximum_quadrature_speed"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.scale = 2.0, .factors = {{"{}.kinetic_energy"}}, .divisors = {{"declared.{}_density"}}},
                           {.factors = {{"{}.volume"}, {"{}.maximum_quadrature_speed"}, {"{}.maximum_quadrature_speed"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.momentum", Read::SquaredNorm}}},
                           {.scale = 2.0, .factors = {{"{}.mass"}, {"{}.kinetic_energy"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.pressure_integral"}, {"{}.pressure_integral"}}},
                           {.factors = {{"{}.volume"}, {"{}.pressure_squared_integral"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.hydrostatic_residual_integral", Read::SquaredNorm}}},
                           {.factors = {{"{}.volume"}, {"{}.hydrostatic_residual_squared"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::LinearCombination, .operands = {"{}.momentum"},
                 .terms = {{.factors = {{"declared.{}_density"}, {"{}.volume"}, {"{}.mean_velocity", Read::Component}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}, .components = 3},
                {.rule = Rule::LinearCombination, .operands = {"{}.body_force_density_integral"},
                 .terms = {{.factors = {{"declared.{}_density"}, {"declared.body_force", Read::Component}, {"{}.volume"}}}},
                 .tolerance = {Tolerance::Agree, 1024.0}, .components = 3},
                {.rule = Rule::DifferenceIdentity,
                 .operands = {"{}.hydrostatic_residual_integral", "{}.pressure_gradient_integral",
                              "{}.body_force_density_integral"},
                 .tolerance = {Tolerance::DifferenceIdentity, 2048.0}, .components = 3},
                // The two jump integrals against their phase differences, each with its own text.
                {.rule = Rule::DifferenceIdentity,
                 .operands = {"traction_jump_integral", "negative_traction_integral", "positive_traction_integral"},
                 .tolerance = {Tolerance::DifferenceIdentity, 2048.0}, .components = 3,
                 .failure = "FESystem::stageTwoFluidAcceptedStageDiagnostics: "
                            "traction-jump integral does not equal the phase "
                            "traction difference"},
                {.rule = Rule::DifferenceIdentity,
                 .operands = {"viscous_traction_jump_integral", "negative_viscous_traction_integral",
                              "positive_viscous_traction_integral"},
                 .tolerance = {Tolerance::DifferenceIdentity, 2048.0}, .components = 3,
                 .failure = "FESystem::stageTwoFluidAcceptedStageDiagnostics: "
                            "viscous-traction-jump integral does not equal the phase "
                            "viscous-traction difference"},
                // The prescribed-jump errors against their raw moments: |[p] - T|^2 = int [p]^2 - 2 T int [p] +
                // T^2 A; |[tau_v] - T_v|^2 = int |[tau_v]|^2 - 2 T_v . int [tau_v] + |T_v|^2 A; the composed stress
                // residual |[tau] - T_v + T n|^2 = int |[tau]|^2 + |T_v|^2 A + T^2 A - 2 T_v . int [tau] +
                // 2 T int [tau] . n - 2 T T_v . int n, each target its effective value (+0.0 when not declared).
                {.rule = Rule::LinearCombination, .operands = {"prescribed_pressure_jump_error_sq"},
                 .terms = {{.factors = {{"pressure_jump_sq"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_pressure_jump"}, {"pressure_jump_integral"}}},
                           {.factors = {{"declared.prescribed_pressure_jump"}, {"declared.prescribed_pressure_jump"},
                                        {"interface_measure"}}}},
                 .signs = {1, -1, 1}, .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::stageTwoFluidAcceptedStageDiagnostics: prescribed-pressure-jump error does "
                            "not match its raw moments"},
                {.rule = Rule::LinearCombination, .operands = {"prescribed_viscous_traction_jump_error_sq"},
                 .terms = {{.factors = {{"viscous_traction_jump_sq"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_viscous_traction_jump", Read::Dot,
                                                        "viscous_traction_jump_integral"}}},
                           {.factors = {{"declared.prescribed_viscous_traction_jump", Read::SquaredNorm},
                                        {"interface_measure"}}}},
                 .signs = {1, -1, 1}, .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::stageTwoFluidAcceptedStageDiagnostics: prescribed-viscous-traction-jump error "
                            "does not match its raw moments"},
                {.rule = Rule::LinearCombination, .operands = {"prescribed_stress_jump_residual_sq"},
                 .terms = {{.factors = {{"traction_jump_sq"}}},
                           {.factors = {{"declared.prescribed_viscous_traction_jump", Read::SquaredNorm},
                                        {"interface_measure"}}},
                           {.factors = {{"declared.prescribed_pressure_jump"}, {"declared.prescribed_pressure_jump"},
                                        {"interface_measure"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_viscous_traction_jump", Read::Dot,
                                                        "traction_jump_integral"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_pressure_jump"},
                                                      {"traction_jump_normal_integral"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_pressure_jump"},
                                                      {"declared.prescribed_viscous_traction_jump", Read::Dot,
                                                       "interface_normal_integral"}}}},
                 .signs = {1, 1, 1, -1, 1, -1}, .tolerance = {Tolerance::Agree, 1024.0},
                 .failure = "FESystem::stageTwoFluidAcceptedStageDiagnostics: composed stress-jump residual does not "
                            "match its raw moments"},
            },
            .coefficient_specs = {
                Spec{.key = "dimension", .type = ValueType::Int, .lower_bound = 2.0, .upper_bound = 3.0},
                Spec{.key = "negative_density", .type = ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                     .require_finite = true},
                Spec{.key = "positive_density", .type = ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                     .require_finite = true},
                Spec{.key = "negative_viscosity", .type = ValueType::Real, .lower_bound = 0.0,
                     .lower_bound_open = true, .require_finite = true},
                Spec{.key = "positive_viscosity", .type = ValueType::Real, .lower_bound = 0.0,
                     .lower_bound_open = true, .require_finite = true},
                Spec{.key = "nitsche_gamma", .type = ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                     .require_finite = true},
                Spec{.key = "surface_tension", .type = ValueType::Real, .lower_bound = 0.0, .require_finite = true},
                Spec{.key = "include_transient_penalty", .type = ValueType::Bool},
                Spec{.key = "pressure_stabilization_coefficient", .type = ValueType::Real, .lower_bound = 0.0,
                     .require_finite = true},
                Spec{.key = "prescribed_pressure_jump", .type = ValueType::Real, .required = false,
                     .default_value = FE::params::Value{0.0}, .require_finite = true},
                Spec{.key = "prescribed_viscous_traction_jump", .type = ValueType::Vec3, .required = false,
                     .default_value = FE::params::Value{FE::params::Vector3{0.0, 0.0, 0.0}}, .require_finite = true,
                     .zero_beyond_dimension = true},
                Spec{.key = "body_force", .type = ValueType::Vec3, .require_finite = true,
                     .zero_beyond_dimension = true},
            },
            // The accepted solve's evidence needs a positive stabilisation coefficient.
            .coefficient_conditions = {
                {.key = "pressure_stabilization_coefficient",
                 .when = static_cast<std::uint32_t>(FE::level_set::TwoSidedStageSwitch::SolveEvidence),
                 .spec = Spec{.key = "pressure_stabilization_coefficient", .type = ValueType::Real, .lower_bound = 0.0,
                              .lower_bound_open = true, .require_finite = true}},
            },
            .check_steps = {
                {.flags = {"interface_quadrature_points", "interface_measure", "velocity_jump_sq",
                           "velocity_jump_normal_sq", "velocity_jump_tangential_sq", "traction_jump_sq",
                           "viscous_traction_jump_sq", "pressure_jump_sq", "nitsche_penalty_work",
                           "negative_normal_flux", "positive_normal_flux", "normal_flux_jump", "negative_mass_flux",
                           "positive_mass_flux", "traction_jump_normal_integral", "pressure_jump_integral",
                           "mean_pressure_jump", "surface_energy_work", "nitsche_consistency_work",
                           "nitsche_adjoint_work", "interface_normal_integral", "negative_traction_integral",
                           "positive_traction_integral", "traction_jump_integral",
                           "negative_viscous_traction_integral", "positive_viscous_traction_integral",
                           "viscous_traction_jump_integral", "transient_penalty_effective_dt"},
                 .rows = 15u,
                 .failure = kTwoFluidSuppliedInterfaceStateText},
                {.flags = {"{}.quadrature_point_count", "{}.volume", "{}.mass", "{}.pressure_integral",
                           "{}.mean_pressure", "{}.maximum_quadrature_speed", "{}.kinetic_energy",
                           "{}.pressure_squared_integral", "{}.hydrostatic_residual_squared", "{}.momentum",
                           "{}.mean_velocity", "{}.pressure_gradient_integral", "{}.body_force_density_integral",
                           "{}.hydrostatic_residual_integral"},
                 .rows = 11u,
                 .instances = "sides",
                 .failure = kTwoFluidSuppliedPhaseStateText},
                {.flags = {"prescribed_pressure_jump_error_sq", "prescribed_stress_jump_residual_sq",
                           "prescribed_viscous_traction_jump_error_sq"},
                 .failure = kTwoFluidSuppliedPhaseStateText},
                {.rows = 5u},
            },
            .switch_names = {"require_conservative_phase_momentum_reconciliation", "require_accepted_stage_numerics"},
        });
    return catalogue;
}

/// The evaluation catalogue of the group: the sums of the volume of each phase and of the interface (the evaluation
/// data's moments and frame channels), the values derived from them in today's operand order, and the finalize's
/// checks as ordered calls, each failure the first of today's finalize:
/// - every sum finite (also on each rank before the reduction);
/// - positive two-phase coverage, nonnegative squares and the prescribed targets' applicability;
/// - the jump projection identity (512), the five interface moment bounds and the two jump-integral identities per
///   component (2048), each with its own text;
/// - per phase, negative first, its four moment bounds and its hydrostatic identity int h = int grad p - (rho b) V,
///   within 2048 eps of the largest of 1 and |int h|, |int grad p - rho b V|, |int grad p| and |rho b V|;
/// - the three prescribed-jump expansions, each when its error is present, within 2048 eps of the largest of 1, the
///   observed error and each term of the expansion, with its own text;
/// - every derived value finite.
[[nodiscard]] inline const std::shared_ptr<const FE::systems::RecordCatalogue>& twoFluidStageEvaluationCatalogue()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    using Scale = FE::systems::ChannelTolerance::Scale;
    using Read = FE::systems::ChannelFactor::Read;
    constexpr auto Optional = FE::systems::ChannelPresence::Optional;
    constexpr const char* kNonFiniteSums = "incompressible two-fluid diagnostics produced a non-finite accumulator";
    constexpr const char* kCoverage = "incompressible two-fluid diagnostics require positive two-phase coverage, "
                                      "nonnegative squared measures, and exact target applicability";
    constexpr const char* kNonFiniteState =
        "incompressible two-fluid diagnostics produced a non-finite finalized state";
    static const std::shared_ptr<const FE::systems::RecordCatalogue> catalogue =
        std::make_shared<const FE::systems::RecordCatalogue>(FE::systems::RecordCatalogue{
            .subject = "two-fluid interface evaluation",
            .channels = {
                // The sums of the interface.
                {.name = "snapshot_revision", .positive = true},
                {.name = "transient_penalty_effective_dt", .presence = Optional},
                {.name = "interface_quadrature_points", .positive = true},
                {.name = "interface_measure", .positive = true},
                {.name = "interface_normal_integral", .components = 3},
                {.name = "velocity_jump_sq", .nonnegative = true},
                {.name = "velocity_jump_normal_sq", .nonnegative = true},
                {.name = "velocity_jump_tangential_sq", .nonnegative = true},
                {.name = "negative_normal_flux"},
                {.name = "positive_normal_flux"},
                {.name = "negative_traction_integral", .components = 3},
                {.name = "positive_traction_integral", .components = 3},
                {.name = "traction_jump_integral", .components = 3},
                {.name = "traction_jump_normal_integral"},
                {.name = "traction_jump_sq", .nonnegative = true},
                {.name = "negative_viscous_traction_integral", .components = 3},
                {.name = "positive_viscous_traction_integral", .components = 3},
                {.name = "viscous_traction_jump_integral", .components = 3},
                {.name = "viscous_traction_jump_sq", .nonnegative = true},
                {.name = "pressure_jump_integral"},
                {.name = "pressure_jump_sq", .nonnegative = true},
                {.name = "surface_energy_work"},
                {.name = "nitsche_consistency_work"},
                {.name = "nitsche_adjoint_work"},
                {.name = "nitsche_penalty_work", .nonnegative = true},
                {.name = "prescribed_pressure_jump_error_sq", .presence = Optional},
                {.name = "prescribed_viscous_traction_jump_error_sq", .presence = Optional},
                {.name = "prescribed_stress_jump_residual_sq", .presence = Optional},
                // The sums of a phase's volume.
                {.name = "{}.quadrature_point_count", .positive = true},
                {.name = "{}.volume", .positive = true},
                {.name = "{}.velocity_integral", .components = 3},
                {.name = "{}.velocity_squared_integral", .nonnegative = true},
                {.name = "{}.maximum_velocity_squared", .nonnegative = true},
                {.name = "{}.pressure_integral"},
                {.name = "{}.pressure_squared_integral", .nonnegative = true},
                {.name = "{}.pressure_gradient_integral", .components = 3},
                {.name = "{}.hydrostatic_residual_integral", .components = 3},
                {.name = "{}.hydrostatic_residual_squared", .nonnegative = true},
                // The derived values: the flux jump, the mass fluxes and the mean pressure jump of the interface;
                // each phase's density, mass, momentum, mean velocity, largest speed, kinetic energy, mean pressure
                // and body-force moment.
                {.name = "normal_flux_jump",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"negative_normal_flux"}}}, {.factors = {{"positive_normal_flux"}}}},
                              .signs = {1, -1}}},
                {.name = "negative_mass_flux",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"declared.negative_density"}, {"negative_normal_flux"}}}}}},
                {.name = "positive_mass_flux",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"declared.positive_density"}, {"positive_normal_flux"}}}}}},
                {.name = "mean_pressure_jump",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"pressure_jump_integral"}}, .divisors = {{"interface_measure"}}}}}},
                {.name = "{}.density",
                 .identity = {.rule = Rule::LinearCombination, .terms = {{.factors = {{"declared.{}_density"}}}}}},
                {.name = "{}.mass",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"declared.{}_density"}, {"{}.volume"}}}}}},
                {.name = "{}.momentum",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"declared.{}_density"}, {"{}.velocity_integral", Read::Component}}}},
                              .components = 3},
                 .components = 3},
                {.name = "{}.mean_velocity",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}.velocity_integral", Read::Component}},
                                         .divisors = {{"{}.volume"}}}},
                              .components = 3},
                 .components = 3},
                {.name = "{}.maximum_quadrature_speed",
                 .identity = {.rule = Rule::RootOfMaximum, .terms = {{.factors = {{"{}.maximum_velocity_squared"}}}}}},
                {.name = "{}.kinetic_energy",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.scale = 0.5,
                                         .factors = {{"declared.{}_density"}, {"{}.velocity_squared_integral"}}}}}},
                {.name = "{}.mean_pressure",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"{}.pressure_integral"}}, .divisors = {{"{}.volume"}}}}}},
                {.name = "{}.body_force_density_integral",
                 .identity = {.rule = Rule::LinearCombination,
                              .terms = {{.factors = {{"declared.{}_density"}, {"declared.body_force", Read::Component},
                                                     {"{}.volume"}}}},
                              .components = 3},
                 .components = 3},
            },
            .checks = {
                // The applicability of the prescribed targets and of the transient penalty.
                {.rule = Rule::PresentIff,
                 .operands = {"prescribed_pressure_jump_error_sq", "prescribed_pressure_jump_target"}},
                {.rule = Rule::PresentIff,
                 .operands = {"prescribed_stress_jump_residual_sq", "prescribed_pressure_jump_target",
                              "prescribed_viscous_traction_jump_target"}},
                {.rule = Rule::PresentIff,
                 .operands = {"prescribed_viscous_traction_jump_error_sq", "prescribed_viscous_traction_jump_target"}},
                {.rule = Rule::PresentIff,
                 .operands = {"transient_penalty_effective_dt", "declared.include_transient_penalty"}},
                // The projection identity, the interface moment bounds and the jump-integral identities.
                {.rule = Rule::DifferenceIdentity,
                 .operands = {"velocity_jump_tangential_sq", "velocity_jump_sq", "velocity_jump_normal_sq"},
                 .tolerance = {Tolerance::DifferenceIdentity, 512.0},
                 .failure = "incompressible two-fluid diagnostics global velocity-jump projection identity failed"},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"normal_flux_jump"}, {"normal_flux_jump"}}},
                           {.factors = {{"interface_measure"}, {"velocity_jump_normal_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0},
                 .failure = "incompressible two-fluid diagnostics normal-flux moment bound failed"},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"pressure_jump_integral"}, {"pressure_jump_integral"}}},
                           {.factors = {{"interface_measure"}, {"pressure_jump_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0},
                 .failure = "incompressible two-fluid diagnostics pressure-jump moment bound failed"},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"traction_jump_integral", Read::SquaredNorm}}},
                           {.factors = {{"interface_measure"}, {"traction_jump_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0},
                 .failure = "incompressible two-fluid diagnostics traction-jump moment bound failed"},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"interface_normal_integral", Read::SquaredNorm}}},
                           {.factors = {{"interface_measure"}, {"interface_measure"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0},
                 .failure = "incompressible two-fluid diagnostics interface-normal moment bound failed"},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"viscous_traction_jump_integral", Read::SquaredNorm}}},
                           {.factors = {{"interface_measure"}, {"viscous_traction_jump_sq"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0},
                 .failure = "incompressible two-fluid diagnostics viscous-traction-jump moment bound failed"},
                {.rule = Rule::DifferenceIdentity,
                 .operands = {"traction_jump_integral", "negative_traction_integral", "positive_traction_integral"},
                 .tolerance = {Tolerance::DifferenceIdentity, 2048.0}, .components = 3,
                 .failure = "incompressible two-fluid diagnostics traction-jump integral identity failed"},
                {.rule = Rule::DifferenceIdentity,
                 .operands = {"viscous_traction_jump_integral", "negative_viscous_traction_integral",
                              "positive_viscous_traction_integral"},
                 .tolerance = {Tolerance::DifferenceIdentity, 2048.0}, .components = 3,
                 .failure = "incompressible two-fluid diagnostics viscous-traction-jump integral identity failed"},
                // A phase's moment bounds and hydrostatic identity ("{}" takes the phase name).
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.velocity_integral", Read::SquaredNorm}}},
                           {.factors = {{"{}.volume"}, {"{}.velocity_squared_integral"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.velocity_squared_integral"}}},
                           {.factors = {{"{}.volume"}, {"{}.maximum_velocity_squared"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.pressure_integral"}, {"{}.pressure_integral"}}},
                           {.factors = {{"{}.volume"}, {"{}.pressure_squared_integral"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::MomentBound,
                 .terms = {{.factors = {{"{}.hydrostatic_residual_integral", Read::SquaredNorm}}},
                           {.factors = {{"{}.volume"}, {"{}.hydrostatic_residual_squared"}}}},
                 .tolerance = {Tolerance::MomentBound, 2048.0}},
                {.rule = Rule::LinearCombination, .operands = {"{}.hydrostatic_residual_integral"},
                 .terms = {{.factors = {{"{}.pressure_gradient_integral", Read::Component}}},
                           {.factors = {{"declared.{}_density"}, {"declared.body_force", Read::Component},
                                        {"{}.volume"}}}},
                 .signs = {1, -1},
                 .tolerance = {.kind = Tolerance::Agree, .factor = 2048.0, .scale = Scale::ObservedResultAndTerms},
                 .components = 3},
                // The prescribed-jump expansions (the record catalogue's), within the scale of their terms.
                {.rule = Rule::LinearCombination, .operands = {"prescribed_pressure_jump_error_sq"},
                 .terms = {{.factors = {{"pressure_jump_sq"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_pressure_jump"}, {"pressure_jump_integral"}}},
                           {.factors = {{"declared.prescribed_pressure_jump"}, {"declared.prescribed_pressure_jump"},
                                        {"interface_measure"}}}},
                 .signs = {1, -1, 1},
                 .tolerance = {.kind = Tolerance::Agree, .factor = 2048.0, .scale = Scale::ObservedAndTerms},
                 .failure = "incompressible two-fluid diagnostics prescribed-pressure-jump moment identity failed"},
                {.rule = Rule::LinearCombination, .operands = {"prescribed_viscous_traction_jump_error_sq"},
                 .terms = {{.factors = {{"viscous_traction_jump_sq"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_viscous_traction_jump", Read::Dot,
                                                        "viscous_traction_jump_integral"}}},
                           {.factors = {{"declared.prescribed_viscous_traction_jump", Read::SquaredNorm},
                                        {"interface_measure"}}}},
                 .signs = {1, -1, 1},
                 .tolerance = {.kind = Tolerance::Agree, .factor = 2048.0, .scale = Scale::ObservedAndTerms},
                 .failure =
                     "incompressible two-fluid diagnostics prescribed-viscous-traction-jump moment identity failed"},
                {.rule = Rule::LinearCombination, .operands = {"prescribed_stress_jump_residual_sq"},
                 .terms = {{.factors = {{"traction_jump_sq"}}},
                           {.factors = {{"declared.prescribed_viscous_traction_jump", Read::SquaredNorm},
                                        {"interface_measure"}}},
                           {.factors = {{"declared.prescribed_pressure_jump"}, {"declared.prescribed_pressure_jump"},
                                        {"interface_measure"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_viscous_traction_jump", Read::Dot,
                                                        "traction_jump_integral"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_pressure_jump"},
                                                      {"traction_jump_normal_integral"}}},
                           {.scale = 2.0, .factors = {{"declared.prescribed_pressure_jump"},
                                                      {"declared.prescribed_viscous_traction_jump", Read::Dot,
                                                       "interface_normal_integral"}}}},
                 .signs = {1, 1, 1, -1, 1, -1},
                 .tolerance = {.kind = Tolerance::Agree, .factor = 2048.0, .scale = Scale::ObservedAndTerms},
                 .failure = "incompressible two-fluid diagnostics composed-stress-jump moment identity failed"},
            },
            .check_steps = {
                {.flags = {"interface_measure", "velocity_jump_sq", "velocity_jump_normal_sq",
                           "velocity_jump_tangential_sq", "negative_normal_flux", "positive_normal_flux",
                           "traction_jump_normal_integral", "traction_jump_sq", "viscous_traction_jump_sq",
                           "pressure_jump_integral", "pressure_jump_sq", "surface_energy_work",
                           "nitsche_consistency_work", "nitsche_adjoint_work", "nitsche_penalty_work",
                           "interface_quadrature_points", "interface_normal_integral", "negative_traction_integral",
                           "positive_traction_integral", "traction_jump_integral",
                           "negative_viscous_traction_integral", "positive_viscous_traction_integral",
                           "viscous_traction_jump_integral", "prescribed_stress_jump_residual_sq",
                           "prescribed_pressure_jump_error_sq", "prescribed_viscous_traction_jump_error_sq",
                           "transient_penalty_effective_dt"},
                 .failure = kNonFiniteSums,
                 .finite_only = true},
                {.flags = {"{}.volume", "{}.velocity_squared_integral", "{}.maximum_velocity_squared",
                           "{}.pressure_integral", "{}.pressure_squared_integral", "{}.hydrostatic_residual_squared",
                           "{}.velocity_integral", "{}.pressure_gradient_integral",
                           "{}.hydrostatic_residual_integral"},
                 .instances = "sides",
                 .failure = kNonFiniteSums,
                 .finite_only = true},
                {.flags = {"snapshot_revision", "interface_quadrature_points", "interface_measure",
                           "velocity_jump_sq", "velocity_jump_normal_sq", "velocity_jump_tangential_sq",
                           "traction_jump_sq", "viscous_traction_jump_sq", "pressure_jump_sq", "nitsche_penalty_work"},
                 .rows = 4u,
                 .failure = kCoverage},
                {.flags = {"{}.volume", "{}.quadrature_point_count", "{}.velocity_squared_integral",
                           "{}.maximum_velocity_squared", "{}.pressure_squared_integral",
                           "{}.hydrostatic_residual_squared"},
                 .instances = "sides",
                 .failure = kCoverage},
                {.rows = 8u},
                {.rows = 5u,
                 .instances = "sides",
                 .failure = "incompressible two-fluid diagnostics phase velocity, pressure, or hydrostatic moment "
                            "identity failed"},
                {.rows = 3u},
                {.flags = {"normal_flux_jump", "negative_mass_flux", "positive_mass_flux", "mean_pressure_jump"},
                 .failure = kNonFiniteState,
                 .finite_only = true},
                {.flags = {"{}.mass", "{}.momentum", "{}.mean_velocity", "{}.maximum_quadrature_speed",
                           "{}.kinetic_energy", "{}.mean_pressure", "{}.hydrostatic_residual_squared",
                           "{}.pressure_integral", "{}.pressure_gradient_integral", "{}.body_force_density_integral",
                           "{}.hydrostatic_residual_integral"},
                 .instances = "sides",
                 .failure = kNonFiniteState,
                 .finite_only = true},
            },
        });
    return catalogue;
}

/// How the group is evaluated (FE::level_set::evaluateTwoSidedStages): on a phase-volume point the phase's velocity
/// value, pressure value and pressure gradient, on an interface point both phases' velocity values and gradients and
/// pressure values, in the evaluation order of the record; the velocity and pressure jumps; the point law; the sums
/// of the interface and of each phase's volume (twoFluidStageEvaluationCatalogue's names); the time word, the
/// effective step of the transient penalty under include_transient_penalty; the prescribed targets as declared; the
/// sums' finiteness (the evaluation catalogue's first two steps) also on each rank before the reduction; and the
/// phase-integral audit of each phase's momentum (its density, volume, mass, momentum and largest speed).
[[nodiscard]] inline const std::shared_ptr<const FE::level_set::TwoSidedEvaluationData>& twoFluidStageEvaluation()
{
    using FE::interfaces::frameQuantity;
    using FE::interfaces::jumpPart;
    using FE::interfaces::lawOutput;
    using FE::interfaces::slotGradient;
    using FE::interfaces::slotValue;
    using Q = FE::interfaces::SnapshotFrameQuantity;
    using K = FE::interfaces::SampleMomentKind;
    using P = FE::interfaces::SnapshotJumpPart;
    using D = FE::interfaces::SnapshotSlotData;
    using S = TwoFluidStageSlot;
    using O = TwoFluidLawOutput;
    constexpr auto trace = FE::interfaces::SnapshotFrameKind::TwoSidedTrace;
    constexpr auto volume = FE::interfaces::SnapshotFrameKind::Volume;
    constexpr auto negative = FE::geometry::CutIntegrationSide::Negative;
    constexpr auto positive = FE::geometry::CutIntegrationSide::Positive;
    static const std::shared_ptr<const FE::level_set::TwoSidedEvaluationData> data =
        std::make_shared<const FE::level_set::TwoSidedEvaluationData>(FE::level_set::TwoSidedEvaluationData{
            .volume_reads = {{S::negative_velocity, D::Value}, {S::negative_pressure, D::Value},
                             {S::negative_pressure, D::Gradient}, {S::positive_velocity, D::Value},
                             {S::positive_pressure, D::Value}, {S::positive_pressure, D::Gradient}},
            .trace_reads = {{S::negative_velocity, D::Value}, {S::positive_velocity, D::Value},
                            {S::negative_velocity, D::Gradient}, {S::positive_velocity, D::Gradient},
                            {S::negative_pressure, D::Value}, {S::positive_pressure, D::Value}},
            .jump_pairs = {{S::negative_velocity, S::positive_velocity}, {S::negative_pressure, S::positive_pressure}},
            .slot_texts = {{"[svMultiPhysics::Application] Two-fluid negative-phase stage", "velocity"},
                           {"[svMultiPhysics::Application] Two-fluid negative-phase stage", ""},
                           {"[svMultiPhysics::Application] Two-fluid positive-phase stage", "velocity"},
                           {"[svMultiPhysics::Application] Two-fluid positive-phase stage", ""}},
            .law_output_count = O::count,
            .moments = {
                {{trace, frameQuantity(Q::Normal), K::Integral}, "interface_normal_integral"},
                {{trace, jumpPart(0, P::SquaredNorm), K::Integral}, "velocity_jump_sq"},
                {{trace, jumpPart(0, P::NormalPartSquared), K::Integral}, "velocity_jump_normal_sq"},
                {{trace, jumpPart(0, P::TangentialRemainder), K::Integral}, "velocity_jump_tangential_sq"},
                {{trace, slotValue(S::negative_velocity, 3), K::NormalComponent}, "negative_normal_flux"},
                {{trace, slotValue(S::positive_velocity, 3), K::NormalComponent}, "positive_normal_flux"},
                {{trace, lawOutput(O::negative_traction, 3), K::Integral}, "negative_traction_integral"},
                {{trace, lawOutput(O::positive_traction, 3), K::Integral}, "positive_traction_integral"},
                {{trace, lawOutput(O::traction_jump, 3), K::Integral}, "traction_jump_integral"},
                {{trace, lawOutput(O::traction_jump, 3), K::NormalComponent}, "traction_jump_normal_integral"},
                {{trace, lawOutput(O::traction_jump, 3), K::SquaredNorm}, "traction_jump_sq"},
                {{trace, lawOutput(O::negative_viscous_traction, 3), K::Integral},
                 "negative_viscous_traction_integral"},
                {{trace, lawOutput(O::positive_viscous_traction, 3), K::Integral},
                 "positive_viscous_traction_integral"},
                {{trace, lawOutput(O::viscous_traction_jump, 3), K::Integral}, "viscous_traction_jump_integral"},
                {{trace, lawOutput(O::viscous_traction_jump, 3), K::SquaredNorm}, "viscous_traction_jump_sq"},
                {{trace, jumpPart(1, P::Jump, 1), K::Integral}, "pressure_jump_integral"},
                {{trace, jumpPart(1, P::Jump, 1), K::SquaredNorm}, "pressure_jump_sq"},
                {{trace, lawOutput(O::surface_energy_density), K::Integral}, "surface_energy_work"},
                {{trace, lawOutput(O::nitsche_consistency_density), K::Integral}, "nitsche_consistency_work"},
                {{trace, lawOutput(O::nitsche_adjoint_density), K::Integral}, "nitsche_adjoint_work"},
                {{trace, lawOutput(O::nitsche_penalty_density), K::Integral}, "nitsche_penalty_work"},
                {{trace, lawOutput(O::prescribed_pressure_jump_error_squared), K::Integral},
                 "prescribed_pressure_jump_error_sq", {"prescribed_pressure_jump"}},
                {{trace, lawOutput(O::prescribed_viscous_traction_jump_error_squared), K::Integral},
                 "prescribed_viscous_traction_jump_error_sq", {"prescribed_viscous_traction_jump"}},
                {{trace, lawOutput(O::prescribed_stress_jump_residual_squared), K::Integral},
                 "prescribed_stress_jump_residual_sq", {"prescribed_pressure_jump", "prescribed_viscous_traction_jump"}},
                {{volume, slotValue(S::negative_velocity, 3), K::Integral, negative}, "negative.velocity_integral"},
                {{volume, slotValue(S::negative_velocity, 3), K::SquaredNorm, negative},
                 "negative.velocity_squared_integral"},
                {{volume, slotValue(S::negative_velocity, 3), K::MaximumSquaredNorm, negative},
                 "negative.maximum_velocity_squared"},
                {{volume, slotValue(S::negative_pressure, 1), K::Integral, negative}, "negative.pressure_integral"},
                {{volume, slotValue(S::negative_pressure, 1), K::SquaredNorm, negative},
                 "negative.pressure_squared_integral"},
                {{volume, slotGradient(S::negative_pressure), K::Integral, negative},
                 "negative.pressure_gradient_integral"},
                {{volume, lawOutput(O::hydrostatic_residual, 3), K::Integral, negative},
                 "negative.hydrostatic_residual_integral"},
                {{volume, lawOutput(O::hydrostatic_residual, 3), K::SquaredNorm, negative},
                 "negative.hydrostatic_residual_squared"},
                {{volume, slotValue(S::positive_velocity, 3), K::Integral, positive}, "positive.velocity_integral"},
                {{volume, slotValue(S::positive_velocity, 3), K::SquaredNorm, positive},
                 "positive.velocity_squared_integral"},
                {{volume, slotValue(S::positive_velocity, 3), K::MaximumSquaredNorm, positive},
                 "positive.maximum_velocity_squared"},
                {{volume, slotValue(S::positive_pressure, 1), K::Integral, positive}, "positive.pressure_integral"},
                {{volume, slotValue(S::positive_pressure, 1), K::SquaredNorm, positive},
                 "positive.pressure_squared_integral"},
                {{volume, slotGradient(S::positive_pressure), K::Integral, positive},
                 "positive.pressure_gradient_integral"},
                {{volume, lawOutput(O::hydrostatic_residual, 3), K::Integral, positive},
                 "positive.hydrostatic_residual_integral"},
                {{volume, lawOutput(O::hydrostatic_residual, 3), K::SquaredNorm, positive},
                 "positive.hydrostatic_residual_squared"},
            },
            .frames = {{{"negative.quadrature_point_count", "negative.volume"},
                        {"positive.quadrature_point_count", "positive.volume"},
                        {"interface_quadrature_points", "interface_measure"}}},
            .snapshot_revision = "snapshot_revision",
            .time_word = "transient_penalty_effective_dt",
            .time_word_switch = "include_transient_penalty",
            .declared_as_is = {{"prescribed_pressure_jump", "prescribed_pressure_jump_target"},
                               {"prescribed_viscous_traction_jump", "prescribed_viscous_traction_jump_target"}},
            .sides = {std::string(kTwoFluidPhaseNames[0]), std::string(kTwoFluidPhaseNames[1])},
            .local_check_steps = 2u,
            .audit_channels = {.coefficient = "{}.density",
                               .measure = "{}.volume",
                               .weighted_measure = "{}.mass",
                               .integral = "{}.momentum",
                               .maximum_pointwise_norm = "{}.maximum_quadrature_speed"},
        });
    return data;
}

// ---------------------------------------------------------------------------
// The level-set maintenance ledger: the interface channels, the record they read, the account endpoint, the texts
// ---------------------------------------------------------------------------

/// The text of a maintenance value whose provenance, measures or scalars are invalid (the ledger's provenance check
/// and the interface channels' first check step).
inline constexpr const char* kMaintenanceLedgerValuesInvalid =
    "Level-set maintenance work values require unique ordered markers, complete snapshot and cut-topology "
    "revisions, nonnegative measures and surface energy, and finite scalars.";

/// The channels of one interface's maintenance value (FE::level_set::InterfaceChannelValues::values), in the order of
/// its canonical words, each read from maintenanceLedgerRecordSource(); its checks in the order of the four steps
/// (flags and three presence rows; the owner channels; the powers' presence; the powers' flags).
[[nodiscard]] inline FE::systems::RecordCatalogue maintenanceLedgerInterfaceChannels()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    constexpr auto kOwner = FE::systems::ChannelPresence::SingleOwner;
    const auto reads = [](const char* channel) {
        return FE::systems::ChannelReadout{.record = "level-set maintenance interface source", .channel = channel};
    };
    const auto term = [](const char* channel) { return FE::systems::ChannelTerm{.factors = {{channel}}}; };
    constexpr const char* kOwnerChannelsInvalid =
        "Level-set maintenance modeled stored-energy channels are invalid or inconsistent.";
    constexpr const char* kOwnerChannelsTogether =
        "Level-set maintenance active-volume energy channels must be supplied together.";
    return FE::systems::RecordCatalogue{
        .subject = "level-set maintenance interface value",
        .channels = {
            {.name = "active_measure", .nonnegative = true, .readout = reads("liquid_volume")},
            {.name = "liquid_gas_area", .nonnegative = true, .readout = reads("liquid_gas_area")},
            {.name = "wetted_wall_area", .nonnegative = true, .readout = reads("wetted_wall_area")},
            {.name = "contact_measure", .nonnegative = true, .readout = reads("contact_measure")},
            {.name = "surface_energy", .nonnegative = true, .readout = reads("liquid_gas_surface_energy")},
            {.name = "young_wall_energy", .readout = reads("young_wall_energy")},
            {.name = "volume_constraint_potential", .readout = reads("volume_constraint_potential")},
            {.name = "total_potential", .readout = reads("total_potential")},
            {.name = "kinetic_energy", .nonnegative = true, .presence = kOwner, .readout = reads("kinetic_energy")},
            {.name = "gravitational_energy", .presence = kOwner, .readout = reads("gravitational_energy")},
            {.name = "gravitational_potential_power", .presence = kOwner,
             .readout = reads("gravitational_potential_power")},
            {.name = "surface_wall_potential_power", .presence = kOptional,
             .readout = reads("surface_wall_potential_power")},
            {.name = "volume_constraint_potential_power", .presence = kOptional,
             .readout = reads("endpoint_volume_constraint_power")},
            {.name = "bulk_viscous_dissipation_rate", .nonnegative = true, .presence = kOwner,
             .readout = reads("bulk_viscous_dissipation_rate")},
            {.name = "external_pressure_power", .presence = kOptional, .readout = reads("exterior_pressure_power")},
            {.name = "modeled_stored_energy", .finite = false, .presence = kOwner,
             .readout = reads("modeled_stored_energy")},
        },
        .checks = {
            {.rule = Rule::LinearCombination, .operands = {"total_potential"},
             .terms = {term("surface_energy"), term("young_wall_energy"), term("volume_constraint_potential")},
             .tolerance = {Tolerance::Agree, 64.0},
             .failure = "Level-set maintenance total potential must equal the surface, Young-wall, and "
                        "volume-constraint contributions."},
            {.rule = Rule::PresentIff, .operands = {"gravitational_energy", "kinetic_energy"},
             .failure = kOwnerChannelsTogether},
            {.rule = Rule::PresentIff, .operands = {"gravitational_potential_power", "kinetic_energy"},
             .failure = kOwnerChannelsTogether},
            {.rule = Rule::PresentIff, .operands = {"modeled_stored_energy", "kinetic_energy"},
             .failure = kOwnerChannelsTogether},
            {.rule = Rule::LinearCombination, .operands = {"modeled_stored_energy"},
             .terms = {term("kinetic_energy"), term("gravitational_energy"), term("surface_energy"),
                       term("young_wall_energy")},
             .tolerance = {Tolerance::Agree, 64.0}, .failure = kOwnerChannelsInvalid},
            {.rule = Rule::PresentIff, .operands = {"volume_constraint_potential_power", "surface_wall_potential_power"},
             .failure = "Level-set maintenance endpoint functional-power channels must be supplied together."},
        },
        .check_steps = {
            {.flags = {"active_measure", "liquid_gas_area", "wetted_wall_area", "contact_measure", "surface_energy",
                       "young_wall_energy", "volume_constraint_potential", "total_potential"},
             .rows = 4u, .failure = kMaintenanceLedgerValuesInvalid},
            {.flags = {"kinetic_energy", "gravitational_energy", "gravitational_potential_power"}, .rows = 1u,
             .failure = kOwnerChannelsInvalid},
            {.rows = 1u},
            {.flags = {"surface_wall_potential_power", "volume_constraint_potential_power",
                       "bulk_viscous_dissipation_rate", "external_pressure_power"},
             .failure = "Level-set maintenance endpoint power or dissipation channels are invalid."},
        },
        .optional_words = FE::OptionalWordForm::Fixed,
    };
}

/// The functional-group record channels a maintenance value and a group's energy endpoint read
/// (freeSurfaceFunctionalGroupCatalogue() and freeSurfaceContactStageCatalogue() names; the active-volume owner's
/// values are held by its record alone), then the two it derives, each in the producer's operand order.
[[nodiscard]] inline FE::systems::RecordCatalogue maintenanceLedgerRecordSource()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    constexpr auto kOwner = FE::systems::ChannelPresence::SingleOwner;
    const auto term = [](const char* channel) { return FE::systems::ChannelTerm{.factors = {{channel}}}; };
    return FE::systems::RecordCatalogue{
        .subject = "level-set maintenance interface source",
        .channels = {
            {.name = "liquid_volume"}, {.name = "liquid_gas_area"}, {.name = "wetted_wall_area"},
            {.name = "contact_measure"}, {.name = "liquid_gas_surface_energy"}, {.name = "young_wall_energy"},
            {.name = "volume_constraint_potential"}, {.name = "total_potential"},
            {.name = "kinetic_energy", .presence = kOwner}, {.name = "gravitational_energy", .presence = kOwner},
            {.name = "gravitational_potential_power", .presence = kOwner},
            {.name = "endpoint_volume_constraint_power", .presence = kOptional},
            {.name = "bulk_viscous_dissipation_rate", .presence = kOptional},
            {.name = "exterior_pressure_power", .presence = kOptional},
            {.name = "backward_euler_kinetic_before_on_endpoint_domain", .presence = kOptional},
            {.name = "backward_euler_time_discretization_loss", .presence = kOptional},
            {.name = "energy_law_kinetic_transport_input", .presence = kOptional},
            {.name = "contact_stage_line_friction_dissipation", .presence = kOptional},
            {.name = "contact_stage_wall_slip_dissipation", .presence = kOptional},
            {.name = "surface_wall_potential_power",
             .identity = {.rule = Rule::LinearCombination,
                          .terms = {term("endpoint_liquid_gas_surface_energy_power"),
                                    term("endpoint_young_wall_energy_power")}},
             .presence = kOptional},
            {.name = "modeled_stored_energy",
             .identity = {.rule = Rule::LinearCombination,
                          .terms = {term("active_volume_total_energy"), term("liquid_gas_surface_energy"),
                                    term("young_wall_energy")}},
             .presence = kOptional},
            {.name = "surface_wall_energy",
             .identity = {.rule = Rule::LinearCombination,
                          .terms = {term("liquid_gas_surface_energy"), term("young_wall_energy")}}},
        },
    };
}

/// The channels of an accepted step's maintenance endpoint, each read from the interface channels over the values of
/// one row side, but for the account channel (FE::level_set::interfaceAccountTotal).
[[nodiscard]] inline FE::systems::RecordCatalogue maintenanceLedgerEndpoint()
{
    using Reduction = FE::systems::ChannelReadout::Reduction;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    constexpr const char* kSource = "level-set maintenance interface value";
    constexpr const char* kNotFinite = "Accepted-step maintenance endpoint energy sums are not finite.";
    constexpr const char* kTwoOwners =
        "An accepted-step maintenance endpoint has more than one active-volume energy owner.";
    const auto sum = [&](const char* channel, Reduction reduction) {
        return FE::systems::ChannelReadout{
            .record = kSource, .channel = channel, .reduction = reduction, .non_finite = kNotFinite};
    };
    const auto owner = [&](const char* channel, const char* failure) {
        return FE::systems::ChannelReadout{
            .record = kSource, .channel = channel, .reduction = Reduction::OwnerValue, .failure = failure};
    };
    return FE::systems::RecordCatalogue{
        .subject = "level-set maintenance account endpoint",
        .channels = {
            {.name = "liquid_gas_surface_energy", .readout = sum("surface_energy", Reduction::SumOverRows)},
            {.name = "solid_liquid_wall_energy", .readout = sum("young_wall_energy", Reduction::SumOverRows)},
            {.name = "kinetic_energy", .presence = kOptional, .readout = owner("kinetic_energy", kTwoOwners)},
            {.name = "gravitational_energy", .presence = kOptional,
             .readout = owner("gravitational_energy", kTwoOwners)},
            {.name = "gravitational_potential_power", .presence = kOptional,
             .readout = owner("gravitational_potential_power", kTwoOwners)},
            {.name = "surface_wall_potential_power", .presence = kOptional,
             .readout = sum("surface_wall_potential_power", Reduction::SumIfComplete)},
            {.name = "volume_constraint_potential_power", .presence = kOptional,
             .readout = sum("volume_constraint_potential_power", Reduction::SumIfComplete)},
            {.name = "external_pressure_power", .presence = kOptional,
             .readout = sum("external_pressure_power", Reduction::SumIfComplete)},
            {.name = "bulk_viscous_dissipation_rate", .presence = kOptional,
             .readout = owner("bulk_viscous_dissipation_rate",
                              "An accepted-step maintenance endpoint has more than one bulk-dissipation owner.")},
            {.name = "modeled_stored_energy", .presence = kOptional},
        },
    };
}

// ---------------------------------------------------------------------------
// The physical endpoint channels of the accepted-step maintenance account
// (map entry R2.139): the inputs they read, then the channels derived from
// the account's post-transport endpoint ("post_transport.<member>") and the
// preceding accepted energies, each absent when a value it reads is absent
// ---------------------------------------------------------------------------

/// A post-transport endpoint, a finite positive duration and finite preceding energies.
[[nodiscard]] inline std::span<const FE::systems::ChannelDeclaration> maintenancePhysicalEndpointInputs()
{
    static const std::array<FE::systems::ChannelDeclaration, 4> channels{{
        {.name = "post_transport.algebraic_state_revision", .finite = false},
        {.name = "dt", .positive = true},
        {.name = "preceding_gravitational_energy", .presence = FE::systems::ChannelPresence::Optional},
        {.name = "preceding_surface_wall_energy", .presence = FE::systems::ChannelPresence::Optional},
    }};
    return channels;
}

/// The channels in derive order (each coupling work after its energy change), finite when present and the
/// dissipation nonnegative: the energy changes since the preceding accepted group, the coupling works (the change
/// minus dt times the potential power: the duration times the step-mean rate), the dissipation and the exterior work
/// (dt times the step-mean power).  FE::level_set::maintenanceStepEndpointChannels derives them through the schema.
[[nodiscard]] inline std::span<const FE::systems::ChannelDeclaration> maintenancePhysicalEndpointChannels()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    static const std::array<FE::systems::ChannelDeclaration, 6> channels{{
        {.name = "surface_wall_energy_change",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"post_transport.liquid_gas_surface_energy"}}},
                                {.factors = {{"post_transport.solid_liquid_wall_energy"}}},
                                {.factors = {{"preceding_surface_wall_energy"}}}},
                      .signs = {1, 1, -1}},
         .presence = kOptional},
        {.name = "surface_transport_coupling_work",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"surface_wall_energy_change"}}},
                                {.factors = {{"dt"}, {"post_transport.surface_wall_potential_power"}}}},
                      .signs = {1, -1}},
         .presence = kOptional},
        {.name = "gravitational_energy_change",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"post_transport.gravitational_energy"}}},
                                {.factors = {{"preceding_gravitational_energy"}}}},
                      .signs = {1, -1}},
         .presence = kOptional},
        {.name = "gravitational_transport_coupling_work",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"gravitational_energy_change"}}},
                                {.factors = {{"dt"}, {"post_transport.gravitational_potential_power"}}}},
                      .signs = {1, -1}},
         .presence = kOptional},
        {.name = "bulk_viscous_dissipation_rate", .nonnegative = true,
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"post_transport.bulk_viscous_dissipation_rate"}}}}},
         .presence = kOptional},
        {.name = "external_pressure_work",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"dt"}, {"post_transport.external_pressure_power"}}}}},
         .presence = kOptional},
    }};
    return channels;
}

/// The step work of each residual-work channel, the channels in their order (one row).
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceResidualWorkRecord()
{
    using free_surface::residualWorkChannelNames;
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface residual work",
        .channels = {{.name = std::string(residualWorkChannelNames[0])},
                     {.name = std::string(residualWorkChannelNames[1])},
                     {.name = std::string(residualWorkChannelNames[2])},
                     {.name = std::string(residualWorkChannelNames[3])},
                     {.name = std::string(residualWorkChannelNames[4])},
                     {.name = std::string(residualWorkChannelNames[5])},
                     {.name = std::string(residualWorkChannelNames[6])}}};
    return record;
}

/// The level-set maintenance ledger's schema: the catalogues above, the potential and account channels, the texts
/// that name them, the R2.144, R2.143 and R2.135 layouts, and the R2.139 inputs, channels and residual works.
[[nodiscard]] inline const std::shared_ptr<const FE::level_set::MaintenanceLedgerSchema>& maintenanceLedgerSchema()
{
    static const std::shared_ptr<const FE::level_set::MaintenanceLedgerSchema> schema =
        std::make_shared<const FE::level_set::MaintenanceLedgerSchema>(FE::level_set::MaintenanceLedgerSchema{
            .interface_channels = maintenanceLedgerInterfaceChannels(),
            .record_source = maintenanceLedgerRecordSource(),
            .endpoint = maintenanceLedgerEndpoint(),
            .potential_channel = "total_potential",
            .account_channel = "modeled_stored_energy",
            .texts =
                {
                    .values_invalid = kMaintenanceLedgerValuesInvalid,
                    .several_account_owners = "Level-set maintenance modeled energy requires at most one "
                                              "active-volume owner across all interface functionals.",
                    .account_owners_multiple =
                        "Level-set maintenance modeled energy has multiple active-volume owners.",
                    .account_total_not_finite = "Level-set maintenance total modeled stored energy is not finite.",
                    .row_ownership_changed = "Level-set maintenance modeled-energy, endpoint-power, dissipation, and "
                                             "exterior-work ownership cannot change within a row.",
                    .row_account_owner_changed =
                        "Level-set maintenance active-volume ownership cannot change within a row.",
                    .row_account_change_not_finite =
                        "Level-set maintenance modeled-energy numerical work is not finite.",
                    .empty_substage_publishes_account =
                        "A zero-row accepted-step maintenance substage cannot publish modeled-energy values.",
                    .substage_account_availability_differs =
                        "An accepted-step maintenance substage must publish matching diagnostic and accepted "
                        "modeled-energy availability.",
                    .substage_account_values_differ =
                        "An accepted-step maintenance substage has inconsistent modeled-energy values.",
                    .numerical_maintenance_total_differs = "An accepted-step maintenance attempt has an inconsistent "
                                                           "numerical-maintenance modeled-energy total.",
                    .aggregate_account_availability_differs =
                        "An accepted-step maintenance attempt has inconsistent aggregate modeled-energy availability.",
                    .aggregate_account_values_differ =
                        "An accepted-step maintenance attempt has inconsistent aggregate modeled-energy values.",
                    .residual_without_endpoints = "An accepted-step maintenance row sum is available without both "
                                                  "modeled-energy endpoints.",
                    .transport_residual_too_large = "Accepted-step physical Transport work does not telescope to its "
                                                    "modeled-energy endpoints.",
                    .numerical_maintenance_residual_too_large = "Accepted-step numerical-maintenance work does not "
                                                                "telescope to its modeled-energy endpoints.",
                    .substage_account_sum_not_finite = "Accepted-step maintenance modeled-energy sum is not finite.",
                    .endpoint_inputs_invalid = "Physical endpoint energy channels require a complete post-Transport "
                                               "endpoint, positive duration, and finite preceding energies.",
                    .endpoint_channels_invalid =
                        "Physical endpoint energy-channel evaluation is not finite or has negative dissipation.",
                },
            .row_layout = levelSetMaintenanceWorkRowRecordLayout(),
            .attempt_layout = levelSetMaintenanceWorkAttemptRecordLayout(),
            .account_layout = levelSetMaintenanceAcceptedStepEnergyRecordLayout(),
            .endpoint_inputs = {maintenancePhysicalEndpointInputs().begin(), maintenancePhysicalEndpointInputs().end()},
            .endpoint_channels = {maintenancePhysicalEndpointChannels().begin(),
                                  maintenancePhysicalEndpointChannels().end()},
            .residual_work_record = freeSurfaceResidualWorkRecord(),
            .residual_work_suffix = "_work",
            .residual_work_list = "residual_work",
        });
    return schema;
}

/// The position of each channel of maintenanceLedgerSchema()->interface_channels in a row
/// (FE::level_set::InterfaceChannelValues::values), in the catalogue's declared order.
struct MaintenanceLedgerInterfaceChannel {
    enum : std::size_t {
        active_measure, liquid_gas_area, wetted_wall_area, contact_measure, surface_energy, young_wall_energy,
        volume_constraint_potential, total_potential, kinetic_energy, gravitational_energy,
        gravitational_potential_power, surface_wall_potential_power, volume_constraint_potential_power,
        bulk_viscous_dissipation_rate, external_pressure_power, modeled_stored_energy, count
    };
};

/// The position of each channel of maintenanceLedgerSchema()->endpoint in an endpoint row
/// (FE::level_set::MaintenanceStepAccount::Endpoint::values), in the catalogue's declared order.
struct MaintenanceLedgerEndpointChannel {
    enum : std::size_t {
        liquid_gas_surface_energy, solid_liquid_wall_energy, kinetic_energy, gravitational_energy,
        gravitational_potential_power, surface_wall_potential_power, volume_constraint_potential_power,
        external_pressure_power, bulk_viscous_dissipation_rate, modeled_stored_energy, count
    };
};

// ---------------------------------------------------------------------------
// The free-surface energy balance: the records its channels read, its channels
// ---------------------------------------------------------------------------

/// The texts of an accepted group's energy endpoint: a group without records, a record off the group's endpoint or
/// without its stored energy, not exactly one active-volume owner, and an inadmissible value.
inline constexpr const char* kFreeSurfaceEnergyEndpointEmpty =
    "A free-surface energy endpoint requires one nonempty accepted functional group.";
inline constexpr const char* kFreeSurfaceEnergyEndpointInconsistent =
    "Accepted free-surface energy endpoint records have inconsistent metadata, provenance, or stored energy.";
inline constexpr const char* kFreeSurfaceEnergyEndpointOwner =
    "A complete one-phase free-surface energy endpoint requires exactly one active-volume owner.";
inline constexpr const char* kFreeSurfaceEnergyEndpointInadmissible =
    "The accepted free-surface energy endpoint contains a nonfinite or inadmissible value.";

/// One accepted functional group's energies, powers and rates (one row per group), read from its records: the
/// active-volume owner's energies, and its dissipation in the owner's row; the surface and wall energies summed over
/// every record; the endpoint powers summed when every record has them; the stage dissipations summed over the records
/// evaluated at a stage.  Each value finite, the kinetic and surface energies and the dissipations not negative.
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceEnergyEndpointRecord()
{
    using Reduction = FE::systems::ChannelReadout::Reduction;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    constexpr const char* kSource = "level-set maintenance interface source";
    const auto owner = [&](const char* channel, const char* rows_with = "") {
        return FE::systems::ChannelReadout{.record = kSource, .channel = channel, .reduction = Reduction::OwnerValue,
                                           .failure = kFreeSurfaceEnergyEndpointOwner, .rows_with = rows_with};
    };
    const auto sum = [&](const char* channel, Reduction reduction, const char* failure, const char* rows_with = "") {
        return FE::systems::ChannelReadout{.record = kSource, .channel = channel, .reduction = reduction,
                                           .failure = failure, .non_finite = kFreeSurfaceEnergyEndpointInadmissible,
                                           .rows_with = rows_with};
    };
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface accepted energy endpoint",
        .channels = {
            {.name = "kinetic_energy", .nonnegative = true, .readout = owner("kinetic_energy")},
            {.name = "gravitational_energy", .readout = owner("gravitational_energy")},
            {.name = "gravitational_potential_power", .readout = owner("gravitational_potential_power")},
            {.name = "liquid_gas_surface_energy", .nonnegative = true,
             .readout =
                 sum("liquid_gas_surface_energy", Reduction::SumOverRows, kFreeSurfaceEnergyEndpointInconsistent)},
            {.name = "solid_liquid_wall_energy",
             .readout = sum("young_wall_energy", Reduction::SumOverRows, kFreeSurfaceEnergyEndpointInconsistent)},
            {.name = "surface_wall_potential_power", .presence = kOptional,
             .readout = sum("surface_wall_potential_power", Reduction::SumIfComplete, "")},
            {.name = "bulk_viscous_dissipation_rate", .nonnegative = true, .presence = kOptional,
             .readout = owner("bulk_viscous_dissipation_rate", "kinetic_energy")},
            {.name = "external_pressure_power", .presence = kOptional,
             .readout = sum("exterior_pressure_power", Reduction::SumIfComplete, "")},
            {.name = "navier_slip_dissipation_rate", .nonnegative = true,
             .readout = sum("contact_stage_wall_slip_dissipation", Reduction::SumIfComplete, "",
                            "contact_stage_wall_slip_dissipation")},
            {.name = "line_friction_dissipation_rate", .nonnegative = true,
             .readout = sum("contact_stage_line_friction_dissipation", Reduction::SumIfComplete, "",
                            "contact_stage_line_friction_dissipation")}}};
    return record;
}

/// The endpoint-difference kinetic work of the accepted endpoint (one row), read from the owner's record.
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceKineticWorkRecord()
{
    const auto owner = [](const char* channel) {
        return FE::systems::ChannelReadout{.record = "level-set maintenance interface source", .channel = channel,
                                           .reduction = FE::systems::ChannelReadout::Reduction::OwnerValue,
                                           .failure = kFreeSurfaceEnergyEndpointOwner, .rows_with = "kinetic_energy"};
    };
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface backward-Euler kinetic work",
        .channels = {{.name = "kinetic_energy_before_on_endpoint_domain",
                      .readout = owner("energy_law_kinetic_transport_input")},
                     {.name = "time_discretization_loss",
                      .readout = owner("backward_euler_time_discretization_loss")}}};
    return record;
}

/// The position of each channel of freeSurfaceEnergyEndpointRecord() and freeSurfaceKineticWorkRecord() in a row, in
/// the records' declared order.
struct FreeSurfaceEnergyEndpointRecordChannel {
    enum : std::size_t {
        kinetic_energy, gravitational_energy, gravitational_potential_power, liquid_gas_surface_energy,
        solid_liquid_wall_energy, surface_wall_potential_power, bulk_viscous_dissipation_rate,
        external_pressure_power, navier_slip_dissipation_rate, line_friction_dissipation_rate, count
    };
};
struct FreeSurfaceKineticWorkRecordChannel {
    enum : std::size_t { kinetic_energy_before_on_endpoint_domain, time_discretization_loss, count };
};

/// The channels in summation and log order (5 stored, 3 rates, 4 external and 17 numerical works), each read from a
/// record above by its readout or supplied by the candidate, each with its declared source but for the residual works
/// (their declarations' owners) and the boundary's coverage channels (the coverage's owner).  The two stage
/// dissipations and the aggregation work key their sources on a run fact.  The identities are signed sums over the
/// ledger's staged values and their inputs, a rate P entering as {dt, P} (the duration times the step-mean rate): the
/// exterior-pressure work dt P, the kinetic domain transport (kinetic energy before on the endpoint domain less the
/// kinetic energy before), the gravitational and surface/wall couplings (the physical-endpoint energies less those
/// before, less dt times the endpoint power).
[[nodiscard]] inline std::array<std::vector<FE::systems::ChannelDeclaration>, 4> freeSurfaceEnergyChannels()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Readout = FE::systems::ChannelReadout;
    using Source = FE::systems::DeclaredChannelSource;
    constexpr auto kProduced = FE::systems::EnergyChannelApplicability::Produced;
    constexpr auto kNotApplicable = FE::systems::EnergyChannelApplicability::NotApplicable;
    const auto term = [](std::vector<FE::systems::ChannelFactor> factors) {
        return FE::systems::ChannelTerm{.factors = std::move(factors)};
    };
    const auto produced = [](const char* owner) {
        return Source{.source = {.applicability = kProduced, .owner = owner}};
    };
    const auto inapplicable = [](const char* owner) {
        return Source{.source = {.applicability = kNotApplicable, .owner = owner}};
    };
    const auto keyed = [](std::string_view fact, const char* owner, const char* otherwise) {
        return Source{.source = {.applicability = kProduced, .owner = owner}, .fact = std::string(fact),
                      .source_otherwise = {.applicability = kNotApplicable, .owner = otherwise}};
    };
    constexpr const char* kStoredEnergy = "FreeSurfaceGeometrySnapshot.active_volume_energy";
    constexpr const char* kDiscreteFunctional = "FreeSurfaceGeometrySnapshot.discrete_functional";
    constexpr const char* kKineticWork = "FreeSurfaceGeometrySnapshot.backward_euler_kinetic_work";
    constexpr const char* kSlip = "FreeSurfaceGeometrySnapshot.contact_stage_navier_slip";
    constexpr const char* kFriction = "FreeSurfaceGeometrySnapshot.contact_stage_line_friction";
    const auto& endpoint = freeSurfaceEnergyEndpointRecord().subject;
    const auto& kinetic_work = freeSurfaceKineticWorkRecord().subject;
    const auto& residual_work = freeSurfaceResidualWorkRecord().subject;
    return {{
        {{.name = "kinetic", .nonnegative = true, .readout = Readout{.record = endpoint, .channel = "kinetic_energy"},
          .source = produced(kStoredEnergy)},
         {.name = "gravitational", .readout = Readout{.record = endpoint, .channel = "gravitational_energy"},
          .source = produced(kStoredEnergy)},
         {.name = "liquid_gas_surface", .nonnegative = true,
          .readout = Readout{.record = endpoint, .channel = "liquid_gas_surface_energy"},
          .source = produced(kDiscreteFunctional)},
         {.name = "solid_liquid_wall", .readout = Readout{.record = endpoint, .channel = "solid_liquid_wall_energy"},
          .source = produced(kDiscreteFunctional)},
         {.name = "gas_or_compressibility",
          .source = inapplicable("OnePhaseLiquidPrescribedExteriorPressure.gas_energy")}},
        {{.name = "bulk_viscous", .readout = Readout{.record = endpoint, .channel = "bulk_viscous_dissipation_rate"},
          .source = produced("FreeSurfaceGeometrySnapshot.active_volume_dissipation")},
         {.name = "navier_slip", .readout = Readout{.record = endpoint, .channel = "navier_slip_dissipation_rate"},
          .source = keyed(FE::level_set::kStageEvaluatedGroupFact, kSlip, kSlip)},
         {.name = "line_friction",
          .readout = Readout{.record = endpoint, .channel = "line_friction_dissipation_rate"},
          .source = keyed(FE::level_set::kStageEvaluatedGroupFact, kFriction, kFriction)}},
        {{.name = "pressure",
          .identity = {.rule = Rule::LinearCombination, .input = "external_pressure_power",
                       .terms = {term({{"dt"}, {"external_pressure_power"}})}},
          .readout = Readout{.record = endpoint, .channel = "external_pressure_power"},
          .source = produced("FreeSurfaceGeometrySnapshot.external_pressure_power")},
         {.name = "body_force", .readout = Readout{.record = residual_work, .channel = "nonconservative_body_force"}},
         {.name = "imposed_traction"}, {.name = "open_boundary_flux"}},
        {{.name = "time_discretization",
          .readout = Readout{.record = kinetic_work, .channel = "time_discretization_loss", .negate = true},
          .source = produced(kKineticWork)},
         {.name = "kinetic_domain_transport",
          .identity = {.rule = Rule::LinearCombination, .input = "kinetic_energy_before_on_endpoint_domain",
                       .terms = {term({{"kinetic_energy_before_on_endpoint_domain"}}),
                                 term({{"stored.kinetic.before"}})},
                       .signs = {1, -1}},
          .readout = Readout{.record = kinetic_work, .channel = "kinetic_energy_before_on_endpoint_domain"},
          .source = produced(kKineticWork)},
         {.name = "gravitational_transport_coupling",
          .identity = {.rule = Rule::LinearCombination, .input = "gravitational_potential_power",
                       .terms = {term({{"stored.gravitational.physical_endpoint"}}),
                                 term({{"stored.gravitational.before"}}),
                                 term({{"dt"}, {"gravitational_potential_power"}})},
                       .signs = {1, -1, -1}},
          .readout = Readout{.record = endpoint, .channel = "gravitational_potential_power"},
          .source = produced(kStoredEnergy)},
         {.name = "convection", .readout = Readout{.record = residual_work, .channel = "convection"}},
         {.name = "pressure_continuity", .readout = Readout{.record = residual_work, .channel = "pressure_continuity"}},
         {.name = "surface_transport_coupling",
          .identity = {.rule = Rule::LinearCombination, .input = "surface_wall_potential_power",
                       .terms = {term({{"stored.liquid_gas_surface.physical_endpoint"}}),
                                 term({{"stored.solid_liquid_wall.physical_endpoint"}}),
                                 term({{"stored.liquid_gas_surface.before"}}),
                                 term({{"stored.solid_liquid_wall.before"}}),
                                 term({{"dt"}, {"surface_wall_potential_power"}})},
                       .signs = {1, 1, -1, -1, -1}},
          .readout = Readout{.record = endpoint, .channel = "surface_wall_potential_power"},
          .source = produced("FreeSurfaceGeometrySnapshot.endpoint_functional_power")},
         {.name = "weak_boundary", .readout = Readout{.record = residual_work, .channel = "weak_boundary"}},
         {.name = "vms_pspg", .readout = Readout{.record = residual_work, .channel = "vms_pspg"}},
         {.name = "cut_stabilization", .readout = Readout{.record = residual_work, .channel = "cut_stabilization"}},
         {.name = "ghost_penalty", .readout = Readout{.record = residual_work, .channel = "ghost_penalty"}},
         {.name = "aggregation",
          .source = keyed(FE::level_set::kAggregationPresentFact,
                          "SmallCutAggregationConstraint.accepted_projection_neutrality",
                          "SmallCutAggregationConstraint.accepted_projection")},
         {.name = "extension", .source = inapplicable("LevelSetVelocityExtensionMap.direct_energy_work")},
         {.name = "pruning", .source = inapplicable("FreeSurfaceGeometrySnapshot.pruning")},
         {.name = "limiting", .source = inapplicable("LevelSetMaintenanceWorkLedger.limiting")},
         {.name = "redistancing", .source = inapplicable("LevelSetMaintenanceWorkLedger.redistancing")},
         {.name = "local_reconciliation", .source = inapplicable("LevelSetMaintenanceWorkLedger.local_reconciliation")},
         {.name = "global_correction", .source = inapplicable("LevelSetMaintenanceWorkLedger.global_correction")}},
    }};
}

/// The free-surface energy balance: the channels above.
[[nodiscard]] inline const FE::systems::EnergyBalanceCatalogue& freeSurfaceEnergyBalanceCatalogue()
{
    static const FE::systems::EnergyBalanceCatalogue catalogue("free-surface energy", freeSurfaceEnergyChannels());
    return catalogue;
}

/// The requirements of a complete fixed-topology one-phase balance between two accepted groups: the labels of its
/// rules, the endpoint powers, dissipations and kinetic work the accepted group holds, the closed boundary's coverage
/// and the aggregation fact.
[[nodiscard]] inline const FE::systems::EndpointBalanceRequirements& freeSurfaceEnergyBalanceRequirements()
{
    const auto& endpoint = freeSurfaceEnergyEndpointRecord().subject;
    const auto& kinetic_work = freeSurfaceKineticWorkRecord().subject;
    static const FE::systems::EndpointBalanceRequirements requirements{
        .labels = {.transaction = "transaction_id", .attempt = "attempt_index",
                   .preceding_history = "preceding_complete_energy_history",
                   .consecutive_steps = "consecutive_accepted_steps",
                   .positive_step = "positive_backward_euler_duration",
                   .consecutive_times = "consecutive_endpoint_times",
                   .nonzero_revisions = "nonzero_algebraic_revisions",
                   .residual_stage = "accepted_operator_residual_work_stage",
                   .common_endpoint = "common_unmodified_operator_and_stored_energy_endpoint",
                   .fixed_topology = "fixed_mesh_and_cut_topology", .extension_map = "extension_work_classification",
                   .pruning = "pruning_work_classification",
                   .numerical_maintenance = "zero_numerical_maintenance_substage_coverage",
                   .rootless_aggregation = "rootless_aggregation_event_classification",
                   .aggregation_neutrality = "accepted_aggregation_projection_neutrality",
                   .coverage_owner = "external_boundary_energy_owner",
                   .residual_count = "seven_residual_work_declarations", .residual_work_suffix = "_work",
                   .residual_owner_prefix = "residual_owner_"},
        .after_channels = {{endpoint, "surface_wall_potential_power", "surface_wall_endpoint_power"},
                           {endpoint, "bulk_viscous_dissipation_rate", "bulk_viscous_endpoint_dissipation"},
                           {endpoint, "external_pressure_power", "prescribed_exterior_pressure_power"},
                           {kinetic_work, "kinetic_energy_before_on_endpoint_domain",
                            "backward_euler_kinetic_identity"},
                           {kinetic_work, "time_discretization_loss", "backward_euler_kinetic_identity"},
                           {endpoint, "navier_slip_dissipation_rate", "navier_slip_dissipation_classification"},
                           {endpoint, "line_friction_dissipation_rate", "line_friction_dissipation_classification"}},
        .inapplicable_coverage = {{"imposed_traction", "imposed_traction_work_producer"},
                                  {"open_boundary_flux", "open_boundary_energy_flux_producer"}},
        .coverage_facts = {{"homogeneous_velocity_data", "prescribed_boundary_motion_work"},
                           {"pressure_dirichlet_absent", "pressure_dirichlet_boundary_flux"}},
        .aggregation_fact = std::string(FE::level_set::kAggregationPresentFact),
    };
    return requirements;
}

/// The texts of the aggregation classification of the accepted state
/// (FE::constraints::classifyAcceptedAggregationProjection).
inline constexpr FE::constraints::AcceptedAggregationProjectionTexts kAcceptedAggregationProjectionTexts{
    .null_report = "Accepted aggregation energy classification received a null prolongation report.",
    .slave_outside = "Accepted aggregation energy classification has a slave outside the FE-ordered state.",
    .master_outside = "Accepted aggregation energy classification has a master outside the FE-ordered state.",
    .residual_not_finite = "Accepted aggregation constraint residual is not finite.",
};

/// The texts of a preceding accepted group that fails its provenance or holds a second or non-finite owner value,
/// of a current one that cannot be paired with the maintenance end, holds a second or non-finite owner value or a
/// coverage the maintenance end does not, and of a preceding surface and wall energy sum that is not finite.
inline constexpr const char* kPrecedingGroupInconsistent =
    "[svMultiPhysics::Application] The preceding accepted functional group has inconsistent ownership, order, "
    "provenance, or energy values.";
inline constexpr const char* kPrecedingGroupOwner = "[svMultiPhysics::Application] Physical maintenance endpoint "
                                                    "channels require at most one finite active-volume energy owner.";
inline constexpr const char* kPrecedingSurfaceWallNotFinite =
    "[svMultiPhysics::Application] The preceding accepted surface and wall energy sum is not finite.";
inline constexpr const char* kCurrentGroupUnpaired = "[svMultiPhysics::Application] The current accepted functional "
                                                     "group cannot be paired with the maintenance endpoint.";
inline constexpr const char* kCurrentGroupOwner =
    "[svMultiPhysics::Application] The current accepted endpoint requires at most one finite active-volume energy "
    "owner.";
inline constexpr const char* kCurrentGroupCoverage = "[svMultiPhysics::Application] The current accepted endpoint "
                                                     "and maintenance endpoint have inconsistent stored-energy "
                                                     "coverage.";

/// The preceding accepted group's energies the step's maintenance account reads (one row per group): the
/// active-volume owner's gravitational energy, and each interface's surface and wall energy summed, interface by
/// interface.
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfacePrecedingGroupRecord()
{
    using Reduction = FE::systems::ChannelReadout::Reduction;
    constexpr const char* kSource = "level-set maintenance interface source";
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface preceding accepted group",
        .channels = {
            {.name = "preceding_gravitational_energy", .presence = FE::systems::ChannelPresence::Optional,
             .readout = FE::systems::ChannelReadout{.record = kSource, .channel = "gravitational_energy",
                                                    .reduction = Reduction::OwnerValue,
                                                    .failure = kPrecedingGroupOwner}},
            {.name = "preceding_surface_wall_energy",
             .readout = FE::systems::ChannelReadout{.record = kSource, .channel = "surface_wall_energy",
                                                    .reduction = Reduction::SumOverRows,
                                                    .failure = kPrecedingGroupInconsistent,
                                                    .non_finite = kPrecedingSurfaceWallNotFinite}}}};
    return record;
}

/// The current accepted group's energies compared with the maintenance end's (one row per group), each named as
/// the maintenance endpoint channel it is compared with: the active-volume owner's kinetic and gravitational
/// energies, the surface and wall energies summed over the interfaces, and their modeled total in the order
/// ((kinetic + gravitational) + surface) + wall.
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceCurrentGroupRecord()
{
    using Reduction = FE::systems::ChannelReadout::Reduction;
    using Rule = FE::systems::ChannelIdentity::Rule;
    constexpr auto kOptional = FE::systems::ChannelPresence::Optional;
    constexpr const char* kSource = "level-set maintenance interface source";
    const auto owner = [&](const char* channel) {
        return FE::systems::ChannelReadout{.record = kSource, .channel = channel, .reduction = Reduction::OwnerValue,
                                           .failure = kCurrentGroupOwner};
    };
    const auto sum = [&](const char* channel) {
        return FE::systems::ChannelReadout{.record = kSource, .channel = channel, .reduction = Reduction::SumOverRows,
                                           .failure = kCurrentGroupUnpaired, .non_finite = kCurrentGroupCoverage};
    };
    const auto term = [](const char* channel) { return FE::systems::ChannelTerm{.factors = {{channel}}}; };
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface current accepted group",
        .channels = {
            {.name = "kinetic_energy", .presence = kOptional, .readout = owner("kinetic_energy")},
            {.name = "gravitational_energy", .presence = kOptional, .readout = owner("gravitational_energy")},
            {.name = "liquid_gas_surface_energy", .readout = sum("liquid_gas_surface_energy")},
            {.name = "solid_liquid_wall_energy", .readout = sum("young_wall_energy")},
            {.name = "modeled_stored_energy",
             .identity = {.rule = Rule::LinearCombination,
                          .terms = {term("kinetic_energy"), term("gravitational_energy"),
                                    term("liquid_gas_surface_energy"), term("solid_liquid_wall_energy")}},
             .presence = kOptional}}};
    return record;
}

/// The catalogues, layouts and texts of the free-surface energy step: an accepted group's energy endpoint (one row
/// per record of the maintenance ledger's record source, read into the endpoint and kinetic-work records), the
/// balance, the residual-work record, the preceding and current groups' readers, and the participant's texts.
[[nodiscard]] inline const FE::level_set::EnergyBalanceStepSources& freeSurfaceEnergyStepSources()
{
    constexpr const char* kApp = "[svMultiPhysics::Application] ";
    const auto app = [&](const char* text) { return std::string(kApp) + text; };
    static const FE::level_set::EnergyBalanceStepSources sources{
        .group_source = &maintenanceLedgerSchema()->record_source,
        .endpoint_record = &freeSurfaceEnergyEndpointRecord(),
        .endpoint_work_record = &freeSurfaceKineticWorkRecord(),
        .texts =
            {
                .empty_group = kFreeSurfaceEnergyEndpointEmpty,
                .inconsistent_record = kFreeSurfaceEnergyEndpointInconsistent,
                .inadmissible_value = kFreeSurfaceEnergyEndpointInadmissible,
                .residual_count_differs = app("Free-surface residual-work declaration count differs across the "
                                              "active FE communicator."),
                .residual_count_invalid = app("The connected free-surface residual-work set must contain exactly "
                                              "seven channel declarations."),
                .residual_declarations_differ =
                    app("Free-surface residual-work declarations differ across the active FE communicator."),
                .coverage_presence_differs = app("Free-surface external-boundary energy declaration presence "
                                                 "differs across the active FE communicator."),
                .coverage_differs = app("Free-surface external-boundary energy declaration differs across the "
                                        "active FE communicator."),
                .scratch_allocation = app("Could not allocate the free-surface residual-work vector."),
                .stage_scratch_phase = "create material stage residual vector",
                .stage_not_ready = app("Free-surface residual work requires one fresh backward-Euler "
                                       "operator-stage state with matching live mesh revisions."),
                .stage_not_ready_elsewhere = app("Another active FE communicator rank rejected free-surface "
                                                 "residual-work stage readiness."),
                .assembly_view = "Free-surface residual-work assembly could not create a vector view.",
                .operator_assembly = "Free-surface residual-work operator",
                .assembly_phase = "free_surface_residual_work_operator_assembly",
                .pairing_not_finite = "Free-surface residual/state pairing is not finite.",
                .pairing_phase = "free_surface_residual_work_operator_pairing",
                .pairing_differs =
                    app("Free-surface residual/state pairing differs across the active FE communicator."),
                .stage_not_live =
                    app("Free-surface residual work was not evaluated on the live converged candidate state."),
                .stage_survived_attempt =
                    app("A free-surface residual-work stage survived into a new solve/retry attempt."),
                .attempt_overflow = app("Free-surface energy attempt index overflowed."),
                .baseline_step_negative =
                    app("An initial free-surface functional baseline requires a nonnegative step index."),
                .acceptance_stage_missing = app("Free-surface acceptance requires one staged residual-work record "
                                                "on every active FE rank."),
                .acceptance_stage_mismatch = app("Staged free-surface residual work does not match the prospective "
                                                 "accepted-step transaction."),
                .commit_ready_stage_mismatch = app("Free-surface residual work reached commit-ready without one "
                                                   "matching staged record on every active FE rank."),
                .accepted_stage_mismatch =
                    app("Accepted free-surface step does not match its staged residual-work record."),
                .account_attempts_outside =
                    app("Accepted-step maintenance account start is outside the accepted-attempt history."),
                .account_rows_outside =
                    app("Accepted-step maintenance account start is outside the accepted-row history."),
                .account_mismatch = app("Accepted-step maintenance energy account does not match the accepted "
                                        "time-step transaction."),
                .preceding_group_incomplete = app("Physical maintenance endpoint channels require a complete "
                                                  "preceding accepted functional group."),
                .preceding_interval_mismatch = app("The preceding accepted functional endpoint does not match the "
                                                   "physical maintenance interval."),
                .preceding_record_inconsistent = kPrecedingGroupInconsistent,
                .preceding_owner = kPrecedingGroupOwner,
                .residual_chain_missing = app("Accepted residual work requires the staged operator endpoint and "
                                              "maintenance-chain start."),
                .residual_chain_mismatch =
                    app("Accepted residual-work stage does not match the physical maintenance-chain start."),
                .endpoint_channels_unavailable =
                    app("Physical endpoint channel logging requires a post-Transport endpoint."),
                .previous_state_missing =
                    app("Backward-Euler free-surface kinetic work requires two accepted-history slots."),
                .current_group_incomplete = app("The accepted maintenance endpoint comparison requires a complete "
                                                "current functional group."),
                .current_record_unpaired = kCurrentGroupUnpaired,
                .current_owner = kCurrentGroupOwner,
                .current_coverage_inconsistent = kCurrentGroupCoverage,
                .current_change_not_finite = app("The maintenance-to-current endpoint energy change is not finite."),
                .aggregation_differs =
                    app("Accepted aggregation energy classification differs across the active FE communicator."),
                .rejected_endpoint_missing = app("A rejected free-surface energy attempt requires one complete "
                                                 "accepted functional endpoint."),
                .rejected_provenance = app("Rejected free-surface energy provenance does not match the restored "
                                           "accepted endpoint and solve attempt."),
                .transaction_overflow = app("Free-surface energy transaction identifier overflowed."),
                .rejection_reason_unknown = "Free-surface energy rejection received an unknown time-loop reason.",
            },
        .catalogue = &freeSurfaceEnergyBalanceCatalogue(),
        .residual_work_record = &freeSurfaceResidualWorkRecord(),
        .preceding_group = &freeSurfacePrecedingGroupRecord(),
        .current_group = &freeSurfaceCurrentGroupRecord(),
        .group_record_channels = {"liquid_gas_surface_energy", "young_wall_energy"},
        .owner_switch = active_volume_energy_switch,
        .maintenance = maintenanceLedgerSchema(),
        .requirements = &freeSurfaceEnergyBalanceRequirements(),
        .aggregation_texts = &kAcceptedAggregationProjectionTexts,
        .coverage_texts = &free_surface::functionalGroupCoverageTexts,
        .layouts =
            {
                .residual_work_not_evaluated = &residualWorkStageNotEvaluatedRecordLayout(),
                .residual_work_not_evaluated_attempt = &residualWorkStageNotEvaluatedAttemptRecordLayout(),
                .residual_work_staged = &residualWorkStageStagedRecordLayout(),
                .residual_work_discarded = &residualWorkStageDiscardedRecordLayout(),
                .residual_work_accepted = &residualWorkStageAcceptedRecordLayout(),
                .account_endpoint_channels = &levelSetMaintenancePhysicalEndpointChannelsRecordLayout(),
                .endpoint_connection = &maintenanceAcceptedEndpointConnectionRecordLayout(),
                .current_endpoint = &maintenanceCurrentFunctionalEndpointRecordLayout(),
                .balance_accepted = &energyBalanceAcceptedRecordLayout(),
                .balance_sources = &energyBalanceChannelSourcesRecordLayout(),
                .balance_rejected = &energyBalanceRejectedRecordLayout(),
                .balance_unpublished = &energyBalanceUnpublishedRecordLayout(),
                .rejection_unpublished = &energyBalanceUnpublishedRejectionRecordLayout(),
            },
    };
    return sources;
}

} // namespace post
} // namespace navier_stokes
} // namespace formulations
} // namespace Physics
} // namespace svmp

#endif // SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_POSTPROCESSING_H
