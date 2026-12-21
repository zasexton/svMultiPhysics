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
#include <initializer_list>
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
/// The endpoint-difference work group's eight printed entries are named backward_euler_<rest>.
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
/// selectors, switches and wall tags.  Each identity row keeps the operand order of the recorder it replaces.
[[nodiscard]] inline const std::shared_ptr<const FE::systems::RecordCatalogue>& freeSurfaceFunctionalGroupCatalogue()
{
    using FE::systems::ChannelDeclaration;
    using FE::systems::ChannelFactor;
    using FE::systems::ChannelIdentity;
    using FE::systems::ChannelPresence;
    using FE::systems::ChannelTerm;
    using FE::systems::ChannelTolerance;
    using FE::systems::CheckStep;
    using FE::systems::ConditionalSpec;
    using Rule = ChannelIdentity::Rule;
    using Read = ChannelFactor::Read;
    using free_surface::StageEvaluated;
    using free_surface::StageConstrained;
    static const std::shared_ptr<const FE::systems::RecordCatalogue> catalogue = [] {
        const std::string record = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: ";
        const auto value = [](std::string name) { return ChannelFactor{.name = std::move(name)}; };
        const auto term = [&](std::vector<std::string> names) {
            ChannelTerm t;
            for (auto& name : names) t.factors.push_back(value(std::move(name)));
            return t;
        };
        const ChannelTolerance agree{.kind = ChannelTolerance::Kind::Agree, .factor = 512.0};
        const ChannelTerm zero{.scale = 0.0};  // the constant +0.0
        // observed ~ sumInOrder(terms, signs), within finiteValuesAgree(..., 512); the record's own text.
        const auto identity = [&](std::string observed, std::vector<ChannelTerm> terms, std::string quantity,
                                  std::vector<int> signs = {}) {
            return ChannelIdentity{.rule = Rule::LinearCombination, .operands = {std::move(observed)},
                                   .terms = std::move(terms), .signs = std::move(signs), .tolerance = agree,
                                   .failure = record + quantity + " is inconsistent"};
        };
        // observed ~ the sum over the boundary rows of one per-boundary value.
        const auto boundary_sum = [&](std::string observed, std::string per_boundary, std::string quantity) {
            return ChannelIdentity{.rule = Rule::SumOverInstances, .operands = {std::move(observed)},
                                   .input = "boundary_rows", .terms = {term({std::move(per_boundary)})},
                                   .tolerance = agree, .failure = record + quantity + " is inconsistent"};
        };
        // Two sums of the same nonnegative terms, each with its term count.
        const auto same_terms = [&](std::string observed, std::string observed_count, std::string expected,
                                    std::string expected_count, std::string quantity) {
            return ChannelIdentity{.rule = Rule::LinearCombination, .operands = {std::move(observed)},
                                   .terms = {term({std::move(expected)})},
                                   .tolerance = {.kind = ChannelTolerance::Kind::Summation,
                                                 .term_counts = {std::move(observed_count),
                                                                 std::move(expected_count)}},
                                   .failure = record + quantity + " is inconsistent"};
        };
        const auto present_iff = [](std::string observed, std::string condition, std::string failure = {}) {
            return ChannelIdentity{.rule = Rule::PresentIff, .operands = {std::move(observed), std::move(condition)},
                                   .failure = std::move(failure)};
        };
        const auto integer_sum = [](std::vector<std::string> operands, std::string failure = {}) {
            return ChannelIdentity{.rule = Rule::IntegerSum, .operands = std::move(operands),
                                   .failure = std::move(failure)};
        };
        // Each further channel of an optional group is present exactly when its first channel is.
        const auto all_or_none = [&](std::vector<ChannelIdentity>& rows, const std::string& first,
                                     std::initializer_list<const char*> further) {
            for (const char* channel : further) rows.push_back(present_iff(channel, first));
        };
        const auto zero_duration = [](ChannelIdentity row) {
            row.when_not = "step_length";
            return row;
        };
        const auto when = [](ChannelIdentity row, std::string on) {
            row.when = std::move(on);
            return row;
        };
        const auto real = [](std::string name, bool nonnegative = false) {
            return ChannelDeclaration{.name = std::move(name), .nonnegative = nonnegative};
        };
        const auto optional = [](std::string name, bool nonnegative = false) {
            return ChannelDeclaration{.name = std::move(name), .nonnegative = nonnegative,
                                      .presence = ChannelPresence::Optional};
        };
        const auto revision = [](std::string name) {
            return ChannelDeclaration{.name = std::move(name), .positive = true,
                                      .presence = ChannelPresence::Optional};
        };

        FE::systems::RecordCatalogue c{.subject = "free-surface functional group"};
        c.channels = {
            // The record's table row: the eight values, then each optional group in today's producer order.
            real("liquid_volume", true), real("liquid_gas_area", true), real("wetted_wall_area", true),
            real("contact_measure", true), real("liquid_gas_surface_energy"), real("young_wall_energy"),
            real("volume_constraint_potential"), real("total_potential"),
            optional("endpoint_liquid_volume_power"), optional("endpoint_liquid_gas_area_power"),
            optional("endpoint_wetted_wall_area_power"), optional("endpoint_liquid_gas_surface_energy_power"),
            optional("endpoint_young_wall_energy_power"), optional("endpoint_volume_constraint_power"),
            optional("endpoint_total_functional_power"),
            optional("active_volume_qpoints"), optional("active_volume_liquid_measure", true),
            optional("kinetic_energy", true), optional("gravitational_energy"),
            optional("gravitational_potential_power"), optional("active_volume_total_energy"),
            optional("active_volume_dissipation_qpoints"), optional("active_volume_dissipation_liquid_measure", true),
            optional("bulk_viscous_dissipation_rate", true),
            optional("exterior_pressure_surface_qpoints"), optional("exterior_pressure_surface_area", true),
            optional("exterior_pressure_outward_liquid_flux_rate"), optional("exterior_pressure_power"),
            revision("backward_euler_previous_velocity_revision"), revision("backward_euler_endpoint_velocity_revision"),
            optional("endpoint_difference_qpoints"), optional("endpoint_difference_liquid_measure", true),
            optional("backward_euler_kinetic_before_on_endpoint_domain", true),
            optional("backward_euler_kinetic_after", true),
            optional("backward_euler_kinetic_change_on_endpoint_domain"),
            optional("backward_euler_step_integrated_inertia_work"),
            optional("backward_euler_time_discretization_loss", true),
            optional("backward_euler_kinetic_identity_residual"),
            // A wall's instance row.
            real("{}wall_wetted_area", true), real("{}wall_contact_measure", true), real("{}wall_young_energy"),
            optional("{}wall_wetted_area_power"), optional("{}wall_young_energy_power")};

        // The Young energy each wall's declared angle gives it: -((gamma * cos(theta)) * A), exactly +0.0 on a
        // wall without a declared angle.
        c.check_derives = {ChannelDeclaration{
            .name = "{}expected_wall_young_energy",
            .identity = {.rule = Rule::LinearCombination,
                         .terms = {ChannelTerm{.factors = {value("declared.surface_tension"),
                                                           {.name = "{}declared.equilibrium_contact_angle_radians",
                                                            .read = Read::Cosine},
                                                           value("{}wall_wetted_area")}}},
                         .signs = {-1},
                         .when = "{}declared.equilibrium_contact_angle_radians"}}};

        std::vector<ChannelIdentity> rows;
        std::vector<CheckStep> steps;
        const auto step = [&](std::vector<std::string> flags, std::size_t first_row, std::string failure,
                              std::string instances = {}) {
            steps.push_back(CheckStep{.flags = std::move(flags), .rows = rows.size() - first_row,
                                      .instances = std::move(instances),
                                      .failure = failure.empty() ? std::string{} : record + failure});
        };
        // S1: the record's values.
        step({"liquid_volume", "liquid_gas_area", "wetted_wall_area", "contact_measure", "liquid_gas_surface_energy",
              "young_wall_energy", "volume_constraint_potential", "total_potential"},
             rows.size(), "state contains a non-finite value or a negative measure");
        // S2: each wall, then its Young energy against its declared angle.
        std::size_t first = rows.size();
        rows.push_back(integer_sum({"{}out_of_order"}));
        rows.push_back(identity("{}wall_young_energy", {term({"{}expected_wall_young_energy"})},
                                "per-wall Young energy"));
        step({"{}wall_wetted_area", "{}wall_contact_measure", "{}wall_young_energy"}, first,
             "wall states must be finite, nonnegative in measure, unique, and sorted by marker", "boundary_rows");
        // S3: the declared walls, the totals and the endpoint power's presence.
        first = rows.size();
        rows.push_back(integer_sum({"listed_declared_boundary_count", "declared_boundary_count"},
                                   record + "a configured Young wall is absent from the state"));
        rows.push_back(boundary_sum("wetted_wall_area", "{}wall_wetted_area", "total wetted-wall area"));
        rows.push_back(boundary_sum("contact_measure", "{}wall_contact_measure", "total contact measure"));
        rows.push_back(identity("liquid_gas_surface_energy", {term({"declared.surface_tension", "liquid_gas_area"})},
                                "liquid-gas surface energy"));
        rows.push_back(boundary_sum("young_wall_energy", "{}wall_young_energy", "total Young wall energy"));
        rows.push_back(identity("volume_constraint_potential", {term({"declared.volume_multiplier", "liquid_volume"})},
                                "volume-constraint potential"));
        rows.push_back(identity("total_potential",
                                {term({"liquid_gas_surface_energy"}), term({"young_wall_energy"}),
                                 term({"volume_constraint_potential"})},
                                "total potential"));
        rows.push_back(present_iff("endpoint_liquid_volume_power", "declared.endpoint_functional_power",
                                   record + "endpoint functional-power presence does not match the capillary balance "
                                            "method"));
        step({}, first, {});
        // S4: the endpoint functional power.
        first = rows.size();
        all_or_none(rows, "endpoint_liquid_volume_power",
                    {"endpoint_liquid_gas_area_power", "endpoint_wetted_wall_area_power",
                     "endpoint_liquid_gas_surface_energy_power", "endpoint_young_wall_energy_power",
                     "endpoint_volume_constraint_power", "endpoint_total_functional_power"});
        step({"endpoint_liquid_volume_power", "endpoint_liquid_gas_area_power", "endpoint_wetted_wall_area_power",
              "endpoint_liquid_gas_surface_energy_power", "endpoint_young_wall_energy_power",
              "endpoint_volume_constraint_power", "endpoint_total_functional_power"},
             first, "endpoint functional power is inconsistent or non-finite");
        // S5: each wall's endpoint power.
        first = rows.size();
        rows.push_back(present_iff("{}wall_wetted_area_power", "endpoint_liquid_volume_power"));
        rows.push_back(present_iff("{}wall_young_energy_power", "endpoint_liquid_volume_power"));
        step({"{}wall_wetted_area_power", "{}wall_young_energy_power"}, first,
             "endpoint wall-functional power is inconsistent or non-finite", "boundary_rows");
        // S6: the endpoint power's identities and the active-volume energy's presence.
        first = rows.size();
        rows.push_back(boundary_sum("endpoint_wetted_wall_area_power", "{}wall_wetted_area_power",
                                    "endpoint wetted-wall area power"));
        rows.push_back(identity("endpoint_liquid_gas_surface_energy_power",
                                {term({"declared.surface_tension", "endpoint_liquid_gas_area_power"})},
                                "endpoint liquid-gas surface-energy power"));
        rows.push_back(boundary_sum("endpoint_young_wall_energy_power", "{}wall_young_energy_power",
                                    "endpoint Young wall-energy power"));
        rows.push_back(identity("endpoint_volume_constraint_power",
                                {term({"declared.volume_multiplier", "endpoint_liquid_volume_power"})},
                                "endpoint volume-constraint power"));
        rows.push_back(identity("endpoint_total_functional_power",
                                {term({"endpoint_liquid_gas_surface_energy_power"}),
                                 term({"endpoint_young_wall_energy_power"}), term({"endpoint_volume_constraint_power"})},
                                "endpoint total functional power"));
        rows.push_back(present_iff("active_volume_qpoints", "declared.active_volume_energy",
                                   record + "active-volume energy presence does not match the declaration"));
        step({}, first, {});
        // S7: the active-volume energy.
        first = rows.size();
        all_or_none(rows, "active_volume_qpoints",
                    {"active_volume_liquid_measure", "kinetic_energy", "gravitational_energy",
                     "gravitational_potential_power", "active_volume_total_energy"});
        step({"active_volume_liquid_measure", "kinetic_energy", "gravitational_energy", "gravitational_potential_power",
              "active_volume_total_energy"},
             first, "active-volume energy does not match its declaration or geometry revision");
        // S8: its identities and the dissipation's presence.
        first = rows.size();
        rows.push_back(same_terms("active_volume_liquid_measure", "active_volume_qpoints", "liquid_volume",
                                  "active_volume_qpoints", "active-volume energy liquid measure"));
        rows.push_back(identity("active_volume_total_energy", {term({"kinetic_energy"}), term({"gravitational_energy"})},
                                "active-volume total energy"));
        rows.push_back(present_iff("active_volume_dissipation_qpoints", "declared.active_volume_dissipation",
                                   record + "active-volume dissipation presence does not match the declaration"));
        step({}, first, {});
        // S9: the active-volume dissipation.
        first = rows.size();
        all_or_none(rows, "active_volume_dissipation_qpoints",
                    {"active_volume_dissipation_liquid_measure", "bulk_viscous_dissipation_rate"});
        step({"active_volume_dissipation_liquid_measure", "bulk_viscous_dissipation_rate"}, first,
             "active-volume dissipation does not match its declaration or geometry revision");
        // S10: its identities and the exterior-pressure power's presence.
        first = rows.size();
        rows.push_back(same_terms("active_volume_dissipation_liquid_measure", "active_volume_dissipation_qpoints",
                                  "liquid_volume", "active_volume_dissipation_qpoints",
                                  "active-volume dissipation liquid measure"));
        rows.push_back(when(integer_sum({"active_volume_dissipation_qpoints", "active_volume_qpoints"},
                                        record + "active-volume energy and dissipation quadrature coverage differ"),
                            "declared.active_volume_energy"));
        rows.push_back(when(same_terms("active_volume_dissipation_liquid_measure", "active_volume_dissipation_qpoints",
                                       "active_volume_liquid_measure", "active_volume_qpoints",
                                       "active-volume energy/dissipation liquid measure"),
                            "declared.active_volume_energy"));
        rows.push_back(present_iff("exterior_pressure_surface_qpoints", "declared.external_pressure_power",
                                   record + "exterior-pressure power presence does not match the declaration"));
        step({}, first, {});
        // S11: the exterior-pressure power.
        first = rows.size();
        all_or_none(rows, "exterior_pressure_surface_qpoints",
                    {"exterior_pressure_surface_area", "exterior_pressure_outward_liquid_flux_rate",
                     "exterior_pressure_power"});
        step({"exterior_pressure_surface_area", "exterior_pressure_outward_liquid_flux_rate", "exterior_pressure_power"},
             first, "exterior-pressure power does not match its declaration or geometry revision");
        // S12: its identities and the endpoint-difference work's declaration.
        first = rows.size();
        rows.push_back(same_terms("exterior_pressure_surface_area", "exterior_pressure_surface_qpoints",
                                  "liquid_gas_area", "exterior_pressure_surface_qpoints",
                                  "exterior-pressure surface measure"));
        rows.push_back(identity("exterior_pressure_power",
                                {term({"declared.external_pressure", "exterior_pressure_outward_liquid_flux_rate"})},
                                "exterior-pressure power identity", {-1}));
        {
            auto row = present_iff("backward_euler_previous_velocity_revision", "declared.active_volume_energy",
                                   record + "backward-Euler kinetic work requires a declared active-volume energy");
            row.when_not = "declared.active_volume_energy";
            rows.push_back(std::move(row));
        }
        step({}, first, {});
        // S13: the endpoint-difference work.
        first = rows.size();
        rows.push_back(integer_sum({"endpoint_difference_qpoints", "active_volume_qpoints"}));
        all_or_none(rows, "backward_euler_previous_velocity_revision",
                    {"backward_euler_endpoint_velocity_revision", "endpoint_difference_qpoints",
                     "endpoint_difference_liquid_measure", "backward_euler_kinetic_before_on_endpoint_domain",
                     "backward_euler_kinetic_after", "backward_euler_kinetic_change_on_endpoint_domain",
                     "backward_euler_step_integrated_inertia_work", "backward_euler_time_discretization_loss",
                     "backward_euler_kinetic_identity_residual"});
        step({"backward_euler_previous_velocity_revision", "backward_euler_endpoint_velocity_revision",
              "endpoint_difference_liquid_measure", "backward_euler_kinetic_before_on_endpoint_domain",
              "backward_euler_kinetic_after", "backward_euler_kinetic_change_on_endpoint_domain",
              "backward_euler_step_integrated_inertia_work", "backward_euler_time_discretization_loss",
              "backward_euler_kinetic_identity_residual"},
             first, "backward-Euler kinetic work does not match its declaration or contains an invalid value");
        // S14: its identities, and on a zero-duration step its baseline.
        first = rows.size();
        rows.push_back(same_terms("endpoint_difference_liquid_measure", "endpoint_difference_qpoints", "liquid_volume",
                                  "endpoint_difference_qpoints", "backward-Euler kinetic-work liquid measure"));
        rows.push_back(same_terms("endpoint_difference_liquid_measure", "endpoint_difference_qpoints",
                                  "active_volume_liquid_measure", "active_volume_qpoints",
                                  "backward-Euler and stored-energy liquid measures"));
        rows.push_back(same_terms("backward_euler_kinetic_after", "endpoint_difference_qpoints", "kinetic_energy",
                                  "active_volume_qpoints", "backward-Euler endpoint kinetic energy"));
        rows.push_back(identity("backward_euler_kinetic_change_on_endpoint_domain",
                                {term({"backward_euler_kinetic_after"}),
                                 term({"backward_euler_kinetic_before_on_endpoint_domain"})},
                                "backward-Euler endpoint-domain kinetic-energy change", {1, -1}));
        rows.push_back(identity("backward_euler_kinetic_identity_residual",
                                {term({"backward_euler_step_integrated_inertia_work"}),
                                 term({"backward_euler_kinetic_change_on_endpoint_domain"}),
                                 term({"backward_euler_time_discretization_loss"})},
                                "backward-Euler kinetic identity residual", {1, -1, -1}));
        rows.push_back(identity("backward_euler_kinetic_identity_residual", {zero}, "backward-Euler kinetic identity"));
        rows.push_back(zero_duration(
            integer_sum({"backward_euler_previous_velocity_revision", "backward_euler_endpoint_velocity_revision"},
                        record + "zero-duration kinetic baseline endpoint revisions differ")));
        rows.push_back(zero_duration(same_terms("backward_euler_kinetic_before_on_endpoint_domain",
                                                "endpoint_difference_qpoints", "backward_euler_kinetic_after",
                                                "endpoint_difference_qpoints", "zero-duration kinetic baseline")));
        rows.push_back(zero_duration(
            identity("backward_euler_step_integrated_inertia_work", {zero}, "zero-duration inertia work")));
        rows.push_back(zero_duration(
            identity("backward_euler_time_discretization_loss", {zero}, "zero-duration time-discretization loss")));
        step({}, first, {});
        c.checks = std::move(rows);
        c.check_steps = std::move(steps);

        // The declaration's coefficients, selectors, switches, walls and field slot.
        using FE::params::Spec;
        using FE::params::ValueType;
        const auto optional_real = [](std::string key) {
            return Spec{.key = std::move(key), .type = ValueType::Real, .required = false};
        };
        const auto optional_vector = [](std::string key) {
            return Spec{.key = std::move(key), .type = ValueType::Vec3, .required = false};
        };
        const auto positive = [](std::string key) {
            return Spec{.key = std::move(key), .type = ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                        .require_finite = true};
        };
        c.coefficient_specs = {
            Spec{.key = "surface_tension", .type = ValueType::Real, .lower_bound = 0.0, .require_finite = true},
            Spec{.key = "volume_multiplier", .type = ValueType::Real, .require_finite = true},
            optional_real("density"), optional_vector("gravitational_acceleration"),
            optional_vector("gravitational_reference_point"), optional_real("dynamic_viscosity"),
            optional_real("external_pressure")};
        c.coefficient_conditions = {
            {.key = "density", .when = active_volume_energy_switch, .spec = positive("density")},
            {.key = "density", .when = 0u, .spec = std::nullopt},
            {.key = "gravitational_acceleration",
             .when = active_volume_energy_switch,
             .spec = Spec{.key = "gravitational_acceleration", .type = ValueType::Vec3, .require_finite = true}},
            {.key = "gravitational_acceleration", .when = 0u, .spec = std::nullopt},
            {.key = "gravitational_reference_point",
             .when = active_volume_energy_switch,
             .spec = Spec{.key = "gravitational_reference_point", .type = ValueType::Vec3, .require_finite = true}},
            {.key = "gravitational_reference_point", .when = 0u, .spec = std::nullopt},
            {.key = "dynamic_viscosity", .when = active_volume_dissipation_switch, .spec = positive("dynamic_viscosity")},
            {.key = "dynamic_viscosity", .when = 0u, .spec = std::nullopt},
            {.key = "external_pressure",
             .when = external_pressure_power_switch,
             .spec = Spec{.key = "external_pressure", .type = ValueType::Real, .require_finite = true}},
            {.key = "external_pressure", .when = 0u, .spec = std::nullopt}};
        const auto defaulted_zero = [](std::string key) {
            return Spec{.key = std::move(key), .type = ValueType::Real, .required = false,
                        .default_value = FE::params::Value{FE::Real{0.0}}};
        };
        c.boundary_coefficient_specs = {
            Spec{.key = "equilibrium_contact_angle_radians", .type = ValueType::Real, .lower_bound = 0.0,
                 .upper_bound = FE::Real{3.141592653589793238462643383279502884}, .lower_bound_open = true,
                 .upper_bound_open = true, .require_finite = true},
            defaulted_zero("mobility"), defaulted_zero("slip_length"), defaulted_zero("dynamic_viscosity")};
        c.boundary_coefficient_conditions = {
            {.key = "mobility", .when = StageConstrained, .spec = positive("mobility")},
            {.key = "mobility", .when = 0u, .spec = std::nullopt},
            {.key = "slip_length", .when = StageEvaluated, .spec = positive("slip_length")},
            {.key = "slip_length", .when = 0u, .spec = std::nullopt},
            {.key = "dynamic_viscosity", .when = StageEvaluated, .spec = positive("dynamic_viscosity")},
            {.key = "dynamic_viscosity", .when = 0u, .spec = std::nullopt}};
        c.admissible_boundary_tags = {0u, StageEvaluated, StageEvaluated | StageConstrained};
        c.selectors = {{.name = "capillary_balance_method", .value = 2u},
                       {.name = "capillary_balance_qualification", .value = 3u}};
        c.admissible_selections = {
            {{.name = "capillary_balance_method", .value = 0u}, {.name = "capillary_balance_qualification", .value = 0u}},
            {{.name = "capillary_balance_method",
              .value = static_cast<std::uint32_t>(
                  free_surface::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity)},
             {.name = "capillary_balance_qualification",
              .value = static_cast<std::uint32_t>(
                  free_surface::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)}}};
        c.switch_dependencies = {{static_conservative_body_force_switch, active_volume_energy_switch}};
        c.selector_dependencies = {{endpoint_functional_power_switch, "capillary_balance_method"}};
        c.single_owner_switches = active_volume_energy_switch | active_volume_dissipation_switch;
        c.slot_needs = {{.slot = "velocity_field",
                         .switches = active_volume_energy_switch | active_volume_dissipation_switch |
                                     external_pressure_power_switch | endpoint_functional_power_switch,
                         .boundary_tags = StageEvaluated}};
        c.switch_names = {"active_volume_energy", "static_conservative_body_force_complete",
                          "active_volume_dissipation", "external_pressure_power", "endpoint_functional_power"};
        c.tag_names = {"stage_evaluated", "stage_constrained"};
        c.stage_boundary_tags = StageEvaluated;
        c.instance_group = "walls";
        return std::make_shared<const FE::systems::RecordCatalogue>(std::move(c));
    }();
    return catalogue;
}

/// The contact-stage catalogue: one accepted contact stage of a free surface (table row) and each contact wall
/// (instance row), with the stage's checks as ordered calls; the walls' declared coefficients and tags are the
/// functional group's.
[[nodiscard]] inline const std::shared_ptr<const FE::systems::RecordCatalogue>& freeSurfaceContactStageCatalogue()
{
    using FE::systems::ChannelDeclaration;
    using FE::systems::ChannelFactor;
    using FE::systems::ChannelIdentity;
    using FE::systems::ChannelPresence;
    using FE::systems::ChannelTerm;
    using FE::systems::ChannelTolerance;
    using FE::systems::CheckStep;
    using Rule = ChannelIdentity::Rule;
    using Read = ChannelFactor::Read;
    static const std::shared_ptr<const FE::systems::RecordCatalogue> catalogue = [] {
        const std::string record = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: ";
        const auto value = [](std::string name, Read read = Read::Value) {
            return ChannelFactor{.name = std::move(name), .read = read};
        };
        const auto term = [&](std::vector<std::string> names) {
            ChannelTerm t;
            for (auto& name : names) t.factors.push_back(value(std::move(name)));
            return t;
        };
        const ChannelTolerance agree{.kind = ChannelTolerance::Kind::Agree, .factor = 512.0};
        const ChannelTolerance bound{.kind = ChannelTolerance::Kind::Agree, .factor = 1024.0};
        const auto identity = [&](std::string observed, std::vector<ChannelTerm> terms, std::string quantity,
                                  std::vector<int> signs = {}) {
            return ChannelIdentity{.rule = Rule::LinearCombination, .operands = {std::move(observed)},
                                   .terms = std::move(terms), .signs = std::move(signs), .tolerance = agree,
                                   .failure = record + quantity + " is inconsistent"};
        };
        const auto real = [](std::string name, bool nonnegative = false, std::size_t components = 1u) {
            return ChannelDeclaration{.name = std::move(name), .nonnegative = nonnegative, .components = components};
        };
        const auto count = [](std::string name) { return ChannelDeclaration{.name = std::move(name)}; };
        const auto mean = [](std::string name) {
            return ChannelDeclaration{.name = std::move(name), .presence = ChannelPresence::Optional};
        };

        FE::systems::RecordCatalogue c{.subject = "free-surface contact stage"};
        c.channels = {
            real("contact_stage_measure", true), real("contact_stage_wetted_wall_measure", true),
            real("contact_stage_line_friction_dissipation", true), real("contact_stage_wall_slip_dissipation", true),
            real("contact_stage_total_dissipation", true),
            count("{}contact_qpoints"), count("{}contact_advancing_qpoints"), count("{}contact_receding_qpoints"),
            count("{}contact_stationary_qpoints"), real("{}contact_measure", true),
            real("{}contact_dynamic_angle_integral"), real("{}contact_dynamic_cosine_integral"),
            real("{}contact_speed_integral"), real("{}contact_speed_squared_integral", true),
            real("{}contact_constitutive_residual_integral"),
            real("{}contact_absolute_constitutive_residual_integral", true),
            real("{}contact_line_friction_dissipation", true), count("{}contact_wetted_wall_qpoints"),
            real("{}contact_wetted_wall_measure", true), real("{}contact_wall_slip_speed_integral", true),
            real("{}contact_wall_slip_speed_squared_integral", true), real("{}contact_wall_slip_dissipation", true),
            real("{}contact_wall_tangential_velocity_integral", false, 3u),
            real("{}contact_position_integral", false, 3u), real("{}contact_wall_normal_integral", false, 3u),
            real("{}contact_footprint_direction_integral", false, 3u),
            real("{}contact_line_tangent_integral", false, 3u),
            mean("{}contact_mean_dynamic_angle_radians"), mean("{}contact_mean_dynamic_cosine"),
            mean("{}contact_mean_speed"), mean("{}contact_mean_constitutive_residual"),
            mean("{}contact_mean_absolute_constitutive_residual"), mean("{}contact_mean_wall_slip_speed"),
            real("{}contact_mean_wall_tangential_velocity", false, 3u), real("{}contact_mean_position", false, 3u),
            real("{}contact_mean_wall_normal", false, 3u), real("{}contact_mean_footprint_direction", false, 3u),
            real("{}contact_mean_contact_line_tangent", false, 3u), count("{}contact_motion")};

        // The derives the wall's identities read: cos(theta) A - int cos theta_d; the line-friction residual
        // int s / M and dissipation int s^2 / M of a constrained wall (exactly +0.0 otherwise); 1 / A and 1 / A_w.
        const auto derive = [](std::string name, std::vector<ChannelTerm> terms, std::vector<int> signs = {},
                               std::string on = {}) {
            return ChannelDeclaration{.name = std::move(name),
                                      .identity = {.rule = Rule::LinearCombination, .terms = std::move(terms),
                                                   .signs = std::move(signs), .when = std::move(on)}};
        };
        const auto quotient = [&](std::string numerator, std::string denominator) {
            ChannelTerm t;
            if (!numerator.empty()) t.factors.push_back(value(std::move(numerator)));
            t.divisors.push_back(value(std::move(denominator)));
            return t;
        };
        c.check_derives = {
            derive("{}cosine_deficit",
                   {ChannelTerm{.factors = {value("{}declared.equilibrium_contact_angle_radians", Read::Cosine),
                                            value("{}contact_measure")}},
                    term({"{}contact_dynamic_cosine_integral"})},
                   {1, -1}),
            derive("{}line_friction_residual", {quotient("{}contact_speed_integral", "{}declared.mobility")}, {},
                   "{}declared.stage_constrained"),
            derive("{}expected_line_friction_dissipation",
                   {quotient("{}contact_speed_squared_integral", "{}declared.mobility")}, {},
                   "{}declared.stage_constrained"),
            derive("{}inverse_contact_measure", {quotient({}, "{}contact_measure")}, {}, "{}contact_measure"),
            derive("{}inverse_wetted_wall_measure", {quotient({}, "{}contact_wetted_wall_measure")}, {},
                   "{}contact_wetted_wall_measure")};

        std::vector<ChannelIdentity> rows;
        std::vector<CheckStep> steps;
        // T1: the stage's totals and its walls against the declared contact walls.
        rows.push_back(ChannelIdentity{.rule = Rule::IntegerSum,
                                       .operands = {"boundary_row_count", "declared_boundary_count"}});
        steps.push_back(CheckStep{.flags = {"contact_stage_measure", "contact_stage_wetted_wall_measure",
                                            "contact_stage_line_friction_dissipation",
                                            "contact_stage_wall_slip_dissipation", "contact_stage_total_dissipation"},
                                  .rows = 1u,
                                  .failure = record + "contact-stage coefficients do not match the declaration"});
        // T2: each wall.
        std::size_t first = rows.size();
        rows.push_back(ChannelIdentity{.rule = Rule::IntegerSum, .operands = {"{}out_of_order"}});
        rows.push_back(ChannelIdentity{.rule = Rule::IntegerSum,
                                       .operands = {"{}contact_qpoints", "{}contact_advancing_qpoints",
                                                    "{}contact_receding_qpoints", "{}contact_stationary_qpoints"}});
        rows.push_back(ChannelIdentity{.rule = Rule::PresentIffPositive, .operands = {"{}contact_qpoints"},
                                       .terms = {term({"{}contact_measure"})}});
        rows.push_back(ChannelIdentity{.rule = Rule::PresentIffPositive, .operands = {"{}contact_wetted_wall_qpoints"},
                                       .terms = {term({"{}contact_wetted_wall_measure"})}});
        const std::string bounds = record + "contact-stage integral bounds are inconsistent";
        const auto constant = [](FE::Real scale) { return ChannelTerm{.scale = scale}; };
        rows.push_back(ChannelIdentity{.rule = Rule::RangePerMeasure,
                                       .operands = {"{}contact_dynamic_angle_integral", "{}contact_measure"},
                                       .terms = {constant(0.0), constant(FE::Real{3.141592653589793238462643383279502884})},
                                       .tolerance = bound, .failure = bounds});
        rows.push_back(ChannelIdentity{.rule = Rule::RangePerMeasure,
                                       .operands = {"{}contact_dynamic_cosine_integral", "{}contact_measure"},
                                       .terms = {constant(-1.0), constant(1.0)}, .tolerance = bound,
                                       .failure = bounds});
        for (const char* frame : {"{}contact_wall_normal_integral", "{}contact_footprint_direction_integral",
                                  "{}contact_line_tangent_integral"}) {
            rows.push_back(ChannelIdentity{.rule = Rule::UnitVectorPerMeasure, .operands = {frame, "{}contact_measure"},
                                           .tolerance = bound, .failure = bounds});
        }
        ChannelTerm speed_moment = term({"{}contact_speed_squared_integral", "{}contact_measure"});
        ChannelTerm speed_square = term({"{}contact_speed_integral", "{}contact_speed_integral"});
        ChannelTerm speed_moment_magnitude = speed_moment;
        speed_moment_magnitude.absolute = true;
        rows.push_back(ChannelIdentity{.rule = Rule::BoundedDifference,
                                       .terms = {speed_moment, speed_square, speed_moment_magnitude, speed_square},
                                       .tolerance = bound, .failure = bounds});
        ChannelTerm residual_magnitude = term({"{}contact_constitutive_residual_integral"});
        residual_magnitude.absolute = true;
        rows.push_back(ChannelIdentity{.rule = Rule::MomentBound,
                                       .terms = {residual_magnitude,
                                                 term({"{}contact_absolute_constitutive_residual_integral"})},
                                       .tolerance = {.kind = ChannelTolerance::Kind::MomentBound, .factor = 1024.0},
                                       .failure = bounds});
        const ChannelTerm slip_moment = term({"{}contact_wall_slip_speed_squared_integral", "{}contact_wetted_wall_measure"});
        const ChannelTerm slip_square = term({"{}contact_wall_slip_speed_integral", "{}contact_wall_slip_speed_integral"});
        const ChannelTerm tangential_square{
            .factors = {value("{}contact_wall_tangential_velocity_integral", Read::Norm),
                        value("{}contact_wall_tangential_velocity_integral", Read::Norm)}};
        rows.push_back(ChannelIdentity{.rule = Rule::BoundedDifference,
                                       .terms = {slip_moment, slip_square, slip_moment, slip_square, tangential_square},
                                       .tolerance = bound, .failure = bounds});
        rows.push_back(ChannelIdentity{.rule = Rule::BoundedDifference,
                                       .terms = {slip_moment, tangential_square, slip_moment, slip_square,
                                                 tangential_square},
                                       .tolerance = bound, .failure = bounds});
        rows.push_back(identity("{}contact_constitutive_residual_integral",
                                {term({"{}line_friction_residual"}), term({"declared.surface_tension", "{}cosine_deficit"})},
                                "contact-stage law residual integral", {1, -1}));
        rows.push_back(identity("{}contact_line_friction_dissipation", {term({"{}expected_line_friction_dissipation"})},
                                "contact-stage line-friction dissipation identity"));
        rows.push_back(identity("{}contact_wall_slip_dissipation",
                                {ChannelTerm{.factors = {value("{}declared.dynamic_viscosity"),
                                                         value("{}contact_wall_slip_speed_squared_integral")},
                                             .divisors = {value("{}declared.slip_length")},
                                             .leading_factors = 1u}},
                                "contact-stage wall-slip dissipation identity"));
        const std::string mean_presence = record + "contact-stage mean presence does not match its measure";
        for (const char* scalar_mean : {"{}contact_mean_dynamic_angle_radians", "{}contact_mean_dynamic_cosine",
                                        "{}contact_mean_speed", "{}contact_mean_constitutive_residual",
                                        "{}contact_mean_absolute_constitutive_residual"}) {
            rows.push_back(ChannelIdentity{.rule = Rule::PresentIffPositive,
                                           .operands = {scalar_mean, "{}contact_measure"}, .failure = mean_presence});
        }
        const auto measure_mean = [&](std::string observed, std::string integral, std::string quantity,
                                      std::string inverse = "{}inverse_contact_measure") {
            return identity(std::move(observed), {term({std::move(integral), std::move(inverse)})}, quantity);
        };
        rows.push_back(measure_mean("{}contact_mean_dynamic_angle_radians", "{}contact_dynamic_angle_integral",
                                    "mean dynamic contact angle"));
        rows.push_back(measure_mean("{}contact_mean_dynamic_cosine", "{}contact_dynamic_cosine_integral",
                                    "mean dynamic contact cosine"));
        rows.push_back(measure_mean("{}contact_mean_speed", "{}contact_speed_integral", "mean contact speed"));
        rows.push_back(measure_mean("{}contact_mean_constitutive_residual", "{}contact_constitutive_residual_integral",
                                    "mean contact constitutive residual"));
        rows.push_back(measure_mean("{}contact_mean_absolute_constitutive_residual",
                                    "{}contact_absolute_constitutive_residual_integral",
                                    "mean absolute contact constitutive residual"));
        // The vector means, component by component (k outer), on a wall with measure; zero without it.
        const auto vector_mean = [&](std::string observed, std::string integral, std::string quantity,
                                     std::string measure = "{}contact_measure",
                                     std::string inverse = "{}inverse_contact_measure") {
            auto row = identity(std::move(observed),
                                {ChannelTerm{.factors = {value(std::move(integral), Read::Component),
                                                         value(std::move(inverse))}}},
                                quantity);
            row.components = 3u;
            row.when = std::move(measure);
            return row;
        };
        const auto absent_vector = [&](std::string observed, std::string quantity,
                                       std::string measure = "{}contact_measure") {
            auto row = identity(std::move(observed), {constant(0.0)}, quantity);
            row.components = 3u;
            row.when_not = std::move(measure);
            row.separate_run = true;
            return row;
        };
        rows.push_back(vector_mean("{}contact_mean_position", "{}contact_position_integral", "mean contact position"));
        rows.push_back(vector_mean("{}contact_mean_wall_normal", "{}contact_wall_normal_integral",
                                   "mean contact wall frame"));
        rows.push_back(vector_mean("{}contact_mean_footprint_direction", "{}contact_footprint_direction_integral",
                                   "mean contact footprint frame"));
        rows.push_back(vector_mean("{}contact_mean_contact_line_tangent", "{}contact_line_tangent_integral",
                                   "mean oriented contact-line tangent"));
        rows.push_back(absent_vector("{}contact_mean_position", "absent contact position"));
        rows.push_back(absent_vector("{}contact_mean_wall_normal", "absent contact wall frame"));
        rows.push_back(absent_vector("{}contact_mean_footprint_direction", "absent contact footprint frame"));
        rows.push_back(absent_vector("{}contact_mean_contact_line_tangent", "absent oriented contact-line tangent"));
        rows.push_back(ChannelIdentity{.rule = Rule::PresentIffPositive,
                                       .operands = {"{}contact_mean_wall_slip_speed", "{}contact_wetted_wall_measure"},
                                       .failure = record + "contact-stage wall-slip mean presence does not match its "
                                                           "sharp wetted-wall measure"});
        {
            auto row = measure_mean("{}contact_mean_wall_slip_speed", "{}contact_wall_slip_speed_integral",
                                    "mean wall-slip speed", "{}inverse_wetted_wall_measure");
            row.when = "{}contact_wetted_wall_measure";
            rows.push_back(std::move(row));
        }
        rows.push_back(vector_mean("{}contact_mean_wall_tangential_velocity", "{}contact_wall_tangential_velocity_integral",
                                   "mean wall-tangential velocity", "{}contact_wetted_wall_measure",
                                   "{}inverse_wetted_wall_measure"));
        rows.push_back(absent_vector("{}contact_mean_wall_tangential_velocity", "absent wall-tangential velocity",
                                     "{}contact_wetted_wall_measure"));
        rows.push_back(ChannelIdentity{.rule = Rule::SignCensusLabel,
                                       .operands = {"{}contact_motion", "{}contact_measure",
                                                    "{}contact_advancing_qpoints", "{}contact_receding_qpoints"},
                                       .failure = record + "contact-stage motion label is inconsistent"});
        steps.push_back(CheckStep{
            .flags = {"{}contact_measure", "{}contact_dynamic_angle_integral", "{}contact_dynamic_cosine_integral",
                      "{}contact_speed_integral", "{}contact_speed_squared_integral",
                      "{}contact_constitutive_residual_integral", "{}contact_absolute_constitutive_residual_integral",
                      "{}contact_line_friction_dissipation", "{}contact_wetted_wall_measure",
                      "{}contact_wall_slip_speed_integral", "{}contact_wall_slip_speed_squared_integral",
                      "{}contact_wall_slip_dissipation", "{}contact_wall_tangential_velocity_integral",
                      "{}contact_position_integral", "{}contact_wall_normal_integral",
                      "{}contact_footprint_direction_integral", "{}contact_line_tangent_integral"},
            .rows = rows.size() - first,
            .instances = "boundary_rows",
            .failure = record + "contact-stage wall state is inconsistent or non-finite"});
        // T3: the stage's totals are the sums of its walls.
        first = rows.size();
        const auto wall_sum = [&](std::string observed, std::string per_wall, std::string quantity) {
            return ChannelIdentity{.rule = Rule::SumOverInstances, .operands = {std::move(observed)},
                                   .input = "boundary_rows", .terms = {term({std::move(per_wall)})},
                                   .tolerance = {.kind = ChannelTolerance::Kind::Summation,
                                                 .term_counts = {"boundary_row_count", "boundary_row_count"}},
                                   .failure = record + quantity + " is inconsistent"};
        };
        rows.push_back(wall_sum("contact_stage_measure", "{}contact_measure", "contact-stage total measure"));
        rows.push_back(wall_sum("contact_stage_line_friction_dissipation", "{}contact_line_friction_dissipation",
                                "contact-stage line-friction dissipation"));
        rows.push_back(wall_sum("contact_stage_wetted_wall_measure", "{}contact_wetted_wall_measure",
                                "contact-stage sharp wetted-wall measure"));
        rows.push_back(wall_sum("contact_stage_wall_slip_dissipation", "{}contact_wall_slip_dissipation",
                                "contact-stage wall-slip dissipation"));
        rows.push_back(identity("contact_stage_total_dissipation",
                                {term({"contact_stage_line_friction_dissipation"}),
                                 term({"contact_stage_wall_slip_dissipation"})},
                                "contact-stage total contact and wall dissipation"));
        steps.push_back(CheckStep{.rows = rows.size() - first});
        c.checks = std::move(rows);
        c.check_steps = std::move(steps);
        c.instance_group = "contact_walls";
        return std::make_shared<const FE::systems::RecordCatalogue>(std::move(c));
    }();
    return catalogue;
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
    bool has_constant_dynamic_viscosity)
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
                if (dynamic_law) {
                    wall.coefficients[Wall::mobility] = constantScalarValueOrThrow(
                        contactLineMobility(contact_line),
                        "free-surface discrete-functional dynamic "
                        "contact mobility");
                }
                wall.coefficients[Wall::slip_length] = constantScalarValueOrThrow(
                    contactLineSlipLength(contact_line),
                    "free-surface discrete-functional Navier slip "
                    "length");
                wall.coefficients[Wall::dynamic_viscosity] = dynamic_viscosity;
            }
        }
        declaration.switches = active_volume_energy_switch | endpoint_functional_power_switch;
        coefficients[Coefficient::density] = density;
        coefficients[Coefficient::gravitational_acceleration] = gravitational_acceleration;
        coefficients[Coefficient::gravitational_reference_point] = kGravitationalReferencePoint;
        if (static_conservative_body_force_complete) {
            declaration.switches |= static_conservative_body_force_switch;
        }
        if (has_constant_dynamic_viscosity) {
            declaration.switches |= active_volume_dissipation_switch;
            coefficients[Coefficient::dynamic_viscosity] = dynamic_viscosity;
        }
        if (const auto* external_pressure =
                std::get_if<FE::Real>(&bc.external_pressure);
            external_pressure != nullptr) {
            declaration.switches |= external_pressure_power_switch;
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
// The two-fluid staging checks (the interface state of map entry R1.9): the
// flags of the values the two-fluid stage records enter by name and the
// identities between them, with the declared coefficients ("declared.<name>")
// and the stage's rate stencil time ("level.rate_stencil_time")
// ---------------------------------------------------------------------------

/// The interface values, checked under the call's text.
[[nodiscard]] inline std::span<const FE::systems::ChannelDeclaration> twoFluidInterfaceStagingChannels()
{
    static const std::array<FE::systems::ChannelDeclaration, 28> channels{{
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
        {.name = "transient_penalty_effective_dt", .positive = true,
         .presence = FE::systems::ChannelPresence::Optional},
    }};
    return channels;
}

/// The identities between the interface values, checked under the call's text.
[[nodiscard]] inline std::span<const FE::systems::ChannelIdentity> twoFluidInterfaceStagingChecks()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    using Read = FE::systems::ChannelFactor::Read;
    static const std::array<FE::systems::ChannelIdentity, 15> checks{{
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
    }};
    return checks;
}

/// The values of a phase ("{}" takes the phase name), checked under the call's text.
[[nodiscard]] inline std::span<const FE::systems::ChannelDeclaration> twoFluidPhaseStagingChannels()
{
    static const std::array<FE::systems::ChannelDeclaration, 14> channels{{
        {.name = "{}.quadrature_point_count", .positive = true},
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
    }};
    return channels;
}

/// The identities of a phase's values ("{}" takes the phase name), checked under the call's text.
[[nodiscard]] inline std::span<const FE::systems::ChannelIdentity> twoFluidPhaseStagingChecks()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    using Read = FE::systems::ChannelFactor::Read;
    static const std::array<FE::systems::ChannelIdentity, 11> checks{{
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
    }};
    return checks;
}

/// The prescribed-target errors, checked under the call's text.
[[nodiscard]] inline std::span<const FE::systems::ChannelDeclaration> twoFluidPrescribedErrorStagingChannels()
{
    static const std::array<FE::systems::ChannelDeclaration, 3> channels{{
        {.name = "prescribed_pressure_jump_error_sq", .nonnegative = true,
         .presence = FE::systems::ChannelPresence::Optional},
        {.name = "prescribed_stress_jump_residual_sq", .nonnegative = true,
         .presence = FE::systems::ChannelPresence::Optional},
        {.name = "prescribed_viscous_traction_jump_error_sq", .nonnegative = true,
         .presence = FE::systems::ChannelPresence::Optional},
    }};
    return channels;
}

/// The two jump integrals against their phase differences, each with its own text.
[[nodiscard]] inline std::span<const FE::systems::ChannelIdentity> twoFluidTractionDifferenceStagingChecks()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Tolerance = FE::systems::ChannelTolerance::Kind;
    static const std::array<FE::systems::ChannelIdentity, 2> checks{{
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
    }};
    return checks;
}

// ---------------------------------------------------------------------------
// The free-surface energy balance: the records its channels read, its channels
// ---------------------------------------------------------------------------

/// One accepted functional group's energies, powers and rates (one row per group).
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceEnergyEndpointRecord()
{
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface accepted energy endpoint",
        .channels = {{.name = "kinetic_energy"}, {.name = "gravitational_energy"},
                     {.name = "gravitational_potential_power"}, {.name = "liquid_gas_surface_energy"},
                     {.name = "solid_liquid_wall_energy"}, {.name = "surface_wall_potential_power"},
                     {.name = "bulk_viscous_dissipation_rate"}, {.name = "external_pressure_power"},
                     {.name = "navier_slip_dissipation_rate"}, {.name = "line_friction_dissipation_rate"}}};
    return record;
}

/// The endpoint-difference kinetic work of the accepted endpoint (one row).
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceKineticWorkRecord()
{
    static const FE::systems::RecordCatalogue record{
        .subject = "free-surface backward-Euler kinetic work",
        .channels = {{.name = "kinetic_energy_before_on_endpoint_domain"}, {.name = "time_discretization_loss"}}};
    return record;
}

/// The step work of each residual-work channel, the channels in their order (one row).
[[nodiscard]] inline const FE::systems::RecordCatalogue& freeSurfaceResidualWorkRecord()
{
    static const FE::systems::RecordCatalogue record = [] {
        FE::systems::RecordCatalogue residual_work{.subject = "free-surface residual work"};
        for (const auto name : free_surface::residualWorkChannelNames) {
            residual_work.channels.push_back({.name = std::string(name)});
        }
        return residual_work;
    }();
    return record;
}

/// The channels in summation and log order (5 stored, 3 rates, 4 external and 17 numerical works), each read from a
/// record above by its readout or supplied by the candidate.  The identities read their inputs: the exterior-pressure
/// work dt P, the kinetic domain transport (kinetic energy before on the endpoint domain less the kinetic energy
/// before), the gravitational and surface/wall couplings (stored-energy change less dt times the endpoint power).
[[nodiscard]] inline std::array<std::vector<FE::systems::ChannelDeclaration>, 4> freeSurfaceEnergyChannels()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    using Readout = FE::systems::ChannelReadout;
    const auto& endpoint = freeSurfaceEnergyEndpointRecord().subject;
    const auto& kinetic_work = freeSurfaceKineticWorkRecord().subject;
    const auto& residual_work = freeSurfaceResidualWorkRecord().subject;
    return {{
        {{.name = "kinetic", .nonnegative = true, .readout = Readout{.record = endpoint, .channel = "kinetic_energy"}},
         {.name = "gravitational", .readout = Readout{.record = endpoint, .channel = "gravitational_energy"}},
         {.name = "liquid_gas_surface", .nonnegative = true,
          .readout = Readout{.record = endpoint, .channel = "liquid_gas_surface_energy"}},
         {.name = "solid_liquid_wall", .readout = Readout{.record = endpoint, .channel = "solid_liquid_wall_energy"}},
         {.name = "gas_or_compressibility"}},
        {{.name = "bulk_viscous", .readout = Readout{.record = endpoint, .channel = "bulk_viscous_dissipation_rate"}},
         {.name = "navier_slip", .readout = Readout{.record = endpoint, .channel = "navier_slip_dissipation_rate"}},
         {.name = "line_friction",
          .readout = Readout{.record = endpoint, .channel = "line_friction_dissipation_rate"}}},
        {{.name = "pressure", .identity = {.rule = Rule::StepWork, .input = "external_pressure_power"},
          .readout = Readout{.record = endpoint, .channel = "external_pressure_power"}},
         {.name = "body_force", .readout = Readout{.record = residual_work, .channel = "nonconservative_body_force"}},
         {.name = "imposed_traction"}, {.name = "open_boundary_flux"}},
        {{.name = "time_discretization",
          .readout = Readout{.record = kinetic_work, .channel = "time_discretization_loss", .negate = true}},
         {.name = "kinetic_domain_transport",
          .identity = {.rule = Rule::DomainTransport, .operands = {"kinetic"},
                       .input = "kinetic_energy_before_on_endpoint_domain"},
          .readout = Readout{.record = kinetic_work, .channel = "kinetic_energy_before_on_endpoint_domain"}},
         {.name = "gravitational_transport_coupling",
          .identity = {.rule = Rule::StoredTransport, .operands = {"gravitational"},
                       .input = "gravitational_potential_power"},
          .readout = Readout{.record = endpoint, .channel = "gravitational_potential_power"}},
         {.name = "convection", .readout = Readout{.record = residual_work, .channel = "convection"}},
         {.name = "pressure_continuity", .readout = Readout{.record = residual_work, .channel = "pressure_continuity"}},
         {.name = "surface_transport_coupling",
          .identity = {.rule = Rule::StoredTransport, .operands = {"liquid_gas_surface", "solid_liquid_wall"},
                       .input = "surface_wall_potential_power"},
          .readout = Readout{.record = endpoint, .channel = "surface_wall_potential_power"}},
         {.name = "weak_boundary", .readout = Readout{.record = residual_work, .channel = "weak_boundary"}},
         {.name = "vms_pspg", .readout = Readout{.record = residual_work, .channel = "vms_pspg"}},
         {.name = "cut_stabilization", .readout = Readout{.record = residual_work, .channel = "cut_stabilization"}},
         {.name = "ghost_penalty", .readout = Readout{.record = residual_work, .channel = "ghost_penalty"}},
         {.name = "aggregation"}, {.name = "extension"}, {.name = "pruning"}, {.name = "limiting"},
         {.name = "redistancing"}, {.name = "local_reconciliation"}, {.name = "global_correction"}},
    }};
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
/// minus dt times the endpoint potential power), the dissipation and the exterior work (dt times the power).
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

} // namespace post
} // namespace navier_stokes
} // namespace formulations
} // namespace Physics
} // namespace svmp

#endif // SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_POSTPROCESSING_H
