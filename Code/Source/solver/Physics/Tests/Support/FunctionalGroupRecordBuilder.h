/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_TESTS_SUPPORT_FUNCTIONAL_GROUP_RECORD_BUILDER_H
#define SVMP_PHYSICS_TESTS_SUPPORT_FUNCTIONAL_GROUP_RECORD_BUILDER_H

/**
 * @file FunctionalGroupRecordBuilder.h
 * @brief Test support: free-surface functional-group declarations, records
 *        and contact stages built by name through the formulation's own
 *        catalogues (NavierStokesPostProcessing.h).
 *
 * A declaration is built by name: coefficients by their Spec key, switches
 * by their catalogue name, walls by marker.  A record or a contact stage of
 * a test is stated in the recorder's and the contact evaluator's own forms
 * (SnapshotFunctionals' states, which those Physics files keep until the
 * records group moves them to FE) and written through their one mapping
 * each (free_surface::functionalGroupRecordOf, acceptedContactStageOf), so
 * the tests and production share one conversion and the builder walks no
 * catalogue.
 */

#include "FE/Core/LogRecord.h"
#include "FE/Core/ParameterValue.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/AcceptedFunctionalRecorder.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/ContactLineStageObservables.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::Physics::test {

namespace functional_group_detail {

namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
namespace post = svmp::Physics::formulations::navier_stokes::post;

} // namespace functional_group_detail

/// A free-surface functional-group declaration built by name: the module's catalogues, unselected selectors, no
/// switch, a zero volume multiplier and no boundary until stated.
class FunctionalGroupDeclarationBuilder {
public:
    /// Continues from the declaration @p declaration (an installed one, for example).
    explicit FunctionalGroupDeclarationBuilder(FE::level_set::FunctionalGroupDeclaration declaration)
        : declaration_(std::move(declaration))
    {
    }

    FunctionalGroupDeclarationBuilder(int interface_marker, FE::FieldId level_set_field, std::string domain_id,
                                      std::string owner)
    {
        namespace post = functional_group_detail::post;
        declaration_.interface = {.level_set_field = level_set_field,
                                  .domain_id = std::move(domain_id),
                                  .interface_marker = interface_marker};
        declaration_.coefficients.resize(post::FreeSurfaceFunctionalCoefficient::count);
        declaration_.coefficients[post::FreeSurfaceFunctionalCoefficient::surface_tension] = FE::Real{0.0};
        declaration_.coefficients[post::FreeSurfaceFunctionalCoefficient::volume_multiplier] = FE::Real{0.0};
        declaration_.selectors = {{.name = "capillary_balance_method", .value = 0u},
                                  {.name = "capillary_balance_qualification", .value = 0u}};
        declaration_.prefix = post::freeSurfaceFunctionalName(interface_marker, "");
        declaration_.owner = std::move(owner);
        declaration_.catalogue = post::freeSurfaceFunctionalGroupCatalogue();
        declaration_.stage_catalogue = post::freeSurfaceContactStageCatalogue();
    }

    FunctionalGroupDeclarationBuilder& side(FE::geometry::CutIntegrationSide side)
    {
        declaration_.active_side = side;
        return *this;
    }

    /// The velocity field slot (the module's one field slot).
    FunctionalGroupDeclarationBuilder& velocityField(FE::FieldId field)
    {
        declaration_.fields = {FE::level_set::FieldSlot{
            .name = "velocity_field",
            .requirement = {.field = field, .required = FE::assembly::RequiredData::SolutionValues},
            .shape = FE::systems::FieldShapeKind::VectorField,
            .scope = FE::systems::FieldScope::VolumeCell,
            .in_unknown_vector = true}};
        return *this;
    }

    /// The coefficient whose Spec key is @p key; std::nullopt removes it.
    FunctionalGroupDeclarationBuilder& coefficient(std::string_view key, std::optional<FE::params::Value> value)
    {
        const auto& specs = declaration_.catalogue->coefficient_specs;
        for (std::size_t k = 0; k < specs.size(); ++k) {
            if (specs[k].key == key) {
                declaration_.coefficients[k] = std::move(value);
                return *this;
            }
        }
        throw std::invalid_argument("The functional-group catalogue declares no coefficient '" + std::string(key) +
                                    "'.");
    }

    /// Sets (or with @p on false clears) the switch bit named @p name in the catalogue's switch_names.
    FunctionalGroupDeclarationBuilder& enable(std::string_view name, bool on = true)
    {
        const auto& names = declaration_.catalogue->switch_names;
        for (std::size_t bit = 0; bit < names.size(); ++bit) {
            if (names[bit] == name) {
                const auto mask = std::uint32_t{1u} << bit;
                declaration_.switches = on ? (declaration_.switches | mask) : (declaration_.switches & ~mask);
                return *this;
            }
        }
        throw std::invalid_argument("The functional-group catalogue declares no switch '" + std::string(name) + "'.");
    }

    FunctionalGroupDeclarationBuilder& select(functional_group_detail::fs::FreeSurfaceCapillaryBalanceMethod method,
                                              functional_group_detail::fs::FreeSurfaceCapillaryBalanceQualification
                                                  qualification)
    {
        declaration_.selectors[0].value = static_cast<std::uint32_t>(method);
        declaration_.selectors[1].value = static_cast<std::uint32_t>(qualification);
        return *this;
    }

    /// A Young wall: the boundary @p marker with its equilibrium angle and no stage tag.
    FunctionalGroupDeclarationBuilder& wall(int marker, FE::Real equilibrium_angle)
    {
        auto& boundary = boundaryOf(marker);
        boundary.coefficients[functional_group_detail::post::FreeSurfaceBoundaryCoefficient::
                                  equilibrium_contact_angle_radians] = equilibrium_angle;
        return *this;
    }

    /// A contact-stage wall: the Young wall @p marker (its angle as given) evaluated at the contact stage under
    /// @p law (its tag word), with its mobility (std::nullopt: none), slip length and viscosity.
    FunctionalGroupDeclarationBuilder& contactWall(int marker, FE::Real equilibrium_angle,
                                                   functional_group_detail::fs::FreeSurfaceContactLaw law,
                                                   std::optional<FE::Real> mobility, FE::Real slip_length,
                                                   FE::Real dynamic_viscosity)
    {
        using Wall = functional_group_detail::post::FreeSurfaceBoundaryCoefficient;
        auto& boundary = boundaryOf(marker);
        boundary.tags = static_cast<std::uint32_t>(law);
        boundary.coefficients[Wall::equilibrium_contact_angle_radians] = equilibrium_angle;
        boundary.coefficients[Wall::mobility] =
            mobility.has_value() ? std::optional<FE::params::Value>(*mobility) : std::nullopt;
        boundary.coefficients[Wall::slip_length] = slip_length;
        boundary.coefficients[Wall::dynamic_viscosity] = dynamic_viscosity;
        return *this;
    }

    [[nodiscard]] FE::level_set::FunctionalGroupDeclaration build() const { return declaration_; }

private:
    FE::level_set::GroupBoundaryDeclaration& boundaryOf(int marker)
    {
        for (auto& boundary : declaration_.boundaries) {
            if (boundary.marker == marker) {
                return boundary;
            }
        }
        auto& boundary = declaration_.boundaries.emplace_back();
        boundary.marker = marker;
        boundary.coefficients.resize(functional_group_detail::post::FreeSurfaceBoundaryCoefficient::count);
        return boundary;
    }

    FE::level_set::FunctionalGroupDeclaration declaration_{};
};

/**
 * @brief A free-surface functional-group declaration of a test in the
 *        evaluators' coefficient form (SnapshotFunctionals' parameter
 *        types): build() states it by name (FunctionalGroupDeclarationBuilder).
 *
 * Every Young wall is a declared wall; a dynamic-contact coefficient is the
 * stage evaluation of the Young wall of its marker (its law the tag word;
 * a prescribed angle's zero mobility is no mobility), and of no wall when no
 * Young wall of that marker has its angle, so that the declaration is
 * refused as the evaluators' form refused it.  The velocity field is the
 * declaration's one field slot.
 */
struct FunctionalGroupDeclarationValues {
    int interface_marker{-1};
    FE::FieldId level_set_field{FE::INVALID_FIELD_ID};
    FE::FieldId velocity_field{FE::INVALID_FIELD_ID};
    std::string geometry_domain_id{};
    functional_group_detail::fs::FreeSurfaceDiscreteFunctionalParameters parameters{};
    std::optional<functional_group_detail::fs::FreeSurfaceActiveVolumeEnergyParameters>
        active_volume_energy_parameters{};
    bool static_conservative_body_force_complete{false};
    std::optional<functional_group_detail::fs::FreeSurfaceActiveVolumeDissipationParameters>
        active_volume_dissipation_parameters{};
    std::optional<functional_group_detail::fs::FreeSurfaceExternalPressurePowerParameters>
        external_pressure_power_parameters{};
    bool endpoint_functional_power_enabled{false};
    functional_group_detail::fs::FreeSurfaceCapillaryBalanceMethod capillary_balance_method{
        functional_group_detail::fs::FreeSurfaceCapillaryBalanceMethod::Unselected};
    functional_group_detail::fs::FreeSurfaceCapillaryBalanceQualification capillary_balance_qualification{
        functional_group_detail::fs::FreeSurfaceCapillaryBalanceQualification::Unselected};
    std::string owner_component{};

    // NOLINTNEXTLINE(google-explicit-constructor): a test passes either form where a declaration is taken.
    operator FE::level_set::FunctionalGroupDeclaration() const { return build(); }

    [[nodiscard]] FE::level_set::FunctionalGroupDeclaration build() const
    {
        namespace fs = functional_group_detail::fs;
        using Wall = functional_group_detail::post::FreeSurfaceBoundaryCoefficient;
        FunctionalGroupDeclarationBuilder builder(interface_marker, level_set_field, geometry_domain_id,
                                                  owner_component);
        builder.velocityField(velocity_field)
            .side(parameters.active_side)
            .coefficient("surface_tension", parameters.surface_tension)
            .coefficient("volume_multiplier", parameters.volume_multiplier)
            .select(capillary_balance_method, capillary_balance_qualification);
        for (const auto& young : parameters.young_wall_coefficients) {
            builder.wall(young.boundary_marker, young.equilibrium_contact_angle_radians);
        }
        for (const auto& contact : parameters.dynamic_contact_coefficients) {
            const bool prescribed = contact.law == fs::FreeSurfaceContactLaw::PrescribedAngle;
            builder.contactWall(contact.boundary_marker, contact.equilibrium_contact_angle_radians, contact.law,
                                prescribed && contact.mobility == FE::Real{0.0}
                                    ? std::nullopt
                                    : std::optional<FE::Real>(contact.mobility),
                                contact.slip_length, contact.dynamic_viscosity);
        }
        if (active_volume_energy_parameters.has_value()) {
            builder.enable("active_volume_energy")
                .coefficient("density", active_volume_energy_parameters->density)
                .coefficient("gravitational_acceleration", active_volume_energy_parameters->gravitational_acceleration)
                .coefficient("gravitational_reference_point",
                             active_volume_energy_parameters->gravitational_reference_point);
        }
        builder.enable("static_conservative_body_force_complete", static_conservative_body_force_complete);
        if (active_volume_dissipation_parameters.has_value()) {
            builder.enable("active_volume_dissipation")
                .coefficient("dynamic_viscosity", active_volume_dissipation_parameters->dynamic_viscosity);
        }
        if (external_pressure_power_parameters.has_value()) {
            builder.enable("external_pressure_power")
                .coefficient("external_pressure", external_pressure_power_parameters->external_pressure);
        }
        builder.enable("endpoint_functional_power", endpoint_functional_power_enabled);
        auto declaration = builder.build();
        // A stage wall without a Young wall of its marker and angle has no angle.
        for (auto& boundary : declaration.boundaries) {
            const bool young = std::any_of(
                parameters.young_wall_coefficients.begin(), parameters.young_wall_coefficients.end(),
                [&](const auto& candidate) {
                    return candidate.boundary_marker == boundary.marker &&
                           FE::params::get<FE::Real>(
                               boundary.coefficients[Wall::equilibrium_contact_angle_radians].value_or(
                                   FE::params::Value{FE::Real{-1.0}}))
                                   .value_or(FE::Real{-1.0}) == candidate.equilibrium_contact_angle_radians;
                });
            if (!young) {
                boundary.coefficients[Wall::equilibrium_contact_angle_radians] = std::nullopt;
            }
        }
        return declaration;
    }
};

/**
 * @brief An accepted contact stage of a test in the contact evaluator's form
 *        (SnapshotFunctionals' FreeSurfaceDynamicContactState): stage() is its
 *        FE stage block, through the evaluator's own mapping
 *        (free_surface::acceptedContactStageOf).
 */
struct AcceptedContactStageStates : FE::systems::AcceptedStageProvenance {
    functional_group_detail::fs::FreeSurfaceDynamicContactState state{};
    std::vector<std::pair<std::string, FE::Real>> declared_functional_masses{};

    // NOLINTNEXTLINE(google-explicit-constructor): a test passes either form where a stage is taken.
    operator FE::level_set::AcceptedInterfaceStage() const { return stage(); }

    [[nodiscard]] FE::level_set::AcceptedInterfaceStage stage() const
    {
        return functional_group_detail::fs::acceptedContactStageOf(*this, state, declared_functional_masses);
    }
};

/**
 * @brief An accepted group of a test in the recorder's form (the states of
 *        free_surface::FreeSurfaceFunctionalGroupStates), with the record's
 *        cut-topology revision, its contact stage and its centroid secants:
 *        record() is its FE record, through the recorder's own mapping
 *        (free_surface::functionalGroupRecordOf).
 */
struct AcceptedFunctionalGroupStates {
    int interface_marker{-1};
    FE::interfaces::LevelSetGeometryRevision geometry_revision{};
    std::uint64_t cut_topology_revision{0};
    bool geometry_pruning_occurred{false};
    functional_group_detail::fs::FreeSurfaceDiscreteFunctionalState state{};
    std::optional<functional_group_detail::fs::FreeSurfaceDiscreteFunctionalVariationState> endpoint_functional_power{};
    std::optional<functional_group_detail::fs::FreeSurfaceActiveVolumeEnergyState> active_volume_energy{};
    std::optional<functional_group_detail::fs::FreeSurfaceActiveVolumeDissipationState> active_volume_dissipation{};
    std::optional<functional_group_detail::fs::FreeSurfaceExternalPressurePowerState> external_pressure_power{};
    std::optional<functional_group_detail::fs::FreeSurfaceBackwardEulerKineticWorkState> backward_euler_kinetic_work{};
    std::optional<AcceptedContactStageStates> contact_stage{};
    std::vector<FE::interfaces::CentroidSecantKinematics> contact_line_kinematics{};

    [[nodiscard]] FE::level_set::FunctionalGroupRecord record(
        const FE::level_set::FunctionalGroupDeclaration& declaration) const
    {
        auto record = functional_group_detail::fs::functionalGroupRecordOf(
            functional_group_detail::fs::FreeSurfaceFunctionalGroupStates{
                .interface_marker = interface_marker,
                .geometry_revision = geometry_revision,
                .geometry_pruning_occurred = geometry_pruning_occurred,
                .state = state,
                .endpoint_functional_power = endpoint_functional_power,
                .active_volume_energy = active_volume_energy,
                .active_volume_dissipation = active_volume_dissipation,
                .external_pressure_power = external_pressure_power,
                .backward_euler_kinetic_work = backward_euler_kinetic_work},
            declaration);
        record.cut_topology_revision = cut_topology_revision;
        if (contact_stage.has_value()) {
            record.stages = {contact_stage->stage()};
        }
        record.centroid_secants = contact_line_kinematics;
        return record;
    }
};

/**
 * @brief A recorded group read back for a test: its values in the recorder's
 *        form (free_surface::functionalGroupStatesOf, by catalogue position),
 *        with the record's stamp, revisions, declaration, cut-topology
 *        revision, own stage block and centroid secants as the record holds
 *        them.
 */
struct RecordedFunctionalGroup : functional_group_detail::fs::FreeSurfaceFunctionalGroupStates {
    std::uint64_t accepted_step{0};
    FE::Real accepted_time{0.0};
    FE::Real dt{0.0};
    std::uint64_t pre_maintenance_endpoint_state_revision{0};
    std::uint64_t state_revision{0};
    std::optional<std::uint64_t> extension_map_revision{};
    FE::level_set::FunctionalGroupDeclaration declaration{};
    std::uint64_t cut_topology_revision{0};
    std::optional<FE::level_set::AcceptedInterfaceStage> contact_stage{};
    std::vector<FE::interfaces::CentroidSecantKinematics> contact_line_kinematics{};
};

inline RecordedFunctionalGroup recordedGroup(const FE::level_set::FunctionalGroupRecord& record)
{
    RecordedFunctionalGroup group;
    static_cast<functional_group_detail::fs::FreeSurfaceFunctionalGroupStates&>(group) =
        functional_group_detail::fs::functionalGroupStatesOf(record);
    group.accepted_step = record.stamp.step;
    group.accepted_time = record.stamp.time;
    group.dt = record.stamp.dt;
    group.pre_maintenance_endpoint_state_revision = record.pre_maintenance_state_revision;
    group.state_revision = record.state_revision;
    group.extension_map_revision = record.extension_map_revision;
    group.declaration = record.declaration;
    group.cut_topology_revision = record.cut_topology_revision;
    if (!record.stages.empty()) {
        group.contact_stage = record.stages.back();
    }
    group.contact_line_kinematics = record.centroid_secants;
    return group;
}

/// The FE forms of the test forms @p values (declarations, stages).
template <class FeType, class TestType>
inline std::vector<FeType> feForms(const std::vector<TestType>& values)
{
    return std::vector<FeType>(values.begin(), values.end());
}

/// The value at catalogue position @p position of @p row as @p T (std::get).
template <class T>
inline const T& rowValue(const std::vector<FE::RecordValue>& row, std::size_t position)
{
    return std::get<T>(row.at(position));
}

/// The records of @p groups, the group i under declaration i of @p system (each group whose marker no declaration
/// holds under the declaration at its position, so that a misordered group reaches the record's check).
inline std::vector<FE::level_set::FunctionalGroupRecord> acceptedRecords(
    const FE::systems::FESystem& system, std::span<const AcceptedFunctionalGroupStates> groups)
{
    const auto declarations = FE::level_set::functionalGroupHistory(system).declarations();
    std::vector<FE::level_set::FunctionalGroupRecord> records;
    records.reserve(groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const FE::level_set::FunctionalGroupDeclaration* declaration =
            i < declarations.size() ? &declarations[i] : nullptr;
        for (const auto& candidate : declarations) {
            if (candidate.interface.interface_marker == groups[i].interface_marker) {
                declaration = &candidate;
            }
        }
        if (declaration == nullptr) {
            throw std::invalid_argument("A functional-group test record has no declaration.");
        }
        records.push_back(groups[i].record(*declaration));
    }
    return records;
}

/// The centroid secants of @p current's stage against the history record @p previous (the record's own derive).
inline std::vector<FE::interfaces::CentroidSecantKinematics> centroidSecants(
    const FE::level_set::FunctionalGroupRecord& previous, std::uint64_t accepted_step,
    const AcceptedContactStageStates& current)
{
    return FE::level_set::functionalGroupCentroidSecants(
        previous, accepted_step, current.stage(), previous.declaration,
        functional_group_detail::fs::freeSurfaceFunctionalGroupTexts().secant_channels);
}

/// A declared coefficient of @p declaration at catalogue position @p k (post::FreeSurfaceFunctionalCoefficient).
inline FE::Real declaredReal(const FE::level_set::FunctionalGroupDeclaration& declaration, std::size_t k)
{
    return FE::params::get<FE::Real>(declaration.coefficients[k].value()).value();
}

/// The effective coefficient of @p boundary at position @p k (post::FreeSurfaceBoundaryCoefficient): its declared
/// value or its spec's default.
inline FE::Real boundaryReal(const FE::level_set::FunctionalGroupDeclaration& declaration,
                             const FE::level_set::GroupBoundaryDeclaration& boundary, std::size_t k)
{
    return FE::params::get<FE::Real>(
               FE::params::valueOrDefault(declaration.catalogue->boundary_coefficient_specs[k], boundary.coefficients[k])
                   .value())
        .value();
}

/// Whether @p declaration sets the switch bit @p bit (post::FreeSurfaceFunctionalSwitch).
inline bool switchOn(const FE::level_set::FunctionalGroupDeclaration& declaration, std::uint32_t bit)
{
    return (declaration.switches & bit) != 0u;
}

/// The boundaries of @p declaration evaluated at the contact stage, in order.
inline std::vector<const FE::level_set::GroupBoundaryDeclaration*> stageBoundaries(
    const FE::level_set::FunctionalGroupDeclaration& declaration)
{
    std::vector<const FE::level_set::GroupBoundaryDeclaration*> boundaries;
    for (const auto& boundary : declaration.boundaries) {
        if ((boundary.tags & functional_group_detail::fs::StageEvaluated) != 0u) {
            boundaries.push_back(&boundary);
        }
    }
    return boundaries;
}

/// Declares @p declaration in the functional groups of @p system with the formulation's texts.
inline void declareFunctionalGroup(FE::systems::FESystem& system, FE::level_set::FunctionalGroupDeclaration declaration)
{
    FE::level_set::functionalGroupHistory(system).declare(std::move(declaration),
                                                          functional_group_detail::fs::freeSurfaceFunctionalGroupTexts());
}

/// Records @p groups at the accepted endpoint (step, time, dt, the two state revisions and any extension map).
inline void recordFunctionalGroups(FE::systems::FESystem& system, std::uint64_t step, FE::Real time, FE::Real dt,
                                   std::uint64_t pre_maintenance_state_revision, std::uint64_t state_revision,
                                   std::span<const AcceptedFunctionalGroupStates> groups,
                                   std::optional<std::uint64_t> extension_map_revision = std::nullopt)
{
    const auto records = acceptedRecords(system, groups);
    FE::level_set::functionalGroupHistory(system).record(
        FE::level_set::FunctionalGroupEndpoint{.stamp = {.step = step, .time = time, .dt = dt},
                                               .pre_maintenance_state_revision = pre_maintenance_state_revision,
                                               .state_revision = state_revision,
                                               .extension_map_revision = extension_map_revision},
        records);
}

/// The accepted history and the declarations of the functional groups of @p system.
inline std::span<const FE::level_set::FunctionalGroupRecord> acceptedGroupHistory(const FE::systems::FESystem& system)
{
    return FE::level_set::functionalGroupHistory(system).history();
}
inline std::span<const FE::level_set::FunctionalGroupDeclaration> groupDeclarations(const FE::systems::FESystem& system)
{
    return FE::level_set::functionalGroupHistory(system).declarations();
}

} // namespace svmp::Physics::test

#endif // SVMP_PHYSICS_TESTS_SUPPORT_FUNCTIONAL_GROUP_RECORD_BUILDER_H
