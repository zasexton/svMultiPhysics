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
 * by their catalogue name, walls by marker.  A record of a test is stated in
 * the recorder's own form (SnapshotFunctionals' states, which that Physics
 * file keeps until the records group moves it to FE) and written through its
 * one mapping (free_surface::functionalGroupRecordOf), so the tests and
 * production share one conversion and the builder walks no catalogue.  A
 * contact stage of a test is stated wall by wall (FreeSurfaceDynamicContactState)
 * and written into the contact-stage catalogue's rows by channel name
 * (acceptedContactStageOf); FE finalises it as it finalises an evaluated
 * stage block (finalizeContactState, FE::level_set::finalizeInterfaceStage).
 */

#include "FE/Core/LogRecord.h"
#include "FE/Core/ParameterValue.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/AcceptedFunctionalRecorder.h"
#include "Physics/Formulations/NavierStokes/NavierStokesBCFactories.h"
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
        declaration_.stage_evaluation = post::freeSurfaceContactStageEvaluation();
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
    /// @p law (its tag word, with the module's point law), with its mobility (std::nullopt: none), slip length and
    /// viscosity.
    FunctionalGroupDeclarationBuilder& contactWall(int marker, FE::Real equilibrium_angle,
                                                   functional_group_detail::fs::FreeSurfaceContactLaw law,
                                                   std::optional<FE::Real> mobility, FE::Real slip_length,
                                                   FE::Real dynamic_viscosity)
    {
        using Wall = functional_group_detail::post::FreeSurfaceBoundaryCoefficient;
        auto& boundary = boundaryOf(marker);
        boundary.tags = static_cast<std::uint32_t>(law);
        boundary.point_law = &svmp::Physics::formulations::navier_stokes::Factories::ContactLaw::pointLaw;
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

/// The motion of a test contact wall, in FE::interfaces::SignCensus order (Absent, Zero, Positive, Negative,
/// Mixed): the contact-stage catalogue's census label.
enum class FreeSurfaceContactMotion : std::uint8_t { Absent, Stationary, Advancing, Receding, Mixed };

/// One contact wall of a test stage: its declared coefficients (which a stage block does not hold; FE reads them
/// from the declaration) and the contact-stage catalogue's wall channels, member by member.
struct FreeSurfaceDynamicContactWallState {
    int boundary_marker{-1};
    FE::Real equilibrium_contact_angle_radians{0.0};
    functional_group_detail::fs::FreeSurfaceContactLaw law{functional_group_detail::fs::FreeSurfaceContactLaw::DynamicRenE};
    FE::Real mobility{0.0};
    FE::Real slip_length{0.0};
    FE::Real dynamic_viscosity{0.0};
    std::size_t owned_quadrature_point_count{0u};
    std::size_t owned_advancing_point_count{0u};
    std::size_t owned_receding_point_count{0u};
    std::size_t owned_stationary_point_count{0u};
    FE::Real owned_contact_measure{0.0};
    FE::Real dynamic_angle_integral{0.0};
    FE::Real dynamic_cosine_integral{0.0};
    FE::Real contact_speed_integral{0.0};
    FE::Real contact_speed_squared_integral{0.0};
    FE::Real constitutive_residual_integral{0.0};
    FE::Real absolute_constitutive_residual_integral{0.0};
    FE::Real line_friction_dissipation{0.0};
    std::size_t owned_wetted_wall_quadrature_point_count{0u};
    FE::Real owned_wetted_wall_measure{0.0};
    FE::Real wall_slip_speed_integral{0.0};
    FE::Real wall_slip_speed_squared_integral{0.0};
    FE::Real wall_slip_dissipation{0.0};
    std::array<FE::Real, 3> wall_tangential_velocity_integral{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> contact_position_integral{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> wall_normal_integral{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> footprint_direction_integral{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> contact_line_tangent_integral{{0.0, 0.0, 0.0}};
    std::optional<FE::Real> mean_dynamic_angle_radians{};
    std::optional<FE::Real> mean_dynamic_cosine{};
    std::optional<FE::Real> mean_contact_speed{};
    std::optional<FE::Real> mean_constitutive_residual{};
    std::optional<FE::Real> mean_absolute_constitutive_residual{};
    std::optional<FE::Real> mean_wall_slip_speed{};
    std::array<FE::Real, 3> mean_wall_tangential_velocity{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> mean_contact_position{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> mean_wall_normal{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> mean_footprint_direction{{0.0, 0.0, 0.0}};
    std::array<FE::Real, 3> mean_contact_line_tangent{{0.0, 0.0, 0.0}};
    FreeSurfaceContactMotion motion{FreeSurfaceContactMotion::Absent};
};

/// A contact stage of a test, wall by wall, with the contact-stage catalogue's totals.
struct FreeSurfaceDynamicContactState {
    std::uint64_t snapshot_revision_key{0};
    FE::geometry::CutIntegrationSide active_side{FE::geometry::CutIntegrationSide::Negative};
    FE::Real surface_tension{0.0};
    std::vector<FreeSurfaceDynamicContactWallState> walls{};
    FE::Real owned_contact_measure{0.0};
    FE::Real owned_wetted_wall_measure{0.0};
    FE::Real line_friction_dissipation{0.0};
    FE::Real wall_slip_dissipation{0.0};
    FE::Real total_dissipation{0.0};
};

/**
 * @brief The stage block of @p provenance and @p state as the contact-stage catalogue's rows: its totals and one
 *        row per wall, each value entered under its channel name and converted once (FE::systems::rowFromValues).
 */
inline FE::level_set::AcceptedInterfaceStage acceptedContactStageOf(
    const FE::systems::AcceptedStageProvenance& provenance, const FreeSurfaceDynamicContactState& state,
    std::vector<std::pair<std::string, FE::Real>> declared_functional_masses)
{
    const auto& catalogue = *functional_group_detail::post::freeSurfaceContactStageCatalogue();
    FE::level_set::AcceptedInterfaceStage stage;
    static_cast<FE::systems::AcceptedStageProvenance&>(stage) = provenance;
    FE::RecordValues table;
    FE::systems::setRowValues(table, catalogue,
                              std::vector<FE::RecordValue>(FE::systems::catalogueRowSize(catalogue)));
    table.set("contact_stage_measure", state.owned_contact_measure)
        .set("contact_stage_wetted_wall_measure", state.owned_wetted_wall_measure)
        .set("contact_stage_line_friction_dissipation", state.line_friction_dissipation)
        .set("contact_stage_wall_slip_dissipation", state.wall_slip_dissipation)
        .set("contact_stage_total_dissipation", state.total_dissipation);
    stage.values = FE::systems::rowFromValues<FE::RecordValue>(catalogue, table);
    for (const auto& wall : state.walls) {
        FE::RecordValues row;
        FE::systems::setRowValues(row, catalogue,
                                  std::vector<FE::RecordValue>(FE::systems::catalogueRowSize(catalogue, true)), {}, "");
        row.set("contact_qpoints", wall.owned_quadrature_point_count)
            .set("contact_advancing_qpoints", wall.owned_advancing_point_count)
            .set("contact_receding_qpoints", wall.owned_receding_point_count)
            .set("contact_stationary_qpoints", wall.owned_stationary_point_count)
            .set("contact_measure", wall.owned_contact_measure)
            .set("contact_dynamic_angle_integral", wall.dynamic_angle_integral)
            .set("contact_dynamic_cosine_integral", wall.dynamic_cosine_integral)
            .set("contact_speed_integral", wall.contact_speed_integral)
            .set("contact_speed_squared_integral", wall.contact_speed_squared_integral)
            .set("contact_constitutive_residual_integral", wall.constitutive_residual_integral)
            .set("contact_absolute_constitutive_residual_integral", wall.absolute_constitutive_residual_integral)
            .set("contact_line_friction_dissipation", wall.line_friction_dissipation)
            .set("contact_wetted_wall_qpoints", wall.owned_wetted_wall_quadrature_point_count)
            .set("contact_wetted_wall_measure", wall.owned_wetted_wall_measure)
            .set("contact_wall_slip_speed_integral", wall.wall_slip_speed_integral)
            .set("contact_wall_slip_speed_squared_integral", wall.wall_slip_speed_squared_integral)
            .set("contact_wall_slip_dissipation", wall.wall_slip_dissipation)
            .set("contact_wall_tangential_velocity_integral", wall.wall_tangential_velocity_integral)
            .set("contact_position_integral", wall.contact_position_integral)
            .set("contact_wall_normal_integral", wall.wall_normal_integral)
            .set("contact_footprint_direction_integral", wall.footprint_direction_integral)
            .set("contact_line_tangent_integral", wall.contact_line_tangent_integral)
            .set("contact_mean_dynamic_angle_radians", wall.mean_dynamic_angle_radians)
            .set("contact_mean_dynamic_cosine", wall.mean_dynamic_cosine)
            .set("contact_mean_speed", wall.mean_contact_speed)
            .set("contact_mean_constitutive_residual", wall.mean_constitutive_residual)
            .set("contact_mean_absolute_constitutive_residual", wall.mean_absolute_constitutive_residual)
            .set("contact_mean_wall_slip_speed", wall.mean_wall_slip_speed)
            .set("contact_mean_wall_tangential_velocity", wall.mean_wall_tangential_velocity)
            .set("contact_mean_position", wall.mean_contact_position)
            .set("contact_mean_wall_normal", wall.mean_wall_normal)
            .set("contact_mean_footprint_direction", wall.mean_footprint_direction)
            .set("contact_mean_contact_line_tangent", wall.mean_contact_line_tangent)
            .set("contact_motion", static_cast<std::uint64_t>(wall.motion));
        stage.boundaries.push_back(FE::level_set::GroupBoundaryRow{
            .marker = wall.boundary_marker,
            .values = FE::systems::rowFromValues<FE::RecordValue>(catalogue, row, {}, "")});
    }
    stage.declared_functional_masses = std::move(declared_functional_masses);
    return stage;
}

/// The walls and totals of the stage block @p stage read back into @p state, whose walls keep their declared
/// coefficients (a block holds none; its rows are the walls in order).
inline FreeSurfaceDynamicContactState contactStateOf(const FE::level_set::AcceptedInterfaceStage& stage,
                                                     FreeSurfaceDynamicContactState state)
{
    using Total = functional_group_detail::post::FreeSurfaceContactStageChannel;
    using Wall = functional_group_detail::post::FreeSurfaceContactStageBoundaryChannel;
    const auto real = [](const std::vector<FE::RecordValue>& row, std::size_t k) { return std::get<FE::Real>(row.at(k)); };
    const auto count = [](const std::vector<FE::RecordValue>& row, std::size_t k) {
        return static_cast<std::size_t>(std::get<std::uint64_t>(row.at(k)));
    };
    const auto vector = [](const std::vector<FE::RecordValue>& row, std::size_t k) {
        const auto& values = std::get<std::vector<FE::Real>>(row.at(k));
        return std::array<FE::Real, 3>{{values.at(0), values.at(1), values.at(2)}};
    };
    const auto mean = [](const std::vector<FE::RecordValue>& row, std::size_t k) -> std::optional<FE::Real> {
        const auto* value = std::get_if<FE::Real>(&row.at(k));
        return value == nullptr ? std::nullopt : std::optional<FE::Real>(*value);
    };
    state.owned_contact_measure = real(stage.values, Total::contact_stage_measure);
    state.owned_wetted_wall_measure = real(stage.values, Total::contact_stage_wetted_wall_measure);
    state.line_friction_dissipation = real(stage.values, Total::contact_stage_line_friction_dissipation);
    state.wall_slip_dissipation = real(stage.values, Total::contact_stage_wall_slip_dissipation);
    state.total_dissipation = real(stage.values, Total::contact_stage_total_dissipation);
    state.walls.resize(stage.boundaries.size());
    for (std::size_t i = 0; i < stage.boundaries.size(); ++i) {
        const auto& r = stage.boundaries[i].values;
        auto& wall = state.walls[i];
        wall.boundary_marker = stage.boundaries[i].marker;
        wall.owned_quadrature_point_count = count(r, Wall::contact_qpoints);
        wall.owned_advancing_point_count = count(r, Wall::contact_advancing_qpoints);
        wall.owned_receding_point_count = count(r, Wall::contact_receding_qpoints);
        wall.owned_stationary_point_count = count(r, Wall::contact_stationary_qpoints);
        wall.owned_contact_measure = real(r, Wall::contact_measure);
        wall.dynamic_angle_integral = real(r, Wall::contact_dynamic_angle_integral);
        wall.dynamic_cosine_integral = real(r, Wall::contact_dynamic_cosine_integral);
        wall.contact_speed_integral = real(r, Wall::contact_speed_integral);
        wall.contact_speed_squared_integral = real(r, Wall::contact_speed_squared_integral);
        wall.constitutive_residual_integral = real(r, Wall::contact_constitutive_residual_integral);
        wall.absolute_constitutive_residual_integral = real(r, Wall::contact_absolute_constitutive_residual_integral);
        wall.line_friction_dissipation = real(r, Wall::contact_line_friction_dissipation);
        wall.owned_wetted_wall_quadrature_point_count = count(r, Wall::contact_wetted_wall_qpoints);
        wall.owned_wetted_wall_measure = real(r, Wall::contact_wetted_wall_measure);
        wall.wall_slip_speed_integral = real(r, Wall::contact_wall_slip_speed_integral);
        wall.wall_slip_speed_squared_integral = real(r, Wall::contact_wall_slip_speed_squared_integral);
        wall.wall_slip_dissipation = real(r, Wall::contact_wall_slip_dissipation);
        wall.wall_tangential_velocity_integral = vector(r, Wall::contact_wall_tangential_velocity_integral);
        wall.contact_position_integral = vector(r, Wall::contact_position_integral);
        wall.wall_normal_integral = vector(r, Wall::contact_wall_normal_integral);
        wall.footprint_direction_integral = vector(r, Wall::contact_footprint_direction_integral);
        wall.contact_line_tangent_integral = vector(r, Wall::contact_line_tangent_integral);
        wall.mean_dynamic_angle_radians = mean(r, Wall::contact_mean_dynamic_angle_radians);
        wall.mean_dynamic_cosine = mean(r, Wall::contact_mean_dynamic_cosine);
        wall.mean_contact_speed = mean(r, Wall::contact_mean_speed);
        wall.mean_constitutive_residual = mean(r, Wall::contact_mean_constitutive_residual);
        wall.mean_absolute_constitutive_residual = mean(r, Wall::contact_mean_absolute_constitutive_residual);
        wall.mean_wall_slip_speed = mean(r, Wall::contact_mean_wall_slip_speed);
        wall.mean_wall_tangential_velocity = vector(r, Wall::contact_mean_wall_tangential_velocity);
        wall.mean_contact_position = vector(r, Wall::contact_mean_position);
        wall.mean_wall_normal = vector(r, Wall::contact_mean_wall_normal);
        wall.mean_footprint_direction = vector(r, Wall::contact_mean_footprint_direction);
        wall.mean_contact_line_tangent = vector(r, Wall::contact_mean_contact_line_tangent);
        wall.motion = static_cast<FreeSurfaceContactMotion>(std::get<std::uint64_t>(r.at(Wall::contact_motion)));
    }
    return state;
}

/// @p state, a stage of @p declaration stated by its walls' samples, finalised as FE finalises an evaluated stage
/// block (FE::level_set::finalizeInterfaceStage): checks, derived dissipations, means, motions and totals.
inline void finalizeContactState(FreeSurfaceDynamicContactState& state,
                                 const FE::level_set::FunctionalGroupDeclaration& declaration)
{
    auto stage = acceptedContactStageOf({}, state, {});
    FE::level_set::finalizeInterfaceStage(stage, declaration);
    state = contactStateOf(stage, std::move(state));
}

/**
 * @brief An accepted contact stage of a test, wall by wall (FreeSurfaceDynamicContactState): stage() is its FE stage
 *        block (acceptedContactStageOf).
 */
struct AcceptedContactStageStates : FE::systems::AcceptedStageProvenance {
    FreeSurfaceDynamicContactState state{};
    std::vector<std::pair<std::string, FE::Real>> declared_functional_masses{};

    // NOLINTNEXTLINE(google-explicit-constructor): a test passes either form where a stage is taken.
    operator FE::level_set::AcceptedInterfaceStage() const { return stage(); }

    [[nodiscard]] FE::level_set::AcceptedInterfaceStage stage() const
    {
        return acceptedContactStageOf(*this, state, declared_functional_masses);
    }
};

/// The stage blocks of @p declarations at the one evaluation point (@p level, @p state) on the installed geometry
/// (FE::level_set::evaluateAcceptedInterfaceStages without a geometry transaction): one list per declaration.
inline std::vector<std::vector<FE::level_set::AcceptedInterfaceStage>> interfaceStagesAt(
    const FE::systems::FESystem& system, std::span<const FE::level_set::FunctionalGroupDeclaration> declarations,
    const FE::systems::OperatorStageMeasurementMetadata& level, FE::Real step_length,
    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision, std::span<const FE::Real> state)
{
    const FE::timestepping::AttemptStageState point{.level = level,
                                                    .state = std::vector<FE::Real>(state.begin(), state.end())};
    return FE::level_set::evaluateAcceptedInterfaceStages(system, declarations, std::span(&point, 1u), nullptr,
                                                          step_length, previous_state_revision,
                                                          endpoint_state_revision);
}

/// The blocks of @p lists in declaration order.
inline std::vector<FE::level_set::AcceptedInterfaceStage> stageBlocks(
    const std::vector<std::vector<FE::level_set::AcceptedInterfaceStage>>& lists)
{
    std::vector<FE::level_set::AcceptedInterfaceStage> blocks;
    for (const auto& list : lists) {
        blocks.insert(blocks.end(), list.begin(), list.end());
    }
    return blocks;
}

/**
 * @brief An accepted group of a test: the recorder's own form
 *        (free_surface::FreeSurfaceFunctionalGroupStates), with the record's
 *        cut-topology revision, its contact stage and its centroid secants:
 *        record() is its FE record, through the recorder's own mapping
 *        (free_surface::functionalGroupRecordOf).
 */
struct AcceptedFunctionalGroupStates : functional_group_detail::fs::FreeSurfaceFunctionalGroupStates {
    std::uint64_t cut_topology_revision{0};
    std::optional<AcceptedContactStageStates> contact_stage{};
    std::vector<FE::interfaces::CentroidSecantKinematics> contact_line_kinematics{};

    [[nodiscard]] FE::level_set::FunctionalGroupRecord record(
        const FE::level_set::FunctionalGroupDeclaration& declaration) const
    {
        auto record = functional_group_detail::fs::functionalGroupRecordOf(*this, declaration);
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

/// The stage-only records of planted contact stages @p values: one record per
/// stage, in order, carrying only its FE form, as the functional group store
/// carries the pending stages of an attempt (FE::level_set::stageOnlyRecords
/// without the declarations).
template <class TestType>
inline std::vector<FE::level_set::FunctionalGroupRecord> stageCarrierRecords(const std::vector<TestType>& values)
{
    std::vector<FE::level_set::FunctionalGroupRecord> records(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        records[i].stages.push_back(FE::level_set::AcceptedInterfaceStage(values[i]));
    }
    return records;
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
