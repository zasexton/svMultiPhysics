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
 *        and contact stage blocks built by name through the formulation's
 *        own catalogues (NavierStokesPostProcessing.h).
 *
 * A declaration is built by name: coefficients by their Spec key, switches
 * by their catalogue name, walls by marker.  A record or a stage block is
 * built by name too: each row is a named table that starts from the
 * catalogue's all-absent row, holds the defaults below until the test sets
 * a value by its channel name, and is converted once
 * (FE::systems::rowFromValues).  After construction a test reads or changes
 * one value by its catalogue position (the post:: position constants):
 * rowValue, rowHolds.
 */

#include "FE/Core/LogRecord.h"
#include "FE/Core/ParameterValue.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesBCFactories.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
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
 * @brief One row of a test record or stage block by name: a table that starts
 *        from the catalogue's all-absent row (a table row, or a boundary's
 *        instance row with the empty instance), so every channel name is
 *        present; row() converts it once (FE::systems::rowFromValues).
 */
class NamedRecordRow {
public:
    NamedRecordRow(const FE::systems::RecordCatalogue& catalogue, bool instance_row)
        : catalogue_(&catalogue), instance_row_(instance_row)
    {
        const std::vector<FE::RecordValue> absent(FE::systems::catalogueRowSize(catalogue, instance_row));
        if (instance_row) {
            FE::systems::setRowValues(values_, catalogue, absent, {}, "");
        } else {
            FE::systems::setRowValues(values_, catalogue, absent);
        }
    }

    /// Enters @p value under the channel @p name (FE::RecordValues::set: a count as an unsigned integer, an array
    /// as a real array, std::nullopt as absent); refuses a name the row does not hold.
    template <class T>
    NamedRecordRow& set(std::string_view name, const T& value)
    {
        static_assert(!(std::is_integral_v<T> && std::is_signed_v<T>),
                      "a count, a revision or a label of a test row is unsigned");
        if (values_.find(name) == nullptr) {
            throw std::invalid_argument("A test row of the catalogue '" + catalogue_->subject +
                                        "' holds no channel '" + std::string(name) + "'.");
        }
        values_.set(name, value);
        return *this;
    }

    /// Enters +0.0 under each of @p names.
    NamedRecordRow& zero(std::initializer_list<std::string_view> names)
    {
        for (const auto name : names) {
            set(name, FE::Real{0.0});
        }
        return *this;
    }

    [[nodiscard]] std::vector<FE::RecordValue> row() const
    {
        return instance_row_ ? FE::systems::rowFromValues<FE::RecordValue>(*catalogue_, values_, {}, "")
                             : FE::systems::rowFromValues<FE::RecordValue>(*catalogue_, values_);
    }

private:
    const FE::systems::RecordCatalogue* catalogue_;
    bool instance_row_;
    FE::RecordValues values_{};
};

/**
 * @brief A record of a test built by name: the record of @p declaration on
 *        the geometry @p geometry_revision with the cut-topology revision
 *        @p cut_topology_revision.
 *
 * Defaults (test data: the values the tests' records held until set): the
 * eight values of the table row and the three of each boundary row are +0.0;
 * group() enters an optional channel group (the formulation's
 * FunctionalGroupEvaluation data names its channels) with its values +0.0
 * and its point count and revisions 0; every other channel stays absent.
 * Boundary rows are kept in the order boundary() first names them; a row
 * boundary() returns stays valid while the builder lives.
 */
class FunctionalGroupRecordBuilder {
public:
    FunctionalGroupRecordBuilder(FE::level_set::FunctionalGroupDeclaration declaration,
                                 FE::interfaces::LevelSetGeometryRevision geometry_revision,
                                 std::uint64_t cut_topology_revision = 0u)
        : table_(*declaration.catalogue, false)
    {
        record_.declaration = std::move(declaration);
        record_.geometry_revision = std::move(geometry_revision);
        record_.cut_topology_revision = cut_topology_revision;
        table_.zero({"liquid_volume", "liquid_gas_area", "wetted_wall_area", "contact_measure",
                     "liquid_gas_surface_energy", "young_wall_energy", "volume_constraint_potential",
                     "total_potential"});
    }

    template <class T>
    FunctionalGroupRecordBuilder& set(std::string_view name, const T& value)
    {
        table_.set(name, value);
        return *this;
    }

    /// Enters the optional channel group whose switch is @p switch_name (FunctionalGroupEvaluation::channel_groups),
    /// or the endpoint-difference group for "endpoint_difference".
    FunctionalGroupRecordBuilder& group(std::string_view switch_name)
    {
        const auto& evaluation = functional_group_detail::fs::freeSurfaceFunctionalGroupEvaluation();
        if (switch_name == "endpoint_difference") {
            const auto& group = evaluation.endpoint_difference;
            table_.set(group.previous_revision, std::uint64_t{0u})
                .set(group.endpoint_revision, std::uint64_t{0u})
                .set(group.point_count, std::uint64_t{0u})
                .set(group.sample_point_count, std::uint64_t{0u});
            for (const auto& channel : group.channels) {
                table_.set(channel, FE::Real{0.0});
            }
            return *this;
        }
        for (const auto& group : evaluation.channel_groups) {
            if (group.switch_name != switch_name) {
                continue;
            }
            for (const auto& channel : group.channels) {
                table_.set(channel, FE::Real{0.0});
            }
            if (!group.point_count.empty()) {
                table_.set(group.point_count, std::uint64_t{0u});
            }
            return *this;
        }
        throw std::invalid_argument("The functional-group evaluation declares no channel group '" +
                                    std::string(switch_name) + "'.");
    }

    /// The row of boundary @p marker, holding its three values at +0.0 when first named.
    NamedRecordRow& boundary(int marker)
    {
        for (auto& [held, row] : boundaries_) {
            if (held == marker) {
                return row;
            }
        }
        auto& row = boundaries_.emplace_back(marker, NamedRecordRow(*record_.declaration.catalogue, true)).second;
        row.zero({"wall_wetted_area", "wall_contact_measure", "wall_young_energy"});
        return row;
    }

    FunctionalGroupRecordBuilder& pruned(bool occurred = true)
    {
        record_.geometry_pruning_occurred = occurred;
        return *this;
    }

    /// The record's own stage block.
    FunctionalGroupRecordBuilder& stage(FE::level_set::AcceptedInterfaceStage stage)
    {
        record_.stages = {std::move(stage)};
        return *this;
    }

    FunctionalGroupRecordBuilder& secants(std::vector<FE::interfaces::CentroidSecantKinematics> secants)
    {
        record_.centroid_secants = std::move(secants);
        return *this;
    }

    [[nodiscard]] FE::level_set::FunctionalGroupRecord build() const
    {
        auto record = record_;
        record.values = table_.row();
        for (const auto& [marker, row] : boundaries_) {
            record.boundaries.push_back(FE::level_set::GroupBoundaryRow{.marker = marker, .values = row.row()});
        }
        return record;
    }

private:
    FE::level_set::FunctionalGroupRecord record_{};
    NamedRecordRow table_;
    std::deque<std::pair<int, NamedRecordRow>> boundaries_{};
};

/**
 * @brief A contact stage block of a test built by name, with the provenance
 *        @p provenance, in the formulation's contact-stage catalogue.
 *
 * Defaults (test data: the values the tests' stage blocks held until set):
 * the five totals of the table row are +0.0; each boundary row holds its
 * point counts and its motion label 0 (absent), its measures and integrals
 * +0.0 and its arrays three zeros, and its scalar means stay absent.
 * Boundary rows are kept in the order boundary() first names them; a block
 * is finalised as an evaluated one is, with its walls' two dissipations
 * derived from its integrals (finalizeContactStage).
 */
class InterfaceStageBuilder {
public:
    explicit InterfaceStageBuilder(FE::systems::AcceptedStageProvenance provenance = {})
        : table_(*functional_group_detail::post::freeSurfaceContactStageCatalogue(), false)
    {
        static_cast<FE::systems::AcceptedStageProvenance&>(stage_) = std::move(provenance);
        table_.zero({"contact_stage_measure", "contact_stage_wetted_wall_measure",
                     "contact_stage_line_friction_dissipation", "contact_stage_wall_slip_dissipation",
                     "contact_stage_total_dissipation"});
    }

    template <class T>
    InterfaceStageBuilder& set(std::string_view name, const T& value)
    {
        table_.set(name, value);
        return *this;
    }

    /// The row of boundary @p marker, holding its defaults when first named.
    NamedRecordRow& boundary(int marker)
    {
        for (auto& [held, row] : boundaries_) {
            if (held == marker) {
                return row;
            }
        }
        const auto& catalogue = *functional_group_detail::post::freeSurfaceContactStageCatalogue();
        auto& row = boundaries_.emplace_back(marker, NamedRecordRow(catalogue, true)).second;
        for (const auto name : {"contact_qpoints", "contact_advancing_qpoints", "contact_receding_qpoints",
                                "contact_stationary_qpoints", "contact_wetted_wall_qpoints", "contact_motion"}) {
            row.set(name, std::uint64_t{0u});
        }
        row.zero({"contact_measure", "contact_dynamic_angle_integral", "contact_dynamic_cosine_integral",
                  "contact_speed_integral", "contact_speed_squared_integral", "contact_constitutive_residual_integral",
                  "contact_absolute_constitutive_residual_integral", "contact_line_friction_dissipation",
                  "contact_wetted_wall_measure", "contact_wall_slip_speed_integral",
                  "contact_wall_slip_speed_squared_integral", "contact_wall_slip_dissipation"});
        for (const auto name : {"contact_wall_tangential_velocity_integral", "contact_position_integral",
                                "contact_wall_normal_integral", "contact_footprint_direction_integral",
                                "contact_line_tangent_integral", "contact_mean_wall_tangential_velocity",
                                "contact_mean_position", "contact_mean_wall_normal", "contact_mean_footprint_direction",
                                "contact_mean_contact_line_tangent"}) {
            row.set(name, std::array<FE::Real, 3>{{0.0, 0.0, 0.0}});
        }
        return row;
    }

    [[nodiscard]] FE::level_set::AcceptedInterfaceStage build() const
    {
        auto stage = stage_;
        stage.values = table_.row();
        for (const auto& [marker, row] : boundaries_) {
            stage.boundaries.push_back(FE::level_set::GroupBoundaryRow{.marker = marker, .values = row.row()});
        }
        return stage;
    }

private:
    FE::level_set::AcceptedInterfaceStage stage_{};
    NamedRecordRow table_;
    std::deque<std::pair<int, NamedRecordRow>> boundaries_{};
};

/// The two dissipations of a contact wall, derived from its speed-squared integrals and its declared coefficients:
/// the line friction int s^2 / M of a constrained wall (exactly +0.0 otherwise) and the wall slip
/// (mu / l) int |u_t|^2 (test data: the rows the finalisation derived them by before the contact stage read them
/// from the declared wall functionals; "{}" takes the empty instance).
inline const std::vector<FE::systems::ChannelDeclaration>& contactStageDissipationRows()
{
    using Rule = FE::systems::ChannelIdentity::Rule;
    static const std::vector<FE::systems::ChannelDeclaration> rows{
        {.name = "{}contact_line_friction_dissipation",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"{}contact_speed_squared_integral"}},
                                 .divisors = {{"{}declared.mobility"}}}},
                      .when = "{}declared.stage_constrained"}},
        {.name = "{}contact_wall_slip_dissipation",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {{.factors = {{"{}declared.dynamic_viscosity"},
                                             {"{}contact_wall_slip_speed_squared_integral"}},
                                 .divisors = {{"{}declared.slip_length"}},
                                 .leading_factors = 1u}}}},
    };
    return rows;
}

/// Finalises the contact stage block @p stage of @p declaration as FE finalises an evaluated block
/// (FE::level_set::finalizeInterfaceStage), after entering into each wall row the two dissipations
/// contactStageDissipationRows derives from the row's speed-squared integrals and the wall's declared values
/// (FE::level_set::functionalGroupDeclarationValues).
inline void finalizeContactStage(FE::level_set::AcceptedInterfaceStage& stage,
                                 const FE::level_set::FunctionalGroupDeclaration& declaration)
{
    using StageWall = functional_group_detail::post::FreeSurfaceContactStageBoundaryChannel;
    const auto declared = FE::level_set::functionalGroupDeclarationValues(declaration);
    const auto walls = declared.rows("boundaries");
    const std::array<std::string_view, 1> plain{""};
    for (auto& row : stage.boundaries) {
        const auto wall = std::find_if(walls.begin(), walls.end(), [&](const FE::RecordValues& values) {
            return std::get<std::int64_t>(*values.find("marker")) == row.marker;
        });
        if (wall == walls.end()) {
            throw std::invalid_argument("A test contact stage block has a row without its declared wall.");
        }
        FE::RecordValues table = *wall;
        table.set("contact_speed_squared_integral", row.values.at(StageWall::contact_speed_squared_integral))
            .set("contact_wall_slip_speed_squared_integral",
                 row.values.at(StageWall::contact_wall_slip_speed_squared_integral));
        FE::systems::deriveChannels(contactStageDissipationRows(), table, plain);
        row.values.at(StageWall::contact_line_friction_dissipation) = *table.find("contact_line_friction_dissipation");
        row.values.at(StageWall::contact_wall_slip_dissipation) = *table.find("contact_wall_slip_dissipation");
    }
    FE::level_set::finalizeInterfaceStage(stage, declaration);
}

/// The stage blocks of @p declarations at the one evaluation point (@p level, @p state) on the installed geometry
/// (FE::level_set::evaluateAcceptedInterfaceStages without a geometry transaction and without law sampling): the
/// blocks of each declaration.
inline std::vector<FE::level_set::InterfaceStageBlocks> interfaceStagesAt(
    const FE::systems::FESystem& system, std::span<const FE::level_set::FunctionalGroupDeclaration> declarations,
    const FE::systems::OperatorStageMeasurementMetadata& level, FE::Real step_length,
    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision, std::span<const FE::Real> state)
{
    const FE::timestepping::AttemptStageState point{.level = level,
                                                    .state = std::vector<FE::Real>(state.begin(), state.end())};
    return FE::level_set::evaluateAcceptedInterfaceStages(system, declarations, std::span(&point, 1u), nullptr,
                                                          step_length, previous_state_revision,
                                                          endpoint_state_revision, {});
}

/// The stage blocks of @p lists in declaration order.
inline std::vector<FE::level_set::AcceptedInterfaceStage> stageBlocks(
    const std::vector<FE::level_set::InterfaceStageBlocks>& lists)
{
    std::vector<FE::level_set::AcceptedInterfaceStage> blocks;
    for (const auto& list : lists) {
        blocks.insert(blocks.end(), list.stages.begin(), list.stages.end());
    }
    return blocks;
}

/// The stage-only records of planted stage blocks @p stages: one record per
/// block, in order, carrying only the block, as the functional group store
/// carries the pending stages of an attempt (FE::level_set::stageOnlyRecords
/// without the declarations).
inline std::vector<FE::level_set::FunctionalGroupRecord> stageCarrierRecords(
    std::span<const FE::level_set::AcceptedInterfaceStage> stages)
{
    std::vector<FE::level_set::FunctionalGroupRecord> records(stages.size());
    for (std::size_t i = 0; i < stages.size(); ++i) {
        records[i].stages.push_back(stages[i]);
    }
    return records;
}

/// The value at catalogue position @p position of @p row as @p T (std::get).
template <class T>
inline const T& rowValue(const std::vector<FE::RecordValue>& row, std::size_t position)
{
    return std::get<T>(row.at(position));
}

/// Whether @p row holds a value at catalogue position @p position (a group: its first channel).
inline bool rowHolds(const std::vector<FE::RecordValue>& row, std::size_t position)
{
    return !std::holds_alternative<std::monostate>(row.at(position));
}

/// The centroid secants of the stage block @p current against the history record @p previous (the record's own
/// derive).
inline std::vector<FE::interfaces::CentroidSecantKinematics> centroidSecants(
    const FE::level_set::FunctionalGroupRecord& previous, std::uint64_t accepted_step,
    const FE::level_set::AcceptedInterfaceStage& current)
{
    return FE::level_set::functionalGroupCentroidSecants(
        previous, accepted_step, current, previous.declaration,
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

/// Records @p records at the accepted endpoint (step, time, dt, the two state revisions and any extension map).
inline void recordFunctionalGroups(FE::systems::FESystem& system, std::uint64_t step, FE::Real time, FE::Real dt,
                                   std::uint64_t pre_maintenance_state_revision, std::uint64_t state_revision,
                                   std::span<const FE::level_set::FunctionalGroupRecord> records,
                                   std::optional<std::uint64_t> extension_map_revision = std::nullopt)
{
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
