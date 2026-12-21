/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_LEVELSET_ACCEPTEDINTERFACERECORDS_H
#define SVMP_FE_LEVELSET_ACCEPTEDINTERFACERECORDS_H

/**
 * @file AcceptedInterfaceRecords.h
 * @brief Declared groups of quantities of a level-set interface and their
 *        accepted records.
 *
 * A formulation declares, as data, a group of quantities of one generated
 * interface (FunctionalGroupDeclaration): the interface's identity, the
 * active side, the fields it reads (FieldSlot), its switches, coefficients,
 * boundaries (GroupBoundaryDeclaration) and selectors, and the record
 * catalogues (systems::RecordCatalogue) that state its channels, its checks
 * and the admissibility of its declarations.  FunctionalGroupHistory installs
 * a declaration after checking it against its catalogue, in a fixed order of
 * checks whose texts are the owner's data (FunctionalGroupTexts), and records
 * each accepted group (one FunctionalGroupRecord per declaration): it checks
 * every record against its declaration, its catalogue's ordered checks and
 * the accepted history, then appends it, or accepts an identical replay, and
 * prints it through the owner's record layout.
 *
 * A record holds its values in catalogue order (positional rows of
 * RecordValue, systems::setRowValues), one row per boundary of the record
 * and a list of accepted stage blocks (AcceptedInterfaceStage), each with its
 * own provenance, values and boundary rows.  functionalGroupRecordValues
 * names every value of a record, so that a record layout prints it and the
 * catalogue's checks read it.
 *
 * The same attachment keeps the owners of the system's residual-work
 * channels and its one external-work coverage.
 */

#include "Core/LogRecord.h"
#include "Core/ParameterValue.h"
#include "Core/Types.h"
#include "Core/WordDigest.h"
#include "Assembly/AssemblyKernel.h"
#include "Geometry/CutQuadrature.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "LevelSet/LevelSetGeometry.h"
#include "Systems/AcceptedStageRecords.h"
#include "Systems/EnergyBalanceLedger.h"
#include "Systems/FieldRegistry.h"
#include "Systems/OperatorStageMetadata.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {

namespace systems {
class CollectiveCommunicator;
class FESystem;
struct DeclarationCoverageTexts;
}

namespace level_set {

// ---------------------------------------------------------------------------
// Declarations
// ---------------------------------------------------------------------------

/// One field a declared group reads: the field requirement (field id, required
/// data, side of a two-sided trace), its shape and scope, whether it belongs
/// to the unknown vector, and the name its catalogue gives it.
struct FieldSlot {
    std::string name{};
    assembly::FieldRequirement requirement{};
    systems::FieldShapeKind shape{systems::FieldShapeKind::ScalarField};
    systems::FieldScope scope{systems::FieldScope::VolumeCell};
    bool in_unknown_vector{false};
};

/// One selector of a declaration and its chosen value (0: not chosen).
using systems::SelectorChoice;

/**
 * @brief One boundary of a declared group: its marker, its tag word, its
 *        coefficient values (in the catalogue's boundary_coefficient_specs
 *        order; absent: std::nullopt) and the stateless per-point law of a
 *        boundary evaluated at a stage.
 *
 * The law is excluded from the declaration's words and from its equality.
 */
struct GroupBoundaryDeclaration {
    int marker{-1};
    std::uint32_t tags{0};
    std::vector<std::optional<params::Value>> coefficients{};
    interfaces::SnapshotPointLaw point_law{nullptr};
};

/**
 * @brief A declared group of quantities of one interface.
 *
 * @p coefficients follow @p catalogue's coefficient_specs; @p boundaries are
 * ascending and unique once installed; the group's declared functionals are
 * named "<prefix><quantity>".  @p stage_catalogue states the values of a
 * stage block; a group with a boundary evaluated at a stage needs one.
 */
struct FunctionalGroupDeclaration {
    LevelSetGeometryDeclaration interface{};
    geometry::CutIntegrationSide active_side{geometry::CutIntegrationSide::Negative};
    std::vector<FieldSlot> fields{};
    std::uint32_t switches{0};
    std::vector<std::optional<params::Value>> coefficients{};
    std::vector<GroupBoundaryDeclaration> boundaries{};
    std::vector<SelectorChoice> selectors{};
    std::string prefix{};
    std::string owner{};
    std::shared_ptr<const systems::RecordCatalogue> catalogue{};
    std::shared_ptr<const systems::RecordCatalogue> stage_catalogue{};
};

/// The canonical words of @p declaration: the interface identity, the side,
/// each field slot, the switch word, each coefficient (a presence word, then
/// its value), each boundary (marker, tag word, its coefficients), the
/// selectors, the prefix and the owner.  Every real equal to zero is written
/// as +0; the point laws and the catalogues are not words.
[[nodiscard]] CanonicalWords functionalGroupDeclarationWords(const FunctionalGroupDeclaration& declaration);

/// Two declarations with the same words.
[[nodiscard]] bool sameFunctionalGroupDeclaration(const FunctionalGroupDeclaration& a,
                                                  const FunctionalGroupDeclaration& b);

/// The content key of @p declaration: a word digest
/// (kWordsShortBasisCanonicalZero) of its words, read with 0 as 1.  Never
/// printed or persisted; equal declarations have equal keys.
[[nodiscard]] std::uint64_t functionalGroupContentKey(const FunctionalGroupDeclaration& declaration);

/// Whether @p declaration has a boundary evaluated at a stage (a tag word
/// with a bit of its catalogue's stage_boundary_tags).
[[nodiscard]] bool hasStageBoundary(const FunctionalGroupDeclaration& declaration);

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

/// The per-boundary values of a record or a stage block: the marker and an
/// instance row of the catalogue (its channels whose name holds "{}").
struct GroupBoundaryRow {
    int marker{-1};
    std::vector<RecordValue> values{};
};

/**
 * @brief One accepted stage of an interface: its provenance, a table row of
 *        its stage catalogue, its boundary rows (the boundaries evaluated at
 *        a stage, ascending) and the absolute masses of the declared
 *        functionals it evaluated.
 */
struct AcceptedInterfaceStage : systems::AcceptedStageProvenance {
    std::vector<RecordValue> values{};
    std::vector<GroupBoundaryRow> boundaries{};
    std::vector<std::pair<std::string, Real>> declared_functional_masses{};
};

/**
 * @brief One record of a declared group.
 *
 * An evaluated record carries a copy of its declaration and a zero stamp;
 * FunctionalGroupHistory::record writes the accepted endpoint and the
 * installed declaration into the records it appends.  @p values is a table
 * row of the declaration's catalogue (an absent optional channel holds the
 * absent value); @p stages is empty, or holds the record's stage blocks (the
 * last one the record's own stage).
 */
struct FunctionalGroupRecord {
    systems::AcceptedGroupStamp stamp{};
    std::uint64_t pre_maintenance_state_revision{0};
    std::uint64_t state_revision{0};
    std::optional<std::uint64_t> extension_map_revision{};
    FunctionalGroupDeclaration declaration{};
    interfaces::LevelSetGeometryRevision geometry_revision{};
    std::uint64_t cut_topology_revision{0};
    bool geometry_pruning_occurred{false};
    std::vector<RecordValue> values{};
    std::vector<GroupBoundaryRow> boundaries{};
    std::vector<AcceptedInterfaceStage> stages{};
    std::vector<interfaces::CentroidSecantKinematics> centroid_secants{};
};

/// The accepted endpoint a group is recorded for: its accepted step, the
/// state revisions before and after maintenance and any extension-map
/// revision.
struct FunctionalGroupEndpoint {
    systems::AcceptedGroupStamp stamp{};
    std::uint64_t pre_maintenance_state_revision{0};
    std::uint64_t state_revision{0};
    std::optional<std::uint64_t> extension_map_revision{};
};

// ---------------------------------------------------------------------------
// The owner's data
// ---------------------------------------------------------------------------

/// The names of the instance channels of a stage catalogue that a centroid
/// secant reads: the measure, the mean position, the mean direction and the
/// mean field speed.
struct CentroidSecantChannels {
    std::string measure{};
    std::string mean_position{};
    std::string mean_direction{};
    std::string mean_field_speed{};
};

/**
 * @brief The owner's data of a functional group family: the refusal texts of
 *        install and record, in the order of the checks, the names a secant
 *        reads and the two record layouts.
 *
 * Every refusal throws InvalidArgumentException with its text; "{}" in a
 * text takes the value the comment names (RecordValues::instanceText, in
 * order).
 */
struct FunctionalGroupTexts {
    // ---- install ----
    std::string declarations_closed{};
    std::string interface_marker{};
    std::string level_set_field_unknown{};
    std::string level_set_field_shape{};
    std::string domain_id_empty{};
    std::string owner_empty{};
    /// One per selector of the catalogue: a value the selector does not take.
    std::vector<std::string> selector_value{};
    /// Some but not all selectors chosen.
    std::string selectors_together{};
    /// Any other combination the catalogue does not admit.
    std::string selection_inadmissible{};
    /// A switch whose selector is not chosen.
    std::string selector_dependency{};
    std::string active_side{};
    /// One per coefficient of the catalogue.
    std::vector<std::string> coefficient{};
    /// A switch without the switch it requires.
    std::string switch_dependency{};
    /// A boundary's marker or a coefficient that holds for every tag word.
    std::string boundary{};
    std::string boundary_duplicate{};
    /// A boundary's tag word or a coefficient its tags condition.
    std::string boundary_tags{};
    std::string slot_unregistered{};
    std::string slot_shape{};
    /// {} the interface marker, {} the owner holding it.
    std::string interface_owned{};
    /// {} the interface marker, {} the owner holding the single-owner switches.
    std::string single_owner{};
    // ---- record ----
    std::string endpoint_incomplete{};
    std::string setup_incomplete{};
    std::string record_count{};
    std::string record_order{};
    std::string geometry_revision_incomplete{};
    std::string geometry_provenance{};
    std::string stage_presence{};
    std::string stage_provenance_incomplete{};
    std::string stage_endpoint_revision{};
    std::string stage_time{};
    std::string stage_shape{};
    std::string stage_parameter_family{};
    std::string stage_fraction{};
    std::string stage_step{};
    std::string stage_geometry{};
    std::string secants_without_stage{};
    std::string secant_incomplete{};
    /// One per check of centroidSecantKinematicsFailure, in its order.
    std::array<std::string, 5> secant_check{};
    std::string initial_secants{};
    std::string history_incomplete{};
    std::string history_alignment{};
    std::string history_order{};
    std::string secant_binding{};
    std::string replay_provenance{};
    std::string replay_differs{};
    // ---- data ----
    CentroidSecantChannels secant_channels{};
    /// The printed declaration and the printed accepted record.
    RecordLayout declaration_layout{};
    RecordLayout record_layout{};
};

/// The texts of the residual-work and external-work declarations; "{}" in
/// operator_not_installed and duplicate takes the operator or the channel.
struct WorkChannelTexts {
    std::string after_setup{};
    std::string channel_invalid{};
    std::string owner_empty{};
    std::string applicability_invalid{};
    std::string operator_missing{};
    std::string operator_not_installed{};
    std::string operator_named{};
    std::string duplicate{};
};

// ---------------------------------------------------------------------------
// The store and its handle
// ---------------------------------------------------------------------------

/// The functional groups of one FE system (its attachment): the declarations
/// and their accepted history, the residual-work and external-work owners,
/// the owner's texts (set by the first declaration) and, per installed
/// declaration, the gathered check-step flags of its catalogue and of its
/// stage catalogue (gatherCheckStepFlags).
struct FunctionalGroupStore {
    systems::AcceptedStageRecordStore<FunctionalGroupDeclaration, FunctionalGroupRecord> groups{};
    std::vector<systems::ResidualWorkDeclaration> residual_work{};
    std::optional<systems::ExternalWorkCoverage> external_work{};
    std::optional<FunctionalGroupTexts> texts{};
    std::vector<std::array<std::vector<std::vector<systems::ChannelDeclaration>>, 2>> check_step_flags{};
};

/// A handle on the functional groups of an FE system.
class FunctionalGroupHistory {
public:
    explicit FunctionalGroupHistory(systems::FESystem& system);

    /**
     * @brief Installs @p declaration after checking it against its catalogue,
     *        keeps the declarations sorted by interface marker and prints the
     *        declaration record (texts.declaration_layout).
     *
     * The checks, each with its text: declarations still open; a nonnegative
     * interface marker; a registered scalar volume level-set field; a domain
     * id and an owner; each selector's value, the combination of the
     * selectors, the selectors the switches require; the active side; each
     * coefficient in order, a switch dependency right after the coefficients
     * its required bit conditions; the boundaries sorted by marker, a
     * nonnegative marker and every unconditioned boundary coefficient, then a
     * unique marker; each boundary's tag word and its conditioned
     * coefficients; each needed field slot registered with its shape, scope
     * and unknown-vector membership; one declaration per interface marker; one
     * declaration of the single-owner switches.  A declaration without a
     * catalogue, or with a stage boundary and no stage catalogue, is a defect
     * (std::invalid_argument).
     */
    void declare(FunctionalGroupDeclaration declaration, const FunctionalGroupTexts& texts);

    /// Declares the owner of one residual-work channel, one of @p channel_names.
    void declareResidualWork(systems::ResidualWorkDeclaration declaration,
                             std::span<const std::string_view> channel_names,
                             const WorkChannelTexts& texts);

    /// Declares the system's one external-work coverage.
    void declareExternalWorkCoverage(systems::ExternalWorkCoverage coverage, const WorkChannelTexts& texts);

    [[nodiscard]] std::span<const FunctionalGroupDeclaration> declarations() const noexcept;
    [[nodiscard]] std::span<const systems::ResidualWorkDeclaration> residualWork() const noexcept;
    [[nodiscard]] const std::optional<systems::ExternalWorkCoverage>& externalWorkCoverage() const noexcept;

    /**
     * @brief Checks one accepted group (one record per declaration, in
     *        declaration order) and appends it, or accepts an identical
     *        replay of the latest group; prints each appended record
     *        (texts.record_layout).
     *
     * Per record: its interface, its geometry provenance, its catalogue's
     * check derives and ordered checks; for a group with stage boundaries its
     * own stage block (presence, recorded time level, revisions, geometry
     * provenance) and the stage catalogue's checks; its centroid secants.
     * Then against the history: the latest group whole and aligned, the order
     * of the accepted steps, and either the secants of a new step or the
     * identical replay of the latest one.  Without declarations it records
     * nothing and refuses records (InvalidArgumentException, an FE text: no
     * owner has given texts).
     */
    void record(const FunctionalGroupEndpoint& endpoint, std::span<const FunctionalGroupRecord> records);

    [[nodiscard]] std::span<const FunctionalGroupRecord> history() const noexcept;

private:
    systems::FESystem* system_;
    FunctionalGroupStore* store_;
};

/// The functional groups of an FE system, read-only; empty without them.
class ConstFunctionalGroupHistory {
public:
    explicit ConstFunctionalGroupHistory(const systems::FESystem& system) noexcept;

    [[nodiscard]] std::span<const FunctionalGroupDeclaration> declarations() const noexcept;
    [[nodiscard]] std::span<const systems::ResidualWorkDeclaration> residualWork() const noexcept;
    [[nodiscard]] const std::optional<systems::ExternalWorkCoverage>& externalWorkCoverage() const noexcept;
    [[nodiscard]] std::span<const FunctionalGroupRecord> history() const noexcept;

private:
    const FunctionalGroupStore* store_{nullptr};
};

/// The functional groups of @p system (created on first use).
[[nodiscard]] FunctionalGroupHistory functionalGroupHistory(systems::FESystem& system);

/// The functional groups of @p system, read-only.
[[nodiscard]] ConstFunctionalGroupHistory functionalGroupHistory(const systems::FESystem& system) noexcept;

// ---------------------------------------------------------------------------
// Coverage and named values
// ---------------------------------------------------------------------------

/// Whether the system declares a group, and a group with a stage boundary.
struct FunctionalGroupCoverage {
    bool has_group{false};
    bool has_stage_group{false};
};

/**
 * @brief Every rank holds the same ordered declarations
 *        (systems::requireCollectiveDeclarationCoverage): their count, each
 *        content key, each interface marker and selector value, and the
 *        count of declarations with a stage boundary.  Collective.
 */
[[nodiscard]] FunctionalGroupCoverage requireFunctionalGroupCoverage(
    std::span<const FunctionalGroupDeclaration> declarations,
    const systems::CollectiveCommunicator& comm,
    const systems::DeclarationCoverageTexts& texts);

/**
 * @brief The named values of the printed declaration record.
 *
 * interface_marker, level_set_field, geometry_domain_id, isovalue, the field
 * id of each slot its catalogue's slot needs name (INVALID_FIELD_ID when the
 * declaration has no such slot), active_side (the side's number), each
 * selector by name, owner, "declared.<switch name>" for each switch bit and
 * "declared.<key>" for each coefficient's effective value (absent when it has
 * none); one row of the child group "boundaries" per boundary with marker,
 * tags, "declared.<tag name>" and "declared.<key>".
 */
[[nodiscard]] RecordValues functionalGroupDeclarationValues(const FunctionalGroupDeclaration& declaration);

/**
 * @brief The named values of @p record of @p declaration, which the printed
 *        record and the checks of @p catalogue read.
 *
 * The stamp (accepted_step, accepted_time, step_length), the state revisions
 * (pre_maintenance_state_revision, state_revision, extension_map_revision),
 * the declaration's identity, slots, selectors, owner, side, switches and
 * coefficients as functionalGroupDeclarationValues names them, the geometry
 * revision's words (geometry_source_id, geometry_domain_id,
 * geometry_isovalue, source_layout_revision, source_value_revision,
 * mesh_geometry_revision, mesh_topology_revision, ownership_revision,
 * numbering_revision, quadrature_policy_key, snapshot_revision),
 * cut_topology_revision and geometry_pruning_occurred; the table row under
 * the channel names; each boundary row twice, under "row.<i>." (the name list
 * boundary_rows lists the rows) and as a child row of the catalogue's
 * instance_group, each with marker, tags, "declared.<tag name>",
 * "declared.<key>" (the values the declaration gives the row's marker) and
 * out_of_order (0 when the marker is nonnegative and above the row before);
 * boundary_row_count, declared_boundary_count and
 * listed_declared_boundary_count.  The record's own stage block: stage_time
 * (absent without a stage), stage_fraction, stage_previous_state_revision,
 * stage_endpoint_state_revision, stage_state_revision,
 * stage_snapshot_revision, stage_source_value_revision and
 * stage_integrator_parameters, the table row of the stage catalogue, and its
 * boundary rows as child rows of the stage catalogue's instance_group with
 * the names above and the centroid secant of the row's marker
 * (secant.previous_accepted_step absent without one, then
 * secant.previous_accepted_time, secant.previous_stage_time,
 * secant.previous_stage_state_revision, secant.previous_snapshot_revision,
 * secant.stage_time_interval, secant.projected_centroid_speed,
 * secant.mean_field_speed, secant.field_minus_geometric_speed,
 * secant.previous_mean_position, secant.projection_direction).
 */
[[nodiscard]] RecordValues functionalGroupRecordValues(const FunctionalGroupRecord& record,
                                                       const FunctionalGroupDeclaration& declaration,
                                                       const systems::RecordCatalogue& catalogue);

/**
 * @brief The centroid secants of @p current, the own stage block of a record
 *        of @p declaration at @p accepted_step, against the own stage block
 *        of @p previous (interfaces::deriveCentroidSecantKinematics over the
 *        stage catalogue's instance channels @p channels names); empty when
 *        @p previous has no stage block.
 */
[[nodiscard]] std::vector<interfaces::CentroidSecantKinematics> functionalGroupCentroidSecants(
    const FunctionalGroupRecord& previous, std::uint64_t accepted_step, const AcceptedInterfaceStage& current,
    const FunctionalGroupDeclaration& declaration, const CentroidSecantChannels& channels);

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_ACCEPTEDINTERFACERECORDS_H
