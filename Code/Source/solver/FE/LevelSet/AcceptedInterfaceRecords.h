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
 * channels and its one external-work coverage, and the stage blocks of the
 * current attempt: one stage-only record per declaration (stageOnlyRecords)
 * as the store's pending group, with the attempt-wide evidence they were
 * evaluated from (PendingStageEvidence).  They are staged at the attempt's
 * final candidate, bound to its accepted endpoint, taken into the records the
 * accepted group appends, and discarded on rejection and after publication.
 * The capture of the operator stage those blocks are evaluated at is FE's
 * attempt-stage participant (timestepping::AttemptStageParticipant), whose
 * context stageCaptureContext builds from the declarations and the owner's
 * data.  evaluateAcceptedInterfaceStages evaluates the blocks: for each
 * declared group with a boundary evaluated at a stage, the declared moments
 * and point law of its stage data (InterfaceStageData) sampled on the
 * agreed snapshot of its interface at each evaluation point of an attempt,
 * reduced across ranks and finalised by the data's rows.
 */

#include "Core/LogRecord.h"
#include "Core/ParameterValue.h"
#include "Core/Types.h"
#include "Core/WordDigest.h"
#include "Assembly/AssemblyKernel.h"
#include "Geometry/CutQuadrature.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "LevelSet/LevelSetContactCellConstraint.h"
#include "LevelSet/LevelSetGeometry.h"
#include "Systems/AcceptedStageRecords.h"
#include "Systems/EnergyBalanceLedger.h"
#include "Systems/FieldRegistry.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "TimeStepping/StepParticipants.h"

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

namespace timestepping {
struct DiscreteEnergyLaw;
}

namespace level_set {

class ConservativePhaseGeometryTransaction;
struct InterfaceStageData;
struct InterfaceChannelValues;
struct MaintenanceLedgerSchema;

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
 * stage block; a group with a boundary evaluated at a stage needs one, and
 * @p stage_evaluation states how such a block is evaluated
 * (evaluateAcceptedInterfaceStages).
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
    std::shared_ptr<const InterfaceStageData> stage_evaluation{};
};

/// The canonical words of @p declaration: the interface identity, the side,
/// each field slot, the switch word, each coefficient (a presence word, then
/// its value), each boundary (marker, tag word, its coefficients), the
/// selectors, the prefix and the owner.  Every real equal to zero is written
/// as +0; the point laws, the catalogues and the stage evaluation are not
/// words.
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

/// The absolute mass of one declared functional that a record or a stage
/// block evaluated: its name, its boundary when it is a per-boundary
/// functional, its quantity and the mass.
struct DeclaredFunctionalMass {
    std::string name{};
    std::optional<int> boundary{};
    std::string quantity{};
    Real absolute_mass{0.0};

    bool operator==(const DeclaredFunctionalMass&) const = default;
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
    std::vector<DeclaredFunctionalMass> declared_functional_masses{};
};

/**
 * @brief One record of a declared group.
 *
 * An evaluated record carries a copy of its declaration and a zero stamp;
 * FunctionalGroupHistory::record writes the accepted endpoint and the
 * installed declaration into the records it appends.  @p values is a table
 * row of the declaration's catalogue (an absent optional channel holds the
 * absent value); @p stages is empty, or holds the record's stage blocks in
 * evaluation order, one per evaluation point of its level (the last one the
 * record's own stage, ownStage).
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

/// The own stage block of @p record, or nullptr when it carries none: the
/// only block when none carries a sample index, otherwise the last block.  The
/// points of a level with evaluation samples are evaluated with the own
/// stage's sample (systems::ownStageSampleIndex of the issued level) last, and
/// the record keeps the evaluation order, so the last block is the own stage's
/// wherever that sample sits in the level's list.
[[nodiscard]] const AcceptedInterfaceStage* ownStage(const FunctionalGroupRecord& record) noexcept;

/// The accepted endpoint a group is recorded for: its accepted step, the
/// state revisions before and after maintenance and any extension-map
/// revision, the time level of the accepted attempt and the energy law the
/// integrator issued for it.
struct FunctionalGroupEndpoint {
    systems::AcceptedGroupStamp stamp{};
    std::uint64_t pre_maintenance_state_revision{0};
    std::uint64_t state_revision{0};
    std::optional<std::uint64_t> extension_map_revision{};
    /// The level of the accepted attempt.  Null only for a record of a state
    /// that no attempt produced (the initial baseline) and for direct calls
    /// that record outside a time loop; a participant passes the resolved
    /// level of every accepted attempt, so null is never an opt-out of the
    /// endpoint-difference group's gate (recordAcceptedFunctionalGroups).
    const systems::OperatorStageMeasurementMetadata* level{nullptr};
    /// The energy law the integrator issued for the accepted attempt, as the
    /// participant holds it (timestepping::StepIntegrationSource::energyLaw at
    /// the attempt's start); null when level is null, and when the
    /// participant evaluates no energy law for the run.
    const timestepping::DiscreteEnergyLaw* law{nullptr};
};

// ---------------------------------------------------------------------------
// How the records of a group are evaluated (the owner's data)
// ---------------------------------------------------------------------------

/// The channels the value of a declared functional "<prefix><quantity>"
/// fills: each named channel of a record that holds a value (an absent
/// channel stays absent), or, for a per-boundary quantity, the named instance
/// channel of the boundary's row.
struct DeclaredQuantityChannels {
    std::string quantity{};
    std::vector<std::string> channels{};
};

/// A declared quantity a record requires: always (empty @p when_present), or
/// when the record holds a value of the channel @p when_present.
struct RequiredQuantity {
    std::string quantity{};
    std::string when_present{};
};

/// A per-boundary quantity a record requires on each of its boundaries that
/// the interface meets (a contact domain of the snapshot), when the boundary
/// rows hold its channel; only on a declared boundary when @p declared_only.
struct RequiredBoundaryQuantity {
    std::string quantity{};
    bool declared_only{false};
};

/// The snapshot rules whose owned points a channel group counts
/// (interfaces::ownedSnapshotRulePointCount).
enum class GroupPointRule : std::uint8_t {
    None,          ///< no point count
    ActiveVolume,  ///< the volume rules of the declaration's active side
    Interface,     ///< the interface rules
};

/// The texts of one channel group's attach, each thrown as
/// std::runtime_error on every rank; "{}" takes the interface marker.
struct ChannelGroupAttachTexts {
    /// The state is empty on some rank, or its size differs across ranks.
    std::string state_incomplete{};
    /// Some rank has no cut integration context.
    std::string context_missing{};
    /// The snapshot of the record's revision is not stored on some rank ("{}").
    std::string snapshot_storage{};
    /// The group's structure failed on another rank ("{}").
    std::string evaluation_failed{};
};

/**
 * @brief One optional channel group of a group's records.
 *
 * Present in the record of every declaration whose switch named
 * @p switch_name (RecordCatalogue::switch_names) is set, when the record is
 * evaluated with a state: @p channels of the
 * table row and @p boundary_channels of each boundary row become present as
 * +0.0, and @p point_count holds the snapshot's owned point count of
 * @p point_rule summed over the ranks.  @p derives run when the record holds
 * the group, after the record's declared quantities are written.
 */
struct RecordChannelGroup {
    std::string switch_name{};
    std::vector<std::string> channels{};
    std::vector<std::string> boundary_channels{};
    std::string point_count{};
    GroupPointRule point_rule{GroupPointRule::None};
    std::vector<systems::ChannelDeclaration> derives{};
    ChannelGroupAttachTexts texts{};
};

/// The texts of the endpoint-difference group's attach, each thrown as
/// std::runtime_error on every rank; "{}" takes the interface marker.
struct EndpointDifferenceTexts {
    /// The previous state is given on some ranks only.
    std::string previous_presence_differs{};
    /// A state is empty, or the two states' sizes differ, on some rank.
    std::string state_incomplete{};
    std::string context_missing{};
    /// The field revisions of the previous and the endpoint state
    /// (systems::collectiveFieldRevision).
    systems::FieldRevisionTexts previous_revision{};
    systems::FieldRevisionTexts endpoint_revision{};
    std::string snapshot_storage{};
    std::string evaluation_failed{};
    /// Its point count differs from its channel group's ("{}").
    std::string point_count_differs{};
};

/**
 * @brief The group of a record evaluated on the previous and the endpoint
 *        state of an accepted step (the endpoint-difference group).
 *
 * Present, when the record is evaluated with a previous state that its gate
 * admits (recordAcceptedFunctionalGroups), in the record of every declaration
 * whose switch of channel group @p group is set: @p channels
 * become present as +0.0, @p previous_revision and @p endpoint_revision hold
 * the field revisions of the declared slot @p field_slot on the two states,
 * and @p point_count the owned point count of the active side's volume rules,
 * which must equal the group's.  The declared quantity @p quantity is then
 * evaluated on the previous state (@p previous_value; its absolute mass under
 * "<prefix><previous_mass>") and on the difference of the two states
 * (@p difference_value, "<prefix><difference_mass>"), and @p derives run.
 */
struct EndpointDifferenceGroup {
    std::size_t group{0};
    std::string field_slot{};
    std::string previous_revision{};
    std::string endpoint_revision{};
    std::string point_count{};
    std::vector<std::string> channels{};
    std::string quantity{};
    std::string previous_value{};
    std::string difference_value{};
    std::string previous_mass{};
    std::string difference_mass{};
    std::vector<systems::ChannelDeclaration> derives{};
    EndpointDifferenceTexts texts{};
};

/// The reasons an accepted group's endpoint-difference groups cannot bind to
/// the latest accepted group (endpointWorkBindingFailure).
struct EndpointWorkBindingTexts {
    /// A zero-duration record whose previous and endpoint revisions differ.
    std::string zero_duration_revisions_differ{};
    /// No group was accepted before.
    std::string no_previous_group{};
    /// The history holds fewer records than declarations.
    std::string incomplete_history{};
    /// The latest group is not aligned with the declarations.
    std::string latest_group_misaligned{};
    /// The latest group's record has no endpoint-difference group.
    std::string previous_without_group{};
    /// The previous revision differs from the latest group's endpoint revision.
    std::string previous_revision_differs{};
};

/**
 * @brief The texts of the evaluation and recording of a group's records, in
 *        the order of their checks; "{}" takes, in order, the values the
 *        comment names.
 *
 * Each collective refusal is thrown as std::runtime_error on every rank, a
 * local one as std::invalid_argument.
 */
struct FunctionalGroupEvaluationTexts {
    // ---- the layouts (functionalGroupLayouts) ----
    std::string declarations_differ{};
    std::string context_missing{};
    std::string declaration_content_differs{};
    std::string declaration_words_differ{};
    /// The agreed snapshot of each interface (agreedInterfaceSnapshot).
    InterfaceSnapshotAgreementTexts snapshot{};
    /// The snapshot's revision is incomplete (local).
    std::string snapshot_incomplete{};
    /// The boundary markers of a record (interfaces::activeSideBoundaryMarkers).
    interfaces::SnapshotMarkerTexts boundary_markers{};
    /// {} the interface marker.
    std::string boundary_count_differs{};
    std::string boundary_order_differs{};
    std::string boundary_declared_differs{};
    std::string boundary_coefficients_differ{};
    // ---- the declared quantities of a record ----
    /// {} the interface marker, {} the functional's name.
    std::string quantity_missing{};
    /// {} the interface marker, {} the group's prefix, {} the boundary, {} the quantity.
    std::string boundary_quantity_missing{};
    /// {} the interface marker.
    std::string forms_differ{};
    // ---- the accepted group (recordAcceptedFunctionalGroups) ----
    std::string pre_maintenance_revision{};
    std::string state_revision{};
    std::string stage_coverage_differs{};
    std::string stage_markers{};
    std::string record_context_missing{};
    std::string record_snapshot_missing{};
    /// {} the interface marker.
    std::string stage_coverage_mismatch{};
    std::string undeclared_stage{};
    std::string latest_group{};
    std::string latest_provenance{};
    // ---- the values a maintenance ledger reads (interfaceChannelValuesOf) ----
    std::string maintenance_order_differs{};
    std::string maintenance_snapshot_missing{};
};

/**
 * @brief How the records of a functional group family are evaluated: the
 *        channel groups (in attach order) and the endpoint-difference group,
 *        the channels each declared quantity fills, the per-boundary
 *        quantities in their evaluation passes, the quantities a record
 *        requires, the quantity suffixes evaluated at a stage instead, the
 *        derive rows of the totals, the texts and the two record layouts.
 *
 * The mass layout prints one accepted record's absolute masses
 * (accepted_step, interface_marker, the name list "quantities" with
 * "mass.<quantity>", and one row of the child group "boundaries" per boundary
 * with "boundary" and the same names); the binding layout prints an
 * endpoint-difference binding that some rank could not establish
 * (accepted_step, "reason" absent when this rank has none), by the root.
 */
struct FunctionalGroupEvaluation {
    std::vector<RecordChannelGroup> channel_groups{};
    EndpointDifferenceGroup endpoint_difference{};
    std::vector<DeclaredQuantityChannels> quantities{};
    std::vector<std::vector<DeclaredQuantityChannels>> boundary_passes{};
    std::vector<RequiredQuantity> required_quantities{};
    std::vector<RequiredBoundaryQuantity> required_boundary_quantities{};
    std::vector<std::string> stage_quantity_suffixes{};
    std::vector<systems::ChannelDeclaration> derives{};
    FunctionalGroupEvaluationTexts texts{};
    EndpointWorkBindingTexts binding{};
    RecordLayout mass_layout{};
    RecordLayout binding_layout{};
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
 * @brief The owner's texts of the pending stage blocks of an attempt.
 *
 * The staging's agreed phase, the refusal of the ranks whose staging passed
 * when another rank's failed, and the refusal of a history that would
 * overflow (systems::AcceptedStageRecords::stagePendingCollectively); the
 * refusal of a finalized endpoint that is not the one the blocks were built
 * from (systems::requireEndpointUnchanged) and the texts of their binding to
 * the accepted endpoint (systems::bindAcceptedStagesToEndpointRevision).
 */
struct PendingStageTexts {
    const char* staging_phase{nullptr};
    const char* staging_remote{nullptr};
    const char* staging_overflow{nullptr};
    const char* endpoint_changed{nullptr};
    systems::EndpointBindingTexts binding{};
};

/**
 * @brief The owner's data of the capture of the operator stage at which the
 *        boundaries of a group evaluated at a stage are evaluated.
 *
 * The tag and texts of the incidence fingerprint of those boundaries, the
 * factor of the capture's time identities and the texts of the capture and of
 * its field slices.  The fields a capture keeps are the declarations' own
 * (interfaceStageCapturedFields).
 */
struct InterfaceStageCaptureData {
    std::uint64_t boundary_fingerprint_tag{0};
    systems::record_support::BoundaryIncidenceTexts boundary_fingerprint_texts{};
    Real identity_factor{0.0};
    timestepping::AttemptStageTexts texts{};
    systems::FieldSliceTexts slice_texts{};
};

/**
 * @brief The owner's data of the contact-cell constraints taken from the
 *        own stage blocks of an attempt
 *        (captureAcceptedStageBoundaryConstraints, FE/LevelSet/Maintenance).
 *
 * The tag bits of a constrained boundary and the texts of the capture's
 * refusals, each thrown as std::runtime_error on every rank; "{}" takes the
 * interface marker (RecordValues::instanceText).
 */
struct StageBoundaryConstraintData {
    /// A boundary whose tag word holds any of these bits is constrained.
    std::uint32_t boundary_tags{0};
    /// Some rank has no cut integration context.
    const char* context_missing{nullptr};
    /// Some snapshot of the context is not current on some rank.
    const char* snapshot_stale{nullptr};
    /// The own stage blocks' interface markers are not unique and
    /// nonnegative on some rank.
    const char* stage_markers{nullptr};
    /// A group with a constrained boundary has no own stage block on some
    /// rank ("{}").
    const char* stage_missing{nullptr};
    /// The snapshot of the stage block's revision key is not stored on some
    /// rank ("{}").
    const char* stage_snapshot_missing{nullptr};
    /// The stage block's geometry revision is incomplete, or not that
    /// snapshot's revision of the group's interface, on some rank.
    const char* stage_snapshot_provenance{nullptr};
    /// The texts of the rule loop (snapshotContactRuleConstraints).
    ContactRuleConstraintTexts rules{};
};

/**
 * @brief The owner's data of a functional group family: the refusal texts of
 *        install and record, in the order of the checks, the names a secant
 *        reads, the two record layouts and the data of the stage blocks of an
 *        attempt.
 *
 * Every refusal of install and record throws InvalidArgumentException with
 * its text; "{}" in a text takes the value the comment names
 * (RecordValues::instanceText, in order).  The stage blocks' texts are those
 * of the FE services that refuse (PendingStageTexts, InterfaceStageCaptureData,
 * StageBoundaryConstraintData).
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
    // ---- the stage blocks of an attempt ----
    /// Their staging, endpoint and binding texts.
    PendingStageTexts pending_stages{};
    /// The capture of the operator stage they are evaluated at.
    InterfaceStageCaptureData stage_capture{};
    /// The contact-cell constraints taken from them
    /// (captureAcceptedStageBoundaryConstraints).
    StageBoundaryConstraintData stage_constraints{};
    // ---- the evaluation of the records ----
    FunctionalGroupEvaluation evaluation{};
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

/**
 * @brief The attempt-wide evidence of the pending stage blocks: the states
 *        at the evaluation points they were evaluated at, in evaluation
 *        order (the level's own stage last), the accepted contact-cell
 *        constraints taken from them, and the revision of the endpoint state
 *        they were built from.
 */
struct PendingStageEvidence {
    std::vector<timestepping::AttemptStageState> stage_states{};
    std::vector<LevelSetContactCellConstraint> boundary_constraints{};
    std::uint64_t endpoint_state_revision{0};
};

// ---------------------------------------------------------------------------
// The evaluation of stage blocks
// ---------------------------------------------------------------------------

/**
 * @brief The owner's texts of the evaluation of stage blocks.
 *
 * The collective refusals, each thrown as std::runtime_error on every rank
 * ("{}" takes the interface marker, RecordValues::instanceText), and the
 * phase words of the two agreed phases; the diagnostic context and field name
 * of the field evaluator; the local refusals (std::invalid_argument): the
 * coefficients of the law, the sampler's texts, and the finalisation's texts
 * for a failing flag or a row without its own text and for a non-finite
 * total.
 */
struct InterfaceStageEvaluationTexts {
    /// The agreed phase that prepares the blocks' storage.
    std::string_view preparation_phase{};
    /// The number of groups with a stage boundary differs across ranks.
    std::string_view groups_differ{};
    /// The level, the step length or the state revisions are not complete
    /// (operatorStageTimeIdentities, timestepping::timeLevelParametersAgree).
    std::string_view provenance_incomplete{};
    /// The state time or the step length differs across ranks.
    std::string_view clocks_differ{};
    /// The size of a state differs across ranks.
    std::string_view state_sizes_differ{};
    /// Some rank has no cut integration context.
    std::string_view context_missing{};
    /// A group's interface marker, field or stage-boundary count differs.
    std::string_view group_words_differ{};
    /// A stage boundary's marker, tag word or coefficients differ ("{}").
    std::string_view boundary_words_differ{};
    /// The agreed snapshot of the interface (agreedInterfaceSnapshot).
    InterfaceSnapshotAgreementTexts snapshot{};
    /// The field evaluator's diagnostic context and field name.
    std::string_view field_context{};
    std::string_view field_name{};
    /// The local evaluation failed on some rank ("{}").
    std::string_view evaluation_failed{};
    /// The number of a block's boundary rows differs ("{}").
    std::string_view boundary_count_differs{};
    /// The agreed phase that finalises the reduced blocks.
    std::string_view completion_phase{};
    /// The count of a group's declared per-boundary functionals differs ("{}").
    std::string_view boundary_functionals_differ{};
    /// The law's coefficients of the group, and of a stage boundary, are not
    /// admissible.
    std::string_view group_coefficients{};
    std::string_view boundary_coefficients{};
    /// The sampler's refusals (interfaces::sampleSnapshot).
    interfaces::SnapshotSampleTexts samples{};
    /// A failing flag, or a failing row without its own text, of a boundary.
    std::string_view invalid_values{};
    /// A total that fails its flags.
    std::string_view nonfinite_totals{};
};

/// One declared moment of a stage evaluation and the stage catalogue's
/// instance channels it fills: its sum (a real, or the real array of its
/// accumulators) and, when the catalogue keeps one, its mean.
struct InterfaceStageMoment {
    interfaces::SampleMoment moment{};
    std::string sum{};
    std::string mean{};
};

/// The stage catalogue's instance channels of one point frame: the point
/// count and the measure.
struct InterfaceStageFrameChannels {
    std::string point_count{};
    std::string measure{};
};

/**
 * @brief How the stage blocks of a declared group are evaluated
 *        (evaluateAcceptedInterfaceStages).
 *
 * The sampled field is the declared slot @p field_slot.  The point law of the
 * group's stage boundaries (GroupBoundaryDeclaration::point_law) reads, per
 * boundary, the group coefficients at the coefficient_specs positions
 * @p law_group_coefficients, then the boundary's coefficients in spec order,
 * and writes @p law_output_count outputs.  The sampler's moments, its frames
 * and its sign census fill the named instance channels of the stage
 * catalogue: per frame (interfaces::SnapshotFrameKind order) the point count
 * and the measure; per moment its sum and mean; the counts of census points
 * above and below zero, the remainder of the census frame's points, and the
 * census label (interfaces::SignCensus).  A mean whose channel the stage
 * catalogue declares Always is zero where its frame has no positive measure.
 *
 * The finalisation (finalizeInterfaceStage) reads a table of the block's
 * boundary rows (instances "row.<i>.", name list "boundary_rows"), each with
 * the boundary's declared values ("{}declared.<tag name>",
 * "{}declared.<key>") and the verdict of its coefficients
 * (systems::firstInadmissibleCoefficient) as the real 1 or 0 under
 * @p coefficients_admissible.  It checks @p boundary_flags and
 * @p boundary_checks per boundary, derives @p boundary_derives (a derive
 * that replaces a sampled channel), enters the means and census labels,
 * derives the table's @p totals and checks @p total_flags.  The stage
 * catalogue's table channels are the @p totals: the block's table row is
 * read from the totals alone (another table channel is a defect of the
 * data, std::logic_error).  The declared
 * per-boundary functionals of @p boundary_functionals (quantity, the
 * instance channel it replaces) are evaluated after the reduction, and the
 * totals are derived again.  @p identity_factor is the factor of the level's
 * time identities (systems::operatorStageTimeIdentities).
 */
struct InterfaceStageData {
    std::string field_slot{};
    std::vector<std::size_t> law_group_coefficients{};
    std::size_t law_output_count{0};
    std::vector<InterfaceStageMoment> moments{};
    std::array<InterfaceStageFrameChannels, 2> frames{};
    std::optional<interfaces::SampleQuantity> census_quantity{};
    interfaces::SnapshotFrameKind census_frame{interfaces::SnapshotFrameKind::BoundarySubset};
    std::string census_above{};
    std::string census_below{};
    std::string census_remainder{};
    std::string census_label{};
    std::string coefficients_admissible{};
    std::vector<systems::ChannelDeclaration> boundary_flags{};
    std::vector<systems::ChannelIdentity> boundary_checks{};
    std::vector<systems::ChannelDeclaration> boundary_derives{};
    std::vector<systems::ChannelDeclaration> totals{};
    std::vector<systems::ChannelDeclaration> total_flags{};
    std::vector<std::pair<std::string, std::string>> boundary_functionals{};
    Real identity_factor{0.0};
    InterfaceStageEvaluationTexts texts{};
};

// ---------------------------------------------------------------------------
// The store and its handle
// ---------------------------------------------------------------------------

/// The functional groups of one FE system (its attachment): the declarations
/// and their accepted history, the residual-work and external-work owners,
/// the owner's texts (set by the first declaration) and, per installed
/// declaration, the gathered check-step flags of its catalogue and of its
/// stage catalogue (gatherCheckStepFlags).  The pending group of the
/// declarations' store holds the stage-only records of the current attempt,
/// and pending_stage_evidence their evidence.
struct FunctionalGroupStore {
    systems::AcceptedStageRecordStore<FunctionalGroupDeclaration, FunctionalGroupRecord> groups{};
    std::vector<systems::ResidualWorkDeclaration> residual_work{};
    std::optional<systems::ExternalWorkCoverage> external_work{};
    std::optional<FunctionalGroupTexts> texts{};
    std::vector<std::array<std::vector<std::vector<systems::ChannelDeclaration>>, 2>> check_step_flags{};
    PendingStageEvidence pending_stage_evidence{};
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
     * check derives and ordered checks; for a group with stage boundaries the
     * presence of its own stage block, then per stage block in order its
     * recorded time level and the sample index it names, its revisions, its
     * geometry provenance and the stage catalogue's checks; the centroid
     * secants of its own stage block.
     * Then against the history: the latest group whole and aligned, the order
     * of the accepted steps, and either the secants of a new step or the
     * identical replay of the latest one.  Without declarations it records
     * nothing and refuses records (InvalidArgumentException, an FE text: no
     * owner has given texts).
     */
    void record(const FunctionalGroupEndpoint& endpoint, std::span<const FunctionalGroupRecord> records);

    [[nodiscard]] std::span<const FunctionalGroupRecord> history() const noexcept;

    // ---- The stage blocks of the current attempt ----

    /// The pending stage-only records of the current attempt (empty when none
    /// is staged).
    [[nodiscard]] std::span<const FunctionalGroupRecord> pendingStages() const noexcept;

    /**
     * @brief Stages @p records (stageOnlyRecords, one per declaration) as the
     *        pending group of the attempt, on every rank of @p comm or on
     *        none, and keeps @p evidence beside them.
     *
     * systems::AcceptedStageRecords::stagePendingCollectively with the
     * owner's texts.pending_stages (staging_phase, staging_remote,
     * staging_overflow); the evidence is kept once the group is staged.  A
     * store without declarations has no owner's texts (std::invalid_argument).
     */
    void stagePendingStages(std::vector<FunctionalGroupRecord> records,
                            PendingStageEvidence evidence,
                            const systems::CollectiveCommunicator& comm);

    /// Discards the pending stage-only records and their evidence.
    void discardPendingStages() noexcept;

    /**
     * @brief Binds the pending stage blocks to the accepted endpoint
     *        (collective over @p comm), when a declaration has a boundary
     *        evaluated at a stage; otherwise does nothing.
     *
     * systems::requireEndpointUnchanged of the evidence's endpoint revision
     * and @p endpoint_state (the revision text of the level-set maintenance's
     * algebraic state revision, then the owner's
     * texts.pending_stages.endpoint_changed), then
     * systems::bindAcceptedStagesToEndpointRevision of every pending
     * record's blocks to @p endpoint_revision, each with the state of the
     * evaluation point whose sample index is the block's (the evidence's one
     * point when no block carries one), with texts.pending_stages.binding.  A
     * block without such a point is a defect (std::logic_error).
     */
    void bindPendingStagesToEndpoint(std::span<const Real> endpoint_state,
                                     std::uint64_t endpoint_revision,
                                     const systems::CollectiveCommunicator& comm);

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
// The stage blocks of an attempt
// ---------------------------------------------------------------------------

/**
 * @brief One stage-only record per declaration of @p declarations, in
 *        declaration order: each record holds only its stage blocks.
 *
 * @p stages holds one list of blocks per declaration, in declaration order
 * (evaluateAcceptedInterfaceStages): a declaration with a boundary evaluated
 * at a stage (hasStageBoundary) has at least one block, and every other
 * declaration none.  Each record takes its declaration's list.  Another shape
 * is a defect (std::invalid_argument).
 */
[[nodiscard]] std::vector<FunctionalGroupRecord> stageOnlyRecords(
    std::span<const FunctionalGroupDeclaration> declarations,
    std::vector<std::vector<AcceptedInterfaceStage>> stages);

/**
 * @brief The rank-local stage block of @p declaration on @p snapshot, sampled
 *        and finalised: the stage data's moments and census and the stage
 *        boundaries' point law sampled with @p field
 *        (interfaces::sampleSnapshot), one boundary row per stage boundary in
 *        declaration order, then finalizeInterfaceStage.
 *
 * First the law's group coefficients and then each stage boundary's
 * coefficients must be admissible under their effective specs
 * (systems::firstInadmissibleCoefficient); each refusal throws
 * std::invalid_argument with texts.group_coefficients or
 * texts.boundary_coefficients.  The sampler and the finalisation throw
 * theirs.  The block holds no provenance.  A declaration without stage data,
 * or whose stage boundaries do not share one point law, is a defect
 * (std::invalid_argument).
 */
[[nodiscard]] AcceptedInterfaceStage sampleInterfaceStage(const interfaces::LevelSetGeometrySnapshot& snapshot,
                                                          const FunctionalGroupDeclaration& declaration,
                                                          const interfaces::SnapshotVectorEvaluator& field);

/**
 * @brief Finalises @p stage, a stage block of @p declaration whose boundary
 *        rows hold their samples (counts, measures, sums and census counts),
 *        by its stage data (InterfaceStageData).
 *
 * The means and census of the rows' samples (interfaces::
 * finalizeSnapshotSamples) are entered after the checks: per boundary in row
 * order the boundary flags, then the boundary checks
 * (systems::firstChannelCheckFailure, texts.invalid_values for a failing flag
 * or a row without its own text), each failure thrown as
 * std::invalid_argument; then the boundary derives, the means and labels, the
 * totals, and the total flags (texts.nonfinite_totals).  The block's table row
 * and boundary rows are then the table's.
 */
void finalizeInterfaceStage(AcceptedInterfaceStage& stage, const FunctionalGroupDeclaration& declaration);

/**
 * @brief The stage blocks of the @p declarations with a boundary evaluated
 *        at a stage, at the evaluation points @p points of one attempt.
 *
 * For each point in order: when @p transaction is not null,
 * transaction->refresh(point.state) regenerates the cut context from the
 * point's state; then, at point.level and point.state, collective over the
 * system's communicator and with the texts and the identity factor of the
 * first group's stage data:
 * the groups' storage in an agreed phase and their count agreed; the
 * level's provenance (its time identities with the data's factor, the step
 * length and its parameters, nonzero state revisions), its state time and
 * @p step_length, the state size and the cut integration context agreed;
 * then per group, in declaration order: its words and each stage boundary's
 * agreed, the agreed snapshot of its interface (agreedInterfaceSnapshot),
 * its rank-local block (sampleInterfaceStage on the declared field slot's
 * values) agreed to exist on every rank, its boundary count agreed, its
 * samples reduced in order (interfaces::reduceSnapshotSamples), the reduced
 * block finalised with its provenance (systems::acceptedStageRevision of the
 * revisions, the snapshot, the level and the state) in an agreed phase, and
 * its declared per-boundary functionals evaluated at the level
 * (systems::evaluateFunctionalFormsAtLevel).  One list of blocks per
 * declaration, in declaration order, one block per point in point order
 * (empty for a declaration without a stage boundary); each block carries its
 * point's level and sample index.
 */
[[nodiscard]] std::vector<std::vector<AcceptedInterfaceStage>> evaluateAcceptedInterfaceStages(
    const systems::FESystem& system,
    std::span<const FunctionalGroupDeclaration> declarations,
    std::span<const timestepping::AttemptStageState> points,
    ConservativePhaseGeometryTransaction* transaction,
    Real step_length,
    std::uint64_t previous_state_revision,
    std::uint64_t endpoint_state_revision);

/**
 * @brief The fields whose operator-stage slices a capture keeps: per
 *        declaration with a boundary evaluated at a stage, in declaration
 *        order, its level-set field and the field of each slot its catalogue
 *        needs for one of those boundaries (FieldSlotNeed::boundary_tags, all
 *        carried by the boundary), in the catalogue's order.
 *
 * A declaration without such a slot is a defect (std::invalid_argument);
 * install refuses one.
 */
[[nodiscard]] std::vector<FieldId> interfaceStageCapturedFields(
    std::span<const FunctionalGroupDeclaration> declarations);

/// Rank-local incidence fingerprint of the boundaries evaluated at a stage of
/// @p declarations, in declaration order (systems::record_support::
/// boundaryFaceIncidenceFingerprint with data.boundary_fingerprint_tag and
/// data.boundary_fingerprint_texts).
[[nodiscard]] std::uint64_t interfaceStageBoundaryFingerprint(
    const assembly::IMeshAccess& mesh,
    std::span<const FunctionalGroupDeclaration> declarations,
    const InterfaceStageCaptureData& data);

/**
 * @brief The context of the attempt-stage participant that captures the
 *        operator stage of the groups with a boundary evaluated at a stage.
 *
 * The run's FE system @p system and active communicator @p comm, @p declared
 * (the run declares such a group on every rank), the capability row, record
 * name and integration source of the run's integrator (the step context's
 * transient_scheme), @p state_size, the captured fields
 * (interfaceStageCapturedFields), the boundary fingerprint
 * (interfaceStageBoundaryFingerprint over @p declarations, which must outlive
 * the context), and the factor and texts of the owner's capture data
 * (FunctionalGroupTexts::stage_capture of @p system's functional groups).  A
 * declared capture on a system whose functional groups hold no owner's data
 * is a defect (std::invalid_argument).
 */
[[nodiscard]] timestepping::AttemptStageContext stageCaptureContext(
    const systems::FESystem& system,
    const systems::CollectiveCommunicator& comm,
    bool declared,
    const systems::OperatorStageCapabilities& stage_capabilities,
    std::string_view stage_record_name,
    const timestepping::StepIntegrationSource& integration_source,
    std::span<const FunctionalGroupDeclaration> declarations,
    GlobalIndex state_size);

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
 * (absent without a stage), stage_fraction, stage_sample_weight (absent when
 * the block carries no sample index), stage_previous_state_revision,
 * stage_endpoint_state_revision, stage_state_revision,
 * stage_snapshot_revision, stage_source_value_revision and
 * stage_integrator_parameters, the table row of the stage catalogue (without
 * a stage, each of its channels absent when the declaration has a stage
 * catalogue, so a source catalogue reads them as absent), and its
 * boundary rows as child rows of the stage catalogue's instance_group with
 * the names above and the centroid secant of the row's marker
 * (secant.previous_accepted_step absent without one, then
 * secant.previous_accepted_time, secant.previous_stage_time,
 * secant.previous_stage_state_revision, secant.previous_snapshot_revision,
 * secant.stage_time_interval, secant.projected_centroid_speed,
 * secant.mean_field_speed, secant.field_minus_geometric_speed,
 * secant.previous_mean_position, secant.projection_direction).  Every other
 * stage block (an evaluation sample other than the own stage), in block
 * order, is one row of the child group stage_samples: sample_index and the
 * stage names above for that block, with its boundary rows as child rows of
 * the stage catalogue's instance_group (no centroid secant).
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

// ---------------------------------------------------------------------------
// The evaluation and recording of a group's records
// ---------------------------------------------------------------------------

/**
 * @brief The records of every declared group of @p system's current
 *        geometry, without values (collective over the system's active
 *        communicator).
 *
 * The declarations' count agreed, a cut integration context on every rank,
 * then per declaration in declaration order: its content key and its words
 * (functionalGroupDeclarationWords) agreed; the
 * agreed snapshot of its interface (agreedInterfaceSnapshot; every snapshot's
 * currency is this rank's own assertion); whether rules were pruned on any
 * rank; the boundaries of the record: its declared boundaries and every
 * boundary the snapshot's domains or its retained, rank-owned rules of the
 * active side touch (interfaces::activeSideBoundaryMarkers), with their count,
 * order, declared presence and declared coefficients (their words) agreed.
 * Each record holds a copy of its declaration, the snapshot's geometry
 * revision, +0.0 in every channel the catalogue declares Always and the
 * absent value in every other.  The texts are the owner's
 * (FunctionalGroupTexts::evaluation.texts); a rank without declarations has
 * no owner's data and refuses a count that differs with a text of its own.
 */
[[nodiscard]] std::vector<FunctionalGroupRecord> functionalGroupLayouts(const systems::FESystem& system);

/**
 * @brief The records of every declared group at @p state, evaluated without
 *        recording them (collective).
 *
 * The layouts; with a nonempty @p state each channel group attached; then the
 * declared quantities of each record evaluated at (@p time, @p dt) on the
 * record's snapshot (a form that reads a field only with a nonempty state),
 * their channels filled, and the derive rows run.  @p law is the energy law
 * of the attempt whose end state, or a maintenance edit of it, @p state is;
 * null for a state that no attempt produced.  When it has the
 * endpoint-difference form and its step is @p dt, each channel declared a
 * step mean holds its step mean under it.
 */
[[nodiscard]] std::vector<FunctionalGroupRecord> evaluateFunctionalGroups(
    const systems::FESystem& system,
    std::span<const Real> state,
    Real time,
    Real dt,
    const timestepping::DiscreteEnergyLaw* law = nullptr);

/**
 * @brief Evaluates every declared group on its interface's authoritative
 *        snapshot at the accepted endpoint and records the group
 *        (FunctionalGroupHistory::record); prints each record's absolute
 *        masses (collective).
 *
 * Coverage (requireFunctionalGroupCoverage with @p coverage_texts), the two
 * state revisions and the stage records' coverage and markers agreed, the
 * layouts, each channel group attached with @p endpoint_state, the
 * endpoint-difference group attached when @p previous_state is given and the
 * gate admits it: the endpoint carries a level and a law with
 * timestepping::energyLawSampledAtObservedEnd, or it carries no level (the
 * previous state alone decides).  The declared quantities, the step means
 * when the endpoint's law is evaluated there, the derive rows, the binding of
 * the endpoint-difference groups to the latest accepted group
 * (endpointWorkBindingFailure; *@p endpoint_work_bound, and the binding
 * record when some rank cannot bind), each record's cut-topology revision and
 * its stage blocks (the stage-only record of its interface, whose own block's
 * step means are formed when the record's law is evaluated and the block's
 * level observes its attempt's end), the latest group checked and the
 * centroid secants of a new step derived.
 *
 * @return the records, in declaration order
 */
std::vector<FunctionalGroupRecord> recordAcceptedFunctionalGroups(
    systems::FESystem& system,
    const FunctionalGroupEndpoint& endpoint,
    std::span<const FunctionalGroupRecord> stage_records,
    std::span<const Real> endpoint_state,
    std::span<const Real> previous_state,
    const systems::DeclarationCoverageTexts& coverage_texts,
    bool* endpoint_work_bound = nullptr);

/**
 * @brief Records the group of the initial state @p state (a step length of
 *        zero), with the stage blocks of that state at the level of a state
 *        that no attempt produced (timestepping::endpointTimeLevel(time)); the
 *        endpoint-difference group with @p state as its previous state when
 *        @p endpoint_work_baseline (collective).
 */
void recordInitialFunctionalGroups(systems::FESystem& system,
                                   std::uint64_t step,
                                   Real time,
                                   std::span<const Real> state,
                                   bool endpoint_work_baseline,
                                   std::optional<std::uint64_t> extension_map_revision,
                                   const systems::DeclarationCoverageTexts& coverage_texts);

/**
 * @brief The reason this rank cannot bind the endpoint-difference groups of
 *        @p accepted_records to the latest accepted group of @p history, or
 *        empty when it binds or no record carries the group (not collective).
 *
 * For each record with the group (a value of @p group.previous_revision): with
 * a zero step length its previous and endpoint revisions are equal.
 * Otherwise a step after the latest accepted one needs a history of at least
 * one record per declaration, whose last records share one step and time and
 * hold the declarations in order (content keys), and the record's row among
 * them carries the group with an endpoint revision equal to the record's
 * previous revision.  A step that is not after the latest accepted one has no
 * reason; when several records fail, the last one names it.  Requires
 * accepted_records.size() == declarations.size().
 */
[[nodiscard]] std::string endpointWorkBindingFailure(std::uint64_t accepted_step,
                                                     Real dt,
                                                     std::span<const FunctionalGroupRecord> accepted_records,
                                                     std::span<const FunctionalGroupRecord> history,
                                                     std::span<const FunctionalGroupDeclaration> declarations,
                                                     const EndpointDifferenceGroup& group,
                                                     const EndpointWorkBindingTexts& texts);

/// The named values of the binding record (FunctionalGroupEvaluation::binding_layout): accepted_step, and reason
/// (absent when @p failure is empty).
[[nodiscard]] RecordValues endpointWorkBindingValues(std::uint64_t accepted_step, const std::string& failure);

/**
 * @brief The values a maintenance ledger reads of @p records, one per
 *        record, sorted by interface marker (collective).
 *
 * Per record in order: its interface marker agreed, its snapshot found on
 * every rank, the snapshot's cut-topology revision
 * (snapshotOwnedRuleTopologyRevision), and its values: the record's named
 * values (functionalGroupRecordValues) with @p schema's record-source derive
 * rows, read into the interface channels (systems::readChannels).
 */
[[nodiscard]] std::vector<InterfaceChannelValues> interfaceChannelValuesOf(
    const systems::FESystem& system,
    std::span<const FunctionalGroupRecord> records,
    const MaintenanceLedgerSchema& schema);

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_ACCEPTEDINTERFACERECORDS_H
