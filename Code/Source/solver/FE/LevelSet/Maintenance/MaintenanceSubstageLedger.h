/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_LEVELSET_MAINTENANCE_MAINTENANCESUBSTAGELEDGER_H
#define SVMP_FE_LEVELSET_MAINTENANCE_MAINTENANCESUBSTAGELEDGER_H

/**
 * @file MaintenanceSubstageLedger.h
 * @brief The transactional ledger of the change each maintenance substage
 *        makes to declared interface channels: its rows and attempts, the
 *        accepted step's account, their records, their canonical words and
 *        the collective commit decision.
 *
 * The maintenance pipeline (LevelSetMaintenancePipeline.h) reports every
 * substage that changed the level set to its stage observer;
 * stageMaintenanceSubstageRow records it in the ledger.  The Transport
 * substage is kept apart from the numerical maintenance substages (limiting,
 * reinitialization, geometry reconciliation, global correction).
 *
 * The channels are declared data (MaintenanceLedgerSchema): the caller's
 * catalogue names each interface channel, its presence, flags, checks and
 * readouts, the potential channel whose change is a row's numerical work and
 * the account channel whose change the account telescopes.  The ledger names
 * no channel itself.
 */

#include "Core/LogRecord.h"
#include "Core/Types.h"
#include "Core/WordDigest.h"
#include "LevelSet/LevelSetMaintenanceSubstage.h"
#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "Systems/EnergyBalanceLedger.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {

namespace systems {
class CollectiveCommunicator;
} // namespace systems

namespace level_set {

/**
 * @brief The texts of a maintenance ledger that name the caller's channels
 *        (data, as LevelSetRecordLabels), each with its exception type.
 */
struct MaintenanceLedgerTexts {
    /// std::invalid_argument: a value list without unique ordered markers or
    /// complete snapshot and cut-topology revisions (also the failure of the
    /// schema's first check step).
    const char* values_invalid{""};
    /// std::invalid_argument: more than one value of a list holds the
    /// account channel.
    const char* several_account_owners{""};
    /// std::invalid_argument: a second account owner while the account total
    /// is summed.
    const char* account_owners_multiple{""};
    /// std::invalid_argument: the account total of a value list is not finite.
    const char* account_total_not_finite{""};
    /// std::invalid_argument: an Optional or SingleOwner channel changes its
    /// presence within a row.
    const char* row_ownership_changed{""};
    /// std::invalid_argument: the account changes its owner within a row.
    const char* row_account_owner_changed{""};
    /// std::invalid_argument: a row's account change is not finite.
    const char* row_account_change_not_finite{""};
    /// std::invalid_argument texts of the accepted step's account.
    const char* empty_substage_publishes_account{""};
    const char* substage_account_availability_differs{""};
    const char* substage_account_values_differ{""};
    const char* numerical_maintenance_total_differs{""};
    const char* aggregate_account_availability_differs{""};
    const char* aggregate_account_values_differ{""};
    const char* residual_without_endpoints{""};
    const char* transport_residual_too_large{""};
    const char* numerical_maintenance_residual_too_large{""};
    /// std::overflow_error: a substage's accepted account sum is not finite.
    const char* substage_account_sum_not_finite{""};
    /// std::invalid_argument: the inputs of the endpoint channels do not hold
    /// (maintenanceStepEndpointChannels).
    const char* endpoint_inputs_invalid{""};
    /// std::overflow_error: an endpoint channel does not hold its flags.
    const char* endpoint_channels_invalid{""};
};

/**
 * @brief The declared channels of one maintenance ledger, its texts and its
 *        record layouts.
 *
 * - @p interface_channels: the channels of one interface value, in the
 *   order of InterfaceChannelValues::values (the order of its canonical
 *   words; optional_words Fixed), with their flags, the checks of one value
 *   (check_steps, run by firstCatalogueCheckFailure) and, for the values'
 *   producer, a Single readout of each channel from @p record_source.
 * - @p record_source: the record channels the interface channels read, with
 *   the derive rows the producer evaluates before the read.
 * - @p endpoint: an account endpoint's channels, each with its readout from
 *   the interface channels over the values of one row side, but for
 *   @p account_channel, the account total (interfaceAccountTotal).
 * - @p potential_channel: the interface channel whose change, summed over the
 *   interfaces, is a row's numerical work.
 * - @p account_channel: the interface channel whose presence marks the
 *   account's owner, and whose identity row (the check row that observes it)
 *   names the account total's terms: its SingleOwner operands are the owner
 *   part, its Always operands the per-interface part.
 * - @p row_layout, @p attempt_layout, @p account_layout: the record layouts of
 *   a row, an attempt and an account.
 * - @p endpoint_inputs, @p endpoint_channels: the inputs an account's endpoint
 *   channels require and the channels derived, in derive order, from the
 *   account's values and the preceding accepted group's
 *   (maintenanceStepEndpointChannels).
 * - @p residual_work_record, @p residual_work_suffix, @p residual_work_list:
 *   the endpoint channels' values also name the work of each channel of the
 *   residual-work record, "<channel><suffix>" in the record's order, as the
 *   absent value for the caller to fill, and list those names under the name
 *   list @p residual_work_list.
 */
struct MaintenanceLedgerSchema {
    systems::RecordCatalogue interface_channels{};
    systems::RecordCatalogue record_source{};
    systems::RecordCatalogue endpoint{};
    std::string potential_channel{};
    std::string account_channel{};
    MaintenanceLedgerTexts texts{};
    RecordLayout row_layout{};
    RecordLayout attempt_layout{};
    RecordLayout account_layout{};
    std::vector<systems::ChannelDeclaration> endpoint_inputs{};
    std::vector<systems::ChannelDeclaration> endpoint_channels{};
    systems::RecordCatalogue residual_work_record{};
    std::string residual_work_suffix{};
    std::string residual_work_list{};
};

/// The declared channel values of one interface on its authoritative
/// snapshot, with the snapshot's provenance.
struct InterfaceChannelValues {
    int interface_marker{-1};
    std::uint64_t snapshot_revision{0};
    // Mesh topology epochs may legitimately start at zero. The cut-topology
    // fingerprint is separately required and is never zero, so an omitted
    // interface-topology provenance value cannot masquerade as an initial mesh.
    std::uint64_t mesh_topology_revision{0};
    std::uint64_t cut_topology_revision{0};
    /// One entry per channel of MaintenanceLedgerSchema::interface_channels.
    std::vector<std::optional<Real>> values{};

    bool operator==(const InterfaceChannelValues&) const = default;
};

/// One transaction of the ledger: one maintenance attempt of an endpoint.
struct MaintenanceLedgerTransaction {
    std::uint64_t transaction_id{0};
    std::uint64_t step{0};
    std::uint64_t attempt{0};
    Real time{0.0};
    Real dt{0.0};
    LevelSetMaintenanceScheduleStage declared_stage{LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep};
    std::optional<std::uint64_t> extension_map_revision{};
};

/// The change one substage makes: the revisions and interface values before
/// and after it, the change of the potential (numerical work) and of the
/// account.
struct MaintenanceSubstageRow {
    std::uint64_t transaction_id{0};
    systems::EnergyBalanceAttemptStatus status{systems::EnergyBalanceAttemptStatus::Trial};
    MaintenanceSubstage substage{MaintenanceSubstage::Reinitialization};
    std::uint64_t step{0};
    std::uint64_t attempt{0};
    Real time{0.0};
    Real dt{0.0};
    // Staged vectors have no published backend revision. These two values are
    // deterministic fingerprints of their complete FE-ordered coefficients.
    std::uint64_t algebraic_state_revision_before{0};
    std::uint64_t algebraic_state_revision_after{0};
    std::uint64_t snapshot_set_revision_before{0};
    std::uint64_t snapshot_set_revision_after{0};
    std::uint64_t mesh_topology_set_revision_before{0};
    std::uint64_t mesh_topology_set_revision_after{0};
    std::uint64_t cut_topology_set_revision_before{0};
    std::uint64_t cut_topology_set_revision_after{0};
    std::optional<std::uint64_t> extension_map_revision_before{};
    std::optional<std::uint64_t> extension_map_revision_after{};
    LevelSetMaintenanceScheduleStage declared_stage{LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep};
    std::vector<InterfaceChannelValues> before{};
    std::vector<InterfaceChannelValues> after{};
    Real numerical_work{0.0};
    Real accepted_numerical_work{0.0};
    std::optional<Real> modeled_energy_numerical_work{};
    std::optional<Real> accepted_modeled_energy_numerical_work{};
};

/// The account change of the rows of one substage group.
struct SubstageAccountChange {
    std::size_t row_count{0};
    /// The sum of the rows' account changes; absent when the group has no
    /// rows or a row has no account change.
    std::optional<Real> modeled_energy_change{};
    /// The accepted contribution: a rejected attempt publishes exact zero when
    /// the sum is available.
    std::optional<Real> accepted_modeled_energy_change{};

    bool operator==(const SubstageAccountChange&) const = default;
};

/// The account change per substage, and over the non-Transport substages.
struct SubstageAccountBreakdown {
    /// The Transport substage: not numerical maintenance.
    SubstageAccountChange transport{};
    SubstageAccountChange limiting{};
    SubstageAccountChange reinitialization{};
    SubstageAccountChange geometry_reconciliation{};
    SubstageAccountChange global_correction{};
    /// Every substage above but Transport, so that a Transport change is never
    /// counted as numerical maintenance.
    SubstageAccountChange numerical_maintenance_total{};

    bool operator==(const SubstageAccountBreakdown&) const = default;
};

/// One published attempt: its transaction, status and totals.
struct MaintenanceLedgerAttempt {
    std::uint64_t transaction_id{0};
    systems::EnergyBalanceAttemptStatus status{systems::EnergyBalanceAttemptStatus::Trial};
    std::uint64_t step{0};
    std::uint64_t attempt{0};
    Real time{0.0};
    Real dt{0.0};
    LevelSetMaintenanceScheduleStage declared_stage{LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep};
    std::optional<std::uint64_t> extension_map_revision{};
    std::size_t row_count{0};
    Real numerical_work{0.0};
    Real accepted_numerical_work{0.0};
    /// The account change over every row, a Transport row included; the
    /// breakdown's numerical_maintenance_total excludes Transport.
    std::optional<Real> modeled_energy_numerical_work{};
    std::optional<Real> accepted_modeled_energy_numerical_work{};
    SubstageAccountBreakdown modeled_energy_breakdown{};
};

/// The account of the accepted attempts of one step.
struct MaintenanceStepAccount {
    /// The revisions of one row side and its endpoint channels (one entry per
    /// channel of MaintenanceLedgerSchema::endpoint).
    struct Endpoint {
        std::uint64_t algebraic_state_revision{0};
        std::uint64_t snapshot_set_revision{0};
        std::uint64_t mesh_topology_set_revision{0};
        std::uint64_t cut_topology_set_revision{0};
        std::optional<std::uint64_t> extension_map_revision{};
        std::vector<std::optional<Real>> values{};
    };

    std::uint64_t step{0};
    std::uint64_t attempt{0};
    Real time{0.0};
    Real dt{0.0};
    std::size_t transaction_count{0};
    std::size_t row_count{0};
    SubstageAccountBreakdown modeled_energy_breakdown{};
    /// Absent only when every accepted transaction has zero rows.
    std::optional<Endpoint> maintenance_start{};
    /// Equals maintenance_start when no Transport row is present.
    std::optional<Endpoint> post_transport{};
    /// Absent only when every accepted transaction has zero rows.
    std::optional<Endpoint> maintenance_end{};
    /// The endpoints' account change minus the accepted row sum; absent when
    /// the row group has no account change.
    std::optional<Real> physical_transport_endpoint_residual{};
    std::optional<Real> numerical_maintenance_endpoint_residual{};
};

/**
 * @brief The account total of a value list: the owner part of the account
 *        identity's terms read from the one value that holds the account
 *        channel, plus the per-interface part summed over the values from
 *        +0.0; absent without an owner.
 */
[[nodiscard]] std::optional<Real> interfaceAccountTotal(const MaintenanceLedgerSchema& schema,
                                                        std::span<const InterfaceChannelValues> values);

/**
 * @brief Combines every accepted transaction of one accepted-step attempt.
 *
 * The result keeps the Transport substage apart from numerical maintenance
 * and keeps unavailable account changes absent.  An empty input means that
 * no transaction was published and returns no account.  Mixed step
 * metadata, rejected attempts, malformed substage coverage, inconsistent
 * attempt totals, incomplete row coverage or a discontinuous row chain throw.
 */
[[nodiscard]] std::optional<MaintenanceStepAccount> accumulateMaintenanceStepAccount(
    const MaintenanceLedgerSchema& schema,
    std::span<const MaintenanceLedgerAttempt> attempts,
    std::span<const MaintenanceSubstageRow> rows);

/// The sizes of a ledger's published histories, taken before a transaction
/// so that its outcome can be logged.
struct MaintenanceLedgerMark {
    std::size_t accepted_rows{0};
    std::size_t rejected_rows{0};
    std::size_t accepted_attempts{0};
    std::size_t rejected_attempts{0};
};

/**
 * @brief The change of declared interface channels made by each maintenance
 *        substage, by transaction.
 *
 * A transaction is one maintenance attempt (the prospective endpoint of a
 * step candidate or the post-step maintenance of an accepted step).  Each
 * staged row records one substage: the algebraic, snapshot, topology and
 * extension-map revisions before and after it, the interface values before
 * and after it, the numerical work (the change of the potential channel) and
 * the change of the account.  Rows must chain exactly.  Commit publishes the
 * rows and the attempt as accepted, rejection as rejected with zero accepted
 * work; both are allocation-free once staged.
 */
class MaintenanceSubstageLedger {
public:
    /// Throws std::invalid_argument for a schema whose check steps are not
    /// well formed (systems::gatherCheckStepFlags).
    explicit MaintenanceSubstageLedger(std::shared_ptr<const MaintenanceLedgerSchema> schema);

    void beginTransaction(MaintenanceLedgerTransaction transaction);

    void stageRow(MaintenanceSubstage substage,
                  std::uint64_t algebraic_state_revision_before,
                  std::uint64_t algebraic_state_revision_after,
                  std::vector<InterfaceChannelValues> before,
                  std::vector<InterfaceChannelValues> after,
                  std::optional<std::uint64_t> extension_map_revision_after = std::nullopt);

    void commitTransaction();
    void rejectTransaction();

    [[nodiscard]] const MaintenanceLedgerSchema& schema() const noexcept { return *schema_; }
    [[nodiscard]] bool transactionActive() const noexcept;
    [[nodiscard]] const MaintenanceLedgerTransaction* activeTransaction() const noexcept;
    [[nodiscard]] const std::vector<MaintenanceSubstageRow>& trialRows() const noexcept;
    [[nodiscard]] const std::vector<MaintenanceSubstageRow>& acceptedRows() const noexcept;
    [[nodiscard]] const std::vector<MaintenanceSubstageRow>& rejectedRows() const noexcept;
    [[nodiscard]] const std::vector<MaintenanceLedgerAttempt>& acceptedAttempts() const noexcept;
    [[nodiscard]] const std::vector<MaintenanceLedgerAttempt>& rejectedAttempts() const noexcept;
    /// The current sizes of the published histories.
    [[nodiscard]] MaintenanceLedgerMark mark() const noexcept;

private:
    std::shared_ptr<const MaintenanceLedgerSchema> schema_{};
    std::vector<std::vector<systems::ChannelDeclaration>> interface_step_flags{};
    std::optional<MaintenanceLedgerTransaction> active_transaction_{};
    std::uint64_t last_transaction_id_{0};
    std::vector<MaintenanceSubstageRow> trial_rows_{};
    std::vector<MaintenanceSubstageRow> accepted_rows_{};
    std::vector<MaintenanceSubstageRow> rejected_rows_{};
    std::vector<MaintenanceLedgerAttempt> accepted_attempts_{};
    std::vector<MaintenanceLedgerAttempt> rejected_attempts_{};
};

/**
 * @brief The record of one row (schema.row_layout), with one child line per
 *        interface: the row's transaction, substage, step and attempt, then
 *        the interface's values before and after.
 */
[[nodiscard]] LogRecord maintenanceSubstageRowRecord(const MaintenanceLedgerSchema& schema,
                                                     const MaintenanceSubstageRow& row);

/// Logs one record per row (maintenanceSubstageRowRecord; rank 0 prints it).
void logMaintenanceSubstageRows(const MaintenanceLedgerSchema& schema, std::span<const MaintenanceSubstageRow> rows);

/// Logs one record per attempt (schema.attempt_layout; rank 0 prints it).
void logMaintenanceLedgerAttempts(const MaintenanceLedgerSchema& schema,
                                  std::span<const MaintenanceLedgerAttempt> attempts);

/**
 * @brief The values of an account by member name, for a record layout: step,
 *        attempt, time, dt, transaction_count, row_count and the two endpoint
 *        residuals; "<substage>.<member>" for each substage of the breakdown;
 *        and "<endpoint>.<member>" for each endpoint (maintenance_start,
 *        post_transport, maintenance_end), its channels by the endpoint
 *        catalogue's names, an absent endpoint entering only
 *        "<endpoint>.algebraic_state_revision", as the absent value.
 */
[[nodiscard]] RecordValues maintenanceStepAccountValues(const MaintenanceLedgerSchema& schema,
                                                        const MaintenanceStepAccount& account);

/// Logs an account (schema.account_layout; rank 0 prints it).
void logMaintenanceStepAccount(const MaintenanceLedgerSchema& schema, const MaintenanceStepAccount& account);

/// The names of the residual works of the schema's records: "<channel><suffix>" for each channel of
/// schema.residual_work_record, in the record's order (suffix schema.residual_work_suffix).
[[nodiscard]] std::vector<std::string> residualWorkValueNames(const MaintenanceLedgerSchema& schema);

/**
 * @brief The channels an account's endpoint gives against the preceding
 *        accepted group: the account's values (maintenanceStepAccountValues),
 *        @p preceding by name, each name of residualWorkValueNames as the
 *        absent value, those names in the record's order listed under
 *        schema.residual_work_list, and the channels
 *        schema.endpoint_channels derives from them, in order.
 *
 * The flags of schema.endpoint_inputs are checked first (std::invalid_argument
 * with texts.endpoint_inputs_invalid), those of the derived channels after
 * (std::overflow_error with texts.endpoint_channels_invalid).
 */
[[nodiscard]] RecordValues maintenanceStepEndpointChannels(
    const MaintenanceLedgerSchema& schema,
    const MaintenanceStepAccount& account,
    std::span<const std::pair<std::string, std::optional<Real>>> preceding);

/// Logs the attempts, then the rows, that @p ledger published with @p status
/// (Accepted or Rejected) since @p mark.
void logMaintenancePublishedSince(const MaintenanceSubstageLedger& ledger,
                                  const MaintenanceLedgerMark& mark,
                                  systems::EnergyBalanceAttemptStatus status);

/// What a ledger row records of a candidate state; supplied by the caller.
struct MaintenanceRowSource {
    /// The interface values of a candidate state (collective).
    std::function<std::vector<InterfaceChannelValues>(std::span<const Real>)> functional_values{};
    /// The algebraic state revision of a candidate state (collective).
    std::function<std::uint64_t(std::span<const Real>)> algebraic_state_revision{};
    /// The extension-map revision after the substage (collective).
    std::function<std::optional<std::uint64_t>()> extension_map_revision{};
};

/**
 * @brief Stages the row of one maintenance substage, as reported to the
 *        pipeline's stage observer.
 *
 * Evaluates the interface values of @p after_candidate, then the algebraic
 * revisions of @p before_candidate and @p after_candidate and the
 * extension-map revision, and stages the row from @p current (the values of
 * the state before the substage) to the new values.  @p current is then
 * advanced to the new values.  Collective in the order above.
 */
void stageMaintenanceSubstageRow(MaintenanceSubstageLedger& ledger,
                                 const MaintenanceRowSource& source,
                                 std::vector<InterfaceChannelValues>& current,
                                 MaintenanceSubstage substage,
                                 std::span<const Real> before_candidate,
                                 std::span<const Real> after_candidate);

// ---- Canonical words and the collective commit decision ----

/// The marker (sign-extended), the three revisions, then the channel values
/// (systems::appendCatalogueRowWords over schema.interface_channels).
void appendInterfaceChannelWords(CanonicalWords& words,
                                 const MaintenanceLedgerSchema& schema,
                                 const InterfaceChannelValues& value);

/// The transaction's words, in member order.
void appendMaintenanceTransactionWords(CanonicalWords& words, const MaintenanceLedgerTransaction& transaction);

/// The row's words, in member order, each side's values as a sequence of
/// appendInterfaceChannelWords.
void appendMaintenanceSubstageRowWords(CanonicalWords& words,
                                       const MaintenanceLedgerSchema& schema,
                                       const MaintenanceSubstageRow& row);

/// The words of the ledger's active transaction: the word 1, the transaction
/// (variable width), its trial rows and @p commit_state_words, each a sequence.
[[nodiscard]] CanonicalWords activeMaintenanceTransactionWords(const MaintenanceSubstageLedger& ledger,
                                                               std::span<const std::uint64_t> commit_state_words);

enum class LevelSetMaintenanceTransactionDecision : std::uint8_t { Commit, Reject };

/**
 * @brief Whether every rank commits the ledger's active transaction.
 *
 * On one rank: commit when a transaction is active and the local invariants
 * hold.  Across ranks: every rank prepares the canonical words of its active
 * transaction and @p local_commit_state_words before the first collective;
 * the transaction is rejected when any rank has no active transaction,
 * unsatisfied invariants or no prepared words (each such rank logs why), and
 * committed when the ranks' words agree exactly
 * (collectiveLevelSetMaintenanceCanonicalWordsAgree).
 */
[[nodiscard]] LevelSetMaintenanceTransactionDecision collectiveLevelSetMaintenanceTransactionDecision(
    const MaintenanceSubstageLedger& ledger,
    bool local_invariants_satisfied,
    const systems::CollectiveCommunicator& comm,
    std::span<const std::uint64_t> local_commit_state_words = {});

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_MAINTENANCE_MAINTENANCESUBSTAGELEDGER_H
