/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_LEVELSET_ENERGYBALANCESTEPPARTICIPANT_H
#define SVMP_FE_LEVELSET_ENERGYBALANCESTEPPARTICIPANT_H

/**
 * @file EnergyBalanceStepParticipant.h
 * @brief The step participant of the energy-balance ledger of a level-set
 *        run, and the endpoint of a balance at an accepted group of declared
 *        interface records.
 *
 * An accepted group (one FunctionalGroupRecord per declaration, appended
 * together) is one endpoint of a balance of the energy-balance ledger
 * (systems::EnergyBalanceLedger).  acceptedGroupBalanceEndpoint reads it:
 * the endpoint's step, time and revisions from the records' provenance, and
 * the rows of the formulation's endpoint records from the records' named
 * values by readouts (systems::readChannels) over one source catalogue.  The
 * catalogues, layouts and texts are the formulation's data
 * (EnergyBalanceStepSources).  The names of the run facts a balance's
 * declared sources key on are declared here, for the data that names them.
 *
 * EnergyBalanceStepParticipant takes part in each step of a run whose
 * declarations (functional groups, residual-work channels, an external-work
 * coverage) the FE system holds: it assembles each declared operator's
 * residual at the converged stage where the attempt's energy law is sampled,
 * stages its pairing with the state, binds the accepted endpoint, aggregates
 * the step's maintenance account, records the accepted group, compares it
 * with the maintenance end, and builds and commits or reports the balance.
 */

#include "Core/LogRecord.h"
#include "Core/Types.h"
#include "LevelSet/AcceptedInterfaceRecords.h"
#include "LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "Systems/EnergyBalanceLedger.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Backends/Interfaces/GenericVector.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/StepContext.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/StepParticipants.h"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {

namespace constraints {
struct AcceptedAggregationProjectionTexts;
} // namespace constraints

namespace level_set {

/// The run fact "the run declares a group evaluated at a stage"
/// (systems::DeclaredChannelSource::fact).
inline constexpr std::string_view kStageEvaluatedGroupFact = "stage_evaluated_group";
/// The run fact "the accepted state carries an aggregation projection".
inline constexpr std::string_view kAggregationPresentFact = "aggregation_present";

/**
 * @brief The texts of an accepted group's balance endpoint and of the step
 *        participant (data).  Each member's comment names the exception type
 *        it is thrown with; a phase word names a phase agreement
 *        (systems::requireCollectivePhasePreparation).
 */
struct EnergyBalanceStepTexts {
    /// std::invalid_argument: the group has no record.
    std::string empty_group{};
    /// std::invalid_argument: a record is not at the first record's endpoint,
    /// lacks a snapshot or cut-topology revision, or lacks a finite value the
    /// endpoint sums over every record.
    std::string inconsistent_record{};
    /// std::invalid_argument: a sum is not finite or a channel of the endpoint
    /// record does not hold its flags.
    std::string inadmissible_value{};

    // The participant's construction (std::runtime_error).
    /// The declared residual-work channel count differs across the ranks.
    std::string residual_count_differs{};
    /// Residual-work channels are declared, but not one per channel of the
    /// residual-work record.
    std::string residual_count_invalid{};
    /// The residual-work declarations differ across the ranks.
    std::string residual_declarations_differ{};
    /// The presence of the external-work coverage differs across the ranks.
    std::string coverage_presence_differs{};
    /// The external-work coverage differs across the ranks.
    std::string coverage_differs{};
    /// The residual scratch vector could not be created.
    std::string scratch_allocation{};

    // A candidate stage.
    /// Phase word: the re-creation of the residual scratch after a support
    /// installation.
    std::string stage_scratch_phase{};
    /// std::runtime_error: the stage is not ready on this rank.
    std::string stage_not_ready{};
    /// std::runtime_error: another rank refused the stage.
    std::string stage_not_ready_elsewhere{};
    /// std::runtime_error: the residual's assembly view is null.
    std::string assembly_view{};
    /// std::runtime_error: an operator's assembly failed, as
    /// "<text> '<operator>' failed assembly: <reason>".
    std::string operator_assembly{};
    /// Phase word: the residual assemblies.
    std::string assembly_phase{};
    /// std::overflow_error: a residual/state pairing is not finite.
    std::string pairing_not_finite{};
    /// Phase word: the pairings.
    std::string pairing_phase{};
    /// std::runtime_error: a pairing differs across the ranks.
    std::string pairing_differs{};
    /// std::runtime_error: the residuals were not evaluated on the live
    /// converged state (systems::requireEndpointUnchanged).
    std::string stage_not_live{};

    // The attempt.
    /// std::logic_error: a staged residual work survived into a new attempt.
    std::string stage_survived_attempt{};
    /// std::overflow_error: the attempt counter overflowed.
    std::string attempt_overflow{};
    /// std::runtime_error: the initial baseline has a negative step index.
    std::string baseline_step_negative{};
    /// std::runtime_error: the acceptance finds no staged residual work on
    /// some rank.
    std::string acceptance_stage_missing{};
    /// std::logic_error: the staged residual work is not the prospective
    /// accepted step's.
    std::string acceptance_stage_mismatch{};
    /// std::logic_error: commit-ready without one matching staged residual work
    /// on every rank.
    std::string commit_ready_stage_mismatch{};
    /// std::logic_error: the accepted step is not the staged residual work's.
    std::string accepted_stage_mismatch{};

    // The step's maintenance account (std::logic_error unless named).
    /// The account's first attempt is outside the accepted attempts.
    std::string account_attempts_outside{};
    /// The account's first row is outside the accepted rows.
    std::string account_rows_outside{};
    /// The account is not the accepted step's.
    std::string account_mismatch{};
    /// No complete preceding accepted group.
    std::string preceding_group_incomplete{};
    /// The preceding group is not at the start of the account's interval.
    std::string preceding_interval_mismatch{};
    /// A record of the preceding group fails its provenance or declaration.
    std::string preceding_record_inconsistent{};
    /// The preceding group has more than one owner of its owner channels, or
    /// an owner value that is not finite (the preceding group reader's
    /// OwnerValue failure).
    std::string preceding_owner{};
    /// The accepted residual work lacks its staged work or the maintenance
    /// chain's start.
    std::string residual_chain_missing{};
    /// The staged residual work is not at the maintenance chain's start.
    std::string residual_chain_mismatch{};
    /// The endpoint channels of an account without a post-transport endpoint
    /// are logged.
    std::string endpoint_channels_unavailable{};

    // The publication (std::logic_error unless named).
    /// std::runtime_error: the history holds no state at the law's lag.
    std::string previous_state_missing{};
    /// The accepted group is not one record per declaration.
    std::string current_group_incomplete{};
    /// A record of the accepted group cannot be paired with the maintenance
    /// end.
    std::string current_record_unpaired{};
    /// The accepted group has more than one owner of its owner channels, or
    /// an owner value that is not finite.
    std::string current_owner{};
    /// A channel of the accepted group is present where the maintenance end's
    /// is not, or the other way, or a sum is not finite.
    std::string current_coverage_inconsistent{};
    /// std::overflow_error: a change from the maintenance end is not finite.
    std::string current_change_not_finite{};
    /// std::runtime_error: the aggregation classification differs across the
    /// ranks.
    std::string aggregation_differs{};

    // A rejected attempt.
    /// std::logic_error: no complete accepted group precedes the attempt.
    std::string rejected_endpoint_missing{};
    /// std::logic_error: the accepted group or the attempt counter is not the
    /// attempt's.
    std::string rejected_provenance{};
    /// std::overflow_error: the ledger's transaction identifier overflowed.
    std::string transaction_overflow{};
    /// std::invalid_argument: the time loop's reason has no ledger reason.
    std::string rejection_reason_unknown{};
};

/// The record layouts of the step participant (data).
struct EnergyBalanceStepLayouts {
    /// The residual work of a run that evaluates none ("unevaluated_run": why), and of an attempt for
    /// which the run's integrator issues no energy law ("energy_law_absence":
    /// timestepping::energyLawAbsenceName of why).
    const RecordLayout* residual_work_not_evaluated{nullptr};
    const RecordLayout* residual_work_not_evaluated_attempt{nullptr};
    /// A staged, a discarded and an accepted residual work.
    const RecordLayout* residual_work_staged{nullptr};
    const RecordLayout* residual_work_discarded{nullptr};
    const RecordLayout* residual_work_accepted{nullptr};
    /// The endpoint channels of the step's maintenance account against the
    /// preceding accepted group.
    const RecordLayout* account_endpoint_channels{nullptr};
    /// The maintenance end against the accepted endpoint's state revision.
    const RecordLayout* endpoint_connection{nullptr};
    /// The maintenance end against the accepted group.
    const RecordLayout* current_endpoint{nullptr};
    /// An accepted balance, its channel sources, a rejected attempt, a step
    /// whose balance is not published and a rejection without a complete
    /// history.
    const RecordLayout* balance_accepted{nullptr};
    const RecordLayout* balance_sources{nullptr};
    const RecordLayout* balance_rejected{nullptr};
    const RecordLayout* balance_unpublished{nullptr};
    const RecordLayout* rejection_unpublished{nullptr};
};

/**
 * @brief The catalogues, layouts and texts of an energy balance step (data).
 *
 * - @p group_source: the channels read from one record of a group (one row
 *   per record), by name from its named values (functionalGroupRecordValues)
 *   after its derive rows;
 * - @p endpoint_record, @p endpoint_work_record: one row each per group,
 *   every channel read from @p group_source by its readout;
 * - @p catalogue: the balance's channels (the ledger's catalogue);
 * - @p residual_work_record: the residual-work channels, in the order of a
 *   staged row;
 * - @p preceding_group: the values the step's account reads from the
 *   preceding accepted group, each by its readout of @p group_source; an
 *   OwnerValue readout without a row filter names an owner channel;
 * - @p current_group: the values of the accepted group compared with the
 *   maintenance end, by readout or by a derive row over them, each named as
 *   the maintenance schema's endpoint channel it is compared with; an
 *   OwnerValue readout without a row filter names an owner channel;
 * - @p group_record_channels: the channels of @p group_source every record of
 *   a compared group holds, finite;
 * - @p owner_switch: the switch of a declaration whose records hold the owner
 *   channels;
 * - @p maintenance: the maintenance ledger's schema (its endpoint channels,
 *   residual-work names and texts);
 * - @p requirements, @p aggregation_texts, @p coverage_texts: the balance's
 *   requirements, the aggregation classification's texts and the declared
 *   groups' coverage texts.
 */
struct EnergyBalanceStepSources {
    const systems::RecordCatalogue* group_source{nullptr};
    const systems::RecordCatalogue* endpoint_record{nullptr};
    const systems::RecordCatalogue* endpoint_work_record{nullptr};
    EnergyBalanceStepTexts texts{};
    const systems::EnergyBalanceCatalogue* catalogue{nullptr};
    const systems::RecordCatalogue* residual_work_record{nullptr};
    const systems::RecordCatalogue* preceding_group{nullptr};
    const systems::RecordCatalogue* current_group{nullptr};
    std::vector<std::string> group_record_channels{};
    std::uint32_t owner_switch{0};
    std::shared_ptr<const MaintenanceLedgerSchema> maintenance{};
    const systems::EndpointBalanceRequirements* requirements{nullptr};
    const constraints::AcceptedAggregationProjectionTexts* aggregation_texts{nullptr};
    const systems::DeclarationCoverageTexts* coverage_texts{nullptr};
    EnergyBalanceStepLayouts layouts{};
};

/**
 * @brief The balance endpoint of the accepted group @p records, with the rows
 *        of the endpoint record (@p endpoint_row) and the endpoint-work record
 *        (@p endpoint_work_row).
 *
 * Precondition: a record holds the value of an owner channel (a channel an
 * OwnerValue readout of the endpoint record reads without a row filter)
 * exactly when its declaration declares it, as the record family requires
 * when a record is staged.
 *
 * In order: an empty group throws texts.empty_group.  Each record's source row
 * is its named values (functionalGroupRecordValues with its declaration),
 * with group_source's derive rows entered, read by group_source's names.  Then
 * every record must have the first record's step, time, step length, state
 * revisions and extension revision, nonzero snapshot and cut-topology
 * revisions, and a finite value of each channel a SumOverRows readout of the
 * endpoint record reads; otherwise texts.inconsistent_record.  Then the two
 * rows are read (systems::readChannels; a second owner row throws the
 * readout's failure, and a sum that is not finite throws the readout's
 * non-finite text, as std::invalid_argument).  Then each owner value
 * read without a row filter must be present (otherwise its readout's
 * failure), and the endpoint row must hold the flags of the endpoint record's
 * channels (texts.inadmissible_value).  The endpoint takes the first record's
 * provenance, the revision-set digests (revisionSetDigest) of each record's
 * (interface marker, snapshot / mesh-topology / cut-topology revision) in
 * record order, and whether any record was pruned.
 */
[[nodiscard]] systems::EnergyBalanceEndpoint acceptedGroupBalanceEndpoint(
    std::span<const FunctionalGroupRecord> records,
    const EnergyBalanceStepSources& sources,
    std::vector<std::optional<Real>>& endpoint_row,
    std::vector<std::optional<Real>>& endpoint_work_row);

/**
 * @brief Logs the endpoint channels of the step's maintenance account against
 *        the preceding accepted group (layouts.account_endpoint_channels; rank
 *        0 prints it).
 *
 * @p channels are maintenanceStepEndpointChannels' values for @p account,
 * with the preceding group's reader values (sources.preceding_group) under
 * their names, the residual works and owner_interface_marker (the owner
 * record's interface marker, absent without an owner).  The preceding group
 * enters as @p preceding (its step, time, state and extension revisions and
 * revision-set digests) and its record count.  Throws std::logic_error with
 * texts.endpoint_channels_unavailable when the account has no post-transport
 * endpoint.
 */
void logAccountEndpointChannels(const EnergyBalanceStepSources& sources,
                                const MaintenanceStepAccount& account,
                                RecordValues channels,
                                const systems::EnergyBalanceEndpoint& preceding,
                                std::size_t preceding_record_count);

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH

/**
 * @brief The step participant of the energy-balance ledger of a level-set run.
 *
 * Built from the run's step context (held by copy) and the formulation's
 * sources, it reads the system's declared functional groups, residual-work
 * channels and external-work coverage and agrees them across the active
 * communicator (collective).  It evaluates the energy laws the run's
 * integrator issues (energy_law_evaluated), and residual work when
 * residual-work channels are declared, unless the integrator issues none for
 * the run: it hands no converged attempt to the candidate-stage hook, or the
 * history it holds at construction has no law and no step change states why
 * (timestepping::EnergyLawAbsence), or the run's declarations evaluate a law
 * sample off an attempt's end state that its geometry cannot be installed at
 * (StepContext::cut_context_staged_externally).  Each attempt holds its own
 * law; an attempt without one is recorded as not evaluated and stages
 * nothing.  It takes the candidate stage and the support installations
 * (StepHook::CandidateStage | StepHook::SupportInstalled) when it evaluates
 * residual work, and the candidate stage alone when it evaluates the laws of a
 * run whose levels are not the attempts' end states (the observed level is the
 * attempt's); a host calls the other members at its points of the step.  A
 * participant serves one run.
 */
class EnergyBalanceStepParticipant final : public timestepping::IStepParticipant {
public:
    /// The staged residual work of one candidate: its attempt and interval
    /// (time is the attempt's end), the revision of the state the residuals
    /// were evaluated at and of the attempt's end state it is bound to (the
    /// same when the observed level's state is the attempt's end state,
    /// timestepping::timeLevelStateIsAttemptEnd; otherwise zero until
    /// bindAcceptedEndpoint), the pairings and the residual-work record's row
    /// (each channel's step work), and the observed stage's time level.
    struct StagedResidualWork {
        std::uint64_t step{0u};
        int attempt_index{-1};
        double time{0.0};
        double dt{0.0};
        std::uint64_t algebraic_state_revision{0u};
        std::uint64_t endpoint_state_revision{0u};
        std::vector<systems::ResidualWorkPairing> pairings{};
        std::vector<std::optional<Real>> channels{};
        systems::OperatorStageMeasurementMetadata time_level{};
    };

    EnergyBalanceStepParticipant(const timestepping::StepContext& context, const EnergyBalanceStepSources& sources);

    /// CandidateStage and SupportInstalled when residual work is evaluated;
    /// CandidateStage when the run's laws are evaluated and its integrator
    /// certifies no endpoint stage (the observed level is the attempt's); None
    /// otherwise.
    [[nodiscard]] timestepping::StepHook hooks() const noexcept override;

    /// A support installed for the attempt replaces the layout the residual
    /// scratch is sized to: the scratch is re-created at the next candidate
    /// stage, inside one phase agreement.
    void onSupportInstalled(const timestepping::SupportInstallation& installation) override;

    /// Takes the observed level as the attempt's where the integrator
    /// certifies no endpoint stage, then assembles, with the attempt's
    /// integrator, and stages the residual work of a converged operator stage
    /// at which the attempt's energy law is sampled (collective).  A level that
    /// lists evaluation samples is assembled at each sample with the sample's
    /// integrator (StepIntegration::sample_integrators) at its state
    /// (timestepping::CandidateStageStateView's sample view; a sample other
    /// than the own stage rebuilt from the attempt's start and the observed end
    /// state, so the own stage must be the attempt's end state), and its step
    /// mean is the sum of the samples' pairings.  An attempt without a law
    /// stages nothing.
    void onCandidateStage(const timestepping::CandidateStageObservation& observation) override;

    /// Requires that no staged residual work survived into a new attempt.
    void requireNoResidualWorkStageAtStepStart() const;

    /// The current attempt's energy law and its recorded levels at the attempt's candidate, before acceptance
    /// (collective): states lag L = TimeHistory::uPrevK(L) (lag 0 the state), and, when the law reads rates, lag 0
    /// the rate (uDot) and lag 1 the start rate the observed stage read (held from the candidate stage), FE-ordered;
    /// an empty law when the attempt holds none.  For the law's terms on the declared quadratic quantity in the
    /// law-sample block at the level's own stage (InterfaceStageLawLevels).
    [[nodiscard]] InterfaceStageLawLevels candidateLawLevels(const timestepping::TimeHistory& h) const;

    /// Counts the attempts of the step of @p h and holds the energy law, the
    /// integration and the level the run's integrator issues for the attempt
    /// @p h holds.  An attempt of a run that evaluates residual work, for which
    /// the integrator issues no law, is recorded as not evaluated
    /// (layouts.residual_work_not_evaluated_attempt).
    void beginAttempt(const timestepping::TimeHistory& h);

    /// Records the initial group baseline once, before the first solve.
    void recordInitialBaseline(timestepping::TimeHistory& h);

    /// Requires one staged residual work of the prospective accepted step on
    /// every rank (collective).
    void requireStagedResidualWorkForAcceptance(const timestepping::TimeHistory& h,
                                                std::uint64_t step_acceptance_attempt);

    /// Requires the staged residual work at commit-ready (collective).
    void requireStagedResidualWorkAtCommitReady(const timestepping::TimeHistory& h,
                                                std::uint64_t step_acceptance_attempt);

    /// Logs and drops the staged residual work of a discarded candidate.
    void discardCandidate();

    /// Requires the accepted step to match its staged residual work.
    void requireAcceptedResidualWorkStage(const timestepping::TimeHistory& h);

    /// Records the pre-maintenance endpoint revision of the accepted step,
    /// binds the staged residual work evaluated off the attempt's end state
    /// to it, and binds the pending stages of the functional group store to it
    /// when the accepted attempt was evaluated at its stage points
    /// (interfaceStageEvaluatedAtStep for the attempt's step) (collective).
    void bindAcceptedEndpoint(timestepping::TimeHistory& h);

    /// Aggregates the step's maintenance account from @p ledger and evaluates
    /// its endpoint channels against the preceding accepted group.
    void recordAcceptedStepMaintenanceAccount(const timestepping::TimeHistory& h,
                                              const MaintenanceSubstageLedger& ledger,
                                              std::size_t pending_accepted_attempt_begin,
                                              std::size_t pending_accepted_row_begin,
                                              std::uint64_t step_acceptance_attempt);

    /// Records the accepted groups of @p h with the pending stages of the
    /// functional group store and publishes the balance and the accepted
    /// residual work (collective).
    void publishAcceptedEnergy(timestepping::TimeHistory& h);

    /// Records a rejected attempt of the step after @p h.
    void recordRejectedAttempt(const timestepping::TimeHistory& h, timestepping::StepRejectReason reason);

    /// Forgets the pending step account.
    void clearPendingAccount() noexcept;

    systems::EnergyBalanceLedger ledger;
    std::uint64_t transaction_sequence{0u};
    bool history_contiguous{true};
    std::uint64_t attempt{0u};
    std::optional<int> attempt_step{};

    std::span<const FunctionalGroupDeclaration> declarations{};
    FunctionalGroupCoverage coverage{};
    bool has_functional{false};
    bool has_stage_evaluated_group{false};
    std::span<const systems::ResidualWorkDeclaration> residual_work_declarations{};
    const std::optional<systems::ExternalWorkCoverage>& boundary_coverage;
    bool evaluate_residual_work{false};
    /// The run fact: the participant evaluates the energy laws the run's
    /// integrator issues.  The integrator hands every converged attempt to the
    /// candidate-stage hook (observation_available on the issued row), the
    /// history it holds at construction has a law or states a step change
    /// (EnergyLawAbsence None or StepChange; an integrator that issues no law,
    /// or a history with no valid step, stays unevaluated), and no declaration
    /// evaluates a law sample off an attempt's end state of a run whose cut
    /// context the host stages (the geometry of such a point cannot be
    /// installed from its state).  The history and the source are read only
    /// when the row part holds; no history, or a default source, issues no
    /// law.
    bool energy_law_evaluated{false};
    /// The energy law the run's integrator issued for the current attempt, held
    /// from beginAttempt; absent unless energy_law_evaluated and the
    /// integrator issues one for the attempt.
    std::optional<timestepping::DiscreteEnergyLaw> attempt_energy_law{};
    /// The current attempt's integrator and stage map, held from beginAttempt
    /// (StepIntegrationSource::integration, or sampleIntegration for a step
    /// whose levels list evaluation samples); absent unless residual work is
    /// evaluated and a law is held.
    std::optional<timestepping::StepIntegration> attempt_integration{};
    /// The level of the current attempt as the run's integrator issues it,
    /// resolved from beginAttempt (resolveAttemptTimeLevel), and for an
    /// integrator without an endpoint stage from the observed level at the
    /// candidate stage (the default level unless Resolved); the publication
    /// records the accepted attempt at it.
    std::optional<timestepping::AttemptTimeLevel> attempt_time_level{};
    bool complete_balance_available{false};
    std::optional<StagedResidualWork> pending_residual_work;
    /// Created for the support the host holds when residual work is evaluated.
    std::unique_ptr<backends::GenericVector> residual_work_scratch;
    bool initial_baseline_recorded{true};

    std::uint64_t pending_pre_maintenance_endpoint_state_revision{0u};
    std::optional<MaintenanceStepAccount> pending_step_account;
    std::optional<RecordValues> pending_step_endpoint_channels;

private:
    /// Whether the current attempt's residual work is evaluated: residual work
    /// is evaluated for the run and the integrator issued the attempt a law.
    [[nodiscard]] bool attemptEvaluated() const noexcept;

    const timestepping::StepContext context_;
    EnergyBalanceStepSources sources_;
    /// What the declarations need at the stage points of each attempt under the run's law sampling
    /// (interfaceStageLawSampling with energy_law_evaluated).
    InterfaceStageCaptureNeed interface_stage_need_{};
    /// The names of the residual-work record's channels, in its order.
    std::vector<std::string> residual_work_names_{};
    /// True when a support was installed after the residual scratch was
    /// created.
    bool residual_work_scratch_stale_{false};
    /// Why the run evaluates no residual work although it declares some: "sample_geometry" (a law sample off the end
    /// state whose geometry the host cannot install) or "law_or_observation" (the record word of
    /// layouts.residual_work_not_evaluated's "unevaluated_run").
    std::string_view unevaluated_run_reason_{"law_or_observation"};
    /// The start rate the current attempt's observed stage read (CandidateStageObservation::start_rate_vector),
    /// FE-ordered; empty when it read none.
    std::vector<Real> attempt_start_rate_{};
    /// The law's recorded levels after acceptance, the newest last: states lag L = uPrevK(L + 1) (lag 0 the
    /// state), rates lag 0 uDot and lag 1 attempt_start_rate_ (collective).
    [[nodiscard]] analysis::EnergyStateSequence acceptedLawLevels(const timestepping::TimeHistory& h) const;
};

#endif

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_ENERGYBALANCESTEPPARTICIPANT_H
