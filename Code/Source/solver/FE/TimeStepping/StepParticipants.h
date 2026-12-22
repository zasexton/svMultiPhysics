/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_STEP_PARTICIPANTS_H
#define SVMP_FE_TIMESTEPPING_STEP_PARTICIPANTS_H

/**
 * @file StepParticipants.h
 * @brief Components that take part in every time step through TimeLoop hooks.
 *
 * A step participant implements the TimeLoop hooks it declares in hooks().
 * StepParticipantList::callbacks(base) composes the registered participants
 * with a base set of callbacks:
 *
 * - A composed hook exists exactly when the base hook exists or a participant
 *   declares it.  TimeLoop behaves differently with some hooks present (an
 *   on_candidate_stage hook arms the candidate transaction), so a participant
 *   that declares nothing changes nothing.
 * - Participants registered BeforeBase run, in registration order, before
 *   the base hook; AfterBase participants run, in registration order, after
 *   it.  The candidate-discarded and step-rejected hooks unwind in reverse:
 *   AfterBase participants in reverse registration order, the base, then
 *   BeforeBase participants in reverse registration order.
 * - A hook that can refuse (on_before_physics_solve, on_before_step_accept,
 *   on_step_candidate_ready) stops at the first refusal and returns it.
 * - At most one participant, or the base, provides the three attempt-support
 *   hooks (on_attempt_support, on_stage_correction, on_endpoint_support), and
 *   it provides all three; the list refuses a second provider and a partial
 *   one with std::invalid_argument.  Any number of participants, and the
 *   base, may observe the support installations (on_support_installed),
 *   with or without providing; an observer is not a provider.
 * - Exceptions propagate unchanged; the hooks after the throwing one do not
 *   run.
 *
 * The composed callbacks share ownership of the participants, so they stay
 * valid after the list is destroyed.
 */

#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeLoop.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {

namespace assembly {
class IMeshAccess;
} // namespace assembly

namespace backends {
class GenericVector;
} // namespace backends

namespace systems {
class FESystem;
} // namespace systems

namespace timestepping {

class TimeHistory;
struct NewtonReport;

/// TimeLoop hooks, as a bit set; each bit names one TimeLoopCallbacks member.
enum class StepHook : std::uint32_t {
    None = 0u,
    StepStart = 1u << 0,           ///< on_step_start
    BeforePhysicsSolve = 1u << 1,  ///< on_before_physics_solve
    NonlinearDone = 1u << 2,       ///< on_nonlinear_done
    BeforeStepAccept = 1u << 3,    ///< on_before_step_accept
    CandidateStage = 1u << 4,      ///< on_candidate_stage
    CandidateReady = 1u << 5,      ///< on_step_candidate_ready
    CandidateDiscarded = 1u << 6,  ///< on_step_candidate_discarded
    CommitReady = 1u << 7,         ///< on_step_commit_ready
    Accepted = 1u << 8,            ///< on_step_accepted
    Rejected = 1u << 9,            ///< on_step_rejected
    DtUpdated = 1u << 10,          ///< on_dt_updated
    AttemptSupport = 1u << 11,     ///< on_attempt_support (a support provider declares the next two as well)
    StageCorrection = 1u << 12,    ///< on_stage_correction
    EndpointSupport = 1u << 13,    ///< on_endpoint_support
    Completed = 1u << 14,          ///< on_step_completed
    SupportInstalled = 1u << 15,   ///< on_support_installed
};

[[nodiscard]] constexpr StepHook operator|(StepHook left, StepHook right) noexcept
{
    return static_cast<StepHook>(static_cast<std::uint32_t>(left) |
                                 static_cast<std::uint32_t>(right));
}

/// True when @p set contains every hook of @p hook.
[[nodiscard]] constexpr bool hasStepHook(StepHook set, StepHook hook) noexcept
{
    return (static_cast<std::uint32_t>(set) & static_cast<std::uint32_t>(hook)) ==
           static_cast<std::uint32_t>(hook);
}

/// Where a participant's hooks run relative to the base callbacks.
enum class StepParticipantOrder : std::uint8_t {
    BeforeBase,
    AfterBase
};

/**
 * @brief A component that takes part in each time step.
 *
 * Only the hooks named by hooks() are called; the others are never installed
 * on its behalf.  The default implementations do nothing and accept.
 */
class IStepParticipant {
public:
    virtual ~IStepParticipant() = default;

    /// The hooks this participant takes part in; fixed for its lifetime.
    [[nodiscard]] virtual StepHook hooks() const noexcept = 0;

    virtual void onStepStart(const TimeHistory& history);
    /// Return false to reject the step before the physics solve.
    virtual bool onBeforePhysicsSolve(TimeHistory& history, double solve_time, double dt);
    virtual void onNonlinearDone(const TimeHistory& history, const NewtonReport& report);
    /// Return false to reject the converged candidate.
    virtual bool onBeforeStepAccept(TimeHistory& history, const NewtonReport& report);
    virtual void onCandidateStage(const CandidateStageObservation& observation);
    /// Return a reason to reject the projected endpoint.
    virtual std::optional<StepRejectReason> onStepCandidateReady(TimeHistory& history,
                                                                 const NewtonReport& report);
    virtual void onStepCandidateDiscarded(TimeHistory& history);
    virtual void onStepCommitReady(TimeHistory& history);
    virtual void onStepAccepted(TimeHistory& history);
    virtual void onStepRejected(const TimeHistory& history,
                                StepRejectReason reason,
                                const NewtonReport& report);
    virtual void onDtUpdated(double old_dt, double new_dt, int step_index, int attempt_index);
    /// The support of the attempt @p request describes, or a refusal (TimeLoopCallbacks, "Attempt supports"); the
    /// default refuses with std::logic_error, since a participant that declares the hook provides it.
    virtual AttemptSupportDecision onAttemptSupport(const AttemptSupportRequest& request);
    /// Return a refusal to correct the converged stage on the same interval.
    virtual std::optional<AttemptRefusal> onStageCorrection(const TimeHistory& history, const NewtonReport& report);
    /// The endpoint support of the converged stage @p pending holds; the default answers that the stage is the
    /// endpoint.
    virtual EndpointSupportDecision onEndpointSupport(TimeHistory& pending,
                                                      const systems::OperatorStageMeasurementMetadata& level);
    virtual void onStepCompleted(const TimeHistory& history, const StepResume& resume);
    virtual void onSupportInstalled(const SupportInstallation& installation);
};

/**
 * @brief The state part of a candidate-stage observation's readiness, for a
 *        participant that reads the stage state only
 *
 * A prospective step after the start and a valid attempt (the level's step
 * and attempt words are those the time loop issues for its int counters with
 * step > 0 and attempt >= 0), a state vector of @p expected_size entries, and
 * the level's rank-local stage geometry stamp.
 */
[[nodiscard]] bool candidateStageStateReady(const CandidateStageObservation& observation,
                                            GlobalIndex expected_size) noexcept;

/**
 * @brief A candidate-stage observation's readiness for a participant that
 *        reads the stage state and rate
 *
 * The state part, plus a rate vector of @p expected_size entries that is not
 * the state vector.
 */
[[nodiscard]] bool candidateStageObservationReady(const CandidateStageObservation& observation,
                                                  GlobalIndex expected_size) noexcept;

/**
 * @brief Whether a candidate-stage observation carries a level this run's
 *        integrator issued, in the shape its answers certify
 *
 * The observation is ready (candidateStageObservationReady), its level
 * carries the run's capability row @p run_capabilities, that row hands every
 * attempt to the candidate-stage hook, and the level holds integrator
 * parameters exactly when the row requires exact capture.  The terms are
 * tested in that order.  The row answers for the system's temporal order
 * (operatorStageCapabilities), so a level of a system the integrator does not
 * observe fails on its row.
 */
[[nodiscard]] bool candidateStageIssuedLevelReady(const CandidateStageObservation& observation,
                                                  GlobalIndex expected_size,
                                                  const systems::OperatorStageCapabilities& run_capabilities) noexcept;

/**
 * @brief The level of @p observation with the state and rate revisions a
 *        participant certifies for the observation's two vectors
 *
 * Every other member is the issued level's, unchanged.
 */
[[nodiscard]] systems::OperatorStageMeasurementMetadata
certifiedStageLevel(const CandidateStageObservation& observation, std::uint64_t state_revision,
                    std::uint64_t rate_revision);

/// The run's transient time integration, as its participants see it.
struct TransientScheme {
    /// The host's name of the integrator (a configuration word), for composed
    /// texts only: no service decides by it.
    std::string_view canonical_name{};
    /// What the run's integrator certifies about every attempt
    /// (operatorStageCapabilities of the run's options and the system's
    /// temporal order).
    systems::OperatorStageCapabilities stage_capabilities{};
    /// The record name of the levels it issues
    /// (operatorStageRecordName of the run's options).
    std::string_view stage_record_name{};
    /// What it issues for each attempt (stepIntegrationSource of the
    /// run's options; a default source issues nothing).
    StepIntegrationSource integration_source{};
};

/// What every candidate-stage participant reads of the run apart from the FE
/// system: the run's transient time integration, as its participants see it,
/// and the active FE communicator.
struct CandidateStageRun {
    TransientScheme transient_scheme{};
    systems::CollectiveCommunicator comm{};
};

/// What a candidate-stage participant that stages records into the FE system
/// reads of the run: the system, the run part and the communicator-wide
/// fingerprint of the content of a distributed FE vector (collective over
/// run.comm).
struct CandidateStageContext {
    systems::FESystem* system{nullptr};
    CandidateStageRun run{};
    std::function<std::uint64_t(const backends::GenericVector&)> state_fingerprint{};
};

/// The two refusals of requireCandidateStageReady: data of the caller.
struct CandidateStageReadinessTexts {
    std::string_view local{};   ///< this rank's observation is not ready
    std::string_view remote{};  ///< another rank's observation is not ready
};

/**
 * @brief Requires on every rank of @p run that @p observation carries a level
 *        the run's integrator issued in the shape its row certifies
 *        (candidateStageIssuedLevelReady with @p state_size and
 *        run.transient_scheme.stage_capabilities); collective over run.comm.
 *
 * A rank whose observation is not ready throws
 * std::runtime_error(texts.local), every other rank
 * std::runtime_error(texts.remote).
 */
void requireCandidateStageReady(const CandidateStageObservation& observation,
                                GlobalIndex state_size,
                                const CandidateStageRun& run,
                                const CandidateStageReadinessTexts& texts);

/**
 * @brief The snapshot of one solve attempt's operator stage, taken from its
 *        candidate-stage observation: the time level the integrator issued
 *        for the attempt, the stage's mesh stamp, the incidence fingerprint
 *        of the boundary set the snapshot covers and the field slices of the
 *        stage state.
 */
struct AttemptStageSnapshot {
    systems::OperatorStageMeasurementMetadata time_level{};
    systems::OperatorStageGeometryMetadata stamp{};
    std::uint64_t boundary_fingerprint{0u};
    systems::FieldSliceSnapshot slices{};
};

/**
 * @brief Whether an attempt's stage snapshot still belongs to @p live_mesh:
 *        its boundary fingerprint is nonzero, its stamp's base mesh and frame
 *        words match the live mesh
 *        (record_support::operatorStageBaseGeometryMatches), and the
 *        fingerprint equals live_fingerprint(), which runs only when both
 *        earlier terms hold.
 */
template <class LiveFingerprint>
[[nodiscard]] bool attemptStageProvenanceMatches(const AttemptStageSnapshot& snapshot,
                                                 const assembly::IMeshAccess& live_mesh,
                                                 LiveFingerprint&& live_fingerprint)
{
    return snapshot.boundary_fingerprint != 0u &&
           systems::record_support::operatorStageBaseGeometryMatches(snapshot.stamp, live_mesh) &&
           snapshot.boundary_fingerprint == std::forward<LiveFingerprint>(live_fingerprint)();
}

/// The texts of AttemptStageParticipant: data of the caller.
struct AttemptStageTexts {
    std::string_view not_one_shot;        ///< std::logic_error: a capture of the attempt is pending
    std::string_view incomplete_level;    ///< std::invalid_argument: not a complete level of the run's row
    std::string_view inconsistent_level;  ///< std::invalid_argument: its times or parameters disagree
    std::string_view stale_stamp;         ///< std::invalid_argument: its stamp is not the live mesh's
    std::string_view other_attempt;       ///< std::invalid_argument: it is not the current attempt's
    std::string_view capture_phase;       ///< phase of the rank-local checks
    std::string_view unavailable;         ///< std::logic_error: no capture after the agreed checks
    std::string_view storage_phase;       ///< phase of storing the capture
    std::string_view survived_attempt;    ///< std::logic_error: a capture outlived its attempt
    std::string_view unexpected_capture;  ///< std::logic_error: attemptTimeLevel, another row's capture, endpoint stage
    std::string_view stale_capture;       ///< std::logic_error: attemptTimeLevel, a capture of another attempt
    std::string_view missing_capture;     ///< std::logic_error: attemptTimeLevel, no capture where one is required
    /// std::logic_error: agreedAttemptTimeLevel, the pending capture no
    /// longer belongs to the live mesh.
    std::string_view stale_provenance;
    /// std::logic_error: agreedAttemptTimeLevel, no level after the agreed
    /// checks.
    std::string_view level_unavailable;
    /// std::runtime_error: agreedAttemptTimeLevel, the level differs across
    /// ranks.
    std::string_view level_differs;
    /// std::runtime_error: attemptStageStatesAtLevel, the start and end states
    /// differ in size.
    std::string_view state_sizes;
    /// std::runtime_error: attemptStageStatesAtLevel, a level with integrator
    /// parameters without a capture.
    std::string_view capture_presence;
    /// std::runtime_error: attemptStageStatesAtLevel, the capture is not the
    /// level's or no longer belongs to the live mesh.
    std::string_view stale_level_capture;
    /// std::runtime_error: requireAttemptStageCaptureConsensus, the ranks
    /// differ on holding a capture.
    std::string_view capture_presence_differs;
    /// std::logic_error: requireCaptureConsumed, a capture is still pending.
    std::string_view unconsumed_capture;
};

/// What AttemptStageParticipant reads of the run.
struct AttemptStageContext {
    /// The FE system whose state is captured.
    const systems::FESystem* system{nullptr};
    /// The run's transient time integration (what its integrator certifies
    /// about every attempt, the record name of the levels it issues and what
    /// it issues for each attempt: the evaluation samples
    /// agreedAttemptTimeLevel attaches to the level) and the active FE
    /// communicator.
    CandidateStageRun run{};
    /// Whether the run declares a stage whose operator stage is captured.
    bool declared{false};
    /// The size of the state and rate vectors of a ready observation.
    GlobalIndex state_size{0};
    /// The fields whose slices are captured (captureFieldSlicesCollectively).
    std::vector<FieldId> captured_fields{};
    /// The rank-local incidence fingerprint of the boundary set the capture
    /// covers, on a mesh (for example record_support::boundaryFaceIncidenceFingerprint
    /// of the caller's markers).  Called inside the capture's rank-local phase.
    std::function<std::uint64_t(const assembly::IMeshAccess&)> boundary_fingerprint{};
    /// The factor of operatorStageTimeIdentities for the level's times, and
    /// of the agreement of a capture's times with the level it is used for.
    Real identity_factor;
    AttemptStageTexts texts{};
    systems::FieldSliceTexts slice_texts{};
};

/// The state at one evaluation point of an attempt's level: the level's own
/// stage, the one point of a level without evaluation samples, or one sample
/// of a level with evaluation samples (its level is
/// systems::operatorStageSampleLevel of the attempt's level and its
/// sample_index the sample's index).
struct AttemptStageState {
    systems::OperatorStageMeasurementMetadata level{};
    std::optional<std::uint32_t> sample_index{};
    std::vector<Real> state{};
};

/**
 * @brief The states at the evaluation points of @p level, between the start
 *        state @p start and the end state @p end of its attempt, with
 *        @p capture of its operator stage laid over them (rank-local).
 *
 * In order, each refusal throwing with its text from context.texts: @p start
 * and @p end of one size (state_sizes, std::runtime_error); the points: for a
 * level without evaluation samples one point, the level's own stage; for a
 * level with them one point per sample, in evaluation order (every sample
 * other than the level's own stage in list order, then the own stage's,
 * systems::ownStageSampleIndex; all in list order when the list lacks the own
 * stage), each at operatorStageSampleLevel of @p level with its sample index;
 * each point's state is operatorStageStateAtStage(its level, @p start,
 * @p end).  The level's own stage is evaluated last, so a caller that
 * installs each point in turn leaves the own stage installed.  A level with
 * integrator parameters comes with a capture (capture_presence,
 * std::runtime_error), and a level without them may come with one or
 * without.  With a capture: its level's parameters equal the level's, its
 * state time and stage fraction agree with the level's
 * (systems::finiteValuesAgree with context.identity_factor), and it still
 * belongs to the system's mesh (attemptStageProvenanceMatches with
 * context.boundary_fingerprint) (stale_level_capture, std::runtime_error);
 * then its slices replace the values of the captured fields in the state of
 * the last point, the own stage's (systems::overlayFieldSlices with
 * context.captured_fields and context.slice_texts), so that the point holds
 * the captured fields as the converged operator sampled them, whatever was
 * done to the end state after the solve.
 *
 * The capture is an argument, not the participant's, so that a caller may
 * pass any capture it holds.
 */
[[nodiscard]] std::vector<AttemptStageState> attemptStageStatesAtLevel(
    const systems::OperatorStageMeasurementMetadata& level,
    const std::optional<AttemptStageSnapshot>& capture,
    std::span<const Real> start,
    std::span<const Real> end,
    const AttemptStageContext& context);

/**
 * @brief Every rank holds a capture or none, and the same one (collective
 *        over context.run.comm).
 *
 * systems::requireWordConsensus of the one word "a capture is held"
 * (context.texts.capture_presence_differs, std::runtime_error); then, with a
 * capture, systems::requireFieldSliceSnapshotConsensus of its level and
 * slices with context.slice_texts.
 */
void requireAttemptStageCaptureConsensus(const std::optional<AttemptStageSnapshot>& capture,
                                         const AttemptStageContext& context);

/**
 * @brief Takes the snapshot of the operator stage of every solve attempt of
 *        an integrator that hands its converged attempts to the
 *        candidate-stage hook, once per attempt.
 *
 * The participant is armed when the run declares a captured stage and the
 * run's capability row hands every converged attempt to the candidate-stage
 * hook (observation_available).  The row is answered for the system's
 * temporal order (operatorStageCapabilities), so the participant reads the
 * row only, and it trusts the row for the order: the capture does not compare
 * the order of a level that carries the run's row with the system's (no
 * integrator issues a level whose order disagrees with its row).
 *
 * At the candidate stage of an armed run it checks, rank-locally, that no
 * capture is pending, that the issued level is one the run's integrator
 * issued, in the shape its row certifies, with a ready observation
 * (candidateStageIssuedLevelReady with the context's row), and that it has
 * finite times, a positive step and consistent times and parameters
 * (operatorStageTimeIdentities with the context's factor,
 * timeLevelParametersAgree), that its stamp's base words match the live mesh,
 * and that it belongs to the current attempt; it takes the boundary
 * fingerprint in the same phase.  The ranks agree on that phase, then the
 * slices of the captured fields are captured and agreed
 * (captureFieldSlicesCollectively, requireFieldSliceSnapshotConsensus) and
 * the capture is stored, which is agreed as well.  The capture stays pending
 * until the host clears it; an attempt that begins with a capture pending is
 * refused.
 */
class AttemptStageParticipant : public IStepParticipant {
public:
    /// Computes the arming.
    explicit AttemptStageParticipant(AttemptStageContext context);

    /// CandidateStage when the run is armed.
    [[nodiscard]] StepHook hooks() const noexcept override;

    /// Captures the operator stage of the current attempt (collective).
    void onCandidateStage(const CandidateStageObservation& observation) override;

    /// When armed, counts the attempts of the step of @p history (0 for its
    /// first) and requires on every rank that no capture is pending
    /// (collective); otherwise does nothing.
    void beginAttempt(const TimeHistory& history);

    /// The stage snapshot of the current attempt, if any.
    [[nodiscard]] const std::optional<AttemptStageSnapshot>& pendingCapture() const noexcept;

    /// Forgets the pending capture.
    void clearPendingCapture() noexcept;

    /// Whether the run captures the operator stage of every attempt.
    [[nodiscard]] bool armed() const noexcept;

    /// What the participant reads of the run.
    [[nodiscard]] const AttemptStageContext& context() const noexcept;

    /// When armed, requires on every rank that no capture is pending
    /// (collective); otherwise does nothing.  Throws
    /// std::logic_error(texts.unconsumed_capture).
    void requireCaptureConsumed() const;

    /// The index of the current attempt within its step; -1 before the first.
    [[nodiscard]] const int& attemptIndex() const noexcept;

    /// A capture is pending and still belongs to @p live_mesh
    /// (attemptStageProvenanceMatches with the context's boundary
    /// fingerprint of @p live_mesh).
    [[nodiscard]] bool captureProvenanceMatches(const assembly::IMeshAccess& live_mesh) const;

    /// The time level of attempt @p attempt of @p history
    /// (resolveAttemptTimeLevel with the pending capture's level): the
    /// attempt's endpoint level or the captured level; each refusal is
    /// std::logic_error with its text.
    [[nodiscard]] systems::OperatorStageMeasurementMetadata attemptTimeLevel(
        const systems::OperatorStageCapabilities& capabilities,
        std::string_view record_name,
        int temporal_order,
        const TimeHistory& history,
        int attempt) const;

    /**
     * @brief The time level of attempt @p attempt of @p history, checked on
     *        every rank and the same on every rank (collective).
     *
     * In one rank-local phase (systems::requireCollectivePhasePreparation
     * with @p phase): a pending capture still belongs to the system's mesh
     * (captureProvenanceMatches; std::logic_error(texts.stale_provenance)),
     * then attemptTimeLevel with the context's capability row and record
     * name and the system's temporal order, and the evaluation samples
     * context.run.transient_scheme.integration_source issues for the level
     * at history.stepIndex() attached to it.  Then
     * std::logic_error(texts.level_unavailable) if no level resulted, and
     * systems::requireTimeLevelValueConsensus of the level with
     * texts.level_differs for each part.
     */
    [[nodiscard]] systems::OperatorStageMeasurementMetadata agreedAttemptTimeLevel(
        const TimeHistory& history,
        int attempt,
        std::string_view phase) const;

private:
    /// Every rank holds no pending capture; throws std::logic_error(@p text)
    /// otherwise (collective).
    void requireNoPendingCapture(std::string_view text) const;

    AttemptStageContext context_;
    bool armed_{false};
    std::optional<AttemptStageSnapshot> pending_{};
    std::optional<int> attempt_step_{};
    int attempt_index_{-1};
};

/// Ordered step participants and their composition with base callbacks.
class StepParticipantList {
public:
    /// Registers @p participant (non-null) at @p order.
    void add(std::shared_ptr<IStepParticipant> participant,
             StepParticipantOrder order = StepParticipantOrder::BeforeBase);

    [[nodiscard]] bool empty() const noexcept { return before_.empty() && after_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return before_.size() + after_.size(); }

    /// @p base with every registered participant composed into it (see the file comment).
    [[nodiscard]] TimeLoopCallbacks callbacks(TimeLoopCallbacks base = {}) const;

private:
    std::vector<std::shared_ptr<IStepParticipant>> before_{};
    std::vector<std::shared_ptr<IStepParticipant>> after_{};
};

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_STEP_PARTICIPANTS_H
