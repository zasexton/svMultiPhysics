/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/StepParticipants.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Systems/FESystem.h"
#include "Systems/SummationRounding.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeHistory.h"

#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace svmp {
namespace FE {
namespace timestepping {

bool candidateStageStateReady(const CandidateStageObservation& observation, GlobalIndex expected_size) noexcept
{
    // The step and attempt words are the time loop's int counters as issued: step > 0 and attempt >= 0.
    constexpr auto counter_limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    const auto& level = observation.time_level;
    return level.prospective_accepted_step > 0u && level.prospective_accepted_step <= counter_limit &&
           level.prospective_attempt <= counter_limit && observation.state_vector != nullptr &&
           observation.state_vector->size() == expected_size && level.expected_stage_geometry.has_value();
}

bool candidateStageObservationReady(const CandidateStageObservation& observation, GlobalIndex expected_size) noexcept
{
    return candidateStageStateReady(observation, expected_size) && observation.rate_vector != nullptr &&
           observation.rate_vector != observation.state_vector && observation.rate_vector->size() == expected_size;
}

bool candidateStageIssuedLevelReady(const CandidateStageObservation& observation, GlobalIndex expected_size,
                                    const systems::OperatorStageCapabilities& run_capabilities) noexcept
{
    const auto& level = observation.time_level;
    return candidateStageObservationReady(observation, expected_size) && level.capabilities == run_capabilities &&
           level.capabilities.observation_available &&
           level.capabilities.exact_capture_required == !level.integrator_parameters.empty();
}

systems::OperatorStageMeasurementMetadata certifiedStageLevel(const CandidateStageObservation& observation,
                                                              std::uint64_t state_revision,
                                                              std::uint64_t rate_revision)
{
    auto level = observation.time_level;
    level.state_revision = state_revision;
    level.rate_revision = rate_revision;
    return level;
}

void requireCandidateStageReady(const CandidateStageObservation& observation,
                                GlobalIndex state_size,
                                const CandidateStageRun& run,
                                const CandidateStageReadinessTexts& texts)
{
    const bool local_stage_ready =
        candidateStageIssuedLevelReady(observation, state_size, run.transient_scheme.stage_capabilities);
    if (systems::collectiveAnyTrue(!local_stage_ready, run.comm)) {
        if (!local_stage_ready) {
            throw std::runtime_error(std::string(texts.local));
        }
        throw std::runtime_error(std::string(texts.remote));
    }
}

std::vector<AttemptStageState> attemptStageStatesAtLevel(const systems::OperatorStageMeasurementMetadata& level,
                                                         const std::optional<AttemptStageSnapshot>& capture,
                                                         std::span<const Real> start, std::span<const Real> end,
                                                         const AttemptStageContext& context)
{
    const auto& texts = context.texts;
    if (end.size() != start.size()) {
        throw std::runtime_error(std::string(texts.state_sizes));
    }
    // The evaluation points: the level's own stage alone, or each sample with the own stage's last.
    const auto& samples = level.evaluation_samples;
    const auto own_sample = systems::ownStageSampleIndex(level);
    std::vector<AttemptStageState> states(samples.empty() ? 1u : samples.size());
    std::size_t point = 0u;
    for (std::size_t k = 0; k < samples.size(); ++k) {
        if (k != own_sample) {
            states[point].level = systems::operatorStageSampleLevel(level, k);
            states[point++].sample_index = static_cast<std::uint32_t>(k);
        }
    }
    if (own_sample.has_value()) {
        states[point].level = systems::operatorStageSampleLevel(level, *own_sample);
        states[point].sample_index = static_cast<std::uint32_t>(*own_sample);
    } else if (samples.empty()) {
        states[point].level = level;
    }
    for (auto& at : states) {
        at.state.assign(end.size(), Real{0.0});
        operatorStageStateAtStage(at.level, start, end, at.state);
    }
    auto& own = states.back();
    if (!level.integrator_parameters.empty() && !capture.has_value()) {
        throw std::runtime_error(std::string(texts.capture_presence));
    }
    if (capture.has_value()) {
        const auto& captured_level = capture->time_level;
        const auto& mesh = context.system->meshAccess();
        if (captured_level.integrator_parameters != level.integrator_parameters ||
            !systems::finiteValuesAgree(captured_level.state_time, level.state_time, context.identity_factor) ||
            !systems::finiteValuesAgree(captured_level.stage_fraction, level.stage_fraction,
                                        context.identity_factor) ||
            !attemptStageProvenanceMatches(*capture, mesh, [&] { return context.boundary_fingerprint(mesh); })) {
            throw std::runtime_error(std::string(texts.stale_level_capture));
        }
        systems::overlayFieldSlices(*context.system, context.captured_fields, capture->slices, own.state,
                                    context.slice_texts);
    }
    return states;
}

void requireAttemptStageCaptureConsensus(const std::optional<AttemptStageSnapshot>& capture,
                                         const AttemptStageContext& context)
{
    const std::uint64_t held = capture.has_value() ? 1u : 0u;
    systems::requireWordConsensus(std::span<const std::uint64_t>(&held, 1u), context.run.comm,
                                  context.texts.capture_presence_differs);
    if (capture.has_value()) {
        systems::requireFieldSliceSnapshotConsensus(capture->time_level, capture->slices, context.run.comm,
                                                    context.slice_texts);
    }
}

AttemptStageParticipant::AttemptStageParticipant(AttemptStageContext context)
    : context_(std::move(context)),
      armed_(context_.declared && context_.run.transient_scheme.stage_capabilities.observation_available)
{
}

StepHook AttemptStageParticipant::hooks() const noexcept
{
    return armed_ ? StepHook::CandidateStage : StepHook::None;
}

void AttemptStageParticipant::onCandidateStage(const CandidateStageObservation& observation)
{
    const auto& texts = context_.texts;
    std::optional<AttemptStageSnapshot> captured;
    std::exception_ptr local_capture_failure;
    try {
        if (pending_.has_value()) {
            throw std::logic_error(std::string(texts.not_one_shot));
        }
        // The issued level: one the run's integrator issued, in the shape its
        // row certifies, with a ready observation (step, attempt, two distinct
        // vectors of the state size, stage stamp), finite times and a
        // positive step; then its times and integrator parameters agree with
        // each other.
        const auto& level = observation.time_level;
        const auto identities = systems::operatorStageTimeIdentities(level, context_.identity_factor);
        if (!candidateStageIssuedLevelReady(observation, context_.state_size,
                                            context_.run.transient_scheme.stage_capabilities) ||
            !identities.shape || !identities.finite_times || !identities.positive_step) {
            throw std::invalid_argument(std::string(texts.incomplete_level));
        }
        if (!timeLevelParametersAgree(level, level.dt).all() || !identities.end_time || !identities.state_time ||
            !identities.rate_time) {
            throw std::invalid_argument(std::string(texts.inconsistent_level));
        }
        captured = AttemptStageSnapshot{
            .time_level = level,
            .stamp = *level.expected_stage_geometry,
        };
        // Publishing generated geometry may advance the field-layout and
        // label revisions between the capture and its use; the slices are
        // checked against the live field layout when they are overlaid.
        const auto& mesh = context_.system->meshAccess();
        if (!systems::record_support::operatorStageBaseGeometryMatches(captured->stamp, mesh)) {
            throw std::invalid_argument(std::string(texts.stale_stamp));
        }
        captured->boundary_fingerprint = context_.boundary_fingerprint(mesh);
        if (attempt_index_ < 0 ||
            captured->time_level.prospective_attempt != static_cast<std::uint64_t>(attempt_index_)) {
            throw std::invalid_argument(std::string(texts.other_attempt));
        }
    } catch (...) {
        local_capture_failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(local_capture_failure, context_.run.comm, texts.capture_phase);
    if (!captured.has_value()) {
        throw std::logic_error(std::string(texts.unavailable));
    }
    captured->slices = systems::captureFieldSlicesCollectively(*context_.system, context_.captured_fields,
                                                               *observation.state_vector, context_.run.comm,
                                                               context_.slice_texts);
    systems::requireFieldSliceSnapshotConsensus(captured->time_level, captured->slices, context_.run.comm,
                                                context_.slice_texts);
    std::exception_ptr local_storage_failure;
    try {
        pending_.emplace(std::move(*captured));
    } catch (...) {
        local_storage_failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(local_storage_failure, context_.run.comm, texts.storage_phase);
}

void AttemptStageParticipant::beginAttempt(const TimeHistory& history)
{
    if (!armed_) {
        return;
    }
    if (!attempt_step_.has_value() || *attempt_step_ != history.stepIndex()) {
        attempt_step_ = history.stepIndex();
        attempt_index_ = 0;
    } else {
        ++attempt_index_;
    }
    requireNoPendingCapture(context_.texts.survived_attempt);
}

void AttemptStageParticipant::requireCaptureConsumed() const
{
    if (armed_) {
        requireNoPendingCapture(context_.texts.unconsumed_capture);
    }
}

void AttemptStageParticipant::requireNoPendingCapture(std::string_view text) const
{
    const auto [minimum_pending, maximum_pending] =
        systems::collectiveMinMaxUint64(pending_.has_value() ? 1u : 0u, context_.run.comm);
    if (minimum_pending != maximum_pending || maximum_pending != 0u) {
        throw std::logic_error(std::string(text));
    }
}

const std::optional<AttemptStageSnapshot>& AttemptStageParticipant::pendingCapture() const noexcept
{
    return pending_;
}

void AttemptStageParticipant::clearPendingCapture() noexcept
{
    pending_.reset();
}

bool AttemptStageParticipant::armed() const noexcept
{
    return armed_;
}

const AttemptStageContext& AttemptStageParticipant::context() const noexcept
{
    return context_;
}

const int& AttemptStageParticipant::attemptIndex() const noexcept
{
    return attempt_index_;
}

bool AttemptStageParticipant::captureProvenanceMatches(const assembly::IMeshAccess& live_mesh) const
{
    return pending_.has_value() &&
           attemptStageProvenanceMatches(*pending_, live_mesh,
                                         [&] { return context_.boundary_fingerprint(live_mesh); });
}

systems::OperatorStageMeasurementMetadata AttemptStageParticipant::attemptTimeLevel(
    const systems::OperatorStageCapabilities& capabilities, std::string_view record_name, int temporal_order,
    const TimeHistory& history, int attempt) const
{
    auto resolved = resolveAttemptTimeLevel(capabilities, record_name, temporal_order, history, attempt,
                                            pending_.has_value() ? &pending_->time_level : nullptr);
    switch (resolved.status) {
        case AttemptTimeLevelStatus::Resolved:
            return std::move(resolved.level);
        case AttemptTimeLevelStatus::UnexpectedCapture:
            throw std::logic_error(std::string(context_.texts.unexpected_capture));
        case AttemptTimeLevelStatus::Stale:
            throw std::logic_error(std::string(context_.texts.stale_capture));
        case AttemptTimeLevelStatus::MissingCapture:
            break;
    }
    throw std::logic_error(std::string(context_.texts.missing_capture));
}

systems::OperatorStageMeasurementMetadata AttemptStageParticipant::agreedAttemptTimeLevel(
    const TimeHistory& history, int attempt, std::string_view phase) const
{
    const auto& texts = context_.texts;
    std::optional<systems::OperatorStageMeasurementMetadata> resolved;
    std::exception_ptr local_failure;
    try {
        if (pending_.has_value() && !captureProvenanceMatches(context_.system->meshAccess())) {
            throw std::logic_error(std::string(texts.stale_provenance));
        }
        resolved = attemptTimeLevel(
            context_.run.transient_scheme.stage_capabilities,
            context_.run.transient_scheme.stage_record_name,
            context_.system->temporalOrder(),
            history,
            attempt);
        // The evaluation samples the integrator issues for the level.
        resolved->evaluation_samples =
            context_.run.transient_scheme.integration_source.samples(*resolved, history.stepIndex());
    } catch (...) {
        local_failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(local_failure, context_.run.comm, phase);
    if (!resolved.has_value()) {
        throw std::logic_error(std::string(texts.level_unavailable));
    }
    systems::requireTimeLevelValueConsensus(
        *resolved, {}, context_.run.comm,
        {.words = texts.level_differs, .clock = texts.level_differs, .parameters = texts.level_differs});
    return *resolved;
}

void IStepParticipant::onStepStart(const TimeHistory& /*history*/) {}

bool IStepParticipant::onBeforePhysicsSolve(TimeHistory& /*history*/,
                                            double /*solve_time*/,
                                            double /*dt*/)
{
    return true;
}

void IStepParticipant::onNonlinearDone(const TimeHistory& /*history*/,
                                       const NewtonReport& /*report*/)
{
}

bool IStepParticipant::onBeforeStepAccept(TimeHistory& /*history*/,
                                          const NewtonReport& /*report*/)
{
    return true;
}

void IStepParticipant::onCandidateStage(const CandidateStageObservation& /*observation*/) {}

std::optional<StepRejectReason> IStepParticipant::onStepCandidateReady(
    TimeHistory& /*history*/, const NewtonReport& /*report*/)
{
    return std::nullopt;
}

void IStepParticipant::onStepCandidateDiscarded(TimeHistory& /*history*/) {}

void IStepParticipant::onStepCommitReady(TimeHistory& /*history*/) {}

void IStepParticipant::onStepAccepted(TimeHistory& /*history*/) {}

void IStepParticipant::onStepRejected(const TimeHistory& /*history*/,
                                      StepRejectReason /*reason*/,
                                      const NewtonReport& /*report*/)
{
}

void IStepParticipant::onDtUpdated(double /*old_dt*/,
                                   double /*new_dt*/,
                                   int /*step_index*/,
                                   int /*attempt_index*/)
{
}

AttemptSupportDecision IStepParticipant::onAttemptSupport(const AttemptSupportRequest& /*request*/)
{
    throw std::logic_error("IStepParticipant: a participant that declares the attempt-support hook provides it");
}

std::optional<AttemptRefusal> IStepParticipant::onStageCorrection(const TimeHistory& /*history*/,
                                                                  const NewtonReport& /*report*/)
{
    return std::nullopt;
}

EndpointSupportDecision IStepParticipant::onEndpointSupport(
    TimeHistory& /*pending*/, const systems::OperatorStageMeasurementMetadata& /*level*/)
{
    return std::monostate{};
}

void IStepParticipant::onStepCompleted(const TimeHistory& /*history*/, const StepResume& /*resume*/) {}

void IStepParticipant::onSupportInstalled(const SupportInstallation& /*installation*/) {}

void StepParticipantList::add(std::shared_ptr<IStepParticipant> participant,
                              StepParticipantOrder order)
{
    if (!participant) {
        throw std::invalid_argument("StepParticipantList::add: null participant");
    }
    (order == StepParticipantOrder::BeforeBase ? before_ : after_)
        .push_back(std::move(participant));
}

namespace {

using Participants = std::vector<std::shared_ptr<IStepParticipant>>;

/// The participants of @p list that declare @p hook, in order.
Participants declaring(const Participants& list, StepHook hook)
{
    Participants out;
    for (const auto& participant : list) {
        if (hasStepHook(participant->hooks(), hook)) {
            out.push_back(participant);
        }
    }
    return out;
}

Participants reversed(Participants list)
{
    return Participants(list.rbegin(), list.rend());
}

} // namespace

TimeLoopCallbacks StepParticipantList::callbacks(TimeLoopCallbacks base) const
{
    TimeLoopCallbacks out = base;
    const auto present = [](const auto& base_hook, const Participants& before,
                            const Participants& after) {
        return static_cast<bool>(base_hook) || !before.empty() || !after.empty();
    };

    {
        auto before = declaring(before_, StepHook::StepStart);
        auto after = declaring(after_, StepHook::StepStart);
        if (present(base.on_step_start, before, after)) {
            out.on_step_start = [before, after, hook = base.on_step_start](
                                    const TimeHistory& history) {
                for (const auto& p : before) p->onStepStart(history);
                if (hook) hook(history);
                for (const auto& p : after) p->onStepStart(history);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::SupportInstalled);
        auto after = declaring(after_, StepHook::SupportInstalled);
        if (present(base.on_support_installed, before, after)) {
            out.on_support_installed = [before, after, hook = base.on_support_installed](
                                           const SupportInstallation& installation) {
                for (const auto& p : before) p->onSupportInstalled(installation);
                if (hook) hook(installation);
                for (const auto& p : after) p->onSupportInstalled(installation);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::BeforePhysicsSolve);
        auto after = declaring(after_, StepHook::BeforePhysicsSolve);
        if (present(base.on_before_physics_solve, before, after)) {
            out.on_before_physics_solve = [before, after, hook = base.on_before_physics_solve](
                                              TimeHistory& history, double solve_time,
                                              double dt) {
                for (const auto& p : before) {
                    if (!p->onBeforePhysicsSolve(history, solve_time, dt)) return false;
                }
                if (hook && !hook(history, solve_time, dt)) return false;
                for (const auto& p : after) {
                    if (!p->onBeforePhysicsSolve(history, solve_time, dt)) return false;
                }
                return true;
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::NonlinearDone);
        auto after = declaring(after_, StepHook::NonlinearDone);
        if (present(base.on_nonlinear_done, before, after)) {
            out.on_nonlinear_done = [before, after, hook = base.on_nonlinear_done](
                                        const TimeHistory& history, const NewtonReport& report) {
                for (const auto& p : before) p->onNonlinearDone(history, report);
                if (hook) hook(history, report);
                for (const auto& p : after) p->onNonlinearDone(history, report);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::BeforeStepAccept);
        auto after = declaring(after_, StepHook::BeforeStepAccept);
        if (present(base.on_before_step_accept, before, after)) {
            out.on_before_step_accept = [before, after, hook = base.on_before_step_accept](
                                            TimeHistory& history, const NewtonReport& report) {
                for (const auto& p : before) {
                    if (!p->onBeforeStepAccept(history, report)) return false;
                }
                if (hook && !hook(history, report)) return false;
                for (const auto& p : after) {
                    if (!p->onBeforeStepAccept(history, report)) return false;
                }
                return true;
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::CandidateStage);
        auto after = declaring(after_, StepHook::CandidateStage);
        if (present(base.on_candidate_stage, before, after)) {
            out.on_candidate_stage = [before, after, hook = base.on_candidate_stage](
                                         const CandidateStageObservation& observation) {
                for (const auto& p : before) p->onCandidateStage(observation);
                if (hook) hook(observation);
                for (const auto& p : after) p->onCandidateStage(observation);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::CandidateReady);
        auto after = declaring(after_, StepHook::CandidateReady);
        if (present(base.on_step_candidate_ready, before, after)) {
            out.on_step_candidate_ready = [before, after, hook = base.on_step_candidate_ready](
                                              TimeHistory& history, const NewtonReport& report)
                -> std::optional<StepRejectReason> {
                for (const auto& p : before) {
                    if (auto reason = p->onStepCandidateReady(history, report)) return reason;
                }
                if (hook) {
                    if (auto reason = hook(history, report)) return reason;
                }
                for (const auto& p : after) {
                    if (auto reason = p->onStepCandidateReady(history, report)) return reason;
                }
                return std::nullopt;
            };
        }
    }
    {
        auto before = reversed(declaring(before_, StepHook::CandidateDiscarded));
        auto after = reversed(declaring(after_, StepHook::CandidateDiscarded));
        if (present(base.on_step_candidate_discarded, before, after)) {
            out.on_step_candidate_discarded = [before, after,
                                               hook = base.on_step_candidate_discarded](
                                                  TimeHistory& history) {
                for (const auto& p : after) p->onStepCandidateDiscarded(history);
                if (hook) hook(history);
                for (const auto& p : before) p->onStepCandidateDiscarded(history);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::CommitReady);
        auto after = declaring(after_, StepHook::CommitReady);
        if (present(base.on_step_commit_ready, before, after)) {
            out.on_step_commit_ready = [before, after, hook = base.on_step_commit_ready](
                                           TimeHistory& history) {
                for (const auto& p : before) p->onStepCommitReady(history);
                if (hook) hook(history);
                for (const auto& p : after) p->onStepCommitReady(history);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::Accepted);
        auto after = declaring(after_, StepHook::Accepted);
        if (present(base.on_step_accepted, before, after)) {
            out.on_step_accepted = [before, after, hook = base.on_step_accepted](
                                       TimeHistory& history) {
                for (const auto& p : before) p->onStepAccepted(history);
                if (hook) hook(history);
                for (const auto& p : after) p->onStepAccepted(history);
            };
        }
    }
    {
        auto before = reversed(declaring(before_, StepHook::Rejected));
        auto after = reversed(declaring(after_, StepHook::Rejected));
        if (present(base.on_step_rejected, before, after)) {
            out.on_step_rejected = [before, after, hook = base.on_step_rejected](
                                       const TimeHistory& history, StepRejectReason reason,
                                       const NewtonReport& report) {
                for (const auto& p : after) p->onStepRejected(history, reason, report);
                if (hook) hook(history, reason, report);
                for (const auto& p : before) p->onStepRejected(history, reason, report);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::Completed);
        auto after = declaring(after_, StepHook::Completed);
        if (present(base.on_step_completed, before, after)) {
            out.on_step_completed = [before, after, hook = base.on_step_completed](
                                        const TimeHistory& history, const StepResume& resume) {
                for (const auto& p : before) p->onStepCompleted(history, resume);
                if (hook) hook(history, resume);
                for (const auto& p : after) p->onStepCompleted(history, resume);
            };
        }
    }
    {
        // The support provider: at most one participant, or the base, and it provides all three hooks.
        constexpr auto support_hooks = static_cast<std::uint32_t>(StepHook::AttemptSupport) |
                                       static_cast<std::uint32_t>(StepHook::StageCorrection) |
                                       static_cast<std::uint32_t>(StepHook::EndpointSupport);
        std::shared_ptr<IStepParticipant> provider;
        int providers = (base.on_attempt_support || base.on_stage_correction || base.on_endpoint_support) ? 1 : 0;
        for (const auto* list : {&before_, &after_}) {
            for (const auto& participant : *list) {
                const auto declared = static_cast<std::uint32_t>(participant->hooks()) & support_hooks;
                if (declared == 0u) {
                    continue;
                }
                if (declared != support_hooks) {
                    throw std::invalid_argument(
                        "StepParticipantList::callbacks: a support provider declares all three attempt-support hooks");
                }
                provider = participant;
                ++providers;
            }
        }
        if (providers > 1) {
            throw std::invalid_argument(
                "StepParticipantList::callbacks: at most one participant provides the attempt-support hooks");
        }
        if (provider) {
            out.on_attempt_support = [provider](const AttemptSupportRequest& request) {
                return provider->onAttemptSupport(request);
            };
            out.on_stage_correction = [provider](const TimeHistory& history, const NewtonReport& report) {
                return provider->onStageCorrection(history, report);
            };
            out.on_endpoint_support = [provider](TimeHistory& pending,
                                                 const systems::OperatorStageMeasurementMetadata& level) {
                return provider->onEndpointSupport(pending, level);
            };
        }
    }
    {
        auto before = declaring(before_, StepHook::DtUpdated);
        auto after = declaring(after_, StepHook::DtUpdated);
        if (present(base.on_dt_updated, before, after)) {
            out.on_dt_updated = [before, after, hook = base.on_dt_updated](
                                    double old_dt, double new_dt, int step_index,
                                    int attempt_index) {
                for (const auto& p : before) p->onDtUpdated(old_dt, new_dt, step_index, attempt_index);
                if (hook) hook(old_dt, new_dt, step_index, attempt_index);
                for (const auto& p : after) p->onDtUpdated(old_dt, new_dt, step_index, attempt_index);
            };
        }
    }
    return out;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
