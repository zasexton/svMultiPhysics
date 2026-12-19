/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_SUPPORT_RECORDING_STEP_PARTICIPANT_H
#define SVMP_FE_TESTS_SUPPORT_RECORDING_STEP_PARTICIPANT_H

/**
 * @file RecordingStepParticipant.h
 * @brief A step participant that records its hook calls, for traces of
 *        composed time-loop callbacks, and a step controller that records its
 *        decisions.
 *
 * Each call of a hook the participant declares appends "<name>.<hook>" to a
 * shared call list, with <hook> one of start, before_solve, nonlinear_done,
 * before_accept, stage, ready, discarded, commit_ready, accepted, rejected
 * and dt.  The refusing hooks refuse on request (refuse), and the candidate
 * gate returns a requested rejection reason (reason).  A trace test registers
 * such participants with a StepParticipantList, often with the hook sets of
 * the participants it stands for, and compares the call list.
 *
 * RecordingStepController records every decision it is asked for, with the
 * attempt and the rejection reason, and returns the decision of an optional
 * per-call script when the script gives one, else the decision of a delegate
 * controller.
 */

#include "FE/TimeStepping/StepController.h"
#include "FE/TimeStepping/StepParticipants.h"

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svmp::FE::test {

/// Every TimeLoop hook.
inline constexpr timestepping::StepHook kAllStepHooks =
    timestepping::StepHook::StepStart | timestepping::StepHook::BeforePhysicsSolve |
    timestepping::StepHook::NonlinearDone | timestepping::StepHook::BeforeStepAccept |
    timestepping::StepHook::CandidateStage | timestepping::StepHook::CandidateReady |
    timestepping::StepHook::CandidateDiscarded | timestepping::StepHook::CommitReady |
    timestepping::StepHook::Accepted | timestepping::StepHook::Rejected |
    timestepping::StepHook::DtUpdated;

/// Records every call of its declared hooks as "<name>.<hook>"; refuses and
/// rejects on request.
class RecordingStepParticipant final : public timestepping::IStepParticipant {
public:
    RecordingStepParticipant(std::string name, timestepping::StepHook hooks, std::vector<std::string>& calls)
        : name_(std::move(name)), hooks_(hooks), calls_(calls)
    {
    }

    [[nodiscard]] timestepping::StepHook hooks() const noexcept override { return hooks_; }

    void onStepStart(const timestepping::TimeHistory&) override { record("start"); }
    bool onBeforePhysicsSolve(timestepping::TimeHistory&, double, double) override
    {
        record("before_solve");
        return !refuse;
    }
    void onNonlinearDone(const timestepping::TimeHistory&, const timestepping::NewtonReport&) override
    {
        record("nonlinear_done");
    }
    bool onBeforeStepAccept(timestepping::TimeHistory&, const timestepping::NewtonReport&) override
    {
        record("before_accept");
        return !refuse;
    }
    void onCandidateStage(const timestepping::CandidateStageObservation&) override { record("stage"); }
    std::optional<timestepping::StepRejectReason> onStepCandidateReady(timestepping::TimeHistory&,
                                                                       const timestepping::NewtonReport&) override
    {
        record("ready");
        return reason;
    }
    void onStepCandidateDiscarded(timestepping::TimeHistory&) override { record("discarded"); }
    void onStepCommitReady(timestepping::TimeHistory&) override { record("commit_ready"); }
    void onStepAccepted(timestepping::TimeHistory&) override { record("accepted"); }
    void onStepRejected(const timestepping::TimeHistory&, timestepping::StepRejectReason,
                        const timestepping::NewtonReport&) override
    {
        record("rejected");
    }
    void onDtUpdated(double, double, int, int) override { record("dt"); }

    /// The refusing hooks (before_solve, before_accept) refuse.
    bool refuse{false};
    /// The candidate gate (ready) returns this reason.
    std::optional<timestepping::StepRejectReason> reason{};

private:
    void record(const char* hook) { calls_.push_back(name_ + "." + hook); }

    std::string name_;
    timestepping::StepHook hooks_;
    std::vector<std::string>& calls_;
};

/// Records every decision it is asked for and returns the decision of an
/// optional per-call script when that gives one, else the delegate's.
///
/// Only maxRetries and the two decisions go to the delegate.  The checkpoint
/// hooks keep the StepController defaults: their empty signature makes
/// TimeHistoryCheckpoint refuse a run under this controller.  Forward them
/// together with a first test that checkpoints through it.
class RecordingStepController final : public timestepping::StepController {
public:
    /// One decision: the attempt, the rejection reason (none for an
    /// acceptance) and the decision returned.
    struct Call {
        timestepping::StepAttemptInfo info{};
        std::optional<timestepping::StepRejectReason> reason{};
        timestepping::StepDecision decision{};
    };
    /// A per-call decision, or none for the delegate's; the reason is none for an acceptance.
    using Script = std::function<std::optional<timestepping::StepDecision>(
        const timestepping::StepAttemptInfo&, std::optional<timestepping::StepRejectReason>)>;

    explicit RecordingStepController(std::shared_ptr<timestepping::StepController> delegate, Script script = {})
        : delegate_(std::move(delegate)), script_(std::move(script))
    {
        if (!delegate_) throw std::invalid_argument("RecordingStepController: null delegate");
    }

    [[nodiscard]] int maxRetries() const noexcept override { return delegate_->maxRetries(); }
    [[nodiscard]] timestepping::StepDecision onAccepted(const timestepping::StepAttemptInfo& info) override
    {
        return decide(info, std::nullopt);
    }
    [[nodiscard]] timestepping::StepDecision onRejected(const timestepping::StepAttemptInfo& info,
                                                        timestepping::StepRejectReason why) override
    {
        return decide(info, why);
    }

    /// The calls with a rejection reason, in order.
    [[nodiscard]] std::vector<Call> rejections() const { return select(true); }
    /// The acceptance calls, in order.
    [[nodiscard]] std::vector<Call> acceptances() const { return select(false); }

    std::vector<Call> calls{};

private:
    timestepping::StepDecision decide(const timestepping::StepAttemptInfo& info,
                                      std::optional<timestepping::StepRejectReason> why)
    {
        std::optional<timestepping::StepDecision> scripted;
        if (script_) scripted = script_(info, why);
        auto decision = scripted ? *scripted : why ? delegate_->onRejected(info, *why) : delegate_->onAccepted(info);
        calls.push_back({info, why, decision});
        return decision;
    }

    [[nodiscard]] std::vector<Call> select(bool rejected) const
    {
        std::vector<Call> selected;
        for (const auto& call : calls)
            if (call.reason.has_value() == rejected) selected.push_back(call);
        return selected;
    }

    std::shared_ptr<timestepping::StepController> delegate_;
    Script script_;
};

} // namespace svmp::FE::test

#endif // SVMP_FE_TESTS_SUPPORT_RECORDING_STEP_PARTICIPANT_H
