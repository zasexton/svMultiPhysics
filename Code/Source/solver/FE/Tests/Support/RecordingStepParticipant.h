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
 *        composed time-loop callbacks.
 *
 * Each call of a hook the participant declares appends "<name>.<hook>" to a
 * shared call list, with <hook> one of start, before_solve, nonlinear_done,
 * before_accept, stage, ready, discarded, commit_ready, accepted, rejected
 * and dt.  The refusing hooks refuse on request (refuse), and the candidate
 * gate returns a requested rejection reason (reason).  A trace test registers
 * such participants with a StepParticipantList, often with the hook sets of
 * the participants it stands for, and compares the call list.
 */

#include "FE/TimeStepping/StepParticipants.h"

#include <optional>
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

} // namespace svmp::FE::test

#endif // SVMP_FE_TESTS_SUPPORT_RECORDING_STEP_PARTICIPANT_H
