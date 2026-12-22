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
 * before_accept, stage, ready, discarded, commit_ready, accepted, rejected,
 * dt and support (a support installation).  The refusing hooks refuse on request (refuse), and the candidate
 * gate returns a requested rejection reason (reason).  A trace test registers
 * such participants with a StepParticipantList, often with the hook sets of
 * the participants it stands for, and compares the call list.
 *
 * With a detail record attached (detail), every call also appends one line
 * with the words the hook received: the size and clock of the history it was
 * handed (time, dt, attempt end, previous dt, step; whether it is the run's
 * host history, and a digest of its state, on request), the time level of a
 * candidate stage (step and attempt words, start, end, dt, state time and
 * stage fraction), the rejection reason and whether a solve report came with
 * the call; a support installation writes its words and, when the record
 * names the run's host history, that history's words.  Reals are written as
 * the shortest text that reads back to the same bits
 * (LogRecord::shortestReal).  The record keeps every hook call but dt and
 * support in call order, the dt updates, the support installations, the
 * decisions of a RecordingStepController and the outcomes of the traced runs
 * in separate lists, so that a golden of one part does not move when another
 * part does.
 *
 * RecordingStepController records every decision it is asked for, with the
 * attempt and the rejection reason, and returns the decision of an optional
 * per-call script when the script gives one, else the decision of a delegate
 * controller.  withRecorder composes a recorder into a set of callbacks,
 * stepRunOutcome writes the outcome of a run as one line, and expectStepTrace
 * compares a record with its four goldens, each through the line-golden
 * comparison of CapturedLogLines.h (expectSameLines).
 */

#include "FE/Core/LogRecord.h"
#include "FE/Core/WordDigest.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "FE/TimeStepping/StepController.h"
#include "FE/TimeStepping/StepParticipants.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svmp::FE::test {

/// Every TimeLoop hook a recorder records through composition: every hook but the three attempt-support hooks,
/// which only a support provider declares (at most one per composition), and the completed hook, which withRecorder
/// calls itself.
inline constexpr timestepping::StepHook kAllStepHooks =
    timestepping::StepHook::StepStart | timestepping::StepHook::BeforePhysicsSolve |
    timestepping::StepHook::NonlinearDone | timestepping::StepHook::BeforeStepAccept |
    timestepping::StepHook::CandidateStage | timestepping::StepHook::CandidateReady |
    timestepping::StepHook::CandidateDiscarded | timestepping::StepHook::CommitReady |
    timestepping::StepHook::Accepted | timestepping::StepHook::Rejected |
    timestepping::StepHook::DtUpdated | timestepping::StepHook::SupportInstalled;

/// The detail lines of a trace (see the file comment); the caller appends the
/// outcome lines of the traced runs.
struct StepTraceRecord {
    std::vector<std::string> hooks{};      ///< every hook call but dt and support, in call order
    std::vector<std::string> dt_updates{}; ///< every dt call, in call order
    std::vector<std::string> supports{};   ///< every support installation, in call order
    std::vector<std::string> controller{}; ///< every controller decision, in call order
    std::vector<std::string> outcomes{};   ///< reportOutcome or thrownOutcome of each run
    /// When set, each history line also says whether the hook received this
    /// history object, the run's host (host=1), or another one (host=0).
    const timestepping::TimeHistory* host{nullptr};
    /// Also write the digest of the rank-local entries of each history's
    /// current state (the bits of u(), in local order).
    bool state_digest{false};
};

/// Records every call of its declared hooks as "<name>.<hook>"; refuses and
/// rejects on request.
class RecordingStepParticipant final : public timestepping::IStepParticipant {
public:
    RecordingStepParticipant(std::string name, timestepping::StepHook hooks, std::vector<std::string>& calls)
        : name_(std::move(name)), hooks_(hooks), calls_(calls)
    {
    }

    [[nodiscard]] timestepping::StepHook hooks() const noexcept override { return hooks_; }

    void onStepStart(const timestepping::TimeHistory& history) override { record("start", history); }
    bool onBeforePhysicsSolve(timestepping::TimeHistory& history, double solve_time, double dt) override
    {
        record("before_solve", history,
               " solve_time=" + LogRecord::shortestReal(solve_time) + " solve_dt=" + LogRecord::shortestReal(dt));
        return !refuse;
    }
    void onNonlinearDone(const timestepping::TimeHistory& history, const timestepping::NewtonReport& report) override
    {
        record("nonlinear_done", history, reportWords(report));
    }
    bool onBeforeStepAccept(timestepping::TimeHistory& history, const timestepping::NewtonReport& report) override
    {
        record("before_accept", history, reportWords(report));
        return !refuse;
    }
    void onCandidateStage(const timestepping::CandidateStageObservation& observation) override
    {
        calls_.push_back(name_ + ".stage");
        if (!detail) return;
        const auto& level = observation.time_level;
        const auto size = observation.state_vector ? observation.state_vector->size() : GlobalIndex{0};
        detail->hooks.push_back(name_ + ".stage size=" + std::to_string(size) +
                                " step=" + std::to_string(level.prospective_accepted_step) +
                                " attempt=" + std::to_string(level.prospective_attempt) +
                                " start=" + LogRecord::shortestReal(level.step_start_time) +
                                " end=" + LogRecord::shortestReal(level.step_end_time) +
                                " dt=" + LogRecord::shortestReal(level.dt) +
                                " state_time=" + LogRecord::shortestReal(level.state_time) +
                                " fraction=" + LogRecord::shortestReal(level.stage_fraction));
    }
    std::optional<timestepping::StepRejectReason>
    onStepCandidateReady(timestepping::TimeHistory& history, const timestepping::NewtonReport& report) override
    {
        record("ready", history,
               reportWords(report) + " reason=" + (reason ? timestepping::stepRejectReasonName(*reason) : "none"));
        return reason;
    }
    void onStepCandidateDiscarded(timestepping::TimeHistory& history) override { record("discarded", history); }
    void onStepCommitReady(timestepping::TimeHistory& history) override { record("commit_ready", history); }
    void onStepAccepted(timestepping::TimeHistory& history) override { record("accepted", history); }
    void onStepRejected(const timestepping::TimeHistory& history, timestepping::StepRejectReason why,
                        const timestepping::NewtonReport& report) override
    {
        record("rejected", history, " reason=" + timestepping::stepRejectReasonName(why) + reportWords(report));
    }
    void onSupportInstalled(const timestepping::SupportInstallation& installation) override
    {
        calls_.push_back(name_ + ".support");
        if (!detail) return;
        std::string line = name_ + ".support epoch=" + std::to_string(installation.epoch) +
                           " role=" + (installation.role == timestepping::AttemptSupportRole::Stage ? "stage" : "endpoint") +
                           " step=" + std::to_string(installation.step) +
                           " attempt=" + std::to_string(installation.attempt) +
                           " correction=" + std::to_string(installation.correction);
        if (detail->host) line += historyWords(*detail->host);
        detail->supports.push_back(line);
    }
    void onDtUpdated(double old_dt, double new_dt, int step_index, int attempt_index) override
    {
        calls_.push_back(name_ + ".dt");
        if (!detail) return;
        detail->dt_updates.push_back(name_ + ".dt old=" + LogRecord::shortestReal(old_dt) +
                                     " new=" + LogRecord::shortestReal(new_dt) +
                                     " step=" + std::to_string(step_index) +
                                     " attempt=" + std::to_string(attempt_index));
    }
    /// The completed-step hook (TimeLoopCallbacks::on_step_completed), which a
    /// caller installs itself: "<name>.completed" with the history's words,
    /// the resume words and the history's dt history.
    void onStepCompleted(const timestepping::TimeHistory& history, const timestepping::StepResume& resume) override
    {
        std::string words = " next_dt=" + LogRecord::shortestReal(resume.next_dt) +
                            " next_order=" + std::to_string(resume.next_order) +
                            " resume_step=" + std::to_string(resume.step_index) + " dt_history=";
        record("completed", history, words + LogRecord::shortestRealList(history.dtHistory()));
    }

    /// The refusing hooks (before_solve, before_accept) refuse.
    bool refuse{false};
    /// The candidate gate (ready) returns this reason.
    std::optional<timestepping::StepRejectReason> reason{};
    /// When set, every call also appends its detail line here.
    StepTraceRecord* detail{nullptr};

private:
    /// " report=none" for a call without a solve report (the empty report: not
    /// converged, no iteration and no failure message), else whether the solve
    /// converged and its iteration count.
    [[nodiscard]] static std::string reportWords(const timestepping::NewtonReport& report)
    {
        if (!report.converged && report.iterations == 0 && report.failure_message.empty()) return " report=none";
        return std::string(" report=") + (report.converged ? "converged:" : "failed:") +
               std::to_string(report.iterations);
    }

    void record(const char* hook, const timestepping::TimeHistory& history, const std::string& words = {})
    {
        calls_.push_back(name_ + "." + hook);
        if (!detail) return;
        detail->hooks.push_back(name_ + "." + hook + historyWords(history) + words);
    }

    /// " size=... step=..." with the host flag and the state digest on request (see the file comment).
    [[nodiscard]] std::string historyWords(const timestepping::TimeHistory& history) const
    {
        std::string line = " size=" + std::to_string(history.u().size()) +
                           " time=" + LogRecord::shortestReal(history.time()) +
                           " dt=" + LogRecord::shortestReal(history.dt()) +
                           " end=" + LogRecord::shortestReal(history.attemptEndTime()) +
                           " prev=" + LogRecord::shortestReal(history.dtPrev()) +
                           " step=" + std::to_string(history.stepIndex());
        if (detail->host) line += std::string(" host=") + (&history == detail->host ? "1" : "0");
        if (detail->state_digest) {
            WordDigest digest(kBytesStandardAvalanche);
            for (const Real value : history.u().localSpan()) digest.append(std::bit_cast<std::uint64_t>(value));
            std::array<char, 17> hex{};
            std::snprintf(hex.data(), hex.size(), "%016llx", static_cast<unsigned long long>(digest.value()));
            line += std::string(" state=") + hex.data();
        }
        return line;
    }

    std::string name_;
    timestepping::StepHook hooks_;
    std::vector<std::string>& calls_;
};

/// @p base with @p recorder registered before it, and the recorder's
/// completed hook called before the base's on_step_completed.
[[nodiscard]] inline timestepping::TimeLoopCallbacks
withRecorder(timestepping::TimeLoopCallbacks base, std::shared_ptr<RecordingStepParticipant> recorder)
{
    auto completed = std::move(base.on_step_completed);
    timestepping::StepParticipantList participants;
    participants.add(recorder);
    auto callbacks = participants.callbacks(std::move(base));
    callbacks.on_step_completed = [recorder, completed](const timestepping::TimeHistory& history,
                                                        const timestepping::StepResume& resume) {
        recorder->onStepCompleted(history, resume);
        if (completed) completed(history, resume);
    };
    return callbacks;
}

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
    /// When set, every decision also appends its detail line: "controller.accepted"
    /// or "controller.rejected" with the attempt words, the reason and the decision.
    StepTraceRecord* detail{nullptr};

private:
    timestepping::StepDecision decide(const timestepping::StepAttemptInfo& info,
                                      std::optional<timestepping::StepRejectReason> why)
    {
        std::optional<timestepping::StepDecision> scripted;
        if (script_) scripted = script_(info, why);
        auto decision = scripted ? *scripted : why ? delegate_->onRejected(info, *why) : delegate_->onAccepted(info);
        calls.push_back({info, why, decision});
        if (detail) {
            detail->controller.push_back(
                std::string("controller.") + (why ? "rejected" : "accepted") +
                " time=" + LogRecord::shortestReal(info.time) +
                " t_end=" + LogRecord::shortestReal(info.t_end) + " dt=" + LogRecord::shortestReal(info.dt) +
                " prev=" + LogRecord::shortestReal(info.dt_prev) + " attempt=" + std::to_string(info.attempt_index) +
                " converged=" + std::to_string(info.nonlinear_converged) +
                (why ? " reason=" + timestepping::stepRejectReasonName(*why) : std::string()) +
                " -> accept=" + std::to_string(decision.accept) + " retry=" + std::to_string(decision.retry) +
                " next_dt=" + LogRecord::shortestReal(decision.next_dt));
        }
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

/// The outcome line of a run that returned @p report: "report success=<0|1>
/// steps=<n> final_time=<t> message=<text>".
[[nodiscard]] inline std::string reportOutcome(const timestepping::TimeLoopReport& report)
{
    return "report success=" + std::to_string(report.success) + " steps=" + std::to_string(report.steps_taken) +
           " final_time=" + LogRecord::shortestReal(report.final_time) + " message=" + report.message;
}

/// The outcome line of a run that threw @p thrown: "throw <base> what=<text>",
/// with <base> the first of invalid_argument, logic_error, runtime_error and
/// exception that the exception derives from ("throw unknown" otherwise).
[[nodiscard]] inline std::string thrownOutcome(const std::exception_ptr& thrown)
{
    try {
        std::rethrow_exception(thrown);
    } catch (const std::invalid_argument& error) {
        return std::string("throw invalid_argument what=") + error.what();
    } catch (const std::logic_error& error) {
        return std::string("throw logic_error what=") + error.what();
    } catch (const std::runtime_error& error) {
        return std::string("throw runtime_error what=") + error.what();
    } catch (const std::exception& error) {
        return std::string("throw exception what=") + error.what();
    } catch (...) {
        return "throw unknown";
    }
}

/// The outcome line of @p run, a call that returns a TimeLoopReport.
template <class Run>
[[nodiscard]] std::string stepRunOutcome(Run&& run)
{
    try {
        return reportOutcome(run());
    } catch (...) {
        return thrownOutcome(std::current_exception());
    }
}

/// The goldens of a trace: the hook lines followed by the controller lines,
/// the dt updates, the outcome lines of its runs and the support
/// installations (empty for a run without a support provider).
struct StepTraceGolden {
    std::vector<std::string> hooks{};
    std::vector<std::string> dt_updates{};
    std::vector<std::string> outcomes{};
    std::vector<std::string> supports{};
};

/// The goldens named @p name in @p goldens, or empty goldens for a name
/// without an entry (so that its check fails and prints the actual lines).
[[nodiscard]] inline const StepTraceGolden& stepTraceGolden(const std::map<std::string, StepTraceGolden>& goldens,
                                                            const std::string& name)
{
    static const StepTraceGolden none{};
    const auto found = goldens.find(name);
    return found == goldens.end() ? none : found->second;
}

/// Expects @p record to equal the four goldens of @p golden.
inline void expectStepTrace(const StepTraceRecord& record, const StepTraceGolden& golden, const std::string& name)
{
    auto hooks = record.hooks;
    hooks.insert(hooks.end(), record.controller.begin(), record.controller.end());
    expectSameLines(hooks, golden.hooks, name + ": hook golden");
    expectSameLines(record.dt_updates, golden.dt_updates, name + ": dt-update golden");
    expectSameLines(record.outcomes, golden.outcomes, name + ": outcome golden");
    expectSameLines(record.supports, golden.supports, name + ": support golden");
}

} // namespace svmp::FE::test

#endif // SVMP_FE_TESTS_SUPPORT_RECORDING_STEP_PARTICIPANT_H
