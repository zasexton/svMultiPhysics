/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Systems/FESystemHandle.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/StepContext.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "Tests/Support/RecordingStepParticipant.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ts = svmp::FE::timestepping;

/// Records every hook call as "<name>.<hook>" and refuses on request
/// (shared test support).
using RecordingParticipant = svmp::FE::test::RecordingStepParticipant;

constexpr ts::StepHook kAllHooks = svmp::FE::test::kAllStepHooks;

using Calls = std::vector<std::string>;

} // namespace

TEST(StepParticipants, HooksRunBeforeAndAfterTheBaseInRegistrationOrder)
{
    Calls calls;
    ts::StepParticipantList list;
    list.add(std::make_shared<RecordingParticipant>("a", kAllHooks, calls));
    list.add(std::make_shared<RecordingParticipant>("c", kAllHooks, calls),
             ts::StepParticipantOrder::AfterBase);
    list.add(std::make_shared<RecordingParticipant>("b", kAllHooks, calls));
    ASSERT_EQ(list.size(), 3u);

    ts::TimeLoopCallbacks base;
    base.on_step_start = [&](const ts::TimeHistory&) { calls.push_back("base.start"); };
    base.on_step_accepted = [&](ts::TimeHistory&) { calls.push_back("base.accepted"); };
    base.on_candidate_stage = [&](const ts::CandidateStageObservation&) {
        calls.push_back("base.stage");
    };
    const auto composed = list.callbacks(base);

    ts::TimeHistory history;
    composed.on_step_start(history);
    EXPECT_EQ(calls, (Calls{"a.start", "b.start", "base.start", "c.start"}));

    calls.clear();
    composed.on_candidate_stage(ts::CandidateStageObservation{});
    EXPECT_EQ(calls, (Calls{"a.stage", "b.stage", "base.stage", "c.stage"}));

    calls.clear();
    composed.on_step_accepted(history);
    EXPECT_EQ(calls, (Calls{"a.accepted", "b.accepted", "base.accepted", "c.accepted"}));

    calls.clear();
    composed.on_dt_updated(1.0, 0.5, 3, 1);
    EXPECT_EQ(calls, (Calls{"a.dt", "b.dt", "c.dt"}));
}

TEST(StepParticipants, DiscardAndRejectionUnwindInReverseOrder)
{
    Calls calls;
    ts::StepParticipantList list;
    list.add(std::make_shared<RecordingParticipant>("a", kAllHooks, calls));
    list.add(std::make_shared<RecordingParticipant>("b", kAllHooks, calls));
    list.add(std::make_shared<RecordingParticipant>("c", kAllHooks, calls),
             ts::StepParticipantOrder::AfterBase);
    list.add(std::make_shared<RecordingParticipant>("d", kAllHooks, calls),
             ts::StepParticipantOrder::AfterBase);

    ts::TimeLoopCallbacks base;
    base.on_step_candidate_discarded = [&](ts::TimeHistory&) { calls.push_back("base.discarded"); };
    base.on_step_rejected = [&](const ts::TimeHistory&, ts::StepRejectReason,
                                const ts::NewtonReport&) { calls.push_back("base.rejected"); };
    const auto composed = list.callbacks(base);

    ts::TimeHistory history;
    composed.on_step_candidate_discarded(history);
    EXPECT_EQ(calls, (Calls{"d.discarded", "c.discarded", "base.discarded", "b.discarded",
                            "a.discarded"}));

    calls.clear();
    composed.on_step_rejected(history, ts::StepRejectReason::ErrorTooLarge, ts::NewtonReport{});
    EXPECT_EQ(calls, (Calls{"d.rejected", "c.rejected", "base.rejected", "b.rejected",
                            "a.rejected"}));
}

TEST(StepParticipants, ComposedHookExistsOnlyWhenTheBaseOrAParticipantHasIt)
{
    Calls calls;
    ts::TimeLoopCallbacks base;
    base.on_step_start = [&](const ts::TimeHistory&) { calls.push_back("base.start"); };

    // No participants: the callbacks are the base callbacks.
    {
        const auto composed = ts::StepParticipantList{}.callbacks(base);
        EXPECT_TRUE(static_cast<bool>(composed.on_step_start));
        EXPECT_FALSE(static_cast<bool>(composed.on_candidate_stage));
        EXPECT_FALSE(static_cast<bool>(composed.on_before_step_accept));
        EXPECT_FALSE(static_cast<bool>(composed.on_step_candidate_ready));
        EXPECT_FALSE(static_cast<bool>(composed.on_step_rejected));
    }

    // A participant installs only the hooks it declares.
    ts::StepParticipantList list;
    list.add(std::make_shared<RecordingParticipant>("a", ts::StepHook::CandidateStage, calls));
    const auto composed = list.callbacks(base);
    EXPECT_TRUE(static_cast<bool>(composed.on_candidate_stage));
    EXPECT_TRUE(static_cast<bool>(composed.on_step_start));
    EXPECT_FALSE(static_cast<bool>(composed.on_step_accepted));
    EXPECT_FALSE(static_cast<bool>(composed.on_step_candidate_discarded));
    EXPECT_FALSE(static_cast<bool>(composed.on_dt_updated));

    // Undeclared hooks of a participant are never called.
    ts::TimeHistory history;
    composed.on_step_start(history);
    EXPECT_EQ(calls, (Calls{"base.start"}));
    calls.clear();
    composed.on_candidate_stage(ts::CandidateStageObservation{});
    EXPECT_EQ(calls, (Calls{"a.stage"}));

    EXPECT_FALSE(static_cast<bool>(ts::StepParticipantList{}.callbacks().on_step_start));
}

TEST(StepParticipants, RefusingHooksStopAtTheFirstRefusal)
{
    Calls calls;
    auto a = std::make_shared<RecordingParticipant>("a", kAllHooks, calls);
    auto b = std::make_shared<RecordingParticipant>("b", kAllHooks, calls);
    ts::StepParticipantList list;
    list.add(a);
    list.add(b, ts::StepParticipantOrder::AfterBase);

    ts::TimeLoopCallbacks base;
    bool base_accepts = true;
    base.on_before_physics_solve = [&](ts::TimeHistory&, double, double) {
        calls.push_back("base.before_solve");
        return base_accepts;
    };
    base.on_step_candidate_ready = [&](ts::TimeHistory&, const ts::NewtonReport&)
        -> std::optional<ts::StepRejectReason> {
        calls.push_back("base.ready");
        return std::nullopt;
    };
    const auto composed = list.callbacks(base);
    ts::TimeHistory history;
    const ts::NewtonReport report{};

    EXPECT_TRUE(composed.on_before_physics_solve(history, 1.0, 0.1));
    EXPECT_EQ(calls, (Calls{"a.before_solve", "base.before_solve", "b.before_solve"}));

    calls.clear();
    a->refuse = true;
    EXPECT_FALSE(composed.on_before_physics_solve(history, 1.0, 0.1));
    EXPECT_EQ(calls, (Calls{"a.before_solve"}));

    calls.clear();
    a->refuse = false;
    base_accepts = false;
    EXPECT_FALSE(composed.on_before_physics_solve(history, 1.0, 0.1));
    EXPECT_EQ(calls, (Calls{"a.before_solve", "base.before_solve"}));

    // on_before_step_accept has no base hook here: the participants alone decide.
    calls.clear();
    b->refuse = true;
    EXPECT_FALSE(composed.on_before_step_accept(history, report));
    EXPECT_EQ(calls, (Calls{"a.before_accept", "b.before_accept"}));

    calls.clear();
    b->reason = ts::StepRejectReason::CutTopologyChanged;
    const auto reason = composed.on_step_candidate_ready(history, report);
    ASSERT_TRUE(reason.has_value());
    EXPECT_EQ(*reason, ts::StepRejectReason::CutTopologyChanged);
    EXPECT_EQ(calls, (Calls{"a.ready", "base.ready", "b.ready"}));

    calls.clear();
    a->reason = ts::StepRejectReason::ErrorTooLarge;
    const auto first = composed.on_step_candidate_ready(history, report);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(*first, ts::StepRejectReason::ErrorTooLarge);
    EXPECT_EQ(calls, (Calls{"a.ready"}));
}

TEST(StepParticipants, ComposedCallbacksKeepTheirParticipantsAlive)
{
    Calls calls;
    std::weak_ptr<RecordingParticipant> observer;
    ts::TimeLoopCallbacks composed;
    {
        auto participant =
            std::make_shared<RecordingParticipant>("a", ts::StepHook::Accepted, calls);
        observer = participant;
        ts::StepParticipantList list;
        list.add(std::move(participant));
        composed = list.callbacks();
    }
    ASSERT_FALSE(observer.expired());
    ts::TimeHistory history;
    composed.on_step_accepted(history);
    EXPECT_EQ(calls, (Calls{"a.accepted"}));
    composed = {};
    EXPECT_TRUE(observer.expired());
}

TEST(StepParticipants, ExceptionsPropagateAndStopLaterHooks)
{
    Calls calls;
    class Throwing final : public ts::IStepParticipant {
    public:
        [[nodiscard]] ts::StepHook hooks() const noexcept override
        {
            return ts::StepHook::StepStart;
        }
        void onStepStart(const ts::TimeHistory&) override
        {
            throw std::runtime_error("participant failure");
        }
    };
    ts::StepParticipantList list;
    list.add(std::make_shared<Throwing>());
    list.add(std::make_shared<RecordingParticipant>("b", ts::StepHook::StepStart, calls));
    ts::TimeLoopCallbacks base;
    base.on_step_start = [&](const ts::TimeHistory&) { calls.push_back("base.start"); };
    const auto composed = list.callbacks(base);
    ts::TimeHistory history;
    EXPECT_THROW(composed.on_step_start(history), std::runtime_error);
    EXPECT_TRUE(calls.empty());
}

TEST(StepParticipants, NullParticipantIsRejected)
{
    ts::StepParticipantList list;
    EXPECT_THROW(list.add(nullptr), std::invalid_argument);
    EXPECT_TRUE(list.empty());
}

namespace {

/// Holds the run pointers the way a host's simulation components do.
struct HostComponents {
    std::unique_ptr<svmp::FE::systems::FESystem> fe_system{};
    std::unique_ptr<ts::TimeHistory> time_history{};
    std::unique_ptr<svmp::FE::backends::BackendFactory> backend{};
};

const std::unique_ptr<svmp::FE::systems::FESystem>& systemOf(
    const svmp::FE::systems::FESystemHandle& handle)
{
    return handle.fe_system;
}

} // namespace

// The layered readiness of a candidate-stage observation: the state part (a
// step after the start, a valid attempt, a state vector of the expected size
// and the mesh stamp) and the full predicate, which adds a rate vector of the
// same size that is not the state vector.  The step and attempt are the
// level's words, which the time loop issues as static_cast<std::uint64_t> of
// its int counters: a negative attempt is a word above the int range.
TEST(StepParticipants, CandidateStageReadinessIsLayered)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    auto factory = svmp::FE::timestepping::test::createTestFactory();
    ASSERT_NE(factory, nullptr);
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto shorter = factory->createVector(3);
    ts::CandidateStageObservation ready;
    ready.time_level.prospective_accepted_step = 2u;
    ready.time_level.prospective_attempt = 0u;
    ready.state_vector = state.get();
    ready.rate_vector = rate.get();
    ready.time_level.expected_stage_geometry = ts::CandidateStageMeshRevision{};
    struct Row {
        const char* name;
        ts::CandidateStageObservation observation;
        bool state_ready;
        bool ready;
    };
    std::vector<Row> rows{{"ready", ready, true, true}};
    const auto with = [&](const char* name, auto&& edit, bool state_ready, bool full) {
        auto observation = ready;
        edit(observation);
        rows.push_back({name, observation, state_ready, full});
    };
    constexpr auto int_limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    with("step 0", [](auto& o) { o.time_level.prospective_accepted_step = 0u; }, false, false);
    with("step at the int limit", [&](auto& o) { o.time_level.prospective_accepted_step = int_limit; }, true, true);
    with("step beyond the int limit",
         [&](auto& o) { o.time_level.prospective_accepted_step = int_limit + 1u; }, false, false);
    with("attempt -1", [](auto& o) { o.time_level.prospective_attempt = static_cast<std::uint64_t>(-1); }, false,
         false);
    with("attempt at the int limit", [&](auto& o) { o.time_level.prospective_attempt = int_limit; }, true, true);
    with("attempt beyond the int limit", [&](auto& o) { o.time_level.prospective_attempt = int_limit + 1u; }, false,
         false);
    with("no state vector", [](auto& o) { o.state_vector = nullptr; }, false, false);
    with("short state vector", [&](auto& o) { o.state_vector = shorter.get(); }, false, false);
    with("no mesh stamp", [](auto& o) { o.time_level.expected_stage_geometry.reset(); }, false, false);
    with("no rate vector", [](auto& o) { o.rate_vector = nullptr; }, true, false);
    with("short rate vector", [&](auto& o) { o.rate_vector = shorter.get(); }, true, false);
    with("rate vector is the state vector", [](auto& o) { o.rate_vector = o.state_vector; }, true, false);
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(ts::candidateStageStateReady(row.observation, 4), row.state_ready);
        EXPECT_EQ(ts::candidateStageObservationReady(row.observation, 4), row.ready);
    }
    EXPECT_FALSE(ts::candidateStageStateReady(ready, 3));
}

TEST(StepContext, RunComponentsAndSystemHandleReferToTheHostPointers)
{
    HostComponents host;
    const ts::RunComponents run(host);
    EXPECT_EQ(&run.fe_system, &host.fe_system);
    EXPECT_EQ(&run.time_history, &host.time_history);
    EXPECT_EQ(&run.backend, &host.backend);
    EXPECT_EQ(&systemOf(host), &host.fe_system);
    EXPECT_EQ(&systemOf(run), &host.fe_system);
}

TEST(StepController, RejectReasonNamesAreTheEnumeratorNames)
{
    EXPECT_EQ(ts::stepRejectReasonName(ts::StepRejectReason::NonlinearSolveFailed),
              "NonlinearSolveFailed");
    EXPECT_EQ(ts::stepRejectReasonName(ts::StepRejectReason::ErrorTooLarge), "ErrorTooLarge");
    EXPECT_EQ(ts::stepRejectReasonName(ts::StepRejectReason::CutTopologyChanged),
              "CutTopologyChanged");
    EXPECT_EQ(ts::stepRejectReasonName(ts::StepRejectReason::LinearSolveFailed),
              "LinearSolveFailed");
    EXPECT_EQ(ts::stepRejectReasonName(static_cast<ts::StepRejectReason>(7)), "7");
}
