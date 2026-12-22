/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Core/LogRecord.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/Forms.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FESystemHandle.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/SystemCollectives.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/StepContext.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Tests/Support/RecordingStepParticipant.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <cmath>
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

// The issued-level readiness: the full readiness, then the level carries the
// run's capability row, that row hands every attempt to the candidate-stage
// hook, the level holds integrator parameters exactly when the row requires
// exact capture, and the level is of temporal order one.  Each integrator's
// own level in its own run is ready exactly when its row is observed, and
// each row of failures below breaks one term only.
TEST(StepParticipants, CandidateStageIssuedLevelReadinessFollowsTheRunsRow)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    namespace tt = svmp::FE::timestepping::test;
    using svmp::FE::systems::OperatorStageCapabilities;
    using svmp::FE::systems::OperatorStageMeasurementMetadata;
    auto factory = tt::createTestFactory();
    ASSERT_NE(factory, nullptr);
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto observed = [&](OperatorStageMeasurementMetadata level) {
        return tt::issuedObservation(std::move(level), {}, state.get(), rate.get());
    };
    static_assert(noexcept(ts::candidateStageIssuedLevelReady(std::declval<const ts::CandidateStageObservation&>(),
                                                              4, std::declval<const OperatorStageCapabilities&>())));

    // Every integrator's own level, in its own run.
    std::size_t observed_rows = 0u;
    for (const auto scheme : tt::kSchemeKinds) {
        const auto row = tt::issuedRow(scheme);
        SCOPED_TRACE(std::string(row.record_name));
        const auto observation = observed(row.capabilities.exact_capture_required ? tt::issuedParameterLevel(0.5)
                                                                                  : tt::issuedEndpointLevel(scheme));
        EXPECT_EQ(ts::candidateStageIssuedLevelReady(observation, 4, row.capabilities),
                  row.capabilities.observation_available);
        EXPECT_FALSE(ts::candidateStageIssuedLevelReady(observation, 3, row.capabilities));
        observed_rows += row.capabilities.observation_available ? 1u : 0u;
    }
    EXPECT_GT(observed_rows, 0u);
    EXPECT_LT(observed_rows, tt::kSchemeKinds.size());

    const auto endpoint_run = tt::issuedRow(ts::SchemeKind::BackwardEuler).capabilities;
    const auto observed_only_run = tt::issuedRow(ts::SchemeKind::DG0).capabilities;
    const auto parameter_run = tt::issuedRow(ts::SchemeKind::GeneralizedAlpha).capabilities;
    const auto endpoint = observed(tt::issuedEndpointLevel(ts::SchemeKind::BackwardEuler));
    const auto observed_only = observed(tt::issuedEndpointLevel(ts::SchemeKind::DG0));
    const auto parameters = observed(tt::issuedParameterLevel(0.5));
    struct Row {
        const char* name;
        ts::CandidateStageObservation observation;
        OperatorStageCapabilities run;
        bool ready;
    };
    std::vector<Row> rows{
        {"an endpoint level in its run", endpoint, endpoint_run, true},
        {"an observed-only level in its run", observed_only, observed_only_run, true},
        {"a parameter level in its run", parameters, parameter_run, true},
        {"an observed-only level in an endpoint run", observed_only, endpoint_run, false},
        {"an endpoint level in an observed-only run", endpoint, observed_only_run, false},
        {"an endpoint level in a parameter run", endpoint, parameter_run, false},
        {"a parameter level in an endpoint run", parameters, endpoint_run, false},
    };
    const auto with = [&](const char* name, const ts::CandidateStageObservation& base,
                          const OperatorStageCapabilities& run, auto&& edit) {
        auto observation = base;
        edit(observation);
        rows.push_back({name, std::move(observation), run, false});
    };
    with("the rate vector is the state vector", endpoint, endpoint_run,
         [](auto& o) { o.rate_vector = o.state_vector; });
    with("no mesh stamp", parameters, parameter_run, [](auto& o) { o.time_level.expected_stage_geometry.reset(); });
    auto unobserved_run = endpoint_run;
    unobserved_run.observation_available = false;
    with("a row that hands no attempt to the hook, in its run", endpoint, unobserved_run,
         [&](auto& o) { o.time_level.capabilities = unobserved_run; });
    with("exact capture without parameters", parameters, parameter_run,
         [](auto& o) { o.time_level.integrator_parameters.clear(); });
    with("parameters without exact capture", endpoint, endpoint_run,
         [&](auto& o) { o.time_level.integrator_parameters = parameters.time_level.integrator_parameters; });
    // A level of a system of another temporal order carries the row its integrator answers for that order, in a
    // run whose row is the same.
    const auto second_order_run = tt::issuedRow(ts::SchemeKind::DG0, 2).capabilities;
    const auto stationary_run = tt::issuedRow(ts::SchemeKind::GeneralizedAlpha, 0).capabilities;
    with("temporal order two", observed_only, second_order_run, [&](auto& o) {
        o.time_level.temporal_order = 2;
        o.time_level.capabilities = second_order_run;
    });
    with("temporal order zero", parameters, stationary_run, [&](auto& o) {
        o.time_level.temporal_order = 0;
        o.time_level.capabilities = stationary_run;
    });
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(ts::candidateStageIssuedLevelReady(row.observation, 4, row.run), row.ready);
    }
}

// The certified level is the issued level with the two revisions a
// participant certifies; every other member keeps its value and its bits.
TEST(StepParticipants, CertifiedStageLevelSetsOnlyTheTwoRevisions)
{
    namespace tt = svmp::FE::timestepping::test;
    ts::CandidateStageMeshRevision stamp;
    stamp.geometry_revision = 3u;
    stamp.coordinate_configuration_key = 5u;
    const std::vector<svmp::FE::FieldId> fields{0, 2};
    auto parameters = tt::issuedParameterLevel(0.5, {.step = 4u, .attempt = 2u, .start = 0.3, .end = 0.35, .dt = 0.05});
    parameters.rate_stencil = svmp::FE::assembly::TimeDerivativeStencil{.order = 1, .a = {30.0, -30.0}};
    for (const auto& level : {tt::issuedEndpointLevel(ts::SchemeKind::BackwardEuler), parameters}) {
        SCOPED_TRACE(level.scheme_name);
        auto observation = tt::issuedObservation(level, fields, nullptr, nullptr, stamp);
        observation.time_level.state_revision = 7u;
        observation.time_level.rate_revision = 8u;
        const auto certified = ts::certifiedStageLevel(observation, 0x5151u, 0x5252u);
        auto expected = observation.time_level;
        expected.state_revision = 0x5151u;
        expected.rate_revision = 0x5252u;
        EXPECT_EQ(certified, expected);
        EXPECT_EQ(tt::realWords(certified), tt::realWords(observation.time_level));
        EXPECT_EQ(certified.state_revision, 0x5151u);
        EXPECT_EQ(certified.rate_revision, 0x5252u);
        EXPECT_EQ(observation.time_level.state_revision, 7u);
        EXPECT_EQ(observation.time_level.rate_revision, 8u);
    }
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

namespace {

// Distinct texts for every refusal and phase of the attempt-stage
// participant and of its slices.
constexpr ts::AttemptStageTexts kCaptureTexts{
    .not_one_shot = "not one-shot",
    .incomplete_level = "incomplete level",
    .inconsistent_level = "inconsistent level",
    .stale_stamp = "stale stamp",
    .other_attempt = "other attempt",
    .capture_phase = "capture_phase",
    .unavailable = "unavailable",
    .storage_phase = "storage_phase",
    .survived_attempt = "survived attempt",
    .unexpected_capture = "unexpected capture",
    .stale_capture = "stale capture",
    .missing_capture = "missing capture",
    .stale_provenance = "stale provenance",
    .level_unavailable = "level unavailable",
    .level_differs = "level differs",
    .state_sizes = "state sizes",
    .capture_presence = "capture presence",
    .stale_level_capture = "stale level capture",
    .capture_presence_differs = "capture presence differs",
    .unconsumed_capture = "unconsumed capture",
};

constexpr svmp::FE::systems::FieldSliceTexts kCaptureSliceTexts{
    .state_layout = "slice state layout",
    .no_fields = "slice no fields",
    .invalid_field = "slice invalid field",
    .slice_outside_state = "slice outside state",
    .slices_overlap = "slices overlap",
    .layout_phase = "slice_layout_phase",
    .layout_differs = "slice layout differs",
    .layout_digest_differs = "slice layout digest differs",
    .unordered_rows = "slice unordered rows",
    .no_read_view = "slice no read view",
    .read_preparation_phase = "slice_read_preparation_phase",
    .read_phase = "slice_read_phase",
    .row_outside_chunk = "slice row outside chunk",
    .capture_requires_mpi = "slice capture requires MPI",
    .one_owner = "slice one owner",
    .non_finite = "slice non-finite",
    .state_size_differs = "slice state size differs",
    .stale_coverage = "slice stale coverage",
    .stale_layout = "slice stale layout",
    .metadata_differs = "slice metadata differs",
    .values_differ = "slice values differ",
    .consensus_requires_mpi = "slice consensus requires MPI",
    .digest_differs = "slice digest differs",
};

using ts::test::bits;
using ts::test::thrownText;

// The clock of an attempt from start to end with the step length dt.
ts::TimeHistory attemptHistory(double start, double dt, double end, int step_index)
{
    ts::TimeHistory history;
    history.setTime(start);
    history.setAttemptInterval(dt, end);
    history.setStepIndex(step_index);
    return history;
}

// One scalar field (4 DOFs) on one quadrilateral that tracks the revisions
// 11, 12, 13 and 0 (a tensor-product mesh).
struct QuadScalarSystem {
    std::shared_ptr<svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh> mesh;
    std::unique_ptr<svmp::FE::systems::FESystem> system;
    svmp::FE::FieldId field{};
};

QuadScalarSystem quadScalarSystem()
{
    QuadScalarSystem out;
    out.mesh = std::make_shared<svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh>();
    out.mesh->enableRevisionTracking();
    out.system = std::make_unique<svmp::FE::systems::FESystem>(out.mesh);
    const auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    out.field = out.system->addField(svmp::FE::systems::FieldSpec{.name = "s", .space = space, .components = 1});
    ts::test::addFirstOrderOperator(*out.system, out.field, space);
    out.system->setup();
    return out;
}

} // namespace

// An armed attempt-stage participant takes the candidate-stage hook and
// captures the issued level of the current attempt once, with its stamp, the
// boundary fingerprint and the slices of its fields bit for bit.  It refuses a
// second capture of the attempt and an attempt that begins with a capture
// pending (after counting it), and its host clears it; a new step restarts the
// count.  A participant that is not armed takes no hook and counts nothing.
// In a participant list it runs in its registration slot.
TEST(StepParticipants, AttemptStageParticipantTakesTheIssuedStageOfTheAttemptOnce)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    auto& participant = *run.participant;
    EXPECT_EQ(participant.hooks(), ts::StepHook::CandidateStage);
    EXPECT_TRUE(participant.armed());
    EXPECT_EQ(participant.attemptIndex(), -1);

    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const std::vector<svmp::FE::Real> values{0.25, -0.0, 1.5, -3.0};
    ts::test::setVectorByDof(*state, values);
    const auto observation = ts::test::issuedObservation(
        ts::test::issuedParameterLevel(0.5, {.step = 1u, .attempt = 1u, .start = 0.0, .end = 0.1, .dt = 0.1}), {},
        state.get(), rate.get());
    auto history = attemptHistory(0.0, 0.1, 0.1, 0);
    EXPECT_EQ(thrownText([&] { participant.onCandidateStage(observation); }), "other attempt") << "no attempt began";
    participant.beginAttempt(history);
    EXPECT_EQ(participant.attemptIndex(), 0);
    EXPECT_EQ(thrownText([&] { participant.onCandidateStage(observation); }), "other attempt");
    EXPECT_FALSE(participant.pendingCapture().has_value());
    participant.beginAttempt(history);
    EXPECT_EQ(participant.attemptIndex(), 1);
    participant.onCandidateStage(observation);
    ASSERT_TRUE(participant.pendingCapture().has_value());
    const auto& captured = *participant.pendingCapture();
    EXPECT_EQ(captured.time_level, observation.time_level);
    EXPECT_EQ(captured.stamp, *observation.time_level.expected_stage_geometry);
    EXPECT_EQ(captured.boundary_fingerprint, 1u);
    EXPECT_EQ(captured.slices.full_state_size, 4);
    ASSERT_EQ(captured.slices.slices.size(), 1u);
    EXPECT_EQ(captured.slices.slices[0].field, run.field);
    EXPECT_EQ(bits(captured.slices.slices[0].values), bits(values));

    EXPECT_EQ(thrownText([&] { participant.onCandidateStage(observation); }), "not one-shot");
    EXPECT_EQ(thrownText([&] { participant.beginAttempt(history); }), "survived attempt");
    EXPECT_EQ(participant.attemptIndex(), 2);
    participant.clearPendingCapture();
    EXPECT_FALSE(participant.pendingCapture().has_value());
    participant.beginAttempt(history);
    EXPECT_EQ(participant.attemptIndex(), 3);
    history.setStepIndex(1);
    participant.beginAttempt(history);
    EXPECT_EQ(participant.attemptIndex(), 0);

    ts::AttemptStageParticipant idle({.system = run.system.get(),
                                      .state_size = 4,
                                      .captured_fields = {run.field},
                                      .identity_factor = 512.0,
                                      .texts = kCaptureTexts,
                                      .slice_texts = kCaptureSliceTexts});
    EXPECT_EQ(idle.hooks(), ts::StepHook::None);
    EXPECT_FALSE(idle.armed());
    idle.beginAttempt(history);
    EXPECT_EQ(idle.attemptIndex(), -1);

    // Registered between two recording participants, an armed participant
    // takes the composed candidate-stage hook in its slot: its refusal stops
    // the later participant, and its snapshot is taken after the earlier one.
    auto listed = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    std::vector<std::string> calls;
    ts::StepParticipantList list;
    list.add(std::make_shared<RecordingParticipant>("before", ts::StepHook::CandidateStage, calls));
    list.add(listed.participant);
    list.add(std::make_shared<RecordingParticipant>("after", ts::StepHook::CandidateStage, calls));
    const auto composed = list.callbacks();
    EXPECT_EQ(thrownText([&] { composed.on_candidate_stage(observation); }), "other attempt");
    EXPECT_EQ(calls, (std::vector<std::string>{"before.stage"}));
    EXPECT_FALSE(listed.participant->pendingCapture().has_value());
    const auto listed_history = attemptHistory(0.0, 0.1, 0.1, 0);
    listed.participant->beginAttempt(listed_history);
    listed.participant->beginAttempt(listed_history);
    composed.on_candidate_stage(observation);
    EXPECT_EQ(calls, (std::vector<std::string>{"before.stage", "before.stage", "after.stage"}));
    ASSERT_TRUE(listed.participant->pendingCapture().has_value());
    EXPECT_EQ(bits(listed.participant->pendingCapture()->slices.slices[0].values), bits(values));
}

// The capture refuses with its texts, before anything is captured, a level
// that is not a complete level of the run's row (another row's level, a level
// of a system of another temporal order, which carries that order's row, an
// observation without a rate vector), a level whose times or parameters
// disagree, a stamp whose base words are not the live mesh's, and a level of
// another attempt; the field-layout and label revisions may advance.  A run
// whose row observes every attempt at its end (backward Euler) captures the
// endpoint level it issued through the same checks.  On a tetrahedron and on
// a quadrilateral.
TEST(StepParticipants, AttemptStageParticipantRefusesEachLevelWithItsText)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto quad = quadScalarSystem();
    const auto quad_stamp = svmp::FE::systems::record_support::captureOperatorStageGeometry(quad.system->meshAccess());
    const ts::CandidateStageMeshRevision tetra_stamp{.geometry_revision = 11u, .topology_revision = 12u};
    auto tetra = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts, tetra_stamp);
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const ts::test::IssuedAttempt attempt{.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1};
    for (const bool on_quad : {false, true}) {
        SCOPED_TRACE(on_quad ? "quadrilateral" : "tetrahedron");
        const auto& stamp = on_quad ? quad_stamp : tetra_stamp;
        const auto make = [&](ts::SchemeKind scheme) {
            return ts::AttemptStageParticipant(ts::test::declaredStageContext(
                {.system = on_quad ? quad.system.get() : tetra.system.get(),
                 .state_size = 4,
                 .captured_fields = {on_quad ? quad.field : tetra.field},
                 .boundary_fingerprint = [](const svmp::FE::assembly::IMeshAccess&) { return std::uint64_t{9u}; },
                 .identity_factor = 512.0,
                 .texts = kCaptureTexts,
                 .slice_texts = kCaptureSliceTexts},
                scheme));
        };
        const auto capture = [&](ts::CandidateStageObservation observation,
                                 ts::SchemeKind scheme = ts::SchemeKind::GeneralizedAlpha) {
            auto participant = make(scheme);
            participant.beginAttempt(attemptHistory(0.2, 0.1, 0.3, 1));
            const auto text = thrownText([&] { participant.onCandidateStage(observation); });
            EXPECT_EQ(participant.pendingCapture().has_value(), text == "none");
            return text;
        };
        const auto observe = [&](svmp::FE::systems::OperatorStageMeasurementMetadata level) {
            return ts::test::issuedObservation(std::move(level), {}, state.get(), rate.get(), stamp);
        };
        const auto ready = observe(ts::test::issuedParameterLevel(0.5, attempt));
        EXPECT_EQ(capture(ready), "none");
        auto generated = ready;
        generated.time_level.expected_stage_geometry->field_layout_revision += 1u;
        generated.time_level.expected_stage_geometry->label_revision += 1u;
        EXPECT_EQ(capture(generated), "none") << "generated revisions advanced";

        EXPECT_EQ(capture(observe(ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt))),
                  "incomplete level");
        auto second_order = ready;
        second_order.time_level.temporal_order = 2;
        second_order.time_level.capabilities = ts::test::issuedRow(ts::SchemeKind::GeneralizedAlpha, 2).capabilities;
        EXPECT_EQ(capture(second_order), "incomplete level");
        auto no_rate = ready;
        no_rate.rate_vector = nullptr;
        EXPECT_EQ(capture(no_rate), "incomplete level");
        auto moved_time = ready;
        moved_time.time_level.state_time += 1.0e-3;
        EXPECT_EQ(capture(moved_time), "inconsistent level");
        auto other_geometry = ready;
        other_geometry.time_level.expected_stage_geometry->geometry_revision += 1u;
        EXPECT_EQ(capture(other_geometry), "stale stamp");
        EXPECT_EQ(capture(observe(ts::test::issuedParameterLevel(
                      0.5, {.step = 2u, .attempt = 1u, .start = 0.2, .end = 0.3, .dt = 0.1}))),
                  "other attempt");

        const auto endpoint_run = ts::SchemeKind::BackwardEuler;
        const auto endpoint = observe(ts::test::issuedEndpointLevel(endpoint_run, attempt));
        EXPECT_EQ(capture(endpoint, endpoint_run), "none");
        EXPECT_EQ(capture(ready, endpoint_run), "incomplete level") << "another row's level";
        EXPECT_EQ(capture(observe(ts::test::issuedEndpointLevel(ts::SchemeKind::DG0, attempt)), endpoint_run),
                  "incomplete level")
            << "another row's endpoint level";
        auto endpoint_second_order = endpoint;
        endpoint_second_order.time_level.temporal_order = 2;
        endpoint_second_order.time_level.capabilities = ts::test::issuedRow(endpoint_run, 2).capabilities;
        EXPECT_EQ(capture(endpoint_second_order, endpoint_run), "incomplete level");
        auto endpoint_moved_time = endpoint;
        endpoint_moved_time.time_level.state_time -= 1.0e-3;
        EXPECT_EQ(capture(endpoint_moved_time, endpoint_run), "inconsistent level") << "a state time before the end";
        auto endpoint_moved_end = endpoint;
        endpoint_moved_end.time_level.step_end_time += 1.0e-3;
        endpoint_moved_end.time_level.state_time = endpoint_moved_end.time_level.step_end_time;
        endpoint_moved_end.time_level.rate_time = endpoint_moved_end.time_level.step_end_time;
        EXPECT_EQ(capture(endpoint_moved_end, endpoint_run), "inconsistent level");
        auto endpoint_other_geometry = endpoint;
        endpoint_other_geometry.time_level.expected_stage_geometry->geometry_revision += 1u;
        EXPECT_EQ(capture(endpoint_other_geometry, endpoint_run), "stale stamp");
        EXPECT_EQ(capture(observe(ts::test::issuedEndpointLevel(
                              endpoint_run, {.step = 2u, .attempt = 1u, .start = 0.2, .end = 0.3, .dt = 0.1})),
                          endpoint_run),
                  "other attempt");
    }
}

// The time level of an attempt for every status of resolveAttemptTimeLevel:
// the endpoint level of an endpoint integrator without a capture, refused
// with a capture; the captured level of an exact-capture integrator for its
// own attempt, refused for another attempt or without a capture.
TEST(StepParticipants, AttemptStageParticipantResolvesTheAttemptLevelOrRefusesWithItsText)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto level =
        ts::test::issuedParameterLevel(0.5, {.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1});
    const auto history = attemptHistory(0.2, 0.1, 0.3, 1);
    const auto endpoint_row = ts::test::issuedRow(ts::SchemeKind::BackwardEuler);
    const auto exact_row = ts::test::issuedRow(ts::SchemeKind::GeneralizedAlpha);
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    const auto& participant = *run.participant;
    const auto resolve = [&](const ts::test::IssuedRow& row, int attempt) {
        return thrownText([&] { (void)participant.attemptTimeLevel(row.capabilities, row.record_name, 1, history,
                                                                   attempt); });
    };
    EXPECT_EQ(participant.attemptTimeLevel(endpoint_row.capabilities, endpoint_row.record_name, 1, history, 0),
              ts::endpointTimeLevel(endpoint_row.capabilities, endpoint_row.record_name, 1, history, 0));
    EXPECT_EQ(resolve(exact_row, 0), "missing capture");

    const auto observation = ts::test::issuedObservation(level, {}, state.get(), rate.get());
    (void)ts::test::attemptStageSnapshotOf(run, observation);
    EXPECT_EQ(participant.attemptTimeLevel(exact_row.capabilities, exact_row.record_name, 1, history, 0),
              observation.time_level);
    EXPECT_EQ(resolve(exact_row, 1), "stale capture");
    EXPECT_EQ(resolve(endpoint_row, 0), "unexpected capture");
}

// An attempt's stage snapshot still belongs to the live mesh while its
// boundary fingerprint is nonzero, its stamp's base words match the mesh and
// the live fingerprint equals it; the live fingerprint is taken only when the
// two earlier terms hold.  Without a snapshot nothing belongs.
TEST(StepParticipants, AttemptStageProvenanceTakesTheLiveFingerprintLast)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    int calls = 0;
    std::uint64_t live = 5u;
    ts::AttemptStageParticipant participant(ts::test::declaredStageContext({.system = run.system.get(),
                                                                            .state_size = 4,
                                                                            .captured_fields = {run.field},
                                                                            .boundary_fingerprint =
                                                                                [&](const svmp::FE::assembly::IMeshAccess&) {
                                                                                    ++calls;
                                                                                    return live;
                                                                                },
                                                                            .identity_factor = 512.0,
                                                                            .texts = kCaptureTexts,
                                                                            .slice_texts = kCaptureSliceTexts}));
    const auto& mesh = run.system->meshAccess();
    EXPECT_FALSE(participant.captureProvenanceMatches(mesh));
    EXPECT_EQ(calls, 0);

    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    participant.beginAttempt(attemptHistory(0.2, 0.1, 0.3, 1));
    participant.onCandidateStage(ts::test::issuedObservation(
        ts::test::issuedParameterLevel(0.5, {.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1}), {},
        state.get(), rate.get()));
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(participant.captureProvenanceMatches(mesh));
    EXPECT_EQ(calls, 2);
    run.mesh->setGeometryRevision(7u);
    EXPECT_FALSE(participant.captureProvenanceMatches(mesh));
    EXPECT_EQ(calls, 2) << "the base words differ first";
    run.mesh->setGeometryRevision(0u);
    live = 6u;
    EXPECT_FALSE(participant.captureProvenanceMatches(mesh));
    EXPECT_EQ(calls, 3);

    auto unfingerprinted = *participant.pendingCapture();
    unfingerprinted.boundary_fingerprint = 0u;
    EXPECT_FALSE(ts::attemptStageProvenanceMatches(unfingerprinted, mesh, [&] {
        ++calls;
        return std::uint64_t{0u};
    }));
    EXPECT_EQ(calls, 3);
}

// The participant arms when the run declares a captured stage and the run's
// row hands every converged attempt to the candidate-stage hook: on a system
// of temporal order one the rows of backward Euler, DG0 and generalized-alpha,
// and nothing arms without a declared stage.  On a system of temporal order
// zero no integrator's row arms it.  The participant reads the row only: a row
// that observes every attempt arms it on any system, and none is refused.
TEST(StepParticipants, AttemptStageParticipantArmsOnADeclaredStageOfARowThatObservesEveryAttempt)
{
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    ASSERT_EQ(run.system->temporalOrder(), 1);
    const auto context = [&](const svmp::FE::systems::FESystem& system, bool declared, ts::SchemeKind scheme,
                             int order) {
        const auto row = ts::test::issuedRow(scheme, order);
        return ts::AttemptStageContext{.system = &system,
                                       .run = {.transient_scheme = {.stage_capabilities = row.capabilities,
                                                                    .stage_record_name = row.record_name}},
                                       .declared = declared,
                                       .state_size = 4,
                                       .captured_fields = {run.field},
                                       .identity_factor = 512.0,
                                       .texts = kCaptureTexts,
                                       .slice_texts = kCaptureSliceTexts};
    };
    for (const auto scheme : ts::test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::test::issuedRow(scheme).record_name));
        const bool observed = scheme == ts::SchemeKind::BackwardEuler || scheme == ts::SchemeKind::DG0 ||
                              scheme == ts::SchemeKind::GeneralizedAlpha;
        EXPECT_EQ(ts::test::issuedRow(scheme).capabilities.observation_available, observed);
        const ts::AttemptStageParticipant declared(context(*run.system, true, scheme, 1));
        EXPECT_EQ(declared.armed(), observed);
        EXPECT_EQ(declared.hooks(), observed ? ts::StepHook::CandidateStage : ts::StepHook::None);
        const ts::AttemptStageParticipant undeclared(context(*run.system, false, scheme, 1));
        EXPECT_FALSE(undeclared.armed());
        EXPECT_EQ(undeclared.hooks(), ts::StepHook::None);
    }

    svmp::FE::systems::FESystem stationary(run.mesh);
    (void)stationary.addField(svmp::FE::systems::FieldSpec{
        .name = "s", .space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Tetra4, 1), .components = 1});
    stationary.setup();
    ASSERT_EQ(stationary.temporalOrder(), 0);
    for (const auto scheme : ts::test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::test::issuedRow(scheme).record_name));
        const ts::AttemptStageParticipant declared(context(stationary, true, scheme, 0));
        EXPECT_FALSE(declared.armed());
    }
    // A row no integrator issues for this system, built by hand: the participant takes the row's answer.
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(std::string(ts::test::issuedRow(scheme).record_name));
        const ts::AttemptStageParticipant declared(context(stationary, true, scheme, 1));
        EXPECT_TRUE(declared.armed());
        EXPECT_FALSE(ts::AttemptStageParticipant(context(stationary, false, scheme, 1)).armed());
    }
}

// The agreed level of an attempt: with the run's exact-capture row, the
// captured level of the attempt, refused without a capture, for another
// attempt, or when the capture no longer belongs to the mesh (the provenance
// is checked first); with an endpoint row, the attempt's endpoint level
// without a capture, and the level the row issued and the participant
// captured for the attempt (its rate stencil and stamp included), refused for
// another attempt or when the capture no longer belongs to the mesh.  The
// value agreement passes on one rank.
TEST(StepParticipants, AttemptStageParticipantAgreesTheAttemptLevelOrRefusesWithItsText)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto history = attemptHistory(0.2, 0.1, 0.3, 1);
    const auto level =
        ts::test::issuedParameterLevel(0.5, {.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1});
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    const auto& participant = *run.participant;
    const auto agreed = [&](const ts::AttemptStageParticipant& p, int attempt) {
        return thrownText([&] { (void)p.agreedAttemptTimeLevel(history, attempt, "agreed_level_test"); });
    };
    EXPECT_EQ(agreed(participant, 0), "missing capture");
    (void)ts::test::attemptStageSnapshotOf(run, ts::test::issuedObservation(level, {}, state.get(), rate.get()));
    const auto resolved = participant.agreedAttemptTimeLevel(history, 0, "agreed_level_test");
    EXPECT_EQ(resolved, participant.pendingCapture()->time_level);
    EXPECT_EQ(ts::test::realWords(resolved), ts::test::realWords(participant.pendingCapture()->time_level));
    EXPECT_EQ(agreed(participant, 1), "stale capture");
    run.mesh->setGeometryRevision(5u);
    EXPECT_EQ(agreed(participant, 0), "stale provenance") << "the provenance is checked before the level";
    EXPECT_EQ(agreed(participant, 1), "stale provenance");
    run.mesh->setGeometryRevision(0u);
    EXPECT_EQ(agreed(participant, 0), "none");

    const auto endpoint_row = ts::test::issuedRow(ts::SchemeKind::BackwardEuler);
    auto endpoint_context = participant.context();
    endpoint_context.declared = false;
    endpoint_context.run.transient_scheme.stage_capabilities = endpoint_row.capabilities;
    endpoint_context.run.transient_scheme.stage_record_name = endpoint_row.record_name;
    const ts::AttemptStageParticipant endpoint(endpoint_context);
    EXPECT_EQ(endpoint.agreedAttemptTimeLevel(history, 0, "agreed_level_test"),
              ts::endpointTimeLevel(endpoint_row.capabilities, endpoint_row.record_name, 1, history, 0));

    auto observed = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts, {}, ts::SchemeKind::BackwardEuler);
    const auto& observing = *observed.participant;
    ASSERT_TRUE(observing.armed());
    EXPECT_EQ(observing.agreedAttemptTimeLevel(history, 0, "agreed_level_test"),
              ts::endpointTimeLevel(endpoint_row.capabilities, endpoint_row.record_name, 1, history, 0))
        << "nothing captured";
    auto endpoint_observation = ts::test::issuedObservation(
        ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                      {.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1}),
        {observed.field}, state.get(), rate.get());
    endpoint_observation.time_level.rate_stencil = svmp::FE::assembly::TimeDerivativeStencil{.order = 1, .a = {10.0, -10.0}};
    (void)ts::test::attemptStageSnapshotOf(observed, endpoint_observation);
    const auto endpoint_resolved = observing.agreedAttemptTimeLevel(history, 0, "agreed_level_test");
    EXPECT_EQ(endpoint_resolved, endpoint_observation.time_level);
    EXPECT_EQ(ts::test::realWords(endpoint_resolved), ts::test::realWords(endpoint_observation.time_level));
    EXPECT_NE(endpoint_resolved,
              ts::endpointTimeLevel(endpoint_row.capabilities, endpoint_row.record_name, 1, history, 0))
        << "the captured level, not a rebuilt one";
    EXPECT_EQ(agreed(observing, 1), "stale capture");
    observed.mesh->setGeometryRevision(5u);
    EXPECT_EQ(agreed(observing, 0), "stale provenance");
}

// The states at an attempt's level, in the function's order of refusals:
// start and end of one size; a level with parameters comes with a capture; a
// capture of the level (its parameters, its times within the context's
// factor, its mesh).  The one point of every issued endpoint level without a
// capture is the blend of start and end, bit for bit, with no sample index; a
// parameter level's point holds the captured slices bit for bit, and so does
// an endpoint level's point with the capture of its own level, whatever the
// end state became after the capture.
TEST(StepParticipants, AttemptStageStatesAtLevelBlendChecksAndOverlayTheCapture)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    const auto& context = run.participant->context();
    const std::vector<svmp::FE::Real> start{1.0, -2.0, 0.5, 4.0};
    const std::vector<svmp::FE::Real> end{2.0, -0.0, 1.5, -4.0};
    const std::vector<svmp::FE::Real> shorter{1.0, 2.0, 3.0};
    const ts::test::IssuedAttempt attempt{.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1};
    const auto level = ts::test::issuedParameterLevel(0.5, attempt);
    const std::optional<ts::AttemptStageSnapshot> none;
    const auto states = [&](const svmp::FE::systems::OperatorStageMeasurementMetadata& at,
                            const std::optional<ts::AttemptStageSnapshot>& capture, std::span<const svmp::FE::Real> s,
                            std::span<const svmp::FE::Real> e) {
        try {
            (void)ts::attemptStageStatesAtLevel(at, capture, s, e, context);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string("none");
    };
    for (const auto scheme : ts::test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::test::issuedRow(scheme).record_name));
        const auto endpoint = ts::test::issuedEndpointLevel(scheme, attempt);
        const auto points = ts::attemptStageStatesAtLevel(endpoint, none, start, end, context);
        ASSERT_EQ(points.size(), 1u);
        EXPECT_EQ(points[0].level, endpoint);
        EXPECT_FALSE(points[0].sample_index.has_value());
        std::vector<svmp::FE::Real> blend(start.size());
        ts::operatorStageStateAtStage(endpoint, start, end, blend);
        EXPECT_EQ(bits(points[0].state), bits(blend));
    }
    EXPECT_EQ(states(level, none, shorter, end), "state sizes");
    EXPECT_EQ(states(level, none, start, end), "capture presence");

    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const std::vector<svmp::FE::Real> captured_values{0.25, -0.0, 1.5, -3.0};
    ts::test::setVectorByDof(*state, captured_values);
    const auto capture = std::optional<ts::AttemptStageSnapshot>(ts::test::attemptStageSnapshotOf(
        run, ts::test::issuedObservation(level, {}, state.get(), rate.get())));
    EXPECT_EQ(states(ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt), capture, start, end),
              "stale level capture")
        << "an endpoint level with another level's capture";
    EXPECT_EQ(states(level, capture, shorter, end), "state sizes") << "the sizes are checked first";
    const auto points = ts::attemptStageStatesAtLevel(level, capture, start, end, context);
    ASSERT_EQ(points.size(), 1u);
    EXPECT_EQ(points[0].level, level);
    EXPECT_EQ(bits(points[0].state), bits(captured_values));

    auto other_parameters = level;
    other_parameters.integrator_parameters.back().second += 1.0e-3;
    EXPECT_EQ(states(other_parameters, capture, start, end), "stale level capture");
    auto within_factor = level;
    within_factor.state_time = std::nextafter(level.state_time, 1.0);
    EXPECT_EQ(states(within_factor, capture, start, end), "none");
    auto moved_time = level;
    moved_time.state_time += 1.0e-3;
    EXPECT_EQ(states(moved_time, capture, start, end), "stale level capture");
    auto moved_fraction = level;
    moved_fraction.stage_fraction += 1.0e-3;
    EXPECT_EQ(states(moved_fraction, capture, start, end), "stale level capture");
    run.mesh->setGeometryRevision(5u);
    EXPECT_EQ(states(level, capture, start, end), "stale level capture");
    run.mesh->setGeometryRevision(0u);

    // An endpoint row that observes its attempts: the capture of the attempt's own endpoint level, taken at the
    // converged state, against an end state edited after the capture.
    auto observed = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts, {}, ts::SchemeKind::BackwardEuler);
    const auto endpoint_level = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt);
    const auto endpoint_capture = std::optional<ts::AttemptStageSnapshot>(ts::test::attemptStageSnapshotOf(
        observed, ts::test::issuedObservation(endpoint_level, {}, state.get(), rate.get())));
    const std::vector<svmp::FE::Real> endpoint_start{1.0, 2.0, 0.5, 4.0};
    const std::vector<svmp::FE::Real> edited_end{2.0, 0.0, 1.5, -4.5};
    const auto& observed_context = observed.participant->context();
    const auto edited = ts::attemptStageStatesAtLevel(endpoint_level, endpoint_capture, endpoint_start, edited_end,
                                                      observed_context);
    ASSERT_EQ(edited.size(), 1u);
    EXPECT_EQ(edited[0].level, endpoint_level);
    EXPECT_FALSE(edited[0].sample_index.has_value());
    EXPECT_EQ(bits(edited[0].state), bits(captured_values)) << "the captured state, -0 included";
    std::vector<svmp::FE::Real> edited_blend(start.size());
    ts::operatorStageStateAtStage(endpoint_level, endpoint_start, edited_end, edited_blend);
    EXPECT_NE(bits(edited[0].state), bits(edited_blend)) << "not the edited end";
    // Without an edit the end is the captured state: the point keeps the captured bits, and they differ from the
    // blend only where the blend writes +0 for a captured -0 over a start entry with a clear sign bit.
    const auto unedited = ts::attemptStageStatesAtLevel(endpoint_level, endpoint_capture, endpoint_start,
                                                        captured_values, observed_context);
    EXPECT_EQ(bits(unedited[0].state), bits(captured_values));
    std::vector<svmp::FE::Real> unedited_blend(start.size());
    ts::operatorStageStateAtStage(endpoint_level, endpoint_start, captured_values, unedited_blend);
    for (std::size_t i = 0; i < start.size(); ++i) {
        EXPECT_EQ(unedited_blend[i], captured_values[i]) << i;
        EXPECT_EQ(bits(unedited_blend[i]) == bits(captured_values[i]), i != 1u) << i;
    }
    auto moved_capture = endpoint_capture;
    moved_capture->time_level.state_time += 1.0e-3;
    EXPECT_EQ(states(endpoint_level, moved_capture, endpoint_start, edited_end), "stale level capture");
}

// A level with evaluation samples has one point per sample, in evaluation
// order: every sample other than the level's own stage in list order, then the
// own stage's, so the own stage is evaluated last.  Each point is at the level
// of its sample (systems::operatorStageSampleLevel) with the sample's index, and
// its state is the blend at that level, bit for bit.  For the theta step that
// starts a BDF2 run that is the start sample, then the end sample, whose level
// is the issued level.  A list that lacks the own stage keeps its list order.
TEST(StepParticipants, AttemptStageStatesAtASampledLevelEvaluateTheOwnStageLast)
{
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts, {}, ts::SchemeKind::BDF2);
    const auto& context = run.participant->context();
    const std::vector<svmp::FE::Real> start{1.0, -2.0, 0.5, 4.0};
    const std::vector<svmp::FE::Real> end{2.0, -0.0, 1.5, -4.0};
    const ts::test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1};
    const std::optional<ts::AttemptStageSnapshot> none;
    const auto expect_points = [&](const svmp::FE::systems::OperatorStageMeasurementMetadata& level,
                                   const std::vector<std::uint32_t>& order) {
        const auto points = ts::attemptStageStatesAtLevel(level, none, start, end, context);
        ASSERT_EQ(points.size(), order.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            SCOPED_TRACE(i);
            ASSERT_EQ(points[i].sample_index, std::optional<std::uint32_t>{order[i]});
            const auto sample_level = svmp::FE::systems::operatorStageSampleLevel(level, order[i]);
            EXPECT_EQ(points[i].level, sample_level);
            std::vector<svmp::FE::Real> blend(start.size());
            ts::operatorStageStateAtStage(sample_level, start, end, blend);
            EXPECT_EQ(bits(points[i].state), bits(blend));
        }
    };
    auto starter = ts::test::issuedEndpointLevel(ts::SchemeKind::BDF2, attempt);
    starter.evaluation_samples = context.run.transient_scheme.integration_source.samples(starter, 0);
    ASSERT_EQ(starter.evaluation_samples.size(), 2u);
    expect_points(starter, {0u, 1u});
    const auto points = ts::attemptStageStatesAtLevel(starter, none, start, end, context);
    EXPECT_EQ(points.back().level, starter) << "the own stage is the issued level";
    EXPECT_EQ(bits(points.front().state[0]), bits(1.0)) << "the start sample is the start state";

    // An own stage that is the first of three samples is evaluated last.
    auto first = starter;
    first.state_time = 0.2;
    first.stage_fraction = 0.0;
    first.evaluation_samples = {{.state_time = 0.2, .stage_fraction = 0.0, .weight = 0.5},
                                {.state_time = 0.25, .stage_fraction = 0.5, .weight = 0.25},
                                {.state_time = 0.3, .stage_fraction = 1.0, .weight = 0.25}};
    ASSERT_EQ(svmp::FE::systems::ownStageSampleIndex(first), std::optional<std::size_t>{0u});
    expect_points(first, {1u, 2u, 0u});
    // A list without the level's own stage keeps its order.
    auto without_own = first;
    without_own.stage_fraction = 0.75;
    without_own.state_time = 0.275;
    ASSERT_FALSE(svmp::FE::systems::ownStageSampleIndex(without_own).has_value());
    expect_points(without_own, {0u, 1u, 2u});
}

// The participant attaches to the level it resolves the evaluation samples its
// context's integration source issues for the attempt's step: the two samples
// of the starting theta step of a BDF2 run at step index 0, none at step
// index 1, and none from a default source.  The level is otherwise the
// endpoint level of the attempt.
TEST(StepParticipants, AttemptStageParticipantAttachesTheSamplesItsSourceIssues)
{
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts, {}, ts::SchemeKind::BDF2);
    const auto& participant = *run.participant;
    ASSERT_FALSE(participant.armed()) << "the row certifies no observation";
    const auto row = ts::test::issuedRow(ts::SchemeKind::BDF2);
    ASSERT_EQ(participant.context().run.transient_scheme.integration_source, row.integration_source);
    for (const int step_index : {0, 1}) {
        SCOPED_TRACE(step_index);
        const auto history = attemptHistory(0.2, 0.1, 0.3, step_index);
        const auto level = participant.agreedAttemptTimeLevel(history, 0, "agreed_level_test");
        auto expected = ts::endpointTimeLevel(row.capabilities, row.record_name, 1, history, 0);
        expected.evaluation_samples = row.integration_source.samples(expected, step_index);
        EXPECT_EQ(level, expected);
        EXPECT_EQ(level.evaluation_samples.size(), step_index == 0 ? 2u : 0u);
        EXPECT_TRUE(svmp::FE::systems::operatorStageTimeIdentities(level, 512.0).samples);
    }
    auto context = participant.context();
    context.run.transient_scheme.integration_source = {};
    const ts::AttemptStageParticipant without_source(context);
    const auto history = attemptHistory(0.2, 0.1, 0.3, 0);
    EXPECT_EQ(without_source.agreedAttemptTimeLevel(history, 0, "agreed_level_test"),
              ts::endpointTimeLevel(row.capabilities, row.record_name, 1, history, 0));
}

// The capture's rank agreement and the one-shot check at commit, on one rank:
// a capture or none agrees; an armed participant refuses a pending capture at
// commit and passes once it is cleared; an unarmed one checks nothing.
TEST(StepParticipants, AttemptStageCaptureIsAgreedAndConsumedBeforeTheCommit)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    auto run = ts::test::attemptStageRun(kCaptureTexts, kCaptureSliceTexts);
    auto& participant = *run.participant;
    EXPECT_NO_THROW(ts::requireAttemptStageCaptureConsensus(std::nullopt, participant.context()));
    EXPECT_NO_THROW(participant.requireCaptureConsumed());
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    (void)ts::test::attemptStageSnapshotOf(
        run, ts::test::issuedObservation(
                 ts::test::issuedParameterLevel(0.5, {.step = 2u, .attempt = 0u, .start = 0.2, .end = 0.3, .dt = 0.1}),
                 {}, state.get(), rate.get()));
    EXPECT_NO_THROW(ts::requireAttemptStageCaptureConsensus(participant.pendingCapture(), participant.context()));
    try {
        participant.requireCaptureConsumed();
        ADD_FAILURE() << "a pending capture reached the commit";
    } catch (const std::logic_error& error) {
        EXPECT_EQ(std::string(error.what()), "unconsumed capture");
    }
    participant.clearPendingCapture();
    EXPECT_NO_THROW(participant.requireCaptureConsumed());

    auto idle_context = participant.context();
    idle_context.declared = false;
    const ts::AttemptStageParticipant idle(idle_context);
    EXPECT_FALSE(idle.armed());
    EXPECT_NO_THROW(idle.requireCaptureConsumed());
}

// ---------------------------------------------------------------------------
// Attempt supports: the provider rule, the observer and a toy provider
// ---------------------------------------------------------------------------

namespace {

/// A participant that provides the three attempt-support hooks and records nothing.
class SupportProvider final : public ts::IStepParticipant {
public:
    [[nodiscard]] ts::StepHook hooks() const noexcept override
    {
        return ts::StepHook::AttemptSupport | ts::StepHook::StageCorrection | ts::StepHook::EndpointSupport;
    }
};

/// The toy system: du/dt + u = 0 in every row of P1 on the single tetrahedron (four scalar ODEs).
struct ToySystem {
    std::shared_ptr<svmp::FE::forms::test::SingleTetraMeshAccess> mesh{
        std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>()};
    svmp::FE::systems::FESystem sys{mesh};

    ToySystem()
    {
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Tetra4, 1);
        const auto field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
        sys.addOperator("op");
        const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
        const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
        svmp::FE::forms::FormCompiler compiler;
        sys.addCellKernel("op", field, field,
                          std::make_shared<svmp::FE::forms::NonlinearFormKernel>(
                              compiler.compileResidual((svmp::FE::forms::dt(u) * v + u * v).dx()),
                              svmp::FE::forms::ADMode::Forward));
        svmp::FE::systems::SetupInputs inputs;
        inputs.topology_override = ts::test::singleTetraTopology();
        sys.setup({}, inputs);
    }
};

/// A history of @p from's depth, rates and clock on @p factory, holding @p from's slots.
ts::TimeHistory copyHistory(const ts::TimeHistory& from, const svmp::FE::backends::BackendFactory& factory)
{
    auto to = ts::TimeHistory::allocate(factory, from.u().size(), from.historyDepth(), from.hasUDotState());
    std::vector<const svmp::FE::backends::GenericVector*> source;
    from.forEachSlot([&](ts::TimeHistorySlot, const svmp::FE::backends::GenericVector& slot) { source.push_back(&slot); });
    std::size_t i = 0;
    to.forEachSlot([&](ts::TimeHistorySlot, svmp::FE::backends::GenericVector& slot) { slot.copyFrom(*source.at(i++)); });
    to.setTime(from.time());
    to.setStepIndex(from.stepIndex());
    to.setDt(from.dt());
    to.setDtHistory(from.dtHistory());
    to.setPrevDt(from.dtPrev());
    to.setAttemptInterval(from.dt(), from.attemptEndTime());
    return to;
}

ts::AttemptAlgebra toyAlgebra()
{
    ts::AttemptAlgebra algebra;
    algebra.factory = ts::test::createTestFactory();
    algebra.linear = algebra.factory->createLinearSolver(ts::test::directSolve());
    return algebra;
}

/// A toy support provider: every support is a copy of the committed history (or of the converged stage, for an
/// endpoint) on a new algebra of the same layout, so a run with it solves what a run without it solves.  The
/// scripts refuse attempts on request; every call is logged.
class ToyProvider final : public ts::IStepParticipant {
public:
    explicit ToyProvider(Calls& log) : log_(log) {}

    [[nodiscard]] ts::StepHook hooks() const noexcept override
    {
        const auto provided = ts::StepHook::AttemptSupport | ts::StepHook::StageCorrection |
                              ts::StepHook::EndpointSupport | ts::StepHook::StepStart | ts::StepHook::Rejected |
                              ts::StepHook::CandidateDiscarded | ts::StepHook::Accepted |
                              ts::StepHook::SupportInstalled | ts::StepHook::DtUpdated;
        return observe_stages ? provided | ts::StepHook::CandidateStage : provided;
    }

    ts::AttemptSupportDecision onAttemptSupport(const ts::AttemptSupportRequest& request) override
    {
        log_.push_back("request step=" + std::to_string(request.level.prospective_accepted_step) +
                       " attempt=" + std::to_string(request.level.prospective_attempt) +
                       " correction=" + std::to_string(request.correction) +
                       " proposed=" + std::to_string(request.proposed_interval) +
                       " controlled=" + std::to_string(request.controlled) +
                       " dt=" + svmp::FE::LogRecord::shortestReal(request.level.dt));
        if (refuse_request) {
            if (auto refusal = refuse_request(request)) return *refusal;
        }
        auto algebra = toyAlgebra();
        auto history = copyHistory(request.committed, *algebra.factory);
        return ts::AttemptSupport{.algebra = std::move(algebra),
                                  .history = std::move(history),
                                  .discard = [this] { log_.push_back("discard"); },
                                  .adopt = [this] { log_.push_back("adopt"); }};
    }
    std::optional<ts::AttemptRefusal> onStageCorrection(const ts::TimeHistory&, const ts::NewtonReport&) override
    {
        log_.push_back("correction");
        return correct ? correct() : std::nullopt;
    }
    ts::EndpointSupportDecision onEndpointSupport(ts::TimeHistory& pending,
                                                  const svmp::FE::systems::OperatorStageMeasurementMetadata& level) override
    {
        log_.push_back("endpoint");
        if (refuse_endpoint) return *refuse_endpoint;
        if (level.stage_fraction == 1.0) return std::monostate{};
        ts::EndpointSupportPlan plan;
        plan.discard = [this] { log_.push_back("endpoint.undo"); };
        plan.transfer = [this, &pending] {
            log_.push_back("endpoint.transfer");
            auto algebra = toyAlgebra();
            auto history = copyHistory(pending, *algebra.factory);
            return ts::AttemptSupport{.algebra = std::move(algebra),
                                      .history = std::move(history),
                                      .discard = [this] { log_.push_back("endpoint.discard"); },
                                      .adopt = [this] { log_.push_back("endpoint.adopt"); }};
        };
        if (refuse_confirm || log_confirm) {
            plan.confirm = [this] {
                if (log_confirm) log_.push_back("confirm");
                return refuse_confirm;
            };
        }
        return plan;
    }
    void onStepStart(const ts::TimeHistory& h) override { log_.push_back("start dt=" + svmp::FE::LogRecord::shortestReal(h.dt())); }
    void onCandidateStage(const ts::CandidateStageObservation& o) override
    {
        log_.push_back("stage attempt=" + std::to_string(o.time_level.prospective_attempt));
    }
    void onStepCandidateDiscarded(ts::TimeHistory&) override { log_.push_back("discarded"); }
    void onStepAccepted(ts::TimeHistory&) override { log_.push_back("accepted"); }
    void onStepRejected(const ts::TimeHistory& h, ts::StepRejectReason why, const ts::NewtonReport&) override
    {
        log_.push_back("rejected " + ts::stepRejectReasonName(why) + " dt=" + svmp::FE::LogRecord::shortestReal(h.dt()));
    }
    void onSupportInstalled(const ts::SupportInstallation& s) override
    {
        log_.push_back(std::string("support epoch=") + std::to_string(s.epoch) +
                       (s.role == ts::AttemptSupportRole::Stage ? " stage" : " endpoint") +
                       " attempt=" + std::to_string(s.attempt) + " correction=" + std::to_string(s.correction));
    }
    void onDtUpdated(double old_dt, double new_dt, int step, int attempt) override
    {
        log_.push_back("dt old=" + svmp::FE::LogRecord::shortestReal(old_dt) +
                       " new=" + svmp::FE::LogRecord::shortestReal(new_dt) + " step=" + std::to_string(step) +
                       " attempt=" + std::to_string(attempt));
    }

    std::function<std::optional<ts::AttemptRefusal>(const ts::AttemptSupportRequest&)> refuse_request{};
    std::function<std::optional<ts::AttemptRefusal>()> correct{};
    std::optional<ts::AttemptRefusal> refuse_endpoint{};
    std::optional<ts::AttemptRefusal> refuse_confirm{};
    /// An endpoint plan's confirmation logs "confirm" (and refuses with refuse_confirm, if set).
    bool log_confirm{false};
    /// The provider observes its candidate stages (a candidate-stage observer of the run).
    bool observe_stages{true};

private:
    Calls& log_;
};

/// Observes support installations and throws at the first one of @p role.
class ThrowingSupportObserver final : public ts::IStepParticipant {
public:
    explicit ThrowingSupportObserver(ts::AttemptSupportRole role) : role_(role) {}

    [[nodiscard]] ts::StepHook hooks() const noexcept override { return ts::StepHook::SupportInstalled; }
    void onSupportInstalled(const ts::SupportInstallation& installation) override
    {
        if (installation.role == role_) throw std::runtime_error("support notice");
    }

private:
    ts::AttemptSupportRole role_;
};

/// What a toy run composes beside its provider, and how it runs.
struct ToySetup {
    /// The base of the composition.
    ts::TimeLoopCallbacks base{};
    /// Participants registered after the provider, each at its order.
    std::vector<std::pair<std::shared_ptr<ts::IStepParticipant>, ts::StepParticipantOrder>> participants{};
    /// The run on the caller's algebra (TimeLoop::run's first overload) instead of the host's owners.
    bool caller_algebra{false};
    /// Keep the text of an exception the run throws (ToyRun::thrown) instead of propagating it.
    bool catch_thrown{false};
    /// The committed clock the run starts from (its t0).
    double t0{0.0};
    /// The run's step limit; 0 for the number of steps.
    int max_steps{0};
};

struct ToyRun {
    ts::TimeLoopReport report{};
    std::vector<double> u{};
    std::vector<double> dt_history{};
    double time{};
    int step{};
    const svmp::FE::backends::BackendFactory* initial_factory{nullptr};
    const svmp::FE::backends::BackendFactory* final_factory{nullptr};
    /// The host history's clock words (clockWords) before and after the run.
    std::vector<std::uint64_t> clock_before{};
    std::vector<std::uint64_t> clock_after{};
    /// The text of the exception the run threw ("none" when it returned), with ToySetup::catch_thrown.
    std::string thrown{};
};

/// The clock words of @p history: its time, step, attempt step and end, and previous step.
std::vector<std::uint64_t> clockWords(const ts::TimeHistory& history)
{
    return {ts::test::bits(history.time()), static_cast<std::uint64_t>(history.stepIndex()),
            ts::test::bits(history.dt()), ts::test::bits(history.attemptEndTime()), ts::test::bits(history.dtPrev())};
}

/// Two fixed steps of 0.1 from u = 1 under @p options, with @p provider (or none) in the run's composition,
/// composed, started and run as @p setup says.
ToyRun runToy(ts::TimeLoopOptions options, std::shared_ptr<ToyProvider> provider, int steps = 2,
              ToySetup setup = {})
{
    ToySystem toy;
    auto algebra = toyAlgebra();
    auto history = ts::TimeHistory::allocate(*algebra.factory, toy.sys.dofHandler().getNumDofs(), 2);
    for (int k = 1; k <= history.historyDepth(); ++k) ts::test::setVectorByDof(history.uPrevK(k), {1., 1., 1., 1.});
    history.resetCurrentToPrevious();
    history.setPrevDt(0.1);
    history.setTime(setup.t0);
    options.t0 = setup.t0;
    options.dt = 0.1;
    options.t_end = options.t0 + steps * options.dt;
    options.max_steps = setup.max_steps > 0 ? setup.max_steps : steps;
    options.newton.residual_op = options.newton.jacobian_op = "op";
    options.newton.abs_tolerance = 1e-14;
    options.newton.rel_tolerance = 0.0;
    options.newton.max_iterations = 8;
    svmp::FE::systems::TransientSystem transient(toy.sys, std::make_shared<svmp::FE::systems::BackwardDifferenceIntegrator>());
    ts::StepParticipantList list;
    if (provider) list.add(provider);
    for (const auto& [participant, order] : setup.participants) list.add(participant, order);
    const auto callbacks = list.callbacks(setup.base);
    ToyRun run;
    run.initial_factory = algebra.factory.get();
    run.clock_before = clockWords(history);
    const auto solve = [&] {
        const ts::TimeLoop loop(options);
        run.report = setup.caller_algebra
            ? loop.run(transient, *algebra.factory, *algebra.linear, history, callbacks)
            : loop.run(transient, algebra.factory, algebra.linear, history, callbacks);
    };
    if (setup.catch_thrown) {
        run.thrown = ts::test::thrownText(solve);
    } else {
        solve();
    }
    run.clock_after = clockWords(history);
    run.u = ts::test::getVectorByDof(history.u());
    run.dt_history.assign(history.dtHistory().begin(), history.dtHistory().end());
    run.time = history.time();
    run.step = history.stepIndex();
    run.final_factory = algebra.factory.get();
    return run;
}

/// A recorded controller that halves a rejected step (at most @p retries retries) and keeps an accepted one.
std::shared_ptr<svmp::FE::test::RecordingStepController> halvingController(int retries = 2)
{
    return std::make_shared<svmp::FE::test::RecordingStepController>(std::make_shared<ts::SimpleStepController>(
        ts::SimpleStepControllerOptions{.max_retries = retries, .decrease_factor = 0.5, .increase_factor = 1.0}));
}

} // namespace

TEST(StepParticipants, AtMostOneParticipantProvidesTheAttemptSupportHooks)
{
    Calls calls;
    ts::StepParticipantList one;
    one.add(std::make_shared<SupportProvider>());
    one.add(std::make_shared<RecordingParticipant>("observer", ts::StepHook::SupportInstalled, calls),
            ts::StepParticipantOrder::AfterBase);
    const auto composed = one.callbacks();
    EXPECT_TRUE(composed.on_attempt_support && composed.on_stage_correction && composed.on_endpoint_support);
    ASSERT_TRUE(composed.on_support_installed);

    ts::StepParticipantList two;
    two.add(std::make_shared<SupportProvider>());
    two.add(std::make_shared<SupportProvider>(), ts::StepParticipantOrder::AfterBase);
    EXPECT_THROW((void)two.callbacks(), std::invalid_argument);

    ts::StepParticipantList base_and_one;
    base_and_one.add(std::make_shared<SupportProvider>());
    ts::TimeLoopCallbacks base;
    base.on_attempt_support = [](const ts::AttemptSupportRequest&) -> ts::AttemptSupportDecision {
        return ts::AttemptRefusal{};
    };
    EXPECT_THROW((void)base_and_one.callbacks(base), std::invalid_argument);

    class PartialProvider final : public ts::IStepParticipant {
    public:
        [[nodiscard]] ts::StepHook hooks() const noexcept override { return ts::StepHook::AttemptSupport; }
    };
    ts::StepParticipantList partial;
    partial.add(std::make_shared<PartialProvider>());
    EXPECT_THROW((void)partial.callbacks(), std::invalid_argument);
}

TEST(StepParticipants, SupportObserversComposeAroundTheBaseInRegistrationOrder)
{
    Calls calls;
    ts::StepParticipantList list;
    list.add(std::make_shared<RecordingParticipant>("a", ts::StepHook::SupportInstalled, calls));
    list.add(std::make_shared<RecordingParticipant>("c", ts::StepHook::SupportInstalled, calls),
             ts::StepParticipantOrder::AfterBase);
    list.add(std::make_shared<RecordingParticipant>("b", ts::StepHook::SupportInstalled, calls));
    ts::TimeLoopCallbacks base;
    base.on_support_installed = [&](const ts::SupportInstallation&) { calls.push_back("base.support"); };
    list.callbacks(base).on_support_installed(ts::SupportInstallation{});
    EXPECT_EQ(calls, (Calls{"a.support", "b.support", "base.support", "c.support"}));

    // The hook exists only when the base or a participant declares it.
    ts::StepParticipantList none;
    none.add(std::make_shared<RecordingParticipant>("x", ts::StepHook::StepStart, calls));
    EXPECT_FALSE(none.callbacks().on_support_installed);

    // A throwing observer stops the later ones.
    class Throwing final : public ts::IStepParticipant {
    public:
        [[nodiscard]] ts::StepHook hooks() const noexcept override { return ts::StepHook::SupportInstalled; }
        void onSupportInstalled(const ts::SupportInstallation&) override { throw std::runtime_error("observer"); }
    };
    calls.clear();
    ts::StepParticipantList throwing;
    throwing.add(std::make_shared<Throwing>());
    throwing.add(std::make_shared<RecordingParticipant>("after", ts::StepHook::SupportInstalled, calls));
    EXPECT_THROW(throwing.callbacks().on_support_installed(ts::SupportInstallation{}), std::runtime_error);
    EXPECT_TRUE(calls.empty());
}

TEST(StepParticipants, TheRunWithoutTheHostOwnersRefusesTheSupportHooks)
{
    ToySystem toy;
    auto algebra = toyAlgebra();
    auto history = ts::TimeHistory::allocate(*algebra.factory, toy.sys.dofHandler().getNumDofs(), 2);
    svmp::FE::systems::TransientSystem transient(toy.sys, std::make_shared<svmp::FE::systems::BackwardDifferenceIntegrator>());
    ts::TimeLoopOptions options;
    options.dt = options.t_end = 0.1;
    ts::StepParticipantList list;
    list.add(std::make_shared<SupportProvider>());
    EXPECT_THROW((void)ts::TimeLoop(options).run(transient, *algebra.factory, *algebra.linear, history, list.callbacks()),
                 std::exception);
}

TEST(StepParticipants, AToyProviderSolvesWhatARunWithoutOneSolvesUnderEveryObservingIntegrator)
{
    for (const auto scheme : ts::test::kSchemeKinds) {
        SCOPED_TRACE(static_cast<int>(scheme));
        auto options = ts::test::schemeOptions(scheme, 0.5);
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        if (!ts::test::issuedRow(scheme).capabilities.observation_available) {
            // A provider that observes its stages is refused before any support request.
            EXPECT_ANY_THROW((void)runToy(options, provider));
            EXPECT_TRUE(log.empty());
            continue;
        }
        const auto plain = runToy(options, nullptr);
        const auto bound = runToy(options, provider);
        ASSERT_TRUE(plain.report.success) << plain.report.message;
        ASSERT_TRUE(bound.report.success) << bound.report.message;
        EXPECT_EQ(ts::test::bits(bound.u), ts::test::bits(plain.u));
        EXPECT_EQ(ts::test::bits(bound.dt_history), ts::test::bits(plain.dt_history));
        EXPECT_EQ(bound.step, 2);
        EXPECT_NE(bound.final_factory, bound.initial_factory);  // the host adopted an accepted support's algebra
        const bool interior = scheme == ts::SchemeKind::GeneralizedAlpha;
        const Calls step1 = interior
            ? Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1", "support epoch=1 stage attempt=0 correction=0",
                    "start dt=0.1", "stage attempt=0", "correction", "endpoint", "endpoint.transfer",
                    "support epoch=2 endpoint attempt=0 correction=0", "endpoint.adopt", "accepted"}
            : Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1", "support epoch=1 stage attempt=0 correction=0",
                    "start dt=0.1", "stage attempt=0", "correction", "endpoint", "adopt", "accepted"};
        ASSERT_GE(log.size(), step1.size());
        EXPECT_EQ(Calls(log.begin(), log.begin() + static_cast<std::ptrdiff_t>(step1.size())), step1);
    }
}

TEST(StepParticipants, AToyProviderCorrectsProposesAndRefusesWithTheirObserverSequences)
{
    const auto options = ts::test::schemeOptions(ts::SchemeKind::BackwardEuler);
    // A correction retries the same interval: no controller retry, the next solve ordinal and epoch.
    {
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        int corrections = 0;
        provider->correct = [&]() -> std::optional<ts::AttemptRefusal> {
            if (corrections++ > 0) return std::nullopt;
            return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Correct,
                                      .observed_as = ts::StepRejectReason::ErrorTooLarge};
        };
        const auto run = runToy(options, provider, 1);
        ASSERT_TRUE(run.report.success) << run.report.message;
        EXPECT_EQ(log, (Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                              "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "stage attempt=0",
                              "correction", "discarded", "rejected ErrorTooLarge dt=0.1", "discard",
                              "request step=1 attempt=1 correction=1 proposed=0 controlled=0 dt=0.1",
                              "support epoch=2 stage attempt=1 correction=1", "start dt=0.1", "stage attempt=1",
                              "correction", "endpoint", "adopt", "accepted"}));
    }
    // A refusal before the support exists (an unresolved interval): nothing is observed, and the run ends.
    {
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        provider->refuse_request = [](const ts::AttemptSupportRequest&) -> std::optional<ts::AttemptRefusal> {
            return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Stop, .observed_as = std::nullopt,
                                      .message = "unresolved"};
        };
        const auto run = runToy(options, provider, 1);
        EXPECT_FALSE(run.report.success);
        EXPECT_EQ(run.report.message, "unresolved");
        EXPECT_EQ(run.report.steps_taken, 0);
        EXPECT_EQ(log, (Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1"}));
        EXPECT_EQ(run.final_factory, run.initial_factory);
    }
    // An observed refusal before the solve proposes a shorter interval: it is opened and rejected on the host,
    // then the step retries at the proposal without a controller.
    {
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        provider->refuse_request = [](const ts::AttemptSupportRequest& request) -> std::optional<ts::AttemptRefusal> {
            if (request.proposed_interval) return std::nullopt;
            return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Propose,
                                      .observed_as = ts::StepRejectReason::CutTopologyChanged,
                                      .message = "conflict", .proposed_interval = 0.05};
        };
        const auto run = runToy(options, provider, 1);
        EXPECT_FALSE(run.report.success);  // the step limit (one step) is reached at 0.05
        EXPECT_EQ(run.step, 1);
        EXPECT_EQ(run.time, 0.05);
        EXPECT_EQ(log, (Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                              "start dt=0.1", "rejected CutTopologyChanged dt=0.1",
                              "request step=1 attempt=1 correction=0 proposed=1 controlled=0 dt=0.05",
                              "support epoch=1 stage attempt=1 correction=0", "start dt=0.05", "stage attempt=1",
                              "correction", "endpoint", "adopt", "accepted"}));
    }
    // A Reject without a controller throws its message after the observation.
    {
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        provider->correct = []() -> std::optional<ts::AttemptRefusal> {
            return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Reject,
                                      .observed_as = ts::StepRejectReason::ErrorTooLarge, .message = "bound"};
        };
        try {
            (void)runToy(options, provider, 1);
            ADD_FAILURE() << "a rejected stage without a controller must throw";
        } catch (const std::runtime_error& error) {
            EXPECT_STREQ(error.what(), "bound");
        }
        EXPECT_EQ(log.back(), "discard");
    }
}

TEST(StepParticipants, AToyProviderObservesEndpointRefusalsOnTheAcceptedHost)
{
    const auto options = ts::test::schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    for (const bool from_confirm : {false, true}) {
        SCOPED_TRACE(from_confirm);
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        const ts::AttemptRefusal refusal{.kind = ts::AttemptRefusalKind::Stop,
                                         .observed_as = ts::StepRejectReason::CutTopologyChanged,
                                         .message = "endpoint conflict"};
        (from_confirm ? provider->refuse_confirm : provider->refuse_endpoint) = refusal;
        const auto run = runToy(options, provider, 1);
        EXPECT_FALSE(run.report.success);
        EXPECT_EQ(run.report.message, "endpoint conflict");
        const Calls tail = from_confirm
            ? Calls{"endpoint", "endpoint.transfer", "support epoch=2 endpoint attempt=0 correction=0", "discarded",
                    "endpoint.discard", "discard", "rejected CutTopologyChanged dt=0.1"}
            : Calls{"endpoint", "discarded", "discard", "rejected CutTopologyChanged dt=0.1"};
        ASSERT_GE(log.size(), tail.size());
        EXPECT_EQ(Calls(log.end() - static_cast<std::ptrdiff_t>(tail.size()), log.end()), tail);
        EXPECT_EQ(run.final_factory, run.initial_factory);
    }
}

TEST(StepParticipants, RunsWithoutAProviderNotifyNoSupportObserver)
{
    // Observers composed in a run without a provider, through both runs, are called for their other hooks
    // and never for a support installation.
    for (const bool caller_algebra : {false, true}) {
        SCOPED_TRACE(caller_algebra);
        Calls calls;
        ToySetup setup;
        setup.caller_algebra = caller_algebra;
        for (const auto order : {ts::StepParticipantOrder::BeforeBase, ts::StepParticipantOrder::AfterBase}) {
            setup.participants.emplace_back(
                std::make_shared<RecordingParticipant>(order == ts::StepParticipantOrder::BeforeBase ? "before" : "after",
                                                       ts::StepHook::SupportInstalled | ts::StepHook::StepStart,
                                                       calls),
                order);
        }
        setup.base.on_support_installed = [&](const ts::SupportInstallation&) { calls.push_back("base.support"); };
        const auto run = runToy(ts::test::schemeOptions(ts::SchemeKind::BackwardEuler), nullptr, 1, setup);
        ASSERT_TRUE(run.report.success) << run.report.message;
        EXPECT_EQ(calls, (Calls{"before.start", "after.start"}));
    }
}

TEST(StepParticipants, SupportObserversBesideTheProviderSeeEachSupportBeforeItsHooks)
{
    // A BeforeBase and an AfterBase observer beside the provider: each Stage notice comes before its attempt's
    // on_step_start and on_candidate_stage, and each Endpoint notice before the endpoint's confirmation and the
    // ready hooks presented on it.  Every observer sees the same notice.
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(static_cast<int>(scheme));
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        provider->log_confirm = true;
        ToySetup setup;
        constexpr auto observed = ts::StepHook::SupportInstalled | ts::StepHook::StepStart |
                                  ts::StepHook::CandidateStage | ts::StepHook::CandidateReady;
        setup.participants = {{std::make_shared<RecordingParticipant>("before", observed, log),
                               ts::StepParticipantOrder::BeforeBase},
                              {std::make_shared<RecordingParticipant>("after", observed, log),
                               ts::StepParticipantOrder::AfterBase}};
        const auto run = runToy(ts::test::schemeOptions(scheme, 0.5), provider, 1, setup);
        ASSERT_TRUE(run.report.success) << run.report.message;
        const Calls stage{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                          "support epoch=1 stage attempt=0 correction=0", "before.support", "after.support",
                          "start dt=0.1", "before.start", "after.start",
                          "stage attempt=0", "before.stage", "after.stage", "correction", "endpoint"};
        Calls expected = stage;
        if (scheme == ts::SchemeKind::GeneralizedAlpha) {
            expected.insert(expected.end(), {"endpoint.transfer", "support epoch=2 endpoint attempt=0 correction=0",
                                             "before.support", "after.support", "confirm", "before.ready",
                                             "after.ready", "endpoint.adopt", "accepted"});
        } else {
            expected.insert(expected.end(), {"before.ready", "after.ready", "adopt", "accepted"});
        }
        EXPECT_EQ(log, expected);
    }
}

TEST(StepParticipants, AThrowingSupportNoticeEndsTheRunAfterTheSupportDiscards)
{
    // A throwing Stage notice leaves the attempt by the exception path: the stage support is discarded, no
    // rejection is observed, and the host holds its accepted support.  A throwing Endpoint notice takes the
    // gate's failure path: the candidate discard presented on the endpoint support, its discard, then the stage
    // support's.
    for (const auto role : {ts::AttemptSupportRole::Stage, ts::AttemptSupportRole::Endpoint}) {
        SCOPED_TRACE(static_cast<int>(role));
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        ToySetup setup;
        setup.participants = {{std::make_shared<ThrowingSupportObserver>(role), ts::StepParticipantOrder::AfterBase}};
        setup.catch_thrown = true;
        const auto run = runToy(ts::test::schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5), provider, 1, setup);
        EXPECT_EQ(run.thrown, "support notice");
        const Calls expected = role == ts::AttemptSupportRole::Stage
            ? Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                    "support epoch=1 stage attempt=0 correction=0", "discard"}
            : Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                    "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "stage attempt=0", "correction",
                    "endpoint", "endpoint.transfer", "support epoch=2 endpoint attempt=0 correction=0", "discarded",
                    "endpoint.discard", "discard"};
        EXPECT_EQ(log, expected);
        EXPECT_EQ(run.final_factory, run.initial_factory);
        EXPECT_EQ(run.clock_after, run.clock_before);
        EXPECT_EQ(run.u, (std::vector<double>{1., 1., 1., 1.}));
    }
}

TEST(StepParticipants, AControllerCountsItsRetriesApartFromTheProposalsAndCorrectionsOfAStep)
{
    // Under a controller, a proposal and a correction open the step's next attempt with no controller decision;
    // a correction refused as Reject goes to the controller, whose retry is announced (on_dt_updated) with the
    // controller's attempt count, which neither the proposal nor the correction advanced.  The solve ordinal, the
    // request level's attempt word, counts every attempt opened in the step.  The retry, shorter than the
    // proposal, ends it.
    Calls log;
    auto provider = std::make_shared<ToyProvider>(log);
    provider->refuse_request = [](const ts::AttemptSupportRequest& request) -> std::optional<ts::AttemptRefusal> {
        if (request.level.prospective_attempt != 0u || request.level.prospective_accepted_step != 1u) {
            return std::nullopt;
        }
        return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Propose,
                                  .observed_as = ts::StepRejectReason::CutTopologyChanged,
                                  .message = "contact", .proposed_interval = 0.08};
    };
    int corrections = 0;
    provider->correct = [&]() -> std::optional<ts::AttemptRefusal> {
        switch (corrections++) {
            case 0:
                return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Correct,
                                          .observed_as = ts::StepRejectReason::ErrorTooLarge};
            case 1:
                return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Reject,
                                          .observed_as = ts::StepRejectReason::ErrorTooLarge, .message = "bound"};
            default:
                return std::nullopt;
        }
    };
    auto options = ts::test::schemeOptions(ts::SchemeKind::BackwardEuler);
    const auto controller = halvingController();
    options.step_controller = controller;
    const auto run = runToy(options, provider, 1, {.max_steps = 4});
    ASSERT_TRUE(run.report.success) << run.report.message;
    const Calls first_step{"request step=1 attempt=0 correction=0 proposed=0 controlled=1 dt=0.1", "start dt=0.1",
                           "rejected CutTopologyChanged dt=0.1",
                           "request step=1 attempt=1 correction=0 proposed=1 controlled=1 dt=0.08",
                           "support epoch=1 stage attempt=1 correction=0", "start dt=0.08", "stage attempt=1",
                           "correction", "discarded", "rejected ErrorTooLarge dt=0.08", "discard",
                           "request step=1 attempt=2 correction=1 proposed=1 controlled=1 dt=0.08",
                           "support epoch=2 stage attempt=2 correction=1", "start dt=0.08", "stage attempt=2",
                           "correction", "discarded", "rejected ErrorTooLarge dt=0.08", "discard",
                           "dt old=0.08 new=0.04 step=0 attempt=0",
                           "request step=1 attempt=3 correction=0 proposed=0 controlled=1 dt=0.04",
                           "support epoch=3 stage attempt=3 correction=0", "start dt=0.04", "stage attempt=3",
                           "correction", "endpoint", "dt old=0.1 new=0.04 step=0 attempt=1", "adopt", "accepted",
                           "request step=2 attempt=0 correction=0 proposed=0 controlled=1 dt=0.04",
                           "support epoch=4 stage attempt=0 correction=0"};
    ASSERT_GE(log.size(), first_step.size());
    EXPECT_EQ(Calls(log.begin(), log.begin() + static_cast<std::ptrdiff_t>(first_step.size())), first_step);
    const auto rejections = controller->rejections();
    ASSERT_EQ(rejections.size(), 1u);
    EXPECT_EQ(rejections[0].info.attempt_index, 0);
    EXPECT_EQ(rejections[0].info.dt, 0.08);
    EXPECT_TRUE(rejections[0].info.nonlinear_converged);
    EXPECT_EQ(rejections[0].reason, ts::StepRejectReason::ErrorTooLarge);
    const auto acceptances = controller->acceptances();
    ASSERT_GE(acceptances.size(), 2u);
    EXPECT_EQ(acceptances[0].info.attempt_index, 1);
    EXPECT_EQ(acceptances[0].info.dt, 0.04);
    EXPECT_EQ(acceptances[1].info.attempt_index, 0);
}

TEST(StepParticipants, AControllerThatExhaustsItsRetriesEndsTheRunWithTheRefusalAndItsDecision)
{
    Calls log;
    auto provider = std::make_shared<ToyProvider>(log);
    provider->correct = []() -> std::optional<ts::AttemptRefusal> {
        return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Reject,
                                  .observed_as = ts::StepRejectReason::ErrorTooLarge, .message = "bound"};
    };
    auto options = ts::test::schemeOptions(ts::SchemeKind::BackwardEuler);
    const auto controller = halvingController(1);
    options.step_controller = controller;
    const auto run = runToy(options, provider, 1);
    EXPECT_FALSE(run.report.success);
    EXPECT_EQ(run.report.steps_taken, 0);
    EXPECT_EQ(run.report.message, "bound: rejected: error too large");
    EXPECT_EQ(log, (Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=1 dt=0.1",
                          "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "stage attempt=0",
                          "correction", "discarded", "rejected ErrorTooLarge dt=0.1", "discard",
                          "dt old=0.1 new=0.05 step=0 attempt=0",
                          "request step=1 attempt=1 correction=0 proposed=0 controlled=1 dt=0.05",
                          "support epoch=2 stage attempt=1 correction=0", "start dt=0.05", "stage attempt=1",
                          "correction", "discarded", "rejected ErrorTooLarge dt=0.05", "discard"}));
    EXPECT_EQ(controller->rejections().size(), 2u);
    EXPECT_EQ(run.final_factory, run.initial_factory);
    EXPECT_EQ(run.clock_after, run.clock_before);
}

TEST(StepParticipants, AControllerDecidesARefusalBeforeTheSupportOnTheAcceptedHost)
{
    // Source B under a controller: the refused attempt is opened and rejected on the host's accepted support with
    // the request clock, and the controller sees it at the request step, unconverged.
    Calls log;
    auto provider = std::make_shared<ToyProvider>(log);
    provider->refuse_request = [refused = false](const ts::AttemptSupportRequest&) mutable
        -> std::optional<ts::AttemptRefusal> {
        if (std::exchange(refused, true)) return std::nullopt;
        return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Reject,
                                  .observed_as = ts::StepRejectReason::CutTopologyChanged, .message = "conflict"};
    };
    auto options = ts::test::schemeOptions(ts::SchemeKind::BackwardEuler);
    const auto controller = halvingController();
    options.step_controller = controller;
    const auto run = runToy(options, provider, 1, {.max_steps = 2});
    ASSERT_TRUE(run.report.success) << run.report.message;
    const Calls first_step{"request step=1 attempt=0 correction=0 proposed=0 controlled=1 dt=0.1", "start dt=0.1",
                           "rejected CutTopologyChanged dt=0.1", "dt old=0.1 new=0.05 step=0 attempt=0",
                           "request step=1 attempt=1 correction=0 proposed=0 controlled=1 dt=0.05",
                           "support epoch=1 stage attempt=1 correction=0", "start dt=0.05", "stage attempt=1",
                           "correction", "endpoint", "dt old=0.1 new=0.05 step=0 attempt=1", "adopt", "accepted"};
    ASSERT_GE(log.size(), first_step.size());
    EXPECT_EQ(Calls(log.begin(), log.begin() + static_cast<std::ptrdiff_t>(first_step.size())), first_step);
    const auto rejections = controller->rejections();
    ASSERT_EQ(rejections.size(), 1u);
    EXPECT_EQ(rejections[0].info.attempt_index, 0);
    EXPECT_EQ(rejections[0].info.dt, 0.1);
    EXPECT_FALSE(rejections[0].info.nonlinear_converged);
    EXPECT_EQ(rejections[0].reason, ts::StepRejectReason::CutTopologyChanged);
}

TEST(StepParticipants, TheTimeLoopsOwnRejectionOfABoundAttemptIsObservedOnTheStageAndRetried)
{
    // Source F: a ready hook rejects the bound attempt's candidate.  The time loop observes the rejection with
    // its own sequence on the stage support (the candidate discard presented on the endpoint support while one
    // exists, then the endpoint support's discard), its controller decides at the solve step, and the attempt
    // is unbound and its stage support discarded before the controller's retry opens the next one.
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(static_cast<int>(scheme));
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        auto options = ts::test::schemeOptions(scheme, 0.5);
        const auto controller = halvingController();
        options.step_controller = controller;
        ToySetup setup;
        setup.max_steps = 2;
        int ready = 0;
        setup.base.on_step_candidate_ready = [&](ts::TimeHistory& h, const ts::NewtonReport&)
            -> std::optional<ts::StepRejectReason> {
            log.push_back("ready dt=" + svmp::FE::LogRecord::shortestReal(h.dt()));
            if (ready++ == 0) return ts::StepRejectReason::ErrorTooLarge;
            return std::nullopt;
        };
        const auto run = runToy(options, provider, 1, setup);
        ASSERT_TRUE(run.report.success) << run.report.message;
        const bool interior = scheme == ts::SchemeKind::GeneralizedAlpha;
        const Calls first_step = interior
            ? Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=1 dt=0.1",
                    "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "stage attempt=0", "correction",
                    "endpoint", "endpoint.transfer", "support epoch=2 endpoint attempt=0 correction=0",
                    "ready dt=0.1", "discarded", "endpoint.discard", "rejected ErrorTooLarge dt=0.1",
                    "dt old=0.1 new=0.05 step=0 attempt=0", "discard",
                    "request step=1 attempt=1 correction=0 proposed=0 controlled=1 dt=0.05",
                    "support epoch=3 stage attempt=1 correction=0", "start dt=0.05", "stage attempt=1", "correction",
                    "endpoint", "endpoint.transfer", "support epoch=4 endpoint attempt=1 correction=0",
                    "ready dt=0.05", "dt old=0.1 new=0.05 step=0 attempt=1", "endpoint.adopt", "accepted"}
            : Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=1 dt=0.1",
                    "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "stage attempt=0", "correction",
                    "endpoint", "ready dt=0.1", "discarded", "rejected ErrorTooLarge dt=0.1",
                    "dt old=0.1 new=0.05 step=0 attempt=0", "discard",
                    "request step=1 attempt=1 correction=0 proposed=0 controlled=1 dt=0.05",
                    "support epoch=2 stage attempt=1 correction=0", "start dt=0.05", "stage attempt=1", "correction",
                    "endpoint", "ready dt=0.05", "dt old=0.1 new=0.05 step=0 attempt=1", "adopt", "accepted"};
        ASSERT_GE(log.size(), first_step.size());
        EXPECT_EQ(Calls(log.begin(), log.begin() + static_cast<std::ptrdiff_t>(first_step.size())), first_step);
        const auto rejections = controller->rejections();
        ASSERT_EQ(rejections.size(), 1u);
        EXPECT_EQ(rejections[0].info.attempt_index, 0);
        EXPECT_EQ(rejections[0].info.dt, 0.1);
        EXPECT_TRUE(rejections[0].info.nonlinear_converged);
        EXPECT_EQ(rejections[0].reason, ts::StepRejectReason::ErrorTooLarge);
    }
}

TEST(StepParticipants, AThrowingHookOfABoundAttemptRestoresTheAcceptedSupport)
{
    // An exception from a hook of a bound attempt propagates after the stage support's discard; the host then
    // holds its accepted algebra, clock and state.
    for (const bool at_stage : {false, true}) {
        SCOPED_TRACE(at_stage);
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        ToySetup setup;
        setup.catch_thrown = true;
        if (at_stage) {
            setup.base.on_candidate_stage = [](const ts::CandidateStageObservation&) {
                throw std::runtime_error("hook");
            };
        } else {
            setup.base.on_step_start = [](const ts::TimeHistory&) { throw std::runtime_error("hook"); };
        }
        const auto run = runToy(ts::test::schemeOptions(ts::SchemeKind::BackwardEuler), provider, 1, setup);
        EXPECT_EQ(run.thrown, "hook");
        const Calls expected = at_stage
            ? Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                    "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "stage attempt=0", "discarded",
                    "discard"}
            : Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                    "support epoch=1 stage attempt=0 correction=0", "start dt=0.1", "discard"};
        EXPECT_EQ(log, expected);
        EXPECT_EQ(run.final_factory, run.initial_factory);
        EXPECT_EQ(run.clock_after, run.clock_before);
        EXPECT_EQ(run.u, (std::vector<double>{1., 1., 1., 1.}));
    }
}

TEST(StepParticipants, ABoundAttemptIsSolvedOnTheIntervalItsSupportWasBuiltFor)
{
    // On a decimal clock the end e = fl(t + dt_r) of a non-terminal attempt is not t + dt_r: the request level
    // carries the request step dt_r, and the attempt is solved on [t, e] with the terminal rule of that interval,
    // here dt_s = fl(e - t) (below dt_r with no absorption fraction; above it with one).
    struct Case {
        double t0;
        double fraction;
        double end;
        double dt_s;
    };
    for (const auto& c : {Case{0.7, 0.0, 0.7999999999999999, 0.09999999999999998},
                          Case{0.2, 1.e-2, 0.30000000000000004, 0.10000000000000003}}) {
        SCOPED_TRACE(c.t0);
        ASSERT_EQ(ts::test::bits(c.t0 + 0.1), ts::test::bits(c.end));
        ASSERT_EQ(ts::test::bits(c.end - c.t0), ts::test::bits(c.dt_s));
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        auto options = ts::test::schemeOptions(ts::SchemeKind::BackwardEuler);
        options.last_step_absorb_fraction = c.fraction;
        const auto run = runToy(options, provider, 2, {.t0 = c.t0, .max_steps = 1});
        ASSERT_GE(log.size(), 3u);
        EXPECT_EQ(Calls(log.begin(), log.begin() + 3),
                  (Calls{"request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1",
                         "support epoch=1 stage attempt=0 correction=0",
                         "start dt=" + svmp::FE::LogRecord::shortestReal(c.dt_s)}));
        EXPECT_EQ(run.step, 1);
        EXPECT_EQ(ts::test::bits(run.time), ts::test::bits(c.end));
        ASSERT_FALSE(run.dt_history.empty());
        EXPECT_EQ(ts::test::bits(run.dt_history.front()), ts::test::bits(c.dt_s));
    }
}

TEST(StepParticipants, AProviderAloneIsRefusedAtItsFirstAttemptUnderAnIntegratorThatIssuesNoLevel)
{
    // A provider that observes no candidate stage, with no other observer: under an integrator whose issued row
    // observes its attempts the run solves; under any other the run passes its start and is refused by the
    // request level of its first attempt, before any support request, install or notice.  (VSVO-BDF without a
    // controller is refused before, by the time loop's option checks.)
    for (const auto scheme : ts::test::kSchemeKinds) {
        SCOPED_TRACE(static_cast<int>(scheme));
        Calls log;
        auto provider = std::make_shared<ToyProvider>(log);
        provider->observe_stages = false;
        const auto options = ts::test::schemeOptions(scheme, 0.5);
        if (ts::test::issuedRow(scheme).capabilities.observation_available) {
            const auto run = runToy(options, provider, 1);
            EXPECT_TRUE(run.report.success) << run.report.message;
            ASSERT_FALSE(log.empty());
            EXPECT_EQ(log.front(), "request step=1 attempt=0 correction=0 proposed=0 controlled=0 dt=0.1");
            continue;
        }
        const auto run = runToy(options, provider, 1, {.catch_thrown = true});
        const char* refusal = scheme == ts::SchemeKind::VSVO_BDF
            ? "TimeLoop: VSVO_BDF requires a step_controller"
            : "nextAttemptTimeLevel: the scheme issues no time level for its attempts";
        EXPECT_NE(run.thrown.find(refusal), std::string::npos) << run.thrown;
        EXPECT_TRUE(log.empty());
        EXPECT_EQ(run.final_factory, run.initial_factory);
        EXPECT_EQ(run.clock_after, run.clock_before);
    }
}
