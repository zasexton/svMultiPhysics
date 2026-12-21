/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FESystemHandle.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/SystemCollectives.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/StepContext.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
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
    out.field = out.system->addField(svmp::FE::systems::FieldSpec{
        .name = "s",
        .space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1),
        .components = 1});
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
// that is not a complete exact-capture level of temporal order one, a level
// whose times or parameters disagree, a stamp whose base words are not the
// live mesh's, and a level of another attempt; the field-layout and label
// revisions may advance.  On a tetrahedron and on a quadrilateral.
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
        const auto make = [&] {
            return ts::AttemptStageParticipant(
                {.system = on_quad ? quad.system.get() : tetra.system.get(),
                 .armed = true,
                 .state_size = 4,
                 .captured_fields = {on_quad ? quad.field : tetra.field},
                 .boundary_fingerprint = [](const svmp::FE::assembly::IMeshAccess&) { return std::uint64_t{9u}; },
                 .identity_factor = 512.0,
                 .texts = kCaptureTexts,
                 .slice_texts = kCaptureSliceTexts});
        };
        const auto capture = [&](ts::CandidateStageObservation observation) {
            auto participant = make();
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
    ts::AttemptStageParticipant participant({.system = run.system.get(),
                                             .armed = true,
                                             .state_size = 4,
                                             .captured_fields = {run.field},
                                             .boundary_fingerprint =
                                                 [&](const svmp::FE::assembly::IMeshAccess&) {
                                                     ++calls;
                                                     return live;
                                                 },
                                             .identity_factor = 512.0,
                                             .texts = kCaptureTexts,
                                             .slice_texts = kCaptureSliceTexts});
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
