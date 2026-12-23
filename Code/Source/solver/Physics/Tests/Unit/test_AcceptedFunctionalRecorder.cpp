/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"

#include "FE/Core/LogRecord.h"
#include "FE/Core/RankLog.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "FE/Tests/Support/SnapshotSystemFixture.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace {

using svmp::FE::level_set::FunctionalGroupDeclaration;
using svmp::FE::level_set::FunctionalGroupRecord;

/// The module's data of how its records are evaluated (the binding group and reasons, the binding layout).
const svmp::FE::level_set::FunctionalGroupEvaluation& evaluation()
{
    return svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().evaluation;
}

FunctionalGroupDeclaration declaration()
{
    return svmp::Physics::test::FunctionalGroupDeclarationBuilder(4, 2, "liquid", "test")
        .velocityField(0)
        .coefficient("surface_tension", svmp::FE::Real{0.07})
        .coefficient("volume_multiplier", svmp::FE::Real{1.0})
        .build();
}

FunctionalGroupDeclaration secondDeclaration()
{
    auto result = declaration();
    result.interface.interface_marker = 5;
    return result;
}

FunctionalGroupRecord acceptedState(
    std::optional<std::pair<std::uint64_t, std::uint64_t>> work = std::nullopt)
{
    svmp::Physics::test::FunctionalGroupRecordBuilder result(declaration(), {});
    if (work.has_value()) {
        result.group("endpoint_difference")
            .set("backward_euler_previous_velocity_revision", work->first)
            .set("backward_euler_endpoint_velocity_revision", work->second);
    }
    return result.build();
}

FunctionalGroupRecord historyRecord(
    std::uint64_t step,
    FunctionalGroupDeclaration declared,
    std::optional<std::uint64_t> endpoint_revision = std::nullopt)
{
    svmp::Physics::test::FunctionalGroupRecordBuilder states(std::move(declared), {});
    if (endpoint_revision.has_value()) {
        states.group("endpoint_difference")
            .set("backward_euler_previous_velocity_revision", *endpoint_revision)
            .set("backward_euler_endpoint_velocity_revision", *endpoint_revision);
    }
    auto result = states.build();
    result.stamp = {.step = step, .time = 0.05 * static_cast<double>(step), .dt = 0.05};
    return result;
}

std::string bindingFailure(
    std::uint64_t accepted_step,
    double dt,
    const std::vector<FunctionalGroupRecord>& states,
    const std::vector<FunctionalGroupRecord>& history,
    const std::vector<FunctionalGroupDeclaration>& declarations)
{
    return svmp::FE::level_set::endpointWorkBindingFailure(accepted_step, dt, states, history, declarations,
                                                           evaluation().endpoint_difference, evaluation().binding);
}

} // namespace

// The reason of map entry R2.113 each rank computes, without collectives:
// every reason a rank can name, the empty reason of a step that binds or
// carries no kinetic work, a history that is not whole groups (the last
// records are checked for alignment, not the group count) and the last
// failing state naming the reason.
TEST(AcceptedFunctionalRecorder, KineticWorkBindingFailureNamesEachLocalReason)
{
    const std::vector<FunctionalGroupDeclaration> one{declaration()};
    const std::vector<FunctionalGroupDeclaration> two{declaration(), secondDeclaration()};
    const auto work = [](std::uint64_t previous, std::uint64_t endpoint) {
        return acceptedState(std::pair{previous, endpoint});
    };
    auto moved = declaration();
    moved.owner = "another owner";

    // No state carries kinetic work.
    EXPECT_EQ(bindingFailure(2u, 0.05, {acceptedState()}, {historyRecord(1u, declaration(), 9u)}, one), "");
    // A zero step length: equal revisions bind, distinct ones do not.
    EXPECT_EQ(bindingFailure(0u, 0.0, {work(7u, 7u)}, {}, one), "");
    EXPECT_EQ(bindingFailure(0u, 0.0, {work(7u, 8u)}, {}, one),
              "zero_duration_baseline_with_distinct_velocity_endpoints");
    // No accepted history.
    EXPECT_EQ(bindingFailure(1u, 0.05, {work(7u, 8u)}, {}, one), "no_previously_accepted_endpoint");
    // A replay of the latest step names no reason.
    EXPECT_EQ(bindingFailure(1u, 0.05, {work(7u, 8u)}, {historyRecord(1u, declaration(), 9u)}, one), "");
    // Fewer records than declarations.
    EXPECT_EQ(bindingFailure(2u, 0.05, {work(7u, 8u), work(7u, 8u)}, {historyRecord(1u, declaration(), 7u)}, two),
              "incomplete_accepted_functional_history");
    // The latest record holds another declaration.
    EXPECT_EQ(bindingFailure(2u, 0.05, {work(7u, 8u)}, {historyRecord(1u, moved, 7u)}, one),
              "latest_accepted_group_not_declaration_aligned");
    // Three records for two declarations: the last two are not one group.
    EXPECT_EQ(bindingFailure(3u, 0.05, {work(7u, 8u), work(7u, 8u)},
                             {historyRecord(1u, declaration(), 7u), historyRecord(1u, secondDeclaration(), 7u),
                              historyRecord(2u, declaration(), 7u)},
                             two),
              "latest_accepted_group_not_declaration_aligned");
    // The latest record has no kinetic work.
    EXPECT_EQ(bindingFailure(2u, 0.05, {work(7u, 8u)}, {historyRecord(1u, declaration())}, one),
              "previous_endpoint_without_kinetic_work");
    // The previous revision is not the recorded endpoint revision, or is.
    EXPECT_EQ(bindingFailure(2u, 0.05, {work(7u, 8u)}, {historyRecord(1u, declaration(), 9u)}, one),
              "previous_velocity_differs_from_recorded_endpoint");
    EXPECT_EQ(bindingFailure(2u, 0.05, {work(7u, 8u)}, {historyRecord(1u, declaration(), 7u)}, one), "");
    // Two failing states: the later one names the reason.
    EXPECT_EQ(bindingFailure(2u, 0.05, {work(7u, 8u), work(7u, 8u)},
                             {historyRecord(1u, declaration()), historyRecord(1u, secondDeclaration(), 9u)}, two),
              "previous_velocity_differs_from_recorded_endpoint");
}

// Byte golden of map entry R2.113 for each of its seven reasons, built and
// printed without collectives (scope root): every rank computes the reason of
// each case and prints the record; for the failure on another rank the
// printing rank binds and every other rank cannot.  The printing rank prints
// the seven lines, any other rank none, and the console line after them keeps
// the precision set before them.  The lines equal the recorder's own (each
// case is the recorder step that printed the same line); the incomplete
// history, which no recorder run with one declaration reaches, keeps their
// frame.  A mismatch on any rank fails the test on every rank.
TEST(AcceptedFunctionalRecorderMPI, KineticWorkBindingRecordPrintsEachReasonOnTheRoot)
{
    if (svmp::FE::rank_log::oopTraceEnabled()) {
        GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
    }
    const std::vector<FunctionalGroupDeclaration> one{declaration()};
    const std::vector<FunctionalGroupDeclaration> two{declaration(), secondDeclaration()};
    const auto work = [] { return acceptedState(std::pair{std::uint64_t{7u}, std::uint64_t{8u}}); };
    auto moved = declaration();
    moved.owner = "another owner";
    const bool printing_rank = svmp::FE::rank_log::oopShouldLog();
    const auto print = [](std::uint64_t step, const std::string& reason) {
        svmp::FE::logRecord(svmp::FE::renderRecord(evaluation().binding_layout,
                                                   svmp::FE::level_set::endpointWorkBindingValues(step, reason),
                                                   /*root_only=*/true));
    };
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        print(0u, bindingFailure(0u, 0.0, {work()}, {}, one));
        print(1u, bindingFailure(1u, 0.05, {work()}, {}, one));
        print(2u, bindingFailure(2u, 0.05, {work()}, {historyRecord(1u, declaration(), 9u)}, one));
        print(5u, bindingFailure(5u, 0.05, {work()}, {historyRecord(4u, declaration())}, one));
        print(6u, printing_rank ? bindingFailure(6u, 0.05, {work()}, {historyRecord(5u, declaration(), 7u)}, one)
                                : bindingFailure(6u, 0.05, {work()}, {historyRecord(5u, declaration())}, one));
        print(7u, bindingFailure(7u, 0.05, {work()}, {historyRecord(6u, moved, 7u)}, one));
        print(8u, bindingFailure(8u, 0.05, {work(), work()}, {historyRecord(7u, declaration(), 7u)}, two));
    });
    std::vector<std::string> expected;
    if (printing_rank) {
        expected = {
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=0 "
                "reason=zero_duration_baseline_with_distinct_velocity_endpoints action=record_unbound_and_continue",
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=1 "
                "reason=no_previously_accepted_endpoint action=record_unbound_and_continue",
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=2 "
                "reason=previous_velocity_differs_from_recorded_endpoint action=record_unbound_and_continue",
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=5 "
                "reason=previous_endpoint_without_kinetic_work action=record_unbound_and_continue",
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=6 "
                "reason=failure_on_another_rank action=record_unbound_and_continue",
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=7 "
                "reason=latest_accepted_group_not_declaration_aligned action=record_unbound_and_continue",
            "[INFO] AcceptedFunctionalRecorder: backward-Euler kinetic work binding "
                "diagnostic=backward_euler_kinetic_work_binding status=unavailable accepted_step=8 "
                "reason=incomplete_accepted_functional_history action=record_unbound_and_continue",
            svmp::FE::test::kConsoleLineAfterPrecisionChange,
        };
    }
    EXPECT_EQ(lines, expected);
#if FE_HAS_MPI
    const svmp::FE::systems::CollectiveCommunicator world(MPI_COMM_WORLD);
#else
    const svmp::FE::systems::CollectiveCommunicator world;
#endif
    EXPECT_FALSE(svmp::FE::systems::collectiveAnyTrue(lines != expected, world))
        << "a rank printed lines other than its golden";
}

// The layout step of the records agrees the currency of the snapshots
// (OD-P1R-1 (b)): when the snapshot of one rank no longer matches its mesh,
// every rank refuses the layouts with the formulation's stale text, and no
// rank throws the cut context's own assertion while the others go on into the
// next collective.  Each rank holds the one-quadrilateral snapshot system with
// the declared group of its interface; the last rank's mesh then moves to
// other revisions (at one rank, the only rank's).  A rank whose outcome
// differs fails the test on every rank.  Registered at 2 ranks in
// Physics_Tests_MPI_2.
TEST(AcceptedFunctionalRecorderMPI, EveryRankRefusesTheLayoutsWhenOneRankHoldsAStaleSnapshot)
{
#if FE_HAS_MPI
    const svmp::FE::systems::CollectiveCommunicator world(MPI_COMM_WORLD);
#else
    const svmp::FE::systems::CollectiveCommunicator world;
#endif
    namespace FE = svmp::FE;
    auto s = FE::testing::quad_cut::quadSystem([](FE::systems::FESystem& system) {
        const auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Quad4, 1);
        const auto vector = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
        const auto velocity =
            system.addField(FE::systems::FieldSpec{.name = "u", .space = vector, .components = 2});
        const auto phi = system.addField(FE::systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
        auto declaration = svmp::Physics::test::FunctionalGroupDeclarationBuilder(107, phi, "liquid", "test")
                               .velocityField(velocity)
                               .coefficient("surface_tension", FE::Real{0.07})
                               .coefficient("volume_multiplier", FE::Real{1.0})
                               .build();
        (void)FE::test::capturedOutput(
            [&] { svmp::Physics::test::declareFunctionalGroup(system, std::move(declaration)); });
        system.setup();
    });
    ASSERT_EQ(s.interface_marker, 107);
    const auto outcome = [&]() -> std::string {
        try {
            return "records " + std::to_string(FE::level_set::functionalGroupLayouts(*s.system).size());
        } catch (const std::exception& error) {
            return error.what();
        }
    };
    const auto current = outcome();
    EXPECT_EQ(current, "records 1");
    if (world.rank() == world.size() - 1) {
        s.mesh->enableRevisionTracking(99u, 98u, 97u, 96u);
    }
    const auto stale = outcome();
    const std::string expected = "[svMultiPhysics::Application] Free-surface geometry snapshot is stale or incomplete "
                                 "on at least one rank for marker 107.";
    EXPECT_EQ(stale, expected);
    EXPECT_FALSE(FE::systems::collectiveAnyTrue(current != "records 1" || stale != expected, world))
        << "a rank's layouts differ from the agreed outcome";
}
