/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Physics/Formulations/NavierStokes/FreeSurface/AcceptedFunctionalRecorder.h"

#include "FE/Core/LogRecord.h"
#include "FE/Core/RankLog.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Tests/Support/CapturedLogLines.h"

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace {

using svmp::Physics::formulations::navier_stokes::free_surface::acceptedFunctionalDeclarationContentKey;
using svmp::Physics::formulations::navier_stokes::free_surface::AcceptedFreeSurfaceDiscreteFunctionalState;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceBackwardEulerKineticWorkState;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalDeclaration;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalHistoryRecord;
using svmp::Physics::formulations::navier_stokes::free_surface::kineticWorkBindingFailure;
using svmp::Physics::formulations::navier_stokes::free_surface::kineticWorkBindingRecord;

FreeSurfaceDiscreteFunctionalDeclaration declaration()
{
    FreeSurfaceDiscreteFunctionalDeclaration result{};
    result.interface_marker = 4;
    result.level_set_field = 2;
    result.velocity_field = 0;
    result.geometry_domain_id = "liquid";
    result.parameters.surface_tension = 0.07;
    result.parameters.volume_multiplier = 1.0;
    result.owner_component = "test";
    return result;
}

/// A second declaration, on another interface.
FreeSurfaceDiscreteFunctionalDeclaration secondDeclaration()
{
    auto result = declaration();
    result.interface_marker = 5;
    return result;
}

/// An accepted state, with kinetic work from the previous revision to the
/// endpoint revision of @p work when it is given.
AcceptedFreeSurfaceDiscreteFunctionalState acceptedState(
    std::optional<std::pair<std::uint64_t, std::uint64_t>> work = std::nullopt)
{
    AcceptedFreeSurfaceDiscreteFunctionalState result{};
    if (work.has_value()) {
        result.backward_euler_kinetic_work = FreeSurfaceBackwardEulerKineticWorkState{
            .previous_velocity_revision = work->first,
            .endpoint_velocity_revision = work->second,
        };
    }
    return result;
}

/// The history record of @p step for @p declared, with kinetic work whose
/// endpoint revision is @p endpoint_revision when it is given.
FreeSurfaceDiscreteFunctionalHistoryRecord historyRecord(
    std::uint64_t step,
    FreeSurfaceDiscreteFunctionalDeclaration declared,
    std::optional<std::uint64_t> endpoint_revision = std::nullopt)
{
    FreeSurfaceDiscreteFunctionalHistoryRecord result{};
    result.accepted_step = step;
    result.accepted_time = 0.05 * static_cast<double>(step);
    result.dt = 0.05;
    result.declaration = std::move(declared);
    if (endpoint_revision.has_value()) {
        result.backward_euler_kinetic_work = FreeSurfaceBackwardEulerKineticWorkState{
            .previous_velocity_revision = *endpoint_revision,
            .endpoint_velocity_revision = *endpoint_revision,
        };
    }
    return result;
}

/// kineticWorkBindingFailure on owned inputs.
std::string bindingFailure(
    std::uint64_t accepted_step,
    double dt,
    const std::vector<AcceptedFreeSurfaceDiscreteFunctionalState>& states,
    const std::vector<FreeSurfaceDiscreteFunctionalHistoryRecord>& history,
    const std::vector<FreeSurfaceDiscreteFunctionalDeclaration>& declarations)
{
    return kineticWorkBindingFailure(accepted_step, dt, states, history, declarations);
}

} // namespace

TEST(AcceptedFunctionalRecorder, ContentKeyIsDeterministicAndSeesTheDeclaredContent)
{
    const auto base = declaration();
    const auto key = acceptedFunctionalDeclarationContentKey(base);
    EXPECT_EQ(acceptedFunctionalDeclarationContentKey(declaration()), key);

    std::set<std::uint64_t> keys{key};
    auto marker = base;
    marker.interface_marker = 5;
    keys.insert(acceptedFunctionalDeclarationContentKey(marker));
    auto field = base;
    field.level_set_field = 7;
    keys.insert(acceptedFunctionalDeclarationContentKey(field));
    auto domain = base;
    domain.geometry_domain_id = "gas";
    keys.insert(acceptedFunctionalDeclarationContentKey(domain));
    auto tension = base;
    tension.parameters.surface_tension = 0.0725;
    keys.insert(acceptedFunctionalDeclarationContentKey(tension));
    auto wall = base;
    wall.parameters.young_wall_coefficients.push_back({});
    wall.parameters.young_wall_coefficients.back().boundary_marker = 2;
    keys.insert(acceptedFunctionalDeclarationContentKey(wall));
    EXPECT_EQ(keys.size(), 6u);
}

TEST(AcceptedFunctionalRecorder, ContentKeyTreatsSignedZeroAsZero)
{
    auto positive = declaration();
    positive.parameters.surface_tension = 0.0;
    auto negative = declaration();
    negative.parameters.surface_tension = -0.0;
    EXPECT_EQ(acceptedFunctionalDeclarationContentKey(positive),
              acceptedFunctionalDeclarationContentKey(negative));
}

TEST(AcceptedFunctionalRecorder, ContentKeySeesTheOwnerAndTheCapillaryMethod)
{
    const auto key = acceptedFunctionalDeclarationContentKey(declaration());
    auto owner = declaration();
    owner.owner_component = "another owner";
    EXPECT_NE(acceptedFunctionalDeclarationContentKey(owner), key);
    auto method = declaration();
    method.capillary_balance_method =
        FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity;
    EXPECT_NE(acceptedFunctionalDeclarationContentKey(method), key);
    EXPECT_NE(key, 0u);
}

// The reason of map entry R2.113 each rank computes, without collectives:
// every reason a rank can name, the empty reason of a step that binds or
// carries no kinetic work, a history that is not whole groups (the last
// records are checked for alignment, not the group count) and the last
// failing state naming the reason.
TEST(AcceptedFunctionalRecorder, KineticWorkBindingFailureNamesEachLocalReason)
{
    const std::vector<FreeSurfaceDiscreteFunctionalDeclaration> one{declaration()};
    const std::vector<FreeSurfaceDiscreteFunctionalDeclaration> two{declaration(), secondDeclaration()};
    const auto work = [](std::uint64_t previous, std::uint64_t endpoint) {
        return acceptedState(std::pair{previous, endpoint});
    };
    auto moved = declaration();
    moved.owner_component = "another owner";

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
    const std::vector<FreeSurfaceDiscreteFunctionalDeclaration> one{declaration()};
    const std::vector<FreeSurfaceDiscreteFunctionalDeclaration> two{declaration(), secondDeclaration()};
    const auto work = [] { return acceptedState(std::pair{std::uint64_t{7u}, std::uint64_t{8u}}); };
    auto moved = declaration();
    moved.owner_component = "another owner";
    const bool printing_rank = svmp::FE::rank_log::oopShouldLog();
    const auto print = [](std::uint64_t step, const std::string& reason) {
        svmp::FE::logRecord(kineticWorkBindingRecord(step, reason));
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
