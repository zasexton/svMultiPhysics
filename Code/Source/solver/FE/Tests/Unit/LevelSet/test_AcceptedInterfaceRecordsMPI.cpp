/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/AcceptedInterfaceRecords.h"

#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"
#include "Tests/Support/SnapshotSystemFixture.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <gtest/gtest.h>

#include <mpi.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace {

namespace level_set = svmp::FE::level_set;
namespace quad_cut = svmp::FE::testing::quad_cut;
namespace ts = svmp::FE::timestepping;

// The two-sided participant agrees, at construction, on whether the run's
// integrator observes every attempt: when the ranks' answers differ every rank
// refuses with the owner's text, before any declaration is read for arming.
TEST(TwoSidedStagesMPI, TheParticipantRefusesAnObservationThatDiffersAcrossRanks)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    auto s = quad_cut::quadSystem([](svmp::FE::systems::FESystem& system) {
        const auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
        (void)system.addField(svmp::FE::systems::FieldSpec{.name = "s", .space = scalar, .components = 1});
        system.setup();
    });
    const level_set::TwoSidedStageParticipantTexts texts{.coverage_differs = "coverage differs",
                                                         .support_differs = "support differs",
                                                         .unsupported = "unsupported"};
    ts::CandidateStageContext context{.system = s.system.get()};
    context.run.comm = svmp::FE::systems::CollectiveCommunicator(MPI_COMM_WORLD);
    const auto observed = ts::test::issuedRow(ts::SchemeKind::BackwardEuler).capabilities;
    const auto unobserved = ts::test::issuedRow(ts::SchemeKind::BDF2).capabilities;
    ASSERT_NE(observed.observation_available, unobserved.observation_available);
    context.run.transient_scheme.stage_capabilities = rank == 0 ? observed : unobserved;
    try {
        const level_set::TwoSidedStageParticipant participant(context, texts);
        ADD_FAILURE() << "rank " << rank << " accepted a rank-divergent observation";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "support differs");
    }
    // The same answer on every rank: an unarmed participant.
    context.run.transient_scheme.stage_capabilities = observed;
    const level_set::TwoSidedStageParticipant agreed(context, texts);
    EXPECT_FALSE(agreed.armed());
}

} // namespace
