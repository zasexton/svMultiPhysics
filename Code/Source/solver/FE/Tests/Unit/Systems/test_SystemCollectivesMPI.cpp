/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Dofs/DofHandler.h"
#include "Core/FEException.h"
#include "Core/WordDigest.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "Tests/Unit/Systems/BoundaryReductionSparseReadVector.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/StepIntegration.h"

#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Mesh/Core/MeshComm.h"

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

namespace systems = svmp::FE::systems;

int worldRank()
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
}

int worldSize()
{
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
}

systems::CollectiveCommunicator world()
{
    return systems::CollectiveCommunicator(MPI_COMM_WORLD);
}

std::vector<std::uint64_t> sequence(std::size_t count)
{
    std::vector<std::uint64_t> words(count);
    for (std::size_t i = 0; i < count; ++i) {
        words[i] = 0x9e3779b97f4a7c15ull * (static_cast<std::uint64_t>(i) + 1u);
    }
    return words;
}

} // namespace

TEST(SystemCollectivesMPI, IdenticalSequencesAgreeOnEveryRank)
{
    EXPECT_TRUE(systems::collectiveCanonicalWordsAgree(sequence(0), world(), "empty"));
    EXPECT_TRUE(systems::collectiveCanonicalWordsAgree(sequence(5), world(), "short"));
    // Longer than one 4096-word comparison chunk.
    EXPECT_TRUE(systems::collectiveCanonicalWordsAgree(sequence(9000), world(), "long"));
}

TEST(SystemCollectivesMPI, OneDifferingWordFailsOnEveryRank)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    auto words = sequence(9000);
    if (worldRank() == worldSize() - 1) {
        words[4096 + 7] ^= 1u;  // second chunk
    }
    testing::internal::CaptureStderr();
    const bool agree = systems::collectiveCanonicalWordsAgree(
        words, world(), "unit context",
        systems::CanonicalWordsDisagreementReport{"[prefix]", "Words disagree", "unit_disagreement"});
    const std::string report = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(agree);
    const std::string expected_head =
        "[prefix] [R" + std::to_string(worldRank()) +
        "] Words disagree diagnostic=unit_disagreement context='unit context'"
        " local_word_count=9000 minimum_word_count=9000 maximum_word_count=9000"
        " differing_words_shown=1 [index=4103 ";
    EXPECT_EQ(report.rfind(expected_head, 0), 0u) << report;
}

TEST(SystemCollectivesMPI, DifferingLengthsFailOnEveryRank)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    auto words = sequence(12);
    if (worldRank() == 0) {
        words.resize(11);
    }
    testing::internal::CaptureStderr();
    const bool agree = systems::collectiveCanonicalWordsAgree(words, world(), "lengths");
    const std::string report = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(agree);
    EXPECT_NE(report.find("diagnostic=canonical_words_disagreement context='lengths'"),
              std::string::npos)
        << report;
    EXPECT_NE(report.find(" minimum_word_count=11 maximum_word_count=12"), std::string::npos)
        << report;
}

TEST(SystemCollectivesMPI, SingleRankCommunicatorAgreesWithoutCommunicating)
{
    auto words = sequence(3);
    words[0] += static_cast<std::uint64_t>(worldRank());
    EXPECT_TRUE(systems::collectiveCanonicalWordsAgree(
        words, systems::CollectiveCommunicator(MPI_COMM_SELF), "self"));
    EXPECT_TRUE(systems::collectiveCanonicalWordsAgree(words, systems::CollectiveCommunicator{}, "default"));
}

TEST(SystemCollectivesMPI, CommunicatorReadsRankAndSize)
{
    const auto comm = world();
    EXPECT_EQ(comm.rank(), worldRank());
    EXPECT_EQ(comm.size(), worldSize());
    EXPECT_EQ(comm.isParallel(), worldSize() > 1);
    const systems::CollectiveCommunicator self{};
    EXPECT_EQ(self.size(), 1);
    EXPECT_FALSE(self.isParallel());
}

TEST(SystemCollectivesMPI, MeshCommunicatorConvertsWithItsRankAndSize)
{
    const svmp::MeshComm mesh_world(MPI_COMM_WORLD);
    const systems::CollectiveCommunicator comm = mesh_world;
    EXPECT_EQ(comm.native(), MPI_COMM_WORLD);
    EXPECT_EQ(comm.rank(), worldRank());
    EXPECT_EQ(comm.size(), worldSize());
    const systems::CollectiveCommunicator self = svmp::MeshComm::self();
    EXPECT_EQ(self.native(), MPI_COMM_SELF);
    EXPECT_EQ(self.rank(), 0);
    EXPECT_EQ(self.size(), 1);

    // The collectives take the Mesh communicator directly.
    const int rank = worldRank();
    const int size = worldSize();
    EXPECT_EQ(systems::collectiveSumSize(2u, mesh_world),
              2u * static_cast<std::size_t>(size));
    EXPECT_EQ(systems::collectiveMaxDouble(0.5 + rank, mesh_world), 0.5 + (size - 1));
    EXPECT_EQ(systems::collectiveSumDouble(0.25, mesh_world),
              systems::collectiveSumDouble(0.25, world()));
}

TEST(SystemCollectivesMPI, StateViewCaptureCopiesAReplicatedStateOrThrows)
{
    const std::vector<svmp::FE::Real> values{1.0, -2.5, 3.25};
    systems::SystemStateView state;
    state.u = values;
    EXPECT_EQ(systems::captureFeOrderedVectorCollectively(state, world()), values);

    const systems::SystemStateView empty{};
    try {
        (void)systems::captureFeOrderedVectorCollectively(empty, world());
        FAIL() << "a state view without values must throw";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "[svMultiPhysics::Application] Could not collectively gather "
                  "FE-ordered state values.");
    }
}

TEST(SystemCollectivesMPI, ReductionsAgreeOnEveryRank)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    EXPECT_EQ(systems::collectiveAnyTrue(rank == size - 1, comm), true);
    EXPECT_EQ(systems::collectiveAnyTrue(false, comm), false);
    EXPECT_EQ(systems::collectiveMinDouble(1.5 + rank, comm), 1.5);
    const auto [minimum, maximum] =
        systems::collectiveMinMaxUint64(static_cast<std::uint64_t>(10 + rank), comm);
    EXPECT_EQ(minimum, 10u);
    EXPECT_EQ(maximum, static_cast<std::uint64_t>(10 + size - 1));
}

// An int minimum and maximum read through the double services, an every-rank
// flag read as the negation of collectiveAnyTrue of its negation, a sum of
// 0/1 flags tested against zero read as collectiveAnyTrue, and a count sum
// read through collectiveSumSize equal the raw reductions they stand for:
// every int is exact in a double, and the counts stay below 2^63.
TEST(SystemCollectivesMPI, IntAndCountAgreementsThroughTheServicesMatchTheRawReductions)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();

    const int value = rank == 0          ? std::numeric_limits<int>::min()
                      : rank == size - 1 ? std::numeric_limits<int>::max()
                                         : -rank;
    int raw_minimum = value;
    int raw_maximum = value;
    MPI_Allreduce(&value, &raw_minimum, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&value, &raw_maximum, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(static_cast<int>(systems::collectiveMinDouble(value, comm)), raw_minimum);
    EXPECT_EQ(static_cast<int>(systems::collectiveMaxDouble(value, comm)), raw_maximum);

    for (const bool everywhere : {true, false}) {
        const bool local = everywhere || rank != size - 1;
        int raw_all = local ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &raw_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        EXPECT_EQ(!systems::collectiveAnyTrue(!local, comm), raw_all != 0) << "everywhere " << everywhere;
    }

    for (const bool on_last_rank : {true, false}) {
        const bool local = on_last_rank && rank == size - 1;
        const int flag = local ? 1 : 0;
        int raw_flag_sum = 0;
        MPI_Allreduce(&flag, &raw_flag_sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        EXPECT_EQ(systems::collectiveAnyTrue(local, comm), raw_flag_sum != 0) << "on last rank " << on_last_rank;
    }

    const std::uint64_t count = (std::uint64_t{1} << 40u) + static_cast<std::uint64_t>(rank);
    std::uint64_t raw_sum = 0u;
    MPI_Allreduce(&count, &raw_sum, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(static_cast<std::uint64_t>(systems::collectiveSumSize(static_cast<std::size_t>(count), comm)),
              raw_sum);
}

TEST(SystemCollectivesMPI, PhaseFailureOnOneRankThrowsOnEveryRank)
{
    const auto comm = world();
    EXPECT_NO_THROW(systems::requireCollectivePhase(nullptr, comm, "failed unit phase", "ok"));
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    std::exception_ptr local_failure;
    if (worldRank() == 0) {
        local_failure = std::make_exception_ptr(std::invalid_argument("local"));
    }
    if (worldRank() == 0) {
        EXPECT_THROW(systems::requireCollectivePhase(local_failure, comm, "failed unit phase", "p1"),
                     std::invalid_argument);
    } else {
        try {
            systems::requireCollectivePhase(local_failure, comm, "failed unit phase", "p1");
            ADD_FAILURE() << "expected a remote-failure exception";
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()),
                      "[svMultiPhysics::Application] Another active FE communicator rank "
                      "failed unit phase 'p1'.");
        }
    }
}

TEST(SystemCollectivesMPI, SizeSumAndPreparationPhaseAgreeOnEveryRank)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    // Rank r contributes r + 1.
    EXPECT_EQ(systems::collectiveSumSize(static_cast<std::size_t>(rank + 1), comm),
              static_cast<std::size_t>(size * (size + 1) / 2));
    EXPECT_EQ(systems::collectiveSumSize(7u, systems::CollectiveCommunicator{}), 7u);

    EXPECT_NO_THROW(systems::requireCollectivePhasePreparation(nullptr, comm, "ok"));
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    std::exception_ptr local_failure;
    if (rank == size - 1) {
        local_failure = std::make_exception_ptr(std::invalid_argument("local"));
    }
    if (rank == size - 1) {
        EXPECT_THROW(systems::requireCollectivePhasePreparation(local_failure, comm, "p2"),
                     std::invalid_argument);
    } else {
        try {
            systems::requireCollectivePhasePreparation(local_failure, comm, "p2");
            ADD_FAILURE() << "expected a remote-failure exception";
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()),
                      "[svMultiPhysics::Application] Another active FE communicator rank "
                      "failed local preparation for collective phase 'p2'.");
        }
    }
}

TEST(SystemCollectivesMPI, LocalPhaseOutcomeIsAgreedOnEveryRank)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    const std::string_view owner = "UnitOwner";

    EXPECT_TRUE(systems::agreeOnLocalPhase(nullptr, true, comm, "all", owner));
    EXPECT_FALSE(systems::agreeOnLocalPhase(nullptr, rank != size - 1, comm, "one_unavailable", owner));
    EXPECT_FALSE(systems::agreeOnLocalPhase(nullptr, false, systems::CollectiveCommunicator{}, "single", owner));
    EXPECT_THROW((void)systems::agreeOnLocalPhase(
                     std::make_exception_ptr(std::invalid_argument("local")), true,
                     systems::CollectiveCommunicator{}, "single", owner),
                 std::invalid_argument);
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    std::exception_ptr local_failure;
    if (rank == 0) {
        local_failure = std::make_exception_ptr(std::invalid_argument("local"));
    }
    if (rank == 0) {
        EXPECT_THROW((void)systems::agreeOnLocalPhase(local_failure, true, comm, "p3", owner),
                     std::invalid_argument);
    } else {
        try {
            (void)systems::agreeOnLocalPhase(local_failure, true, comm, "p3", owner);
            ADD_FAILURE() << "expected a remote-failure exception";
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()),
                      "UnitOwner: another communicator rank rejected cut-context callback phase 'p3'");
        }
    }
}

TEST(SystemCollectivesMPI, MaximaAndIndexUnionCoverEveryRank)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    EXPECT_EQ(systems::collectiveMaxDouble(0.5 + rank, comm), 0.5 + (size - 1));

    // The span form, in place: each value's maximum over the ranks, with one
    // reduction; -infinity where no rank has a larger value.
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> values = {0.5 + rank, -0.5 - rank, -infinity, rank == size - 1 ? 7.0 : -infinity};
    systems::collectiveMaxDoubles(values, comm);
    EXPECT_EQ(values, (std::vector<double>{0.5 + (size - 1), -0.5, -infinity, 7.0}));
    // None, and a single rank: nothing is communicated, the values stay.
    systems::collectiveMaxDoubles(std::span<double>{}, comm);
    std::vector<double> own = {0.5 + rank, -infinity};
    systems::collectiveMaxDoubles(own, systems::CollectiveCommunicator(MPI_COMM_SELF));
    EXPECT_EQ(own, (std::vector<double>{0.5 + rank, -infinity}));

    const std::vector<svmp::FE::Real> left = {1.0, 2.0, 3.0};
    std::vector<svmp::FE::Real> right = left;
    right[1] += 0.25 * (rank + 1);
    EXPECT_EQ(systems::collectiveMaxAbsDifference(left, right, comm), 0.25 * size);
    EXPECT_THROW((void)systems::collectiveMaxAbsDifference(
                     left, std::vector<svmp::FE::Real>(2, 0.0), comm),
                 std::runtime_error);

    // Rank r holds {r, r + 1, r}; the union is {0, ..., size}.
    const auto r = static_cast<std::size_t>(rank);
    const auto indices = systems::collectiveIndexUnion(
        {r, r + 1u, r}, static_cast<std::size_t>(size) + 1u, comm, "unit indices");
    ASSERT_EQ(indices.size(), static_cast<std::size_t>(size) + 1u);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        EXPECT_EQ(indices[i], i);
    }
    // One out-of-range index on the last rank throws on every rank.
    std::vector<std::size_t> bad = {0u};
    if (rank == size - 1) {
        bad.push_back(static_cast<std::size_t>(size));
    }
    EXPECT_THROW((void)systems::collectiveIndexUnion(
                     bad, static_cast<std::size_t>(size), comm, "unit indices"),
                 std::runtime_error);
}

TEST(SystemCollectivesMPI, OwnershipCollectiveGathersWordsInRankOrder)
{
    const auto collective = systems::ownershipCollective(world());
    EXPECT_EQ(collective.rank, worldRank());
    EXPECT_EQ(collective.size, worldSize());
    // Rank r contributes r + 1 words, each equal to r.
    const std::vector<std::uint64_t> local(
        static_cast<std::size_t>(worldRank()) + 1u,
        static_cast<std::uint64_t>(worldRank()));
    const auto gathered = collective.all_gather_revision_values(local);
    std::vector<std::uint64_t> expected;
    for (int r = 0; r < worldSize(); ++r) {
        expected.insert(expected.end(), static_cast<std::size_t>(r) + 1u,
                        static_cast<std::uint64_t>(r));
    }
    EXPECT_EQ(gathered, expected);
    EXPECT_EQ(collective.all_gather_owned_rule_identity_values(local), expected);
}

namespace {

// The same terms on every rank: wide exponents and both signs, with
// cancellation, so that a rank-partitioned floating-point sum would depend
// on the partition.
std::vector<double> exactSumTerms(std::size_t count)
{
    std::mt19937_64 random(20261022u);
    std::uniform_real_distribution<double> mantissa(0.5, 1.0);
    std::uniform_int_distribution<int> exponent(-1060, 1000);
    std::vector<double> terms(count);
    for (std::size_t i = 0; i < count; ++i) {
        terms[i] = std::ldexp(mantissa(random), exponent(random));
        if (random() & 1u) {
            terms[i] = -terms[i];
        }
    }
    for (std::size_t i = 0; i < count / 4; ++i) {
        terms.push_back(-terms[i]);
        terms.push_back(1.0 + std::ldexp(static_cast<double>(i), -40));
    }
    return terms;
}

double serialExactSum(const std::vector<double>& terms)
{
    systems::ExactAccumulator all;
    all.add(terms);
    return all.value();
}

// The terms rank `rank` of `size` holds: blocks, round robin, or round robin
// in reverse order.
systems::ExactAccumulator shareOf(const std::vector<double>& terms, int rank, int size, int layout)
{
    systems::ExactAccumulator local;
    const std::size_t n = terms.size();
    const auto r = static_cast<std::size_t>(rank);
    const auto p = static_cast<std::size_t>(size);
    if (layout == 0) {
        for (std::size_t i = r * n / p; i < (r + 1) * n / p; ++i) {
            local.add(terms[i]);
        }
    } else if (layout == 1) {
        for (std::size_t i = r; i < n; i += p) {
            local.add(terms[i]);
        }
    } else {
        for (std::size_t i = n; i-- > 0;) {
            if (i % p == r) {
                local.add(terms[i]);
            }
        }
    }
    return local;
}

std::uint64_t bitsOf(double value)
{
    return std::bit_cast<std::uint64_t>(value);
}

} // namespace

TEST(SystemCollectivesMPI, ExactSumIsTheSameOnOneTwoAndFourRanks)
{
    const auto terms = exactSumTerms(20000);
    // One rank: every term in one accumulator.
    const double one_rank = serialExactSum(terms);
    ASSERT_TRUE(std::isfinite(one_rank));
    EXPECT_EQ(bitsOf(systems::collectiveExactSum(
                  shareOf(terms, 0, 1, 1), systems::CollectiveCommunicator(MPI_COMM_SELF))),
              bitsOf(one_rank));

    // All ranks of the world, three layouts of the terms.
    for (int layout = 0; layout < 3; ++layout) {
        const auto local = shareOf(terms, worldRank(), worldSize(), layout);
        EXPECT_EQ(bitsOf(systems::collectiveExactSum(local, world())), bitsOf(one_rank))
            << "world of " << worldSize() << " ranks, layout " << layout;
    }

    // Pairs of ranks (two-rank communicators) when the world has four.
    if (worldSize() == 4) {
        MPI_Comm pair = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, worldRank() / 2, worldRank(), &pair);
        const systems::CollectiveCommunicator pair_comm(pair);
        ASSERT_EQ(pair_comm.size(), 2);
        for (int layout = 0; layout < 3; ++layout) {
            const auto local = shareOf(terms, pair_comm.rank(), 2, layout);
            EXPECT_EQ(bitsOf(systems::collectiveExactSum(local, pair_comm)), bitsOf(one_rank))
                << "two-rank communicator, layout " << layout;
        }
        MPI_Comm_free(&pair);
    }

    // A naive per-rank sum then MPI_SUM is the counterexample the exact sum
    // removes: it changes with the layout (not asserted, only reported).
    double naive_local = 0.0;
    for (std::size_t i = static_cast<std::size_t>(worldRank()); i < terms.size();
         i += static_cast<std::size_t>(worldSize())) {
        naive_local += terms[i];
    }
    double naive = 0.0;
    MPI_Allreduce(&naive_local, &naive, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (worldRank() == 0) {
        RecordProperty("naive_minus_exact", std::to_string(naive - one_rank));
    }
}

TEST(SystemCollectivesMPI, ExactSumsOfSeveralAccumulatorsUseOneReduction)
{
    const auto terms = exactSumTerms(6000);
    std::vector<systems::ExactAccumulator> local(3);
    std::vector<double> expected(3);
    for (int k = 0; k < 3; ++k) {
        std::vector<double> scaled = terms;
        for (auto& t : scaled) {
            t = std::ldexp(t, -10 * k);
        }
        expected[static_cast<std::size_t>(k)] = serialExactSum(scaled);
        local[static_cast<std::size_t>(k)] = shareOf(scaled, worldRank(), worldSize(), k);
    }
    const auto sums = systems::collectiveExactSums(local, world());
    ASSERT_EQ(sums.size(), 3u);
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_EQ(bitsOf(sums[k]), bitsOf(expected[k])) << "accumulator " << k;
        EXPECT_EQ(bitsOf(systems::collectiveExactSum(local[k], world())), bitsOf(expected[k]));
    }
    // The span overload of the local terms.
    std::vector<double> mine;
    for (std::size_t i = static_cast<std::size_t>(worldRank()); i < terms.size();
         i += static_cast<std::size_t>(worldSize())) {
        mine.push_back(terms[i]);
    }
    EXPECT_EQ(bitsOf(systems::collectiveExactSum(std::span<const double>(mine), world())),
              bitsOf(serialExactSum(terms)));
}

TEST(SystemCollectivesMPI, ExactSumSeesANonFiniteTermOnAnyRank)
{
    systems::ExactAccumulator local;
    local.add(1.0);
    if (worldRank() == worldSize() - 1) {
        local.add(std::numeric_limits<double>::infinity());
    }
    EXPECT_EQ(systems::collectiveExactSum(local, world()), std::numeric_limits<double>::infinity());
    if (worldRank() == 0) {
        local.add(-std::numeric_limits<double>::infinity());
    }
    EXPECT_TRUE(std::isnan(systems::collectiveExactSum(local, world())));
}

// The mesh-boundary consensus of an operator-stage record on the
// communicator: identical records agree, a rank-local geometry stamp or a
// gamma recomputed as 0.5 + alpha_m - alpha_f with the same bits still
// agrees, and a record that differs on one rank in one decisive member fails
// on every rank.
TEST(SystemCollectivesMPI, OperatorStageRecordConsensusOutcomes)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    using Stage = systems::OperatorStageMeasurementMetadata;
    // The generalized-alpha level as the parameter body issues it; its
    // parameters are (alpha_m, alpha_f, gamma, dt) in that order.
    namespace ts = svmp::FE::timestepping;
    Stage base = ts::test::issuedParameterLevel(
        {.alpha_m = std::bit_cast<double>(0x3feaaaaaaaaaaaabull),
         .alpha_f = std::bit_cast<double>(0x3fe5555555555555ull),
         .gamma = std::bit_cast<double>(0x3fe5555555555557ull)},
        {.step = 3u,
         .attempt = 1u,
         .start = 1.0,
         .end = std::bit_cast<double>(0x3ff199999999999aull),
         .dt = std::bit_cast<double>(0x3fb999999999999aull)},
        /*state_time=*/std::bit_cast<double>(0x3ff1111111111111ull),
        /*rate_time=*/std::bit_cast<double>(0x3ff1555555555555ull));
    constexpr std::size_t kAlphaM = 0;
    constexpr std::size_t kAlphaF = 1;
    constexpr std::size_t kGamma = 2;
    base.state_revision = 0x5151u;
    base.rate_revision = 0x5252u;
    base.derivative_fields = {1, 2};

    const systems::CollectiveCommunicator context(MPI_COMM_WORLD);
    const auto agreed = [&](const Stage& local) {
        svmp::FE::CanonicalWords tokens;
        systems::record_support::appendOperatorStageMeasurementMetadata(tokens, local);
        auto minimum = tokens;
        auto maximum = tokens;
        try {
            systems::record_support::requireMeshBoundaryTokenConsensus(
                context, tokens, minimum, maximum, "operator_stage_record_consensus_test");
        } catch (const svmp::FE::InvalidArgumentException&) {
            return false;
        }
        return true;
    };
    const auto next = [](double& value) {
        value = std::nextafter(value, std::numeric_limits<double>::infinity());
    };
    struct Row {
        const char* name;
        std::function<void(Stage&)> change;
        bool agrees;
    };
    const std::vector<Row> rows{
        {"identical record", [](Stage&) {}, true},
        {"rank-local geometry stamp",
         [](Stage& s) {
             s.expected_stage_geometry =
                 systems::OperatorStageGeometryMetadata{.geometry_revision = 11u};
         },
         true},
        {"gamma recomputed as 0.5 + alpha_m - alpha_f, the same bits",
         [&](Stage& s) {
             auto& p = s.integrator_parameters;
             p[kGamma].second = 0.5 + p[kAlphaM].second - p[kAlphaF].second;
         },
         true},
        {"alpha_f", [&](Stage& s) { next(s.integrator_parameters[kAlphaF].second); }, false},
        {"alpha_m", [&](Stage& s) { next(s.integrator_parameters[kAlphaM].second); }, false},
        {"gamma", [&](Stage& s) { next(s.integrator_parameters[kGamma].second); }, false},
        {"no generalized-alpha coordinates", [](Stage& s) { s.integrator_parameters.clear(); }, false},
        {"dt", [&](Stage& s) { next(s.dt); }, false},
        {"step start time", [&](Stage& s) { next(s.step_start_time); }, false},
        {"step end time", [&](Stage& s) { next(s.step_end_time); }, false},
        {"state time", [&](Stage& s) { next(s.state_time); }, false},
        {"rate time", [&](Stage& s) { next(s.rate_time); }, false},
        {"state revision", [](Stage& s) { s.state_revision ^= 1u; }, false},
        {"rate revision", [](Stage& s) { s.rate_revision ^= 1u; }, false},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        auto local = base;
        if (worldRank() == worldSize() - 1) {
            row.change(local);
        }
        EXPECT_EQ(agreed(local), row.agrees);
    }
}

// The canonical words of a stage time level, as literals: the record name, the
// temporal order (zero-extended), step, attempt, the five times by their bits,
// the parameter count and values in issue order, the two revisions, and the
// derivative-field count and ids.  Captured before the record support shared
// its word entries with the rest of FE; rank-local, so every rank checks them.
TEST(SystemCollectivesMPI, OperatorStageRecordWordsKeepTheirOrderAndForms)
{
    namespace ts = svmp::FE::timestepping;
    using Stage = systems::OperatorStageMeasurementMetadata;
    Stage parameter = ts::test::issuedParameterLevel(
        {.alpha_m = std::bit_cast<double>(0x3feaaaaaaaaaaaabull),
         .alpha_f = std::bit_cast<double>(0x3fe5555555555555ull),
         .gamma = std::bit_cast<double>(0x3fe5555555555557ull)},
        {.step = 3u,
         .attempt = 1u,
         .start = 1.0,
         .end = std::bit_cast<double>(0x3ff199999999999aull),
         .dt = std::bit_cast<double>(0x3fb999999999999aull)},
        /*state_time=*/std::bit_cast<double>(0x3ff1111111111111ull),
        /*rate_time=*/std::bit_cast<double>(0x3ff1555555555555ull));
    parameter.state_revision = 0x5151u;
    parameter.rate_revision = 0x5252u;
    parameter.derivative_fields = {1, 2};
    Stage endpoint = ts::test::issuedEndpointLevel(
        ts::SchemeKind::BackwardEuler, {.step = 2u, .attempt = 0u, .start = 0.5, .end = 0.75, .dt = 0.25});
    endpoint.temporal_order = -1;
    endpoint.state_revision = 0xffffffffffffffffull;
    const auto words = [](const Stage& level) {
        svmp::FE::CanonicalWords tokens;
        systems::record_support::appendOperatorStageMeasurementMetadata(tokens, level);
        return std::vector<std::uint64_t>(tokens.begin(), tokens.end());
    };
    EXPECT_EQ(words(parameter),
              (std::vector<std::uint64_t>{
                  // the record name: its length, then one word per byte
                  26u, 'G', 'e', 'n', 'e', 'r', 'a', 'l', 'i', 'z', 'e', 'd', 'A', 'l', 'p', 'h', 'a', 'F', 'i', 'r',
                  's', 't', 'O', 'r', 'd', 'e', 'r',
                  1u,                                                      // temporal order
                  3u, 1u,                                                  // step, attempt
                  0x3ff0000000000000ull, 0x3ff199999999999aull,            // start, end
                  0x3ff1111111111111ull, 0x3ff1555555555555ull,            // state, rate
                  0x3fb999999999999aull,                                   // dt
                  4u, 0x3feaaaaaaaaaaaabull, 0x3fe5555555555555ull,       // the parameter count, then
                  0x3fe5555555555557ull, 0x3fb999999999999aull,            // the values in issue order
                  0x5151u, 0x5252u,                                        // state and rate revisions
                  2u, 1u, 2u}));                                           // derivative-field count and ids
    EXPECT_EQ(words(endpoint),
              (std::vector<std::uint64_t>{
                  13u, 'B', 'a', 'c', 'k', 'w', 'a', 'r', 'd', 'E', 'u', 'l', 'e', 'r',
                  0x00000000ffffffffull,                                   // temporal order -1, zero-extended
                  2u, 0u,                                                  // step, attempt
                  0x3fe0000000000000ull, 0x3fe8000000000000ull,            // start, end
                  0x3fe8000000000000ull, 0x3fe8000000000000ull,            // state, rate
                  0x3fd0000000000000ull,                                   // dt
                  0u,                                                      // no parameter
                  0xffffffffffffffffull, 0u,                               // state and rate revisions
                  0u}));                                                   // no derivative field
}

// The consensus of a whole word sequence throws the caller's texts on every
// rank: a different word count, then a different word.  The overload that
// takes a phase throws the texts of wordConsensusTexts, which keep their
// bytes.
TEST(SystemCollectivesMPI, MeshBoundaryTokenConsensusTakesItsTextsAsData)
{
    namespace record_support = systems::record_support;
    constexpr record_support::WordConsensusTexts texts{.count_minimum_phase = "test/count_min",
                                                       .count_maximum_phase = "test/count_max",
                                                       .minimum_phase = "test/min",
                                                       .maximum_phase = "test/max",
                                                       .count_differs = "test: counts differ",
                                                       .words_differ = "test: words differ"};
    const auto consensus_message = [](const svmp::FE::CanonicalWords& words, const auto& with) {
        auto minimum = words;
        auto maximum = words;
        try {
            record_support::requireMeshBoundaryTokenConsensus(world(), words, minimum, maximum, with);
        } catch (const svmp::FE::InvalidArgumentException& error) {
            return error.message();
        }
        return std::string("agreed");
    };
    const bool last = worldRank() == worldSize() - 1;
    const svmp::FE::CanonicalWords same{1u, 2u};
    const svmp::FE::CanonicalWords longer =
        last ? svmp::FE::CanonicalWords{1u, 2u, 3u} : same;
    const svmp::FE::CanonicalWords other =
        last ? svmp::FE::CanonicalWords{1u, 3u} : same;
    EXPECT_EQ(consensus_message(same, texts), "agreed");
    EXPECT_EQ(consensus_message(same, "test/phase"), "agreed");
    EXPECT_EQ(consensus_message({}, texts), "agreed");

    const auto phase_texts = record_support::wordConsensusTexts("test/phase");
    for (const char* label : {phase_texts.count_minimum_phase, phase_texts.count_maximum_phase,
                              phase_texts.minimum_phase, phase_texts.maximum_phase}) {
        EXPECT_EQ(std::string(label), "test/phase");
    }
    const std::string todays_count_text =
        "FESystem: fitted-ALE normal measurement consensus shape differs across active communicator ranks";
    const std::string todays_words_text =
        "FESystem: fitted-ALE normal declarations, stage metadata, or raw moments differ across active "
        "communicator ranks";
    EXPECT_EQ(std::string(phase_texts.count_differs), todays_count_text);
    EXPECT_EQ(std::string(phase_texts.words_differ), todays_words_text);
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    EXPECT_EQ(consensus_message(longer, texts), texts.count_differs);
    EXPECT_EQ(consensus_message(other, texts), texts.words_differ);
    EXPECT_EQ(consensus_message(longer, "test/phase"), todays_count_text);
    EXPECT_EQ(consensus_message(other, "test/phase"), todays_words_text);
}

// The active communicator of a DOF handler is its communicator while MPI
// runs: the same handle, rank and size.
TEST(SystemCollectivesMPI, ActiveCommunicatorOfADofHandlerIsItsCommunicator)
{
    svmp::FE::dofs::DofHandler dofs;
    const auto comm = systems::activeCollectiveCommunicator(dofs);
    EXPECT_EQ(comm.native(), MPI_COMM_WORLD);
    EXPECT_EQ(comm.rank(), worldRank());
    EXPECT_EQ(comm.size(), worldSize());
    dofs.setMpiComm(MPI_COMM_SELF);
    const auto self = systems::activeCollectiveCommunicator(dofs);
    EXPECT_EQ(self.native(), MPI_COMM_SELF);
    EXPECT_EQ(self.rank(), 0);
    EXPECT_EQ(self.size(), 1);
}

// One failure agreement: a failing rank rethrows its own exception, every
// other rank throws the remote kind with the caller's text, and a composed
// text is built only on the ranks that throw it.
TEST(SystemCollectivesMPI, RemoteRankFailureRethrowsLocallyAndThrowsTheRemoteKindElsewhere)
{
    using Kind = systems::RemoteRankFailure::Kind;
    EXPECT_THROW(systems::rethrowLocalOrThrowRemote(nullptr, {"remote text", Kind::Runtime}),
                 std::runtime_error);
    try {
        systems::rethrowLocalOrThrowRemote(nullptr, {"remote text", Kind::InvalidArgument});
        ADD_FAILURE() << "expected the remote kind";
    } catch (const svmp::FE::InvalidArgumentException& error) {
        EXPECT_EQ(error.message(), "remote text");
    }
    int built = 0;
    const auto local = std::make_exception_ptr(std::invalid_argument("local"));
    EXPECT_THROW(systems::rethrowLocalOrThrowRemote(local, Kind::Runtime, [&] {
                     ++built;
                     return std::string("never built");
                 }),
                 std::invalid_argument);
    EXPECT_EQ(built, 0);
    try {
        systems::rethrowLocalOrThrowRemote(nullptr, Kind::Runtime, [&] {
            ++built;
            return std::string("composed ") + std::to_string(7);
        });
        ADD_FAILURE() << "expected the remote kind";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "composed 7");
    }
    EXPECT_EQ(built, 1);
}

// The run-and-agree template runs the local phase, then agrees on its
// outcome; the traced any-true decides what the untraced one decides.
TEST(SystemCollectivesMPI, CollectivePreparationRunsLocallyAndAgreesOnEveryRank)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    int runs = 0;
    EXPECT_NO_THROW(systems::runCollectivePreparation(comm, "ok", [&] { ++runs; }));
    EXPECT_EQ(runs, 1);
    EXPECT_EQ(systems::collectiveAnyTrue(rank == size - 1, comm, "unit trace label"), true);
    EXPECT_EQ(systems::collectiveAnyTrue(false, comm, "unit trace label"), false);
    EXPECT_EQ(systems::collectiveAnyTrue(true, systems::CollectiveCommunicator{}, "unit trace label"), true);
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const auto phase = [&] {
        if (rank == 0) throw std::invalid_argument("local");
    };
    if (rank == 0) {
        EXPECT_THROW(systems::runCollectivePreparation(comm, "p4", phase), std::invalid_argument);
    } else {
        try {
            systems::runCollectivePreparation(comm, "p4", phase);
            ADD_FAILURE() << "expected a remote-failure exception";
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()),
                      "[svMultiPhysics::Application] Another active FE communicator rank "
                      "failed local preparation for collective phase 'p4'.");
        }
    }
}

// Per-value rank agreement of coefficients and words: every rank throws the
// caller's text at the first value whose minimum and maximum differ.
TEST(SystemCollectivesMPI, CoefficientAndWordConsensusThrowAtTheFirstDifferenceOnEveryRank)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    const std::vector<svmp::FE::Real> same{0.5, -0.0, 3.0};
    const std::vector<std::uint64_t> same_words{1u, 0xffffffffffffffffull};
    EXPECT_NO_THROW(systems::requireCoefficientWordConsensus(same, comm, "coefficients"));
    EXPECT_NO_THROW(systems::requireWordConsensus(same_words, comm, "words"));
    EXPECT_NO_THROW(systems::requireCoefficientWordConsensus({}, comm, "coefficients"));
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    auto values = same;
    auto words = same_words;
    if (rank == size - 1) {
        values[1] = 1.0;
        words[1] -= 1u;
    }
    for (const auto& [run, text] :
         std::vector<std::pair<std::function<void()>, std::string>>{
             {[&] { systems::requireCoefficientWordConsensus(values, comm, "coefficients differ"); },
              "coefficients differ"},
             {[&] { systems::requireWordConsensus(words, comm, "words differ"); }, "words differ"}}) {
        try {
            run();
            ADD_FAILURE() << "expected " << text;
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()), text);
        }
    }
}

// The declaration coverage of every rank: count, then content key and
// coefficients per declaration, then the selected count, each with its text.
TEST(SystemCollectivesMPI, DeclarationCoverageNamesTheFirstCheckThatDiffers)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    const systems::DeclarationCoverageTexts texts{
        .count = "count", .content = "content", .coefficients = "coefficients", .selected_count = "selected"};
    const std::array<svmp::FE::Real, 2> a{1.0, 2.0};
    const std::array<svmp::FE::Real, 2> b{1.0, 3.0};
    const std::vector<systems::DeclarationWords> two{{.content_key = 11u, .coefficients = a},
                                                     {.content_key = 12u, .coefficients = a}};
    EXPECT_NO_THROW(systems::requireCollectiveDeclarationCoverage(two, 1u, comm, texts));
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const bool last = rank == size - 1;
    const auto expect = [&](std::span<const systems::DeclarationWords> declarations, std::size_t selected,
                            const std::string& text) {
        try {
            systems::requireCollectiveDeclarationCoverage(declarations, selected, comm, texts);
            ADD_FAILURE() << "expected " << text;
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()), text);
        }
    };
    expect(last ? std::span(two).first(1) : std::span(two), 1u, "count");
    std::vector<systems::DeclarationWords> content = two;
    std::vector<systems::DeclarationWords> coefficients = two;
    if (last) {
        content[1].content_key = 13u;
        coefficients[0].coefficients = b;
    }
    expect(content, 1u, "content");
    expect(coefficients, 1u, "coefficients");
    expect(two, last ? 2u : 1u, "selected");
}

// The agreement of an issued time level and the caller's leading words, each
// part with its text: a leading word, the parameter count, the state time,
// the stage fraction and one parameter value planted on the last rank.  An
// equal level agrees, -0 and +0 included, and so does an endpoint level
// without parameters.
TEST(SystemCollectivesMPI, TimeLevelValueConsensusNamesThePartThatDiffers)
{
    namespace ts = svmp::FE::timestepping;
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    const systems::TimeLevelValueConsensusTexts texts{.words = "words", .clock = "clock", .parameters = "parameters"};
    const auto level = ts::test::issuedParameterLevel(0.5, {.step = 2u, .attempt = 1u, .start = 0.2, .end = 0.3, .dt = 0.1});
    ASSERT_FALSE(level.integrator_parameters.empty());
    const std::array<std::uint64_t, 3> words{7u, 8u, 9u};
    EXPECT_NO_THROW(systems::requireTimeLevelValueConsensus(level, words, comm, texts));
    EXPECT_NO_THROW(systems::requireTimeLevelValueConsensus(level, {}, comm, texts));
    auto signed_zero = level;
    signed_zero.stage_fraction = rank == 0 ? 0.0 : -0.0;
    EXPECT_NO_THROW(systems::requireTimeLevelValueConsensus(signed_zero, words, comm, texts));
    EXPECT_NO_THROW(systems::requireTimeLevelValueConsensus(
        ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, {.step = 2u, .attempt = 1u}), words, comm, texts));
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const bool last = rank == size - 1;
    const auto expect = [&](const systems::OperatorStageMeasurementMetadata& planted,
                            std::span<const std::uint64_t> leading, const std::string& text) {
        try {
            systems::requireTimeLevelValueConsensus(planted, leading, comm, texts);
            ADD_FAILURE() << "expected " << text;
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()), text);
        }
    };
    auto leading = words;
    if (last) {
        leading[2] += 1u;
    }
    expect(level, leading, "words");
    auto count = level;
    auto time = level;
    auto fraction = level;
    auto parameter = level;
    if (last) {
        count.integrator_parameters.pop_back();
        time.state_time += 1.0e-3;
        fraction.stage_fraction += 1.0e-3;
        parameter.integrator_parameters.back().second += 1.0e-3;
    }
    expect(count, words, "words");
    expect(time, words, "clock");
    expect(fraction, words, "clock");
    expect(parameter, words, "parameters");
}

// A level with evaluation samples (the start and end states of a first step)
// agrees, after its parameters, the sample count and each sample's state time,
// stage fraction and weight, in list order, under the parameter text; each is
// planted on the last rank.  Every rank's level carries samples, as its issuer
// gives them on every rank or on none.
TEST(SystemCollectivesMPI, TimeLevelValueConsensusAgreesTheEvaluationSamples)
{
    namespace ts = svmp::FE::timestepping;
    const auto comm = world();
    const int size = worldSize();
    const systems::TimeLevelValueConsensusTexts texts{.words = "words", .clock = "clock", .parameters = "parameters"};
    const auto row = ts::test::issuedRow(ts::SchemeKind::BDF2);
    auto level = ts::test::issuedEndpointLevel(ts::SchemeKind::BDF2, {.step = 1u, .attempt = 0u});
    level.evaluation_samples = row.integration_source.samples(level, 0);
    ASSERT_EQ(level.evaluation_samples.size(), 2u);
    const std::array<std::uint64_t, 1> words{7u};
    EXPECT_NO_THROW(systems::requireTimeLevelValueConsensus(level, words, comm, texts));
    if (size < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const bool last = worldRank() == size - 1;
    const auto expect = [&](const systems::OperatorStageMeasurementMetadata& planted, const std::string& text) {
        try {
            systems::requireTimeLevelValueConsensus(planted, words, comm, texts);
            ADD_FAILURE() << "expected " << text;
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()), text);
        }
    };
    auto count = level;
    auto time = level;
    auto fraction = level;
    auto weight = level;
    if (last) {
        count.evaluation_samples.push_back(count.evaluation_samples.back());
        time.evaluation_samples[0].state_time += 1.0e-3;
        fraction.evaluation_samples[0].stage_fraction += 1.0e-3;
        weight.evaluation_samples[1].weight += 1.0e-3;
    }
    expect(count, "parameters");
    expect(time, "parameters");
    expect(fraction, "parameters");
    expect(weight, "parameters");
}

// The incidence fingerprint of a boundary marker set, bit for bit: the tag,
// the marker count and, per marker in increasing order, the marker, its face
// count and its sorted (face, parent cell) pairs.  On a quadrilateral the
// literals are the ones a caller's boundary fingerprint pins with the same tag
// (test_OperatorStageCapture.cpp, WallBoundaryFingerprintGoldens); on a
// tetrahedron without boundary faces each marker contributes a zero count.
TEST(SystemCollectivesMPI, BoundaryIncidenceFingerprintIsOrderFreeAndElementGeneric)
{
    using svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh;
    namespace rs = systems::record_support;
    constexpr std::uint64_t tag = 0x44594e57414c4c31ull;
    const rs::BoundaryIncidenceTexts texts{
        .invalid_marker = "invalid marker",
        .empty_set = "empty marker set",
        .invalid_incidence = "invalid incidence"};

    const SingleQuadBoundaryMesh one_face(/*marker=*/7);
    const std::vector<int> seven{7};
    EXPECT_EQ(rs::boundaryFaceIncidenceFingerprint(one_face, seven, tag, texts), 0x1ccd8e7184669dfdull);

    const SingleQuadBoundaryMesh two_faces(/*marker=*/7, /*rank=*/0, /*size=*/1,
                                           /*owner_rank=*/0, /*owned=*/true,
                                           svmp::FE::ElementType::Quad4, {},
                                           /*expose_opposite_face=*/true);
    for (const std::vector<int>& markers : {std::vector<int>{9, 7, 7}, std::vector<int>{7, 9},
                                            std::vector<int>{9, 7}}) {
        EXPECT_EQ(rs::boundaryFaceIncidenceFingerprint(two_faces, markers, tag, texts), 0x0f9dcd3c614c0d11ull);
    }

    const svmp::FE::timestepping::test::RevisionTrackingSingleTetraMeshAccess tetra({1, 2, 3, 4, 5, 6, 7, 8});
    svmp::FE::WordDigest expected(svmp::FE::kWordsShortBasis);
    for (const std::uint64_t word : {tag, std::uint64_t{2}, std::uint64_t{3}, std::uint64_t{0},
                                     std::uint64_t{5}, std::uint64_t{0}}) {
        expected.append(word);
    }
    const std::vector<int> three_five{5, 3};
    EXPECT_EQ(rs::boundaryFaceIncidenceFingerprint(tetra, three_five, tag, texts), expected.nonzeroValue());

    // The set with no marker: the header of tag and a zero count, never zero.
    svmp::FE::WordDigest empty(svmp::FE::kWordsShortBasis);
    empty.append(tag);
    empty.append(std::uint64_t{0});
    EXPECT_EQ(rs::emptyBoundaryIncidenceFingerprint(tag), empty.nonzeroValue());
    EXPECT_NE(rs::emptyBoundaryIncidenceFingerprint(tag), 0u);
    EXPECT_NE(rs::emptyBoundaryIncidenceFingerprint(tag), rs::emptyBoundaryIncidenceFingerprint(tag + 1u));

    const std::vector<int> none;
    const std::vector<int> negative{3, -1};
    try {
        (void)rs::boundaryFaceIncidenceFingerprint(tetra, none, tag, texts);
        ADD_FAILURE() << "an empty marker set was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "empty marker set");
    }
    try {
        (void)rs::boundaryFaceIncidenceFingerprint(tetra, negative, tag, texts);
        ADD_FAILURE() << "a negative marker was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "invalid marker");
    }
}

// A stage stamp matches the live mesh on its six base words; the field-layout
// and label revisions are free to advance.  Simplex and tensor-product meshes.
TEST(SystemCollectivesMPI, StageStampMatchesTheBaseMeshAndIgnoresGeneratedRevisions)
{
    using svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh;
    namespace rs = systems::record_support;
    const svmp::FE::timestepping::test::RevisionTrackingSingleTetraMeshAccess tetra({1, 2, 3, 4, 5, 6, 7, 8});
    SingleQuadBoundaryMesh quad(/*marker=*/7);
    quad.enableRevisionTracking();
    for (const svmp::FE::assembly::IMeshAccess* mesh :
         {static_cast<const svmp::FE::assembly::IMeshAccess*>(&tetra),
          static_cast<const svmp::FE::assembly::IMeshAccess*>(&quad)}) {
        const auto stamp = rs::captureOperatorStageGeometry(*mesh);
        EXPECT_TRUE(rs::operatorStageBaseGeometryMatches(stamp, *mesh));
        auto generated = stamp;
        generated.field_layout_revision += 1u;
        generated.label_revision += 1u;
        EXPECT_TRUE(rs::operatorStageBaseGeometryMatches(generated, *mesh));
        for (auto word : {&svmp::FE::systems::OperatorStageGeometryMetadata::geometry_revision,
                          &svmp::FE::systems::OperatorStageGeometryMetadata::topology_revision,
                          &svmp::FE::systems::OperatorStageGeometryMetadata::ownership_revision,
                          &svmp::FE::systems::OperatorStageGeometryMetadata::numbering_revision,
                          &svmp::FE::systems::OperatorStageGeometryMetadata::active_configuration_epoch,
                          &svmp::FE::systems::OperatorStageGeometryMetadata::coordinate_configuration_key}) {
            auto moved = stamp;
            moved.*word += 1u;
            EXPECT_FALSE(rs::operatorStageBaseGeometryMatches(moved, *mesh));
        }
    }
    const SingleQuadBoundaryMesh untracked(/*marker=*/7);
    EXPECT_FALSE(rs::operatorStageBaseGeometryMatches(rs::captureOperatorStageGeometry(untracked), untracked));
}

// The chunked agreement of a word stream: chunk boundaries at multiples of
// the chunk size, the difference seen at its offset, an early stop that
// reduces no further chunk, and a caller-chosen chunk size.
TEST(SystemCollectivesMPI, ChunkedWordAgreementSeesEachChunkAndStopsWhereTheCallerSays)
{
    const auto comm = world();
    const int rank = worldRank();
    const int size = worldSize();
    constexpr std::size_t n = 3u * systems::kWordChunkCapacity + 17u;
    const auto words = sequence(n);
    auto local_words = words;
    if (size > 1 && rank == size - 1) {
        local_words[n - 5u] ^= 1u;
    }
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> counts;
    std::vector<std::size_t> differing;
    systems::agreeOnWordChunks(
        n, comm, "requires MPI",
        [&](std::size_t offset, std::span<std::uint64_t> chunk) {
            offsets.push_back(offset);
            counts.push_back(chunk.size());
            std::copy_n(local_words.begin() + static_cast<std::ptrdiff_t>(offset), chunk.size(), chunk.begin());
        },
        [&](std::size_t offset, std::span<const std::uint64_t> local, std::span<const std::uint64_t> minimum,
            std::span<const std::uint64_t> maximum) {
            EXPECT_EQ(local.size(), minimum.size());
            for (std::size_t i = 0; i < minimum.size(); ++i) {
                if (minimum[i] != maximum[i]) differing.push_back(offset + i);
            }
            return true;
        });
    EXPECT_EQ(offsets, (std::vector<std::size_t>{0u, 4096u, 8192u, 12288u}));
    EXPECT_EQ(counts, (std::vector<std::size_t>{4096u, 4096u, 4096u, 17u}));
    EXPECT_EQ(differing, size > 1 ? std::vector<std::size_t>{n - 5u} : std::vector<std::size_t>{});

    // An early stop after the first chunk reduces no other chunk.
    std::size_t filled = 0u;
    systems::agreeOnWordChunks(
        n, comm, "requires MPI",
        [&](std::size_t offset, std::span<std::uint64_t> chunk) {
            ++filled;
            std::copy_n(words.begin() + static_cast<std::ptrdiff_t>(offset), chunk.size(), chunk.begin());
        },
        [](std::size_t, auto, auto, auto) { return false; });
    EXPECT_EQ(filled, 1u);

    // A chunk of 384 words; a rank with fewer words pads with zeros, so the
    // padded tail differs from a rank that holds words there.
    std::vector<std::size_t> chunk_starts;
    bool agree = true;
    const std::size_t held = size > 1 && rank == 0 ? 700u : 1000u;
    systems::agreeOnWordChunks<384u>(
        1000u, comm, "requires MPI",
        [&](std::size_t offset, std::span<std::uint64_t> chunk) {
            chunk_starts.push_back(offset);
            std::fill(chunk.begin(), chunk.end(), 0u);
            for (std::size_t i = 0; i < chunk.size() && offset + i < held; ++i) chunk[i] = words[offset + i];
        },
        [&](std::size_t, std::span<const std::uint64_t>, std::span<const std::uint64_t> minimum,
            std::span<const std::uint64_t> maximum) {
            agree = std::equal(minimum.begin(), minimum.end(), maximum.begin()) && agree;
            return true;
        });
    EXPECT_EQ(chunk_starts, (std::vector<std::size_t>{0u, 384u, 768u}));
    EXPECT_EQ(agree, size == 1);
}

namespace {

// A fixed FE-ordered state: i/3 - 2, with -0 at index 6, where it is 0.
std::vector<svmp::FE::Real> fixedState(std::size_t size)
{
    std::vector<svmp::FE::Real> state(size);
    for (std::size_t i = 0; i < size; ++i) {
        state[i] = static_cast<svmp::FE::Real>(i) / 3.0 - 2.0;
    }
    state[6] = -0.0;
    return state;
}

// One tetrahedron with a three-component field (12 DOFs) and a scalar field
// (4 DOFs), or one quadrilateral with a two-component field (8 DOFs) and a
// scalar field (4 DOFs), set up on every rank alone, so both slices are the
// same on every rank count.
struct TwoFieldSystem {
    std::unique_ptr<systems::FESystem> system;
    svmp::FE::FieldId vector_field{};
    svmp::FE::FieldId scalar_field{};
};

TwoFieldSystem twoFieldSystem(svmp::FE::ElementType type = svmp::FE::ElementType::Tetra4)
{
    const bool quadrilateral = type == svmp::FE::ElementType::Quad4;
    std::shared_ptr<const svmp::FE::assembly::IMeshAccess> mesh;
    if (quadrilateral) {
        mesh = std::make_shared<svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh>();
    } else {
        mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    }
    const int components = quadrilateral ? 2 : 3;
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(type, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, components);
    TwoFieldSystem out;
    out.system = std::make_unique<systems::FESystem>(mesh);
    out.vector_field = out.system->addField({.name = "a", .space = vector, .components = components});
    out.scalar_field = out.system->addField({.name = "b", .space = scalar});
    out.system->setup();
    return out;
}

} // namespace

// The state revision of a fixed state keeps the value of the maintenance
// revision it replaces (level_set::levelSetMaintenanceAlgebraicRevision,
// captured at 2d8c27414 on 1, 2 and 4 ranks) on every rank count; -0 and +0
// differ; an empty state is not zero; a rank whose state differs makes every
// rank throw the caller's text.
TEST(SystemCollectivesMPI, StateRevisionKeepsItsValueAndAgreesOnEveryRank)
{
    const auto comm = world();
    const auto state = fixedState(16u);
    EXPECT_EQ(systems::stateRevision(state), 0x1e9ef9d9f84da546ull);
    EXPECT_EQ(systems::collectiveStateRevision(state, comm, "state revision differs"), 0x1e9ef9d9f84da546ull);
    EXPECT_EQ(systems::stateRevision({}), 0x47fe0d7eaf8e51e3ull);
    auto positive_zero = state;
    positive_zero[6] = 0.0;
    EXPECT_NE(systems::stateRevision(positive_zero), systems::stateRevision(state));
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    auto local = state;
    if (worldRank() == worldSize() - 1) {
        local[3] += 1.0;
    }
    try {
        (void)systems::collectiveStateRevision(local, comm, "state revision differs");
        ADD_FAILURE() << "expected the divergence text";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "state revision differs");
    }
}

// The field revisions of a fixed two-field state keep the values of the
// formulation's field revision they replace (captured at 2d8c27414 on 1, 2
// and 4 ranks): the previous and endpoint states of the three-component field,
// and the scalar field.
TEST(SystemCollectivesMPI, FieldRevisionsOfAFixedTwoFieldStateKeepTheirValues)
{
    const auto two = twoFieldSystem();
    const auto& system = *two.system;
    ASSERT_EQ(system.dofHandler().getNumDofs(), 16);
    ASSERT_EQ(system.fieldDofOffset(two.vector_field), 0);
    ASSERT_EQ(system.fieldDofOffset(two.scalar_field), 12);
    const auto previous = fixedState(16u);
    auto endpoint = previous;
    for (std::size_t i = 0; i < 12u; ++i) {
        endpoint[i] += 0.125;
    }
    const auto comm = world();
    const systems::FieldRevisionTexts texts{.slice_outside_state = "slice", .divergence = "differs"};
    EXPECT_EQ(systems::collectiveFieldRevision(system, two.vector_field, previous, comm, texts),
              0x2b2d56d767170dbcull);
    EXPECT_EQ(systems::collectiveFieldRevision(system, two.vector_field, endpoint, comm, texts),
              0x4c1e9f6af6fc249eull);
    EXPECT_EQ(systems::collectiveFieldRevision(system, two.scalar_field, previous, comm, texts),
              0x13ded163f4e89df4ull);
}

// A field revision reads only its own slice.  A slice outside the state
// throws the caller's slice text on the rank, before the collective; a slice
// that differs on one rank makes every rank throw the caller's divergence text.
TEST(SystemCollectivesMPI, FieldRevisionReadsOnlyItsSliceAndThrowsTheCallersTexts)
{
    const auto two = twoFieldSystem();
    const auto& system = *two.system;
    const auto comm = world();
    const systems::FieldRevisionTexts texts{.slice_outside_state = "slice outside",
                                            .divergence = "field revision differs"};
    const auto state = fixedState(16u);
    const auto revision = systems::collectiveFieldRevision(system, two.vector_field, state, comm, texts);
    auto scalar_changed = state;
    scalar_changed[13] += 1.0;
    EXPECT_EQ(systems::collectiveFieldRevision(system, two.vector_field, scalar_changed, comm, texts), revision);
    EXPECT_NE(systems::collectiveFieldRevision(system, two.scalar_field, scalar_changed, comm, texts),
              systems::collectiveFieldRevision(system, two.scalar_field, state, comm, texts));
    const std::vector<svmp::FE::Real> short_state(state.begin(), state.begin() + 15);
    EXPECT_EQ(systems::collectiveFieldRevision(system, two.vector_field, short_state, comm, texts), revision);
    try {
        (void)systems::collectiveFieldRevision(system, two.scalar_field, short_state, comm, texts);
        ADD_FAILURE() << "expected the slice text";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "slice outside");
    }
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    auto local = state;
    if (worldRank() == worldSize() - 1) {
        local[2] += 1.0;
    }
    try {
        (void)systems::collectiveFieldRevision(system, two.vector_field, local, comm, texts);
        ADD_FAILURE() << "expected the divergence text";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "field revision differs");
    }
}

namespace {

// An FE-ordered state distributed over the ranks: rank r holds and owns the
// rows i with i % size == r, read through a sparse test vector.  Each row has
// exactly one owner on every rank count.
std::unique_ptr<systems::testing::BoundaryReductionSparseReadVector> partitionedState(
    const std::vector<svmp::FE::Real>& values)
{
    const int rank = worldRank();
    const int size = worldSize();
    std::unordered_map<svmp::FE::GlobalIndex, svmp::FE::Real> local;
    std::vector<svmp::FE::GlobalIndex> owned;
    for (std::size_t i = static_cast<std::size_t>(rank); i < values.size(); i += static_cast<std::size_t>(size)) {
        local.emplace(static_cast<svmp::FE::GlobalIndex>(i), values[i]);
        owned.push_back(static_cast<svmp::FE::GlobalIndex>(i));
    }
    auto vector = std::make_unique<systems::testing::BoundaryReductionSparseReadVector>(
        static_cast<svmp::FE::GlobalIndex>(values.size()), std::move(local));
    vector->certifyOwnedRows(std::move(owned));
    return vector;
}

using svmp::FE::timestepping::test::bits;

} // namespace

// The FE-ordered capture of a distributed state is the state, bit for bit
// (-0 included), on every rank: the 16 rows of the two-field state of a
// tetrahedron, the 12 of the same fields on a quadrilateral, and a state of
// three full chunks and a partial one.  A row with two owners and a rank whose
// owned rows are not ordered are refused on every rank with their texts.
TEST(SystemCollectivesMPI, FeOrderedCaptureReplicatesAPartitionedStateBitForBit)
{
    const auto comm = world();
    for (const std::size_t n : {std::size_t{16}, std::size_t{12}, 3u * systems::kWordChunkCapacity + 17u}) {
        SCOPED_TRACE(n);
        const auto state = fixedState(n);
        auto vector = partitionedState(state);
        EXPECT_EQ(bits(systems::captureFeOrderedVectorCollectively(*vector, comm)), bits(state));
    }

    const auto state = fixedState(16u);
    if (worldSize() > 1) {
        // Every rank also claims row 0 (rank 0 already owns it).
        std::unordered_map<svmp::FE::GlobalIndex, svmp::FE::Real> local{{0, state[0]}};
        std::vector<svmp::FE::GlobalIndex> owned{0};
        for (std::size_t i = static_cast<std::size_t>(worldRank()); i < state.size();
             i += static_cast<std::size_t>(worldSize())) {
            if (i != 0u) {
                local.emplace(static_cast<svmp::FE::GlobalIndex>(i), state[i]);
                owned.push_back(static_cast<svmp::FE::GlobalIndex>(i));
            }
        }
        systems::testing::BoundaryReductionSparseReadVector shared(16, std::move(local));
        shared.certifyOwnedRows(std::move(owned));
        try {
            (void)systems::captureFeOrderedVectorCollectively(shared, comm);
            ADD_FAILURE() << "a row with two owners was accepted";
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(std::string(error.what()),
                      "[svMultiPhysics::Application] Collective FE-vector capture "
                      "requires exactly one backend owner for every FE row.");
        }
    }

    auto unordered = partitionedState(state);
    const bool reversed = worldRank() == worldSize() - 1;
    if (reversed) {
        auto rows = unordered->ownedGlobalRows();
        std::reverse(rows.begin(), rows.end());
        unordered->certifyOwnedRows(std::move(rows));
    }
    try {
        (void)systems::captureFeOrderedVectorCollectively(*unordered, comm);
        ADD_FAILURE() << "unordered owned rows were accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  reversed ? std::string("[svMultiPhysics::Application] Collective FE-vector capture "
                                         "requires strictly ordered, unique, in-range backend-owned rows.")
                           : std::string("[svMultiPhysics::Application] Another active FE communicator rank "
                                         "failed local preparation for collective phase "
                                         "'collective_fe_vector_capture_prepare_before_owned_reads'."));
    }
}

namespace {

// Distinct texts for every refusal and phase of the slice services.
constexpr systems::FieldSliceTexts kSliceTexts{
    .state_layout = "state layout",
    .no_fields = "no fields",
    .invalid_field = "invalid field",
    .slice_outside_state = "slice outside state",
    .slices_overlap = "slices overlap",
    .layout_phase = "slice_layout_phase",
    .layout_differs = "layout differs",
    .layout_digest_differs = "layout digest differs",
    .unordered_rows = "unordered rows",
    .no_read_view = "no read view",
    .read_preparation_phase = "slice_read_preparation_phase",
    .read_phase = "slice_read_phase",
    .row_outside_chunk = "row outside chunk",
    .capture_requires_mpi = "capture requires MPI",
    .one_owner = "one owner",
    .non_finite = "non-finite",
    .state_size_differs = "state size differs",
    .stale_coverage = "stale coverage",
    .stale_layout = "stale layout",
    .metadata_differs = "metadata differs",
    .values_differ = "values differ",
    .consensus_requires_mpi = "consensus requires MPI",
    .digest_differs = "digest differs",
};

// The level a parameter integrator issues for attempt 1 of step 3 from 0.2
// to 0.3, and the endpoint level of the same attempt.
svmp::FE::systems::OperatorStageMeasurementMetadata fixedParameterLevel()
{
    return svmp::FE::timestepping::test::issuedParameterLevel(
        0.5, {.step = 3u, .attempt = 1u, .start = 0.2, .end = 0.2 + 0.1, .dt = 0.1});
}

svmp::FE::systems::OperatorStageMeasurementMetadata fixedEndpointLevel()
{
    return svmp::FE::timestepping::test::issuedEndpointLevel(
        svmp::FE::timestepping::SchemeKind::BackwardEuler,
        {.step = 3u, .attempt = 1u, .start = 0.2, .end = 0.2 + 0.1, .dt = 0.1});
}

// A 16-row snapshot of fixedState: field 0 on rows [0, 12), field 1 on
// rows [12, 16).
systems::FieldSliceSnapshot fixedSnapshot()
{
    const auto state = fixedState(16u);
    return systems::FieldSliceSnapshot{
        .full_state_size = 16,
        .slices = {{.field = 0, .offset = 0, .count = 12,
                    .values = std::vector<svmp::FE::Real>(state.begin(), state.begin() + 12)},
                   {.field = 1, .offset = 12, .count = 4,
                    .values = std::vector<svmp::FE::Real>(state.begin() + 12, state.end())}},
    };
}

using svmp::FE::timestepping::test::thrownText;

} // namespace

// The slices of a distributed two-field state, captured on every rank: the
// field list sorted and made unique, each slice the field's rows bit for bit
// (-0 included), on a tetrahedron and on a quadrilateral.  The overlay writes
// exactly the captured rows into a state and keeps the bits of every other row.
TEST(SystemCollectivesMPI, FieldSlicesOfAPartitionedStateAreCapturedAndOverlaidBitForBit)
{
    const auto comm = world();
    for (const auto type : {svmp::FE::ElementType::Tetra4, svmp::FE::ElementType::Quad4}) {
        SCOPED_TRACE(static_cast<int>(type));
        const auto two = twoFieldSystem(type);
        const auto& system = *two.system;
        const auto n = static_cast<std::size_t>(system.dofHandler().getNumDofs());
        ASSERT_EQ(n, type == svmp::FE::ElementType::Quad4 ? 12u : 16u);
        const auto state = fixedState(n);
        auto vector = partitionedState(state);
        const std::vector<svmp::FE::FieldId> fields{two.scalar_field, two.vector_field, two.scalar_field};
        const auto snapshot = systems::captureFieldSlicesCollectively(system, fields, *vector, comm, kSliceTexts);
        EXPECT_EQ(snapshot.full_state_size, static_cast<svmp::FE::GlobalIndex>(n));
        ASSERT_EQ(snapshot.slices.size(), 2u);
        EXPECT_LT(snapshot.slices[0].field, snapshot.slices[1].field);
        for (const auto& slice : snapshot.slices) {
            EXPECT_EQ(slice.offset, system.fieldDofOffset(slice.field));
            EXPECT_EQ(slice.count, system.fieldDofHandler(slice.field).getNumDofs());
            const auto first = state.begin() + static_cast<std::ptrdiff_t>(slice.offset);
            EXPECT_EQ(bits(slice.values),
                      bits(std::vector<svmp::FE::Real>(first, first + static_cast<std::ptrdiff_t>(slice.count))));
        }
        EXPECT_NO_THROW(systems::requireFieldSliceSnapshotConsensus(fixedParameterLevel(), snapshot, comm,
                                                                    kSliceTexts));

        const std::vector<svmp::FE::FieldId> scalar_only{two.scalar_field};
        const auto scalar = systems::captureFieldSlicesCollectively(system, scalar_only, *vector, comm, kSliceTexts);
        std::vector<svmp::FE::Real> target(n, svmp::FE::Real{7.0});
        systems::overlayFieldSlices(system, scalar_only, scalar, target, kSliceTexts);
        const auto offset = static_cast<std::size_t>(system.fieldDofOffset(two.scalar_field));
        for (std::size_t i = 0; i < n; ++i) {
            const bool overlaid = i >= offset && i < offset + 4u;
            EXPECT_EQ(bits(target[i]), bits(overlaid ? state[i] : svmp::FE::Real{7.0})) << i;
        }
        EXPECT_EQ(thrownText([&] { systems::overlayFieldSlices(system, fields, scalar, target, kSliceTexts); }),
                  "stale coverage");
        EXPECT_EQ(thrownText([&] {
                      (void)systems::captureFieldSlicesCollectively(system, std::vector<svmp::FE::FieldId>{}, *vector,
                                                                    comm, kSliceTexts);
                  }),
                  "no fields");
    }
}

// A rank whose field list differs makes every rank refuse the layout with the
// caller's text, before any value is read.
TEST(SystemCollectivesMPI, FieldSliceLayoutThatDiffersAcrossRanksIsRefusedOnEveryRank)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const auto two = twoFieldSystem();
    const auto& system = *two.system;
    auto vector = partitionedState(fixedState(16u));
    std::vector<svmp::FE::FieldId> fields{two.vector_field};
    if (worldRank() == worldSize() - 1) {
        fields.push_back(two.scalar_field);
    }
    EXPECT_EQ(thrownText([&] {
                  (void)systems::captureFieldSlicesCollectively(system, fields, *vector, world(), kSliceTexts);
              }),
              "layout differs");
}

// The consensus of a slice snapshot runs its three stages in order, each with
// its own text on every rank: a level word or a slice word that differs on one
// rank fails the metadata, a value in the second chunk of a long slice fails
// the values; -0 and +0 differ.  Identical snapshots pass on every rank count.
TEST(SystemCollectivesMPI, FieldSliceConsensusNamesTheStageThatDiffers)
{
    const auto comm = world();
    const auto level = fixedParameterLevel();
    EXPECT_NO_THROW(systems::requireFieldSliceSnapshotConsensus(level, fixedSnapshot(), comm, kSliceTexts));
    const auto chunk = systems::kWordChunkCapacity;
    systems::FieldSliceSnapshot long_slice{
        .full_state_size = static_cast<svmp::FE::GlobalIndex>(chunk + 10u),
        .slices = {{.field = 0, .offset = 0, .count = static_cast<svmp::FE::GlobalIndex>(chunk + 10u),
                    .values = fixedState(chunk + 10u)}},
    };
    EXPECT_NO_THROW(systems::requireFieldSliceSnapshotConsensus(level, long_slice, comm, kSliceTexts));
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const bool differs = worldRank() == worldSize() - 1;
    const auto consensus = [&](const svmp::FE::systems::OperatorStageMeasurementMetadata& at,
                               const systems::FieldSliceSnapshot& snapshot) {
        return thrownText([&] { systems::requireFieldSliceSnapshotConsensus(at, snapshot, comm, kSliceTexts); });
    };
    auto moved_level = level;
    if (differs) {
        moved_level.state_time += 1.0e-3;
    }
    EXPECT_EQ(consensus(moved_level, fixedSnapshot()), "metadata differs");
    auto moved_slice = fixedSnapshot();
    if (differs) {
        moved_slice.slices[1].offset += 1;
    }
    EXPECT_EQ(consensus(level, moved_slice), "metadata differs");
    auto moved_value = long_slice;
    if (differs) {
        moved_value.slices[0].values[chunk + 3u] += 1.0;
    }
    EXPECT_EQ(consensus(level, moved_value), "values differ");
    auto signed_zero = fixedSnapshot();
    ASSERT_EQ(bits(signed_zero.slices[0].values[6]), 0x8000000000000000ull);
    if (differs) {
        signed_zero.slices[0].values[6] = 0.0;
    }
    EXPECT_EQ(consensus(level, signed_zero), "values differ");
}

// The revision of a fixed slice snapshot at a parameter level and at an
// endpoint level keeps the value of the formulation's operator-stage digest it
// replaces (taken from that digest at 50e12b81e on the same snapshot), on every
// rank count; it reads the level, the layout and every value.
TEST(SystemCollectivesMPI, FieldSliceSnapshotRevisionKeepsItsValue)
{
    const auto snapshot = fixedSnapshot();
    EXPECT_EQ(systems::fieldSliceSnapshotRevision(fixedParameterLevel(), snapshot), 0x0803edd8f2af69edull);
    EXPECT_EQ(systems::fieldSliceSnapshotRevision(fixedEndpointLevel(), snapshot), 0x7fbac1dc0487cbbbull);
    auto positive_zero = snapshot;
    positive_zero.slices[0].values[6] = 0.0;
    EXPECT_NE(systems::fieldSliceSnapshotRevision(fixedParameterLevel(), positive_zero),
              systems::fieldSliceSnapshotRevision(fixedParameterLevel(), snapshot));
    auto moved = snapshot;
    moved.slices[1].offset += 1;
    EXPECT_NE(systems::fieldSliceSnapshotRevision(fixedParameterLevel(), moved),
              systems::fieldSliceSnapshotRevision(fixedParameterLevel(), snapshot));
}

namespace {

// The field-slot group of a sample is reduced one collective per value: its
// counts and measures summed, each sum summed, each MaximumSquaredNorm
// accumulator the largest over the ranks (+0.0 where no rank holds more).
TEST(SnapshotSampleReductionMPI, TheGroupIsSummedPerValueAndItsMaximaAreTheLargest)
{
    namespace interfaces = svmp::FE::interfaces;
    using svmp::FE::Real;
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    using Kind = interfaces::SampleMomentKind;
    using Frame = interfaces::SnapshotFrameKind;
    interfaces::SnapshotSampleAccumulators samples;
    samples.moments = {
        {.frame = Frame::TwoSidedTrace, .quantity = interfaces::slotValue(0, 3), .kind = Kind::Integral},
        {.frame = Frame::Volume, .quantity = interfaces::slotValue(0, 3), .kind = Kind::MaximumSquaredNorm},
        {.frame = Frame::BoundarySubset, .quantity = interfaces::lawOutput(0), .kind = Kind::Integral},
        {.frame = Frame::Volume, .quantity = interfaces::slotValue(1, 1), .kind = Kind::SquaredNorm,
         .side = svmp::FE::geometry::CutIntegrationSide::Positive},
    };
    samples.markers.push_back({.marker = 5, .point_counts = {1u, 0u}, .measures = {0.5, 0.0}, .sums = {0.25}});
    const Real r = static_cast<Real>(rank);
    samples.group = interfaces::SnapshotSampleAccumulators::Group{
        .point_counts = {static_cast<std::uint64_t>(rank), 1u, 2u},
        .measures = {0.5 * r, 1.0, 0.125},
        .sums = {r, -r, 1.0, rank == size - 1 ? 9.0 : 0.0, 0.0625 * r},
    };
    interfaces::reduceSnapshotSamples(samples, world());
    Real triangle = 0.0;
    Real minus = 0.0;
    Real eighths = 0.0;
    Real sixteenths = 0.0;
    std::uint64_t ranks = 0;
    for (int k = 0; k < size; ++k) {
        triangle += 0.5 * static_cast<Real>(k);
        minus += -static_cast<Real>(k);
        eighths += 0.125;
        sixteenths += 0.0625 * static_cast<Real>(k);
        ranks += static_cast<std::uint64_t>(k);
    }
    ASSERT_TRUE(samples.group.has_value());
    const auto& group = *samples.group;
    EXPECT_EQ(group.point_counts, (std::array<std::uint64_t, 3>{ranks, static_cast<std::uint64_t>(size),
                                                                2u * static_cast<std::uint64_t>(size)}));
    EXPECT_EQ(group.measures[0], triangle);
    EXPECT_EQ(group.measures[1], static_cast<Real>(size));
    EXPECT_EQ(group.measures[2], eighths);
    EXPECT_EQ(group.sums[0], -minus);
    EXPECT_EQ(group.sums[1], minus);
    EXPECT_EQ(group.sums[2], static_cast<Real>(size));
    EXPECT_EQ(group.sums[3], 9.0) << "the largest, not the sum";
    EXPECT_EQ(group.sums[4], sixteenths);
    EXPECT_EQ(samples.markers.front().sums.front(), 0.25 * static_cast<Real>(size));
}

} // namespace
