/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_AcceptedStageRecordsMPI.cpp
 * @brief The accepted-stage record collectives on several ranks: every rank
 *        agrees on a failure of any rank, then on the words, and changes its
 *        records on every rank or none.
 *
 * The failing rank is the last one, so each case runs at any rank count of
 * two or more.  The MPI collective trace (SVMP_MPI_COLLECTIVE_TRACE) shows
 * the label and the count of every reduction, which pins the labels taken
 * from the texts and the number of words agreed on.
 */

#include <gtest/gtest.h>

#include "Core/FEException.h"
#include "Systems/AcceptedStageRecords.h"
#include "Tests/Unit/Systems/AcceptedStageRecordsTestSupport.h"

#include <mpi.h>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <optional>
#include <ostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace systems = svmp::FE::systems;
namespace record_support = systems::record_support;
namespace group_test = systems::accepted_group_test;
using group_test::invalidArgument;
using group_test::runtimeError;
using group_test::thrownBy;
using Words = record_support::MeshBoundaryConsensusTokens;
using Thrown = std::pair<std::string, std::string>;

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

bool lastRank()
{
    return worldRank() == worldSize() - 1;
}

systems::CollectiveCommunicator world()
{
    return systems::CollectiveCommunicator(MPI_COMM_WORLD);
}

/// The label and the count of one traced reduction.
struct TracedReduction {
    std::string label;
    int count{0};
    friend bool operator==(const TracedReduction&, const TracedReduction&) = default;
};

std::ostream& operator<<(std::ostream& os, const TracedReduction& reduction)
{
    return os << reduction.label << " x" << reduction.count;
}

/// The reductions @p work traces on this rank, in order (one per "before"
/// line).  Rethrows what @p work throws once the trace is off again.
template <class Work>
std::vector<TracedReduction> tracedReductions(Work&& work)
{
    constexpr const char* kTrace = "SVMP_MPI_COLLECTIVE_TRACE";
    EXPECT_EQ(setenv(kTrace, "1", 1), 0);
    testing::internal::CaptureStderr();
    std::exception_ptr failure;
    try {
        std::forward<Work>(work)();
    } catch (...) {
        failure = std::current_exception();
    }
    const std::string text = testing::internal::GetCapturedStderr();
    EXPECT_EQ(unsetenv(kTrace), 0);
    if (failure) {
        std::rethrow_exception(failure);
    }
    std::vector<TracedReduction> reductions;
    const std::regex line(R"(^\[MPI_TRACE\] phase=before seq=\d+ rank=\d+ size=\d+ label=(\S+) count=(\d+) )");
    std::istringstream lines(text);
    for (std::string entry; std::getline(lines, entry);) {
        std::smatch match;
        if (std::regex_search(entry, match, line)) {
            reductions.push_back({match[1].str(), std::stoi(match[2].str())});
        }
    }
    return reductions;
}

} // namespace

// A failure of any rank is agreed first (the failing rank rethrows its own
// exception, the others throw the remote text with the given kind), then
// the words: a different word count or a different word fails on every
// rank.  A word without cross-rank identity is refused on several ranks.
TEST(AcceptedStageRecordsMPI, AgreedRecordWordsAgreeOnFailureThenOnWords)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    const auto& texts = group_test::kPreflightTexts;
    const auto agree = [&](const systems::AgreedRecordWordsTexts& with, auto&& local) {
        return thrownBy([&] { systems::requireAgreedRecordWords(world(), with, local); });
    };

    const auto same_words = [](Words& words, bool&) {
        record_support::appendMeshBoundaryToken(words, 11u);
        record_support::appendMeshBoundaryToken(words, 12u);
    };
    EXPECT_EQ(agree(texts, same_words), (Thrown{"none", ""}));

    const auto fails_on_last_rank = [](Words& words, bool&) {
        record_support::appendMeshBoundaryToken(words, 11u);
        if (lastRank()) {
            throw std::runtime_error("local failure");
        }
    };
    EXPECT_EQ(agree(texts, fails_on_last_rank),
              lastRank() ? runtimeError("local failure") : invalidArgument(texts.remote_failure));
    auto runtime_texts = texts;
    runtime_texts.remote_kind = systems::RemoteRankFailure::Kind::Runtime;
    EXPECT_EQ(agree(runtime_texts, fails_on_last_rank),
              lastRank() ? runtimeError("local failure") : runtimeError(texts.remote_failure));

    const auto opaque_on_last_rank = [](Words& words, bool& opaque) {
        record_support::appendMeshBoundaryToken(words, 11u);
        opaque = lastRank();
    };
    EXPECT_EQ(agree(texts, opaque_on_last_rank),
              lastRank() ? invalidArgument(texts.opaque_words) : invalidArgument(texts.remote_failure));

    const auto longer_on_last_rank = [](Words& words, bool&) {
        record_support::appendMeshBoundaryToken(words, 11u);
        if (lastRank()) {
            record_support::appendMeshBoundaryToken(words, 12u);
        }
    };
    EXPECT_EQ(agree(texts, longer_on_last_rank), invalidArgument(texts.consensus.count_differs));
    auto reductions = tracedReductions([&] { static_cast<void>(agree(texts, longer_on_last_rank)); });
    EXPECT_EQ(reductions, (std::vector<TracedReduction>{{texts.phase, 1},
                                                        {texts.consensus.count_minimum_phase, 1},
                                                        {texts.consensus.count_maximum_phase, 1}}));

    const auto differs_on_last_rank = [](Words& words, bool&) {
        record_support::appendMeshBoundaryToken(words, 11u);
        record_support::appendMeshBoundaryToken(words, lastRank() ? 13u : 12u);
    };
    EXPECT_EQ(agree(texts, differs_on_last_rank), invalidArgument(texts.consensus.words_differ));
    reductions = tracedReductions([&] { static_cast<void>(agree(texts, differs_on_last_rank)); });
    EXPECT_EQ(reductions, (std::vector<TracedReduction>{{texts.phase, 1},
                                                        {texts.consensus.count_minimum_phase, 1},
                                                        {texts.consensus.count_maximum_phase, 1},
                                                        {texts.consensus.minimum_phase, 2},
                                                        {texts.consensus.maximum_phase, 2}}));
}

// The remote kind overload of the record phase: the failure action runs on
// every rank, the failing rank rethrows, the others throw the given kind.
TEST(AcceptedStageRecordsMPI, RecordPhaseRemoteFailureTakesItsKind)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    using Kind = systems::RemoteRankFailure::Kind;
    for (const auto kind : {Kind::Runtime, Kind::InvalidArgument}) {
        bool rolled_back = false;
        const auto thrown = thrownBy([&] {
            systems::runCollectiveRecordPhase(
                world(), "test/phase", "test: another rank failed", kind,
                [] {
                    if (lastRank()) {
                        throw std::runtime_error("local failure");
                    }
                },
                [&] { rolled_back = true; });
        });
        EXPECT_TRUE(rolled_back);
        if (lastRank()) {
            EXPECT_EQ(thrown, runtimeError("local failure"));
        } else if (kind == Kind::Runtime) {
            EXPECT_EQ(thrown, runtimeError("test: another rank failed"));
        } else {
            EXPECT_EQ(thrown, invalidArgument("test: another rank failed"));
        }
    }
}

// Words without cross-rank identity are refused when the communicator has
// several ranks and admitted on a one-rank communicator.
TEST(AcceptedStageRecordsMPI, OpaqueWordsAreRefusedOnSeveralRanks)
{
    const auto& texts = group_test::kPreflightTexts;
    const auto opaque_words = [](Words& words, bool& opaque) {
        record_support::appendMeshBoundaryToken(words, 11u);
        opaque = true;
    };
    EXPECT_EQ(thrownBy([&] {
                  systems::requireAgreedRecordWords(
                      systems::CollectiveCommunicator(MPI_COMM_SELF), texts, opaque_words);
              }),
              (Thrown{"none", ""}));
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    EXPECT_EQ(thrownBy([&] { systems::requireAgreedRecordWords(world(), texts, opaque_words); }),
              invalidArgument(texts.opaque_words));
}

// ---- Staging on every rank or none ----

namespace {

using group_test::GroupStore;
using group_test::stampOfStep;
using systems::AcceptedStageRecords;

/// Stage group_test::groupFor(@p stamp) on every rank.
void stageGroup(AcceptedStageRecords<GroupStore>& records,
                const systems::AcceptedGroupStamp& stamp,
                double value = 1.0,
                std::uint64_t local_provenance = 0u)
{
    records.stagePendingCollectively(
        world(),
        [&] { return group_test::groupFor(stamp, value, local_provenance); },
        group_test::kStagePhase,
        group_test::kStageRemote,
        group_test::kStageOverflow);
}

/// Every rank holds a history of @p size records, no pending group and no
/// transaction.
void expectSettled(const AcceptedStageRecords<GroupStore>& records, std::size_t size)
{
    EXPECT_EQ(records.history().size(), size);
    EXPECT_TRUE(records.pending().empty());
    EXPECT_FALSE(records.transactionActive());
}

} // namespace

// A staging that fails on one rank stages nothing on any rank: no pending
// group, no transaction, the declarations still open.  A full retry stages
// on every rank.
TEST(AcceptedStageRecordsMPI, OneRankStagingFailureLeavesNoPendingGroup)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    const auto thrown = thrownBy([&] {
        records.stagePendingCollectively(
            world(),
            [] {
                if (lastRank()) {
                    throw std::runtime_error("build failed");
                }
                return group_test::groupFor(stampOfStep(1u));
            },
            group_test::kStagePhase,
            group_test::kStageRemote,
            group_test::kStageOverflow);
    });
    EXPECT_EQ(thrown, lastRank() ? runtimeError("build failed") : invalidArgument(group_test::kStageRemote));
    expectSettled(records, 0u);
    EXPECT_TRUE(records.declarationsOpen());

    const auto reductions = tracedReductions([&] { stageGroup(records, stampOfStep(1u)); });
    EXPECT_EQ(reductions, (std::vector<TracedReduction>{{group_test::kStagePhase, 1}}));
    EXPECT_EQ(records.pending().size(), 2u);
    EXPECT_TRUE(records.declarationsFrozen());
}
