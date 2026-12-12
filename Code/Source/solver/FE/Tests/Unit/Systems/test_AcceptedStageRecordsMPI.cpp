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
 *        records on every rank or none; the endpoint binding and the endpoint
 *        check of accepted stages agree before any rank changes or refuses.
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
#include "TimeStepping/StepIntegration.h"

#include <mpi.h>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <optional>
#include <ostream>
#include <regex>
#include <span>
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

/// Stage group_test::groupFor(@p stamp) on every rank of @p collective.
void stageGroup(AcceptedStageRecords<GroupStore>& records,
                const systems::AcceptedGroupStamp& stamp,
                double value = 1.0,
                std::uint64_t local_provenance = 0u,
                const systems::CollectiveCommunicator& collective = world())
{
    records.stagePendingCollectively(
        collective,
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
// and commits on every rank.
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
    EXPECT_EQ(records.commitAcceptedGroup(world(), stampOfStep(1u), group_test::GroupFamily{},
                                          group_test::kGroupTexts),
              std::optional<std::size_t>(0u));
    expectSettled(records, 2u);
}

// ---- The collective commit ----

namespace {

using group_test::GroupFamily;
using group_test::kGroupTexts;

/// The reductions of a commit that agrees on @p words words and publishes.
std::vector<TracedReduction> publishingCommit(int words)
{
    const auto& consensus = kGroupTexts.preflight.consensus;
    return {{kGroupTexts.preflight.phase, 1},
            {consensus.count_minimum_phase, 1},
            {consensus.count_maximum_phase, 1},
            {consensus.minimum_phase, words},
            {consensus.maximum_phase, words},
            {kGroupTexts.publish_phase, 1}};
}

} // namespace

// A full commit publishes on every rank.  A family check that fails on one
// rank, or words that differ on one rank, publish nowhere and leave every
// rank's pending group and history as they were.
TEST(AcceptedStageRecordsMPI, CommitPublishesOnEveryRankOrNone)
{
    if (worldSize() < 2) {
        GTEST_SKIP() << "needs at least two ranks";
    }
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    const auto commit = [&](const systems::AcceptedGroupStamp& accepted, const GroupFamily& family) {
        return records.commitAcceptedGroup(world(), accepted, family, kGroupTexts);
    };

    // Words: 1 declaration count, 2 declaration words, 1 pending count,
    // 4 record words, 3 stamp words, 1 empty-history word, 1 replay flag.
    stageGroup(records, stampOfStep(1u));
    std::optional<std::size_t> first;
    auto reductions = tracedReductions([&] { first = commit(stampOfStep(1u), GroupFamily{}); });
    EXPECT_EQ(first, std::optional<std::size_t>(0u));
    EXPECT_EQ(reductions, publishingCommit(13));
    expectSettled(records, 2u);

    stageGroup(records, stampOfStep(2u), 2.0, static_cast<std::uint64_t>(worldRank()));
    const GroupFamily refusing{.refuses_consistency = lastRank()};
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commit(stampOfStep(2u), refusing)); }),
              lastRank() ? invalidArgument(group_test::kInconsistent)
                         : invalidArgument(kGroupTexts.preflight.remote_failure));
    const GroupFamily longer{.appends_extra_word = lastRank()};
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commit(stampOfStep(2u), longer)); }),
              invalidArgument(kGroupTexts.preflight.consensus.count_differs));
    const GroupFamily flipped{.flips_value_word = lastRank()};
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commit(stampOfStep(2u), flipped)); }),
              invalidArgument(kGroupTexts.preflight.consensus.words_differ));
    EXPECT_EQ(records.history().size(), 2u);
    EXPECT_EQ(records.pending().size(), 2u);
    EXPECT_FALSE(records.transactionActive());

    // The same group commits once every rank agrees.  Words: as above, with
    // the history size and the latest group's 4 record words in place of
    // the empty-history word.
    reductions = tracedReductions([&] { first = commit(stampOfStep(2u), GroupFamily{}); });
    EXPECT_EQ(first, std::optional<std::size_t>(2u));
    EXPECT_EQ(reductions, publishingCommit(17));
    expectSettled(records, 4u);

    // A replay whose rank-local provenance differs on the last rank only is
    // refused there and agreed as a failure everywhere.
    stageGroup(records, stampOfStep(2u), 2.0,
               static_cast<std::uint64_t>(worldRank()) + (lastRank() ? 1u : 0u));
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commit(stampOfStep(2u), GroupFamily{})); }),
              lastRank() ? invalidArgument(kGroupTexts.replay_differs)
                         : invalidArgument(kGroupTexts.preflight.remote_failure));
    // An identical replay publishes nothing on any rank and makes no
    // publication reduction.
    stageGroup(records, stampOfStep(2u), 2.0, static_cast<std::uint64_t>(worldRank()));
    reductions = tracedReductions([&] { first = commit(stampOfStep(2u), GroupFamily{}); });
    EXPECT_EQ(first, std::nullopt);
    auto replay = publishingCommit(17);
    replay.pop_back();
    EXPECT_EQ(reductions, replay);
    expectSettled(records, 4u);
}

// ---- A one-rank context ----

// On a one-rank communicator (MPI_COMM_SELF on every rank, so the case runs
// at any rank count) the agreed words, the staging, the commit and the
// replays make no collective call: the trace shows no reduction.  A
// refusal throws the rank's own text, never the remote one.
TEST(AcceptedStageRecordsMPI, OneRankContextMakesNoCollectiveCall)
{
    const systems::CollectiveCommunicator self(MPI_COMM_SELF);
    ASSERT_EQ(self.size(), 1);
    const std::vector<TracedReduction> none;
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    const auto commit = [&](const systems::AcceptedGroupStamp& accepted) {
        return records.commitAcceptedGroup(self, accepted, GroupFamily{}, kGroupTexts);
    };

    const auto opaque_words = [](Words& words, bool& opaque) {
        record_support::appendMeshBoundaryToken(words, 11u);
        opaque = true;
    };
    EXPECT_EQ(tracedReductions([&] {
                  systems::requireAgreedRecordWords(self, group_test::kPreflightTexts, opaque_words);
              }),
              none);

    Thrown thrown;
    EXPECT_EQ(tracedReductions([&] {
                  thrown = thrownBy([&] {
                      records.stagePendingCollectively(
                          self,
                          []() -> std::vector<group_test::GroupRecord> {
                              throw std::runtime_error("build failed");
                          },
                          group_test::kStagePhase,
                          group_test::kStageRemote,
                          group_test::kStageOverflow);
                  });
              }),
              none);
    EXPECT_EQ(thrown, runtimeError("build failed"));
    expectSettled(records, 0u);
    EXPECT_TRUE(records.declarationsOpen());

    std::optional<std::size_t> first;
    for (const std::uint64_t step : {1u, 2u}) {
        EXPECT_EQ(tracedReductions([&] { stageGroup(records, stampOfStep(step), 1.0, 0u, self); }), none);
        EXPECT_EQ(tracedReductions([&] { first = commit(stampOfStep(step)); }), none);
        EXPECT_EQ(first, std::optional<std::size_t>(2u * (step - 1u)));
    }
    expectSettled(records, 4u);

    // An identical replay publishes nothing; a replay with another rank-local
    // provenance is refused with the commit's own text.
    stageGroup(records, stampOfStep(2u), 1.0, 0u, self);
    EXPECT_EQ(tracedReductions([&] { first = commit(stampOfStep(2u)); }), none);
    EXPECT_EQ(first, std::nullopt);
    expectSettled(records, 4u);
    stageGroup(records, stampOfStep(2u), 1.0, 1u, self);
    EXPECT_EQ(tracedReductions([&] {
                  thrown = thrownBy([&] { static_cast<void>(commit(stampOfStep(2u))); });
              }),
              none);
    EXPECT_EQ(thrown, invalidArgument(kGroupTexts.replay_differs));
    EXPECT_EQ(records.history().size(), 4u);
    EXPECT_EQ(records.pending().size(), 2u);
    EXPECT_FALSE(records.transactionActive());
}

// ---- The provenance of an accepted stage ----

namespace {

/// The stages of the binding cases: an endpoint level at 1.1 and one at 0.9,
/// reconstructed at kProvenanceState.
const std::vector<double> kProvenanceState{0.0, 1.5, -2.0, -0.0};

std::vector<systems::OperatorStageMeasurementMetadata> provenanceLevels()
{
    return {svmp::FE::timestepping::endpointTimeLevel(1.1),
            svmp::FE::timestepping::endpointTimeLevel(0.9)};
}

} // namespace

// The binding agrees on the endpoint revision, then on the stage count, then
// on each recomputed stage revision, before it changes any stage: a
// difference on the last rank alone throws the same text on every rank and
// leaves every rank's stages as they were.  Agreed inputs bind every stage
// on every rank.
TEST(AcceptedStageRecordsMPI, EndpointBindingAgreesOnEveryRankBeforeItBinds)
{
    using group_test::kEndpointBindingTexts;
    const auto levels = provenanceLevels();
    const auto unbound = group_test::provenanceStages(levels, kProvenanceState);
    const auto bind = [&](std::vector<group_test::ProvenanceStage>& stages,
                          std::uint64_t endpoint_revision,
                          const std::vector<double>& state) {
        return thrownBy([&] {
            systems::bindAcceptedStagesToEndpointRevision(
                std::span(stages), endpoint_revision, state, world(), kEndpointBindingTexts);
        });
    };
    const auto expect_unbound = [&](const std::vector<group_test::ProvenanceStage>& stages) {
        ASSERT_EQ(stages.size(), unbound.size());
        for (std::size_t index = 0u; index < stages.size(); ++index) {
            EXPECT_EQ(stages[index].endpoint_state_revision, 5u);
            EXPECT_EQ(stages[index].stage_state_revision, unbound[index].stage_state_revision);
        }
    };

    // The endpoint revision: another value, or zero, on the last rank.
    auto stages = unbound;
    EXPECT_EQ(bind(stages, lastRank() ? 12u : 11u, kProvenanceState),
              runtimeError(kEndpointBindingTexts.endpoint_revision));
    expect_unbound(stages);
    EXPECT_EQ(bind(stages, lastRank() ? 0u : 11u, kProvenanceState),
              runtimeError(kEndpointBindingTexts.endpoint_revision));
    expect_unbound(stages);

    // The stage count: one stage fewer on the last rank.
    auto fewer = unbound;
    if (lastRank()) {
        fewer.pop_back();
    }
    EXPECT_EQ(bind(fewer, 11u, kProvenanceState), runtimeError(kEndpointBindingTexts.coverage));
    EXPECT_EQ(fewer.front().endpoint_state_revision, 5u);

    // A recomputed revision: another stage state, or another stage time of the
    // second stage, on the last rank.
    auto changed_state = kProvenanceState;
    if (lastRank()) {
        changed_state[1] = 2.5;
    }
    EXPECT_EQ(bind(stages, 11u, changed_state), runtimeError(kEndpointBindingTexts.stage_revision));
    expect_unbound(stages);
    auto moved = unbound;
    if (lastRank()) {
        moved.back().stage_level = svmp::FE::timestepping::endpointTimeLevel(0.8);
    }
    EXPECT_EQ(bind(moved, 11u, kProvenanceState), runtimeError(kEndpointBindingTexts.stage_revision));
    expect_unbound(moved);

    // Agreed: every stage binds on every rank.
    EXPECT_EQ(bind(stages, 11u, kProvenanceState), Thrown("none", ""));
    for (std::size_t index = 0u; index < stages.size(); ++index) {
        EXPECT_EQ(stages[index].endpoint_state_revision, 11u);
        EXPECT_EQ(stages[index].stage_state_revision,
                  systems::acceptedStageRevision(3u, 11u, 7u, levels[index], kProvenanceState));
        EXPECT_EQ(stages[index].payload, static_cast<int>(index));
    }
    const auto [minimum, maximum] = systems::collectiveMinMaxUint64(stages.back().stage_state_revision, world());
    EXPECT_EQ(minimum, maximum);
}

// The endpoint check enters the state-revision collective on every rank
// before any rank tests its bound revision: with every bound revision zero
// and a state that differs on the last rank, every rank throws the
// disagreement text, not the change text.  A zero bound revision on the last
// rank alone fails there after the collective, and the ranks stay in step.
TEST(AcceptedStageRecordsMPI, EndpointUnchangedComputesTheRevisionOnEveryRankFirst)
{
    using group_test::kEndpointChanged;
    using group_test::kStateRevisionDisagreement;
    const std::vector<double> endpoint{0.25, -1.0, 3.5};
    const auto revision = systems::stateRevision(endpoint);
    const auto check = [&](std::uint64_t bound, const std::vector<double>& state) {
        return thrownBy([&] {
            systems::requireEndpointUnchanged(bound, state, world(), kStateRevisionDisagreement, kEndpointChanged);
        });
    };

    auto differing = endpoint;
    if (lastRank()) {
        differing.back() = 4.5;
    }
    ASSERT_EQ(check(0u, differing), runtimeError(kStateRevisionDisagreement));
    EXPECT_EQ(check(revision, differing), runtimeError(kStateRevisionDisagreement));

    EXPECT_EQ(check(lastRank() ? 0u : revision, endpoint),
              lastRank() ? runtimeError(kEndpointChanged) : Thrown("none", ""));
    const std::uint64_t marker = 0x5a5au;
    const auto [minimum, maximum] = systems::collectiveMinMaxUint64(marker, world());
    EXPECT_EQ(minimum, marker);
    EXPECT_EQ(maximum, marker);

    EXPECT_EQ(check(revision, endpoint), Thrown("none", ""));
}
