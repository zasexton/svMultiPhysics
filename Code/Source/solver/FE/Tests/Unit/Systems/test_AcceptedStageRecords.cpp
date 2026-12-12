/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Core/FEException.h"
#include "Systems/AcceptedStageRecords.h"
#include "Systems/FESystem.h"

#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/Systems/AcceptedStageRecordsTestSupport.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using svmp::FE::systems::AcceptedGroupStamp;
using svmp::FE::systems::AcceptedStageRecordStore;
using svmp::FE::systems::AcceptedStageRecords;
using svmp::FE::systems::FESystem;
using svmp::FE::systems::acceptedGroupCount;
using svmp::FE::systems::acceptedGroupStamp;
using svmp::FE::systems::acceptedStageRecords;
using svmp::FE::systems::latestAcceptedGroupBegin;
using svmp::FE::systems::requireAcceptedGroupOrder;
using svmp::FE::systems::requireIdenticalReplay;
using svmp::FE::systems::runCollectiveRecordPhase;
namespace record_support = svmp::FE::systems::record_support;
namespace ts = svmp::FE::timestepping;
using svmp::FE::systems::accepted_group_test::invalidArgument;
using svmp::FE::systems::accepted_group_test::runtimeError;
using svmp::FE::systems::accepted_group_test::thrownBy;

struct TestDeclaration {
    int marker{-1};
    std::string owner{};
};

struct TestRecord {
    int marker{-1};
    int step{0};
    double value{0.0};
};

using TestStore = AcceptedStageRecordStore<TestDeclaration, TestRecord>;
struct OtherTag {};
using OtherStore =
    AcceptedStageRecordStore<TestDeclaration, TestRecord, OtherTag>;

std::shared_ptr<svmp::FE::forms::test::SingleTetraMeshAccess> tetraMesh()
{
    return std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
}

/// A one-rank collective: every phase agrees locally.
svmp::FE::systems::CollectiveCommunicator serialCollective()
{
    return {};
}

std::vector<TestRecord> group(int step)
{
    return {TestRecord{.marker = 1, .step = step, .value = 0.5 * step},
            TestRecord{.marker = 2, .step = step, .value = -1.0 * step}};
}

/// The attachment checks on an FE system built on any mesh.
void expectStoreIsAnAttachmentSharedByHandlesAndKeyedByTag(FESystem& system)
{
    const FESystem& const_system = system;
    EXPECT_FALSE(acceptedStageRecords<TestStore>(const_system).exists());
    EXPECT_TRUE(acceptedStageRecords<TestStore>(const_system).declarations().empty());
    EXPECT_TRUE(acceptedStageRecords<TestStore>(const_system).history().empty());

    acceptedStageRecords<TestStore>(system).declare(
        TestDeclaration{.marker = 3, .owner = "first"});
    auto second_handle = acceptedStageRecords<TestStore>(system);
    ASSERT_EQ(second_handle.declarations().size(), 1u);
    EXPECT_EQ(second_handle.declarations()[0].owner, "first");
    EXPECT_EQ(&second_handle.store(), system.findAttachment<TestStore>());

    const auto view = acceptedStageRecords<TestStore>(const_system);
    ASSERT_TRUE(view.exists());
    EXPECT_EQ(view.declarations().size(), 1u);

    // A different tag is a different family.
    EXPECT_EQ(system.findAttachment<OtherStore>(), nullptr);
    EXPECT_TRUE(acceptedStageRecords<OtherStore>(system).declarations().empty());
    EXPECT_NE(static_cast<const void*>(system.findAttachment<OtherStore>()),
              static_cast<const void*>(system.findAttachment<TestStore>()));
}

} // namespace

TEST(AcceptedStageRecords, StoreIsAnAttachmentSharedByHandlesAndKeyedByTag)
{
    FESystem system(tetraMesh());
    expectStoreIsAnAttachmentSharedByHandlesAndKeyedByTag(system);
}

// The store reads no cell: the same checks on a quadrilateral mesh.
TEST(AcceptedStageRecords, StoreIsAnAttachmentOnATensorProductMesh)
{
    FESystem system(
        std::make_shared<svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh>());
    expectStoreIsAnAttachmentSharedByHandlesAndKeyedByTag(system);
}

TEST(AcceptedStageRecords, StageReplacesThePendingGroupAndDiscardEndsTheAttempt)
{
    TestStore store;
    AcceptedStageRecords<TestStore> records(store);
    records.declare(TestDeclaration{.marker = 1, .owner = "a"});
    records.declare(TestDeclaration{.marker = 2, .owner = "b"});
    EXPECT_FALSE(records.declarationsFrozen());
    records.freezeDeclarations();
    EXPECT_TRUE(records.declarationsFrozen());

    records.beginTransaction();
    EXPECT_TRUE(records.transactionActive());
    records.stagePending(group(1));
    records.endTransaction();
    EXPECT_FALSE(records.transactionActive());
    ASSERT_EQ(records.pending().size(), 2u);
    EXPECT_EQ(records.pending()[1].value, -1.0);

    // A second stage of the same attempt replaces the group.
    records.stagePending(group(2));
    ASSERT_EQ(records.pending().size(), 2u);
    EXPECT_EQ(records.pending()[0].step, 2);

    // Owners bind more evidence into the pending records.
    records.mutablePending()[0].value = 7.0;
    EXPECT_EQ(store.pending[0].value, 7.0);

    records.beginTransaction();
    records.discardPending();
    EXPECT_TRUE(records.pending().empty());
    EXPECT_FALSE(records.transactionActive());
    EXPECT_TRUE(records.history().empty());
    EXPECT_TRUE(records.declarationsFrozen());
}

TEST(AcceptedStageRecords, PublishMovesThePendingGroupToTheHistory)
{
    TestStore store;
    AcceptedStageRecords<TestStore> records(store);
    const auto collective = serialCollective();

    records.stagePending(group(1));
    EXPECT_EQ(records.publishPendingCollectively(
                  collective, "test/publish", "remote failure"),
              0u);
    EXPECT_TRUE(records.pending().empty());
    EXPECT_FALSE(records.transactionActive());
    ASSERT_EQ(records.history().size(), 2u);

    records.stagePending(group(2));
    EXPECT_EQ(records.publishPendingCollectively(
                  collective, "test/publish", "remote failure"),
              2u);
    ASSERT_EQ(records.history().size(), 4u);
    EXPECT_EQ(records.history()[2].step, 2);
    EXPECT_EQ(records.history()[3].marker, 2);

    // An identical replay drops its group without publishing.
    records.stagePending(group(2));
    records.clearPending();
    EXPECT_TRUE(records.pending().empty());
    EXPECT_EQ(records.history().size(), 4u);

    // An empty pending group publishes nothing.
    EXPECT_EQ(records.publishPendingCollectively(
                  collective, "test/publish", "remote failure"),
              4u);
    EXPECT_EQ(records.history().size(), 4u);
}

TEST(AcceptedStageRecords, HistoryAppendsAndGrowsGeometrically)
{
    TestStore store;
    AcceptedStageRecords<TestStore> records(store);
    records.reserveHistory(3u);
    EXPECT_GE(store.history.capacity(), 3u);
    for (int step = 0; step < 3; ++step) {
        records.appendHistory(TestRecord{.marker = 1, .step = step});
    }
    const auto capacity = store.history.capacity();
    ASSERT_EQ(records.history().size(), 3u);

    // Within capacity: no reallocation.
    records.growHistoryFor(capacity - 3u);
    EXPECT_EQ(store.history.capacity(), capacity);

    // Beyond capacity: at least twice the capacity.
    records.growHistoryFor(capacity - 3u + 1u);
    EXPECT_GE(store.history.capacity(), 2u * capacity);
    EXPECT_EQ(records.history()[2].step, 2);
}

TEST(AcceptedStageRecords, CollectivePhaseRethrowsTheLocalFailureAfterTheFailureAction)
{
    const auto collective = serialCollective();
    int calls = 0;
    EXPECT_NO_THROW(runCollectiveRecordPhase(
        collective, "test/phase", "remote failure", [&] { ++calls; }));
    EXPECT_EQ(calls, 1);

    bool rolled_back = false;
    try {
        runCollectiveRecordPhase(
            collective,
            "test/phase",
            "remote failure",
            [] { throw std::runtime_error("local failure"); },
            [&] { rolled_back = true; });
        FAIL() << "the local failure was not rethrown";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "local failure");
    }
    EXPECT_TRUE(rolled_back);

    // Without a failure, the failure action does not run.
    rolled_back = false;
    runCollectiveRecordPhase(
        collective, "test/phase", "remote failure", [] {}, [&] {
            rolled_back = true;
        });
    EXPECT_FALSE(rolled_back);
}

// ---- The accepted step and the local decision on a group ----

// The stamp of a level is its prospective accepted step, its step end time
// and its step length, whichever body issued it; each of the three decides
// equality, and a NaN never compares equal.
TEST(AcceptedStageRecords, AcceptedGroupStampReadsTheStagedStepTimeAndLength)
{
    const ts::test::IssuedAttempt attempt{
        .step = 7u, .attempt = 2u, .start = 1.25, .end = 1.5, .dt = 0.25};
    const auto endpoint = ts::test::issuedEndpointLevel(
        ts::SchemeKind::BackwardEuler, attempt);
    const auto parameter = ts::test::issuedParameterLevel(0.5, attempt);
    for (const auto& level : {endpoint, parameter}) {
        const auto stamp = acceptedGroupStamp(level);
        EXPECT_EQ(stamp.step, level.prospective_accepted_step);
        EXPECT_EQ(ts::test::bits(stamp.time), ts::test::bits(level.step_end_time));
        EXPECT_EQ(ts::test::bits(stamp.dt), ts::test::bits(level.dt));
        EXPECT_EQ(stamp, (AcceptedGroupStamp{.step = 7u, .time = 1.5, .dt = 0.25}));
    }
    EXPECT_EQ(acceptedGroupStamp(endpoint), acceptedGroupStamp(parameter));

    const AcceptedGroupStamp stamp{.step = 7u, .time = 1.5, .dt = 0.25};
    auto other = stamp;
    other.step = 8u;
    EXPECT_FALSE(stamp == other);
    other = stamp;
    other.time = std::nextafter(1.5, 2.0);
    EXPECT_FALSE(stamp == other);
    other = stamp;
    other.dt = std::nextafter(0.25, 1.0);
    EXPECT_FALSE(stamp == other);

    auto undefined = stamp;
    undefined.dt = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(undefined == undefined);
    EXPECT_TRUE(undefined != stamp);
}

// A local family (one that appends directly) decides a new group with the
// shared pieces, then grows and appends its history itself.
TEST(AcceptedStageRecords, LocalGroupsUseTheDecisionAndAppendDirectly)
{
    // Whole groups.
    static_assert(acceptedGroupCount(0u, 2u) == std::optional<std::size_t>(0u));
    EXPECT_EQ(acceptedGroupCount(0u, 2u), std::optional<std::size_t>(0u));
    EXPECT_EQ(acceptedGroupCount(2u, 2u), std::optional<std::size_t>(1u));
    EXPECT_EQ(acceptedGroupCount(4u, 2u), std::optional<std::size_t>(2u));
    EXPECT_EQ(acceptedGroupCount(3u, 2u), std::nullopt);
    EXPECT_EQ(acceptedGroupCount(1u, 2u), std::nullopt);
    EXPECT_EQ(acceptedGroupCount(0u, 0u), std::nullopt);
    EXPECT_EQ(acceptedGroupCount(4u, 0u), std::nullopt);

    // The latest group begins one group before the end of a whole history.
    constexpr const char* kIncomplete = "test: incomplete history";
    EXPECT_EQ(latestAcceptedGroupBegin(2u, 2u, kIncomplete), 0u);
    EXPECT_EQ(latestAcceptedGroupBegin(6u, 3u, kIncomplete), 3u);
    for (const auto& [size, count] :
         {std::pair<std::size_t, std::size_t>{0u, 2u}, {1u, 2u}, {3u, 2u}, {0u, 0u}, {4u, 0u}}) {
        SCOPED_TRACE(std::to_string(size) + " records, " + std::to_string(count) + " declarations");
        EXPECT_EQ(thrownBy([&] {
                      static_cast<void>(latestAcceptedGroupBegin(size, count, kIncomplete));
                  }),
                  invalidArgument(kIncomplete));
    }

    // Step, then time, for a new step and a replay alike.
    constexpr const char* kStep = "test: step order";
    constexpr const char* kTime = "test: time order";
    const AcceptedGroupStamp latest{.step = 4u, .time = 2.0, .dt = 0.5};
    EXPECT_EQ(thrownBy([&] {
                  static_cast<void>(requireAcceptedGroupOrder(
                      latest, {.step = 3u, .time = 3.0, .dt = 0.5}, kStep, kTime));
              }),
              invalidArgument(kStep));
    EXPECT_EQ(thrownBy([&] {
                  static_cast<void>(requireAcceptedGroupOrder(
                      latest, {.step = 5u, .time = 1.5, .dt = 0.5}, kStep, kTime));
              }),
              invalidArgument(kTime));
    // The step is checked first.
    EXPECT_EQ(thrownBy([&] {
                  static_cast<void>(requireAcceptedGroupOrder(
                      latest, {.step = 3u, .time = 1.5, .dt = 0.5}, kStep, kTime));
              }),
              invalidArgument(kStep));
    // A replay at an earlier time is a time-order failure, not a replay.
    EXPECT_EQ(thrownBy([&] {
                  static_cast<void>(requireAcceptedGroupOrder(
                      latest, {.step = 4u, .time = 1.5, .dt = 0.5}, kStep, kTime));
              }),
              invalidArgument(kTime));
    // One text for both orders.
    EXPECT_EQ(thrownBy([&] {
                  static_cast<void>(requireAcceptedGroupOrder(
                      latest, {.step = 3u, .time = 3.0, .dt = 0.5}, kStep, kStep));
              }),
              invalidArgument(kStep));
    EXPECT_TRUE(requireAcceptedGroupOrder(latest, {.step = 4u, .time = 2.0, .dt = 0.5}, kStep, kTime));
    EXPECT_FALSE(requireAcceptedGroupOrder(latest, {.step = 5u, .time = 2.0, .dt = 0.5}, kStep, kTime));
    EXPECT_FALSE(requireAcceptedGroupOrder(latest, {.step = 5u, .time = 2.5, .dt = 0.25}, kStep, kTime));

    // A local family records a group: decide, then grow and append.
    TestStore store;
    AcceptedStageRecords<TestStore> records(store);
    records.declare(TestDeclaration{.marker = 1, .owner = "a"});
    records.declare(TestDeclaration{.marker = 2, .owner = "b"});
    const auto record_group = [&](int step) {
        const auto declaration_count = records.declarations().size();
        const AcceptedGroupStamp accepted{
            .step = static_cast<std::uint64_t>(step), .time = 0.5 * step, .dt = 0.5};
        const auto rows = group(step);
        if (!records.history().empty()) {
            const auto begin = latestAcceptedGroupBegin(
                records.history().size(), declaration_count, kIncomplete);
            const auto& first = records.history()[begin];
            const AcceptedGroupStamp latest_stamp{
                .step = static_cast<std::uint64_t>(first.step), .time = 0.5 * first.step, .dt = 0.5};
            if (requireAcceptedGroupOrder(latest_stamp, accepted, kStep, kStep)) {
                requireIdenticalReplay(
                    declaration_count,
                    [&](std::size_t row) {
                        const auto& old_row = records.history()[begin + row];
                        return old_row.marker == rows[row].marker && old_row.value == rows[row].value;
                    },
                    "test: replay differs");
                return;
            }
        }
        records.growHistoryFor(rows.size());
        for (const auto& row : rows) {
            records.appendHistory(row);
        }
    };
    record_group(1);
    record_group(2);
    ASSERT_EQ(records.history().size(), 4u);
    record_group(2);  // an identical replay appends nothing
    EXPECT_EQ(records.history().size(), 4u);
    EXPECT_EQ(thrownBy([&] { record_group(1); }), invalidArgument(kStep));
    store.history[3].value = 9.0;
    EXPECT_EQ(thrownBy([&] { record_group(2); }), invalidArgument("test: replay differs"));
    store.history.pop_back();
    EXPECT_EQ(thrownBy([&] { record_group(3); }), invalidArgument(kIncomplete));
}

// The replay rule evaluates every row before its one throw, so a family
// whose rows are compared with side effects (word appends) sees them all.
TEST(AcceptedStageRecords, IdenticalReplayEvaluatesEveryRowBeforeItsThrow)
{
    std::vector<std::size_t> evaluated;
    const auto same_row = [&](std::size_t row) {
        evaluated.push_back(row);
        return row != 1u;
    };
    EXPECT_EQ(thrownBy([&] { requireIdenticalReplay(4u, same_row, "test: rows differ"); }), invalidArgument("test: rows differ"));
    EXPECT_EQ(evaluated, (std::vector<std::size_t>{0u, 1u, 2u, 3u}));

    evaluated.clear();
    EXPECT_NO_THROW(requireIdenticalReplay(3u, [&](std::size_t row) {
        evaluated.push_back(row);
        return true;
    }, "test: rows differ"));
    EXPECT_EQ(evaluated, (std::vector<std::size_t>{0u, 1u, 2u}));

    // No row: nothing to compare.
    EXPECT_NO_THROW(requireIdenticalReplay(0u, [](std::size_t) { return false; }, "test: rows differ"));
}

// ---- The agreed word preflight ----

// On one rank the preflight runs the caller's work once and agrees with
// itself: a word without cross-rank identity is admitted, the caller's own
// failure is rethrown unchanged, and the remote kind overload of the record
// phase rethrows the local failure after its failure action.
TEST(AcceptedStageRecords, AgreedRecordWordsAcceptOpaqueWordsOnOneRank)
{
    using svmp::FE::systems::AgreedRecordWordsTexts;
    using svmp::FE::systems::RemoteRankFailure;
    using svmp::FE::systems::requireAgreedRecordWords;
    const auto collective = serialCollective();
    const AgreedRecordWordsTexts& texts = svmp::FE::systems::accepted_group_test::kPreflightTexts;

    int calls = 0;
    EXPECT_NO_THROW(requireAgreedRecordWords(
        collective, texts, [&](record_support::MeshBoundaryConsensusTokens& words, bool& opaque) {
            ++calls;
            EXPECT_TRUE(words.empty());
            EXPECT_FALSE(opaque);
            record_support::appendMeshBoundaryToken(words, 3u);
            opaque = true;
        }));
    EXPECT_EQ(calls, 1);

    // No word at all is agreed too.
    EXPECT_NO_THROW(requireAgreedRecordWords(
        collective, texts, [](record_support::MeshBoundaryConsensusTokens&, bool&) {}));

    EXPECT_EQ(thrownBy([&] {
                  requireAgreedRecordWords(
                      collective, texts, [](record_support::MeshBoundaryConsensusTokens&, bool&) {
                          throw std::runtime_error("local failure");
                      });
              }),
              runtimeError("local failure"));

    for (const auto kind : {RemoteRankFailure::Kind::Runtime, RemoteRankFailure::Kind::InvalidArgument}) {
        bool rolled_back = false;
        EXPECT_EQ(thrownBy([&] {
                      runCollectiveRecordPhase(
                          collective, "test/phase", "remote failure", kind,
                          [] { throw std::runtime_error("local failure"); }, [&] { rolled_back = true; });
                  }),
                  runtimeError("local failure"));
        EXPECT_TRUE(rolled_back);
        rolled_back = false;
        EXPECT_NO_THROW(runCollectiveRecordPhase(
            collective, "test/phase", "remote failure", kind, [] {}, [&] { rolled_back = true; }));
        EXPECT_FALSE(rolled_back);
    }
}

// ---- Staging on every rank or none ----

namespace {

namespace group_test = svmp::FE::systems::accepted_group_test;
using group_test::GroupRecord;
using group_test::GroupStore;
using group_test::stampOfStep;

/// Stage groupFor(@p stamp) through the collective staging on one rank.
void stageGroup(AcceptedStageRecords<GroupStore>& records,
                const AcceptedGroupStamp& stamp,
                double value = 1.0,
                std::uint64_t local_provenance = 0u)
{
    records.stagePendingCollectively(
        serialCollective(),
        [&] { return group_test::groupFor(stamp, value, local_provenance); },
        group_test::kStagePhase,
        group_test::kStageRemote,
        group_test::kStageOverflow);
}

} // namespace

// Declarations are open until the first stage, and closed by any
// transaction, pending group or accepted history.
TEST(AcceptedStageRecords, DeclarationsCloseAtTheFirstStage)
{
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    EXPECT_TRUE(records.declarationsOpen());
    group_test::declareTwo(records);
    EXPECT_TRUE(records.declarationsOpen());

    records.beginTransaction();
    EXPECT_FALSE(records.declarationsOpen());
    records.endTransaction();
    records.stagePending(group_test::groupFor(stampOfStep(1u)));
    EXPECT_FALSE(records.declarationsOpen());
    records.discardPending();
    EXPECT_TRUE(records.declarationsOpen());
    store.history.push_back(GroupRecord{});
    EXPECT_FALSE(records.declarationsOpen());
    store.history.clear();
    EXPECT_TRUE(records.declarationsOpen());

    stageGroup(records, stampOfStep(1u));
    EXPECT_FALSE(records.declarationsOpen());
    EXPECT_TRUE(records.declarationsFrozen());
    EXPECT_FALSE(records.transactionActive());
    ASSERT_EQ(records.pending().size(), 2u);
    // A rejected attempt leaves the declarations frozen.
    records.discardPending();
    EXPECT_FALSE(records.declarationsOpen());
}

// A staging whose build fails stages nothing, ends the transaction and
// leaves the declarations open; the next staging succeeds.
TEST(AcceptedStageRecords, StagingFailureEndsTheTransactionAndStagesNothing)
{
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    bool transaction_seen = false;
    EXPECT_EQ(thrownBy([&] {
                  records.stagePendingCollectively(
                      serialCollective(),
                      [&]() -> std::vector<GroupRecord> {
                          transaction_seen = records.transactionActive();
                          throw std::runtime_error("build failed");
                      },
                      group_test::kStagePhase,
                      group_test::kStageRemote,
                      group_test::kStageOverflow);
              }),
              runtimeError("build failed"));
    EXPECT_TRUE(transaction_seen);
    EXPECT_FALSE(records.transactionActive());
    EXPECT_TRUE(records.pending().empty());
    EXPECT_TRUE(records.declarationsOpen());

    stageGroup(records, stampOfStep(1u));
    EXPECT_EQ(records.pending().size(), 2u);
    EXPECT_GE(store.history.capacity(), 2u);
}
