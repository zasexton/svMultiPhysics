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
#include <span>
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
    records.growHistoryFor(3u);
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
        collective, texts, [&](svmp::FE::CanonicalWords& words, bool& opaque) {
            ++calls;
            EXPECT_TRUE(words.empty());
            EXPECT_FALSE(opaque);
            svmp::FE::appendCanonicalWord(words, 3u);
            opaque = true;
        }));
    EXPECT_EQ(calls, 1);

    // No word at all is agreed too.
    EXPECT_NO_THROW(requireAgreedRecordWords(
        collective, texts, [](svmp::FE::CanonicalWords&, bool&) {}));

    EXPECT_EQ(thrownBy([&] {
                  requireAgreedRecordWords(
                      collective, texts, [](svmp::FE::CanonicalWords&, bool&) {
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

// ---- The collective commit ----

namespace {

using group_test::GroupFamily;
using group_test::kGroupTexts;

std::optional<std::size_t> commitGroup(AcceptedStageRecords<GroupStore>& records,
                                       const AcceptedGroupStamp& accepted,
                                       const GroupFamily& family = {})
{
    return records.commitAcceptedGroup(serialCollective(), accepted, family, kGroupTexts);
}

// A family type missing one member function, or with one of the wrong
// shape, is not a family.
struct WithoutStamp {
    bool declarationWords(svmp::FE::CanonicalWords&, const group_test::GroupDeclaration&) const;
    bool recordWords(svmp::FE::CanonicalWords&, const GroupRecord&) const;
    void requireAdmissible(const AcceptedGroupStamp&) const;
    void requireConsistent(const GroupRecord&, const group_test::GroupDeclaration&, const GroupRecord&) const;
    bool sameLocalProvenance(const GroupRecord&, const GroupRecord&) const;
};
struct WithVoidRecordWords {
    bool declarationWords(svmp::FE::CanonicalWords&, const group_test::GroupDeclaration&) const;
    void recordWords(svmp::FE::CanonicalWords&, const GroupRecord&) const;
    void requireAdmissible(const AcceptedGroupStamp&) const;
    AcceptedGroupStamp stampOf(const GroupRecord&) const;
    void requireConsistent(const GroupRecord&, const group_test::GroupDeclaration&, const GroupRecord&) const;
    bool sameLocalProvenance(const GroupRecord&, const GroupRecord&) const;
};
static_assert(svmp::FE::systems::AcceptedGroupFamily<GroupFamily, group_test::GroupDeclaration, GroupRecord>);
static_assert(!svmp::FE::systems::AcceptedGroupFamily<WithoutStamp, group_test::GroupDeclaration, GroupRecord>);
static_assert(
    !svmp::FE::systems::AcceptedGroupFamily<WithVoidRecordWords, group_test::GroupDeclaration, GroupRecord>);

} // namespace

// Publication needs the room staging reserves: a group staged without it is
// refused, and a group staged collectively is published in place.
TEST(AcceptedStageRecords, CommitRequiresTheRoomReservedAtStaging)
{
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    records.stagePending(group_test::groupFor(stampOfStep(1u)));
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(1u))); }),
              invalidArgument(kGroupTexts.unreserved));
    EXPECT_TRUE(store.history.empty());
    EXPECT_EQ(records.pending().size(), 2u);
    EXPECT_FALSE(records.transactionActive());

    stageGroup(records, stampOfStep(1u));
    const auto capacity = store.history.capacity();
    const auto* data = store.history.data();
    EXPECT_EQ(commitGroup(records, stampOfStep(1u)), std::optional<std::size_t>(0u));
    EXPECT_EQ(store.history.capacity(), capacity);
    EXPECT_EQ(store.history.data(), data);
    ASSERT_EQ(store.history.size(), 2u);
    EXPECT_EQ(store.history[1].key, 2);
    EXPECT_TRUE(records.pending().empty());
    EXPECT_FALSE(records.transactionActive());

    stageGroup(records, stampOfStep(2u), 2.0);
    EXPECT_EQ(commitGroup(records, stampOfStep(2u)), std::optional<std::size_t>(2u));
    ASSERT_EQ(store.history.size(), 4u);
    EXPECT_EQ(store.history[2].value, 2.0);
}

// A staging at full capacity grows the history to at least twice its
// capacity, so a family that appends its staged group directly afterwards
// does not reallocate, and repeated stagings do not reallocate the whole
// history at every attempt.
TEST(AcceptedStageRecords, StagingGrowsTheHistoryGeometrically)
{
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    stageGroup(records, stampOfStep(1u));
    ASSERT_EQ(commitGroup(records, stampOfStep(1u)), std::optional<std::size_t>(0u));
    store.history.shrink_to_fit();
    ASSERT_EQ(store.history.capacity(), store.history.size());
    const auto full = store.history.capacity();

    stageGroup(records, stampOfStep(2u), 2.0);
    const auto grown = store.history.capacity();
    EXPECT_GE(grown, 2u * full);
    const auto* data = store.history.data();
    records.growHistoryFor(records.pending().size());
    for (auto record : records.pending()) {
        records.appendHistory(std::move(record));
    }
    records.discardPending();
    EXPECT_EQ(store.history.capacity(), grown);
    EXPECT_EQ(store.history.data(), data);
    ASSERT_EQ(store.history.size(), 4u);

    stageGroup(records, stampOfStep(3u), 3.0);
    EXPECT_GE(store.history.capacity(), 2u * grown);
}

// The commit refuses a busy store and a group that does not cover the
// declarations; an empty table with an empty group is a no-op.
TEST(AcceptedStageRecords, BusyAndIncompleteGroupsAreRefused)
{
    GroupStore empty_store;
    AcceptedStageRecords<GroupStore> empty_records(empty_store);
    EXPECT_EQ(commitGroup(empty_records, stampOfStep(1u)), std::nullopt);
    empty_records.stagePending(group_test::groupFor(stampOfStep(1u)));
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(empty_records, stampOfStep(1u))); }),
              invalidArgument(kGroupTexts.incomplete_group));

    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    // No pending group for a nonempty table.
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(1u))); }),
              invalidArgument(kGroupTexts.incomplete_group));
    stageGroup(records, stampOfStep(1u));
    // Busy before anything else.
    records.beginTransaction();
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(1u))); }),
              invalidArgument(kGroupTexts.busy));
    records.endTransaction();
    // A partial group.
    store.pending.pop_back();
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(1u))); }),
              invalidArgument(kGroupTexts.incomplete_group));
    // A record that no longer matches its declaration.
    stageGroup(records, stampOfStep(1u));
    store.pending[1].key = 5;
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(1u))); }),
              invalidArgument(group_test::kInconsistent));
    EXPECT_TRUE(store.history.empty());
}

// The accepted stamp must be the one the group was staged for.
TEST(AcceptedStageRecords, StampMustBeTheStagedOne)
{
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    stageGroup(records, stampOfStep(1u));
    auto accepted = stampOfStep(1u);
    accepted.step = 2u;
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, accepted)); }),
              invalidArgument(kGroupTexts.stamp_mismatch));
    accepted = stampOfStep(1u);
    accepted.time = std::nextafter(accepted.time, 1.0);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, accepted)); }),
              invalidArgument(kGroupTexts.stamp_mismatch));
    accepted = stampOfStep(1u);
    accepted.dt = 0.25;
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, accepted)); }),
              invalidArgument(kGroupTexts.stamp_mismatch));
    EXPECT_TRUE(store.history.empty());
    EXPECT_EQ(commitGroup(records, stampOfStep(1u)), std::optional<std::size_t>(0u));
}

// The step-length rule is the family's: one family admits a zero step, the
// other refuses it with its own text.
TEST(AcceptedStageRecords, StepLengthRuleIsTheFamilys)
{
    for (const bool admits_zero : {true, false}) {
        SCOPED_TRACE(admits_zero ? "admits a zero step" : "refuses a zero step");
        GroupStore store;
        AcceptedStageRecords<GroupStore> records(store);
        group_test::declareTwo(records);
        const AcceptedGroupStamp zero{.step = 1u, .time = 0.0, .dt = 0.0};
        stageGroup(records, zero);
        const GroupFamily family{.admits_zero_step_length = admits_zero};
        if (admits_zero) {
            EXPECT_EQ(commitGroup(records, zero, family), std::optional<std::size_t>(0u));
            EXPECT_EQ(store.history.size(), 2u);
        } else {
            EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, zero, family)); }),
                      invalidArgument(group_test::kAdmissible));
            EXPECT_TRUE(store.history.empty());
        }
    }
}

// A repeated step publishes nothing when every row repeats the latest group
// under the family's equality (its words and its rank-local provenance);
// any difference, or a repeated step at an earlier time, is refused.
TEST(AcceptedStageRecords, CommitReplaysOnlyUnderTheFamilyEquality)
{
    GroupStore store;
    AcceptedStageRecords<GroupStore> records(store);
    group_test::declareTwo(records);
    stageGroup(records, stampOfStep(1u), 1.0, 7u);
    ASSERT_EQ(commitGroup(records, stampOfStep(1u)), std::optional<std::size_t>(0u));
    stageGroup(records, stampOfStep(2u), 2.0, 7u);
    ASSERT_EQ(commitGroup(records, stampOfStep(2u)), std::optional<std::size_t>(2u));

    // An identical replay: nothing published, the pending group cleared.
    stageGroup(records, stampOfStep(2u), 2.0, 7u);
    EXPECT_EQ(commitGroup(records, stampOfStep(2u)), std::nullopt);
    EXPECT_EQ(store.history.size(), 4u);
    EXPECT_TRUE(records.pending().empty());
    EXPECT_FALSE(records.transactionActive());

    // Different words.
    stageGroup(records, stampOfStep(2u), 3.0, 7u);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(2u))); }),
              invalidArgument(kGroupTexts.replay_differs));
    // Equal words, different rank-local provenance.
    stageGroup(records, stampOfStep(2u), 2.0, 8u);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(2u))); }),
              invalidArgument(kGroupTexts.replay_differs));
    // The same step at an earlier time is a time-order failure.
    auto earlier = stampOfStep(2u);
    earlier.time = 0.75;
    stageGroup(records, earlier, 2.0, 7u);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, earlier)); }),
              invalidArgument(kGroupTexts.time_order));
    // An earlier step, and a later step at an earlier time.
    stageGroup(records, stampOfStep(1u), 1.0, 7u);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(1u))); }),
              invalidArgument(kGroupTexts.step_order));
    auto late_step = stampOfStep(3u);
    late_step.time = 0.75;
    stageGroup(records, late_step, 3.0, 7u);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, late_step)); }),
              invalidArgument(kGroupTexts.time_order));
    EXPECT_EQ(store.history.size(), 4u);

    // A history that is not whole groups.
    store.history.pop_back();
    stageGroup(records, stampOfStep(3u), 3.0, 7u);
    EXPECT_EQ(thrownBy([&] { static_cast<void>(commitGroup(records, stampOfStep(3u))); }),
              invalidArgument(kGroupTexts.incomplete_history));
}

// ---- The provenance of an accepted stage ----

namespace {

using svmp::FE::systems::acceptedStageRevision;
using ts::test::fromBits;

/// The level the integrator issues with the parameters @p p for the attempt
/// [1, 1 + dt] of step 1, with the stage and rate time @p state_time.
svmp::FE::systems::OperatorStageMeasurementMetadata parameterStageLevel(
    const ts::utils::GeneralizedAlphaFirstOrderParams& p, double dt, double state_time)
{
    return ts::test::issuedParameterLevel(
        p, {.step = 1u, .attempt = 0u, .start = 1.0, .end = 1.0 + dt, .dt = dt}, state_time, state_time);
}

// The clocks of the revision goldens: a step from t = 1 to 1.1 of length 0.1
// with its parameter stage time, and the end 0.9 of a step of length 0.7.
constexpr std::uint64_t kEnd11 = 0x3ff199999999999au;
constexpr std::uint64_t kTenth = 0x3fb999999999999au;
constexpr std::uint64_t kStageTime = 0x3ff1111111111111u;
constexpr std::uint64_t kLength07 = 0x3fe6666666666666u;
constexpr std::uint64_t kEnd09 = 0x3feccccccccccccdu;
/// The first-order parameters of the spectral radius 0.5, in issue order.
const ts::utils::GeneralizedAlphaFirstOrderParams kHalfRadius{
    .alpha_m = fromBits(0x3feaaaaaaaaaaaabu),
    .alpha_f = fromBits(0x3fe5555555555555u),
    .gamma = fromBits(0x3fe5555555555557u)};

} // namespace

// The revision of an accepted stage, bit for bit: the values the operator
// stage capture goldens pin (F0.3), taken on levels the integrator's two
// bodies issue.  The words are the three revisions, the stage time and stage
// fraction, the parameter presence word, each parameter value, the state
// size and the state values, every real equal to zero written as +0; no
// other member of the level enters.
TEST(AcceptedStageRecords, StageRevisionKeepsItsWords)
{
    const std::vector<double> state{0.0, 1.5, -2.0, -0.0};
    const std::vector<double> flipped_zeros{-0.0, 1.5, -2.0, 0.0};
    const std::vector<double> positive_zeros{0.0, 1.5, -2.0, 0.0};
    const auto endpoint = ts::endpointTimeLevel(fromBits(kEnd11));
    const auto parameter = parameterStageLevel(kHalfRadius, fromBits(kTenth), fromBits(kStageTime));

    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, endpoint, state), 0x3d3a9521c2a9eca6u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, endpoint, flipped_zeros), 0x3d3a9521c2a9eca6u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, parameter, state), 0xeb79e65cd4de0f84u);
    // The parameter values in issue order, and the stage fraction.
    auto swapped = kHalfRadius;
    std::swap(swapped.alpha_m, swapped.alpha_f);
    auto swapped_level = parameterStageLevel(swapped, fromBits(kTenth), fromBits(kStageTime));
    swapped_level.stage_fraction = kHalfRadius.alpha_f;
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, swapped_level, state), 0x099ba52f54b1e240u);
    // A parameter level at stage fraction 1 is not the endpoint level of the
    // same clock.
    const ts::utils::GeneralizedAlphaFirstOrderParams unit{.alpha_m = 1.5, .alpha_f = 1.0, .gamma = 1.0};
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, parameterStageLevel(unit, fromBits(kLength07), fromBits(kEnd09)),
                                    state),
              0xa0af5c3f1719fceeu);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(fromBits(kEnd09)), state),
              0xe84e32a196cc53b9u);
    // One -0 at a time, in the stage time, in a parameter and in the state.
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(0.0), state), 0x59e11fc5fb37c0f4u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(-0.0), positive_zeros),
              0x59e11fc5fb37c0f4u);
    const auto zero_step = parameterStageLevel(kHalfRadius, 0.0, fromBits(kStageTime));
    const auto negative_zero_step = parameterStageLevel(kHalfRadius, -0.0, fromBits(kStageTime));
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, zero_step, state), 0x91d1bfba855c1606u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, negative_zero_step, positive_zeros), 0x91d1bfba855c1606u);

    // Each revision word and each state value enters.
    const auto base = acceptedStageRevision(3u, 5u, 7u, parameter, state);
    EXPECT_NE(acceptedStageRevision(4u, 5u, 7u, parameter, state), base);
    EXPECT_NE(acceptedStageRevision(3u, 6u, 7u, parameter, state), base);
    EXPECT_NE(acceptedStageRevision(3u, 5u, 8u, parameter, state), base);
    auto changed_state = state;
    changed_state[1] = std::nextafter(changed_state[1], 2.0);
    EXPECT_NE(acceptedStageRevision(3u, 5u, 7u, parameter, changed_state), base);
    EXPECT_NE(acceptedStageRevision(3u, 5u, 7u, parameter, std::span<const double>(state).first(3u)), base);

    // The other members of the level do not enter: its record name, step,
    // attempt, interval, rate time and fraction, revisions, capability row
    // and parameter names.
    auto relabelled = parameter;
    relabelled.scheme_name = "other";
    relabelled.prospective_accepted_step = 9u;
    relabelled.prospective_attempt = 4u;
    relabelled.step_start_time = 0.5;
    relabelled.step_end_time = 2.5;
    relabelled.dt = 2.0;
    relabelled.rate_time = 0.25;
    relabelled.rate_fraction = 0.75;
    relabelled.rate_stencil_time = 0.125;
    relabelled.state_revision = 11u;
    relabelled.rate_revision = 13u;
    relabelled.capabilities = {};
    for (auto& entry : relabelled.integrator_parameters) {
        entry.first = "renamed";
    }
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, relabelled, state), base);
}

// Binding recomputes each stage's revision with the accepted endpoint
// revision and sets both on every stage (the bound values the F0.3 goldens
// pin); a zero endpoint revision is refused before any stage changes; the
// stage's own payload, level, previous revision and geometry revision are
// never touched.
TEST(AcceptedStageRecords, EndpointBindingRecomputesEveryStageOrNone)
{
    using svmp::FE::systems::bindAcceptedStagesToEndpointRevision;
    using group_test::kEndpointBindingTexts;
    const std::vector<double> state{0.0, 1.5, -2.0, -0.0};
    const std::vector<svmp::FE::systems::OperatorStageMeasurementMetadata> levels{
        ts::endpointTimeLevel(fromBits(kEnd11)),
        parameterStageLevel(kHalfRadius, fromBits(kTenth), fromBits(kStageTime))};
    auto stages = group_test::provenanceStages(levels, state);
    ASSERT_EQ(stages[0].stage_state_revision, 0x3d3a9521c2a9eca6u);
    ASSERT_EQ(stages[1].stage_state_revision, 0xeb79e65cd4de0f84u);

    EXPECT_EQ(thrownBy([&] {
                  bindAcceptedStagesToEndpointRevision(
                      std::span(stages), 0u, state, serialCollective(), kEndpointBindingTexts);
              }),
              runtimeError(kEndpointBindingTexts.endpoint_revision));
    for (std::size_t index = 0u; index < stages.size(); ++index) {
        EXPECT_EQ(stages[index].endpoint_state_revision, 5u);
        EXPECT_EQ(stages[index].stage_state_revision,
                  acceptedStageRevision(3u, 5u, 7u, levels[index], state));
    }

    bindAcceptedStagesToEndpointRevision(
        std::span(stages), 11u, state, serialCollective(), kEndpointBindingTexts);
    EXPECT_EQ(stages[0].stage_state_revision, 0xf60ced4c5189dce4u);
    EXPECT_EQ(stages[1].stage_state_revision, 0x924372507709e4bau);
    for (std::size_t index = 0u; index < stages.size(); ++index) {
        const auto& stage = stages[index];
        EXPECT_EQ(stage.endpoint_state_revision, 11u);
        EXPECT_EQ(stage.stage_state_revision,
                  acceptedStageRevision(3u, 11u, 7u, levels[index], state));
        EXPECT_EQ(stage.previous_state_revision, 3u);
        EXPECT_EQ(stage.geometry_revision.snapshot_revision_key, 7u);
        EXPECT_EQ(stage.stage_level, levels[index]);
        EXPECT_EQ(stage.payload, static_cast<int>(index));
    }

    // No stage: the endpoint revision is still checked, nothing is bound.
    std::vector<group_test::ProvenanceStage> none;
    EXPECT_NO_THROW(bindAcceptedStagesToEndpointRevision(
        std::span(none), 11u, state, serialCollective(), kEndpointBindingTexts));
    EXPECT_EQ(thrownBy([&] {
                  bindAcceptedStagesToEndpointRevision(
                      std::span(none), 0u, state, serialCollective(), kEndpointBindingTexts);
              }),
              runtimeError(kEndpointBindingTexts.endpoint_revision));
}

// The records form binds the blocks of each record, records in order and
// blocks in order, each with the state its projection names: a record
// without blocks is skipped, the coverage word counts the blocks, and the
// result equals the stage form's for one block per record.
TEST(AcceptedStageRecords, EndpointBindingReachesTheBlocksOfEachRecord)
{
    using svmp::FE::systems::bindAcceptedStagesToEndpointRevision;
    using group_test::kEndpointBindingTexts;
    const std::vector<double> state{0.0, 1.5, -2.0, -0.0};
    const std::vector<double> other_state{1.0, -1.0};
    const std::vector<svmp::FE::systems::OperatorStageMeasurementMetadata> levels{
        ts::endpointTimeLevel(fromBits(kEnd11)),
        parameterStageLevel(kHalfRadius, fromBits(kTenth), fromBits(kStageTime))};
    struct Holder {
        std::vector<group_test::ProvenanceStage> blocks{};
    };
    std::vector<Holder> records(3u);
    records[0].blocks = group_test::provenanceStages(levels, state);
    records[2].blocks = group_test::provenanceStages(std::span(&levels[1], 1u), other_state);
    auto single = group_test::provenanceStages(levels, state);
    const auto blocks_of = [](Holder& holder) { return std::span(holder.blocks); };
    const auto state_of = [&](const group_test::ProvenanceStage& block) {
        return std::span<const double>(&block == &records[2].blocks[0] ? other_state : state);
    };

    EXPECT_EQ(thrownBy([&] {
                  bindAcceptedStagesToEndpointRevision(std::span(records), blocks_of, state_of, 0u,
                                                       serialCollective(), kEndpointBindingTexts);
              }),
              runtimeError(kEndpointBindingTexts.endpoint_revision));
    EXPECT_EQ(records[0].blocks[0].endpoint_state_revision, 5u);

    bindAcceptedStagesToEndpointRevision(std::span(records), blocks_of, state_of, 11u, serialCollective(),
                                         kEndpointBindingTexts);
    bindAcceptedStagesToEndpointRevision(std::span(single), 11u, state, serialCollective(), kEndpointBindingTexts);
    for (std::size_t index = 0u; index < 2u; ++index) {
        EXPECT_EQ(records[0].blocks[index].endpoint_state_revision, 11u);
        EXPECT_EQ(records[0].blocks[index].stage_state_revision, single[index].stage_state_revision);
        EXPECT_EQ(records[0].blocks[index].stage_state_revision,
                  acceptedStageRevision(3u, 11u, 7u, levels[index], state));
    }
    EXPECT_TRUE(records[1].blocks.empty());
    EXPECT_EQ(records[2].blocks[0].endpoint_state_revision, 11u);
    EXPECT_EQ(records[2].blocks[0].stage_state_revision,
              acceptedStageRevision(3u, 11u, 7u, levels[1], other_state));
}

// The endpoint check requires the bound revision to be the state revision of
// the finalized endpoint: a zero bound revision, another revision or another
// state is refused with the caller's text.
TEST(AcceptedStageRecords, EndpointUnchangedRequiresTheBoundRevision)
{
    using svmp::FE::systems::requireEndpointUnchanged;
    using group_test::kEndpointChanged;
    using group_test::kStateRevisionDisagreement;
    const std::vector<double> endpoint{0.25, -1.0, 3.5};
    const auto revision = svmp::FE::systems::stateRevision(endpoint);
    ASSERT_NE(revision, 0u);
    EXPECT_NO_THROW(requireEndpointUnchanged(
        revision, endpoint, serialCollective(), kStateRevisionDisagreement, kEndpointChanged));
    const auto check = [&](std::uint64_t bound, const std::vector<double>& state) {
        return thrownBy([&] {
            requireEndpointUnchanged(
                bound, state, serialCollective(), kStateRevisionDisagreement, kEndpointChanged);
        });
    };
    EXPECT_EQ(check(0u, endpoint), runtimeError(kEndpointChanged));
    EXPECT_EQ(check(revision ^ 1u, endpoint), runtimeError(kEndpointChanged));
    auto changed = endpoint;
    changed.back() = std::nextafter(changed.back(), 4.0);
    EXPECT_EQ(check(revision, changed), runtimeError(kEndpointChanged));
    // The revision of the bits: -0 is not +0.
    const std::vector<double> positive_zero{0.0};
    const std::vector<double> negative_zero{-0.0};
    EXPECT_EQ(check(svmp::FE::systems::stateRevision(positive_zero), negative_zero),
              runtimeError(kEndpointChanged));
}
