/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_ACCEPTED_STAGE_RECORDS_H
#define SVMP_FE_SYSTEMS_ACCEPTED_STAGE_RECORDS_H

/**
 * @file AcceptedStageRecords.h
 * @brief Generic accepted-stage records of an FE system: declarations that
 *        freeze, the pending group of the current attempt, and the accepted
 *        history, kept as an FE-system attachment (FESystem::attachment).
 *
 * A record family is one AcceptedStageRecordStore type.  Its owner (a
 * physics declaration, a measurement or diagnostic service) validates every
 * declaration and record with its own rules and messages, and uses the
 * handle below for the storage and the attempt transaction:
 *
 * - declarations are made before the first stage and then frozen;
 * - a stage replaces the pending group of the attempt;
 * - a rejected attempt discards the pending group;
 * - an accepted step publishes the pending group to the history on every
 *   rank of the active communicator, or on none (the history is restored
 *   when any rank fails);
 * - records without a pending stage are appended directly.  A family whose
 *   records are completed at publication may stage only their stage blocks
 *   as the pending group, take them into the records it appends directly,
 *   and then discard the group.
 *
 * Collective helpers coordinate a local failure across the system's active
 * communicator (record_support in MeshBoundaryRecordSupport.h).  Collective
 * functions must be called on every rank in the same order.
 *
 * The accepted history is whole groups, one record per declaration.  The
 * local decision on a new group (acceptedGroupCount,
 * latestAcceptedGroupBegin, requireAcceptedGroupOrder,
 * requireIdenticalReplay) is shared by every family, whether it records
 * locally or commits collectively.
 *
 * A record of an accepted stage evaluated on a cut-geometry snapshot carries
 * its provenance (AcceptedStageProvenance): the time level the integrator
 * issued for the stage, the revisions of the states it was reconstructed
 * from, its own revision (acceptedStageRevision) and the snapshot's geometry
 * revision.
 */

#include "Core/FEException.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Systems/FESystem.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {

// ---- The accepted step of a group ----

/**
 * @brief The accepted step a group is committed under: the time loop's
 *        accepted step index, end time and step length.
 *
 * Not a time level: no stage, no fraction, no capability (the level is
 * OperatorStageMeasurementMetadata).  Two stamps are equal when the three
 * members are; a NaN member never compares equal.
 */
struct AcceptedGroupStamp {
    std::uint64_t step{0};
    Real time{0.0};
    Real dt{0.0};

    friend bool operator==(const AcceptedGroupStamp&,
                           const AcceptedGroupStamp&) = default;
};

/// The stamp a level was staged for: its prospective accepted step, its
/// step end time and its step length (the stamp of every family whose
/// records carry their issued level).
[[nodiscard]] inline AcceptedGroupStamp acceptedGroupStamp(
    const OperatorStageMeasurementMetadata& level) noexcept
{
    return AcceptedGroupStamp{.step = level.prospective_accepted_step,
                              .time = level.step_end_time,
                              .dt = level.dt};
}

// ---- The local decision on an accepted group ----

/// The number of whole groups of @p declaration_count records in a history
/// of @p history_size records; nothing when the declaration count is zero
/// or the history is not whole groups.
[[nodiscard]] constexpr std::optional<std::size_t> acceptedGroupCount(
    std::size_t history_size,
    std::size_t declaration_count) noexcept
{
    if (declaration_count == 0u || history_size % declaration_count != 0u) {
        return std::nullopt;
    }
    return history_size / declaration_count;
}

/// The history index of the latest group.  Throws InvalidArgumentException
/// with @p incomplete_history unless the history holds at least one whole
/// group (acceptedGroupCount is one or more).
[[nodiscard]] std::size_t latestAcceptedGroupBegin(
    std::size_t history_size,
    std::size_t declaration_count,
    const char* incomplete_history);

/// Refuses an accepted step below the latest group's (InvalidArgumentException
/// with @p step_order), then an accepted time below the latest group's
/// (@p time_order), for a new step and a replay alike.  Returns true when
/// the accepted step is the latest group's step (a replay).  Families with
/// one text pass it twice.
[[nodiscard]] bool requireAcceptedGroupOrder(
    const AcceptedGroupStamp& latest,
    const AcceptedGroupStamp& accepted,
    const char* step_order,
    const char* time_order);

/**
 * @brief The replay rule of every family: a replayed step must repeat the
 *        latest group row by row.
 *
 * Evaluates @p same_row(row) for every row below @p row_count, in order,
 * then throws InvalidArgumentException with @p rows_differ unless every row
 * held.  @p same_row is the family's row equality.  An identical replay
 * publishes nothing; the caller returns.
 */
template <class SameRow>
void requireIdenticalReplay(
    std::size_t row_count,
    SameRow&& same_row,
    const char* rows_differ)
{
    bool identical = true;
    for (std::size_t row = 0u; row < row_count; ++row) {
        identical = same_row(row) && identical;
    }
    FE_THROW_IF(!identical, InvalidArgumentException, rows_differ);
}

/**
 * @brief Storage of one accepted-stage record family.
 *
 * @tparam DeclarationT setup-time declaration of one record owner
 * @tparam RecordT accepted (or pending) record of one declaration
 * @tparam TagT distinguishes two families with the same types (the
 *         FE-system attachment is keyed by the store type)
 */
template <class DeclarationT, class RecordT, class TagT = void>
struct AcceptedStageRecordStore {
    using Declaration = DeclarationT;
    using Record = RecordT;
    using Tag = TagT;

    std::vector<Declaration> declarations{};
    std::vector<Record> pending{};
    std::vector<Record> history{};
    bool declarations_frozen{false};
    bool transaction_active{false};
};

/**
 * @brief Run one local phase of a collective record operation.
 *
 * Runs @p local and agrees on its failure across the active communicator
 * (coordinateMeshBoundaryLocalFailure with @p phase).  When any rank
 * failed, @p on_failure runs on every rank, then the failing ranks rethrow
 * their exception and the others throw @p remote_kind with
 * @p remote_failure_message.
 */
template <class Local, class OnFailure>
    requires std::invocable<Local> && std::invocable<OnFailure>
void runCollectiveRecordPhase(
    const CollectiveCommunicator& collective,
    const char* phase,
    const char* remote_failure_message,
    RemoteRankFailure::Kind remote_kind,
    Local&& local,
    OnFailure&& on_failure)
{
    std::exception_ptr local_exception;
    try {
        std::forward<Local>(local)();
    } catch (...) {
        local_exception = std::current_exception();
    }
    if (record_support::coordinateMeshBoundaryLocalFailure(
            collective, local_exception != nullptr, phase)) {
        std::forward<OnFailure>(on_failure)();
        rethrowLocalOrThrowRemote(
            local_exception, {remote_failure_message, remote_kind});
    }
}

/// runCollectiveRecordPhase whose other ranks throw InvalidArgumentException.
template <class Local, class OnFailure>
    requires std::invocable<Local> && std::invocable<OnFailure>
void runCollectiveRecordPhase(
    const CollectiveCommunicator& collective,
    const char* phase,
    const char* remote_failure_message,
    Local&& local,
    OnFailure&& on_failure)
{
    runCollectiveRecordPhase(
        collective,
        phase,
        remote_failure_message,
        RemoteRankFailure::Kind::InvalidArgument,
        std::forward<Local>(local),
        std::forward<OnFailure>(on_failure));
}

/// runCollectiveRecordPhase without a failure action.
template <class Local>
    requires std::invocable<Local>
void runCollectiveRecordPhase(
    const CollectiveCommunicator& collective,
    const char* phase,
    const char* remote_failure_message,
    Local&& local)
{
    runCollectiveRecordPhase(
        collective,
        phase,
        remote_failure_message,
        std::forward<Local>(local),
        [] {});
}

// ---- The agreed word preflight ----

/// The texts of an agreed word preflight (data of the caller).
struct AgreedRecordWordsTexts {
    /// Label of the failure agreement.
    const char* phase;
    /// Thrown by a rank whose own work passed when another rank failed.
    const char* remote_failure;
    /// The exception type of remote_failure.
    RemoteRankFailure::Kind remote_kind{
        RemoteRankFailure::Kind::InvalidArgument};
    /// A word holds a value without cross-rank identity, on several ranks.
    const char* opaque_words;
    /// More words than one MPI count can carry.
    const char* word_count;
    /// Labels and texts of the word consensus.
    record_support::WordConsensusTexts consensus;
};

/**
 * @brief Validate, append canonical words and agree on them, on every rank.
 *
 * Runs @p local(words, opaque) inside one agreed phase: the caller's
 * validation and canonical word appends; @p opaque is set when a word holds
 * a value without cross-rank identity.  In the same phase it refuses opaque
 * words when the communicator has more than one rank, then a word count
 * above the MPI count range, and copies the words into the two comparison
 * buffers.  Every rank agrees on whether any rank failed
 * (runCollectiveRecordPhase with texts.phase, texts.remote_failure and
 * texts.remote_kind), then requires the words to be equal on every rank
 * (record_support::requireMeshBoundaryTokenConsensus with
 * texts.consensus).  Every allocation happens inside the agreed phase, so
 * a rank that cannot allocate fails like any other local failure.
 * Collective: every rank calls it in the same order.
 */
template <class Local>
    requires std::invocable<Local&,
                            CanonicalWords&,
                            bool&>
void requireAgreedRecordWords(
    const CollectiveCommunicator& collective,
    const AgreedRecordWordsTexts& texts,
    Local&& local)
{
    CanonicalWords words;
    CanonicalWords minimum_words;
    CanonicalWords maximum_words;
    bool opaque = false;
    runCollectiveRecordPhase(
        collective,
        texts.phase,
        texts.remote_failure,
        texts.remote_kind,
        [&] {
            local(words, opaque);
            FE_THROW_IF(
                collective.size() > 1 && opaque,
                InvalidArgumentException,
                texts.opaque_words);
            FE_THROW_IF(
                words.size() >
                    static_cast<std::size_t>(std::numeric_limits<int>::max()),
                InvalidArgumentException,
                texts.word_count);
            minimum_words = words;
            maximum_words = words;
        },
        [] {});
    record_support::requireMeshBoundaryTokenConsensus(
        collective, words, minimum_words, maximum_words, texts.consensus);
}

// ---- The collective commit of an accepted group ----

/**
 * @brief What a record family supplies to a collective commit.
 *
 * A family is a small type of references that the owner defines next to
 * its commit; it is passed by type, so nothing is type-erased and building
 * it allocates nothing.  Each member function throws the family's own text,
 * or returns a word, a stamp or a verdict:
 * - declarationWords(words, declaration): appends the canonical words of a
 *   declaration; true when they hold a value without cross-rank identity;
 * - recordWords(words, record): the same for a record, pending or accepted;
 * - requireAdmissible(stamp): throws when the accepted stamp is not
 *   admissible for the family (readiness, finite values, its step-length
 *   rule);
 * - stampOf(record): the stamp a record was staged for;
 * - requireConsistent(pending, declaration, first): throws when a pending
 *   record no longer matches its declaration or the group's first record,
 *   or lacks evidence its declaration requires;
 * - sameLocalProvenance(pending, accepted): replay equality beyond the
 *   words, on the rank-local provenance the words exclude.
 */
template <class F, class Declaration, class Record>
concept AcceptedGroupFamily = requires(
    const F& family,
    CanonicalWords& words,
    const Declaration& declaration,
    const Record& record,
    const AcceptedGroupStamp& stamp) {
    { family.declarationWords(words, declaration) } -> std::same_as<bool>;
    { family.recordWords(words, record) } -> std::same_as<bool>;
    { family.requireAdmissible(stamp) } -> std::same_as<void>;
    { family.stampOf(record) } -> std::same_as<AcceptedGroupStamp>;
    { family.requireConsistent(record, declaration, record) } -> std::same_as<void>;
    { family.sameLocalProvenance(record, record) } -> std::same_as<bool>;
};

/// The texts of a collective commit (data of the family); every check
/// throws InvalidArgumentException.
struct AcceptedGroupTexts {
    const char* busy;                  ///< a transaction is active
    const char* incomplete_group;      ///< the pending group does not cover the declarations
    const char* stamp_mismatch;        ///< the accepted stamp differs from the staged one
    const char* incomplete_history;    ///< the history is not whole groups
    const char* step_order;            ///< the accepted step is below the latest group's
    const char* time_order;            ///< the accepted time is below the latest group's
    const char* replay_differs;        ///< the same step, and a row differs
    const char* unreserved;            ///< staging did not reserve the history room
    AgreedRecordWordsTexts preflight;  ///< agreement, opaque words, word count, consensus
    const char* publish_phase;         ///< label of the publication agreement
    const char* publish_remote;        ///< thrown by a rank whose publication passed
};

/**
 * @brief The transaction protocol on an accepted-stage record store.
 *
 * A lightweight handle on a store (normally an FE-system attachment, see
 * acceptedStageRecords()).  It holds no state of its own.
 */
template <class Store>
class AcceptedStageRecords {
public:
    using Declaration = typename Store::Declaration;
    using Record = typename Store::Record;

    explicit AcceptedStageRecords(Store& store) noexcept : store_(&store) {}

    [[nodiscard]] Store& store() const noexcept { return *store_; }

    // ---- Declarations ----

    [[nodiscard]] std::span<const Declaration> declarations() const noexcept
    {
        return store_->declarations;
    }
    [[nodiscard]] bool declarationsFrozen() const noexcept
    {
        return store_->declarations_frozen;
    }
    /// Append a declaration the owner has validated.
    void declare(Declaration declaration)
    {
        store_->declarations.push_back(std::move(declaration));
    }
    void freezeDeclarations() noexcept { store_->declarations_frozen = true; }
    /// Declarations are open: not frozen, no transaction, no pending group
    /// and no accepted history.
    [[nodiscard]] bool declarationsOpen() const noexcept
    {
        return !store_->declarations_frozen && !store_->transaction_active &&
               store_->pending.empty() && store_->history.empty();
    }

    // ---- The attempt transaction ----

    [[nodiscard]] bool transactionActive() const noexcept
    {
        return store_->transaction_active;
    }
    void beginTransaction() noexcept { store_->transaction_active = true; }
    void endTransaction() noexcept { store_->transaction_active = false; }

    [[nodiscard]] std::span<const Record> pending() const noexcept
    {
        return store_->pending;
    }
    /// The pending group, for owners that bind more evidence into it.
    [[nodiscard]] std::span<Record> mutablePending() noexcept
    {
        return store_->pending;
    }
    /// Replace the pending group of the attempt.
    void stagePending(std::vector<Record> group) noexcept
    {
        static_assert(std::is_nothrow_move_assignable_v<std::vector<Record>>);
        store_->pending = std::move(group);
    }
    /// Discard the pending group of a rejected attempt.
    void discardPending() noexcept
    {
        store_->pending.clear();
        store_->transaction_active = false;
    }
    /// Drop the pending group without ending a transaction (an identical
    /// replay of a published step).
    void clearPending() noexcept { store_->pending.clear(); }

    /**
     * @brief Stage the group @p build() returns as the pending group of the
     *        attempt, on every rank of @p collective or on none.
     *
     * Begins the transaction.  Inside one agreed phase
     * (runCollectiveRecordPhase with @p phase and @p remote_failure_message)
     * builds the group, refuses a history that would overflow
     * (InvalidArgumentException with @p overflow_message) and grows the
     * history room for the group geometrically (growHistoryFor), so that its
     * publication never allocates and repeated stagings do not reallocate the
     * whole history.
     * When any rank failed, every rank ends the transaction and nothing is
     * staged.  Otherwise the group becomes the pending group, the
     * declarations freeze and the transaction ends.
     */
    template <class Build>
        requires std::invocable<Build>
    void stagePendingCollectively(
        const CollectiveCommunicator& collective,
        Build&& build,
        const char* phase,
        const char* remote_failure_message,
        const char* overflow_message)
    {
        std::vector<Record> group;
        beginTransaction();
        runCollectiveRecordPhase(
            collective,
            phase,
            remote_failure_message,
            [&] {
                group = std::forward<Build>(build)();
                const auto& history_records = store_->history;
                FE_THROW_IF(
                    group.size() >
                        history_records.max_size() - history_records.size(),
                    InvalidArgumentException,
                    overflow_message);
                growHistoryFor(group.size());
            },
            [this] { endTransaction(); });
        stagePending(std::move(group));
        freezeDeclarations();
        endTransaction();
    }

    /**
     * @brief Publish the pending group to the history on every rank, or on
     *        none.
     *
     * The records are moved to the end of the history while the transaction
     * is active.  When any rank of @p collective failed, every rank moves
     * its records back, restores the history, ends the transaction and
     * rethrows (or throws InvalidArgumentException with
     * @p remote_failure_message).  Otherwise the pending group is cleared
     * and the transaction ends.
     *
     * @return the history index of the first published record
     */
    std::size_t publishPendingCollectively(
        const CollectiveCommunicator& collective,
        const char* phase,
        const char* remote_failure_message)
    {
        static_assert(std::is_nothrow_move_constructible_v<Record>);
        static_assert(std::is_nothrow_move_assignable_v<Record>);
        auto& pending_records = store_->pending;
        auto& history_records = store_->history;
        const auto history_size = history_records.size();
        std::size_t appended_count = 0u;
        std::exception_ptr local_exception;
        store_->transaction_active = true;
        try {
            for (auto& record : pending_records) {
                history_records.push_back(std::move(record));
                ++appended_count;
            }
        } catch (...) {
            local_exception = std::current_exception();
        }
        if (record_support::coordinateMeshBoundaryLocalFailure(
                collective, local_exception != nullptr, phase)) {
            for (std::size_t index = 0u; index < appended_count; ++index) {
                pending_records[index] =
                    std::move(history_records[history_size + index]);
            }
            history_records.resize(history_size);
            store_->transaction_active = false;
            if (local_exception != nullptr) {
                std::rethrow_exception(local_exception);
            }
            throw InvalidArgumentException(remote_failure_message);
        }
        pending_records.clear();
        store_->transaction_active = false;
        return history_size;
    }

    /**
     * @brief Commit the pending group under the accepted stamp @p accepted,
     *        on every rank of @p collective or on none.
     *
     * One agreed word preflight (requireAgreedRecordWords with
     * texts.preflight) checks, in order: no transaction is active
     * (texts.busy); the pending group covers the declarations exactly, an
     * empty table an empty group (texts.incomplete_group); and, for a
     * nonempty group, the family's admissibility of @p accepted, that
     * @p accepted is the stamp the group was staged for
     * (texts.stamp_mismatch), each record against its declaration and the
     * group's first record, the history is whole groups
     * (texts.incomplete_history), the order against the latest group
     * (requireAcceptedGroupOrder with texts.step_order and texts.time_order),
     * a replayed step against the latest group row by row
     * (requireIdenticalReplay with texts.replay_differs: equal record words
     * and opaque flags, record_support::sameCanonicalWords, then the
     * family's sameLocalProvenance), and, for a new step, the history room
     * reserved at staging (texts.unreserved).
     * The words agreed on are the declaration count and declaration words,
     * the pending count, then for a nonempty group the record words, the
     * accepted step, time and step length, the history size and the latest
     * group's record words (or the word 0 for an empty history), and last
     * the replay flag.  Then the group is published with
     * publishPendingCollectively (texts.publish_phase,
     * texts.publish_remote).
     *
     * @return the history index of the first published record; nothing when
     *         the group is empty or the step is an identical replay (the
     *         pending group is then cleared)
     */
    template <class Family>
        requires AcceptedGroupFamily<Family, Declaration, Record>
    std::optional<std::size_t> commitAcceptedGroup(
        const CollectiveCommunicator& collective,
        const AcceptedGroupStamp& accepted,
        const Family& family,
        const AcceptedGroupTexts& texts)
    {
        bool identical_replay = false;
        requireAgreedRecordWords(
            collective,
            texts.preflight,
            [&](CanonicalWords& words,
                bool& opaque) {
                const auto& declaration_list = store_->declarations;
                const auto& pending_records = store_->pending;
                const auto& history_records = store_->history;
                const auto declaration_count = declaration_list.size();
                FE_THROW_IF(
                    store_->transaction_active,
                    InvalidArgumentException,
                    texts.busy);
                appendCanonicalWord(
                    words, static_cast<std::uint64_t>(declaration_count));
                for (const auto& declaration : declaration_list) {
                    if (family.declarationWords(words, declaration)) {
                        opaque = true;
                    }
                }
                appendCanonicalWord(
                    words,
                    static_cast<std::uint64_t>(pending_records.size()));
                FE_THROW_IF(
                    pending_records.size() != declaration_count,
                    InvalidArgumentException,
                    texts.incomplete_group);
                if (!pending_records.empty()) {
                    family.requireAdmissible(accepted);
                    FE_THROW_IF(
                        accepted != family.stampOf(pending_records.front()),
                        InvalidArgumentException,
                        texts.stamp_mismatch);
                    for (std::size_t index = 0u; index < declaration_count;
                         ++index) {
                        family.requireConsistent(
                            pending_records[index],
                            declaration_list[index],
                            pending_records.front());
                        if (family.recordWords(words, pending_records[index])) {
                            opaque = true;
                        }
                    }
                    appendCanonicalWord(
                        words, accepted.step);
                    appendCanonicalReal(
                        words,
                        accepted.time);
                    appendCanonicalReal(
                        words,
                        accepted.dt);
                    if (!history_records.empty()) {
                        const auto latest_begin = latestAcceptedGroupBegin(
                            history_records.size(),
                            declaration_count,
                            texts.incomplete_history);
                        identical_replay = requireAcceptedGroupOrder(
                            family.stampOf(history_records[latest_begin]),
                            accepted,
                            texts.step_order,
                            texts.time_order);
                        if (identical_replay) {
                            const auto row_words =
                                [&family](
                                    CanonicalWords&
                                        row_tokens,
                                    const Record& row_record,
                                    bool& row_opaque) {
                                    if (family.recordWords(
                                            row_tokens, row_record)) {
                                        row_opaque = true;
                                    }
                                };
                            requireIdenticalReplay(
                                declaration_count,
                                [&](std::size_t row) {
                                    const auto& pending_row =
                                        pending_records[row];
                                    const auto& latest_row =
                                        history_records[latest_begin + row];
                                    return record_support::sameCanonicalWords(
                                               pending_row,
                                               latest_row,
                                               row_words) &&
                                           family.sameLocalProvenance(
                                               pending_row, latest_row);
                                },
                                texts.replay_differs);
                        }
                        appendCanonicalWord(
                            words,
                            static_cast<std::uint64_t>(
                                history_records.size()));
                        for (std::size_t index = 0u;
                             index < declaration_count;
                             ++index) {
                            if (family.recordWords(
                                    words,
                                    history_records[latest_begin + index])) {
                                opaque = true;
                            }
                        }
                    } else {
                        appendCanonicalWord(words, 0u);
                    }
                    FE_THROW_IF(
                        !identical_replay &&
                            history_records.capacity() <
                                history_records.size() + declaration_count,
                        InvalidArgumentException,
                        texts.unreserved);
                }
                appendCanonicalWord(
                    words, identical_replay ? 1u : 0u);
            });

        if (store_->pending.empty()) {
            return std::nullopt;
        }
        if (identical_replay) {
            clearPending();
            return std::nullopt;
        }
        return publishPendingCollectively(
            collective, texts.publish_phase, texts.publish_remote);
    }

    // ---- The accepted history ----

    [[nodiscard]] std::span<const Record> history() const noexcept
    {
        return store_->history;
    }
    /// Reserve room for @p additional more records, growing geometrically.
    void growHistoryFor(std::size_t additional)
    {
        auto& history_records = store_->history;
        const auto required = history_records.size() + additional;
        if (required > history_records.capacity()) {
            history_records.reserve(
                std::max(required, 2u * history_records.capacity()));
        }
    }
    /// Append one accepted record the owner has validated.
    void appendHistory(Record record)
    {
        store_->history.push_back(std::move(record));
    }

private:
    Store* store_;
};

/**
 * @brief Read-only view of an accepted-stage record store; empty when the
 *        store does not exist.
 */
template <class Store>
class ConstAcceptedStageRecords {
public:
    using Declaration = typename Store::Declaration;
    using Record = typename Store::Record;

    explicit ConstAcceptedStageRecords(const Store* store) noexcept
        : store_(store)
    {
    }

    [[nodiscard]] bool exists() const noexcept { return store_ != nullptr; }
    [[nodiscard]] std::span<const Declaration> declarations() const noexcept
    {
        return store_ == nullptr ? std::span<const Declaration>{}
                                 : std::span<const Declaration>(
                                       store_->declarations);
    }
    [[nodiscard]] bool declarationsFrozen() const noexcept
    {
        return store_ != nullptr && store_->declarations_frozen;
    }
    [[nodiscard]] bool transactionActive() const noexcept
    {
        return store_ != nullptr && store_->transaction_active;
    }
    [[nodiscard]] std::span<const Record> pending() const noexcept
    {
        return store_ == nullptr ? std::span<const Record>{}
                                 : std::span<const Record>(store_->pending);
    }
    [[nodiscard]] std::span<const Record> history() const noexcept
    {
        return store_ == nullptr ? std::span<const Record>{}
                                 : std::span<const Record>(store_->history);
    }

private:
    const Store* store_;
};

/// The record store of type @p Store attached to @p system (created on
/// first use).
template <class Store>
[[nodiscard]] AcceptedStageRecords<Store> acceptedStageRecords(
    FESystem& system)
{
    return AcceptedStageRecords<Store>(system.template attachment<Store>());
}

/// The record store of type @p Store attached to @p system, read-only.
template <class Store>
[[nodiscard]] ConstAcceptedStageRecords<Store> acceptedStageRecords(
    const FESystem& system) noexcept
{
    return ConstAcceptedStageRecords<Store>(
        system.template findAttachment<Store>());
}

// ---- The provenance of an accepted stage ----

/**
 * @brief The provenance of an accepted stage evaluated on a cut-geometry
 *        snapshot.
 *
 * A record of such a stage derives from this block.  It holds the time
 * level the integrator issued and adds no time of its own.  A block
 * evaluated at one of the level's evaluation samples holds
 * operatorStageSampleLevel of the issued level (the sample's time and
 * fraction, both issued in the level's list) and the sample's index, so it
 * still adds no time of its own.
 */
struct AcceptedStageProvenance {
    /// The time level the integrator issued for the stage's attempt, or the
    /// endpoint level of a state that no attempt produced (an initial or
    /// steady state).  The stage keeps its stage time, stage fraction and
    /// integrator parameters.
    OperatorStageMeasurementMetadata stage_level{};
    /// The index of the evaluation sample of stage_level the block was
    /// evaluated at (its weight is that sample's); absent for a level without
    /// evaluation samples.
    std::optional<std::uint32_t> sample_index{};
    /// Rank-consistent revisions of the FE-ordered states the stage was
    /// reconstructed from: the previous state and the endpoint state.
    std::uint64_t previous_state_revision{0};
    std::uint64_t endpoint_state_revision{0};
    /// acceptedStageRevision of the revisions, the level and the stage state.
    std::uint64_t stage_state_revision{0};
    /// The revision of the geometry snapshot the stage was evaluated on.
    interfaces::LevelSetGeometryRevision geometry_revision{};
};

/**
 * @brief The revision of an accepted stage.
 *
 * One word digest (kWordsShortBasisCanonicalZero) of, in order: the
 * previous, endpoint and snapshot revisions; the stage time and the stage
 * fraction of @p stage_level; the word 1 when the level has integrator
 * parameters, else 0; each parameter value in issue order; the size of
 * @p stage_state and each of its values.  Every real equal to zero is
 * written as +0; the digest is read with 0 as 1.
 */
[[nodiscard]] std::uint64_t acceptedStageRevision(
    std::uint64_t previous_state_revision,
    std::uint64_t endpoint_state_revision,
    std::uint64_t snapshot_revision,
    const OperatorStageMeasurementMetadata& stage_level,
    std::span<const Real> stage_state) noexcept;

/// The texts of an endpoint binding (data of the caller); every check
/// throws std::runtime_error.
struct EndpointBindingTexts {
    /// The endpoint revision is zero on a rank, or differs across ranks.
    const char* endpoint_revision;
    /// The number of stages differs across ranks.
    const char* coverage;
    /// The phase of the agreement on the storage of the recomputed
    /// revisions (runCollectivePreparation).
    std::string_view storage_phase;
    /// A recomputed stage revision differs across ranks.
    const char* stage_revision;
};

/**
 * @brief Bind the stage blocks of @p records to the accepted endpoint
 *        revision @p endpoint_state_revision, on every rank of @p comm or
 *        on none.
 *
 * stages_of(record) gives a record's stage blocks (a span, possibly empty,
 * of a type derived from AcceptedStageProvenance); state_of(block) gives the
 * state that block was evaluated at.  Every rank agrees, in order: that the
 * endpoint revision is nonzero and the same on every rank
 * (texts.endpoint_revision); on the number of blocks over all records
 * (requireWordConsensus with texts.coverage); on the storage of the
 * recomputed revisions (runCollectivePreparation with texts.storage_phase);
 * and on each block's revision, records in order and blocks in order,
 * recomputed with acceptedStageRevision from the block's previous revision,
 * @p endpoint_state_revision, its snapshot revision, its level and its state
 * (requireWordConsensus with texts.stage_revision).  Only then are the
 * endpoint and stage revisions of every block set, which cannot fail; when a
 * check fails no block changes.  Collective over @p comm.
 */
template <class Record, class StagesOf, class StateOf>
    requires std::invocable<StagesOf&, Record&>
void bindAcceptedStagesToEndpointRevision(
    std::span<Record> records,
    StagesOf&& stages_of,
    StateOf&& state_of,
    std::uint64_t endpoint_state_revision,
    const CollectiveCommunicator& comm,
    const EndpointBindingTexts& texts)
{
    const auto [minimum_revision, maximum_revision] =
        collectiveMinMaxUint64(endpoint_state_revision, comm);
    if (endpoint_state_revision == 0u ||
        minimum_revision != maximum_revision) {
        throw std::runtime_error(texts.endpoint_revision);
    }
    std::size_t block_count = 0u;
    for (auto& record : records) {
        block_count += stages_of(record).size();
    }
    const auto stage_count = static_cast<std::uint64_t>(block_count);
    requireWordConsensus(
        std::span<const std::uint64_t>(&stage_count, 1u), comm, texts.coverage);

    std::vector<std::uint64_t> bound_stage_revisions;
    runCollectivePreparation(comm, texts.storage_phase, [&] {
        bound_stage_revisions.assign(block_count, 0u);
    });
    std::size_t index = 0u;
    for (auto& record : records) {
        for (const auto& block : stages_of(record)) {
            const AcceptedStageProvenance& stage = block;
            bound_stage_revisions[index++] = acceptedStageRevision(
                stage.previous_state_revision,
                endpoint_state_revision,
                stage.geometry_revision.snapshot_revision_key,
                stage.stage_level,
                state_of(block));
        }
    }
    requireWordConsensus(bound_stage_revisions, comm, texts.stage_revision);

    index = 0u;
    for (auto& record : records) {
        for (auto& block : stages_of(record)) {
            AcceptedStageProvenance& stage = block;
            stage.endpoint_state_revision = endpoint_state_revision;
            stage.stage_state_revision = bound_stage_revisions[index++];
        }
    }
}

/**
 * @brief Bind the accepted stages @p stages, all evaluated at
 *        @p stage_state, to the accepted endpoint revision
 *        @p endpoint_state_revision: the records form of
 *        bindAcceptedStagesToEndpointRevision with each stage its own record
 *        of one block.  Collective over @p comm.
 */
template <class Stage>
    requires std::derived_from<Stage, AcceptedStageProvenance>
void bindAcceptedStagesToEndpointRevision(
    std::span<Stage> stages,
    std::uint64_t endpoint_state_revision,
    std::span<const Real> stage_state,
    const CollectiveCommunicator& comm,
    const EndpointBindingTexts& texts)
{
    bindAcceptedStagesToEndpointRevision(
        stages,
        [](Stage& stage) { return std::span<Stage>(&stage, 1u); },
        [stage_state](const Stage&) { return stage_state; },
        endpoint_state_revision,
        comm,
        texts);
}

/**
 * @brief Require the finalized endpoint state @p endpoint_state to be the
 *        one the stages were reconstructed from.
 *
 * Computes collectiveStateRevision(@p endpoint_state, @p comm,
 * @p revision_disagreement) first, on every rank and whatever
 * @p bound_endpoint_revision is (it is a collective); then throws
 * std::runtime_error(@p changed) when @p bound_endpoint_revision is zero or
 * differs from it.  Collective over @p comm.
 */
void requireEndpointUnchanged(
    std::uint64_t bound_endpoint_revision,
    std::span<const Real> endpoint_state,
    const CollectiveCommunicator& comm,
    std::string_view revision_disagreement,
    const char* changed);

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_ACCEPTED_STAGE_RECORDS_H
