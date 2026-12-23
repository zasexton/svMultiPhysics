/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_SYSTEMCOLLECTIVES_H
#define SVMP_FE_SYSTEMS_SYSTEMCOLLECTIVES_H

/**
 * @file SystemCollectives.h
 * @brief Collective operations shared by distributed system services.
 *
 * Every routine here is collective over the communicator it receives: all
 * ranks call it in the same order, and a rank-local failure is agreed on
 * before any rank acts on it, so no rank is left inside a reduction.
 */

#include "Core/FEConfig.h"
#include "Core/Types.h"
#include "Systems/ExactAccumulator.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
class MeshComm;
#endif

namespace FE {
namespace backends {
class GenericVector;
} // namespace backends

namespace dofs {
class DofHandler;
} // namespace dofs

namespace interfaces {
struct LevelSetGeometryOwnershipCollective;
} // namespace interfaces

namespace systems {

class FESystem;
struct OperatorStageMeasurementMetadata;
struct SystemStateView;

/**
 * @brief Communicator of the collectives below.
 *
 * Wraps an MPI communicator when FE is built with MPI and is a single rank
 * otherwise.  Rank and size are read once, at construction, and only when
 * MPI is initialized; a communicator built before MPI_Init therefore stays
 * a single rank.
 */
class CollectiveCommunicator {
public:
    /// A single rank (MPI_COMM_SELF when FE is built with MPI).
    CollectiveCommunicator() = default;

#if FE_HAS_MPI
    /// Reads rank and size from @p comm if MPI is initialized.
    explicit CollectiveCommunicator(MPI_Comm comm);

    /// Uses the given rank and size, for callers that already hold them.
    CollectiveCommunicator(MPI_Comm comm, int rank, int size) noexcept
        : comm_(comm), rank_(rank), size_(size)
    {
    }

    [[nodiscard]] MPI_Comm native() const noexcept { return comm_; }
#endif

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    /// The communicator, rank and size of a Mesh communicator (read when
    /// @p comm was made), so every collective here takes a MeshComm.
    CollectiveCommunicator(const svmp::MeshComm& comm) noexcept;
#endif

    [[nodiscard]] int rank() const noexcept { return rank_; }
    [[nodiscard]] int size() const noexcept { return size_; }
    [[nodiscard]] bool isParallel() const noexcept { return size_ > 1; }

private:
#if FE_HAS_MPI
    MPI_Comm comm_{MPI_COMM_SELF};
#endif
    int rank_{0};
    int size_{1};
};

/// True on every rank when @p local is true on at least one rank.
[[nodiscard]] bool collectiveAnyTrue(bool local, const CollectiveCommunicator& comm);

/// collectiveAnyTrue with the reduction between the "before" and "after" lines
/// of the MPI collective trace, labelled @p trace_label (only on more than one rank).
[[nodiscard]] bool collectiveAnyTrue(bool local, const CollectiveCommunicator& comm, const char* trace_label);

/// Sum of @p local over all ranks.
[[nodiscard]] double collectiveSumDouble(double local, const CollectiveCommunicator& comm);

/// Minimum of @p local over all ranks.
[[nodiscard]] double collectiveMinDouble(double local, const CollectiveCommunicator& comm);

/// Maximum of @p local over all ranks.
[[nodiscard]] double collectiveMaxDouble(double local, const CollectiveCommunicator& comm);

/// collectiveMaxDouble of each of @p values, in place, with one reduction for
/// all; every rank passes the same number of values, and nothing is
/// communicated on a single rank or for none.  The maximum of values that are
/// not NaN does not depend on the reduction order, so it is the same at every
/// rank count; a NaN value has no such maximum.
void collectiveMaxDoubles(std::span<double> values, const CollectiveCommunicator& comm);

/// Largest |left[i] - right[i]| over all ranks; the local sizes must match.
[[nodiscard]] double collectiveMaxAbsDifference(
    std::span<const Real> left,
    std::span<const Real> right,
    const CollectiveCommunicator& comm);

/// Minimum and maximum of @p local over all ranks.
[[nodiscard]] std::pair<std::uint64_t, std::uint64_t> collectiveMinMaxUint64(
    std::uint64_t local,
    const CollectiveCommunicator& comm);

/**
 * @brief Rank agreement of real coefficients: for each value in order, its
 * collective minimum and maximum; throws std::runtime_error(@p text) at the
 * first value whose minimum and maximum differ (every rank throws there).
 */
void requireCoefficientWordConsensus(
    std::span<const Real> values,
    const CollectiveCommunicator& comm,
    std::string_view text);

/// requireCoefficientWordConsensus on 64-bit words (collectiveMinMaxUint64).
void requireWordConsensus(
    std::span<const std::uint64_t> words,
    const CollectiveCommunicator& comm,
    std::string_view text);

/// The texts of requireCollectiveDeclarationCoverage, one per check.
struct DeclarationCoverageTexts {
    std::string_view count;
    std::string_view content;
    std::string_view coefficients;
    std::string_view selected_count;
};

/// One declaration of a rank's ordered list: its content key and the real
/// coefficients that must also agree.
struct DeclarationWords {
    std::uint64_t content_key{0u};
    std::span<const Real> coefficients{};
};

/**
 * @brief Every rank holds the same ordered declarations: the same count
 * (texts.count), then per declaration the same content key (texts.content)
 * and coefficients (texts.coefficients), then the same count of the
 * caller-selected subset (texts.selected_count).  Counts and coefficients
 * agree on their double minimum and maximum, content keys on their 64-bit
 * minimum and maximum.
 */
void requireCollectiveDeclarationCoverage(
    std::span<const DeclarationWords> declarations,
    std::size_t selected_count,
    const CollectiveCommunicator& comm,
    const DeclarationCoverageTexts& texts);

/// Words per chunk of agreeOnWordChunks unless a caller chooses another size.
inline constexpr std::size_t kWordChunkCapacity = 4096u;

/**
 * @brief MPI_MIN and MPI_MAX of local[0, n) into minimum[0, n) and
 * maximum[0, n) as 64-bit unsigned words (MPI_UINT64_T, else
 * MPI_UNSIGNED_LONG_LONG); on a single rank @p local is copied into both.
 *
 * A parallel communicator in a build without MPI throws
 * std::runtime_error(@p requires_mpi_text).  The three spans have equal
 * sizes.
 */
void reduceWordChunk(
    std::span<const std::uint64_t> local,
    std::span<std::uint64_t> minimum,
    std::span<std::uint64_t> maximum,
    const CollectiveCommunicator& comm,
    std::string_view requires_mpi_text);

/**
 * @brief Exact rank agreement of a word stream with bounded scratch.
 *
 * For offset = 0, ChunkWords, ... below @p word_count:
 * fill(offset, std::span<std::uint64_t> local) writes the chunk's words,
 * reduceWordChunk takes their minimum and maximum, and
 * compare(offset, local, minimum, maximum) returns whether to go on (every
 * rank sees the same minimum and maximum, so every rank stops at the same
 * chunk).  Scratch: three arrays of ChunkWords words; nothing is allocated.
 * Collective: every rank passes the same word_count and ChunkWords.
 */
template <std::size_t ChunkWords = kWordChunkCapacity, class Fill, class Compare>
    requires(ChunkWords > 0u)
void agreeOnWordChunks(
    std::size_t word_count,
    const CollectiveCommunicator& comm,
    std::string_view requires_mpi_text,
    Fill&& fill,
    Compare&& compare)
{
    std::array<std::uint64_t, ChunkWords> local{};
    std::array<std::uint64_t, ChunkWords> minimum{};
    std::array<std::uint64_t, ChunkWords> maximum{};
    for (std::size_t offset = 0u; offset < word_count; offset += ChunkWords) {
        const auto count = std::min(ChunkWords, word_count - offset);
        const std::span<std::uint64_t> chunk(local.data(), count);
        fill(offset, chunk);
        reduceWordChunk(chunk, std::span<std::uint64_t>(minimum.data(), count),
                        std::span<std::uint64_t>(maximum.data(), count), comm, requires_mpi_text);
        if (!compare(offset,
                     std::span<const std::uint64_t>(local.data(), count),
                     std::span<const std::uint64_t>(minimum.data(), count),
                     std::span<const std::uint64_t>(maximum.data(), count))) {
            return;
        }
    }
}

/// Concatenate variable-length word streams in communicator rank order.
[[nodiscard]] std::vector<std::uint64_t> collectiveGatherWords(
    std::span<const std::uint64_t> local,
    const CollectiveCommunicator& comm,
    std::string_view purpose);

/// A rank-local value (for example a wall time) with its minimum, mean and
/// maximum over all ranks.
struct CollectiveTimingStatistics {
    double local{0.0};
    double min{0.0};
    double mean{0.0};
    double max{0.0};
};

/// Minimum, mean and maximum of @p local over all ranks.
[[nodiscard]] CollectiveTimingStatistics collectiveTimingStatistics(
    double local,
    const CollectiveCommunicator& comm);

/// Sum of @p local over all ranks, reduced as long long and clamped below at
/// zero.
[[nodiscard]] std::size_t collectiveSumSize(
    std::size_t local,
    const CollectiveCommunicator& comm);

/**
 * @brief Exact sum over all ranks, correctly rounded.
 *
 * The exact sum of every term added to the ranks' accumulators, rounded once
 * to nearest (ExactAccumulator).  The value is the same for any rank count
 * and any distribution of the terms over the ranks, and equals the value()
 * of one accumulator that holds all the terms.  One integer
 * MPI_Allreduce(SUM) of ExactAccumulator::kSlots words; nothing is
 * communicated on a single rank.
 */
[[nodiscard]] double collectiveExactSum(
    const ExactAccumulator& local,
    const CollectiveCommunicator& comm);

/// collectiveExactSum of each accumulator, with one reduction for all.
[[nodiscard]] std::vector<double> collectiveExactSums(
    std::span<const ExactAccumulator> local,
    const CollectiveCommunicator& comm);

/// collectiveExactSum of the local terms.
[[nodiscard]] double collectiveExactSum(
    std::span<const double> local_terms,
    const CollectiveCommunicator& comm);

/**
 * @brief Agree on a rank-local failure of one collective phase.
 *
 * Returns when no rank failed.  Otherwise a failing rank rethrows its own
 * exception and every other rank throws std::runtime_error with the text
 * "[svMultiPhysics::Application] Another active FE communicator rank
 * <failure> '<phase>'.".
 */
void requireCollectivePhase(
    const std::exception_ptr& local_failure,
    const CollectiveCommunicator& comm,
    std::string_view failure,
    std::string_view phase);

/**
 * @brief What a rank without a local failure throws once the ranks agreed
 * that some rank failed: the exception kind and its text.
 *
 * The text is a view (a literal or a caller's buffer); it becomes a
 * std::string only when the exception is thrown.
 */
struct RemoteRankFailure {
    enum class Kind : std::uint8_t {
        Runtime,         ///< std::runtime_error
        InvalidArgument  ///< FE InvalidArgumentException (no source location)
    };
    std::string_view text;
    Kind kind;
};

/// Throws @p kind with @p text.
[[noreturn]] void throwRemoteRankFailure(RemoteRankFailure::Kind kind, std::string&& text);

/// After an agreement that some rank failed: rethrows @p local when it is
/// set, otherwise throws @p remote.
[[noreturn]] void rethrowLocalOrThrowRemote(const std::exception_ptr& local, const RemoteRankFailure& remote);

/// The same with a composed text: @p build_text() (a std::string) runs only
/// on a rank without a local failure, after the agreement.
template <class BuildText>
[[noreturn]] void rethrowLocalOrThrowRemote(
    const std::exception_ptr& local,
    RemoteRankFailure::Kind kind,
    BuildText&& build_text)
{
    if (local) std::rethrow_exception(local);
    throwRemoteRankFailure(kind, std::string(std::forward<BuildText>(build_text)()));
}

/**
 * @brief requireCollectivePhase for a failed local preparation.
 *
 * The other ranks throw "[svMultiPhysics::Application] Another active FE
 * communicator rank failed local preparation for collective phase
 * '<phase>'.".
 */
void requireCollectivePhasePreparation(
    const std::exception_ptr& local_failure,
    const CollectiveCommunicator& comm,
    std::string_view phase);

/**
 * @brief Run a rank-local phase and agree on its outcome: @p work() runs on
 * this rank, then requireCollectivePhasePreparation(failure, comm, phase).
 */
template <class Work>
void runCollectivePreparation(const CollectiveCommunicator& comm, std::string_view phase, Work&& work)
{
    std::exception_ptr failure;
    try {
        std::forward<Work>(work)();
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, phase);
}

/**
 * @brief Log "<owner>: diagnostic=rank_local_collective_failure phase='<phase>'
 * reason='<what>'" for a rank-local failure (nothing for a null @p failure).
 *
 * Called before the collective that propagates the failure, so that the
 * failing rank's reason reaches the log even when the job is aborted from
 * another rank first.
 */
void logRankLocalPhaseFailure(
    std::string_view owner,
    std::string_view phase,
    const std::exception_ptr& failure);

/**
 * @brief Agree on the outcome of a rank-local phase.
 *
 * Each rank reports whether its local phase failed (@p local_failure) or
 * succeeded with (@p local_available) or without the data the next phase
 * needs.  The ranks take the minimum of failed (0), unavailable (1) and
 * available (2); before it, a failing rank logs
 * "<owner>: diagnostic=rank_local_collective_failure phase='<phase>'
 * reason='<what>'".  When any rank failed, a failing rank rethrows its own
 * exception and every other rank throws std::runtime_error with the text
 * "<owner>: another communicator rank rejected cut-context callback phase
 * '<phase>'".  Otherwise returns whether every rank has the data.  On a
 * single rank nothing is communicated or logged.
 */
[[nodiscard]] bool agreeOnLocalPhase(
    const std::exception_ptr& local_failure,
    bool local_available,
    const CollectiveCommunicator& comm,
    std::string_view phase,
    std::string_view owner);

/**
 * @brief agreeOnLocalPhase on activeCollectiveCommunicator(system).
 */
[[nodiscard]] bool agreeOnLocalPhase(
    const FESystem& system,
    const std::exception_ptr& local_failure,
    bool local_available,
    std::string_view phase,
    std::string_view owner);

/**
 * @brief Text of the rank-local report written when canonical words disagree.
 *
 * The report line is
 * `<prefix> [R<rank>] <subject> diagnostic=<diagnostic> context='<context>'`
 * followed by the word counts and the first differing word positions with
 * this rank's value and the communicator minimum and maximum.
 */
struct CanonicalWordsDisagreementReport {
    std::string_view prefix{"[svMultiPhysics::FE]"};
    std::string_view subject{"Canonical words disagree"};
    std::string_view diagnostic{"canonical_words_disagreement"};
};

/**
 * @brief Exact all-rank agreement for a canonical sequence of 64-bit words.
 *
 * Length and every word are compared directly.  The routine deliberately
 * does not hash the input, so agreement cannot be produced by a digest
 * collision.  All ranks execute the same padded collective schedule even
 * when their local sequence lengths differ, and the comparison scratch is
 * bounded and allocated before the first value reduction.  On disagreement
 * each rank writes one report line to std::cerr before returning false.
 * Returns true without communicating on a single rank.
 *
 * @param local_words this rank's canonical words
 * @param comm communicator; collective over it
 * @param context free text copied into the report
 * @param report text of the report line
 */
[[nodiscard]] bool collectiveCanonicalWordsAgree(
    std::span<const std::uint64_t> local_words,
    const CollectiveCommunicator& comm,
    std::string_view context,
    const CanonicalWordsDisagreementReport& report = {});

/**
 * @brief Replicate a distributed vector on every rank, in FE (global row) order.
 *
 * Every rank reads its backend-owned rows; the rows are combined exactly
 * (bit patterns, one owner per row, checked) in chunks of 4096 rows, by the
 * owner exchange captureFieldSlicesCollectively also uses.  Throws on every
 * rank when sizes differ, ownership is not a partition of the rows, or any
 * rank fails to read.
 */
[[nodiscard]] std::vector<Real> captureFeOrderedVectorCollectively(
    backends::GenericVector& solution,
    const CollectiveCommunicator& comm);

/**
 * @brief The FE-ordered values of the current state of @p state on every rank.
 *
 * The distributed vector u_vector when present (collective, as above), else
 * a copy of the replicated span u; throws when the view has neither.
 */
[[nodiscard]] std::vector<Real> captureFeOrderedVectorCollectively(
    const SystemStateView& state,
    const CollectiveCommunicator& comm);

/// One field's values in an FE-ordered state: the rows [offset, offset + count).
struct FieldSlice {
    FieldId field{INVALID_FIELD_ID};
    GlobalIndex offset{0};
    GlobalIndex count{0};
    std::vector<Real> values{};
};

/// The slices of a set of fields of an FE-ordered state with full_state_size
/// rows, in increasing field order.
struct FieldSliceSnapshot {
    GlobalIndex full_state_size{0};
    std::vector<FieldSlice> slices{};
};

/**
 * @brief The texts of captureFieldSlicesCollectively, overlayFieldSlices and
 * requireFieldSliceSnapshotConsensus: data of the caller, one per refusal or
 * phase.
 */
struct FieldSliceTexts {
    // The layout of the slices (std::invalid_argument).
    std::string_view state_layout;         ///< the state is not the system's full FE layout
    std::string_view no_fields;            ///< the field list is empty
    std::string_view invalid_field;        ///< a field is INVALID_FIELD_ID
    std::string_view slice_outside_state;  ///< a field's rows are not inside the state
    std::string_view slices_overlap;       ///< two fields share a row
    // The capture.
    std::string_view layout_phase;            ///< phase of the rank-local layout
    std::string_view layout_differs;          ///< std::runtime_error: a layout word differs across ranks
    std::string_view layout_digest_differs;   ///< std::runtime_error: the layout digest differs after that
    std::string_view unordered_rows;          ///< std::runtime_error: owned rows not ordered, unique, in range
    std::string_view no_read_view;            ///< std::runtime_error: no owned-row read view
    std::string_view read_preparation_phase;  ///< phase of the owned-row preparation
    std::string_view read_phase;              ///< phase of each chunk's owned read
    std::string_view row_outside_chunk;       ///< std::runtime_error: a read row escaped its chunk
    std::string_view capture_requires_mpi;    ///< std::runtime_error: several ranks without MPI
    std::string_view one_owner;               ///< std::runtime_error: a row without exactly one owner
    std::string_view non_finite;              ///< std::runtime_error: a captured value is not finite
    // The overlay (std::invalid_argument).
    std::string_view state_size_differs;  ///< the state is not the snapshot's full size
    std::string_view stale_coverage;      ///< the snapshot's slice count is not the field count
    std::string_view stale_layout;        ///< a slice is not the current one or holds invalid values
    // The consensus (std::runtime_error).
    std::string_view metadata_differs;        ///< a level, size or slice word differs across ranks
    std::string_view values_differ;           ///< a captured value differs across ranks
    std::string_view consensus_requires_mpi;  ///< several ranks without MPI
    std::string_view digest_differs;          ///< the snapshot revision differs after that
};

/**
 * @brief The exact values of the fields @p fields of a distributed FE-ordered
 * @p state, the same on every rank (collective).
 *
 * The field list is sorted and made unique; a field's slice is its rows
 * [fieldDofOffset(field), fieldDofOffset(field) +
 * fieldDofHandler(field).getNumDofs()).  In order:
 * - the rank-local layout (std::invalid_argument with texts.state_layout when
 *   the state is not the system's full layout, texts.no_fields,
 *   texts.invalid_field, texts.slice_outside_state, texts.slices_overlap),
 *   agreed as the phase texts.layout_phase;
 * - the full size, the slice count and each slice's field, offset and count,
 *   one minimum and maximum each, all taken before the comparison is acted on
 *   (texts.layout_differs), then a digest of the same words
 *   (texts.layout_digest_differs);
 * - the backend-owned rows of the state and their read view
 *   (texts.unordered_rows, texts.no_read_view), agreed as
 *   texts.read_preparation_phase;
 * - each slice read in chunks of 4096 rows by the owner exchange of
 *   captureFeOrderedVectorCollectively (texts.read_phase,
 *   texts.row_outside_chunk, texts.capture_requires_mpi, texts.one_owner),
 *   every value required finite (texts.non_finite).
 */
[[nodiscard]] FieldSliceSnapshot captureFieldSlicesCollectively(
    const FESystem& system,
    std::span<const FieldId> fields,
    const backends::GenericVector& state,
    const CollectiveCommunicator& comm,
    const FieldSliceTexts& texts);

/**
 * @brief Writes the slices of @p snapshot into the FE-ordered @p state after
 * checking them against the current layout of @p fields (rank-local).
 *
 * Throws std::invalid_argument: texts.state_size_differs when @p state does
 * not have snapshot.full_state_size entries; the layout texts of
 * captureFieldSlicesCollectively; texts.stale_coverage when the snapshot holds
 * another number of slices; texts.stale_layout when a slice's field, offset or
 * count is not the current one or its values are not count finite values.
 * Every other entry of @p state keeps its bits.
 */
void overlayFieldSlices(
    const FESystem& system,
    std::span<const FieldId> fields,
    const FieldSliceSnapshot& snapshot,
    std::span<Real> state,
    const FieldSliceTexts& texts);

/**
 * @brief Rank-local revision of @p snapshot taken at @p level: the whole-word
 * digest (kWordsShortBasis) of the level's step and attempt words, its step
 * start, step end, state and rate times and each integrator parameter value,
 * the full state size and the slice count, then per slice its field, offset,
 * count, value count and values; never zero.  -0 and +0 differ.
 */
[[nodiscard]] std::uint64_t fieldSliceSnapshotRevision(
    const OperatorStageMeasurementMetadata& level,
    const FieldSliceSnapshot& snapshot) noexcept;

/**
 * @brief Every rank holds the same @p snapshot, taken at the same @p level
 * (collective).
 *
 * Three stages, each throwing std::runtime_error with its text on every rank:
 * - the metadata: the words of the level as fieldSliceSnapshotRevision reads
 *   them, the full size and the slice count and, when the slice counts agree,
 *   each slice's field, offset, count and value count, one minimum and maximum
 *   each, and on every rank each slice's value count equal to its count
 *   (texts.metadata_differs);
 * - the values of each slice, by agreeOnWordChunks
 *   (texts.consensus_requires_mpi, texts.values_differ);
 * - fieldSliceSnapshotRevision (texts.digest_differs).
 * Nothing is allocated once the first reduction runs.
 */
void requireFieldSliceSnapshotConsensus(
    const OperatorStageMeasurementMetadata& level,
    const FieldSliceSnapshot& snapshot,
    const CollectiveCommunicator& comm,
    const FieldSliceTexts& texts);

/// The texts of requireTimeLevelValueConsensus: data of the caller; each
/// refusal throws std::runtime_error with its text.
struct TimeLevelValueConsensusTexts {
    std::string_view words;       ///< a leading word or the parameter count differs
    std::string_view clock;       ///< the state time or the stage fraction differs
    std::string_view parameters;  ///< an integrator parameter value differs
};

/**
 * @brief Every rank holds the same issued @p level and the same
 * @p leading_words (collective).
 *
 * In order, one minimum and maximum per value: requireWordConsensus of
 * @p leading_words, then of the level's integrator parameter count
 * (texts.words); requireCoefficientWordConsensus of the state time and the
 * stage fraction (texts.clock); then of each integrator parameter value in
 * the level's order (texts.parameters).  The parameter values are agreed only
 * after their count, so every rank runs the same reductions.  A level with
 * evaluation samples then agrees their count and, per sample in list order,
 * its state time, stage fraction and weight (texts.parameters); its issuer
 * gives it samples on every rank or on none.  Reads no parameter by name and
 * allocates nothing.
 */
void requireTimeLevelValueConsensus(
    const OperatorStageMeasurementMetadata& level,
    std::span<const std::uint64_t> leading_words,
    const CollectiveCommunicator& comm,
    const TimeLevelValueConsensusTexts& texts);

/**
 * @brief Rank-local revision of an algebraic state: the byte-wise word digest
 * (kBytesShortBasis) of its length and of the bit patterns of its values, in
 * order, never zero.  Equal states give equal revisions on every rank and
 * rank count; -0 and +0 differ.
 */
[[nodiscard]] std::uint64_t stateRevision(std::span<const Real> state) noexcept;

/**
 * @brief stateRevision(@p state), required to be the same on every rank:
 * otherwise every rank throws std::runtime_error(@p divergence_text)
 * (requireWordConsensus).  Collective over @p comm.
 */
[[nodiscard]] std::uint64_t collectiveStateRevision(
    std::span<const Real> state,
    const CollectiveCommunicator& comm,
    std::string_view divergence_text);

/// The texts of collectiveFieldRevision: data of the caller.
struct FieldRevisionTexts {
    std::string_view slice_outside_state;  ///< thrown when the field's slice is outside the state
    std::string_view divergence;           ///< passed to collectiveStateRevision
};

/**
 * @brief Revision of one field's values in an FE-ordered state, the same on
 * every rank: collectiveStateRevision(texts.divergence) of the field's slice
 * [fieldDofOffset(field), fieldDofOffset(field) +
 * fieldDofHandler(field).getNumDofs()), resumed as a whole-word digest
 * (kWordsShortBasis) with the field id, never zero.
 *
 * A slice outside @p state throws std::runtime_error(texts.slice_outside_state)
 * on this rank before the collective.  Collective over @p comm.
 */
[[nodiscard]] std::uint64_t collectiveFieldRevision(
    const FESystem& system,
    FieldId field,
    std::span<const Real> state,
    const CollectiveCommunicator& comm,
    const FieldRevisionTexts& texts);

/**
 * @brief Assign a replicated FE-ordered vector to a distributed vector.
 *
 * Each rank sets its owned rows from @p values (all ranks pass the same
 * values), finalizes the assembly view and updates ghosts.  A failure on
 * any rank is agreed on between the phases, so ranks leave together.
 */
void assignFeOrderedVectorCollectively(
    backends::GenericVector& solution,
    std::span<const Real> values,
    const CollectiveCommunicator& comm);

/**
 * @brief Sorted, duplicate-free union over all ranks of local indices.
 *
 * Every index must be below @p upper_bound on every rank; otherwise every
 * rank throws.  @p purpose names the index set in error messages.
 */
[[nodiscard]] std::vector<std::size_t> collectiveIndexUnion(
    std::vector<std::size_t> local_indices,
    std::size_t upper_bound,
    const CollectiveCommunicator& comm,
    std::string_view purpose);

/**
 * @brief Write a complete FE-ordered vector into @p solution and update ghosts.
 *
 * Every rank passes the same values for all global rows.
 */
void scatterFeOrderedSolution(
    backends::GenericVector& solution,
    std::span<const Real> values);

/**
 * @brief Ownership collective for generated-geometry snapshot validation.
 *
 * Its gathers concatenate every rank's 64-bit words in rank order.  The
 * returned functions keep a copy of @p comm.
 */
[[nodiscard]] interfaces::LevelSetGeometryOwnershipCollective ownershipCollective(
    const CollectiveCommunicator& comm);

/**
 * @brief Communicator-wide key of the system's constraint semantics.
 *
 * The word digest (whole words from the short basis) of the rank count and
 * every rank's constraint semantic fingerprint, in rank order; never zero.
 */
[[nodiscard]] std::uint64_t collectiveConstraintSemanticsKey(
    const FESystem& system,
    const CollectiveCommunicator& comm);

/**
 * @brief The communicator to run collectives on now: the system's active
 * MPI communicator (FESystem::activeMpiCommunicator) when MPI is
 * initialized, not finalized and the communicator is not null; otherwise a
 * single rank.
 */
[[nodiscard]] CollectiveCommunicator activeCollectiveCommunicator(const FESystem& system);

/// The same selection on the DOF handler's communicator (DofHandler::mpiComm).
[[nodiscard]] CollectiveCommunicator activeCollectiveCommunicator(const dofs::DofHandler& dofs);

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
/// The active communicator of @p system (FESystem::activeMpiCommunicator)
/// as a Mesh communicator; MeshComm::self() without MPI.  The same source as
/// activeCollectiveCommunicator(system), for callers that hold a MeshComm.
[[nodiscard]] svmp::MeshComm activeMeshCommunicator(const FESystem& system);
#endif

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_SYSTEMCOLLECTIVES_H
