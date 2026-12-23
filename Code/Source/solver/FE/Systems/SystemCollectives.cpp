/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/SystemCollectives.h"

#include "Assembly/GlobalSystemView.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Constraints/AffineConstraints.h"
#include "Core/FEException.h"
#include "Core/Logger.h"
#include "Core/MpiCollectiveTrace.h"
#include "Core/WordDigest.h"
#include "Dofs/DofHandler.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Systems/FESystem.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemState.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Mesh/Core/MeshComm.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

namespace svmp {
namespace FE {
namespace systems {

namespace {

constexpr std::string_view kLocalPreparationFailure{
    "failed local preparation for collective phase"};
constexpr std::string_view kRecoveryPhaseFailure{
    "failed postaccept maintenance recovery phase"};

double maxAbsDifference(std::span<const svmp::FE::Real> left,
                        std::span<const svmp::FE::Real> right)
{
  if (left.size() != right.size()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Cannot compare solution history vectors with mismatched sizes.");
  }

  double local = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    local = std::max(
        local,
        static_cast<double>(std::abs(left[i] - right[i])));
  }

  return local;
}

} // namespace

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
// The application's feCollectiveCommunicator(MeshComm), unchanged.
#if FE_HAS_MPI && defined(MESH_HAS_MPI)
CollectiveCommunicator::CollectiveCommunicator(const svmp::MeshComm& comm) noexcept
    : comm_(comm.native()), rank_(static_cast<int>(comm.rank())), size_(comm.size())
{
}
#else
CollectiveCommunicator::CollectiveCommunicator(const svmp::MeshComm& comm) noexcept
{
  (void)comm;
}
#endif
#endif

#if FE_HAS_MPI
CollectiveCommunicator::CollectiveCommunicator(MPI_Comm comm) : comm_(comm)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized && comm_ != MPI_COMM_NULL) {
        MPI_Comm_rank(comm_, &rank_);
        MPI_Comm_size(comm_, &size_);
    }
}
#endif

bool collectiveAnyTrue(bool local, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    const int local_value = local ? 1 : 0;
    int global_value = 0;
    MPI_Allreduce(
        &local_value, &global_value, 1, MPI_INT, MPI_MAX, comm.native());
    return global_value != 0;
  }
#else
  (void)comm;
#endif

  return local;
}

bool collectiveAnyTrue(bool local, const CollectiveCommunicator& comm, const char* trace_label)
{
#if FE_HAS_MPI
  if (comm.size() > 1) {
    const auto sequence = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", sequence, trace_label, 1, MPI_INT, MPI_MAX, comm.native());
    const bool any = collectiveAnyTrue(local, comm);
    debug::traceMpiCollective("after", sequence, trace_label, 1, MPI_INT, MPI_MAX, comm.native());
    return any;
  }
#else
  (void)trace_label;
#endif
  return collectiveAnyTrue(local, comm);
}

// Moved from Application/Core/ApplicationDriver.cpp (globalSumDouble).
double collectiveSumDouble(double local, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm.native());
    return global;
  }
#else
  (void)comm;
#endif

  return local;
}

// Moved from Application/Core/ApplicationDriver.cpp (reduceOutputTiming).
CollectiveTimingStatistics collectiveTimingStatistics(
    double local,
    const CollectiveCommunicator& comm)
{
  CollectiveTimingStatistics stats;
  stats.local = local;
  stats.min = local;
  stats.mean = local;
  stats.max = local;

#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    double sum = 0.0;
    MPI_Allreduce(&local, &stats.min, 1, MPI_DOUBLE, MPI_MIN, comm.native());
    MPI_Allreduce(&local, &stats.max, 1, MPI_DOUBLE, MPI_MAX, comm.native());
    MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, comm.native());
    stats.mean = sum / static_cast<double>(comm.size());
  }
#else
  (void)comm;
#endif

  return stats;
}

double collectiveMinDouble(double local, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MIN, comm.native());
    return global;
  }
#else
  (void)comm;
#endif

  return local;
}

double collectiveMaxDouble(double local, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm.native());
    return global;
  }
#else
  (void)comm;
#endif

  return local;
}

void collectiveMaxDoubles(std::span<double> values, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1 && !values.empty()) {
    MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_MAX,
                  comm.native());
  }
#else
  (void)values;
  (void)comm;
#endif
}

std::pair<std::uint64_t, std::uint64_t> collectiveMinMaxUint64(
    std::uint64_t local,
    const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    std::uint64_t minimum = 0u;
    std::uint64_t maximum = 0u;
#ifdef MPI_UINT64_T
    const MPI_Datatype datatype = MPI_UINT64_T;
#else
    const MPI_Datatype datatype = MPI_UNSIGNED_LONG_LONG;
#endif
    MPI_Allreduce(&local, &minimum, 1, datatype, MPI_MIN, comm.native());
    MPI_Allreduce(&local, &maximum, 1, datatype, MPI_MAX, comm.native());
    return {minimum, maximum};
  }
#else
  (void)comm;
#endif

  return {local, local};
}

// Moved from Application/Core/ApplicationDriver.cpp (globalSumSize, lines
// 7676-7692 at 7d9ddc8a) with the body unchanged.
std::size_t collectiveSumSize(
    std::size_t local,
    const CollectiveCommunicator& comm)
{
  auto local_count = static_cast<long long>(local);
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    long long global_count = 0;
    MPI_Allreduce(&local_count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, comm.native());
    return static_cast<std::size_t>(std::max<long long>(0, global_count));
  }
#else
  (void)comm;
#endif

  return static_cast<std::size_t>(std::max<long long>(0, local_count));
}

std::vector<double> collectiveExactSums(
    std::span<const ExactAccumulator> local,
    const CollectiveCommunicator& comm)
{
  constexpr std::size_t kSlots = ExactAccumulator::kSlots;
  std::vector<std::int64_t> slots(local.size() * kSlots);
  for (std::size_t i = 0; i < local.size(); ++i) {
    const auto own = local[i].slots();
    std::copy(own.begin(), own.end(), slots.begin() + static_cast<std::ptrdiff_t>(i * kSlots));
  }
#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1 && !slots.empty()) {
    // Normalized digits are below 2^32, so the integer sum over the ranks is
    // exact and does not depend on the reduction order.
    MPI_Allreduce(MPI_IN_PLACE, slots.data(), static_cast<int>(slots.size()),
                  MPI_INT64_T, MPI_SUM, comm.native());
  }
#else
  (void)comm;
#endif
  std::vector<double> sums(local.size());
  for (std::size_t i = 0; i < local.size(); ++i) {
    const std::span<const std::int64_t, kSlots> combined(
        slots.data() + i * kSlots, kSlots);
    sums[i] = ExactAccumulator::fromSlots(combined).value();
  }
  return sums;
}

double collectiveExactSum(const ExactAccumulator& local,
                          const CollectiveCommunicator& comm)
{
  return collectiveExactSums(std::span<const ExactAccumulator>(&local, 1), comm).front();
}

double collectiveExactSum(std::span<const double> local_terms,
                          const CollectiveCommunicator& comm)
{
  ExactAccumulator local;
  local.add(local_terms);
  return collectiveExactSum(local, comm);
}

void requireCollectivePhase(
    const std::exception_ptr& local_failure,
    const CollectiveCommunicator& comm,
    std::string_view failure,
    std::string_view phase)
{
  if (!collectiveAnyTrue(local_failure != nullptr, comm)) {
    return;
  }
  rethrowLocalOrThrowRemote(local_failure, RemoteRankFailure::Kind::Runtime, [&] {
    return "[svMultiPhysics::Application] Another active FE communicator rank " +
           std::string(failure) + " '" + std::string(phase) + "'.";
  });
}

void throwRemoteRankFailure(RemoteRankFailure::Kind kind, std::string&& text)
{
  if (kind == RemoteRankFailure::Kind::InvalidArgument) {
    throw InvalidArgumentException(text);
  }
  throw std::runtime_error(text);
}

void rethrowLocalOrThrowRemote(const std::exception_ptr& local, const RemoteRankFailure& remote)
{
  rethrowLocalOrThrowRemote(local, remote.kind, [&remote] { return std::string(remote.text); });
}

void requireCoefficientWordConsensus(
    std::span<const Real> values,
    const CollectiveCommunicator& comm,
    std::string_view text)
{
  for (const auto value : values) {
    const double minimum = collectiveMinDouble(static_cast<double>(value), comm);
    const double maximum = collectiveMaxDouble(static_cast<double>(value), comm);
    if (minimum != maximum) {
      throw std::runtime_error(std::string(text));
    }
  }
}

void requireWordConsensus(
    std::span<const std::uint64_t> words,
    const CollectiveCommunicator& comm,
    std::string_view text)
{
  for (const auto word : words) {
    const auto [minimum, maximum] = collectiveMinMaxUint64(word, comm);
    if (minimum != maximum) {
      throw std::runtime_error(std::string(text));
    }
  }
}

void requireTimeLevelValueConsensus(
    const OperatorStageMeasurementMetadata& level,
    std::span<const std::uint64_t> leading_words,
    const CollectiveCommunicator& comm,
    const TimeLevelValueConsensusTexts& texts)
{
  requireWordConsensus(leading_words, comm, texts.words);
  const auto parameter_count = static_cast<std::uint64_t>(level.integrator_parameters.size());
  requireWordConsensus(std::span<const std::uint64_t>(&parameter_count, 1u), comm, texts.words);
  const std::array<Real, 2> clock{level.state_time, level.stage_fraction};
  requireCoefficientWordConsensus(clock, comm, texts.clock);
  for (const auto& parameter : level.integrator_parameters) {
    requireCoefficientWordConsensus(std::span<const Real>(&parameter.second, 1u), comm, texts.parameters);
  }
  // Every rank's level has samples or none: their presence and count depend
  // only on the run's options and the step index.
  if (!level.evaluation_samples.empty()) {
    const auto sample_count = static_cast<std::uint64_t>(level.evaluation_samples.size());
    requireWordConsensus(std::span<const std::uint64_t>(&sample_count, 1u), comm, texts.parameters);
    for (const auto& sample : level.evaluation_samples) {
      const std::array<Real, 3> values{sample.state_time, sample.stage_fraction, sample.weight};
      requireCoefficientWordConsensus(values, comm, texts.parameters);
    }
  }
}

void requireCollectiveDeclarationCoverage(
    std::span<const DeclarationWords> declarations,
    std::size_t selected_count,
    const CollectiveCommunicator& comm,
    const DeclarationCoverageTexts& texts)
{
  const Real count = static_cast<Real>(declarations.size());
  requireCoefficientWordConsensus(std::span<const Real>(&count, 1u), comm, texts.count);
  for (const auto& declaration : declarations) {
    requireWordConsensus(
        std::span<const std::uint64_t>(&declaration.content_key, 1u), comm, texts.content);
    requireCoefficientWordConsensus(declaration.coefficients, comm, texts.coefficients);
  }
  const Real selected = static_cast<Real>(selected_count);
  requireCoefficientWordConsensus(std::span<const Real>(&selected, 1u), comm, texts.selected_count);
}

void requireCollectivePhasePreparation(
    const std::exception_ptr& local_failure,
    const CollectiveCommunicator& comm,
    std::string_view phase)
{
  requireCollectivePhase(
      local_failure,
      comm,
      "failed local preparation for collective phase",
      phase);
}

void logRankLocalPhaseFailure(
    std::string_view owner,
    std::string_view phase,
    const std::exception_ptr& failure)
{
  if (failure == nullptr) {
    return;
  }
  std::string reason = "unknown exception";
  try {
    std::rethrow_exception(failure);
  } catch (const std::exception& error) {
    reason = error.what();
  } catch (...) {
  }
  FE_LOG_ERROR(std::string(owner) +
               ": diagnostic=rank_local_collective_failure phase='" +
               std::string(phase) + "' reason='" + reason + "'");
}

bool agreeOnLocalPhase(
    const std::exception_ptr& local_failure,
    bool local_available,
    const CollectiveCommunicator& comm,
    std::string_view phase,
    std::string_view owner)
{
  bool any_failed = local_failure != nullptr;
  bool all_available = local_available && !any_failed;
#if FE_HAS_MPI
  if (comm.isParallel()) {
    logRankLocalPhaseFailure(owner, phase, local_failure);
    // 0 = failed, 1 = unavailable, 2 = available. MPI_MIN makes every rank
    // take the same route after this local phase.
    const int local_state = any_failed ? 0 : (local_available ? 2 : 1);
    int global_state = 0;
    MPI_Allreduce(
        &local_state, &global_state, 1, MPI_INT, MPI_MIN, comm.native());
    any_failed = global_state == 0;
    all_available = global_state == 2;
  }
#else
  (void)comm;
  (void)owner;
#endif
  if (any_failed) {
    rethrowLocalOrThrowRemote(local_failure, RemoteRankFailure::Kind::Runtime, [&] {
      return std::string(owner) +
             ": another communicator rank rejected cut-context callback phase '" +
             std::string(phase) + "'";
    });
  }
  return all_available;
}

bool agreeOnLocalPhase(
    const FESystem& system,
    const std::exception_ptr& local_failure,
    bool local_available,
    std::string_view phase,
    std::string_view owner)
{
  return agreeOnLocalPhase(
      local_failure, local_available, activeCollectiveCommunicator(system),
      phase, owner);
}

#if FE_HAS_MPI
namespace {

// Rank-local report of a failed agreement, written before the caller acts
// on the collective result.  Lists the first differing word positions with
// this rank's value and the communicator minimum and maximum, so the
// offending canonical field can be identified.
constexpr std::size_t kMaxReportedWordDifferences = 16u;
using WordDifference = std::array<std::uint64_t, 4>;

void logCanonicalWordDisagreement(
    const CollectiveCommunicator& comm,
    const CanonicalWordsDisagreementReport& report,
    std::string_view context,
    std::uint64_t local_word_count,
    std::uint64_t minimum_word_count,
    std::uint64_t maximum_word_count,
    std::span<const WordDifference> differences) noexcept
{
  try {
  std::ostringstream message;
  message << report.prefix << " [R" << comm.rank()
          << "] " << report.subject
          << " diagnostic=" << report.diagnostic
          << " context='" << context << "'"
          << " local_word_count=" << local_word_count
          << " minimum_word_count=" << minimum_word_count
          << " maximum_word_count=" << maximum_word_count
          << " differing_words_shown=" << differences.size();
  for (const auto& difference : differences) {
    message << " [index=" << difference[0]
            << " local=" << difference[1]
            << " min=" << difference[2]
            << " max=" << difference[3] << "]";
  }
  message << "\n";
  std::cerr << message.str() << std::flush;
  } catch (...) {
  }
}

} // namespace
#endif

void reduceWordChunk(
    std::span<const std::uint64_t> local,
    std::span<std::uint64_t> minimum,
    std::span<std::uint64_t> maximum,
    const CollectiveCommunicator& comm,
    std::string_view requires_mpi_text)
{
#if FE_HAS_MPI
  if (comm.isParallel()) {
#ifdef MPI_UINT64_T
    const MPI_Datatype datatype = MPI_UINT64_T;
#else
    static_assert(sizeof(std::uint64_t) == sizeof(unsigned long long));
    const MPI_Datatype datatype = MPI_UNSIGNED_LONG_LONG;
#endif
    const auto count = static_cast<int>(local.size());
    MPI_Allreduce(local.data(), minimum.data(), count, datatype, MPI_MIN, comm.native());
    MPI_Allreduce(local.data(), maximum.data(), count, datatype, MPI_MAX, comm.native());
    return;
  }
#else
  if (comm.isParallel()) {
    throw std::runtime_error(std::string(requires_mpi_text));
  }
#endif
  (void)requires_mpi_text;
  std::copy(local.begin(), local.end(), minimum.begin());
  std::copy(local.begin(), local.end(), maximum.begin());
}

bool collectiveCanonicalWordsAgree(
    std::span<const std::uint64_t> local_words,
    const CollectiveCommunicator& comm,
    std::string_view context,
    const CanonicalWordsDisagreementReport& report)
{
  if (!comm.isParallel()) {
    return true;
  }

#if FE_HAS_MPI
  const auto local_word_count =
      static_cast<std::uint64_t>(local_words.size());
  std::uint64_t minimum_word_count{0u};
  std::uint64_t maximum_word_count{0u};
  MPI_Allreduce(
      &local_word_count,
      &minimum_word_count,
      1,
      MPI_UINT64_T,
      MPI_MIN,
      comm.native());
  MPI_Allreduce(
      &local_word_count,
      &maximum_word_count,
      1,
      MPI_UINT64_T,
      MPI_MAX,
      comm.native());

  // Keep the comparison scratch bounded and allocation-free after ranks have
  // entered the collective schedule. A rank-local allocation failure here
  // would otherwise strand peers inside the first value reduction.
  bool values_agree = true;
  std::array<WordDifference, kMaxReportedWordDifferences> differences{};
  std::size_t difference_count = 0u;
  agreeOnWordChunks(
      static_cast<std::size_t>(maximum_word_count), comm,
      "Canonical word agreement requires MPI.",
      [&](std::size_t offset, std::span<std::uint64_t> words) {
        std::fill(words.begin(), words.end(), 0u);
        const auto local_words_this_chunk = offset < local_words.size()
            ? std::min(words.size(), local_words.size() - offset)
            : 0u;
        std::copy_n(
            local_words.begin() + static_cast<std::ptrdiff_t>(
                                      std::min(offset, local_words.size())),
            local_words_this_chunk,
            words.begin());
      },
      [&](std::size_t offset, std::span<const std::uint64_t> words,
          std::span<const std::uint64_t> minimum_words,
          std::span<const std::uint64_t> maximum_words) {
        for (std::size_t i = 0u; i < words.size(); ++i) {
          if (minimum_words[i] != maximum_words[i]) {
            values_agree = false;
            if (difference_count < differences.size()) {
              differences[difference_count++] = WordDifference{
                  static_cast<std::uint64_t>(offset + i), words[i],
                  minimum_words[i], maximum_words[i]};
            }
          }
        }
        return true;
      });

  const bool agree =
      minimum_word_count == maximum_word_count && values_agree;
  if (!agree) {
    logCanonicalWordDisagreement(
        comm, report, context, local_word_count, minimum_word_count,
        maximum_word_count,
        std::span<const WordDifference>(
            differences.data(), difference_count));
  }
  return agree;
#else
  (void)local_words;
  (void)context;
  (void)report;
  return true;
#endif
}

namespace {

/// The backend-owned rows of a distributed vector and its read view.
struct OwnedRowRead {
  std::vector<GlobalIndex> rows{};
  std::unique_ptr<assembly::GlobalSystemView> view{};
};

/// The texts of prepareOwnedRowRead.
struct OwnedRowReadTexts {
  std::string_view unordered_rows;
  std::string_view no_read_view;
};

/// The backend-owned rows of @p vector, required strictly increasing and in
/// [0, @p row_limit), and its ghosted read view (rank-local; throws
/// std::runtime_error with the texts).
OwnedRowRead prepareOwnedRowRead(
    const backends::GenericVector& vector,
    GlobalIndex row_limit,
    const OwnedRowReadTexts& texts)
{
  OwnedRowRead read;
  read.rows = vector.ownedGlobalRows();
  if (std::adjacent_find(
          read.rows.begin(), read.rows.end(),
          [](GlobalIndex left, GlobalIndex right) { return left >= right; }) !=
          read.rows.end() ||
      !std::all_of(
          read.rows.begin(), read.rows.end(),
          [&](GlobalIndex row) { return row >= 0 && row < row_limit; })) {
    throw std::runtime_error(std::string(texts.unordered_rows));
  }
  read.view = const_cast<backends::GenericVector&>(vector).createGhostedReadView();
  if (!read.view) {
    throw std::runtime_error(std::string(texts.no_read_view));
  }
  return read;
}

/// The rows [begin, begin + count) of an FE-ordered vector.
struct RowRange {
  GlobalIndex begin{0};
  GlobalIndex count{0};
};

/// The texts of exchangeOwnedRows.
struct OwnedRowExchangeTexts {
  std::string_view read_phase;
  std::string_view row_outside_chunk;
  std::string_view requires_mpi;
  std::string_view one_owner;
};

/// Rows per chunk of exchangeOwnedRows.
constexpr std::size_t kOwnedRowChunkRows = 4096u;

/**
 * Replicates the rows of @p ranges exactly on every rank (collective), range
 * by range in chunks of kOwnedRowChunkRows rows: each rank reads the owned
 * rows of the chunk and writes each one's word (canonicalRealWord) and an
 * owner count of one at its place; a failed read is agreed as the phase
 * texts.read_phase; one MPI_SUM of the owner counts and one MPI_BOR of the
 * words (copies on one rank; several ranks without MPI throw
 * texts.requires_mpi); every row needs exactly one owner (texts.one_owner);
 * then on_chunk(range index, first row of the chunk relative to the range,
 * the chunk's values).  Returns the number of owned rows read.
 */
template <class OnChunk>
std::size_t exchangeOwnedRows(
    const OwnedRowRead& read,
    std::span<const RowRange> ranges,
    const CollectiveCommunicator& comm,
    const OwnedRowExchangeTexts& texts,
    OnChunk&& on_chunk)
{
  static_assert(
      sizeof(Real) == sizeof(std::uint64_t),
      "The exact owner exchange requires a 64-bit FE scalar.");
  std::array<std::uint64_t, kOwnedRowChunkRows> local_bits{};
  std::array<std::uint64_t, kOwnedRowChunkRows> global_bits{};
  std::array<std::uint32_t, kOwnedRowChunkRows> local_counts{};
  std::array<std::uint32_t, kOwnedRowChunkRows> global_counts{};
  std::array<Real, kOwnedRowChunkRows> owned_values{};
  std::size_t owned_rows_read = 0u;
  for (std::size_t range_index = 0u; range_index < ranges.size(); ++range_index) {
    const auto& range = ranges[range_index];
    for (GlobalIndex relative_begin = 0; relative_begin < range.count;
         relative_begin += static_cast<GlobalIndex>(kOwnedRowChunkRows)) {
      const auto chunk_size = static_cast<std::size_t>(std::min<GlobalIndex>(
          static_cast<GlobalIndex>(kOwnedRowChunkRows), range.count - relative_begin));
      std::fill_n(local_bits.begin(), chunk_size, std::uint64_t{0u});
      std::fill_n(global_bits.begin(), chunk_size, std::uint64_t{0u});
      std::fill_n(local_counts.begin(), chunk_size, std::uint32_t{0u});
      std::fill_n(global_counts.begin(), chunk_size, std::uint32_t{0u});

      const auto chunk_begin = range.begin + relative_begin;
      const auto chunk_end = chunk_begin + static_cast<GlobalIndex>(chunk_size);
      const auto first = std::lower_bound(read.rows.begin(), read.rows.end(), chunk_begin);
      const auto last = std::lower_bound(first, read.rows.end(), chunk_end);
      const auto first_index = static_cast<std::size_t>(std::distance(read.rows.begin(), first));
      const auto owned_count = static_cast<std::size_t>(std::distance(first, last));

      std::exception_ptr local_read_failure;
      try {
        if (owned_count != 0u) {
          read.view->getVectorEntries(
              std::span<const GlobalIndex>(
                  read.rows.data() + static_cast<std::ptrdiff_t>(first_index), owned_count),
              std::span<Real>(owned_values.data(), owned_count));
        }
        for (std::size_t index = 0u; index < owned_count; ++index) {
          const auto row = read.rows[first_index + index];
          const auto relative = static_cast<std::size_t>(row - chunk_begin);
          if (relative >= chunk_size) {
            throw std::runtime_error(std::string(texts.row_outside_chunk));
          }
          local_bits[relative] = canonicalRealWord(owned_values[index]);
          local_counts[relative] = 1u;
        }
      } catch (...) {
        local_read_failure = std::current_exception();
      }
      requireCollectivePhase(local_read_failure, comm, kLocalPreparationFailure, texts.read_phase);

#if FE_HAS_MPI
      if (comm.isParallel()) {
#ifdef MPI_UINT32_T
        const MPI_Datatype count_type = MPI_UINT32_T;
#else
        static_assert(sizeof(std::uint32_t) == sizeof(unsigned));
        const MPI_Datatype count_type = MPI_UNSIGNED;
#endif
#ifdef MPI_UINT64_T
        const MPI_Datatype word_type = MPI_UINT64_T;
#else
        static_assert(sizeof(std::uint64_t) == sizeof(unsigned long long));
        const MPI_Datatype word_type = MPI_UNSIGNED_LONG_LONG;
#endif
        MPI_Allreduce(
            local_counts.data(), global_counts.data(),
            static_cast<int>(chunk_size), count_type, MPI_SUM, comm.native());
        MPI_Allreduce(
            local_bits.data(), global_bits.data(),
            static_cast<int>(chunk_size), word_type, MPI_BOR, comm.native());
      } else {
        std::copy_n(local_counts.begin(), chunk_size, global_counts.begin());
        std::copy_n(local_bits.begin(), chunk_size, global_bits.begin());
      }
#else
      if (comm.isParallel()) {
        throw std::runtime_error(std::string(texts.requires_mpi));
      }
      std::copy_n(local_counts.begin(), chunk_size, global_counts.begin());
      std::copy_n(local_bits.begin(), chunk_size, global_bits.begin());
#endif
      if (std::any_of(
              global_counts.begin(),
              global_counts.begin() + static_cast<std::ptrdiff_t>(chunk_size),
              [](std::uint32_t count) { return count != 1u; })) {
        throw std::runtime_error(std::string(texts.one_owner));
      }
      for (std::size_t index = 0u; index < chunk_size; ++index) {
        owned_values[index] = std::bit_cast<Real>(global_bits[index]);
      }
      on_chunk(range_index, relative_begin,
               std::span<const Real>(owned_values.data(), chunk_size));
      owned_rows_read += owned_count;
    }
  }
  return owned_rows_read;
}

/// The slices of @p fields in a state of @p full_state_size rows: the sorted,
/// unique field list and each field's rows, checked inside the state and
/// disjoint (rank-local; throws std::invalid_argument with the layout texts).
std::vector<FieldSlice> fieldSliceLayout(
    const FESystem& system,
    std::span<const FieldId> fields,
    GlobalIndex full_state_size,
    const FieldSliceTexts& texts)
{
  if (full_state_size < 0 ||
      full_state_size != system.dofHandler().getNumDofs()) {
    throw std::invalid_argument(std::string(texts.state_layout));
  }
  std::vector<FieldId> sorted(fields.begin(), fields.end());
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  if (sorted.empty()) {
    throw std::invalid_argument(std::string(texts.no_fields));
  }

  std::vector<FieldSlice> slices;
  slices.reserve(sorted.size());
  for (const auto field : sorted) {
    if (field == INVALID_FIELD_ID) {
      throw std::invalid_argument(std::string(texts.invalid_field));
    }
    const auto offset = system.fieldDofOffset(field);
    const auto count = system.fieldDofHandler(field).getNumDofs();
    if (offset < 0 || count <= 0 || offset > full_state_size ||
        count > full_state_size - offset) {
      throw std::invalid_argument(std::string(texts.slice_outside_state));
    }
    slices.push_back(FieldSlice{.field = field, .offset = offset, .count = count});
  }
  auto by_offset = slices;
  std::sort(by_offset.begin(), by_offset.end(), [](const auto& left, const auto& right) {
    return std::tie(left.offset, left.count, left.field) <
           std::tie(right.offset, right.count, right.field);
  });
  for (std::size_t index = 1u; index < by_offset.size(); ++index) {
    const auto& previous = by_offset[index - 1u];
    const auto& current = by_offset[index];
    if (current.offset < previous.offset + previous.count) {
      throw std::invalid_argument(std::string(texts.slices_overlap));
    }
  }
  return slices;
}

/// The digest (kWordsShortBasis) of a snapshot's layout words: the full
/// size, the slice count and each slice's field, offset and count; never zero.
std::uint64_t fieldSliceLayoutRevision(const FieldSliceSnapshot& snapshot) noexcept
{
  WordDigest revision(kWordsShortBasis);
  revision.append(static_cast<std::uint64_t>(snapshot.full_state_size));
  revision.append(static_cast<std::uint64_t>(snapshot.slices.size()));
  for (const auto& slice : snapshot.slices) {
    revision.append(static_cast<std::uint64_t>(slice.field));
    revision.append(static_cast<std::uint64_t>(slice.offset));
    revision.append(static_cast<std::uint64_t>(slice.count));
  }
  return revision.nonzeroValue();
}

} // namespace

std::vector<Real> captureFeOrderedVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    const CollectiveCommunicator& comm)
{
  svmp::FE::GlobalIndex local_size{-1};
  std::exception_ptr local_size_failure;
  try {
    local_size = solution.size();
    if (local_size < 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Collective FE-vector capture cannot "
          "capture a vector with negative global size.");
    }
  } catch (...) {
    local_size_failure = std::current_exception();
  }
  requireCollectivePhase(
      local_size_failure,
      comm,
      kLocalPreparationFailure,
      "collective_fe_vector_capture_size_before_consensus");
  const auto global_size = static_cast<std::uint64_t>(local_size);
  requireWordConsensus(
      std::span<const std::uint64_t>(&global_size, 1u),
      comm,
      "[svMultiPhysics::Application] Collective FE-vector sizes "
      "differ across the active FE communicator.");

  std::vector<svmp::FE::Real> values;
  OwnedRowRead read;
  std::exception_ptr local_failure;
  try {
    values.resize(static_cast<std::size_t>(global_size));
    read = prepareOwnedRowRead(
        solution, local_size,
        {.unordered_rows =
             "[svMultiPhysics::Application] Collective FE-vector capture "
             "requires strictly ordered, unique, in-range backend-owned rows.",
         .no_read_view =
             "[svMultiPhysics::Application] Collective FE-vector capture "
             "requires an owned-row read view."});
  } catch (...) {
    local_failure = std::current_exception();
  }
  requireCollectivePhase(
      local_failure,
      comm,
      kLocalPreparationFailure,
      "collective_fe_vector_capture_prepare_before_owned_reads");

  const RowRange whole{.begin = 0, .count = local_size};
  const auto owned_rows_read = exchangeOwnedRows(
      read, std::span<const RowRange>(&whole, 1u), comm,
      {.read_phase = "collective_fe_vector_capture_owned_read_before_replication",
       .row_outside_chunk =
           "[svMultiPhysics::Application] Collective FE-vector owned "
           "read escaped its fixed global chunk.",
       .requires_mpi =
           "[svMultiPhysics::Application] Distributed collective FE-vector "
           "capture requires MPI.",
       .one_owner =
           "[svMultiPhysics::Application] Collective FE-vector capture "
           "requires exactly one backend owner for every FE row."},
      [&](std::size_t, GlobalIndex relative_begin, std::span<const Real> chunk) {
        std::copy(chunk.begin(), chunk.end(),
                  values.begin() + static_cast<std::ptrdiff_t>(relative_begin));
      });
  if (owned_rows_read != read.rows.size()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Collective FE-vector capture did "
        "not consume every backend-owned row.");
  }
  return values;
}

std::vector<Real> captureFeOrderedVectorCollectively(
    const SystemStateView& state,
    const CollectiveCommunicator& comm)
{
  if (state.u_vector != nullptr) {
    auto* solution =
        const_cast<svmp::FE::backends::GenericVector*>(state.u_vector);
    return captureFeOrderedVectorCollectively(*solution, comm);
  }
  if (!state.u.empty()) {
    return std::vector<svmp::FE::Real>(state.u.begin(), state.u.end());
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] Could not collectively gather FE-ordered state values.");
}

FieldSliceSnapshot captureFieldSlicesCollectively(
    const FESystem& system,
    std::span<const FieldId> fields,
    const backends::GenericVector& state,
    const CollectiveCommunicator& comm,
    const FieldSliceTexts& texts)
{
  FieldSliceSnapshot captured;
  std::exception_ptr local_layout_failure;
  try {
    captured.full_state_size = state.size();
    captured.slices = fieldSliceLayout(system, fields, captured.full_state_size, texts);
  } catch (...) {
    local_layout_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(local_layout_failure, comm, texts.layout_phase);
  const auto [minimum_full_state_size, maximum_full_state_size] =
      collectiveMinMaxUint64(static_cast<std::uint64_t>(captured.full_state_size), comm);
  const auto [minimum_slice_count, maximum_slice_count] =
      collectiveMinMaxUint64(static_cast<std::uint64_t>(captured.slices.size()), comm);
  bool exact_layout_agrees =
      minimum_full_state_size == maximum_full_state_size &&
      minimum_slice_count == maximum_slice_count;
  if (minimum_slice_count == maximum_slice_count) {
    // The slice count fixes the schedule of the per-slice reductions: every
    // one runs before a difference is acted on, so all ranks enter the same
    // reductions in the same order.
    for (const auto& slice : captured.slices) {
      const auto [minimum_field, maximum_field] =
          collectiveMinMaxUint64(static_cast<std::uint64_t>(slice.field), comm);
      const auto [minimum_offset, maximum_offset] =
          collectiveMinMaxUint64(static_cast<std::uint64_t>(slice.offset), comm);
      const auto [minimum_count, maximum_count] =
          collectiveMinMaxUint64(static_cast<std::uint64_t>(slice.count), comm);
      exact_layout_agrees = minimum_field == maximum_field &&
                            minimum_offset == maximum_offset &&
                            minimum_count == maximum_count && exact_layout_agrees;
    }
  }
  if (!exact_layout_agrees) {
    throw std::runtime_error(std::string(texts.layout_differs));
  }
  const auto [minimum_layout_revision, maximum_layout_revision] =
      collectiveMinMaxUint64(fieldSliceLayoutRevision(captured), comm);
  if (minimum_layout_revision != maximum_layout_revision) {
    throw std::runtime_error(std::string(texts.layout_digest_differs));
  }

  OwnedRowRead read;
  std::vector<RowRange> ranges;
  std::exception_ptr local_read_preparation_failure;
  try {
    read = prepareOwnedRowRead(
        state, state.size(),
        {.unordered_rows = texts.unordered_rows, .no_read_view = texts.no_read_view});
    ranges.reserve(captured.slices.size());
    for (auto& slice : captured.slices) {
      slice.values.resize(static_cast<std::size_t>(slice.count), Real{0.0});
      ranges.push_back(RowRange{.begin = slice.offset, .count = slice.count});
    }
  } catch (...) {
    local_read_preparation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_read_preparation_failure, comm, texts.read_preparation_phase);

  (void)exchangeOwnedRows(
      read, ranges, comm,
      {.read_phase = texts.read_phase,
       .row_outside_chunk = texts.row_outside_chunk,
       .requires_mpi = texts.capture_requires_mpi,
       .one_owner = texts.one_owner},
      [&](std::size_t range_index, GlobalIndex relative_begin, std::span<const Real> chunk) {
        auto& values = captured.slices[range_index].values;
        for (std::size_t index = 0u; index < chunk.size(); ++index) {
          const auto value = chunk[index];
          if (!std::isfinite(value)) {
            throw std::runtime_error(std::string(texts.non_finite));
          }
          values[static_cast<std::size_t>(relative_begin) + index] = value;
        }
      });
  return captured;
}

void overlayFieldSlices(
    const FESystem& system,
    std::span<const FieldId> fields,
    const FieldSliceSnapshot& snapshot,
    std::span<Real> state,
    const FieldSliceTexts& texts)
{
  if (snapshot.full_state_size < 0 ||
      static_cast<std::size_t>(snapshot.full_state_size) != state.size()) {
    throw std::invalid_argument(std::string(texts.state_size_differs));
  }
  const auto expected = fieldSliceLayout(system, fields, snapshot.full_state_size, texts);
  if (expected.size() != snapshot.slices.size()) {
    throw std::invalid_argument(std::string(texts.stale_coverage));
  }
  for (std::size_t index = 0u; index < expected.size(); ++index) {
    const auto& current = expected[index];
    const auto& captured = snapshot.slices[index];
    if (captured.field != current.field || captured.offset != current.offset ||
        captured.count != current.count ||
        captured.values.size() != static_cast<std::size_t>(captured.count) ||
        !std::all_of(captured.values.begin(), captured.values.end(),
                     [](Real value) { return std::isfinite(value); })) {
      throw std::invalid_argument(std::string(texts.stale_layout));
    }
    std::copy(captured.values.begin(), captured.values.end(),
              state.begin() + static_cast<std::ptrdiff_t>(captured.offset));
  }
}

std::uint64_t fieldSliceSnapshotRevision(
    const OperatorStageMeasurementMetadata& level,
    const FieldSliceSnapshot& snapshot) noexcept
{
  WordDigest revision(kWordsShortBasis);
  revision.append(level.prospective_accepted_step);
  revision.append(level.prospective_attempt);
  revision.append(level.step_start_time);
  revision.append(level.step_end_time);
  revision.append(level.state_time);
  revision.append(level.rate_time);
  for (const auto& [name, value] : level.integrator_parameters) {
    revision.append(value);
  }
  revision.append(static_cast<std::uint64_t>(snapshot.full_state_size));
  revision.append(static_cast<std::uint64_t>(snapshot.slices.size()));
  for (const auto& slice : snapshot.slices) {
    revision.append(static_cast<std::uint64_t>(slice.field));
    revision.append(static_cast<std::uint64_t>(slice.offset));
    revision.append(static_cast<std::uint64_t>(slice.count));
    revision.append(static_cast<std::uint64_t>(slice.values.size()));
    for (const auto value : slice.values) {
      revision.append(value);
    }
  }
  return revision.nonzeroValue();
}

void requireFieldSliceSnapshotConsensus(
    const OperatorStageMeasurementMetadata& level,
    const FieldSliceSnapshot& snapshot,
    const CollectiveCommunicator& comm,
    const FieldSliceTexts& texts)
{
  static_assert(sizeof(Real) == sizeof(std::uint64_t));
  bool exact_metadata_agrees = true;
  const auto compare_word = [&](std::uint64_t word) {
    const auto [minimum, maximum] = collectiveMinMaxUint64(word, comm);
    exact_metadata_agrees = minimum == maximum && exact_metadata_agrees;
  };
  compare_word(level.prospective_accepted_step);
  compare_word(level.prospective_attempt);
  compare_word(canonicalRealWord(level.step_start_time));
  compare_word(canonicalRealWord(level.step_end_time));
  compare_word(canonicalRealWord(level.state_time));
  compare_word(canonicalRealWord(level.rate_time));
  // Every rank holds the same number of parameters: the capture checked the
  // level in a coordinated phase before this consensus.
  for (const auto& [name, value] : level.integrator_parameters) {
    compare_word(canonicalRealWord(value));
  }
  compare_word(static_cast<std::uint64_t>(snapshot.full_state_size));

  const auto [minimum_slice_count, maximum_slice_count] =
      collectiveMinMaxUint64(static_cast<std::uint64_t>(snapshot.slices.size()), comm);
  exact_metadata_agrees =
      minimum_slice_count == maximum_slice_count && exact_metadata_agrees;
  if (minimum_slice_count == maximum_slice_count) {
    for (const auto& slice : snapshot.slices) {
      compare_word(static_cast<std::uint64_t>(slice.field));
      compare_word(static_cast<std::uint64_t>(slice.offset));
      compare_word(static_cast<std::uint64_t>(slice.count));
      compare_word(static_cast<std::uint64_t>(slice.values.size()));
      exact_metadata_agrees =
          slice.count >= 0 &&
          static_cast<std::uint64_t>(slice.count) == slice.values.size() &&
          exact_metadata_agrees;
    }
  }
  if (!exact_metadata_agrees) {
    throw std::runtime_error(std::string(texts.metadata_differs));
  }

  bool exact_values_agree = true;
  for (const auto& slice : snapshot.slices) {
    agreeOnWordChunks(
        slice.values.size(), comm, texts.consensus_requires_mpi,
        [&](std::size_t offset, std::span<std::uint64_t> local) {
          for (std::size_t index = 0u; index < local.size(); ++index) {
            local[index] = canonicalRealWord(slice.values[offset + index]);
          }
        },
        [&](std::size_t, std::span<const std::uint64_t>, std::span<const std::uint64_t> minimum,
            std::span<const std::uint64_t> maximum) {
          exact_values_agree =
              std::equal(minimum.begin(), minimum.end(), maximum.begin()) && exact_values_agree;
          return true;
        });
  }
  if (!exact_values_agree) {
    throw std::runtime_error(std::string(texts.values_differ));
  }

  const auto [minimum_revision, maximum_revision] =
      collectiveMinMaxUint64(fieldSliceSnapshotRevision(level, snapshot), comm);
  if (minimum_revision != maximum_revision) {
    throw std::runtime_error(std::string(texts.digest_differs));
  }
}

std::uint64_t stateRevision(std::span<const Real> state) noexcept
{
  WordDigest revision(kBytesShortBasis);
  revision.append(static_cast<std::uint64_t>(state.size()));
  for (const auto value : state) {
    revision.append(value);
  }
  return revision.nonzeroValue();
}

std::uint64_t collectiveStateRevision(
    std::span<const Real> state,
    const CollectiveCommunicator& comm,
    std::string_view divergence_text)
{
  const auto revision = stateRevision(state);
  requireWordConsensus(std::span<const std::uint64_t>(&revision, 1u), comm, divergence_text);
  return revision;
}

std::uint64_t collectiveFieldRevision(
    const FESystem& system,
    FieldId field,
    std::span<const Real> state,
    const CollectiveCommunicator& comm,
    const FieldRevisionTexts& texts)
{
  const auto offset = system.fieldDofOffset(field);
  const auto count = system.fieldDofHandler(field).getNumDofs();
  if (offset < 0 || count < 0 ||
      static_cast<std::size_t>(offset) > state.size() ||
      static_cast<std::size_t>(count) >
          state.size() - static_cast<std::size_t>(offset)) {
    throw std::runtime_error(std::string(texts.slice_outside_state));
  }
  auto revision = WordDigest::resume(
      kWordsShortBasis,
      collectiveStateRevision(
          state.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(count)),
          comm,
          texts.divergence));
  revision.append(static_cast<std::uint64_t>(static_cast<std::int64_t>(field)));
  return revision.nonzeroValue();
}

void assignFeOrderedVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    std::span<const svmp::FE::Real> values,
    const CollectiveCommunicator& comm)
{
  std::unique_ptr<svmp::FE::assembly::GlobalSystemView> view;
  std::span<svmp::FE::Real> local_values;
  std::vector<svmp::FE::GlobalIndex> owned_rows;
  std::vector<svmp::FE::Real> owned_values;
  std::exception_ptr local_failure;
  try {
    if (solution.size() < 0 ||
        static_cast<std::size_t>(solution.size()) != values.size()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Postaccept maintenance assignment "
          "found a vector/checkpoint size mismatch.");
    }
    view = solution.createAssemblyView();
    if (view) {
      owned_rows = solution.ownedGlobalRows();
      const bool owned_rows_valid = std::adjacent_find(
          owned_rows.begin(),
          owned_rows.end(),
          [](svmp::FE::GlobalIndex left,
             svmp::FE::GlobalIndex right) {
            return left >= right;
          }) == owned_rows.end() &&
          std::all_of(
              owned_rows.begin(),
              owned_rows.end(),
              [&](svmp::FE::GlobalIndex row) {
                return row >= 0 && row < solution.size();
              });
      if (!owned_rows_valid) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Postaccept maintenance assignment "
            "requires strictly ordered, unique, in-range owned vector rows.");
      }
      owned_values.reserve(owned_rows.size());
      for (const auto row : owned_rows) {
        owned_values.push_back(
            values[static_cast<std::size_t>(row)]);
      }
      view->beginAssemblyPhase();
    } else {
      local_values = solution.localSpan();
      if (local_values.size() != values.size()) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Postaccept maintenance rollback "
            "could not obtain a complete local vector span.");
      }
    }
  } catch (...) {
    local_failure = std::current_exception();
  }
  requireCollectivePhase(
      local_failure,
      comm,
      kRecoveryPhaseFailure,
      "restore_vector_prepare_before_assembly");

  local_failure = nullptr;
  try {
    if (view) {
      constexpr std::size_t chunk_size = 4096u;
      for (std::size_t offset = 0u;
           offset < owned_rows.size(); offset += chunk_size) {
        const auto chunk =
            std::min(chunk_size, owned_rows.size() - offset);
        view->setVectorEntries(
            std::span<const svmp::FE::GlobalIndex>(
                owned_rows.data() + offset, chunk),
            std::span<const svmp::FE::Real>(
                owned_values.data() + offset, chunk));
      }
    } else {
      std::copy(values.begin(), values.end(), local_values.begin());
    }
  } catch (...) {
    local_failure = std::current_exception();
  }
  requireCollectivePhase(
      local_failure,
      comm,
      kRecoveryPhaseFailure,
      "restore_vector_values_before_assembly_flush");

  if (view) {
    local_failure = nullptr;
    try {
      view->endAssemblyPhase();
    } catch (...) {
      local_failure = std::current_exception();
    }
    requireCollectivePhase(
        local_failure,
        comm,
        kRecoveryPhaseFailure,
        "restore_vector_assembly_flush_before_finalize");

    local_failure = nullptr;
    try {
      view->finalizeAssembly();
    } catch (...) {
      local_failure = std::current_exception();
    }
    requireCollectivePhase(
        local_failure,
        comm,
        kRecoveryPhaseFailure,
        "restore_vector_finalize_before_ghost_update");
  }

  local_failure = nullptr;
  try {
    solution.updateGhosts();
  } catch (...) {
    local_failure = std::current_exception();
  }
  requireCollectivePhase(
      local_failure,
      comm,
      kRecoveryPhaseFailure,
      "restore_vector_ghost_update_complete");
}

double collectiveMaxAbsDifference(std::span<const Real> left,
                                  std::span<const Real> right,
                                  const CollectiveCommunicator& comm)
{
  const double local = maxAbsDifference(left, right);

#if FE_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm.native());
    return global;
  }
#else
  (void)comm;
#endif

  return local;
}

std::vector<std::uint64_t> collectiveGatherWords(
    std::span<const std::uint64_t> local,
    const CollectiveCommunicator& comm,
    std::string_view purpose)
{
  if (!comm.isParallel()) return {local.begin(), local.end()};
#if FE_HAS_MPI
  std::vector<int> counts, displacements;
  std::vector<std::uint64_t> gathered;
  std::exception_ptr failure;
  try {
    counts.resize(static_cast<std::size_t>(comm.size()));
    displacements.resize(counts.size());
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, purpose);
  const int count = local.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())
                        ? static_cast<int>(local.size()) : -1;
  MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, comm.native());
  int total = 0;
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (counts[rank] < 0 || counts[rank] > std::numeric_limits<int>::max() - total) {
      throw std::runtime_error(std::string(purpose) + " exceeds MPI gather count limits.");
    }
    displacements[rank] = total;
    total += counts[rank];
  }
  try {
    gathered.resize(static_cast<std::size_t>(total));
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, purpose);
  MPI_Allgatherv(local.data(), count, MPI_UINT64_T, gathered.data(), counts.data(),
                 displacements.data(), MPI_UINT64_T, comm.native());
  return gathered;
#else
  throw std::runtime_error(std::string(purpose) + " requires MPI in a parallel run.");
#endif
}

std::vector<std::size_t> collectiveIndexUnion(
    std::vector<std::size_t> local_indices,
    std::size_t upper_bound,
    const CollectiveCommunicator& comm,
    std::string_view purpose)
{
  std::sort(local_indices.begin(), local_indices.end());
  local_indices.erase(
      std::unique(local_indices.begin(), local_indices.end()),
      local_indices.end());
  bool index_out_of_range =
      !local_indices.empty() && local_indices.back() >= upper_bound;
#if FE_HAS_MPI
  if (comm.isParallel()) {
    const int local_invalid = index_out_of_range ? 1 : 0;
    int any_invalid = 0;
    MPI_Allreduce(&local_invalid,
                  &any_invalid,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm.native());
    index_out_of_range = any_invalid != 0;
  }
#endif
  if (index_out_of_range) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] " + std::string(purpose) +
        " contains an out-of-range local index.");
  }

#if FE_HAS_MPI
  if (comm.isParallel()) {
    std::vector<std::uint64_t> local_values;
    std::exception_ptr failure;
    try {
      local_values.assign(local_indices.begin(), local_indices.end());
    } catch (...) {
      failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, purpose);
    const auto gathered = collectiveGatherWords(local_values, comm, purpose);
    local_indices.clear();
    local_indices.reserve(gathered.size());
    for (const auto value : gathered) {
      if (value >= static_cast<std::uint64_t>(upper_bound) ||
          value >
              static_cast<std::uint64_t>(
                  std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] " + std::string(purpose) +
            " contains an out-of-range communicator index.");
      }
      local_indices.push_back(static_cast<std::size_t>(value));
    }
    std::sort(local_indices.begin(), local_indices.end());
    local_indices.erase(
        std::unique(local_indices.begin(), local_indices.end()),
        local_indices.end());
  }
#else
  (void)comm;
#endif
  return local_indices;
}

void scatterFeOrderedSolution(
    backends::GenericVector& solution,
    std::span<const Real> values)
{
  if (static_cast<std::size_t>(solution.size()) != values.size()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Cannot scatter FE-ordered solution values with mismatched size.");
  }

  auto view = solution.createAssemblyView();
  if (!view) {
    auto span = solution.localSpan();
    if (span.size() != values.size()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Could not scatter FE-ordered solution values.");
    }
    std::copy(values.begin(), values.end(), span.begin());
    solution.updateGhosts();
    return;
  }

  constexpr svmp::FE::GlobalIndex chunk_size = 4096;
  std::vector<svmp::FE::GlobalIndex> dofs;
  dofs.reserve(static_cast<std::size_t>(std::min(solution.size(), chunk_size)));
  view->beginAssemblyPhase();
  for (svmp::FE::GlobalIndex offset = 0; offset < solution.size();
       offset += chunk_size) {
    const auto chunk =
        std::min<svmp::FE::GlobalIndex>(chunk_size, solution.size() - offset);
    dofs.resize(static_cast<std::size_t>(chunk));
    for (svmp::FE::GlobalIndex i = 0; i < chunk; ++i) {
      dofs[static_cast<std::size_t>(i)] = offset + i;
    }
    view->setVectorEntries(
        std::span<const svmp::FE::GlobalIndex>(dofs.data(), dofs.size()),
        values.subspan(static_cast<std::size_t>(offset),
                       static_cast<std::size_t>(chunk)));
  }
  view->endAssemblyPhase();
  view->finalizeAssembly();
  solution.updateGhosts();
}

interfaces::LevelSetGeometryOwnershipCollective ownershipCollective(
    const CollectiveCommunicator& comm)
{
  svmp::FE::interfaces::LevelSetGeometryOwnershipCollective collective;
  collective.rank = comm.rank();
  collective.size = comm.size();
  collective.all_gather_owned_rule_identity_values =
      [comm](std::span<const std::uint64_t> local_values) {
        return collectiveGatherWords(local_values, comm, "Level-set snapshot ownership");
      };
  collective.all_gather_revision_values =
      collective.all_gather_owned_rule_identity_values;
  return collective;
}

std::uint64_t collectiveConstraintSemanticsKey(
    const svmp::FE::systems::FESystem& system,
    const CollectiveCommunicator& comm)
{
  const auto local =
      svmp::FE::constraints::constraintSemanticFingerprint(
          system.constraints());
  const std::array<std::uint64_t, 4> local_words{
      local.hash_a,
      local.hash_b,
      local.line_count,
      local.entry_count,
  };
  const auto collective = ownershipCollective(comm);
  const auto global_words = collective.all_gather_revision_values(
      std::span<const std::uint64_t>(
          local_words.data(), local_words.size()));

  // A printed key: its configuration never changes.
  WordDigest key(kWordsShortBasis);
  key.append(static_cast<std::uint64_t>(comm.size()));
  key.append(static_cast<std::uint64_t>(global_words.size()));
  for (const auto word : global_words) {
    key.append(word);
  }
  return key.nonzeroValue();
}

namespace {

/// @p select()'s communicator when MPI is initialized and not finalized and
/// it is not null; a single rank otherwise.
template <class Select>
CollectiveCommunicator activeCommunicatorOf([[maybe_unused]] Select&& select)
{
#if FE_HAS_MPI
  int initialized = 0;
  int finalized = 0;
  MPI_Initialized(&initialized);
  if (initialized != 0) {
    MPI_Finalized(&finalized);
  }
  if (initialized != 0 && finalized == 0) {
    const MPI_Comm communicator = select();
    if (communicator != MPI_COMM_NULL) {
      return CollectiveCommunicator(communicator);
    }
  }
#endif
  return {};
}

} // namespace

CollectiveCommunicator activeCollectiveCommunicator(const FESystem& system)
{
#if FE_HAS_MPI
  return activeCommunicatorOf([&system] { return system.activeMpiCommunicator(); });
#else
  (void)system;
  return {};
#endif
}

CollectiveCommunicator activeCollectiveCommunicator(const dofs::DofHandler& dofs)
{
#if FE_HAS_MPI
  return activeCommunicatorOf([&dofs] { return dofs.mpiComm(); });
#else
  (void)dofs;
  return {};
#endif
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
svmp::MeshComm activeMeshCommunicator(const FESystem& system)
{
#if defined(MESH_HAS_MPI) && FE_HAS_MPI
  return svmp::MeshComm(system.activeMpiCommunicator());
#else
  (void)system;
  return svmp::MeshComm::self();
#endif
}
#endif

} // namespace systems
} // namespace FE
} // namespace svmp
