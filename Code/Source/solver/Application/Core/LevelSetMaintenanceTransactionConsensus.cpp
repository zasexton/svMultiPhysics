#include "Application/Core/LevelSetMaintenanceTransactionConsensus.h"

#include "Application/Core/ApplicationDriver.h"
#include "FE/Core/LogRecord.h"
#include "FE/Core/WordDigest.h"
#include "FE/LevelSet/LevelSetMaintenanceSchedule.h"
#include "FE/Systems/SystemCollectives.h"
#include "Mesh/Core/MeshComm.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef MESH_HAS_MPI
#include <mpi.h>
#endif

namespace application::core {
namespace {

using svmp::FE::CanonicalWords;
using svmp::FE::appendCanonicalFixedOptional;
using svmp::FE::appendCanonicalOptional;
using svmp::FE::appendCanonicalReal;
using svmp::FE::appendCanonicalSequence;
using svmp::FE::appendCanonicalSignExtended;
using svmp::FE::appendCanonicalWord;

void appendFunctional(
    CanonicalWords& words,
    const LevelSetAuthoritativeFunctionalValue& value)
{
  appendCanonicalSignExtended(words, value.interface_marker);
  appendCanonicalWord(words, value.snapshot_revision);
  appendCanonicalWord(words, value.mesh_topology_revision);
  appendCanonicalWord(words, value.cut_topology_revision);
  appendCanonicalReal(words, value.active_measure);
  appendCanonicalReal(words, value.liquid_gas_area);
  appendCanonicalReal(words, value.wetted_wall_area);
  appendCanonicalReal(words, value.contact_measure);
  appendCanonicalReal(words, value.surface_energy);
  appendCanonicalReal(words, value.young_wall_energy);
  appendCanonicalReal(words, value.volume_constraint_potential);
  appendCanonicalReal(words, value.total_potential);
  appendCanonicalFixedOptional(words, value.kinetic_energy, 0.0);
  appendCanonicalFixedOptional(words, value.gravitational_energy, 0.0);
  appendCanonicalFixedOptional(
      words, value.gravitational_potential_power, 0.0);
  appendCanonicalFixedOptional(
      words, value.surface_wall_potential_power, 0.0);
  appendCanonicalFixedOptional(
      words, value.volume_constraint_potential_power, 0.0);
  appendCanonicalFixedOptional(
      words, value.bulk_viscous_dissipation_rate, 0.0);
  appendCanonicalFixedOptional(words, value.external_pressure_power, 0.0);
  appendCanonicalFixedOptional(words, value.modeled_stored_energy, 0.0);
}

void appendTransaction(
    CanonicalWords& words,
    const LevelSetMaintenanceWorkTransaction& transaction)
{
  appendCanonicalWord(words, transaction.transaction_id);
  appendCanonicalWord(words, transaction.step);
  appendCanonicalWord(words, transaction.attempt);
  appendCanonicalReal(words, transaction.time);
  appendCanonicalReal(words, transaction.dt);
  appendCanonicalSignExtended(words, transaction.declared_stage);
  appendCanonicalFixedOptional(words, transaction.extension_map_revision, 0);
}

void appendRow(
    CanonicalWords& words,
    const LevelSetMaintenanceWorkRow& row)
{
  appendCanonicalWord(words, row.transaction_id);
  appendCanonicalSignExtended(words, row.status);
  appendCanonicalSignExtended(words, row.substage);
  appendCanonicalWord(words, row.step);
  appendCanonicalWord(words, row.attempt);
  appendCanonicalReal(words, row.time);
  appendCanonicalReal(words, row.dt);
  appendCanonicalWord(words, row.algebraic_state_revision_before);
  appendCanonicalWord(words, row.algebraic_state_revision_after);
  appendCanonicalWord(words, row.snapshot_set_revision_before);
  appendCanonicalWord(words, row.snapshot_set_revision_after);
  appendCanonicalWord(words, row.mesh_topology_set_revision_before);
  appendCanonicalWord(words, row.mesh_topology_set_revision_after);
  appendCanonicalWord(words, row.cut_topology_set_revision_before);
  appendCanonicalWord(words, row.cut_topology_set_revision_after);
  appendCanonicalFixedOptional(words, row.extension_map_revision_before, 0);
  appendCanonicalFixedOptional(words, row.extension_map_revision_after, 0);
  appendCanonicalSignExtended(words, row.declared_stage);
  appendCanonicalSequence(words, row.before, appendFunctional);
  appendCanonicalSequence(words, row.after, appendFunctional);
  appendCanonicalReal(words, row.numerical_work);
  appendCanonicalReal(words, row.accepted_numerical_work);
  appendCanonicalFixedOptional(
      words, row.modeled_energy_numerical_work, 0.0);
  appendCanonicalFixedOptional(
      words, row.accepted_modeled_energy_numerical_work, 0.0);
}

CanonicalWords canonicalActiveTransaction(
    const LevelSetMaintenanceWorkLedger& ledger,
    std::span<const std::uint64_t> commit_state_words)
{
  CanonicalWords words;
  words.reserve(
      32u + 80u * ledger.trialRows().size() +
      commit_state_words.size());
  appendCanonicalWord(words, 1u);
  appendCanonicalOptional(
      words, ledger.activeTransaction(), appendTransaction);
  appendCanonicalSequence(words, ledger.trialRows(), appendRow);
  appendCanonicalSequence(words, commit_state_words, appendCanonicalWord);
  return words;
}

} // namespace

namespace {

// The agreement and its report text are in
// FE/LevelSet/LevelSetMaintenanceSchedule.
bool canonicalWordsAgree(
    std::span<const std::uint64_t> local_words,
    const svmp::MeshComm& comm,
    std::string_view context)
{
#ifdef MESH_HAS_MPI
  return svmp::FE::level_set::collectiveLevelSetMaintenanceCanonicalWordsAgree(
      local_words,
      svmp::FE::systems::CollectiveCommunicator(
          comm.native(), static_cast<int>(comm.rank()), comm.size()),
      context);
#else
  return svmp::FE::level_set::collectiveLevelSetMaintenanceCanonicalWordsAgree(
      local_words, svmp::FE::systems::CollectiveCommunicator{}, context);
#endif
}

} // namespace

bool collectiveLevelSetMaintenanceCanonicalWordsAgree(
    std::span<const std::uint64_t> local_words,
    const svmp::MeshComm& comm)
{
  return canonicalWordsAgree(local_words, comm, "canonical_words");
}

LevelSetMaintenanceTransactionDecision
collectiveLevelSetMaintenanceTransactionDecision(
    const LevelSetMaintenanceWorkLedger& ledger,
    bool local_invariants_satisfied,
    const svmp::MeshComm& comm,
    std::span<const std::uint64_t> local_commit_state_words)
{
  const bool local_transaction_active =
      ledger.activeTransaction() != nullptr;
  if (!comm.is_parallel()) {
    return local_transaction_active && local_invariants_satisfied
        ? LevelSetMaintenanceTransactionDecision::Commit
        : LevelSetMaintenanceTransactionDecision::Reject;
  }

#ifdef MESH_HAS_MPI
  std::vector<std::uint64_t> words;
  std::string context;
  bool local_canonical_prepared = true;
  try {
    words = canonicalActiveTransaction(
        ledger, local_commit_state_words);
    context =
        "transaction_decision commit_state_offset=" +
        std::to_string(words.size() - local_commit_state_words.size()) +
        " commit_state_words=" +
        std::to_string(local_commit_state_words.size());
  } catch (...) {
    local_canonical_prepared = false;
  }

  // Prepare every variable-size canonical payload before the first
  // collective.  Allocating it after ranks have entered the flag reduction
  // can strand peers in the subsequent word comparison if one rank throws.
  const int local_flags[3]{
      local_transaction_active ? 1 : 0,
      local_invariants_satisfied ? 1 : 0,
      local_canonical_prepared ? 1 : 0,
  };
  int global_flags[3]{0, 0, 0};
  MPI_Allreduce(
      local_flags,
      global_flags,
      3,
      MPI_INT,
      MPI_MIN,
      comm.native());

  if (global_flags[0] == 0 || global_flags[1] == 0 ||
      global_flags[2] == 0) {
    if (local_flags[0] == 0 || local_flags[1] == 0 ||
        local_flags[2] == 0) {
      try {
        // Every rejecting rank prints it (the logger names the rank); a
        // warning, so stderr as before.
        svmp::FE::logRecord(
            svmp::FE::LogRecord("LevelSetMaintenanceTransactionConsensus",
                                "transaction rejected locally",
                                svmp::FE::LogLevel::WARNING)
                .diagnostic("maintenance_consensus_local_rejection")
                .boolean("transaction_active", local_flags[0] != 0)
                .boolean("invariants_satisfied", local_flags[1] != 0)
                .boolean("canonical_prepared", local_flags[2] != 0));
      } catch (...) {
      }
    }
    return LevelSetMaintenanceTransactionDecision::Reject;
  }
  const bool identical = canonicalWordsAgree(words, comm, context);
  return identical
      ? LevelSetMaintenanceTransactionDecision::Commit
      : LevelSetMaintenanceTransactionDecision::Reject;
#else
  return local_transaction_active && local_invariants_satisfied
      ? LevelSetMaintenanceTransactionDecision::Commit
      : LevelSetMaintenanceTransactionDecision::Reject;
#endif
}

} // namespace application::core
