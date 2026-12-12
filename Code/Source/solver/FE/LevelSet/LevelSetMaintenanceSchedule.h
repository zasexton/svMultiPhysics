/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_LEVELSET_LEVELSETMAINTENANCESCHEDULE_H
#define SVMP_FE_LEVELSET_LEVELSETMAINTENANCESCHEDULE_H

/**
 * @file LevelSetMaintenanceSchedule.h
 * @brief Canonical words of level-set maintenance schedules and their exact
 *        agreement across ranks.
 *
 * Maintenance decisions that every rank must take identically (the request
 * schedule, the phase-graph identity, the staged candidate provenance) are
 * written as sequences of 64-bit words in a fixed order and compared exactly
 * across the communicator; nothing is hashed.  Reals enter by their bit
 * patterns, strings by their length and bytes.
 */

#include "Core/Types.h"
#include "Core/WordDigest.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {

namespace systems {
class CollectiveCommunicator;
} // namespace systems

namespace level_set {

/// Canonical words of a maintenance request schedule; supported is false
/// when a request cannot be represented.
// Moved from Application/Core/ApplicationDriver.cpp (lines 3615-3618 at 7d9ddc8a)
// with bodies, messages and collective order unchanged.
struct CanonicalLevelSetMaintenanceSchedule {
  std::vector<std::uint64_t> words{};
  bool supported{true};
};

/**
 * @brief Exact all-rank agreement of canonical maintenance words.
 *
 * systems::collectiveCanonicalWordsAgree with the level-set maintenance
 * report ("[svMultiPhysics::Application] ... Level-set maintenance canonical
 * words disagree diagnostic=maintenance_consensus_word_disagreement").
 * Returns true without communicating on a single rank.  Collective over
 * @p comm.
 */
[[nodiscard]] bool collectiveLevelSetMaintenanceCanonicalWordsAgree(
    std::span<const std::uint64_t> local_words,
    const systems::CollectiveCommunicator& comm,
    std::string_view context = "canonical_words");

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_LEVELSETMAINTENANCESCHEDULE_H
