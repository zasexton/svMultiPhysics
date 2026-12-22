/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#pragma once

/**
 * @file LevelSetContactCellConstraint.h
 * @ingroup fe_level_set
 * @brief Identity of one accepted contact cell of a level-set interface, and
 *        the texts of the refusals of the constraints of a snapshot's
 *        contact rules.
 */

#include "Core/Types.h"

#include <cstdint>

namespace svmp {
namespace FE {
namespace level_set {

/**
 * @brief One parent cell of an accepted contact rule on a contact boundary.
 *
 * Maintenance that preserves the accepted contact rules keeps the coefficients
 * of these parent cells fixed during geometry reconciliation.
 *
 * The parent identity is partition independent.  A caller may hold only the
 * locally owned records; consumers form one sorted, duplicate-free
 * communicator snapshot before using them.
 */
struct LevelSetContactCellConstraint {
    int interface_marker{-1};
    int boundary_marker{-1};
    GlobalIndex parent_cell_global_id{INVALID_GLOBAL_INDEX};
    std::uint64_t geometry_revision{0u};
};

/// The texts of the constraints of a snapshot's owned contact rules
/// (snapshotContactRuleConstraints), each thrown as std::runtime_error on
/// every rank of its communicator.
struct ContactRuleConstraintTexts {
    /// A selected rule has no partition-independent parent cell on some rank.
    const char* parent_identity{nullptr};
    /// A selected rule gives no constraint on some rank
    /// (makeAcceptedSnapshotContactConstraint); "." or ": " and that rank's
    /// last refusal follow it.
    const char* stale_rule{nullptr};
    /// The source canonicalizeAcceptedContactConstraints names.
    const char* canonical_source{nullptr};
};

} // namespace level_set
} // namespace FE
} // namespace svmp
