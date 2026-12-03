/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_BACKENDS_FSILS_SHARED_H
#define SVMP_FE_BACKENDS_FSILS_SHARED_H

#include "Core/Types.h"

#include "Backends/Interfaces/DofPermutation.h"
#include "Backends/FSILS/liner_solver/fils_struct.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace svmp {
namespace FE {
namespace backends {

/**
 * @brief Process-unique stamp for FSILS layouts and matrix layout revisions.
 *
 * Assembly caches resolved insertion slots under a layout handle (the address
 * of the FsilsShared object) and a revision.  A destroyed layout's address can
 * be reused by a new layout with a different structure, so revisions must
 * never repeat across objects; a per-object counter starting at the same value
 * would let a cache keyed on a recycled address accept stale slots.
 */
[[nodiscard]] inline std::uint64_t nextFsilsLayoutStamp() noexcept
{
    static std::atomic<std::uint64_t> stamp{0};
    return stamp.fetch_add(1u, std::memory_order_relaxed) + 1u;
}

/**
 * @brief Shared FSILS layout/communication metadata for a matrix/vector pair.
 *
 * FSILS uses a node-based overlap model: each rank stores a local node set
 * (owned + ghost), and shared nodes appear on multiple ranks. The FSILS
 * `lhs` object contains the MPI communication plans and the internal
 * permutation (`lhs.map`) used by the solver.
 *
 * FE stores vectors in the "old" local node ordering (before FSILS reorders
 * nodes for overlap bookkeeping). FSILS internally maps to its ordering as
 * needed.
 */
struct FsilsShared final {
    /// Process-unique identity of this layout (see nextFsilsLayoutStamp()).
    std::uint64_t layout_stamp{nextFsilsLayoutStamp()};
    GlobalIndex global_dofs{0}; ///< Global DOF count (= dof * gnNo)
    int dof{1};                 ///< DOFs per node (block size)
    int gnNo{0};                ///< Global node count

    // Old local node ordering (before FSILS reordering).
    int owned_node_start{0};   ///< First owned global node ID (inclusive)
    int owned_node_count{0};   ///< Number of owned nodes
    // Optional explicit owned-node list. When non-empty, owned nodes are not representable as a single contiguous
    // global-node range (owned_node_start/owned_node_count). The list must be sorted unique and its size must equal
    // owned_node_count.
    std::vector<int> owned_nodes{};
    std::vector<int> ghost_nodes{}; ///< Sorted global node IDs for ghost nodes

    // Flat O(1) lookup table: global_node -> old local index (-1 if not present).
    // Size = gnNo when populated. Enables O(1) globalNodeToOld() instead of O(log n) binary search.
    std::vector<int> global_to_old_{};

    // Direct global-node -> internal-node lookup for hot matrix/vector paths.
    std::vector<int> global_to_internal_{};

    // Inverse permutation for convenience: old_of_internal[internal] = old.
    std::vector<int> old_of_internal{};

    // Optional global DOF permutation: FE ordering -> FSILS node-block ordering.
    std::shared_ptr<const DofPermutation> dof_permutation{};

    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    
    // Setup-time per-row lookup tables mapping (row_internal, col_internal) to the
    // base offset of the corresponding dof x dof block in the FSILS values array.
    // Each row uses an open-addressed table with a power-of-two capacity, allowing
    // fast mask-based lookup in the hot assembly path.
    std::vector<int> block_lookup_row_ptr_{};
    std::vector<int> block_lookup_row_mask_{};
    std::vector<int> block_lookup_cols_{};
    std::vector<GlobalIndex> block_lookup_base_{};

    [[nodiscard]] int localNodeCount() const noexcept { return lhs.nNo; }

    /// Build the flat O(1) lookup table from owned/ghost node lists.
    void buildGlobalToOldTable()
    {
        if (gnNo <= 0) return;
        global_to_old_.assign(static_cast<std::size_t>(gnNo), -1);
        if (!owned_nodes.empty()) {
            for (int i = 0; i < static_cast<int>(owned_nodes.size()); ++i) {
                const auto idx = static_cast<std::size_t>(owned_nodes[static_cast<std::size_t>(i)]);
                if (idx < global_to_old_.size()) {
                    global_to_old_[idx] = i;
                }
            }
        } else {
            for (int i = 0; i < owned_node_count; ++i) {
                const auto idx = static_cast<std::size_t>(owned_node_start + i);
                if (idx < global_to_old_.size()) {
                    global_to_old_[idx] = i;
                }
            }
        }
        for (int i = 0; i < static_cast<int>(ghost_nodes.size()); ++i) {
            const auto idx = static_cast<std::size_t>(ghost_nodes[static_cast<std::size_t>(i)]);
            if (idx < global_to_old_.size()) {
                global_to_old_[idx] = owned_node_count + i;
            }
        }
    }

    /// Build direct global-node -> internal-node lookup after lhs.map is available.
    void buildGlobalToInternalTable()
    {
        if (gnNo <= 0) return;
        global_to_internal_.assign(static_cast<std::size_t>(gnNo), -1);
        for (int old = 0; old < lhs.nNo; ++old) {
            const int global_node = oldToGlobalNode(old);
            if (global_node < 0 || static_cast<std::size_t>(global_node) >= global_to_internal_.size()) {
                continue;
            }
            global_to_internal_[static_cast<std::size_t>(global_node)] = lhs.map(old);
        }
    }

    [[nodiscard]] int globalNodeToOld(int global_node) const noexcept
    {
        // Fast path: O(1) flat lookup table.
        if (!global_to_old_.empty()) {
            if (global_node < 0 || static_cast<std::size_t>(global_node) >= global_to_old_.size()) {
                return -1;
            }
            return global_to_old_[static_cast<std::size_t>(global_node)];
        }

        // Fallback: O(log n) binary search (used only if table not yet built).
        if (!owned_nodes.empty()) {
            const auto it = std::lower_bound(owned_nodes.begin(), owned_nodes.end(), global_node);
            if (it != owned_nodes.end() && *it == global_node) {
                return static_cast<int>(it - owned_nodes.begin());
            }
        } else if (global_node >= owned_node_start && global_node < owned_node_start + owned_node_count) {
            return global_node - owned_node_start;
        }

        const auto it = std::lower_bound(ghost_nodes.begin(), ghost_nodes.end(), global_node);
        if (it == ghost_nodes.end() || *it != global_node) {
            return -1;
        }
        return owned_node_count + static_cast<int>(it - ghost_nodes.begin());
    }

    [[nodiscard]] int globalNodeToInternal(int global_node) const noexcept
    {
        if (!global_to_internal_.empty()) {
            if (global_node < 0 || static_cast<std::size_t>(global_node) >= global_to_internal_.size()) {
                return -1;
            }
            return global_to_internal_[static_cast<std::size_t>(global_node)];
        }

        const int old = globalNodeToOld(global_node);
        if (old < 0 || old >= lhs.nNo) {
            return -1;
        }
        return lhs.map(old);
    }

    [[nodiscard]] int oldToGlobalNode(int old) const noexcept
    {
        if (old < 0) {
            return -1;
        }
        if (old < owned_node_count) {
            if (!owned_nodes.empty()) {
                const auto idx = static_cast<std::size_t>(old);
                if (idx >= owned_nodes.size()) {
                    return -1;
                }
                return owned_nodes[idx];
            }
            return owned_node_start + old;
        }

        const auto ghost_idx = static_cast<std::size_t>(old - owned_node_count);
        if (ghost_idx >= ghost_nodes.size()) {
            return -1;
        }
        return ghost_nodes[ghost_idx];
    }

    void requireCompleteVectorPermutation() const
    {
        if (!dof_permutation || dof_permutation->empty()) return;
        const auto count = static_cast<std::size_t>(global_dofs);
        FE_THROW_IF(dof_permutation->forward.size() != count || dof_permutation->inverse.size() != count,
                    InvalidArgumentException, "FSILS vector FE/backend permutation is incomplete");
    }

    /// Map an old-local owned or ghost node with a complete vector permutation.
    [[nodiscard]] GlobalIndex publicRow(int old, int component) const
    {
        const int node = oldToGlobalNode(old);
        FE_THROW_IF(node < 0 || node >= gnNo || component < 0 || component >= dof, InvalidArgumentException,
                    "FSILS vector node or component has no valid mapping");
        const GlobalIndex backend = static_cast<GlobalIndex>(node) * dof + component;
        FE_THROW_IF(backend < 0 || backend >= global_dofs, InvalidArgumentException,
                    "FSILS vector backend row is out of range");
        if (!dof_permutation || dof_permutation->empty()) return backend;
        const auto row = dof_permutation->inverse.at(static_cast<std::size_t>(backend));
        FE_THROW_IF(row < 0 || row >= global_dofs ||
                    dof_permutation->forward.at(static_cast<std::size_t>(row)) != backend, InvalidArgumentException,
                    "FSILS vector FE/backend permutation does not round-trip");
        return row;
    }

    [[nodiscard]] GlobalIndex blockBase(int row_internal, int col_internal) const noexcept
    {
        if (row_internal < 0 || col_internal < 0 || row_internal >= lhs.nNo || col_internal >= lhs.nNo) {
            return INVALID_GLOBAL_INDEX;
        }
        if (block_lookup_row_ptr_.empty() || block_lookup_row_mask_.empty()) {
            return INVALID_GLOBAL_INDEX;
        }

        const int row_begin = block_lookup_row_ptr_[static_cast<std::size_t>(row_internal)];
        const int row_end = block_lookup_row_ptr_[static_cast<std::size_t>(row_internal + 1)];
        if (row_end <= row_begin) {
            return INVALID_GLOBAL_INDEX;
        }

        const int mask = block_lookup_row_mask_[static_cast<std::size_t>(row_internal)];
        if (mask < 0) {
            return INVALID_GLOBAL_INDEX;
        }

        int slot = col_internal & mask;
        for (int probe = 0; probe <= mask; ++probe) {
            const int idx = row_begin + slot;
            const int stored_col = block_lookup_cols_[static_cast<std::size_t>(idx)];
            if (stored_col == col_internal) {
                return block_lookup_base_[static_cast<std::size_t>(idx)];
            }
            if (stored_col == -1) {
                return INVALID_GLOBAL_INDEX;
            }
            slot = (slot + 1) & mask;
        }
        return INVALID_GLOBAL_INDEX;
    }
};

} // namespace backends
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_BACKENDS_FSILS_SHARED_H
