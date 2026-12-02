/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_DOFS_PLANARMATERIALP1LAYOUT_H
#define SVMP_FE_DOFS_PLANARMATERIALP1LAYOUT_H

#include "Dofs/LinearEdgeTrace.h"
#include "Systems/SystemCollectives.h"

#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace svmp::FE::assembly
{
class IMeshAccess;
}
namespace svmp::FE::interfaces
{
class PlanarMaterialCut;
}

namespace svmp::FE::dofs
{
/// A component of one background vertex's negative-material star. The
/// anchor is the smallest (global parent, negative-region ordinal) in it.
struct PlanarMaterialP1Key {
    GlobalIndex vertex_global_id;
    GlobalIndex anchor_parent_global_id;
    LocalIndex anchor_region_index;
    auto operator<=>(const PlanarMaterialP1Key&) const = default;
};

class PlanarMaterialP1Layout
{
  public:
    using Rows = std::array<GlobalIndex, 3>;

    /// True for the frozen local producer from which these regional rows were built.
    [[nodiscard]] bool matchesCut(const interfaces::PlanarMaterialCut& cut) const;

    /// Distributed owner charts and connected regional numbering from the layout build.
    [[nodiscard]] std::uint64_t receivingChartDigest() const noexcept { return receiving_chart_digest_; }

    /// Incident wet regions on each locally visible (global parent, local facet).
    /// Only a positive-length trace contributes to an exterior condition.
    [[nodiscard]] const LinearEdgeTraces& edgeTraces() const noexcept { return edge_traces_; }

    [[nodiscard]] GlobalIndex numRows() const noexcept { return static_cast<GlobalIndex>(keys_.size()); }
    [[nodiscard]] const PlanarMaterialP1Key& key(GlobalIndex row) const
    {
        return keys_.at(static_cast<std::size_t>(row));
    }
    [[nodiscard]] int owner(GlobalIndex row) const { return owners_.at(static_cast<std::size_t>(row)); }

    /// Exact identity of the scalar rows and their incidence in owner charts.
    /// Every rank in the collective layout has the same words.
    [[nodiscard]] std::vector<std::uint64_t> canonicalVolumeWords() const;

    /// Whole wet components. Each indexed scalar row maps to the smallest row
    /// in its component after joining the three P1 supports of every region.
    /// Identical on every rank, including owners without halo cells.
    [[nodiscard]] std::vector<GlobalIndex> componentRows() const;

    /// P1 rows in the locally visible parent's vertex order, or in its
    /// owner's order for a remote parent. Unknown or inactive IDs throw.
    [[nodiscard]] const Rows& volumeRows(GlobalIndex global_parent, std::uint64_t volume_id) const
    {
        const auto local = permuted_ghosts_.find({global_parent, volume_id});
        return local == permuted_ghosts_.end() ? ownerVolumeRows(global_parent, volume_id) : local->second;
    }
    /// All ranks can gather coefficients for a transported source chart in
    /// the source owner's vertex order, even when a visible ghost is permuted.
    [[nodiscard]] const Rows& ownerVolumeRows(GlobalIndex global_parent, std::uint64_t volume_id) const
    {
        return volumes_.at({global_parent, volume_id});
    }
    [[nodiscard]] const Rows& surfaceRows(GlobalIndex global_parent, std::uint64_t fragment_id) const
    {
        return volumeRows(global_parent, surfaces_.at({global_parent, fragment_id}));
    }

  private:
    using RegionId = std::pair<GlobalIndex, std::uint64_t>;
    std::map<RegionId, Rows> volumes_;
    std::map<RegionId, Rows> permuted_ghosts_;
    std::map<RegionId, std::uint64_t> surfaces_;
    std::vector<PlanarMaterialP1Key> keys_;
    std::vector<int> owners_;
    LinearEdgeTraces edge_traces_;
    std::weak_ptr<const void> producer_;
    std::uint64_t receiving_chart_digest_{};
    friend PlanarMaterialP1Layout buildPlanarMaterialP1Layout(const interfaces::PlanarMaterialCut&,
                                                              const assembly::IMeshAccess&,
                                                              const systems::CollectiveCommunicator&);
};

/// Collective on the mesh communicator. Ranks agree on the registered cut's
/// logical identity and source revisions before publishing owned active regions.
/// All ranks see the same global row numbering and anchor-cell owners.
/// Components of a vector field use the same scalar support rows. A distributed
/// wet parent needs authoritative global vertex IDs when this layout is built.
[[nodiscard]] PlanarMaterialP1Layout
buildPlanarMaterialP1Layout(const interfaces::PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
                            const systems::CollectiveCommunicator& comm = {});

} // namespace svmp::FE::dofs
#endif
