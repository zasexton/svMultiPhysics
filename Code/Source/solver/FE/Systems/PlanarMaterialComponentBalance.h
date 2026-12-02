/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALCOMPONENTBALANCE_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALCOMPONENTBALANCE_H

#include "Dofs/PlanarMaterialP1Layout.h"
#include "Interfaces/PlanarMaterialCut.h"

#include <map>

namespace svmp::FE::systems
{
struct PlanarMaterialMoments {
    Real area{};
    std::array<Real, 2> first{}; // integrals of physical x and y
    bool operator==(const PlanarMaterialMoments&) const = default;
};

struct PlanarMaterialSourceBalance {
    PlanarMaterialMoments accepted;          // entire accepted wet component
    PlanarMaterialMoments departing, image; // all published charts before clipping
    PlanarMaterialMoments outside_departure, outside_image; // signed clipping residuals in each frame
    Real integrated_area_change{}; // time integral of the moving area rate on the full charts
    bool operator==(const PlanarMaterialSourceBalance&) const = default;
};

struct PlanarMaterialComponentTransfer {
    PlanarMaterialMoments departure, arrival; // only material landing in this target component
    Real integrated_area_change{}; // time integral on these same material labels
    bool operator==(const PlanarMaterialComponentTransfer&) const = default;
};

struct PlanarMaterialComponentBalance {
    // Each component is identified by its least scalar P1 row in the corresponding epoch.
    std::vector<GlobalIndex> source_component_for_row, target_component_for_row;
    std::map<GlobalIndex, PlanarMaterialSourceBalance> sources;
    std::map<GlobalIndex, PlanarMaterialMoments> targets; // independently integrated full arriving regions
    std::map<std::pair<GlobalIndex, GlobalIndex>, PlanarMaterialComponentTransfer> transfers;
    bool operator==(const PlanarMaterialComponentBalance&) const = default;
};

/// Collective over the fixed planar Triangle3 mesh. Every rank receives the same ledger
/// using its two collective cuts/layouts and the motion registered on the arriving publisher.
/// Source and target can have different partitions of the same physical domain. Motion
/// names the accepted parent and region, using coordinates in that source owner's chart.
///
/// Components join across positive-length wet supports. A point contact leaves separate keys. Row keys are epoch-local. Follow transfers to carry identity
/// across a split, merge or change in the order of components.
///
/// Source and target measures integrate complete wet regions independently of the motion.
/// Departing and image integrate complete published charts. The differences between those
/// and the transfer columns describe geometric clipping in old and new physical measures.
/// Compare accepted with departing to diagnose uncovered source material. Reported differences
/// are signed and include numerical integration error. The caller supplies the physical
/// boundary flux, density, conservation tolerances and acceptance decision.
[[nodiscard]] PlanarMaterialComponentBalance measurePlanarMaterialComponentBalance(
    const interfaces::PlanarMaterialCut& accepted, const dofs::PlanarMaterialP1Layout& source,
    const interfaces::PlanarMaterialCut& arriving, const dofs::PlanarMaterialP1Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion,
    const assembly::IMeshAccess& source_mesh, const assembly::IMeshAccess& target_mesh,
    Real elapsed, const CollectiveCommunicator& comm = {});
} // namespace svmp::FE::systems
#endif
