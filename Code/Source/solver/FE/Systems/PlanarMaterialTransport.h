/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALTRANSPORT_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALTRANSPORT_H

#include "Interfaces/PlanarMaterialCut.h"
#include "Systems/SystemCollectives.h"

namespace svmp::FE::assembly { class MeshAccess; }

namespace svmp::FE::systems
{
/// Content checksum of an ordered material checkpoint word stream.
[[nodiscard]] std::uint64_t planarMaterialWordDigest(std::span<const std::uint64_t> words);

/// Collectively intersect material traced by each source owner with the
/// visible fixed parents on each destination rank. An image merely touching
/// a parent face still contributes to its seam and phase classification.
/// Each target owner supplies the volume transfer exactly once.
[[nodiscard]] interfaces::PlanarMaterialCut buildDistributedPlanarMaterialCut(
    interfaces::CutInterfaceDomainRequest request, const assembly::IMeshAccess& mesh,
    std::span<const interfaces::PlanarMaterialTriangle> owned, const CollectiveCommunicator& comm);

/// Initial stationary source charts for independent per-vertex updates. Every
/// positive-length shared material edge has the same exact partition on both
/// sides, including at a rank boundary with no halo. Only owners emit sources.
/// Distributed wet parents require globally numbered background vertices.
/// All ranks supply one accepted producer and field epoch. Caller-routed cuts
/// may have different visible subsets. Each must include every positive-area
/// image or positive-length material trace reaching a locally visible parent.
[[nodiscard]] std::vector<interfaces::PlanarMaterialTriangle> conformingPlanarMaterialSources(
    const interfaces::PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
    const CollectiveCommunicator& comm);

#if SVMP_FE_WITH_MESH
/// Versioned geometry checkpoint on the fixed native mesh. All ranks receive
/// identical words, ordered by source identity. The current owners can differ
/// on restore. Original charts outside the receiving mesh are retained.
[[nodiscard]] std::vector<std::uint64_t> packPlanarMaterialCheckpoint(
    const interfaces::PlanarMaterialCut& cut, const assembly::MeshAccess& mesh, const CollectiveCommunicator& comm);
[[nodiscard]] interfaces::PlanarMaterialCut restorePlanarMaterialCheckpoint(
    interfaces::CutInterfaceDomainRequest request, const assembly::MeshAccess& mesh,
    std::span<const std::uint64_t> words, const CollectiveCommunicator& comm);
#endif
} // namespace svmp::FE::systems
#endif
