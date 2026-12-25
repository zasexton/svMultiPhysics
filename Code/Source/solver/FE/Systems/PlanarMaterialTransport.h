/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALTRANSPORT_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALTRANSPORT_H

#include "Interfaces/PlanarMaterialCut.h"
#include "Systems/SystemCollectives.h"

namespace svmp::FE::assembly { class MeshAccess; }
namespace svmp::FE::dofs { class PlanarMaterialP1Layout; }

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

/// Find the first newly shared wet span or onset of interpenetration on
/// tagged exposed edges. Supply unique source-owner trajectories and offsets
/// from the physical step start. The optional component label identifies
/// connected material supports in the accepted state, consistently across queries.
/// Without explicit labels, each local parent-region pair delimits a donor within
/// a sweep. Across unlabelled partitions comparisons use their separate paired
/// particle intervals. Labelled comparisons require the same stable label namespace.
/// Empty owners participate in the exchange.
[[nodiscard]] std::optional<interfaces::PlanarMaterialContact> firstDistributedPlanarMaterialContact(
    std::span<const interfaces::PlanarMaterialTriangle> owned, Real step_start, Real leg_begin, Real leg_end,
    const CollectiveCommunicator& comm,
    const std::function<GlobalIndex(GlobalIndex,std::uint64_t)>& component = {});
/// A stage continuation retains its original donor for each emitted simplex.
[[nodiscard]] std::optional<interfaces::PlanarMaterialContact> firstDistributedPlanarMaterialContact(
    std::span<const interfaces::PlanarMaterialTriangle> owned, Real step_start, Real leg_begin, Real leg_end,
    const CollectiveCommunicator& comm, const std::function<GlobalIndex(GlobalIndex,std::uint64_t)>& component,
    std::span<const interfaces::PlanarMaterialSourceId> origins);

/// Verify each simultaneous wet span on both incident, immutable clipped
/// source polygons and matching receiving support. The receiving chart must pull
/// the contacted physical faces back to the same material points at step start.
/// Optionally report a failing witness or the actually retained paired intervals.
[[nodiscard]] bool planarMaterialContactSharesSupport(const interfaces::PlanarMaterialContact& contact,
    const interfaces::PlanarMaterialCut& cut, const dofs::PlanarMaterialP1Layout& target_layout,
    const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm,
    interfaces::PlanarMaterialContact* failure = nullptr, interfaces::PlanarMaterialContact* retained = nullptr);

/// Initial stationary source charts for independent per-vertex updates. They are
/// the representable form of the accepted material: background corners, facet
/// points at facet parameters on the grid 2^-52, other points at machine numbers
/// or captured onto a facet within the request tolerance; each owned parent is
/// checked exactly against its accepted geometry and keeps that geometry, with
/// its facets kept exact on both sides, where no such form passes. Every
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
