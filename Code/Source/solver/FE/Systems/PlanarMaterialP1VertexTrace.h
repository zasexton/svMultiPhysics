/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALP1VERTEXTRACE_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALP1VERTEXTRACE_H

#include "Dofs/PlanarMaterialP1Layout.h"
#include "Interfaces/PlanarMaterialCut.h"

namespace svmp::FE::systems
{
/// Evaluate the receiving region's continuous P1 field at each original simplex vertex.
/// Collective on the mesh communicator. Pass the same locally owned source records that
/// produced arriving, in any triangle order, and the layout built from that cut. On every
/// rank coefficients[row * channels + channel] holds the same finite receiving field.
/// The local result index is (triangle * 3 + original_vertex) * channels + channel.
/// Source and receiving charts come from the immutable cut producer. Reordering
/// or consuming the public mass-transfer overlaps does not change these samples.
/// A vertex without a unique positive-area incident material trace raises an error.
/// The replicated input and global result are each limited to 2^22 scalar entries.
/// All receiving owners together may emit 2^23 64-bit words of exact nonzero weights.
[[nodiscard]] std::vector<Real> samplePlanarMaterialP1Vertices(
    std::span<const interfaces::PlanarMaterialTriangle> owned, const interfaces::PlanarMaterialCut& arriving,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, std::size_t channels, const CollectiveCommunicator& comm = {});

enum class PlanarMaterialCorrectionStatus { Ready, MissingTrace, Folded };

struct PlanarMaterialP1Correction {
    PlanarMaterialCorrectionStatus status{PlanarMaterialCorrectionStatus::Ready};
    Real maximum_velocity_change{}; // global maximum over original material vertices
    std::vector<interfaces::PlanarMaterialTriangle> trajectories; // present only on success
    /// On a fold, exact receiving facets crossing those charts on the frozen map.
    /// Every owner can refine its original trajectories with the same stream.
    std::vector<std::uint64_t> folded_facet_knots;
    /// Locally owned sources whose traced time map folded. Missing traces
    /// have no entry, even when another source folded in the same proposal.
    std::vector<interfaces::PlanarMaterialSourceId> owned_folded_sources;
};

/// Resample a planar vector field on the registered trial. Retain its original
/// departure and, for motion linear in time, its original initial velocity.
/// Exact receiving stencils determine the new trajectory before rounding any
/// coordinates. An overflowing global velocity-change norm or a nonzero
/// global maximum that rounds to zero raises std::range_error on every rank.
/// Every rank receives the same status. A missing vertex trace
/// or a fold rejects the whole proposal; stale chart or field data are errors.
[[nodiscard]] PlanarMaterialP1Correction correctPlanarMaterialP1Trajectories(
    std::span<const interfaces::PlanarMaterialTriangle> owned, const interfaces::PlanarMaterialCut& arriving,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, Real elapsed, const CollectiveCommunicator& comm = {});

/// Request only source identities when the caller selects its own fit on a
/// different partition. The ordinary overload also returns folded_facet_knots.
enum class PlanarMaterialFoldDetail { SourceIds, CrossingFacets };
[[nodiscard]] PlanarMaterialP1Correction correctPlanarMaterialP1Trajectories(
    std::span<const interfaces::PlanarMaterialTriangle> owned, const interfaces::PlanarMaterialCut& arriving,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, Real elapsed, const CollectiveCommunicator& comm, PlanarMaterialFoldDetail detail);

/// Collect the exact receiving-facet preimages for the named sources of this
/// frozen cut on its receiving communicator. Each publisher supplies only its
/// local selection. Validate the registered domain and common producer epoch,
/// including material visibility and shared receiving charts for caller-routed
/// cuts. Their numbered vertices agree in position and every global parent
/// has one owner with compatible halo incidences.
/// Every rank receives the same knot stream for refinePlanarMaterialTrajectories.
[[nodiscard]] std::vector<std::uint64_t> gatherPlanarMaterialSourceFacets(
    const interfaces::PlanarMaterialCut& arriving, std::span<const interfaces::PlanarMaterialSourceId> owned,
    const CollectiveCommunicator& comm);
} // namespace svmp::FE::systems
#endif
