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
} // namespace svmp::FE::systems
#endif
