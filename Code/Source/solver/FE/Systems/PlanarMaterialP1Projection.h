/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALP1PROJECTION_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALP1PROJECTION_H

#include "Dofs/PlanarMaterialP1Layout.h"
#include "Interfaces/PlanarMaterialCut.h"

namespace svmp::FE::systems
{
using PlanarMaterialSourceDensity =
    std::function<Real(GlobalIndex, std::uint64_t, const std::array<Real, 3>&)>;

/// Consistent L2 projection with old physical mass carried by the overlapping
/// material. Both layouts refer to the same fixed Triangle3 background. Source
/// region IDs belong to the accepted epoch. Target IDs belong to the arriving cut.
/// The optional nonnegative density is evaluated in the source owner's chart,
/// on the receiving rank. Choose quadrature order for density times two P1 factors.
///
/// Collective on the mesh communicator. Use the same collective source and
/// target layout builds on all ranks. Caller supplies identical, finite global
/// source coefficients on every rank; storage index is row * channels + channel.
/// The returned global target coefficients follow the same convention. Each
/// target cell owner contributes once. Dry owners participate in every phase.
///
/// Requires FE_ENABLE_EIGEN. The replicated sparse LDLT limits each global field
/// to 2^22 scalar entries and the combined owner records to 2^23 64-bit words.
/// A distributed implementation can route each assembled test row to target.owner(row)
/// and gather only the source rows referenced by the receiving overlaps.
[[nodiscard]] std::vector<Real> projectPlanarMaterialP1(
    const dofs::PlanarMaterialP1Layout& source, const dofs::PlanarMaterialP1Layout& target,
    const interfaces::PlanarMaterialCut& arriving, const assembly::IMeshAccess& mesh,
    std::span<const Real> accepted, std::size_t channels, int quadrature_order,
    const CollectiveCommunicator& comm = {}, const PlanarMaterialSourceDensity& density = {});
} // namespace svmp::FE::systems
#endif
