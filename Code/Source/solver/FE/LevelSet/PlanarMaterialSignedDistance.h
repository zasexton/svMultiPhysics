/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Core/Types.h"

#include <cstddef>
#include <vector>

namespace svmp::FE
{
namespace assembly
{
class MeshAccess;
}
namespace dofs
{
class DofHandler;
}
namespace interfaces
{
class PlanarMaterialCut;
}

namespace level_set
{
struct PlanarMaterialSignedDistance {
    std::size_t interface_segments{};
    std::size_t open_ends{};
    bool has_negative_volume{};
    bool has_positive_volume{};
    std::vector<Real> coefficients;
};

/// Physical signed distance to a carried Triangle3 interface, shifted by the cut isovalue.
/// Open ends at physical boundaries continue along the incident segment's outward ray.
/// Collective on the native mesh communicator. Coefficients are replicated in scalar
/// background P1 field order for FESystem::setPrescribedFieldCoefficients. With no
/// exposed segment the distance is undefined: coefficients are empty and the two
/// phase flags identify the represented volumes, allowing the caller to choose its policy.
/// A nonzero distance that cannot retain its sign relative to the isovalue in a Real
/// coefficient raises a collective error.
[[nodiscard]] PlanarMaterialSignedDistance
derivePlanarMaterialSignedDistance(const interfaces::PlanarMaterialCut& cut, const assembly::MeshAccess& mesh,
                                   const dofs::DofHandler& field);
} // namespace level_set
} // namespace svmp::FE
