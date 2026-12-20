/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "FE/Systems/PlanarMaterialP1Projection.h"
#include "FE/TimeStepping/TimeHistory.h"

#include <cstdint>
#include <span>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface
{

/// Collective native restart on the accepted, material-restricted cut. The packet
/// identifies the fixed mesh, carried geometry, named fields and physical basis
/// rows. Each rank receives the same words, including every native vector slot.
[[nodiscard]] std::vector<std::uint64_t> packPlanarMaterialTimeHistory(
    const FE::systems::FESystem& system, const FE::timestepping::TimeHistory& history,
    FE::FieldId velocity, FE::FieldId pressure, const FE::dofs::PlanarMaterialP1Layout& layout,
    const FE::interfaces::PlanarMaterialCut& cut);

/// Install the restored geometry and its restricted field maps before calling
/// this collective. The receiving factory uses the prepared system's layout.
/// Each native vector must have exactly one backend owner per global FE row
/// and compatible assembly and halo participation on one communication context.
/// Each ordered halo send must identify the FE rows expected by its peer.
[[nodiscard]] FE::timestepping::TimeHistory restorePlanarMaterialTimeHistory(
    const FE::systems::FESystem& system, const FE::backends::BackendFactory& factory,
    FE::FieldId velocity, FE::FieldId pressure, const FE::dofs::PlanarMaterialP1Layout& layout,
    const FE::interfaces::PlanarMaterialCut& cut, std::span<const std::uint64_t> words);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
