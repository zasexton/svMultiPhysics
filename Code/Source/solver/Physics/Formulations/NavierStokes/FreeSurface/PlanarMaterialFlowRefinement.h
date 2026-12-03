/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "FE/Systems/PlanarMaterialP1VertexTrace.h"

namespace svmp::Physics::formulations::navier_stokes::free_surface {

struct PlanarMaterialFlowRefit {
    enum Status { Unchanged, Updated, Rejected } status{Unchanged};
    std::vector<FE::interfaces::PlanarMaterialTriangle> trajectories;
};

/// Correct one frozen stage in its solved receiving field. The demand knots
/// refer to the supplied trial. A vertex update from that trial, if available,
/// can be consumed. Every owner receives the same disposition.
[[nodiscard]] PlanarMaterialFlowRefit refitPlanarMaterialFlowStage(
    std::span<const FE::interfaces::PlanarMaterialTriangle> trial, const FE::interfaces::PlanarMaterialCut& arriving,
    const FE::dofs::PlanarMaterialP1Layout& layout, const FE::assembly::IMeshAccess& mesh,
    std::span<const FE::Real> velocity, FE::Real stage_elapsed, std::vector<std::uint64_t> demand,
    FE::systems::PlanarMaterialP1Correction* vertex_update, const FE::systems::CollectiveCommunicator& comm);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
