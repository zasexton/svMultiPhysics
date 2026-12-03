/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "FE/Systems/PlanarMaterialComponentBalance.h"
#include <functional>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

struct PlanarMaterialTransferMomentum {
    std::array<FE::Real, 2> departure{}, arrival{};
};

struct PlanarMaterialFlowIntervalBalance {
    FE::Real start_time{}, end_time{}, map_elapsed{};
    FE::systems::PlanarMaterialComponentBalance geometry;
    std::map<std::pair<FE::GlobalIndex, FE::GlobalIndex>, PlanarMaterialTransferMomentum> momentum;
};

using PlanarMaterialVelocityValue = std::function<FE::Real(FE::GlobalIndex, FE::LocalIndex)>;

/// Integrate the two physical velocity fields on the same retained material labels.
/// The departure uses old area and the arrival uses new area. Read the regional
/// coefficients in the corresponding layout's global scalar P1 row numbering.
/// The exact map duration can differ from subtracting its two rounded time stamps.
[[nodiscard]] PlanarMaterialFlowIntervalBalance measurePlanarMaterialFlowInterval(
    FE::Real start, FE::Real end, FE::Real elapsed, FE::Real density,
    const FE::interfaces::PlanarMaterialCut& source, const FE::dofs::PlanarMaterialP1Layout& source_layout,
    const FE::interfaces::PlanarMaterialCut& target, const FE::dofs::PlanarMaterialP1Layout& target_layout,
    std::span<const FE::interfaces::PlanarMaterialTriangle> owned_motion, const FE::assembly::IMeshAccess& mesh,
    const PlanarMaterialVelocityValue& source_velocity, const PlanarMaterialVelocityValue& target_velocity,
    const FE::systems::CollectiveCommunicator& comm);
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
