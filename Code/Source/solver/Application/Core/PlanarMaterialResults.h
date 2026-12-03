/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "FE/LevelSet/PlanarMaterialSignedDistance.h"
#include "Mesh/Core/MeshTypes.h"

#include <span>
#include <string_view>

namespace svmp::Physics::formulations::navier_stokes::free_surface {
struct PlanarMaterialFlowDomain;
struct PlanarMaterialFlowIntervalBalance;
}
namespace application::core {
struct SimulationComponents;
enum class MaterialDistanceUse { AcceptedField, Visualization };

/// Write the ancestry and physical area moments for each accepted material map.
void logPlanarMaterialComponentBalances(std::string_view domain, int step,
    std::span<const svmp::Physics::formulations::navier_stokes::free_surface::PlanarMaterialFlowIntervalBalance> intervals);

/// Update the background scalar in FE order and its vertex output on the mesh.
/// With no exposed boundary, the scalar records phase membership.
svmp::FE::level_set::PlanarMaterialSignedDistance updatePlanarMaterialDistance(
    const SimulationComponents&, const svmp::FE::interfaces::PlanarMaterialCut&,
    const svmp::Physics::formulations::navier_stokes::free_surface::PlanarMaterialFlowDomain&,
    MaterialDistanceUse use = MaterialDistanceUse::AcceptedField);

/// Save the owned wet triangles and their one-sided endpoint fields. Background
/// velocity and pressure are defined only for a single wet trace at the vertex.
void writePlanarMaterialResults(const SimulationComponents&, const svmp::FE::interfaces::PlanarMaterialCut&,
    const svmp::Physics::formulations::navier_stokes::free_surface::PlanarMaterialFlowDomain&, const svmp::MeshIOOptions&);
} // namespace application::core
