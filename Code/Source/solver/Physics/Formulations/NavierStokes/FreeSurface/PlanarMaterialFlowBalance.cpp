/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "PlanarMaterialFlowBalance.h"
#include "FE/Systems/SystemCollectives.h"
#include <bit>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace svmp::Physics::formulations::navier_stokes::free_surface {
using FE::Real;
using Layout = FE::dofs::PlanarMaterialP1Layout;

PlanarMaterialFlowIntervalBalance measurePlanarMaterialFlowInterval(
    Real start, Real end, Real elapsed, Real density,
    const FE::interfaces::PlanarMaterialCut& source, const Layout& source_layout,
    const FE::interfaces::PlanarMaterialCut& target, const Layout& target_layout,
    std::span<const FE::interfaces::PlanarMaterialTriangle> owned_motion, const FE::assembly::IMeshAccess& mesh,
    const PlanarMaterialVelocityValue& source_velocity, const PlanarMaterialVelocityValue& target_velocity,
    const FE::systems::CollectiveCommunicator& comm)
{
    const std::array parameters{std::bit_cast<std::uint64_t>(start), std::bit_cast<std::uint64_t>(end),
                                std::bit_cast<std::uint64_t>(elapsed), std::bit_cast<std::uint64_t>(density)};
    if (!FE::systems::collectiveCanonicalWordsAgree(parameters, comm, "material flow measurement parameters") ||
        !std::isfinite(start) || !std::isfinite(end) || end < start || !std::isfinite(density) || density <= 0)
        throw std::invalid_argument("inconsistent material flow measurement parameters");
    const FE::systems::PlanarMaterialTransferFields fields{
        2, density, std::cref(source_velocity), std::cref(target_velocity)};
    auto measured = FE::systems::measurePlanarMaterialFieldBalance(source, source_layout, target, target_layout,
                                                                    owned_motion, mesh, mesh, elapsed, fields, comm);
    PlanarMaterialFlowIntervalBalance result{start, end, elapsed, std::move(measured.geometry), {}};
    std::exception_ptr failure;
    try {
        for (const auto& [ids, values] : measured.integrals)
            result.momentum.emplace(ids, PlanarMaterialTransferMomentum{{values[0][0], values[1][0]},
                                                                         {values[0][1], values[1][1]}});
    } catch (...) { failure = std::current_exception(); }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material transfer momentum");
    return result;
}
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
