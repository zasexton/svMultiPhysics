/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "PlanarMaterialFlowBalance.h"
#include "FE/Systems/SystemCollectives.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace svmp::Physics::formulations::navier_stokes::free_surface {
namespace {
using FE::Real;
using Layout = FE::dofs::PlanarMaterialP1Layout;
using ComponentPair = std::pair<FE::GlobalIndex, FE::GlobalIndex>;

long double interpolate(const Layout::Rows& rows, const std::array<Real, 3>& point, FE::LocalIndex d,
                        const PlanarMaterialVelocityValue& field)
{
    const long double v0 = field(rows[0], d);
    return v0 + point[0] * (field(rows[1], d) - v0) + point[1] * (field(rows[2], d) - v0);
}
} // namespace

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
    PlanarMaterialFlowIntervalBalance result{start, end, elapsed,
        FE::systems::measurePlanarMaterialComponentBalance(source, source_layout, target, target_layout,
                                                            owned_motion, mesh, mesh, elapsed, comm), {}};
    std::vector<FE::systems::ExactAccumulator> local;
    std::exception_ptr failure;
    try {
        const auto& genealogy = result.geometry;
        constexpr auto channels = 4u;
        if (genealogy.transfers.size() > std::numeric_limits<int>::max() /
                                         (channels * FE::systems::ExactAccumulator::kSlots))
            throw std::length_error("material momentum reduction exceeds the MPI count range");
        local.resize(channels * genealogy.transfers.size());
        std::map<ComponentPair, std::size_t> offsets;
        for (const auto& [ids, transfer] : genealogy.transfers) {
            offsets.emplace(ids, channels * offsets.size());
            result.momentum.try_emplace(ids);
        }
        for (const auto& rule : target.trajectoryQuadrature(elapsed, elapsed)) {
            const auto& receiving = rule.receiving_rule;
            const auto& rows = target_layout.volumeRows(receiving.provenance.parent_entity_global_id,
                                                         receiving.provenance.source_stable_id);
            const auto target_id = genealogy.target_component_for_row.at(rows[0]);
            for (std::size_t q = 0; q < rule.points.size(); ++q) {
                const auto& point = rule.points[q];
                const auto& old = source_layout.ownerVolumeRows(point.source_parent_global_id, point.source_region);
                const auto offset = offsets.at({genealogy.source_component_for_row.at(old[0]), target_id});
                for (FE::LocalIndex d = 0; d < 2; ++d) {
                    const auto previous = interpolate(old, point.source_coordinate, d, source_velocity);
                    const auto current = interpolate(rows, receiving.points.at(q).parent_coordinate, d, target_velocity);
                    local[offset + d].add(static_cast<Real>(previous * density * point.old_weight));
                    local[offset + 2 + d].add(static_cast<Real>(current * density * point.new_weight));
                }
            }
        }
    } catch (...) { failure = std::current_exception(); }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "measure regional momentum on the retained charts");
    const auto values = FE::systems::collectiveExactSums(local, comm);
    std::size_t i = 0;
    for (auto& [ids, pair] : result.momentum) {
        pair.departure = {values[i], values[i+1]};
        pair.arrival = {values[i+2], values[i+3]};
        i += 4;
    }
    if (!std::all_of(values.begin(), values.end(), [](Real value) { return std::isfinite(value); }))
        throw std::range_error("nonfinite physical momentum on a material transfer");
    return result;
}
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
