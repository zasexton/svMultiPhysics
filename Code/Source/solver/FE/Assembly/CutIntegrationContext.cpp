/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include "Assembly/CutIntegrationContext.h"
#include "Interfaces/PlanarMaterialCut.h"

namespace svmp::FE::assembly {

std::shared_ptr<const CutIntegrationContext> CutIntegrationContext::withPlanarMaterialTrajectory(
    const interfaces::PlanarMaterialCut& cut, Real map_elapsed, Real assembly_elapsed) const
{
    return withPlanarMaterialTrajectory(cut, map_elapsed, assembly_elapsed, {});
}

std::shared_ptr<const CutIntegrationContext> CutIntegrationContext::withPlanarMaterialTrajectory(
    const interfaces::PlanarMaterialCut& cut, Real map_elapsed, Real assembly_elapsed,
    std::shared_ptr<const CutFieldDofMaps> fields) const
{
    const auto& request = cut.domain.request();
    const int marker = request.interface_marker;
    assertAllLevelSetGeometrySnapshotsCurrent();
    const auto snapshot = std::find_if(level_set_geometry_snapshots_.begin(), level_set_geometry_snapshots_.end(),
        [marker](const auto& s) { return s->interfaceDomain().marker() == marker; });
    if (snapshot == level_set_geometry_snapshots_.end())
        throw std::invalid_argument("material trajectory requires an installed volume snapshot");
    if (!cut.matchesTrajectoryDomain((*snapshot)->interfaceDomain()))
        throw std::invalid_argument("material trajectory does not belong to the frozen cut epoch");

    const auto side = geometry::CutIntegrationSide::Negative;
    const auto indices = generatedVolumeRuleIndexSpanForMarkerAndSide(marker, side);
    auto rules = cut.trajectoryQuadrature(map_elapsed, assembly_elapsed,
                                         interfaces::PlanarMaterialTrajectoryScope::LocallyVisible);
    if (indices.size() != rules.size())
        throw std::invalid_argument("material trajectory does not cover the installed negative volume rules");
    std::unordered_map<std::uint64_t, std::size_t> remaining;
    for (const auto index : indices)
        remaining.emplace(volume_rules_.at(index).provenance.source_stable_id, index);

    auto candidate = std::make_shared<CutIntegrationContext>(*this);
    if (fields)
        candidate->setFieldDofMaps(std::move(fields));
    candidate->material_trajectories_.resize(volume_rules_.size());
    for (auto& [receiving, points] : rules) {
        const auto found = remaining.find(receiving.provenance.source_stable_id);
        if (found == remaining.end())
            throw std::invalid_argument("unmatched material trajectory region");
        const auto index = found->second;
        remaining.erase(found);
        const auto& installed = volume_rules_[index];
        if (receiving.side != side || receiving.full_cell_equivalent || points.empty() ||
            points.size() != receiving.points.size() ||
            installed.provenance.parent_entity != receiving.provenance.parent_entity ||
            installed.provenance.source_value_revision != receiving.provenance.source_value_revision ||
            installed.provenance.requested_quadrature_order != receiving.provenance.requested_quadrature_order)
            throw std::invalid_argument("material trajectory does not match its installed volume rule");
        receiving.provenance = installed.provenance;
        auto frame = std::make_shared<CutVolumeMaterialTrajectory>();
        frame->rule = std::move(receiving);
        frame->velocities.reserve(points.size());
        frame->velocity_gradients.reserve(points.size());
        for (const auto& p : points) {
            frame->velocities.push_back(p.velocity);
            auto& gradient = frame->velocity_gradients.emplace_back();
            for (std::size_t i = 0; i < 2; ++i)
                std::copy(p.velocity_gradient[i].begin(), p.velocity_gradient[i].end(), gradient[i].begin());
        }
        candidate->material_trajectories_[index] = std::move(frame);
    }
    candidate->material_trajectory_bindings_[marker] = {map_elapsed, cut.trajectorySourceDigest()};
    candidate->markModified();
    return candidate;
}

} // namespace svmp::FE::assembly
