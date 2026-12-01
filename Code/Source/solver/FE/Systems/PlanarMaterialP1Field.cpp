/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialP1Field.h"

#include "Assembly/Assembler.h"
#include "Interfaces/PlanarMaterialCut.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace svmp::FE::systems
{
namespace
{
PlanarMaterialP1Field buildField(std::shared_ptr<const dofs::PlanarMaterialP1Layout> layout,
                                 const interfaces::PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
                                 LocalIndex components, const CollectiveCommunicator& comm)
{
    if (!layout || components <= 0 || components > std::numeric_limits<LocalIndex>::max() / 3 ||
        layout->numRows() > std::numeric_limits<GlobalIndex>::max() / components)
        throw std::invalid_argument("invalid planar material field layout or component count");
    const auto n = layout->numRows() * components;
    const auto owner = [layout, components](GlobalIndex dof) { return layout->owner(dof / components); };
    std::vector<GlobalIndex> owned;
    for (GlobalIndex row = 0; row < layout->numRows(); ++row) {
        const auto rank = layout->owner(row);
        if (rank < 0 || rank >= comm.size())
            throw std::invalid_argument("planar material field owner outside communicator");
        if (rank == comm.rank())
            for (LocalIndex c = 0; c < components; ++c)
                owned.push_back(components * row + c);
    }
    const auto make_map = [&] {
        dofs::DofMap map(mesh.numCells(), n, 3 * components);
        map.setNumLocalDofs(static_cast<GlobalIndex>(owned.size()));
        map.setMyRank(comm.rank());
        map.setDofOwnership(owner);
        return map;
    };
    // Each layer visits its geometric parents in order, including dry parents
    // with an empty cell span. Region ordinals may differ across neighbors.
    using Region = interfaces::CutInterfaceVolumeRegion;
    std::vector<std::map<LocalIndex, const Region*>> by_cell(static_cast<std::size_t>(mesh.numCells()));
    std::map<std::uint64_t, LocalIndex> region_layers;
    struct Layer {
        std::shared_ptr<dofs::DofMap> map;
        std::vector<std::uint64_t> sources;
    };
    std::map<LocalIndex, Layer> layers;
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side != geometry::CutIntegrationSide::Negative || !r.active())
            continue;
        if (r.parent_cell < 0 || r.parent_cell >= mesh.numCells() ||
            r.parent_cell_global_id != mesh.getCellGlobalId(r.parent_cell) ||
            r.owner_rank != mesh.getCellOwnerRank(r.parent_cell) ||
            r.local_region_index == INVALID_LOCAL_INDEX ||
            !by_cell.at(static_cast<std::size_t>(r.parent_cell)).emplace(r.local_region_index, &r).second ||
            !region_layers.emplace(r.stable_id, r.local_region_index).second)
            throw std::invalid_argument("invalid planar material field region incidence");
        layers[r.local_region_index].sources.push_back(r.stable_id);
    }
    for (const auto& f : cut.domain.fragments()) {
        if (!f.volume_incidence)
            throw std::invalid_argument("missing planar material surface incidence");
        layers.at(region_layers.at(f.volume_incidence->negative)).sources.push_back(f.stable_id);
    }
    for (auto& [k, layer] : layers)
        layer.map = std::make_shared<dofs::DofMap>(make_map());
    auto base = make_map();
    std::set<GlobalIndex> ghosts;
    std::vector<GlobalIndex> local, cell_union;
    for (GlobalIndex cell = 0; cell < mesh.numCells(); ++cell) {
        cell_union.clear();
        const auto& regions = by_cell[static_cast<std::size_t>(cell)];
        for (auto& [k, layer] : layers) {
            local.clear();
            if (const auto it = regions.find(k); it != regions.end()) {
                const auto& r = *it->second;
                const auto& rows = layout->volumeRows(r.parent_cell_global_id, r.stable_id);
                for (LocalIndex c = 0; c < components; ++c)
                    for (const auto row : rows) {
                        const auto dof = row * components + c;
                        local.push_back(dof);
                        if (owner(dof) != comm.rank())
                            ghosts.insert(dof);
                        if (std::find(cell_union.begin(), cell_union.end(), dof) == cell_union.end())
                            cell_union.push_back(dof);
                    }
            }
            layer.map->setCellDofs(cell, local);
        }
        base.setCellDofs(cell, cell_union);
    }
    auto handler = std::make_shared<dofs::DofHandler>();
    handler->setDofMap(std::move(base));
    handler->setRankInfo(comm.rank(), comm.size());
#if FE_HAS_MPI
    handler->setMpiComm(comm.native());
#endif
    dofs::DofPartition partition(dofs::IndexSet(std::move(owned)),
                                 dofs::IndexSet(std::vector<GlobalIndex>(ghosts.begin(), ghosts.end())));
    partition.setGlobalSize(n);
    handler->setPartition(std::move(partition));
    handler->finalize();
    PlanarMaterialP1Field field{handler, components, {}, layout};
    for (auto& [k, layer] : layers) {
        layer.map->finalize();
        field.layers.push_back({std::move(layer.map), std::move(layer.sources)});
    }
    return field;
}
} // namespace

void PlanarMaterialP1Field::registerMaps(assembly::CutFieldDofMaps& maps, FieldId field) const
{
    if (!handler)
        throw std::invalid_argument("planar material field requires a DOF handler");
    if (!scalar_layout)
        throw std::invalid_argument("planar material field requires its scalar support layout");
    const auto facets = std::shared_ptr<const dofs::LinearEdgeTraces>(
        scalar_layout, &scalar_layout->edgeTraces());
    maps.addField(std::shared_ptr<const dofs::DofMap>(handler, &handler->getDofMap()), layers, facets);
    if (field != INVALID_FIELD_ID)
        maps.bindField(field, {handler, components, dofs::FieldLayout::FieldBlock, scalar_layout});
}

PlanarMaterialP1Field buildPlanarMaterialP1Field(std::shared_ptr<const dofs::PlanarMaterialP1Layout> layout,
                                                 const interfaces::PlanarMaterialCut& cut,
                                                 const assembly::IMeshAccess& mesh, LocalIndex components,
                                                 const CollectiveCommunicator& comm)
{
    const auto [lo, hi] = collectiveMinMaxUint64(static_cast<std::uint64_t>(components), comm);
    if (lo != hi)
        throw std::invalid_argument("planar material field component count differs across ranks");
    PlanarMaterialP1Field field;
    std::exception_ptr failure;
    try {
        field = buildField(std::move(layout), cut, mesh, components, comm);
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar material field");
    return field;
}
} // namespace svmp::FE::systems
