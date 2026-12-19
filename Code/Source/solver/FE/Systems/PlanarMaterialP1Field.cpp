/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialP1Field.h"

#include "Assembly/Assembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Spaces/FunctionSpace.h"
#include "Systems/FESystem.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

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

PlanarMaterialStage preparePlanarMaterialStage(const FESystem& system, const interfaces::PlanarMaterialCut& cut,
                                               Real map_elapsed, Real assembly_elapsed)
{
    const auto comm = activeCollectiveCommunicator(system);
    const auto* region = system.findAttachment<PlanarMaterialRegion>();
    const auto* frozen = system.cutIntegrationContext();
    const auto& mesh = system.meshAccess();
    PlanarMaterialStage stage;
    std::exception_ptr failure;
    try {
        if (!region)
            throw std::invalid_argument("planar material stage requires the system's material region");
        if (!frozen || region->interface_marker != cut.domain.marker() ||
            region->generated_domain_id != cut.domain.request().generated_domain_id)
            throw std::invalid_argument(std::string(region->texts.stage_refusal));
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm,
                                      region ? region->texts.region_agreement : "planar material region");
    auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
    try {
        stage.layout = std::make_shared<dofs::PlanarMaterialP1Layout>(std::move(layout));
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, region->texts.layout_agreement);
    std::vector<PlanarMaterialP1Field> restricted;
    for (const auto& field : region->fields)
        restricted.push_back(buildPlanarMaterialP1Field(stage.layout, cut, mesh, field.components, comm));
    try {
        auto maps = frozen->fieldDofMaps() ? std::make_shared<assembly::CutFieldDofMaps>(*frozen->fieldDofMaps())
                                           : std::make_shared<assembly::CutFieldDofMaps>();
        // Every previous binding goes before the first new map is registered.
        for (const auto& field : region->fields)
            maps->removeBinding(field.field);
        for (std::size_t i = 0; i < restricted.size(); ++i)
            restricted[i].registerMaps(*maps, region->fields[i].field);
        stage.context = frozen->withPlanarMaterialTrajectory(cut, map_elapsed, assembly_elapsed, std::move(maps));
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, region->texts.stage_agreement);
    return stage;
}

std::vector<Real> restrictedFieldComponentValues(const FESystem& system, const backends::GenericVector* vector,
                                                 FieldId field, const dofs::PlanarMaterialP1Layout& layout,
                                                 const CollectiveCommunicator& comm)
{
    SystemStateView state;
    state.u_vector = vector;
    const auto values = captureFeOrderedVectorCollectively(state, comm);
    std::vector<Real> result;
    runCollectivePreparation(comm, "read regional Newton stage", [&] {
        const PlanarMaterialRestrictedField* listed = nullptr;
        if (const auto* region = system.findAttachment<PlanarMaterialRegion>())
            for (const auto& entry : region->fields)
                if (!listed && entry.field == field)
                    listed = &entry;
        if (!listed)
            throw std::invalid_argument("restricted field values require a field of the system's material region");
        const auto components = static_cast<std::size_t>(listed->components);
        const auto rows = static_cast<std::size_t>(layout.numRows());
        result.resize(components * rows);
        const auto& map = system.fieldMap();
        const auto index = static_cast<std::size_t>(map.getFieldIndex(system.fieldRecord(field).name));
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t c = 0; c < components; ++c)
                result[components * row + c] = values.at(static_cast<std::size_t>(
                    map.componentToGlobal(index, static_cast<LocalIndex>(c), static_cast<GlobalIndex>(row))));
    });
    return result;
}

const dofs::DofMap& planarMaterialFieldCellMap(const FESystem& system, FieldId field, LocalIndex components,
                                               std::string_view refusal)
{
    const auto& record = system.fieldRecord(field);
    const auto count = static_cast<std::int64_t>(components);
    if (record.source_kind != FieldSourceKind::Unknown || record.scope != FieldScope::VolumeCell || !record.space ||
        record.space->element_type() != ElementType::Triangle3 || record.space->continuity() != Continuity::C0 ||
        record.space->polynomial_order() != 1 || record.space->value_dimension() != count ||
        record.components != count || record.space->dofs_per_element() != 3 * static_cast<std::size_t>(components))
        throw std::invalid_argument(std::string(refusal));
    return system.fieldDofHandler(field).getDofMap();
}
} // namespace svmp::FE::systems
