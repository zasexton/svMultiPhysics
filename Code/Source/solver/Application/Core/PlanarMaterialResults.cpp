/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Application/Core/PlanarMaterialResults.h"
#include "Application/Core/ActiveDomainOutput.h"
#include "Application/Core/SimulationBuilder.h"
#include "FE/Assembly/MeshAccess.h"
#include "FE/Core/LogRecord.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialComponentBalance.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowStep.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace application::core {
using namespace svmp;
using namespace svmp::FE;
namespace flow = svmp::Physics::formulations::navier_stokes::free_surface;
using Cut = interfaces::PlanarMaterialCut;
using Region = systems::PlanarMaterialRegion;

namespace {
void appendMoments(LogRecord& record, const std::string& prefix, const systems::PlanarMaterialMoments& moments)
{
    record.real(prefix + "_area", moments.area)
          .real(prefix + "_first_x", moments.first[0]).real(prefix + "_first_y", moments.first[1]);
}

double* nodalValues(Mesh& mesh, const std::string& name, std::size_t components)
{
    const auto field = prepareVtkPointField(mesh, name, components);
    return static_cast<double*>(mesh.field_data(field));
}

std::vector<Real> phaseIndicators(const Cut& cut, const dofs::DofHandler& field,
                                  const systems::CollectiveCommunicator& comm)
{
    const auto count = static_cast<std::size_t>(field.getNumDofs());
    std::vector<std::size_t> wet, dry;
    std::exception_ptr failure;
    try {
        for (const auto& region : cut.domain.volumeRegions()) {
            if (!region.active()) continue;
            auto& rows = region.side == geometry::CutIntegrationSide::Negative ? wet : dry;
            const auto local = field.getCellDofs(region.parent_cell);
            rows.insert(rows.end(), local.begin(), local.end());
        }
    } catch (...) { failure = std::current_exception(); }
    systems::requireCollectivePhasePreparation(failure, comm, "material phase indicator support");
    wet = systems::collectiveIndexUnion(std::move(wet), count, comm, "wet indicator rows");
    dry = systems::collectiveIndexUnion(std::move(dry), count, comm, "dry indicator rows");
    const auto iso = cut.domain.request().isovalue;
    const auto representative = [iso](Real sign) {
        const auto value = iso + sign;
        return value != iso ? value : std::nextafter(iso, std::copysign(std::numeric_limits<Real>::infinity(), sign));
    };
    std::vector<Real> values(count, std::numeric_limits<Real>::quiet_NaN());
    for (const auto row : wet) values[row] = representative(-1);
    for (const auto row : dry) values[row] = std::isnan(values[row]) ? representative(1) : iso;
    if (std::any_of(values.begin(), values.end(), [](Real v) { return !std::isfinite(v); }))
        throw std::range_error("Carried phase membership is unrepresentable at a background vertex");
    return values;
}
}

void logPlanarMaterialComponentBalances(std::string_view domain, int step,
    std::span<const systems::PlanarMaterialFieldBalance> intervals)
{
    for (const auto& interval : intervals) {
        const auto& geometry = interval.geometry;
        LogRecord record("ApplicationDriver", "accepted material component balance");
        record.diagnostic("material_component_interval").quoted("domain", domain).integer("step", step)
            .real("start_time", interval.start_time).real("end_time", interval.end_time).real("map_elapsed", interval.map_elapsed)
            .integer("source_count", geometry.sources.size()).integer("target_count", geometry.targets.size())
            .integer("transfer_count", geometry.transfers.size());
        const auto child = [&](std::string_view diagnostic) -> LogRecord& {
            return record.child(diagnostic, {"domain", "step", "start_time", "end_time", "map_elapsed"});
        };
        for (const auto& [id, source] : geometry.sources) {
            auto& line = child("material_component_source").integer("source", id);
            appendMoments(line, "accepted", source.accepted);
            appendMoments(line, "departing", source.departing);
            appendMoments(line, "image", source.image);
            appendMoments(line, "outside_departure", source.outside_departure);
            appendMoments(line, "outside_image", source.outside_image);
            line.real("integrated_area_change", source.integrated_area_change);
        }
        for (const auto& [id, target] : geometry.targets)
            appendMoments(child("material_component_target").integer("target", id), "target", target);
        for (const auto& [ids, transfer] : geometry.transfers) {
            auto& line = child("material_component_transfer").integer("source", ids.first).integer("target", ids.second);
            appendMoments(line, "departure", transfer.departure);
            appendMoments(line, "arrival", transfer.arrival);
            line.real("integrated_area_change", transfer.integrated_area_change);
            // Channels x and y; each integrates its departure, then its arrival.
            const auto& integrals = interval.integrals.at(ids);
            line.real("departure_momentum_x", integrals[0][0]).real("departure_momentum_y", integrals[1][0])
                .real("arrival_momentum_x", integrals[0][1]).real("arrival_momentum_y", integrals[1][1]);
        }
        logRecord(record);
    }
}

level_set::PlanarMaterialSignedDistance updatePlanarMaterialDistance(
    const SimulationComponents& sim, const Cut& cut, const Region& region, MaterialDistanceUse use)
{
    auto& system = *sim.fe_system;
    auto& mesh = *sim.primary_mesh;
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto& field = system.fieldDofHandler(region.level_set);
    auto result = level_set::derivePlanarMaterialSignedDistance(cut, assembly::MeshAccess(mesh), field);
    if (result.interface_segments == 0)
        result.coefficients = phaseIndicators(cut, field, comm);
    std::exception_ptr failure;
    try {
        const auto& name = system.fieldRecord(region.level_set).name;
        const auto handle = mesh.has_field(EntityKind::Vertex, name)
            ? mesh.field_handle(EntityKind::Vertex, name)
            : mesh.attach_field(EntityKind::Vertex, name, FieldScalarType::Float64, 1);
        if (mesh.field_type(handle) != FieldScalarType::Float64)
            throw std::invalid_argument("A prescribed material seed must use Float64 mesh values");
        auto* phi = mesh.field_data_as<double>(handle);
        const auto stride = mesh.field_components(handle);
        const auto* entities = field.getEntityDofMap();
        if (!entities) throw std::logic_error("Carried distance requires vertex rows");
        for (std::size_t i = 0; i < mesh.n_vertices(); ++i) {
            const auto row = entities->getVertexDofs(static_cast<GlobalIndex>(i));
            if (row.size() != 1) throw std::logic_error("Carried distance requires one row per vertex");
            phi[i * stride] = result.coefficients.at(row.front());
        }
        if (use == MaterialDistanceUse::AcceptedField)
            system.setPrescribedFieldCoefficients(region.level_set, result.coefficients);
    } catch (...) { failure = std::current_exception(); }
    systems::requireCollectivePhasePreparation(failure, comm, "publish accepted material distance");
    return result;
}

void writePlanarMaterialResults(const SimulationComponents& sim, const Cut& cut, const Region& region,
                                const MeshIOOptions& options)
{
    auto& system = *sim.fe_system;
    auto& background = *sim.primary_mesh;
    const auto mesh_comm = systems::activeMeshCommunicator(system);
    const systems::CollectiveCommunicator comm(mesh_comm);
    const assembly::MeshAccess mesh(background);
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
    const auto velocity_field = region.fields.at(0).field, pressure_field = region.fields.at(1).field;
    const auto solution = flow::capturePlanarMaterialFlowHistory(system, *sim.time_history, velocity_field,
                                                                 pressure_field, layout, cut);
    const auto& velocity_name = system.fieldRecord(velocity_field).name;
    const auto& pressure_name = system.fieldRecord(pressure_field).name;
    std::vector<interfaces::PlanarMaterialTriangle> triangles;
    std::vector<std::size_t> incident_rows;
    std::exception_ptr failure;
    try {
        triangles = cut.mapP1Displacement(mesh, [](const auto&) { return interfaces::PlanarTriangleCoordinates{}; });
        if (triangles.size() > static_cast<std::size_t>(std::numeric_limits<index_t>::max()) / 3)
            throw std::length_error("Material visualization exceeds local mesh indices");
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            const auto parent = mesh.getCellGlobalId(cell);
            const auto corners = cut.negativeCornerRegions(static_cast<MeshIndex>(cell));
            for (std::size_t k = 0; k < corners.size(); ++k)
                for (const auto region : corners[k]) incident_rows.push_back(layout.ownerVolumeRows(parent, region)[k]);
        });
    } catch (...) { failure = std::current_exception(); }
    systems::requireCollectivePhasePreparation(failure, comm, "prepare material output triangles");
    incident_rows = systems::collectiveIndexUnion(std::move(incident_rows), layout.numRows(), comm,
                                                  "physical material corner rows");
    const std::array<std::uint64_t, 1> local_size{triangles.size()};
    const auto counts = systems::collectiveGatherWords(local_size, comm, "material output cell counts");
    const auto first = std::accumulate(counts.begin(), counts.begin() + comm.rank(), std::uint64_t{0});
    Mesh output(mesh_comm);
    try {
        const auto count = triangles.size();
        std::vector<real_t> points;
        points.reserve(6 * count);
        std::vector<index_t> nodes(3 * count);
        std::iota(nodes.begin(), nodes.end(), index_t{0});
        std::vector<offset_t> offsets(count + 1);
        for (std::size_t i = 0; i < count; ++i) {
            offsets[i + 1] = static_cast<offset_t>(3 * (i + 1));
            for (const auto& x : triangles[i].departure) points.insert(points.end(), x.begin(), x.begin() + 2);
        }
        const CellShape triangle{CellFamily::Triangle, 3, 1};
        output.base().build_from_arrays(2, std::move(points), std::move(offsets), std::move(nodes),
                                        std::vector<CellShape>(count, triangle));
        std::vector<svmp::gid_t> vertex_ids(3 * count), cell_ids(count);
        std::iota(vertex_ids.begin(), vertex_ids.end(), static_cast<svmp::gid_t>(3 * first));
        std::iota(cell_ids.begin(), cell_ids.end(), static_cast<svmp::gid_t>(first));
        output.set_vertex_gids(std::move(vertex_ids));
        output.set_cell_gids(std::move(cell_ids));
        auto* velocity = nodalValues(output, velocity_name, 2);
        auto* pressure = nodalValues(output, pressure_name, 1);
        auto parents = output.attach_field(EntityKind::Volume, "BackgroundCellID", FieldScalarType::Int64, 1);
        auto regions = output.attach_field(EntityKind::Volume, "MaterialRegionID", FieldScalarType::Int64, 1);
        auto components = output.attach_field(EntityKind::Volume, "MaterialComponentID", FieldScalarType::Int64, 1);
        const auto component_for_row = layout.componentRows();
        for (std::size_t t = 0; t < count; ++t) {
            const auto& tri = triangles[t];
            const auto& rows = layout.ownerVolumeRows(tri.source_parent_global_id, tri.source_region);
            interfaces::PlanarTriangleCoordinates u{}, p{};
            for (std::size_t i = 0; i < 3; ++i) {
                u[i] = {solution.velocity(rows[i], 0), solution.velocity(rows[i], 1), 0};
                p[i][0] = solution.pressure(rows[i]);
            }
            const auto vertex_u = tri.sourceP1VertexValues(u);
            const auto vertex_p = tri.sourceP1VertexValues(p);
            for (std::size_t i = 0; i < 3; ++i) {
                std::copy_n(vertex_u[i].begin(), 2, velocity + 2 * (3 * t + i));
                pressure[3 * t + i] = vertex_p[i][0];
            }
            output.base().field_data_as<std::int64_t>(parents)[t] = tri.source_parent_global_id;
            output.base().field_data_as<std::int64_t>(regions)[t] = std::bit_cast<std::int64_t>(tri.source_region);
            output.base().field_data_as<std::int64_t>(components)[t] = component_for_row.at(rows[0]);
        }
        velocity = nodalValues(background, velocity_name, 2);
        pressure = nodalValues(background, pressure_name, 1);
        std::map<GlobalIndex, GlobalIndex> unique_rows;
        for (const auto index : incident_rows) {
            const auto r = static_cast<GlobalIndex>(index);
            const auto [it, fresh] = unique_rows.emplace(layout.key(r).vertex_global_id, r);
            if (!fresh) it->second = INVALID_GLOBAL_INDEX;
        }
        const auto missing = std::numeric_limits<Real>::quiet_NaN();
        for (GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            const auto it = unique_rows.find(mesh.vertexGlobalId(v));
            const bool wet = it != unique_rows.end() && it->second != INVALID_GLOBAL_INDEX;
            pressure[v] = wet ? solution.pressure(it->second) : missing;
            for (LocalIndex d = 0; d < 2; ++d)
                velocity[2*v+d] = wet ? solution.velocity(it->second, d) : missing;
        }
    } catch (...) { failure = std::current_exception(); }
    systems::requireCollectivePhasePreparation(failure, comm, "evaluate material output fields");
    output.save_parallel(options);
}
} // namespace application::core
