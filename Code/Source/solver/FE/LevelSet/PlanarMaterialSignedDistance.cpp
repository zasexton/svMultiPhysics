/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "LevelSet/PlanarMaterialSignedDistance.h"

#include "Assembly/MeshAccess.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#include "LevelSet/detail/PlanarSegmentDistance.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

namespace svmp::FE::level_set
{
namespace
{
using interfaces::PlanarMaterialCut;
using systems::CollectiveCommunicator;

// The two Triangle3 facets incident to each corner, in parent basis order.
std::optional<std::size_t> parentCorner(std::uint8_t facet_mask)
{
    constexpr std::array<std::uint8_t, 3> masks{0b101, 0b011, 0b110};
    const auto it = std::find(masks.begin(), masks.end(), facet_mask);
    if (it == masks.end())
        return std::nullopt;
    return static_cast<std::size_t>(it - masks.begin());
}

struct LocalVertex {
    GlobalIndex row{INVALID_GLOBAL_INDEX};
    bool negative{};
};

struct LocalGeometry {
    std::vector<LocalVertex> vertices;
    std::vector<std::size_t> wall_rows;
    std::vector<std::uint64_t> endpoints;
    bool negative_volume{}, positive_volume{};
};

// Endpoint packet: physical x, y, and either its exact background corner DOF
// or one of these non-corner locations. Only true wall ends may generate a ray.
constexpr auto interior_endpoint = std::numeric_limits<std::uint64_t>::max();
constexpr auto wall_endpoint = interior_endpoint - 1;

LocalGeometry localGeometry(const PlanarMaterialCut& cut, const assembly::MeshAccess& mesh,
                            const dofs::DofHandler& field)
{
    const auto* entities = field.getEntityDofMap();
    if (mesh.dimension() != 2 || !field.isFinalized() || !entities)
        throw std::invalid_argument("carried signed distance requires a planar mesh and a scalar P1 field");
    (void)interfaces::detail::PlanarMaterialCutBuilder::validateLayoutCharts(cut, mesh);
    LocalGeometry data;
    data.vertices.resize(static_cast<std::size_t>(mesh.numVertices()));
    std::vector<GlobalIndex> nodes;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        mesh.getCellNodes(cell, nodes);
        const auto rows = field.getCellDofs(cell);
        if (mesh.getCellType(cell) != ElementType::Triangle3 || mesh.getCellGeometryOrder(cell) != 1 ||
            nodes.size() != 3 || rows.size() != 3)
            throw std::invalid_argument(
                "carried signed distance requires scalar P1 on affine Triangle3 cells");
        for (std::size_t i = 0; i < 3; ++i) {
            const auto row = entities->getVertexDofs(nodes[i]);
            if (row.size() != 1 || row.front() < 0 || row.front() >= field.getNumDofs() ||
                row.front() != rows[i])
                throw std::invalid_argument(
                    "carried signed distance requires one field DOF at each parent vertex");
            data.vertices.at(static_cast<std::size_t>(nodes[i])).row = row.front();
        }
    });

    // A parent corner is an extreme point of the triangle. Its membership in
    // a closed negative region is exactly its incidence on a retained simplex
    // vertex. The producer's facet masks retain that incidence before rounding.
    for (const auto& region : cut.domain.volumeRegions()) {
        if (!mesh.isOwnedCell(region.parent_cell))
            continue;
        if (region.side == geometry::CutIntegrationSide::Negative) {
            data.negative_volume = true;
            mesh.getCellNodes(region.parent_cell, nodes);
            for (const auto& simplex : region.reference_subcells) {
                for (std::size_t i = 0; i < simplex.vertex_count; ++i) {
                    if (const auto corner = parentCorner(simplex.parent_facet_masks[i])) {
                        const auto node = static_cast<std::size_t>(nodes[*corner]);
                        data.vertices[node].negative = true;
                    }
                }
            }
        } else {
            data.positive_volume = true;
        }
    }

    std::map<GlobalIndex, unsigned> wall_facets;
    mesh.forEachPhysicalBoundaryFace([&](GlobalIndex face, GlobalIndex cell) {
        const auto edge = static_cast<std::size_t>(mesh.getLocalFaceIndex(face, cell));
        if (edge >= 3)
            throw std::invalid_argument("invalid carried signed-distance boundary facet");
        wall_facets[cell] |= 1u << edge;
        mesh.getCellNodes(cell, nodes);
        for (const auto i : {edge, (edge + 1) % 3})
            data.wall_rows.push_back(
                static_cast<std::size_t>(data.vertices[static_cast<std::size_t>(nodes[i])].row));
    });
    for (const auto& fragment : cut.domain.fragments()) {
        if (!mesh.isOwnedCell(fragment.parent_cell))
            continue;
        if (fragment.vertices.size() != 2 || fragment.kind != interfaces::CutInterfaceFragmentKind::Segment)
            throw std::invalid_argument("carried signed distance requires an exposed segment");
        mesh.getCellNodes(fragment.parent_cell, nodes);
        const auto mapping = geometry::makeCutCellGeometryMapping(mesh, fragment.parent_cell);
        const auto facets = wall_facets.find(fragment.parent_cell);
        for (const auto& vertex : fragment.vertices) {
            const auto mask = vertex.parent_facet_mask;
            const auto& xi = vertex.parent_coordinate;
            const auto x = mapping->map_to_physical({xi[0], xi[1], xi[2]});
            auto location =
                facets != wall_facets.end() && (facets->second & mask) ? wall_endpoint : interior_endpoint;
            if (const auto corner = parentCorner(mask)) {
                const auto node = nodes[*corner];
                location = static_cast<std::uint64_t>(data.vertices[static_cast<std::size_t>(node)].row);
            }
            data.endpoints.insert(data.endpoints.end(), {std::bit_cast<std::uint64_t>(x[0]),
                                                         std::bit_cast<std::uint64_t>(x[1]), location});
        }
    }
    return data;
}

std::vector<Real> sample(const assembly::MeshAccess& mesh, const LocalGeometry& local,
                         const std::vector<std::uint64_t>& endpoints,
                         const std::vector<std::size_t>& wall_rows, Real isovalue, std::size_t field_size,
                         std::size_t& open_ends)
{
    std::vector<Real> segments;
    std::vector<std::uint8_t> boundary_ends;
    std::set<std::size_t> coincident;
    for (std::size_t i = 0; i < endpoints.size(); i += 3) {
        segments.push_back(std::bit_cast<Real>(endpoints[i]));
        segments.push_back(std::bit_cast<Real>(endpoints[i + 1]));
        const auto location = endpoints[i + 2];
        const bool corner = location < wall_endpoint;
        if (corner)
            coincident.insert(static_cast<std::size_t>(location));
        boundary_ends.push_back(location == wall_endpoint ||
                                (corner && std::binary_search(wall_rows.begin(), wall_rows.end(), location)));
    }
    const auto rays = detail::openEnds(segments, boundary_ends);
    open_ends = rays.size();
    std::vector<Real> values(field_size, std::numeric_limits<Real>::infinity());
    for (std::size_t v = 0; v < local.vertices.size(); ++v) {
        const auto& vertex = local.vertices[v];
        if (vertex.row == INVALID_GLOBAL_INDEX)
            continue;
        const auto row = static_cast<std::size_t>(vertex.row);
        if (coincident.contains(row)) {
            values[row] = isovalue;
        } else {
            const auto x = mesh.getNodeCoordinates(static_cast<GlobalIndex>(v));
            const Real distance = detail::distanceToSegments({x[0], x[1]}, segments, rays);
            values[row] = isovalue + (vertex.negative ? -distance : distance);
        }
        if (!std::isfinite(values[row]))
            throw std::range_error("unrepresentable carried signed distance");
    }
    return values;
}
} // namespace

PlanarMaterialSignedDistance derivePlanarMaterialSignedDistance(const PlanarMaterialCut& cut,
                                                                const assembly::MeshAccess& mesh,
                                                                const dofs::DofHandler& field)
{
#if FE_HAS_MPI && defined(MESH_HAS_MPI)
    const CollectiveCommunicator comm(mesh.communicator());
#else
    const CollectiveCommunicator comm;
#endif
    std::exception_ptr failure;
    LocalGeometry local;
    try {
#if FE_HAS_MPI
        if (comm.isParallel()) {
            int agreement = MPI_UNEQUAL;
            if (field.mpiComm() != MPI_COMM_NULL)
                MPI_Comm_compare(comm.native(), field.mpiComm(), &agreement);
            if (agreement != MPI_IDENT && agreement != MPI_CONGRUENT)
                throw std::invalid_argument("carried signed distance field and mesh communicators differ");
        }
#endif
        local = localGeometry(cut, mesh, field);
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, "carried signed distance geometry");
    const auto field_size = static_cast<std::size_t>(field.getNumDofs());
    const Real requested_isovalue = cut.domain.request().isovalue;
    const Real isovalue = requested_isovalue == 0 ? Real{0} : requested_isovalue;
    const std::array<std::uint64_t, 3> identity{field_size, cut.trajectorySourceDigest(),
                                                std::bit_cast<std::uint64_t>(isovalue)};
    if (!systems::collectiveCanonicalWordsAgree(identity, comm, "carried signed distance"))
        throw std::invalid_argument("carried signed distance cut or field size differs across ranks");

    const auto endpoints =
        systems::collectiveGatherWords(local.endpoints, comm, "carried signed distance segments");
    PlanarMaterialSignedDistance result;
    result.interface_segments = endpoints.size() / 6;
    result.has_negative_volume = systems::collectiveAnyTrue(local.negative_volume, comm);
    result.has_positive_volume = systems::collectiveAnyTrue(local.positive_volume, comm);
    if (endpoints.empty())
        return result;
    const auto wall_rows =
        systems::collectiveIndexUnion(std::move(local.wall_rows), field_size, comm, "carried wall vertices");
    try {
        result.coefficients =
            sample(mesh, local, endpoints, wall_rows, isovalue, field_size, result.open_ends);
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, "carried signed distance sampling");

    // Only the prescribed field buffer is indexed by every global field row.
    // Each rank supplied the vertices of its own cells. MIN selects the
    // finite sample at shared/remote rows and the closed negative membership.
#if FE_HAS_MPI
    if (comm.isParallel()) {
        auto values = std::span(result.coefficients);
        while (!values.empty()) {
            const int count = static_cast<int>(
                std::min(values.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));
            MPI_Allreduce(MPI_IN_PLACE, values.data(), count, MPI_DOUBLE, MPI_MIN, comm.native());
            values = values.subspan(static_cast<std::size_t>(count));
        }
    }
#endif
    if (std::find(result.coefficients.begin(), result.coefficients.end(),
                  std::numeric_limits<Real>::infinity()) != result.coefficients.end())
        throw std::invalid_argument(
            "carried signed distance field contains a row without a background vertex");
    return result;
}
} // namespace svmp::FE::level_set
