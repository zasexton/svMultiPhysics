/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "LevelSet/PlanarMaterialSignedDistance.h"

#include "Assembly/MeshAccess.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Interfaces/detail/PlanarMaterialBoundaryPoint.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#include "LevelSet/detail/PlanarSegmentDistance.h"
#include "Systems/SystemCollectives.h"

#include <boost/multiprecision/cpp_bin_float.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <optional>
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

// An endpoint tag is its exact background corner DOF or a non-corner location.
// Only true wall ends may continue beyond an exposed segment.
constexpr auto interior_endpoint = std::numeric_limits<std::uint64_t>::max();
constexpr auto wall_endpoint = interior_endpoint - 1;

LocalGeometry localGeometry(const PlanarMaterialCut& cut, const assembly::MeshAccess& mesh,
                            const dofs::DofHandler& field)
{
    const auto* entities = field.getEntityDofMap();
    if (mesh.dimension() != 2 || !field.isFinalized() || !entities)
        throw std::invalid_argument("carried signed distance requires a planar mesh and a scalar P1 field");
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
    data.endpoints = interfaces::detail::PlanarMaterialCutBuilder::ownedBoundaryEndpointWords(
        cut, mesh, [&](MeshIndex parent, std::uint8_t mask) {
            if (const auto corner = parentCorner(mask)) {
                mesh.getCellNodes(parent, nodes);
                const auto node = static_cast<std::size_t>(nodes[*corner]);
                return static_cast<std::uint64_t>(data.vertices[node].row);
            }
            const auto faces = wall_facets.find(parent);
            return faces != wall_facets.end() && (faces->second & mask) ? wall_endpoint : interior_endpoint;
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

    return data;
}

using interfaces::detail::ExactPlanarPoint;
using Rational = ExactPlanarPoint::value_type;

struct PhysicalSegment {
    std::array<ExactPlanarPoint, 2> ends;
    ExactPlanarPoint tangent;
    Rational length_squared;
    std::array<bool, 2> open{};
    detail::Point2 lower{}, upper{};

    Rational squaredDistance(const ExactPlanarPoint& x) const
    {
        const Rational dx = x[0] - ends[0][0], dy = x[1] - ends[0][1];
        const Rational projection = dx * tangent[0] + dy * tangent[1];
        if (!open[0] && projection < 0)
            return dx * dx + dy * dy;
        if (!open[1] && projection > length_squared) {
            const Rational bx = x[0] - ends[1][0], by = x[1] - ends[1][1];
            return bx * bx + by * by;
        }
        const Rational cross = dx * tangent[1] - dy * tangent[0];
        return cross * cross / length_squared;
    }
};

std::vector<PhysicalSegment> physicalSegments(std::span<const std::uint64_t> words,
                                              const std::vector<std::size_t>& wall_rows,
                                              std::size_t& open_count)
{
    std::vector<PhysicalSegment> segments;
    std::vector<std::uint8_t> wall;
    const Real infinity = std::numeric_limits<Real>::infinity();
    while (!words.empty()) {
        auto& segment = segments.emplace_back();
        for (auto& point : segment.ends) {
            if (words.empty())
                throw std::invalid_argument("missing carried segment endpoint");
            const auto location = words.front();
            words = words.subspan(1);
            point = interfaces::detail::readBoundaryPoint(words);
            wall.push_back(location == wall_endpoint ||
                           (location < wall_endpoint &&
                            std::binary_search(wall_rows.begin(), wall_rows.end(), location)));
        }
        for (std::size_t d = 0; d < 2; ++d) {
            const auto& a = segment.ends[0][d];
            const auto& b = segment.ends[1][d];
            segment.tangent[d] = b - a;
            segment.lower[d] = std::nextafter(static_cast<Real>(std::min(a, b)), -infinity);
            segment.upper[d] = std::nextafter(static_cast<Real>(std::max(a, b)), infinity);
        }
        const auto& u = segment.tangent;
        segment.length_squared = u[0] * u[0] + u[1] * u[1];
        if (segment.length_squared == 0)
            throw std::invalid_argument("degenerate registered carried segment");
    }
    const auto point = [&](std::size_t end) -> const ExactPlanarPoint& {
        return segments[end / 2].ends[end % 2];
    };
    detail::forEachOpenSegmentEnd(segments.size(), point, wall, [&](std::size_t end) {
        segments[end / 2].open[end % 2] = true;
        ++open_count;
    });
    return segments;
}

Real physicalDistance(const std::array<Real, 3>& vertex, const std::vector<PhysicalSegment>& segments)
{
    const ExactPlanarPoint x{vertex[0], vertex[1]};
    const Real infinity = std::numeric_limits<Real>::infinity();
    Real distance = infinity;
    std::optional<Rational> smallest;
    detail::Point2 lo{-infinity, -infinity}, hi{infinity, infinity};
    for (const auto& segment : segments) {
        // Disjoint outward-rounded boxes cannot improve the incumbent distance.
        // Open ends continue beyond the segment's box.
        if (!segment.open[0] && !segment.open[1] &&
            (lo[0] > segment.upper[0] || hi[0] < segment.lower[0] || lo[1] > segment.upper[1] ||
             hi[1] < segment.lower[1]))
            continue;
        auto squared = segment.squaredDistance(x);
        if (squared == 0)
            return 0;
        if (smallest && squared >= *smallest)
            continue;
        smallest = std::move(squared);
        // The squared distance can exceed the Real exponent range at either end,
        // while its square root is an ordinary representable physical distance.
        using Wide = boost::multiprecision::cpp_bin_float_quad;
        distance = static_cast<Real>(sqrt(static_cast<Wide>(*smallest)));
        const Real radius = std::nextafter(distance, infinity);
        for (std::size_t d = 0; d < 2; ++d) {
            lo[d] = std::nextafter(vertex[d] - radius, -infinity);
            hi[d] = std::nextafter(vertex[d] + radius, infinity);
        }
    }
    if (!std::isfinite(distance) || distance == 0)
        throw std::range_error("unrepresentable nonzero physical carried distance");
    return distance;
}

void sample(const assembly::MeshAccess& mesh, const LocalGeometry& local,
            const std::vector<std::uint64_t>& endpoints, const std::vector<std::size_t>& wall_rows,
            Real isovalue, std::size_t field_size, PlanarMaterialSignedDistance& result)
{
    const auto segments = physicalSegments(endpoints, wall_rows, result.open_ends);
    result.interface_segments = segments.size();
    result.coefficients.assign(field_size, std::numeric_limits<Real>::infinity());
    for (std::size_t v = 0; v < local.vertices.size(); ++v) {
        const auto& vertex = local.vertices[v];
        if (vertex.row == INVALID_GLOBAL_INDEX)
            continue;
        const auto x = mesh.getNodeCoordinates(static_cast<GlobalIndex>(v));
        const Real distance = physicalDistance(x, segments);
        const Real value = isovalue + (vertex.negative ? -distance : distance);
        if (!std::isfinite(value) || (distance > 0 && value == isovalue))
            throw std::range_error("carried signed distance shift cannot represent the phase");
        result.coefficients[static_cast<std::size_t>(vertex.row)] = value;
    }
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
    result.has_negative_volume = systems::collectiveAnyTrue(local.negative_volume, comm);
    result.has_positive_volume = systems::collectiveAnyTrue(local.positive_volume, comm);
    if (endpoints.empty())
        return result;
    const auto wall_rows =
        systems::collectiveIndexUnion(std::move(local.wall_rows), field_size, comm, "carried wall vertices");
    bool unrepresentable = false;
    try {
        sample(mesh, local, endpoints, wall_rows, isovalue, field_size, result);
    } catch (const std::range_error&) {
        unrepresentable = true;
    } catch (...) {
        failure = std::current_exception();
    }
    if (systems::collectiveAnyTrue(unrepresentable || failure, comm)) {
        if (systems::collectiveAnyTrue(unrepresentable, comm))
            throw std::range_error(
                "carried signed distance or its isovalue shift is unrepresentable at a background vertex");
        systems::requireCollectivePhasePreparation(failure, comm, "carried signed distance sampling");
    }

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
