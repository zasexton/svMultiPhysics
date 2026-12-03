/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialTransport.h"

#include <algorithm>
#include <set>

namespace svmp::FE::systems
{
namespace
{
using Triangle = interfaces::PlanarMaterialTriangle;
using Coordinates = interfaces::PlanarTriangleCoordinates;
using Point = std::array<Real, 3>;
using Tags = std::array<std::uint64_t, 3>;

CollectiveCommunicator communicator()
{
#if FE_HAS_MPI
    return CollectiveCommunicator(MPI_COMM_WORLD);
#else
    return {};
#endif
}

// Zero halo. Each owner uses a different local vertex numbering. The shared
// edge has opposite orientations in the two reference charts.
std::shared_ptr<svmp::Mesh> square(const CollectiveCommunicator& comm, bool reverse, Real width = 1)
{
    const std::array<Point, 4> corners{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}};
    const std::array<std::array<unsigned, 3>, 2> cells{{{0, 1, 2}, {1, 3, 2}}};
    const std::array<svmp::gid_t, 4> vertex_ids{13, 2, 19, 5};
    const auto numbering = (comm.rank() == 1) != reverse ? std::array{2u, 0u, 3u, 1u} : std::array{0u, 1u, 2u, 3u};
    std::vector<double> coords;
    std::vector<svmp::gid_t> ids;
    for (const auto i : numbering) {
        coords.insert(coords.end(), {width * corners[i][0], corners[i][1]});
        ids.push_back(vertex_ids[i]);
    }
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::gid_t> parents;
    for (unsigned i = 0; i < 2; ++i) {
        const auto c = reverse ? 1u - i : i;
        if (comm.isParallel() && i != static_cast<unsigned>(comm.rank())) continue;
        for (const auto vertex : cells[c])
            nodes.push_back(std::find(numbering.begin(), numbering.end(), vertex) - numbering.begin());
        offsets.push_back(static_cast<svmp::offset_t>(nodes.size()));
        parents.push_back(c);
    }
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, coords, offsets, nodes, std::vector(parents.size(), tri));
    base->finalize();
    auto meshcomm = svmp::MeshComm::self();
#if FE_HAS_MPI
    if (comm.isParallel()) meshcomm = svmp::MeshComm(comm.native());
#endif
    auto mesh = std::make_shared<svmp::Mesh>(std::move(base), meshcomm);
    mesh->set_vertex_gids(ids);
    mesh->set_cell_gids(parents);
    for (std::size_t i = 0; i < parents.size(); ++i)
        mesh->set_ownership(static_cast<svmp::index_t>(i), svmp::EntityKind::Volume, svmp::Ownership::Owned, comm.rank());
    return mesh;
}

interfaces::CutInterfaceDomainRequest request(unsigned step)
{
    interfaces::CutInterfaceDomainRequest r;
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("material", 1, step);
    r.generated_domain_id = "material";
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

Triangle seed(GlobalIndex parent, LocalIndex simplex, const Coordinates& p, Tags edges, Real width = 1)
{
    Triangle t;
    t.source_parent_global_id = parent;
    t.source_region = 20u + static_cast<std::uint64_t>(parent);
    t.source_simplex = simplex;
    t.source_coordinates = t.departure = t.arrival = p;
    for (auto& xi : t.source_coordinates) {
        xi[0] /= width;
        if (parent == 1) xi = {xi[0] + xi[1] - 1, 1 - xi[0], 0};
    }
    t.interface_edges = edges;
    return t;
}

void expectSupport(const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm,
                   Real expected_area, const std::set<std::uint64_t>& expected_edges)
{
    Real area = 0;
    for (const auto& piece : cut.overlaps) area += piece.source_measure * piece.jacobian;
    EXPECT_NEAR(collectiveSumDouble(area, comm), expected_area, 1.e-14);
    const auto edges = collectiveGatherWords(cut.interface_edges, comm, "test material edge labels");
    EXPECT_EQ((std::set<std::uint64_t>{edges.begin(), edges.end()}), expected_edges);
}

TEST(PlanarMaterialSources, MatchesTheMovingMiddleVertexAcrossOwnedFaces)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // The compact vertical subdivision through e intersects the shared face
    // at exact parameter 1/3. Its physical y and reference weights need the wire chart.
    const Real width = 3;
    const Point a{.75, .75, 0}, b{2.25, .25, 0}, d{.75, .25, 0}, e{1, .125, 0}, f{2.25, .75, 0};
    const Point middle{1, 2./3, 0};
    const std::set<std::uint64_t> boundary{101, 102, 103, 104, 105};
    for (const bool reverse : {false, true}) {
        const auto native = square(comm, reverse, width);
        const assembly::MeshAccess mesh(*native);
        EXPECT_EQ(mesh.numCells(), comm.isParallel() ? 1 : 2);
        std::vector<Triangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) == 0) {
                seeds.push_back(seed(0, 0, {a, d, e}, {101, 102, 0}, width));
                seeds.push_back(seed(0, 1, {a, e, b}, {0, 103, 0}, width));
            } else {
                seeds.push_back(seed(1, 0, {b, f, a}, {104, 105, 0}, width));
            }
        });
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
        auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
        std::set<GlobalIndex> parents_at_middle;
        for (auto& t : sources) {
            Coordinates motion{};
            for (std::size_t i = 0; i < 3; ++i)
                if (t.departure[i] == middle) {
                    parents_at_middle.insert(t.source_parent_global_id);
                    motion[i] = {1./32, 0, 0};
                }
            t = t.withVertexDisplacements(motion);
        }
        EXPECT_EQ(collectiveSumSize(parents_at_middle.size(), comm), 2u);
        auto moved = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
        expectSupport(moved, comm, 27./32, boundary);
        // Revisiting either rigid position cuts the same support, even though
        // old trajectory triangles have crossed both owners in the meantime.
        std::array<std::size_t, 2> source_counts{};
        for (unsigned step = 0; step < 6; ++step) {
            auto next = conformingPlanarMaterialSources(moved, mesh, comm);
            const auto count = collectiveSumSize(next.size(), comm);
            if (step < 2) source_counts[step] = count;
            else EXPECT_EQ(count, source_counts[step % 2]);
            Coordinates translation;
            translation.fill({step % 2 ? -1./16 : 1./16, 0, 0});
            for (auto& t : next) t = t.withVertexDisplacements(translation);
            moved = buildDistributedPlanarMaterialCut(request(3 + step), mesh, next, comm);
            expectSupport(moved, comm, 27./32, boundary);
        }
    }
}

TEST(PlanarMaterialSources, PreservesAHoleWhileItsCornerLeavesAnInteriorSubdivisionEdge)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> seeds;
    const auto quad = [&](Point a, Point b, Point c, Point d, std::array<std::uint64_t, 4> edges) {
        seeds.push_back(seed(0, static_cast<LocalIndex>(seeds.size()), {a, b, c}, {edges[0], edges[1], 0}));
        seeds.push_back(seed(0, static_cast<LocalIndex>(seeds.size()), {a, c, d}, {0, edges[2], edges[3]}));
    };
    const Point corner{.25, .25, 0};
    if (comm.rank() == 0) {
        quad({.125,.125,0}, {.25,.125,0}, {.25,.375,0}, {.125,.375,0}, {1,0,3,4});
        quad({.25,.125,0}, {.375,.125,0}, {.375,.1875,0}, corner, {1,0,5,0});
        quad(corner, {.375,.3125,0}, {.375,.375,0}, {.25,.375,0}, {7,0,3,0});
        quad({.375,.125,0}, {.5,.125,0}, {.5,.375,0}, {.375,.375,0}, {1,2,3,6});
    }
    const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
    auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
    for (auto& t : sources) {
        Coordinates motion{};
        for (std::size_t i = 0; i < 3; ++i)
            if (t.departure[i] == corner) motion[i] = {1./32, 0, 0};
        t = t.withVertexDisplacements(motion);
    }
    const auto moved = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
    expectSupport(moved, comm, 45./512, {1, 2, 3, 4, 5, 6, 7});
}

TEST(PlanarMaterialSources, PointTouchingRegionsKeepIndependentVertexMotion)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const Point tip{.5, .5, 0};
    const auto native = square(comm, true);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> seeds;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) == 0)
            seeds.push_back(seed(0, 0, {{{.25, .375, 0}, tip, {.25, .625, 0}}}, {31, 32, 33}));
        else
            seeds.push_back(seed(1, 0, {{tip, {.75, .375, 0}, {.75, .625, 0}}}, {41, 42, 43}));
    });
    const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
    auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
    std::set<std::uint64_t> tip_regions;
    for (auto& t : sources) {
        if (std::find(t.departure.begin(), t.departure.end(), tip) != t.departure.end())
            tip_regions.insert(t.source_region);
        Coordinates motion;
        motion.fill({t.source_parent_global_id == 0 ? -1./32 : 1./32, 0, 0});
        t = t.withVertexDisplacements(motion);
    }
    const auto region_words = collectiveGatherWords(std::vector<std::uint64_t>(tip_regions.begin(), tip_regions.end()),
                                                     comm, "test point contact");
    EXPECT_EQ((std::set<std::uint64_t>(region_words.begin(), region_words.end())).size(), 2u);
    const auto moved = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
    expectSupport(moved, comm, 1./16, {31, 32, 33, 41, 42, 43});
}
} // namespace
} // namespace svmp::FE::systems
#endif
