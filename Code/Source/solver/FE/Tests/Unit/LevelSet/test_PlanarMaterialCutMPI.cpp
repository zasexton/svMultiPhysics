/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Mesh/Mesh.h"
#include "Systems/SystemCollectives.h"
#include "Systems/PlanarMaterialTransport.h"

#include <algorithm>
#include <set>

#include <mpi.h>

namespace svmp::FE::interfaces
{
namespace
{
using Point = std::array<Real, 3>;
using systems::CollectiveCommunicator;

std::shared_ptr<svmp::Mesh> twoTriangles(bool reverse)
{
    auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    std::vector<svmp::index_t> nodes{0, 1, 2, 1, 3, 2};
    if (reverse)
        std::rotate(nodes.begin(), nodes.begin() + 3, nodes.end());
    mesh->build_from_arrays_global_and_partition(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, nodes, {tri, tri},
                                                 svmp::PartitionHint::Cells, 1,
                                                 {{"partition_method", "block"}});
    return mesh;
}

CutInterfaceDomainRequest materialRequest()
{
    CutInterfaceDomainRequest r;
    r.interface_marker = 92;
    r.source = LevelSetInterfaceSource::fromEvaluator("carried", 1, 2);
    r.generated_domain_id = "carried";
    r.quadrature_order = 2;
    return r;
}

TEST(PlanarMaterialCutMPI, MovesOwnedMaterialAcrossBothOrientationsOfAPartition)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    std::set<int> departure_owners;
    for (const bool reverse : {false, true}) {
        const auto mesh = twoTriangles(reverse);
        assembly::MeshAccess access(*mesh);
        GlobalIndex departure = -1, arrival = -1;
        int departure_owner = -1, arrival_owner = -1;
        access.forEachCell([&](GlobalIndex cell) {
            std::vector<Point> nodes;
            access.getCellCoordinates(cell, nodes);
            const bool first = std::find(nodes.begin(), nodes.end(), Point{0, 0, 0}) != nodes.end();
            (first ? departure : arrival) = access.getCellGlobalId(cell);
            (first ? departure_owner : arrival_owner) = access.getCellOwnerRank(cell);
        });
        ASSERT_NE(departure_owner, arrival_owner);
        departure_owners.insert(departure_owner);
        std::vector<PlanarMaterialTriangle> input;
        if (comm.rank() == departure_owner) {
            auto& t = input.emplace_back();
            t.source_parent_global_id = departure;
            t.source_region = 177;
            t.source_coordinates = t.departure =
                t.arrival = {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}};
            t.interface_edges = {33, 34, 35};
            for (auto& x : t.arrival) {
                x[0] += .5;
                x[1] += .5;
            }
        }
        const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm);
        EXPECT_EQ(cut.domain.fragments().size(), 3u); // owner and its halo see the same boundary
        EXPECT_EQ(cut.overlaps.size(), comm.rank() == arrival_owner ? 1u : 0u);
        Real area = 0, first_moment = 0;
        for (const auto& p : cut.overlaps) {
            EXPECT_EQ(access.getCellGlobalId(p.target_parent), arrival);
            EXPECT_EQ(p.source_parent_global_id, departure);
            EXPECT_EQ(p.source_region, 177u);
            area += p.source_measure;
            for (const auto& xi : p.source_coordinates)
                first_moment += p.source_measure * (xi[0] + .5) / 3;
        }
        EXPECT_NEAR(systems::collectiveSumDouble(area, comm), .03125, 1e-14);
        EXPECT_NEAR(systems::collectiveSumDouble(first_moment, comm), .03125 * (.5 + 5. / 24), 1e-14);
        const auto returned = cut.mapVertices(access, [](const auto&, const Point&, Point x) {
            x[0] -= .5;
            x[1] -= .5;
            return x;
        });
        const auto back =
            systems::buildDistributedPlanarMaterialCut(materialRequest(), access, returned, comm);
        EXPECT_EQ(back.overlaps.size(), comm.rank() == departure_owner ? 1u : 0u);
        for (const auto& p : back.overlaps) {
            EXPECT_EQ(p.source_parent_global_id, arrival);
            EXPECT_EQ(access.getCellGlobalId(p.target_parent), departure);
            EXPECT_NEAR(p.source_measure, .03125, 1e-14);
        }
    }
    EXPECT_EQ(departure_owners, (std::set<int>{0, 1}));
}

TEST(PlanarMaterialCutMPI, AllRanksRejectAnInvalidOrDuplicatedOutgoingMap)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    const auto mesh = twoTriangles(false);
    assembly::MeshAccess access(*mesh);
    std::vector<PlanarMaterialTriangle> input;
    if (comm.rank() == 0) {
        auto& tri = input.emplace_back();
        access.forEachOwnedCell(
            [&](GlobalIndex cell) { tri.source_parent_global_id = access.getCellGlobalId(cell); });
        tri.source_region = 2;
        tri.departure = tri.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
        tri.arrival = {{{3, 0, 0}, {3, 1, 0}, {4, 0, 0}}}; // folded, beyond every destination
    }
    EXPECT_THROW((void)systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm),
                 std::exception);
    if (!input.empty()) {
        std::swap(input[0].arrival[1], input[0].arrival[2]);
        input.push_back(input[0]);
    }
    EXPECT_THROW((void)systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm),
                 std::exception);
}

TEST(PlanarMaterialCutMPI, RetainsNonDyadicSharedFaceCoordinatesWhenRetracingAcrossRanks)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    const auto mesh = twoTriangles(false);
    assembly::MeshAccess access(*mesh);
    std::vector<PlanarMaterialTriangle> input;
    if (comm.rank() == 0) {
        auto& t = input.emplace_back();
        access.forEachOwnedCell(
            [&](GlobalIndex cell) { t.source_parent_global_id = access.getCellGlobalId(cell); });
        t.source_region = 31;
        t.source_coordinates = t.departure = {{{.15, .12, 0}, {.45, .15, 0}, {.21, .34, 0}}};
        t.arrival = t.departure;
        for (auto& x : t.arrival)
            x[0] += .5;
        t.interface_edges = {7, 8, 9};
    }
    const auto first = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm);
    const auto moved = first.mapVertices(access, [](const auto&, const Point&, Point x) {
        x[1] += .013;
        return x;
    });
    const auto have_chart =
        std::any_of(moved.begin(), moved.end(), [](const auto& t) { return !t.source_chart_words.empty(); });
    EXPECT_TRUE(systems::collectiveAnyTrue(have_chart, comm));
    const auto second = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, moved, comm);
    Real area = 0;
    for (const auto& piece : second.overlaps)
        area += piece.source_measure;
    EXPECT_NEAR(systems::collectiveSumDouble(area, comm), .5 * (.30 * .22 - .03 * .06), 1e-14);
    const std::set<std::uint64_t> edges(second.interface_edges.begin(), second.interface_edges.end());
    EXPECT_EQ(edges, (std::set<std::uint64_t>{7, 8, 9}));
}
} // namespace
} // namespace svmp::FE::interfaces
#endif
