/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH && defined(FE_HAS_EIGEN)
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialP1Projection.h"
#include "Systems/PlanarMaterialTransport.h"

namespace svmp::FE::systems
{
namespace
{
std::shared_ptr<svmp::Mesh> projectedSquare(int halo, int rank)
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    const std::vector<Real> points{0, 0, 1, 0, 0, 1, 1, 1};
    if (!halo) {
        auto native = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
        native->build_from_arrays_global_and_partition(2, points, {0, 3, 6}, {0, 1, 2, 1, 3, 2},
            {tri, tri}, svmp::PartitionHint::Cells, 0, {{"partition_method", "block"}});
        return native;
    }
    auto base = std::make_shared<svmp::MeshBase>();
    const auto vertices = rank == 0 ? std::vector<svmp::index_t>{0, 1, 2, 3, 2, 1}
                                    : std::vector<svmp::index_t>{1, 2, 0, 1, 3, 2};
    base->build_from_arrays(2, points, {0, 3, 6}, vertices, {tri, tri});
    base->finalize();
    auto native = std::make_shared<svmp::Mesh>(std::move(base), svmp::MeshComm(MPI_COMM_WORLD));
    native->set_vertex_gids({0, 1, 2, 3});
    native->set_cell_gids({0, 1});
    for (int cell = 0; cell < 2; ++cell)
        native->set_ownership(cell, svmp::EntityKind::Volume,
            rank == cell ? svmp::Ownership::Owned : svmp::Ownership::Ghost, cell);
    return native;
}

interfaces::CutInterfaceDomainRequest projectionRequest(std::uint64_t epoch)
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "crossing-history";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("crossing-history", 1, epoch);
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

TEST(PlanarMaterialP1ProjectionMPI, DryPeerRejectsAHiddenSourceMassLossOrEqualAreaSubstitution)
{
    using Point = std::array<Real, 3>;
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two triangle owners";
    auto native = projectedSquare(0, comm.rank());
    assembly::MeshAccess mesh(*native);
    const bool receives = mesh.getCellGlobalId(0) == 0;
    std::vector<interfaces::PlanarMaterialTriangle> seeds;
    if (receives) {
        const auto seed = [&](std::uint64_t id, interfaces::PlanarTriangleCoordinates vertices) {
            auto& t = seeds.emplace_back();
            t.source_parent_global_id = 0;
            t.source_region = id;
            t.source_coordinates = t.departure = t.arrival = vertices;
            t.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
        };
        seed(1, {{{0, 0, 0}, {.25, 0, 0}, {0, .5, 0}}});
        seed(2, {{{.5, 0, 0}, {1, 0, 0}, {.5, .5, 0}}});
    }
    const auto old = buildDistributedPlanarMaterialCut(projectionRequest(1), mesh, seeds, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    std::uint64_t first_id = 0;
    for (const auto& o : old.overlaps)
        if (o.source_region == 1)
            first_id = o.target_region;
    const auto moved = old.mapVertices(mesh, [&](const auto& r, const Point&, const Point& x) -> Point {
        return r.stable_id == first_id ? Point{2 * x[0], x[1], 0} : Point{.5 - x[1], x[0] + x[1] - .5, 0};
    });
    auto now = buildDistributedPlanarMaterialCut(projectionRequest(2), mesh, moved, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
    ASSERT_EQ(source.numRows(), 6);
    ASSERT_EQ(target.numRows(), 3);
    ASSERT_FALSE(collectiveAnyTrue(now.overlaps.size() != (receives ? 2u : 0u), comm));
    const auto all_ids = collectiveGatherWords(std::span(&first_id, 1), comm, "test source region");
    first_id = std::max(all_ids[0], all_ids[1]);
    std::vector<Real> large(6);
    for (auto row : source.ownerVolumeRows(0, first_id))
        large[static_cast<std::size_t>(row)] = std::ldexp(1., 1023);
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, large, 1, 2, comm,
        [&](auto, auto region, const auto&) { return region == first_id ? std::ldexp(1., -1074) : 1.; }),
        std::exception);
    if (receives) {
        EXPECT_NE(now.overlaps.front().source_region, now.overlaps.back().source_region);
        EXPECT_EQ(now.overlaps.front().target_region, now.overlaps.back().target_region);
        now.overlaps.back() = now.overlaps.front();
    }
    const std::vector<Real> constants(6, 2.);
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, constants, 1, 2, comm),
                 std::exception);
}

TEST(PlanarMaterialP1ProjectionMPI, AffineFieldsCrossFromAnOwnerIntoAnEmptyNeighbor)
{
    using Point = std::array<Real, 3>;
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two triangle owners";
    for (int halo : {0, 1}) {
        auto native = projectedSquare(halo, comm.rank());
        assembly::MeshAccess mesh(*native);
        GlobalIndex owned = -1;
        mesh.forEachOwnedCell([&](GlobalIndex cell) { owned = mesh.getCellGlobalId(cell); });
        std::vector<interfaces::PlanarMaterialTriangle> seed;
        if (owned == 0) {
            interfaces::PlanarMaterialTriangle t;
            t.source_parent_global_id = 0;
            t.source_region = 1;
            t.source_coordinates = t.departure = t.arrival = {{{.25, .25, 0}, {.75, .25, 0}, {.25, .75, 0}}};
            t.interface_edges = {1, 2, 3};
            seed.push_back(t);
        }
        const auto old = buildDistributedPlanarMaterialCut(projectionRequest(1), mesh, seed, comm);
        const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
        ASSERT_EQ(source.numRows(), 3);
        const std::array<Real, 6> accepted{1, -2, 3, -1, -2, 2};
        const auto stationary = old.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
        const auto still = buildDistributedPlanarMaterialCut(projectionRequest(2), mesh, stationary, comm);
        const auto same = dofs::buildPlanarMaterialP1Layout(still, mesh, comm);
        EXPECT_EQ(still.overlaps.empty(), owned == 1);
        const auto identity = projectPlanarMaterialP1(source, same, still, mesh, accepted, 2, 2, comm);
        ASSERT_EQ(identity.size(), accepted.size());
        for (std::size_t i = 0; i < accepted.size(); ++i)
            EXPECT_NEAR(identity[i], accepted[i], 5e-13);
        const auto moved = old.mapVertices(mesh, [](const auto&, const Point&, const Point& x) -> Point {
            return {x[0] + .125, x[1] + .125, 0};
        });
        const auto now = buildDistributedPlanarMaterialCut(projectionRequest(2), mesh, moved, comm);
        const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
        ASSERT_EQ(target.numRows(), 4);
        const auto projected = projectPlanarMaterialP1(source, target, now, mesh, accepted, 2, 2, comm);
        ASSERT_EQ(projected.size(), 8u);
        for (GlobalIndex row = 0; row < target.numRows(); ++row) {
            const auto vertex = target.key(row).vertex_global_id;
            const Real x = (vertex == 1 || vertex == 3 ? 1 : 0) - .125;
            const Real y = (vertex >= 2 ? 1 : 0) - .125;
            EXPECT_NEAR(projected[2 * static_cast<std::size_t>(row)], 1 + 2 * x - 3 * y, 2e-12);
            EXPECT_NEAR(projected[2 * static_cast<std::size_t>(row) + 1], -2 + x + 4 * y, 2e-12);
        }
        std::array<Real, 3> integrals{};
        for (const auto& o : now.overlaps) {
            const auto& rows = target.volumeRows(owned, o.target_region);
            if (owned == 1 && halo == 1) {
                EXPECT_NE(source.volumeRows(0, o.source_region), source.ownerVolumeRows(0, o.source_region));
            }
            for (const auto& vertex : o.target_coordinates) {
                const Point n{1 - vertex[0] - vertex[1], vertex[0], vertex[1]};
                const Real w = o.source_measure * o.jacobian / 3;
                integrals[0] += w;
                for (std::size_t i = 0; i < 3; ++i)
                    for (std::size_t k = 0; k < 2; ++k)
                        integrals[k + 1] += w * n[i] * projected[2 * static_cast<std::size_t>(rows[i]) + k];
            }
        }
        EXPECT_NEAR(collectiveSumDouble(integrals[0], comm), 1. / 8, 2e-15);
        EXPECT_NEAR(collectiveSumDouble(integrals[1], comm), 7. / 96, 2e-14);
        EXPECT_NEAR(collectiveSumDouble(integrals[2], comm), 1. / 96, 2e-14);
        // A single owner's failed callback or malformed global field aborts every participant.
        EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, accepted, 2, 2, comm,
            [&](auto, auto, const auto&) { return owned == 1 ? -1. : 1.; }), std::exception);
        const std::span<const Real> short_field(accepted.data(), owned == 0 ? 5 : 6);
        EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, short_field, 2, 2, comm),
                     std::exception);
        auto inconsistent = accepted;
        if (owned == 1)
            inconsistent[2] += .5;
        EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, inconsistent, 2, 2, comm),
                     std::exception);
    }
}
} // namespace
} // namespace svmp::FE::systems
#endif
