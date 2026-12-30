/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <limits>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialP1Projection.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Systems/PlanarMaterialP1VertexTrace.h"

namespace svmp::FE::systems
{
namespace
{
std::shared_ptr<svmp::Mesh> projectedSquare(int halo, int rank, Real top_right_x = 1.)
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    const std::vector<Real> points{0, 0, 1, 0, 0, 1, top_right_x, 1};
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

TEST(PlanarMaterialP1ProjectionMPI, ChecksVelocityCorrectionRangeAcrossSourceOwners)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two receiving cells";
    const auto native = projectedSquare(0, comm.rank());
    const assembly::MeshAccess mesh(*native);
    // Detached patches let each owner supply an independent velocity while
    // the field itself is replicated in the canonical receiving layout.
    for (bool two_sources : {false, true}) {
        std::vector<interfaces::PlanarMaterialTriangle> owned;
        mesh.forEachOwnedCell([&](GlobalIndex c) {
            const auto id = mesh.getCellGlobalId(c);
            if (id == 1 && !two_sources) return;
            auto& t = owned.emplace_back();
            t.source_parent_global_id = id;
            t.source_region = 1 + id;
            t.source_coordinates = {{{.125,.125,0}, {.25,.125,0}, {.125,.25,0}}};
            t.arrival = t.departure = id == 0 ? t.source_coordinates :
                interfaces::PlanarTriangleCoordinates{{{.875,.875,0}, {.75,.875,0}, {.875,.75,0}}};
            t.interface_edges = {1,2,3};
        });
        const auto cut = buildDistributedPlanarMaterialCut(projectionRequest(1), mesh, owned, comm);
        const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
        const auto unit = std::numeric_limits<Real>::denorm_min();
        std::vector<Real> field(2 * layout.numRows());
        const auto correct = [&](Real elapsed = 1.) {
            return correctPlanarMaterialP1Trajectories(owned, cut, layout, mesh, field, elapsed, comm);
        };
        for (GlobalIndex row = 0; row < layout.numRows(); ++row) {
            const auto& key = layout.key(row);
            // Node 1 has barycentric weight below 1/2 in both patches.
            if (key.vertex_global_id == 1) field[2 * row] = unit;
        }
        EXPECT_THROW((void)correct(), std::range_error);
        if (two_sources) {
            for (GlobalIndex row = 0; row < layout.numRows(); ++row)
                if (layout.key(row).anchor_parent_global_id == 1) field[2 * row] = .25;
            const auto mixed = correct();
            EXPECT_EQ(mixed.status, PlanarMaterialCorrectionStatus::Ready);
            EXPECT_EQ(mixed.maximum_rate_change, .25);
            EXPECT_EQ(mixed.trajectories.size(), owned.size());
        }
        for (auto& entry : field) entry = std::numeric_limits<Real>::max();
        EXPECT_THROW((void)correct(unit), std::range_error);
    }
}

#if defined(FE_HAS_EIGEN)
constexpr std::array<Real, 4> uniformHistory{2.8113708134818927, -9.5069744540186925, 1.8953174841007017, 0.};

void checkTinySupportProjection(std::span<const Real> uniform, bool include_history = true, Real thin_shift = 0.)
{
    using Point = std::array<Real, 3>;
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two region owners";
    const auto native = projectedSquare(0, comm.rank());
    const assembly::MeshAccess mesh(*native);
    const Real h = std::ldexp(1., -23);
    std::vector<interfaces::PlanarMaterialTriangle> seeds;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        const auto parent = mesh.getCellGlobalId(cell);
        auto& t = seeds.emplace_back();
        t.source_parent_global_id = parent;
        t.source_region = 1;
        if (parent == 0)
            t.arrival = {{{1 - 2 * h, h / 4, 0}, {1 - h, h / 4, 0}, {1 - 2 * h, h, 0}}};
        else
            t.arrival = {{{.75, .5, 0}, {.875, .5, 0}, {.75, .625, 0}}};
        t.source_coordinates = t.departure = t.arrival;
        if (parent == 1)
            for (auto& x : t.source_coordinates)
                x = {x[0] + x[1] - 1, 1 - x[0], 0};
        const auto edge = static_cast<std::uint64_t>(3 * parent + 1);
        t.interface_edges = {edge, edge + 1, edge + 2};
    });
    const auto old = buildDistributedPlanarMaterialCut(projectionRequest(1), mesh, seeds, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto moved = old.mapVertices(mesh, [thin_shift](const auto& region, const Point&, Point x) {
        if (region.parent_cell_global_id == 1) {
            x[0] += 1. / 64;
            x[1] += 1. / 128;
        } else {
            x[0] += thin_shift;
        }
        return x;
    });
    const auto arriving = buildDistributedPlanarMaterialCut(projectionRequest(2), mesh, moved, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(arriving, mesh, comm);
    ASSERT_EQ(source.numRows(), 6);
    ASSERT_EQ(target.numRows(), 6);
    ASSERT_FALSE(collectiveAnyTrue(arriving.overlaps.size() != 1 ||
        !(arriving.overlaps.front().source_measure > 0), comm));

    // Three incoming scalar samples from a native history, on this reduced geometry.
    const std::array<Real, 3> history{-9.5069744540186925, 0., 2.8113708134818927};
    const auto channels = uniform.size();
    const std::size_t history_channel = channels == 1 ? 0 : 2;
    std::vector<Real> accepted(static_cast<std::size_t>(source.numRows()) * channels);
    std::vector<Real> control(static_cast<std::size_t>(source.numRows()));
    for (GlobalIndex row = 0; row < source.numRows(); ++row) {
        const auto& key = source.key(row);
        control[row] = 1 + static_cast<Real>(key.vertex_global_id);
        for (std::size_t k = 0; k < channels; ++k)
            accepted[static_cast<std::size_t>(row) * channels + k] =
                include_history && key.anchor_parent_global_id == 0 && k == history_channel
                    ? history.at(key.vertex_global_id) : uniform[k];
        if (channels == 4)
            accepted[static_cast<std::size_t>(row) * channels + 1] = control[row];
    }
    if (channels == 4)
        control = projectPlanarMaterialP1(source, target, arriving, mesh, control, 1, 2, comm);
    const auto projected = projectPlanarMaterialP1(source, target, arriving, mesh, accepted, channels, 2, comm);
    ASSERT_EQ(projected.size(), accepted.size());
    std::array<Real, 3> stationary{};
    for (GlobalIndex row = 0; row < target.numRows(); ++row) {
        const auto& key = target.key(row);
        for (std::size_t k = 0; k < channels; ++k) {
            const Real value = projected[static_cast<std::size_t>(row) * channels + k];
            if (key.anchor_parent_global_id == 0 && k == history_channel)
                stationary.at(key.vertex_global_id) = value;
            if (include_history && key.anchor_parent_global_id == 0 && k == history_channel) {
                EXPECT_NEAR(value, history.at(key.vertex_global_id), 5e-13);
            } else {
                const Real expected = channels == 4 && k == 1 ? control[row] : uniform[k];
                EXPECT_EQ(std::bit_cast<std::uint64_t>(value), std::bit_cast<std::uint64_t>(expected));
            }
        }
    }
    // Exact averages of y times each parent basis function on the dyadic
    // stationary triangle. The area cancels from the relative moment test.
    const Real m0 = 55 * h * h / 96 - thin_shift * h / 2, m2 = 9 * h * h / 32, m1 = h / 2 - m0 - m2;
    if (!include_history) {
        // Divide by the known nonzero constant before integrating. Its weak
        // moment on the thin patch can be subnormal in physical units.
        const Real c = uniform[history_channel];
        EXPECT_NEAR(m0 * (stationary[0] / c) + m1 * (stationary[1] / c) + m2 * (stationary[2] / c),
                    h / 2, 1e-11 * h / 2);
        return;
    }
    const Real source_moment = m0 * history[0] + m2 * history[2];
    EXPECT_NEAR(m0 * stationary[0] + m1 * stationary[1] + m2 * stationary[2],
                source_moment, 1e-11 * std::abs(source_moment));
}

TEST(PlanarMaterialP1ProjectionMPI, TransfersScalarOnTinyWetSupportWithDisconnectedTranslation)
{
    checkTinySupportProjection(std::span(uniformHistory).first(1));
}

TEST(PlanarMaterialP1ProjectionMPI, TransfersMultipleChannelsOnTinyWetSupportWithDisconnectedTranslation)
{
    checkTinySupportProjection(std::span(uniformHistory).first(3));
    checkTinySupportProjection(uniformHistory); // Compare an independent nonuniform field and an exactly zero field.
}

TEST(PlanarMaterialP1ProjectionMPI, PreservesUniformTranslationWithSubnormalAbsoluteMoments)
{
    for (const Real value : {std::ldexp(1., -925), std::ldexp(1., -960), std::ldexp(2.8113708134818927, -965),
                             std::ldexp(1., -980), -std::ldexp(1., -980)}) {
        SCOPED_TRACE(value);
        checkTinySupportProjection(std::array{value}, false, -std::ldexp(1., -26));
    }
}

TEST(PlanarMaterialP1ProjectionMPI, PreservesSmallUniformFieldsWhileRefiningAnotherChannel)
{
    auto uniform = uniformHistory;
    for (const Real value : {std::ldexp(1., -980), -std::ldexp(1., -980)}) {
        SCOPED_TRACE(value);
        uniform[3] = value;
        checkTinySupportProjection(uniform);
    }
}

TEST(PlanarMaterialP1ProjectionMPI, PreservesSmallSignedSourceMomentsAcrossCancelingCells)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() > 2)
        GTEST_SKIP() << "one or two region owners";
    using Point = std::array<Real, 3>;
    const std::array<Point, 6> vertices{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0}, {1, 1, 0}}};
    using Cell = std::array<svmp::index_t, 3>;
    const std::array<Cell, 5> cells{{{0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 1}, {5, 2, 1}}};
    std::vector<Real> coordinates;
    for (const auto& p : vertices)
        coordinates.insert(coordinates.end(), p.begin(), p.begin() + 2);
    const svmp::CellShape triangle{svmp::CellFamily::Triangle, 3, 1};
    const std::array<std::array<int, 5>, 2> orders{{{0, 1, 2, 3, 4}, {4, 2, 0, 3, 1}}};
    for (const auto& order : orders) {
        SCOPED_TRACE(order[0]);
        std::vector<svmp::index_t> connectivity;
        std::array<Point, 5> vertex_sums{};
        for (std::size_t parent = 0; parent < order.size(); ++parent) {
            const auto& ids = cells[order[parent]];
            connectivity.insert(connectivity.end(), ids.begin(), ids.end());
            for (auto id : ids)
                for (int d = 0; d < 2; ++d)
                    vertex_sums[parent][d] += vertices[id][d];
        }
        auto native = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
        native->build_from_arrays_global_and_partition(2, coordinates, {0, 3, 6, 9, 12, 15}, connectivity,
            std::vector<svmp::CellShape>(cells.size(), triangle), svmp::PartitionHint::Cells, 0,
            {{"partition_method", "block"}});
        const assembly::MeshAccess mesh(*native);
        std::vector<interfaces::PlanarMaterialTriangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex local) {
            const auto parent = mesh.getCellGlobalId(local);
            const auto& ids = cells[order[parent]];
            auto& t = seeds.emplace_back();
            t.source_parent_global_id = parent;
            t.source_region = static_cast<std::uint64_t>(100 + parent);
            const auto edge = static_cast<std::uint64_t>(3 * parent + 1);
            t.interface_edges = {edge, edge + 1, edge + 2};
            t.source_coordinates = {{{.25, .25, 0}, {.5, .25, 0}, {.25, .5, 0}}};
            for (int i = 0; i < 3; ++i)
                for (int d = 0; d < 2; ++d)
                    t.departure[i][d] = (vertices[ids[i]][d] + vertex_sums[parent][d]) / 4;
            t.arrival = t.departure;
        });
        const auto old = buildDistributedPlanarMaterialCut(projectionRequest(1), mesh, seeds, comm);
        const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
        const auto moved = old.mapVertices(mesh, [&](const auto& region, const Point&, Point x) {
            for (int d = 0; d < 2; ++d)
                x[d] = 4 * x[d] - vertex_sums[region.parent_cell_global_id][d];
            return x;
        });
        const auto now = buildDistributedPlanarMaterialCut(projectionRequest(2), mesh, moved, comm);
        const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
        ASSERT_EQ(source.numRows(), 15);
        ASSERT_EQ(target.numRows(), 6);
        ASSERT_EQ(collectiveSumSize(now.overlaps.size(), comm), 5u);
        for (const auto& overlap : now.overlaps) {
            EXPECT_GT(overlap.source_measure, 0);
            EXPECT_GT(overlap.jacobian, 0);
        }
        const Real large = std::ldexp(1.125, -880), small = std::ldexp(1., -1021);
        std::vector<Real> accepted(2 * source.numRows());
        for (GlobalIndex row = 0; row < source.numRows(); ++row) {
            const auto& key = source.key(row);
            const auto cell = order[key.anchor_parent_global_id];
            Real value = small;
            if (cell != 4) {
                value = cell % 2 == 0 ? large : -large;
                if (key.vertex_global_id == 0)
                    value = 0;
            }
            accepted[2 * row] = value;
            accepted[2 * row + 1] = -value;
        }
        const auto projected = projectPlanarMaterialP1(source, target, now, mesh, accepted, 2, 2, comm);
        ASSERT_EQ(projected.size(), 12u);
        // Each source triangle has area 1/32. Expansion preserves its mass.
        // In units of small/384, the P1 mass has diagonal 2 and off-diagonal 1.
        // The four alternating fields cancel. The fifth loads each of its
        // vertices by 4. Scaling first keeps the independent weak test normal.
        for (int k = 0; k < 2; ++k) {
            std::array<Real, 6> field{}, moment{}, magnitude{}, expected{};
            for (GlobalIndex row = 0; row < target.numRows(); ++row)
                field[target.key(row).vertex_global_id] = projected[2 * row + k] / small;
            for (const auto& ids : cells)
                for (auto i : ids)
                    for (auto j : ids) {
                        const Real term = (i == j ? 2 : 1) * field[j];
                        moment[i] += term;
                        magnitude[i] += std::abs(term);
                    }
            for (auto i : cells.back())
                expected[i] = k == 0 ? 4 : -4;
            for (std::size_t i = 0; i < field.size(); ++i)
                EXPECT_LE(std::abs(moment[i] - expected[i]), 1e-11 * (magnitude[i] + std::abs(expected[i])))
                    << "vertex " << i << ", field " << k;
        }
    }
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
#endif

TEST(PlanarMaterialCutMPI, MigratesGeometryUsingCellAndFaceIdsWithoutVertexIds)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two triangle owners";
    for (const bool partial : {false, true}) {
        auto native = projectedSquare(0, comm.rank());
        const auto all_vertex_ids = native->vertex_gids();
        ASSERT_FALSE(collectiveAnyTrue(all_vertex_ids.size() != 3, comm));
        auto incomplete = all_vertex_ids;
        if (partial)
            incomplete.front() = svmp::INVALID_GID;
        else
            incomplete.clear();
        native->set_vertex_gids(incomplete);
        assembly::MeshAccess mesh(*native);
        ASSERT_FALSE(collectiveAnyTrue(!mesh.globalEntityIdsAvailable() || mesh.numCells() != 1, comm));
        EXPECT_THROW((void)mesh.vertexGlobalId(0), std::invalid_argument);
        const bool publishes = mesh.getCellGlobalId(0) == 0;
        std::vector<interfaces::PlanarMaterialTriangle> owned;
        if (publishes) {
            auto& t = owned.emplace_back();
            t.source_parent_global_id = 0;
            t.source_region = 71;
            t.source_coordinates = t.departure = {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}};
            t.arrival = {{{.625, .625, 0}, {.875, .625, 0}, {.625, .875, 0}}};
            t.interface_edges = {31, 32, 33};
        }
        const auto cut = buildDistributedPlanarMaterialCut(projectionRequest(5), mesh, owned, comm);
        ASSERT_FALSE(collectiveAnyTrue(cut.overlaps.size() != (publishes ? 0u : 1u), comm));
        Real area = 0;
        for (const auto& rule : cut.trajectoryQuadrature(1., 1.))
            for (const auto& pt : rule.points)
                area += pt.new_weight;
        EXPECT_NEAR(collectiveSumDouble(area, comm), 1. / 32, 2e-15);
        EXPECT_THROW((void)dofs::buildPlanarMaterialP1Layout(cut, mesh, comm), std::exception);

        native->set_vertex_gids(all_vertex_ids);
        const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
        const auto numbered = buildDistributedPlanarMaterialCut(projectionRequest(5), mesh, owned, comm);
        const auto numbered_layout = dofs::buildPlanarMaterialP1Layout(numbered, mesh, comm);
        EXPECT_EQ(layout.receivingChartDigest(), numbered_layout.receivingChartDigest());
        std::vector<Real> x;
        for (GlobalIndex row = 0; row < layout.numRows(); ++row) {
            const auto gid = layout.key(row).vertex_global_id;
            x.push_back(gid == 1 || gid == 3);
        }
        const auto values = samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, x, 1, comm);
        if (publishes) {
            EXPECT_EQ(values, (std::vector<Real>{.625, .875, .625}));
        } else {
            EXPECT_TRUE(values.empty());
        }
        native->set_vertex_gids(incomplete);
        EXPECT_THROW((void)samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, x, 1, comm), std::exception);
        auto relabeled = all_vertex_ids;
        std::swap(relabeled[0], relabeled[1]);
        native->set_vertex_gids(relabeled);
        try {
            (void)samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, x, 1, comm);
            ADD_FAILURE() << "the receiving layout acquired different vertex identities";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("on parent 1"), std::string::npos) << e.what();
        }
    }
}

TEST(PlanarMaterialP1VertexTraceMPI, RejectsMixedReceivingChartsWithTheSameSourcesAndRowCount)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two triangle owners";
    auto square = projectedSquare(0, comm.rank());
    auto stretched = projectedSquare(0, comm.rank(), 2.);
    assembly::MeshAccess mesh_a(*square), mesh_b(*stretched);
    const bool publishes = mesh_a.getCellGlobalId(0) == 0;
    std::vector<interfaces::PlanarMaterialTriangle> owned;
    if (publishes) {
        auto& t = owned.emplace_back();
        t.source_parent_global_id = 0;
        t.source_region = 71;
        t.source_simplex = 17;
        t.source_coordinates = t.departure = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .3125, 0}}};
        t.arrival = {{{.75, .75, 0}, {.875, .75, 0}, {.75, .875, 0}}};
        t.interface_edges = {31, 32, 33};
    }
    // Only the receiving parent changes shape. Both coherent distributed stages use
    // the same source, request, field bits, row identities and dry source owner.
    const auto a = buildDistributedPlanarMaterialCut(projectionRequest(5), mesh_a, owned, comm);
    const auto b = buildDistributedPlanarMaterialCut(projectionRequest(5), mesh_b, owned, comm);
    const auto rows_a = dofs::buildPlanarMaterialP1Layout(a, mesh_a, comm);
    const auto rows_b = dofs::buildPlanarMaterialP1Layout(b, mesh_b, comm);
    ASSERT_FALSE(collectiveAnyTrue(a.trajectorySourceDigest() != b.trajectorySourceDigest() ||
                                   rows_a.numRows() != 3 || rows_b.numRows() != 3, comm));
    const std::array<Real, 3> field{0, 0, 1};
    const auto f_a = samplePlanarMaterialP1Vertices(owned, a, rows_a, mesh_a, field, 1, comm);
    const auto f_b = samplePlanarMaterialP1Vertices(owned, b, rows_b, mesh_b, field, 1, comm);
    if (publishes) {
        EXPECT_EQ(f_a, (std::vector<Real>{.5, .625, .625}));
        EXPECT_EQ(f_b, (std::vector<Real>{.25, .3125, .3125}));
    }
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices(owned, publishes ? a : b, publishes ? rows_a : rows_b,
        publishes ? mesh_a : mesh_b, field, 1, comm), std::exception);

    auto order_four = projectionRequest(5);
    order_four.volume_quadrature_order = 4;
    const auto four = buildDistributedPlanarMaterialCut(order_four, mesh_a, owned, comm);
    const auto rows_four = dofs::buildPlanarMaterialP1Layout(four, mesh_a, comm);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices(owned, publishes ? a : four, publishes ? rows_a : rows_four,
        mesh_a, field, 1, comm), std::exception);
}

TEST(PlanarMaterialP1VertexTraceMPI, ReturnsTheReceivingTraceToTheOriginalOwner)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two triangle owners";
    for (const auto halo : {0, 1}) {
        auto native = projectedSquare(halo, comm.rank());
        assembly::MeshAccess mesh(*native);
        GlobalIndex parent = -1;
        mesh.forEachOwnedCell([&](GlobalIndex c) { parent = mesh.getCellGlobalId(c); });
        const bool publishes = parent == 0;
        if (halo == 0) {
            ASSERT_FALSE(collectiveAnyTrue(mesh.numCells() != 1, comm));
        }
        for (const bool wholly_crossed : {true, false}) {
            std::vector<interfaces::PlanarMaterialTriangle> owned;
            if (publishes) {
                auto& t = owned.emplace_back();
                t.source_parent_global_id = 0;
                t.source_region = 71;
                t.source_simplex = 17;
                t.source_coordinates = t.departure = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .3125, 0}}};
                t.arrival = wholly_crossed
                    ? interfaces::PlanarTriangleCoordinates{{{.625, .625, 0}, {.75, .625, 0}, {.625, .8125, 0}}}
                    : interfaces::PlanarTriangleCoordinates{{{.5, .5, 0}, {.375, .375, 0}, {.875, .375, 0}}};
                t.interface_edges = {31, 32, 33};
            }
            const auto cut = buildDistributedPlanarMaterialCut(projectionRequest(5), mesh, owned, comm);
            const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
            ASSERT_FALSE(collectiveAnyTrue(cut.overlaps.empty() != (wholly_crossed && publishes), comm));
            const auto value = [](Real x, Real y) {
                return std::array<Real, 3>{1 + 2*x - 3*y + 8*std::max(Real(0), x + y - 1),
                                           -2 + 4*x + y, -.7};
            };
            std::vector<Real> field;
            for (GlobalIndex row = 0; row < layout.numRows(); ++row) {
                const auto vertex = layout.key(row).vertex_global_id;
                const auto nodal = value(vertex == 1 || vertex == 3, vertex >= 2);
                field.insert(field.end(), nodal.begin(), nodal.end());
            }
            const auto values = samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, field, 3, comm);
            ASSERT_FALSE(collectiveAnyTrue(values.size() != owned.size()*9, comm));
            if (publishes)
                for (std::size_t v = 0; v < 3; ++v) {
                    const auto& x = owned.front().arrival[v];
                    const auto expected = value(x[0], x[1]);
                    for (std::size_t k = 0; k < expected.size(); ++k)
                        EXPECT_EQ(values[3*v+k], expected[k]);
                }
            auto stale = owned;
            if (publishes)
                ++stale.front().interface_edges[2];
            EXPECT_THROW((void)samplePlanarMaterialP1Vertices(stale, cut, layout, mesh, field, 3, comm),
                         std::exception);
            std::vector<Real> velocity(2 * layout.numRows());
            const auto corrected = correctPlanarMaterialP1Trajectories(owned, cut, layout, mesh, velocity, 1., comm);
            EXPECT_EQ(corrected.status, PlanarMaterialCorrectionStatus::Ready);
            EXPECT_EQ(corrected.trajectories.size(), owned.size());
            EXPECT_THROW((void)correctPlanarMaterialP1Trajectories(stale, cut, layout, mesh, velocity, 1., comm),
                         std::exception);
            EXPECT_THROW((void)samplePlanarMaterialP1Vertices({}, cut, layout, mesh, field, 3, comm),
                         std::exception);
            auto inconsistent = field;
            if (publishes)
                inconsistent.back() += 1;
            EXPECT_THROW((void)samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, inconsistent, 3, comm),
                         std::exception);
            if (wholly_crossed && halo == 0) {
                auto exterior = owned;
                if (publishes)
                    for (auto& x : exterior.front().arrival)
                        x[0] += 2;
                const auto missed = buildDistributedPlanarMaterialCut(projectionRequest(6), mesh, exterior, comm);
                const auto empty = dofs::buildPlanarMaterialP1Layout(missed, mesh, comm);
                ASSERT_FALSE(collectiveAnyTrue(!missed.overlaps.empty() || empty.numRows() != 0, comm));
                const auto unsupported = correctPlanarMaterialP1Trajectories(exterior, missed, empty, mesh, {}, 1., comm);
                EXPECT_EQ(unsupported.status, PlanarMaterialCorrectionStatus::MissingTrace);
                EXPECT_TRUE(unsupported.trajectories.empty());
                try {
                    (void)samplePlanarMaterialP1Vertices(exterior, missed, empty, mesh, {}, 3, comm);
                    ADD_FAILURE() << "an exterior triangle acquired a receiving trace";
                } catch (const std::exception& e) {
                    const std::string reason = e.what();
                    EXPECT_NE(reason.find("simplex 17"), std::string::npos) << reason;
                    EXPECT_NE(reason.find("vertex 0"), std::string::npos) << reason;
                }
            }
        }
    }
}

TEST(PlanarMaterialP1VertexTraceMPI, AFoldedContinuationNamedOnAReceivingRankRefitsTheOwnersSource)
{
    // A continuation folds on the rank that receives the stage material, but the trial source belongs to its
    // publisher: wherever the donor is named, its owner refits the same children.
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two triangle owners";
    auto native = projectedSquare(1, comm.rank());
    assembly::MeshAccess mesh(*native);
    GlobalIndex parent = -1;
    mesh.forEachOwnedCell([&](GlobalIndex c) { parent = mesh.getCellGlobalId(c); });
    const bool publishes = parent == 0;
    std::vector<interfaces::PlanarMaterialTriangle> owned;
    if (publishes) {
        auto& t = owned.emplace_back();
        t.source_parent_global_id = 0;
        t.source_region = 71;
        t.source_simplex = 17;
        t.source_coordinates = t.departure = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .3125, 0}}};
        t.arrival = {{{.5, .5, 0}, {.375, .375, 0}, {.875, .375, 0}}};
        t.interface_edges = {31, 32, 33};
    }
    const auto cut = buildDistributedPlanarMaterialCut(projectionRequest(7), mesh, owned, comm);
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
    const std::vector<Real> velocity(2 * static_cast<std::size_t>(layout.numRows()));
    const std::vector<interfaces::PlanarMaterialSourceId> donor{{0, 71, 17}}, none;
    const auto refit = [&](bool named_here) {
        return refitFoldedContinuation(owned, cut, layout, mesh, velocity, 1., named_here ? donor : none, comm);
    };
    using Status = PlanarMaterialTrajectoryRefit::Status;
    const auto by_both = refit(true);
    ASSERT_FALSE(collectiveAnyTrue(by_both.status != Status::Updated, comm));
    EXPECT_EQ(by_both.trajectories.empty(), !publishes);
    if (publishes) {
        EXPECT_GT(by_both.trajectories.size(), 1u);
    }
    for (const bool on_receiver : {true, false}) {
        SCOPED_TRACE(on_receiver ? "named by the receiving rank" : "named by the owner");
        const auto result = refit(on_receiver != publishes);
        ASSERT_FALSE(collectiveAnyTrue(result.status != Status::Updated, comm));
        ASSERT_EQ(result.trajectories.size(), by_both.trajectories.size());
        for (std::size_t i = 0; i < result.trajectories.size(); ++i) {
            EXPECT_EQ(result.trajectories[i].departure, by_both.trajectories[i].departure);
            EXPECT_EQ(result.trajectories[i].arrival, by_both.trajectories[i].arrival);
            EXPECT_EQ(result.trajectories[i].source_chart_words, by_both.trajectories[i].source_chart_words);
        }
    }
    const auto unnamed = refit(false);
    EXPECT_EQ(unnamed.status, Status::Rejected);
    EXPECT_TRUE(unnamed.trajectories.empty());
}
} // namespace
} // namespace svmp::FE::systems
#endif
