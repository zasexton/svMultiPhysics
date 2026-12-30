#include "LevelSet/LevelSetInterfacePreservingRedistancing3D.h"

#include "Tests/Support/ReplicatedSimplexPartition.h"

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <set>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace level_set = svmp::FE::level_set;

using Point = std::array<FE::Real, 3>;
using TriangleLayout = FE::test::TrianglePartitionLayout;
using TetraLayout = FE::test::PartitionLayout<FE::test::StructuredTetraPartition, 3>;

constexpr FE::Real kPi = 3.14159265358979323846;

// Every rank holds the same values.
void expectReplicated(const std::vector<FE::Real>& values)
{
    std::vector<FE::Real> maximum(values);
    std::vector<FE::Real> minimum(values);
    MPI_Allreduce(MPI_IN_PLACE, maximum.data(), static_cast<int>(maximum.size()), MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, minimum.data(), static_cast<int>(minimum.size()), MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
    for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(maximum[i], minimum[i]) << "entry " << i;
    }
}

void expectSameRedistancing(const level_set::LevelSetZeroPolygonRedistancingResult& p,
                            const level_set::LevelSetZeroPolygonRedistancingResult& s)
{
    ASSERT_TRUE(s.success) << s.diagnostic;
    EXPECT_EQ(p.success, s.success) << p.diagnostic;
    EXPECT_EQ(p.applied, s.applied);
    EXPECT_EQ(p.interface_segments, s.interface_segments);
    EXPECT_EQ(p.open_ends, s.open_ends);
    EXPECT_EQ(p.redistanced_dofs, s.redistanced_dofs);
    EXPECT_EQ(p.max_abs_change, s.max_abs_change);
}

void expectSameChange(const level_set::LevelSetZeroPolygonChange& p, const level_set::LevelSetZeroPolygonChange& s)
{
    ASSERT_TRUE(s.success) << s.diagnostic;
    EXPECT_EQ(p.success, s.success) << p.diagnostic;
    EXPECT_EQ(p.max_crossing_shift, s.max_crossing_shift);
    EXPECT_EQ(p.max_open_end_shift, s.max_open_end_shift);
    EXPECT_EQ(p.coordinate_scale, s.coordinate_scale);
    EXPECT_EQ(p.cells_with_changed_cut, s.cells_with_changed_cut);
    EXPECT_EQ(p.open_ends_first, s.open_ends_first);
    EXPECT_EQ(p.open_ends_second, s.open_ends_second);
}

template <class Layout>
[[nodiscard]] std::size_t dofOfVertex(const Layout& layout, FE::GlobalIndex vertex)
{
    return static_cast<std::size_t>(layout.phi.getEntityDofMap()->getVertexDofs(vertex).front());
}

// The ascending DOFs of the given vertices.
template <class Layout>
[[nodiscard]] std::vector<std::size_t> dofsOfVertices(const Layout& layout,
                                                      const std::vector<FE::GlobalIndex>& vertices)
{
    std::vector<std::size_t> out;
    for (const auto v : vertices) {
        out.push_back(dofOfVertex(layout, v));
    }
    std::sort(out.begin(), out.end());
    return out;
}

// The vertices of a DOF list (independent of the DOF numbering).
template <class Layout>
[[nodiscard]] std::set<FE::GlobalIndex> verticesOfDofs(const Layout& layout, const std::vector<std::size_t>& dofs)
{
    std::set<FE::GlobalIndex> out;
    for (FE::GlobalIndex v = 0; v < layout.mesh.numVertices(); ++v) {
        if (std::find(dofs.begin(), dofs.end(), dofOfVertex(layout, v)) != dofs.end()) {
            out.insert(v);
        }
    }
    return out;
}

// The change of the first move of a crossing when the value at one vertex is
// raised one rounding unit at a time.
template <class Layout, class Measure>
[[nodiscard]] level_set::LevelSetZeroPolygonChange firstRoundingMove(const Layout& layout,
                                                                     const Measure& measure,
                                                                     const std::vector<FE::Real>& input,
                                                                     FE::GlobalIndex vertex)
{
    auto moved = input;
    const auto dof = dofOfVertex(layout, vertex);
    level_set::LevelSetZeroPolygonChange change;
    for (int step = 0; step < 4096 && change.max_crossing_shift == 0.0; ++step) {
        moved[dof] = std::nextafter(moved[dof], FE::Real{1.0});
        change = measure(layout, input, moved);
        if (!change.success) {
            break;
        }
    }
    return change;
}

} // namespace

TEST(LevelSetInterfacePreservingRedistancingMPI, ZeroPolygonServicesMatchTheSerialReferenceOnEveryPartition)
{
    // The redistancing, the zero-polygon change, the zero-set comparison, the
    // motion scale and the cell closure of a partitioned triangle mesh give
    // the serial results bit for bit, on every rank, for row and column
    // blocks of cells.
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 16;
    const FE::Real theta = 60.0 * kPi / 180.0;
    // A circular cap on y = 0 (two open ends there), and the same zero set with
    // a field that is steep near y = 0 and flat above.
    const auto cap = [&](const Point& x) {
        constexpr FE::Real R = 0.4;
        return std::hypot(x[0] - 0.5031, x[1] + R * std::cos(theta)) - R;
    };
    const auto distorted = [&](const Point& x) { return cap(x) * (0.7 + 0.6 * std::exp(-20.0 * x[1])); };
    const auto rotation = [](const Point& x) {
        return std::array<FE::Real, 2>{-1.3 * (x[1] - 0.5), 1.3 * (x[0] - 0.5)};
    };
    const auto measure = [](const TriangleLayout& layout, const std::vector<FE::Real>& first,
                            const std::vector<FE::Real>& second) {
        return level_set::measureLevelSetZeroPolygonChange(layout.mesh, layout.phi, 0.0, first, second);
    };
    for (const bool columns : {false, true}) {
        SCOPED_TRACE(columns ? "column blocks" : "row blocks");
        const TriangleLayout parallel(n, MPI_COMM_WORLD, rank, size, /*floor=*/false, columns);
        const TriangleLayout serial(n, MPI_COMM_SELF, 0, 1);
        const auto p_input = parallel.scalar(distorted);
        const auto s_input = serial.scalar(distorted);

        std::vector<FE::Real> p_out;
        std::vector<FE::Real> s_out;
        const auto p = level_set::redistanceLevelSetToZeroPolygon(parallel.mesh, parallel.phi, 0.0, p_input, p_out);
        const auto s = level_set::redistanceLevelSetToZeroPolygon(serial.mesh, serial.phi, 0.0, s_input, s_out);
        expectSameRedistancing(p, s);
        EXPECT_TRUE(s.applied);
        EXPECT_EQ(s.open_ends, 2u);
        const auto pv = parallel.byVertex(p_out);
        const auto sv = serial.byVertex(s_out);
        ASSERT_EQ(pv.size(), sv.size());
        for (std::size_t v = 0; v < pv.size(); ++v) {
            EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
        }
        expectReplicated(pv);

        const auto p_change = measure(parallel, p_input, p_out);
        const auto s_change = measure(serial, s_input, s_out);
        expectSameChange(p_change, s_change);
        EXPECT_GT(s_change.max_crossing_shift, 0.0);
        expectReplicated({p_change.max_crossing_shift, p_change.max_open_end_shift, p_change.coordinate_scale});

        const auto p_scale = level_set::levelSetInterfaceMotionScale(
            parallel.mesh, parallel.phi, parallel.vector_dofs, 0.0, p_input, parallel.vector(rotation));
        const auto s_scale = level_set::levelSetInterfaceMotionScale(
            serial.mesh, serial.phi, serial.vector_dofs, 0.0, s_input, serial.vector(rotation));
        ASSERT_TRUE(s_scale.success) << s_scale.diagnostic;
        EXPECT_EQ(p_scale.success, s_scale.success) << p_scale.diagnostic;
        EXPECT_EQ(p_scale.max_speed, s_scale.max_speed);
        EXPECT_EQ(p_scale.min_edge, s_scale.min_edge);

        // A floor vertex and the centre vertex, whose cells lie in several blocks.
        const std::vector<FE::GlobalIndex> seeds{14, (n + 1) * (n / 2) + n / 2};
        const auto p_closure = level_set::levelSetDofCellClosure(parallel.mesh, parallel.phi,
                                                                 dofsOfVertices(parallel, seeds));
        const auto s_closure = level_set::levelSetDofCellClosure(serial.mesh, serial.phi,
                                                                 dofsOfVertices(serial, seeds));
        EXPECT_EQ(verticesOfDofs(parallel, p_closure), verticesOfDofs(serial, s_closure));
        // The six vertices of the floor vertex's cells and the nine of the centre's.
        EXPECT_EQ(s_closure.size(), 6u + 9u);

        // An open end moved by one rounding unit of its coordinate (vertex 14
        // is (0.875, 0), the end above the zero set of the boundary edge cut
        // near x = 0.8492) is no farther than an exact one on every partition.
        const auto p_exact = parallel.scalar(cap);
        const auto s_exact = serial.scalar(cap);
        const auto p_raw = measure(parallel, p_exact, p_exact);
        const auto s_raw = measure(serial, s_exact, s_exact);
        expectSameChange(p_raw, s_raw);
        const auto p_move = firstRoundingMove(parallel, measure, p_exact, 14);
        const auto s_move = firstRoundingMove(serial, measure, s_exact, 14);
        expectSameChange(p_move, s_move);
        EXPECT_EQ(s_move.max_open_end_shift, std::numeric_limits<FE::Real>::epsilon() / 2.0);
        const bool no_farther = level_set::levelSetZeroSetChangeNoFarther(p_move, p_raw);
        EXPECT_TRUE(no_farther);
        EXPECT_TRUE(level_set::levelSetZeroSetChangeNoFarther(s_move, s_raw));
        expectReplicated({no_farther ? FE::Real{1.0} : FE::Real{0.0}});
    }
}

TEST(LevelSetInterfacePreservingRedistancingMPI, ZeroSurfaceServicesMatchTheSerialReferenceOnEveryPartition)
{
    // The 3D counterparts on a tetrahedral mesh partitioned in slabs.
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 8;
    const TetraLayout parallel(MPI_COMM_WORLD, rank, size, n, /*floor=*/false, /*reversed_vertex_ids=*/false);
    const TetraLayout serial(MPI_COMM_SELF, 0, 1, n, /*floor=*/false, /*reversed_vertex_ids=*/false);
    // A spherical cap on y = 0, steep near y = 0 and flat above.
    const auto distorted = [](const Point& x) {
        constexpr FE::Real R = 0.35;
        const FE::Real cy = -0.5 * R;
        const FE::Real r = std::sqrt((x[0] - 0.5031) * (x[0] - 0.5031) + (x[1] - cy) * (x[1] - cy) +
                                     (x[2] - 0.4973) * (x[2] - 0.4973));
        return (r - R) * (0.7 + 0.6 * std::exp(-20.0 * x[1]));
    };
    const auto rotation = [](const Point& x) {
        return std::array<FE::Real, 3>{-1.3 * (x[1] - 0.5), 1.3 * (x[0] - 0.5), 0.4 * x[2]};
    };
    const auto measure = [](const TetraLayout& layout, const std::vector<FE::Real>& first,
                            const std::vector<FE::Real>& second) {
        return level_set::measureLevelSetZeroSurfaceChange(layout.mesh, layout.phi, 0.0, first, second);
    };
    const auto p_input = parallel.scalar(distorted);
    const auto s_input = serial.scalar(distorted);

    std::vector<FE::Real> p_out;
    std::vector<FE::Real> s_out;
    const auto p = level_set::redistanceLevelSetToZeroSurface(parallel.mesh, parallel.phi, 0.0, p_input, p_out);
    const auto s = level_set::redistanceLevelSetToZeroSurface(serial.mesh, serial.phi, 0.0, s_input, s_out);
    expectSameRedistancing(p, s);
    EXPECT_TRUE(s.applied);
    EXPECT_GT(s.open_ends, 0u);
    const auto pv = parallel.byVertex(p_out);
    const auto sv = serial.byVertex(s_out);
    ASSERT_EQ(pv.size(), sv.size());
    for (std::size_t v = 0; v < pv.size(); ++v) {
        EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
    }
    expectReplicated(pv);

    const auto p_change = measure(parallel, p_input, p_out);
    const auto s_change = measure(serial, s_input, s_out);
    expectSameChange(p_change, s_change);
    EXPECT_GT(s_change.max_crossing_shift, 0.0);
    expectReplicated({p_change.max_crossing_shift, p_change.max_open_end_shift, p_change.coordinate_scale});

    const auto p_scale = level_set::levelSetInterfaceMotionScale3D(
        parallel.mesh, parallel.phi, parallel.vector_dofs, 0.0, p_input, parallel.vector(rotation));
    const auto s_scale = level_set::levelSetInterfaceMotionScale3D(
        serial.mesh, serial.phi, serial.vector_dofs, 0.0, s_input, serial.vector(rotation));
    ASSERT_TRUE(s_scale.success) << s_scale.diagnostic;
    EXPECT_EQ(p_scale.success, s_scale.success) << p_scale.diagnostic;
    EXPECT_EQ(p_scale.max_speed, s_scale.max_speed);
    EXPECT_EQ(p_scale.min_edge, s_scale.min_edge);

    // A corner vertex and the centre vertex, whose cells lie in several slabs.
    const std::vector<FE::GlobalIndex> seeds{0, ((n + 1) * (n / 2) + n / 2) * (n + 1) + n / 2};
    const auto p_closure =
        level_set::levelSetDofCellClosure3D(parallel.mesh, parallel.phi, dofsOfVertices(parallel, seeds));
    const auto s_closure =
        level_set::levelSetDofCellClosure3D(serial.mesh, serial.phi, dofsOfVertices(serial, seeds));
    EXPECT_EQ(verticesOfDofs(parallel, p_closure), verticesOfDofs(serial, s_closure));
    EXPECT_FALSE(s_closure.empty());

    // A crossing moved by one rounding unit of its coordinates (vertex
    // (1, 0.5, 0), just above a tilted plane) is no farther than an exact one
    // on every partition.
    const auto plane = [](const Point& x) {
        return 0.48 * (x[0] - 0.437) + 0.6 * (x[1] - 0.511) + 0.64 * (x[2] - 0.389);
    };
    const auto p_exact = parallel.scalar(plane);
    const auto s_exact = serial.scalar(plane);
    const auto p_raw = measure(parallel, p_exact, p_exact);
    const auto s_raw = measure(serial, s_exact, s_exact);
    expectSameChange(p_raw, s_raw);
    const FE::GlobalIndex corner = (n / 2) * (n + 1) + n;
    const auto p_move = firstRoundingMove(parallel, measure, p_exact, corner);
    const auto s_move = firstRoundingMove(serial, measure, s_exact, corner);
    expectSameChange(p_move, s_move);
    EXPECT_GT(s_move.max_crossing_shift, 0.0);
    EXPECT_LE(s_move.max_crossing_shift, 2.0 * std::numeric_limits<FE::Real>::epsilon());
    const bool no_farther = level_set::levelSetZeroSetChangeNoFarther(p_move, p_raw);
    EXPECT_TRUE(no_farther);
    EXPECT_TRUE(level_set::levelSetZeroSetChangeNoFarther(s_move, s_raw));
    expectReplicated({no_farther ? FE::Real{1.0} : FE::Real{0.0}});
}
