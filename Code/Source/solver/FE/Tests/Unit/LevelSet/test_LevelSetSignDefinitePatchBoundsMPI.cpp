#include "LevelSet/LevelSetSignDefinitePatchBounds.h"

#include "Tests/Support/ReplicatedSimplexPartition.h"

#include "Assembly/Assembler.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Spaces/H1Space.h"

#include <gtest/gtest.h>

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace level_set = svmp::FE::level_set;

using Layout = FE::test::TrianglePartitionLayout;

FE::Real circle(const std::array<FE::Real, 3>& x)
{
    return std::hypot(x[0] - 0.5031, x[1] - 0.4687) - 0.27;
}

} // namespace

TEST(LevelSetSignDefinitePatchBoundsMPI, PartitionedResultMatchesSerialReference)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 16;
    const Layout parallel(n, MPI_COMM_WORLD, rank, size);
    const Layout serial(n, MPI_COMM_SELF, 0, 1);

    // A candidate with mesh-scale wiggles away from the interface, one of
    // them crossing the isovalue, on patches split by the cell partition.
    const auto candidate_field = [](const std::array<FE::Real, 3>& x) {
        const FE::Real phi = circle(x);
        if (std::abs(x[0] - 0.875) + std::abs(x[1] - 0.5) < 1.0e-12) {
            return FE::Real{-1.0e-3};
        }
        return std::abs(phi) < 0.1 ? phi
                                   : phi + 0.02 * std::sin(97.0 * x[0]) * std::cos(89.0 * x[1]);
    };
    const auto run = [&](const Layout& layout, std::vector<FE::Real>& bounded) {
        return level_set::boundLevelSetOnSignDefinitePatches(
            layout.mesh, layout.phi, 0.0, 1.0e-12,
            layout.scalar(circle), layout.scalar(candidate_field), bounded);
    };
    std::vector<FE::Real> parallel_values;
    std::vector<FE::Real> serial_values;
    const auto p = run(parallel, parallel_values);
    const auto s = run(serial, serial_values);
    ASSERT_TRUE(p.success) << p.diagnostic;
    ASSERT_TRUE(s.success) << s.diagnostic;
    EXPECT_TRUE(p.applied);
    EXPECT_EQ(p.sign_definite_dofs, s.sign_definite_dofs);
    EXPECT_EQ(p.bounded_dofs, s.bounded_dofs);
    EXPECT_EQ(p.sign_changes_prevented, 1u);
    EXPECT_EQ(s.sign_changes_prevented, 1u);
    EXPECT_EQ(p.max_abs_correction, s.max_abs_correction);

    const auto pv = parallel.byVertex(parallel_values);
    const auto sv = serial.byVertex(serial_values);
    ASSERT_EQ(pv.size(), sv.size());
    for (std::size_t v = 0; v < pv.size(); ++v) {
        EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
    }
    // Every rank must hold the same replicated result.
    std::vector<FE::Real> maximum(pv);
    std::vector<FE::Real> minimum(pv);
    MPI_Allreduce(MPI_IN_PLACE, maximum.data(), static_cast<int>(maximum.size()),
                  MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, minimum.data(), static_cast<int>(minimum.size()),
                  MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    for (std::size_t v = 0; v < pv.size(); ++v) {
        EXPECT_EQ(maximum[v], minimum[v]) << "vertex " << v;
    }
}
