#include "LevelSet/LevelSetKinematicReconciliation.h"

#include "Assembly/Assembler.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Spaces/H1Space.h"
#include "Spaces/SpaceFactory.h"

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace level_set = svmp::FE::level_set;

// Structured triangle mesh of the unit square with a block partition of the
// cells over the ranks.  Every rank sees the whole mesh; only the owned cells
// differ, which is the replicated level-set layout used in production.  With
// `floor` the edges on y = 0 are boundary faces (local face 0 of their cells);
// with `columns` the blocks are columns of cells instead of rows.
class StructuredTrianglePartition final : public FE::assembly::IMeshAccess {
public:
    StructuredTrianglePartition(int n, int rank, int size, bool floor, bool columns,
                                std::vector<FE::GlobalIndex> cell_global_ids)
        : rank_(rank), size_(size), n_(n), floor_(floor), columns_(columns),
          cell_global_ids_(std::move(cell_global_ids))
    {
        const int extent = n + 1;
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                coordinates_.push_back({{static_cast<FE::Real>(i) / n,
                                         static_cast<FE::Real>(j) / n, 0.0}});
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const FE::GlobalIndex a = j * extent + i;
                const FE::GlobalIndex b = a + 1;
                const FE::GlobalIndex d = a + extent;
                const FE::GlobalIndex c = d + 1;
                if ((i + j) % 2 == 0) {
                    cells_.push_back({{a, b, c}});
                    cells_.push_back({{a, c, d}});
                } else {
                    cells_.push_back({{a, b, d}});
                    cells_.push_back({{b, c, d}});
                }
            }
        }
    }

    [[nodiscard]] int owner(FE::GlobalIndex cell) const
    {
        if (columns_) {
            const auto column = (cell / 2) % n_;
            return static_cast<int>((column * size_) / n_);
        }
        return static_cast<int>((cell * size_) / static_cast<FE::GlobalIndex>(cells_.size()));
    }

    [[nodiscard]] FE::dofs::MeshTopologyInfo topology() const
    {
        FE::dofs::MeshTopologyInfo info;
        info.n_cells = static_cast<FE::GlobalIndex>(cells_.size());
        info.n_vertices = static_cast<FE::GlobalIndex>(coordinates_.size());
        info.dim = 2;
        info.cell2vertex_offsets.push_back(0);
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (const auto v : cells_[c]) {
                info.cell2vertex_data.push_back(static_cast<FE::MeshIndex>(v));
            }
            info.cell2vertex_offsets.push_back(
                static_cast<FE::MeshOffset>(info.cell2vertex_data.size()));
            info.cell_gids.push_back(getCellGlobalId(static_cast<FE::GlobalIndex>(c)));
            info.cell_owner_ranks.push_back(owner(static_cast<FE::GlobalIndex>(c)));
        }
        for (std::size_t v = 0; v < coordinates_.size(); ++v) {
            info.vertex_gids.push_back(static_cast<FE::MeshGlobalId>(v));
        }
        return info;
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override
    {
        return static_cast<FE::GlobalIndex>(cells_.size());
    }
    [[nodiscard]] FE::GlobalIndex getCellGlobalId(FE::GlobalIndex cell) const override
    {
        return cell_global_ids_.empty() ? cell : cell_global_ids_.at(static_cast<std::size_t>(cell));
    }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override
    {
        FE::GlobalIndex count = 0;
        for (FE::GlobalIndex c = 0; c < numCells(); ++c) {
            count += owner(c) == rank_ ? 1 : 0;
        }
        return count;
    }
    [[nodiscard]] FE::GlobalIndex numVertices() const override
    {
        return static_cast<FE::GlobalIndex>(coordinates_.size());
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return floor_ ? n_ : 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex cell) const override
    {
        return owner(cell) == rank_;
    }
    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex) const override
    {
        return FE::ElementType::Triangle3;
    }
    void getCellNodes(FE::GlobalIndex cell, std::vector<FE::GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(c.begin(), c.end());
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(FE::GlobalIndex node) const override
    {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(FE::GlobalIndex cell,
                            std::vector<std::array<FE::Real, 3>>& coordinates) const override
    {
        coordinates.clear();
        for (const auto v : cells_.at(static_cast<std::size_t>(cell))) {
            coordinates.push_back(getNodeCoordinates(v));
        }
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(FE::GlobalIndex, FE::GlobalIndex) const override
    {
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex) const override { return 0; }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex> getInteriorFaceCells(
        FE::GlobalIndex) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        for (FE::GlobalIndex c = 0; c < numCells(); ++c) {
            callback(c);
        }
    }
    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        for (FE::GlobalIndex c = 0; c < numCells(); ++c) {
            if (owner(c) == rank_) {
                callback(c);
            }
        }
    }
    void forEachBoundaryFace(int,
                             std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback) const override
    {
        // The floor edge of column i is edge (0, 1) of the first triangle of cell (i, 0).
        for (FE::GlobalIndex i = 0; floor_ && i < n_; ++i) {
            callback(i, 2 * i);
        }
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>) const override
    {
    }

private:
    int rank_{0};
    int size_{1};
    FE::GlobalIndex n_{0};
    bool floor_{false};
    bool columns_{false};
    std::vector<FE::GlobalIndex> cell_global_ids_;
    std::vector<std::array<FE::Real, 3>> coordinates_;
    std::vector<std::array<FE::GlobalIndex, 3>> cells_;
};

// Structured Kuhn tetrahedra of the unit cube (six per cube cell, positively
// oriented), the cells partitioned over the ranks in slabs of constant y.
// Every rank sees the whole mesh.  With `floor` the faces on z = 0 are
// boundary faces (local face 0 of their cells).  With `reversed_vertex_ids`
// the vertex global IDs, and so the DOF numbering, run in reverse order.
class StructuredTetraPartition final : public FE::assembly::IMeshAccess {
public:
    StructuredTetraPartition(int n, int rank, int size, bool floor, bool reversed_vertex_ids)
        : rank_(rank), size_(size), n_(n), reversed_vertex_ids_(reversed_vertex_ids)
    {
        for (int k = 0; k <= n; ++k) {
            for (int j = 0; j <= n; ++j) {
                for (int i = 0; i <= n; ++i) {
                    coordinates_.push_back({{static_cast<FE::Real>(i) / n, static_cast<FE::Real>(j) / n,
                                             static_cast<FE::Real>(k) / n}});
                }
            }
        }
        const auto vertex = [&](const std::array<int, 3>& c) {
            return static_cast<FE::GlobalIndex>((c[2] * (n + 1) + c[1]) * (n + 1) + c[0]);
        };
        // Paths from corner 0 to corner 7 of a cube cell; the last step of the
        // first two is in z, so their first three vertices lie on its bottom.
        constexpr std::array<std::array<int, 3>, 6> paths{{
            {{0, 1, 2}}, {{1, 0, 2}}, {{0, 2, 1}}, {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}},
        }};
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    for (std::size_t p = 0; p < paths.size(); ++p) {
                        std::array<std::array<int, 3>, 4> tet{};
                        tet[0] = {{i, j, k}};
                        for (std::size_t step = 0; step < 3u; ++step) {
                            tet[step + 1u] = tet[step];
                            ++tet[step + 1u][static_cast<std::size_t>(paths[p][step])];
                        }
                        std::array<std::array<int, 3>, 3> e{};
                        for (std::size_t q = 0; q < 3u; ++q) {
                            for (std::size_t c = 0; c < 3u; ++c) e[q][c] = tet[q + 1u][c] - tet[0][c];
                        }
                        const int det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) -
                                        e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                                        e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
                        if (det < 0) std::swap(tet[1], tet[2]);
                        if (floor && k == 0 && p < 2u) floor_cells_.push_back(static_cast<FE::GlobalIndex>(cells_.size()));
                        cells_.push_back({{vertex(tet[0]), vertex(tet[1]), vertex(tet[2]), vertex(tet[3])}});
                    }
                }
            }
        }
    }

    [[nodiscard]] int owner(FE::GlobalIndex cell) const
    {
        const auto slab = (cell / 6) / n_ % n_;
        return static_cast<int>((slab * size_) / n_);
    }

    [[nodiscard]] FE::dofs::MeshTopologyInfo topology() const
    {
        FE::dofs::MeshTopologyInfo info;
        info.n_cells = static_cast<FE::GlobalIndex>(cells_.size());
        info.n_vertices = static_cast<FE::GlobalIndex>(coordinates_.size());
        info.dim = 3;
        info.cell2vertex_offsets.push_back(0);
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (const auto v : cells_[c]) {
                info.cell2vertex_data.push_back(static_cast<FE::MeshIndex>(v));
            }
            info.cell2vertex_offsets.push_back(static_cast<FE::MeshOffset>(info.cell2vertex_data.size()));
            info.cell_gids.push_back(static_cast<FE::GlobalIndex>(c));
            info.cell_owner_ranks.push_back(owner(static_cast<FE::GlobalIndex>(c)));
        }
        const auto vertices = coordinates_.size();
        for (std::size_t v = 0; v < vertices; ++v) {
            info.vertex_gids.push_back(static_cast<FE::MeshGlobalId>(reversed_vertex_ids_ ? vertices - 1u - v : v));
        }
        return info;
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return static_cast<FE::GlobalIndex>(cells_.size()); }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override
    {
        FE::GlobalIndex count = 0;
        for (FE::GlobalIndex c = 0; c < numCells(); ++c) count += owner(c) == rank_ ? 1 : 0;
        return count;
    }
    [[nodiscard]] FE::GlobalIndex numVertices() const override
    {
        return static_cast<FE::GlobalIndex>(coordinates_.size());
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override
    {
        return static_cast<FE::GlobalIndex>(floor_cells_.size());
    }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex cell) const override { return owner(cell) == rank_; }
    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex) const override { return FE::ElementType::Tetra4; }
    void getCellNodes(FE::GlobalIndex cell, std::vector<FE::GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(c.begin(), c.end());
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(FE::GlobalIndex node) const override
    {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(FE::GlobalIndex cell, std::vector<std::array<FE::Real, 3>>& coordinates) const override
    {
        coordinates.clear();
        for (const auto v : cells_.at(static_cast<std::size_t>(cell))) coordinates.push_back(getNodeCoordinates(v));
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(FE::GlobalIndex, FE::GlobalIndex) const override { return 0; }
    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex) const override { return 0; }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex> getInteriorFaceCells(FE::GlobalIndex) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        for (FE::GlobalIndex c = 0; c < numCells(); ++c) callback(c);
    }
    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        for (FE::GlobalIndex c = 0; c < numCells(); ++c) {
            if (owner(c) == rank_) callback(c);
        }
    }
    void forEachBoundaryFace(int, std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback) const override
    {
        for (std::size_t f = 0; f < floor_cells_.size(); ++f) callback(static_cast<FE::GlobalIndex>(f), floor_cells_[f]);
    }
    void forEachInteriorFace(std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>) const override {}

private:
    int rank_{0};
    int size_{1};
    FE::GlobalIndex n_{0};
    bool reversed_vertex_ids_{false};
    std::vector<std::array<FE::Real, 3>> coordinates_;
    std::vector<std::array<FE::GlobalIndex, 4>> cells_;
    std::vector<FE::GlobalIndex> floor_cells_;
};

[[nodiscard]] FE::dofs::DofDistributionOptions dofOptions(MPI_Comm communicator, int rank, int size)
{
    FE::dofs::DofDistributionOptions options;
    options.global_numbering = FE::dofs::GlobalNumberingMode::GlobalIds;
    options.ownership = FE::dofs::OwnershipStrategy::LowestRank;
    options.my_rank = rank;
    options.world_size = size;
    options.mpi_comm = communicator;
    return options;
}

// A partition mesh with its level-set and Dim-component velocity layouts.
template <class Mesh, std::size_t Dim>
struct PartitionLayout {
    Mesh mesh;
    FE::dofs::DofHandler phi;
    FE::dofs::DofHandler velocity;

    template <class... MeshArguments>
    PartitionLayout(MPI_Comm communicator, int rank, int size, int n, MeshArguments&&... arguments)
        : mesh(n, rank, size, std::forward<MeshArguments>(arguments)...)
    {
        const auto type = mesh.getCellType(0);
        FE::spaces::H1Space scalar(type, /*order=*/1);
        phi.distributeDofs(mesh.topology(), scalar, dofOptions(communicator, rank, size));
        phi.finalize();
        const auto vector_space = FE::spaces::VectorSpace(
            FE::spaces::SpaceType::H1, type, /*order=*/1, /*components=*/static_cast<int>(Dim));
        velocity.distributeDofs(mesh.topology(), *vector_space,
                                dofOptions(communicator, rank, size));
        velocity.finalize();
    }

    [[nodiscard]] std::vector<FE::Real> scalar(
        const std::function<FE::Real(const std::array<FE::Real, 3>&)>& f) const
    {
        std::vector<FE::Real> out(static_cast<std::size_t>(phi.getNumDofs()), 0.0);
        const auto* map = phi.getEntityDofMap();
        for (FE::GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            out[static_cast<std::size_t>(map->getVertexDofs(v).front())] =
                f(mesh.getNodeCoordinates(v));
        }
        return out;
    }

    [[nodiscard]] std::vector<FE::Real> vector(
        const std::function<std::array<FE::Real, Dim>(const std::array<FE::Real, 3>&)>& f) const
    {
        std::vector<FE::Real> out(static_cast<std::size_t>(velocity.getNumDofs()), 0.0);
        const auto* map = velocity.getEntityDofMap();
        for (FE::GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            const auto value = f(mesh.getNodeCoordinates(v));
            const auto dofs = map->getVertexDofs(v);
            for (std::size_t d = 0; d < Dim; ++d) {
                out[static_cast<std::size_t>(dofs[d])] = value[d];
            }
        }
        return out;
    }

    // Reconciled values by vertex (independent of the DOF numbering).
    [[nodiscard]] std::vector<FE::Real> byVertex(const std::vector<FE::Real>& values) const
    {
        std::vector<FE::Real> out(static_cast<std::size_t>(mesh.numVertices()), 0.0);
        const auto* map = phi.getEntityDofMap();
        for (FE::GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            out[static_cast<std::size_t>(v)] =
                values[static_cast<std::size_t>(map->getVertexDofs(v).front())];
        }
        return out;
    }
};

struct Layout : PartitionLayout<StructuredTrianglePartition, 2> {
    Layout(int n, MPI_Comm communicator, int rank, int size, bool floor = false, bool columns = false,
           std::vector<FE::GlobalIndex> cell_global_ids = {})
        : PartitionLayout(communicator, rank, size, n, floor, columns, std::move(cell_global_ids))
    {
    }
};

FE::Real ellipse(const std::array<FE::Real, 3>& x)
{
    const FE::Real dx = (x[0] - 0.513) / 0.31;
    const FE::Real dy = (x[1] - 0.472) / 0.22;
    return 0.25 * (std::sqrt(dx * dx + dy * dy) - 1.0);
}

} // namespace

TEST(LevelSetKinematicReconciliationMPI, PartitionedResultMatchesSerialReference)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 12;
    const Layout parallel(n, MPI_COMM_WORLD, rank, size);
    const Layout serial(n, MPI_COMM_SELF, 0, 1);

    const FE::Real dt = 2.0e-3;
    const auto rotation = [](const std::array<FE::Real, 3>& x) {
        return std::array<FE::Real, 2>{-1.3 * (x[1] - 0.5), 1.3 * (x[0] - 0.5)};
    };
    // A transported state with a local, sign-preserving inconsistency.
    const auto transported_field = [](const std::array<FE::Real, 3>& x) {
        return ellipse(x) + (x[0] > 0.6 ? 0.002 : 0.0) - 0.001 * x[1];
    };

    const auto run = [&](const Layout& layout, std::vector<FE::Real>& reconciled) {
        return level_set::reconcileLevelSetWithKinematicFlux(
            layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, dt,
            layout.scalar(ellipse), layout.scalar(transported_field),
            layout.vector(rotation), layout.vector(rotation), reconciled);
    };
    std::vector<FE::Real> parallel_values;
    std::vector<FE::Real> serial_values;
    const auto p = run(parallel, parallel_values);
    const auto s = run(serial, serial_values);
    ASSERT_TRUE(p.success) << p.diagnostic;
    ASSERT_TRUE(s.success) << s.diagnostic;
    EXPECT_TRUE(p.applied);
    EXPECT_EQ(p.iterations, s.iterations);
    EXPECT_EQ(p.previous_interface_cells, s.previous_interface_cells);
    EXPECT_EQ(p.current_interface_cells, s.current_interface_cells);
    EXPECT_EQ(p.corrected_dofs, s.corrected_dofs);
    EXPECT_EQ(p.sign_preserving_skipped_dofs, s.sign_preserving_skipped_dofs);
    EXPECT_EQ(p.sign_preserving_redistributed_dofs, s.sign_preserving_redistributed_dofs);
    EXPECT_NEAR(p.previous_negative_volume, s.previous_negative_volume, 1.0e-14);
    EXPECT_NEAR(p.transported_negative_volume, s.transported_negative_volume, 1.0e-14);
    EXPECT_NEAR(p.reconciled_negative_volume, s.reconciled_negative_volume, 1.0e-14);
    EXPECT_EQ(p.kinematic_volume_change, s.kinematic_volume_change);
    EXPECT_EQ(p.previous_interface_flux, s.previous_interface_flux);
    EXPECT_EQ(p.current_interface_flux, s.current_interface_flux);
    EXPECT_EQ(p.max_abs_correction, s.max_abs_correction);
    EXPECT_NEAR(p.reconciled_volume_error, s.reconciled_volume_error, 1.0e-14);
    EXPECT_LT(std::abs(s.reconciled_volume_error),
              1.0e-3 * std::abs(s.transported_volume_error));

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

TEST(LevelSetKinematicReconciliationMPI, BalancesTwoRegionsSharingAPartitionEdge)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // Each triangle has a different wet corner. At two or more ranks the
    // shared dry diagonal has a cut on each side owned by a different rank.
    const Layout parallel(1, MPI_COMM_WORLD, rank, size);
    const Layout serial(1, MPI_COMM_SELF, 0, 1);
    const auto run = [](const Layout& layout, bool exact_neighbor, std::vector<FE::Real>& endpoint) {
        const auto field = [&](FE::Real diagonal, FE::Real upper_tip) {
            return layout.scalar([&](const auto& x) {
                if (x[0] == x[1]) return diagonal;
                return x[0] > x[1] ? -1.0 : upper_tip;
            });
        };
        const auto zero = layout.vector([](const auto&) { return std::array<FE::Real, 2>{0., 0.}; });
        return level_set::reconcileLevelSetWithKinematicFlux(
            layout.mesh, layout.phi, layout.velocity, 0., 1.e-12, 0.01,
            field(1., -0.75), field(0.4, exact_neighbor ? -0.3 : -0.75), zero, zero, endpoint);
    };
    // Scaling all three coefficients of the upper triangle by 0.4 leaves
    // its cut exactly in place. It must still account for its neighbor's move.
    for (const bool exact_neighbor : {false, true}) {
        SCOPED_TRACE(exact_neighbor);
        std::vector<FE::Real> parallel_coefficients, serial_coefficients;
        const auto p = run(parallel, exact_neighbor, parallel_coefficients);
        const auto s = run(serial, exact_neighbor, serial_coefficients);
        ASSERT_TRUE(p.success) << p.diagnostic;
        ASSERT_TRUE(s.success) << s.diagnostic;
        EXPECT_LT(p.volume_tolerance, 1.e-10);
        const auto values = parallel.byVertex(parallel_coefficients);
        const auto reference = serial.byVertex(serial_coefficients);
        for (std::size_t v = 0; v < values.size(); ++v) {
            EXPECT_EQ(values[v], reference[v]) << "vertex " << v;
        }
        for (int tip : {1, 2}) {
            const auto root = [&](int other) { return values[tip] / (values[tip] - values[other]); };
            const FE::Real previous_root = tip == 1 ? 0.5 : 3. / 7.;
            const FE::Real area = 0.5 * root(0) * root(3);
            const FE::Real tolerance = exact_neighbor ? p.volume_tolerance : 1.e-12;
            EXPECT_NEAR(area, 0.5 * previous_root * previous_root, tolerance) << "tip " << tip;
        }
    }
}

TEST(LevelSetKinematicReconciliationMPI, RedistributesWithinARingSplitAcrossRanks)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const Layout parallel(2, MPI_COMM_WORLD, rank, size);
    const Layout serial(2, MPI_COMM_SELF, 0, 1);
    // The middle vertex and its eight dry neighbors form one cut-cell ring.
    const std::array<FE::Real, 9> previous{8., 8., 4., 0.125, -0.25, 1., 16., 0.125, 2.};
    const std::array<FE::Real, 9> transported{4., 8., 2., 0.25, -2., 2., 16., 0.0625, 4.};
    const auto run = [&](const Layout& layout, std::vector<FE::Real>& endpoint) {
        const auto field = [&](const auto& coefficients) {
            return layout.scalar([&](const auto& x) {
                const auto column = static_cast<std::size_t>(2 * x[0]);
                const auto row = static_cast<std::size_t>(2 * x[1]);
                return coefficients[3 * row + column];
            });
        };
        const auto zero = layout.vector([](const auto&) { return std::array<FE::Real, 2>{0., 0.}; });
        return level_set::reconcileLevelSetWithKinematicFlux(
            layout.mesh, layout.phi, layout.velocity, 0., 1.e-12, 0.01,
            field(previous), field(transported), zero, zero, endpoint);
    };
    std::vector<FE::Real> partitioned, reference;
    const auto p = run(parallel, partitioned);
    const auto s = run(serial, reference);
    ASSERT_TRUE(p.success) << p.diagnostic;
    ASSERT_TRUE(s.success) << s.diagnostic;
    const auto values = parallel.byVertex(partitioned);
    const auto serial_values = serial.byVertex(reference);
    for (std::size_t i = 0; i < values.size(); ++i) EXPECT_EQ(values[i], serial_values[i]);
    const auto area = [](const auto& phi) {
        constexpr std::array<int, 8> ring{0, 1, 2, 5, 8, 7, 6, 3};
        const auto root = [&](int v) { return phi[4] / (phi[4] - phi[v]); };
        FE::Real measure = 0;
        for (std::size_t k = 0; k < ring.size(); ++k) {
            measure += 0.125 * root(ring[k]) * root(ring[(k + 1) % ring.size()]);
        }
        return measure;
    };
    EXPECT_NEAR(area(values), area(previous), 1.e-11);
}

TEST(LevelSetKinematicReconciliationMPI, BlockedNodeRedistributionMatchesSerialReference)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 12;
    const Layout parallel(n, MPI_COMM_WORLD, rank, size);
    const Layout serial(n, MPI_COMM_SELF, 0, 1);
    const auto zero = [](const std::array<FE::Real, 3>&) {
        return std::array<FE::Real, 2>{0.0, 0.0};
    };
    // The column x = 0.5 changes sign in the transported state, so its share
    // is redistributed to the cells around it, across the partition.
    const auto run = [&](const Layout& layout, std::vector<FE::Real>& reconciled) {
        return level_set::reconcileLevelSetWithKinematicFlux(
            layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, 1.0,
            layout.scalar([](const auto& x) { return x[0] - 0.51; }),
            layout.scalar([](const auto& x) { return x[0] - 0.49; }),
            layout.vector(zero), layout.vector(zero), reconciled);
    };
    std::vector<FE::Real> parallel_values;
    std::vector<FE::Real> serial_values;
    const auto p = run(parallel, parallel_values);
    const auto s = run(serial, serial_values);
    EXPECT_FALSE(p.success);
    EXPECT_FALSE(s.success);
    EXPECT_FALSE(p.applied);
    EXPECT_FALSE(s.applied);
    EXPECT_GT(std::abs(s.reconciled_volume_error), s.volume_tolerance);
    EXPECT_NEAR(p.reconciled_volume_error, s.reconciled_volume_error, 1.0e-14);
    EXPECT_EQ(s.sign_preserving_redistributed_dofs, static_cast<std::size_t>(n + 1));
    EXPECT_EQ(p.sign_preserving_redistributed_dofs, s.sign_preserving_redistributed_dofs);
    EXPECT_EQ(p.sign_preserving_skipped_dofs, s.sign_preserving_skipped_dofs);
    EXPECT_EQ(p.iterations, s.iterations);
    EXPECT_NEAR(p.reconciled_negative_volume, s.reconciled_negative_volume, 1.0e-14);
    EXPECT_TRUE(parallel_values.empty());
    EXPECT_TRUE(serial_values.empty());
}

TEST(LevelSetKinematicReconciliationMPI, FrozenShareRedistributionMatchesSerialReference)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 12;
    const FE::Real h = 1.0 / n;
    const Layout parallel(n, MPI_COMM_WORLD, rank, size);
    const Layout serial(n, MPI_COMM_SELF, 0, 1);
    const auto zero = [](const std::array<FE::Real, 3>&) {
        return std::array<FE::Real, 2>{0.0, 0.0};
    };
    // A line 0.3 h from the column x = 0.5, except that the vertex (0.5, 0.5)
    // lies 8.4e-5 h from the interface; the previous state is lower by a
    // quarter of that.  Lowering the vertex would prune the positive corner
    // of the triangles it carries (fraction 1.4e-8 -> 8.1e-9), so they are
    // frozen and their volume is placed on neighbours across the partition.
    const FE::Real near = 8.4e-5 * h;
    const auto transported_field = [&](const std::array<FE::Real, 3>& x) {
        return std::abs(x[0] - 0.5) + std::abs(x[1] - 0.5) < 1.0e-9 ? near
                                                                     : x[0] - 0.5 + 0.3 * h;
    };
    const auto run = [&](const Layout& layout, std::vector<FE::Real>& reconciled) {
        const auto transported = layout.scalar(transported_field);
        std::vector<FE::Real> previous = transported;
        for (auto& value : previous) {
            value -= 0.25 * near;
        }
        return level_set::reconcileLevelSetWithKinematicFlux(
            layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, 1.0,
            previous, transported, layout.vector(zero), layout.vector(zero), reconciled);
    };
    std::vector<FE::Real> parallel_values;
    std::vector<FE::Real> serial_values;
    const auto p = run(parallel, parallel_values);
    const auto s = run(serial, serial_values);
    ASSERT_TRUE(p.success) << p.diagnostic;
    ASSERT_TRUE(s.success) << s.diagnostic;
    EXPECT_GT(s.degeneracy_frozen_dofs, 0u);
    EXPECT_EQ(p.degeneracy_frozen_dofs, s.degeneracy_frozen_dofs);
    EXPECT_EQ(p.sign_preserving_redistributed_dofs, s.sign_preserving_redistributed_dofs);
    EXPECT_EQ(p.sign_preserving_skipped_dofs, s.sign_preserving_skipped_dofs);
    EXPECT_EQ(p.iterations, s.iterations);
    EXPECT_LT(std::abs(s.reconciled_volume_error),
              1.0e-6 * std::abs(s.transported_volume_error));
    EXPECT_NEAR(p.reconciled_negative_volume, s.reconciled_negative_volume, 1.0e-14);
    const auto pv = parallel.byVertex(parallel_values);
    const auto sv = serial.byVertex(serial_values);
    for (std::size_t v = 0; v < pv.size(); ++v) {
        EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
    }
}

TEST(LevelSetKinematicReconciliationMPI, ComponentHandoffMatchesSerialReferenceAcrossThePartition)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // The block partition puts the rows below y = 1/2 on the first rank. A
    // one-vertex region at (0.5, 7/12) disappears 2.2 h above the straight
    // interface y = 0.4, so donor and recipient lie on different ranks.
    constexpr int n = 12;
    constexpr FE::Real r = 0.04;
    const Layout parallel(n, MPI_COMM_WORLD, rank, size);
    const Layout serial(n, MPI_COMM_SELF, 0, 1);
    const auto zero = [](const std::array<FE::Real, 3>&) { return std::array<FE::Real, 2>{0.0, 0.0}; };
    const level_set::LevelSetComponentHandoffOptions handoff{.enabled = true};
    for (const FE::Real sign : {1.0, -1.0}) {
        SCOPED_TRACE(sign);
        const auto previous_field = [&](const std::array<FE::Real, 3>& x) {
            const FE::Real region = std::abs(x[0] - 0.5) + std::abs(x[1] - 7.0 / 12.0) - r;
            return sign > 0 ? std::min(x[1] - 0.4, region) : std::max(x[1] - 0.8, -region);
        };
        const auto run = [&](const Layout& layout, std::vector<FE::Real>& reconciled) {
            const auto previous = layout.scalar(previous_field);
            auto transported = previous;
            for (auto& value : transported) {
                if (std::abs(value + sign * r) < 1.0e-14) value = -value;
            }
            return level_set::reconcileLevelSetWithKinematicFlux(
                layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, 0.01, previous, transported,
                layout.vector(zero), layout.vector(zero), reconciled, nullptr, &handoff);
        };
        std::vector<FE::Real> parallel_values;
        std::vector<FE::Real> serial_values;
        const auto p = run(parallel, parallel_values);
        const auto s = run(serial, serial_values);
        ASSERT_TRUE(s.success) << s.diagnostic;
        ASSERT_TRUE(p.success) << p.diagnostic;
        EXPECT_EQ(s.handed_off_components, 1u);
        EXPECT_EQ(p.handed_off_components, s.handed_off_components);
        EXPECT_GT(sign * s.handed_off_volume, 0.0);
        EXPECT_EQ(p.handed_off_volume, s.handed_off_volume);
        EXPECT_NEAR(p.reconciled_negative_volume, s.reconciled_negative_volume, 1.0e-14);
        EXPECT_NEAR(s.reconciled_negative_volume, s.previous_negative_volume, 1.0e-14);
        const auto pv = parallel.byVertex(parallel_values);
        const auto sv = serial.byVertex(serial_values);
        ASSERT_EQ(pv.size(), sv.size());
        for (std::size_t v = 0; v < pv.size(); ++v) {
            EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
        }
        std::vector<FE::Real> maximum(pv);
        std::vector<FE::Real> minimum(pv);
        MPI_Allreduce(MPI_IN_PLACE, maximum.data(), static_cast<int>(maximum.size()), MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, minimum.data(), static_cast<int>(minimum.size()), MPI_DOUBLE, MPI_MIN,
                      MPI_COMM_WORLD);
        for (std::size_t v = 0; v < pv.size(); ++v) {
            EXPECT_EQ(maximum[v], minimum[v]) << "vertex " << v;
        }
    }
}

TEST(LevelSetKinematicReconciliationMPI, CompactHandoffKeepsExactCellIdsAndBreaksDistanceTiesByGlobalId)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 16;
    constexpr int cells = 2 * n * n;
    constexpr FE::GlobalIndex base = FE::GlobalIndex{1} << 62;
    // The upper interface has the smaller cell IDs. All 512 high IDs round to
    // the same double, although ordering them must give the same recipient.
    std::vector<FE::GlobalIndex> small_ids, large_ids;
    for (int cell = 0; cell < cells; ++cell) {
        small_ids.push_back(cells - 1 - cell);
        large_ids.push_back(base + small_ids.back());
    }
    const Layout serial(n, MPI_COMM_SELF, 0, 1, false, false, small_ids);
    const Layout parallel(n, MPI_COMM_WORLD, rank, size, false, false, large_ids);
    constexpr FE::Real radius = 1.0 / 64.0;
    const auto background = [](const auto& x) {
        return std::min(x[1] - 23.0 / 64.0, 41.0 / 64.0 - x[1]);
    };
    const auto previous = [&](const auto& x) {
        return std::min(background(x), std::abs(x[0] - 0.5) + std::abs(x[1] - 0.5) - radius);
    };
    const auto transported = [&](const auto& x) {
        return (x[0] == 0.5 && x[1] == 0.5) ? radius : previous(x);
    };
    const level_set::LevelSetComponentHandoffOptions handoff{.enabled = true};
    const auto run = [&](const Layout& layout, std::vector<FE::Real>& endpoint) {
        const auto zero = layout.vector([](const auto&) { return std::array<FE::Real, 2>{}; });
        return level_set::reconcileLevelSetWithKinematicFlux(
            layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, 0.01, layout.scalar(previous),
            layout.scalar(transported), zero, zero, endpoint, nullptr, &handoff);
    };
    std::vector<FE::Real> serial_endpoint, parallel_endpoint;
    const auto reference = run(serial, serial_endpoint);
    const auto result = run(parallel, parallel_endpoint);
    ASSERT_TRUE(reference.success) << reference.diagnostic;
    ASSERT_TRUE(result.success) << result.diagnostic;
    ASSERT_EQ(reference.handed_off_components, 1u);
    ASSERT_EQ(result.handed_off_components, 1u);
    EXPECT_EQ(result.handed_off_volume, reference.handed_off_volume);

    // The only donor cells are the triangles incident to the central vertex.
    std::vector<FE::GlobalIndex> expected_cells;
    for (int cell = 0; cell < cells; ++cell) {
        std::vector<FE::GlobalIndex> vertices;
        parallel.mesh.getCellNodes(cell, vertices);
        constexpr FE::GlobalIndex center = (n / 2) * (n + 1) + n / 2;
        if (std::find(vertices.begin(), vertices.end(), center) != vertices.end()) {
            expected_cells.push_back(large_ids[cell]);
        }
    }
    std::sort(expected_cells.begin(), expected_cells.end());
    EXPECT_EQ(result.handed_off_cells, expected_cells);

    const auto expected = serial.byVertex(serial_endpoint);
    const auto observed = parallel.byVertex(parallel_endpoint);
    FE::Real upper_change = 0.0;
    for (FE::GlobalIndex v = 0; v < parallel.mesh.numVertices(); ++v) {
        const auto x = parallel.mesh.getNodeCoordinates(v);
        EXPECT_EQ(observed[static_cast<std::size_t>(v)], expected[static_cast<std::size_t>(v)]) << "vertex " << v;
        if (x[1] > 0.5) {
            upper_change = std::max(upper_change, std::abs(expected[v] - transported(x)));
        } else {
            EXPECT_NEAR(expected[v], transported(x), 1.0e-14);
        }
    }
    EXPECT_GT(upper_change, 1.0e-6);
}

TEST(LevelSetKinematicReconciliationMPI, CutWallCellGradientMatchesSerialReferenceAcrossThePartition)
{
    // The floor root of phi = x - r - y/4 nears the active end (1/2, 0) of its
    // cut wall facet, whose triangle has its third vertex above the inactive
    // end.  The active end lies on the boundary of the column blocks, and its
    // cut cells belong to one rank only, so the lumped cut-cell measures that
    // weigh the crossing projection must be summed before every rank projects.
    // The partitioned endpoint must equal the serial one on every rank, and
    // the wall-cell gradient must not turn as the root nears the vertex.
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n = 8;
    constexpr FE::Real h = 1.0 / n;
    const Layout parallel(n, MPI_COMM_WORLD, rank, size, /*floor=*/true, /*columns=*/true);
    const Layout serial(n, MPI_COMM_SELF, 0, 1, /*floor=*/true, /*columns=*/true);
    const FE::Real dt = 0.002;
    const FE::Real error = 0.01;
    const auto shift = [](const std::array<FE::Real, 3>&) { return std::array<FE::Real, 2>{-1.0, 0.0}; };
    for (const FE::Real fraction : {0.25, 0.02}) {
        SCOPED_TRACE(fraction);
        const FE::Real root = 4 * h + fraction * h;
        const auto previous = [&](const std::array<FE::Real, 3>& x) { return x[0] - root - dt - 0.25 * x[1]; };
        const auto transported = [&](const std::array<FE::Real, 3>& x) {
            return x[0] - root - 0.25 * x[1] + error * x[1] * (1.0 - x[1]);
        };
        const auto run = [&](const Layout& layout, std::vector<FE::Real>& reconciled) {
            return level_set::reconcileLevelSetWithKinematicFlux(
                layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, dt,
                layout.scalar(previous), layout.scalar(transported),
                layout.vector(shift), layout.vector(shift), reconciled);
        };
        std::vector<FE::Real> parallel_values;
        std::vector<FE::Real> serial_values;
        const auto p = run(parallel, parallel_values);
        const auto s = run(serial, serial_values);
        ASSERT_TRUE(p.success) << p.diagnostic;
        ASSERT_TRUE(s.success) << s.diagnostic;
        EXPECT_GT(s.wall_trace_dofs, 0u);
        EXPECT_EQ(p.wall_trace_dofs, s.wall_trace_dofs);
        EXPECT_EQ(p.iterations, s.iterations);
        EXPECT_NEAR(p.reconciled_volume_error, s.reconciled_volume_error, 1.0e-14);
        const auto pv = parallel.byVertex(parallel_values);
        const auto sv = serial.byVertex(serial_values);
        ASSERT_EQ(pv.size(), sv.size());
        for (std::size_t v = 0; v < pv.size(); ++v) {
            EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
        }
        // Vertices (4,0), (5,0), (5,1) of the cut wall cell and the floor root.
        const auto vertex = [&](int i, int j) { return static_cast<std::size_t>(j * (n + 1) + i); };
        const auto transported_values = parallel.byVertex(parallel.scalar(transported));
        const FE::Real a = pv[vertex(4, 0)];
        const FE::Real b = pv[vertex(5, 0)];
        EXPECT_NEAR(4 * h + h * a / (a - b), root, 1.0e-12);
        EXPECT_LE(std::abs(b - transported_values[vertex(5, 0)]), 0.2 * error * h * (1.0 - h));
        EXPECT_NEAR(std::atan2(pv[vertex(5, 1)] - b, b - a), std::atan2(-0.25, 1.0), 0.3 * std::acos(-1.0) / 180.0);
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
}

TEST(LevelSetKinematicReconciliationMPI, TetrahedralPartitionReproducesTheSerialEndpointBitForBit)
{
    // The partitioned run numbers its DOFs in reverse as well, so neither the
    // owned cells nor the DOF order of a rank match the serial reference.
    // Every interface sum, the component and node orders and the gathered
    // boundary facets must still give the serial endpoint bit for bit: for an
    // interior interface with a local inconsistency, for a plane interface
    // whose root on an impermeable floor the boundary-trace projection keeps,
    // and for such a plane whose floor roots lie off the grid.
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    using TetraLayout = PartitionLayout<StructuredTetraPartition, 3>;
    using Point = std::array<FE::Real, 3>;
    constexpr int n = 8;
    constexpr FE::Real h = 1.0 / n;
    const FE::Real dt = 2.0e-3;
    const auto compare = [&](bool floor, const std::function<FE::Real(const Point&)>& previous,
                             const std::function<FE::Real(const Point&)>& transported,
                             const std::function<Point(const Point&)>& advection) {
        const TetraLayout parallel(MPI_COMM_WORLD, rank, size, n, floor, /*reversed_vertex_ids=*/true);
        const TetraLayout serial(MPI_COMM_SELF, 0, 1, n, floor, /*reversed_vertex_ids=*/false);
        const auto run = [&](const TetraLayout& layout, std::vector<FE::Real>& reconciled) {
            return level_set::reconcileLevelSetWithKinematicFlux(
                layout.mesh, layout.phi, layout.velocity, 0.0, 1.0e-12, dt, layout.scalar(previous),
                layout.scalar(transported), layout.vector(advection), layout.vector(advection), reconciled);
        };
        std::vector<FE::Real> parallel_values;
        std::vector<FE::Real> serial_values;
        const auto p = run(parallel, parallel_values);
        const auto s = run(serial, serial_values);
        EXPECT_TRUE(s.success) << s.diagnostic;
        EXPECT_EQ(p.success, s.success) << p.diagnostic;
        EXPECT_TRUE(s.applied);
        EXPECT_EQ(floor, s.wall_trace_dofs > 0u);
        EXPECT_EQ(p.wall_trace_dofs, s.wall_trace_dofs);
        EXPECT_EQ(p.iterations, s.iterations);
        EXPECT_EQ(p.previous_interface_cells, s.previous_interface_cells);
        EXPECT_EQ(p.current_interface_cells, s.current_interface_cells);
        EXPECT_EQ(p.corrected_dofs, s.corrected_dofs);
        EXPECT_EQ(p.sign_preserving_redistributed_dofs, s.sign_preserving_redistributed_dofs);
        EXPECT_EQ(p.previous_interface_flux, s.previous_interface_flux);
        EXPECT_EQ(p.current_interface_flux, s.current_interface_flux);
        EXPECT_EQ(p.kinematic_volume_change, s.kinematic_volume_change);
        EXPECT_EQ(p.max_abs_correction, s.max_abs_correction);
        // The sharp volumes come from the volume service, summed cell by cell
        // in the partition's order: two orders of the cells' volumes differ by
        // at most their count times the unit round-off times the volume.
        const FE::Real volume_tolerance = static_cast<FE::Real>(serial.mesh.numCells()) *
                                          std::numeric_limits<FE::Real>::epsilon() *
                                          std::abs(s.reconciled_negative_volume);
        EXPECT_NEAR(p.reconciled_negative_volume, s.reconciled_negative_volume, volume_tolerance);
        EXPECT_NEAR(p.reconciled_volume_error, s.reconciled_volume_error, volume_tolerance);
        const auto pv = parallel.byVertex(parallel_values);
        const auto sv = serial.byVertex(serial_values);
        ASSERT_EQ(pv.size(), sv.size());
        for (std::size_t v = 0; v < pv.size(); ++v) {
            EXPECT_EQ(pv[v], sv[v]) << "vertex " << v;
        }
        std::vector<FE::Real> maximum(pv);
        std::vector<FE::Real> minimum(pv);
        MPI_Allreduce(MPI_IN_PLACE, maximum.data(), static_cast<int>(maximum.size()), MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, minimum.data(), static_cast<int>(minimum.size()), MPI_DOUBLE, MPI_MIN,
                      MPI_COMM_WORLD);
        for (std::size_t v = 0; v < pv.size(); ++v) {
            EXPECT_EQ(maximum[v], minimum[v]) << "vertex " << v;
        }
    };
    {
        SCOPED_TRACE("interior interface");
        const auto ellipsoid = [](const Point& x) {
            const FE::Real dx = (x[0] - 0.513) / 0.31;
            const FE::Real dy = (x[1] - 0.472) / 0.27;
            const FE::Real dz = (x[2] - 0.488) / 0.24;
            return 0.25 * (std::sqrt(dx * dx + dy * dy + dz * dz) - 1.0);
        };
        compare(
            false, ellipsoid,
            [&](const Point& x) { return ellipsoid(x) + (x[0] > 0.6 ? 0.002 : 0.0) - 0.001 * x[1]; },
            [](const Point& x) { return Point{-1.3 * (x[1] - 0.5), 1.3 * (x[0] - 0.5), 0.0}; });
    }
    {
        SCOPED_TRACE("root on an impermeable floor");
        const FE::Real root = 4 * h + 0.25 * h;
        compare(
            true, [&](const Point& x) { return x[0] - root - dt - 0.25 * x[2]; },
            [&](const Point& x) { return x[0] - root - 0.25 * x[2] + 0.01 * x[2] * (1.0 - x[2]) * (1.0 + x[1]); },
            [](const Point&) { return Point{-1.0, 0.0, 0.0}; });
    }
    {
        // The floor roots lie off the grid and vary along it, so the zero of a
        // crossed floor edge is inexact: it must not depend on which end of the
        // edge the DOF numbering puts first.
        SCOPED_TRACE("roots off the grid on an impermeable floor");
        const auto root = [&](const Point& x) { return 4.3 * h + 0.37 * h * x[1]; };
        compare(
            true, [&](const Point& x) { return x[0] - root(x) - dt - 0.25 * x[2]; },
            [&](const Point& x) {
                return x[0] - root(x) - 0.25 * x[2] + 0.01 * x[2] * (1.0 - x[2]) * (1.0 + x[1]);
            },
            [](const Point&) { return Point{-1.0, 0.0, 0.0}; });
    }
}
