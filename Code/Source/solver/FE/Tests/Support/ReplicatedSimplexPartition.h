#pragma once

/**
 * @file
 * @brief Structured simplex meshes of the unit square and cube whose cells are
 *        partitioned over the ranks while every rank sees the whole mesh, with
 *        their P1 layouts, for comparing partitioned services with a serial
 *        reference.
 */

#include "Assembly/Assembler.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Spaces/H1Space.h"
#include "Spaces/SpaceFactory.h"

#include <mpi.h>

#include <array>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace svmp::FE::test {

// Structured triangle mesh of the unit square with a block partition of the
// cells over the ranks.  Every rank sees the whole mesh; only the owned cells
// differ, which is the replicated layout of the level-set services.  With
// `floor` the edges on y = 0 are boundary faces (local face 0 of their cells);
// with `columns` the blocks are columns of cells instead of rows.
class StructuredTrianglePartition final : public assembly::IMeshAccess {
public:
    StructuredTrianglePartition(int n, int rank, int size, bool floor, bool columns,
                                std::vector<GlobalIndex> cell_global_ids)
        : rank_(rank), size_(size), n_(n), floor_(floor), columns_(columns),
          cell_global_ids_(std::move(cell_global_ids))
    {
        const int extent = n + 1;
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                coordinates_.push_back({{static_cast<Real>(i) / n,
                                         static_cast<Real>(j) / n, 0.0}});
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const GlobalIndex a = j * extent + i;
                const GlobalIndex b = a + 1;
                const GlobalIndex d = a + extent;
                const GlobalIndex c = d + 1;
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

    [[nodiscard]] int owner(GlobalIndex cell) const
    {
        if (columns_) {
            const auto column = (cell / 2) % n_;
            return static_cast<int>((column * size_) / n_);
        }
        return static_cast<int>((cell * size_) / static_cast<GlobalIndex>(cells_.size()));
    }

    [[nodiscard]] dofs::MeshTopologyInfo topology() const
    {
        dofs::MeshTopologyInfo info;
        info.n_cells = static_cast<GlobalIndex>(cells_.size());
        info.n_vertices = static_cast<GlobalIndex>(coordinates_.size());
        info.dim = 2;
        info.cell2vertex_offsets.push_back(0);
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (const auto v : cells_[c]) {
                info.cell2vertex_data.push_back(static_cast<MeshIndex>(v));
            }
            info.cell2vertex_offsets.push_back(
                static_cast<MeshOffset>(info.cell2vertex_data.size()));
            info.cell_gids.push_back(getCellGlobalId(static_cast<GlobalIndex>(c)));
            info.cell_owner_ranks.push_back(owner(static_cast<GlobalIndex>(c)));
        }
        for (std::size_t v = 0; v < coordinates_.size(); ++v) {
            info.vertex_gids.push_back(static_cast<MeshGlobalId>(v));
        }
        return info;
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }
    [[nodiscard]] GlobalIndex getCellGlobalId(GlobalIndex cell) const override
    {
        return cell_global_ids_.empty() ? cell : cell_global_ids_.at(static_cast<std::size_t>(cell));
    }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        GlobalIndex count = 0;
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            count += owner(c) == rank_ ? 1 : 0;
        }
        return count;
    }
    [[nodiscard]] GlobalIndex numVertices() const override
    {
        return static_cast<GlobalIndex>(coordinates_.size());
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return floor_ ? n_ : 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex cell) const override
    {
        return owner(cell) == rank_;
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override
    {
        return ElementType::Triangle3;
    }
    void getCellNodes(GlobalIndex cell, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(c.begin(), c.end());
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node) const override
    {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(GlobalIndex cell,
                            std::vector<std::array<Real, 3>>& coordinates) const override
    {
        coordinates.clear();
        for (const auto v : cells_.at(static_cast<std::size_t>(cell))) {
            coordinates.push_back(getNodeCoordinates(v));
        }
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override
    {
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return 0; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(
        GlobalIndex) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            callback(c);
        }
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            if (owner(c) == rank_) {
                callback(c);
            }
        }
    }
    void forEachBoundaryFace(int,
                             std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        // The floor edge of column i is edge (0, 1) of the first triangle of cell (i, 0).
        for (GlobalIndex i = 0; floor_ && i < n_; ++i) {
            callback(i, 2 * i);
        }
    }
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override
    {
    }

private:
    int rank_{0};
    int size_{1};
    GlobalIndex n_{0};
    bool floor_{false};
    bool columns_{false};
    std::vector<GlobalIndex> cell_global_ids_;
    std::vector<std::array<Real, 3>> coordinates_;
    std::vector<std::array<GlobalIndex, 3>> cells_;
};

// Structured Kuhn tetrahedra of the unit cube (six per cube cell, positively
// oriented), the cells partitioned over the ranks in slabs of constant y.
// Every rank sees the whole mesh.  With `floor` the faces on z = 0 are
// boundary faces (local face 0 of their cells).  With `reversed_vertex_ids`
// the vertex global IDs, and so the DOF numbering, run in reverse order.
class StructuredTetraPartition final : public assembly::IMeshAccess {
public:
    StructuredTetraPartition(int n, int rank, int size, bool floor, bool reversed_vertex_ids)
        : rank_(rank), size_(size), n_(n), reversed_vertex_ids_(reversed_vertex_ids)
    {
        for (int k = 0; k <= n; ++k) {
            for (int j = 0; j <= n; ++j) {
                for (int i = 0; i <= n; ++i) {
                    coordinates_.push_back({{static_cast<Real>(i) / n, static_cast<Real>(j) / n,
                                             static_cast<Real>(k) / n}});
                }
            }
        }
        const auto vertex = [&](const std::array<int, 3>& c) {
            return static_cast<GlobalIndex>((c[2] * (n + 1) + c[1]) * (n + 1) + c[0]);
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
                        if (floor && k == 0 && p < 2u) floor_cells_.push_back(static_cast<GlobalIndex>(cells_.size()));
                        cells_.push_back({{vertex(tet[0]), vertex(tet[1]), vertex(tet[2]), vertex(tet[3])}});
                    }
                }
            }
        }
    }

    [[nodiscard]] int owner(GlobalIndex cell) const
    {
        const auto slab = (cell / 6) / n_ % n_;
        return static_cast<int>((slab * size_) / n_);
    }

    [[nodiscard]] dofs::MeshTopologyInfo topology() const
    {
        dofs::MeshTopologyInfo info;
        info.n_cells = static_cast<GlobalIndex>(cells_.size());
        info.n_vertices = static_cast<GlobalIndex>(coordinates_.size());
        info.dim = 3;
        info.cell2vertex_offsets.push_back(0);
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (const auto v : cells_[c]) {
                info.cell2vertex_data.push_back(static_cast<MeshIndex>(v));
            }
            info.cell2vertex_offsets.push_back(static_cast<MeshOffset>(info.cell2vertex_data.size()));
            info.cell_gids.push_back(static_cast<GlobalIndex>(c));
            info.cell_owner_ranks.push_back(owner(static_cast<GlobalIndex>(c)));
        }
        const auto vertices = coordinates_.size();
        for (std::size_t v = 0; v < vertices; ++v) {
            info.vertex_gids.push_back(static_cast<MeshGlobalId>(reversed_vertex_ids_ ? vertices - 1u - v : v));
        }
        return info;
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        GlobalIndex count = 0;
        for (GlobalIndex c = 0; c < numCells(); ++c) count += owner(c) == rank_ ? 1 : 0;
        return count;
    }
    [[nodiscard]] GlobalIndex numVertices() const override
    {
        return static_cast<GlobalIndex>(coordinates_.size());
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override
    {
        return static_cast<GlobalIndex>(floor_cells_.size());
    }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex cell) const override { return owner(cell) == rank_; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return ElementType::Tetra4; }
    void getCellNodes(GlobalIndex cell, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(c.begin(), c.end());
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node) const override
    {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(GlobalIndex cell, std::vector<std::array<Real, 3>>& coordinates) const override
    {
        coordinates.clear();
        for (const auto v : cells_.at(static_cast<std::size_t>(cell))) coordinates.push_back(getNodeCoordinates(v));
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override { return 0; }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return 0; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) callback(c);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            if (owner(c) == rank_) callback(c);
        }
    }
    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        for (std::size_t f = 0; f < floor_cells_.size(); ++f) callback(static_cast<GlobalIndex>(f), floor_cells_[f]);
    }
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

private:
    int rank_{0};
    int size_{1};
    GlobalIndex n_{0};
    bool reversed_vertex_ids_{false};
    std::vector<std::array<Real, 3>> coordinates_;
    std::vector<std::array<GlobalIndex, 4>> cells_;
    std::vector<GlobalIndex> floor_cells_;
};

[[nodiscard]] inline dofs::DofDistributionOptions replicatedDofOptions(MPI_Comm communicator, int rank, int size)
{
    dofs::DofDistributionOptions options;
    options.global_numbering = dofs::GlobalNumberingMode::GlobalIds;
    options.ownership = dofs::OwnershipStrategy::LowestRank;
    options.my_rank = rank;
    options.world_size = size;
    options.mpi_comm = communicator;
    return options;
}

// A partition mesh with its scalar P1 layout and a Dim-component vector P1
// layout.
template <class Mesh, std::size_t Dim>
struct PartitionLayout {
    Mesh mesh;
    dofs::DofHandler phi;
    dofs::DofHandler vector_dofs;

    template <class... MeshArguments>
    PartitionLayout(MPI_Comm communicator, int rank, int size, int n, MeshArguments&&... arguments)
        : mesh(n, rank, size, std::forward<MeshArguments>(arguments)...)
    {
        const auto type = mesh.getCellType(0);
        spaces::H1Space scalar(type, /*order=*/1);
        phi.distributeDofs(mesh.topology(), scalar, replicatedDofOptions(communicator, rank, size));
        phi.finalize();
        const auto vector_space = spaces::VectorSpace(
            spaces::SpaceType::H1, type, /*order=*/1, /*components=*/static_cast<int>(Dim));
        vector_dofs.distributeDofs(mesh.topology(), *vector_space,
                                   replicatedDofOptions(communicator, rank, size));
        vector_dofs.finalize();
    }

    [[nodiscard]] std::vector<Real> scalar(
        const std::function<Real(const std::array<Real, 3>&)>& f) const
    {
        std::vector<Real> out(static_cast<std::size_t>(phi.getNumDofs()), 0.0);
        const auto* map = phi.getEntityDofMap();
        for (GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            out[static_cast<std::size_t>(map->getVertexDofs(v).front())] =
                f(mesh.getNodeCoordinates(v));
        }
        return out;
    }

    [[nodiscard]] std::vector<Real> vector(
        const std::function<std::array<Real, Dim>(const std::array<Real, 3>&)>& f) const
    {
        std::vector<Real> out(static_cast<std::size_t>(vector_dofs.getNumDofs()), 0.0);
        const auto* map = vector_dofs.getEntityDofMap();
        for (GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            const auto value = f(mesh.getNodeCoordinates(v));
            const auto vertex_dofs = map->getVertexDofs(v);
            for (std::size_t d = 0; d < Dim; ++d) {
                out[static_cast<std::size_t>(vertex_dofs[d])] = value[d];
            }
        }
        return out;
    }

    // Scalar values by vertex (independent of the DOF numbering).
    [[nodiscard]] std::vector<Real> byVertex(const std::vector<Real>& values) const
    {
        std::vector<Real> out(static_cast<std::size_t>(mesh.numVertices()), 0.0);
        const auto* map = phi.getEntityDofMap();
        for (GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
            out[static_cast<std::size_t>(v)] =
                values[static_cast<std::size_t>(map->getVertexDofs(v).front())];
        }
        return out;
    }
};

// The triangle partition with its layouts, mesh arguments after the communicator.
struct TrianglePartitionLayout : PartitionLayout<StructuredTrianglePartition, 2> {
    TrianglePartitionLayout(int n, MPI_Comm communicator, int rank, int size, bool floor = false,
                            bool columns = false, std::vector<GlobalIndex> cell_global_ids = {})
        : PartitionLayout(communicator, rank, size, n, floor, columns, std::move(cell_global_ids))
    {
    }
};

} // namespace svmp::FE::test
