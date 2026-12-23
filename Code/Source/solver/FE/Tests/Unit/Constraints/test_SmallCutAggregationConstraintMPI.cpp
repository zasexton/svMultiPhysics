/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_SmallCutAggregationConstraintMPI.cpp
 * @brief MPI regressions for communicator-global small-cut aggregation.
 */

#include <gtest/gtest.h>
#include "SimplexAggregationFixture.h"
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Mesh/Mesh.h"
#endif
#include <map>


#include "Assembly/Assembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "Constraints/SmallCutAggregationConstraint.h"
#include "Constraints/VertexDirichletConstraint.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Geometry/CutQuadrature.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
// Every small-cut aggregation prolongation report requested in this test
// binary is also built at its closure and compared bit for bit with the
// report built on request.
[[maybe_unused]] const bool small_cut_aggregation_lazy_report_verification =
    [] {
        svmp::FE::constraints::
            setSmallCutAggregationLazyReportVerificationForTesting(true);
        return true;
    }();
} // namespace


namespace svmp {
namespace FE {
namespace constraints {
namespace test {

namespace {

constexpr int kInterfaceMarker = 7;
constexpr int kWallMarker = 11;

class TwoQuadAggregationMeshAccess final : public assembly::IMeshAccess {
public:
    TwoQuadAggregationMeshAccess(int rank,
                                 bool full_view,
                                 bool expose_left_wall,
                                 bool rank_one_empty = false,
                                 bool all_cells_owned_by_rank_zero = false,
                                 bool global_entity_ids_available = true)
        : rank_(rank),
          full_view_(full_view),
          expose_left_wall_(expose_left_wall),
          rank_one_empty_(rank_one_empty),
          all_cells_owned_by_rank_zero_(all_cells_owned_by_rank_zero),
          global_entity_ids_available_(global_entity_ids_available)
    {
        if (rank_one_empty_ && rank_ == 1) {
            return;
        }
        if (full_view_) {
            nodes_ = {
                {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
                {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0},
                {2.0, 0.0, 0.0}, {2.0, 1.0, 0.0},
            };
            cells_ = {
                std::array<GlobalIndex, 4>{0, 2, 3, 1},
                std::array<GlobalIndex, 4>{2, 4, 5, 3},
            };
        } else {
            nodes_ = {
                {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0},
            };
            cells_ = {std::array<GlobalIndex, 4>{0, 1, 2, 3}};
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        if (rank_one_empty_ && rank_ == 1) {
            return 0;
        }
        if (all_cells_owned_by_rank_zero_) {
            return rank_ == 0 ? numCells() : 0;
        }
        return 1;
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override
    {
        return expose_left_wall_ ? 1 : 0;
    }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override
    {
        return full_view_ ? 1 : 0;
    }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override
    {
        return global_entity_ids_available_;
    }
    [[nodiscard]] GlobalIndex getCellGlobalId(
        GlobalIndex cell) const override
    {
        return cell;
    }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell) const override
    {
        if (all_cells_owned_by_rank_zero_) {
            return rank_ == 0;
        }
        return full_view_ ? static_cast<int>(cell) == rank_ : true;
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override
    {
        return ElementType::Quad4;
    }
    void getCellNodes(GlobalIndex cell,
                      std::vector<GlobalIndex>& nodes) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(connectivity.begin(), connectivity.end());
    }
    [[nodiscard]] std::array<Real, 3>
    getNodeCoordinates(GlobalIndex node) const override
    {
        return nodes_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        GlobalIndex cell,
        std::vector<std::array<Real, 3>>& coordinates) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        coordinates.resize(connectivity.size());
        for (std::size_t i = 0; i < connectivity.size(); ++i) {
            coordinates[i] =
                nodes_.at(static_cast<std::size_t>(connectivity[i]));
        }
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex,
                                               GlobalIndex cell) const override
    {
        return cell == 0 ? LocalIndex{3} : INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override
    {
        return kWallMarker;
    }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex) const override
    {
        return {0, 1};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
            callback(cell);
        }
    }
    void forEachOwnedCell(
        std::function<void(GlobalIndex)> callback) const override
    {
        if (rank_one_empty_ && rank_ == 1) {
            return;
        }
        if (all_cells_owned_by_rank_zero_) {
            if (rank_ == 0) {
                for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
                    callback(cell);
                }
            }
            return;
        }
        callback(full_view_ ? static_cast<GlobalIndex>(rank_) : 0);
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (expose_left_wall_ && (marker < 0 || marker == kWallMarker)) {
            callback(0, 0);
        }
    }
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback)
        const override
    {
        if (full_view_) {
            callback(0, 0, 1);
        }
    }

private:
    int rank_{0};
    bool full_view_{true};
    bool expose_left_wall_{false};
    bool rank_one_empty_{false};
    bool all_cells_owned_by_rank_zero_{false};
    bool global_entity_ids_available_{true};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

class FiveQuadAggregationMeshAccess final : public assembly::IMeshAccess {
public:
    explicit FiveQuadAggregationMeshAccess(int rank) : rank_(rank)
    {
        const int first_x = rank_ == 0 ? 0 : 1;
        const int last_x = 5;
        for (int x = first_x; x <= last_x; ++x) {
            nodes_.push_back(
                {static_cast<Real>(x), Real{0}, Real{0}});
            nodes_.push_back(
                {static_cast<Real>(x), Real{1}, Real{0}});
        }
        const int cell_count = rank_ == 0 ? 5 : 4;
        for (int cell = 0; cell < cell_count; ++cell) {
            const auto left = static_cast<GlobalIndex>(2 * cell);
            cells_.push_back({left, left + 2, left + 3, left + 1});
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        return rank_ == 0 ? 2 : 3;
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override
    {
        return static_cast<GlobalIndex>(cells_.size() - 1u);
    }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override
    {
        return true;
    }
    [[nodiscard]] GlobalIndex getCellGlobalId(
        GlobalIndex cell) const override
    {
        return cell + (rank_ == 0 ? 0 : 1);
    }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell) const override
    {
        const auto global_cell = cell + (rank_ == 0 ? 0 : 1);
        return rank_ == 0 ? global_cell < 2 : global_cell >= 2;
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override
    {
        return ElementType::Quad4;
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex,
                                               GlobalIndex) const override
    {
        return INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override
    {
        return -1;
    }
    void getCellNodes(GlobalIndex cell,
                      std::vector<GlobalIndex>& nodes) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(connectivity.begin(), connectivity.end());
    }
    [[nodiscard]] std::array<Real, 3>
    getNodeCoordinates(GlobalIndex node) const override
    {
        return nodes_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        GlobalIndex cell,
        std::vector<std::array<Real, 3>>& coordinates) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        coordinates.resize(connectivity.size());
        for (std::size_t i = 0; i < connectivity.size(); ++i) {
            coordinates[i] =
                nodes_.at(static_cast<std::size_t>(connectivity[i]));
        }
    }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex face) const override
    {
        return {face, face + 1};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        if (rank_ == 1) {
            // Enumerate only rank-1-owned cells. The rank-0 view includes the
            // whole band so it can propose both the nearer unavailable root
            // and a farther fallback; global owner face signatures still have
            // to connect the split ownership boundary without mutual halos.
            for (GlobalIndex cell = 1; cell < numCells(); ++cell) {
                callback(cell);
            }
            return;
        }
        for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
            callback(cell);
        }
    }
    void forEachOwnedCell(
        std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
            if (isOwnedCell(cell)) {
                callback(cell);
            }
        }
    }
    void forEachBoundaryFace(
        int,
        std::function<void(GlobalIndex, GlobalIndex)>) const override
    {
    }
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback)
        const override
    {
        for (GlobalIndex face = 0; face < numInteriorFaces(); ++face) {
            callback(face, face, face + 1);
        }
    }

private:
    int rank_{0};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

class SixQuadEqualRootMeshAccess final : public assembly::IMeshAccess {
public:
    SixQuadEqualRootMeshAccess(int rank, bool reverse_ownership)
        : rank_(rank), reverse_ownership_(reverse_ownership)
    {
        for (int x = 0; x <= 6; ++x) {
            nodes_.push_back(
                {static_cast<Real>(x), Real{0}, Real{0}});
            nodes_.push_back(
                {static_cast<Real>(x), Real{1}, Real{0}});
        }
        for (GlobalIndex cell = 0; cell < 6; ++cell) {
            const auto left = 2 * cell;
            cells_.push_back({left, left + 2, left + 3, left + 1});
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 3; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 5; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override
    {
        return true;
    }
    [[nodiscard]] GlobalIndex getCellGlobalId(
        GlobalIndex cell) const override
    {
        constexpr std::array<GlobalIndex, 6> physical_cell_gids{
            82, 101, 102, 103, 104, 41};
        return physical_cell_gids.at(static_cast<std::size_t>(cell));
    }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell) const override
    {
        return ownerRank(cell) == rank_;
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override
    {
        return ElementType::Quad4;
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex,
                                               GlobalIndex) const override
    {
        return INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override
    {
        return -1;
    }
    void getCellNodes(GlobalIndex cell,
                      std::vector<GlobalIndex>& nodes) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(connectivity.begin(), connectivity.end());
    }
    [[nodiscard]] std::array<Real, 3>
    getNodeCoordinates(GlobalIndex node) const override
    {
        return nodes_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        GlobalIndex cell,
        std::vector<std::array<Real, 3>>& coordinates) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        coordinates.resize(connectivity.size());
        for (std::size_t i = 0; i < connectivity.size(); ++i) {
            coordinates[i] =
                nodes_.at(static_cast<std::size_t>(connectivity[i]));
        }
    }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex face) const override
    {
        return {face, face + 1};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        // Only the owner exposes geometry to proposal construction. This
        // makes each equal-distance root's provider rank observable while
        // the global owner-face ledger still reconstructs the full strip.
        forEachOwnedCell(std::move(callback));
    }
    void forEachOwnedCell(
        std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
            if (isOwnedCell(cell)) {
                callback(cell);
            }
        }
    }
    void forEachBoundaryFace(
        int,
        std::function<void(GlobalIndex, GlobalIndex)>) const override
    {
    }
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback)
        const override
    {
        for (GlobalIndex face = 0; face < numInteriorFaces(); ++face) {
            callback(face, face, face + 1);
        }
    }

private:
    [[nodiscard]] int ownerRank(GlobalIndex cell) const
    {
        const int base_owner = cell < 3 ? 0 : 1;
        return reverse_ownership_ ? 1 - base_owner : base_owner;
    }

    int rank_{0};
    bool reverse_ownership_{false};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

// Strip of six unit quads, cells 0..5 at x = [c, c + 1]; rank 0 owns cells
// 0..3 and sees all of them, rank 1 owns cells 4 and 5 and sees cells 1..5
// (three ghost cells, so cells 1 and 2 are deep in its halo and are neither
// owned nor face neighbours of an owned cell).
class SixQuadDeepHaloMeshAccess final : public assembly::IMeshAccess {
public:
    explicit SixQuadDeepHaloMeshAccess(int rank) : rank_(rank)
    {
        const int first_x = firstCell();
        for (int x = first_x; x <= 6; ++x) {
            nodes_.push_back({static_cast<Real>(x), Real{0}, Real{0}});
            nodes_.push_back({static_cast<Real>(x), Real{1}, Real{0}});
        }
        for (int cell = 0; cell < 6 - first_x; ++cell) {
            const auto left = static_cast<GlobalIndex>(2 * cell);
            cells_.push_back({left, left + 2, left + 3, left + 1});
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        return rank_ == 0 ? 4 : 2;
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override
    {
        return static_cast<GlobalIndex>(cells_.size() - 1u);
    }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override
    {
        return true;
    }
    [[nodiscard]] GlobalIndex getCellGlobalId(
        GlobalIndex cell) const override
    {
        return cell + firstCell();
    }
    [[nodiscard]] bool isOwnedCell(GlobalIndex cell) const override
    {
        return (cell + firstCell() < 4) == (rank_ == 0);
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override
    {
        return ElementType::Quad4;
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex,
                                               GlobalIndex) const override
    {
        return INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override
    {
        return -1;
    }
    void getCellNodes(GlobalIndex cell,
                      std::vector<GlobalIndex>& nodes) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        nodes.assign(connectivity.begin(), connectivity.end());
    }
    [[nodiscard]] std::array<Real, 3>
    getNodeCoordinates(GlobalIndex node) const override
    {
        return nodes_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        GlobalIndex cell,
        std::vector<std::array<Real, 3>>& coordinates) const override
    {
        const auto& connectivity = cells_.at(static_cast<std::size_t>(cell));
        coordinates.resize(connectivity.size());
        for (std::size_t i = 0; i < connectivity.size(); ++i) {
            coordinates[i] =
                nodes_.at(static_cast<std::size_t>(connectivity[i]));
        }
    }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex face) const override
    {
        return {face, face + 1};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
            callback(cell);
        }
    }
    void forEachOwnedCell(
        std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex cell = 0; cell < numCells(); ++cell) {
            if (isOwnedCell(cell)) {
                callback(cell);
            }
        }
    }
    void forEachBoundaryFace(
        int,
        std::function<void(GlobalIndex, GlobalIndex)>) const override
    {
    }
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback)
        const override
    {
        for (GlobalIndex face = 0; face < numInteriorFaces(); ++face) {
            callback(face, face, face + 1);
        }
    }

private:
    [[nodiscard]] int firstCell() const { return rank_ == 0 ? 0 : 1; }

    int rank_{0};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

dofs::MeshTopologyInfo fullTopology()
{
    dofs::MeshTopologyInfo topology;
    topology.dim = 2;
    topology.n_cells = 2;
    topology.n_vertices = 6;
    topology.cell2vertex_offsets = {0, 4, 8};
    topology.cell2vertex_data = {0, 2, 3, 1, 2, 4, 5, 3};
    topology.vertex_gids = {0, 1, 2, 3, 4, 5};
    topology.vertex_coords = {
        0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        1.0, 1.0, 2.0, 0.0, 2.0, 1.0,
    };
    topology.cell_gids = {0, 1};
    topology.cell_owner_ranks = {0, 1};
    topology.neighbor_ranks = {0, 1};
    return topology;
}

dofs::MeshTopologyInfo leftCellOnlyTopology()
{
    dofs::MeshTopologyInfo topology;
    topology.dim = 2;
    topology.n_cells = 1;
    topology.n_vertices = 4;
    topology.cell2vertex_offsets = {0, 4};
    topology.cell2vertex_data = {0, 1, 2, 3};
    // Local node order is (gid 0, gid 2, gid 3, gid 1).
    topology.vertex_gids = {0, 2, 3, 1};
    topology.vertex_coords = {
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
    };
    topology.cell_gids = {0};
    topology.cell_owner_ranks = {0};
    topology.neighbor_ranks = {1};
    return topology;
}

dofs::MeshTopologyInfo allCellsOnRankZeroTopology(int rank)
{
    // FESystem setup requires a nonempty topology on every rank. Rank 1 keeps
    // an all-ghost DOF view so setup collectives remain well formed, while its
    // IMeshAccess below enumerates zero cells/rules/support for aggregation.
    auto topology = fullTopology();
    topology.cell_owner_ranks = {0, 0};
    topology.neighbor_ranks = {rank == 0 ? 1 : 0};
    return topology;
}

dofs::MeshTopologyInfo fiveQuadTopology(int rank)
{
    dofs::MeshTopologyInfo topology;
    topology.dim = 2;
    const int first_x = rank == 0 ? 0 : 1;
    const int n_cells = rank == 0 ? 5 : 4;
    const int n_vertices = rank == 0 ? 12 : 10;
    topology.n_cells = n_cells;
    topology.n_vertices = n_vertices;
    topology.cell2vertex_offsets.reserve(
        static_cast<std::size_t>(n_cells + 1));
    topology.cell2vertex_offsets.push_back(0);
    for (int cell = 0; cell < n_cells; ++cell) {
        const int left = 2 * cell;
        topology.cell2vertex_data.insert(
            topology.cell2vertex_data.end(),
            {left, left + 2, left + 3, left + 1});
        topology.cell2vertex_offsets.push_back(
            static_cast<GlobalIndex>(topology.cell2vertex_data.size()));
    }
    for (int local_x = 0; local_x <= n_cells; ++local_x) {
        const auto global_x = first_x + local_x;
        topology.vertex_gids.push_back(2 * global_x);
        topology.vertex_gids.push_back(2 * global_x + 1);
        topology.vertex_coords.insert(
            topology.vertex_coords.end(),
            {static_cast<Real>(global_x), Real{0},
             static_cast<Real>(global_x), Real{1}});
    }
    for (int local_cell = 0; local_cell < n_cells; ++local_cell) {
        const auto global_cell = first_x + local_cell;
        topology.cell_gids.push_back(global_cell);
        topology.cell_owner_ranks.push_back(global_cell < 2 ? 0 : 1);
    }
    topology.neighbor_ranks = {rank == 0 ? 1 : 0};
    return topology;
}

dofs::MeshTopologyInfo sixQuadEqualRootTopology(bool reverse_ownership,
                                                int rank)
{
    dofs::MeshTopologyInfo topology;
    topology.dim = 2;
    topology.n_cells = 6;
    topology.n_vertices = 14;
    topology.cell2vertex_offsets.reserve(7);
    topology.cell2vertex_offsets.push_back(0);
    for (int cell = 0; cell < 6; ++cell) {
        const int left = 2 * cell;
        topology.cell2vertex_data.insert(
            topology.cell2vertex_data.end(),
            {left, left + 2, left + 3, left + 1});
        topology.cell2vertex_offsets.push_back(
            static_cast<GlobalIndex>(topology.cell2vertex_data.size()));
    }
    for (GlobalIndex vertex = 0; vertex < 14; ++vertex) {
        topology.vertex_gids.push_back(vertex);
        topology.vertex_coords.push_back(
            static_cast<Real>(vertex / 2));
        topology.vertex_coords.push_back(
            static_cast<Real>(vertex % 2));
    }
    topology.cell_gids = {82, 101, 102, 103, 104, 41};
    for (GlobalIndex cell = 0; cell < 6; ++cell) {
        const int base_owner = cell < 3 ? 0 : 1;
        topology.cell_owner_ranks.push_back(
            reverse_ownership ? 1 - base_owner : base_owner);
    }
    topology.neighbor_ranks = {rank == 0 ? 1 : 0};
    return topology;
}

dofs::MeshTopologyInfo sixQuadDeepHaloTopology(int rank)
{
    dofs::MeshTopologyInfo topology;
    topology.dim = 2;
    const int first_x = rank == 0 ? 0 : 1;
    const int n_cells = 6 - first_x;
    topology.n_cells = n_cells;
    topology.n_vertices = 2 * (n_cells + 1);
    topology.cell2vertex_offsets.push_back(0);
    for (int cell = 0; cell < n_cells; ++cell) {
        const int left = 2 * cell;
        topology.cell2vertex_data.insert(
            topology.cell2vertex_data.end(),
            {left, left + 2, left + 3, left + 1});
        topology.cell2vertex_offsets.push_back(
            static_cast<GlobalIndex>(topology.cell2vertex_data.size()));
    }
    for (int local_x = 0; local_x <= n_cells; ++local_x) {
        const auto global_x = first_x + local_x;
        topology.vertex_gids.push_back(2 * global_x);
        topology.vertex_gids.push_back(2 * global_x + 1);
        topology.vertex_coords.insert(
            topology.vertex_coords.end(),
            {static_cast<Real>(global_x), Real{0},
             static_cast<Real>(global_x), Real{1}});
    }
    for (int local_cell = 0; local_cell < n_cells; ++local_cell) {
        const auto global_cell = first_x + local_cell;
        topology.cell_gids.push_back(global_cell);
        topology.cell_owner_ranks.push_back(global_cell < 4 ? 0 : 1);
    }
    topology.neighbor_ranks = {rank == 0 ? 1 : 0};
    return topology;
}

systems::SetupOptions setupOptions(int rank,
                                  int world_size,
                                  MPI_Comm comm = MPI_COMM_WORLD)
{
    systems::SetupOptions options;
    options.dof_options.global_numbering =
        dofs::GlobalNumberingMode::OwnerContiguous;
    options.dof_options.ownership = dofs::OwnershipStrategy::CellOwner;
    options.dof_options.my_rank = rank;
    options.dof_options.world_size = world_size;
    options.dof_options.mpi_comm = comm;
    return options;
}

struct CellRule {
    GlobalIndex cell{-1};
    Real fraction{0};
    bool full{false};
    geometry::CutIntegrationSide side{
        geometry::CutIntegrationSide::Negative};
};

std::shared_ptr<assembly::CutIntegrationContext> cutContext(
    std::initializer_list<CellRule> cell_rules,
    GlobalIndex physical_cell_gid_offset = 0)
{
    auto context = std::make_shared<assembly::CutIntegrationContext>();
    for (const auto& cell_rule : cell_rules) {
        const auto physical_cell_gid =
            cell_rule.cell + physical_cell_gid_offset;
        const auto cut_topology_revision =
            interfaces::cutVolumeStableId(
                kInterfaceMarker,
                physical_cell_gid,
                /*local_region_index=*/0,
                cell_rule.side,
                /*source_revision=*/1u);
        assembly::CutCellAssemblyMetadata metadata{};
        metadata.cell = cell_rule.cell;
        metadata.parent_entity = cell_rule.cell;
        metadata.side = cell_rule.side;
        metadata.volume_fraction = cell_rule.fraction;
        metadata.revision_key = cut_topology_revision;
        metadata.cut_topology_revision = cut_topology_revision;

        geometry::CutQuadratureRule rule{};
        rule.kind = geometry::CutQuadratureKind::Volume;
        rule.side = cell_rule.side;
        rule.measure = cell_rule.fraction;
        rule.parent_measure = Real{1};
        rule.volume_fraction = cell_rule.fraction;
        rule.full_cell_equivalent = cell_rule.full;
        rule.frame = geometry::CutGeometryFrame::Current;
        rule.provenance.parent_entity = cell_rule.cell;
        rule.provenance.parent_entity_global_id =
            physical_cell_gid;
        rule.provenance.marker = kInterfaceMarker;
        rule.provenance.cut_topology_revision =
            cut_topology_revision;
        context->addGeneratedVolumeRule(kInterfaceMarker, metadata, rule);
    }
    return context;
}

std::shared_ptr<assembly::CutIntegrationContext>
sixQuadEqualRootCutContext(int rank, bool reverse_ownership)
{
    auto context = std::make_shared<assembly::CutIntegrationContext>();
    constexpr std::array<GlobalIndex, 6> physical_cell_gids{
        82, 101, 102, 103, 104, 41};
    for (GlobalIndex cell = 0; cell < 6; ++cell) {
        const int base_owner = cell < 3 ? 0 : 1;
        const int owner =
            reverse_ownership ? 1 - base_owner : base_owner;
        if (owner != rank) {
            continue;
        }
        const bool full = cell == 0 || cell == 5;
        const Real fraction = full ? Real{1} : Real{0.25};
        const auto physical_cell_gid =
            physical_cell_gids.at(
                static_cast<std::size_t>(cell));
        const auto cut_topology_revision =
            interfaces::cutVolumeStableId(
                kInterfaceMarker,
                physical_cell_gid,
                /*local_region_index=*/0,
                geometry::CutIntegrationSide::Negative,
                /*source_revision=*/1u);

        assembly::CutCellAssemblyMetadata metadata{};
        metadata.cell = cell;
        metadata.parent_entity = cell;
        metadata.side = geometry::CutIntegrationSide::Negative;
        metadata.volume_fraction = fraction;
        metadata.revision_key = cut_topology_revision;
        metadata.cut_topology_revision = cut_topology_revision;

        geometry::CutQuadratureRule rule{};
        rule.kind = geometry::CutQuadratureKind::Volume;
        rule.side = geometry::CutIntegrationSide::Negative;
        rule.measure = fraction;
        rule.parent_measure = Real{1};
        rule.volume_fraction = fraction;
        rule.full_cell_equivalent = full;
        rule.frame = geometry::CutGeometryFrame::Current;
        rule.provenance.parent_entity = cell;
        rule.provenance.parent_entity_global_id =
            physical_cell_gid;
        rule.provenance.marker = kInterfaceMarker;
        rule.provenance.cut_topology_revision =
            cut_topology_revision;
        context->addGeneratedVolumeRule(kInterfaceMarker, metadata, rule);
    }
    return context;
}

// Fixes the x = 0 vertices (local vertices 0 and 1 of rank 0, which owns
// them; rank 1 does not see them) to a common value.
class RankZeroLeftWallDirichlet final : public ISystemConstraint {
public:
    RankZeroLeftWallDirichlet(FieldId field, int rank, Real value)
        : field_(field), rank_(rank), value_(value)
    {
    }

    void apply(const systems::FESystem& system,
               AffineConstraints& constraints) override
    {
        if (rank_ != 0) {
            return;
        }
        const auto* entity_map =
            system.fieldDofHandler(field_).getEntityDofMap();
        if (entity_map == nullptr) {
            throw std::logic_error(
                "left-wall Dirichlet requires a vertex DOF map");
        }
        const auto offset = system.fieldDofOffset(field_);
        for (const GlobalIndex vertex : {GlobalIndex{0}, GlobalIndex{1}}) {
            const auto dofs = entity_map->getVertexDofs(vertex);
            if (dofs.size() != 1u) {
                throw std::logic_error(
                    "left-wall Dirichlet requires scalar vertex DOFs");
            }
            constraints.addDirichlet(offset + dofs.front(), value_);
        }
    }

    bool updateValues(const systems::FESystem&,
                      AffineConstraints&,
                      double,
                      double) override
    {
        return false;
    }

    [[nodiscard]] bool isTimeDependent() const noexcept override
    {
        return false;
    }

    [[nodiscard]] systems::SetupStorageRequirements
    storageRequirements() const noexcept override
    {
        systems::SetupStorageRequirements requirements;
        requirements.entity_dof_map = true;
        return requirements;
    }

private:
    FieldId field_{INVALID_FIELD_ID};
    int rank_{0};
    Real value_{0};
};

class RankZeroPrivateCycleOnRebuild final : public ISystemConstraint {
public:
    explicit RankZeroPrivateCycleOnRebuild(FieldId field, int rank)
        : field_(field), rank_(rank)
    {
    }

    void apply(const systems::FESystem& system,
               AffineConstraints& constraints) override
    {
        if (!system.isSetup() || rank_ != 0) {
            return;
        }
        const auto* entity_map =
            system.fieldDofHandler(field_).getEntityDofMap();
        if (entity_map == nullptr) {
            throw std::logic_error(
                "rank-private cycle requires a vertex DOF map");
        }
        const auto first = entity_map->getVertexDofs(0);
        const auto second = entity_map->getVertexDofs(1);
        if (first.size() != 1u || second.size() != 1u) {
            throw std::logic_error(
                "rank-private cycle requires scalar vertex DOFs");
        }
        const auto offset = system.fieldDofOffset(field_);
        const auto first_dof = offset + first.front();
        const auto second_dof = offset + second.front();
        constraints.addLine(first_dof);
        constraints.addEntry(first_dof, second_dof, 1.0);
        constraints.addLine(second_dof);
        constraints.addEntry(second_dof, first_dof, 1.0);
    }

    bool updateValues(const systems::FESystem&,
                      AffineConstraints&,
                      double,
                      double) override
    {
        return false;
    }

    [[nodiscard]] bool isTimeDependent() const noexcept override
    {
        return false;
    }

    [[nodiscard]] systems::SetupStorageRequirements
    storageRequirements() const noexcept override
    {
        systems::SetupStorageRequirements requirements;
        requirements.entity_dof_map = true;
        return requirements;
    }

private:
    FieldId field_{INVALID_FIELD_ID};
    int rank_{0};
};

class RankZeroPrivateApplyFailureOnRebuild final
    : public ISystemConstraint {
public:
    explicit RankZeroPrivateApplyFailureOnRebuild(int rank)
        : rank_(rank)
    {
    }

    void apply(const systems::FESystem& system,
               AffineConstraints&) override
    {
        if (system.isSetup() && rank_ == 0) {
            throw std::runtime_error(
                "rank-zero private apply failure on rebuild");
        }
    }

    bool updateValues(const systems::FESystem&,
                      AffineConstraints&,
                      double,
                      double) override
    {
        return false;
    }

    [[nodiscard]] bool isTimeDependent() const noexcept override
    {
        return false;
    }

    [[nodiscard]] systems::SetupStorageRequirements
    storageRequirements() const noexcept override
    {
        return {};
    }

private:
    int rank_{0};
};

template <int Tag>
class TaggedNoOpSystemConstraint final : public ISystemConstraint {
public:
    void apply(const systems::FESystem&,
               AffineConstraints&) override
    {
    }

    bool updateValues(const systems::FESystem&,
                      AffineConstraints&,
                      double,
                      double) override
    {
        return false;
    }

    [[nodiscard]] bool isTimeDependent() const noexcept override
    {
        return false;
    }

    [[nodiscard]] systems::SetupStorageRequirements
    storageRequirements() const noexcept override
    {
        return {};
    }
};

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* key, const char* value) : key_(key)
    {
        if (const char* prior = std::getenv(key_)) {
            prior_ = std::string(prior);
        }
        ::setenv(key_, value, 1);
    }

    ~ScopedEnvVar()
    {
        if (prior_.has_value()) {
            ::setenv(key_, prior_->c_str(), 1);
        } else {
            ::unsetenv(key_);
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    const char* key_;
    std::optional<std::string> prior_;
};

struct CollectiveOutcome {
    int minimum_threw{0};
    int maximum_threw{0};
    std::string local_message{};

    [[nodiscard]] bool allSucceeded() const noexcept
    {
        return maximum_threw == 0;
    }
    [[nodiscard]] bool allThrew() const noexcept
    {
        return minimum_threw == 1;
    }
};

template <typename Callable>
CollectiveOutcome invokeCollectively(MPI_Comm comm, Callable&& callable)
{
    int local_threw = 0;
    std::string message;
    try {
        std::forward<Callable>(callable)();
    } catch (const std::exception& error) {
        local_threw = 1;
        message = error.what();
    } catch (...) {
        local_threw = 1;
        message = "non-std exception";
    }

    CollectiveOutcome outcome;
    outcome.local_message = std::move(message);
    MPI_Allreduce(&local_threw,
                  &outcome.minimum_threw,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&local_threw,
                  &outcome.maximum_threw,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    return outcome;
}

bool anyMessageContains(MPI_Comm comm,
                        const CollectiveOutcome& outcome,
                        const std::string& needle)
{
    const int local = outcome.local_message.find(needle) != std::string::npos
                          ? 1
                          : 0;
    int any = 0;
    MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, comm);
    return any != 0;
}

GlobalIndex vertexDof(const systems::FESystem& system,
                      FieldId field,
                      GlobalIndex local_vertex)
{
    const auto* entity_map = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity_map, nullptr);
    if (entity_map == nullptr) {
        return -1;
    }
    const auto dofs = entity_map->getVertexDofs(local_vertex);
    EXPECT_EQ(dofs.size(), 1u);
    return dofs.empty() ? -1 : system.fieldDofOffset(field) + dofs.front();
}

std::vector<std::pair<GlobalIndex, double>> lineEntries(
    const systems::FESystem& system,
    GlobalIndex slave)
{
    std::vector<std::pair<GlobalIndex, double>> entries;
    const auto line = system.constraints().getConstraint(slave);
    EXPECT_TRUE(line.has_value());
    if (!line.has_value()) {
        return entries;
    }
    for (const auto& entry : line->entries) {
        entries.emplace_back(entry.master_dof, entry.weight);
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

std::vector<std::pair<GlobalIndex, double>> lineEntriesByVertex(
    const systems::FESystem& system,
    FieldId field,
    GlobalIndex slave,
    GlobalIndex vertex_count)
{
    std::vector<GlobalIndex> vertex_dofs;
    vertex_dofs.reserve(static_cast<std::size_t>(vertex_count));
    for (GlobalIndex vertex = 0; vertex < vertex_count; ++vertex) {
        vertex_dofs.push_back(vertexDof(system, field, vertex));
    }

    std::vector<std::pair<GlobalIndex, double>> entries;
    for (const auto& [master, weight] : lineEntries(system, slave)) {
        const auto found =
            std::find(vertex_dofs.begin(), vertex_dofs.end(), master);
        EXPECT_NE(found, vertex_dofs.end());
        if (found != vertex_dofs.end()) {
            entries.emplace_back(
                static_cast<GlobalIndex>(
                    std::distance(vertex_dofs.begin(), found)),
                weight);
        }
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

void expectEveryMasterLineFiniteAndPartitionOfUnity(
    const systems::FESystem& system)
{
    std::size_t master_lines = 0u;
    system.constraints().forEach(
        [&](const AffineConstraints::ConstraintView& line) {
            if (line.entries.empty()) {
                return;
            }
            ++master_lines;
            long double sum = 0.0L;
            long double l1 = 0.0L;
            for (const auto& entry : line.entries) {
                EXPECT_GE(entry.master_dof, 0);
                EXPECT_TRUE(std::isfinite(entry.weight));
                sum += static_cast<long double>(entry.weight);
                l1 += std::abs(static_cast<long double>(entry.weight));
            }
            const auto tolerance =
                1.0e-10L * std::max(1.0L, l1) +
                64.0L * std::numeric_limits<double>::epsilon() *
                    std::max(1.0L, l1);
            EXPECT_NEAR(static_cast<double>(sum),
                        1.0,
                        static_cast<double>(tolerance))
                << "slave " << line.slave_dof;
        });
    EXPECT_GT(master_lines, 0u);
}

} // namespace

TEST(SmallCutAggregationConstraintMPI, ConditionedSimplexDonorUsesTheSameMaterialSupportAcrossOwners)
{
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) {
        GTEST_SKIP() << "uses two owners";
    }
    constexpr auto side = geometry::CutIntegrationSide::Negative;
    std::vector<int> root_owners;
    for (const bool reverse : {false, true}) {
        std::vector<real_t> coordinates;
        std::vector<std::array<index_t, 3>> triangles;
        for (index_t row = 0; row <= 3; ++row) {
            coordinates.insert(coordinates.end(), {0, Real(row), 1, Real(row)});
            if (row < 3) {
                const auto v = 2 * row;
                triangles.push_back({v, v + 1, v + 3});
                triangles.push_back({v, v + 3, v + 2});
            }
        }
        if (reverse) {
            std::reverse(triangles.begin(), triangles.end());
        }
        std::vector<index_t> vertices;
        std::vector<offset_t> offsets{0};
        for (const auto& triangle : triangles) {
            vertices.insert(vertices.end(), triangle.begin(), triangle.end());
            offsets.push_back(vertices.size());
        }
        CellShape shape{};
        shape.family = CellFamily::Triangle;
        shape.num_corners = 3;
        shape.order = 1;
        auto mesh = std::make_shared<Mesh>(MeshComm(MPI_COMM_WORLD));
        mesh->build_from_arrays_global_and_partition(2, coordinates, offsets, vertices,
            std::vector<CellShape>(triangles.size(), shape), PartitionHint::Cells, 6,
            {{"partition_method", "block"}});
        systems::FESystem system(mesh);
        const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        const auto trace = system.addField({.name = "trace", .space = space});
        const auto phi = system.addField({.name = "phi", .space = space});
        system.addOperator("trace");
        SmallCutAggregationGuardOptions guards;
        guards.maximum_root_path_length = 2;
        system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
            trace, side, kInterfaceMarker, std::vector<int>{}, std::vector<GlobalIndex>{}, guards));
        systems::SetupOptions options;
        options.dof_options.my_rank = rank;
        options.dof_options.world_size = size;
        options.dof_options.mpi_comm = MPI_COMM_WORLD;
        options.dof_options.global_numbering = dofs::GlobalNumberingMode::OwnerContiguous;
        options.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
        options.assembly_options.ghost_policy = assembly::GhostPolicy::ReverseScatter;
        options.use_backend_row_ownership_for_assembly = true;
        system.setup(options);
        // Local vertex numbering changes with the block partition. Recover the
        // prescribed continuous field and physical slave from their positions.
        const std::array<Real, 8> prescribed{-1, -1, -1, -1, -1, 0.1, 5, 5};
        const auto& access = system.meshAccess();
        std::vector<Real> values(access.numVertices());
        std::map<GlobalIndex, std::array<Real, 3>> locations;
        GlobalIndex top = INVALID_GLOBAL_INDEX;
        for (GlobalIndex vertex = 0; vertex < access.numVertices(); ++vertex) {
            const auto x = access.getNodeCoordinates(vertex);
            locations.emplace(vertexDof(system, trace, vertex), x);
            values[vertex] = prescribed[2 * std::lround(x[1]) + std::lround(x[0])];
            if (x[0] == 0 && x[1] == 3) {
                top = vertexDof(system, trace, vertex);
            }
        }
        ASSERT_GE(top, 0);
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        publishSimplexBand(system, phi, values, lifecycle, side, kInterfaceMarker);
        ASSERT_NO_THROW(system.rebuildConstraintState());
        const auto reports = system.finalizedSmallCutAggregationProlongations();
        ASSERT_EQ(reports.size(), 1u);
        const auto& report = *reports.front();
        const auto row = std::find_if(report.rows.begin(), report.rows.end(),
                                      [top](const auto& r) { return r.slave_dof == top; });
        ASSERT_NE(row, report.rows.end());
        EXPECT_EQ(row->root_cell_gid, reverse ? 2 : 3);
        EXPECT_EQ(row->root_distance, 2u);
        const auto donor = std::find_if(report.conditioned_simplex_roots.begin(),
            report.conditioned_simplex_roots.end(), [&](const auto& c) { return c.cell_gid == row->root_cell_gid; });
        ASSERT_NE(donor, report.conditioned_simplex_roots.end());
        // lambda_min(M_active, M_cell) of the triangle without the corner cut
        // at edge ratio 1/11, by independent polygon integration.
        EXPECT_NEAR(donor->minimum_relative_mass, 0.9370351243171834, 1.0e-12);
        std::array<Real, 3> constant_and_position{};
        for (const auto& entry : row->final_entries) {
            const auto& point = locations.at(entry.master_dof);
            constant_and_position[0] += entry.weight;
            constant_and_position[1] += entry.weight * point[0];
            constant_and_position[2] += entry.weight * point[1];
        }
        EXPECT_NEAR(constant_and_position[0], 1, 1.0e-13);
        EXPECT_NEAR(constant_and_position[1], 0, 1.0e-13);
        EXPECT_NEAR(constant_and_position[2], 3, 1.0e-13);
        // Only the donor owner has this pre-existing affine row. Its veto
        // is a retryable geometry result on both sides of the partition.
        AffineConstraints existing;
        if (rank == row->root_cell_owner_rank) {
            const auto donor_dof = row->final_entries.front().master_dof;
            existing.addLine(donor_dof);
            existing.addEntry(donor_dof, top, Real{1});
        }
        SmallCutAggregationConstraint constrained_donor(
            trace, side, kInterfaceMarker, {}, {}, guards);
        bool inadmissible = false;
        try {
            constrained_donor.apply(system, existing);
        } catch (const InadmissibleGeneratedGeometry&) {
            inadmissible = true;
        } catch (const std::exception& error) {
            ADD_FAILURE() << "rank " << rank << " received a structural error: " << error.what();
        }
        EXPECT_TRUE(inadmissible) << "rank " << rank;
        root_owners.push_back(row->root_cell_owner_rank);
    }
    EXPECT_NE(root_owners[0], root_owners[1]);
#else
    GTEST_SKIP() << "requires the native mesh partitioner";
#endif
}

TEST(SmallCutAggregationConstraintMPI, CertifiedCutRootsOfAnActiveColumnDoNotDependOnThePartition)
{
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) {
        GTEST_SKIP() << "compares two block partitions of two ranks";
    }
    // A one-cell-wide active column over a full base below an inactive top:
    // above y = 1 the x = 1 vertices lie 3/7 on the inactive side, so no
    // cell above the base is full and the top candidates need certified cut
    // roots (relative mass 0.5507) within the two-link guard.
    constexpr auto side = geometry::CutIntegrationSide::Negative;
    constexpr int rows = 6;
    using Row = std::pair<std::array<Real, 2>, std::vector<std::pair<std::array<Real, 2>, Real>>>;
    std::vector<std::vector<Row>> partitions;
    for (const bool reverse : {false, true}) {
        for (const Real extrapolation_limit : {Real{4}, Real{0.05}}) {
            std::vector<real_t> coordinates;
            std::vector<std::array<index_t, 3>> triangles;
            for (index_t row = 0; row <= rows; ++row) {
                coordinates.insert(coordinates.end(), {0, Real(row), 1, Real(row)});
                if (row < rows) {
                    const auto v = 2 * row;
                    triangles.push_back({v, v + 1, v + 3});
                    triangles.push_back({v, v + 3, v + 2});
                }
            }
            if (reverse) {
                std::reverse(triangles.begin(), triangles.end());
            }
            std::vector<index_t> vertices;
            std::vector<offset_t> offsets{0};
            for (const auto& triangle : triangles) {
                vertices.insert(vertices.end(), triangle.begin(), triangle.end());
                offsets.push_back(vertices.size());
            }
            CellShape shape{};
            shape.family = CellFamily::Triangle;
            shape.num_corners = 3;
            shape.order = 1;
            auto mesh = std::make_shared<Mesh>(MeshComm(MPI_COMM_WORLD));
            mesh->build_from_arrays_global_and_partition(2, coordinates, offsets, vertices,
                std::vector<CellShape>(triangles.size(), shape), PartitionHint::Cells, 6,
                {{"partition_method", "block"}});
            systems::FESystem system(mesh);
            const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
            const auto trace = system.addField({.name = "trace", .space = space});
            const auto phi = system.addField({.name = "phi", .space = space});
            system.addOperator("trace");
            SmallCutAggregationGuardOptions guards;
            guards.maximum_root_path_length = 2;
            guards.maximum_reference_extrapolation_distance = extrapolation_limit;
            system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
                trace, side, kInterfaceMarker, std::vector<int>{}, std::vector<GlobalIndex>{}, guards));
            systems::SetupOptions options;
            options.dof_options.my_rank = rank;
            options.dof_options.world_size = size;
            options.dof_options.mpi_comm = MPI_COMM_WORLD;
            options.dof_options.global_numbering = dofs::GlobalNumberingMode::OwnerContiguous;
            options.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
            options.assembly_options.ghost_policy = assembly::GhostPolicy::ReverseScatter;
            options.use_backend_row_ownership_for_assembly = true;
            system.setup(options);
            const auto& access = system.meshAccess();
            std::vector<Real> values(access.numVertices());
            std::map<GlobalIndex, std::array<Real, 2>> locations;
            for (GlobalIndex vertex = 0; vertex < access.numVertices(); ++vertex) {
                const auto x = access.getNodeCoordinates(vertex);
                locations.emplace(vertexDof(system, trace, vertex), std::array<Real, 2>{x[0], x[1]});
                values[vertex] = x[1] == rows ? Real{1}
                                              : (x[1] <= 1 ? Real{-1} : (x[0] == 0 ? Real{-1} : Real{3} / Real{7}));
            }
            level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
            publishSimplexBand(system, phi, values, lifecycle, side, kInterfaceMarker);
            if (extrapolation_limit < 1) {
                // Every proposal leaves the extrapolation guard: inadmissible
                // geometry on both ranks, not a structural failure.
                bool inadmissible = false;
                try {
                    system.rebuildConstraintState();
                } catch (const InadmissibleGeneratedGeometry&) {
                    inadmissible = true;
                } catch (const std::exception& error) {
                    ADD_FAILURE() << "rank " << rank << " received a structural error: " << error.what();
                }
                EXPECT_TRUE(inadmissible) << "rank " << rank;
                continue;
            }
            ASSERT_NO_THROW(system.rebuildConstraintState());
            const auto reports = system.finalizedSmallCutAggregationProlongations();
            ASSERT_EQ(reports.size(), 1u);
            const auto& report = *reports.front();
            EXPECT_FALSE(report.conditioned_simplex_roots.empty());
            for (const auto& root : report.conditioned_simplex_roots) {
                EXPECT_NEAR(root.minimum_relative_mass, 0.55072260556401942, 1.0e-12);
            }
            // Rows in physical terms: slave position, master positions and
            // weights, gathered from both ranks and sorted.
            std::vector<double> words;
            for (const auto& row : report.rows) {
                if (row.final_kind != SmallCutAggregationFinalRowKind::MasterBearing) {
                    continue;
                }
                const auto slave = locations.find(row.slave_dof);
                if (slave == locations.end()) {
                    continue;
                }
                words.insert(words.end(), {slave->second[0], slave->second[1],
                                           static_cast<double>(row.final_entries.size())});
                for (const auto& entry : row.final_entries) {
                    const auto master = locations.find(entry.master_dof);
                    ASSERT_NE(master, locations.end());
                    words.insert(words.end(), {master->second[0], master->second[1], entry.weight});
                }
            }
            int local_count = static_cast<int>(words.size());
            std::vector<int> counts(size);
            MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
            std::vector<int> displacements(size, 0);
            for (int r = 1; r < size; ++r) {
                displacements[r] = displacements[r - 1] + counts[r - 1];
            }
            std::vector<double> all(displacements.back() + counts.back());
            MPI_Allgatherv(words.data(), local_count, MPI_DOUBLE, all.data(), counts.data(), displacements.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
            std::vector<Row> parsed;
            for (std::size_t i = 0; i < all.size();) {
                Row row{{all[i], all[i + 1]}, {}};
                const auto entries = static_cast<std::size_t>(all[i + 2]);
                i += 3;
                for (std::size_t e = 0; e < entries; ++e, i += 3) {
                    row.second.push_back({{all[i], all[i + 1]}, all[i + 2]});
                }
                std::sort(row.second.begin(), row.second.end());
                parsed.push_back(std::move(row));
            }
            std::sort(parsed.begin(), parsed.end());
            parsed.erase(std::unique(parsed.begin(), parsed.end()), parsed.end());
            EXPECT_FALSE(parsed.empty());
            partitions.push_back(std::move(parsed));
        }
    }
    ASSERT_EQ(partitions.size(), 2u);
    ASSERT_EQ(partitions[0].size(), partitions[1].size());
    for (std::size_t i = 0; i < partitions[0].size(); ++i) {
        EXPECT_EQ(partitions[0][i].first, partitions[1][i].first);
        ASSERT_EQ(partitions[0][i].second.size(), partitions[1][i].second.size());
        for (std::size_t e = 0; e < partitions[0][i].second.size(); ++e) {
            EXPECT_EQ(partitions[0][i].second[e].first, partitions[1][i].second[e].first);
            EXPECT_NEAR(partitions[0][i].second[e].second, partitions[1][i].second[e].second, 1.0e-13);
        }
    }
#else
    GTEST_SKIP() << "requires the native mesh partitioner";
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     MissingGlobalCellIdsFailsCollectivelyBeforeRootSelection)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank,
        /*full_view=*/true,
        /*expose_left_wall=*/false,
        /*rank_one_empty=*/false,
        /*all_cells_owned_by_rank_zero=*/false,
        /*global_entity_ids_available=*/rank == 0);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    system.setCutIntegrationContext(
        cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}}));
    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    EXPECT_TRUE(rebuild_outcome.allThrew());
    EXPECT_TRUE(anyMessageContains(
        MPI_COMM_WORLD,
        rebuild_outcome,
        "missing_distributed_global_cell_ids"));
    EXPECT_EQ(system.constraints().numConstraints(), 0u);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     FullOverlapOwnerNonCandidateImportsCanonicalGhostRoot)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/false);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    // Rank 0 owns the two left slave vertices but has no local cut
    // declaration for them. Rank 1 sees the cut and computes the root line.
    system.setCutIntegrationContext(
        rank == 0
            ? cutContext({{1, Real{1}, true}})
            : cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}}));
    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    ASSERT_TRUE(rebuild_outcome.allSucceeded())
        << rebuild_outcome.local_message;

    // Perform communicator checks before any rank-local fatal assertion so
    // every rank reaches the same reductions even when a local expectation
    // fails.
    std::vector<std::shared_ptr<
        const SmallCutAggregationProlongationReport>>
        prolongations;
    const auto report_fetch = invokeCollectively(
        MPI_COMM_WORLD,
        [&] {
            prolongations =
                system
                    .finalizedSmallCutAggregationProlongations();
        });
    ASSERT_TRUE(report_fetch.allSucceeded())
        << report_fetch.local_message;
    const auto* prolongation =
        prolongations.size() == 1u && prolongations.front()
            ? prolongations.front().get()
            : nullptr;
    const std::array<std::uint64_t, 4> local_shape{{
        static_cast<std::uint64_t>(prolongations.size()),
        prolongation != nullptr
            ? static_cast<std::uint64_t>(prolongation->rows.size())
            : 0u,
        prolongation != nullptr
            ? static_cast<std::uint64_t>(
                  prolongation->active_cells.size())
            : 0u,
        prolongation != nullptr
            ? static_cast<std::uint64_t>(prolongation->patches.size())
            : 0u,
    }};
    std::array<std::uint64_t, 4> minimum_shape{};
    std::array<std::uint64_t, 4> maximum_shape{};
    MPI_Allreduce(local_shape.data(),
                  minimum_shape.data(),
                  static_cast<int>(local_shape.size()),
                  MPI_UINT64_T,
                  MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(local_shape.data(),
                  maximum_shape.data(),
                  static_cast<int>(local_shape.size()),
                  MPI_UINT64_T,
                  MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_EQ(minimum_shape, maximum_shape);
    EXPECT_EQ(maximum_shape,
              (std::array<std::uint64_t, 4>{{1u, 2u, 2u, 1u}}));

    const std::uint64_t local_digest =
        prolongation != nullptr
            ? prolongation->canonical_content_digest
            : 0u;
    std::uint64_t minimum_digest = 0u;
    std::uint64_t maximum_digest = 0u;
    MPI_Allreduce(&local_digest,
                  &minimum_digest,
                  1,
                  MPI_UINT64_T,
                  MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&local_digest,
                  &maximum_digest,
                  1,
                  MPI_UINT64_T,
                  MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_NE(local_digest, 0u);
    EXPECT_EQ(minimum_digest, maximum_digest);

    const auto bottom_slave = vertexDof(system, pressure, 0);
    const auto top_slave = vertexDof(system, pressure, 1);
    ASSERT_TRUE(system.dofHandler().getPartition().isOwned(bottom_slave) ==
                (rank == 0));
    EXPECT_TRUE(system.constraints().isConstrained(bottom_slave));
    EXPECT_TRUE(system.constraints().isConstrained(top_slave));

    const auto bottom_interface = vertexDof(system, pressure, 2);
    const auto bottom_far = vertexDof(system, pressure, 4);
    const auto top_interface = vertexDof(system, pressure, 3);
    const auto top_far = vertexDof(system, pressure, 5);
    EXPECT_EQ(lineEntries(system, bottom_slave),
              (std::vector<std::pair<GlobalIndex, double>>{
                  {bottom_interface, 2.0}, {bottom_far, -1.0}}));
    EXPECT_EQ(lineEntries(system, top_slave),
              (std::vector<std::pair<GlobalIndex, double>>{
                  {top_interface, 2.0}, {top_far, -1.0}}));
    expectEveryMasterLineFiniteAndPartitionOfUnity(system);

    const auto reports =
        system.completedSmallCutAggregationRefreshReports();
    ASSERT_EQ(reports.size(), 1u);
    const auto& report = reports.front();
    EXPECT_EQ(report.field, pressure);
    EXPECT_EQ(report.interface_marker, kInterfaceMarker);
    EXPECT_EQ(
        report.active_side,
        geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(report.summary.canonical_candidate_vertices, 2u);
    EXPECT_EQ(report.summary.canonical_rooted_candidate_vertices, 2u);
    EXPECT_EQ(report.summary.canonical_rootless_candidate_vertices, 0u);
    EXPECT_EQ(report.summary.canonical_owned_aggregate_dofs, 2u);
    EXPECT_EQ(report.summary.canonical_owned_pinned_dofs, 0u);
    EXPECT_EQ(report.summary.canonical_strong_suppressed_dofs, 0u);
    EXPECT_EQ(report.summary.canonical_active_feature_count, 1u);
    EXPECT_EQ(report.summary.canonical_rooted_active_feature_count, 1u);
    EXPECT_EQ(report.summary.canonical_rootless_active_feature_count, 0u);
    EXPECT_DOUBLE_EQ(
        report.summary.canonical_rootless_active_physical_volume, 0.0);
    ASSERT_EQ(report.canonical_active_features.size(), 1u);
    const auto& feature = report.canonical_active_features.front();
    EXPECT_EQ(feature.stable_feature_id, 0);
    EXPECT_EQ(
        feature.canonical_cell_gid_digest,
        590682968308805178ull);
    EXPECT_EQ(
        feature.disposition,
        SmallCutAggregationActiveFeatureDisposition::Rooted);
    EXPECT_EQ(feature.canonical_cell_count, 2u);
    EXPECT_EQ(feature.canonical_full_active_cell_count, 1u);
    EXPECT_EQ(feature.canonical_cut_cell_count, 1u);
    EXPECT_DOUBLE_EQ(
        feature.canonical_retained_physical_volume, 1.25);

    ASSERT_EQ(prolongations.size(), 1u);
    ASSERT_NE(prolongations.front(), nullptr);
    const auto& finalized = *prolongations.front();
    EXPECT_EQ(finalized.field, pressure);
    EXPECT_TRUE(finalized.trace_bound_eligible);
    EXPECT_EQ(finalized.revision.local_rank, rank);
    EXPECT_EQ(finalized.revision.communicator_size, world_size);

    const auto expect_rooted_row =
        [&](GlobalIndex slave,
            const std::vector<std::pair<GlobalIndex, double>>&
                expected_entries) {
            const auto row = std::find_if(
                finalized.rows.begin(),
                finalized.rows.end(),
                [slave](const auto& candidate) {
                    return candidate.slave_dof == slave;
                });
            ASSERT_NE(row, finalized.rows.end());
            EXPECT_EQ(row->candidate_dof, slave);
            EXPECT_EQ(row->component, 0u);
            EXPECT_EQ(row->slave_owner_rank, 0);
            EXPECT_EQ(
                row->provisional_kind,
                SmallCutAggregationProvisionalRowKind::RootedExtension);
            EXPECT_EQ(row->final_kind,
                      SmallCutAggregationFinalRowKind::MasterBearing);
            EXPECT_FALSE(row->preconstrained_at_apply);
            EXPECT_EQ(row->root_cell_gid, 1);
            EXPECT_EQ(row->root_cell_owner_rank, 1);
            EXPECT_EQ(row->root_provider_rank, 0);
            EXPECT_EQ(row->root_distance, 1u);
            EXPECT_DOUBLE_EQ(row->final_inhomogeneity, 0.0);
            ASSERT_EQ(row->provisional_entries.size(),
                      expected_entries.size());
            ASSERT_EQ(row->final_entries.size(),
                      expected_entries.size());
            for (std::size_t i = 0u; i < expected_entries.size(); ++i) {
                EXPECT_EQ(row->provisional_entries[i].master_dof,
                          expected_entries[i].first);
                EXPECT_DOUBLE_EQ(row->provisional_entries[i].weight,
                                 expected_entries[i].second);
                EXPECT_EQ(row->final_entries[i].master_dof,
                          expected_entries[i].first);
                EXPECT_DOUBLE_EQ(row->final_entries[i].weight,
                                 expected_entries[i].second);
            }
        };
    expect_rooted_row(
        bottom_slave,
        {{bottom_interface, 2.0}, {bottom_far, -1.0}});
    expect_rooted_row(
        top_slave,
        {{top_interface, 2.0}, {top_far, -1.0}});

    ASSERT_EQ(finalized.active_cells.size(), 2u);
    const auto& cut_cell = finalized.active_cells[0];
    EXPECT_EQ(cut_cell.cell_gid, 0);
    EXPECT_EQ(cut_cell.owner_rank, 0);
    EXPECT_EQ(cut_cell.retained_measure_provider_rank, 1);
    EXPECT_EQ(cut_cell.kind, SmallCutAggregationActiveCellKind::Cut);
    EXPECT_EQ(cut_cell.active_feature_id, 0);
    EXPECT_DOUBLE_EQ(cut_cell.retained_physical_volume, 0.25);
    EXPECT_EQ(cut_cell.retained_rule_stable_ids.size(), 1u);
    auto expected_cut_dofs = std::vector<GlobalIndex>{
        bottom_slave, top_slave, bottom_interface, top_interface};
    std::sort(expected_cut_dofs.begin(), expected_cut_dofs.end());
    EXPECT_EQ(cut_cell.field_dofs, expected_cut_dofs);
    EXPECT_EQ(cut_cell.active_face_neighbor_cell_gids,
              (std::vector<GlobalIndex>{1}));

    // The retained-measure provider is the owner when the owner declared
    // the cell (rank 1 for the root cell), else the lowest declaring rank
    // (rank 1 for the cut cell, whose owner rank 0 has no rule for it).
    const auto& root_cell = finalized.active_cells[1];
    EXPECT_EQ(root_cell.cell_gid, 1);
    EXPECT_EQ(root_cell.owner_rank, 1);
    EXPECT_EQ(root_cell.retained_measure_provider_rank, 1);
    EXPECT_EQ(root_cell.kind,
              SmallCutAggregationActiveCellKind::FullActive);
    EXPECT_EQ(root_cell.active_feature_id, 0);
    EXPECT_DOUBLE_EQ(root_cell.retained_physical_volume, 1.0);
    EXPECT_EQ(root_cell.retained_rule_stable_ids.size(), 1u);
    auto expected_root_dofs = std::vector<GlobalIndex>{
        bottom_interface, top_interface, bottom_far, top_far};
    std::sort(expected_root_dofs.begin(), expected_root_dofs.end());
    EXPECT_EQ(root_cell.field_dofs, expected_root_dofs);
    EXPECT_EQ(root_cell.active_face_neighbor_cell_gids,
              (std::vector<GlobalIndex>{0}));

    ASSERT_EQ(finalized.patches.size(), 1u);
    const auto& patch = finalized.patches.front();
    EXPECT_EQ(patch.kind, SmallCutAggregationPatchKind::Rooted);
    EXPECT_EQ(patch.root_cell_gid, 1);
    EXPECT_EQ(patch.root_cell_owner_rank, 1);
    EXPECT_EQ(patch.active_feature_ids,
              (std::vector<GlobalIndex>{0}));
    EXPECT_EQ(patch.member_cell_gids,
              (std::vector<GlobalIndex>{0, 1}));
    EXPECT_EQ(patch.support_cell_gids,
              (std::vector<GlobalIndex>{0, 1}));
    auto expected_slaves =
        std::vector<GlobalIndex>{bottom_slave, top_slave};
    std::sort(expected_slaves.begin(), expected_slaves.end());
    EXPECT_EQ(patch.slave_dofs, expected_slaves);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     RootlessFeatureTelemetryDoesNotSumReplicatedProviders)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/false);
    auto space = std::make_shared<spaces::H1Space>(
        ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{
            .name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<SmallCutAggregationConstraint>(
            pressure,
            geometry::CutIntegrationSide::Negative,
            kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.setup(
                setupOptions(rank, world_size), inputs);
        });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    // Both ranks provide the same two-cell retained measure, and neither
    // cell is wholly active: every active DOF would be pinned, so the
    // refresh is refused on every rank.  The refusal counts the canonical
    // feature ledger, which connects the cells across their ownership
    // boundary and retains each once instead of reducing replicated
    // provider values as independent physical volume.
    system.setCutIntegrationContext(cutContext({
        {0, Real{0.25}, false},
        {1, Real{0.5}, false},
    }));
    const auto rebuild_outcome =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.rebuildConstraintState();
        });
    EXPECT_TRUE(rebuild_outcome.allThrew());
    EXPECT_NE(rebuild_outcome.local_message.find(
                  "diagnostic=aggregation_slaves_every_active_dof field='p' active_dofs=6 "
                  "active_features=1 rooted_active_features=0 rootless_active_volume=0.75"),
              std::string::npos)
        << rebuild_outcome.local_message;
    EXPECT_TRUE(system.completedSmallCutAggregationRefreshReports().empty());
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     CanonicalRootFailsClosedWhenSlaveRankLacksMaster)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    ScopedEnvVar baseline_allow(
        "SVMP_AGGREGATION_ALLOW_UNAGGREGATED", "0");
    const bool full_view = rank == 1;
    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, full_view, /*expose_left_wall=*/false);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override =
        full_view ? fullTopology() : leftCellOnlyTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    system.setCutIntegrationContext(
        full_view
            ? cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}})
            : cutContext({{0, Real{0.25}, false}}));

    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    EXPECT_TRUE(rebuild_outcome.allThrew());
    EXPECT_TRUE(anyMessageContains(
        MPI_COMM_WORLD,
        rebuild_outcome,
        "incomplete_distributed_aggregation_halo"));
    EXPECT_TRUE(anyMessageContains(
        MPI_COMM_WORLD, rebuild_outcome, "canonical_master_not_relevant"));
    EXPECT_EQ(system.constraints().numConstraints(), 0u);

    {
        ScopedEnvVar allow_unaggregated(
            "SVMP_AGGREGATION_ALLOW_UNAGGREGATED", "1");
        const auto fail_open = invokeCollectively(
            MPI_COMM_WORLD, [&] {
                system.rebuildConstraintState();
            });
        ASSERT_TRUE(fail_open.allSucceeded())
            << fail_open.local_message;

        const auto reports =
            system.finalizedSmallCutAggregationProlongations();
        ASSERT_EQ(reports.size(), 1u);
        ASSERT_NE(reports.front(), nullptr);
        const auto& report = *reports.front();
        EXPECT_TRUE(report.allow_unaggregated);
        EXPECT_FALSE(report.trace_bound_eligible);
        ASSERT_EQ(report.rows.size(), 2u);
        for (const auto& row : report.rows) {
            EXPECT_EQ(
                row.provisional_kind,
                SmallCutAggregationProvisionalRowKind::
                    UnaggregatedFreeIdentity);
            EXPECT_EQ(row.final_kind,
                      SmallCutAggregationFinalRowKind::Identity);
            EXPECT_FALSE(row.preconstrained_at_apply);
            EXPECT_EQ(row.candidate_dof, row.slave_dof);
            EXPECT_EQ(row.slave_owner_rank, 0);
            EXPECT_EQ(row.root_cell_gid, INVALID_GLOBAL_INDEX);
            ASSERT_EQ(row.final_entries.size(), 1u);
            EXPECT_EQ(row.final_entries.front().master_dof,
                      row.slave_dof);
            EXPECT_DOUBLE_EQ(
                row.final_entries.front().weight, 1.0);
            EXPECT_DOUBLE_EQ(row.final_inhomogeneity, 0.0);
        }

        ASSERT_EQ(report.patches.size(), 1u);
        const auto& patch = report.patches.front();
        EXPECT_EQ(
            patch.kind,
            SmallCutAggregationPatchKind::SupportedCut);
        EXPECT_EQ(patch.active_feature_ids,
                  (std::vector<GlobalIndex>{0}));
        EXPECT_EQ(patch.member_cell_gids,
                  (std::vector<GlobalIndex>{0}));
        EXPECT_EQ(patch.support_cell_gids,
                  (std::vector<GlobalIndex>{0, 1}));
        EXPECT_TRUE(patch.slave_dofs.empty());
    }
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     BoundaryExclusionOnOwnerSuppressesGhostProposalGlobally)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/rank == 0);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<VertexDirichletConstraint>(
        pressure,
        std::vector<VertexDirichletValue>{{.vertex_id = 0,
                                           .value = Real{5}}},
        VertexIdMode::LocalVertexId));
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure,
        geometry::CutIntegrationSide::Negative,
        kInterfaceMarker,
        std::vector<int>{kWallMarker}));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    system.setCutIntegrationContext(
        cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}}));
    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    ASSERT_TRUE(rebuild_outcome.allSucceeded())
        << rebuild_outcome.local_message;

    const auto strong_dof = vertexDof(system, pressure, 0);
    const auto strong_line = system.constraints().getConstraint(strong_dof);
    ASSERT_TRUE(strong_line.has_value());
    EXPECT_TRUE(strong_line->isDirichlet());
    EXPECT_NEAR(strong_line->inhomogeneity, 5.0, 1.0e-15);
    EXPECT_FALSE(system.constraints().isConstrained(
        vertexDof(system, pressure, 1)));
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     PreexistingFixedRowRemainsEligibleAndOutsidePatchSlaves)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    ScopedEnvVar baseline_allow(
        "SVMP_AGGREGATION_ALLOW_UNAGGREGATED", "0");
    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/false);
    auto space =
        std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{
            .name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<VertexDirichletConstraint>(
            pressure,
            std::vector<VertexDirichletValue>{
                {.vertex_id = 0, .value = Real{5}}},
            VertexIdMode::LocalVertexId));
    system.addSystemConstraint(
        std::make_unique<SmallCutAggregationConstraint>(
            pressure,
            geometry::CutIntegrationSide::Negative,
            kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.setup(
                setupOptions(rank, world_size), inputs);
        });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    system.setCutIntegrationContext(
        cutContext(
            {{0, Real{0.25}, false}, {1, Real{1}, true}}));
    const auto rebuild_outcome =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.rebuildConstraintState();
        });
    ASSERT_TRUE(rebuild_outcome.allSucceeded())
        << rebuild_outcome.local_message;

    const auto fixed_dof = vertexDof(system, pressure, 0);
    const auto aggregate_dof = vertexDof(system, pressure, 1);
    const auto reports =
        system.finalizedSmallCutAggregationProlongations();
    ASSERT_EQ(reports.size(), 1u);
    ASSERT_NE(reports.front(), nullptr);
    const auto& report = *reports.front();
    EXPECT_TRUE(report.trace_bound_eligible);
    ASSERT_EQ(report.rows.size(), 2u);

    const auto fixed_row = std::find_if(
        report.rows.begin(),
        report.rows.end(),
        [fixed_dof](const auto& row) {
            return row.slave_dof == fixed_dof;
        });
    ASSERT_NE(fixed_row, report.rows.end());
    EXPECT_EQ(
        fixed_row->provisional_kind,
        SmallCutAggregationProvisionalRowKind::
            PreexistingConstraint);
    EXPECT_EQ(fixed_row->final_kind,
              SmallCutAggregationFinalRowKind::FixedValue);
    EXPECT_TRUE(fixed_row->preconstrained_at_apply);
    EXPECT_EQ(fixed_row->slave_owner_rank, 0);
    EXPECT_TRUE(fixed_row->final_entries.empty());
    EXPECT_DOUBLE_EQ(fixed_row->final_inhomogeneity, 5.0);

    const auto aggregate_row = std::find_if(
        report.rows.begin(),
        report.rows.end(),
        [aggregate_dof](const auto& row) {
            return row.slave_dof == aggregate_dof;
        });
    ASSERT_NE(aggregate_row, report.rows.end());
    EXPECT_EQ(
        aggregate_row->provisional_kind,
        SmallCutAggregationProvisionalRowKind::RootedExtension);
    EXPECT_EQ(aggregate_row->final_kind,
              SmallCutAggregationFinalRowKind::MasterBearing);
    EXPECT_FALSE(aggregate_row->preconstrained_at_apply);
    EXPECT_EQ(aggregate_row->root_cell_gid, 1);

    ASSERT_EQ(report.patches.size(), 1u);
    const auto& patch = report.patches.front();
    EXPECT_EQ(patch.kind, SmallCutAggregationPatchKind::Rooted);
    EXPECT_EQ(patch.root_cell_gid, 1);
    EXPECT_EQ(patch.active_feature_ids,
              (std::vector<GlobalIndex>{0}));
    EXPECT_EQ(patch.member_cell_gids,
              (std::vector<GlobalIndex>{0, 1}));
    EXPECT_EQ(patch.support_cell_gids,
              (std::vector<GlobalIndex>{0, 1}));
    EXPECT_EQ(patch.slave_dofs,
              (std::vector<GlobalIndex>{aggregate_dof}));
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     UnavailableLowerKeyRootIsRefusedAsAShallowHalo)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<FiveQuadAggregationMeshAccess>(rank);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fiveQuadTopology(rank);
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    system.setCutIntegrationContext(
        rank == 0
            ? cutContext({{0, Real{1}, true},
                          {1, Real{0.25}, false},
                          {2, Real{0.25}, false},
                          {3, Real{0.25}, false},
                          {4, Real{1}, true}})
            : cutContext({{1, Real{0.25}, false},
                          {2, Real{0.25}, false},
                          {3, Real{1}, true}},
                         /*physical_cell_gid_offset=*/1));
    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });

    // The two x=2 vertices touch only cut cells. Rank 0 can see both full
    // roots and prefers the lower-key x=[0,1] cell at distance one, but rank
    // 1 does not carry its x=0 master. Taking rank 0's farther x=[4,5]
    // proposal instead would make the lines depend on the partition (one
    // rank sees the preferred root), so every rank refuses the overlap and
    // names the <Ghost_layers> that shows the preferred root.
    EXPECT_TRUE(rebuild_outcome.allThrew());
    EXPECT_NE(rebuild_outcome.local_message.find(
                  "diagnostic=incomplete_distributed_aggregation_halo field='p' "
                  "halo_limited_root_choices=2 row_coupled_slaves_beyond_halo=0"),
              std::string::npos)
        << rebuild_outcome.local_message;
    EXPECT_NE(rebuild_outcome.local_message.find("Set <Ghost_layers> to at least"), std::string::npos)
        << rebuild_outcome.local_message;
    EXPECT_EQ(system.constraints().numConstraints(), 0u);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     MismatchedCallbackTypesFailDuringCollectivePreflight)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh =
        std::make_shared<FiveQuadAggregationMeshAccess>(rank);
    auto space =
        std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    system.addField(
        systems::FieldSpec{
            .name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    if (rank == 0) {
        system.addSystemConstraint(
            std::make_unique<TaggedNoOpSystemConstraint<0>>());
    } else {
        system.addSystemConstraint(
            std::make_unique<TaggedNoOpSystemConstraint<1>>());
    }

    systems::SetupInputs inputs;
    inputs.topology_override = fiveQuadTopology(rank);
    const auto failed =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.setup(
                setupOptions(rank, world_size), inputs);
        });
    ASSERT_TRUE(failed.allThrew())
        << failed.local_message;
    EXPECT_NE(
        failed.local_message.find(
            "diagnostic=distributed_constraint_callback_shape_mismatch"),
        std::string::npos);
    EXPECT_NE(
        failed.local_message.find(
            "phase='setup_constraint_callback_preflight'"),
        std::string::npos);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     RankZeroPrivateApplyFailureOnRebuildIsCoordinated)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh =
        std::make_shared<FiveQuadAggregationMeshAccess>(rank);
    auto space =
        std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    system.addField(
        systems::FieldSpec{
            .name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<RankZeroPrivateApplyFailureOnRebuild>(
            rank));

    systems::SetupInputs inputs;
    inputs.topology_override = fiveQuadTopology(rank);
    const auto setup_outcome =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.setup(
                setupOptions(rank, world_size), inputs);
        });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    const auto failed =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.rebuildConstraintState();
        });
    ASSERT_TRUE(failed.allThrew())
        << failed.local_message;
    if (rank == 0) {
        EXPECT_NE(
            failed.local_message.find(
                "rank-zero private apply failure on rebuild"),
            std::string::npos);
        EXPECT_EQ(
            failed.local_message.find(
                "diagnostic=distributed_constraint_phase_failure"),
            std::string::npos);
    } else {
        EXPECT_NE(
            failed.local_message.find(
                "diagnostic=distributed_constraint_phase_failure"),
            std::string::npos);
        EXPECT_NE(
            failed.local_message.find(
                "phase='rebuild_system_constraint_apply'"),
            std::string::npos);
        EXPECT_EQ(
            failed.local_message.find(
                "rank-zero private apply failure on rebuild"),
            std::string::npos);
    }
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     RankPrivateCloseFailureIsCoordinatedBeforeReportPublication)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh =
        std::make_shared<FiveQuadAggregationMeshAccess>(rank);
    auto space =
        std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{
            .name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<RankZeroPrivateCycleOnRebuild>(
            pressure, rank));

    systems::SetupInputs inputs;
    inputs.topology_override = fiveQuadTopology(rank);
    const auto setup_outcome =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.setup(
                setupOptions(rank, world_size), inputs);
        });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    // Rank 0 alone sees the x=0 vertices. The rebuilding-only constraint
    // creates a cycle on those private DOFs, so parallel synchronization
    // cannot copy the cycle to rank 1. Closing therefore fails locally on
    // rank 0 and must be coordinated before rank 1 reaches report
    // publication or any subsequent collective.
    const auto failed =
        invokeCollectively(MPI_COMM_WORLD, [&] {
            system.rebuildConstraintState();
        });
    EXPECT_TRUE(failed.allThrew());
    EXPECT_TRUE(anyMessageContains(
        MPI_COMM_WORLD, failed, "Constraint cycle detected"));
    if (rank == 0) {
        EXPECT_NE(failed.local_message.find("Constraint cycle detected"),
                  std::string::npos);
    } else {
        EXPECT_NE(
            failed.local_message.find(
                "diagnostic=distributed_constraint_phase_failure"),
            std::string::npos);
        EXPECT_NE(
            failed.local_message.find(
                "phase='rebuild_constraint_close'"),
            std::string::npos);
    }
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     ReportsAreBuiltOnRequestOnceAndCoordinateBuildFailures)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }
    EXPECT_TRUE(smallCutAggregationLazyReportVerificationForTesting());

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/false);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    system.setCutIntegrationContext(
        rank == 0
            ? cutContext({{1, Real{1}, true}})
            : cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}}));

    using Reports = std::vector<
        std::shared_ptr<const SmallCutAggregationProlongationReport>>;
    const auto rebuild = [&] {
        return invokeCollectively(
            MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    };
    const auto request = [&](Reports& reports) {
        return invokeCollectively(MPI_COMM_WORLD, [&] {
            reports = system.finalizedSmallCutAggregationProlongations();
        });
    };

    const auto first_rebuild = rebuild();
    ASSERT_TRUE(first_rebuild.allSucceeded())
        << first_rebuild.local_message;
    // The first request builds the report (and the verification aid checks
    // it against the report built at the closure); a second request
    // returns the same object, stamped with the closure's revisions.
    Reports first;
    Reports second;
    const auto first_request = request(first);
    const auto second_request = request(second);
    ASSERT_TRUE(first_request.allSucceeded())
        << first_request.local_message;
    ASSERT_TRUE(second_request.allSucceeded())
        << second_request.local_message;
    ASSERT_EQ(first.size(), 1u);
    ASSERT_EQ(second.size(), 1u);
    ASSERT_TRUE(first.front() != nullptr);
    EXPECT_EQ(first.front().get(), second.front().get());
    EXPECT_TRUE(first.front()->revision.constraint ==
                system.constraintRevisionSnapshot());
    EXPECT_EQ(first.front()->revision.affine_constraint_layout_revision,
              system.constraints().constraintLayoutRevision());
    EXPECT_NE(first.front()->canonical_content_digest, 0u);

    // A failure on one rank while a report is built fails the request on
    // every rank and leaves the closure usable for a later request.
    const auto second_rebuild = rebuild();
    ASSERT_TRUE(second_rebuild.allSucceeded())
        << second_rebuild.local_message;
    injectSmallCutAggregationReportBuildFailureForTesting(
        rank == 0 ? 0 : -1);
    Reports failed_reports;
    const auto failed = request(failed_reports);
    injectSmallCutAggregationReportBuildFailureForTesting(-1);
    EXPECT_TRUE(failed.allThrew()) << failed.local_message;
    EXPECT_TRUE(anyMessageContains(
        MPI_COMM_WORLD,
        failed,
        "injected prolongation report build failure"));
    Reports recovered;
    const auto recovered_request = request(recovered);
    ASSERT_TRUE(recovered_request.allSucceeded())
        << recovered_request.local_message;
    ASSERT_EQ(recovered.size(), 1u);
    ASSERT_TRUE(recovered.front() != nullptr);
    EXPECT_NE(recovered.front().get(), first.front().get());
    EXPECT_EQ(recovered.front()->canonical_content_digest,
              first.front()->canonical_content_digest);
    EXPECT_TRUE(recovered.front()->revision.constraint ==
                system.constraintRevisionSnapshot());
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     ConflictingPositiveCellClassFactsFailCollectivelyAndRecover)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/false);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    // Cell 0 is positively declared cut on rank 0 but inactive-full (flags=0)
    // on rank 1. Absence would be legal for an owner-filtered context; two
    // different declarations for the same stable cell key are not.
    system.setCutIntegrationContext(
        rank == 0
            ? cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}})
            : cutContext({
                  {0,
                   Real{1},
                   true,
                   geometry::CutIntegrationSide::Positive},
                  {1, Real{1}, true}}));
    const auto failed = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    EXPECT_TRUE(failed.allThrew());
    EXPECT_TRUE(anyMessageContains(
        MPI_COMM_WORLD,
        failed,
        "inconsistent_distributed_cell_classification"));
    EXPECT_EQ(system.constraints().numConstraints(), 0u);

    // The failed transaction must leave no partial aggregation line and must
    // not poison a subsequent valid rebuild on the same constraint instance.
    system.setCutIntegrationContext(
        cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}}));
    const auto recovered = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    ASSERT_TRUE(recovered.allSucceeded()) << recovered.local_message;
    expectEveryMasterLineFiniteAndPartitionOfUnity(system);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     RuntimeEnvironmentMismatchAndMalformedValuesFailThenRecover)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    ScopedEnvVar baseline_slave("SVMP_AGGREGATION_SLAVE_ALL_CUT", "0");
    ScopedEnvVar baseline_linear("SVMP_AGGREGATION_LINEAR_EXTENSION", "0");
    ScopedEnvVar baseline_allow("SVMP_AGGREGATION_ALLOW_UNAGGREGATED", "0");
    const auto unlimited_lines =
        std::to_string(std::numeric_limits<std::size_t>::max());
    ScopedEnvVar baseline_max("SVMP_AGGREGATION_MAX_LINES",
                              unlimited_lines.c_str());

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank, /*full_view=*/true, /*expose_left_wall=*/false);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = fullTopology();
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    system.setCutIntegrationContext(
        cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}}));

    {
        ScopedEnvVar mismatch("SVMP_AGGREGATION_MAX_LINES",
                              rank == 0 ? "10" : "11");
        const auto failed = invokeCollectively(
            MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
        EXPECT_TRUE(failed.allThrew());
        EXPECT_TRUE(anyMessageContains(
            MPI_COMM_WORLD,
            failed,
            "inconsistent_distributed_runtime_options"));
        EXPECT_EQ(system.constraints().numConstraints(), 0u);
    }
    {
        ScopedEnvVar malformed("SVMP_AGGREGATION_ALLOW_UNAGGREGATED",
                               rank == 0 ? "garbage" : "0");
        const auto failed = invokeCollectively(
            MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
        EXPECT_TRUE(failed.allThrew());
        EXPECT_TRUE(anyMessageContains(
            MPI_COMM_WORLD, failed, "must be exactly 0 or 1"));
        EXPECT_EQ(system.constraints().numConstraints(), 0u);
    }
    {
        ScopedEnvVar malformed("SVMP_AGGREGATION_MAX_LINES",
                               rank == 0 ? "not-a-number"
                                         : unlimited_lines.c_str());
        const auto failed = invokeCollectively(
            MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
        EXPECT_TRUE(failed.allThrew());
        EXPECT_TRUE(anyMessageContains(
            MPI_COMM_WORLD, failed, "unsigned decimal integer"));
        EXPECT_EQ(system.constraints().numConstraints(), 0u);
    }

    const auto recovered = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    ASSERT_TRUE(recovered.allSucceeded()) << recovered.local_message;
    expectEveryMasterLineFiniteAndPartitionOfUnity(system);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     EmptyLocalWorkRankParticipatesInGlobalAggregation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
        rank,
        /*full_view=*/rank == 0,
        /*expose_left_wall=*/false,
        /*rank_one_empty=*/true,
        /*all_cells_owned_by_rank_zero=*/true);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = allCellsOnRankZeroTopology(rank);
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;

    system.setCutIntegrationContext(
        rank == 0
            ? cutContext({{0, Real{0.25}, false}, {1, Real{1}, true}})
            : cutContext(std::initializer_list<CellRule>{}));
    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    ASSERT_TRUE(rebuild_outcome.allSucceeded())
        << rebuild_outcome.local_message;
    // Rank 1 contributed no mesh cell, cut rule, candidate, or root proposal,
    // but its all-ghost DOF view is relevant to the canonical slave/master
    // lines and must receive the same valid constraints.
    expectEveryMasterLineFiniteAndPartitionOfUnity(system);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     EqualDistanceRootUsesPhysicalCellGidAcrossReversedOwnership)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    struct LayoutResult {
        std::vector<std::pair<GlobalIndex, double>> raw_bottom_line{};
        std::vector<std::pair<GlobalIndex, double>> raw_top_line{};
        std::vector<std::pair<GlobalIndex, double>> physical_bottom_line{};
        std::vector<std::pair<GlobalIndex, double>> physical_top_line{};
        std::vector<GlobalIndex> selected_root_masters{};
        std::vector<GlobalIndex> competing_root_masters{};
    };
    std::array<LayoutResult, 2> results;

    for (std::size_t layout = 0; layout < results.size(); ++layout) {
        const bool reverse_ownership = layout == 1;
        auto mesh = std::make_shared<SixQuadEqualRootMeshAccess>(
            rank, reverse_ownership);
        auto space =
            std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
        systems::FESystem system(mesh);
        const auto pressure = system.addField(
            systems::FieldSpec{
                .name = "p", .space = space, .components = 1});
        system.addOperator("pressure");
        system.addSystemConstraint(
            std::make_unique<SmallCutAggregationConstraint>(
                pressure,
                geometry::CutIntegrationSide::Negative,
                kInterfaceMarker));

        systems::SetupInputs inputs;
        inputs.topology_override =
            sixQuadEqualRootTopology(reverse_ownership, rank);
        const auto setup_outcome = invokeCollectively(
            MPI_COMM_WORLD, [&] {
                system.setup(setupOptions(rank, world_size), inputs);
            });
        ASSERT_TRUE(setup_outcome.allSucceeded())
            << setup_outcome.local_message;

        system.setCutIntegrationContext(
            sixQuadEqualRootCutContext(rank, reverse_ownership));
        const auto rebuild_outcome = invokeCollectively(
            MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
        ASSERT_TRUE(rebuild_outcome.allSucceeded())
            << rebuild_outcome.local_message;

        // The x=3 vertices are two face steps from both full roots. Cell 5
        // has the lower physical GID (41 versus 82), so its x=5 and x=6
        // vertices must supply both installed extension lines.
        EXPECT_EQ(mesh->getCellGlobalId(5), 41);
        EXPECT_EQ(mesh->getCellGlobalId(0), 82);
        const auto bottom_slave = vertexDof(system, pressure, 6);
        const auto top_slave = vertexDof(system, pressure, 7);

        auto& result = results[layout];
        result.raw_bottom_line = lineEntries(system, bottom_slave);
        result.raw_top_line = lineEntries(system, top_slave);
        result.physical_bottom_line = lineEntriesByVertex(
            system, pressure, bottom_slave, 14);
        result.physical_top_line = lineEntriesByVertex(
            system, pressure, top_slave, 14);
        for (const auto vertex : {10, 11, 12, 13}) {
            result.selected_root_masters.push_back(
                vertexDof(system, pressure, vertex));
        }
        for (const auto vertex : {0, 1, 2, 3}) {
            result.competing_root_masters.push_back(
                vertexDof(system, pressure, vertex));
        }
        std::sort(result.selected_root_masters.begin(),
                  result.selected_root_masters.end());
        std::sort(result.competing_root_masters.begin(),
                  result.competing_root_masters.end());

        auto expected_bottom =
            std::vector<std::pair<GlobalIndex, double>>{
                {vertexDof(system, pressure, 10), 3.0},
                {vertexDof(system, pressure, 12), -2.0}};
        auto expected_top =
            std::vector<std::pair<GlobalIndex, double>>{
                {vertexDof(system, pressure, 11), 3.0},
                {vertexDof(system, pressure, 13), -2.0}};
        std::sort(expected_bottom.begin(), expected_bottom.end());
        std::sort(expected_top.begin(), expected_top.end());
        EXPECT_EQ(result.raw_bottom_line, expected_bottom);
        EXPECT_EQ(result.raw_top_line, expected_top);
        EXPECT_EQ(
            result.physical_bottom_line,
            (std::vector<std::pair<GlobalIndex, double>>{
                {10, 3.0}, {12, -2.0}}));
        EXPECT_EQ(
            result.physical_top_line,
            (std::vector<std::pair<GlobalIndex, double>>{
                {11, 3.0}, {13, -2.0}}));
        expectEveryMasterLineFiniteAndPartitionOfUnity(system);
    }

    // Owner-contiguous numbering ranks the selected root after its competitor
    // in the first layout and before it in the reversed layout. The raw
    // algebraic rows therefore change, while their physical vertex/weight
    // representation remains identical.
    EXPECT_GT(results[0].selected_root_masters.front(),
              results[0].competing_root_masters.back());
    EXPECT_LT(results[1].selected_root_masters.back(),
              results[1].competing_root_masters.front());
    EXPECT_NE(results[0].raw_bottom_line, results[1].raw_bottom_line);
    EXPECT_NE(results[0].raw_top_line, results[1].raw_top_line);
    EXPECT_EQ(results[0].physical_bottom_line,
              results[1].physical_bottom_line);
    EXPECT_EQ(results[0].physical_top_line,
              results[1].physical_top_line);
#endif
}

TEST(SmallCutAggregationConstraintMPI,
     SplitSubcommunicatorsDoNotCrossContaminateAggregation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 4) {
        GTEST_SKIP() << "Run with exactly four MPI ranks";
    }

    MPI_Comm subcomm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD,
                   /*color=*/world_rank / 2,
                   /*key=*/world_rank,
                   &subcomm);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(subcomm, &rank);
    MPI_Comm_size(subcomm, &size);

    bool setup_ok = false;
    bool rebuild_ok = false;
    std::string failure_message;
    {
        auto mesh = std::make_shared<TwoQuadAggregationMeshAccess>(
            rank, /*full_view=*/true, /*expose_left_wall=*/false);
        auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
        systems::FESystem system(mesh);
        const auto pressure = system.addField(systems::FieldSpec{
            .name = "p", .space = space, .components = 1});
        system.addOperator("pressure");
        system.addSystemConstraint(
            std::make_unique<SmallCutAggregationConstraint>(
                pressure,
                geometry::CutIntegrationSide::Negative,
                kInterfaceMarker));

        systems::SetupInputs inputs;
        inputs.topology_override = fullTopology();
        const auto setup_outcome = invokeCollectively(subcomm, [&] {
            system.setup(setupOptions(rank, size, subcomm), inputs);
        });
        setup_ok = setup_outcome.allSucceeded();
        failure_message = setup_outcome.local_message;
        if (setup_ok) {
            system.setCutIntegrationContext(cutContext(
                {{0, Real{0.25}, false}, {1, Real{1}, true}}));
            const auto rebuild_outcome = invokeCollectively(
                subcomm, [&] { system.rebuildConstraintState(); });
            rebuild_ok = rebuild_outcome.allSucceeded();
            failure_message = rebuild_outcome.local_message;
            if (rebuild_ok) {
                expectEveryMasterLineFiniteAndPartitionOfUnity(system);
            }
        }
    }
    MPI_Comm_free(&subcomm);

    EXPECT_TRUE(setup_ok) << failure_message;
    EXPECT_TRUE(rebuild_ok) << failure_message;
#endif
}

// The x = 2 vertices touch only the cut cell 1 and the dry cell 2, so they
// are extended from the full root cell 0: p(2, y) = 2 p(1, y) - p(0, y).
// Rank 1 sees them in its deep halo (cells 1 and 2 are neither owned nor face
// neighbours of an owned cell), not their x = 0 masters, so it carries no
// line for them by design. The x = 0 masters are fixed, so the closed
// canonical rows p(2, y) = 2 p(1, y) - 5 only reference x = 1 masters, which
// rank 1 does see. The finalized-row validation used to read that as a
// missing line and rejected the configuration on rank 1 ("relevant finalized
// row disagrees with its canonical owner"), as in the 8-rank sessile drop.
TEST(SmallCutAggregationConstraintMPI,
     DeepHaloSlaveWithClosureEliminatedAbsentMasterCarriesNoLine)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 2) {
        GTEST_SKIP() << "Run with exactly two MPI ranks";
    }

    auto mesh = std::make_shared<SixQuadDeepHaloMeshAccess>(rank);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(std::make_unique<RankZeroLeftWallDirichlet>(
        pressure, rank, Real{5}));
    system.addSystemConstraint(std::make_unique<SmallCutAggregationConstraint>(
        pressure, geometry::CutIntegrationSide::Negative, kInterfaceMarker));

    systems::SetupInputs inputs;
    inputs.topology_override = sixQuadDeepHaloTopology(rank);
    const auto setup_outcome = invokeCollectively(MPI_COMM_WORLD, [&] {
        system.setup(setupOptions(rank, world_size), inputs);
    });
    ASSERT_TRUE(setup_outcome.allSucceeded())
        << setup_outcome.local_message;
    // Cell 0 is full, cell 1 cut and cells 2..5 dry (positive side only);
    // every rank classifies the cells it sees.
    constexpr auto dry = geometry::CutIntegrationSide::Positive;
    system.setCutIntegrationContext(
        rank == 0
            ? cutContext({{0, Real{1}, true},
                          {1, Real{0.25}, false},
                          {2, Real{1}, true, dry},
                          {3, Real{1}, true, dry},
                          {4, Real{1}, true, dry},
                          {5, Real{1}, true, dry}})
            : cutContext({{0, Real{0.25}, false},
                          {1, Real{1}, true, dry},
                          {2, Real{1}, true, dry},
                          {3, Real{1}, true, dry},
                          {4, Real{1}, true, dry}},
                         /*physical_cell_gid_offset=*/1));
    const auto rebuild_outcome = invokeCollectively(
        MPI_COMM_WORLD, [&] { system.rebuildConstraintState(); });
    ASSERT_TRUE(rebuild_outcome.allSucceeded())
        << rebuild_outcome.local_message;

    // Local vertex numbering: rank 0 starts at x = 0, rank 1 at x = 1.
    const GlobalIndex first_x = rank == 0 ? 0 : 1;
    const auto local_vertex = [&](GlobalIndex x, GlobalIndex y) {
        return 2 * (x - first_x) + y;
    };
    for (const GlobalIndex y : {GlobalIndex{0}, GlobalIndex{1}}) {
        const auto slave =
            vertexDof(system, pressure, local_vertex(2, y));
        ASSERT_GE(slave, 0);
        if (rank == 0) {
            const auto line = system.constraints().getConstraint(slave);
            ASSERT_TRUE(line.has_value());
            EXPECT_NEAR(line->inhomogeneity, -5.0, 1.0e-12);
            EXPECT_EQ(
                lineEntries(system, slave),
                (std::vector<std::pair<GlobalIndex, double>>{
                    {vertexDof(system, pressure, local_vertex(1, y)),
                     2.0}}));
        } else {
            EXPECT_TRUE(
                system.dofHandler().getPartition().isRelevant(slave));
            EXPECT_FALSE(system.constraints().isConstrained(slave));
        }
    }
    const auto reports = system.finalizedSmallCutAggregationProlongations();
    ASSERT_EQ(reports.size(), 1u);
    ASSERT_NE(reports.front(), nullptr);
#endif
}

} // namespace test
} // namespace constraints
} // namespace FE
} // namespace svmp
