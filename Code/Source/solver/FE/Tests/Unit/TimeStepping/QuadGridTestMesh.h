/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_UNIT_TIMESTEPPING_QUAD_GRID_TEST_MESH_H
#define SVMP_FE_TESTS_UNIT_TIMESTEPPING_QUAD_GRID_TEST_MESH_H

// A structured n x n Quad4 grid of [0, 1]^2 (optionally with a smooth interior
// warp of its nodes) with every boundary edge under one marker, its DOF
// topology, and the physical coordinates of a field's DOFs.

#include "Assembly/Assembler.h"
#include "Core/FEException.h"
#include "Core/Types.h"
#include "Dofs/DofHandler.h"
#include "Systems/FESystem.h"

#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <vector>

namespace svmp::FE::timestepping::test {

class QuadGridMeshAccess final : public assembly::IMeshAccess {
public:
    QuadGridMeshAccess(int n, int boundary_marker, Real warp = 0.0) : n_(n), marker_(boundary_marker)
    {
        FE_THROW_IF(n_ <= 0, InvalidArgumentException, "QuadGridMeshAccess: n must be positive");
        nodes_.resize(static_cast<std::size_t>((n_ + 1) * (n_ + 1)));
        for (int j = 0; j <= n_; ++j) {
            for (int i = 0; i <= n_; ++i) {
                Real x = static_cast<Real>(i) / n_;
                Real y = static_cast<Real>(j) / n_;
                // A warp that vanishes on the boundary keeps the domain the unit square.
                const Real bump = warp * std::sin(std::numbers::pi * x) * std::sin(std::numbers::pi * y);
                nodes_[static_cast<std::size_t>(node(i, j))] = {x + bump, y - 0.5 * bump, 0.0};
            }
        }
        for (int j = 0; j < n_; ++j) {
            for (int i = 0; i < n_; ++i) {
                cells_.push_back({node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)});
            }
        }
        for (int i = 0; i < n_; ++i) faces_.push_back({cell(i, 0), 0});
        for (int j = 0; j < n_; ++j) faces_.push_back({cell(n_ - 1, j), 1});
        for (int i = 0; i < n_; ++i) faces_.push_back({cell(i, n_ - 1), 2});
        for (int j = 0; j < n_; ++j) faces_.push_back({cell(0, j), 3});
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return numCells(); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return static_cast<GlobalIndex>(faces_.size()); }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return ElementType::Quad4; }
    void getCellNodes(GlobalIndex c, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cn = cells_.at(static_cast<std::size_t>(c));
        nodes.assign(cn.begin(), cn.end());
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex v) const override
    {
        return nodes_.at(static_cast<std::size_t>(v));
    }
    void getCellCoordinates(GlobalIndex c, std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cn = cells_.at(static_cast<std::size_t>(c));
        coords.resize(4);
        for (std::size_t i = 0; i < 4; ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cn[i]));
        }
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex f, GlobalIndex) const override
    {
        return faces_.at(static_cast<std::size_t>(f)).second;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return marker_; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override { return {0, 0}; }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) callback(c);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { forEachCell(std::move(callback)); }
    void forEachBoundaryFace(int marker, std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker >= 0 && marker != marker_) return;
        for (GlobalIndex f = 0; f < numBoundaryFaces(); ++f) callback(f, faces_[static_cast<std::size_t>(f)].first);
    }
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

    [[nodiscard]] dofs::MeshTopologyInfo topology() const
    {
        dofs::MeshTopologyInfo topo;
        topo.n_cells = numCells();
        topo.n_vertices = static_cast<GlobalIndex>(nodes_.size());
        topo.dim = 2;
        topo.cell2vertex_offsets.resize(cells_.size() + 1u, 0);
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            topo.cell2vertex_offsets[c] = static_cast<MeshOffset>(4u * c);
            for (std::size_t i = 0; i < 4u; ++i) topo.cell2vertex_data.push_back(static_cast<MeshIndex>(cells_[c][i]));
        }
        topo.cell2vertex_offsets[cells_.size()] = static_cast<MeshOffset>(4u * cells_.size());
        for (std::size_t v = 0; v < nodes_.size(); ++v) topo.vertex_gids.push_back(static_cast<dofs::gid_t>(v));
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            topo.cell_gids.push_back(static_cast<dofs::gid_t>(c));
            topo.cell_owner_ranks.push_back(0);
        }
        return topo;
    }

private:
    [[nodiscard]] GlobalIndex node(int i, int j) const { return static_cast<GlobalIndex>(i + (n_ + 1) * j); }
    [[nodiscard]] GlobalIndex cell(int i, int j) const { return static_cast<GlobalIndex>(i + n_ * j); }

    int n_{1};
    int marker_{1};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
    std::vector<std::pair<GlobalIndex, LocalIndex>> faces_{};
};

/// The physical coordinates of each DOF of a scalar Q1 field (field-local index).
[[nodiscard]] inline std::vector<std::array<Real, 3>> q1DofCoordinates(const systems::FESystem& system,
                                                                       FieldId field,
                                                                       const assembly::IMeshAccess& mesh)
{
    const auto& handler = system.fieldDofHandler(field);
    std::vector<std::array<Real, 3>> out(static_cast<std::size_t>(handler.getNumDofs()));
    std::vector<std::array<Real, 3>> coords;
    for (GlobalIndex c = 0; c < mesh.numCells(); ++c) {
        mesh.getCellCoordinates(c, coords);
        const auto dofs = handler.getDofMap().getCellDofs(c);
        FE_THROW_IF(dofs.size() != coords.size(), InvalidArgumentException, "q1DofCoordinates: not a vertex space");
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            out.at(static_cast<std::size_t>(dofs[i])) = coords[i];
        }
    }
    return out;
}

} // namespace svmp::FE::timestepping::test

#endif // SVMP_FE_TESTS_UNIT_TIMESTEPPING_QUAD_GRID_TEST_MESH_H
