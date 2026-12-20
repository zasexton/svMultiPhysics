/**
 * @file test_TimeLoopFsilsConvergenceMPI.cpp
 * @brief MPI regression: TimeLoop + NewtonSolver + FSILS backend should converge on a small distributed transient problem.
 *
 * Motivation: The new OOP solver shows nonlinear convergence failures only in multi-rank runs.
 * This test exercises the end-to-end transient path under MPI:
 * - distributed DOF numbering/ownership and ghost exchange,
 * - FSILS DOF permutation + overlap vectors,
 * - TimeHistory::repack() (history vectors allocated before the Jacobian exists),
 * - Generalized-α (first-order) special handling of algebraic (non-dt) fields.
 */

#include <gtest/gtest.h>

#include "Assembly/Assembler.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/TimeIntegrationContext.h"

#include "Auxiliary/AuxiliaryBindings.h"
#include "Auxiliary/AuxiliaryModelDSL.h"
#include "Auxiliary/AuxiliaryModelBuilder.h"

#include "Backends/FSILS/FsilsFactory.h"
#include "Backends/FSILS/FsilsMatrix.h"
#include "Backends/Interfaces/DofPermutation.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Backends/Utils/BackendOptions.h"

#include "Core/FEException.h"
#include "Core/Types.h"

#include "Constraints/SystemConstraint.h"
#include "Constraints/VertexDirichletConstraint.h"

#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"

#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/Forms.h"
#include "Forms/Vocabulary.h"

#include "Spaces/GlobalSpace.h"
#include "Spaces/SpaceFactory.h"

#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"

#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/VSVO_BDF_Controller.h"
#include "TimeStepping/NewtonSolver.h"
#include "Analysis/ConstraintRangeCertificate.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::FE::assembly::testing {
namespace {

using svmp::FE::GlobalIndex;
using svmp::FE::Real;

class ScopedEnvironmentValue {
public:
    ScopedEnvironmentValue(std::string name, const char* value)
        : name_(std::move(name))
    {
        if (const char* original = std::getenv(name_.c_str());
            original != nullptr) {
            original_ = std::string(original);
        }
        if (value != nullptr) {
            (void)::setenv(name_.c_str(), value, 1);
        } else {
            (void)::unsetenv(name_.c_str());
        }
    }

    ScopedEnvironmentValue(const ScopedEnvironmentValue&) = delete;
    ScopedEnvironmentValue& operator=(
        const ScopedEnvironmentValue&) = delete;

    ~ScopedEnvironmentValue()
    {
        if (original_.has_value()) {
            (void)::setenv(
                name_.c_str(), original_->c_str(), 1);
        } else {
            (void)::unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    std::optional<std::string> original_;
};

int mpiRank(MPI_Comm comm)
{
    int r = 0;
    MPI_Comm_rank(comm, &r);
    return r;
}

int mpiSize(MPI_Comm comm)
{
    int s = 1;
    MPI_Comm_size(comm, &s);
    return s;
}

std::vector<int> neighborRanks(int my_rank, int world_size)
{
    std::vector<int> neighbors;
    neighbors.reserve(static_cast<std::size_t>(std::max(0, world_size - 1)));
    for (int r = 0; r < world_size; ++r) {
        if (r != my_rank) {
            neighbors.push_back(r);
        }
    }
    return neighbors;
}

int stripCellOwner(int cell, int n_cells, int world_size)
{
    FE_THROW_IF(n_cells < 1, InvalidArgumentException, "stripCellOwner: n_cells must be >= 1");
    FE_THROW_IF(world_size < 1, InvalidArgumentException, "stripCellOwner: world_size must be >= 1");
    const int scaled = (cell * world_size) / n_cells;
    return std::min(std::max(scaled, 0), world_size - 1);
}

// A deliberately disconnected distributed mesh: every rank owns one local
// Quad4 whose vertex and cell GIDs are unique to that rank.  This makes a
// rank-zero-only affine constraint truly rank-local while Newton and the
// distributed FSILS matrix still share one communicator.
class RankLocalOwnedQuadMeshAccess final : public IMeshAccess {
public:
    explicit RankLocalOwnedQuadMeshAccess(int rank)
        : nodes_{{
              {static_cast<Real>(2 * rank), Real{0}, Real{0}},
              {static_cast<Real>(2 * rank + 1), Real{0}, Real{0}},
              {static_cast<Real>(2 * rank + 1), Real{1}, Real{0}},
              {static_cast<Real>(2 * rank), Real{1}, Real{0}},
          }}
    {
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override
    {
        return cell_id == 0;
    }

    [[nodiscard]] ElementType getCellType(GlobalIndex cell_id) const override
    {
        FE_THROW_IF(cell_id != 0,
                    InvalidArgumentException,
                    "RankLocalOwnedQuadMeshAccess: invalid cell ID");
        return ElementType::Quad4;
    }

    void getCellNodes(GlobalIndex cell_id,
                      std::vector<GlobalIndex>& nodes) const override
    {
        FE_THROW_IF(cell_id != 0,
                    InvalidArgumentException,
                    "RankLocalOwnedQuadMeshAccess: invalid cell ID");
        nodes = {0, 1, 2, 3};
    }

    [[nodiscard]] std::array<Real, 3>
    getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        GlobalIndex cell_id,
        std::vector<std::array<Real, 3>>& coords) const override
    {
        FE_THROW_IF(cell_id != 0,
                    InvalidArgumentException,
                    "RankLocalOwnedQuadMeshAccess: invalid cell ID");
        coords.assign(nodes_.begin(), nodes_.end());
    }

    [[nodiscard]] LocalIndex
    getLocalFaceIndex(GlobalIndex /*face_id*/,
                      GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int
    getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(
        std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(
        std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    std::array<std::array<Real, 3>, 4> nodes_{};
};

[[nodiscard]] dofs::MeshTopologyInfo
buildRankLocalOwnedQuadTopology(int rank)
{
    dofs::MeshTopologyInfo topo;
    topo.dim = 2;
    topo.n_cells = 1;
    topo.n_vertices = 4;
    topo.cell2vertex_offsets = {0, 4};
    topo.cell2vertex_data = {0, 1, 2, 3};
    topo.vertex_gids = {
        static_cast<dofs::gid_t>(4 * rank + 0),
        static_cast<dofs::gid_t>(4 * rank + 1),
        static_cast<dofs::gid_t>(4 * rank + 2),
        static_cast<dofs::gid_t>(4 * rank + 3),
    };
    topo.vertex_coords = {
        static_cast<Real>(2 * rank), Real{0},
        static_cast<Real>(2 * rank + 1), Real{0},
        static_cast<Real>(2 * rank + 1), Real{1},
        static_cast<Real>(2 * rank), Real{1},
    };
    topo.cell_gids = {static_cast<dofs::gid_t>(rank)};
    topo.cell_owner_ranks = {rank};
    // No rank shares an entity with any other rank.
    topo.neighbor_ranks = {};
    return topo;
}

struct RankZeroMpcState {
    bool reverse{false};
    Real inhomogeneity{0};
};

[[nodiscard]] GlobalIndex localVertexDof(
    const systems::FESystem& system,
    FieldId field,
    GlobalIndex local_vertex)
{
    const auto* entity =
        system.fieldDofHandler(field).getEntityDofMap();
    FE_THROW_IF(entity == nullptr,
                systems::InvalidStateException,
                "localVertexDof: missing field EntityDofMap");
    const auto dofs = entity->getVertexDofs(local_vertex);
    FE_THROW_IF(dofs.size() != 1u,
                systems::InvalidStateException,
                "localVertexDof: scalar H1 vertex must have one DOF");
    return system.fieldDofOffset(field) + dofs.front();
}

class RankZeroSwitchingMpc final
    : public constraints::ISystemConstraint {
public:
    RankZeroSwitchingMpc(int rank,
                         FieldId field,
                         std::shared_ptr<RankZeroMpcState> state)
        : rank_(rank)
        , field_(field)
        , state_(std::move(state))
    {
        FE_CHECK_NOT_NULL(state_.get(),
                          "RankZeroSwitchingMpc: state");
    }

    void apply(
        const systems::FESystem& system,
        constraints::AffineConstraints& affine) override
    {
        if (rank_ != 0) {
            return;
        }
        const auto first = localVertexDof(system, field_, 0);
        const auto second = localVertexDof(system, field_, 1);
        const auto slave = state_->reverse ? second : first;
        const auto master = state_->reverse ? first : second;
        affine.addLine(slave);
        affine.addEntry(slave, master, 1.0);
        affine.setInhomogeneity(slave, state_->inhomogeneity);
    }

    bool updateValues(
        const systems::FESystem&,
        constraints::AffineConstraints&,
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
    int rank_{0};
    FieldId field_{INVALID_FIELD_ID};
    std::shared_ptr<RankZeroMpcState> state_{};
};

class ScalingLinearSolver final : public backends::LinearSolver {
public:
    ScalingLinearSolver(backends::LinearSolver& inner, Real scale)
        : inner_(inner)
        , scale_(scale)
    {
    }

    [[nodiscard]] backends::BackendKind
    backendKind() const noexcept override
    {
        return inner_.backendKind();
    }

    void setOptions(
        const backends::SolverOptions& options) override
    {
        inner_.setOptions(options);
    }

    [[nodiscard]] const backends::SolverOptions&
    getOptions() const noexcept override
    {
        return inner_.getOptions();
    }

    [[nodiscard]] backends::SolverReport solve(
        const backends::GenericMatrix& matrix,
        backends::GenericVector& solution,
        const backends::GenericVector& rhs) override
    {
        auto report = inner_.solve(matrix, solution, rhs);
        solution.scale(scale_);
        return report;
    }

private:
    backends::LinearSolver& inner_;
    Real scale_{1};
};

// The main Newton solve is delegated once.  Every later solve belongs to the
// explicit bordered K^{-1}B recovery exercised by the focused regression
// below.  Its first report deliberately disagrees by rank while remaining
// finite; subsequent reports remain finite but cannot pass residual replay or
// polish.  Newton must therefore take and leave the recovery path collectively.
class RankDivergentBorderedRecoveryLinearSolver final
    : public backends::LinearSolver {
public:
    RankDivergentBorderedRecoveryLinearSolver(
        backends::LinearSolver& inner,
        int rank)
        : inner_(inner)
        , rank_(rank)
    {
    }

    [[nodiscard]] backends::BackendKind
    backendKind() const noexcept override
    {
        return inner_.backendKind();
    }

    void setOptions(
        const backends::SolverOptions& options) override
    {
        inner_.setOptions(options);
    }

    [[nodiscard]] const backends::SolverOptions&
    getOptions() const noexcept override
    {
        return inner_.getOptions();
    }

    [[nodiscard]] backends::SolverReport solve(
        const backends::GenericMatrix& matrix,
        backends::GenericVector& solution,
        const backends::GenericVector& rhs) override
    {
        ++solve_calls;
        if (solve_calls == 1) {
            auto report = inner_.solve(matrix, solution, rhs);
            report.converged = true;
            report.numerical_breakdown = false;
            report.iterations = std::max(report.iterations, 1);
            report.initial_residual_norm = 1.0;
            report.final_residual_norm = 0.0;
            report.relative_residual = 0.0;
            report.message = "delegated main Newton solve";
            return report;
        }

        solution.zero();
        backends::SolverReport report;
        report.iterations = 1;
        report.initial_residual_norm = 1.0;
        report.final_residual_norm = 1.0;
        report.relative_residual = 1.0;
        report.message = "scripted bordered recovery miss";
        if (solve_calls == 2) {
            ++divergent_report_injections;
            report.converged = rank_ != 0;
            if (report.converged) {
                report.final_residual_norm = 0.0;
                report.relative_residual = 0.0;
                report.message = "scripted rank-local bordered success";
            }
        }
        return report;
    }

    void setRankOneUpdates(
        std::span<const backends::RankOneUpdate> updates) override
    {
        inner_.setRankOneUpdates(updates);
    }

    void setReducedFieldUpdates(
        std::span<const backends::ReducedFieldUpdate> updates) override
    {
        inner_.setReducedFieldUpdates(updates);
    }

    void setEffectiveTimeStep(double dt_eff) override
    {
        inner_.setEffectiveTimeStep(dt_eff);
    }

    void setDirichletDofs(
        std::span<const GlobalIndex> dofs) override
    {
        inner_.setDirichletDofs(dofs);
    }

    void setGroupedBorderedFieldCouplings(
        std::span<const backends::GroupedBorderedFieldCoupling> groups) override
    {
        inner_.setGroupedBorderedFieldCouplings(groups);
    }

    [[nodiscard]] bool
    supportsNativeRankOneUpdates() const noexcept override
    {
        return inner_.supportsNativeRankOneUpdates();
    }

    [[nodiscard]] bool
    supportsNativeReducedFieldUpdates() const noexcept override
    {
        return inner_.supportsNativeReducedFieldUpdates();
    }

    [[nodiscard]] bool supportsNullspace() const noexcept override
    {
        return inner_.supportsNullspace();
    }

    void setNullspaceBasis(
        std::span<const std::vector<double>> basis) override
    {
        inner_.setNullspaceBasis(basis);
    }

    int solve_calls{0};
    int divergent_report_injections{0};

private:
    backends::LinearSolver& inner_;
    int rank_{0};
};

// 2D strip of Quad4 cells, with interleaved node IDs:
// x-index i has nodes {2*i (bottom), 2*i+1 (top)}.
class StripQuadMeshAccess final : public IMeshAccess {
public:
    StripQuadMeshAccess(int n_cells, int my_rank, int world_size)
        : n_cells_(n_cells)
        , my_rank_(my_rank)
        , world_size_(world_size)
    {
        FE_THROW_IF(n_cells_ < 1, InvalidArgumentException, "StripQuadMeshAccess: n_cells must be >= 1");
        FE_THROW_IF(world_size_ < 1,
                    InvalidArgumentException,
                    "StripQuadMeshAccess: world_size must be >= 1");

        const int n_x = n_cells_ + 1;
        const int n_nodes = 2 * n_x;
        nodes_.resize(static_cast<std::size_t>(n_nodes));

        for (int i = 0; i < n_x; ++i) {
            const Real x = static_cast<Real>(i) / static_cast<Real>(n_cells_);
            nodes_[static_cast<std::size_t>(2 * i + 0)] = {x, 0.0, 0.0}; // bottom
            nodes_[static_cast<std::size_t>(2 * i + 1)] = {x, 1.0, 0.0}; // top
        }

        cells_.resize(static_cast<std::size_t>(n_cells_));
        for (int c = 0; c < n_cells_; ++c) {
            const GlobalIndex bl = static_cast<GlobalIndex>(2 * c + 0);
            const GlobalIndex br = static_cast<GlobalIndex>(2 * (c + 1) + 0);
            const GlobalIndex tr = static_cast<GlobalIndex>(2 * (c + 1) + 1);
            const GlobalIndex tl = static_cast<GlobalIndex>(2 * c + 1);
            cells_[static_cast<std::size_t>(c)] = {bl, br, tr, tl};
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        GlobalIndex owned = 0;
        for (int c = 0; c < n_cells_; ++c) {
            if (stripCellOwner(c, n_cells_, world_size_) == my_rank_) {
                ++owned;
            }
        }
        return owned;
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 2; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override
    {
        return stripCellOwner(static_cast<int>(cell_id), n_cells_, world_size_) == my_rank_;
    }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Quad4; }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(c.begin(), c.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell_id));
        coords.resize(c.size());
        for (std::size_t i = 0; i < c.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(c[i]));
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id, GlobalIndex cell_id) const override
    {
        if (face_id == 0 && cell_id == 0) {
            return 3; // left boundary on first cell
        }
        if (face_id == 1 && cell_id == static_cast<GlobalIndex>(n_cells_ - 1)) {
            return 1; // right boundary on last cell
        }
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex face_id) const override
    {
        if (face_id == 0) {
            return 11;
        }
        if (face_id == 1) {
            return 12;
        }
        return -1;
    }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override { return {0, 0}; }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) callback(c);
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (int c = 0; c < n_cells_; ++c) {
            if (stripCellOwner(c, n_cells_, world_size_) == my_rank_) {
                callback(static_cast<GlobalIndex>(c));
            }
        }
    }

    void forEachBoundaryFace(int marker,
                             std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker < 0 || marker == 11) {
            callback(/*face_id=*/0, /*cell_id=*/0);
        }
        if (marker < 0 || marker == 12) {
            callback(/*face_id=*/1, /*cell_id=*/static_cast<GlobalIndex>(n_cells_ - 1));
        }
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    int n_cells_{0};
    int my_rank_{0};
    int world_size_{1};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

[[nodiscard]] dofs::MeshTopologyInfo buildStripTopology(int n_cells, int my_rank, int world_size)
{
    dofs::MeshTopologyInfo topo;
    topo.dim = 2;
    topo.n_cells = static_cast<GlobalIndex>(n_cells);
    topo.n_vertices = static_cast<GlobalIndex>(2 * (n_cells + 1));

    topo.cell2vertex_offsets.resize(static_cast<std::size_t>(topo.n_cells) + 1, 0);
    topo.cell2vertex_data.resize(static_cast<std::size_t>(topo.n_cells) * 4);
    for (int c = 0; c < n_cells; ++c) {
        const std::size_t off = static_cast<std::size_t>(4 * c);
        topo.cell2vertex_offsets[static_cast<std::size_t>(c)] = static_cast<MeshOffset>(off);
        topo.cell2vertex_data[off + 0] = static_cast<MeshIndex>(2 * c + 0);
        topo.cell2vertex_data[off + 1] = static_cast<MeshIndex>(2 * (c + 1) + 0);
        topo.cell2vertex_data[off + 2] = static_cast<MeshIndex>(2 * (c + 1) + 1);
        topo.cell2vertex_data[off + 3] = static_cast<MeshIndex>(2 * c + 1);
    }
    topo.cell2vertex_offsets[static_cast<std::size_t>(topo.n_cells)] =
        static_cast<MeshOffset>(topo.cell2vertex_data.size());

    topo.vertex_gids.resize(static_cast<std::size_t>(topo.n_vertices));
    for (GlobalIndex v = 0; v < topo.n_vertices; ++v) {
        topo.vertex_gids[static_cast<std::size_t>(v)] = static_cast<dofs::gid_t>(v);
    }

    topo.cell_gids.resize(static_cast<std::size_t>(topo.n_cells));
    topo.cell_owner_ranks.resize(static_cast<std::size_t>(topo.n_cells));
    for (int c = 0; c < n_cells; ++c) {
        topo.cell_gids[static_cast<std::size_t>(c)] = static_cast<dofs::gid_t>(c);
        topo.cell_owner_ranks[static_cast<std::size_t>(c)] = stripCellOwner(c, n_cells, world_size);
    }

    topo.neighbor_ranks = neighborRanks(my_rank, world_size);
    return topo;
}

[[nodiscard]] std::shared_ptr<const backends::DofPermutation>
buildFsilsDofPermutation(const systems::FESystem& system,
                         int dof_per_node,
                         const dofs::DofDistributionOptions& dof_options)
{
    using backends::DofPermutation;

    if (dof_per_node <= 0) {
        return {};
    }

    const GlobalIndex total_dofs = system.dofHandler().getNumDofs();
    if (total_dofs <= 0) {
        return {};
    }

    // Derive node-block permutation from the field map (requires equal-order fields).
    const auto& fmap = system.fieldMap();
    const std::size_t n_fields = fmap.numFields();
    if (n_fields == 0u) {
        return {};
    }

    GlobalIndex n_nodes = -1;
    int expected_dof_per_node = 0;
    for (std::size_t f = 0; f < n_fields; ++f) {
        const auto& field = fmap.getField(f);
        expected_dof_per_node += field.n_components;
        if (field.n_components <= 0) {
            return {};
        }
        if (field.n_dofs % field.n_components != 0) {
            return {};
        }
        const GlobalIndex n_per_component = field.n_dofs / field.n_components;
        if (n_nodes < 0) {
            n_nodes = n_per_component;
        } else if (n_nodes != n_per_component) {
            return {};
        }
    }

    if (expected_dof_per_node != dof_per_node) {
        return {};
    }
    if (n_nodes <= 0) {
        return {};
    }
    if (total_dofs != static_cast<GlobalIndex>(dof_per_node) * n_nodes) {
        return {};
    }

    const bool explicit_spatial =
        dof_options.numbering == dofs::DofNumberingStrategy::Morton ||
        dof_options.numbering == dofs::DofNumberingStrategy::Hilbert;
    const bool default_spatial =
        dof_options.enable_spatial_locality_ordering &&
        dof_options.numbering == dofs::DofNumberingStrategy::Sequential;
    const bool want_spatial = explicit_spatial || default_spatial;
    const auto curve =
        explicit_spatial
            ? (dof_options.numbering == dofs::DofNumberingStrategy::Hilbert
                   ? dofs::SpatialCurveType::Hilbert
                   : dofs::SpatialCurveType::Morton)
            : dof_options.spatial_curve;

    constexpr std::uint32_t kSfcBits = 21u;
    constexpr std::uint64_t kSfcMaxCoord = (1ULL << kSfcBits) - 1ULL;

    auto morton3d = [](std::uint32_t xi, std::uint32_t yi, std::uint32_t zi) -> std::uint64_t {
        auto spread = [](std::uint64_t v) -> std::uint64_t {
            v = (v | (v << 32)) & 0x1f00000000ffffULL;
            v = (v | (v << 16)) & 0x1f0000ff0000ffULL;
            v = (v | (v << 8)) & 0x100f00f00f00f00fULL;
            v = (v | (v << 4)) & 0x10c30c30c30c30c3ULL;
            v = (v | (v << 2)) & 0x1249249249249249ULL;
            return v;
        };
        return spread(xi) | (spread(yi) << 1) | (spread(zi) << 2);
    };

    auto hilbert_nd = [](const std::array<std::uint32_t, 3>& coords, std::uint32_t bits) -> std::uint64_t {
        std::array<std::uint32_t, 3> x = coords;
        const int n = 3;

        std::uint32_t M = 1u << (bits - 1u);
        for (std::uint32_t Q = M; Q > 1u; Q >>= 1u) {
            const std::uint32_t P = Q - 1u;
            for (int i = 0; i < n; ++i) {
                if ((x[static_cast<std::size_t>(i)] & Q) != 0u) {
                    x[0] ^= P;
                } else {
                    const std::uint32_t t = (x[0] ^ x[static_cast<std::size_t>(i)]) & P;
                    x[0] ^= t;
                    x[static_cast<std::size_t>(i)] ^= t;
                }
            }
        }
        for (int i = 1; i < n; ++i) {
            x[static_cast<std::size_t>(i)] ^= x[static_cast<std::size_t>(i - 1)];
        }
        std::uint32_t t = 0u;
        for (std::uint32_t Q = M; Q > 1u; Q >>= 1u) {
            if ((x[static_cast<std::size_t>(n - 1)] & Q) != 0u) {
                t ^= (Q - 1u);
            }
        }
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(i)] ^= t;
        }

        std::uint64_t index = 0;
        for (int b = static_cast<int>(bits) - 1; b >= 0; --b) {
            for (int i = 0; i < n; ++i) {
                index <<= 1u;
                index |= static_cast<std::uint64_t>((x[static_cast<std::size_t>(i)] >> static_cast<std::uint32_t>(b)) & 1u);
            }
        }
        return index;
    };

    auto sfc_code = [&](double x, double y, double z) -> std::uint64_t {
        auto normalize = [](double v) -> std::uint32_t {
            v = std::max(0.0, std::min(1.0, v));
            return static_cast<std::uint32_t>(v * static_cast<double>(kSfcMaxCoord));
        };
        const std::uint32_t xi = normalize(x);
        const std::uint32_t yi = normalize(y);
        const std::uint32_t zi = normalize(z);
        if (curve == dofs::SpatialCurveType::Hilbert) {
            return hilbert_nd(std::array<std::uint32_t, 3>{xi, yi, zi}, kSfcBits);
        }
        return morton3d(xi, yi, zi);
    };

    std::vector<int> node_owner(static_cast<std::size_t>(n_nodes), -1);
    std::vector<std::array<double, 3>> node_xyz(static_cast<std::size_t>(n_nodes),
                                                std::array<double, 3>{0.0, 0.0, 0.0});
    const auto* emap = system.dofHandler().getEntityDofMap();

    std::array<double, 3> min_xyz{std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity()};
    std::array<double, 3> max_xyz{-std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity()};
    const int dim = std::max(2, system.meshAccess().dimension());

    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const GlobalIndex fe0 = fmap.componentToGlobal(0, 0, node);
        const int owner0 = system.dofHandler().getDofMap().getDofOwner(fe0);
        if (owner0 < 0) {
            return {};
        }
        for (std::size_t f = 0; f < n_fields; ++f) {
            const auto& field = fmap.getField(f);
            for (LocalIndex c = 0; c < field.n_components; ++c) {
                const GlobalIndex fe = fmap.componentToGlobal(f, c, node);
                if (system.dofHandler().getDofMap().getDofOwner(fe) != owner0) {
                    return {};
                }
            }
        }

        node_owner[static_cast<std::size_t>(node)] = owner0;

        std::array<double, 3> xyz{0.0, 0.0, 0.0};
        bool have_xyz = false;
        if (want_spatial && emap) {
            if (const auto ent = emap->getDofEntity(fe0); ent && ent->kind == dofs::EntityKind::Vertex) {
                const auto p = system.meshAccess().getNodeCoordinates(ent->id);
                xyz = {static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2])};
                have_xyz = true;
            }
        }
        if (!have_xyz) {
            const double d = static_cast<double>(node);
            xyz = {d, d, d};
        }
        node_xyz[static_cast<std::size_t>(node)] = xyz;
        for (int a = 0; a < dim && a < 3; ++a) {
            min_xyz[static_cast<std::size_t>(a)] = std::min(min_xyz[static_cast<std::size_t>(a)], xyz[static_cast<std::size_t>(a)]);
            max_xyz[static_cast<std::size_t>(a)] = std::max(max_xyz[static_cast<std::size_t>(a)], xyz[static_cast<std::size_t>(a)]);
        }
    }

    auto norm = [&](double v, int axis) -> double {
        const auto ax = static_cast<std::size_t>(axis);
        const double lo = min_xyz[ax];
        const double hi = max_xyz[ax];
        if (!(hi > lo)) return 0.0;
        return (v - lo) / (hi - lo);
    };

    struct NodeKey {
        int owner{0};
        std::uint64_t code{0};
        GlobalIndex node{-1};
    };
    std::vector<NodeKey> ordering;
    ordering.reserve(static_cast<std::size_t>(n_nodes));
    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const auto& xyz = node_xyz[static_cast<std::size_t>(node)];
        const double x = norm(xyz[0], 0);
        const double y = (dim >= 2) ? norm(xyz[1], 1) : 0.0;
        const double z = (dim >= 3) ? norm(xyz[2], 2) : 0.0;
        const std::uint64_t code = want_spatial ? sfc_code(x, y, z) : 0u;
        ordering.push_back(NodeKey{node_owner[static_cast<std::size_t>(node)], code, node});
    }
    std::sort(ordering.begin(), ordering.end(), [&](const NodeKey& a, const NodeKey& b) {
        if (a.owner != b.owner) return a.owner < b.owner;
        if (a.code != b.code) return a.code < b.code;
        return a.node < b.node;
    });

    std::vector<GlobalIndex> node_to_backend(static_cast<std::size_t>(n_nodes), INVALID_GLOBAL_INDEX);
    for (GlobalIndex i = 0; i < n_nodes; ++i) {
        node_to_backend[static_cast<std::size_t>(ordering[static_cast<std::size_t>(i)].node)] = i;
    }

    auto perm = std::make_shared<DofPermutation>();
    perm->forward.assign(static_cast<std::size_t>(total_dofs), INVALID_GLOBAL_INDEX);
    perm->inverse.assign(static_cast<std::size_t>(total_dofs), INVALID_GLOBAL_INDEX);

    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const GlobalIndex backend_node = node_to_backend[static_cast<std::size_t>(node)];
        if (backend_node < 0) {
            return {};
        }
        int comp_offset = 0;
        for (std::size_t f = 0; f < n_fields; ++f) {
            const auto& field = fmap.getField(f);
            for (LocalIndex c = 0; c < field.n_components; ++c) {
                const GlobalIndex fe_dof = fmap.componentToGlobal(f, c, node);
                const GlobalIndex fs_dof =
                    backend_node * static_cast<GlobalIndex>(dof_per_node) + static_cast<GlobalIndex>(comp_offset);
                if (fe_dof < 0 || fe_dof >= total_dofs) {
                    return {};
                }
                perm->forward[static_cast<std::size_t>(fe_dof)] = fs_dof;
                perm->inverse[static_cast<std::size_t>(fs_dof)] = fe_dof;
                ++comp_offset;
            }
        }
        if (comp_offset != dof_per_node) {
            return {};
        }
    }

    if (std::any_of(perm->forward.begin(), perm->forward.end(),
                    [](GlobalIndex v) { return v == INVALID_GLOBAL_INDEX; })) {
        return {};
    }
    if (std::any_of(perm->inverse.begin(), perm->inverse.end(),
                    [](GlobalIndex v) { return v == INVALID_GLOBAL_INDEX; })) {
        return {};
    }

    return perm;
}

[[nodiscard]] std::shared_ptr<const backends::DofPermutation>
getFsilsDofPermutation(const systems::FESystem& system,
                       int dof_per_node,
                       const dofs::DofDistributionOptions& dof_options)
{
    if (auto perm = system.dofPermutation()) {
        return perm;
    }
    if (dof_options.world_size <= 1) {
        return {};
    }
    return buildFsilsDofPermutation(system, dof_per_node, dof_options);
}

backends::SolverOptions fsilsGmresDiagOptions()
{
    backends::SolverOptions o;
    o.method = backends::SolverMethod::GMRES;
    o.preconditioner = backends::PreconditionerType::Diagonal;
    o.rel_tol = 1e-10;
    o.abs_tol = 1e-12;
    o.max_iter = 5000;
    return o;
}

backends::SolverOptions fsilsBlockSchurOptions(
    backends::FsilsBlockSchurSchurPreconditioner schur_pc =
        backends::FsilsBlockSchurSchurPreconditioner::DiagL,
    backends::FsilsBlockSchurPrimaryApproximation momentum_hat =
        backends::FsilsBlockSchurPrimaryApproximation::DiagK)
{
    backends::SolverOptions o;
    o.method = backends::SolverMethod::BlockSchur;
    o.preconditioner = backends::PreconditionerType::Diagonal;
    o.rel_tol = 1e-10;
    o.abs_tol = 1e-12;
    o.max_iter = 40;
    o.krylov_dim = 40;
    o.fsils_blockschur_gm_max_iter = 80;
    o.fsils_blockschur_cg_max_iter = 80;
    o.fsils_blockschur_gm_rel_tol = 1e-10;
    o.fsils_blockschur_cg_rel_tol = 1e-10;
    o.fsils_residual_check_policy = backends::FsilsResidualCheckPolicy::RetryOnly;
    o.fsils_blockschur_schur_preconditioner = schur_pc;
    o.fsils_blockschur_primary_approximation = momentum_hat;

    backends::BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, backends::BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, backends::BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    o.block_layout = std::move(layout);
    return o;
}

std::unique_ptr<systems::FESystem>
buildOutletCoupledTransientSystem(MPI_Comm comm,
                                  int rank,
                                  int size,
                                  int n_cells)
{
    auto mesh = std::make_shared<StripQuadMeshAccess>(n_cells, rank, size);
    const auto topo = buildStripTopology(n_cells, rank, size);

    const auto u_space = spaces::VectorSpace(spaces::SpaceType::H1,
                                             ElementType::Quad4,
                                             /*order=*/1,
                                             /*components=*/2);
    const auto p_space = spaces::Space(spaces::SpaceType::H1,
                                       ElementType::Quad4,
                                       /*order=*/1,
                                       /*components=*/1);

    auto sys = std::make_unique<systems::FESystem>(mesh);
    const auto u_field = sys->addField(systems::FieldSpec{.name = "u", .space = u_space, .components = 2});
    const auto p_field = sys->addField(systems::FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys->addOperator("op");

    const auto u_state = forms::FormExpr::stateField(u_field, *u_space, "u");
    const auto p_state = forms::FormExpr::stateField(p_field, *p_space, "p");
    const auto u_disc = forms::FormExpr::discreteField(u_field, *u_space, "u_disc");
    const auto v = forms::TestFunction(*u_space, "v");
    const auto q = forms::TestFunction(*p_space, "q");
    const auto n = forms::FormExpr::normal();

    const auto Q_left = sys->boundaryIntegral(forms::inner(u_disc, n), /*marker=*/11);
    const auto Q_right = sys->boundaryIntegral(forms::inner(u_disc, n), /*marker=*/12);

    auto resistance_model = systems::aux::model("resistive_direct_only", [](systems::ModelFacade& m) {
        auto Q = m.input("Q");
        auto P = m.state("P", systems::AuxiliaryVariableKind::Algebraic);
        auto Rsum = m.param("Rsum");
        auto Pd = m.param("Pd");

        m.initialGuess("P", 0.0);
        m << systems::alg(P) == P - (Pd + Rsum * Q);
        m << systems::out("P_out") == P;
    });

    auto left_inst = sys->deploy(
        systems::use(resistance_model).name("left_outlet").boundary(11).monolithic()
            .bind("Q", Q_left)
            .param("Rsum", 80.0)
            .param("Pd", 20.0)
            .initialState({{"P", 20.0}}));
    auto right_inst = sys->deploy(
        systems::use(resistance_model).name("right_outlet").boundary(12).monolithic()
            .bind("Q", Q_right)
            .param("Rsum", 110.0)
            .param("Pd", 25.0)
            .initialState({{"P", 25.0}}));

    const auto one = forms::FormExpr::constant(Real(1.0));
    const auto lambda = forms::FormExpr::constant(Real(0.75));
    const auto nu = forms::FormExpr::constant(Real(0.05));
    const auto eps = forms::FormExpr::constant(Real(0.20));
    const auto kappa = forms::FormExpr::constant(Real(0.0));

    const auto residual =
        (forms::inner(u_state.dt(1), v) +
         lambda * forms::inner(u_state, v) +
         nu * forms::inner(forms::grad(u_state), forms::grad(v)) +
         eps * (one + forms::inner(u_state, u_state)) * forms::inner(u_state, v) -
         p_state * forms::div(v))
            .dx() +
        (q * forms::div(u_state) + kappa * p_state * q).dx() -
        (left_inst.output("P_out") * forms::inner(v, n)).ds(11) +
        (right_inst.output("P_out") * forms::inner(v, n)).ds(12);

    (void)systems::installFormulation(*sys, "op", {u_field, p_field}, residual);

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    setup_opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = topo;
    sys->setup(setup_opts, inputs);
    sys->finalizeAuxiliaryLayout();

    return sys;
}

std::unique_ptr<systems::FESystem>
buildOutletCoupledTransientSystemRCR(MPI_Comm comm,
                                     int rank,
                                     int size,
                                     int n_cells)
{
    auto mesh = std::make_shared<StripQuadMeshAccess>(n_cells, rank, size);
    const auto topo = buildStripTopology(n_cells, rank, size);

    const auto u_space = spaces::VectorSpace(spaces::SpaceType::H1,
                                             ElementType::Quad4,
                                             /*order=*/1,
                                             /*components=*/2);
    const auto p_space = spaces::Space(spaces::SpaceType::H1,
                                       ElementType::Quad4,
                                       /*order=*/1,
                                       /*components=*/1);

    auto sys = std::make_unique<systems::FESystem>(mesh);
    const auto u_field =
        sys->addField(systems::FieldSpec{.name = "u", .space = u_space, .components = 2});
    const auto p_field =
        sys->addField(systems::FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys->addOperator("op");

    const auto u_state = forms::FormExpr::stateField(u_field, *u_space, "u");
    const auto p_state = forms::FormExpr::stateField(p_field, *p_space, "p");
    const auto u_disc = forms::FormExpr::discreteField(u_field, *u_space, "u_disc");
    const auto v = forms::TestFunction(*u_space, "v");
    const auto q = forms::TestFunction(*p_space, "q");
    const auto n = forms::FormExpr::normal();

    const auto Q_left = sys->boundaryIntegral(forms::inner(u_disc, n), /*marker=*/11);
    const auto Q_right = sys->boundaryIntegral(forms::inner(u_disc, n), /*marker=*/12);

    auto rcr_model = systems::aux::model("rcr_direct_probe", [](systems::ModelFacade& m) {
        auto Q = m.input("Q");
        auto X = m.state("X");
        auto [Rp, C, Rd, Pd] = m.params("Rp", "C", "Rd", "Pd");

        m << systems::ddt(X) == (Q - (X - Pd) / Rd) / C;
        m << systems::out("P_out") == X + Rp * Q;
    });

    auto left_inst = sys->deploy(
        systems::use(rcr_model).name("left_rcr").boundary(11).monolithic()
            .bind("Q", Q_left)
            .param("Rp", 20.0)
            .param("C", 0.5)
            .param("Rd", 60.0)
            .param("Pd", 20.0)
            .initialState({{"X", 20.0}}));
    auto right_inst = sys->deploy(
        systems::use(rcr_model).name("right_rcr").boundary(12).monolithic()
            .bind("Q", Q_right)
            .param("Rp", 30.0)
            .param("C", 0.35)
            .param("Rd", 80.0)
            .param("Pd", 25.0)
            .initialState({{"X", 25.0}}));

    const auto one = forms::FormExpr::constant(Real(1.0));
    const auto lambda = forms::FormExpr::constant(Real(0.75));
    const auto nu = forms::FormExpr::constant(Real(0.05));
    const auto eps = forms::FormExpr::constant(Real(0.20));
    const auto kappa = forms::FormExpr::constant(Real(0.0));

    const auto residual =
        (forms::inner(u_state.dt(1), v) +
         lambda * forms::inner(u_state, v) +
         nu * forms::inner(forms::grad(u_state), forms::grad(v)) +
         eps * (one + forms::inner(u_state, u_state)) * forms::inner(u_state, v) -
         p_state * forms::div(v))
            .dx() +
        (q * forms::div(u_state) + kappa * p_state * q).dx() -
        (left_inst.output("P_out") * forms::inner(v, n)).ds(11) +
        (right_inst.output("P_out") * forms::inner(v, n)).ds(12);

    (void)systems::installFormulation(*sys, "op", {u_field, p_field}, residual);

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    setup_opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = topo;
    sys->setup(setup_opts, inputs);
    sys->finalizeAuxiliaryLayout();

    return sys;
}

class RecordingFinalCandidateGateController final
    : public timestepping::StepController {
public:
    [[nodiscard]] int maxRetries() const noexcept override { return 1; }

    [[nodiscard]] timestepping::StepDecision onAccepted(
        const timestepping::StepAttemptInfo& info) override
    {
        ++accepted_calls;
        accepted_attempt = info.attempt_index;
        accepted_step = info.step_index;
        accepted_info_converged = info.nonlinear_converged;
        return timestepping::StepDecision{
            .accept = true,
            .retry = false,
            .next_dt = info.dt,
            .next_order = info.scheme_order,
            .message = "accepted after final candidate gate"};
    }

    [[nodiscard]] timestepping::StepDecision onRejected(
        const timestepping::StepAttemptInfo& info,
        timestepping::StepRejectReason reason) override
    {
        ++rejected_calls;
        rejected_attempt = info.attempt_index;
        rejected_step = info.step_index;
        rejected_info_converged = info.nonlinear_converged;
        rejected_for_cut_topology =
            reason == timestepping::StepRejectReason::CutTopologyChanged;
        return timestepping::StepDecision{
            .accept = false,
            .retry = info.attempt_index < maxRetries(),
            .next_dt = info.dt,
            .next_order = info.scheme_order,
            .message = "retry final candidate after cut topology change"};
    }

    int accepted_calls{0};
    int rejected_calls{0};
    int accepted_attempt{-1};
    int rejected_attempt{-1};
    int accepted_step{-1};
    int rejected_step{-1};
    bool accepted_info_converged{false};
    bool rejected_info_converged{false};
    bool rejected_for_cut_topology{false};
};

} // namespace

TEST(TimeLoopFsilsConvergenceMPI, GeneralizedAlphaConvergesWithAlgebraicField)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with 2+ MPI ranks to enable this test";
    }

    auto run_case = [&](bool deterministic_mode, bool overlap_communication) {
        const std::string trace_name =
            std::string(deterministic_mode ? "deterministic_on" : "deterministic_off") +
            (overlap_communication ? "_overlap_on" : "_overlap_off");
        SCOPED_TRACE(trace_name);

        // One owned cell per rank; all cells present as ghosts to enable OwnedRowsOnly-style assembly.
        const int n_cells = size;
        auto mesh = std::make_shared<StripQuadMeshAccess>(n_cells, rank, size);

        const auto u_space = spaces::VectorSpace(spaces::SpaceType::H1, ElementType::Quad4, /*order=*/1, /*components=*/2);
        const auto p_space = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, /*order=*/1, /*components=*/1);
        ASSERT_TRUE(u_space);
        ASSERT_TRUE(p_space);

        systems::FESystem sys(mesh);
        const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = u_space, .components = 2});
        const auto p_field = sys.addField(systems::FieldSpec{.name = "p", .space = p_space, .components = 1});
        sys.addOperator("op");

        const auto u = forms::FormExpr::stateField(u_field, *u_space, "u");
        const auto p = forms::FormExpr::stateField(p_field, *p_space, "p");
        const auto v = forms::TestFunction(*u_space, "v");
        const auto q = forms::TestFunction(*p_space, "q");

        // Transient nonlinear reaction for velocity; algebraic pressure mass term.
        const auto one = forms::FormExpr::constant(Real(1.0));
        const auto lambda = forms::FormExpr::constant(Real(2.0));
        const auto eps = forms::FormExpr::constant(Real(0.05));
        const auto kappa = forms::FormExpr::constant(Real(1.0));

        const auto residual =
            (forms::inner(u.dt(1), v) +
             lambda * forms::inner(u, v) +
             eps * (one + forms::inner(u, u)) * forms::inner(u, v))
                .dx() +
            (kappa * p * q).dx();

        (void)systems::installFormulation(
            sys, "op",
            {u_field, p_field},
            residual);

        systems::SetupOptions setup_opts;
        setup_opts.assembler_name = "StandardAssembler";
        setup_opts.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
        setup_opts.assembly_options.deterministic = deterministic_mode;
        setup_opts.assembly_options.overlap_communication = overlap_communication;

        // FSILS distributed layout requires each rank's owned nodes to be contiguous in node space.
        // Use dense, process-count-independent global IDs (non-owner-contiguous) to force the
        // node-interleaved distributed sparsity path, and a deterministic ownership strategy that
        // yields contiguous node blocks for this strip topology.
        setup_opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
        setup_opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
        setup_opts.dof_options.my_rank = rank;
        setup_opts.dof_options.world_size = size;
        setup_opts.dof_options.mpi_comm = comm;

        systems::SetupInputs inputs;
        inputs.topology_override = buildStripTopology(n_cells, rank, size);

        sys.setup(setup_opts, inputs);
        ASSERT_TRUE(sys.isSetup());

        const GlobalIndex n_dofs = sys.dofHandler().getNumDofs();
        ASSERT_TRUE(inputs.topology_override.has_value());
        const GlobalIndex n_nodes = inputs.topology_override->n_vertices;
        ASSERT_EQ(n_dofs, n_nodes * 3);

        constexpr int dof_per_node = 3;
        auto perm = getFsilsDofPermutation(sys, dof_per_node, setup_opts.dof_options);
        if (size > 1) {
            ASSERT_TRUE(perm) << "Failed to build FSILS DOF permutation for test system";
        }

        const std::array<std::pair<backends::FsilsBlockSchurSchurPreconditioner,
                                   backends::FsilsBlockSchurPrimaryApproximation>, 2> variants{{
            {backends::FsilsBlockSchurSchurPreconditioner::DiagL,
             backends::FsilsBlockSchurPrimaryApproximation::DiagK},
            {backends::FsilsBlockSchurSchurPreconditioner::AlgebraicSchur,
             backends::FsilsBlockSchurPrimaryApproximation::BlockDiagK},
        }};

        for (const auto& [schur_pc, momentum_hat] : variants) {
            SCOPED_TRACE(std::string(backends::fsilsBlockSchurPreconditionerToString(schur_pc)) + "/" +
                         std::string(backends::fsilsBlockSchurPrimaryApproximationToString(momentum_hat)));

            backends::FsilsFactory factory(dof_per_node, perm);
            auto linear = factory.createLinearSolver(fsilsBlockSchurOptions(schur_pc, momentum_hat));
            ASSERT_TRUE(linear);

            // Allocate history before any matrix exists: this creates local-only vectors that must be repacked.
            auto history = timestepping::TimeHistory::allocate(factory, n_dofs, /*history_depth=*/2,
                                                               /*allocate_second_order_state=*/false);
            const double dt = 0.05;
            history.setTime(0.0);
            history.setDt(dt);
            history.setPrevDt(dt);
            history.setStepIndex(0);

            auto init = [&](backends::GenericVector& vec, double scale) {
                auto s = vec.localSpan();
                ASSERT_EQ(static_cast<GlobalIndex>(s.size()), n_dofs);
                for (GlobalIndex i = 0; i < n_dofs; ++i) {
                    s[static_cast<std::size_t>(i)] = static_cast<Real>(scale) * static_cast<Real>(0.01) * static_cast<Real>(i + 1);
                }
            };
            init(history.uPrev(), /*scale=*/1.0);
            init(history.uPrev2(), /*scale=*/1.0);
            history.resetCurrentToPrevious();

            auto base_integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
            systems::TransientSystem transient(sys, std::move(base_integrator));

            timestepping::TimeLoopOptions loop_opts;
            loop_opts.t0 = 0.0;
            loop_opts.t_end = 3.0 * dt;
            loop_opts.dt = dt;
            loop_opts.max_steps = 3;
            loop_opts.scheme = timestepping::SchemeKind::GeneralizedAlpha;
            loop_opts.generalized_alpha_rho_inf = 0.5;
            loop_opts.newton.residual_op = "op";
            loop_opts.newton.jacobian_op = "op";
            loop_opts.newton.max_iterations = 12;
            loop_opts.newton.abs_tolerance = 1e-12;
            loop_opts.newton.rel_tolerance = 1e-10;

            timestepping::TimeLoop loop(loop_opts);

            int nonconverged_steps = 0;
            std::vector<timestepping::NewtonReport> nonlinear_reports;
            timestepping::TimeLoopCallbacks callbacks;
            callbacks.on_nonlinear_done =
                [&nonconverged_steps, &nonlinear_reports](const timestepping::TimeHistory&,
                                                          const timestepping::NewtonReport& nr) {
                if (!nr.converged) {
                    ++nonconverged_steps;
                }
                nonlinear_reports.push_back(nr);
            };

            timestepping::TimeLoopReport rep{};
            try {
                rep = loop.run(transient, factory, *linear, history, callbacks);
            } catch (const FEException& e) {
                ADD_FAILURE() << "Rank " << rank << ": TimeLoop threw FEException: " << e.what();
                return;
            } catch (const std::exception& e) {
                ADD_FAILURE() << "Rank " << rank << ": TimeLoop threw std::exception: " << e.what();
                return;
            }

            EXPECT_TRUE(rep.success);
            EXPECT_NEAR(rep.final_time, loop_opts.t_end, 1e-12);
            EXPECT_EQ(nonconverged_steps, 0);
            EXPECT_FALSE(nonlinear_reports.empty());
            EXPECT_GE(nonlinear_reports.size(), 3u);

            bool saw_collective_activity = false;
            bool saw_blockschur_report = false;
            for (const auto& nr : nonlinear_reports) {
                EXPECT_TRUE(nr.converged);
                EXPECT_TRUE(nr.linear.converged);
                EXPECT_GE(nr.linear.iterations, 0);
                EXPECT_TRUE(std::isfinite(nr.linear.initial_residual_norm));
                EXPECT_TRUE(std::isfinite(nr.linear.final_residual_norm));
                EXPECT_TRUE(std::isfinite(nr.linear.relative_residual));
                saw_collective_activity =
                    saw_collective_activity || (nr.linear.collective_calls > 0u);

                if (nr.linear.blockschur_outer_iterations > 0) {
                    saw_blockschur_report = true;
                    EXPECT_GT(nr.linear.blockschur_primary_solve_calls, 0);
                    EXPECT_GE(nr.linear.blockschur_primary_iterations, 0);
                    EXPECT_GT(nr.linear.blockschur_schur_solve_calls, 0);
                    EXPECT_GE(nr.linear.blockschur_schur_iterations, 0);
                    // This is a cumulative cycle count: one momentum solve
                    // can execute more than one restarted GMRES cycle.
                    EXPECT_GE(nr.linear.blockschur_primary_restart_cycles, 0);
                    EXPECT_GE(nr.linear.blockschur_schur_setup_time_seconds, 0.0);
                    EXPECT_GE(nr.linear.blockschur_schur_solve_time_seconds, 0.0);
                    EXPECT_GE(nr.linear.blockschur_collective_calls_max_per_outer, 0u);
                    EXPECT_GE(nr.linear.blockschur_collective_time_max_per_outer, 0.0);
                }
            }
            EXPECT_TRUE(saw_collective_activity);
            EXPECT_TRUE(saw_blockschur_report);
        }
    };

    run_case(/*deterministic_mode=*/true, /*overlap_communication=*/false);
    run_case(/*deterministic_mode=*/true, /*overlap_communication=*/true);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     CandidateStageObserverRankFailureRollsBackCollectively)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with 2+ MPI ranks to enable this test";
    }

    const int n_cells = size;
    auto mesh = std::make_shared<StripQuadMeshAccess>(
        n_cells, rank, size);
    const auto space = spaces::Space(
        spaces::SpaceType::H1,
        ElementType::Quad4,
        /*order=*/1,
        /*components=*/1);
    ASSERT_TRUE(space);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{.name = "u",
                           .space = space,
                           .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    (void)systems::installFormulation(
        sys, "op", {u_field}, (u.dt(1) * v + u * v).dx());

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy =
        GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering =
        dofs::GlobalNumberingMode::DenseGlobalIds;
    setup_opts.dof_options.ownership =
        dofs::OwnershipStrategy::LowestRank;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override =
        buildStripTopology(n_cells, rank, size);
    sys.setup(setup_opts, inputs);
    ASSERT_TRUE(sys.isSetup());

    const GlobalIndex n_dofs = sys.dofHandler().getNumDofs();
    auto permutation = getFsilsDofPermutation(
        sys, /*dof_per_node=*/1, setup_opts.dof_options);
    ASSERT_TRUE(permutation);

    backends::FsilsFactory factory(
        /*dof_per_node=*/1, permutation, comm);
    auto linear = factory.createLinearSolver(
        fsilsGmresDiagOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    history.uPrev().zero();
    history.uPrev2().zero();
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    timestepping::TimeLoopOptions loop_opts;
    loop_opts.t0 = 0.0;
    loop_opts.t_end = dt;
    loop_opts.dt = dt;
    loop_opts.max_steps = 1;
    loop_opts.scheme = timestepping::SchemeKind::BackwardEuler;
    loop_opts.newton.residual_op = "op";
    loop_opts.newton.jacobian_op = "op";
    loop_opts.newton.max_iterations = 4;
    loop_opts.newton.abs_tolerance = 1e-12;
    loop_opts.newton.rel_tolerance = 0.0;

    timestepping::TimeLoop loop(loop_opts);
    bool staged = false;
    bool observation_shape_ok = false;
    int candidate_calls = 0;
    int discard_calls = 0;
    int commit_calls = 0;
    int accepted_calls = 0;
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_candidate_stage =
        [&](const timestepping::CandidateStageObservation& observation) {
            ++candidate_calls;
            staged = true;
            observation_shape_ok =
                observation.state_vector != nullptr &&
                observation.rate_vector != nullptr &&
                observation.time_level.derivative_fields.size() == 1u &&
                observation.time_level.derivative_fields.front() == u_field;
            if (rank == 0) {
                throw systems::InvalidStateException(
                    "rank-zero candidate-stage observer failure");
            }
        };
    callbacks.on_step_candidate_discarded =
        [&](timestepping::TimeHistory&) {
            ++discard_calls;
            staged = false;
        };
    callbacks.on_step_commit_ready =
        [&](timestepping::TimeHistory&) { ++commit_calls; };
    callbacks.on_step_accepted =
        [&](timestepping::TimeHistory&) { ++accepted_calls; };

    bool caught = false;
    std::string caught_message;
    try {
        (void)loop.run(
            transient, factory, *linear, history, callbacks);
    } catch (const FEException& error) {
        caught = true;
        caught_message = error.what();
    }

    const bool has_local_failure =
        caught_message.find(
            "rank-zero candidate-stage observer failure") !=
        std::string::npos;
    const bool has_remote_failure =
        caught_message.find(
            "candidate-stage observer failed on another active FE "
            "communicator rank") != std::string::npos;
    const std::array<int, 9> local_counts{{
        caught ? 1 : 0,
        candidate_calls,
        discard_calls,
        commit_calls,
        accepted_calls,
        staged ? 1 : 0,
        observation_shape_ok ? 1 : 0,
        has_local_failure ? 1 : 0,
        has_remote_failure ? 1 : 0,
    }};
    std::array<int, 9> global_counts{};
    MPI_Allreduce(local_counts.data(),
                  global_counts.data(),
                  static_cast<int>(local_counts.size()),
                  MPI_INT,
                  MPI_SUM,
                  comm);

    EXPECT_EQ(global_counts[0], size);
    EXPECT_EQ(global_counts[1], size);
    EXPECT_EQ(global_counts[2], size);
    EXPECT_EQ(global_counts[3], 0);
    EXPECT_EQ(global_counts[4], 0);
    EXPECT_EQ(global_counts[5], 0);
    EXPECT_EQ(global_counts[6], size);
    EXPECT_EQ(global_counts[7], 1);
    EXPECT_EQ(global_counts[8], size - 1);
    EXPECT_DOUBLE_EQ(history.time(), 0.0);
    EXPECT_EQ(history.stepIndex(), 0);
#endif
}

#if defined(FE_HAS_FSILS)
void setupCandidateStrip(systems::FESystem& sys, MPI_Comm comm, systems::SetupOptions& setup_opts)
{
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    const int n_cells = size;
    const auto space = spaces::Space(
        spaces::SpaceType::H1,
        ElementType::Quad4,
        /*order=*/1,
        /*components=*/1);
    ASSERT_TRUE(space);

    const auto u_field = sys.addField(
        systems::FieldSpec{.name = "u",
                           .space = space,
                           .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    (void)systems::installFormulation(
        sys, "op", {u_field}, (u.dt(1) * v + u * v).dx());

    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy =
        GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering =
        dofs::GlobalNumberingMode::DenseGlobalIds;
    setup_opts.dof_options.ownership =
        dofs::OwnershipStrategy::LowestRank;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override =
        buildStripTopology(n_cells, rank, size);
    sys.setup(setup_opts, inputs);
}
#endif

TEST(TimeLoopFsilsConvergenceMPI, RankLocalInadmissibleEndpointRestoresAllRanks)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled";
#else
    const auto comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with at least two MPI ranks";
    }
    const int n_cells = size;
    auto mesh = std::make_shared<StripQuadMeshAccess>(
        n_cells, rank, size);
    systems::FESystem sys(mesh);
    systems::SetupOptions setup_opts;
    setupCandidateStrip(sys, comm, setup_opts);
    ASSERT_TRUE(sys.isSetup());

    const GlobalIndex n_dofs = sys.dofHandler().getNumDofs();
    auto permutation = getFsilsDofPermutation(
        sys, /*dof_per_node=*/1, setup_opts.dof_options);
    ASSERT_TRUE(static_cast<bool>(permutation));

    backends::FsilsFactory factory(
        /*dof_per_node=*/1, permutation, comm);
    auto linear = factory.createLinearSolver(
        fsilsGmresDiagOptions());
    ASSERT_TRUE(static_cast<bool>(linear));

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    history.uPrev().zero();
    history.uPrev2().zero();
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    using Point = timestepping::NewtonOptions::StateSynchronizationPoint;
    timestepping::TimeLoopOptions options;
    options.scheme = timestepping::SchemeKind::GeneralizedAlpha;
    options.t_end = dt;
    options.dt = dt;
    options.newton.residual_op = "op";
    options.newton.jacobian_op = "op";
    options.step_controller = std::make_shared<RecordingFinalCandidateGateController>();
    int endpoint_calls = 0;
    int restored = 0;
    options.newton.synchronize_state =
        [&](const systems::SystemStateView&, Point point) {
            if (point == Point::RestoredProjectedTimeStepState) {
                ++restored;
            }
            if (point == Point::EndpointCandidateState && ++endpoint_calls == 1 && rank == 0) {
                throw InadmissibleGeneratedGeometry("trial cut support exceeds its path bound");
            }
        };
    int rejected = 0;
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_step_rejected = [&](const timestepping::TimeHistory& state,
                                     timestepping::StepRejectReason reason,
                                     const timestepping::NewtonReport&) {
        ++rejected;
        EXPECT_EQ(reason, timestepping::StepRejectReason::CutTopologyChanged);
        EXPECT_EQ(restored, 1);
        EXPECT_EQ(state.stepIndex(), 0);
    };
    const auto report = timestepping::TimeLoop(options).run(transient, factory, *linear, history, callbacks);
    EXPECT_TRUE(report.success) << report.message;
    EXPECT_EQ(report.steps_taken, 1);
    EXPECT_EQ(rejected, 1);
    EXPECT_EQ(endpoint_calls, 2);

    // A structural error on a peer takes precedence over a locally
    // retryable geometry. Every rank restores the accepted endpoint first.
    options.t0 = dt;
    options.t_end = 2 * dt;
    options.newton.synchronize_state = [&](const systems::SystemStateView&, Point point) {
        if (point == Point::RestoredProjectedTimeStepState) {
            ++restored;
        }
        if (point == Point::EndpointCandidateState) {
            if (rank == 0) {
                throw InadmissibleGeneratedGeometry("trial cut support exceeds its path bound");
            }
            throw std::runtime_error("invalid endpoint configuration");
        }
    };
    EXPECT_THROW(timestepping::TimeLoop(options).run(transient, factory, *linear, history, callbacks),
                 std::exception);
    EXPECT_EQ(restored, 2);
    EXPECT_EQ(rejected, 1);
    EXPECT_EQ(history.stepIndex(), 1);
    EXPECT_DOUBLE_EQ(history.time(), dt);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     FinalCandidateGateRankLocalCutRetriesCollectivelyBeforeCommit)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with 2+ MPI ranks to enable this test";
    }

    auto all_ranks_ready = [comm](bool local_ready) {
        const int local_value = local_ready ? 1 : 0;
        int global_value = 0;
        MPI_Allreduce(&local_value,
                      &global_value,
                      1,
                      MPI_INT,
                      MPI_MIN,
                      comm);
        return global_value != 0;
    };

    // Reuse the distributed scalar strip problem from the candidate-stage
    // observer rollback regression above.  Only rank zero rejects the first
    // projected endpoint; TimeLoop must turn that into one communicator-wide
    // retry before any controller acceptance or commit callback.
    const int n_cells = size;
    auto mesh = std::make_shared<StripQuadMeshAccess>(
        n_cells, rank, size);
    systems::FESystem sys(mesh);
    systems::SetupOptions setup_opts;
    setupCandidateStrip(sys, comm, setup_opts);
    ASSERT_TRUE(all_ranks_ready(sys.isSetup()));

    const GlobalIndex n_dofs = sys.dofHandler().getNumDofs();
    auto permutation = getFsilsDofPermutation(
        sys, /*dof_per_node=*/1, setup_opts.dof_options);
    ASSERT_TRUE(all_ranks_ready(static_cast<bool>(permutation)));

    backends::FsilsFactory factory(
        /*dof_per_node=*/1, permutation, comm);
    auto linear = factory.createLinearSolver(
        fsilsGmresDiagOptions());
    ASSERT_TRUE(all_ranks_ready(static_cast<bool>(linear)));

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    history.uPrev().zero();
    history.uPrev2().zero();
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    auto controller =
        std::make_shared<RecordingFinalCandidateGateController>();
    timestepping::TimeLoopOptions loop_opts;
    loop_opts.t0 = 0.0;
    loop_opts.t_end = dt;
    loop_opts.dt = dt;
    loop_opts.max_steps = 1;
    loop_opts.scheme = timestepping::SchemeKind::BackwardEuler;
    loop_opts.newton.residual_op = "op";
    loop_opts.newton.jacobian_op = "op";
    loop_opts.newton.max_iterations = 4;
    loop_opts.newton.abs_tolerance = 1e-12;
    loop_opts.newton.rel_tolerance = 0.0;
    loop_opts.step_controller = controller;

    int step_start_calls = 0;
    int gate_calls = 0;
    int local_cut_returns = 0;
    int discard_calls = 0;
    int rejected_callback_calls = 0;
    int dt_update_calls = 0;
    int commit_calls = 0;
    int accepted_callback_calls = 0;
    int lifecycle_errors = 0;
    bool pending_candidate = false;

    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_step_start =
        [&](const timestepping::TimeHistory& observed_history) {
            ++step_start_calls;
            if (observed_history.stepIndex() != 0 ||
                std::abs(observed_history.time()) > 1e-12) {
                ++lifecycle_errors;
            }
        };
    callbacks.on_step_candidate_ready =
        [&](timestepping::TimeHistory& observed_history,
            const timestepping::NewtonReport& report)
            -> std::optional<timestepping::StepRejectReason> {
            ++gate_calls;
            if (!report.converged || pending_candidate ||
                observed_history.stepIndex() != 0 ||
                std::abs(observed_history.time()) > 1e-12 ||
                controller->accepted_calls != 0 || commit_calls != 0) {
                ++lifecycle_errors;
            }
            pending_candidate = true;

            if (gate_calls == 1) {
                if (controller->rejected_calls != 0 ||
                    discard_calls != 0 ||
                    rejected_callback_calls != 0 ||
                    dt_update_calls != 0) {
                    ++lifecycle_errors;
                }
                if (rank == 0) {
                    ++local_cut_returns;
                    return timestepping::StepRejectReason::CutTopologyChanged;
                }
                return std::nullopt;
            }

            if (gate_calls != 2 || controller->rejected_calls != 1 ||
                discard_calls != 1 || rejected_callback_calls != 1 ||
                dt_update_calls != 1) {
                ++lifecycle_errors;
            }
            return std::nullopt;
        };
    callbacks.on_step_candidate_discarded =
        [&](timestepping::TimeHistory&) {
            ++discard_calls;
            if (!pending_candidate || gate_calls != 1 ||
                controller->accepted_calls != 0 ||
                controller->rejected_calls != 0 || commit_calls != 0) {
                ++lifecycle_errors;
            }
            pending_candidate = false;
        };
    callbacks.on_step_rejected =
        [&](const timestepping::TimeHistory& observed_history,
            timestepping::StepRejectReason reason,
            const timestepping::NewtonReport& report) {
            ++rejected_callback_calls;
            if (reason !=
                    timestepping::StepRejectReason::CutTopologyChanged ||
                !report.converged || pending_candidate ||
                discard_calls != 1 || controller->rejected_calls != 0 ||
                controller->accepted_calls != 0 || commit_calls != 0 ||
                observed_history.stepIndex() != 0 ||
                std::abs(observed_history.time()) > 1e-12) {
                ++lifecycle_errors;
            }
        };
    callbacks.on_dt_updated =
        [&](double old_dt,
            double new_dt,
            int step_index,
            int attempt_index) {
            ++dt_update_calls;
            if (std::abs(old_dt - dt) > 1e-12 ||
                std::abs(new_dt - dt) > 1e-12 || step_index != 0 ||
                attempt_index != 0 || controller->rejected_calls != 1 ||
                controller->accepted_calls != 0 || commit_calls != 0) {
                ++lifecycle_errors;
            }
        };
    callbacks.on_step_commit_ready =
        [&](timestepping::TimeHistory& observed_history) {
            ++commit_calls;
            if (!pending_candidate || gate_calls != 2 ||
                discard_calls != 1 || rejected_callback_calls != 1 ||
                controller->rejected_calls != 1 ||
                controller->accepted_calls != 1 ||
                accepted_callback_calls != 0 ||
                observed_history.stepIndex() != 0) {
                ++lifecycle_errors;
            }
            pending_candidate = false;
        };
    callbacks.on_step_accepted =
        [&](timestepping::TimeHistory& observed_history) {
            ++accepted_callback_calls;
            if (pending_candidate || commit_calls != 1 ||
                controller->accepted_calls != 1 ||
                observed_history.stepIndex() != 1 ||
                std::abs(observed_history.time() - dt) > 1e-12) {
                ++lifecycle_errors;
            }
        };

    timestepping::TimeLoopReport report;
    report.success = false;
    bool caught = false;
    try {
        timestepping::TimeLoop loop(loop_opts);
        report = loop.run(
            transient, factory, *linear, history, callbacks);
    } catch (...) {
        caught = true;
    }

    enum CountIndex : std::size_t {
        DidNotThrow,
        ReportSucceeded,
        ReportTookOneStep,
        ReportReachedEndTime,
        HistoryAcceptedOneStep,
        GateCalls,
        LocalCutReturns,
        DiscardCalls,
        RejectedCallbackCalls,
        DtUpdateCalls,
        StepStartCalls,
        CommitCalls,
        AcceptedCallbackCalls,
        ControllerRejectedCalls,
        ControllerAcceptedCalls,
        ControllerRejectionMetadataOk,
        ControllerAcceptanceMetadataOk,
        LifecycleErrors,
        PendingCandidates,
        Count
    };
    std::array<int, Count> local_counts{{
        caught ? 0 : 1,
        report.success ? 1 : 0,
        report.steps_taken == 1 ? 1 : 0,
        std::abs(report.final_time - dt) <= 1e-12 ? 1 : 0,
        history.stepIndex() == 1 &&
                std::abs(history.time() - dt) <= 1e-12
            ? 1
            : 0,
        gate_calls,
        local_cut_returns,
        discard_calls,
        rejected_callback_calls,
        dt_update_calls,
        step_start_calls,
        commit_calls,
        accepted_callback_calls,
        controller->rejected_calls,
        controller->accepted_calls,
        controller->rejected_attempt == 0 &&
                controller->rejected_step == 0 &&
                controller->rejected_info_converged &&
                controller->rejected_for_cut_topology
            ? 1
            : 0,
        controller->accepted_attempt == 1 &&
                controller->accepted_step == 0 &&
                controller->accepted_info_converged
            ? 1
            : 0,
        lifecycle_errors,
        pending_candidate ? 1 : 0,
    }};
    std::array<int, Count> global_counts{};
    MPI_Allreduce(local_counts.data(),
                  global_counts.data(),
                  static_cast<int>(local_counts.size()),
                  MPI_INT,
                  MPI_SUM,
                  comm);

    EXPECT_EQ(global_counts[DidNotThrow], size);
    EXPECT_EQ(global_counts[ReportSucceeded], size);
    EXPECT_EQ(global_counts[ReportTookOneStep], size);
    EXPECT_EQ(global_counts[ReportReachedEndTime], size);
    EXPECT_EQ(global_counts[HistoryAcceptedOneStep], size);
    EXPECT_EQ(global_counts[GateCalls], 2 * size);
    EXPECT_EQ(global_counts[LocalCutReturns], 1);
    EXPECT_EQ(global_counts[DiscardCalls], size);
    EXPECT_EQ(global_counts[RejectedCallbackCalls], size);
    EXPECT_EQ(global_counts[DtUpdateCalls], size);
    EXPECT_EQ(global_counts[StepStartCalls], 2 * size);
    EXPECT_EQ(global_counts[CommitCalls], size);
    EXPECT_EQ(global_counts[AcceptedCallbackCalls], size);
    EXPECT_EQ(global_counts[ControllerRejectedCalls], size);
    EXPECT_EQ(global_counts[ControllerAcceptedCalls], size);
    EXPECT_EQ(global_counts[ControllerRejectionMetadataOk], size);
    EXPECT_EQ(global_counts[ControllerAcceptanceMetadataOk], size);
    EXPECT_EQ(global_counts[LifecycleErrors], 0);
    EXPECT_EQ(global_counts[PendingCandidates], 0);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     RankLocalConstraintRefreshReinitializesJacobianCollectively)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size != 2) {
        GTEST_SKIP() << "Run with exactly 2 MPI ranks to enable this test";
    }

    auto mesh = std::make_shared<RankLocalOwnedQuadMeshAccess>(rank);
    const auto space = spaces::Space(spaces::SpaceType::H1,
                                     ElementType::Quad4,
                                     /*order=*/1,
                                     /*components=*/1);
    ASSERT_TRUE(space);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{.name = "u",
                           .space = space,
                           .components = 1});
    sys.addOperator("op");

    const auto u =
        forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    (void)systems::installFormulation(
        sys, "op", {u_field}, (u * v).dx());

    auto mpc_state = std::make_shared<RankZeroMpcState>();
    sys.addSystemConstraint(std::make_unique<RankZeroSwitchingMpc>(
        rank, u_field, mpc_state));

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy =
        GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering =
        dofs::GlobalNumberingMode::OwnerContiguous;
    setup_opts.dof_options.ownership =
        dofs::OwnershipStrategy::CellOwner;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = buildRankLocalOwnedQuadTopology(rank);
    ASSERT_NO_THROW(sys.setup(setup_opts, inputs));
    ASSERT_TRUE(sys.isSetup());

    EXPECT_EQ(sys.constraints().numConstraints(), rank == 0 ? 1u : 0u);
    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 4 * size);

    backends::FsilsFactory factory(
        /*dof_per_node=*/1, sys.dofPermutation(), comm);
    auto inner_linear =
        factory.createLinearSolver(fsilsGmresDiagOptions());
    ASSERT_TRUE(inner_linear);

    // Allocate history before a distributed matrix exists, then repack it
    // after Newton configures the FSILS owned-row layout.
    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    history.setTime(0.0);
    history.setDt(0.1);
    history.setPrevDt(0.1);
    history.setStepIndex(0);
    auto fill_one = [](backends::GenericVector& vector) {
        auto values = vector.localSpan();
        std::fill(values.begin(), values.end(), Real{1});
    };
    fill_one(history.uPrev());
    fill_one(history.uPrev2());
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    using SyncPoint =
        timestepping::NewtonOptions::StateSynchronizationPoint;
    timestepping::NewtonWorkspace workspace;
    int line_search_trial_callbacks = 0;
    int restored_callbacks = 0;
    bool trial_semantics_active = false;
    bool trial_revision_recorded = false;
    bool restored_revision_recorded = false;
    bool accepted_trial_sync_observed = false;
    std::uint64_t trial_revision = 0;
    std::uint64_t restored_revision = 0;
    std::uint64_t trial_layout_revision = 0;
    const backends::GenericMatrix* trial_jacobian = nullptr;

    const auto base_revision = sys.sparsityPatternRevision();
    timestepping::NewtonOptions newton_opts;
    newton_opts.residual_op = "op";
    newton_opts.jacobian_op = "op";
    newton_opts.max_iterations = 1;
    newton_opts.abs_tolerance = 0.0;
    newton_opts.rel_tolerance = 0.0;
    newton_opts.step_tolerance = 0.0;
    newton_opts.stagnation_tolerance = 0.0;
    newton_opts.assemble_both_when_possible = false;
    newton_opts.use_line_search = true;
    newton_opts.line_search_max_iterations = 1;
    newton_opts.line_search_alpha_min = 1.0;
    newton_opts.line_search_shrink = 0.5;
    newton_opts.line_search_fail_on_no_reduction = true;
    newton_opts.synchronize_state =
        [&](const systems::SystemStateView&, SyncPoint point) {
            if (point == SyncPoint::LineSearchTrialResidual) {
                ++line_search_trial_callbacks;
                if (!trial_semantics_active) {
                    trial_semantics_active = true;
                    mpc_state->reverse = true;
                    mpc_state->inhomogeneity = Real{100};
                    // All ranks enter the rebuild even though only rank zero
                    // contributes an affine line.
                    sys.rebuildConstraintState();
                    trial_revision = sys.sparsityPatternRevision();
                    trial_revision_recorded = true;
                }
                return;
            }

            if (point == SyncPoint::AcceptedNonlinearState &&
                trial_semantics_active) {
                accepted_trial_sync_observed = true;
                trial_jacobian = workspace.jacobian.get();
                const auto view = workspace.jacobian->createAssemblyView();
                trial_layout_revision = view->matrixLayoutRevision();
                return;
            }

            if (point == SyncPoint::RestoredNonlinearState) {
                ++restored_callbacks;
                if (trial_semantics_active) {
                    trial_semantics_active = false;
                    mpc_state->reverse = false;
                    mpc_state->inhomogeneity = Real{0};
                    // The first restored pass rebuilds the accepted
                    // constraint set; the fixed-point callback is a no-op.
                    sys.rebuildConstraintState();
                    restored_revision = sys.sparsityPatternRevision();
                    restored_revision_recorded = true;
                }
            }
        };

    timestepping::NewtonSolver newton(newton_opts);
    newton.allocateWorkspace(sys, factory, workspace);
    ASSERT_NE(workspace.jacobian, nullptr);
    const auto* initial_jacobian = workspace.jacobian.get();
    const auto initial_layout_revision =
        workspace.jacobian->createAssemblyView()->matrixLayoutRevision();
    history.repack(factory);
    const std::vector<Real> accepted_base_state(
        history.u().localSpan().begin(),
        history.u().localSpan().end());

    ScalingLinearSolver ascent_solver(*inner_linear, Real{-1});
    timestepping::NewtonReport report{};
    ASSERT_NO_THROW(report = newton.solveStep(
                        transient,
                        ascent_solver,
                        /*solve_time=*/history.dt(),
                        history,
                        workspace));

    EXPECT_FALSE(report.converged);
    EXPECT_EQ(report.iterations, 1);
    EXPECT_TRUE(report.linear.converged);
    EXPECT_TRUE(trial_revision_recorded);
    EXPECT_TRUE(restored_revision_recorded);
    EXPECT_TRUE(accepted_trial_sync_observed);
    ASSERT_NE(trial_jacobian, nullptr);
    EXPECT_EQ(trial_jacobian, initial_jacobian)
        << "A compatible distributed refresh should retain matrix identity so "
           "existing vector layouts and bound references remain valid";
    EXPECT_GT(trial_layout_revision, initial_layout_revision)
        << "A rank-local sparsity change must advance the resolved-insertion "
           "layout generation on every communicator rank";

    // Only rank zero's lines change, but the constraint-structure refresh
    // is decided over the communicator (a slave row on one rank feeds master
    // rows owned by another), so every rank advances its pattern revision.
    EXPECT_GT(trial_revision, base_revision);
    EXPECT_GT(restored_revision, trial_revision);

    int trial_min = 0;
    int trial_max = 0;
    int restored_min = 0;
    int restored_max = 0;
    MPI_Allreduce(&line_search_trial_callbacks,
                  &trial_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&line_search_trial_callbacks,
                  &trial_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    MPI_Allreduce(&restored_callbacks,
                  &restored_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&restored_callbacks,
                  &restored_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    EXPECT_EQ(trial_min, 2);
    EXPECT_EQ(trial_max, 2);
    EXPECT_EQ(restored_min, 2);
    EXPECT_EQ(restored_max, 2);

    EXPECT_FALSE(trial_semantics_active);
    EXPECT_FALSE(mpc_state->reverse);
    EXPECT_DOUBLE_EQ(mpc_state->inhomogeneity, Real{0});
    EXPECT_EQ(sys.constraints().numConstraints(), rank == 0 ? 1u : 0u);
    if (rank == 0) {
        const auto slave = localVertexDof(sys, u_field, 0);
        const auto master = localVertexDof(sys, u_field, 1);
        const auto line = sys.constraints().getConstraint(slave);
        ASSERT_TRUE(line.has_value());
        EXPECT_DOUBLE_EQ(line->inhomogeneity, 0.0);
        ASSERT_EQ(line->entries.size(), 1u);
        EXPECT_EQ(line->entries.front().master_dof, master);
        EXPECT_DOUBLE_EQ(line->entries.front().weight, 1.0);
    }

    const auto final_state = history.u().localSpan();
    ASSERT_EQ(final_state.size(), accepted_base_state.size());
    for (std::size_t i = 0; i < final_state.size(); ++i) {
        EXPECT_DOUBLE_EQ(final_state[i], accepted_base_state[i]);
    }
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     PseudoTransientContinuationIncludesRankWithNoOwnedDtRows)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size != 2) {
        GTEST_SKIP() << "Run with exactly 2 MPI ranks to enable this test";
    }

    // Both ranks retain the same local cell topology, but cell-owner DOF
    // ownership assigns the sole cell and all four scalar rows to rank zero.
    // Rank one is therefore a real distributed FSILS participant with no
    // locally owned dt row.
    auto mesh = std::make_shared<StripQuadMeshAccess>(
        /*n_cells=*/1, rank, size);
    const auto space = spaces::Space(spaces::SpaceType::H1,
                                     ElementType::Quad4,
                                     /*order=*/1,
                                     /*components=*/1);
    ASSERT_TRUE(space);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{.name = "u",
                           .space = space,
                           .components = 1});
    sys.addOperator("op");

    const auto u =
        forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    const auto reaction = forms::FormExpr::constant(Real{1});
    const auto residual =
        (u.dt(1) * v + reaction * u * v).dx();
    (void)systems::installFormulation(
        sys, "op", {u_field}, residual);

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy =
        GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering =
        dofs::GlobalNumberingMode::OwnerContiguous;
    setup_opts.dof_options.ownership =
        dofs::OwnershipStrategy::CellOwner;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = buildStripTopology(
        /*n_cells=*/1, rank, size);
    ASSERT_NO_THROW(sys.setup(setup_opts, inputs));
    ASSERT_TRUE(sys.isSetup());

    const auto dt_fields = sys.timeDerivativeFields("op");
    ASSERT_EQ(dt_fields.size(), 1u);
    EXPECT_EQ(dt_fields.front(), u_field);
    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 4);

    backends::FsilsFactory factory(
        /*dof_per_node=*/1, sys.dofPermutation(), comm);
    auto linear = factory.createLinearSolver(
        fsilsGmresDiagOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    auto fill_one = [](backends::GenericVector& vector) {
        auto values = vector.localSpan();
        std::fill(values.begin(), values.end(), Real{1});
    };
    fill_one(history.uPrev());
    fill_one(history.uPrev2());
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    using SyncPoint =
        timestepping::NewtonOptions::StateSynchronizationPoint;
    int dt_only_jacobian_syncs = 0;
    int all_jacobian_syncs = 0;

    timestepping::NewtonOptions newton_opts;
    newton_opts.residual_op = "op";
    newton_opts.jacobian_op = "op";
    newton_opts.max_iterations = 1;
    newton_opts.abs_tolerance = 0.0;
    newton_opts.rel_tolerance = 0.0;
    newton_opts.step_tolerance = 0.0;
    newton_opts.stagnation_tolerance = 0.0;
    newton_opts.assemble_both_when_possible = false;
    newton_opts.use_line_search = false;
    newton_opts.pseudo_transient.enabled = true;
    newton_opts.pseudo_transient.activate_on_linear_failure = false;
    newton_opts.pseudo_transient.gamma_initial = 5.0;
    newton_opts.pseudo_transient.gamma_growth = 2.0;
    newton_opts.pseudo_transient.gamma_max = 100.0;
    newton_opts.pseudo_transient.max_linear_retries = 2;
    newton_opts.pseudo_transient.update_from_residual_ratio = false;
    newton_opts.synchronize_state =
        [&](const systems::SystemStateView& state, SyncPoint point) {
            if (point != SyncPoint::JacobianAssembly) {
                return;
            }
            ++all_jacobian_syncs;
            const auto* time = state.time_integration;
            if (time != nullptr &&
                time->time_derivative_term_weight == Real{1} &&
                time->non_time_derivative_term_weight == Real{0}) {
                ++dt_only_jacobian_syncs;
            }
        };

    timestepping::NewtonSolver newton(newton_opts);
    timestepping::NewtonWorkspace workspace;
    newton.allocateWorkspace(sys, factory, workspace);
    ASSERT_NE(workspace.jacobian, nullptr);
    ASSERT_NE(workspace.ptc_mass_lumped, nullptr);
    history.repack(factory);

    const auto* fsils_jacobian =
        dynamic_cast<const backends::FsilsMatrix*>(
            workspace.jacobian.get());
    ASSERT_NE(fsils_jacobian, nullptr);
    ASSERT_TRUE(fsils_jacobian->usesOwnedRowOperator());
    int locally_owned_dt_rows = 0;
    for (GlobalIndex dof = 0; dof < n_dofs; ++dof) {
        if (fsils_jacobian->ownsFeDofRow(dof)) {
            ++locally_owned_dt_rows;
        }
    }
    EXPECT_EQ(locally_owned_dt_rows, rank == 0 ? 4 : 0);

    int ownerless_rank_count = locally_owned_dt_rows == 0 ? 1 : 0;
    int global_ownerless_rank_count = 0;
    int global_owned_dt_rows = 0;
    MPI_Allreduce(&ownerless_rank_count,
                  &global_ownerless_rank_count,
                  1,
                  MPI_INT,
                  MPI_SUM,
                  comm);
    MPI_Allreduce(&locally_owned_dt_rows,
                  &global_owned_dt_rows,
                  1,
                  MPI_INT,
                  MPI_SUM,
                  comm);
    ASSERT_EQ(global_ownerless_rank_count, 1);
    ASSERT_EQ(global_owned_dt_rows, n_dofs);

    timestepping::NewtonReport report{};
    ASSERT_NO_THROW(report = newton.solveStep(
                        transient,
                        *linear,
                        /*solve_time=*/dt,
                        history,
                        workspace));

    EXPECT_FALSE(report.converged);
    EXPECT_EQ(report.iterations, 1);
    EXPECT_TRUE(report.linear.converged);
    EXPECT_GT(report.linear.collective_calls, 0u);
    EXPECT_TRUE(std::isfinite(report.residual_norm0));
    EXPECT_TRUE(std::isfinite(report.residual_norm));
    EXPECT_GT(report.residual_norm0, 0.0);
    // A nonzero always-on PTC shift deliberately prevents the one-step
    // linear reaction solve from being the exact unshifted Newton update.
    EXPECT_GT(report.residual_norm, 1e-8);
    EXPECT_LT(report.residual_norm, report.residual_norm0);

    int dt_sync_min = 0;
    int dt_sync_max = 0;
    int jacobian_sync_min = 0;
    int jacobian_sync_max = 0;
    MPI_Allreduce(&dt_only_jacobian_syncs,
                  &dt_sync_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&dt_only_jacobian_syncs,
                  &dt_sync_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    MPI_Allreduce(&all_jacobian_syncs,
                  &jacobian_sync_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&all_jacobian_syncs,
                  &jacobian_sync_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    EXPECT_EQ(dt_sync_min, 1);
    EXPECT_EQ(dt_sync_max, 1);
    EXPECT_EQ(jacobian_sync_min, 3);
    EXPECT_EQ(jacobian_sync_max, 3);

    // The global norm is collective.  It must be nonzero on both ranks even
    // though rank one contributed no local entry to the PTC diagonal loop.
    const auto lumped_norm = workspace.ptc_mass_lumped->norm();
    EXPECT_TRUE(std::isfinite(lumped_norm));
    EXPECT_GT(lumped_norm, 0.0);

    auto lumped_view =
        workspace.ptc_mass_lumped->createAssemblyView();
    ASSERT_NE(lumped_view, nullptr);
    int local_positive_lumped_entries = 0;
    for (GlobalIndex dof = 0; dof < n_dofs; ++dof) {
        if (!fsils_jacobian->ownsFeDofRow(dof)) {
            continue;
        }
        const auto value = lumped_view->getVectorEntry(dof);
        EXPECT_TRUE(std::isfinite(value));
        EXPECT_GT(value, Real{0});
        if (value > Real{0}) {
            ++local_positive_lumped_entries;
        }
    }
    int global_positive_lumped_entries = 0;
    MPI_Allreduce(&local_positive_lumped_entries,
                  &global_positive_lumped_entries,
                  1,
                  MPI_INT,
                  MPI_SUM,
                  comm);
    EXPECT_EQ(global_positive_lumped_entries, n_dofs);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     RankLocalExternalStateDiscontinuityRejectsCollectivelyAndRestores)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size != 2) {
        GTEST_SKIP() << "Run with exactly 2 MPI ranks to enable this test";
    }

    auto mesh = std::make_shared<RankLocalOwnedQuadMeshAccess>(rank);
    const auto space = spaces::Space(spaces::SpaceType::H1,
                                     ElementType::Quad4,
                                     /*order=*/1,
                                     /*components=*/1);
    ASSERT_TRUE(space);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{.name = "u",
                           .space = space,
                           .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    (void)systems::installFormulation(sys, "op", {u_field}, (u * v).dx());

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering =
        dofs::GlobalNumberingMode::OwnerContiguous;
    setup_opts.dof_options.ownership = dofs::OwnershipStrategy::CellOwner;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = buildRankLocalOwnedQuadTopology(rank);
    ASSERT_NO_THROW(sys.setup(setup_opts, inputs));
    ASSERT_TRUE(sys.isSetup());

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 4 * size);
    backends::FsilsFactory factory(
        /*dof_per_node=*/1, sys.dofPermutation(), comm);
    auto linear = factory.createLinearSolver(fsilsGmresDiagOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    auto fill_initial = [](backends::GenericVector& vector) {
        auto values = vector.localSpan();
        std::fill(values.begin(), values.end(), Real{1});
    };
    fill_initial(history.uPrev());
    fill_initial(history.uPrev2());
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    using SyncPoint =
        timestepping::NewtonOptions::StateSynchronizationPoint;
    const bool local_discontinuity = rank == 1;
    int outer_syncs = 0;
    int restored_syncs = 0;
    int discontinuity_checks = 0;
    timestepping::NewtonOptions newton_opts;
    newton_opts.residual_op = "op";
    newton_opts.jacobian_op = "op";
    newton_opts.max_iterations = 2;
    newton_opts.abs_tolerance = 1e-11;
    newton_opts.rel_tolerance = 0.0;
    newton_opts.use_line_search = false;
    newton_opts.external_state_fixed_point.enabled = true;
    newton_opts.external_state_fixed_point.max_iterations = 2;
    newton_opts.synchronize_state =
        [&](const systems::SystemStateView&, SyncPoint point) {
            if (point == SyncPoint::OuterFixedPointState) {
                ++outer_syncs;
            } else if (point == SyncPoint::RestoredOuterFixedPointState) {
                ++restored_syncs;
            }
        };
    newton_opts.external_state_discontinuity =
        [&](SyncPoint point) {
            EXPECT_EQ(point, SyncPoint::OuterFixedPointState);
            ++discontinuity_checks;
            return local_discontinuity;
        };

    timestepping::NewtonSolver newton(newton_opts);
    timestepping::NewtonWorkspace workspace;
    newton.allocateWorkspace(sys, factory, workspace);
    history.repack(factory);

    auto snapshot = [](const backends::GenericVector& vector) {
        const auto values = vector.localSpan();
        return std::vector<Real>(values.begin(), values.end());
    };
    const auto entry_u = snapshot(history.u());
    const auto entry_u_prev = snapshot(history.uPrev());
    const auto entry_u_prev2 = snapshot(history.uPrev2());

    timestepping::NewtonReport report{};
    ASSERT_NO_THROW(report = newton.solveStep(
                        transient,
                        *linear,
                        /*solve_time=*/dt,
                        history,
                        workspace));

    EXPECT_FALSE(report.converged);
    EXPECT_TRUE(report.external_state_discontinuity);
    EXPECT_EQ(report.outer_iterations, 1);
    EXPECT_EQ(report.inner_iterations_total, 0);
    EXPECT_EQ(report.iterations, 0);
    EXPECT_EQ(outer_syncs, 1);
    EXPECT_EQ(restored_syncs, 1);
    EXPECT_EQ(discontinuity_checks, 1);
    if (rank == 0) {
        EXPECT_FALSE(local_discontinuity);
    } else {
        EXPECT_TRUE(local_discontinuity);
    }

    const int local_reported =
        report.external_state_discontinuity ? 1 : 0;
    int reported_min = 0;
    int reported_max = 0;
    MPI_Allreduce(&local_reported,
                  &reported_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&local_reported,
                  &reported_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    EXPECT_EQ(reported_min, 1);
    EXPECT_EQ(reported_max, 1);

    EXPECT_EQ(snapshot(history.u()), entry_u);
    EXPECT_EQ(snapshot(history.uPrev()), entry_u_prev);
    EXPECT_EQ(snapshot(history.uPrev2()), entry_u_prev2);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     ConcurrentSplitSubcommunicatorsIsolateNewtonCollectives)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 4) {
        GTEST_SKIP() << "Run with exactly 4 MPI ranks to enable this test";
    }

    // Run two independent, concurrent two-rank Newton solves.  No world
    // collective is permitted below the split: color zero starts from the
    // exact solution and returns before a linear solve, while color one must
    // take a Newton update.  An accidental production MPI_COMM_WORLD
    // collective therefore either contaminates the color-local norm and
    // convergence assertions or blocks once the control paths diverge.
    const int color = world_rank / 2;
    MPI_Comm subcomm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &subcomm);
    ASSERT_NE(subcomm, MPI_COMM_NULL);
    struct SubcommunicatorGuard {
        MPI_Comm& communicator;
        ~SubcommunicatorGuard()
        {
            if (communicator != MPI_COMM_NULL) {
                MPI_Comm_free(&communicator);
            }
        }
    } subcomm_guard{subcomm};

    const int rank = mpiRank(subcomm);
    const int size = mpiSize(subcomm);
    ASSERT_EQ(size, 2);

    auto mesh = std::make_shared<RankLocalOwnedQuadMeshAccess>(rank);
    const auto space = spaces::Space(spaces::SpaceType::H1,
                                     ElementType::Quad4,
                                     /*order=*/1,
                                     /*components=*/1);
    ASSERT_TRUE(space);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{.name = "u",
                           .space = space,
                           .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    (void)systems::installFormulation(sys, "op", {u_field}, (u * v).dx());

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering =
        dofs::GlobalNumberingMode::OwnerContiguous;
    setup_opts.dof_options.ownership = dofs::OwnershipStrategy::CellOwner;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = subcomm;

    systems::SetupInputs inputs;
    inputs.topology_override = buildRankLocalOwnedQuadTopology(rank);
    ASSERT_NO_THROW(sys.setup(setup_opts, inputs));
    ASSERT_TRUE(sys.isSetup());

    int communicator_relation = MPI_UNEQUAL;
    MPI_Comm_compare(sys.activeMpiCommunicator(),
                     subcomm,
                     &communicator_relation);
    EXPECT_TRUE(communicator_relation == MPI_IDENT ||
                communicator_relation == MPI_CONGRUENT);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 4 * size);
    backends::FsilsFactory factory(
        /*dof_per_node=*/1, sys.dofPermutation(), subcomm);
    auto linear = factory.createLinearSolver(fsilsGmresDiagOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    const Real initial_value = color == 0 ? Real{0} : Real{1};
    auto fill_initial = [initial_value](backends::GenericVector& vector) {
        auto values = vector.localSpan();
        std::fill(values.begin(), values.end(), initial_value);
    };
    fill_initial(history.uPrev());
    fill_initial(history.uPrev2());
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    timestepping::NewtonOptions newton_opts;
    newton_opts.residual_op = "op";
    newton_opts.jacobian_op = "op";
    newton_opts.max_iterations = 2;
    newton_opts.abs_tolerance = 1e-11;
    newton_opts.rel_tolerance = 0.0;
    newton_opts.step_tolerance = 0.0;
    newton_opts.stagnation_tolerance = 0.0;
    newton_opts.use_line_search = false;

    timestepping::NewtonSolver newton(newton_opts);
    timestepping::NewtonWorkspace workspace;
    newton.allocateWorkspace(sys, factory, workspace);
    history.repack(factory);

    timestepping::NewtonReport report{};
    ASSERT_NO_THROW(report = newton.solveStep(
                        transient,
                        *linear,
                        /*solve_time=*/dt,
                        history,
                        workspace));
    EXPECT_TRUE(report.converged);
    if (color == 0) {
        EXPECT_EQ(report.iterations, 0);
        EXPECT_DOUBLE_EQ(report.residual_norm0, 0.0);
        EXPECT_DOUBLE_EQ(report.residual_norm, 0.0);
    } else {
        EXPECT_EQ(report.iterations, 1);
        EXPECT_GT(report.residual_norm0, 0.0);
        EXPECT_LT(report.residual_norm, report.residual_norm0);
        EXPECT_LE(report.residual_norm, newton_opts.abs_tolerance);
        EXPECT_TRUE(report.linear.converged);
        EXPECT_GT(report.linear.collective_calls, 0u);
    }
#endif
}

TEST(TimeLoopFsilsConvergenceMPI, DISABLED_GeneralizedAlphaMonolithicResistanceOutletsProbe)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    constexpr int n_cells = 4;
    if (size > n_cells) {
        GTEST_SKIP() << "Probe uses a fixed 4-cell strip; run with at most 4 MPI ranks";
    }

    auto sys = buildOutletCoupledTransientSystem(comm, rank, size, n_cells);
    ASSERT_TRUE(sys);
    ASSERT_TRUE(sys->isSetup());
    const auto* gauge_reg = sys->gaugeRegistryIfPresent();
    const std::size_t gauge_candidates = gauge_reg ? gauge_reg->candidates().size() : 0u;
    const std::size_t gauge_resolved = gauge_reg ? gauge_reg->resolvedModes().size() : 0u;

    const auto n_dofs = sys->dofHandler().getNumDofs();
    constexpr int dof_per_node = 3;

    dofs::DofDistributionOptions dof_options;
    dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    dof_options.my_rank = rank;
    dof_options.world_size = size;
    dof_options.mpi_comm = comm;

    auto perm = getFsilsDofPermutation(*sys, dof_per_node, dof_options);
    if (size > 1) {
        ASSERT_TRUE(perm) << "Failed to build FSILS permutation for outlet-coupled probe";
    }

    backends::FsilsFactory factory(dof_per_node, perm);
    auto linear = factory.createLinearSolver(fsilsBlockSchurOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(factory,
                                                       n_dofs,
                                                       /*history_depth=*/2,
                                                       /*allocate_second_order_state=*/false);
    const double dt = 0.05;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);

    auto init = [&](backends::GenericVector& vec, double scale) {
        auto s = vec.localSpan();
        ASSERT_EQ(static_cast<GlobalIndex>(s.size()), n_dofs);
        for (GlobalIndex i = 0; i < n_dofs; ++i) {
            const double sign = ((i % 3) == 1) ? -1.0 : 1.0;
            s[static_cast<std::size_t>(i)] =
                static_cast<Real>(scale * sign * 0.035 * static_cast<double>(i + 1));
        }
    };
    init(history.uPrev(), /*scale=*/1.0);
    init(history.uPrev2(), /*scale=*/0.9);
    history.resetCurrentToPrevious();

    auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(*sys, std::move(integrator));

    timestepping::TimeLoopOptions loop_opts;
    loop_opts.t0 = 0.0;
    loop_opts.t_end = dt;
    loop_opts.dt = dt;
    loop_opts.max_steps = 1;
    loop_opts.scheme = timestepping::SchemeKind::GeneralizedAlpha;
    loop_opts.generalized_alpha_rho_inf = 0.5;
    loop_opts.newton.residual_op = "op";
    loop_opts.newton.jacobian_op = "op";
    loop_opts.newton.max_iterations = 12;
    loop_opts.newton.abs_tolerance = 1e-12;
    loop_opts.newton.rel_tolerance = 1e-10;

    timestepping::TimeLoop loop(loop_opts);

    std::vector<timestepping::NewtonReport> nonlinear_reports;
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_nonlinear_done =
        [&nonlinear_reports](const timestepping::TimeHistory&,
                             const timestepping::NewtonReport& nr) {
            nonlinear_reports.push_back(nr);
        };

    timestepping::TimeLoopReport rep{};
    bool caught_exception = false;
    std::string caught_message{};
    try {
        rep = loop.run(transient, factory, *linear, history, callbacks);
    } catch (const FEException& e) {
        caught_exception = true;
        caught_message = e.what();
    }

    ASSERT_FALSE(nonlinear_reports.empty());
    if (rank == 0) {
        const auto& nr = nonlinear_reports.back();
        std::cout << "[mpi-gap-probe] ranks=" << size
                  << " has_gauge=" << (sys->hasGaugeRegistry() ? 1 : 0)
                  << " gauge_candidates=" << gauge_candidates
                  << " gauge_resolved=" << gauge_resolved
                  << " constraints=" << sys->constraints().numConstraints()
                  << " reports=" << nonlinear_reports.size()
                  << " caught=" << (caught_exception ? 1 : 0)
                  << " success=" << (rep.success ? 1 : 0)
                  << " converged=" << (nr.converged ? 1 : 0)
                  << " newton_iters=" << nr.iterations
                  << " linear_iters=" << nr.linear.iterations
                  << " linear_rel=" << nr.linear.relative_residual
                  << " outer=" << nr.linear.blockschur_outer_iterations
                  << " schur_iters=" << nr.linear.blockschur_schur_iterations
                  << " momentum_iters=" << nr.linear.blockschur_primary_iterations
                  << " residual=" << nr.residual_norm
                  << " message=\"" << rep.message << "\""
                  << " caught_message=\"" << caught_message << "\""
                  << std::endl;
    }

    EXPECT_TRUE(std::isfinite(nonlinear_reports.back().residual_norm));
    EXPECT_TRUE(std::isfinite(nonlinear_reports.back().linear.relative_residual));
#endif
}

TEST(TimeLoopFsilsConvergenceMPI, DISABLED_GeneralizedAlphaMonolithicRCROutletsProbe)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    constexpr int n_cells = 4;
    if (size > n_cells) {
        GTEST_SKIP() << "Probe uses a fixed 4-cell strip; run with at most 4 MPI ranks";
    }

    auto sys = buildOutletCoupledTransientSystemRCR(comm, rank, size, n_cells);
    ASSERT_TRUE(sys);
    ASSERT_TRUE(sys->isSetup());
    const auto* gauge_reg = sys->gaugeRegistryIfPresent();
    const std::size_t gauge_candidates = gauge_reg ? gauge_reg->candidates().size() : 0u;
    const std::size_t gauge_resolved = gauge_reg ? gauge_reg->resolvedModes().size() : 0u;

    const auto n_dofs = sys->dofHandler().getNumDofs();
    constexpr int dof_per_node = 3;

    dofs::DofDistributionOptions dof_options;
    dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    dof_options.my_rank = rank;
    dof_options.world_size = size;
    dof_options.mpi_comm = comm;

    auto perm = getFsilsDofPermutation(*sys, dof_per_node, dof_options);
    if (size > 1) {
        ASSERT_TRUE(perm) << "Failed to build FSILS permutation for outlet-coupled RCR probe";
    }

    backends::FsilsFactory factory(dof_per_node, perm);
    auto linear = factory.createLinearSolver(fsilsBlockSchurOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(factory,
                                                       n_dofs,
                                                       /*history_depth=*/2,
                                                       /*allocate_second_order_state=*/false);
    const double dt = 0.05;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);

    auto init = [&](backends::GenericVector& vec, double scale) {
        auto s = vec.localSpan();
        ASSERT_EQ(static_cast<GlobalIndex>(s.size()), n_dofs);
        for (GlobalIndex i = 0; i < n_dofs; ++i) {
            const double sign = ((i % 3) == 1) ? -1.0 : 1.0;
            s[static_cast<std::size_t>(i)] =
                static_cast<Real>(scale * sign * 0.035 * static_cast<double>(i + 1));
        }
    };
    init(history.uPrev(), /*scale=*/1.0);
    init(history.uPrev2(), /*scale=*/0.9);
    history.resetCurrentToPrevious();

    auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(*sys, std::move(integrator));

    timestepping::TimeLoopOptions loop_opts;
    loop_opts.t0 = 0.0;
    loop_opts.t_end = dt;
    loop_opts.dt = dt;
    loop_opts.max_steps = 1;
    loop_opts.scheme = timestepping::SchemeKind::GeneralizedAlpha;
    loop_opts.generalized_alpha_rho_inf = 0.5;
    loop_opts.newton.residual_op = "op";
    loop_opts.newton.jacobian_op = "op";
    loop_opts.newton.max_iterations = 12;
    loop_opts.newton.abs_tolerance = 1e-12;
    loop_opts.newton.rel_tolerance = 1e-10;

    timestepping::TimeLoop loop(loop_opts);

    std::vector<timestepping::NewtonReport> nonlinear_reports;
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_nonlinear_done =
        [&nonlinear_reports](const timestepping::TimeHistory&,
                             const timestepping::NewtonReport& nr) {
            nonlinear_reports.push_back(nr);
        };

    timestepping::TimeLoopReport rep{};
    bool caught_exception = false;
    std::string caught_message{};
    try {
        rep = loop.run(transient, factory, *linear, history, callbacks);
    } catch (const FEException& e) {
        caught_exception = true;
        caught_message = e.what();
    }

    ASSERT_FALSE(nonlinear_reports.empty());
    if (rank == 0) {
        const auto& nr = nonlinear_reports.back();
        std::cout << "[mpi-gap-probe-rcr] ranks=" << size
                  << " has_gauge=" << (sys->hasGaugeRegistry() ? 1 : 0)
                  << " gauge_candidates=" << gauge_candidates
                  << " gauge_resolved=" << gauge_resolved
                  << " constraints=" << sys->constraints().numConstraints()
                  << " reports=" << nonlinear_reports.size()
                  << " caught=" << (caught_exception ? 1 : 0)
                  << " success=" << (rep.success ? 1 : 0)
                  << " converged=" << (nr.converged ? 1 : 0)
                  << " newton_iters=" << nr.iterations
                  << " linear_iters=" << nr.linear.iterations
                  << " linear_rel=" << nr.linear.relative_residual
                  << " outer=" << nr.linear.blockschur_outer_iterations
                  << " schur_iters=" << nr.linear.blockschur_schur_iterations
                  << " momentum_iters=" << nr.linear.blockschur_primary_iterations
                  << " residual=" << nr.residual_norm
                  << " caught_message=\"" << caught_message << "\""
                  << std::endl;
        EXPECT_FALSE(caught_exception);
        EXPECT_TRUE(rep.success);
        EXPECT_TRUE(nr.converged);
        EXPECT_TRUE(nr.linear.converged);
    }
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     RankDivergentExplicitBorderedRecoveryFailsCollectivelyAndRestoresState)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    constexpr int n_cells = 4;
    if (size < 2 || size > n_cells) {
        GTEST_SKIP() << "Run with 2-4 MPI ranks to enable this test";
    }

    auto sys = buildOutletCoupledTransientSystemRCR(
        comm, rank, size, n_cells);
    ASSERT_TRUE(sys);
    ASSERT_TRUE(sys->isSetup());

    const auto n_dofs = sys->dofHandler().getNumDofs();
    constexpr int dof_per_node = 3;
    dofs::DofDistributionOptions dof_options;
    dof_options.global_numbering =
        dofs::GlobalNumberingMode::DenseGlobalIds;
    dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    dof_options.my_rank = rank;
    dof_options.world_size = size;
    dof_options.mpi_comm = comm;

    auto permutation =
        getFsilsDofPermutation(*sys, dof_per_node, dof_options);
    ASSERT_TRUE(permutation)
        << "Failed to build the distributed RCR test permutation";

    backends::FsilsFactory factory(dof_per_node, permutation);
    auto inner_linear =
        factory.createLinearSolver(fsilsGmresDiagOptions());
    ASSERT_TRUE(inner_linear);

    auto history = timestepping::TimeHistory::allocate(
        factory,
        n_dofs,
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    constexpr double dt = 0.05;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);
    history.uPrev().zero();
    history.uPrev2().zero();
    history.resetCurrentToPrevious();

    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(*sys, std::move(integrator));

    timestepping::NewtonOptions options;
    options.residual_op = "op";
    options.jacobian_op = "op";
    options.max_iterations = 1;
    options.abs_tolerance = 1e-14;
    options.rel_tolerance = 0.0;
    options.step_tolerance = 0.0;
    options.stagnation_tolerance = 0.0;
    options.use_line_search = false;

    timestepping::NewtonSolver newton(options);
    timestepping::NewtonWorkspace workspace;
    newton.allocateWorkspace(*sys, factory, workspace);
    history.repack(factory);

    auto snapshot = [](const backends::GenericVector& vector) {
        const auto values = vector.localSpan();
        return std::vector<Real>(values.begin(), values.end());
    };
    const auto entry_u = snapshot(history.u());
    const auto entry_u_prev = snapshot(history.uPrev());
    const auto entry_u_prev2 = snapshot(history.uPrev2());
    const auto entry_auxiliary = sys->checkpointAuxiliaryState();

    RankDivergentBorderedRecoveryLinearSolver scripted(
        *inner_linear, rank);
    bool caught = false;
    std::string caught_message;
    try {
        (void)newton.solveStep(
            transient,
            scripted,
            /*solve_time=*/dt,
            history,
            workspace);
    } catch (const FEException& error) {
        caught = true;
        caught_message = error.what();
    }

    const int local_caught = caught ? 1 : 0;
    int caught_min = 0;
    int caught_max = 0;
    int solve_calls_min = 0;
    int solve_calls_max = 0;
    MPI_Allreduce(&local_caught,
                  &caught_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&local_caught,
                  &caught_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    MPI_Allreduce(&scripted.solve_calls,
                  &solve_calls_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&scripted.solve_calls,
                  &solve_calls_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);

    EXPECT_EQ(caught_min, 1);
    EXPECT_EQ(caught_max, 1);
    EXPECT_NE(caught_message.find("bordered K^{-1}B solve did not converge"),
              std::string::npos)
        << caught_message;
    EXPECT_EQ(scripted.divergent_report_injections, 1);
    EXPECT_EQ(solve_calls_min, solve_calls_max);
    EXPECT_EQ(solve_calls_min, 4)
        << "All ranks must run the main solve, one bordered column solve, "
           "and both polish attempts";

    EXPECT_EQ(snapshot(history.u()), entry_u);
    EXPECT_EQ(snapshot(history.uPrev()), entry_u_prev);
    EXPECT_EQ(snapshot(history.uPrev2()), entry_u_prev2);
    EXPECT_EQ(sys->checkpointAuxiliaryState(), entry_auxiliary);
    ASSERT_NE(workspace.delta, nullptr);
    for (const auto value : workspace.delta->localSpan()) {
        EXPECT_EQ(value, Real{0});
    }
#endif
}

TEST(TimeLoopFsilsConvergenceMPI, StartupMassIncludesAPrescribedRateOnOneRank)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    const auto rank = mpiRank(MPI_COMM_WORLD);
    const auto ranks = mpiSize(MPI_COMM_WORLD);
    auto mesh = std::make_shared<RankLocalOwnedQuadMeshAccess>(rank);
    auto space = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    systems::FESystem system(mesh);
    const auto field = system.addField({.name = "u", .space = space, .components = 1});
    const auto u = forms::FormExpr::stateField(field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    system.addOperator("op");
    systems::installFormulation(system, "op", {field}, (u.dt(1) * v).dx());
    class Ramp final : public constraints::ISystemConstraint {
    public:
        explicit Ramp(bool owns_row) : owns_row_(owns_row) {}
        void apply(const systems::FESystem&, constraints::AffineConstraints& lines) override
        {
            if (owns_row_) {
                lines.addDirichlet(0, 0.0);
            }
        }
        bool updateValues(const systems::FESystem&, constraints::AffineConstraints& lines, double t, double) override
        {
            if (owns_row_) {
                lines.updateInhomogeneity(0, t);
            }
            return true;
        }
        bool isTimeDependent() const noexcept override { return true; }
        systems::SetupStorageRequirements storageRequirements() const noexcept override { return {}; }
    private:
        bool owns_row_;
    };
    system.addSystemConstraint(std::make_unique<Ramp>(rank == 0));
    systems::SetupOptions setup;
    setup.assembler_name = "StandardAssembler";
    setup.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup.dof_options.global_numbering = dofs::GlobalNumberingMode::OwnerContiguous;
    setup.dof_options.ownership = dofs::OwnershipStrategy::CellOwner;
    setup.dof_options.my_rank = rank;
    setup.dof_options.world_size = ranks;
    setup.dof_options.mpi_comm = MPI_COMM_WORLD;
    systems::SetupInputs inputs;
    inputs.topology_override = buildRankLocalOwnedQuadTopology(rank);
    system.setup(setup, inputs);
    backends::FsilsFactory factory(1);
    auto solver = factory.createLinearSolver(fsilsGmresDiagOptions());
    auto history = timestepping::TimeHistory::allocate(factory, system.dofHandler().getNumDofs(), 2);
    timestepping::TimeLoopOptions options;
    options.dt = options.t_end = 0.125;
    options.scheme = timestepping::SchemeKind::GeneralizedAlpha;
    options.generalized_alpha_rho_inf = 0.5;
    options.newton.residual_op = options.newton.jacobian_op = "op";
    systems::TransientSystem transient(system, std::make_shared<systems::BackwardDifferenceIntegrator>());
    const auto report = timestepping::TimeLoop(options).run(transient, factory, *solver, history);
    ASSERT_TRUE(report.success) << report.message;
    auto rate = history.uDot().createGhostedReadView();
    // On the constrained quad, the three free rows of the Q1 mass matrix
    // require two -1/2 edge neighbours and a +1/4 diagonally opposite value.
    std::vector<Real> observed;
    for (auto row : history.uDot().ownedGlobalRows()) {
        if (row == 0) {
            EXPECT_NEAR(rate->getVectorEntry(row), 1.0, 1e-12);
        } else {
            observed.push_back(rate->getVectorEntry(row));
        }
    }
    std::sort(observed.begin(), observed.end());
    const std::vector<Real> expected = rank == 0 ? std::vector<Real>{-0.5, -0.5, 0.25} : std::vector<Real>(4, 0.0);
    ASSERT_EQ(observed.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(observed[i], expected[i], 1e-11);
    }
#endif
}

TEST(TimeLoopFsilsConvergenceMPI, AdaptiveBdfEstimatesCountEachGlobalDofOnce)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    using namespace timestepping;
    const int rank = mpiRank(MPI_COMM_WORLD);
    const int ranks = mpiSize(MPI_COMM_WORLD);
    auto mesh = std::make_shared<RankLocalOwnedQuadMeshAccess>(rank);
    auto space = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    systems::FESystem system(mesh);
    const auto field = system.addField({.name = "u", .space = space, .components = 1});
    system.addOperator("op");
    const auto u = forms::FormExpr::stateField(field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    systems::installFormulation(system, "op", {field}, (u.dt(1) * v + u * v).dx());
    systems::SetupOptions setup;
    setup.assembler_name = "StandardAssembler";
    setup.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup.dof_options.global_numbering = dofs::GlobalNumberingMode::OwnerContiguous;
    setup.dof_options.ownership = dofs::OwnershipStrategy::CellOwner;
    setup.dof_options.my_rank = rank;
    setup.dof_options.world_size = ranks;
    setup.dof_options.mpi_comm = MPI_COMM_WORLD;
    systems::SetupInputs inputs;
    inputs.topology_override = buildRankLocalOwnedQuadTopology(rank);
    system.setup(setup, inputs);
    const auto n = system.dofHandler().getNumDofs();
    ASSERT_EQ(n, 4 * ranks);
    backends::FsilsFactory factory(1);
    auto solver = factory.createLinearSolver(fsilsGmresDiagOptions());
    auto history = TimeHistory::allocate(factory, n, 3);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        auto entries = history.uPrevK(k).localSpan();
        ASSERT_EQ(entries.size(), static_cast<std::size_t>(n));
        std::iota(entries.begin(), entries.end(), Real{1});
    }
    history.resetCurrentToPrevious();

    class Recorder final : public VSVO_BDF_Controller {
    public:
        using VSVO_BDF_Controller::VSVO_BDF_Controller;
        std::vector<StepAttemptInfo> attempts;
        StepDecision onAccepted(const StepAttemptInfo& step) override
        {
            attempts.push_back(step);
            return {.next_dt = step.dt, .next_order = 1};
        }
    };
    constexpr double dt = 0.125;
    VSVO_BDF_ControllerOptions control;
    control.abs_tol = 1.0;
    control.rel_tol = 0.0;
    control.initial_order = 1;
    control.max_order = 2;
    auto controller = std::make_shared<Recorder>(control);
    TimeLoopOptions options;
    options.dt = dt;
    options.t_end = 3 * dt;
    options.scheme = SchemeKind::VSVO_BDF;
    options.step_controller = controller;
    options.newton.residual_op = "op";
    options.newton.jacobian_op = "op";
    options.newton.abs_tolerance = 1e-12;
    options.newton.rel_tolerance = 0;
    systems::TransientSystem transient(system, std::make_shared<systems::BackwardDifferenceIntegrator>());
    const auto report = TimeLoop(options).run(transient, factory, *solver, history);
    ASSERT_TRUE(report.success) << report.message;
    ASSERT_EQ(controller->attempts.size(), 3u);

    // Each nodal value decays by BE's factor. The initial estimator uses
    // BE minus CN, and the subsequent estimators use divided differences.
    const double rms = std::sqrt((n + 1.0) * (2.0 * n + 1.0) / 6.0);
    const double be = 1.0 / (1.0 + dt);
    const double cn = (1.0 - dt / 2.0) / (1.0 + dt / 2.0);
    const double change = 1.0 - be;
    EXPECT_NEAR(controller->attempts[0].error_norm, (be - cn) * rms, 1e-10);
    EXPECT_NEAR(controller->attempts[1].error_norm, change * change * rms / 2.0, 1e-10);
    EXPECT_NEAR(controller->attempts[2].error_norm, be * change * change * rms / 2.0, 1e-10);
    EXPECT_NEAR(controller->attempts[2].error_norm_high, change * change * change * rms / 3.0, 1e-10);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI, FixedStepRejectsNonconvergedNewtonStep)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with 2+ MPI ranks to enable this test";
    }

    const int n_cells = size;
    auto mesh = std::make_shared<StripQuadMeshAccess>(n_cells, rank, size);
    const auto space = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, /*order=*/1, /*components=*/1);
    ASSERT_TRUE(space);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::TestFunction(*space, "v");
    const auto one = forms::FormExpr::constant(Real(1.0));
    const auto lambda = forms::FormExpr::constant(Real(1.0));
    const auto beta = forms::FormExpr::constant(Real(0.5));
    const auto residual = (u.dt(1) * v + lambda * u * v + beta * (one + u * u) * u * v).dx();

    (void)systems::installFormulation(sys, "op", {u_field}, residual);

    systems::SetupOptions setup_opts;
    setup_opts.assembler_name = "StandardAssembler";
    setup_opts.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    setup_opts.assembly_options.deterministic = true;
    setup_opts.assembly_options.overlap_communication = false;
    setup_opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    setup_opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    setup_opts.dof_options.my_rank = rank;
    setup_opts.dof_options.world_size = size;
    setup_opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = buildStripTopology(n_cells, rank, size);

    sys.setup(setup_opts, inputs);
    ASSERT_TRUE(sys.isSetup());

    const GlobalIndex n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_TRUE(inputs.topology_override.has_value());
    const GlobalIndex n_nodes = inputs.topology_override->n_vertices;
    ASSERT_EQ(n_dofs, n_nodes);

    constexpr int dof_per_node = 1;
    auto perm = getFsilsDofPermutation(sys, dof_per_node, setup_opts.dof_options);
    if (size > 1) {
        ASSERT_TRUE(perm) << "Failed to build FSILS DOF permutation for scalar test system";
    }

    backends::FsilsFactory factory(dof_per_node, perm);
    auto linear = factory.createLinearSolver(fsilsGmresDiagOptions());
    ASSERT_TRUE(linear);

    auto history = timestepping::TimeHistory::allocate(factory, n_dofs, /*history_depth=*/2,
                                                       /*allocate_second_order_state=*/false);
    const double dt = 0.1;
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setStepIndex(0);

    auto init = [&](backends::GenericVector& vec, double scale) {
        auto s = vec.localSpan();
        ASSERT_EQ(static_cast<GlobalIndex>(s.size()), n_dofs);
        for (GlobalIndex node = 0; node < n_nodes; ++node) {
            s[static_cast<std::size_t>(node)] =
                static_cast<Real>(scale * 0.05 * static_cast<double>(node + 1));
        }
    };
    init(history.uPrev(), /*scale=*/1.0);
    init(history.uPrev2(), /*scale=*/1.0);
    history.resetCurrentToPrevious();

    auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, std::move(integrator));

    timestepping::TimeLoopOptions loop_opts;
    loop_opts.t0 = 0.0;
    loop_opts.t_end = dt;
    loop_opts.dt = dt;
    loop_opts.max_steps = 1;
    loop_opts.scheme = timestepping::SchemeKind::BackwardEuler;
    loop_opts.newton.residual_op = "op";
    loop_opts.newton.jacobian_op = "op";
    loop_opts.newton.max_iterations = 1;
    loop_opts.newton.abs_tolerance = 1e-12;
    loop_opts.newton.rel_tolerance = 0.0;

    timestepping::TimeLoop loop(loop_opts);

    int nonconverged_steps = 0;
    int accepted_steps = 0;
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_nonlinear_done = [&nonconverged_steps](const timestepping::TimeHistory&,
                                                        const timestepping::NewtonReport& nr) {
        if (!nr.converged) {
            ++nonconverged_steps;
        }
    };
    callbacks.on_step_accepted = [&accepted_steps](const timestepping::TimeHistory&) {
        ++accepted_steps;
    };

    EXPECT_THROW((void)loop.run(transient, factory, *linear, history, callbacks), FEException);
    EXPECT_EQ(nonconverged_steps, 1);
    EXPECT_EQ(accepted_steps, 0);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     StaticPressureInitializerConfigurationMismatchFailsCollectively)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    constexpr int n_cells = 4;
    if (size < 2 || size > n_cells) {
        GTEST_SKIP() << "Run with 2-4 MPI ranks to enable this test";
    }

    auto sys = buildOutletCoupledTransientSystem(
        comm, rank, size, n_cells);
    ASSERT_TRUE(sys);
    ASSERT_TRUE(sys->isSetup());

    constexpr int dof_per_node = 3;
    dofs::DofDistributionOptions dof_options;
    dof_options.global_numbering =
        dofs::GlobalNumberingMode::DenseGlobalIds;
    dof_options.ownership =
        dofs::OwnershipStrategy::LowestRank;
    dof_options.my_rank = rank;
    dof_options.world_size = size;
    dof_options.mpi_comm = comm;
    auto permutation =
        getFsilsDofPermutation(*sys, dof_per_node, dof_options);
    ASSERT_TRUE(permutation);
    backends::FsilsFactory factory(dof_per_node, permutation);

    // Each rank installs a constraint-range certificate with its own method,
    // also one that requests nothing (the system declares none); the
    // policies must agree before any collective of the certificate.
    const auto require_collective_rejection =
        [&](analysis::ConstraintRangeMethod method,
            bool initialized,
            std::string_view expected_reason) {
            const auto certificate =
                std::make_shared<analysis::ConstraintRangeCertificate>(
                    std::nullopt, std::move(method));
            timestepping::NewtonOptions options;
            options.extensions.observers = {certificate};
            options.extensions.acceptance_checks = {certificate};
            options.extensions.initializers = {certificate};
            timestepping::NewtonSolver newton(std::move(options));
            timestepping::NewtonWorkspace workspace;
            if (initialized) {
                workspace.initializer_ledger.markConsumed(0);
            }

            bool caught = false;
            std::string message;
            try {
                newton.allocateWorkspace(*sys, factory, workspace);
            } catch (const systems::InvalidStateException& error) {
                caught = true;
                message = error.what();
            }

            const int local_caught = caught ? 1 : 0;
            const int local_reason =
                message.find(expected_reason) != std::string::npos
                    ? 1
                    : 0;
            int caught_min = 0;
            int caught_max = 0;
            int reason_min = 0;
            MPI_Allreduce(&local_caught,
                          &caught_min,
                          1,
                          MPI_INT,
                          MPI_MIN,
                          comm);
            MPI_Allreduce(&local_caught,
                          &caught_max,
                          1,
                          MPI_INT,
                          MPI_MAX,
                          comm);
            MPI_Allreduce(&local_reason,
                          &reason_min,
                          1,
                          MPI_INT,
                          MPI_MIN,
                          comm);
            EXPECT_EQ(caught_min, 1);
            EXPECT_EQ(caught_max, 1);
            EXPECT_EQ(reason_min, 1);
        };

    require_collective_rejection(
        {.max_range_distance = 1.0e-10,
         .initialize_constraint_field = rank == 0},
        /*initialized=*/false,
        "initializer enablement differs");
    {
        analysis::ConstraintRangeMethod method{.initialize_constraint_field = true};
        if (rank == 0) {
            method.max_range_distance = 1.0e-10;
        }
        require_collective_rejection(
            std::move(method),
            /*initialized=*/false,
            "threshold presence differs");
    }
    require_collective_rejection(
        {.max_range_distance = rank == 0 ? 1.0e-10 : 2.0e-10,
         .initialize_constraint_field = true},
        /*initialized=*/false,
        "threshold value differs");
    require_collective_rejection(
        {.max_range_distance = rank == 0 ? -1.0 : 1.0e-10,
         .initialize_constraint_field = true},
        /*initialized=*/false,
        "threshold validity differs");
    {
        constexpr const char* threshold_environment =
            "SVMP_FE_CONSTRAINT_RANGE_MAX_RELATIVE_DISTANCE";
        ScopedEnvironmentValue scoped_threshold(
            threshold_environment,
            rank == 0 ? "not-a-number" : nullptr);
        auto method = analysis::constraintRangeMethodFromEnvironment();
        method.initialize_constraint_field = true;
        if (rank != 0) {
            method.max_range_distance = 1.0e-10;
        }
        require_collective_rejection(
            std::move(method),
            /*initialized=*/false,
              "threshold validity differs");
    }
    {
        analysis::ConstraintRangeMethod method;
        if (rank == 0) {
            method.max_constant_field_kkt_distance = 1.0e-10;
        }
        require_collective_rejection(
            std::move(method),
            /*initialized=*/false,
            "constant-field KKT threshold presence differs");
    }
    require_collective_rejection(
        {.max_constant_field_kkt_distance = rank == 0 ? 1.0e-10 : 2.0e-10},
        /*initialized=*/false,
        "constant-field KKT threshold value differs");
    require_collective_rejection(
        {.max_constant_field_kkt_distance = rank == 0 ? -1.0 : 1.0e-10},
        /*initialized=*/false,
        "constant-field KKT threshold validity differs");
    {
        constexpr const char* threshold_environment =
            "SVMP_FE_CONSTRAINT_RANGE_CONSTANT_FIELD_KKT_MAX_RELATIVE_DISTANCE";
        ScopedEnvironmentValue scoped_threshold(
            threshold_environment,
            rank == 0 ? "not-a-number" : nullptr);
        auto method = analysis::constraintRangeMethodFromEnvironment();
        if (rank != 0) {
            method.max_constant_field_kkt_distance = 1.0e-10;
        }
        require_collective_rejection(
            std::move(method),
            /*initialized=*/false,
            "constant-field KKT threshold validity differs");
    }
    require_collective_rejection(
        {.max_range_distance = 1.0e-10,
         .initialize_constraint_field = true},
        /*initialized=*/rank == 0,
        "initializer ledger differs");

    timestepping::NewtonOptions baseline_options;
    baseline_options.residual_op = "op";
    baseline_options.jacobian_op = "op";
    timestepping::NewtonSolver baseline_newton(baseline_options);
    timestepping::NewtonWorkspace workspace;
    baseline_newton.allocateWorkspace(*sys, factory, workspace);

    auto linear =
        factory.createLinearSolver(fsilsGmresDiagOptions());
    ASSERT_TRUE(linear);
    auto history = timestepping::TimeHistory::allocate(
        factory,
        sys->dofHandler().getNumDofs(),
        /*history_depth=*/2,
        /*allocate_second_order_state=*/false);
    history.setTime(0.0);
    history.setDt(0.1);
    history.setPrevDt(0.1);
    history.uPrev().zero();
    history.uPrev2().zero();
    history.resetCurrentToPrevious();
    auto integrator =
        std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(*sys, std::move(integrator));

    int synchronization_calls = 0;
    timestepping::NewtonOptions divergent_options =
        baseline_options;
    divergent_options.extensions =
        analysis::buildNewtonAnalysisExtensions(
            *sys,
            {.constraint_range = {.max_range_distance = 1.0e-10,
                                  .initialize_constraint_field = rank == 0}})
            .extensions;
    divergent_options.synchronize_state =
        [&](const systems::SystemStateView&,
            timestepping::NewtonOptions::StateSynchronizationPoint) {
            ++synchronization_calls;
        };
    timestepping::NewtonSolver divergent_newton(
        std::move(divergent_options));
    bool solve_caught = false;
    try {
        (void)divergent_newton.solveStep(
            transient,
            *linear,
            /*solve_time=*/0.1,
            history,
            workspace);
    } catch (const systems::InvalidStateException&) {
        solve_caught = true;
    }
    const int local_solve_caught = solve_caught ? 1 : 0;
    int solve_caught_min = 0;
    int synchronization_calls_max = 0;
    MPI_Allreduce(&local_solve_caught,
                  &solve_caught_min,
                  1,
                  MPI_INT,
                  MPI_MIN,
                  comm);
    MPI_Allreduce(&synchronization_calls,
                  &synchronization_calls_max,
                  1,
                  MPI_INT,
                  MPI_MAX,
                  comm);
    EXPECT_EQ(solve_caught_min, 1);
    EXPECT_EQ(synchronization_calls_max, 0);
#endif
}

TEST(TimeLoopFsilsConvergenceMPI,
     ConstraintRangeThresholdChecksRunOnAOneRankSystemCommunicator)
{
    // Every rank builds its own system on MPI_COMM_SELF.  With more than one
    // world rank the certificate's constructor leaves its local threshold
    // checks to the communicator policy check of the workspace allocation,
    // which must still run them on the one-rank system communicator; with one
    // world rank the constructor runs them.  Either way the invalid method is
    // rejected before any solve, with the same exception and text.
    MPI_Comm comm = MPI_COMM_WORLD;
    const int size = mpiSize(comm);
    auto sys = buildOutletCoupledTransientSystem(
        MPI_COMM_SELF, /*rank=*/0, /*size=*/1, /*n_cells=*/4);
    ASSERT_TRUE(sys);
    ASSERT_TRUE(sys->isSetup());
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_NE(factory, nullptr);

    const auto require_local_rejection =
        [&](analysis::ConstraintRangeMethod method,
            std::string_view expected_text) {
            bool rejected = false;
            std::string message;
            try {
                const auto certificate =
                    std::make_shared<analysis::ConstraintRangeCertificate>(
                        std::nullopt, std::move(method));
                // The system's operator, so that a method the checks let
                // through allocates the whole workspace without an error.
                timestepping::NewtonOptions options;
                options.residual_op = "op";
                options.jacobian_op = "op";
                options.extensions.observers = {certificate};
                options.extensions.acceptance_checks = {certificate};
                options.extensions.initializers = {certificate};
                timestepping::NewtonSolver newton(std::move(options));
                timestepping::NewtonWorkspace workspace;
                newton.allocateWorkspace(*sys, *factory, workspace);
            } catch (const InvalidArgumentException& error) {
                rejected = true;
                message = error.what();
            } catch (const std::exception& error) {
                message = std::string("unexpected exception: ") + error.what();
            }
            const int local_passed =
                rejected && message.find(expected_text) != std::string::npos
                    ? 1
                    : 0;
            int passed_min = 0;
            MPI_Allreduce(&local_passed,
                          &passed_min,
                          1,
                          MPI_INT,
                          MPI_MIN,
                          comm);
            EXPECT_EQ(passed_min, 1)
                << "world size " << size << ", expected '" << expected_text
                << "', this rank: "
                << (message.empty() ? std::string("no exception") : message);
        };

    {
        analysis::ConstraintRangeMethod method;
        method.max_range_distance = -1.0;
        require_local_rejection(
            std::move(method),
            "NewtonSolver: accepted static constraint-range maximum relative "
            "distance must be finite and >= 0");
    }
    {
        analysis::ConstraintRangeMethod method;
        method.max_constant_field_kkt_distance =
            std::numeric_limits<double>::infinity();
        require_local_rejection(
            std::move(method),
            "NewtonSolver: accepted static constant-field KKT maximum relative "
            "distance must be finite and >= 0");
    }
    {
        analysis::ConstraintRangeMethod method;
        method.initialize_constraint_field = true;
        require_local_rejection(
            std::move(method),
            "NewtonSolver: the static compatible constraint-field initializer "
            "requires an accepted static constraint-range maximum relative "
            "distance");
    }
}

TEST(TimeLoopFsilsConvergenceMPI, ProcessCountIndependentNumberingSolvesExactly)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    // -Delta u = 1 on the 12-cell strip (every rank sees every cell), u = 0 at
    // x = 0 and 1: the nodal values are x (1 - x) / 2 at any rank count.
    // Process-count independent numbering with vertex-hash ownership leaves
    // the owned DOFs of ranks 0 and 1 out of one range at 4 ranks.  The
    // distributed sparsity layout is one decision of all ranks
    // (node-interleaved on every rank then); when each rank chose its own,
    // ranks 2 and 3 read the pattern entries of ranks 0 and 1 in the wrong
    // indexing and two FSILS rows came out wrong.
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    constexpr int n_cells = 12;
    for (const auto numbering : {dofs::GlobalNumberingMode::GlobalIds, dofs::GlobalNumberingMode::DenseGlobalIds}) {
        for (const bool backend_rows : {false, true}) {
            SCOPED_TRACE(std::string(numbering == dofs::GlobalNumberingMode::GlobalIds ? "GlobalIds" : "DenseGlobalIds") +
                         (backend_rows ? ", backend row ownership" : ", FE row ownership"));
            auto mesh = std::make_shared<StripQuadMeshAccess>(n_cells, rank, size);
            const auto space =
                spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, /*order=*/1, /*components=*/1);
            ASSERT_TRUE(space);
            systems::FESystem sys(mesh);
            const auto u_id = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
            sys.addOperator("poisson");
            const auto u = forms::FormExpr::stateField(u_id, *space, "u");
            const auto v = forms::TestFunction(*space, "v");
            (void)systems::installFormulation(
                sys, "poisson", {u_id},
                (forms::inner(forms::grad(u), forms::grad(v)) - forms::FormExpr::constant(Real{1}) * v).dx());
            std::vector<constraints::VertexDirichletValue> wall;
            for (const GlobalIndex vertex : {GlobalIndex{0}, GlobalIndex{1}, GlobalIndex{2 * n_cells},
                                             GlobalIndex{2 * n_cells + 1}}) {
                wall.push_back({.vertex_id = vertex, .value = 0.0});
            }
            sys.addSystemConstraint(std::make_unique<constraints::VertexDirichletConstraint>(
                u_id, std::move(wall), constraints::VertexIdMode::LocalVertexId));

            systems::SetupOptions options;
            options.dof_options.global_numbering = numbering;
            options.dof_options.ownership = dofs::OwnershipStrategy::VertexGID;
            options.dof_options.my_rank = rank;
            options.dof_options.world_size = size;
            options.dof_options.mpi_comm = comm;
            options.assembly_options.deterministic = true;
            options.assembly_options.overlap_communication = false;
            options.use_backend_row_ownership_for_assembly = backend_rows;
            systems::SetupInputs inputs;
            inputs.topology_override = buildStripTopology(n_cells, rank, size);
            ASSERT_NO_THROW(sys.setup(options, inputs));

            backends::FsilsFactory factory(/*dof_per_node=*/1, sys.dofPermutation(), comm);
            auto linear = factory.createLinearSolver(fsilsGmresDiagOptions());
            ASSERT_TRUE(linear);
            systems::TransientSystem transient(sys, std::make_shared<systems::ZeroTimeDerivativeIntegrator>());
            auto history = timestepping::TimeHistory::allocate(factory, sys.dofHandler().getNumDofs());
            history.setDt(1.0);
            history.setPrevDt(1.0);
            timestepping::NewtonOptions newton_opts;
            newton_opts.residual_op = "poisson";
            newton_opts.jacobian_op = "poisson";
            newton_opts.max_iterations = 4;
            newton_opts.abs_tolerance = 1e-12;
            newton_opts.rel_tolerance = 1e-12;
            newton_opts.use_line_search = false;
            timestepping::NewtonSolver newton(newton_opts);
            timestepping::NewtonWorkspace workspace;
            newton.allocateWorkspace(sys, factory, workspace);
            history.repack(factory);
            const auto report = newton.solveStep(transient, *linear, /*solve_time=*/0.0, history, workspace);
            EXPECT_TRUE(report.converged) << "ranks " << size;
            const auto* map = sys.dofHandler().getEntityDofMap();
            ASSERT_NE(map, nullptr);
            const auto& owned = sys.dofHandler().getPartition().locallyOwned();
            auto view = history.u().createGhostedReadView();
            for (GlobalIndex vertex = 0; vertex < 2 * (n_cells + 1); ++vertex) {
                const auto dof = map->getVertexDofs(vertex)[0];
                if (!owned.contains(dof)) {
                    continue;
                }
                const Real x = static_cast<Real>(vertex / 2) / static_cast<Real>(n_cells);
                EXPECT_NEAR(view->getVectorEntry(dof), 0.5 * x * (1.0 - x), 1e-10)
                    << "ranks " << size << " vertex " << vertex;
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// A transient Stokes pipe with a global outlet under the bordered lowering
// (D54, design 10 M4)
// ---------------------------------------------------------------------------

namespace {

constexpr int kPipeCells = 8;

struct GlobalOutletPipe {
    std::unique_ptr<systems::FESystem> system;
    FieldId u{INVALID_FIELD_ID};
    FieldId p{INVALID_FIELD_ID};
    FieldId P{INVALID_FIELD_ID};
};

/**
 * Stokes with a drag term on the strip, rho u_t + beta (1 + |u|^2) u -
 * nu Lap u + grad p = 0 and div u - tau Lap p = 0 (Brezzi-Pitkaranta), the
 * traction -p_in(t) n at the inlet (marker 11) and -P n at the outlet
 * (marker 12), where the global field P is the pressure of an RC outlet:
 * C P' + P / R = Q, Q the outlet flow.
 */
GlobalOutletPipe buildGlobalOutletPipe(MPI_Comm comm, int rank, int size, systems::MultiplierLowering lowering)
{
    GlobalOutletPipe out;
    auto mesh = std::make_shared<StripQuadMeshAccess>(kPipeCells, rank, size);
    const auto u_space = spaces::VectorSpace(spaces::SpaceType::H1, ElementType::Quad4, 1, 2);
    const auto p_space = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    const auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    out.system = std::make_unique<systems::FESystem>(mesh);
    auto& sys = *out.system;
    out.u = sys.addField(systems::FieldSpec{.name = "u", .space = u_space, .components = 2});
    out.p = sys.addField(systems::FieldSpec{.name = "p", .space = p_space, .components = 1});
    out.P = sys.addField(systems::FieldSpec{.name = "P", .space = r1, .scope = systems::FieldScope::Global});
    sys.addOperator("op");

    using forms::FormExpr;
    const auto u = FormExpr::stateField(out.u, *u_space, "u");
    const auto p = FormExpr::stateField(out.p, *p_space, "p");
    const auto P = FormExpr::stateField(out.P, *r1, "P");
    const auto v = forms::TestField(out.u, *u_space, "v");
    const auto q = forms::TestField(out.p, *p_space, "q");
    const auto mu = forms::TestField(out.P, *r1, "mu");
    const auto n = FormExpr::normal();
    const auto c = [](Real value) { return FormExpr::constant(value); };
    const auto p_in = c(1.0) + c(4.0) * FormExpr::time();
    const auto residual =
        (c(1.0) * forms::inner(u.dt(1), v) + c(0.2) * (c(1.0) + forms::inner(u, u)) * forms::inner(u, v) +
         c(0.05) * forms::inner(forms::grad(u), forms::grad(v)) - p * forms::div(v) + q * forms::div(u) +
         c(0.01) * forms::inner(forms::grad(p), forms::grad(q)))
            .dx() +
        (p_in * forms::inner(v, n)).ds(11) + (P * forms::inner(v, n)).ds(12) +
        (mu * (c(0.5) * P.dt(1) + P / c(2.0))).dGlobal() - (mu * forms::inner(u, n)).ds(12);
    (void)systems::installFormulation(sys, "op", {out.u, out.p, out.P}, residual);

    systems::SetupOptions options;
    options.assembler_name = "StandardAssembler";
    options.assembly_options.ghost_policy = GhostPolicy::ReverseScatter;
    options.assembly_options.deterministic = true;
    options.assembly_options.overlap_communication = false;
    options.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    options.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    options.dof_options.my_rank = rank;
    options.dof_options.world_size = size;
    options.dof_options.mpi_comm = comm;
    options.multiplier_lowering = lowering;
    systems::SetupInputs inputs;
    inputs.topology_override = buildStripTopology(kPipeCells, rank, size);
    sys.setup(options, inputs);
    return out;
}

/// A state of the pipe: P and the field values at the vertices whose DOFs this rank owns.
struct PipeState {
    Real P{0.0};
    std::map<std::pair<GlobalIndex, int>, Real> owned{};
};

PipeState readPipeState(const GlobalOutletPipe& pipe, const backends::GenericVector& u_vector)
{
    PipeState out;
    const auto& sys = *pipe.system;
    systems::SystemStateView state;
    state.u_vector = &u_vector;
    out.P = sys.globalFieldValues(pipe.P, state).front();
    auto view = const_cast<backends::GenericVector&>(u_vector).createGhostedReadView();
    const auto& owned = sys.dofHandler().getPartition().locallyOwned();
    for (const auto& [field, components] : {std::pair{pipe.u, 2}, std::pair{pipe.p, 1}}) {
        const auto* map = sys.fieldDofHandler(field).getEntityDofMap();
        const auto offset = sys.fieldDofOffset(field);
        for (GlobalIndex vertex = 0; vertex < 2 * (kPipeCells + 1); ++vertex) {
            const auto dofs = map->getVertexDofs(vertex);
            for (int component = 0; component < components; ++component) {
                const auto dof = dofs[static_cast<std::size_t>(component)] + offset;
                if (owned.contains(dof)) {
                    out.owned[{vertex, static_cast<int>(field) * 4 + component}] = view->getVectorEntry(dof);
                }
            }
        }
    }
    return out;
}

/// Records the Newton iterate at each residual assembly of a step.
class IterateRecorder final : public timestepping::NewtonObserver {
public:
    IterateRecorder(const GlobalOutletPipe& pipe, const timestepping::TimeHistory& history, const int& step)
        : pipe_(pipe), history_(history), step_(step)
    {
    }
    [[nodiscard]] std::string_view id() const override { return "test.iterate_recorder"; }
    void observe(timestepping::NewtonObservation& observation) override
    {
        const auto key = std::pair{step_, observation.iteration};
        if (iterates.count(key) == 0u) {
            iterates.emplace(key, readPipeState(pipe_, history_.u()));
        }
    }
    std::map<std::pair<int, int>, PipeState> iterates{};

private:
    const GlobalOutletPipe& pipe_;
    const timestepping::TimeHistory& history_;
    const int& step_;
};

struct PipeRun {
    bool success{false};
    std::vector<PipeState> steps{};
    std::map<std::pair<int, int>, PipeState> iterates{};
};

PipeRun runGlobalOutletPipe(GlobalOutletPipe& pipe,
                            const backends::BackendFactory& factory,
                            backends::LinearSolver& linear,
                            timestepping::SchemeKind scheme)
{
    PipeRun out;
    auto& sys = *pipe.system;
    systems::TransientSystem transient(sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    auto history = timestepping::TimeHistory::allocate(factory, sys.dofHandler().getNumDofs(), 2);
    const double dt = 0.05;
    history.setPrevDt(dt);
    timestepping::TimeLoopOptions options;
    options.t0 = 0.0;
    options.t_end = 6 * dt;
    options.dt = dt;
    options.max_steps = 6;
    options.scheme = scheme;
    options.generalized_alpha_rho_inf = 0.5;
    options.newton.residual_op = "op";
    options.newton.jacobian_op = "op";
    options.newton.max_iterations = 12;
    options.newton.abs_tolerance = 1e-11;
    options.newton.rel_tolerance = 1e-11;
    options.newton.use_line_search = false;
    int step = 0;
    auto recorder = std::make_shared<IterateRecorder>(pipe, history, step);
    options.newton.extensions.observers.push_back(recorder);
    timestepping::TimeLoop loop(options);
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_step_start = [&](const timestepping::TimeHistory&) {};
    callbacks.on_nonlinear_done = [&](const timestepping::TimeHistory& h, const timestepping::NewtonReport& report) {
        EXPECT_TRUE(report.converged);
        out.steps.push_back(readPipeState(pipe, h.u()));
        ++step;
    };
    const auto report = loop.run(transient, factory, linear, history, callbacks);
    out.success = report.success;
    out.iterates = std::move(recorder->iterates);
    return out;
}

/// Expects @p many within 1e-10 (relative to the largest value) of @p one
/// and returns the largest relative difference.
Real expectSamePipeState(const PipeState& many, const PipeState& one, const std::string& where)
{
    Real scale = std::abs(one.P);
    for (const auto& [key, value] : one.owned) {
        scale = std::max(scale, std::abs(value));
    }
    Real largest = std::abs(many.P - one.P) / scale;
    EXPECT_NEAR(many.P, one.P, 1e-10 * scale) << where << " P";
    for (const auto& [key, value] : many.owned) {
        const auto it = one.owned.find(key);
        EXPECT_NE(it, one.owned.end()) << where << " vertex " << key.first;
        if (it == one.owned.end()) {
            continue;
        }
        largest = std::max(largest, std::abs(value - it->second) / scale);
        EXPECT_NEAR(value, it->second, 1e-10 * scale)
            << where << " vertex " << key.first << " component " << key.second;
    }
    return largest;
}

} // namespace

TEST(TimeLoopFsilsConvergenceMPI, BorderedTransientPipeIsTheInMatrixPipeIterateByIterate)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size > 4) {
        GTEST_SKIP() << "Run with 1-4 MPI ranks";
    }
    for (const auto scheme : {timestepping::SchemeKind::GeneralizedAlpha, timestepping::SchemeKind::BDF2}) {
        SCOPED_TRACE(scheme == timestepping::SchemeKind::GeneralizedAlpha ? "generalized alpha" : "BDF2");
        // The reference: one rank, the outlet pressure in the matrix, Eigen's direct solve.
        auto reference = buildGlobalOutletPipe(MPI_COMM_SELF, 0, 1, systems::MultiplierLowering::InMatrix);
        auto eigen = backends::BackendFactory::create(backends::BackendKind::Eigen);
        ASSERT_NE(eigen, nullptr);
        backends::SolverOptions direct;
        direct.method = backends::SolverMethod::Direct;
        direct.preconditioner = backends::PreconditionerType::None;
        auto direct_solver = eigen->createLinearSolver(direct);
        const auto one = runGlobalOutletPipe(reference, *eigen, *direct_solver, scheme);
        ASSERT_TRUE(one.success);
        ASSERT_EQ(one.steps.size(), 6u);
        EXPECT_GT(std::abs(one.steps.back().P), 1e-3);

        // The bordered lowering on FSILS at this rank count.
        auto bordered = buildGlobalOutletPipe(comm, rank, size, systems::MultiplierLowering::Bordered);
        ASSERT_TRUE(bordered.system->hasBorderedGlobalFields());
        dofs::DofDistributionOptions dof_options;
        dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
        dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
        dof_options.my_rank = rank;
        dof_options.world_size = size;
        dof_options.mpi_comm = comm;
        auto permutation = getFsilsDofPermutation(*bordered.system, 3, dof_options);
        backends::FsilsFactory fsils(3, permutation);
        backends::SolverOptions gmres = fsilsGmresDiagOptions();
        gmres.rel_tol = 1e-13;
        gmres.abs_tol = 1e-15;
        gmres.max_iter = 20000;
        auto gmres_solver = fsils.createLinearSolver(gmres);
        const auto many = runGlobalOutletPipe(bordered, fsils, *gmres_solver, scheme);
        ASSERT_TRUE(many.success);
        ASSERT_EQ(many.steps.size(), one.steps.size());

        // Every Newton iterate, and so every full Newton update, of every step.
        EXPECT_EQ(many.iterates.size(), one.iterates.size());
        Real largest = 0.0;
        for (const auto& [key, state] : one.iterates) {
            const auto it = many.iterates.find(key);
            ASSERT_NE(it, many.iterates.end()) << "step " << key.first << " iterate " << key.second;
            largest = std::max(largest,
                               expectSamePipeState(it->second, state,
                                                   "ranks " + std::to_string(size) + " step " +
                                                       std::to_string(key.first) + " iterate " +
                                                       std::to_string(key.second)));
        }
        for (std::size_t s = 0; s < one.steps.size(); ++s) {
            largest = std::max(largest, expectSamePipeState(many.steps[s], one.steps[s],
                                                            "ranks " + std::to_string(size) + " step " +
                                                                std::to_string(s)));
        }
        double largest_everywhere = static_cast<double>(largest);
        MPI_Allreduce(MPI_IN_PLACE, &largest_everywhere, 1, MPI_DOUBLE, MPI_MAX, comm);
        // Every rank holds the same outlet pressure, bit for bit.
        std::vector<double> local;
        for (const auto& s : many.steps) {
            local.push_back(s.P);
        }
        std::vector<double> lowest(local.size());
        std::vector<double> highest(local.size());
        MPI_Allreduce(local.data(), lowest.data(), static_cast<int>(local.size()), MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(local.data(), highest.data(), static_cast<int>(local.size()), MPI_DOUBLE, MPI_MAX, comm);
        EXPECT_EQ(lowest, highest);
        if (rank == 0) {
            std::ostringstream oss;
            oss.precision(17);
            oss << "[bordered-pipe] ranks=" << size << " iterates=" << one.iterates.size()
                << " largest_relative_difference=" << largest_everywhere << " P=";
            for (const auto value : local) {
                oss << value << " ";
            }
            std::cout << oss.str() << std::endl;
        }
    }
#endif
}


namespace {

/// The bordered blocks of the pipe at a state given by vertex: B and Ct by
/// (vertex, field component), D and g.
struct PipeBlocks {
    std::map<std::pair<GlobalIndex, int>, Real> B{};
    std::map<std::pair<GlobalIndex, int>, Real> Ct{};
    Real D{0.0};
    Real g{0.0};
};

PipeBlocks pipeBlocksAt(GlobalOutletPipe& pipe)
{
    auto& sys = *pipe.system;
    const auto n = sys.dofHandler().getNumDofs();
    // The state and its previous value as functions of the vertex, so that
    // they are the same at every rank count.
    std::vector<Real> state(static_cast<std::size_t>(n), 0.0);
    std::vector<Real> previous(static_cast<std::size_t>(n), 0.0);
    std::vector<std::pair<std::pair<GlobalIndex, int>, GlobalIndex>> keys;
    for (const auto& [field, components] : {std::pair{pipe.u, 2}, std::pair{pipe.p, 1}}) {
        const auto* map = sys.fieldDofHandler(field).getEntityDofMap();
        const auto offset = sys.fieldDofOffset(field);
        for (GlobalIndex vertex = 0; vertex < 2 * (kPipeCells + 1); ++vertex) {
            const auto dofs = map->getVertexDofs(vertex);
            for (int component = 0; component < components; ++component) {
                const auto dof = dofs[static_cast<std::size_t>(component)] + offset;
                const auto key = std::pair{vertex, static_cast<int>(field) * 4 + component};
                const auto x = static_cast<Real>(vertex) + 0.25 * static_cast<Real>(key.second);
                state[static_cast<std::size_t>(dof)] = std::sin(0.37 * x + 0.1);
                previous[static_cast<std::size_t>(dof)] = std::cos(0.29 * x + 0.4);
                keys.emplace_back(key, dof);
            }
        }
    }
    const std::array<Real, 1> outlet{0.3};
    sys.initializeBorderedGlobalState(outlet);
    systems::SystemStateView view;
    view.u = state;
    view.u_prev = previous;
    view.u_prev2 = previous;
    view.time = 0.1;
    view.dt = 0.05;
    view.dt_prev = 0.05;
    const systems::BackwardDifferenceIntegrator integrator;
    const auto context = integrator.buildContext(1, view);
    view.time_integration = &context;
    assembly::DenseSystemView out(n);
    out.zero();
    systems::AssemblyRequest request;
    request.op = "op";
    request.want_matrix = true;
    request.want_vector = true;
    request.suppress_constraint_inhomogeneity = true;
    EXPECT_TRUE(sys.assemble(request, view, &out, &out).success);
    const auto& bc = sys.borderedCoupling();
    PipeBlocks blocks;
    for (const auto& [key, dof] : keys) {
        blocks.B[key] = bc.B[static_cast<std::size_t>(dof)];
        blocks.Ct[key] = bc.Ct[static_cast<std::size_t>(dof)];
    }
    blocks.D = bc.D.front();
    blocks.g = bc.g.front();
    return blocks;
}

} // namespace

TEST(TimeLoopFsilsConvergenceMPI, BorderedBlocksOfThePipeAreTheOneRankBlocksBitForBit)
{
    // The bordered row and column of the outlet pressure are exact sums of
    // the cells' contributions: at one state they are the one-rank blocks bit
    // for bit at every rank count, and the same on every rank.
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size > 4) {
        GTEST_SKIP() << "Run with 1-4 MPI ranks";
    }
    auto one_pipe = buildGlobalOutletPipe(MPI_COMM_SELF, 0, 1, systems::MultiplierLowering::Bordered);
    auto many_pipe = buildGlobalOutletPipe(comm, rank, size, systems::MultiplierLowering::Bordered);
    const auto one = pipeBlocksAt(one_pipe);
    const auto many = pipeBlocksAt(many_pipe);
    EXPECT_EQ(many.D, one.D);
    EXPECT_EQ(many.g, one.g);
    EXPECT_EQ(many.B, one.B);
    EXPECT_EQ(many.Ct, one.Ct);
    std::size_t nonzero = 0;
    for (const auto& [key, value] : one.Ct) {
        nonzero += value != 0.0 ? 1u : 0u;
    }
    EXPECT_GT(nonzero, 0u) << "the outlet flow couples to the outlet velocities";
    const std::array<double, 2> local{many.D, many.g};
    std::array<double, 2> lowest{};
    std::array<double, 2> highest{};
    MPI_Allreduce(local.data(), lowest.data(), 2, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(local.data(), highest.data(), 2, MPI_DOUBLE, MPI_MAX, comm);
    EXPECT_EQ(lowest, highest);
}

} // namespace svmp::FE::assembly::testing
