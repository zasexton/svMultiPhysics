/**
 * @file test_FESystemSerialParallelEquivalenceMPI.cpp
 * @brief MPI accuracy tests for FE/Systems end-to-end assembly: FESystem Standard vs Parallel.
 *
 * This is a regression test for multi-field nonlinear workflows (e.g. Navier–Stokes)
 * where MPI runs exhibited Newton convergence issues. It verifies that:
 * - FESystem assembled residual/Jacobian match a rank-0 "serial" reference
 * - OwnedRowsOnly and ReverseScatter ghost policies are numerically identical
 * - Each MPI rank writes only to its owned rows (distributed-backend requirement)
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Backends/FSILS/FsilsFactory.h"
#include "Backends/FSILS/FsilsMatrix.h"
#include "Backends/Interfaces/DofPermutation.h"
#include "Basis/LagrangeBasis.h"
#include "Constraints/DirichletBC.h"
#include "Forms/Vocabulary.h"
#include "Mesh/Mesh.h"
#include "Math/DenseLinearAlgebra.h"
#include "Assembly/MeshAccess.h"
#include "Spaces/SpaceFactory.h"
#include "Sparsity/DistributedSparsityPattern.h"
#include "Systems/FESystem.h"
#include "Systems/OperatorBackends.h"
#include "Systems/FormsInstaller.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace svmp::FE::assembly::testing {
namespace {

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

MPI_Datatype mpiRealType()
{
    if (sizeof(Real) == sizeof(double)) {
        return MPI_DOUBLE;
    }
    if (sizeof(Real) == sizeof(float)) {
        return MPI_FLOAT;
    }
    return MPI_LONG_DOUBLE;
}

std::vector<Real> allreduceSum(std::span<const Real> local, MPI_Comm comm)
{
    std::vector<Real> global(local.size(), Real(0.0));
    const int n = static_cast<int>(local.size());
    MPI_Allreduce(local.data(), global.data(), n, mpiRealType(), MPI_SUM, comm);
    return global;
}

Real maxAbsDiff(std::span<const Real> a, std::span<const Real> b)
{
    EXPECT_EQ(a.size(), b.size());
    Real m = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, static_cast<Real>(std::abs(a[i] - b[i])));
    }
    return m;
}

Real maxAbsRow(const DenseSystemView& sys, GlobalIndex row)
{
    Real m = 0.0;
    for (GlobalIndex j = 0; j < sys.numCols(); ++j) {
        m = std::max(m, static_cast<Real>(std::abs(sys.getMatrixEntry(row, j))));
    }
    return m;
}

void expectOnlyOwnedRowsAreWritten(const dofs::DofMap& dof_map,
                                  const DenseSystemView& out,
                                  Real tol)
{
    ASSERT_EQ(out.numRows(), dof_map.getNumDofs());
    ASSERT_EQ(out.numCols(), dof_map.getNumDofs());

    for (GlobalIndex i = 0; i < dof_map.getNumDofs(); ++i) {
        if (dof_map.isOwnedDof(i)) {
            continue;
        }
        EXPECT_LT(maxAbsRow(out, i), tol) << "Non-owned matrix row " << i << " was written";
        EXPECT_LT(std::abs(out.getVectorEntry(i)), tol) << "Non-owned vector row " << i << " was written";
    }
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

class FourTetraMeshAccess final : public IMeshAccess {
public:
    FourTetraMeshAccess(std::vector<int> cell_owner_ranks,
                        int my_rank,
                        Real coordinate_scale = Real(1.0))
        : cell_owner_ranks_(std::move(cell_owner_ranks)),
          my_rank_(my_rank)
    {
        nodes_ = {
            {0.0, 0.0, 0.0},  // 0
            {1.0, 0.0, 0.0},  // 1
            {0.0, 1.0, 0.0},  // 2
            {0.0, 0.0, 1.0},  // 3
            {1.0, 1.0, 0.0},  // 4
            {1.0, 0.2, 1.0}   // 5
        };
        for (auto& point : nodes_) {
            for (auto& coordinate : point) {
                coordinate *= coordinate_scale;
            }
        }

        cells_ = {
            std::array<GlobalIndex, 4>{0, 1, 2, 3},  // 0
            std::array<GlobalIndex, 4>{1, 2, 3, 4},  // 1
            std::array<GlobalIndex, 4>{1, 3, 4, 5},  // 2
            std::array<GlobalIndex, 4>{2, 3, 4, 5}   // 3
        };

        owned_cells_.clear();
        owned_cells_.reserve(cells_.size());
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            if (isOwnedCell(c)) {
                owned_cells_.push_back(c);
            }
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return static_cast<GlobalIndex>(owned_cells_.size()); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override
    {
        return cell_owner_ranks_.at(static_cast<std::size_t>(cell_id)) == my_rank_;
    }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Tetra4; }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(cell.begin(), cell.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell[i]));
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return -1; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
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
        for (const auto c : owned_cells_) {
            callback(c);
        }
    }

    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
    std::vector<int> cell_owner_ranks_{};
    int my_rank_{0};
    std::vector<GlobalIndex> owned_cells_{};
};

class AllCellsOwnedOnRank0MeshAccess final : public IMeshAccess {
public:
    AllCellsOwnedOnRank0MeshAccess(std::shared_ptr<const FourTetraMeshAccess> base, int my_rank)
        : base_(std::move(base)), my_rank_(my_rank)
    {
        FE_CHECK_NOT_NULL(base_.get(), "AllCellsOwnedOnRank0MeshAccess: base");
    }

    [[nodiscard]] GlobalIndex numCells() const override { return base_->numCells(); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return (my_rank_ == 0) ? base_->numCells() : 0; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return base_->numBoundaryFaces(); }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return base_->numInteriorFaces(); }
    [[nodiscard]] int dimension() const override { return base_->dimension(); }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return my_rank_ == 0; }
    [[nodiscard]] ElementType getCellType(GlobalIndex cell_id) const override { return base_->getCellType(cell_id); }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        base_->getCellNodes(cell_id, nodes);
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return base_->getNodeCoordinates(node_id);
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        base_->getCellCoordinates(cell_id, coords);
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id,
                                               GlobalIndex cell_id) const override
    {
        return base_->getLocalFaceIndex(face_id, cell_id);
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex face_id) const override
    {
        return base_->getBoundaryFaceMarker(face_id);
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex face_id) const override
    {
        return base_->getInteriorFaceCells(face_id);
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { base_->forEachCell(std::move(callback)); }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        if (my_rank_ != 0) return;
        base_->forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(int marker,
                             std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        base_->forEachBoundaryFace(marker, std::move(callback));
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override
    {
        base_->forEachInteriorFace(std::move(callback));
    }

private:
    std::shared_ptr<const FourTetraMeshAccess> base_;
    int my_rank_{0};
};

dofs::MeshTopologyInfo buildFourTetraTopology(std::span<const int> cell_owner_ranks,
                                             int my_rank,
                                             int world_size)
{
    dofs::MeshTopologyInfo topo;
    topo.n_cells = 4;
    topo.n_vertices = 6;
    topo.dim = 3;
    topo.cell2vertex_offsets = {0, 4, 8, 12, 16};
    topo.cell2vertex_data = {
        0, 1, 2, 3,
        1, 2, 3, 4,
        1, 3, 4, 5,
        2, 3, 4, 5,
    };
    topo.vertex_gids = {0, 1, 2, 3, 4, 5};
    topo.cell_gids = {0, 1, 2, 3};
    topo.cell_owner_ranks.assign(cell_owner_ranks.begin(), cell_owner_ranks.end());
    topo.neighbor_ranks = neighborRanks(my_rank, world_size);
    return topo;
}

std::vector<int> partitionTetraCellsRoundRobin(int world_size)
{
    std::vector<int> owners(4, 0);
    for (int c = 0; c < 4; ++c) {
        owners[static_cast<std::size_t>(c)] = (world_size > 0) ? (c % world_size) : 0;
    }
    return owners;
}

systems::FESystem buildCoupledNavierStokesLikeSystem(std::shared_ptr<const IMeshAccess> mesh,
                                                     const dofs::MeshTopologyInfo& topo,
                                                     MPI_Comm comm,
                                                     int rank,
                                                     int size,
                                                     std::string assembler_name,
                                                     GhostPolicy ghost_policy)
{
    auto u_space = spaces::VectorSpace(spaces::SpaceType::H1,
                                       mesh,
                                       /*order=*/1,
                                       /*components=*/3);
    auto p_space = spaces::Space(spaces::SpaceType::H1,
                                 mesh,
                                 /*order=*/1,
                                 /*components=*/1);

    systems::FESystem sys(std::move(mesh));
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(systems::FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u_state = forms::FormExpr::stateField(u_field, *u_space, "u");
    const auto p_state = forms::FormExpr::stateField(p_field, *p_space, "p");

    const auto v = forms::TestFunction(*u_space, "v");
    const auto q = forms::TestFunction(*p_space, "q");

    const Real nu = 0.01;
    const auto nu_c = forms::FormExpr::constant(nu);

    // Combined momentum + continuity residual.
    const auto residual =
        (forms::inner(forms::grad(u_state) * u_state, v) +
         nu_c * forms::inner(forms::grad(u_state), forms::grad(v)) -
         p_state * forms::div(v))
            .dx() +
        (q * forms::div(u_state)).dx();

    (void)systems::installFormulation(
        sys, "ns",
        {u_field, p_field},
        residual);

    systems::SetupOptions opts;
    opts.assembler_name = std::move(assembler_name);
    opts.assembly_options.ghost_policy = ghost_policy;
    opts.assembly_options.deterministic = true;
    opts.assembly_options.overlap_communication = false;

    opts.dof_options.global_numbering = dofs::GlobalNumberingMode::GlobalIds;
    opts.dof_options.ownership = dofs::OwnershipStrategy::VertexGID;
    opts.dof_options.my_rank = rank;
    opts.dof_options.world_size = size;
    opts.dof_options.mpi_comm = comm;

    systems::SetupInputs inputs;
    inputs.topology_override = topo;
    sys.setup(opts, inputs);

    return sys;
}

struct GlobalSystemData {
    std::vector<Real> matrix;
    std::vector<Real> vector;
};

GlobalSystemData assembleAndAllreduce(systems::FESystem& sys,
                                      const systems::SystemStateView& state,
                                      MPI_Comm comm,
                                      bool check_owned_rows)
{
    const auto n_dofs = sys.dofHandler().getNumDofs();
    DenseSystemView out(n_dofs);
    out.zero();

    systems::AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;

    const auto result = sys.assemble(req, state, &out, &out);
    EXPECT_TRUE(result.success);

    if (check_owned_rows) {
        expectOnlyOwnedRowsAreWritten(sys.dofHandler().getDofMap(), out, /*tol=*/1e-14);
    }

    return {
        allreduceSum(out.matrixData(), comm),
        allreduceSum(out.vectorData(), comm),
    };
}

} // namespace

TEST(FESystemSerialParallelEquivalenceMPI, CoupledNavierStokesLikeAssemblyMatchesSerialAndGhostPoliciesAgree)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with 2+ MPI ranks to enable this test";
    }

    const auto cell_owners = partitionTetraCellsRoundRobin(size);
    auto mesh_parallel = std::make_shared<FourTetraMeshAccess>(cell_owners, rank);
    const auto topo = buildFourTetraTopology(cell_owners, rank, size);

    // Rank-0 "serial" reference: assemble all cells on rank 0 using StandardAssembler,
    // but keep the same distributed DOF numbering/ownership derived from topo.
    auto mesh_serial = std::make_shared<AllCellsOwnedOnRank0MeshAccess>(mesh_parallel, rank);
    auto sys_ref = buildCoupledNavierStokesLikeSystem(mesh_serial,
                                                      topo,
                                                      comm,
                                                      rank,
                                                      size,
                                                      /*assembler_name=*/"StandardAssembler",
                                                      /*ghost_policy=*/GhostPolicy::ReverseScatter);

    auto sys_owned = buildCoupledNavierStokesLikeSystem(mesh_parallel,
                                                        topo,
                                                        comm,
                                                        rank,
                                                        size,
                                                        /*assembler_name=*/"ParallelAssembler",
                                                        /*ghost_policy=*/GhostPolicy::OwnedRowsOnly);
    auto sys_scatter = buildCoupledNavierStokesLikeSystem(mesh_parallel,
                                                          topo,
                                                          comm,
                                                          rank,
                                                          size,
                                                          /*assembler_name=*/"ParallelAssembler",
                                                          /*ghost_policy=*/GhostPolicy::ReverseScatter);

    ASSERT_EQ(sys_ref.dofHandler().getNumDofs(), sys_owned.dofHandler().getNumDofs());
    ASSERT_EQ(sys_ref.dofHandler().getNumDofs(), sys_scatter.dofHandler().getNumDofs());

    const auto n_dofs = sys_ref.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 24);

    // Global state vector (replicated across ranks for test simplicity).
    std::vector<Real> U(static_cast<std::size_t>(n_dofs), 0.0);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        U[static_cast<std::size_t>(i)] = static_cast<Real>(0.03) * static_cast<Real>(i + 1);
    }
    systems::SystemStateView state;
    state.u = U;

    const auto ref = assembleAndAllreduce(sys_ref, state, comm, /*check_owned_rows=*/false);

    const auto owned = assembleAndAllreduce(sys_owned, state, comm, /*check_owned_rows=*/true);
    const auto scatter = assembleAndAllreduce(sys_scatter, state, comm, /*check_owned_rows=*/true);

    if (rank == 0) {
        constexpr Real tol = 1e-12;
        EXPECT_LT(maxAbsDiff(ref.matrix, owned.matrix), tol);
        EXPECT_LT(maxAbsDiff(ref.vector, owned.vector), tol);
        EXPECT_LT(maxAbsDiff(ref.matrix, scatter.matrix), tol);
        EXPECT_LT(maxAbsDiff(ref.vector, scatter.vector), tol);

        EXPECT_LT(maxAbsDiff(owned.matrix, scatter.matrix), tol);
        EXPECT_LT(maxAbsDiff(owned.vector, scatter.vector), tol);
    }
}

// The timing gate is agreed over the ranks at setup.  Set on the last rank
// only, it is on for every rank: every rank enters the three reductions of the
// operator-assembly timing block and rank 0 prints it with the rank
// statistics.  Unset on every rank, it is off for every rank and no block
// prints (no rank waits in a reduction the others skip).
TEST(FESystemSerialParallelEquivalenceMPI, TimingGateSetOnOneRankIsAgreedOnEveryRank)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size < 2) {
        GTEST_SKIP() << "Run with 2+ MPI ranks to enable this test";
    }
    constexpr const char* kGate = "SVMP_ASSEMBLY_TIMING";
    const char* prior = std::getenv(kGate);
    const std::optional<std::string> prior_value =
        prior != nullptr ? std::optional<std::string>(prior) : std::nullopt;

    const auto cell_owners = partitionTetraCellsRoundRobin(size);
    auto mesh = std::make_shared<FourTetraMeshAccess>(cell_owners, rank);
    const auto topo = buildFourTetraTopology(cell_owners, rank, size);

    for (const bool set_on_last_rank : {false, true}) {
        if (set_on_last_rank && rank == size - 1) {
            ::setenv(kGate, "1", 1);
        } else {
            ::unsetenv(kGate);
        }
        auto sys = buildCoupledNavierStokesLikeSystem(mesh,
                                                      topo,
                                                      comm,
                                                      rank,
                                                      size,
                                                      /*assembler_name=*/"ParallelAssembler",
                                                      /*ghost_policy=*/GhostPolicy::OwnedRowsOnly);
        EXPECT_EQ(sys.timingOutputEnabled(), set_on_last_rank) << "rank " << rank;

        std::vector<Real> U(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.1);
        systems::SystemStateView state;
        state.u = U;
        ::testing::internal::CaptureStderr();
        (void)assembleAndAllreduce(sys, state, comm, /*check_owned_rows=*/false);
        const auto err = ::testing::internal::GetCapturedStderr();
        if (rank == 0) {
            EXPECT_EQ(err.find("=== assembleOperator TIMING (rank 0, op='ns') ===") != std::string::npos,
                      set_on_last_rank)
                << err;
            EXPECT_EQ(err.find("    MPI ranks:          " + std::to_string(size) + "\n") != std::string::npos,
                      set_on_last_rank)
                << err;
        } else {
            EXPECT_EQ(err.find("assembleOperator TIMING"), std::string::npos) << err;
        }
    }

    if (prior_value.has_value()) {
        ::setenv(kGate, prior_value->c_str(), 1);
    } else {
        ::unsetenv(kGate);
    }
}

// Check the candidate layout against the native ownership of the representative
// x component, independently of any nullspace constraints or distributed graph.
static void checkQuadraticVectorLayout(const systems::FESystem& system, MPI_Comm comm)
{
    const auto& part = system.dofHandler().getPartition();
    const auto n = system.dofHandler().getNumDofs();
    const int rank = mpiRank(comm);
    std::vector<Real> owners(n, 0.);
    for (const auto row : part.locallyOwned()) owners[row] = rank + 1;
    owners = allreduceSum(owners, comm);
    GlobalIndex owned_nodes = 0;
    for (GlobalIndex node = 0; node < n / 3; ++node) {
        const auto representative = system.fieldMap().componentToGlobal(0, 0, node);
        if (part.isOwned(representative)) ++owned_nodes;
    }
    int eligibility[2]{3 * owned_nodes == part.localOwnedSize(),
                       part.locallyOwned().contiguousRange().has_value()};
    MPI_Allreduce(MPI_IN_PLACE, eligibility, 2, MPI_INT, MPI_MIN, comm);
    const auto perm = system.dofPermutation();
    EXPECT_EQ(static_cast<bool>(perm), eligibility[0] != 0);
    const auto* graph = system.distributedSparsityIfAvailable("op");
    const bool distributed = mpiSize(comm) > 1 && (eligibility[0] || eligibility[1]);
    EXPECT_EQ(graph != nullptr, distributed);
    std::vector<Real> membership(n, 0.);
    for (GlobalIndex node = 0; node < n / 3; ++node) {
        for (int c = 0; c < 3; ++c) {
            const auto fe = system.fieldMap().componentToGlobal(0, c, node);
            EXPECT_EQ(system.dofHandler().getDofMap().getDofOwner(fe) + 1, owners[fe]) << fe;
            auto row = fe;
            bool owned = part.isOwned(fe);
            if (perm) {
                row = perm->forward.at(fe);
                EXPECT_EQ(perm->inverse.at(row), fe);
                const auto representative = system.fieldMap().componentToGlobal(0, 0, node);
                EXPECT_EQ(perm->owner_rank.at(row) + 1, owners[representative]);
                owned = perm->owner_rank.at(row) == rank;
            }
            membership[fe] = owned;
            if (graph) EXPECT_EQ(graph->ownedRows().contains(row), owned);
        }
    }
    for (auto count : allreduceSum(membership, comm)) EXPECT_EQ(count, 1.);
}

static void checkNaturalRigidGauges(bool full_halo, int order = 1)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    // Consecutive tetrahedra share a face. The same global mesh is used with
    // a thin subdomain and with all cells available in the local halo.
    const int first = full_halo ? 0 : rank;
    const int cells = full_halo ? size : 1;
    dofs::MeshTopologyInfo topo;
    topo.dim = 3;
    topo.n_cells = cells;
    topo.n_vertices = cells + 3;
    topo.cell2vertex_offsets = {0};
    topo.neighbor_ranks = neighborRanks(rank, size);
    for (int cell = 0; cell < cells; ++cell) {
        topo.cell2vertex_offsets.push_back(4 * (cell + 1));
        topo.cell2vertex_data.insert(topo.cell2vertex_data.end(), {cell, cell+1, cell+2, cell+3});
        topo.cell_gids.push_back(first + cell);
        topo.cell_owner_ranks.push_back(first + cell);
    }
    for (int v = first; v < first + cells + 3; ++v) {
        // The first global vertex is shared across ranks, so an eliminated
        // mean pivot cannot disappear from the rank assembling its neighbor.
        topo.vertex_gids.push_back(static_cast<dofs::gid_t>((v + size + 1) % (size + 3)));
        const Real s = v;
        topo.vertex_coords.insert(topo.vertex_coords.end(), {s, s*s, s*s*s});
    }
    auto mesh_base = std::make_shared<svmp::MeshBase>();
    svmp::CellShape tet{};
    tet.family = svmp::CellFamily::Tetra;
    tet.order = 1;
    tet.num_corners = 4;
    mesh_base->build_from_arrays(3, topo.vertex_coords, topo.cell2vertex_offsets,
        topo.cell2vertex_data, std::vector<svmp::CellShape>(cells, tet));
    mesh_base->finalize();
    auto mesh = svmp::create_mesh(mesh_base, svmp::MeshComm(comm));
    for (int cell = 0; cell < cells; ++cell) {
        const int owner = first + cell;
        mesh->set_ownership(cell, svmp::EntityKind::Volume,
            owner == rank ? svmp::Ownership::Owned : svmp::Ownership::Ghost, owner);
    }
    for (auto numbering : {dofs::DofNumberingStrategy::Block, dofs::DofNumberingStrategy::Interleaved}) {
        auto space = spaces::VectorSpace(spaces::SpaceType::H1, ElementType::Tetra4, order, 3);
        systems::SetupOptions options;
        options.dof_options.mpi_comm = comm;
        options.dof_options.world_size = size;
        options.dof_options.my_rank = rank;
        options.dof_options.numbering = numbering;
        options.dof_options.no_global_collectives = order == 2 && full_halo;
        options.dof_options.global_numbering = order == 1 ? dofs::GlobalNumberingMode::GlobalIds
                                                        : dofs::GlobalNumberingMode::OwnerContiguous;
        systems::SetupInputs inputs;
        inputs.topology_override = topo;
        SCOPED_TRACE(::testing::Message() << "halo=" << full_halo << " order=" << order
                                          << " numbering=" << static_cast<int>(numbering));
        const auto make = [&](bool rigid, std::optional<GlobalIndex> pin) {
            auto sys = std::make_unique<systems::FESystem>(std::make_shared<MeshAccess>(*mesh));
            const auto field = sys->addField({.name="u", .space=space, .components=3});
            sys->addOperator("op");
            const auto u = forms::FormExpr::stateField(field, *space, "u"), v = forms::TestFunction(*space, "v");
            const auto integrand = rigid ? forms::inner(forms::sym(forms::grad(u)), forms::sym(forms::grad(v)))
                                         : forms::inner(u, v);
            systems::installFormulation(*sys, "op", {field}, integrand.dx());
            if (order == 2) {
                std::vector<GlobalIndex> local_pins;
                if (pin) local_pins.push_back(*pin);
                sys->addConstraint(std::make_unique<constraints::DirichletBC>(local_pins, 2.0));
            }
            auto setup = options;
            setup.use_backend_row_ownership_for_assembly = !rigid;
            sys->setup(setup, inputs);
            return sys;
        };
        auto target = make(order == 1, {});
        if (order == 2) {
            EXPECT_TRUE(target->constraints().empty());
            checkQuadraticVectorLayout(*target, comm);
            // Only rank zero prescribes the first edge's x component.
            std::optional<GlobalIndex> pin;
            if (rank == 0) pin = target->fieldDofHandler(0).getCellDofs(0)[4];
            target = make(true, pin);
            if (pin) {
                const auto pinned = target->constraints().getConstraint(*pin);
                ASSERT_TRUE(pinned);
                EXPECT_DOUBLE_EQ(pinned->inhomogeneity, 2.0);
            }
        }
        const auto& system = *target;
        const auto& handler = system.dofHandler();
        const auto n = static_cast<std::size_t>(handler.getNumDofs());
        ASSERT_EQ(n, 3u * (order == 1 ? size + 3 : 4*size + 6));
        const auto& nodes = dynamic_cast<const basis::LagrangeBasis&>(space->element().basis()).nodes();
        std::vector<Real> modes(n * 6, Real(0));
        for (int cell = 0; cell < cells; ++cell) {
            const auto cell_dofs = handler.getCellDofs(cell);
            ASSERT_EQ(cell_dofs.size(), 3*nodes.size());
            // The x, y and z element rows of a scalar basis function must
            // refer to the same physical node in the public component map.
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                const auto x = cell_dofs[i];
                const auto node = numbering == dofs::DofNumberingStrategy::Block ? x : x / 3;
                EXPECT_LT(node, static_cast<GlobalIndex>(n / 3));
                if (node >= static_cast<GlobalIndex>(n / 3)) continue;
                for (int c = 0; c < 3; ++c) {
                    EXPECT_EQ(system.fieldMap().componentToGlobal(0, c, node), cell_dofs[c*nodes.size() + i]);
                }
            }
            for (int c = 0; c < 3; ++c) {
                for (std::size_t i = 0; i < nodes.size(); ++i) {
                    const auto d = cell_dofs[nodes.size()*c + i];
                    if (!handler.getPartition().isOwned(d)) continue;
                    const auto& xi = nodes[i];
                    const std::array<Real,4> weights{1-xi[0]-xi[1]-xi[2], xi[0], xi[1], xi[2]};
                    Real x = 0., y = 0., z = 0.;
                    for (int j = 0; j < 4; ++j) {
                        const Real t = first + cell + j;
                        x += weights[j]*t;
                        y += weights[j]*t*t;
                        z += weights[j]*t*t*t;
                    }
                    auto* row = modes.data() + 6*d;
                    row[c] = 1.;
                    row[3] = (c == 0 ? -y : (c == 1 ? x : 0.));
                    row[4] = (c == 1 ? -z : (c == 2 ? y : 0.));
                    row[5] = (c == 2 ? -x : (c == 0 ? z : 0.));
                }
            }
        }
        modes = allreduceSum(modes, comm);
        std::vector<Real> restriction(n * 6, Real(0));
        std::vector<Real> constrained(n, Real(0));
        int local_lines = 0, local_means = 0;
        system.constraints().forEach([&](const auto& line) {
            if (!handler.getPartition().isOwned(line.slave_dof)) return;
            constrained[line.slave_dof] = 1.;
            ++local_lines;
            if (!line.entries.empty()) ++local_means;
            for (int k = 0; k < 6; ++k) {
                auto& value = restriction[6*line.slave_dof + k];
                value = modes[6*line.slave_dof + k];
                for (const auto& e : line.entries) value -= e.weight * modes[6*e.master_dof + k];
            }
        });
        EXPECT_EQ(math::dense_matrix_rank(allreduceSum(restriction, comm), n, 6), 6u);
        int counts[2]{local_lines, local_means};
        MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_INT, MPI_SUM, comm);
        EXPECT_EQ(counts[0], 6);
        EXPECT_EQ(counts[1], order == 1 && (full_halo || size == 1) ? 3 : 0);
        constrained = allreduceSum(constrained, comm);
        for (auto d : handler.getCellDofs(rank - first)) {
            if (constrained[d] != 0.) EXPECT_TRUE(system.constraints().isConstrained(d)) << d;
        }
    }
}

TEST(FESystemSerialParallelEquivalenceMPI, NaturalSymmetricGradientRemovesSixRigidMotions)
{
    checkNaturalRigidGauges(false);
    checkNaturalRigidGauges(true);
}

TEST(FESystemSerialParallelEquivalenceMPI, QuadraticEdgePinParticipatesInGlobalRigidRank)
{
    checkNaturalRigidGauges(false, 2);
    checkNaturalRigidGauges(true, 2);
}

TEST(FESystemSerialParallelEquivalenceMPI,
     GaugeDirichletAnchoringIsCommunicatorGlobal)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    const int rank = mpiRank(comm);
    const int size = mpiSize(comm);
    if (size != 2) {
        GTEST_SKIP() << "This communicator-wide gauge regression requires exactly 2 ranks";
    }

    const auto cell_owners = partitionTetraCellsRoundRobin(size);
    auto mesh = std::make_shared<FourTetraMeshAccess>(
        cell_owners, rank);
    const auto topology = buildFourTetraTopology(
        cell_owners, rank, size);
    auto space = spaces::Space(
        spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    systems::FESystem system(mesh);
    const auto field = system.addField(systems::FieldSpec{
        .name = "scalar",
        .space = space,
        .components = 1,
    });
    system.addOperator("diffusion");
    const auto state = forms::FormExpr::stateField(
        field, *space, "scalar");
    const auto test = forms::TestFunction(*space, "test");
    (void)systems::installFormulation(
        system,
        "diffusion",
        {field},
        forms::inner(forms::grad(state), forms::grad(test)).dx());

    // Model an active-side support constraint that applies on only one rank.
    // The callback declaration itself remains communicator-consistent, as it
    // must in production; only its partition-local algebraic contribution is
    // empty on rank 0.
    // Before communicator-global anchoring, rank 0 selected mean-zero
    // enforcement while rank 1 selected Anchored, and setup rejected the
    // divergent GaugeRegistry resolutions.
    std::vector<GlobalIndex> local_anchor_dofs;
    if (rank == 1) {
        local_anchor_dofs.push_back(0);
    }
    system.addConstraint(std::make_unique<constraints::DirichletBC>(
        std::move(local_anchor_dofs), 0.0));

    systems::SetupOptions options;
    options.dof_options.global_numbering =
        dofs::GlobalNumberingMode::GlobalIds;
    options.dof_options.ownership = dofs::OwnershipStrategy::VertexGID;
    options.dof_options.my_rank = rank;
    options.dof_options.world_size = size;
    options.dof_options.mpi_comm = comm;
    systems::SetupInputs inputs;
    inputs.topology_override = topology;
    ASSERT_NO_THROW(system.setup(options, inputs));

    // Parallel constraint synchronization happens after gauge resolution, so
    // both ranks correctly see this line by the time setup returns.  The
    // ASSERT_NO_THROW above is the regression: without the communicator-wide
    // evidence reduction, setup resolves mean-zero on rank 0 and anchored on
    // rank 1, then rejects the inconsistent GaugeRegistry resolutions.
    EXPECT_TRUE(system.constraints().isConstrained(0));

    const auto* registry = system.gaugeRegistryIfPresent();
    ASSERT_NE(registry, nullptr);
    const auto mode = std::find_if(
        registry->resolvedModes().begin(),
        registry->resolvedModes().end(),
        [field](const gauge::ResolvedMode& candidate) {
            return candidate.candidate.field == field &&
                   candidate.candidate.family ==
                       gauge::NullspaceModeFamily::ScalarConstant;
        });
    ASSERT_NE(mode, registry->resolvedModes().end());
    EXPECT_EQ(mode->status, gauge::GaugeStatus::Anchored);
    EXPECT_EQ(mode->policy, gauge::EnforcementPolicy::None);
}

TEST(FESystemSerialParallelEquivalenceMPI,
     AnalysisAndPreSetupRegistrationUseSystemSubcommunicator)
{
    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (world_size != 4) {
        GTEST_SKIP() << "This split-communicator regression requires exactly 4 MPI ranks";
    }

    const int color = world_rank / 2;
    MPI_Comm subcomm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &subcomm);
    ASSERT_NE(subcomm, MPI_COMM_NULL);
    struct SubcommunicatorGuard {
        MPI_Comm& communicator;
        ~SubcommunicatorGuard() { MPI_Comm_free(&communicator); }
    } subcomm_guard{subcomm};

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(subcomm, &rank);
    MPI_Comm_size(subcomm, &size);
    ASSERT_EQ(size, 2);

    // Equation modules register marker geometry before FESystem::setup(). A
    // native mesh must therefore expose its communicator during definition.
    auto native_mesh = svmp::create_mesh(svmp::MeshComm(subcomm));
    systems::FESystem pre_setup_system(native_mesh);
    int communicator_relation = MPI_UNEQUAL;
    MPI_Comm_compare(pre_setup_system.activeMpiCommunicator(),
                     subcomm,
                     &communicator_relation);
    EXPECT_TRUE(communicator_relation == MPI_IDENT ||
                communicator_relation == MPI_CONGRUENT);

    const auto cell_owners = partitionTetraCellsRoundRobin(size);
    const Real coordinate_scale = color == 0 ? Real(1.0) : Real(3.0);
    auto mesh = std::make_shared<FourTetraMeshAccess>(
        cell_owners, rank, coordinate_scale);
    const auto topo = buildFourTetraTopology(cell_owners, rank, size);
    auto system = buildCoupledNavierStokesLikeSystem(
        mesh,
        topo,
        subcomm,
        rank,
        size,
        /*assembler_name=*/"ParallelAssembler",
        GhostPolicy::OwnedRowsOnly);

    communicator_relation = MPI_UNEQUAL;
    MPI_Comm_compare(system.activeMpiCommunicator(),
                     subcomm,
                     &communicator_relation);
    EXPECT_TRUE(communicator_relation == MPI_IDENT ||
                communicator_relation == MPI_CONGRUENT);

    const auto* pattern = system.distributedSparsityIfAvailable("ns");
    ASSERT_NE(pattern, nullptr);
    const auto permutation = system.dofPermutation();
    ASSERT_TRUE(permutation);

    backends::FsilsFactory factory(/*dof_per_node=*/4,
                                   permutation,
                                   subcomm);
    auto matrix = factory.createMatrix(*pattern);
    auto* fsils_matrix = dynamic_cast<backends::FsilsMatrix*>(matrix.get());
    ASSERT_NE(fsils_matrix, nullptr);
    matrix->zero();

    const Real diagonal = color == 0 ? Real(2.0) : Real(-7.0);
    // Each global row is inserted by exactly one owner.  FSILS finalization
    // communicates that owned value to overlap copies; it does not sum one
    // contribution from every rank for an owner-only insertion.
    const Real local_diagonal = diagonal;
    const auto& dof_map = system.dofHandler().getDofMap();
    for (GlobalIndex row = 0; row < system.dofHandler().getNumDofs(); ++row) {
        if (dof_map.isOwnedDof(row)) {
            fsils_matrix->addValue(row, row, local_diagonal, AddMode::Add);
        }
    }
    matrix->finalizeAssembly();

    ASSERT_TRUE(system.updateAnalysisSummariesFromAssembledOperator(
        *matrix, "ns"));
    const auto* summaries = system.latestAnalysisSummaries();
    ASSERT_NE(summaries, nullptr);
    ASSERT_FALSE(summaries->discrete_matrices.empty());
    ASSERT_FALSE(summaries->mesh_geometry_quality.empty());

    const auto& matrix_summary = summaries->discrete_matrices.front();
    const auto& mesh_summary = summaries->mesh_geometry_quality.front();
    EXPECT_EQ(matrix_summary.scanned_row_count,
              static_cast<std::uint64_t>(system.dofHandler().getNumDofs()));
    EXPECT_NEAR(matrix_summary.max_abs_entry,
                std::abs(diagonal),
                1.0e-12);
    if (color == 0) {
        EXPECT_EQ(matrix_summary.negative_diagonal_count, 0u);
    } else {
        EXPECT_EQ(matrix_summary.negative_diagonal_count,
                  static_cast<std::uint64_t>(
                      system.dofHandler().getNumDofs()));
    }

    const std::array<double, 2> local_result{
        static_cast<double>(matrix_summary.max_abs_entry),
        static_cast<double>(mesh_summary.max_jacobian)};
    std::array<double, 8> world_results{};
    MPI_Allgather(local_result.data(),
                  static_cast<int>(local_result.size()),
                  MPI_DOUBLE,
                  world_results.data(),
                  static_cast<int>(local_result.size()),
                  MPI_DOUBLE,
                  MPI_COMM_WORLD);

    if (world_rank == 0) {
        EXPECT_NEAR(world_results[0], 2.0, 1.0e-12);
        EXPECT_NEAR(world_results[2], 2.0, 1.0e-12);
        EXPECT_NEAR(world_results[4], 7.0, 1.0e-12);
        EXPECT_NEAR(world_results[6], 7.0, 1.0e-12);
        EXPECT_NEAR(world_results[1], world_results[3], 1.0e-12);
        EXPECT_NEAR(world_results[5], world_results[7], 1.0e-12);
        EXPECT_GT(world_results[5], world_results[1] * 20.0);
    }
}

TEST(FESystemSerialParallelEquivalenceMPI, NativeSnapshotRestoresRankLocalMotionOnEveryRank)
{
    const auto rank = mpiRank(MPI_COMM_WORLD);
    auto base = std::make_shared<svmp::MeshBase>(3);
    base->build_from_arrays(3, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1},
                            {0, 4}, {0, 1, 2, 3}, {{svmp::CellFamily::Tetra, 4, 1}});
    base->finalize();
    auto mesh = svmp::create_mesh(std::move(base), svmp::MeshComm(MPI_COMM_WORLD));
    systems::FESystem system(mesh);
    int rollbacks = 0;
    system.addGeometryTransactionCallback({
        .name = "observe-restored-coordinates",
        .callback = [&](const systems::GeometryTransactionDiagnostics& event) {
            if (event.state == systems::GeometryTransactionState::RolledBack) {
                ++rollbacks;
                EXPECT_FALSE(mesh->has_current_coords());
            }
        }});
    auto accepted = system.captureMeshCoordinateSnapshot();
    if (rank == 0) {
        auto trial = mesh->local_mesh().X_ref();
        trial[3] = 1.2;
        mesh->local_mesh().set_current_coords(trial);
    }
    system.restoreMeshCoordinateSnapshot(std::move(accepted));
    EXPECT_FALSE(mesh->has_current_coords());
    EXPECT_EQ(rollbacks, 1);
}

} // namespace svmp::FE::assembly::testing
