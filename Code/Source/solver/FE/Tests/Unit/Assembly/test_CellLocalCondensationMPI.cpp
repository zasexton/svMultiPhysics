/* Copyright (c) Stanford University, The Regents of the University of
 * California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_CellLocalCondensationMPI.cpp
 * @brief Static condensation of a cell-local field on two ranks with a ghost cell.
 *
 * A two-quad strip; each rank owns one cell and computes the other as a ghost
 * cell. The shared retained DOFs belong to the lowest rank, so the Schur rows of
 * rank 0's owned retained rows need the complete cell-local blocks of rank 1's
 * cell: a condensed assembly computes each owned cell once, condenses it whole
 * and sends the rows the rank does not own to their owners. Per rank the matrix
 * and vector go to dense views (each rank receives its owned rows) and are
 * summed over the ranks; the condensed matrix and right-hand side, the
 * recovered cell-local correction and the full correction must equal the
 * monolithic system's on one rank (the dense Schur complement of the same
 * element blocks). A 4 x 3 grid variant runs at any rank count; a fall-back
 * to the monolithic solve seen on one rank is taken on every rank.
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Forms/Vocabulary.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/CellLocalCondensation.h"
#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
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

std::vector<Real> allreduceSum(std::span<const Real> local, MPI_Comm comm)
{
    std::vector<Real> global(local.size(), Real(0.0));
    MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()), MPI_DOUBLE, MPI_SUM, comm);
    return global;
}

class TwoQuadStripMeshAccess final : public IMeshAccess {
public:
    TwoQuadStripMeshAccess(std::vector<int> cell_owner_ranks, int my_rank)
        : cell_owner_ranks_(std::move(cell_owner_ranks))
        , my_rank_(my_rank)
    {
        nodes_ = {{
            {0.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {1.0, 0.0, 0.0},
            {1.0, 1.0, 0.0},
            {2.0, 0.0, 0.0},
            {2.0, 1.0, 0.0},
        }};
        cells_ = {{
            std::array<GlobalIndex, 4>{0, 2, 3, 1},
            std::array<GlobalIndex, 4>{2, 4, 5, 3},
        }};
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }

    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        GlobalIndex owned = 0;
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            if (isOwnedCell(c)) {
                ++owned;
            }
        }
        return owned;
    }

    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override
    {
        return cell_owner_ranks_.at(static_cast<std::size_t>(cell_id)) == my_rank_;
    }

    [[nodiscard]] ElementType getCellType(GlobalIndex) const override
    {
        return ElementType::Quad4;
    }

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

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex) const override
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
            if (isOwnedCell(c)) {
                callback(c);
            }
        }
    }

    void forEachBoundaryFace(int,
                             std::function<void(GlobalIndex, GlobalIndex)>) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override
    {
    }

private:
    std::vector<int> cell_owner_ranks_{};
    int my_rank_{0};
    std::array<std::array<Real, 3>, 6> nodes_{};
    std::array<std::array<GlobalIndex, 4>, 2> cells_{};
};

dofs::MeshTopologyInfo stripTopology(std::span<const int> owners, int my_rank, int world_size)
{
    dofs::MeshTopologyInfo topo;
    topo.n_cells = 2;
    topo.n_vertices = 6;
    topo.dim = 2;
    topo.cell2vertex_offsets = {0, 4, 8};
    topo.cell2vertex_data = {0, 2, 3, 1, 2, 4, 5, 3};
    topo.vertex_gids = {0, 1, 2, 3, 4, 5};
    topo.cell_gids = {0, 1};
    topo.cell_owner_ranks.assign(owners.begin(), owners.end());
    for (int r = 0; r < world_size; ++r) {
        if (r != my_rank) topo.neighbor_ranks.push_back(r);
    }
    return topo;
}

struct Strip {
    std::unique_ptr<systems::FESystem> sys;
    FieldId u{INVALID_FIELD_ID};
    FieldId z{INVALID_FIELD_ID};
    std::size_t n{0};
};

/// A continuous field u and a cell-local field z (Q1, discontinuous) with
/// nonsymmetric couplings inside each cell.
Strip buildStrip(bool condensed, bool distributed, MPI_Comm comm)
{
    const int rank = distributed ? mpiRank(comm) : 0;
    const int size = distributed ? mpiSize(comm) : 1;
    const std::vector<int> owners = distributed ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
    auto mesh = std::make_shared<TwoQuadStripMeshAccess>(owners, rank);
    Strip s;
    s.sys = std::make_unique<systems::FESystem>(mesh);
    auto& sys = *s.sys;
    auto H1 = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    auto L2 = spaces::Space(spaces::SpaceType::L2, ElementType::Quad4, 1, 1);
    s.u = sys.addField(systems::FieldSpec{.name = "u", .space = H1, .components = 1});
    s.z = sys.addField(systems::FieldSpec{.name = "z", .space = L2, .components = 1});
    sys.addOperator("op");
    const auto u = forms::FormExpr::stateField(s.u, *H1, "u");
    const auto z = forms::FormExpr::stateField(s.z, *L2, "z");
    const auto v = forms::TestFunction(*H1, "v");
    const auto w = forms::TestFunction(*L2, "w");
    const auto c = [](Real x) { return forms::FormExpr::constant(x); };
    const auto x = forms::component(forms::x(), 0);
    const auto residual =
        (forms::inner(forms::grad(u), forms::grad(v)) + c(1.3) * u * v + c(0.6) * z * v - x * v).dx() +
        (c(2.0) * z * w + c(0.4) * u * w + c(0.25) * forms::component(forms::grad(u), 0) * w + u * u * w -
         c(0.7) * w)
            .dx();
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    (void)systems::installFormulation(sys, "op", {s.u, s.z}, residual, install);
    if (condensed) sys.condenseCellLocalFields("op", {s.z});
    systems::SetupOptions opts;
    opts.assembly_options.deterministic = true;
    opts.assembly_options.overlap_communication = false;
    opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    opts.dof_options.my_rank = rank;
    opts.dof_options.world_size = size;
    opts.dof_options.mpi_comm = distributed ? comm : MPI_COMM_SELF;
    systems::SetupInputs inputs;
    inputs.topology_override = stripTopology(owners, rank, size);
    sys.setup(opts, inputs);
    s.n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    return s;
}

struct Assembled {
    std::vector<Real> J;   ///< n x n, summed over ranks
    std::vector<Real> r;   ///< n, summed over ranks
};

Assembled assemble(Strip& s, const std::vector<Real>& state, bool condense, bool distributed, MPI_Comm comm)
{
    systems::SystemStateView view;
    view.time = 0.0;
    view.dt = 1.0;
    view.u = state;
    systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;
    req.condense_cell_local_fields = condense;
    DenseSystemView dense(static_cast<GlobalIndex>(s.n));
    dense.zero();
    const auto result = s.sys->assemble(req, view, &dense, &dense);
    EXPECT_TRUE(result.success) << result.error_message;
    Assembled a;
    a.J.assign(dense.matrixData().begin(), dense.matrixData().end());
    a.r.assign(dense.vectorData().begin(), dense.vectorData().end());
    if (distributed) {
        a.J = allreduceSum(a.J, comm);
        a.r = allreduceSum(a.r, comm);
    }
    return a;
}

std::vector<Real> denseSolve(std::vector<Real> a, std::vector<Real> b)
{
    const auto n = b.size();
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1; i < n; ++i)
            if (std::abs(a[i * n + k]) > std::abs(a[p * n + k])) p = i;
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) std::swap(a[k * n + j], a[p * n + j]);
            std::swap(b[k], b[p]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const Real f = a[i * n + k] / a[k * n + k];
            for (std::size_t j = k; j < n; ++j) a[i * n + j] -= f * a[k * n + j];
            b[i] -= f * b[k];
        }
    }
    std::vector<Real> x(n);
    for (std::size_t ii = n; ii-- > 0;) {
        Real t = b[ii];
        for (std::size_t j = ii + 1; j < n; ++j) t -= a[ii * n + j] * x[j];
        x[ii] = t / a[ii * n + ii];
    }
    return x;
}

Real maxAbs(const std::vector<Real>& v)
{
    Real m = 0.0;
    for (const auto x : v) m = std::max(m, std::abs(x));
    return m;
}

} // namespace

TEST(CellLocalCondensationMPI, GhostCellBlocksGiveTheMonolithicCorrection)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    if (mpiSize(comm) != 2) {
        GTEST_SKIP() << "This regression uses a fixed two-cell strip; run with exactly 2 MPI ranks";
    }
    const int rank = mpiRank(comm);
    auto cond = buildStrip(/*condensed=*/true, /*distributed=*/true, comm);
    auto mono = buildStrip(/*condensed=*/false, /*distributed=*/false, comm);
    ASSERT_EQ(cond.n, mono.n);
    const auto n = cond.n;
    // The shared DOFs belong to rank 0, and rank 0 computes rank 1's cell.
    ASSERT_EQ(cond.sys->meshAccess().numOwnedCells(), 1);
    ASSERT_EQ(cond.sys->meshAccess().numCells(), 2);
    std::vector<Real> state(n);
    for (std::size_t i = 0; i < n; ++i) state[i] = 0.2 + 0.07 * static_cast<Real>(i) - 0.01 * static_cast<Real>(i * i);

    const auto M = assemble(mono, state, false, false, comm);
    const auto C = assemble(cond, state, true, true, comm);
    // The distributed monolithic assembly equals the one-rank one (same
    // numbering and blocks): the reference is the monolithic system.
    auto mono_dist = buildStrip(/*condensed=*/false, /*distributed=*/true, comm);
    const auto MD = assemble(mono_dist, state, false, true, comm);
    {
        Real d = 0.0;
        for (std::size_t i = 0; i < n * n; ++i) d = std::max(d, std::abs(MD.J[i] - M.J[i]));
        for (std::size_t i = 0; i < n; ++i) d = std::max(d, std::abs(MD.r[i] - M.r[i]));
        ASSERT_LE(d, 1e-13 * std::max(maxAbs(M.J), Real(1.0))) << "distributed and one-rank monolithic systems differ";
    }

    // Reference: the dense Schur complement of the monolithic system.
    std::vector<std::size_t> zd, xd;
    for (std::size_t i = 0; i < n; ++i) {
        const bool is_z = static_cast<GlobalIndex>(i) >= mono.sys->fieldDofOffset(mono.z);
        (is_z ? zd : xd).push_back(i);
    }
    const auto nz = zd.size();
    std::vector<Real> Jzz(nz * nz);
    for (std::size_t a = 0; a < nz; ++a)
        for (std::size_t b = 0; b < nz; ++b) Jzz[a * nz + b] = M.J[zd[a] * n + zd[b]];
    std::vector<Real> S(n * n, 0.0);
    std::vector<Real> rhs(n, 0.0);
    {
        // W = Jzz^-1 [J_zx | r_z]
        std::vector<std::vector<Real>> W;
        for (const auto col : xd) {
            std::vector<Real> b(nz);
            for (std::size_t a = 0; a < nz; ++a) b[a] = M.J[zd[a] * n + col];
            W.push_back(denseSolve(Jzz, b));
        }
        std::vector<Real> rz(nz);
        for (std::size_t a = 0; a < nz; ++a) rz[a] = M.r[zd[a]];
        const auto y = denseSolve(Jzz, rz);
        for (std::size_t i = 0; i < xd.size(); ++i) {
            for (std::size_t j = 0; j < xd.size(); ++j) {
                Real s = M.J[xd[i] * n + xd[j]];
                for (std::size_t a = 0; a < nz; ++a) s -= M.J[xd[i] * n + zd[a]] * W[j][a];
                S[xd[i] * n + xd[j]] = s;
            }
            Real t = M.r[xd[i]];
            for (std::size_t a = 0; a < nz; ++a) t -= M.J[xd[i] * n + zd[a]] * y[a];
            rhs[xd[i]] = t;
        }
        for (const auto i : zd) S[i * n + i] = 1.0;
    }
    std::vector<Real> dS(n * n);
    for (std::size_t i = 0; i < n * n; ++i) dS[i] = C.J[i] - S[i];
    const Real matrix_defect = maxAbs(dS) / maxAbs(S);
    std::vector<Real> dr(n);
    for (std::size_t i = 0; i < n; ++i) dr[i] = C.r[i] - M.r[i];
    const Real residual_defect = maxAbs(dr) / maxAbs(M.r);

    // The condensed right-hand side through the service (each rank shifts its
    // owned retained rows and zeroes its owned cell-local rows).
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_TRUE(factory);
    auto vec = factory->createVector(static_cast<GlobalIndex>(n));
    auto set_vec = [&](const std::vector<Real>& values) {
        auto view = vec->createAssemblyView();
        view->beginAssemblyPhase();
        for (std::size_t i = 0; i < n; ++i) view->addVectorEntry(static_cast<GlobalIndex>(i), values[i], AddMode::Insert);
        view->finalizeAssembly();
    };
    set_vec(C.r);
    auto* condensation = cond.sys->cellLocalCondensation("op");
    ASSERT_NE(condensation, nullptr);
    condensation->applyToRightHandSide(*vec);
    std::vector<Real> delta(n);
    {
        const auto local = vec->localSpan();
        for (std::size_t i = 0; i < n; ++i) delta[i] = local[i] - C.r[i];
    }
    delta = allreduceSum(delta, comm);
    std::vector<Real> crhs(n);
    for (std::size_t i = 0; i < n; ++i) crhs[i] = C.r[i] + delta[i];
    std::vector<Real> drhs(n);
    for (std::size_t i = 0; i < n; ++i) drhs[i] = crhs[i] - rhs[i];
    const Real rhs_defect = maxAbs(drhs) / maxAbs(rhs);

    // Solve the condensed system, recover dz on the owning ranks, compare with
    // the monolithic correction.
    const auto dx = denseSolve(C.J, crhs);
    const auto recovered = condensation->recoveredValues(
        [&](GlobalIndex dof) { return C.r[static_cast<std::size_t>(dof)]; },
        [&](GlobalIndex dof) { return dx[static_cast<std::size_t>(dof)]; });
    std::vector<Real> dz(n, 0.0);
    for (const auto& [dof, value] : recovered) dz[static_cast<std::size_t>(dof)] = value;
    dz = allreduceSum(dz, comm);
    std::vector<Real> du = dx;
    for (const auto i : zd) du[i] = dz[i];
    const auto ref = denseSolve(M.J, M.r);
    std::vector<Real> ddu(n);
    for (std::size_t i = 0; i < n; ++i) ddu[i] = du[i] - ref[i];
    const Real correction_defect = maxAbs(ddu) / maxAbs(ref);
    if (rank == 0) {
        std::printf("[condensation MPI] 2 ranks, ghost cell: condensed matrix %.2e, residual %.2e, right-hand side "
                    "%.2e, correction %.2e (relative to the monolithic system on one rank)\n",
                    matrix_defect, residual_defect, rhs_defect, correction_defect);
    }
    EXPECT_LE(matrix_defect, 1e-12);
    EXPECT_LE(residual_defect, 1e-12);
    EXPECT_LE(rhs_defect, 1e-12);
    EXPECT_LE(correction_defect, 1e-12);
}


 

namespace {
class GridMeshAccess final : public IMeshAccess {
public:
    /// Explicit local cells (quads), their owners and the global ids of the
    /// local vertices and cells.
    GridMeshAccess(std::vector<std::array<Real, 3>> nodes, std::vector<std::array<GlobalIndex, 4>> cells,
                   std::vector<int> owners, std::vector<GlobalIndex> vertex_gids, std::vector<GlobalIndex> cell_gids,
                   int my_rank)
        : owners_(std::move(owners))
        , my_rank_(my_rank)
        , nodes_(std::move(nodes))
        , cells_(std::move(cells))
        , vertex_gids_(std::move(vertex_gids))
        , cell_gids_(std::move(cell_gids))
    {
    }
    GridMeshAccess(int nx, int ny, std::vector<int> owners, int my_rank)
        : nx_(nx), ny_(ny), owners_(std::move(owners)), my_rank_(my_rank)
    {
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) nodes_.push_back({static_cast<Real>(i), static_cast<Real>(j) * 0.8 + 0.1 * i, 0.0});
        for (int cj = 0; cj < ny; ++cj)
            for (int ci = 0; ci < nx; ++ci) {
                const auto id = [&](int i, int j) { return static_cast<GlobalIndex>(j * (nx + 1) + i); };
                cells_.push_back({id(ci, cj), id(ci + 1, cj), id(ci + 1, cj + 1), id(ci, cj + 1)});
            }
    }
    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        GlobalIndex c = 0;
        for (GlobalIndex k = 0; k < numCells(); ++k) c += isOwnedCell(k) ? 1 : 0;
        return c;
    }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex c) const override { return owners_.at(static_cast<std::size_t>(c)) == my_rank_; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return ElementType::Quad4; }
    void getCellNodes(GlobalIndex c, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(c));
        nodes.assign(cell.begin(), cell.end());
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex n) const override { return nodes_.at(static_cast<std::size_t>(n)); }
    void getCellCoordinates(GlobalIndex c, std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(c));
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) coords[i] = nodes_.at(static_cast<std::size_t>(cell[i]));
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override { return 0; }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return -1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override { return {0, 0}; }
    void forEachCell(std::function<void(GlobalIndex)> cb) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) cb(c);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> cb) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c)
            if (isOwnedCell(c)) cb(c);
    }
    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)>) const override {}
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

    dofs::MeshTopologyInfo topology(int world_size) const
    {
        dofs::MeshTopologyInfo topo;
        topo.n_cells = numCells();
        topo.n_vertices = static_cast<GlobalIndex>(nodes_.size());
        topo.dim = 2;
        topo.cell2vertex_offsets.push_back(0);
        for (const auto& cell : cells_) {
            for (const auto v : cell) topo.cell2vertex_data.push_back(v);
            topo.cell2vertex_offsets.push_back(static_cast<decltype(topo.cell2vertex_offsets)::value_type>(topo.cell2vertex_data.size()));
        }
        for (std::size_t v = 0; v < nodes_.size(); ++v)
            topo.vertex_gids.push_back(vertex_gids_.empty() ? static_cast<GlobalIndex>(v) : vertex_gids_[v]);
        for (GlobalIndex c = 0; c < numCells(); ++c)
            topo.cell_gids.push_back(cell_gids_.empty() ? c : cell_gids_[static_cast<std::size_t>(c)]);
        topo.cell_owner_ranks.assign(owners_.begin(), owners_.end());
        for (int r = 0; r < world_size; ++r)
            if (r != my_rank_) topo.neighbor_ranks.push_back(r);
        return topo;
    }

private:
    int nx_{0}, ny_{0};
    std::vector<int> owners_;
    int my_rank_{0};
    std::vector<std::array<Real, 3>> nodes_;
    std::vector<std::array<GlobalIndex, 4>> cells_;
    std::vector<GlobalIndex> vertex_gids_;
    std::vector<GlobalIndex> cell_gids_;
};

Strip buildGrid(int nx, int ny, const std::vector<int>& owners_in, bool condensed, bool distributed, MPI_Comm comm,
                const std::function<void(dofs::MeshTopologyInfo&)>& edit_topology = {})
{
    const int rank = distributed ? mpiRank(comm) : 0;
    const int size = distributed ? mpiSize(comm) : 1;
    const std::vector<int> owners = distributed ? owners_in : std::vector<int>(owners_in.size(), 0);
    auto mesh = std::make_shared<GridMeshAccess>(nx, ny, owners, rank);
    Strip s;
    s.sys = std::make_unique<systems::FESystem>(mesh);
    auto& sys = *s.sys;
    auto H1 = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    auto L2 = spaces::Space(spaces::SpaceType::L2, ElementType::Quad4, 1, 1);
    s.u = sys.addField(systems::FieldSpec{.name = "u", .space = H1, .components = 1});
    s.z = sys.addField(systems::FieldSpec{.name = "z", .space = L2, .components = 1});
    sys.addOperator("op");
    const auto u = forms::FormExpr::stateField(s.u, *H1, "u");
    const auto z = forms::FormExpr::stateField(s.z, *L2, "z");
    const auto v = forms::TestFunction(*H1, "v");
    const auto w = forms::TestFunction(*L2, "w");
    const auto c = [](Real x) { return forms::FormExpr::constant(x); };
    const auto x = forms::component(forms::x(), 0);
    const auto residual =
        (forms::inner(forms::grad(u), forms::grad(v)) + c(1.3) * u * v + c(0.6) * z * v + z * z * v - x * v).dx() +
        (c(2.0) * z * w + c(0.4) * u * w + c(0.25) * forms::component(forms::grad(u), 0) * w + u * u * w -
         c(0.7) * w + c(0.3) * forms::component(forms::grad(z), 1) * w)
            .dx();
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    (void)systems::installFormulation(sys, "op", {s.u, s.z}, residual, install);
    if (condensed) sys.condenseCellLocalFields("op", {s.z});
    systems::SetupOptions opts;
    opts.assembly_options.deterministic = true;
    opts.assembly_options.overlap_communication = false;
    opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    opts.dof_options.my_rank = rank;
    opts.dof_options.world_size = size;
    opts.dof_options.mpi_comm = distributed ? comm : MPI_COMM_SELF;
    systems::SetupInputs inputs;
    inputs.topology_override = mesh->topology(size);
    if (edit_topology) edit_topology(*inputs.topology_override);
    sys.setup(opts, inputs);
    s.n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    return s;
}
} // namespace

// The same check on a 4 x 3 Quad4 grid at any rank count (CTest runs 2 and 4):
// vertical slabs of cells, and at 4 ranks quadrants, so that one vertex is
// shared by four ranks' cells; a nonlinear and a cell-local gradient coupling
// in the cell-local rows.  Every rank holds every cell (the others as ghosts).
TEST(CellLocalCondensationMPI, GridCorrectionDoesNotDependOnTheRankCount)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    const int size = mpiSize(comm);
    const int rank = mpiRank(comm);
    const int nx = 4, ny = 3;
    std::vector<int> owners(static_cast<std::size_t>(nx * ny));
    for (int cj = 0; cj < ny; ++cj)
        for (int ci = 0; ci < nx; ++ci) owners[static_cast<std::size_t>(cj * nx + ci)] = (ci * size) / nx;   // vertical slabs
    if (size == 4) {
        // quadrants (a vertex shared by four ranks' cells)
        for (int cj = 0; cj < ny; ++cj)
            for (int ci = 0; ci < nx; ++ci) owners[static_cast<std::size_t>(cj * nx + ci)] = (ci >= nx / 2 ? 1 : 0) + (cj >= 1 ? 2 : 0);
    }
    auto cond = buildGrid(nx, ny, owners, true, true, comm);
    auto mono = buildGrid(nx, ny, owners, false, false, comm);
    const auto n = cond.n;
    std::vector<Real> state(n);
    for (std::size_t i = 0; i < n; ++i) state[i] = 0.2 + 0.07 * std::sin(1.3 * static_cast<Real>(i)) - 0.01 * static_cast<Real>(i % 7);
    const auto M = assemble(mono, state, false, false, comm);
    const auto C = assemble(cond, state, true, true, comm);
    std::vector<std::size_t> zd, xd;
    for (std::size_t i = 0; i < n; ++i) (static_cast<GlobalIndex>(i) >= mono.sys->fieldDofOffset(mono.z) ? zd : xd).push_back(i);
    const auto nz = zd.size();
    std::vector<Real> Jzz(nz * nz);
    for (std::size_t a = 0; a < nz; ++a)
        for (std::size_t b = 0; b < nz; ++b) Jzz[a * nz + b] = M.J[zd[a] * n + zd[b]];
    std::vector<Real> S(n * n, 0.0), rhs(n, 0.0);
    {
        std::vector<std::vector<Real>> W;
        for (const auto col : xd) {
            std::vector<Real> b(nz);
            for (std::size_t a = 0; a < nz; ++a) b[a] = M.J[zd[a] * n + col];
            W.push_back(denseSolve(Jzz, b));
        }
        std::vector<Real> rz(nz);
        for (std::size_t a = 0; a < nz; ++a) rz[a] = M.r[zd[a]];
        const auto y = denseSolve(Jzz, rz);
        for (std::size_t i = 0; i < xd.size(); ++i) {
            for (std::size_t j = 0; j < xd.size(); ++j) {
                Real s = M.J[xd[i] * n + xd[j]];
                for (std::size_t a = 0; a < nz; ++a) s -= M.J[xd[i] * n + zd[a]] * W[j][a];
                S[xd[i] * n + xd[j]] = s;
            }
            Real t = M.r[xd[i]];
            for (std::size_t a = 0; a < nz; ++a) t -= M.J[xd[i] * n + zd[a]] * y[a];
            rhs[xd[i]] = t;
        }
        for (const auto i : zd) S[i * n + i] = 1.0;
    }
    std::vector<Real> dS(n * n);
    for (std::size_t i = 0; i < n * n; ++i) dS[i] = C.J[i] - S[i];
    std::vector<Real> dr(n);
    for (std::size_t i = 0; i < n; ++i) dr[i] = C.r[i] - M.r[i];
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto vec = factory->createVector(static_cast<GlobalIndex>(n));
    {
        auto view = vec->createAssemblyView();
        view->beginAssemblyPhase();
        for (std::size_t i = 0; i < n; ++i) view->addVectorEntry(static_cast<GlobalIndex>(i), C.r[i], AddMode::Insert);
        view->finalizeAssembly();
    }
    auto* condensation = cond.sys->cellLocalCondensation("op");
    ASSERT_NE(condensation, nullptr);
    condensation->applyToRightHandSide(*vec);
    std::vector<Real> delta(n);
    {
        const auto local = vec->localSpan();
        for (std::size_t i = 0; i < n; ++i) delta[i] = local[i] - C.r[i];
    }
    delta = allreduceSum(delta, comm);
    std::vector<Real> crhs(n), drhs(n);
    for (std::size_t i = 0; i < n; ++i) {
        crhs[i] = C.r[i] + delta[i];
        drhs[i] = crhs[i] - rhs[i];
    }
    const auto dx = denseSolve(C.J, crhs);
    const auto recovered = condensation->recoveredValues([&](GlobalIndex d) { return C.r[static_cast<std::size_t>(d)]; },
                                                         [&](GlobalIndex d) { return dx[static_cast<std::size_t>(d)]; });
    std::vector<Real> dz(n, 0.0);
    for (const auto& [d, v] : recovered) dz[static_cast<std::size_t>(d)] = v;
    dz = allreduceSum(dz, comm);
    std::vector<Real> du = dx;
    for (const auto i : zd) du[i] = dz[i];
    const auto ref = denseSolve(M.J, M.r);
    std::vector<Real> ddu(n);
    for (std::size_t i = 0; i < n; ++i) ddu[i] = du[i] - ref[i];
    const auto& st = condensation->statistics();
    std::printf("[condensation MPI grid] %d ranks, rank %d: cells %zu owned %zu factored %zu schur entries %zu | matrix %.2e residual %.2e rhs %.2e correction %.2e\n",
                size, rank, st.cells, st.owned_cells, st.factored_cells, st.schur_entries, maxAbs(dS) / maxAbs(S),
                maxAbs(dr) / maxAbs(M.r), maxAbs(drhs) / maxAbs(rhs), maxAbs(ddu) / maxAbs(ref));
    std::fflush(stdout);
    EXPECT_LE(maxAbs(dS) / maxAbs(S), 1e-12);
    EXPECT_LE(maxAbs(dr) / maxAbs(M.r), 1e-12);
    EXPECT_LE(maxAbs(drhs) / maxAbs(rhs), 1e-12);
    EXPECT_LE(maxAbs(ddu) / maxAbs(ref), 1e-12);
}

// The rank that condenses a cell (its owner) must own the cell's cell-local
// rows.  The DOF handler gives a cell's DOFs to the cell owner of the DOF
// topology; here the topology names rank 1 as the owner of a cell the mesh
// gives to rank 0, so rank 0 would condense a cell whose cell-local rows
// rank 1 owns (and rank 1 owns the rows of a cell it does not condense):
// refused on both ranks.
TEST(CellLocalCondensationMPI, CellLocalRowsOwnedAwayFromTheirCellAreRefused)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    if (mpiSize(comm) != 2) {
        GTEST_SKIP() << "This regression splits one cell between two ranks; run with exactly 2 MPI ranks";
    }
    const int rank = mpiRank(comm);
    const int nx = 4, ny = 3;
    std::vector<int> owners(static_cast<std::size_t>(nx * ny));
    for (int cj = 0; cj < ny; ++cj)
        for (int ci = 0; ci < nx; ++ci) owners[static_cast<std::size_t>(cj * nx + ci)] = (ci * 2) / nx;
    std::string message;
    try {
        (void)buildGrid(nx, ny, owners, /*condensed=*/true, /*distributed=*/true, comm,
                        [](dofs::MeshTopologyInfo& topology) { topology.cell_owner_ranks[0] = 1; });
    } catch (const std::exception& e) {
        message = e.what();
    }
    std::printf("[condensation MPI split ownership] rank %d: %s\n", rank,
                message.substr(0, std::min<std::size_t>(message.size(), 300)).c_str());
    std::fflush(stdout);
    EXPECT_NE(message.find("must own the cell's cell-local rows"), std::string::npos) << message;
    MPI_Barrier(comm);
}

// A configuration the condensed solve cannot take resolves to the monolithic
// solve on every rank with the same reason, even when only one rank sees it:
// here only rank 1 asks for two assembly threads (rank 1 also holds no ghost
// cell, which a condensed assembly does not need).
TEST(CellLocalCondensationMPI, SetupFallBackIsCollective)
{
    MPI_Comm comm = MPI_COMM_WORLD;
    if (mpiSize(comm) != 2) {
        GTEST_SKIP() << "This regression uses a fixed two-cell strip; run with exactly 2 MPI ranks";
    }
    const int rank = mpiRank(comm);
    std::shared_ptr<GridMeshAccess> mesh;
    if (rank == 0) {
        mesh = std::make_shared<GridMeshAccess>(
            std::vector<std::array<Real, 3>>{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {1, 1, 0}, {2, 0, 0}, {2, 1, 0}},
            std::vector<std::array<GlobalIndex, 4>>{{0, 2, 3, 1}, {2, 4, 5, 3}}, std::vector<int>{0, 1},
            std::vector<GlobalIndex>{0, 1, 2, 3, 4, 5}, std::vector<GlobalIndex>{0, 1}, rank);
    } else {
        mesh = std::make_shared<GridMeshAccess>(
            std::vector<std::array<Real, 3>>{{1, 0, 0}, {2, 0, 0}, {2, 1, 0}, {1, 1, 0}},
            std::vector<std::array<GlobalIndex, 4>>{{0, 1, 2, 3}}, std::vector<int>{1},
            std::vector<GlobalIndex>{2, 4, 5, 3}, std::vector<GlobalIndex>{1}, rank);
    }
    systems::FESystem sys(mesh);
    auto H1 = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    auto L2 = spaces::Space(spaces::SpaceType::L2, ElementType::Quad4, 1, 1);
    const auto uf = sys.addField(systems::FieldSpec{.name = "u", .space = H1, .components = 1});
    const auto zf = sys.addField(systems::FieldSpec{.name = "z", .space = L2, .components = 1});
    sys.addOperator("op");
    const auto u = forms::FormExpr::stateField(uf, *H1, "u");
    const auto z = forms::FormExpr::stateField(zf, *L2, "z");
    const auto v = forms::TestFunction(*H1, "v");
    const auto w = forms::TestFunction(*L2, "w");
    (void)systems::installFormulation(sys, "op", {uf, zf},
                                      (forms::inner(forms::grad(u), forms::grad(v)) + z * v).dx() +
                                          (forms::FormExpr::constant(2.0) * z * w + u * w).dx());
    sys.condenseCellLocalFields("op", {zf});
    systems::SetupOptions opts;
    opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    opts.dof_options.my_rank = rank;
    opts.dof_options.world_size = 2;
    opts.dof_options.mpi_comm = comm;
    if (rank == 1) {
        opts.assembly_options.num_threads = 2;
    }
    systems::SetupInputs inputs;
    inputs.topology_override = mesh->topology(2);
    std::string message;
    try {
        sys.setup(opts, inputs);
    } catch (const std::exception& e) {
        message = e.what();
    }
    EXPECT_EQ(message, "") << "rank " << rank;
    EXPECT_EQ(sys.cellLocalCondensation("op"), nullptr) << "rank " << rank << " condenses";
    const auto reason = sys.cellLocalCondensationFallback("op");
    EXPECT_NE(reason.find("one assembly thread"), std::string::npos) << "rank " << rank << ": " << reason;
    std::printf("[condensation MPI fall-back] rank %d condenses=%d: %s\n", rank,
                sys.cellLocalCondensation("op") != nullptr ? 1 : 0, reason.c_str());
    std::fflush(stdout);
    MPI_Barrier(comm);
}

} // namespace svmp::FE::assembly::testing
