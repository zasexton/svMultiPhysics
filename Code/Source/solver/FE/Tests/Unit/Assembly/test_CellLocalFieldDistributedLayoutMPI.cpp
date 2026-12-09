/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_CellLocalFieldDistributedLayoutMPI.cpp
 * @brief Systems that mix cell-local fields with other fields on any number of
 *        ranks: the backend layout (one row per DOF, the owner of a cell's DOFs
 *        is the cell's owner) and runs that do not depend on the rank count.
 *
 * Run with 1, 2 and 4 ranks.  Each run is compared with the same problem on
 * MPI_COMM_SELF (Eigen) through keys that do not depend on the partition
 * (field, vertex or cell global id, index on the entity):
 *  - a per-cell ODE (a cell-local vector field next to a nodal scalar field):
 *    residual and Jacobian action before any solve (ghost entries poisoned
 *    until their update), then BDF2 and first-order generalized-alpha runs
 *    with a forced rejection and retry;
 *  - a saddle point with a dynamic subscale closure (constrained field,
 *    multiplier, cell-local copy of the constrained field's space): the
 *    declared overlap start, its round-off floors and decisions, then
 *    generalized-alpha steps: Newton counts, accepted states, rates and
 *    every history level;
 *  - the same start with edge DOFs (second-order spaces on Triangle3 and
 *    Quad4 cells): probe gains, start rate and floors.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH && defined(FE_HAS_EIGEN) && FE_HAS_EIGEN

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/DofPermutation.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Constraints/DirichletBC.h"
#include "Forms/DynamicSubscale.h"
#include "Forms/FormExpr.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/Vocabulary.h"
#include "Sparsity/DistributedSparsityPattern.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/SystemState.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/Assembly/DistributedLayoutTestHelpers.h"
#include "Tests/Unit/TimedLinearSolver.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/OverlappingFieldInitialization.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>

namespace svmp::FE::test::layout {
namespace {

namespace ts = svmp::FE::timestepping;

int worldRank()
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
}

int worldSize()
{
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
}

long long sumOverRanks(long long v)
{
    long long total = 0;
    MPI_Allreduce(&v, &total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return total;
}

forms::FormExpr c(double v)
{
    return forms::FormExpr::constant(v);
}

/// The cell kernels of @p op that do not run compiled (residual and tangent).
std::string interpretedCellTerms(const systems::FESystem& sys, const std::string& op)
{
    std::string out;
    const auto check = [&](const std::shared_ptr<assembly::AssemblyKernel>& kernel, bool residual, bool tangent) {
        const auto* wrapper = dynamic_cast<const forms::jit::JITKernelWrapper*>(kernel.get());
        if (wrapper == nullptr) {
            out += "kernel without a JIT wrapper; ";
            return;
        }
        if (residual && !wrapper->hasCompiledResidualDispatch(forms::IntegralDomain::Cell, -1)) out += "residual interpreted; ";
        if (tangent && !wrapper->hasCompiledTangentDispatch(forms::IntegralDomain::Cell, -1)) out += "tangent interpreted; ";
    };
    int kernels = 0;
    for (const auto& term : sys.operatorDefinition(op).cells) {
        const auto* fused = dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get());
        if (fused == nullptr) {
            ++kernels;
            check(term.kernel, true, true);
            continue;
        }
        for (std::size_t b = 0; b < fused->numBlocks(); ++b) {
            const auto& block = fused->blockSpec(b);
            if (!block.fallback_kernel || (!block.want_vector && !block.want_matrix)) continue;
            ++kernels;
            check(block.fallback_kernel, block.want_vector, block.want_matrix);
        }
    }
    if (kernels == 0) out += "no cell kernels; ";
    return out;
}

/// The production install: compiled residual and symbolic tangent.
systems::FormInstallOptions compiledInstall()
{
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    return install;
}

/// FSILS with the system's backend layout (its block size and permutation)
/// on the partitioned mesh, primed by a matrix of @p op so that the vectors
/// take the layout; Eigen for the serial reference.
std::unique_ptr<backends::BackendFactory> makeFactory(const systems::FESystem& sys, bool partitioned,
                                                      const std::string& op)
{
    if (!partitioned) {
        return backends::BackendFactory::create(backends::BackendKind::Eigen);
    }
    backends::BackendFactory::CreateOptions create;
    const auto perm = sys.dofPermutation();
    create.dof_per_node = perm && perm->dof_per_node > 0 ? perm->dof_per_node : 1;
    create.dof_permutation = perm;
    create.mpi_comm = MPI_COMM_WORLD;
    auto factory = backends::BackendFactory::create(backends::BackendKind::FSILS, create);
    if (const auto* dist = sys.distributedSparsityIfAvailable(op)) {
        (void)factory->createMatrix(*dist);
    } else {
        (void)factory->createMatrix(sys.sparsity(op));
    }
    return factory;
}

std::unique_ptr<backends::GenericMatrix> makeMatrix(const systems::FESystem& sys, const backends::BackendFactory& factory,
                                                    bool partitioned, const std::string& op)
{
    const auto* dist = sys.distributedSparsityIfAvailable(op);
    if (partitioned && dist != nullptr) {
        return factory.createMatrix(*dist);
    }
    return factory.createMatrix(sys.sparsity(op));
}

backends::SolverOptions directSolve()
{
    backends::SolverOptions o;
    o.method = backends::SolverMethod::Direct;
    return o;
}

// ---------------------------------------------------------------------------
// The per-cell ODE: z' + beta z = g(x, t) on every cell (z cell-local, the
// copy of the P1 vector space), y' + beta_y y = g_y(x, t) (y nodal).
// ---------------------------------------------------------------------------

struct OdeModel {
    std::unique_ptr<systems::FESystem> sys;
    FieldId z{INVALID_FIELD_ID};
    FieldId y{INVALID_FIELD_ID};
};

OdeModel buildOde(std::shared_ptr<svmp::Mesh> mesh, const GridArrays& g, bool compiled)
{
    OdeModel m;
    m.sys = std::make_unique<systems::FESystem>(mesh);
    systems::FieldBinding fields(*m.sys, "cell-local layout test");
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, g.type, 1, g.dim));
    const auto Y = fields.unknown("y", spaces::Space(spaces::SpaceType::H1, g.type, 1, 1));
    m.z = Z.id;
    m.y = Y.id;
    const auto x = forms::x();
    const auto t = forms::t();
    const auto x0 = forms::component(x, 0);
    const auto x1 = forms::component(x, 1);
    const auto a = (c(1.0) + t - t * t) * (c(1.0) + c(2.0) * x0 - x1);
    const auto b = forms::exp(-t) * (x0 + c(3.0) * x1);
    const auto load = g.dim == 2 ? forms::as_vector({a, b})
                                 : forms::as_vector({a + forms::component(x, 2), b, (c(2.0) + t) * (c(1.0) - forms::component(x, 2) + x0)});
    const auto load_y = (c(1.0) + t) * (c(2.0) - x0 + x1);
    const auto spatial = (c(2.5) * forms::inner(Z.state, Z.test)).dx() - forms::inner(load, Z.test).dx() +
                         (c(1.5) * Y.state * Y.test).dx() - (load_y * Y.test).dx();
    m.sys->addOperator("op");
    m.sys->addOperator("spatial");
    // Every rate term is its own integral (VOCABULARY.md, dt row).
    const auto transient = forms::inner(forms::dt(Z.state), Z.test).dx() + (forms::dt(Y.state) * Y.test).dx() + spatial;
    const auto install = compiled ? compiledInstall() : systems::FormInstallOptions{};
    (void)systems::installFormulation(*m.sys, "op", {m.z, m.y}, transient, install);
    (void)systems::installFormulation(*m.sys, "spatial", {m.z, m.y}, spatial, install);
    return m;
}

/// A field set without a cell-local field next to another field: a nodal
/// vector and scalar, or a cell-local vector alone.
std::unique_ptr<systems::FESystem> buildWithoutMix(std::shared_ptr<svmp::Mesh> mesh, bool cell_local_only)
{
    auto sys = std::make_unique<systems::FESystem>(mesh);
    systems::FieldBinding fields(*sys, "cell-local layout test");
    sys->addOperator("op");
    if (cell_local_only) {
        const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, ElementType::Triangle3, 1, 2));
        (void)systems::installFormulation(*sys, "op", {Z.id}, forms::inner(Z.state, Z.test).dx());
    } else {
        const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, ElementType::Triangle3, 1, 2));
        const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, ElementType::Triangle3, 1, 1));
        (void)systems::installFormulation(
            *sys, "op", {U.id, P.id},
            (forms::inner(U.state, U.test) + forms::inner(forms::grad(U.state), forms::grad(U.test))).dx() +
                (P.state * P.test + c(0.1) * forms::div(U.state) * P.test).dx());
    }
    sys->setup(setupOptions(/*partitioned=*/true));
    return sys;
}

TEST(CellLocalFieldDistributedLayoutMPI, BackendRowsFollowTheOwnersOfEveryDof)
{
    const int rank = worldRank();
    const int size = worldSize();
    for (const auto& grid : {squareTri3(6), cubeHex8(3)}) {
        auto mesh = buildMesh(grid, /*partitioned=*/true);
        auto m = buildOde(mesh, grid, /*compiled=*/false);
        m.sys->setup(setupOptions(/*partitioned=*/true));
        const auto& sys = *m.sys;
        EXPECT_TRUE(sys.mixesCellLocalFields());
        const auto n = sys.dofHandler().getNumDofs();
        const auto perm = sys.dofPermutation();
        ASSERT_TRUE(perm);
        EXPECT_EQ(perm->dof_per_node, 1) << "one backend row per DOF";
        ASSERT_EQ(perm->forward.size(), static_cast<std::size_t>(n));
        ASSERT_EQ(perm->inverse.size(), static_cast<std::size_t>(n));
        ASSERT_EQ(perm->owner_rank.size(), static_cast<std::size_t>(n));
        for (GlobalIndex fe = 0; fe < n; ++fe) {
            const auto b = perm->forward[static_cast<std::size_t>(fe)];
            ASSERT_GE(b, 0);
            ASSERT_LT(b, n);
            ASSERT_EQ(perm->inverse[static_cast<std::size_t>(b)], fe) << "the permutation is a bijection";
        }
        // The backend owner of every DOF is its FE owner, and the owners
        // cover every backend row once.
        const auto& partition = sys.dofHandler().getPartition();
        long long owned_backend = 0;
        for (GlobalIndex b = 0; b < n; ++b) {
            if (perm->owner_rank[static_cast<std::size_t>(b)] == rank) ++owned_backend;
        }
        EXPECT_EQ(owned_backend, static_cast<long long>(partition.localOwnedSize()));
        EXPECT_EQ(sumOverRanks(owned_backend), static_cast<long long>(n));
        for (const auto fe : partition.locallyOwned().toVector()) {
            EXPECT_EQ(perm->owner_rank[static_cast<std::size_t>(perm->forward[static_cast<std::size_t>(fe)])], rank);
        }
        // The DOFs of a cell belong to the cell's owner.
        const auto& local = mesh->local_mesh();
        const auto& z_handler = sys.fieldDofHandler(m.z);
        const auto z_offset = sys.fieldDofOffset(m.z);
        for (svmp::index_t cell = 0; cell < static_cast<svmp::index_t>(local.n_cells()); ++cell) {
            for (const auto d : z_handler.getCellDofs(static_cast<GlobalIndex>(cell))) {
                EXPECT_EQ(partition.isOwned(z_offset + d), mesh->is_owned_cell(cell));
            }
        }
        const auto* dist = sys.distributedSparsityIfAvailable("op");
        if (size > 1) {
            ASSERT_NE(dist, nullptr) << "a distributed pattern on " << size << " ranks";
            EXPECT_EQ(dist->dofIndexing(), sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved);
            EXPECT_EQ(dist->numOwnedRows(), partition.localOwnedSize());
            for (const auto fe : partition.locallyOwned().toVector()) {
                EXPECT_TRUE(dist->ownedRows().contains(perm->forward[static_cast<std::size_t>(fe)]));
            }
        }
    }
    // Field sets without the mix keep the node block of their components.
    {
        auto nodal = buildWithoutMix(buildMesh(squareTri3(6), true), /*cell_local_only=*/false);
        EXPECT_FALSE(nodal->mixesCellLocalFields());
        ASSERT_TRUE(nodal->dofPermutation());
        EXPECT_EQ(nodal->dofPermutation()->dof_per_node, 3);
        auto cell_local = buildWithoutMix(buildMesh(squareTri3(6), true), /*cell_local_only=*/true);
        EXPECT_FALSE(cell_local->mixesCellLocalFields());
        ASSERT_TRUE(cell_local->dofPermutation());
        EXPECT_EQ(cell_local->dofPermutation()->dof_per_node, 2);
    }
}

// ---------------------------------------------------------------------------
// Runs compared across rank counts.
// ---------------------------------------------------------------------------

/// Retries a rejected attempt with the same step.
class RetryController final : public ts::StepController {
public:
    [[nodiscard]] int maxRetries() const noexcept override { return 2; }
    [[nodiscard]] ts::StepDecision onAccepted(const ts::StepAttemptInfo& info) override
    {
        return ts::StepDecision{.accept = true, .retry = false, .next_dt = info.dt};
    }
    [[nodiscard]] ts::StepDecision onRejected(const ts::StepAttemptInfo& info, ts::StepRejectReason) override
    {
        return ts::StepDecision{.accept = false, .retry = true, .next_dt = info.dt};
    }
};

struct Run {
    bool success{false};
    std::string message;
    std::string interpreted;
    std::vector<int> newton;
    int rejected{0};
    std::map<std::string, std::map<DofKey, double>> fields;
    ts::OverlapInitializationReport start{};
    long long constrained{0};
};

void expectSameRun(const Run& distributed, const Run& serial, double tolerance, const std::string& label)
{
    EXPECT_TRUE(distributed.success) << label << ": " << distributed.message;
    EXPECT_TRUE(serial.success) << label << ": " << serial.message;
    EXPECT_EQ(distributed.interpreted, "") << label;
    EXPECT_EQ(distributed.newton, serial.newton) << label << ": Newton iterations per accepted step";
    EXPECT_EQ(distributed.rejected, serial.rejected) << label << ": rejected attempts";
    std::ostringstream report;
    report << std::setprecision(3) << label << " ranks=" << worldSize() << " newton:";
    for (const int k : distributed.newton) report << ' ' << k;
    report << " rejected=" << distributed.rejected << " |";
    for (const auto& [name, values] : serial.fields) {
        const auto it = distributed.fields.find(name);
        ASSERT_NE(it, distributed.fields.end()) << label << ": " << name;
        for (const auto& [field, worst] : relativeDifferences(it->second, values)) {
            report << ' ' << name << '[' << field << "]=" << worst;
            EXPECT_LE(worst, tolerance) << label << ": " << name << " of field " << field;
        }
    }
    if (worldRank() == 0) std::cout << report.str() << '\n';
}

Run runOde(const GridArrays& grid, bool partitioned, ts::SchemeKind scheme)
{
    Run out;
    auto mesh = buildMesh(grid, partitioned);
    auto m = buildOde(mesh, grid, /*compiled=*/true);
    m.sys->setup(setupOptions(partitioned));
    auto& sys = *m.sys;
    const auto n = sys.dofHandler().getNumDofs();
    const auto keys = keyDofs(sys, *mesh, partitioned, {m.y}, {m.z});
    out.interpreted = interpretedCellTerms(sys, "op") + interpretedCellTerms(sys, "spatial");

    // Before any solve: the residual and the Jacobian action of the spatial
    // operator at a keyed state, ghost entries poisoned until their update.
    {
        auto factory = makeFactory(sys, partitioned, "spatial");
        auto J = makeMatrix(sys, *factory, partitioned, "spatial");
        auto state = factory->createVector(n);
        auto direction = factory->createVector(n);
        auto residual = factory->createVector(n);
        auto action = factory->createVector(n);
        fillKeyed(*state, keys, [](const DofKey& k) { return keyedValue(k, 0.1); }, partitioned);
        fillKeyed(*direction, keys, [](const DofKey& k) { return keyedValue(k, 0.9); }, partitioned);
        systems::SystemStateView view;
        view.time = 0.3;
        view.u = state->localSpan();
        view.u_vector = state.get();
        systems::AssemblyRequest request;
        request.op = "spatial";
        request.want_matrix = true;
        request.want_vector = true;
        request.zero_outputs = true;
        J->zero();
        residual->zero();
        auto jv = J->createAssemblyView();
        auto rv = residual->createAssemblyView();
        const auto result = sys.assemble(request, view, jv.get(), rv.get());
        if (!result.success) {
            out.message = result.error_message;
            return out;
        }
        J->mult(*direction, *action);
        out.fields["residual"] = readKeyed(*residual, keys, partitioned);
        out.fields["jacobian_action"] = readKeyed(*action, keys, partitioned);
    }

    auto factory = makeFactory(sys, partitioned, "op");
    auto linear = factory->createLinearSolver(directSolve());
    constexpr double dt = 1.0 / 16.0;
    auto history = ts::TimeHistory::allocate(*factory, n, 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        fillKeyed(history.uPrevK(k), keys, [](const DofKey& key) { return keyedValue(key, 0.5); }, false);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);
    ts::TimeLoopOptions opts;
    opts.t0 = 0.0;
    opts.t_end = 10.0 * dt;
    opts.dt = dt;
    opts.max_steps = 100;
    opts.scheme = scheme;
    opts.generalized_alpha_rho_inf = 0.5;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 4;
    opts.newton.abs_tolerance = 1e-12;
    opts.newton.rel_tolerance = 0.0;
    opts.step_controller = std::make_shared<RetryController>();
    ts::TimeLoopCallbacks callbacks;
    int iterations = 0;
    bool forced = false;
    callbacks.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& r) { iterations = r.iterations; };
    callbacks.on_step_accepted = [&](ts::TimeHistory&) { out.newton.push_back(iterations); };
    callbacks.on_step_rejected = [&](const ts::TimeHistory&, ts::StepRejectReason, const ts::NewtonReport&) {
        ++out.rejected;
    };
    callbacks.on_step_candidate_ready = [&](ts::TimeHistory& h,
                                            const ts::NewtonReport&) -> std::optional<ts::StepRejectReason> {
        if (forced || h.stepIndex() != 3) return std::nullopt;
        forced = true;
        return ts::StepRejectReason::ErrorTooLarge;
    };
    systems::TransientSystem transient(sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    try {
        const auto report = ts::TimeLoop(opts).run(transient, *factory, *linear, history, callbacks);
        out.success = report.success;
        out.message = report.message;
    } catch (const std::exception& e) {
        out.message = e.what();
        return out;
    }
    out.fields["accepted"] = readKeyed(history.uPrevK(1), keys, partitioned);
    out.fields["previous"] = readKeyed(history.uPrevK(2), keys, partitioned);
    if (history.hasUDotState()) out.fields["rate"] = readKeyed(history.uDot(), keys, partitioned);
    return out;
}

TEST(CellLocalFieldDistributedLayoutMPI, PerCellOdeDoesNotDependOnTheRankCount)
{
    for (const auto& grid : {squareTri3(6), cubeHex8(3)}) {
        for (const auto scheme : {ts::SchemeKind::BDF2, ts::SchemeKind::GeneralizedAlpha}) {
            const auto distributed = runOde(grid, /*partitioned=*/true, scheme);
            const auto serial = runOde(grid, /*partitioned=*/false, scheme);
            const std::string label = std::string(grid.dim == 2 ? "Tri3" : "Hex8") + " per-cell ODE " +
                                      (scheme == ts::SchemeKind::BDF2 ? "BDF2" : "GA");
            EXPECT_EQ(distributed.rejected, 1) << label << ": the forced rejection";
            expectSameRun(distributed, serial, 1e-12, label);
        }
    }
}

// ---------------------------------------------------------------------------
// The saddle point with a dynamic subscale closure (the model of
// test_DynamicSubscaleSaddlePoint.cpp): rho dt(u) - div(2 mu eps(u)) +
// grad p = rho f, div u = 0, z the cell-local copy of the space of u.
// ---------------------------------------------------------------------------

struct SaddleModel {
    std::unique_ptr<systems::FESystem> sys;
    FieldId u{INVALID_FIELD_ID};
    FieldId p{INVALID_FIELD_ID};
    FieldId z{INVALID_FIELD_ID};
};

SaddleModel buildSaddle(std::shared_ptr<svmp::Mesh> mesh, bool partitioned,
                        const systems::SetupOptions& setup, bool condensed = false)
{
    SaddleModel m;
    m.sys = std::make_unique<systems::FESystem>(mesh);
    auto& sys = *m.sys;
    systems::FieldBinding fields(sys, "cell-local layout test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, ElementType::Triangle3, 1, 2));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, ElementType::Triangle3, 1, 1));
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, ElementType::Triangle3, 1, 2));
    m.u = U.id;
    m.p = P.id;
    m.z = Z.id;
    const auto x = forms::component(forms::x(), 0);
    const auto y = forms::component(forms::x(), 1);
    const auto t = forms::t();
    const auto f = forms::as_vector({t * (c(1.0) + y * y), t * x * (c(1.0) - x)});
    const auto symDiv = [&](const forms::FormExpr& s) { return forms::div(c(2.0) * forms::symgrad(s)); };
    // The coarse rate acts on the total u + z.
    forms::FormExpr residual = forms::inner(forms::dt(U.state + Z.state), U.test).dx() +
                               (c(2.0) * forms::inner(forms::symgrad(U.state), forms::symgrad(U.test))).dx() -
                               (P.state * forms::div(U.test)).dx() + (P.test * forms::div(U.state)).dx() -
                               forms::inner(f, U.test).dx();
    forms::DynamicSubscaleInput in;
    in.resolved = U.state;
    in.resolved_test = U.test;
    in.subscale = Z.state;
    in.subscale_test = Z.test;
    in.rate_weight = c(1.0);
    in.spatial_residual = -symDiv(U.state) + forms::grad(P.state) - f;
    in.adjoint = {-symDiv(U.test), -forms::grad(P.test)};
    in.damping = c(16.0) / (forms::h() * forms::h());
    residual = residual + forms::dynamicSubscaleForms(in).residual();
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", {m.u, m.p, m.z}, residual, compiledInstall());
    ts::declareOverlappingFields(sys, "op", m.u, m.z, compiledInstall());
    if (condensed) {
        // The subscale eliminated cell by cell in the Newton solves
        // (Systems/CellLocalCondensation.h).
        sys.condenseCellLocalFields("op", {m.z});
    }

    // Zero values of u on the boundary vertices, p fixed at the origin
    // (vertex gid 0): rank-count independent constraints.
    const auto& local = mesh->local_mesh();
    const auto& X = local.X_ref();
    const auto on_boundary = [](double s) { return std::abs(s) < 1e-12 || std::abs(s - 1.0) < 1e-12; };
    std::vector<GlobalIndex> walls;
    std::vector<GlobalIndex> pin;
    (void)partitioned;
    // The field DOF handlers exist after setup only: set up once to read them.
    sys.setup(setup);
    const auto u_offset = sys.fieldDofOffset(m.u);
    const auto p_offset = sys.fieldDofOffset(m.p);
    for (svmp::index_t v = 0; v < static_cast<svmp::index_t>(local.n_vertices()); ++v) {
        const double xv = X[2 * static_cast<std::size_t>(v)];
        const double yv = X[2 * static_cast<std::size_t>(v) + 1];
        if (on_boundary(xv) || on_boundary(yv)) {
            for (const auto d : sys.fieldDofHandler(m.u).getEntityDofMap()->getVertexDofs(static_cast<GlobalIndex>(v))) {
                walls.push_back(u_offset + d);
            }
        }
        if (local.vertex_gids()[static_cast<std::size_t>(v)] == 0) {
            for (const auto d : sys.fieldDofHandler(m.p).getEntityDofMap()->getVertexDofs(static_cast<GlobalIndex>(v))) {
                pin.push_back(p_offset + d);
            }
        }
    }
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::move(walls), 0.0));
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::move(pin), 0.0));
    sys.setup(setup);
    return m;
}

double maxOverRanks(double v, bool partitioned)
{
    double out = v;
    if (partitioned) MPI_Allreduce(&v, &out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return out;
}

/// With @p forced_ptc the Newton solves run pseudo-transient continuation from
/// the first iteration (gamma 1, updated by the residual ratio) and the run
/// records the accepted state after every step.
Run runSaddle(bool partitioned, const systems::SetupOptions& setup, bool time_loop, bool condensed = false,
              int cells = 6, FE::testing::LoopCost* cost = nullptr, bool forced_ptc = false)
{
    Run out;
    auto mesh = buildMesh(squareTri3(cells), partitioned);
    auto m = buildSaddle(mesh, partitioned, setup, condensed);
    auto& sys = *m.sys;
    const auto n = sys.dofHandler().getNumDofs();
    out.interpreted = interpretedCellTerms(sys, "op");
    {
        long long constrained = 0;
        for (const auto row : sys.dofHandler().getPartition().locallyOwned().toVector()) {
            if (sys.constraints().isConstrained(row)) ++constrained;
        }
        out.constrained = partitioned ? sumOverRanks(constrained) : constrained;
    }
    const auto keys = keyDofs(sys, *mesh, partitioned, {m.u, m.p}, {m.z});
    auto factory = makeFactory(sys, partitioned, "op");
    auto linear = factory->createLinearSolver(directSolve());
    if (cost != nullptr) {
        const auto* dist = condensed ? sys.distributedCondensedSparsityIfAvailable("op")
                                     : sys.distributedSparsityIfAvailable("op");
        cost->nnz = partitioned && dist != nullptr
                        ? sumOverRanks(static_cast<long long>(dist->getLocalNnz()))
                        : static_cast<long long>(condensed ? sys.condensedSparsity("op").getNnz()
                                                           : sys.sparsity("op").getNnz());
    }
    constexpr double t0 = 0.1;
    constexpr double dt = 1e-2;
    auto history = ts::TimeHistory::allocate(*factory, n);
    history.u().zero();
    history.setTime(t0);
    sys.updateConstraints(t0, dt);
    sys.constraints().distribute(history.u());
    history.u().updateGhosts();
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    history.primeDtHistory(dt);
    try {
        out.start = ts::initializeOverlappingFields(sys, *factory, *linear, history, {.time = t0});
    } catch (const std::exception& e) {
        out.message = e.what();
        return out;
    }
    out.fields["start"] = readKeyed(history.u(), keys, partitioned);
    if (history.hasUDotState()) out.fields["start_rate"] = readKeyed(history.uDot(), keys, partitioned);
    if (!time_loop) {
        out.success = true;
        return out;
    }
    const auto ga = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m, .alpha_f = ga.alpha_f, .gamma = ga.gamma, .history_rate_order = 0});
    systems::TransientSystem transient(sys, integrator);
    ts::TimeLoopOptions loop;
    loop.scheme = ts::SchemeKind::GeneralizedAlpha;
    loop.generalized_alpha_rho_inf = 0.5;
    loop.t0 = t0;
    loop.t_end = t0 + 10 * dt;
    loop.dt = dt;
    loop.max_steps = 10;
    loop.newton.residual_op = loop.newton.jacobian_op = "op";
    loop.newton.abs_tolerance = 1e-11;
    loop.newton.rel_tolerance = 1e-10;
    if (forced_ptc) {
        loop.newton.pseudo_transient.enabled = true;
        loop.newton.pseudo_transient.activate_on_linear_failure = false;
        loop.newton.pseudo_transient.gamma_initial = 1.0;
    }
    ts::TimeLoopCallbacks callbacks;
    int iterations = 0;
    callbacks.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& r) { iterations = r.iterations; };
    callbacks.on_step_accepted = [&](const ts::TimeHistory&) {
        out.newton.push_back(iterations);
        if (forced_ptc) {
            out.fields["step " + std::to_string(out.newton.size())] = readKeyed(history.u(), keys, partitioned);
        }
    };
    callbacks.on_step_rejected = [&](const ts::TimeHistory&, ts::StepRejectReason, const ts::NewtonReport&) {
        ++out.rejected;
    };
    FE::testing::TimedLinearSolver timed(*linear);
    try {
        MPI_Barrier(partitioned ? MPI_COMM_WORLD : MPI_COMM_SELF);
        const auto t_start = std::chrono::steady_clock::now();
        const auto report = ts::TimeLoop(loop).run(transient, *factory, timed, history, callbacks);
        const double loop_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (cost != nullptr) {
            cost->loop_seconds = maxOverRanks(loop_seconds, partitioned);
            cost->solve_seconds = maxOverRanks(timed.seconds, partitioned);
            cost->solves = timed.solves;
            cost->steps = static_cast<int>(out.newton.size());
            cost->newton = 0;
            for (const auto k : out.newton) cost->newton += k;
        }
        out.success = report.success;
        out.message = report.message;
    } catch (const std::exception& e) {
        out.message = e.what();
        return out;
    }
    for (int k = 1; k <= history.historyDepth(); ++k) {
        out.fields["history" + std::to_string(k)] = readKeyed(history.uPrevK(k), keys, partitioned);
    }
    if (history.hasUDotState()) out.fields["rate"] = readKeyed(history.uDot(), keys, partitioned);
    return out;
}

/// The start's decisions and round-off floors (the gains of the installed
/// operators on its probe) agree.
void expectSameStart(const Run& a, const Run& b, const std::string& label)
{
    EXPECT_EQ(a.start.projection_iterations, b.start.projection_iterations) << label;
    EXPECT_EQ(a.start.split_iterations, b.start.split_iterations) << label;
    const auto rel = [](double x, double y) { return std::abs(x - y) / std::max({std::abs(x), std::abs(y), 1e-300}); };
    if (worldRank() == 0) {
        std::cout << std::setprecision(17) << label << " ranks=" << worldSize()
                  << " projection_iterations=" << a.start.projection_iterations
                  << " split_iterations=" << a.start.split_iterations
                  << " residual_roundoff=" << a.start.residual_roundoff << " vs " << b.start.residual_roundoff
                  << " rate_roundoff=" << a.start.rate_roundoff << " vs " << b.start.rate_roundoff << '\n';
    }
    EXPECT_GT(a.start.residual_roundoff, 0.0) << label;
    EXPECT_LE(rel(a.start.residual_roundoff, b.start.residual_roundoff), 1e-10) << label << ": residual floor";
    EXPECT_LE(rel(a.start.rate_roundoff, b.start.rate_roundoff), 1e-10) << label << ": rate floor";
}

TEST(CellLocalFieldDistributedLayoutMPI, SaddlePointSubscaleClosureDoesNotDependOnTheRankCount)
{
    const auto distributed = runSaddle(/*partitioned=*/true, setupOptions(true), /*time_loop=*/true);
    const auto serial = runSaddle(/*partitioned=*/false, setupOptions(false), /*time_loop=*/true);
    // 24 boundary vertices of the 6 x 6 square, two components each, and the pin.
    EXPECT_EQ(serial.constrained, 49);
    EXPECT_EQ(distributed.constrained, 49);
    expectSameStart(distributed, serial, "saddle start");
    expectSameRun(distributed, serial, 1e-10, "saddle GA");
}

// The production path with the subscale condensed: TimeLoop and Newton with
// FSILS on the partitioned mesh (the condensed Newton matrix on its own
// pattern, ghost-cell residuals exchanged point to point) against the serial
// monolithic run (the reference) and the serial condensed run.
TEST(CellLocalFieldDistributedLayoutMPI, CondensedSaddlePointClosureDoesNotDependOnTheRankCount)
{
    const auto distributed = runSaddle(/*partitioned=*/true, setupOptions(true), /*time_loop=*/true, /*condensed=*/true);
    const auto serial = runSaddle(/*partitioned=*/false, setupOptions(false), /*time_loop=*/true);
    const auto serial_condensed =
        runSaddle(/*partitioned=*/false, setupOptions(false), /*time_loop=*/true, /*condensed=*/true);
    expectSameRun(distributed, serial, 1e-10, "condensed saddle GA vs serial monolithic");
    expectSameRun(serial_condensed, serial, 1e-10, "serial condensed saddle GA vs serial monolithic");
}

// Pseudo-transient continuation forced on (gamma from the first iteration):
// the condensed solve on the distributed layout shifts the cell-local rows
// inside their blocks (the shifts of rows another rank owns fetched, the
// Schur differences routed to the owners) and gives the serial monolithic
// run with the same continuation, step by step.
TEST(CellLocalFieldDistributedLayoutMPI, CondensedPseudoTransientContinuationDoesNotDependOnTheRankCount)
{
    const auto distributed = runSaddle(/*partitioned=*/true, setupOptions(true), /*time_loop=*/true,
                                       /*condensed=*/true, 6, nullptr, /*forced_ptc=*/true);
    const auto serial = runSaddle(/*partitioned=*/false, setupOptions(false), /*time_loop=*/true,
                                  /*condensed=*/false, 6, nullptr, /*forced_ptc=*/true);
    const auto plain = runSaddle(/*partitioned=*/false, setupOptions(false), /*time_loop=*/true);
    ASSERT_TRUE(plain.success) << plain.message;
    EXPECT_NE(serial.newton, plain.newton) << "the continuation is not active";
    expectSameRun(distributed, serial, 1e-10, "condensed PTC vs serial monolithic PTC");
}

// The cost of the production path, condensed against monolithic: the
// saddle-point closure on Tri3 24 x 24 and 48 x 48 grids, 10 generalized-alpha
// steps (the time loop only), FSILS at the ranks of mpiexec and Eigen on one
// rank.  Measurement (run on demand).
TEST(CellLocalFieldDistributedLayoutMPI, DISABLED_CondensedSaddlePointClosureCost)
{
    // Condensed against monolithic on the same case, alternating, three
    // repeats each: FSILS on the distributed layout at any rank count, Eigen
    // on one rank. Per step: the time loop (Newton total), the linear solves,
    // and the rest (assembly, condensation, vector updates).
    constexpr int repeats = 3;
    using Costs = std::vector<FE::testing::LoopCost>;
    const auto perStep = [](const Costs& c, auto value, bool worst) {
        double out = worst ? 0.0 : 1e300;
        for (const auto& k : c) {
            const double v = value(k) / std::max(1, k.steps);
            out = worst ? std::max(out, v) : std::min(out, v);
        }
        return out;
    };
    const auto loop = [](const FE::testing::LoopCost& k) { return k.loop_seconds; };
    const auto solve = [](const FE::testing::LoopCost& k) { return k.solve_seconds; };
    const auto rest = [](const FE::testing::LoopCost& k) { return k.loop_seconds - k.solve_seconds; };
    const auto report = [&](const std::string& label, const Costs& c) {
        if (worldRank() != 0) return;
        std::cout << std::setprecision(4) << "[condensed-cost] " << label << ": nnz=" << c.front().nnz
                  << " steps=" << c.front().steps << " newton=" << c.front().newton << " solves=" << c.front().solves
                  << " | per step best s (spread):";
        for (const auto& [name, value] : {std::pair<const char*, std::function<double(const FE::testing::LoopCost&)>>{
                                              "loop", loop},
                                          {"solve", solve},
                                          {"rest", rest}}) {
            const double best = perStep(c, value, false);
            std::cout << " " << name << " " << best << " (" << (perStep(c, value, true) - best) / best << ")";
        }
        std::cout << "\n";
    };
    for (const int cells : {24, 48}) {
        for (const bool partitioned : {true, false}) {
            if (!partitioned && worldSize() != 1) continue;
            const std::string label = std::string(partitioned ? "FSILS" : "Eigen") + " ranks=" +
                                      std::to_string(worldSize()) + " Tri3 " + std::to_string(cells) + "x" +
                                      std::to_string(cells) + " 10 GA steps";
            Costs mono(repeats), cond(repeats);
            const auto first_mono =
                runSaddle(partitioned, setupOptions(partitioned), true, /*condensed=*/false, cells, &mono[0]);
            const auto first_cond =
                runSaddle(partitioned, setupOptions(partitioned), true, /*condensed=*/true, cells, &cond[0]);
            for (int r = 1; r < repeats; ++r) {
                (void)runSaddle(partitioned, setupOptions(partitioned), true, /*condensed=*/false, cells, &mono[r]);
                (void)runSaddle(partitioned, setupOptions(partitioned), true, /*condensed=*/true, cells, &cond[r]);
            }
            // The start is monolithic on both systems; with the Eigen direct solve
            // its cell-local rate differs by round-off that grows with the
            // condition number (5e-10 at 24 x 24, 2e-9 at 48 x 48; the FSILS
            // starts agree exactly).  The loop itself agrees to 2e-11.
            expectSameRun(first_cond, first_mono, 1e-8, "condensed vs monolithic, " + label);
            report(label + " monolithic", mono);
            report(label + " condensed", cond);
            if (worldRank() == 0) {
                std::cout << std::setprecision(4) << "[condensed-cost] " << label
                          << " condensed/monolithic (best per step): loop "
                          << perStep(cond, loop, false) / perStep(mono, loop, false) << ", solve "
                          << perStep(cond, solve, false) / perStep(mono, solve, false) << ", rest "
                          << perStep(cond, rest, false) / perStep(mono, rest, false) << ", nnz "
                          << static_cast<double>(cond.front().nnz) / static_cast<double>(mono.front().nnz) << "\n";
            }
        }
    }
}

TEST(CellLocalFieldDistributedLayoutMPI, OverlapStartDoesNotDependOnTheDofNumbering)
{
    // One rank, three numberings of the same system: the start's decisions,
    // floors and data agree.
    auto spatial = setupOptions(false);
    auto plain = setupOptions(false);
    plain.dof_options.enable_spatial_locality_ordering = false;
    auto dense = setupOptions(false);
    dense.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    const auto a = runSaddle(false, spatial, /*time_loop=*/false);
    const auto b = runSaddle(false, plain, /*time_loop=*/false);
    const auto d = runSaddle(false, dense, /*time_loop=*/false);
    ASSERT_TRUE(a.success) << a.message;
    ASSERT_TRUE(b.success) << b.message;
    ASSERT_TRUE(d.success) << d.message;
    expectSameStart(b, a, "numbering (no spatial ordering)");
    expectSameStart(d, a, "numbering (dense global ids)");
    for (const auto& [name, values] : a.fields) {
        for (const auto& [field, worst] : relativeDifferences(b.fields.at(name), values)) {
            EXPECT_LE(worst, 1e-12) << name << " of field " << field;
        }
    }
}

// ---------------------------------------------------------------------------
// The overlap start with edge DOFs: the saddle point with the dynamic subscale
// closure in second-order spaces (u order 2, p order 1, z the order-2 copy) on
// Triangle3 and Quad4 cells.  At a zero state the floors are eps |M| |psi| and
// eps |J| |psi| (|psi| the start rate), so their ratio |J| / |M| depends on the
// probe only; the rate and the floors are compared too.
// ---------------------------------------------------------------------------

struct EdgeStart {
    bool ok{false};
    std::string message;
    ts::OverlapInitializationReport report{};
    double rate_norm{0.0};
    long long constrained{0};
    long long misplaced_edge_dofs{0};
};

EdgeStart runEdgeStart(const GridArrays& grid, bool partitioned, const systems::SetupOptions& setup)
{
    EdgeStart out;
    auto mesh = buildMesh(grid, partitioned);
    systems::FESystem sys(mesh);
    systems::FieldBinding fields(sys, "cell-local layout test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, grid.type, 2, 2));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, grid.type, 1, 1));
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, grid.type, 2, 2));
    const auto x = forms::component(forms::x(), 0);
    const auto y = forms::component(forms::x(), 1);
    const auto t = forms::t();
    const auto f = forms::as_vector({t * (c(1.0) + y * y), t * x * (c(1.0) - x)});
    const auto symDiv = [&](const forms::FormExpr& s) { return forms::div(c(2.0) * forms::symgrad(s)); };
    // The coarse rate acts on the total u + z.
    forms::FormExpr residual = forms::inner(forms::dt(U.state + Z.state), U.test).dx() +
                               (c(2.0) * forms::inner(forms::symgrad(U.state), forms::symgrad(U.test))).dx() -
                               (P.state * forms::div(U.test)).dx() + (P.test * forms::div(U.state)).dx() -
                               forms::inner(f, U.test).dx();
    forms::DynamicSubscaleInput in;
    in.resolved = U.state;
    in.resolved_test = U.test;
    in.subscale = Z.state;
    in.subscale_test = Z.test;
    in.rate_weight = c(1.0);
    in.spatial_residual = -symDiv(U.state) + forms::grad(P.state) - f;
    in.adjoint = {-symDiv(U.test), -forms::grad(P.test)};
    in.damping = c(16.0) / (forms::h() * forms::h());
    residual = residual + forms::dynamicSubscaleForms(in).residual();
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", {U.id, P.id, Z.id}, residual, compiledInstall());
    ts::declareOverlappingFields(sys, "op", U.id, Z.id, compiledInstall());
    sys.setup(setup);

    // The edges of the 2D mesh carry the edge DOFs under the ids of its
    // codim-1 faces: every cell that holds an edge DOF is a cell of that face.
    const auto& local = mesh->local_mesh();
    const auto& handler = sys.fieldDofHandler(U.id);
    const auto* entities = handler.getEntityDofMap();
    for (svmp::index_t cell = 0; cell < static_cast<svmp::index_t>(local.n_cells()); ++cell) {
        for (const auto d : handler.getCellDofs(static_cast<GlobalIndex>(cell))) {
            const auto entity = entities->getDofEntity(d);
            if (!entity || entity->kind != dofs::EntityKind::Edge) continue;
            const auto cells = local.face_cells(static_cast<svmp::index_t>(entity->id));
            if (cells[0] != cell && cells[1] != cell) ++out.misplaced_edge_dofs;
        }
    }

    // Zero values of u on every boundary DOF (vertex and edge DOFs on a side
    // of the square), p fixed at the vertex at the origin.
    const auto& X = local.X_ref();
    const auto on_one_side = [&](const std::vector<svmp::index_t>& verts) {
        for (int a = 0; a < 2; ++a) {
            for (const double side : {0.0, 1.0}) {
                bool all = true;
                for (const auto v : verts) all = all && std::abs(X[2 * static_cast<std::size_t>(v) + static_cast<std::size_t>(a)] - side) < 1e-12;
                if (all) return true;
            }
        }
        return false;
    };
    const auto u_offset = sys.fieldDofOffset(U.id);
    const auto p_offset = sys.fieldDofOffset(P.id);
    std::vector<GlobalIndex> walls;
    std::vector<GlobalIndex> pin;
    for (svmp::index_t v = 0; v < static_cast<svmp::index_t>(local.n_vertices()); ++v) {
        if (on_one_side({v})) {
            for (const auto d : entities->getVertexDofs(static_cast<GlobalIndex>(v))) walls.push_back(u_offset + d);
        }
        if (local.vertex_gids()[static_cast<std::size_t>(v)] == 0) {
            for (const auto d : sys.fieldDofHandler(P.id).getEntityDofMap()->getVertexDofs(static_cast<GlobalIndex>(v))) {
                pin.push_back(p_offset + d);
            }
        }
    }
    for (GlobalIndex e = 0; e < entities->numEdges(); ++e) {
        if (e >= static_cast<GlobalIndex>(local.n_faces())) continue;
        const auto face = local.face_vertices(static_cast<svmp::index_t>(e));
        if (on_one_side(std::vector<svmp::index_t>(face.begin(), face.end()))) {
            for (const auto d : entities->getEdgeDofs(e)) walls.push_back(u_offset + d);
        }
    }
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::move(walls), 0.0));
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::move(pin), 0.0));
    sys.setup(setup);
    long long constrained = 0;
    for (const auto row : sys.dofHandler().getPartition().locallyOwned().toVector()) {
        if (sys.constraints().isConstrained(row)) ++constrained;
    }
    out.constrained = partitioned ? sumOverRanks(constrained) : constrained;
    if (partitioned) out.misplaced_edge_dofs = sumOverRanks(out.misplaced_edge_dofs);

    const auto n = sys.dofHandler().getNumDofs();
    auto factory = makeFactory(sys, partitioned, "op");
    auto linear = factory->createLinearSolver(directSolve());
    constexpr double t0 = 0.1;
    constexpr double dt = 1e-2;
    auto history = ts::TimeHistory::allocate(*factory, n);
    history.u().zero();
    history.setTime(t0);
    sys.updateConstraints(t0, dt);
    sys.constraints().distribute(history.u());
    history.u().updateGhosts();
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    history.primeDtHistory(dt);
    try {
        out.report = ts::initializeOverlappingFields(sys, *factory, *linear, history, {.time = t0});
        out.ok = true;
        if (history.hasUDotState()) out.rate_norm = static_cast<double>(history.uDot().norm());
    } catch (const std::exception& e) {
        out.message = e.what();
    }
    return out;
}

/// The probe gains, the decisions, the start rate and the floors agree.
void expectSameEdgeStart(const EdgeStart& a, const EdgeStart& b, const std::string& label)
{
    ASSERT_TRUE(a.ok) << label << ": " << a.message;
    ASSERT_TRUE(b.ok) << label << ": " << b.message;
    EXPECT_EQ(a.misplaced_edge_dofs, 0) << label << ": edge DOFs off the mesh face of their id";
    EXPECT_EQ(a.constrained, b.constrained) << label;
    const auto rel = [](double x, double y) { return std::abs(x - y) / std::max({std::abs(x), std::abs(y), 1e-300}); };
    const double ratio_a = a.report.rate_roundoff / a.report.residual_roundoff;
    const double ratio_b = b.report.rate_roundoff / b.report.residual_roundoff;
    if (worldRank() == 0) {
        std::cout << std::setprecision(17) << label << " ranks=" << worldSize() << " constrained=" << a.constrained
                  << " iterations=" << a.report.projection_iterations << '/' << a.report.split_iterations
                  << " gain_ratio=" << ratio_a << " vs " << ratio_b << " (rel " << std::setprecision(3)
                  << rel(ratio_a, ratio_b) << ") residual_roundoff rel " << rel(a.report.residual_roundoff, b.report.residual_roundoff)
                  << " rate_roundoff rel " << rel(a.report.rate_roundoff, b.report.rate_roundoff) << std::setprecision(17)
                  << " rate_norm=" << a.rate_norm << " vs " << b.rate_norm << '\n';
    }
    EXPECT_GT(a.report.residual_roundoff, 0.0) << label;
    EXPECT_LE(rel(ratio_a, ratio_b), 1e-10) << label << ": probe gains";
    EXPECT_EQ(a.report.projection_iterations, b.report.projection_iterations) << label;
    EXPECT_EQ(a.report.split_iterations, b.report.split_iterations) << label;
    EXPECT_LE(rel(a.rate_norm, b.rate_norm), 1e-10) << label << ": start rate";
    EXPECT_LE(rel(a.report.residual_roundoff, b.report.residual_roundoff), 1e-10) << label << ": residual floor";
    EXPECT_LE(rel(a.report.rate_roundoff, b.report.rate_roundoff), 1e-10) << label << ": rate floor";
}

TEST(CellLocalFieldDistributedLayoutMPI, EdgeDofStartDoesNotDependOnTheRankCount)
{
    for (const auto& grid : {squareTri3(4), squareQuad4(4)}) {
        const std::string label = grid.type == ElementType::Triangle3 ? "Tri3 P2 start" : "Quad4 Q2 start";
        const auto serial = runEdgeStart(grid, /*partitioned=*/false, setupOptions(false));
        auto plain = setupOptions(false);
        plain.dof_options.enable_spatial_locality_ordering = false;
        expectSameEdgeStart(runEdgeStart(grid, false, plain), serial, label + " (numbering)");
        expectSameEdgeStart(runEdgeStart(grid, true, setupOptions(true)), serial, label + " (partitioned)");
    }
}

}  // namespace
}  // namespace svmp::FE::test::layout

#endif  // SVMP_FE_WITH_MESH && FE_HAS_EIGEN
