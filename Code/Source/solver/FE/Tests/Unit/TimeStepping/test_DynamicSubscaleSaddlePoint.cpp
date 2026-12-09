/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// The dynamic-subscale builder (Forms/DynamicSubscale.h) on a transient
// constrained-field (saddle-point) model: a vector field u with rate weight
// rho, a symmetric-gradient operator -div(2 mu eps(u)), a scalar multiplier p
// with the constraint div(u) = 0, equal-order Lagrange spaces, and a vector
// cell-local subscale z:
//
//   (rho dt(u), v) + (2 mu eps(u), eps(v)) - (p, div v) - (rho f, v)
//       + (rho dt(z), v) + (z, -div(2 mu eps(v)))                     = 0
//   (q, div u) + (z, -grad q)                                         = 0
//   (rho dt(u), w) + (rho dt(z), w) + (-div(2 mu eps(u)) + grad p - rho f, w) + (beta z, w) = 0
//
// (the last two terms of the first row, the second of the second row and the
// third row are the builder's).  Checks:
//  - the checkerboard Schur ratios of the periodic 4 x 4 Quad4 grid against
//    (rho lambda K_p^-1 + mu M_p^-1)^-1 are the exact rationals
//    (rho lambda + 24 mu / h^2) / (rho lambda + c_nu mu / h^2), with lambda the
//    leading coefficient of the BDF2 and generalized-alpha stencils; a vector
//    P0 subscale leaves the checkerboard a null mode;
//  - with the vector copy of the primal space no multiplier mode beyond the
//    constant is null on Tri3, Quad4, Tet4 and Hex8 grids (regular, perturbed,
//    multilinearly warped) at any step;
//  - the copy sees every multiplier gradient on every cell (c_G,K > 0);
//  - on TimeLoop runs the multiplier work cancels: the energy law with the
//    dissipation A(u, u) + |beta^1/2 z|^2 - 2 (div(2 mu eps(u)), z)_h holds.
//  - the compiled kernels equal the interpreted ones, and the symmetric-gradient
//    divergence of a test function, compiled, annihilates physical linear
//    fields and integrates a physical quadratic exactly on non-affine and
//    quadratic cells.

#include <gtest/gtest.h>

#include "Analysis/DiscreteEnergyIdentity.h"
#include "Analysis/GradientVisibilityCertificate.h"
#include "Analysis/SaddlePointSchurSpectrum.h"
#include "Basis/LagrangeBasis.h"
#include "Constraints/DirichletBC.h"
#include "Forms/DynamicSubscale.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "Math/DenseLinearAlgebra.h"
#include "Quadrature/QuadratureFactory.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/DynamicSubscaleTestSupport.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace svmp::FE::timestepping::test {

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace analysis = svmp::FE::analysis;
namespace sub = svmp::FE::timestepping::test::subscale;

using forms::FormExpr;

FormExpr c(Real v) { return FormExpr::constant(v); }

enum class SubscaleSpace {
    Copy,   ///< the vector copy of the primal Lagrange space
    P0,     ///< vector P0
    None,   ///< no subscale (Galerkin only)
};

const char* subscaleName(SubscaleSpace s)
{
    switch (s) {
        case SubscaleSpace::Copy: return "vector copy";
        case SubscaleSpace::P0: return "vector P0";
        case SubscaleSpace::None: return "none";
    }
    return "?";
}

enum class Coupling {
    Builder,           ///< L* = (-div(2 mu eps(v)), -grad q)
    MultiplierFlipped, ///< the multiplier entry passed as +grad q (wrong sign)
};

struct SaddleOptions {
    SubscaleSpace subscale{SubscaleSpace::Copy};
    Coupling coupling{Coupling::Builder};
    Real rho{1.0};
    Real mu{1.0};
    /// beta = c_nu mu / h^2 with this h when positive (the report's h = 1/4),
    /// else with the cell diameter h().
    Real fixed_h{0.0};
    Real c_nu{16.0};
    /// Assemble without applying constraints (the automatic gauge of a
    /// periodic or enclosed problem): the Schur tests read the raw blocks.
    bool raw_blocks{true};
    bool jit{true};
};

struct SaddleModel {
    std::shared_ptr<sub::CellListMesh> mesh;
    std::unique_ptr<systems::FESystem> sys;
    int dim{2};
    FieldId u{INVALID_FIELD_ID};
    FieldId p{INVALID_FIELD_ID};
    FieldId z{INVALID_FIELD_ID};
    std::size_t n{0};
    std::vector<std::size_t> dirichlet;   ///< constrained DOFs (global), primal boundary and the multiplier pin
};

/// The load: zero at t = 0, not a gradient.
FormExpr load(int dim)
{
    const auto x = forms::component(forms::x(), 0);
    const auto y = forms::component(forms::x(), 1);
    const auto t = forms::t();
    if (dim == 2) return forms::as_vector({t * (c(1.0) + y * y), t * x * (c(1.0) - x)});
    const auto zc = forms::component(forms::x(), 2);
    return forms::as_vector({t * (c(1.0) + y * zc), t * x * x, t * (y - x * zc)});
}

std::unique_ptr<SaddleModel> buildSaddle(std::shared_ptr<sub::CellListMesh> mesh, const SaddleOptions& o)
{
    auto m = std::make_unique<SaddleModel>();
    m->mesh = std::move(mesh);
    m->dim = m->mesh->dimension();
    const auto type = m->mesh->type();
    m->sys = std::make_unique<systems::FESystem>(m->mesh);
    auto& sys = *m->sys;
    systems::FieldBinding fields(sys, "dynamic subscale saddle-point test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, type, 1, m->dim));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, type, 1, 1));
    m->u = U.id;
    m->p = P.id;
    const auto& u = U.state;
    const auto& v = U.test;
    const auto& p = P.state;
    const auto& q = P.test;

    const auto rho = c(o.rho);
    const auto mu = c(o.mu);
    const auto f = load(m->dim);
    const auto symDiv = [&](const FormExpr& s) { return forms::div(c(2.0) * mu * forms::symgrad(s)); };

    FormExpr galerkin = (rho * forms::inner(forms::dt(u), v)).dx();
    FormExpr spatial = (c(2.0) * mu * forms::inner(forms::symgrad(u), forms::symgrad(v))).dx() -
                       (p * forms::div(v)).dx() + (q * forms::div(u)).dx() - (rho * forms::inner(f, v)).dx();
    FormExpr residual = galerkin + spatial;
    FormExpr mass = (rho * forms::inner(u, v)).dx();
    FormExpr dissipation = (c(2.0) * mu * forms::inner(forms::symgrad(u), forms::symgrad(v))).dx();
    FormExpr work = (rho * forms::inner(f, v)).dx();

    if (o.subscale != SubscaleSpace::None) {
        const int order = o.subscale == SubscaleSpace::Copy ? 1 : 0;
        const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, type, order, m->dim));
        m->z = Z.id;
        const auto& z = Z.state;
        const auto& w = Z.test;
        const auto hK = o.fixed_h > 0.0 ? c(o.fixed_h) : forms::h();
        const auto beta = o.fixed_h > 0.0 ? c(o.c_nu * o.mu / (o.fixed_h * o.fixed_h))
                                          : c(o.c_nu) * mu / (hK * hK);
        forms::DynamicSubscaleInput in;
        in.resolved = u;
        in.resolved_test = v;
        in.subscale = z;
        in.subscale_test = w;
        in.rate_weight = rho;
        in.spatial_residual = -symDiv(u) + forms::grad(p) - rho * f;
        in.adjoint = {-symDiv(v), o.coupling == Coupling::Builder ? -forms::grad(q) : forms::grad(q)};
        in.damping = beta;
        const auto closure = forms::dynamicSubscaleForms(in);
        residual = residual + closure.residual();
        for (const auto& t : closure.terms()) {
            if (t.toString() != closure.coarse_rate.toString() &&
                t.toString() != closure.subscale_rate.toString() &&
                t.toString() != closure.subscale_resolved_rate.toString()) {
                spatial = spatial + t;
            }
        }
        // Independent of the builder: total mass, expected dissipation, load work.
        mass = (rho * forms::inner(u + z, v)).dx() + (rho * forms::inner(u + z, w)).dx();
        dissipation = dissipation + (beta * forms::inner(z, w)).dx() - forms::inner(symDiv(u), w).dx() -
                      forms::inner(z, symDiv(v)).dx();
        work = work + (rho * forms::inner(f, w)).dx();
    }

    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = o.jit;
    install.compiler_options.use_symbolic_tangent = true;
    for (const char* op : {"op", "spatial", "mass", "dissipation", "load", "multiplier_stiffness",
                           "multiplier_mass"}) {
        sys.addOperator(op);
    }
    std::vector<FieldId> all{m->u, m->p};
    std::vector<FieldId> primal{m->u};
    if (m->z != INVALID_FIELD_ID) {
        all.push_back(m->z);
        primal.push_back(m->z);
    }
    (void)systems::installFormulation(sys, "op", all, residual, install);
    (void)systems::installFormulation(sys, "spatial", all, spatial, install);
    (void)systems::installFormulation(sys, "mass", primal, mass, install);
    (void)systems::installFormulation(sys, "dissipation", primal, dissipation, install);
    (void)systems::installFormulation(sys, "load", primal, work, install);
    (void)systems::installFormulation(sys, "multiplier_stiffness", {m->p},
                                      forms::inner(forms::grad(p), forms::grad(q)).dx(), install);
    (void)systems::installFormulation(sys, "multiplier_mass", {m->p}, (p * q).dx(), install);

    systems::SetupInputs inputs;
    inputs.topology_override = m->mesh->topology();
    systems::SetupOptions setup;
    setup.use_constraints_in_assembly = !o.raw_blocks;
    sys.setup(setup, inputs);
    m->n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    return m;
}

/// Whether each DOF (global index) of the primal field sits at a boundary
/// vertex of the grid: a linear Lagrange cell's DOFs are its vertices,
/// component-blocked; every cell must agree.
std::vector<bool> primalBoundaryDofs(const SaddleModel& m)
{
    const auto& sys = *m.sys;
    const auto& handler = sys.fieldDofHandler(m.u);
    const auto offset = static_cast<std::size_t>(sys.fieldDofOffset(m.u));
    std::vector<int> vertex(m.n, -1);
    std::vector<bool> out(m.n, false);
    for (GlobalIndex cell = 0; cell < m.mesh->numCells(); ++cell) {
        const auto& corners = m.mesh->cells()[static_cast<std::size_t>(cell)];
        const auto dofs = handler.getDofMap().getCellDofs(cell);
        if (dofs.size() != corners.size() * static_cast<std::size_t>(m.dim)) {
            ADD_FAILURE() << "unexpected primal DOF count per cell " << dofs.size();
            return out;
        }
        for (std::size_t comp = 0; comp < static_cast<std::size_t>(m.dim); ++comp) {
            for (std::size_t a = 0; a < corners.size(); ++a) {
                const auto g = offset + static_cast<std::size_t>(dofs[comp * corners.size() + a]);
                if (vertex[g] >= 0 && vertex[g] != static_cast<int>(corners[a])) {
                    ADD_FAILURE() << "primal DOF " << g << " belongs to two vertices";
                }
                vertex[g] = static_cast<int>(corners[a]);
                out[g] = m.mesh->isBoundaryVertex(corners[a]);
            }
        }
    }
    return out;
}

/// Constrain the primal boundary DOFs to zero (TimeLoop runs); the system's
/// automatic gauge fixes the multiplier constant.
void constrainForRuns(SaddleModel& m)
{
    const auto boundary = primalBoundaryDofs(m);
    const auto offset = static_cast<std::size_t>(m.sys->fieldDofOffset(m.u));
    const auto count = static_cast<std::size_t>(m.sys->fieldDofHandler(m.u).getNumDofs());
    std::vector<GlobalIndex> constrained;
    for (std::size_t i = 0; i < count; ++i) {
        if (boundary[offset + i]) {
            constrained.push_back(static_cast<GlobalIndex>(offset + i));
            m.dirichlet.push_back(offset + i);
        }
    }
    m.sys->addConstraint(std::make_unique<constraints::DirichletBC>(std::move(constrained), 0.0));
    systems::SetupInputs inputs;
    inputs.topology_override = m.mesh->topology();
    m.sys->setup({}, inputs);
    m.n = static_cast<std::size_t>(m.sys->dofHandler().getNumDofs());
}

// ---------------------------------------------------------------------------
// Schur spectra
// ---------------------------------------------------------------------------

struct SchurCase {
    std::vector<Real> schur;          ///< S = B H^-1 B^T on the multiplier DOFs
    std::size_t n_mult{0};
    std::vector<Real> K_p, M_p;
    Real lambda{0.0};
    Real asymmetry_H{0.0};            ///< max |H - H^T| / max |H|
    Real coupling_defect{0.0};        ///< max |J_xp + J_px^T| / max |J_px|
    bool H_positive_definite{false};
    std::vector<sub::Point> multiplier_coordinates;
};

/// Cholesky of a dense symmetric matrix: true when every pivot is positive.
bool choleskyPositive(std::vector<Real> a, std::size_t n)
{
    for (std::size_t k = 0; k < n; ++k) {
        Real d = a[k * n + k];
        for (std::size_t j = 0; j < k; ++j) d -= a[k * n + j] * a[k * n + j];
        if (!(d > 0.0)) return false;
        d = std::sqrt(d);
        a[k * n + k] = d;
        for (std::size_t i = k + 1; i < n; ++i) {
            Real s = a[i * n + k];
            for (std::size_t j = 0; j < k; ++j) s -= a[i * n + j] * a[k * n + j];
            a[i * n + k] = s / d;
        }
    }
    return true;
}

/// The Schur complement of the transient Jacobian of step @p k under the
/// integrator of @p scheme, primal boundary DOFs removed when @p dirichlet.
SchurCase schurCase(SaddleModel& m, SchemeKind scheme, double k, bool dirichlet)
{
    TimeLoopOptions loop;
    loop.scheme = scheme;
    loop.dt = k;
    loop.generalized_alpha_rho_inf = 0.5;
    const auto step = stepIntegrationForStep(loop, 1, k, k);
    const auto J = sub::transientJacobian(*m.sys, "op", step.integrator, k);
    const auto n = m.n;

    std::vector<std::size_t> primal;
    const auto boundary = dirichlet ? primalBoundaryDofs(m) : std::vector<bool>(n, false);
    for (const auto i : sub::fieldDofs(*m.sys, m.u)) {
        if (!boundary[i]) primal.push_back(i);
    }
    if (m.z != INVALID_FIELD_ID) {
        for (const auto i : sub::fieldDofs(*m.sys, m.z)) primal.push_back(i);
    }
    const auto mult = sub::fieldDofs(*m.sys, m.p);

    SchurCase out;
    out.lambda = J.leading_coefficient;
    out.n_mult = mult.size();
    auto H = sub::submatrix(J.matrix, n, primal, primal);
    const auto B = sub::submatrix(J.matrix, n, mult, primal);    // J_px
    const auto Bt = sub::submatrix(J.matrix, n, primal, mult);   // J_xp, expected -B^T
    const auto np = primal.size();
    Real hmax = 0.0, hasym = 0.0, bmax = 0.0, bdef = 0.0;
    for (std::size_t i = 0; i < np; ++i)
        for (std::size_t j = 0; j < np; ++j) {
            hmax = std::max(hmax, std::abs(H[i * np + j]));
            hasym = std::max(hasym, std::abs(H[i * np + j] - H[j * np + i]));
        }
    for (std::size_t r = 0; r < mult.size(); ++r)
        for (std::size_t j = 0; j < np; ++j) {
            bmax = std::max(bmax, std::abs(B[r * np + j]));
            bdef = std::max(bdef, std::abs(Bt[j * mult.size() + r] + B[r * np + j]));
        }
    out.asymmetry_H = hasym / hmax;
    out.coupling_defect = bdef / bmax;
    for (std::size_t i = 0; i < np; ++i)
        for (std::size_t j = 0; j < i; ++j) H[i * np + j] = H[j * np + i] = 0.5 * (H[i * np + j] + H[j * np + i]);
    out.H_positive_definite = choleskyPositive(H, np);

    const std::vector<Real> zero(n, 0.0);
    out.K_p = sub::submatrix(sub::steadyJacobian(*m.sys, "multiplier_stiffness", zero), n, mult, mult);
    out.M_p = sub::submatrix(sub::steadyJacobian(*m.sys, "multiplier_mass", zero), n, mult, mult);
    analysis::SaddlePointBlocks blocks;
    blocks.primal_size = np;
    blocks.multiplier_size = mult.size();
    blocks.primal_operator = H;
    blocks.constraint = B;
    out.schur = analysis::multiplierSchurComplement(blocks);
    const auto pc = sub::lagrangeDofCoordinates(*m.sys, m.p, *m.mesh);
    out.multiplier_coordinates = pc;
    return out;
}

struct Spectrum {
    analysis::SchurSpectrumReport report;
    Real checkerboard_ratio{-1.0};
};

Spectrum spectrum(const SchurCase& s, Real rho, Real mu, const std::vector<Real>* checkerboard = nullptr)
{
    analysis::MultiplierReferenceNorm reference;
    reference.stiffness = s.K_p;
    reference.mass = s.M_p;
    reference.stiffness_weight = rho * s.lambda;
    reference.mass_weight = mu;
    const std::vector<Real> gauge(s.n_mult, 1.0);
    analysis::SchurSpectrumOptions options;
    options.gauge = gauge;
    options.gauge_count = 1;
    options.mode_count = 3;
    Spectrum out;
    out.report = analysis::multiplierSchurSpectrum(s.schur, s.n_mult, reference, options);
    if (checkerboard != nullptr) {
        out.checkerboard_ratio = analysis::multiplierSchurRatio(s.schur, s.n_mult, reference, options, *checkerboard);
    }
    return out;
}

/// The nodal checkerboard (-1)^(i+j) of a grid with spacing @p h.
std::vector<Real> checkerboard(const std::vector<sub::Point>& coords, Real h)
{
    std::vector<Real> out;
    for (const auto& x : coords) {
        const auto i = std::lround(x[0] / h);
        const auto j = std::lround(x[1] / h);
        out.push_back(((i + j) % 2 == 0) ? 1.0 : -1.0);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Energy runs
// ---------------------------------------------------------------------------

struct EnergyRun {
    analysis::EnergyStateSequence sequence;
    TimeLoopOptions options;
    bool success{false};
    std::string message;
    Real split_defect{0.0};
    std::vector<Real> residual_norms;   ///< the final Newton residual norm of each accepted step
};

std::vector<Real> endpointRate(SaddleModel& m, const std::vector<Real>& total_mass, double time,
                               const std::vector<Real>& state, Real* split_defect)
{
    const auto r = sub::steadyResidual(*m.sys, "spatial", state, time);
    const auto zd = sub::fieldDofs(*m.sys, m.z);
    std::vector<Real> G(zd.size());
    for (std::size_t i = 0; i < zd.size(); ++i) G[i] = -r[zd[i]];
    const auto lu = math::factor_dense_matrix(sub::submatrix(total_mass, m.n, zd, zd), zd.size(), "subscale mass");
    lu.solve_in_place(G);
    std::vector<Real> g(m.n, 0.0);
    for (std::size_t i = 0; i < zd.size(); ++i) g[zd[i]] = G[i];
    Real worst = 0.0, scale = 0.0;
    for (const auto i : sub::fieldDofs(*m.sys, m.u)) {
        if (std::find(m.dirichlet.begin(), m.dirichlet.end(), i) != m.dirichlet.end()) continue;
        Real mg = 0.0;
        for (std::size_t j = 0; j < m.n; ++j) mg += total_mass[i * m.n + j] * g[j];
        worst = std::max(worst, std::abs(-r[i] - mg));
        scale = std::max(scale, std::abs(r[i]));
    }
    *split_defect = std::max(*split_defect, scale > 0.0 ? worst / scale : worst);
    return g;
}

EnergyRun runEnergy(SaddleModel& m, SchemeKind scheme, double dt, int steps, const std::vector<Real>& total_mass)
{
    const auto n = m.n;
    auto factory = createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    const bool carried = scheme == SchemeKind::GeneralizedAlpha;
    auto history = TimeHistory::allocate(*factory, static_cast<GlobalIndex>(n), 2, carried);
    const std::vector<Real> zero(n, 0.0);
    setVectorByDof(history.uPrev(), zero);
    setVectorByDof(history.uPrev2(), zero);
    if (carried) setVectorByDof(history.uDot(), zero);
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);

    EnergyRun run;
    run.sequence.states.push_back(zero);
    if (carried) run.sequence.rates.push_back(zero);
    run.options.t0 = 0.0;
    run.options.dt = dt;
    run.options.t_end = dt * steps;
    run.options.max_steps = steps + 2;
    run.options.scheme = scheme;
    run.options.generalized_alpha_rho_inf = 0.5;
    run.options.newton.residual_op = "op";
    run.options.newton.jacobian_op = "op";
    // At a small step the multiplier is O(f) and the state O(k): the residual
    // of one direct solve leaves a work of order eps |p| |B| |U| that is not
    // small against the energy change.  Refinement reduces it to the floor
    // of the solve, which evaluateEnergy bounds from the final residual.
    run.options.newton.max_iterations = 6;
    run.options.newton.min_iterations = 4;
    run.options.newton.abs_tolerance = 0.0;
    run.options.newton.rel_tolerance = 1e-14;
    TimeLoopCallbacks callbacks;
    Real last_residual = 0.0;
    callbacks.on_nonlinear_done = [&](const TimeHistory&, const NewtonReport& report) {
        last_residual = static_cast<Real>(report.residual_norm);
    };
    callbacks.on_step_accepted = [&](TimeHistory& h) {
        run.residual_norms.push_back(last_residual);
        const auto s = h.uPrevSpan();
        run.sequence.states.emplace_back(s.begin(), s.end());
        if (carried) {
            const auto g = h.uDotSpan();
            run.sequence.rates.emplace_back(g.begin(), g.end());
        }
    };
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    TimeLoop loop(run.options);
    try {
        const auto report = loop.run(transient, *factory, *linear, history, callbacks);
        run.success = report.success;
        run.message = report.message;
    } catch (const std::exception& e) {
        run.message = e.what();
    }
    if (!carried) {
        for (std::size_t j = 0; j < run.sequence.states.size(); ++j) {
            run.sequence.rates.push_back(
                endpointRate(m, total_mass, dt * static_cast<double>(j), run.sequence.states[j], &run.split_defect));
        }
    }
    return run;
}

/// The multiplier has no mass, dissipation or load: clear its rows and columns
/// (a constrained multiplier row, e.g. the automatic gauge, may hold an identity entry).
void clearMultiplier(const SaddleModel& m, std::vector<Real>& a, bool matrix)
{
    for (const auto i : sub::fieldDofs(*m.sys, m.p)) {
        if (!matrix) {
            a[i] = 0.0;
            continue;
        }
        for (std::size_t j = 0; j < m.n; ++j) a[i * m.n + j] = a[j * m.n + i] = 0.0;
    }
}

std::vector<Real> totalMass(SaddleModel& m)
{
    auto M = sub::steadyJacobian(*m.sys, "mass", std::vector<Real>(m.n, 0.0));
    clearMultiplier(m, M, true);
    return M;
}

struct EnergyTerms {
    Real work{0.0};        ///< (F, X) - X^T D X
    Real magnitude{0.0};   ///< |(F, X)| + |X^T D X| + |X . B^T p| + |p . B X|
};

/// The expected work minus dissipation at a state, from the builder-independent
/// operators, and (a secondary scale, printed only) the absolute products of
/// (F, X), X^T D X and the two multiplier work terms x^T B^T p and p^T B x,
/// which cancel in the balance.
EnergyTerms expectedTerms(SaddleModel& m, const std::vector<Real>& D, const std::vector<Real>& J,
                          const std::vector<std::size_t>& mult, const std::vector<bool>& is_mult, double time,
                          std::span<const Real> x)
{
    const std::vector<Real> zero(m.n, 0.0);
    auto F = sub::steadyResidual(*m.sys, "load", zero, time);
    clearMultiplier(m, F, false);
    long double fx = 0.0L, xdx = 0.0L, fx_abs = 0.0L, xdx_abs = 0.0L, w1 = 0.0L, w2 = 0.0L;
    for (std::size_t i = 0; i < m.n; ++i) {
        long double dx = 0.0L;
        for (std::size_t j = 0; j < m.n; ++j) {
            const auto product = static_cast<long double>(D[i * m.n + j]) * x[j];
            dx += product;
            xdx_abs += std::abs(product * x[i]);
        }
        fx += static_cast<long double>(F[i]) * x[i];
        fx_abs += std::abs(static_cast<long double>(F[i]) * x[i]);
        xdx += dx * x[i];
        if (!is_mult[i]) {
            for (const auto j : mult) {
                w1 += std::abs(static_cast<long double>(x[i]) * J[i * m.n + j] * x[j]);
                w2 += std::abs(static_cast<long double>(x[j]) * J[j * m.n + i] * x[i]);
            }
        }
    }
    return {static_cast<Real>(fx - xdx), static_cast<Real>(fx_abs + xdx_abs + w1 + w2)};
}

/// The energy identity of each step of @p run.  @p solve_floor, when given,
/// receives per step the floor the balance can reach with the step's final
/// Newton residual r: where the law's pairing terms (weight w_t, tested state
/// R_t) test the step's discrete equation, the balance defect is
/// sum_t w_t (r, R_t), so |rhs - lhs| <= sum_t |w_t| |r| |R_t|, relative to
/// the step's scale (the Crank-Nicolson start of BDF2 adds its endpoint-rate
/// solves, whose defect the split check bounds).
analysis::EnergyIdentityReport evaluateEnergy(SaddleModel& m, const EnergyRun& run, const std::vector<Real>& total_mass,
                                              Real* product_scaled_balance = nullptr,
                                              std::vector<Real>* solve_floor = nullptr)
{
    const std::vector<Real> zero(m.n, 0.0);
    auto D = sub::steadyJacobian(*m.sys, "dissipation", zero);
    clearMultiplier(m, D, true);
    const auto J = sub::steadyJacobian(*m.sys, "spatial", zero);
    const auto mult = sub::fieldDofs(*m.sys, m.p);
    std::vector<bool> is_mult(m.n, false);
    for (const auto i : mult) is_mult[i] = true;
    const auto work = [&](double time, std::span<const Real> x) {
        return expectedTerms(m, D, J, mult, is_mult, time, x).work;
    };
    const auto term_magnitude = [&](double time, std::span<const Real> x) {
        return expectedTerms(m, D, J, mult, is_mult, time, x).magnitude;
    };
    const auto mass = analysis::denseSymmetricOperator(total_mass, m.n);
    analysis::EnergyIdentityReport report;
    const double dt = run.options.dt;
    for (int step = 0; step + 1 < static_cast<int>(run.sequence.states.size()); ++step) {
        const auto law = energyLawForStep(run.options, step, dt, dt);
        Real magnitude = 0.0;
        Real terms = 0.0;
        const Real rhs = analysis::stageWork(law, run.sequence, step, dt * step, work, &magnitude);
        (void)analysis::stageWork(law, run.sequence, step, dt * step, term_magnitude, &terms);
        auto own = analysis::evaluateEnergyIdentity(law, run.sequence, step, mass, rhs, magnitude);
        const auto products = analysis::evaluateEnergyIdentity(law, run.sequence, step, mass, rhs, terms);
        if (product_scaled_balance != nullptr) {
            *product_scaled_balance = std::max(*product_scaled_balance, products.balance_defect.value_or(0.0));
        }
        if (solve_floor != nullptr) {
            Real bound = 0.0;
            const Real residual = run.residual_norms.at(static_cast<std::size_t>(step));
            for (const auto& term : law.pairing) {
                const auto state = analysis::combineLevels(term.state, run.sequence, step);
                Real norm = 0.0;
                for (const auto x : state) norm += x * x;
                bound += std::abs(term.weight) * residual * std::sqrt(norm);
            }
            solve_floor->push_back(own.scale > 0.0 ? bound / own.scale : bound);
        }
        analysis::appendEnergyIdentityStep(report, std::move(own));
    }
    return report;
}

// ---------------------------------------------------------------------------
// The symmetric-gradient divergence of a test function on non-affine and
// quadratic cells: the coupling (z, -div(2 mu symgrad(v))) + (-div(2 mu symgrad(u)), w)
// ---------------------------------------------------------------------------

struct CrossModel {
    std::shared_ptr<sub::CellListMesh> mesh;
    std::unique_ptr<systems::FESystem> sys;
    int dim{2};
    int order{1};
    FieldId u{INVALID_FIELD_ID};
    FieldId z{INVALID_FIELD_ID};
    std::size_t n{0};
};

std::unique_ptr<CrossModel> buildCross(std::shared_ptr<sub::CellListMesh> mesh, int order, bool jit)
{
    auto m = std::make_unique<CrossModel>();
    m->mesh = std::move(mesh);
    m->dim = m->mesh->dimension();
    m->order = order;
    const auto type = m->mesh->type();
    m->sys = std::make_unique<systems::FESystem>(m->mesh);
    auto& sys = *m->sys;
    systems::FieldBinding fields(sys, "symmetric-gradient divergence test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, type, order, m->dim));
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, type, order, m->dim));
    m->u = U.id;
    m->z = Z.id;
    const auto mu = c(0.7);
    const auto symDiv = [&](const FormExpr& s) { return forms::div(c(2.0) * mu * forms::symgrad(s)); };
    const FormExpr cross = forms::inner(Z.state, -symDiv(U.test)).dx() + forms::inner(-symDiv(U.state), Z.test).dx() +
                           (c(1e-3) * forms::inner(U.state, U.test)).dx() +
                           (c(1e-3) * forms::inner(Z.state, Z.test)).dx();
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = jit;
    install.compiler_options.use_symbolic_tangent = true;
    sys.addOperator("cross");
    (void)systems::installFormulation(sys, "cross", {m->u, m->z}, cross, install);
    systems::SetupInputs inputs;
    inputs.topology_override = m->mesh->topology();
    systems::SetupOptions setup;
    setup.use_constraints_in_assembly = false;
    sys.setup(setup, inputs);
    m->n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    return m;
}

/// For a vector Lagrange field (component-blocked cell DOFs): the global DOF
/// index, its component and the physical coordinates of its node.
struct VectorDof {
    std::size_t global{0};
    int component{0};
    sub::Point x{};
};

std::vector<VectorDof> vectorDofs(const CrossModel& m, FieldId field)
{
    const auto& sys = *m.sys;
    const auto& space = *sys.fieldRecord(field).space;
    const auto* lagrange = dynamic_cast<const basis::LagrangeBasis*>(&space.element().basis());
    if (lagrange == nullptr) {
        ADD_FAILURE() << "not a Lagrange basis";
        return {};
    }
    const auto nn = lagrange->nodes().size();
    const auto offset = static_cast<std::size_t>(sys.fieldDofOffset(field));
    const auto& handler = sys.fieldDofHandler(field);
    std::vector<VectorDof> out(static_cast<std::size_t>(handler.getNumDofs()));
    std::vector<sub::Point> coords;
    for (GlobalIndex cell = 0; cell < m.mesh->numCells(); ++cell) {
        m.mesh->getCellCoordinates(cell, coords);
        std::vector<math::Vector<Real, 3>> nodes;
        for (const auto& p : coords) nodes.push_back({p[0], p[1], p[2]});
        const auto map = geometry::MappingFactory::create(
            geometry::MappingRequest{.element_type = m.mesh->type(), .geometry_order = 1, .use_affine = false,
                                     .basis = nullptr},
            nodes);
        const auto dofs = handler.getDofMap().getCellDofs(cell);
        if (dofs.size() != nn * static_cast<std::size_t>(m.dim)) {
            ADD_FAILURE() << "unexpected DOF count " << dofs.size() << " vs " << nn << " x " << m.dim;
            return {};
        }
        for (int comp = 0; comp < m.dim; ++comp) {
            for (std::size_t a = 0; a < nn; ++a) {
                const auto x = map->map_to_physical(lagrange->nodes()[a]);
                const auto local = static_cast<std::size_t>(dofs[static_cast<std::size_t>(comp) * nn + a]);
                out.at(local) = {offset + local, comp, {x[0], x[1], x[2]}};
            }
        }
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------

TEST(DynamicSubscaleSaddlePoint, CheckerboardSchurRatiosAreTheExactRationals)
{
    sub::GridOptions grid;
    grid.cells = 4;
    grid.periodic = true;
    SaddleOptions o;
    o.fixed_h = 0.25;
    o.c_nu = 16.0;
    auto m = buildSaddle(sub::structuredGrid(ElementType::Quad4, grid), o);

    struct Expected {
        double k;
        double bdf2;
        double ga;
    };
    const std::vector<Expected> table{
        {1.0, 771.0 / 515.0, 3087.0 / 2063.0},
        {1e-2, 267.0 / 203.0, 1143.0 / 887.0},
        {1e-4, 1923.0 / 1907.0, 9567.0 / 9503.0},
        {1e-8, 1171878.0 / 1171877.0, 5859387.0 / 5859383.0},
    };
    for (const auto& row : table) {
        for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
            const auto s = schurCase(*m, scheme, row.k, /*dirichlet=*/false);
            const auto cb = checkerboard(s.multiplier_coordinates, 0.25);
            const auto spec = spectrum(s, o.rho, o.mu, &cb);
            const double expected = scheme == SchemeKind::BDF2 ? row.bdf2 : row.ga;
            const double rel = std::abs(spec.checkerboard_ratio - expected) / expected;
            std::printf("[checkerboard] %s k=%.0e lambda*k=%.6f ratio=%.15f expected=%.15f rel=%.2e "
                        "theta_min=%.6e near-null=%zu H-asym=%.1e coupling=%.1e H-SPD=%d\n",
                        scheme == SchemeKind::BDF2 ? "BDF2" : "GA(0.5)", row.k, s.lambda * row.k,
                        spec.checkerboard_ratio, expected, rel, spec.report.eigenvalues.front(),
                        spec.report.near_null_count, s.asymmetry_H, s.coupling_defect,
                        static_cast<int>(s.H_positive_definite));
            EXPECT_LE(rel, 1e-8) << row.k;
            EXPECT_LE(s.asymmetry_H, 1e-14);
            EXPECT_LE(s.coupling_defect, 1e-14);
            EXPECT_TRUE(s.H_positive_definite);
            EXPECT_EQ(spec.report.near_null_count, 0u);
        }
    }

    // A vector P0 subscale cannot see the checkerboard's gradient: it stays a null mode.
    o.subscale = SubscaleSpace::P0;
    auto p0 = buildSaddle(sub::structuredGrid(ElementType::Quad4, grid), o);
    for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
        const auto s = schurCase(*p0, scheme, 1e-2, false);
        const auto cb = checkerboard(s.multiplier_coordinates, 0.25);
        const auto spec = spectrum(s, o.rho, o.mu, &cb);
        std::printf("[checkerboard] vector P0 %s k=1e-2 ratio=%.3e theta_max=%.3e near-null=%zu\n",
                    scheme == SchemeKind::BDF2 ? "BDF2" : "GA(0.5)", spec.checkerboard_ratio,
                    spec.report.largest_eigenvalue, spec.report.near_null_count);
        EXPECT_LE(spec.checkerboard_ratio, 1e-12 * spec.report.largest_eigenvalue);
        EXPECT_GE(spec.report.near_null_count, 1u);
    }
}

TEST(DynamicSubscaleSaddlePoint, NoMultiplierNullModeBeyondTheGaugeOnAnyFamily)
{
    struct Mesh {
        const char* label;
        ElementType type;
        sub::GridOptions grid;
        Real c_nu;
    };
    std::vector<Mesh> meshes{
        {"Tri3 6x6", ElementType::Triangle3, {.cells = 6}, 32.0},
        {"Quad4 6x6", ElementType::Quad4, {.cells = 6}, 32.0},
        {"Quad4 6x6 perturbed", ElementType::Quad4, {.cells = 6, .perturbation = 0.25}, 32.0},
        {"Tet4 3x3x3", ElementType::Tetra4, {.cells = 3}, 64.0},
        {"Hex8 4x4x4", ElementType::Hex8, {.cells = 4}, 64.0},
        {"Hex8 4x4x4 perturbed", ElementType::Hex8, {.cells = 4, .perturbation = 0.25}, 64.0},
        {"Hex8 4x4x4 warped", ElementType::Hex8, {.cells = 4, .multilinear_warp = true}, 64.0},
    };
    for (const auto& mesh : meshes) {
        SaddleOptions o;
        o.c_nu = mesh.c_nu;
        auto m = buildSaddle(sub::structuredGrid(mesh.type, mesh.grid), o);
        for (const double k : {1.0, 1e-2, 1e-4, 1e-8}) {
            for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
                const auto s = schurCase(*m, scheme, k, /*dirichlet=*/true);
                const auto spec = spectrum(s, o.rho, o.mu);
                std::printf("[spectrum] %s %s %s k=%.0e n_mult=%zu theta_min=%.6e theta_2=%.6e theta_max=%.6e "
                            "near-null=%zu H-SPD=%d H-asym=%.1e coupling=%.1e\n",
                            mesh.label, subscaleName(o.subscale), scheme == SchemeKind::BDF2 ? "BDF2" : "GA(0.5)", k,
                            s.n_mult, spec.report.eigenvalues.front(),
                            spec.report.eigenvalues.size() > 1 ? spec.report.eigenvalues[1] : 0.0,
                            spec.report.largest_eigenvalue, spec.report.near_null_count,
                            static_cast<int>(s.H_positive_definite), s.asymmetry_H, s.coupling_defect);
                EXPECT_TRUE(s.H_positive_definite) << mesh.label << " k=" << k;
                EXPECT_EQ(spec.report.near_null_count, 0u) << mesh.label << " k=" << k;
                EXPECT_LE(s.coupling_defect, 1e-13) << mesh.label;
            }
        }
    }
    // Contrast: without a subscale, and with a vector P0 subscale, equal-order
    // Q1 keeps null multiplier modes beyond the constant.
    for (const auto type : {ElementType::Quad4, ElementType::Hex8}) {
        for (const auto space : {SubscaleSpace::None, SubscaleSpace::P0}) {
            SaddleOptions o;
            o.subscale = space;
            o.c_nu = 64.0;
            sub::GridOptions grid;
            grid.cells = type == ElementType::Quad4 ? 6 : 4;
            auto m = buildSaddle(sub::structuredGrid(type, grid), o);
            const auto s = schurCase(*m, SchemeKind::BDF2, 1e-2, true);
            const auto spec = spectrum(s, o.rho, o.mu);
            std::printf("[spectrum] contrast %s %s BDF2 k=1e-2 theta_min=%.3e near-null=%zu\n",
                        type == ElementType::Quad4 ? "Quad4 6x6" : "Hex8 4x4x4", subscaleName(space),
                        spec.report.eigenvalues.front(), spec.report.near_null_count);
            EXPECT_GE(spec.report.near_null_count, 1u);
        }
    }
}

TEST(DynamicSubscaleSaddlePoint, TheCopySeesEveryMultiplierGradientOnEveryCell)
{
    struct Mesh {
        const char* label;
        ElementType type;
        sub::GridOptions grid;
    };
    const std::vector<Mesh> meshes{
        {"Tri3 6x6", ElementType::Triangle3, {.cells = 6}},
        {"Quad4 6x6 perturbed", ElementType::Quad4, {.cells = 6, .perturbation = 0.25}},
        {"Tet4 3x3x3", ElementType::Tetra4, {.cells = 3}},
        {"Hex8 4x4x4 perturbed", ElementType::Hex8, {.cells = 4, .perturbation = 0.25}},
        {"Hex8 4x4x4 warped", ElementType::Hex8, {.cells = 4, .multilinear_warp = true}},
    };
    for (const auto& mesh : meshes) {
        const auto grid = sub::structuredGrid(mesh.type, mesh.grid);
        const auto continuous = std::make_shared<basis::LagrangeBasis>(mesh.type, 1);
        const auto copy = analysis::CellLocalScalarSet::fromBasis(continuous);
        const auto p0 = analysis::CellLocalScalarSet::fromBasis(std::make_shared<basis::LagrangeBasis>(mesh.type, 0));
        const auto rule = quadrature::QuadratureFactory::create(mesh.type, 8);
        Real min_c = 1e300, min_margin = 1e300, max_p0 = 0.0;
        for (std::size_t cell = 0; cell < grid->cells().size(); ++cell) {
            std::vector<math::Vector<Real, 3>> nodes;
            for (const auto& x : grid->cellCoordinates()[cell]) nodes.push_back({x[0], x[1], x[2]});
            const auto map = geometry::MappingFactory::create(
                geometry::MappingRequest{.element_type = mesh.type, .geometry_order = 1, .use_affine = false,
                                         .basis = nullptr},
                nodes);
            const auto c = analysis::certifyGradientVisibility(*map, *continuous, copy, *rule);
            min_c = std::min(min_c, c.visibility);
            min_margin = std::min(min_margin, c.visibility - c.geometric_bound);
            const bool tensor = mesh.type == ElementType::Quad4 || mesh.type == ElementType::Hex8;
            if (tensor) {
                const auto z = analysis::certifyGradientVisibility(*map, *continuous, p0, *rule);
                max_p0 = std::max(max_p0, z.squared_visibility);
            }
        }
        std::printf("[visibility] %s cells=%zu min c_G(copy)=%.6f min (c_G - bound)=%.3e max c^2(P0)=%.3e\n",
                    mesh.label, grid->cells().size(), min_c, min_margin, max_p0);
        EXPECT_GE(min_c, 1e-3) << mesh.label;
        if (mesh.type == ElementType::Quad4 || mesh.type == ElementType::Hex8) {
            EXPECT_GE(min_margin, -1e-12) << mesh.label;
            EXPECT_LE(max_p0, 1e-14) << mesh.label;
        }
    }
}

TEST(DynamicSubscaleSaddlePoint, MultiplierWorkCancelsInTheEnergyLaw)
{
    struct Case {
        const char* label;
        ElementType type;
        sub::GridOptions grid;
    };
    const std::vector<Case> cases{
        {"Quad4 4x4 perturbed", ElementType::Quad4, {.cells = 4, .perturbation = 0.2}},
        {"Tri3 4x4", ElementType::Triangle3, {.cells = 4}},
        {"Hex8 2x2x2 warped", ElementType::Hex8, {.cells = 2, .multilinear_warp = true}},
    };
    for (const auto& k : cases) {
        SaddleOptions o;
        o.c_nu = k.type == ElementType::Hex8 ? 64.0 : 32.0;
        o.raw_blocks = false;
        auto m = buildSaddle(sub::structuredGrid(k.type, k.grid), o);
        constrainForRuns(*m);
        const auto total_mass = totalMass(*m);
        for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
            for (const double dt : {0.05, 1e-5}) {
                const auto run = runEnergy(*m, scheme, dt, 6, total_mass);
                ASSERT_TRUE(run.success) << k.label << ": " << run.message;
                Real product_scaled = 0.0;
                std::vector<Real> solve_floor;
                const auto report = evaluateEnergy(*m, run, total_mass, &product_scaled, &solve_floor);
                ASSERT_EQ(solve_floor.size(), report.steps.size());
                Real max_floor = 0.0;
                for (std::size_t j = 0; j < report.steps.size(); ++j) {
                    const auto& s = report.steps[j];
                    std::printf("[energy] %s %s dt=%.0e step %d E_n=%.6e E_n+1=%.6e lhs=%.6e rhs=%.6e "
                                "identity=%.2e balance=%.2e solve floor=%.2e\n",
                                k.label, scheme == SchemeKind::BDF2 ? "BDF2+CN" : "GA(0.5)", dt, s.step,
                                s.energy_before, s.energy_after, s.left_side, s.right_side.value_or(0.0),
                                s.identity_defect, s.balance_defect.value_or(-1.0), solve_floor[j]);
                    // The balance holds to 1e-12 above the floor of the step's
                    // solve: the work of its final Newton residual.
                    ASSERT_TRUE(s.balance_defect.has_value());
                    EXPECT_LE(*s.balance_defect, 1e-12 + solve_floor[j]) << k.label << " dt=" << dt << " step " << s.step;
                    max_floor = std::max(max_floor, solve_floor[j]);
                }
                std::printf("[energy] %s %s dt=%.0e max identity=%.2e max balance=%.2e max solve floor=%.2e "
                            "(secondary: scaled by the absolute products of the cancelling terms %.2e) split=%.2e\n",
                            k.label, scheme == SchemeKind::BDF2 ? "BDF2+CN" : "GA(0.5)", dt, report.max_identity_defect,
                            report.max_balance_defect.value_or(-1.0), max_floor, product_scaled, run.split_defect);
                EXPECT_LE(report.max_identity_defect, 1e-12);
                EXPECT_LE(run.split_defect, 1e-9) << k.label << " dt=" << dt;
                EXPECT_GT(report.steps.back().energy_after, 0.0);
            }
        }
    }

    // Negative control: the multiplier entry of L* with the wrong sign leaves
    // the multiplier work 2 (grad p, z): the expected law fails.
    SaddleOptions o;
    o.c_nu = 32.0;
    o.coupling = Coupling::MultiplierFlipped;
    o.raw_blocks = false;
    auto m = buildSaddle(sub::structuredGrid(ElementType::Quad4, {.cells = 4, .perturbation = 0.2}), o);
    constrainForRuns(*m);
    const auto total_mass = totalMass(*m);
    const auto run = runEnergy(*m, SchemeKind::BDF2, 0.05, 6, total_mass);
    ASSERT_TRUE(run.success) << run.message;
    const auto report = evaluateEnergy(*m, run, total_mass);
    std::printf("[energy] flipped multiplier coupling BDF2+CN max identity=%.2e max balance=%.2e\n",
                report.max_identity_defect, report.max_balance_defect.value_or(-1.0));
    ASSERT_TRUE(report.max_balance_defect.has_value());
    EXPECT_GE(*report.max_balance_defect, 1e-3);
}

TEST(DynamicSubscaleSaddlePoint, ClosureKernelsRunCompiledAndMatchTheInterpretedForms)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4, ElementType::Tetra4, ElementType::Hex8}) {
        sub::GridOptions grid;
        grid.cells = 2;
        grid.perturbation = 0.2;
        SaddleOptions o;
        auto m = buildSaddle(sub::structuredGrid(type, grid), o);
        int kernels = 0;
        const auto interpreted = sub::interpretedCellTerms(*m->sys, "op", &kernels);
        // The same forms interpreted: residual and Jacobian at a nonzero state.
        o.jit = false;
        auto reference = buildSaddle(sub::structuredGrid(type, grid), o);
        ASSERT_EQ(reference->n, m->n);
        std::vector<Real> state(m->n);
        for (std::size_t i = 0; i < m->n; ++i) state[i] = 0.3 * std::sin(0.7 * static_cast<double>(i) + 0.2);
        const auto r = sub::steadyResidual(*m->sys, "spatial", state, 0.4);
        const auto r_ref = sub::steadyResidual(*reference->sys, "spatial", state, 0.4);
        const auto J = sub::steadyJacobian(*m->sys, "spatial", state, 0.4);
        const auto J_ref = sub::steadyJacobian(*reference->sys, "spatial", state, 0.4);
        Real dr = 0.0, sr = 0.0, dJ = 0.0, sJ = 0.0;
        for (std::size_t i = 0; i < r.size(); ++i) {
            dr = std::max(dr, std::abs(r[i] - r_ref[i]));
            sr = std::max(sr, std::abs(r_ref[i]));
        }
        for (std::size_t i = 0; i < J.size(); ++i) {
            dJ = std::max(dJ, std::abs(J[i] - J_ref[i]));
            sJ = std::max(sJ, std::abs(J_ref[i]));
        }
        std::printf("[compiled] saddle point %d-node cells op: %d cell kernels checked, interpreted: '%s'; "
                    "compiled vs interpreted residual %.2e Jacobian %.2e (relative to max entry)\n",
                    static_cast<int>(m->mesh->cellCoordinates().front().size()), kernels, interpreted.c_str(),
                    dr / sr, dJ / sJ);
        EXPECT_GT(kernels, 0);
        EXPECT_TRUE(interpreted.empty()) << interpreted;
        EXPECT_LE(dr / sr, 1e-13);
        EXPECT_LE(dJ / sJ, 1e-13);
    }
}

TEST(DynamicSubscaleSaddlePoint, SymmetricGradientDivergenceOfATestFunctionCompilesOnEveryCell)
{
    struct Case {
        const char* label;
        ElementType type;
        int order;
        sub::GridOptions grid;
        bool affine;
    };
    const std::vector<Case> cases{
        {"Quad4 Q1 warped 3x3", ElementType::Quad4, 1, {.cells = 3, .multilinear_warp = true}, false},
        {"Quad4 Q1 perturbed 4x4", ElementType::Quad4, 1, {.cells = 4, .perturbation = 0.25}, false},
        {"Quad4 Q2 warped 3x3", ElementType::Quad4, 2, {.cells = 3, .multilinear_warp = true}, false},
        {"Quad4 Q2 regular 3x3", ElementType::Quad4, 2, {.cells = 3}, true},
        {"Hex8 Q1 warped 2x2x2", ElementType::Hex8, 1, {.cells = 2, .multilinear_warp = true}, false},
        {"Hex8 Q1 perturbed 3x3x3", ElementType::Hex8, 1, {.cells = 3, .perturbation = 0.25}, false},
        {"Hex8 Q2 warped 2x2x2", ElementType::Hex8, 2, {.cells = 2, .multilinear_warp = true}, false},
        {"Hex8 Q2 regular 2x2x2", ElementType::Hex8, 2, {.cells = 2}, true},
        {"Tri3 P2 4x4", ElementType::Triangle3, 2, {.cells = 4}, true},
        {"Tet4 P2 2x2x2", ElementType::Tetra4, 2, {.cells = 2}, true},
    };
    for (const auto& k : cases) {
        auto jit = buildCross(sub::structuredGrid(k.type, k.grid), k.order, true);
        auto interp = buildCross(sub::structuredGrid(k.type, k.grid), k.order, false);
        ASSERT_EQ(jit->n, interp->n);
        const auto n = jit->n;
        int kernels = 0;
        const auto interpreted = sub::interpretedCellTerms(*jit->sys, "cross", &kernels);

        // State: u random, z random.
        std::vector<Real> state(n);
        for (std::size_t i = 0; i < n; ++i) state[i] = 0.3 * std::sin(1.3 * static_cast<double>(i) + 0.4);
        const auto r = sub::steadyResidual(*jit->sys, "cross", state, 0.0);
        const auto r_ref = sub::steadyResidual(*interp->sys, "cross", state, 0.0);
        const auto J = sub::steadyJacobian(*jit->sys, "cross", state, 0.0);
        const auto J_ref = sub::steadyJacobian(*interp->sys, "cross", state, 0.0);
        Real dr = 0, sr = 0, dJ = 0, sJ = 0;
        for (std::size_t i = 0; i < n; ++i) {
            dr = std::max(dr, std::abs(r[i] - r_ref[i]));
            sr = std::max(sr, std::abs(r_ref[i]));
        }
        for (std::size_t i = 0; i < n * n; ++i) {
            dJ = std::max(dJ, std::abs(J[i] - J_ref[i]));
            sJ = std::max(sJ, std::abs(J_ref[i]));
        }
        // Test-side block J[u, z] (new lowering) against the trial-side block J[z, u]^T (existing lowering).
        const auto ud = sub::fieldDofs(*jit->sys, jit->u);
        const auto zd = sub::fieldDofs(*jit->sys, jit->z);
        Real asym = 0, smax = 0;
        for (const auto i : ud)
            for (const auto j : zd) {
                asym = std::max(asym, std::abs(J[i * n + j] - J[j * n + i]));
                smax = std::max(smax, std::abs(J[i * n + j]));
            }
        // Physical linear field L(x) = A x + b: the test-side rows (u-rows at u = 0, z random)
        // must annihilate it: sum_i c_i int z . div(sym(grad phi_i)) = int z . div(sym(grad L)) = 0.
        const auto udofs = vectorDofs(*jit, jit->u);
        std::vector<Real> zstate(n, 0.0);
        for (const auto j : zd) zstate[j] = 0.5 * std::cos(0.9 * static_cast<double>(j) + 0.1);
        const auto rz = sub::steadyResidual(*jit->sys, "cross", zstate, 0.0);
        const auto rz_ref = sub::steadyResidual(*interp->sys, "cross", zstate, 0.0);
        const Real A[3][3] = {{0.3, -1.1, 0.7}, {0.9, 0.2, -0.4}, {-0.6, 0.5, 1.3}};
        const Real b[3] = {0.2, -0.3, 0.1};
        long double lin = 0, lin_abs = 0, lin_ref = 0;
        for (const auto& d : udofs) {
            Real cval = b[d.component];
            for (int e = 0; e < jit->dim; ++e) cval += A[d.component][e] * d.x[static_cast<std::size_t>(e)];
            lin += static_cast<long double>(cval) * rz[d.global];
            lin_ref += static_cast<long double>(cval) * rz_ref[d.global];
            lin_abs += std::abs(static_cast<long double>(cval) * rz[d.global]);
        }
        // Contrast: a physical quadratic field Q (not annihilated).  On affine cells the value is known:
        // 2D Q = (x^2, x y): div(sym(grad Q)) = (2.5, 0); 3D Q = (x^2, x y, y z): (2.5, 0.5, 0); with z = (1, ..., 1)
        // (a constant, partition of unity) sum_i c_i r_i = -2 mu (2.5 [+ 0.5]) |Omega| = -3.5 (2D) or -4.2 (3D).
        std::vector<Real> zone(n, 0.0);
        for (const auto j : zd) zone[j] = 1.0;
        const auto r1 = sub::steadyResidual(*jit->sys, "cross", zone, 0.0);
        long double quad = 0;
        for (const auto& d : udofs) {
            const Real x = d.x[0], y = d.x[1], zz = d.x[2];
            Real q = 0.0;
            if (d.component == 0) q = x * x;
            if (d.component == 1) q = x * y;
            if (d.component == 2) q = y * zz;
            quad += static_cast<long double>(q) * r1[d.global];
        }
        const Real expected_quad = jit->dim == 2 ? -3.5 : -4.2;
        std::printf("[compiled-cells] %-24s n=%zu kernels=%d interpreted='%s' cmp-vs-interp r=%.2e J=%.2e "
                    "testside-vs-trialside^T=%.2e linear-annihilation=%.2e (interp %.2e) quad=%.15f "
                    "(expected %.1f on affine cells, rel %.2e)\n",
                    k.label, n, kernels, interpreted.c_str(), dr / sr, dJ / sJ, asym / smax,
                    static_cast<double>(std::abs(lin) / lin_abs), static_cast<double>(std::abs(lin_ref) / lin_abs),
                    static_cast<double>(quad), expected_quad,
                    static_cast<double>(std::abs(quad - expected_quad) / std::abs(expected_quad)));
        EXPECT_TRUE(interpreted.empty()) << k.label << ": " << interpreted;
        EXPECT_LE(dr / sr, 1e-13) << k.label;
        EXPECT_LE(dJ / sJ, 1e-13) << k.label;
        EXPECT_LE(asym / smax, 1e-13) << k.label;
        EXPECT_LE(static_cast<double>(std::abs(lin) / lin_abs), 1e-12) << k.label;
        if (k.affine && k.order == 2) {
            EXPECT_LE(static_cast<double>(std::abs(quad - expected_quad) / std::abs(expected_quad)), 1e-12) << k.label;
        }
    }
}

} // namespace svmp::FE::timestepping::test
