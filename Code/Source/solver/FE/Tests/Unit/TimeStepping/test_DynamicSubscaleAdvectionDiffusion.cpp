/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// The dynamic-subscale builder (Forms/DynamicSubscale.h) on a scalar
// advection-diffusion-reaction model,
//
//     dt(u) + a.grad(u) - eps lap(u) + sigma u = f,
//
// with the algebraic-subgrid-scale adjoint L* v = -a.grad(v) - eps lap(v) +
// sigma v and a scalar cell-local subscale z, the cell-wise copy of the
// resolved Lagrange space.  The checks:
//  - the builder's terms and its refusals;
//  - exact consistency: a space-time solution the space and the stencils
//    represent, with z = 0, satisfies every resolved and every subscale row
//    (analysis::checkRowConsistency, every integrator);
//  - the energy law of the closure on TimeLoop runs, with the dissipation
//    eps |grad u|^2 + sigma |u|^2 + |beta^1/2 z|^2 + 2 (z, sigma u - eps lap u)_h
//    assembled independently of the builder: the advective cross terms cancel
//    only with the builder's signs;
//  - compiled residual and tangent kernels.

#include <gtest/gtest.h>

#include "Analysis/DiscreteEnergyIdentity.h"
#include "Analysis/RowConsistencyHarness.h"
#include "Constraints/DirichletBC.h"
#include "Forms/DynamicSubscale.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "Math/DenseLinearAlgebra.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/DynamicSubscaleTestSupport.h"
#include "Tests/Unit/TimeStepping/QuadGridTestMesh.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace svmp::FE::timestepping::test {

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace analysis = svmp::FE::analysis;
namespace sub = svmp::FE::timestepping::test::subscale;

using forms::FormExpr;

constexpr int kBoundary = 1;
constexpr Real kRoundOff = 100.0 * std::numeric_limits<Real>::epsilon();

FormExpr c(Real v) { return FormExpr::constant(v); }

// ---------------------------------------------------------------------------
// Builder structure
// ---------------------------------------------------------------------------

struct Symbols {
    std::shared_ptr<spaces::FunctionSpace> Vu, Vz, Vq;
    FormExpr u, v, z, w, p, q;
};

Symbols symbols()
{
    Symbols s;
    s.Vu = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 2);
    s.Vz = spaces::Space(spaces::SpaceType::L2, ElementType::Quad4, 1, 2);
    s.Vq = spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1);
    s.u = forms::StateField(0, *s.Vu, "u");
    s.v = forms::TestField(0, *s.Vu, "v");
    s.z = forms::StateField(1, *s.Vz, "z");
    s.w = forms::TestField(1, *s.Vz, "w");
    s.p = forms::StateField(2, *s.Vq, "p");
    s.q = forms::TestField(2, *s.Vq, "q");
    return s;
}

/// The constrained-field input: R_s = -div(2 mu eps(u)) + grad p - rho f, L* = (-div(2 mu eps(v)), -grad q).
forms::DynamicSubscaleInput constrainedInput(const Symbols& s)
{
    const auto rho = c(1.5);
    const auto mu = c(0.25);
    const auto f = forms::as_vector({forms::component(forms::x(), 1), forms::t()});
    forms::DynamicSubscaleInput in;
    in.resolved = s.u;
    in.resolved_test = s.v;
    in.subscale = s.z;
    in.subscale_test = s.w;
    in.rate_weight = rho;
    in.spatial_residual = -forms::div(c(2.0) * mu * forms::symgrad(s.u)) + forms::grad(s.p) - rho * f;
    in.adjoint = {-forms::div(c(2.0) * mu * forms::symgrad(s.v)), -forms::grad(s.q)};
    in.damping = c(16.0) * mu / (forms::h() * forms::h());
    return in;
}

bool holdsTimeDerivative(const forms::FormExprNode& node)
{
    if (node.type() == forms::FormExprType::TimeDerivative) return true;
    for (const auto* child : node.children()) {
        if (child != nullptr && holdsTimeDerivative(*child)) return true;
    }
    return false;
}

template <class F>
std::string refusal(F&& make)
{
    try {
        (void)make();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "<no refusal>";
}

// ---------------------------------------------------------------------------
// The advection-diffusion-reaction model
// ---------------------------------------------------------------------------

constexpr std::array<Real, 2> kAdvection{0.9, -0.6};
constexpr Real kDiffusion = 0.05;
constexpr Real kReaction = 0.7;

/// u(x, t) = A(x) + t B(x), A and B quadratic polynomials in (x, y).
struct SpaceTimeSolution {
    std::array<Real, 6> A{0.7, -1.1, 0.4, 0.0, 0.0, 0.0};   // 1, x, y, x^2, x y, y^2
    std::array<Real, 6> B{0.3, 0.5, -0.8, 0.0, 0.0, 0.0};

    static Real poly(const std::array<Real, 6>& k, Real x, Real y)
    {
        return k[0] + k[1] * x + k[2] * y + k[3] * x * x + k[4] * x * y + k[5] * y * y;
    }
    [[nodiscard]] Real value(Real x, Real y, Real t) const { return poly(A, x, y) + t * poly(B, x, y); }
    [[nodiscard]] Real rate(Real x, Real y) const { return poly(B, x, y); }

    static FormExpr polyExpr(const std::array<Real, 6>& k)
    {
        const auto x = forms::component(forms::x(), 0);
        const auto y = forms::component(forms::x(), 1);
        return c(k[0]) + c(k[1]) * x + c(k[2]) * y + c(k[3]) * x * x + c(k[4]) * x * y + c(k[5]) * y * y;
    }
    static FormExpr gradExpr(const std::array<Real, 6>& k)
    {
        const auto x = forms::component(forms::x(), 0);
        const auto y = forms::component(forms::x(), 1);
        return forms::as_vector({c(k[1]) + c(2.0 * k[3]) * x + c(k[4]) * y, c(k[2]) + c(k[4]) * x + c(2.0 * k[5]) * y});
    }
    [[nodiscard]] FormExpr valueExpr() const { return polyExpr(A) + forms::t() * polyExpr(B); }
    [[nodiscard]] FormExpr gradientExpr() const { return gradExpr(A) + forms::t() * gradExpr(B); }
    [[nodiscard]] FormExpr laplacianExpr() const
    {
        return c(2.0 * (A[3] + A[5])) + forms::t() * c(2.0 * (B[3] + B[5]));
    }
    [[nodiscard]] FormExpr rateExpr() const { return polyExpr(B); }
};

enum class AdrVariant {
    Builder,                  ///< the builder's closure
    AdjointNegated,           ///< the builder given -L* (wrong coarse-correction sign)
    NoResolvedRateInSubscale, ///< the subscale row with (dt(z), w) in place of (dt(u_h + z), w)
    PerFieldRates,            ///< the same rows with each rate written per field, (dt(u_h), .) + (dt(z), .)
};

struct AdrOptions {
    int cells{4};
    int order{1};
    Real warp{0.0};
    AdrVariant variant{AdrVariant::Builder};
    /// The load: the exact solution's (consistency) or t (1 + x y) (energy, zero start).
    bool manufactured{true};
    bool natural_flux{true};    ///< exact boundary flux (consistency); else homogeneous Dirichlet on u
    SpaceTimeSolution exact{};
};

struct AdrModel {
    std::shared_ptr<QuadGridMeshAccess> mesh;
    std::unique_ptr<systems::FESystem> sys;
    FieldId u{INVALID_FIELD_ID};
    FieldId z{INVALID_FIELD_ID};
    std::size_t n{0};
    std::vector<systems::OperatorTag> terms;
    std::vector<std::size_t> dirichlet;   ///< constrained u DOFs (global)
    forms::DynamicSubscaleForms closure;
};

std::unique_ptr<AdrModel> buildAdr(const AdrOptions& o)
{
    auto m = std::make_unique<AdrModel>();
    m->mesh = std::make_shared<QuadGridMeshAccess>(o.cells, kBoundary, o.warp);
    m->sys = std::make_unique<systems::FESystem>(m->mesh);
    auto& sys = *m->sys;
    systems::FieldBinding fields(sys, "dynamic subscale ADR test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, o.order, 1));
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, ElementType::Quad4, o.order, 1));
    m->u = U.id;
    m->z = Z.id;
    const auto& u = U.state;
    const auto& v = U.test;
    const auto& z = Z.state;
    const auto& w = Z.test;

    const auto a = forms::as_vector({c(kAdvection[0]), c(kAdvection[1])});
    const auto eps = c(kDiffusion);
    const auto sigma = c(kReaction);
    const auto x = forms::x();
    const auto f = o.manufactured
                       ? o.exact.rateExpr() + forms::inner(a, o.exact.gradientExpr()) - eps * o.exact.laplacianExpr() +
                             sigma * o.exact.valueExpr()
                       : forms::t() * (c(1.0) + forms::component(x, 0) * forms::component(x, 1));
    const Real speed = std::hypot(kAdvection[0], kAdvection[1]);
    const auto hK = forms::h();
    const auto beta = c(12.0) * eps / (hK * hK) + c(2.0 * speed) / hK + sigma;

    // The coarse rate acts on the total u + z (the formulation's, with the closure).
    std::vector<FormExpr> galerkin{
        o.variant == AdrVariant::PerFieldRates ? (forms::dt(u) * v).dx() : (forms::dt(u + z) * v).dx(),
        (forms::inner(a, forms::grad(u)) * v).dx(),
        (eps * forms::inner(forms::grad(u), forms::grad(v))).dx(),
        (sigma * u * v).dx(),
        -(f * v).dx(),
    };
    if (o.natural_flux) {
        galerkin.push_back(-(eps * forms::inner(o.exact.gradientExpr(), FormExpr::normal()) * v).ds(kBoundary));
    }

    forms::DynamicSubscaleInput in;
    in.resolved = u;
    in.resolved_test = v;
    in.subscale = z;
    in.subscale_test = w;
    in.spatial_residual = forms::inner(a, forms::grad(u)) - eps * forms::laplacian(u) + sigma * u - f;
    const auto adjoint = -forms::inner(a, forms::grad(v)) - eps * forms::laplacian(v) + sigma * v;
    in.adjoint = {o.variant == AdrVariant::AdjointNegated ? -adjoint : adjoint};
    in.damping = beta;
    m->closure = forms::dynamicSubscaleForms(in);

    std::vector<FormExpr> terms = galerkin;
    if (o.variant == AdrVariant::PerFieldRates) {
        // Every rate its own integral on one field: (dt(z), v) beside the
        // Galerkin (dt(u), v), and (dt(u), w) + (dt(z), w) for the subscale row.
        terms.push_back((forms::dt(z) * v).dx());
        for (const auto& t : m->closure.coarse_correction) terms.push_back(t);
        terms.push_back((forms::dt(u) * w).dx());
        terms.push_back((forms::dt(z) * w).dx());
        terms.push_back(m->closure.subscale_residual);
        terms.push_back(m->closure.subscale_damping);
    } else {
        for (const auto& t : m->closure.terms()) {
            const bool subscale_rate = t.toString() == m->closure.subscale_rate.toString();
            terms.push_back(o.variant == AdrVariant::NoResolvedRateInSubscale && subscale_rate
                                ? (forms::dt(z) * w).dx()
                                : t);
        }
    }
    FormExpr residual;
    FormExpr spatial;
    for (const auto& t : terms) {
        residual = forms::sumOf(residual, t);
        if (!holdsTimeDerivative(*t.node())) spatial = forms::sumOf(spatial, t);
    }

    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    for (const char* op : {"op", "spatial", "mass", "dissipation", "load"}) sys.addOperator(op);
    (void)systems::installFormulation(sys, "op", {m->u, m->z}, residual, install);
    (void)systems::installFormulation(sys, "spatial", {m->u, m->z}, spatial, install);
    // Independent of the builder: the total mass (u + z, v + w), the expected
    // dissipation and the load work (f, v + w).
    (void)systems::installFormulation(sys, "mass", {m->u, m->z},
                                      ((u + z) * v).dx() + ((u + z) * w).dx(), install);
    const auto symmetric_strong = [&](const FormExpr& s) { return sigma * s - eps * forms::laplacian(s); };
    (void)systems::installFormulation(
        sys, "dissipation", {m->u, m->z},
        (eps * forms::inner(forms::grad(u), forms::grad(v)) + sigma * u * v).dx() + (beta * z * w).dx() +
            (symmetric_strong(u) * w).dx() + (z * symmetric_strong(v)).dx(),
        install);
    (void)systems::installFormulation(sys, "load", {m->u, m->z}, (f * v).dx() + (f * w).dx(), install);
    m->terms = analysis::installTermOperators(sys, "term", {m->u, m->z}, terms);

    systems::SetupInputs inputs;
    inputs.topology_override = m->mesh->topology();
    sys.setup({}, inputs);
    m->n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    if (!o.natural_flux) {
        const auto coords = sub::lagrangeDofCoordinates(sys, m->u, *m->mesh);
        const auto offset = static_cast<std::size_t>(sys.fieldDofOffset(m->u));
        std::vector<GlobalIndex> boundary;
        for (std::size_t i = 0; i < coords.size(); ++i) {
            const auto& p = coords[i];
            const auto on = [](Real s) { return std::abs(s) < 1e-12 || std::abs(s - 1.0) < 1e-12; };
            if (on(p[0]) || on(p[1])) {
                boundary.push_back(static_cast<GlobalIndex>(offset + i));
                m->dirichlet.push_back(offset + i);
            }
        }
        sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::move(boundary), 0.0));
        sys.setup({}, inputs);
    }
    return m;
}

analysis::ExactDiscreteTrajectory trajectory(const AdrModel& m, const SpaceTimeSolution& exact)
{
    const auto coords = sub::lagrangeDofCoordinates(*m.sys, m.u, *m.mesh);
    const auto offset = static_cast<std::size_t>(m.sys->fieldDofOffset(m.u));
    const auto n = m.n;
    analysis::ExactDiscreteTrajectory out;
    out.state = [coords, offset, n, exact](double t, std::span<Real> dofs) {
        std::fill(dofs.begin(), dofs.end(), 0.0);   // z = 0
        for (std::size_t i = 0; i < coords.size(); ++i) {
            dofs[offset + i] = exact.value(coords[i][0], coords[i][1], static_cast<Real>(t));
        }
        (void)n;
    };
    out.rate = [coords, offset, exact](double, std::span<Real> dofs) {
        std::fill(dofs.begin(), dofs.end(), 0.0);
        for (std::size_t i = 0; i < coords.size(); ++i) {
            dofs[offset + i] = exact.rate(coords[i][0], coords[i][1]);
        }
    };
    return out;
}

TimeLoopOptions loopOptions(SchemeKind scheme, double dt)
{
    TimeLoopOptions o;
    o.scheme = scheme;
    o.dt = dt;
    o.generalized_alpha_rho_inf = 0.5;
    return o;
}

analysis::RowConsistencyReport checkRows(AdrModel& m, const SpaceTimeSolution& exact, SchemeKind scheme)
{
    constexpr double k = 0.125;
    const auto step = stepIntegrationForStep(loopOptions(scheme, k), 1, k, k);
    systems::TransientSystem transient(*m.sys, step.integrator);
    analysis::ConsistencyStep s;
    s.step_start_time = 0.35;
    s.step = k;
    s.previous_steps = {k, k};
    s.stage_map = step.stage_map;
    analysis::RowConsistencyOptions options;
    options.residual_operator = "op";
    options.term_operators = m.terms;
    return analysis::checkRowConsistency(transient, trajectory(m, exact), s, options);
}

void printRows(const char* label, const analysis::RowConsistencyReport& r)
{
    for (const auto& f : r.fields) {
        std::printf("[rows] %s field %s rows=%lld checked=%lld max|r|/s=%.3e (row %lld r=%.3e s=%.3e) term-sum=%.3e\n",
                    label, f.name.c_str(), static_cast<long long>(f.rows), static_cast<long long>(f.checked_rows),
                    f.max_scaled_residual, static_cast<long long>(f.worst_row), f.worst_residual, f.worst_scale,
                    r.term_sum_defect);
    }
}

// ---------------------------------------------------------------------------
// Energy runs
// ---------------------------------------------------------------------------

struct EnergyRun {
    analysis::EnergyStateSequence sequence;
    TimeLoopOptions options;
    bool success{false};
    std::string message;
    Real split_defect{0.0};   ///< max |r_v - (G, v)| / max |r_v|: the algebraic split at the endpoints
};

/// The cell-local block of the total mass, factored, and the endpoint rate
/// (0 on u, G on z) with M_S G = (F - K X) on the z rows: the instantaneous
/// balance of a compatible endpoint (any rate in the mass kernel would do).
struct EndpointRates {
    const AdrModel& m;
    std::vector<std::size_t> zdofs;
    std::vector<Real> mass;
    math::DenseLUSolver lu;

    explicit EndpointRates(const AdrModel& model, const std::vector<Real>& total_mass)
        : m(model), zdofs(sub::fieldDofs(*model.sys, model.z)), mass(total_mass),
          lu(math::factor_dense_matrix(sub::submatrix(total_mass, model.n, zdofs, zdofs), zdofs.size(),
                                       "subscale mass"))
    {
    }

    std::vector<Real> rate(double time, const std::vector<Real>& state, Real* split_defect) const
    {
        const auto r = sub::steadyResidual(*m.sys, "spatial", state, time);
        std::vector<Real> G(zdofs.size());
        for (std::size_t i = 0; i < zdofs.size(); ++i) G[i] = -r[zdofs[i]];
        lu.solve_in_place(G);
        std::vector<Real> g(m.n, 0.0);
        for (std::size_t i = 0; i < zdofs.size(); ++i) g[zdofs[i]] = G[i];
        if (split_defect != nullptr) {
            // u rows: -r_v must equal (G, v) = (M g)_v on the free u rows.
            Real worst = 0.0, scale = 0.0;
            const auto udofs = sub::fieldDofs(*m.sys, m.u);
            for (const auto i : udofs) {
                if (std::find(m.dirichlet.begin(), m.dirichlet.end(), i) != m.dirichlet.end()) continue;
                Real mg = 0.0;
                for (std::size_t j = 0; j < m.n; ++j) mg += mass[i * m.n + j] * g[j];
                worst = std::max(worst, std::abs(-r[i] - mg));
                scale = std::max(scale, std::abs(r[i]));
            }
            *split_defect = std::max(*split_defect, scale > 0.0 ? worst / scale : worst);
        }
        return g;
    }
};

EnergyRun runEnergy(AdrModel& m, SchemeKind scheme, double dt, int steps, const EndpointRates& rates)
{
    auto& sys = *m.sys;
    const auto n = m.n;
    auto factory = createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    const bool carried = scheme == SchemeKind::GeneralizedAlpha;
    // Compatible start: zero state, load zero at t = 0, zero rates.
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
    run.options.newton.max_iterations = 4;
    run.options.newton.min_iterations = 1;
    run.options.newton.abs_tolerance = 1e-15;
    run.options.newton.rel_tolerance = 1e-14;

    TimeLoopCallbacks callbacks;
    callbacks.on_step_accepted = [&](TimeHistory& h) {
        const auto s = h.uPrevSpan();
        run.sequence.states.emplace_back(s.begin(), s.end());
        if (carried) {
            const auto g = h.uDotSpan();
            run.sequence.rates.emplace_back(g.begin(), g.end());
        }
    };
    systems::TransientSystem transient(sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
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
            run.sequence.rates.push_back(rates.rate(dt * static_cast<double>(j), run.sequence.states[j],
                                                    &run.split_defect));
        }
    }
    return run;
}

struct EnergyEvaluation {
    analysis::EnergyIdentityReport report;
    Real min_dissipation_eigenvalue{0.0};
    Real max_dissipation_eigenvalue{0.0};
};

/// The expected work minus dissipation, F(t).X - X^T D X, from the builder-independent operators.
struct ExpectedWork {
    const AdrModel& m;
    std::vector<Real> D;

    Real operator()(double time, std::span<const Real> x) const
    {
        const auto F = sub::steadyResidual(*m.sys, "load", std::vector<Real>(m.n, 0.0), time);
        long double w = 0.0L;
        for (std::size_t i = 0; i < m.n; ++i) {
            long double dx = 0.0L;
            for (std::size_t j = 0; j < m.n; ++j) dx += static_cast<long double>(D[i * m.n + j]) * x[j];
            w += (static_cast<long double>(F[i]) - dx) * x[i];
        }
        return static_cast<Real>(w);
    }
};

EnergyEvaluation evaluateEnergy(const AdrModel& m, const EnergyRun& run, const std::vector<Real>& total_mass)
{
    EnergyEvaluation out;
    const std::vector<Real> zero(m.n, 0.0);
    const ExpectedWork work{m, sub::steadyJacobian(*m.sys, "dissipation", zero)};
    const auto mass = analysis::denseSymmetricOperator(total_mass, m.n);
    const double dt = run.options.dt;
    const int steps = static_cast<int>(run.sequence.states.size()) - 1;
    for (int step = 0; step < steps; ++step) {
        const auto law = energyLawForStep(run.options, step, dt, dt);
        Real magnitude = 0.0;
        const Real rhs = analysis::stageWork(
            law, run.sequence, step, dt * step, [&](double t, std::span<const Real> x) { return work(t, x); },
            &magnitude);
        analysis::appendEnergyIdentityStep(
            out.report, analysis::evaluateEnergyIdentity(law, run.sequence, step, mass, rhs, magnitude));
    }
    // D on the free DOFs is positive semidefinite.
    std::vector<std::size_t> free;
    for (std::size_t i = 0; i < m.n; ++i) {
        if (std::find(m.dirichlet.begin(), m.dirichlet.end(), i) == m.dirichlet.end()) free.push_back(i);
    }
    auto Df = sub::submatrix(work.D, m.n, free, free);
    for (std::size_t i = 0; i < free.size(); ++i)
        for (std::size_t j = 0; j < i; ++j) {
            const Real s = 0.5 * (Df[i * free.size() + j] + Df[j * free.size() + i]);
            Df[i * free.size() + j] = Df[j * free.size() + i] = s;
        }
    const auto eig = math::dense_symmetric_eigendecomposition(Df, free.size(), "expected dissipation");
    out.min_dissipation_eigenvalue = eig.eigenvalues.front();
    out.max_dissipation_eigenvalue = eig.eigenvalues.back();
    return out;
}

void printEnergy(const char* label, const EnergyRun& run, const EnergyEvaluation& e)
{
    for (const auto& s : e.report.steps) {
        std::printf("[energy] %s step %d E_n=%.6e E_n+1=%.6e D_alg=%.3e lhs=%.6e rhs=%.6e identity=%.2e balance=%.2e\n",
                    label, s.step, s.energy_before, s.energy_after, s.algorithmic_remainder, s.left_side,
                    s.right_side.value_or(0.0), s.identity_defect, s.balance_defect.value_or(-1.0));
    }
    std::printf("[energy] %s max identity=%.2e max balance=%.2e split=%.2e dissipation eig [%.3e, %.3e]\n", label,
                e.report.max_identity_defect, e.report.max_balance_defect.value_or(-1.0), run.split_defect,
                e.min_dissipation_eigenvalue, e.max_dissipation_eigenvalue);
}

// ---------------------------------------------------------------------------
// Small steps at fixed h: a boundary layer on a strip
// ---------------------------------------------------------------------------

enum class Closure { Dynamic, QuasiStaticWithStep, QuasiStatic, Galerkin };

const char* closureName(Closure c)
{
    switch (c) {
        case Closure::Dynamic: return "dynamic subscale";
        case Closure::QuasiStaticWithStep: return "quasi-static, tau with 2/dt";
        case Closure::QuasiStatic: return "quasi-static, tau without dt";
        case Closure::Galerkin: return "Galerkin";
    }
    return "?";
}

constexpr int kStripCells = 32;
constexpr Real kLayerDiffusion = 1e-3;

/// s(x) with -eps s'' + s' = 1, s(0) = s(1) = 0 (exp(-1/eps) underflows).
Real layer(Real x) { return x - std::exp((x - 1.0) / kLayerDiffusion); }

struct StripRun {
    bool success{false};
    std::string message;
    Real error{0.0};   ///< max nodal |u_h - u(T)| at x <= 1 - 2h over max |u(T)|
    int steps{0};
};

StripRun runStrip(Closure closure, double dt, double t_end)
{
    StripRun out;
    const Real h = 1.0 / kStripCells;
    std::vector<sub::Point> vertices;
    std::vector<std::vector<GlobalIndex>> cells;
    std::vector<std::vector<sub::Point>> coords;
    for (int j = 0; j <= 1; ++j)
        for (int i = 0; i <= kStripCells; ++i) vertices.push_back({i * h, j * h, 0.0});
    const auto vid = [](int i, int j) { return static_cast<GlobalIndex>(i + (kStripCells + 1) * j); };
    for (int i = 0; i < kStripCells; ++i) {
        cells.push_back({vid(i, 0), vid(i + 1, 0), vid(i + 1, 1), vid(i, 1)});
        coords.push_back({vertices[static_cast<std::size_t>(vid(i, 0))], vertices[static_cast<std::size_t>(vid(i + 1, 0))],
                          vertices[static_cast<std::size_t>(vid(i + 1, 1))], vertices[static_cast<std::size_t>(vid(i, 1))]});
    }
    auto mesh = std::make_shared<sub::CellListMesh>(ElementType::Quad4, 2, vertices, cells, coords);
    systems::FESystem sys(mesh);
    systems::FieldBinding fields(sys, "dynamic subscale strip test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, ElementType::Quad4, 1, 1));
    const auto& u = U.state;
    const auto& v = U.test;
    std::optional<systems::BoundUnknown> Z;
    if (closure == Closure::Dynamic) {
        Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, ElementType::Quad4, 1, 1));
    }

    const auto a = forms::as_vector({c(1.0), c(0.0)});
    const auto eps = c(kLayerDiffusion);
    const auto x0 = forms::component(forms::x(), 0);
    const auto s = x0 - forms::exp((x0 - c(1.0)) / eps);
    // f = dt(u) + a.grad(u) - eps lap(u) for u = g(t) s(x), g = 4 t (1 - t).
    const auto t = forms::t();
    const auto f = (c(4.0) - c(8.0) * t) * s + c(4.0) * t * (c(1.0) - t);
    const Real beta_s = 4.0 * kLayerDiffusion / (h * h) + 2.0 / h;
    // The rate acts on the total u + z under the dynamic closure.
    FormExpr residual = (forms::dt(Z ? u + Z->state : u) * v).dx() + (forms::inner(a, forms::grad(u)) * v).dx() +
                        (eps * forms::inner(forms::grad(u), forms::grad(v))).dx() - (f * v).dx();
    const auto spatial_residual = forms::inner(a, forms::grad(u)) - eps * forms::laplacian(u) - f;
    const auto adjoint = -forms::inner(a, forms::grad(v)) - eps * forms::laplacian(v);
    std::vector<FieldId> install_fields{U.id};
    if (Z) {
        install_fields.push_back(Z->id);
        forms::DynamicSubscaleInput in;
        in.resolved = u;
        in.resolved_test = v;
        in.subscale = Z->state;
        in.subscale_test = Z->test;
        in.spatial_residual = spatial_residual;
        in.adjoint = {adjoint};
        in.damping = c(beta_s);
        residual = residual + forms::dynamicSubscaleForms(in).residual();
    } else if (closure != Closure::Galerkin) {
        // u' = -tau R(u), the coarse correction (u', L* v); the rate term its own integral.
        const auto dts = forms::deltat();
        const Real diffusive = 4.0 * kLayerDiffusion / (h * h);
        const Real advective = 2.0 / h;
        const auto tau = closure == Closure::QuasiStatic
                             ? c(1.0 / beta_s)
                             : c(1.0) / forms::sqrt(c(4.0) / (dts * dts) +
                                                    c(diffusive * diffusive + advective * advective));
        residual = residual - (tau * forms::dt(u) * adjoint).dx() - (tau * spatial_residual * adjoint).dx();
    }
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", install_fields, residual, install);
    systems::SetupInputs inputs;
    inputs.topology_override = mesh->topology();
    sys.setup({}, inputs);
    const auto ucoords = sub::lagrangeDofCoordinates(sys, U.id, *mesh);
    const auto offset = static_cast<std::size_t>(sys.fieldDofOffset(U.id));
    std::vector<GlobalIndex> ends;
    for (std::size_t i = 0; i < ucoords.size(); ++i) {
        if (ucoords[i][0] < 1e-12 || ucoords[i][0] > 1.0 - 1e-12) ends.push_back(static_cast<GlobalIndex>(offset + i));
    }
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::move(ends), 0.0));
    sys.setup({}, inputs);

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    auto factory = createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    auto history = TimeHistory::allocate(*factory, static_cast<GlobalIndex>(n), 2);
    const std::vector<Real> zero(n, 0.0);
    setVectorByDof(history.uPrev(), zero);
    setVectorByDof(history.uPrev2(), zero);
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);
    TimeLoopOptions o;
    o.t0 = 0.0;
    o.t_end = t_end;
    o.dt = dt;
    o.max_steps = static_cast<int>(std::lround(t_end / dt)) + 2;
    o.scheme = SchemeKind::BDF2;
    o.newton.residual_op = "op";
    o.newton.jacobian_op = "op";
    o.newton.max_iterations = 4;
    o.newton.min_iterations = 1;
    o.newton.abs_tolerance = 0.0;
    o.newton.rel_tolerance = 1e-12;
    TimeLoopCallbacks callbacks;
    callbacks.on_step_accepted = [&](TimeHistory&) { ++out.steps; };
    systems::TransientSystem transient(sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    TimeLoop loop(o);
    try {
        const auto report = loop.run(transient, *factory, *linear, history, callbacks);
        out.success = report.success;
        out.message = report.message;
    } catch (const std::exception& e) {
        out.message = e.what();
    }
    const auto state = history.uSpan();
    const Real g = 4.0 * t_end * (1.0 - t_end);
    Real worst = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < ucoords.size(); ++i) {
        const Real exact = g * layer(ucoords[i][0]);
        scale = std::max(scale, std::abs(exact));
        if (ucoords[i][0] <= 1.0 - 2.0 * h + 1e-12) worst = std::max(worst, std::abs(state[offset + i] - exact));
    }
    out.error = worst / scale;
    return out;
}

} // namespace

// ---------------------------------------------------------------------------

TEST(DynamicSubscaleForms, EveryRateTermIsItsOwnIntegralAndTheSignsFollowTheConvention)
{
    const auto s = symbols();
    const auto in = constrainedInput(s);
    const auto out = forms::dynamicSubscaleForms(in);
    const auto& rho = in.rate_weight;

    // The expected trees, spelled out.  The subscale row's rate is the rate of
    // the total, built as the rates of the two fields.
    ASSERT_EQ(out.coarse_correction.size(), 2u);
    EXPECT_EQ(out.coarse_correction[0].toString(), forms::inner(s.z, in.adjoint[0]).dx().toString());
    EXPECT_EQ(out.coarse_correction[1].toString(), forms::inner(s.z, in.adjoint[1]).dx().toString());
    EXPECT_EQ(out.subscale_rate.toString(), forms::inner(rho * forms::dt(s.u + s.z), s.w).dx().toString());
    EXPECT_EQ(out.subscale_rate.toString(),
              forms::inner(rho * (forms::dt(s.u) + forms::dt(s.z)), s.w).dx().toString());
    EXPECT_EQ(out.subscale_residual.toString(), forms::inner(in.spatial_residual, s.w).dx().toString());
    EXPECT_EQ(out.subscale_damping.toString(), forms::inner(in.damping * s.z, s.w).dx().toString());

    // terms(): every contribution, one integral each; only the subscale rate
    // holds dt() (the coarse rate (rho dt(u + z), v) is the formulation's).
    const auto terms = out.terms();
    ASSERT_EQ(terms.size(), 5u);
    int rate_terms = 0;
    for (const auto& t : terms) {
        ASSERT_TRUE(t.isValid());
        EXPECT_EQ(t.node()->type(), forms::FormExprType::CellIntegral) << t.toString();
        if (holdsTimeDerivative(*t.node())) ++rate_terms;
        std::printf("[structure] %s\n", t.toString().c_str());
    }
    EXPECT_EQ(rate_terms, 1);
    EXPECT_TRUE(holdsTimeDerivative(*out.subscale_rate.node()));
    for (const auto* t : {&out.subscale_residual, &out.subscale_damping, &out.coarse_correction[0],
                          &out.coarse_correction[1]}) {
        EXPECT_FALSE(holdsTimeDerivative(*t->node()));
    }

    // Without a rate weight the derivative stands alone.
    auto unit = in;
    unit.rate_weight = FormExpr{};
    const auto plain = forms::dynamicSubscaleForms(unit);
    EXPECT_EQ(plain.subscale_rate.toString(), forms::inner(forms::dt(s.u + s.z), s.w).dx().toString());
}

TEST(DynamicSubscaleForms, MalformedInputsAreRefusedNamingTheInput)
{
    const auto s = symbols();
    const auto base = constrainedInput(s);
    const auto expectRefusal = [&](const char* what, forms::DynamicSubscaleInput in, const std::string& needle) {
        const auto message = refusal([&] { return forms::dynamicSubscaleForms(in); });
        std::printf("[refusal] %s: %s\n", what, message.c_str());
        EXPECT_NE(message.find(needle), std::string::npos) << what << ": " << message;
    };
    {
        auto in = base;
        in.spatial_residual = in.spatial_residual + c(1.5) * forms::dt(s.u);
        expectRefusal("rate in R_s", in, "the spatial residual R_s holds dt()");
    }
    {
        auto in = base;
        in.spatial_residual = in.spatial_residual + s.w;
        expectRefusal("test function in R_s", in, "the spatial residual R_s holds a test function");
    }
    {
        auto in = base;
        in.spatial_residual = in.spatial_residual + s.z;
        expectRefusal("subscale in R_s", in, "the spatial residual R_s holds the subscale");
    }
    {
        auto in = base;
        in.damping = in.damping * forms::inner(s.v, s.v);
        expectRefusal("test function in beta", in, "the damping beta holds a test function");
    }
    {
        auto in = base;
        in.rate_weight = forms::component(forms::dt(s.u), 0);
        expectRefusal("rate in rho", in, "the rate weight holds dt()");
    }
    {
        auto in = base;
        in.adjoint = {-forms::div(c(2.0) * forms::symgrad(s.v)) - forms::grad(s.q)};
        expectRefusal("two coarse test fields in one entry", in, "exactly one coarse field");
    }
    {
        auto in = base;
        in.adjoint = {s.w};
        expectRefusal("subscale test in L*", in, "holds the subscale test function");
    }
    {
        auto in = base;
        in.adjoint = {s.v, c(2.0) * s.v};
        expectRefusal("repeated coarse field", in, "repeats coarse field");
    }
    {
        auto in = base;
        in.adjoint = {forms::inner(s.z, s.z) * s.v};
        expectRefusal("subscale in L*", in, "adjoint entry 0 holds the subscale");
    }
    {
        auto in = base;
        in.adjoint = {forms::dt(s.u) - forms::div(c(2.0) * forms::symgrad(s.v))};
        expectRefusal("rate in L*", in, "adjoint entry 0 holds dt()");
    }
    {
        auto in = base;
        in.adjoint = {};
        expectRefusal("no adjoint entry", in, "has no entry");
    }
    {
        auto in = base;
        in.subscale_test = s.v;
        expectRefusal("mismatched subscale test", in, "the subscale test function belongs to field 0");
    }
    {
        auto in = base;
        in.subscale = s.u;
        in.subscale_test = s.v;
        expectRefusal("subscale equal to the resolved field", in, "are the same field");
    }
    {
        auto in = base;
        in.resolved = s.u + s.z;
        expectRefusal("composite resolved field", in, "the resolved field must be a field-bound StateField");
    }
    {
        auto in = base;
        in.spatial_residual = forms::inner(in.spatial_residual, in.spatial_residual).dx();
        expectRefusal("integral in R_s", in, "holds an integral");
    }
}

TEST(DynamicSubscaleAdvectionDiffusion, ExactSolutionWithZeroSubscaleSatisfiesEveryRow)
{
    struct Case {
        const char* label;
        int order;
        Real warp;
        SpaceTimeSolution exact;
    };
    SpaceTimeSolution quadratic;
    quadratic.A = {0.7, -1.1, 0.4, 0.6, -0.9, 0.35};
    quadratic.B = {0.3, 0.5, -0.8, -0.45, 0.25, 0.8};
    const std::vector<Case> cases{
        {"Q1 warped, affine u", 1, 0.06, SpaceTimeSolution{}},
        {"Q2, quadratic u", 2, 0.0, quadratic},
    };
    for (const auto& k : cases) {
        AdrOptions o;
        o.cells = 4;
        o.order = k.order;
        o.warp = k.warp;
        o.exact = k.exact;
        auto m = buildAdr(o);
        for (const auto scheme : {SchemeKind::BackwardEuler, SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
            const auto report = checkRows(*m, k.exact, scheme);
            const std::string label = std::string(k.label) + (scheme == SchemeKind::BackwardEuler ? " BDF1"
                                                               : scheme == SchemeKind::BDF2       ? " BDF2"
                                                                                                  : " GA(0.5)");
            printRows(label.c_str(), report);
            ASSERT_EQ(report.fields.size(), 2u);
            for (const auto& f : report.fields) {
                EXPECT_EQ(f.checked_rows, f.rows) << label;
                EXPECT_EQ(f.rows_without_scale, 0) << label;
                EXPECT_LE(f.max_scaled_residual, kRoundOff) << label << " field " << f.name;
            }
            EXPECT_LE(report.term_sum_defect, kRoundOff) << label;
            EXPECT_TRUE(report.consistent) << label;
        }
    }

    // Negative control: a subscale row without the resolved rate is driven by
    // the rate-free residual only and is not consistent for a moving solution.
    AdrOptions o;
    o.variant = AdrVariant::NoResolvedRateInSubscale;
    auto m = buildAdr(o);
    const auto report = checkRows(*m, o.exact, SchemeKind::BDF2);
    printRows("Q1 subscale row without the resolved rate BDF2", report);
    EXPECT_GE(report.max_scaled_residual, 1e-3);
    EXPECT_FALSE(report.consistent);
}

TEST(DynamicSubscaleAdvectionDiffusion, EnergyLawHoldsWithTheBuilderSignsOnEveryIntegrator)
{
    AdrOptions o;
    o.cells = 4;
    o.warp = 0.06;
    o.manufactured = false;
    o.natural_flux = false;
    auto m = buildAdr(o);
    const std::vector<Real> zero(m->n, 0.0);
    const auto total_mass = sub::steadyJacobian(*m->sys, "mass", zero);
    const EndpointRates rates(*m, total_mass);

    struct Case {
        SchemeKind scheme;
        double dt;
        const char* label;
    };
    for (const auto& k : std::vector<Case>{{SchemeKind::BDF2, 0.05, "BDF2+CN dt=0.05"},
                                           {SchemeKind::BDF2, 1e-4, "BDF2+CN dt=1e-4"},
                                           {SchemeKind::GeneralizedAlpha, 0.05, "GA(0.5) dt=0.05"},
                                           {SchemeKind::GeneralizedAlpha, 1e-4, "GA(0.5) dt=1e-4"},
                                           {SchemeKind::BackwardEuler, 0.05, "BDF1 dt=0.05"}}) {
        const auto run = runEnergy(*m, k.scheme, k.dt, 8, rates);
        ASSERT_TRUE(run.success) << k.label << ": " << run.message;
        const auto e = evaluateEnergy(*m, run, total_mass);
        printEnergy(k.label, run, e);
        EXPECT_LE(e.report.max_identity_defect, 1e-12) << k.label;
        ASSERT_TRUE(e.report.max_balance_defect.has_value());
        EXPECT_LE(*e.report.max_balance_defect, 1e-12) << k.label;
        EXPECT_GE(e.min_dissipation_eigenvalue, -1e-12 * e.max_dissipation_eigenvalue) << k.label;
        EXPECT_LE(run.split_defect, 1e-10) << k.label;
        // The energy actually changes (the identity is not vacuous).
        EXPECT_GT(e.report.steps.back().energy_after, 0.0) << k.label;
    }

    // Negative control: the builder given -L* (coarse correction with the
    // wrong sign) leaves the advective cross terms: the expected law fails.
    o.variant = AdrVariant::AdjointNegated;
    auto wrong = buildAdr(o);
    const auto wrong_mass = sub::steadyJacobian(*wrong->sys, "mass", zero);
    const EndpointRates wrong_rates(*wrong, wrong_mass);
    const auto run = runEnergy(*wrong, SchemeKind::BDF2, 0.05, 8, wrong_rates);
    ASSERT_TRUE(run.success) << run.message;
    const auto e = evaluateEnergy(*wrong, run, wrong_mass);
    printEnergy("BDF2 with -L*", run, e);
    ASSERT_TRUE(e.report.max_balance_defect.has_value());
    EXPECT_GE(*e.report.max_balance_defect, 1e-3);
}

TEST(DynamicSubscaleAdvectionDiffusion, RatesWrittenPerFieldRunAsTheRateOfTheTotal)
{
    // The formulation and the builder write each row's rate once, on the
    // total: (dt(u + z), v) and (dt(u + z), w), built as (dt(u) + dt(z), .),
    // one integral holding the rates of two fields.  Written per field instead,
    // each rate its own integral on one field, the rows are the same, so every
    // integrator must run them the same, including the Crank-Nicolson start of
    // BDF2, which weights each integral by whether it holds dt().
    AdrOptions o;
    o.cells = 4;
    o.warp = 0.06;
    o.manufactured = false;
    o.natural_flux = false;
    auto builder = buildAdr(o);
    o.variant = AdrVariant::PerFieldRates;
    auto per_field = buildAdr(o);
    ASSERT_EQ(builder->n, per_field->n);

    int kernels = 0;
    const auto interpreted = sub::interpretedCellTerms(*builder->sys, "op", &kernels);
    EXPECT_GT(kernels, 0);
    EXPECT_TRUE(interpreted.empty()) << interpreted;

    const std::vector<Real> zero(builder->n, 0.0);
    const auto builder_mass = sub::steadyJacobian(*builder->sys, "mass", zero);
    const auto per_field_mass = sub::steadyJacobian(*per_field->sys, "mass", zero);
    const EndpointRates builder_rates(*builder, builder_mass);
    const EndpointRates per_field_rates(*per_field, per_field_mass);

    struct Case {
        SchemeKind scheme;
        double dt;
        const char* label;
    };
    const auto largest_difference = [](const std::vector<std::vector<Real>>& a,
                                       const std::vector<std::vector<Real>>& b, Real* scale) {
        Real worst = 0.0;
        for (std::size_t j = 0; j < a.size(); ++j) {
            for (std::size_t i = 0; i < a[j].size(); ++i) {
                worst = std::max(worst, std::abs(a[j][i] - b[j][i]));
                *scale = std::max(*scale, std::abs(a[j][i]));
            }
        }
        return worst;
    };
    for (const auto& k : std::vector<Case>{{SchemeKind::BDF2, 0.05, "BDF2+CN dt=0.05"},
                                           {SchemeKind::BDF2, 1e-4, "BDF2+CN dt=1e-4"},
                                           {SchemeKind::GeneralizedAlpha, 0.05, "GA(0.5) dt=0.05"},
                                           {SchemeKind::BackwardEuler, 0.05, "BDF1 dt=0.05"}}) {
        const auto a = runEnergy(*builder, k.scheme, k.dt, 8, builder_rates);
        const auto b = runEnergy(*per_field, k.scheme, k.dt, 8, per_field_rates);
        ASSERT_TRUE(a.success) << k.label << ": " << a.message;
        ASSERT_TRUE(b.success) << k.label << ": " << b.message;
        ASSERT_EQ(a.sequence.states.size(), b.sequence.states.size()) << k.label;
        ASSERT_EQ(a.sequence.rates.size(), b.sequence.rates.size()) << k.label;
        Real state_scale = 0.0, rate_scale = 0.0;
        const auto state_difference = largest_difference(a.sequence.states, b.sequence.states, &state_scale);
        const auto rate_difference = largest_difference(a.sequence.rates, b.sequence.rates, &rate_scale);
        std::printf("[per-field rates] %-16s states %.3e of %.3e, rates %.3e of %.3e\n", k.label,
                    static_cast<double>(state_difference), static_cast<double>(state_scale),
                    static_cast<double>(rate_difference), static_cast<double>(rate_scale));
        EXPECT_GT(state_scale, 0.0) << k.label;
        EXPECT_LE(state_difference, 1e-12 * state_scale) << k.label;
        EXPECT_LE(rate_difference, 1e-12 * rate_scale) << k.label;
    }
}

TEST(DynamicSubscaleAdvectionDiffusion, ClosureKernelsRunCompiled)
{
    for (const int order : {1, 2}) {
        AdrOptions o;
        o.order = order;
        auto m = buildAdr(o);
        int kernels = 0;
        const auto interpreted = sub::interpretedCellTerms(*m->sys, "op", &kernels);
        std::printf("[compiled] ADR Q%d op: %d cell kernels checked, interpreted: '%s'\n", order, kernels,
                    interpreted.c_str());
        EXPECT_GT(kernels, 0);
        EXPECT_TRUE(interpreted.empty()) << interpreted;
    }
}

} // namespace svmp::FE::timestepping::test

namespace svmp::FE::timestepping::test {

TEST(DynamicSubscaleAdvectionDiffusion, SmallStepsKeepTheStabilizationOfTheDynamicSubscale)
{
    constexpr double kEnd = 0.25;
    const std::vector<double> steps{0.125, 1e-2, 1e-3, 1e-4};
    std::map<Closure, std::vector<Real>> error;
    for (const auto closure : {Closure::Dynamic, Closure::QuasiStaticWithStep, Closure::QuasiStatic, Closure::Galerkin}) {
        for (const double dt : steps) {
            const auto run = runStrip(closure, dt, kEnd);
            ASSERT_TRUE(run.success) << closureName(closure) << " dt=" << dt << ": " << run.message;
            ASSERT_EQ(run.steps, static_cast<int>(std::lround(kEnd / dt)));
            error[closure].push_back(run.error);
            std::printf("[small-dt] %-30s dt=%.3g steps=%d nodal error (x <= 1 - 2h) / max|u| = %.6e\n",
                        closureName(closure), dt, run.steps, run.error);
        }
    }
    const auto& D = error[Closure::Dynamic];
    const auto& Qt = error[Closure::QuasiStaticWithStep];
    // The step in tau fades the quasi-static stabilization as dt -> 0 ...
    EXPECT_GE(Qt[3], 3.0 * Qt[1]);
    // ... the dynamic subscale keeps it: no change between the two smallest steps,
    EXPECT_LE(std::abs(D[3] - D[2]), 0.1 * D[2]);
    // and it stays well below the faded quasi-static closure.
    EXPECT_LE(D[3], 0.3 * Qt[3]);
}

} // namespace svmp::FE::timestepping::test
