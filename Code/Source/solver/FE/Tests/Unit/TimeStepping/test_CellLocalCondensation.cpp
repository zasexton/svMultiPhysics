/* Copyright (c) Stanford University, The Regents of the University of
 * California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// Static condensation of cell-local fields (Systems/CellLocalCondensation.h)
// on the transient constrained-field (saddle-point) model of the dynamic
// subscale closure: a vector field u (rate weight rho, symmetric-gradient
// operator, a bounded reaction kappa u / (1 + |u|^2) or kappa u /
// sqrt(1 + |u|^2) that makes the problem nonlinear and lets full Newton steps
// overshoot), a scalar multiplier p with div(u) = 0, and a vector cell-local
// subscale z (the vector L2 copy of u's space, no face terms) built by
// Forms/DynamicSubscale.h.
//
//  - the condensed Newton path equals the monolithic path: every residual the
//    solver assembles (line-search trials included), every iterate, the stage
//    vectors, the accepted endpoints and carried rates, the Newton iteration
//    counts and the line-search and step decisions, with nonzero subscale
//    history, a rejected line-search candidate, a rejected step and an
//    in-memory restart, for BDF2 (trapezoidal start, whose old spatial residual
//    enters the solve as a residual addition) and generalized-alpha;
//  - the condensed tangent is the derivative of the reduced residual
//    r_x(x, z(x)), z(x) solving the cell-local rows;
//  - the digits of the condensed correction at tiny steps against the
//    total-variable reference (U = u + z the differential field);
//  - the nonzeros and assembly time of the condensed and monolithic matrices;
//  - the refusals of fields that are not cell-local;
//  - the compiled Jacobian of the model (both reactions, per-block and fused
//    compiled dispatch) against the interpreted one and the central difference.

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Constraints/DirichletBC.h"
#include "Forms/DynamicSubscale.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/CellLocalCondensation.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/DynamicSubscaleTestSupport.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace svmp::FE::timestepping::test {

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace sub = svmp::FE::timestepping::test::subscale;

using forms::FormExpr;
using Vec = std::vector<Real>;

FormExpr c(Real v) { return FormExpr::constant(v); }

enum class Unknowns {
    Split,          ///< (u, p, z): the closure's own unknowns
    TotalVariable,  ///< (u, p, U), z = U - u: the total U is the differential field
};

struct ModelOptions {
    Unknowns unknowns{Unknowns::Split};
    bool condensed{false};
    Real rho{1.0};
    Real mu{1.0};
    Real c_nu{32.0};
    Real kappa{0.0};      ///< bounded reaction kappa u / (1 + |u|^2) (nonlinear when nonzero)
    Real load{1.0};       ///< amplitude of the load
    bool face_term{false};    ///< add an interior-facet term on the cell-local field (not cell-local then)
    bool constrain_subscale{false}; ///< a constraint on one cell-local DOF
    std::vector<int> condense_fields{}; ///< 0 = u, 1 = p, 2 = z (default: z)
    bool root_reaction{false}; ///< the reaction kappa u / sqrt(1 + |u|^2) instead of kappa u / (1 + |u|^2)
    bool jit{true};            ///< compiled kernels (false: the interpreter)
    int assembly_threads{1};   ///< AssemblyOptions::num_threads of the setup
    bool interface_term{false}; ///< add a single-sided interface term on the retained field u
};

struct Model {
    std::shared_ptr<sub::CellListMesh> mesh;
    std::unique_ptr<systems::FESystem> sys;
    int dim{2};
    FieldId u{INVALID_FIELD_ID};
    FieldId p{INVALID_FIELD_ID};
    FieldId z{INVALID_FIELD_ID};   ///< z (Split) or U (TotalVariable)
    std::size_t n{0};
    std::vector<GlobalIndex> dirichlet;
};

/// The load: zero at t = 0, not a gradient.
FormExpr load(int dim, Real amplitude)
{
    const auto x = forms::component(forms::x(), 0);
    const auto y = forms::component(forms::x(), 1);
    const auto t = forms::t();
    const auto a = c(amplitude);
    if (dim == 2) return forms::as_vector({a * t * (c(1.0) + y * y), a * t * x * (c(1.0) - x)});
    const auto zc = forms::component(forms::x(), 2);
    return forms::as_vector({a * t * (c(1.0) + y * zc), a * t * x * x, a * t * (y - x * zc)});
}

/// Global DOFs of the primal field at boundary vertices (linear Lagrange,
/// component-blocked cell DOFs).
std::vector<GlobalIndex> primalBoundaryDofs(const systems::FESystem& sys, const sub::CellListMesh& mesh, FieldId u,
                                            int dim)
{
    const auto& handler = sys.fieldDofHandler(u);
    const auto offset = sys.fieldDofOffset(u);
    std::vector<GlobalIndex> out;
    for (GlobalIndex cell = 0; cell < mesh.numCells(); ++cell) {
        const auto& corners = mesh.cells()[static_cast<std::size_t>(cell)];
        const auto dofs = handler.getDofMap().getCellDofs(cell);
        for (std::size_t comp = 0; comp < static_cast<std::size_t>(dim); ++comp) {
            for (std::size_t a = 0; a < corners.size(); ++a) {
                if (mesh.isBoundaryVertex(corners[a])) {
                    out.push_back(offset + dofs[comp * corners.size() + a]);
                }
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/// Initial data: u = a (sin(pi x) sin(pi y), sin(2 pi x) sin(pi y)) at the
/// primal nodes (zero on the boundary), every other DOF zero.
Vec initialState(const Model& m, Real amplitude)
{
    Vec x0(m.n, 0.0);
    if (amplitude == 0.0) return x0;
    const auto& handler = m.sys->fieldDofHandler(m.u);
    const auto offset = static_cast<std::size_t>(m.sys->fieldDofOffset(m.u));
    std::vector<sub::Point> coords;
    constexpr double pi = 3.14159265358979323846;
    for (GlobalIndex cell = 0; cell < m.mesh->numCells(); ++cell) {
        const auto& corners = m.mesh->cells()[static_cast<std::size_t>(cell)];
        m.mesh->getCellCoordinates(cell, coords);
        const auto dofs = handler.getDofMap().getCellDofs(cell);
        for (std::size_t a = 0; a < corners.size(); ++a) {
            const double x = coords[a][0];
            const double y = coords[a][1];
            const double s = m.mesh->isBoundaryVertex(corners[a]) ? 0.0 : amplitude;
            x0[offset + static_cast<std::size_t>(dofs[a])] = s * std::sin(pi * x) * std::sin(pi * y);
            x0[offset + static_cast<std::size_t>(dofs[corners.size() + a])] = s * std::sin(2.0 * pi * x) * std::sin(pi * y);
        }
    }
    return x0;
}

std::unique_ptr<Model> build(std::shared_ptr<sub::CellListMesh> mesh, const ModelOptions& o)
{
    auto m = std::make_unique<Model>();
    m->mesh = std::move(mesh);
    m->dim = m->mesh->dimension();
    const auto type = m->mesh->type();
    m->sys = std::make_unique<systems::FESystem>(m->mesh);
    auto& sys = *m->sys;
    systems::FieldBinding fields(sys, "cell-local condensation test");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, type, 1, m->dim));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, type, 1, 1));
    const auto Z = fields.unknown(o.unknowns == Unknowns::Split ? "z" : "U_total",
                                  spaces::Space(spaces::SpaceType::L2, type, 1, m->dim));
    m->u = U.id;
    m->p = P.id;
    m->z = Z.id;
    const auto& u = U.state;
    const auto& v = U.test;
    const auto& p = P.state;
    const auto& q = P.test;
    const auto& w = Z.test;

    const auto rho = c(o.rho);
    const auto mu = c(o.mu);
    const auto f = load(m->dim, o.load);
    const auto symDiv = [&](const FormExpr& s) { return forms::div(c(2.0) * mu * forms::symgrad(s)); };
    const auto beta = c(o.c_nu) * mu / (forms::h() * forms::h());
    // A bounded reaction: full Newton steps from a state where it decreases
    // overshoot, so the line search rejects candidates.
    const auto reaction = o.root_reaction ? c(o.kappa) * u / forms::sqrt(c(1.0) + forms::inner(u, u))
                                          : c(o.kappa) * u / (c(1.0) + forms::inner(u, u));
    const FormExpr spatial_residual = -symDiv(u) + reaction + forms::grad(p) - rho * f;

    FormExpr galerkin_spatial = (c(2.0) * mu * forms::inner(forms::symgrad(u), forms::symgrad(v))).dx() +
                                forms::inner(reaction, v).dx() - (p * forms::div(v)).dx() +
                                (q * forms::div(u)).dx() - (rho * forms::inner(f, v)).dx();
    FormExpr residual;
    if (o.unknowns == Unknowns::Split) {
        forms::DynamicSubscaleInput in;
        in.resolved = u;
        in.resolved_test = v;
        in.subscale = Z.state;
        in.subscale_test = w;
        in.rate_weight = rho;
        in.spatial_residual = spatial_residual;
        in.adjoint = {-symDiv(v), -forms::grad(q)};
        in.damping = beta;
        // The coarse rate acts on the total u + z.
        residual = (rho * forms::inner(forms::dt(u + Z.state), v)).dx() + galerkin_spatial +
                   forms::dynamicSubscaleForms(in).residual();
    } else {
        // The same rows with z = U - u: every rate is the rate of U.
        const auto& Ut = Z.state;
        const auto zz = Ut - u;
        residual = (rho * forms::inner(forms::dt(Ut), v)).dx() + galerkin_spatial +
                   forms::inner(zz, -symDiv(v)).dx() + forms::inner(zz, -forms::grad(q)).dx() +
                   (rho * forms::inner(forms::dt(Ut), w)).dx() + forms::inner(spatial_residual, w).dx() +
                   (beta * forms::inner(zz, w)).dx();
    }

    if (o.face_term) {
        residual = residual + (c(1e-3) * forms::inner(forms::jump(Z.state), forms::jump(w))).dS();
    }

    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = o.jit;
    install.compiler_options.use_symbolic_tangent = true;
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", {m->u, m->p, m->z}, residual, install);
    if (o.interface_term) {
        // A single-sided interface term of u alone (its own install: no block
        // of the cell-local field).
        (void)systems::installFormulation(sys, "op", {m->u},
                                          (c(1e-3) * forms::inner(u.minus(), v.minus())).dI(91), install);
    }
    if (o.condensed) {
        std::vector<FieldId> condensed;
        for (const int f : o.condense_fields) condensed.push_back(f == 0 ? m->u : (f == 1 ? m->p : m->z));
        if (condensed.empty()) condensed.push_back(m->z);
        sys.condenseCellLocalFields("op", condensed);
    }
    systems::SetupInputs inputs;
    inputs.topology_override = m->mesh->topology();
    systems::SetupOptions setup;
    setup.assembly_options.num_threads = o.assembly_threads;
    sys.setup(setup, inputs);
    m->dirichlet = primalBoundaryDofs(sys, *m->mesh, m->u, m->dim);
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(m->dirichlet, 0.0));
    // The multiplier gauge: one multiplier DOF pinned (as a formulation's
    // reference value would), so every path solves the same unique system.
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(
        std::vector<GlobalIndex>{sys.fieldDofOffset(m->p)}, 0.0));
    if (o.constrain_subscale) {
        sys.addConstraint(std::make_unique<constraints::DirichletBC>(
            std::vector<GlobalIndex>{sys.fieldDofOffset(m->z)}, 0.0));
    }
    sys.setup(setup, inputs);
    m->n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    return m;
}

// ---------------------------------------------------------------------------
// Recording runs
// ---------------------------------------------------------------------------

struct Observation {
    std::string phase;
    int iteration{0};
    Vec residual;
    Vec state;
};

class RecordingObserver final : public NewtonObserver {
public:
    [[nodiscard]] std::string_view id() const override { return "condensation-recorder"; }
    void observe(NewtonObservation& o) override
    {
        const auto r = o.residual.localSpan();
        observations.push_back(Observation{.phase = o.phase != nullptr ? o.phase : "",
                                           .iteration = o.iteration,
                                           .residual = Vec(r.begin(), r.end()),
                                           .state = Vec(o.state.u.begin(), o.state.u.end())});
    }
    std::vector<Observation> observations{};
};

class RetrySameStep final : public StepController {
public:
    [[nodiscard]] int maxRetries() const noexcept override { return 2; }
    [[nodiscard]] StepDecision onAccepted(const StepAttemptInfo& info) override
    {
        return StepDecision{.accept = true, .retry = false, .next_dt = info.dt};
    }
    [[nodiscard]] StepDecision onRejected(const StepAttemptInfo& info, StepRejectReason) override
    {
        return StepDecision{.accept = false, .retry = true, .next_dt = info.dt};
    }
};

struct Checkpoint {
    std::vector<Vec> stored{};
    Vec u{};
    std::optional<Vec> u_dot{};
    double time{0.0};
    double dt{0.0};
    double dt_prev{0.0};
    Vec dt_history{};
    int step_index{0};
};

Vec copyOf(std::span<const Real> s) { return Vec(s.begin(), s.end()); }

Checkpoint capture(const TimeHistory& h)
{
    Checkpoint cp;
    for (int k = 1; k <= h.historyDepth(); ++k) cp.stored.push_back(copyOf(h.uPrevKSpan(k)));
    cp.u = copyOf(h.uSpan());
    if (h.hasUDotState()) cp.u_dot = copyOf(h.uDotSpan());
    cp.time = h.time();
    cp.dt = h.dt();
    cp.dt_prev = h.dtPrev();
    cp.dt_history.assign(h.dtHistory().begin(), h.dtHistory().end());
    cp.step_index = h.stepIndex();
    return cp;
}

TimeHistory restore(const Checkpoint& cp, const backends::BackendFactory& factory)
{
    auto h = TimeHistory::allocate(factory, static_cast<GlobalIndex>(cp.u.size()), static_cast<int>(cp.stored.size()),
                                   cp.u_dot.has_value());
    for (std::size_t k = 0; k < cp.stored.size(); ++k) setVectorByDof(h.uPrevK(static_cast<int>(k + 1u)), cp.stored[k]);
    setVectorByDof(h.u(), cp.u);
    if (cp.u_dot) setVectorByDof(h.uDot(), *cp.u_dot);
    h.setTime(cp.time);
    h.setDt(cp.dt);
    h.setPrevDt(cp.dt_prev);
    h.setDtHistory(cp.dt_history);
    h.setStepIndex(cp.step_index);
    return h;
}

struct RunControl {
    SchemeKind scheme{SchemeKind::BDF2};
    double dt{0.05};
    int steps{6};
    std::optional<int> reject_step{};      ///< reject the first attempt from this many accepted steps
    std::optional<int> checkpoint_at{};    ///< capture the history after this accepted step
    const Checkpoint* start_from{nullptr}; ///< restart from this checkpoint
    int max_newton{30};
    int min_newton{0};
    /// The direct solve's accepted relative residual (its own check).
    double linear_rel_tolerance{1e-14};
    Real initial_amplitude{0.0};          ///< initial data (initialState)
    double rel_tolerance{1e-12};
    double abs_tolerance{1e-13};
    bool line_search{true};
    bool pseudo_transient{false};  ///< Newton pseudo-transient continuation (on linear failure)
    bool ptc_forced{false};        ///< ... from the first iteration instead, with ptc_gamma_initial
    double ptc_gamma_initial{0.0};
    double ptc_gamma_growth{10.0};
    std::vector<int> fail_solves{};   ///< time-loop linear solves (call index) reported as failed
    bool without_rate_state{false};   ///< GA history without a rate state (the time loop's start-up rate solve)
};

/// Forwards to another solver; the listed calls report a failed solve without
/// solving (the linear-failure activation of pseudo-transient continuation).
class InjectedFailureSolver final : public backends::LinearSolver {
public:
    InjectedFailureSolver(backends::LinearSolver& inner, std::vector<int> fail) : inner_(&inner), fail_(std::move(fail)) {}
    [[nodiscard]] backends::BackendKind backendKind() const noexcept override { return inner_->backendKind(); }
    void setOptions(const backends::SolverOptions& options) override { inner_->setOptions(options); }
    [[nodiscard]] const backends::SolverOptions& getOptions() const noexcept override { return inner_->getOptions(); }
    [[nodiscard]] backends::SolverReport solve(const backends::GenericMatrix& A, backends::GenericVector& x,
                                               const backends::GenericVector& b) override
    {
        const int call = calls++;
        if (std::find(fail_.begin(), fail_.end(), call) != fail_.end()) {
            ++injected;
            x.zero();
            backends::SolverReport r;
            r.converged = false;
            r.relative_residual = 1.0;
            r.message = "injected failure";
            return r;
        }
        return inner_->solve(A, x, b);
    }
    void setRankOneUpdates(std::span<const backends::RankOneUpdate> u) override { inner_->setRankOneUpdates(u); }
    void setReducedFieldUpdates(std::span<const backends::ReducedFieldUpdate> u) override
    {
        inner_->setReducedFieldUpdates(u);
    }
    void setEffectiveTimeStep(double dt_eff) override { inner_->setEffectiveTimeStep(dt_eff); }
    void setDirichletDofs(std::span<const GlobalIndex> dofs) override { inner_->setDirichletDofs(dofs); }
    void setGroupedBorderedFieldCouplings(std::span<const backends::GroupedBorderedFieldCoupling> g) override
    {
        inner_->setGroupedBorderedFieldCouplings(g);
    }
    [[nodiscard]] bool supportsNativeRankOneUpdates() const noexcept override
    {
        return inner_->supportsNativeRankOneUpdates();
    }
    [[nodiscard]] bool supportsNativeReducedFieldUpdates() const noexcept override
    {
        return inner_->supportsNativeReducedFieldUpdates();
    }
    [[nodiscard]] bool supportsNullspace() const noexcept override { return inner_->supportsNullspace(); }
    void setNullspaceBasis(std::span<const std::vector<double>> basis) override { inner_->setNullspaceBasis(basis); }
    int calls{0};
    int injected{0};

private:
    backends::LinearSolver* inner_{nullptr};
    std::vector<int> fail_;
};

struct RunRecord {
    bool success{false};
    std::string message;
    std::vector<Observation> observations;
    std::vector<int> newton;          ///< iterations of each Newton solve (rejected attempts included)
    std::vector<Vec> stages, endpoints, rates;
    int rejections{0};
    std::optional<Checkpoint> checkpoint;
};

RunRecord run(Model& m, const RunControl& control)
{
    RunRecord rec;
    auto factory = createTestFactory();
    if (!factory) {
        rec.message = "no Eigen backend";
        return rec;
    }
    auto linear_options = directSolve();
    linear_options.rel_tol = control.linear_rel_tolerance;
    auto linear = factory->createLinearSolver(linear_options);
    const bool carried = control.scheme == SchemeKind::GeneralizedAlpha;
    TimeHistory history;
    if (control.start_from != nullptr) {
        history = restore(*control.start_from, *factory);
    } else {
        const bool rate_state = carried && !control.without_rate_state;
        history = TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2, rate_state);
        const Vec zero(m.n, 0.0);
        const auto x0 = initialState(m, control.initial_amplitude);
        setVectorByDof(history.uPrev(), x0);
        setVectorByDof(history.uPrev2(), x0);
        if (rate_state) setVectorByDof(history.uDot(), zero);
        history.resetCurrentToPrevious();
        history.setPrevDt(control.dt);
    }
    auto observer = std::make_shared<RecordingObserver>();
    TimeLoopOptions opts;
    opts.t0 = control.start_from != nullptr ? control.start_from->time : 0.0;
    opts.dt = control.dt;
    opts.t_end = opts.t0 + control.dt * control.steps;
    opts.max_steps = control.steps + 4;
    opts.scheme = control.scheme;
    opts.generalized_alpha_rho_inf = 0.5;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = control.max_newton;
    opts.newton.min_iterations = control.min_newton;
    opts.newton.abs_tolerance = control.abs_tolerance;
    opts.newton.rel_tolerance = control.rel_tolerance;
    opts.newton.use_line_search = control.line_search;
    opts.newton.pseudo_transient.enabled = control.pseudo_transient;
    opts.newton.pseudo_transient.gamma_growth = control.ptc_gamma_growth;
    if (control.ptc_forced) {
        opts.newton.pseudo_transient.activate_on_linear_failure = false;
        opts.newton.pseudo_transient.gamma_initial = control.ptc_gamma_initial;
    }
    opts.newton.extensions.observers.push_back(observer);
    if (control.reject_step) opts.step_controller = std::make_shared<RetrySameStep>();

    TimeLoopCallbacks callbacks;
    bool forced = false;
    callbacks.on_nonlinear_done = [&](const TimeHistory&, const NewtonReport& r) { rec.newton.push_back(r.iterations); };
    if (carried) {
        // The stage of generalized-alpha (the multiplier is solved at the
        // stage); BDF2 solves at the endpoint, recorded below.
        callbacks.on_candidate_stage = [&](const CandidateStageObservation& stage) {
            rec.stages.push_back(copyOf(stage.state_vector->localSpan()));
        };
    }
    callbacks.on_step_accepted = [&](TimeHistory& h) {
        rec.endpoints.push_back(copyOf(h.uPrevSpan()));
        if (h.hasUDotState()) rec.rates.push_back(copyOf(h.uDotSpan()));
        if (control.checkpoint_at && h.stepIndex() == *control.checkpoint_at) rec.checkpoint = capture(h);
    };
    callbacks.on_step_rejected = [&](const TimeHistory&, StepRejectReason, const NewtonReport&) { ++rec.rejections; };
    if (control.reject_step) {
        callbacks.on_step_candidate_ready = [&](TimeHistory& h, const NewtonReport&) -> std::optional<StepRejectReason> {
            if (forced || h.stepIndex() != *control.reject_step) return std::nullopt;
            forced = true;
            return StepRejectReason::ErrorTooLarge;
        };
    }
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    InjectedFailureSolver injecting(*linear, control.fail_solves);
    backends::LinearSolver& solver = control.fail_solves.empty() ? *linear : injecting;
    try {
        const auto report = TimeLoop(opts).run(transient, *factory, solver, history, callbacks);
        rec.success = report.success;
        rec.message = report.message;
        if (!control.fail_solves.empty()) {
            std::printf("[condensed PTC on failure] %d of %d linear solves reported failed\n", injecting.injected,
                        injecting.calls);
        }
    } catch (const std::exception& e) {
        rec.message = e.what();
    }
    rec.observations = std::move(observer->observations);
    return rec;
}

/// Number of rejected line-search candidates: a trial followed by another
/// trial of the same Newton iteration.
int rejectedCandidates(const RunRecord& r)
{
    int count = 0;
    for (std::size_t i = 1; i < r.observations.size(); ++i) {
        const auto& a = r.observations[i - 1];
        const auto& b = r.observations[i];
        if (a.phase.rfind("line_search", 0) == 0 && b.phase.rfind("line_search", 0) == 0 &&
            a.iteration == b.iteration) {
            ++count;
        }
    }
    return count;
}

/// max |a - b| / max |b| over the DOFs of @p dofs (all when empty).
double relDiff(const Vec& a, const Vec& b, const std::vector<std::size_t>& dofs)
{
    double num = 0.0;
    double den = 0.0;
    const auto visit = [&](std::size_t i) {
        num = std::max(num, std::abs(a[i] - b[i]));
        den = std::max(den, std::abs(b[i]));
    };
    if (dofs.empty()) {
        for (std::size_t i = 0; i < b.size(); ++i) visit(i);
    } else {
        for (const auto i : dofs) visit(i);
    }
    return den > 0.0 ? num / den : num;
}

struct FieldDiff {
    double u{0.0}, p{0.0}, z{0.0};
    [[nodiscard]] double max() const { return std::max({u, p, z}); }
};

/// The largest per-field relative difference over a sequence of vectors
/// (each field scaled by its largest entry over the reference sequence).
/// With @p common_scale every field is scaled by the largest entry of the
/// reference over all fields (residuals: a constraint row converges to
/// round-off, so its own scale is no scale).
FieldDiff sequenceDiff(const Model& m, const std::vector<Vec>& a, const std::vector<Vec>& b, bool common_scale = false)
{
    FieldDiff d;
    if (a.size() != b.size()) return {1.0, 1.0, 1.0};
    const auto fu = sub::fieldDofs(*m.sys, m.u);
    const auto fp = sub::fieldDofs(*m.sys, m.p);
    const auto fz = sub::fieldDofs(*m.sys, m.z);
    double common = 0.0;
    for (const auto& v : b)
        for (const auto x : v) common = std::max(common, std::abs(x));
    const auto field = [&](const std::vector<std::size_t>& dofs) {
        double num = 0.0;
        double den = 0.0;
        for (std::size_t k = 0; k < b.size(); ++k) {
            for (const auto i : dofs) {
                num = std::max(num, std::abs(a[k][i] - b[k][i]));
                den = std::max(den, std::abs(b[k][i]));
            }
        }
        if (common_scale) den = common;
        return den > 0.0 ? num / den : num;
    };
    d.u = field(fu);
    d.p = field(fp);
    d.z = field(fz);
    return d;
}

std::vector<Vec> observationVectors(const RunRecord& r, bool residual, std::size_t from = 0)
{
    std::vector<Vec> out;
    for (std::size_t i = from; i < r.observations.size(); ++i) {
        out.push_back(residual ? r.observations[i].residual : r.observations[i].state);
    }
    return out;
}

/// Successive differences of the iterates of each Newton solve (the applied corrections).
std::vector<Vec> corrections(const RunRecord& r)
{
    std::vector<Vec> out;
    for (std::size_t i = 1; i < r.observations.size(); ++i) {
        const auto& a = r.observations[i - 1];
        const auto& b = r.observations[i];
        if (b.phase.rfind("line_search", 0) != 0) continue;
        Vec d(a.state.size());
        for (std::size_t k = 0; k < d.size(); ++k) d[k] = b.state[k] - a.state[k];
        out.push_back(std::move(d));
    }
    return out;
}

std::string phases(const RunRecord& r)
{
    std::string s;
    for (const auto& o : r.observations) s += o.phase + "/" + std::to_string(o.iteration) + " ";
    return s;
}


// ---------------------------------------------------------------------------
// One backward-Euler stage, assembled outside the time loop
// ---------------------------------------------------------------------------

struct Stage {
    Model* m{nullptr};
    double time{0.1};
    double dt{0.05};
    Vec previous{};

    struct Output {
        Vec matrix{};   ///< dense row-major (n x n)
        Vec residual{};
    };

    [[nodiscard]] Output assemble(const Vec& state, bool condense, bool matrix = true) const
    {
        const auto n = m->n;
        auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
        systems::TransientSystem transient(*m->sys, integrator);
        const std::vector<std::span<const Real>> history(4, std::span<const Real>(previous));
        const std::vector<double> steps(4, dt);
        systems::SystemStateView view;
        view.time = time;
        view.dt = dt;
        view.dt_prev = dt;
        view.u = state;
        view.u_prev = previous;
        view.u_prev2 = previous;
        view.u_history = history;
        view.dt_history = steps;
        systems::AssemblyRequest req;
        req.op = "op";
        req.want_matrix = matrix;
        req.want_vector = true;
        req.suppress_constraint_inhomogeneity = true;
        req.is_nonlinear_iteration = true;
        req.condense_cell_local_fields = condense;
        assembly::DenseMatrixView J(static_cast<GlobalIndex>(matrix ? n : 1));
        assembly::DenseVectorView r(static_cast<GlobalIndex>(n));
        J.zero();
        r.zero();
        const auto result = transient.assemble(req, view, matrix ? &J : nullptr, &r);
        FE_THROW_IF(!result.success, FEException, "Stage::assemble: " + result.error_message);
        Output out;
        if (matrix) {
            out.matrix.resize(n * n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    out.matrix[i * n + j] = J.getMatrixEntry(static_cast<GlobalIndex>(i), static_cast<GlobalIndex>(j));
        }
        out.residual.resize(n);
        for (std::size_t i = 0; i < n; ++i) out.residual[i] = r.getVectorEntry(static_cast<GlobalIndex>(i));
        return out;
    }

    /// The state with its cell-local part solving the cell-local rows at the
    /// retained part of @p state (Newton on the cell blocks, each step the
    /// recovery with dx = 0).
    [[nodiscard]] Vec solveCellLocal(Vec state) const
    {
        auto* condensation = m->sys->cellLocalCondensation("op");
        FE_CHECK_NOT_NULL(condensation, "solveCellLocal");
        for (int k = 0; k < 8; ++k) {
            const auto out = assemble(state, /*condense=*/true);
            double rz = 0.0;
            double scale = 0.0;
            for (const auto i : sub::fieldDofs(*m->sys, m->z)) {
                rz = std::max(rz, std::abs(out.residual[i]));
            }
            for (const auto x : out.residual) scale = std::max(scale, std::abs(x));
            const auto dz = condensation->recoveredValues(
                [&](GlobalIndex dof) { return out.residual[static_cast<std::size_t>(dof)]; },
                [](GlobalIndex) { return Real(0.0); });
            for (const auto& [dof, value] : dz) state[static_cast<std::size_t>(dof)] -= value;
            if (rz <= 1e-15 * std::max(scale, 1.0) && k > 0) break;
        }
        return state;
    }
};

/// The retained DOFs (u and p) that no constraint holds.
std::vector<std::size_t> freeRetainedDofs(const Model& m)
{
    std::vector<std::size_t> out;
    for (const auto f : {m.u, m.p}) {
        for (const auto i : sub::fieldDofs(*m.sys, f)) {
            if (!m.sys->constraints().isConstrained(static_cast<GlobalIndex>(i))) out.push_back(i);
        }
    }
    return out;
}

/// The total U = E u + z on each cell, in the coefficients of the cell-local
/// copy space (the vector L2 copy of u's Lagrange space shares its nodes).
Vec totalOnCells(const Model& split, const Vec& state, const Model& total)
{
    Vec out(total.n, 0.0);
    const auto& hu = split.sys->fieldDofHandler(split.u);
    const auto& hz = split.sys->fieldDofHandler(split.z);
    const auto& hU = total.sys->fieldDofHandler(total.z);
    const auto ou = static_cast<std::size_t>(split.sys->fieldDofOffset(split.u));
    const auto oz = static_cast<std::size_t>(split.sys->fieldDofOffset(split.z));
    const auto oU = static_cast<std::size_t>(total.sys->fieldDofOffset(total.z));
    for (GlobalIndex cell = 0; cell < split.mesh->numCells(); ++cell) {
        const auto du = hu.getDofMap().getCellDofs(cell);
        const auto dz = hz.getDofMap().getCellDofs(cell);
        const auto dU = hU.getDofMap().getCellDofs(cell);
        for (std::size_t k = 0; k < dz.size(); ++k) {
            out[oU + static_cast<std::size_t>(dU[k])] =
                state[ou + static_cast<std::size_t>(du[k])] + state[oz + static_cast<std::size_t>(dz[k])];
        }
    }
    return out;
}

/// Copies the u and p entries of @p state (same layout of u and p in both models).
Vec retainedPart(const Model& from, const Vec& state, const Model& to)
{
    Vec out(to.n, 0.0);
    for (const auto f : {0, 1}) {
        const auto ff = f == 0 ? from.u : from.p;
        const auto ft = f == 0 ? to.u : to.p;
        const auto a = sub::fieldDofs(*from.sys, ff);
        const auto b = sub::fieldDofs(*to.sys, ft);
        for (std::size_t k = 0; k < a.size(); ++k) out[b[k]] = state[a[k]];
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------

TEST(CellLocalCondensation, CondensedNewtonPathEqualsTheMonolithicPath)
{
    struct Case {
        const char* label;
        ElementType type;
        sub::GridOptions grid;
    };
    const std::vector<Case> cases{
        {"Tri3 4x4", ElementType::Triangle3, {.cells = 4}},
        {"Quad4 4x4 perturbed", ElementType::Quad4, {.cells = 4, .perturbation = 0.2}},
    };
    for (const auto& k : cases) {
        ModelOptions o;
        o.kappa = 300.0;
        o.load = 50.0;
        auto mono = build(sub::structuredGrid(k.type, k.grid), o);
        o.condensed = true;
        auto cond = build(sub::structuredGrid(k.type, k.grid), o);
        ASSERT_NE(cond->sys->cellLocalCondensation("op"), nullptr);
        ASSERT_EQ(mono->sys->cellLocalCondensation("op"), nullptr);
        for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
            const char* name = scheme == SchemeKind::BDF2 ? "BDF2+CN" : "GA(0.5)";
            SCOPED_TRACE(std::string(k.label) + " " + name);
            RunControl control;
            control.scheme = scheme;
            control.dt = 0.05;
            control.steps = 6;
            control.reject_step = 2;
            control.checkpoint_at = 3;
            control.initial_amplitude = 4.0;
            const auto rm = run(*mono, control);
            const auto rc = run(*cond, control);
            ASSERT_TRUE(rm.success) << rm.message;
            ASSERT_TRUE(rc.success) << rc.message;
            // Identical decisions.
            EXPECT_EQ(rc.newton, rm.newton);
            EXPECT_EQ(rc.rejections, rm.rejections);
            EXPECT_EQ(rc.rejections, 1);
            EXPECT_EQ(phases(rc), phases(rm));
            const int rejected_candidates = rejectedCandidates(rm);
            EXPECT_GE(rejected_candidates, 1) << "no rejected line-search candidate: " << phases(rm);
            ASSERT_EQ(rc.observations.size(), rm.observations.size());
            // Values.
            const auto residual =
                sequenceDiff(*mono, observationVectors(rc, true), observationVectors(rm, true), /*common_scale=*/true);
            const auto iterates = sequenceDiff(*mono, observationVectors(rc, false), observationVectors(rm, false));
            const auto correction = sequenceDiff(*mono, corrections(rc), corrections(rm));
            const auto stage = sequenceDiff(*mono, rc.stages, rm.stages);
            const auto endpoint = sequenceDiff(*mono, rc.endpoints, rm.endpoints);
            const auto rate = sequenceDiff(*mono, rc.rates, rm.rates);
            double z_scale = 0.0;
            for (const auto& e : rm.endpoints)
                for (const auto i : sub::fieldDofs(*mono->sys, mono->z)) z_scale = std::max(z_scale, std::abs(e[i]));
            std::printf("[condensed-vs-monolithic] %s %s: newton=%zu solves, %zu observations, rejected candidates=%d, "
                        "rejected steps=%d, max|z|=%.3e\n",
                        k.label, name, rm.newton.size(), rm.observations.size(), rejected_candidates, rm.rejections,
                        z_scale);
            std::printf("[condensed-vs-monolithic]   residual u/p/z %.2e %.2e %.2e | iterate %.2e %.2e %.2e | correction "
                        "%.2e %.2e %.2e | stage %.2e %.2e %.2e | endpoint %.2e %.2e %.2e | rate %.2e %.2e %.2e\n",
                        residual.u, residual.p, residual.z, iterates.u, iterates.p, iterates.z, correction.u,
                        correction.p, correction.z, stage.u, stage.p, stage.z, endpoint.u, endpoint.p, endpoint.z,
                        rate.u, rate.p, rate.z);
            EXPECT_GT(z_scale, 0.0);
            EXPECT_LE(residual.max(), 1e-11);
            EXPECT_LE(iterates.max(), 1e-11);
            EXPECT_LE(correction.max(), 1e-11);
            EXPECT_LE(stage.max(), 1e-11);
            EXPECT_LE(endpoint.max(), 1e-11);
            if (scheme == SchemeKind::GeneralizedAlpha) {
                ASSERT_FALSE(rm.rates.empty());
                EXPECT_LE(rate.max(), 1e-11);
            }

            // In-memory restart of the condensed run from the checkpoint
            // equals the continuation of the monolithic run.
            ASSERT_TRUE(rc.checkpoint.has_value());
            RunControl restart = control;
            restart.reject_step.reset();
            restart.checkpoint_at.reset();
            restart.start_from = &*rc.checkpoint;
            restart.steps = control.steps - 3;
            const auto rr = run(*cond, restart);
            ASSERT_TRUE(rr.success) << rr.message;
            ASSERT_EQ(rr.endpoints.size(), static_cast<std::size_t>(control.steps - 3));
            const std::vector<Vec> tail(rm.endpoints.end() - (control.steps - 3), rm.endpoints.end());
            const auto restarted = sequenceDiff(*mono, rr.endpoints, tail);
            std::printf("[condensed-vs-monolithic]   restart from step 3: endpoint u/p/z %.2e %.2e %.2e\n",
                        restarted.u, restarted.p, restarted.z);
            EXPECT_LE(restarted.max(), 1e-11);
        }
    }
}


// The condensed tangent S = J_xx - J_xz H^-1 J_zx is the derivative of the
// reduced residual r_x(x, z(x)), z(x) solving the cell-local rows: a
// directional central difference converges to S d.
TEST(CellLocalCondensation, CondensedTangentIsTheDerivativeOfTheReducedResidual)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4}) {
        ModelOptions o;
        o.kappa = 300.0;
        o.load = 50.0;
        o.condensed = true;
        auto m = build(sub::structuredGrid(type, {.cells = 4, .perturbation = 0.15}), o);
        Stage stage{.m = m.get(), .time = 0.1, .dt = 0.05};
        // A history and a state with every field nonzero.
        auto prev = initialState(*m, 1.0);
        auto x0 = initialState(*m, 1.5);
        for (const auto i : sub::fieldDofs(*m->sys, m->z)) prev[i] = 0.05 * std::sin(0.7 * static_cast<double>(i));
        for (const auto i : sub::fieldDofs(*m->sys, m->p)) x0[i] = 0.3 * std::cos(0.3 * static_cast<double>(i));
        x0[static_cast<std::size_t>(m->sys->fieldDofOffset(m->p))] = 0.0;
        stage.previous = prev;
        x0 = stage.solveCellLocal(x0);
        const auto base = stage.assemble(x0, /*condense=*/true);
        const auto free = freeRetainedDofs(*m);
        Vec d(m->n, 0.0);
        for (const auto i : free) d[i] = std::sin(1.3 * static_cast<double>(i) + 0.2);
        Vec Sd(m->n, 0.0);
        for (const auto i : free) {
            for (const auto j : free) Sd[i] += base.matrix[i * m->n + j] * d[j];
        }
        double sd_norm = 0.0;
        for (const auto i : free) sd_norm += Sd[i] * Sd[i];
        sd_norm = std::sqrt(sd_norm);
        double best = 1.0;
        for (const double h : {1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8}) {
            auto xp = x0;
            auto xm = x0;
            for (const auto i : free) {
                xp[i] += h * d[i];
                xm[i] -= h * d[i];
            }
            xp = stage.solveCellLocal(xp);
            xm = stage.solveCellLocal(xm);
            const auto rp = stage.assemble(xp, true, /*matrix=*/false).residual;
            const auto rm = stage.assemble(xm, true, /*matrix=*/false).residual;
            double err = 0.0;
            for (const auto i : free) {
                const double fd = (rp[i] - rm[i]) / (2.0 * h);
                err += (fd - Sd[i]) * (fd - Sd[i]);
            }
            err = std::sqrt(err) / sd_norm;
            best = std::min(best, err);
            std::printf("[condensed-tangent] %s h=%.0e |FD - S d| / |S d| = %.3e\n",
                        type == ElementType::Triangle3 ? "Tri3" : "Quad4", h, err);
        }
        std::printf("[condensed-tangent] %s best %.3e (|S d| = %.3e)\n", type == ElementType::Triangle3 ? "Tri3" : "Quad4",
                    best, sd_norm);
        EXPECT_LE(best, 1e-7);
    }
}


/// The first Newton correction of a backward-Euler step from rest at
/// t = dt, solved in extended precision (Gaussian elimination with partial
/// pivoting in long double) on the FP64-assembled monolithic system of @p m:
/// the oracle of the small-step digits (identical rounded inputs).
static Vec extendedPrecisionFirstCorrection(Model& m, double dt)
{
    const auto n = m.n;
    Stage st{.m = &m, .time = dt, .dt = dt, .previous = Vec(n, 0.0)};
    const auto out = st.assemble(Vec(n, 0.0), /*condense=*/false);
    std::vector<long double> a(n * n);
    std::vector<long double> b(n);
    for (std::size_t i = 0; i < n * n; ++i) a[i] = out.matrix[i];
    for (std::size_t i = 0; i < n; ++i) b[i] = out.residual[i];
    for (std::size_t i = 0; i < n; ++i) {
        if (!m.sys->constraints().isConstrained(static_cast<GlobalIndex>(i))) continue;
        for (std::size_t j = 0; j < n; ++j) a[i * n + j] = a[j * n + i] = 0.0L;
        a[i * n + i] = 1.0L;
        b[i] = 0.0L;
    }
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1; i < n; ++i)
            if (std::fabs(a[i * n + k]) > std::fabs(a[p * n + k])) p = i;
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) std::swap(a[k * n + j], a[p * n + j]);
            std::swap(b[k], b[p]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const long double f = a[i * n + k] / a[k * n + k];
            if (f == 0.0L) continue;
            for (std::size_t j = k; j < n; ++j) a[i * n + j] -= f * a[k * n + j];
            b[i] -= f * b[k];
        }
    }
    std::vector<long double> xl(n);
    for (std::size_t ii = n; ii-- > 0;) {
        long double t = b[ii];
        for (std::size_t j = ii + 1; j < n; ++j) t -= a[ii * n + j] * xl[j];
        xl[ii] = t / a[ii * n + ii];
    }
    // The applied correction is -du (the solver updates u -= du).
    Vec x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<Real>(-xl[i]);
    return x;
}

// The digits of the condensed solve at small steps against the total-variable
// reference (U = u + z the differential field, u algebraic), whose rate terms
// act on U alone, on the linear model (kappa = 0).  Measured: the first Newton
// correction of a backward-Euler step from rest against an extended-precision
// solve of the FP64-assembled total-variable system (the oracle); the
// condensed split solve stays within the total-variable path through the same
// service and the input floor of the split element matrices, and below the
// monolithic direct solve.  Printed for BDF1 and GA: converged stages from
// nonzero data against the FP64 total-variable solves (every FP64 algebra
// shows the same eps * rho lambda / beta growth of the resolved field).
TEST(CellLocalCondensation, CondensedCorrectionKeepsItsDigitsAtSmallSteps)
{
    const auto mesh = [] { return sub::structuredGrid(ElementType::Triangle3, {.cells = 4, .perturbation = 0.15}); };
    ModelOptions o;
    o.load = 50.0;
    auto split_mono = build(mesh(), o);
    o.condensed = true;
    auto split_cond = build(mesh(), o);
    o.unknowns = Unknowns::TotalVariable;
    auto total_cond = build(mesh(), o);
    o.condensed = false;
    auto total_mono = build(mesh(), o);

    for (const double amplitude : {0.0, 1.0})
    for (const auto scheme : {SchemeKind::BackwardEuler, SchemeKind::GeneralizedAlpha}) {
        for (const double dt : {1e-2, 1e-4, 1e-6, 1e-8}) {
            // Initial data: rest (amplitude 0: no rounded state enters the
            // rate), or u0 smooth, z0 = 0 and a rate 0.5 u0.
            const auto u0 = initialState(*split_mono, amplitude);
            std::printf("[small-step digits] initial amplitude %.0f\n", amplitude);
            struct Outcome {
                Vec first_correction;   ///< BDF1: both formulations start from the same iterate
                Vec stage;              ///< the converged state of the solve
            };
            const auto solveOnce = [&](Model& m, bool total) {
                RunControl control;
                control.scheme = scheme;
                control.dt = dt;
                control.steps = 1;
                control.line_search = false;
                // Three Newton iterations (two refinements of the linear solve)
                // whatever the tolerance: the limit of each algebra.
                control.max_newton = 3;
                control.min_newton = 3;
                control.rel_tolerance = 1e-6;
                control.abs_tolerance = 0.0;
                // At small steps the monolithic matrix's direct solve leaves a
                // relative residual above 1e-14 (its conditioning grows like
                // rho lambda / beta); accept it so every algebra is measured.
                control.linear_rel_tolerance = 1e-6;
                Checkpoint cp;
                const Vec x0 = total ? [&] {
                    Vec t = retainedPart(*split_mono, u0, m);
                    const auto U = totalOnCells(*split_mono, u0, m);
                    for (const auto i : sub::fieldDofs(*m.sys, m.z)) t[i] = U[i];
                    return t;
                }() : u0;
                Vec rate(m.n, 0.0);
                for (std::size_t i = 0; i < m.n; ++i) rate[i] = 0.5 * x0[i];
                cp.stored = {x0, x0};
                cp.u = x0;
                if (scheme == SchemeKind::GeneralizedAlpha) cp.u_dot = rate;
                cp.time = 0.0;
                cp.dt = dt;
                cp.dt_prev = dt;
                cp.dt_history = {dt, dt};
                cp.step_index = 0;
                control.start_from = &cp;
                const auto r = run(m, control);
                if (!r.success || r.observations.size() < 2) {
                    std::printf("  run failed (dt=%.0e, total=%d): %s, observations=%zu\n", dt, total ? 1 : 0,
                                r.message.c_str(), r.observations.size());
                }
                Outcome out;
                out.first_correction.assign(m.n, 0.0);
                if (r.observations.size() >= 2) {
                    for (std::size_t i = 0; i < m.n; ++i)
                        out.first_correction[i] = r.observations[1].state[i] - r.observations[0].state[i];
                    out.stage = r.observations.back().state;
                } else {
                    out.stage.assign(m.n, 0.0);
                }
                return out;
            };
            const auto ref = solveOnce(*total_mono, true);
            const auto ref_c = solveOnce(*total_cond, true);
            const auto mono = solveOnce(*split_mono, false);
            const auto cond = solveOnce(*split_cond, false);
            const auto rel = [&](const Vec& a, const Model& ma, const Vec& b, const Model& mb, FieldId fa, FieldId fb) {
                const auto da = sub::fieldDofs(*ma.sys, fa);
                const auto db = sub::fieldDofs(*mb.sys, fb);
                double num = 0.0, den = 0.0;
                for (std::size_t k = 0; k < da.size(); ++k) {
                    num = std::max(num, std::abs(a[da[k]] - b[db[k]]));
                    den = std::max(den, std::abs(b[db[k]]));
                }
                return den > 0.0 ? num / den : num;
            };
            const auto relU = [&](const Vec& split_state, const Model& ms, const Vec& total_state) {
                const auto U = totalOnCells(ms, split_state, *total_mono);
                return rel(U, *total_mono, total_state, *total_mono, total_mono->z, total_mono->z);
            };
            const char* name = scheme == SchemeKind::BackwardEuler ? "BDF1" : "GA(0.5)";
            if (scheme == SchemeKind::BackwardEuler && amplitude == 0.0) {
                const auto oracle = extendedPrecisionFirstCorrection(*total_mono, dt);
                std::printf("[small-step digits] BDF1 dt=%.0e from rest, first correction vs the extended-precision "
                            "total-variable oracle, u/p: split-condensed %.2e %.2e | split-monolithic %.2e %.2e | "
                            "total-condensed %.2e %.2e | total-monolithic %.2e %.2e\n",
                            dt,
                            rel(cond.first_correction, *split_cond, oracle, *total_mono, split_cond->u, total_mono->u),
                            rel(cond.first_correction, *split_cond, oracle, *total_mono, split_cond->p, total_mono->p),
                            rel(mono.first_correction, *split_mono, oracle, *total_mono, split_mono->u, total_mono->u),
                            rel(mono.first_correction, *split_mono, oracle, *total_mono, split_mono->p, total_mono->p),
                            rel(ref_c.first_correction, *total_cond, oracle, *total_mono, total_cond->u, total_mono->u),
                            rel(ref_c.first_correction, *total_cond, oracle, *total_mono, total_cond->p, total_mono->p),
                            rel(ref.first_correction, *total_mono, oracle, *total_mono, total_mono->u, total_mono->u),
                            rel(ref.first_correction, *total_mono, oracle, *total_mono, total_mono->p, total_mono->p));
                std::printf("[small-step digits] BDF1 dt=%.0e from rest, first correction split-condensed vs "
                            "total-condensed (the same service on the total-variable unknowns), u/p: %.2e %.2e\n",
                            dt,
                            rel(cond.first_correction, *split_cond, ref_c.first_correction, *total_cond, split_cond->u, total_cond->u),
                            rel(cond.first_correction, *split_cond, ref_c.first_correction, *total_cond, split_cond->p, total_cond->p));
                const auto split_oracle = extendedPrecisionFirstCorrection(*split_mono, dt);
                for (int field = 0; field < 2; ++field) {
                    const auto fs = field == 0 ? split_cond->u : split_cond->p;
                    const auto fm = field == 0 ? split_mono->u : split_mono->p;
                    const auto ft = field == 0 ? total_mono->u : total_mono->p;
                    const auto fc = field == 0 ? total_cond->u : total_cond->p;
                    const double e_cond = rel(cond.first_correction, *split_cond, oracle, *total_mono, fs, ft);
                    const double e_mono = rel(mono.first_correction, *split_mono, oracle, *total_mono, fm, ft);
                    const double e_total = rel(ref_c.first_correction, *total_cond, oracle, *total_mono, fc, ft);
                    const double floor = rel(split_oracle, *split_mono, oracle, *total_mono, fm, ft);
                    SCOPED_TRACE(std::string(field == 0 ? "u" : "p") + " dt=" + std::to_string(dt));
                    EXPECT_LE(e_cond, 5.0 * std::max({e_total, floor, 1e-14}));
                    // Below 1e-12 both are round-off (the two direct solves
                    // factor different patterns), so the comparison bites at
                    // the small steps, where the monolithic solve loses digits.
                    EXPECT_LE(e_cond, std::max(e_mono, 1e-12));
                    EXPECT_LE(rel(cond.first_correction, *split_cond, ref_c.first_correction, *total_cond, fs, fc), 1e-10);
                }
                std::printf("[small-step digits] BDF1 dt=%.0e from rest, first correction vs the extended-precision "
                            "split oracle, u/p: split-condensed %.2e %.2e | split-monolithic %.2e %.2e; split oracle vs "
                            "total oracle %.2e %.2e\n",
                            dt,
                            rel(cond.first_correction, *split_cond, split_oracle, *split_mono, split_cond->u, split_mono->u),
                            rel(cond.first_correction, *split_cond, split_oracle, *split_mono, split_cond->p, split_mono->p),
                            rel(mono.first_correction, *split_mono, split_oracle, *split_mono, split_mono->u, split_mono->u),
                            rel(mono.first_correction, *split_mono, split_oracle, *split_mono, split_mono->p, split_mono->p),
                            rel(split_oracle, *split_mono, oracle, *total_mono, split_mono->u, total_mono->u),
                            rel(split_oracle, *split_mono, oracle, *total_mono, split_mono->p, total_mono->p));
            }
            if (scheme == SchemeKind::BackwardEuler) {
                std::printf("[small-step digits] %s dt=%.0e first correction vs total-variable monolithic, u/p: "
                            "split-condensed %.2e %.2e | split-monolithic %.2e %.2e | total-condensed %.2e %.2e\n",
                            name, dt,
                            rel(cond.first_correction, *split_cond, ref.first_correction, *total_mono, split_cond->u, total_mono->u),
                            rel(cond.first_correction, *split_cond, ref.first_correction, *total_mono, split_cond->p, total_mono->p),
                            rel(mono.first_correction, *split_mono, ref.first_correction, *total_mono, split_mono->u, total_mono->u),
                            rel(mono.first_correction, *split_mono, ref.first_correction, *total_mono, split_mono->p, total_mono->p),
                            rel(ref_c.first_correction, *total_cond, ref.first_correction, *total_mono, total_cond->u, total_mono->u),
                            rel(ref_c.first_correction, *total_cond, ref.first_correction, *total_mono, total_cond->p, total_mono->p));
            }
            // The change of the solve (stage minus start) carries the digits.
            const auto change = [&](const Vec& stage, const Model& m, bool total) {
                Vec x0 = total ? [&] {
                    Vec t = retainedPart(*split_mono, u0, m);
                    const auto U = totalOnCells(*split_mono, u0, m);
                    for (const auto i : sub::fieldDofs(*m.sys, m.z)) t[i] = U[i];
                    return t;
                }() : u0;
                Vec d(m.n);
                for (std::size_t i = 0; i < m.n; ++i) d[i] = stage[i] - x0[i];
                return d;
            };
            const auto dref = change(ref.stage, *total_mono, true);
            const auto dref_c = change(ref_c.stage, *total_cond, true);
            const auto dmono = change(mono.stage, *split_mono, false);
            const auto dcond = change(cond.stage, *split_cond, false);
            std::printf("[small-step digits] %s dt=%.0e stage state vs total-variable monolithic (relative to the "
                        "state), u/p/U: split-condensed %.2e %.2e %.2e | split-monolithic %.2e %.2e %.2e | total-condensed "
                        "%.2e %.2e %.2e\n",
                        name, dt,
                        rel(cond.stage, *split_cond, ref.stage, *total_mono, split_cond->u, total_mono->u),
                        rel(cond.stage, *split_cond, ref.stage, *total_mono, split_cond->p, total_mono->p),
                        relU(cond.stage, *split_cond, ref.stage),
                        rel(mono.stage, *split_mono, ref.stage, *total_mono, split_mono->u, total_mono->u),
                        rel(mono.stage, *split_mono, ref.stage, *total_mono, split_mono->p, total_mono->p),
                        relU(mono.stage, *split_mono, ref.stage),
                        rel(ref_c.stage, *total_cond, ref.stage, *total_mono, total_cond->u, total_mono->u),
                        rel(ref_c.stage, *total_cond, ref.stage, *total_mono, total_cond->p, total_mono->p),
                        rel(ref_c.stage, *total_cond, ref.stage, *total_mono, total_cond->z, total_mono->z));
            {
                double du = 0.0, uu = 0.0;
                for (const auto i : sub::fieldDofs(*total_mono->sys, total_mono->u)) {
                    du = std::max(du, std::abs(dref[i]));
                    uu = std::max(uu, std::abs(ref.stage[i]));
                }
                std::printf("[small-step digits] %s dt=%.0e   |u change| / |u| = %.3e\n", name, dt, du / uu);
            }
            std::printf("[small-step digits] %s dt=%.0e solve change vs total-variable monolithic, u/p/U: "
                        "split-condensed %.2e %.2e %.2e | split-monolithic %.2e %.2e %.2e | total-condensed %.2e %.2e %.2e\n",
                        name, dt,
                        rel(dcond, *split_cond, dref, *total_mono, split_cond->u, total_mono->u),
                        rel(dcond, *split_cond, dref, *total_mono, split_cond->p, total_mono->p),
                        relU(dcond, *split_cond, dref),
                        rel(dmono, *split_mono, dref, *total_mono, split_mono->u, total_mono->u),
                        rel(dmono, *split_mono, dref, *total_mono, split_mono->p, total_mono->p),
                        relU(dmono, *split_mono, dref),
                        rel(dref_c, *total_cond, dref, *total_mono, total_cond->u, total_mono->u),
                        rel(dref_c, *total_cond, dref, *total_mono, total_cond->p, total_mono->p),
                        rel(dref_c, *total_cond, dref, *total_mono, total_cond->z, total_mono->z));
        }
    }
}


// Nonzeros, assembly and direct-solve time of the condensed Newton matrix
// against the monolithic one.  The condensed matrix is allocated on its own
// pattern (FESystem::condensedSparsity): the operator's pattern without the
// cell-local rows and columns except their diagonal.  Printed; asserted: the
// condensed matrix holds no cell-local coupling but its unit diagonal, its
// pattern is exactly the retained couplings plus that diagonal, and it is
// smaller than the monolithic pattern.
TEST(CellLocalCondensation, CondensedMatrixHoldsOnlyRetainedCouplingsAndTheUnitDiagonal)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4}) {
        for (const int cells : {8, 16}) {
            ModelOptions o;
            o.load = 50.0;
            o.kappa = 300.0;
            auto mono = build(sub::structuredGrid(type, {.cells = cells, .perturbation = 0.15}), o);
            o.condensed = true;
            auto cond = build(sub::structuredGrid(type, {.cells = cells, .perturbation = 0.15}), o);
            auto factory = createTestFactory();
            ASSERT_TRUE(factory);
            const auto x0 = initialState(*mono, 1.0);
            Vec prev = initialState(*mono, 0.8);
            struct Measured {
                double assembly{0.0}, solve{0.0};
                std::size_t pattern{0}, numeric{0}, z_offdiagonal{0}, retained_plus_diagonal{0};
            };
            const auto measure = [&](Model& m, bool condense) {
                Measured out;
                const auto& pattern = m.sys->condensedSparsity("op");
                auto J = factory->createMatrix(pattern);
                auto r = factory->createVector(static_cast<GlobalIndex>(m.n));
                auto x = factory->createVector(static_cast<GlobalIndex>(m.n));
                auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
                systems::TransientSystem transient(*m.sys, integrator);
                const std::vector<std::span<const Real>> history(4, std::span<const Real>(prev));
                const std::vector<double> steps(4, 0.05);
                systems::SystemStateView view;
                view.time = 0.1;
                view.dt = 0.05;
                view.dt_prev = 0.05;
                view.u = x0;
                view.u_prev = prev;
                view.u_prev2 = prev;
                view.u_history = history;
                view.dt_history = steps;
                systems::AssemblyRequest req;
                req.op = "op";
                req.want_matrix = true;
                req.want_vector = true;
                req.suppress_constraint_inhomogeneity = true;
                req.is_nonlinear_iteration = true;
                req.condense_cell_local_fields = condense;
                std::vector<double> times;
                for (int rep = 0; rep < 9; ++rep) {
                    J->zero();
                    r->zero();
                    auto Jv = J->createAssemblyView();
                    auto rv = r->createAssemblyView();
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto result = transient.assemble(req, view, Jv.get(), rv.get());
                    Jv->finalizeAssembly();
                    rv->finalizeAssembly();
                    times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    EXPECT_TRUE(result.success) << result.error_message;
                }
                std::sort(times.begin(), times.end());
                out.assembly = times[times.size() / 2];
                // The constrained rows as the solver leaves them (unit rows).
                {
                    std::vector<GlobalIndex> constrained;
                    for (GlobalIndex i = 0; i < static_cast<GlobalIndex>(m.n); ++i)
                        if (m.sys->constraints().isConstrained(i)) constrained.push_back(i);
                    auto Jv = J->createAssemblyView();
                    Jv->beginAssemblyPhase();
                    Jv->zeroRows(constrained, true);
                    Jv->finalizeAssembly();
                }
                auto linear = factory->createLinearSolver(directSolve());
                times.clear();
                for (int rep = 0; rep < 5; ++rep) {
                    x->zero();
                    const auto t0 = std::chrono::steady_clock::now();
                    (void)linear->solve(*J, *x, *r);
                    times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }
                std::sort(times.begin(), times.end());
                out.solve = times[times.size() / 2];
                const auto zdofs = sub::fieldDofs(*m.sys, m.z);
                std::vector<bool> is_z(m.n, false);
                for (const auto i : zdofs) is_z[i] = true;
                out.pattern = static_cast<std::size_t>(pattern.getNnz());
                const auto& full = m.sys->sparsity("op");
                for (GlobalIndex row = 0; row < static_cast<GlobalIndex>(m.n); ++row) {
                    for (const auto col : full.getRowSpan(row)) {
                        const bool zz = is_z[static_cast<std::size_t>(row)] || is_z[static_cast<std::size_t>(col)];
                        if (!zz || row == col) ++out.retained_plus_diagonal;
                    }
                    for (const auto col : pattern.getRowSpan(row)) {
                        const bool zz = is_z[static_cast<std::size_t>(row)] || is_z[static_cast<std::size_t>(col)];
                        if (J->getEntry(row, col) == 0.0) continue;
                        ++out.numeric;
                        if (zz && row != col) ++out.z_offdiagonal;
                    }
                }
                return out;
            };
            const auto m0 = measure(*mono, false);
            const auto c0 = measure(*cond, true);
            const auto& stats = cond->sys->cellLocalCondensation("op")->statistics();
            std::printf("[condensed-matrix] %s %dx%d n=%zu | pattern monolithic %zu, condensed %zu | numeric nnz "
                        "monolithic %zu, condensed %zu (cell-local off-diagonal %zu, %zu) | assembly median "
                        "monolithic %.3e s, condensed %.3e s (ratio %.2f; per-cell factor+Schur %.3e s) | direct "
                        "solve median monolithic %.3e s, condensed %.3e s (ratio %.2f)\n",
                        type == ElementType::Triangle3 ? "Tri3" : "Quad4", cells, cells, cond->n, m0.pattern,
                        c0.pattern, m0.numeric, c0.numeric, m0.z_offdiagonal, c0.z_offdiagonal, m0.assembly,
                        c0.assembly, c0.assembly / m0.assembly, stats.condensation_seconds, m0.solve, c0.solve,
                        c0.solve / m0.solve);
            EXPECT_EQ(c0.z_offdiagonal, 0u);
            EXPECT_GT(m0.z_offdiagonal, 0u);
            EXPECT_EQ(c0.pattern, c0.retained_plus_diagonal);
            EXPECT_LT(c0.pattern, m0.pattern);
            EXPECT_LT(c0.numeric, m0.numeric);
        }
    }
}

// The cost of whole runs (assembly, linear solves, Newton) on a larger grid,
// condensed against monolithic: Quad4 32 x 32, BDF2, 3 steps, Eigen direct.
// Measurement (run on demand).
TEST(CellLocalCondensation, DISABLED_CondensedRunCostAgainstMonolithic)
{
    for (const int cells : {16, 32}) {
        ModelOptions o;
        o.load = 50.0;
        o.kappa = 300.0;
        auto mono = build(sub::structuredGrid(ElementType::Quad4, {.cells = cells, .perturbation = 0.15}), o);
        o.condensed = true;
        auto cond = build(sub::structuredGrid(ElementType::Quad4, {.cells = cells, .perturbation = 0.15}), o);
        RunControl control;
        control.scheme = SchemeKind::BDF2;
        control.dt = 0.05;
        control.steps = 3;
        control.initial_amplitude = 1.0;
        // The direct solves pass their own residual check at 1e-10 (the
        // monolithic one misses 1e-14 on these grids).
        control.linear_rel_tolerance = 1e-10;
        const auto timed = [&](Model& m) {
            const auto t0 = std::chrono::steady_clock::now();
            auto r = run(m, control);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            EXPECT_TRUE(r.success) << r.message;
            return std::pair{seconds, r};
        };
        const auto [tm, rm] = timed(*mono);
        const auto [tc, rc] = timed(*cond);
        std::printf("[condensed-run] Quad4 %dx%d n=%zu BDF2 3 steps: Newton solves %zu / %zu, iterations equal %d | "
                    "pattern monolithic %lld, condensed %lld | run monolithic %.3f s, condensed %.3f s (ratio %.2f)\n",
                    cells, cells, cond->n, rm.newton.size(), rc.newton.size(), rm.newton == rc.newton ? 1 : 0,
                    static_cast<long long>(mono->sys->sparsity("op").getNnz()),
                    static_cast<long long>(cond->sys->condensedSparsity("op").getNnz()), tm, tc, tc / tm);
    }
}

// Pseudo-transient continuation shifts the diagonal of the Newton matrix by
// gamma |m_i| on the rows of time-derivative fields (m the row sums of the
// dt-only Jacobian).  The condensed solve shifts the retained rows of its
// matrix and the cell-local rows inside their blocks before refactoring: its
// corrections are those of the shifted monolithic matrix.  Forced activation
// (gamma from the first iteration, updated by the residual ratio).
TEST(CellLocalCondensation, CondensedPseudoTransientContinuationEqualsTheMonolithicOne)
{
    struct Case {
        const char* label;
        ElementType type;
        sub::GridOptions grid;
    };
    const std::vector<Case> cases{
        {"Tri3 4x4", ElementType::Triangle3, {.cells = 4}},
        {"Quad4 4x4 perturbed", ElementType::Quad4, {.cells = 4, .perturbation = 0.2}},
    };
    for (const auto& k : cases) {
        ModelOptions o;
        o.kappa = 300.0;
        o.load = 50.0;
        auto mono = build(sub::structuredGrid(k.type, k.grid), o);
        o.condensed = true;
        auto cond = build(sub::structuredGrid(k.type, k.grid), o);
        for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
            const char* name = scheme == SchemeKind::BDF2 ? "BDF2+CN" : "GA(0.5)";
            SCOPED_TRACE(std::string(k.label) + " " + name);
            RunControl control;
            control.scheme = scheme;
            control.dt = 0.05;
            control.steps = 4;
            control.initial_amplitude = 4.0;
            control.max_newton = 60;
            const auto plain = run(*mono, control);
            control.pseudo_transient = true;
            control.ptc_forced = true;
            control.ptc_gamma_initial = 1.0;
            const auto rm = run(*mono, control);
            const auto rc = run(*cond, control);
            ASSERT_TRUE(plain.success) << plain.message;
            ASSERT_TRUE(rm.success) << rm.message;
            ASSERT_TRUE(rc.success) << rc.message;
            ASSERT_NE(cond->sys->cellLocalCondensation("op"), nullptr);
            EXPECT_EQ(cond->sys->cellLocalCondensationFallback("op"), "");
            // The shift is active: the first correction is not the plain one.
            std::vector<std::size_t> all(mono->n);
            std::iota(all.begin(), all.end(), std::size_t{0});
            const double active = relDiff(corrections(rm).front(), corrections(plain).front(), all);
            EXPECT_GT(active, 1e-3);
            EXPECT_EQ(rc.newton, rm.newton);
            EXPECT_EQ(rc.rejections, rm.rejections);
            ASSERT_EQ(rc.observations.size(), rm.observations.size());
            const auto correction = sequenceDiff(*mono, corrections(rc), corrections(rm));
            const auto iterates = sequenceDiff(*mono, observationVectors(rc, false), observationVectors(rm, false));
            const auto endpoints = sequenceDiff(*mono, rc.endpoints, rm.endpoints);
            EXPECT_LE(correction.max(), 1e-10) << "u " << correction.u << " p " << correction.p << " z " << correction.z;
            EXPECT_LE(iterates.max(), 1e-10);
            EXPECT_LE(endpoints.max(), 1e-10);
            int newton_ptc = 0, newton_plain = 0;
            for (const auto n : rm.newton) newton_ptc += n;
            for (const auto n : plain.newton) newton_plain += n;
            std::printf("[condensed PTC] %s %s: newton %d (plain %d), first correction vs plain %.2e | condensed vs "
                        "monolithic PTC: correction u %.2e p %.2e z %.2e, iterates %.2e, endpoints %.2e\n",
                        k.label, name, newton_ptc, newton_plain, active, correction.u, correction.p, correction.z,
                        iterates.max(), endpoints.max());
        }
    }
}

// Pseudo-transient continuation as the Application driver runs it (activated
// by a failed linear solve): the dt-only blocks are captured after a
// condensed Jacobian, the Jacobian is reassembled, the shift grows on a second
// failure (two retries in one Newton iteration), and the condensed right-hand
// side is formed again from the shifted blocks on each retry.
TEST(CellLocalCondensation, PseudoTransientOnLinearFailureEqualsTheMonolithicOne)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4}) {
        ModelOptions o;
        o.kappa = 300.0;
        o.load = 50.0;
        const sub::GridOptions grid{.cells = 4, .perturbation = type == ElementType::Quad4 ? 0.2 : 0.0};
        auto mono = build(sub::structuredGrid(type, grid), o);
        o.condensed = true;
        auto cond = build(sub::structuredGrid(type, grid), o);
        for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
            const char* label = type == ElementType::Triangle3 ? "Tri3" : "Quad4";
            const char* name = scheme == SchemeKind::BDF2 ? "BDF2" : "GA";
            SCOPED_TRACE(std::string(label) + " " + name);
            RunControl control;
            control.scheme = scheme;
            control.dt = 0.05;
            control.steps = 4;
            control.initial_amplitude = 4.0;
            control.max_newton = 60;
            const auto plain = run(*mono, control);
            // The shifted direct solves pass their own residual check at 1e-10.
            control.linear_rel_tolerance = 1e-10;
            control.pseudo_transient = true;
            control.fail_solves = {0, 1, 25};
            control.ptc_gamma_growth = 1.5;
            const auto rm = run(*mono, control);
            const auto rc = run(*cond, control);
            ASSERT_TRUE(plain.success) << plain.message;
            ASSERT_TRUE(rm.success) << rm.message;
            ASSERT_TRUE(rc.success) << rc.message;
            ASSERT_NE(cond->sys->cellLocalCondensation("op"), nullptr);
            std::vector<std::size_t> all(mono->n);
            std::iota(all.begin(), all.end(), std::size_t{0});
            const double active = relDiff(corrections(rm).front(), corrections(plain).front(), all);
            EXPECT_GT(active, 1e-3) << "the continuation is not active";
            EXPECT_EQ(rc.newton, rm.newton);
            EXPECT_EQ(rc.rejections, rm.rejections);
            ASSERT_EQ(rc.observations.size(), rm.observations.size());
            const auto correction = sequenceDiff(*mono, corrections(rc), corrections(rm));
            const auto iterates = sequenceDiff(*mono, observationVectors(rc, false), observationVectors(rm, false));
            const auto endpoints = sequenceDiff(*mono, rc.endpoints, rm.endpoints);
            EXPECT_LE(correction.max(), 1e-10) << "u " << correction.u << " p " << correction.p << " z " << correction.z;
            EXPECT_LE(iterates.max(), 1e-10);
            EXPECT_LE(endpoints.max(), 1e-10);
            int newton_ptc = 0, newton_plain = 0;
            for (const auto n : rm.newton) newton_ptc += n;
            for (const auto n : plain.newton) newton_plain += n;
            std::printf("[condensed PTC on failure] %s %s: newton %d (plain %d), first correction vs plain %.2e | "
                        "condensed vs monolithic: correction u %.2e p %.2e z %.2e, iterates %.2e, endpoints %.2e\n",
                        label, name, newton_ptc, newton_plain, active, correction.u, correction.p, correction.z,
                        iterates.max(), endpoints.max());
        }
    }
}

// The time loop's own start-up rate solve (generalized alpha without a rate
// state) assembles the condensing operator monolithically on a matrix of the
// monolithic pattern; the condensed run equals the monolithic one.
TEST(CellLocalCondensation, StartUpRateSolveOfACondensingOperator)
{
    ModelOptions o;
    o.kappa = 300.0;
    o.load = 50.0;
    auto mono = build(sub::structuredGrid(ElementType::Triangle3, {.cells = 4}), o);
    o.condensed = true;
    auto cond = build(sub::structuredGrid(ElementType::Triangle3, {.cells = 4}), o);
    RunControl control;
    control.scheme = SchemeKind::GeneralizedAlpha;
    control.dt = 0.05;
    control.steps = 3;
    control.initial_amplitude = 1.0;
    control.without_rate_state = true;
    const auto rm = run(*mono, control);
    const auto rc = run(*cond, control);
    ASSERT_TRUE(rm.success) << rm.message;
    ASSERT_TRUE(rc.success) << rc.message;
    ASSERT_NE(cond->sys->cellLocalCondensation("op"), nullptr);
    EXPECT_EQ(rc.newton, rm.newton);
    const auto endpoints = sequenceDiff(*mono, rc.endpoints, rm.endpoints);
    const auto rates = sequenceDiff(*mono, rc.rates, rm.rates);
    std::printf("[condensed start-up rate] endpoints u %.2e p %.2e z %.2e, rates %.2e\n", endpoints.u, endpoints.p,
                endpoints.z, rates.max());
    EXPECT_LE(endpoints.max(), 1e-10);
    EXPECT_LE(rates.max(), 1e-10);
}

// A configuration the condensed solve cannot take keeps the monolithic solve
// instead of refusing: threaded assembly and an interface term on a retained
// field (resolved at setup).  An eligible
// configuration condenses, with pseudo-transient continuation enabled too
// (CondensedPseudoTransientContinuationEqualsTheMonolithicOne).  Each run
// records which path ran and why; the fall-back gives the monolithic results.
TEST(CellLocalCondensation, IneligibleConfigurationsKeepTheMonolithicSolve)
{
    const auto grid = [] { return sub::structuredGrid(ElementType::Triangle3, {.cells = 4}); };
    ModelOptions o;
    o.kappa = 300.0;
    o.load = 50.0;
    auto mono = build(grid(), o);
    o.condensed = true;
    auto eligible = build(grid(), o);
    auto ptc = build(grid(), o);
    auto threaded_options = o;
    threaded_options.assembly_threads = 2;
    auto threaded = build(grid(), threaded_options);
    ASSERT_NE(eligible->sys->cellLocalCondensation("op"), nullptr);
    EXPECT_EQ(eligible->sys->cellLocalCondensationFallback("op"), "");
    EXPECT_EQ(threaded->sys->cellLocalCondensation("op"), nullptr);
    EXPECT_NE(threaded->sys->cellLocalCondensationFallback("op").find("one assembly thread"), std::string::npos)
        << threaded->sys->cellLocalCondensationFallback("op");
    ASSERT_NE(ptc->sys->cellLocalCondensation("op"), nullptr);
    auto interface_options = o;
    interface_options.interface_term = true;
    auto interface = build(grid(), interface_options);
    EXPECT_EQ(interface->sys->cellLocalCondensation("op"), nullptr);
    EXPECT_NE(interface->sys->cellLocalCondensationFallback("op").find("interface-face or cut-volume"),
              std::string::npos)
        << interface->sys->cellLocalCondensationFallback("op");

    RunControl control;
    control.steps = 3;
    control.initial_amplitude = 4.0;
    auto ptc_control = control;
    ptc_control.pseudo_transient = true;
    const auto rm = run(*mono, control);
    const auto re = run(*eligible, control);
    const auto rt = run(*threaded, control);
    const auto rp = run(*ptc, ptc_control);
    for (const auto* r : {&rm, &re, &rt, &rp}) ASSERT_TRUE(r->success) << r->message;
    EXPECT_NE(eligible->sys->cellLocalCondensation("op"), nullptr);
    EXPECT_NE(ptc->sys->cellLocalCondensation("op"), nullptr);
    EXPECT_EQ(ptc->sys->cellLocalCondensationFallback("op"), "");
    // The condensed runs agree with the monolithic one; the fall-back is it.
    EXPECT_LE(sequenceDiff(*mono, re.endpoints, rm.endpoints).max(), 1e-10);
    EXPECT_LE(sequenceDiff(*mono, rp.endpoints, rm.endpoints).max(), 1e-10);
    EXPECT_EQ(rt.newton, rm.newton);
    EXPECT_EQ(rp.newton, rm.newton);
    EXPECT_LE(sequenceDiff(*mono, rt.endpoints, rm.endpoints).max(), 1e-14);
    std::printf("[condensation fall-back] eligible condenses (endpoint %.2e); threaded: %s (endpoint %.2e); "
                "pseudo-transient enabled condenses (endpoint %.2e)\n",
                sequenceDiff(*mono, re.endpoints, rm.endpoints).max(),
                threaded->sys->cellLocalCondensationFallback("op").c_str(),
                sequenceDiff(*mono, rt.endpoints, rm.endpoints).max(),
                sequenceDiff(*mono, rp.endpoints, rm.endpoints).max());
}

// What is not cell-local is refused at setup (a configuration the condensed
// solve cannot take falls back instead: IneligibleConfigurationsKeepThe
// MonolithicSolve).
TEST(CellLocalCondensation, RefusesFieldsThatAreNotCellLocal)
{
    const auto mesh = [] { return sub::structuredGrid(ElementType::Triangle3, {.cells = 2}); };
    const auto expectRefused = [](const std::function<void()>& f, const std::string& needle) {
        try {
            f();
            ADD_FAILURE() << "not refused (expected '" << needle << "')";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
        }
    };
    ModelOptions o;
    o.condensed = true;
    {
        auto bad = o;
        bad.face_term = true;
        expectRefused([&] { (void)build(mesh(), bad); }, "couples a cell-local field across cells");
    }
    {
        auto bad = o;
        bad.constrain_subscale = true;
        expectRefused([&] { (void)build(mesh(), bad); }, "a constraint holds DOF");
    }
    {
        auto bad = o;
        bad.condense_fields = {2, 1};   // the multiplier has no diagonal block
        expectRefused([&] { (void)build(mesh(), bad); }, "has no diagonal cell block");
    }
    {
        auto bad = o;
        bad.condense_fields = {0};   // u is continuous: its DOFs are shared by cells
        expectRefused([&] { (void)build(mesh(), bad); }, "is not cell-local");
    }
}

namespace {

// Sets an environment variable for the lifetime of the guard and restores the
// previous value afterwards.
class ScopedEnvironment {
public:
    ScopedEnvironment(const char* name, const char* value) : name_(name)
    {
        if (const char* previous = std::getenv(name)) previous_ = std::string(previous);
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ScopedEnvironment(const ScopedEnvironment&) = delete;
    ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;
    ~ScopedEnvironment()
    {
        if (previous_) {
            ::setenv(name_, previous_->c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }

private:
    const char* name_;
    std::optional<std::string> previous_{};
};

} // namespace

// The compiled Jacobian of the model is the derivative of its residual, for the
// reactions kappa u / (1 + |u|^2) and kappa u / sqrt(1 + |u|^2), with per-block
// compiled dispatch and with the fused compiled cell kernel: it equals the
// interpreted Jacobian to round-off and the central difference of the residual.
// Every block's planning tangent compiles, so the install keeps the fused cell
// kernel, and every block assembles compiled. (The root reaction's planning
// tangent once kept a zero summand the form compiler refused; the install then
// fell back to a mixed block set whose colocated tangent kernels computed
// nothing: only the constraint rows were left in the Jacobian.)
TEST(CellLocalCondensation, CompiledJacobianIsTheDerivativeOfTheResidual)
{
    for (const bool root : {false, true}) {
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(std::string(root ? "kappa u / sqrt(1 + |u|^2)" : "kappa u / (1 + |u|^2)") +
                         (fused ? ", fused compiled cell kernel" : ", per-block compiled kernels"));
            const ScopedEnvironment dispatch("SVMP_FE_ENABLE_MONOLITHIC_COMPILED_DISPATCH", fused ? "1" : nullptr);
            ModelOptions o;
            o.kappa = 300.0;
            o.load = 50.0;
            o.root_reaction = root;
            const auto grid = [] {
                return sub::structuredGrid(ElementType::Triangle3, {.cells = 4, .perturbation = 0.15});
            };
            auto m = build(grid(), o);
            auto io = o;
            io.jit = false;
            auto interpreted = build(grid(), io);

            const auto& cells = m->sys->operatorDefinition("op").cells;
            ASSERT_EQ(cells.size(), 1u);
            const auto* fused_kernel = dynamic_cast<const forms::MonolithicCellKernel*>(cells[0].kernel.get());
            EXPECT_NE(fused_kernel, nullptr) << "the install fell back from the fused cell kernel to "
                                             << cells[0].kernel->name();
            EXPECT_EQ(sub::interpretedCellTerms(*m->sys, "op"), "");

            auto previous = initialState(*m, 1.0);
            auto x0 = initialState(*m, 1.5);
            for (const auto i : sub::fieldDofs(*m->sys, m->z)) {
                previous[i] = 0.05 * std::sin(0.7 * static_cast<double>(i));
                x0[i] = 0.08 * std::cos(0.9 * static_cast<double>(i));
            }
            const Stage stage{.m = m.get(), .time = 0.1, .dt = 0.05, .previous = previous};
            const Stage reference{.m = interpreted.get(), .time = 0.1, .dt = 0.05, .previous = previous};
            const auto got = stage.assemble(x0, false);
            const auto want = reference.assemble(x0, false);
            if (fused && fused_kernel != nullptr) {
                EXPECT_TRUE(fused_kernel->hasCompiledDispatch()) << fused_kernel->compileMessage();
            }

            const auto n = m->n;
            double scale = 0.0;
            double difference = 0.0;
            for (std::size_t k = 0; k < n * n; ++k) {
                scale = std::max(scale, std::abs(want.matrix[k]));
                difference = std::max(difference, std::abs(got.matrix[k] - want.matrix[k]));
            }
            // The entries beyond round-off: compiled kernels may fuse a multiply
            // into the add it feeds, so an entry whose terms cancel exactly in
            // the interpreter can keep a rounding error of one product.
            std::size_t nonzeros = 0;
            std::size_t reference_nonzeros = 0;
            for (std::size_t k = 0; k < n * n; ++k) {
                nonzeros += std::abs(got.matrix[k]) > 1e-12 * scale ? 1u : 0u;
                reference_nonzeros += std::abs(want.matrix[k]) > 1e-12 * scale ? 1u : 0u;
            }
            EXPECT_GT(reference_nonzeros, 0u);
            EXPECT_EQ(nonzeros, reference_nonzeros);
            EXPECT_LE(difference, 1e-12 * scale) << "compiled vs interpreted Jacobian";
            double residual_scale = 0.0;
            double residual_difference = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                residual_scale = std::max(residual_scale, std::abs(want.residual[i]));
                residual_difference = std::max(residual_difference, std::abs(got.residual[i] - want.residual[i]));
            }
            EXPECT_LE(residual_difference, 1e-12 * residual_scale) << "compiled vs interpreted residual";

            // The central difference of the compiled residual along a direction
            // of the unconstrained DOFs.
            Vec d(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                if (!m->sys->constraints().isConstrained(static_cast<GlobalIndex>(i))) {
                    d[i] = std::sin(1.3 * static_cast<double>(i) + 0.2);
                }
            }
            Vec Jd(n, 0.0);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) Jd[i] += got.matrix[i * n + j] * d[j];
            double best = 1e300;
            for (const double h : {1e-4, 1e-5, 1e-6}) {
                Vec plus = x0;
                Vec minus = x0;
                for (std::size_t i = 0; i < n; ++i) {
                    plus[i] += h * d[i];
                    minus[i] -= h * d[i];
                }
                const auto rp = stage.assemble(plus, false, false).residual;
                const auto rm = stage.assemble(minus, false, false).residual;
                double error = 0.0;
                double size = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (m->sys->constraints().isConstrained(static_cast<GlobalIndex>(i))) continue;
                    const double fd = (rp[i] - rm[i]) / (2.0 * h);
                    size = std::max(size, std::abs(fd));
                    error = std::max(error, std::abs(fd - Jd[i]));
                }
                best = std::min(best, error / size);
            }
            EXPECT_LE(best, 1e-8) << "compiled Jacobian vs central difference of the residual";
        }
    }
}


} // namespace svmp::FE::timestepping::test
