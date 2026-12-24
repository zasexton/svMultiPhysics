/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// The discrete energy identities of the time integrators (BDF1, BDF2 with its
// endpoint-trapezoidal start, carried-rate generalized-alpha) checked on the
// sequences the TimeLoop produces for a linear system M u' + K u = F(t): a Q1
// mass, a diffusion-reaction stiffness and a time-dependent load on a 3 x 3
// grid.  The right side of each identity is the work minus dissipation
// k [(F, U_*) - (K U_*, U_*)] at the law's stages, from independently
// assembled K and F.

#include <gtest/gtest.h>

#include "Analysis/DiscreteEnergyIdentity.h"
#include "Assembly/GlobalSystemView.h"
#include "Forms/FormExpr.h"
#include "Forms/Forms.h"
#include "Forms/Vocabulary.h"
#include "Math/DenseLinearAlgebra.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/QuadGridTestMesh.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/MultiStageScheme.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <memory>
#include <optional>
#include <vector>

namespace svmp::FE::timestepping::test {

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace analysis = svmp::FE::analysis;

constexpr Real kDiffusion = 0.3;
constexpr Real kReaction = 0.7;

/// The model system and its independently assembled M, K and F(t).
struct LinearModel {
    std::shared_ptr<QuadGridMeshAccess> mesh;
    std::shared_ptr<spaces::H1Space> space;
    std::unique_ptr<systems::FESystem> system;
    FieldId u_id{INVALID_FIELD_ID};
    std::size_t n{0};
    std::vector<Real> mass;        // dense n x n
    std::vector<Real> stiffness;   // dense n x n

    [[nodiscard]] std::vector<Real> load(double time) const
    {
        systems::AssemblyRequest req;
        req.op = "spatial";
        req.want_vector = true;
        const std::vector<Real> zero(n, 0.0);
        systems::SystemStateView state;
        state.time = time;
        state.u = zero;
        assembly::DenseVectorView out(static_cast<GlobalIndex>(n));
        out.zero();
        (void)system->assemble(req, state, nullptr, &out);
        std::vector<Real> f(n);
        for (std::size_t i = 0; i < n; ++i) {
            f[i] = -out.data()[i];   // spatial residual at u = 0 is -F
        }
        return f;
    }

    /// M^{-1} (F(t) - K U): the rate that satisfies the balance at (t, U).
    [[nodiscard]] std::vector<Real> balanceRate(double time, const std::vector<Real>& u) const
    {
        auto rhs = load(time);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                rhs[i] -= stiffness[i * n + j] * u[j];
            }
        }
        const auto lu = math::factor_dense_matrix(mass, n, "mass");
        lu.solve_in_place(rhs);
        return rhs;
    }

    /// (F(t), U) - (K U, U)
    [[nodiscard]] Real work(double time, std::span<const Real> u) const
    {
        const auto f = load(time);
        long double w = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            long double ku = 0.0L;
            for (std::size_t j = 0; j < n; ++j) {
                ku += static_cast<long double>(stiffness[i * n + j]) * u[j];
            }
            w += (static_cast<long double>(f[i]) - ku) * u[i];
        }
        return static_cast<Real>(w);
    }
};

[[nodiscard]] std::unique_ptr<LinearModel> buildModel()
{
    auto model = std::make_unique<LinearModel>();
    model->mesh = std::make_shared<QuadGridMeshAccess>(3, 1);
    model->space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    model->system = std::make_unique<systems::FESystem>(model->mesh);
    auto& sys = *model->system;
    model->u_id = sys.addField(systems::FieldSpec{.name = "u", .space = model->space, .components = 1});
    const auto u = forms::FormExpr::stateField(model->u_id, *model->space, "u");
    const auto v = forms::FormExpr::testFunction(model->u_id, *model->space, "v");
    const auto x = forms::x();
    const auto f = (1.0 + forms::component(x, 0) * forms::component(x, 1)) * forms::exp(-forms::t()) + 0.5;
    const auto spatial = (kDiffusion * forms::inner(forms::grad(u), forms::grad(v)) + kReaction * u * v).dx() -
                         (f * v).dx();
    sys.addOperator("op");
    sys.addOperator("mass");
    sys.addOperator("spatial");
    // Every dt() term is its own top-level integral (VOCABULARY.md, dt row).
    (void)systems::installFormulation(sys, "op", {model->u_id}, (forms::dt(u) * v).dx() + spatial);
    (void)systems::installFormulation(sys, "mass", {model->u_id}, (u * v).dx());
    (void)systems::installFormulation(sys, "spatial", {model->u_id}, spatial);
    systems::SetupInputs inputs;
    inputs.topology_override = model->mesh->topology();
    const systems::SetupOptions setup_options{};
    sys.setup(setup_options, inputs);

    model->n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    const auto n = model->n;
    auto denseMatrix = [&](const char* op) {
        systems::AssemblyRequest req;
        req.op = op;
        req.want_matrix = true;
        const std::vector<Real> zero(n, 0.0);
        systems::SystemStateView state;
        state.u = zero;
        assembly::DenseSystemView out(static_cast<GlobalIndex>(n));
        out.zero();
        (void)sys.assemble(req, state, &out, nullptr);
        std::vector<Real> a(n * n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                a[i * n + j] = out.getMatrixEntry(static_cast<GlobalIndex>(i), static_cast<GlobalIndex>(j));
            }
        }
        return a;
    };
    model->mass = denseMatrix("mass");
    model->stiffness = denseMatrix("spatial");
    return model;
}

struct RecordedRun {
    analysis::EnergyStateSequence sequence;
    std::vector<std::vector<Real>> stage_states;
    std::vector<std::vector<Real>> stage_rates;
    TimeLoopOptions options;
};

[[nodiscard]] RecordedRun runModel(const LinearModel& model, SchemeKind scheme, double dt, int steps,
                                   double rho_inf = 0.5)
{
    auto& sys = *model.system;
    const auto n = model.n;
    const auto coords = q1DofCoordinates(sys, model.u_id, *model.mesh);
    std::vector<Real> u0(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Real x = coords[i][0];
        const Real y = coords[i][1];
        u0[i] = 1.0 + x - 0.5 * y * y + 0.3 * x * y;
    }

    auto factory = createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    TimeLoopOptions scheme_options;
    scheme_options.scheme = scheme;
    scheme_options.generalized_alpha_rho_inf = rho_inf;
    // The scheme carries a rate when its (later-step) law reads rate levels.
    const bool carried_rate = energyLawForStep(scheme_options, 1, dt, dt).deepestLag(EnergyLevelKind::Rate) >= 0;
    auto history = TimeHistory::allocate(*factory, static_cast<GlobalIndex>(n), 2, carried_rate);
    setVectorByDof(history.uPrev(), u0);
    setVectorByDof(history.uPrev2(), u0);
    const auto g0 = model.balanceRate(0.0, u0);
    if (carried_rate) {
        setVectorByDof(history.uDot(), g0);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);

    RecordedRun run;
    run.sequence.states.push_back(u0);
    if (carried_rate) {
        run.sequence.rates.push_back(g0);
    }
    run.options.t0 = 0.0;
    run.options.dt = dt;
    run.options.t_end = dt * steps;
    run.options.max_steps = steps + 2;
    run.options.scheme = scheme;
    run.options.generalized_alpha_rho_inf = rho_inf;
    run.options.newton.residual_op = "op";
    run.options.newton.jacobian_op = "op";
    run.options.newton.max_iterations = 4;
    run.options.newton.abs_tolerance = 1e-14;
    run.options.newton.rel_tolerance = 1e-15;

    TimeLoopCallbacks callbacks;
    callbacks.on_step_accepted = [&](TimeHistory& h) {
        const auto s = h.uPrevSpan();
        run.sequence.states.emplace_back(s.begin(), s.end());
        if (carried_rate) {
            const auto g = h.uDotSpan();
            run.sequence.rates.emplace_back(g.begin(), g.end());
        }
    };
    if (carried_rate) {
        callbacks.on_candidate_stage = [&](const CandidateStageObservation& obs) {
            const auto s = obs.state_vector->localSpan();
            const auto r = obs.rate_vector->localSpan();
            run.stage_states.emplace_back(s.begin(), s.end());
            run.stage_rates.emplace_back(r.begin(), r.end());
        };
    }
    auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, integrator);
    TimeLoop loop(run.options);
    const auto report = loop.run(transient, *factory, *linear, history, callbacks);
    EXPECT_TRUE(report.success);
    EXPECT_EQ(static_cast<int>(run.sequence.states.size()), steps + 1);
    if (!carried_rate) {
        // Endpoint rates from the instantaneous balance (read by the trapezoidal start law).
        for (std::size_t j = 0; j < run.sequence.states.size(); ++j) {
            run.sequence.rates.push_back(model.balanceRate(dt * static_cast<double>(j), run.sequence.states[j]));
        }
    }
    return run;
}

/// The model's mass stated by its quadratic form, q(x) = (M x, x), summed in long double.
[[nodiscard]] analysis::SymmetricQuadraticForm massQuadraticForm(const LinearModel& model)
{
    return [&model](std::span<const Real> x) {
        const auto n = model.n;
        long double sum = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            long double row = 0.0L;
            for (std::size_t j = 0; j < n; ++j) {
                row += static_cast<long double>(model.mass[i * n + j]) * static_cast<long double>(x[j]);
            }
            sum += row * static_cast<long double>(x[i]);
        }
        return static_cast<Real>(sum);
    };
}

/// Evaluate every step of @p run with @p law_for_step; returns the report.  The mass is the model's operator, or
/// @p quadratic when given (the quadratic-form statement of the same mass).
template <class LawForStep>
[[nodiscard]] analysis::EnergyIdentityReport evaluateRun(const LinearModel& model, const RecordedRun& run,
                                                         LawForStep law_for_step,
                                                         const analysis::SymmetricQuadraticForm* quadratic = nullptr)
{
    const auto mass = analysis::denseSymmetricOperator(model.mass, model.n);
    analysis::EnergyIdentityReport report;
    const int steps = static_cast<int>(run.sequence.states.size()) - 1;
    for (int step = 0; step < steps; ++step) {
        const timestepping::DiscreteEnergyLaw law = law_for_step(step);
        Real magnitude = 0.0;
        const Real work = analysis::stageWork(
            law, run.sequence, step, run.options.dt * step,
            [&](double time, std::span<const Real> state) { return model.work(time, state); }, &magnitude);
        analysis::appendEnergyIdentityStep(
            report, quadratic != nullptr
                        ? analysis::evaluateEnergyIdentity(law, run.sequence, step, *quadratic, work, magnitude)
                        : analysis::evaluateEnergyIdentity(law, run.sequence, step, mass, work, magnitude));
    }
    return report;
}

void printReport(const char* label, const analysis::EnergyIdentityReport& report)
{
    for (const auto& s : report.steps) {
        std::printf("[energy] %s step %d E_n=%.6e E_n+1=%.6e D=%.3e lhs=%.6e rhs=%.6e identity=%.2e balance=%.2e\n",
                    label, s.step, s.energy_before, s.energy_after, s.algorithmic_remainder, s.left_side,
                    s.right_side.value_or(0.0), s.identity_defect, s.balance_defect.value_or(-1.0));
    }
}

} // namespace

TEST(DiscreteEnergyIdentity, OneLegLawOfTheBdf2StencilIsTheReportGNorm)
{
    // Constant-step BDF2: E = 1/4(|U1|^2 + |2U1 - U0|^2), D = 1/4|U1 - 2U0 + U_-1|^2 (report identity (7)).
    const double k = 0.25;
    systems::SystemStateView view;
    view.dt = k;
    view.dt_prev = k;
    const auto ctx = systems::BDF2Integrator{}.buildContext(1, view);
    const auto law = oneLegEnergyLaw(*ctx.dt1, k);
    const std::vector<Real> x0{1.5}, x1{-0.25}, x2{0.75};
    analysis::EnergyStateSequence seq;
    seq.states = {x2, x1, x0};
    const auto mass = analysis::denseSymmetricOperator({2.0}, 1);
    const auto step = analysis::evaluateEnergyIdentity(law, seq, 1, mass);
    const auto sq = [](Real a) { return 2.0 * a * a; };
    EXPECT_NEAR(step.energy_after, 0.25 * (sq(x0[0]) + sq(2 * x0[0] - x1[0])), 1e-14);
    EXPECT_NEAR(step.energy_before, 0.25 * (sq(x1[0]) + sq(2 * x1[0] - x2[0])), 1e-14);
    EXPECT_NEAR(step.algorithmic_remainder, 0.25 * sq(x0[0] - 2 * x1[0] + x2[0]), 1e-14);
    EXPECT_LE(step.identity_defect, 1e-15);

    // BDF1: E = 1/2 |U|^2, D = 1/2 |U1 - U0|^2.
    assembly::TimeDerivativeStencil be;
    be.order = 1;
    be.a = {1.0 / k, -1.0 / k};
    const auto law1 = oneLegEnergyLaw(be, k);
    EXPECT_EQ(law1.deepestLag(EnergyLevelKind::State), 1);
    const auto step1 = analysis::evaluateEnergyIdentity(law1, seq, 1, mass);
    EXPECT_NEAR(step1.energy_after, 0.5 * sq(x0[0]), 1e-14);
    EXPECT_NEAR(step1.algorithmic_remainder, 0.5 * sq(x0[0] - x1[0]), 1e-14);

    // Variable-step BDF2 with a step ratio above one has no G-norm law of this form.
    view.dt_prev = 0.5 * k;
    const auto growing = systems::BDF2Integrator{}.buildContext(1, view);
    EXPECT_THROW((void)oneLegEnergyLaw(*growing.dt1, k), InvalidArgumentException);
}

TEST(DiscreteEnergyIdentity, Bdf2WithTrapezoidalStartHoldsOnTheTimeLoopSequence)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const auto model = buildModel();
    for (const double dt : {0.05, 1.0}) {
        const auto run = runModel(*model, SchemeKind::BDF2, dt, 6);
        const auto report = evaluateRun(*model, run, [&](int step) {
            return energyLawForStep(run.options, step, dt, dt);
        });
        printReport(dt < 0.5 ? "bdf2 dt=0.05" : "bdf2 dt=1", report);
        ASSERT_EQ(report.steps.size(), 6u);
        EXPECT_LE(report.max_identity_defect, 1e-12);
        ASSERT_TRUE(report.max_balance_defect.has_value());
        EXPECT_LE(*report.max_balance_defect, 1e-12) << "dt=" << dt;

        // Negative control: the G-norm law of a BDF2 stencil with one weight
        // moved (and the first weight compensating) is a valid identity of the
        // levels but not the energy balance of this run.
        systems::SystemStateView view;
        view.dt = dt;
        view.dt_prev = dt;
        auto stencil = *systems::BDF2Integrator{}.buildContext(1, view).dt1;
        const Real shift = 1e-3 * std::abs(stencil.a[1]);
        stencil.a[0] += shift;
        stencil.a[1] -= shift;
        const auto wrong = evaluateRun(*model, run, [&](int step) {
            return step == 0 ? endpointTrapezoidalEnergyLaw(dt, *startingStepTheta(run.options))
                             : oneLegEnergyLaw(stencil, dt);
        });
        EXPECT_LE(wrong.max_identity_defect, 1e-12);
        EXPECT_GE(*wrong.max_balance_defect, 1e-7) << "dt=" << dt;
        std::printf("[energy] bdf2 dt=%g wrong-weight balance defect %.3e\n", dt, *wrong.max_balance_defect);

        // The same steps with the mass stated by its quadratic form, the statement through which a declared
        // quadratic quantity is evaluated: the starter's pairing, energy and remainder, and every later step's, hold
        // the identity and the balance as well, with nonnegative pairing halves whose difference is the pairing.
        const auto quadratic = massQuadraticForm(*model);
        const auto by_form = evaluateRun(
            *model, run, [&](int step) { return energyLawForStep(run.options, step, dt, dt); }, &quadratic);
        printReport(dt < 0.5 ? "bdf2 q-form dt=0.05" : "bdf2 q-form dt=1", by_form);
        ASSERT_EQ(by_form.steps.size(), 6u);
        EXPECT_LE(by_form.max_identity_defect, 1e-12) << "dt=" << dt;
        ASSERT_TRUE(by_form.max_balance_defect.has_value());
        EXPECT_LE(*by_form.max_balance_defect, 1e-12) << "dt=" << dt;
        for (const auto& step : by_form.steps) {
            SCOPED_TRACE(step.step);
            EXPECT_GE(step.pairing_sum_square, 0.0);
            EXPECT_GE(step.pairing_difference_square, 0.0);
            EXPECT_EQ(step.rate_pairing, step.pairing_sum_square - step.pairing_difference_square);
        }
        const auto& starter = by_form.steps.front();
        EXPECT_EQ(starter.step, 0);
        EXPECT_NEAR(starter.energy_after, report.steps.front().energy_after, 1e-14 * report.steps.front().scale);
        EXPECT_NEAR(starter.rate_pairing, report.steps.front().rate_pairing, 1e-14 * report.steps.front().scale);
    }
}

// The endpoint-trapezoidal law's two pairing weights are the theta step's
// weights times the step, read from the functions the solve reads, at the
// starting step's theta; identity (9) holds only at theta = 1/2, so the law
// refuses every other theta.
TEST(DiscreteEnergyIdentity, EndpointTrapezoidalLawReadsTheThetaStepWeights)
{
    const double dt = 0.1;
    const auto theta = startingStepTheta(schemeOptions(SchemeKind::BDF2));
    ASSERT_TRUE(theta.has_value());
    const auto law = endpointTrapezoidalEnergyLaw(dt, *theta);
    ASSERT_EQ(law.pairing.size(), 2u);
    EXPECT_EQ(bits(law.pairing[0].weight), bits(thetaStepAdditionWeights(*theta).non_time_derivative * Real{dt}));
    EXPECT_EQ(bits(law.pairing[1].weight), bits(thetaStepStageWeights(*theta).non_time_derivative * Real{dt}));
    EXPECT_EQ(bits(law.pairing[0].weight), bits(0.5 * Real{dt}));
    EXPECT_EQ(law.pairing[0].time_fraction, 0.0);
    EXPECT_EQ(law.pairing[1].time_fraction, 1.0);
    // The law of the starting step is this law.
    const auto first = energyLawForStep(schemeOptions(SchemeKind::BDF2), 0, dt, dt);
    EXPECT_EQ(first.name, law.name);
    ASSERT_EQ(first.pairing.size(), 2u);
    EXPECT_EQ(bits(first.pairing[0].weight), bits(law.pairing[0].weight));
    EXPECT_EQ(bits(first.pairing[1].weight), bits(law.pairing[1].weight));
    for (const double other : {0.3, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW((void)endpointTrapezoidalEnergyLaw(dt, other), InvalidArgumentException) << other;
    }
}

// The two statements of where the starting theta step of a BDF2 run
// evaluates its spatial terms agree, both read from the one integration
// source of the run: its two samples have the time fractions of the two
// pairing terms of the energy law it issues for that step, and their weights
// are those terms' weights divided by the step, bit for bit (both read the
// theta step's weight functions).  Every later step's level carries no
// samples.
TEST(DiscreteEnergyIdentity, TheStartingStepsSamplesAreItsEnergyLawsPairingTerms)
{
    const auto options = schemeOptions(SchemeKind::BDF2);
    const auto source = stepIntegrationSource(options);
    for (const double dt : {0.1, 0.05, 1.0}) {
        SCOPED_TRACE(::testing::Message() << "dt = " << dt);
        // The starting step's attempt [0, dt] as the history holds it at the attempt's start.
        TimeHistory history;
        history.setAttemptInterval(dt, dt);
        history.setPrevDt(dt);
        const auto issued = source.energyLaw(history).law;
        ASSERT_TRUE(issued.has_value());
        const auto& law = *issued;
        const auto level = endpointTimeLevel(operatorStageCapabilities(options, 1), operatorStageRecordName(options), 1,
                                             1u, 0u, 0.0, dt, dt);
        const auto samples = source.samples(level, 0);
        ASSERT_EQ(samples.size(), law.pairing.size());
        for (std::size_t k = 0; k < samples.size(); ++k) {
            SCOPED_TRACE(k);
            EXPECT_EQ(bits(samples[k].stage_fraction), bits(law.pairing[k].time_fraction));
            EXPECT_EQ(bits(samples[k].weight), bits(law.pairing[k].weight / Real{dt}));
        }
        EXPECT_TRUE(source.samples(level, 1).empty());
    }
}

TEST(DiscreteEnergyIdentity, BackwardEulerHoldsOnTheTimeLoopSequence)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const auto model = buildModel();
    const double dt = 0.1;
    const auto run = runModel(*model, SchemeKind::BackwardEuler, dt, 5);
    const auto report = evaluateRun(*model, run, [&](int step) { return energyLawForStep(run.options, step, dt, dt); });
    printReport("bdf1 dt=0.1", report);
    EXPECT_LE(report.max_identity_defect, 1e-12);
    EXPECT_LE(*report.max_balance_defect, 1e-12);
}

TEST(DiscreteEnergyIdentity, CarriedRateGeneralizedAlphaHoldsOnTheTimeLoopSequence)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const auto model = buildModel();
    for (const double rho_inf : {0.5, 0.0, 1.0}) {
        for (const double dt : {0.05, 1.0}) {
            const auto run = runModel(*model, SchemeKind::GeneralizedAlpha, dt, 6, rho_inf);
            const auto report = evaluateRun(*model, run, [&](int step) {
                return energyLawForStep(run.options, step, dt, dt);
            });
            char label[64];
            std::snprintf(label, sizeof(label), "ga rho=%.1f dt=%g", rho_inf, dt);
            printReport(label, report);
            ASSERT_EQ(report.steps.size(), 6u);
            EXPECT_LE(report.max_identity_defect, 1e-12) << label;
            EXPECT_LE(*report.max_balance_defect, 1e-12) << label;

            // The law's stage state and rate are the integrator's own.
            ASSERT_EQ(run.stage_states.size(), 6u);
            for (int step = 0; step < 6; ++step) {
                const auto at = static_cast<std::size_t>(step);
                const auto law = energyLawForStep(run.options, step, dt, dt);
                const auto u_star = analysis::combineLevels(law.pairing[0].state, run.sequence, step);
                const auto a_star = analysis::combineLevels(law.pairing[0].rate, run.sequence, step);
                Real du = 0.0, nu = 0.0, da = 0.0, na = 0.0;
                for (std::size_t i = 0; i < model->n; ++i) {
                    du = std::max(du, std::abs(u_star[i] - run.stage_states[at][i]));
                    nu = std::max(nu, std::abs(run.stage_states[at][i]));
                    da = std::max(da, std::abs(a_star[i] - run.stage_rates[at][i]));
                    na = std::max(na, std::abs(run.stage_rates[at][i]));
                }
                EXPECT_LE(du, 1e-12 * nu) << label << " step " << step;
                EXPECT_LE(da, 1e-12 * na) << label << " step " << step;
            }

            // The step integration helper reproduces the TimeLoop's step: its
            // stage map takes the observed stage to the accepted endpoint and
            // carried rate, and its integrator's stencil gives the observed
            // stage rate.
            for (int step = 0; step < 6; ++step) {
                const auto at = static_cast<std::size_t>(step);
                const auto loop_step = stepIntegrationForStep(run.options, step, dt, dt);
                const auto& map = loop_step.stage_map;
                ASSERT_TRUE(map.updates_rate);   // (an identity stage map at rho_inf = 0: alpha_f = 1)
                const auto& u_n = run.sequence.states[at];
                const auto& u_end = run.sequence.states[at + 1];
                const auto& g_n = run.sequence.rates[at];
                const auto& g_end = run.sequence.rates[at + 1];
                const auto& stage = run.stage_states[at];
                const std::vector<Real> zeros(model->n, 0.0);
                const std::array<std::span<const Real>, 2> slots{std::span<const Real>(zeros),
                                                                 std::span<const Real>(zeros)};
                systems::SystemStateView view;
                view.dt = dt;
                view.dt_prev = dt;
                view.u_history = slots;
                const auto dt1 = *loop_step.integrator->buildContext(1, view).dt1;
                ASSERT_TRUE(loop_step.integrator->historySlotStoresRate(2));
                Real e_end = 0.0, e_rate = 0.0, e_stage_rate = 0.0, n_end = 0.0, n_rate = 0.0, n_stage_rate = 0.0;
                for (std::size_t i = 0; i < model->n; ++i) {
                    const Real end = map.stage_scale * stage[i] + map.previous_scale * u_n[i];
                    const Real rate = map.increment_scale * (u_end[i] - u_n[i]) - map.previous_rate_scale * g_n[i];
                    const Real stage_rate = dt1.coeff(0) * stage[i] + dt1.coeff(1) * u_n[i] + dt1.coeff(2) * g_n[i];
                    e_end = std::max(e_end, std::abs(end - u_end[i]));
                    e_rate = std::max(e_rate, std::abs(rate - g_end[i]));
                    e_stage_rate = std::max(e_stage_rate, std::abs(stage_rate - run.stage_rates[at][i]));
                    n_end = std::max(n_end, std::abs(u_end[i]));
                    n_rate = std::max(n_rate, std::abs(g_end[i]));
                    n_stage_rate = std::max(n_stage_rate, std::abs(run.stage_rates[at][i]));
                }
                EXPECT_LE(e_end, 1e-12 * n_end) << label << " step " << step;
                EXPECT_LE(e_rate, 1e-12 * n_rate) << label << " step " << step;
                EXPECT_LE(e_stage_rate, 1e-12 * n_stage_rate) << label << " step " << step;
            }

            // Negative control: a law with d = alpha_f - 1/2 shifted by 1e-3
            // (the other parameters of the family moved with it).
            const auto params = utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
            utils::GeneralizedAlphaFirstOrderParams shifted{
                .alpha_m = 2.0 * (params.alpha_f + 1e-3) - 0.5, .alpha_f = params.alpha_f + 1e-3,
                .gamma = params.alpha_f + 1e-3};
            const auto wrong = evaluateRun(*model, run, [&](int) { return generalizedAlphaEnergyLaw(shifted, dt); });
            EXPECT_GE(std::max(wrong.max_identity_defect, *wrong.max_balance_defect), 1e-7) << label;
            std::printf("[energy] %s shifted-d identity %.3e balance %.3e\n", label, wrong.max_identity_defect,
                        *wrong.max_balance_defect);
        }
    }
}

// ---------------------------------------------------------------------------
// The state view of a converged candidate stage (CandidateStageStateView)
// ---------------------------------------------------------------------------

namespace {

/// The model operator's residual, assembled through @p stage at @p state.
[[nodiscard]] std::vector<Real> residualVector(systems::TransientSystem& stage, const systems::SystemStateView& state,
                                               std::size_t n)
{
    systems::AssemblyRequest req;
    req.op = "op";
    req.want_vector = true;
    assembly::DenseVectorView out(static_cast<GlobalIndex>(n));
    out.zero();
    const auto result = stage.assemble(req, state, nullptr, &out);
    EXPECT_TRUE(result.success) << result.error_message;
    const auto values = out.data().first(n);
    return std::vector<Real>(values.begin(), values.end());
}

/// The largest entry of the model operator's residual, assembled through @p stage at @p state.
[[nodiscard]] Real residualMaximum(systems::TransientSystem& stage, const systems::SystemStateView& state,
                                   std::size_t n)
{
    Real maximum = 0.0;
    for (const Real entry : residualVector(stage, state, n)) {
        maximum = std::max(maximum, std::abs(entry));
    }
    return maximum;
}

/// At each converged attempt of a run of @p scheme with step @p dt to @p t_end: the residual of the model's operator
/// assembled with the attempt's integrator (stepIntegrationForStep of the history's step) at the observation's
/// CandidateStageStateView, and at the same view with the history's own slots in place of the observation's.
struct StageReassembly {
    std::vector<Real> at_view{};
    std::vector<Real> at_history_slots{};
};

[[nodiscard]] StageReassembly reassembleStages(const LinearModel& model, SchemeKind scheme, double dt, double t_end)
{
    auto& sys = *model.system;
    const auto n = model.n;
    const auto coords = q1DofCoordinates(sys, model.u_id, *model.mesh);
    std::vector<Real> u0(n);
    for (std::size_t i = 0; i < n; ++i) {
        u0[i] = 1.0 + coords[i][0] - 0.5 * coords[i][1] * coords[i][1];
    }
    auto factory = createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    TimeLoopOptions options;
    options.t0 = 0.0;
    options.dt = dt;
    options.t_end = t_end;
    options.max_steps = 100;
    options.scheme = scheme;
    options.generalized_alpha_rho_inf = 0.5;
    options.newton.residual_op = "op";
    options.newton.jacobian_op = "op";
    options.newton.max_iterations = 4;
    options.newton.abs_tolerance = 1e-14;
    options.newton.rel_tolerance = 1e-15;
    const bool carried_rate = scheme == SchemeKind::GeneralizedAlpha;
    auto history = TimeHistory::allocate(*factory, static_cast<GlobalIndex>(n), 2, carried_rate);
    setVectorByDof(history.uPrev(), u0);
    setVectorByDof(history.uPrev2(), u0);
    if (carried_rate) {
        setVectorByDof(history.uDot(), model.balanceRate(0.0, u0));
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);

    StageReassembly out;
    TimeLoopCallbacks callbacks;
    callbacks.on_candidate_stage = [&](const CandidateStageObservation& observation) {
        const auto integration = stepIntegrationForStep(options, history.stepIndex(), history.dt(), history.dtPrev());
        systems::TransientSystem stage(sys, integration.integrator);
        const CandidateStageStateView view(observation, history, sys);
        out.at_view.push_back(residualMaximum(stage, view.view(), n));
        auto history_slots = view.view();
        history_slots.u_prev2 = history.uPrev2Span();
        history_slots.u_prev2_vector = &history.uPrev2();
        history_slots.u_history = history.uHistorySpans();
        out.at_history_slots.push_back(residualMaximum(stage, history_slots, n));
    };
    auto integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
    systems::TransientSystem transient(sys, integrator);
    TimeLoop loop(options);
    const auto report = loop.run(transient, *factory, *linear, history, callbacks);
    EXPECT_TRUE(report.success);
    return out;
}

} // namespace

// The view of a converged candidate stage states what its operator read:
// inside the candidate-stage callback, the residual of the operator assembled
// with the attempt's integrator at CandidateStageStateView of the observation
// vanishes at the Newton tolerance, for backward Euler and for generalized
// alpha, on equal steps and with a last step of another length.  Under
// generalized alpha the history no longer holds the start rate in slot 2 at the
// callback, so the same assembly at the history's own slots does not vanish.
TEST(DiscreteEnergyIdentity, CandidateStageStateViewReassemblesTheConvergedStageResidual)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const auto model = buildModel();
    for (const auto scheme : {SchemeKind::BackwardEuler, SchemeKind::GeneralizedAlpha}) {
        for (const double t_end : {0.3, 0.25}) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(scheme) << " to " << t_end);
            const auto stages = reassembleStages(*model, scheme, 0.1, t_end);
            ASSERT_EQ(stages.at_view.size(), 3u);
            for (std::size_t k = 0; k < stages.at_view.size(); ++k) {
                SCOPED_TRACE(k);
                EXPECT_LE(stages.at_view[k], 1e-12);
                if (scheme == SchemeKind::GeneralizedAlpha) {
                    EXPECT_GT(stages.at_history_slots[k], 1e-6);
                } else {
                    EXPECT_EQ(stages.at_history_slots[k], stages.at_view[k]);
                }
            }
        }
    }
}

// The sample views of a level with evaluation samples state what its solve
// read at each sample: at the starting step of a BDF2 run (its theta step),
// the operator's residual assembled at each sample with that sample's
// integrator (StepIntegrationSource::sampleIntegration) at the sample's view
// (the observation's own view at the end sample, CandidateStageStateView's
// sample view at the start state for the start sample) sums to the residual
// the solve drove to the Newton tolerance; either sample alone does not.  The
// sample view takes the sample's state time and state, the bordered values it
// is given and the history's slots, as the own view does.
TEST(DiscreteEnergyIdentity, TheSampleViewsOfAStartingStepReassembleItsSolvedResidual)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const auto model = buildModel();
    auto& sys = *model->system;
    const auto n = model->n;
    const double dt = 0.05;
    const auto run = runModel(*model, SchemeKind::BDF2, dt, 1);
    ASSERT_EQ(run.sequence.states.size(), 2u);

    auto factory = createTestFactory();
    auto history = TimeHistory::allocate(*factory, static_cast<GlobalIndex>(n), 2, false);
    setVectorByDof(history.uPrev(), run.sequence.states[0]);
    setVectorByDof(history.uPrev2(), run.sequence.states[0]);
    setVectorByDof(history.u(), run.sequence.states[1]);
    history.setStepIndex(0);
    history.setTime(0.0);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.primeDtHistory(dt);

    const auto source = stepIntegrationSource(run.options);
    auto level = endpointTimeLevel(operatorStageCapabilities(run.options, 1), operatorStageRecordName(run.options), 1,
                                   1u, 0u, 0.0, dt, dt);
    level.evaluation_samples = source.samples(level, 0);
    ASSERT_EQ(level.evaluation_samples.size(), 2u);
    ASSERT_EQ(systems::ownStageSampleIndex(level), std::optional<std::size_t>{1u});
    CandidateStageObservation observation;
    observation.state_vector = &history.u();
    observation.time_level = level;
    const auto integration = source.sampleIntegration(0);
    ASSERT_EQ(integration.sample_integrators.size(), 2u);

    const CandidateStageStateView end_view(observation, history, sys);
    const std::vector<Real> bordered{};
    const CandidateStageStateView start_view(observation, 0u, history.uPrev(), bordered, history, sys);
    const auto& start = start_view.view();
    const auto& end = end_view.view();
    EXPECT_EQ(bits(start.time), bits(level.evaluation_samples[0].state_time));
    EXPECT_EQ(bits(start.time), bits(0.0));
    EXPECT_EQ(bits(start.dt), bits(dt));
    EXPECT_EQ(bits(start.effective_dt), bits(dt));
    EXPECT_EQ(start.u.data(), history.uPrevSpan().data());
    EXPECT_EQ(start.u_vector, &history.uPrev());
    EXPECT_EQ(start.u_prev.data(), end.u_prev.data());
    EXPECT_EQ(start.u_prev2.data(), end.u_prev2.data());
    EXPECT_EQ(start.u_history.size(), end.u_history.size());
    EXPECT_EQ(bits(start.dt_prev), bits(end.dt_prev));
    EXPECT_TRUE(start.bordered_global_values.empty());
    EXPECT_EQ(bits(end.time), bits(dt));
    EXPECT_EQ(end.u.data(), history.u().localSpan().data());
    EXPECT_THROW((void)CandidateStageStateView(observation, 2u, history.uPrev(), bordered, history, sys),
                 InvalidArgumentException);

    systems::TransientSystem start_stage(sys, integration.sample_integrators[0]);
    systems::TransientSystem end_stage(sys, integration.sample_integrators[1]);
    const auto at_start = residualVector(start_stage, start, n);
    const auto at_end = residualVector(end_stage, end, n);
    Real summed = 0.0;
    Real start_alone = 0.0;
    Real end_alone = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        summed = std::max(summed, std::abs(at_start[i] + at_end[i]));
        start_alone = std::max(start_alone, std::abs(at_start[i]));
        end_alone = std::max(end_alone, std::abs(at_end[i]));
    }
    EXPECT_LE(summed, 1e-12);
    EXPECT_GT(start_alone, 1e-6);
    EXPECT_GT(end_alone, 1e-6);
}

// ---------------------------------------------------------------------------
// The mass stated by its quadratic form (analysis::SymmetricQuadraticForm,
// analysis::quadraticFormPairing)
// ---------------------------------------------------------------------------

// The quadratic-form statement of the mass is the operator statement: on the
// TimeLoop sequences of backward Euler, BDF2 with its start and generalized
// alpha, with q(x) = (M x, x) of the model's mass, every term of each step
// agrees with the operator form within 1e-14 of the step's scale; the two
// halves are nonnegative and their difference is the pairing, and the operator
// form reports no halves.
TEST(DiscreteEnergyIdentity, TheQuadraticFormStatementOfTheMassIsTheOperatorStatement)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const auto model = buildModel();
    const auto mass = analysis::denseSymmetricOperator(model->mass, model->n);
    const auto quadratic = massQuadraticForm(*model);
    const double dt = 0.05;
    for (const auto scheme : {SchemeKind::BackwardEuler, SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
        const auto run = runModel(*model, scheme, dt, 4);
        for (int step = 0; step < 4; ++step) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(scheme) << " step " << step);
            const auto law = energyLawForStep(run.options, step, dt, dt);
            const auto by_operator = analysis::evaluateEnergyIdentity(law, run.sequence, step, mass);
            const auto by_form = analysis::evaluateEnergyIdentity(law, run.sequence, step, quadratic);
            const Real tolerance = 1e-14 * by_operator.scale;
            EXPECT_NEAR(by_form.energy_after, by_operator.energy_after, tolerance);
            EXPECT_NEAR(by_form.energy_before, by_operator.energy_before, tolerance);
            EXPECT_NEAR(by_form.algorithmic_remainder, by_operator.algorithmic_remainder, tolerance);
            EXPECT_NEAR(by_form.left_side, by_operator.left_side, tolerance);
            EXPECT_NEAR(by_form.rate_pairing, by_operator.rate_pairing, tolerance);
            EXPECT_NEAR(by_form.scale, by_operator.scale, tolerance);
            EXPECT_LE(by_form.identity_defect, 1e-12);
            EXPECT_GE(by_form.pairing_sum_square, 0.0);
            EXPECT_GE(by_form.pairing_difference_square, 0.0);
            EXPECT_EQ(by_form.rate_pairing, by_form.pairing_sum_square - by_form.pairing_difference_square);
            EXPECT_EQ(by_operator.pairing_sum_square, 0.0);
            EXPECT_EQ(by_operator.pairing_difference_square, 0.0);
            Real sum_square = 0.0;
            Real difference_square = 0.0;
            for (const auto& term : law.pairing) {
                const auto halves = analysis::quadraticFormPairing(quadratic, term, run.sequence, step);
                sum_square += halves.sum_square;
                difference_square += halves.difference_square;
            }
            EXPECT_EQ(by_form.pairing_sum_square, sum_square);
            EXPECT_EQ(by_form.pairing_difference_square, difference_square);
        }
    }
    EXPECT_THROW((void)analysis::evaluateEnergyIdentity(energyLawForStep(schemeOptions(SchemeKind::BackwardEuler), 0,
                                                                         dt, dt),
                                                        analysis::EnergyStateSequence{{{1.0}, {2.0}}, {}}, 0,
                                                        analysis::SymmetricQuadraticForm{}),
                 InvalidArgumentException);
}

// The polarized pairing of backward Euler's law keeps its round-off at the
// scale of the energies, because the weight is folded into the rate
// combination: on a lumped mass of 2,000 entries in [0.5, 2] at k = 1.25e-3,
// from rest (U^n = 0), after a small change and after a large one, the halves'
// difference is the pairing w (M L, R) formed in long double within
// 8 eps (K(w L) + K(R)), K = q / 2.
TEST(DiscreteEnergyIdentity, ThePolarizedPairingKeepsItsRoundOffAtTheEnergyScale)
{
    constexpr std::size_t n = 2000;
    const double k = 1.25e-3;
    const auto law = energyLawForStep(schemeOptions(SchemeKind::BackwardEuler), 0, k, k);
    ASSERT_EQ(law.pairing.size(), 1u);
    const auto& term = law.pairing.front();
    std::vector<Real> lumped(n);
    std::uint64_t word = 0x9e3779b97f4a7c15ull;
    const auto uniform = [&word] {
        word ^= word << 13u;
        word ^= word >> 7u;
        word ^= word << 17u;
        return static_cast<Real>(word >> 11u) * 0x1.0p-53;
    };
    for (auto& m : lumped) {
        m = 0.5 + 1.5 * uniform();
    }
    const analysis::SymmetricQuadraticForm q = [&](std::span<const Real> x) {
        long double sum = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            sum += static_cast<long double>(lumped[i]) * static_cast<long double>(x[i]) * static_cast<long double>(x[i]);
        }
        return static_cast<Real>(sum);
    };
    struct Case {
        const char* name;
        Real start;
        Real change;
    };
    for (const auto& c : {Case{"from rest", 0.0, 1.0}, Case{"small change", 1.0, 1e-3}, Case{"large change", 1.0, 1.0}}) {
        SCOPED_TRACE(c.name);
        analysis::EnergyStateSequence sequence;
        std::vector<Real> before(n);
        std::vector<Real> after(n);
        for (std::size_t i = 0; i < n; ++i) {
            before[i] = c.start * (uniform() - 0.5);
            after[i] = before[i] + c.change * (uniform() - 0.5);
        }
        sequence.states = {before, after};
        const auto halves = analysis::quadraticFormPairing(q, term, sequence, 0);
        EXPECT_GE(halves.sum_square, 0.0);
        EXPECT_GE(halves.difference_square, 0.0);
        // The pairing of the law's own coefficients, formed in long double.
        const auto rate = analysis::combineLevels(term.rate, sequence, 0);
        auto scaled_rate = rate;
        long double exact = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            long double l = 0.0L;
            for (const auto& level : term.rate) {
                const auto& v = level.level.lag == 0 ? after : before;
                l += static_cast<long double>(level.coefficient) * static_cast<long double>(v[i]);
            }
            exact += static_cast<long double>(term.weight) * static_cast<long double>(lumped[i]) * l *
                     static_cast<long double>(after[i]);
            scaled_rate[i] = term.weight * rate[i];
        }
        const Real bound = 8.0 * std::numeric_limits<Real>::epsilon() * 0.5 * (q(scaled_rate) + q(after));
        EXPECT_LE(std::abs(static_cast<long double>(halves.sum_square - halves.difference_square) - exact), bound);
    }
}

// ---------------------------------------------------------------------------
// The one loop over a law's samples (analysis::lawSampleSum)
// ---------------------------------------------------------------------------

namespace {

[[nodiscard]] std::uint64_t realBits(double value)
{
    return std::bit_cast<std::uint64_t>(value);
}

/// The laws this file evaluates: backward Euler, BDF2's start and its one-leg step, generalized-alpha.
[[nodiscard]] std::vector<DiscreteEnergyLaw> fileLaws(double step)
{
    return {energyLawForStep(schemeOptions(SchemeKind::BackwardEuler), 0, step, step),
            energyLawForStep(schemeOptions(SchemeKind::BDF2), 0, step, step),
            energyLawForStep(schemeOptions(SchemeKind::BDF2), 1, step, step),
            energyLawForStep(schemeOptions(SchemeKind::GeneralizedAlpha, 0.5), 1, step, step)};
}

/// The value function of the step-sum comparisons: smooth in time, distinct per term, never -0.0.
[[nodiscard]] Real sampleOf(const EnergyPairingTerm& term, double time)
{
    return std::sin(3.0 * time) + 0.25 * term.time_fraction + 1.5;
}

} // namespace

// The polarized pairing keeps its round-off at the energy scale under every law of this file, not only backward
// Euler's: on a lumped mass of 2,000 entries in [0.5, 2] at k = 1.25e-3, each pairing term of backward Euler, the
// BDF2 start, its one-leg step and generalized alpha (rho_inf 0.5, whose term pairs a combination of carried rates
// with a blend of states) gives halves whose difference is the term's pairing w (M L, R), formed in long double from
// the term's own levels, within 8 eps (K(w L) + K(R)), K = q / 2; from rest (every earlier state and rate zero), after
// a small change and after a large one.
TEST(DiscreteEnergyIdentity, ThePolarizedPairingOfEveryLawKeepsItsRoundOffAtTheEnergyScale)
{
    constexpr std::size_t n = 2000;
    const double k = 1.25e-3;
    std::vector<Real> lumped(n);
    std::uint64_t word = 0x2545f4914f6cdd1dull;
    const auto uniform = [&word] {
        word ^= word << 13u;
        word ^= word >> 7u;
        word ^= word << 17u;
        return static_cast<Real>(word >> 11u) * 0x1.0p-53;
    };
    for (auto& m : lumped) {
        m = 0.5 + 1.5 * uniform();
    }
    const analysis::SymmetricQuadraticForm q = [&](std::span<const Real> x) {
        long double sum = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            sum += static_cast<long double>(lumped[i]) * static_cast<long double>(x[i]) * static_cast<long double>(x[i]);
        }
        return static_cast<Real>(sum);
    };
    struct Case {
        const char* name;
        Real start;
        Real change;
    };
    std::size_t terms = 0u;
    bool rate_levels = false;
    for (const auto& law : fileLaws(k)) {
        for (const auto& c : {Case{"from rest", 0.0, 1.0}, Case{"small change", 1.0, 1e-3}, Case{"large change", 1.0, 1.0}}) {
            SCOPED_TRACE(::testing::Message() << law.name << ", " << c.name);
            // Levels n-1, n, n+1 of the states and the rates; the step is 1, so lags 2, 1, 0 index 0, 1, 2.
            analysis::EnergyStateSequence sequence;
            sequence.states.assign(3u, std::vector<Real>(n));
            sequence.rates.assign(3u, std::vector<Real>(n));
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t level = 0; level < 2u; ++level) {
                    sequence.states[level][i] = c.start * (uniform() - 0.5);
                    sequence.rates[level][i] = c.start * (uniform() - 0.5);
                }
                sequence.states[2][i] = sequence.states[1][i] + c.change * (uniform() - 0.5);
                sequence.rates[2][i] = sequence.rates[1][i] + c.change * (uniform() - 0.5) / k;
            }
            const int step = 1;
            for (const auto& term : law.pairing) {
                const auto halves = analysis::quadraticFormPairing(q, term, sequence, step);
                EXPECT_GE(halves.sum_square, 0.0);
                EXPECT_GE(halves.difference_square, 0.0);
                const auto level_value = [&](const EnergyLevelTerm& level, std::size_t i) {
                    rate_levels = rate_levels || level.level.kind == EnergyLevelKind::Rate;
                    const auto& vectors =
                        level.level.kind == EnergyLevelKind::Rate ? sequence.rates : sequence.states;
                    return static_cast<long double>(level.coefficient) *
                           static_cast<long double>(vectors[static_cast<std::size_t>(step + 1 - level.level.lag)][i]);
                };
                long double exact = 0.0L;
                for (std::size_t i = 0; i < n; ++i) {
                    long double l = 0.0L;
                    for (const auto& level : term.rate) {
                        l += level_value(level, i);
                    }
                    long double r = 0.0L;
                    for (const auto& level : term.state) {
                        r += level_value(level, i);
                    }
                    exact += static_cast<long double>(term.weight) * static_cast<long double>(lumped[i]) * l * r;
                }
                auto scaled_rate = analysis::combineLevels(term.rate, sequence, step);
                for (auto& value : scaled_rate) {
                    value *= term.weight;
                }
                const auto state = analysis::combineLevels(term.state, sequence, step);
                const Real bound = 8.0 * std::numeric_limits<Real>::epsilon() * 0.5 * (q(scaled_rate) + q(state));
                EXPECT_LE(std::abs(static_cast<long double>(halves.sum_square - halves.difference_square) - exact),
                          bound);
                ++terms;
            }
        }
    }
    // Backward Euler 1, the BDF2 start 2, its one-leg step 1, generalized alpha 1 term, three cases each.
    EXPECT_EQ(terms, 15u);
    EXPECT_TRUE(rate_levels) << "no law of this file pairs a carried rate";
}

// StepSum is the stage-work loop as it was written before lawSampleSum (a sum from 0.0 in pairing order of w_t v_t,
// and of |w_t v_t| for the magnitude), bit for bit, on the four laws of this file.
TEST(LawSampleSum, StepSumIsTheStageWorkLoopBitForBit)
{
    for (const double step : {1e-3, 0.05, 0.1, 1.0 / 3.0, 7.0}) {
        for (const auto& law : fileLaws(step)) {
            const double start = 0.75;
            Real total = 0.0;
            Real absolute = 0.0;
            for (const auto& term : law.pairing) {
                const Real value = sampleOf(term, start + static_cast<double>(term.time_fraction) * law.step);
                total += term.weight * value;
                absolute += std::abs(term.weight * value);
            }
            Real magnitude = -1.0;
            const Real sum = analysis::lawSampleSum(law, start, analysis::LawSampleWeighting::StepSum, sampleOf,
                                                    &magnitude);
            EXPECT_EQ(realBits(sum), realBits(total)) << law.name << " step " << step;
            EXPECT_EQ(realBits(magnitude), realBits(absolute)) << law.name << " step " << step;
        }
    }
}

// The step mean of backward Euler's law is the value at the end of the step, bit for bit, read once.
TEST(LawSampleSum, StepMeanOfBackwardEulersLawIsTheEndValue)
{
    for (const double step : {1e-3, 0.05, 0.1, 1.0 / 3.0, 7.0}) {
        const auto law = energyLawForStep(schemeOptions(SchemeKind::BackwardEuler), 0, step, step);
        for (const double value : {0.0, -0.0, 1e-310, -2.5, 3.14, 1.7e308}) {
            int calls = 0;
            double read_at = std::numeric_limits<double>::quiet_NaN();
            const Real mean = analysis::lawSampleSum(law, 2.0, analysis::LawSampleWeighting::StepMean,
                                                     [&](const EnergyPairingTerm&, double time) {
                                                         ++calls;
                                                         read_at = time;
                                                         return value;
                                                     });
            EXPECT_EQ(realBits(mean), realBits(value)) << step << " " << value;
            EXPECT_EQ(calls, 1);
            EXPECT_EQ(realBits(read_at), realBits(2.0 + step));
        }
    }
}

// A one-term product of -0.0 stays -0.0, a law without pairing terms gives +0.0; the step means of BDF2's start and
// of the generalized-alpha law; the two refusals.
TEST(LawSampleSum, SignedZerosEmptyLawsOtherLawsAndRefusals)
{
    const auto backward_euler = energyLawForStep(schemeOptions(SchemeKind::BackwardEuler), 0, 0.1, 0.1);
    const auto minus_zero = [](const EnergyPairingTerm&, double) { return -0.0; };
    EXPECT_TRUE(std::signbit(
        analysis::lawSampleSum(backward_euler, 0.0, analysis::LawSampleWeighting::StepSum, minus_zero)));
    EXPECT_TRUE(std::signbit(
        analysis::lawSampleSum(backward_euler, 0.0, analysis::LawSampleWeighting::StepMean, minus_zero)));
    DiscreteEnergyLaw empty;
    empty.step = 0.1;
    for (const auto weighting : {analysis::LawSampleWeighting::StepSum, analysis::LawSampleWeighting::StepMean}) {
        const Real sum = analysis::lawSampleSum(empty, 0.0, weighting, minus_zero);
        EXPECT_EQ(sum, 0.0);
        EXPECT_FALSE(std::signbit(sum));
    }

    const double k = 0.2;
    const double start = 1.0;
    const auto linear = [](const EnergyPairingTerm&, double time) { return 3.0 * time - 1.0; };
    const auto starter = energyLawForStep(schemeOptions(SchemeKind::BDF2), 0, k, k);
    EXPECT_NEAR(analysis::lawSampleSum(starter, start, analysis::LawSampleWeighting::StepMean, linear),
                0.5 * (3.0 * start - 1.0) + 0.5 * (3.0 * (start + k) - 1.0), 1e-14);
    const auto params = utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    const auto alpha = energyLawForStep(schemeOptions(SchemeKind::GeneralizedAlpha, 0.5), 1, k, k);
    EXPECT_NEAR(analysis::lawSampleSum(alpha, start, analysis::LawSampleWeighting::StepMean, linear),
                3.0 * (start + params.alpha_f * k) - 1.0, 1e-14);

    try {
        (void)analysis::lawSampleSum(backward_euler, 0.0, analysis::LawSampleWeighting::StepSum, {});
        ADD_FAILURE() << "an empty value function is accepted";
    } catch (const InvalidArgumentException& error) {
        EXPECT_NE(std::string(error.what()).find("lawSampleSum: no value function"), std::string::npos)
            << error.what();
    }
    for (const double step : {0.0, -0.1, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        auto law = backward_euler;
        law.step = step;
        try {
            (void)analysis::lawSampleSum(law, 0.0, analysis::LawSampleWeighting::StepMean, minus_zero);
            ADD_FAILURE() << "a step mean over the step " << step << " is accepted";
        } catch (const InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find("lawSampleSum: the step mean needs a finite positive step"),
                      std::string::npos)
                << error.what();
        }
        EXPECT_NO_THROW((void)analysis::lawSampleSum(law, 0.0, analysis::LawSampleWeighting::StepSum, minus_zero));
    }
}

// The step mean of a law sampled at its stages is the law's quadrature of the sampled rate: under generalized alpha
// (one pairing term at the stage fraction alpha_f of weight k) the mean of a value read at the term's stage, here a
// polynomial rate of the stage time, is that value at t_n + alpha_f k, bit for bit and read once, for every rho_inf
// and step; the step sum is k times it.  Under the BDF2 starter (its start and end samples, weights k/2) the mean of
// a linear rate is its exact step mean, and the sum is the trapezoidal rule of the rate.
TEST(LawSampleSum, TheStepMeanOfALawSampledAtItsStagesIsItsQuadratureOfTheRate)
{
    const auto rate = [](double time) { return 3.0 * time * time - time + 0.5; };
    std::size_t laws = 0u;
    for (const double rho_inf : {0.0, 0.25, 0.5, 1.0}) {
        const auto params = utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
        for (const double k : {1e-3, 0.05, 1.0 / 3.0, 7.0}) {
            SCOPED_TRACE(::testing::Message() << "rho_inf " << rho_inf << " k " << k);
            const auto law = energyLawForStep(schemeOptions(SchemeKind::GeneralizedAlpha, rho_inf), 1, k, k);
            ASSERT_EQ(law.pairing.size(), 1u);
            const auto& term = law.pairing.front();
            EXPECT_EQ(realBits(term.time_fraction), realBits(params.alpha_f));
            const double start = 0.75;
            const double stage_time = start + static_cast<double>(term.time_fraction) * law.step;
            int calls = 0;
            double read_at = std::numeric_limits<double>::quiet_NaN();
            const auto at_stage = [&](const EnergyPairingTerm&, double time) {
                ++calls;
                read_at = time;
                return rate(time);
            };
            const Real mean = analysis::lawSampleSum(law, start, analysis::LawSampleWeighting::StepMean, at_stage);
            EXPECT_EQ(calls, 1);
            EXPECT_EQ(realBits(read_at), realBits(stage_time));
            EXPECT_EQ(realBits(mean), realBits((term.weight / static_cast<Real>(law.step)) * rate(stage_time)));
            EXPECT_EQ(realBits(term.weight / static_cast<Real>(law.step)), realBits(1.0));
            EXPECT_EQ(realBits(mean), realBits(rate(stage_time)));
            const Real sum = analysis::lawSampleSum(law, start, analysis::LawSampleWeighting::StepSum, at_stage);
            EXPECT_EQ(realBits(sum), realBits(term.weight * rate(stage_time)));
            ++laws;
        }
    }
    EXPECT_EQ(laws, 16u);

    const auto linear = [](const EnergyPairingTerm&, double time) { return 2.0 * time - 0.25; };
    for (const double k : {1e-3, 0.05, 1.0 / 3.0, 7.0}) {
        SCOPED_TRACE(k);
        const auto starter = energyLawForStep(schemeOptions(SchemeKind::BDF2), 0, k, k);
        ASSERT_EQ(starter.pairing.size(), 2u);
        const double start = 0.75;
        const double exact_mean = 2.0 * (start + 0.5 * k) - 0.25;
        const Real mean = analysis::lawSampleSum(starter, start, analysis::LawSampleWeighting::StepMean, linear);
        EXPECT_NEAR(mean, exact_mean, 4.0 * std::numeric_limits<Real>::epsilon() * std::abs(exact_mean));
        const Real sum = analysis::lawSampleSum(starter, start, analysis::LawSampleWeighting::StepSum, linear);
        EXPECT_NEAR(sum, k * exact_mean, 8.0 * std::numeric_limits<Real>::epsilon() * std::abs(k * exact_mean));
    }
}

} // namespace svmp::FE::timestepping::test
