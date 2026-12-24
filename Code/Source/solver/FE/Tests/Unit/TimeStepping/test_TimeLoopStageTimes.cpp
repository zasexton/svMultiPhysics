/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/AssemblyContext.h"
#include "Assembly/AssemblyKernel.h"
#include "Assembly/TimeIntegrationContext.h"
#include "Constraints/DirichletBC.h"
#include "Core/FEException.h"
#include "Core/Types.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/Forms.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/CollocationMethods.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/GeneratedState.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/VSVO_BDF_Controller.h"
#include "TimeStepping/NewmarkBeta.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using svmp::FE::ElementType;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;

namespace ts_test = svmp::FE::timestepping::test;

namespace {

struct ContextSnapshot {
    double time{0.0};
    double dt{0.0};
    double time_weight{1.0};
    double non_time_weight{1.0};
    std::vector<double> dt1{};
    bool matrix{}, vector{};
};

bool sameSnapshot(const ContextSnapshot& a, const ContextSnapshot& b, double tol)
{
    if (a.time != b.time || a.matrix != b.matrix || a.vector != b.vector) return false;
    if (std::abs(a.dt - b.dt) > tol) return false;
    if (std::abs(a.time_weight - b.time_weight) > tol) return false;
    if (std::abs(a.non_time_weight - b.non_time_weight) > tol) return false;
    if (a.dt1.size() != b.dt1.size()) return false;
    for (std::size_t i = 0; i < a.dt1.size(); ++i) {
        if (std::abs(a.dt1[i] - b.dt1[i]) > 1e-12) return false;
    }
    return true;
}

struct RecordedContexts {
    std::vector<ContextSnapshot> snapshots{};
};

class RecordingKernel final : public svmp::FE::assembly::AssemblyKernel {
public:
    RecordingKernel(std::shared_ptr<svmp::FE::assembly::AssemblyKernel> inner, RecordedContexts* out)
        : inner_(std::move(inner))
        , out_(out)
    {
        if (!inner_) {
            throw std::runtime_error("RecordingKernel: inner is null");
        }
        if (!out_) {
            throw std::runtime_error("RecordingKernel: out is null");
        }
    }

    [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData() const override
    {
        return inner_->getRequiredData();
    }

    [[nodiscard]] svmp::FE::assembly::MaterialStateSpec materialStateSpec() const noexcept override
    {
        return inner_->materialStateSpec();
    }

    [[nodiscard]] std::vector<svmp::FE::params::Spec> parameterSpecs() const override
    {
        return inner_->parameterSpecs();
    }

    [[nodiscard]] int maxTemporalDerivativeOrder() const noexcept override
    {
        return inner_->maxTemporalDerivativeOrder();
    }

    [[nodiscard]] bool hasCell() const noexcept override { return inner_->hasCell(); }
    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return inner_->hasBoundaryFace(); }
    [[nodiscard]] bool hasInteriorFace() const noexcept override { return inner_->hasInteriorFace(); }

    void computeCell(const svmp::FE::assembly::AssemblyContext& ctx,
                     svmp::FE::assembly::KernelOutput& output) override
    {
        inner_->computeCell(ctx, output);

        const auto* ti = ctx.timeIntegrationContext();
        if (!ti) {
            return;
        }

        ContextSnapshot snap;
        snap.matrix = output.has_matrix;
        snap.vector = output.has_vector;
        snap.time = static_cast<double>(ctx.time());
        snap.dt = static_cast<double>(ctx.timeStep());
        snap.time_weight = static_cast<double>(ti->time_derivative_term_weight);
        snap.non_time_weight = static_cast<double>(ti->non_time_derivative_term_weight);
        if (ti->dt1) {
            snap.dt1.reserve(ti->dt1->a.size());
            for (const auto coeff : ti->dt1->a) {
                snap.dt1.push_back(static_cast<double>(coeff));
            }
        }

        constexpr double tol = 1e-15;
        for (const auto& existing : out_->snapshots) {
            if (sameSnapshot(existing, snap, tol)) {
                return;
            }
        }
        out_->snapshots.push_back(std::move(snap));
    }

    void computeBoundaryFace(const svmp::FE::assembly::AssemblyContext& ctx,
                             int boundary_marker,
                             svmp::FE::assembly::KernelOutput& output) override
    {
        inner_->computeBoundaryFace(ctx, boundary_marker, output);
    }

    void computeInteriorFace(const svmp::FE::assembly::AssemblyContext& ctx_minus,
                             const svmp::FE::assembly::AssemblyContext& ctx_plus,
                             svmp::FE::assembly::KernelOutput& output_minus,
                             svmp::FE::assembly::KernelOutput& output_plus,
                             svmp::FE::assembly::KernelOutput& coupling_minus_plus,
                             svmp::FE::assembly::KernelOutput& coupling_plus_minus) override
    {
        inner_->computeInteriorFace(ctx_minus, ctx_plus, output_minus, output_plus, coupling_minus_plus, coupling_plus_minus);
    }

    [[nodiscard]] std::string name() const override
    {
        return "Recording(" + inner_->name() + ")";
    }

private:
    std::shared_ptr<svmp::FE::assembly::AssemblyKernel> inner_{};
    RecordedContexts* out_{nullptr};
};

struct RunResult {
    RecordedContexts ctxs;
    std::vector<Real> final_u;
    std::vector<double> accepted_steps;
};

RunResult runOneStep(svmp::FE::timestepping::SchemeKind scheme,
                     double dt,
                     double lambda,
                     std::function<void(svmp::FE::timestepping::TimeLoopOptions&)> configure_opts = {},
                     std::optional<double> previous_step = std::nullopt,
                     const svmp::FE::timestepping::TimeLoopCallbacks& callbacks = {},
                     std::function<void(svmp::FE::systems::FESystem&)> add_constraints = {},
                     std::vector<Real> u0 = {1.0, -0.5, 0.25, 2.0},
                     std::shared_ptr<svmp::FE::forms::test::SingleTetraMeshAccess> mesh_access = {})
{
    RunResult out;

    auto mesh = mesh_access ? std::move(mesh_access)
                            : std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto form = (svmp::FE::forms::dt(u) * v + (u * v) * static_cast<Real>(lambda)).dx();

    svmp::FE::forms::FormCompiler compiler;
    auto ir = compiler.compileResidual(form);
    auto inner_kernel = std::make_shared<svmp::FE::forms::NonlinearFormKernel>(std::move(ir), svmp::FE::forms::ADMode::Forward);
    auto kernel = std::make_shared<RecordingKernel>(inner_kernel, &out.ctxs);
    sys.addCellKernel("op", u_field, u_field, kernel);

    if (add_constraints) add_constraints(sys);
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = ts_test::singleTetraTopology();
    sys.setup({}, inputs);
    EXPECT_TRUE(sys.isSetup());

    auto integrator = std::make_shared<svmp::FE::systems::BackwardDifferenceIntegrator>();
    svmp::FE::systems::TransientSystem transient(sys, integrator);

    auto factory = ts_test::createTestFactory();
    if (!factory) {
        ADD_FAILURE() << "Eigen backend not available; enable FE_ENABLE_EIGEN for TimeStepping tests";
        return out;
    }
    auto linear = factory->createLinearSolver(ts_test::directSolve());
    EXPECT_NE(linear.get(), nullptr);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    auto history = svmp::FE::timestepping::TimeHistory::allocate(*factory, n_dofs, /*history_depth=*/3);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        ts_test::setVectorByDof(history.uPrevK(k), u0);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(previous_step.value_or(dt));

    svmp::FE::timestepping::TimeLoopOptions opts;
    opts.t0 = 0.0;
    opts.t_end = dt;
    opts.dt = dt;
    opts.max_steps = 10;
    opts.scheme = scheme;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 10;
    opts.newton.abs_tolerance = 1e-12;
    opts.newton.rel_tolerance = 0.0;
    if (configure_opts) {
        configure_opts(opts);
    }

    svmp::FE::timestepping::TimeLoop loop(opts);
    const auto rep = loop.run(transient, *factory, *linear, history, callbacks);
    EXPECT_TRUE(rep.success) << rep.message;
    EXPECT_EQ(rep.final_time, opts.t_end);

    out.final_u = ts_test::getVectorByDof(history.uPrev());
    out.accepted_steps.assign(history.dtHistory().begin(), history.dtHistory().end());
    return out;
}

const ContextSnapshot* findSnapshot(const RecordedContexts& ctxs,
                                    double time,
                                    double time_weight,
                                    double non_time_weight,
                                    double tol = 1e-14)
{
    for (const auto& s : ctxs.snapshots) {
        if (std::abs(s.time - time) > tol) continue;
        if (std::abs(s.time_weight - time_weight) > tol) continue;
        if (std::abs(s.non_time_weight - non_time_weight) > tol) continue;
        return &s;
    }
    return nullptr;
}

} // namespace

TEST(TimeLoopStageTimes, RadauCollocationAssemblesAndConstrainsAtTheSelectedTerminalEpoch)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "Requires the Eigen backend";
#endif
    namespace ts = svmp::FE::timestepping;
    constexpr double start = 0.001, end = 0.01, dt = end - start;
    ASSERT_NE(start + dt, end);
    const auto method = ts::collocation::buildCollocationMethod(ts::collocation::CollocationFamily::RadauIIA, 2);
    const double interior = start + method.c.front() * dt;
    for (const auto strategy : {ts::CollocationSolveStrategy::StageGaussSeidel,
                                ts::CollocationSolveStrategy::Monolithic}) {
        SCOPED_TRACE(static_cast<int>(strategy));
        std::vector<double> solve_times, accepted_times, constraint_times;
        ts::TimeLoopCallbacks callbacks;
        callbacks.on_before_physics_solve = [&](const auto& h, double time, double increment) {
            solve_times.push_back(time);
            if (h.time() == start) EXPECT_EQ(increment, dt);
            return true;
        };
        callbacks.on_step_accepted = [&](auto& h) {
            accepted_times.push_back(h.time());
            if (h.time() == end) EXPECT_EQ(h.dtPrev(), dt);
        };
        const auto configure = [&](auto& opts) {
            opts.t_end = end;
            opts.collocation_solve = strategy;
            opts.collocation_max_outer_iterations = 4;
            opts.step_controller = std::make_shared<ts::SimpleStepController>(
                ts::SimpleStepControllerOptions{.max_dt = end, .increase_factor = 10., .target_newton_iterations = 100});
        };
        const auto constrain = [&](auto& sys) {
            sys.addConstraint(std::make_unique<svmp::FE::constraints::DirichletBC>(
                std::vector<GlobalIndex>{0}, std::vector<std::array<double, 3>>{{0., 0., 0.}},
                [&](double, double, double, double time) {
                    constraint_times.push_back(time);
                    return time > end ? 1.0 : 0.0;
                }, 0.));
        };
        const auto result = runOneStep(ts::SchemeKind::DG1, start, 1., configure, {}, callbacks, constrain, {0., 0., 0., 0.});
        EXPECT_EQ(solve_times, (std::vector<double>{start, end}));
        EXPECT_EQ(accepted_times, solve_times);
        EXPECT_NE(std::find(constraint_times.begin(), constraint_times.end(), end), constraint_times.end());
        EXPECT_NE(std::find(constraint_times.begin(), constraint_times.end(), interior), constraint_times.end());
        EXPECT_EQ(std::find(constraint_times.begin(), constraint_times.end(), start + dt), constraint_times.end());
        ASSERT_EQ(result.final_u.size(), 4u);
        EXPECT_EQ(result.final_u.front(), 0.);
        for (const double expected_time : {interior, end}) {
            bool residual = false, jacobian = false;
            for (const auto& stage : result.ctxs.snapshots) {
                if (stage.dt != dt) continue;
                ASSERT_EQ(stage.dt1.size(), 1u);
                EXPECT_EQ(stage.dt1.front(), 1. / dt);
                EXPECT_TRUE(stage.time == end || stage.time == interior) << stage.time;
                if (stage.time == expected_time) {
                    residual |= stage.vector;
                    jacobian |= stage.matrix;
                }
            }
            EXPECT_TRUE(residual) << expected_time;
            EXPECT_TRUE(jacobian) << expected_time;
        }
    }
}

TEST(TimeLoopStageTimes, GeneralizedAlphaUsesAlphaFStageTime)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const double dt = 0.1;
    const double lambda = 1.0;

    auto res = runOneStep(svmp::FE::timestepping::SchemeKind::GeneralizedAlpha,
                          dt,
                          lambda,
                          [](svmp::FE::timestepping::TimeLoopOptions& o) {
                              // rho_inf=1 => alpha_f=1/(1+rho_inf)=0.5 (1st-order generalized-alpha)
                              o.generalized_alpha_rho_inf = 1.0;
                          });

    ASSERT_FALSE(res.ctxs.snapshots.empty());
    const double expected_stage_time = 0.5 * dt;

    const bool saw_stage_time = std::any_of(res.ctxs.snapshots.begin(),
                                            res.ctxs.snapshots.end(),
                                            [&](const ContextSnapshot& s) {
                                                return std::abs(s.time - expected_stage_time) <= 1e-14;
                                            });
    EXPECT_TRUE(saw_stage_time);
}

TEST(TimeLoopStageTimes, TRBDF2UsesExpectedStageTimesAndWeights)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const double dt = 0.2;
    const double gamma = 0.25;
    const double lambda = 1.0;
    const double dt1 = gamma * dt;
    const double dt2 = dt - dt1;
    const double previous_step = 0.3;

    auto res = runOneStep(svmp::FE::timestepping::SchemeKind::TRBDF2,
                          dt,
                          lambda,
                          [&](svmp::FE::timestepping::TimeLoopOptions& o) {
                              o.trbdf2_gamma = gamma;
                          }, previous_step);

    ASSERT_FALSE(res.ctxs.snapshots.empty());
    ASSERT_GE(res.accepted_steps.size(), 2u);
    EXPECT_DOUBLE_EQ(res.accepted_steps[0], dt);
    EXPECT_DOUBLE_EQ(res.accepted_steps[1], previous_step);

    // Stage 1 TR split: current non-time term weight is 0.5 at t + dt1.
    const auto* stage1 = findSnapshot(res.ctxs, /*time=*/dt1, /*time_weight=*/1.0, /*non_time_weight=*/0.5);
    ASSERT_NE(stage1, nullptr);
    ASSERT_EQ(stage1->dt1.size(), 2u);
    EXPECT_NEAR(stage1->dt, dt1, 1e-14);
    EXPECT_NEAR(stage1->dt1[0], 1.0 / dt1, 1e-14);
    EXPECT_NEAR(stage1->dt1[1], -1.0 / dt1, 1e-14);

    // Stage 2 BDF2 step over dt2 on [t+dt1, t+dt]: dt1 weights should match the variable-step BDF2 stencil.
    const auto* stage2 = findSnapshot(res.ctxs, /*time=*/dt, /*time_weight=*/1.0, /*non_time_weight=*/1.0);
    ASSERT_NE(stage2, nullptr);
    ASSERT_EQ(stage2->dt1.size(), 3u);
    EXPECT_NEAR(stage2->dt, dt2, 1e-14);

    const double r = dt2 / dt1;
    const double inv_dt2 = 1.0 / dt2;
    EXPECT_NEAR(stage2->dt1[0], ((1.0 + 2.0 * r) / (1.0 + r)) * inv_dt2, 1e-12);
    EXPECT_NEAR(stage2->dt1[1], (-(1.0 + r)) * inv_dt2, 1e-12);
    EXPECT_NEAR(stage2->dt1[2], ((r * r) / (1.0 + r)) * inv_dt2, 1e-12);
}

// The time semantics of the stage solve of each scheme: the stage time t(),
// the physical step deltat() and deltat_eff(), which the assembly kernels
// and the JIT evaluate as 1/|a0| of the dt(.) stencil.
TEST(TimeLoopStageTimes, StageTimeStepAndEffectiveStepPerScheme)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using svmp::FE::timestepping::SchemeKind;
    using svmp::FE::timestepping::TimeLoopOptions;
    const double dt = 0.1;
    // Generalized-alpha (first order): alpha_m = (3 - rho)/(2 (1 + rho)),
    // alpha_f = 1/(1 + rho), gamma = 1/2 + alpha_m - alpha_f.
    const auto alpha = [](double rho_inf) {
        const double alpha_m = (3.0 - rho_inf) / (2.0 * (1.0 + rho_inf));
        const double alpha_f = 1.0 / (1.0 + rho_inf);
        const double gamma = 0.5 + alpha_m - alpha_f;
        return std::array<double, 3>{alpha_m, alpha_f, gamma};
    };
    const auto ga05 = alpha(0.5);
    const auto ga10 = alpha(1.0);

    struct Row {
        const char* name;
        SchemeKind scheme;
        std::function<void(TimeLoopOptions&)> configure;
        double stage_time;
        double effective_dt;
    };
    const std::vector<Row> table = {
        {"backward Euler", SchemeKind::BackwardEuler, {}, dt, dt},
        // The first BDF2 step is a backward Euler step (the start-up).
        {"BDF2, first step", SchemeKind::BDF2, {}, dt, dt},
        {"theta = 0.5", SchemeKind::ThetaMethod, [](TimeLoopOptions& o) { o.theta = 0.5; }, dt, dt},
        {"generalized-alpha rho_inf = 0.5", SchemeKind::GeneralizedAlpha,
         [](TimeLoopOptions& o) { o.generalized_alpha_rho_inf = 0.5; },
         ga05[1] * dt, ga05[2] * ga05[1] * dt / ga05[0]},
        {"generalized-alpha rho_inf = 1", SchemeKind::GeneralizedAlpha,
         [](TimeLoopOptions& o) { o.generalized_alpha_rho_inf = 1.0; },
         ga10[1] * dt, ga10[2] * ga10[1] * dt / ga10[0]},
    };
    EXPECT_NEAR(table[3].effective_dt, 0.5333333333333333 * dt, 1e-15);

    for (const auto& row : table) {
        SCOPED_TRACE(row.name);
        const auto res = runOneStep(row.scheme, dt, /*lambda=*/1.0, row.configure);
        const auto stage = std::find_if(res.ctxs.snapshots.begin(), res.ctxs.snapshots.end(),
                                        [&](const ContextSnapshot& s) {
                                            return std::abs(s.time - row.stage_time) <= 1e-14 && !s.dt1.empty();
                                        });
        ASSERT_NE(stage, res.ctxs.snapshots.end());
        EXPECT_NEAR(stage->dt, dt, 1e-15);
        EXPECT_NEAR(1.0 / std::abs(stage->dt1[0]), row.effective_dt, 1e-14);
    }
}

// The clock of every converged attempt as the time loop hands it to
// on_candidate_stage, bit for bit.  A run from t = 1 to 1.25 with dt = 0.1
// takes steps of 0.1, 0.1 and the remainder 0.04999999999999982: the state
// time of its first step minus the start is 0.10000000000000009, not dt, and
// its third step has the generalized-alpha coordinates of unequal successive
// steps.  A run from 0.2 to 0.9 ends at the requested end 0.9, while
// 0.2 + 0.7 rounds to 0.8999999999999999; with alpha_f = 1 the stage is that
// end.  BDF2, whose first step is the Crank-Nicolson starter, and VSVO-BDF
// have no candidate stage, and the loop refuses an observer for them.
TEST(TimeLoopStageTimes, CandidateStageClockKeepsItsBits)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using svmp::FE::timestepping::SchemeKind;
    using svmp::FE::timestepping::TimeLoopOptions;
    using Coordinates = std::array<std::uint64_t, 3>; // alpha_f, alpha_m, gamma
    struct Clock {
        std::uint64_t start{0u};
        std::uint64_t end{0u};
        std::uint64_t state{0u};
        std::uint64_t rate{0u};
        std::uint64_t dt{0u};
        std::optional<Coordinates> coordinates{};
        bool operator==(const Clock&) const = default;
    };
    const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
    const auto observe = [&](SchemeKind scheme, double t0, double t_end, double dt,
                             std::optional<double> rho_inf) {
        std::vector<Clock> clocks;
        svmp::FE::timestepping::TimeLoopCallbacks callbacks;
        callbacks.on_candidate_stage =
            [&](const svmp::FE::timestepping::CandidateStageObservation& observation) {
                const auto& stage = observation.time_level;
                EXPECT_EQ(stage.prospective_accepted_step, clocks.size() + 1u);
                EXPECT_EQ(stage.prospective_attempt, 0u);
                Clock clock{bits(stage.step_start_time), bits(stage.step_end_time),
                            bits(stage.state_time), bits(stage.rate_time), bits(stage.dt),
                            std::nullopt};
                // The issued parameter list is (alpha_m, alpha_f, gamma, dt).
                if (!stage.integrator_parameters.empty()) {
                    clock.coordinates = Coordinates{bits(stage.integrator_parameters.at(1).second),
                                                    bits(stage.integrator_parameters.at(0).second),
                                                    bits(stage.integrator_parameters.at(2).second)};
                }
                clocks.push_back(clock);
            };
        (void)runOneStep(scheme, dt, /*lambda=*/1.0,
                         [&](TimeLoopOptions& opts) {
                             opts.t0 = t0;
                             opts.t_end = t_end;
                             if (rho_inf.has_value()) {
                                 opts.generalized_alpha_rho_inf = *rho_inf;
                             }
                             if (scheme == SchemeKind::VSVO_BDF) {
                                 svmp::FE::timestepping::VSVO_BDF_ControllerOptions controller;
                                 controller.abs_tol = 1.0e3;
                                 controller.rel_tol = 1.0e3;
                                 controller.max_order = 2;
                                 opts.step_controller =
                                     std::make_shared<svmp::FE::timestepping::VSVO_BDF_Controller>(
                                         controller);
                             }
                         },
                         std::nullopt, callbacks);
        return clocks;
    };

    constexpr std::uint64_t one = 0x3ff0000000000000u;
    constexpr std::uint64_t t11 = 0x3ff199999999999au;       // 1.1
    constexpr std::uint64_t t12 = 0x3ff3333333333334u;       // 1.2000000000000002
    constexpr std::uint64_t t125 = 0x3ff4000000000000u;      // 1.25
    constexpr std::uint64_t tenth = 0x3fb999999999999au;     // 0.1
    constexpr std::uint64_t remainder = 0x3fa9999999999980u; // 0.04999999999999982
    constexpr Coordinates rho_half{0x3fe5555555555555u, 0x3feaaaaaaaaaaaabu, 0x3fe5555555555557u};
    constexpr Coordinates rho_half_shorter{0x3fe5555555555555u, 0x3feb6db6db6db6ddu,
                                           0x3fe6db6db6db6db9u};
    constexpr Coordinates rho_zero{one, 0x3ff8000000000000u, one};
    constexpr Coordinates rho_zero_shorter{one, 0x3ff5555555555552u, one};

    {
        SCOPED_TRACE("backward Euler from t = 1");
        const auto clocks = observe(SchemeKind::BackwardEuler, 1.0, 1.25, 0.1, std::nullopt);
        const std::vector<Clock> expected{
            {one, t11, t11, t11, tenth, std::nullopt},
            {t11, t12, t12, t12, tenth, std::nullopt},
            {t12, t125, t125, t125, remainder, std::nullopt},
        };
        EXPECT_EQ(clocks, expected);
        ASSERT_FALSE(clocks.empty());
        EXPECT_EQ(bits(std::bit_cast<double>(clocks[0].state) - std::bit_cast<double>(clocks[0].start)),
                  0x3fb99999999999a0u);
    }
    {
        SCOPED_TRACE("generalized-alpha rho_inf = 0.5 from t = 1");
        const auto clocks = observe(SchemeKind::GeneralizedAlpha, 1.0, 1.25, 0.1, 0.5);
        const std::vector<Clock> expected{
            {one, t11, 0x3ff1111111111111u, 0x3ff1555555555555u, tenth, rho_half},
            {t11, t12, 0x3ff2aaaaaaaaaaabu, 0x3ff2eeeeeeeeeeefu, tenth, rho_half},
            {t12, t125, 0x3ff3bbbbbbbbbbbcu, 0x3ff3e2be2be2be2cu, remainder, rho_half_shorter},
        };
        EXPECT_EQ(clocks, expected);
    }
    {
        SCOPED_TRACE("generalized-alpha rho_inf = 0 (alpha_f = 1) from t = 1");
        const auto clocks = observe(SchemeKind::GeneralizedAlpha, 1.0, 1.25, 0.1, 0.0);
        const std::vector<Clock> expected{
            {one, t11, t11, 0x3ff2666666666666u, tenth, rho_zero},
            {t11, t12, t12, t125, tenth, rho_zero},
            {t12, t125, t125, 0x3ff4444444444444u, remainder, rho_zero_shorter},
        };
        EXPECT_EQ(clocks, expected);
    }
    constexpr std::uint64_t t02 = 0x3fc999999999999au; // 0.2
    constexpr std::uint64_t t09 = 0x3feccccccccccccdu; // 0.9, not 0x3feccccccccccccc
    constexpr std::uint64_t t07 = 0x3fe6666666666666u; // 0.7
    {
        SCOPED_TRACE("backward Euler from 0.2 to 0.9");
        const auto clocks = observe(SchemeKind::BackwardEuler, 0.2, 0.9, 1.0, std::nullopt);
        EXPECT_EQ(clocks, (std::vector<Clock>{{t02, t09, t09, t09, t07, std::nullopt}}));
    }
    {
        SCOPED_TRACE("generalized-alpha alpha_f = 1 from 0.2 to 0.9");
        const auto clocks = observe(SchemeKind::GeneralizedAlpha, 0.2, 0.9, 1.0, 0.0);
        EXPECT_EQ(clocks,
                  (std::vector<Clock>{{t02, t09, t09, 0x3ff3ffffffffffffu, t07, rho_zero}}));
    }
    for (const auto scheme : {SchemeKind::BDF2, SchemeKind::VSVO_BDF}) {
        SCOPED_TRACE(scheme == SchemeKind::BDF2 ? "BDF2" : "VSVO-BDF");
        EXPECT_THROW((void)observe(scheme, 1.0, 1.25, 0.1, std::nullopt),
                     svmp::FE::NotImplementedException);
    }
}

// The time loop issues one time level with each candidate-stage observation.
// The level is the level body of the issuing site on the site's operands
// (endpointTimeLevel for Backward Euler and DG0, generalizedAlphaTimeLevel
// for first-order generalized-alpha), with the run's capability row and
// record name from the one table, plus the three members only an observation
// has: the operator's first-derivative stencil, the stage geometry stamp and
// the derivative fields.  The loose observation members hold the same values.
namespace {

namespace issued_level {

namespace ts = svmp::FE::timestepping;
namespace systems = svmp::FE::systems;

using ts_test::bits;
using ts_test::realWords;
using ts_test::RevisionTrackingSingleTetraMeshAccess;
using ts_test::schemeOptions;

/// Eight distinct revision words for the single tetrahedron that tracks
/// revisions, and the stage geometry stamp they make.
constexpr std::array<std::uint64_t, 8> kRevisionWords{{0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u}};
constexpr systems::OperatorStageGeometryMetadata kTrackedStamp{
    .geometry_revision = kRevisionWords[0],
    .topology_revision = kRevisionWords[1],
    .ownership_revision = kRevisionWords[2],
    .numbering_revision = kRevisionWords[3],
    .field_layout_revision = kRevisionWords[4],
    .label_revision = kRevisionWords[5],
    .active_configuration_epoch = kRevisionWords[6],
    .coordinate_configuration_key = kRevisionWords[7],
};

struct IssuedStage {
    ts::CandidateStageObservation observation{};  ///< vector pointers cleared after the callback
    /// captureOperatorStageGeometry(system.meshAccess()) taken inside the callback, when the mesh tracks revisions.
    std::optional<systems::OperatorStageGeometryMetadata> live_stamp{};
};

/// Every candidate stage of a run of the one-field model from t0 to t_end with step dt.
std::vector<IssuedStage> issuedStages(ts::SchemeKind scheme, double t0, double t_end, double dt, double rho_inf,
                                      std::shared_ptr<svmp::FE::forms::test::SingleTetraMeshAccess> mesh = {})
{
    std::vector<IssuedStage> stages;
    const systems::FESystem* system = nullptr;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& stage) {
        IssuedStage issued{stage, std::nullopt};
        issued.observation.state_vector = nullptr;
        issued.observation.rate_vector = nullptr;
        if (system == nullptr) {
            ADD_FAILURE() << "the system was not recorded before the run";
        } else if (system->meshAccess().revisionTrackingAvailable()) {
            issued.live_stamp = systems::record_support::captureOperatorStageGeometry(system->meshAccess());
        }
        stages.push_back(std::move(issued));
    };
    (void)runOneStep(
        scheme, dt, /*lambda=*/1.0,
        [&](ts::TimeLoopOptions& opts) {
            opts.t0 = t0;
            opts.t_end = t_end;
            opts.generalized_alpha_rho_inf = rho_inf;
        },
        std::nullopt, callbacks,
        // Runs before setup; it only records the system the callback reads the mesh access from.
        [&](systems::FESystem& sys) { system = &sys; }, {1.0, -0.5, 0.25, 2.0}, std::move(mesh));
    return stages;
}

/// The part of a level that a level body sets: the level without the three
/// members only an observation adds.
systems::OperatorStageMeasurementMetadata bodyPart(systems::OperatorStageMeasurementMetadata level)
{
    level.rate_stencil.reset();
    level.expected_stage_geometry.reset();
    level.derivative_fields.clear();
    return level;
}

/// The first-derivative stencil @p integrator builds for a step of length @p dt.
svmp::FE::assembly::TimeDerivativeStencil integratorStencil(const systems::TimeIntegrator& integrator, double dt)
{
    const std::vector<Real> zeros(4u, Real{0.0});
    const std::array<std::span<const Real>, 2> history{std::span<const Real>(zeros), std::span<const Real>(zeros)};
    systems::SystemStateView view;
    view.dt = dt;
    view.effective_dt = dt;
    view.u_history = history;
    const auto context = integrator.buildContext(/*max_time_derivative_order=*/1, view);
    EXPECT_TRUE(context.dt1.has_value());
    return context.dt1.value_or(svmp::FE::assembly::TimeDerivativeStencil{});
}

/// The step deltat_eff() takes when @p integrator builds its context for a step of length @p dt
/// (assembly::effectiveTimeStep on that context).
Real integratorEffectiveStep(const systems::TimeIntegrator& integrator, double dt)
{
    const std::vector<Real> zeros(4u, Real{0.0});
    const std::array<std::span<const Real>, 2> history{std::span<const Real>(zeros), std::span<const Real>(zeros)};
    systems::SystemStateView view;
    view.dt = dt;
    view.effective_dt = dt;
    view.u_history = history;
    const auto context = integrator.buildContext(/*max_time_derivative_order=*/1, view);
    return svmp::FE::assembly::effectiveTimeStep(&context, dt);
}

/// The residual ((deltat_eff() - w) v) dx of a one-field system, assembled at a step of length @p dt with
/// @p integrator through the solve's assembly path (systems::TransientSystem::assemble, which builds the
/// integrator's context from the view and installs it).  A second operator holds dt(u), so the system's
/// temporal order is one.
std::vector<Real> effectiveStepResidual(std::shared_ptr<const systems::TimeIntegrator> integrator, double dt,
                                        Real w)
{
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    systems::FESystem sys(mesh);
    const auto u_id = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("probe");
    sys.addOperator("rate");
    const auto u = forms::FormExpr::stateField(u_id, *space, "u");
    const auto v = forms::FormExpr::testFunction(u_id, *space, "v");
    (void)systems::installFormulation(
        sys, "probe", {u_id}, ((forms::FormExpr::effectiveTimeStep() - forms::FormExpr::constant(w)) * v).dx());
    (void)systems::installFormulation(sys, "rate", {u_id}, (forms::dt(u) * v).dx());
    systems::SetupInputs inputs;
    inputs.topology_override = ts_test::singleTetraTopology();
    sys.setup({}, inputs);

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    const std::vector<Real> values(n, 1.0), previous(n, 0.5), rate(n, 0.25);
    const std::array<std::span<const Real>, 2> history{previous, rate};
    systems::SystemStateView state;
    // The solve's view carries the history's step, the level's dt.
    state.dt = dt;
    state.dt_prev = dt;
    state.u = values;
    state.u_prev = previous;
    state.u_prev2 = rate;
    state.u_history = history;
    systems::TransientSystem transient(sys, std::move(integrator));
    systems::AssemblyRequest req;
    req.op = "probe";
    req.want_vector = true;
    svmp::FE::assembly::DenseVectorView residual(static_cast<GlobalIndex>(n));
    (void)transient.assemble(req, state, nullptr, &residual);
    std::vector<Real> entries(n);
    for (std::size_t i = 0; i < n; ++i) {
        entries[i] = residual[static_cast<GlobalIndex>(i)];
    }
    return entries;
}

/// The step of @p level checked against the integrator that solved it: operatorStageEffectiveTimeStep is
/// the integrator's 1/|a_0| at the level's step bit for bit, and deltat_eff() assembled through the solve's
/// path equals it exactly (every entry of the probe zero; two steps that differ would subtract exactly to a
/// nonzero difference).
void expectOperatorEffectiveStep(const systems::OperatorStageMeasurementMetadata& level,
                                 const std::shared_ptr<const systems::TimeIntegrator>& integrator)
{
    const Real effective = systems::operatorStageEffectiveTimeStep(level);
    EXPECT_EQ(bits(effective), bits(integratorEffectiveStep(*integrator, level.dt)));
    for (const Real entry : effectiveStepResidual(integrator, level.dt, effective)) {
        EXPECT_EQ(entry, Real{0.0});
    }
}

} // namespace issued_level

} // namespace

TEST(TimeLoopStageTimes, IssuesTheEndpointLevelBodyForBackwardEulerAndDG0)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using namespace issued_level;
    struct Interval {
        double t0;
        double t_end;
        double dt;
        std::size_t stages;
    };
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0}) {
        const bool backward_euler = scheme == ts::SchemeKind::BackwardEuler;
        SCOPED_TRACE(backward_euler ? "backward Euler" : "DG0");
        const auto options = schemeOptions(scheme, 0.5);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        const auto record_name = ts::operatorStageRecordName(options);
        // The table rows of the two schemes that share this site (OD-F1-1 (b)): DG0 is observed only.
        EXPECT_EQ(record_name, backward_euler ? "BackwardEuler" : "DG0");
        EXPECT_TRUE(capabilities.observation_available);
        EXPECT_EQ(capabilities.endpoint_stage, backward_euler);
        EXPECT_FALSE(capabilities.exact_capture_required);
        EXPECT_EQ(capabilities.endpoint_work_eligible, backward_euler);

        for (const auto& interval : {Interval{1.0, 1.25, 0.1, 3u}, Interval{0.2, 0.9, 1.0, 1u}}) {
            SCOPED_TRACE("from t = " + std::to_string(interval.t0));
            const auto stages = issuedStages(scheme, interval.t0, interval.t_end, interval.dt, 0.5);
            ASSERT_EQ(stages.size(), interval.stages);
            for (const auto& issued : stages) {
                const auto& level = issued.observation.time_level;
                // The endpoint body on the operands the site holds: the order, step, attempt, t, solve_time, dt.
                const auto body = bodyPart(level);
                const auto expected = ts::endpointTimeLevel(capabilities, record_name, 1,
                                                            level.prospective_accepted_step, level.prospective_attempt,
                                                            level.step_start_time, level.step_end_time, level.dt);
                EXPECT_EQ(body, expected);
                EXPECT_EQ(realWords(body), realWords(expected));
                // The endpoint shape, which DG0 has without certifying an endpoint stage.
                EXPECT_TRUE(level.integrator_parameters.empty());
                EXPECT_EQ(level.stage_fraction, 1.0);
                EXPECT_EQ(level.rate_fraction, 1.0);
                EXPECT_EQ(bits(level.state_time), bits(level.step_end_time));
                EXPECT_EQ(bits(level.rate_stencil_time), bits(level.state_time - level.step_start_time));
                const auto identities = systems::operatorStageTimeIdentities(level, 64.0);
                EXPECT_TRUE(identities.finite_times && identities.positive_step && identities.stage_fraction &&
                            identities.shape && identities.end_time && identities.state_time &&
                            identities.rate_time && identities.rate_stencil_time);
                // What only the observation has: the integrator's dt1 and, on a mesh that does
                // not track revisions, no stamp.
                ASSERT_TRUE(level.rate_stencil.has_value());
                EXPECT_TRUE(*level.rate_stencil ==
                            integratorStencil(systems::BackwardDifferenceIntegrator{}, level.dt));
                EXPECT_FALSE(level.expected_stage_geometry.has_value());
                EXPECT_FALSE(issued.live_stamp.has_value());
                // The step deltat_eff() takes at the level: the solving integrator's 1/|a_0|.
                expectOperatorEffectiveStep(level, std::make_shared<systems::BackwardDifferenceIntegrator>());
            }
            if (interval.t0 == 1.0) {
                // The F0.3 clock: 1.1 - 1 is not the step 0.1, and 1/|a_0| is.
                EXPECT_EQ(bits(stages.front().observation.time_level.rate_stencil_time), 0x3fb99999999999a0u);
                EXPECT_EQ(bits(systems::operatorStageEffectiveTimeStep(stages.front().observation.time_level)),
                          0x3fb999999999999au);
            }
        }
    }
    // A level without a stencil, or with a stencil whose a_0 is zero, states its step as its rate-stencil time.
    systems::OperatorStageMeasurementMetadata bare;
    bare.rate_stencil_time = 0.25;
    EXPECT_EQ(bits(systems::operatorStageEffectiveTimeStep(bare)), bits(0.25));
    bare.rate_stencil = svmp::FE::assembly::TimeDerivativeStencil{.order = 1, .a = {Real{0.0}, Real{-4.0}}};
    EXPECT_EQ(bits(systems::operatorStageEffectiveTimeStep(bare)), bits(0.25));
    bare.rate_stencil = svmp::FE::assembly::TimeDerivativeStencil{.order = 1, .a = {Real{-8.0}, Real{8.0}}};
    EXPECT_EQ(bits(systems::operatorStageEffectiveTimeStep(bare)), bits(0.125));
}

TEST(TimeLoopStageTimes, IssuesTheParameterLevelBodyForGeneralizedAlpha)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using namespace issued_level;
    for (const double rho_inf : {0.5, 0.0}) {
        SCOPED_TRACE("rho_inf = " + std::to_string(rho_inf));
        const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, rho_inf);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        const auto record_name = ts::operatorStageRecordName(options);
        EXPECT_EQ(record_name, "GeneralizedAlphaFirstOrder");
        EXPECT_TRUE(capabilities.observation_available);
        EXPECT_FALSE(capabilities.endpoint_stage);
        EXPECT_TRUE(capabilities.exact_capture_required);
        EXPECT_FALSE(capabilities.endpoint_work_eligible);

        // Three steps from t = 1: two of 0.1 and a shorter remainder, whose parameters are nonuniform.
        const auto stages = issuedStages(ts::SchemeKind::GeneralizedAlpha, 1.0, 1.25, 0.1, rho_inf);
        ASSERT_EQ(stages.size(), 3u);
        double previous_step = 0.0;
        for (std::size_t i = 0; i < stages.size(); ++i) {
            SCOPED_TRACE("step " + std::to_string(i + 1u));
            const auto& level = stages[i].observation.time_level;
            ASSERT_EQ(level.integrator_parameters.size(), 4u);
            // The operands the site holds: the step's parameters (the issued alpha_m, alpha_f, gamma) and its
            // stage times.
            const ts::utils::GeneralizedAlphaFirstOrderParams params{
                .alpha_m = level.integrator_parameters[0].second,
                .alpha_f = level.integrator_parameters[1].second,
                .gamma = level.integrator_parameters[2].second,
            };
            // They are the carried-rate rule's: the rate continues from the second step on.
            EXPECT_TRUE(params == ts::utils::generalizedAlphaFirstOrderForAttempt(rho_inf, /*continuing_rate=*/i > 0u,
                                                                                previous_step, level.dt));
            previous_step = level.dt;
            const double start = level.step_start_time;
            const double end = level.step_end_time;
            const double dt = level.dt;
            const auto body = bodyPart(level);
            const auto expected = ts::generalizedAlphaTimeLevel(
                capabilities, record_name, params, 1, level.prospective_accepted_step, level.prospective_attempt,
                start, end, dt,
                ts::utils::stageCoordinateTime(params.alpha_f, start, dt, end),
                ts::utils::stageCoordinateTime(params.alpha_m, start, dt, end));
            EXPECT_EQ(body, expected);
            EXPECT_EQ(realWords(body), realWords(expected));
            // The row and the name are the table's GA outputs; exact capture also at alpha_f = 1.
            EXPECT_TRUE(level.capabilities == capabilities);
            EXPECT_EQ(level.scheme_name, record_name);
            ASSERT_EQ(level.integrator_parameters.size(), 4u);
            EXPECT_EQ(bits(level.stage_fraction), bits(params.alpha_f));
            EXPECT_EQ(bits(level.rate_fraction), bits(params.alpha_m));
            if (rho_inf == 0.0) {
                EXPECT_EQ(level.stage_fraction, 1.0);
                EXPECT_EQ(bits(level.state_time), bits(end));
            }
            const auto identities = systems::operatorStageTimeIdentities(level, 64.0);
            EXPECT_TRUE(identities.finite_times && identities.positive_step && identities.stage_fraction &&
                        identities.shape && identities.end_time && identities.state_time &&
                        identities.rate_time && identities.rate_stencil_time);
            // The operator's own dt1: the stage integrator with the step's parameters, the injected rate in slot 2.
            ASSERT_TRUE(level.rate_stencil.has_value());
            const ts::GeneralizedAlphaFirstOrderIntegrator stage_integrator(
                ts::GeneralizedAlphaFirstOrderIntegratorOptions{
                    .alpha_m = params.alpha_m,
                    .alpha_f = params.alpha_f,
                    .gamma = params.gamma,
                    .history_rate_order = 0,
                });
            EXPECT_TRUE(*level.rate_stencil == integratorStencil(stage_integrator, dt));
            EXPECT_FALSE(level.expected_stage_geometry.has_value());
            EXPECT_FALSE(stages[i].live_stamp.has_value());
            // The step deltat_eff() takes at the level: the stage integrator's 1/|a_0|.
            expectOperatorEffectiveStep(level, std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
                                                   ts::GeneralizedAlphaFirstOrderIntegratorOptions{
                                                       .alpha_m = params.alpha_m,
                                                       .alpha_f = params.alpha_f,
                                                       .gamma = params.gamma,
                                                       .history_rate_order = 0,
                                                   }));
        }
    }
}

TEST(TimeLoopStageTimes, IssuedLevelCarriesTheLiveStageGeometryStamp)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using namespace issued_level;
    for (const auto scheme :
         {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0, ts::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(std::string(ts::operatorStageRecordName(schemeOptions(scheme, 0.5))));
        const auto stages = issuedStages(scheme, 1.0, 1.25, 0.1, 0.5,
                                         std::make_shared<RevisionTrackingSingleTetraMeshAccess>(kRevisionWords));
        ASSERT_EQ(stages.size(), 3u);
        for (const auto& issued : stages) {
            const auto& level = issued.observation.time_level;
            // The capture function's stamp of the live mesh, word for word.
            ASSERT_TRUE(issued.live_stamp.has_value());
            ASSERT_TRUE(level.expected_stage_geometry.has_value());
            EXPECT_EQ(*level.expected_stage_geometry, *issued.live_stamp);
            EXPECT_EQ(*level.expected_stage_geometry, kTrackedStamp);
        }
    }
}

// previousSolution(k) reads history slot k.  The first-order generalized-alpha
// stage solve keeps the injected rate u_dot^n in slot 2, and the second-order
// generalized-alpha and Newmark solves keep their scheme constants in slots 1
// and 2.  A form that would read such a slot is refused at assembly, with the
// integrator named; the other slots are accepted.
TEST(TimeLoopStageTimes, PreviousSolutionOfAnInjectedHistorySlotIsRefused)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;
    namespace ts = svmp::FE::timestepping;
    // The message of the refusal, empty when the residual assembles.
    const auto assembleWith = [](int history_slot, int dt_order,
                                 std::shared_ptr<const systems::TimeIntegrator> integrator) {
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
        systems::FESystem sys(mesh);
        const auto u_id = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
        sys.addOperator("op");
        const auto u = forms::FormExpr::stateField(u_id, *space, "u");
        const auto v = forms::FormExpr::testFunction(u_id, *space, "v");
        const auto residual =
            ((forms::dt(u, dt_order) + u - forms::FormExpr::previousSolution(history_slot)) * v).dx();
        (void)systems::installFormulation(sys, "op", {u_id}, residual);
        systems::SetupInputs inputs;
        inputs.topology_override = ts_test::singleTetraTopology();
        sys.setup({}, inputs);

        const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
        const std::vector<Real> values(n, 1.0), previous(n, 0.5), rate(n, 0.25), older(n, 0.125);
        const std::array<std::span<const Real>, 3> history{previous, rate, older};
        systems::SystemStateView state;
        state.dt = 0.1;
        state.dt_prev = 0.1;
        state.u = values;
        state.u_prev = previous;
        state.u_prev2 = rate;
        state.u_history = history;
        systems::TransientSystem transient(sys, std::move(integrator));
        systems::AssemblyRequest req;
        req.op = "op";
        req.want_vector = true;
        svmp::FE::assembly::DenseVectorView R(static_cast<GlobalIndex>(n));
        try {
            (void)transient.assemble(req, state, nullptr, &R);
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
        return std::string{};
    };

    const auto generalized_alpha = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = 5.0 / 6.0, .alpha_f = 2.0 / 3.0, .gamma = 2.0 / 3.0, .history_rate_order = 0});
    EXPECT_EQ(assembleWith(1, 1, generalized_alpha), "");
    const auto refused = assembleWith(2, 1, generalized_alpha);
    EXPECT_NE(refused.find("previousSolution(2)"), std::string::npos) << refused;
    EXPECT_NE(refused.find("GeneralizedAlpha(1stOrder)"), std::string::npos) << refused;

    EXPECT_EQ(assembleWith(2, 1, std::make_shared<systems::BackwardDifferenceIntegrator>()), "");

    const auto newmark = std::make_shared<ts::NewmarkBetaIntegrator>(ts::NewmarkBetaIntegratorOptions{});
    const auto refused_newmark = assembleWith(1, 2, newmark);
    EXPECT_NE(refused_newmark.find("NewmarkBeta"), std::string::npos) << refused_newmark;
    const auto generalized_alpha_2 = std::make_shared<ts::GeneralizedAlphaSecondOrderIntegrator>(
        ts::GeneralizedAlphaSecondOrderIntegratorOptions{.alpha_m = 0.5, .alpha_f = 0.5, .beta = 0.25, .gamma = 0.5});
    const auto refused_alpha_2 = assembleWith(2, 2, generalized_alpha_2);
    EXPECT_NE(refused_alpha_2.find("GeneralizedAlpha(2ndOrder)"), std::string::npos) << refused_alpha_2;
}

// historyWeightedSum and historyConvolution read slot k for their k-th weight.
// Under first-order generalized-alpha the weights (1, 1) summed the previous
// solution 0.5 and the injected rate instead of two previous solutions.
TEST(TimeLoopStageTimes, WeightedHistoryOfAnInjectedHistorySlotIsRefused)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;
    namespace ts = svmp::FE::timestepping;
    // The message of the refusal, empty when the residual assembles.
    const auto assembleWith = [](const std::function<forms::FormExpr(std::vector<forms::FormExpr>)>& history_sum,
                                 std::size_t n_weights,
                                 std::shared_ptr<const systems::TimeIntegrator> integrator) {
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
        systems::FESystem sys(mesh);
        const auto u_id = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
        sys.addOperator("op");
        const auto u = forms::FormExpr::stateField(u_id, *space, "u");
        const auto v = forms::FormExpr::testFunction(u_id, *space, "v");
        const std::vector<forms::FormExpr> weights(n_weights, forms::FormExpr::constant(1.0));
        const auto residual = ((forms::dt(u) + u - history_sum(weights)) * v).dx();
        (void)systems::installFormulation(sys, "op", {u_id}, residual);
        systems::SetupInputs inputs;
        inputs.topology_override = ts_test::singleTetraTopology();
        sys.setup({}, inputs);

        const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
        const std::vector<Real> values(n, 1.0), previous(n, 0.5), rate(n, 0.25), older(n, 0.125);
        const std::array<std::span<const Real>, 3> history{previous, rate, older};
        systems::SystemStateView state;
        state.dt = 0.1;
        state.dt_prev = 0.1;
        state.u = values;
        state.u_prev = previous;
        state.u_prev2 = rate;
        state.u_history = history;
        systems::TransientSystem transient(sys, std::move(integrator));
        systems::AssemblyRequest req;
        req.op = "op";
        req.want_vector = true;
        svmp::FE::assembly::DenseVectorView R(static_cast<GlobalIndex>(n));
        try {
            (void)transient.assemble(req, state, nullptr, &R);
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
        return std::string{};
    };

    const auto generalized_alpha = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = 5.0 / 6.0, .alpha_f = 2.0 / 3.0, .gamma = 2.0 / 3.0, .history_rate_order = 0});
    const auto bdf = std::make_shared<systems::BackwardDifferenceIntegrator>();
    for (const auto& sum : {std::function<forms::FormExpr(std::vector<forms::FormExpr>)>(
                                &forms::FormExpr::historyWeightedSum),
                            std::function<forms::FormExpr(std::vector<forms::FormExpr>)>(
                                &forms::FormExpr::historyConvolution)}) {
        EXPECT_EQ(assembleWith(sum, 1, generalized_alpha), "");
        const auto refused = assembleWith(sum, 2, generalized_alpha);
        EXPECT_NE(refused.find("history slot 2"), std::string::npos) << refused;
        EXPECT_NE(refused.find("GeneralizedAlpha(1stOrder)"), std::string::npos) << refused;
        EXPECT_EQ(assembleWith(sum, 2, bdf), "");
        // Weights supplied at assembly can reach every stored slot.
        const auto refused_runtime = assembleWith(sum, 0, generalized_alpha);
        EXPECT_NE(refused_runtime.find("assembly-time weights"), std::string::npos) << refused_runtime;
    }
}

// ---------------------------------------------------------------------------
// The generated-state schedule compiled from declarations drives TimeLoop as
// the transcribed selection does (design note 12, level 3): backward Euler
// and generalized-alpha (whose endpoint candidate is regenerated after the
// stage solve), accepted steps, and attempts the outer fixed point does not
// converge, which the step controller rejects and retries from the restored
// time step.  The traces of the synchronization points, the reports and the
// final states are compared.
// ---------------------------------------------------------------------------

namespace {

namespace gs = svmp::FE::timestepping;

struct ScheduledLoopRun {
    std::vector<std::string> trace{};
    bool success{false};
    int steps{0};
    std::vector<Real> u{};
};

ScheduledLoopRun runScheduledLoop(bool from_plan,
                                  gs::SchemeKind scheme,
                                  const gs::OuterFixedPointOverrides& overrides)
{
    ScheduledLoopRun run;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    // A generated coefficient m = 1 + 0.9 * u(vertex 0), regenerated at each
    // synchronization of the geometry role.
    auto generated = std::make_shared<double>(1.0);
    const auto m = svmp::FE::forms::FormExpr::coefficient(
        "generated_m", [generated](Real, Real, Real) { return static_cast<Real>(*generated); });
    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto form = (svmp::FE::forms::dt(u) * v + m * u * v - v).dx();
    svmp::FE::forms::FormCompiler compiler;
    sys.addCellKernel("op", u_field, u_field,
                      std::make_shared<svmp::FE::forms::NonlinearFormKernel>(compiler.compileResidual(form),
                                                                            svmp::FE::forms::ADMode::Forward));
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = ts_test::singleTetraTopology();
    sys.setup({}, inputs);
    auto integrator = std::make_shared<svmp::FE::systems::BackwardDifferenceIntegrator>();
    svmp::FE::systems::TransientSystem transient(sys, integrator);
    auto factory = ts_test::createTestFactory();
    if (!factory) {
        ADD_FAILURE() << "Eigen backend not available";
        return run;
    }
    auto linear = factory->createLinearSolver(ts_test::directSolve());
    const auto n_dofs = sys.dofHandler().getNumDofs();
    auto history = gs::TimeHistory::allocate(*factory, n_dofs, /*history_depth=*/3);
    const std::vector<Real> u0 = {1.0, -0.5, 0.25, 2.0};
    for (int k = 1; k <= history.historyDepth(); ++k) {
        ts_test::setVectorByDof(history.uPrevK(k), u0);
    }
    history.resetCurrentToPrevious();
    const double dt = 0.1;
    history.setPrevDt(dt);

    gs::GeneratedStatePolicy policy;
    gs::NewtonOptions::ExternalStateFixedPointOptions fixed_point;
    if (from_plan) {
        gs::GeneratedStateDescriptor geometry;
        geometry.enablement = gs::OuterEnablement::RequiredWhenPresent;
        geometry.reads = {{.what = {.kind = gs::ResourceKind::Field, .field = u_field},
                           .version = gs::StateVersion::CurrentTrial}};
        for (const auto phase : {gs::WritePhase::ConstraintConstruction, gs::WritePhase::ProjectedRefresh}) {
            geometry.writes.push_back({.what = {.kind = gs::ResourceKind::AffineConstraints},
                                       .phase = phase,
                                       .residual_defining = true,
                                       .requires_fresh_residual = true});
        }
        const auto plan = gs::compileGeneratedStateSchedule(
            {.solve = gs::GeneratedStateSolve::Transient,
             .purpose = gs::GeneratedStatePurpose::TransientAttempt,
             .block_fields = {u_field},
             .overrides = overrides},
            {{.name = "geometry", .role = gs::GeneratedStateRole::Geometry, .descriptor = geometry}}, {});
        policy = plan.selection.policy;
        fixed_point = plan.fixed_point;
    } else {
        const auto selection = ts_test::transcribedGeneratedStateSelection(
            {.cut_geometry = true}, gs::GeneratedStateSolve::Transient, /*per_step_only=*/false);
        policy = selection.policy;
        fixed_point = gs::outerFixedPointPreset(gs::GeneratedStateSolve::Transient, overrides);
        fixed_point.enabled = selection.policy.outer_fixed_point;
    }

    gs::TimeLoopOptions opts;
    opts.t0 = 0.0;
    opts.t_end = 3.0 * dt;
    opts.dt = dt;
    opts.max_steps = 20;
    opts.scheme = scheme;
    opts.generalized_alpha_rho_inf = 0.5;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 8;
    opts.newton.abs_tolerance = 1e-12;
    opts.newton.rel_tolerance = 0.0;
    opts.newton.external_state_fixed_point = fixed_point;
    opts.step_controller = std::make_shared<gs::SimpleStepController>(
        gs::SimpleStepControllerOptions{.max_retries = 2});
    auto registry = std::make_shared<gs::GeneratedStateRegistry>(policy);
    registry->add(std::make_shared<gs::FunctionGeneratedStateParticipant>(
        "geometry", gs::GeneratedStateRole::Geometry,
        gs::FunctionGeneratedStateParticipant::Callbacks{
            .synchronize =
                [&run, generated](const svmp::FE::systems::SystemStateView& state, gs::GeneratedStateSync& sync) {
                    const double u_vertex = state.u.empty() ? 0.0 : static_cast<double>(state.u.front());
                    *generated = 1.0 + 0.9 * u_vertex;
                    run.trace.push_back(std::string(gs::generatedStateSyncPointName(sync.point)) + "@" +
                                        std::to_string(state.time) + ":" + std::to_string(u_vertex));
                }}));
    registry->bind(opts.newton);

    gs::TimeLoop loop(opts);
    const auto report = loop.run(transient, *factory, *linear, history);
    run.success = report.success;
    run.steps = report.steps_taken;
    run.u = ts_test::getVectorByDof(history.uPrev());
    return run;
}

} // namespace

TEST(GeneratedStateScheduleTimeLoop, BackwardEulerAndGeneralizedAlphaRunAlikeUnderBothSchedules)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    for (const auto scheme : {gs::SchemeKind::BackwardEuler, gs::SchemeKind::GeneralizedAlpha}) {
        for (const auto& overrides : {gs::OuterFixedPointOverrides{},
                                      // Two passes cannot converge the outer
                                      // fixed point: every attempt is rejected
                                      // and retried from the restored step.
                                      gs::OuterFixedPointOverrides{.max_passes = 2}}) {
            const std::string where = std::string(scheme == gs::SchemeKind::BackwardEuler ? "BE" : "GA") +
                                      " max_passes=" + std::to_string(overrides.max_passes.value_or(30));
            const auto legacy = runScheduledLoop(false, scheme, overrides);
            const auto plan = runScheduledLoop(true, scheme, overrides);
            EXPECT_FALSE(legacy.trace.empty()) << where;
            EXPECT_EQ(legacy.trace, plan.trace) << where;
            EXPECT_EQ(legacy.success, plan.success) << where;
            EXPECT_EQ(legacy.steps, plan.steps) << where;
            EXPECT_EQ(legacy.u, plan.u) << where;
            EXPECT_EQ(legacy.success, !overrides.max_passes.has_value()) << where;
            const auto seen = [&](const std::string& token) {
                return std::any_of(legacy.trace.begin(), legacy.trace.end(), [&](const std::string& entry) {
                    return entry.rfind(token + "@", 0) == 0;
                });
            };
            // The generalized-alpha endpoint is regenerated after a stage solve
            // that converged; backward Euler has no endpoint points.
            EXPECT_EQ(seen("endpoint_candidate"),
                      scheme == gs::SchemeKind::GeneralizedAlpha && legacy.success)
                << where;
            // A rejected attempt restores the accepted time step.
            EXPECT_EQ(seen("restored_time_step"), overrides.max_passes.has_value()) << where;
        }
    }
}

// ---------------------------------------------------------------------------
// previous(u, k) holds u at step n - k on every scheme (decision D66 item 2).
// The shadow participant reads the accepted history at each attempt entry and
// keeps it through the attempt, where first-order generalized-alpha and the
// second-order schemes hold rates in history slots during the stage solve.
// Each case runs three steps with the shadows refreshed at the attempt entry,
// at every projected outer refresh and at the endpoint; one attempt is
// rejected and retried, and a second loop continues from the history.  The
// residual reads both shadows, so the explicit evaluation of the BDF2 starter
// (a theta = 0.5 step, which refreshes no generated state) reads the values
// of its attempt entry.
// ---------------------------------------------------------------------------

namespace {

struct PreviousShadowCase {
    std::string name;
    gs::SchemeKind scheme;
    int order{1};
    double rho_inf{1.0};
};

// Every value the two shadows took, with the accepted solutions they must equal.
struct PreviousShadowRun {
    int mismatches{0};
    int refreshes{0};
    int attempts{0};
    bool success{false};
    std::string first_mismatch{};
};

PreviousShadowRun runPreviousShadows(const PreviousShadowCase& item)
{
    PreviousShadowRun run;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    svmp::FE::systems::FESystem sys(mesh);
    svmp::FE::systems::FieldBinding fields(sys, "previous shadow test");
    const auto U = fields.unknownSymbols(svmp::FE::systems::FieldSpec{.name = "u", .space = space}, "u", "u", "v");
    const auto previous1 = fields.previous(U, 1);
    const auto previous2 = fields.previous(U, 2);
    // The residual reads both shadows, so every evaluation needs them defined,
    // the explicit part of the BDF2 starter (a theta = 0.5 step) included.
    const auto residual =
        ((svmp::FE::forms::dt(U.state, item.order) + U.state +
          svmp::FE::forms::FormExpr::constant(0.1) * (previous1 - previous2)) *
         U.test)
            .dx();
    (void)svmp::FE::systems::installFormulation(sys, "op", {U.id}, residual);
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = ts_test::singleTetraTopology();
    sys.setup({}, inputs);
    const auto shadows = svmp::FE::systems::shadowFields(sys);
    auto integrator = std::make_shared<svmp::FE::systems::BackwardDifferenceIntegrator>();
    svmp::FE::systems::TransientSystem transient(sys, integrator);
    auto factory = ts_test::createTestFactory();
    if (!factory) {
        ADD_FAILURE() << "Eigen backend not available";
        return run;
    }
    auto linear = factory->createLinearSolver(ts_test::directSolve());
    const auto n_dofs = sys.dofHandler().getNumDofs();
    const double dt = 0.1;
    auto history = item.order == 1
        ? gs::TimeHistory::allocate(*factory, n_dofs, /*history_depth=*/3)
        : gs::TimeHistory::allocate(*factory, n_dofs, /*history_depth=*/2, /*allocate_second_order_state=*/true);
    const std::vector<Real> u0 = {1.0, -0.5, 0.25, 2.0};
    std::vector<Real> u_older(u0.size());
    for (std::size_t i = 0; i < u0.size(); ++i) {
        u_older[i] = static_cast<Real>(0.9 * static_cast<double>(u0[i]));
    }
    ts_test::setVectorByDof(history.uPrev(), u0);
    for (int k = 2; k <= history.historyDepth(); ++k) {
        ts_test::setVectorByDof(history.uPrevK(k), item.order == 1 ? u0 : u_older);
    }
    if (item.order == 2) {
        ts_test::setVectorByDof(history.uDot(), std::vector<Real>(u0.size(), 0.0));
        std::vector<Real> a0(u0.size());
        for (std::size_t i = 0; i < u0.size(); ++i) {
            a0[i] = -u0[i];
        }
        ts_test::setVectorByDof(history.uDDot(), a0);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);

    // The accepted solutions, oldest first: the initial history, then each
    // accepted step.
    std::vector<std::vector<Real>> accepted{item.order == 1 ? u0 : u_older, u0};
    std::vector<Real> expected1, expected2;
    const auto check = [&](const char* where) {
        ++run.refreshes;
        const auto previous1 = sys.prescribedFieldCoefficients(shadows[0].shadow);
        const auto previous2 = sys.prescribedFieldCoefficients(shadows[1].shadow);
        const bool same = std::equal(previous1.begin(), previous1.end(), expected1.begin(), expected1.end()) &&
                          std::equal(previous2.begin(), previous2.end(), expected2.begin(), expected2.end());
        if (!same) {
            if (run.mismatches == 0) {
                run.first_mismatch = std::string(where) + " attempt " + std::to_string(run.attempts);
            }
            ++run.mismatches;
        }
    };

    auto shadow_participant = gs::makeShadowFieldParticipant(sys);
    auto registry = std::make_shared<gs::GeneratedStateRegistry>(
        gs::GeneratedStatePolicy{.solve = gs::GeneratedStateSolve::Transient, .outer_fixed_point = true});
    registry->add(std::make_shared<gs::FunctionGeneratedStateParticipant>(
        "geometry", gs::GeneratedStateRole::Geometry, gs::FunctionGeneratedStateParticipant::Callbacks{}));
    registry->add(shadow_participant);
    registry->add(std::make_shared<gs::FunctionGeneratedStateParticipant>(
        "recorder", gs::GeneratedStateRole::Reference,
        gs::FunctionGeneratedStateParticipant::Callbacks{
            .synchronize = [&](const svmp::FE::systems::SystemStateView&, gs::GeneratedStateSync& sync) {
                check(gs::generatedStateSyncPointName(sync.point));
            }}));

    bool rejected = false;
    gs::TimeLoopCallbacks callbacks;
    callbacks.on_step_start = [&](const gs::TimeHistory&) {
        ++run.attempts;
        expected1 = accepted[accepted.size() - 1];
        expected2 = accepted[accepted.size() - 2];
    };
    callbacks.on_before_step_accept = [&](gs::TimeHistory&, const gs::NewtonReport&) {
        // Reject the first attempt of the second step once.
        if (!rejected && accepted.size() == 3) {
            rejected = true;
            return false;
        }
        return true;
    };
    callbacks.on_step_accepted = [&](gs::TimeHistory& h) {
        accepted.push_back(ts_test::getVectorByDof(h.uPrev()));
    };

    const auto loop_options = [&](double t0) {
        gs::TimeLoopOptions opts;
        opts.t0 = t0;
        opts.t_end = t0 + 3.0 * dt;
        opts.dt = dt;
        opts.max_steps = 20;
        opts.scheme = item.scheme;
        opts.generalized_alpha_rho_inf = item.rho_inf;
        opts.newton.residual_op = "op";
        opts.newton.jacobian_op = "op";
        opts.newton.max_iterations = 8;
        opts.newton.abs_tolerance = 1e-12;
        opts.newton.rel_tolerance = 0.0;
        opts.newton.external_state_fixed_point =
            gs::outerFixedPointPreset(gs::GeneratedStateSolve::Transient);
        opts.newton.external_state_fixed_point.enabled = true;
        if (item.scheme == gs::SchemeKind::VSVO_BDF) {
            // Error control loose enough that only the forced rejection
            // rejects an attempt.
            gs::VSVO_BDF_ControllerOptions controller;
            controller.abs_tol = 1.0e3;
            controller.rel_tol = 1.0e3;
            controller.max_order = 2;
            controller.max_retries = 2;
            opts.step_controller = std::make_shared<gs::VSVO_BDF_Controller>(controller);
        } else {
            opts.step_controller = std::make_shared<gs::SimpleStepController>(
                gs::SimpleStepControllerOptions{.max_retries = 2, .increase_factor = 1.0});
        }
        registry->bind(opts.newton);
        return opts;
    };
    gs::TimeLoop first(loop_options(0.0));
    const auto first_report = first.run(transient, *factory, *linear, history, callbacks);
    // A second loop continues from the history (a restart of the run).
    gs::TimeLoop second(loop_options(history.time()));
    const auto second_report = second.run(transient, *factory, *linear, history, callbacks);
    run.success = first_report.success && second_report.success && rejected;
    return run;
}

} // namespace

TEST(GeneratedStatePreviousShadows, HoldTheAcceptedSolutionsOnEveryScheme)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    const std::vector<PreviousShadowCase> cases{
        {"backward Euler", gs::SchemeKind::BackwardEuler},
        {"BDF2", gs::SchemeKind::BDF2},
        {"theta 0.5", gs::SchemeKind::ThetaMethod},
        {"TR-BDF2", gs::SchemeKind::TRBDF2},
        {"VSVO-BDF", gs::SchemeKind::VSVO_BDF},
        {"generalized-alpha first order, rho_inf 0.5", gs::SchemeKind::GeneralizedAlpha, 1, 0.5},
        {"generalized-alpha first order, rho_inf 1", gs::SchemeKind::GeneralizedAlpha, 1, 1.0},
        {"generalized-alpha second order, rho_inf 0.5", gs::SchemeKind::GeneralizedAlpha, 2, 0.5},
        {"Newmark", gs::SchemeKind::Newmark, 2},
    };
    for (const auto& item : cases) {
        const auto run = runPreviousShadows(item);
        EXPECT_TRUE(run.success) << item.name;
        EXPECT_GT(run.refreshes, run.attempts) << item.name;
        EXPECT_EQ(run.mismatches, 0) << item.name << ": first at " << run.first_mismatch;
    }
}
