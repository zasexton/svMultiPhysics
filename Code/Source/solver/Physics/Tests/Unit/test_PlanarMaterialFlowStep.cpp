/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN
#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyParticipant.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Assembly/MeshAccess.h"
#include "FE/Constraints/SystemConstraint.h"
#include "FE/Geometry/CutQuadratureMapping.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/Tests/Support/RecordingStepParticipant.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "Mesh/Mesh.h"

#include <array>
#include <map>

namespace svmp::Physics::test {
namespace {
namespace ns = formulations::navier_stokes;
namespace flow = ns::free_surface;
namespace ts = FE::timestepping;
using Carried = FE::level_set::PlanarMaterialStepParticipant;

/// The time loop's run of the carried material step: the step participant of @p service, with the host's
/// algebra and geometry refresh, the observer of accepted supports and of interval balances, composed before
/// @p observers, on the host's owners of the history's algebra.
ts::TimeLoopReport runCarried(FE::systems::TransientSystem& transient,
                              std::shared_ptr<FE::level_set::LevelSetGeometryService> service, ts::TimeHistory& history,
                              std::unique_ptr<FE::backends::BackendFactory>& factory,
                              std::unique_ptr<FE::backends::LinearSolver>& linear, const ts::TimeLoopOptions& options,
                              Carried::Options step, Carried::Host host, const ts::TimeLoopCallbacks& observers = {},
                              std::shared_ptr<Carried>* participant = nullptr)
{
    ts::StepParticipantList steps;
    auto carried = Carried::addTo(steps, std::move(service), std::move(host), step);
    if (participant) *participant = carried;
    return ts::TimeLoop(options).run(transient, factory, linear, history, steps.callbacks(observers));
}

// A strong velocity condition whose trace becomes active between the fluid
// stage and endpoint. A time-dependent value distinguishes the two clocks.
class EndpointVelocityCondition final : public FE::constraints::ISystemConstraint {
public:
    explicit EndpointVelocityCondition(bool tie_transverse = false) : tie_transverse_(tie_transverse) {}
    void apply(const FE::systems::FESystem& system, FE::constraints::AffineConstraints& constraints) override
    {
        const auto* context = system.cutIntegrationContext();
        if (!context) return;
        for (const auto& snapshot : context->levelSetGeometrySnapshots()) {
            for (const auto& r : snapshot->interfaceDomain().volumeRegions()) {
                if (r.side == FE::geometry::CutIntegrationSide::Negative && r.centroid[0] > .284) {
                    constraints.addLine(row(system));
                    constraints.setInhomogeneity(row(system), .65);
                    if (tie_transverse_) {
                        const auto& map = system.fieldMap();
                        const auto u = map.getFieldIndex("u");
                        const auto slave = map.componentToGlobal(u, 1, 1);
                        constraints.addLine(slave);
                        constraints.addEntry(slave, map.componentToGlobal(u, 1, 2), 1.);
                    }
                    return;
                }
            }
        }
    }
    bool updateValues(const FE::systems::FESystem& system, FE::constraints::AffineConstraints& constraints,
                      double time, double) override
    {
        const auto i = row(system);
        if (!constraints.isConstrained(i)) return false;
        constraints.updateInhomogeneity(i, .65 + time);
        return true;
    }
    bool isTimeDependent() const noexcept override { return true; }
    FE::systems::SetupStorageRequirements storageRequirements() const noexcept override { return {}; }

private:
    bool tie_transverse_;
    static FE::GlobalIndex row(const FE::systems::FESystem& system)
    {
        return system.fieldDofOffset(system.findFieldByName("u"));
    }
};

/// The integrators checkAcceleratingDrop runs: the generalized-alpha step of its other modes, every integrator
/// at the planar step's gate, or one step under backward Euler.
enum class DropIntegrators { GeneralizedAlpha, Gate, BackwardEuler };

/// The goldens of the traced planar runs (P1.6.1), by run: every hook call with the size, clock, host flag and
/// state digest of the history it received, then the controller's decisions; every dt update; the outcome of
/// each run; and every support installation with the host history's words.  A name without an entry has empty
/// goldens, so its test fails and prints its actual lines.
const FE::test::StepTraceGolden& traceGolden(const std::string& name);

/// A run of the accelerating drop through the time loop with the carried step participant (runCarried), traced
/// by a recording participant that declares every hook (or every hook but the candidate gate) and compared with
/// its four goldens: the hook calls with the clock and state each hook saw, followed by the controller's
/// decisions; the dt updates; the run's outcome; and the support installations.  The run starts from the
/// fixture's committed clock (t = .2, step 2, previous step .035) or from t = 0 at step 0 with no previous step,
/// and ends at t0 + steps * dt, as the driver forms it.
struct DropTrace {
    const char* name{};
    bool from_zero{false};
    double dt{.05};
    double steps{1.};
    int max_steps{1000000};
    bool backward_euler{false};
    double absorb_fraction{0.};
    int geometry_iterations{4};
    /// No controller; a controller that keeps dt and halves it on a rejection; the same, refusing its first
    /// acceptance with a retry at dt / 2.
    enum class Control : std::uint8_t { Fixed, Constant, RejectFirstAcceptance } control{Control::Fixed};
    int max_retries{2};
    bool constrain_endpoint{false};
    /// The candidate gate: the recorder's (accepting), none at all, or the recorder's followed by an
    /// observer that rejects its first call or every call (ErrorTooLarge).
    enum class Gate : std::uint8_t { Recorded, None, RejectFirst, RejectAll } gate{Gate::Recorded};
    bool newton_fails{false};
    /// The end one ulp above the start: the attempt's interval is unresolved.
    bool unresolved_end{false};
    /// A base support observer records the system's layout revision words at each notice (G27 B.5).
    bool layout_revisions{false};
};

void checkAcceleratingDrop(bool constrain_endpoint, bool run_interval = false, bool rebased_clock = false,
                           DropIntegrators integrators = DropIntegrators::GeneralizedAlpha,
                           const DropTrace* trace = nullptr)
{
    constexpr double speed = .4, acceleration = .4, dt = .05, previous_dt = .035, pressure = 1.7;
    const CellShape tri{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, {0., 0., 1., 0., 0., 1.}, {0, 3}, {0, 1, 2}, {tri});
    base->finalize();
    const auto mesh = create_mesh(base);
    FE::systems::FESystem system(mesh);
    const auto p1 = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    const auto vec = std::make_shared<FE::spaces::ProductSpace>(p1, 2);
    const auto phi = system.addField({.name="phi", .space=p1, .source_kind=FE::systems::FieldSourceKind::PrescribedData});
    constexpr int marker = 19327;
    auto geometry = FE::level_set::cutGeometry(system, *mesh,
        {.level_set_field_name="phi", .domain_id="drop", .interface_marker=marker});
    (void)geometry.side(FE::forms::CutVolumeSide::Negative);
    ns::IncompressibleNavierStokesVMSOptions physics;
    physics.density = 1.1;
    physics.viscosity = .02;
    physics.body_force = {acceleration, 0., 0.};
    physics.jit_policy.enable = false;
    physics.jit_policy.enable_was_explicitly_set = true;
    ns::FreeSurfaceBoundary bc;
    bc.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
    bc.interface_marker = marker;
    bc.generated_interface_domain_id = "drop";
    bc.level_set_field_name = "phi";
    bc.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
    bc.external_pressure = pressure + FE::forms::FormExpr::time();
    bc.carry_material_interface = true;
    physics.free_surface.push_back(bc);
    ns::IncompressibleNavierStokesVMSModule(vec, p1, physics).registerOn(system);
    if (constrain_endpoint) system.addSystemConstraint(std::make_unique<EndpointVelocityCondition>(run_interval));
    system.setup();
    system.setPrescribedFieldCoefficients(phi, std::vector<FE::Real>{-.2,.8,.8});
    (void)geometry.refresh();
    auto request = system.cutIntegrationContext()->levelSetGeometrySnapshots().front()->interfaceDomain().request();
    ++request.source.value_revision;
    FE::interfaces::PlanarMaterialTriangle body;
    body.source_parent_global_id = 0;
    body.source_region = 11;
    body.source_coordinates = body.departure = body.arrival = {{{.2,.2,0}, {.4,.2,0}, {.2,.4,0}}};
    body.interface_edges = {10, 11, 12};
    const auto source = std::make_shared<FE::interfaces::PlanarMaterialCut>(
        FE::interfaces::buildPlanarMaterialCut(request, system.meshAccess(), std::array{body}));
    auto service = geometry.service();
    service->setMaterialSource("drop", source);
    (void)geometry.refresh();
    const auto* accepted_context = system.cutIntegrationContext();
    auto make_solvers = [&] {
        auto factory = FE::backends::BackendFactory::create(FE::backends::BackendKind::Eigen);
        FE::backends::SolverOptions options;
        options.method = FE::backends::SolverMethod::Direct;
        auto linear = factory->createLinearSolver(options);
        return ts::AttemptAlgebra{std::move(factory), std::move(linear)};
    };
    auto initial_solvers = make_solvers();
    const auto& map = system.fieldMap();
    const auto u_field = map.getFieldIndex("u"), p_field = map.getFieldIndex("p");
    const auto n = system.dofHandler().getNumDofs();
    auto input = ts::TimeHistory::allocate(*initial_solvers.factory, n, 2, true);
    std::vector<double> initial(n), rate(n);
    for (FE::GlobalIndex row = 0; row < 3; ++row) {
        const auto ux = map.componentToGlobal(u_field, 0, row);
        initial[ux] = speed;
        rate[ux] = acceleration;
        initial[map.componentToGlobal(p_field, 0, row)] = pressure + .2;
    }
    FE::systems::assignFeOrderedVectorCollectively(input.u(), initial, {});
    FE::systems::assignFeOrderedVectorCollectively(input.uDot(), rate, {});
    for (int k = 1; k <= input.historyDepth(); ++k) input.uPrevK(k).copyFrom(input.u());
    input.setTime(.2);
    input.setStepIndex(2);
    input.setDt(previous_dt);
    input.setPrevDt(previous_dt);
    input.primeDtHistory(previous_dt);
    ts::TimeLoopOptions options;
    options.scheme = ts::SchemeKind::GeneralizedAlpha;
    options.generalized_alpha_rho_inf = .5;
    options.dt = dt;
    // One interval of the step: the first step of a run from the committed history (t = .2), which ends at
    // .2 + dt without any terminal absorption.
    options.t0 = input.time();
    options.t_end = input.time() + 2 * dt;
    options.max_steps = 1;
    options.newton.abs_tolerance = 1.e-12;
    options.newton.rel_tolerance = 1.e-11;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    const auto a = ts::utils::generalizedAlphaFirstOrderForStep(.5, previous_dt, dt);
    auto integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{a.alpha_m, a.alpha_f, a.gamma, 0});
    FE::systems::TransientSystem transient(system, integrator);
    const auto refresh = [&](const ts::TimeHistory&) { (void)geometry.refresh(); };
    if (trace) {
        if (trace->from_zero) {
            input.setTime(0.);
            input.setStepIndex(0);
            input.setAttemptInterval(0., 0.);
            input.setDtHistory(std::vector<double>(static_cast<std::size_t>(input.historyDepth()), 0.));
            input.setPrevDt(0.);
        }
        auto traced = options;
        traced.t0 = input.time();
        traced.dt = trace->dt;
        traced.t_end = trace->unresolved_end ? std::nextafter(traced.t0, 1.) : traced.t0 + trace->steps * trace->dt;
        traced.max_steps = trace->max_steps;
        traced.last_step_absorb_fraction = trace->absorb_fraction;
        if (trace->newton_fails) {
            traced.newton.max_iterations = 1;
            traced.newton.abs_tolerance = traced.newton.rel_tolerance = 1.e-300;
        }
        if (trace->backward_euler) traced.scheme = ts::SchemeKind::BackwardEuler;
        std::optional<FE::systems::TransientSystem> endpoint;
        if (trace->backward_euler)
            endpoint.emplace(system, std::make_shared<FE::systems::BackwardDifferenceIntegrator>());
        FE::test::StepTraceRecord record;
        record.host = &input;
        record.state_digest = true;
        std::vector<std::string> calls;
        constexpr auto all = static_cast<std::uint32_t>(FE::test::kAllStepHooks);
        const auto hooks = static_cast<ts::StepHook>(trace->gate == DropTrace::Gate::None
            ? all & ~static_cast<std::uint32_t>(ts::StepHook::CandidateReady) : all);
        auto recorder = std::make_shared<FE::test::RecordingStepParticipant>("drop", hooks, calls);
        recorder->detail = &record;
        ts::TimeLoopCallbacks gate;
        int gate_calls = 0;
        std::vector<std::pair<ts::SupportInstallation, FE::systems::FELayoutRevisionState>> notices;
        if (trace->layout_revisions) {
            gate.on_support_installed = [&](const ts::SupportInstallation& installation) {
                notices.emplace_back(installation, system.feLayoutRevisionState());
            };
        }
        if (trace->gate == DropTrace::Gate::RejectFirst || trace->gate == DropTrace::Gate::RejectAll) {
            gate.on_step_candidate_ready = [&](ts::TimeHistory&, const ts::NewtonReport&) {
                const bool reject = gate_calls++ == 0 || trace->gate == DropTrace::Gate::RejectAll;
                return reject ? std::optional{ts::StepRejectReason::ErrorTooLarge} : std::nullopt;
            };
        }
        if (trace->control != DropTrace::Control::Fixed) {
            FE::test::RecordingStepController::Script script;
            if (trace->control == DropTrace::Control::RejectFirstAcceptance) {
                script = [first = true](const ts::StepAttemptInfo& info, std::optional<ts::StepRejectReason> why)
                    mutable -> std::optional<ts::StepDecision> {
                    if (why || !first) return std::nullopt;
                    first = false;
                    return ts::StepDecision{.accept = false, .retry = true, .next_dt = info.dt / 2};
                };
            }
            auto controller = std::make_shared<FE::test::RecordingStepController>(
                std::make_shared<ts::SimpleStepController>(ts::SimpleStepControllerOptions{
                    .min_dt = trace->dt / 8, .max_dt = trace->dt, .max_retries = trace->max_retries,
                    .decrease_factor = .5, .increase_factor = 1., .target_newton_iterations = 100}),
                std::move(script));
            controller->detail = &record;
            traced.step_controller = std::move(controller);
        }
        if (trace->unresolved_end) {
            // The time loop ends this run at its start (and moves the committed clock to the end), so the step's
            // own refusal of an interval its clock does not resolve (source A) is asked directly first, as the
            // time loop asks it: a Stop that nothing observes, with the clock's text, before any geometry.
            auto attempt = traced;
            attempt.dt = attempt.t_end - attempt.t0;
            attempt.max_steps = 1;
            const auto level =
                ts::nextAttemptTimeLevel(attempt, system.temporalOrder(), input, attempt.dt, attempt.t_end, 0u);
            Carried step(service, {make_solvers, refresh}, {trace->geometry_iterations, 1.e-11});
            const auto decision = step.onAttemptSupport(
                {.level = level, .committed = input, .clock_tolerance = attempt.clockTolerance()});
            const auto* refusal = std::get_if<ts::AttemptRefusal>(&decision);
            ASSERT_NE(refusal, nullptr);
            EXPECT_EQ(refusal->kind, ts::AttemptRefusalKind::Stop);
            EXPECT_FALSE(refusal->observed_as.has_value());
            EXPECT_EQ(refusal->message, "unresolved native flow clock from 0.20000000000000001 to 0.20000000000000004");
            EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
            EXPECT_EQ(service->captureMaterialSource("drop"), source);
        }
        record.outcomes.push_back(FE::test::stepRunOutcome([&] {
            return runCarried(endpoint ? *endpoint : transient, service, input, initial_solvers.factory,
                initial_solvers.linear, traced, {trace->geometry_iterations, 1.e-11},
                {make_solvers, refresh, [](int, std::span<const FE::systems::PlanarMaterialFieldBalance>) {},
                 [](const auto&, const auto&, double, double) {}},
                FE::test::withRecorder(gate, recorder));
        }));
        FE::test::expectStepTrace(record, traceGolden(trace->name), trace->name);
        if (trace->layout_revisions) {
            // The Stage notices of a correction and of the reinstall that follows it, in one attempt of the
            // controller (here every attempt of a step), differ in epoch; the rollback between them restores the
            // system's layout revision words, so they cannot tell the two supports apart (G27 B.1, B.5).
            const auto words = [](const FE::systems::FELayoutRevisionState& r) {
                return std::array{r.space, r.dof_layout, r.constraint_layout, r.block_layout};
            };
            std::vector<bool> equal_words;
            for (std::size_t i = 1; i < notices.size(); ++i) {
                const auto& [before, before_words] = notices[i - 1];
                const auto& [after, after_words] = notices[i];
                if (before.role != ts::AttemptSupportRole::Stage || after.role != ts::AttemptSupportRole::Stage ||
                    after.step != before.step || after.correction != before.correction + 1) {
                    continue;
                }
                EXPECT_EQ(after.epoch, before.epoch + 1);
                equal_words.push_back(words(after_words) == words(before_words));
            }
            EXPECT_EQ(equal_words, std::vector<bool>(5, true));
        }
        return;
    }
    if (integrators == DropIntegrators::Gate) {
        // Only an integrator whose issued row observes its attempts prepares a material stage: the step asked
        // with any other integrator's level is refused before any geometry, and the observed ones reach the
        // stage's geometry refresh.  The time loop refuses a run under such an integrator before it asks the step.
        struct ReachedStageGeometry {};
        for (const auto scheme : ts::test::kSchemeKinds) {
            SCOPED_TRACE(static_cast<int>(scheme));
            const bool observed = ts::test::issuedRow(scheme).capabilities.observation_available;
            auto gated = options;
            gated.scheme = scheme;
            gated.t0 = input.time();
            gated.t_end = input.time() + options.dt;
            gated.max_steps = 1;
            const auto level = observed
                ? ts::nextAttemptTimeLevel(gated, system.temporalOrder(), input, gated.dt, gated.t_end, 0u)
                : ts::test::issuedEndpointLevel(scheme, {.step = static_cast<std::uint64_t>(input.stepIndex() + 1),
                                                         .attempt = 0u, .start = input.time(), .end = gated.t_end,
                                                         .dt = gated.dt});
            Carried step(service, {make_solvers, [](const ts::TimeHistory&) { throw ReachedStageGeometry{}; }},
                         {4, 1.e-11});
            try {
                (void)step.onAttemptSupport({.level = level, .committed = input, .clock_tolerance = gated.clockTolerance()});
                ADD_FAILURE() << "the step neither refused the integrator nor prepared a stage";
            } catch (const ReachedStageGeometry&) {
                EXPECT_TRUE(observed);
            } catch (const std::invalid_argument& refused) {
                EXPECT_FALSE(observed);
                EXPECT_STREQ(refused.what(), "invalid first-order planar material fluid step");
            }
            EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
            EXPECT_EQ(service->captureMaterialSource("drop"), source);
            if (observed) continue;
            // The time loop refuses the run before it asks the step: its refusal is not the step's
            // std::invalid_argument.
            try {
                (void)runCarried(transient, service, input, initial_solvers.factory, initial_solvers.linear, gated,
                                 {4, 1.e-11}, {make_solvers, refresh});
                ADD_FAILURE() << "the time loop ran a step under an integrator that issues no attempt level";
            } catch (const std::invalid_argument& refused) {
                ADD_FAILURE() << "the step was asked: " << refused.what();
            } catch (const std::exception&) {
            }
            EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
            EXPECT_EQ(service->captureMaterialSource("drop"), source);
        }
        return;
    }
    if (integrators == DropIntegrators::BackwardEuler) {
        // The stage of an endpoint integrator is the endpoint, dt bit for bit, and the material moves with the
        // solved endpoint velocity over the whole step: its centroid advances by dt (speed + dt acceleration),
        // where the generalized-alpha stage's trajectory, linear in time, gives dt (speed + dt acceleration / 2).
        auto endpoint_options = options;
        endpoint_options.scheme = ts::SchemeKind::BackwardEuler;
        FE::systems::TransientSystem endpoint(system, std::make_shared<FE::systems::BackwardDifferenceIntegrator>());
        std::shared_ptr<Carried> carried;
        const auto report = runCarried(endpoint, service, input, initial_solvers.factory, initial_solvers.linear,
                                       endpoint_options, {4, 1.e-11}, {make_solvers, refresh}, {}, &carried);
        ASSERT_EQ(report.steps_taken, 1) << report.message;
        const auto& step = carried->accepted();
        EXPECT_EQ(ts::test::bits(step.map_elapsed), ts::test::bits(dt));
        EXPECT_LE(step.trajectory_defect, 1.e-11);
        double area = 0., moment = 0.;
        for (const auto& rule : step.cut->domain.volumeQuadratureRules()) {
            if (rule.side != FE::geometry::CutIntegrationSide::Negative) continue;
            for (const auto& q : FE::geometry::mapCutQuadratureRuleToPhysical(system.meshAccess(), rule).points) {
                area += q.physical_weight;
                moment += q.physical_weight * q.physical_point[0];
            }
        }
        EXPECT_NEAR(area, .02, 1.e-13);
        EXPECT_NEAR(moment / area, .8/3. + dt * (speed + dt * acceleration), 1.e-10);
        return;
    }
    if (rebased_clock) {
        constexpr double start = .001, end = .01, interval = end - start;
        ASSERT_NE(start + interval, end);
        input.setTime(start);
        input.setDt(start);
        input.setPrevDt(start);
        input.primeDtHistory(start);
        options.t0 = start; options.t_end = end; options.dt = end; options.max_steps = 1;
        int starts = 0, accepted = 0, completed = 0;
        ts::TimeLoopCallbacks observers;
        observers.on_step_start = [&](const auto& h) {
            ++starts; EXPECT_EQ(h.time(), start); EXPECT_EQ(h.dt(), interval); EXPECT_EQ(h.dtPrev(), start);
            EXPECT_EQ(h.attemptEndTime(), end);
        };
        observers.on_before_physics_solve = [&](auto&, double solve_time, double attempted_dt) {
            EXPECT_EQ(solve_time, end); EXPECT_EQ(attempted_dt, interval);
            return true;
        };
        observers.on_candidate_stage = [&](const auto& stage) {
            const auto& level = stage.time_level;
            EXPECT_EQ(level.prospective_attempt, static_cast<std::uint64_t>(starts-1));
            EXPECT_EQ(level.step_start_time, start); EXPECT_EQ(level.step_end_time, end); EXPECT_EQ(level.dt, interval);
        };
        observers.on_step_accepted = [&](auto& h) { ++accepted; EXPECT_EQ(h.time(), end); EXPECT_EQ(h.dtPrev(), interval); };
        observers.on_step_completed = [&](const auto& h, const auto&) { ++completed; EXPECT_EQ(h.time(), end); };
        observers.on_step_candidate_ready = [&](auto& pending, const auto&) -> std::optional<ts::StepRejectReason> {
            EXPECT_EQ(pending.time(), start);
            EXPECT_EQ(pending.attemptEndTime(), end);
            return {};
        };
        const auto balances = [&](int, std::span<const FE::systems::PlanarMaterialFieldBalance> stages) {
            ASSERT_FALSE(stages.empty());
            EXPECT_EQ(stages.front().start_time, start);
            EXPECT_EQ(stages.back().end_time, end);
        };
        const auto report = runCarried(transient, service, input, initial_solvers.factory, initial_solvers.linear,
                                       options, {8, 1.e-10}, {make_solvers, refresh, balances}, observers);
        EXPECT_TRUE(report.success) << report.message;
        EXPECT_EQ(accepted, 1); EXPECT_EQ(completed, 1); EXPECT_EQ(input.time(), end);
        return;
    }
    EXPECT_THROW((void)runCarried(transient, service, input, initial_solvers.factory, initial_solvers.linear,
                                  options, {1, 1.e-11}, {make_solvers, refresh}), std::runtime_error);
    EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
    EXPECT_EQ(service->captureMaterialSource("drop"), source);
    EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(input.uPrev(), {}), initial);
    EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(input.uDot(), {}), rate);
    int refreshes = 0;
    const auto reject_endpoint = [&](const ts::TimeHistory& candidate) {
        (void)geometry.refresh();
        if (++refreshes == 3) {
            EXPECT_EQ(candidate.stepIndex(), input.stepIndex());
            EXPECT_DOUBLE_EQ(candidate.time(), input.time());
            throw std::runtime_error("endpoint layout unavailable");
        }
    };
    EXPECT_THROW((void)runCarried(transient, service, input, initial_solvers.factory, initial_solvers.linear,
                                  options, {4, 1.e-11}, {make_solvers, reject_endpoint}), std::runtime_error);
    EXPECT_EQ(refreshes, 3);
    EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
    EXPECT_EQ(service->captureMaterialSource("drop"), source);
    if (run_interval) {
        // Reject the transferred endpoint once. Each retry must rebuild from
        // t=.2, and observers must see the current layout and accepted history.
        options.t0 = input.time();
        options.t_end = input.time() + dt;
        options.max_steps = 3;
        options.step_controller = std::make_shared<ts::SimpleStepController>(ts::SimpleStepControllerOptions{
            .min_dt = dt/2, .max_dt = dt, .max_retries = 2, .decrease_factor = .5, .increase_factor = 1.5});
        int gates = 0, accepted = 0, last_step = -1, attempt = -1, stages = 0;
        int completed = 0, material_published = 0;
        double next_dt = 0;
        const FE::backends::BackendFactory* endpoint_factory = nullptr;
        ts::TimeLoopCallbacks observers;
        observers.on_step_start = [&](const ts::TimeHistory& h) {
            if (h.stepIndex() != last_step) {
                last_step = h.stepIndex();
                attempt = 0;
            } else {
                ++attempt;
            }
        };
        observers.on_candidate_stage = [&](const ts::CandidateStageObservation& stage) {
            EXPECT_EQ(stage.time_level.prospective_accepted_step, static_cast<std::uint64_t>(last_step + 1));
            EXPECT_EQ(stage.time_level.prospective_attempt, static_cast<std::uint64_t>(attempt));
            ++stages;
        };
        observers.on_step_candidate_ready = [&](ts::TimeHistory& pending, const ts::NewtonReport&) {
            EXPECT_EQ(&input, &pending);
            endpoint_factory = initial_solvers.factory.get();
            ++gates;
            if (gates == 1) {
                EXPECT_NEAR(pending.time(), .2, 1.e-14);
                EXPECT_TRUE(system.constraints().isConstrained(0));
                return std::optional{ts::StepRejectReason::ErrorTooLarge};
            }
            return std::optional<ts::StepRejectReason>{};
        };
        observers.on_step_accepted = [&](ts::TimeHistory& h) {
            ++accepted;
            EXPECT_EQ(&input, &h);
            EXPECT_EQ(h.stepIndex(), 2 + accepted);
            EXPECT_NEAR(h.time(), .2 + accepted*dt/2, 1.e-14);
            if (h.stepIndex() == 4) {
                // Exercise the checkpoint projection after accepted observers.
                const auto slave = map.componentToGlobal(u_field, 1, 1);
                ASSERT_TRUE(system.constraints().hasMasterBearingLines());
                for (auto* vector : {&h.u(), &h.uPrev(), &h.uDot()}) {
                    auto values = FE::systems::captureFeOrderedVectorCollectively(*vector, {});
                    values[slave] = 17.;
                    FE::systems::assignFeOrderedVectorCollectively(*vector, values, {});
                }
            }
        };
        const auto publish_material = [&](const auto& cut, const auto&, double, double next) {
            EXPECT_EQ(&cut, service->captureMaterialSource("drop").get());
            ++material_published;
            next_dt = next;
        };
        observers.on_step_completed = [&](const ts::TimeHistory& h, const ts::StepResume& resume) {
            ++completed;
            EXPECT_EQ(&h, &input);
            EXPECT_EQ(completed, accepted);
            EXPECT_EQ(completed, material_published);
            EXPECT_EQ(resume.step_index, h.stepIndex());
            EXPECT_EQ(resume.next_order, 0);
            EXPECT_EQ(resume.next_dt, next_dt);
            EXPECT_GT(resume.next_dt, dt/2);
            EXPECT_EQ(initial_solvers.factory.get(), endpoint_factory);
            if (h.stepIndex() == 4) {
                const auto slave = map.componentToGlobal(u_field, 1, 1);
                const auto master = map.componentToGlobal(u_field, 1, 2);
                for (const auto* vector : {&h.u(), &h.uPrev(), &h.uDot()}) {
                    const auto values = vector->localSpan();
                    EXPECT_EQ(values[slave], values[master]);
                }
            }
        };
        int measured = 0;
        std::array<double, 2> preceding_momentum{physics.density * .02 * speed, 0.};
        const auto measure = [&](int step, std::span<const FE::systems::PlanarMaterialFieldBalance> intervals) {
            ++measured;
            EXPECT_EQ(step, input.stepIndex());
            EXPECT_EQ(step, 2 + measured);
            ASSERT_EQ(intervals.size(), 2u);
            EXPECT_NEAR(intervals.front().start_time, .2 + (measured - 1)*dt/2, 1.e-14);
            EXPECT_DOUBLE_EQ(intervals.front().end_time, intervals.back().start_time);
            EXPECT_NEAR(intervals.back().end_time, input.time(), 1.e-14);
            for (const auto& interval : intervals) {
                EXPECT_GT(interval.end_time, interval.start_time);
                const auto& balance = interval.geometry;
                ASSERT_EQ(balance.transfers.size(), 1u);
                const auto& [ids, transfer] = *balance.transfers.begin();
                ASSERT_EQ(interval.integrals.size(), 1u);
                const auto& integrals = interval.integrals.at(ids);
                for (std::size_t d = 0; d < 2; ++d)
                    EXPECT_NEAR(integrals[d][0], preceding_momentum[d], 2.e-12);
                preceding_momentum = {integrals[0][1], integrals[1][1]};
                EXPECT_NEAR(balance.sources.at(ids.first).accepted.area, .02, 1.e-12);
                EXPECT_NEAR(balance.targets.at(ids.second).area, transfer.arrival.area, 1.e-14);
                EXPECT_GT(transfer.arrival.first[0], transfer.departure.first[0]);
            }
        };
        const auto report = runCarried(transient, service, input, initial_solvers.factory, initial_solvers.linear,
                                       options, {4, 1.e-11}, {make_solvers, refresh, measure, publish_material},
                                       observers);
        EXPECT_TRUE(report.success) << report.message;
        EXPECT_EQ(report.steps_taken, 2);
        EXPECT_EQ(gates, 3);
        EXPECT_EQ(accepted, 2);
        EXPECT_EQ(completed, 2);
        EXPECT_EQ(measured, 2);
        EXPECT_GT(stages, accepted + 1);
        EXPECT_EQ(input.stepIndex(), 4);
        EXPECT_NEAR(input.dtPrev(), dt/2, 1.e-14);
        return;
    }
    std::shared_ptr<Carried> carried;
    const auto report = runCarried(transient, service, input, initial_solvers.factory, initial_solvers.linear,
                                   options, {4, 1.e-11}, {make_solvers, refresh}, {}, &carried);
    ASSERT_EQ(report.steps_taken, 1) << report.message;
    const auto& step = carried->accepted();
    auto& accepted_history = input;
    // The stage lies alpha_f dt into the step (dt, then times alpha_f), so the
    // map after the endpoint transfer spans the rest of the step bit for bit.
    double stage_elapsed = dt;
    stage_elapsed *= a.alpha_f;
    EXPECT_EQ(ts::test::bits(step.map_elapsed), ts::test::bits(dt - stage_elapsed));
    EXPECT_EQ(step.solves, 2);
    EXPECT_LE(step.trajectory_defect, 1.e-11);
    EXPECT_NEAR(accepted_history.time(), .25, 1.e-14);
    EXPECT_EQ(accepted_history.stepIndex(), 3);
    EXPECT_NEAR(accepted_history.dtPrev(), dt, 1.e-14);
    const auto field = FE::systems::capturePlanarMaterialSlots(system,
        FE::level_set::planarMaterialHistorySlots(accepted_history),
        *system.findAttachment<FE::systems::PlanarMaterialRegion>(), *step.layout, *step.cut);
    const auto endpoint = FE::systems::captureFeOrderedVectorCollectively(accepted_history.uPrev(), {});
    const auto previous = FE::systems::captureFeOrderedVectorCollectively(accepted_history.uPrev2(), {});
    for (FE::GlobalIndex row = 0; row < step.layout->numRows(); ++row) {
        EXPECT_NEAR(previous[system.fieldMap().componentToGlobal(u_field, 0, row)], speed, 1.e-9);
        EXPECT_NEAR(previous[system.fieldMap().componentToGlobal(p_field, 0, row)], pressure + .2, 1.e-9);
        const bool constrained = constrain_endpoint && row == 0;
        const double u_np1 = constrained ? .9 : speed + dt * acceleration;
        EXPECT_EQ(system.constraints().isConstrained(system.fieldMap().componentToGlobal(u_field, 0, row)), constrained);
        EXPECT_NEAR(field.value(0, row, 0), u_np1, 1.e-9);
        EXPECT_NEAR(field.value(0, row, 1), 0., 1.e-9);
        ASSERT_TRUE(field.rate(0, row, 0));
        const auto expected_rate = (u_np1 - speed) / (a.gamma * dt) - (1. - a.gamma) / a.gamma * acceleration;
        EXPECT_NEAR(*field.rate(0, row, 0), expected_rate, 1.e-8);
        EXPECT_NEAR(endpoint[system.fieldMap().componentToGlobal(p_field, 0, row)], pressure + .25, 1.e-9);
    }
    double area = 0., moment = 0.;
    for (const auto& rule : step.cut->domain.volumeQuadratureRules()) {
        if (rule.side != FE::geometry::CutIntegrationSide::Negative) continue;
        for (const auto& q : FE::geometry::mapCutQuadratureRuleToPhysical(system.meshAccess(), rule).points) {
            area += q.physical_weight;
            moment += q.physical_weight * q.physical_point[0];
        }
    }
    EXPECT_NEAR(area, .02, 1.e-13);
    EXPECT_NEAR(moment / area, .8/3. + dt * (speed + .5 * dt * acceleration), 1.e-10);
}

TEST(PlanarMaterialFlow, CorrectsAnAcceleratingDropAtTheGeneralizedAlphaStageAndTransfersTheEndpoint)
{
    checkAcceleratingDrop(false);
}

TEST(PlanarMaterialFlow, CarriesTheAbsoluteEndpointThroughEveryAttemptOfARebasedInterval)
{
    checkAcceleratingDrop(false, false, true);
}

TEST(PlanarMaterialFlow, ReimposesNewStrongEndpointConditionsAndReconcilesTheMaterialRate)
{
    checkAcceleratingDrop(true);
}
TEST(PlanarMaterialFlow, RetriesTheProjectedEndpointAndPublishesOnlyAcceptedIntervals)
{
    checkAcceleratingDrop(true, true);
}

TEST(PlanarMaterialFlow, PreparesAStageOnlyUnderAnIntegratorWithObservedAttempts)
{
    checkAcceleratingDrop(false, false, false, DropIntegrators::Gate);
}

TEST(PlanarMaterialFlow, MovesTheMaterialWithTheEndpointVelocityUnderBackwardEuler)
{
    checkAcceleratingDrop(false, false, false, DropIntegrators::BackwardEuler);
}

void traceAcceleratingDrop(const DropTrace& trace)
{
    checkAcceleratingDrop(trace.constrain_endpoint, false, false, DropIntegrators::GeneralizedAlpha, &trace);
}

// Characterization of the planar run (P1.6.1): four goldens per run (traceGolden).  The runs cover
// generalized-alpha corrections with an endpoint transfer, backward Euler, a run without a candidate gate, a
// gate retry at the first step with the history's dt words, decimal clocks of six and three steps from 0
// (fixed step and under a controller), two runs stopped by their step limit, retries exhausted by nonlinear
// failures and by a gate observer, a controller that refuses an acceptance, the correction bound with and
// without a controller, and an unresolved attempt interval.
TEST(PlanarMaterialFlow, TraceOfCorrectedGeneralizedAlphaStepsWithAnEndpointTransfer)
{
    traceAcceleratingDrop({.name = "ga_corrections_endpoint", .steps = 2., .geometry_iterations = 8,
                           .constrain_endpoint = true, .layout_revisions = true});
}

TEST(PlanarMaterialFlow, TraceOfABackwardEulerStep)
{
    traceAcceleratingDrop({.name = "backward_euler", .backward_euler = true});
}

TEST(PlanarMaterialFlow, TraceOfAStepWithoutACandidateGate)
{
    traceAcceleratingDrop({.name = "no_candidate_gate", .gate = DropTrace::Gate::None});
}

TEST(PlanarMaterialFlow, TraceOfAGateRetryAtTheFirstStep)
{
    traceAcceleratingDrop({.name = "first_step_gate_retry", .from_zero = true, .absorb_fraction = 1.e-2,
                           .control = DropTrace::Control::Constant, .gate = DropTrace::Gate::RejectFirst});
}

TEST(PlanarMaterialFlow, TraceOfASixStepDecimalClock)
{
    traceAcceleratingDrop({.name = "decimal_clock_fixed", .from_zero = true, .dt = .1, .steps = 6.});
}

TEST(PlanarMaterialFlow, TraceOfASixStepDecimalClockUnderAController)
{
    traceAcceleratingDrop({.name = "decimal_clock_controlled", .from_zero = true, .dt = .1, .steps = 6.,
                           .absorb_fraction = 1.e-2, .control = DropTrace::Control::Constant});
}

TEST(PlanarMaterialFlow, TraceOfAThreeStepDecimalClockThatLandsOnItsEnd)
{
    traceAcceleratingDrop({.name = "decimal_clock_landing", .from_zero = true, .dt = .1, .steps = 3.});
}

TEST(PlanarMaterialFlow, TraceOfARunStoppedAWholeStepShort)
{
    traceAcceleratingDrop({.name = "step_limit_whole_step", .steps = 3., .max_steps = 2});
}

TEST(PlanarMaterialFlow, TraceOfARunStoppedAFractionOfAStepShort)
{
    traceAcceleratingDrop({.name = "step_limit_fraction", .steps = 2.3, .max_steps = 2});
}

TEST(PlanarMaterialFlow, TraceOfRetriesExhaustedByNonlinearFailures)
{
    traceAcceleratingDrop({.name = "retries_nonlinear_failure", .control = DropTrace::Control::Constant,
                           .max_retries = 1, .newton_fails = true});
}

TEST(PlanarMaterialFlow, TraceOfRetriesExhaustedByAGateObserver)
{
    traceAcceleratingDrop({.name = "retries_gate_observer", .control = DropTrace::Control::Constant,
                           .max_retries = 1, .gate = DropTrace::Gate::RejectAll});
}

TEST(PlanarMaterialFlow, TraceOfAControllerThatRefusesAnAcceptance)
{
    traceAcceleratingDrop({.name = "controller_refuses_acceptance",
                           .control = DropTrace::Control::RejectFirstAcceptance});
}

TEST(PlanarMaterialFlow, TraceOfTheCorrectionBoundUnderAController)
{
    traceAcceleratingDrop({.name = "correction_bound_controlled", .geometry_iterations = 1,
                           .control = DropTrace::Control::Constant, .max_retries = 1});
}

TEST(PlanarMaterialFlow, TraceOfTheCorrectionBoundWithoutAController)
{
    traceAcceleratingDrop({.name = "correction_bound_fixed", .geometry_iterations = 1});
}

TEST(PlanarMaterialFlow, TraceOfAnUnresolvedAttemptInterval)
{
    traceAcceleratingDrop({.name = "unresolved_interval", .unresolved_end = true});
}

/// The predictor runs' controller: @p retries retries, each at half the rejected step, and 3/2 of an accepted
/// step next.
std::shared_ptr<FE::test::RecordingStepController> predictorController(int retries)
{
    return std::make_shared<FE::test::RecordingStepController>(
        std::make_shared<ts::SimpleStepController>(ts::SimpleStepControllerOptions{.max_retries = retries}),
        [](const ts::StepAttemptInfo& info, std::optional<ts::StepRejectReason> reason) {
            if (!reason) return ts::StepDecision{.accept = true, .next_dt = 3*info.dt/2};
            EXPECT_EQ(*reason, ts::StepRejectReason::CutTopologyChanged);
            return ts::StepDecision{.accept = false, .retry = true, .next_dt = info.dt/2};
        });
}

enum class ConflictRun { Direct, Adaptive, Exhausted, Fixed, Invalid, Shortened, CompletionError, DirectEndpoint, Endpoint };

/// With @p traces, every run of each mode is also traced by a recording participant that declares every
/// hook, with the controller's decisions and the outcome of each run, into (*traces)[mode].
void checkImageConflict(const FE::systems::CollectiveCommunicator& comm,
                        std::map<ConflictRun, FE::test::StepTraceRecord>* traces = nullptr)
{
    constexpr double dt = .125, start = .25, last_dt = .03125;
    using Triangle = FE::interfaces::PlanarMaterialTriangle;
    std::vector<double> reference_state;
    std::uint64_t reference_geometry{};
    for (const auto mode : {ConflictRun::DirectEndpoint, ConflictRun::Endpoint, ConflictRun::Direct,
                            ConflictRun::Adaptive, ConflictRun::Exhausted, ConflictRun::Fixed, ConflictRun::Invalid,
                            ConflictRun::Shortened, ConflictRun::CompletionError}) {
        SCOPED_TRACE(static_cast<int>(mode));
        const bool direct = mode == ConflictRun::Direct || mode == ConflictRun::DirectEndpoint;
        const bool adaptive = mode == ConflictRun::Adaptive || mode == ConflictRun::Endpoint;
        const bool endpoint = mode == ConflictRun::DirectEndpoint || mode == ConflictRun::Endpoint;
        const bool shortened = mode == ConflictRun::Shortened;
        const bool completion_error = mode == ConflictRun::CompletionError;
        const CellShape tri{CellFamily::Triangle, 3, 1};
        const std::vector<double> coordinates{0, 0, 1, 0, 0, 1, 1, 1};
        const std::vector<offset_t> offsets{0, 3, 6};
        const std::vector<index_t> vertices{0, 1, 2, 1, 3, 2};
        std::shared_ptr<Mesh> mesh;
#if FE_HAS_MPI
        if (comm.isParallel()) {
            mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
            mesh->build_from_arrays_global_and_partition(2, coordinates, offsets, vertices, {tri, tri},
                PartitionHint::Cells, 1, {{"partition_method", "block"}});
        } else
#endif
        {
            auto base = std::make_shared<MeshBase>();
            base->build_from_arrays(2, coordinates, offsets, vertices, {tri, tri});
            base->finalize();
            mesh = create_mesh(base);
        }
        struct {
            std::unique_ptr<FE::systems::FESystem> fe_system;
            std::unique_ptr<ts::TimeHistory> time_history;
            std::unique_ptr<FE::backends::BackendFactory> backend;
        } sim{std::make_unique<FE::systems::FESystem>(mesh)};
        auto& system = *sim.fe_system;
        const auto p1 = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
        const auto vec = std::make_shared<FE::spaces::ProductSpace>(p1, 2);
        const auto phi = system.addField({.name = "phi", .space = p1, .source_kind = FE::systems::FieldSourceKind::PrescribedData});
        auto geometry = FE::level_set::cutGeometry(system, *mesh,
            {.level_set_field_name = "phi", .domain_id = "drops", .interface_marker = 19328});
        (void)geometry.side(FE::forms::CutVolumeSide::Negative);
        ns::IncompressibleNavierStokesVMSOptions physics;
        physics.density = 1.;
        physics.viscosity = .02;
        physics.jit_policy.enable = false;
        physics.jit_policy.enable_was_explicitly_set = true;
        ns::FreeSurfaceBoundary surface;
        surface.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
        surface.interface_marker = 19328;
        surface.generated_interface_domain_id = "drops";
        surface.level_set_field_name = "phi";
        surface.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
        surface.carry_material_interface = true;
        physics.free_surface.push_back(surface);
        ns::IncompressibleNavierStokesVMSModule(vec, p1, physics).registerOn(system);
        system.setup();
        std::vector<double> values(mesh->n_vertices()), coefficients(system.fieldDofHandler(phi).getNumDofs());
        for (std::size_t v = 0; v < values.size(); ++v) {
            const auto x = mesh->get_vertex_coords(static_cast<index_t>(v));
            values[v] = x[0] + x[1] - .25;
        }
        (void)system.projectMeshVertexValuesToFieldCoefficients(phi, values, 1, coefficients);
        system.setPrescribedFieldCoefficients(phi, coefficients);
        (void)geometry.refresh();
        auto request = system.cutIntegrationContext()->levelSetGeometrySnapshots().front()->interfaceDomain().request();
        ++request.source.value_revision;
        // Opposing translations leave a positive gap at dt/2 and overlap at dt.
        // For generalized-alpha with rho = 1, the full step first overlaps at the endpoint.
        std::array<Triangle, 2> initial;
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const double x = i == 0 ? .125 : .375;
            auto& t = initial[i];
            t.source_parent_global_id = 0;
            t.source_region = i+1;
            t.source_coordinates = t.departure = t.arrival = {{{x, .125, 0}, {x+.125, .125, 0}, {x, .25, 0}}};
            t.interface_edges = {3*i+1, 3*i+2, 3*i+3};
        }
        std::vector<Triangle> owned;
        system.meshAccess().forEachOwnedCell([&](auto cell) {
            if (system.meshAccess().getCellGlobalId(cell) == 0) owned.assign(initial.begin(), initial.end());
        });
        const auto source = std::make_shared<FE::interfaces::PlanarMaterialCut>(
            FE::systems::buildDistributedPlanarMaterialCut(request, system.meshAccess(), owned, comm));
        const auto service = geometry.service();
        service->setMaterialSource("drops", source);
        (void)geometry.refresh();
        const auto original = FE::systems::preparePlanarMaterialStage(system, *source, dt, dt);
        system.setCutIntegrationContext(original.context);
        system.rebindCutFieldLayout();
        const auto* accepted_context = system.cutIntegrationContext();
        auto solvers = [&] {
            auto kind = FE::backends::BackendKind::Eigen;
            FE::backends::BackendFactory::CreateOptions backend;
            FE::backends::SolverOptions options;
            options.method = FE::backends::SolverMethod::Direct;
#if FE_HAS_MPI && defined(FE_HAS_FSILS)
            if (comm.isParallel()) {
                kind = FE::backends::BackendKind::FSILS;
                backend.mpi_comm = comm.native();
                backend.dof_permutation = system.dofPermutation();
                options.method = FE::backends::SolverMethod::GMRES;
                options.preconditioner = FE::backends::PreconditionerType::RowColumnScaling;
            }
#endif
            auto factory = FE::backends::BackendFactory::create(kind, backend);
            if (comm.isParallel()) (void)factory->createMatrix(*system.distributedSparsityIfAvailable("equations"));
            auto linear = factory->createLinearSolver(options);
            return ts::AttemptAlgebra{std::move(factory), std::move(linear)};
        };
        auto [factory, linear] = solvers();
        sim.backend = std::move(factory);
        const auto* accepted_factory = sim.backend.get();
        const auto n = system.dofHandler().getNumDofs();
        sim.time_history = std::make_unique<ts::TimeHistory>(ts::TimeHistory::allocate(*sim.backend, n, 2, true));
        auto& h = *sim.time_history;
        const auto& map = system.fieldMap();
        const auto u = map.getFieldIndex("u");
        std::vector<double> state(n);
        std::vector<std::uint64_t> left;
        for (const auto& piece : source->overlaps) {
            if (piece.source_region == initial[0].source_region) {
                const auto rows = original.layout->volumeRows(0, piece.target_region);
                left.insert(left.end(), rows.begin(), rows.end());
            }
        }
        left = FE::systems::collectiveGatherWords(left, comm, "find the left material component");
        for (FE::GlobalIndex row = 0; row < original.layout->numRows(); ++row)
            state[map.componentToGlobal(u, 0, row)] = std::ranges::find(left, row) == left.end() ? -.75 : .75;
        FE::systems::assignFeOrderedVectorCollectively(h.u(), state, comm);
        for (int k = 1; k <= h.historyDepth(); ++k) h.uPrevK(k).copyFrom(h.u());
        h.uDot().zero();
        h.setTime(start);
        h.setStepIndex(3);
        h.setDt(last_dt);
        h.setPrevDt(last_dt);
        h.primeDtHistory(last_dt);
        std::shared_ptr<FE::systems::TimeIntegrator> integrator = std::make_shared<FE::systems::BackwardDifferenceIntegrator>();
        if (endpoint) {
            const auto alpha = ts::utils::generalizedAlphaFirstOrderForStep(1., last_dt, dt);
            integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
                ts::GeneralizedAlphaFirstOrderIntegratorOptions{alpha.alpha_m, alpha.alpha_f, alpha.gamma, 0});
        }
        FE::systems::TransientSystem transient(system, integrator);
        ts::TimeLoopOptions options;
        options.t0 = start;
        options.t_end = start+dt/2;
        options.dt = direct || completion_error ? dt/2 : dt;
        options.max_steps = 1;
        options.adjust_last_step = shortened;
        options.scheme = endpoint ? ts::SchemeKind::GeneralizedAlpha : ts::SchemeKind::BackwardEuler;
        options.generalized_alpha_rho_inf = 1.;
        options.newton.residual_op = options.newton.jacobian_op = "equations";
        const auto controller = predictorController(mode == ConflictRun::Exhausted ? 0 : 1);
        if (adaptive || mode == ConflictRun::Exhausted || mode == ConflictRun::Invalid) options.step_controller = controller;
        auto* const trace = traces ? &(*traces)[mode] : nullptr;
        std::vector<std::string> trace_calls;
        std::shared_ptr<FE::test::RecordingStepParticipant> recorder;
        if (trace) {
            trace->host = &h;
            trace->state_digest = !comm.isParallel();
            recorder = std::make_shared<FE::test::RecordingStepParticipant>("drops", FE::test::kAllStepHooks, trace_calls);
            recorder->detail = trace;
            controller->detail = trace;
        }
        if (adaptive) {
            // One interval of the step without a controller: its predictor (or its endpoint, when the stage is
            // interior) meets itself, so the run ends before its first step with the step's refusal, the
            // material conflict's text, and keeps the committed state.
            auto one_step = options;
            one_step.step_controller = nullptr;
            one_step.t_end = start + dt;
            one_step.dt = dt;
            const auto refused = runCarried(transient, service, h, sim.backend, linear, one_step, {4, 1.e-10},
                                            {solvers, [&](const auto&) { (void)geometry.refresh(); }});
            EXPECT_FALSE(refused.success);
            EXPECT_EQ(refused.steps_taken, 0);
            EXPECT_EQ(refused.final_time, start);
            // The unlocalized contact of the two triangles at 1/3: found on the stage's trajectory when the stage
            // is the endpoint (a refusal before the support), else on the endpoint's (an endpoint refusal).
            const auto contact = [](const char* first_region, const char* second_region) {
                return std::string("unresolved material contact between source parent 0, region ") + first_region +
                       ", simplex 0 and source parent 0, region " + second_region +
                       ", simplex 0 at time [0.33333333333333331, 0.33333333333333337], step duration "
                       "[0.083333333333333329, 0.083333333333333343] in swept box [0.31249999999999994, "
                       "0.12499999999999999, 0.31250000000000006, 0.12500000000000003]";
            };
            EXPECT_EQ(refused.message, endpoint ? contact("4000489823355344587", "4624652887712141840")
                                                : contact("4000488723843716376", "4624653987223770051"));
            EXPECT_EQ(sim.backend.get(), accepted_factory);
            EXPECT_EQ(service->captureMaterialSource("drops"), source);
            EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
            EXPECT_EQ(h.time(), start);
            EXPECT_EQ(h.stepIndex(), 3);
            EXPECT_EQ(h.dt(), last_dt);
            EXPECT_EQ(h.dtPrev(), last_dt);
            EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.u(), comm), state);
        }
        std::optional<flow::EnergyParticipant> energy;
        if (mode == ConflictRun::Adaptive) {
            MeshComm energy_comm;
#if FE_HAS_MPI
            energy_comm = MeshComm(comm.native());
#endif
            energy.emplace(ts::StepContext{.sim=sim, .transient=transient,
                .transient_scheme={.canonical_name="backward_euler",
                    .stage_capabilities=ts::operatorStageCapabilities(options, transient.system().temporalOrder()),
                    .stage_record_name=ts::operatorStageRecordName(options),
                    .integration_source=ts::stepIntegrationSource(options)}, .active_comm=energy_comm,
                .current_extension_map_revision=[] { return std::optional<std::uint64_t>{}; }});
            ASSERT_TRUE(energy->complete_free_surface_energy_connector_available);
            energy->recordInitialBaseline(h);
        }
        int rejected = 0, accepted = 0, completed = 0;
        std::vector<double> starts;
        ts::TimeLoopCallbacks callbacks;
        callbacks.on_step_start = [&](const ts::TimeHistory& history) {
            starts.push_back(history.dt());
            EXPECT_EQ(&history, &h);
            EXPECT_EQ(history.time(), start);
            EXPECT_EQ(history.stepIndex(), 3);
            EXPECT_EQ(history.dtPrev(), last_dt);
            if (!endpoint && history.dt() == dt) {
                EXPECT_EQ(sim.backend.get(), accepted_factory);
                EXPECT_EQ(service->captureMaterialSource("drops"), source);
                EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
                EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.u(), comm), state);
            }
            if (energy) {
                energy->requireNoResidualWorkStageAtStepStart();
                energy->beginAttempt(history);
            }
        };
        callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& stage) {
            EXPECT_EQ(stage.time_level.prospective_attempt, static_cast<std::uint64_t>(starts.size()) - 1u);
            if (energy) energy->onCandidateStage(stage);
        };
        if (energy) {
            // The participant re-creates its residual scratch after each support the step installs.
            callbacks.on_support_installed = [&](const ts::SupportInstallation& installation) {
                energy->onSupportInstalled(installation);
            };
        }
        callbacks.on_step_candidate_ready = [&](ts::TimeHistory& history, const ts::NewtonReport&)
            -> std::optional<ts::StepRejectReason> {
            if (energy) energy->requireStagedResidualWorkForAcceptance(history, energy->free_surface_energy_attempt);
            return {};
        };
        callbacks.on_step_accepted = [&](const ts::TimeHistory& history) {
            ++accepted;
            if (energy) {
                energy->requireAcceptedResidualWorkStage(history);
                ASSERT_TRUE(energy->pending_free_surface_residual_work_stage);
                EXPECT_EQ(energy->pending_free_surface_residual_work_stage->attempt_index, 1);
                EXPECT_EQ(energy->free_surface_energy_attempt, 2u);
            }
        };
        callbacks.on_step_rejected = [&](const ts::TimeHistory& history, auto reason, const auto&) {
            ++rejected;
            EXPECT_EQ(starts, std::vector<double>{dt});
            EXPECT_EQ(history.dt(), dt);
            EXPECT_EQ(history.dtPrev(), last_dt);
            EXPECT_EQ(reason, ts::StepRejectReason::CutTopologyChanged);
            EXPECT_EQ(history.time(), start);
            EXPECT_EQ(history.stepIndex(), 3);
            EXPECT_EQ(sim.backend.get(), accepted_factory);
            EXPECT_EQ(service->captureMaterialSource("drops"), source);
            EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
            EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.u(), comm), state);
            EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.uPrev(), comm), state);
            EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.uPrev2(), comm), state);
            EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.uDot(), comm), std::vector<double>(state.size()));
            if (energy) {
                EXPECT_NO_THROW(energy->recordRejectedAttempt(history, reason));
            }
        };
        callbacks.on_step_completed = [&](const auto& history, const auto& resume) {
            ++completed;
            EXPECT_EQ(history.time(), start+dt/2);
            EXPECT_EQ(resume.step_index, 4);
            const auto expected = shortened ? dt : (adaptive ? 3*dt/4 : dt/2);
            EXPECT_EQ(resume.next_dt, expected);
            if (completion_error) throw std::runtime_error("checkpoint observer failure");
        };
        const auto run = [&] {
            try {
                auto report = runCarried(transient, service, h, sim.backend, linear, options,
                    {4, mode == ConflictRun::Invalid ? -1. : 1.e-10}, {solvers, [&](const auto&) { (void)geometry.refresh(); }},
                    recorder ? FE::test::withRecorder(callbacks, recorder) : callbacks);
                if (trace) trace->outcomes.push_back(FE::test::reportOutcome(report));
                return report;
            } catch (...) {
                if (trace) trace->outcomes.push_back(FE::test::thrownOutcome(std::current_exception()));
                throw;
            }
        };
        if (mode == ConflictRun::Invalid) {
            EXPECT_THROW((void)run(), std::invalid_argument);
            if (comm.isParallel()) {
                options.max_steps += comm.rank();
                EXPECT_THROW((void)run(), std::invalid_argument);
            }
            EXPECT_TRUE(controller->rejections().empty());
            EXPECT_TRUE(starts.empty());
            EXPECT_EQ(rejected, 0);
            EXPECT_EQ(completed, 0);
            continue;
        }
        if (completion_error) {
            EXPECT_THROW((void)run(), std::runtime_error);
            EXPECT_EQ(completed, 1);
            EXPECT_EQ(rejected, 0);
            EXPECT_EQ(h.time(), start + dt/2);
            EXPECT_EQ(h.stepIndex(), 4);
            EXPECT_EQ(service->captureMaterialSource("drops")->trajectorySourceDigest(), reference_geometry);
            continue;
        }
        const auto report = run();
        EXPECT_EQ(report.success, direct || adaptive || shortened) << report.message;
        EXPECT_EQ(accepted, completed);
        EXPECT_EQ(completed, direct || adaptive || shortened ? 1 : 0);
        EXPECT_EQ(rejected, direct || shortened ? 0 : 1);
        if (adaptive) EXPECT_EQ(starts, (std::vector<double>{dt, dt/2}));
        else EXPECT_EQ(starts, (std::vector<double>{direct || shortened ? dt/2 : dt}));
        if (energy) {
            const auto& rejected_energy = energy->free_surface_energy_ledger.rejectedAttempts();
            ASSERT_EQ(rejected_energy.size(), 1u);
            const auto& metadata = rejected_energy.front().metadata;
            EXPECT_EQ(metadata.step, 4u);
            EXPECT_EQ(metadata.attempt, 1u);
            EXPECT_EQ(metadata.time_before, start);
            EXPECT_EQ(metadata.time_after, start + dt);
            EXPECT_EQ(metadata.dt, dt);
        }
        if (adaptive || mode == ConflictRun::Exhausted) {
            ASSERT_EQ(controller->rejections().size(), 1u);
            const auto info = controller->rejections().front().info;
            EXPECT_EQ(info.step_index, 0);  // the run's step (G27 ledger row 2)
            EXPECT_EQ(info.attempt_index, 0);
            EXPECT_EQ(info.time, start);
            EXPECT_EQ(info.t_end, start+dt/2);
            EXPECT_EQ(info.dt, dt);
            EXPECT_EQ(info.dt_prev, last_dt);
            EXPECT_EQ(info.nonlinear_converged, endpoint);
        }
        if (direct) {
            reference_state = FE::systems::captureFeOrderedVectorCollectively(h.uPrev(), comm);
            reference_geometry = service->captureMaterialSource("drops")->trajectorySourceDigest();
        } else if (adaptive) {
            ASSERT_EQ(controller->acceptances().size(), 1u);
            EXPECT_EQ(controller->acceptances().front().info.attempt_index, 1);
            EXPECT_EQ(FE::systems::captureFeOrderedVectorCollectively(h.uPrev(), comm), reference_state);
            EXPECT_EQ(service->captureMaterialSource("drops")->trajectorySourceDigest(), reference_geometry);
        } else if (!shortened) {
            EXPECT_EQ(h.time(), start);
            EXPECT_EQ(h.stepIndex(), 3);
            EXPECT_EQ(h.dt(), last_dt);
            EXPECT_EQ(h.dtPrev(), last_dt);
            EXPECT_EQ(service->captureMaterialSource("drops"), source);
        }
        if (mode == ConflictRun::Fixed) {
            callbacks.on_step_rejected = [&](const auto& history, auto, const auto&) {
                EXPECT_EQ(history.dt(), dt);
                throw std::runtime_error("rejection observer failure");
            };
            EXPECT_THROW((void)run(), std::runtime_error);
            EXPECT_EQ(h.dt(), last_dt);
            EXPECT_EQ(h.dtPrev(), last_dt);
            EXPECT_EQ(service->captureMaterialSource("drops"), source);
            EXPECT_EQ(system.cutIntegrationContext(), accepted_context);
        }
    }
}

TEST(PlanarMaterialFlow, RetriesOverlappingPositivePredictorFromTheCommittedState)
{
    checkImageConflict({});
}

// The predictor and endpoint conflict runs traced (P1.6.1): every mode's runs with their goldens.
TEST(PlanarMaterialFlow, TraceOfPredictorAndEndpointConflictRuns)
{
    std::map<ConflictRun, FE::test::StepTraceRecord> traces;
    checkImageConflict({}, &traces);
    const std::map<ConflictRun, std::string> names{
        {ConflictRun::Direct, "conflict_direct"}, {ConflictRun::Adaptive, "conflict_adaptive"},
        {ConflictRun::Exhausted, "conflict_exhausted"}, {ConflictRun::Fixed, "conflict_fixed"},
        {ConflictRun::Invalid, "conflict_invalid"}, {ConflictRun::Shortened, "conflict_shortened"},
        {ConflictRun::CompletionError, "conflict_completion_error"},
        {ConflictRun::DirectEndpoint, "conflict_direct_endpoint"}, {ConflictRun::Endpoint, "conflict_endpoint"}};
    ASSERT_EQ(traces.size(), names.size());
    for (const auto& [mode, name] : names) FE::test::expectStepTrace(traces.at(mode), traceGolden(name), name);
}


#if FE_HAS_MPI && defined(FE_HAS_FSILS)
TEST(PlanarMaterialFlowMPI, CoordinatesImageConflictAndCompletionOnAnEmptyReceiver)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "requires two owners";
    checkImageConflict(comm);
}
#endif

TEST(PlanarMaterialFlow, MeasuresIndependentAffineMomentaInTheOldAndNewPhysicalAreas)
{
    using Triangle = FE::interfaces::PlanarMaterialTriangle;
    using Coordinates = FE::interfaces::PlanarTriangleCoordinates;
    const CellShape shape{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, {0,0, 1,0, 0,1}, {0,3}, {0,1,2}, {shape});
    base->set_vertex_gids({0,1,2});
    base->set_cell_gids({0});
    base->finalize();
    const auto native = create_mesh(base);
    const FE::assembly::MeshAccess mesh(*native);
    const FE::systems::CollectiveCommunicator comm;
    FE::interfaces::CutInterfaceDomainRequest request;
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator("drop", 1, 1);
    request.generated_domain_id = "drops";
    request.interface_marker = 17;
    request.quadrature_order = 2;
    std::array<Triangle, 2> seeds;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        const double x = i ? .5 : .125;
        auto& t = seeds[i];
        t.source_parent_global_id = 0;
        t.source_region = i + 1;
        t.interface_edges = {3*i+1,3*i+2,3*i+3};
        t.source_coordinates = t.departure = t.arrival = {{{x,.125,0}, {x+.125,.125,0}, {x,.25,0}}};
    }
    const auto source = FE::systems::buildDistributedPlanarMaterialCut(request, mesh, seeds, comm);
    const auto old_layout = FE::dofs::buildPlanarMaterialP1Layout(source, mesh, comm);
    auto motion = FE::systems::conformingPlanarMaterialSources(source, mesh, comm);
    for (auto& t : motion) {
        Coordinates displacement{};
        const bool left = t.departure[0][0] < .4;
        for (std::size_t j = 0; j < 3; ++j) {
            const auto& x = t.departure[j];
            if (left) displacement[j][0] = .03125 + .5 * (x[0] - .125);
            else displacement[j][1] = -.5 * (x[1] - .125);
        }
        t = t.withVertexDisplacements(displacement);
    }
    ++request.source.value_revision;
    const auto target = FE::systems::buildDistributedPlanarMaterialCut(request, mesh, motion, comm);
    const auto new_layout = FE::dofs::buildPlanarMaterialP1Layout(target, mesh, comm);
    const auto velocity = [](bool left, bool arrival, double x, double y) {
        const double offset = left ? 1. : -3.;
        return arrival ? std::array{offset + y, -offset + 2*x} : std::array{offset + 2*x-y, offset - x-y};
    };
    const auto coefficients = [&](const auto& cut, const auto& layout, bool arrival) {
        std::vector<std::array<double, 2>> values(layout.numRows());
        for (const auto& r : cut.domain.volumeRegions()) {
            if (r.side != FE::geometry::CutIntegrationSide::Negative) continue;
            const bool left = r.centroid[0] < .4;
            for (const auto row : layout.ownerVolumeRows(0, r.stable_id)) {
                const auto vertex = layout.key(row).vertex_global_id;
                values[row] = velocity(left, arrival, vertex == 1 ? 1. : 0., vertex == 2 ? 1. : 0.);
            }
        }
        return values;
    };
    const auto old = coefficients(source, old_layout, false), now = coefficients(target, new_layout, true);
    constexpr double rho = 2.5, old_area = .125 * .125 / 2;
    constexpr FE::systems::PlanarMaterialFieldBalanceTexts texts{"interval words", "interval refused"};
    const auto measured = FE::systems::measurePlanarMaterialFieldBalance(source,old_layout,target,new_layout,
        motion,mesh,mesh,1.,2.,1.,{2,rho,[&](auto row, auto d) { return old.at(row)[d]; },
        [&](auto row, auto d) { return now.at(row)[d]; }},texts,comm);
    ASSERT_EQ(measured.integrals.size(), 2u);
    for (const auto& [ids, integrals] : measured.integrals) {
        const auto& geometry = measured.geometry.transfers.at(ids);
        const bool left = geometry.departure.first[0] < .4 * old_area;
        const double x = (left ? .125 : .5) + .125/3, y = .125 + .125/3;
        const auto u = velocity(left, false, x, y);
        const auto v = velocity(left, true, left ? x + .03125 + .5*(x-.125) : x, left ? y : y - .5*(y-.125));
        const double new_area = old_area * (left ? 1.5 : .5);
        EXPECT_DOUBLE_EQ(geometry.departure.area, old_area);
        EXPECT_DOUBLE_EQ(geometry.arrival.area, new_area);
        for (std::size_t d = 0; d < 2; ++d) {
            EXPECT_NEAR(integrals[d][0], rho * old_area * u[d], 2.e-15);
            EXPECT_NEAR(integrals[d][1], rho * new_area * v[d], 2.e-15);
        }
    }
}

const FE::test::StepTraceGolden& traceGolden(const std::string& name)
{
    static const std::map<std::string, FE::test::StepTraceGolden> goldens{
        {"backward_euler", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fcb2bdbd06406080 report=converged:3",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.25 fraction=1",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fcb2bdbd06406080 report=converged:3",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:3",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=a1a85a176aae8ace report=converged:3",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.25 fraction=1",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=a1a85a176aae8ace report=converged:3",
                "drop.ready size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=a1a85a176aae8ace report=converged:3 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=a1a85a176aae8ace",
                "drop.accepted size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a1a85a176aae8ace",
                "drop.completed size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a1a85a176aae8ace next_dt=0.05 next_order=0 resume_step=3 dt_history=0.04999999999999999,0.035",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.25 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
            },
        }},
        {"conflict_adaptive", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.rejected size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd reason=CutTopologyChanged report=none",
                "drops.start size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.3125 solve_dt=0.0625",
                "drops.nonlinear_done size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=1 start=0.25 end=0.3125 dt=0.0625 state_time=0.3125 fraction=1",
                "drops.before_accept size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0 reason=none",
                "drops.commit_ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.accepted size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd",
                "drops.completed size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd next_dt=0.09375 next_order=0 resume_step=4 dt_history=0.0625,0.03125",
                "controller.rejected time=0.25 t_end=0.3125 dt=0.125 prev=0.03125 attempt=0 converged=0 reason=CutTopologyChanged -> accept=0 retry=1 next_dt=0.0625",
                "controller.accepted time=0.25 t_end=0.3125 dt=0.0625 prev=0.03125 attempt=1 converged=1 -> accept=1 retry=0 next_dt=0.09375",
            },
            .dt_updates = {
                "drops.dt old=0.125 new=0.0625 step=0 attempt=0",
                "drops.dt old=0.125 new=0.09375 step=0 attempt=1",
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.3125 message=",
            },
            .supports = {
                "drops.support epoch=1 role=stage step=4 attempt=1 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
        }},
        {"conflict_completion_error", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.3125 solve_dt=0.0625",
                "drops.nonlinear_done size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=0 start=0.25 end=0.3125 dt=0.0625 state_time=0.3125 fraction=1",
                "drops.before_accept size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0 reason=none",
                "drops.commit_ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.accepted size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd",
                "drops.completed size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd next_dt=0.0625 next_order=0 resume_step=4 dt_history=0.0625,0.03125",
            },
            .dt_updates = {
            },
            .outcomes = {
                "throw runtime_error what=checkpoint observer failure",
            },
            .supports = {
                "drops.support epoch=1 role=stage step=4 attempt=0 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
        }},
        {"conflict_direct", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.3125 solve_dt=0.0625",
                "drops.nonlinear_done size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=0 start=0.25 end=0.3125 dt=0.0625 state_time=0.3125 fraction=1",
                "drops.before_accept size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0 reason=none",
                "drops.commit_ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.accepted size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd",
                "drops.completed size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd next_dt=0.0625 next_order=0 resume_step=4 dt_history=0.0625,0.03125",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.3125 message=",
            },
            .supports = {
                "drops.support epoch=1 role=stage step=4 attempt=0 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
        }},
        {"conflict_direct_endpoint", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.3125 solve_dt=0.0625",
                "drops.nonlinear_done size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=0 start=0.25 end=0.3125 dt=0.0625 state_time=0.28125 fraction=0.5",
                "drops.before_accept size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0 reason=none",
                "drops.commit_ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.accepted size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd",
                "drops.completed size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd next_dt=0.0625 next_order=0 resume_step=4 dt_history=0.0625,0.03125",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.3125 message=",
            },
            .supports = {
                "drops.support epoch=1 role=stage step=4 attempt=0 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.support epoch=2 role=endpoint step=4 attempt=0 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
        }},
        {"conflict_endpoint", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.375 solve_dt=0.125",
                "drops.nonlinear_done size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=0 start=0.25 end=0.375 dt=0.125 state_time=0.3125 fraction=0.5",
                "drops.before_accept size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.discarded size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.rejected size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd reason=CutTopologyChanged report=converged:0",
                "drops.start size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.3125 solve_dt=0.0625",
                "drops.nonlinear_done size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=1 start=0.25 end=0.3125 dt=0.0625 state_time=0.28125 fraction=0.5",
                "drops.before_accept size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0 reason=none",
                "drops.commit_ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.accepted size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd",
                "drops.completed size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd next_dt=0.09375 next_order=0 resume_step=4 dt_history=0.0625,0.03125",
                "controller.rejected time=0.25 t_end=0.3125 dt=0.125 prev=0.03125 attempt=0 converged=1 reason=CutTopologyChanged -> accept=0 retry=1 next_dt=0.0625",
                "controller.accepted time=0.25 t_end=0.3125 dt=0.0625 prev=0.03125 attempt=1 converged=1 -> accept=1 retry=0 next_dt=0.09375",
            },
            .dt_updates = {
                "drops.dt old=0.125 new=0.0625 step=0 attempt=0",
                "drops.dt old=0.125 new=0.09375 step=0 attempt=1",
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.3125 message=",
            },
            .supports = {
                "drops.support epoch=1 role=stage step=4 attempt=0 correction=0 size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.support epoch=2 role=stage step=4 attempt=1 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.support epoch=3 role=endpoint step=4 attempt=1 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
        }},
        {"conflict_exhausted", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.rejected size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd reason=CutTopologyChanged report=none",
                "controller.rejected time=0.25 t_end=0.3125 dt=0.125 prev=0.03125 attempt=0 converged=0 reason=CutTopologyChanged -> accept=0 retry=1 next_dt=0.0625",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0.25 message=unresolved material contact between source parent 0, region 4000488723843716376, simplex 0 and source parent 0, region 4624653987223770051, simplex 0 at time [0.33333333333333331, 0.33333333333333337], step duration [0.083333333333333329, 0.083333333333333343] in swept box [0.31249999999999994, 0.12499999999999999, 0.31250000000000006, 0.12500000000000003]",
            },
        }},
        {"conflict_fixed", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.rejected size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd reason=CutTopologyChanged report=none",
                "drops.start size=18 time=0.25 dt=0.125 end=0.375 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0.25 message=unresolved material contact between source parent 0, region 4000488723843716376, simplex 0 and source parent 0, region 4624653987223770051, simplex 0 at time [0.33333333333333331, 0.33333333333333337], step duration [0.083333333333333329, 0.083333333333333343] in swept box [0.31249999999999994, 0.12499999999999999, 0.31250000000000006, 0.12500000000000003]",
                "throw runtime_error what=rejection observer failure",
            },
        }},
        {"conflict_invalid", {
            .hooks = {
            },
            .dt_updates = {
            },
            .outcomes = {
                "throw invalid_argument what=invalid first-order planar material fluid step",
            },
        }},
        {"conflict_shortened", {
            .hooks = {
                "drops.start size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.before_solve size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd solve_time=0.3125 solve_dt=0.0625",
                "drops.nonlinear_done size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.stage size=18 step=4 attempt=0 start=0.25 end=0.3125 dt=0.0625 state_time=0.3125 fraction=1",
                "drops.before_accept size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0",
                "drops.ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd report=converged:0 reason=none",
                "drops.commit_ready size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
                "drops.accepted size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd",
                "drops.completed size=18 time=0.3125 dt=0.0625 end=0.375 prev=0.0625 step=4 host=1 state=99a2b0f2a9e157cd next_dt=0.125 next_order=0 resume_step=4 dt_history=0.0625,0.03125",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.3125 message=",
            },
            .supports = {
                "drops.support epoch=1 role=stage step=4 attempt=0 correction=0 size=18 time=0.25 dt=0.0625 end=0.3125 prev=0.03125 step=3 host=1 state=99a2b0f2a9e157cd",
            },
        }},
        {"controller_refuses_acceptance", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78 report=converged:1 reason=none",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.225 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=34f072402a864e78 report=converged:1",
                "drop.stage size=9 step=3 attempt=2 start=0.2 end=0.225 dt=0.024999999999999994 state_time=0.21666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=34f072402a864e78 report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.225 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=fdacc3884bdcc33f report=converged:1",
                "drop.stage size=9 step=3 attempt=3 start=0.2 end=0.225 dt=0.024999999999999994 state_time=0.21666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=fdacc3884bdcc33f report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=a90aed60f5c65704 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=a90aed60f5c65704",
                "drop.accepted size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=a90aed60f5c65704",
                "drop.completed size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=a90aed60f5c65704 next_dt=0.024999999999999994 next_order=0 resume_step=3 dt_history=0.024999999999999994,0.035",
                "drop.start size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=74584fa67c98025b",
                "drop.before_solve size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=74584fa67c98025b solve_time=0.25 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=5d14b46da05edbe7 report=converged:1",
                "drop.stage size=9 step=4 attempt=0 start=0.225 end=0.25 dt=0.024999999999999994 state_time=0.24166666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=5d14b46da05edbe7 report=converged:1",
                "drop.discarded size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=74584fa67c98025b",
                "drop.rejected size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=74584fa67c98025b reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=fecbdf21bb5ffc8d",
                "drop.before_solve size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=fecbdf21bb5ffc8d solve_time=0.25 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=b4033ca5fee90ed8 report=converged:1",
                "drop.stage size=9 step=4 attempt=1 start=0.225 end=0.25 dt=0.024999999999999994 state_time=0.24166666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=b4033ca5fee90ed8 report=converged:1",
                "drop.ready size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=3df657e77346e9bd report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=3df657e77346e9bd",
                "drop.accepted size=9 time=0.25 dt=0.024999999999999994 end=0.275 prev=0.024999999999999994 step=4 host=1 state=3df657e77346e9bd",
                "drop.completed size=9 time=0.25 dt=0.024999999999999994 end=0.275 prev=0.024999999999999994 step=4 host=1 state=3df657e77346e9bd next_dt=0.024999999999999994 next_order=0 resume_step=4 dt_history=0.024999999999999994,0.024999999999999994",
                "controller.accepted time=0.2 t_end=0.25 dt=0.04999999999999999 prev=0.035 attempt=0 converged=1 -> accept=0 retry=1 next_dt=0.024999999999999994",
                "controller.accepted time=0.2 t_end=0.25 dt=0.024999999999999994 prev=0.035 attempt=1 converged=1 -> accept=1 retry=0 next_dt=0.024999999999999994",
                "controller.accepted time=0.225 t_end=0.25 dt=0.024999999999999994 prev=0.024999999999999994 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.024999999999999994",
            },
            .dt_updates = {
                "drop.dt old=0.04999999999999999 new=0.024999999999999994 step=0 attempt=0",
                "drop.dt old=0.05 new=0.024999999999999994 step=0 attempt=1",
            },
            .outcomes = {
                "report success=1 steps=2 final_time=0.25 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.support epoch=4 role=stage step=3 attempt=2 correction=0 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=5 role=stage step=3 attempt=3 correction=1 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=6 role=endpoint step=3 attempt=3 correction=1 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=a90aed60f5c65704",
                "drop.support epoch=7 role=stage step=4 attempt=0 correction=0 size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=74584fa67c98025b",
                "drop.support epoch=8 role=stage step=4 attempt=1 correction=1 size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=fecbdf21bb5ffc8d",
                "drop.support epoch=9 role=endpoint step=4 attempt=1 correction=1 size=9 time=0.225 dt=0.024999999999999994 end=0.25 prev=0.024999999999999994 step=3 host=1 state=3df657e77346e9bd",
            },
        }},
        {"correction_bound_controlled", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.225 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=34f072402a864e78 report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.225 dt=0.024999999999999994 state_time=0.21666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=34f072402a864e78 report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "controller.rejected time=0.2 t_end=0.25 dt=0.04999999999999999 prev=0.035 attempt=0 converged=1 reason=ErrorTooLarge -> accept=0 retry=1 next_dt=0.024999999999999994",
                "controller.rejected time=0.2 t_end=0.25 dt=0.024999999999999994 prev=0.035 attempt=1 converged=1 reason=ErrorTooLarge -> accept=0 retry=1 next_dt=0.012499999999999997",
            },
            .dt_updates = {
                "drop.dt old=0.04999999999999999 new=0.024999999999999994 step=0 attempt=0",
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0.2 message=material interface did not converge within 1 geometry iterations, displacement defect 0.000167: rejected: error too large",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=0 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
            },
        }},
        {"correction_bound_fixed", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
            },
            .dt_updates = {
            },
            .outcomes = {
                "throw runtime_error what=material interface did not converge within 1 geometry iterations, displacement defect 0.000667",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
            },
        }},
        {"decimal_clock_controlled", {
            .hooks = {
                "drop.start size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 solve_time=0.1 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=eb5a69b12d672041 report=converged:1",
                "drop.stage size=9 step=1 attempt=0 start=0 end=0.1 dt=0.1 state_time=0.06666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=eb5a69b12d672041 report=converged:1",
                "drop.discarded size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 solve_time=0.1 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=2d66c3907f36eedc report=converged:1",
                "drop.stage size=9 step=1 attempt=1 start=0 end=0.1 dt=0.1 state_time=0.06666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=2d66c3907f36eedc report=converged:1",
                "drop.ready size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a",
                "drop.accepted size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=5f21d1a1886bc24a",
                "drop.completed size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=5f21d1a1886bc24a next_dt=0.1 next_order=0 resume_step=1 dt_history=0.1,0.1",
                "drop.start size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.before_solve size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad solve_time=0.2 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=349d0def6802ab2e report=converged:1",
                "drop.stage size=9 step=2 attempt=0 start=0.1 end=0.2 dt=0.1 state_time=0.16666666666666669 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=349d0def6802ab2e report=converged:1",
                "drop.discarded size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.rejected size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a",
                "drop.before_solve size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a solve_time=0.2 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=b91c199825a9ab75 report=converged:1",
                "drop.stage size=9 step=2 attempt=1 start=0.1 end=0.2 dt=0.1 state_time=0.16666666666666669 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=b91c199825a9ab75 report=converged:1",
                "drop.ready size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de",
                "drop.accepted size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a26ada42519621de",
                "drop.completed size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a26ada42519621de next_dt=0.1 next_order=0 resume_step=2 dt_history=0.1,0.1",
                "drop.start size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.before_solve size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933 solve_time=0.30000000000000004 solve_dt=0.10000000000000003",
                "drop.nonlinear_done size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a7946db52e221a79 report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.30000000000000004 dt=0.10000000000000003 state_time=0.2666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a7946db52e221a79 report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.rejected size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc",
                "drop.before_solve size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc solve_time=0.30000000000000004 solve_dt=0.10000000000000003",
                "drop.nonlinear_done size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=d97eade4d8e05c09 report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.30000000000000004 dt=0.10000000000000003 state_time=0.2666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=d97eade4d8e05c09 report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=50683bf1a4fa1e66 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=50683bf1a4fa1e66",
                "drop.accepted size=9 time=0.30000000000000004 dt=0.10000000000000003 end=0.4000000000000001 prev=0.10000000000000003 step=3 host=1 state=50683bf1a4fa1e66",
                "drop.completed size=9 time=0.30000000000000004 dt=0.10000000000000003 end=0.4000000000000001 prev=0.10000000000000003 step=3 host=1 state=50683bf1a4fa1e66 next_dt=0.1 next_order=0 resume_step=3 dt_history=0.10000000000000003,0.1",
                "drop.start size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=21abe8ae4510699e",
                "drop.before_solve size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=21abe8ae4510699e solve_time=0.4 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=71edf4a23c877dae report=converged:1",
                "drop.stage size=9 step=4 attempt=0 start=0.30000000000000004 end=0.4 dt=0.09999999999999998 state_time=0.3666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=71edf4a23c877dae report=converged:1",
                "drop.discarded size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=21abe8ae4510699e",
                "drop.rejected size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=21abe8ae4510699e reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=48509c717e1e651e",
                "drop.before_solve size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=48509c717e1e651e solve_time=0.4 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=7e7bc447006699df report=converged:1",
                "drop.stage size=9 step=4 attempt=1 start=0.30000000000000004 end=0.4 dt=0.09999999999999998 state_time=0.3666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=7e7bc447006699df report=converged:1",
                "drop.ready size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.10000000000000003 step=3 host=1 state=0c99ba3782a6aeab report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.10000000000000003 step=3 host=1 state=0c99ba3782a6aeab",
                "drop.accepted size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0c99ba3782a6aeab",
                "drop.completed size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0c99ba3782a6aeab next_dt=0.09999999999999998 next_order=0 resume_step=4 dt_history=0.09999999999999998,0.10000000000000003",
                "drop.start size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=1408fc17d34ec817",
                "drop.before_solve size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=1408fc17d34ec817 solve_time=0.5 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=37d11a380287ba0b report=converged:1",
                "drop.stage size=9 step=5 attempt=0 start=0.4 end=0.5 dt=0.09999999999999998 state_time=0.4666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=37d11a380287ba0b report=converged:1",
                "drop.discarded size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=1408fc17d34ec817",
                "drop.rejected size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=1408fc17d34ec817 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=5076bdd6ac41e962",
                "drop.before_solve size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=5076bdd6ac41e962 solve_time=0.5 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=5e6c5e974347d14c report=converged:1",
                "drop.stage size=9 step=5 attempt=1 start=0.4 end=0.5 dt=0.09999999999999998 state_time=0.4666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=5e6c5e974347d14c report=converged:1",
                "drop.ready size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=a5e3f0cf540fa837 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=a5e3f0cf540fa837",
                "drop.accepted size=9 time=0.5 dt=0.09999999999999998 end=0.6 prev=0.09999999999999998 step=5 host=1 state=a5e3f0cf540fa837",
                "drop.completed size=9 time=0.5 dt=0.09999999999999998 end=0.6 prev=0.09999999999999998 step=5 host=1 state=a5e3f0cf540fa837 next_dt=0.09999999999999998 next_order=0 resume_step=5 dt_history=0.09999999999999998,0.09999999999999998",
                "drop.start size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=3bec3b9c7d45a68d",
                "drop.before_solve size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=3bec3b9c7d45a68d solve_time=0.6000000000000001 solve_dt=0.10000000000000009",
                "drop.nonlinear_done size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=6ac9a84d296ecf19 report=converged:1",
                "drop.stage size=9 step=6 attempt=0 start=0.5 end=0.6000000000000001 dt=0.10000000000000009 state_time=0.5666666666666668 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=6ac9a84d296ecf19 report=converged:1",
                "drop.discarded size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=3bec3b9c7d45a68d",
                "drop.rejected size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=3bec3b9c7d45a68d reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=bd9b2ab4c2f0d5e3",
                "drop.before_solve size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=bd9b2ab4c2f0d5e3 solve_time=0.6000000000000001 solve_dt=0.10000000000000009",
                "drop.nonlinear_done size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=d3bdbe841e4efac4 report=converged:1",
                "drop.stage size=9 step=6 attempt=1 start=0.5 end=0.6000000000000001 dt=0.10000000000000009 state_time=0.5666666666666668 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=d3bdbe841e4efac4 report=converged:1",
                "drop.ready size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=349f77522d630424 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=349f77522d630424",
                "drop.accepted size=9 time=0.6000000000000001 dt=0.10000000000000009 end=0.7000000000000002 prev=0.10000000000000009 step=6 host=1 state=349f77522d630424",
                "drop.completed size=9 time=0.6000000000000001 dt=0.10000000000000009 end=0.7000000000000002 prev=0.10000000000000009 step=6 host=1 state=349f77522d630424 next_dt=0.1 next_order=0 resume_step=6 dt_history=0.10000000000000009,0.09999999999999998",
                "controller.accepted time=0 t_end=0.6000000000000001 dt=0.1 prev=0.1 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.1",
                "controller.accepted time=0.1 t_end=0.6000000000000001 dt=0.1 prev=0.1 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.1",
                "controller.accepted time=0.2 t_end=0.6000000000000001 dt=0.10000000000000003 prev=0.1 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.1",
                "controller.accepted time=0.30000000000000004 t_end=0.6000000000000001 dt=0.09999999999999998 prev=0.10000000000000003 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.09999999999999998",
                "controller.accepted time=0.4 t_end=0.6000000000000001 dt=0.09999999999999998 prev=0.09999999999999998 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.09999999999999998",
                "controller.accepted time=0.5 t_end=0.6000000000000001 dt=0.10000000000000009 prev=0.09999999999999998 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.1",
            },
            .dt_updates = {
                "drop.dt old=0.1 new=0.09999999999999998 step=3 attempt=0",
                "drop.dt old=0.09999999999999998 new=0.1 step=5 attempt=0",
            },
            .outcomes = {
                "report success=1 steps=6 final_time=0.6000000000000001 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=1 attempt=0 correction=0 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=1 attempt=1 correction=1 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=1 attempt=1 correction=1 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a",
                "drop.support epoch=4 role=stage step=2 attempt=0 correction=0 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.support epoch=5 role=stage step=2 attempt=1 correction=1 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a",
                "drop.support epoch=6 role=endpoint step=2 attempt=1 correction=1 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de",
                "drop.support epoch=7 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.support epoch=8 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.10000000000000003 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc",
                "drop.support epoch=9 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=50683bf1a4fa1e66",
                "drop.support epoch=10 role=stage step=4 attempt=0 correction=0 size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=21abe8ae4510699e",
                "drop.support epoch=11 role=stage step=4 attempt=1 correction=1 size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.10000000000000003 step=3 host=1 state=48509c717e1e651e",
                "drop.support epoch=12 role=endpoint step=4 attempt=1 correction=1 size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.10000000000000003 step=3 host=1 state=0c99ba3782a6aeab",
                "drop.support epoch=13 role=stage step=5 attempt=0 correction=0 size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=1408fc17d34ec817",
                "drop.support epoch=14 role=stage step=5 attempt=1 correction=1 size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=5076bdd6ac41e962",
                "drop.support epoch=15 role=endpoint step=5 attempt=1 correction=1 size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=a5e3f0cf540fa837",
                "drop.support epoch=16 role=stage step=6 attempt=0 correction=0 size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=3bec3b9c7d45a68d",
                "drop.support epoch=17 role=stage step=6 attempt=1 correction=1 size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=bd9b2ab4c2f0d5e3",
                "drop.support epoch=18 role=endpoint step=6 attempt=1 correction=1 size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=349f77522d630424",
            },
        }},
        {"decimal_clock_fixed", {
            .hooks = {
                "drop.start size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 solve_time=0.1 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=eb5a69b12d672041 report=converged:1",
                "drop.stage size=9 step=1 attempt=0 start=0 end=0.1 dt=0.1 state_time=0.06666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=eb5a69b12d672041 report=converged:1",
                "drop.discarded size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 solve_time=0.1 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=2d66c3907f36eedc report=converged:1",
                "drop.stage size=9 step=1 attempt=1 start=0 end=0.1 dt=0.1 state_time=0.06666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=2d66c3907f36eedc report=converged:1",
                "drop.ready size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a",
                "drop.accepted size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=5f21d1a1886bc24a",
                "drop.completed size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=5f21d1a1886bc24a next_dt=0.1 next_order=0 resume_step=1 dt_history=0.1,0.1",
                "drop.start size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.before_solve size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad solve_time=0.2 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=349d0def6802ab2e report=converged:1",
                "drop.stage size=9 step=2 attempt=0 start=0.1 end=0.2 dt=0.1 state_time=0.16666666666666669 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=349d0def6802ab2e report=converged:1",
                "drop.discarded size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.rejected size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a",
                "drop.before_solve size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a solve_time=0.2 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=b91c199825a9ab75 report=converged:1",
                "drop.stage size=9 step=2 attempt=1 start=0.1 end=0.2 dt=0.1 state_time=0.16666666666666669 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=b91c199825a9ab75 report=converged:1",
                "drop.ready size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de",
                "drop.accepted size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a26ada42519621de",
                "drop.completed size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a26ada42519621de next_dt=0.1 next_order=0 resume_step=2 dt_history=0.1,0.1",
                "drop.start size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.before_solve size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933 solve_time=0.30000000000000004 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=099b85a1bb914c89 report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.30000000000000004 dt=0.1 state_time=0.26666666666666666 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=099b85a1bb914c89 report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.rejected size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc",
                "drop.before_solve size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc solve_time=0.30000000000000004 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a84d08f13975c914 report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.30000000000000004 dt=0.1 state_time=0.26666666666666666 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a84d08f13975c914 report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=0ade06f4c209033c report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=0ade06f4c209033c",
                "drop.accepted size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ade06f4c209033c",
                "drop.completed size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ade06f4c209033c next_dt=0.1 next_order=0 resume_step=3 dt_history=0.1,0.1",
                "drop.start size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=e182695d0071b957",
                "drop.before_solve size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=e182695d0071b957 solve_time=0.4 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=ccd79459b111f270 report=converged:1",
                "drop.stage size=9 step=4 attempt=0 start=0.30000000000000004 end=0.4 dt=0.09999999999999998 state_time=0.3666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=ccd79459b111f270 report=converged:1",
                "drop.discarded size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=e182695d0071b957",
                "drop.rejected size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=e182695d0071b957 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=c64ecd3cfc647996",
                "drop.before_solve size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=c64ecd3cfc647996 solve_time=0.4 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=6150769c0b41f29c report=converged:1",
                "drop.stage size=9 step=4 attempt=1 start=0.30000000000000004 end=0.4 dt=0.09999999999999998 state_time=0.3666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=6150769c0b41f29c report=converged:1",
                "drop.ready size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ce6639b94816285 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ce6639b94816285",
                "drop.accepted size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0ce6639b94816285",
                "drop.completed size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0ce6639b94816285 next_dt=0.1 next_order=0 resume_step=4 dt_history=0.09999999999999998,0.1",
                "drop.start size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=bda3e94ec4eb4279",
                "drop.before_solve size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=bda3e94ec4eb4279 solve_time=0.5 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=4443cfb722bfea40 report=converged:1",
                "drop.stage size=9 step=5 attempt=0 start=0.4 end=0.5 dt=0.09999999999999998 state_time=0.4666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=4443cfb722bfea40 report=converged:1",
                "drop.discarded size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=bda3e94ec4eb4279",
                "drop.rejected size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=bda3e94ec4eb4279 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0a7ae16fd53275d3",
                "drop.before_solve size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0a7ae16fd53275d3 solve_time=0.5 solve_dt=0.09999999999999998",
                "drop.nonlinear_done size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=4fa7b474faaf4aa2 report=converged:1",
                "drop.stage size=9 step=5 attempt=1 start=0.4 end=0.5 dt=0.09999999999999998 state_time=0.4666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=4fa7b474faaf4aa2 report=converged:1",
                "drop.ready size=9 time=0.4 dt=0.1 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0f2f7987a4f15b71 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.4 dt=0.1 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0f2f7987a4f15b71",
                "drop.accepted size=9 time=0.5 dt=0.09999999999999998 end=0.6 prev=0.09999999999999998 step=5 host=1 state=0f2f7987a4f15b71",
                "drop.completed size=9 time=0.5 dt=0.09999999999999998 end=0.6 prev=0.09999999999999998 step=5 host=1 state=0f2f7987a4f15b71 next_dt=0.1 next_order=0 resume_step=5 dt_history=0.09999999999999998,0.09999999999999998",
                "drop.start size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=f8a84e8e7af5e206",
                "drop.before_solve size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=f8a84e8e7af5e206 solve_time=0.6000000000000001 solve_dt=0.10000000000000009",
                "drop.nonlinear_done size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=40aec4d0af90599b report=converged:1",
                "drop.stage size=9 step=6 attempt=0 start=0.5 end=0.6000000000000001 dt=0.10000000000000009 state_time=0.5666666666666668 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=40aec4d0af90599b report=converged:1",
                "drop.discarded size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=f8a84e8e7af5e206",
                "drop.rejected size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=f8a84e8e7af5e206 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=67685d49f879dfe6",
                "drop.before_solve size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=67685d49f879dfe6 solve_time=0.6000000000000001 solve_dt=0.10000000000000009",
                "drop.nonlinear_done size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=5f11207bc3e42e26 report=converged:1",
                "drop.stage size=9 step=6 attempt=1 start=0.5 end=0.6000000000000001 dt=0.10000000000000009 state_time=0.5666666666666668 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=5f11207bc3e42e26 report=converged:1",
                "drop.ready size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=bb76037f527c9a65 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=bb76037f527c9a65",
                "drop.accepted size=9 time=0.6000000000000001 dt=0.10000000000000009 end=0.7000000000000002 prev=0.10000000000000009 step=6 host=1 state=bb76037f527c9a65",
                "drop.completed size=9 time=0.6000000000000001 dt=0.10000000000000009 end=0.7000000000000002 prev=0.10000000000000009 step=6 host=1 state=bb76037f527c9a65 next_dt=0.1 next_order=0 resume_step=6 dt_history=0.10000000000000009,0.09999999999999998",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=6 final_time=0.6000000000000001 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=1 attempt=0 correction=0 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=1 attempt=1 correction=1 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=1 attempt=1 correction=1 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a",
                "drop.support epoch=4 role=stage step=2 attempt=0 correction=0 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.support epoch=5 role=stage step=2 attempt=1 correction=1 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a",
                "drop.support epoch=6 role=endpoint step=2 attempt=1 correction=1 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de",
                "drop.support epoch=7 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.support epoch=8 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc",
                "drop.support epoch=9 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=0ade06f4c209033c",
                "drop.support epoch=10 role=stage step=4 attempt=0 correction=0 size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=e182695d0071b957",
                "drop.support epoch=11 role=stage step=4 attempt=1 correction=1 size=9 time=0.30000000000000004 dt=0.09999999999999998 end=0.4 prev=0.1 step=3 host=1 state=c64ecd3cfc647996",
                "drop.support epoch=12 role=endpoint step=4 attempt=1 correction=1 size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ce6639b94816285",
                "drop.support epoch=13 role=stage step=5 attempt=0 correction=0 size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=bda3e94ec4eb4279",
                "drop.support epoch=14 role=stage step=5 attempt=1 correction=1 size=9 time=0.4 dt=0.09999999999999998 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0a7ae16fd53275d3",
                "drop.support epoch=15 role=endpoint step=5 attempt=1 correction=1 size=9 time=0.4 dt=0.1 end=0.5 prev=0.09999999999999998 step=4 host=1 state=0f2f7987a4f15b71",
                "drop.support epoch=16 role=stage step=6 attempt=0 correction=0 size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=f8a84e8e7af5e206",
                "drop.support epoch=17 role=stage step=6 attempt=1 correction=1 size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=67685d49f879dfe6",
                "drop.support epoch=18 role=endpoint step=6 attempt=1 correction=1 size=9 time=0.5 dt=0.10000000000000009 end=0.6000000000000001 prev=0.09999999999999998 step=5 host=1 state=bb76037f527c9a65",
            },
        }},
        {"decimal_clock_landing", {
            .hooks = {
                "drop.start size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 solve_time=0.1 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=eb5a69b12d672041 report=converged:1",
                "drop.stage size=9 step=1 attempt=0 start=0 end=0.1 dt=0.1 state_time=0.06666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=eb5a69b12d672041 report=converged:1",
                "drop.discarded size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11 solve_time=0.1 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=2d66c3907f36eedc report=converged:1",
                "drop.stage size=9 step=1 attempt=1 start=0 end=0.1 dt=0.1 state_time=0.06666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=2d66c3907f36eedc report=converged:1",
                "drop.ready size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a",
                "drop.accepted size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=5f21d1a1886bc24a",
                "drop.completed size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=5f21d1a1886bc24a next_dt=0.1 next_order=0 resume_step=1 dt_history=0.1,0.1",
                "drop.start size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.before_solve size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad solve_time=0.2 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=349d0def6802ab2e report=converged:1",
                "drop.stage size=9 step=2 attempt=0 start=0.1 end=0.2 dt=0.1 state_time=0.16666666666666669 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=349d0def6802ab2e report=converged:1",
                "drop.discarded size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.rejected size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a",
                "drop.before_solve size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a solve_time=0.2 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=b91c199825a9ab75 report=converged:1",
                "drop.stage size=9 step=2 attempt=1 start=0.1 end=0.2 dt=0.1 state_time=0.16666666666666669 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=b91c199825a9ab75 report=converged:1",
                "drop.ready size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de",
                "drop.accepted size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a26ada42519621de",
                "drop.completed size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a26ada42519621de next_dt=0.1 next_order=0 resume_step=2 dt_history=0.1,0.1",
                "drop.start size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.before_solve size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933 solve_time=0.30000000000000004 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=099b85a1bb914c89 report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.30000000000000004 dt=0.1 state_time=0.26666666666666666 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=099b85a1bb914c89 report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.rejected size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc",
                "drop.before_solve size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc solve_time=0.30000000000000004 solve_dt=0.1",
                "drop.nonlinear_done size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a84d08f13975c914 report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.30000000000000004 dt=0.1 state_time=0.26666666666666666 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=a84d08f13975c914 report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=0ade06f4c209033c report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=0ade06f4c209033c",
                "drop.accepted size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ade06f4c209033c",
                "drop.completed size=9 time=0.30000000000000004 dt=0.1 end=0.4 prev=0.1 step=3 host=1 state=0ade06f4c209033c next_dt=0.1 next_order=0 resume_step=3 dt_history=0.1,0.1",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=3 final_time=0.30000000000000004 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=1 attempt=0 correction=0 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=1 attempt=1 correction=1 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=1 attempt=1 correction=1 size=9 time=0 dt=0.1 end=0.1 prev=0.1 step=0 host=1 state=5f21d1a1886bc24a",
                "drop.support epoch=4 role=stage step=2 attempt=0 correction=0 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=eed5aae4eb01b8ad",
                "drop.support epoch=5 role=stage step=2 attempt=1 correction=1 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=6ee701d46e9ac65a",
                "drop.support epoch=6 role=endpoint step=2 attempt=1 correction=1 size=9 time=0.1 dt=0.1 end=0.2 prev=0.1 step=1 host=1 state=a26ada42519621de",
                "drop.support epoch=7 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=40be518299e47933",
                "drop.support epoch=8 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=eb4e40846cff6dfc",
                "drop.support epoch=9 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.1 end=0.30000000000000004 prev=0.1 step=2 host=1 state=0ade06f4c209033c",
            },
        }},
        {"first_step_gate_retry", {
            .hooks = {
                "drop.start size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11 solve_time=0.05 solve_dt=0.05",
                "drop.nonlinear_done size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=7c8788fd5285afb4 report=converged:1",
                "drop.stage size=9 step=1 attempt=0 start=0 end=0.05 dt=0.05 state_time=0.03333333333333333 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=7c8788fd5285afb4 report=converged:1",
                "drop.discarded size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11 solve_time=0.05 solve_dt=0.05",
                "drop.nonlinear_done size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=b575cf404a8f5126 report=converged:1",
                "drop.stage size=9 step=1 attempt=1 start=0 end=0.05 dt=0.05 state_time=0.03333333333333333 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=b575cf404a8f5126 report=converged:1",
                "drop.ready size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=370e7732508c4b83 report=converged:1 reason=none",
                "drop.discarded size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=370e7732508c4b83",
                "drop.rejected size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11 solve_time=0.025 solve_dt=0.025",
                "drop.nonlinear_done size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=5172575de88cf302 report=converged:1",
                "drop.stage size=9 step=1 attempt=2 start=0 end=0.025 dt=0.025 state_time=0.016666666666666666 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=5172575de88cf302 report=converged:1",
                "drop.discarded size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11 solve_time=0.025 solve_dt=0.025",
                "drop.nonlinear_done size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=a81cf348b90a0f58 report=converged:1",
                "drop.stage size=9 step=1 attempt=3 start=0 end=0.025 dt=0.025 state_time=0.016666666666666666 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=a81cf348b90a0f58 report=converged:1",
                "drop.ready size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=df431a41d4a3b5f9 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=df431a41d4a3b5f9",
                "drop.accepted size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=df431a41d4a3b5f9",
                "drop.completed size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=df431a41d4a3b5f9 next_dt=0.025 next_order=0 resume_step=1 dt_history=0.025,0.025",
                "drop.start size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d0facaa632525a82",
                "drop.before_solve size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d0facaa632525a82 solve_time=0.05 solve_dt=0.025",
                "drop.nonlinear_done size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=09807be5a5ba2b29 report=converged:1",
                "drop.stage size=9 step=2 attempt=0 start=0.025 end=0.05 dt=0.025 state_time=0.04166666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=09807be5a5ba2b29 report=converged:1",
                "drop.discarded size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d0facaa632525a82",
                "drop.rejected size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d0facaa632525a82 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d7134c3403f376dd",
                "drop.before_solve size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d7134c3403f376dd solve_time=0.05 solve_dt=0.025",
                "drop.nonlinear_done size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=a518464fc19dc2bd report=converged:1",
                "drop.stage size=9 step=2 attempt=1 start=0.025 end=0.05 dt=0.025 state_time=0.04166666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=a518464fc19dc2bd report=converged:1",
                "drop.ready size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=553335b6d91205cf report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=553335b6d91205cf",
                "drop.accepted size=9 time=0.05 dt=0.025 end=0.07500000000000001 prev=0.025 step=2 host=1 state=553335b6d91205cf",
                "drop.completed size=9 time=0.05 dt=0.025 end=0.07500000000000001 prev=0.025 step=2 host=1 state=553335b6d91205cf next_dt=0.025 next_order=0 resume_step=2 dt_history=0.025,0.025",
                "controller.rejected time=0 t_end=0.05 dt=0.05 prev=0.05 attempt=0 converged=1 reason=ErrorTooLarge -> accept=0 retry=1 next_dt=0.025",
                "controller.accepted time=0 t_end=0.05 dt=0.025 prev=0.025 attempt=1 converged=1 -> accept=1 retry=0 next_dt=0.025",
                "controller.accepted time=0.025 t_end=0.05 dt=0.025 prev=0.025 attempt=0 converged=1 -> accept=1 retry=0 next_dt=0.025",
            },
            .dt_updates = {
                "drop.dt old=0.05 new=0.025 step=0 attempt=0",
                "drop.dt old=0.05 new=0.025 step=0 attempt=1",
            },
            .outcomes = {
                "report success=1 steps=2 final_time=0.05 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=1 attempt=0 correction=0 size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=1 attempt=1 correction=1 size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=1 attempt=1 correction=1 size=9 time=0 dt=0.05 end=0.05 prev=0.05 step=0 host=1 state=370e7732508c4b83",
                "drop.support epoch=4 role=stage step=1 attempt=2 correction=0 size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=5 role=stage step=1 attempt=3 correction=1 size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=aabccfacf6938a11",
                "drop.support epoch=6 role=endpoint step=1 attempt=3 correction=1 size=9 time=0 dt=0.025 end=0.025 prev=0.025 step=0 host=1 state=df431a41d4a3b5f9",
                "drop.support epoch=7 role=stage step=2 attempt=0 correction=0 size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d0facaa632525a82",
                "drop.support epoch=8 role=stage step=2 attempt=1 correction=1 size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=d7134c3403f376dd",
                "drop.support epoch=9 role=endpoint step=2 attempt=1 correction=1 size=9 time=0.025 dt=0.025 end=0.05 prev=0.025 step=1 host=1 state=553335b6d91205cf",
            },
        }},
        {"ga_corrections_endpoint", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=7b8fac2ebeae56e4 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=7b8fac2ebeae56e4",
                "drop.accepted size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=7b8fac2ebeae56e4",
                "drop.completed size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=7b8fac2ebeae56e4 next_dt=0.05 next_order=0 resume_step=3 dt_history=0.04999999999999999,0.035",
                "drop.start size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=bd02c4578b45bd70",
                "drop.before_solve size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=bd02c4578b45bd70 solve_time=0.30000000000000004 solve_dt=0.050000000000000044",
                "drop.nonlinear_done size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=da3f0aec776662b5 report=converged:4",
                "drop.stage size=9 step=4 attempt=0 start=0.25 end=0.30000000000000004 dt=0.050000000000000044 state_time=0.2833333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=da3f0aec776662b5 report=converged:4",
                "drop.discarded size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=bd02c4578b45bd70",
                "drop.rejected size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=4170532abbfbe816 reason=ErrorTooLarge report=converged:4",
                "drop.start size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=5a518ac2c5f95685",
                "drop.before_solve size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=5a518ac2c5f95685 solve_time=0.30000000000000004 solve_dt=0.050000000000000044",
                "drop.nonlinear_done size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=3c15d41083b76e72 report=converged:4",
                "drop.stage size=9 step=4 attempt=1 start=0.25 end=0.30000000000000004 dt=0.050000000000000044 state_time=0.2833333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=3c15d41083b76e72 report=converged:4",
                "drop.discarded size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=5a518ac2c5f95685",
                "drop.rejected size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=90f5c59ce46ed185 reason=ErrorTooLarge report=converged:4",
                "drop.start size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=d32b424d43f7b831",
                "drop.before_solve size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=d32b424d43f7b831 solve_time=0.30000000000000004 solve_dt=0.050000000000000044",
                "drop.nonlinear_done size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=f973a863cede1bee report=converged:4",
                "drop.stage size=9 step=4 attempt=2 start=0.25 end=0.30000000000000004 dt=0.050000000000000044 state_time=0.2833333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=f973a863cede1bee report=converged:4",
                "drop.discarded size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=d32b424d43f7b831",
                "drop.rejected size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=34ddb2ba00e06abb reason=ErrorTooLarge report=converged:4",
                "drop.start size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=fe49b898803ef450",
                "drop.before_solve size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=fe49b898803ef450 solve_time=0.30000000000000004 solve_dt=0.050000000000000044",
                "drop.nonlinear_done size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=6acde9b4665adf85 report=converged:4",
                "drop.stage size=9 step=4 attempt=3 start=0.25 end=0.30000000000000004 dt=0.050000000000000044 state_time=0.2833333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=6acde9b4665adf85 report=converged:4",
                "drop.discarded size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=fe49b898803ef450",
                "drop.rejected size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=b74af49e1352244c reason=ErrorTooLarge report=converged:4",
                "drop.start size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=80cb07e78edbc711",
                "drop.before_solve size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=80cb07e78edbc711 solve_time=0.30000000000000004 solve_dt=0.050000000000000044",
                "drop.nonlinear_done size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=af2981e535c3f615 report=converged:4",
                "drop.stage size=9 step=4 attempt=4 start=0.25 end=0.30000000000000004 dt=0.050000000000000044 state_time=0.2833333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=af2981e535c3f615 report=converged:4",
                "drop.ready size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=7286a2b1765c2b83 report=converged:4 reason=none",
                "drop.commit_ready size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=7286a2b1765c2b83",
                "drop.accepted size=9 time=0.30000000000000004 dt=0.050000000000000044 end=0.3500000000000001 prev=0.050000000000000044 step=4 host=1 state=7286a2b1765c2b83",
                "drop.completed size=9 time=0.30000000000000004 dt=0.050000000000000044 end=0.3500000000000001 prev=0.050000000000000044 step=4 host=1 state=7286a2b1765c2b83 next_dt=0.05 next_order=0 resume_step=4 dt_history=0.050000000000000044,0.04999999999999999",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=2 final_time=0.30000000000000004 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=7b8fac2ebeae56e4",
                "drop.support epoch=4 role=stage step=4 attempt=0 correction=0 size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=bd02c4578b45bd70",
                "drop.support epoch=5 role=stage step=4 attempt=1 correction=1 size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=5a518ac2c5f95685",
                "drop.support epoch=6 role=stage step=4 attempt=2 correction=2 size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=d32b424d43f7b831",
                "drop.support epoch=7 role=stage step=4 attempt=3 correction=3 size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=fe49b898803ef450",
                "drop.support epoch=8 role=stage step=4 attempt=4 correction=4 size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=80cb07e78edbc711",
                "drop.support epoch=9 role=endpoint step=4 attempt=4 correction=4 size=9 time=0.25 dt=0.050000000000000044 end=0.30000000000000004 prev=0.04999999999999999 step=3 host=1 state=7286a2b1765c2b83",
            },
        }},
        {"no_candidate_gate", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.commit_ready size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.accepted size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=fe1fdf3592bbca78",
                "drop.completed size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=fe1fdf3592bbca78 next_dt=0.05 next_order=0 resume_step=3 dt_history=0.04999999999999999,0.035",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=1 final_time=0.25 message=",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
            },
        }},
        {"retries_gate_observer", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78 report=converged:1 reason=none",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.225 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=34f072402a864e78 report=converged:1",
                "drop.stage size=9 step=3 attempt=2 start=0.2 end=0.225 dt=0.024999999999999994 state_time=0.21666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=34f072402a864e78 report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.225 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=fdacc3884bdcc33f report=converged:1",
                "drop.stage size=9 step=3 attempt=3 start=0.2 end=0.225 dt=0.024999999999999994 state_time=0.21666666666666667 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=fdacc3884bdcc33f report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=a90aed60f5c65704 report=converged:1 reason=none",
                "drop.discarded size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=a90aed60f5c65704",
                "drop.rejected size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "controller.rejected time=0.2 t_end=0.25 dt=0.04999999999999999 prev=0.035 attempt=0 converged=1 reason=ErrorTooLarge -> accept=0 retry=1 next_dt=0.024999999999999994",
                "controller.rejected time=0.2 t_end=0.25 dt=0.024999999999999994 prev=0.035 attempt=1 converged=1 reason=ErrorTooLarge -> accept=0 retry=1 next_dt=0.012499999999999997",
            },
            .dt_updates = {
                "drop.dt old=0.04999999999999999 new=0.024999999999999994 step=0 attempt=0",
                "drop.dt old=0.024999999999999994 new=0.012499999999999997 step=0 attempt=1",
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0.2 message=TimeLoop: step failed after retries",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.support epoch=4 role=stage step=3 attempt=2 correction=0 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=5 role=stage step=3 attempt=3 correction=1 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=6 role=endpoint step=3 attempt=3 correction=1 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=a90aed60f5c65704",
            },
        }},
        {"retries_nonlinear_failure", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1ba5fa7dab59d3c1 report=failed:1",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=NonlinearSolveFailed report=failed:1",
                "drop.start size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.225 solve_dt=0.024999999999999994",
                "drop.nonlinear_done size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=8970def9e794e446 report=failed:1",
                "drop.rejected size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=NonlinearSolveFailed report=failed:1",
                "controller.rejected time=0.2 t_end=0.25 dt=0.04999999999999999 prev=0.035 attempt=0 converged=0 reason=NonlinearSolveFailed -> accept=0 retry=1 next_dt=0.024999999999999994",
                "controller.rejected time=0.2 t_end=0.25 dt=0.024999999999999994 prev=0.035 attempt=1 converged=0 reason=NonlinearSolveFailed -> accept=0 retry=1 next_dt=0.012499999999999997",
            },
            .dt_updates = {
                "drop.dt old=0.04999999999999999 new=0.024999999999999994 step=0 attempt=0",
                "drop.dt old=0.024999999999999994 new=0.012499999999999997 step=0 attempt=1",
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0.2 message=TimeLoop: step failed after retries",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=0 size=9 time=0.2 dt=0.024999999999999994 end=0.225 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
            },
        }},
        {"step_limit_fraction", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.accepted size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=fe1fdf3592bbca78",
                "drop.completed size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=fe1fdf3592bbca78 next_dt=0.05 next_order=0 resume_step=3 dt_history=0.04999999999999999,0.035",
                "drop.start size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9",
                "drop.before_solve size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9 solve_time=0.3 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=7bac2088e174140d report=converged:1",
                "drop.stage size=9 step=4 attempt=0 start=0.25 end=0.3 dt=0.04999999999999999 state_time=0.2833333333333333 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=7bac2088e174140d report=converged:1",
                "drop.discarded size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9",
                "drop.rejected size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=3c15cb1bbb32a9e1",
                "drop.before_solve size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=3c15cb1bbb32a9e1 solve_time=0.3 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=64ec05c3da2961ad report=converged:1",
                "drop.stage size=9 step=4 attempt=1 start=0.25 end=0.3 dt=0.04999999999999999 state_time=0.2833333333333333 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=64ec05c3da2961ad report=converged:1",
                "drop.ready size=9 time=0.25 dt=0.05 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a9e1cf41cf1fcafc report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.25 dt=0.05 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a9e1cf41cf1fcafc",
                "drop.accepted size=9 time=0.3 dt=0.04999999999999999 end=0.35 prev=0.04999999999999999 step=4 host=1 state=a9e1cf41cf1fcafc",
                "drop.completed size=9 time=0.3 dt=0.04999999999999999 end=0.35 prev=0.04999999999999999 step=4 host=1 state=a9e1cf41cf1fcafc next_dt=0.05 next_order=0 resume_step=4 dt_history=0.04999999999999999,0.04999999999999999",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=2 final_time=0.3 message=TimeLoop: max_steps exceeded (steps=2 final_time=0.29999999999999999 t_end=0.315 shortfall=0.015000000000000013 tolerance=2.2204460492503131e-13)",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.support epoch=4 role=stage step=4 attempt=0 correction=0 size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9",
                "drop.support epoch=5 role=stage step=4 attempt=1 correction=1 size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=3c15cb1bbb32a9e1",
                "drop.support epoch=6 role=endpoint step=4 attempt=1 correction=1 size=9 time=0.25 dt=0.05 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a9e1cf41cf1fcafc",
            },
        }},
        {"step_limit_whole_step", {
            .hooks = {
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.stage size=9 step=3 attempt=0 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=6d453337c12babfb report=converged:1",
                "drop.discarded size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.rejected size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.before_solve size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11 solve_time=0.25 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.stage size=9 step=3 attempt=1 start=0.2 end=0.25 dt=0.04999999999999999 state_time=0.23333333333333334 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=1a85eab60f8e140e report=converged:1",
                "drop.ready size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78 report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.accepted size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=fe1fdf3592bbca78",
                "drop.completed size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=fe1fdf3592bbca78 next_dt=0.05 next_order=0 resume_step=3 dt_history=0.04999999999999999,0.035",
                "drop.start size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9",
                "drop.before_solve size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9 solve_time=0.3 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=7bac2088e174140d report=converged:1",
                "drop.stage size=9 step=4 attempt=0 start=0.25 end=0.3 dt=0.04999999999999999 state_time=0.2833333333333333 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=7bac2088e174140d report=converged:1",
                "drop.discarded size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9",
                "drop.rejected size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9 reason=ErrorTooLarge report=converged:1",
                "drop.start size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=3c15cb1bbb32a9e1",
                "drop.before_solve size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=3c15cb1bbb32a9e1 solve_time=0.3 solve_dt=0.04999999999999999",
                "drop.nonlinear_done size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=64ec05c3da2961ad report=converged:1",
                "drop.stage size=9 step=4 attempt=1 start=0.25 end=0.3 dt=0.04999999999999999 state_time=0.2833333333333333 fraction=0.6666666666666666",
                "drop.before_accept size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=64ec05c3da2961ad report=converged:1",
                "drop.ready size=9 time=0.25 dt=0.05 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a9e1cf41cf1fcafc report=converged:1 reason=none",
                "drop.commit_ready size=9 time=0.25 dt=0.05 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a9e1cf41cf1fcafc",
                "drop.accepted size=9 time=0.3 dt=0.04999999999999999 end=0.35 prev=0.04999999999999999 step=4 host=1 state=a9e1cf41cf1fcafc",
                "drop.completed size=9 time=0.3 dt=0.04999999999999999 end=0.35 prev=0.04999999999999999 step=4 host=1 state=a9e1cf41cf1fcafc next_dt=0.05 next_order=0 resume_step=4 dt_history=0.04999999999999999,0.04999999999999999",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=2 final_time=0.3 message=TimeLoop: max_steps exceeded (steps=2 final_time=0.29999999999999999 t_end=0.35000000000000003 shortfall=0.050000000000000044 tolerance=2.2204460492503131e-13)",
            },
            .supports = {
                "drop.support epoch=1 role=stage step=3 attempt=0 correction=0 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=2 role=stage step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.04999999999999999 end=0.25 prev=0.035 step=2 host=1 state=aabccfacf6938a11",
                "drop.support epoch=3 role=endpoint step=3 attempt=1 correction=1 size=9 time=0.2 dt=0.05 end=0.25 prev=0.035 step=2 host=1 state=fe1fdf3592bbca78",
                "drop.support epoch=4 role=stage step=4 attempt=0 correction=0 size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=6613242da4f308b9",
                "drop.support epoch=5 role=stage step=4 attempt=1 correction=1 size=9 time=0.25 dt=0.04999999999999999 end=0.3 prev=0.04999999999999999 step=3 host=1 state=3c15cb1bbb32a9e1",
                "drop.support epoch=6 role=endpoint step=4 attempt=1 correction=1 size=9 time=0.25 dt=0.05 end=0.3 prev=0.04999999999999999 step=3 host=1 state=a9e1cf41cf1fcafc",
            },
        }},
        {"unresolved_interval", {
            .hooks = {
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=1 steps=0 final_time=0.20000000000000004 message=",
            },
        }},
    };
    return FE::test::stepTraceGolden(goldens, name);
}
} // namespace
} // namespace svmp::Physics::test
#endif
