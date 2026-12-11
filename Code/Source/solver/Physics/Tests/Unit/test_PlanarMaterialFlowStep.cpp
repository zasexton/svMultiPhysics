/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN
#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyParticipant.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowStep.h"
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
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "Mesh/Mesh.h"

namespace svmp::Physics::test {
namespace {
namespace ns = formulations::navier_stokes;
namespace flow = ns::free_surface;
namespace ts = FE::timestepping;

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

void checkAcceleratingDrop(bool constrain_endpoint, bool run_interval = false, bool rebased_clock = false,
                           DropIntegrators integrators = DropIntegrators::GeneralizedAlpha)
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
        return flow::PlanarMaterialFlowSolvers{std::move(factory), std::move(linear)};
    };
    auto initial_solvers = make_solvers();
    const auto u = system.findFieldByName("u"), p = system.findFieldByName("p");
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
    options.newton.abs_tolerance = 1.e-12;
    options.newton.rel_tolerance = 1.e-11;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    const auto a = ts::utils::generalizedAlphaFirstOrderForStep(.5, previous_dt, dt);
    auto integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{a.alpha_m, a.alpha_f, a.gamma, 0});
    FE::systems::TransientSystem transient(system, integrator);
    const auto refresh = [&](const ts::TimeHistory&) { (void)geometry.refresh(); };
    if (integrators == DropIntegrators::Gate) {
        // Only an integrator whose attempts are observed (backward Euler, DG0, generalized-alpha) prepares a
        // material stage: every other one is refused before any geometry, and the three reach the stage's
        // geometry refresh.
        struct ReachedStageGeometry {};
        for (const auto scheme : ts::test::kSchemeKinds) {
            SCOPED_TRACE(static_cast<int>(scheme));
            const bool observed = scheme == ts::SchemeKind::BackwardEuler || scheme == ts::SchemeKind::DG0 ||
                                  scheme == ts::SchemeKind::GeneralizedAlpha;
            auto gated = options;
            gated.scheme = scheme;
            try {
                (void)flow::advancePlanarMaterialFlow(transient, *service, input, gated, 4, 1.e-11, make_solvers,
                    [](const ts::TimeHistory&) { throw ReachedStageGeometry{}; });
                ADD_FAILURE() << "the step neither refused the integrator nor prepared a stage";
            } catch (const ReachedStageGeometry&) {
                EXPECT_TRUE(observed);
            } catch (const std::invalid_argument& refused) {
                EXPECT_FALSE(observed);
                EXPECT_STREQ(refused.what(), "invalid first-order planar material fluid step");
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
        const auto step = flow::advancePlanarMaterialFlow(endpoint, *service, input, endpoint_options, 4, 1.e-11,
                                                          make_solvers, refresh);
        EXPECT_EQ(ts::test::bits(step.map_elapsed), ts::test::bits(dt));
        EXPECT_LE(step.kinematic_defect, 1.e-11);
        double area = 0., moment = 0.;
        for (const auto& rule : step.material->domain.volumeQuadratureRules()) {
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
            EXPECT_EQ(stage.attempt_index, starts-1);
            EXPECT_EQ(stage.time_level.prospective_attempt, static_cast<std::uint64_t>(stage.attempt_index));
            EXPECT_EQ(stage.step_start_time, start); EXPECT_EQ(stage.step_end_time, end); EXPECT_EQ(stage.dt, interval);
        };
        observers.on_step_accepted = [&](auto& h) { ++accepted; EXPECT_EQ(h.time(), end); EXPECT_EQ(h.dtPrev(), interval); };
        observers.on_step_completed = [&](const auto& h, const auto&) { ++completed; EXPECT_EQ(h.time(), end); };
        observers.on_step_candidate_ready = [&](auto& pending, const auto&) -> std::optional<ts::StepRejectReason> {
            EXPECT_EQ(pending.time(), start);
            EXPECT_EQ(pending.attemptEndTime(), end);
            return {};
        };
        const auto balances = [&](int, std::span<const flow::PlanarMaterialFlowIntervalBalance> stages) {
            ASSERT_FALSE(stages.empty());
            EXPECT_EQ(stages.front().start_time, start);
            EXPECT_EQ(stages.back().end_time, end);
        };
        const auto report = flow::runPlanarMaterialFlow(transient, *service, input, initial_solvers.factory,
            initial_solvers.linear, options, 8, 1.e-10, make_solvers, refresh, observers, {}, balances);
        EXPECT_TRUE(report.success) << report.message;
        EXPECT_EQ(accepted, 1); EXPECT_EQ(completed, 1); EXPECT_EQ(input.time(), end);
        return;
    }
    EXPECT_THROW((void)flow::advancePlanarMaterialFlow(transient, *service, input, options, 1, 1.e-11,
                                                      make_solvers, refresh), std::runtime_error);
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
    EXPECT_THROW((void)flow::advancePlanarMaterialFlow(transient, *service, input, options, 4, 1.e-11,
                                                      make_solvers, reject_endpoint), std::runtime_error);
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
            EXPECT_EQ(stage.step_index, last_step + 1);
            EXPECT_EQ(stage.attempt_index, attempt);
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
        const auto measure = [&](int step, std::span<const flow::PlanarMaterialFlowIntervalBalance> intervals) {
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
                ASSERT_EQ(interval.momentum.size(), 1u);
                const auto& momentum = interval.momentum.at(ids);
                for (std::size_t d = 0; d < 2; ++d)
                    EXPECT_NEAR(momentum.departure[d], preceding_momentum[d], 2.e-12);
                preceding_momentum = momentum.arrival;
                EXPECT_NEAR(balance.sources.at(ids.first).accepted.area, .02, 1.e-12);
                EXPECT_NEAR(balance.targets.at(ids.second).area, transfer.arrival.area, 1.e-14);
                EXPECT_GT(transfer.arrival.first[0], transfer.departure.first[0]);
            }
        };
        const auto report = flow::runPlanarMaterialFlow(transient, *service, input, initial_solvers.factory,
            initial_solvers.linear, options, 4, 1.e-11, make_solvers, refresh, observers, publish_material, measure);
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
    auto step = flow::advancePlanarMaterialFlow(transient, *service, input, options, 4, 1.e-11,
                                                     make_solvers, refresh);
    // The stage lies alpha_f dt into the step (dt, then times alpha_f), so the
    // map after the endpoint transfer spans the rest of the step bit for bit.
    double stage_elapsed = dt;
    stage_elapsed *= a.alpha_f;
    EXPECT_EQ(ts::test::bits(step.map_elapsed), ts::test::bits(dt - stage_elapsed));
    EXPECT_EQ(step.geometry_iterations, 2);
    EXPECT_LE(step.kinematic_defect, 1.e-11);
    EXPECT_NEAR(step.history.time(), .25, 1.e-14);
    EXPECT_EQ(step.history.stepIndex(), 3);
    EXPECT_NEAR(step.history.dtPrev(), dt, 1.e-14);
    const auto field = flow::capturePlanarMaterialFlowHistory(system, step.history, u, p, *step.layout, *step.material);
    const auto endpoint = FE::systems::captureFeOrderedVectorCollectively(step.history.uPrev(), {});
    const auto previous = FE::systems::captureFeOrderedVectorCollectively(step.history.uPrev2(), {});
    for (FE::GlobalIndex row = 0; row < step.layout->numRows(); ++row) {
        EXPECT_NEAR(previous[system.fieldMap().componentToGlobal(u_field, 0, row)], speed, 1.e-9);
        EXPECT_NEAR(previous[system.fieldMap().componentToGlobal(p_field, 0, row)], pressure + .2, 1.e-9);
        const bool constrained = constrain_endpoint && row == 0;
        const double u_np1 = constrained ? .9 : speed + dt * acceleration;
        EXPECT_EQ(system.constraints().isConstrained(system.fieldMap().componentToGlobal(u_field, 0, row)), constrained);
        EXPECT_NEAR(field.velocity(row, 0), u_np1, 1.e-9);
        EXPECT_NEAR(field.velocity(row, 1), 0., 1.e-9);
        ASSERT_TRUE(field.velocityRate(row, 0));
        const auto expected_rate = (u_np1 - speed) / (a.gamma * dt) - (1. - a.gamma) / a.gamma * acceleration;
        EXPECT_NEAR(*field.velocityRate(row, 0), expected_rate, 1.e-8);
        EXPECT_NEAR(endpoint[system.fieldMap().componentToGlobal(p_field, 0, row)], pressure + .25, 1.e-9);
    }
    double area = 0., moment = 0.;
    for (const auto& rule : step.material->domain.volumeQuadratureRules()) {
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

class PredictorController final : public ts::StepController {
public:
    explicit PredictorController(int retries) : retries_(retries) {}
    int maxRetries() const noexcept override { return retries_; }
    ts::StepDecision onRejected(const ts::StepAttemptInfo& info, ts::StepRejectReason reason) override
    {
        rejected.push_back(info);
        EXPECT_EQ(reason, ts::StepRejectReason::CutTopologyChanged);
        return {.accept = false, .retry = true, .next_dt = info.dt/2};
    }
    ts::StepDecision onAccepted(const ts::StepAttemptInfo& info) override
    {
        accepted.push_back(info);
        return {.accept = true, .next_dt = 3*info.dt/2};
    }
    std::vector<ts::StepAttemptInfo> rejected, accepted;

private:
    int retries_;
};

enum class ConflictRun { Direct, Adaptive, Exhausted, Fixed, Invalid, Shortened, CompletionError, DirectEndpoint, Endpoint };

void checkImageConflict(const FE::systems::CollectiveCommunicator& comm)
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
        const auto original = flow::preparePlanarMaterialFlowStage(system, *source, dt, dt);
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
            return flow::PlanarMaterialFlowSolvers{std::move(factory), std::move(linear)};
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
        const auto controller = std::make_shared<PredictorController>(mode == ConflictRun::Exhausted ? 0 : 1);
        if (adaptive || mode == ConflictRun::Exhausted || mode == ConflictRun::Invalid) options.step_controller = controller;
        if (adaptive) {
            EXPECT_THROW((void)flow::advancePlanarMaterialFlow(transient, *service, h, options, 4, 1.e-10,
                solvers, [&](const auto&) { (void)geometry.refresh(); }), FE::interfaces::PlanarMaterialImageConflict);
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
                    .stage_capabilities=ts::operatorStageCapabilities(options),
                    .stage_record_name=ts::operatorStageRecordName(options)}, .active_comm=energy_comm,
                .current_velocity_extension_revision=[] { return std::optional<std::uint64_t>{}; }});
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
            EXPECT_EQ(stage.attempt_index, static_cast<int>(starts.size()) - 1);
            EXPECT_EQ(stage.time_level.prospective_attempt, static_cast<std::uint64_t>(stage.attempt_index));
            if (energy) energy->onCandidateStage(stage);
        };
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
            return flow::runPlanarMaterialFlow(transient, *service, h, sim.backend, linear, options, 4,
                mode == ConflictRun::Invalid ? -1. : 1.e-10, solvers, [&](const auto&) { (void)geometry.refresh(); }, callbacks);
        };
        if (mode == ConflictRun::Invalid) {
            EXPECT_THROW((void)run(), std::invalid_argument);
            if (comm.isParallel()) {
                options.max_steps += comm.rank();
                EXPECT_THROW((void)run(), std::invalid_argument);
            }
            EXPECT_TRUE(controller->rejected.empty());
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
            ASSERT_EQ(controller->rejected.size(), 1u);
            const auto& info = controller->rejected.front();
            EXPECT_EQ(info.step_index, 3);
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
            ASSERT_EQ(controller->accepted.size(), 1u);
            EXPECT_EQ(controller->accepted.front().attempt_index, 1);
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
    const auto measured = flow::measurePlanarMaterialFlowInterval(1.,2.,1.,rho,source,old_layout,target,new_layout,
        motion,mesh,[&](auto row, auto d) { return old.at(row)[d]; },[&](auto row, auto d) { return now.at(row)[d]; },comm);
    ASSERT_EQ(measured.momentum.size(), 2u);
    for (const auto& [ids, pair] : measured.momentum) {
        const auto& geometry = measured.geometry.transfers.at(ids);
        const bool left = geometry.departure.first[0] < .4 * old_area;
        const double x = (left ? .125 : .5) + .125/3, y = .125 + .125/3;
        const auto u = velocity(left, false, x, y);
        const auto v = velocity(left, true, left ? x + .03125 + .5*(x-.125) : x, left ? y : y - .5*(y-.125));
        const double new_area = old_area * (left ? 1.5 : .5);
        EXPECT_DOUBLE_EQ(geometry.departure.area, old_area);
        EXPECT_DOUBLE_EQ(geometry.arrival.area, new_area);
        for (std::size_t d = 0; d < 2; ++d) {
            EXPECT_NEAR(pair.departure[d], rho * old_area * u[d], 2.e-15);
            EXPECT_NEAR(pair.arrival[d], rho * new_area * v[d], 2.e-15);
        }
    }
}
} // namespace
} // namespace svmp::Physics::test
#endif
