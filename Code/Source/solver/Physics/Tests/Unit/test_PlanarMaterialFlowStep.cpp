/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN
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
#include "FE/TimeStepping/GeneralizedAlpha.h"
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
    void apply(const FE::systems::FESystem& system, FE::constraints::AffineConstraints& constraints) override
    {
        const auto* context = system.cutIntegrationContext();
        if (!context) return;
        for (const auto& snapshot : context->levelSetGeometrySnapshots()) {
            for (const auto& r : snapshot->interfaceDomain().volumeRegions()) {
                if (r.side == FE::geometry::CutIntegrationSide::Negative && r.centroid[0] > .284) {
                    constraints.addLine(row(system));
                    constraints.setInhomogeneity(row(system), .65);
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
    static FE::GlobalIndex row(const FE::systems::FESystem& system)
    {
        return system.fieldDofOffset(system.findFieldByName("u"));
    }
};

void checkAcceleratingDrop(bool constrain_endpoint, bool run_interval = false)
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
    if (constrain_endpoint) system.addSystemConstraint(std::make_unique<EndpointVelocityCondition>());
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
            .min_dt = dt/2, .max_dt = dt, .max_retries = 2, .decrease_factor = .5, .increase_factor = 1.});
        int gates = 0, accepted = 0, last_step = -1, attempt = -1, stages = 0;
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
            ++stages;
        };
        observers.on_step_candidate_ready = [&](ts::TimeHistory& pending, const ts::NewtonReport&) {
            EXPECT_EQ(&input, &pending);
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
            initial_solvers.linear, options, 4, 1.e-11, make_solvers, refresh, observers, {}, measure);
        EXPECT_TRUE(report.success) << report.message;
        EXPECT_EQ(report.steps_taken, 2);
        EXPECT_EQ(gates, 3);
        EXPECT_EQ(accepted, 2);
        EXPECT_EQ(measured, 2);
        EXPECT_GT(stages, accepted + 1);
        EXPECT_EQ(input.stepIndex(), 4);
        EXPECT_NEAR(input.dtPrev(), dt/2, 1.e-14);
        return;
    }
    auto step = flow::advancePlanarMaterialFlow(transient, *service, input, options, 4, 1.e-11,
                                                     make_solvers, refresh);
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

TEST(PlanarMaterialFlow, ReimposesNewStrongEndpointConditionsAndReconcilesTheMaterialRate)
{
    checkAcceleratingDrop(true);
}
TEST(PlanarMaterialFlow, RetriesTheProjectedEndpointAndPublishesOnlyAcceptedIntervals)
{
    checkAcceleratingDrop(true, true);
}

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
