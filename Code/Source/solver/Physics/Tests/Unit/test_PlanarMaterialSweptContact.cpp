/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#include <bit>
#include <map>
#if SVMP_FE_WITH_MESH && FE_HAS_MPI && FE_HAS_FSILS
#include "FE/Assembly/MeshAccess.h"
#include "FE/Geometry/CutQuadratureMapping.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialP1Projection.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/Tests/Support/RecordingStepParticipant.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/TimeHistoryCheckpoint.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "Mesh/Mesh.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

namespace svmp::Physics::test {
namespace {
namespace F = svmp::FE;
namespace ns = formulations::navier_stokes;
namespace flow = ns::free_surface;
namespace ts = F::timestepping;
using P = std::array<double, 3>;
using T = F::interfaces::PlanarMaterialTriangle;
using Cut = F::interfaces::PlanarMaterialCut;
constexpr double h = 1./32, rho = 2., v0 = 5./8, v1 = -3./8;

/// The goldens of the traced contact runs (P1.6.1), by run, as in test_PlanarMaterialFlowStep.cpp; both ranks
/// record the same lines.
const F::test::StepTraceGolden& traceGolden(const std::string& name);

/// The row identity of a history of the module's carried region (the system's region attachment) on the material
/// support `layout` of `cut`.
F::systems::PersistentRowIdentity rowIdentity(const F::systems::FESystem& system,
                                              const F::dofs::PlanarMaterialP1Layout& layout, const Cut& cut)
{
    return F::systems::planarMaterialHistoryRowIdentity(
        system, *system.findAttachment<F::systems::PlanarMaterialRegion>(), layout, cut);
}

struct Encounter {
    bool graze{};
    bool reverse{};
    double right_v{v1};
    bool unresolved{};
    bool adaptive{};
    bool resume{};
    bool tiny_remainder{};
    bool changed_branches{};
    bool moving_event{};
    bool transverse_acceleration{};
    bool extra_contact{};
    bool capped_retry{};
    /// One geometry iteration per attempt: the correction bound while a proposal is active.
    bool correction_bound{};
    /// The step asked directly for the contact proposal's interval and then for a proposed interval its clock does
    /// not resolve.
    bool unresolved_proposal{};
    /// A base support observer makes a vector from the host's factory at each notice and checks its size in the
    /// hooks that see that support (G27 B.8).
    bool observe_supports{};
    /// The run traced by a recording participant that declares every hook, with the controller's decisions
    /// and the run's outcome.
    F::test::StepTraceRecord* trace{};
};

void firstContact(double dt, Encounter options = {})
{
    const auto [graze, reverse, right_v, unresolved, adaptive, resume, tiny_remainder, changed_branches, moving_event, transverse_acceleration, extra_contact, capped_retry, correction_bound, unresolved_proposal, observe_supports, trace] = options;
    const bool four_drops = changed_branches || extra_contact;
    const F::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two native owners";
    auto mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
    const CellShape tri{CellFamily::Triangle, 3, 1};
    const std::vector<index_t> cells = reverse?std::vector<index_t>{1, 3, 2, 0, 1, 2}:std::vector<index_t>{0, 1, 2, 1, 3, 2};
    mesh->build_from_arrays_global_and_partition(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6},
        cells, {tri, tri}, PartitionHint::Cells, 1, {{"partition_method","block"}});
    if (reverse) {
        auto ids = mesh->cell_gids();
        for (auto& id:ids) id = 1-id;
        mesh->set_cell_gids(ids);
    }
    F::assembly::MeshAccess access(*mesh);
    F::systems::FESystem system(mesh);
    // Two independent negative regions occupy different Triangle3 owners.
    // The opposite incoming momenta leave a nonzero total after coalescence.
    auto p1 = std::make_shared<F::spaces::H1Space>(F::ElementType::Triangle3, 1);
    auto vec = std::make_shared<F::spaces::ProductSpace>(p1, 2);
    const auto phi = system.addField({.name = "phi", .space = p1, .source_kind = F::systems::FieldSourceKind::PrescribedData});
    auto geometry = F::level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi", .domain_id = "swept", .interface_marker = 92});
    (void)geometry.side(F::forms::CutVolumeSide::Negative);
    ns::IncompressibleNavierStokesVMSOptions physics;
    physics.density = rho;
    if (transverse_acceleration) {
        physics.has_body_force_spacetime = true;
        physics.body_force_spacetime[1] = F::forms::ScalarCoefficient{[](double,double,double) { return 1.; }};
    } else if (four_drops || moving_event) {
        physics.has_body_force_spacetime = true;
        physics.body_force_spacetime[0] = F::forms::ScalarCoefficient{[four_drops,extra_contact](double x, double y, double) {
            if (extra_contact && y < .5) return 0.;
            return (x < .5 ? -1. : 1.) * (four_drops && y >= .5 ? -1. : 1.);
        }};
    }
    physics.viscosity = .02;
    physics.jit_policy.enable = false;
    physics.jit_policy.enable_was_explicitly_set = true;
    ns::FreeSurfaceBoundary liquid;
    liquid.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
    liquid.interface_marker = 92;
    liquid.level_set_field_name = "phi";
    liquid.generated_interface_domain_id = "swept";
    liquid.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
    liquid.external_pressure = 0.;
    liquid.carry_material_interface = true;
    physics.free_surface.push_back(liquid);
    ns::IncompressibleNavierStokesVMSModule(vec, p1, physics).registerOn(system);
    system.setup();
    std::vector<double> seed_values(mesh->n_vertices()), coeff(system.fieldDofHandler(phi).getNumDofs());
    for (std::size_t i = 0; i<seed_values.size(); ++i) {
        auto x = mesh->get_vertex_coords(i);
        seed_values[i] = x[0]+x[1]-.25;
    }
    (void)system.projectMeshVertexValuesToFieldCoefficients(phi, seed_values, 1, coeff);
    system.setPrescribedFieldCoefficients(phi, coeff);
    (void)geometry.refresh();
    auto service = geometry.service();
    auto req = service->captureMaterialSource("swept")->domain.request(); ++req.source.value_revision;
    std::vector<T> seeds;
    access.forEachOwnedCell([&](F::GlobalIndex local) {
        const auto id = access.getCellGlobalId(local);
        const bool left = id == 0;
        for (int band=0; band < (four_drops ? 2 : 1); ++band) {
            const double x = band ? (left ? 11./32 : 21./32) : (left ? 3./8 : 5./8);
            const double y = transverse_acceleration ? 7./16 : four_drops ? (band ? 9./16 : 7./16)
                : (resume ? 15./32 : .5) + (graze ? (left ? -h : h) : 0);
            T a;
            a.source_parent_global_id = id;
            a.source_region = 11+id+2*band;
            if (left) a.departure = {P{x-h, y, 0}, P{x, y-h, 0}, P{x, y+h, 0}};
            else a.departure = {P{x+h, y, 0}, P{x, y+h, 0}, P{x, y-h, 0}};
            a.interface_edges = {std::uint64_t(1+id*3+band*6), std::uint64_t(2+id*3+band*6), std::uint64_t(3+id*3+band*6)};
            a.arrival = a.source_coordinates = a.departure;
            if (!left) for (auto& p:a.source_coordinates) p = {p[0]+p[1]-1, 1-p[0], 0};
            seeds.push_back(a);
        }
    });
    auto accepted = std::make_shared<Cut>(F::systems::buildDistributedPlanarMaterialCut(req, access, seeds, comm));
    service->setMaterialSource("swept", accepted);
    (void)geometry.refresh();
    const auto frozen = FE::systems::preparePlanarMaterialStage(system, *accepted, dt, dt);
    system.setCutIntegrationContext(frozen.context);
    system.rebindCutFieldLayout();
    const auto prior_context = system.cutIntegrationContext();
    const auto uf = system.fieldMap().getFieldIndex("u");
    const auto make_backend = [&](F::systems::FESystem& active) {
        F::backends::BackendFactory::CreateOptions backend;
        backend.dof_per_node = 3;
        backend.dof_permutation = active.dofPermutation();
        backend.mpi_comm = comm.native();
        auto factory = F::backends::BackendFactory::create(F::backends::BackendKind::FSILS, backend);
        (void)factory->createMatrix(*active.distributedSparsityIfAvailable("equations"));
        F::backends::SolverOptions solver;
        solver.method = F::backends::SolverMethod::GMRES;
        solver.preconditioner = F::backends::PreconditionerType::RowColumnScaling;
        solver.rel_tol = 1e-10;
        solver.abs_tol = 1e-13;
        solver.max_iter = 100;
        solver.krylov_dim = 40;
        auto linear = factory->createLinearSolver(solver);
        return ts::AttemptAlgebra{std::move(factory), std::move(linear)};
    };
    const auto backend = [&]{ return make_backend(system); };
    auto sol = backend();
    auto history = ts::TimeHistory::allocate(*sol.factory, system.dofHandler().getNumDofs(), 2, true);
    std::vector<double> initial(system.dofHandler().getNumDofs()), zero(initial.size(), 0.);
    for (F::GlobalIndex row = 0; row<frozen.layout->numRows(); ++row)
        initial.at(system.fieldMap().componentToGlobal(uf, 0, row)) = frozen.layout->key(row).anchor_parent_global_id == 0?v0:right_v;
    F::systems::assignFeOrderedVectorCollectively(history.u(), initial, comm);
    if (transverse_acceleration) {
        for (F::GlobalIndex row=0; row<frozen.layout->numRows(); ++row)
            zero.at(system.fieldMap().componentToGlobal(uf,1,row)) = 1.;
    } else if (moving_event || four_drops) {
        std::vector<std::uint64_t> rates;
        for (const auto& o : accepted->overlaps) {
            const bool left = o.source_parent_global_id == 0, upper = o.source_region >= 13;
            if (extra_contact && !upper) continue;
            for (auto row : frozen.layout->volumeRows(access.getCellGlobalId(o.target_parent),o.target_region))
                rates.insert(rates.end(), {std::uint64_t(row), std::uint64_t(left == upper)});
        }
        const auto all = F::systems::collectiveGatherWords(rates, comm, "incoming material accelerations");
        for (std::size_t j=0; j<all.size(); j+=2)
            zero.at(system.fieldMap().componentToGlobal(uf,0,all[j])) = all[j+1] ? 1. : -1.;
    }
    F::systems::assignFeOrderedVectorCollectively(history.uDot(), zero, comm);
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    history.setDt(dt);
    history.setPrevDt(dt);
    history.primeDtHistory(dt);
    ts::TimeLoopOptions opts;
    opts.dt = opts.t_end = dt;
    opts.max_steps = 1;
    opts.scheme = ts::SchemeKind::GeneralizedAlpha;
    // A capped retry asks for a larger first retry than the contact cap.
    F::test::RecordingStepController::Script larger_first_retry;
    if (capped_retry) {
        larger_first_retry = [first = true](const ts::StepAttemptInfo&, std::optional<ts::StepRejectReason> reason)
            mutable -> std::optional<ts::StepDecision> {
            if (!reason || !first) return std::nullopt;
            first = false;
            return ts::StepDecision{.accept=false,.retry=true,.next_dt=.5};
        };
    }
    auto controller = std::make_shared<F::test::RecordingStepController>(
        std::make_shared<ts::SimpleStepController>(ts::SimpleStepControllerOptions{
            .min_dt=dt/8, .max_dt=dt, .max_retries=3, .increase_factor=1.}),
        std::move(larger_first_retry));
    controller->detail = trace;
    if (adaptive) opts.step_controller = controller;
    opts.generalized_alpha_rho_inf = 1.;
    opts.newton.abs_tolerance = 1e-11;
    opts.newton.rel_tolerance = 1e-10;
    opts.newton.max_iterations = 12;
    opts.newton.residual_op = opts.newton.jacobian_op = "equations";
    const auto a = ts::utils::generalizedAlphaFirstOrderForStep(1., dt, dt);
    auto inte = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(ts::GeneralizedAlphaFirstOrderIntegratorOptions{a.alpha_m, a.alpha_f, a.gamma, 0});
    F::systems::TransientSystem transient(system, inte);
    ts::TimeLoopCallbacks cb;
    int starts = 0, accepted_steps = 0, stages = 0, intervals = 0;
    cb.on_step_start = [&](const auto&) {++starts; };
    cb.on_step_accepted = [&](auto&) {++accepted_steps; };
    cb.on_candidate_stage = [&](const auto&) {++stages; };
    std::vector<std::string> trace_calls;
    std::shared_ptr<F::test::RecordingStepParticipant> recorder;
    if (trace) {
        recorder = std::make_shared<F::test::RecordingStepParticipant>("swept", F::test::kAllStepHooks, trace_calls);
        recorder->detail = trace;
        trace->host = &history;
    }
    const auto observed = [&](const ts::TimeLoopCallbacks& callbacks) {
        return recorder ? F::test::withRecorder(callbacks, recorder) : callbacks;
    };
    // The time loop's run of the carried material step of @p domain on @p h and the host's owners @p owners.
    using Carried = F::level_set::PlanarMaterialStepParticipant;
    const auto carried_run = [&](F::systems::TransientSystem& run_transient,
                                 std::shared_ptr<F::level_set::LevelSetGeometryService> domain, ts::TimeHistory& h,
                                 ts::AttemptAlgebra& owners, const ts::TimeLoopOptions& run_options,
                                 Carried::Options step, Carried::Host host, const ts::TimeLoopCallbacks& callbacks) {
        ts::StepParticipantList steps;
        Carried::addTo(steps, std::move(domain), std::move(host), step);
        return ts::TimeLoop(run_options).run(run_transient, owners.factory, owners.linear, h,
                                             steps.callbacks(callbacks));
    };
    if (unresolved_proposal) {
        // The step's refusal of an interval its clock does not resolve while a proposal is active (source A),
        // asked as the time loop asks it: the first request proposes the contact clock, and a proposed interval
        // too short for its clock tolerance is then refused with a Stop that nothing observes, whose message is
        // the proposal's description before the clock's text.
        const auto attempt_options = [&](double end) {
            auto attempt = opts;
            attempt.t0 = history.time();
            attempt.t_end = end;
            attempt.dt = end - attempt.t0;
            attempt.max_steps = 1;
            return attempt;
        };
        Carried step(service, {backend, [&](const auto&) { (void)geometry.refresh(); }}, {8, 1e-9});
        const auto whole = attempt_options(opts.t_end);
        const auto first = step.onAttemptSupport(
            {.level = ts::nextAttemptTimeLevel(whole, system.temporalOrder(), history, whole.dt, whole.t_end, 0u),
             .committed = history, .clock_tolerance = whole.clockTolerance()});
        const auto* proposal = std::get_if<ts::AttemptRefusal>(&first);
        ASSERT_NE(proposal, nullptr);
        ASSERT_EQ(proposal->kind, ts::AttemptRefusalKind::Propose);
        ASSERT_TRUE(proposal->proposed_interval.has_value());
        const auto unresolvable = attempt_options(0x1p-60);
        ASSERT_LT(unresolvable.dt, unresolvable.clockTolerance());
        const auto second = step.onAttemptSupport(
            {.level = ts::nextAttemptTimeLevel(unresolvable, system.temporalOrder(), history, unresolvable.dt,
                                               unresolvable.t_end, 1u),
             .committed = history, .clock_tolerance = unresolvable.clockTolerance(), .proposed_interval = true});
        const auto* stop = std::get_if<ts::AttemptRefusal>(&second);
        ASSERT_NE(stop, nullptr);
        EXPECT_EQ(stop->kind, ts::AttemptRefusalKind::Stop);
        EXPECT_FALSE(stop->observed_as.has_value());
        EXPECT_EQ(stop->message,
                  proposal->message + ": unresolved native flow clock from 0 to 8.6736173798840355e-19");
        EXPECT_EQ(service->captureMaterialSource("swept"), accepted);
        EXPECT_EQ(system.cutIntegrationContext(), prior_context);
        return;
    }
    if (correction_bound) {
        const auto result = carried_run(transient, service, history, sol, opts, {1, 1e-9},
            {backend, [&](const auto&){ (void)geometry.refresh(); }}, observed(cb));
        if (trace) trace->outcomes.push_back(F::test::reportOutcome(result));
        EXPECT_FALSE(result.success);
        EXPECT_EQ(history.time(),0.);
        EXPECT_EQ(accepted_steps,0);
        EXPECT_EQ(service->captureMaterialSource("swept"),accepted);
        EXPECT_EQ(system.cutIntegrationContext(),prior_context);
        return;
    }

    if (transverse_acceleration || extra_contact) {
        int publications = 0;
        const auto observe = [&](const Cut& cut,const auto& layout,double,double) {
            ++publications;
            const auto labels = layout.componentRows();
            std::vector<std::uint64_t> local, heights;
            for (const auto& o : cut.overlaps) {
                const auto parent = access.getCellGlobalId(o.target_parent);
                const auto rows = layout.volumeRows(parent,o.target_region);
                const auto& xi = o.target_coordinates.front();
                const auto y = parent==0 ? xi[1] : xi[0]+xi[1];
                local.insert(local.end(),{std::uint64_t(labels.at(rows[0])),std::uint64_t(extra_contact && y>.5)});
                if (transverse_acceleration) for (const auto& p : o.target_coordinates)
                    heights.push_back(std::bit_cast<std::uint64_t>(parent==0 ? p[1] : p[0]+p[1]));
            }
            if (transverse_acceleration) {
                const auto y = F::systems::collectiveGatherWords(heights,comm,"transversely advected endpoints");
                ASSERT_FALSE(y.empty());
                const auto [lo,hi] = std::minmax_element(y.begin(),y.end());
                EXPECT_EQ(std::bit_cast<double>(*lo),7./16);
                EXPECT_EQ(std::bit_cast<double>(*hi),.5);
            }
            const auto all = F::systems::collectiveGatherWords(local,comm,"accepted contact bands");
            std::array<std::set<std::uint64_t>,2> bands;
            for (std::size_t i=0; i<all.size(); i+=2) bands[all[i+1]].insert(all[i]);
            EXPECT_EQ(bands[0].size(),1u);
            EXPECT_EQ(bands[1].size(),extra_contact ? 1u : 0u);
            if (extra_contact) EXPECT_NE(bands[0],bands[1]);
        };
        const auto result = carried_run(transient, service, history, sol, opts, {8, 1e-9},
            {backend, [&](const auto&){ (void)geometry.refresh(); }, {}, observe}, cb);
        EXPECT_EQ(history.time(),.25) << result.message;
        EXPECT_EQ(result.steps_taken,1);
        EXPECT_EQ(publications,1);
        return;
    }
    std::vector<double> announced, attempts;
    if (capped_retry) {
        cb.on_dt_updated = [&](double,double next,int,int) { announced.push_back(next); };
        cb.on_step_start = [&](const auto& h) { attempts.push_back(h.dt()); };
    }
    if (changed_branches || moving_event) {
        const auto result = carried_run(transient, service, history, sol, opts, {8, 1e-9},
            {backend, [&](const auto&){ (void)geometry.refresh(); }}, observed(cb));
        if (trace) trace->outcomes.push_back(F::test::reportOutcome(result));
        if (changed_branches) {
            // The corrected endpoint joins the upper pair at the same clock
            // where the predictor requested localization of the lower pair.
            EXPECT_FALSE(result.success);
            EXPECT_EQ(history.time(),0.);
            EXPECT_EQ(accepted_steps,0);
            EXPECT_EQ(service->captureMaterialSource("swept"),accepted);
            EXPECT_EQ(system.cutIntegrationContext(),prior_context);
            EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.u(),comm),initial);
            EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uPrev(),comm),initial);
            EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uPrev2(),comm),initial);
            EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uDot(),comm),zero);
            EXPECT_NE(result.message.find("corrected endpoint"),std::string::npos) << result.message;
        } else {
            if (capped_retry) {
                // The time loop announces each decision of the controller (OD-G27-4 (a)): its larger first
                // retry, then its halvings; the active proposal still caps the attempts at the contact.
                EXPECT_EQ(announced,(std::vector<double>{.5,.125,.125}));
                EXPECT_EQ(attempts.front(),.75);
                EXPECT_EQ(attempts.back(),.125);
                EXPECT_EQ(std::count(attempts.begin(),attempts.end(),.5),0);
            }
            ASSERT_EQ(controller->rejections().size(),capped_retry ? 2u : 1u);
            EXPECT_EQ(controller->rejections().front().info.dt,.25);
            EXPECT_EQ(controller->rejections().front().reason,ts::StepRejectReason::CutTopologyChanged);
            EXPECT_EQ(history.time(),.125);
            EXPECT_EQ(accepted_steps,1);
        }
        return;
    }
    // A layout-sized resource of a support observer (G27 B.8): a vector made from the host's factory at each
    // notice is sized to the system's DOF count in every hook that sees that support, the stage support's
    // candidate stage and the endpoint support's presented gate and commit-ready hooks.
    std::unique_ptr<F::backends::GenericVector> sized;
    std::vector<std::string> sizes;
    if (observe_supports) {
        const auto sizedTo = [&](const char* hook, F::GlobalIndex size) {
            ASSERT_TRUE(sized);
            EXPECT_EQ(sized->size(), system.dofHandler().getNumDofs()) << hook;
            EXPECT_EQ(sized->size(), size) << hook;
            sizes.push_back(std::string(hook) + " " + std::to_string(sized->size()));
        };
        cb.on_support_installed = [&, sizedTo](const ts::SupportInstallation& installation) {
            sized = sol.factory->createVector(system.dofHandler().getNumDofs());
            sizedTo(installation.role == ts::AttemptSupportRole::Stage ? "stage notice" : "endpoint notice",
                    system.dofHandler().getNumDofs());
        };
        cb.on_candidate_stage = [sizedTo, counted = cb.on_candidate_stage](const ts::CandidateStageObservation& stage) {
            counted(stage);
            sizedTo("candidate stage", stage.state_vector->size());
        };
        cb.on_step_candidate_ready = [sizedTo](ts::TimeHistory& candidate, const ts::NewtonReport&)
            -> std::optional<ts::StepRejectReason> {
            sizedTo("ready", candidate.u().size());
            return std::nullopt;
        };
        cb.on_step_commit_ready = [sizedTo](ts::TimeHistory& candidate) {
            sizedTo("commit ready", candidate.u().size());
        };
    }
    const bool joins = !graze && right_v == v1;
    const double accepted_time = joins ? .25 : dt;
    const bool localized = joins && dt > accepted_time;
    int rejections = 0;
    cb.on_step_rejected = [&](const auto& restored, auto reason, const auto&) {
        ++rejections;
        EXPECT_EQ(reason, ts::StepRejectReason::CutTopologyChanged);
        EXPECT_EQ(restored.time(), 0.);
        EXPECT_EQ(restored.dt(), dt);
        EXPECT_EQ(restored.attemptEndTime(), dt);
        EXPECT_EQ(service->captureMaterialSource("swept"), accepted);
        EXPECT_EQ(system.cutIntegrationContext(), prior_context);
    };
    const auto observe = [&](int step, std::span<const F::systems::PlanarMaterialFieldBalance> records) {
        EXPECT_EQ(step, 1);
        ASSERT_EQ(records.size(), 2);
        for (const auto& leg : records) {
            const auto& g = leg.geometry;
            EXPECT_EQ(leg.start_time, intervals ? accepted_time / 2 : 0.);
            EXPECT_EQ(leg.end_time, intervals ? accepted_time : accepted_time / 2);
            EXPECT_EQ(g.sources.size(), 2);
            EXPECT_EQ(g.targets.size(), intervals && joins ? 1 : 2);
            ASSERT_EQ(g.transfers.size(), 2);
            double px = 0, py = 0;
            std::vector<double> incoming;
            for (const auto& [id, measure] : g.transfers) {
                EXPECT_DOUBLE_EQ(measure.departure.area, 1./1024);
                EXPECT_DOUBLE_EQ(measure.arrival.area, 1./1024);
                const auto& integrals = leg.integrals.at(id);
                incoming.push_back(integrals[0][0]);
                px += integrals[0][1];
                py += integrals[1][1];
            }
            std::sort(incoming.begin(), incoming.end());
            EXPECT_NEAR(incoming.front(), right_v/512, 2e-15);
            EXPECT_NEAR(incoming.back(), v0/512, 2e-15);
            EXPECT_NEAR(px, (v0+right_v)/512, 2e-15);
            EXPECT_NEAR(py, 0., 2e-15);
            ++intervals;
        }
    };
    double next_dt = 0.;
    std::vector<std::uint64_t> checkpoint, history_words;
    const auto record = [&](const auto& cut, const auto& layout, double elapsed, double next) {
        EXPECT_EQ(elapsed, accepted_time / 2);
        next_dt = next;
        if (localized && !adaptive) {
            checkpoint = F::systems::packPlanarMaterialCheckpoint(cut, access, comm);
            history_words = ts::writeTimeHistoryPacket(system, history, rowIdentity(system, layout, cut),
                                                       flow::planarMaterialHistoryPacketTexts);
        }
    };
    const auto report = carried_run(transient, service, history, sol, opts, {8, 1e-9},
        {backend, [&](const auto&) {(void)geometry.refresh(); }, observe, record}, observed(cb));
    if (trace) trace->outcomes.push_back(F::test::reportOutcome(report));
    if (observe_supports) {
        // Two layouts of different sizes: the stage support's and the endpoint support's.
        EXPECT_EQ(sizes, (std::vector<std::string>{"stage notice 18", "candidate stage 18", "endpoint notice 9",
                                                   "ready 9", "commit ready 9"}));
    }
    if (unresolved) {
        EXPECT_FALSE(report.success);
        EXPECT_NE(report.message.find("contact"), std::string::npos) << report.message;
        EXPECT_EQ(history.time(), 0.);
        EXPECT_EQ(history.stepIndex(), 0);
        EXPECT_EQ(accepted_steps, 0);
        EXPECT_EQ(intervals, 0);
        EXPECT_EQ(rejections, 1);
        EXPECT_EQ(service->captureMaterialSource("swept"), accepted);
        EXPECT_EQ(system.cutIntegrationContext(), prior_context);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.u(), comm), initial);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uPrev(), comm), initial);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uPrev2(), comm), initial);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uDot(), comm), zero);
        return;
    }
    // A run stopped by its step limit within its clock tolerance below its end ends there (OD-G27-8 (a)): a
    // contact one ulp before the end is such a stop.
    const bool ends = !localized || opts.t_end - accepted_time <= opts.clockTolerance();
    EXPECT_EQ(report.success, ends) << report.message;
    EXPECT_EQ(history.time(), localized && ends ? opts.t_end : accepted_time);
    EXPECT_EQ(history.stepIndex(), 1);
    EXPECT_EQ(accepted_steps, 1);
    EXPECT_EQ(intervals, 2);
    EXPECT_EQ(rejections, int(localized));
    EXPECT_EQ(starts, rejections + 1);
    EXPECT_GE(stages, 1);
    if (!adaptive) EXPECT_EQ(next_dt, dt);
    if (localized && !adaptive) {
        F::systems::FESystem restarted_system(mesh);
        const auto restarted_phi = restarted_system.addField({.name = "phi", .space = p1,
            .source_kind = F::systems::FieldSourceKind::PrescribedData});
        auto restarted_geometry = F::level_set::cutGeometry(restarted_system, *mesh,
            {.level_set_field_name = "phi", .domain_id = "swept", .interface_marker = 92});
        (void)restarted_geometry.side(F::forms::CutVolumeSide::Negative);
        ns::IncompressibleNavierStokesVMSModule(vec, p1, physics).registerOn(restarted_system);
        restarted_system.setup();
        restarted_system.setPrescribedFieldCoefficients(restarted_phi, coeff);
        (void)restarted_geometry.refresh();
        auto restarted_service = restarted_geometry.service();
        const auto cut = std::make_shared<Cut>(F::systems::restorePlanarMaterialCheckpoint(
            restarted_service->captureMaterialSource("swept")->domain.request(), access, checkpoint, comm));
        restarted_service->setMaterialSource("swept", cut);
        (void)restarted_geometry.refresh();
        const auto restored = FE::systems::preparePlanarMaterialStage(restarted_system, *cut, accepted_time/2, accepted_time/2);
        restarted_system.setCutIntegrationContext(restored.context);
        restarted_system.rebindCutFieldLayout();
        auto restored_backend = make_backend(restarted_system);
        auto restart = ts::readTimeHistoryPacket(restarted_system, *restored_backend.factory,
                                                 rowIdentity(restarted_system, *restored.layout, *cut), history_words,
                                                 flow::planarMaterialHistoryPacketTexts);
        EXPECT_EQ(ts::writeTimeHistoryPacket(restarted_system, restart,
                                             rowIdentity(restarted_system, *restored.layout, *cut),
                                             flow::planarMaterialHistoryPacketTexts), history_words);
        EXPECT_EQ(restart.time(), accepted_time);
        EXPECT_EQ(restart.dtPrev(), accepted_time);
        EXPECT_EQ(restart.stepIndex(), 1);
        if (resume) {
            // This position leaves wet material on both owners after merger.
            // A short physical interval resolves the nonuniform projected velocity.
            opts.t0 = accepted_time;
            opts.dt = tiny_remainder ? std::nextafter(accepted_time,1.) - accepted_time : 0x1p-25;
            opts.t_end = opts.t0 + opts.dt;
            const auto next_interval = [&](auto& active, auto& domain, auto& h, auto& solvers) {
                const auto alpha = ts::utils::generalizedAlphaFirstOrderForStep(1., h.dtPrev(), opts.dt);
                auto time_integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
                    ts::GeneralizedAlphaFirstOrderIntegratorOptions{alpha.alpha_m, alpha.alpha_f, alpha.gamma, 0});
                F::systems::TransientSystem next(active, time_integrator);
                std::pair<std::vector<std::uint64_t>, std::vector<std::uint64_t>> packets;
                const auto report = carried_run(next, domain.service(), h, solvers, opts, {8, 1e-9},
                    {[&]{ return make_backend(active); }, [&](const auto&) { (void)domain.refresh(); }, {},
                     [&](const auto& cut, const auto& layout, double, double) {
                         packets.first = F::systems::packPlanarMaterialCheckpoint(cut, access, comm);
                         packets.second = ts::writeTimeHistoryPacket(active, h, rowIdentity(active, layout, cut),
                                                                     flow::planarMaterialHistoryPacketTexts);
                     }}, {});
                if (tiny_remainder) {
                    // A run that starts within its clock tolerance below its end ends there with no step
                    // (OD-G27-9 (a)): its clock is set to the end, and no checkpoint is written.
                    EXPECT_TRUE(report.success) << report.message;
                    EXPECT_EQ(h.time(),opts.t_end);
                    EXPECT_EQ(h.stepIndex(),1);
                    EXPECT_EQ(report.steps_taken,0);
                    EXPECT_EQ(report.final_time,opts.t_end);
                    EXPECT_TRUE(packets.first.empty() && packets.second.empty());
                    return packets;
                }
                EXPECT_TRUE(report.success) << report.message;
                EXPECT_EQ(h.stepIndex(), 2);
                EXPECT_EQ(h.time(), opts.t_end);
                return packets;
            };
            const auto uninterrupted = next_interval(system, geometry, history, sol);
            const auto resumed = next_interval(restarted_system, restarted_geometry, restart, restored_backend);
            EXPECT_EQ(uninterrupted, resumed);
        }
    }
}

// The contact runs traced (P1.6.1): the proposal of the contact clock, a corrected endpoint that misses the
// required event, and the correction bound while a proposal is active.
void traceContact(const std::string& name, double dt, Encounter options)
{
    if (F::systems::CollectiveCommunicator(MPI_COMM_WORLD).size() != 2) GTEST_SKIP() << "two native owners";
    F::test::StepTraceRecord trace;
    options.trace = &trace;
    firstContact(dt, options);
    F::test::expectStepTrace(trace, traceGolden(name), name);
}

TEST(PlanarMaterialFlowMPI, TraceOfAContactProposal) {
    traceContact("contact_proposal", .75, {.observe_supports = true});
}
TEST(PlanarMaterialFlowMPI, TraceOfACorrectedEndpointThatMissesTheRequiredEvent) {
    traceContact("contact_event_mismatch", .75, {.changed_branches = true});
}
TEST(PlanarMaterialFlowMPI, TraceOfTheCorrectionBoundWhileAProposalIsActive) {
    traceContact("contact_correction_bound", .75, {.transverse_acceleration = true, .correction_bound = true});
}

TEST(PlanarMaterialFlowMPI, LocalizedMaterialFacesFollowTheirCommonTransverseAcceleration) {
    firstContact(.25,{.transverse_acceleration=true});
    firstContact(.75,{.transverse_acceleration=true});
}
TEST(PlanarMaterialFlowMPI, CorrectedEndpointMayAddAnotherSimultaneousWetContact) {
    firstContact(.25,{.extra_contact=true});
    firstContact(.75,{.extra_contact=true});
}
TEST(PlanarMaterialFlowMPI, RetryCallbackReceivesTheContactCappedStep) {
    firstContact(.75,{.adaptive=true,.moving_event=true,.capped_retry=true});
}
TEST(PlanarMaterialFlowMPI, LocalizedRestartWithinItsClockToleranceOfTheEndFinishesThere) {
    firstContact(std::nextafter(.25,1.),{.resume=true,.tiny_remainder=true});
}
TEST(PlanarMaterialFlowMPI, ACorrectedEndpointMustJoinTheRequestedBranches) {
    firstContact(.75,{.changed_branches=true});
}
TEST(PlanarMaterialFlowMPI, CorrectedMissingEventUsesConfiguredRetry) {
    firstContact(.75,{.adaptive=true,.moving_event=true});
}
TEST(PlanarMaterialFlowMPI, LocalizeContactBetweenStageSamples) { firstContact(.75); }
TEST(PlanarMaterialFlowMPI, AProposedIntervalItsClockCannotResolveStopsWithTheProposalsDescription) {
    firstContact(.75, {.unresolved_proposal = true});
}
TEST(PlanarMaterialFlowMPI, LocalizeSecondLegContactWithReversedOwners) { firstContact(.375, {.reverse = true}); }
TEST(PlanarMaterialFlowMPI, ContactImmediatelyBeforeTerminalClockStillEndsAtContact) {
    firstContact(std::nextafter(.25, 1.));
}
TEST(PlanarMaterialFlowMPI, LocalizeAContactAtTheOperatorStage) { firstContact(.5); }
TEST(PlanarMaterialFlowMPI, RestoreAndLocalizeAnOverlappingEndpoint) { firstContact(9./32); }
TEST(PlanarMaterialFlowMPI, RestoreAndLocalizeAnOverlappingPredictor) { firstContact(9./16); }
TEST(PlanarMaterialFlowMPI, RestartAndAdvanceFromConservativeContact) {
    firstContact(.75, {.resume = true});
}
TEST(PlanarMaterialFlowMPI, LocalizeContactWithController) { firstContact(.75, {.adaptive = true}); }
TEST(PlanarMaterialFlowMPI, LandOnExistingContactEndpoint) { firstContact(.25); }
TEST(PlanarMaterialFlowMPI, PreserveGrazingContactEndpoint) { firstContact(.25, {.graze = true}); }
TEST(PlanarMaterialFlowMPI, PassThroughIsolatedGrazingContact) { firstContact(.75, {.graze = true}); }
TEST(PlanarMaterialFlowMPI, AcceptClockImmediatelyBeforeContact) { firstContact(1./3, {.right_v = -1./8}); }
TEST(PlanarMaterialFlowMPI, RestoreClockBracketingUnrepresentableContact) {
    firstContact(std::nextafter(1./3, 1.), {.right_v = -1./8, .unresolved = true});
}

const F::test::StepTraceGolden& traceGolden(const std::string& name)
{
    static const std::map<std::string, F::test::StepTraceGolden> goldens{
        {"contact_correction_bound", {
            .hooks = {
                "swept.start size=18 time=0 dt=0.75 end=0.75 prev=0.75 step=0 host=1",
                "swept.rejected size=18 time=0 dt=0.75 end=0.75 prev=0.75 step=0 host=1 reason=CutTopologyChanged report=none",
                "swept.start size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.before_solve size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 solve_time=0.25 solve_dt=0.25",
                "swept.nonlinear_done size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0",
                "swept.stage size=21 step=1 attempt=1 start=0 end=0.25 dt=0.25 state_time=0.125 fraction=0.5",
                "swept.before_accept size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0",
                "swept.discarded size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.rejected size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 reason=ErrorTooLarge report=converged:0",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0 message=shared material contact between source parent 0, region 233860667782975959, simplex 0 and source parent 1, region 7152893791524756498, simplex 0 at time [0.25, 0.25], step duration [0.25, 0.25] in swept box [0.53124999999999989, 0.40624999999999994, 0.53125000000000011, 0.46875000000000006]: material interface did not converge within 1 geometry iterations, displacement defect 0.031250",
            },
            .supports = {
                "swept.support epoch=1 role=stage step=1 attempt=1 correction=0 size=21 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
            },
        }},
        {"contact_event_mismatch", {
            .hooks = {
                "swept.start size=36 time=0 dt=0.75 end=0.75 prev=0.75 step=0 host=1",
                "swept.rejected size=36 time=0 dt=0.75 end=0.75 prev=0.75 step=0 host=1 reason=CutTopologyChanged report=none",
                "swept.start size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.before_solve size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 solve_time=0.25 solve_dt=0.25",
                "swept.nonlinear_done size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:1",
                "swept.stage size=42 step=1 attempt=1 start=0 end=0.25 dt=0.25 state_time=0.125 fraction=0.5",
                "swept.before_accept size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:1",
                "swept.discarded size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.rejected size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 reason=ErrorTooLarge report=converged:1",
                "swept.start size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.before_solve size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 solve_time=0.25 solve_dt=0.25",
                "swept.nonlinear_done size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0",
                "swept.stage size=42 step=1 attempt=2 start=0 end=0.25 dt=0.25 state_time=0.125 fraction=0.5",
                "swept.before_accept size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0",
                "swept.discarded size=30 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.rejected size=36 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 reason=CutTopologyChanged report=converged:0",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=0 final_time=0 message=the corrected endpoint did not realize shared material contact between source parent 0, region 18056439478112473900, simplex 0 and source parent 1, region 7152893791524756498, simplex 0 at time [0.25, 0.25], step duration [0.25, 0.25] in swept box [0.53124999999999989, 0.40624999999999994, 0.53125000000000011, 0.46875000000000006]. The corrected event was shared material contact between source parent 0, region 233859568271347748, simplex 1 and source parent 1, region 8401221019749979215, simplex 0 at time [0.25, 0.25], step duration [0.25, 0.25] in swept box [0.53124999999999989, 0.53124999999999989, 0.53125000000000011, 0.57031250000000011]",
            },
            .supports = {
                "swept.support epoch=1 role=stage step=1 attempt=1 correction=0 size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.support epoch=2 role=stage step=1 attempt=2 correction=1 size=42 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.support epoch=3 role=endpoint step=1 attempt=2 correction=1 size=30 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
            },
        }},
        {"contact_proposal", {
            .hooks = {
                "swept.start size=18 time=0 dt=0.75 end=0.75 prev=0.75 step=0 host=1",
                "swept.rejected size=18 time=0 dt=0.75 end=0.75 prev=0.75 step=0 host=1 reason=CutTopologyChanged report=none",
                "swept.start size=18 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.before_solve size=18 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 solve_time=0.25 solve_dt=0.25",
                "swept.nonlinear_done size=18 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0",
                "swept.stage size=18 step=1 attempt=1 start=0 end=0.25 dt=0.25 state_time=0.125 fraction=0.5",
                "swept.before_accept size=18 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0",
                "swept.ready size=9 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1 report=converged:0 reason=none",
                "swept.commit_ready size=9 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.accepted size=9 time=0.25 dt=0.25 end=0.5 prev=0.25 step=1 host=1",
                "swept.completed size=9 time=0.25 dt=0.25 end=0.5 prev=0.25 step=1 host=1 next_dt=0.75 next_order=0 resume_step=1 dt_history=0.25,0.75",
            },
            .dt_updates = {
            },
            .outcomes = {
                "report success=0 steps=1 final_time=0.25 message=TimeLoop: max_steps exceeded (steps=1 final_time=0.25 t_end=0.75 shortfall=0.5 tolerance=2.2204460492503131e-13)",
            },
            .supports = {
                "swept.support epoch=1 role=stage step=1 attempt=1 correction=0 size=18 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
                "swept.support epoch=2 role=endpoint step=1 attempt=1 correction=0 size=9 time=0 dt=0.25 end=0.25 prev=0.75 step=0 host=1",
            },
        }},
    };
    return F::test::stepTraceGolden(goldens, name);
}
}
}
#endif
