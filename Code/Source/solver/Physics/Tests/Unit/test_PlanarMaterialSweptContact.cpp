#include <gtest/gtest.h>
#if SVMP_FE_WITH_MESH && FE_HAS_MPI && FE_HAS_FSILS
#include "Assembly/MeshAccess.h"
#include "Geometry/CutQuadratureMapping.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "Mesh/Mesh.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowStep.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

namespace svmp::Physics::test {
namespace {
namespace F=svmp::FE;
namespace ns=formulations::navier_stokes;
namespace flow=ns::free_surface;
namespace ts=F::timestepping;
using P=std::array<double,3>;
using T=F::interfaces::PlanarMaterialTriangle;
using Cut=F::interfaces::PlanarMaterialCut;
using Layout=F::dofs::PlanarMaterialP1Layout;
constexpr double h=1./32, rho=2., v0=5./8, v1=-3./8;

void firstContact(double dt, bool graze, bool reverse=false, double right_v=v1, bool unresolved=false, bool adaptive=false)
{
    const F::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size()!=2) GTEST_SKIP() << "two native owners";
    auto mesh=std::make_shared<Mesh>(MeshComm(comm.native()));
    const CellShape tri{CellFamily::Triangle,3,1};
    const std::vector<index_t> cells=reverse?std::vector<index_t>{1,3,2,0,1,2}:std::vector<index_t>{0,1,2,1,3,2};
    mesh->build_from_arrays_global_and_partition(2, {0,0,1,0,0,1,1,1}, {0,3,6},
        cells, {tri,tri}, PartitionHint::Cells,1,{{"partition_method","block"}});
    if(reverse){
        auto ids=mesh->cell_gids();
        for(auto& id:ids) id=1-id;
        mesh->set_cell_gids(ids);
    }
    F::assembly::MeshAccess access(*mesh);
    F::systems::FESystem system(mesh);
    auto p1=std::make_shared<F::spaces::H1Space>(F::ElementType::Triangle3,1);
    auto vec=std::make_shared<F::spaces::ProductSpace>(p1,2);
    const auto phi=system.addField({.name="phi",.space=p1,.source_kind=F::systems::FieldSourceKind::PrescribedData});
    auto geometry=F::level_set::cutGeometry(system,*mesh,{.level_set_field_name="phi",.domain_id="swept",.interface_marker=92});
    (void)geometry.side(F::forms::CutVolumeSide::Negative);
    ns::IncompressibleNavierStokesVMSOptions physics;
    physics.density=rho; physics.viscosity=.02; physics.jit_policy.enable=false; physics.jit_policy.enable_was_explicitly_set=true;
    ns::FreeSurfaceBoundary liquid;
    liquid.implementation=ns::FreeSurfaceImplementation::UnfittedLevelSet;
    liquid.interface_marker=92; liquid.level_set_field_name="phi"; liquid.generated_interface_domain_id="swept";
    liquid.active_domain=ns::FreeSurfaceActiveDomain::LevelSetNegative; liquid.external_pressure=0.; liquid.carry_material_interface=true;
    physics.free_surface.push_back(liquid);
    ns::IncompressibleNavierStokesVMSModule(vec,p1,physics).registerOn(system);
    system.setup();
    std::vector<double> seed_values(mesh->n_vertices()), coeff(system.fieldDofHandler(phi).getNumDofs());
    for(std::size_t i=0;i<seed_values.size();++i) { auto x=mesh->get_vertex_coords(i);seed_values[i]=x[0]+x[1]-.25; }
    (void)system.projectMeshVertexValuesToFieldCoefficients(phi,seed_values,1,coeff);
    system.setPrescribedFieldCoefficients(phi,coeff); (void)geometry.refresh();
    auto service=geometry.service();
    auto req=service->captureMaterialSource("swept")->domain.request(); ++req.source.value_revision;
    std::vector<T> seeds;
    access.forEachOwnedCell([&](F::GlobalIndex local){
        const auto id=access.getCellGlobalId(local);
        const bool left=id==0; const double x=left?3./8:5./8, y=.5+(graze?(left?-h:h):0);
        T a; a.source_parent_global_id=id; a.source_region=11+id;
        if(left) a.departure={P{x-h,y,0},P{x,y-h,0},P{x,y+h,0}};
        else a.departure={P{x+h,y,0},P{x,y+h,0},P{x,y-h,0}};
        a.interface_edges={std::uint64_t(1+id*3),std::uint64_t(2+id*3),std::uint64_t(3+id*3)};
        a.arrival=a.source_coordinates=a.departure;
        if(!left) for(auto& p:a.source_coordinates) p={p[0]+p[1]-1,1-p[0],0};
        seeds.push_back(a);
    });
    auto accepted=std::make_shared<Cut>(F::systems::buildDistributedPlanarMaterialCut(req,access,seeds,comm));
    service->setMaterialSource("swept",accepted);(void)geometry.refresh();
    const auto frozen=flow::preparePlanarMaterialFlowStage(system,*accepted,dt,dt);
    system.setCutIntegrationContext(frozen.context); system.rebindCutFieldLayout();
    const auto prior_context=system.cutIntegrationContext();
    const auto uf=system.fieldMap().getFieldIndex("u");
    const auto backend=[&]{
        F::backends::BackendFactory::CreateOptions o; o.dof_per_node=3;o.dof_permutation=system.dofPermutation();o.mpi_comm=comm.native();
        auto f=F::backends::BackendFactory::create(F::backends::BackendKind::FSILS,o);
        (void)f->createMatrix(*system.distributedSparsityIfAvailable("equations"));
        F::backends::SolverOptions lo; lo.method=F::backends::SolverMethod::GMRES;
        lo.preconditioner=F::backends::PreconditionerType::RowColumnScaling;lo.rel_tol=1e-10;lo.abs_tol=1e-13;lo.max_iter=100;lo.krylov_dim=40;
        auto l=f->createLinearSolver(lo);return flow::PlanarMaterialFlowSolvers{std::move(f),std::move(l)};
    };
    auto sol=backend();auto history=ts::TimeHistory::allocate(*sol.factory,system.dofHandler().getNumDofs(),2,true);
    std::vector<double> initial(system.dofHandler().getNumDofs()),zero(initial.size(),0.);
    for(F::GlobalIndex row=0;row<frozen.layout->numRows();++row)
        initial.at(system.fieldMap().componentToGlobal(uf,0,row))=frozen.layout->key(row).anchor_parent_global_id==0?v0:right_v;
    F::systems::assignFeOrderedVectorCollectively(history.u(),initial,comm);
    F::systems::assignFeOrderedVectorCollectively(history.uDot(),zero,comm);
    for(int k=1;k<=history.historyDepth();++k) history.uPrevK(k).copyFrom(history.u());
    history.setDt(dt);history.setPrevDt(dt);history.primeDtHistory(dt);
    ts::TimeLoopOptions opts;opts.dt=opts.t_end=dt;opts.max_steps=1;opts.scheme=ts::SchemeKind::GeneralizedAlpha;
    if(adaptive) opts.step_controller=std::make_shared<ts::SimpleStepController>(ts::SimpleStepControllerOptions{
        .min_dt=dt/8,.max_dt=dt,.max_retries=3,.increase_factor=1.});
    opts.generalized_alpha_rho_inf=1.;opts.newton.abs_tolerance=1e-11;opts.newton.rel_tolerance=1e-10;opts.newton.max_iterations=12;
    opts.newton.residual_op=opts.newton.jacobian_op="equations";
    const auto a=ts::utils::generalizedAlphaFirstOrderForStep(1.,dt,dt);
    auto inte=std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(ts::GeneralizedAlphaFirstOrderIntegratorOptions{a.alpha_m,a.alpha_f,a.gamma,0});
    F::systems::TransientSystem transient(system,inte);
    ts::TimeLoopCallbacks cb;int starts=0,accepted_steps=0,stages=0,intervals=0;
    cb.on_step_start=[&](const auto&){++starts;};
    cb.on_step_accepted=[&](auto&){++accepted_steps;};
    cb.on_candidate_stage=[&](const auto&){++stages;};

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
    const auto observe = [&](int step, std::span<const flow::PlanarMaterialFlowIntervalBalance> records) {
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
                const auto& momentum = leg.momentum.at(id);
                incoming.push_back(momentum.departure[0]);
                px += momentum.arrival[0];
                py += momentum.arrival[1];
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
    const auto record = [&](const auto&, const auto&, double elapsed, double next) {
        EXPECT_EQ(elapsed, accepted_time / 2);
        next_dt = next;
    };
    const auto report = flow::runPlanarMaterialFlow(transient, *service, history, sol.factory, sol.linear,
        opts, 8, 1e-9, backend, [&](const auto&){(void)geometry.refresh();}, cb, record, observe);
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
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.u(),comm), initial);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uPrev(),comm), initial);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uPrev2(),comm), initial);
        EXPECT_EQ(F::systems::captureFeOrderedVectorCollectively(history.uDot(),comm), zero);
        return;
    }
    EXPECT_EQ(report.success, !localized) << report.message;
    EXPECT_EQ(history.time(), accepted_time);
    EXPECT_EQ(history.stepIndex(), 1);
    EXPECT_EQ(accepted_steps, 1);
    EXPECT_EQ(intervals, 2);
    EXPECT_EQ(rejections, int(localized));
    EXPECT_EQ(starts, rejections + 1);
    EXPECT_GE(stages, 1);
    if (!adaptive) EXPECT_EQ(next_dt, dt);
}

TEST(PlanarMaterialFlowMPI, LocalizeContactBetweenStageSamples) { firstContact(.75, false); }
TEST(PlanarMaterialFlowMPI, LocalizeSecondLegContactWithReversedOwners) { firstContact(.375, false, true); }
TEST(PlanarMaterialFlowMPI, LocalizeContactWithController) { firstContact(.75, false, false, v1, false, true); }
TEST(PlanarMaterialFlowMPI, LandOnExistingContactEndpoint) { firstContact(.25, false); }
TEST(PlanarMaterialFlowMPI, PreserveGrazingContactEndpoint) { firstContact(.25, true); }
TEST(PlanarMaterialFlowMPI, PassThroughIsolatedGrazingContact) { firstContact(.75, true); }
TEST(PlanarMaterialFlowMPI, AcceptClockImmediatelyBeforeContact) { firstContact(1./3, false, false, -1./8); }
TEST(PlanarMaterialFlowMPI, RestoreClockBracketingUnrepresentableContact) {
    firstContact(std::nextafter(1./3, 1.), false, false, -1./8, true);
}
}
}
#endif
