/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>
#if SVMP_FE_WITH_MESH
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/MeshAccess.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#include "LevelSet/PlanarMaterialSignedDistance.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetGeometryService.h"
#include "Mesh/Mesh.h"
#include "Systems/SystemCollectives.h"
#include "Systems/PlanarMaterialTransport.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <set>

#include <mpi.h>

namespace svmp::FE::interfaces
{
namespace
{
using Point = std::array<Real, 3>;
using systems::CollectiveCommunicator;

std::shared_ptr<svmp::Mesh> twoTriangles(bool reverse, int halo = 1, Real width = 1, Real top_extension = 0)
{
    auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    std::vector<svmp::index_t> nodes{0, 1, 2, 1, 3, 2};
    if (reverse)
        std::rotate(nodes.begin(), nodes.begin() + 3, nodes.end());
    mesh->build_from_arrays_global_and_partition(2, {0, 0, width, 0, 0, 1, width + top_extension, 1},
                                                 {0, 3, 6}, nodes, {tri, tri}, svmp::PartitionHint::Cells, halo,
                                                 {{"partition_method", "block"}});
    return mesh;
}

CutInterfaceDomainRequest materialRequest()
{
    CutInterfaceDomainRequest r;
    r.interface_marker = 92;
    r.source = LevelSetInterfaceSource::fromEvaluator("carried", 1, 2);
    r.generated_domain_id = "carried";
    r.quadrature_order = 2;
    return r;
}

TEST(PlanarMaterialCutMPI, IndependentDonorsOnAdjoiningContactSpansRequireTheirOwnWetTraces)
{
    using T = PlanarMaterialTriangle;
    using P = std::array<Real,3>;
    using C = PlanarTriangleCoordinates;
    using SourceKey = std::pair<GlobalIndex,std::uint64_t>;
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size()!=2) GTEST_SKIP();
    const CellShape tri{CellFamily::Triangle,3,1};
    auto mb=std::make_shared<Mesh>(MeshComm(comm.native()));
    mb->build_from_arrays_global_and_partition(2,{0,0,1,0,0,1,.375,0,.375,.625},
        {0,3,6,9},{0,3,4,0,4,2,3,1,4},{tri,tri,tri},PartitionHint::Cells,0,{{"partition_method","block"}});
    assembly::MeshAccess mesh(*mb);
    const auto req=materialRequest();
    for (bool reuse : {false,true}) {
        SCOPED_TRACE(reuse ? "reused front tags" : "distinct front tags");
        std::vector<T> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex local){
            const auto id=mesh.getCellGlobalId(local);
            if (id==1) return;
            const bool left=id==0;
            const double sx=left ? .0625 : -.0625;
            for (int band : {0,1}) {
                T t;
                t.source_parent_global_id=id;
                t.source_region=11+2*band+!left;
                auto& z=t.departure;
                const Real low= .5+band*.125,high=low+.125;
                const P tip=(!band ? (left?P{.34375,.53125,0}:P{.40625,.53125,0}) :
                                           (left?P{.3125,.650390625,0}:P{.5,.4375,0}));
                z=left?C{P{.375,low,0},P{.375,high,0},tip}:C{P{.375,high,0},P{.375,low,0},tip};
                for(int i=0;i<3;++i){
                    z[i][0]-=sx;
                    z[i][1]-=.25;
                    const auto x=z[i][0], y=z[i][1];
                    t.source_coordinates[i]=left?P{x/.375-y/.625,y/.625,0}:P{(x-.375)/.625,y/.625,0};
                    EXPECT_GE(t.source_coordinates[i][0],0);
                    EXPECT_GE(t.source_coordinates[i][1],0);
                    EXPECT_LE(t.source_coordinates[i][0]+t.source_coordinates[i][1],1);
                }
                t.arrival=z;
                t.interface_edges={3*t.source_region+1,3*t.source_region+2,3*t.source_region+3};
                if(reuse&&band)t.interface_edges[0]-=6;
                seeds.push_back(t);
            }
        });
        const auto init=systems::buildDistributedPlanarMaterialCut(req,mesh,seeds,comm);
        const auto frozen=dofs::buildPlanarMaterialP1Layout(init,mesh,comm);
        std::map<SourceKey,std::uint64_t> original;
        for(const auto& o:init.overlaps)
            original[{mesh.getCellGlobalId(o.target_parent),o.target_region}]=o.source_region;
        const auto n_components=[](const auto& layout){
            const auto rows=layout.componentRows();
            return std::set<GlobalIndex>(rows.begin(),rows.end()).size();
        };
        EXPECT_EQ(n_components(frozen),4);
        const auto stable=frozen.componentRows();
        auto label=[&](GlobalIndex parent,std::uint64_t region){return stable.at(frozen.volumeRows(parent,region)[0]);};
        std::vector<T> moving,lo,hi,selected,selected_lo,selected_hi,stage;
        for(auto t:systems::conformingPlanarMaterialSources(init,mesh,comm)){
            const auto g=original.at({t.source_parent_global_id,t.source_region});
            const double dx=g%2 ? .0625 : -.0625;
            C u0,u1;
            u0.fill({dx,.125,0});
            u1.fill({dx,.375,0});
            C stage_rate;
            stage_rate.fill({dx,.15625,0});
            stage.push_back(t.withLinearRateInTime(.125,u0,stage_rate));
            auto predicted=t.withLinearRateInTime(1,u0,u0);
            selected.push_back(predicted);
            (g<13?selected_lo:selected_hi).push_back(predicted);
            t=t.withLinearRateInTime(1,u0,u1);
            moving.push_back(t);
            (g<13?lo:hi).push_back(t);
        }
        const auto pred_end=systems::buildDistributedPlanarMaterialCut(req,mesh,selected,comm);
        const auto pred_layout=dofs::buildPlanarMaterialP1Layout(pred_end,mesh,comm);
        EXPECT_EQ(n_components(pred_layout),2);
        const auto end=systems::buildDistributedPlanarMaterialCut(req,mesh,moving,comm);
        const auto layout=dofs::buildPlanarMaterialP1Layout(end,mesh,comm);
        EXPECT_EQ(n_components(layout),3);
        const auto verify_lineage = [&](const auto& cut,const auto& target,bool both_join) {
            const auto labels=target.componentRows();
            std::vector<std::uint64_t> local;
            for (const auto& overlap : cut.overlaps) {
                const auto donor=label(overlap.source_parent_global_id,overlap.source_region);
                const auto row=target.volumeRows(mesh.getCellGlobalId(overlap.target_parent),overlap.target_region)[0];
                local.insert(local.end(),{1,std::uint64_t(donor),std::uint64_t(labels.at(row))});
            }
            for (const auto& [key,g] : original)
                local.insert(local.end(),{0,g,std::uint64_t(label(key.first,key.second))});
            const auto words=systems::collectiveGatherWords(local,comm,"verify wet donor lineage");
            std::map<std::uint64_t,std::set<std::uint64_t>> received;
            std::map<std::uint64_t,std::uint64_t> source_components;
            for (std::size_t j=0; j<words.size(); j+=3) {
                if (words[j]==0) source_components[words[j+1]]=words[j+2];
                else received[words[j+1]].insert(words[j+2]);
            }
            ASSERT_EQ(source_components.size(),4u);
            std::array<std::uint64_t,4> destination;
            for (unsigned i=0; i<4; ++i) {
                const auto& targets=received.at(source_components.at(11+i));
                ASSERT_EQ(targets.size(),1u);
                destination[i]=*targets.begin();
            }
            EXPECT_EQ(destination[0],destination[1]);
            EXPECT_NE(destination[0],destination[2]);
            EXPECT_NE(destination[0],destination[3]);
            EXPECT_EQ(destination[2]==destination[3],both_join);
        };
        verify_lineage(pred_end,pred_layout,true);
        verify_lineage(end,layout,false);
        const auto arriving=systems::buildDistributedPlanarMaterialCut(req,mesh,stage,comm);
        std::vector<PlanarMaterialSourceId> origins;
        const auto continuation=arriving.continueTrajectory(mesh,.125,1,&origins);
        ASSERT_EQ(continuation.size(),origins.size());
        const auto continued=systems::firstDistributedPlanarMaterialContact(continuation,0,.125,1,comm,label,origins);
        ASSERT_TRUE(continued && continued->positive_span);
        for (bool use_labels : {false,true}) {
            const auto event=[&](const auto& paths) {
                return use_labels ? systems::firstDistributedPlanarMaterialContact(paths,0,0,1,comm,label)
                                  : systems::firstDistributedPlanarMaterialContact(paths,0,0,1,comm);
            };
            const auto total=event(moving),low=event(lo),high=event(hi);
            const auto requested=event(selected),requested_lo=event(selected_lo),requested_hi=event(selected_hi);
            ASSERT_TRUE(requested && requested_lo && requested_hi && requested->positive_span &&
                        requested_lo->positive_span && requested_hi->positive_span);
            ASSERT_TRUE(total && low && high && total->positive_span && low->positive_span && high->positive_span);
            if (use_labels) EXPECT_TRUE(continued->sameMaterialEvent(*total));
            EXPECT_EQ(total->time,(std::array<Real,2>{1.,1.}));
            EXPECT_TRUE(systems::planarMaterialContactSharesSupport(*requested_lo,pred_end,pred_layout,mesh,comm));
            EXPECT_TRUE(systems::planarMaterialContactSharesSupport(*requested_hi,pred_end,pred_layout,mesh,comm));
            interfaces::PlanarMaterialContact wet{};
            const auto ok_lo=systems::planarMaterialContactSharesSupport(*low,end,layout,mesh,comm);
            const auto ok_hi=systems::planarMaterialContactSharesSupport(*high,end,layout,mesh,comm);
            const auto both=systems::planarMaterialContactSharesSupport(*total,end,layout,mesh,comm,nullptr,&wet);
            const auto gate=both&&total->coversMaterialEvent(*requested)&&wet.intersectsEachMaterialSpan(*requested);
            interfaces::PlanarMaterialContact wet_lower;
            ASSERT_TRUE(systems::planarMaterialContactSharesSupport(*low,end,layout,mesh,comm,nullptr,&wet_lower));
            EXPECT_TRUE(wet_lower.intersectsEachMaterialSpan(*requested_lo));
            EXPECT_FALSE(wet_lower.intersectsEachMaterialSpan(*requested_hi));
            EXPECT_FALSE(wet_lower.intersectsEachMaterialSpan(*requested));
            EXPECT_TRUE(ok_lo);
            EXPECT_FALSE(ok_hi);
            EXPECT_FALSE(both);
            EXPECT_FALSE(gate);
        }
    }
}

TEST(PlanarMaterialCutMPI, ExactWetContactHasOppositeTracesAcrossTwoZeroHaloOwners)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size()!=2) GTEST_SKIP();
    for (bool reverse : {false,true}) {
        const auto mesh=twoTriangles(reverse,0);
        assembly::MeshAccess access(*mesh);
        std::vector<PlanarMaterialTriangle> owned;
        access.forEachOwnedCell([&](GlobalIndex cell) {
            std::vector<Point> nodes;
            access.getCellCoordinates(cell,nodes);
            const bool lower=std::find(nodes.begin(),nodes.end(),Point{0,0,0})!=nodes.end();
            const Point a{.375,.625,0}, b{.625,.375,0};
            PlanarMaterialTriangle t;
            t.source_parent_global_id=access.getCellGlobalId(cell);
            t.source_region=lower ? 11 : 21;
            t.interface_edges={t.source_region,t.source_region+1,t.source_region+2};
            t.departure=lower ? PlanarTriangleCoordinates{b,a,Point{.375,.375,0}}
                              : PlanarTriangleCoordinates{a,b,Point{.625,.625,0}};
            const Real speed=lower ? .03125 : -.03125;
            for (unsigned j=0; j<3; ++j) {
                auto& x=t.departure[j];
                x[0]-=speed; x[1]-=speed;
                t.source_coordinates[j]=lower ? x : Point{x[0]+x[1]-1,1-x[0],0};
            }
            t.arrival=t.departure;
            PlanarTriangleCoordinates velocity;
            velocity.fill({speed,speed,0});
            owned.push_back(t.withLinearRateInTime(1,velocity,velocity));
        });
        const auto event=systems::firstDistributedPlanarMaterialContact(owned,0,0,1,comm);
        ASSERT_TRUE(event && event->positive_span && event->at_leg_end);
        const auto cut=systems::buildDistributedPlanarMaterialCut(materialRequest(),access,owned,comm);
        const auto layout=dofs::buildPlanarMaterialP1Layout(cut,access,comm);
        EXPECT_TRUE(systems::planarMaterialContactSharesSupport(*event,cut,layout,access,comm));
    }
}

TEST(PlanarMaterialCutMPI, SnapshotCertifiesTheSameSubUlpSliverOnItsOwnerAndHalo)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP();
    const double delta = std::ldexp(1., -55);
    for (bool reverse : {false, true}) {
        for (int halo : {0, 1}) {
            const auto mesh = twoTriangles(reverse, halo);
            assembly::MeshAccess access(*mesh);
            std::vector<PlanarMaterialTriangle> owned;
            access.forEachOwnedCell([&](GlobalIndex cell) {
                std::vector<Point> x;
                access.getCellCoordinates(cell, x);
                if (std::find(x.begin(), x.end(), Point{0,0,0}) == x.end()) return;
                auto& t = owned.emplace_back();
                t.source_parent_global_id = access.getCellGlobalId(cell);
                t.source_region = 11;
                t.source_coordinates = t.arrival = t.departure = {{{0.,0.,0.}, {1.,0.,0.}, {0.,1.,0.}}};
                t.interface_edges = {11,12,13};
            });
            auto req = materialRequest();
            const auto full = systems::buildDistributedPlanarMaterialCut(req, access, owned, comm);
            const auto images = full.mapP1Displacement(access, [=](const auto&) {
                return PlanarTriangleCoordinates{{{0.,0.,0.}, {0.,0.,0.}, {0.,-delta,0.}}};
            });
            ++req.source.value_revision;
            const auto cut = systems::buildDistributedPlanarMaterialCut(req, access, images, comm);
            const auto snapshot = buildLevelSetGeometrySnapshot(cut.domain, {}, {}, access, {}, cut.evaluator,
                req.generated_domain_id, systems::ownershipCollective(comm));
            std::size_t visible = 0, owned_slivers = 0;
            for (const auto& r : snapshot->rules()) {
                if (r.reference_rule.kind != geometry::CutQuadratureKind::Volume ||
                    r.reference_rule.side != geometry::CutIntegrationSide::Positive ||
                    r.reference_rule.full_cell_equivalent) continue;
                ++visible;
                if (r.locally_owned) ++owned_slivers;
                EXPECT_TRUE(r.moment_certificate.phase_sign_certified);
                EXPECT_DOUBLE_EQ(r.reference_rule.measure, delta / 2);
                for (const auto& moment : r.moment_certificate.moments)
                    if (moment.exponents == std::array{1, 0, 0}) {
                        EXPECT_NEAR(moment.value / r.reference_rule.measure, 1./3, 2.e-14);
                    }
            }
            EXPECT_EQ(systems::collectiveSumSize(visible, comm), halo ? 2u : 1u);
            EXPECT_EQ(systems::collectiveSumSize(owned_slivers, comm), 1u);
        }
    }
}

TEST(PlanarMaterialCutMPI, GeometryRefreshRetainsTheFrozenTrajectoryOnGhostParents)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "one owned and one ghost triangle per rank";
    const auto mesh = twoTriangles(false, 1);
    systems::FESystem system(mesh);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    (void)system.addField(systems::FieldSpec{.name = "phi", .space = space});
    auto geometry = level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi", .domain_id = "material"});
    (void)geometry.side(forms::CutVolumeSide::Negative);
    (void)geometry.side(forms::CutVolumeSide::Positive);
    system.setup();
    auto request = geometry.request();
    request.generated_cut_ghost_layers = 0;
    std::unique_ptr<LevelSetGeometrySnapshotCache> cache;
    std::map<std::string, std::unique_ptr<LevelSetGeometrySnapshotReuseCache>> reuse;
    level_set::LevelSetGeometryService service({.fe_system = &system, .primary_mesh = mesh.get(),
        .level_set_geometry_snapshot_cache = cache, .level_set_geometry_snapshot_reuse_caches = reuse,
        .generated_cut_needs_every_ghost_layer = [](const auto&) { return false; }}, {request});
    const std::vector<Real> values(system.dofHandler().getNumDofs(), -1.);
    systems::SystemStateView state;
    state.u = values;
    (void)service.refreshCached(state, "seed");
    const auto seed = service.captureMaterialSource("material");
    const auto stage = service.stageMaterialDisplacement(*seed, [](const auto&) {
        return PlanarTriangleCoordinates{};
    });
    (void)service.refreshCached(state, "carried");

    const auto& context = system.cutIntegrationContext();
    const auto snapshot = context->levelSetGeometrySnapshots().at(0);
    EXPECT_EQ(stage->trajectoryQuadrature(.1, .1).size(), 1u);
    EXPECT_EQ(stage->trajectoryQuadrature(.1, .1, PlanarMaterialTrajectoryScope::LocallyVisible).size(), 2u);
    EXPECT_TRUE(stage->matchesTrajectoryDomain(snapshot->interfaceDomain()));
    EXPECT_NO_THROW((void)context->withPlanarMaterialTrajectory(*stage, .1, .1));
    EXPECT_NEAR(systems::collectiveSumDouble(snapshot->ledger().owned_unpruned_negative_physical_volume, comm),
                1., 1.e-14);
}

TEST(PlanarMaterialCutMPI, ContinuedStageTransfersItsOwnChartAfterCrossingOwnersWithoutAHalo)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    for (bool reverse : {false, true}) {
        const auto mesh = twoTriangles(reverse, 0);
        assembly::MeshAccess access(*mesh);
        std::vector<PlanarMaterialTriangle> owned;
        access.forEachOwnedCell([&](GlobalIndex cell) {
            std::vector<Point> x;
            access.getCellCoordinates(cell, x);
            if (std::find(x.begin(), x.end(), Point{0, 0, 0}) == x.end()) return;
            auto& t = owned.emplace_back();
            t.source_parent_global_id = access.getCellGlobalId(cell);
            t.source_region = 11;
            t.source_coordinates = t.departure = {{{.3125,.3125,0}, {.375,.3125,0}, {.3125,.375,0}}};
            t.arrival = t.departure;
            for (auto& point : t.arrival) {
                point[0] += .25;
                point[1] += .1875;
            }
            t.interface_edges = {91,92,93};
        });
        auto req = materialRequest();
        const auto stage = systems::buildDistributedPlanarMaterialCut(req, access, owned, comm);
        auto images = stage.continueTrajectory(access, .125, .25);
        EXPECT_EQ(images.empty(), !owned.empty());
        for (const auto& t : images) {
            EXPECT_EQ(t.source_region, stage.overlaps.at(0).target_region);
            EXPECT_EQ(t.source_parent_global_id, access.getCellGlobalId(stage.overlaps.at(0).target_parent));
            for (int j = 0; j < 3; ++j) {
                EXPECT_DOUBLE_EQ(t.arrival[j][0], t.departure[j][0] + .25);
                EXPECT_DOUBLE_EQ(t.arrival[j][1], t.departure[j][1] + .1875);
            }
        }
        ++req.source.value_revision;
        const auto end = systems::buildDistributedPlanarMaterialCut(req, access, images, comm);
        double local[3]{};
        for (const auto& rule : end.trajectoryQuadrature(.125, .125)) {
            for (const auto& q : rule.points) {
                local[0] += q.new_weight;
                local[1] += q.new_weight * q.new_position[0];
                local[2] += q.new_weight * q.new_position[1];
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, local, 3, MPI_DOUBLE, MPI_SUM, comm.native());
        EXPECT_NEAR(local[0], .0625*.0625/2, 1.e-15);
        EXPECT_NEAR(local[1] / local[0], 1./3 + .5, 1.e-14);
        EXPECT_NEAR(local[2] / local[0], 1./3 + .375, 1.e-14);
    }
}

TEST(PlanarMaterialCutMPI, TransportsStageRateIndependentlyOfItsSecantAcrossZeroHaloOwners)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    for (const bool reverse : {false, true}) {
        const auto mesh = twoTriangles(reverse, 0);
        assembly::MeshAccess access(*mesh);
        std::uint64_t previous_digest{};
        for (const double acceleration : {0., .5}) {
            std::vector<PlanarMaterialTriangle> owned;
            access.forEachOwnedCell([&](GlobalIndex cell) {
                std::vector<Point> x;
                access.getCellCoordinates(cell, x);
                if (std::find(x.begin(), x.end(), Point{0, 0, 0}) == x.end()) return;
                PlanarMaterialTriangle source;
                source.source_parent_global_id = access.getCellGlobalId(cell);
                source.source_region = 17;
                source.source_coordinates = source.departure = source.arrival =
                    {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}};
                source.interface_edges = {33, 34, 35};
                PlanarTriangleCoordinates u0{}, us{};
                u0.fill({.5 - acceleration, .5, 0.});
                us.fill({.5 + acceleration, .5, 0.});
                owned.push_back(source.withLinearRateInTime(1., u0, us));
            });
            const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, owned, comm);
            if (acceleration != 0.) {
                EXPECT_NE(cut.trajectorySourceDigest(), previous_digest);
            }
            previous_digest = cut.trajectorySourceDigest();
            const auto mismatch = cut.maximumP1TrajectoryRateMismatch(1., [](const auto&) {
                PlanarTriangleCoordinates secant{};
                secant.fill({.5, .5, 0.});
                return secant;
            });
            EXPECT_DOUBLE_EQ(systems::collectiveMaxDouble(mismatch, comm), acceleration);
            for (const auto& rule : cut.trajectoryQuadrature(1., 1.)) {
                EXPECT_TRUE(owned.empty());
                for (const auto& q : rule.points) EXPECT_DOUBLE_EQ(q.velocity[0], .5 + acceleration);
            }
        }
    }
}

TEST(PlanarMaterialCutMPI, MovesOwnedMaterialAcrossBothOrientationsOfAPartition)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    std::set<int> departure_owners;
    for (const bool reverse : {false, true}) {
        const auto mesh = twoTriangles(reverse);
        assembly::MeshAccess access(*mesh);
        GlobalIndex departure = -1, arrival = -1;
        int departure_owner = -1, arrival_owner = -1;
        access.forEachCell([&](GlobalIndex cell) {
            std::vector<Point> nodes;
            access.getCellCoordinates(cell, nodes);
            const bool first = std::find(nodes.begin(), nodes.end(), Point{0, 0, 0}) != nodes.end();
            (first ? departure : arrival) = access.getCellGlobalId(cell);
            (first ? departure_owner : arrival_owner) = access.getCellOwnerRank(cell);
        });
        ASSERT_NE(departure_owner, arrival_owner);
        departure_owners.insert(departure_owner);
        std::vector<PlanarMaterialTriangle> input;
        if (comm.rank() == departure_owner) {
            auto& t = input.emplace_back();
            t.source_parent_global_id = departure;
            t.source_region = 177;
            t.source_coordinates = t.departure =
                t.arrival = {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}};
            t.interface_edges = {33, 34, 35};
            for (auto& x : t.arrival) {
                x[0] += .5;
                x[1] += .5;
            }
        }
        const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm);
        EXPECT_EQ(cut.domain.fragments().size(), 3u); // owner and its halo see the same boundary
        EXPECT_EQ(cut.overlaps.size(), comm.rank() == arrival_owner ? 1u : 0u);
        Real area = 0, first_moment = 0;
        for (const auto& p : cut.overlaps) {
            EXPECT_EQ(access.getCellGlobalId(p.target_parent), arrival);
            EXPECT_EQ(p.source_parent_global_id, departure);
            EXPECT_EQ(p.source_region, 177u);
            area += p.source_measure;
            for (const auto& xi : p.source_coordinates)
                first_moment += p.source_measure * (xi[0] + .5) / 3;
        }
        EXPECT_NEAR(systems::collectiveSumDouble(area, comm), .03125, 1e-14);
        EXPECT_NEAR(systems::collectiveSumDouble(first_moment, comm), .03125 * (.5 + 5. / 24), 1e-14);
        const auto returned = cut.mapVertices(access, [](const auto&, const Point&, Point x) {
            x[0] -= .5;
            x[1] -= .5;
            return x;
        });
        const auto back =
            systems::buildDistributedPlanarMaterialCut(materialRequest(), access, returned, comm);
        EXPECT_EQ(back.overlaps.size(), comm.rank() == departure_owner ? 1u : 0u);
        for (const auto& p : back.overlaps) {
            EXPECT_EQ(p.source_parent_global_id, arrival);
            EXPECT_EQ(access.getCellGlobalId(p.target_parent), departure);
            EXPECT_NEAR(p.source_measure, .03125, 1e-14);
        }
    }
    EXPECT_EQ(departure_owners, (std::set<int>{0, 1}));
}

TEST(PlanarMaterialCutMPI, RejectsMixedRetryChartsOnTheWetAndEmptyOwners)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    // Disjoint rank bounds: the empty owner has neither a source packet nor
    // a ghost of the wet parent from which to reconstruct a local signature.
    const auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    mesh->build_from_arrays_global_and_partition(2, {0, 0, 1, 0, 0, 1, 3, 0, 4, 0, 3, 1},
        {0, 3, 6}, {0, 1, 2, 3, 4, 5}, {tri, tri}, svmp::PartitionHint::Cells, 0,
        {{"partition_method", "block"}});
    systems::FESystem system(mesh);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    system.addField({.name = "u", .space = space});
    system.setup();
    const auto& access = system.meshAccess();
    ASSERT_FALSE(systems::collectiveAnyTrue(access.numCells() != 1, comm));
    const bool wet = access.getCellGlobalId(0) == 0;
    auto req = materialRequest();
    req.mesh_geometry_revision = access.geometryRevision();
    req.mesh_topology_revision = access.topologyRevision();
    req.ownership_revision = access.ownershipRevision();
    const auto candidate = [&](Real displacement) {
        std::vector<PlanarMaterialTriangle> sources;
        if (wet) {
            auto& t = sources.emplace_back();
            t.source_parent_global_id = 0;
            t.source_region = 7;
            t.arrival = {{{.25, .125, 0}, {.5, .125, 0}, {.25, .375, 0}}};
            t.departure = t.arrival;
            for (auto& x : t.departure)
                x[0] -= displacement;
            t.source_coordinates = t.departure;
            t.interface_edges = {1, 2, 3};
        }
        const auto cut = systems::buildDistributedPlanarMaterialCut(req, access, sources, comm);
        EXPECT_EQ(cut.overlaps.size(), wet ? 1u : 0u);
        assembly::CutIntegrationContext frozen;
        frozen.addLevelSetGeometrySnapshot(buildLevelSetGeometrySnapshot(cut.domain, {}, {}, access, {},
            cut.evaluator, req.generated_domain_id, systems::ownershipCollective(comm)));
        const auto retained = cut;
        return frozen.withPlanarMaterialTrajectory(retained, .5, .5);
    };

    const auto accepted = candidate(.0625);
    const auto retried = candidate(.125);
    ASSERT_FALSE(systems::collectiveAnyTrue(
        accepted->levelSetGeometrySnapshotRevisionForMarker(req.interface_marker) !=
        retried->levelSetGeometrySnapshotRevisionForMarker(req.interface_marker), comm));
    // Reconstructing the same original source on a separate attempt is a
    // legal publication, including when the dry rank supplies that copy.
    const auto reconstructed = candidate(.0625);
    system.setCutIntegrationContext(wet ? accepted : reconstructed);
    system.setCutIntegrationContext(accepted);
    std::vector<Real> zeros(static_cast<std::size_t>(system.dofHandler().getNumDofs()));
    systems::SystemStateView state;
    state.u = zeros;
    const auto form = forms::FormExpr::meshVelocity().component(0).dCutVolume(
        req.interface_marker, forms::CutVolumeSide::Negative);
    const auto integral = [&] {
        return systems::evaluateFunctionalForms(system, {&form, 1}, state, comm).front().value;
    };
    EXPECT_NEAR(integral(), 1. / 256, 1e-14);
    for (bool retry_on_wet : {true, false}) {
        EXPECT_THROW(system.setCutIntegrationContext(wet == retry_on_wet ? retried : accepted),
                     std::exception);
        EXPECT_EQ(system.cutIntegrationContext(), accepted.get());
        EXPECT_NEAR(integral(), 1. / 256, 1e-14);
    }
    system.setCutIntegrationContext(retried);
    EXPECT_NEAR(integral(), 1. / 128, 1e-14);
}

TEST(PlanarMaterialCutMPI, EvaluatesMigratingAffineTrajectoryWithoutSourceHalo)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    const auto mesh = twoTriangles(false, 0, 2.);
    assembly::MeshAccess access(*mesh);
    std::vector<PlanarMaterialTriangle> images;
    ASSERT_FALSE(systems::collectiveAnyTrue(access.numCells() != 1, comm));
    const auto gid = access.getCellGlobalId(0);
    if (gid == 0) {
        auto& t = images.emplace_back();
        t.source_parent_global_id = 0;
        t.source_region = 7;
        t.source_coordinates = t.departure = {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}};
        t.interface_edges = {1, 2, 3};
        for (std::size_t j = 0; j < 3; ++j) {
            t.departure[j][0] *= 2;
            const auto& x = t.departure[j];
            t.arrival[j] = {1. + x[0] + .5 * x[1], .625 + .5 * x[1], 0};
        }
    }
    const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, images, comm);
    const auto rules = cut.trajectoryQuadrature(.25, .25);
    EXPECT_EQ(rules.size(), gid == 1 ? 1u : 0u);
    Real old_area = 0, new_area = 0;
    for (const auto& [rule, points] : rules) {
        EXPECT_EQ(rule.provenance.parent_entity_global_id, 1);
        EXPECT_EQ(rule.points.size(), points.size());
        for (std::size_t q = 0; q < std::min(points.size(), rule.points.size()); ++q) {
            const auto& p = points[q];
            EXPECT_NEAR(p.new_weight, 2 * rule.points[q].weight, 1e-14);
            EXPECT_EQ(p.source_parent_global_id, 0);
            EXPECT_EQ(p.source_region, 7u);
            EXPECT_EQ(p.old_position[0], 2 * p.source_coordinate[0]);
            EXPECT_EQ(p.old_position[1], p.source_coordinate[1]);
            EXPECT_NEAR(p.new_position[0], 1. + p.old_position[0] + .5 * p.old_position[1], 1e-14);
            EXPECT_NEAR(p.new_position[1], .625 + .5 * p.old_position[1], 1e-14);
            EXPECT_NEAR(p.velocity_gradient[0][1], 4., 1e-14);
            EXPECT_NEAR(p.velocity_gradient[1][1], -4., 1e-14);
            EXPECT_NEAR(p.jacobian, .5, 1e-14);
            old_area += p.old_weight;
            new_area += p.new_weight;
        }
    }
    EXPECT_NEAR(systems::collectiveSumDouble(old_area, comm), .0625, 1e-14);
    EXPECT_NEAR(systems::collectiveSumDouble(new_area, comm), .03125, 1e-14);
}

void checkGhostTrajectory(bool reversed)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<svmp::MeshBase>();
    auto nodes = comm.rank() == 0 ? std::vector<svmp::index_t>{0, 1, 2, 3, 2, 1}
                                  : std::vector<svmp::index_t>{1, 2, 0, 1, 3, 2};
    if (reversed) {
        const std::size_t ghost = comm.rank() == 0 ? 3u : 0u;
        std::swap(nodes[ghost + 1], nodes[ghost + 2]);
    }
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, nodes, {tri, tri});
    base->finalize();
    svmp::Mesh mesh(std::move(base), svmp::MeshComm(MPI_COMM_WORLD));
    mesh.set_vertex_gids({0, 1, 2, 3});
    mesh.set_cell_gids({0, 1});
    for (int i = 0; i < 2; ++i)
        mesh.set_ownership(i, svmp::EntityKind::Volume,
                           i == comm.rank() ? svmp::Ownership::Owned : svmp::Ownership::Ghost, i);
    assembly::MeshAccess access(mesh);
    std::vector<PlanarMaterialTriangle> input;
    if (comm.rank() == 0) {
        const Point a{}, b{1, 0, 0}, c{0, 1, 0}, old_m{.25, .75, 0}, m{.5, .5, 0};
        const auto add = [&](std::uint64_t id, PlanarTriangleCoordinates old, PlanarTriangleCoordinates now) {
            auto& t = input.emplace_back();
            t.source_region = id;
            t.source_parent_global_id = 0;
            t.source_coordinates = t.departure = old;
            t.arrival = now;
            t.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
        };
        add(11, {a, b, old_m}, {a, b, m});
        add(12, {a, old_m, c}, {a, m, c});
    }
    const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm);
    const auto owned = cut.trajectoryQuadrature(.5, .5);
    EXPECT_EQ(owned.size(), comm.rank() == 0 ? 1u : 0u);
    EXPECT_EQ(cut.overlaps.size(), comm.rank() == 0 ? 2u : 0u);
    const auto visible = cut.trajectoryQuadrature(.5, .5, PlanarMaterialTrajectoryScope::LocallyVisible);
    ASSERT_FALSE(systems::collectiveAnyTrue(visible.size() != 1u, comm))
        << "rank " << comm.rank() << " saw " << visible.size() << " visible rules";
    const auto& [rule, points] = visible.front();
    EXPECT_EQ(rule.provenance.owner_rank, 0);
    std::vector<Point> corners;
    access.getCellCoordinates(rule.provenance.parent_entity, corners);
    ASSERT_FALSE(systems::collectiveAnyTrue(corners.size() != 3u, comm))
        << "rank " << comm.rank() << " saw " << corners.size() << " parent corners";
    ASSERT_FALSE(systems::collectiveAnyTrue(rule.points.size() != points.size(), comm));
    Real area = 0, integrated_gradient = 0;
    for (std::size_t q = 0; q < points.size(); ++q) {
        const auto& xi = rule.points[q].parent_coordinate;
        const auto& p = points[q];
        for (std::size_t d = 0; d < 2; ++d) {
            const Real physical = corners[0][d] + xi[0] * (corners[1][d] - corners[0][d]) +
                                                  xi[1] * (corners[2][d] - corners[0][d]);
            EXPECT_NEAR(physical, p.new_position[d], 2e-14);
        }
        const bool lower = p.new_position[0] > p.new_position[1];
        EXPECT_EQ(p.source_region, lower ? 11u : 12u);
        EXPECT_EQ(p.old_position, p.source_coordinate); // still in source owner's chart
        EXPECT_NEAR(p.velocity_gradient[0][0], lower ? 0. : 1., 1e-14);
        EXPECT_NEAR(p.velocity_gradient[0][1], lower ? 1. : 0., 1e-14);
        area += p.new_weight;
        integrated_gradient += p.new_weight * p.velocity_gradient[0][0];
    }
    EXPECT_NEAR(area, .5, 1e-14);
    EXPECT_NEAR(integrated_gradient, .25, 1e-14);

    // Clipping across two cell edges gives a quadrilateral. Cyclic parent
    // order must not change the diagonal used by nonlinear owner-row assembly.
    input.clear();
    if (comm.rank() == 0) {
        auto& t = input.emplace_back();
        t.source_region = 13;
        t.source_parent_global_id = 0;
        t.source_coordinates = t.departure = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
        t.arrival = {{{-.25, .75, 0}, {1.75, -.5, 0}, {.5, 1.75, 0}}};
        t.interface_edges = {1, 2, 3};
    }
    const auto clipped = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm);
    std::vector<std::array<Real, 3>> physical_points;
    for (const auto& region : clipped.trajectoryQuadrature(.5, .5, PlanarMaterialTrajectoryScope::LocallyVisible)) {
        if (region.receiving_rule.provenance.parent_entity_global_id != 0)
            continue;
        for (const auto& p : region.points)
            physical_points.push_back({p.new_position[0], p.new_position[1], p.new_weight});
    }
    EXPECT_EQ(physical_points.size(), 6u);
    std::sort(physical_points.begin(), physical_points.end());
    std::vector<std::uint64_t> words;
    for (const auto& sample : physical_points)
        for (const Real component : sample)
            words.push_back(std::bit_cast<std::uint64_t>(component));
    EXPECT_TRUE(systems::collectiveCanonicalWordsAgree(words, comm, "physical overlap quadrature"));
}

TEST(PlanarMaterialCutMPI, LocallyVisibleTrajectoryUsesTheGhostsOwnCyclicParentChart)
{
    checkGhostTrajectory(false);
}

TEST(PlanarMaterialCutMPI, LocallyVisibleTrajectoryUsesTheGhostsOwnReversedParentChart)
{
    checkGhostTrajectory(true);
}

TEST(PlanarMaterialCutMPI, AllRanksRejectAnInvalidOrDuplicatedOutgoingMap)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    const auto mesh = twoTriangles(false);
    assembly::MeshAccess access(*mesh);
    std::vector<PlanarMaterialTriangle> input;
    if (comm.rank() == 0) {
        auto& tri = input.emplace_back();
        access.forEachOwnedCell(
            [&](GlobalIndex cell) { tri.source_parent_global_id = access.getCellGlobalId(cell); });
        tri.source_region = 2;
        tri.departure = tri.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
        tri.arrival = {{{3, 0, 0}, {3, 1, 0}, {4, 0, 0}}}; // folded, beyond every destination
    }
    EXPECT_THROW((void)systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm),
                 std::exception);
    if (!input.empty()) {
        std::swap(input[0].arrival[1], input[0].arrival[2]);
        input.push_back(input[0]);
    }
    EXPECT_THROW((void)systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm),
                 std::exception);
}

TEST(PlanarMaterialCutMPI, RetainsNonDyadicSharedFaceCoordinatesWhenRetracingAcrossRanks)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two parent owners";
    const auto mesh = twoTriangles(false);
    assembly::MeshAccess access(*mesh);
    std::vector<PlanarMaterialTriangle> input;
    if (comm.rank() == 0) {
        auto& t = input.emplace_back();
        access.forEachOwnedCell(
            [&](GlobalIndex cell) { t.source_parent_global_id = access.getCellGlobalId(cell); });
        t.source_region = 31;
        t.source_coordinates = t.departure = {{{.15, .12, 0}, {.45, .15, 0}, {.21, .34, 0}}};
        t.arrival = t.departure;
        for (auto& x : t.arrival)
            x[0] += .5;
        t.interface_edges = {7, 8, 9};
    }
    const auto first = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, input, comm);
    const auto moved = first.mapVertices(access, [](const auto&, const Point&, Point x) {
        x[1] += .013;
        return x;
    });
    const auto have_chart =
        std::any_of(moved.begin(), moved.end(), [](const auto& t) { return !t.source_chart_words.empty(); });
    EXPECT_TRUE(systems::collectiveAnyTrue(have_chart, comm));
    const auto second = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, moved, comm);
    Real area = 0;
    for (const auto& piece : second.overlaps)
        area += piece.source_measure;
    EXPECT_NEAR(systems::collectiveSumDouble(area, comm), .5 * (.30 * .22 - .03 * .06), 1e-14);
    const std::set<std::uint64_t> edges(second.interface_edges.begin(), second.interface_edges.end());
    EXPECT_EQ(edges, (std::set<std::uint64_t>{7, 8, 9}));
}

TEST(PlanarMaterialCutMPI, CheckpointBindsADryParentEvenWhenMeshRevisionCountersMatch)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() > 2) GTEST_SKIP() << "two physical triangles";
    const auto original = twoTriangles(false, 0);
    const auto extended = twoTriangles(false, 0, 1, 1);
    assembly::MeshAccess mesh(*original), wrong(*extended);
    ASSERT_EQ(mesh.geometryRevision(), wrong.geometryRevision());
    ASSERT_EQ(mesh.topologyRevision(), wrong.topologyRevision());
    std::vector<PlanarMaterialTriangle> motion;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) != 0) return;
        PlanarMaterialTriangle t;
        t.source_parent_global_id = 0;
        t.source_region = 32;
        t.source_coordinates = t.departure = t.arrival = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}};
        t.interface_edges = {1, 2, 3};
        motion.push_back(t);
        t.source_simplex = 1;
        t.interface_edges = {4, 5, 6};
        for (auto& v : t.arrival) { v[0] += 1.125; v[1] += .625; }
        motion.push_back(t);
    });
    const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, motion, comm);
    const auto other = systems::buildDistributedPlanarMaterialCut(materialRequest(), wrong, motion, comm);
    const auto area = [&](const auto& c) {
        Real owned_area = 0;
        for (const auto& o : c.overlaps) owned_area += o.source_measure * o.jacobian;
        return systems::collectiveSumDouble(owned_area, comm);
    };
    EXPECT_DOUBLE_EQ(area(cut), 1. / 128);
    EXPECT_DOUBLE_EQ(area(other), 1. / 64);
    EXPECT_EQ(cut.trajectorySourceDigest(), other.trajectorySourceDigest());
    EXPECT_THROW((void)systems::packPlanarMaterialCheckpoint(cut, wrong, comm), std::exception);
    const auto packet = systems::packPlanarMaterialCheckpoint(cut, mesh, comm);
    EXPECT_THROW((void)systems::restorePlanarMaterialCheckpoint(materialRequest(), wrong, packet, comm), std::exception);
}

TEST(PlanarMaterialCutMPI, CheckpointUsesStableVertexIdsAssignedAfterTheCutWasBuilt)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() > 2) GTEST_SKIP() << "two parent cells";
    for (bool partial : {false, true}) {
        auto native = twoTriangles(false, 0);
        const assembly::MeshAccess mesh(*native);
        auto complete = native->vertex_gids();
        for (auto& id : complete) id += 100;
        auto initial = complete;
        for (auto& id : initial)
            if (!partial || id == 100 || id == 103) id = svmp::INVALID_GID;
        native->set_vertex_gids(initial);
        std::vector<PlanarMaterialTriangle> owned;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) != 0) return;
            auto& t = owned.emplace_back();
            t.source_parent_global_id = 0;
            t.source_region = 41;
            t.source_coordinates = t.departure = t.arrival = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}};
            t.interface_edges = {1, 2, 3};
        });
        const auto early = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm);
        native->set_vertex_gids(complete);
        const auto numbered = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm);
        const auto packet = systems::packPlanarMaterialCheckpoint(early, mesh, comm);
        EXPECT_EQ(packet, systems::packPlanarMaterialCheckpoint(numbered, mesh, comm));
        const auto restored = systems::restorePlanarMaterialCheckpoint(materialRequest(), mesh, packet, comm);
        Real area = 0;
        for (const auto& o : restored.overlaps) area += o.jacobian * o.source_measure;
        EXPECT_DOUBLE_EQ(systems::collectiveSumDouble(area, comm), 1. / 128);
        if (partial) {
            for (auto& id : complete) if (id == 101) id += 10;
            native->set_vertex_gids(complete);
            EXPECT_THROW((void)systems::packPlanarMaterialCheckpoint(early, mesh, comm), std::exception);
        }
    }
}

TEST(PlanarMaterialCutMPI, CheckpointPreservesWettedWallIncidenceWhenVertexNumberingIsCompleted)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two parent owners";
    for (bool replicated : {true, false}) for (bool stored_faces : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "replicated " << replicated << ", stored faces " << stored_faces);
        const bool first = comm.rank() == 0;
        const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
        auto base = std::make_shared<svmp::MeshBase>();
        if (replicated)
            base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, {0, 1, 2, 1, 3, 2}, {tri, tri});
        else if (first)
            base->build_from_arrays(2, {0, 0, 1, 0, 0, 1}, {0, 3}, {0, 1, 2}, {tri});
        else
            base->build_from_arrays(2, {1, 0, 1, 1, 0, 1}, {0, 3}, {0, 1, 2}, {tri});
        if (stored_faces) base->finalize();
        else base->finalize({.codim1_storage = svmp::MeshCodim1StorageMode::None, .edge_storage = false});
        const auto native = std::make_shared<svmp::Mesh>(std::move(base), svmp::MeshComm(MPI_COMM_WORLD));
        if (replicated) {
            native->set_cell_gids({0, 1});
            for (int i = 0; i < 2; ++i)
                native->set_ownership(i, svmp::EntityKind::Volume,
                                      i == comm.rank() ? svmp::Ownership::Owned : svmp::Ownership::Ghost, i);
        } else {
            native->set_cell_gids({comm.rank()});
            native->set_ownership(0, svmp::EntityKind::Volume, svmp::Ownership::Owned, comm.rank());
        }
        native->set_vertex_gids({});
        const assembly::MeshAccess mesh(*native);
        std::vector<PlanarMaterialTriangle> owned;
        if (first) {
            auto& t = owned.emplace_back();
            t.source_parent_global_id = 0;
            t.source_region = 31;
            t.source_coordinates = t.departure = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}};
            t.arrival = {{{-1, -1, 0}, {1.5, -1, 0}, {-1, 1.5, 0}}};
            t.interface_edges = {3, 4, 5};
        }
        const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm);
        if (replicated) native->set_vertex_gids({101, 102, 103, 104});
        else if (first) native->set_vertex_gids({101, 102, 103});
        else native->set_vertex_gids({102, 104, 103});
        const auto packet = systems::packPlanarMaterialCheckpoint(cut, mesh, comm);
        const auto restored = systems::restorePlanarMaterialCheckpoint(materialRequest(), mesh, packet, comm);
        const auto fresh = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm);
        EXPECT_EQ(packet, systems::packPlanarMaterialCheckpoint(fresh, mesh, comm));
        for (const auto* geometry : {&cut, &restored, &fresh}) {
            Real area = 0;
            for (const auto& overlap : geometry->overlaps) area += overlap.source_measure * overlap.jacobian;
            EXPECT_DOUBLE_EQ(systems::collectiveSumDouble(area, comm), 1. / 8);
        }
        dofs::DofHandler field;
        field.distributeDofs(*native, spaces::H1Space(ElementType::Triangle3, 1));
        field.finalize();
        const auto initial = level_set::derivePlanarMaterialSignedDistance(cut, mesh, field);
        const auto resumed = level_set::derivePlanarMaterialSignedDistance(restored, mesh, field);
        EXPECT_EQ(initial.open_ends, 2u);
        EXPECT_EQ(resumed.open_ends, initial.open_ends);
        EXPECT_EQ(resumed.coefficients, initial.coefficients);
        if (!replicated) {
            // The same two geometric edges can instead be opposing walls
            // with distinct vertex IDs. Their coordinates cannot prove a seam.
            native->set_vertex_gids({});
            if (first) owned.front().arrival = {{{-1, -1, 0}, {4, -1, 0}, {-1, 4, 0}}};
            const auto ambiguous = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm);
            if (first) native->set_vertex_gids({101, 102, 103});
            else native->set_vertex_gids({105, 104, 106});
            EXPECT_THROW((void)systems::packPlanarMaterialCheckpoint(ambiguous, mesh, comm), std::exception);
            const auto resolved = systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm);
            EXPECT_NO_THROW((void)systems::packPlanarMaterialCheckpoint(resolved, mesh, comm));
        }
    }
}

TEST(PlanarMaterialCutMPI, CanonicalExchangePreservesAnAppendedAssignedFace)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two owners of disjoint triangles";
    const auto rank = comm.rank();
    const Real offset = 2 * rank;
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, {offset, 0, offset + 1, 0, offset, 1, 8, 0, 9, 0}, {0, 3}, {0, 1, 2}, {tri});
    base->finalize();
    base->add_boundary_face(0, {3, 4});  // A supplied shared edge beside the generated triangle sides.
    svmp::Mesh native(base, svmp::MeshComm(MPI_COMM_WORLD));
    native.set_vertex_gids({10 * rank, 10 * rank + 1, 10 * rank + 2, 40, 41});
    native.set_cell_gids({rank});
    const assembly::MeshAccess mesh(native);
    for (int f = 0; f < 3; ++f) EXPECT_FALSE(mesh.assignedFaceGlobalId(f));
    EXPECT_EQ(mesh.assignedFaceGlobalId(3), 0);
    native.build_exchange_patterns();
    for (int f = 0; f < 3; ++f) {
        EXPECT_EQ(mesh.assignedFaceGlobalId(f), native.face_gids()[f]);
        EXPECT_EQ(native.owner_rank_face(f), rank);
    }
    EXPECT_EQ(mesh.assignedFaceGlobalId(3), 0);
    EXPECT_EQ(native.owner_rank_face(3), 0);
}

TEST(PlanarMaterialCutMPI, UsesAvailableEdgeIdentitiesBeforeVertexNumberingIsComplete)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two zero-halo parent owners";
    const bool first = comm.rank() == 0;
    enum class Faces { None, Shared, Distinct, LocalOrdinals, AssignedIota, PartialShared };
    enum class Outcome { Capture, RejectCapture, RejectCut };
    struct Case {
        Faces faces;
        int known_endpoints;
        bool joined;
        Outcome outcome;
        Real wet_area = 1;
        bool shared_tip = false;
        Faces second_faces = faces;
        bool build_exchange = false;
        int fully_numbered_rank = -1;
    };
    for (const Case test : {
             Case{Faces::Shared, 0, true, Outcome::Capture},
             Case{Faces::Distinct, 0, false, Outcome::Capture},
             Case{Faces::None, 2, true, Outcome::Capture},
             Case{Faces::None, 1, false, Outcome::Capture, .5},
             Case{Faces::None, 2, false, Outcome::Capture},
             Case{Faces::None, 1, false, Outcome::RejectCapture, 1, true},
             Case{Faces::None, 0, false, Outcome::RejectCapture},
             Case{Faces::None, 0, false, Outcome::Capture, 0},
             Case{Faces::None, 0, true, Outcome::Capture},
             Case{Faces::LocalOrdinals, 0, true, Outcome::Capture},
             Case{Faces::LocalOrdinals, 0, false, Outcome::RejectCapture},
             Case{Faces::PartialShared, 0, true, Outcome::Capture},
             Case{Faces::AssignedIota, 0, true, Outcome::RejectCut},
             // Rank 0 has generated ordinals. Rank 1 has either supplied or canonical face IDs.
             Case{Faces::LocalOrdinals, 2, true, Outcome::Capture, 1, false, Faces::Distinct},
             Case{Faces::LocalOrdinals, 2, true, Outcome::Capture, 1. / 128, false, Faces::Distinct},
             Case{Faces::LocalOrdinals, 2, true, Outcome::Capture, 1, false, Faces::LocalOrdinals, true, 1},
             Case{Faces::LocalOrdinals, 2, true, Outcome::Capture, 1. / 128, false, Faces::LocalOrdinals, true, 1},
             // An explicitly supplied iota survives exchange, even with fully numbered vertices.
             Case{Faces::AssignedIota, 2, true, Outcome::RejectCut, 1, false, Faces::Distinct, true, 0},
             Case{Faces::LocalOrdinals, 2, true, Outcome::Capture, 1, false, Faces::AssignedIota, true},
             Case{Faces::Shared, 1, false, Outcome::RejectCut},
             Case{Faces::Distinct, 2, true, Outcome::RejectCut}}) {
        const Faces local_faces = first ? test.faces : test.second_faces;
        SCOPED_TRACE(::testing::Message() << "faces " << int(local_faces) << ", known "
                                          << test.known_endpoints << ", joined " << test.joined << ", area " << test.wet_area);
        const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
        auto base = std::make_shared<svmp::MeshBase>();
        const std::vector<svmp::real_t> x = first ? std::vector<svmp::real_t>{0, 0, 1, 0, 0, 1}
                                                   : std::vector<svmp::real_t>{1, 0, 1, 1, 0, 1};
        const std::vector<svmp::index_t> nodes = !first && local_faces == Faces::None
            ? std::vector<svmp::index_t>{2, 1, 0} : std::vector<svmp::index_t>{0, 1, 2};
        base->build_from_arrays(2, x, {0, 3}, nodes, {tri});
        if (local_faces == Faces::None)
            base->finalize({.codim1_storage = svmp::MeshCodim1StorageMode::None, .edge_storage = false});
        else
            base->finalize();
        svmp::Mesh native(std::move(base), svmp::MeshComm(MPI_COMM_WORLD));
        native.set_cell_gids({comm.rank()});
        native.set_ownership(0, svmp::EntityKind::Volume, svmp::Ownership::Owned, comm.rank());
        const assembly::MeshAccess mesh(native);
        if (local_faces != Faces::LocalOrdinals && local_faces != Faces::None) {
            std::vector<svmp::gid_t> faces(native.n_faces());
            for (std::size_t f = 0; f < faces.size(); ++f) {
                const auto local = static_cast<GlobalIndex>(f);
                const bool diagonal = mesh.getLocalFaceIndex(local, 0) == (first ? 1 : 2);
                if (local_faces == Faces::AssignedIota) faces[f] = local;
                else if (local_faces == Faces::PartialShared) faces[f] = diagonal ? 0 : svmp::INVALID_GID;
                else if (local_faces == Faces::Shared && diagonal) faces[f] = 10;
                else faces[f] = 20 + 3 * comm.rank() + local;
            }
            native.set_face_gids(std::move(faces));
        }
        std::vector<svmp::gid_t> complete = first ? std::vector<svmp::gid_t>{101, 102, 103}
            : test.joined ? std::vector<svmp::gid_t>{102, 104, 103} : std::vector<svmp::gid_t>{105, 104, 106};
        if (test.shared_tip && !first) complete[0] = 102;
        std::vector<svmp::gid_t> initial(3, svmp::INVALID_GID);
        if (test.known_endpoints >= 1) initial[first ? 1 : 0] = complete[first ? 1 : 0];
        if (test.known_endpoints == 2) initial[2] = complete[2];
        if (comm.rank() == test.fully_numbered_rank) initial = complete;
        native.set_vertex_gids(initial);
        if (test.build_exchange) {
            const auto before = native.face_gids();
            native.build_exchange_patterns();
            const bool canonicalized = local_faces == Faces::LocalOrdinals && comm.rank() == test.fully_numbered_rank;
            EXPECT_EQ(native.face_gids() != before, canonicalized);
            for (std::size_t f = 0; f < native.n_faces(); ++f) {
                EXPECT_EQ(mesh.assignedFaceGlobalId(f).has_value(), local_faces != Faces::LocalOrdinals || canonicalized);
                EXPECT_EQ(mesh.getBoundaryFaceGlobalId(f), native.face_gids()[f]);
                // The IDs on the opposite rank are all local, or are in a disjoint namespace.
                EXPECT_EQ(native.owner_rank_face(f), comm.rank());
            }
        }

        std::vector<PlanarMaterialTriangle> owned;
        if (first) {
            auto& t = owned.emplace_back();
            t.source_parent_global_id = 0;
            t.source_region = 31;
            t.source_coordinates = t.departure = {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}};
            if (test.wet_area == 0)
                t.arrival = {{{2, 2, 0}, {3, 2, 0}, {2, 3, 0}}};
            else if (test.wet_area == 1. / 128)
                t.arrival = t.departure;
            else if (test.wet_area == .5)
                t.arrival = {{{-1, -1, 0}, {1.5, -1, 0}, {1.5, 1.5, 0}}};
            else
                t.arrival = {{{-1, -1, 0}, {4, -1, 0}, {-1, 4, 0}}};
            t.interface_edges = {3, 4, 5};
        }
        const auto build = [&] { return systems::buildDistributedPlanarMaterialCut(materialRequest(), mesh, owned, comm); };
        if (test.outcome == Outcome::RejectCut) {
            EXPECT_THROW((void)build(), std::exception);
            continue;
        }
        const auto early = build();
        native.set_vertex_gids(complete);
        if (test.outcome == Outcome::RejectCapture) {
            EXPECT_THROW((void)systems::packPlanarMaterialCheckpoint(early, mesh, comm), std::exception);
            continue;
        }
        EXPECT_NO_THROW({
            const auto packet = systems::packPlanarMaterialCheckpoint(early, mesh, comm);
            EXPECT_EQ(packet, systems::packPlanarMaterialCheckpoint(build(), mesh, comm));
            const auto restored = systems::restorePlanarMaterialCheckpoint(materialRequest(), mesh, packet, comm);
            Real area = 0;
            for (const auto& overlap : restored.overlaps) area += overlap.source_measure * overlap.jacobian;
            EXPECT_DOUBLE_EQ(systems::collectiveSumDouble(area, comm), test.wet_area);
        });
    }
}

TEST(PlanarMaterialCutMPI, RestartsExactTrajectoriesAfterRepartitionIncludingAnExteriorSource)
{
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two parent owners";
    const auto old_mesh = twoTriangles(false, 0);
    const auto new_mesh = twoTriangles(true, 0);
    // The reversed input gives the same physical parents new input indices.
    // Preserve their durable IDs while moving them to the opposite owners.
    auto ids = new_mesh->cell_gids();
    for (auto& id : ids) id = 1 - id;
    new_mesh->set_cell_gids(ids);
    assembly::MeshAccess old_access(*old_mesh), new_access(*new_mesh);
    auto req = materialRequest();
    req.source.value_revision = 27;
    std::vector<PlanarMaterialTriangle> seed;
    if (old_access.getCellGlobalId(0) == 0) {
        auto& t = seed.emplace_back();
        t.source_parent_global_id = 0;
        t.source_region = 37;
        t.source_coordinates = t.departure = {{{.15, .12, 0}, {.45, .15, 0}, {.21, .34, 0}}};
        t.arrival = t.departure;
        for (auto& x : t.arrival) x[0] += .5;
        t.interface_edges = {7, 8, 9};
    }
    const auto first = systems::buildDistributedPlanarMaterialCut(req, old_access, seed, comm);
    auto step = first.mapP1Displacement(old_access, [](const auto&) {
        return PlanarTriangleCoordinates{{{.011, .013, 0}, {.011, .013, 0}, {.011, .013, 0}}};
    });
    // Losing a source outside every receiving box must change the restart identity.
    if (!seed.empty()) {
        auto t = seed.front();
        t.source_region = 99;
        for (auto& x : t.arrival) x[0] += 3;
        step.push_back(std::move(t));
    }
    const auto during = systems::buildDistributedPlanarMaterialCut(req, old_access, step, comm);
    const auto packet = systems::packPlanarMaterialCheckpoint(during, old_access, comm);
    auto configured = materialRequest();
    const auto resumed = systems::restorePlanarMaterialCheckpoint(configured, new_access, packet, comm);
    EXPECT_EQ(resumed.domain.request().source.value_revision, 27u);
    EXPECT_EQ(resumed.trajectorySourceDigest(), during.trajectorySourceDigest());
    EXPECT_EQ(systems::packPlanarMaterialCheckpoint(resumed, new_access, comm), packet);
    const auto measure = [&](const auto& cut) {
        Real area = 0;
        for (const auto& overlap : cut.overlaps) area += overlap.source_measure * overlap.jacobian;
        return systems::collectiveSumDouble(area, comm);
    };
    EXPECT_DOUBLE_EQ(measure(resumed), measure(during));
    EXPECT_GT(measure(resumed), 0.);
    auto truncated = packet;
    if (comm.rank() == 0) truncated.pop_back();
    EXPECT_THROW((void)systems::restorePlanarMaterialCheckpoint(configured, new_access, truncated, comm),
                 std::exception);
    const auto different = twoTriangles(false, 0, 2);
    EXPECT_THROW((void)systems::restorePlanarMaterialCheckpoint(configured, assembly::MeshAccess(*different), packet, comm),
                 std::exception);
}
} // namespace
} // namespace svmp::FE::interfaces
#endif
