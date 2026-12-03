/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <map>
#if SVMP_FE_WITH_MESH
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowRefinement.h"
#include "FE/Assembly/MeshAccess.h"
#include "FE/Interfaces/detail/PlanarMaterialBalanceGeometry.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "Mesh/Mesh.h"

namespace svmp::Physics::test {
namespace {
namespace flow = formulations::navier_stokes::free_surface;
namespace I = FE::interfaces;
namespace S = FE::systems;
using Coordinates = I::PlanarTriangleCoordinates;
using Triangle = I::PlanarMaterialTriangle;
using CutBuilder = I::detail::PlanarMaterialCutBuilder;
using Words = std::vector<std::uint64_t>;

std::shared_ptr<Mesh> twoReceivers(const S::CollectiveCommunicator& comm)
{
    const CellShape tri{CellFamily::Triangle, 3, 1};
    const std::vector<double> xy{0,0, 1,0, 0,1, 1,1};
    const std::vector<offset_t> offsets{0,3,6};
    const std::vector<index_t> cells{0,1,2, 1,3,2};
#if FE_HAS_MPI
    if (comm.isParallel()) {
        auto mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
        mesh->build_from_arrays_global_and_partition(2, xy, offsets, cells, {tri,tri},
            PartitionHint::Cells, 0, {{"partition_method", "block"}});
        return mesh;
    }
#endif
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, xy, offsets, cells, {tri,tri});
    base->finalize();
    return create_mesh(base);
}

I::CutInterfaceDomainRequest request()
{
    I::CutInterfaceDomainRequest r;
    r.generated_domain_id = "stage";
    r.source = I::LevelSetInterfaceSource::fromEvaluator("stage", 1, 4);
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

// n = x+y-1 is zero on the common receiving facet. The tangential
// coordinate separates the connected three-root fan from the other region.
std::array<double,3> point(double n, double t)
{
    return {(1+n+t)/2, (1+n-t)/2, 0};
}

Triangle patch(FE::GlobalIndex parent, std::uint64_t region, FE::LocalIndex simplex, Coordinates x)
{
    Triangle t;
    t.source_parent_global_id = parent;
    t.source_region = region;
    t.source_simplex = simplex;
    t.source_coordinates = {{{0,0,0}, {1,0,0}, {0,1,0}}};
    t.departure = t.arrival = x;
    return t;
}

void checkSiblingRefit(const S::CollectiveCommunicator& comm)
{
    const auto native = twoReceivers(comm);
    FE::assembly::MeshAccess mesh(*native);
    const auto p = point(-.125, 0), q = point(.125, 0), z = point(.0625, 1./1024);
    auto a = patch(0, 71, 0, {p, q, point(.25, -.03125)});
    auto b = patch(0, 71, 1, {q, p, z});
    auto d = patch(0, 71, 2, {p, point(-.0625, .125), z});
    auto c = patch(1, 73, 0, {point(-.125, .5), point(.125, .5), point(0, .625)});
    a.interface_edges = {0, 11, 12};
    b.interface_edges = {0, 0, 13};
    d.interface_edges = {14, 15, 0};
    c.interface_edges = {16, 17, 18};
    const std::array<double,3> active_drift{.125, .125, 0};
    const std::array<double,3> dormant_drift{-.125+1./64, -.125-1./64, 0};
    // Start every root inside its accepted source parent. The predictor
    // translates it across the receiving facet before the solved correction.
    const auto predictor = [&](Triangle t, const auto& drift) {
        Coordinates u;
        u.fill(drift);
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 2; ++k) t.departure[j][k] = t.arrival[j][k] - drift[k];
            const auto& x = t.departure[j];
            t.source_coordinates[j] = t.source_parent_global_id == 0 ? x :
                std::array<double,3>{x[0]+x[1]-1, 1-x[0], 0};
            EXPECT_GE(t.source_coordinates[j][0], 0.);
            EXPECT_GE(t.source_coordinates[j][1], 0.);
            EXPECT_LE(t.source_coordinates[j][0]+t.source_coordinates[j][1], 1.);
        }
        return t.withLinearVelocityInTime(1, u, u);
    };
    std::vector<Triangle> roots;
    mesh.forEachOwnedCell([&](auto cell) {
        if (mesh.getCellGlobalId(cell) == 0) {
            for (const auto& t : {a, b, d}) roots.push_back(predictor(t, active_drift));
        } else {
            roots.push_back(predictor(c, dormant_drift));
        }
    });
    const auto build = [&](const auto& ts) { return S::buildDistributedPlanarMaterialCut(request(), mesh, ts, comm); };
    const auto frozen = build(roots);
    const auto layout = FE::dofs::buildPlanarMaterialP1Layout(frozen, mesh, comm);
    std::map<std::uint64_t, bool> dormant;
    for (const auto& o : frozen.overlaps) dormant[o.target_region] = o.source_region == 73;
    const auto velocity = [&](const auto& region) {
        Coordinates u{};
        std::vector<std::array<double,3>> vertices;
        mesh.getCellCoordinates(region.parent_cell, vertices);
        for (int j = 0; j < 3; ++j) {
            const auto f = std::max(0., vertices[j][0]+vertices[j][1]-1);
            u[j] = dormant.at(region.stable_id) ? dormant_drift :
                std::array<double,3>{active_drift[0]-f, active_drift[1]+f, 0};
        }
        return u;
    };
    Words local_field;
    for (const auto& r : frozen.domain.volumeRegions()) {
        if (r.side != FE::geometry::CutIntegrationSide::Negative) continue;
        const auto rows = layout.volumeRows(mesh.getCellGlobalId(r.parent_cell), r.stable_id);
        const auto u = velocity(r);
        for (int j = 0; j < 3; ++j)
            local_field.insert(local_field.end(), {static_cast<std::uint64_t>(rows[j]),
                std::bit_cast<std::uint64_t>(u[j][0]), std::bit_cast<std::uint64_t>(u[j][1])});
    }
    const auto gather = [&](const Words& words) { return S::collectiveGatherWords(words, comm, "stage fixture"); };
    const auto records = gather(local_field);
    std::vector<double> field(2*layout.numRows());
    for (std::size_t i = 0; i < records.size(); i += 3) {
        field.at(2*records[i]) = std::bit_cast<double>(records[i+1]);
        field.at(2*records[i]+1) = std::bit_cast<double>(records[i+2]);
    }
    const auto demand = gather(frozen.trajectoryCorrectionKnots(1, .2, velocity));
    const auto demanded_root = gather(CutBuilder::correctionFacets(frozen, Words{0,71,0}));
    const auto partial = I::refinePlanarMaterialTrajectories(roots, demand);
    const auto partial_cut = build(partial);
    EXPECT_EQ(partial_cut.trajectorySourceDigest(),
              build(I::refinePlanarMaterialTrajectories(roots, demanded_root)).trajectorySourceDigest());
    const auto partial_rows = FE::dofs::buildPlanarMaterialP1Layout(partial_cut, mesh, comm);
    EXPECT_EQ(partial_rows.canonicalVolumeWords(), layout.canonicalVolumeWords());
    const auto initial = S::correctPlanarMaterialP1Trajectories(partial, partial_cut, partial_rows, mesh, field, 1, comm);
    ASSERT_EQ(initial.status, S::PlanarMaterialCorrectionStatus::Folded);
    std::vector<I::PlanarMaterialSourceId> folds;
    if (std::ranges::any_of(roots, [](const auto& r) { return r.source_region == 71; }))
        folds.push_back({0, 71, 1});
    EXPECT_EQ(initial.owned_folded_sources, folds);
    const auto ids_only = S::correctPlanarMaterialP1Trajectories(partial, partial_cut, partial_rows, mesh, field, 1, comm,
                                                                 S::PlanarMaterialFoldDetail::SourceIds);
    EXPECT_EQ(ids_only.owned_folded_sources, folds);
    EXPECT_TRUE(ids_only.folded_facet_knots.empty());

    // Only the original region with the folded sibling should conform to the
    // kink. The third sibling is broad enough to remain injective across it.
    const auto fitted = flow::refitPlanarMaterialFlowStage(roots, frozen, layout, mesh, field, 1, demand, nullptr, comm);
    ASSERT_EQ(fitted.status, flow::PlanarMaterialFlowRefit::Updated);
    const auto accepted = build(fitted.trajectories);
    EXPECT_EQ(S::collectiveMaxDouble(accepted.maximumP1TrajectoryVelocityMismatch(1, velocity), comm), 0.);
    const auto final_layout = FE::dofs::buildPlanarMaterialP1Layout(accepted, mesh, comm);
    EXPECT_EQ(final_layout.canonicalVolumeWords(), layout.canonicalVolumeWords());

    Words original_siblings{0,71,0, 0,71,1, 0,71,2};
    auto extra = CutBuilder::correctionFacets(frozen, original_siblings);
    if (comm.isParallel()) EXPECT_FALSE(extra.empty()); // both receiving owners contribute to this source publisher
    auto combined = demand;
    const auto all_extra = gather(extra);
    combined.insert(combined.end(), all_extra.begin(), all_extra.end());
    const auto expected = I::refinePlanarMaterialTrajectories(roots, combined);
    EXPECT_EQ(fitted.trajectories.size(), expected.size());
    EXPECT_EQ(std::ranges::count(fitted.trajectories, 73u, &Triangle::source_region),
              std::ranges::count(roots, 73u, &Triangle::source_region));
    // Independently restrict the original frozen charts in one pass. Both
    // the exact accepted source coordinates and the quadratic history must agree.
    const auto expected_cut = build(expected);
    const auto expected_layout = FE::dofs::buildPlanarMaterialP1Layout(expected_cut, mesh, comm);
    auto direct = S::correctPlanarMaterialP1Trajectories(expected, expected_cut, expected_layout, mesh, field, 1, comm);
    ASSERT_EQ(direct.status, S::PlanarMaterialCorrectionStatus::Ready);
    for (std::size_t j = 0; j < std::min(fitted.trajectories.size(), direct.trajectories.size()); ++j) {
        const auto& t = fitted.trajectories[j];
        const auto& expected_chart = direct.trajectories[j];
        EXPECT_EQ(t.source_parent_global_id, expected_chart.source_parent_global_id);
        EXPECT_EQ(t.source_region, expected_chart.source_region);
        EXPECT_EQ(t.source_simplex, expected_chart.source_simplex);
        EXPECT_EQ(t.source_coordinates, expected_chart.source_coordinates);
        EXPECT_EQ(t.departure, expected_chart.departure);
        EXPECT_EQ(t.arrival, expected_chart.arrival);
        EXPECT_EQ(t.interface_edges, expected_chart.interface_edges);
        EXPECT_EQ(t.source_chart_words, expected_chart.source_chart_words);
    }

    std::map<std::uint64_t, I::detail::PlanarRational> old_area, area;
    for (const auto& r : CutBuilder::ownedOverlapMeasures(frozen)) old_area[r.source.region] += r.arrival[0];
    for (const auto& r : CutBuilder::ownedOverlapMeasures(accepted)) {
        EXPECT_GT(r.arrival[0], 0);
        EXPECT_EQ(r.arrival[0], r.departure[0]);
        area[r.source.region] += r.arrival[0];
    }
    EXPECT_EQ(area, old_area); // tangential flow preserves each receiving side
    for (const auto& r : accepted.trajectoryQuadrature(1, 1))
        for (const auto& v : r.points)
            for (int dim = 0; dim < 2; ++dim) {
                const double initial_u = v.source_region == 73 ? dormant_drift[dim] : active_drift[dim];
                EXPECT_NEAR(2*(v.new_position[dim]-v.old_position[dim])-v.velocity[dim], initial_u, 4.e-16);
            }
}

TEST(PlanarMaterialFlow, RefitsFoldedOriginalSiblingsAndPreservesTheOtherRegion)
{
    checkSiblingRefit({});
}

#if FE_HAS_MPI
TEST(PlanarMaterialFlowMPI, RefitsFoldedOriginalSiblingsAcrossReceivingOwners)
{
    const S::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP();
    checkSiblingRefit(comm);
}
#endif

TEST(PlanarMaterialFlow, RejectsOverlappingCorrectedImagesWithoutASourceFold)
{
    const auto native = twoReceivers({});
    FE::assembly::MeshAccess mesh(*native);
    auto a = patch(0, 71, 0, {{{.125,.125,0}, {.25,.125,0}, {.125,.25,0}}});
    auto b = patch(0, 73, 0, {{{.375,.125,0}, {.5,.125,0}, {.375,.25,0}}});
    a.interface_edges = {1,2,3};
    b.interface_edges = {4,5,6};
    const std::array roots{a,b};
    const auto frozen = S::buildDistributedPlanarMaterialCut(request(), mesh, roots, {});
    const auto layout = FE::dofs::buildPlanarMaterialP1Layout(frozen, mesh);
    std::vector<double> velocity(2*layout.numRows());
    for (const auto& overlap : frozen.overlaps) {
        const auto& rows = layout.volumeRows(mesh.getCellGlobalId(overlap.target_parent), overlap.target_region);
        for (auto row : rows) velocity[2*row] = overlap.source_region == 71 ? .25 : 0.;
    }
    auto proposal = S::correctPlanarMaterialP1Trajectories(roots, frozen, layout, mesh, velocity, 1, {});
    ASSERT_EQ(proposal.status, S::PlanarMaterialCorrectionStatus::Ready);
    ASSERT_TRUE(proposal.owned_folded_sources.empty());
    EXPECT_THROW((void)S::buildDistributedPlanarMaterialCut(request(), mesh, proposal.trajectories, {}),
                 I::PlanarMaterialImageConflict);
    const auto fit = flow::refitPlanarMaterialFlowStage(roots, frozen, layout, mesh, velocity, 1, {}, &proposal, {});
    EXPECT_EQ(fit.status, flow::PlanarMaterialFlowRefit::Rejected);
    EXPECT_TRUE(fit.trajectories.empty());
}

TEST(PlanarMaterialFlow, RejectsAnIntrinsicMidstageFoldAfterFittingItsOriginalGroup)
{
    const auto native = twoReceivers({});
    FE::assembly::MeshAccess mesh(*native);
    const auto p = point(-.125, 0), q = point(.125, 0);
    std::vector<Triangle> roots;
    for (auto t : {patch(0, 71, 0, {p, q, point(.25,-.03125)}),
                   patch(0, 71, 1, {q, p, point(.0625,1./1024)})}) {
        t.interface_edges = {0, 11+2*t.source_simplex, 12+2*t.source_simplex};
        Coordinates initial{}, final{};
        for (int j = 0; j < 3; ++j) {
            const double x = t.departure[j][0]-.5;
            initial[j][0] = -4*x;
            final[j][0] = 6*x;
        }
        roots.push_back(t.withLinearVelocityInTime(1, initial, final));
    }
    const auto frozen = S::buildDistributedPlanarMaterialCut(request(), mesh, roots, {});
    const auto layout = FE::dofs::buildPlanarMaterialP1Layout(frozen, mesh);
    std::vector<double> field(2*layout.numRows());
    for (FE::GlobalIndex i = 0; i < layout.numRows(); ++i) {
        const auto vertex = layout.key(i).vertex_global_id;
        field[2*i] = vertex == 1 || vertex == 3 ? 1. : -1.;
    }
    // The proposed x scale is (1-2s)^2, with a positive endpoint and an
    // intrinsic loss of rank at s=1/2, even on a single receiving branch.
    auto update = S::correctPlanarMaterialP1Trajectories(roots, frozen, layout, mesh, field, 1, {});
    ASSERT_EQ(update.status, S::PlanarMaterialCorrectionStatus::Folded);
    ASSERT_FALSE(update.folded_facet_knots.empty());
    const auto demand = CutBuilder::correctionFacets(frozen, Words{0,71,0});
    const auto from_demand = flow::refitPlanarMaterialFlowStage(roots, frozen, layout, mesh, field, 1, demand, nullptr, {});
    EXPECT_EQ(from_demand.status, flow::PlanarMaterialFlowRefit::Rejected);
    EXPECT_TRUE(from_demand.trajectories.empty());
    const auto fit = flow::refitPlanarMaterialFlowStage(roots, frozen, layout, mesh, field, 1, {}, &update, {});
    EXPECT_EQ(fit.status, flow::PlanarMaterialFlowRefit::Rejected);
    EXPECT_TRUE(fit.trajectories.empty());
}
} // namespace
} // namespace svmp::Physics::test
#endif
