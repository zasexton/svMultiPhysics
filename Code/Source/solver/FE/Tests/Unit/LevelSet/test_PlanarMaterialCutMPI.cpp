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

std::shared_ptr<svmp::Mesh> twoTriangles(bool reverse, int halo = 1, Real width = 1)
{
    auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    std::vector<svmp::index_t> nodes{0, 1, 2, 1, 3, 2};
    if (reverse)
        std::rotate(nodes.begin(), nodes.begin() + 3, nodes.end());
    mesh->build_from_arrays_global_and_partition(2, {0, 0, width, 0, 0, 1, width, 1}, {0, 3, 6}, nodes, {tri, tri},
                                                 svmp::PartitionHint::Cells, halo,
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
                owned.push_back(source.withLinearVelocityInTime(1., u0, us));
            });
            const auto cut = systems::buildDistributedPlanarMaterialCut(materialRequest(), access, owned, comm);
            if (acceleration != 0.) {
                EXPECT_NE(cut.trajectorySourceDigest(), previous_digest);
            }
            previous_digest = cut.trajectorySourceDigest();
            const auto mismatch = cut.maximumP1TrajectoryVelocityMismatch(1., [](const auto&) {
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
} // namespace
} // namespace svmp::FE::interfaces
#endif
