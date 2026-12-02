/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialComponentBalance.h"
#include "Systems/PlanarMaterialTransport.h"

namespace svmp::FE::systems
{
namespace
{
using Triangle = interfaces::PlanarMaterialTriangle;
using Coordinates = interfaces::PlanarTriangleCoordinates;
using Point = std::array<Real, 3>;

interfaces::CutInterfaceDomainRequest epoch(std::uint64_t index)
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "component-balance";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("material", 1, index);
    r.interface_marker = 21;
    r.quadrature_order = 2;
    return r;
}

Triangle seed(std::uint64_t id, const Coordinates& vertices)
{
    Triangle t;
    t.source_parent_global_id = 0;
    t.source_region = id;
    t.source_coordinates = t.departure = t.arrival = vertices;
    t.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
    return t;
}

const auto large = seed(1, {{{.25, .25, 0}, {.75, .25, 0}, {.25, .75, 0}}});
const auto small = seed(1, {{{.25, .25, 0}, {.5, .25, 0}, {.25, .5, 0}}});
const auto left = seed(1, {{{.125, .375, 0}, {.375, .375, 0}, {.125, .625, 0}}});
const auto right = seed(2, {{{.625, .125, 0}, {.625, .375, 0}, {.375, .375, 0}}});

std::shared_ptr<svmp::Mesh> square(const CollectiveCommunicator& comm, int halo, bool reverse)
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    const std::array<std::array<svmp::index_t, 3>, 2> cells{{{0, 1, 2}, {1, 3, 2}}};
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::gid_t> gids;
    std::vector<svmp::offset_t> offsets{0};
    for (int c = 0; c < 2; ++c) {
        if (comm.isParallel() && !halo && (c ^ reverse) != comm.rank()) continue;
        gids.push_back(c);
        const auto& vertices = cells[static_cast<std::size_t>(c)];
        nodes.insert(nodes.end(), vertices.begin(), vertices.end());
        offsets.push_back(static_cast<svmp::offset_t>(nodes.size()));
    }
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 1, 1}, offsets, nodes, std::vector(gids.size(), tri));
    base->finalize();
    auto meshcomm = svmp::MeshComm::self();
#if FE_HAS_MPI
    if (comm.isParallel()) meshcomm = svmp::MeshComm(comm.native());
#endif
    auto native = std::make_shared<svmp::Mesh>(std::move(base), meshcomm);
    native->set_cell_gids(gids);
    native->set_vertex_gids({0, 1, 2, 3});
    for (std::size_t c = 0; c < gids.size(); ++c) {
        const auto owner = comm.isParallel() ? (static_cast<int>(gids[c]) ^ reverse) : 0;
        native->set_ownership(static_cast<svmp::index_t>(c), svmp::EntityKind::Volume,
                              owner == comm.rank() ? svmp::Ownership::Owned : svmp::Ownership::Ghost, owner);
    }
    return native;
}

template<class Move>
PlanarMaterialComponentBalance step(std::vector<Triangle> seeds, Move move,
                                     const CollectiveCommunicator& comm, int halo, bool reverse,
                                     bool repartition = false)
{
    const auto native = square(comm, halo, reverse);
    const assembly::MeshAccess mesh(*native);
    const auto receiving_native = repartition ? square(comm, halo, !reverse) : native;
    const assembly::MeshAccess receiving(*receiving_native);
    const auto initial_on = [&](const assembly::IMeshAccess& partition, bool reversed) {
        auto published = seeds;
        std::erase_if(published, [&](const Triangle& t) {
            return comm.isParallel() && (static_cast<int>(t.source_parent_global_id) ^ reversed) != comm.rank();
        });
        return buildDistributedPlanarMaterialCut(epoch(1), partition, published, comm);
    };
    EXPECT_EQ(mesh.numCells(), comm.isParallel() && !halo ? 1 : 2);
    const auto old = initial_on(mesh, reverse);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto migrated = repartition ? initial_on(receiving, !reverse) : old;
    auto motion = migrated.mapVertices(receiving, [](const auto&, const Point&, const Point& p) { return p; });
    for (auto& t : motion) t = move(t);
    const auto now = buildDistributedPlanarMaterialCut(epoch(2), receiving, motion, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(now, receiving, comm);
    return measurePlanarMaterialComponentBalance(old, source, now, target, motion, mesh, receiving, 1., comm);
}

template<class Move>
PlanarMaterialComponentBalance comparePartitions(std::vector<Triangle> seeds, Move move)
{
    const auto reference = step(seeds, move, {}, 0, false);
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() == 2) {
        for (bool reverse : {false, true})
            for (int halo : {0, 1})
                for (bool repartition : {false, true})
                    EXPECT_EQ(step(seeds, move, comm, halo, reverse, repartition), reference);
    }
#endif
    return reference;
}

auto shift(Real dx, Real dy)
{
    return [=](const Triangle& t) {
        Coordinates d;
        d.fill({dx, dy, 0});
        return t.withVertexDisplacements(d);
    };
}

void moments(const PlanarMaterialMoments& m, Real area, Real x, Real y)
{
    EXPECT_NEAR(m.area, area, 2.e-15);
    EXPECT_NEAR(m.first[0], x, 2.e-15);
    EXPECT_NEAR(m.first[1], y, 2.e-15);
}

TEST(PlanarMaterialComponentBalance, RigidTranslationAcrossAWetInternalEdgeHasOnePhysicalComponent)
{
    const auto b = comparePartitions({large}, shift(.125, .125));
    ASSERT_EQ(b.sources.size(), 1u);
    ASSERT_EQ(b.targets.size(), 1u);
    ASSERT_EQ(b.transfers.size(), 1u);
    const auto& s = b.sources.begin()->second;
    moments(s.accepted, 1./8, 5./96, 5./96);
    moments(s.departing, 1./8, 5./96, 5./96);
    moments(s.image, 1./8, 13./192, 13./192);
    moments(s.outside_image, 0, 0, 0);
    const auto& t = b.transfers.at({b.sources.begin()->first, b.targets.begin()->first});
    moments(t.departure, 1./8, 5./96, 5./96);
    moments(t.arrival, 1./8, 13./192, 13./192);
    moments(b.targets.begin()->second, 1./8, 13./192, 13./192);
    EXPECT_EQ(s.integrated_area_change, 0);
    EXPECT_EQ(t.integrated_area_change, 0);
    EXPECT_EQ(b.source_component_for_row, (std::vector<GlobalIndex>{0, 0, 0}));
    EXPECT_EQ(b.target_component_for_row, (std::vector<GlobalIndex>{0, 0, 0, 0}));
}

TEST(PlanarMaterialComponentBalance, AcceleratingStrainAndRotationIntegrateTheFiniteIntervalJacobian)
{
    // F(t) = I + t^2 B, tr(B) = 3/4 and det(B) = 3/8. Integrating d(det F)/dt
    // gives 9/8. The endpoint area-rate times elapsed would instead give 3.
    const auto b = comparePartitions({small}, [](const Triangle& t) {
        Coordinates initial{}, final{};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto x = t.departure[i][0] - .25, y = t.departure[i][1] - .25;
            final[i] = {x-y, x+.5*y, 0};
        }
        return t.withLinearVelocityInTime(1., initial, final);
    });
    ASSERT_EQ(b.sources.size(), 1u);
    ASSERT_EQ(b.transfers.size(), 1u);
    const auto& s = b.sources.begin()->second;
    const auto& t = b.transfers.begin()->second;
    moments(s.accepted, 1./32, 1./96, 1./96);
    moments(t.arrival, 17./256, 17./768, (17./256)*(19./48));
    EXPECT_NEAR(s.integrated_area_change, 9./256, 1.e-15);
    EXPECT_NEAR(t.integrated_area_change, 9./256, 1.e-15);
    moments(s.outside_departure, 0, 0, 0);
}

TEST(PlanarMaterialComponentBalance, TheRateIntegralResolvesAnAreaChangeBelowEndpointRounding)
{
    const auto b = comparePartitions({small}, [](const Triangle& t) {
        Coordinates initial{}, final{};
        const auto angular_rate = std::ldexp(1., -29);
        for (std::size_t i = 0; i < 3; ++i)
            final[i] = {-angular_rate*(t.departure[i][1]-.25), angular_rate*(t.departure[i][0]-.25), 0};
        return t.withLinearVelocityInTime(1., initial, final);
    });
    ASSERT_EQ(b.sources.size(), 1u);
    ASSERT_EQ(b.transfers.size(), 1u);
    const auto& s = b.sources.begin()->second;
    EXPECT_EQ(s.image.area, s.departing.area);
    // The old area is 2^-5 and the determinant of I + 2^-30 J is 1 + 2^-60.
    EXPECT_EQ(s.integrated_area_change, std::ldexp(1., -65));
    EXPECT_NEAR(b.transfers.begin()->second.integrated_area_change, std::ldexp(1., -65),
                std::ldexp(1., -110));
}

TEST(PlanarMaterialComponentBalance, PointContactAcrossOwnersKeepsBothComponentsDistinct)
{
    const auto southwest = seed(1, {{{.5, .5, 0}, {.25, .25, 0}, {.5, .25, 0}}});
    auto northeast = seed(2, {{{.5, .5, 0}, {.75, .75, 0}, {.5, .75, 0}}});
    northeast.source_parent_global_id = 1;
    for (auto& p : northeast.source_coordinates) p = {p[0]+p[1]-1, 1-p[0], 0};
    const auto b = comparePartitions({southwest, northeast}, shift(0, 0));
    ASSERT_EQ(b.sources.size(), 2u);
    ASSERT_EQ(b.targets.size(), 2u);
    ASSERT_EQ(b.transfers.size(), 2u);
    for (const auto& [ids, record] : b.transfers) {
        const auto& old = b.sources.at(ids.first).accepted;
        const bool lower = old.first[1] < .015;
        moments(old, 1./32, (lower ? 5. : 7.)/384, (lower ? 1. : 2.)/96);
        moments(record.arrival, old.area, old.first[0], old.first[1]);
        moments(b.targets.at(ids.second), old.area, old.first[0], old.first[1]);
    }
}

TEST(PlanarMaterialComponentBalance, APointContactKeepsTwoIncomingIdentitiesWhenTheirEdgesMerge)
{
    const auto b = comparePartitions({left, right}, [](const Triangle& t) {
        const auto& p = t.departure;
        return p[0][0]+p[1][0]+p[2][0] > 1 ? shift(-.25, .25)(t) : t;
    });
    ASSERT_EQ(b.sources.size(), 2u);
    ASSERT_EQ(b.targets.size(), 1u);
    ASSERT_EQ(b.transfers.size(), 2u);
    const auto target = b.targets.begin()->first;
    moments(b.targets.begin()->second, 1./16, 1./64, 1./32);
    for (const auto& [row, s] : b.sources) {
        const auto& t = b.transfers.at({row, target});
        const bool moved = s.accepted.first[0] > .013;
        moments(s.accepted, 1./32, (moved ? 13. : 5.)/768, (moved ? 7. : 11.)/768);
        moments(t.departure, 1./32, s.accepted.first[0], s.accepted.first[1]);
        moments(t.arrival, 1./32, (moved ? 7. : 5.)/768, (moved ? 13. : 11.)/768);
        EXPECT_EQ(t.integrated_area_change, 0);
    }
}

TEST(PlanarMaterialComponentBalance, ASplitKeepsTheCommonSourceForBothOutgoingRows)
{
    const auto upper = seed(2, {{{.375, .375, 0}, {.375, .625, 0}, {.125, .625, 0}}});
    const auto b = comparePartitions({left, upper}, [](const Triangle& t) {
        // Splitting opens the former internal seam into two named free edges.
        auto opened = t;
        for (auto& edge : opened.interface_edges)
            if (edge == 0) edge = 300 + t.source_simplex;
        return t.source_simplex == 0 ? shift(.5, 0)(opened) : opened;
    });
    ASSERT_EQ(b.sources.size(), 1u);
    ASSERT_EQ(b.targets.size(), 2u);
    ASSERT_EQ(b.transfers.size(), 2u);
    const auto [source, sums] = *b.sources.begin();
    moments(sums.accepted, 1./16, 1./64, 1./32);
    moments(sums.outside_image, 0, 0, 0);
    for (const auto& [target, full] : b.targets) {
        const auto& t = b.transfers.at({source, target});
        EXPECT_NEAR(full.area, 1./32, 2.e-15);
        moments(t.arrival, full.area, full.first[0], full.first[1]);
        EXPECT_NEAR(t.departure.area, 1./32, 2.e-15);
        EXPECT_EQ(t.integrated_area_change, 0);
    }
}

TEST(PlanarMaterialComponentBalance, BoundaryClippingAndChartStretchHaveDistinctOldAndNewMeasures)
{
    const auto b = comparePartitions({large}, [](const Triangle& t) {
        Coordinates d;
        for (std::size_t i = 0; i < 3; ++i) d[i] = {t.departure[i][0]+.25, 0, 0};
        return t.withVertexDisplacements(d);
    });
    ASSERT_EQ(b.sources.size(), 1u);
    ASSERT_EQ(b.transfers.size(), 1u);
    const auto& s = b.sources.begin()->second;
    const auto& t = b.transfers.begin()->second;
    moments(s.accepted, 1./8, 5./96, 5./96);
    moments(s.image, 1./4, 13./48, 5./48);
    moments(s.outside_departure, 9./128, 9./256, 27./1024);
    moments(s.outside_image, 9./64, 45./256, 27./512);
    EXPECT_NEAR(s.integrated_area_change, 1./8, 2.e-15);
    EXPECT_NEAR(t.departure.area, 7./128, 2.e-15);
    EXPECT_NEAR(t.arrival.area, 7./64, 2.e-15);
    EXPECT_NEAR(t.integrated_area_change, 7./128, 2.e-15);
}

TEST(PlanarMaterialComponentBalance, ACompletelyExteriorImageRetainsItsIncomingSource)
{
    const auto b = comparePartitions({small}, shift(2, 0));
    ASSERT_EQ(b.sources.size(), 1u);
    EXPECT_TRUE(b.targets.empty());
    EXPECT_TRUE(b.transfers.empty());
    const auto& s = b.sources.begin()->second;
    moments(s.accepted, 1./32, 1./96, 1./96);
    moments(s.outside_departure, 1./32, 1./96, 1./96);
    moments(s.outside_image, 1./32, 7./96, 1./96);
}
TEST(PlanarMaterialComponentBalance, UnpublishedSourceMaterialIsMeasuredSeparatelyFromDomainExit)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, 0, false);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> seeds;
    if (!comm.rank()) seeds = {left, right};
    const auto old = buildDistributedPlanarMaterialCut(epoch(1), mesh, seeds, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    auto published = old.mapVertices(mesh, [](const auto&, const Point&, const Point& p) { return p; });
    std::erase_if(published, [](const Triangle& t) {
        return t.departure[0][0] + t.departure[1][0] + t.departure[2][0] > 1;
    });
    const auto now = buildDistributedPlanarMaterialCut(epoch(2), mesh, published, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
    const auto b = measurePlanarMaterialComponentBalance(old, source, now, target, published, mesh, mesh, 1., comm);
    ASSERT_EQ(b.sources.size(), 2u);
    ASSERT_EQ(b.transfers.size(), 1u);
    for (const auto& [row, s] : b.sources) {
        EXPECT_NEAR(s.accepted.area, 1./32, 2.e-15);
        EXPECT_NEAR(s.departing.area, row == b.transfers.begin()->first.first ? 1./32 : 0., 2.e-15);
        moments(s.outside_departure, 0, 0, 0);
        moments(s.outside_image, 0, 0, 0);
    }
    EXPECT_THROW((void)measurePlanarMaterialComponentBalance(old, source, now, target, {}, mesh, mesh, 1., comm),
                 std::exception);
    EXPECT_THROW((void)measurePlanarMaterialComponentBalance(old, target, now, source, published, mesh, mesh, 1., comm),
                 std::exception);
}
} // namespace
} // namespace svmp::FE::systems
#endif
