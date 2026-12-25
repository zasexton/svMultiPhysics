/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Interfaces/detail/PlanarMaterialIntegralSum.h"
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

std::shared_ptr<svmp::Mesh> square(const CollectiveCommunicator& comm, int halo, bool reverse, bool permute = false)
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    const std::array<std::array<svmp::index_t, 3>, 2> cells{{{0, 1, 2}, {1, 3, 2}}};
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::gid_t> gids;
    std::vector<svmp::offset_t> offsets{0};
    for (int c = 0; c < 2; ++c) {
        if (comm.isParallel() && !halo && (c ^ reverse) != comm.rank()) continue;
        gids.push_back(c);
        auto vertices = cells[static_cast<std::size_t>(c)];
        if (permute) std::swap(vertices[0], vertices[2]);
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
                                     bool repartition = false, Real elapsed = 1., bool permute = false)
{
    const auto native = square(comm, halo, reverse);
    const assembly::MeshAccess mesh(*native);
    const auto receiving_native = repartition ? square(comm, halo, !reverse, permute) : native;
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
    return measurePlanarMaterialComponentBalance(old, source, now, target, motion, mesh, receiving, elapsed, comm);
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
        return t.withLinearRateInTime(1., initial, final);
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
        return t.withLinearRateInTime(1., initial, final);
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

TEST(PlanarMaterialComponentBalance, DistinguishesPredecessorsWithIdenticalRegionIdsAndMoments)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, 0, false);
    const assembly::MeshAccess mesh(*native);
    const auto cut = [&](const Coordinates& coordinates) {
        std::vector<Triangle> triangles;
        if (!comm.rank()) triangles.push_back(seed(1, coordinates));
        return buildDistributedPlanarMaterialCut(epoch(1), mesh, triangles, comm);
    };
    // Both areas are 9/128 and both centroids are (1/4,1/4); only 6/128 overlaps.
    const auto old = cut({{{.125, .125, 0}, {.5, .125, 0}, {.125, .5, 0}}});
    const auto alternate = cut({{{.375, .125, 0}, {.375, .5, 0}, {0, .125, 0}}});
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto identity = [](const auto&, const Point&, const Point& p) { return p; };
    const auto motion = alternate.mapVertices(mesh, identity);
    const auto now = buildDistributedPlanarMaterialCut(epoch(2), mesh, motion, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
    EXPECT_THROW((void)measurePlanarMaterialComponentBalance(old, source, now, target, motion, mesh, mesh, 1., comm),
                 std::exception);
    const auto correct = dofs::buildPlanarMaterialP1Layout(alternate, mesh, comm);
    const auto retry = measurePlanarMaterialComponentBalance(alternate, correct, now, target, motion, mesh, mesh, 1., comm);
    ASSERT_EQ(retry.transfers.size(), 1u);
    moments(retry.transfers.begin()->second.departure, 9./128, 9./512, 9./512);
}

TEST(PlanarMaterialComponentBalance, AllowsPartialPublicationAndRejectsOverlappingOrMisplacedDepartureCharts)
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
    if (!comm.rank()) seeds.push_back(large);
    const auto accepted = buildDistributedPlanarMaterialCut(epoch(1), mesh, seeds, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(accepted, mesh, comm);
    auto partial = accepted.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
    if (!partial.empty()) {
        // Publish only the lower-left quarter of the accepted connected triangle.
        auto& t = partial.front();
        t.source_coordinates = t.departure = t.arrival = small.departure;
        t.source_chart_words.clear();
    }
    const auto measure = [&](const std::vector<Triangle>& motion) {
        const auto now = buildDistributedPlanarMaterialCut(epoch(2), mesh, motion, comm);
        const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
        return measurePlanarMaterialComponentBalance(accepted, source, now, target, motion, mesh, mesh, 1., comm);
    };
    const auto valid = measure(partial);
    ASSERT_EQ(valid.sources.size(), 1u);
    const auto& row = valid.sources.begin()->second;
    EXPECT_EQ(row.accepted.area, 1./8);
    EXPECT_EQ(row.departing.area, 1./32);
    moments(row.outside_departure, 0, 0, 0);
    auto wrong_reference = partial;
    if (!wrong_reference.empty()) wrong_reference[0].source_coordinates[0][0] += .0625;
    EXPECT_THROW((void)measure(wrong_reference), std::exception);
    auto undeclared_permutation = partial;
    if (!undeclared_permutation.empty())
        for (auto& xi : undeclared_permutation.front().source_coordinates) std::swap(xi[0], xi[1]);
    EXPECT_THROW((void)measure(undeclared_permutation), std::exception);
    auto duplicate = partial;
    if (!duplicate.empty()) {
        // The two disjoint arrivals claim the same departure area.
        auto copy = shift(.375, 0)(partial.front());
        ++copy.source_simplex;
        for (auto& edge : copy.interface_edges) edge += 100;
        duplicate.push_back(std::move(copy));
    }
    const auto overlapping = buildDistributedPlanarMaterialCut(epoch(2), mesh, duplicate, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(overlapping, mesh, comm);
    EXPECT_THROW((void)measurePlanarMaterialComponentBalance(accepted, source, overlapping, target, duplicate,
                                                             mesh, mesh, 1., comm), std::exception);
}

TEST(PlanarMaterialComponentBalance, ChecksRepresentableDeparturesAgainstTheIntervalSourcesAndRecordsTheirChange)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    // Within the capture distance 2^-20 of the face, the vertex v goes to its foot (1/2, 1/2) in the interval's
    // sources, which the motion departs from. Those departures stick out of the exact accepted region, which
    // alone refuses them as it did; they lie in the interval's own sources, which the caller supplies, and then
    // accepted - departing is the exact area between the two forms, -2^-25. Supplying sources that are not the
    // departures' (the exact seed) still refuses them.
    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const auto native = square(comm, 0, reverse);
        const assembly::MeshAccess mesh(*native);
        auto first = epoch(1), second = epoch(2);
        first.tolerance = second.tolerance = std::ldexp(1., -20);
        const Real offset = std::ldexp(1., -22);
        const auto exact = seed(1, {{{.25, .25, 0}, {.5, .25, 0}, {.5 - offset, .5 - offset, 0}}});
        std::vector<Triangle> seeds;
        if (!comm.isParallel() || comm.rank() == (reverse ? 1 : 0)) seeds.push_back(exact);
        const auto accepted = buildDistributedPlanarMaterialCut(first, mesh, seeds, comm);
        const auto source = dofs::buildPlanarMaterialP1Layout(accepted, mesh, comm);
        const auto sources = conformingPlanarMaterialSources(accepted, mesh, comm);
        for (const auto& t : sources)
            EXPECT_NE(std::find(t.departure.begin(), t.departure.end(), Point{.5, .5, 0}), t.departure.end());
        auto motion = sources;
        for (auto& t : motion) t = shift(.0625, 0)(t);
        const auto now = buildDistributedPlanarMaterialCut(second, mesh, motion, comm);
        const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
        const auto measure = [&](std::span<const Triangle> accepted_sources) {
            return measurePlanarMaterialFieldBalance(accepted, source, now, target, motion, mesh, mesh, 1., {}, comm,
                                                    accepted_sources).geometry;
        };
        EXPECT_THROW((void)measure({}), std::exception);
        EXPECT_THROW((void)measure(seeds), std::exception);
        const auto balance = measure(sources);
        ASSERT_EQ(balance.sources.size(), 1u);
        const auto& row = balance.sources.begin()->second;
        EXPECT_EQ(row.accepted.area, .03125 - std::ldexp(1., -25));
        EXPECT_EQ(row.departing.area, .03125);
        EXPECT_EQ(row.accepted.area - row.departing.area, -std::ldexp(1., -25));
    }
}

TEST(PlanarMaterialComponentBalance, MeasuresMembershipAcrossAnInternalSeamAndAroundADryIndentation)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, 0, false);
    const assembly::MeshAccess mesh(*native);
    const Point q{.125,.125,0}, r{.625,.125,0}, s{.625,.25,0}, t{.25,.25,0};
    const Point u{.25,.625,0}, v{.125,.625,0}, w{.125,.25,0};
    std::vector<Triangle> initial;
    if (!comm.rank())
        initial = {seed(1, {q,r,s}), seed(2, {q,s,w}), seed(3, {w,t,u}), seed(4, {w,u,v})};
    const auto accepted = buildDistributedPlanarMaterialCut(epoch(1), mesh, initial, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(accepted, mesh, comm);
    const auto saved = accepted.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
    const auto balance = [&](const Coordinates& vertices) {
        std::vector<Triangle> motion;
        if (!saved.empty()) {
            auto chart = seed(5, vertices);
            chart.source_region = saved.front().source_region;
            motion.push_back(chart);
        }
        const auto now = buildDistributedPlanarMaterialCut(epoch(2), mesh, motion, comm);
        const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
        return measurePlanarMaterialComponentBalance(accepted, source, now, target, motion, mesh, mesh, 1., comm);
    };
    const auto across_seam = balance({q,r,t});
    EXPECT_EQ(across_seam.sources.begin()->second.departing.area, 1./32);
    // All three vertices lie in the L-shaped wet region. The triangle covers its dry notch.
    EXPECT_THROW((void)balance({q,s,u}), std::exception);
}

TEST(PlanarMaterialComponentBalance, ResolvesExteriorCapBelowAnEndpointAreaUlp)
{
    for (int exponent : {-20, -30, -40, -54}) {
        const auto eps = std::ldexp(1., exponent);
        const auto b = comparePartitions({large}, shift(.25 + eps, 0));
        const auto& s = b.sources.begin()->second;
        const auto cap = eps * eps / 2;
        EXPECT_EQ(s.outside_departure.area, cap);
        EXPECT_EQ(s.outside_image.area, cap);
        EXPECT_DOUBLE_EQ(s.outside_departure.first[0], cap * (.75 - 2 * eps / 3));
        EXPECT_DOUBLE_EQ(s.outside_image.first[0], cap * (1 + eps / 3));
        EXPECT_DOUBLE_EQ(s.outside_departure.first[1], cap * (.25 + eps / 3));
        EXPECT_DOUBLE_EQ(s.outside_image.first[1], cap * (.25 + eps / 3));
    }
}

TEST(PlanarMaterialComponentBalance, IntegratesRegionalFieldsBeforeRoundingClippedCoordinatesOrWeights)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    const Real eps = std::ldexp(1., -55);
    for (bool reverse : {false, true}) {
        // Distinct native corner order and ownership on the receiving partition.
        const auto old_native = square(comm, 0, reverse);
        const auto new_native = square(comm, 0, !reverse, true);
        const assembly::MeshAccess old_mesh(*old_native), new_mesh(*new_native);
        const auto initial = [&](const assembly::IMeshAccess& mesh, bool flipped) {
            std::vector<Triangle> pieces;
            if (!comm.isParallel() || comm.rank() == static_cast<int>(flipped))
                pieces.push_back(seed(1, {{{.75,.125,0}, {.8125,.125,0}, {.8125,.1875,0}}}));
            return buildDistributedPlanarMaterialCut(epoch(1), mesh, pieces, comm);
        };
        const auto old = initial(old_mesh, reverse);
        const auto source = dofs::buildPlanarMaterialP1Layout(old, old_mesh, comm);
        const auto migrated = initial(new_mesh, !reverse);
        auto motion = migrated.mapVertices(new_mesh, [](const auto&, const Point&, const Point& x) { return x; });
        for (auto& triangle : motion) triangle = shift(std::nextafter(.25, 0.), 0)(triangle);
        const auto now = buildDistributedPlanarMaterialCut(epoch(2), new_mesh, motion, comm);
        const auto target = dofs::buildPlanarMaterialP1Layout(now, new_mesh, comm);
        const auto x = [](const auto& layout, GlobalIndex row) -> Real {
            const auto id = layout.key(row).vertex_global_id;
            return id == 1 || id == 3 ? 1 : 0;
        };
        // A tip of width eps lies at x=3/4 in the old frame and x=1 in the new.
        const PlanarMaterialTransferFields fields{4, .5,
            [&](GlobalIndex row, std::size_t c) {
                const Real old_x = x(source, row);
                if (c == 0) return 2 * (old_x - .75);
                if (c == 1) return std::ldexp(1., -962);
                return std::ldexp(c == 2 ? .25 + old_x : old_x - 3.75, -963);
            },
            [&](GlobalIndex row, std::size_t c) { return c ? -std::ldexp(1., -962) : 2 * (1 - x(target, row)); }};
        const auto balance = measurePlanarMaterialFieldBalance(old, source, now, target, motion,
                                                               old_mesh, new_mesh, 1., fields, comm);
        ASSERT_EQ(balance.integrals.size(), 1u);
        const auto& [ids, integrals] = *balance.integrals.begin();
        EXPECT_EQ(balance.geometry.transfers.at(ids).arrival.area, eps * eps / 2);
        ASSERT_EQ(integrals.size(), 4u);
        EXPECT_EQ(integrals[0][0], eps * eps * eps / 3);
        EXPECT_EQ(integrals[0][1], eps * eps * eps / 6);
        EXPECT_EQ(integrals[1][0], std::numeric_limits<Real>::denorm_min());
        EXPECT_EQ(integrals[1][1], -std::numeric_limits<Real>::denorm_min());
        // In units of denorm_min the last two source integrals are just
        // above +1/2 and just above -3/2, by amounts below a binary64 ulp.
        EXPECT_EQ(integrals[2][0], std::numeric_limits<Real>::denorm_min());
        EXPECT_EQ(integrals[3][0], -std::numeric_limits<Real>::denorm_min());
    }
}

TEST(PlanarMaterialComponentBalance, ReportsRepresentableSubnormalLossAndRejectsNonzeroUnderflow)
{
    auto edge = seed(3, {{{.75, .5, 0}, {1., .5, 0}, {.75, .75, 0}}});
    edge.source_parent_global_id = 1;
    for (auto& xi : edge.source_coordinates) xi = {xi[0] + xi[1] - 1, 1 - xi[0], 0};
    const auto b = comparePartitions({edge}, shift(std::ldexp(1., -536), 0));
    const auto& cap = b.sources.begin()->second.outside_image;
    const auto least = std::numeric_limits<Real>::denorm_min();
    EXPECT_EQ(cap.area, 2 * least);
    EXPECT_EQ(cap.first[0], 2 * least);
    EXPECT_EQ(cap.first[1], least);
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() <= 2) {
        EXPECT_THROW((void)step({edge}, shift(std::ldexp(1., -537), 0), comm, 0, false), std::exception);
    }
}

/// The two owner triangles of the square, joined across the shared diagonal into one
/// component, mapped onto themselves. Calls run(old, source, now, target, motion, mesh).
template<class Run>
void mapTwoOwnersOntoThemselves(const CollectiveCommunicator& comm, Run run)
{
    const auto native = square(comm, 0, false);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> seeds;
    auto lower = seed(1, {{{0,0,0}, {1,0,0}, {0,1,0}}});
    auto upper = seed(2, {{{1,0,0}, {1,1,0}, {0,1,0}}});
    upper.source_parent_global_id = 1;
    upper.source_coordinates = lower.source_coordinates;
    lower.interface_edges[1] = upper.interface_edges[2] = 0;
    if (!comm.isParallel() || comm.rank() == 0) seeds.push_back(lower);
    if (!comm.isParallel() || comm.rank() == 1) seeds.push_back(upper);
    const auto old = buildDistributedPlanarMaterialCut(epoch(1), mesh, seeds, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto motion = old.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
    const auto now = buildDistributedPlanarMaterialCut(epoch(2), mesh, motion, comm);
    const auto target = dofs::buildPlanarMaterialP1Layout(now, mesh, comm);
    run(old, source, now, target, motion, mesh);
}

TEST(PlanarMaterialComponentBalance, SumsBothOwnersBeforeConvertingAFieldIntegral)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    mapTwoOwnersOntoThemselves(comm, [&](const auto& old, const auto& source, const auto& now, const auto& target,
                                         const auto& motion, const auto& mesh) {
        const Real least = std::numeric_limits<Real>::denorm_min();
        const auto constant = [=](GlobalIndex, std::size_t) { return least; };
        const auto measure = [&](const PlanarMaterialTransferFields& fields) {
            return measurePlanarMaterialFieldBalance(old, source, now, target, motion, mesh, mesh, 1., fields, comm);
        };
        // The two parent cells each cover 1/2. Separately rounded, both
        // contributions would equal zero by the even tie rule.
        const auto balance = measure({1, 1, constant, constant});
        ASSERT_EQ(balance.integrals.size(), 1u);
        EXPECT_EQ(balance.geometry.targets.begin()->second.area, 1.);
        EXPECT_EQ(balance.integrals.begin()->second.front(), (std::array<Real, 2>{least, least}));
        EXPECT_THROW((void)measure({1, .5, constant, constant}), std::range_error);
        const auto invalid = [&](GlobalIndex, std::size_t) {
            return comm.rank() == 0 ? std::numeric_limits<Real>::infinity() : 0.;
        };
        EXPECT_ANY_THROW((void)measure({1, 1, constant, invalid}));
        if (comm.isParallel()) {
            EXPECT_ANY_THROW((void)measure({1, Real(1 + comm.rank()), constant, constant}));
        }
    });
}

// Neutral texts of the interval overload.
constexpr PlanarMaterialFieldBalanceTexts kIntervalTexts{"interval words", "interval refused"};

TEST(PlanarMaterialComponentBalance, TheIntervalOverloadStampsTheBalanceOfItsMap)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    mapTwoOwnersOntoThemselves(comm, [&](const auto& old, const auto& source, const auto& now, const auto& target,
                                         const auto& motion, const auto& mesh) {
        const PlanarMaterialTransferFields fields{2, 2.5,
            [](GlobalIndex row, std::size_t c) { return static_cast<Real>(row) + static_cast<Real>(c); },
            [](GlobalIndex row, std::size_t c) { return static_cast<Real>(2 * c) - static_cast<Real>(row); }};
        // The map's duration need not equal the difference of the two rounded stamps.
        const Real start = .5, end = .75, elapsed = std::nextafter(.25, 1.);
        const auto bare =
            measurePlanarMaterialFieldBalance(old, source, now, target, motion, mesh, mesh, elapsed, fields, comm);
        const auto stamped = measurePlanarMaterialFieldBalance(old, source, now, target, motion, mesh, mesh, start,
                                                               end, elapsed, fields, kIntervalTexts, comm);
        EXPECT_EQ(bare.start_time, 0.);
        EXPECT_EQ(bare.end_time, 0.);
        EXPECT_EQ(bare.map_elapsed, 0.);
        EXPECT_EQ(stamped.start_time, start);
        EXPECT_EQ(stamped.end_time, end);
        EXPECT_EQ(stamped.map_elapsed, elapsed);
        // The same doubles: integrals[channel][0 | 1] are the channel's departure and arrival.
        EXPECT_EQ(stamped.geometry, bare.geometry);
        EXPECT_EQ(stamped.integrals, bare.integrals);
        ASSERT_EQ(stamped.integrals.size(), 1u);
        EXPECT_EQ(stamped.integrals.begin()->second.size(), 2u);
    });
}

TEST(PlanarMaterialComponentBalance, TheIntervalOverloadRefusesDisagreeingOrInvalidWordsWithTheCallersText)
{
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
#else
    const CollectiveCommunicator comm;
#endif
    if (comm.size() > 2) GTEST_SKIP();
    mapTwoOwnersOntoThemselves(comm, [&](const auto& old, const auto& source, const auto& now, const auto& target,
                                         const auto& motion, const auto& mesh) {
        const auto one = [](GlobalIndex, std::size_t) { return Real(1); };
        // words = {start, end, elapsed, scale}
        const auto outcome = [&](const std::array<Real, 4>& words) -> std::string {
            try {
                const auto balance = measurePlanarMaterialFieldBalance(
                    old, source, now, target, motion, mesh, mesh, words[0], words[1], words[2],
                    {1, words[3], one, one}, kIntervalTexts, comm);
                return "measured " + std::to_string(balance.integrals.size());
            } catch (const std::invalid_argument& refusal) {
                return refusal.what();
            }
        };
        const Real infinity = std::numeric_limits<Real>::infinity();
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        EXPECT_EQ(outcome({.5, .75, .25, 1.}), "measured 1");
        EXPECT_EQ(outcome({.5, .5, .25, 2.}), "measured 1");
        for (const auto& words : std::vector<std::array<Real, 4>>{
                 {.75, .5, .25, 1.}, {nan, .75, .25, 1.}, {.5, nan, .25, 1.}, {-infinity, .75, .25, 1.},
                 {.5, infinity, .25, 1.}, {.5, .75, .25, 0.}, {.5, .75, .25, -1.}, {.5, .75, .25, nan},
                 {.5, .75, .25, infinity}})
            EXPECT_EQ(outcome(words), "interval refused")
                << words[0] << ' ' << words[1] << ' ' << words[2] << ' ' << words[3];
        if (comm.isParallel()) {
            // One word at a time differs between the ranks: the report names the agreement
            // text and every rank throws the caller's text.
            const Real rank = comm.rank();
            for (std::size_t i = 0; i < 4; ++i) {
                std::array<Real, 4> words{.5, .75, .25, 1.};
                words[i] += rank;
                testing::internal::CaptureStderr();
                const auto refused = outcome(words);
                const auto report = testing::internal::GetCapturedStderr();
                EXPECT_EQ(refused, "interval refused") << i;
                EXPECT_NE(report.find("context='interval words'"), std::string::npos) << report;
            }
        }
    });
}

TEST(PlanarMaterialComponentBalance, CurvedClippingIsInvariantUnderReorderedOwnerCorners)
{
    constexpr Real dt = .5;
    const auto curve = [](const Triangle& t) {
        Coordinates initial{}, final{};
        for (std::size_t j = 0; j < 3; ++j) {
            const auto x = t.departure[j][0];
            initial[j] = {0, .5 * (x - .25), 0};
            final[j] = {2 * (x + .25) / dt, -initial[j][1], 0};
        }
        return t.withLinearRateInTime(dt, initial, final);
    };
    const auto reference = step({large}, curve, {}, 0, false, false, dt);
    EXPECT_EQ(step({large}, curve, {}, 0, false, true, dt, true), reference);
#if FE_HAS_MPI
    const CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() == 2) {
        for (int halo : {0, 1})
            for (bool reverse : {false, true})
                for (bool permute : {false, true})
                    EXPECT_EQ(step({large}, curve, comm, halo, reverse, true, dt, permute), reference);
    }
#endif
    const auto& source = reference.sources.begin()->second;
    moments(source.outside_departure, 9./128, 9./256, 27./1024);
    moments(source.outside_image, 9./64, 45./256, 27./512);
    EXPECT_EQ(source.integrated_area_change, 1./8);
    EXPECT_EQ(reference.transfers.begin()->second.integrated_area_change, 7./128);
}

TEST(PlanarMaterialComponentBalance, AccumulatesManyUnrelatedChartDenominators)
{
    using interfaces::detail::PlanarMaterialIntegralSum;
    using interfaces::detail::PlanarRational;
    using boost::multiprecision::cpp_int;
    PlanarMaterialIntegralSum even, odd;
    constexpr int count = 900;
    for (int i = 0; i < count; ++i) {
        const cpp_int d = (cpp_int(1) << (100 + i % 47)) + 2*i + 1;
        (i % 2 ? odd : even).add(PlanarRational(3*d + i + 1, d));
    }
    std::vector<std::uint64_t> packet;
    odd.pack(packet);
    std::span<const std::uint64_t> words(packet);
    even.unpack(words);
    EXPECT_TRUE(words.empty());
    // Each positive remainder is at most count / 2^100. Their sum is
    // below half an ulp of 3*count, also after the exact negative scale.
    EXPECT_EQ(even.value(), 3*count);
    EXPECT_EQ(even.value(-2), -6*count);
}

TEST(PlanarMaterialComponentBalance, ResolvesAmbiguousBoundsWithExactCancellation)
{
    using interfaces::detail::PlanarRational;
    using boost::multiprecision::cpp_int;
    interfaces::detail::PlanarMaterialIntegralSum sum;
    for (int i = 0; i < 8; ++i) {
        const cpp_int p = (cpp_int(1) << 75) + 4*i + 1;
        sum.add(PlanarRational(1, p));
        sum.add(PlanarRational(-1, p + 1));
        sum.add(PlanarRational(-1, p * (p + 1)));
    }
    EXPECT_EQ(sum.value(), 0);
    const Real least = std::numeric_limits<Real>::denorm_min();
    sum.add(PlanarRational(1, 2));
    EXPECT_THROW((void)sum.value(least), std::range_error);
    sum.add(PlanarRational(1, cpp_int(1) << 1200));
    EXPECT_EQ(sum.value(least), least);
    EXPECT_EQ(sum.value(-least), -least);
}

} // namespace
} // namespace svmp::FE::systems
#endif
