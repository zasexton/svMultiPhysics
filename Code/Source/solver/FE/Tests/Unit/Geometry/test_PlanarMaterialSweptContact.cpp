/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialTransport.h"
#include <gtest/gtest.h>

namespace svmp::FE::systems
{
namespace
{
using interfaces::PlanarMaterialTriangle;
using interfaces::PlanarTriangleCoordinates;

// These are disjoint branches of one source region. Only their facing edges
// are exposed. Interior triangulation edges have no interface identity.
PlanarMaterialTriangle branch(bool left, Real gap)
{
    PlanarMaterialTriangle t;
    t.source_parent_global_id = 13;
    t.source_region = 29;
    t.source_simplex = left ? 0 : 1;
    t.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    if (left) t.departure = {{{0, 1, 0}, {0, 0, 0}, {.125, 0, 0}}};
    else t.departure = {{{-gap, 0, 0}, {-gap, 1, 0}, {-gap-.125, 0, 0}}};
    t.arrival = t.departure;
    t.interface_edges[0] = 1 + t.source_simplex;
    return t;
}

PlanarMaterialTriangle move(PlanarMaterialTriangle t, Real elapsed, Real initial, Real final)
{
    PlanarTriangleCoordinates velocity, end_velocity;
    velocity.fill({initial, 0, 0});
    end_velocity.fill({final, 0, 0});
    return t.withLinearVelocityInTime(elapsed, velocity, end_velocity);
}

TEST(PlanarMaterialSweep, AcceleratedBranchTouchesAlthoughTheEndpointChordIsStationary)
{
    const std::array t{branch(true, 1), move(branch(false, 1), 1, 4, -4)};
    ASSERT_EQ(t[1].arrival, t[1].departure);
    const auto hit = firstDistributedPlanarMaterialContact(t, 3, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_TRUE(hit->positive_span);
    EXPECT_EQ(hit->sources[0].parent, hit->sources[1].parent);
    EXPECT_EQ(hit->sources[0].region, hit->sources[1].region);
    EXPECT_NE(hit->sources[0].simplex, hit->sources[1].simplex);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{3.5, 3.5}));
    EXPECT_EQ(hit->step_elapsed, (std::array<Real, 2>{.5, .5}));
}

TEST(PlanarMaterialSweep, BracketsIrrationalQuadraticContactWithAdjacentPhysicalClocks)
{
    // The gap 1/4 - 2s² vanishes at sqrt(1/8).
    const std::array t{branch(true, .25), move(branch(false, .25), 1, 0, 4)};
    const auto hit = firstDistributedPlanarMaterialContact(t, 0, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_TRUE(hit->positive_span);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{0x1.6a09e667f3bccp-2, 0x1.6a09e667f3bcdp-2}));
}

TEST(PlanarMaterialSweep, QuarticOrientationFindsTheFirstTransverseEntry)
{
    // The lower edge runs from (0,0) to (1,s²). The upper vertex
    // (s²,1/8) enters it when s⁴=1/8.
    auto a = branch(true, 0), b = branch(false, 0);
    a.departure = a.arrival = {{{0, 0, 0}, {1, -1, 0}, {1, 0, 0}}};
    b.departure = b.arrival = {{{0, .125, 0}, {.125, 1.125, 0}, {-.125, 1.125, 0}}};
    a.interface_edges = {1, 2, 3};
    b.interface_edges = {4, 5, 6};
    PlanarTriangleCoordinates acceleration{};
    acceleration[2][1] = 2;
    const std::array paths{a.withLinearVelocityInTime(1, {}, acceleration), move(b, 1, 0, 2)};
    const auto hit = firstDistributedPlanarMaterialContact(paths, 0, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_FALSE(hit->positive_span);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{0x1.306fe0a31b715p-1, 0x1.306fe0a31b716p-1}));
}

TEST(PlanarMaterialSweep, SimultaneousSpanCannotResolveAPointEnteringAtAnotherLocation)
{
    auto a = branch(true, .5), b = move(branch(false, .5), 1, 1, 1);
    auto c = a, d = a;
    c.source_simplex = 2; d.source_simplex = 3;
    c.departure = c.arrival = {{{-1, 4, 0}, {1, 4, 0}, {0, 4.5, 0}}};
    d.departure = d.arrival = {{{0, 4.5, 0}, {0, 5.5, 0}, {-.25, 4.5, 0}}};
    PlanarTriangleCoordinates down;
    down.fill({0, -1, 0});
    const std::array paths{a, b, c, d.withLinearVelocityInTime(1, down, down)};
    const auto hit = firstDistributedPlanarMaterialContact(paths, 0, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_FALSE(hit->positive_span);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{.5, .5}));
    EXPECT_EQ(hit->sources[0].simplex, 2);
    EXPECT_EQ(hit->sources[1].simplex, 3);
}

TEST(PlanarMaterialSweep, PhysicalClockAndElapsedClockAreEnclosedIndependently)
{
    const Real offset = std::ldexp(1., -53);
    const Real elapsed = 2*offset;
    const std::array t{branch(true, .5), move(branch(false, .5), elapsed, 1/elapsed, 1/elapsed)};
    const auto hit = firstDistributedPlanarMaterialContact(t, 1, offset, 3*offset, {});
    ASSERT_TRUE(hit);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{1+elapsed, 1+elapsed}));
    EXPECT_EQ(hit->step_elapsed, (std::array<Real, 2>{elapsed, elapsed}));
}

TEST(PlanarMaterialSweep, ExistingSeamAndSeparatingBranchesLeaveTheStepAdmissible)
{
    const std::array seam{branch(true, 0), branch(false, 0)};
    EXPECT_FALSE(firstDistributedPlanarMaterialContact(seam, 0, 0, 1, {}));
    const std::array separate{seam[0], move(seam[1], 1, -1, -2)};
    EXPECT_FALSE(firstDistributedPlanarMaterialContact(separate, 0, 0, 1, {}));
    EXPECT_FALSE(firstDistributedPlanarMaterialContact({}, 0, 0, 1, {}));
}

TEST(PlanarMaterialSweep, OnlyExposedEdgesOfAConnectedSubdividedSourceEnterTheSweep)
{
    std::vector<PlanarMaterialTriangle> t;
    constexpr int n = 32;
    for (int j = 0; j<n; ++j) for (int i = 0; i<n; ++i) {
        const Real x = Real(i)/n, y = Real(j)/n, h = 1./n;
        for (int upper = 0; upper<2; ++upper) {
            auto a = branch(true, 0);
            a.source_simplex = static_cast<LocalIndex>(t.size());
            if (upper) {
                a.departure = {{{x+h, y+h, 0}, {x, y+h, 0}, {x+h, y, 0}}};
                a.interface_edges = {j+1 == n ? 3u : 0u, 0u, i+1 == n ? 4u : 0u};
            } else {
                a.departure = {{{x, y, 0}, {x+h, y, 0}, {x, y+h, 0}}};
                a.interface_edges = {j == 0 ? 1u : 0u, 0u, i == 0 ? 2u : 0u};
            }
            a.arrival = a.departure;
            t.push_back(std::move(a));
        }
    }
    EXPECT_FALSE(firstDistributedPlanarMaterialContact(t, 0, 0, 1, {}));
}
}
}
