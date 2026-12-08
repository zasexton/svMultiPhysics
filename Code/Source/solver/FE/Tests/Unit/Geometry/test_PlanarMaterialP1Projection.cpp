/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH && defined(FE_HAS_EIGEN)
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialP1Projection.h"

#include <bit>
#include <limits>

namespace svmp::FE::systems
{
namespace
{
using Point = std::array<Real, 3>;
using Triangle = interfaces::PlanarTriangleCoordinates;
using dofs::buildPlanarMaterialP1Layout;
using interfaces::buildPlanarMaterialCut;

std::shared_ptr<svmp::Mesh> squareMesh()
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, {0, 1, 2, 1, 3, 2}, {tri, tri});
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

interfaces::CutInterfaceDomainRequest epoch(std::uint64_t revision)
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "history";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("history", 1, revision);
    r.interface_marker = 92;
    r.quadrature_order = 3;
    return r;
}

interfaces::PlanarMaterialTriangle patch(std::uint64_t id, Triangle vertices)
{
    interfaces::PlanarMaterialTriangle t;
    t.source_parent_global_id = 0;
    t.source_region = id;
    t.source_coordinates = t.departure = t.arrival = vertices;
    t.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
    return t;
}

TEST(PlanarMaterialP1Projection, SeparateRegionsRetainAllChannelsIncludingAStationaryPatch)
{
    auto native = squareMesh();
    assembly::MeshAccess mesh(*native);
    const auto a = patch(1, {{{0, 0, 0}, {.25, 0, 0}, {0, .5, 0}}});
    const auto b = patch(2, {{{.5, 0, 0}, {.75, 0, 0}, {.5, .25, 0}}});
    const auto old = buildPlanarMaterialCut(epoch(1), mesh, std::array{a, b});
    const auto source = buildPlanarMaterialP1Layout(old, mesh);
    ASSERT_EQ(source.numRows(), 6);
    const auto first = old.overlaps.front().target_region;
    std::vector<Real> accepted(6 * 5);
    const std::array<Real, 5> moving{2, -3, 0.75, -8, 10}, stationary{0, 0, -2, 4, 7};
    for (const auto& o : old.overlaps) {
        const auto& values = o.target_region == first ? moving : stationary;
        for (auto row : source.volumeRows(0, o.target_region))
            std::copy(values.begin(), values.end(), accepted.begin() + 5 * row);
    }
    const auto moved = old.mapVertices(mesh, [&](const auto& r, const Point&, Point x) {
        if (r.stable_id == first)
            x[1] += .0625;
        return x;
    });
    auto now = buildPlanarMaterialCut(epoch(2), mesh, moved);
    const auto target = buildPlanarMaterialP1Layout(now, mesh);
    const auto projected = projectPlanarMaterialP1(source, target, now, mesh, accepted, 5, 2);
    ASSERT_EQ(projected.size(), 30u);
    for (const auto& o : now.overlaps)
        for (auto row : target.volumeRows(0, o.target_region))
            for (std::size_t k = 0; k < 5; ++k)
                EXPECT_EQ(projected[5 * static_cast<std::size_t>(row) + k],
                          (o.source_region == first ? moving : stationary)[k]);
    now.overlaps.pop_back();
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, accepted, 5, 2), std::exception);
}

TEST(PlanarMaterialP1Projection, DistinctJacobiansAndOldDensityPreserveAllMergedTestMoments)
{
    auto native = squareMesh();
    assembly::MeshAccess mesh(*native);
    const auto a = patch(1, {{{0, 0, 0}, {.25, 0, 0}, {0, .5, 0}}});
    const auto b = patch(2, {{{.5, 0, 0}, {1, 0, 0}, {.5, .5, 0}}});
    const auto old = buildPlanarMaterialCut(epoch(1), mesh, std::array{a, b});
    const auto source = buildPlanarMaterialP1Layout(old, mesh);
    std::vector<Real> values(static_cast<std::size_t>(source.numRows()));
    std::uint64_t id_a = 0, id_b = 0;
    for (const auto& o : old.overlaps) {
        (o.source_region == 1 ? id_a : id_b) = o.target_region;
        for (auto row : source.volumeRows(0, o.target_region))
            values[static_cast<std::size_t>(row)] = o.source_region == 1 ? 2 : -1;
    }
    const auto moved = old.mapVertices(mesh, [&](const auto& r, const Point&, const Point& x) -> Point {
        return r.stable_id == id_a ? Point{2 * x[0], x[1], 0} : Point{.5 - x[1], x[0] + x[1] - .5, 0};
    });
    auto now = buildPlanarMaterialCut(epoch(2), mesh, moved);
    auto target = buildPlanarMaterialP1Layout(now, mesh);
    ASSERT_EQ(target.numRows(), 3);
    const auto result = projectPlanarMaterialP1(source, target, now, mesh, values, 1, 3, {},
        [&](GlobalIndex p, std::uint64_t region, const Point& x) {
            EXPECT_EQ(p, 0);
            EXPECT_TRUE(region == id_a || region == id_b);
            return 1 + 2 * x[0];
        });
    // Analytic integrals on the two target triangles forming [0,1/2]^2.
    // Pushed-forward densities are (1+x)/2 below x+y=1/2 and 1+2(x+y) above.
    const std::array<Real, 3> exact{473218. / 179555, -397682. / 179555, -441062. / 179555};
    const auto& rows = target.volumeRows(0, now.overlaps.front().target_region);
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_NEAR(result[static_cast<std::size_t>(rows[i])], exact[i], 2e-12);
    const Real mass[3][3] = {{43. / 640, 29. / 768, 71. / 1920},
                              {29. / 768, 157. / 3840, 1. / 30},
                              {71. / 1920, 1. / 30, 31. / 768}};
    const std::array<Real, 3> moments{1. / 384, -7. / 96, -29. / 384};
    // The centroid integrates the linear source density exactly on each
    // physical overlap. Recover each incoming mass and its total momentum.
    std::array<Real, 2> incoming_mass{};
    for (const auto& o : now.overlaps) {
        const bool first = o.source_region == id_a;
        EXPECT_DOUBLE_EQ(o.jacobian, first ? 2 : 1);
        Real density_at_centroid = 0;
        for (const auto& p : o.source_coordinates)
            density_at_centroid += (1 + 2 * p[0]) / 3;
        incoming_mass[first ? 0 : 1] += o.source_measure * density_at_centroid;
    }
    EXPECT_NEAR(incoming_mass[0], 7. / 96, 2e-15);
    EXPECT_NEAR(incoming_mass[1], 7. / 24, 2e-15);
    Real momentum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        Real moment = 0;
        for (std::size_t j = 0; j < 3; ++j) {
            moment += mass[i][j] * result[static_cast<std::size_t>(rows[j])];
        }
        EXPECT_NEAR(moment, moments[i], 2e-14);
        momentum += moment;
    }
    EXPECT_NEAR(incoming_mass[0] + incoming_mass[1], 35. / 96, 2e-15);
    EXPECT_NEAR(momentum, 2 * incoming_mass[0] - incoming_mass[1], 5e-14);
    EXPECT_NEAR(momentum, -7. / 48, 5e-14);
    std::vector<Real> large(values.size());
    for (auto row : source.volumeRows(0, id_a))
        large[static_cast<std::size_t>(row)] = std::ldexp(1., 1023);
    // The tiny-density patch carries 2^-55 of the field. B contributes a
    // full-rank matrix even if the quadrature of A silently vanishes.
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, large, 1, 2, {},
        [&](auto, auto region, const auto&) {
            return region == id_a ? std::ldexp(1., -1074) : 1.;
        }), std::range_error);

    // Larger subnormal block entries can survive the cast with only a few
    // reliable bits. They also cannot carry a full-precision field moment.
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, large, 1, 2, {},
        [&](auto, auto region, const auto&) {
            return region == id_a ? std::ldexp(1., -1042) : 1.;
        }), std::range_error);

    ASSERT_EQ(now.overlaps.size(), 2u);
    auto duplicate = now;
    auto& first_overlap = duplicate.overlaps.front();
    auto& second_overlap = duplicate.overlaps.back();
    ASSERT_DOUBLE_EQ(first_overlap.source_measure * first_overlap.jacobian,
                     second_overlap.source_measure * second_overlap.jacobian);
    ASSERT_EQ(first_overlap.target_region, second_overlap.target_region);
    ASSERT_NE(first_overlap.source_region, second_overlap.source_region);
    second_overlap = first_overlap;
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, duplicate, mesh, values, 1, 2),
                 std::invalid_argument);
    // The two source IDs still appear once each in this variant. Only the
    // departure coordinates of one otherwise correctly identified piece change.
    auto different_chart = now;
    different_chart.overlaps.back().source_coordinates = different_chart.overlaps.front().source_coordinates;
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, different_chart, mesh, values, 1, 2),
                 std::invalid_argument);
    // A different traversal of precisely the registered pieces is valid.
    std::reverse(now.overlaps.begin(), now.overlaps.end());
    const auto reordered = projectPlanarMaterialP1(source, target, now, mesh, values, 1, 3, {},
        [](auto, auto, const Point& x) { return 1 + 2 * x[0]; });
    for (std::size_t row = 0; row < result.size(); ++row)
        EXPECT_NEAR(result[row], reordered[row], 2e-12);

    // Dropping only one source leaves all three rows supported, so a
    // nonsingular system alone cannot certify complete material coverage.
    now.overlaps.pop_back();
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, values, 1, 3), std::exception);
}

TEST(PlanarMaterialP1Projection, ResolvesTinyPositiveSupportAndAcceptsACompletelyDryMesh)
{
    auto native = squareMesh();
    assembly::MeshAccess mesh(*native);
    const Real h = std::ldexp(1., -26);
    const auto a = patch(1, {{{0, 0, 0}, {h, 0, 0}, {0, h, 0}}});
    const auto old = buildPlanarMaterialCut(epoch(1), mesh, {&a, 1});
    const auto source = buildPlanarMaterialP1Layout(old, mesh);
    const auto moved = old.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
    const auto now = buildPlanarMaterialCut(epoch(2), mesh, moved);
    const auto target = buildPlanarMaterialP1Layout(now, mesh);
    const std::array<Real, 3> accepted{1, -2 / h, 3 / h};
    auto nonfinite = accepted;
    nonfinite[1] = std::numeric_limits<Real>::quiet_NaN();
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, nonfinite, 1, 2),
                 std::invalid_argument);
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, accepted, 1u << 22, 2),
                 std::length_error);
    const auto result = projectPlanarMaterialP1(source, target, now, mesh, accepted, 1, 2);
    ASSERT_EQ(result.size(), 3u);
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_NEAR(result[i] / accepted[i], 1, 4e-13);
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, accepted, 1, 2, {},
        [](auto, auto, const auto&) { return 0.; }), std::exception);
    const std::array<Real, 3> faint{1e-190, 1e-190, 1e-190};
    // Each cross moment falls below the representable range of the exchanged
    // integral. Returning a field of zeros would silently lose all history.
    EXPECT_THROW((void)projectPlanarMaterialP1(source, target, now, mesh, faint, 1, 2, {},
        [](auto, auto, const auto&) { return 1e-200; }), std::runtime_error);
    // The equally small interior triangle has nearly coincident positive
    // parent basis values. Its unresolved affine mode must be reported.
    const Real d = std::ldexp(1., -35);
    const auto ill = patch(1, {{{.25, .25, 0}, {.25 + d, .25, 0}, {.25, .25 + d, 0}}});
    const auto interior = buildPlanarMaterialCut(epoch(1), mesh, {&ill, 1});
    const auto ill_source = buildPlanarMaterialP1Layout(interior, mesh);
    const auto ill_moved = interior.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
    const auto ill_now = buildPlanarMaterialCut(epoch(2), mesh, ill_moved);
    const auto ill_target = buildPlanarMaterialP1Layout(ill_now, mesh);
    EXPECT_THROW((void)projectPlanarMaterialP1(ill_source, ill_target, ill_now, mesh, accepted, 1, 2),
                 std::runtime_error);
    const auto dry = buildPlanarMaterialCut(epoch(3), mesh, {});
    const auto empty = buildPlanarMaterialP1Layout(dry, mesh);
    EXPECT_TRUE(projectPlanarMaterialP1(empty, empty, dry, mesh, {}, 5, 2).empty());
}

TEST(PlanarMaterialP1Projection, PreservesOrRejectsUniformFieldsAtTheScaledEquationRangeLimit)
{
    const Real side = std::ldexp(1.75, -24);
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, {0, 0, side, 0, 0, side}, {0, 3}, {0, 1, 2}, {tri});
    base->finalize();
    const auto native = svmp::create_mesh(std::move(base));
    const assembly::MeshAccess mesh(*native);
    auto t = patch(1, {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}});
    t.departure = t.arrival = {{{0, 0, 0}, {side, 0, 0}, {0, side, 0}}};
    const auto old = buildPlanarMaterialCut(epoch(1), mesh, {&t, 1});
    const auto source = buildPlanarMaterialP1Layout(old, mesh);
    const auto moved = old.mapVertices(mesh, [](const auto&, const Point&, const Point& x) { return x; });
    const auto now = buildPlanarMaterialCut(epoch(2), mesh, moved);
    const auto target = buildPlanarMaterialP1Layout(now, mesh);
    const Real minimum = std::numeric_limits<Real>::min();
    for (Real value : {minimum, -minimum}) {
        std::vector<Real> result;
        try {
            result = projectPlanarMaterialP1(source, target, now, mesh, std::array{value, value, value}, 1, 2);
        } catch (const std::range_error&) {
            continue;
        }
        ASSERT_EQ(result.size(), 3u);
        for (Real coefficient : result)
            EXPECT_EQ(std::bit_cast<std::uint64_t>(coefficient), std::bit_cast<std::uint64_t>(value));
    }
}
} // namespace
} // namespace svmp::FE::systems
#endif
