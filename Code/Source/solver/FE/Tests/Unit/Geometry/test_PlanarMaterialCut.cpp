/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/CutIntegrationContext.h"
#include "Assembly/CutFieldDofMaps.h"
#include "Assembly/FunctionalAssembler.h"
#include "Assembly/StandardAssembler.h"
#include "Assembly/TimeIntegrationContext.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#endif
#include "Forms/FormExpr.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Math/DenseLinearAlgebra.h"
#include "Spaces/H1Space.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/SystemCollectives.h"
#include "Systems/PlanarMaterialP1VertexTrace.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <vector>

namespace
{
namespace FE = svmp::FE;
namespace I = FE::interfaces;
using Side = FE::geometry::CutIntegrationSide;
using Point = std::array<FE::Real, 3>;
using Triangle = std::array<Point, 3>;

I::PlanarMaterialTriangle material(Triangle triangle, std::uint64_t region)
{
    I::PlanarMaterialTriangle source;
    source.source_parent_global_id = 0;
    source.source_region = region;
    source.source_coordinates = triangle;
    source.departure = triangle;
    source.arrival = triangle;
    source.interface_edges = {region * 3, region * 3 + 1, region * 3 + 2};
    return source;
}

I::CutInterfaceDomainRequest request()
{
    I::CutInterfaceDomainRequest r;
    r.generated_domain_id = "carried-region";
    r.source = I::LevelSetInterfaceSource::fromEvaluator("carried-region", 1, 2);
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

TEST(PlanarMaterialCut, NativeFormsMeasureAnEnclosedShearedInterface)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto source = material({{{.2, .2, 0}, {.4, .2, 0}, {.2, .4, 0}}}, 11);
    for (auto& x : source.arrival)
        x[0] += x[1] / 2;
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&source, 1});
    const auto snapshot =
        I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator, "carried-region");
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    FE::assembly::FunctionalAssembler assembler;
    auto dofs = FE::forms::test::createSingleTriangleDofMap();
    FE::spaces::H1Space space(FE::ElementType::Triangle3, 1);
    assembler.setMesh(mesh);
    assembler.setDofMap(dofs);
    assembler.setSpace(space);
    const auto one = FE::forms::FormExpr::constant(1);
    const auto position = FE::forms::FormExpr::coordinate();
    const auto x = position.component(0);
    const auto y = position.component(1);
    const auto nx = FE::forms::FormExpr::normal().component(0);
    const auto negative = FE::forms::CutVolumeSide::Negative;
    const auto positive = FE::forms::CutVolumeSide::Positive;
    const auto marker = request().interface_marker;
    std::vector<FE::forms::FormExpr> forms{one.dCutVolume(marker, negative),
                                           one.dCutVolume(marker, positive),
                                           x.dCutVolume(marker, negative),
                                           y.dCutVolume(marker, negative),
                                           one.dI(marker),
                                           (x * nx).dI(marker)};
    const auto values = FE::systems::evaluateFunctionalForms(assembler, forms, &context,
                                                             FE::systems::CollectiveCommunicator{});
    ASSERT_EQ(values.size(), 6u);
    EXPECT_NEAR(values[0].value, .02, 2e-13);
    EXPECT_NEAR(values[1].value, .48, 2e-13);
    EXPECT_NEAR(values[2].value, .02 * .4, 2e-13);
    EXPECT_NEAR(values[3].value, .02 * 4 / 15, 2e-13);
    EXPECT_NEAR(values[4].value, (1 + std::sqrt(5.)) / 5, 2e-13);
    EXPECT_NEAR(values[5].value, .02, 2e-13);
    ASSERT_EQ(cut.overlaps.size(), 1u);
    const auto& patch = cut.overlaps.front();
    EXPECT_EQ(patch.source_region, 11u);
    EXPECT_DOUBLE_EQ(patch.jacobian, 1);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(patch.target_coordinates[i][0],
                    patch.source_coordinates[i][0] + patch.source_coordinates[i][1] / 2, 1e-14);
        EXPECT_DOUBLE_EQ(patch.target_coordinates[i][1], patch.source_coordinates[i][1]);
    }
}

TEST(PlanarMaterialCut, WetCornerTracesOnlyIncludeRegionsTouchingThePhysicalVertex)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto left = material({{{0,0,0}, {.25,.03,0}, {.25,.08,0}}}, 11);
    const auto middle = material({{{.35,.1,0}, {.5,.1,0}, {.4,.2,0}}}, 12);
    const auto upper = material({{{0,0,0}, {.06,.18,0}, {.02,.2,0}}}, 13);
    std::array sources{left, middle, upper};
    const auto one = I::buildPlanarMaterialCut(request(), mesh, std::span(sources).first(2));
    const auto one_corner = one.negativeCornerRegions(0);
    EXPECT_EQ(one_corner[0].size(), 1u);
    EXPECT_TRUE(one_corner[1].empty());
    EXPECT_TRUE(one_corner[2].empty());
    const auto two = I::buildPlanarMaterialCut(request(), mesh, sources);
    const auto two_corner = two.negativeCornerRegions(0);
    ASSERT_EQ(two_corner[0].size(), 2u);
    EXPECT_NE(two_corner[0][0], two_corner[0][1]);
}

TEST(PlanarMaterialCut, AcceleratingAffineChartBindsItsInstantaneousVelocityGradientAndContinuesExactly)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = material({{{.125,.125,0}, {.375,.125,0}, {.125,.375,0}}}, 11);
    constexpr double stage_time = .2, end_time = .3;
    const auto length = [](double t) { return 1. + .3*t + .4*t*t; };
    const auto shear = [](double t) { return .2*t + .35*t*t; };
    const auto velocity = [](double t, const Point& x) { return (.3 + .8*t)*x[0] + (.2 + .7*t)*x[1]; };
    Triangle u0{}, us{};
    for (std::size_t i = 0; i < 3; ++i) {
        u0[i][0] = velocity(0., seed.departure[i]);
        us[i][0] = velocity(stage_time, seed.departure[i]);
    }
    const auto traced = seed.withLinearRateInTime(stage_time, u0, us);
    const auto stage = I::buildPlanarMaterialCut(request(), mesh, {&traced, 1});
    const auto check = [&](const I::PlanarMaterialCut& cut, double t, double source_time, double interval) {
        double area = 0., volume_rate = 0.;
        for (const auto& [rule, points] : cut.trajectoryQuadrature(interval, interval)) {
            for (const auto& p : points) {
                const Point initial{(p.old_position[0] - shear(source_time)*p.old_position[1])/length(source_time),
                                    p.old_position[1], 0.};
                EXPECT_NEAR(p.new_position[0], length(t)*initial[0] + shear(t)*initial[1], 2.e-14);
                EXPECT_NEAR(p.velocity[0], velocity(t, initial), 2.e-14);
                EXPECT_DOUBLE_EQ(p.velocity[1], 0.);
                const double grad_x = (.3 + .8*t) / length(t);
                EXPECT_NEAR(p.velocity_gradient[0][0], grad_x, 2.e-14);
                EXPECT_NEAR(p.velocity_gradient[0][1], .2 + .7*t - grad_x*shear(t), 2.e-14);
                EXPECT_NEAR(p.jacobian, length(t)/length(source_time), 2.e-14);
                area += p.new_weight;
                volume_rate += p.new_weight * (p.velocity_gradient[0][0] + p.velocity_gradient[1][1]);
            }
        }
        FE::assembly::CutIntegrationContext frozen;
        frozen.addLevelSetGeometrySnapshot(I::buildLevelSetGeometrySnapshot(
            cut.domain, {}, {}, mesh, {}, cut.evaluator));
        const auto context = frozen.withPlanarMaterialTrajectory(cut, interval, interval);
        FE::assembly::FunctionalAssembler assembler;
        auto dofs = FE::forms::test::createSingleTriangleDofMap();
        FE::spaces::H1Space space(FE::ElementType::Triangle3, 1);
        assembler.setMesh(mesh);
        assembler.setDofMap(dofs);
        assembler.setSpace(space);
        const auto frame = FE::forms::FormExpr::meshVelocity();
        const auto on_material = [&](const FE::forms::FormExpr& f) {
            return f.dCutVolume(request().interface_marker, FE::forms::CutVolumeSide::Negative);
        };
        const std::array forms{on_material(frame.component(0)), on_material(frame.grad().component(0, 0)),
                               on_material(frame.grad().component(0, 1))};
        const auto integrals = FE::systems::evaluateFunctionalForms(assembler, forms, context.get(),
                                                                    FE::systems::CollectiveCommunicator{});
        const double grad_x = (.3 + .8*t) / length(t);
        EXPECT_NEAR(integrals[0].value, length(t)/32. * velocity(t, {5./24., 5./24., 0.}), 2.e-14);
        EXPECT_NEAR(integrals[1].value, (.3 + .8*t)/32., 2.e-14);
        EXPECT_NEAR(integrals[2].value, length(t)/32. * (.2 + .7*t - grad_x*shear(t)), 2.e-14);
        EXPECT_NEAR(area, length(t)/32., 2.e-14);
        EXPECT_NEAR(volume_rate, (.3 + .8*t)/32., 2.e-14);
    };
    check(stage, stage_time, 0., stage_time);
    EXPECT_THROW((void)stage.trajectoryQuadrature(.1, .1), std::invalid_argument);
    const auto continued = stage.continueTrajectory(mesh, stage_time, end_time);
    const auto endpoint = I::buildPlanarMaterialCut(request(), mesh, continued);
    check(endpoint, end_time, stage_time, end_time-stage_time);
}

TEST(PlanarMaterialCut, RejectsATrajectoryThatFoldsAndReopensBetweenIdenticalEndpoints)
{
    const auto seed = material({{{.125,.125,0}, {.375,.125,0}, {.125,.375,0}}}, 11);
    Triangle u0{}, u1{};
    for (const double slope : {5., 4., 3.99}) {
        SCOPED_TRACE(slope);
        for (std::size_t i = 0; i < 3; ++i) {
            u0[i][0] = -slope * seed.departure[i][0];
            u1[i][0] =  slope * seed.departure[i][0];
        }
        const auto motion = [&] { seed.withLinearRateInTime(1., u0, u1).validate(); };
        if (slope >= 4.) {
            EXPECT_THROW(motion(), std::invalid_argument);
        } else {
            EXPECT_NO_THROW(motion());
        }
    }
}

TEST(PlanarMaterialCut, PointContactKeepsTwoRegionsAndACommonEdgeJoinsThem)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto a = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 11);
    auto point = material({{{.375, .125, 0}, {.625, .125, 0}, {.375, .375, 0}}}, 12);
    std::array sources{a, point};
    const auto count = [](const auto& cut) {
        return std::count_if(cut.domain.volumeRegions().begin(), cut.domain.volumeRegions().end(),
                             [](const auto& r) { return r.side == Side::Negative; });
    };
    const auto at_point = I::buildPlanarMaterialCut(request(), mesh, sources);
    EXPECT_EQ(count(at_point), 2);
    ASSERT_EQ(at_point.overlaps.size(), 2u);
    EXPECT_NE(at_point.overlaps[0].target_region, at_point.overlaps[1].target_region);
    sources[1] = material({{{.375, .125, 0}, {.375, .375, 0}, {.125, .375, 0}}}, 12);
    const auto joined = I::buildPlanarMaterialCut(request(), mesh, sources);
    EXPECT_EQ(count(joined), 1);
    EXPECT_EQ(joined.domain.fragments().size(), 4u);
    ASSERT_EQ(joined.overlaps.size(), 2u);
    EXPECT_EQ(joined.overlaps[0].target_region, joined.overlaps[1].target_region);
    EXPECT_NE(joined.overlaps[0].source_region, joined.overlaps[1].source_region);
}

// The receiving triangle has a kink from (0,0) to (.5,.5).
// The source split ends at (.25,.75). Both charts are positive and conforming.
TEST(PlanarMaterialCut, TrajectoryQuadratureResolvesBothAffineMapsOfAFullWetParent)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const Point a{}, b{1, 0, 0}, c{0, 1, 0}, old_split{.25, .75, 0}, split{.5, .5, 0};
    std::array sources{material({a, b, old_split}, 11), material({a, old_split, c}, 12)};
    sources[0].arrival[2] = sources[1].arrival[1] = split;
    auto cut = I::buildPlanarMaterialCut(request(), mesh, sources);
    std::reverse(sources.begin(), sources.end());
    EXPECT_EQ(cut.trajectorySourceDigest(), I::buildPlanarMaterialCut(request(), mesh, sources).trajectorySourceDigest());
    ASSERT_EQ(cut.overlaps.size(), 2u);
    ASSERT_EQ(cut.overlaps[0].target_region, cut.overlaps[1].target_region);
    std::reverse(cut.overlaps.begin(), cut.overlaps.end());
    constexpr double dt = .5;
    const auto material_rules = cut.trajectoryQuadrature(dt, dt);
    ASSERT_EQ(material_rules.size(), 1u);
    const auto& [rule, points] = material_rules.front();
    EXPECT_FALSE(rule.full_cell_equivalent);
    EXPECT_EQ(rule.provenance.source_stable_id, cut.overlaps.front().target_region);
    ASSERT_EQ(rule.points.size(), points.size());
    std::array<std::array<double, 6>, 2> integrals{};
    double gradient_integral = 0;
    for (std::size_t q = 0; q < points.size(); ++q) {
        const auto& p = points[q];
        const auto x = rule.points[q].parent_coordinate[0], y = rule.points[q].parent_coordinate[1];
        EXPECT_EQ(p.new_position, rule.points[q].parent_coordinate);
        EXPECT_EQ(p.source_parent_global_id, 0);
        EXPECT_EQ(p.source_simplex, 0);
        const bool lower = p.source_region == 11;
        ASSERT_TRUE(lower || p.source_region == 12);
        const Point old = lower ? Point{x - .5 * y, 1.5 * y, 0} : Point{.5 * x, y + .5 * x, 0};
        const Point expected_dx = lower ? Point{0, 1, 0} : Point{1, 0, 0};
        for (std::size_t d = 0; d < 2; ++d) {
            EXPECT_NEAR(p.old_position[d], old[d], 1e-14);
            EXPECT_NEAR(p.source_coordinate[d], old[d], 1e-14);
            EXPECT_NEAR(p.velocity[d], (p.new_position[d] - old[d]) / dt, 1e-14);
            EXPECT_NEAR(p.velocity_gradient[0][d], expected_dx[d], 1e-14);
            EXPECT_NEAR(p.velocity_gradient[1][d], -expected_dx[d], 1e-14);
        }
        const auto scalar = [](double t, const Point& r) { return 2 * t + 3 * r[0] - 4 * r[1]; };
        const Point fluid{.2 + x, .3 - y, 0};
        const double rate = (scalar(dt, p.new_position) - scalar(0, old)) / dt +
                            3 * (fluid[0] - p.velocity[0]) - 4 * (fluid[1] - p.velocity[1]);
        EXPECT_NEAR(rate, 2 + 3 * fluid[0] - 4 * fluid[1], 2e-14);
        EXPECT_NEAR(p.jacobian, lower ? 2. / 3 : 2., 1e-14);
        EXPECT_NEAR(p.new_weight, rule.points[q].weight, 1e-14);
        auto& m = integrals[lower ? 0 : 1];
        m[0] += p.old_weight;
        m[1] += p.old_weight * p.old_position[0];
        m[2] += p.old_weight * p.old_position[1];
        m[3] += p.new_weight;
        m[4] += p.new_weight * x;
        m[5] += p.new_weight * y;
        gradient_integral += p.new_weight * p.velocity_gradient[0][0];
    }
    for (std::size_t i = 0; i < 2; ++i) {
        const double old_area = i ? .125 : .375;
        const std::array expected{old_area, old_area * (i ? .25 : 1.25) / 3,
            old_area * (i ? 1.75 : .75) / 3, .25, .25 * (i ? .5 : 1.5) / 3,
            .25 * (i ? 1.5 : .5) / 3};
        for (std::size_t j = 0; j < expected.size(); ++j)
            EXPECT_NEAR(integrals[i][j], expected[j], 1e-14);
    }
    EXPECT_NEAR(gradient_integral, .25, 1e-14);
    // A single trace extended across the whole parent yields either 0 or .5.
    EXPECT_NEAR(std::abs(gradient_integral - .5 * points.front().velocity_gradient[0][0]), .25, 1e-14);
    EXPECT_THROW((void)cut.trajectoryQuadrature(dt, 2 * dt), std::invalid_argument);
    EXPECT_THROW((void)cut.trajectoryQuadrature(0., 0.), std::invalid_argument);
    EXPECT_THROW((void)cut.trajectoryQuadrature(dt, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    cut.overlaps.back() = cut.overlaps.front();
    EXPECT_THROW((void)cut.trajectoryQuadrature(dt, dt), std::invalid_argument);
}

TEST(PlanarMaterialCut, SnapshotCertifiesASubUlpDrySliverOnItsOwnMeasureScale)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = material({{{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}}}, 11);
    const auto accepted = I::buildPlanarMaterialCut(request(), mesh, {&seed, 1});
    const auto delta = std::ldexp(1., -55);
    const auto images = accepted.mapP1Displacement(mesh, [=](const auto&) {
        return Triangle{{{0., 0., 0.}, {0., 0., 0.}, {0., -delta, 0.}}};
    });
    ASSERT_EQ(images.size(), 1u);
    EXPECT_EQ(images.front().arrival, images.front().departure);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, images);
    const auto& regions = cut.domain.volumeRegions();
    const auto dry = std::find_if(regions.begin(), regions.end(), [](const auto& r) { return r.side == Side::Positive; });
    ASSERT_NE(dry, regions.end());
    EXPECT_DOUBLE_EQ(dry->measure, delta / 2);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    const auto& rules = snapshot->rules();
    const auto saved = std::find_if(rules.begin(), rules.end(), [](const auto& r) {
        return r.reference_rule.kind == FE::geometry::CutQuadratureKind::Volume &&
               r.reference_rule.side == Side::Positive;
    });
    ASSERT_NE(saved, rules.end());
    // Two rounded vertices of the sliver coincide; its phase is still certified by its side.
    EXPECT_TRUE(std::any_of(dry->reference_subcells.begin(), dry->reference_subcells.end(), [](const auto& s) {
        return s.vertices[0] == s.vertices[1] || s.vertices[1] == s.vertices[2] || s.vertices[2] == s.vertices[0];
    }));
    EXPECT_TRUE(saved->moment_certificate.phase_sign_certified);
    const auto& moments = saved->moment_certificate.moments;
    for (const auto& [powers, normalized] : std::vector<std::pair<std::array<int, 3>, double>>{
             {{0, 0, 0}, 1.}, {{1, 0, 0}, 1./3}, {{0, 1, 0}, (2.-delta)/3}, {{2, 0, 0}, 1./6}}) {
        const auto moment = std::find_if(moments.begin(), moments.end(), [&](const auto& m) { return m.exponents == powers; });
        ASSERT_NE(moment, moments.end());
        EXPECT_NEAR(moment->value / dry->measure, normalized, 2.e-14);
    }

    I::LevelSetInterfaceDomain corrupt(cut.domain.request());
    for (const auto& f : cut.domain.fragments()) corrupt.addFragment(f);
    for (auto r : regions) {
        if (r.side == Side::Positive) {
            for (auto& q : r.quadrature_points.mutate()) q.parent_coordinate = q.point = {.5, .5, 0.};
        }
        corrupt.addVolumeRegion(std::move(r));
    }
    try {
        (void)I::buildLevelSetGeometrySnapshot(corrupt, {}, {}, mesh, {}, cut.evaluator);
        FAIL() << "accepted dry quadrature with the correct area and the wrong first moment";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string_view(error.what()).find("polynomial-moment certificate"), std::string_view::npos) << error.what();
    }
}

TEST(PlanarMaterialCut, EachSubcellDeclaresTheSignOfItsSideAndCertifiesThePhaseOfItsRule)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto upper = material({{{.125, .25, 0}, {.5, .375, 0}, {.125, .5, 0}}}, 11);
    const auto lower = material({{{.40625, .34375, 0}, {.21875, .28125, 0}, {.3125, .125, 0}}}, 29);
    const auto tip = material({{{.125, .5, 0}, {.125, .625, 0}, {.0625, .5, 0}}}, 31);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, std::array{upper, lower, tip});
    std::size_t subcells = 0;
    for (const auto& r : cut.domain.volumeRegions()) {
        const double sign = r.side == Side::Negative ? -1. : 1.;
        for (const auto& s : r.reference_subcells) {
            ++subcells;
            EXPECT_TRUE(s.has_represented_signed_values) << r.topology_id;
            EXPECT_EQ(s.represented_signed_values, (std::array<FE::Real, 4>{sign, sign, sign, 0.})) << r.topology_id;
        }
    }
    EXPECT_GT(subcells, 3u);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    std::size_t rules = 0, points = 0;
    for (const auto& r : snapshot->rules()) {
        if (r.reference_rule.kind != FE::geometry::CutQuadratureKind::Volume) continue;
        ++rules;
        EXPECT_TRUE(r.moment_certificate.phase_sign_certified) << r.topology_id;
        points += r.reference_rule.points.size();
    }
    EXPECT_GE(rules, 3u);
    const auto& ledger = snapshot->ledger();
    EXPECT_EQ(ledger.represented_phase_point_count, points);
    EXPECT_EQ(ledger.represented_phase_disagreement_count, 0u);
    EXPECT_EQ(ledger.maximum_represented_phase_disagreement, 0.);
    EXPECT_EQ(ledger.invalid_phase_point_count, 0u);
}

TEST(PlanarMaterialCut, CertifiesATinyTriangleWithinALargerWetRegionIndependently)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const Point a{.125,.25,0}, b{.625,.25,0}, c{.125,.625,0};
    const double height = std::ldexp(1., -48);
    const auto upper = material({a,b,c}, 1);
    const auto lower = material({a,{.125,.25-height,0},b}, 2);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, std::array{upper, lower});
    EXPECT_NO_THROW((void)I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator));
    I::LevelSetInterfaceDomain altered(cut.domain.request());
    for (const auto& f : cut.domain.fragments()) altered.addFragment(f);
    std::size_t changed = 0;
    for (auto r : cut.domain.volumeRegions()) {
        if (r.side == Side::Negative) {
            ASSERT_EQ(r.reference_subcells.size(), 2u);
            for (auto& q : r.quadrature_points.mutate()) {
                if (q.reference_measure_factor == height / 4) {
                    // All points at the triangle centroid retain constants and
                    // linear moments. Its x-squared moment changes.
                    q.point = q.parent_coordinate = {.125 + 1./6, .25 - height/3, 0.};
                    ++changed;
                }
            }
        }
        altered.addVolumeRegion(std::move(r));
    }
    ASSERT_GT(changed, 0u);
    try {
        (void)I::buildLevelSetGeometrySnapshot(altered, {}, {}, mesh, {}, cut.evaluator);
        FAIL() << "accepted a corrupt small simplex inside a larger region";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string_view(error.what()).find("polynomial-moment certificate"), std::string_view::npos) << error.what();
    }
}

TEST(PlanarMaterialCut, DistinguishesSharedObliqueSubsegmentsFromSubUlpGaps)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto upper = material({{{.125,.25,0.}, {.5,.375,0.}, {.125,.5,0.}}}, 11);
    auto lower = material({{{.40625,.34375,0.}, {.21875,.28125,0.}, {.3125,.125,0.}}}, 29);
    for (int traversal : {0, 1}) {
        if (traversal) {
            std::swap(lower.source_coordinates[0], lower.source_coordinates[1]);
            std::swap(lower.departure[0], lower.departure[1]);
            std::swap(lower.arrival[0], lower.arrival[1]);
            std::swap(lower.interface_edges[1], lower.interface_edges[2]);
        }
        for (const double gap : {0., std::ldexp(1., -57)}) {
            I::PlanarTriangleCoordinates shift{};
            for (auto& vertex : shift) vertex[1] = -gap;
            const std::array pieces{upper, lower.withVertexDisplacements(shift)};
            ASSERT_EQ(pieces[1].arrival, lower.arrival);
            const auto cut = I::buildPlanarMaterialCut(request(), mesh, pieces);
            const auto& regions = cut.domain.volumeRegions();
            EXPECT_EQ(std::count_if(regions.begin(), regions.end(), [](const auto& region) {
                return region.side == Side::Negative;
            }), gap == 0. ? 1 : 2);
        }
    }
}

TEST(PlanarMaterialCut, PositiveObliqueSpanBelowOneUlpJoinsTwoCharts)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto upper = material({{{.125,.125,0}, {.375,.375,0}, {.125,.375,0}}}, 11);
    const auto lower = material({{{.4375,.4375,0}, {.375,.375,0}, {.4375,.25,0}}}, 29);
    for (const double shift : {0., -std::ldexp(1., -100)}) {
        I::PlanarTriangleCoordinates displacement{};
        for (auto& v : displacement) v = {shift, shift, 0};
        const std::array pieces{upper, lower.withVertexDisplacements(displacement)};
        ASSERT_EQ(pieces[1].arrival, lower.arrival);
        const auto cut = I::buildPlanarMaterialCut(request(), mesh, pieces);
        ASSERT_EQ(cut.overlaps.size(), 2u);
        EXPECT_EQ(cut.overlaps[0].target_region == cut.overlaps[1].target_region, shift < 0);
    }
}

TEST(PlanarMaterialCut, ObliqueSeamKeepsExposedLabelsAndRegionalMoments)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto upper = material({{{.125,.25,0}, {.5,.375,0}, {.125,.5,0}}}, 11);
    const auto lower = material({{{.40625,.34375,0}, {.21875,.28125,0}, {.3125,.125,0}}}, 29);
    const auto tip = material({{{.125,.5,0}, {.125,.625,0}, {.0625,.5,0}}}, 31);
    std::array sources{upper, lower, tip};
    const auto req = request();
    for (int order = 0; order < 2; ++order) {
        const auto cut = I::buildPlanarMaterialCut(req, mesh, sources);
        const auto id = [&](int ordinal) {
            return I::cutVolumeStableId(req.interface_marker, 0, ordinal, Side::Negative, req.source.value_revision);
        };
        // The leftmost component touches the joined triangles at a single point.
        // Exact triangle areas times the mean of their vertices give the first moments.
        std::size_t wet = 0;
        for (const auto& r : cut.domain.volumeRegions()) {
            if (r.side != Side::Negative) continue;
            ++wet;
            const bool tip_region = r.stable_id == id(0);
            EXPECT_EQ(r.stable_id, id(tip_region ? 0 : 1));
            EXPECT_DOUBLE_EQ(r.measure, tip_region ? 1./256 : 33./512);
            EXPECT_DOUBLE_EQ(r.measure * r.centroid[0], tip_region ? 5./12288 : 141./8192);
            EXPECT_DOUBLE_EQ(r.measure * r.centroid[1], tip_region ? 13./6144 : 45./2048);
        }
        EXPECT_EQ(wet, 2u);
        auto tags = cut.interface_edges;
        std::sort(tags.begin(), tags.end());
        EXPECT_EQ(tags, (std::vector<std::uint64_t>{33,33,34,35,88,89,93,94,95}));
        ASSERT_EQ(cut.interface_edges.size(), cut.domain.fragments().size());
        for (std::size_t i = 0; i < cut.interface_edges.size(); ++i) {
            const auto& f = cut.domain.fragments()[i];
            ASSERT_TRUE(f.volume_incidence);
            EXPECT_EQ(f.volume_incidence->negative, id(cut.interface_edges[i] >= 93 ? 0 : 1));
        }
        std::reverse(sources.begin(), sources.end());
    }
}

TEST(PlanarMaterialCut, RejectsInvalidReferenceJacobiansFromAnAffineTriangleProducer)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = material({{{.125,.125,0.}, {.375,.125,0.}, {.125,.375,0.}}}, 11);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&seed, 1});
    for (const double bad : {0., -1., std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN(), .25}) {
        I::LevelSetInterfaceDomain altered(cut.domain.request());
        for (const auto& f : cut.domain.fragments()) altered.addFragment(f);
        for (auto r : cut.domain.volumeRegions()) {
            if (r.side == Side::Negative) {
                ASSERT_EQ(r.reference_subcells.size(), 1u);
                ASSERT_TRUE(r.reference_subcells.front().reference_jacobian.has_value());
                r.reference_subcells.front().reference_jacobian = bad;
            }
            altered.addVolumeRegion(std::move(r));
        }
        EXPECT_THROW((void)I::buildLevelSetGeometrySnapshot(altered, {}, {}, mesh, {}, cut.evaluator), std::invalid_argument);
    }
}

TEST(PlanarMaterialCut, SubnormalDryAreaRetainsItsRepresentableGeometricMoments)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = material({{{0.,0.,0.},{1.,0.,0.},{0.,1.,0.}}}, 11);
    const auto full = I::buildPlanarMaterialCut(request(), mesh, {&seed, 1});
    const auto delta = std::ldexp(1., -1066);
    const auto images = full.mapP1Displacement(mesh, [=](const auto&) {
        return Triangle{{{0.,0.,0.}, {0.,0.,0.}, {0.,-delta,0.}}};
    });
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, images);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    for (const auto& r : snapshot->rules()) {
        if (r.reference_rule.kind != FE::geometry::CutQuadratureKind::Volume ||
            r.reference_rule.side != Side::Positive) continue;
        const auto& moments = r.moment_certificate.moments;
        ASSERT_EQ(moments.size(), 6u);
        for (const auto& m : moments) {
            if (m.exponents == std::array{0,0,0}) { EXPECT_EQ(m.value, delta / 2); }
            if (m.exponents == std::array{1,0,0}) { EXPECT_EQ(m.value, delta / 6); }
            if (m.exponents == std::array{2,0,0}) { EXPECT_EQ(m.value, delta / 12); }
        }
        return;
    }
    FAIL() << "missing subnormal dry volume rule";
}

TEST(PlanarMaterialCut, OrdinaryAffineVolumeCertificatesRejectCollapsedSourceVertices)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto req = request();
    req.implicit_quadrature_backend = "LinearCorner";
    req.implicit_geometry_mode = "LinearCorner";
    I::LevelSetInterfaceDomain valid(req);
    I::appendLinearLevelSetCellCut2D(valid, {.parent_cell = 0, .element_type = FE::ElementType::Triangle3,
        .node_coordinates = {{0.,0.,0.},{1.,0.,0.},{0.,1.,0.}}, .level_set_values = {-.5,.5,.5}});
    I::LevelSetGeometryScalarEvaluator field;
    field.value = [](auto, const Point& x, const auto&) { return x[0] + x[1] - .5; };
    field.reference_gradient = [](auto, const Point&, const auto&) { return Point{1., 1., 0.}; };
    EXPECT_NO_THROW((void)I::buildLevelSetGeometrySnapshot(valid, {}, {}, mesh, {}, field));
    I::LevelSetInterfaceDomain collapsed(req);
    for (const auto& f : valid.fragments()) collapsed.addFragment(f);
    for (auto r : valid.volumeRegions()) {
        if (r.side == Side::Negative) {
            ASSERT_EQ(r.reference_subcells.size(), 1u);
            r.reference_subcells[0].vertices[1] = r.reference_subcells[0].vertices[0];
        }
        collapsed.addVolumeRegion(std::move(r));
    }
    try {
        (void)I::buildLevelSetGeometrySnapshot(collapsed, {}, {}, mesh, {}, field);
        FAIL() << "accepted a collapsed ordinary source triangle";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string_view(error.what()).find("degenerate reference simplex"), std::string_view::npos) << error.what();
    }
}

TEST(PlanarMaterialCut, TrajectoryQuadratureUsesTheExactImageWhenItsRoundedChartIsSingular)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = material({{{.125, .125, 0}, {.375, .1875, 0}, {.125, .375, 0}}}, 11);
    const auto accepted = I::buildPlanarMaterialCut(request(), mesh, {&seed, 1});
    // x_new = .5 + 2^-54 x_old. The original y coordinates are distinct,
    // so all three boundary segments still have a representable length.
    const auto moved = accepted.mapP1Displacement(mesh, [](const auto&) {
        return Triangle{{{.5, 0, 0}, {std::nextafter(-.5, 0.), 0, 0}, {.5, 0, 0}}};
    });
    ASSERT_EQ(moved.size(), 1u);
    for (const auto& x : moved.front().arrival)
        EXPECT_EQ(x[0], .5);
    ASSERT_FALSE(moved.front().source_chart_words.empty());
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, moved);
    const auto wider = accepted.mapP1Displacement(mesh, [](const auto&) {
        return Triangle{{{.5, 0, 0}, {std::nextafter(std::nextafter(-.5, 0.), 0.), 0, 0}, {.5, 0, 0}}};
    });
    ASSERT_EQ(wider.size(), 1u);
    EXPECT_EQ(wider.front().arrival, moved.front().arrival);
    EXPECT_EQ(wider.front().departure, moved.front().departure);
    EXPECT_EQ(wider.front().source_coordinates, moved.front().source_coordinates);
    EXPECT_NE(wider.front().source_chart_words, moved.front().source_chart_words);
    EXPECT_NE(cut.trajectorySourceDigest(), I::buildPlanarMaterialCut(request(), mesh, wider).trajectorySourceDigest());
    const auto rules = cut.trajectoryQuadrature(1., 1.);
    ASSERT_EQ(rules.size(), 1u);
    double old_measure = 0, new_measure = 0;
    const double scale = std::ldexp(1., -54);
    for (const auto& p : rules.front().points) {
        EXPECT_DOUBLE_EQ(p.jacobian, scale);
        EXPECT_DOUBLE_EQ(p.velocity_gradient[0][0], 1. - 1. / scale);
        EXPECT_DOUBLE_EQ(p.velocity_gradient[0][1], 0.);
        EXPECT_NEAR(p.velocity[0], .5 - p.old_position[0], 1e-15);
        old_measure += p.old_weight;
        new_measure += p.new_weight;
    }
    EXPECT_NEAR(old_measure, .03125, 1e-15);
    EXPECT_NEAR(new_measure / scale, .03125, 1e-15);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    const auto wet = std::find_if(snapshot->rules().begin(), snapshot->rules().end(), [](const auto& r) {
        return r.reference_rule.kind == FE::geometry::CutQuadratureKind::Volume && r.reference_rule.side == Side::Negative;
    });
    ASSERT_NE(wet, snapshot->rules().end());
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume / scale, .03125, 2.e-16);
    for (const auto& moment : wet->moment_certificate.moments) {
        if (moment.exponents == std::array{1, 0, 0}) {
            EXPECT_NEAR(moment.value / (scale * .03125), .5, 2.e-15);
        }
        if (moment.exponents == std::array{0, 1, 0}) {
            EXPECT_NEAR(moment.value / (scale * .03125), 11./48, 2.e-15);
        }
    }
    auto unresolved = moved;
    unresolved.front().source_chart_words.clear();
    EXPECT_THROW((void)I::buildPlanarMaterialCut(request(), mesh, unresolved), std::invalid_argument);
}

TEST(PlanarMaterialCut, ObliqueWallCrossingRetainsRationalEndpointsInEitherWinding)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    Triangle departure{{{.125, .0625, 0}, {.375, .1875, 0}, {.1875, .3125, 0}}};
    for (int winding = 0; winding < 2; ++winding) {
        const auto source = material(departure, 11);
        Triangle shift{};
        for (auto& dx : shift) dx[0] = -.25;
        const auto moved = source.withVertexDisplacements(shift);
        const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&moved, 1});
        ASSERT_EQ(cut.overlaps.size(), 1u);
        const auto& overlap = cut.overlaps.front();
        EXPECT_DOUBLE_EQ(overlap.source_measure, 7. / 768.);
        auto corners = overlap.target_coordinates;
        std::sort(corners.begin(), corners.end());
        const Triangle expected{{{0, .125, 0}, {0, 13. / 48., 0}, {.125, .1875, 0}}};
        EXPECT_EQ(corners, expected);
        std::swap(departure[0], departure[1]);
    }
}

TEST(PlanarMaterialCut, ZeroAreaContactCarriesNoVolumeTrajectory)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto t = material({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, 11);
    for (auto& x : t.arrival)
        x[0] += 1.;
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&t, 1});
    EXPECT_TRUE(cut.trajectoryQuadrature(.25, .25).empty());
    t.arrival[1][0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)I::buildPlanarMaterialCut(request(), mesh, {&t, 1}), std::invalid_argument);
}

TEST(PlanarMaterialCut, FrozenTrajectoryValidatesTheSourceAndOnlySuppliesItsOwnMarker)
{
    namespace A = FE::assembly;
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 1);
    auto translated = seed;
    for (auto& x : translated.arrival)
        x[0] += .125;
    const auto moving = I::buildPlanarMaterialCut(request(), mesh, {&translated, 1});
    auto second = request();
    ++second.interface_marker;
    second.generated_domain_id = "stationary";
    const auto stationary = I::buildPlanarMaterialCut(second, mesh, {&seed, 1});
    A::CutIntegrationContext frozen;
    for (const auto* cut : {&stationary, &moving})
        frozen.addLevelSetGeometrySnapshot(I::buildLevelSetGeometrySnapshot(
            cut->domain, {}, {}, mesh, {}, cut->evaluator));
    const auto stage = frozen.withPlanarMaterialTrajectory(moving, .5, .5);
    FE::spaces::H1Space space(FE::ElementType::Triangle3, 1);
    auto dofs = FE::forms::test::createSingleTriangleDofMap();
    A::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dofs);
    assembler.setSpace(space);
    const auto integral = [&](const auto& context, int marker, const FE::forms::FormExpr& expr) {
        const auto form = expr.dCutVolume(marker, FE::forms::CutVolumeSide::Negative);
        return FE::systems::evaluateFunctionalForms(assembler, {&form, 1}, &context,
                                                    FE::systems::CollectiveCommunicator{}).front().value;
    };
    const auto wx = FE::forms::FormExpr::meshVelocity().component(0);
    const auto marker = moving.domain.marker();
    EXPECT_THROW(integral(*stage, second.interface_marker, wx), FE::FEException);
    EXPECT_THROW(integral(*stage, marker, FE::forms::FormExpr::meshAcceleration().component(0)), FE::FEException);
    auto both = stage->withPlanarMaterialTrajectory(stationary, .5, .5);
    EXPECT_NEAR(integral(*both, marker, wx), 1. / 128, 1e-14);
    EXPECT_DOUBLE_EQ(integral(*both, second.interface_marker, wx), 0.);
    auto wrong_source = moving;
    wrong_source.domain.mutableRequest().source.evaluator_id = "another-source";
    EXPECT_THROW((void)both->withPlanarMaterialTrajectory(wrong_source, .5, .5), std::invalid_argument);
    auto changed_map = translated;
    changed_map.departure = changed_map.arrival;
    auto wrong_chart = I::buildPlanarMaterialCut(request(), mesh, {&changed_map, 1});
    // Mixing the public wet domain with a separately built, stationary chart
    // preserves the receiving geometry and all its public region / epoch IDs.
    wrong_chart.domain = moving.domain;
    EXPECT_THROW((void)both->withPlanarMaterialTrajectory(wrong_chart, .5, .5), std::invalid_argument);
    auto stale = *both;
    stale.setExpectedGeneratedSourceValueRevision(marker, 123);
    EXPECT_THROW((void)stale.withPlanarMaterialTrajectory(moving, .5, .5), std::invalid_argument);
    EXPECT_THROW(integral(stale, marker, wx), std::exception);
    EXPECT_NEAR(integral(*both, marker, wx), 1. / 128, 1e-14);
}

TEST(PlanarMaterialCut, StandardFunctionalAssemblyGathersEachConnectedPartsOwnField)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto moving = material({{{.0625, .125, 0}, {.3125, .125, 0}, {.0625, .375, 0}}}, 11);
    const auto resting = material({{{.5, .125, 0}, {.75, .125, 0}, {.5, .375, 0}}}, 12);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, std::array{moving, resting});
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    auto base_storage = std::make_shared<FE::dofs::DofMap>(1, 6, 3);
    auto& base = *base_storage;
    base.setCellDofs(0, std::array<FE::GlobalIndex, 3>{0, 1, 2});
    base.finalize();
    std::vector<FE::assembly::CutFieldDofLayer> layers;
    for (const auto& region : cut.domain.volumeRegions()) {
        if (region.side != Side::Negative)
            continue;
        auto map = std::make_shared<FE::dofs::DofMap>(1, 6, 3);
        const FE::GlobalIndex first = region.centroid[0] < .4 ? 0 : 3;
        map->setCellDofs(0, std::array<FE::GlobalIndex, 3>{first, first + 1, first + 2});
        map->finalize();
        auto& layer = layers.emplace_back(FE::assembly::CutFieldDofLayer{map, {region.stable_id}});
        for (const auto& face : cut.domain.fragments())
            if (face.volume_incidence->negative == region.stable_id)
                layer.rule_sources.push_back(face.stable_id);
    }
    auto maps = std::make_shared<FE::assembly::CutFieldDofMaps>();
    maps->addField(base_storage, std::move(layers));
    context.setFieldDofMaps(maps);
    FE::spaces::H1Space space(FE::ElementType::Triangle3, 1);
    FE::assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setSpace(space);
    assembler.setDofMap(base);
    assembler.setPrimaryField(0);
    assembler.registerFieldBinding({.field = 0, .space = &space, .dof_map = &base});
    assembler.setSolution(std::array<FE::Real, 6>{3, 3, 3, 0, 0, 0});
    const auto field = FE::forms::FormExpr::discreteField(0, space, "T");
    const auto marker = request().interface_marker;
    const std::vector<FE::forms::FormExpr> forms{field.dCutVolume(marker, FE::forms::CutVolumeSide::Negative),
                                                 field.dI(marker)};
    const auto stage = context.withPlanarMaterialTrajectory(cut, .5, .5);
    for (const auto* active : std::array<const FE::assembly::CutIntegrationContext*, 2>{&context, stage.get()}) {
        const auto values = FE::systems::evaluateFunctionalForms(assembler, forms, active,
                                                                 FE::systems::CollectiveCommunicator{});
        ASSERT_EQ(values.size(), 2u);
        EXPECT_NEAR(values[0].value, 3. / 32, 1e-14);
        EXPECT_NEAR(values[1].value, 3 * (.5 + std::sqrt(.125)), 1e-14);
    }
    class Mass final : public FE::assembly::AssemblyKernel
    {
      public:
        FE::assembly::RequiredData getRequiredData() const override
        {
            return FE::assembly::RequiredData::Standard | FE::assembly::RequiredData::SolutionValues;
        }
        void computeCell(const FE::assembly::AssemblyContext& ctx, FE::assembly::KernelOutput& out) override
        {
            for (FE::LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q)
                for (FE::LocalIndex i = 0; i < 3; ++i) {
                    const double w = ctx.integrationWeight(q) * ctx.basisValue(i, q);
                    out.local_vector[i] += w * (ctx.solutionValue(q) - ctx.previousSolutionValue(q));
                    for (FE::LocalIndex j = 0; j < 3; ++j)
                        out.local_matrix[3 * i + j] += w * ctx.trialBasisValue(j, q);
                }
        }
    } mass;
    constexpr FE::GlobalIndex row_offset = 1, col_offset = 7, n = 13;
    std::vector<FE::Real> coefficients(n, 0.), history(n, 0.), expected_matrix(n * n, 0.),
        expected_vector(n, 0.);
    std::fill_n(coefficients.begin() + col_offset, 3, 3.);
    std::fill_n(history.begin() + col_offset, 3, 1.);
    std::fill_n(history.begin() + col_offset + 3, 3, -2.);
    history[col_offset + 5] = -5.;
    for (const auto& overlap : cut.overlaps) {
        const auto block = I::planarMaterialP1Transfer(overlap, 2);
        const std::size_t first = overlap.source_region == moving.source_region ? 0u : 3u;
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) {
                const auto row = row_offset + first + i, col = col_offset + first + j;
                expected_matrix[row * n + col] += block.receiving_mass[3 * i + j];
                expected_vector[row] += block.receiving_mass[3 * i + j] * (coefficients[col] - history[col]);
            }
    }
    // Split each integration rule into equal pieces to exercise ordered threaded insertion.
    FE::assembly::CutIntegrationContext many_rules;
    many_rules.setFieldDofMaps(maps);
    constexpr int subdivisions = 40;
    for (auto rule : cut.domain.volumeQuadratureRules()) {
        if (rule.side != Side::Negative)
            continue;
        for (auto& point : rule.points)
            point.weight /= subdivisions;
        FE::assembly::CutCellAssemblyMetadata metadata;
        metadata.parent_entity = rule.provenance.parent_entity;
        for (int j = 0; j < subdivisions; ++j)
            many_rules.addVolumeRule(metadata, rule);
    }
    class FieldView final : public FE::assembly::DenseSystemView
    {
      public:
        using DenseSystemView::DenseSystemView;
        const void* vectorLayoutHandle() const noexcept override
        {
            return this;
        }
    };
    FieldView current_view(n), history_view(n);
    std::copy(coefficients.begin(), coefficients.end(), current_view.vectorDataMutable().begin());
    std::copy(history.begin(), history.end(), history_view.vectorDataMutable().begin());
    FE::assembly::TimeIntegrationContext time;
    time.dt1 = FE::assembly::TimeDerivativeStencil{1, {1., -1.}};
    for (int mode : {0, 1, 2}) {
        const bool fused = mode != 0;
        const bool threaded = mode == 2;
        SCOPED_TRACE(fused);
        SCOPED_TRACE(threaded);
        FE::assembly::AssemblyOptions options;
        options.num_threads = threaded ? 2 : 1;
        FE::assembly::StandardAssembler native(options);
        native.setRowDofMap(base, row_offset);
        native.setColDofMap(base, col_offset);
        native.setTimeIntegrationContext(&time);
        native.setCurrentSolutionView(&current_view);
        native.setPreviousSolutionView(&history_view);
        FE::assembly::DenseSystemView out(n);
        out.zero();
        const FE::assembly::FusedCellTerm term{.test_space = &space,
                                               .trial_space = &space,
                                               .kernel = &mass,
                                               .row_dof_map = &base,
                                               .col_dof_map = &base,
                                               .row_dof_offset = row_offset,
                                               .col_dof_offset = col_offset,
                                               .matrix_view = &out,
                                               .vector_view = &out,
                                               .assemble_matrix = true,
                                               .assemble_vector = true};
        const auto assembled = fused ? native.assembleCutVolumesFused(mesh, threaded ? many_rules : context,
                                                                      marker, Side::Negative, {&term, 1})
                                     : native.assembleCutVolumes(mesh, context, marker, Side::Negative, space,
                                                                 space, mass, &out, &out, true, true);
        ASSERT_TRUE(assembled.success) << assembled.error_message;
        for (std::size_t i = 0; i < expected_matrix.size(); ++i)
            EXPECT_NEAR(out.matrixData()[i], expected_matrix[i], 1e-14);
        for (std::size_t i = 0; i < expected_vector.size(); ++i)
            EXPECT_NEAR(out.vectorData()[i], expected_vector[i], 1e-14);
    }
}

TEST(PlanarMaterialCut, ContinuesAStageFromItsOwnSupportWithDifferentMapsAcrossAnInternalEdge)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    // Two source triangles make one connected square. The far corner of
    // the second triangle stretches, while the first triangle translates.
    auto a = material({{{.125,.125,0}, {.375,.125,0}, {.125,.375,0}}}, 11);
    auto b = material({{{.375,.125,0}, {.375,.375,0}, {.125,.375,0}}}, 12);
    a.interface_edges[1] = b.interface_edges[2] = 0;
    for (auto* triangle : {&a, &b})
        for (auto& x : triangle->arrival) x[0] += .03125;
    b.arrival[1][1] += .03125;
    const std::array sources{a, b};
    auto req = request();
    const auto stage = I::buildPlanarMaterialCut(req, mesh, sources);
    const auto stage_id = stage.overlaps.front().target_region;
    ASSERT_TRUE(std::all_of(stage.overlaps.begin(), stage.overlaps.end(),
                            [&](const auto& o) { return o.target_region == stage_id; }));
    auto continuation = stage.continueTrajectory(mesh, .125, .25);
    ASSERT_FALSE(continuation.empty());
    for (const auto& piece : continuation) {
        EXPECT_EQ(piece.source_parent_global_id, 0);
        EXPECT_EQ(piece.source_region, stage_id);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& x = piece.departure[i];
            EXPECT_EQ(piece.source_coordinates[i], x);
            EXPECT_DOUBLE_EQ(piece.arrival[i][0], x[0] + .03125);
            // The inverse stage chart of the stretched triangle gives
            // y_stage - y_old = (x_stage + y_stage - 17/32) / 9.
            EXPECT_NEAR(piece.arrival[i][1], x[1] + std::max(0., (x[0] + x[1] - .53125) / 9.), 1.e-15);
        }
    }
    ++req.source.value_revision;
    const auto endpoint = I::buildPlanarMaterialCut(req, mesh, continuation);
    double old_area = 0., new_area = 0.;
    for (const auto& o : endpoint.overlaps) {
        old_area += o.source_measure;
        new_area += o.source_measure * o.jacobian;
    }
    EXPECT_NEAR(old_area, .0625 + .25*.03125/2, 1.e-15);
    EXPECT_NEAR(new_area, .0625 + .25*.0625/2, 1.e-15);
    EXPECT_EQ((std::set<std::uint64_t>(endpoint.interface_edges.begin(), endpoint.interface_edges.end())),
              (std::set<std::uint64_t>{33, 35, 36, 37}));
    EXPECT_THROW((void)stage.continueTrajectory(mesh, 0., .25), std::invalid_argument);
    EXPECT_THROW((void)stage.continueTrajectory(mesh, .125, .0625), std::invalid_argument);
}

TEST(PlanarMaterialCut, ReportsTheDonorOfAContinuedMapThatFoldsInsideItsInterval)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    using Id = I::PlanarMaterialSourceId;
    const Triangle triangle{{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}};
    // Over the stage interval 1/8 the apex rate grows linearly from 0 to -6/5: the stage map keeps its orientation
    // (height 1/4 -> 7/40), and its continuation inverts the triangle by the end 1/4 (height -1/20) but not by 3/16.
    Triangle rest{}, squeeze{};
    squeeze[2][1] = -1.2;
    const auto squeezed = material(triangle, 11).withLinearRateInTime(.125, rest, squeeze);
    // Both legs shorten linearly, to zero at 4/3 and 8/5 of the stage interval: the continuation to twice it ends
    // with the departure's orientation, but folds and reopens inside its interval.
    auto shrunk = material(triangle, 12);
    shrunk.arrival[1][0] = .1875;
    shrunk.arrival[2][1] = .21875;
    for (const auto* source : std::array<const I::PlanarMaterialTriangle*, 2>{&squeezed, &shrunk}) {
        SCOPED_TRACE(source->source_region);
        const auto stage = I::buildPlanarMaterialCut(request(), mesh, {source, 1});
        try {
            (void)stage.continueTrajectory(mesh, .125, .25);
            ADD_FAILURE() << "a folded continued map was returned";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("folds inside its interval"), std::string::npos) << e.what();
        }
        std::vector<Id> origins{{7, 7, 7}}, folded;
        EXPECT_TRUE(stage.continueTrajectory(mesh, .125, .25, &origins, &folded).empty());
        EXPECT_TRUE(origins.empty());
        EXPECT_EQ(folded, (std::vector<Id>{{0, source->source_region, 0}}));
    }
    // A continuation that ends before the fold is returned as before, and reports no donor.
    const auto stage = I::buildPlanarMaterialCut(request(), mesh, {&squeezed, 1});
    std::vector<Id> origins, folded{{7, 7, 7}};
    const auto kept = stage.continueTrajectory(mesh, .125, .1875, &origins, &folded);
    EXPECT_TRUE(folded.empty());
    ASSERT_FALSE(kept.empty());
    EXPECT_EQ(origins.size(), kept.size());
    const auto plain = stage.continueTrajectory(mesh, .125, .1875);
    ASSERT_EQ(plain.size(), kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        EXPECT_EQ(plain[i].arrival, kept[i].arrival);
        EXPECT_EQ(plain[i].source_chart_words, kept[i].source_chart_words);
    }
    auto endpoint = request();
    ++endpoint.source.value_revision;
    EXPECT_NO_THROW((void)I::buildPlanarMaterialCut(endpoint, mesh, kept));
}

TEST(PlanarMaterialCut, TracesTheAcceptedRegionAtEachVertexAndRetainsItsBoundaryIdentity)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto source = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 9);
    const auto accepted = I::buildPlanarMaterialCut(request(), mesh, {&source, 1});
    const auto map = [](const I::CutInterfaceVolumeRegion&, const Point&, const Point& x) {
        return Point{x[0] + .5 * x[1], x[1], x[2]};
    };
    const auto trajectories = accepted.mapVertices(mesh, map);
    ASSERT_EQ(trajectories.size(), 1u);
    auto stage_request = request();
    ++stage_request.source.value_revision;
    const auto trial = I::buildPlanarMaterialCut(stage_request, mesh, trajectories);
    const std::set<std::uint64_t> edges(trial.interface_edges.begin(), trial.interface_edges.end());
    EXPECT_EQ(edges, (std::set<std::uint64_t>{27, 28, 29}));
    ASSERT_EQ(trial.overlaps.size(), 1u);
    EXPECT_EQ(trial.overlaps.front().source_region, accepted.overlaps.front().target_region);
    EXPECT_NE(trial.overlaps.front().target_region, accepted.overlaps.front().target_region);
    for (const auto& fragment : accepted.domain.fragments()) {
        for (const auto& v : fragment.vertices)
            EXPECT_TRUE(v.point[0] == .125 || v.point[0] == .375);
    }
}

TEST(PlanarMaterialCut, AffineRegionalMotionDropsOnlyObsoleteInteriorIntegrationEdges)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const Point a{.125, .125, 0}, b{.625, .125, 0}, c{.125, .625, 0}, center{.25, .25, 0};
    std::array pieces{material({a, b, center}, 1), material({b, c, center}, 2), material({c, a, center}, 3)};
    for (std::size_t i = 0; i < pieces.size(); ++i)
        pieces[i].interface_edges = {i + 1, 0, 0};
    auto cut = I::buildPlanarMaterialCut(request(), mesh, pieces);
    const auto traced = cut.mapP1Displacement(
        mesh, [](const auto&) { return Triangle{{{0, 0, 0}, {0, 0, 0}, {.125, 0, 0}}}; });
    ASSERT_EQ(traced.size(), 1u);
    auto next = request();
    ++next.source.value_revision;
    const auto moved = I::buildPlanarMaterialCut(next, mesh, traced);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(moved.domain, {}, {}, mesh, {}, moved.evaluator);
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume, .125, 1e-14);
    EXPECT_EQ((std::set<std::uint64_t>(moved.interface_edges.begin(), moved.interface_edges.end())),
              (std::set<std::uint64_t>{1, 2, 3}));
    ASSERT_EQ(moved.overlaps.size(), 1u);
    EXPECT_DOUBLE_EQ(moved.overlaps[0].jacobian, 1.);
}

TEST(PlanarMaterialCut, SeedsOnlyTheFreeEdgeFromAnAcceptedNodalCutAtAWall)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto req = request();
    I::LevelSetCellCutInput cell;
    cell.parent_cell = 0;
    cell.element_type = FE::ElementType::Triangle3;
    mesh.getCellCoordinates(0, cell.node_coordinates);
    cell.level_set_values = {-.5, .5, .5};
    auto initial = I::cutLinearLevelSetCell2D(req, cell);
    I::LevelSetInterfaceDomain accepted(req);
    for (auto& piece : initial.volume_regions)
        accepted.addVolumeRegion(std::move(piece));
    for (auto& edge : initial.fragments)
        accepted.addFragment(std::move(edge));
    const auto trajectories = I::mapPlanarMaterialVertices(
        accepted, mesh, [](const auto&, const Point&, const Point& x) { return x; });
    const auto carried = I::buildPlanarMaterialCut(req, mesh, trajectories);
    ASSERT_EQ(carried.domain.fragments().size(), 1u);
    EXPECT_NEAR(carried.domain.fragments().front().measure, std::sqrt(.5), 2e-14);
    const auto snapshot =
        I::buildLevelSetGeometrySnapshot(carried.domain, {}, {}, mesh, {}, carried.evaluator);
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume, .125, 2e-14);
}

TEST(PlanarMaterialCut, RejectsFoldedMapsAndOverlappingMaterial)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto a = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 11);
    auto folded = a;
    std::swap(folded.arrival[1], folded.arrival[2]);
    EXPECT_THROW(I::buildPlanarMaterialCut(request(), mesh, {&folded, 1}), std::invalid_argument);
    a.source_region = 12;
    EXPECT_THROW(I::buildPlanarMaterialCut(request(), mesh, std::array{a, material(a.departure, 11)}),
                 std::invalid_argument);
}

TEST(PlanarMaterialCut, ClassifiesBothSidesOfAFullyWetParentAtItsRoundedHypotenuse)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto full = material({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, 11);
    full.interface_edges = {};
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&full, 1});
    const auto offset = std::ldexp(1., -54);
    ASSERT_EQ(1. + offset, 1.);
    EXPECT_EQ(cut.evaluator.value(0, {1., 0., 0.}, {}), -1.);
    EXPECT_EQ(cut.evaluator.value(0, {1., offset, 0.}, {}), 1.);
    EXPECT_EQ(cut.evaluator.value(0, {offset, 1., 0.}, {}), 1.);
    EXPECT_EQ(cut.evaluator.value(0, {.5, .5, 0.}, {}), -1.);
}

TEST(PlanarMaterialCut, KeepsADryPocketInTheComplementOfAConnectedRegion)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    std::vector<I::PlanarMaterialTriangle> sources;
    const auto rectangle = [&](double x0, double y0, double x1, double y1) {
        sources.push_back(material({{{x0, y0, 0}, {x1, y0, 0}, {x1, y1, 0}}}, sources.size() + 1));
        sources.push_back(material({{{x0, y0, 0}, {x1, y1, 0}, {x0, y1, 0}}}, sources.size() + 1));
    };
    rectangle(.125, .125, .375, .1875);
    rectangle(.125, .3125, .375, .375);
    rectangle(.125, .1875, .1875, .3125);
    rectangle(.3125, .1875, .375, .3125);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, sources);
    EXPECT_DOUBLE_EQ(cut.evaluator.value(0, {.25, .25, 0.}, {}), .0625);
    EXPECT_DOUBLE_EQ(cut.evaluator.value(0, {.25, .15625, 0.}, {}), -.03125);
    EXPECT_DOUBLE_EQ(cut.evaluator.value(0, {.1875, .25, 0.}, {}), 0.);
    std::vector<double> dry;
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side == Side::Positive)
            dry.push_back(r.measure);
        else
            EXPECT_DOUBLE_EQ(r.measure, .046875);
    }
    std::sort(dry.begin(), dry.end());
    EXPECT_EQ(dry, (std::vector<double>{.015625, .4375}));
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    EXPECT_DOUBLE_EQ(snapshot->ledger().owned_unpruned_negative_physical_volume, .046875);
    const auto image = cut.mapP1Displacement(mesh, [](const auto&) { return Triangle{}; });
    const auto recut = I::buildPlanarMaterialCut(request(), mesh, image);
    std::vector<double> still_dry;
    for (const auto& r : recut.domain.volumeRegions()) {
        if (r.side == Side::Positive)
            still_dry.push_back(r.measure);
        else
            EXPECT_DOUBLE_EQ(r.measure, .046875);
    }
    std::sort(still_dry.begin(), still_dry.end());
    EXPECT_EQ(still_dry, dry);
    EXPECT_EQ((std::set<std::uint64_t>(recut.interface_edges.begin(), recut.interface_edges.end())),
              (std::set<std::uint64_t>(cut.interface_edges.begin(), cut.interface_edges.end())));
}

TEST(PlanarMaterialCut, ProjectsAffineHistoryWithArrivingMassOnIndependentParentRegions)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto moving = material({{{.0625, .125, 0}, {.1875, .125, 0}, {.0625, .25, 0}}}, 11);
    const auto resting = material({{{.625, .125, 0}, {.75, .125, 0}, {.625, .25, 0}}}, 12);
    for (auto& x : moving.arrival)
        x[0] = 2 * x[0] + .0625;
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, std::array{moving, resting});
    ASSERT_EQ(cut.overlaps.size(), 2u);
    EXPECT_NE(cut.overlaps[0].target_region, cut.overlaps[1].target_region);
    for (const auto& patch : cut.overlaps) {
        const auto transfer = I::planarMaterialP1Transfer(patch, 3, [](const Point& x) { return 2 + x[0]; });
        // u_old=3+x+y on the moving component, zero on the resting one.
        const bool moves = patch.source_region == 11;
        const std::array<double, 3> old = moves ? std::array<double, 3>{3, 4, 4} : std::array<double, 3>{};
        std::array<double, 3> rhs{};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                rhs[i] += transfer.source_coupling[i * 3 + j] * old[j];
        const auto values =
            FE::math::factor_dense_matrix({transfer.receiving_mass.begin(), transfer.receiving_mass.end()}, 3,
                                          "material projection")
                .solve(rhs);
        // x_old=(x_new-.0625)/2 on the moving component.
        const std::array<double, 3> expected =
            moves ? std::array<double, 3>{2.96875, 3.46875, 3.96875} : std::array<double, 3>{};
        for (std::size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(values[j], expected[j], 4e-12);
        double integrated_mass = 0;
        for (auto value : transfer.receiving_mass)
            integrated_mass += value;
        const auto old_cx = moves ? (.0625 + .1875 + .0625) / 3 : (.625 + .75 + .625) / 3;
        EXPECT_NEAR(integrated_mass, .0078125 * (2 + old_cx), 2e-15);
    }
}

#if SVMP_FE_WITH_MESH
std::shared_ptr<svmp::Mesh> square()
{
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape triangle{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, {0, 1, 2, 1, 3, 2}, {triangle, triangle});
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

// A full-cell rule keeps the parent cell's certificate, and its phase is still checked with the evaluator. The
// values of its subcell depend only on its side, so the record is reused under a new value revision.
TEST(PlanarMaterialCut, ReusesTheFullCellRecordOfARegionWhoseSubcellsDeclareTheirSide)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    const auto full = material({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, 5);
    auto moved = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 7);
    for (auto& x : moved.arrival) {
        x[0] += .5;
        x[1] += .5;
    }
    I::LevelSetGeometrySnapshotReuseCache cache;
    // The previous snapshot stays alive, as the solver keeps it.
    std::shared_ptr<const I::LevelSetGeometrySnapshot> previous;
    for (const std::uint64_t revision : {2u, 3u}) {
        SCOPED_TRACE(revision);
        auto req = request();
        req.source.value_revision = revision;
        const auto cut = I::buildPlanarMaterialCut(req, mesh, std::array{full, moved});
        auto reused = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator,
                                                       req.generated_domain_id, {}, &cache);
        const auto fresh =
            I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator, req.generated_domain_id);
        EXPECT_EQ(I::compareLevelSetGeometrySnapshots(*reused, *fresh), "");
        EXPECT_EQ(cache.lastBuild().full_cell_records_reused, revision == 3u ? 1u : 0u);
        std::size_t full_cells = 0, clipped = 0;
        for (const auto& r : reused->rules()) {
            if (r.reference_rule.kind != FE::geometry::CutQuadratureKind::Volume) continue;
            const bool full_cell = r.reference_rule.full_cell_equivalent;
            ++(full_cell ? full_cells : clipped);
            EXPECT_EQ(r.moment_certificate.phase_sign_certified, !full_cell) << r.topology_id;
        }
        EXPECT_EQ(full_cells, 1u);
        EXPECT_GE(clipped, 2u);
        const auto& ledger = reused->ledger();
        EXPECT_GT(ledger.represented_phase_point_count, 0u);
        EXPECT_EQ(ledger.represented_phase_disagreement_count, 0u);
        EXPECT_EQ(ledger.invalid_phase_point_count, 0u);
        previous = std::move(reused);
    }
}

TEST(PlanarMaterialCut, SeparatesOriginalVertexConvergenceFromInternalConvergence)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    const Point a{.28125, .375, 0}, b{.46875, .375, 0}, c{.09375, .75, 0};
    const Point d{.375, .375, 0}, e{.1875, .5625, 0};
    const auto traced = [&](const Triangle& vertices, std::size_t id, std::array<std::uint64_t, 3> edges) {
        auto source = material(vertices, 7);
        source.source_simplex = id;
        source.interface_edges = edges;
        Triangle initial{}, stage{};
        for (int j = 0; j < 3; ++j) {
            const auto sum = vertices[j][0] + vertices[j][1];
            initial[j][0] = 1.;
            // Implicit stage Y=X+.125*(1+u(Y)); u(y)=1+2*max(0,y.x+y.y-1).
            stage[j][0] = 1. + 2. * std::max(0., sum - .75) / .75;
        }
        return source.withLinearRateInTime(.25, initial, stage);
    };
    const auto field = [&](const I::CutInterfaceVolumeRegion& region) {
        std::vector<Point> nodes;
        mesh.getCellCoordinates(region.parent_cell, nodes);
        Triangle velocities{};
        for (int j = 0; j < 3; ++j)
            velocities[j][0] = 1. + 2.*std::max(0., nodes[j][0]+nodes[j][1]-1.);
        return velocities;
    };
    const auto image = traced({a,b,c}, 0, {21,22,23});
    const auto unsplit = I::buildPlanarMaterialCut(request(), mesh, {&image,1});
    const auto layout = FE::dofs::buildPlanarMaterialP1Layout(unsplit, mesh);
    std::vector<double> regional(layout.numRows()*2, 0.);
    for (const auto& r : unsplit.domain.volumeRegions()) {
        if (r.side != Side::Negative) continue;
        const auto& rows = layout.volumeRows(mesh.getCellGlobalId(r.parent_cell), r.stable_id);
        const auto u = field(r);
        for (int j=0; j<3; ++j) regional[2*rows[j]]=u[j][0];
    }
    const auto vertices=FE::systems::samplePlanarMaterialP1Vertices({&image,1},unsplit,layout,mesh,regional,2,{});
    ASSERT_EQ(vertices,(std::vector<double>{1.,0.,1.25,0.,1.25,0.}));
    EXPECT_DOUBLE_EQ(unsplit.maximumP1TrajectoryRateMismatch(.25, field),3./28.);
    const auto knots = unsplit.trajectoryCorrectionKnots(.25, .01, field);
    ASSERT_FALSE(knots.empty());
    const auto refined = I::refinePlanarMaterialTrajectories({&image,1}, knots);
    ASSERT_GT(refined.size(), 1u);
    const auto same = I::buildPlanarMaterialCut(request(), mesh, refined);
    const auto partitions = FE::dofs::buildPlanarMaterialP1Layout(same,mesh);
    EXPECT_EQ(partitions.canonicalVolumeWords(),layout.canonicalVolumeWords());
    EXPECT_DOUBLE_EQ(same.maximumP1TrajectoryRateMismatch(.25, field), 3./28.);
    const auto traced_values = FE::systems::samplePlanarMaterialP1Vertices(refined,same,partitions,mesh,regional,2,{});
    std::vector<I::PlanarMaterialTriangle> fitted;
    double old_mass=0., split_mass=0.;
    for (const auto& piece: unsplit.overlaps) old_mass+=piece.source_measure;
    for (const auto& piece: same.overlaps) split_mass+=piece.source_measure;
    EXPECT_NEAR(old_mass,split_mass,1.e-16);
    for (std::size_t i=0; i<refined.size(); ++i) {
        Triangle start{}, final{};
        for (std::size_t j=0; j<3; ++j) {
            start[j][0]=1.;
            final[j][0]=traced_values[(3*i+j)*2];
        }
        fitted.push_back(refined[i].withLinearRateInTime(.25,start,final));
    }
    const auto corrected=I::buildPlanarMaterialCut(request(),mesh,fitted);
    EXPECT_NEAR(corrected.maximumP1TrajectoryRateMismatch(.25,field),3./124.,2.e-15);
    const std::array cut_images{traced({a,d,e},0,{21,0,23}), traced({d,b,c},1,{21,22,0}), traced({d,c,e},2,{0,23,0})};
    const auto fitted_motion=I::buildPlanarMaterialCut(request(),mesh,cut_images);
    EXPECT_DOUBLE_EQ(fitted_motion.maximumP1TrajectoryRateMismatch(.25,field),0.);
    double old_area=0.,new_area=0.;
    for (const auto& overlap : unsplit.overlaps) old_area+=overlap.source_measure;
    for (const auto& overlap : fitted_motion.overlaps) new_area+=overlap.source_measure;
    EXPECT_DOUBLE_EQ(old_area,new_area);
}

TEST(PlanarMaterialCut, MeasuresTheLargestVelocityDefectAtNewlyCutVertices)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    auto source = material({{{0., 0., 0.}, {.5, .5, 0.}, {0., .125, 0.}}}, 7);
    for (auto& x : source.arrival) {
        x[0] *= 2.;
        x[1] *= 2.;
    }
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&source, 1});
    // The chart velocity is x/2. Add a continuous P1 tent along the shared
    // diagonal. Its apex lies between the original three material vertices.
    const auto coefficients = [&](const I::CutInterfaceVolumeRegion& region) {
        std::vector<Point> nodes;
        mesh.getCellCoordinates(region.parent_cell, nodes);
        Triangle field{};
        for (std::size_t j = 0; j < 3; ++j) {
            const auto sum = nodes[j][0] + nodes[j][1];
            field[j] = {.5 * nodes[j][0] + std::min(sum, 2. - sum), .5 * nodes[j][1], 0.};
        }
        return field;
    };
    double quadrature_max = 0.;
    for (const auto& rule : cut.trajectoryQuadrature(1., 1.)) {
        for (const auto& point : rule.points) {
            const double sum = point.new_position[0] + point.new_position[1];
            quadrature_max = std::max(quadrature_max, std::min(sum, 2. - sum));
        }
    }
    EXPECT_LT(quadrature_max, .999);
    EXPECT_DOUBLE_EQ(cut.maximumP1TrajectoryRateMismatch(1., coefficients), 1.);
}

TEST(PlanarMaterialCut, BoundsTheVelocityDefectWhenDistinctOverlapVerticesRoundTogether)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto seed = material({{{.25,.125,0.}, {.5,.1875,0.}, {.25,.25,0.}}}, 11);
    Triangle u0{}, us{};
    u0[0][0] = u0[2][0] = .5;
    u0[1][0] = std::ldexp(1., -55);
    const auto image = seed.withLinearRateInTime(1., u0, us);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&image, 1});
    const auto field = [](const auto&) {
        const double a = std::ldexp(1., 39);
        return Triangle{{{-a,0.,0.}, {a,0.,0.}, {-a,0.,0.}}};
    };
    ASSERT_FALSE(cut.overlaps.empty());
    for (const auto& overlap : cut.overlaps)
        for (const auto& xi : overlap.target_coordinates)
            EXPECT_DOUBLE_EQ(xi[0], .5);
    EXPECT_DOUBLE_EQ(cut.maximumP1TrajectoryRateMismatch(1., field), std::ldexp(1., -16));
}

TEST(PlanarMaterialCut, PredictsIdenticalVelocitiesAtSharedMaterialVerticesInAdjacentP1Charts)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    const auto left = material({{{.5,.5,0}, {.375,.25,0}, {.75,.25,0}}}, 11);
    auto right = material({{{.5,.5,0}, {.75,.25,0}, {.75,.625,0}}}, 12);
    right.source_parent_global_id = 1;
    // The second parent's corners are (1,0), (1,1), (0,1).
    right.source_coordinates = {{{0,.5,0}, {0,.25,0}, {.375,.25,0}}};
    const Triangle left_field{{{.1,0,0}, {.2,0,0}, {.5,0,0}}};
    const Triangle right_field{{{.2,0,0}, {.9,0,0}, {.5,0,0}}};
    const auto ul = left.sourceP1VertexValues(left_field);
    const auto ur = right.sourceP1VertexValues(right_field);
    EXPECT_EQ(ul[0], ur[0]);
    EXPECT_EQ(ul[2], ur[1]);
    constexpr double h = 1./32.;
    const std::array moved{left.withLinearRateInTime(h, ul, ul),
                           right.withLinearRateInTime(h, ur, ur)};
    EXPECT_NO_THROW((void)I::buildPlanarMaterialCut(request(), mesh, moved));
}

TEST(PlanarMaterialCut, FrozenTrajectoryDrivesNativeAndFunctionalAssembly)
{
    namespace A = FE::assembly;
    // Sixty-four distinct wet parents enter the fused worker loop. The fixed
    // parent determinant is two, so a reference-area weight gives half the answer.
    constexpr int cells = 64;
    std::vector<svmp::real_t> vertices;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::CellShape> shapes(cells, {svmp::CellFamily::Triangle, 3, 1});
    std::vector<I::PlanarMaterialTriangle> sources;
    FE::dofs::DofMap dofs(cells, 3 * cells, 3);
    for (int k = 0; k < cells; ++k) {
        const double x = 3. * k;
        const Point a{x, 0, 0}, b{x + 2, 0, 0}, c{x, 1, 0}, split{x + 1, .5, 0}, old_split{x + .5, .75, 0};
        vertices.insert(vertices.end(), {x, 0., x + 2, 0., x, 1.});
        nodes.insert(nodes.end(), {3 * k, 3 * k + 1, 3 * k + 2});
        offsets.push_back(3 * (k + 1));
        dofs.setCellDofs(k, std::array<FE::GlobalIndex, 3>{3 * k, 3 * k + 1, 3 * k + 2});
        const auto first_region = 2 * static_cast<std::uint64_t>(k) + 1;
        if (k % 2 == 0) {
            auto lower = material({a, b, old_split}, first_region);
            auto upper = material({a, old_split, c}, first_region + 1);
            lower.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {.25, .75, 0}}};
            upper.source_coordinates = {{{0, 0, 0}, {.25, .75, 0}, {0, 1, 0}}};
            lower.source_parent_global_id = upper.source_parent_global_id = k;
            lower.arrival[2] = upper.arrival[1] = split;
            sources.push_back(lower);
            sources.push_back(upper);
        } else {
            auto translated = material({a, b, c}, first_region);
            translated.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
            translated.source_parent_global_id = k;
            for (auto& p : translated.departure)
                p[0] -= .125;
            sources.push_back(translated);
        }
    }
    dofs.finalize();
    auto mesh_base = std::make_shared<svmp::MeshBase>();
    mesh_base->build_from_arrays(2, vertices, offsets, nodes, shapes);
    mesh_base->finalize();
    const auto grid = svmp::create_mesh(std::move(mesh_base));
    A::MeshAccess mesh(*grid);
    auto cut = I::buildPlanarMaterialCut(request(), mesh, sources);
    auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    A::CutIntegrationContext frozen;
    frozen.addLevelSetGeometrySnapshot(snapshot);
    const auto stage = frozen.withPlanarMaterialTrajectory(cut, .5, .5);
    const int marker = cut.domain.marker();
    FE::spaces::H1Space space(FE::ElementType::Triangle3, 1);
    class Moments final : public A::AssemblyKernel {
      public:
        A::RequiredData getRequiredData() const override {
            return A::RequiredData::Standard | A::RequiredData::MeshVelocity | A::RequiredData::MeshVelocityGradient;
        }
        void computeCell(const A::AssemblyContext& ctx, A::KernelOutput& out) override {
            for (FE::LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
                const double w = ctx.integrationWeight(q), grad = ctx.meshVelocityJacobian(q)[0][0];
                out.local_vector[0] += w * ctx.meshVelocity(q)[0];
                out.local_vector[1] += w * grad;
                out.local_vector[2] += w * grad * ctx.basisValue(1, q);
            }
        }
    } moments;
    for (int mode : {0, 1, 2, 3}) {
        SCOPED_TRACE(mode);
        A::AssemblyOptions options;
        options.num_threads = mode == 2 ? 2 : 1;
        options.cut_volume_basis_cache_max_entries = mode == 3 ? 256 : 0;
        options.cut_volume_epoch_cache_max_bytes = 1u << 20;
        A::StandardAssembler assembler(options);
        assembler.setRowDofMap(dofs, 0);
        for (double dt : {.5, .25}) {
            SCOPED_TRACE(dt);
            auto context = dt == .5 ? stage : stage->withPlanarMaterialTrajectory(cut, dt, dt);
            A::DenseSystemView out(3 * cells);
            out.zero();
            const A::FusedCellTerm term{.test_space = &space,
                                        .trial_space = &space,
                                        .kernel = &moments,
                                        .row_dof_map = &dofs,
                                        .col_dof_map = &dofs,
                                        .vector_view = &out,
                                        .assemble_vector = true};
            auto result = mode ? assembler.assembleCutVolumesFused(mesh, *context, marker, Side::Negative, {&term, 1})
                               : assembler.assembleCutVolumes(mesh, *context, marker, Side::Negative,
                                                              space, space, moments, nullptr, &out, false, true);
            ASSERT_TRUE(result.success) << result.error_message;
            for (int k = 0; k < cells; ++k) {
                SCOPED_TRACE(k);
                const auto v = out.vectorData().subspan(3 * static_cast<std::size_t>(k), 3);
                // On an even cell w_x = 2 min(x_ref, y_ref) at dt=.5.
                // A single affine chart across the parent gives d(w_x) / dx = 0 or 1.
                EXPECT_NEAR(v[0], (.5 / dt) * (k % 2 ? .25 : 1. / 3), 1e-12);
                EXPECT_NEAR(v[1], (.5 / dt) * (k % 2 ? 0. : .5), 1e-12);
                EXPECT_NEAR(v[2], (.5 / dt) * (k % 2 ? 0. : 1. / 12), 1e-12);
            }
        }
        EXPECT_THROW(assembler.assembleCutVolumes(mesh, frozen, marker, Side::Negative, space,
                                                   space, moments, nullptr, nullptr, false, false), FE::FEException);
        EXPECT_THROW(assembler.assembleCutVolumes(mesh, *stage, marker, Side::Positive, space,
                                                   space, moments, nullptr, nullptr, false, false), FE::FEException);
    }
    A::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dofs);
    assembler.setSpace(space);
    const auto w = FE::forms::FormExpr::meshVelocity();
    const auto form = (w.component(0) + w.grad().component(0, 0))
                          .dCutVolume(marker, FE::forms::CutVolumeSide::Negative);
    const auto integrate = [&]() {
        return FE::systems::evaluateFunctionalForms(assembler, {&form, 1}, stage.get(),
                                                    FE::systems::CollectiveCommunicator{}).front().value;
    };
    EXPECT_NEAR(integrate(), (cells / 2) * (.25 + 1. / 3 + .5), 1e-11);
    EXPECT_THROW((void)stage->withPlanarMaterialTrajectory(cut, .5, 1.), std::invalid_argument);
    cut.overlaps.pop_back();
    EXPECT_THROW((void)stage->withPlanarMaterialTrajectory(cut, .5, .5), std::invalid_argument);
    EXPECT_NEAR(integrate(), (cells / 2) * (.25 + 1. / 3 + .5), 1e-11);
}

TEST(PlanarMaterialCut, RemovesInteriorContactOnABackgroundFace)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    const auto a = material({{{.5, .25, 0}, {.75, .25, 0}, {.25, .75, 0}}}, 11);
    auto b = material({{{.25, .25, 0}, {.5, .25, 0}, {.25, .5, 0}}}, 12);
    b.arrival = {{{.75, .25, 0}, {.75, .5, 0}, {.25, .75, 0}}};
    const auto joined = I::buildPlanarMaterialCut(request(), mesh, std::array{a, b});
    EXPECT_EQ(joined.domain.fragments().size(), 4u);
    EXPECT_EQ(std::count(joined.interface_edges.begin(), joined.interface_edges.end(), a.interface_edges[1]),
              0);
    EXPECT_EQ(std::count(joined.interface_edges.begin(), joined.interface_edges.end(), b.interface_edges[2]),
              0);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(joined.domain, {}, {}, mesh, {}, joined.evaluator);
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume, 0.125, 1e-13);
}

TEST(PlanarMaterialCut, PreservesSourceCoordinatesAndAreaRatioAcrossBackgroundCells)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    auto source = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 7);
    // The affine map doubles area, and its image straddles x+y=1.
    for (auto& x : source.arrival) {
        x[0] = 2 * x[0] + .125;
        x[1] += .125;
    }
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&source, 1});
    std::set<FE::MeshIndex> parents;
    double old_area = 0, new_area = 0;
    for (const auto& patch : cut.overlaps) {
        parents.insert(patch.target_parent);
        EXPECT_DOUBLE_EQ(patch.jacobian, 2);
        std::vector<Point> x;
        mesh.getCellCoordinates(patch.target_parent, x);
        Triangle image;
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& xi = patch.target_coordinates[i];
            for (std::size_t k = 0; k < 3; ++k) {
                image[i][k] = x[0][k] + xi[0] * (x[1][k] - x[0][k]) + xi[1] * (x[2][k] - x[0][k]);
            }
            EXPECT_NEAR(image[i][0], 2 * patch.source_coordinates[i][0] + .125, 2e-15);
            EXPECT_NEAR(image[i][1], patch.source_coordinates[i][1] + .125, 2e-15);
        }
        const auto area = .5 * std::abs((image[1][0] - image[0][0]) * (image[2][1] - image[0][1]) -
                                        (image[2][0] - image[0][0]) * (image[1][1] - image[0][1]));
        new_area += area;
        old_area += area / patch.jacobian;
    }
    EXPECT_EQ(parents.size(), 2u);
    EXPECT_NEAR(new_area, .0625, 2e-15);
    EXPECT_NEAR(old_area, .03125, 2e-15);
}

TEST(PlanarMaterialCut, CanCarryACrossingThroughAnotherAcceptedUpdate)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    auto s = material({{{.15, .12, 0}, {.45, .15, 0}, {.21, .34, 0}}}, 7);
    for (auto& x : s.arrival)
        x[0] += .5;
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&s, 1});
    std::set<FE::MeshIndex> crossed;
    for (const auto& patch : cut.overlaps)
        crossed.insert(patch.target_parent);
    ASSERT_EQ(crossed.size(), 2u);
    const auto next = cut.mapVertices(mesh, [](const auto&, const Point&, Point x) {
        x[1] += .013;
        return x;
    });
    const auto moved = I::buildPlanarMaterialCut(request(), mesh, next);
    const auto first = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    const auto second = I::buildLevelSetGeometrySnapshot(moved.domain, {}, {}, mesh, {}, moved.evaluator);
    EXPECT_NEAR(first->ledger().owned_unpruned_negative_physical_volume,
                second->ledger().owned_unpruned_negative_physical_volume, 1e-13);
    const auto lhs = std::set<std::uint64_t>(cut.interface_edges.begin(), cut.interface_edges.end());
    const auto rhs = std::set<std::uint64_t>(moved.interface_edges.begin(), moved.interface_edges.end());
    EXPECT_EQ(lhs, rhs);
}

TEST(PlanarMaterialCut, RepeatedAffineTransportAcrossAParentEdgeRetainsMassAndSourceEdges)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    auto seed = material({{{.175, .1, 0}, {.4875, .1, 0}, {.175, .35, 0}}}, 7);
    for (auto& x : seed.arrival)
        x[0] += .4;
    auto req = request();
    auto cut = I::buildPlanarMaterialCut(req, mesh, {&seed, 1});
    const auto initial = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    for (int step = 0; step < 6; ++step) {
        const auto image = cut.mapP1Displacement(mesh, [&](const auto&) {
            const Point dx{step % 2 == 0 ? .0625 : -.0625, .000375, 0};
            return Triangle{dx, dx, dx};
        });
        EXPECT_LT(image.size(), 16u);
        ++req.source.value_revision;
        cut = I::buildPlanarMaterialCut(req, mesh, image);
        const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
        EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume,
                    initial->ledger().owned_unpruned_negative_physical_volume, 1e-14);
        for (const auto& overlap : cut.overlaps)
            EXPECT_DOUBLE_EQ(overlap.jacobian, 1.);
        EXPECT_EQ((std::set<std::uint64_t>(cut.interface_edges.begin(), cut.interface_edges.end())),
                  (std::set<std::uint64_t>{21, 22, 23}));
    }
}
#endif

TEST(PlanarMaterialCut, PublishesTheBoundaryOfAFullyOccupiedParent)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto source = material({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, 5);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&source, 1});
    ASSERT_EQ(cut.domain.fragments().size(), 3u);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume, .5, 1e-14);
}

TEST(PlanarMaterialCut, ResolvesInteriorMaterialVerticesBeforeANonuniformUpdate)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const Point a{.375, .125, 0}, b{.375, .375, 0}, m{.375, .25, 0}, c{.125, .25, 0}, d{.5, .25, 0};
    const auto cut = I::buildPlanarMaterialCut(
        request(), mesh, std::array{material({c, a, b}, 1), material({a, d, m}, 2), material({m, d, b}, 3)});
    const auto next = cut.mapVertices(mesh, [](const auto&, const Point&, Point x) {
        x[0] += (x[1] - .125) * (.375 - x[1]);
        return x;
    });
    const auto moved = I::buildPlanarMaterialCut(request(), mesh, next);
    EXPECT_EQ(moved.domain.fragments().size(), 4u);
    EXPECT_EQ(moved.domain.volumeRegions().size(), 2u);
}

TEST(PlanarMaterialCut, BindsEachSurfaceTraceToItsTouchingRegion)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto a = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 11);
    const auto b = material({{{.5, .125, 0}, {.75, .125, 0}, {.5, .375, 0}}}, 12);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, std::array{a, b});
    const auto snapshot = I::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    const auto bindings = context.generatedInterfaceTwoSidedBindingsForMarker(request().interface_marker);
    ASSERT_EQ(bindings.size(), 6u);
    ASSERT_EQ(cut.overlaps.size(), 2u);
    for (const auto& binding : bindings) {
        const auto& fragments = cut.domain.fragments();
        const auto f = std::find_if(fragments.begin(), fragments.end(), [&](const auto& x) {
            return x.stable_id == binding.interface_stable_id;
        });
        ASSERT_NE(f, fragments.end());
        const auto index = static_cast<std::size_t>(f - fragments.begin());
        const auto expected =
            cut.interface_edges[index] < 36 ? cut.overlaps[0].target_region : cut.overlaps[1].target_region;
        EXPECT_EQ(binding.negative_volume_region_stable_ids, (std::vector<std::uint64_t>{expected}));
        EXPECT_EQ(binding.positive_volume_region_stable_ids.size(), 1u);
    }
    for (const auto& legacy : cut.domain.twoSidedParentCellBindings())
        EXPECT_EQ(legacy.negative_volume_region_stable_ids.size(), 2u);
}

TEST(PlanarMaterialCut, FullParentRuleIntegratesItsAdvertisedOrder)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {});
    const auto rules = cut.domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    double x2 = 0;
    for (const auto& q : rules[0].points)
        x2 += q.weight * q.point[0] * q.point[0];
    EXPECT_NEAR(x2, 1. / 12, 2e-14);
}

#if SVMP_FE_WITH_MESH
TEST(PlanarMaterialCut, SharesTheAlignedZeroSetAndRequiresAnInteriorSourceEdgeIdentity)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    auto a = material({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, 7);
    a.interface_edges = {0, 91, 0};
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&a, 1});
    ASSERT_EQ(cut.domain.fragments().size(), 1u);
    EXPECT_NEAR(cut.evaluator.value(0, {.5, .5, 0}, {}), 0, 1e-15);
    EXPECT_NEAR(cut.evaluator.value(1, {0, .5, 0}, {}), 0, 1e-15);
    a.interface_edges[1] = 0;
    EXPECT_THROW(I::buildPlanarMaterialCut(request(), mesh, {&a, 1}), std::invalid_argument);
}

TEST(PlanarMaterialCut, RetracesBothParentsAtAnInteriorVertexOfTheirCommonWetEdge)
{
    const auto native = square();
    FE::assembly::MeshAccess mesh(*native);
    const Point a{.75, .25, 0}, b{.25, .75, 0}, m{.5, .5, 0}, c{.25, .25, 0}, d{.75, .75, 0};
    auto first = material({c, a, b}, 1);
    auto second = material(first.departure, 2), third = material(first.departure, 3);
    second.arrival = {a, d, m};
    third.arrival = {m, d, b};
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, std::array{first, second, third});
    std::set<FE::MeshIndex> parents_at_midpoint;
    const auto next = cut.mapVertices(mesh, [&](const auto& r, const Point&, Point x) {
        if (x == m) {
            parents_at_midpoint.insert(r.parent_cell);
            x[0] += .03125;
        }
        return x;
    });
    EXPECT_EQ(parents_at_midpoint, (std::set<FE::MeshIndex>{0, 1}));
    const auto moved = I::buildPlanarMaterialCut(request(), mesh, next);
    const auto snapshot = I::buildLevelSetGeometrySnapshot(moved.domain, {}, {}, mesh, {}, moved.evaluator);
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume, .25, 1e-14);
    EXPECT_EQ(moved.domain.fragments().size(), 4u);
}
#endif

TEST(PlanarMaterialCut, RetainsExactClassificationFromTheAcceptedLinearCornerRequest)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    auto req = request();
    req.coefficient_classification_policy = I::LevelSetCoefficientClassificationPolicy::ExactRepresentedZero;
    const auto input = material({{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, 5);
    const auto cut = I::buildPlanarMaterialCut(req, mesh, {&input, 1});
    EXPECT_EQ(cut.domain.request().resolvedCoefficientClassificationBand(), 0);
    EXPECT_EQ(cut.domain.fragments().size(), 3u);
    req.implicit_geometry_mode = "HighOrderSubcell";
    EXPECT_FALSE(req.valid());
}

TEST(PlanarMaterialCut, PublishesExactParentFacetIncidenceBeforeRounding)
{
    FE::forms::test::SingleTriangleMeshAccess mesh;
    const Point interior{.75, std::nextafter(.25, 0.), 0}, on_face{.625, .375, 0}, corner{0, 1, 0};
    const auto s = material({interior, on_face, corner}, 8);
    const auto cut = I::buildPlanarMaterialCut(request(), mesh, {&s, 1});
    ASSERT_DOUBLE_EQ(interior[0] + interior[1], 1.);
    const auto mask = [&](const Point& p) -> unsigned {
        if (p == interior)
            return 0;
        if (p == on_face)
            return 2;
        if (p == corner)
            return 6;
        return 255;
    };
    for (const auto& f : cut.domain.fragments())
        for (const auto& v : f.vertices)
            EXPECT_EQ(v.parent_facet_mask, mask(v.parent_coordinate));
    std::array<bool, 2> saw_interior{};
    for (const auto& region : cut.domain.volumeRegions()) {
        for (const auto& t : region.reference_subcells) {
            for (std::size_t i = 0; i < t.vertex_count; ++i) {
                const auto expected = mask(t.vertices[i]);
                if (expected != 255)
                    EXPECT_EQ(t.parent_facet_masks[i], expected);
                if (t.vertices[i] == interior)
                    saw_interior[region.side == Side::Positive] = true;
            }
        }
    }
    EXPECT_EQ(saw_interior, (std::array<bool, 2>{true, true}));
}

#if SVMP_FE_WITH_MESH
TEST(PlanarMaterialCut, SeedsBothChartsFromTheSameNonDyadicLinearEdgeRoot)
{
    // Two original step-500 parents, in their source vertex order. The shared
    // edge is the hypotenuse of the first reference chart and y=0 in the next.
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    const double h = 1.2382500000000001 - 1.2134;
    base->build_from_arrays(2,
                            {0, .022857142857142857 - .03428571428571429, h, 0, 0, 0, h,
                             .045714285714285721 - .03428571428571429},
                            {0, 3, 6}, {0, 1, 2, 2, 1, 3}, {tri, tri});
    base->finalize();
    const auto native = svmp::create_mesh(std::move(base));
    FE::assembly::MeshAccess mesh(*native);
    auto req = request();
    req.mesh_geometry_revision = mesh.geometryRevision();
    req.mesh_topology_revision = mesh.topologyRevision();
    req.ownership_revision = mesh.ownershipRevision();
    I::LevelSetInterfaceDomain accepted(req);
    const std::array<double, 4> phi{.15760600075572173, .11539910656719092, -.0042855019665489569,
                                    .21239772681362248};
    mesh.forEachCell([&](auto cell) {
        std::vector<FE::GlobalIndex> nodes;
        mesh.getCellNodes(cell, nodes);
        I::LevelSetCellCutInput c;
        c.parent_cell = cell;
        c.element_type = FE::ElementType::Triangle3;
        c.node_coordinates = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
        for (const auto node : nodes)
            c.level_set_values.push_back(phi.at(static_cast<std::size_t>(node)));
        auto pieces = I::cutLinearLevelSetCell2D(req, c);
        for (auto& r : pieces.volume_regions)
            accepted.addVolumeRegion(std::move(r));
        for (auto& f : pieces.fragments)
            accepted.addFragment(std::move(f));
    });
    const auto seed =
        I::mapPlanarMaterialVertices(accepted, mesh, [](const auto&, const Point&, Point x) { return x; });
    ASSERT_EQ(seed.size(), 2u);
    std::array<std::set<Point>, 2> roots;
    for (const auto& s : seed) {
        EXPECT_NO_THROW(s.validate());
        for (const auto& p : s.departure)
            if (p[0] > 0 && std::abs(p[1]) < 1e-16)
                roots.at(static_cast<std::size_t>(s.source_parent_global_id)).insert(p);
    }
    ASSERT_EQ(roots[0].size(), 1u);
    EXPECT_EQ(roots[0], roots[1]);
    const auto cut = I::buildPlanarMaterialCut(req, mesh, seed);
    EXPECT_EQ(cut.domain.fragments().size(), 2u);
}
#endif
} // namespace
