#include "Interfaces/LevelSetInterfaceDomain.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Quadrature/TriangleQuadrature.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace svmp::FE;
using namespace svmp::FE::geometry;
using namespace svmp::FE::interfaces;

namespace {

TEST(CoefficientClassificationPolicy,
     RejectsInvalidAndUnsupportedBackendPolicies)
{
    auto request = CutInterfaceDomainRequest{};
    request.source = LevelSetInterfaceSource::fromEvaluator("coefficient-policy");
    request.interface_marker = 294;
    request.coefficient_classification_policy =
        static_cast<LevelSetCoefficientClassificationPolicy>(255);
    EXPECT_FALSE(request.valid());

    request.coefficient_classification_policy =
        LevelSetCoefficientClassificationPolicy::ExactRepresentedZero;
    EXPECT_TRUE(request.valid());
    request.implicit_geometry_mode = "LinearCorner";
    request.implicit_quadrature_backend = "LinearCorner";
    EXPECT_TRUE(request.valid());
    request.implicit_geometry_mode = "HighOrderImplicit";
    EXPECT_FALSE(request.valid());
    request.implicit_geometry_mode = "LinearCorner";
    request.implicit_quadrature_backend = "SayeHyperrectangle";
    EXPECT_FALSE(request.valid());

    const LevelSetCellCutInput input{
        .parent_cell = 0,
        .element_type = ElementType::Triangle3,
        .node_coordinates = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}},
        .level_set_values = {0.25, -1.0, 1.0}};
    request.coefficient_classification_policy =
        static_cast<LevelSetCoefficientClassificationPolicy>(255);
    EXPECT_THROW(cutLinearLevelSetCell2D(request, input), std::invalid_argument);
}

Real integrateCoordinate(const CutQuadratureRule& rule, std::size_t component)
{
    Real value = 0.0;
    for (const auto& point : rule.points) {
        value += point.weight * point.point[component];
    }
    return value;
}

Real integrateSquaredRadius(const CutQuadratureRule& rule, std::size_t dimension)
{
    Real value = 0.0;
    for (const auto& point : rule.points) {
        Real radius_squared = 0.0;
        for (std::size_t component = 0; component < dimension; ++component) {
            radius_squared += point.point[component] * point.point[component];
        }
        value += point.weight * radius_squared;
    }
    return value;
}

Real integrateWeight(const CutQuadratureRule& rule)
{
    Real value = 0.0;
    for (const auto& point : rule.points) {
        value += point.weight;
    }
    return value;
}

Real integrateMonomial2D(const CutQuadratureRule& rule, int px, int py)
{
    Real value = 0.0;
    for (const auto& point : rule.points) {
        value += point.weight *
                 std::pow(point.point[0], static_cast<Real>(px)) *
                 std::pow(point.point[1], static_cast<Real>(py));
    }
    return value;
}

Real integrateMonomial3D(const CutQuadratureRule& rule, int px, int py, int pz)
{
    Real value = 0.0;
    for (const auto& point : rule.points) {
        value += point.weight *
                 std::pow(point.point[0], static_cast<Real>(px)) *
                 std::pow(point.point[1], static_cast<Real>(py)) *
                 std::pow(point.point[2], static_cast<Real>(pz));
    }
    return value;
}

Real integrateQuadraticCutVolumeOnUnitTriangle(int cells_per_axis)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("quadratic-convergence-source");
    request.interface_marker = 89;
    request.volume_quadrature_order = 2;

    LevelSetInterfaceDomain domain(request);
    MeshIndex parent_cell = 0;
    const Real h = Real{1.0} / static_cast<Real>(cells_per_axis);
    for (int j = 0; j < cells_per_axis; ++j) {
        for (int i = 0; i < cells_per_axis; ++i) {
            const Real x0 = h * static_cast<Real>(i);
            const Real y0 = h * static_cast<Real>(j);
            const Real x1 = x0 + h;
            const Real y1 = y0 + h;
            const std::vector<std::array<Real, 3>> nodes{
                {{x0, y0, 0.0}},
                {{x1, y0, 0.0}},
                {{x1, y1, 0.0}},
                {{x0, y1, 0.0}}};
            appendLinearLevelSetCellCut2D(
                domain,
                LevelSetCellCutInput{
                    .parent_cell = parent_cell++,
                    .element_type = ElementType::Quad4,
                    .node_coordinates = nodes,
                    .level_set_values = {x0 + y0 - 1.0,
                                         x1 + y0 - 1.0,
                                         x1 + y1 - 1.0,
                                         x0 + y1 - 1.0}});
        }
    }

    Real value = 0.0;
    for (const auto& rule : domain.volumeQuadratureRules()) {
        if (rule.side != CutIntegrationSide::Negative) {
            continue;
        }
        for (const auto& point : rule.points) {
            const Real x = point.point[0];
            const Real y = point.point[1];
            value += point.weight * (x * x + y * y);
        }
    }
    return value;
}

} // namespace

TEST(LevelSetInterfaceDomain, RequestCarriesFieldSourceAndMarker)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromField(/*field_id=*/3,
                                                        /*layout_revision=*/11,
                                                        /*value_revision=*/17);
    request.interface_marker = 42;
    request.isovalue = 0.25;

    LevelSetInterfaceDomain domain(request);

    EXPECT_TRUE(request.valid());
    EXPECT_EQ(domain.marker(), 42);
    EXPECT_EQ(domain.request().source.field_id, 3);
    EXPECT_EQ(domain.request().source.identifier(), "field:3");
    EXPECT_TRUE(domain.empty());

    const auto summary = domain.summary();
    EXPECT_EQ(summary.interface_marker, 42);
    EXPECT_EQ(summary.fragment_count, 0u);
    EXPECT_DOUBLE_EQ(summary.measure, 0.0);
}

TEST(LevelSetInterfaceDomain, RequestRejectsNonfiniteScalars)
{
    CutInterfaceDomainRequest request;
    request.source =
        LevelSetInterfaceSource::fromEvaluator(
            "nonfinite-request");
    request.interface_marker = 42;

    request.isovalue =
        std::numeric_limits<Real>::quiet_NaN();
    EXPECT_FALSE(request.valid());

    request.isovalue = Real{0.0};
    request.tolerance =
        std::numeric_limits<Real>::infinity();
    EXPECT_FALSE(request.valid());
}

TEST(LevelSetInterfaceDomain, AccumulatesFragmentsAndExportsCutQuadrature)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("plane-level-set",
                                                            /*layout_revision=*/5,
                                                            /*value_revision=*/9);
    request.interface_marker = 7;
    request.quadrature_policy_key = 101;

    LevelSetInterfaceDomain domain(request);

    CutInterfaceFragment fragment;
    fragment.parent_cell = 4;
    fragment.kind = CutInterfaceFragmentKind::Segment;
    fragment.normal = {{0.0, 1.0, 0.0}};
    fragment.measure = 1.0;
    fragment.min_level_set_value = -0.5;
    fragment.max_level_set_value = 0.5;
    fragment.topology_id = "cell-4-fragment-0";
    fragment.vertices = {
        CutInterfaceVertex{.point = {{0.0, 0.5, 0.0}},
                           .parent_coordinate = {{0.0, 0.5, 0.0}},
                           .level_set_value = 0.0,
                           .stable_id = 1},
        CutInterfaceVertex{.point = {{1.0, 0.5, 0.0}},
                           .parent_coordinate = {{1.0, 0.5, 0.0}},
                           .level_set_value = 0.0,
                           .stable_id = 2}};
    fragment.quadrature_points = {
        CutInterfaceQuadraturePoint{.point = {{0.5, 0.5, 0.0}},
                                    .parent_coordinate = {{0.5, 0.5, 0.0}},
                                    .normal = {{0.0, 1.0, 0.0}},
                                    .weight = 1.0}};

    domain.addFragment(fragment);

    const auto summary = domain.summary();
    EXPECT_EQ(summary.fragment_count, 1u);
    EXPECT_EQ(summary.active_fragment_count, 1u);
    EXPECT_EQ(summary.quadrature_point_count, 1u);
    EXPECT_EQ(summary.volume_quadrature_point_count, 0u);
    EXPECT_EQ(summary.total_quadrature_point_count, 1u);
    EXPECT_DOUBLE_EQ(summary.measure, 1.0);

    ASSERT_EQ(domain.fragments().size(), 1u);
    EXPECT_EQ(domain.fragments().front().interface_marker, 7);
    EXPECT_EQ(domain.fragments().front().local_fragment_index, 0u);
    EXPECT_NE(domain.fragments().front().stable_id, 0u);

    const auto rules = domain.interfaceQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_EQ(rules.front().kind, svmp::FE::geometry::CutQuadratureKind::Interface);
    EXPECT_EQ(rules.front().side, svmp::FE::geometry::CutIntegrationSide::Interface);
    EXPECT_EQ(rules.front().provenance.embedded_geometry_id, "plane-level-set");
    EXPECT_EQ(rules.front().provenance.cut_topology_id, "cell-4-fragment-0");
    EXPECT_EQ(rules.front().provenance.parent_entity, 4);
    EXPECT_EQ(rules.front().provenance.predicate_policy_key, 101u);
    ASSERT_EQ(rules.front().points.size(), 1u);
    EXPECT_DOUBLE_EQ(rules.front().points.front().weight, 1.0);
    EXPECT_DOUBLE_EQ(rules.front().points.front().point[0], 0.5);
    EXPECT_DOUBLE_EQ(rules.front().points.front().normal[1], 1.0);
}

TEST(LevelSetInterfaceDomain, IdentifiesUniqueCutCellsFromActiveFragments)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromField(/*field_id=*/5,
                                                        /*layout_revision=*/1,
                                                        /*value_revision=*/1);
    request.interface_marker = 12;

    LevelSetInterfaceDomain domain(request);

    CutInterfaceFragment fragment;
    fragment.parent_cell = 8;
    fragment.measure = 0.5;
    domain.addFragment(fragment);

    CutInterfaceFragment duplicate = fragment;
    duplicate.parent_cell = 8;
    domain.addFragment(duplicate);

    CutInterfaceFragment earlier_cell = fragment;
    earlier_cell.parent_cell = 3;
    domain.addFragment(earlier_cell);

    CutInterfaceFragment inactive;
    inactive.parent_cell = 2;
    inactive.degeneracy = CutInterfaceDegeneracy::NoCut;
    domain.addFragment(inactive);

    const auto cells = domain.cutCells();
    ASSERT_EQ(cells.size(), 2u);
    EXPECT_EQ(cells[0], 3);
    EXPECT_EQ(cells[1], 8);
}

TEST(LevelSetInterfaceDomain, StableIdsTrackMarkerCellFragmentAndRevision)
{
    const auto base = cutInterfaceStableId(/*interface_marker=*/3,
                                           /*parent_cell=*/4,
                                           /*local_fragment_index=*/0,
                                           /*source_revision=*/9);
    EXPECT_EQ(base, cutInterfaceStableId(3, 4, 0, 9));
    EXPECT_NE(base, cutInterfaceStableId(8, 4, 0, 9));
    EXPECT_NE(base, cutInterfaceStableId(3, 5, 0, 9));
    EXPECT_NE(base, cutInterfaceStableId(3, 4, 1, 9));
    EXPECT_NE(base, cutInterfaceStableId(3, 4, 0, 10));
}

TEST(LevelSetInterfaceDomain, VolumeStableIdReservesZeroForUnavailableIdentity)
{
    constexpr std::uint64_t canceling_revision =
        3554543661169652019ull;

    EXPECT_EQ(cutVolumeStableId(0,
                                0,
                                0,
                                geometry::CutIntegrationSide::Negative,
                                canceling_revision),
              1u);
}

TEST(LevelSetInterfaceDomain, SummaryCountsDegenerateInactiveFragments)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromField(/*field_id=*/2,
                                                        /*layout_revision=*/1,
                                                        /*value_revision=*/1);
    request.interface_marker = 6;

    LevelSetInterfaceDomain domain(request);

    CutInterfaceFragment no_cut;
    no_cut.parent_cell = 2;
    no_cut.degeneracy = CutInterfaceDegeneracy::NoCut;
    domain.addFragment(no_cut);

    CutInterfaceFragment small_fragment;
    small_fragment.parent_cell = 3;
    small_fragment.degeneracy = CutInterfaceDegeneracy::SmallFragment;
    small_fragment.measure = 1.0e-16;
    small_fragment.quadrature_points = {
        CutInterfaceQuadraturePoint{.point = {{0.0, 0.0, 0.0}},
                                    .parent_coordinate = {{0.0, 0.0, 0.0}},
                                    .normal = {{1.0, 0.0, 0.0}},
                                    .weight = 1.0e-16}};
    domain.addFragment(small_fragment);

    const auto summary = domain.summary();
    EXPECT_EQ(summary.fragment_count, 2u);
    EXPECT_EQ(summary.active_fragment_count, 1u);
    EXPECT_EQ(summary.degenerate_fragment_count, 2u);
    EXPECT_EQ(summary.quadrature_point_count, 1u);
    EXPECT_EQ(summary.volume_quadrature_point_count, 0u);
    EXPECT_EQ(summary.total_quadrature_point_count, 1u);
    EXPECT_DOUBLE_EQ(summary.measure, 1.0e-16);
}

TEST(LevelSetInterfaceDomain, GeneratedInterfaceMarkersAreStable)
{
    GeneratedInterfaceMarkerKey key;
    key.source = LevelSetInterfaceSource::fromField(/*field_id=*/8,
                                                    /*layout_revision=*/1,
                                                    /*value_revision=*/11);
    key.domain_id = "fluid-interface";
    key.isovalue = 0.0;

    GeneratedInterfaceMarkerKey same_domain_new_values = key;
    same_domain_new_values.source = LevelSetInterfaceSource::fromField(
        /*field_id=*/8,
        /*layout_revision=*/1,
        /*value_revision=*/12);

    EXPECT_EQ(stableGeneratedInterfaceMarker(key),
              stableGeneratedInterfaceMarker(same_domain_new_values));

    GeneratedInterfaceMarkerRegistry registry;
    const int marker = registry.assign(key);
    EXPECT_EQ(registry.assign(same_domain_new_values), marker);
    EXPECT_TRUE(registry.contains(key));
    EXPECT_TRUE(registry.containsMarker(marker));
    EXPECT_EQ(registry.size(), 1u);

    GeneratedInterfaceMarkerKey other_domain = key;
    other_domain.domain_id = "secondary-interface";
    const int other_marker = registry.assign(other_domain);
    EXPECT_NE(other_marker, marker);
    EXPECT_EQ(registry.size(), 2u);
}

TEST(LevelSetInterfaceDomain,
     GeneratedInterfaceStableKeysAreCanonicalAndUnambiguous)
{
    GeneratedInterfaceMarkerKey field_key;
    field_key.source =
        LevelSetInterfaceSource::fromField(
            /*field_id=*/8);
    field_key.domain_id = "interface";

    GeneratedInterfaceMarkerKey evaluator_key =
        field_key;
    evaluator_key.source =
        LevelSetInterfaceSource::fromEvaluator(
            "field:8");
    EXPECT_NE(
        field_key.stableKey(),
        evaluator_key.stableKey());

    GeneratedInterfaceMarkerKey delimiter_left =
        field_key;
    delimiter_left.source =
        LevelSetInterfaceSource::fromEvaluator(
            "source|part");
    delimiter_left.domain_id = "domain";
    GeneratedInterfaceMarkerKey delimiter_right =
        delimiter_left;
    delimiter_right.source =
        LevelSetInterfaceSource::fromEvaluator(
            "source");
    delimiter_right.domain_id = "part|domain";
    EXPECT_NE(
        delimiter_left.stableKey(),
        delimiter_right.stableKey());

    GeneratedInterfaceMarkerKey fine_isovalue =
        field_key;
    fine_isovalue.isovalue = Real{1.0e-7};
    GeneratedInterfaceMarkerKey other_fine_isovalue =
        fine_isovalue;
    other_fine_isovalue.isovalue =
        Real{2.0e-7};
    EXPECT_NE(
        fine_isovalue.stableKey(),
        other_fine_isovalue.stableKey());

    GeneratedInterfaceMarkerKey negative_zero =
        field_key;
    negative_zero.isovalue = -Real{0.0};
    EXPECT_EQ(
        field_key.stableKey(),
        negative_zero.stableKey());
}

TEST(LevelSetInterfaceDomain, GeneratedInterfaceMarkerRegistryHonorsExplicitMarkers)
{
    GeneratedInterfaceMarkerKey key;
    key.source = LevelSetInterfaceSource::fromEvaluator("phi-evaluator");
    key.domain_id = "explicit-interface";
    key.isovalue = 0.0;
    key.requested_marker = 17;

    GeneratedInterfaceMarkerRegistry registry;
    EXPECT_EQ(registry.assign(key), 17);
    EXPECT_EQ(registry.assign(key), 17);

    GeneratedInterfaceMarkerKey colliding = key;
    colliding.domain_id = "different-interface";
    EXPECT_THROW((void)registry.assign(colliding), std::invalid_argument);
}

TEST(LevelSetInterfaceDomain, GeneratedInterfaceMarkerRegistryRejectsHashCollisions)
{
    GeneratedInterfaceMarkerRegistry registry(/*marker_base=*/200,
                                             /*marker_range=*/1);

    GeneratedInterfaceMarkerKey first;
    first.source = LevelSetInterfaceSource::fromEvaluator("first");
    first.domain_id = "interface";

    GeneratedInterfaceMarkerKey second;
    second.source = LevelSetInterfaceSource::fromEvaluator("second");
    second.domain_id = "interface";

    const int first_marker = registry.assign(first);
    EXPECT_GE(first_marker, 200);
    EXPECT_LT(first_marker, 201);
    EXPECT_THROW((void)registry.assign(second), std::invalid_argument);
    EXPECT_EQ(registry.size(), 1u);
}

TEST(LevelSetInterfaceDomain, LinearFragmentQuadratureRulesCarryCentroidWeightsAndNormals)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("linear-fragment-source");
    request.interface_marker = 81;
    request.quadrature_policy_key = 23;

    LevelSetInterfaceDomain domain(request);
    CutInterfaceFragment segment;
    segment.parent_cell = 1;
    segment.kind = CutInterfaceFragmentKind::Segment;
    segment.normal = {{0.0, 1.0, 0.0}};
    segment.measure = 2.0;
    segment.topology_id = "segment-fragment";
    segment.quadrature_points = {
        CutInterfaceQuadraturePoint{.point = {{1.0, 0.0, 0.0}},
                                    .parent_coordinate = {{1.0, 0.0, 0.0}},
                                    .normal = {{0.0, 1.0, 0.0}},
                                    .weight = 2.0}};
    domain.addFragment(segment);

    CutInterfaceFragment polygon;
    polygon.parent_cell = 2;
    polygon.kind = CutInterfaceFragmentKind::Polygon;
    polygon.normal = {{0.0, 0.0, 1.0}};
    polygon.measure = 0.5;
    polygon.topology_id = "polygon-fragment";
    polygon.quadrature_points = {
        CutInterfaceQuadraturePoint{.point = {{1.0 / 3.0, 1.0 / 3.0, 0.0}},
                                    .parent_coordinate = {{1.0 / 3.0, 1.0 / 3.0, 0.0}},
                                    .normal = {{0.0, 0.0, 1.0}},
                                    .weight = 0.5}};
    domain.addFragment(polygon);

    const auto rules = domain.interfaceQuadratureRules();
    ASSERT_EQ(rules.size(), 2u);

    EXPECT_EQ(rules[0].kind, svmp::FE::geometry::CutQuadratureKind::Interface);
    EXPECT_EQ(rules[0].exact_polynomial_order, 1);
    ASSERT_EQ(rules[0].points.size(), 1u);
    EXPECT_DOUBLE_EQ(rules[0].points.front().point[0], 1.0);
    EXPECT_DOUBLE_EQ(rules[0].points.front().weight, 2.0);
    EXPECT_DOUBLE_EQ(rules[0].points.front().normal[1], 1.0);
    EXPECT_EQ(rules[0].provenance.predicate_policy_key, 23u);

    EXPECT_EQ(rules[1].kind, svmp::FE::geometry::CutQuadratureKind::Interface);
    EXPECT_EQ(rules[1].exact_polynomial_order, 1);
    ASSERT_EQ(rules[1].points.size(), 1u);
    EXPECT_DOUBLE_EQ(rules[1].points.front().point[0], 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(rules[1].points.front().point[1], 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(rules[1].points.front().weight, 0.5);
    EXPECT_DOUBLE_EQ(rules[1].points.front().normal[2], 1.0);
}

TEST(LevelSetInterfaceDomain, CutVolumeMetadataIsDeterministicForOwnedAndGhostRegions)
{
    const auto make_domain = [](std::uint64_t ownership_revision, bool reverse_order) {
        CutInterfaceDomainRequest request;
        request.source = LevelSetInterfaceSource::fromEvaluator("deterministic-volume-source",
                                                                /*layout_revision=*/3,
                                                                /*value_revision=*/17);
        request.interface_marker = 87;
        request.ownership_revision = ownership_revision;

        std::vector<CutInterfaceVolumeRegion> regions;
        auto make_region = [](MeshIndex parent_cell,
                              LocalIndex local_region_index,
                              CutIntegrationSide side,
                              Real measure) {
            CutInterfaceVolumeRegion region;
            region.parent_cell = parent_cell;
            region.local_region_index = local_region_index;
            region.side = side;
            region.parent_measure = 1.0;
            region.volume_fraction = measure;
            region.measure = measure;
            region.centroid = {{measure, 0.25, 0.0}};
            region.topology_id = "cell-" + std::to_string(parent_cell) + "-region-" +
                                 std::to_string(local_region_index);
            return region;
        };
        regions.push_back(make_region(/*parent_cell=*/7,
                                      /*local_region_index=*/0,
                                      CutIntegrationSide::Negative,
                                      0.25));
        regions.push_back(make_region(/*parent_cell=*/4,
                                      /*local_region_index=*/1,
                                      CutIntegrationSide::Positive,
                                      0.75));
        regions.push_back(make_region(/*parent_cell=*/4,
                                      /*local_region_index=*/0,
                                      CutIntegrationSide::Negative,
                                      0.25));
        if (reverse_order) {
            std::reverse(regions.begin(), regions.end());
        }

        LevelSetInterfaceDomain domain(request);
        for (auto& region : regions) {
            domain.addVolumeRegion(std::move(region));
        }
        return domain;
    };

    const auto owned_rules =
        make_domain(/*ownership_revision=*/5, /*reverse_order=*/false).volumeQuadratureRules();
    const auto ghost_rules =
        make_domain(/*ownership_revision=*/6, /*reverse_order=*/true).volumeQuadratureRules();

    ASSERT_EQ(owned_rules.size(), 3u);
    ASSERT_EQ(ghost_rules.size(), owned_rules.size());
    EXPECT_EQ(owned_rules[0].provenance.parent_entity, 4);
    EXPECT_EQ(owned_rules[0].side, CutIntegrationSide::Negative);
    EXPECT_EQ(owned_rules[1].provenance.parent_entity, 4);
    EXPECT_EQ(owned_rules[1].side, CutIntegrationSide::Positive);
    EXPECT_EQ(owned_rules[2].provenance.parent_entity, 7);
    EXPECT_EQ(owned_rules[2].side, CutIntegrationSide::Negative);

    for (std::size_t i = 0; i < owned_rules.size(); ++i) {
        EXPECT_EQ(ghost_rules[i].provenance.parent_entity,
                  owned_rules[i].provenance.parent_entity);
        EXPECT_EQ(ghost_rules[i].side, owned_rules[i].side);
        EXPECT_EQ(ghost_rules[i].provenance.cut_topology_revision,
                  owned_rules[i].provenance.cut_topology_revision);
        EXPECT_EQ(ghost_rules[i].provenance.cut_topology_id,
                  owned_rules[i].provenance.cut_topology_id);
        EXPECT_NEAR(ghost_rules[i].measure, owned_rules[i].measure, 1.0e-14);
    }
}

// volumeRuleRegionOrder() lists the active regions in the order of the rules
// volumeQuadratureRules() returns, and declines when two keys are equal.
TEST(LevelSetInterfaceDomain, VolumeRuleRegionOrderFollowsTheRuleOrder)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("ordered-volume-source",
                                                            /*layout_revision=*/3,
                                                            /*value_revision=*/17);
    request.interface_marker = 87;
    const auto make_region = [](MeshIndex parent_cell,
                                LocalIndex local_region_index,
                                CutIntegrationSide side,
                                Real measure) {
        CutInterfaceVolumeRegion region;
        region.parent_cell = parent_cell;
        region.local_region_index = local_region_index;
        region.side = side;
        region.parent_measure = 1.0;
        region.volume_fraction = measure;
        region.measure = measure;
        region.centroid = {{measure, 0.25, 0.0}};
        return region;
    };
    LevelSetInterfaceDomain domain(request);
    domain.addVolumeRegion(make_region(7, 0, CutIntegrationSide::Negative, 0.25));
    domain.addVolumeRegion(make_region(4, 1, CutIntegrationSide::Positive, 0.75));
    auto inactive = make_region(5, 0, CutIntegrationSide::Negative, 0.0);
    domain.addVolumeRegion(inactive);
    domain.addVolumeRegion(make_region(4, 0, CutIntegrationSide::Negative, 0.25));

    const auto order = domain.volumeRuleRegionOrder();
    ASSERT_TRUE(order.has_value());
    const auto rules = domain.volumeQuadratureRules();
    ASSERT_EQ(order->size(), rules.size());
    ASSERT_EQ(rules.size(), 3u);
    EXPECT_EQ(*order, (std::vector<std::size_t>{3u, 1u, 0u}));
    for (std::size_t i = 0; i < rules.size(); ++i) {
        const auto& region = domain.volumeRegions()[(*order)[i]];
        EXPECT_EQ(rules[i].provenance.cut_topology_revision, region.stable_id);
        EXPECT_EQ(rules[i].provenance.parent_entity, region.parent_cell);
        EXPECT_EQ(rules[i].side, region.side);
    }

    // Two regions with one key: no order, and the rules are still sorted.
    LevelSetInterfaceDomain tied(request);
    auto region = make_region(4, 0, CutIntegrationSide::Negative, 0.25);
    region.stable_id = 99u;
    tied.addVolumeRegion(region);
    region.measure = 0.5;
    tied.addVolumeRegion(region);
    EXPECT_FALSE(tied.volumeRuleRegionOrder().has_value());
    EXPECT_EQ(tied.volumeQuadratureRules().size(), 2u);
}

// sameCutInterfaceVolumeRegionBits compares every field by its bits, the
// stable id and the level-set extrema only when asked, and copies sharing
// their points without reading them.
TEST(LevelSetInterfaceDomain, VolumeRegionBitsCompareEveryFieldAndOptionallyTheCarriedStamps)
{
    constexpr auto except_stamps = VolumeRegionBits::ExceptCarriedStamps;
    CutInterfaceVolumeRegion a;
    a.parent_cell = 3;
    a.stable_id = 11u;
    a.side = CutIntegrationSide::Positive;
    a.parent_measure = 0.5;
    a.measure = 0.5;
    a.volume_fraction = 1.0;
    a.min_level_set_value = 0.125;
    a.max_level_set_value = 0.375;
    a.full_cell_equivalent = true;
    a.topology_id = "cell-3-positive";
    geometry::CutQuadraturePoint point;
    point.point = {{0.25, 0.25, 0.0}};
    point.weight = 0.5;
    a.quadrature_points = std::vector<geometry::CutQuadraturePoint>{point};
    CutInterfaceReferenceSimplex simplex;
    simplex.vertex_count = 3u;
    simplex.vertices[1] = {{1.0, 0.0, 0.0}};
    simplex.vertices[2] = {{0.0, 1.0, 0.0}};
    a.reference_subcells.push_back(simplex);

    auto b = a;
    EXPECT_EQ(b.quadrature_points.data(), a.quadrature_points.data());
    EXPECT_TRUE(sameCutInterfaceVolumeRegionBits(a, b));
    b.stable_id = 12u;
    b.min_level_set_value = 0.25;
    b.max_level_set_value = 0.5;
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, b));
    EXPECT_TRUE(sameCutInterfaceVolumeRegionBits(a, b, except_stamps));
    auto c = a;
    c.max_level_set_value = 0.5;
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c));

    c = b;
    c.measure = std::nextafter(c.measure, Real{1.0});
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));
    c = b;
    c.centroid[0] = Real{-0.0};  // a.centroid[0] is +0.0: equal values, other bits
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));
    c = b;
    c.reference_subcells.front().vertices[2][1] = Real{0.5};
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));
    c = b;
    c.topology_id = "cell-3-negative";
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));
    c = b;
    c.full_cell_equivalent = false;
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));

    // A separate array with the same points is equal; a different point is not.
    c = b;
    c.quadrature_points = std::vector<geometry::CutQuadraturePoint>{point};
    EXPECT_NE(c.quadrature_points.data(), a.quadrature_points.data());
    EXPECT_TRUE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));
    c.quadrature_points.mutate().front().weight = 0.25;
    EXPECT_FALSE(sameCutInterfaceVolumeRegionBits(a, c, except_stamps));
}

TEST(LevelSetInterfaceDomain, InterfaceRulesUseDeterministicMetadataOrdering)
{
    const auto make_domain = [](bool reverse_order) {
        CutInterfaceDomainRequest request;
        request.source = LevelSetInterfaceSource::fromEvaluator("deterministic-interface-source",
                                                                /*layout_revision=*/3,
                                                                /*value_revision=*/19);
        request.interface_marker = 86;

        std::vector<CutInterfaceFragment> fragments;
        auto make_fragment = [](MeshIndex parent_cell,
                                LocalIndex local_fragment_index,
                                Real x_coordinate) {
            CutInterfaceFragment fragment;
            fragment.parent_cell = parent_cell;
            fragment.local_fragment_index = local_fragment_index;
            fragment.measure = 1.0;
            fragment.topology_id = "cell-" + std::to_string(parent_cell) +
                                   "-fragment-" +
                                   std::to_string(local_fragment_index);
            fragment.quadrature_points = {
                CutInterfaceQuadraturePoint{
                    .point = {{x_coordinate, 0.25, 0.0}},
                    .parent_coordinate = {{x_coordinate, 0.25, 0.0}},
                    .normal = {{0.0, 1.0, 0.0}},
                    .weight = 1.0}};
            return fragment;
        };
        fragments.push_back(make_fragment(/*parent_cell=*/7,
                                          /*local_fragment_index=*/0,
                                          0.75));
        fragments.push_back(make_fragment(/*parent_cell=*/4,
                                          /*local_fragment_index=*/1,
                                          0.5));
        fragments.push_back(make_fragment(/*parent_cell=*/4,
                                          /*local_fragment_index=*/0,
                                          0.25));
        if (reverse_order) {
            std::reverse(fragments.begin(), fragments.end());
        }

        LevelSetInterfaceDomain domain(request);
        for (auto& fragment : fragments) {
            domain.addFragment(std::move(fragment));
        }
        return domain;
    };

    const auto forward_rules =
        make_domain(/*reverse_order=*/false).interfaceQuadratureRules();
    const auto reversed_rules =
        make_domain(/*reverse_order=*/true).interfaceQuadratureRules();

    ASSERT_EQ(forward_rules.size(), 3u);
    ASSERT_EQ(reversed_rules.size(), forward_rules.size());
    EXPECT_EQ(forward_rules[0].provenance.parent_entity, 4);
    EXPECT_EQ(forward_rules[0].provenance.cut_topology_id,
              "cell-4-fragment-0");
    EXPECT_EQ(forward_rules[1].provenance.parent_entity, 4);
    EXPECT_EQ(forward_rules[1].provenance.cut_topology_id,
              "cell-4-fragment-1");
    EXPECT_EQ(forward_rules[2].provenance.parent_entity, 7);
    EXPECT_EQ(forward_rules[2].provenance.cut_topology_id,
              "cell-7-fragment-0");

    for (std::size_t i = 0; i < forward_rules.size(); ++i) {
        EXPECT_EQ(reversed_rules[i].provenance.parent_entity,
                  forward_rules[i].provenance.parent_entity);
        EXPECT_EQ(reversed_rules[i].provenance.cut_topology_revision,
                  forward_rules[i].provenance.cut_topology_revision);
        EXPECT_EQ(reversed_rules[i].provenance.cut_topology_id,
                  forward_rules[i].provenance.cut_topology_id);
        ASSERT_EQ(reversed_rules[i].points.size(), forward_rules[i].points.size());
        EXPECT_NEAR(reversed_rules[i].points.front().point[0],
                    forward_rules[i].points.front().point[0],
                    1.0e-14);
    }
}

TEST(LevelSetInterfaceDomain, LinearCellCutsExportFullSideVolumeRules)
{
    CutInterfaceDomainRequest negative_request;
    negative_request.source = LevelSetInterfaceSource::fromEvaluator("full-negative-source");
    negative_request.interface_marker = 83;
    negative_request.quadrature_policy_key = 29;

    LevelSetInterfaceDomain negative_domain(negative_request);
    const LevelSetCellCutInput negative_input{
        .parent_cell = 11,
        .element_type = ElementType::Quad4,
        .node_coordinates = {{{0.0, 0.0, 0.0}},
                             {{1.0, 0.0, 0.0}},
                             {{1.0, 1.0, 0.0}},
                             {{0.0, 1.0, 0.0}}},
        .level_set_values = {-1.0, -1.0, -1.0, -1.0}};
    appendLinearLevelSetCellCut2D(negative_domain, negative_input);

    auto summary = negative_domain.summary();
    EXPECT_EQ(summary.active_fragment_count, 0u);
    EXPECT_EQ(summary.active_volume_region_count, 1u);
    EXPECT_EQ(summary.quadrature_point_count, 0u);
    EXPECT_EQ(summary.volume_quadrature_point_count, 6u);
    EXPECT_EQ(summary.total_quadrature_point_count, 6u);
    EXPECT_NEAR(summary.negative_volume_measure, 1.0, 1.0e-14);
    EXPECT_NEAR(summary.positive_volume_measure, 0.0, 1.0e-14);

    auto rules = negative_domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_EQ(rules.front().kind, CutQuadratureKind::Volume);
    EXPECT_EQ(rules.front().side, CutIntegrationSide::Negative);
    EXPECT_EQ(rules.front().provenance.parent_entity, 11);
    EXPECT_EQ(rules.front().provenance.marker, 83);
    EXPECT_EQ(rules.front().provenance.predicate_policy_key, 29u);
    EXPECT_NEAR(rules.front().parent_measure, 1.0, 1.0e-14);
    EXPECT_NEAR(rules.front().measure, 1.0, 1.0e-14);
    EXPECT_TRUE(rules.front().full_cell_equivalent);
    ASSERT_EQ(rules.front().points.size(), 6u);
    EXPECT_NEAR(integrateWeight(rules.front()), 1.0, 1.0e-14);

    CutInterfaceDomainRequest positive_request;
    positive_request.source = LevelSetInterfaceSource::fromEvaluator("full-positive-source");
    positive_request.interface_marker = 84;

    LevelSetInterfaceDomain positive_domain(positive_request);
    const LevelSetCellCutInput positive_input{
        .parent_cell = 12,
        .element_type = ElementType::Quad4,
        .node_coordinates = negative_input.node_coordinates,
        .level_set_values = {1.0, 1.0, 1.0, 1.0}};
    appendLinearLevelSetCellCut2D(positive_domain, positive_input);

    summary = positive_domain.summary();
    EXPECT_EQ(summary.active_fragment_count, 0u);
    EXPECT_EQ(summary.active_volume_region_count, 1u);
    EXPECT_EQ(summary.quadrature_point_count, 0u);
    EXPECT_EQ(summary.volume_quadrature_point_count, 6u);
    EXPECT_EQ(summary.total_quadrature_point_count, 6u);
    EXPECT_NEAR(summary.negative_volume_measure, 0.0, 1.0e-14);
    EXPECT_NEAR(summary.positive_volume_measure, 1.0, 1.0e-14);

    rules = positive_domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_EQ(rules.front().side, CutIntegrationSide::Positive);
    EXPECT_EQ(rules.front().provenance.parent_entity, 12);
    EXPECT_EQ(rules.front().provenance.marker, 84);
    EXPECT_NEAR(rules.front().measure, 1.0, 1.0e-14);
    EXPECT_TRUE(rules.front().full_cell_equivalent);
    ASSERT_EQ(rules.front().points.size(), 6u);
}

TEST(LevelSetInterfaceDomain, LinearCellCutsExportCutSideVolumeRules)
{
    CutInterfaceDomainRequest square_request;
    square_request.source = LevelSetInterfaceSource::fromEvaluator("cut-square-source");
    square_request.interface_marker = 85;
    square_request.volume_quadrature_order = 2;

    LevelSetInterfaceDomain square_domain(square_request);
    const LevelSetCellCutInput square_input{
        .parent_cell = 13,
        .element_type = ElementType::Quad4,
        .node_coordinates = {{{0.0, 0.0, 0.0}},
                             {{1.0, 0.0, 0.0}},
                             {{1.0, 1.0, 0.0}},
                             {{0.0, 1.0, 0.0}}},
        .level_set_values = {-0.5, 0.5, 0.5, -0.5}};
    appendLinearLevelSetCellCut2D(square_domain, square_input);

    auto summary = square_domain.summary();
    EXPECT_EQ(summary.active_fragment_count, 1u);
    EXPECT_EQ(summary.active_volume_region_count, 2u);
    EXPECT_EQ(summary.volume_quadrature_point_count, 12u);
    EXPECT_EQ(summary.total_quadrature_point_count,
              summary.quadrature_point_count + 12u);
    EXPECT_NEAR(summary.negative_volume_measure, 0.5, 1.0e-14);
    EXPECT_NEAR(summary.positive_volume_measure, 0.5, 1.0e-14);
    ASSERT_EQ(square_domain.volumeRegions().size(), 2u);
    for (const auto& region : square_domain.volumeRegions()) {
        ASSERT_FALSE(region.reference_subcells.empty());
        for (const auto& subcell : region.reference_subcells) {
            EXPECT_EQ(subcell.vertex_count, 3u);
            EXPECT_DOUBLE_EQ(subcell.measure_scale, 1.0);
        }
    }

    auto rules = square_domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 2u);
    EXPECT_EQ(rules[0].side, CutIntegrationSide::Negative);
    EXPECT_EQ(rules[1].side, CutIntegrationSide::Positive);
    EXPECT_FALSE(rules[0].full_cell_equivalent);
    EXPECT_FALSE(rules[1].full_cell_equivalent);
    EXPECT_NEAR(rules[0].measure, 0.5, 1.0e-14);
    EXPECT_NEAR(rules[1].measure, 0.5, 1.0e-14);
    EXPECT_NEAR(integrateWeight(rules[0]) + integrateWeight(rules[1]), 1.0, 1.0e-14);
    EXPECT_EQ(rules[0].exact_polynomial_order, 2);
    EXPECT_EQ(rules[0].policy.name, "quadratic-subcell-level-set-volume");
    ASSERT_EQ(rules[0].points.size(), 6u);
    ASSERT_EQ(rules[1].points.size(), 6u);
    EXPECT_NEAR(integrateCoordinate(rules[0], 0), 0.125, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[0], 1), 0.25, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 0), 0.375, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 1), 0.25, 1.0e-14);
    EXPECT_NEAR(integrateSquaredRadius(rules[0], 2), 5.0 / 24.0, 1.0e-14);
    EXPECT_NEAR(integrateSquaredRadius(rules[1], 2), 11.0 / 24.0, 1.0e-14);

    CutInterfaceDomainRequest tetra_request;
    tetra_request.source = LevelSetInterfaceSource::fromEvaluator("cut-tetra-source");
    tetra_request.interface_marker = 86;
    tetra_request.volume_quadrature_order = 2;

    LevelSetInterfaceDomain tetra_domain(tetra_request);
    const LevelSetCellCutInput tetra_input{
        .parent_cell = 14,
        .element_type = ElementType::Tetra4,
        .node_coordinates = {{{0.0, 0.0, 0.0}},
                             {{1.0, 0.0, 0.0}},
                             {{0.0, 1.0, 0.0}},
                             {{0.0, 0.0, 1.0}}},
        .level_set_values = {-0.5, 0.5, 0.5, 0.5}};
    appendLinearLevelSetCellCut3D(tetra_domain, tetra_input);

    summary = tetra_domain.summary();
    EXPECT_EQ(summary.active_fragment_count, 1u);
    EXPECT_EQ(summary.active_volume_region_count, 2u);
    EXPECT_EQ(summary.total_quadrature_point_count,
              summary.quadrature_point_count +
                  summary.volume_quadrature_point_count);
    ASSERT_EQ(tetra_domain.volumeRegions().size(), 2u);
    for (const auto& region : tetra_domain.volumeRegions()) {
        ASSERT_FALSE(region.reference_subcells.empty());
        for (const auto& subcell : region.reference_subcells) {
            EXPECT_EQ(subcell.vertex_count, 4u);
            EXPECT_DOUBLE_EQ(subcell.measure_scale, 1.0);
        }
    }

    rules = tetra_domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 2u);
    EXPECT_EQ(rules[0].side, CutIntegrationSide::Negative);
    EXPECT_EQ(rules[1].side, CutIntegrationSide::Positive);
    EXPECT_FALSE(rules[0].full_cell_equivalent);
    EXPECT_FALSE(rules[1].full_cell_equivalent);
    EXPECT_NEAR(rules[0].parent_measure, 1.0 / 6.0, 1.0e-14);
    EXPECT_NEAR(rules[0].volume_fraction, 1.0 / 8.0, 1.0e-14);
    EXPECT_NEAR(rules[1].volume_fraction, 7.0 / 8.0, 1.0e-14);
    EXPECT_NEAR(rules[0].measure, 1.0 / 48.0, 1.0e-14);
    EXPECT_NEAR(rules[1].measure, 7.0 / 48.0, 1.0e-14);
    EXPECT_EQ(rules[0].exact_polynomial_order, 2);
    EXPECT_EQ(rules[0].policy.name, "quadratic-subcell-level-set-volume");
    EXPECT_GT(rules[0].points.size(), 1u);
    EXPECT_GT(rules[1].points.size(), 1u);
    EXPECT_NEAR(integrateWeight(rules[0]), 1.0 / 48.0, 1.0e-14);
    EXPECT_NEAR(integrateWeight(rules[1]), 7.0 / 48.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[0], 0), 1.0 / 384.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[0], 1), 1.0 / 384.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[0], 2), 1.0 / 384.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 0), 5.0 / 128.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 1), 5.0 / 128.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 2), 5.0 / 128.0, 1.0e-14);
    EXPECT_NEAR(integrateSquaredRadius(rules[0], 3), 1.0 / 640.0, 1.0e-14);
    EXPECT_NEAR(integrateSquaredRadius(rules[1], 3), 31.0 / 640.0, 1.0e-14);
}

TEST(LevelSetInterfaceDomain, CutVolumeRulesConserveConstantsForSupportedElementTypes)
{
    struct Case {
        ElementType element_type{ElementType::Unknown};
        bool three_dimensional{false};
        std::vector<std::array<Real, 3>> node_coordinates{};
        std::vector<Real> level_set_values{};
        Real parent_measure{0.0};
    };

    const std::vector<std::array<Real, 3>> triangle_nodes{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}}};
    const std::vector<std::array<Real, 3>> quad_nodes{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{0.0, 1.0, 0.0}}};
    const std::vector<std::array<Real, 3>> tetra_nodes{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
        {{0.0, 0.0, 1.0}}};

    const std::vector<Case> cases{
        Case{ElementType::Triangle3, false, triangle_nodes, {-0.5, 0.5, -0.5}, 0.5},
        Case{ElementType::Triangle6, false, triangle_nodes, {-0.5, 0.5, -0.5}, 0.5},
        Case{ElementType::Quad4, false, quad_nodes, {-0.5, 0.5, 0.5, -0.5}, 1.0},
        Case{ElementType::Quad8, false, quad_nodes, {-0.5, 0.5, 0.5, -0.5}, 1.0},
        Case{ElementType::Quad9, false, quad_nodes, {-0.5, 0.5, 0.5, -0.5}, 1.0},
        Case{ElementType::Tetra4, true, tetra_nodes, {-0.5, 0.5, 0.5, 0.5}, 1.0 / 6.0},
        Case{ElementType::Tetra10, true, tetra_nodes, {-0.5, 0.5, 0.5, 0.5}, 1.0 / 6.0}};

    int marker = 91;
    MeshIndex parent_cell = 100;
    for (const auto& c : cases) {
        CutInterfaceDomainRequest request;
        request.source = LevelSetInterfaceSource::fromEvaluator("constant-volume-source");
        request.interface_marker = marker++;
        request.volume_quadrature_order = 3;

        LevelSetInterfaceDomain domain(request);
        const LevelSetCellCutInput input{
            .parent_cell = parent_cell++,
            .element_type = c.element_type,
            .node_coordinates = c.node_coordinates,
            .level_set_values = c.level_set_values};
        if (c.three_dimensional) {
            appendLinearLevelSetCellCut3D(domain, input);
        } else {
            appendLinearLevelSetCellCut2D(domain, input);
        }

        const auto rules = domain.volumeQuadratureRules();
        ASSERT_EQ(rules.size(), 2u);
        Real measure_sum = 0.0;
        Real weight_sum = 0.0;
        for (const auto& rule : rules) {
            EXPECT_TRUE(rule.exact_for_constants);
            // Both cutters reach the requested degree 3.
            EXPECT_EQ(rule.exact_polynomial_order, 3);
            EXPECT_NEAR(rule.parent_measure, c.parent_measure, 1.0e-14);
            measure_sum += rule.measure;
            for (const auto& point : rule.points) {
                weight_sum += point.weight;
            }
        }
        EXPECT_NEAR(measure_sum, c.parent_measure, 1.0e-14);
        EXPECT_NEAR(weight_sum, c.parent_measure, 1.0e-14);
    }
}

TEST(LevelSetInterfaceDomain, PlanarPolygonQuadraticRuleIntegratesTetrahedralCuts)
{
    const std::vector<std::array<Real, 3>> unit_tetrahedron{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
        {{0.0, 0.0, 1.0}}};

    CutInterfaceDomainRequest triangle_request;
    triangle_request.source =
        LevelSetInterfaceSource::fromEvaluator("planar-triangle-order-two");
    triangle_request.interface_marker = 189;
    triangle_request.interface_quadrature_order = 2;
    LevelSetInterfaceDomain triangle_domain(triangle_request);
    appendLinearLevelSetCellCut3D(
        triangle_domain,
        LevelSetCellCutInput{.parent_cell = 23,
                             .element_type = ElementType::Tetra4,
                             .node_coordinates = unit_tetrahedron,
                             .level_set_values = {-1.0, 1.0, 1.0, 1.0}});

    const auto triangle_rules = triangle_domain.interfaceQuadratureRules();
    ASSERT_EQ(triangle_rules.size(), 1u);
    const auto& triangle_rule = triangle_rules.front();
    ASSERT_EQ(triangle_rule.points.size(), 3u);
    EXPECT_EQ(triangle_rule.exact_polynomial_order, 2);
    EXPECT_EQ(triangle_rule.policy.polynomial_order, 2);
    EXPECT_EQ(triangle_rule.provenance.achieved_quadrature_order, 2);
    EXPECT_NEAR(integrateWeight(triangle_rule), std::sqrt(3.0) / 8.0, 1.0e-14);
    EXPECT_NEAR(integrateMonomial3D(triangle_rule, 2, 0, 0),
                std::sqrt(3.0) / 192.0, 2.0e-15);
    EXPECT_NEAR(integrateMonomial3D(triangle_rule, 1, 1, 0),
                std::sqrt(3.0) / 384.0, 2.0e-15);
    for (const auto& point : triangle_rule.points) {
        EXPECT_GT(point.weight, 0.0);
        EXPECT_NEAR(point.weight, point.reference_measure_factor / 6.0, 1.0e-14);
        EXPECT_NEAR(point.normal[0], 1.0 / std::sqrt(3.0), 1.0e-14);
        EXPECT_NEAR(point.normal[1], 1.0 / std::sqrt(3.0), 1.0e-14);
        EXPECT_NEAR(point.normal[2], 1.0 / std::sqrt(3.0), 1.0e-14);
    }

    CutInterfaceDomainRequest quad_request;
    quad_request.source =
        LevelSetInterfaceSource::fromEvaluator("planar-quadrilateral-order-two");
    quad_request.interface_marker = 190;
    quad_request.interface_quadrature_order = 2;
    LevelSetInterfaceDomain quad_domain(quad_request);
    const LevelSetCellCutInput quad_input{
        .parent_cell = 24,
        .element_type = ElementType::Tetra4,
        .node_coordinates = unit_tetrahedron,
        .level_set_values = {-1.0, -1.0, 1.0, 1.0}};
    appendLinearLevelSetCellCut3D(quad_domain, quad_input);

    const auto quad_rules = quad_domain.interfaceQuadratureRules();
    ASSERT_EQ(quad_rules.size(), 1u);
    const auto& quad_rule = quad_rules.front();
    ASSERT_EQ(quad_rule.points.size(), 6u);
    EXPECT_EQ(quad_rule.exact_polynomial_order, 2);
    EXPECT_EQ(quad_rule.policy.polynomial_order, 2);
    EXPECT_EQ(quad_rule.provenance.achieved_quadrature_order, 2);
    EXPECT_NEAR(integrateWeight(quad_rule), std::sqrt(2.0) / 4.0, 1.0e-14);
    EXPECT_NEAR(integrateMonomial3D(quad_rule, 2, 0, 0),
                std::sqrt(2.0) / 48.0, 2.0e-15);
    EXPECT_NEAR(integrateMonomial3D(quad_rule, 1, 1, 0),
                std::sqrt(2.0) / 64.0, 2.0e-15);
    EXPECT_NEAR(integrateMonomial3D(quad_rule, 0, 1, 1),
                std::sqrt(2.0) / 96.0, 2.0e-15);
    for (const auto& point : quad_rule.points) {
        EXPECT_GT(point.weight, 0.0);
        EXPECT_NEAR(point.weight, point.reference_measure_factor / 6.0, 1.0e-14);
        EXPECT_NEAR(point.normal[0], 0.0, 1.0e-14);
        EXPECT_NEAR(point.normal[1], 1.0 / std::sqrt(2.0), 1.0e-14);
        EXPECT_NEAR(point.normal[2], 1.0 / std::sqrt(2.0), 1.0e-14);
    }

    CutInterfaceDomainRequest quad_order_one_request = quad_request;
    quad_order_one_request.interface_quadrature_order = 1;
    LevelSetInterfaceDomain quad_order_one_domain(quad_order_one_request);
    appendLinearLevelSetCellCut3D(quad_order_one_domain, quad_input);
    const auto quad_order_one_rules = quad_order_one_domain.interfaceQuadratureRules();
    ASSERT_EQ(quad_order_one_rules.size(), 1u);
    const auto& quad_order_one_rule = quad_order_one_rules.front();
    ASSERT_EQ(quad_order_one_rule.points.size(), 1u);
    EXPECT_EQ(quad_order_one_rule.exact_polynomial_order, 1);
    EXPECT_EQ(quad_order_one_rule.policy.name, "linear-level-set-interface");
    EXPECT_NEAR(quad_order_one_rule.points.front().point[0], 0.25, 1.0e-14);
    EXPECT_NEAR(quad_order_one_rule.points.front().point[1], 0.25, 1.0e-14);
    EXPECT_NEAR(quad_order_one_rule.points.front().point[2], 0.25, 1.0e-14);
    EXPECT_NEAR(quad_order_one_rule.points.front().weight,
                std::sqrt(2.0) / 4.0,
                1.0e-14);

    // The backend's achieved order limits the rule; the request is recorded.
    CutInterfaceDomainRequest limited_order_request = quad_request;
    limited_order_request.interface_quadrature_order = 3;
    limited_order_request.achieved_interface_quadrature_order = 2;
    LevelSetInterfaceDomain limited_order_domain(limited_order_request);
    appendLinearLevelSetCellCut3D(limited_order_domain, quad_input);
    const auto limited_order_rules = limited_order_domain.interfaceQuadratureRules();
    ASSERT_EQ(limited_order_rules.size(), 1u);
    EXPECT_EQ(limited_order_rules.front().exact_polynomial_order, 2);
    EXPECT_EQ(limited_order_rules.front().provenance.requested_quadrature_order, 3);
    EXPECT_EQ(limited_order_rules.front().provenance.achieved_quadrature_order, 2);

    CutInterfaceDomainRequest unsupported_order_request = quad_request;
    unsupported_order_request.interface_quadrature_order =
        interfaces::kMaximumPlanarPolygonInterfaceOrder + 1;
    LevelSetInterfaceDomain unsupported_order_domain(unsupported_order_request);
    appendLinearLevelSetCellCut3D(unsupported_order_domain, quad_input);
    EXPECT_THROW(unsupported_order_domain.interfaceQuadratureRules(),
                 std::invalid_argument);
}

TEST(LevelSetInterfaceDomain, PlanarPolygonRuleIsExactToTheRequestedDegree)
{
    // A convex pentagon in a tilted plane; its parent coordinates are an affine
    // image of the points.
    const std::array<Real, 3> origin{{0.2, -0.1, 0.3}};
    const std::array<Real, 3> e1{{0.8, 0.0, 0.6}};
    const std::array<Real, 3> e2{{0.0, 1.0, 0.0}};
    const std::vector<std::array<Real, 2>> planar{
        {{0.0, 0.0}}, {{1.0, 0.0}}, {{1.3, 0.7}}, {{0.6, 1.2}}, {{-0.2, 0.6}}};
    const auto lift = [&](const std::array<Real, 2>& uv) {
        std::array<Real, 3> x{};
        for (std::size_t c = 0; c < 3u; ++c) {
            x[c] = origin[c] + uv[0] * e1[c] + uv[1] * e2[c];
        }
        return x;
    };

    // Reference integrals over the same fan with a 121-point rule exact to degree 20.
    const quadrature::TriangleQuadrature reference(20);
    const auto referenceIntegral = [&](const std::array<int, 3>& power) {
        Real total = 0.0;
        for (std::size_t i = 1; i + 1 < planar.size(); ++i) {
            const auto a = lift(planar[0]);
            const auto b = lift(planar[i]);
            const auto c = lift(planar[i + 1]);
            // e1 and e2 are orthonormal, so the area is the planar area.
            const Real area = 0.5 * std::abs((planar[i][0] - planar[0][0]) * (planar[i + 1][1] - planar[0][1]) -
                                             (planar[i][1] - planar[0][1]) * (planar[i + 1][0] - planar[0][0]));
            for (std::size_t q = 0; q < reference.num_points(); ++q) {
                const auto xi = reference.point(q);
                Real value = 1.0;
                for (std::size_t d = 0; d < 3u; ++d) {
                    const Real x = (1.0 - xi[0] - xi[1]) * a[d] + xi[0] * b[d] + xi[1] * c[d];
                    value *= std::pow(x, power[d]);
                }
                total += 2.0 * area * reference.weight(q) * value;
            }
        }
        return total;
    };

    Real polygon_area = 0.0;
    for (std::size_t i = 0; i < planar.size(); ++i) {
        const auto& p = planar[i];
        const auto& q = planar[(i + 1) % planar.size()];
        polygon_area += 0.5 * (p[0] * q[1] - q[0] * p[1]);
    }

    for (const int order : {3, 4, 6, 10}) {
        SCOPED_TRACE(order);
        CutInterfaceDomainRequest request;
        request.source = LevelSetInterfaceSource::fromEvaluator("planar-polygon-degree");
        request.interface_marker = 192;
        request.interface_quadrature_order = order;

        CutInterfaceFragment fragment;
        fragment.kind = CutInterfaceFragmentKind::Polygon;
        fragment.parent_cell = 4;
        fragment.measure = polygon_area;
        fragment.normal = {{-0.6, 0.0, 0.8}};
        for (const auto& uv : planar) {
            const auto x = lift(uv);
            fragment.vertices.push_back(CutInterfaceVertex{
                .point = x,
                .parent_coordinate = {{2.0 * x[0] + 1.0, 2.0 * x[1], 2.0 * x[2] - 1.0}}});
        }

        LevelSetInterfaceDomain domain(request);
        domain.addFragment(std::move(fragment));
        const auto rules = domain.interfaceQuadratureRules();
        ASSERT_EQ(rules.size(), 1u);
        const auto& rule = rules.front();
        EXPECT_EQ(rule.exact_polynomial_order, order);
        EXPECT_NEAR(integrateWeight(rule), polygon_area, 1.0e-14);
        for (const auto& point : rule.points) {
            EXPECT_GT(point.weight, 0.0);
            for (std::size_t d = 0; d < 3u; ++d) {
                const Real expected_parent = d == 0 ? 2.0 * point.point[0] + 1.0
                                                    : (d == 1 ? 2.0 * point.point[1]
                                                              : 2.0 * point.point[2] - 1.0);
                EXPECT_NEAR(point.parent_coordinate[d], expected_parent, 1.0e-13);
            }
        }

        for (int px = 0; px <= order; ++px) {
            for (int py = 0; px + py <= order; ++py) {
                for (int pz = 0; px + py + pz <= order; ++pz) {
                    Real integral = 0.0;
                    for (const auto& point : rule.points) {
                        integral += point.weight * std::pow(point.point[0], px) *
                                    std::pow(point.point[1], py) * std::pow(point.point[2], pz);
                    }
                    const Real expected = referenceIntegral({{px, py, pz}});
                    EXPECT_NEAR(integral, expected, 1.0e-12 * std::max<Real>(1.0, std::abs(expected)))
                        << "x^" << px << " y^" << py << " z^" << pz;
                }
            }
        }
    }
}

TEST(LevelSetInterfaceDomain,
     PlanarPolygonQuadraticRuleInterpolatesParentCoordinatesAndNormalizesMeasure)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator(
        "planar-polygon-parent-coordinate-normalization");
    request.interface_marker = 191;
    request.interface_quadrature_order = 2;

    CutInterfaceFragment fragment;
    fragment.kind = CutInterfaceFragmentKind::Polygon;
    fragment.parent_cell = 25;
    fragment.measure = 2.5;
    fragment.normal = {{0.0, 0.0, 1.0}};
    fragment.vertices = {
        CutInterfaceVertex{.point = {{0.0, 0.0, 0.0}},
                           .parent_coordinate = {{10.0, 20.0, 30.0}}},
        CutInterfaceVertex{.point = {{2.0, 0.0, 0.0}},
                           .parent_coordinate = {{14.0, 20.0, 30.0}}},
        CutInterfaceVertex{.point = {{0.0, 1.0, 0.0}},
                           .parent_coordinate = {{10.0, 23.0, 30.0}}},
    };

    LevelSetInterfaceDomain domain(request);
    domain.addFragment(std::move(fragment));
    const auto rules = domain.interfaceQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    const auto& rule = rules.front();
    ASSERT_EQ(rule.points.size(), 3u);
    EXPECT_NEAR(integrateWeight(rule), 2.5, 1.0e-14);

    const std::array<std::array<Real, 3>, 3> expected_points{{
        {{1.0 / 3.0, 1.0 / 6.0, 0.0}},
        {{4.0 / 3.0, 1.0 / 6.0, 0.0}},
        {{1.0 / 3.0, 2.0 / 3.0, 0.0}},
    }};
    const std::array<std::array<Real, 3>, 3> expected_parent_coordinates{{
        {{32.0 / 3.0, 20.5, 30.0}},
        {{38.0 / 3.0, 20.5, 30.0}},
        {{32.0 / 3.0, 22.0, 30.0}},
    }};
    for (std::size_t point_index = 0; point_index < rule.points.size(); ++point_index) {
        const auto& point = rule.points[point_index];
        EXPECT_GT(point.weight, 0.0);
        EXPECT_GT(point.reference_measure_factor, 0.0);
        EXPECT_NEAR(point.weight, 5.0 / 6.0, 1.0e-14);
        EXPECT_NEAR(point.reference_measure_factor, 5.0, 1.0e-14);
        for (std::size_t component = 0; component < 3u; ++component) {
            EXPECT_NEAR(point.point[component],
                        expected_points[point_index][component],
                        1.0e-14);
            EXPECT_NEAR(point.parent_coordinate[component],
                        expected_parent_coordinates[point_index][component],
                        1.0e-14);
        }
        EXPECT_NEAR(point.normal[0], 0.0, 1.0e-14);
        EXPECT_NEAR(point.normal[1], 0.0, 1.0e-14);
        EXPECT_NEAR(point.normal[2], 1.0, 1.0e-14);
    }
}

TEST(LevelSetInterfaceDomain, PlanarCutVolumeSupportsPositiveOrderFiveRules)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("order-five-volume-source");
    request.interface_marker = 188;
    request.volume_quadrature_order = 5;

    LevelSetInterfaceDomain domain(request);
    const LevelSetCellCutInput input{
        .parent_cell = 22,
        .element_type = ElementType::Triangle3,
        .node_coordinates = {{{0.0, 0.0, 0.0}},
                             {{1.0, 0.0, 0.0}},
                             {{0.0, 1.0, 0.0}}},
        .level_set_values = {-1.0, -1.0, -1.0}};
    appendLinearLevelSetCellCut2D(domain, input);

    const auto rules = domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    const auto& rule = rules.front();
    EXPECT_EQ(rule.exact_polynomial_order, 5);
    EXPECT_EQ(rule.provenance.achieved_quadrature_order, 5);
    EXPECT_EQ(rule.policy.name, "high-order-subcell-level-set-volume");
    ASSERT_EQ(rule.points.size(), 7u);
    for (const auto& point : rule.points) {
        EXPECT_GT(point.weight, 0.0);
    }
    EXPECT_NEAR(integrateWeight(rule), 0.5, 1.0e-14);
    EXPECT_NEAR(integrateMonomial2D(rule, 3, 2), 1.0 / 420.0, 1.0e-14);
}

TEST(LevelSetInterfaceDomain, CutVolumeQuadratureConvergesForQuadraticFields)
{
    constexpr Real exact = Real{1.0} / Real{6.0};
    const Real coarse_error =
        std::abs(integrateQuadraticCutVolumeOnUnitTriangle(/*cells_per_axis=*/8) - exact);
    const Real fine_error =
        std::abs(integrateQuadraticCutVolumeOnUnitTriangle(/*cells_per_axis=*/16) - exact);

    EXPECT_LT(coarse_error, 1.0e-12);
    EXPECT_LT(fine_error, 1.0e-12);
}

TEST(LevelSetInterfaceDomain, LinearCellCutsExportTriangleVolumeCentroids)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("cut-triangle-source");
    request.interface_marker = 87;

    LevelSetInterfaceDomain domain(request);
    const LevelSetCellCutInput input{
        .parent_cell = 15,
        .element_type = ElementType::Triangle3,
        .node_coordinates = {{{0.0, 0.0, 0.0}},
                             {{1.0, 0.0, 0.0}},
                             {{0.0, 1.0, 0.0}}},
        .level_set_values = {-0.5, 0.5, -0.5}};
    appendLinearLevelSetCellCut2D(domain, input);

    const auto rules = domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 2u);
    EXPECT_EQ(rules[0].side, CutIntegrationSide::Negative);
    EXPECT_EQ(rules[1].side, CutIntegrationSide::Positive);
    EXPECT_NEAR(rules[0].measure, 3.0 / 8.0, 1.0e-14);
    EXPECT_NEAR(rules[1].measure, 1.0 / 8.0, 1.0e-14);
    EXPECT_NEAR(rules[0].measure + rules[1].measure, 0.5, 1.0e-14);
    ASSERT_EQ(rules[0].points.size(), 6u);
    ASSERT_EQ(rules[1].points.size(), 3u);
    EXPECT_NEAR(integrateCoordinate(rules[0], 0), 1.0 / 12.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[0], 1), 7.0 / 48.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 0), 1.0 / 12.0, 1.0e-14);
    EXPECT_NEAR(integrateCoordinate(rules[1], 1), 1.0 / 48.0, 1.0e-14);
}

TEST(LevelSetInterfaceDomain, ConfigurableQuadratureOrderIsRecordedAndValidated)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("quadrature-order-source");
    request.interface_marker = 82;
    request.quadrature_order = 0;

    LevelSetInterfaceDomain domain(request);
    CutInterfaceFragment segment;
    segment.parent_cell = 3;
    segment.kind = CutInterfaceFragmentKind::Segment;
    segment.measure = 1.0;
    segment.topology_id = "constant-order-segment";
    segment.quadrature_points = {
        CutInterfaceQuadraturePoint{.point = {{0.5, 0.0, 0.0}},
                                    .parent_coordinate = {{0.5, 0.0, 0.0}},
                                    .normal = {{1.0, 0.0, 0.0}},
                                    .weight = 1.0}};
    domain.addFragment(segment);

    const auto constant_rules = domain.interfaceQuadratureRules();
    ASSERT_EQ(constant_rules.size(), 1u);
    EXPECT_EQ(constant_rules.front().exact_polynomial_order, 0);
    EXPECT_EQ(constant_rules.front().policy.polynomial_order, 0);
    EXPECT_EQ(constant_rules.front().policy.name, "constant-level-set-interface");
    EXPECT_EQ(constant_rules.front().provenance.construction,
              CutQuadratureConstructionKind::PrescribedInterfaceSamples);

    CutInterfaceDomainRequest linear_request = request;
    linear_request.quadrature_order = 1;
    const auto linear_rule = domain.fragments().front().toCutQuadratureRule(linear_request);
    EXPECT_EQ(linear_rule.exact_polynomial_order, 1);
    EXPECT_EQ(linear_rule.policy.polynomial_order, 1);
    EXPECT_EQ(linear_rule.policy.name, "linear-level-set-interface");
    EXPECT_EQ(linear_rule.policy.kind, CutQuadratureConstructionKind::PrescribedInterfaceSamples);

    CutInterfaceDomainRequest high_order_request = request;
    high_order_request.quadrature_order = 2;
    EXPECT_THROW((void)domain.fragments().front().toCutQuadratureRule(high_order_request),
                 std::invalid_argument);

    CutInterfaceVolumeRegion region;
    region.parent_cell = 8;
    region.side = CutIntegrationSide::Negative;
    region.parent_measure = 2.0;
    region.measure = 0.5;
    region.volume_fraction = 0.25;
    region.centroid = {{0.25, 0.5, 0.0}};
    region.topology_id = "cut-volume-region";
    domain.addVolumeRegion(region);

    const auto mixed_summary = domain.summary();
    EXPECT_EQ(mixed_summary.quadrature_point_count, 1u);
    EXPECT_EQ(mixed_summary.volume_quadrature_point_count, 1u);
    EXPECT_EQ(mixed_summary.total_quadrature_point_count, 2u);

    const auto volume_rule = domain.volumeRegions().front().toCutQuadratureRule(linear_request);
    EXPECT_EQ(volume_rule.exact_polynomial_order, 1);
    EXPECT_EQ(volume_rule.policy.polynomial_order, 1);
    EXPECT_EQ(volume_rule.policy.name, "linear-moment-fitted-level-set-volume");
    EXPECT_TRUE(volume_rule.policy.moment_fitted);

    const auto high_order_volume_rule =
        domain.volumeRegions().front().toCutQuadratureRule(high_order_request);
    EXPECT_EQ(high_order_volume_rule.exact_polynomial_order, 1);
    EXPECT_EQ(high_order_volume_rule.policy.polynomial_order, 1);
    EXPECT_EQ(high_order_volume_rule.policy.name, "linear-moment-fitted-level-set-volume");
    EXPECT_TRUE(high_order_volume_rule.policy.moment_fitted);
    EXPECT_NEAR(high_order_volume_rule.measure, 0.5, 1.0e-14);
    ASSERT_EQ(high_order_volume_rule.points.size(), 1u);
    EXPECT_NEAR(high_order_volume_rule.points.front().weight, 0.5, 1.0e-14);
}

TEST(LevelSetInterfaceDomain, CurvedPatchUsesStoredHighOrderQuadratureMetadata)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("curved-patch-source");
    request.interface_marker = 94;
    request.interface_quadrature_order = 2;
    request.implicit_geometry_mode = "HighOrderImplicit";
    request.implicit_quadrature_backend = "SayeHyperrectangle";

    CutInterfaceFragment patch;
    patch.parent_cell = 12;
    patch.kind = CutInterfaceFragmentKind::CurvedPatch;
    patch.measure = 0.5;
    patch.topology_id = "cell-12-root-polished-branch";
    patch.branch_id = patch.topology_id;
    patch.root_polished = true;
    patch.root_finder_iterations = 7;
    patch.max_root_residual = 1.0e-11;
    patch.min_gradient_norm = 0.75;
    patch.quadrature_points = {
        CutInterfaceQuadraturePoint{
            .point = {{0.25, 0.125, 0.0}},
            .parent_coordinate = {{0.25, 0.125, 0.0}},
            .normal = {{0.0, 1.0, 0.0}},
            .weight = 0.25,
            .reference_measure_factor = 0.5,
            .level_set_residual = 1.0e-11,
            .gradient_norm = 0.75},
        CutInterfaceQuadraturePoint{
            .point = {{0.75, 0.375, 0.0}},
            .parent_coordinate = {{0.75, 0.375, 0.0}},
            .normal = {{0.0, 1.0, 0.0}},
            .weight = 0.25,
            .reference_measure_factor = 0.5,
            .level_set_residual = 2.0e-11,
            .gradient_norm = 0.8}};

    const auto rule = patch.toCutQuadratureRule(request);
    EXPECT_TRUE(rule.curved_geometry);
    EXPECT_EQ(rule.exact_polynomial_order, 2);
    EXPECT_EQ(rule.policy.name, "root-polished-level-set-interface");
    EXPECT_EQ(rule.policy.kind, CutQuadratureConstructionKind::CurvedTopologySubdivision);
    EXPECT_EQ(rule.provenance.implicit_geometry_mode, "HighOrderImplicit");
    EXPECT_EQ(rule.provenance.implicit_quadrature_backend, "SayeHyperrectangle");
    ASSERT_EQ(rule.points.size(), 2u);
    EXPECT_NEAR(rule.points.front().reference_measure_factor, 0.5, 1.0e-14);
    EXPECT_NEAR(rule.points.front().level_set_residual, 1.0e-11, 1.0e-20);
    EXPECT_NEAR(rule.points.back().gradient_norm, 0.8, 1.0e-14);
}

TEST(LevelSetInterfaceDomain, DefinesCutVolumeQuadratureOrderPolicy)
{
    EXPECT_EQ(minimumLevelSetCutVolumeQuadratureOrder(/*geometry_order=*/1,
                                                     /*field_order=*/1,
                                                     /*form_order=*/1),
              1);
    EXPECT_EQ(defaultLevelSetCutVolumeQuadratureOrder(/*geometry_order=*/1,
                                                     /*field_order=*/1,
                                                     /*form_order=*/1),
              1);
    EXPECT_EQ(minimumLevelSetCutVolumeQuadratureOrder(/*geometry_order=*/2,
                                                     /*field_order=*/1,
                                                     /*form_order=*/1),
              2);
    EXPECT_EQ(minimumLevelSetCutVolumeQuadratureOrder(/*geometry_order=*/1,
                                                     /*field_order=*/2,
                                                     /*form_order=*/1),
              2);
    EXPECT_EQ(defaultLevelSetCutVolumeQuadratureOrder(/*geometry_order=*/1,
                                                     /*field_order=*/1,
                                                     /*form_order=*/3),
              3);
    EXPECT_EQ(implementedLevelSetCutVolumeExactOrder(0), 0);
    EXPECT_EQ(implementedLevelSetCutVolumeExactOrder(1), 1);
    EXPECT_EQ(implementedLevelSetCutVolumeExactOrder(3), 2);
}

TEST(LevelSetInterfaceDomain, SeparateInterfaceAndVolumeQuadratureOrders)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromEvaluator("split-order-source");
    request.interface_marker = 88;
    request.quadrature_order = 1;
    request.interface_quadrature_order = 0;
    request.volume_quadrature_order = 1;

    LevelSetInterfaceDomain domain(request);
    CutInterfaceFragment segment;
    segment.parent_cell = 4;
    segment.kind = CutInterfaceFragmentKind::Segment;
    segment.measure = 1.0;
    segment.topology_id = "split-order-segment";
    segment.quadrature_points = {
        CutInterfaceQuadraturePoint{.point = {{0.5, 0.0, 0.0}},
                                    .parent_coordinate = {{0.5, 0.0, 0.0}},
                                    .normal = {{1.0, 0.0, 0.0}},
                                    .weight = 1.0}};
    domain.addFragment(segment);

    CutInterfaceVolumeRegion region;
    region.parent_cell = 4;
    region.side = CutIntegrationSide::Negative;
    region.parent_measure = 1.0;
    region.measure = 0.5;
    region.volume_fraction = 0.5;
    region.centroid = {{0.25, 0.5, 0.0}};
    region.topology_id = "split-order-volume";
    domain.addVolumeRegion(region);

    const auto interface_rules = domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 1u);
    EXPECT_EQ(interface_rules.front().exact_polynomial_order, 0);
    EXPECT_EQ(interface_rules.front().policy.name, "constant-level-set-interface");

    const auto volume_rules = domain.volumeQuadratureRules();
    ASSERT_EQ(volume_rules.size(), 1u);
    EXPECT_EQ(volume_rules.front().exact_polynomial_order, 1);
    EXPECT_EQ(volume_rules.front().policy.name,
              "linear-moment-fitted-level-set-volume");
}

TEST(LevelSetInterfaceDomain,
     TwoSidedBindingsMatchRegionScanForInterleavedCellsAndMarkers)
{
    CutInterfaceDomainRequest request;
    request.source = LevelSetInterfaceSource::fromField(/*field_id=*/4,
                                                        /*layout_revision=*/1,
                                                        /*value_revision=*/3);
    request.interface_marker = 7;
    LevelSetInterfaceDomain domain(request);

    const auto add_fragment = [&](MeshIndex cell, Real measure, int marker) {
        CutInterfaceFragment fragment;
        fragment.parent_cell = cell;
        fragment.measure = measure;
        fragment.interface_marker = marker;
        domain.addFragment(fragment);
    };
    add_fragment(5, 1.0, -1);
    add_fragment(3, 1.0, -1);
    add_fragment(5, 0.5, -1);  // second fragment of cell 5
    add_fragment(7, 0.0, -1);  // inactive
    add_fragment(3, 1.0, 9);   // other marker, same cell

    const auto add_region =
        [&](MeshIndex cell, CutIntegrationSide side, Real measure, int marker) {
            CutInterfaceVolumeRegion region;
            region.parent_cell = cell;
            region.side = side;
            region.parent_measure = 1.0;
            region.measure = measure;
            region.volume_fraction = measure;
            region.interface_marker = marker;
            domain.addVolumeRegion(region);
        };
    add_region(5, CutIntegrationSide::Negative, 0.25, -1);
    add_region(3, CutIntegrationSide::Positive, 0.5, -1);
    add_region(5, CutIntegrationSide::Positive, 0.75, -1);
    add_region(5, CutIntegrationSide::Negative, 0.1, -1);  // second negative region
    add_region(3, CutIntegrationSide::Negative, 0.5, -1);
    add_region(3, CutIntegrationSide::Positive, 0.4, 9);
    add_region(5, CutIntegrationSide::Negative, 0.0, -1);  // inactive
    add_region(9, CutIntegrationSide::Negative, 1.0, -1);  // no fragment
    add_region(3, CutIntegrationSide::Negative, 0.6, 9);

    // Reference: every active fragment scans every region.
    std::vector<GeneratedInterfaceTwoSidedBinding> expected;
    for (const auto& fragment : domain.fragments()) {
        if (!fragment.active()) {
            continue;
        }
        GeneratedInterfaceTwoSidedBinding binding;
        binding.interface_marker = fragment.interface_marker;
        binding.parent_cell = fragment.parent_cell;
        binding.interface_stable_id = fragment.stable_id;
        for (const auto& region : domain.volumeRegions()) {
            if (!region.active() ||
                region.parent_cell != fragment.parent_cell ||
                region.interface_marker != fragment.interface_marker) {
                continue;
            }
            if (region.side == CutIntegrationSide::Negative) {
                binding.negative_volume_region_stable_ids.push_back(
                    region.stable_id);
            } else if (region.side == CutIntegrationSide::Positive) {
                binding.positive_volume_region_stable_ids.push_back(
                    region.stable_id);
            }
        }
        expected.push_back(std::move(binding));
    }
    std::sort(expected.begin(), expected.end(),
              [](const auto& a, const auto& b) {
                  if (a.parent_cell != b.parent_cell) {
                      return a.parent_cell < b.parent_cell;
                  }
                  if (a.interface_marker != b.interface_marker) {
                      return a.interface_marker < b.interface_marker;
                  }
                  return a.interface_stable_id < b.interface_stable_id;
              });

    const auto bindings = domain.twoSidedParentCellBindings();
    ASSERT_EQ(expected.size(), 4u);
    ASSERT_EQ(bindings.size(), expected.size());
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        EXPECT_EQ(bindings[i].parent_cell, expected[i].parent_cell) << i;
        EXPECT_EQ(bindings[i].interface_marker, expected[i].interface_marker) << i;
        EXPECT_EQ(bindings[i].interface_stable_id,
                  expected[i].interface_stable_id) << i;
        EXPECT_EQ(bindings[i].negative_volume_region_stable_ids,
                  expected[i].negative_volume_region_stable_ids) << i;
        EXPECT_EQ(bindings[i].positive_volume_region_stable_ids,
                  expected[i].positive_volume_region_stable_ids) << i;
    }

    // Spot checks: regions keep insertion order within a cell and side, and
    // markers do not mix.
    const auto& regions = domain.volumeRegions();
    for (const auto& binding : bindings) {
        if (binding.parent_cell == 5) {
            EXPECT_EQ(binding.interface_marker, 7);
            EXPECT_EQ(binding.negative_volume_region_stable_ids,
                      (std::vector<std::uint64_t>{regions[0].stable_id,
                                                  regions[3].stable_id}));
            EXPECT_EQ(binding.positive_volume_region_stable_ids,
                      (std::vector<std::uint64_t>{regions[2].stable_id}));
        } else if (binding.parent_cell == 3 && binding.interface_marker == 7) {
            EXPECT_EQ(binding.negative_volume_region_stable_ids,
                      (std::vector<std::uint64_t>{regions[4].stable_id}));
            EXPECT_EQ(binding.positive_volume_region_stable_ids,
                      (std::vector<std::uint64_t>{regions[1].stable_id}));
        } else {
            EXPECT_EQ(binding.parent_cell, 3);
            EXPECT_EQ(binding.interface_marker, 9);
            EXPECT_EQ(binding.negative_volume_region_stable_ids,
                      (std::vector<std::uint64_t>{regions[8].stable_id}));
            EXPECT_EQ(binding.positive_volume_region_stable_ids,
                      (std::vector<std::uint64_t>{regions[5].stable_id}));
        }
    }
}
