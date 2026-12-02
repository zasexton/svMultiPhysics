/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#include "Systems/PlanarMaterialP1VertexTrace.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#endif

#include <bit>
#include <cmath>

namespace svmp::FE::systems
{
namespace
{
using interfaces::PlanarMaterialTriangle;
using interfaces::PlanarTriangleCoordinates;

interfaces::CutInterfaceDomainRequest traceRequest()
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "vertex-trace";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("vertex-trace", 1, 4);
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

PlanarMaterialTriangle patch(LocalIndex ordinal, PlanarTriangleCoordinates vertices)
{
    PlanarMaterialTriangle t;
    t.source_parent_global_id = 0;
    t.source_region = 71;
    t.source_simplex = ordinal;
    t.source_coordinates = t.departure = t.arrival = vertices;
    t.interface_edges = {101 + 3u * ordinal, 102 + 3u * ordinal, 103 + 3u * ordinal};
    return t;
}

TEST(PlanarMaterialP1VertexTrace, SamplesEachSideOfAPointContactInSourceAndVertexOrder)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto left = patch(9, {{{.125, .375, 0}, {.375, .25, 0}, {.125, .125, 0}}});
    const auto right = patch(2, {{{.5, .25, 0}, {.375, .25, 0}, {.375, .375, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, std::array{left, right});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    ASSERT_EQ(layout.numRows(), 6);
    const auto field = [](bool first, Real x, Real y) {
        return std::array<Real, 3>{first ? 2 - 3*x + 5*y : -11 + 7*x + y/8,
                                   first ? -.1 : .7, first ? -0. : .3};
    };
    std::vector<Real> coefficients;
    for (GlobalIndex row = 0; row < layout.numRows(); ++row) {
        const auto& key = layout.key(row);
        const auto value = field(key.anchor_region_index == 0, key.vertex_global_id == 1,
                                 key.vertex_global_id == 2);
        coefficients.insert(coefficients.end(), value.begin(), value.end());
    }
    const std::array owned{right, left};
    const auto result = samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, coefficients, 3);
    ASSERT_EQ(result.size(), 18u);
    for (std::size_t t = 0; t < owned.size(); ++t)
        for (std::size_t v = 0; v < 3; ++v) {
            const auto& x = owned[t].arrival[v];
            const auto expected = field(t == 1, x[0], x[1]);
            for (std::size_t k = 0; k < 3; ++k)
                EXPECT_EQ(std::bit_cast<std::uint64_t>(result[(3*t + v)*3 + k]),
                          std::bit_cast<std::uint64_t>(expected[k]));
        }
    EXPECT_NE(result[3], result[12]); // common physical point, independent regional coefficients
}

TEST(PlanarMaterialP1VertexTrace, RejectsStaleOrMissingSourcesAndAWrongFrozenLayout)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto t = patch(5, {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&t, 1});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    const std::array<Real, 3> field{7, 7, 7};
    auto stale = t;
    ++stale.interface_edges[2];
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&stale, 1}, cut, layout, mesh, field, 1), std::exception);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({}, cut, layout, mesh, field, 1), std::exception);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices(std::array{t, t}, cut, layout, mesh, field, 1), std::exception);
    const auto other = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&stale, 1});
    const auto other_layout = dofs::buildPlanarMaterialP1Layout(other, mesh);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&t, 1}, cut, other_layout, mesh, field, 1), std::exception);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&t, 1}, cut, layout, mesh, {}, 0), std::exception);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&t, 1}, cut, layout, mesh, {}, (1u << 22) + 1),
                 std::exception);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&t, 1}, cut, layout, mesh, {}, 1), std::exception);
    const auto empty = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {});
    EXPECT_TRUE(samplePlanarMaterialP1Vertices({}, empty, dofs::buildPlanarMaterialP1Layout(empty, mesh),
                                                mesh, {}, 4).empty());
}

TEST(PlanarMaterialP1VertexTrace, UsesAnIteratedSparseReceivingParent)
{
    forms::test::SingleTriangleMeshAccess mesh(7);
    const auto t = patch(3, {{{.125, .25, 0}, {.5, .125, 0}, {.125, .375, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&t, 1});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    ASSERT_FALSE(mesh.cellIdsAreDense());
    ASSERT_EQ(mesh.numCells(), 1);
    const std::array<Real, 3> x{0, 1, 0};
    EXPECT_EQ(samplePlanarMaterialP1Vertices({&t, 1}, cut, layout, mesh, x, 1),
              (std::vector<Real>{.125, .5, .125}));
    forms::test::SingleTriangleMeshAccess renumbered(8);
    EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&t, 1}, cut, layout, renumbered, x, 1), std::exception);
}

TEST(PlanarMaterialP1VertexTrace, BindsTheOrderedReceivingVerticesAndPhysicalCoordinates)
{
    forms::test::SingleTriangleMeshAccess native, swapped(0, {0, 2, 1});
    forms::test::SingleTriangleMeshAccess shifted(0, {0, 1, 2}, {{{0, 0, 0}, {2, 0, 0}, {0, 1, 0}}});
    // ordered physical coordinates match the producer but the vertex identities do not
    forms::test::SingleTriangleMeshAccess relabeled(0, {0, 2, 1}, {{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}}});
    const auto t = patch(3, {{{.125, .25, 0}, {.5, .125, 0}, {.125, .375, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), native, {&t, 1});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, native);
    const std::array<Real, 3> x{0, 1, 0};
    ASSERT_FALSE(native.revisionTrackingAvailable());
    for (const auto* other : {&swapped, &shifted, &relabeled}) {
        try {
            const auto rebound = dofs::buildPlanarMaterialP1Layout(cut, *other);
            const auto values = samplePlanarMaterialP1Vertices({&t, 1}, cut, rebound, *other, x, 1);
            ADD_FAILURE() << "a changed chart supplied the x field " << ::testing::PrintToString(values);
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("chart"), std::string::npos) << e.what();
        }
        EXPECT_THROW((void)samplePlanarMaterialP1Vertices({&t, 1}, cut, layout, *other, x, 1), std::exception);
    }
}

TEST(PlanarMaterialP1VertexTrace, SamplesOnlyTheFrozenIncidencesWhenProjectionRecordsChange)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto left = patch(3, {{{.125, .25, 0}, {.25, .125, 0}, {.125, .375, 0}}});
    const auto right = patch(4, {{{.5, .125, 0}, {.75, .125, 0}, {.5, .25, 0}}});
    const std::array owned{left, right};
    auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, owned);
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    ASSERT_EQ(cut.overlaps.size(), 2u);
    std::reverse(cut.overlaps.begin(), cut.overlaps.end());
    cut.validateRegisteredOverlaps();
    std::vector<Real> x;
    for (GlobalIndex row = 0; row < layout.numRows(); ++row)
        x.push_back(layout.key(row).vertex_global_id == 1);
    const std::vector<Real> expected{.125, .25, .125, .5, .75, .5};
    EXPECT_EQ(samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, x, 1), expected);
    cut.overlaps.clear();
    EXPECT_THROW(cut.validateRegisteredOverlaps(), std::exception);
    EXPECT_EQ(samplePlanarMaterialP1Vertices(owned, cut, layout, mesh, x, 1), expected);
}

TEST(PlanarMaterialP1VertexTrace, RejectsAnOutsideVertexEvenWhenItRoundsOntoTheReceivingFace)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto source = patch(17, {{{.25, .125, 0}, {.5, .5, 0}, {.25, .375, 0}}});
    PlanarTriangleCoordinates displacements{};
    displacements[1][0] = std::ldexp(1., -55);
    const auto moved = source.withVertexDisplacements(displacements);
    ASSERT_EQ(moved.arrival[1], source.departure[1]);
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&moved, 1});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    ASSERT_EQ(layout.numRows(), 3);
    const std::array<Real, 3> field{3, 6, 7};
    try {
        (void)samplePlanarMaterialP1Vertices({&moved, 1}, cut, layout, mesh, field, 1);
        FAIL() << "an exact exterior source vertex acquired a receiving trace";
    } catch (const std::exception& e) {
        const std::string reason = e.what();
        EXPECT_NE(reason.find("simplex 17"), std::string::npos) << reason;
        EXPECT_NE(reason.find("vertex 1"), std::string::npos) << reason;
    }
}

TEST(PlanarMaterialP1VertexTrace, RetainsANonzeroBasisWeightWhichRoundsOntoTheReceivingFace)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto source = patch(17, {{{.25, .125, 0}, {.5, .5, 0}, {.25, .375, 0}}});
    PlanarTriangleCoordinates displacements{};
    displacements[1][0] = -std::ldexp(1., -55);
    const auto moved = source.withVertexDisplacements(displacements);
    ASSERT_EQ(moved.arrival[1], source.departure[1]);
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&moved, 1});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    const std::array<Real, 3> field{std::ldexp(1., 55), 0, 0};
    const auto values = samplePlanarMaterialP1Vertices({&moved, 1}, cut, layout, mesh, field, 1);
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[1], 1);
}

#if SVMP_FE_WITH_MESH
TEST(PlanarMaterialP1VertexTrace, RejectsDifferentIncidentSupportsEvenForIdenticalFieldValues)
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<svmp::MeshBase>();
    // These two cells share only vertex zero. A single incoming triangle
    // occupies a positive sector in each of the two disconnected wet stars.
    base->build_from_arrays(2, {0, 0, 1, -1, 1, -.25, 1, .25, 1, 1}, {0, 3, 6},
                            {0, 1, 2, 0, 3, 4}, {tri, tri});
    base->finalize();
    auto native = svmp::create_mesh(std::move(base));
    assembly::MeshAccess mesh(*native);
    auto source = patch(29, {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}});
    source.departure = {{{0, 0, 0}, {1, -1, 0}, {1, -.25, 0}}};
    source.arrival = {{{0, 0, 0}, {.5, -.25, 0}, {.5, .25, 0}}};
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&source, 1});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    ASSERT_EQ(layout.numRows(), 6);
    const std::vector<Real> field(6, 2.);
    try {
        (void)samplePlanarMaterialP1Vertices({&source, 1}, cut, layout, mesh, field, 1);
        FAIL() << "two disconnected supports supplied one apparently constant vertex trace";
    } catch (const std::exception& e) {
        const std::string reason = e.what();
        EXPECT_NE(reason.find("ambiguous"), std::string::npos) << reason;
        EXPECT_NE(reason.find("simplex 29"), std::string::npos) << reason;
        EXPECT_NE(reason.find("vertex 0"), std::string::npos) << reason;
    }
}
#endif

TEST(PlanarMaterialP1VertexTrace, ReassignsDisplacementsFromTheExactAcceptedDeparture)
{
    forms::test::SingleTriangleMeshAccess mesh;
    auto seed = patch(3, {{{.125, .125, 0}, {.5, .125, 0}, {.125, .5, 0}}});
    seed.arrival = {{{0, 0, 0}, {1, .5, 0}, {0, .5, 0}}};
    const auto accepted = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&seed, 1});
    const auto original = accepted.mapP1Displacement(mesh, [](const auto&) { return PlanarTriangleCoordinates{}; });
    std::size_t checked = 0;
    for (const auto& t : original) {
        EXPECT_EQ(t.withVertexDisplacements({}).source_chart_words, t.source_chart_words);
        const auto initial = t.withVertexDisplacements({{{.125, -.0625, 0}, {.125, -.0625, 0}, {.125, -.0625, 0}}});
        PlanarTriangleCoordinates dx{};
        for (std::size_t v = 0; v < 3; ++v)
            dx[v] = {std::ldexp(1., -55), Real(v) / 128, 0};
        const auto next = initial.withVertexDisplacements(dx);
        const auto direct = t.withVertexDisplacements(dx);
        EXPECT_EQ(next.source_coordinates, t.source_coordinates);
        EXPECT_EQ(next.departure, t.departure);
        EXPECT_EQ(next.source_parent_global_id, t.source_parent_global_id);
        EXPECT_EQ(next.source_region, t.source_region);
        EXPECT_EQ(next.source_simplex, t.source_simplex);
        EXPECT_EQ(next.interface_edges, t.interface_edges);
        EXPECT_EQ(next.source_chart_words, direct.source_chart_words);
        EXPECT_EQ(next.arrival, direct.arrival);
        for (std::size_t v = 0; v < 3; ++v)
            if (t.departure[v][0] == 2. / 3.) {
                // 2/3 + 2^-55 rounds up, whereas rounded(2/3) + 2^-55 rounds back down.
                EXPECT_EQ(t.departure[v][0] + dx[v][0], t.departure[v][0]);
                EXPECT_EQ(next.arrival[v][0], std::nextafter(2. / 3., 1.));
                ++checked;
            }
    }
    EXPECT_GT(checked, 0u);
}
} // namespace
} // namespace svmp::FE::systems
