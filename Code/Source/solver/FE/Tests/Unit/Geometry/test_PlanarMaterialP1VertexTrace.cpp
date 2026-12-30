/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#include "Systems/PlanarMaterialP1VertexTrace.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#endif

#include <bit>
#include <cmath>
#include <limits>
#include <tuple>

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

void expectSameTrajectories(std::span<const PlanarMaterialTriangle> actual,
                            std::span<const PlanarMaterialTriangle> expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    const auto words = [](const PlanarMaterialTriangle& t) {
        return std::tie(t.source_parent_global_id, t.source_region, t.source_simplex, t.source_coordinates,
                        t.departure, t.arrival, t.interface_edges, t.source_chart_words);
    };
    for (std::size_t i = 0; i < actual.size(); ++i)
        EXPECT_EQ(words(actual[i]), words(expected[i])) << "trajectory " << i;
}

// The corrected trajectories of trial, subdivided at knots, on the cut that
// the refit itself builds for a proposal.
PlanarMaterialP1Correction correctSubdivided(std::span<const PlanarMaterialTriangle> trial,
                                             std::span<const std::uint64_t> knots, const assembly::IMeshAccess& mesh,
                                             std::span<const Real> field)
{
    const auto children = interfaces::refinePlanarMaterialTrajectories(trial, knots);
    const auto cut = buildDistributedPlanarMaterialCut(traceRequest(), mesh, children, {});
    return correctPlanarMaterialP1Trajectories(children, cut, dofs::buildPlanarMaterialP1Layout(cut, mesh), mesh,
                                               field, 1., {});
}

TEST(PlanarMaterialP1VertexTrace, ChecksRangeOfTheMaximumVelocityChange)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto t = patch(0, {{{.125,.125,0}, {.25,.125,0}, {.125,.25,0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&t, 1});
    const auto rows = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    std::vector<Real> field(2 * rows.numRows());
    const auto correct = [&](Real elapsed = 1.) {
        return correctPlanarMaterialP1Trajectories({&t, 1}, cut, rows, mesh, field, elapsed);
    };
    EXPECT_EQ(correct().maximum_rate_change, 0.);
    const auto unit = std::numeric_limits<Real>::denorm_min();
    for (GlobalIndex row = 0; row < rows.numRows(); ++row)
        if (rows.key(row).vertex_global_id == 1) field[2 * row] = unit;
    // Ux = unit*x. The largest exact correction is unit/4.
    EXPECT_THROW((void)correct(), std::range_error);
    for (auto& value : field) value *= 4;
    EXPECT_EQ(correct().maximum_rate_change, unit);

    const auto largest = std::numeric_limits<Real>::max();
    for (GlobalIndex row = 0; row < rows.numRows(); ++row) field[2 * row] = largest;
    // A short interval keeps the proposed geometry finite at this velocity.
    EXPECT_EQ(correct(unit).maximum_rate_change, largest);
    for (GlobalIndex row = 0; row < rows.numRows(); ++row) field[2 * row + 1] = largest;
    EXPECT_THROW((void)correct(unit), std::range_error);
}

TEST(PlanarMaterialP1VertexTrace, ResolvesTheVelocityOverflowMidpoint)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto seed = patch(0, {{{.125,std::ldexp(1., -180),0}, {.25,.125,0}, {.125,.25,0}}});
    const Real largest = std::numeric_limits<Real>::max();
    const Real elapsed = std::ldexp(1., -1000);
    // The lagged velocity is -2^970. Adding 2^970 to the largest Real
    // lands exactly halfway between it and the next power of two.
    PlanarTriangleCoordinates displacement{};
    displacement.fill({-std::ldexp(1., -30), 0, 0});
    const auto t = seed.withVertexDisplacements(displacement);
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&t, 1});
    const auto rows = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    std::vector<Real> field(2 * rows.numRows());
    for (GlobalIndex i = 0; i < rows.numRows(); ++i) field[2*i] = largest;
    const auto correct = [&] {
        return correctPlanarMaterialP1Trajectories({&t, 1}, cut, rows, mesh, field, elapsed);
    };
    EXPECT_THROW((void)correct(), std::range_error);
    for (GlobalIndex i = 0; i < rows.numRows(); ++i)
        if (rows.key(i).vertex_global_id == 2) field[2*i] = std::nextafter(largest, Real{0});
    // The smallest y weight puts the maximum 2^-180 ulps below that tie.
    EXPECT_EQ(correct().maximum_rate_change, largest);
}

TEST(PlanarMaterialP1VertexTrace, ResolvesTheHalfSubnormalVelocityBoundary)
{
    forms::test::SingleTriangleMeshAccess mesh;
    const auto t = patch(0, {{{.125,.125,0}, {.25,std::ldexp(1., -90),0}, {.125,.25,0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&t, 1});
    const auto rows = dofs::buildPlanarMaterialP1Layout(cut, mesh);
    const auto unit = std::numeric_limits<Real>::denorm_min();
    std::vector<Real> field(2 * rows.numRows());
    for (GlobalIndex i = 0; i < rows.numRows(); ++i)
        if (rows.key(i).vertex_global_id == 1) field[2*i] = 2*unit;
    const auto correct = [&] { return correctPlanarMaterialP1Trajectories({&t, 1}, cut, rows, mesh, field, 1.); };
    EXPECT_THROW((void)correct(), std::range_error); // an exact halfway tie rounds to zero
    for (GlobalIndex i = 0; i < rows.numRows(); ++i)
        if (rows.key(i).vertex_global_id == 2) field[2*i+1] = unit;
    // At the second vertex the exact vector is unit*(1/2, 2^-90).
    EXPECT_EQ(correct().maximum_rate_change, unit);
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

TEST(PlanarMaterialP1VertexTrace, ReportsOnlyLocallyFoldedSourcesWhenAnotherTraceIsMissing)
{
    forms::test::SingleTriangleMeshAccess mesh;
    for (const LocalIndex ordinal : {3u, 17u}) {
        auto outside = patch(ordinal, {{{.25,.125,0}, {.5,.5,0}, {.25,.375,0}}});
        PlanarTriangleCoordinates displacement{};
        displacement[1][0] = std::ldexp(1., -55);
        outside = outside.withVertexDisplacements(displacement);
        const auto inside = patch(20-ordinal, {{{.0625,.0625,0}, {.125,.0625,0}, {.0625,.125,0}}});
        const std::array sources{outside, inside};
        const auto cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, sources);
        const auto layout = dofs::buildPlanarMaterialP1Layout(cut, mesh);
        std::vector<Real> field(2*layout.numRows());
        for (GlobalIndex i = 0; i < layout.numRows(); ++i)
            field[2*i] = layout.key(i).vertex_global_id == 1 ? -2. : 0.;
        const auto result = correctPlanarMaterialP1Trajectories(sources, cut, layout, mesh, field, 1., {});
        EXPECT_EQ(result.status, PlanarMaterialCorrectionStatus::MissingTrace);
        EXPECT_TRUE(result.trajectories.empty());
        EXPECT_TRUE(result.folded_facet_knots.empty());
        const std::vector<interfaces::PlanarMaterialSourceId> folded{{0, inside.source_region, inside.source_simplex}};
        EXPECT_EQ(result.owned_folded_sources, folded);
    }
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
    const auto correction = correctPlanarMaterialP1Trajectories({&moved, 1}, cut, layout, mesh,
                                                                std::vector<Real>(6), 1, {});
    EXPECT_EQ(correction.status, PlanarMaterialCorrectionStatus::MissingTrace);
    EXPECT_TRUE(correction.owned_folded_sources.empty());
    EXPECT_TRUE(correction.trajectories.empty());
    // Changed registered inputs are still an error even on an unsupported trace.
    EXPECT_THROW((void)correctPlanarMaterialP1Trajectories({&source, 1}, cut, layout, mesh,
                                                           std::vector<Real>(6), 1, {}), std::exception);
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

TEST(PlanarMaterialP1VertexTrace, RefitRejectsAnUnsupportedSubdivisionAndIsUnchangedWithoutAProposal)
{
    forms::test::SingleTriangleMeshAccess mesh;
    PlanarTriangleCoordinates displacements{};
    displacements[1][0] = std::ldexp(1., -55);
    // Vertex 1 leaves the receiving face by 2^-55, so every child that keeps
    // it has no receiving trace: no subdivision folds or gives a partition.
    const auto moved = patch(17, {{{.25, .125, 0}, {.5, .5, 0}, {.25, .375, 0}}}).withVertexDisplacements(displacements);
    const auto arriving = buildDistributedPlanarMaterialCut(traceRequest(), mesh, {&moved, 1}, {});
    const auto layout = dofs::buildPlanarMaterialP1Layout(arriving, mesh);
    const std::vector<Real> field(6);
    const std::vector<std::uint64_t> inside{0, 2, 5, 2, 16, 2, 1, 2, 4}, outside{0, 2, 1, 2, 1024, 2, 1, 2, 1024};
    ASSERT_EQ(interfaces::refinePlanarMaterialTrajectories({&moved, 1}, inside).size(), 3u);
    ASSERT_EQ(interfaces::refinePlanarMaterialTrajectories({&moved, 1}, outside).size(), 1u);
    ASSERT_EQ(correctSubdivided({&moved, 1}, inside, mesh, field).status, PlanarMaterialCorrectionStatus::MissingTrace);
    const auto refit = [&](std::vector<std::uint64_t> demand, PlanarMaterialP1Correction* update) {
        return refitPlanarMaterialTrajectories({&moved, 1}, arriving, layout, mesh, field, 1., std::move(demand),
                                               update, {});
    };
    using Status = PlanarMaterialTrajectoryRefit::Status;
    for (const auto& demand : {std::vector<std::uint64_t>{}, outside}) {
        const auto unchanged = refit(demand, nullptr);
        EXPECT_EQ(unchanged.status, Status::Unchanged);
        EXPECT_TRUE(unchanged.trajectories.empty());
    }
    const auto rejected = refit(inside, nullptr);
    EXPECT_EQ(rejected.status, Status::Rejected);
    EXPECT_TRUE(rejected.trajectories.empty());
    auto update = correctPlanarMaterialP1Trajectories({&moved, 1}, arriving, layout, mesh, field, 1., {});
    ASSERT_EQ(update.status, PlanarMaterialCorrectionStatus::MissingTrace);
    for (const auto& demand : {std::vector<std::uint64_t>{}, outside, inside}) {
        auto copy = update;
        const auto result = refit(demand, &copy);
        EXPECT_EQ(result.status, Status::Rejected);
        EXPECT_TRUE(result.trajectories.empty());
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
// The unit square as two receiving triangles that share the facet x + y = 1.
std::shared_ptr<svmp::Mesh> unitSquareOfTwoTriangles()
{
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, {0,0,1,0,0,1,1,1}, {0,3,6}, {0,1,2,1,3,2}, {tri,tri});
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

// One source translated by (1/8, 1/8) across the shared facet.
PlanarMaterialTriangle translatedAcrossTheSharedFacet()
{
    auto seed = patch(17, {{{.125,.375,0}, {.625,.375,0}, {.375,.625,0}}});
    PlanarTriangleCoordinates drift{};
    drift.fill({.125,.125,0});
    return seed.withLinearRateInTime(1., drift, drift);
}

// Knots inside the translated source: one where the kinked field below folds
// its children, and one that keeps every child valid under the affine field.
const std::vector<std::uint64_t> kAffineKnot{0, 2, (3ull << 52) + 1, 2, 1ull << 55, 2, (3ull << 59) + 1, 2, 1ull << 62};
const std::vector<std::uint64_t> kKinkedKnot{0, 2, 383, 2, 1024, 2, 385, 2, 1024};

// The y component's addition per receiving vertex: affine (x/8) across both
// triangles, or kinked at the shared facet ((x + y - 1)^+ / 32).
constexpr std::array<Real, 4> kAffineY{0, .125, 0, .125};
constexpr std::array<Real, 4> kKinkedY{0, 0, 0, .03125};

// A two-component P1 field (1/8, 1/8 + y_extra) per receiving vertex.
std::vector<Real> receivingField(const dofs::PlanarMaterialP1Layout& layout, const std::array<Real, 4>& y_extra)
{
    const auto rows = static_cast<std::size_t>(layout.numRows());
    std::vector<Real> field(2 * rows);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto vertex = layout.key(static_cast<GlobalIndex>(row)).vertex_global_id;
        field[2 * row] = .125;
        field[2 * row + 1] = .125 + y_extra.at(static_cast<std::size_t>(vertex));
    }
    return field;
}

TEST(PlanarMaterialP1VertexTrace, CorrectsExactChildTrajectoriesAcrossAffineAndKinkedFields)
{
    auto native = unitSquareOfTwoTriangles();
    assembly::MeshAccess mesh(*native);
    const auto trial = translatedAcrossTheSharedFacet();
    for (bool affine : {true, false}) {
        const auto& knot = affine ? kAffineKnot : kKinkedKnot;
        auto children = interfaces::refinePlanarMaterialTrajectories({&trial, 1}, knot);
        ASSERT_EQ(children.size(), 3u);
        const auto frozen = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, children);
        const auto layout = dofs::buildPlanarMaterialP1Layout(frozen, mesh);
        const auto field = receivingField(layout, affine ? kAffineY : kKinkedY);
        const auto update = correctPlanarMaterialP1Trajectories(children, frozen, layout, mesh, field, 1., {});
        if (affine) {
            ASSERT_EQ(update.status, PlanarMaterialCorrectionStatus::Ready);
            ASSERT_EQ(update.trajectories.size(), children.size());
            const auto updated = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, update.trajectories);
            const auto velocity = [&](const auto& region) {
                std::vector<std::array<Real,3>> nodes;
                mesh.getCellCoordinates(region.parent_cell, nodes);
                PlanarTriangleCoordinates u{};
                for (std::size_t j = 0; j < 3; ++j) u[j] = {.125, .125 + nodes[j][0] / 8, 0};
                return u;
            };
            EXPECT_EQ(updated.maximumP1TrajectoryRateMismatch(1., velocity), 0.);
        } else {
            EXPECT_EQ(update.status, PlanarMaterialCorrectionStatus::Folded);
            EXPECT_TRUE(update.trajectories.empty());
            ASSERT_FALSE(update.folded_facet_knots.empty());
            const auto repaired = interfaces::refinePlanarMaterialTrajectories(children, update.folded_facet_knots);
            const auto repair_cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, repaired);
            const auto repair_layout = dofs::buildPlanarMaterialP1Layout(repair_cut, mesh);
            EXPECT_EQ(correctPlanarMaterialP1Trajectories(repaired, repair_cut, repair_layout, mesh,
                      field, 1., {}).status, PlanarMaterialCorrectionStatus::Ready);
            // The original chart is still a valid retry candidate.
            const auto original = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, {&trial, 1});
            const auto original_layout = dofs::buildPlanarMaterialP1Layout(original, mesh);
            EXPECT_EQ(correctPlanarMaterialP1Trajectories({&trial, 1}, original, original_layout, mesh,
                      field, 1., {}).status, PlanarMaterialCorrectionStatus::Ready);
            const auto receiving = [&](const auto& region) {
                const auto rows = original_layout.volumeRows(mesh.getCellGlobalId(region.parent_cell), region.stable_id);
                PlanarTriangleCoordinates u{};
                for (std::size_t j = 0; j < 3; ++j) u[j] = {field[2*rows[j]], field[2*rows[j]+1], 0};
                return u;
            };
            auto constraints = original.trajectoryCorrectionKnots(1., 0., receiving);
            constraints.insert(constraints.end(), knot.begin(), knot.end());
            // An existing off-facet knot makes unconstrained point insertion
            // choose a diagonal across the receiving facet.
            constraints.insert(constraints.end(), {0,2,1,2,4,2,7,2,16});
            const auto fitted = interfaces::refinePlanarMaterialTrajectories({&trial, 1}, constraints);
            for (const auto& child : fitted) {
                std::array<Real,3> signed_distance;
                for (std::size_t j = 0; j < 3; ++j)
                    signed_distance[j] = child.arrival[j][0] + child.arrival[j][1] - 1.;
                const auto [lo, hi] = std::minmax_element(signed_distance.begin(), signed_distance.end());
                EXPECT_FALSE(*lo < -1.e-15 && *hi > 1.e-15);
            }
            const auto fitted_cut = interfaces::buildPlanarMaterialCut(traceRequest(), mesh, fitted);
            const auto fitted_layout = dofs::buildPlanarMaterialP1Layout(fitted_cut, mesh);
            EXPECT_EQ(correctPlanarMaterialP1Trajectories(fitted, fitted_cut, fitted_layout, mesh,
                      field, 1., {}).status, PlanarMaterialCorrectionStatus::Ready);
        }
    }
}

// The refit's ordered search on the translated source, with the affine,
// kinked and uniform (y = 1/8) fields. The uniform field's vertex update is
// valid on its own, and its trajectories differ from every other proposal's.
struct RefitFixture {
    std::shared_ptr<svmp::Mesh> native = unitSquareOfTwoTriangles();
    assembly::MeshAccess mesh{*native};
    PlanarMaterialTriangle trial = translatedAcrossTheSharedFacet();
    interfaces::PlanarMaterialCut arriving = buildDistributedPlanarMaterialCut(traceRequest(), mesh, {&trial, 1}, {});
    dofs::PlanarMaterialP1Layout layout = dofs::buildPlanarMaterialP1Layout(arriving, mesh);
    std::vector<Real> affine = receivingField(layout, kAffineY);
    std::vector<Real> kinked = receivingField(layout, kKinkedY);
    std::vector<Real> uniform = receivingField(layout, {});
    std::vector<std::uint64_t> outside_knot{0, 2, 1, 2, 1024, 2, 1, 2, 1024}; // (1/1024, 1/1024), off the source

    [[nodiscard]] PlanarMaterialP1Correction uniformUpdate() const
    {
        return correctPlanarMaterialP1Trajectories({&trial, 1}, arriving, layout, mesh, uniform, 1., {});
    }
    [[nodiscard]] PlanarMaterialTrajectoryRefit refit(std::span<const Real> field, std::vector<std::uint64_t> demand,
                                                      PlanarMaterialP1Correction* update) const
    {
        return refitPlanarMaterialTrajectories({&trial, 1}, arriving, layout, mesh, field, 1., std::move(demand),
                                               update, {});
    }
};

TEST(PlanarMaterialP1VertexTrace, RefitAdoptsTheDemandedSubdivisionBeforeTheVertexUpdate)
{
    const RefitFixture f{};
    const auto expected = correctSubdivided({&f.trial, 1}, kAffineKnot, f.mesh, f.affine);
    ASSERT_EQ(expected.status, PlanarMaterialCorrectionStatus::Ready);
    ASSERT_EQ(expected.trajectories.size(), 3u);
    const auto valid_update = f.uniformUpdate();
    ASSERT_EQ(valid_update.status, PlanarMaterialCorrectionStatus::Ready);
    for (const bool with_update : {false, true}) {
        auto update = valid_update;
        const auto result = f.refit(f.affine, kAffineKnot, with_update ? &update : nullptr);
        ASSERT_EQ(result.status, PlanarMaterialTrajectoryRefit::Status::Updated);
        expectSameTrajectories(result.trajectories, expected.trajectories);
        // An adopted subdivision leaves the vertex update untried and intact.
        expectSameTrajectories(update.trajectories, valid_update.trajectories);
    }
}

TEST(PlanarMaterialP1VertexTrace, RefitAdoptsTheVertexUpdateWhenTheDemandRefinesNothing)
{
    const RefitFixture f{};
    ASSERT_EQ(interfaces::refinePlanarMaterialTrajectories({&f.trial, 1}, f.outside_knot).size(), 1u);
    const auto valid_update = f.uniformUpdate();
    ASSERT_EQ(valid_update.status, PlanarMaterialCorrectionStatus::Ready);
    // The affine field's own correction differs, so only the update can match.
    const auto own = correctPlanarMaterialP1Trajectories({&f.trial, 1}, f.arriving, f.layout, f.mesh, f.affine, 1., {});
    ASSERT_EQ(own.status, PlanarMaterialCorrectionStatus::Ready);
    ASSERT_NE(own.trajectories.front().arrival, valid_update.trajectories.front().arrival);
    for (const auto& demand : {std::vector<std::uint64_t>{}, f.outside_knot}) {
        auto update = valid_update;
        const auto result = f.refit(f.affine, demand, &update);
        ASSERT_EQ(result.status, PlanarMaterialTrajectoryRefit::Status::Updated);
        expectSameTrajectories(result.trajectories, valid_update.trajectories);
        const auto unchanged = f.refit(f.affine, demand, nullptr);
        EXPECT_EQ(unchanged.status, PlanarMaterialTrajectoryRefit::Status::Unchanged);
        EXPECT_TRUE(unchanged.trajectories.empty());
    }
}

TEST(PlanarMaterialP1VertexTrace, RefitRetainsTheFoldedGroupWithoutTryingTheVertexUpdate)
{
    const RefitFixture f{};
    const auto folded = correctSubdivided({&f.trial, 1}, kKinkedKnot, f.mesh, f.kinked);
    ASSERT_EQ(folded.status, PlanarMaterialCorrectionStatus::Folded);
    // The retained group is the original source with its receiving facets.
    const std::vector<interfaces::PlanarMaterialSourceId> group{
        {f.trial.source_parent_global_id, f.trial.source_region, f.trial.source_simplex}};
    auto demand = kKinkedKnot;
    const auto facets = gatherPlanarMaterialSourceFacets(f.arriving, group, {});
    ASSERT_FALSE(facets.empty());
    demand.insert(demand.end(), facets.begin(), facets.end());
    const auto expected = correctSubdivided({&f.trial, 1}, demand, f.mesh, f.kinked);
    ASSERT_EQ(expected.status, PlanarMaterialCorrectionStatus::Ready);
    ASSERT_GT(expected.trajectories.size(), 3u);
    const auto valid_update = f.uniformUpdate();
    ASSERT_EQ(valid_update.status, PlanarMaterialCorrectionStatus::Ready);
    for (const bool with_update : {false, true}) {
        auto update = valid_update;
        const auto result = f.refit(f.kinked, kKinkedKnot, with_update ? &update : nullptr);
        ASSERT_EQ(result.status, PlanarMaterialTrajectoryRefit::Status::Updated);
        expectSameTrajectories(result.trajectories, expected.trajectories);
        expectSameTrajectories(update.trajectories, valid_update.trajectories);
    }
}

TEST(PlanarMaterialP1VertexTrace, AFoldedContinuationRefitsTheGroupsOfItsDonorsAsAFoldedProposal)
{
    const RefitFixture f{};
    using Id = interfaces::PlanarMaterialSourceId;
    using Status = PlanarMaterialTrajectoryRefit::Status;
    const std::vector<Id> donor{{f.trial.source_parent_global_id, f.trial.source_region, f.trial.source_simplex}};
    // The donor's group is subdivided at its receiving facets and corrected against the solved field.
    const auto facets = gatherPlanarMaterialSourceFacets(f.arriving, donor, {});
    ASSERT_FALSE(facets.empty());
    const auto expected = correctSubdivided({&f.trial, 1}, facets, f.mesh, f.affine);
    ASSERT_EQ(expected.status, PlanarMaterialCorrectionStatus::Ready);
    ASSERT_GT(expected.trajectories.size(), 1u);
    const auto refit = [&](const std::vector<Id>& donors) {
        return refitFoldedContinuation({&f.trial, 1}, f.arriving, f.layout, f.mesh, f.affine, 1., donors, {});
    };
    const auto result = refit(donor);
    ASSERT_EQ(result.status, Status::Updated);
    expectSameTrajectories(result.trajectories, expected.trajectories);
    // The same as the refit of a vertex update that names the donor as folded.
    PlanarMaterialP1Correction update;
    update.status = PlanarMaterialCorrectionStatus::Folded;
    update.owned_folded_sources = donor;
    const auto named = f.refit(f.affine, {}, &update);
    ASSERT_EQ(named.status, Status::Updated);
    expectSameTrajectories(named.trajectories, result.trajectories);
    // A donor that is no source of the trial selects no group, and nothing is refitted.
    for (const auto& stranger : {std::vector<Id>{}, std::vector<Id>{{donor[0].parent, donor[0].region + 1, 0}}}) {
        const auto rejected = refit(stranger);
        EXPECT_EQ(rejected.status, Status::Rejected);
        EXPECT_TRUE(rejected.trajectories.empty());
    }
}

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
