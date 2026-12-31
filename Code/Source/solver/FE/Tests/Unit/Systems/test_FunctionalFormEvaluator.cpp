/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/CutIntegrationContext.h"
#include "Assembly/FunctionalAssembler.h"
#include "Assembly/StandardAssembler.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/BoundaryFunctional.h"
#include "Forms/FormExpr.h"
#include "Forms/IntegrationDomain.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/JITFunctionalKernelWrapper.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Spaces/H1Space.h"
#include "Systems/EnergyBalanceLedger.h"
#include "Systems/ExactAccumulator.h"
#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Tests/Unit/Systems/FunctionalFormEvaluatorFixtures.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace fixture = svmp::FE::systems::functional_form_test;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;
using forms::FormExpr;

constexpr GlobalIndex kCellCount = 4;
constexpr Real kExtent = 4.0;
constexpr Real kInterfaceX = 1.3; // the level set x - kInterfaceX

/// u = 1 + 2x + 3y on the strip, cut by the vertical line x = kInterfaceX.
struct PlanarCut {
    fixture::QuadStripMeshAccess mesh{0, 1, kCellCount, kExtent};
    svmp::FE::dofs::DofMap dof_map{fixture::quadStripDofMap(mesh)};
    svmp::FE::spaces::H1Space space{svmp::FE::ElementType::Quad4, 1};
    std::vector<Real> u_values{
        fixture::nodalValues(mesh, [](Real x, Real y) { return Real{1.0} + Real{2.0} * x + Real{3.0} * y; })};
    std::shared_ptr<svmp::FE::assembly::CutIntegrationContext> cut_context{
        fixture::quadStripCutContext(mesh, [](Real x, Real) { return x - kInterfaceX; })};
    svmp::FE::assembly::FunctionalAssembler assembler{};

    PlanarCut() { fixture::configureQuadStripAssembler(assembler, mesh, dof_map, space, u_values); }

    /// The same cut over a curved wall through y = wall_profile(x) at the wall nodes.
    explicit PlanarCut(std::function<Real(Real)> wall_profile)
        : mesh{0, 1, kCellCount, kExtent, std::move(wall_profile)}
    {
        fixture::configureQuadStripAssembler(assembler, mesh, dof_map, space, u_values);
    }

    [[nodiscard]] FormExpr u() const { return FormExpr::discreteField(fixture::kField, space, "u"); }

    [[nodiscard]] std::vector<systems::FunctionalFormValue> evaluate(const std::vector<FormExpr>& forms)
    {
        return systems::evaluateFunctionalForms(assembler, forms, cut_context.get(), systems::CollectiveCommunicator{});
    }
};

[[nodiscard]] FormExpr one() { return FormExpr::constant(1.0); }
[[nodiscard]] FormExpr coordinateX() { return FormExpr::coordinate().component(0); }
[[nodiscard]] FormExpr coordinateY() { return FormExpr::coordinate().component(1); }
[[nodiscard]] forms::BoundaryDomain wettedWall()
{
    return forms::BoundaryDomain::generatedActiveSubset(fixture::kWallMarker, fixture::kWettedWallMarker);
}
[[nodiscard]] forms::ContactLineDomain contactLine()
{
    return forms::ContactLineDomain(fixture::kContactMarker, fixture::kWallMarker);
}

/// Sets up @p sys on one rank over the cells of @p mesh, whose vertices are
/// 0, ..., @p vertex_count - 1, and fills @p values with @p field
/// interpolated from @p f at the vertices.
void setUpOnOneRank(systems::FESystem& sys,
                    const svmp::FE::assembly::IMeshAccess& mesh,
                    GlobalIndex vertex_count,
                    svmp::FE::FieldId field,
                    const fixture::PlaneFunction& f,
                    std::vector<Real>& values)
{
    svmp::FE::dofs::MeshTopologyInfo topology;
    topology.n_cells = mesh.numCells();
    topology.n_vertices = vertex_count;
    topology.dim = mesh.dimension();
    using Offset = decltype(topology.cell2vertex_offsets)::value_type;
    using Vertex = decltype(topology.cell2vertex_data)::value_type;
    using Gid = decltype(topology.vertex_gids)::value_type;
    for (GlobalIndex cell = 0; cell < mesh.numCells(); ++cell) {
        std::vector<GlobalIndex> nodes;
        mesh.getCellNodes(cell, nodes);
        topology.cell2vertex_offsets.push_back(static_cast<Offset>(topology.cell2vertex_data.size()));
        for (const auto node : nodes) {
            topology.cell2vertex_data.push_back(static_cast<Vertex>(node));
        }
        topology.cell_gids.push_back(static_cast<Gid>(mesh.getCellGlobalId(cell)));
        topology.cell_owner_ranks.push_back(0);
    }
    topology.cell2vertex_offsets.push_back(static_cast<Offset>(topology.cell2vertex_data.size()));
    for (GlobalIndex vertex = 0; vertex < vertex_count; ++vertex) {
        topology.vertex_gids.push_back(static_cast<Gid>(vertex));
    }
    systems::SetupInputs inputs;
    inputs.topology_override = topology;
    sys.setup({}, inputs);

    values.assign(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), Real{0.0});
    const auto* vertex_dofs = sys.fieldDofHandler(field).getEntityDofMap();
    ASSERT_NE(vertex_dofs, nullptr);
    for (GlobalIndex vertex = 0; vertex < vertex_count; ++vertex) {
        const auto p = mesh.getNodeCoordinates(vertex);
        for (const auto dof : vertex_dofs->getVertexDofs(vertex)) {
            values[static_cast<std::size_t>(sys.fieldDofOffset(field) + dof)] = f(p[0], p[1]);
        }
    }
}

[[nodiscard]] Real planeU(Real x, Real y)
{
    return Real{1.0} + Real{2.0} * x + Real{3.0} * y;
}

void expectRejected(PlanarCut& cut,
                    const FormExpr& form,
                    const std::string& reason,
                    const svmp::FE::assembly::CutIntegrationContext* context)
{
    const std::vector<FormExpr> forms{form};
    try {
        (void)systems::evaluateFunctionalForms(cut.assembler, forms, context, systems::CollectiveCommunicator{});
        ADD_FAILURE() << "expected a rejection: " << reason;
    } catch (const svmp::FE::InvalidArgumentException& error) {
        EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
    }
}

} // namespace

TEST(FunctionalFormEvaluator, IntegratesEveryMeasureOfAPlanarCutExactly)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto x = coordinateX();
    const Real c = kInterfaceX;

    struct Case {
        const char* name;
        FormExpr form;
        Real expected;
    };
    const std::vector<Case> cases{
        {"area", one().dx(), kExtent},
        {"u over the strip", u.dx(), Real{26.0}},
        {"x over the wall", x.ds(fixture::kWallMarker), Real{8.0}},
        {"negative area", one().dx(forms::VolumeDomain::cut(fixture::kInterfaceMarker, forms::CutVolumeSide::Negative)),
         c},
        {"x over the negative side", x.dCutVolume(fixture::kInterfaceMarker, forms::CutVolumeSide::Negative),
         Real{0.5} * c * c},
        {"u over the positive side", u.dCutVolume(fixture::kInterfaceMarker, forms::CutVolumeSide::Positive),
         (kExtent - c) * Real{2.5} + (kExtent * kExtent - c * c)},
        {"interface length", one().dI(forms::InterfaceDomain(fixture::kInterfaceMarker)), Real{1.0}},
        {"u over the interface", u.dI(fixture::kInterfaceMarker), Real{1.0} + Real{2.0} * c + Real{1.5}},
        {"contact count", one().dL(contactLine()), Real{1.0}},
        {"x at the contact point", x.dL(contactLine()), c},
        {"wetted wall length", one().ds(wettedWall()), c},
        {"x over the wetted wall", x.ds(wettedWall()), Real{0.5} * c * c},
    };
    std::vector<FormExpr> forms;
    for (const auto& item : cases) {
        forms.push_back(item.form);
    }

    const auto values = cut.evaluate(forms);
    ASSERT_EQ(values.size(), cases.size());
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(cases[i].name);
        EXPECT_NEAR(values[i].value, cases[i].expected, Real{1.0e-12} * std::max(Real{1.0}, cases[i].expected));
        // Nonnegative integrands: the absolute mass sums the same terms.
        EXPECT_EQ(values[i].absolute_mass, values[i].value);
    }
}

TEST(FunctionalFormEvaluator, IntegratesBothGeneratedTracesAtTheSamePhysicalPoint)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto n = FormExpr::normal().component(0);
    const auto values = cut.evaluate({(u.minus() + 2.0 * u.plus()).dI(fixture::kInterfaceMarker),
                                      (n.minus() - n.plus()).dI(fixture::kInterfaceMarker)});
    ASSERT_EQ(values.size(), 2u);
    const Real expected = 3.0 * (1.0 + 2.0*kInterfaceX + 1.5);
    EXPECT_NEAR(values[0].value, expected, 1e-12);
    EXPECT_NEAR(values[0].absolute_mass, expected, 1e-12);
    EXPECT_NEAR(values[1].value, 2.0, 1e-12);
    EXPECT_NEAR(values[1].absolute_mass, 2.0, 1e-12);
}

TEST(FunctionalFormEvaluator, SumsTheSignedTermsOfAFormExactly)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto x = coordinateX();
    const auto negative = forms::CutVolumeSide::Negative;
    const auto positive = forms::CutVolumeSide::Positive;

    const std::vector<FormExpr> forms{
        u.dI(fixture::kInterfaceMarker),
        u.dI(fixture::kInterfaceMarker) - u.dI(fixture::kInterfaceMarker),
        x.dx(),
        -(x.dx()),
        one().dCutVolume(fixture::kInterfaceMarker, negative) +
            one().dCutVolume(fixture::kInterfaceMarker, positive) - one().dx(),
        (x - FormExpr::constant(2.0)).dx(),
    };
    const auto values = cut.evaluate(forms);
    ASSERT_EQ(values.size(), forms.size());

    // The same terms with both signs cancel exactly, to +0.
    EXPECT_EQ(values[1].value, Real{0.0});
    EXPECT_FALSE(std::signbit(values[1].value));
    EXPECT_EQ(values[1].absolute_mass, Real{2.0} * values[0].value);
    // Negation is exact.
    EXPECT_EQ(values[3].value, -values[2].value);
    EXPECT_EQ(values[3].absolute_mass, values[2].value);
    // The two cut volumes partition the strip.
    EXPECT_NEAR(values[4].value, Real{0.0}, Real{1.0e-13});
    EXPECT_NEAR(values[4].absolute_mass, Real{2.0} * kExtent, Real{1.0e-12});
    // A sign change inside the domain: the mass is the integral of |x - 2|.
    EXPECT_NEAR(values[5].value, Real{0.0}, Real{1.0e-13});
    EXPECT_NEAR(values[5].absolute_mass, Real{4.0}, Real{1.0e-12});
}

TEST(FunctionalFormEvaluator, AFormOfOneIntegralIsOneTermUnderAnyNumberOfUnaryMinuses)
{
    const auto a = one().dx();
    const auto b = coordinateX().ds(fixture::kWallMarker);
    const auto c = one().dI(fixture::kInterfaceMarker);
    struct Case {
        const char* name;
        FormExpr form;
        bool single;
        bool sum;
    };
    const std::vector<Case> cases{
        {"one integral", a, true, true},
        {"a negated integral", -a, true, true},
        {"a twice negated integral", -(-b), true, true},
        {"an interface integral", c, true, true},
        {"a sum", a + b, false, true},
        {"a difference", a - c, false, true},
        {"a negated sum", -(a + b), false, true},
        {"the same integral twice", c - c, false, true},
        {"a scaled integral", Real{2.0} * a, false, false},
        {"an integrand", one(), false, false},
        {"no form", FormExpr{}, false, false},
    };
    for (const auto& item : cases) {
        SCOPED_TRACE(item.name);
        EXPECT_EQ(systems::isSingleIntegral(item.form), item.single);
        EXPECT_EQ(systems::isSumOfIntegrals(item.form), item.sum);
    }
}

TEST(FunctionalFormEvaluator, CountsThePointsAndTakesTheLargestIntegrandOfAFormOfOneIntegral)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto x = coordinateX();
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    using fixture::Measure;

    struct Case {
        const char* name;
        Measure measure;
        int marker;
        svmp::FE::geometry::CutIntegrationSide side;
        FormExpr integrand;
        bool negated;
    };
    const std::vector<Case> cases{
        {"u over the strip", Measure::Cell, -1, negative, u, false},
        {"-u over the strip", Measure::Cell, -1, negative, u, true},
        {"x over the boundary", Measure::Boundary, fixture::kWallMarker, negative, x, false},
        {"u over the negative side", Measure::CutVolume, fixture::kInterfaceMarker, negative, u, false},
        {"-u over the positive side", Measure::CutVolume, fixture::kInterfaceMarker, positive, u, true},
        {"u over the interface", Measure::Interface, fixture::kInterfaceMarker, negative, u, false},
        {"x at the interface-boundary point", Measure::Interface, fixture::kContactMarker, negative, x, false},
        {"-x over the active boundary subset", Measure::Interface, fixture::kWettedWallMarker, negative, x, true},
    };
    std::vector<FormExpr> forms;
    for (const auto& item : cases) {
        const auto integral = fixture::integralOver(item.measure, item.marker, item.side, item.integrand);
        forms.push_back(item.negated ? -integral : integral);
    }
    // Both traces at each interface point, and two forms of more than one integral.
    forms.push_back((u.minus() + Real{2.0} * u.plus()).dI(fixture::kInterfaceMarker));
    forms.push_back(u.dx() + x.ds(fixture::kWallMarker));
    forms.push_back(u.dI(fixture::kInterfaceMarker) - u.dI(fixture::kInterfaceMarker));
    // An integrand of both signs over the strip.
    forms.push_back((x - Real{2.0}).dx());

    const auto values = cut.evaluate(forms);
    ASSERT_EQ(values.size(), forms.size());
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(cases[i].name);
        const auto points = fixture::recordQuadraturePoints(cut.assembler, cut.cut_context.get(), cases[i].measure,
                                                            cases[i].marker, cases[i].side, cases[i].integrand);
        ASSERT_TRUE(cut.assembler.getLastResult().success) << cut.assembler.getLastResult().error_message;
        ASSERT_FALSE(points.empty());
        Real largest = -std::numeric_limits<Real>::infinity();
        systems::PointSignCounts signs;
        for (const auto& point : points) {
            const Real signed_value = cases[i].negated ? -point.value : point.value;
            largest = std::max(largest, signed_value);
            signs.above += signed_value > Real{0.0} ? 1u : 0u;
            signs.below += signed_value < Real{0.0} ? 1u : 0u;
        }
        // The points the evaluator integrates, the largest signed value at them, bit for bit, and the points at
        // which the signed value is above and below zero.
        EXPECT_EQ(values[i].point_count, points.size());
        ASSERT_TRUE(values[i].maximum.has_value());
        EXPECT_EQ(std::bit_cast<std::uint64_t>(*values[i].maximum), std::bit_cast<std::uint64_t>(largest))
            << *values[i].maximum << " vs " << largest;
        ASSERT_TRUE(values[i].sign_counts.has_value());
        EXPECT_EQ(values[i].sign_counts->above, signs.above);
        EXPECT_EQ(values[i].sign_counts->below, signs.below);
    }
    // A negated form swaps the counts of its integrand: u > 0 on the strip and x > 0 on the active boundary
    // subset, so u is above zero at every point and -u and -x below.
    EXPECT_EQ(*values[0].sign_counts, (systems::PointSignCounts{.above = values[0].point_count, .below = 0u}));
    EXPECT_EQ(*values[1].sign_counts, (systems::PointSignCounts{.above = 0u, .below = values[1].point_count}));
    EXPECT_EQ(*values[7].sign_counts, (systems::PointSignCounts{.above = 0u, .below = values[7].point_count}));
    // Every cell's own rule integrates dx.
    const auto rule = cut.space.element().quadrature();
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(values[0].point_count, static_cast<std::uint64_t>(kCellCount) * rule->num_points());
    EXPECT_EQ(values[1].point_count, values[0].point_count);
    // u = 1 + 2x + 3y is largest near (4, 1) and smallest near (0, 0).
    EXPECT_GT(*values[0].maximum, Real{9.0});
    EXPECT_LT(*values[0].maximum, Real{12.0});
    EXPECT_GT(*values[1].maximum, Real{-4.0});
    EXPECT_LT(*values[1].maximum, Real{-1.0});
    // One interface-boundary point, at x = kInterfaceX.
    EXPECT_EQ(values[6].point_count, 1u);
    EXPECT_NEAR(*values[6].maximum, kInterfaceX, Real{1.0e-12});

    // The traces at the interface points: one point each, the same points.
    EXPECT_EQ(values[8].point_count, values[5].point_count);
    ASSERT_TRUE(values[8].maximum.has_value());
    EXPECT_NEAR(*values[8].maximum, Real{3.0} * *values[5].maximum, Real{1.0e-12});
    ASSERT_TRUE(values[8].sign_counts.has_value());
    EXPECT_EQ(values[8].sign_counts->above + values[8].sign_counts->below, values[8].point_count);
    // More than one integral: the points of each, and no largest value or sign census.
    EXPECT_EQ(values[9].point_count, values[0].point_count + values[2].point_count);
    EXPECT_FALSE(values[9].maximum.has_value());
    EXPECT_FALSE(values[9].sign_counts.has_value());
    EXPECT_EQ(values[10].point_count, 2u * values[5].point_count);
    EXPECT_FALSE(values[10].maximum.has_value());
    EXPECT_FALSE(values[10].sign_counts.has_value());
    // x - 2 is above zero at the points right of x = 2 and below at those left of it.
    const auto both_signs = fixture::recordQuadraturePoints(cut.assembler, nullptr, Measure::Cell, -1, negative,
                                                            x - Real{2.0});
    const auto right = static_cast<std::uint64_t>(
        std::count_if(both_signs.begin(), both_signs.end(), [](const auto& p) { return p.value > Real{0.0}; }));
    const auto left = static_cast<std::uint64_t>(
        std::count_if(both_signs.begin(), both_signs.end(), [](const auto& p) { return p.value < Real{0.0}; }));
    EXPECT_GT(right, 0u);
    EXPECT_GT(left, 0u);
    EXPECT_EQ(right + left, values[0].point_count);
    EXPECT_EQ(values[11].point_count, values[0].point_count);
    ASSERT_TRUE(values[11].sign_counts.has_value());
    EXPECT_EQ(*values[11].sign_counts, (systems::PointSignCounts{.above = right, .below = left}));
}

TEST(FunctionalFormEvaluator, TheLargestIntegrandIsNaNAfterANaNPointPlusZeroForZerosAndMinusInfinityWithoutPoints)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto x = coordinateX();
    const auto y = coordinateY();
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    using fixture::Measure;
    constexpr int kNoFaceMarker = 999;

    // The point of the largest x + y, alone: halfway between the two largest values of x + y.
    auto sums = fixture::recordQuadraturePoints(cut.assembler, nullptr, Measure::Cell, -1, negative, x + y);
    ASSERT_GE(sums.size(), 2u);
    std::sort(sums.begin(), sums.end(), [](const auto& a, const auto& b) { return a.value < b.value; });
    ASSERT_LT(sums[sums.size() - 2].value, sums.back().value);
    const Real threshold = Real{0.5} * (sums[sums.size() - 2].value + sums.back().value);
    const auto at_one_point =
        conditional(gt(x + y, threshold), FormExpr::constant(std::numeric_limits<Real>::quiet_NaN()), u);
    // -0 left of x = 2 and +0 right of it; -0 everywhere.  The zeros are x
    // (positive at every point) times the kernel constants +0 and -0: the
    // code generator folds the sign of a literal zero.
    const std::array<Real, 2> zeros{Real{0.0}, -Real{0.0}};
    cut.assembler.setJITConstants(zeros);
    const auto plus_zero = x * FormExpr::parameterRef(0);
    const auto minus_zero = x * FormExpr::parameterRef(1);
    const auto both_zeros = conditional(gt(x, Real{2.0}), plus_zero, minus_zero);
    const auto negative_zero = conditional(gt(x, Real{-1.0}), minus_zero, plus_zero);

    const auto nan_points = fixture::recordQuadraturePoints(cut.assembler, nullptr, Measure::Cell, -1, negative,
                                                            at_one_point);
    EXPECT_EQ(std::count_if(nan_points.begin(), nan_points.end(), [](const auto& p) { return std::isnan(p.value); }),
              1);
    const auto zero_points = fixture::recordQuadraturePoints(cut.assembler, nullptr, Measure::Cell, -1, negative,
                                                             both_zeros);
    EXPECT_TRUE(std::any_of(zero_points.begin(), zero_points.end(),
                            [](const auto& p) { return p.value == Real{0.0} && std::signbit(p.value); }));
    EXPECT_TRUE(std::any_of(zero_points.begin(), zero_points.end(),
                            [](const auto& p) { return p.value == Real{0.0} && !std::signbit(p.value); }));

    const std::vector<FormExpr> forms{
        at_one_point.dx(),
        -(at_one_point.dx()),
        both_zeros.dx(),
        negative_zero.dx(),
        -(both_zeros.dx()),
        one().ds(kNoFaceMarker),
        -(one().ds(kNoFaceMarker)),
        at_one_point.dx() + u.dx(),
    };
    const auto values = cut.evaluate(forms);
    ASSERT_EQ(values.size(), forms.size());
    const auto cell_points = static_cast<std::uint64_t>(nan_points.size());
    for (std::size_t i : {0u, 1u}) {
        SCOPED_TRACE(i);
        ASSERT_TRUE(values[i].maximum.has_value());
        EXPECT_TRUE(std::isnan(*values[i].maximum));
        EXPECT_TRUE(std::isnan(values[i].value));
        EXPECT_EQ(values[i].point_count, cell_points);
    }
    // The NaN point counts in neither sign; u > 0 at the others, -u < 0.
    EXPECT_EQ(*values[0].sign_counts, (systems::PointSignCounts{.above = cell_points - 1u, .below = 0u}));
    EXPECT_EQ(*values[1].sign_counts, (systems::PointSignCounts{.above = 0u, .below = cell_points - 1u}));
    for (std::size_t i : {2u, 3u, 4u}) {
        SCOPED_TRACE(i);
        ASSERT_TRUE(values[i].maximum.has_value());
        EXPECT_EQ(*values[i].maximum, Real{0.0});
        EXPECT_FALSE(std::signbit(*values[i].maximum));
        EXPECT_EQ(values[i].value, Real{0.0});
        EXPECT_FALSE(std::signbit(values[i].value));
        EXPECT_EQ(values[i].point_count, cell_points);
        // A zero of either sign counts in neither.
        EXPECT_EQ(values[i].sign_counts, std::optional<systems::PointSignCounts>(systems::PointSignCounts{}));
    }
    for (std::size_t i : {5u, 6u}) {
        SCOPED_TRACE(i);
        EXPECT_EQ(values[i].point_count, 0u);
        ASSERT_TRUE(values[i].maximum.has_value());
        EXPECT_EQ(*values[i].maximum, -std::numeric_limits<Real>::infinity());
        EXPECT_EQ(values[i].value, Real{0.0});
        EXPECT_EQ(values[i].absolute_mass, Real{0.0});
        // No point: no point of either sign.
        EXPECT_EQ(values[i].sign_counts, std::optional<systems::PointSignCounts>(systems::PointSignCounts{}));
    }
    EXPECT_FALSE(values[7].maximum.has_value());
    EXPECT_FALSE(values[7].sign_counts.has_value());
    EXPECT_TRUE(std::isnan(values[7].value));
    EXPECT_EQ(values[7].point_count, 2u * cell_points);
}

TEST(FunctionalFormEvaluator, ThreadedCellEvaluationPreservesTheExactValueMassPointCountAndMaximum)
{
    constexpr GlobalIndex cells = 256;
    fixture::QuadStripMeshAccess mesh(0, 1, cells, static_cast<Real>(cells));
    const auto dofs = fixture::quadStripDofMap(mesh);
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Quad4, 1);
    const auto u = fixture::nodalValues(mesh, [](Real x, Real) { return 2.0 * x - cells; });
    svmp::FE::assembly::FunctionalAssembler assembler;
    fixture::configureQuadStripAssembler(assembler, mesh, dofs, space, u);
    const auto u_field = FormExpr::discreteField(fixture::kField, space, "u");
    const std::vector<FormExpr> integrals{one().dx(), u_field.dx(), -(u_field.dx())};
    const auto evaluate = [&](int workers) {
        auto options = assembler.getOptions();
        options.num_threads = workers;
        options.deterministic = true;
        assembler.setOptions(options);
        return systems::evaluateFunctionalForms(assembler, integrals, nullptr, systems::CollectiveCommunicator{});
    };
    const auto serial = evaluate(1);
    ASSERT_EQ(serial.size(), 3u);
    EXPECT_NEAR(serial[0].value, cells, 1e-11);
    EXPECT_NEAR(serial[1].value, 0.0, 1e-10);
    EXPECT_NEAR(serial[1].absolute_mass, cells * cells / 2.0, 1e-9);
    // u = 2x - cells: largest near x = cells, smallest near x = 0.
    EXPECT_GT(*serial[1].maximum, static_cast<Real>(cells - 1));
    EXPECT_LT(*serial[1].maximum, static_cast<Real>(cells));
    EXPECT_GT(*serial[2].maximum, static_cast<Real>(cells - 1));
    EXPECT_LT(*serial[2].maximum, static_cast<Real>(cells));
    EXPECT_EQ(serial[0].point_count, static_cast<std::uint64_t>(cells) * space.element().quadrature()->num_points());
    // u = 2x - cells is below zero on the left half and above on the right: half of the points each.
    ASSERT_TRUE(serial[1].sign_counts.has_value());
    EXPECT_EQ(serial[1].sign_counts->above, serial[0].point_count / 2u);
    EXPECT_EQ(serial[1].sign_counts->below, serial[0].point_count / 2u);
    EXPECT_EQ(*serial[2].sign_counts,
              (systems::PointSignCounts{.above = serial[1].sign_counts->below, .below = serial[1].sign_counts->above}));
    for (int workers : {2, 4, 4}) {
        const auto parallel = evaluate(workers);
        ASSERT_EQ(parallel.size(), serial.size());
        for (std::size_t i = 0; i < serial.size(); ++i) {
            EXPECT_EQ(parallel[i].value, serial[i].value);
            EXPECT_EQ(parallel[i].absolute_mass, serial[i].absolute_mass);
            EXPECT_EQ(parallel[i].point_count, serial[i].point_count);
            ASSERT_TRUE(parallel[i].maximum.has_value());
            EXPECT_EQ(std::bit_cast<std::uint64_t>(*parallel[i].maximum),
                      std::bit_cast<std::uint64_t>(*serial[i].maximum));
            EXPECT_EQ(parallel[i].sign_counts, serial[i].sign_counts);
        }
    }
}

TEST(FunctionalFormEvaluator, EvaluatesTheDeclaredFunctionalsOfASystemInOrder)
{
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::discreteField(u_field, *space, "u");
    systems::declareFunctionalForm(
        sys, {.name = "energy", .kind = systems::FunctionalKind::Stored, .form = (Real{0.5} * u * u).dx(), .owner = "t"});
    systems::declareFunctionalForm(
        sys, {.name = "wetted_wall", .kind = systems::FunctionalKind::Measure, .form = one().ds(wettedWall()), .owner = "t"});
    systems::declareFunctionalForm(
        sys, {.name = "interface_u", .kind = systems::FunctionalKind::Power, .form = u.dI(fixture::kInterfaceMarker), .owner = "t"});
    // Two wall functionals: u on the contact lines of every wall, x on the
    // wetted part of the wall kWallMarker.
    systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                 .boundary_entry = "wall.{}.",
                                                 .quantity = "contact_u",
                                                 .kind = systems::FunctionalKind::Power,
                                                 .measure = systems::BoundaryFunctionalMeasure::ContactLines,
                                                 .integrand = u,
                                                 .owner = "t"});
    systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                 .boundary_entry = "wall.{}.",
                                                 .quantity = "wetted_x",
                                                 .kind = systems::FunctionalKind::Measure,
                                                 .measure = systems::BoundaryFunctionalMeasure::ActiveBoundarySubset,
                                                 .by_boundary = {{fixture::kWallMarker, coordinateX()}},
                                                 .owner = "t"});
    const auto rejects = [&](systems::BoundaryFunctionalFormDeclaration declaration, const std::string& reason) {
        try {
            systems::declareBoundaryFunctionalForm(sys, std::move(declaration));
            ADD_FAILURE() << "expected a rejection: " << reason;
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
    };
    const std::string entry = "wall.{}.";
    rejects({.prefix = "t.", .boundary_entry = entry, .quantity = "measured", .integrand = one().dx(), .owner = "t"},
            "has a measure");
    rejects({.prefix = "t.", .boundary_entry = entry, .quantity = "contact_u", .integrand = u, .owner = "t"},
            "already declared");
    rejects({.prefix = "t.", .boundary_entry = entry, .quantity = "none", .owner = "t"}, "no integrand");
    ASSERT_EQ(systems::boundaryFunctionalForms(sys).size(), 2u);

    // u = 1 + 2x + 3y at the vertex DOFs.
    std::vector<Real> u_values;
    ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, mesh->numVertices(), u_field, planeU, u_values));
    sys.setCutIntegrationContext(
        fixture::quadStripCutContext(*mesh, [](Real x, Real) { return x - kInterfaceX; }));

    systems::SystemStateView state;
    state.u = u_values;
    const auto values = systems::evaluateDeclaredFunctionalForms(sys, state, systems::CollectiveCommunicator{});
    ASSERT_EQ(values.size(), 3u);
    // 0.5 * integral of (1 + 2x + 3y)^2 over [0, 4] x [0, 1].
    EXPECT_NEAR(values[0].value, Real{290.0} / Real{3.0}, Real{1.0e-11});
    EXPECT_NEAR(values[1].value, kInterfaceX, Real{1.0e-12});
    EXPECT_NEAR(values[2].value, Real{1.0} + Real{2.0} * kInterfaceX + Real{1.5}, Real{1.0e-12});

    // The wall functionals over the wall domains of the snapshot.
    const auto& snapshots = sys.cutIntegrationContext()->levelSetGeometrySnapshots();
    ASSERT_EQ(snapshots.size(), 1u);
    const std::vector<int> walls{fixture::kWallMarker};
    const std::vector<std::string_view> quantities{"contact_u", "wetted_x"};
    const auto declared_boundaries = svmp::FE::systems::declaredBoundaryFunctionalForms(
        sys, "t.", *snapshots.front(), walls, svmp::FE::geometry::CutIntegrationSide::Negative, quantities);
    ASSERT_EQ(declared_boundaries.size(), 2u);
    EXPECT_EQ(declared_boundaries[0].name, "t.wall." + std::to_string(fixture::kWallMarker) + ".contact_u");
    EXPECT_EQ(declared_boundaries[1].name, "t.wall." + std::to_string(fixture::kWallMarker) + ".wetted_x");
    EXPECT_EQ(declared_boundaries[1].boundary, fixture::kWallMarker);
    const std::vector<FormExpr> boundary_forms{declared_boundaries[0].form, declared_boundaries[1].form};
    const auto boundary_values =
        systems::evaluateFunctionalForms(sys, boundary_forms, state, systems::CollectiveCommunicator{});
    EXPECT_NEAR(boundary_values[0].value, Real{1.0} + Real{2.0} * kInterfaceX, Real{1.0e-12});   // u(c, 0)
    EXPECT_NEAR(boundary_values[1].value, Real{0.5} * kInterfaceX * kInterfaceX, Real{1.0e-12});
    // Another wall has no domain in the snapshot: no form.
    const std::vector<int> other_wall{fixture::kWallMarker + 1000};
    EXPECT_TRUE(svmp::FE::systems::declaredBoundaryFunctionalForms(
                    sys, "t.", *snapshots.front(), other_wall, svmp::FE::geometry::CutIntegrationSide::Negative,
                    quantities)
                    .empty());

    // The same forms through a standalone assembler give the same values.
    PlanarCut cut;
    const auto standalone = cut.evaluate({(Real{0.5} * cut.u() * cut.u()).dx(),
                                          one().ds(wettedWall()),
                                          cut.u().dI(fixture::kInterfaceMarker)});
    for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_NEAR(values[i].value, standalone[i].value, Real{1.0e-12} * std::max(Real{1.0}, values[i].value));
    }
}

TEST(FunctionalFormEvaluator, LooksUpADeclaredFunctionalByPrefixAndName)
{
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::discreteField(u_field, *space, "u");
    // Nothing declared yet: no form.
    EXPECT_FALSE(systems::functionalForm(sys, "t.", "energy").has_value());

    const auto energy = (Real{0.5} * u * u).dx();
    const auto rate = u.ds(fixture::kWallMarker);
    const auto other = one().dx();
    systems::declareFunctionalForm(
        sys, {.name = "t.energy", .kind = systems::FunctionalKind::Stored, .form = energy, .owner = "t"});
    systems::declareFunctionalForm(
        sys, {.name = "t.energy_rate", .kind = systems::FunctionalKind::Power, .form = rate, .owner = "t"});
    systems::declareFunctionalForm(
        sys, {.name = "tt.energy", .kind = systems::FunctionalKind::Measure, .form = other, .owner = "t"});
    // A per-marker functional is not a declared functional.
    systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                 .boundary_entry = "wall.{}.",
                                                 .quantity = "points",
                                                 .kind = systems::FunctionalKind::Measure,
                                                 .measure = systems::BoundaryFunctionalMeasure::ContactLines,
                                                 .integrand = one(),
                                                 .owner = "t"});

    const auto expect_form = [&](std::string_view prefix, std::string_view name, const FormExpr& expected) {
        const auto found = systems::functionalForm(sys, prefix, name);
        ASSERT_TRUE(found.has_value()) << prefix << name;
        EXPECT_EQ(found->node(), expected.node()); // the declared form itself
    };
    expect_form("t.", "energy", energy);
    expect_form("t.", "energy_rate", rate);
    expect_form("tt.", "energy", other);
    // The declared name is the concatenation, however it is split.
    expect_form("t", ".energy", energy);
    expect_form("", "t.energy", energy);
    expect_form("t.energy", "", energy);

    const std::string per_marker = "wall." + std::to_string(fixture::kWallMarker) + ".points";
    const std::vector<std::pair<std::string_view, std::string_view>> misses{
        {"t.", "energ"}, {"t.", "energy_"}, {"t.", "power"}, {"u.", "energy"}, {"t.", ""},
        {"", ""},        {"t.", "Energy"},  {"tt.", "energy_rate"}, {"t.", per_marker}};
    for (const auto& [prefix, name] : misses) {
        EXPECT_FALSE(systems::functionalForm(sys, prefix, name).has_value()) << prefix << name;
    }
}

// A per-boundary functional is named by the catalogue entry of its declared entry and quantity under its prefix, the
// entry's {} taking the boundary marker.  With the entry "wall.{}." that is, byte for byte, the name
// "<prefix>wall.<b>.<quantity>" composed before the entry was declared.  A declaration whose entry holds no {} is refused
// before it is stored.
TEST(FunctionalFormEvaluator, APerBoundaryFunctionalIsNamedByTheCatalogueEntryOfItsEntryAndQuantity)
{
    const systems::BoundaryFunctionalFormDeclaration declaration{
        .prefix = "free_surface.3.",
        .boundary_entry = "wall.{}.",
        .quantity = "contact_measure",
        .kind = systems::FunctionalKind::Measure,
        .measure = systems::BoundaryFunctionalMeasure::ContactLines,
        .integrand = one(),
        .owner = "t"};
    EXPECT_EQ(systems::boundaryFunctionalName(declaration, 5), "free_surface.3.wall.5.contact_measure");
    EXPECT_EQ(systems::boundaryFunctionalName(declaration, 5),
              systems::catalogueEntryName("wall.{}.contact_measure", "free_surface.3.", "5"));
    for (const int boundary : {0, 5, 17, 1234, -1}) {
        EXPECT_EQ(systems::boundaryFunctionalName(declaration, boundary),
                  declaration.prefix + "wall." + std::to_string(boundary) + "." + declaration.quantity);
    }
    // The first {} of another entry takes the marker wherever it stands.
    auto other = declaration;
    other.boundary_entry = "b{}/";
    EXPECT_EQ(systems::boundaryFunctionalName(other, 5), "free_surface.3.b5/contact_measure");

    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    systems::FESystem sys(mesh);
    for (const std::string entry : {"", "wall.", "wall.{.", "wall.}{."}) {
        auto refused = declaration;
        refused.boundary_entry = entry;
        try {
            systems::declareBoundaryFunctionalForm(sys, std::move(refused));
            ADD_FAILURE() << "expected a refusal of the entry '" << entry << "'";
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find("the boundary entry must hold {}"), std::string::npos)
                << error.what();
        }
    }
    EXPECT_TRUE(systems::boundaryFunctionalForms(sys).empty());
    systems::declareBoundaryFunctionalForm(sys, declaration);
    ASSERT_EQ(systems::boundaryFunctionalForms(sys).size(), 1u);
    EXPECT_EQ(systems::boundaryFunctionalForms(sys).front().boundary_entry, "wall.{}.");
}

TEST(FunctionalFormEvaluator, EvaluatesAtTheClockOfAnIssuedLevelOnSimplexAndQuadSnapshots)
{
    // A level whose other clock words differ from its state time and from the
    // caller's step: only the state time and the step reach the forms.
    systems::OperatorStageMeasurementMetadata level;
    level.step_start_time = Real{1.5};
    level.state_time = Real{2.0};
    level.rate_time = Real{5.0};
    level.step_end_time = Real{7.0};
    level.dt = Real{3.0};
    constexpr Real step_length = Real{0.5};
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;

    const auto check = [&](const std::shared_ptr<const svmp::FE::assembly::IMeshAccess>& mesh,
                           GlobalIndex vertex_count,
                           svmp::FE::ElementType type,
                           const std::shared_ptr<const svmp::FE::interfaces::LevelSetGeometrySnapshot>& snapshot,
                           int boundary_marker,
                           Real expected_point_u,
                           Real expected_subset_measure) {
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(type, 1);
        systems::FESystem sys(mesh);
        const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
        const auto u = FormExpr::discreteField(u_field, *space, "u");
        using Measure = systems::BoundaryFunctionalMeasure;
        const auto declare = [&](const char* quantity, Measure measure, FormExpr integrand) {
            systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                         .boundary_entry = "wall.{}.",
                                                         .quantity = quantity,
                                                         .kind = systems::FunctionalKind::Integral,
                                                         .measure = measure,
                                                         .integrand = std::move(integrand),
                                                         .owner = "t"});
        };
        declare("clock", Measure::ContactLines, FormExpr::time());
        declare("points", Measure::ContactLines, one());
        declare("u", Measure::ContactLines, u);
        declare("step", Measure::ActiveBoundarySubset, FormExpr::timeStep());
        declare("subset", Measure::ActiveBoundarySubset, one());
        declare("below", Measure::ActiveBoundarySubset, -u);
        std::vector<Real> u_values;
        ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, vertex_count, u_field, planeU, u_values));
        auto context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
        context->addLevelSetGeometrySnapshot(snapshot);
        sys.setCutIntegrationContext(context);

        const std::vector<int> markers{boundary_marker};
        const std::vector<std::string_view> quantities{"clock", "points", "u", "step", "subset", "below"};
        const auto declared =
            systems::declaredBoundaryFunctionalForms(sys, "t.", *snapshot, markers, negative, quantities);
        ASSERT_EQ(declared.size(), quantities.size());
        std::vector<FormExpr> forms;
        for (const auto& entry : declared) {
            forms.push_back(entry.form);
        }

        const systems::CollectiveCommunicator comm{};
        const auto values =
            systems::evaluateFunctionalFormsAtLevel(sys, forms, u_values, level, step_length, comm, "unused");
        ASSERT_EQ(values.size(), forms.size());
        // The view of the state at the state time and the step, bit for bit.
        systems::SystemStateView view;
        view.u = u_values;
        view.time = level.state_time;
        view.dt = step_length;
        const auto direct = systems::evaluateFunctionalForms(sys, forms, view, comm);
        ASSERT_EQ(direct.size(), forms.size());
        for (std::size_t i = 0; i < forms.size(); ++i) {
            SCOPED_TRACE(quantities[i]);
            EXPECT_EQ(std::bit_cast<std::uint64_t>(values[i].value), std::bit_cast<std::uint64_t>(direct[i].value));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(values[i].absolute_mass),
                      std::bit_cast<std::uint64_t>(direct[i].absolute_mass));
            EXPECT_EQ(values[i].point_count, direct[i].point_count);
            // Each declared functional on one boundary is one integral.
            ASSERT_TRUE(values[i].maximum.has_value());
            ASSERT_TRUE(direct[i].maximum.has_value());
            EXPECT_EQ(std::bit_cast<std::uint64_t>(*values[i].maximum),
                      std::bit_cast<std::uint64_t>(*direct[i].maximum));
            ASSERT_TRUE(values[i].sign_counts.has_value());
            EXPECT_EQ(values[i].sign_counts, direct[i].sign_counts);
        }
        // Every integrand but -u is above zero at each of its points, and -u is below (u > 0 on the mesh).
        for (std::size_t i = 0; i < forms.size(); ++i) {
            SCOPED_TRACE(quantities[i]);
            const auto expected = quantities[i] == "below"
                                      ? systems::PointSignCounts{.above = 0u, .below = values[i].point_count}
                                      : systems::PointSignCounts{.above = values[i].point_count, .below = 0u};
            EXPECT_EQ(*values[i].sign_counts, expected);
        }
        EXPECT_EQ(values[5].point_count, values[4].point_count);
        // The points and the largest values on the snapshot: the interface-
        // boundary intersection is one point, where the clock is the state
        // time; the step and the measure of the active boundary subset take
        // the same points.
        EXPECT_EQ(values[1].point_count, 1u);
        EXPECT_EQ(values[0].point_count, 1u);
        EXPECT_EQ(values[2].point_count, 1u);
        EXPECT_EQ(*values[0].maximum, level.state_time);
        EXPECT_EQ(*values[1].maximum, Real{1.0});
        EXPECT_NEAR(*values[2].maximum, expected_point_u, Real{1.0e-12});
        EXPECT_GT(values[4].point_count, 0u);
        EXPECT_EQ(values[3].point_count, values[4].point_count);
        EXPECT_EQ(*values[3].maximum, step_length);
        EXPECT_EQ(*values[4].maximum, Real{1.0});
        // The clock is the state time and the step (powers of two scale the
        // exact sums exactly).
        EXPECT_EQ(values[0].value, level.state_time * values[1].value);
        EXPECT_EQ(values[3].value, step_length * values[4].value);
        EXPECT_NEAR(values[1].value, Real{1.0}, Real{1.0e-12});
        EXPECT_NEAR(values[2].value, expected_point_u, Real{1.0e-12});
        EXPECT_NEAR(values[4].value, expected_subset_measure, Real{1.0e-12});
        // No form on any rank: nothing is evaluated.
        EXPECT_TRUE(
            systems::evaluateFunctionalFormsAtLevel(sys, {}, u_values, level, step_length, comm, "unused").empty());
    };

    {
        SCOPED_TRACE("Quad4");
        // The vertical line x = kInterfaceX meets the boundary y = 0 at one
        // point; its negative part is [0, kInterfaceX].
        auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
        const auto snapshot =
            fixture::buildQuadStripSnapshot(*mesh, [](Real x, Real) { return x - kInterfaceX; }, {});
        check(mesh, mesh->numVertices(), svmp::FE::ElementType::Quad4, snapshot, fixture::kWallMarker,
              planeU(kInterfaceX, Real{0.0}), kInterfaceX);
    }
    {
        SCOPED_TRACE("Triangle3");
        namespace quad_cut = svmp::FE::testing::quad_cut;
        constexpr int boundary_marker = 17;
        auto mesh = std::make_shared<quad_cut::SingleQuadBoundaryMesh>(
            boundary_marker, 0, 1, 0, true, svmp::FE::ElementType::Triangle3,
            std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
            /*expose_opposite_face=*/true);
        // phi = y - 1/2 meets the boundary x = 0 at (0, 1/2); the negative part
        // of the boundary is y = 0 and x = 0 below that point.
        const auto snapshot = quad_cut::triangleCutSnapshot(*mesh, 151, boundary_marker, {{-0.5, -0.5, 0.5}});
        check(mesh, 3, svmp::FE::ElementType::Triangle3, snapshot, boundary_marker, planeU(Real{0.0}, Real{0.5}),
              Real{1.5});
    }
}

TEST(FunctionalFormEvaluator, EvaluatesNamedSumsOfDeclaredFunctionalsOnSimplexAndQuadSnapshots)
{
    constexpr Real time = Real{1.5};
    constexpr Real dt = Real{0.25};
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    // The caller's names: three per-boundary quantities, their totals, and the
    // total of a quantity nothing declares.
    static constexpr std::array<std::string_view, 3> boundary_quantities{"points", "subset", "scaled"};
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 4> totals{
        {{"points_total", "points"}, {"subset_total", "subset"}, {"scaled_total", "scaled"}, {"absent_total", "absent"}}};
    const systems::NamedFunctionalSumNames names{.boundary_quantities = boundary_quantities, .totals = totals};
    using Request = std::vector<std::vector<std::string_view>>;

    const auto check = [&](const std::shared_ptr<const svmp::FE::assembly::IMeshAccess>& mesh,
                           GlobalIndex vertex_count,
                           svmp::FE::ElementType type,
                           const std::shared_ptr<const svmp::FE::interfaces::LevelSetGeometrySnapshot>& snapshot,
                           int interface_marker,
                           Real cell_measure,
                           Real expected_subset_measure,
                           std::size_t positive_parts) {
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(type, 1);
        systems::FESystem sys(mesh);
        const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
        const auto u = FormExpr::discreteField(u_field, *space, "u");
        const auto clock = (FormExpr::time() + Real{2.0} * FormExpr::timeStep()).dx();
        using Kind = systems::FunctionalKind;
        systems::declareFunctionalForm(sys, {.name = "t.area", .kind = Kind::Measure, .form = one().dx(), .owner = "t"});
        systems::declareFunctionalForm(sys, {.name = "t.clock", .kind = Kind::Integral, .form = clock, .owner = "t"});
        systems::declareFunctionalForm(sys, {.name = "t.u", .kind = Kind::Integral, .form = u.dx(), .owner = "t"});
        using Measure = systems::BoundaryFunctionalMeasure;
        const auto declare = [&](const char* quantity, Measure measure, FormExpr integrand) {
            systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                         .boundary_entry = "wall.{}.",
                                                         .quantity = quantity,
                                                         .kind = Kind::Measure,
                                                         .measure = measure,
                                                         .integrand = std::move(integrand),
                                                         .owner = "t"});
        };
        declare("points", Measure::ContactLines, one());
        declare("subset", Measure::ActiveBoundarySubset, one());
        declare("scaled", Measure::ActiveBoundarySubset, FormExpr::constant(-2.5));
        declare("other", Measure::ActiveBoundarySubset, u); // not one of the caller's quantities
        std::vector<Real> u_values;
        ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, vertex_count, u_field, planeU, u_values));
        auto context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
        context->addLevelSetGeometrySnapshot(snapshot);
        sys.setCutIntegrationContext(context);

        // The per-boundary forms of the declarations on the snapshot's one boundary.
        const auto boundaries = svmp::FE::interfaces::snapshotBoundaryMarkers(*snapshot);
        ASSERT_EQ(boundaries.size(), 1u);
        const std::vector<std::string_view> all{"points", "subset", "scaled", "other"};
        const auto declared = systems::declaredBoundaryFunctionalForms(sys, "t.", *snapshot, boundaries, negative, all);
        ASSERT_EQ(declared.size(), all.size());
        // A per-boundary name is the declared name without the prefix.
        const std::string subset_name = declared[1].name.substr(2);
        const std::string other_name = declared[3].name.substr(2);

        const Request sums{{"area"},         {"clock"},       {"points_total"}, {"subset_total", "scaled_total"},
                           {subset_name},    {"absent_total"}, {"u", "area"}};
        const auto values =
            systems::evaluateNamedFunctionalSums(sys, "t.", interface_marker, negative, names, sums, u_values, time, dt);
        ASSERT_TRUE(values.has_value());
        ASSERT_EQ(values->size(), sums.size());
        // Bit for bit the values of the same sums of the declared forms, evaluated on the view (time, dt, u).
        const std::vector<FormExpr> direct_forms{one().dx(),
                                                 clock,
                                                 declared[0].form,
                                                 declared[1].form + declared[2].form,
                                                 declared[1].form,
                                                 FormExpr::constant(0.0).dI(interface_marker),
                                                 u.dx() + one().dx()};
        systems::SystemStateView view;
        view.u = u_values;
        view.time = time;
        view.dt = dt;
        const systems::CollectiveCommunicator comm{};
        const auto direct = systems::evaluateFunctionalForms(sys, direct_forms, view, comm);
        ASSERT_EQ(direct.size(), sums.size());
        for (std::size_t i = 0; i < sums.size(); ++i) {
            SCOPED_TRACE(i);
            EXPECT_EQ(std::bit_cast<std::uint64_t>((*values)[i]), std::bit_cast<std::uint64_t>(direct[i].value));
        }
        EXPECT_NEAR((*values)[0], cell_measure, Real{1.0e-12});
        EXPECT_EQ((*values)[1], (time + Real{2.0} * dt) * (*values)[0]); // the clock reaches the forms
        EXPECT_NEAR((*values)[2], Real{1.0}, Real{1.0e-12});            // one contact point
        EXPECT_NEAR((*values)[3], Real{-1.5} * expected_subset_measure, Real{1.0e-12});
        EXPECT_NEAR((*values)[4], expected_subset_measure, Real{1.0e-12});
        EXPECT_EQ((*values)[5], Real{0.0}); // a total without a form is the zero form

        // The other side selects the boundary's other parts.
        const std::vector<std::string_view> subset{"subset"};
        const auto positive_forms = systems::declaredBoundaryFunctionalForms(sys, "t.", *snapshot, boundaries, positive, subset);
        ASSERT_EQ(positive_forms.size(), positive_parts);
        const std::vector<FormExpr> positive_total{positive_forms.empty() ? FormExpr::constant(0.0).dI(interface_marker)
                                                                          : positive_forms.front().form};
        const auto on_positive = systems::evaluateNamedFunctionalSums(sys, "t.", interface_marker, positive, names,
                                                                      Request{{"subset_total"}}, u_values, time, dt);
        ASSERT_TRUE(on_positive.has_value());
        EXPECT_EQ(std::bit_cast<std::uint64_t>(on_positive->front()),
                  std::bit_cast<std::uint64_t>(systems::evaluateFunctionalForms(sys, positive_total, view, comm).front().value));
        // A per-boundary name selects the parts on the caller's side: none on the quad's positive side.
        const auto positive_named = systems::evaluateNamedFunctionalSums(sys, "t.", interface_marker, positive, names,
                                                                         Request{{subset_name}}, u_values, time, dt);
        ASSERT_EQ(positive_named.has_value(), !positive_forms.empty());
        if (positive_named.has_value()) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(positive_named->front()),
                      std::bit_cast<std::uint64_t>(on_positive->front()));
            EXPECT_NE(positive_named->front(), (*values)[4]);
        }

        // All or none: nothing when the request or a list is empty or a name is unresolved.
        const auto none = [&](const Request& request,
                              std::optional<svmp::FE::geometry::CutIntegrationSide> side,
                              int marker) {
            return !systems::evaluateNamedFunctionalSums(sys, "t.", marker, side, names, request, u_values, time, dt)
                        .has_value();
        };
        EXPECT_TRUE(none({}, negative, interface_marker));
        EXPECT_TRUE(none({{}}, negative, interface_marker));
        EXPECT_TRUE(none({{"area"}, {}}, negative, interface_marker));
        EXPECT_TRUE(none({{"area", "missing"}}, negative, interface_marker));
        EXPECT_TRUE(none({{"area"}, {"missing"}}, negative, interface_marker));
        EXPECT_TRUE(none({{"t.area"}}, negative, interface_marker)); // the prefix is not part of a name
        EXPECT_TRUE(none({{other_name}}, negative, interface_marker)); // a quantity the caller does not list
        // Without an active side, or without a snapshot bound to the marker, only declared names resolve.
        EXPECT_TRUE(none({{"subset_total"}}, std::nullopt, interface_marker));
        EXPECT_TRUE(none({{subset_name}}, std::nullopt, interface_marker));
        EXPECT_TRUE(none({{"subset_total"}}, negative, interface_marker + 1000));
        EXPECT_FALSE(none({{"area"}}, std::nullopt, interface_marker));
        EXPECT_FALSE(none({{"area"}}, negative, interface_marker + 1000));
    };

    {
        SCOPED_TRACE("Quad4");
        // The vertical line x = kInterfaceX meets the boundary y = 0 at one
        // point; its negative part is [0, kInterfaceX], and the snapshot has
        // no positive part.
        auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
        const auto snapshot =
            fixture::buildQuadStripSnapshot(*mesh, [](Real x, Real) { return x - kInterfaceX; }, {});
        check(mesh, mesh->numVertices(), svmp::FE::ElementType::Quad4, snapshot, fixture::kInterfaceMarker,
              kExtent, kInterfaceX, 0u);
    }
    {
        SCOPED_TRACE("Triangle3");
        namespace quad_cut = svmp::FE::testing::quad_cut;
        constexpr int boundary_marker = 17;
        constexpr int interface_marker = 151;
        auto mesh = std::make_shared<quad_cut::SingleQuadBoundaryMesh>(
            boundary_marker, 0, 1, 0, true, svmp::FE::ElementType::Triangle3,
            std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
            /*expose_opposite_face=*/true);
        // phi = y - 1/2 meets the boundary x = 0 at (0, 1/2); the negative part
        // of the boundary is y = 0 and x = 0 below that point.
        const auto snapshot =
            quad_cut::triangleCutSnapshot(*mesh, interface_marker, boundary_marker, {{-0.5, -0.5, 0.5}});
        check(mesh, 3, svmp::FE::ElementType::Triangle3, snapshot, interface_marker, Real{0.5}, Real{1.5}, 1u);
    }
}

TEST(FunctionalFormEvaluator, ReadsTheBoundaryNormalOfAFlatWall)
{
    // The wall y = 0: its rules' boundary normal is the configured wall normal (0, -1).
    PlanarCut cut;
    const Real c = kInterfaceX;
    const auto n_boundary = FormExpr::boundaryNormal();
    const auto configured = forms::FormExpr::asVector({FormExpr::constant(0.0), FormExpr::constant(-1.0)});
    const std::vector<FormExpr> forms{
        n_boundary.component(0).dL(contactLine()),
        n_boundary.component(1).dL(contactLine()),
        n_boundary.component(0).ds(wettedWall()),
        n_boundary.component(1).ds(wettedWall()),
        inner(n_boundary, configured).dL(contactLine()),
        inner(n_boundary, configured).ds(wettedWall()),
    };
    const std::vector<Real> expected{Real{0.0}, Real{-1.0}, Real{0.0}, -c, Real{1.0}, c};
    const auto values = cut.evaluate(forms);
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_NEAR(values[i].value, expected[i], Real{1.0e-12});
    }
}

TEST(FunctionalFormEvaluator, ReadsTheBoundaryNormalOfACurvedWall)
{
    // The wall nodes on y = 0.02 x^2: each wall face has its own outward
    // normal (dy, -dx) / |(dx, dy)|, which the rules carry; a configured
    // (flat) normal would not.
    const auto bottom = [](Real x) { return Real{0.02} * x * x; };
    PlanarCut cut{bottom};

    const Real c = kInterfaceX;
    const Real x0 = cut.mesh.x(1);   // the contact face [x0, x1] holds x = c
    const Real x1 = cut.mesh.x(2);
    const Real dx = x1 - x0;
    const Real dy = bottom(x1) - bottom(x0);
    const Real length = std::sqrt(dx * dx + dy * dy);
    const Real wall_height_at_contact = bottom(x0) + dy * (c - x0) / dx;

    const auto n_boundary = FormExpr::boundaryNormal();
    const std::vector<FormExpr> forms{
        n_boundary.component(0).dL(contactLine()),
        n_boundary.component(1).dL(contactLine()),
        // int_W n_x ds = the rise of the wetted wall, int_W n_y ds = -(its run).
        n_boundary.component(0).ds(wettedWall()),
        n_boundary.component(1).ds(wettedWall()),
    };
    const std::vector<Real> expected{dy / length, -dx / length, wall_height_at_contact - bottom(Real{0.0}), -c};
    const auto values = cut.evaluate(forms);
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_NEAR(values[i].value, expected[i], Real{1.0e-12});
    }
    EXPECT_GT(std::abs(values[0].value), Real{1.0e-3});   // not the flat normal
}

TEST(FunctionalFormEvaluator, RejectsTheBoundaryNormalAwayFromTheBoundary)
{
    PlanarCut cut;
    const auto n_boundary = FormExpr::boundaryNormal();
    for (const auto& form : {n_boundary.component(0).dI(fixture::kInterfaceMarker), n_boundary.component(0).dx()}) {
        const std::vector<FormExpr> forms{form};
        EXPECT_ANY_THROW((void)cut.evaluate(forms));
    }
}

TEST(FunctionalFormEvaluator, RejectsFormsItCannotEvaluate)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto* context = cut.cut_context.get();
    expectRejected(cut, FormExpr{}, "the form is empty", context);
    expectRejected(cut, u * u, "not a sum of integrals", context);
    expectRejected(cut, FormExpr::constant(2.0) * u.dx(), "not a sum of integrals", context);
    expectRejected(cut, FormExpr::testFunction(cut.space, "v").dx(), "test or trial function", context);
    expectRejected(cut, u.dS(5), "dS (interior facets) is not evaluated", context);
    expectRejected(cut, u.dI(), "need the marker of their rules", context);
    expectRejected(cut, (u * one().dx()).dx(), "an integrand contains an integral", context);
    expectRejected(cut, one().dCutVolume(999, forms::CutVolumeSide::Negative), "has no cut-volume rules", context);
    expectRejected(cut, one().dI(999), "is not an interface, contact-line or active-boundary marker", context);
    expectRejected(cut, one().dI(fixture::kInterfaceMarker), "needs a cut integration context", nullptr);
    // Without a cut measure no cut context is needed.
    const std::vector<FormExpr> forms{one().dx()};
    EXPECT_NEAR(systems::evaluateFunctionalForms(cut.assembler, forms, nullptr, systems::CollectiveCommunicator{})
                    .front()
                    .value,
                kExtent,
                Real{1.0e-12});
}

namespace {

/// The cut measures of the planar cut and integrands of each: one pass of
/// rules per entry.
struct CutPass {
    const char* name;
    fixture::Measure measure;
    int marker;
    svmp::FE::geometry::CutIntegrationSide side;
    std::vector<FormExpr> integrands;
};

[[nodiscard]] std::vector<CutPass> planarCutPasses(const PlanarCut& cut)
{
    const auto u = cut.u();
    const auto x = coordinateX();
    const auto y = coordinateY();
    const auto n = FormExpr::normal().component(0);
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    const std::vector<FormExpr> volume{one(), x, u, u * u, inner(grad(u), grad(u)), Real{9.81} * y,
                                       FormExpr::time() * u + FormExpr::timeStep()};
    return {
        {"negative side", fixture::Measure::CutVolume, fixture::kInterfaceMarker, negative, volume},
        {"positive side", fixture::Measure::CutVolume, fixture::kInterfaceMarker, positive, volume},
        {"interface, one trace", fixture::Measure::Interface, fixture::kInterfaceMarker, negative,
         {one(), u, x * u, FormExpr::constant(0.072), n, inner(grad(u), FormExpr::normal())}},
        {"interface, two traces", fixture::Measure::Interface, fixture::kInterfaceMarker, negative,
         {u.minus() + Real{2.0} * u.plus(), n.minus() - n.plus(), u.minus() * u.plus(),
          inner(grad(u).minus() - grad(u).plus(), FormExpr::normal().minus())}},
        {"interface-boundary intersection", fixture::Measure::Interface, fixture::kContactMarker, negative,
         {one(), x, u * x}},
        {"active boundary subset", fixture::Measure::Interface, fixture::kWettedWallMarker, negative,
         {one(), x, u - FormExpr::constant(0.5)}},
    };
}

void expectSamePoints(const std::vector<fixture::QuadraturePointValue>& alone,
                      const std::vector<fixture::QuadraturePointValue>& together)
{
    ASSERT_EQ(alone.size(), together.size());
    for (std::size_t q = 0; q < alone.size(); ++q) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(alone[q].value), std::bit_cast<std::uint64_t>(together[q].value))
            << "point " << q << ": " << alone[q].value << " vs " << together[q].value;
        EXPECT_EQ(std::bit_cast<std::uint64_t>(alone[q].weight), std::bit_cast<std::uint64_t>(together[q].weight))
            << "point " << q;
    }
}

} // namespace

TEST(FunctionalFormEvaluator, OnePassOfCutRulesGivesEachKernelTheValuesOfItsOwnPass)
{
    PlanarCut cut;
    cut.assembler.setTime(Real{1.5});
    cut.assembler.setTimeStep(Real{0.25});
    for (const auto& pass : planarCutPasses(cut)) {
        SCOPED_TRACE(pass.name);
        const auto together = fixture::recordQuadraturePointsInOnePass(
            cut.assembler, *cut.cut_context, pass.measure, pass.marker, pass.side, pass.integrands);
        ASSERT_TRUE(cut.assembler.getLastResult().success) << cut.assembler.getLastResult().error_message;
        ASSERT_EQ(together.size(), pass.integrands.size());
        for (std::size_t i = 0; i < pass.integrands.size(); ++i) {
            SCOPED_TRACE("integrand " + std::to_string(i));
            const auto alone = fixture::recordQuadraturePoints(cut.assembler, cut.cut_context.get(), pass.measure,
                                                               pass.marker, pass.side, pass.integrands[i]);
            EXPECT_FALSE(alone.empty());
            expectSamePoints(alone, together[i]);
        }
        // Each integrand in a pass with only itself is its one-kernel pass too.
        const auto single = fixture::recordQuadraturePointsInOnePass(
            cut.assembler, *cut.cut_context, pass.measure, pass.marker, pass.side,
            std::span<const FormExpr>(pass.integrands).first(1));
        ASSERT_EQ(single.size(), 1u);
        expectSamePoints(together.front(), single.front());
    }
}

TEST(FunctionalFormEvaluator, OnePassOfCutRulesGivesTheValueOfEachOneKernelEntry)
{
    namespace assembly = svmp::FE::assembly;
    PlanarCut cut;
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    // The totals the assembler returns, with the kernels' own post-processing
    // (a square root for the norm) and compensated sums.
    assembly::L2NormKernel norm;
    assembly::VolumeKernel volume;
    auto u_kernel = fixture::evaluatorKernel(fixture::Measure::CutVolume, fixture::kInterfaceMarker, cut.u());
    auto length = fixture::evaluatorKernel(fixture::Measure::Interface, fixture::kInterfaceMarker, one());
    auto u_trace = fixture::evaluatorKernel(fixture::Measure::Interface, fixture::kInterfaceMarker, cut.u());
    std::array<assembly::FunctionalKernel*, 3> volume_kernels{&norm, &volume, u_kernel.get()};
    std::array<assembly::FunctionalKernel*, 2> interface_kernels{length.get(), u_trace.get()};
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    for (const auto reduction : {assembly::FunctionalReduction::Global, assembly::FunctionalReduction::LocalRaw}) {
        const auto together = cut.assembler.assembleCutVolumeMultiple(volume_kernels, *cut.cut_context,
                                                                      fixture::kInterfaceMarker, negative, reduction);
        ASSERT_TRUE(cut.assembler.getLastResult().success);
        ASSERT_EQ(together.size(), volume_kernels.size());
        for (std::size_t k = 0; k < volume_kernels.size(); ++k) {
            const Real alone = cut.assembler.assembleCutVolumeScalar(*volume_kernels[k], *cut.cut_context,
                                                                     fixture::kInterfaceMarker, negative, reduction);
            EXPECT_EQ(bits(together[k]), bits(alone)) << k;
            EXPECT_EQ(bits(cut.assembler.getLastResult().value), bits(alone)) << k;
            const auto one_kernel = cut.assembler.assembleCutVolumeMultiple(
                std::span(volume_kernels).subspan(k, 1), *cut.cut_context, fixture::kInterfaceMarker, negative,
                reduction);
            ASSERT_EQ(one_kernel.size(), 1u);
            EXPECT_EQ(bits(one_kernel.front()), bits(alone)) << k;
            EXPECT_EQ(bits(cut.assembler.getLastResult().value), bits(alone)) << k;
        }
        const auto traces = cut.assembler.assembleGeneratedInterfaceMultiple(interface_kernels, *cut.cut_context,
                                                                             fixture::kInterfaceMarker, reduction);
        ASSERT_EQ(traces.size(), interface_kernels.size());
        for (std::size_t k = 0; k < interface_kernels.size(); ++k) {
            const Real alone = cut.assembler.assembleGeneratedInterfaceScalar(*interface_kernels[k], *cut.cut_context,
                                                                              fixture::kInterfaceMarker, reduction);
            EXPECT_EQ(bits(traces[k]), bits(alone)) << k;
        }
    }
    EXPECT_NEAR(cut.assembler.assembleCutVolumeMultiple(volume_kernels, *cut.cut_context, fixture::kInterfaceMarker,
                                                        negative)[1],
                kInterfaceX, Real{1.0e-12});
    // No kernel: no value, and nothing fails.
    EXPECT_TRUE(cut.assembler
                    .assembleCutVolumeMultiple(std::span<assembly::FunctionalKernel* const>{}, *cut.cut_context,
                                               fixture::kInterfaceMarker, negative)
                    .empty());
    EXPECT_TRUE(cut.assembler.getLastResult().success);
}

TEST(FunctionalFormEvaluator, OnePassOfCutRulesGivesAKernelOfMovingDomainDataAPassOfItsOwn)
{
    namespace assembly = svmp::FE::assembly;
    // Each kernel writes its name into one log at every rule it integrates.
    class PassLog final : public assembly::FunctionalKernel {
    public:
        PassLog(char name, assembly::RequiredData data, std::string& log) : name_(name), data_(data), log_(log) {}
        [[nodiscard]] assembly::RequiredData getRequiredData() const noexcept override { return data_; }
        [[nodiscard]] Real evaluateCell(const assembly::AssemblyContext&, svmp::FE::LocalIndex) override
        {
            return Real{1.0};
        }
        [[nodiscard]] Real evaluateCellTotal(const assembly::AssemblyContext& ctx) override
        {
            log_.push_back(name_);
            return FunctionalKernel::evaluateCellTotal(ctx);
        }

    private:
        char name_;
        assembly::RequiredData data_;
        std::string& log_;
    };
    PlanarCut cut;
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    std::string log;
    const auto weights = assembly::RequiredData::IntegrationWeights;
    PassLog a('a', weights, log);
    PassLog moving('m', weights | assembly::RequiredData::SurfaceJacobians, log);
    PassLog b('b', weights | assembly::RequiredData::PhysicalPoints, log);
    ASSERT_TRUE(assembly::requiresMovingDomainData(moving.getRequiredData()));
    std::array<assembly::FunctionalKernel*, 3> kernels{&a, &moving, &b};
    const auto values = cut.assembler.assembleCutVolumeMultiple(kernels, *cut.cut_context, fixture::kInterfaceMarker,
                                                                negative);
    ASSERT_TRUE(cut.assembler.getLastResult().success) << cut.assembler.getLastResult().error_message;
    const auto rules = static_cast<std::size_t>(std::count(log.begin(), log.end(), 'a'));
    ASSERT_GT(rules, 0u);
    // a and b share one pass, rule by rule; the moving-domain kernel follows in its own.
    std::string expected;
    for (std::size_t r = 0; r < rules; ++r) expected += "ab";
    expected += std::string(rules, 'm');
    EXPECT_EQ(log, expected);
    ASSERT_EQ(values.size(), 3u);
    for (const auto value : values) {
        EXPECT_NEAR(value, kInterfaceX, Real{1.0e-12});
    }
}

TEST(FunctionalFormEvaluator, OnePassOfCutRulesRefusesWhatItCannotIntegrateTogether)
{
    namespace assembly = svmp::FE::assembly;
    PlanarCut cut;
    const auto u = cut.u();
    auto one_trace = fixture::evaluatorKernel(fixture::Measure::Interface, fixture::kInterfaceMarker, u);
    auto two_traces =
        fixture::evaluatorKernel(fixture::Measure::Interface, fixture::kInterfaceMarker, u.minus() + u.plus());
    ASSERT_FALSE(one_trace->requiresTwoSidedInterfaceFace());
    ASSERT_TRUE(two_traces->requiresTwoSidedInterfaceFace());
    const auto refuses = [&](const std::function<void()>& call, const std::string& reason) {
        try {
            call();
            ADD_FAILURE() << "expected a refusal: " << reason;
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
    };
    std::array<assembly::FunctionalKernel*, 2> mixed{one_trace.get(), two_traces.get()};
    refuses([&] {
        (void)cut.assembler.assembleGeneratedInterfaceMultiple(mixed, *cut.cut_context, fixture::kInterfaceMarker);
    }, "must all read one trace or all read both");
    refuses([&] {
        (void)cut.assembler.assembleCutVolumeMultiple(mixed, *cut.cut_context, fixture::kInterfaceMarker,
                                                      svmp::FE::geometry::CutIntegrationSide::Interface);
    }, "assembleCutVolumeMultiple: the side must be Negative or Positive");
    refuses([&] {
        (void)cut.assembler.assembleGeneratedInterfaceMultiple(mixed, *cut.cut_context, -1);
    }, "assembleGeneratedInterfaceMultiple: the marker must be nonnegative");
    // A kernel without the integrand of the rules: the pass fails, and no value is taken.
    auto cells = fixture::evaluatorKernel(fixture::Measure::CutVolume, fixture::kInterfaceMarker, u);
    std::array<assembly::FunctionalKernel*, 2> faces_and_cells{one_trace.get(), cells.get()};
    const auto values = cut.assembler.assembleGeneratedInterfaceMultiple(faces_and_cells, *cut.cut_context,
                                                                         fixture::kInterfaceMarker);
    EXPECT_FALSE(cut.assembler.getLastResult().success);
    EXPECT_EQ(cut.assembler.getLastResult().error_message, "Kernel does not support boundary face integration");
    EXPECT_EQ(values, (std::vector<Real>{Real{0.0}, Real{0.0}}));
}

TEST(FunctionalFormEvaluator, ARuleBridgeKeepsItsCachesAcrossAssemblersAndGivesTheValuesOfANewOne)
{
    namespace assembly = svmp::FE::assembly;
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    PlanarCut cut;
    const auto integrand = cut.u() * coordinateX();
    // The assembler's own bridge, at its first integral.
    const auto fresh = fixture::recordQuadraturePoints(cut.assembler, cut.cut_context.get(), fixture::Measure::CutVolume,
                                                       fixture::kInterfaceMarker, negative, integrand);
    ASSERT_TRUE(cut.assembler.getLastResult().success) << cut.assembler.getLastResult().error_message;
    ASSERT_FALSE(fresh.empty());

    // A caller's bridge, set on a new assembler each round: the values are
    // the new bridge's, and from the second round on every cut rule is reused.
    assembly::StandardAssembler bridge;
    std::size_t first_misses = 0;
    for (int round = 0; round < 3; ++round) {
        SCOPED_TRACE("round " + std::to_string(round));
        assembly::FunctionalAssembler assembler;
        fixture::configureQuadStripAssembler(assembler, cut.mesh, cut.dof_map, cut.space, cut.u_values);
        assembler.setRuleBridge(&bridge);
        bridge.resetCutVolumeEpochCacheDiagnostics();
        const auto points = fixture::recordQuadraturePoints(assembler, cut.cut_context.get(),
                                                            fixture::Measure::CutVolume, fixture::kInterfaceMarker,
                                                            negative, integrand);
        ASSERT_TRUE(assembler.getLastResult().success) << assembler.getLastResult().error_message;
        expectSamePoints(fresh, points);
        const auto diagnostics = bridge.cutVolumeEpochCacheDiagnostics();
        if (round == 0) {
            first_misses = diagnostics.rule_misses;
            EXPECT_GT(first_misses, 0u);
            EXPECT_EQ(diagnostics.rule_hits, 0u);
        } else {
            EXPECT_EQ(diagnostics.rule_misses, 0u);
            EXPECT_EQ(diagnostics.rule_hits, first_misses);
            EXPECT_EQ(diagnostics.resets, 0u);
        }
    }
}

TEST(FunctionalFormEvaluator, ASystemLendsOneRuleBridgeAtATimeAndKeepsItAcrossEvaluations)
{
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::discreteField(u_field, *space, "u");
    std::vector<Real> u_values;
    ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, mesh->numVertices(), u_field, planeU, u_values));
    sys.setCutIntegrationContext(fixture::quadStripCutContext(*mesh, [](Real x, Real) { return x - kInterfaceX; }));
    const auto negative = svmp::FE::forms::CutVolumeSide::Negative;
    const std::vector<FormExpr> forms{(u * coordinateX()).dCutVolume(fixture::kInterfaceMarker, negative),
                                      u.dI(fixture::kInterfaceMarker), (u * u).dx()};
    systems::SystemStateView state;
    state.u = u_values;
    const systems::CollectiveCommunicator comm{};
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    const auto expect_same = [&](const std::vector<systems::FunctionalFormValue>& a,
                                 const std::vector<systems::FunctionalFormValue>& b) {
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_EQ(bits(a[i].value), bits(b[i].value)) << i;
            EXPECT_EQ(bits(a[i].absolute_mass), bits(b[i].absolute_mass)) << i;
            EXPECT_EQ(a[i].point_count, b[i].point_count) << i;
        }
    };

    const auto first = systems::evaluateFunctionalForms(sys, forms, state, comm);
    EXPECT_NEAR(first[1].value, Real{1.0} + Real{2.0} * kInterfaceX + Real{1.5}, Real{1.0e-12});
    const auto second = systems::evaluateFunctionalForms(sys, forms, state, comm);
    expect_same(first, second);

    // The bridge the evaluations used holds the cut rules, and it is lent once at a time.
    auto lease = sys.lendFunctionalRuleBridge();
    ASSERT_NE(lease, nullptr);
    EXPECT_GT(lease->cutVolumeEpochCacheDiagnostics().entries, 0u);
    EXPECT_EQ(sys.lendFunctionalRuleBridge(), nullptr);
    // Meanwhile an evaluation integrates with a bridge of its own: the same values.
    expect_same(first, systems::evaluateFunctionalForms(sys, forms, state, comm));
    const auto* lent = lease.get();
    auto copy = lease;
    lease.reset();
    EXPECT_EQ(sys.lendFunctionalRuleBridge(), nullptr); // a copy still holds it
    copy.reset();
    auto again = sys.lendFunctionalRuleBridge();
    EXPECT_EQ(again.get(), lent);
    again.reset();

    // What setup built goes, and the bridge with it: the next one has nothing cached.
    sys.invalidateSetup();
    auto renewed = sys.lendFunctionalRuleBridge();
    ASSERT_NE(renewed, nullptr);
    EXPECT_EQ(renewed->cutVolumeEpochCacheDiagnostics().entries, 0u);
}

TEST(FunctionalFormEvaluator, APlainStateTakesTheKeptValueOfEachFormItWasEvaluatedWith)
{
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::discreteField(u_field, *space, "u");
    std::vector<Real> u_values;
    ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, mesh->numVertices(), u_field, planeU, u_values));
    const auto phi = [](Real x, Real) { return x - kInterfaceX; };
    sys.setCutIntegrationContext(fixture::quadStripCutContext(*mesh, phi));
    const auto negative = svmp::FE::forms::CutVolumeSide::Negative;
    const auto cut_volume = (FormExpr::time() * u * coordinateX()).dCutVolume(fixture::kInterfaceMarker, negative);
    const auto interface = u.dI(fixture::kInterfaceMarker);
    const auto cells = (FormExpr::timeStep() * u * u).dx();
    const std::vector<FormExpr> forms{cut_volume, interface, cells};
    const systems::CollectiveCommunicator comm{};
    constexpr Real time = Real{1.5};
    constexpr Real dt = Real{0.25};
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    const auto expect_same = [&](const std::vector<systems::FunctionalFormValue>& a,
                                 const std::vector<systems::FunctionalFormValue>& b) {
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_EQ(bits(a[i].value), bits(b[i].value)) << i;
            EXPECT_EQ(bits(a[i].absolute_mass), bits(b[i].absolute_mass)) << i;
            EXPECT_EQ(a[i].point_count, b[i].point_count) << i;
            ASSERT_EQ(a[i].maximum.has_value(), b[i].maximum.has_value()) << i;
            if (a[i].maximum) {
                EXPECT_EQ(bits(*a[i].maximum), bits(*b[i].maximum)) << i;
            }
        }
    };
    const auto direct = [&](std::span<const FormExpr> some, std::span<const Real> state, Real at, Real step) {
        systems::SystemStateView view;
        view.u = state;
        view.time = at;
        view.dt = step;
        return systems::evaluateFunctionalForms(sys, some, view, comm);
    };
    // Whether an evaluation integrated cut rules: the system's bridge counts its cut-volume rules.
    const auto integrates = [&](const std::function<void()>& evaluate) {
        sys.lendFunctionalRuleBridge()->resetCutVolumeEpochCacheDiagnostics();
        evaluate();
        const auto diagnostics = sys.lendFunctionalRuleBridge()->cutVolumeEpochCacheDiagnostics();
        return diagnostics.rule_hits + diagnostics.rule_misses > 0u;
    };

    // First the values of a plain view, then the same values kept.
    std::vector<systems::FunctionalFormValue> first;
    EXPECT_TRUE(integrates([&] { first = systems::evaluateFunctionalFormsOnState(sys, forms, u_values, time, dt, comm); }));
    expect_same(first, direct(forms, u_values, time, dt));
    EXPECT_EQ(sys.functionalFormValueMemo().keptStates(), 1u);
    EXPECT_FALSE(integrates([&] {
        expect_same(first, systems::evaluateFunctionalFormsOnState(sys, forms, u_values, time, dt, comm));
    }));
    // One form of the set alone, and the set in another order with a new form: the kept ones are taken, the new one
    // evaluated; every value is its value in a direct evaluation.
    EXPECT_FALSE(integrates([&] {
        expect_same({first[0]}, systems::evaluateFunctionalFormsOnState(
                                    sys, std::vector<FormExpr>{cut_volume}, u_values, time, dt, comm));
    }));
    const auto added = (u * coordinateY()).dx();
    const std::vector<FormExpr> more{cells, added, cut_volume};
    expect_same(systems::evaluateFunctionalFormsOnState(sys, more, u_values, time, dt, comm),
                direct(more, u_values, time, dt));

    // Another state, clock, step or cut context content is evaluated again.
    auto changed = u_values;
    changed[1] += Real{0.5};
    std::vector<systems::FunctionalFormValue> other;
    EXPECT_TRUE(integrates([&] { other = systems::evaluateFunctionalFormsOnState(sys, forms, changed, time, dt, comm); }));
    expect_same(other, direct(forms, changed, time, dt));
    EXPECT_NE(bits(other[0].value), bits(first[0].value));
    EXPECT_TRUE(integrates([&] {
        expect_same(direct(forms, u_values, Real{2.0}, dt),
                    systems::evaluateFunctionalFormsOnState(sys, forms, u_values, Real{2.0}, dt, comm));
    }));
    EXPECT_TRUE(integrates([&] {
        expect_same(direct(forms, u_values, time, Real{0.5}),
                    systems::evaluateFunctionalFormsOnState(sys, forms, u_values, time, Real{0.5}, comm));
    }));
    // Signed zeros are different bits: a state that holds -0 where the kept one holds +0 is another state.
    auto zero = u_values;
    zero[0] = Real{0.0};
    auto negative_zero = zero;
    negative_zero[0] = -Real{0.0};
    (void)systems::evaluateFunctionalFormsOnState(sys, forms, zero, time, dt, comm);
    EXPECT_TRUE(integrates([&] { (void)systems::evaluateFunctionalFormsOnState(sys, forms, negative_zero, time, dt, comm); }));
    sys.setCutIntegrationContext(fixture::quadStripCutContext(*mesh, [](Real x, Real) { return x - Real{2.6}; }));
    std::vector<systems::FunctionalFormValue> moved;
    EXPECT_TRUE(integrates([&] { moved = systems::evaluateFunctionalFormsOnState(sys, forms, u_values, time, dt, comm); }));
    expect_same(moved, direct(forms, u_values, time, dt));
    EXPECT_NE(bits(moved[1].value), bits(first[1].value));
    EXPECT_LE(sys.functionalFormValueMemo().keptStates(), 8u);

    // What setup built goes, the kept values with it.
    sys.invalidateSetup();
    EXPECT_EQ(sys.functionalFormValueMemo().keptStates(), 0u);
}

TEST(FunctionalFormEvaluator, APerBoundaryFormIsTheSameExpressionForTheSameDeclarationBoundaryAndDomains)
{
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::discreteField(u_field, *space, "u");
    systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                 .boundary_entry = "wall.{}.",
                                                 .quantity = "contact_u",
                                                 .kind = systems::FunctionalKind::Power,
                                                 .measure = systems::BoundaryFunctionalMeasure::ContactLines,
                                                 .integrand = u,
                                                 .owner = "t"});
    systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.",
                                                 .boundary_entry = "wall.{}.",
                                                 .quantity = "wetted_x",
                                                 .kind = systems::FunctionalKind::Measure,
                                                 .measure = systems::BoundaryFunctionalMeasure::ActiveBoundarySubset,
                                                 .by_boundary = {{fixture::kWallMarker, coordinateX()}},
                                                 .owner = "t"});
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const std::vector<int> walls{fixture::kWallMarker};
    const std::vector<std::string_view> quantities{"contact_u", "wetted_x"};
    const auto build = [&](const svmp::FE::interfaces::LevelSetGeometrySnapshot& snapshot) {
        return svmp::FE::systems::declaredBoundaryFunctionalForms(sys, "t.", snapshot, walls, negative, quantities);
    };
    const auto snapshot = fixture::buildQuadStripSnapshot(*mesh, [](Real x, Real) { return x - kInterfaceX; }, {});
    const auto first = build(*snapshot);
    const auto again = build(*snapshot);
    ASSERT_EQ(first.size(), 2u);
    ASSERT_EQ(again.size(), 2u);
    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].name, again[i].name);
        EXPECT_EQ(first[i].form.node(), again[i].form.node()) << first[i].name;
    }
    // Another snapshot with the same domain markers gives the same expressions; the expression names no rule.
    const auto moved = fixture::buildQuadStripSnapshot(*mesh, [](Real x, Real) { return x - Real{2.6}; }, {});
    const auto other = build(*moved);
    ASSERT_EQ(other.size(), 2u);
    EXPECT_EQ(other[0].form.node(), first[0].form.node());
    EXPECT_EQ(other[1].form.node(), first[1].form.node());
    // Another quantity list builds only what it names, with the same expression.
    const std::vector<std::string_view> one{"wetted_x"};
    const auto subset = svmp::FE::systems::declaredBoundaryFunctionalForms(sys, "t.", *snapshot, walls, negative, one);
    ASSERT_EQ(subset.size(), 1u);
    EXPECT_EQ(subset[0].form.node(), first[1].form.node());
}

TEST(FunctionalFormEvaluator, EachValueIsTheExactSumOfTheTermsOfItsFormEachIntegratedAlone)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto x = coordinateX();
    const auto n = FormExpr::normal().component(0);
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    using M = fixture::Measure;
    struct Term {
        Real sign;
        M measure;
        int marker;
        svmp::FE::geometry::CutIntegrationSide side;
        FormExpr integrand;
    };
    const int interface = fixture::kInterfaceMarker;
    // The cut terms of one measure, marker and side spread over several forms
    // and mixed with dx and ds terms; one and two traces on one marker.
    const std::vector<std::vector<Term>> forms{
        {{1.0, M::CutVolume, interface, negative, x}},
        {{1.0, M::Cell, -1, negative, x - FormExpr::constant(2.0)},
         {-1.0, M::Interface, interface, negative, u},
         {1.0, M::Boundary, fixture::kWallMarker, negative, u * coordinateY() + x},
         {-1.0, M::CutVolume, interface, negative, u}},
        {{1.0, M::CutVolume, interface, positive, inner(grad(u), grad(u))},
         {1.0, M::CutVolume, interface, negative, inner(grad(u), grad(u))}},
        {{1.0, M::Interface, interface, negative, u.minus() + Real{2.0} * u.plus()},
         {-1.0, M::Interface, interface, negative, n}},
        {{1.0, M::Interface, fixture::kContactMarker, negative, u * x},
         {1.0, M::Interface, interface, negative, n.minus() - n.plus()},
         {1.0, M::Interface, fixture::kWettedWallMarker, negative, u - FormExpr::constant(0.5)}},
        {{-1.0, M::Interface, interface, negative, one()},
         {1.0, M::CutVolume, interface, positive, one()}},
    };
    std::vector<FormExpr> measured;
    for (const auto& terms : forms) {
        FormExpr sum{};
        for (const auto& term : terms) {
            const auto integral = fixture::integralOver(term.measure, term.marker, term.side, term.integrand);
            if (!sum.isValid()) {
                sum = term.sign < Real{0.0} ? -integral : integral;
            } else {
                sum = term.sign < Real{0.0} ? sum - integral : sum + integral;
            }
        }
        measured.push_back(sum);
    }
    const auto values = cut.evaluate(measured);
    ASSERT_EQ(values.size(), forms.size());
    for (std::size_t f = 0; f < forms.size(); ++f) {
        SCOPED_TRACE("form " + std::to_string(f));
        systems::ExactAccumulator value;
        systems::ExactAccumulator absolute_mass;
        for (const auto& term : forms[f]) {
            const auto points = fixture::recordQuadraturePoints(cut.assembler, cut.cut_context.get(), term.measure,
                                                                term.marker, term.side, term.integrand);
            EXPECT_FALSE(points.empty());
            for (const auto& point : points) {
                const Real weighted = point.value * point.weight;
                value.add(term.sign < Real{0.0} ? -weighted : weighted);
                absolute_mass.add(std::abs(weighted));
            }
        }
        EXPECT_EQ(std::bit_cast<std::uint64_t>(values[f].value), std::bit_cast<std::uint64_t>(value.value()))
            << values[f].value << " vs " << value.value();
        EXPECT_EQ(std::bit_cast<std::uint64_t>(values[f].absolute_mass),
                  std::bit_cast<std::uint64_t>(absolute_mass.value()));
    }
}

TEST(FunctionalFormEvaluator, CompiledIntegrandsGiveTheInterpretersPointValuesToTheirRoundOff)
{
    PlanarCut cut;
    const auto u = cut.u();
    const auto x = coordinateX();
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    using M = fixture::Measure;
    struct Term {
        M measure;
        int marker;
        svmp::FE::geometry::CutIntegrationSide side;
        FormExpr integrand;
    };
    const int interface = fixture::kInterfaceMarker;
    const std::vector<Term> terms{
        {M::Cell, -1, negative, u * u + x},
        {M::Boundary, fixture::kWallMarker, negative, u * coordinateY() + x},
        {M::CutVolume, interface, negative, inner(grad(u), grad(u))},
        {M::CutVolume, interface, positive, u * x},
        {M::Interface, interface, negative, u - FormExpr::constant(0.5)},
        {M::Interface, fixture::kContactMarker, negative, u * x},
        {M::Interface, fixture::kWettedWallMarker, negative, x},
    };
    for (std::size_t t = 0; t < terms.size(); ++t) {
        SCOPED_TRACE("term " + std::to_string(t));
        const auto& term = terms[t];
        const bool cell = term.measure == M::Cell || term.measure == M::CutVolume;
        // With the JIT on (FE's default options), every integrand here is compiled.
        const forms::SymbolicOptions jit_on;
        const auto kernel = systems::functionalIntegrandKernel(term.integrand, cell, term.marker, nullptr, jit_on);
        EXPECT_EQ(dynamic_cast<const forms::jit::JITFunctionalKernelWrapper*>(kernel.get()) != nullptr,
                  jit_on.jit.enable);
        forms::SymbolicOptions interpreter;
        interpreter.jit.enable = false;
        forms::BoundaryFunctional domain;
        domain.integrand = term.integrand;
        domain.is_domain_functional = true;
        const auto interpreted = fixture::recordQuadraturePoints(
            cut.assembler, cut.cut_context.get(), term.measure, term.marker, term.side, term.integrand,
            cell ? forms::compileBoundaryFunctionalKernel(domain, interpreter)
                 : forms::compileBoundaryFunctionalKernel(term.integrand, term.marker, interpreter));
        const auto compiled = fixture::recordQuadraturePoints(cut.assembler, cut.cut_context.get(), term.measure,
                                                              term.marker, term.side, term.integrand, kernel);
        ASSERT_FALSE(interpreted.empty());
        ASSERT_EQ(compiled.size(), interpreted.size());
        for (std::size_t q = 0; q < compiled.size(); ++q) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(compiled[q].weight), std::bit_cast<std::uint64_t>(interpreted[q].weight));
            EXPECT_NEAR(compiled[q].value, interpreted[q].value,
                        Real{8.0} * std::numeric_limits<Real>::epsilon() *
                            std::max(Real{1.0}, std::abs(interpreted[q].value)))
                << "point " << q;
        }
    }
}

TEST(FunctionalFormEvaluator, ASystemMakesTheKernelOfEachIntegralOnceAcrossEvaluations)
{
    if (!forms::SymbolicOptions{}.jit.enable) {
        GTEST_SKIP() << "FE was built without the JIT";
    }
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::discreteField(u_field, *space, "u");
    // The forms installed with FE's default options: the JIT on.
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", {u_field},
                                      (FormExpr::stateField(u_field, *space, "u") * FormExpr::testFunction(*space, "v")).dx());
    const auto defaults = systems::functionalIntegrandOptions(&sys);
    ASSERT_TRUE(defaults.jit.enable);
    std::vector<Real> u_values;
    ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, mesh->numVertices(), u_field, planeU, u_values));
    sys.setCutIntegrationContext(fixture::quadStripCutContext(*mesh, [](Real x, Real) { return x - kInterfaceX; }));
    const std::vector<FormExpr> forms{
        (Real{0.5} * u * u).dx(),
        u.dI(fixture::kInterfaceMarker),
        (coordinateX() * u).dCutVolume(fixture::kInterfaceMarker, forms::CutVolumeSide::Negative) + one().dx(),
    };

    auto compiler = forms::jit::JITCompiler::getOrCreate(defaults.jit);
    ASSERT_NE(compiler, nullptr);
    const auto lookups = [&] {
        const auto stats = compiler->cacheStats().kernel;
        return stats.hits + stats.misses;
    };
    const auto before = lookups();
    systems::SystemStateView state;
    state.u = u_values;
    const auto first = systems::evaluateFunctionalForms(sys, forms, state, systems::CollectiveCommunicator{});
    const auto made = lookups();
    // One kernel per integral: four.
    EXPECT_EQ(made - before, 4u);
    EXPECT_NEAR(first[0].value, Real{290.0} / Real{3.0}, Real{1.0e-11});

    // Another state, and after the kept values are dropped: the same kernels.
    std::vector<Real> doubled(u_values);
    for (auto& value : doubled) {
        value *= Real{2.0};
    }
    state.u = doubled;
    const auto second = systems::evaluateFunctionalForms(sys, forms, state, systems::CollectiveCommunicator{});
    sys.functionalFormValueMemo().clear();
    const auto third = systems::evaluateFunctionalForms(sys, forms, state, systems::CollectiveCommunicator{});
    EXPECT_EQ(lookups(), made);
    EXPECT_NEAR(second[0].value, Real{4.0} * first[0].value, Real{1.0e-10});
    EXPECT_NEAR(second[1].value, Real{2.0} * first[1].value, Real{1.0e-12});
    for (std::size_t i = 0; i < forms.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(third[i].value), std::bit_cast<std::uint64_t>(second[i].value));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(third[i].absolute_mass),
                  std::bit_cast<std::uint64_t>(second[i].absolute_mass));
    }
}

TEST(FunctionalFormEvaluator, ASystemCompilesItsFunctionalsWithTheJITOptionsOfItsFirstFormulation)
{
    auto mesh = std::make_shared<fixture::QuadStripMeshAccess>(0, 1, kCellCount, kExtent);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    // No formulation, no JIT policy: the interpreter (as on an assembler alone).
    EXPECT_FALSE(systems::functionalIntegrandOptions(&sys).jit.enable);
    EXPECT_FALSE(systems::functionalIntegrandOptions().jit.enable);

    // The forms installed with the JIT off and optimization level 1.
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = false;
    install.compiler_options.jit.optimization_level = 1;
    const auto u = FormExpr::stateField(u_field, *space, "u");
    const auto v = FormExpr::testFunction(*space, "v");
    (void)systems::installFormulation(sys, "op", {u_field}, (u * v).dx(), install);
    const auto options = systems::functionalIntegrandOptions(&sys);
    EXPECT_FALSE(options.jit.enable);
    EXPECT_EQ(options.jit.optimization_level, 1);
    EXPECT_EQ(options.jit.vectorize, install.compiler_options.jit.vectorize);
    // So the evaluator interprets its integrands, and the values are the integrals'.
    EXPECT_EQ(dynamic_cast<const forms::jit::JITFunctionalKernelWrapper*>(
                  systems::functionalIntegrandKernel(one(), /*cell_measure=*/true, -1, nullptr, options).get()),
              nullptr);
    std::vector<Real> u_values;
    ASSERT_NO_FATAL_FAILURE(setUpOnOneRank(sys, *mesh, mesh->numVertices(), u_field, planeU, u_values));
    systems::SystemStateView state;
    state.u = u_values;
    const auto w = FormExpr::discreteField(u_field, *space, "u");
    const std::vector<FormExpr> forms{(Real{0.5} * w * w).dx()};
    const auto values = systems::evaluateFunctionalForms(sys, forms, state, systems::CollectiveCommunicator{});
    ASSERT_EQ(values.size(), 1u);
    EXPECT_NEAR(values[0].value, Real{290.0} / Real{3.0}, Real{1.0e-11});
}
