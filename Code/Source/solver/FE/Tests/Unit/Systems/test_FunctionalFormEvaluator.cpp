/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/CutIntegrationContext.h"
#include "Assembly/FunctionalAssembler.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/FormExpr.h"
#include "Forms/IntegrationDomain.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "Tests/Unit/Systems/FunctionalFormEvaluatorFixtures.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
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

TEST(FunctionalFormEvaluator, ThreadedCellEvaluationPreservesTheExactValueAndAbsoluteMass)
{
    constexpr GlobalIndex cells = 256;
    fixture::QuadStripMeshAccess mesh(0, 1, cells, static_cast<Real>(cells));
    const auto dofs = fixture::quadStripDofMap(mesh);
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Quad4, 1);
    const auto u = fixture::nodalValues(mesh, [](Real x, Real) { return 2.0 * x - cells; });
    svmp::FE::assembly::FunctionalAssembler assembler;
    fixture::configureQuadStripAssembler(assembler, mesh, dofs, space, u);
    const std::vector<FormExpr> integrals{one().dx(), FormExpr::discreteField(fixture::kField, space, "u").dx()};
    const auto evaluate = [&](int workers) {
        auto options = assembler.getOptions();
        options.num_threads = workers;
        options.deterministic = true;
        assembler.setOptions(options);
        return systems::evaluateFunctionalForms(assembler, integrals, nullptr, systems::CollectiveCommunicator{});
    };
    const auto serial = evaluate(1);
    ASSERT_EQ(serial.size(), 2u);
    EXPECT_NEAR(serial[0].value, cells, 1e-11);
    EXPECT_NEAR(serial[1].value, 0.0, 1e-10);
    EXPECT_NEAR(serial[1].absolute_mass, cells * cells / 2.0, 1e-9);
    for (int workers : {2, 4, 4}) {
        const auto parallel = evaluate(workers);
        ASSERT_EQ(parallel.size(), serial.size());
        for (std::size_t i = 0; i < serial.size(); ++i) {
            EXPECT_EQ(parallel[i].value, serial[i].value);
            EXPECT_EQ(parallel[i].absolute_mass, serial[i].absolute_mass);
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
    systems::declareWallFunctionalForm(sys, {.prefix = "t.",
                                             .quantity = "contact_u",
                                             .kind = systems::FunctionalKind::Power,
                                             .measure = systems::WallMeasure::ContactLines,
                                             .integrand = u,
                                             .owner = "t"});
    systems::declareWallFunctionalForm(sys, {.prefix = "t.",
                                             .quantity = "wetted_x",
                                             .kind = systems::FunctionalKind::Measure,
                                             .measure = systems::WallMeasure::ActiveBoundarySubset,
                                             .by_wall = {{fixture::kWallMarker, coordinateX()}},
                                             .owner = "t"});
    const auto rejects = [&](systems::WallFunctionalFormDeclaration declaration, const std::string& reason) {
        try {
            systems::declareWallFunctionalForm(sys, std::move(declaration));
            ADD_FAILURE() << "expected a rejection: " << reason;
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
    };
    rejects({.prefix = "t.", .quantity = "measured", .integrand = one().dx(), .owner = "t"}, "has a measure");
    rejects({.prefix = "t.", .quantity = "contact_u", .integrand = u, .owner = "t"}, "already declared");
    rejects({.prefix = "t.", .quantity = "none", .owner = "t"}, "no integrand");
    ASSERT_EQ(systems::wallFunctionalForms(sys).size(), 2u);

    svmp::FE::dofs::MeshTopologyInfo topology;
    topology.n_cells = kCellCount;
    topology.n_vertices = mesh->numVertices();
    topology.dim = 2;
    using Offset = decltype(topology.cell2vertex_offsets)::value_type;
    using Vertex = decltype(topology.cell2vertex_data)::value_type;
    using Gid = decltype(topology.vertex_gids)::value_type;
    for (GlobalIndex cell = 0; cell < kCellCount; ++cell) {
        std::vector<GlobalIndex> nodes;
        mesh->getCellNodes(cell, nodes);
        topology.cell2vertex_offsets.push_back(static_cast<Offset>(topology.cell2vertex_data.size()));
        for (const auto node : nodes) {
            topology.cell2vertex_data.push_back(static_cast<Vertex>(node));
        }
        topology.cell_gids.push_back(static_cast<Gid>(mesh->getCellGlobalId(cell)));
        topology.cell_owner_ranks.push_back(0);
    }
    topology.cell2vertex_offsets.push_back(static_cast<Offset>(topology.cell2vertex_data.size()));
    for (GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        topology.vertex_gids.push_back(static_cast<Gid>(vertex));
    }
    systems::SetupInputs inputs;
    inputs.topology_override = topology;
    sys.setup({}, inputs);

    // u = 1 + 2x + 3y at the vertex DOFs.
    std::vector<Real> u_values(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), Real{0.0});
    const auto* vertex_dofs = sys.fieldDofHandler(u_field).getEntityDofMap();
    ASSERT_NE(vertex_dofs, nullptr);
    for (GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto p = mesh->getNodeCoordinates(vertex);
        for (const auto dof : vertex_dofs->getVertexDofs(vertex)) {
            u_values[static_cast<std::size_t>(sys.fieldDofOffset(u_field) + dof)] =
                Real{1.0} + Real{2.0} * p[0] + Real{3.0} * p[1];
        }
    }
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
    const auto declared_walls = svmp::FE::systems::declaredWallFunctionalForms(
        sys, "t.", *snapshots.front(), walls, svmp::FE::geometry::CutIntegrationSide::Negative, quantities);
    ASSERT_EQ(declared_walls.size(), 2u);
    EXPECT_EQ(declared_walls[0].name, "t.wall." + std::to_string(fixture::kWallMarker) + ".contact_u");
    EXPECT_EQ(declared_walls[1].name, "t.wall." + std::to_string(fixture::kWallMarker) + ".wetted_x");
    EXPECT_EQ(declared_walls[1].wall, fixture::kWallMarker);
    const std::vector<FormExpr> wall_forms{declared_walls[0].form, declared_walls[1].form};
    const auto wall_values = systems::evaluateFunctionalForms(sys, wall_forms, state, systems::CollectiveCommunicator{});
    EXPECT_NEAR(wall_values[0].value, Real{1.0} + Real{2.0} * kInterfaceX, Real{1.0e-12});   // u(c, 0)
    EXPECT_NEAR(wall_values[1].value, Real{0.5} * kInterfaceX * kInterfaceX, Real{1.0e-12});
    // Another wall has no domain in the snapshot: no form.
    const std::vector<int> other_wall{fixture::kWallMarker + 1000};
    EXPECT_TRUE(svmp::FE::systems::declaredWallFunctionalForms(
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
    systems::declareWallFunctionalForm(sys, {.prefix = "t.",
                                             .quantity = "points",
                                             .kind = systems::FunctionalKind::Measure,
                                             .measure = systems::WallMeasure::ContactLines,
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
