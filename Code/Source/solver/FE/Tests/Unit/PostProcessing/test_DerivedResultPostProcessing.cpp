/**
 * @file test_DerivedResultPostProcessing.cpp
 * @brief Unit tests for FE derived-result postprocessing infrastructure.
 */

#include <gtest/gtest.h>

#include "Assembly/AssemblyKernel.h"
#include "Assembly/StandardAssembler.h"
#include "Assembly/TimeIntegrationContext.h"
#include "Constitutive/ExpressionLaw.h"
#include "Core/FEException.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/FormExpr.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/Vocabulary.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"
#include "PostProcessing/DerivedResultBuilder.h"
#include "PostProcessing/DerivedResultOutput.h"
#include "PostProcessing/DerivedResultRegistry.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"

#include <cmath>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using svmp::CellFamily;
using svmp::CellShape;
using svmp::EntityKind;
using svmp::FieldScalarType;
using svmp::Mesh;
using svmp::MeshBase;
using svmp::FE::ElementType;
using svmp::FE::FieldId;
using svmp::FE::InvalidArgumentException;
using svmp::FE::NotImplementedException;
using svmp::FE::Real;
using svmp::FE::forms::FormExpr;
using svmp::FE::forms::FormExprNode;
using svmp::FE::forms::FormExprType;
using svmp::FE::post::collectFieldReads;
using svmp::FE::post::collectReferencedFields;
using svmp::FE::post::DerivedResultBuilder;
using svmp::FE::post::FieldReads;
using svmp::FE::post::DerivedResultDefinition;
using svmp::FE::post::DerivedResultOverwritePolicy;
using svmp::FE::post::DerivedResultPolicy;
using svmp::FE::post::DerivedResultRegistry;
using svmp::FE::post::DerivedResultScope;
using svmp::FE::post::componentCount;
using svmp::FE::post::derivedResultFieldData;
using svmp::FE::post::ensureDerivedResultField;
using svmp::FE::post::meshEntityKind;
using svmp::FE::post::validateDerivedResultDefinition;
using svmp::FE::spaces::H1Space;
using svmp::FE::systems::FEQuantityShape;
using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldSpec;
using svmp::FE::systems::SystemStateView;

std::shared_ptr<Mesh> buildSingleQuadMesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> x_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/2, x_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

DerivedResultDefinition constantCellResult(std::string name, double value)
{
    return DerivedResultBuilder(std::move(name))
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::constant(value))
        .build();
}

std::shared_ptr<const H1Space> quadH1Space()
{
    return std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
}

void setVertexValue(FESystem& system,
                    FieldId field,
                    svmp::FE::GlobalIndex vertex,
                    Real value,
                    std::vector<Real>& u)
{
    const auto* entity_map = system.fieldDofHandler(field).getEntityDofMap();
    ASSERT_NE(entity_map, nullptr);
    const auto vdofs = entity_map->getVertexDofs(vertex);
    ASSERT_FALSE(vdofs.empty());
    const auto dof = vdofs[0] + system.fieldDofOffset(field);
    ASSERT_GE(dof, 0);
    ASSERT_LT(static_cast<std::size_t>(dof), u.size());
    u[static_cast<std::size_t>(dof)] = value;
}

/// A StateField node that names no field id.
class UnidentifiedStateFieldNode final : public FormExprNode {
public:
    [[nodiscard]] FormExprType type() const noexcept override { return FormExprType::StateField; }
    [[nodiscard]] std::string toString() const override { return "unidentified"; }
    [[nodiscard]] bool hasTest() const noexcept override { return false; }
    [[nodiscard]] bool hasTrial() const noexcept override { return false; }
};

/// Whether children() and childrenShared() of every node under @p node name
/// the same children in the same order.
void expectChildListsAgree(const FormExprNode& node, std::set<FormExprType>& types)
{
    types.insert(node.type());
    const auto raw = node.children();
    const auto shared = node.childrenShared();
    ASSERT_EQ(raw.size(), shared.size()) << node.toString();
    for (std::size_t i = 0; i < raw.size(); ++i) {
        EXPECT_EQ(raw[i], shared[i].get()) << node.toString() << " child " << i;
        if (shared[i]) {
            expectChildListsAgree(*shared[i], types);
        }
    }
}

} // namespace

TEST(DerivedResultBuilder, RequiresNameShapeAndExpression)
{
    EXPECT_THROW(DerivedResultBuilder("")
                     .shape(FEQuantityShape::scalar())
                     .expression(FormExpr::constant(1.0))
                     .build(),
                 InvalidArgumentException);

    EXPECT_THROW(DerivedResultBuilder("missing_shape")
                     .expression(FormExpr::constant(1.0))
                     .build(),
                 InvalidArgumentException);

    EXPECT_THROW(DerivedResultBuilder("missing_expression")
                     .shape(FEQuantityShape::scalar())
                     .build(),
                 InvalidArgumentException);

    auto def = constantCellResult("constant", 2.0);
    EXPECT_EQ(def.name, "constant");
    EXPECT_EQ(def.scope, DerivedResultScope::Cell);
    EXPECT_EQ(def.policy, DerivedResultPolicy::CellAverage);
    EXPECT_EQ(componentCount(def.shape), 1u);
    EXPECT_TRUE(def.expression.isValid());
    EXPECT_TRUE(def.enabled);
}

TEST(DerivedResultRegistry, RejectsDuplicatesAndPreservesOrder)
{
    DerivedResultRegistry registry;
    const auto first = registry.registerDefinition(constantCellResult("first", 1.0));
    const auto second = registry.registerDefinition(constantCellResult("second", 2.0));

    EXPECT_TRUE(first.valid());
    EXPECT_TRUE(second.valid());
    EXPECT_TRUE(registry.contains("first"));
    EXPECT_TRUE(registry.contains("second"));
    EXPECT_EQ(registry.get(first).name, "first");
    EXPECT_EQ(registry.get("second").name, "second");
    ASSERT_EQ(registry.all().size(), 2u);
    EXPECT_EQ(registry.all()[0].name, "first");
    EXPECT_EQ(registry.all()[1].name, "second");

    EXPECT_THROW(registry.registerDefinition(constantCellResult("first", 3.0)),
                 InvalidArgumentException);
}

TEST(DerivedResultValidation, RejectsInvalidDefinitions)
{
    auto space = quadH1Space();
    const auto field = static_cast<FieldId>(7);

    auto invalid_name = constantCellResult("bad name", 1.0);
    EXPECT_THROW(validateDerivedResultDefinition(invalid_name), InvalidArgumentException);

    DerivedResultDefinition invalid_expr;
    invalid_expr.name = "invalid_expr";
    invalid_expr.shape = FEQuantityShape::scalar();
    EXPECT_THROW(validateDerivedResultDefinition(invalid_expr), InvalidArgumentException);

    auto test_fn = DerivedResultBuilder("test_fn")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::testFunction(*space, "v"))
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(test_fn), InvalidArgumentException);

    auto trial_fn = DerivedResultBuilder("trial_fn")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::trialFunction(*space, "u"))
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(trial_fn), InvalidArgumentException);

    auto integral = DerivedResultBuilder("integral")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::constant(1.0).dx())
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(integral), InvalidArgumentException);

    auto auxiliary = DerivedResultBuilder("auxiliary")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::auxiliaryInput("unsupported_runtime_value"))
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(auxiliary), InvalidArgumentException);

    auto boundary_face = DerivedResultBuilder("boundary_face")
        .scope(DerivedResultScope::BoundaryFace)
        .policy(DerivedResultPolicy::FaceAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::constant(1.0))
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(boundary_face), InvalidArgumentException);

    auto incompatible = DerivedResultBuilder("incompatible")
        .scope(DerivedResultScope::Vertex)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::constant(1.0))
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(incompatible), InvalidArgumentException);

    const auto pressure = FormExpr::stateField(field, *space, "p");
    auto raw_vertex_gradient = DerivedResultBuilder("raw_vertex_gradient")
        .scope(DerivedResultScope::Vertex)
        .policy(DerivedResultPolicy::PointValue)
        .shape(FEQuantityShape::vector(2))
        .expression(svmp::FE::forms::grad(pressure))
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(raw_vertex_gradient), InvalidArgumentException);
}

TEST(DerivedResultValidation, AllowsFutureScopesButEvaluatorCanRejectThem)
{
    DerivedResultRegistry registry;
    auto face_result = DerivedResultBuilder("face_average")
        .scope(DerivedResultScope::Face)
        .policy(DerivedResultPolicy::FaceAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::constant(1.0))
        .build();

    EXPECT_NO_THROW(registry.registerDefinition(std::move(face_result)));
    ASSERT_EQ(registry.all().size(), 1u);
    EXPECT_EQ(registry.all()[0].scope, DerivedResultScope::Face);
}

TEST(FieldReadQuery, ReportsFieldIdsInFirstOccurrenceOrderAndTheReadsThatNameNoId)
{
    auto space = quadH1Space();
    const auto a = FormExpr::stateField(FieldId{7}, *space, "a");
    const auto b = FormExpr::discreteField(FieldId{3}, *space, "b");
    const auto form = (a * b + a + FormExpr::previousSolution(1) * b).dx();

    const auto reads = collectFieldReads(*form.node());
    EXPECT_EQ(reads.fields, (std::vector<FieldId>{7, 3}));
    EXPECT_TRUE(reads.previous_solution);
    EXPECT_FALSE(reads.unidentified_field);
    EXPECT_TRUE(reads.any());
    // The id list leaves the previous-solution read out.
    EXPECT_EQ(collectReferencedFields(form), reads.fields);

    // A read of the previous solution alone is a read, with no field id.
    const auto previous = FormExpr::constant(2.0) * FormExpr::previousSolution(2);
    const auto previous_reads = collectFieldReads(*previous.node());
    EXPECT_TRUE(previous_reads.fields.empty());
    EXPECT_TRUE(previous_reads.previous_solution);
    EXPECT_FALSE(previous_reads.unidentified_field);
    EXPECT_TRUE(previous_reads.any());
    EXPECT_TRUE(collectReferencedFields(previous).empty());

    // Test and trial functions, constants, time and coordinates are no reads.
    const auto none = FormExpr::testFunction(*space, "v") * FormExpr::trialFunction(*space, "u") +
                      FormExpr::constant(1.0) + FormExpr::time() * FormExpr::coordinate().component(0);
    const auto no_reads = collectFieldReads(*none.node());
    EXPECT_TRUE(no_reads.fields.empty());
    EXPECT_FALSE(no_reads.previous_solution);
    EXPECT_FALSE(no_reads.unidentified_field);
    EXPECT_FALSE(no_reads.any());
}

TEST(FieldReadQuery, AFieldNodeWithoutAnIdIsReportedAndOnlyTheIdListRefusesIt)
{
    auto space = quadH1Space();
    const FormExpr unidentified(std::make_shared<UnidentifiedStateFieldNode>());
    const auto form = FormExpr::constant(2.0) * unidentified + FormExpr::stateField(FieldId{4}, *space, "c");

    FieldReads reads;
    ASSERT_NO_THROW(reads = collectFieldReads(*form.node()));
    EXPECT_TRUE(reads.unidentified_field);
    EXPECT_EQ(reads.fields, (std::vector<FieldId>{4}));
    EXPECT_FALSE(reads.previous_solution);
    EXPECT_TRUE(reads.any());
    EXPECT_TRUE(collectFieldReads(*unidentified.node()).any());

    try {
        (void)collectReferencedFields(form);
        ADD_FAILURE() << "an unidentified field node was listed";
    } catch (const InvalidArgumentException& error) {
        EXPECT_NE(std::string(error.what()).find("Derived result expression contains a field node without FieldId"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_THROW((void)collectReferencedFields(FormExpr{}), InvalidArgumentException);

    auto definition = DerivedResultBuilder("unidentified")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::scalar())
        .expression(form)
        .build();
    EXPECT_THROW(validateDerivedResultDefinition(definition), InvalidArgumentException);
}

TEST(FieldReadQuery, ChildrenAndSharedChildrenAgreeOnEveryNodeClassThatHasChildren)
{
    // One form for each node class of FormExpr.cpp that overrides children()
    // and childrenShared(), each holding its own field: the walk through
    // children() must find the field, and both lists must agree at every node.
    using Kind = svmp::FE::forms::Value<Real>::Kind;
    using svmp::FE::forms::GeometryConfiguration;
    auto space = quadH1Space();
    const auto field = [&](int id) { return FormExpr::stateField(static_cast<FieldId>(id), *space, "f"); };
    const auto c = FormExpr::constant(0.5);
    const auto matrix = [&](int id) { return FormExpr::asTensor({{field(id), c}, {c, field(id)}}); };
    const auto scale = svmp::FE::forms::law("test::field_read_scale", Kind::Scalar, Kind::Scalar,
                                            [](const FormExpr& x, int) { return 2.0 * x; });
    const std::vector<std::pair<FormExprType, FormExpr>> forms{
        {FormExprType::BoundaryFunctionalSymbol, FormExpr::boundaryIntegral(field(1), 3, "q")},
        {FormExprType::Pullback,
         FormExpr::pullback(field(2), GeometryConfiguration::Current, GeometryConfiguration::Reference)},
        {FormExprType::Gradient, field(3).grad()},
        {FormExprType::SmoothMin, field(4).smoothMin(c, c)},
        {FormExprType::SmoothMax, c.smoothMax(field(5), c)},
        {FormExprType::SymmetricEigenvectorDirectionalDerivative,
         FormExpr::symmetricEigenvectorDirectionalDerivative(matrix(6), matrix(6), 0)},
        {FormExprType::HistoryWeightedSum, FormExpr::historyWeightedSum({c, field(7)})},
        {FormExprType::HistoryConvolution, FormExpr::historyConvolution({field(8)})},
        {FormExprType::SymmetricEigenvalueDirectionalDerivative,
         FormExpr::symmetricEigenvalueDirectionalDerivative(matrix(9), matrix(9), 1)},
        {FormExprType::SymmetricEigenvalueDirectionalDerivativeWrtA,
         FormExpr::symmetricEigenvalueDirectionalDerivativeWrtA(c, c, matrix(10), 0)},
        {FormExprType::Add, c + field(11)},
        {FormExprType::MatrixPowerDirectionalDerivative,
         FormExpr::matrixPowDirectionalDerivative(c, c, field(12))},
        {FormExprType::Conditional, c.lt(field(13)).conditional(c, c)},
        {FormExprType::AsVector, FormExpr::asVector({c, field(14)})},
        {FormExprType::AsTensor, matrix(15)},
        {FormExprType::Constitutive, scale(field(16))},
    };
    ASSERT_EQ(forms.size(), 16u);
    FormExpr every = c;
    for (std::size_t i = 0; i < forms.size(); ++i) {
        const auto& [type, form] = forms[i];
        SCOPED_TRACE(form.toString());
        ASSERT_TRUE(form.isValid());
        EXPECT_EQ(form.node()->type(), type);
        std::set<FormExprType> types;
        expectChildListsAgree(*form.node(), types);
        EXPECT_EQ(collectFieldReads(*form.node()).fields, (std::vector<FieldId>{static_cast<FieldId>(i + 1)}));
        every = every + form;
    }
    std::set<FormExprType> types;
    expectChildListsAgree(*every.node(), types);
    for (const auto& [type, form] : forms) {
        EXPECT_EQ(types.count(type), 1u) << form.toString();
    }
    const auto reads = collectFieldReads(*every.node());
    ASSERT_EQ(reads.fields.size(), forms.size());
    for (std::size_t i = 0; i < forms.size(); ++i) {
        EXPECT_EQ(reads.fields[i], static_cast<FieldId>(i + 1));
    }
}

TEST(DerivedResultTypes, MapsDirectMeshFieldScopes)
{
    ASSERT_TRUE(meshEntityKind(DerivedResultScope::Vertex).has_value());
    EXPECT_EQ(*meshEntityKind(DerivedResultScope::Vertex), EntityKind::Vertex);
    ASSERT_TRUE(meshEntityKind(DerivedResultScope::Cell).has_value());
    EXPECT_EQ(*meshEntityKind(DerivedResultScope::Cell), EntityKind::Volume);
    EXPECT_FALSE(meshEntityKind(DerivedResultScope::QuadraturePoint).has_value());
}

TEST(DerivedResultOutput, CreatesAndValidatesMeshFields)
{
    auto mesh = buildSingleQuadMesh();
    auto& local_mesh = mesh->local_mesh();

    const auto vertex_handle = ensureDerivedResultField(local_mesh,
                                                        EntityKind::Vertex,
                                                        "derived_vertex",
                                                        2,
                                                        DerivedResultOverwritePolicy::Reject);
    EXPECT_TRUE(local_mesh.has_field(EntityKind::Vertex, "derived_vertex"));
    EXPECT_EQ(local_mesh.field_type(vertex_handle), FieldScalarType::Float64);
    EXPECT_EQ(local_mesh.field_components(vertex_handle), 2u);
    EXPECT_EQ(local_mesh.field_entity_count(vertex_handle), local_mesh.n_vertices());

    auto vertex_data = derivedResultFieldData(local_mesh, vertex_handle, 2);
    ASSERT_EQ(vertex_data.size(), local_mesh.n_vertices() * 2u);
    for (const double value : vertex_data) {
        EXPECT_EQ(value, 0.0);
    }

    const auto cell_handle = ensureDerivedResultField(local_mesh,
                                                      EntityKind::Volume,
                                                      "derived_cell",
                                                      1,
                                                      DerivedResultOverwritePolicy::Reject);
    EXPECT_EQ(local_mesh.field_components(cell_handle), 1u);
    EXPECT_EQ(local_mesh.field_entity_count(cell_handle), local_mesh.n_cells());
}

TEST(DerivedResultOutput, HandlesIncompatibleExistingFields)
{
    auto mesh = buildSingleQuadMesh();
    auto& local_mesh = mesh->local_mesh();
    (void)local_mesh.attach_field(EntityKind::Vertex,
                                  "existing",
                                  FieldScalarType::Float64,
                                  1);

    EXPECT_THROW(ensureDerivedResultField(local_mesh,
                                          EntityKind::Vertex,
                                          "existing",
                                          2,
                                          DerivedResultOverwritePolicy::Reject),
                 InvalidArgumentException);
    EXPECT_THROW(ensureDerivedResultField(local_mesh,
                                          EntityKind::Vertex,
                                          "existing",
                                          2,
                                          DerivedResultOverwritePolicy::ReplaceCompatible),
                 InvalidArgumentException);

    const auto replacement = ensureDerivedResultField(local_mesh,
                                                      EntityKind::Vertex,
                                                      "existing",
                                                      2,
                                                      DerivedResultOverwritePolicy::ReplaceAny);
    EXPECT_EQ(local_mesh.field_components(replacement), 2u);
}

TEST(FESystemDerivedResults, RegistersDefinitionsThroughSystem)
{
    auto mesh = buildSingleQuadMesh();
    FESystem system(mesh);

    const auto handle = system.addDerivedResult(constantCellResult("system_constant", 5.0));
    EXPECT_TRUE(handle.valid());
    ASSERT_EQ(system.derivedResults().size(), 1u);
    EXPECT_EQ(system.derivedResults()[0].name, "system_constant");

    EXPECT_THROW(system.addDerivedResult(constantCellResult("system_constant", 6.0)),
                 InvalidArgumentException);
}

TEST(FESystemDerivedResults, NoRegisteredResultsIsNoOp)
{
    auto mesh = buildSingleQuadMesh();
    FESystem system(mesh);
    SystemStateView state;

    EXPECT_NO_THROW(system.appendDerivedResultFields(mesh->local_mesh(), state));
    EXPECT_FALSE(mesh->local_mesh().has_field(EntityKind::Volume, "anything"));
}

TEST(FESystemDerivedResults, EvaluatesCellConstantExpression)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    system.addDerivedResult(constantCellResult("cell_constant", 2.5));
    SystemStateView state;
    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    state.u = std::span<const Real>(u.data(), u.size());

    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, "cell_constant");
    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    ASSERT_EQ(mesh->local_mesh().field_entity_count(handle), 1u);
    EXPECT_NEAR(data[0], 2.5, 1e-12);
}

// The expression evaluator (cell centroid) evaluates acos: on the unit quad the centroid's
// x is 0.5, so acos(x - 0.25) is acos(0.25).
TEST(FESystemDerivedResults, EvaluatesTheInverseCosineOfACellCentroidExpression)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto x0 = svmp::FE::forms::component(FormExpr::coordinate(), 0);
    system.addDerivedResult(DerivedResultBuilder("centroid_acos")
                                .scope(DerivedResultScope::Cell)
                                .policy(DerivedResultPolicy::CellCentroid)
                                .shape(FEQuantityShape::scalar())
                                .expression(svmp::FE::forms::acos(x0 - FormExpr::constant(0.25)))
                                .build());

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, "centroid_acos");
    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    EXPECT_DOUBLE_EQ(data[0], std::acos(0.25));
}

// deltat_eff() is 1/|a0| of the stencil in both evaluation paths, the
// expression evaluator (cell centroid) and the assembly kernels (cell
// average); the stage offset SystemStateView::effective_dt (alpha_f dt in a
// generalized-alpha stage view) is a different quantity.
TEST(FESystemDerivedResults, EffectiveTimeStepIsOneOverA0OfTheStencil)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();
    for (const auto& [name, policy] : {std::pair{"effective_step_centroid", DerivedResultPolicy::CellCentroid},
                                       std::pair{"effective_step_average", DerivedResultPolicy::CellAverage}}) {
        system.addDerivedResult(DerivedResultBuilder(name)
                                    .scope(DerivedResultScope::Cell)
                                    .policy(policy)
                                    .shape(FEQuantityShape::scalar())
                                    .expression(svmp::FE::forms::deltat_eff())
                                    .build());
    }

    svmp::FE::assembly::TimeIntegrationContext time_ctx;
    svmp::FE::assembly::TimeDerivativeStencil dt1;
    dt1.order = 1;
    dt1.a = {18.75, -18.75, 0.0};   // first-order generalized-alpha, rho_inf = 0.5, dt = 0.1
    time_ctx.dt1 = dt1;
    SystemStateView state;
    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    state.u = std::span<const Real>(u.data(), u.size());
    state.dt = 0.1;
    state.effective_dt = 0.1 * 2.0 / 3.0;
    state.time_integration = &time_ctx;

    system.appendDerivedResultFields(mesh->local_mesh(), state);
    for (const char* name : {"effective_step_centroid", "effective_step_average"}) {
        SCOPED_TRACE(name);
        const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, name);
        const auto* data = mesh->local_mesh().field_data_as<double>(handle);
        ASSERT_NE(data, nullptr);
        EXPECT_NEAR(data[0], 1.0 / 18.75, 1e-15);
    }
}

TEST(FESystemDerivedResults, EvaluatesCellCentroidVectorExpression)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    auto vector_result = DerivedResultBuilder("centroid_vector")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellCentroid)
        .shape(FEQuantityShape::vector(2))
        .expression(FormExpr::asVector({FormExpr::constant(1.25), FormExpr::constant(-3.5)}))
        .build();
    system.addDerivedResult(std::move(vector_result));

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, "centroid_vector");
    EXPECT_EQ(mesh->local_mesh().field_components(handle), 2u);
    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    EXPECT_NEAR(data[0], 1.25, 1e-12);
    EXPECT_NEAR(data[1], -3.5, 1e-12);
}

TEST(FESystemDerivedResults, EvaluatesDarcyStyleGradientExpression)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto p = FormExpr::stateField(pressure, *space, "Pressure");
    auto darcy_flux = DerivedResultBuilder("Darcy_flux")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::vector(2))
        .expression(-2.0 * svmp::FE::forms::grad(p))
        .build();
    system.addDerivedResult(std::move(darcy_flux));

    // p(x,y) = 2x + 3y on the unit quad, so -2 grad(p) = (-4, -6).
    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setVertexValue(system, pressure, 0, 0.0, u);
    setVertexValue(system, pressure, 1, 2.0, u);
    setVertexValue(system, pressure, 2, 5.0, u);
    setVertexValue(system, pressure, 3, 3.0, u);

    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, "Darcy_flux");
    EXPECT_EQ(mesh->local_mesh().field_components(handle), 2u);
    EXPECT_EQ(mesh->local_mesh().field_entity_count(handle), 1u);

    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    EXPECT_NEAR(data[0], -4.0, 1e-12);
    EXPECT_NEAR(data[1], -6.0, 1e-12);
}

TEST(FESystemDerivedResults, SteadyCellAverageDoesNotGatherUnusedHistory)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto p = FormExpr::stateField(pressure, *space, "Pressure");
    auto darcy_flux = DerivedResultBuilder("Steady_flux")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::vector(2))
        .expression(-2.0 * svmp::FE::forms::grad(p))
        .build();
    system.addDerivedResult(std::move(darcy_flux));

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setVertexValue(system, pressure, 0, 0.0, u);
    setVertexValue(system, pressure, 1, 2.0, u);
    setVertexValue(system, pressure, 2, 5.0, u);
    setVertexValue(system, pressure, 3, 3.0, u);

    const Real truncated_history_value = 0.0;
    std::span<const Real> truncated_history(&truncated_history_value, 1u);
    std::vector<std::span<const Real>> history{truncated_history};

    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    state.u_history = std::span<const std::span<const Real>>(history.data(), history.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, "Steady_flux");
    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    EXPECT_NEAR(data[0], -4.0, 1e-12);
    EXPECT_NEAR(data[1], -6.0, 1e-12);
}

#if SVMP_FE_ENABLE_LLVM_JIT
TEST(FESystemDerivedResults, CellAverageDerivedExpressionUsesJitCompiler)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto p = FormExpr::stateField(pressure, *space, "Pressure");
    auto darcy_flux = DerivedResultBuilder("Jit_flux")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::vector(2))
        .expression(-2.0 * svmp::FE::forms::grad(p))
        .build();
    system.addDerivedResult(std::move(darcy_flux));

    svmp::FE::forms::JITOptions jit_options;
    jit_options.enable = true;
    auto compiler = svmp::FE::forms::jit::JITCompiler::getOrCreate(jit_options);
    ASSERT_NE(compiler, nullptr);
    compiler->resetCacheStats();

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setVertexValue(system, pressure, 0, 0.0, u);
    setVertexValue(system, pressure, 1, 2.0, u);
    setVertexValue(system, pressure, 2, 5.0, u);
    setVertexValue(system, pressure, 3, 3.0, u);

    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto stats = compiler->cacheStats();
    EXPECT_GT(stats.kernel.hits + stats.kernel.misses, 0u);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Volume, "Jit_flux");
    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    EXPECT_NEAR(data[0], -4.0, 1e-12);
    EXPECT_NEAR(data[1], -6.0, 1e-12);
}
#endif

TEST(FESystemDerivedResults, ReusesCellAverageExpressionForPatchAverageOutput)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto p = FormExpr::stateField(pressure, *space, "Pressure");
    const auto flux_expr = -2.0 * svmp::FE::forms::grad(p);
    auto cell_flux = DerivedResultBuilder("Cached_flux_cell")
        .scope(DerivedResultScope::Cell)
        .policy(DerivedResultPolicy::CellAverage)
        .shape(FEQuantityShape::vector(2))
        .expression(flux_expr)
        .build();
    auto vertex_flux = DerivedResultBuilder("Cached_flux_vertex")
        .scope(DerivedResultScope::Vertex)
        .policy(DerivedResultPolicy::PatchAverage)
        .shape(FEQuantityShape::vector(2))
        .expression(flux_expr)
        .build();
    system.addDerivedResult(std::move(cell_flux));
    system.addDerivedResult(std::move(vertex_flux));

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setVertexValue(system, pressure, 0, 0.0, u);
    setVertexValue(system, pressure, 1, 2.0, u);
    setVertexValue(system, pressure, 2, 5.0, u);
    setVertexValue(system, pressure, 3, 3.0, u);

    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto cell_handle = mesh->local_mesh().field_handle(EntityKind::Volume, "Cached_flux_cell");
    const auto* cell_data = mesh->local_mesh().field_data_as<double>(cell_handle);
    ASSERT_NE(cell_data, nullptr);
    EXPECT_NEAR(cell_data[0], -4.0, 1e-12);
    EXPECT_NEAR(cell_data[1], -6.0, 1e-12);

    const auto vertex_handle = mesh->local_mesh().field_handle(EntityKind::Vertex, "Cached_flux_vertex");
    const auto* vertex_data = mesh->local_mesh().field_data_as<double>(vertex_handle);
    ASSERT_NE(vertex_data, nullptr);
    for (int vertex = 0; vertex < 4; ++vertex) {
        EXPECT_NEAR(vertex_data[static_cast<std::size_t>(vertex) * 2u], -4.0, 1e-12);
        EXPECT_NEAR(vertex_data[static_cast<std::size_t>(vertex) * 2u + 1u], -6.0, 1e-12);
    }
}

TEST(FESystemDerivedResults, EvaluatesPatchAverageRecoveredGradient)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto p = FormExpr::stateField(pressure, *space, "Pressure");
    auto recovered_gradient = DerivedResultBuilder("Recovered_grad_p")
        .scope(DerivedResultScope::Vertex)
        .policy(DerivedResultPolicy::PatchAverage)
        .shape(FEQuantityShape::vector(2))
        .expression(svmp::FE::forms::grad(p))
        .build();
    system.addDerivedResult(std::move(recovered_gradient));

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setVertexValue(system, pressure, 0, 0.0, u);
    setVertexValue(system, pressure, 1, 2.0, u);
    setVertexValue(system, pressure, 2, 5.0, u);
    setVertexValue(system, pressure, 3, 3.0, u);

    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Vertex, "Recovered_grad_p");
    EXPECT_EQ(mesh->local_mesh().field_components(handle), 2u);
    EXPECT_EQ(mesh->local_mesh().field_entity_count(handle), 4u);

    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    for (std::size_t v = 0; v < 4; ++v) {
        EXPECT_NEAR(data[2 * v], 2.0, 1e-12);
        EXPECT_NEAR(data[2 * v + 1], 3.0, 1e-12);
    }
}

TEST(FESystemDerivedResults, EvaluatesVertexPointValueExpression)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    const auto p = FormExpr::stateField(pressure, *space, "Pressure");
    auto pressure_copy = DerivedResultBuilder("Pressure_copy")
        .scope(DerivedResultScope::Vertex)
        .policy(DerivedResultPolicy::PointValue)
        .shape(FEQuantityShape::scalar())
        .expression(p)
        .build();
    system.addDerivedResult(std::move(pressure_copy));

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setVertexValue(system, pressure, 0, 1.0, u);
    setVertexValue(system, pressure, 1, 2.0, u);
    setVertexValue(system, pressure, 2, 4.0, u);
    setVertexValue(system, pressure, 3, 8.0, u);

    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());
    system.appendDerivedResultFields(mesh->local_mesh(), state);

    const auto handle = mesh->local_mesh().field_handle(EntityKind::Vertex, "Pressure_copy");
    EXPECT_EQ(mesh->local_mesh().field_components(handle), 1u);
    EXPECT_EQ(mesh->local_mesh().field_entity_count(handle), 4u);

    const auto* data = mesh->local_mesh().field_data_as<double>(handle);
    ASSERT_NE(data, nullptr);
    EXPECT_NEAR(data[0], 1.0, 1e-12);
    EXPECT_NEAR(data[1], 2.0, 1e-12);
    EXPECT_NEAR(data[2], 4.0, 1e-12);
    EXPECT_NEAR(data[3], 8.0, 1e-12);
}

TEST(FESystemDerivedResults, UnsupportedScopeFailsClearlyDuringEvaluation)
{
    auto mesh = buildSingleQuadMesh();
    auto space = quadH1Space();
    FESystem system(mesh);
    const auto pressure = system.addField(FieldSpec{.name = "Pressure", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCellKernel("mass", pressure, std::make_shared<svmp::FE::assembly::MassKernel>(1.0));
    system.setup();

    auto face_result = DerivedResultBuilder("face_average")
        .scope(DerivedResultScope::Face)
        .policy(DerivedResultPolicy::FaceAverage)
        .shape(FEQuantityShape::scalar())
        .expression(FormExpr::constant(1.0))
        .build();
    system.addDerivedResult(std::move(face_result));

    std::vector<Real> u(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    SystemStateView state;
    state.u = std::span<const Real>(u.data(), u.size());

    EXPECT_THROW(system.appendDerivedResultFields(mesh->local_mesh(), state),
                 NotImplementedException);
}
