/**
 * @file test_FormsInstaller.cpp
 * @brief Unit tests for Systems FormsInstaller helpers
 */

#include <gtest/gtest.h>

#include <cstdlib>

#include "Systems/FESystem.h"
#include "Systems/DiagnosticRegistry.h"
#include "Systems/FormulationBuilder.h"
#include "Systems/FieldBinding.h"
#include "Systems/ALEBinding.h"
#include "Systems/FunctionalForms.h"
#include "PostProcessing/ScalarHistory.h"
#include "Systems/SystemManifest.h"
#include "Systems/BoundaryConditionManager.h"
#include "Systems/FormsInstallerDetail.h"
#include "Systems/TimeIntegrator.h"
#include "Auxiliary/AuxiliaryModelBuilder.h"
#include "Auxiliary/AuxiliaryModelDSL.h"
#include "Auxiliary/AuxiliaryBindings.h"
#include "Auxiliary/AuxiliaryInputRegistry.h"
#include "Auxiliary/AuxiliaryOperatorBuilder.h"
#include "Constitutive/ExpressionLaw.h"
#include "Auxiliary/AuxiliaryStateManager.h"

#include "Assembly/GlobalSystemView.h"
#include "Assembly/StandardAssembler.h"
#include "Assembly/CutIntegrationContext.h"

#include "Dofs/EntityDofMap.h"
#include "Elements/Element.h"

#include "Geometry/CutQuadrature.h"

#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/IntegrationDomain.h"
#include "Forms/InterfaceConditions.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/JIT/LLVMGen.h"
#include "Forms/JIT/LLVMJITBuildInfo.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/StandardBCs.h"
#include "Forms/Vocabulary.h"

#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/ContactLineGeometryCertificate.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Interfaces/LevelSetInterfaceDomain.h"

#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"
#include "Quadrature/QuadratureFactory.h"

#include "Spaces/H1Space.h"
#include "Spaces/HCurlSpace.h"
#include "Spaces/L2Space.h"
#include "Spaces/ProductSpace.h"
#include "Spaces/SpaceFactory.h"

#include "Systems/AuxiliaryQuadratureLayout.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/Forms/JITTestHelpers.h"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using svmp::FE::ElementType;
using svmp::FE::FieldId;
using svmp::FE::GlobalIndex;
using svmp::FE::INVALID_FIELD_ID;
using svmp::FE::Real;

namespace {

svmp::FE::dofs::MeshTopologyInfo singleTetraTopology()
{
    svmp::FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 4;
    topo.dim = 3;
    topo.cell2vertex_offsets = {0, 4};
    topo.cell2vertex_data = {0, 1, 2, 3};
    topo.vertex_gids = {0, 1, 2, 3};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};
    return topo;
}

svmp::FE::interfaces::LevelSetInterfaceDomain
makeFormsInstallerReferencePlaneInterfaceDomain(int marker, bool with_volume_regions = true)
{
    namespace geometry = svmp::FE::geometry;
    namespace interfaces = svmp::FE::interfaces;

    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(
        FieldId{1},
        /*layout_revision=*/0u,
        /*value_revision=*/1u);
    request.interface_marker = marker;
    request.quadrature_order = 0;
    request.interface_quadrature_order = 0;
    request.volume_quadrature_order = 0;

    interfaces::LevelSetInterfaceDomain domain(request);
    interfaces::CutInterfaceFragment fragment;
    fragment.interface_marker = marker;
    fragment.parent_cell = 0;
    fragment.local_fragment_index = 0;
    fragment.stable_id = 1;
    fragment.kind = interfaces::CutInterfaceFragmentKind::Polygon;
    fragment.measure = std::sqrt(Real{3.0}) / Real{8.0};
    fragment.normal = {{
        Real{1.0} / std::sqrt(Real{3.0}),
        Real{1.0} / std::sqrt(Real{3.0}),
        Real{1.0} / std::sqrt(Real{3.0}),
    }};
    interfaces::CutInterfaceQuadraturePoint qp;
    qp.point = {{Real{1.0} / Real{6.0},
                 Real{1.0} / Real{6.0},
                 Real{1.0} / Real{6.0}}};
    qp.parent_coordinate = qp.point;
    qp.normal = fragment.normal;
    qp.weight = fragment.measure;
    fragment.quadrature_points.push_back(qp);
    const auto interface_normal = fragment.normal;
    domain.addFragment(std::move(fragment));
    if (!with_volume_regions) {
        return domain;
    }

    interfaces::CutInterfaceVolumeRegion negative_region;
    negative_region.interface_marker = marker;
    negative_region.parent_cell = 0;
    negative_region.local_region_index = 0;
    negative_region.stable_id = 2;
    negative_region.side = geometry::CutIntegrationSide::Negative;
    negative_region.measure = Real{0.05};
    negative_region.parent_measure = Real{1.0} / Real{6.0};
    negative_region.volume_fraction =
        negative_region.measure / negative_region.parent_measure;
    negative_region.centroid = {{Real{0.1}, Real{0.1}, Real{0.1}}};
    negative_region.normal = interface_normal;
    domain.addVolumeRegion(std::move(negative_region));

    interfaces::CutInterfaceVolumeRegion positive_region;
    positive_region.interface_marker = marker;
    positive_region.parent_cell = 0;
    positive_region.local_region_index = 1;
    positive_region.stable_id = 3;
    positive_region.side = geometry::CutIntegrationSide::Positive;
    positive_region.measure = Real{0.10};
    positive_region.parent_measure = Real{1.0} / Real{6.0};
    positive_region.volume_fraction =
        positive_region.measure / positive_region.parent_measure;
    positive_region.centroid = {{Real{0.3}, Real{0.1}, Real{0.1}}};
    positive_region.normal = interface_normal;
    domain.addVolumeRegion(std::move(positive_region));

    return domain;
}

/// The matrix of the bilinear form @p form_of(u, v, marker), u and v P1 on the
/// single tetrahedron, installed as one kernel and assembled on the generated
/// reference plane x + y + z = 1/2 of makeFormsInstallerReferencePlaneInterfaceDomain.
template <class FormOf>
std::array<std::array<Real, 4>, 4> generatedReferencePlaneMatrix(int marker, const FormOf& form_of)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    const auto u = svmp::FE::forms::TrialFunction(*space, "u");
    const auto v = svmp::FE::forms::TestFunction(*space, "v");
    const std::array<FieldId, 1> fields = {u_field};
    const auto kernels =
        svmp::FE::systems::installMixedBilinear(sys, "op", fields, fields, form_of(u, v, marker));
    EXPECT_EQ(kernels.size(), 1u);
    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    cut_context->addGeneratedInterfaceDomain(makeFormsInstallerReferencePlaneInterfaceDomain(marker));
    sys.setCutIntegrationContext(cut_context);
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    std::vector<Real> U(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), Real{0.0});
    svmp::FE::systems::SystemStateView state;
    state.u = U;
    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    svmp::FE::assembly::DenseMatrixView out(sys.dofHandler().getNumDofs());
    out.zero();
    const auto result = sys.assemble(req, state, &out, nullptr);
    EXPECT_TRUE(result.success) << result.error_message;
    std::array<std::array<Real, 4>, 4> A{};
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            A[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = out.getMatrixEntry(i, j);
        }
    }
    return A;
}

Real entrySum(const std::array<std::array<Real, 4>, 4>& A)
{
    Real total = 0.0;
    for (const auto& row : A) {
        for (const auto entry : row) {
            total += entry;
        }
    }
    return total;
}

std::shared_ptr<const svmp::FE::interfaces::LevelSetGeometrySnapshot>
makeFormsInstallerFullNegativeSnapshot(
    const svmp::FE::assembly::IMeshAccess& mesh,
    int marker,
    FieldId source_field)
{
    namespace geometry = svmp::FE::geometry;
    namespace interfaces = svmp::FE::interfaces;

    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(
        source_field,
        /*layout_revision=*/0u,
        /*value_revision=*/1u);
    request.interface_marker = marker;
    request.quadrature_order = 1;
    request.interface_quadrature_order = 1;
    request.volume_quadrature_order = 1;
    request.implicit_geometry_mode = "LinearCorner";
    request.implicit_quadrature_backend = "LinearCorner";
    request.implicit_fallback_status = "None";

    interfaces::LevelSetInterfaceDomain domain(request);
    interfaces::CutInterfaceVolumeRegion region;
    region.interface_marker = marker;
    region.parent_cell = 0;
    region.local_region_index = 0;
    region.stable_id = 1;
    region.side = geometry::CutIntegrationSide::Negative;
    region.centroid = {{Real{0.25}, Real{0.25}, Real{0.25}}};
    region.parent_measure = Real{1.0} / Real{6.0};
    region.measure = region.parent_measure;
    region.volume_fraction = Real{1.0};
    region.full_cell_equivalent = true;
    domain.addVolumeRegion(std::move(region));

    interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.require_complete_exterior_boundary_partition = false;
    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [](GlobalIndex,
                      const std::array<Real, 3>&,
                      const geometry::CutQuadratureProvenance&) {
        return Real{-1.0};
    };
    return interfaces::buildLevelSetGeometrySnapshot(
        std::move(domain),
        {},
        {},
        mesh,
        policy,
        std::move(scalar),
        "forms-installer-full-negative");
}

bool exprContainsType(const svmp::FE::forms::FormExprNode& node,
                      svmp::FE::forms::FormExprType type)
{
    if (node.type() == type) {
        return true;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && exprContainsType(*child, type)) {
            return true;
        }
    }
    return false;
}

svmp::FE::forms::FormExprNode::SpaceSignature spaceSignatureFor(
    const svmp::FE::spaces::FunctionSpace& space)
{
    svmp::FE::forms::FormExprNode::SpaceSignature sig;
    sig.space_type = space.space_type();
    sig.field_type = space.field_type();
    sig.continuity = space.continuity();
    sig.value_dimension = space.value_dimension();
    sig.topological_dimension = space.topological_dimension();
    sig.polynomial_order = space.polynomial_order();
    sig.element_type = space.element_type();
    return sig;
}

std::optional<std::uint32_t> firstAuxiliaryOutputRefIndex(
    const svmp::FE::forms::FormExprNode& node)
{
    if (node.type() == svmp::FE::forms::FormExprType::AuxiliaryOutputRef) {
        return node.slotIndex();
    }
    for (const auto& child : node.childrenShared()) {
        if (!child) {
            continue;
        }
        if (const auto found = firstAuxiliaryOutputRefIndex(*child)) {
            return found;
        }
    }
    return std::nullopt;
}

const svmp::FE::analysis::FormTerminalMetadata* findBridgeTerminal(
    const std::vector<svmp::FE::analysis::FormTerminalMetadata>& terminals,
    svmp::FE::analysis::FormTerminalKind kind,
    FieldId field_id = INVALID_FIELD_ID)
{
    const auto it = std::find_if(
        terminals.begin(),
        terminals.end(),
        [kind, field_id](const auto& terminal) {
            return terminal.kind == kind &&
                   (field_id == INVALID_FIELD_ID ||
                    terminal.field_id == field_id);
        });
    return it == terminals.end() ? nullptr : &*it;
}

std::shared_ptr<svmp::FE::systems::AuxiliaryStateModel> makeScalarOutputModel(
    const std::string& name)
{
    return svmp::FE::systems::AuxiliaryModelBuilder(name)
        .state("x")
        .ode("x", svmp::FE::forms::FormExpr::constant(0.0))
        .output("P_out", svmp::FE::systems::modelState("x"))
        .build();
}

class QuadratureOverrideElement final : public svmp::FE::elements::Element {
public:
    QuadratureOverrideElement(
        std::shared_ptr<const svmp::FE::elements::Element> prototype,
        std::shared_ptr<const svmp::FE::quadrature::QuadratureRule> quadrature)
        : prototype_(std::move(prototype))
        , quadrature_(std::move(quadrature))
    {
    }

    [[nodiscard]] svmp::FE::elements::ElementInfo info() const noexcept override
    {
        return prototype_->info();
    }

    [[nodiscard]] int dimension() const noexcept override
    {
        return prototype_->dimension();
    }

    [[nodiscard]] std::size_t num_dofs() const noexcept override
    {
        return prototype_->num_dofs();
    }

    [[nodiscard]] std::size_t num_nodes() const noexcept override
    {
        return prototype_->num_nodes();
    }

    [[nodiscard]] const svmp::FE::basis::BasisFunction& basis() const noexcept override
    {
        return prototype_->basis();
    }

    [[nodiscard]] std::shared_ptr<const svmp::FE::basis::BasisFunction> basis_ptr() const noexcept override
    {
        return prototype_->basis_ptr();
    }

    [[nodiscard]] std::shared_ptr<const svmp::FE::quadrature::QuadratureRule> quadrature() const noexcept override
    {
        return quadrature_;
    }

private:
    std::shared_ptr<const svmp::FE::elements::Element> prototype_{};
    std::shared_ptr<const svmp::FE::quadrature::QuadratureRule> quadrature_{};
};

class VariableQuadratureTetraSpace final : public svmp::FE::spaces::FunctionSpace {
public:
    VariableQuadratureTetraSpace()
        : base_(std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/2))
        , default_element_(base_->element_ptr())
        , reduced_element_(std::make_shared<QuadratureOverrideElement>(
              default_element_,
              svmp::FE::quadrature::QuadratureFactory::create(ElementType::Tetra4, /*order=*/1)))
    {
    }

    [[nodiscard]] svmp::FE::spaces::SpaceType space_type() const noexcept override
    {
        return base_->space_type();
    }
    [[nodiscard]] svmp::FE::FieldType field_type() const noexcept override
    {
        return base_->field_type();
    }
    [[nodiscard]] svmp::FE::Continuity continuity() const noexcept override
    {
        return base_->continuity();
    }
    [[nodiscard]] int value_dimension() const noexcept override { return base_->value_dimension(); }
    [[nodiscard]] int topological_dimension() const noexcept override
    {
        return base_->topological_dimension();
    }
    [[nodiscard]] int polynomial_order() const noexcept override
    {
        return base_->polynomial_order();
    }
    [[nodiscard]] ElementType element_type() const noexcept override
    {
        return base_->element_type();
    }
    [[nodiscard]] const svmp::FE::elements::Element& element() const noexcept override
    {
        return *default_element_;
    }
    [[nodiscard]] const svmp::FE::elements::Element& getElement(
        ElementType /*cell_type*/,
        GlobalIndex cell_id) const noexcept override
    {
        return (cell_id == 1) ? *reduced_element_ : *default_element_;
    }
    [[nodiscard]] std::shared_ptr<const svmp::FE::elements::Element> element_ptr() const noexcept override
    {
        return default_element_;
    }

private:
    std::shared_ptr<svmp::FE::spaces::H1Space> base_{};
    std::shared_ptr<const svmp::FE::elements::Element> default_element_{};
    std::shared_ptr<const svmp::FE::elements::Element> reduced_element_{};
};

class TwoCellTetraMeshAccess final : public svmp::FE::assembly::IMeshAccess {
public:
    TwoCellTetraMeshAccess()
    {
        nodes_ = {
            {0.0, 0.0, 0.0},  // 0
            {1.0, 0.0, 0.0},  // 1
            {0.0, 1.0, 0.0},  // 2
            {0.0, 0.0, 1.0},  // 3
            {1.0, 1.0, 1.0},  // 4
        };
        cells_ = {
            {0, 1, 2, 3},
            {1, 2, 3, 4},
        };
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 1; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override
    {
        return ElementType::Tetra4;
    }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(cell.begin(), cell.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        coords.resize(4);
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell[i]));
        }
    }

    [[nodiscard]] svmp::FE::LocalIndex getLocalFaceIndex(
        GlobalIndex /*face_id*/,
        GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return 0; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(
        GlobalIndex /*face_id*/) const override
    {
        return {0, 1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
        callback(1);
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override
    {
        callback(/*face_id=*/0, /*cell_minus=*/0, /*cell_plus=*/1);
    }

private:
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

class TwoCellOwnedSubsetTetraMeshAccess final : public svmp::FE::assembly::IMeshAccess {
public:
    TwoCellOwnedSubsetTetraMeshAccess()
    {
        nodes_ = {
            {0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {0.0, 0.0, 1.0},
            {1.0, 1.0, 1.0},
        };
        cells_ = {
            {0, 1, 2, 3},
            {1, 2, 3, 4},
        };
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 1; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override
    {
        return cell_id == 0;
    }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override
    {
        return ElementType::Tetra4;
    }

    [[nodiscard]] int getCellDomainId(GlobalIndex cell_id) const override
    {
        return static_cast<int>(cell_id);
    }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(cell.begin(), cell.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        coords.resize(4);
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell[i]));
        }
    }

    [[nodiscard]] svmp::FE::LocalIndex getLocalFaceIndex(
        GlobalIndex /*face_id*/,
        GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return 0; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(
        GlobalIndex /*face_id*/) const override
    {
        return {0, 1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
        callback(1);
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override
    {
        callback(/*face_id=*/0, /*cell_minus=*/0, /*cell_plus=*/1);
    }

private:
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

svmp::FE::dofs::MeshTopologyInfo twoCellTetraTopology()
{
    svmp::FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 2;
    topo.n_vertices = 5;
    topo.dim = 3;
    topo.cell2vertex_offsets = {0, 4, 8};
    topo.cell2vertex_data = {0, 1, 2, 3, 1, 2, 3, 4};
    topo.vertex_gids = {0, 1, 2, 3, 4};
    topo.cell_gids = {0, 1};
    topo.cell_owner_ranks = {0, 0};
    return topo;
}

svmp::FE::assembly::DenseMatrixView assembleBilinear(
    const svmp::FE::forms::FormExpr& form,
    const svmp::FE::spaces::FunctionSpace& test_space,
    const svmp::FE::spaces::FunctionSpace& trial_space,
    const svmp::FE::assembly::IMeshAccess& mesh)
{
    svmp::FE::forms::FormCompiler compiler;
    auto ir = compiler.compileBilinear(form);
    svmp::FE::forms::FormKernel kernel(std::move(ir));

    auto dof_map = svmp::FE::forms::test::createSingleTetraDofMap();
    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    svmp::FE::assembly::DenseMatrixView mat(4);
    mat.zero();
    (void)assembler.assembleMatrix(mesh, test_space, trial_space, kernel, mat);
    return mat;
}

svmp::FE::assembly::DenseVectorView assembleLinear(
    const svmp::FE::forms::FormExpr& form,
    const svmp::FE::spaces::FunctionSpace& test_space,
    const svmp::FE::assembly::IMeshAccess& mesh)
{
    svmp::FE::forms::FormCompiler compiler;
    auto ir = compiler.compileLinear(form);
    svmp::FE::forms::FormKernel kernel(std::move(ir));

    auto dof_map = svmp::FE::forms::test::createSingleTetraDofMap();
    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    svmp::FE::assembly::DenseVectorView vec(4);
    vec.zero();
    (void)assembler.assembleVector(mesh, test_space, kernel, vec);
    return vec;
}

const svmp::FE::forms::NonlinearFormKernel* unwrapNonlinearKernel(
    const std::shared_ptr<svmp::FE::assembly::AssemblyKernel>& kernel)
{
    if (!kernel) {
        return nullptr;
    }
    if (const auto* jit = dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(kernel.get())) {
        return dynamic_cast<const svmp::FE::forms::NonlinearFormKernel*>(&jit->fallbackKernel());
    }
    return dynamic_cast<const svmp::FE::forms::NonlinearFormKernel*>(kernel.get());
}

struct MovingMeshAssemblySnapshot {
    std::vector<Real> matrix;
    std::vector<Real> vector;
    GlobalIndex n_dofs{0};
    std::string kernel_name;
};

MovingMeshAssemblySnapshot assembleMovingMeshResidualWithPath(
    svmp::FE::forms::GeometryTangentPath path,
    bool enable_jit)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto vector_space = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, /*components=*/3);

    svmp::FE::systems::FESystem sys(mesh);
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);
    sys.addOperator("mesh");

    const auto u =
        svmp::FE::forms::FormExpr::trialFunction(*vector_space, "mesh_displacement");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*vector_space, "v");
    const auto residual =
        (inner(svmp::FE::forms::currentCoordinate(), v) +
         svmp::FE::forms::currentMeasure() * inner(u, v) +
         trace(svmp::FE::forms::currentJacobian()) * v.component(0)).dx();

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::MeshMotionUnknowns;
    opts.compiler_options.geometry_sensitivity.mesh_motion_field = displacement;
    opts.compiler_options.geometry_tangent_path = path;
    opts.compiler_options.use_symbolic_tangent =
        path != svmp::FE::forms::GeometryTangentPath::ADReference;
    opts.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    opts.compiler_options.jit.enable = enable_jit;

    const auto installed = svmp::FE::systems::installResidualForm(
        sys, "mesh", displacement, displacement, residual, opts);
    EXPECT_NE(installed, nullptr);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    EXPECT_EQ(n_dofs, 12);

    std::vector<Real> solution(static_cast<std::size_t>(n_dofs), 0.0);
    for (std::size_t i = 0; i < solution.size(); ++i) {
        const Real sign = (i % 2u == 0u) ? Real(1.0) : Real(-1.0);
        solution[i] = sign * (Real(0.025) + Real(0.003) * static_cast<Real>(i));
    }

    svmp::FE::systems::SystemStateView state;
    state.u = solution;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "mesh";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(n_dofs);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    EXPECT_TRUE(result.success);

    MovingMeshAssemblySnapshot snapshot;
    snapshot.n_dofs = n_dofs;
    snapshot.kernel_name = installed ? installed->name() : std::string{};
    snapshot.matrix.resize(static_cast<std::size_t>(n_dofs * n_dofs), 0.0);
    snapshot.vector.resize(static_cast<std::size_t>(n_dofs), 0.0);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        snapshot.vector[static_cast<std::size_t>(i)] = out.getVectorEntry(i);
        for (GlobalIndex j = 0; j < n_dofs; ++j) {
            snapshot.matrix[static_cast<std::size_t>(i * n_dofs + j)] =
                out.getMatrixEntry(i, j);
        }
    }
    return snapshot;
}

std::shared_ptr<svmp::FE::assembly::CutIntegrationContext>
makeGeneratedExteriorContext(FieldId source_field,
                             int physical_marker,
                             int active_marker,
                             svmp::FE::Real isovalue =
                                 svmp::FE::Real{0.0})
{
    namespace geometry = svmp::FE::geometry;
    namespace interfaces = svmp::FE::interfaces;

    interfaces::GeneratedActiveBoundaryRequest request;
    request.source =
        interfaces::LevelSetInterfaceSource::fromField(
            source_field,
            /*layout_revision=*/1u,
            /*value_revision=*/1u);
    request.generated_domain_id =
        "forms-installer-generated-exterior";
    request.isovalue = isovalue;
    request.interface_marker = 901;
    request.boundary_marker = physical_marker;
    request.active_boundary_marker = active_marker;
    request.side =
        geometry::CutIntegrationSide::Negative;
    request.quadrature_order = 1;
    request.source_value_revision = 1u;

    interfaces::GeneratedActiveBoundaryDomain domain(
        std::move(request));
    auto context = std::make_shared<
        svmp::FE::assembly::CutIntegrationContext>();
    context->addGeneratedActiveBoundaryDomain(
        domain);
    return context;
}

} // namespace

TEST(FormsInstaller,
     GeneratedExteriorSelectorSetupAllowsPendingContextAndRuntimeRetries)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;

    constexpr int physical_marker = 5;
    constexpr int active_marker = 51;
    auto mesh = std::make_shared<
        forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
        physical_marker);
    auto space = std::make_shared<
        svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, 1);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{
            .name = "u",
            .space = space,
            .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(
        *space, "v");
    const auto measure =
        forms::ExteriorBoundaryMeasure::
            generatedActiveSubset(
                physical_marker,
                active_marker);
    (void)systems::installFormulation(
        sys,
        "op",
        {u_field},
        (u * v).dExteriorBoundary(measure));

    const auto policies =
        sys.exteriorBoundaryMeasurePolicies();
    ASSERT_EQ(policies.size(), 1u);
    EXPECT_EQ(
        policies.front().intent,
        systems::ExteriorBoundaryMeasureIntent::
            GeneratedActiveSubset);
    EXPECT_EQ(
        policies.front().physical_boundary_marker,
        physical_marker);
    EXPECT_EQ(
        policies.front()
            .generated_active_boundary_marker,
        active_marker);

    systems::SetupInputs inputs;
    inputs.topology_override =
        singleTetraTopology();
    EXPECT_NO_THROW(sys.setup({}, inputs));
    EXPECT_TRUE(sys.isSetup());

    const auto n_dofs =
        sys.dofHandler().getNumDofs();
    std::vector<svmp::FE::Real> solution(
        static_cast<std::size_t>(n_dofs),
        svmp::FE::Real{0.0});
    systems::SystemStateView state;
    state.u = solution;
    systems::AssemblyRequest request;
    request.op = "op";
    request.want_matrix = true;
    request.want_vector = true;
    svmp::FE::assembly::DenseSystemView out(n_dofs);

    EXPECT_THROW(
        (void)sys.assemble(
            request, state, &out, &out),
        systems::InvalidStateException);

    sys.setCutIntegrationContext(
        makeGeneratedExteriorContext(
            u_field,
            physical_marker,
            active_marker));
    EXPECT_NO_THROW(
        (void)sys.assemble(
            request, state, &out, &out));
}

TEST(FormsInstaller,
     GeneratedExteriorSelectorRejectsWrongOwnerContextAtomically)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;

    constexpr int physical_marker = 5;
    constexpr int active_marker = 51;
    auto mesh = std::make_shared<
        forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
        physical_marker);
    auto space = std::make_shared<
        svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, 1);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{
            .name = "u",
            .space = space,
            .components = 1});
    sys.addOperator("op");
    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(
        *space, "v");
    (void)systems::installFormulation(
        sys,
        "op",
        {u_field},
        (u * v).dExteriorBoundary(
            forms::ExteriorBoundaryMeasure::
                generatedActiveSubset(
                    physical_marker,
                    active_marker)));

    int callback_count = 0;
    bool reject_next_candidate = false;
    std::shared_ptr<
        svmp::FE::assembly::CutIntegrationContext>
        candidate_to_mutate;
    const svmp::FE::assembly::
        CutIntegrationContext*
        last_callback_context = nullptr;
    sys.addCutIntegrationContextUpdateCallback(
        systems::CutIntegrationContextUpdateCallback{
            .name =
                "forms-installer-context-atomicity",
            .callback =
                [&](const svmp::FE::assembly::
                        CutIntegrationContext*
                            candidate) {
                    ++callback_count;
                    last_callback_context =
                        candidate;
                    if (candidate_to_mutate &&
                        candidate ==
                            candidate_to_mutate.get()) {
                        candidate_to_mutate->clear();
                    }
                    if (reject_next_candidate) {
                        reject_next_candidate =
                            false;
                        throw std::runtime_error(
                            "candidate rejected");
                    }
                },
        });
    auto accepted =
        makeGeneratedExteriorContext(
            u_field,
            physical_marker,
            active_marker);
    sys.setCutIntegrationContext(accepted);
    ASSERT_EQ(callback_count, 1);
    EXPECT_EQ(
        last_callback_context,
        accepted.get());
    const auto revision_before_rejection =
        sys.constraintLayoutRevision();
    const int callbacks_before_rejection =
        callback_count;

    EXPECT_THROW(
        sys.setCutIntegrationContext(
            makeGeneratedExteriorContext(
                u_field,
                physical_marker + 1,
                active_marker)),
        svmp::FE::InvalidArgumentException);
    EXPECT_EQ(
        sys.cutIntegrationContext(),
        accepted.get());
    EXPECT_EQ(
        sys.constraintLayoutRevision(),
        revision_before_rejection);
    EXPECT_EQ(
        callback_count,
        callbacks_before_rejection);

    EXPECT_THROW(
        sys.setCutIntegrationContext(
            makeGeneratedExteriorContext(
                u_field,
                physical_marker,
                active_marker,
                svmp::FE::Real{1.0e-7})),
        svmp::FE::InvalidArgumentException);
    EXPECT_EQ(
        sys.cutIntegrationContext(),
        accepted.get());
    EXPECT_EQ(
        sys.constraintLayoutRevision(),
        revision_before_rejection);
    EXPECT_EQ(
        callback_count,
        callbacks_before_rejection);

    auto callback_rejected =
        makeGeneratedExteriorContext(
            u_field,
            physical_marker,
            active_marker);
    reject_next_candidate = true;
    EXPECT_THROW(
        sys.setCutIntegrationContext(
            callback_rejected),
        std::runtime_error);
    EXPECT_EQ(
        sys.cutIntegrationContext(),
        accepted.get());
    EXPECT_EQ(
        sys.constraintLayoutRevision(),
        revision_before_rejection);
    EXPECT_EQ(
        last_callback_context,
        callback_rejected.get());
    EXPECT_EQ(
        callback_count,
        callbacks_before_rejection + 1);

    EXPECT_NO_THROW(
        sys.setCutIntegrationContext(
            callback_rejected));
    EXPECT_EQ(
        sys.cutIntegrationContext(),
        callback_rejected.get());
    EXPECT_EQ(
        sys.constraintLayoutRevision(),
        revision_before_rejection + 1u);
    EXPECT_EQ(
        callback_count,
        callbacks_before_rejection + 2);

    const auto accepted_after_retry =
        sys.cutIntegrationContext();
    const auto revision_before_mutation =
        sys.constraintLayoutRevision();
    const int callbacks_before_mutation =
        callback_count;
    const auto content_revision_before_mutation =
        callback_rejected->contentRevision();
    candidate_to_mutate = callback_rejected;
    EXPECT_THROW(
        sys.setCutIntegrationContext(
            candidate_to_mutate),
        systems::InvalidStateException);
    ASSERT_NE(
        sys.cutIntegrationContext(),
        accepted_after_retry);
    EXPECT_EQ(
        sys.cutIntegrationContext()
            ->contentRevision(),
        content_revision_before_mutation);
    EXPECT_TRUE(
        sys.cutIntegrationContext()
            ->hasGeneratedActiveBoundaryMarker(
                active_marker));
    EXPECT_EQ(
        sys.constraintLayoutRevision(),
        revision_before_mutation);
    EXPECT_EQ(
        callback_count,
        callbacks_before_mutation + 1);
}

TEST(FormsInstaller,
     ExplicitFullAndGeneratedExteriorSelectorsCoexist)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;

    constexpr int physical_marker = 5;
    constexpr int active_marker = 51;
    auto mesh = std::make_shared<
        forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
        physical_marker);
    auto space = std::make_shared<
        svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, 1);

    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{
            .name = "u",
            .space = space,
            .components = 1});
    sys.addOperator("op");
    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(
        *space, "v");
    const auto full =
        forms::ExteriorBoundaryMeasure::
            fullPhysical(physical_marker);
    const auto active =
        forms::ExteriorBoundaryMeasure::
            generatedActiveSubset(
                physical_marker,
                active_marker);
    const auto residual =
        (u * v).dExteriorBoundary(full) +
        (forms::FormExpr::constant(2.0) * u * v)
            .dExteriorBoundary(active);
    (void)systems::installFormulation(
        sys,
        "op",
        {u_field},
        residual);

    const auto policies =
        sys.exteriorBoundaryMeasurePolicies();
    ASSERT_EQ(policies.size(), 2u);
    EXPECT_EQ(
        std::count_if(
            policies.begin(),
            policies.end(),
            [](const auto& policy) {
                return policy.intent ==
                       systems::
                           ExteriorBoundaryMeasureIntent::
                               FullPhysical;
            }),
        1);
    EXPECT_EQ(
        std::count_if(
            policies.begin(),
            policies.end(),
            [](const auto& policy) {
                return policy.intent ==
                       systems::
                           ExteriorBoundaryMeasureIntent::
                               GeneratedActiveSubset;
            }),
        1);
    for (const auto& policy : policies) {
        EXPECT_EQ(
            policy.physical_boundary_marker,
            physical_marker);
    }

    const auto& definition =
        sys.operatorDefinition("op");
    EXPECT_EQ(definition.boundary.size(), 1u);
    EXPECT_EQ(
        definition.interface_faces.size(),
        1u);

    sys.setCutIntegrationContext(
        makeGeneratedExteriorContext(
            u_field,
            physical_marker,
            active_marker));
    systems::SetupInputs inputs;
    inputs.topology_override =
        singleTetraTopology();
    EXPECT_NO_THROW(sys.setup({}, inputs));
}

TEST(FormsInstaller,
     RawExteriorMeasuresRejectAmbiguousGeneratedProvenance)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;

    constexpr int physical_marker = 5;
    constexpr int active_marker = 51;
    const auto expect_rejected =
        [&](const auto& make_residual) {
            auto mesh = std::make_shared<
                forms::test::
                    SingleTetraOneBoundaryFaceMeshAccess>(
                    physical_marker);
            auto space = std::make_shared<
                svmp::FE::spaces::H1Space>(
                ElementType::Tetra4, 1);
            systems::FESystem sys(mesh);
            const auto u_field =
                sys.addField(
                    systems::FieldSpec{
                        .name = "u",
                        .space = space,
                        .components = 1});
            sys.addOperator("op");
            const auto u =
                forms::FormExpr::stateField(
                    u_field, *space, "u");
            const auto v =
                forms::FormExpr::testFunction(
                    *space, "v");
            (void)systems::installFormulation(
                sys,
                "op",
                {u_field},
                make_residual(u * v));
            const auto revision_before =
                sys.constraintLayoutRevision();
            EXPECT_THROW(
                sys.setCutIntegrationContext(
                    makeGeneratedExteriorContext(
                        u_field,
                        physical_marker,
                        active_marker)),
                svmp::FE::InvalidArgumentException);
            EXPECT_EQ(
                sys.cutIntegrationContext(),
                nullptr);
            EXPECT_EQ(
                sys.constraintLayoutRevision(),
                revision_before);
        };

    expect_rejected(
        [](const forms::FormExpr& integrand) {
            return integrand.ds(physical_marker);
        });
    expect_rejected(
        [](const forms::FormExpr& integrand) {
            return integrand.ds();
        });
    expect_rejected(
        [](const forms::FormExpr& integrand) {
            return integrand.dI(active_marker);
        });
    expect_rejected(
        [](const forms::FormExpr& integrand) {
            return integrand.dI();
        });

    auto mesh = std::make_shared<
        forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
        physical_marker);
    auto space = std::make_shared<
        svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, 1);
    systems::FESystem control(mesh);
    const auto u_field = control.addField(
        systems::FieldSpec{
            .name = "u",
            .space = space,
            .components = 1});
    control.addOperator("op");
    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(
        *space, "v");
    (void)systems::installFormulation(
        control,
        "op",
        {u_field},
        (u * v).ds(physical_marker + 1) +
            (u * v).dI(active_marker + 1));
    EXPECT_NO_THROW(
        control.setCutIntegrationContext(
            makeGeneratedExteriorContext(
                u_field,
                physical_marker,
                active_marker)));
}

TEST(FormsInstaller,
     DuplicateExteriorRoutesAcrossFormulationsAreRetained)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;

    constexpr int physical_marker = 5;
    auto mesh = std::make_shared<
        forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
        physical_marker);
    auto space = std::make_shared<
        svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{
            .name = "u",
            .space = space,
            .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(
        u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(
        *space, "v");
    const auto residual =
        (u * v).dExteriorBoundary(
            forms::ExteriorBoundaryMeasure::
                fullPhysical(physical_marker));
    (void)systems::installFormulation(
        sys, "op", {u_field}, residual);
    (void)systems::installFormulation(
        sys, "op", {u_field}, residual);

    ASSERT_EQ(
        sys.formulationRecords().size(),
        2u);
    const auto policies =
        sys.exteriorBoundaryMeasurePolicies();
    ASSERT_EQ(policies.size(), 2u);
    EXPECT_NE(
        policies[0].id,
        systems::
            INVALID_EXTERIOR_BOUNDARY_MEASURE_POLICY_ID);
    EXPECT_NE(
        policies[1].id,
        systems::
            INVALID_EXTERIOR_BOUNDARY_MEASURE_POLICY_ID);
    EXPECT_NE(policies[0].id, policies[1].id);
    EXPECT_EQ(
        policies[0]
            .source_formulation_record_index,
        0u);
    EXPECT_EQ(
        policies[1]
            .source_formulation_record_index,
        1u);
    EXPECT_EQ(
        policies[0].intent,
        policies[1].intent);
    EXPECT_EQ(
        policies[0].physical_boundary_marker,
        policies[1].physical_boundary_marker);
    EXPECT_EQ(
        policies[0]
            .generated_active_boundary_marker,
        policies[1]
            .generated_active_boundary_marker);
    EXPECT_EQ(
        sys.operatorDefinition("op")
            .boundary.size(),
        2u);
}

TEST(FormsInstaller,
     InstallMixedFormIRUsesSentinelAndRollsBackPartialRegistration)
{
    namespace forms = svmp::FE::forms;
    namespace systems = svmp::FE::systems;

    constexpr int physical_marker = 5;
    auto mesh = std::make_shared<
        forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
        physical_marker);
    auto space = std::make_shared<
        svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, 1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        systems::FieldSpec{
            .name = "u",
            .space = space,
            .components = 1});
    const auto p_field = sys.addField(
        systems::FieldSpec{
            .name = "p",
            .space = space,
            .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::trialFunction(
        *space, "u");
    const auto v = forms::FormExpr::testFunction(
        *space, "v");
    const auto p = forms::FormExpr::trialFunction(
        *space, "p");
    const auto q = forms::FormExpr::testFunction(
        *space, "q");
    const auto form =
        (u * v).dx() +
        (p * q).dExteriorBoundary(
            forms::ExteriorBoundaryMeasure::
                fullPhysical(physical_marker));
    const auto mir =
        forms::FormCompiler{}.compileMixed(
            form,
            forms::FormKind::Bilinear);
    ASSERT_EQ(mir.numTestFields(), 2u);
    ASSERT_EQ(mir.numTrialFields(), 2u);

    const std::array<FieldId, 2> bad_tests{{
        u_field,
        INVALID_FIELD_ID,
    }};
    const std::array<FieldId, 2> trials{{
        u_field,
        p_field,
    }};
    EXPECT_THROW(
        systems::installMixedFormIR(
            sys,
            "op",
            std::span<const FieldId>(
                bad_tests),
            std::span<const FieldId>(
                trials),
            mir),
        svmp::FE::InvalidArgumentException);
    const auto& rolled_back =
        sys.operatorDefinition("op");
    EXPECT_TRUE(rolled_back.cells.empty());
    EXPECT_TRUE(rolled_back.boundary.empty());
    EXPECT_TRUE(rolled_back.interior.empty());
    EXPECT_TRUE(
        rolled_back.interface_faces.empty());
    EXPECT_TRUE(
        rolled_back.cut_volumes.empty());
    EXPECT_TRUE(
        sys.exteriorBoundaryMeasurePolicies()
            .empty());

    const std::array<FieldId, 2> valid_tests{{
        u_field,
        p_field,
    }};
    EXPECT_NO_THROW(
        systems::installMixedFormIR(
            sys,
            "op",
            std::span<const FieldId>(
                valid_tests),
            std::span<const FieldId>(
                trials),
            mir));
    const auto& installed =
        sys.operatorDefinition("op");
    EXPECT_EQ(installed.cells.size(), 1u);
    EXPECT_EQ(installed.boundary.size(), 1u);
    const auto policies =
        sys.exteriorBoundaryMeasurePolicies();
    ASSERT_EQ(policies.size(), 1u);
    EXPECT_EQ(
        policies.front()
            .source_formulation_record_index,
        systems::
            NO_EXTERIOR_BOUNDARY_MEASURE_FORMULATION_RECORD);
    EXPECT_TRUE(
        sys.formulationRecords().empty());
}

TEST(FormsInstaller, FormsInstaller_InstallFormulation_RegistersKernel)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form = (u * v).dx();

    auto installed = svmp::FE::systems::installFormulation(sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {0.1, 0.2, 0.3, 0.4};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    (void)sys.assemble(req, state, &out, &out);

    // Use trialFunction for the verification helper (assembleBilinear requires it).
    const auto u_trial = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto mass = assembleBilinear((u_trial * v).dx(), *space, *space, *mesh);

    // Matrix matches mass.
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), mass.getMatrixEntry(i, j), 1e-12);
        }
    }

    // Vector matches mass * U.
    for (GlobalIndex i = 0; i < 4; ++i) {
        Real expected = 0.0;
        for (GlobalIndex j = 0; j < 4; ++j) {
            expected += mass.getMatrixEntry(i, j) * U[static_cast<std::size_t>(j)];
        }
        EXPECT_NEAR(out.getVectorEntry(i), expected, 1e-12);
    }
}

TEST(FormsInstaller, GeneratedTraceRequirementsMatchOrderedBoundaryRoutes)
{
    using namespace svmp::FE;
    using namespace forms;
    using Binding = bc::GeneratedBoundaryNitscheTraceFormBinding;
    const auto scalar = std::make_shared<spaces::H1Space>(ElementType::Tetra4, 1);
    const spaces::ProductSpace vector(scalar, 3);
    const auto u = StateField(FieldId{23}, vector, "u");
    const auto v = TestField(FieldId{23}, vector, "v");
    const auto first = bc::buildGeneratedBoundaryNitscheTraceTerms(
        u, v, zeroVector(3), bc::symmetricGradientForm(FormExpr::constant(2.0)), 4, 104, {}).binding;
    const auto second = bc::buildGeneratedBoundaryNitscheTraceTerms(
        u, v, zeroVector(3), bc::symmetricGradientForm(FormExpr::constant(2.0)), 7, 107, {}).binding;
    const auto first_domain = BoundaryDomain::generatedActiveSubset(4, 104);
    const auto second_domain = BoundaryDomain::generatedActiveSubset(7, 107);
    const std::vector<BoundaryDomain> expected{first_domain, second_domain};
    const std::vector<Binding> bindings{first, second};
    EXPECT_NO_THROW(systems::requireGeneratedBoundaryNitscheTraceBindings(expected, bindings, "routes differ"));
    EXPECT_NO_THROW(systems::requireGeneratedBoundaryNitscheTraceBindings({}, {}, "routes differ"));
    const std::vector<BoundaryDomain> duplicates{first_domain, first_domain};
    const std::vector<Binding> duplicate_bindings{first, first};
    EXPECT_NO_THROW(systems::requireGeneratedBoundaryNitscheTraceBindings(
        duplicates, duplicate_bindings, "routes differ"));

    const auto rejects = [](const std::vector<BoundaryDomain>& domains,
                            const std::vector<Binding>& actual) {
        try {
            systems::requireGeneratedBoundaryNitscheTraceBindings(domains, actual, "routes differ");
            ADD_FAILURE() << "mismatched routes were accepted";
        } catch (const std::logic_error& error) {
            EXPECT_EQ(std::string(error.what()), "routes differ");
        }
    };
    rejects(expected, {first});
    rejects({first_domain}, bindings);
    rejects({}, {first});
    rejects({first_domain}, {});
    rejects(expected, {second, first});
    rejects({BoundaryDomain::generatedActiveSubset(5, 104), second_domain}, bindings);
    rejects({BoundaryDomain::generatedActiveSubset(4, 105), second_domain}, bindings);
    rejects({BoundaryDomain::fullPhysical(4), second_domain}, bindings);
    rejects(duplicates, {first});
}

TEST(FormulationBuilder, CreationPolicyPreservesStrictAddAndEnsureSetupBehavior)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    systems::FESystem sys(mesh);
    const auto field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = forms::FormExpr::stateField(field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", {field}, (u * v).dx());
    const auto kernels = sys.operatorDefinition("op").cells;
    const auto manifest = systems::kernelManifestLines(sys);
    systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    ASSERT_TRUE(sys.isSetup());

    systems::FormulationBuilder default_ensure(sys, "op", {});
    EXPECT_TRUE(sys.isSetup());
    systems::FormulationBuilder explicit_ensure(sys, "op", {}, systems::OperatorCreation::Ensure);
    EXPECT_TRUE(sys.isSetup());

    const auto rejection = [](auto&& create) {
        try {
            create();
            ADD_FAILURE() << "expected operator creation to reject";
        } catch (const svmp::FE::InvalidArgumentException& error) {
            return std::string(error.what());
        }
        return std::string{};
    };
    const auto original_duplicate = rejection([&] { sys.addOperator("op"); });
    EXPECT_FALSE(sys.isSetup());
    sys.setup({}, inputs);
    ASSERT_TRUE(sys.isSetup());
    EXPECT_EQ(rejection([&] {
        systems::FormulationBuilder strict(sys, "op", {}, systems::OperatorCreation::Add);
    }), original_duplicate);
    EXPECT_FALSE(sys.isSetup());
    ASSERT_EQ(sys.operatorDefinition("op").cells.size(), kernels.size());
    for (std::size_t i = 0; i < kernels.size(); ++i) {
        EXPECT_EQ(sys.operatorDefinition("op").cells[i].kernel, kernels[i].kernel);
    }
    EXPECT_EQ(sys.formulationRecords().size(), 1u);
    EXPECT_EQ(systems::kernelManifestLines(sys), manifest);

    const auto original_empty = rejection([&] { sys.addOperator(""); });
    for (const auto policy : {systems::OperatorCreation::Ensure, systems::OperatorCreation::Add}) {
        EXPECT_EQ(rejection([&] { systems::FormulationBuilder empty(sys, "", {}, policy); }), original_empty);
    }
    systems::FormulationBuilder strict_new(sys, "strict_new", {}, systems::OperatorCreation::Add);
    systems::FormulationBuilder default_new(sys, "default_new", {});
    EXPECT_TRUE(sys.hasOperator("strict_new"));
    EXPECT_TRUE(sys.hasOperator("default_new"));
}

TEST(FormulationBuilder, SpanInstallsConditionalNoncontiguousRowsInSuppliedOrder)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    struct Snapshot {
        std::vector<std::string> manifest;
        std::vector<Real> matrix;
        std::vector<Real> vector;
    };
    const auto build = [](bool through_builder, bool include_pressure) {
        auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
        auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
        auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
        systems::FESystem sys(mesh);
        const auto p_field = sys.addField(systems::FieldSpec{.name = "p", .space = scalar, .components = 1});
        (void)sys.addField(systems::FieldSpec{.name = "unused", .space = scalar, .components = 1});
        const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = vector, .components = 3});
        const auto u = forms::FormExpr::stateField(u_field, *vector, "u");
        const auto p = forms::FormExpr::stateField(p_field, *scalar, "p");
        const auto v = forms::FormExpr::testFunction(u_field, *vector, "v");
        const auto q = forms::FormExpr::testFunction(p_field, *scalar, "q");
        auto residual = inner(u, v).dx();
        std::vector<FieldId> rows{u_field};
        if (include_pressure) {
            rows.push_back(p_field);
            residual = residual + (p * q).dx() + (p * v.component(0)).dx() + (u.component(0) * q).dx();
        }
        systems::FormInstallOptions options;
        options.compiler_options.use_symbolic_tangent = true;
        systems::CoupledResidualKernels installed;
        if (through_builder) {
            systems::FormulationBuilder F(sys, "op", options);
            installed = F.install(std::span<const FieldId>(rows), residual);
            const auto before = systems::kernelManifestLines(sys);
            const auto records = sys.formulationRecords().size();
            try {
                (void)F.install(std::span<const FieldId>{}, forms::FormExpr{});
                ADD_FAILURE() << "empty span was accepted";
            } catch (const svmp::FE::InvalidArgumentException& error) {
                EXPECT_NE(std::string(error.what()).find("empty field list"), std::string::npos);
            }
            EXPECT_EQ(systems::kernelManifestLines(sys), before);
            EXPECT_EQ(sys.formulationRecords().size(), records);
        } else {
            sys.addOperator("op");
            installed = systems::installFormulation(sys, "op", std::span<const FieldId>(rows), residual, options);
        }
        EXPECT_FALSE(installed.residual.empty());
        EXPECT_EQ(installed.residual.size(), include_pressure ? 2u : 1u);
        EXPECT_EQ(sys.formulationRecords().front().active_fields,
                  include_pressure ? std::vector<FieldId>({u_field, p_field}) : std::vector<FieldId>({u_field}));
        EXPECT_EQ(sys.operatorDefinition("op").cells.front().test_field, u_field);
        systems::SetupInputs inputs;
        inputs.topology_override = singleTetraTopology();
        sys.setup({}, inputs);
        const auto n_dofs = sys.dofHandler().getNumDofs();
        std::vector<Real> solution(static_cast<std::size_t>(n_dofs), Real{0.25});
        systems::SystemStateView state;
        state.u = solution;
        systems::AssemblyRequest request;
        request.op = "op";
        request.want_matrix = true;
        request.want_vector = true;
        svmp::FE::assembly::DenseSystemView out(n_dofs);
        out.zero();
        EXPECT_TRUE(sys.assemble(request, state, &out, &out).success);
        Snapshot snapshot{.manifest = systems::kernelManifestLines(sys)};
        for (GlobalIndex i = 0; i < n_dofs; ++i) {
            snapshot.vector.push_back(out.getVectorEntry(i));
            for (GlobalIndex j = 0; j < n_dofs; ++j) {
                snapshot.matrix.push_back(out.getMatrixEntry(i, j));
            }
        }
        return snapshot;
    };
    for (const bool include_pressure : {false, true}) {
        const auto by_builder = build(true, include_pressure);
        const auto by_installer = build(false, include_pressure);
        EXPECT_EQ(by_builder.manifest, by_installer.manifest);
        EXPECT_EQ(by_builder.matrix, by_installer.matrix);
        EXPECT_EQ(by_builder.vector, by_installer.vector);
    }
}

TEST(FormulationBuilder, SpanGroupsInheritCurrentOptionsAndKeepDiagnosticsIsolated)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    systems::FESystem sys(mesh);
    const auto p_field = sys.addField(systems::FieldSpec{.name = "p", .space = scalar, .components = 1});
    const auto d_field = sys.addMeshDisplacementUnknown("d", vector);
    const auto w_field = sys.addField(systems::FieldSpec{.name = "w", .space = scalar, .components = 1});
    const auto p = forms::FormExpr::stateField(p_field, *scalar, "p");
    const auto q = forms::FormExpr::testFunction(*scalar, "q");
    systems::FormulationBuilder F(sys, "op", {});
    F.symbolicTangent();
    const std::array<FieldId, 1> rows{p_field};
    (void)F.installGroup(std::span<const FieldId>(rows), (p * q).dx(), {});
    systems::FormInstallOptions late_options;
    late_options.compiler_options.use_symbolic_tangent = true;
    late_options.source_component_tag = "late_base";
    late_options.recordConstitutiveLaw(svmp::FE::analysis::symmetricGradientCoefficientMetadata(p_field, 0.5));
    F.options() = late_options;
    const systems::ALEBinding ale{
        .enabled = true,
        .mesh_displacement_field = d_field};
    const systems::FormulationGroup group{
        .source_component_tag = "coupled_group", .extra_trial_fields = {w_field, d_field, w_field}, .ale = &ale};
    const auto group_options = F.groupOptions(group);
    EXPECT_EQ(group_options.extra_trial_fields, std::vector<FieldId>({d_field, w_field}));
    EXPECT_EQ(group_options.source_component_tag, "coupled_group");
    (void)F.installGroup(std::span<const FieldId>(rows), (p * p * q).dx(), group);
    ASSERT_EQ(sys.formulationRecords().size(), 2u);
    EXPECT_TRUE(sys.formulationRecords()[0].constitutive_laws.empty());
    EXPECT_EQ(sys.formulationRecords()[1].constitutive_laws.size(), 1u);
    EXPECT_EQ(sys.formulationRecords()[1].active_fields, std::vector<FieldId>({p_field, d_field, w_field}));
    EXPECT_EQ(F.options().source_component_tag, "late_base");
    EXPECT_TRUE(F.options().extra_trial_fields.empty());
    EXPECT_EQ(F.options().compiler_options.geometry_sensitivity.mode, forms::GeometrySensitivityMode::GeometryConstant);
    F.diagnostics().declareSet("unit_span", {"SVMP_UNIT_SPAN_DIAGNOSTIC_SWITCH_THAT_IS_NEVER_SET"});
    (void)F.diagnostic("unit_span", "diagnostic_span", {p_field}, (p * q).dx(),
                       {.source_component_tag = "diagnostic", .extra_trial_fields = {w_field}});
    ASSERT_EQ(sys.formulationRecords().size(), 3u);
    EXPECT_TRUE(sys.formulationRecords()[0].contributes_to_problem_analysis);
    EXPECT_TRUE(sys.formulationRecords()[1].contributes_to_problem_analysis);
    // A diagnostic operator is a measurement outside the problem analysis.
    EXPECT_FALSE(sys.formulationRecords()[2].contributes_to_problem_analysis);
    EXPECT_EQ(sys.formulationRecords()[2].active_fields, std::vector<FieldId>({p_field, w_field}));
    EXPECT_EQ(F.options().source_component_tag, "late_base");
    EXPECT_TRUE(F.options().extra_trial_fields.empty());
    EXPECT_TRUE(F.options().contributes_to_problem_analysis);
}

TEST(FormulationBuilder, SpanGroupSourceTagsReachCutVolumeTermsInCallOrder)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    systems::FESystem sys(mesh);
    const auto field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = forms::FormExpr::stateField(field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    const auto residual = (u * v).dCutVolume(17, forms::CutVolumeSide::Negative);
    const std::vector<FieldId> rows{field};
    systems::FormulationBuilder F(sys, "op", {});
    F.options().source_component_tag = "early";
    (void)F.installGroup(std::span<const FieldId>(rows), residual, {});
    F.options().source_component_tag = "late";
    (void)F.installGroup(std::span<const FieldId>(rows), residual, {.source_component_tag = "override"});
    (void)F.installGroup(std::span<const FieldId>(rows), residual, {});
    const auto& terms = sys.operatorDefinition("op").cut_volumes;
    ASSERT_EQ(terms.size(), 3u);
    EXPECT_EQ(terms[0].source_component_tag, "early");
    EXPECT_EQ(terms[1].source_component_tag, "override");
    EXPECT_EQ(terms[2].source_component_tag, "late");
    EXPECT_EQ(F.options().source_component_tag, "late");
}

TEST(FormulationBuilder, ComposesOptionsInCallOrderAndInstallsGroups)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto w_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "w", .space = space, .components = 1});

    svmp::FE::systems::FormulationBuilder F(sys, "op", svmp::FE::systems::FormInstallOptions{});
    EXPECT_TRUE(sys.hasOperator("op"));
    EXPECT_EQ(F.operatorTag(), "op");
    F.symbolicTangent().recordConstitutiveLaw(svmp::FE::analysis::symmetricGradientCoefficientMetadata(u_field, 0.5));
    EXPECT_TRUE(F.options().compiler_options.use_symbolic_tangent);
    EXPECT_EQ(F.options().constitutive_laws.size(), 1u);

    std::vector<svmp::FE::forms::bc::GeneratedBoundaryNitscheTraceFormBinding> no_bindings;
    F.certifyGeneratedBoundaryNitscheTraces(no_bindings, /*volume_interface_marker=*/7, 0.25);
    EXPECT_TRUE(F.options().generated_boundary_nitsche_trace_requests.empty());

    const auto group = F.groupOptions({.source_component_tag = "group",
                                       .extra_trial_fields = {w_field, w_field},
                                       .drop_generated_boundary_nitsche_trace_requests = true});
    EXPECT_EQ(group.source_component_tag, "group");
    EXPECT_EQ(group.extra_trial_fields, std::vector<svmp::FE::FieldId>{w_field});
    EXPECT_TRUE(group.compiler_options.use_symbolic_tangent);
    EXPECT_EQ(group.constitutive_laws.size(), 1u);
    EXPECT_TRUE(F.options().source_component_tag.empty());
    EXPECT_TRUE(F.options().extra_trial_fields.empty());

    const auto line = F.registered(svmp::FE::forms::ContactLineDomain(41, 3));
    EXPECT_EQ(line.marker(), 41);
    EXPECT_TRUE(sys.isGeneratedEmbeddedInterfaceMarkerRegistered(41));

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual = F.install({u_field}, (u * v).dx());
    ASSERT_FALSE(residual.residual.empty());
    const auto grouped = F.installGroup({u_field}, (u * u * v).dx(), {.source_component_tag = "nonlinear"});
    ASSERT_FALSE(grouped.residual.empty());

    // The generated active part of a boundary registers when a residual on it is installed.
    const auto wetted = svmp::FE::forms::BoundaryDomain::generatedActiveSubset(3, 42);
    EXPECT_FALSE(sys.isGeneratedEmbeddedInterfaceMarkerRegistered(42));
    (void)F.installGroup({u_field},
                         (u * v).ds(wetted) + (u * v).ds(svmp::FE::forms::BoundaryDomain::fullPhysical(3)),
                         {.source_component_tag = "wetted"});
    EXPECT_TRUE(sys.isGeneratedEmbeddedInterfaceMarkerRegistered(42));
    EXPECT_FALSE(sys.isGeneratedEmbeddedInterfaceMarkerRegistered(3));
}

TEST(FormulationBuilder, DeclaresQuantitiesWithoutInstallingThem)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    const auto half = forms::FormExpr::constant(0.5);

    systems::FormulationBuilder F(sys, "op", systems::FormInstallOptions{});
    EXPECT_TRUE(systems::functionalForms(sys).empty());
    const auto energy = F.quantity("energy", systems::FunctionalKind::Stored, (half * u * u).dx());
    (void)F.quantity("boundary_power", systems::FunctionalKind::Power, (u * u).ds(3) - (half * u).ds(4), "owner");
    (void)F.quantity("cut_measure", systems::FunctionalKind::Measure,
                     -forms::FormExpr::constant(1.0).dCutVolume(5, forms::CutVolumeSide::Negative));
    // The handle is the declaration; recording it adds a history column.
    F.record(energy);
    EXPECT_EQ(svmp::FE::post::scalarHistoryHeader(sys), "step,time,energy\n");
    EXPECT_EQ(energy.name(), "energy");
    EXPECT_EQ(energy.kind(), systems::FunctionalKind::Stored);
    EXPECT_EQ(energy.form().toString(), (half * u * u).dx().toString());

    const auto declared = systems::functionalForms(sys);
    ASSERT_EQ(declared.size(), 3u);
    EXPECT_EQ(declared[0].name, "energy");
    EXPECT_EQ(declared[0].kind, systems::FunctionalKind::Stored);
    EXPECT_EQ(declared[0].owner, "op");   // the operator tag by default
    EXPECT_EQ(declared[1].owner, "owner");
    EXPECT_EQ(std::string(systems::functionalKindName(declared[2].kind)), "measure");
    EXPECT_EQ(declared[0].form.toString(), (half * u * u).dx().toString());
    // A declaration installs nothing.
    EXPECT_TRUE(sys.operatorDefinition("op").cells.empty());
    EXPECT_TRUE(sys.operatorDefinition("op").boundary.empty());

    const auto rejects = [&](const std::string& name, const forms::FormExpr& form, const std::string& reason) {
        try {
            (void)F.quantity(name, systems::FunctionalKind::Stored, form);
            ADD_FAILURE() << "expected a rejection: " << reason;
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
    };
    rejects("energy", (u * u).dx(), "already declared");
    rejects("unmeasured", u * u, "sum of integrals");
    rejects("linear", (u * v).dx(), "test or trial function");
    rejects("", (u * u).dx(), "name must be nonempty");
    rejects("empty", forms::FormExpr{}, "sum of integrals");
    rejects("facet_measure", (half * u * u).dx() + half.dS(), "interior-facet integral (dS)");
    EXPECT_EQ(systems::functionalForms(sys).size(), 3u);
}

TEST(FormulationBuilder, AResidualInstallsWithTheFieldsItImplies)
{
    // residual(R) installs what install(fields, R) with extra trial fields
    // installs: the test fields of R, then the other unknowns R holds.
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    const auto build = [](bool inferred) {
        auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        auto sys = std::make_unique<systems::FESystem>(mesh);
        systems::FieldBinding fields(*sys, "test");
        const auto c = fields.unknown("c", space);       // read by R, not a test field of it
        const auto u = fields.unknown("u", space);
        const auto p = fields.unknown("p", space);
        const auto data = fields.prescribedSymbol(
            systems::FieldSpec{.name = "data", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData},
            /*auto_register=*/true, "data", "data");
        const auto R = (c.state * u.state * u.test + inner(grad(u.state), grad(u.test)) + data.value * p.test +
                        u.state * p.test).dx();
        systems::FormulationBuilder F(*sys, "op", systems::FormInstallOptions{});
        if (inferred) {
            const auto fields_of_R = systems::inferInstallFields(*sys, R);
            EXPECT_EQ(fields_of_R.test_fields, (std::vector<svmp::FE::FieldId>{u.id, p.id}));
            EXPECT_EQ(fields_of_R.extra_trial_fields, std::vector<svmp::FE::FieldId>{c.id});
            (void)F.residual(R);
        } else {
            F.options().extra_trial_fields.push_back(c.id);
            (void)F.install({u.id, p.id}, R);
        }
        return systems::kernelManifestLines(*sys);
    };
    const auto inferred = build(true);
    const auto explicit_fields = build(false);
    EXPECT_FALSE(inferred.empty());
    EXPECT_EQ(inferred, explicit_fields);
}

TEST(FormulationBuilder, InferenceRefusesTestFunctionsWithoutAField)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    systems::FESystem sys(mesh);
    systems::FieldBinding fields(sys, "test");
    const auto u = fields.unknown("u", space);
    EXPECT_EQ(sys.fieldRecord(u.id).components, 1);
    const auto refused = [&](const forms::FormExpr& R, const std::string& reason) {
        try {
            (void)systems::inferInstallFields(sys, R);
            ADD_FAILURE() << "expected a refusal: " << reason;
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
    };
    refused((u.state * forms::FormExpr::testFunction(*space, "v")).dx(), "names no field");
    refused((u.state * u.state).dx(), "no test function");
}

TEST(FormulationBuilder, InstallsAWorkChannelAsAModuleDoesByHand)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    const auto build = [](bool through_builder) {
        auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        auto sys = std::make_unique<systems::FESystem>(mesh);
        const auto u_field = sys->addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
        const auto p_field = sys->addField(systems::FieldSpec{.name = "p", .space = space, .components = 1});
        const auto u = forms::FormExpr::stateField(u_field, *space, "u");
        const auto p = forms::FormExpr::stateField(p_field, *space, "p");
        const auto v = forms::FormExpr::testFunction(*space, "v");
        const auto q = forms::FormExpr::testFunction(*space, "q");
        const auto momentum_work = (p * u * v).dx();
        const auto continuity_work = (u * u * q).dx();
        systems::FormInstallOptions base;
        base.compiler_options.use_symbolic_tangent = true;
        if (through_builder) {
            systems::FormulationBuilder F(*sys, "op", base);
            const auto tag = F.workChannel("work_channel",
                                           {{.test_field = u_field, .form = momentum_work},
                                            {.test_field = p_field, .form = continuity_work,
                                             .extra_trial_fields = {u_field}}});
            EXPECT_EQ(tag, "op_work_channel");
            EXPECT_TRUE(F.workChannel("work_none", {{.test_field = u_field}}).empty());
            EXPECT_FALSE(sys->hasOperator("op_work_none"));
        } else {
            // The residual-work installation the Navier-Stokes module writes out.
            sys->addOperator("op");
            const systems::OperatorTag tag = "op_work_channel";
            auto momentum_install = base;
            momentum_install.contributes_to_problem_analysis = false;
            momentum_install.generated_boundary_nitsche_trace_requests.clear();
            momentum_install.source_component_tag = tag;
            (void)systems::installFormulation(*sys, tag, {u_field}, momentum_work, momentum_install);
            auto continuity_install = base;
            continuity_install.contributes_to_problem_analysis = false;
            continuity_install.generated_boundary_nitsche_trace_requests.clear();
            continuity_install.source_component_tag = tag;
            continuity_install.extra_trial_fields.push_back(u_field);
            (void)systems::installFormulation(*sys, tag, {p_field}, continuity_work, continuity_install);
        }
        return systems::kernelManifestLines(*sys);
    };
    const auto by_builder = build(true);
    const auto by_hand = build(false);
    EXPECT_FALSE(by_builder.empty());
    EXPECT_EQ(by_builder, by_hand);
}

TEST(FormulationBuilder, InstallsDiagnosticOperatorsThroughTheSystemRegistry)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    EXPECT_EQ(systems::findDiagnosticRegistry(sys), nullptr);

    systems::FormulationBuilder F(sys, "op", systems::FormInstallOptions{});
    F.diagnostics().declareSet("unit_set", {});
    EXPECT_EQ(systems::findDiagnosticRegistry(sys), &systems::diagnosticRegistry(sys));
    EXPECT_FALSE(systems::diagnosticRegistry(sys).enabled("unit_set"));
    const auto kernels = F.diagnostic("unit_set", "op_diagnostic", {u_field}, (u * v).dx(),
                                      {.source_component_tag = "op_diagnostic"});
    ASSERT_FALSE(kernels.residual.empty());
    EXPECT_TRUE(sys.hasOperator("op_diagnostic"));
    EXPECT_EQ(systems::diagnosticRegistry(sys).operators("unit_set"),
              std::vector<systems::OperatorTag>{"op_diagnostic"});
}

TEST(FormulationBuilder, PhaseFormulationsShareTheSystemDiagnosticRegistry)
{
    // The two phases of a two-fluid formulation, each a formulation on the same
    // system, declare the same diagnostic set and install the same diagnostic
    // operator for their own field.  Through the system's registry the result
    // is what two registries of their own installed.
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    const auto build = [](bool shared_registry) {
        auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        auto sys = std::make_unique<systems::FESystem>(mesh);
        const std::vector<std::string> switches{"SVMP_UNIT_PHASE_DIAGNOSTIC_SWITCH_THAT_IS_NEVER_SET"};
        for (const char* name : {"u_negative", "u_positive"}) {
            const auto field = sys->addField(systems::FieldSpec{.name = name, .space = space, .components = 1});
            const auto u = forms::FormExpr::stateField(field, *space, name);
            const auto v = forms::FormExpr::testFunction(*space, "v");
            systems::FormulationBuilder F(*sys, "op", systems::FormInstallOptions{});
            if (shared_registry) {
                F.diagnostics().declareSet("phase_rows", switches);
                (void)F.diagnostic("phase_rows", "op_diagnostic_row", {field}, (u * v).dx());
            } else {
                systems::DiagnosticRegistry own;
                own.declareSet("phase_rows", switches);
                (void)own.install(*sys, "phase_rows", "op_diagnostic_row", {field}, (u * v).dx(), F.options());
            }
        }
        if (shared_registry) {
            auto& registry = systems::diagnosticRegistry(*sys);
            EXPECT_EQ(registry.operators("phase_rows"), std::vector<systems::OperatorTag>{"op_diagnostic_row"});
            EXPECT_THROW(registry.declareSet("phase_rows", {"SVMP_UNIT_OTHER_SWITCH"}), std::invalid_argument);
        }
        return systems::kernelManifestLines(*sys);
    };
    const auto shared = build(true);
    const auto separate = build(false);
    EXPECT_FALSE(shared.empty());
    EXPECT_EQ(shared, separate);
}

namespace {
struct UnitDiagnosticDeclaration {
    svmp::FE::systems::DiagnosticOperatorHandle row{};
    int order{0};
    friend bool operator==(const UnitDiagnosticDeclaration&, const UnitDiagnosticDeclaration&) = default;
};
} // namespace

TEST(DiagnosticRegistry, HandlesAndTypedDeclarationsKeepOperatorNamesWithTheFormulation)
{
    namespace systems = svmp::FE::systems;
    namespace forms = svmp::FE::forms;
    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    EXPECT_EQ(systems::findDiagnosticDeclaration<UnitDiagnosticDeclaration>(sys), nullptr);

    auto& registry = systems::diagnosticRegistry(sys);
    registry.declareSet("unit_rows", {"SVMP_UNIT_DIAGNOSTIC_SWITCH_THAT_IS_NEVER_SET"});
    EXPECT_THROW((void)registry.handle("undeclared", "op_row"), std::invalid_argument);
    const auto row = registry.handle("unit_rows", "op_row");
    EXPECT_EQ(row.set, "unit_rows");
    EXPECT_EQ(row.tag, "op_row");
    EXPECT_FALSE(row.installedOn(sys));
    EXPECT_FALSE(systems::DiagnosticOperatorHandle{}.installedOn(sys));

    // A declaration recorded again (by another formulation of the system) is
    // kept once; an unequal one is recorded after it, and the first is found.
    EXPECT_EQ(registry.findDeclaration<UnitDiagnosticDeclaration>(), nullptr);
    registry.declare("unit_rows", UnitDiagnosticDeclaration{.row = row, .order = 1});
    registry.declare("unit_rows", UnitDiagnosticDeclaration{.row = row, .order = 1});
    registry.declare("unit_rows", UnitDiagnosticDeclaration{.row = row, .order = 2});
    const auto* found = systems::findDiagnosticDeclaration<UnitDiagnosticDeclaration>(sys);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->order, 1);
    EXPECT_EQ(found->row, row);
    EXPECT_EQ(registry.findDeclaration<int>(), nullptr);
    EXPECT_THROW(registry.declare("undeclared", 3), std::invalid_argument);

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)registry.install(sys, "unit_rows", row.tag, {u_field}, (u * v).dx(), systems::FormInstallOptions{});
    EXPECT_TRUE(found->row.installedOn(sys));
}

TEST(ContactLineGeometryCertificate, PlanarWallEvidenceChecksTheConfiguredNormal)
{
    namespace interfaces = svmp::FE::interfaces;
    constexpr int wall = 4;
    // One boundary face, local face 0 = {0,1,2} on z = 0: outward normal (0,0,-1).
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(wall);
    svmp::FE::systems::FESystem sys(mesh);

    const auto aligned = interfaces::planarWallEvidence(sys, wall, {0.0, 0.0, -1.0});
    EXPECT_EQ(aligned.face_count, 1u);
    EXPECT_EQ(aligned.invalid_face_count, 0u);
    EXPECT_NEAR(aligned.minimum_alignment, 1.0, 1e-12);
    EXPECT_TRUE(aligned.first_failure.empty());

    const auto mismatched = interfaces::planarWallEvidence(sys, wall, {1.0, 0.0, 0.0});
    EXPECT_EQ(mismatched.face_count, 1u);
    EXPECT_EQ(mismatched.invalid_face_count, 1u);
    EXPECT_NE(mismatched.first_failure.find("reason=configured_normal_mismatch"), std::string::npos)
        << mismatched.first_failure;

    EXPECT_EQ(interfaces::planarWallEvidence(sys, wall + 1, {0.0, 0.0, -1.0}).face_count, 0u);

    // Without a cut context there is nothing to certify.
    const interfaces::ContactLineGeometryCheck check{
        .contact_marker = 41, .wall_marker = wall, .wall_normal = {0.0, 0.0, -1.0}};
    EXPECT_NO_THROW(interfaces::certifyContactLineRules(sys, nullptr, check));
    EXPECT_TRUE(interfaces::certifyContactLineRulesCollectively(sys, nullptr, check, true, "unit"));
    EXPECT_FALSE(interfaces::certifyContactLineRulesCollectively(sys, nullptr, check, false, "unit"));
}

TEST(DiagnosticRegistry, SwitchesSetsAndRecordsTheirOperators)
{
    namespace systems = svmp::FE::systems;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    systems::FESystem sys(mesh);
    const auto u_field = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto w_field = sys.addField(systems::FieldSpec{.name = "w", .space = space, .components = 1});

    // The switches are environment names, declared in a registry of the
    // test's own; the solver's registry declares no such names.
    namespace environment = svmp::FE::environment;
    static constexpr environment::NameDeclaration switches[] = {
        {"FE_UNIT_DIAGNOSTIC_REGISTRY_A", environment::NameKind::Diagnostic, "test",
         environment::ValueType::Flag, "off", environment::RunStatus::Reference, "unit switch A"},
        {"FE_UNIT_DIAGNOSTIC_REGISTRY_B", environment::NameKind::Diagnostic, "test",
         environment::ValueType::Flag, "off", environment::RunStatus::Reference, "unit switch B"},
    };
    const environment::EnvironmentNameRegistry names(switches);
    systems::DiagnosticRegistry registry;
    registry.declareSet("unit", {"FE_UNIT_DIAGNOSTIC_REGISTRY_A", "FE_UNIT_DIAGNOSTIC_REGISTRY_B"});
    ::unsetenv("FE_UNIT_DIAGNOSTIC_REGISTRY_A");
    ::unsetenv("FE_UNIT_DIAGNOSTIC_REGISTRY_B");
    EXPECT_FALSE(registry.enabled("unit", names));
    ::setenv("FE_UNIT_DIAGNOSTIC_REGISTRY_B", "Yes", 1);
    EXPECT_TRUE(registry.enabled("unit", names));
    ::setenv("FE_UNIT_DIAGNOSTIC_REGISTRY_A", "OFF", 1);
    EXPECT_FALSE(registry.enabled("unit", names));
    ::setenv("FE_UNIT_DIAGNOSTIC_REGISTRY_A", "", 1);
    EXPECT_TRUE(registry.enabled("unit", names));
    ::unsetenv("FE_UNIT_DIAGNOSTIC_REGISTRY_A");
    ::unsetenv("FE_UNIT_DIAGNOSTIC_REGISTRY_B");
    EXPECT_THROW((void)registry.enabled("undeclared"), std::invalid_argument);
    // A switch the solver's registry does not declare is a programming error.
    EXPECT_THROW((void)registry.enabled("unit"), std::logic_error);

    systems::FormInstallOptions formulation;
    formulation.source_component_tag = "residual";
    formulation.extra_trial_fields = {w_field};
    const auto options = systems::DiagnosticRegistry::operatorOptions(
        formulation, {.source_component_tag = "diag", .clear_extra_trial_fields = true, .extra_trial_fields = {u_field}});
    EXPECT_EQ(options.source_component_tag, "diag");
    EXPECT_EQ(options.extra_trial_fields, std::vector<svmp::FE::FieldId>{u_field});
    EXPECT_EQ(systems::DiagnosticRegistry::operatorOptions(formulation, {}).source_component_tag, "residual");

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto installed = registry.install(sys, "unit", "diagnostic_mass", {u_field}, (u * v).dx(), formulation);
    ASSERT_FALSE(installed.residual.empty());
    EXPECT_EQ(registry.operators("unit"), std::vector<systems::OperatorTag>{"diagnostic_mass"});
    // Installed again (by another formulation): recorded once.
    (void)registry.install(sys, "unit", "diagnostic_mass", {u_field}, (u * v).dx(), formulation);
    EXPECT_EQ(registry.operators("unit"), std::vector<systems::OperatorTag>{"diagnostic_mass"});

    // Declared again with the same switches, the set keeps its operators; with others, it is rejected.
    registry.declareSet("unit", {"FE_UNIT_DIAGNOSTIC_REGISTRY_A", "FE_UNIT_DIAGNOSTIC_REGISTRY_B"});
    EXPECT_EQ(registry.operators("unit"), std::vector<systems::OperatorTag>{"diagnostic_mass"});
    EXPECT_THROW(registry.declareSet("unit", {"FE_UNIT_DIAGNOSTIC_REGISTRY_A"}), std::invalid_argument);
    EXPECT_EQ(registry.operators("unit"), std::vector<systems::OperatorTag>{"diagnostic_mass"});
}

TEST(FormsInstaller, FormsInstaller_RegistersCutVolumeKernel)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const int marker = 77;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    EXPECT_EQ(def.cut_volumes.front().marker, marker);
    EXPECT_EQ(def.cut_volumes.front().side,
              svmp::FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(def.cut_volumes.front().test_field, u_field);
    EXPECT_EQ(def.cut_volumes.front().trial_field, u_field);
    EXPECT_NE(def.cut_volumes.front().kernel, nullptr);
    EXPECT_EQ(sys.cutVolumeKernelCount(
                  marker, svmp::FE::geometry::CutIntegrationSide::Negative),
              1u);
    EXPECT_EQ(sys.cutVolumeKernelCount(
                  marker, svmp::FE::geometry::CutIntegrationSide::Positive),
              0u);
    EXPECT_EQ(sys.cutVolumeKernelCount(
                  marker + 1, svmp::FE::geometry::CutIntegrationSide::Negative),
	              0u);
}

// A system whose only time derivative lies in cut-volume kernels is
// transient: the temporal queries visit every term kind.
TEST(FormsInstaller, FormsInstaller_TimeDerivativeOnlyInCutVolumesIsTransient)
{
    for (const bool restricted : {false, true}) {
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        svmp::FE::systems::FESystem sys(mesh);
        const auto u_field =
            sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
        sys.addOperator("op");
        constexpr int marker = 77;
        if (restricted) {
            sys.setFormInstallCellDomainRestrictions({svmp::FE::systems::FESystem::FormCellDomainRestriction{
                .interface_marker = marker,
                .side = svmp::FE::geometry::CutIntegrationSide::Negative,
                .diagnostic = "test_restriction"}});
        }
        const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
        const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
        const auto form = restricted ? (u.dt() * v).dx()
                                     : (u.dt() * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);
        (void)svmp::FE::systems::installFormulation(sys, "op", {u_field}, form);

        const auto& def = sys.operatorDefinition("op");
        ASSERT_TRUE(def.cells.empty());
        ASSERT_EQ(def.cut_volumes.size(), 1u);
        EXPECT_EQ(sys.temporalOrder(), 1) << "restricted=" << restricted;
        EXPECT_TRUE(sys.isTransient()) << "restricted=" << restricted;
        EXPECT_EQ(sys.timeDerivativeFields(), std::vector<svmp::FE::FieldId>{u_field}) << "restricted=" << restricted;
    }
}

TEST(FormsInstaller, FormsInstaller_CellRestrictionRoutesDxToCutVolumeKernel)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 91;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Positive,
            .diagnostic = "test_restriction"}});

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, (u * v).dx());
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    EXPECT_EQ(def.cut_volumes.front().marker, marker);
    EXPECT_EQ(def.cut_volumes.front().side,
              svmp::FE::geometry::CutIntegrationSide::Positive);
    EXPECT_EQ(def.cut_volumes.front().test_field, u_field);
    EXPECT_EQ(def.cut_volumes.front().trial_field, u_field);
    EXPECT_NE(def.cut_volumes.front().kernel, nullptr);

    sys.setFormInstallCellDomainRestrictions({});
    sys.addOperator("unrestricted");
    (void)svmp::FE::systems::installFormulation(
        sys, "unrestricted", {u_field}, (u * v).dx());
    const auto& unrestricted = sys.operatorDefinition("unrestricted");
    ASSERT_EQ(unrestricted.cells.size(), 1u);
    EXPECT_TRUE(unrestricted.cut_volumes.empty());
}

TEST(FormsInstaller, FormsInstaller_MultipleCellRestrictionsRouteDxToCutVolumeUnion)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker_a = 191;
    constexpr int marker_b = 192;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker_a,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .diagnostic = "test_union_restriction_a"},
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker_b,
            .side = svmp::FE::geometry::CutIntegrationSide::Positive,
            .diagnostic = "test_union_restriction_b"},
    });

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, (u * v).dx());
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    ASSERT_EQ(def.cut_volumes.size(), 2u);
    const auto has_region = [&](int marker,
                                svmp::FE::geometry::CutIntegrationSide side) {
        return std::any_of(
            def.cut_volumes.begin(),
            def.cut_volumes.end(),
            [&](const auto& entry) {
                return entry.marker == marker &&
                       entry.side == side &&
                       entry.test_field == u_field &&
                       entry.trial_field == u_field &&
                       entry.kernel != nullptr;
            });
    };
    EXPECT_TRUE(has_region(marker_a, svmp::FE::geometry::CutIntegrationSide::Negative));
    EXPECT_TRUE(has_region(marker_b, svmp::FE::geometry::CutIntegrationSide::Positive));
}

TEST(FormsInstaller, FormsInstaller_CellRestrictionScopeRestoresAfterException)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    svmp::FE::systems::FESystem sys(mesh);

    constexpr int outer_marker = 301;
    constexpr int scoped_marker = 302;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = outer_marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .diagnostic = "outer_restriction"}});

    try {
        auto scope = sys.scopedFormInstallCellDomainRestrictions({
            svmp::FE::systems::FESystem::FormCellDomainRestriction{
                .interface_marker = scoped_marker,
                .side = svmp::FE::geometry::CutIntegrationSide::Positive,
                .diagnostic = "scoped_restriction"}});
        ASSERT_EQ(sys.formInstallCellDomainRestrictions().size(), 1u);
        EXPECT_EQ(sys.formInstallCellDomainRestrictions().front().interface_marker,
                  scoped_marker);
        throw std::runtime_error("force scope unwind");
    } catch (const std::runtime_error&) {
    }

    ASSERT_EQ(sys.formInstallCellDomainRestrictions().size(), 1u);
    EXPECT_EQ(sys.formInstallCellDomainRestrictions().front().interface_marker,
              outer_marker);
    EXPECT_EQ(sys.formInstallCellDomainRestrictions().front().side,
              svmp::FE::geometry::CutIntegrationSide::Negative);
}

TEST(FormsInstaller,
     FormsInstaller_CellRestrictionAddsLevelSetShapeTangentInterfaceBlock)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 93;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_level_set_shape_tangent"}});

    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    svmp::FE::forms::BlockLinearForm residual(1);
    residual.setBlock(0, (svmp::FE::forms::FormExpr::constant(2.0) * v).dx());

    svmp::FE::systems::FormInstallOptions opts;
    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field, phi_field};
    auto installed = svmp::FE::systems::installCoupledResidual(
        sys,
        "op",
        std::span<const FieldId>(test_fields, 1u),
        std::span<const FieldId>(trial_fields, 2u),
        residual,
        opts);

    ASSERT_EQ(installed.jacobian_blocks.size(), 1u);
    ASSERT_EQ(installed.jacobian_blocks.front().size(), 2u);
    EXPECT_EQ(installed.jacobian_blocks.front()[0], nullptr);
    ASSERT_NE(installed.jacobian_blocks.front()[1], nullptr);
    EXPECT_TRUE(installed.jacobian_blocks.front()[1]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    EXPECT_EQ(def.cut_volumes.front().marker, marker);
    EXPECT_EQ(def.cut_volumes.front().side,
              svmp::FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(def.cut_volumes.front().test_field, u_field);
    EXPECT_EQ(def.cut_volumes.front().trial_field, phi_field);

    ASSERT_EQ(def.interface_faces.size(), 1u);
    EXPECT_EQ(def.interface_faces.front().marker, marker);
    EXPECT_EQ(def.interface_faces.front().test_field, u_field);
    EXPECT_EQ(def.interface_faces.front().trial_field, phi_field);
    EXPECT_EQ(def.interface_faces.front().kernel,
              def.cut_volumes.front().kernel);
}

// Under a cell-domain restriction with the level-set shape tangent, a residual
// with its own interface term on the restriction's marker registers each
// interface kernel once: the cell part goes to the cut volume, the interface
// part (form term and shape tangent) to the interface, never twice.
TEST(FormsInstaller, FormsInstaller_CellRestrictionRegistersEachInterfaceKernelOnce)
{
    for (const bool level_set_owns_residual : {false, true}) {
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        svmp::FE::systems::FESystem sys(mesh);
        const auto u_field =
            sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
        const auto phi_field =
            sys.addField(svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
        sys.addOperator("op");
        constexpr int marker = 94;
        sys.setFormInstallCellDomainRestrictions({svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_single_interface_registration"}});

        const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
        const auto v = svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
        const auto one = svmp::FE::forms::FormExpr::constant(1.0);
        svmp::FE::forms::BlockLinearForm residual(1);
        residual.setBlock(0, ((one + u * u) * v).dx() + ((one + u) * v).dI(marker));
        svmp::FE::systems::FormInstallOptions opts;
        const FieldId test_fields[] = {u_field};
        const FieldId both_trials[] = {u_field, phi_field};
        const FieldId phi_trial[] = {phi_field};
        (void)svmp::FE::systems::installCoupledResidual(
            sys, "op", std::span<const FieldId>(test_fields, 1u),
            level_set_owns_residual ? std::span<const FieldId>(phi_trial, 1u)
                                    : std::span<const FieldId>(both_trials, 2u),
            residual, opts);

        const auto& def = sys.operatorDefinition("op");
        ASSERT_FALSE(def.interface_faces.empty());
        for (std::size_t i = 0; i < def.interface_faces.size(); ++i) {
            const auto& a = def.interface_faces[i];
            EXPECT_EQ(a.marker, marker);
            for (std::size_t j = i + 1; j < def.interface_faces.size(); ++j) {
                const auto& b = def.interface_faces[j];
                EXPECT_FALSE(a.kernel == b.kernel && a.marker == b.marker && a.test_field == b.test_field &&
                             a.trial_field == b.trial_field)
                    << "interface kernel registered twice (terms " << i << " and " << j
                    << "), level-set owns the residual: " << level_set_owns_residual;
            }
        }
        // The shape tangent of the volume term still reaches the interface.
        EXPECT_TRUE(std::any_of(def.interface_faces.begin(), def.interface_faces.end(),
                                [&](const auto& term) { return term.trial_field == phi_field; }));
    }
}

TEST(FormsInstaller,
     FormsInstaller_CellRestrictionSkipsShapeTangentForPrescribedLevelSet)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "phi_prescribed",
            .space = space,
            .components = 1,
            .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
    sys.addOperator("op");

    constexpr int marker = 193;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_prescribed_level_set_fixed_geometry"}});

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, (u * v).dx());
    ASSERT_EQ(installed.jacobian_blocks.size(), 1u);
    ASSERT_EQ(installed.jacobian_blocks.front().size(), 1u);
    ASSERT_NE(installed.jacobian_blocks.front()[0], nullptr);

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    EXPECT_EQ(def.cut_volumes.front().marker, marker);
    EXPECT_EQ(def.cut_volumes.front().side,
              svmp::FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(def.cut_volumes.front().test_field, u_field);
    EXPECT_EQ(def.cut_volumes.front().trial_field, u_field);
    EXPECT_TRUE(def.interface_faces.empty());
}

TEST(FormsInstaller,
     FormsInstaller_ExplicitCutDomainSensitivityRejectsPrescribedLevelSet)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "phi_prescribed",
            .space = space,
            .components = 1,
            .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
    sys.addOperator("op");

    constexpr int marker = 194;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    svmp::FE::forms::BlockLinearForm residual(1);
    residual.setBlock(
        0,
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative));

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field, phi_field};
    try {
        (void)svmp::FE::systems::installCoupledResidual(
            sys,
            "op",
            std::span<const FieldId>(test_fields, 1u),
            std::span<const FieldId>(trial_fields, 2u),
            residual,
            opts);
        FAIL() << "Expected prescribed level-set shape sensitivity to be rejected";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("must be an unknown field"), std::string::npos);
    }
}

TEST(FormsInstaller,
     FormsInstaller_CutDomainSensitivityRejectsMissingLevelSetTrialField)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 195;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    svmp::FE::forms::BlockLinearForm residual(1);
    residual.setBlock(
        0,
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative));

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field};
    try {
        (void)svmp::FE::systems::installCoupledResidual(
            sys,
            "op",
            std::span<const FieldId>(test_fields, 1u),
            std::span<const FieldId>(trial_fields, 1u),
            residual,
            opts);
        FAIL() << "Expected missing level-set trial field to be rejected";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("trial field list"), std::string::npos);
    }
}

TEST(FormsInstaller,
     FormsInstaller_CutVolumeResidualAddsLevelSetShapeTangentInterfaceBlock)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 94;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    svmp::FE::forms::BlockLinearForm residual(1);
    residual.setBlock(
        0,
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative));

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field, phi_field};
    auto installed = svmp::FE::systems::installCoupledResidual(
        sys,
        "op",
        std::span<const FieldId>(test_fields, 1u),
        std::span<const FieldId>(trial_fields, 2u),
        residual,
        opts);

    ASSERT_EQ(installed.jacobian_blocks.size(), 1u);
    ASSERT_EQ(installed.jacobian_blocks.front().size(), 2u);
    ASSERT_NE(installed.jacobian_blocks.front()[0], nullptr);
    ASSERT_NE(installed.jacobian_blocks.front()[1], nullptr);
    EXPECT_TRUE(installed.jacobian_blocks.front()[1]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.cut_volumes.size(), 2u);
    const auto phi_cut = std::find_if(
        def.cut_volumes.begin(),
        def.cut_volumes.end(),
        [&](const auto& entry) {
            return entry.marker == marker &&
                   entry.side ==
                       svmp::FE::geometry::CutIntegrationSide::Negative &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_cut, def.cut_volumes.end());

    ASSERT_EQ(def.interface_faces.size(), 1u);
    EXPECT_EQ(def.interface_faces.front().marker, marker);
    EXPECT_EQ(def.interface_faces.front().test_field, u_field);
    EXPECT_EQ(def.interface_faces.front().trial_field, phi_field);
    EXPECT_EQ(def.interface_faces.front().kernel, phi_cut->kernel);
}

TEST(FormsInstaller,
     FormsInstaller_CutVolumeShapeTangentMergesExistingInterfaceMarkers)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int cut_marker = 96;
    constexpr int existing_interface_marker = 196;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    svmp::FE::forms::BlockLinearForm residual(1);
    residual.setBlock(
        0,
        (u * v).dCutVolume(cut_marker, svmp::FE::forms::CutVolumeSide::Negative) +
            (Real{0.25} * u * v).dI(existing_interface_marker));

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = cut_marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field, phi_field};
    auto installed = svmp::FE::systems::installCoupledResidual(
        sys,
        "op",
        std::span<const FieldId>(test_fields, 1u),
        std::span<const FieldId>(trial_fields, 2u),
        residual,
        opts);

    ASSERT_EQ(installed.jacobian_blocks.size(), 1u);
    ASSERT_EQ(installed.jacobian_blocks.front().size(), 2u);
    ASSERT_NE(installed.jacobian_blocks.front()[0], nullptr);
    ASSERT_NE(installed.jacobian_blocks.front()[1], nullptr);
    EXPECT_TRUE(installed.jacobian_blocks.front()[0]->hasInterfaceFace());
    EXPECT_TRUE(installed.jacobian_blocks.front()[1]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    std::vector<int> phi_interface_markers;
    for (const auto& entry : def.interface_faces) {
        if (entry.test_field == u_field && entry.trial_field == phi_field) {
            phi_interface_markers.push_back(entry.marker);
        }
    }
    std::sort(phi_interface_markers.begin(), phi_interface_markers.end());

    EXPECT_EQ(std::count(phi_interface_markers.begin(),
                         phi_interface_markers.end(),
                         cut_marker),
              1);
    EXPECT_TRUE(std::binary_search(phi_interface_markers.begin(),
                                   phi_interface_markers.end(),
                                   existing_interface_marker));

    const auto phi_cut = std::find_if(
        def.cut_volumes.begin(),
        def.cut_volumes.end(),
        [&](const auto& entry) {
            return entry.marker == cut_marker &&
                   entry.side ==
                       svmp::FE::geometry::CutIntegrationSide::Negative &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_cut, def.cut_volumes.end());

    const auto phi_interface = std::find_if(
        def.interface_faces.begin(),
        def.interface_faces.end(),
        [&](const auto& entry) {
            return entry.marker == cut_marker &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_interface, def.interface_faces.end());
    EXPECT_EQ(phi_interface->kernel, phi_cut->kernel);
}

TEST(FormsInstaller,
     FormsInstaller_InstallResidualFormCutDomainSensitivityRejectsMissingLevelSetTrialField)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 197;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto residual =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    try {
        (void)svmp::FE::systems::installResidualForm(
            sys, "op", u_field, u_field, residual, opts);
        FAIL() << "Expected missing level-set trial field to be rejected";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("trial field list"), std::string::npos);
    }
}

TEST(FormsInstaller,
     FormsInstaller_InstallResidualFormCutDomainSensitivityRegistersInterfaceDispatch)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 198;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto residual =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const auto installed = svmp::FE::systems::installResidualForm(
        sys, "op", u_field, phi_field, residual, opts);
    ASSERT_NE(installed, nullptr);
    EXPECT_TRUE(installed->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    const auto phi_interface = std::find_if(
        def.interface_faces.begin(),
        def.interface_faces.end(),
        [&](const auto& entry) {
            return entry.marker == marker &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_interface, def.interface_faces.end());

    const auto phi_cut = std::find_if(
        def.cut_volumes.begin(),
        def.cut_volumes.end(),
        [&](const auto& entry) {
            return entry.marker == marker &&
                   entry.side ==
                       svmp::FE::geometry::CutIntegrationSide::Negative &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_cut, def.cut_volumes.end());
    EXPECT_EQ(phi_interface->kernel, phi_cut->kernel);
}

TEST(FormsInstaller,
     FormsInstaller_LevelSetCutDomainSensitivityRejectsMismatchedSpaceMetadata)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto residual_space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);
    auto level_set_space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/2);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "u", .space = residual_space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "phi", .space = level_set_space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 188;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *residual_space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *residual_space, "v");
    const auto residual =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative,
            .level_set_space = spaceSignatureFor(*residual_space)});

    try {
        (void)svmp::FE::systems::installResidualForm(
            sys, "op", u_field, phi_field, residual, opts);
        FAIL() << "Expected mismatched level-set sensitivity space to be rejected";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("sensitivity space"), std::string::npos);
    }
}

TEST(FormsInstaller,
     FormsInstaller_MixedCutDomainSensitivityRejectsMissingLevelSetTrialField)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 97;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto residual =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field};
    try {
        (void)svmp::FE::systems::installCoupledResidualMixed(
            sys,
            "op",
            std::span<const FieldId>(test_fields, 1u),
            std::span<const FieldId>(trial_fields, 1u),
            residual,
            opts);
        FAIL() << "Expected missing level-set trial field to be rejected";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("trial field list"), std::string::npos);
    }
}

TEST(FormsInstaller,
     FormsInstaller_MixedCutVolumeResidualAddsLevelSetShapeTangentInterfaceBlock)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 95;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto residual =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const FieldId test_fields[] = {u_field};
    const FieldId trial_fields[] = {u_field, phi_field};
    auto installed = svmp::FE::systems::installCoupledResidualMixed(
        sys,
        "op",
        std::span<const FieldId>(test_fields, 1u),
        std::span<const FieldId>(trial_fields, 2u),
        residual,
        opts);

    ASSERT_EQ(installed.jacobian_blocks.size(), 1u);
    ASSERT_EQ(installed.jacobian_blocks.front().size(), 2u);
    ASSERT_NE(installed.jacobian_blocks.front()[1], nullptr);
    EXPECT_TRUE(installed.jacobian_blocks.front()[1]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.interface_faces.size(), 1u);
    EXPECT_EQ(def.interface_faces.front().marker, marker);
    EXPECT_EQ(def.interface_faces.front().test_field, u_field);
    EXPECT_EQ(def.interface_faces.front().trial_field, phi_field);
}

TEST(FormsInstaller,
     FormsInstaller_CellRestrictedCoupledResidualKeepsLevelSetShapeTangentInterfaces)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto w_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "w", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 205;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_cell_restricted_shape_tangent"}});

    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto w =
        svmp::FE::forms::FormExpr::stateField(w_field, *space, "w");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto q =
        svmp::FE::forms::FormExpr::testFunction(w_field, *space, "q");

    svmp::FE::forms::BlockLinearForm residual(2);
    residual.setBlock(0, (u * v).dx());
    residual.setBlock(1, (w * q).dx());

    const FieldId test_fields[] = {u_field, w_field};
    const FieldId trial_fields[] = {u_field, w_field, phi_field};
    auto installed = svmp::FE::systems::installCoupledResidual(
        sys,
        "op",
        std::span<const FieldId>(test_fields, 2u),
        std::span<const FieldId>(trial_fields, 3u),
        residual);

    ASSERT_EQ(installed.jacobian_blocks.size(), 2u);
    ASSERT_EQ(installed.jacobian_blocks[0].size(), 3u);
    ASSERT_EQ(installed.jacobian_blocks[1].size(), 3u);
    ASSERT_NE(installed.jacobian_blocks[0][2], nullptr);
    ASSERT_NE(installed.jacobian_blocks[1][2], nullptr);
    EXPECT_TRUE(installed.jacobian_blocks[0][2]->hasInterfaceFace());
    EXPECT_TRUE(installed.jacobian_blocks[1][2]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());

    int phi_interface_count = 0;
    for (const auto& entry : def.interface_faces) {
        if (entry.marker == marker && entry.trial_field == phi_field) {
            ++phi_interface_count;
            EXPECT_TRUE(entry.test_field == u_field || entry.test_field == w_field);
        }
    }
    EXPECT_EQ(phi_interface_count, 2);
}

TEST(FormsInstaller,
     FormsInstaller_CellRestrictedMixedResidualKeepsLevelSetShapeTangentInterfaces)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto w_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "w", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 206;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_cell_restricted_mixed_shape_tangent"}});

    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto w =
        svmp::FE::forms::FormExpr::stateField(w_field, *space, "w");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto q =
        svmp::FE::forms::FormExpr::testFunction(w_field, *space, "q");
    const auto residual = (u * v).dx() + (w * q).dx();

    const FieldId test_fields[] = {u_field, w_field};
    const FieldId trial_fields[] = {u_field, w_field, phi_field};
    auto installed = svmp::FE::systems::installCoupledResidualMixed(
        sys,
        "op",
        std::span<const FieldId>(test_fields, 2u),
        std::span<const FieldId>(trial_fields, 3u),
        residual);

    ASSERT_EQ(installed.jacobian_blocks.size(), 2u);
    ASSERT_EQ(installed.jacobian_blocks[0].size(), 3u);
    ASSERT_EQ(installed.jacobian_blocks[1].size(), 3u);
    ASSERT_NE(installed.jacobian_blocks[0][2], nullptr);
    ASSERT_NE(installed.jacobian_blocks[1][2], nullptr);
    EXPECT_TRUE(installed.jacobian_blocks[0][2]->hasInterfaceFace());
    EXPECT_TRUE(installed.jacobian_blocks[1][2]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());

    int phi_interface_count = 0;
    for (const auto& entry : def.interface_faces) {
        if (entry.marker == marker && entry.trial_field == phi_field) {
            ++phi_interface_count;
            EXPECT_TRUE(entry.test_field == u_field || entry.test_field == w_field);
        }
    }
    EXPECT_EQ(phi_interface_count, 2);
}

TEST(FormsInstaller, FormsInstaller_TimeDerivativeFieldsIncludeCutVolumeKernels)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 79;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u.dt(1) * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    const auto op_fields = sys.timeDerivativeFields("op");
    ASSERT_EQ(op_fields.size(), 1u);
    EXPECT_EQ(op_fields.front(), u_field);

    const auto all_fields = sys.timeDerivativeFields();
    ASSERT_EQ(all_fields.size(), 1u);
    EXPECT_EQ(all_fields.front(), u_field);
}

TEST(FormsInstaller, TimeDerivativeFieldsIncludeTransientFieldInsideFusedCoupledKernel)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);
    auto vector_space = std::make_shared<svmp::FE::spaces::ProductSpace>(
        scalar_space, /*components=*/3);

    svmp::FE::systems::FESystem sys(mesh);
    const auto phi_field = sys.addField(svmp::FE::systems::FieldSpec{
        .name = "phi", .space = scalar_space, .components = 1});
    const auto extension_field = sys.addField(svmp::FE::systems::FieldSpec{
        .name = "extension_velocity", .space = vector_space, .components = 3});
    sys.addOperator("op");

    const auto phi = svmp::FE::forms::FormExpr::stateField(
        phi_field, *scalar_space, "phi");
    const auto extension = svmp::FE::forms::FormExpr::stateField(
        extension_field, *vector_space, "extension_velocity");
    const auto eta = svmp::FE::forms::FormExpr::testFunction(
        phi_field, *scalar_space, "eta");
    const auto residual =
        (svmp::FE::forms::dt(phi) * eta +
         svmp::FE::forms::dot(extension, svmp::FE::forms::grad(phi)) * eta)
            .dx();

    svmp::FE::systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    install.extra_trial_fields.push_back(extension_field);
    const auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {phi_field}, residual, install);

    ASSERT_NE(installed.mixed_plan, nullptr);
    ASSERT_TRUE(installed.mixed_plan->usesMonolithicCellKernel());

    const auto op_fields = sys.timeDerivativeFields("op");
    ASSERT_EQ(op_fields.size(), 1u);
    EXPECT_EQ(op_fields.front(), phi_field);

    const auto all_fields = sys.timeDerivativeFields();
    ASSERT_EQ(all_fields.size(), 1u);
    EXPECT_EQ(all_fields.front(), phi_field);
}

// timeDerivativeFields() keeps its last result per operator (and for all
// operators) while the integrands it searched are unchanged.  A kernel added to
// an operator after a query, and an operator added after a query, must be
// seen by the next query.
TEST(FormsInstaller, TimeDerivativeFieldsFollowKernelsAndOperatorsAddedAfterAQuery)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    // `donor` has the same fields as `sys` and provides a transient kernel
    // that is added to `sys` after `sys` has answered queries.
    svmp::FE::systems::FESystem sys(mesh);
    svmp::FE::systems::FESystem donor(mesh);
    FieldId u_field = INVALID_FIELD_ID;
    FieldId w_field = INVALID_FIELD_ID;
    for (auto* system : {&sys, &donor}) {
        u_field = system->addField(svmp::FE::systems::FieldSpec{
            .name = "u", .space = space, .components = 1});
        w_field = system->addField(svmp::FE::systems::FieldSpec{
            .name = "w", .space = space, .components = 1});
        system->addOperator("op");
    }
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto w = svmp::FE::forms::FormExpr::stateField(w_field, *space, "w");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    (void)svmp::FE::systems::installFormulation(sys, "op", {u_field}, (u * v).dx());
    EXPECT_TRUE(sys.timeDerivativeFields("op").empty());
    EXPECT_TRUE(sys.timeDerivativeFields().empty());
    EXPECT_TRUE(sys.timeDerivativeFields("op").empty());
    EXPECT_TRUE(sys.timeDerivativeFields().empty());

    (void)svmp::FE::systems::installFormulation(
        donor, "op", {w_field}, (w.dt(1) * v).dx());
    const auto& donor_definition = donor.operatorDefinition("op");
    ASSERT_FALSE(donor_definition.cells.empty());
    for (const auto& term : donor_definition.cells) {
        sys.addCellKernel("op", term.test_field, term.trial_field, term.kernel);
    }
    EXPECT_EQ(sys.timeDerivativeFields("op"), std::vector<FieldId>{w_field});
    EXPECT_EQ(sys.timeDerivativeFields(), std::vector<FieldId>{w_field});
    EXPECT_EQ(sys.timeDerivativeFields("op"), std::vector<FieldId>{w_field});

    sys.addOperator("op2");
    EXPECT_TRUE(sys.timeDerivativeFields("op2").empty());
    (void)svmp::FE::systems::installFormulation(
        sys, "op2", {u_field}, (u.dt(1) * v).dx());
    EXPECT_EQ(sys.timeDerivativeFields("op"), std::vector<FieldId>{w_field});
    EXPECT_EQ(sys.timeDerivativeFields("op2"), std::vector<FieldId>{u_field});
    std::vector<FieldId> both{u_field, w_field};
    std::sort(both.begin(), both.end());
    EXPECT_EQ(sys.timeDerivativeFields(), both);
}

TEST(FormsInstaller, FormsInstaller_AssemblesCutVolumeKernelThroughSystem)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 78;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = Real{1.0} / Real{12.0};
    rule.volume_fraction = Real{0.5};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    constexpr Real expected_vector = Real{1.0} / Real{48.0};
    constexpr Real expected_matrix = Real{1.0} / Real{192.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_matrix, 1.0e-12);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_AssemblesSameBlockCutVolumeTermsInSinglePass)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 783;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form_a =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);
    const auto residual_form_b =
        (svmp::FE::forms::FormExpr::constant(2.0) * u * v)
            .dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed_a = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form_a);
    auto installed_b = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form_b);
    ASSERT_FALSE(installed_a.residual.empty());
    ASSERT_FALSE(installed_b.residual.empty());

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.cut_volumes.size(), 2u);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = Real{1.0} / Real{12.0};
    rule.volume_fraction = Real{0.5};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    constexpr Real expected_vector = Real{1.0} / Real{16.0};
    constexpr Real expected_matrix = Real{1.0} / Real{64.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_matrix, 1.0e-12);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_AssemblesMixedCutVolumeBlocksInSinglePass)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto p_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 784;
    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto p = svmp::FE::forms::FormExpr::trialFunction(*space, "p");
    const auto q = svmp::FE::forms::FormExpr::testFunction(*space, "q");

    svmp::FE::forms::BlockBilinearForm blocks(/*tests=*/2, /*trials=*/2);
    blocks.setBlock(
        0, 0,
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative));
    blocks.setBlock(
        1, 1,
        (svmp::FE::forms::FormExpr::constant(2.0) * p * q)
            .dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative));

    const std::array<FieldId, 2> fields = {u_field, p_field};
    const auto kernels =
        svmp::FE::systems::installResidualBlocks(sys, "op", fields, fields, blocks);
    ASSERT_EQ(kernels.size(), 2u);
    ASSERT_EQ(kernels[0].size(), 2u);
    ASSERT_NE(kernels[0][0], nullptr);
    ASSERT_EQ(kernels[0][1], nullptr);
    ASSERT_EQ(kernels[1][0], nullptr);
    ASSERT_NE(kernels[1][1], nullptr);

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.cut_volumes.size(), 2u);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = Real{1.0} / Real{12.0};
    rule.volume_fraction = Real{0.5};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 8);

    std::vector<Real> U(static_cast<std::size_t>(n_dofs), Real{0.0});
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;

    svmp::FE::assembly::DenseMatrixView out(n_dofs);
    out.zero();
    const auto result = sys.assemble(req, state, &out, nullptr);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    constexpr Real expected_u_block = Real{1.0} / Real{192.0};
    constexpr Real expected_p_block = Real{1.0} / Real{96.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_u_block, 1.0e-12);
            EXPECT_NEAR(out.getMatrixEntry(i + 4, j + 4), expected_p_block, 1.0e-12);
            EXPECT_NEAR(out.getMatrixEntry(i, j + 4), 0.0, 1.0e-12);
            EXPECT_NEAR(out.getMatrixEntry(i + 4, j), 0.0, 1.0e-12);
        }
    }
}

TEST(FormsInstaller,
     FormsInstaller_AssemblesTwoSidedGeneratedInterfaceTermThroughSystem)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 785;
    const auto u = svmp::FE::forms::TrialFunction(*space, "u");
    const auto v = svmp::FE::forms::TestFunction(*space, "v");
    const auto bilinear =
        (u.plus() * v.minus() +
         svmp::FE::forms::FormExpr::constant(2.0) * u.minus() * v.plus())
            .dI(marker);

    const std::array<FieldId, 1> fields = {u_field};
    const auto kernels = svmp::FE::systems::installMixedBilinear(
        sys, "op", fields, fields, bilinear);
    ASSERT_EQ(kernels.size(), 1u);
    ASSERT_EQ(kernels.front().size(), 1u);
    ASSERT_NE(kernels.front().front(), nullptr);

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.interface_faces.size(), 1u);
    EXPECT_EQ(def.interface_faces.front().marker, marker);
    ASSERT_TRUE(def.interface_faces.front().kernel);
    EXPECT_TRUE(def.interface_faces.front().kernel->requiresTwoSidedInterfaceFace());

    auto cut_context =
        std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    cut_context->addGeneratedInterfaceDomain(
        makeFormsInstallerReferencePlaneInterfaceDomain(marker));
    ASSERT_EQ(cut_context->generatedInterfaceTwoSidedBindingsForMarker(marker)
                  .size(),
              1u);
    ASSERT_TRUE(cut_context->generatedInterfaceTwoSidedBindingsForMarker(marker)
                    .front()
                    .complete());
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U(static_cast<std::size_t>(sys.dofHandler().getNumDofs()),
                        Real{0.0});
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;

    svmp::FE::assembly::DenseMatrixView out(sys.dofHandler().getNumDofs());
    out.zero();
    const auto result = sys.assemble(req, state, &out, nullptr);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.interface_faces_assembled, 1);

    const Real interface_measure = std::sqrt(Real{3.0}) / Real{8.0};
    const std::array<Real, 4> shape = {
        Real{0.5},
        Real{1.0} / Real{6.0},
        Real{1.0} / Real{6.0},
        Real{1.0} / Real{6.0},
    };
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            const auto expected =
                Real{3.0} * interface_measure *
                shape[static_cast<std::size_t>(i)] *
                shape[static_cast<std::size_t>(j)];
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected, 1.0e-12)
                << "entry (" << i << ", " << j << ")";
        }
    }
}

TEST(FormsInstaller,
     FormsInstaller_OrientsTwoSidedGeneratedInterfaceNormalsThroughSystem)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 786;
    const auto u = svmp::FE::forms::TrialFunction(*space, "u");
    const auto v = svmp::FE::forms::TestFunction(*space, "v");
    const auto n = svmp::FE::forms::FormExpr::normal();
    const auto bilinear =
        (n.minus().component(0) * u.minus() * v.minus() +
         n.plus().component(0) * u.plus() * v.plus())
            .dI(marker);

    const std::array<FieldId, 1> fields = {u_field};
    const auto kernels = svmp::FE::systems::installMixedBilinear(
        sys, "op", fields, fields, bilinear);
    ASSERT_EQ(kernels.size(), 1u);
    ASSERT_EQ(kernels.front().size(), 1u);
    ASSERT_NE(kernels.front().front(), nullptr);
    ASSERT_TRUE(kernels.front().front()->requiresTwoSidedInterfaceFace());

    auto cut_context =
        std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    cut_context->addGeneratedInterfaceDomain(
        makeFormsInstallerReferencePlaneInterfaceDomain(marker));
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U(static_cast<std::size_t>(sys.dofHandler().getNumDofs()),
                        Real{0.0});
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;

    svmp::FE::assembly::DenseMatrixView out(sys.dofHandler().getNumDofs());
    out.zero();
    const auto result = sys.assemble(req, state, &out, nullptr);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.interface_faces_assembled, 1);

    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), 0.0, 1.0e-12)
                << "entry (" << i << ", " << j << ")";
        }
    }
}

/**
 * The orientation of a two-sided generated rule (D70).  The reference plane
 * x + y + z = 1/2 of the single tetrahedron has the rule normal
 * n = (1, 1, 1)/sqrt(3), from the negative (minus) side to the positive
 * (plus) side.  normal().minus() is n and normal().plus() is -n, each the
 * outward normal of its side as on fitted interfaces and interior facets.
 *
 * - A velocity beta = n carries the negative side's state into the positive
 *   side, so inner(avg(beta), normal().minus()) = +1 and the fitted upwind
 *   selection, written for two side states 1 (minus) and 100 (plus), takes
 *   the upstream state 1: the matrix of (bn * c_up * u(-) v(-)) sums to
 *   |Gamma| bn c_up = |Gamma|.
 * - A field has one trace on both sides of a generated rule (the parent
 *   cell's), so jump(u) = 0 and upwindValue(u, beta) = u(-), and
 *   applyNitscheInterfacePoisson, whose every term holds jump(u) or jump(v),
 *   installs zero there.
 */
TEST(FormsInstaller, FormsInstaller_GeneratedTwoSidedRuleTakesTheOutwardNormalOfEachSide)
{
    using svmp::FE::forms::FormExpr;
    const Real interface_measure = std::sqrt(Real{3.0}) / Real{8.0};
    const Real s = Real{1.0} / std::sqrt(Real{3.0});
    const auto beta = svmp::FE::forms::as_vector(
        {FormExpr::constant(s), FormExpr::constant(s), FormExpr::constant(s)});
    const auto bn = svmp::FE::forms::inner(svmp::FE::forms::avg(beta), FormExpr::normal().minus());

    const auto fitted_upwind_flux =
        generatedReferencePlaneMatrix(788, [&](const FormExpr& u, const FormExpr& v, int marker) {
            const auto c_up = svmp::FE::forms::conditional(svmp::FE::forms::ge(bn, FormExpr::constant(0.0)),
                                                           FormExpr::constant(1.0), FormExpr::constant(100.0));
            return (bn * c_up * u.minus() * v.minus()).dI(marker);
        });
    EXPECT_NEAR(entrySum(fitted_upwind_flux), interface_measure, 1e-12)
        << "the fitted spelling selects the upstream state on a generated rule";

    const auto plus_normal =
        generatedReferencePlaneMatrix(792, [&](const FormExpr& u, const FormExpr& v, int marker) {
            return (svmp::FE::forms::inner(beta, FormExpr::normal().plus()) * u.plus() * v.plus()).dI(marker);
        });
    EXPECT_NEAR(entrySum(plus_normal), -interface_measure, 1e-12) << "normal().plus() is -n";

    const auto upwind = generatedReferencePlaneMatrix(789, [&](const FormExpr& u, const FormExpr& v, int marker) {
        return (svmp::FE::forms::upwindValue(u, beta) * v.minus()).dI(marker);
    });
    const auto minus_trace = generatedReferencePlaneMatrix(
        790, [&](const FormExpr& u, const FormExpr& v, int marker) { return (u.minus() * v.minus()).dI(marker); });
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            EXPECT_NEAR(upwind[i][j], minus_trace[i][j], 1e-14) << "entry (" << i << ", " << j << ")";
        }
    }
    EXPECT_NEAR(entrySum(minus_trace), interface_measure, 1e-12);

    const auto nitsche = generatedReferencePlaneMatrix(791, [&](const FormExpr& u, const FormExpr& v, int marker) {
        return svmp::FE::forms::interface::applyNitscheInterfacePoisson(
            (FormExpr::constant(0.0) * u.minus() * v.minus()).dI(marker), FormExpr::constant(1.0), u, v, marker);
    });
    for (const auto& row : nitsche) {
        for (const auto entry : row) {
            EXPECT_NEAR(entry, 0.0, 1e-14);
        }
    }
}

/**
 * On a two-sided generated rule a dI term without .plus(), jump() or avg()
 * belongs to the minus row and the minus-minus block only, and normal() of
 * such a term is the rule normal n (D70); so a term means the same alone and
 * beside a two-sided term in its kernel.  With e = n each matrix below sums
 * to |Gamma|, alone and with 0 * jump(u) v(-) in the kernel.
 */
TEST(FormsInstaller, FormsInstaller_GeneratedInterfaceTermDoesNotDependOnTheOtherTermsOfItsKernel)
{
    using svmp::FE::forms::FormExpr;
    const Real gamma = std::sqrt(Real{3.0}) / Real{8.0};
    const Real s = Real{1.0} / std::sqrt(Real{3.0});
    const auto e = svmp::FE::forms::as_vector({FormExpr::constant(s), FormExpr::constant(s), FormExpr::constant(s)});
    const auto n = FormExpr::normal();
    const auto with_jump = [](const FormExpr& term, const FormExpr& u, const FormExpr& v, int marker) {
        return term.dI(marker) + (FormExpr::constant(0.0) * svmp::FE::forms::jump(u) * v.minus()).dI(marker);
    };
    struct Case {
        const char* name;
        std::function<FormExpr(const FormExpr&, const FormExpr&)> term;
    };
    const std::vector<Case> cases{
        {"inner(e, n(-)) u(-) v(-)",
         [&](const FormExpr& u, const FormExpr& v) { return svmp::FE::forms::inner(e, n.minus()) * u.minus() * v.minus(); }},
        {"inner(e, n) u v", [&](const FormExpr& u, const FormExpr& v) { return svmp::FE::forms::inner(e, n) * u * v; }},
        {"u v", [](const FormExpr& u, const FormExpr& v) { return u * v; }},
    };
    int marker = 800;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const auto alone = generatedReferencePlaneMatrix(
            marker++, [&](const FormExpr& u, const FormExpr& v, int m) { return c.term(u, v).dI(m); });
        const auto mixed = generatedReferencePlaneMatrix(
            marker++, [&](const FormExpr& u, const FormExpr& v, int m) { return with_jump(c.term(u, v), u, v, m); });
        EXPECT_NEAR(entrySum(alone), gamma, 1e-12);
        EXPECT_NEAR(entrySum(mixed), gamma, 1e-12);
    }
}

/**
 * A generated rule is evaluated two-sided only on a marker where a dI term of
 * the kernel reads the plus side, decided before the two-sided binding is
 * required (D70): the jump on marker A does not ask marker B, a generated
 * interface without side volumes (no two-sided binding), for one.  The
 * kernel's u v on B sums to |Gamma|.
 */
TEST(FormsInstaller, FormsInstaller_GeneratedTwoSidedEvaluationIsDecidedPerMarker)
{
    using svmp::FE::forms::FormExpr;
    constexpr int marker_a = 810;
    constexpr int marker_b = 811;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    const auto u = svmp::FE::forms::TrialFunction(*space, "u");
    const auto v = svmp::FE::forms::TestFunction(*space, "v");
    const std::array<FieldId, 1> fields = {u_field};
    const auto form = (FormExpr::constant(0.0) * svmp::FE::forms::jump(u) * v.minus()).dI(marker_a) +
                      (u * v).dI(marker_b);
    const auto kernels = svmp::FE::systems::installMixedBilinear(sys, "op", fields, fields, form);
    ASSERT_EQ(kernels.size(), 1u);
    ASSERT_EQ(kernels[0].size(), 1u);
    ASSERT_NE(kernels[0][0], nullptr);
    EXPECT_TRUE(kernels[0][0]->requiresTwoSidedInterfaceFaceOnMarker(marker_a));
    EXPECT_FALSE(kernels[0][0]->requiresTwoSidedInterfaceFaceOnMarker(marker_b));

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    cut_context->addGeneratedInterfaceDomain(makeFormsInstallerReferencePlaneInterfaceDomain(marker_a));
    cut_context->addGeneratedInterfaceDomain(
        makeFormsInstallerReferencePlaneInterfaceDomain(marker_b, /*with_volume_regions=*/false));
    sys.setCutIntegrationContext(cut_context);
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    std::vector<Real> U(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), Real{0.0});
    svmp::FE::systems::SystemStateView state;
    state.u = U;
    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    svmp::FE::assembly::DenseMatrixView out(sys.dofHandler().getNumDofs());
    out.zero();
    const auto result = sys.assemble(req, state, &out, nullptr);
    ASSERT_TRUE(result.success) << result.error_message;
    Real total = 0.0;
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            total += out.getMatrixEntry(i, j);
        }
    }
    EXPECT_NEAR(total, std::sqrt(Real{3.0}) / Real{8.0}, 1e-12);
}

namespace {

enum class GeneratedKernelPath : std::uint8_t {
    ForwardAD,
    Symbolic,
    SymbolicWithADCheck,
    SymbolicJIT,
};

const char* generatedKernelPathName(GeneratedKernelPath path)
{
    switch (path) {
        case GeneratedKernelPath::ForwardAD:
            return "forward AD";
        case GeneratedKernelPath::Symbolic:
            return "symbolic tangent";
        case GeneratedKernelPath::SymbolicWithADCheck:
            return "symbolic tangent checked against AD";
        case GeneratedKernelPath::SymbolicJIT:
            return "compiled symbolic tangent";
    }
    return "?";
}

/// Row sums of the residual and block sums of its Jacobian, by field (a, b),
/// each divided by |Gamma|.
struct GeneratedTwoFieldSums {
    std::array<Real, 2> rows{};
    std::array<std::array<Real, 2>, 2> blocks{};
};

using TwoFieldResidual = std::function<svmp::FE::forms::FormExpr(
    const svmp::FE::forms::FormExpr& a, const svmp::FE::forms::FormExpr& b,
    const svmp::FE::forms::FormExpr& va, const svmp::FE::forms::FormExpr& vb, int marker)>;

/// The residual (0 a va + 0 b vb).dx() + form_of(a, b, va, vb, marker), a and
/// b P1 on the single tetrahedron at a = 2 and b = 5, installed on @p path
/// and assembled on the generated reference plane x + y + z = 1/2.
GeneratedTwoFieldSums generatedReferencePlaneTwoFieldSums(int marker,
                                                          GeneratedKernelPath path,
                                                          const TwoFieldResidual& form_of)
{
    using svmp::FE::forms::FormExpr;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    svmp::FE::systems::FESystem sys(mesh);
    const auto a_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "a", .space = space, .components = 1});
    const auto b_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "b", .space = space, .components = 1});
    sys.addOperator("op");
    const auto a = FormExpr::stateField(a_field, *space, "a");
    const auto b = FormExpr::stateField(b_field, *space, "b");
    const auto va = FormExpr::testFunction(a_field, *space, "va");
    const auto vb = FormExpr::testFunction(b_field, *space, "vb");
    const auto residual = (FormExpr::constant(0.0) * a * va).dx() + (FormExpr::constant(0.0) * b * vb).dx() +
                          form_of(a, b, va, vb, marker);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.use_symbolic_tangent = path != GeneratedKernelPath::ForwardAD;
    if (path == GeneratedKernelPath::SymbolicWithADCheck) {
        opts.compiler_options.geometry_tangent_path = svmp::FE::forms::GeometryTangentPath::SymbolicWithADCheck;
    }
    if (path == GeneratedKernelPath::SymbolicJIT) {
        opts.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
        opts.compiler_options.jit.enable = true;
    }
    (void)svmp::FE::systems::installFormulation(sys, "op", {a_field, b_field}, residual, opts);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    cut_context->addGeneratedInterfaceDomain(makeFormsInstallerReferencePlaneInterfaceDomain(marker));
    sys.setCutIntegrationContext(cut_context);
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    std::vector<Real> U(static_cast<std::size_t>(n_dofs), Real{0.0});
    const std::array<FieldId, 2> fields{a_field, b_field};
    const std::array<Real, 2> values{Real{2.0}, Real{5.0}};
    for (std::size_t f = 0; f < 2; ++f) {
        const auto offset = sys.fieldDofOffset(fields[f]);
        for (GlobalIndex i = 0; i < sys.fieldDofHandler(fields[f]).getNumDofs(); ++i) {
            U[static_cast<std::size_t>(offset + i)] = values[f];
        }
    }
    svmp::FE::systems::SystemStateView state;
    state.u = U;
    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;
    svmp::FE::assembly::DenseSystemView out(n_dofs);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    EXPECT_TRUE(result.success) << result.error_message;

    if (path == GeneratedKernelPath::SymbolicJIT) {
        const auto& def = sys.operatorDefinition("op");
        EXPECT_FALSE(def.interface_faces.empty());
        bool compiled_residual = false, compiled_tangent = false;
        for (const auto& term : def.interface_faces) {
            const auto* jit = dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(term.kernel.get());
            EXPECT_NE(jit, nullptr) << "interface kernel " << term.kernel->name();
            if (jit != nullptr) {
                EXPECT_TRUE(jit->isJITReady()) << jit->name();
                const auto domain = svmp::FE::forms::IntegralDomain::InterfaceFace;
                compiled_residual |= jit->hasCompiledResidualDispatch(domain, marker);
                compiled_tangent |= jit->hasCompiledTangentDispatch(domain, marker);
            }
        }
        EXPECT_TRUE(compiled_residual);
        EXPECT_TRUE(compiled_tangent);
    }

    const Real gamma = std::sqrt(Real{3.0}) / Real{8.0};
    GeneratedTwoFieldSums sums;
    for (std::size_t f = 0; f < 2; ++f) {
        const auto row_offset = sys.fieldDofOffset(fields[f]);
        const auto n_rows = sys.fieldDofHandler(fields[f]).getNumDofs();
        for (GlobalIndex i = 0; i < n_rows; ++i) {
            sums.rows[f] += out.getVectorEntry(row_offset + i) / gamma;
            for (std::size_t g = 0; g < 2; ++g) {
                const auto col_offset = sys.fieldDofOffset(fields[g]);
                for (GlobalIndex j = 0; j < sys.fieldDofHandler(fields[g]).getNumDofs(); ++j) {
                    sums.blocks[f][g] += out.getMatrixEntry(row_offset + i, col_offset + j) / gamma;
                }
            }
        }
    }
    return sums;
}

struct GeneratedTwoFieldCase {
    const char* name;
    TwoFieldResidual form_of;
    GeneratedTwoFieldSums expected;
};

/**
 * Terms on the reference plane whose rows and blocks are told apart by
 * restricting field a to the minus side and field b to the plus side, so the
 * blocks (a, a), (a, b), (b, a), (b, b) are the minus-minus, minus-plus,
 * plus-minus and plus-plus blocks.  With e = n (the rule normal) and
 * k = inner(e, n(-)) = +1:
 *
 * - k (a(-) - 2 b(+)) (va(-) + 3 vb(+)): rows k (2 - 10) (1, 3) and blocks
 *   k (1, -2; 3, -6), each signed by its side.
 * - the same with the one-sided inner(e, n) a va, which adds to the minus
 *   row and the minus-minus block only, with n the rule normal.
 * - inner(e, n(+)) b(+) vb(+): n(+) = -n.
 * - k (a - b(+)) va, factored or expanded: k a va contributes on the
 *   minus side; -k b(+) va contributes on both test sides, giving
 *   2 - 2*5 = -8 with derivatives 1 and -2.
 * - Stating both terms two-sided gives 2*(2 - 5) = -6 with derivatives 2 and -2.
 */
std::vector<GeneratedTwoFieldCase> generatedTwoFieldCases()
{
    using svmp::FE::forms::FormExpr;
    const Real s = Real{1.0} / std::sqrt(Real{3.0});
    const auto e = svmp::FE::forms::as_vector({FormExpr::constant(s), FormExpr::constant(s), FormExpr::constant(s)});
    const auto n = FormExpr::normal();
    const auto k = svmp::FE::forms::inner(e, n.minus());
    const auto signed_blocks = [k](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr& vb,
                                   int marker) {
        return (k * (a.minus() - FormExpr::constant(2.0) * b.plus()) *
                (va.minus() + FormExpr::constant(3.0) * vb.plus()))
            .dI(marker);
    };
    return {
        // One generated parent supplies the same state a=2 on both sides.
        // A bare va contributes to both test rows, which share the same DOFs.
        {"scalar jump and average of single continuous fields",
         [](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr& vb, int marker) {
             namespace bc = svmp::FE::forms::bc;
             const auto jump = bc::applyInterfaceScalarTrace(a, bc::ScalarTraceOperator::Identity,
                                                              bc::InterfaceTraceReduction::Jump);
             const auto average = bc::applyInterfaceScalarTrace(b, bc::ScalarTraceOperator::Identity,
                                                                 bc::InterfaceTraceReduction::Average);
             return (jump * va + average * vb).dI(marker);
         }, {{0.0, 10.0}, {{{0.0, 0.0}, {0.0, 2.0}}}}},
        {"normal jump of a single continuous field",
         [=](const FormExpr& a, const FormExpr&, const FormExpr& va, const FormExpr&, int marker) {
             return (svmp::FE::forms::bc::interfaceNormalComponent(
                         a * e, svmp::FE::forms::bc::InterfaceTraceReduction::Jump) * va).dI(marker);
         }, {}},
        {"normal average of a single continuous field",
         [=](const FormExpr& a, const FormExpr&, const FormExpr& va, const FormExpr&, int marker) {
             return (svmp::FE::forms::bc::interfaceNormalComponent(
                         a * e, svmp::FE::forms::bc::InterfaceTraceReduction::Average) * va).dI(marker);
         }, {{4.0, 0.0}, {{{2.0, 0.0}, {0.0, 0.0}}}}},
        {"two-sided blocks", signed_blocks, {{-8.0, -24.0}, {{{1.0, -2.0}, {3.0, -6.0}}}}},
        {"two-sided blocks with a one-sided term",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr& vb, int marker) {
             return signed_blocks(a, b, va, vb, marker) + (svmp::FE::forms::inner(e, n) * a * va).dI(marker);
         },
         {{-6.0, -24.0}, {{{2.0, -2.0}, {3.0, -6.0}}}}},
        {"plus normal",
         [=](const FormExpr&, const FormExpr& b, const FormExpr&, const FormExpr& vb, int marker) {
             return (svmp::FE::forms::inner(e, n.plus()) * b.plus() * vb.plus()).dI(marker);
         },
         {{0.0, -5.0}, {{{0.0, 0.0}, {0.0, -1.0}}}}},
        {"factored difference",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr&, int marker) {
             return (k * (a - b.plus()) * va).dI(marker);
         },
         {{-8.0, 0.0}, {{{1.0, -2.0}, {0.0, 0.0}}}}},
        {"expanded difference",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr&, int marker) {
             return (k * a * va - k * b.plus() * va).dI(marker);
         },
         {{-8.0, 0.0}, {{{1.0, -2.0}, {0.0, 0.0}}}}},
        {"two factored differences",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr& vb, int marker) {
             return (k * (a - b.plus()) * (va + vb.plus())).dI(marker);
         },
         {{-8.0, -3.0}, {{{1.0, -2.0}, {1.0, -1.0}}}}},
        {"contraction of packed components",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr&, int marker) {
             const auto z = FormExpr::constant(0);
             return (FormExpr::asVector({a, b.plus(), z}).inner(FormExpr::asVector({k, -k, z})) * va).dI(marker);
         },
         {{-8.0, 0.0}, {{{1.0, -2.0}, {0.0, 0.0}}}}},
        {"nonlinear coefficient using both traces",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr&, int marker) {
             return ((a + b.plus()).log() * va).dI(marker);
         },
         {{2 * std::log(7.0), 0.0}, {{{2.0 / 7, 2.0 / 7}, {0.0, 0.0}}}}},
        {"difference explicitly evaluated on both test sides",
         [=](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr&, int marker) {
             return (k * (a - b.plus()) * va).dI(marker).withTwoSidedTerms();
         },
         {{-6.0, 0.0}, {{{2.0, -2.0}, {0.0, 0.0}}}}},
    };
}

void expectGeneratedTwoFieldSums(const GeneratedTwoFieldSums& got, const GeneratedTwoFieldSums& expected)
{
    for (std::size_t f = 0; f < 2; ++f) {
        EXPECT_NEAR(got.rows[f], expected.rows[f], 1e-11) << "row of field " << (f == 0 ? "a" : "b");
        for (std::size_t g = 0; g < 2; ++g) {
            EXPECT_NEAR(got.blocks[f][g], expected.blocks[f][g], 1e-11)
                << "block (" << (f == 0 ? "a" : "b") << ", " << (g == 0 ? "a" : "b") << ")";
        }
    }
}

/**
 * Raw DG upwinding between two fields, a on the minus side and b on the plus
 * side: the flux bn c_up, bn = inner(avg(beta), n(-)), c_up = a(-) where
 * bn >= 0 and b(+) otherwise, leaves the minus row and enters the plus row.
 * beta = n carries a (= 2) across: rows (2, -2), blocks (1, 0; -1, 0);
 * beta = -n carries b (= 5) back: rows (-5, 5), blocks (0, -1; 0, 1).
 */
std::vector<GeneratedTwoFieldCase> generatedRawUpwindCases()
{
    using svmp::FE::forms::FormExpr;
    std::vector<GeneratedTwoFieldCase> out;
    for (const Real sign : {Real{1.0}, Real{-1.0}}) {
        const Real s = sign / std::sqrt(Real{3.0});
        const auto beta =
            svmp::FE::forms::as_vector({FormExpr::constant(s), FormExpr::constant(s), FormExpr::constant(s)});
        const auto form_of = [beta](const FormExpr& a, const FormExpr& b, const FormExpr& va, const FormExpr& vb,
                                    int marker) {
            const auto bn = svmp::FE::forms::inner(svmp::FE::forms::avg(beta), FormExpr::normal().minus());
            const auto c_up =
                svmp::FE::forms::conditional(svmp::FE::forms::ge(bn, FormExpr::constant(0.0)), a.minus(), b.plus());
            return (bn * c_up * va.minus()).dI(marker) - (bn * c_up * vb.plus()).dI(marker);
        };
        if (sign > 0.0) {
            out.push_back({"beta = n", form_of, {{2.0, -2.0}, {{{1.0, 0.0}, {-1.0, 0.0}}}}});
        } else {
            out.push_back({"beta = -n", form_of, {{-5.0, 5.0}, {{{0.0, -1.0}, {0.0, 1.0}}}}});
        }
    }
    return out;
}

} // namespace

TEST(FormsInstaller, FormsInstaller_GeneratedTwoFieldRowsAndBlocksAreSignedBySide)
{
    int marker = 820;
    for (const auto path :
         {GeneratedKernelPath::ForwardAD, GeneratedKernelPath::Symbolic, GeneratedKernelPath::SymbolicWithADCheck}) {
        for (const auto& c : generatedTwoFieldCases()) {
            SCOPED_TRACE(std::string(c.name) + " (" + generatedKernelPathName(path) + ")");
            expectGeneratedTwoFieldSums(generatedReferencePlaneTwoFieldSums(marker++, path, c.form_of), c.expected);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_GeneratedTwoFieldRowsAndBlocksAreSignedBySideInCompiledKernels)
{
    requireLLVMJITOrSkip();
    int marker = 840;
    for (const auto& c : generatedTwoFieldCases()) {
        SCOPED_TRACE(c.name);
        expectGeneratedTwoFieldSums(
            generatedReferencePlaneTwoFieldSums(marker++, GeneratedKernelPath::SymbolicJIT, c.form_of), c.expected);
    }
}

TEST(FormsInstaller, FormsInstaller_GeneratedRawUpwindTakesTheUpstreamFieldOfTwo)
{
    int marker = 860;
    for (const auto path : {GeneratedKernelPath::ForwardAD, GeneratedKernelPath::Symbolic}) {
        for (const auto& c : generatedRawUpwindCases()) {
            SCOPED_TRACE(std::string(c.name) + " (" + generatedKernelPathName(path) + ")");
            expectGeneratedTwoFieldSums(generatedReferencePlaneTwoFieldSums(marker++, path, c.form_of), c.expected);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_GeneratedRawUpwindTakesTheUpstreamFieldOfTwoInCompiledKernels)
{
    requireLLVMJITOrSkip();
    int marker = 870;
    for (const auto& c : generatedRawUpwindCases()) {
        SCOPED_TRACE(c.name);
        expectGeneratedTwoFieldSums(
            generatedReferencePlaneTwoFieldSums(marker++, GeneratedKernelPath::SymbolicJIT, c.form_of), c.expected);
    }
}

TEST(FormsInstaller,
     FormsInstaller_ComplementaryActiveInactiveScalarModulesAssembleGeneratedDomains)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto active_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "active_scalar", .space = space, .components = 1});
    const auto inactive_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "inactive_scalar", .space = space, .components = 1});
    sys.addOperator("coupled_domains");

    constexpr int marker = 787;
    {
        auto scope = sys.scopedFormInstallCellDomainRestrictions({
            svmp::FE::systems::FESystem::FormCellDomainRestriction{
                .interface_marker = marker,
                .side = svmp::FE::geometry::CutIntegrationSide::Negative,
                .diagnostic = "active_scalar_negative"}});
        const auto u =
            svmp::FE::forms::FormExpr::stateField(active_field, *space, "u");
        const auto v =
            svmp::FE::forms::FormExpr::testFunction(active_field, *space, "v");
        (void)svmp::FE::systems::installFormulation(
            sys, "coupled_domains", {active_field}, (u * v).dx());
    }
    {
        auto scope = sys.scopedFormInstallCellDomainRestrictions({
            svmp::FE::systems::FESystem::FormCellDomainRestriction{
                .interface_marker = marker,
                .side = svmp::FE::geometry::CutIntegrationSide::Positive,
                .diagnostic = "inactive_scalar_positive"}});
        const auto w =
            svmp::FE::forms::FormExpr::stateField(inactive_field, *space, "w");
        const auto q =
            svmp::FE::forms::FormExpr::testFunction(inactive_field, *space, "q");
        (void)svmp::FE::systems::installFormulation(
            sys, "coupled_domains", {inactive_field}, (w * q).dx());
    }

    const auto u =
        svmp::FE::forms::FormExpr::stateField(active_field, *space, "u");
    const auto w =
        svmp::FE::forms::FormExpr::stateField(inactive_field, *space, "w");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(active_field, *space, "v");
    const auto q =
        svmp::FE::forms::FormExpr::testFunction(inactive_field, *space, "q");
    svmp::FE::forms::BlockLinearForm interface_coupling(/*tests=*/2);
    interface_coupling.setBlock(0, (w * v).dI(marker));
    interface_coupling.setBlock(1, (u * q).dI(marker));
    const std::array<FieldId, 2> fields = {active_field, inactive_field};
    (void)svmp::FE::systems::installCoupledResidual(
        sys, "coupled_domains", fields, fields, interface_coupling);

    const auto& def = sys.operatorDefinition("coupled_domains");
    ASSERT_EQ(def.cut_volumes.size(), 2u);
    const auto has_cut_volume =
        [&](FieldId field, svmp::FE::geometry::CutIntegrationSide side) {
            return std::any_of(
                def.cut_volumes.begin(),
                def.cut_volumes.end(),
                [&](const auto& entry) {
                    return entry.marker == marker &&
                           entry.side == side &&
                           entry.test_field == field &&
                           entry.trial_field == field &&
                           entry.kernel != nullptr;
                });
        };
    EXPECT_TRUE(has_cut_volume(active_field, svmp::FE::geometry::CutIntegrationSide::Negative));
    EXPECT_TRUE(has_cut_volume(inactive_field, svmp::FE::geometry::CutIntegrationSide::Positive));
    ASSERT_FALSE(def.interface_faces.empty());

    auto cut_context =
        std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    cut_context->addGeneratedInterfaceDomain(
        makeFormsInstallerReferencePlaneInterfaceDomain(marker));
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 8);
    std::vector<Real> U(static_cast<std::size_t>(n_dofs), Real{0.0});
    for (GlobalIndex i = 0; i < 4; ++i) {
        U[static_cast<std::size_t>(i)] = Real{1.0};
        U[static_cast<std::size_t>(i + 4)] = Real{2.0};
    }
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "coupled_domains";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(n_dofs);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_EQ(result.interface_faces_assembled, 2);

    Real active_residual_sum = Real{0.0};
    Real inactive_residual_sum = Real{0.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        active_residual_sum += out.getVectorEntry(i);
        inactive_residual_sum += out.getVectorEntry(i + 4);
    }
    EXPECT_GT(active_residual_sum, Real{0.05});
    EXPECT_GT(inactive_residual_sum, Real{0.10});

    bool has_cross_coupling = false;
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 4; j < 8; ++j) {
            has_cross_coupling =
                has_cross_coupling ||
                std::abs(out.getMatrixEntry(i, j)) > Real{1.0e-14} ||
                std::abs(out.getMatrixEntry(j, i)) > Real{1.0e-14};
        }
    }
    EXPECT_TRUE(has_cross_coupling);

    svmp::FE::systems::AssemblyRequest vector_req;
    vector_req.op = "coupled_domains";
    vector_req.want_vector = true;
    constexpr Real eps = Real{1.0e-6};
    for (GlobalIndex j = 0; j < n_dofs; ++j) {
        auto plus = U;
        auto minus = U;
        plus[static_cast<std::size_t>(j)] += eps;
        minus[static_cast<std::size_t>(j)] -= eps;

        svmp::FE::systems::SystemStateView plus_state;
        plus_state.u = plus;
        svmp::FE::systems::SystemStateView minus_state;
        minus_state.u = minus;

        svmp::FE::assembly::DenseSystemView residual_plus(n_dofs);
        residual_plus.zero();
        const auto plus_result =
            sys.assemble(vector_req, plus_state, nullptr, &residual_plus);
        ASSERT_TRUE(plus_result.success) << plus_result.error_message;

        svmp::FE::assembly::DenseSystemView residual_minus(n_dofs);
        residual_minus.zero();
        const auto minus_result =
            sys.assemble(vector_req, minus_state, nullptr, &residual_minus);
        ASSERT_TRUE(minus_result.success) << minus_result.error_message;

        for (GlobalIndex i = 0; i < n_dofs; ++i) {
            const Real finite_difference =
                (residual_plus.getVectorEntry(i) -
                 residual_minus.getVectorEntry(i)) /
                (Real{2.0} * eps);
            EXPECT_NEAR(out.getMatrixEntry(i, j),
                        finite_difference,
                        Real{2.5e-9})
                << "row=" << i << " col=" << j;
        }
    }
}

TEST(FormsInstaller, FormsInstaller_AssemblesJITCutVolumeKernelThroughSystem)
{
    requireLLVMJITOrSkip();

    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 80;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    opts.compiler_options.jit.enable = true;
    opts.compiler_options.jit.vectorize = true;
    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form, opts);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = Real{1.0} / Real{12.0};
    rule.volume_fraction = Real{0.5};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    const auto* jit = dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(
        def.cut_volumes.front().kernel.get());
    ASSERT_NE(jit, nullptr);
    EXPECT_TRUE(jit->isJITReady());

    constexpr Real expected_vector = Real{1.0} / Real{48.0};
    constexpr Real expected_matrix = Real{1.0} / Real{192.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_matrix, 1.0e-12);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_AssemblesJITSymbolicNonlinearCutVolumeTangentThroughSystem)
{
    requireLLVMJITOrSkip();

    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 81;
    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        ((u * u + Real{0.25} * u) * v)
            .dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    opts.compiler_options.jit.enable = true;
    opts.compiler_options.jit.vectorize = true;
    opts.compiler_options.use_symbolic_tangent = true;
    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form, opts);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = Real{1.0} / Real{12.0};
    rule.volume_fraction = Real{0.5};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    const auto* jit = dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(
        def.cut_volumes.front().kernel.get());
    ASSERT_NE(jit, nullptr);
    EXPECT_TRUE(jit->isJITReady());
    EXPECT_TRUE(jit->hasCompiledTangentDispatch(
        svmp::FE::forms::IntegralDomain::CutVolume, marker));

    constexpr Real expected_vector = Real{1.25} / Real{48.0};
    constexpr Real expected_matrix = Real{2.25} / Real{192.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_matrix, 1.0e-12);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_AssemblesUnspecializedHighQPCutVolumeJITKernel)
{
    requireLLVMJITOrSkip();

    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 82;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative) +
        (Real{0.5} * u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    opts.compiler_options.jit.enable = true;
    opts.compiler_options.jit.vectorize = true;
    opts.compiler_options.jit.specialization.enable = true;
    opts.compiler_options.jit.specialization.max_specialized_n_qpts = 4;
    opts.compiler_options.jit.specialization.text_budget_bytes = 1;
    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form, opts);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = Real{1.0} / Real{12.0};
    rule.volume_fraction = Real{0.5};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    constexpr std::size_t n_qpts = 2048;
    rule.points.reserve(n_qpts);
    for (std::size_t q = 0; q < n_qpts; ++q) {
        rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
            .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
            .weight = rule.measure / static_cast<Real>(n_qpts),
        });
    }

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    const auto& def = sys.operatorDefinition("op");
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    const auto* jit = dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(
        def.cut_volumes.front().kernel.get());
    ASSERT_NE(jit, nullptr);
    EXPECT_TRUE(jit->isJITReady());

    constexpr Real expected_vector = Real{1.5} / Real{48.0};
    constexpr Real expected_matrix = Real{1.5} / Real{192.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::isfinite(static_cast<double>(out.getVectorEntry(i))));
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-11);
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_TRUE(std::isfinite(static_cast<double>(out.getMatrixEntry(i, j))));
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_matrix, 1.0e-11);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_FullSideCutVolumeUsesCellQuadrature)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 79;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = rule.parent_measure;
    rule.volume_fraction = Real{1.0};
    rule.full_cell_equivalent = true;
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{0.1}, Real{0.2}, Real{0.3}, Real{0.4}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    const auto u_trial = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto mass = assembleBilinear((u_trial * v).dx(), *space, *space, *mesh);
    for (GlobalIndex i = 0; i < 4; ++i) {
        Real expected_vector = Real{0.0};
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), mass.getMatrixEntry(i, j), 1.0e-12);
            expected_vector += mass.getMatrixEntry(i, j) * U[static_cast<std::size_t>(j)];
        }
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
    }
}

TEST(FormsInstaller,
     FormsInstaller_RevisionBoundFullSideCutVolumeUsesCellQuadrature)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 82;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context =
        std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    const auto snapshot =
        makeFormsInstallerFullNegativeSnapshot(*mesh, marker, u_field);
    ASSERT_NE(snapshot, nullptr);
    ASSERT_NE(snapshot->revision().snapshot_revision_key, 0u);
    cut_context->addLevelSetGeometrySnapshot(
        snapshot,
        svmp::FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(cut_context->levelSetGeometrySnapshotRevisionForMarker(marker),
              snapshot->revision().snapshot_revision_key);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    // The snapshot's one-point region rule describes the whole cell; the cell's
    // own rule integrates the mass matrix exactly (the one-point rule would give
    // 1/96 in every entry).
    const auto u_trial = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto mass = assembleBilinear((u_trial * v).dx(), *space, *space, *mesh);
    for (GlobalIndex i = 0; i < 4; ++i) {
        Real expected_vector = Real{0.0};
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), mass.getMatrixEntry(i, j), 1.0e-12);
            expected_vector += mass.getMatrixEntry(i, j) * U[static_cast<std::size_t>(j)];
        }
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
    }
}

TEST(FormsInstaller,
     FormsInstaller_RejectsOrphanRevisionBoundFullSideCutVolume)
{
    auto mesh =
        std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 83;
    constexpr std::uint64_t orphan_snapshot_revision = 9001u;
    const auto u =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker,
                           svmp::FE::forms::CutVolumeSide::Negative);
    (void)svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);

    auto cut_context =
        std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = rule.parent_measure;
    rule.volume_fraction = Real{1.0};
    rule.full_cell_equivalent = true;
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.provenance.level_set_snapshot_revision_key =
        orphan_snapshot_revision;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.level_set_snapshot_revision_key = orphan_snapshot_revision;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.setCutIntegrationContext(cut_context);

    std::vector<Real> U(4u, Real{1.0});
    svmp::FE::systems::SystemStateView state;
    state.u = U;
    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;
    svmp::FE::assembly::DenseSystemView out(4);

    EXPECT_THROW((void)sys.assemble(req, state, &out, &out),
                 std::invalid_argument);
    RecordProperty("orphan_snapshot_rejected", 1);
}

TEST(FormsInstaller, FormsInstaller_UnflaggedFullMeasureCutVolumeUsesRulePoints)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 81;
    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    auto installed = svmp::FE::systems::installFormulation(
        sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    auto cut_context = std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Volume;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.measure = rule.parent_measure;
    rule.volume_fraction = Real{1.0};
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.25}, Real{0.25}, Real{0.25}}},
        .weight = rule.measure,
    });

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.side = svmp::FE::geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = rule.volume_fraction;
    cut_context->addGeneratedVolumeRule(marker, metadata, rule);
    sys.setCutIntegrationContext(cut_context);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {Real{1.0}, Real{1.0}, Real{1.0}, Real{1.0}};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    const auto result = sys.assemble(req, state, &out, &out);
    ASSERT_TRUE(result.success) << result.error_message;
    EXPECT_EQ(result.elements_assembled, 1);

    constexpr Real expected_matrix = Real{1.0} / Real{96.0};
    constexpr Real expected_vector = Real{1.0} / Real{24.0};
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), expected_vector, 1.0e-12);
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected_matrix, 1.0e-12);
        }
    }
}

TEST(FormsInstaller, InstallFormulationWithMetadata_CapturesInstalledRecord)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto a_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "a", .space = space, .components = 1});
    const auto b_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "b", .space = space, .components = 1});
    sys.addOperator("op");

    const auto a = svmp::FE::forms::FormExpr::stateField(a_field, *space, "a");
    const auto wa = svmp::FE::forms::FormExpr::testFunction(a_field, *space, "wa");
    const auto wb = svmp::FE::forms::FormExpr::testFunction(b_field, *space, "wb");
    const auto residual = (a * wa).dx() + (a * wb).ds(5);

    svmp::FE::analysis::FormAnalysisBridgeOptions metadata_options;
    metadata_options.contribution_name = "generic_boundary_coupling";
    metadata_options.origin = "FormsInstallerTest";
    metadata_options.system_name = "shared_system";

    const auto installed = svmp::FE::systems::installFormulationWithMetadata(
        sys,
        "op",
        {a_field, b_field},
        residual,
        svmp::FE::systems::FormInstallOptions{},
        metadata_options);

    ASSERT_NE(installed.kernels.mixed_plan, nullptr);

    const auto& metadata = installed.analysis;
    EXPECT_EQ(metadata.contribution_name, "generic_boundary_coupling");
    EXPECT_TRUE(metadata.contribution_name_explicit);
    EXPECT_EQ(metadata.origin, "FormsInstallerTest");
    EXPECT_EQ(metadata.system_name, "shared_system");
    EXPECT_EQ(metadata.operator_tag, "op");
    ASSERT_EQ(metadata.installed_fields.size(), 2u);
    EXPECT_EQ(metadata.installed_fields[0], a_field);
    EXPECT_EQ(metadata.installed_fields[1], b_field);

    const auto* a_state = findBridgeTerminal(
        metadata.terminals,
        svmp::FE::analysis::FormTerminalKind::StateField,
        a_field);
    ASSERT_NE(a_state, nullptr);
    ASSERT_TRUE(a_state->graph_variable.has_value());
    EXPECT_EQ(*a_state->graph_variable,
              svmp::FE::analysis::VariableKey::field(a_field));

    const auto* b_test = findBridgeTerminal(
        metadata.terminals,
        svmp::FE::analysis::FormTerminalKind::TestField,
        b_field);
    ASSERT_NE(b_test, nullptr);
    EXPECT_EQ(b_test->domain, svmp::FE::analysis::DomainKind::Boundary);
    EXPECT_EQ(b_test->boundary_marker, 5);

    const auto block_it = std::find_if(
        metadata.installed_blocks.begin(),
        metadata.installed_blocks.end(),
        [a_field, b_field](const auto& block) {
            return block.residual_row ==
                       svmp::FE::analysis::VariableKey::field(b_field) &&
                   block.dependency ==
                       svmp::FE::analysis::VariableKey::field(a_field);
        });
    ASSERT_NE(block_it, metadata.installed_blocks.end());
    EXPECT_TRUE(block_it->has_matrix);
    EXPECT_TRUE(block_it->has_vector);
    ASSERT_FALSE(block_it->domains.empty());
    EXPECT_EQ(block_it->domains[0], svmp::FE::analysis::DomainKind::Boundary);

    EXPECT_TRUE(svmp::FE::analysis::bridgeFeatureAvailable(
        metadata, svmp::FE::analysis::FormBridgeFeature::ContributionIdentity));
    EXPECT_TRUE(svmp::FE::analysis::bridgeFeatureAvailable(
        metadata, svmp::FE::analysis::FormBridgeFeature::OwningSystem));
    EXPECT_TRUE(svmp::FE::analysis::bridgeFeatureAvailable(
        metadata, svmp::FE::analysis::FormBridgeFeature::InstalledBlocks));
}

TEST(FormsInstaller, FormsInstaller_InstallFormulation_AffineWithRHS)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto one = svmp::FE::forms::FormExpr::constant(1.0);

    // Residual: ∫ u v dx - ∫ 1 * v dx
    const auto residual_form = (u * v - one * v).dx();

    auto installed = svmp::FE::systems::installFormulation(sys, "op", {u_field}, residual_form);
    ASSERT_FALSE(installed.residual.empty());
    ASSERT_NE(installed.residual[0], nullptr);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    std::vector<Real> U = {0.1, 0.2, 0.3, 0.4};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(4);
    out.zero();
    (void)sys.assemble(req, state, &out, &out);

    // Use trialFunction for the verification helper (assembleBilinear requires it).
    const auto u_trial = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto mass = assembleBilinear((u_trial * v).dx(), *space, *space, *mesh);
    const auto rhs = assembleLinear((-one * v).dx(), *space, *mesh);

    for (GlobalIndex i = 0; i < 4; ++i) {
        // Matrix matches mass.
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), mass.getMatrixEntry(i, j), 1e-12);
        }

        // Vector matches mass*U + rhs.
        Real expected = rhs.getVectorEntry(i);
        for (GlobalIndex j = 0; j < 4; ++j) {
            expected += mass.getMatrixEntry(i, j) * U[static_cast<std::size_t>(j)];
        }
        EXPECT_NEAR(out.getVectorEntry(i), expected, 1e-12);
    }
}

TEST(FormsInstaller, OperatorMatrixStateIndependenceDetectedFromInstalledForms)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem affine_sys(mesh);
    const auto affine_u =
        affine_sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    affine_sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::stateField(affine_u, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto affine_residual = inner(grad(u), grad(v)).dx();
    (void)svmp::FE::systems::installFormulation(affine_sys, "op", {affine_u}, affine_residual);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    affine_sys.setup({}, inputs);
    EXPECT_TRUE(affine_sys.operatorMatrixStateIndependent("op"));

    svmp::FE::systems::FESystem nonlinear_sys(mesh);
    const auto nonlinear_u =
        nonlinear_sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    nonlinear_sys.addOperator("op");

    const auto u_nl = svmp::FE::forms::FormExpr::stateField(nonlinear_u, *space, "u");
    const auto v_nl = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto nonlinear_residual = (u_nl * u_nl * v_nl).dx();
    (void)svmp::FE::systems::installFormulation(nonlinear_sys, "op", {nonlinear_u}, nonlinear_residual);
    nonlinear_sys.setup({}, inputs);
    EXPECT_FALSE(nonlinear_sys.operatorMatrixStateIndependent("op"));
}

TEST(FormsInstaller,
     OperatorMatrixStateIndependenceDetectedForMixedSymbolicCutVolumePair)
{
    auto mesh =
        std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);
    auto velocity_space = std::make_shared<svmp::FE::spaces::ProductSpace>(
        scalar_space, /*components=*/3);

    constexpr int marker = 812;
    constexpr auto side = svmp::FE::forms::CutVolumeSide::Negative;
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();

    svmp::FE::systems::FormInstallOptions symbolic_options;
    symbolic_options.compiler_options.use_symbolic_tangent = true;
    symbolic_options.compiler_options.jit.enable = false;

    // Reproduce the pressure/velocity adjoint pair used by the free-surface
    // pressure-representability diagnostic.  On fixed cut geometry both
    // off-diagonal tangents contain only test/trial functions and constants.
    svmp::FE::systems::FESystem pair_sys(mesh);
    const auto velocity_field = pair_sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "velocity", .space = velocity_space, .components = 3});
    const auto pressure_field = pair_sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "pressure", .space = scalar_space, .components = 1});
    pair_sys.addOperator("pair");

    const auto velocity = svmp::FE::forms::FormExpr::stateField(
        velocity_field, *velocity_space, "velocity");
    const auto pressure = svmp::FE::forms::FormExpr::stateField(
        pressure_field, *scalar_space, "pressure");
    const auto velocity_test = svmp::FE::forms::FormExpr::testFunction(
        velocity_field, *velocity_space, "v");
    const auto pressure_test = svmp::FE::forms::FormExpr::testFunction(
        pressure_field, *scalar_space, "q");
    const auto pair_residual =
        (-pressure * svmp::FE::forms::div(velocity_test))
            .dCutVolume(marker, side) -
        (pressure_test * svmp::FE::forms::div(velocity))
            .dCutVolume(marker, side);

    const auto installed_pair = svmp::FE::systems::installFormulation(
        pair_sys,
        "pair",
        {velocity_field, pressure_field},
        pair_residual,
        symbolic_options);
    ASSERT_EQ(installed_pair.jacobian_blocks.size(), 2u);
    ASSERT_EQ(installed_pair.jacobian_blocks[0].size(), 2u);
    ASSERT_EQ(installed_pair.jacobian_blocks[1].size(), 2u);
    ASSERT_NE(installed_pair.jacobian_blocks[0][1], nullptr);
    ASSERT_NE(installed_pair.jacobian_blocks[1][0], nullptr);

    pair_sys.setup({}, inputs);
    EXPECT_TRUE(
        installed_pair.jacobian_blocks[0][1]->hasStateIndependentMatrix());
    EXPECT_TRUE(
        installed_pair.jacobian_blocks[1][0]->hasStateIndependentMatrix());
    EXPECT_TRUE(pair_sys.operatorMatrixStateIndependent("pair"));

    // A state-dependent coefficient in either block must keep the entire
    // mixed operator conservative (false), even though its adjoint block is
    // still state independent.
    svmp::FE::systems::FESystem nonlinear_sys(mesh);
    const auto nonlinear_velocity_field = nonlinear_sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "velocity", .space = velocity_space, .components = 3});
    const auto nonlinear_pressure_field = nonlinear_sys.addField(
        svmp::FE::systems::FieldSpec{
            .name = "pressure", .space = scalar_space, .components = 1});
    nonlinear_sys.addOperator("pair");

    const auto nonlinear_velocity = svmp::FE::forms::FormExpr::stateField(
        nonlinear_velocity_field, *velocity_space, "velocity");
    const auto nonlinear_pressure = svmp::FE::forms::FormExpr::stateField(
        nonlinear_pressure_field, *scalar_space, "pressure");
    const auto nonlinear_velocity_test =
        svmp::FE::forms::FormExpr::testFunction(
            nonlinear_velocity_field, *velocity_space, "v");
    const auto nonlinear_pressure_test =
        svmp::FE::forms::FormExpr::testFunction(
            nonlinear_pressure_field, *scalar_space, "q");
    const auto nonlinear_residual =
        (-(nonlinear_pressure * nonlinear_pressure) *
         svmp::FE::forms::div(nonlinear_velocity_test))
            .dCutVolume(marker, side) -
        (nonlinear_pressure_test *
         svmp::FE::forms::div(nonlinear_velocity))
            .dCutVolume(marker, side);

    const auto installed_nonlinear = svmp::FE::systems::installFormulation(
        nonlinear_sys,
        "pair",
        {nonlinear_velocity_field, nonlinear_pressure_field},
        nonlinear_residual,
        symbolic_options);
    ASSERT_EQ(installed_nonlinear.jacobian_blocks.size(), 2u);
    ASSERT_EQ(installed_nonlinear.jacobian_blocks[0].size(), 2u);
    ASSERT_EQ(installed_nonlinear.jacobian_blocks[1].size(), 2u);
    ASSERT_NE(installed_nonlinear.jacobian_blocks[0][1], nullptr);
    ASSERT_NE(installed_nonlinear.jacobian_blocks[1][0], nullptr);

    nonlinear_sys.setup({}, inputs);
    EXPECT_FALSE(
        installed_nonlinear.jacobian_blocks[0][1]
            ->hasStateIndependentMatrix());
    EXPECT_TRUE(
        installed_nonlinear.jacobian_blocks[1][0]
            ->hasStateIndependentMatrix());
    EXPECT_FALSE(nonlinear_sys.operatorMatrixStateIndependent("pair"));
}

TEST(FormsInstaller, FormsInstaller_InstallFormulation_MultiOpInstallsConstraintsOnce)
{
    const int marker = 5;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form = (u * v).dx();

    const auto bc = svmp::FE::forms::bc::strongDirichlet(u_field, marker, svmp::FE::forms::FormExpr::constant(2.5), "u");
    svmp::FE::systems::installStrongDirichlet(sys, std::span<const svmp::FE::forms::bc::StrongDirichlet>(&bc, 1));

    (void)svmp::FE::systems::installFormulation(sys, "op", {u_field}, residual_form);
    (void)svmp::FE::systems::installFormulation(sys, "op2", {u_field}, residual_form);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_TRUE(sys.constraints().isConstrained(0));
    EXPECT_TRUE(sys.constraints().isConstrained(1));
    EXPECT_TRUE(sys.constraints().isConstrained(2));
    EXPECT_FALSE(sys.constraints().isConstrained(3));

    for (svmp::FE::GlobalIndex dof : {0, 1, 2}) {
        EXPECT_NEAR(sys.constraints().getInhomogeneity(dof), 2.5, 1e-15);
    }

    std::vector<Real> U = {0.1, 0.2, 0.3, 0.4};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;

    svmp::FE::assembly::DenseMatrixView mat(sys.dofHandler().getNumDofs());
    mat.zero();
    (void)sys.assemble(req, state, &mat, nullptr);

    for (svmp::FE::GlobalIndex dof : {0, 1, 2}) {
        EXPECT_NEAR(mat.getMatrixEntry(dof, dof), 1.0, 1e-12);
        for (svmp::FE::GlobalIndex j = 0; j < mat.numCols(); ++j) {
            if (j == dof) continue;
            EXPECT_NEAR(mat.getMatrixEntry(dof, j), 0.0, 1e-12);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_InstallResidualForm_ADModeForward)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form = (u * u * v).dx();

    auto installed = svmp::FE::systems::installResidualForm(
        sys, "op", u_field, u_field, residual_form,
        svmp::FE::systems::FormInstallOptions{.ad_mode = svmp::FE::forms::ADMode::Forward});
    ASSERT_NE(installed, nullptr);
    EXPECT_NE(unwrapNonlinearKernel(installed), nullptr);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 4);

    std::vector<Real> U = {0.1, 0.2, 0.3, 0.4};
    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseSystemView out(n_dofs);
    out.zero();
    (void)sys.assemble(req, state, &out, &out);

    std::vector<Real> R0(static_cast<std::size_t>(n_dofs), 0.0);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        R0[static_cast<std::size_t>(i)] = out.getVectorEntry(i);
    }

    const Real eps = 1e-7;
    svmp::FE::systems::AssemblyRequest req_vec;
    req_vec.op = "op";
    req_vec.want_vector = true;

    for (GlobalIndex j = 0; j < n_dofs; ++j) {
        auto U_plus = U;
        U_plus[static_cast<std::size_t>(j)] += eps;

        svmp::FE::systems::SystemStateView state_plus;
        state_plus.u = U_plus;

        svmp::FE::assembly::DenseVectorView Rp(n_dofs);
        Rp.zero();
        (void)sys.assemble(req_vec, state_plus, nullptr, &Rp);

        for (GlobalIndex i = 0; i < n_dofs; ++i) {
            const Real fd = (Rp.getVectorEntry(i) - R0[static_cast<std::size_t>(i)]) / eps;
            EXPECT_NEAR(out.getMatrixEntry(i, j), fd, 5e-6);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_ReverseAndTaylorADModesAreRefused)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    // Only forward-mode dual numbers are implemented; the other modes were
    // accepted and silently assembled as forward mode.
    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto u_state = svmp::FE::forms::StateField(u_field, *space, "u");
    for (const auto mode : {svmp::FE::forms::ADMode::Reverse, svmp::FE::forms::ADMode::Taylor}) {
        EXPECT_THROW((void)svmp::FE::systems::installResidualForm(
                         sys, "op", u_field, u_field, (u * u * v).dx(),
                         svmp::FE::systems::FormInstallOptions{.ad_mode = mode}),
                     std::invalid_argument);
        EXPECT_THROW((void)svmp::FE::systems::installFormulation(
                         sys, "op", {u_field}, (u_state * u_state * v).dx(),
                         svmp::FE::systems::FormInstallOptions{.ad_mode = mode}),
                     svmp::FE::InvalidArgumentException);
    }
    EXPECT_TRUE(sys.operatorDefinition("op").cells.empty());
}

TEST(FormsInstaller, MovingMeshSymbolicWithADCheckInstallsJITPrimaryAndPassesRuntimeReference)
{
    requireLLVMJITOrSkip();

    const auto snapshot = assembleMovingMeshResidualWithPath(
        svmp::FE::forms::GeometryTangentPath::SymbolicWithADCheck,
        /*enable_jit=*/true);

    EXPECT_NE(snapshot.kernel_name.find("SymbolicADReferenceCheckKernel"), std::string::npos);
    EXPECT_NE(snapshot.kernel_name.find("JITKernelWrapper"), std::string::npos);
    EXPECT_NE(snapshot.kernel_name.find("SymbolicNonlinearFormKernel"), std::string::npos);
}

TEST(FormsInstaller, MovingMeshSymbolicJITAssemblyMatchesADReferenceAssembly)
{
    requireLLVMJITOrSkip();

    const auto ad = assembleMovingMeshResidualWithPath(
        svmp::FE::forms::GeometryTangentPath::ADReference,
        /*enable_jit=*/false);
    const auto symbolic_jit = assembleMovingMeshResidualWithPath(
        svmp::FE::forms::GeometryTangentPath::SymbolicRequired,
        /*enable_jit=*/true);

    ASSERT_EQ(symbolic_jit.n_dofs, ad.n_dofs);
    ASSERT_EQ(symbolic_jit.vector.size(), ad.vector.size());
    ASSERT_EQ(symbolic_jit.matrix.size(), ad.matrix.size());
    EXPECT_NE(symbolic_jit.kernel_name.find("JITKernelWrapper"), std::string::npos);
    EXPECT_NE(symbolic_jit.kernel_name.find("SymbolicNonlinearFormKernel"), std::string::npos);

    for (std::size_t i = 0; i < symbolic_jit.vector.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "vector i=" << i);
        EXPECT_NEAR(symbolic_jit.vector[i], ad.vector[i], 1.0e-12);
    }
    for (std::size_t i = 0; i < symbolic_jit.matrix.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "matrix flat i=" << i);
        EXPECT_NEAR(symbolic_jit.matrix[i], ad.matrix[i], 2.0e-10);
    }
}

TEST(FormsInstaller, MovingGeometrySensitivityRequiresMeshTrialField)
{
    constexpr int marker = 12;
    auto mesh =
        std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
            marker);
    auto scalar_space =
        std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto vector_space =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, /*components=*/3);

    svmp::FE::systems::FESystem sys(mesh);
    const auto fluid = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "fluid", .space = scalar_space, .components = 1});
    const auto displacement = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "mesh_displacement",
                                     .space = vector_space,
                                     .components = 3});
    sys.bindMeshMotionField(svmp::FE::systems::MeshMotionFieldRole::Displacement,
                            displacement);
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::stateField(fluid, *scalar_space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(fluid, *scalar_space, "v");
    const auto residual = (u * v * svmp::FE::forms::currentMeasure()).ds(marker);

    svmp::FE::systems::FormInstallOptions install;
    install.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::MeshMotionUnknowns;
    install.compiler_options.geometry_sensitivity.mesh_motion_field = displacement;
    install.compiler_options.geometry_tangent_path =
        svmp::FE::forms::GeometryTangentPath::SymbolicRequired;

    try {
        (void)svmp::FE::systems::installFormulation(sys, "op", {fluid}, residual, install);
        FAIL() << "Expected missing moving-geometry tangent path diagnostic";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("moving-geometry tangent path"), std::string::npos);
        EXPECT_NE(message.find("FormInstallOptions::extra_trial_fields"),
                  std::string::npos);
        EXPECT_NE(message.find(std::to_string(displacement)), std::string::npos);
    }

    install.extra_trial_fields.push_back(displacement);
    const auto kernels =
        svmp::FE::systems::installFormulation(sys, "op", {fluid}, residual, install);
    ASSERT_EQ(kernels.jacobian_blocks.size(), 1u);
    ASSERT_EQ(kernels.jacobian_blocks.front().size(), 2u);
    EXPECT_NE(kernels.jacobian_blocks.front()[1], nullptr);
}

TEST(FormsInstaller, FormsInstaller_InstallResidualForm_InvalidFieldId_Throws)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto residual_form = (u * v).dx();

    EXPECT_THROW((void)svmp::FE::systems::installResidualForm(sys, "op", INVALID_FIELD_ID, u_field, residual_form),
                 svmp::FE::InvalidArgumentException);
}

TEST(FormsInstaller, FormsInstaller_InstallResidualBlocks_MultipleBlocksRegistered)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto p_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");
    const auto p = svmp::FE::forms::FormExpr::trialFunction(*space, "p");
    const auto q = svmp::FE::forms::FormExpr::testFunction(*space, "q");

    svmp::FE::forms::BlockBilinearForm blocks(/*tests=*/2, /*trials=*/2);
    blocks.setBlock(0, 0, (u * v).dx());
    blocks.setBlock(1, 1, (p * q).dx());

    const std::array<FieldId, 2> fields = {u_field, p_field};
    const auto kernels = svmp::FE::systems::installResidualBlocks(sys, "op", fields, fields, blocks);
    ASSERT_EQ(kernels.size(), 2u);
    ASSERT_EQ(kernels[0].size(), 2u);

    EXPECT_NE(kernels[0][0], nullptr);
    EXPECT_EQ(kernels[0][1], nullptr);
    EXPECT_EQ(kernels[1][0], nullptr);
    EXPECT_NE(kernels[1][1], nullptr);
}

TEST(FormsInstaller,
     FormsInstaller_InstallResidualBlocksAcceptsExplicitCutDomainSensitivityBlock)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto u_state =
        svmp::FE::forms::FormExpr::stateField(u_field, *space, "u_state");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    constexpr int marker = 199;
    svmp::FE::forms::BlockBilinearForm blocks(/*tests=*/1, /*trials=*/2);
    blocks.setBlock(
        0,
        0,
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative));
    blocks.setBlock(
        0,
        1,
        (u_state * v).dCutVolume(marker,
                                 svmp::FE::forms::CutVolumeSide::Negative));

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const std::array<FieldId, 1> test_fields = {u_field};
    const std::array<FieldId, 2> trial_fields = {u_field, phi_field};
    const auto kernels = svmp::FE::systems::installResidualBlocks(
        sys, "op", test_fields, trial_fields, blocks, opts);

    ASSERT_EQ(kernels.size(), 1u);
    ASSERT_EQ(kernels.front().size(), 2u);
    ASSERT_NE(kernels.front()[0], nullptr);
    ASSERT_NE(kernels.front()[1], nullptr);
    EXPECT_TRUE(kernels.front()[1]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    const auto phi_cut = std::find_if(
        def.cut_volumes.begin(),
        def.cut_volumes.end(),
        [&](const auto& entry) {
            return entry.marker == marker &&
                   entry.side ==
                       svmp::FE::geometry::CutIntegrationSide::Negative &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_cut, def.cut_volumes.end());

    const auto phi_interface = std::find_if(
        def.interface_faces.begin(),
        def.interface_faces.end(),
        [&](const auto& entry) {
            return entry.marker == marker &&
                   entry.test_field == u_field &&
                   entry.trial_field == phi_field;
        });
    ASSERT_NE(phi_interface, def.interface_faces.end());
    EXPECT_EQ(phi_interface->kernel, phi_cut->kernel);
}

TEST(FormsInstaller,
     FormsInstaller_InstallMixedBilinearRejectsImplicitCutDomainSensitivity)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    constexpr int marker = 200;
    const auto bilinear =
        (u * v).dCutVolume(marker, svmp::FE::forms::CutVolumeSide::Negative);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.geometry_sensitivity.mode =
        svmp::FE::forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    opts.compiler_options.geometry_sensitivity.level_set_cut_domains.push_back(
        svmp::FE::forms::LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = svmp::FE::forms::CutVolumeSide::Negative});

    const std::array<FieldId, 1> test_fields = {u_field};
    const std::array<FieldId, 1> trial_fields = {phi_field};
    try {
        (void)svmp::FE::systems::installMixedBilinear(
            sys, "op", test_fields, trial_fields, bilinear, opts);
        FAIL() << "Expected pre-split mixed bilinear to reject implicit cut-domain sensitivity";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("pre-split bilinear"), std::string::npos);
    }
}

TEST(FormsInstaller,
     FormsInstaller_InstallMixedBilinearAcceptsExplicitInterfaceShapeBlockWithCellRestriction)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 201;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_explicit_interface_shape_block"}});

    const auto dphi = svmp::FE::forms::FormExpr::trialFunction(*space, "dphi");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto bilinear = (dphi * v).dI(marker);

    const std::array<FieldId, 1> test_fields = {u_field};
    const std::array<FieldId, 1> trial_fields = {phi_field};
    const auto kernels = svmp::FE::systems::installMixedBilinear(
        sys, "op", test_fields, trial_fields, bilinear);

    ASSERT_EQ(kernels.size(), 1u);
    ASSERT_EQ(kernels.front().size(), 1u);
    ASSERT_NE(kernels.front()[0], nullptr);
    EXPECT_TRUE(kernels.front()[0]->hasInterfaceFace());

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    EXPECT_TRUE(def.cut_volumes.empty());
    ASSERT_EQ(def.interface_faces.size(), 1u);
    EXPECT_EQ(def.interface_faces.front().marker, marker);
    EXPECT_EQ(def.interface_faces.front().test_field, u_field);
    EXPECT_EQ(def.interface_faces.front().trial_field, phi_field);
}

TEST(FormsInstaller,
     FormsInstaller_InstallMixedBilinearKeepsCellRestrictionGeometryConstant)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto phi_field = sys.addField(
        svmp::FE::systems::FieldSpec{.name = "phi", .space = space, .components = 1});
    sys.addOperator("op");

    constexpr int marker = 202;
    sys.setFormInstallCellDomainRestrictions({
        svmp::FE::systems::FESystem::FormCellDomainRestriction{
            .interface_marker = marker,
            .side = svmp::FE::geometry::CutIntegrationSide::Negative,
            .level_set_field = phi_field,
            .enable_level_set_shape_tangent = true,
            .diagnostic = "test_geometry_constant_cut_volume_block"}});

    const auto du = svmp::FE::forms::FormExpr::trialFunction(*space, "du");
    const auto v =
        svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto bilinear = (du * v).dx();

    const std::array<FieldId, 1> test_fields = {u_field};
    const std::array<FieldId, 1> trial_fields = {u_field};
    const auto kernels = svmp::FE::systems::installMixedBilinear(
        sys, "op", test_fields, trial_fields, bilinear);

    ASSERT_EQ(kernels.size(), 1u);
    ASSERT_EQ(kernels.front().size(), 1u);
    ASSERT_NE(kernels.front()[0], nullptr);

    const auto& def = sys.operatorDefinition("op");
    EXPECT_TRUE(def.cells.empty());
    ASSERT_EQ(def.cut_volumes.size(), 1u);
    EXPECT_EQ(def.cut_volumes.front().marker, marker);
    EXPECT_EQ(def.cut_volumes.front().side,
              svmp::FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(def.cut_volumes.front().test_field, u_field);
    EXPECT_EQ(def.cut_volumes.front().trial_field, u_field);
    EXPECT_TRUE(def.interface_faces.empty());
}

TEST(FormsInstaller, FormsInstaller_InstallResidualBlocks_EmptyBlocksSkipped)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto p_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    svmp::FE::forms::BlockBilinearForm blocks(/*tests=*/2, /*trials=*/2);
    blocks.setBlock(0, 0, (u * v).dx());

    const std::array<FieldId, 2> fields = {u_field, p_field};
    const auto kernels = svmp::FE::systems::installResidualBlocks(sys, "op", fields, fields, blocks);
    EXPECT_NE(kernels[0][0], nullptr);
    EXPECT_EQ(kernels[0][1], nullptr);
    EXPECT_EQ(kernels[1][0], nullptr);
    EXPECT_EQ(kernels[1][1], nullptr);
}

TEST(FormsInstaller, FormsInstaller_InstallResidualBlocks_InitializerListOverload)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    svmp::FE::forms::BlockBilinearForm blocks(/*tests=*/2, /*trials=*/2);
    blocks.setBlock(0, 0, (u * v).dx());

    // Span overload.
    svmp::FE::systems::FESystem sys_span(mesh);
    const auto u0 = sys_span.addField(svmp::FE::systems::FieldSpec{.name = "u0", .space = space, .components = 1});
    const auto u1 = sys_span.addField(svmp::FE::systems::FieldSpec{.name = "u1", .space = space, .components = 1});
    sys_span.addOperator("op");
    const std::array<FieldId, 2> fields_span = {u0, u1};
    const auto kernels_span = svmp::FE::systems::installResidualBlocks(sys_span, "op", fields_span, fields_span, blocks);

    // Initializer-list overload.
    svmp::FE::systems::FESystem sys_list(mesh);
    const auto v0 = sys_list.addField(svmp::FE::systems::FieldSpec{.name = "v0", .space = space, .components = 1});
    const auto v1 = sys_list.addField(svmp::FE::systems::FieldSpec{.name = "v1", .space = space, .components = 1});
    sys_list.addOperator("op");
    const auto kernels_list = svmp::FE::systems::installResidualBlocks(sys_list, "op", {v0, v1}, {v0, v1}, blocks);

    ASSERT_EQ(kernels_span.size(), kernels_list.size());
    for (std::size_t i = 0; i < kernels_span.size(); ++i) {
        ASSERT_EQ(kernels_span[i].size(), kernels_list[i].size());
        for (std::size_t j = 0; j < kernels_span[i].size(); ++j) {
            EXPECT_EQ(static_cast<bool>(kernels_span[i][j]), static_cast<bool>(kernels_list[i][j]));
        }
    }
}

TEST(FormsInstaller, FormsInstaller_InstallFormulation_CoupledSeparatesVectorAndMatrix)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto p_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u_state = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto p_state = svmp::FE::forms::FormExpr::stateField(p_field, *space, "p");
    const auto v = svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto q = svmp::FE::forms::FormExpr::testFunction(p_field, *space, "q");

    const auto residual =
        (u_state * v + p_state * v).dx() +  // depends on u and p
        (q * u_state).dx();                  // depends on u only

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.jit.enable = true;
    const auto installed =
        svmp::FE::systems::installFormulation(sys, "op", {u_field, p_field}, residual, opts);

    ASSERT_NE(installed.mixed_plan, nullptr);
    EXPECT_TRUE(installed.mixed_plan->usesMonolithicCellKernel());
    ASSERT_EQ(installed.mixed_plan->blocks.size(), 3u);

    std::size_t matrix_blocks = 0;
    std::size_t vector_blocks = 0;
    for (const auto& block : installed.mixed_plan->blocks) {
        if (block.want_matrix) {
            ++matrix_blocks;
        }
        if (block.want_vector) {
            ++vector_blocks;
        }
    }
    EXPECT_EQ(matrix_blocks, 3u);
    EXPECT_EQ(vector_blocks, 2u);

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 8);

    std::vector<Real> U(static_cast<std::size_t>(n_dofs), 0.0);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        U[static_cast<std::size_t>(i)] = static_cast<Real>(0.1) * static_cast<Real>(i + 1);
    }

    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req_vec;
    req_vec.op = "op";
    req_vec.want_vector = true;

    svmp::FE::systems::AssemblyRequest req_mat;
    req_mat.op = "op";
    req_mat.want_matrix = true;

    svmp::FE::systems::AssemblyRequest req_both;
    req_both.op = "op";
    req_both.want_matrix = true;
    req_both.want_vector = true;

    svmp::FE::assembly::DenseVectorView R_vec(n_dofs);
    svmp::FE::assembly::DenseMatrixView J_mat(n_dofs);
    svmp::FE::assembly::DenseSystemView both(n_dofs);
    R_vec.zero();
    J_mat.zero();
    both.zero();

    (void)sys.assemble(req_vec, state, nullptr, &R_vec);
    (void)sys.assemble(req_mat, state, &J_mat, nullptr);
    (void)sys.assemble(req_both, state, &both, &both);

    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        EXPECT_NEAR(both.getVectorEntry(i), R_vec.getVectorEntry(i), 1e-12);
        for (GlobalIndex j = 0; j < n_dofs; ++j) {
            EXPECT_NEAR(both.getMatrixEntry(i, j), J_mat.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(FormsInstaller, FormsInstaller_MixedResidualNegativeBoundaryTermCompiles)
{
    constexpr int marker = 19;
    auto mesh =
        std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field =
        sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto p_field =
        sys.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u_state = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto p_state = svmp::FE::forms::FormExpr::stateField(p_field, *space, "p");
    const auto v = svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto q = svmp::FE::forms::FormExpr::testFunction(p_field, *space, "q");

    const auto residual =
        (u_state * v).dx() +
        (p_state * q).dx() -
        (u_state * v).ds(marker);

    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.jit.enable = true;
    EXPECT_NO_THROW(
        svmp::FE::systems::installFormulation(sys, "op", {u_field, p_field}, residual, opts));

    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    EXPECT_NO_THROW(sys.setup({}, inputs));

    const auto n_dofs = sys.dofHandler().getNumDofs();
    ASSERT_EQ(n_dofs, 8);

    std::vector<Real> U(static_cast<std::size_t>(n_dofs), 0.0);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        U[static_cast<std::size_t>(i)] = static_cast<Real>(0.05) * static_cast<Real>(i + 1);
    }

    svmp::FE::systems::SystemStateView state;
    state.u = U;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseMatrixView J(n_dofs);
    svmp::FE::assembly::DenseVectorView R(n_dofs);
    J.zero();
    R.zero();

    const auto result = sys.assemble(req, state, &J, &R);
    EXPECT_TRUE(result.success);
}

// A block whose planning tangent is identically zero (the derivative of sign(p)
// in the row of u) keeps a multi-field install off the fused cell kernel: its
// cell kernel is a mixed block set, whose blocks' tangent kernels are
// colocated. The compiled Jacobian is still the derivative of the residual: it
// equals the interpreted Jacobian and the central difference, and every block
// assembles compiled. (The colocated tangent kernels once took an argument
// convention their wrappers do not call: the compiled Jacobian was zero.)
TEST(FormsInstaller, FormsInstaller_MixedBlockSetCompiledTangentIsTheDerivativeOfTheResidual)
{
    requireLLVMJITOrSkip();

    struct Assembled {
        std::vector<Real> matrix{};
        std::vector<Real> vector{};
    };
    const auto make_system = [](bool jit) {
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        auto sys = std::make_unique<svmp::FE::systems::FESystem>(mesh);
        const auto u_field = sys->addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
        const auto p_field = sys->addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
        sys->addOperator("op");
        const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
        const auto p = svmp::FE::forms::FormExpr::stateField(p_field, *space, "p");
        const auto v = svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
        const auto q = svmp::FE::forms::FormExpr::testFunction(p_field, *space, "q");
        const auto residual = svmp::FE::forms::inner(svmp::FE::forms::grad(u), svmp::FE::forms::grad(v)).dx() +
                              (u * u * u * v).dx() + (p.sign() * v).dx() +
                              svmp::FE::forms::inner(svmp::FE::forms::grad(p), svmp::FE::forms::grad(q)).dx() +
                              (u * p * q).dx();
        svmp::FE::systems::FormInstallOptions opts;
        opts.compiler_options.jit.enable = jit;
        opts.compiler_options.use_symbolic_tangent = true;
        (void)svmp::FE::systems::installFormulation(*sys, "op", {u_field, p_field}, residual, opts);
        svmp::FE::systems::SetupInputs inputs;
        inputs.topology_override = singleTetraTopology();
        sys->setup({}, inputs);
        return sys;
    };
    const auto assemble = [](svmp::FE::systems::FESystem& sys, const std::vector<Real>& U) {
        const auto n = sys.dofHandler().getNumDofs();
        svmp::FE::systems::SystemStateView state;
        state.u = U;
        svmp::FE::systems::AssemblyRequest req;
        req.op = "op";
        req.want_matrix = true;
        req.want_vector = true;
        svmp::FE::assembly::DenseMatrixView J(n);
        svmp::FE::assembly::DenseVectorView R(n);
        J.zero();
        R.zero();
        const auto result = sys.assemble(req, state, &J, &R);
        EXPECT_TRUE(result.success) << result.error_message;
        Assembled out;
        out.matrix.assign(J.data().begin(), J.data().end());
        for (GlobalIndex i = 0; i < n; ++i) {
            out.vector.push_back(R.getVectorEntry(i));
        }
        return out;
    };

    auto compiled = make_system(true);
    auto interpreted = make_system(false);

    const auto& cells = compiled->operatorDefinition("op").cells;
    ASSERT_EQ(cells.size(), 1u);
    const auto* mixed = dynamic_cast<const svmp::FE::forms::MixedBlockKernelSet*>(cells[0].kernel.get());
    ASSERT_NE(mixed, nullptr) << "the install did not take a mixed block set: " << cells[0].kernel->name();
    ASSERT_GE(mixed->numBlocks(), 2u);
    for (std::size_t b = 0; b < mixed->numBlocks(); ++b) {
        const auto* jit = dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(
            mixed->blockSpec(b).fallback_kernel.get());
        ASSERT_NE(jit, nullptr);
        EXPECT_TRUE(jit->hasCompiledTangentDispatch(svmp::FE::forms::IntegralDomain::Cell)) << "block " << b;
    }

    const auto n = static_cast<std::size_t>(compiled->dofHandler().getNumDofs());
    std::vector<Real> U(n);
    for (std::size_t i = 0; i < n; ++i) {
        U[i] = 0.8 * std::sin(1.1 * static_cast<Real>(i) + 0.3);
    }
    const auto got = assemble(*compiled, U);
    const auto want = assemble(*interpreted, U);
    Real scale = 0.0;
    for (const auto a : want.matrix) {
        scale = std::max(scale, std::abs(a));
    }
    ASSERT_GT(scale, 0.0);
    for (std::size_t k = 0; k < n * n; ++k) {
        EXPECT_NEAR(got.matrix[k], want.matrix[k], 1e-12 * scale) << "entry (" << k / n << "," << k % n << ")";
    }

    const Real eps = 1e-6;
    for (std::size_t j = 0; j < n; ++j) {
        auto plus = U;
        auto minus = U;
        plus[j] += eps;
        minus[j] -= eps;
        const auto rp = assemble(*compiled, plus).vector;
        const auto rm = assemble(*compiled, minus).vector;
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(got.matrix[i * n + j], (rp[i] - rm[i]) / (2.0 * eps), 1e-7 * scale)
                << "entry (" << i << "," << j << ")";
        }
    }
}

// A multi-field install keeps its cell blocks in one kernel: a mixed block set
// (here when the (u, p) block's derivative is identically zero, from sign(p))
// or a fused cell kernel. Assembled without batching, every block still
// contributes with its own layout: J and R equal the batched assembly, with
// JIT on and off. (Unbatched, the assembler once called the container's own
// cell kernel, which evaluates one block: a mixed block set lost every other
// block and a fused cell kernel crashed.)
TEST(FormsInstaller, FormsInstaller_BlockKernelSetAssembledWithoutBatchingEqualsTheBatchedAssembly)
{
    struct Assembled {
        std::vector<Real> matrix{};
        std::vector<Real> vector{};
        std::string kernel{};
    };
    const auto assemble = [](bool jit, bool zero_derivative_coupling, bool batching) {
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
        auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        svmp::FE::systems::FESystem sys(mesh);
        const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
        const auto p_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
        sys.addOperator("op");
        const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
        const auto p = svmp::FE::forms::FormExpr::stateField(p_field, *space, "p");
        const auto v = svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
        const auto q = svmp::FE::forms::FormExpr::testFunction(p_field, *space, "q");
        const auto coupling = zero_derivative_coupling ? p.sign() * v : p * v;
        const auto residual = svmp::FE::forms::inner(svmp::FE::forms::grad(u), svmp::FE::forms::grad(v)).dx() +
                              (u * u * u * v).dx() + coupling.dx() +
                              svmp::FE::forms::inner(svmp::FE::forms::grad(p), svmp::FE::forms::grad(q)).dx() +
                              (u * p * q).dx();
        svmp::FE::systems::FormInstallOptions opts;
        opts.compiler_options.jit.enable = jit;
        opts.compiler_options.use_symbolic_tangent = true;
        (void)svmp::FE::systems::installFormulation(sys, "op", {u_field, p_field}, residual, opts);
        svmp::FE::systems::SetupOptions setup;
        setup.assembly_options.use_batching = batching;
        svmp::FE::systems::SetupInputs inputs;
        inputs.topology_override = singleTetraTopology();
        sys.setup(setup, inputs);

        const auto n = sys.dofHandler().getNumDofs();
        std::vector<Real> U(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < U.size(); ++i) {
            U[i] = 0.8 * std::sin(1.1 * static_cast<Real>(i) + 0.3);
        }
        svmp::FE::systems::SystemStateView state;
        state.u = U;
        svmp::FE::systems::AssemblyRequest req;
        req.op = "op";
        req.want_matrix = true;
        req.want_vector = true;
        svmp::FE::assembly::DenseMatrixView J(n);
        svmp::FE::assembly::DenseVectorView R(n);
        J.zero();
        R.zero();
        const auto result = sys.assemble(req, state, &J, &R);
        EXPECT_TRUE(result.success) << result.error_message;
        Assembled out;
        out.matrix.assign(J.data().begin(), J.data().end());
        for (GlobalIndex i = 0; i < n; ++i) {
            out.vector.push_back(R.getVectorEntry(i));
        }
        const auto& cells = sys.operatorDefinition("op").cells;
        out.kernel = cells.size() == 1u ? cells[0].kernel->name() : std::string("several cell terms");
        return out;
    };

    for (const bool jit : {true, false}) {
        if (jit && !svmp::FE::forms::jit::llvmJITEnabled()) {
            continue;
        }
        for (const bool zero_derivative_coupling : {true, false}) {
            const auto batched = assemble(jit, zero_derivative_coupling, /*batching=*/true);
            SCOPED_TRACE(std::string(jit ? "JIT on, " : "JIT off, ") + batched.kernel);
            // JIT on: the zero (u, p) derivative keeps the install off the fused
            // cell kernel. JIT off: every multi-field install is a mixed block set.
            const bool fused = jit && !zero_derivative_coupling;
            EXPECT_EQ(batched.kernel.rfind(fused ? "MonolithicCellKernel" : "MixedBlockKernelSet", 0), 0u);
            const auto unbatched = assemble(jit, zero_derivative_coupling, /*batching=*/false);
            ASSERT_EQ(unbatched.matrix.size(), batched.matrix.size());
            Real scale = 0.0;
            std::size_t nonzeros = 0;
            std::size_t batched_nonzeros = 0;
            for (std::size_t k = 0; k < batched.matrix.size(); ++k) {
                scale = std::max(scale, std::abs(batched.matrix[k]));
                nonzeros += unbatched.matrix[k] != 0.0 ? 1u : 0u;
                batched_nonzeros += batched.matrix[k] != 0.0 ? 1u : 0u;
            }
            EXPECT_EQ(nonzeros, batched_nonzeros);
            for (std::size_t k = 0; k < batched.matrix.size(); ++k) {
                EXPECT_NEAR(unbatched.matrix[k], batched.matrix[k], 1e-12 * scale) << "J entry " << k;
            }
            Real residual_scale = 0.0;
            for (const auto r : batched.vector) {
                residual_scale = std::max(residual_scale, std::abs(r));
            }
            for (std::size_t i = 0; i < batched.vector.size(); ++i) {
                EXPECT_NEAR(unbatched.vector[i], batched.vector[i], 1e-12 * residual_scale) << "R entry " << i;
            }
        }
    }
}

TEST(FormsInstaller, FormsInstaller_InstallCoupledResidual_StateFieldsTracked)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto p_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u_state = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto p_state = svmp::FE::forms::FormExpr::stateField(p_field, *space, "p");
    const auto v = svmp::FE::forms::FormExpr::testFunction(u_field, *space, "v");
    const auto q = svmp::FE::forms::FormExpr::testFunction(p_field, *space, "q");

    svmp::FE::forms::BlockLinearForm residual(/*tests=*/2);
    residual.setBlock(0, (u_state * v + p_state * v).dx()); // depends on u and p
    residual.setBlock(1, (q * u_state).dx());               // depends on u only

    const std::array<FieldId, 2> fields = {u_field, p_field};
    svmp::FE::systems::FormInstallOptions opts;
    opts.compiler_options.jit.enable = true;
    const auto installed =
        svmp::FE::systems::installCoupledResidual(sys, "op", fields, fields, residual, opts);

    ASSERT_EQ(installed.jacobian_blocks.size(), 2u);
    ASSERT_EQ(installed.jacobian_blocks[0].size(), 2u);
    ASSERT_EQ(installed.jacobian_blocks[1].size(), 2u);

    EXPECT_NE(installed.jacobian_blocks[0][0], nullptr);
    EXPECT_NE(installed.jacobian_blocks[0][1], nullptr);
    EXPECT_NE(installed.jacobian_blocks[1][0], nullptr);
    EXPECT_EQ(installed.jacobian_blocks[1][1], nullptr); // dR_p / dp == 0

    ASSERT_NE(installed.mixed_plan, nullptr);
    EXPECT_TRUE(installed.mixed_plan->usesMonolithicCellKernel());
    ASSERT_EQ(installed.mixed_plan->blocks.size(), 3u);

    std::size_t vector_blocks = 0;
    for (const auto& block : installed.mixed_plan->blocks) {
        if (block.want_vector) {
            ++vector_blocks;
        }
    }
    EXPECT_EQ(vector_blocks, 2u);
}

TEST(FormsInstaller, FormsInstaller_InstallFormulation_FormWithoutDx_Throws)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    try {
        (void)svmp::FE::systems::installFormulation(sys, "op", {u_field}, (u * v));
        FAIL() << "Expected installFormulation to throw for residual missing dx()/ds()/dS()";
    } catch (const svmp::FE::InvalidArgumentException&) {
        SUCCEED();
    } catch (const std::invalid_argument&) {
        SUCCEED();
    }
}

TEST(FormsInstaller, FormsInstaller_InstanceQualifiedAuxiliaryOutput)
{
    // Deploy two auxiliary models with same output name, then install a
    // form referencing AuxiliaryOutput(instance, name) to verify the
    // FormsInstaller resolves the instance-qualified path correctly.
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    // Two models both with output named "P_out".
    auto model_a = AuxiliaryModelBuilder("model_a")
        .state("x")
        .ode("x", -modelState("x"))
        .output("P_out", modelState("x") * forms::FormExpr::constant(2.0))
        .build();

    auto model_b = AuxiliaryModelBuilder("model_b")
        .state("y")
        .ode("y", -modelState("y"))
        .output("P_out", modelState("y") * forms::FormExpr::constant(3.0))
        .build();

    sys.deployAuxiliaryModel(
        use(model_a)
            .name("inst_a")
            .scope(AuxiliaryStateScope::Global)
            .solveMode(AuxiliarySolveMode::Partitioned)
            .initialize({1.0}));

    sys.deployAuxiliaryModel(
        use(model_b)
            .name("inst_b")
            .scope(AuxiliaryStateScope::Global)
            .solveMode(AuxiliarySolveMode::Partitioned)
            .initialize({1.0}));

    sys.finalizeAuxiliaryLayout();

    // Install a form referencing instance-qualified AuxiliaryOutput.
    // The form: (AuxiliaryOutput("inst_a", "P_out") * v).dx()
    const auto v = forms::FormExpr::testFunction(*space, "v");
    auto aux_a = forms::AuxiliaryOutput("inst_a", "P_out");
    const auto residual_form = (aux_a * v).dx();

    // This should NOT throw — the FormsInstaller should resolve
    // "inst_a/P_out" to a valid slot via auxiliaryOutputSlotOf("inst_a", "P_out").
    auto installed = installFormulation(sys, "op", {u_field}, residual_form);
    EXPECT_FALSE(installed.residual.empty());

    // Verify slot resolution correctness: inst_a and inst_b should get
    // different slots, and the form should reference inst_a's slot.
    auto slot_a = sys.auxiliaryOutputSlotOf("inst_a", "P_out");
    auto slot_b = sys.auxiliaryOutputSlotOf("inst_b", "P_out");
    EXPECT_NE(slot_a, slot_b);

    // Prepare auxiliary state: x=5 → inst_a output = 5*2 = 10,
    //                          y=7 → inst_b output = 7*3 = 21.
    sys.prepareAuxiliaryForAssembly({});

    auto outputs = sys.auxiliaryOutputValues();
    ASSERT_GT(outputs.size(), std::max(slot_a, slot_b));
    // x was initialized to 1.0, so P_out_a = 1.0*2 = 2.0
    // y was initialized to 1.0, so P_out_b = 1.0*3 = 3.0.
    EXPECT_DOUBLE_EQ(outputs[slot_a], 2.0);
    EXPECT_DOUBLE_EQ(outputs[slot_b], 3.0);
}

TEST(FormsInstaller, FormsInstaller_AuxiliaryInput_AutoResolution)
{
    // Deploy an auxiliary model that consumes an input, register the input,
    // then install a form referencing AuxiliaryInput("Q") to verify the
    // FormsInstaller auto-resolves the input symbol to a slot ref.
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    // Register an auxiliary input "Q".
    auto& reg = sys.auxiliaryInputRegistry();
    reg.registerInput({.name = "Q", .size = 1},
                      [](Real, Real, std::span<Real> out) { out[0] = 42.0; });

    // Deploy a model that uses input "Q".
    auto model = AuxiliaryModelBuilder("rcr")
        .state("P").input("Q")
        .ode("P", -modelState("P"))
        .output("P_out", modelState("P"))
        .build();

    sys.deployAuxiliaryModel(
        use(model).name("rcr_inst")
            .scope(AuxiliaryStateScope::Global)
            .solveMode(AuxiliarySolveMode::Partitioned)
            .bind("Q", "Q")
            .initialize({0.0}));

    sys.finalizeAuxiliaryLayout();

    // Install a form referencing AuxiliaryInput("Q").
    const auto v = forms::FormExpr::testFunction(*space, "v");
    auto q = forms::AuxiliaryInput("Q");
    const auto residual_form = (q * v).dx();

    // This should NOT throw — "Q" is registered and should resolve.
    auto installed = installFormulation(sys, "op", {u_field}, residual_form);
    EXPECT_FALSE(installed.residual.empty());

    // Verify the slot was resolved: "Q" should have slot 0.
    auto input_slot = reg.slotOf("Q");
    EXPECT_EQ(input_slot, 0u);
}

TEST(FormsInstaller, RegisterSampledFieldInput_ReadsFromSolution)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    // Install a simple form so setup() can build DOF maps.
    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    // Register a sampled field input for "u" with 4 vertices.
    sys.registerSampledFieldInput("u_sampled", "u", 4);

    // Deploy an auxiliary model that uses the sampled input.
    auto model = AuxiliaryModelBuilder("sampler")
        .state("x")
        .input("Q")
        .ode("x", -modelState("x"))
        .build();

    sys.deployAuxiliaryModel(
        use(model).name("samp_inst")
            .scope(AuxiliaryStateScope::Node)
            .entityCount(4)
            .bind("Q", "u_sampled")
            .initialize({0.0}));

    sys.finalizeAuxiliaryLayout();

    // Set solution vector and prepare assembly.
    std::vector<Real> U = {10.0, 20.0, 30.0, 40.0};
    SystemStateView state;
    state.u = U; state.time = 0.0; state.dt = 0.1;
    sys.prepareAuxiliaryForAssembly(state);

    // The sampled input should now contain the field values at each vertex.
    auto& reg = sys.auxiliaryInputRegistry();
    ASSERT_TRUE(reg.hasInput("u_sampled"));
    for (std::size_t i = 0; i < 4; ++i) {
        auto vals = reg.valuesOf("u_sampled", i);
        ASSERT_FALSE(vals.empty());
        EXPECT_NEAR(vals[0], U[i], 1e-12)
            << "Vertex " << i << " should have field value " << U[i];
    }
}

TEST(FormsInstaller, RegisterBoundaryNodalSumInput_SumsCorrectNodes)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    // SingleTetraOneBoundaryFaceMeshAccess: 1 Tet4, boundary face 0 with marker 42.
    // Reference face 0 lies in z=0 and contains vertices 0, 1 and 2.
    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(42);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "p", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(u_field, *space, "p");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    // Register boundary nodal sum for boundary marker 42.
    sys.registerBoundaryNodalSumInput("p_bnd", "p", 42);

    // Deploy aux model using the boundary sum.
    auto model = AuxiliaryModelBuilder("bnd_test")
        .state("x")
        .input("Q")
        .ode("x", -modelState("x"))
        .build();

    sys.deployAuxiliaryModel(
        use(model).name("bnd_inst")
            .bind("Q", "p_bnd")
            .initialize({0.0}));
    sys.finalizeAuxiliaryLayout();

    // Solution: p = {100, 200, 300, 400} at nodes 0,1,2,3.
    std::vector<Real> U = {100.0, 200.0, 300.0, 400.0};
    SystemStateView state;
    state.u = U; state.time = 0.0; state.dt = 0.1;
    sys.prepareAuxiliaryForAssembly(state);

    auto& reg = sys.auxiliaryInputRegistry();
    ASSERT_TRUE(reg.hasInput("p_bnd"));
    auto vals = reg.valuesOf("p_bnd");
    ASSERT_FALSE(vals.empty());
    EXPECT_DOUBLE_EQ(vals[0], 100.0 + 200.0 + 300.0);
}

TEST(FormsInstaller, DynamicAuxiliaryOutputLoweringPreservesMetadataOutputRef)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    const int marker = 42;
    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");

    auto Q = sys.boundaryIntegral(u, marker);
    auto model = AuxiliaryModelBuilder("rcr_like")
        .input("Q")
        .state("X")
        .param("Rp")
        .param("Rd")
        .param("C")
        .param("Pd")
        .ode("X",
             (modelInput("Q") - (modelState("X") - modelParam("Pd")) / modelParam("Rd")) /
                 modelParam("C"))
        .output("P_out", modelState("X") + modelParam("Rp") * modelInput("Q"))
        .build();

    auto inst = sys.deploy(
        use(model).name("rcr_inst")
            .boundary(marker)
            .monolithic()
            .params({{"Rp", 10.0}, {"Rd", 100.0}, {"C", 0.001}, {"Pd", 50.0}})
            .bind("Q", Q)
            .initialState({{"X", 50.0}}));

    installFormulation(sys, "op", {u_field}, (inst.output("P_out") * v).dx());

    const auto lowered = sys.loweredAuxiliaryOutputExpr("rcr_inst/P_out");
    ASSERT_TRUE(lowered.has_value());
    ASSERT_TRUE(lowered->isValid());
    ASSERT_NE(lowered->node(), nullptr);
    // The kept differential state is named with its instance, not by its
    // model-local slot.
    EXPECT_TRUE(exprContainsType(*lowered->node(), forms::FormExprType::AuxiliaryStateSymbol));
    EXPECT_FALSE(exprContainsType(*lowered->node(), forms::FormExprType::AuxiliaryStateRef));
    EXPECT_NE(lowered->toString().find("aux(rcr_inst/X)"), std::string::npos) << lowered->toString();
    EXPECT_TRUE(exprContainsType(*lowered->node(), forms::FormExprType::AuxiliaryInputRef));
    EXPECT_FALSE(exprContainsType(*lowered->node(), forms::FormExprType::AuxiliaryOutputRef));
    EXPECT_FALSE(exprContainsType(*lowered->node(), forms::FormExprType::ParameterRef));
    ASSERT_EQ(sys.auxiliaryStateReferences().size(), 1u);
    EXPECT_EQ(sys.auxiliaryStateReferences()[0].instance_name, "rcr_inst");
    EXPECT_EQ(sys.auxiliaryStateReferences()[0].state_name, "X");

    const auto& recs = sys.formulationRecords();
    ASSERT_EQ(recs.size(), 1u);
    ASSERT_EQ(recs[0].block_residual_exprs.size(), 1u);
    ASSERT_NE(recs[0].block_residual_exprs[0].second, nullptr);
    EXPECT_TRUE(exprContainsType(
        *recs[0].block_residual_exprs[0].second,
        forms::FormExprType::AuxiliaryOutputRef));

    const auto output_id = sys.auxiliaryOutputIdOf("rcr_inst", "P_out");
    ASSERT_NE(output_id, static_cast<std::size_t>(-1));

    const auto ref_id = firstAuxiliaryOutputRefIndex(*recs[0].block_residual_exprs[0].second);
    ASSERT_TRUE(ref_id.has_value());
    EXPECT_EQ(*ref_id, output_id);

    const auto consumers = sys.consumersOfAuxiliaryOutput(output_id);
    ASSERT_EQ(consumers.size(), 1u);
    EXPECT_EQ(consumers[0].qualified_output_name, "rcr_inst/P_out");
    EXPECT_EQ(consumers[0].operator_tag, "op");
}

namespace boundary_law_instances {

using namespace svmp::FE::systems;
using svmp::FE::forms::FormExpr;

constexpr int kFaceA = 41;
constexpr int kFaceB = 42;

// y = z + r Q, dz/dt = Q - z: a differential law whose first state has
// model-local slot zero.
std::shared_ptr<BuiltAuxiliaryModel> oneStateLaw()
{
    static const auto model = aux::model("one_state_law", [](ModelFacade& m) {
        auto Q = m.input("Q");
        auto z = m.state("z");
        auto r = m.param("r");
        m << ddt(z) == Q - z;
        m << out("y") == z + r * Q;
    });
    return model;
}

// A different differential law whose first state, w, also has slot zero.
std::shared_ptr<BuiltAuxiliaryModel> twoStateLaw()
{
    static const auto model = aux::model("two_state_law", [](ModelFacade& m) {
        auto Q = m.input("Q");
        auto w = m.state("w");
        auto s = m.state("s");
        auto r = m.param("r");
        m << ddt(w) == Q - s;
        m << ddt(s) == w - s;
        m << out("y") == w + r * Q;
    });
    return model;
}

// An algebraic law the system eliminates: y = P with P = r Q.
std::shared_ptr<BuiltAuxiliaryModel> algebraicLaw()
{
    static const auto model = aux::model("algebraic_law", [](ModelFacade& m) {
        auto Q = m.input("Q");
        auto P = m.state("P", AuxiliaryVariableKind::Algebraic);
        auto r = m.param("r");
        m.initialGuess("P", 0.0);
        m << alg(P) == P - r * Q;
        m << out("y") == P;
    });
    return model;
}

struct LawApplication {
    std::string name;
    std::shared_ptr<BuiltAuxiliaryModel> model;
    int marker;
    Real r;
    std::vector<Real> initial; ///< In the model's state order.
};

// Applications with distinct parameters and initial states: A and B on
// disjoint faces, C (eliminated) on A's face.
std::vector<LawApplication> lawApplications()
{
    return {
        {"law_a", oneStateLaw(), kFaceA, 3.0, {5.0}},
        {"law_b", twoStateLaw(), kFaceB, 7.0, {2.0, -1.0}},
        {"law_c", algebraicLaw(), kFaceA, 11.0, {0.0}},
    };
}

const std::vector<std::string>& stateNamesOf(const std::string& instance)
{
    static const auto applications = lawApplications();
    for (const auto& app : applications) {
        if (app.name == instance) {
            return app.model->stateNames();
        }
    }
    throw std::runtime_error("unknown law application " + instance);
}

struct LawSystem {
    std::shared_ptr<svmp::FE::forms::test::SingleTetraTwoBoundaryFaceMeshAccess> mesh;
    std::shared_ptr<svmp::FE::spaces::H1Space> space;
    std::unique_ptr<FESystem> sys;
    FieldId u_field{INVALID_FIELD_ID};
};

LawSystem buildLawSystem(const std::vector<LawApplication>& applications)
{
    LawSystem ls;
    ls.mesh = std::make_shared<svmp::FE::forms::test::SingleTetraTwoBoundaryFaceMeshAccess>(kFaceA, kFaceB);
    ls.space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    ls.sys = std::make_unique<FESystem>(ls.mesh);
    auto& sys = *ls.sys;
    ls.u_field = sys.addField(FieldSpec{.name = "u", .space = ls.space, .components = 1});
    sys.addOperator("op");
    const auto u = FormExpr::stateField(ls.u_field, *ls.space, "u");
    const auto v = FormExpr::testFunction(*ls.space, "v");

    auto residual = (u * v).dx();
    for (const auto& app : applications) {
        auto Q = sys.auxiliaryInput(
            quantity(app.name + "_flow", FunctionalKind::Integral, u.ds(app.marker)),
            AuxiliaryInputUpdateSchedule::EachNonlinearIteration);
        auto handle = sys.deploy(use(app.model)
                                     .name(app.name)
                                     .boundary(app.marker)
                                     .monolithic()
                                     .params({{"r", app.r}})
                                     .bind("Q", Q)
                                     .initialize(app.initial));
        residual = residual + (handle.output("y") * v).ds(app.marker);
    }
    (void)installFormulation(sys, "op", {ls.u_field}, residual);
    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();
    return ls;
}

struct LawAssembly {
    std::vector<Real> residual;
    std::vector<Real> jacobian;
    std::map<std::string, std::vector<Real>> state_columns; ///< "instance/state" -> dR/dstate
    std::map<std::string, Real> outputs;                   ///< instance -> y
};

std::vector<Real> fixedField(const FESystem& sys)
{
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u(n);
    for (std::size_t i = 0; i < n; ++i) {
        u[i] = 0.3 + 0.17 * static_cast<Real>(i) - 0.05 * static_cast<Real>(i * i);
    }
    return u;
}

LawAssembly assembleLaws(FESystem& sys, const std::vector<Real>& u)
{
    const auto n = sys.dofHandler().getNumDofs();
    const auto nn = static_cast<std::size_t>(n);
    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = u;
    svmp::FE::assembly::DenseMatrixView K(n);
    svmp::FE::assembly::DenseVectorView R(n);
    K.zero();
    R.zero();
    AssemblyRequest request;
    request.op = "op";
    request.want_matrix = true;
    request.want_vector = true;
    request.is_nonlinear_iteration = true;
    const auto result = sys.assemble(request, state, &K, &R);
    EXPECT_TRUE(result.success) << result.error_message;

    LawAssembly out;
    out.residual.resize(nn);
    out.jacobian.resize(nn * nn);
    for (std::size_t i = 0; i < nn; ++i) {
        out.residual[i] = R.getVectorEntry(static_cast<GlobalIndex>(i));
        for (std::size_t j = 0; j < nn; ++j) {
            out.jacobian[i * nn + j] =
                K.getMatrixEntry(static_cast<GlobalIndex>(i), static_cast<GlobalIndex>(j));
        }
    }
    const auto& bordered = sys.borderedCoupling();
    std::size_t column = 0;
    for (const auto& block : bordered.aux_blocks) {
        const auto& names = stateNamesOf(block.name);
        for (int k = 0; k < block.dim; ++k, ++column) {
            const auto label = block.name + "/" + names.at(static_cast<std::size_t>(k));
            auto& col = out.state_columns[label];
            col.assign(bordered.B.begin() + static_cast<std::ptrdiff_t>(column * nn),
                       bordered.B.begin() + static_cast<std::ptrdiff_t>((column + 1) * nn));
        }
    }
    const auto values = sys.auxiliaryOutputValues();
    for (const auto& app : lawApplications()) {
        const auto slot = sys.auxiliaryOutputSlotOf(app.name, "y");
        if (slot < values.size()) {
            out.outputs[app.name] = values[slot];
        }
    }
    return out;
}

} // namespace boundary_law_instances

// Two applications of boundary laws own their states: reversing their
// declarations leaves the residual, the field Jacobian, the state columns
// and the outputs of each application unchanged.
TEST(FormsInstaller, BoundaryLawApplicationsKeepTheirStatesInEitherDeclarationOrder)
{
    using namespace boundary_law_instances;
    auto forward_apps = lawApplications();
    auto reverse_apps = forward_apps;
    std::reverse(reverse_apps.begin(), reverse_apps.end());

    auto forward = buildLawSystem(forward_apps);
    auto reverse = buildLawSystem(reverse_apps);
    const auto u = fixedField(*forward.sys);
    ASSERT_EQ(u.size(), static_cast<std::size_t>(reverse.sys->dofHandler().getNumDofs()));
    forward.sys->beginTimeStep();
    reverse.sys->beginTimeStep();
    const auto a = assembleLaws(*forward.sys, u);
    const auto b = assembleLaws(*reverse.sys, u);

    ASSERT_EQ(a.residual.size(), b.residual.size());
    for (std::size_t i = 0; i < a.residual.size(); ++i) {
        EXPECT_NEAR(a.residual[i], b.residual[i], 1e-13 * (1.0 + std::abs(a.residual[i])))
            << "residual row " << i;
    }
    for (std::size_t i = 0; i < a.jacobian.size(); ++i) {
        EXPECT_NEAR(a.jacobian[i], b.jacobian[i], 1e-13 * (1.0 + std::abs(a.jacobian[i])))
            << "Jacobian entry " << i;
    }
    ASSERT_EQ(a.state_columns.size(), 3u);
    ASSERT_EQ(b.state_columns.size(), 3u);
    for (const auto& [label, column] : a.state_columns) {
        const auto it = b.state_columns.find(label);
        ASSERT_NE(it, b.state_columns.end()) << label;
        for (std::size_t i = 0; i < column.size(); ++i) {
            EXPECT_NEAR(column[i], it->second[i], 1e-13) << label << " row " << i;
        }
    }
    for (const auto& [name, value] : a.outputs) {
        ASSERT_EQ(b.outputs.count(name), 1u) << name;
        EXPECT_NEAR(value, b.outputs.at(name), 1e-13) << name;
    }
}

// At fixed FE fields, perturbing one state moves only its own application's
// load, by the direct derivative dy_i/dz_j = delta_ij, and the finite
// difference matches the assembled state column.
TEST(FormsInstaller, BoundaryLawLoadFollowsOnlyItsOwnStateAtFixedFields)
{
    using namespace boundary_law_instances;
    for (const bool reversed : {false, true}) {
        auto apps = lawApplications();
        if (reversed) {
            std::reverse(apps.begin(), apps.end());
        }
        auto ls = buildLawSystem(apps);
        auto& sys = *ls.sys;
        const auto u = fixedField(sys);
        sys.beginTimeStep();
        const auto base = assembleLaws(sys, u);

        Real largest_column = 0.0;
        for (const auto& [label, column] : base.state_columns) {
            const auto slash = label.find('/');
            const auto instance = label.substr(0, slash);
            const auto state = label.substr(slash + 1);
            const auto& names = stateNamesOf(instance);
            const auto index = static_cast<std::size_t>(
                std::distance(names.begin(), std::find(names.begin(), names.end(), state)));
            auto work = sys.auxiliaryStateManager().getBlock(instance).work();
            ASSERT_LT(index, work.size());
            constexpr Real h = 0.25;
            const Real saved = work[index];
            work[index] = saved + h;
            const auto moved = assembleLaws(sys, u);
            sys.auxiliaryStateManager().getBlock(instance).work()[index] = saved;
            for (std::size_t i = 0; i < column.size(); ++i) {
                const Real fd = (moved.residual[i] - base.residual[i]) / h;
                EXPECT_NEAR(fd, column[i], 1e-12) << (reversed ? "reversed " : "") << label << " row " << i;
                largest_column = std::max(largest_column, std::abs(column[i]));
            }
        }
        EXPECT_GT(largest_column, 0.1);
    }
}

// The inlined output names the state of its own instance, and the installed
// form reads it through a slot bound to that instance.
TEST(FormsInstaller, InlinedBoundaryLawOutputNamesItsInstanceState)
{
    using namespace boundary_law_instances;
    auto ls = buildLawSystem(lawApplications());
    auto& sys = *ls.sys;

    const auto b_output = sys.loweredAuxiliaryOutputExpr("law_b/y");
    ASSERT_TRUE(b_output.has_value());
    const auto text = b_output->toString();
    EXPECT_NE(text.find("aux(law_b/w)"), std::string::npos) << text;
    EXPECT_EQ(text.find("law_a"), std::string::npos) << text;

    // The eliminated algebraic law keeps no state; the differential ones
    // each bind their own first state.
    const auto& references = sys.auxiliaryStateReferences();
    ASSERT_EQ(references.size(), 2u);
    EXPECT_EQ(references[0].instance_name, "law_a");
    EXPECT_EQ(references[0].state_name, "z");
    EXPECT_EQ(references[0].state_index, 0u);
    EXPECT_EQ(references[1].instance_name, "law_b");
    EXPECT_EQ(references[1].state_name, "w");
    EXPECT_EQ(references[1].state_index, 0u);
    EXPECT_EQ(sys.bindAuxiliaryStateReference("law_b/w"), 1u);

    sys.beginTimeStep();
    const auto values = sys.auxiliaryStateValues();
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values[0], 5.0);
    EXPECT_EQ(values[1], 2.0);
}

// The in-memory auxiliary checkpoint packs blocks by position and size, so
// it restores only into a system whose applications were declared in the
// same order.  Into the reversed declaration order, the equal-sized blocks
// of law_a and law_c exchange their values; a durable restart must key the
// blocks by instance (AuxiliaryStateManager::restartSchema).
TEST(FormsInstaller, AuxiliaryCheckpointRestoresBlocksByPosition)
{
    using namespace boundary_law_instances;
    auto forward_apps = lawApplications();
    auto reverse_apps = forward_apps;
    std::reverse(reverse_apps.begin(), reverse_apps.end());
    auto forward = buildLawSystem(forward_apps);
    auto reverse = buildLawSystem(reverse_apps);

    forward.sys->auxiliaryStateManager().getBlock("law_a").work()[0] = 5.5;
    forward.sys->auxiliaryStateManager().getBlock("law_c").work()[0] = -3.25;
    const auto checkpoint = forward.sys->checkpointAuxiliaryState();
    reverse.sys->restoreAuxiliaryState(checkpoint);

    EXPECT_EQ(reverse.sys->auxiliaryStateManager().getBlock("law_c").work()[0], 5.5);
    EXPECT_EQ(reverse.sys->auxiliaryStateManager().getBlock("law_a").work()[0], -3.25);
    EXPECT_EQ(reverse.sys->auxiliaryStateManager().getBlock("law_b").work()[0], 2.0);
}

namespace {

void collectAuxiliaryInputSlots(const svmp::FE::forms::FormExprNode& node,
                                std::set<std::uint32_t>& slots)
{
    if (node.type() == svmp::FE::forms::FormExprType::AuxiliaryInputRef && node.slotIndex()) {
        slots.insert(*node.slotIndex());
    }
    for (const auto& child : node.childrenShared()) {
        if (child) {
            collectAuxiliaryInputSlots(*child, slots);
        }
    }
}

} // namespace

// A model whose two input ports are bound to input-registry slots 1 and 2
// reads each port's own input once its output is inlined: a resolved
// registry slot is not read again as a model-local port.
TEST(FormsInstaller, InlinedOutputReadsEachInputPortFromItsOwnRegistrySlot)
{
    using namespace svmp::FE::systems;
    using svmp::FE::forms::FormExpr;
    constexpr int face_a = 41;
    constexpr int face_b = 42;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraTwoBoundaryFaceMeshAccess>(face_a, face_b);
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    const auto u = FormExpr::stateField(u_field, *space, "u");
    const auto v = FormExpr::testFunction(*space, "v");

    const auto schedule = AuxiliaryInputUpdateSchedule::EachNonlinearIteration;
    (void)sys.auxiliaryInput(quantity("pad_flow", FunctionalKind::Integral, u.ds(face_b)), schedule);
    auto first = sys.auxiliaryInput(quantity("first_flow", FunctionalKind::Integral, u.ds(face_a)), schedule);
    auto second = sys.auxiliaryInput(
        quantity("second_flow", FunctionalKind::Integral, (FormExpr::constant(2.0) * u).ds(face_a)), schedule);
    const auto& registry = sys.auxiliaryInputRegistry();
    ASSERT_EQ(registry.slotOf("first_flow"), 1u);
    ASSERT_EQ(registry.slotOf("second_flow"), 2u);

    static const auto model = aux::model("two_input_law", [](ModelFacade& m) {
        auto Q1 = m.input("Q1");
        auto Q2 = m.input("Q2");
        auto z = m.state("z");
        m << ddt(z) == Q1 - z;
        m << out("y") == Q1 + 10.0 * Q2;
    });
    auto law = sys.deploy(use(model).name("two_input").boundary(face_a).bind("Q1", first).bind("Q2", second)
                              .initialState({{"z", 0.0}}));
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() + (law.output("y") * v).ds(face_a));

    const auto lowered = sys.loweredAuxiliaryOutputExpr("two_input/y");
    ASSERT_TRUE(lowered.has_value());
    ASSERT_NE(lowered->node(), nullptr);
    std::set<std::uint32_t> slots;
    collectAuxiliaryInputSlots(*lowered->node(), slots);
    EXPECT_EQ(slots, (std::set<std::uint32_t>{1u, 2u})) << lowered->toString();
}

TEST(FormsInstaller, BoundaryConditionManagerPreservesAuxiliaryOutputMetadataUntilInstall)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    const int marker = 55;
    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    const auto Q = sys.boundaryIntegral(u, marker);

    auto model = AuxiliaryModelBuilder("resistive_bc")
                     .input("Q")
                     .state("P", AuxiliaryVariableKind::Algebraic)
                     .param("Rp")
                     .algebraic("P", modelState("P") - modelParam("Rp") * modelInput("Q"))
                     .output("P_out", modelState("P"))
                     .build();

    auto inst = sys.deploy(
        use(model).name("resistive_bc_inst")
            .boundary(marker)
            .monolithic()
            .param("Rp", 110.0)
            .bind("Q", Q)
            .initialState({{"P", 0.0}}));

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::make_unique<forms::bc::NaturalBC>(marker, inst.output("P_out")));

    auto residual = inner(grad(u), grad(v)).dx();
    bc_manager.applyAll(sys, residual, u, v, u_field);
    (void)installFormulation(sys, "op", {u_field}, residual);

    const auto output_id = sys.auxiliaryOutputIdOf("resistive_bc_inst", "P_out");
    ASSERT_NE(output_id, static_cast<std::size_t>(-1));

    const auto& recs = sys.formulationRecords();
    ASSERT_EQ(recs.size(), 1u);
    ASSERT_EQ(recs[0].block_residual_exprs.size(), 1u);
    ASSERT_NE(recs[0].block_residual_exprs[0].second, nullptr);
    EXPECT_TRUE(exprContainsType(
        *recs[0].block_residual_exprs[0].second,
        forms::FormExprType::AuxiliaryOutputRef));

    const auto ref_id = firstAuxiliaryOutputRefIndex(*recs[0].block_residual_exprs[0].second);
    ASSERT_TRUE(ref_id.has_value());
    EXPECT_EQ(*ref_id, output_id);

    const auto consumers = sys.consumersOfAuxiliaryOutput(output_id);
    ASSERT_EQ(consumers.size(), 1u);
    EXPECT_EQ(consumers[0].qualified_output_name, "resistive_bc_inst/P_out");
    EXPECT_EQ(consumers[0].operator_tag, "op");
}

TEST(FormsInstaller, QualifiedAuxiliaryOutputIdAndConsumersExistBeforeLayoutFinalization)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_identity"))
            .name("qp_identity_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto output_id = sys.auxiliaryOutputIdOf("qp_identity_inst", "P_out");
    ASSERT_NE(output_id, static_cast<std::size_t>(-1));
    const auto* desc = sys.auxiliaryOutputDescriptor(output_id);
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->instance_name, "qp_identity_inst");
    EXPECT_EQ(desc->output_name, "P_out");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx());

    const auto consumers = sys.consumersOfAuxiliaryOutput(output_id);
    ASSERT_EQ(consumers.size(), 1u);
    EXPECT_EQ(consumers[0].qualified_output_name, "qp_identity_inst/P_out");
    EXPECT_EQ(consumers[0].operator_tag, "op");
    EXPECT_EQ(consumers[0].reference_field, u_field);
}

TEST(FormsInstaller, CellScopedAuxiliaryOutputResolvesPerCurrentCell)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<TwoCellTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto model = AuxiliaryModelBuilder("cell_output")
        .state("x")
        .ode("x", forms::FormExpr::constant(0.0))
        .output("P_out", modelState("x"))
        .build();

    auto inst = sys.deploy(
        use(model).name("cell_output_inst")
            .scope(AuxiliaryStateScope::Cell)
            .partitioned("BackwardEuler")
            .entityCount(2)
            .initialize({0.0}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    const auto residual_form = (u * v).dx() - (inst.output("P_out") * v).dx();
    (void)installFormulation(sys, "op", {u_field}, residual_form);

    SetupInputs inputs;
    inputs.topology_override = twoCellTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();
    sys.beginTimeStep();

    std::vector<Real> sol(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
    SystemStateView state;
    state.u = sol;
    state.time = 0.0;
    state.dt = 0.1;

    auto assembleResidual = [&](std::vector<Real> cell_values) {
        auto& blk = sys.auxiliaryStateManager().getBlock("cell_output_inst");
        blk.initialize(cell_values);
        sys.prepareAuxiliaryForAssembly(state, /*is_nonlinear_iteration=*/false);

        svmp::FE::assembly::DenseVectorView out(
            static_cast<svmp::FE::GlobalIndex>(sol.size()));
        out.zero();

        AssemblyRequest req;
        req.op = "op";
        req.want_vector = true;
        req.want_matrix = false;

        const auto result = sys.assemble(req, state, nullptr, &out);
        EXPECT_TRUE(result.success);

        std::vector<Real> values(sol.size(), 0.0);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = out.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        }
        return values;
    };

    const auto cell0_only = assembleResidual({1.0, 0.0});
    ASSERT_EQ(cell0_only.size(), 2u);
    EXPECT_GT(std::abs(cell0_only[0]), 1e-12);
    EXPECT_NEAR(cell0_only[1], 0.0, 1e-12);

    const auto cell1_only = assembleResidual({0.0, 1.0});
    ASSERT_EQ(cell1_only.size(), 2u);
    EXPECT_NEAR(cell1_only[0], 0.0, 1e-12);
    EXPECT_GT(std::abs(cell1_only[1]), 1e-12);
}

void expectSingleConsumerQuadratureLayout(int requested_order, std::size_t expected_points)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_auto"))
            .name("qp_auto_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    FormInstallOptions options;
    options.minimum_cell_quadrature_order = requested_order;
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx(), options);

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_auto_inst"));
    auto& block = sys.auxiliaryStateManager().getBlock("qp_auto_inst");
    EXPECT_EQ(block.entityCount(), expected_points);
}

TEST(FormsInstaller, QuadraturePointAutoLayoutSingleConsumerDerivesCount)
{
    expectSingleConsumerQuadratureLayout(0, 4u);
}

TEST(FormsInstaller, QuadraturePointLayoutUsesTheDegreeRequestedByItsForm)
{
    const auto rule = svmp::FE::quadrature::QuadratureFactory::create(svmp::FE::ElementType::Tetra4, 5);
    ASSERT_GT(rule->num_points(), 4u);
    expectSingleConsumerQuadratureLayout(5, rule->num_points());
}

TEST(FormsInstaller, QuadraturePointRegionRestrictedAutoLayoutUsesCoveredCellsOnly)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<TwoCellTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    AuxiliaryDeploymentRegion region;
    region.explicit_entities = {1};

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_region"))
            .name("qp_region_inst")
            .quadraturePoint()
            .region(region)
            .monolithic()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx());

    SetupInputs inputs;
    inputs.topology_override = twoCellTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_region_inst"));
    auto& block = sys.auxiliaryStateManager().getBlock("qp_region_inst");
    EXPECT_EQ(block.entityCount(), 4u);
}

TEST(FormsInstaller, DormantUnusedQuadraturePointDeploymentDoesNotMaterialize)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    sys.deploy(
        use(makeScalarOutputModel("qp_dormant"))
            .name("qp_dormant_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    EXPECT_FALSE(sys.auxiliaryStateManager().hasBlock("qp_dormant_inst"));
}

TEST(FormsInstaller, ForcedActiveQuadraturePointWithoutConsumerThrows)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    sys.deploy(
        use(makeScalarOutputModel("qp_forced"))
            .name("qp_forced_inst")
            .quadraturePoint()
            .monolithic()
            .alwaysActive()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(sys.finalizeAuxiliaryLayout(), svmp::FE::systems::InvalidStateException);
}

TEST(FormsInstaller, UnselectedQuadraturePointVariantStaysDormant)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto active = sys.deploy(
        use(makeScalarOutputModel("qp_variant_active"))
            .name("qp_variant_a")
            .quadraturePoint()
            .variant("ep_model", "a")
            .monolithic()
            .initialize({0.25}));
    (void)sys.deploy(
        use(makeScalarOutputModel("qp_variant_inactive"))
            .name("qp_variant_b")
            .quadraturePoint()
            .variant("ep_model", "b")
            .monolithic()
            .initialize({0.5}));
    sys.selectAuxiliaryVariant("ep_model", "a");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (active.output("P_out") * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    EXPECT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_variant_a"));
    EXPECT_FALSE(sys.auxiliaryStateManager().hasBlock("qp_variant_b"));
}

TEST(FormsInstaller, ReferencingUnselectedQuadraturePointVariantThrows)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    (void)sys.deploy(
        use(makeScalarOutputModel("qp_variant_selected"))
            .name("qp_variant_selected")
            .quadraturePoint()
            .variant("ep_model", "a")
            .monolithic()
            .initialize({0.25}));
    auto inactive = sys.deploy(
        use(makeScalarOutputModel("qp_variant_unselected"))
            .name("qp_variant_unselected")
            .quadraturePoint()
            .variant("ep_model", "b")
            .monolithic()
            .initialize({0.5}));
    sys.selectAuxiliaryVariant("ep_model", "a");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inactive.output("P_out") * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(sys.finalizeAuxiliaryLayout(), svmp::FE::systems::InvalidStateException);
}

TEST(FormsInstaller, VariantSelectionIsFrozenAfterSetup)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    (void)sys.deploy(
        use(makeScalarOutputModel("qp_variant_freeze"))
            .name("qp_variant_freeze_a")
            .quadraturePoint()
            .variant("ep_model", "a")
            .monolithic()
            .initialize({0.25}));
    sys.selectAuxiliaryVariant("ep_model", "a");

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(sys.selectAuxiliaryVariant("ep_model", "b"),
                 svmp::FE::systems::InvalidStateException);
}

TEST(FormsInstaller, QuadraturePointBoundaryConsumerIsRejected)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    const int marker = 42;
    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_boundary"))
            .name("qp_boundary_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).ds(marker));

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(sys.finalizeAuxiliaryLayout(), svmp::FE::InvalidArgumentException);
}

TEST(FormsInstaller, QuadraturePointQuadratureFromOperatorSupportsForcedExternalLayout)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    (void)sys.deploy(
        use(makeScalarOutputModel("qp_hint_operator"))
            .name("qp_hint_operator_inst")
            .quadraturePoint()
            .quadratureFromOperator("op")
            .monolithic()
            .alwaysActive()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    const auto expected_qp =
        numAuxiliaryCellQuadraturePoints(*mesh, *space, /*cell_id=*/0);
    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_hint_operator_inst"));
    EXPECT_EQ(sys.auxiliaryStateManager().getBlock("qp_hint_operator_inst").entityCount(),
              expected_qp);
}

TEST(FormsInstaller, QuadraturePointQuadratureLikeFieldSupportsConstraintOnlyActivation)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    const int marker = 42;
    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    (void)sys.deploy(
        use(makeScalarOutputModel("qp_hint_constraint"))
            .name("qp_hint_constraint_inst")
            .quadraturePoint()
            .quadratureLike(u_field)
            .monolithic()
            .initialize({0.25})
            .drivesStrongDirichlet(u_field, marker, "P_out"));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    const auto expected_qp =
        numAuxiliaryCellQuadraturePoints(*mesh, *space, /*cell_id=*/0);
    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_hint_constraint_inst"));
    EXPECT_EQ(sys.auxiliaryStateManager().getBlock("qp_hint_constraint_inst").entityCount(),
              expected_qp);
}

TEST(FormsInstaller, QuadraturePointExplicitOffsetsMatchingConsumerAreAccepted)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_offsets_ok"))
            .name("qp_offsets_ok_inst")
            .quadraturePoint()
            .monolithic()
            .qpOffsets({0, 4})
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_offsets_ok_inst"));
    EXPECT_EQ(sys.auxiliaryStateManager().getBlock("qp_offsets_ok_inst").entityCount(), 4u);
}

static void expectExplicitOffsetsRejectConsumer(std::size_t count, bool second_consumer)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_offsets_bad"))
            .name("qp_offsets_bad_inst")
            .quadraturePoint()
            .monolithic()
            .qpOffsets({0, count})
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx());

    if (second_consumer) {
        sys.addOperator("higher_degree");
        FormInstallOptions options;
        options.minimum_cell_quadrature_order = 5;
        (void)installFormulation(sys, "higher_degree", {u_field},
            (u * v).dx() - (inst.output("P_out") * v).dx(), options);
    }

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(sys.finalizeAuxiliaryLayout(), svmp::FE::InvalidArgumentException);
}

TEST(FormsInstaller, QuadraturePointExplicitOffsetsMismatchConsumerRejected)
{
    expectExplicitOffsetsRejectConsumer(2, false);
}

TEST(FormsInstaller, QuadraturePointExplicitOffsetsMustMatchEveryDegree)
{
    expectExplicitOffsetsRejectConsumer(4, true);
}

TEST(FormsInstaller, QuadraturePointOwnedCellInferenceUsesOwnedSubset)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<TwoCellOwnedSubsetTetraMeshAccess>();
    auto space = std::make_shared<spaces::L2Space>(ElementType::Tetra4, /*order=*/0);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_owned_subset"))
            .name("qp_owned_subset_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx());

    SetupInputs inputs;
    inputs.topology_override = twoCellTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_owned_subset_inst"));
    EXPECT_EQ(sys.auxiliaryStateManager().getBlock("qp_owned_subset_inst").entityCount(), 4u);
}

TEST(FormsInstaller, QuadraturePointAutoLayoutSupportsVariablePerCellQuadratureCounts)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<TwoCellTetraMeshAccess>();
    auto space = std::make_shared<VariableQuadratureTetraSpace>();

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_variable_q"))
            .name("qp_variable_q_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto u = forms::FormExpr::stateField(u_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    (void)installFormulation(sys, "op", {u_field}, (u * v).dx() - (inst.output("P_out") * v).dx());

    SetupInputs inputs;
    inputs.topology_override = twoCellTetraTopology();
    sys.setup({}, inputs);
    sys.finalizeAuxiliaryLayout();

    const auto expected_cell0 =
        numAuxiliaryCellQuadraturePoints(*mesh, *space, /*cell_id=*/0);
    const auto expected_cell1 =
        numAuxiliaryCellQuadraturePoints(*mesh, *space, /*cell_id=*/1);

    ASSERT_TRUE(sys.auxiliaryStateManager().hasBlock("qp_variable_q_inst"));
    EXPECT_EQ(sys.auxiliaryStateManager().getBlock("qp_variable_q_inst").entityCount(),
              expected_cell0 + expected_cell1);
    EXPECT_NE(expected_cell0, expected_cell1);
}

TEST(FormsInstaller, QuadraturePointConflictingConsumerSpacesAreRejected)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto low_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto high_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/2);

    FESystem sys(mesh);
    const auto u_low = sys.addField(FieldSpec{.name = "u_low", .space = low_space, .components = 1});
    const auto u_high = sys.addField(FieldSpec{.name = "u_high", .space = high_space, .components = 1});
    sys.addOperator("op_low");
    sys.addOperator("op_high");

    auto inst = sys.deploy(
        use(makeScalarOutputModel("qp_conflict"))
            .name("qp_conflict_inst")
            .quadraturePoint()
            .monolithic()
            .initialize({0.25}));

    const auto ul = forms::FormExpr::stateField(u_low, *low_space, "u_low");
    const auto vl = forms::FormExpr::testFunction(*low_space, "v_low");
    (void)installFormulation(sys, "op_low", {u_low}, (ul * vl).dx() - (inst.output("P_out") * vl).dx());

    const auto uh = forms::FormExpr::stateField(u_high, *high_space, "u_high");
    const auto vh = forms::FormExpr::testFunction(*high_space, "v_high");
    (void)installFormulation(sys, "op_high", {u_high}, (uh * vh).dx() - (inst.output("P_out") * vh).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(sys.finalizeAuxiliaryLayout(), svmp::FE::InvalidArgumentException);
}

// ---------------------------------------------------------------------------
//  Guardrail tests for FE-coupled helpers
// ---------------------------------------------------------------------------

TEST(FormsInstaller, RegisterSampledFieldInput_ThrowsBeforeSetup)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    // Do NOT call setup().

    EXPECT_THROW(
        sys.registerSampledFieldInput("u_sampled", "u", 4),
        InvalidStateException);
}

TEST(FormsInstaller, RegisterBoundaryNodalSumInput_ThrowsBeforeSetup)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(1);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    sys.addField(FieldSpec{.name = "p", .space = space, .components = 1});

    EXPECT_THROW(
        sys.registerBoundaryNodalSumInput("p_bnd", "p", 1),
        InvalidStateException);
}

TEST(FormsInstaller, RegisterSampledFieldInput_RejectsNonVertexSpace)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    // HCurl space has edge DOFs, no vertex DOFs.
    auto hcurl = std::make_shared<spaces::HCurlSpace>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto e_field = sys.addField(FieldSpec{.name = "E", .space = hcurl, .components = 3});
    sys.addOperator("op");

    // Install a dummy form so setup() builds DOF handlers.
    const auto u = forms::FormExpr::stateField(e_field, *hcurl, "E");
    const auto v = forms::FormExpr::testFunction(*hcurl, "v");
    installFormulation(sys, "op", {e_field}, forms::inner(u, v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    // HCurl space should have no vertex DOFs → rejection.
    EXPECT_THROW(
        sys.registerSampledFieldInput("E_sampled", "E", 4),
        InvalidArgumentException);
}

TEST(FormsInstaller, RegisterBoundaryNodalSumInput_RejectsNonVertexSpace)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;

    auto mesh = std::make_shared<forms::test::SingleTetraOneBoundaryFaceMeshAccess>(1);
    auto hcurl = std::make_shared<spaces::HCurlSpace>(ElementType::Tetra4, /*order=*/1);

    FESystem sys(mesh);
    const auto e_field = sys.addField(FieldSpec{.name = "E", .space = hcurl, .components = 3});
    sys.addOperator("op");

    const auto u = forms::FormExpr::stateField(e_field, *hcurl, "E");
    const auto v = forms::FormExpr::testFunction(*hcurl, "v");
    installFormulation(sys, "op", {e_field}, forms::inner(u, v).dx());

    SetupInputs inputs;
    inputs.topology_override = singleTetraTopology();
    sys.setup({}, inputs);

    EXPECT_THROW(
        sys.registerBoundaryNodalSumInput("E_bnd", "E", 1),
        InvalidArgumentException);
}

TEST(FormsInstaller, FieldToFieldOperator_Rejected)
{
    using namespace svmp::FE::systems;

    // Different field names.
    EXPECT_THROW(
        AuxiliaryOperatorBuilder("bad_op")
            .source("field:velocity")
            .target("field:pressure")
            .residual([](const AuxiliaryOperatorContext&, std::span<Real>) {})
            .build(),
        std::invalid_argument);

    // Same field name — also rejected (not misclassified as AuxSelf).
    EXPECT_THROW(
        AuxiliaryOperatorBuilder("bad_self")
            .source("field:u")
            .target("field:u")
            .residual([](const AuxiliaryOperatorContext&, std::span<Real>) {})
            .build(),
        std::invalid_argument);
}

TEST(FormsInstaller, FormsInstaller_MismatchedFieldSpaces_Behavior)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto space_field = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto space_form = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/2);

    svmp::FE::systems::FESystem sys(mesh);
    const auto u_field = sys.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space_field, .components = 1});
    sys.addOperator("op");

    const auto u = svmp::FE::forms::FormExpr::trialFunction(*space_form, "u");
    const auto v = svmp::FE::forms::FormExpr::testFunction(*space_form, "v");
    const auto residual_form = (u * v).dx();

    EXPECT_THROW((void)svmp::FE::systems::installResidualForm(sys, "op", u_field, u_field, residual_form),
                 svmp::FE::InvalidArgumentException);
}

namespace {

enum class VolumeSelectorTestRoute : std::uint8_t {
    Direct,
    Selector
};

enum class VolumeSelectorTestRegion : std::uint8_t {
    Full,
    Small,
    Large,
    Dry
};

struct VolumeSelectorTestCase {
    std::string_view name;
    bool full_volume{false};
    int marker{-1};
    svmp::FE::forms::CutVolumeSide form_side{
        svmp::FE::forms::CutVolumeSide::Negative};
    svmp::FE::geometry::CutIntegrationSide geometry_side{
        svmp::FE::geometry::CutIntegrationSide::Negative};
    std::array<Real, 4> level_set_values{};
    std::optional<svmp::FE::geometry::CutIntegrationSide> retained_side{};
    std::string_view domain_id{};
    VolumeSelectorTestRegion region{VolumeSelectorTestRegion::Dry};
    Real volume{0.0};
    std::array<Real, 3> first_moments{};
};

struct VolumeSelectorMoments {
    Real one{0.0};
    Real x{0.0};
    Real y{0.0};
    Real z{0.0};

    [[nodiscard]] friend bool operator==(
        const VolumeSelectorMoments&,
        const VolumeSelectorMoments&) noexcept = default;
};

struct VolumeSelectorAssemblyResult {
    std::array<Real, 4> residual{};
    std::array<Real, 16> jacobian{};
    std::array<Real, 4> recovered_load{};
    VolumeSelectorMoments selected_moments{};
    VolumeSelectorMoments complementary_moments{};
    std::size_t retained_rule_count{0u};
    std::size_t selected_rule_count{0u};
    std::size_t complementary_rule_count{0u};
    bool selected_rule_is_full_cell{false};
    GlobalIndex elements_assembled{0};
};

void requireVolumeSelectorCondition(
    bool condition,
    std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

std::array<VolumeSelectorTestCase, 7> volumeSelectorTestCases()
{
    using FormSide = svmp::FE::forms::CutVolumeSide;
    using GeometrySide = svmp::FE::geometry::CutIntegrationSide;
    return {{
        VolumeSelectorTestCase{
            .name = "full",
            .full_volume = true,
            .region = VolumeSelectorTestRegion::Full,
            .volume = Real{1.0} / Real{6.0},
            .first_moments = {{Real{1.0} / Real{24.0},
                               Real{1.0} / Real{24.0},
                               Real{1.0} / Real{24.0}}},
        },
        VolumeSelectorTestCase{
            .name = "small-negative-both",
            .marker = 731,
            .form_side = FormSide::Negative,
            .geometry_side = GeometrySide::Negative,
            .level_set_values = {{-0.5, 0.5, 0.5, 0.5}},
            .domain_id = "volume-selector-small",
            .region = VolumeSelectorTestRegion::Small,
            .volume = Real{1.0} / Real{48.0},
            .first_moments = {{Real{1.0} / Real{384.0},
                               Real{1.0} / Real{384.0},
                               Real{1.0} / Real{384.0}}},
        },
        VolumeSelectorTestCase{
            .name = "large-positive-both",
            .marker = 731,
            .form_side = FormSide::Positive,
            .geometry_side = GeometrySide::Positive,
            .level_set_values = {{-0.5, 0.5, 0.5, 0.5}},
            .domain_id = "volume-selector-small",
            .region = VolumeSelectorTestRegion::Large,
            .volume = Real{7.0} / Real{48.0},
            .first_moments = {{Real{5.0} / Real{128.0},
                               Real{5.0} / Real{128.0},
                               Real{5.0} / Real{128.0}}},
        },
        VolumeSelectorTestCase{
            .name = "second-marker-large-negative",
            .marker = 907,
            .form_side = FormSide::Negative,
            .geometry_side = GeometrySide::Negative,
            .level_set_values = {{0.5, -0.5, -0.5, -0.5}},
            .domain_id = "volume-selector-large",
            .region = VolumeSelectorTestRegion::Large,
            .volume = Real{7.0} / Real{48.0},
            .first_moments = {{Real{5.0} / Real{128.0},
                               Real{5.0} / Real{128.0},
                               Real{5.0} / Real{128.0}}},
        },
        VolumeSelectorTestCase{
            .name = "small-negative-only",
            .marker = 731,
            .form_side = FormSide::Negative,
            .geometry_side = GeometrySide::Negative,
            .level_set_values = {{-0.5, 0.5, 0.5, 0.5}},
            .retained_side = GeometrySide::Negative,
            .domain_id = "volume-selector-small",
            .region = VolumeSelectorTestRegion::Small,
            .volume = Real{1.0} / Real{48.0},
            .first_moments = {{Real{1.0} / Real{384.0},
                               Real{1.0} / Real{384.0},
                               Real{1.0} / Real{384.0}}},
        },
        VolumeSelectorTestCase{
            .name = "fully-wet-negative",
            .marker = 731,
            .form_side = FormSide::Negative,
            .geometry_side = GeometrySide::Negative,
            .level_set_values = {{-1.0, -1.0, -1.0, -1.0}},
            .retained_side = GeometrySide::Negative,
            .domain_id = "volume-selector-small",
            .region = VolumeSelectorTestRegion::Full,
            .volume = Real{1.0} / Real{6.0},
            .first_moments = {{Real{1.0} / Real{24.0},
                               Real{1.0} / Real{24.0},
                               Real{1.0} / Real{24.0}}},
        },
        VolumeSelectorTestCase{
            .name = "exactly-dry-negative",
            .marker = 731,
            .form_side = FormSide::Negative,
            .geometry_side = GeometrySide::Negative,
            .level_set_values = {{1.0, 1.0, 1.0, 1.0}},
            .retained_side = GeometrySide::Negative,
            .domain_id = "volume-selector-small",
            .region = VolumeSelectorTestRegion::Dry,
        },
    }};
}

VolumeSelectorMoments volumeSelectorMoments(
    const std::vector<const svmp::FE::geometry::CutQuadratureRule*>& rules)
{
    VolumeSelectorMoments moments;
    for (const auto* rule : rules) {
        EXPECT_NE(rule, nullptr);
        if (rule == nullptr) {
            continue;
        }
        for (const auto& point : rule->points) {
            moments.one += point.weight;
            moments.x += point.weight * point.point[0];
            moments.y += point.weight * point.point[1];
            moments.z += point.weight * point.point[2];
        }
    }
    return moments;
}

std::array<Real, 16> volumeSelectorExpectedMass(
    VolumeSelectorTestRegion region)
{
    // On the unit tetrahedron, integral_T x^a y^b z^c =
    // a!b!c!/(a+b+c+3)!; on x+y+z <= 1/2 it gains the factor
    // 2^(-(a+b+c+3)). With lambda0=1-x-y-z and lambda1..3=x,y,z,
    // the full and small entries below are integral lambda_i lambda_j.
    std::array<Real, 16> full{};
    std::array<Real, 16> small{};
    for (std::size_t i = 0u; i < 4u; ++i) {
        for (std::size_t j = 0u; j < 4u; ++j) {
            full[i * 4u + j] = i == j
                                   ? Real{1.0} / Real{60.0}
                                   : Real{1.0} / Real{120.0};
        }
    }
    small[0] = Real{1.0} / Real{120.0};
    for (std::size_t i = 1u; i < 4u; ++i) {
        small[i] = Real{1.0} / Real{640.0};
        small[i * 4u] = Real{1.0} / Real{640.0};
        for (std::size_t j = 1u; j < 4u; ++j) {
            small[i * 4u + j] = i == j
                                     ? Real{1.0} / Real{1920.0}
                                     : Real{1.0} / Real{3840.0};
        }
    }
    if (region == VolumeSelectorTestRegion::Full) {
        return full;
    }
    if (region == VolumeSelectorTestRegion::Small) {
        return small;
    }
    if (region == VolumeSelectorTestRegion::Large) {
        for (std::size_t i = 0u; i < full.size(); ++i) {
            full[i] -= small[i];
        }
        return full;
    }
    return {};
}

std::array<Real, 16> volumeSelectorExpectedJacobian(
    const VolumeSelectorTestCase& test_case)
{
    constexpr std::array<Real, 16> stiffness_per_volume{{
        3.0, -1.0, -1.0, -1.0,
        -1.0, 1.0, 0.0, 0.0,
        -1.0, 0.0, 1.0, 0.0,
        -1.0, 0.0, 0.0, 1.0,
    }};
    auto jacobian = volumeSelectorExpectedMass(test_case.region);
    for (std::size_t i = 0u; i < jacobian.size(); ++i) {
        jacobian[i] += test_case.volume * stiffness_per_volume[i];
    }
    return jacobian;
}

std::array<Real, 4> volumeSelectorExpectedLoad(
    const VolumeSelectorTestCase& test_case)
{
    return {{
        -(test_case.volume - test_case.first_moments[0] -
          test_case.first_moments[1] - test_case.first_moments[2]),
        -test_case.first_moments[0],
        -test_case.first_moments[1],
        -test_case.first_moments[2],
    }};
}

std::array<Real, 4> volumeSelectorExpectedResidual(
    const std::array<Real, 16>& jacobian,
    const std::array<Real, 4>& load)
{
    constexpr std::array<Real, 4> state{{1.0, 2.0, 3.0, 4.0}};
    std::array<Real, 4> residual = load;
    for (std::size_t i = 0u; i < 4u; ++i) {
        for (std::size_t j = 0u; j < 4u; ++j) {
            residual[i] += jacobian[i * 4u + j] * state[j];
        }
    }
    return residual;
}

VolumeSelectorAssemblyResult assembleVolumeSelectorCase(
    const VolumeSelectorTestCase& test_case,
    VolumeSelectorTestRoute route)
{
    namespace assembly = svmp::FE::assembly;
    namespace forms = svmp::FE::forms;
    namespace geometry = svmp::FE::geometry;
    namespace interfaces = svmp::FE::interfaces;
    namespace spaces = svmp::FE::spaces;
    namespace systems = svmp::FE::systems;

    SCOPED_TRACE(route == VolumeSelectorTestRoute::Direct
                     ? "route=direct"
                     : "route=selector");

    auto mesh = std::make_shared<forms::test::SingleTetraMeshAccess>();
    std::vector<GlobalIndex> physical_nodes;
    mesh->getCellNodes(0, physical_nodes);
    EXPECT_EQ(physical_nodes, (std::vector<GlobalIndex>{0, 1, 2, 3}));
    std::vector<std::array<Real, 3>> physical_coordinates;
    mesh->getCellCoordinates(0, physical_coordinates);
    EXPECT_EQ(physical_coordinates,
              (std::vector<std::array<Real, 3>>{
                  {{0.0, 0.0, 0.0}},
                  {{1.0, 0.0, 0.0}},
                  {{0.0, 1.0, 0.0}},
                  {{0.0, 0.0, 1.0}},
              }));
    const auto topology = singleTetraTopology();
    EXPECT_EQ(topology.cell_gids, (std::vector<GlobalIndex>{0}));

    auto space = std::make_shared<spaces::H1Space>(
        ElementType::Tetra4, /*order=*/1);
    systems::FESystem system(mesh);
    const auto unknown_field = system.addField(systems::FieldSpec{
        .name = "u",
        .space = space,
        .components = 1,
    });
    FieldId source_field = INVALID_FIELD_ID;
    if (!test_case.full_volume) {
        source_field = system.addField(systems::FieldSpec{
            .name = "level_set",
            .space = space,
            .components = 1,
            .source_kind = systems::FieldSourceKind::PrescribedData,
        });
    }
    system.addOperator("volume_selector_scalar");

    const auto u = forms::FormExpr::stateField(
        unknown_field, *space, "u");
    const auto v = forms::FormExpr::testFunction(
        unknown_field, *space, "v");
    const auto integrand =
        forms::inner(forms::grad(u), forms::grad(v)) + u * v -
        forms::FormExpr::constant(1.0) * v;
    const auto direct = test_case.full_volume
                            ? integrand.dx()
                            : integrand.dCutVolume(
                                  test_case.marker, test_case.form_side);
    const auto residual = route == VolumeSelectorTestRoute::Direct
                              ? direct
                              : forms::integrate(
                                    integrand,
                                    test_case.full_volume
                                        ? forms::VolumeIntegrationDomain::fullVolume()
                                        : forms::VolumeIntegrationDomain::cutVolume(
                                              test_case.marker,
                                              test_case.form_side));

    const auto installed = systems::installFormulation(
        system,
        "volume_selector_scalar",
        {unknown_field},
        residual);
    requireVolumeSelectorCondition(
        !installed.residual.empty() && installed.residual.front() != nullptr,
        "volume selector installation did not return a residual kernel");

    systems::SetupOptions setup_options;
    setup_options.assembler_name = "StandardAssembler";
    setup_options.assembly_options.threading =
        assembly::ThreadingStrategy::Sequential;
    setup_options.assembly_options.num_threads = 1;
    setup_options.assembly_options.use_batching = false;
    systems::SetupInputs setup_inputs;
    setup_inputs.topology_override = topology;
    system.setup(setup_options, setup_inputs);

    VolumeSelectorAssemblyResult observed;
    std::shared_ptr<assembly::CutIntegrationContext> cut_context;
    if (!test_case.full_volume) {
        system.setPrescribedFieldCoefficients(
            source_field,
            std::span<const Real>(test_case.level_set_values.data(),
                                  test_case.level_set_values.size()));
        interfaces::CutInterfaceDomainRequest request;
        request.source = interfaces::LevelSetInterfaceSource::fromField(
            source_field,
            system.dofLayoutRevision(),
            system.prescribedFieldRevision(source_field));
        request.generated_domain_id = std::string(test_case.domain_id);
        request.interface_marker = test_case.marker;
        request.isovalue = Real{0.0};
        request.volume_quadrature_order = 2;
        request.frame = geometry::CutGeometryFrame::Reference;
        interfaces::LevelSetInterfaceDomain generated_domain(request);
        interfaces::LevelSetCellCutInput cut_input;
        cut_input.parent_cell = 0;
        cut_input.element_type = ElementType::Tetra4;
        cut_input.node_coordinates = physical_coordinates;
        cut_input.level_set_values.assign(
            test_case.level_set_values.begin(),
            test_case.level_set_values.end());
        interfaces::appendLinearLevelSetCellCut3D(
            generated_domain, cut_input);

        cut_context = std::make_shared<assembly::CutIntegrationContext>();
        cut_context->addGeneratedInterfaceDomain(
            generated_domain,
            test_case.retained_side,
            std::string(test_case.domain_id));
        system.setCutIntegrationContext(cut_context);
        cut_context->assertGeneratedVolumeRulesCurrentForMarkerAndSide(
            test_case.marker, test_case.geometry_side);

        const auto* publication =
            cut_context->findGeneratedLevelSetInterfacePublicationProvenance(
                test_case.marker);
        requireVolumeSelectorCondition(
            publication != nullptr,
            "volume selector publication provenance is missing");
        EXPECT_EQ(publication->volume_side_filter, test_case.retained_side);
        EXPECT_EQ(publication->publication_domain_id, test_case.domain_id);
        EXPECT_EQ(publication->request.source.field_id, source_field);

        const auto selected_rules =
            cut_context->generatedVolumeRulesForMarkerAndSide(
                test_case.marker, test_case.geometry_side);
        const auto complementary_side =
            test_case.geometry_side == geometry::CutIntegrationSide::Negative
                ? geometry::CutIntegrationSide::Positive
                : geometry::CutIntegrationSide::Negative;
        const auto complementary_rules =
            cut_context->generatedVolumeRulesForMarkerAndSide(
                test_case.marker, complementary_side);
        observed.retained_rule_count = cut_context->volumeRules().size();
        observed.selected_rule_count = selected_rules.size();
        observed.complementary_rule_count = complementary_rules.size();
        observed.selected_moments = volumeSelectorMoments(selected_rules);
        observed.complementary_moments =
            volumeSelectorMoments(complementary_rules);

        const std::size_t expected_selected =
            test_case.region == VolumeSelectorTestRegion::Dry ? 0u : 1u;
        const std::size_t expected_complement =
            test_case.retained_side.has_value() ? 0u : 1u;
        EXPECT_EQ(observed.selected_rule_count, expected_selected);
        EXPECT_EQ(observed.complementary_rule_count, expected_complement);
        EXPECT_EQ(observed.retained_rule_count,
                  expected_selected + expected_complement);
        EXPECT_EQ(cut_context->generatedPrunedVolumeRuleCount(), 0u);
        EXPECT_EQ(cut_context->generatedPrunedVolumeMeasure(), Real{0.0});

        for (const auto* rule : selected_rules) {
            requireVolumeSelectorCondition(
                rule != nullptr,
                "volume selector selected a null rule");
            EXPECT_EQ(rule->side, test_case.geometry_side);
            EXPECT_EQ(rule->frame, geometry::CutGeometryFrame::Reference);
            EXPECT_EQ(rule->provenance.marker, test_case.marker);
            EXPECT_EQ(rule->provenance.parent_entity, 0);
            EXPECT_EQ(rule->provenance.parent_entity_global_id,
                      svmp::FE::INVALID_GLOBAL_INDEX);
            EXPECT_EQ(rule->exact_polynomial_order, 2);
            EXPECT_EQ(rule->provenance.requested_quadrature_order, 2);
            EXPECT_EQ(rule->provenance.achieved_quadrature_order, 2);
            Real weight_sum = 0.0;
            for (const auto& point : rule->points) {
                weight_sum += point.weight;
            }
            EXPECT_NEAR(rule->measure, weight_sum, 1.0e-14);
            observed.selected_rule_is_full_cell =
                rule->full_cell_equivalent;
        }

        if (!test_case.retained_side.has_value()) {
            EXPECT_NEAR(observed.selected_moments.one +
                            observed.complementary_moments.one,
                        Real{1.0} / Real{6.0}, 1.0e-14);
            EXPECT_NEAR(observed.selected_moments.x +
                            observed.complementary_moments.x,
                        Real{1.0} / Real{24.0}, 1.0e-14);
            EXPECT_NEAR(observed.selected_moments.y +
                            observed.complementary_moments.y,
                        Real{1.0} / Real{24.0}, 1.0e-14);
            EXPECT_NEAR(observed.selected_moments.z +
                            observed.complementary_moments.z,
                        Real{1.0} / Real{24.0}, 1.0e-14);
        } else {
            EXPECT_EQ(observed.complementary_moments,
                      VolumeSelectorMoments{});
        }
    }

    EXPECT_EQ(system.registeredFieldCount(),
              test_case.full_volume ? 1u : 2u);
    EXPECT_EQ(system.unknownFieldIdsInDofMapOrder(),
              (std::vector<FieldId>{unknown_field}));
    EXPECT_TRUE(system.fieldParticipatesInUnknownVector(unknown_field));
    if (!test_case.full_volume) {
        EXPECT_EQ(system.fieldRecord(source_field).source_kind,
                  systems::FieldSourceKind::PrescribedData);
        EXPECT_FALSE(system.fieldParticipatesInUnknownVector(source_field));
    }
    EXPECT_EQ(system.fieldDofOffset(unknown_field), 0);
    const auto cell_dofs =
        system.fieldDofHandler(unknown_field).getCellDofs(0);
    EXPECT_EQ(std::vector<GlobalIndex>(cell_dofs.begin(), cell_dofs.end()),
              (std::vector<GlobalIndex>{0, 1, 2, 3}));
    EXPECT_EQ(system.dofHandler().getNumDofs(), 4);
    EXPECT_EQ(system.constraints().numConstraints(), 0u);

    const auto& definition =
        system.operatorDefinition("volume_selector_scalar");
    if (test_case.full_volume) {
        requireVolumeSelectorCondition(
            definition.cells.size() == 1u,
            "full selector must install one cell kernel");
        EXPECT_TRUE(definition.cut_volumes.empty());
        EXPECT_EQ(definition.cells.front().test_field, unknown_field);
        EXPECT_EQ(definition.cells.front().trial_field, unknown_field);
    } else {
        EXPECT_TRUE(definition.cells.empty());
        requireVolumeSelectorCondition(
            definition.cut_volumes.size() == 1u,
            "cut selector must install one cut-volume kernel");
        EXPECT_EQ(definition.cut_volumes.front().marker, test_case.marker);
        EXPECT_EQ(definition.cut_volumes.front().side,
                  test_case.geometry_side);
        EXPECT_EQ(definition.cut_volumes.front().test_field, unknown_field);
        EXPECT_EQ(definition.cut_volumes.front().trial_field, unknown_field);
    }

    const auto& sparsity = system.sparsity("volume_selector_scalar");
    const auto row_ptr = sparsity.getRowPtr();
    const auto columns = sparsity.getColIndices();
    EXPECT_EQ(std::vector<GlobalIndex>(row_ptr.begin(), row_ptr.end()),
              (std::vector<GlobalIndex>{0, 4, 8, 12, 16}));
    EXPECT_EQ(std::vector<GlobalIndex>(columns.begin(), columns.end()),
              (std::vector<GlobalIndex>{
                  0, 1, 2, 3,
                  0, 1, 2, 3,
                  0, 1, 2, 3,
                  0, 1, 2, 3,
              }));

    constexpr std::array<Real, 4> state_values{{1.0, 2.0, 3.0, 4.0}};
    std::vector<Real> state_storage(
        state_values.begin(), state_values.end());
    systems::SystemStateView state;
    state.u = state_storage;
    systems::AssemblyRequest request;
    request.op = "volume_selector_scalar";
    request.want_matrix = true;
    request.want_vector = true;
    assembly::DenseSystemView output(4);
    output.zero();
    const auto assembly_result =
        system.assemble(request, state, &output, &output);
    requireVolumeSelectorCondition(
        assembly_result.success,
        assembly_result.error_message);
    observed.elements_assembled = assembly_result.elements_assembled;
    EXPECT_EQ(observed.elements_assembled,
              test_case.region == VolumeSelectorTestRegion::Dry ? 0 : 1);
    if (test_case.region == VolumeSelectorTestRegion::Dry) {
        EXPECT_EQ(assembly_result.matrix_entries_inserted, 0);
        EXPECT_EQ(assembly_result.vector_entries_inserted, 0);
    }

    for (std::size_t i = 0u; i < 4u; ++i) {
        observed.residual[i] =
            output.getVectorEntry(static_cast<GlobalIndex>(i));
        for (std::size_t j = 0u; j < 4u; ++j) {
            observed.jacobian[i * 4u + j] = output.getMatrixEntry(
                static_cast<GlobalIndex>(i),
                static_cast<GlobalIndex>(j));
            observed.recovered_load[i] -=
                observed.jacobian[i * 4u + j] * state_values[j];
        }
        observed.recovered_load[i] += observed.residual[i];
    }
    if (test_case.full_volume) {
        observed.selected_moments = VolumeSelectorMoments{
            .one = -(observed.recovered_load[0] +
                     observed.recovered_load[1] +
                     observed.recovered_load[2] +
                     observed.recovered_load[3]),
            .x = -observed.recovered_load[1],
            .y = -observed.recovered_load[2],
            .z = -observed.recovered_load[3],
        };
    }
    return observed;
}

void expectVolumeSelectorResult(
    const VolumeSelectorTestCase& test_case,
    const VolumeSelectorAssemblyResult& observed)
{
    const auto expected_jacobian =
        volumeSelectorExpectedJacobian(test_case);
    const auto expected_load = volumeSelectorExpectedLoad(test_case);
    const auto expected_residual =
        volumeSelectorExpectedResidual(expected_jacobian, expected_load);
    for (std::size_t i = 0u; i < observed.residual.size(); ++i) {
        if (test_case.region == VolumeSelectorTestRegion::Dry) {
            EXPECT_EQ(observed.residual[i], Real{0.0});
            EXPECT_EQ(observed.recovered_load[i], Real{0.0});
        } else {
            EXPECT_NEAR(observed.residual[i], expected_residual[i], 1.0e-12);
            EXPECT_NEAR(observed.recovered_load[i], expected_load[i], 1.0e-12);
        }
    }
    for (std::size_t i = 0u; i < observed.jacobian.size(); ++i) {
        if (test_case.region == VolumeSelectorTestRegion::Dry) {
            EXPECT_EQ(observed.jacobian[i], Real{0.0});
        } else {
            EXPECT_NEAR(observed.jacobian[i], expected_jacobian[i], 1.0e-12);
        }
    }
    EXPECT_NEAR(observed.selected_moments.one,
                test_case.volume, 1.0e-14);
    EXPECT_NEAR(observed.selected_moments.x,
                test_case.first_moments[0], 1.0e-14);
    EXPECT_NEAR(observed.selected_moments.y,
                test_case.first_moments[1], 1.0e-14);
    EXPECT_NEAR(observed.selected_moments.z,
                test_case.first_moments[2], 1.0e-14);
    EXPECT_EQ(observed.selected_rule_is_full_cell,
              !test_case.full_volume &&
                  test_case.region == VolumeSelectorTestRegion::Full);
}

} // namespace

TEST(FormsInstaller, VolumeIntegrationDomainPreservesScalarReactionDiffusion)
{
    for (const auto& test_case : volumeSelectorTestCases()) {
        SCOPED_TRACE(std::string("region=") + std::string(test_case.name));
        const auto direct = assembleVolumeSelectorCase(
            test_case, VolumeSelectorTestRoute::Direct);
        expectVolumeSelectorResult(test_case, direct);

        const auto selector = assembleVolumeSelectorCase(
            test_case, VolumeSelectorTestRoute::Selector);
        expectVolumeSelectorResult(test_case, selector);

        EXPECT_EQ(selector.residual, direct.residual);
        EXPECT_EQ(selector.jacobian, direct.jacobian);
        EXPECT_EQ(selector.recovered_load, direct.recovered_load);
        EXPECT_EQ(selector.selected_moments, direct.selected_moments);
        EXPECT_EQ(selector.complementary_moments,
                  direct.complementary_moments);
        EXPECT_EQ(selector.retained_rule_count,
                  direct.retained_rule_count);
        EXPECT_EQ(selector.selected_rule_count,
                  direct.selected_rule_count);
        EXPECT_EQ(selector.complementary_rule_count,
                  direct.complementary_rule_count);
        EXPECT_EQ(selector.selected_rule_is_full_cell,
                  direct.selected_rule_is_full_cell);
        EXPECT_EQ(selector.elements_assembled,
                  direct.elements_assembled);
    }
}

namespace {

/// The pressure rows of int grad(q).(currentCoordinate() + meshVelocity()) dx
/// (+ 0 p q) on one moving P1 triangle of an FESystem in the current
/// configuration, with the mesh displacement d of an ALE binding, optionally
/// installed with the binding's mesh-motion sensitivity.
std::vector<Real> movingFramePressureRows(bool compiled, bool vectorize, bool sensitivity)
{
    using namespace svmp::FE::forms;
    auto base = std::make_shared<svmp::MeshBase>();
    const std::vector<svmp::real_t> coordinates = {0.0, 0.0, 1.3, 0.0, 0.2, 0.9};
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Triangle;
    shape.num_corners = 3;
    shape.order = 1;
    base->build_from_arrays(2, coordinates, {0, 3}, {0, 1, 2}, std::vector<svmp::CellShape>(1, shape));
    base->finalize();
    auto mesh = svmp::create_mesh(std::move(base));

    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Triangle3, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 2);
    svmp::FE::systems::FESystem system(mesh, svmp::Configuration::Current);
    const auto p_id = system.addField(svmp::FE::systems::FieldSpec{.name = "p", .space = scalar, .components = 1});
    svmp::FE::systems::ALEBindingOptions ale_options;
    ale_options.enabled = true;
    ale_options.dimension = 2;
    ale_options.mesh_velocity_space = vector;
    ale_options.mesh_displacement_space = vector;
    ale_options.auto_register_mesh_displacement_field = true;
    const auto ale = svmp::FE::systems::resolveALEBinding(system, ale_options);
    const auto d_id = ale.mesh_displacement_field;
    const auto p = FormExpr::stateField(p_id, *scalar, "p");
    const auto q = FormExpr::testFunction(p_id, *scalar, "q");
    const auto d = FormExpr::stateField(d_id, *vector, "d");
    const auto psi = FormExpr::testFunction(d_id, *vector, "psi");
    svmp::FE::systems::FormInstallOptions install;
    install.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    install.compiler_options.jit.enable = compiled;
    install.compiler_options.jit.vectorize = vectorize;
    if (sensitivity) {
        ale.configureInstallOptions(install);
    }
    system.addOperator("rows");
    (void)svmp::FE::systems::installFormulation(
        system, "rows", {p_id},
        (inner(grad(q), currentCoordinate() + meshVelocity()) + FormExpr::constant(0.0) * p * q).dx(), install);
    (void)svmp::FE::systems::installFormulation(system, "rows", {d_id}, inner(grad(d), grad(psi)).dx(),
                                                svmp::FE::systems::FormInstallOptions{});
    svmp::FE::systems::SetupOptions setup_options;
    setup_options.use_constraints_in_assembly = false;
    system.setup(setup_options);

    const auto n = system.dofHandler().getNumDofs();
    std::vector<Real> values(static_cast<std::size_t>(n), 0.0);
    const auto& X = mesh->local_mesh().X_ref();
    const auto d0 = system.fieldDofOffset(d_id);
    for (std::size_t v = 0; v < mesh->local_mesh().n_vertices(); ++v) {
        const auto dofs = system.fieldDofHandler(d_id).getEntityDofMap()->getVertexDofs(static_cast<GlobalIndex>(v));
        const Real x = X[2 * v];
        const Real y = X[2 * v + 1];
        values[static_cast<std::size_t>(d0 + dofs[0])] = 0.05 * y - 0.02 * x + 0.01;
        values[static_cast<std::size_t>(d0 + dofs[1])] = 0.03 * x * y - 0.04 * x;
    }
    const std::vector<Real> previous(static_cast<std::size_t>(n), 0.0);
    svmp::FE::systems::SystemStateView state;
    state.dt = 0.5;
    state.u = values;
    state.u_prev = previous;
    const svmp::FE::systems::BackwardDifferenceIntegrator integrator;
    const auto context = integrator.buildContext(1, state);
    state.time_integration = &context;
    (void)system.updateCurrentCoordinatesFromMeshDisplacement(state);
    svmp::FE::systems::AssemblyRequest request;
    request.op = "rows";
    request.want_vector = true;
    svmp::FE::assembly::DenseVectorView R(n);
    R.zero();
    EXPECT_TRUE(system.assemble(request, state, nullptr, &R).success);
    std::vector<Real> out;
    for (std::size_t v = 0; v < mesh->local_mesh().n_vertices(); ++v) {
        const auto dofs = system.fieldDofHandler(p_id).getEntityDofMap()->getVertexDofs(static_cast<GlobalIndex>(v));
        out.push_back(R.getVectorEntry(system.fieldDofOffset(p_id) + dofs[0]));
    }
    return out;
}

void expectSameRows(const std::vector<Real>& actual, const std::vector<Real>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-13) << "pressure row " << i;
    }
}

} // namespace

// Installed with the mesh-motion sensitivity, the pressure rows have a (p, p)
// and a (p, d) block, whose compiled kernels are colocated in one module.  The
// colocated kernel of a block is its tangent; it replaced the block's compiled
// residual as well, so the compiled residual rows were 0 (and a residual-only
// call could write through the absent element matrix).  The compiled rows equal
// the interpreted ones, batched and unbatched.
TEST(MovingFrameColocatedBlocks, CompiledResidualRowsMatchTheInterpretedOnes)
{
    if (!svmp::FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP();
    }
    const auto interpreted = movingFramePressureRows(/*compiled=*/false, /*vectorize=*/true, /*sensitivity=*/true);
    Real scale = 0.0;
    for (const auto value : interpreted) {
        scale = std::max(scale, std::abs(value));
    }
    ASSERT_GT(scale, 0.1);
    expectSameRows(movingFramePressureRows(false, true, false), interpreted);
    expectSameRows(movingFramePressureRows(true, true, false), interpreted);
    for (const bool vectorize : {true, false}) {
        SCOPED_TRACE(::testing::Message() << (vectorize ? "batched" : "unbatched"));
        expectSameRows(movingFramePressureRows(true, vectorize, true), interpreted);
    }
}

namespace {

/// The unit square cut into 2 x 2 quadrilaterals, or into 8 triangles.
std::shared_ptr<svmp::Mesh> unitSquareForHessians(bool triangles)
{
    std::vector<svmp::real_t> X;
    for (int j = 0; j <= 2; ++j) {
        for (int i = 0; i <= 2; ++i) {
            X.push_back(0.5 * i);
            X.push_back(0.5 * j);
        }
    }
    const auto v = [](int i, int j) { return static_cast<svmp::index_t>(j * 3 + i); };
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> connectivity;
    std::vector<svmp::CellShape> shapes;
    const auto add = [&](std::initializer_list<svmp::index_t> cell) {
        connectivity.insert(connectivity.end(), cell.begin(), cell.end());
        offsets.push_back(static_cast<svmp::offset_t>(connectivity.size()));
        svmp::CellShape shape{};
        shape.family = triangles ? svmp::CellFamily::Triangle : svmp::CellFamily::Quad;
        shape.num_corners = static_cast<int>(cell.size());
        shape.order = 1;
        shapes.push_back(shape);
    };
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            if (triangles) {
                add({v(i, j), v(i + 1, j), v(i + 1, j + 1)});
                add({v(i, j), v(i + 1, j + 1), v(i, j + 1)});
            } else {
                add({v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)});
            }
        }
    }
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, X, offsets, connectivity, shapes);
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

/// The residual rows of @p residual (in the unknowns @p fields of @p system,
/// built by @p install) at a non-trivial state.
std::vector<Real> residualRowsForHessians(bool triangles,
                                          bool compiled,
                                          bool vectorize,
                                          bool symbolic,
                                          const std::function<svmp::FE::forms::FormExpr(svmp::FE::systems::FieldBinding&)>& install)
{
    svmp::FE::systems::FESystem system(unitSquareForHessians(triangles));
    svmp::FE::systems::FieldBinding fields(system, "Hessians");
    const auto residual = install(fields);
    svmp::FE::systems::FormInstallOptions options;
    options.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    options.compiler_options.jit.enable = compiled;
    options.compiler_options.jit.vectorize = vectorize;
    options.compiler_options.use_symbolic_tangent = symbolic;
    {
        svmp::FE::systems::FormulationBuilder F(system, "equations", options);
        (void)F.residual(residual);
    }
    system.setup();
    const auto n = system.dofHandler().getNumDofs();
    std::vector<Real> U(static_cast<std::size_t>(n));
    for (GlobalIndex i = 0; i < n; ++i) {
        U[static_cast<std::size_t>(i)] = std::sin(0.3 + 1.7 * static_cast<Real>(i));
    }
    svmp::FE::systems::SystemStateView state;
    state.u = U;
    svmp::FE::assembly::DenseVectorView R(n);
    R.zero();
    svmp::FE::systems::AssemblyRequest request;
    request.op = "equations";
    request.want_vector = true;
    EXPECT_TRUE(system.assemble(request, state, nullptr, &R).success);
    std::vector<Real> out(static_cast<std::size_t>(n));
    for (GlobalIndex i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] = R.getVectorEntry(i);
    }
    return out;
}

void expectSameHessianRows(const std::vector<Real>& actual, const std::vector<Real>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    Real scale = 0.0;
    for (const auto value : expected) {
        scale = std::max(scale, std::abs(value));
    }
    ASSERT_GT(scale, 0.1);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-13 * scale) << "row " << i;
    }
}

} // namespace

// The compiled residual of div(2 sym(grad u)), with the second derivatives of
// the components of a bilinear velocity (nonzero mixed derivatives on Quad4),
// equals the interpreted one.  The compiled kernels read the physical Hessian
// tables dof-major while the context stores them quadrature-point major, so
// they read other functions' Hessians at other points.
TEST(CompiledResidualHessians, ComponentHessiansOfABilinearVelocity)
{
    if (!svmp::FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP();
    }
    const auto install = [](svmp::FE::systems::FieldBinding& fields) {
        using namespace svmp::FE::forms;
        const auto U = fields.unknown(
            "u", svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, ElementType::Quad4, 1, 2));
        return inner(div(2.0 * sym(grad(U.state))), U.test).dx() + inner(U.state, U.test).dx();
    };
    const auto interpreted = residualRowsForHessians(false, false, true, false, install);
    for (const bool vectorize : {true, false}) {
        SCOPED_TRACE(::testing::Message() << (vectorize ? "batched" : "unbatched"));
        expectSameHessianRows(residualRowsForHessians(false, true, vectorize, false, install), interpreted);
    }
}

// The compiled residual of a symbolic-tangent kernel with laplacian(p) of a
// quadratic pressure equals the interpreted one.  Its residual reads the
// current solution as a state field, whose Hessian the hoisted lowering looked
// up as another field's (there is none), so the Laplacian evaluated to 0.
TEST(CompiledResidualHessians, LaplacianOfTheCurrentSolutionInASymbolicKernel)
{
    if (!svmp::FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP();
    }
    const auto install = [](svmp::FE::systems::FieldBinding& fields) {
        using namespace svmp::FE::forms;
        const auto P = fields.unknown("p", std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Triangle3, 2));
        const auto H = hessian(P.state);
        return (laplacian(P.state) * P.test + P.state * P.state * P.test).dx() +
               ((H.component(0, 1) + 0.5 * H.component(1, 1)) * P.test).dx();
    };
    const auto interpreted = residualRowsForHessians(true, false, true, true, install);
    expectSameHessianRows(residualRowsForHessians(true, false, true, false, install), interpreted);
    for (const bool vectorize : {true, false}) {
        SCOPED_TRACE(::testing::Message() << (vectorize ? "batched" : "unbatched"));
        expectSameHessianRows(residualRowsForHessians(true, true, vectorize, true, install), interpreted);
    }
}

// ---------------------------------------------------------------------------
// Cross-term reuse in the code generator
// ---------------------------------------------------------------------------
//
// With its quadrature loops rolled, a compiled kernel stores a hoisted value of
// one term and reuses it for an op of a later term with the same structural
// hash.  It reused it on the hash alone, and the hash confused subtrees that
// differ by two sign flips of constants: in exp(b . grad u) v + exp(-b . grad u) v
// the second term was served the exponential of the first (0.37 off against a
// residual of 0.82).  A value is now reused only for the same subtree.

namespace {

/// The residual of exp(b1 . grad u) v + exp(b2 . grad u) v on two Tri3 cells,
/// P2, at a fixed state; compiled kernels are specialized with their
/// quadrature loops rolled, which turns the cross-term reuse on.
std::vector<Real> twoExponentialRows(bool compiled, const std::array<Real, 2>& b1, const std::array<Real, 2>& b2)
{
    using namespace svmp::FE::forms;
    auto base = std::make_shared<svmp::MeshBase>();
    const std::vector<svmp::real_t> coordinates = {0.0, 0.0, 1.3, 0.0, 0.2, 0.9, 1.1, 1.0};
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Triangle;
    shape.num_corners = 3;
    shape.order = 1;
    base->build_from_arrays(2, coordinates, {0, 3, 6}, {0, 1, 2, 1, 3, 2}, std::vector<svmp::CellShape>(2, shape));
    base->finalize();
    auto mesh = svmp::create_mesh(std::move(base));

    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Triangle3, 2);
    svmp::FE::systems::FESystem system(mesh, svmp::Configuration::Current);
    const auto u_id = system.addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    const auto u = FormExpr::stateField(u_id, *space, "u");
    const auto v = FormExpr::testFunction(u_id, *space, "v");
    const auto vector_of = [](const std::array<Real, 2>& b) {
        return FormExpr::asVector({FormExpr::constant(b[0]), FormExpr::constant(b[1])});
    };
    svmp::FE::systems::FormInstallOptions install;
    install.compiler_options.jit = svmp::FE::forms::test::makeUnitTestJITOptions();
    install.compiler_options.jit.enable = compiled;
    install.compiler_options.jit.specialization.enable = true;
    install.compiler_options.jit.specialization.text_budget_bytes = 1;
    system.addOperator("rows");
    (void)svmp::FE::systems::installFormulation(
        system, "rows", {u_id},
        (exp(inner(vector_of(b1), grad(u))) * v + exp(inner(vector_of(b2), grad(u))) * v).dx(), install);
    svmp::FE::systems::SetupOptions setup_options;
    setup_options.use_constraints_in_assembly = false;
    system.setup(setup_options);

    const auto n = system.dofHandler().getNumDofs();
    std::vector<Real> values(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.3 * std::sin(0.7 * static_cast<Real>(i) + 0.2);
    }
    svmp::FE::systems::SystemStateView state;
    state.u = values;
    svmp::FE::assembly::DenseVectorView residual(n);
    residual.zero();
    svmp::FE::systems::AssemblyRequest request;
    request.op = "rows";
    request.want_vector = true;
    EXPECT_TRUE(system.assemble(request, state, nullptr, &residual).success);
    std::vector<Real> rows;
    for (GlobalIndex i = 0; i < n; ++i) {
        rows.push_back(residual.getVectorEntry(i));
    }
    return rows;
}

void expectSameExponentialRows(const std::vector<Real>& actual, const std::vector<Real>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    Real scale = 0.0;
    for (const auto value : expected) {
        scale = std::max(scale, std::abs(value));
    }
    ASSERT_GT(scale, 0.1);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-13 * scale) << "row " << i;
    }
}

} // namespace

TEST(CrossTermReuse, ASignFlippedPairOfTermsIsCompiledAsWritten)
{
    if (!svmp::FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP();
    }
    const std::array<Real, 2> b{0.7, 0.35};
    const std::array<Real, 2> minus_b{-0.7, -0.35};
    expectSameExponentialRows(twoExponentialRows(true, b, minus_b), twoExponentialRows(false, b, minus_b));
}

TEST(CrossTermReuse, KernelsOfASignFlippedPairHaveTheirOwnKeys)
{
    // exp(b . grad u) v + exp(-b . grad u) v and exp(b . grad u) v twice had
    // one JIT key, so in one process the second was served the kernel of the
    // first.
    if (!svmp::FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP();
    }
    const std::array<Real, 2> b{0.31, 0.83};
    const std::array<Real, 2> minus_b{-0.31, -0.83};
    expectSameExponentialRows(twoExponentialRows(true, b, minus_b), twoExponentialRows(false, b, minus_b));
    expectSameExponentialRows(twoExponentialRows(true, b, b), twoExponentialRows(false, b, b));
}

TEST(CrossTermReuse, AValueIsReusedOnlyForTheSameSubtree)
{
    // Every op is given one structural hash, so every hoisted value of a shape
    // lands in one bucket and only the comparison of the subtrees keeps the
    // terms apart.  (Constants no other test compiles, so that the kernel is
    // generated here and not served from a cache.)
    if (!svmp::FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP();
    }
    const std::array<Real, 2> b1{0.43, -0.21};
    const std::array<Real, 2> b2{-0.17, 0.59};
    svmp::FE::forms::jit::setUniformStructuralHashesForTesting(true);
    const auto compiled = twoExponentialRows(true, b1, b2);
    svmp::FE::forms::jit::setUniformStructuralHashesForTesting(false);
    expectSameExponentialRows(compiled, twoExponentialRows(false, b1, b2));
}

namespace {

// The caller's texts of requireFieldNotReadTransitively in the tests below;
// the audits name their subject "coefficient" unless a test names another.
svmp::FE::systems::FieldReadAuditTexts fieldReadAuditTexts()
{
    return {.prefix = "audit: ",
            .field_read = " reads the guarded field",
            .field_read_reason = "; the certificate needs independent coefficients",
            .independence = " cannot establish independence of "};
}

const std::string kFieldReadRefusal =
    "audit: coefficient reads the guarded field; the certificate needs independent coefficients";

std::string fieldReadRefusalThrough(const std::string& source)
{
    return "audit: coefficient reads the guarded field through " + source +
           "; the certificate needs independent coefficients";
}

/// Two scalar fields on one tetrahedron with a marked face; the audit guards
/// the second.
struct FieldReadAuditSystem {
    static constexpr int marker = 42;
    std::shared_ptr<svmp::FE::spaces::H1Space> space =
        std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    std::unique_ptr<svmp::FE::systems::FESystem> system = std::make_unique<svmp::FE::systems::FESystem>(
        std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker));
    FieldId free_field = system->addField(svmp::FE::systems::FieldSpec{.name = "u", .space = space, .components = 1});
    FieldId guarded_field =
        system->addField(svmp::FE::systems::FieldSpec{.name = "g", .space = space, .components = 1});
    svmp::FE::forms::FormExpr free = svmp::FE::forms::FormExpr::stateField(free_field, *space, "u");
    svmp::FE::forms::FormExpr guarded = svmp::FE::forms::FormExpr::stateField(guarded_field, *space, "g");
    svmp::FE::forms::FormExpr carrier = svmp::FE::forms::FormExpr::testFunction(*space, "v");

    /// The refusal text, empty when @p expression passes.
    [[nodiscard]] std::string audit(const svmp::FE::forms::FormExpr& expression,
                                    const svmp::FE::forms::FormExprNode* exempt_node = nullptr,
                                    std::string_view subject = "coefficient") const
    {
        try {
            svmp::FE::systems::requireFieldNotReadTransitively(*system, expression * carrier, carrier, guarded_field,
                                                               exempt_node, fieldReadAuditTexts(), subject);
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return {};
    }
};

} // namespace

TEST(FieldReadAudit, RefusesADirectReadOutsideTheExemptNodeAndAReadInALawBody)
{
    using svmp::FE::forms::FormExpr;
    FieldReadAuditSystem s;

    EXPECT_EQ(s.audit(s.free), "");
    EXPECT_EQ(s.audit(s.free + s.guarded), kFieldReadRefusal);
    // A frozen value of the field is a read as well.
    EXPECT_EQ(s.audit(FormExpr::discreteField(s.guarded_field, *s.space, "g")), kFieldReadRefusal);

    // The exempt node, and only that node, is not counted.
    EXPECT_EQ(s.audit(s.free + s.guarded, s.guarded.node()), "");
    const auto second = FormExpr::stateField(s.guarded_field, *s.space, "g");
    EXPECT_EQ(s.audit(s.guarded + second, s.guarded.node()), kFieldReadRefusal);

    // A law whose body reads the field without taking it as an argument.
    using Kind = svmp::FE::forms::Value<Real>::Kind;
    const auto hidden = svmp::FE::forms::law("test::hidden_field_read", Kind::Scalar, Kind::Scalar,
                                             [g = s.guarded](const FormExpr& x, int) { return g * x; });
    const auto open = svmp::FE::forms::law("test::open_field_read", Kind::Scalar, Kind::Scalar,
                                           [](const FormExpr& x, int) { return x * x; });
    EXPECT_EQ(s.audit(open(s.free)), "");
    EXPECT_EQ(s.audit(hidden(s.free)), kFieldReadRefusal);

    // A field the system does not hold.
    EXPECT_EQ(s.audit(FormExpr::stateField(FieldId{99}, *s.space, "x")),
              "audit: coefficient requires bound FE field reads");

    // One set of texts serves every subject: each refusal names its own
    // after the prefix, and an empty subject leaves the prefix alone.
    EXPECT_EQ(s.audit(s.guarded, nullptr, "exterior load"),
              "audit: exterior load reads the guarded field; the certificate needs independent coefficients");
    EXPECT_EQ(s.audit(FormExpr::stateField(FieldId{99}, *s.space, "x"), nullptr, ""),
              "audit:  requires bound FE field reads");
}

TEST(FieldReadAudit, FollowsEachAuxiliaryInputProducerOnceAndRefusesACycle)
{
    using svmp::FE::forms::FormExpr;
    using svmp::FE::systems::AuxiliaryInputProducer;
    FieldReadAuditSystem s;
    auto& sys = *s.system;
    sys.registerBoundaryIntegralInput("guarded_mean", s.guarded, FieldReadAuditSystem::marker);
    sys.registerBoundaryIntegralInput("free_mean", s.free, FieldReadAuditSystem::marker);
    (void)sys.derivedInput("via_guarded", FormExpr::constant(2.0) * FormExpr::auxiliaryInput("guarded_mean"));
    (void)sys.derivedInput("via_free",
                           FormExpr::auxiliaryInput("free_mean") * FormExpr::auxiliaryInput("free_mean"));

    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("via_free")), "");
    const auto through_mean = fieldReadRefusalThrough("auxiliary input 'guarded_mean'");
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("guarded_mean")), through_mean);
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("via_guarded")), through_mean);
    const auto slot = static_cast<std::uint32_t>(sys.auxiliaryInputRegistry().slotOf("guarded_mean"));
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInputRef(slot)), through_mean);

    (void)sys.derivedInput("first", FormExpr::auxiliaryInput("second"));
    (void)sys.derivedInput("second", FormExpr::auxiliaryInput("first"));
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("first")), "audit: coefficient has a cyclic auxiliary input 'first'");

    // Data the user sets passes; a callback without an expression cannot be
    // followed and is refused with the caller's text.
    auto& registry = sys.auxiliaryInputRegistry();
    (void)registry.registerInput({.name = "datum"});
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("datum")), "");
    (void)registry.registerInput({.name = "opaque", .producer = AuxiliaryInputProducer::FormulationCallback},
                                 [](Real, Real, std::span<Real> out) {
                                     for (auto& value : out) value = 0.0;
                                 });
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("opaque")),
              "audit: coefficient cannot establish independence of auxiliary input 'opaque'");
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("missing")),
              "audit: coefficient has an unresolved auxiliary input 'missing'");

    // A producer has no system binding for a model state.
    (void)sys.derivedInput("stateful", FormExpr::constant(1.0) + FormExpr::auxiliaryStateRef(0));
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput("stateful")),
              "audit: coefficient has an unresolved producer dependency in auxiliary input 'stateful'");
}

TEST(FieldReadAudit, FollowsDeployedModelValuesAndRefusesUnresolvedOnes)
{
    using namespace svmp::FE;
    using namespace svmp::FE::systems;
    using forms::FormExpr;
    FieldReadAuditSystem s;
    auto& sys = *s.system;
    auto guarded_flux = sys.boundaryIntegral(s.guarded, FieldReadAuditSystem::marker);
    auto free_flux = sys.boundaryIntegral(s.free, FieldReadAuditSystem::marker);
    auto model = AuxiliaryModelBuilder("relay")
        .input("Q")
        .state("X")
        .param("C")
        .ode("X", (modelInput("Q") - modelState("X")) / modelParam("C"))
        .output("Y", modelState("X") + modelInput("Q"))
        .build();
    auto deploy = [&](const std::string& name, const auto& flux) {
        return sys.deploy(use(model).name(name).boundary(FieldReadAuditSystem::marker).monolithic()
                              .params({{"C", 1.0}}).bind("Q", flux).initialState({{"X", 0.0}}));
    };
    auto free_relay = deploy("free_relay", free_flux);
    auto guarded_relay = deploy("guarded_relay", guarded_flux);

    // The model's dependencies name the field its bound input reads, so the
    // refusal names the output, by name or by id.
    EXPECT_EQ(s.audit(free_relay.output("Y")), "");
    const auto through_output = fieldReadRefusalThrough("auxiliary output 'guarded_relay/Y'");
    EXPECT_EQ(s.audit(guarded_relay.output("Y")), through_output);
    const auto id = sys.auxiliaryOutputIdOf("guarded_relay", "Y");
    ASSERT_NE(id, static_cast<std::size_t>(-1));
    EXPECT_EQ(s.audit(FormExpr::auxiliaryOutputRef(static_cast<std::uint32_t>(id))), through_output);
    // The bound input itself is followed to its producer.
    EXPECT_EQ(s.audit(FormExpr::auxiliaryInput(guarded_flux.registryName())),
              fieldReadRefusalThrough("auxiliary input '" + guarded_flux.registryName() + "'"));

    EXPECT_EQ(s.audit(FormExpr::auxiliaryOutput("nobody/Y")),
              "audit: coefficient has an unresolved auxiliary output 'nobody/Y'");
    EXPECT_EQ(s.audit(FormExpr::auxiliaryOutputRef(1000u)),
              "audit: coefficient has an unresolved auxiliary output '<slot>'");
    EXPECT_EQ(s.audit(FormExpr::auxiliaryStateRef(1000u)),
              "audit: coefficient has an unresolved auxiliary state slot");
}
