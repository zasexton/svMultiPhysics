/**
 * @file test_FESystem.cpp
 * @brief Unit tests for Systems::FESystem (Mesh-driven setup + assembly)
 */

#include <gtest/gtest.h>

#include "Constitutive/ExpressionLaw.h"
#include "Systems/ALEBinding.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/FormulationBuilder.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/SystemCollectives.h"
#include "Forms/Vocabulary.h"
#include "Systems/MeshDisplacementBinding.h"
#include "Systems/OperatorBackends.h"
#include "Systems/SystemsExceptions.h"
#include "Backends/Utils/BackendOptions.h"
#include "TimeStepping/GeneratedState.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"

#include "Assembly/AssemblyKernel.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/MeshAccess.h"
#include "Assembly/StandardAssembler.h"

#include "Basis/NodeOrderingConventions.h"
#include "Dofs/EntityDofMap.h"

#include "Spaces/H1Space.h"
#include "Spaces/HDivSpace.h"
#include "Spaces/L2Space.h"
#include "Spaces/ProductSpace.h"

#include "Mesh/Mesh.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Motion/MotionFields.h"
#include "Mesh/Topology/CellShape.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using svmp::CellFamily;
using svmp::CellShape;
using svmp::Mesh;
using svmp::MeshBase;

using svmp::FE::BasisType;
using svmp::FE::ElementType;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;

using svmp::FE::assembly::AssemblyKernel;
using svmp::FE::assembly::DenseMatrixView;
using svmp::FE::assembly::DenseVectorView;
using svmp::FE::assembly::MassKernel;
using svmp::FE::assembly::StandardAssembler;

using svmp::FE::spaces::H1Space;
using svmp::FE::spaces::L2Space;
using svmp::FE::spaces::ProductSpace;

using svmp::FE::systems::ALEBindingOptions;
using svmp::FE::systems::AssemblyRequest;
using svmp::FE::systems::DerivedFieldRole;
using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldBinding;
using svmp::FE::systems::FieldSpec;
using svmp::FE::systems::FieldSourceKind;
using svmp::FE::systems::MeshDisplacementBindingOptions;
using svmp::FE::systems::MeshCoordinateUpdateMode;
using svmp::FE::systems::MeshCoordinateUpdateOptions;
using svmp::FE::systems::MeshCoordinateUpdateStage;
using svmp::FE::systems::MeshMotionFieldRole;
using svmp::FE::systems::SystemStateView;
using svmp::FE::systems::resolveALEBinding;
using svmp::FE::systems::resolveMeshDisplacementBinding;

namespace {

std::shared_ptr<Mesh> build_single_quad_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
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
    base->build_from_arrays(/*spatial_dim=*/2, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_single_tetra_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

    CellShape shape{};
    shape.family = CellFamily::Tetra;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/3, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_single_biquadratic_quad_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0,
        0.5, 0.0,
        1.0, 0.5,
        0.5, 1.0,
        0.0, 0.5,
        0.5, 0.5
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 9};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3, 4, 5, 6, 7, 8};

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 2;
    base->build_from_arrays(/*spatial_dim=*/2, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_single_cubic_quad_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0,
        1.0 / 3.0, 0.0,
        2.0 / 3.0, 0.0,
        1.0, 1.0 / 3.0,
        1.0, 2.0 / 3.0,
        2.0 / 3.0, 1.0,
        1.0 / 3.0, 1.0,
        0.0, 2.0 / 3.0,
        0.0, 1.0 / 3.0,
        1.0 / 3.0, 1.0 / 3.0,
        2.0 / 3.0, 1.0 / 3.0,
        2.0 / 3.0, 2.0 / 3.0,
        1.0 / 3.0, 2.0 / 3.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 16};
    const std::vector<svmp::index_t> cell2vertex = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 11,
        12, 13, 14, 15
    };

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 3;
    base->build_from_arrays(/*spatial_dim=*/2,
                            X_ref,
                            cell2vertex_offsets,
                            cell2vertex,
                            {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_two_biquadratic_quad_mesh_with_reordered_edge_storage()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        0.5, 0.0,
        1.0, 0.0,
        1.5, 0.0,
        2.0, 0.0,
        0.0, 0.5,
        0.5, 0.5,
        1.0, 0.5,
        1.5, 0.5,
        2.0, 0.5,
        0.0, 1.0,
        0.5, 1.0,
        1.0, 1.0,
        1.5, 1.0,
        2.0, 1.0,
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 9, 18};
    const std::vector<svmp::index_t> cell2vertex = {
        0, 2, 12, 10, 1, 7, 11, 5, 6,
        2, 4, 14, 12, 3, 9, 13, 7, 8,
    };

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 2;
    base->build_from_arrays(/*spatial_dim=*/2,
                            X_ref,
                            cell2vertex_offsets,
                            cell2vertex,
                            {shape, shape});
    base->finalize();

    std::vector<std::array<svmp::index_t, 2>> reordered_edges;
    reordered_edges.reserve(base->n_faces());
    for (std::size_t reverse_index = 0; reverse_index < base->n_faces(); ++reverse_index) {
        const auto face =
            static_cast<svmp::index_t>(base->n_faces() - 1u - reverse_index);
        auto [face_vertices, n_face_vertices] = base->face_vertices_span(face);
        EXPECT_NE(face_vertices, nullptr);
        EXPECT_GE(n_face_vertices, 2u);
        reordered_edges.push_back(
            {face_vertices[0], face_vertices[n_face_vertices - 1u]});
    }
    base->set_edges_from_arrays(std::move(reordered_edges));

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_two_quad_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        1.0, 0.0,
        2.0, 0.0,
        0.0, 1.0,
        1.0, 1.0,
        2.0, 1.0
    };

    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4, 8};
    const std::vector<svmp::index_t> cell2vertex = {
        0, 1, 4, 3,
        1, 2, 5, 4
    };

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/2, X_ref, cell2vertex_offsets, cell2vertex, {shape, shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_two_segment_line_mesh()
{
    auto base = std::make_shared<MeshBase>();

    // Three vertices, two line cells: (0--1--2).
    const std::vector<svmp::real_t> X_ref = {0.0, 1.0, 2.0};
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 2, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 1, 2};

    CellShape shape{};
    shape.family = CellFamily::Line;
    shape.num_corners = 2;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/1, X_ref, cell2vertex_offsets, cell2vertex, {shape, shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

class SolutionProbeKernel final : public svmp::FE::assembly::LinearFormKernel {
public:
    [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData() const override
    {
        return svmp::FE::assembly::RequiredData::IntegrationWeights |
               svmp::FE::assembly::RequiredData::BasisValues |
               svmp::FE::assembly::RequiredData::SolutionValues;
    }

    void computeCell(const svmp::FE::assembly::AssemblyContext& ctx,
                     svmp::FE::assembly::KernelOutput& out) override
    {
        const auto n = ctx.numTestDofs();
        out.reserve(n, n, /*need_matrix=*/false, /*need_vector=*/true);
        const Real u0 = ctx.solutionValue(0);
        for (svmp::FE::LocalIndex i = 0; i < n; ++i) {
            out.vectorEntry(i) = u0;
        }
    }

    [[nodiscard]] std::string name() const override { return "SolutionProbeKernel"; }
};

class TwoMasterConstraint final : public svmp::FE::constraints::Constraint {
public:
    TwoMasterConstraint(GlobalIndex slave, GlobalIndex master0, GlobalIndex master1)
        : slave_(slave), master0_(master0), master1_(master1)
    {}

    void apply(svmp::FE::constraints::AffineConstraints& constraints) const override
    {
        constraints.addLine(slave_);
        constraints.addEntry(slave_, master0_, 0.5);
        constraints.addEntry(slave_, master1_, 0.5);
    }

    [[nodiscard]] svmp::FE::constraints::ConstraintType getType() const noexcept override
    {
        return svmp::FE::constraints::ConstraintType::MultiPoint;
    }

    [[nodiscard]] svmp::FE::constraints::ConstraintInfo getInfo() const override
    {
        svmp::FE::constraints::ConstraintInfo info;
        info.name = "TwoMasterConstraint";
        info.type = getType();
        info.num_constrained_dofs = 1;
        info.is_homogeneous = true;
        return info;
    }

    [[nodiscard]] std::unique_ptr<svmp::FE::constraints::Constraint> clone() const override
    {
        return std::make_unique<TwoMasterConstraint>(*this);
    }

private:
    GlobalIndex slave_;
    GlobalIndex master0_;
    GlobalIndex master1_;
};

class GeometryValueConstraint final : public svmp::FE::constraints::Constraint {
public:
    explicit GeometryValueConstraint(std::shared_ptr<int> updates)
        : updates_(std::move(updates))
    {}

    void apply(svmp::FE::constraints::AffineConstraints& constraints) const override
    {
        constraints.addDirichlet(0, 1.0);
    }

    [[nodiscard]] svmp::FE::constraints::ConstraintType getType() const noexcept override
    {
        return svmp::FE::constraints::ConstraintType::Dirichlet;
    }

    [[nodiscard]] svmp::FE::constraints::ConstraintInfo getInfo() const override
    {
        svmp::FE::constraints::ConstraintInfo info;
        info.name = "GeometryValueConstraint";
        info.type = getType();
        info.num_constrained_dofs = 1;
        info.is_homogeneous = false;
        return info;
    }

    [[nodiscard]] svmp::FE::constraints::ConstraintDependencyDeclaration
    dependencyDeclaration() const override
    {
        svmp::FE::constraints::ConstraintDependencyDeclaration out;
        out.value.geometry = true;
        return out;
    }

    [[nodiscard]] bool updateValues(svmp::FE::constraints::AffineConstraints& constraints,
                                    double time) const override
    {
        (void)time;
        constraints.updateInhomogeneity(0, 2.0);
        ++(*updates_);
        return true;
    }

    [[nodiscard]] std::unique_ptr<svmp::FE::constraints::Constraint> clone() const override
    {
        return std::make_unique<GeometryValueConstraint>(*this);
    }

private:
    std::shared_ptr<int> updates_;
};

class DGInteriorFaceProbeKernel final : public svmp::FE::assembly::LinearFormKernel {
public:
    [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData() const override
    {
        return svmp::FE::assembly::RequiredData::IntegrationWeights |
               svmp::FE::assembly::RequiredData::BasisValues;
    }

    [[nodiscard]] bool hasCell() const noexcept override { return false; }
    [[nodiscard]] bool hasInteriorFace() const noexcept override { return true; }

    void computeCell(const svmp::FE::assembly::AssemblyContext&,
                     svmp::FE::assembly::KernelOutput&) override
    {
        FE_THROW(svmp::FE::NotImplementedException,
                 "DGInteriorFaceProbeKernel::computeCell is not implemented (interior-face-only kernel)");
    }

    void computeInteriorFace(const svmp::FE::assembly::AssemblyContext& ctx_minus,
                             const svmp::FE::assembly::AssemblyContext& ctx_plus,
                             svmp::FE::assembly::KernelOutput& output_minus,
                             svmp::FE::assembly::KernelOutput& output_plus,
                             svmp::FE::assembly::KernelOutput& coupling_minus_plus,
                             svmp::FE::assembly::KernelOutput& coupling_plus_minus) override
    {
        // Reset outputs each call (KernelOutput::reserve does not clear has_* flags).
        output_minus = {};
        output_plus = {};
        coupling_minus_plus = {};
        coupling_plus_minus = {};

        const auto n_minus = ctx_minus.numTestDofs();
        output_minus.reserve(n_minus, ctx_minus.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/true);
        for (svmp::FE::LocalIndex i = 0; i < n_minus; ++i) {
            output_minus.vectorEntry(i) = 1.0;
        }

        const auto n_plus = ctx_plus.numTestDofs();
        output_plus.reserve(n_plus, ctx_plus.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/true);
        for (svmp::FE::LocalIndex i = 0; i < n_plus; ++i) {
            output_plus.vectorEntry(i) = 2.0;
        }
    }

    [[nodiscard]] std::string name() const override { return "DGInteriorFaceProbeKernel"; }
};

class MaterialStateSetupKernel final
    : public svmp::FE::assembly::LinearFormKernel {
public:
    [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData()
        const override {
        return svmp::FE::assembly::RequiredData::MaterialState;
    }

    [[nodiscard]] svmp::FE::assembly::MaterialStateSpec materialStateSpec()
        const noexcept override {
        svmp::FE::assembly::MaterialStateSpec spec;
        spec.bytes_per_qpt = 8u;
        spec.alignment = 8u;
        return spec;
    }

    void computeCell(const svmp::FE::assembly::AssemblyContext&,
                     svmp::FE::assembly::KernelOutput&) override {}

    [[nodiscard]] std::string name() const override {
        return "MaterialStateSetupKernel";
    }
};

} // namespace

TEST(FESystem, MaterialStateSetupRejectsOrphanSnapshotInterfaceRule)
{
    constexpr int marker = 73;
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, 1);

    FESystem system(mesh);
    const auto field = system.addField(
        FieldSpec{.name = "u", .space = space, .components = 1});
    system.addOperator("stateful");
    system.addCellKernel(
        "stateful",
        field,
        field,
        std::make_shared<MaterialStateSetupKernel>());

    auto orphan =
        std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
    svmp::FE::geometry::CutQuadratureRule rule;
    rule.kind = svmp::FE::geometry::CutQuadratureKind::Interface;
    rule.side = svmp::FE::geometry::CutIntegrationSide::Interface;
    rule.provenance.marker = marker;
    rule.provenance.cut_topology_revision = 1u;
    rule.provenance.level_set_snapshot_revision_key = 902u;
    rule.points.push_back(svmp::FE::geometry::CutQuadraturePoint{
        .point = {{Real{0.0}, Real{0.0}, Real{0.0}}},
        .weight = Real{1.0},
    });
    orphan->addInterfaceRule(std::move(rule));
    system.setCutIntegrationContext(std::move(orphan));

    EXPECT_THROW(system.setup(), std::invalid_argument);
    RecordProperty("system_setup_snapshot_revision_negative_case_count", 1);
}

// A kernel with material state on a cut volume is refused at setup by name:
// assembly binds a cut rule's state by its parent cell, so two rules of one
// kernel on one cell shared one cell's storage (the second rule's points read
// the first rule's state).
TEST(FESystem, MaterialStateOnCutVolumesIsRefusedAtSetup)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, 1);

    FESystem system(mesh);
    const auto field = system.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    system.addOperator("stateful");
    system.addCutVolumeKernel("stateful", /*interface_marker=*/5, svmp::FE::geometry::CutIntegrationSide::Negative,
                              field, std::make_shared<MaterialStateSetupKernel>());
    try {
        system.setup();
        ADD_FAILURE() << "a stateful cut-volume kernel was accepted";
    } catch (const std::exception& error) {
        const std::string what = error.what();
        EXPECT_NE(what.find("cut-volume term of operator 'stateful'"), std::string::npos) << what;
        EXPECT_NE(what.find("later design decision"), std::string::npos) << what;
    }
}

TEST(FESystem, CoordinateConfigurationIsPropagatedToMeshAndSearchAccess)
{
    auto mesh = build_single_quad_mesh();

    // Make current coordinates different from reference.
    auto X_cur = mesh->local_mesh().X_ref();
    for (std::size_t i = 0; i < X_cur.size(); i += 2) {
        X_cur[i] += 10.0; // shift x only
    }
    mesh->set_current_coords(X_cur);

    // Reference-configured system should deterministically use X_ref for mesh access/search.
    FESystem sys_ref(mesh, svmp::Configuration::Reference);
    EXPECT_EQ(sys_ref.coordinateConfiguration(), svmp::Configuration::Reference);
    const auto x0_ref = sys_ref.meshAccess().getNodeCoordinates(0);
    EXPECT_NEAR(x0_ref[0], Real(0.0), 1e-12);

    const std::array<Real, 3> p_cur{10.25, 0.25, 0.0};
    ASSERT_NE(sys_ref.searchAccess(), nullptr);
    EXPECT_FALSE(sys_ref.searchAccess()->locatePoint(p_cur).found);

    // Current-configured system should deterministically use X_cur.
    FESystem sys_cur(mesh, svmp::Configuration::Current);
    EXPECT_EQ(sys_cur.coordinateConfiguration(), svmp::Configuration::Current);
    const auto x0_cur = sys_cur.meshAccess().getNodeCoordinates(0);
    EXPECT_NEAR(x0_cur[0], Real(10.0), 1e-12);

    ASSERT_NE(sys_cur.searchAccess(), nullptr);
    EXPECT_TRUE(sys_cur.searchAccess()->locatePoint(p_cur).found);
}

TEST(FESystem, ExplicitCoordinateConfigurationIgnoresMutableActiveConfigurationSwitch)
{
    auto mesh = build_single_quad_mesh();
    auto x_cur = mesh->local_mesh().X_ref();
    for (std::size_t i = 0; i < x_cur.size(); i += 2) {
        x_cur[i] += 4.0;
    }
    mesh->set_current_coords(x_cur);
    mesh->use_reference_configuration();

    FESystem sys_ref(mesh, svmp::Configuration::Reference);
    FESystem sys_cur(mesh, svmp::Configuration::Current);

    EXPECT_EQ(sys_ref.meshAccess().activeConfigurationEpoch(), 0u);
    EXPECT_EQ(sys_cur.meshAccess().activeConfigurationEpoch(), 0u);

    const auto ref_before = sys_ref.meshAccess().getNodeCoordinates(0);
    const auto cur_before = sys_cur.meshAccess().getNodeCoordinates(0);
    EXPECT_NEAR(ref_before[0], 0.0, 1.0e-12);
    EXPECT_NEAR(cur_before[0], 4.0, 1.0e-12);

    const auto epoch_before = mesh->active_configuration_epoch();
    mesh->use_current_configuration();
    EXPECT_GT(mesh->active_configuration_epoch(), epoch_before);

    const auto ref_after = sys_ref.meshAccess().getNodeCoordinates(0);
    const auto cur_after = sys_cur.meshAccess().getNodeCoordinates(0);
    EXPECT_NEAR(ref_after[0], ref_before[0], 1.0e-12);
    EXPECT_NEAR(cur_after[0], cur_before[0], 1.0e-12);

    ASSERT_NE(sys_ref.searchAccess(), nullptr);
    ASSERT_NE(sys_cur.searchAccess(), nullptr);
    EXPECT_TRUE(sys_ref.searchAccess()->locatePoint({0.25, 0.25, 0.0}).found);
    EXPECT_FALSE(sys_ref.searchAccess()->locatePoint({4.25, 0.25, 0.0}).found);
    EXPECT_FALSE(sys_cur.searchAccess()->locatePoint({0.25, 0.25, 0.0}).found);
    EXPECT_TRUE(sys_cur.searchAccess()->locatePoint({4.25, 0.25, 0.0}).found);
}

TEST(FESystem, MassAssemblyRespectsCoordinateConfiguration)
{
    auto mesh = build_single_quad_mesh();

    // Scale x by 2 in the current configuration so the cell area doubles.
    auto X_cur = mesh->local_mesh().X_ref();
    for (std::size_t i = 0; i < X_cur.size(); i += 2) {
        X_cur[i] *= 2.0;
    }
    mesh->set_current_coords(X_cur);

    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    auto build_mass_system = [&](svmp::Configuration cfg) {
        FESystem sys(mesh, cfg);
        const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
        sys.addOperator("mass");
        sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
        sys.setup();
        return sys;
    };

    auto sys_ref = build_mass_system(svmp::Configuration::Reference);
    auto sys_cur = build_mass_system(svmp::Configuration::Current);
    auto sys_def = build_mass_system(svmp::Configuration::Deformed);

    DenseMatrixView M_ref(sys_ref.dofHandler().getNumDofs());
    DenseMatrixView M_cur(sys_cur.dofHandler().getNumDofs());
    DenseMatrixView M_def(sys_def.dofHandler().getNumDofs());
    SystemStateView state;

    ASSERT_TRUE(sys_ref.assembleMass(state, M_ref).success);
    ASSERT_TRUE(sys_cur.assembleMass(state, M_cur).success);
    ASSERT_TRUE(sys_def.assembleMass(state, M_def).success);

    // With x scaled by 2, the mass matrix scales by 2. Deformed is an alias of Current.
    for (GlobalIndex i = 0; i < M_ref.numRows(); ++i) {
        for (GlobalIndex j = 0; j < M_ref.numCols(); ++j) {
            EXPECT_NEAR(M_cur.getMatrixEntry(i, j), 2.0 * M_ref.getMatrixEntry(i, j), 1e-12);
            EXPECT_NEAR(M_def.getMatrixEntry(i, j), M_cur.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(FESystem, PrescribedMovingMeshVectorMassRespectsCurrentGeometry)
{
    auto mesh = build_single_quad_mesh();

    auto x_cur = mesh->local_mesh().X_ref();
    for (std::size_t i = 0; i < x_cur.size(); i += 2u) {
        x_cur[i] *= 2.0;
    }
    mesh->set_current_coords(x_cur);

    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    auto assemble_vector_mass = [&](svmp::Configuration cfg) {
        FESystem sys(mesh, cfg);
        const auto u = sys.addField(FieldSpec{.name = "u", .space = vector_space, .components = 2});
        sys.addOperator("mass");
        sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
        sys.setup();

        DenseMatrixView mass(sys.dofHandler().getNumDofs());
        SystemStateView state;
        EXPECT_TRUE(sys.assembleMass(state, mass).success);
        return mass;
    };

    const auto reference_mass = assemble_vector_mass(svmp::Configuration::Reference);
    const auto current_mass = assemble_vector_mass(svmp::Configuration::Current);

    ASSERT_EQ(reference_mass.numRows(), current_mass.numRows());
    ASSERT_EQ(reference_mass.numCols(), current_mass.numCols());
    for (GlobalIndex i = 0; i < reference_mass.numRows(); ++i) {
        for (GlobalIndex j = 0; j < reference_mass.numCols(); ++j) {
            EXPECT_NEAR(current_mass.getMatrixEntry(i, j),
                        Real(2.0) * reference_mass.getMatrixEntry(i, j),
                        1.0e-12);
        }
    }
}

TEST(FESystem, ReusedCurrentSystemTracksCoordinateMutationWithoutSetup)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh, svmp::Configuration::Current);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.setup();

    DenseMatrixView reference(sys.dofHandler().getNumDofs());
    DenseMatrixView moved(sys.dofHandler().getNumDofs());
    SystemStateView state;

    ASSERT_TRUE(sys.assembleMass(state, reference).success);

    auto X_cur = mesh->local_mesh().X_ref();
    for (std::size_t i = 0; i < X_cur.size(); i += 2) {
        X_cur[i] *= 2.0;
    }
    mesh->set_current_coords(X_cur);

    ASSERT_TRUE(sys.assembleMass(state, moved).success);

    for (GlobalIndex i = 0; i < reference.numRows(); ++i) {
        for (GlobalIndex j = 0; j < reference.numCols(); ++j) {
            EXPECT_NEAR(moved.getMatrixEntry(i, j),
                        2.0 * reference.getMatrixEntry(i, j),
                        1e-12);
        }
    }
}

TEST(FESystem, MeshGeometryAdvanceNotificationPreservesLayoutAndTopologyNotificationInvalidatesSetup)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh, svmp::Configuration::Current);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.setup();

    DenseMatrixView reference(sys.dofHandler().getNumDofs());
    DenseMatrixView moved(sys.dofHandler().getNumDofs());
    SystemStateView state;
    ASSERT_TRUE(sys.assembleMass(state, reference).success);

    const auto layout_before = sys.feLayoutRevisionState();
    auto X_cur = mesh->local_mesh().X_ref();
    for (std::size_t i = 0; i < X_cur.size(); i += 2) {
        X_cur[i] *= 2.0;
    }
    mesh->set_current_coords(X_cur);
    sys.notifyMeshGeometryAdvanced();

    EXPECT_TRUE(sys.isSetup());
    EXPECT_EQ(sys.dofLayoutRevision(), layout_before.dof_layout);
    EXPECT_EQ(sys.constraintLayoutRevision(), layout_before.constraint_layout);
    EXPECT_EQ(sys.blockLayoutRevision(), layout_before.block_layout);

    ASSERT_TRUE(sys.assembleMass(state, moved).success);
    for (GlobalIndex i = 0; i < reference.numRows(); ++i) {
        for (GlobalIndex j = 0; j < reference.numCols(); ++j) {
            EXPECT_NEAR(moved.getMatrixEntry(i, j),
                        2.0 * reference.getMatrixEntry(i, j),
                        1e-12);
        }
    }

    sys.notifyMeshTopologyLayoutChanged();
    EXPECT_FALSE(sys.isSetup());
    EXPECT_GT(sys.dofLayoutRevision(), layout_before.dof_layout);
    EXPECT_GT(sys.constraintLayoutRevision(), layout_before.constraint_layout);
    EXPECT_GT(sys.blockLayoutRevision(), layout_before.block_layout);
}

TEST(FESystem, MeshMotionFieldBindingsArePhysicsNeutral)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto displacement = sys.addField(
        FieldSpec{.name = "mesh_displacement", .space = vector_space, .components = 2});
    const auto velocity = sys.addField(
        FieldSpec{.name = "mesh_velocity", .space = vector_space, .components = 2});
    const auto previous = sys.addField(
        FieldSpec{.name = "previous_coordinates", .space = vector_space, .components = 2});
    const auto acceleration = sys.addField(
        FieldSpec{.name = "mesh_acceleration", .space = vector_space, .components = 2});
    const auto previous_velocity = sys.addField(
        FieldSpec{.name = "previous_mesh_velocity", .space = vector_space, .components = 2});
    const auto predicted_velocity = sys.addField(
        FieldSpec{.name = "predicted_mesh_velocity", .space = vector_space, .components = 2});

    sys.bindMeshMotionField(MeshMotionFieldRole::Displacement, displacement);
    sys.bindMeshMotionField("velocity", "mesh_velocity");
    sys.bindMeshMotionField("previous_coordinates", previous);
    sys.bindMeshMotionField("acceleration", acceleration);
    sys.bindMeshMotionField("previous_velocity", previous_velocity);
    sys.bindMeshMotionField("predicted_velocity", predicted_velocity);

    const auto access = sys.meshMotionFieldAccess();
    EXPECT_EQ(access.mesh_displacement, displacement);
    EXPECT_EQ(access.mesh_velocity, velocity);
    EXPECT_EQ(access.previous_coordinates, previous);
    EXPECT_EQ(access.mesh_acceleration, acceleration);
    EXPECT_EQ(access.previous_mesh_velocity, previous_velocity);
    EXPECT_EQ(access.predicted_mesh_velocity, predicted_velocity);

    const auto bound_displacement = sys.meshMotionField(MeshMotionFieldRole::Displacement);
    ASSERT_TRUE(bound_displacement.has_value());
    EXPECT_EQ(*bound_displacement, displacement);
}

TEST(FESystem, MeshMotionFieldAccessInfersStandardRegisteredFields)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto displacement = sys.addField(
        FieldSpec{.name = "mesh_displacement", .space = vector_space, .components = 2});
    const auto velocity = sys.addField(
        FieldSpec{.name = "mesh_velocity", .space = vector_space, .components = 2});
    const auto acceleration = sys.addField(
        FieldSpec{.name = "mesh_acceleration", .space = vector_space, .components = 2});

    const auto access = sys.meshMotionFieldAccess();
    EXPECT_EQ(access.mesh_displacement, displacement);
    EXPECT_EQ(access.mesh_velocity, velocity);
    EXPECT_EQ(access.mesh_acceleration, acceleration);
}

TEST(FESystem, PrescribedDataFieldIsExcludedFromUnknownLayout)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto u = sys.addField(
        FieldSpec{.name = "u", .space = scalar_space, .components = 1});
    const auto p = sys.addField(
        FieldSpec{.name = "p", .space = scalar_space, .components = 1});
    const auto velocity = sys.addField(FieldSpec{.name = "velocity_data",
                                                 .space = vector_space,
                                                 .components = 2,
                                                 .source_kind = FieldSourceKind::PrescribedData});

    EXPECT_EQ(sys.fieldRecord(u).source_kind, FieldSourceKind::Unknown);
    EXPECT_EQ(sys.fieldRecord(p).source_kind, FieldSourceKind::Unknown);
    EXPECT_EQ(sys.fieldRecord(velocity).source_kind, FieldSourceKind::PrescribedData);
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(u));
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(p));
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(velocity));

    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.addCellKernel("mass", p, std::make_shared<MassKernel>(1.0));
    sys.setup();

    EXPECT_EQ(sys.dofHandler().getNumDofs(), 8);
    EXPECT_EQ(sys.fieldDofHandler(velocity).getNumDofs(), 8);
    EXPECT_EQ(sys.fieldMap().numFields(), 2u);
    ASSERT_NE(sys.blockMap(), nullptr);
    EXPECT_EQ(sys.blockMap()->numBlocks(), 2u);
}

TEST(FESystem, UnknownFieldIdsInDofMapOrderSkipsPrescribedFieldIdGaps)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto u = sys.addField(
        FieldSpec{.name = "u", .space = scalar_space, .components = 1});
    const auto prescribed_velocity = sys.addField(FieldSpec{.name = "velocity_data",
                                                            .space = vector_space,
                                                            .components = 2,
                                                            .source_kind = FieldSourceKind::PrescribedData});
    const auto p = sys.addField(
        FieldSpec{.name = "p", .space = scalar_space, .components = 1});

    ASSERT_EQ(u, 0);
    ASSERT_EQ(prescribed_velocity, 1);
    ASSERT_EQ(p, 2);
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(u));
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(prescribed_velocity));
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(p));

    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.addCellKernel("mass", p, std::make_shared<MassKernel>(1.0));
    sys.setup();

    const auto unknown_fields = sys.unknownFieldIdsInDofMapOrder();
    ASSERT_EQ(unknown_fields.size(), 2u);
    EXPECT_EQ(unknown_fields[0], u);
    EXPECT_EQ(unknown_fields[1], p);
    EXPECT_EQ(sys.fieldMap().getField(0).name, "u");
    EXPECT_EQ(sys.fieldMap().getField(1).name, "p");
}

namespace {

struct LayoutField {
    std::string name;
    int components{1};
    std::optional<svmp::FE::systems::SolverRole> role{};
    std::string block{};
};

svmp::FE::backends::BlockLayout deriveLayoutOf(const std::vector<LayoutField>& fields,
                                               svmp::FE::systems::BlockLayoutRequest request)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    FESystem sys(mesh);
    sys.addOperator("mass");
    for (const auto& field : fields) {
        std::shared_ptr<const svmp::FE::spaces::FunctionSpace> space = scalar_space;
        if (field.components > 1) {
            space = std::make_shared<ProductSpace>(scalar_space, field.components);
        }
        const auto id = sys.addField(FieldSpec{.name = field.name,
                                               .space = space,
                                               .components = field.components,
                                               .solver_role = field.role,
                                               .solver_block = field.block});
        sys.addCellKernel("mass", id, std::make_shared<MassKernel>(1.0));
    }
    sys.setup();
    return svmp::FE::systems::deriveBlockLayout(sys, request);
}

std::string describe(const svmp::FE::backends::BlockLayout& layout)
{
    std::string text;
    for (const auto& block : layout.blocks) {
        text += block.name + "(" + std::to_string(block.start_component) + ":" +
                std::to_string(block.n_components) + ":" +
                std::to_string(static_cast<int>(block.role)) + ") ";
    }
    text += "pair=" + (layout.primary_block ? std::to_string(*layout.primary_block) : std::string("-")) +
            "/" + (layout.constraint_block ? std::to_string(*layout.constraint_block) : std::string("-"));
    return text;
}

} // namespace

TEST(FESystem, BlockLayoutFollowsDeclaredSolverRoles)
{
    using svmp::FE::systems::BlockLayoutRequest;
    using svmp::FE::systems::SolverRole;
    constexpr auto constraint = SolverRole::Constraint;
    const BlockLayoutRequest split{.split_by_role = true, .name_saddle_pair = true};
    const BlockLayoutRequest pair{.split_by_role = false, .name_saddle_pair = true};
    const std::string velocity_block = "VelocityAuxiliaryComputationalPrimary";

    // Navier-Stokes: two single-field runs stay unmerged, with the pair named.
    const std::vector<LayoutField> ns{{"Velocity", 2, {}, velocity_block}, {"Pressure", 1, constraint}};
    EXPECT_EQ(describe(deriveLayoutOf(ns, split)), "Velocity(0:2:0) Pressure(2:1:0) pair=0/1");
    EXPECT_EQ(describe(deriveLayoutOf(ns, {})), "Velocity(0:2:0) Pressure(2:1:0) pair=-/-");

    // Navier-Stokes with a level set and its extension velocity.
    const std::vector<LayoutField> ns_level_set{{"Velocity", 2, {}, velocity_block},
                                                {"phi", 1},
                                                {"LevelSetAdvectionVelocity", 2},
                                                {"Pressure", 1, constraint}};
    EXPECT_EQ(describe(deriveLayoutOf(ns_level_set, split)),
              "VelocityAuxiliaryComputationalPrimary(0:5:1) Pressure(5:1:2) pair=0/1");
    EXPECT_EQ(describe(deriveLayoutOf(ns_level_set, {})),
              "Velocity(0:2:0) phi(2:1:0) LevelSetAdvectionVelocity(3:2:0) Pressure(5:1:0) pair=-/-");

    // A level set registered before the velocity: the first stated block names the group.
    const std::vector<LayoutField> level_set_first{
        {"phi", 1}, {"Velocity", 2, {}, velocity_block}, {"Pressure", 1, constraint}};
    EXPECT_EQ(describe(deriveLayoutOf(level_set_first, split)),
              "VelocityAuxiliaryComputationalPrimary(0:3:1) Pressure(3:1:2) pair=0/1");

    // Ustruct: displacement and velocity form the primary block.
    const std::vector<LayoutField> ustruct{
        {"Displacement", 2, {}, "UstructKinematicMomentum"}, {"Velocity", 2}, {"Pressure", 1, constraint}};
    EXPECT_EQ(describe(deriveLayoutOf(ustruct, split)),
              "UstructKinematicMomentum(0:4:1) Pressure(4:1:2) pair=0/1");
    EXPECT_EQ(describe(deriveLayoutOf(ustruct, pair)),
              "Displacement(0:2:0) Velocity(2:2:0) Pressure(4:1:0) pair=0/2");

    // Two constraint fields merge too; an unnamed group joins its field names.
    const std::vector<LayoutField> two_fluid{{"level_set", 1, {}, "Primary"},
                                             {"phase", 1},
                                             {"u_negative", 2},
                                             {"u_positive", 2},
                                             {"p_negative", 1, constraint, "Constraints"},
                                             {"p_positive", 1, constraint}};
    EXPECT_EQ(describe(deriveLayoutOf(two_fluid, split)), "Primary(0:6:1) Constraints(6:2:2) pair=0/1");
    const std::vector<LayoutField> unnamed{{"a", 1}, {"b", 1}, {"c", 1, constraint}};
    EXPECT_EQ(describe(deriveLayoutOf(unnamed, split)), "a+b(0:2:1) c(2:1:2) pair=0/1");

    // A primary field after the constraint field: not merged, the pair named by role.
    const std::vector<LayoutField> ale{
        {"Velocity", 2, {}, velocity_block}, {"Pressure", 1, constraint}, {"mesh_displacement", 2}};
    EXPECT_EQ(describe(deriveLayoutOf(ale, split)),
              "Velocity(0:2:0) Pressure(2:1:0) mesh_displacement(3:2:0) pair=0/1");

    // No constraint field: no constraint block.
    const std::vector<LayoutField> level_set_only{{"phi", 1}, {"LevelSetAdvectionVelocity", 2}};
    EXPECT_EQ(describe(deriveLayoutOf(level_set_only, split)),
              "phi(0:1:0) LevelSetAdvectionVelocity(1:2:0) pair=0/-");
}

// The unknown-field order: one field per entry, field i in the unknown vector
// with entry i's components, 0 meaning the spatial dimension; the components
// of a role are the sum over its entries.
TEST(FESystem, UnknownFieldOrderHoldsForExactlyTheDeclaredFieldsInOrder)
{
    using svmp::FE::systems::SolverRole;
    using svmp::FE::systems::UnknownFieldOrderEntry;
    using svmp::FE::systems::unknownFieldOrderComponents;
    using svmp::FE::systems::unknownFieldOrderHolds;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, 2);
    const auto fields = [&](FieldSourceKind last) {
        auto sys = std::make_unique<FESystem>(mesh);
        (void)sys->addField(FieldSpec{.name = "s", .space = scalar_space, .components = 1});
        (void)sys->addField(FieldSpec{.name = "v", .space = vector_space, .components = 2});
        (void)sys->addField(FieldSpec{.name = "q", .space = scalar_space, .components = 1, .source_kind = last});
        return sys;
    };
    const auto unknowns = fields(FieldSourceKind::Unknown);
    const std::array<UnknownFieldOrderEntry, 3> order{{{1}, {0}, {1, SolverRole::Constraint}}};
    EXPECT_TRUE(unknownFieldOrderHolds(*unknowns, order, 2));
    EXPECT_FALSE(unknownFieldOrderHolds(*unknowns, order, 3));
    const std::array<UnknownFieldOrderEntry, 3> stated{{{1}, {2}, {1}}};
    EXPECT_TRUE(unknownFieldOrderHolds(*unknowns, stated, 3));
    const std::array<UnknownFieldOrderEntry, 2> fewer{{{1}, {0}}};
    EXPECT_FALSE(unknownFieldOrderHolds(*unknowns, fewer, 2));
    const std::array<UnknownFieldOrderEntry, 4> more{{{1}, {0}, {1}, {1}}};
    EXPECT_FALSE(unknownFieldOrderHolds(*unknowns, more, 2));
    const std::array<UnknownFieldOrderEntry, 3> reordered{{{0}, {1}, {1}}};
    EXPECT_FALSE(unknownFieldOrderHolds(*unknowns, reordered, 2));
    // A prescribed field is not in the unknown vector.
    EXPECT_FALSE(unknownFieldOrderHolds(*fields(FieldSourceKind::PrescribedData), order, 2));

    EXPECT_EQ(unknownFieldOrderComponents(order, SolverRole::Primary, 2), 3);
    EXPECT_EQ(unknownFieldOrderComponents(order, SolverRole::Primary, 3), 4);
    EXPECT_EQ(unknownFieldOrderComponents(order, SolverRole::Constraint, 3), 1);
    EXPECT_EQ(unknownFieldOrderComponents(stated, SolverRole::Constraint, 3), 0);
}

TEST(FESystem, ReusedFieldTakesTheStatedSolverRole)
{
    using svmp::FE::systems::SolverRole;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    FESystem sys(mesh);
    const auto p = sys.addField(FieldSpec{.name = "p", .space = scalar_space, .components = 1});
    EXPECT_FALSE(sys.fieldRecord(p).solver_role.has_value());

    FieldBinding fields(sys, "test");
    EXPECT_EQ(fields.unknown(FieldSpec{.name = "p",
                                       .space = scalar_space,
                                       .components = 1,
                                       .solver_role = SolverRole::Constraint,
                                       .solver_block = "pressures"},
                             "pressure"),
              p);
    EXPECT_EQ(sys.fieldRecord(p).solver_role, SolverRole::Constraint);
    EXPECT_EQ(sys.fieldRecord(p).solver_block, "pressures");

    // A reuse that states nothing keeps them; one that contradicts them throws.
    EXPECT_EQ(fields.unknown(FieldSpec{.name = "p", .space = scalar_space, .components = 1}, "pressure"), p);
    EXPECT_EQ(sys.fieldRecord(p).solver_role, SolverRole::Constraint);
    EXPECT_THROW((void)fields.unknown(FieldSpec{.name = "p",
                                                .space = scalar_space,
                                                .components = 1,
                                                .solver_role = SolverRole::Primary},
                                      "pressure"),
                 std::invalid_argument);
    EXPECT_THROW((void)fields.unknown(FieldSpec{.name = "p",
                                                .space = scalar_space,
                                                .components = 1,
                                                .solver_block = "other"},
                                      "pressure"),
                 std::invalid_argument);
}

TEST(FESystem, TaggedTermsFormTheirWorkChannelInTagOrder)
{
    using svmp::FE::forms::FormExpr;
    using svmp::FE::forms::sumOf;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = scalar_space, .components = 1});
    const auto p = sys.addField(FieldSpec{.name = "p", .space = scalar_space, .components = 1});
    const auto U = svmp::FE::forms::StateField(u, *scalar_space, "u");
    const auto v = svmp::FE::forms::TestField(u, *scalar_space, "v");
    const auto q = svmp::FE::forms::TestField(p, *scalar_space, "q");
    svmp::FE::systems::FormulationBuilder F(sys, "equations", {});

    // The residual built through tag() is the residual without it, and the
    // channel is the left fold of the tagged terms of one test field.
    const auto seed = (U * v).dx();
    const auto a = (FormExpr::constant(2.0) * U * v).ds(1);
    const auto b = (FormExpr::constant(3.0) * q).dx();
    const auto c = (FormExpr::constant(5.0) * U * v).ds(2);
    FormExpr M = seed;
    FormExpr C;
    M = sumOf(M, F.tag("weak", a));
    C = sumOf(C, F.tag("weak", b));
    M = sumOf(M, F.tag("weak", c));
    M = sumOf(M, F.tag("other", a));
    const auto expected_M = sumOf(sumOf(sumOf(seed, a), c), a);
    EXPECT_EQ(M.toString(), expected_M.toString());
    EXPECT_EQ(C.nodeShared(), b.nodeShared());

    const auto momentum = F.tagged("weak", u);
    ASSERT_TRUE(momentum.isValid());
    EXPECT_EQ(momentum.node()->children(), (std::vector<const svmp::FE::forms::FormExprNode*>{a.node(), c.node()}));
    EXPECT_EQ(F.tagged("weak", p).nodeShared(), b.nodeShared());
    EXPECT_EQ(F.tagged("other", u).nodeShared(), a.nodeShared());
    EXPECT_FALSE(F.tagged("other", p).isValid());
    EXPECT_FALSE(F.tagged("none", u).isValid());

    // A tagged term holds the test function of exactly one field.
    EXPECT_THROW((void)F.tag("weak", FormExpr{}), std::invalid_argument);
    EXPECT_THROW((void)F.tag("weak", (U * U).dx()), std::invalid_argument);
    EXPECT_THROW((void)F.tag("weak", (U * v + q).dx()), std::invalid_argument);
}

namespace {

/// The momentum residual inner(law(eps(u)) , grad(v)) of a law proportional
/// to p eps(u), with p an argument of the law or read by its body, and the
/// Jacobian of that residual with the pressure row p q installed by
/// FormulationBuilder::residual.
struct PressureStrainLaw {
    std::unique_ptr<FESystem> system;
    svmp::FE::systems::BoundUnknown u;
    svmp::FE::systems::BoundUnknown p;
    svmp::FE::forms::FormExpr momentum;
};

PressureStrainLaw buildPressureStrainLaw(bool p_is_an_argument)
{
    using svmp::FE::forms::FormExpr;
    using Kind = svmp::FE::forms::ConstitutiveModel::ValueKind;
    PressureStrainLaw out;
    out.system = std::make_unique<FESystem>(build_single_quad_mesh());
    auto scalar = std::make_shared<H1Space>(ElementType::Quad4, 1);
    auto vector = std::make_shared<ProductSpace>(scalar, 2);
    FieldBinding fields(*out.system, "Owner");
    out.u = fields.unknown("u", vector, "displacement");
    out.p = fields.unknown("p", scalar, "pressure");
    const auto eps = svmp::FE::forms::sym(svmp::FE::forms::grad(out.u.state));
    FormExpr stress;
    if (p_is_an_argument) {
        const auto law = svmp::FE::forms::law(
            "test::pressure_strain", {{Kind::Matrix, Kind::Scalar}, Kind::Matrix},
            [](std::span<const FormExpr> inputs, int) { return inputs[1] * inputs[0]; });
        stress = law({eps, out.p.state});
    } else {
        const auto law = svmp::FE::forms::law("test::pressure_strain_hidden", Kind::Matrix, Kind::Matrix,
                                              [p = out.p.state](const FormExpr& e, int) { return p * e; });
        stress = law(eps);
    }
    out.momentum = svmp::FE::forms::inner(stress, svmp::FE::forms::grad(out.u.test)).dx();
    return out;
}

} // namespace

TEST(FESystem, ALawThatReadsAnUnknownInItsBodyIsRefusedNamingTheLawAndTheUnknown)
{
    // A law proportional to p eps(u).  With p an argument the momentum
    // residual implies the pressure column and assembles it.  Read by the
    // body (captured, not an argument), p is invisible to the install, whose
    // kernels would have neither its column nor its value: the install is
    // refused, naming the law and p, also when p is a trial field.
    auto with_argument = buildPressureStrainLaw(true);
    EXPECT_EQ(svmp::FE::systems::inferInstallFields(*with_argument.system, with_argument.momentum).extra_trial_fields,
              std::vector<svmp::FE::FieldId>{with_argument.p.id});
    {
        auto& sys = *with_argument.system;
        svmp::FE::systems::FormulationBuilder F(sys, "equations", {});
        (void)F.residual(with_argument.momentum);
        (void)F.residual((with_argument.p.state * with_argument.p.test).dx());
        sys.setup();
        const auto n = sys.dofHandler().getNumDofs();
        std::vector<svmp::FE::Real> state(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < state.size(); ++i) {
            state[i] = 0.1 + 0.05 * static_cast<svmp::FE::Real>(i);
        }
        svmp::FE::systems::SystemStateView view;
        view.u = state;
        svmp::FE::assembly::DenseSystemView out(n);
        out.zero();
        svmp::FE::systems::AssemblyRequest request;
        request.op = "equations";
        request.want_matrix = true;
        ASSERT_TRUE(sys.assemble(request, view, &out, nullptr).success);
        const auto p_offset = sys.fieldDofOffset(with_argument.p.id);
        const auto u_offset = sys.fieldDofOffset(with_argument.u.id);
        svmp::FE::Real column = 0.0;
        for (svmp::FE::GlobalIndex i = 0; i < 8; ++i) {
            column += std::abs(out.getMatrixEntry(u_offset + i, p_offset));
        }
        EXPECT_GT(column, 0.0);
    }

    const auto refusal = [](const std::function<void()>& install) {
        try {
            install();
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    for (const bool p_is_a_trial_field : {false, true}) {
        SCOPED_TRACE(p_is_a_trial_field ? "fields u and p" : "field u");
        auto hidden = buildPressureStrainLaw(false);
        const auto message = refusal([&] {
            if (p_is_a_trial_field) {
                (void)svmp::FE::systems::installFormulation(*hidden.system, "momentum", {hidden.u.id, hidden.p.id},
                                                            hidden.momentum);
            } else {
                svmp::FE::systems::FormulationBuilder F(*hidden.system, "momentum", {});
                (void)F.residual(hidden.momentum);
            }
        });
        EXPECT_NE(message.find("the law 'test::pressure_strain_hidden'"), std::string::npos) << message;
        EXPECT_NE(message.find("reads the unknown 'p'"), std::string::npos) << message;
    }
}

TEST(FESystem, AFunctionalOfALawWrittenAsFormsIsTheFunctionalOfItsBody)
{
    // A law written as forms has no pointwise evaluation; a functional of it
    // (a quantity, a derived result such as a stress output) expands its
    // calls as residual kernels do, so it is the functional of the body, bit
    // for bit.
    using svmp::FE::forms::FormExpr;
    using Kind = svmp::FE::forms::ConstitutiveModel::ValueKind;
    FESystem sys(build_single_quad_mesh());
    auto scalar = std::make_shared<H1Space>(ElementType::Quad4, 1);
    FieldBinding fields(sys, "Owner");
    const auto u = fields.unknown("u", scalar, "solution");
    svmp::FE::systems::FormulationBuilder F(sys, "equations", {});
    (void)F.residual((u.state * u.test).dx());
    sys.setup();
    const auto law = svmp::FE::forms::law("test::cubic", Kind::Scalar, Kind::Scalar,
                                          [](const FormExpr& x, int) { return x * x * x + FormExpr::constant(2.0) * x; });
    std::vector<svmp::FE::Real> state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()));
    for (std::size_t i = 0; i < state.size(); ++i) {
        state[i] = 0.3 + 0.1 * static_cast<svmp::FE::Real>(i);
    }
    svmp::FE::systems::SystemStateView view;
    view.u = state;
    const std::array<FormExpr, 2> forms{law(u.state).dx(),
                                        (u.state * u.state * u.state + FormExpr::constant(2.0) * u.state).dx()};
    const auto values = svmp::FE::systems::evaluateFunctionalForms(sys, forms, view,
                                                                    svmp::FE::systems::CollectiveCommunicator{});
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values[0].value, values[1].value);
    EXPECT_GT(values[1].value, 0.0);
}

/**
 * The term a tag records is the term the residual installs: R - F.tag(l, a)
 * installs -a and is refused, R + F.tag(l, -a) records -a; a tagged term
 * installed twice, inside a product, or not at all before its work channel is
 * refused, naming the label and the row.
 */
TEST(FESystem, TaggedTermsAreTheInstalledSummands)
{
    using svmp::FE::forms::FormExpr;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = scalar_space, .components = 1});
    const auto U = svmp::FE::forms::StateField(u, *scalar_space, "u");
    const auto v = svmp::FE::forms::TestField(u, *scalar_space, "v");
    const auto seed = (U * v).dx();
    const auto a = (FormExpr::constant(2.0) * U * v).ds(1);

    const auto refusal = [](const std::function<void()>& install) -> std::string {
        try {
            install();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return {};
    };
    const auto names = [](const std::string& message, const std::string& what) {
        return message.find("the term tagged 'load' in the row of 'u'") != std::string::npos &&
               message.find(what) != std::string::npos;
    };

    {
        svmp::FE::systems::FormulationBuilder F(sys, "subtracted", {});
        const auto R = seed - F.tag("load", a);
        const auto message = refusal([&] { (void)F.install({u}, R); });
        EXPECT_TRUE(names(message, "installed with sign -1")) << message;
    }
    {
        svmp::FE::systems::FormulationBuilder F(sys, "signed", {});
        const auto R = seed + F.tag("load", -a);
        EXPECT_NO_THROW((void)F.install({u}, R));
        EXPECT_EQ(F.tagged("load", u).toString(), (-a).toString());
        EXPECT_FALSE(F.workChannel("work", {{.test_field = u, .form = F.tagged("load", u)}}).empty());
    }
    {
        svmp::FE::systems::FormulationBuilder F(sys, "twice", {});
        const auto t = F.tag("load", a);
        const auto message = refusal([&] { (void)F.residual(seed + t + t); });
        EXPECT_TRUE(names(message, "installed 2 times but tagged 1 times")) << message;
    }
    {
        svmp::FE::systems::FormulationBuilder F(sys, "scaled", {});
        const auto R = seed + FormExpr::constant(2.0) * F.tag("load", a);
        const auto message = refusal([&] { (void)F.installGroup({u}, R, {}); });
        EXPECT_TRUE(names(message, "not as a summand of the residual")) << message;
    }
    {
        svmp::FE::systems::FormulationBuilder F(sys, "dropped", {});
        (void)F.tag("load", a);
        EXPECT_NO_THROW((void)F.install({u}, seed));
        const auto message =
            refusal([&] { (void)F.workChannel("work", {{.test_field = u, .form = F.tagged("load", u)}}); });
        EXPECT_TRUE(names(message, "installed 0 times but tagged 1 times")) << message;
    }
}

TEST(FESystem, DerivedMeshVelocityIsExcludedFromUnknownLayout)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto temperature = sys.addField(
        FieldSpec{.name = "temperature", .space = scalar_space, .components = 1});
    const auto displacement = sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);
    const auto velocity =
        sys.addDerivedMeshVelocityField("mesh_velocity", vector_space, displacement);

    EXPECT_EQ(sys.fieldRecord(temperature).source_kind, FieldSourceKind::Unknown);
    EXPECT_EQ(sys.fieldRecord(displacement).source_kind, FieldSourceKind::Unknown);
    EXPECT_EQ(sys.fieldRecord(velocity).source_kind, FieldSourceKind::DerivedFromUnknown);
    EXPECT_EQ(sys.fieldRecord(velocity).derived.source_field, displacement);
    EXPECT_EQ(sys.fieldRecord(velocity).derived.role, DerivedFieldRole::TimeDerivative);
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(temperature));
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(displacement));
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(velocity));

    sys.addOperator("mass");
    sys.addCellKernel("mass", temperature, std::make_shared<MassKernel>(1.0));
    sys.addCellKernel("mass", displacement, std::make_shared<MassKernel>(1.0));
    sys.setup();

    EXPECT_EQ(sys.dofHandler().getNumDofs(), 12);
    EXPECT_EQ(sys.fieldDofHandler(velocity).getNumDofs(), 8);
    EXPECT_EQ(sys.fieldMap().numFields(), 2u);
    ASSERT_NE(sys.blockMap(), nullptr);
    EXPECT_EQ(sys.blockMap()->numBlocks(), 2u);
}

TEST(FESystem, ALEBindingCoupledDisplacementCreatesDerivedVelocityAndInstallMetadata)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto temperature = sys.addField(
        FieldSpec{.name = "temperature", .space = scalar_space, .components = 1});
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);

    const auto ale = resolveALEBinding(
        sys,
        ALEBindingOptions{
            .enabled = true,
            .dimension = 2,
            .mesh_velocity_field_name = "mesh_velocity",
            .mesh_displacement_field_name = "mesh_displacement",
            .mesh_velocity_space = vector_space,
            .mesh_displacement_space = vector_space,
        });

    ASSERT_TRUE(ale.enabled);
    EXPECT_TRUE(ale.coupled());
    EXPECT_EQ(ale.geometry_tangent_path,
              svmp::FE::forms::GeometryTangentPath::SymbolicRequired);
    EXPECT_EQ(ale.mesh_displacement_field, displacement);
    ASSERT_NE(ale.mesh_velocity_field, svmp::FE::INVALID_FIELD_ID);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement), displacement);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Velocity),
              ale.mesh_velocity_field);

    const auto& velocity_record = sys.fieldRecord(ale.mesh_velocity_field);
    EXPECT_EQ(velocity_record.source_kind, FieldSourceKind::DerivedFromUnknown);
    EXPECT_EQ(velocity_record.derived.source_field, displacement);
    EXPECT_EQ(velocity_record.derived.role, DerivedFieldRole::TimeDerivative);
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(ale.mesh_velocity_field));
    EXPECT_TRUE(sys.geometricNonlinearityEnabled());

    svmp::FE::systems::FormInstallOptions install;
    ale.configureInstallOptions(install);
    EXPECT_EQ(install.compiler_options.geometry_sensitivity.mode,
              svmp::FE::forms::GeometrySensitivityMode::MeshMotionUnknowns);
    EXPECT_EQ(install.compiler_options.geometry_sensitivity.mesh_motion_field,
              displacement);
    EXPECT_EQ(install.compiler_options.geometry_tangent_path,
              svmp::FE::forms::GeometryTangentPath::SymbolicRequired);
    ASSERT_EQ(install.extra_trial_fields.size(), 1u);
    EXPECT_EQ(install.extra_trial_fields.front(), displacement);

    sys.addOperator("mass");
    sys.addCellKernel("mass", temperature, std::make_shared<MassKernel>(1.0));
    sys.addCellKernel("mass", displacement, std::make_shared<MassKernel>(1.0));
    sys.setup();

    EXPECT_EQ(sys.dofHandler().getNumDofs(), 12);
    EXPECT_EQ(sys.fieldDofHandler(ale.mesh_velocity_field).getNumDofs(), 8);
    EXPECT_EQ(sys.fieldMap().numFields(), 2u);
}

TEST(FESystem, ALEBindingCoupledDisplacementPreservesTangentPathOverride)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);

    const auto ale = resolveALEBinding(
        sys,
        ALEBindingOptions{
            .enabled = true,
            .dimension = 2,
            .geometry_tangent_path = svmp::FE::forms::GeometryTangentPath::ADReference,
            .mesh_velocity_field_name = "mesh_velocity",
            .mesh_displacement_field_name = "mesh_displacement",
            .mesh_velocity_space = vector_space,
            .mesh_displacement_space = vector_space,
        });

    svmp::FE::systems::FormInstallOptions install;
    install.compiler_options.use_symbolic_tangent = true;
    ale.configureInstallOptions(install);

    EXPECT_EQ(ale.mesh_displacement_field, displacement);
    EXPECT_EQ(ale.geometry_tangent_path,
              svmp::FE::forms::GeometryTangentPath::ADReference);
    EXPECT_EQ(install.compiler_options.geometry_tangent_path,
              svmp::FE::forms::GeometryTangentPath::ADReference);
    EXPECT_EQ(install.compiler_options.geometry_sensitivity.mode,
              svmp::FE::forms::GeometrySensitivityMode::MeshMotionUnknowns);
    ASSERT_EQ(install.extra_trial_fields.size(), 1u);
    EXPECT_EQ(install.extra_trial_fields.front(), displacement);
}

namespace {

std::string invalidArgumentText(const std::function<void()>& call)
{
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return "no exception";
}

} // namespace

TEST(FESystem, FieldBindingRegistersAndReusesCompatibleFields)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto quadratic_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/2);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);
    EXPECT_TRUE(svmp::FE::systems::spacesCompatible(*scalar_space, *scalar_space));
    EXPECT_FALSE(svmp::FE::systems::spacesCompatible(*scalar_space, *quadratic_space));

    FESystem sys(mesh);
    FieldBinding fields(sys, "Owner::registerOn");
    const auto u = fields.unknown(FieldSpec{.name = "u", .space = vector_space, .components = 2}, "velocity");
    ASSERT_NE(u, svmp::FE::INVALID_FIELD_ID);
    EXPECT_EQ(fields.unknown(FieldSpec{.name = "u", .space = vector_space, .components = 2}, "velocity"), u);
    const auto f = fields.prescribed(
        FieldSpec{.name = "f", .space = vector_space, .components = 2,
                  .source_kind = FieldSourceKind::PrescribedData},
        /*auto_register=*/true, "momentum source");
    EXPECT_EQ(sys.fieldRecord(f).source_kind, FieldSourceKind::PrescribedData);

    EXPECT_EQ(invalidArgumentText([&] {
                  (void)fields.unknown(FieldSpec{.name = "u", .space = scalar_space, .components = 1}, "velocity");
              }),
              "Owner::registerOn velocity: existing field 'u' has component count 2, expected 1");
    EXPECT_EQ(invalidArgumentText([&] {
                  (void)fields.prescribed(FieldSpec{.name = "u", .space = vector_space, .components = 2},
                                          /*auto_register=*/true, "data");
              }),
              "Owner::registerOn data: existing field 'u' must be a prescribed data field");
    EXPECT_EQ(invalidArgumentText([&] {
                  (void)fields.prescribed(FieldSpec{.name = "g", .space = scalar_space, .components = 1},
                                          /*auto_register=*/false, "data");
              }),
              "Owner::registerOn data: prescribed field 'g' was requested but is not registered");
    EXPECT_EQ(invalidArgumentText([&] {
                  FieldBinding::check(sys, FieldSpec{.name = "", .space = scalar_space}, FieldSourceKind::Unknown,
                                      /*allow_missing=*/true, "Owner::preflight");
              }),
              "Owner::preflight: field name must be non-empty");
    EXPECT_EQ(invalidArgumentText([&] {
                  FieldBinding::requireDistinctNames("Owner", {{"velocity", "u"}, {"pressure", ""}, {"data", "u"}});
              }),
              "Owner: field name 'u' is assigned to both velocity and data");
    EXPECT_NO_THROW(FieldBinding::requireDistinctNames("Owner", {{"velocity", "u"}, {"pressure", "p"}}));
}

TEST(FESystem, FieldSymbolBundlesPreserveExplicitNamesAndTrueIds)
{
    FESystem sys(build_single_quad_mesh());
    auto space = std::make_shared<H1Space>(ElementType::Quad4, 1);
    FieldBinding fields(sys, "Owner");
    const auto first = fields.unknownSymbols(
        FieldSpec{.name = "temperature", .space = space}, "temperature", "custom_u", "custom_v");
    const auto data = fields.prescribedSymbol(
        FieldSpec{.name = "forcing", .space = space, .source_kind = FieldSourceKind::PrescribedData},
        true, "forcing", "custom_f");
    const auto second = fields.unknownSymbols(
        FieldSpec{.name = "pressure", .space = space}, "pressure", "custom_p", "custom_q");

    EXPECT_EQ(first.id, 0u);
    EXPECT_EQ(data.id, 1u);
    EXPECT_EQ(second.id, 2u);
    EXPECT_EQ(first.id, sys.findFieldByName("temperature"));
    EXPECT_EQ(second.id, sys.findFieldByName("pressure"));
    EXPECT_EQ(first.state.node()->fieldId(), first.id);
    EXPECT_EQ(first.test.node()->fieldId(), first.id);
    EXPECT_EQ(second.state.node()->fieldId(), second.id);
    EXPECT_EQ(second.test.node()->fieldId(), second.id);
    EXPECT_NE(first.test.node()->fieldId(), second.test.node()->fieldId());
    EXPECT_EQ(first.state.toString(), "custom_u");
    EXPECT_EQ(first.test.toString(), "custom_v");
    EXPECT_EQ(second.state.toString(), "custom_p");
    EXPECT_EQ(second.test.toString(), "custom_q");
    EXPECT_EQ(data.value.toString(), "custom_f");
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(first.id));
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(data.id));
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(second.id));
}

TEST(FESystem, FieldSymbolBundlesSurviveRegistryGrowthAndCallerDestruction)
{
    svmp::FE::systems::BoundUnknown unknown;
    svmp::FE::systems::BoundPrescribed prescribed;
    {
        FESystem sys(build_single_quad_mesh());
        auto space = std::make_shared<H1Space>(ElementType::Quad4, 1);
        FieldBinding fields(sys, "TemporaryOwner");
        std::string state_name = "owned_state";
        std::string test_name = "owned_test";
        std::string data_name = "owned_data";
        FieldSpec spec{.name = "original", .space = space};
        unknown = fields.unknownSymbols(spec, "original", state_name, test_name);
        prescribed = fields.prescribedSymbol(
            FieldSpec{.name = "data", .space = space, .source_kind = FieldSourceKind::PrescribedData},
            true, "data", data_name);
        state_name.assign("changed_state");
        test_name.assign("changed_test");
        data_name.assign("changed_data");
        for (int i = 0; i < 128; ++i) {
            (void)fields.unknown(FieldSpec{.name = "later_" + std::to_string(i), .space = space}, "later");
        }
    }

    EXPECT_EQ(unknown.id, 0u);
    EXPECT_EQ(prescribed.id, 1u);
    EXPECT_EQ(unknown.state.toString(), "owned_state");
    EXPECT_EQ(unknown.test.toString(), "owned_test");
    EXPECT_EQ(prescribed.value.toString(), "owned_data");
    const std::array expressions{unknown.state, unknown.test, prescribed.value};
    for (const auto& expression : expressions) {
        ASSERT_NE(expression.node(), nullptr);
        const auto* signature = expression.node()->spaceSignature();
        ASSERT_NE(signature, nullptr);
        EXPECT_EQ(signature->space_type, svmp::FE::spaces::SpaceType::H1);
        EXPECT_EQ(signature->field_type, svmp::FE::FieldType::Scalar);
        EXPECT_EQ(signature->continuity, svmp::FE::Continuity::C0);
        EXPECT_EQ(signature->value_dimension, 1);
        EXPECT_EQ(signature->topological_dimension, 2);
        EXPECT_EQ(signature->polynomial_order, 1);
        EXPECT_EQ(signature->element_type, ElementType::Quad4);
    }
    EXPECT_EQ(unknown.state.node()->type(), svmp::FE::forms::FormExprType::StateField);
    EXPECT_EQ(unknown.test.node()->type(), svmp::FE::forms::FormExprType::TestFunction);
    EXPECT_EQ(prescribed.value.node()->type(), svmp::FE::forms::FormExprType::StateField);
    EXPECT_EQ(unknown.state.node()->fieldId(), unknown.id);
    EXPECT_EQ(unknown.test.node()->fieldId(), unknown.id);
    EXPECT_EQ(prescribed.value.node()->fieldId(), prescribed.id);
}

TEST(FESystem, FieldSymbolBundlesPreserveReuseAndStrictInsertion)
{
    FESystem sys(build_single_quad_mesh());
    auto space = std::make_shared<H1Space>(ElementType::Quad4, 1);
    FieldBinding fields(sys, "Owner");
    const FieldSpec spec{.name = "u", .space = space};
    const auto strict = fields.addUnknownSymbols(spec, "strict_u", "strict_v");
    const auto reused = fields.unknownSymbols(spec, "solution", "reuse_u", "reuse_v");
    EXPECT_EQ(strict.id, reused.id);
    EXPECT_EQ(sys.registeredFieldCount(), 1u);
    EXPECT_EQ(strict.state.toString(), "strict_u");
    EXPECT_EQ(strict.test.toString(), "strict_v");
    EXPECT_EQ(reused.state.toString(), "reuse_u");
    EXPECT_EQ(reused.test.toString(), "reuse_v");
    EXPECT_EQ(reused.test.node()->fieldId(), strict.id);
    try {
        (void)fields.addUnknownSymbols(spec, "u", "v");
        FAIL() << "Compatible duplicates must reject strict insertion";
    } catch (const svmp::FE::InvalidArgumentException& error) {
        EXPECT_EQ(error.message(), "FieldRegistry::add: field 'u' already exists");
    }
    EXPECT_EQ(sys.registeredFieldCount(), 1u);
}

TEST(FESystem, FieldSymbolBundlesKeepCallerSpaceSignatureOnCompatibleReuse)
{
    class CustomContinuitySpace : public H1Space {
    public:
        CustomContinuitySpace() : H1Space(ElementType::Quad4, 1) {}
        svmp::FE::Continuity continuity() const noexcept override { return svmp::FE::Continuity::Custom; }
    };
    FESystem sys(build_single_quad_mesh());
    auto registered_space = std::make_shared<H1Space>(ElementType::Quad4, 1);
    auto caller_space = std::make_shared<CustomContinuitySpace>();
    FieldBinding fields(sys, "Owner");
    const auto u = fields.unknown(FieldSpec{.name = "u", .space = registered_space}, "solution");
    const auto f = fields.prescribed(
        FieldSpec{.name = "f", .space = registered_space, .source_kind = FieldSourceKind::PrescribedData},
        true, "data");
    ASSERT_TRUE(svmp::FE::systems::spacesCompatible(*registered_space, *caller_space));
    const auto unknown = fields.unknownSymbols(FieldSpec{.name = "u", .space = caller_space}, "solution", "u", "v");
    const auto prescribed = fields.prescribedSymbol(
        FieldSpec{.name = "f", .space = caller_space, .source_kind = FieldSourceKind::PrescribedData},
        false, "data", "f");
    EXPECT_EQ(unknown.id, u);
    EXPECT_EQ(prescribed.id, f);
    EXPECT_EQ(unknown.state.node()->spaceSignature()->continuity, svmp::FE::Continuity::Custom);
    EXPECT_EQ(unknown.test.node()->spaceSignature()->continuity, svmp::FE::Continuity::Custom);
    EXPECT_EQ(prescribed.value.node()->spaceSignature()->continuity, svmp::FE::Continuity::Custom);
    EXPECT_EQ(sys.fieldRecord(u).space->continuity(), svmp::FE::Continuity::C0);
}

TEST(FESystem, FieldSymbolBundlesPreserveCompatibilityErrorOrder)
{
    FESystem sys(build_single_quad_mesh());
    auto scalar = std::make_shared<H1Space>(ElementType::Quad4, 1);
    auto quadratic = std::make_shared<H1Space>(ElementType::Quad4, 2);
    auto vector = std::make_shared<ProductSpace>(scalar, 2);
    FieldBinding fields(sys, "Owner");
    (void)fields.unknown(FieldSpec{.name = "u", .space = scalar}, "solution");
    (void)fields.prescribed(
        FieldSpec{.name = "f", .space = scalar, .source_kind = FieldSourceKind::PrescribedData}, true, "data");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.unknownSymbols(FieldSpec{.name = "f", .space = vector, .components = 2}, "solution", "u", "v");
    }), "Owner solution: existing field 'f' must be an unknown field");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.prescribedSymbol(FieldSpec{.name = "u", .space = vector, .components = 2}, true, "data", "f");
    }), "Owner data: existing field 'u' must be a prescribed data field");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.unknownSymbols(FieldSpec{.name = "u", .space = vector, .components = 2}, "solution", "u", "v");
    }), "Owner solution: existing field 'u' has component count 1, expected 2");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.unknownSymbols(FieldSpec{.name = "u", .space = quadratic}, "solution", "u", "v");
    }), "Owner solution: existing field 'u' uses an incompatible function space: declared as H1 Lagrange "
        "order 1, 4 DOFs on element type 2, requested as H1 Lagrange order 2, 9 DOFs on element type 2");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.prescribedSymbol(
            FieldSpec{.name = "f", .space = quadratic, .source_kind = FieldSourceKind::PrescribedData}, true, "data", "f");
    }), "Owner data: existing field 'f' uses an incompatible function space: declared as H1 Lagrange "
        "order 1, 4 DOFs on element type 2, requested as H1 Lagrange order 2, 9 DOFs on element type 2");
    EXPECT_EQ(sys.registeredFieldCount(), 2u);
}

TEST(FESystem, AFieldReusedByNameNamesTheSameBasisAndSupport)
{
    // Raviart-Thomas and BDM spaces of one order on one cell agree on the
    // space type, field type, dimensions, order and cell; reuse by name
    // compares the basis too, in either order of declaration, names both
    // declarations, and leaves the field numbering as it was.
    using svmp::FE::BasisType;
    using svmp::FE::spaces::HDivSpace;
    const auto rt = std::make_shared<HDivSpace>(ElementType::Triangle3, 1, BasisType::RaviartThomas);
    const auto bdm = std::make_shared<HDivSpace>(ElementType::Triangle3, 1, BasisType::BDM);
    ASSERT_EQ(rt->space_type(), bdm->space_type());
    ASSERT_EQ(rt->polynomial_order(), bdm->polynomial_order());
    ASSERT_EQ(rt->value_dimension(), bdm->value_dimension());
    EXPECT_FALSE(svmp::FE::systems::spacesCompatible(*rt, *bdm));
    const auto text = [](const std::shared_ptr<HDivSpace>& space, const char* family) {
        return std::string("H(div) ") + family + " order 1, " + std::to_string(space->dofs_per_element()) +
               " DOFs on element type 1";
    };
    for (const bool rt_first : {true, false}) {
        SCOPED_TRACE(rt_first ? "RT, then BDM" : "BDM, then RT");
        const auto& first = rt_first ? rt : bdm;
        const auto& second = rt_first ? bdm : rt;
        FESystem sys(build_single_quad_mesh());
        FieldBinding wall(sys, "PorousWall");
        FieldBinding flux(sys, "Darcy");
        const auto q = flux.unknown("q", first, "flux");
        EXPECT_EQ(invalidArgumentText([&] { (void)wall.unknown("q", second, "flux"); }),
                  "PorousWall flux: existing field 'q' uses an incompatible function space: declared as " +
                      text(first, rt_first ? "Raviart-Thomas" : "BDM") + ", requested as " +
                      text(second, rt_first ? "BDM" : "Raviart-Thomas"));
        // The refusal registered nothing: the next field takes the next id.
        EXPECT_EQ(sys.registeredFieldCount(), 1u);
        const auto p = flux.unknown("p", std::make_shared<svmp::FE::spaces::L2Space>(ElementType::Triangle3, 0),
                                    "pressure");
        EXPECT_EQ(q.id, 0);
        EXPECT_EQ(p.id, 1);
        // The same declaration is reused.
        EXPECT_EQ(wall.unknown("q", first, "flux").id, q.id);
    }

    // A field declared on one domain is not the field of another.
    FESystem sys(build_single_quad_mesh());
    FieldBinding fields(sys, "Owner");
    const auto scalar = std::make_shared<H1Space>(ElementType::Quad4, 1);
    (void)fields.unknown(FieldSpec{.name = "c", .space = scalar, .participant_domain_id = 1}, "solution");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.unknown(FieldSpec{.name = "c", .space = scalar, .participant_domain_id = 2}, "solution");
    }), "Owner solution: existing field 'c' is declared on domain 1, requested on domain 2");
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.unknown(FieldSpec{.name = "c", .space = scalar}, "solution");
    }), "Owner solution: existing field 'c' is declared on domain 1, requested on the whole mesh");
    EXPECT_EQ(sys.registeredFieldCount(), 1u);
}

TEST(FESystem, PrescribedFieldSymbolRetainsSourceKindAndRegistrationPolicy)
{
    FESystem sys(build_single_quad_mesh());
    auto space = std::make_shared<H1Space>(ElementType::Quad4, 1);
    FieldBinding fields(sys, "Owner");
    const FieldSpec spec{.name = "f", .space = space, .source_kind = FieldSourceKind::PrescribedData};
    EXPECT_EQ(invalidArgumentText([&] {
        (void)fields.prescribedSymbol(spec, false, "data", "f_value");
    }), "Owner data: prescribed field 'f' was requested but is not registered");
    EXPECT_EQ(sys.registeredFieldCount(), 0u);
    const auto added = fields.prescribedSymbol(spec, true, "data", "f_value");
    const auto reused = fields.prescribedSymbol(spec, false, "data", "other_f_value");
    EXPECT_EQ(added.id, reused.id);
    EXPECT_EQ(added.id, sys.findFieldByName("f"));
    EXPECT_EQ(added.value.node()->fieldId(), added.id);
    EXPECT_EQ(added.value.toString(), "f_value");
    EXPECT_EQ(reused.value.toString(), "other_f_value");
    EXPECT_EQ(sys.fieldRecord(added.id).source_kind, FieldSourceKind::PrescribedData);
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(added.id));
    EXPECT_EQ(sys.registeredFieldCount(), 1u);

    for (const auto source : {FieldSourceKind::PrescribedData, FieldSourceKind::DerivedFromUnknown}) {
        const FieldSpec wrong{.name = "wrong_unknown", .space = space, .source_kind = source};
        EXPECT_THROW((void)fields.unknownSymbols(wrong, "solution", "u", "v"), std::invalid_argument);
        EXPECT_THROW((void)fields.addUnknownSymbols(wrong, "u", "v"), std::invalid_argument);
        (void)fields.unknown(FieldSpec{.name = "existing_unknown", .space = space}, "solution");
        EXPECT_THROW((void)fields.unknownSymbols(
            FieldSpec{.name = "existing_unknown", .space = space, .source_kind = source},
            "solution", "u", "v"), std::invalid_argument);
    }
    for (const auto source : {FieldSourceKind::Unknown, FieldSourceKind::DerivedFromUnknown}) {
        const FieldSpec wrong{.name = "wrong_data", .space = space, .source_kind = source};
        EXPECT_THROW((void)fields.prescribedSymbol(wrong, true, "data", "f"), std::invalid_argument);
        EXPECT_THROW((void)fields.prescribedSymbol(
            FieldSpec{.name = "f", .space = space, .source_kind = source}, false, "data", "f"),
            std::invalid_argument);
    }
    EXPECT_EQ(sys.registeredFieldCount(), 2u);
}

TEST(FESystem, MeshDisplacementBindingRegistersUnknownAndBindsRole)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto binding = resolveMeshDisplacementBinding(
        sys,
        MeshDisplacementBindingOptions{
            .enabled = true,
            .dimension = 2,
            .field_name = "mesh_displacement",
            .space = vector_space,
            .auto_register_field = true,
            .bind_as_mesh_displacement = true,
        });

    ASSERT_TRUE(binding.enabled);
    ASSERT_NE(binding.displacement_field, svmp::FE::INVALID_FIELD_ID);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement),
              binding.displacement_field);
    EXPECT_EQ(sys.fieldRecord(binding.displacement_field).source_kind,
              FieldSourceKind::Unknown);
    EXPECT_TRUE(sys.fieldParticipatesInUnknownVector(binding.displacement_field));

    sys.addOperator("mass");
    sys.addCellKernel("mass", binding.displacement_field, std::make_shared<MassKernel>(1.0));
    sys.setup();

    EXPECT_EQ(sys.dofHandler().getNumDofs(), 8);
    EXPECT_EQ(sys.fieldMap().numFields(), 1u);
}

TEST(FESystem, MeshDisplacementBindingRejectsPrescribedDataField)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto prescribed = sys.addField(FieldSpec{.name = "mesh_displacement",
                                                   .space = vector_space,
                                                   .components = 2,
                                                   .source_kind = FieldSourceKind::PrescribedData});
    ASSERT_EQ(sys.fieldRecord(prescribed).source_kind, FieldSourceKind::PrescribedData);

    EXPECT_THROW(
        (void)resolveMeshDisplacementBinding(
            sys,
            MeshDisplacementBindingOptions{
                .enabled = true,
                .dimension = 2,
                .field_name = "mesh_displacement",
                .space = vector_space,
                .auto_register_field = false,
                .bind_as_mesh_displacement = true,
            }),
        std::invalid_argument);
}

TEST(FESystem, ALEBindingRejectsMismatchedBoundAndNamedDisplacementFields)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto bound =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space, /*components=*/2);
    const auto other =
        sys.addField(FieldSpec{.name = "other_mesh_displacement",
                               .space = vector_space,
                               .components = 2});
    ASSERT_NE(bound, other);
    ASSERT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement), bound);

    EXPECT_THROW(
        (void)resolveALEBinding(
            sys,
            ALEBindingOptions{
                .enabled = true,
                .dimension = 2,
                .mesh_velocity_field_name = "mesh_velocity",
                .mesh_displacement_field_name = "other_mesh_displacement",
                .mesh_velocity_space = vector_space,
                .mesh_displacement_space = vector_space,
            }),
        std::invalid_argument);
}

TEST(FESystem, PrescribedVertexFieldSyncsHighOrderMeshPointData)
{
    auto mesh = build_single_biquadratic_quad_mesh();
    const auto handle = svmp::MeshFields::attach_field(
        mesh->local_mesh(),
        svmp::EntityKind::Vertex,
        "ManufacturedSource",
        svmp::FieldScalarType::Float64,
        2);
    auto* values = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handle);
    ASSERT_NE(values, nullptr);
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        values[2u * vertex] = static_cast<svmp::real_t>(1.0 + vertex);
        values[2u * vertex + 1u] = static_cast<svmp::real_t>(10.0 + vertex);
    }

    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/2);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto source = sys.addField(FieldSpec{
        .name = "ManufacturedSource",
        .space = vector_space,
        .components = 2,
        .source_kind = FieldSourceKind::PrescribedData});
    ASSERT_NO_THROW(sys.setup());

    EXPECT_EQ(sys.syncPrescribedVertexFieldsFromMeshFields(), 18u);

    const auto coefficients = sys.prescribedFieldCoefficients(source);
    const auto cell_dofs = sys.fieldDofHandler(source).getCellDofs(0);
    ASSERT_EQ(cell_dofs.size(), 18u);
    auto [cell_vertices, n_cell_vertices] = mesh->local_mesh().cell_vertices_span(0);
    ASSERT_NE(cell_vertices, nullptr);
    ASSERT_EQ(n_cell_vertices, 9u);

    for (std::size_t local_node = 0; local_node < n_cell_vertices; ++local_node) {
        const auto vertex = static_cast<std::size_t>(cell_vertices[local_node]);
        const auto dof_x = static_cast<std::size_t>(cell_dofs[local_node]);
        const auto dof_y = static_cast<std::size_t>(cell_dofs[n_cell_vertices + local_node]);
        EXPECT_DOUBLE_EQ(coefficients[dof_x], 1.0 + static_cast<double>(vertex));
        EXPECT_DOUBLE_EQ(coefficients[dof_y], 10.0 + static_cast<double>(vertex));
    }
}

TEST(FESystem, MeshVertexProjectionUsesFaceBacked2DEdgeDofs)
{
    auto mesh = build_two_biquadratic_quad_mesh_with_reordered_edge_storage();
    ASSERT_EQ(mesh->local_mesh().codim1_storage_mode(), svmp::MeshCodim1StorageMode::Full);
    ASSERT_EQ(mesh->local_mesh().n_faces(), mesh->local_mesh().n_edges());
    ASSERT_GT(mesh->local_mesh().n_faces(), 0u);

    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/2);

    FESystem sys(mesh);
    const auto source = sys.addField(FieldSpec{
        .name = "ProjectedScalar",
        .space = scalar_space,
        .components = 1,
        .source_kind = FieldSourceKind::Unknown});
    ASSERT_NO_THROW(sys.setup());

    std::vector<Real> mesh_values(mesh->n_vertices(), Real{0});
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        mesh_values[vertex] = Real{10} + Real{0.25} * static_cast<Real>(vertex);
    }

    std::vector<Real> coefficients(
        static_cast<std::size_t>(sys.fieldDofHandler(source).getNumDofs()),
        Real{0});
    std::vector<std::uint8_t> assigned(coefficients.size(), 0u);

    const auto projection = sys.projectMeshVertexValuesToFieldCoefficients(
        source,
        std::span<const Real>(mesh_values.data(), mesh_values.size()),
        /*mesh_components=*/1,
        std::span<Real>(coefficients.data(), coefficients.size()),
        std::span<std::uint8_t>(assigned.data(), assigned.size()),
        "FESystem 2D face-backed edge projection test");

    EXPECT_EQ(projection.unassigned_dofs, 0u);
    EXPECT_EQ(std::count(assigned.begin(), assigned.end(), std::uint8_t{1}),
              static_cast<std::ptrdiff_t>(coefficients.size()));

    for (GlobalIndex cell = 0; cell < static_cast<GlobalIndex>(mesh->n_cells()); ++cell) {
        auto [cell_vertices, n_cell_vertices] =
            mesh->local_mesh().cell_vertices_span(static_cast<svmp::index_t>(cell));
        ASSERT_NE(cell_vertices, nullptr);
        const auto cell_dofs = sys.fieldDofHandler(source).getCellDofs(cell);
        ASSERT_EQ(cell_dofs.size(), n_cell_vertices);
        for (std::size_t local_node = 0; local_node < n_cell_vertices; ++local_node) {
            const auto vertex = static_cast<std::size_t>(cell_vertices[local_node]);
            const auto dof = static_cast<std::size_t>(cell_dofs[local_node]);
            EXPECT_DOUBLE_EQ(coefficients[dof], mesh_values[vertex])
                << "cell=" << cell << " local_node=" << local_node
                << " vertex=" << vertex << " dof=" << dof;
        }
    }
}

TEST(FESystem, MeshVertexProjectionInterpolatesP2EdgeDofsOnLinearTetraMesh)
{
    auto mesh = build_single_tetra_mesh();
    ASSERT_EQ(mesh->local_mesh().n_vertices(), 4u);
    ASSERT_EQ(mesh->local_mesh().n_edges(), 6u);

    auto scalar_space = std::make_shared<H1Space>(ElementType::Tetra4, /*order=*/2);

    FESystem sys(mesh);
    const auto source = sys.addField(FieldSpec{
        .name = "ProjectedLevelSet",
        .space = scalar_space,
        .components = 1,
        .source_kind = FieldSourceKind::Unknown});
    ASSERT_NO_THROW(sys.setup());

    std::vector<Real> mesh_values(mesh->n_vertices(), Real{0});
    const auto& coords = mesh->X_ref();
    const int dim = mesh->dim();
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        const Real x =
            static_cast<Real>(coords[vertex * static_cast<std::size_t>(dim)]);
        const Real y =
            static_cast<Real>(coords[vertex * static_cast<std::size_t>(dim) + 1u]);
        const Real z =
            static_cast<Real>(coords[vertex * static_cast<std::size_t>(dim) + 2u]);
        mesh_values[vertex] = Real{2} + Real{3} * x - y + Real{0.5} * z;
    }

    std::vector<Real> coefficients(
        static_cast<std::size_t>(sys.fieldDofHandler(source).getNumDofs()),
        Real{0});
    std::vector<std::uint8_t> assigned(coefficients.size(), 0u);

    const auto projection = sys.projectMeshVertexValuesToFieldCoefficients(
        source,
        std::span<const Real>(mesh_values.data(), mesh_values.size()),
        /*mesh_components=*/1,
        std::span<Real>(coefficients.data(), coefficients.size()),
        std::span<std::uint8_t>(assigned.data(), assigned.size()),
        "FESystem linear-tetra P2 edge projection test");

    EXPECT_EQ(projection.unassigned_dofs, 0u);
    EXPECT_EQ(projection.values_written, coefficients.size());
    EXPECT_EQ(std::count(assigned.begin(), assigned.end(), std::uint8_t{1}),
              static_cast<std::ptrdiff_t>(coefficients.size()));

    const auto* entity_map = sys.fieldDofHandler(source).getEntityDofMap();
    ASSERT_NE(entity_map, nullptr);

    for (GlobalIndex vertex = 0;
         vertex < static_cast<GlobalIndex>(mesh->n_vertices());
         ++vertex) {
        const auto vertex_dofs = entity_map->getVertexDofs(vertex);
        ASSERT_EQ(vertex_dofs.size(), 1u);
        const auto dof = static_cast<std::size_t>(vertex_dofs[0]);
        EXPECT_DOUBLE_EQ(coefficients[dof],
                         mesh_values[static_cast<std::size_t>(vertex)]);
    }

    for (GlobalIndex edge = 0;
         edge < static_cast<GlobalIndex>(mesh->local_mesh().n_edges());
         ++edge) {
        const auto edge_dofs = entity_map->getEdgeDofs(edge);
        ASSERT_EQ(edge_dofs.size(), 1u);
        const auto endpoints = mesh->local_mesh().edge_vertices(edge);
        const auto expected =
            Real{0.5} *
            (mesh_values[static_cast<std::size_t>(endpoints[0])] +
             mesh_values[static_cast<std::size_t>(endpoints[1])]);
        const auto dof = static_cast<std::size_t>(edge_dofs[0]);
        EXPECT_DOUBLE_EQ(coefficients[dof], expected)
            << "edge=" << edge << " dof=" << dof;
    }
}

// A P1 field has no edge or cell-interior DOFs, so its mesh-vertex binding
// skips the edge and cell-interior geometry walk; a P2 field of the same
// system still binds its edge DOFs.  Projections in either order give the
// same coefficients.
TEST(FESystem, MeshVertexProjectionOfP1AndP2FieldsOnOneSystem)
{
    auto mesh = build_single_tetra_mesh();
    ASSERT_EQ(mesh->local_mesh().n_edges(), 6u);

    auto p1_space = std::make_shared<H1Space>(ElementType::Tetra4, /*order=*/1);
    auto p2_space = std::make_shared<H1Space>(ElementType::Tetra4, /*order=*/2);

    FESystem sys(mesh);
    const auto p1 = sys.addField(FieldSpec{
        .name = "LinearScalar",
        .space = p1_space,
        .components = 1,
        .source_kind = FieldSourceKind::Unknown});
    const auto p2 = sys.addField(FieldSpec{
        .name = "QuadraticScalar",
        .space = p2_space,
        .components = 1,
        .source_kind = FieldSourceKind::Unknown});
    ASSERT_NO_THROW(sys.setup());

    std::vector<Real> mesh_values(mesh->n_vertices(), Real{0});
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        mesh_values[vertex] = Real{1.5} + Real{0.75} * static_cast<Real>(vertex);
    }
    const auto project = [&](svmp::FE::FieldId field) {
        std::vector<Real> coefficients(
            static_cast<std::size_t>(sys.fieldDofHandler(field).getNumDofs()),
            Real{-1});
        std::vector<std::uint8_t> assigned(coefficients.size(), 0u);
        const auto projection = sys.projectMeshVertexValuesToFieldCoefficients(
            field,
            std::span<const Real>(mesh_values.data(), mesh_values.size()),
            /*mesh_components=*/1,
            std::span<Real>(coefficients.data(), coefficients.size()),
            std::span<std::uint8_t>(assigned.data(), assigned.size()),
            "FESystem P1/P2 projection test");
        EXPECT_EQ(projection.unassigned_dofs, 0u);
        EXPECT_EQ(projection.values_written, coefficients.size());
        EXPECT_EQ(std::count(assigned.begin(), assigned.end(), std::uint8_t{1}),
                  static_cast<std::ptrdiff_t>(coefficients.size()));
        return coefficients;
    };

    const auto p1_first = project(p1);
    const auto p2_coefficients = project(p2);
    const auto p1_again = project(p1);
    EXPECT_EQ(p1_first, p1_again);

    const auto* p1_map = sys.fieldDofHandler(p1).getEntityDofMap();
    const auto* p2_map = sys.fieldDofHandler(p2).getEntityDofMap();
    ASSERT_NE(p1_map, nullptr);
    ASSERT_NE(p2_map, nullptr);
    ASSERT_EQ(p1_first.size(), mesh->n_vertices());
    for (GlobalIndex vertex = 0;
         vertex < static_cast<GlobalIndex>(mesh->n_vertices());
         ++vertex) {
        const auto value = mesh_values[static_cast<std::size_t>(vertex)];
        EXPECT_EQ(p1_first[static_cast<std::size_t>(p1_map->getVertexDofs(vertex)[0])],
                  value);
        EXPECT_EQ(p2_coefficients[static_cast<std::size_t>(p2_map->getVertexDofs(vertex)[0])],
                  value);
    }
    for (GlobalIndex edge = 0;
         edge < static_cast<GlobalIndex>(mesh->local_mesh().n_edges());
         ++edge) {
        EXPECT_TRUE(p1_map->getEdgeDofs(edge).empty());
        const auto edge_dofs = p2_map->getEdgeDofs(edge);
        ASSERT_EQ(edge_dofs.size(), 1u);
        const auto endpoints = mesh->local_mesh().edge_vertices(edge);
        const auto expected =
            Real{0.5} *
            (mesh_values[static_cast<std::size_t>(endpoints[0])] +
             mesh_values[static_cast<std::size_t>(endpoints[1])]);
        EXPECT_DOUBLE_EQ(p2_coefficients[static_cast<std::size_t>(edge_dofs[0])],
                         expected)
            << "edge=" << edge;
    }
}

TEST(FESystem, PrescribedVertexFieldSyncsCubicMeshPointData)
{
    auto mesh = build_single_cubic_quad_mesh();
    const auto handle = svmp::MeshFields::attach_field(
        mesh->local_mesh(),
        svmp::EntityKind::Vertex,
        "CubicManufacturedSource",
        svmp::FieldScalarType::Float64,
        2);
    auto* values = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handle);
    ASSERT_NE(values, nullptr);
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        values[2u * vertex] = static_cast<svmp::real_t>(100.0 + vertex);
        values[2u * vertex + 1u] = static_cast<svmp::real_t>(200.0 + 3.0 * vertex);
    }

    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/3);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto source = sys.addField(FieldSpec{
        .name = "CubicManufacturedSource",
        .space = vector_space,
        .components = 2,
        .source_kind = FieldSourceKind::PrescribedData});
    ASSERT_NO_THROW(sys.setup());

    EXPECT_EQ(sys.syncPrescribedVertexFieldsFromMeshFields(), 32u);

    std::vector<double> vertex_values(mesh->n_vertices() * 2u, -1.0);
    EXPECT_TRUE(sys.evaluateFieldAtVertices(
        source,
        SystemStateView{},
        static_cast<GlobalIndex>(mesh->n_vertices()),
        std::span<double>(vertex_values.data(), vertex_values.size())));

    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        EXPECT_DOUBLE_EQ(vertex_values[2u * vertex], 100.0 + vertex);
        EXPECT_DOUBLE_EQ(vertex_values[2u * vertex + 1u], 200.0 + 3.0 * vertex);
    }
}

TEST(FESystem, PrescribedVertexFieldRejectsFieldOrderBeyondMeshPointData)
{
    auto mesh = build_single_biquadratic_quad_mesh();
    const auto handle = svmp::MeshFields::attach_field(
        mesh->local_mesh(),
        svmp::EntityKind::Vertex,
        "CubicSource",
        svmp::FieldScalarType::Float64,
        1);
    auto* values = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handle);
    ASSERT_NE(values, nullptr);
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        values[vertex] = static_cast<svmp::real_t>(1.0 + vertex);
    }

    auto cubic_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/3);

    FESystem sys(mesh);
    (void)sys.addField(FieldSpec{
        .name = "CubicSource",
        .space = cubic_space,
        .components = 1,
        .source_kind = FieldSourceKind::PrescribedData});
    ASSERT_NO_THROW(sys.setup());

    EXPECT_THROW((void)sys.syncPrescribedVertexFieldsFromMeshFields(),
                 std::exception);
}

TEST(FESystem, MeshVertexProjectionInterpolatesHierarchicalBasis)
{
    auto mesh = build_single_biquadratic_quad_mesh();
    auto hierarchical_space =
        std::make_shared<H1Space>(ElementType::Quad4,
                                  /*order=*/2,
                                  BasisType::Hierarchical);

    FESystem sys(mesh);
    const auto source = sys.addField(FieldSpec{
        .name = "HierarchicalSource",
        .space = hierarchical_space,
        .components = 1,
        .source_kind = FieldSourceKind::PrescribedData});
    ASSERT_NO_THROW(sys.setup());

    std::vector<Real> mesh_values(mesh->n_vertices(), Real{0});
    const auto& coords = mesh->X_ref();
    const int dim = mesh->dim();
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        const Real x =
            static_cast<Real>(coords[vertex * static_cast<std::size_t>(dim)]);
        const Real y =
            static_cast<Real>(coords[vertex * static_cast<std::size_t>(dim) + 1u]);
        mesh_values[vertex] = Real{2} + Real{3} * x - y + Real{0.5} * x * y;
    }
    std::vector<Real> coefficients(
        static_cast<std::size_t>(sys.fieldDofHandler(source).getNumDofs()),
        Real{0});
    std::vector<std::uint8_t> assigned(coefficients.size(), 0u);

    const auto projection = sys.projectMeshVertexValuesToFieldCoefficients(
        source,
        std::span<const Real>(mesh_values.data(), mesh_values.size()),
        /*mesh_components=*/1,
        std::span<Real>(coefficients.data(), coefficients.size()),
        std::span<std::uint8_t>(assigned.data(), assigned.size()),
        "FESystem hierarchical projection test");

    EXPECT_EQ(projection.unassigned_dofs, 0u);
    EXPECT_EQ(projection.values_written, coefficients.size());
    EXPECT_EQ(std::count(assigned.begin(), assigned.end(), std::uint8_t{1}),
              static_cast<std::ptrdiff_t>(coefficients.size()));

    const auto cell_dofs = sys.fieldDofHandler(source).getCellDofs(0);
    ASSERT_EQ(cell_dofs.size(), coefficients.size());
    std::vector<Real> local_coefficients(cell_dofs.size(), Real{0});
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        ASSERT_GE(cell_dofs[i], 0);
        local_coefficients[i] =
            coefficients[static_cast<std::size_t>(cell_dofs[i])];
    }

    auto [cell_vertices, n_cell_vertices] =
        mesh->local_mesh().cell_vertices_span(0);
    ASSERT_NE(cell_vertices, nullptr);
    ASSERT_EQ(n_cell_vertices, cell_dofs.size());
    const auto reference_nodes =
        svmp::FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            ElementType::Quad4,
            /*order=*/2);
    ASSERT_EQ(reference_nodes.size(), cell_dofs.size());
    for (std::size_t i = 0; i < reference_nodes.size(); ++i) {
        const auto vertex = static_cast<std::size_t>(cell_vertices[i]);
        const auto value =
            hierarchical_space->evaluate_scalar(
                reference_nodes[i], local_coefficients);
        EXPECT_NEAR(value, mesh_values[vertex], 1.0e-10);
    }
}

TEST(FESystem, HierarchicalVertexOutputUsesPointEvaluationFallback)
{
    auto mesh = build_single_biquadratic_quad_mesh();
    auto hierarchical_space =
        std::make_shared<H1Space>(ElementType::Quad4,
                                  /*order=*/2,
                                  BasisType::Hierarchical);

    FESystem sys(mesh);
    const auto field = sys.addField(FieldSpec{
        .name = "HierarchicalState",
        .space = hierarchical_space,
        .components = 1});
    ASSERT_NO_THROW(sys.setup());

    std::vector<Real> state(
        static_cast<std::size_t>(sys.dofHandler().getNumDofs()), Real{0});
    SystemStateView view;
    view.u = std::span<const Real>(state.data(), state.size());

    std::vector<double> fast_values(mesh->n_vertices(), -1.0);
    EXPECT_FALSE(sys.evaluateFieldAtVertices(
        field,
        view,
        static_cast<GlobalIndex>(mesh->n_vertices()),
        std::span<double>(fast_values.data(), fast_values.size())));

    const auto& coords = mesh->X_ref();
    const int dim = mesh->dim();
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
        std::array<Real, 3> point{{Real{0}, Real{0}, Real{0}}};
        for (int d = 0; d < dim; ++d) {
            point[static_cast<std::size_t>(d)] =
                static_cast<Real>(
                    coords[vertex * static_cast<std::size_t>(dim) +
                           static_cast<std::size_t>(d)]);
        }
        const auto value = sys.evaluateFieldAtPoint(field, view, point);
        ASSERT_TRUE(value.has_value());
        EXPECT_NEAR((*value)[0], 0.0, 1.0e-12);
    }
}

TEST(FESystem, StandardMeshMotionFieldsSyncFromMeshStorageToFEState)
{
    auto mesh = build_single_quad_mesh();
    const auto handles = svmp::motion::attach_motion_fields(*mesh, 2);

    auto fill_field = [&](svmp::FieldHandle h, Real x_base, Real y_base) {
        auto* data = svmp::MeshFields::field_data_as<svmp::real_t>(mesh->local_mesh(), h);
        ASSERT_NE(data, nullptr);
        const auto ncomp = svmp::MeshFields::field_components(mesh->local_mesh(), h);
        ASSERT_EQ(ncomp, 2u);
        for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
            data[v * ncomp + 0] = x_base + static_cast<Real>(v);
            data[v * ncomp + 1] = y_base - static_cast<Real>(v);
        }
    };

    fill_field(handles.displacement, 10.0, 20.0);
    fill_field(handles.velocity, 30.0, 40.0);
    fill_field(handles.acceleration, 50.0, 60.0);
    fill_field(handles.previous_coordinates, 70.0, 80.0);
    fill_field(handles.previous_displacement, 90.0, 100.0);
    fill_field(handles.previous_velocity, 110.0, 120.0);

    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto displacement = sys.addField(
        FieldSpec{.name = "mesh_displacement", .space = vector_space, .components = 2});
    const auto velocity = sys.addField(
        FieldSpec{.name = "mesh_velocity", .space = vector_space, .components = 2});
    const auto acceleration = sys.addField(
        FieldSpec{.name = "mesh_acceleration", .space = vector_space, .components = 2});
    const auto previous_coordinates = sys.addField(
        FieldSpec{.name = "previous_coordinates", .space = vector_space, .components = 2});
    const auto previous_displacement = sys.addField(
        FieldSpec{.name = "previous_mesh_displacement", .space = vector_space, .components = 2});
    const auto previous_velocity = sys.addField(
        FieldSpec{.name = "previous_mesh_velocity", .space = vector_space, .components = 2});

    sys.bindMeshMotionField(MeshMotionFieldRole::Displacement, displacement);
    sys.bindMeshMotionField(MeshMotionFieldRole::Velocity, velocity);
    sys.bindMeshMotionField(MeshMotionFieldRole::Acceleration, acceleration);
    sys.bindMeshMotionField(MeshMotionFieldRole::PreviousCoordinates, previous_coordinates);
    sys.bindMeshMotionField(MeshMotionFieldRole::PreviousDisplacement, previous_displacement);
    sys.bindMeshMotionField(MeshMotionFieldRole::PreviousVelocity, previous_velocity);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement), displacement);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Velocity), velocity);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Acceleration), acceleration);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::PreviousCoordinates), previous_coordinates);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::PreviousDisplacement), previous_displacement);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::PreviousVelocity), previous_velocity);

    sys.addOperator("mass");
    sys.addCellKernel("mass", displacement, std::make_shared<MassKernel>(1.0));
    sys.setup();

    std::vector<Real> state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
    const std::size_t written = sys.syncBoundMeshMotionFieldsToState(state);
    EXPECT_EQ(written, 6u * mesh->n_vertices() * 2u);

    auto expect_vertex_values = [&](svmp::FE::FieldId field,
                                    Real x_base,
                                    Real y_base) {
        std::vector<double> values(mesh->n_vertices() * 2u, 0.0);
        SystemStateView view;
        view.u = state;
        ASSERT_TRUE(sys.evaluateFieldAtVertices(field,
                                                view,
                                                static_cast<GlobalIndex>(mesh->n_vertices()),
                                                values));
        for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
            EXPECT_NEAR(values[v * 2u + 0], x_base + static_cast<Real>(v), 1e-12);
            EXPECT_NEAR(values[v * 2u + 1], y_base - static_cast<Real>(v), 1e-12);
        }
    };

    expect_vertex_values(displacement, 10.0, 20.0);
    expect_vertex_values(velocity, 30.0, 40.0);
    expect_vertex_values(acceleration, 50.0, 60.0);
    expect_vertex_values(previous_coordinates, 70.0, 80.0);
    expect_vertex_values(previous_displacement, 90.0, 100.0);
    expect_vertex_values(previous_velocity, 110.0, 120.0);
}

TEST(FESystem, MeshDisplacementUnknownUpdatesCurrentCoordinatesWithRollbackAndCommit)
{
    auto mesh = build_single_quad_mesh();
    const auto handles = svmp::motion::attach_motion_fields(*mesh, 2);
    auto* disp = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handles.displacement);
    ASSERT_NE(disp, nullptr);
    const auto ncomp = svmp::MeshFields::field_components(
        mesh->local_mesh(), handles.displacement);
    ASSERT_EQ(ncomp, 2u);
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        disp[v * ncomp + 0] = 0.1 + 0.01 * static_cast<Real>(v);
        disp[v * ncomp + 1] = -0.2 + 0.02 * static_cast<Real>(v);
    }

    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);
    ASSERT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement), displacement);
    sys.addOperator("mass");
    sys.addCellKernel("mass", displacement, std::make_shared<MassKernel>(1.0));
    sys.setup();

    std::vector<Real> state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
    ASSERT_EQ(sys.syncBoundMeshMotionFieldsToState(state), mesh->n_vertices() * 2u);

    SystemStateView view;
    view.u = state;
    const auto result = sys.updateCurrentCoordinatesFromMeshDisplacement(view);
    EXPECT_TRUE(sys.meshCoordinateTransactionActive());
    EXPECT_EQ(result.vertices_updated, mesh->n_vertices());
    EXPECT_EQ(result.components_updated, mesh->n_vertices() * 2u);
    EXPECT_EQ(result.stage, MeshCoordinateUpdateStage::TrialNonlinearIterate);
    ASSERT_TRUE(mesh->has_current_coords());

    const auto& X_ref = mesh->local_mesh().X_ref();
    const auto& X_cur = mesh->local_mesh().X_cur();
    ASSERT_EQ(X_cur.size(), X_ref.size());
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        EXPECT_NEAR(X_cur[v * 2u + 0], X_ref[v * 2u + 0] + disp[v * ncomp + 0], 1e-12);
        EXPECT_NEAR(X_cur[v * 2u + 1], X_ref[v * 2u + 1] + disp[v * ncomp + 1], 1e-12);
    }

    sys.rollbackMeshCoordinateTransaction();
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
    EXPECT_FALSE(mesh->has_current_coords());

    MeshCoordinateUpdateOptions options;
    options.stage = MeshCoordinateUpdateStage::AcceptedTimeStep;
    options.mode = MeshCoordinateUpdateMode::AbsoluteFromReference;
    (void)sys.updateCurrentCoordinatesFromMeshDisplacement(view, options);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
    ASSERT_TRUE(mesh->has_current_coords());
    sys.commitMeshCoordinateTransaction();
    sys.rollbackMeshCoordinateTransaction();
    EXPECT_TRUE(mesh->has_current_coords());
}

TEST(FESystem, MeshMotionFieldBindingRejectsMissingScalarAndDimensionMismatchedFields)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_3d_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/3);

    FESystem sys(mesh);
    const auto scalar = sys.addField(
        FieldSpec{.name = "temperature", .space = scalar_space, .components = 1});
    const auto wrong_dim = sys.addField(
        FieldSpec{.name = "mesh_displacement_3d", .space = vector_3d_space, .components = 3});

    EXPECT_THROW(sys.bindMeshMotionField("displacement", "missing_field"),
                 svmp::FE::InvalidArgumentException);
    EXPECT_THROW(sys.bindMeshMotionField(MeshMotionFieldRole::Displacement, scalar),
                 svmp::FE::InvalidArgumentException);
    EXPECT_THROW(sys.bindMeshMotionField(MeshMotionFieldRole::Displacement, wrong_dim),
                 svmp::FE::InvalidArgumentException);
}

TEST(FESystem, SetupDistributesDofsFromMesh)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));

    sys.setup();

    EXPECT_TRUE(sys.isSetup());
    EXPECT_EQ(sys.dofHandler().getNumDofs(), 4);
    EXPECT_EQ(sys.fieldMap().numFields(), 1u);
    EXPECT_EQ(sys.sparsity("mass").numRows(), 4);
}

TEST(FESystem, LayoutRevisionDomainsTrackDefinitionAndSetup)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    const auto initial = sys.feLayoutRevisionState();
    const auto initial_system_revision = sys.systemLayoutRevision();

    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    EXPECT_GT(sys.spaceRevision(), initial.space);
    EXPECT_GT(sys.blockLayoutRevision(), initial.block_layout);
    EXPECT_EQ(sys.dofLayoutRevision(), initial.dof_layout);

    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));

    const auto before_setup = sys.feLayoutRevisionState();
    sys.setup();
    EXPECT_GT(sys.dofLayoutRevision(), before_setup.dof_layout);
    EXPECT_GT(sys.blockLayoutRevision(), before_setup.block_layout);
    EXPECT_GT(sys.constraintLayoutRevision(), before_setup.constraint_layout);
    EXPECT_NE(sys.systemLayoutRevision(), initial_system_revision);

    const auto after_setup = sys.feLayoutRevisionState();
    sys.addConstraint(std::make_unique<TwoMasterConstraint>(0, 1, 2));
    EXPECT_GT(sys.constraintLayoutRevision(), after_setup.constraint_layout);
    EXPECT_EQ(sys.dofLayoutRevision(), after_setup.dof_layout);
    EXPECT_EQ(sys.spaceRevision(), after_setup.space);
}

TEST(FESystem, ConstraintRefreshTracksDeclaredGeometryDependencies)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));

    auto updates = std::make_shared<int>(0);
    sys.addConstraint(std::make_unique<GeometryValueConstraint>(updates));
    sys.setup();

    EXPECT_FALSE(sys.constraintStateStaleForCurrentRevisions());
    auto no_change = sys.refreshConstraintStateForCurrentRevisions();
    EXPECT_FALSE(no_change.dependency_changed);
    EXPECT_EQ(*updates, 0);

    auto cur = mesh->local_mesh().X_ref();
    cur[0] += 0.25;
    mesh->local_mesh().set_current_coords(cur);

    EXPECT_TRUE(sys.constraintStateStaleForCurrentRevisions());
    auto refreshed = sys.refreshConstraintStateForCurrentRevisions(/*time=*/0.0, /*dt=*/0.0);
    EXPECT_TRUE(refreshed.dependency_changed);
    EXPECT_TRUE(refreshed.value_update);
    EXPECT_FALSE(refreshed.structural_rebuild);
    EXPECT_EQ(*updates, 1);

    auto c = sys.constraints().getConstraint(0);
    ASSERT_TRUE(c.has_value());
    EXPECT_DOUBLE_EQ(c->inhomogeneity, 2.0);
    EXPECT_FALSE(sys.constraintStateStaleForCurrentRevisions());
}

TEST(FESystem, UpdateConstraintsRefreshesDeclaredRevisionDependencies)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));

    auto updates = std::make_shared<int>(0);
    sys.addConstraint(std::make_unique<GeometryValueConstraint>(updates));
    sys.setup();

    auto cur = mesh->local_mesh().X_ref();
    cur[0] += 0.25;
    mesh->local_mesh().set_current_coords(cur);

    ASSERT_TRUE(sys.constraintStateStaleForCurrentRevisions());
    sys.updateConstraints(/*time=*/0.0, /*dt=*/0.0);

    EXPECT_EQ(*updates, 1);
    auto c = sys.constraints().getConstraint(0);
    ASSERT_TRUE(c.has_value());
    EXPECT_DOUBLE_EQ(c->inhomogeneity, 2.0);
    EXPECT_FALSE(sys.constraintStateStaleForCurrentRevisions());
}

TEST(FESystem, AssembleAccumulatesMultipleCellTerms)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    // Build reference mass matrix using StandardAssembler directly
    svmp::FE::dofs::DofHandler dh;
    dh.distributeDofs(*mesh, *space);
    dh.finalize();

    DenseMatrixView reference(dh.getNumDofs());
    StandardAssembler assembler;
    assembler.setDofHandler(dh);
    assembler.initialize();

    MassKernel mass_kernel(1.0);
    assembler.assembleMatrix(svmp::FE::assembly::MeshAccess(*mesh),
                             *space, *space, mass_kernel, reference);
    assembler.finalize(&reference, nullptr);

    // Systems mass operator with two identical terms -> 2x reference
    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.setup();

    DenseMatrixView mass(sys.dofHandler().getNumDofs());
    SystemStateView state;
    auto result = sys.assembleMass(state, mass);
    EXPECT_TRUE(result.success);

    for (GlobalIndex i = 0; i < mass.numRows(); ++i) {
        for (GlobalIndex j = 0; j < mass.numCols(); ++j) {
            EXPECT_NEAR(mass.getMatrixEntry(i, j), 2.0 * reference.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(FESystem, AssembleVectorUsesSolutionInjectionWhenRequested)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("residual");
    sys.addCellKernel("residual", u, std::make_shared<SolutionProbeKernel>());
    sys.setup();

    DenseVectorView rhs(sys.dofHandler().getNumDofs());
    std::vector<Real> uvec(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 1.0);
    SystemStateView state;
    state.u = uvec;

    auto result = sys.assembleResidual(state, rhs);
    EXPECT_TRUE(result.success);
    for (GlobalIndex i = 0; i < rhs.numRows(); ++i) {
        EXPECT_DOUBLE_EQ(rhs.getVectorEntry(i), 1.0);
    }
}

TEST(FESystem, DefinitionAfterSetupInvalidatesAndRequiresReseup)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.setup();

    EXPECT_TRUE(sys.isSetup());

    DenseMatrixView mass(sys.dofHandler().getNumDofs());
    SystemStateView state;
    EXPECT_TRUE(sys.assembleMass(state, mass).success);

    sys.addOperator("dummy");
    EXPECT_FALSE(sys.isSetup());
    EXPECT_THROW((void)sys.assembleMass(state, mass), svmp::FE::systems::InvalidStateException);

    sys.setup();
    EXPECT_TRUE(sys.isSetup());

    sys.addField(FieldSpec{.name = "v", .space = space, .components = 1});
    EXPECT_FALSE(sys.isSetup());

    sys.setup();
    EXPECT_TRUE(sys.isSetup());
    EXPECT_EQ(sys.fieldMap().numFields(), 2u);
    ASSERT_NE(sys.blockMap(), nullptr);
    EXPECT_EQ(sys.blockMap()->numBlocks(), 2u);
    EXPECT_EQ(sys.dofHandler().getNumDofs(), 8);
}

TEST(FESystem, AssembleVectorOnlyInteriorFaceTerm)
{
    auto mesh = build_two_quad_mesh();
    auto space = std::make_shared<L2Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("dg_residual");
    sys.addInteriorFaceKernel("dg_residual", u, std::make_shared<DGInteriorFaceProbeKernel>());
    sys.setup();

    DenseVectorView rhs(sys.dofHandler().getNumDofs());
    SystemStateView state;

    AssemblyRequest req;
    req.op = "dg_residual";
    req.want_vector = true;

    auto result = sys.assemble(req, state, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.interior_faces_assembled, 1);

    // Identify the minus/plus cells for the only interior face.
    const auto& base = mesh->local_mesh();
    const auto& f2c = base.face2cell();
    svmp::index_t cell_minus = svmp::INVALID_INDEX;
    svmp::index_t cell_plus = svmp::INVALID_INDEX;
    for (svmp::index_t f = 0; f < static_cast<svmp::index_t>(f2c.size()); ++f) {
        const auto& fc = f2c[static_cast<std::size_t>(f)];
        if (fc[0] != svmp::INVALID_INDEX && fc[1] != svmp::INVALID_INDEX) {
            cell_minus = fc[0];
            cell_plus = fc[1];
            break;
        }
    }
    ASSERT_NE(cell_minus, svmp::INVALID_INDEX);
    ASSERT_NE(cell_plus, svmp::INVALID_INDEX);

    const auto minus_dofs = sys.dofHandler().getDofMap().getCellDofs(static_cast<GlobalIndex>(cell_minus));
    const auto plus_dofs = sys.dofHandler().getDofMap().getCellDofs(static_cast<GlobalIndex>(cell_plus));

    for (auto dof : minus_dofs) {
        EXPECT_NEAR(rhs.getVectorEntry(dof), 1.0, 1e-12);
    }
    for (auto dof : plus_dofs) {
        EXPECT_NEAR(rhs.getVectorEntry(dof), 2.0, 1e-12);
    }
}

TEST(FESystem, ConstraintSparsityAugmentationAddsMasterCouplings)
{
    auto mesh = build_two_segment_line_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Line2, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));

    // Setup once to discover the shared DOF between the two cells.
    sys.setup();
    auto dofs0 = sys.dofHandler().getDofMap().getCellDofs(/*cell_id=*/0);
    auto dofs1 = sys.dofHandler().getDofMap().getCellDofs(/*cell_id=*/1);
    ASSERT_EQ(dofs0.size(), 2u);
    ASSERT_EQ(dofs1.size(), 2u);

    GlobalIndex shared = -1;
    for (auto a : dofs0) {
        for (auto b : dofs1) {
            if (a == b) {
                shared = a;
                break;
            }
        }
    }
    ASSERT_GE(shared, 0);

    const GlobalIndex end0 = (dofs0[0] == shared) ? dofs0[1] : dofs0[0];
    const GlobalIndex end1 = (dofs1[0] == shared) ? dofs1[1] : dofs1[0];

    sys.addConstraint(std::make_unique<TwoMasterConstraint>(shared, end0, end1));

    svmp::FE::systems::SetupOptions opts_no_aug;
    opts_no_aug.use_constraints_in_assembly = false;
    sys.setup(opts_no_aug);
    const bool has_without = sys.sparsity("mass").hasEntry(end0, end1);
    EXPECT_FALSE(has_without);

    svmp::FE::systems::SetupOptions opts_aug;
    opts_aug.use_constraints_in_assembly = true;
    sys.setup(opts_aug);
    const bool has_with = sys.sparsity("mass").hasEntry(end0, end1);
    EXPECT_TRUE(has_with);
}

TEST(FESystem, LaggedAndPreviousValuesAreShadowFieldsRefreshedByTheGeneratedState)
{
    namespace ts = svmp::FE::timestepping;
    using svmp::FE::systems::Refresh;
    using svmp::FE::systems::ShadowField;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    FieldBinding fields(sys, "Owner::registerOn");
    const auto U = fields.unknownSymbols(FieldSpec{.name = "u", .space = vector_space, .components = 2},
                                         "velocity", "u", "v");
    const auto W = fields.unknownSymbols(FieldSpec{.name = "w", .space = scalar_space}, "scalar", "w", "z");
    const auto u_ref = fields.lagged(U, Refresh::GeneratedState);
    const auto w_n = fields.previous(W, 1);

    // Each is the DiscreteField of a prescribed shadow on the source's space.
    const auto shadows = svmp::FE::systems::shadowFields(sys);
    ASSERT_EQ(shadows.size(), 2u);
    EXPECT_EQ(shadows[0].source, U.id);
    EXPECT_EQ(shadows[0].kind, ShadowField::Kind::Lagged);
    EXPECT_EQ(shadows[1].source, W.id);
    EXPECT_EQ(shadows[1].kind, ShadowField::Kind::Previous);
    EXPECT_EQ(shadows[1].steps_back, 1);
    EXPECT_EQ(sys.fieldRecord(shadows[0].shadow).name, "u_lagged");
    EXPECT_EQ(sys.fieldRecord(shadows[1].shadow).name, "w_previous1");
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(shadows[0].shadow));
    ASSERT_EQ(u_ref.node()->type(), svmp::FE::forms::FormExprType::DiscreteField);
    EXPECT_EQ(u_ref.toString(),
              svmp::FE::forms::FormExpr::discreteField(shadows[0].shadow, *vector_space, "u_lagged").toString());
    EXPECT_EQ(w_n.node()->fieldId(), shadows[1].shadow);
    // Asked again, the same shadow; a k < 1 or a prescribed source is refused.
    EXPECT_EQ(fields.lagged(U, Refresh::GeneratedState).node()->fieldId(), shadows[0].shadow);
    EXPECT_EQ(svmp::FE::systems::shadowFields(sys).size(), 2u);
    EXPECT_THROW((void)fields.previous(W, 0), std::invalid_argument);
    const svmp::FE::systems::BoundUnknown data{shadows[0].shadow, u_ref, u_ref};
    EXPECT_THROW((void)fields.lagged(data, Refresh::GeneratedState), std::invalid_argument);
    // A schedule requirement is recorded with the copy: a later request
    // without one keeps it, a different one is refused.
    EXPECT_TRUE(shadows[0].schedule_requirement.empty());
    (void)fields.lagged(U, Refresh::GeneratedState, "u_lagged", "Owner=Requirement");
    EXPECT_EQ(svmp::FE::systems::shadowFields(sys)[0].schedule_requirement, "Owner=Requirement");
    (void)fields.lagged(U, Refresh::GeneratedState);
    EXPECT_EQ(svmp::FE::systems::shadowFields(sys)[0].schedule_requirement, "Owner=Requirement");
    EXPECT_THROW((void)fields.lagged(U, Refresh::GeneratedState, "u_lagged", "Other=Requirement"),
                 std::invalid_argument);

    sys.addOperator("mass");
    sys.addCellKernel("mass", U.id, std::make_shared<MassKernel>(1.0));
    sys.addCellKernel("mass", W.id, std::make_shared<MassKernel>(1.0));
    sys.setup();

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u(n), u_prev(n);
    for (std::size_t i = 0; i < n; ++i) {
        u[i] = 0.5 + static_cast<Real>(i);
        u_prev[i] = -1.0 - 0.25 * static_cast<Real>(i);
    }
    SystemStateView state;
    state.u = u;
    state.u_prev = u_prev;
    const auto expect_copies = [&](std::span<const Real> current) {
        const auto lagged = sys.prescribedFieldCoefficients(shadows[0].shadow);
        const auto u_offset = static_cast<std::size_t>(sys.fieldDofOffset(U.id));
        ASSERT_EQ(lagged.size(), static_cast<std::size_t>(sys.fieldDofHandler(U.id).getNumDofs()));
        for (std::size_t i = 0; i < lagged.size(); ++i) {
            EXPECT_EQ(lagged[i], current[u_offset + i]) << "u DOF " << i;
        }
        const auto previous = sys.prescribedFieldCoefficients(shadows[1].shadow);
        const auto w_offset = static_cast<std::size_t>(sys.fieldDofOffset(W.id));
        for (std::size_t i = 0; i < previous.size(); ++i) {
            EXPECT_EQ(previous[i], u_prev[w_offset + i]) << "w DOF " << i;
        }
    };

    // The participant runs with the Reference role; with the outer fixed
    // point it refreshes at the projected outer points only (the outer
    // point itself is the constraint-construction pass).
    auto registry = std::make_shared<ts::GeneratedStateRegistry>(
        ts::GeneratedStatePolicy{.solve = ts::GeneratedStateSolve::Transient, .outer_fixed_point = true});
    auto participant = ts::makeShadowFieldParticipant(sys);
    EXPECT_EQ(participant->role(), ts::GeneratedStateRole::Reference);
    registry->add(participant);
    using Point = ts::NewtonOptions::StateSynchronizationPoint;
    registry->synchronize(state, Point::OuterFixedPointState);
    EXPECT_TRUE(sys.prescribedFieldCoefficients(shadows[0].shadow).empty() ||
                sys.prescribedFieldCoefficients(shadows[0].shadow)[0] == 0.0);
    registry->synchronize(state, Point::ProjectedOuterFixedPointState);
    expect_copies(u);

    // Untouched between refreshes, refreshed at the next one.
    const auto refreshed = u;
    for (auto& value : u) {
        value *= 3.0;
    }
    registry->synchronize(state, Point::ResidualAssembly);
    expect_copies(refreshed);
    registry->synchronize(state, Point::ProjectedOuterFixedPointState);
    expect_copies(u);
}

TEST(FESystem, ResidualReadsOfShadowsNeedTheShadowParticipant)
{
    // The residual walk finds the prescribed shadow the formulation reads;
    // without the participant that refreshes it (a steady solve registers
    // none) the check reports a missing producer, with it there is none.
    namespace ts = svmp::FE::timestepping;
    using svmp::FE::forms::inner;
    using svmp::FE::systems::Refresh;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    FieldBinding fields(sys, "Owner::registerOn");
    const auto U = fields.unknownSymbols(FieldSpec{.name = "u", .space = vector_space, .components = 2},
                                         "velocity", "u", "v");
    const auto u_ref = fields.lagged(U, Refresh::GeneratedState);
    svmp::FE::systems::FormulationBuilder F(sys, "equations", {});
    (void)F.install({U.id}, (inner(U.state, U.test) - inner(u_ref, U.test)).dx());
    sys.setup();
    const auto shadows = svmp::FE::systems::shadowFields(sys);
    ASSERT_EQ(shadows.size(), 1u);

    const auto reads = ts::residualGeneratedStateReads(sys);
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads[0].what.kind, ts::ResourceKind::Field);
    EXPECT_EQ(reads[0].what.field, shadows[0].shadow);
    EXPECT_EQ(reads[0].version, ts::StateVersion::FrozenPass);

    const std::vector<ts::GeneratedResource> generated{
        {.kind = ts::ResourceKind::Field, .field = shadows[0].shadow}};
    auto steady = std::make_shared<ts::GeneratedStateRegistry>(
        ts::GeneratedStatePolicy{.solve = ts::GeneratedStateSolve::Steady});
    const auto missing = ts::checkGeneratedStateDeclarations(
        ts::GeneratedStatePurpose::SteadySolve,
        ts::declaredGeneratedState(*steady, ts::GeneratedStatePurpose::SteadySolve), reads, generated);
    ASSERT_EQ(missing.size(), 1u);
    EXPECT_EQ(missing[0].kind, ts::GeneratedStateFindingKind::MissingProducer);

    auto transient = std::make_shared<ts::GeneratedStateRegistry>(
        ts::GeneratedStatePolicy{.solve = ts::GeneratedStateSolve::Transient, .outer_fixed_point = true});
    const auto participant = ts::makeShadowFieldParticipant(sys);
    transient->add(participant);
    const auto descriptor = participant->describe(ts::GeneratedStatePurpose::TransientAttempt);
    EXPECT_TRUE(descriptor.present);
    EXPECT_EQ(descriptor.enablement, ts::OuterEnablement::FollowsSchedule);
    ASSERT_EQ(descriptor.reads.size(), 1u);
    EXPECT_EQ(descriptor.reads[0].what.field, U.id);
    EXPECT_EQ(descriptor.reads[0].version, ts::StateVersion::ProjectedStage);
    ASSERT_EQ(descriptor.writes.size(), 2u);
    EXPECT_EQ(descriptor.writes[0].phase, ts::WritePhase::ProjectedRefresh);
    EXPECT_EQ(descriptor.writes[1].phase, ts::WritePhase::AttemptEntry);
    EXPECT_TRUE(ts::checkGeneratedStateDeclarations(
                    ts::GeneratedStatePurpose::TransientAttempt,
                    ts::declaredGeneratedState(*transient, ts::GeneratedStatePurpose::TransientAttempt),
                    reads, generated)
                    .empty());

    // Before the first collective of a solve the findings are refused
    // (decision D66 item 1), and the registered participants must select
    // the schedule the solve was set up with.
    const ts::GeneratedStateScheduleInputs steady_inputs{
        .solve = ts::GeneratedStateSolve::Steady,
        .purpose = ts::GeneratedStatePurpose::SteadySolve,
        .block_fields = sys.unknownFieldIdsInDofMapOrder()};
    const auto steady_declarations =
        ts::declaredGeneratedState(*steady, ts::GeneratedStatePurpose::SteadySolve);
    const auto steady_plan = ts::compileGeneratedStateSchedule(steady_inputs, steady_declarations, reads);
    try {
        ts::requireGeneratedStateSchedule(sys, steady_inputs, steady_declarations, reads, generated, steady_plan);
        ADD_FAILURE() << "a shadow nothing refreshes was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("missing_producer"), std::string::npos) << error.what();
    }
    const ts::GeneratedStateScheduleInputs transient_inputs{
        .solve = ts::GeneratedStateSolve::Transient,
        .purpose = ts::GeneratedStatePurpose::TransientAttempt,
        .block_fields = sys.unknownFieldIdsInDofMapOrder()};
    const auto transient_declarations =
        ts::declaredGeneratedState(*transient, ts::GeneratedStatePurpose::TransientAttempt);
    const auto transient_plan =
        ts::compileGeneratedStateSchedule(transient_inputs, transient_declarations, reads);
    EXPECT_NO_THROW(ts::requireGeneratedStateSchedule(sys, transient_inputs, transient_declarations, reads,
                                                      generated, transient_plan));
    auto per_step_inputs = transient_inputs;
    per_step_inputs.per_step_only = true;
    EXPECT_THROW(ts::requireGeneratedStateSchedule(
                     sys, transient_inputs, transient_declarations, reads, generated,
                     ts::compileGeneratedStateSchedule(per_step_inputs, transient_declarations, reads)),
                 std::logic_error);
}

TEST(FESystem, FieldConvergenceCriteriaMergeToTheStrictestInDeclarationOrder)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    FESystem sys(mesh);
    const auto a = sys.addField(FieldSpec{.name = "a", .space = space});
    const auto b = sys.addField(FieldSpec{.name = "b", .space = space});
    EXPECT_TRUE(sys.fieldConvergenceCriteria().empty());
    sys.declareFieldConvergenceCriterion({.field = b, .abs_tolerance = 1e-8, .rel_tolerance = 1e-3});
    sys.declareFieldConvergenceCriterion({.field = a, .abs_tolerance = 0.0, .rel_tolerance = 1e-4});
    // A later declaration of b: a stricter relative tolerance, an absolute one
    // that is not positive (kept), then a stricter absolute one.
    sys.declareFieldConvergenceCriterion({.field = b, .abs_tolerance = 0.0, .rel_tolerance = 1e-5});
    sys.declareFieldConvergenceCriterion({.field = b, .abs_tolerance = 1e-9, .rel_tolerance = 1e-2});
    // a had no positive absolute tolerance: the first positive one is taken.
    sys.declareFieldConvergenceCriterion({.field = a, .abs_tolerance = 1e-6, .rel_tolerance = 1e-4});
    const auto& criteria = sys.fieldConvergenceCriteria();
    ASSERT_EQ(criteria.size(), 2u);
    EXPECT_EQ(criteria[0].field, b);
    EXPECT_EQ(criteria[0].abs_tolerance, 1e-9);
    EXPECT_EQ(criteria[0].rel_tolerance, 1e-5);
    EXPECT_EQ(criteria[1].field, a);
    EXPECT_EQ(criteria[1].abs_tolerance, 1e-6);
    EXPECT_EQ(criteria[1].rel_tolerance, 1e-4);
}

TEST(FESystem, MovingDomainSetsTheFrameBindsTheMotionAndDifferentiatesTheInstalls)
{
    using svmp::FE::forms::FormExpr;
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    EXPECT_EQ(sys.coordinateConfiguration(), svmp::Configuration::Reference);
    const auto temperature = sys.addField(FieldSpec{.name = "temperature", .space = scalar_space});
    const auto displacement =
        sys.addField(FieldSpec{.name = "mesh_displacement", .space = vector_space, .components = 2});
    EXPECT_EQ(svmp::FE::systems::findMovingDomain(sys), nullptr);

    const auto domain = svmp::FE::systems::movingDomain(sys, displacement);
    EXPECT_EQ(sys.coordinateConfiguration(), svmp::Configuration::Current);
    EXPECT_EQ(domain.displacement, displacement);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement), displacement);
    ASSERT_NE(domain.velocity, svmp::FE::INVALID_FIELD_ID);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Velocity), domain.velocity);
    EXPECT_EQ(sys.fieldRecord(domain.velocity).source_kind, FieldSourceKind::DerivedFromUnknown);
    EXPECT_TRUE(sys.geometricNonlinearityEnabled());
    ASSERT_NE(svmp::FE::systems::findMovingDomain(sys), nullptr);
    EXPECT_EQ(svmp::FE::systems::findMovingDomain(sys)->displacement, displacement);
    EXPECT_THROW((void)svmp::FE::systems::movingDomain(sys, displacement), std::invalid_argument);
    EXPECT_THROW((void)svmp::FE::systems::movingDomain(sys, temperature), std::invalid_argument);

    // Every install differentiates its geometry in the displacement, which
    // joins its trial fields, as an explicit ALE configuration does.
    const auto T = svmp::FE::forms::StateField(temperature, *scalar_space, "T");
    const auto w = svmp::FE::forms::TestField(temperature, *scalar_space, "w");
    const auto form = (T * w * FormExpr::currentJacobianDeterminant() +
                       svmp::FE::forms::inner(svmp::FE::forms::grad(T), svmp::FE::forms::grad(w))).dx();
    svmp::FE::systems::FormulationBuilder F(sys, "transport", {});
    const auto kernels = F.install({temperature}, form);
    const auto& moving = sys.formulationRecords().back();
    EXPECT_EQ(moving.active_fields, (std::vector<svmp::FE::FieldId>{temperature, displacement}));
    ASSERT_EQ(kernels.jacobian_blocks.size(), 1u);
    ASSERT_EQ(kernels.jacobian_blocks[0].size(), 2u);
    EXPECT_NE(kernels.jacobian_blocks[0][1], nullptr);

    // An install that keeps its geometry constant opts out.
    svmp::FE::systems::FormulationBuilder fixed(sys, "fixed", {});
    fixed.freezeGeometryInTangent();
    (void)fixed.install({temperature},
                        (svmp::FE::forms::inner(svmp::FE::forms::grad(T), svmp::FE::forms::grad(w))).dx());
    const auto& constant = sys.formulationRecords().back();
    EXPECT_EQ(constant.active_fields, std::vector<svmp::FE::FieldId>{temperature});

    // The frame and the declaration are chosen before setup.
    FESystem set_up(mesh);
    const auto u = set_up.addField(FieldSpec{.name = "u", .space = scalar_space});
    const auto d = set_up.addField(FieldSpec{.name = "d", .space = vector_space, .components = 2});
    set_up.addOperator("mass");
    set_up.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    set_up.addCellKernel("mass", d, std::make_shared<MassKernel>(1.0));
    set_up.setup();
    EXPECT_THROW(set_up.setAssemblyConfiguration(svmp::Configuration::Current), svmp::FE::FEException);
    EXPECT_THROW((void)svmp::FE::systems::movingDomain(set_up, d), std::invalid_argument);
}

TEST(FESystem, MovingDomainOfBindingOptionsRegistersTheNamedDisplacement)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<ProductSpace>(scalar_space, /*components=*/2);
    const svmp::FE::systems::ALEBindingOptions options{
        .enabled = true,
        .dimension = 2,
        .geometry_tangent_path = svmp::FE::forms::GeometryTangentPath::ADReference,
        .mesh_velocity_field_name = "w",
        .mesh_displacement_field_name = "d",
        .mesh_velocity_space = vector_space,
        .mesh_displacement_space = vector_space,
        .auto_register_mesh_displacement_field = true,
    };

    FESystem sys(mesh);
    const auto domain = svmp::FE::systems::movingDomain(sys, options);
    EXPECT_EQ(sys.coordinateConfiguration(), svmp::Configuration::Current);
    EXPECT_EQ(domain.displacement, sys.findFieldByName("d"));
    EXPECT_EQ(domain.velocity, sys.findFieldByName("w"));
    EXPECT_EQ(domain.geometry_tangent_path, svmp::FE::forms::GeometryTangentPath::ADReference);
    EXPECT_EQ(sys.meshMotionField(MeshMotionFieldRole::Displacement), domain.displacement);
    const auto binding = domain.binding();
    EXPECT_TRUE(binding.coupled());
    EXPECT_EQ(binding.mesh_displacement_field, domain.displacement);
    EXPECT_EQ(binding.mesh_velocity_field, domain.velocity);

    // Without automatic registration the displacement must exist; disabled options declare nothing.
    FESystem missing(mesh);
    auto no_register = options;
    no_register.auto_register_mesh_displacement_field = false;
    EXPECT_THROW((void)svmp::FE::systems::movingDomain(missing, no_register), std::invalid_argument);
    auto disabled = options;
    disabled.enabled = false;
    EXPECT_THROW((void)svmp::FE::systems::movingDomain(missing, disabled), std::invalid_argument);
    EXPECT_EQ(svmp::FE::systems::findMovingDomain(missing), nullptr);

    // A system on a mesh access has no frame to choose: it keeps the coordinates the access gives.
    auto tetra_scalar = std::make_shared<H1Space>(ElementType::Tetra4, /*order=*/1);
    auto tetra_vector = std::make_shared<ProductSpace>(tetra_scalar, /*components=*/3);
    FESystem on_access(std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>());
    const auto d = on_access.addMeshDisplacementUnknown("d", tetra_vector);
    const auto moving = svmp::FE::systems::movingDomain(on_access, d);
    EXPECT_EQ(moving.displacement, d);
    EXPECT_NE(svmp::FE::systems::findMovingDomain(on_access), nullptr);
}
