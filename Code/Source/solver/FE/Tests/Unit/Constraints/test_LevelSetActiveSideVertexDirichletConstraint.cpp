/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/AssemblyKernel.h"
#include "Constraints/LevelSetActiveSideVertexDirichletConstraint.h"
#include "Constraints/SystemConstraint.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/GlobalSystemView.h"
#include "Dofs/EntityDofMap.h"
#include "Geometry/CutQuadrature.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Core/Logger.h"
#include "Tests/Support/CapturedLogLines.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace svmp {
namespace FE {
namespace constraints {
namespace test {

namespace {

std::shared_ptr<Mesh> buildTwoQuadStripWithCutLeftCell()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<real_t> x_ref = {
        0.0, 0.0,
        1.0, 0.0,
        2.0, 0.0,
        0.0, 1.0,
        1.0, 1.0,
        2.0, 1.0,
    };
    const std::vector<offset_t> cell2vertex_offsets = {0, 4, 8};
    const std::vector<index_t> cell2vertex = {
        0, 1, 4, 3,
        1, 2, 5, 4,
    };

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(
        /*spatial_dim=*/2,
        x_ref,
        cell2vertex_offsets,
        cell2vertex,
        std::vector<CellShape>(2, shape));
    base->finalize();

    const auto phi_handle = MeshFields::attach_field(
        *base,
        EntityKind::Vertex,
        "phi",
        FieldScalarType::Float64,
        1);
    auto* phi = MeshFields::field_data_as<real_t>(*base, phi_handle);
    phi[0] = -1.0;
    phi[1] = 1.0;
    phi[2] = 1.0;
    phi[3] = -1.0;
    phi[4] = 1.0;
    phi[5] = 1.0;

    return create_mesh(std::move(base));
}

std::shared_ptr<Mesh> buildTwoTetraPairWithCutLeftCell()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<real_t> x_ref = {
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, -1.0,
    };
    const std::vector<offset_t> cell2vertex_offsets = {0, 4, 8};
    const std::vector<index_t> cell2vertex = {
        0, 1, 2, 3,
        0, 2, 1, 4,
    };

    CellShape shape{};
    shape.family = CellFamily::Tetra;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(
        /*spatial_dim=*/3,
        x_ref,
        cell2vertex_offsets,
        cell2vertex,
        std::vector<CellShape>(2, shape));
    base->finalize();

    const auto phi_handle = MeshFields::attach_field(
        *base,
        EntityKind::Vertex,
        "phi",
        FieldScalarType::Float64,
        1);
    auto* phi = MeshFields::field_data_as<real_t>(*base, phi_handle);
    phi[0] = 1.0;
    phi[1] = 1.0;
    phi[2] = 1.0;
    phi[3] = -1.0;
    phi[4] = 1.0;

    return create_mesh(std::move(base));
}

[[nodiscard]] GlobalIndex vertexDof(const systems::FESystem& system,
                                    FieldId field,
                                    GlobalIndex vertex)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return GlobalIndex{-1};
    }
    const auto dofs = entity->getVertexDofs(vertex);
    EXPECT_EQ(dofs.size(), 1u);
    if (dofs.size() != 1u) {
        return GlobalIndex{-1};
    }
    return system.fieldDofOffset(field) + dofs.front();
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* key, const char* value)
        : key_(key)
    {
        if (const char* prior = std::getenv(key_)) {
            prior_value_ = std::string(prior);
        }
        ::setenv(key_, value, 1);
    }

    ~ScopedEnvVar()
    {
        if (prior_value_.has_value()) {
            ::setenv(key_, prior_value_->c_str(), 1);
        } else {
            ::unsetenv(key_);
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    const char* key_;
    std::optional<std::string> prior_value_;
};

[[nodiscard]] std::vector<GlobalIndex> vertexDofs(const systems::FESystem& system,
                                                  FieldId field,
                                                  GlobalIndex vertex)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return {};
    }
    std::vector<GlobalIndex> out;
    const auto offset = system.fieldDofOffset(field);
    for (const auto dof : entity->getVertexDofs(vertex)) {
        out.push_back(offset + dof);
    }
    return out;
}

[[nodiscard]] GlobalIndex findEdge(const Mesh& mesh,
                                   index_t first_vertex,
                                   index_t second_vertex)
{
    const auto& base = mesh.local_mesh();
    for (GlobalIndex edge = 0;
         edge < static_cast<GlobalIndex>(base.n_edges());
         ++edge) {
        const auto vertices = base.edge_vertices(static_cast<index_t>(edge));
        if ((vertices[0] == first_vertex && vertices[1] == second_vertex) ||
            (vertices[0] == second_vertex && vertices[1] == first_vertex)) {
            return edge;
        }
    }
    return GlobalIndex{-1};
}

[[nodiscard]] GlobalIndex findInteriorFace(const Mesh& mesh,
                                           index_t first_cell,
                                           index_t second_cell)
{
    const auto& base = mesh.local_mesh();
    for (GlobalIndex face = 0;
         face < static_cast<GlobalIndex>(base.n_faces());
         ++face) {
        const auto cells = base.face_cells(static_cast<index_t>(face));
        if ((cells[0] == first_cell && cells[1] == second_cell) ||
            (cells[0] == second_cell && cells[1] == first_cell)) {
            return face;
        }
    }
    return GlobalIndex{-1};
}

[[nodiscard]] GlobalIndex edgeDof(const systems::FESystem& system,
                                  FieldId field,
                                  GlobalIndex edge)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return GlobalIndex{-1};
    }
    const auto dofs = entity->getEdgeDofs(edge);
    EXPECT_EQ(dofs.size(), 1u);
    if (dofs.size() != 1u) {
        return GlobalIndex{-1};
    }
    return system.fieldDofOffset(field) + dofs.front();
}

[[nodiscard]] std::vector<GlobalIndex> edgeDofs(const systems::FESystem& system,
                                                FieldId field,
                                                GlobalIndex edge)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return {};
    }
    std::vector<GlobalIndex> out;
    const auto offset = system.fieldDofOffset(field);
    for (const auto dof : entity->getEdgeDofs(edge)) {
        out.push_back(offset + dof);
    }
    return out;
}

[[nodiscard]] std::vector<GlobalIndex> faceDofs(const systems::FESystem& system,
                                                FieldId field,
                                                GlobalIndex face)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return {};
    }
    std::vector<GlobalIndex> out;
    const auto offset = system.fieldDofOffset(field);
    for (const auto dof : entity->getFaceDofs(face)) {
        out.push_back(offset + dof);
    }
    return out;
}

[[nodiscard]] std::size_t expectInactiveEdgeDofsConstrained(
    const systems::FESystem& system,
    FieldId field,
    const std::unordered_set<GlobalIndex>& active_support)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return 0u;
    }

    std::size_t inactive_edge_dofs = 0u;
    const auto offset = system.fieldDofOffset(field);
    for (GlobalIndex edge = 0; edge < entity->numEdges(); ++edge) {
        for (const auto local_dof : entity->getEdgeDofs(edge)) {
            if (active_support.find(local_dof) != active_support.end()) {
                continue;
            }
            ++inactive_edge_dofs;
            EXPECT_TRUE(system.constraints().isConstrained(offset + local_dof));
        }
    }
    return inactive_edge_dofs;
}

[[nodiscard]] std::size_t expectInactiveFaceDofsConstrained(
    const systems::FESystem& system,
    FieldId field,
    const std::unordered_set<GlobalIndex>& active_support)
{
    const auto* entity = system.fieldDofHandler(field).getEntityDofMap();
    EXPECT_NE(entity, nullptr);
    if (entity == nullptr) {
        return 0u;
    }

    std::size_t inactive_face_dofs = 0u;
    const auto offset = system.fieldDofOffset(field);
    for (GlobalIndex face = 0; face < entity->numFaces(); ++face) {
        for (const auto local_dof : entity->getFaceDofs(face)) {
            if (active_support.find(local_dof) != active_support.end()) {
                continue;
            }
            ++inactive_face_dofs;
            EXPECT_TRUE(system.constraints().isConstrained(offset + local_dof));
        }
    }
    return inactive_face_dofs;
}

void expectRowsAreIdentity(const assembly::DenseMatrixView& matrix,
                           const std::vector<GlobalIndex>& rows)
{
    for (const auto row : rows) {
        EXPECT_NEAR(matrix.getMatrixEntry(row, row), 1.0, 1.0e-12);
        for (GlobalIndex column = 0; column < matrix.numCols(); ++column) {
            if (column == row) {
                continue;
            }
            SCOPED_TRACE(::testing::Message() << "row=" << row
                                              << ", column=" << column);
            EXPECT_NEAR(matrix.getMatrixEntry(row, column), 0.0, 1.0e-12);
        }
    }
}

} // namespace

TEST(LevelSetActiveSideVertexDirichletConstraint,
     ConstrainsOnlyVerticesWithoutActiveCellSupport)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    ASSERT_NO_THROW(system.setup());

    const auto& constraints = system.constraints();
    EXPECT_FALSE(constraints.isConstrained(vertexDof(system, pressure, 0)));
    EXPECT_FALSE(constraints.isConstrained(vertexDof(system, pressure, 1)));
    EXPECT_TRUE(constraints.isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_FALSE(constraints.isConstrained(vertexDof(system, pressure, 3)));
    EXPECT_FALSE(constraints.isConstrained(vertexDof(system, pressure, 4)));
    EXPECT_TRUE(constraints.isConstrained(vertexDof(system, pressure, 5)));
#endif
}

// A kept rebuild prints again the record of the last apply; the sign of a
// vertex against the isovalue, the logger level and the support check make
// the next rebuild apply again.
TEST(LevelSetActiveSideVertexDirichletConstraint,
     AKeptRebuildPrintsTheRecordOfItsLastApplyAndFollowsTheSigns)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    const auto build = [](std::shared_ptr<Mesh> mesh) {
        auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
        auto system = std::make_unique<systems::FESystem>(std::move(mesh));
        const auto field = system->addField(
            systems::FieldSpec{.name = "p", .space = space, .components = 1});
        system->addOperator("operator");
        system->addSystemConstraint(std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            field, "phi", LevelSetConstraintSide::Negative, Real{0.0}, Real{0.0}));
        system->setup();
        return system;
    };
    const auto record_lines = [](systems::FESystem& system) {
        testing::internal::CaptureStdout();
        system.rebuildConstraintState();
        std::vector<std::string> lines;
        for (auto& line : svmp::FE::test::capturedLogLines(testing::internal::GetCapturedStdout())) {
            if (line.find("diagnostic=level_set_active_side_vertex_constraint ") != std::string::npos) {
                lines.push_back(std::move(line));
            }
        }
        return lines;
    };
    const auto lines_of = [](const systems::FESystem& system) {
        std::vector<std::pair<GlobalIndex, Real>> lines;
        for (const auto dof : system.constraints().getConstrainedDofs()) {
            lines.emplace_back(dof, system.constraints().getInhomogeneity(dof));
        }
        return lines;
    };
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto* phi = MeshFields::field_data_as<real_t>(
        mesh->local_mesh(), MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi"));
    const auto system = build(mesh);
    const auto kept = [&] { return system->constraintStateRebuildStatistics().kept_rebuilds; };
    const auto prior_level = Logger::instance().get_level();
    Logger::instance().set_level(LogLevel::INFO);

    const auto full_record = record_lines(*system);
    ASSERT_EQ(full_record.size(), 1u);
    const auto kept_record = record_lines(*system);
    EXPECT_EQ(kept(), 1u);
    EXPECT_EQ(kept_record, full_record);
    const auto kept_lines = lines_of(*system);

    // Vertex 1 reaches the isovalue: the record's non-strict count changes,
    // although no cell gains strict active measure.
    phi[1] = 0.0;
    const auto touching = record_lines(*system);
    EXPECT_EQ(kept(), 1u);
    ASSERT_EQ(touching.size(), 1u);
    EXPECT_NE(touching, full_record);
    EXPECT_EQ(lines_of(*system), kept_lines);
    EXPECT_EQ(record_lines(*system), touching);
    EXPECT_EQ(kept(), 2u);
    phi[1] = 1.0;
    EXPECT_EQ(record_lines(*system), full_record);
    EXPECT_EQ(lines_of(*system), kept_lines);

    // Below INFO the record is not printed and the key changes: the next
    // rebuild applies, and a kept one prints nothing.
    Logger::instance().set_level(LogLevel::WARNING);
    const auto before = kept();
    EXPECT_TRUE(record_lines(*system).empty());
    EXPECT_EQ(kept(), before);
    EXPECT_TRUE(record_lines(*system).empty());
    EXPECT_EQ(kept(), before + 1u);
    Logger::instance().set_level(LogLevel::INFO);
    EXPECT_EQ(record_lines(*system), full_record);
    EXPECT_EQ(kept(), before + 1u);
    EXPECT_EQ(record_lines(*system), full_record);
    EXPECT_EQ(kept(), before + 2u);

    // The support check runs a collective and may throw: no key.
    {
        ScopedEnvVar check("SVMP_ACTIVE_SIDE_SUPPORT_CHECK", "1");
        EXPECT_EQ(record_lines(*system), full_record);
        EXPECT_EQ(record_lines(*system), full_record);
        EXPECT_EQ(kept(), before + 2u);
    }
    // Sample records of chosen DOFs are printed by the apply alone: no key.
    {
        ScopedEnvVar sample_dofs("SVMP_LEVEL_SET_ACTIVE_CONSTRAINT_SAMPLE_DOFS", "2");
        EXPECT_EQ(record_lines(*system), full_record);
        EXPECT_EQ(record_lines(*system), full_record);
        EXPECT_EQ(kept(), before + 2u);
    }
    EXPECT_EQ(lines_of(*system), kept_lines);
    Logger::instance().set_level(prior_level);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     LogsSampledDofEntityAndSupportWhenRequested)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    ScopedEnvVar sample_dofs(
        "SVMP_LEVEL_SET_ACTIVE_CONSTRAINT_SAMPLE_DOFS", "2|999");
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.setup());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    EXPECT_NE(log_output.find(
                  "diagnostic=level_set_active_side_vertex_constraint_sample"),
              std::string::npos);
    EXPECT_NE(log_output.find("field='p'"), std::string::npos);
    EXPECT_NE(log_output.find("local_dof=2"), std::string::npos);
    EXPECT_NE(log_output.find("entity_kind=Vertex"), std::string::npos);
    EXPECT_NE(log_output.find("entity_id=2"), std::string::npos);
    EXPECT_NE(log_output.find("active_dof_support=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_constraint=1"), std::string::npos);
    EXPECT_NE(log_output.find("vertex_phi=1"), std::string::npos);
    EXPECT_NE(log_output.find("local_dof=999"), std::string::npos);
    EXPECT_NE(log_output.find("status=out_of_range"), std::string::npos);
    EXPECT_NE(log_output.find(
                  "[INFO] LevelSetActiveSideVertexDirichletConstraint: active-side vertex constraint sample "
                  "diagnostic=level_set_active_side_vertex_constraint_sample field='p' level_set_field='phi' "
                  "local_dof=999 status=out_of_range total_dofs="),
              std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     ConstrainsAllComponentsOfVectorProductFieldWithoutActiveSupport)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto scalar_space = std::make_shared<spaces::H1Space>(
        ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<spaces::ProductSpace>(
        scalar_space, /*components=*/2);

    systems::FESystem system(mesh);
    const auto velocity = system.addField(
        systems::FieldSpec{.name = "u", .space = vector_space, .components = 2});
    system.addOperator("velocity");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            velocity,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    ASSERT_NO_THROW(system.setup());

    for (const auto vertex : {0, 1, 3, 4}) {
        const auto dofs = vertexDofs(system, velocity, vertex);
        ASSERT_EQ(dofs.size(), 2u);
        for (const auto dof : dofs) {
            EXPECT_FALSE(system.constraints().isConstrained(dof));
        }
    }
    for (const auto vertex : {2, 5}) {
        const auto dofs = vertexDofs(system, velocity, vertex);
        ASSERT_EQ(dofs.size(), 2u);
        for (const auto dof : dofs) {
            EXPECT_TRUE(system.constraints().isConstrained(dof));
        }
    }
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     RebuildUpdatesVerticesWithoutActiveCellSupport)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    ASSERT_NO_THROW(system.setup());
    EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));

    const auto phi_handle =
        MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    phi[2] = -1.0;
    phi[5] = -1.0;
    EXPECT_TRUE(system.constraintStateStaleForCurrentRevisions());
    const auto ownership_revision_before_refresh =
        mesh->local_mesh().ownership_revision();

    const auto refresh =
        system.refreshConstraintStateForCurrentRevisions(/*time=*/0.0,
                                                        /*dt=*/0.0,
                                                        /*allow_structural_rebuild=*/true);
    EXPECT_TRUE(refresh.dependency_changed);
    EXPECT_TRUE(refresh.structural_rebuild);
    EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 0)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 1)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 3)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 4)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));
    EXPECT_EQ(mesh->local_mesh().ownership_revision(),
              ownership_revision_before_refresh);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     CutContextTransactionRollbackRestoresStructuralConstraintState)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(
        ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    ASSERT_NO_THROW(system.setup());
    const auto dry_bottom = vertexDof(system, pressure, 2);
    const auto dry_top = vertexDof(system, pressure, 5);
    ASSERT_TRUE(system.constraints().isConstrained(dry_bottom));
    ASSERT_TRUE(system.constraints().isConstrained(dry_top));
    const auto original_constraint_count =
        system.constraints().numConstraints();
    const auto original_layout_revision = system.constraintLayoutRevision();
    const auto original_sparsity_revision =
        system.sparsityPatternRevision();
    const auto original_mesh_revisions =
        mesh->event_bus().revision_state();
    const auto original_constraint_revisions =
        system.constraintRevisionSnapshot();
    EXPECT_EQ(system.cutIntegrationContext(), nullptr);
    EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());

    bool reject_next_context_update = false;
    system.addCutIntegrationContextUpdateCallback(
        systems::CutIntegrationContextUpdateCallback{
            .name =
                "level-set-constraint-rollback-retry",
            .callback =
                [&](const assembly::CutIntegrationContext*) {
                    if (reject_next_context_update) {
                        reject_next_context_update = false;
                        throw std::runtime_error(
                            "rollback callback rejected");
                    }
                },
        });

    const auto phi_handle = MeshFields::get_field_handle(
        mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(
        mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    const std::vector<real_t> original_phi(phi, phi + mesh->n_vertices());

    ASSERT_NO_THROW(system.beginCutIntegrationContextTransaction());
    EXPECT_TRUE(system.cutIntegrationContextTransactionActive());
    EXPECT_THROW(system.beginCutIntegrationContextTransaction(),
                 std::logic_error);
    phi[2] = -1.0;
    phi[5] = -1.0;
    mesh->event_bus().notify(MeshEvent::FieldsChanged);
    const auto refresh =
        system.refreshConstraintStateForCurrentRevisions(
            /*time=*/0.0,
            /*dt=*/0.0,
            /*allow_structural_rebuild=*/true);
    ASSERT_TRUE(refresh.structural_rebuild);
    EXPECT_FALSE(system.constraints().isConstrained(dry_bottom));
    EXPECT_FALSE(system.constraints().isConstrained(dry_top));
    EXPECT_NE(system.constraints().numConstraints(),
              original_constraint_count);
    EXPECT_NE(system.constraintLayoutRevision(), original_layout_revision);
    EXPECT_NE(system.sparsityPatternRevision(), original_sparsity_revision);

    auto candidate_context =
        std::make_shared<assembly::CutIntegrationContext>();
    system.setCutIntegrationContext(candidate_context);
    EXPECT_EQ(system.cutIntegrationContext(), candidate_context.get());

    std::copy(original_phi.begin(), original_phi.end(), phi);
    mesh->event_bus().notify(MeshEvent::FieldsChanged);
    mesh->event_bus().restore_revision_state(original_mesh_revisions);
    reject_next_context_update = true;
    EXPECT_THROW(
        system.rollbackCutIntegrationContextTransaction(),
        std::runtime_error);
    EXPECT_TRUE(
        system.cutIntegrationContextTransactionActive());
    EXPECT_THROW(
        system.commitCutIntegrationContextTransaction(),
        std::logic_error);
    EXPECT_TRUE(
        system.cutIntegrationContextTransactionActive());
    ASSERT_NO_THROW(system.rollbackCutIntegrationContextTransaction());
    EXPECT_FALSE(system.cutIntegrationContextTransactionActive());
    EXPECT_THROW(system.rollbackCutIntegrationContextTransaction(),
                 std::logic_error);

    EXPECT_EQ(system.cutIntegrationContext(), nullptr);
    EXPECT_EQ(system.constraints().numConstraints(),
              original_constraint_count);
    EXPECT_TRUE(system.constraints().isConstrained(dry_bottom));
    EXPECT_TRUE(system.constraints().isConstrained(dry_top));
    EXPECT_EQ(system.constraintLayoutRevision(), original_layout_revision);
    EXPECT_EQ(system.sparsityPatternRevision(), original_sparsity_revision);
    EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());
    const auto restored_constraint_revisions =
        system.constraintRevisionSnapshot();
    EXPECT_EQ(restored_constraint_revisions.valid,
              original_constraint_revisions.valid);
    EXPECT_EQ(restored_constraint_revisions.mesh_field_values,
              original_constraint_revisions.mesh_field_values);
    EXPECT_EQ(restored_constraint_revisions.fe_constraint_layout,
              original_constraint_revisions.fe_constraint_layout);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     UpdateConstraintsRebuildsAfterMeshFieldValueChange)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    ASSERT_NO_THROW(system.setup());
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));

    const auto phi_handle =
        MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    phi[2] = -1.0;
    phi[5] = -1.0;
    EXPECT_TRUE(system.constraintStateStaleForCurrentRevisions());

    system.updateConstraints(/*time=*/0.0, /*dt=*/0.0);

    EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 0)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 1)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 3)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 4)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     RebuildUsesRetainedCutVolumeSupportWhenContextIsAvailable)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 51;
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    const auto phi_handle =
        MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    phi[2] = -1.0;
    phi[5] = -1.0;

    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));

    ASSERT_NO_THROW(system.setup());
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = Real{0.25};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = Real{0.25};
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = Real{0.25};
    context->addGeneratedVolumeRule(marker, metadata, rule);
    auto pruned_metadata = metadata;
    pruned_metadata.cell = 1;
    pruned_metadata.parent_entity = 1;
    pruned_metadata.volume_fraction =
        assembly::CutIntegrationContext::minGeneratedCutVolumeFraction() *
        Real{0.5};
    auto pruned_rule = rule;
    pruned_rule.measure = pruned_metadata.volume_fraction;
    pruned_rule.volume_fraction = pruned_metadata.volume_fraction;
    context->addGeneratedVolumeRule(marker, pruned_metadata, pruned_rule);
    EXPECT_EQ(context->generatedPrunedVolumeRuleCount(), 1u);

    system.setCutIntegrationContext(std::move(context));
    ASSERT_NO_THROW(system.rebuildConstraintState());

    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 0)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 1)));
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 3)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 4)));
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     RetainedCutAdjacentFacetSupportKeepsBothP1CellsActiveForGradientJump)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 53;
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    const auto shared_facet = findInteriorFace(*mesh, 0, 1);
    ASSERT_GE(shared_facet, 0);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));

    ASSERT_NO_THROW(system.setup());
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_TRUE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = Real{0.25};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = Real{0.25};
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = Real{0.25};
    context->addGeneratedVolumeRule(marker, metadata, rule);

    assembly::CutFacetSetHandle facet_handle;
    facet_handle.marker = marker;
    facet_handle.name = "pressure-ghost-support";
    facet_handle.side = geometry::CutIntegrationSide::Negative;
    facet_handle.facets = {static_cast<MeshIndex>(shared_facet)};
    facet_handle.facet_metadata = {
        assembly::CutFacetSetFacetMetadata{.facet = static_cast<MeshIndex>(shared_facet),
                                           .first_cell = 0,
                                           .second_cell = 1,
                                           .stabilization_scale = Real{1.0},
                                           .stable_id = 1u}};
    context->addFacetSetHandle(std::move(facet_handle));

    assembly::CutFacetSetHandle opposite_handle;
    opposite_handle.marker = marker;
    opposite_handle.name = "opposite-pressure-ghost-support";
    opposite_handle.side = geometry::CutIntegrationSide::Positive;
    context->addFacetSetHandle(std::move(opposite_handle));

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 0)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 1)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 3)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 4)));
    EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 5)));
    EXPECT_NE(log_output.find(
                  "support_mode=retained_cut_volume+cut_adjacent_facets"),
              std::string::npos);
    EXPECT_NE(log_output.find(
                  "active_support_cells_from_cut_adjacent_facets=1"),
              std::string::npos);
    EXPECT_NE(log_output.find("active_support_vertices=6"),
              std::string::npos);
    EXPECT_NE(log_output.find("inactive_vertices=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     CutAdjacentFacetSupportKeepsBothP2CellsActiveForGradientJump)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 54;
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    const auto shared_edge = findEdge(*mesh, 1, 4);
    const auto shared_facet = findInteriorFace(*mesh, 0, 1);
    ASSERT_GE(shared_edge, 0);
    ASSERT_GE(shared_facet, 0);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/2);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));
    ASSERT_NO_THROW(system.setup());

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = Real{0.25};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = Real{0.25};
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = Real{0.25};
    context->addGeneratedVolumeRule(marker, metadata, rule);

    assembly::CutFacetSetHandle facet_handle;
    facet_handle.marker = marker;
    facet_handle.name = "pressure-ghost-support";
    facet_handle.facets = {static_cast<MeshIndex>(shared_facet)};
    facet_handle.facet_metadata = {
        assembly::CutFacetSetFacetMetadata{.facet = static_cast<MeshIndex>(shared_facet),
                                           .first_cell = 0,
                                           .second_cell = 1,
                                           .stabilization_scale = Real{1.0},
                                           .stable_id = 1u}};
    context->addFacetSetHandle(std::move(facet_handle));

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    EXPECT_FALSE(system.constraints().isConstrained(
        edgeDof(system, pressure, shared_edge)));

    const auto& pressure_dofs = system.fieldDofHandler(pressure);
    const auto* entity = pressure_dofs.getEntityDofMap();
    ASSERT_NE(entity, nullptr);
    const auto active_cell_dofs = pressure_dofs.getCellDofs(0);
    const auto dry_cell_dofs = pressure_dofs.getCellDofs(1);
    const std::unordered_set<GlobalIndex> active_support(
        active_cell_dofs.begin(), active_cell_dofs.end());
    const auto offset = system.fieldDofOffset(pressure);

    std::size_t dry_only_dofs = 0u;
    for (const auto local_dof : dry_cell_dofs) {
        if (active_support.find(local_dof) != active_support.end()) {
            continue;
        }
        ++dry_only_dofs;
        EXPECT_FALSE(system.constraints().isConstrained(offset + local_dof));
    }
    EXPECT_GT(dry_only_dofs, 0u);

    const auto dry_cell_interior_dofs =
        entity->getCellInteriorDofs(/*cell_id=*/1);
    ASSERT_FALSE(dry_cell_interior_dofs.empty());
    for (const auto local_dof : dry_cell_interior_dofs) {
        EXPECT_FALSE(system.constraints().isConstrained(offset + local_dof));
    }

    EXPECT_NE(log_output.find(
                  "support_mode=retained_cut_volume+cut_adjacent_facets"),
              std::string::npos);
    EXPECT_NE(log_output.find(
                  "active_support_cells_from_cut_adjacent_facets=1"),
              std::string::npos);
    EXPECT_NE(log_output.find("inactive_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_cell_dofs=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     SmallCutAdjacentFacetSupportKeepsBothP3QuadCellsActiveForGradientJump)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 55;
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    const auto shared_edge = findEdge(*mesh, 1, 4);
    const auto shared_facet = findInteriorFace(*mesh, 0, 1);
    ASSERT_GE(shared_edge, 0);
    ASSERT_GE(shared_facet, 0);

    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/3);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));
    ASSERT_NO_THROW(system.setup());

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction =
        assembly::CutIntegrationContext::minGeneratedCutVolumeFraction() *
        Real{2.0};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = metadata.volume_fraction;
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = metadata.volume_fraction;
    context->addGeneratedVolumeRule(marker, metadata, rule);
    ASSERT_EQ(context->generatedPrunedVolumeRuleCount(), 0u);

    assembly::CutFacetSetHandle facet_handle;
    facet_handle.marker = marker;
    facet_handle.name = "pressure-ghost-support";
    facet_handle.facets = {static_cast<MeshIndex>(shared_facet)};
    facet_handle.facet_metadata = {
        assembly::CutFacetSetFacetMetadata{.facet = static_cast<MeshIndex>(shared_facet),
                                           .first_cell = 0,
                                           .second_cell = 1,
                                           .stabilization_scale = Real{1.0},
                                           .stable_id = 1u}};
    context->addFacetSetHandle(std::move(facet_handle));

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    const auto shared_edge_dofs = edgeDofs(system, pressure, shared_edge);
    ASSERT_FALSE(shared_edge_dofs.empty());
    for (const auto dof : shared_edge_dofs) {
        EXPECT_FALSE(system.constraints().isConstrained(dof));
    }

    const auto& pressure_dofs = system.fieldDofHandler(pressure);
    const auto* entity = pressure_dofs.getEntityDofMap();
    ASSERT_NE(entity, nullptr);
    const auto active_cell_dofs = pressure_dofs.getCellDofs(0);
    const auto dry_cell_dofs = pressure_dofs.getCellDofs(1);
    const std::unordered_set<GlobalIndex> active_support(
        active_cell_dofs.begin(), active_cell_dofs.end());
    const auto offset = system.fieldDofOffset(pressure);

    std::size_t dry_only_dofs = 0u;
    for (const auto local_dof : dry_cell_dofs) {
        if (active_support.find(local_dof) != active_support.end()) {
            continue;
        }
        ++dry_only_dofs;
        EXPECT_FALSE(system.constraints().isConstrained(offset + local_dof));
    }
    EXPECT_GT(dry_only_dofs, 0u);

    EXPECT_NE(log_output.find(
                  "support_mode=retained_cut_volume+cut_adjacent_facets"),
              std::string::npos);
    EXPECT_NE(log_output.find(
                  "active_support_cells_from_cut_adjacent_facets=1"),
              std::string::npos);
    EXPECT_NE(log_output.find("inactive_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_edge_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_cell_dofs=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     SmallCutAdjacentFacetSupportKeepsBothP3TetraCellsActiveForGradientJump)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 56;
    auto mesh = buildTwoTetraPairWithCutLeftCell();
    const auto shared_facet = findInteriorFace(*mesh, 0, 1);
    ASSERT_GE(shared_facet, 0);

    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/3);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));
    ASSERT_NO_THROW(system.setup());

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction =
        assembly::CutIntegrationContext::minGeneratedCutVolumeFraction() *
        Real{2.0};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = metadata.volume_fraction;
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = metadata.volume_fraction;
    context->addGeneratedVolumeRule(marker, metadata, rule);
    ASSERT_EQ(context->generatedPrunedVolumeRuleCount(), 0u);

    assembly::CutFacetSetHandle facet_handle;
    facet_handle.marker = marker;
    facet_handle.name = "pressure-ghost-support";
    facet_handle.facets = {static_cast<MeshIndex>(shared_facet)};
    facet_handle.facet_metadata = {
        assembly::CutFacetSetFacetMetadata{.facet = static_cast<MeshIndex>(shared_facet),
                                           .first_cell = 0,
                                           .second_cell = 1,
                                           .stabilization_scale = Real{1.0},
                                           .stable_id = 1u}};
    context->addFacetSetHandle(std::move(facet_handle));

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    const auto shared_face_dofs = faceDofs(system, pressure, shared_facet);
    ASSERT_FALSE(shared_face_dofs.empty());
    for (const auto dof : shared_face_dofs) {
        EXPECT_FALSE(system.constraints().isConstrained(dof));
    }

    const auto& pressure_dofs = system.fieldDofHandler(pressure);
    const auto* entity = pressure_dofs.getEntityDofMap();
    ASSERT_NE(entity, nullptr);
    const auto active_cell_dofs = pressure_dofs.getCellDofs(0);
    const auto dry_cell_dofs = pressure_dofs.getCellDofs(1);
    const std::unordered_set<GlobalIndex> active_support(
        active_cell_dofs.begin(), active_cell_dofs.end());
    const auto offset = system.fieldDofOffset(pressure);

    std::size_t dry_only_dofs = 0u;
    for (const auto local_dof : dry_cell_dofs) {
        if (active_support.find(local_dof) != active_support.end()) {
            continue;
        }
        ++dry_only_dofs;
        EXPECT_FALSE(system.constraints().isConstrained(offset + local_dof));
    }
    EXPECT_EQ(dry_only_dofs, 10u);
    EXPECT_TRUE(entity->getCellInteriorDofs(/*cell_id=*/1).empty());

    EXPECT_NE(log_output.find(
                  "support_mode=retained_cut_volume+cut_adjacent_facets"),
              std::string::npos);
    EXPECT_NE(log_output.find(
                  "active_support_cells_from_cut_adjacent_facets=1"),
              std::string::npos);
    EXPECT_NE(log_output.find("active_support_face_dofs=7"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_edge_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_face_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_cell_dofs=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     PrunedCutAdjacentFacetSupportDoesNotKeepP3QuadSharedEdgeTraceDofsActive)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 57;
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    const auto shared_edge = findEdge(*mesh, 1, 4);
    const auto shared_facet = findInteriorFace(*mesh, 0, 1);
    ASSERT_GE(shared_edge, 0);
    ASSERT_GE(shared_facet, 0);

    const auto phi_handle =
        MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    for (std::size_t i = 0; i < 6u; ++i) {
        phi[i] = 1.0;
    }

    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/3);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));
    ASSERT_NO_THROW(system.setup());

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction =
        assembly::CutIntegrationContext::minGeneratedCutVolumeFraction() *
        Real{0.5};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = metadata.volume_fraction;
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = metadata.volume_fraction;
    context->addGeneratedVolumeRule(marker, metadata, rule);
    ASSERT_EQ(context->generatedPrunedVolumeRuleCount(), 1u);
    ASSERT_FALSE(context->hasGeneratedVolumeMarker(marker));

    assembly::CutFacetSetHandle facet_handle;
    facet_handle.marker = marker;
    facet_handle.name = "pressure-ghost-support";
    facet_handle.facets = {static_cast<MeshIndex>(shared_facet)};
    facet_handle.facet_metadata = {
        assembly::CutFacetSetFacetMetadata{.facet = static_cast<MeshIndex>(shared_facet),
                                           .first_cell = 0,
                                           .second_cell = 1,
                                           .stabilization_scale = Real{1.0},
                                           .stable_id = 1u}};
    context->addFacetSetHandle(std::move(facet_handle));

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    EXPECT_TRUE(system.constraints().isConstrained(
        vertexDof(system, pressure, 1)));
    EXPECT_TRUE(system.constraints().isConstrained(
        vertexDof(system, pressure, 4)));
    const auto shared_edge_dofs = edgeDofs(system, pressure, shared_edge);
    ASSERT_EQ(shared_edge_dofs.size(), 2u);
    for (const auto dof : shared_edge_dofs) {
        EXPECT_TRUE(system.constraints().isConstrained(dof));
    }

    const auto& pressure_dofs = system.fieldDofHandler(pressure);
    const auto* entity = pressure_dofs.getEntityDofMap();
    ASSERT_NE(entity, nullptr);
    const auto offset = system.fieldDofOffset(pressure);
    for (const auto local_dof : entity->getCellInteriorDofs(/*cell_id=*/0)) {
        EXPECT_TRUE(system.constraints().isConstrained(offset + local_dof));
    }
    for (const auto local_dof : entity->getCellInteriorDofs(/*cell_id=*/1)) {
        EXPECT_TRUE(system.constraints().isConstrained(offset + local_dof));
    }

    EXPECT_NE(log_output.find(
                  "support_mode=cell_patch+cut_adjacent_facets_skipped_no_retained_volume"),
              std::string::npos);
    EXPECT_NE(log_output.find(
                  "active_support_cells_from_cut_adjacent_facets=0"),
              std::string::npos);
    EXPECT_NE(log_output.find("active_support_vertex_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_edge_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_cell_dofs=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     PrunedCutAdjacentFacetSupportDoesNotKeepP3TetraSharedFaceTraceDofsActive)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 58;
    auto mesh = buildTwoTetraPairWithCutLeftCell();
    const auto shared_facet = findInteriorFace(*mesh, 0, 1);
    const auto shared_edge_01 = findEdge(*mesh, 0, 1);
    const auto shared_edge_12 = findEdge(*mesh, 1, 2);
    const auto shared_edge_20 = findEdge(*mesh, 2, 0);
    ASSERT_GE(shared_facet, 0);
    ASSERT_GE(shared_edge_01, 0);
    ASSERT_GE(shared_edge_12, 0);
    ASSERT_GE(shared_edge_20, 0);

    const auto phi_handle =
        MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    for (std::size_t i = 0; i < 5u; ++i) {
        phi[i] = 1.0;
    }

    auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/3);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));
    ASSERT_NO_THROW(system.setup());

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction =
        assembly::CutIntegrationContext::minGeneratedCutVolumeFraction() *
        Real{0.5};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = metadata.volume_fraction;
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = metadata.volume_fraction;
    context->addGeneratedVolumeRule(marker, metadata, rule);
    ASSERT_EQ(context->generatedPrunedVolumeRuleCount(), 1u);
    ASSERT_FALSE(context->hasGeneratedVolumeMarker(marker));

    assembly::CutFacetSetHandle facet_handle;
    facet_handle.marker = marker;
    facet_handle.name = "pressure-ghost-support";
    facet_handle.facets = {static_cast<MeshIndex>(shared_facet)};
    facet_handle.facet_metadata = {
        assembly::CutFacetSetFacetMetadata{.facet = static_cast<MeshIndex>(shared_facet),
                                           .first_cell = 0,
                                           .second_cell = 1,
                                           .stabilization_scale = Real{1.0},
                                           .stable_id = 1u}};
    context->addFacetSetHandle(std::move(facet_handle));

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    for (const auto vertex : {0, 1, 2}) {
        EXPECT_TRUE(system.constraints().isConstrained(
            vertexDof(system, pressure, vertex)));
    }

    for (const auto edge : {shared_edge_01, shared_edge_12, shared_edge_20}) {
        const auto shared_edge_dofs = edgeDofs(system, pressure, edge);
        ASSERT_EQ(shared_edge_dofs.size(), 2u);
        for (const auto dof : shared_edge_dofs) {
            EXPECT_TRUE(system.constraints().isConstrained(dof));
        }
    }

    const auto shared_face_dofs = faceDofs(system, pressure, shared_facet);
    ASSERT_EQ(shared_face_dofs.size(), 1u);
    for (const auto dof : shared_face_dofs) {
        EXPECT_TRUE(system.constraints().isConstrained(dof));
    }

    const auto* entity = system.fieldDofHandler(pressure).getEntityDofMap();
    ASSERT_NE(entity, nullptr);
    const std::unordered_set<GlobalIndex> active_support;
    EXPECT_EQ(expectInactiveEdgeDofsConstrained(system, pressure, active_support),
              18u);
    EXPECT_EQ(expectInactiveFaceDofsConstrained(system, pressure, active_support),
              7u);

    EXPECT_NE(log_output.find(
                  "support_mode=cell_patch+cut_adjacent_facets_skipped_no_retained_volume"),
              std::string::npos);
    EXPECT_NE(log_output.find(
                  "active_support_cells_from_cut_adjacent_facets=0"),
              std::string::npos);
    EXPECT_NE(log_output.find("active_support_vertex_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_edge_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_face_dofs=0"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_cell_dofs=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     ConstrainsHigherOrderDofsWithoutActiveCellSupport)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/2);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.setup());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    const auto& pressure_dofs = system.fieldDofHandler(pressure);
    const auto offset = system.fieldDofOffset(pressure);
    const auto active_cell_dofs = pressure_dofs.getCellDofs(0);
    const auto dry_cell_dofs = pressure_dofs.getCellDofs(1);
    ASSERT_FALSE(active_cell_dofs.empty());
    ASSERT_FALSE(dry_cell_dofs.empty());

    std::unordered_set<GlobalIndex> active_support(
        active_cell_dofs.begin(), active_cell_dofs.end());
    for (const auto local_dof : active_cell_dofs) {
        EXPECT_FALSE(system.constraints().isConstrained(offset + local_dof));
    }

    std::size_t dry_only_dofs = 0u;
    for (const auto local_dof : dry_cell_dofs) {
        if (active_support.find(local_dof) != active_support.end()) {
            continue;
        }
        ++dry_only_dofs;
        EXPECT_TRUE(system.constraints().isConstrained(offset + local_dof));
    }
    EXPECT_GT(dry_only_dofs, 0u);

    const auto shared_edge = findEdge(*mesh, 1, 4);
    ASSERT_GE(shared_edge, 0);
    EXPECT_FALSE(system.constraints().isConstrained(
        edgeDof(system, pressure, shared_edge)));
    EXPECT_EQ(expectInactiveEdgeDofsConstrained(system, pressure, active_support),
              3u);

    EXPECT_NE(log_output.find("active_support_edge_dofs=4"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_cell_dofs=1"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_edge_dofs=3"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_cell_dofs=1"), std::string::npos);
    EXPECT_NE(log_output.find("constrained_owned_edge_dofs=3"), std::string::npos);
    EXPECT_NE(log_output.find("constrained_owned_cell_dofs=1"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_face_dofs=0"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     RetainedCutVolumeSupportKeepsSharedP2EdgeDofActive)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    constexpr int marker = 52;
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    const auto phi_handle =
        MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
    auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
    ASSERT_NE(phi, nullptr);
    phi[2] = -1.0;
    phi[5] = -1.0;

    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/2);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0},
            marker));

    ASSERT_NO_THROW(system.setup());
    const auto shared_edge = findEdge(*mesh, 1, 4);
    ASSERT_GE(shared_edge, 0);
    EXPECT_FALSE(system.constraints().isConstrained(
        edgeDof(system, pressure, shared_edge)));

    auto context = std::make_shared<assembly::CutIntegrationContext>();
    assembly::CutCellAssemblyMetadata metadata{};
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.side = geometry::CutIntegrationSide::Negative;
    metadata.volume_fraction = Real{0.25};
    geometry::CutQuadratureRule rule{};
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.measure = Real{0.25};
    rule.parent_measure = Real{1.0};
    rule.volume_fraction = Real{0.25};
    context->addGeneratedVolumeRule(marker, metadata, rule);
    auto pruned_metadata = metadata;
    pruned_metadata.cell = 1;
    pruned_metadata.parent_entity = 1;
    pruned_metadata.volume_fraction =
        assembly::CutIntegrationContext::minGeneratedCutVolumeFraction() *
        Real{0.5};
    auto pruned_rule = rule;
    pruned_rule.measure = pruned_metadata.volume_fraction;
    pruned_rule.volume_fraction = pruned_metadata.volume_fraction;
    context->addGeneratedVolumeRule(marker, pruned_metadata, pruned_rule);

    system.setCutIntegrationContext(std::move(context));
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(system.rebuildConstraintState());
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    EXPECT_FALSE(system.constraints().isConstrained(
        edgeDof(system, pressure, shared_edge)));
    const auto active_cell_dofs = system.fieldDofHandler(pressure).getCellDofs(0);
    const std::unordered_set<GlobalIndex> active_support(
        active_cell_dofs.begin(), active_cell_dofs.end());
    EXPECT_EQ(expectInactiveEdgeDofsConstrained(system, pressure, active_support),
              3u);
    EXPECT_NE(log_output.find("support_mode=retained_cut_volume"), std::string::npos);
    EXPECT_NE(log_output.find("active_support_edge_dofs=4"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_edge_dofs=3"), std::string::npos);
    EXPECT_NE(log_output.find("inactive_cell_dofs=1"), std::string::npos);
#endif
}

TEST(LevelSetActiveSideVertexDirichletConstraint,
     ConstrainedHighOrderDryPressureRowsAssembleIdentityDiagonal)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    auto mesh = buildTwoQuadStripWithCutLeftCell();
    auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/2);

    systems::FESystem system(mesh);
    const auto pressure = system.addField(
        systems::FieldSpec{.name = "p", .space = space, .components = 1});
    system.addOperator("pressure");
    system.addCellKernel(
        "pressure",
        pressure,
        std::make_shared<assembly::MassKernel>(1.0));
    system.addSystemConstraint(
        std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
            pressure,
            "phi",
            LevelSetConstraintSide::Negative,
            Real{0.0},
            Real{0.0}));

    systems::SetupOptions setup_options;
    setup_options.sparsity_options.ensure_diagonal = false;
    ASSERT_NO_THROW(system.setup(setup_options));

    const auto& pressure_dofs = system.fieldDofHandler(pressure);
    const auto offset = system.fieldDofOffset(pressure);
    const auto active_cell_dofs = pressure_dofs.getCellDofs(0);
    const std::unordered_set<GlobalIndex> active_support(
        active_cell_dofs.begin(), active_cell_dofs.end());

    std::vector<GlobalIndex> constrained_dry_pressure_dofs;
    for (GlobalIndex local_dof = 0; local_dof < pressure_dofs.getNumDofs();
         ++local_dof) {
        if (active_support.find(local_dof) != active_support.end()) {
            continue;
        }
        const auto global_dof = offset + local_dof;
        ASSERT_TRUE(system.constraints().isConstrained(global_dof));
        constrained_dry_pressure_dofs.push_back(global_dof);
    }
    ASSERT_FALSE(constrained_dry_pressure_dofs.empty());

    const auto& pressure_pattern = system.sparsity("pressure");
    for (const auto global_dof : constrained_dry_pressure_dofs) {
        EXPECT_TRUE(pressure_pattern.hasDiagonal(global_dof))
            << "missing constrained dry pressure diagonal for DOF " << global_dof;
    }

    assembly::DenseMatrixView matrix(system.dofHandler().getNumDofs());
    matrix.zero();
    systems::SystemStateView state;
    systems::AssemblyRequest request;
    request.op = "pressure";
    request.want_matrix = true;
    ASSERT_NO_THROW((void)system.assemble(request, state, &matrix, nullptr));

    expectRowsAreIdentity(matrix, constrained_dry_pressure_dofs);
#endif
}


namespace {

// Constraint that adds nothing but declares a structural dependency on the
// values of every mesh field (no scope).
class UnscopedFieldValueDependency final : public ISystemConstraint {
public:
    void apply(const systems::FESystem&, AffineConstraints&) override {}
    bool updateValues(const systems::FESystem&, AffineConstraints&, double, double) override
    {
        return false;
    }
    [[nodiscard]] bool isTimeDependent() const noexcept override { return false; }
    [[nodiscard]] ConstraintDependencyDeclaration dependencyDeclaration() const override
    {
        auto out = ISystemConstraint::dependencyDeclaration();
        out.structural.mesh_field_values = true;
        return out;
    }
    [[nodiscard]] systems::SetupStorageRequirements storageRequirements() const noexcept override
    {
        return {};
    }
};

} // namespace

TEST(LevelSetActiveSideVertexDirichletConstraint,
     OnlyLevelSetFieldValuesMakeTheConstraintStateStale)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
    GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
    for (const bool with_unscoped_constraint : {false, true}) {
        SCOPED_TRACE(with_unscoped_constraint ? "with unscoped constraint"
                                              : "level-set constraint only");
        auto mesh = buildTwoQuadStripWithCutLeftCell();
        // An unrelated vertex field (as written for output), attached before
        // setup so that only its values change afterwards.
        const auto output_handle = MeshFields::attach_field(
            mesh->local_mesh(), EntityKind::Vertex, "output_values",
            FieldScalarType::Float64, 1);
        auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);

        systems::FESystem system(mesh);
        const auto pressure = system.addField(
            systems::FieldSpec{.name = "p", .space = space, .components = 1});
        system.addOperator("pressure");
        system.addSystemConstraint(
            std::make_unique<LevelSetActiveSideVertexDirichletConstraint>(
                pressure, "phi", LevelSetConstraintSide::Negative, Real{0.0}, Real{0.0}));
        if (with_unscoped_constraint) {
            system.addSystemConstraint(std::make_unique<UnscopedFieldValueDependency>());
        }
        ASSERT_NO_THROW(system.setup());
        EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());

        auto* output = MeshFields::field_data_as<real_t>(mesh->local_mesh(), output_handle);
        ASSERT_NE(output, nullptr);
        output[0] = 42.0;
        output[3] = -7.0;
        EXPECT_EQ(system.constraintStateStaleForCurrentRevisions(), with_unscoped_constraint);
        const auto refresh = system.refreshConstraintStateForCurrentRevisions(
            /*time=*/0.0, /*dt=*/0.0, /*allow_structural_rebuild=*/true);
        EXPECT_EQ(refresh.structural_rebuild, with_unscoped_constraint);
        EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());

        // The level-set field itself still invalidates the constraint state.
        const auto phi_handle =
            MeshFields::get_field_handle(mesh->local_mesh(), EntityKind::Vertex, "phi");
        auto* phi = MeshFields::field_data_as<real_t>(mesh->local_mesh(), phi_handle);
        ASSERT_NE(phi, nullptr);
        phi[2] = -1.0;
        phi[5] = -1.0;
        EXPECT_TRUE(system.constraintStateStaleForCurrentRevisions());
        const auto phi_refresh = system.refreshConstraintStateForCurrentRevisions(
            /*time=*/0.0, /*dt=*/0.0, /*allow_structural_rebuild=*/true);
        EXPECT_TRUE(phi_refresh.structural_rebuild);
        EXPECT_FALSE(system.constraintStateStaleForCurrentRevisions());
        EXPECT_FALSE(system.constraints().isConstrained(vertexDof(system, pressure, 2)));
    }
#endif
}

} // namespace test
} // namespace constraints
} // namespace FE
} // namespace svmp
