#include "LevelSet/LevelSetConservativePhaseState.h"

#include "Assembly/Assembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "LevelSet/LevelSetInterfaceLifecycle.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/SystemSetup.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace level_set = svmp::FE::level_set;

class SingleCellPhaseStateMesh final
    : public FE::assembly::IMeshAccess {
public:
    using FE::assembly::IMeshAccess::getCellCoordinates;

    SingleCellPhaseStateMesh(
        FE::ElementType type,
        int dimension,
        std::vector<std::array<FE::Real, 3>> coordinates)
        : type_(type),
          dimension_(dimension),
          coordinates_(std::move(coordinates))
    {
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override
    {
        return static_cast<FE::GlobalIndex>(coordinates_.size());
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override
    {
        return 0;
    }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override
    {
        return 0;
    }
    [[nodiscard]] int dimension() const override { return dimension_; }
    [[nodiscard]] bool revisionTrackingAvailable() const override
    {
        return true;
    }
    [[nodiscard]] std::uint64_t geometryRevision() const override
    {
        return 3u;
    }
    [[nodiscard]] std::uint64_t topologyRevision() const override
    {
        return 5u;
    }
    [[nodiscard]] std::uint64_t ownershipRevision() const override
    {
        return 7u;
    }
    [[nodiscard]] std::uint64_t numberingRevision() const override
    {
        return 11u;
    }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex cell) const override
    {
        return cell == 0;
    }
    [[nodiscard]] FE::ElementType getCellType(
        FE::GlobalIndex /*cell*/) const override
    {
        return type_;
    }
    void getCellNodes(FE::GlobalIndex /*cell*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        nodes.resize(coordinates_.size());
        for (std::size_t i = 0; i < coordinates_.size(); ++i) {
            nodes[i] = static_cast<FE::GlobalIndex>(i);
        }
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node) const override
    {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        FE::GlobalIndex /*cell*/,
        std::vector<std::array<FE::Real, 3>>& coordinates) const override
    {
        coordinates.assign(coordinates_.begin(), coordinates_.end());
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face*/, FE::GlobalIndex /*cell*/) const override
    {
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceMarker(
        FE::GlobalIndex /*face*/) const override
    {
        return -1;
    }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face*/) const override
    {
        return {0, 0};
    }
    void forEachCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }
    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }
    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex,
                           FE::GlobalIndex)> /*callback*/) const override
    {
    }

private:
    FE::ElementType type_{FE::ElementType::Unknown};
    int dimension_{0};
    std::vector<std::array<FE::Real, 3>> coordinates_{};
};

[[nodiscard]] FE::systems::SetupInputs phaseStateSetupInputs(
    std::size_t node_count,
    int dimension)
{
    FE::dofs::MeshTopologyInfo topology;
    topology.n_cells = 1;
    topology.n_vertices = static_cast<FE::GlobalIndex>(node_count);
    topology.dim = dimension;
    topology.cell2vertex_offsets = {
        0, static_cast<FE::MeshOffset>(node_count)};
    topology.cell2vertex_data.resize(node_count);
    topology.vertex_gids.resize(node_count);
    for (std::size_t i = 0; i < node_count; ++i) {
        topology.cell2vertex_data[i] = static_cast<FE::MeshIndex>(i);
        topology.vertex_gids[i] = static_cast<FE::dofs::gid_t>(i);
    }
    topology.cell_gids = {0};
    topology.cell_owner_ranks = {0};
    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topology);
    return inputs;
}

struct PhaseStateFixture {
    static constexpr int interface_marker = 8123;

    std::shared_ptr<SingleCellPhaseStateMesh> mesh;
    FE::systems::FESystem system;
    FE::FieldId indicator{FE::INVALID_FIELD_ID};
    FE::FieldId phi{FE::INVALID_FIELD_ID};
    std::vector<FE::Real> solution{};

    PhaseStateFixture()
        : PhaseStateFixture(
              FE::ElementType::Triangle3,
              /*dimension=*/2,
              {{0.0, 0.0, 0.0},
               {1.0, 0.0, 0.0},
               {0.0, 1.0, 0.0}},
              {-0.25, 0.75, 0.75})
    {
    }

    PhaseStateFixture(
        FE::ElementType type,
        int dimension,
        std::vector<std::array<FE::Real, 3>> coordinates,
        std::vector<FE::Real> phi_values)
        : mesh(std::make_shared<SingleCellPhaseStateMesh>(
              type, dimension, std::move(coordinates))),
          system(mesh)
    {
        if (phi_values.size() !=
            static_cast<std::size_t>(mesh->numVertices())) {
            throw std::invalid_argument(
                "phase-state fixture requires one level-set value per vertex");
        }
        const auto space = std::make_shared<FE::spaces::H1Space>(
            type, /*order=*/1);
        indicator = system.addField(FE::systems::FieldSpec{
            .name = "liquid_indicator",
            .space = space,
            .components = 1,
        });
        phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = space,
            .components = 1,
        });
        system.setup({}, phaseStateSetupInputs(
                             static_cast<std::size_t>(mesh->numVertices()),
                             dimension));
        solution.assign(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()),
            FE::Real{0.0});
        const auto phi_offset = static_cast<std::size_t>(
            system.fieldDofOffset(phi));
        const auto phi_dofs = system.fieldDofHandler(phi).getCellDofs(0);
        for (std::size_t i = 0; i < phi_dofs.size(); ++i) {
            solution[phi_offset +
                     static_cast<std::size_t>(phi_dofs[i])] = phi_values[i];
        }

        installCutContext();
    }

    void setPhiValues(std::span<const FE::Real> values)
    {
        const auto phi_offset = static_cast<std::size_t>(
            system.fieldDofOffset(phi));
        const auto phi_dofs = system.fieldDofHandler(phi).getCellDofs(0);
        if (values.size() != phi_dofs.size()) {
            throw std::invalid_argument(
                "phase-state fixture received an incompatible level-set slice");
        }
        for (std::size_t i = 0; i < phi_dofs.size(); ++i) {
            solution[phi_offset +
                     static_cast<std::size_t>(phi_dofs[i])] = values[i];
        }
        installCutContext();
    }

    [[nodiscard]] std::vector<FE::Real> phiValues() const
    {
        const auto phi_offset = static_cast<std::size_t>(
            system.fieldDofOffset(phi));
        const auto count = static_cast<std::size_t>(
            system.fieldDofHandler(phi).getNumDofs());
        return std::vector<FE::Real>(
            solution.begin() + static_cast<std::ptrdiff_t>(phi_offset),
            solution.begin() +
                static_cast<std::ptrdiff_t>(phi_offset + count));
    }

private:
    void installCutContext()
    {

        level_set::LevelSetGeneratedInterfaceOptions options;
        options.level_set_field_name = "phi";
        options.domain_id = "phase_state_projection";
        options.requested_interface_marker = interface_marker;
        options.interface_quadrature_order = 2;
        options.volume_quadrature_order = 2;
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto generated = lifecycle.build(system, options, solution);
        if (!generated.success) {
            throw std::runtime_error(generated.diagnostic);
        }
        auto context =
            std::make_shared<FE::assembly::CutIntegrationContext>();
        context->addGeneratedInterfaceDomain(generated.domain);
        system.setCutIntegrationContext(std::move(context));
    }
};

TEST(LevelSetConservativePhaseState,
     ProjectsExactRetainedMomentsAndComplementOnACutTriangle)
{
    PhaseStateFixture fixture;
    const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(
        fixture.system, fixture.indicator);
    ASSERT_TRUE(graph.success) << graph.diagnostic;

    level_set::LevelSetP1PhaseProjectionOptions negative_options;
    negative_options.interface_marker =
        PhaseStateFixture::interface_marker;
    const auto negative =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, negative_options);
    ASSERT_TRUE(negative.success) << negative.diagnostic;
    EXPECT_TRUE(negative.phase_bounds_satisfied);
    EXPECT_TRUE(negative.rule_moment_closure_satisfied);
    EXPECT_TRUE(negative.global_measure_closure_satisfied);
    EXPECT_TRUE(negative.complement_bounds_satisfied);
    EXPECT_EQ(negative.owned_rules, 1u);
    EXPECT_GT(negative.quadrature_points, 0u);
    EXPECT_GT(negative.cut_context_revision, 0u);
    EXPECT_GT(negative.source_value_revision, 0u);
    EXPECT_NEAR(negative.retained_active_measure, 1.0 / 32.0,
                2.0e-14);
    EXPECT_NEAR(negative.projected_active_measure, 1.0 / 32.0,
                2.0e-14);
    ASSERT_EQ(negative.phase_indicator.size(), 3u);
    EXPECT_NEAR(negative.phase_indicator[0], 5.0 / 32.0,
                2.0e-14);
    EXPECT_NEAR(negative.phase_indicator[1], 1.0 / 64.0,
                2.0e-14);
    EXPECT_NEAR(negative.phase_indicator[2], 1.0 / 64.0,
                2.0e-14);

    auto positive_options = negative_options;
    positive_options.active_side =
        FE::geometry::CutIntegrationSide::Positive;
    const auto positive =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, positive_options);
    ASSERT_TRUE(positive.success) << positive.diagnostic;
    EXPECT_NEAR(positive.retained_active_measure, 15.0 / 32.0,
                2.0e-14);
    ASSERT_EQ(positive.phase_indicator.size(), 3u);
    for (std::size_t i = 0; i < negative.phase_indicator.size(); ++i) {
        EXPECT_NEAR(negative.phase_indicator[i] +
                        positive.phase_indicator[i],
                    1.0, 3.0e-14);
        EXPECT_NEAR(negative.active_phase_mass[i] +
                        positive.active_phase_mass[i],
                    graph.lumped_control_volume[i], 3.0e-14);
    }
    EXPECT_NEAR(negative.retained_active_measure +
                    positive.retained_active_measure,
                graph.physical_measure, 3.0e-14);
}

TEST(LevelSetConservativePhaseState,
     RejectsMissingCutProvenanceAndAStaleGraph)
{
    PhaseStateFixture fixture;
    const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(
        fixture.system, fixture.indicator);
    ASSERT_TRUE(graph.success) << graph.diagnostic;

    level_set::LevelSetP1PhaseProjectionOptions options;
    options.interface_marker = 99;
    const auto missing =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, options);
    EXPECT_FALSE(missing.success);
    EXPECT_NE(missing.diagnostic.find("authoritative"), std::string::npos);

    options.interface_marker = PhaseStateFixture::interface_marker;
    auto stale_graph = graph;
    ++stale_graph.geometry_revision;
    const auto stale =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, stale_graph, options);
    EXPECT_FALSE(stale.success);
    EXPECT_NE(stale.diagnostic.find("does not match"), std::string::npos);
}

TEST(LevelSetConservativePhaseState,
     UsesPointwiseGeometryAndClosesComplementOnADistortedQuadrilateral)
{
    PhaseStateFixture fixture(
        FE::ElementType::Quad4,
        /*dimension=*/2,
        {{0.0, 0.0, 0.0},
         {2.0, 0.0, 0.0},
         {1.7, 1.2, 0.0},
         {-0.2, 0.8, 0.0}},
        {-1.0, 1.0, 1.0, -1.0});
    const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(
        fixture.system, fixture.indicator);
    ASSERT_TRUE(graph.success) << graph.diagnostic;

    level_set::LevelSetP1PhaseProjectionOptions options;
    options.interface_marker = PhaseStateFixture::interface_marker;
    const auto negative =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, options);
    ASSERT_TRUE(negative.success) << negative.diagnostic;
    options.active_side = FE::geometry::CutIntegrationSide::Positive;
    const auto positive =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, options);
    ASSERT_TRUE(positive.success) << positive.diagnostic;

    EXPECT_GT(negative.retained_active_measure, 0.0);
    EXPECT_GT(positive.retained_active_measure, 0.0);
    EXPECT_NEAR(negative.retained_active_measure +
                    positive.retained_active_measure,
                graph.physical_measure, 2.0e-13);
    ASSERT_EQ(negative.phase_indicator.size(), graph.nodes);
    ASSERT_EQ(positive.phase_indicator.size(), graph.nodes);
    for (std::size_t i = 0; i < graph.nodes; ++i) {
        EXPECT_GE(negative.phase_indicator[i], 0.0);
        EXPECT_LE(negative.phase_indicator[i], 1.0);
        EXPECT_NEAR(negative.phase_indicator[i] +
                        positive.phase_indicator[i],
                    1.0, 2.0e-13);
        EXPECT_NEAR(negative.active_phase_mass[i] +
                        positive.active_phase_mass[i],
                    graph.lumped_control_volume[i], 2.0e-13);
    }
}

TEST(LevelSetConservativePhaseState,
     InterfaceSensitivityMatchesFiniteDifferencesAndItsScalingNullMode)
{
    PhaseStateFixture fixture;
    const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(
        fixture.system, fixture.indicator);
    ASSERT_TRUE(graph.success) << graph.diagnostic;

    level_set::LevelSetP1PhaseProjectionOptions options;
    options.interface_marker = PhaseStateFixture::interface_marker;
    const auto baseline =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, options);
    ASSERT_TRUE(baseline.success) << baseline.diagnostic;
    const auto sensitivity =
        level_set::buildLevelSetP1PhaseGeometrySensitivity(
            fixture.system,
            fixture.phi,
            fixture.indicator,
            graph,
            options,
            fixture.solution);
    ASSERT_TRUE(sensitivity.success) << sensitivity.diagnostic;
    EXPECT_TRUE(sensitivity.field_layouts_identical);
    EXPECT_TRUE(sensitivity.level_set_null_space_satisfied);
    EXPECT_TRUE(sensitivity.positive_diagonal_satisfied);
    EXPECT_EQ(sensitivity.nodes, 3u);
    EXPECT_EQ(sensitivity.active_nodes, 3u);
    EXPECT_EQ(sensitivity.owned_rules, 1u);
    EXPECT_GT(sensitivity.quadrature_points, 0u);
    EXPECT_NEAR(sensitivity.interface_measure, std::sqrt(0.125),
                2.0e-14);
    EXPECT_NEAR(sensitivity.minimum_level_set_gradient, std::sqrt(2.0),
                2.0e-14);
    EXPECT_NEAR(sensitivity.minimum_cell_node_distance, 1.0,
                2.0e-14);
    EXPECT_LT(sensitivity.maximum_level_set_null_residual, 2.0e-14);

    std::vector<std::vector<FE::Real>> matrix(
        graph.nodes, std::vector<FE::Real>(graph.nodes, FE::Real{0.0}));
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        matrix[node][node] = sensitivity.diagonal[node];
    }
    for (const auto& edge : sensitivity.edges) {
        const auto first = static_cast<std::size_t>(edge.first_node);
        const auto second = static_cast<std::size_t>(edge.second_node);
        matrix[first][second] = edge.coefficient;
        matrix[second][first] = edge.coefficient;
    }
    const auto baseline_phi = fixture.phiValues();
    for (std::size_t column = 0u; column < graph.nodes; ++column) {
        auto perturbed_phi = baseline_phi;
        constexpr FE::Real epsilon = 1.0e-6;
        perturbed_phi[column] += epsilon;
        fixture.setPhiValues(perturbed_phi);
        const auto perturbed =
            level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
                fixture.system, fixture.indicator, graph, options);
        ASSERT_TRUE(perturbed.success) << perturbed.diagnostic;
        for (std::size_t row = 0u; row < graph.nodes; ++row) {
            const FE::Real finite_difference =
                (perturbed.active_phase_mass[row] -
                 baseline.active_phase_mass[row]) /
                epsilon;
            EXPECT_NEAR(finite_difference, -matrix[row][column],
                        8.0e-7);
        }
        fixture.setPhiValues(baseline_phi);
    }
}

TEST(LevelSetConservativePhaseState, ScalingNullModeIsTheLevelSetRelativeToItsIsovalue)
{
    // The same geometry stated as phi + 3 with the isovalue 3.  Its scaling
    // null mode is (phi + 3) - 3; projecting the raw values instead distorts
    // a realizable target.
    PhaseStateFixture fixture;
    const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(fixture.system, fixture.indicator);
    ASSERT_TRUE(graph.success) << graph.diagnostic;
    level_set::LevelSetP1PhaseProjectionOptions options;
    options.interface_marker = PhaseStateFixture::interface_marker;
    const auto projection = level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
        fixture.system, fixture.indicator, graph, options);
    ASSERT_TRUE(projection.success) << projection.diagnostic;
    const auto sensitivity = level_set::buildLevelSetP1PhaseGeometrySensitivity(
        fixture.system, fixture.phi, fixture.indicator, graph, options, fixture.solution);
    ASSERT_TRUE(sensitivity.success) << sensitivity.diagnostic;
    const auto phi = fixture.phiValues();
    // A realizable target: the response to an increment orthogonal to phi.
    std::vector<FE::Real> increment{0.02, -0.01, 0.015};
    FE::Real along = 0.0;
    FE::Real norm2 = 0.0;
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        along += increment[node] * phi[node];
        norm2 += phi[node] * phi[node];
    }
    for (std::size_t node = 0u; node < graph.nodes; ++node) increment[node] -= along / norm2 * phi[node];
    auto target = projection.active_phase_mass;
    for (std::size_t node = 0u; node < graph.nodes; ++node) target[node] -= sensitivity.diagonal[node] * increment[node];
    for (const auto& edge : sensitivity.edges) {
        const auto first = static_cast<std::size_t>(edge.first_node);
        const auto second = static_cast<std::size_t>(edge.second_node);
        target[first] -= edge.coefficient * increment[second];
        target[second] -= edge.coefficient * increment[first];
    }
    std::vector<FE::Real> shifted = phi;
    for (auto& value : shifted) value += 3.0;
    // Projected along the raw values the update misses the target's own
    // increment (or is refused).
    const auto raw = level_set::solveLevelSetP1PhaseGeometryCorrection(
        sensitivity, FE::geometry::CutIntegrationSide::Negative, shifted,
        projection.active_phase_mass, target, {});
    FE::Real raw_error = raw.success ? 0.0 : 1.0;
    for (std::size_t node = 0u; raw.success && node < graph.nodes; ++node) {
        raw_error = std::max(raw_error, std::abs(raw.level_set_increment[node] - increment[node]));
    }
    EXPECT_GT(raw_error, 1.0e-4);
    level_set::LevelSetP1PhaseGeometryCorrectionOptions signed_options;
    signed_options.isovalue = 3.0;
    const auto correction = level_set::solveLevelSetP1PhaseGeometryCorrection(
        sensitivity, FE::geometry::CutIntegrationSide::Negative, shifted,
        projection.active_phase_mass, target, signed_options);
    ASSERT_TRUE(correction.success) << correction.diagnostic;
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        EXPECT_NEAR(correction.level_set_increment[node], increment[node], 2.0e-11);
    }
}

// A moment mismatch at a node without interface support cannot be changed by
// a shape update.  Below the caller's moment tolerance it must not refuse the
// correction of the supported nodes; by default the gate is the much tighter
// invariant tolerance.
TEST(LevelSetConservativePhaseState, InactiveMismatchBelowTheCallersToleranceDoesNotRefuseTheCorrection)
{
    level_set::LevelSetP1PhaseGeometrySensitivityResult sensitivity;
    sensitivity.success = true;
    sensitivity.nodes = 3u;
    sensitivity.diagonal = {2.0, 2.0, 0.0};
    sensitivity.edges = {level_set::LevelSetP1PhaseGeometrySensitivityEdge{0, 1, 1.0}};
    const std::vector<FE::Real> phi{-1.0, 1.0, 3.0};
    const std::vector<FE::Real> current{0.5, 0.5, 0.0};
    // A representable change on the supported nodes (orthogonal to the
    // scaling mode phi) and 1e-11 at the unsupported node.
    std::vector<FE::Real> target{0.5 + 1.0e-6, 0.5 + 1.0e-6, 1.0e-11};

    const auto strict = level_set::solveLevelSetP1PhaseGeometryCorrection(
        sensitivity, FE::geometry::CutIntegrationSide::Negative, phi, current, target, {});
    EXPECT_FALSE(strict.success);
    EXPECT_GT(strict.inactive_residual, strict.absolute_tolerance);

    level_set::LevelSetP1PhaseGeometryCorrectionOptions options;
    options.inactive_mismatch_tolerance = 1.0e-10;
    const auto corrected = level_set::solveLevelSetP1PhaseGeometryCorrection(
        sensitivity, FE::geometry::CutIntegrationSide::Negative, phi, current, target, options);
    ASSERT_TRUE(corrected.success) << corrected.diagnostic;
    ASSERT_EQ(corrected.level_set_increment.size(), 3u);
    EXPECT_EQ(corrected.level_set_increment[2], FE::Real{0.0});
    EXPECT_NE(corrected.level_set_increment[0], FE::Real{0.0});
}

TEST(LevelSetConservativePhaseState,
     SolvesTheRepresentableLocalMomentUpdateAndRejectsAPureScalingTarget)
{
    PhaseStateFixture fixture;
    const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(
        fixture.system, fixture.indicator);
    ASSERT_TRUE(graph.success) << graph.diagnostic;

    level_set::LevelSetP1PhaseProjectionOptions options;
    options.interface_marker = PhaseStateFixture::interface_marker;
    const auto projection =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, options);
    ASSERT_TRUE(projection.success) << projection.diagnostic;
    const auto sensitivity =
        level_set::buildLevelSetP1PhaseGeometrySensitivity(
            fixture.system,
            fixture.phi,
            fixture.indicator,
            graph,
            options,
            fixture.solution);
    ASSERT_TRUE(sensitivity.success) << sensitivity.diagnostic;

    const auto phi = fixture.phiValues();
    std::vector<FE::Real> expected_increment{0.02, -0.01, 0.015};
    FE::Real projection_on_scaling_mode{0.0};
    FE::Real scaling_norm_squared{0.0};
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        projection_on_scaling_mode += expected_increment[node] * phi[node];
        scaling_norm_squared += phi[node] * phi[node];
    }
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        expected_increment[node] -=
            projection_on_scaling_mode / scaling_norm_squared * phi[node];
    }

    std::vector<FE::Real> matrix_increment(graph.nodes, FE::Real{0.0});
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        matrix_increment[node] =
            sensitivity.diagonal[node] * expected_increment[node];
    }
    for (const auto& edge : sensitivity.edges) {
        const auto first = static_cast<std::size_t>(edge.first_node);
        const auto second = static_cast<std::size_t>(edge.second_node);
        matrix_increment[first] +=
            edge.coefficient * expected_increment[second];
        matrix_increment[second] +=
            edge.coefficient * expected_increment[first];
    }
    auto target_mass = projection.active_phase_mass;
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        target_mass[node] -= matrix_increment[node];
    }

    const auto correction =
        level_set::solveLevelSetP1PhaseGeometryCorrection(
            sensitivity,
            FE::geometry::CutIntegrationSide::Negative,
            phi,
            projection.active_phase_mass,
            target_mass);
    ASSERT_TRUE(correction.success) << correction.diagnostic;
    EXPECT_TRUE(correction.target_compatible);
    EXPECT_TRUE(correction.linear_solve_converged);
    EXPECT_EQ(correction.interface_components, 1u);
    ASSERT_EQ(correction.level_set_increment.size(), graph.nodes);
    ASSERT_EQ(correction.predicted_active_mass_change.size(), graph.nodes);
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        EXPECT_NEAR(correction.level_set_increment[node],
                    expected_increment[node], 2.0e-11);
        EXPECT_NEAR(correction.predicted_active_mass_change[node],
                    target_mass[node] - projection.active_phase_mass[node],
                    2.0e-12);
    }
    EXPECT_LT(correction.maximum_predicted_mass_residual, 2.0e-12);

    auto positive_options = options;
    positive_options.active_side =
        FE::geometry::CutIntegrationSide::Positive;
    const auto positive_projection =
        level_set::projectLevelSetP1PhaseIndicatorFromCutContext(
            fixture.system, fixture.indicator, graph, positive_options);
    ASSERT_TRUE(positive_projection.success)
        << positive_projection.diagnostic;
    auto positive_target = positive_projection.active_phase_mass;
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        positive_target[node] += matrix_increment[node];
    }
    const auto positive_correction =
        level_set::solveLevelSetP1PhaseGeometryCorrection(
            sensitivity,
            FE::geometry::CutIntegrationSide::Positive,
            phi,
            positive_projection.active_phase_mass,
            positive_target);
    ASSERT_TRUE(positive_correction.success)
        << positive_correction.diagnostic;
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        EXPECT_NEAR(positive_correction.level_set_increment[node],
                    expected_increment[node], 2.0e-11);
        EXPECT_NEAR(
            positive_correction.predicted_active_mass_change[node],
            positive_target[node] -
                positive_projection.active_phase_mass[node],
            2.0e-12);
    }

    auto incompatible_target = projection.active_phase_mass;
    for (std::size_t node = 0u; node < graph.nodes; ++node) {
        incompatible_target[node] += FE::Real{1.0e-3} * phi[node];
    }
    const auto incompatible =
        level_set::solveLevelSetP1PhaseGeometryCorrection(
            sensitivity,
            FE::geometry::CutIntegrationSide::Negative,
            phi,
            projection.active_phase_mass,
            incompatible_target);
    EXPECT_FALSE(incompatible.success);
    EXPECT_FALSE(incompatible.target_compatible);
    EXPECT_NE(incompatible.diagnostic.find("no interface-supported"),
              std::string::npos);
    // The record states which side of the gate the target fell on.
    EXPECT_GT(incompatible.absolute_tolerance, FE::Real{0.0});
    EXPECT_TRUE(incompatible.inactive_residual > incompatible.absolute_tolerance ||
                incompatible.projected_right_hand_side_norm <= incompatible.absolute_tolerance);
    EXPECT_GT(correction.absolute_tolerance, FE::Real{0.0});
    EXPECT_LE(correction.inactive_residual, correction.absolute_tolerance);
    EXPECT_GT(correction.projected_right_hand_side_norm, correction.absolute_tolerance);
}

} // namespace
