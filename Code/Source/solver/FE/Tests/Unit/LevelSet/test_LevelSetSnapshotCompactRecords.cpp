/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// Classification-only (compact) storage of the dry full-cell records of an
// authoritative free-surface geometry snapshot.  Every consumer must get the
// same answers from the compact snapshot as from the fully materialized one,
// either from the retained classification or by exact recomputation.

#include "Assembly/CutIntegrationContext.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/FormExpr.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Interfaces/CopyOnWriteVector.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "LevelSet/LevelSetCellEvaluator.h"
#include "LevelSet/LevelSetInterfaceLifecycle.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"

#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace interfaces = svmp::FE::interfaces;
namespace geometry = svmp::FE::geometry;
namespace level_set = svmp::FE::level_set;

TEST(LevelSetSnapshot, DifferentiatedSurfaceSourceEntersRuleContentDigest)
{
    interfaces::LevelSetGeometryRuleRecord record;
    auto& rule = record.reference_rule;
    rule.kind = geometry::CutQuadratureKind::Interface;
    const auto without_source = interfaces::levelSetGeometryRuleContentDigest(record);
    auto& source = rule.linear_corner_surface.emplace();
    source.count = 2;
    source.edges[0] = {0, 1};
    source.edges[1] = {1, 2};
    const auto original = interfaces::levelSetGeometryRuleContentDigest(record);
    EXPECT_NE(original, without_source);
    std::swap(source.edges[0], source.edges[1]);
    EXPECT_NE(interfaces::levelSetGeometryRuleContentDigest(record), original);
    std::swap(source.edges[0], source.edges[1]);
    source.isovalue = 0.25;
    EXPECT_NE(interfaces::levelSetGeometryRuleContentDigest(record), original);
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH

using Point = std::array<FE::Real, 3>;

// Box [0,1]^3 split into six Kuhn tetrahedra per cube, slightly sheared so
// that the cell Jacobians differ between cells.
std::shared_ptr<svmp::Mesh> buildShearedTetraMesh(int n)
{
    auto base = std::make_shared<svmp::MeshBase>();
    const auto extent = static_cast<svmp::index_t>(n + 1);
    std::vector<svmp::real_t> x_ref;
    for (int k = 0; k <= n; ++k) {
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                const auto x = static_cast<svmp::real_t>(i) / n;
                const auto y = static_cast<svmp::real_t>(j) / n;
                const auto z = static_cast<svmp::real_t>(k) / n;
                x_ref.push_back(x + svmp::real_t{0.07} * y * z);
                x_ref.push_back(y + svmp::real_t{0.05} * x * x);
                x_ref.push_back(z);
            }
        }
    }
    const auto vid = [&](int i, int j, int k) {
        return static_cast<svmp::index_t>((k * extent + j) * extent + i);
    };
    constexpr std::array<std::array<int, 3>, 6> paths{{
        {{0, 1, 2}}, {{0, 2, 1}}, {{1, 0, 2}},
        {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}},
    }};
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> cell2vertex;
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                for (const auto& path : paths) {
                    std::array<int, 3> corner{{i, j, k}};
                    std::array<std::array<int, 3>, 4> tet{};
                    tet[0] = corner;
                    for (std::size_t step = 0; step < 3u; ++step) {
                        ++corner[static_cast<std::size_t>(path[step])];
                        tet[step + 1u] = corner;
                    }
                    std::array<std::array<int, 3>, 3> e{};
                    for (std::size_t q = 0; q < 3u; ++q) {
                        for (std::size_t c = 0; c < 3u; ++c) {
                            e[q][c] = tet[q + 1u][c] - tet[0][c];
                        }
                    }
                    const int det =
                        e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) -
                        e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                        e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
                    if (det < 0) {
                        std::swap(tet[1], tet[2]);
                    }
                    for (const auto& vertex : tet) {
                        cell2vertex.push_back(
                            vid(vertex[0], vertex[1], vertex[2]));
                    }
                    offsets.push_back(
                        static_cast<svmp::offset_t>(cell2vertex.size()));
                }
            }
        }
    }
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Tetra;
    shape.num_corners = 4;
    shape.order = 1;
    std::vector<svmp::CellShape> shapes(offsets.size() - 1u, shape);
    base->build_from_arrays(/*spatial_dim=*/3, x_ref, offsets, cell2vertex,
                            shapes);
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

[[nodiscard]] bool sameBits(FE::Real a, FE::Real b) noexcept
{
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

template <std::size_t N>
[[nodiscard]] bool sameBits(const std::array<FE::Real, N>& a,
                            const std::array<FE::Real, N>& b) noexcept
{
    for (std::size_t i = 0; i < N; ++i) {
        if (!sameBits(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool sameBits(const geometry::CutGeometryJacobian& a,
                            const geometry::CutGeometryJacobian& b) noexcept
{
    return sameBits(a[0], b[0]) && sameBits(a[1], b[1]) &&
           sameBits(a[2], b[2]);
}

void expectSameProvenance(const geometry::CutQuadratureProvenance& a,
                          const geometry::CutQuadratureProvenance& b)
{
    EXPECT_EQ(a.embedded_geometry_id, b.embedded_geometry_id);
    EXPECT_EQ(a.cut_topology_id, b.cut_topology_id);
    EXPECT_EQ(a.parent_entity, b.parent_entity);
    EXPECT_EQ(a.parent_boundary_entity, b.parent_boundary_entity);
    EXPECT_EQ(a.parent_entity_global_id, b.parent_entity_global_id);
    EXPECT_EQ(a.parent_boundary_entity_global_id,
              b.parent_boundary_entity_global_id);
    EXPECT_EQ(a.owner_rank, b.owner_rank);
    EXPECT_EQ(a.marker, b.marker);
    EXPECT_EQ(a.cut_topology_revision, b.cut_topology_revision);
    EXPECT_EQ(a.predicate_policy_key, b.predicate_policy_key);
    EXPECT_EQ(a.coefficient_classification_policy,
              b.coefficient_classification_policy);
    EXPECT_TRUE(sameBits(a.coefficient_classification_band,
                         b.coefficient_classification_band));
    EXPECT_EQ(a.source_value_revision, b.source_value_revision);
    EXPECT_EQ(a.source_stable_id, b.source_stable_id);
    EXPECT_EQ(a.construction, b.construction);
    EXPECT_EQ(a.frame, b.frame);
    EXPECT_EQ(a.implicit_geometry_mode, b.implicit_geometry_mode);
    EXPECT_EQ(a.implicit_quadrature_backend, b.implicit_quadrature_backend);
    EXPECT_EQ(a.selected_implicit_quadrature_backend,
              b.selected_implicit_quadrature_backend);
    EXPECT_EQ(a.implicit_fallback_policy, b.implicit_fallback_policy);
    EXPECT_EQ(a.implicit_fallback_status, b.implicit_fallback_status);
    EXPECT_EQ(a.geometry_tangent_policy, b.geometry_tangent_policy);
    EXPECT_TRUE(sameBits(a.implicit_cut_root_tolerance,
                         b.implicit_cut_root_tolerance));
    EXPECT_TRUE(sameBits(a.implicit_cut_root_coordinate_tolerance,
                         b.implicit_cut_root_coordinate_tolerance));
    EXPECT_EQ(a.implicit_cut_root_max_iterations,
              b.implicit_cut_root_max_iterations);
    EXPECT_EQ(a.requested_quadrature_order, b.requested_quadrature_order);
    EXPECT_EQ(a.achieved_quadrature_order, b.achieved_quadrature_order);
    EXPECT_EQ(a.level_set_snapshot_revision_key,
              b.level_set_snapshot_revision_key);
}

// Every field except the point lists, the moments and the
// classification-only marker.
void expectSameClassification(const interfaces::LevelSetGeometryRuleRecord& a,
                              const interfaces::LevelSetGeometryRuleRecord& b)
{
    EXPECT_EQ(a.construction_observation, b.construction_observation);
    EXPECT_EQ(a.role, b.role);
    EXPECT_EQ(a.retention, b.retention);
    EXPECT_EQ(a.physical_boundary_marker, b.physical_boundary_marker);
    EXPECT_EQ(a.locally_owned, b.locally_owned);
    EXPECT_EQ(a.source_fragment_stable_ids, b.source_fragment_stable_ids);
    EXPECT_EQ(a.topology_id, b.topology_id);
    EXPECT_EQ(a.source_topology_key, b.source_topology_key);
    EXPECT_EQ(a.component_id, b.component_id);
    EXPECT_EQ(a.moment_certificate.polynomial_order,
              b.moment_certificate.polynomial_order);
    EXPECT_EQ(a.moment_certificate.ambient_dimension,
              b.moment_certificate.ambient_dimension);
    EXPECT_EQ(a.moment_certificate.source, b.moment_certificate.source);
    EXPECT_EQ(a.moment_certificate.phase_sign_certified,
              b.moment_certificate.phase_sign_certified);

    const auto& ar = a.reference_rule;
    const auto& br = b.reference_rule;
    EXPECT_EQ(ar.kind, br.kind);
    EXPECT_EQ(ar.side, br.side);
    EXPECT_EQ(ar.geometric_dimension, br.geometric_dimension);
    EXPECT_TRUE(sameBits(ar.measure, br.measure));
    EXPECT_TRUE(sameBits(ar.parent_measure, br.parent_measure));
    EXPECT_TRUE(sameBits(ar.volume_fraction, br.volume_fraction));
    EXPECT_EQ(ar.exact_for_constants, br.exact_for_constants);
    EXPECT_EQ(ar.exact_polynomial_order, br.exact_polynomial_order);
    EXPECT_EQ(ar.policy.kind, br.policy.kind);
    EXPECT_EQ(ar.policy.polynomial_order, br.policy.polynomial_order);
    EXPECT_EQ(ar.policy.moment_fitted, br.policy.moment_fitted);
    EXPECT_TRUE(sameBits(ar.policy.tolerance, br.policy.tolerance));
    EXPECT_EQ(ar.policy.name, br.policy.name);
    expectSameProvenance(ar.provenance, br.provenance);
    EXPECT_EQ(ar.provenance_id, br.provenance_id);
    EXPECT_EQ(ar.frame, br.frame);
    EXPECT_EQ(ar.curved_geometry, br.curved_geometry);
    EXPECT_EQ(ar.full_cell_equivalent, br.full_cell_equivalent);

    const auto& ap = a.physical_rule;
    const auto& bp = b.physical_rule;
    EXPECT_EQ(ap.kind, bp.kind);
    EXPECT_EQ(ap.side, bp.side);
    EXPECT_EQ(ap.geometric_dimension, bp.geometric_dimension);
    EXPECT_EQ(ap.parent_entity, bp.parent_entity);
    EXPECT_EQ(ap.marker, bp.marker);
    EXPECT_EQ(ap.source_stable_id, bp.source_stable_id);
    EXPECT_EQ(ap.cut_topology_revision, bp.cut_topology_revision);
    EXPECT_EQ(ap.source_value_revision, bp.source_value_revision);
    EXPECT_EQ(ap.level_set_snapshot_revision_key,
              bp.level_set_snapshot_revision_key);
    EXPECT_TRUE(sameBits(ap.reference_measure, bp.reference_measure));
    EXPECT_TRUE(sameBits(ap.physical_measure, bp.physical_measure));
}

// The content a classification-only record releases: points and moments.
void expectSamePoints(const interfaces::LevelSetGeometryRuleRecord& a,
                      const interfaces::LevelSetGeometryRuleRecord& b)
{
    ASSERT_EQ(a.moment_certificate.moments.size(),
              b.moment_certificate.moments.size());
    for (std::size_t i = 0; i < a.moment_certificate.moments.size(); ++i) {
        EXPECT_EQ(a.moment_certificate.moments[i].exponents,
                  b.moment_certificate.moments[i].exponents);
        EXPECT_TRUE(sameBits(a.moment_certificate.moments[i].value,
                             b.moment_certificate.moments[i].value));
    }
    ASSERT_EQ(a.reference_rule.points.size(), b.reference_rule.points.size());
    for (std::size_t q = 0; q < a.reference_rule.points.size(); ++q) {
        const auto& x = a.reference_rule.points[q];
        const auto& y = b.reference_rule.points[q];
        EXPECT_TRUE(sameBits(x.point, y.point));
        EXPECT_TRUE(sameBits(x.normal, y.normal));
        EXPECT_TRUE(sameBits(x.boundary_normal, y.boundary_normal));
        EXPECT_TRUE(sameBits(x.tangent, y.tangent));
        EXPECT_TRUE(sameBits(x.weight, y.weight));
        EXPECT_TRUE(sameBits(x.parent_coordinate, y.parent_coordinate));
        EXPECT_TRUE(sameBits(x.reference_measure_factor,
                             y.reference_measure_factor));
        EXPECT_TRUE(sameBits(x.level_set_residual, y.level_set_residual));
        EXPECT_TRUE(sameBits(x.gradient_norm, y.gradient_norm));
    }
    ASSERT_EQ(a.physical_rule.points.size(), b.physical_rule.points.size());
    for (std::size_t q = 0; q < a.physical_rule.points.size(); ++q) {
        const auto& x = a.physical_rule.points[q];
        const auto& y = b.physical_rule.points[q];
        EXPECT_TRUE(sameBits(x.reference_point, y.reference_point));
        EXPECT_TRUE(sameBits(x.physical_point, y.physical_point));
        EXPECT_TRUE(sameBits(x.jacobian, y.jacobian));
        EXPECT_TRUE(sameBits(x.inverse_jacobian, y.inverse_jacobian));
        EXPECT_TRUE(sameBits(x.absolute_jacobian_determinant,
                             y.absolute_jacobian_determinant));
        EXPECT_TRUE(sameBits(x.reference_weight, y.reference_weight));
        EXPECT_TRUE(sameBits(x.physical_weight, y.physical_weight));
        EXPECT_TRUE(sameBits(x.normal, y.normal));
        EXPECT_TRUE(sameBits(x.boundary_normal, y.boundary_normal));
        EXPECT_TRUE(sameBits(x.tangent, y.tangent));
    }
}

// Every scalar field except released_point_count.
void expectSameRuleClassification(const geometry::CutQuadratureRule& a,
                                  const geometry::CutQuadratureRule& b)
{
    EXPECT_EQ(a.kind, b.kind);
    EXPECT_EQ(a.side, b.side);
    EXPECT_EQ(a.geometric_dimension, b.geometric_dimension);
    EXPECT_TRUE(sameBits(a.measure, b.measure));
    EXPECT_TRUE(sameBits(a.parent_measure, b.parent_measure));
    EXPECT_TRUE(sameBits(a.volume_fraction, b.volume_fraction));
    EXPECT_EQ(a.exact_for_constants, b.exact_for_constants);
    EXPECT_EQ(a.exact_polynomial_order, b.exact_polynomial_order);
    EXPECT_EQ(a.policy.kind, b.policy.kind);
    EXPECT_EQ(a.policy.polynomial_order, b.policy.polynomial_order);
    EXPECT_EQ(a.policy.moment_fitted, b.policy.moment_fitted);
    EXPECT_TRUE(sameBits(a.policy.tolerance, b.policy.tolerance));
    EXPECT_EQ(a.policy.name, b.policy.name);
    expectSameProvenance(a.provenance, b.provenance);
    EXPECT_EQ(a.provenance_id, b.provenance_id);
    EXPECT_EQ(a.frame, b.frame);
    EXPECT_EQ(a.curved_geometry, b.curved_geometry);
    EXPECT_EQ(a.full_cell_equivalent, b.full_cell_equivalent);
    EXPECT_EQ(geometry::cutQuadratureRulePointCount(a),
              geometry::cutQuadratureRulePointCount(b));
}

// Every field, points bitwise.
void expectSameRules(const geometry::CutQuadratureRule& a,
                     const geometry::CutQuadratureRule& b)
{
    expectSameRuleClassification(a, b);
    EXPECT_EQ(a.released_point_count, b.released_point_count);
    ASSERT_EQ(a.points.size(), b.points.size());
    for (std::size_t q = 0; q < a.points.size(); ++q) {
        const auto& x = a.points[q];
        const auto& y = b.points[q];
        EXPECT_TRUE(sameBits(x.point, y.point));
        EXPECT_TRUE(sameBits(x.normal, y.normal));
        EXPECT_TRUE(sameBits(x.boundary_normal, y.boundary_normal));
        EXPECT_TRUE(sameBits(x.tangent, y.tangent));
        EXPECT_TRUE(sameBits(x.weight, y.weight));
        EXPECT_TRUE(sameBits(x.parent_coordinate, y.parent_coordinate));
        EXPECT_TRUE(sameBits(x.reference_measure_factor,
                             y.reference_measure_factor));
        EXPECT_TRUE(sameBits(x.level_set_residual, y.level_set_residual));
        EXPECT_TRUE(sameBits(x.gradient_norm, y.gradient_norm));
    }
}

// One off-centre sphere on a sheared box: dry (positive) full cells,
// wet (negative) full cells and cut cells.
struct SphereSnapshotFixture {
    std::shared_ptr<svmp::Mesh> mesh;
    FE::systems::FESystem system;
    FE::FieldId phi{FE::INVALID_FIELD_ID};
    std::vector<FE::Real> solution{};
    level_set::LevelSetGeneratedInterfaceResult generated{};
    std::shared_ptr<level_set::LevelSetCellEvaluator> evaluator{};

    SphereSnapshotFixture()
        : mesh(buildShearedTetraMesh(6)), system(mesh)
    {
        phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = std::make_shared<FE::spaces::H1Space>(
                FE::ElementType::Tetra4, /*order=*/1),
            .components = 1,
        });
        system.setup();
        const auto& dofs = system.fieldDofHandler(phi);
        const auto* map = dofs.getEntityDofMap();
        const auto offset =
            static_cast<std::size_t>(system.fieldDofOffset(phi));
        solution.assign(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()),
            FE::Real{0.0});
        for (FE::GlobalIndex v = 0; v < map->numVertices(); ++v) {
            const auto x = system.meshAccess().getNodeCoordinates(v);
            const FE::Real dx = x[0] - FE::Real{0.531};
            const FE::Real dy = x[1] - FE::Real{0.487};
            const FE::Real dz = x[2] - FE::Real{0.462};
            solution[offset + static_cast<std::size_t>(
                                  map->getVertexDofs(v).front())] =
                std::sqrt(dx * dx + dy * dy + dz * dz) - FE::Real{0.29};
        }
        level_set::LevelSetGeneratedInterfaceOptions options{};
        options.level_set_field_name = "phi";
        options.domain_id = "compact_records_sphere";
        options.requested_interface_marker = 4711;
        options.quadrature_order = 1;
        options.interface_quadrature_order = 2;
        options.volume_quadrature_order = 2;
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        generated = lifecycle.build(system, options, solution);
        evaluator = std::make_shared<level_set::LevelSetCellEvaluator>(
            level_set::makeLevelSetCellEvaluator(system, phi, solution));
    }

    [[nodiscard]] interfaces::LevelSetGeometryScalarEvaluator scalar() const
    {
        interfaces::LevelSetGeometryScalarEvaluator result;
        result.value = [evaluator = evaluator](
                           FE::GlobalIndex cell,
                           const Point& xi,
                           const geometry::CutQuadratureProvenance&) {
            return evaluator->evaluateLinearCorner(cell, xi).value;
        };
        result.reference_gradient =
            [evaluator = evaluator](FE::GlobalIndex cell,
                                    const Point& xi,
                                    const geometry::CutQuadratureProvenance&) {
                return evaluator->evaluateLinearCorner(cell, xi)
                    .reference_gradient;
            };
        return result;
    }

    [[nodiscard]] std::shared_ptr<const interfaces::LevelSetGeometrySnapshot>
    snapshot(std::optional<geometry::CutIntegrationSide> compact_side,
             bool both_sides = false) const
    {
        interfaces::LevelSetGeometrySnapshotPolicy policy;
        policy.require_complete_exterior_boundary_partition = false;
        policy.classification_only_full_cell_side = compact_side;
        policy.classification_only_full_cells_on_both_sides = both_sides;
        return interfaces::buildLevelSetGeometrySnapshot(
            generated.domain,
            {},
            {},
            system.meshAccess(),
            policy,
            scalar(),
            "compact_records_sphere");
    }
};

// Smooth reference-coordinate velocity that differs between cells.
[[nodiscard]] interfaces::SnapshotVectorEvaluator
testVelocity(FE::Real scale)
{
    interfaces::SnapshotVectorEvaluator velocity;
    velocity.value = [scale](FE::GlobalIndex cell,
                             const Point& xi,
                             const geometry::CutQuadratureProvenance&) {
        const FE::Real c = FE::Real{1.0e-3} * static_cast<FE::Real>(cell);
        return Point{{scale * (xi[0] + c), scale * xi[1] * xi[2],
                      scale * (FE::Real{0.5} - xi[0] * xi[1])}};
    };
    velocity.physical_gradient =
        [scale](FE::GlobalIndex cell,
                const Point& xi,
                const geometry::CutQuadratureProvenance&) {
            const FE::Real c = FE::Real{1.0e-3} * static_cast<FE::Real>(cell);
            interfaces::SnapshotVectorGradient g{};
            g[0] = {{scale, c, FE::Real{0.0}}};
            g[1] = {{FE::Real{0.0}, scale * xi[2], scale * xi[1]}};
            g[2] = {{-scale * xi[1], -scale * xi[0], c}};
            return g;
        };
    return velocity;
}

// The physical measure of the retained, rank-owned rules of one role (the
// geometry of a declared measure; D49 E4 retired the pointwise functionals).
[[nodiscard]] FE::Real ownedRuleMeasure(
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    interfaces::LevelSetGeometryRuleRole role)
{
    FE::Real measure{0.0};
    for (const auto& record : snapshot.rules()) {
        if (record.locally_owned &&
            record.retention == interfaces::LevelSetGeometryRetention::Retained &&
            record.role == role) {
            measure += record.physical_rule.physical_measure;
        }
    }
    return measure;
}

// A point integral over the retained, rank-owned rules of one role, the
// weighted |v|^2 of a smooth velocity at the reference points, with
// classification-only records rematerialized from @p mesh.
[[nodiscard]] FE::Real ownedRulePointIntegral(
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    interfaces::LevelSetGeometryRuleRole role,
    const interfaces::SnapshotVectorEvaluator& velocity,
    const FE::assembly::IMeshAccess* mesh)
{
    FE::Real integral{0.0};
    for (const auto& stored : snapshot.rules()) {
        if (!stored.locally_owned ||
            stored.retention != interfaces::LevelSetGeometryRetention::Retained ||
            stored.role != role) {
            continue;
        }
        if (stored.classification_only && mesh == nullptr) {
            throw std::invalid_argument("classification-only record without a mesh");
        }
        const auto record = stored.classification_only
                                ? interfaces::materializeLevelSetGeometryRuleRecord(stored, *mesh)
                                : stored;
        for (std::size_t q = 0; q < record.physical_rule.points.size(); ++q) {
            const auto value = velocity.value(record.reference_rule.provenance.parent_entity,
                                              record.reference_rule.points[q].parent_coordinate,
                                              record.reference_rule.provenance);
            integral += record.physical_rule.points[q].physical_weight *
                        (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
        }
    }
    return integral;
}

TEST(LevelSetSnapshotCompactRecords,
     DryFullCellRecordsAreClassificationOnlyAndRematerializeExactly)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto full = fixture.snapshot(std::nullopt);
    const auto compact =
        fixture.snapshot(geometry::CutIntegrationSide::Positive);
    ASSERT_NE(full, nullptr);
    ASSERT_NE(compact, nullptr);

    // Same content-addressed revision and the same validation ledger.
    EXPECT_EQ(full->revision().snapshot_revision_key,
              compact->revision().snapshot_revision_key);
    static_assert(sizeof(interfaces::LevelSetGeometryValidationLedger) %
                      sizeof(std::uint64_t) ==
                  0u);
    EXPECT_EQ(std::memcmp(&full->ledger(),
                          &compact->ledger(),
                          sizeof(interfaces::LevelSetGeometryValidationLedger)),
              0);

    ASSERT_EQ(full->rules().size(), compact->rules().size());
    std::size_t compact_count = 0u;
    std::size_t dry_full_count = 0u;
    std::size_t wet_full_count = 0u;
    std::size_t cut_volume_count = 0u;
    for (std::size_t i = 0; i < full->rules().size(); ++i) {
        const auto& a = full->rules()[i];
        const auto& b = compact->rules()[i];
        EXPECT_FALSE(a.classification_only);
        expectSameClassification(a, b);
        const bool dry_full =
            a.role == interfaces::LevelSetGeometryRuleRole::PositiveVolume &&
            a.reference_rule.full_cell_equivalent;
        dry_full_count += dry_full ? 1u : 0u;
        wet_full_count +=
            a.role == interfaces::LevelSetGeometryRuleRole::NegativeVolume &&
                    a.reference_rule.full_cell_equivalent
                ? 1u
                : 0u;
        cut_volume_count += (a.role == interfaces::LevelSetGeometryRuleRole::
                                           NegativeVolume ||
                             a.role == interfaces::LevelSetGeometryRuleRole::
                                           PositiveVolume) &&
                                    !a.reference_rule.full_cell_equivalent
                                ? 1u
                                : 0u;
        EXPECT_EQ(b.classification_only, dry_full);
        EXPECT_EQ(interfaces::levelSetGeometryRuleContentDigest(a),
                  interfaces::levelSetGeometryRuleContentDigest(b));
        if (!b.classification_only) {
            expectSamePoints(a, b);
            continue;
        }
        ++compact_count;
        EXPECT_TRUE(b.reference_rule.points.empty());
        EXPECT_TRUE(b.physical_rule.points.empty());
        EXPECT_EQ(b.reference_rule.points.capacity(), 0u);
        EXPECT_EQ(b.physical_rule.points.capacity(), 0u);
        EXPECT_EQ(b.moment_certificate.moments.capacity(), 0u);
        EXPECT_FALSE(a.moment_certificate.moments.empty());
        // Exact recomputation of the released points.
        const auto materialized =
            interfaces::materializeLevelSetGeometryRuleRecord(
                b, fixture.system.meshAccess());
        EXPECT_FALSE(materialized.classification_only);
        expectSameClassification(a, materialized);
        expectSamePoints(a, materialized);
        EXPECT_EQ(interfaces::levelSetGeometryRuleContentDigest(
                      materialized),
                  interfaces::levelSetGeometryRuleContentDigest(a));
    }
    // The record array is reserved exactly.
    EXPECT_EQ(compact->rules().capacity(), compact->rules().size());
    EXPECT_GT(dry_full_count, 0u);
    EXPECT_GT(wet_full_count, 0u);
    EXPECT_GT(cut_volume_count, 0u);
    EXPECT_EQ(compact_count, dry_full_count);
    EXPECT_LT(compact->residentBytes(), full->residentBytes());

    // Materialized records are returned unchanged.
    for (const auto& record : full->rules()) {
        const auto same = interfaces::materializeLevelSetGeometryRuleRecord(
            record, fixture.system.meshAccess());
        expectSameClassification(record, same);
        expectSamePoints(record, same);
    }
}

TEST(LevelSetSnapshotCompactRecords, ConsumersGetIdenticalAnswers)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto full = fixture.snapshot(std::nullopt);
    const auto compact =
        fixture.snapshot(geometry::CutIntegrationSide::Positive);
    ASSERT_NE(full, nullptr);
    ASSERT_NE(compact, nullptr);

    EXPECT_EQ(full->revision().snapshot_revision_key, compact->revision().snapshot_revision_key);
    EXPECT_EQ(full->contactDomains().size(), compact->contactDomains().size());
    EXPECT_EQ(full->activeBoundaryDomains().size(), compact->activeBoundaryDomains().size());
    for (const auto role : {interfaces::LevelSetGeometryRuleRole::NegativeVolume,
                            interfaces::LevelSetGeometryRuleRole::PositiveVolume,
                            interfaces::LevelSetGeometryRuleRole::Interface}) {
        EXPECT_TRUE(sameBits(ownedRuleMeasure(*full, role), ownedRuleMeasure(*compact, role)));
    }

    // Wet-side point counts and point integrals are unchanged.
    const auto velocity = testVelocity(FE::Real{0.4});
    EXPECT_EQ(interfaces::ownedSnapshotRulePointCount(
                  *full, interfaces::LevelSetGeometryRuleRole::NegativeVolume),
              interfaces::ownedSnapshotRulePointCount(
                  *compact, interfaces::LevelSetGeometryRuleRole::NegativeVolume));
    EXPECT_TRUE(sameBits(
        ownedRulePointIntegral(*full, interfaces::LevelSetGeometryRuleRole::NegativeVolume, velocity, nullptr),
        ownedRulePointIntegral(*compact, interfaces::LevelSetGeometryRuleRole::NegativeVolume, velocity,
                               nullptr)));

    // A dry-side point count fails closed instead of skipping volume.
    EXPECT_NO_THROW((void)interfaces::ownedSnapshotRulePointCount(
        *full, interfaces::LevelSetGeometryRuleRole::PositiveVolume));
    EXPECT_THROW((void)interfaces::ownedSnapshotRulePointCount(
                     *compact, interfaces::LevelSetGeometryRuleRole::PositiveVolume),
                 std::invalid_argument);

    // The cut integration context imports identical rules from both.
    FE::assembly::CutIntegrationContext context_full;
    FE::assembly::CutIntegrationContext context_compact;
    context_full.addLevelSetGeometrySnapshot(full);
    context_compact.addLevelSetGeometrySnapshot(compact);
    ASSERT_EQ(context_full.volumeRules().size(),
              context_compact.volumeRules().size());
    for (std::size_t i = 0; i < context_full.volumeRules().size(); ++i) {
        expectSameRules(context_full.volumeRules()[i],
                        context_compact.volumeRules()[i]);
    }
    ASSERT_EQ(context_full.interfaceRules().size(),
              context_compact.interfaceRules().size());
    for (std::size_t i = 0; i < context_full.interfaceRules().size(); ++i) {
        expectSameRules(context_full.interfaceRules()[i],
                        context_compact.interfaceRules()[i]);
    }
}

TEST(LevelSetSnapshotCompactRecords,
     BothSidesCompactRecordsRematerializeForPointIntegrals)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto full = fixture.snapshot(std::nullopt);
    const auto compact = fixture.snapshot(
        geometry::CutIntegrationSide::Positive, /*both_sides=*/true);
    const auto* mesh = &fixture.system.meshAccess();
    EXPECT_EQ(full->revision().snapshot_revision_key,
              compact->revision().snapshot_revision_key);
    EXPECT_EQ(std::memcmp(&full->ledger(),
                          &compact->ledger(),
                          sizeof(interfaces::LevelSetGeometryValidationLedger)),
              0);
    ASSERT_EQ(full->rules().size(), compact->rules().size());
    std::size_t wet_compact = 0u;
    for (std::size_t i = 0; i < full->rules().size(); ++i) {
        const auto& a = full->rules()[i];
        const auto& b = compact->rules()[i];
        expectSameClassification(a, b);
        const bool full_volume =
            (a.role == interfaces::LevelSetGeometryRuleRole::NegativeVolume ||
             a.role == interfaces::LevelSetGeometryRuleRole::PositiveVolume) &&
            a.reference_rule.full_cell_equivalent;
        EXPECT_EQ(b.classification_only, full_volume);
        if (b.classification_only &&
            b.role == interfaces::LevelSetGeometryRuleRole::NegativeVolume) {
            ++wet_compact;
            const auto materialized =
                interfaces::materializeLevelSetGeometryRuleRecord(b, *mesh);
            expectSamePoints(a, materialized);
        }
    }
    EXPECT_GT(wet_compact, 0u);

    // Point counts and point integrals over both sides rematerialize exactly.
    const auto velocity = testVelocity(FE::Real{0.4});
    for (const auto role : {interfaces::LevelSetGeometryRuleRole::NegativeVolume,
                            interfaces::LevelSetGeometryRuleRole::PositiveVolume}) {
        EXPECT_EQ(interfaces::ownedSnapshotRulePointCount(*full, role),
                  interfaces::ownedSnapshotRulePointCount(*compact, role, mesh));
        EXPECT_TRUE(sameBits(ownedRulePointIntegral(*full, role, velocity, nullptr),
                             ownedRulePointIntegral(*compact, role, velocity, mesh)));
        // Without the mesh the count fails closed.
        EXPECT_THROW((void)interfaces::ownedSnapshotRulePointCount(*compact, role),
                     std::invalid_argument);
    }
}

// Declared functionals integrate the cut integration context's rules, which
// the context imports from the snapshot's source regions, and rebuild a rule
// that covers its whole cell from the cell's own quadrature: they read no
// stored full-cell point.  So a snapshot that stores the full cells of one
// side, or of both, classification-only gives every functional's value,
// absolute mass, point count and largest value bit for bit, and a host keeps
// no full-cell point for such a consumer.
TEST(LevelSetSnapshotCompactRecords, DeclaredFunctionalsIntegrateACompactSnapshotExactly)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto full = fixture.snapshot(std::nullopt);
    ASSERT_NE(full, nullptr);
    const int marker = full->revision().interface_marker;
    using FE::forms::CutVolumeSide;
    using FE::forms::FormExpr;
    const auto one = FormExpr::constant(1.0);
    const auto phi =
        FormExpr::discreteField(fixture.phi, *fixture.system.fieldRecord(fixture.phi).space, "phi");
    const std::vector<FormExpr> functionals{
        one.dCutVolume(marker, CutVolumeSide::Negative),
        one.dCutVolume(marker, CutVolumeSide::Positive),
        (phi * phi).dCutVolume(marker, CutVolumeSide::Negative),
        (phi * phi).dCutVolume(marker, CutVolumeSide::Positive),
        one.dI(marker),
        phi.dI(marker),
        one.dCutVolume(marker, CutVolumeSide::Negative) + one.dCutVolume(marker, CutVolumeSide::Positive),
    };
    FE::systems::SystemStateView state;
    state.u = fixture.solution;
    const FE::systems::CollectiveCommunicator comm{};
    const auto evaluate = [&](const std::shared_ptr<const interfaces::LevelSetGeometrySnapshot>& snapshot) {
        FE::assembly::CutIntegrationContext context;
        context.addLevelSetGeometrySnapshot(snapshot);
        return FE::systems::evaluateFunctionalForms(fixture.system, functionals, state, comm, &context);
    };
    const auto reference = evaluate(full);
    ASSERT_EQ(reference.size(), functionals.size());
    // Each side's measure is positive and integrates whole and cut cells.
    EXPECT_GT(reference[0].value, FE::Real{0.0});
    EXPECT_GT(reference[1].value, FE::Real{0.0});
    EXPECT_GT(reference[4].value, FE::Real{0.0});
    EXPECT_FALSE(reference[6].maximum.has_value());

    for (const bool both_sides : {false, true}) {
        SCOPED_TRACE(both_sides ? "both sides classification-only" : "positive side classification-only");
        const auto compact = fixture.snapshot(geometry::CutIntegrationSide::Positive, both_sides);
        ASSERT_NE(compact, nullptr);
        EXPECT_EQ(compact->revision().snapshot_revision_key, full->revision().snapshot_revision_key);
        std::size_t negative_released = 0u;
        std::size_t positive_released = 0u;
        for (const auto& record : compact->rules()) {
            if (!record.classification_only) {
                continue;
            }
            negative_released += record.role == interfaces::LevelSetGeometryRuleRole::NegativeVolume ? 1u : 0u;
            positive_released += record.role == interfaces::LevelSetGeometryRuleRole::PositiveVolume ? 1u : 0u;
        }
        EXPECT_GT(positive_released, 0u);
        EXPECT_EQ(negative_released > 0u, both_sides);

        const auto values = evaluate(compact);
        ASSERT_EQ(values.size(), reference.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            SCOPED_TRACE("functional " + std::to_string(i));
            EXPECT_TRUE(sameBits(values[i].value, reference[i].value));
            EXPECT_TRUE(sameBits(values[i].absolute_mass, reference[i].absolute_mass));
            EXPECT_EQ(values[i].point_count, reference[i].point_count);
            ASSERT_EQ(values[i].maximum.has_value(), reference[i].maximum.has_value());
            if (values[i].maximum.has_value()) {
                EXPECT_TRUE(sameBits(*values[i].maximum, *reference[i].maximum));
            }
        }
    }
}

TEST(LevelSetSnapshotCompactRecords, PolicyValidation)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    EXPECT_THROW(
        (void)fixture.snapshot(geometry::CutIntegrationSide::Interface),
        std::invalid_argument);

    // Compacting the wet side instead keeps the dry side materialized.
    const auto full = fixture.snapshot(std::nullopt);
    const auto wet_compact =
        fixture.snapshot(geometry::CutIntegrationSide::Negative);
    ASSERT_EQ(full->rules().size(), wet_compact->rules().size());
    EXPECT_EQ(full->revision().snapshot_revision_key,
              wet_compact->revision().snapshot_revision_key);
    for (std::size_t i = 0; i < full->rules().size(); ++i) {
        const auto& record = wet_compact->rules()[i];
        EXPECT_EQ(record.classification_only,
                  record.role == interfaces::LevelSetGeometryRuleRole::
                                     NegativeVolume &&
                      record.reference_rule.full_cell_equivalent);
    }
}

TEST(LevelSetSnapshotCompactRecords, CopyOnWriteVectorSharesUntilModified)
{
    using Points = interfaces::CopyOnWriteVector<geometry::CutQuadraturePoint>;
    std::vector<geometry::CutQuadraturePoint> source(3u);
    for (std::size_t i = 0; i < source.size(); ++i) {
        source[i].point = {{0.1 * static_cast<FE::Real>(i), 0.2, 0.3}};
        source[i].weight = FE::Real{0.25} + static_cast<FE::Real>(i);
    }
    Points a = source;
    Points b = a;
    EXPECT_EQ(a.shareCount(), 2);
    EXPECT_EQ(a.data(), b.data());
    ASSERT_EQ(b.size(), source.size());
    for (std::size_t i = 0; i < source.size(); ++i) {
        EXPECT_TRUE(sameBits(b[i].point, source[i].point));
        EXPECT_TRUE(sameBits(b[i].weight, source[i].weight));
    }
    b.mutate()[1].weight = FE::Real{7.0};
    EXPECT_NE(a.data(), b.data());
    EXPECT_EQ(a.shareCount(), 1);
    EXPECT_TRUE(sameBits(a[1].weight, source[1].weight));
    EXPECT_TRUE(sameBits(b[1].weight, FE::Real{7.0}));
    const std::vector<geometry::CutQuadraturePoint>& view = a;
    EXPECT_EQ(view.size(), source.size());
    Points empty;
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(empty.begin(), empty.end());
    empty.push_back(source[0]);
    EXPECT_EQ(empty.size(), 1u);
    empty.clear();
    EXPECT_EQ(empty.shareCount(), 0);
}

TEST(LevelSetSnapshotCompactRecords,
     GeneratedDomainCopiesShareRegionPointsAndYieldIdenticalRules)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto& domain = fixture.generated.domain;
    const auto snapshot =
        fixture.snapshot(geometry::CutIntegrationSide::Positive);
    const auto& snapshot_regions = snapshot->interfaceDomain().volumeRegions();
    ASSERT_EQ(snapshot_regions.size(), domain.volumeRegions().size());

    // A region whose points own independent storage.
    const auto deep_copy = [](interfaces::CutInterfaceVolumeRegion region) {
        region.quadrature_points = std::vector<geometry::CutQuadraturePoint>(
            region.quadrature_points.values());
        return region;
    };
    std::size_t shared = 0u;
    for (std::size_t i = 0; i < snapshot_regions.size(); ++i) {
        const auto& region = domain.volumeRegions()[i];
        const auto& copy = snapshot_regions[i];
        if (!region.quadrature_points.empty()) {
            EXPECT_EQ(region.quadrature_points.data(),
                      copy.quadrature_points.data());
            shared += region.quadrature_points.shareCount() > 1 ? 1u : 0u;
        }
        if (!region.active()) {
            continue;
        }
        const auto independent = deep_copy(region);
        EXPECT_NE(independent.quadrature_points.data(),
                  region.quadrature_points.data());
        expectSameRules(region.toCutQuadratureRule(domain.request()),
                        independent.toCutQuadratureRule(domain.request()));
    }
    // Either the domain copies share one region array, or their regions
    // share point arrays.
    EXPECT_TRUE(shared > 0u || domain.volumeRegionShareCount() > 1);
}

TEST(LevelSetSnapshotCompactRecords, DomainCopiesShareTheirArraysUntilModified)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto& domain = fixture.generated.domain;
    ASSERT_FALSE(domain.volumeRegions().empty());
    ASSERT_FALSE(domain.fragments().empty());

    auto copy = domain;
    EXPECT_EQ(copy.volumeRegions().data(), domain.volumeRegions().data());
    EXPECT_EQ(copy.fragments().data(), domain.fragments().data());
    EXPECT_GE(domain.volumeRegionShareCount(), 2);

    // Adding to the copy gives it its own arrays; the original is unchanged.
    const auto original_regions = domain.volumeRegions().size();
    auto region = domain.volumeRegions().front();
    region.stable_id = 0u;
    region.local_region_index = FE::INVALID_LOCAL_INDEX;
    copy.addVolumeRegion(region);
    EXPECT_NE(copy.volumeRegions().data(), domain.volumeRegions().data());
    EXPECT_EQ(domain.volumeRegions().size(), original_regions);
    EXPECT_EQ(copy.volumeRegions().size(), original_regions + 1u);
    for (std::size_t i = 0; i < original_regions; ++i) {
        EXPECT_EQ(copy.volumeRegions()[i].stable_id,
                  domain.volumeRegions()[i].stable_id);
        EXPECT_EQ(copy.volumeRegions()[i].quadrature_points.data(),
                  domain.volumeRegions()[i].quadrature_points.data());
    }
    copy.clearFragments();
    EXPECT_TRUE(copy.fragments().empty());
    EXPECT_FALSE(domain.fragments().empty());

    // A snapshot built from the domain shares its arrays as well.
    const auto snapshot =
        fixture.snapshot(geometry::CutIntegrationSide::Positive);
    EXPECT_EQ(snapshot->interfaceDomain().volumeRegions().data(),
              domain.volumeRegions().data());
}

TEST(LevelSetSnapshotCompactRecords,
     ContextKeepsDryFullCellRulesClassificationOnly)
{
    const SphereSnapshotFixture fixture;
    ASSERT_TRUE(fixture.generated.success) << fixture.generated.diagnostic;
    const auto snapshot =
        fixture.snapshot(geometry::CutIntegrationSide::Positive);
    const auto& mesh = fixture.system.meshAccess();

    FE::assembly::CutIntegrationContext full;
    full.addLevelSetGeometrySnapshot(snapshot);
    auto compact = std::make_unique<FE::assembly::CutIntegrationContext>();
    compact->addLevelSetGeometrySnapshot(
        snapshot, std::nullopt, geometry::CutIntegrationSide::Positive);
    // No extra modification events: the import is the same content change.
    EXPECT_EQ(full.contentRevision(), compact->contentRevision());
    EXPECT_EQ(full.classificationOnlyVolumeRuleCount(), 0u);

    ASSERT_EQ(full.volumeRules().size(), compact->volumeRules().size());
    ASSERT_EQ(full.metadata().size(), compact->metadata().size());
    ASSERT_EQ(full.bindings().size(), compact->bindings().size());
    std::size_t released = 0u;
    std::optional<std::size_t> first_released;
    for (std::size_t i = 0; i < full.volumeRules().size(); ++i) {
        const auto& a = full.volumeRules()[i];
        const auto& b = compact->volumeRules()[i];
        expectSameRuleClassification(a, b);
        EXPECT_EQ(full.metadata()[i].parent_entity,
                  compact->metadata()[i].parent_entity);
        EXPECT_TRUE(sameBits(full.metadata()[i].volume_fraction,
                             compact->metadata()[i].volume_fraction));
        EXPECT_TRUE(sameBits(full.metadata()[i].embedded_normal,
                             compact->metadata()[i].embedded_normal));
        EXPECT_EQ(full.bindings()[i].cut_revision_key,
                  compact->bindings()[i].cut_revision_key);
        const bool dry_full =
            a.side == geometry::CutIntegrationSide::Positive &&
            a.full_cell_equivalent;
        EXPECT_EQ(compact->volumeRuleIsClassificationOnly(i), dry_full);
        if (!dry_full) {
            expectSameRules(a, b);
            continue;
        }
        ++released;
        if (!first_released) {
            first_released = i;
        }
        EXPECT_TRUE(b.points.empty());
        EXPECT_EQ(b.points.capacity(), 0u);
        EXPECT_EQ(b.released_point_count, a.points.size());
        const auto materialized = compact->materializedVolumeRule(i);
        expectSameRules(a, materialized);
        expectSameRules(a, compact->materializedVolumeRule(b));
        EXPECT_TRUE(sameBits(
            geometry::physicalCutQuadratureMeasure(mesh, a),
            geometry::physicalCutQuadratureMeasure(mesh, materialized)));
    }
    ASSERT_TRUE(first_released.has_value());
    EXPECT_EQ(compact->classificationOnlyVolumeRuleCount(), released);
    // The per-rule arrays are reserved for the imported rules only.
    EXPECT_LE(compact->volumeRules().capacity() - compact->volumeRules().size(),
              compact->generatedPrunedVolumeRuleCount());
    EXPECT_LE(compact->metadata().capacity() - compact->metadata().size(),
              compact->generatedPrunedVolumeRuleCount());
    for (const auto side : {geometry::CutIntegrationSide::Negative,
                            geometry::CutIntegrationSide::Positive}) {
        const auto a = full.generatedVolumeDiagnosticsForMarkerAndSide(
            snapshot->interfaceDomain().marker(), side);
        const auto b = compact->generatedVolumeDiagnosticsForMarkerAndSide(
            snapshot->interfaceDomain().marker(), side);
        EXPECT_EQ(a.rule_count, b.rule_count);
        EXPECT_EQ(a.quadrature_points, b.quadrature_points);
        EXPECT_TRUE(sameBits(a.active_volume, b.active_volume));
    }

    // Integrating consumers fail closed; the full context still integrates.
    const auto one = [](const FE::assembly::CutScalarOperatorPoint&) {
        return FE::Real{1.0};
    };
    EXPECT_NO_THROW((void)full.evaluateScalarCutOperator(
        FE::assembly::CutIntegrationAssemblyPath::Standard, one, one));
    EXPECT_THROW((void)compact->evaluateScalarCutOperator(
                     FE::assembly::CutIntegrationAssemblyPath::Standard,
                     one,
                     one),
                 std::logic_error);

    // A copy keeps the snapshot, and with it the source regions, alive.
    const FE::assembly::CutIntegrationContext copy = *compact;
    compact.reset();
    for (std::size_t i = 0; i < full.volumeRules().size(); ++i) {
        if (copy.volumeRuleIsClassificationOnly(i)) {
            expectSameRules(full.volumeRules()[i],
                            copy.materializedVolumeRule(i));
        }
    }
    // A released rule that is not stored in the context has no source.
    const auto foreign = copy.volumeRules()[*first_released];
    EXPECT_THROW((void)copy.materializedVolumeRule(foreign), std::logic_error);
}

#endif

} // namespace
