/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_CONSTRAINTS_NORMAL_COMPONENT_CONSTRAINT_H
#define SVMP_FE_CONSTRAINTS_NORMAL_COMPONENT_CONSTRAINT_H

/**
 * @file NormalComponentConstraint.h
 * @brief u . n = g strongly on a boundary, for a vector Lagrange field
 *
 * The zero normal component (no-penetration) condition, and its nonzero form, as affine
 * constraint lines after deal.II's compute_nonzero_normal_flux_constraints.
 * At each support point of the field on the boundary:
 *
 *  - each incident facet gives its outward normal at the support point to
 *    identify the smooth walls that meet there;
 *  - on each wall, the normal row uses the integral of the scalar trace
 *    shape function times the oriented physical area vector, summed over
 *    its facets. For homogeneous data this annihilates the integrated FE
 *    flux. A zero moment (e.g. a P2 vertex on a flat triangle) uses the
 *    local geometric normal. Prescribed values use outward directions;
 *  - with k directions n_1..n_k at the point (k = 1 on a boundary, 2 on a 3D
 *    edge, dim at a corner) the constraint is n_j . u = g for each j: when
 *    k < dim the k components whose submatrix of N = [n_1; ...; n_k] has the
 *    largest |determinant| are slaves of the others,
 *    u_S = N_S^{-1} (g 1 - N_R u_R), lowest component index first on a tie;
 *    when k >= dim every component is prescribed (least squares when
 *    k > dim, which is exact for g = 0).
 *
 * The lines are the same at any rank count: each facet's contribution is
 * computed by the owner of its cell from the facet alone, sent to the owner
 * of the point's degrees of freedom, and summed there in the order of the
 * global facet ids; g is evaluated at the point's coordinates as the facet
 * with the lowest id maps them.  A point any of whose components an earlier
 * constraint already holds (an inlet corner) is left to that constraint.
 * Walls that meet at an edge belong in one constraint, so that the edge
 * sees both normals.
 *
 * The value g may read the position, the time and the time step.  The
 * normals follow the active mesh: the lines are rebuilt when the geometry
 * changes.
 *
 * A boundary condition may select the generated active subset of a marker.
 * Only faces with positive active measure hold points
 * and give normals (activeBoundaryFaces), so a point on inactive faces only is
 * left to the constraints of the active side; the lines are rebuilt with
 * each new cut-integration context.
 */

#include "Constraints/SystemConstraint.h"

#include "Forms/FormExpr.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace svmp {
namespace FE {
namespace constraints {

struct NormalComponentOptions {
    /// Facet normals closer than this angle (degrees) are one direction.
    Real feature_angle_degrees{45.0};
};

class NormalComponentConstraint final : public ISystemConstraint {
public:
    /// u . n = @p value on the boundary faces of @p boundary_markers.
    NormalComponentConstraint(FieldId field,
                              std::vector<int> boundary_markers,
                              forms::FormExpr value = forms::FormExpr::constant(0.0),
                              NormalComponentOptions options = {});

    /// u . n = @p value on @p boundaries: each the faces of a whole marker
    /// or the active faces of its generated active subset; one boundary per
    /// marker.
    NormalComponentConstraint(FieldId field,
                              std::vector<forms::ExteriorBoundaryMeasure> boundaries,
                              forms::FormExpr value = forms::FormExpr::constant(0.0),
                              NormalComponentOptions options = {});

    void apply(const systems::FESystem& system, AffineConstraints& constraints) override;

    bool updateValues(const systems::FESystem& system,
                      AffineConstraints& constraints,
                      double time,
                      double dt) override;

    [[nodiscard]] bool isTimeDependent() const noexcept override { return is_time_dependent_; }

    [[nodiscard]] ConstraintDependencyDeclaration dependencyDeclaration() const override;

    [[nodiscard]] systems::SetupStorageRequirements storageRequirements() const noexcept override;

    [[nodiscard]] std::string manifestDescription() const override;
    [[nodiscard]] std::string manifestDescription(std::string_view active_subset_label) const;

    /// One constrained component: slave = sum(weight * master) + g(x) * value_factor.
    struct Line {
        GlobalIndex slave{-1};
        std::vector<GlobalIndex> masters{};
        std::vector<Real> weights{};
        Real value_factor{0.0};
        std::array<Real, 3> x{0.0, 0.0, 0.0};   ///< where g is evaluated
    };

    /// The lines this rank added (owned slaves), in the order added.
    [[nodiscard]] const std::vector<Line>& lines() const noexcept { return lines_; }

private:
    FieldId field_{INVALID_FIELD_ID};
    std::vector<forms::ExteriorBoundaryMeasure> boundaries_{};   ///< by physical marker
    forms::FormExpr value_{};
    NormalComponentOptions options_{};
    bool is_time_dependent_{false};
    std::optional<std::uint64_t> initial_geometry_revision_;
    bool normal_frame_can_change_{false};
    std::vector<Line> lines_{};
};

/**
 * @brief The unit outward normal of the boundary at each owned support point
 *
 * For each support point of @p field (any Lagrange field) on the boundary
 * faces of @p boundary_markers that this rank owns: the measure-weighted
 * average of the facet normals there, as NormalComponentConstraint forms it
 * and the same at any rank count, or nullopt where facets meet beyond the
 * feature angle (an edge or a corner has no single normal).  Keyed by each
 * DOF of the point.  Collective.
 */
[[nodiscard]] std::unordered_map<GlobalIndex, std::optional<std::array<Real, 3>>>
boundaryPointNormals(const systems::FESystem& system,
                     FieldId field,
                     std::span<const int> boundary_markers,
                     Real feature_angle_degrees = NormalComponentOptions{}.feature_angle_degrees);

/// This rank's owned exterior-face moments of the vector test basis dot n.
/// Rows use the monolithic numbering before essential/affine elimination.
struct BoundaryNormalFluxMoment {
    GlobalIndex row;
    Real value;
    Real scale; ///< Integral of the absolute scalar basis used to bound cancellation error.
};

[[nodiscard]] std::vector<BoundaryNormalFluxMoment>
boundaryNormalFluxMoments(const systems::FESystem& system, FieldId field,
                         std::span<const forms::ExteriorBoundaryMeasure> boundaries);

/// Regions where some admissible vector Lagrange test function has nonzero
/// integrated normal flux. The supplied affine rows are closed and include
/// remote masters. An empty cell-region map represents one global region (-1).
[[nodiscard]] std::vector<int> regionsWithFreeNormalFlux(
    const systems::FESystem& system, FieldId field,
    const AffineConstraints& test_constraints, std::span<const int> cell_regions);

/**
 * @brief The faces of @p boundary_marker that its generated active subset
 *        @p active_boundary_marker covers
 *
 * The boundary faces (IMeshAccess::forEachBoundaryFace ids) that carry a rule
 * of positive measure of the subset in the installed cut-integration context:
 * the faces of this rank's owned cells, where the subset is built.  nullopt
 * when @p active_boundary_marker is negative or the context has no such
 * subset (the whole marker then holds); a subset of another marker throws.
 * A strong condition restricted to these faces acts on the degrees of freedom
 * whose basis function has a nonzero trace on the active subset of the marker.
 */
[[nodiscard]] std::optional<std::unordered_set<GlobalIndex>>
activeBoundaryFaces(const systems::FESystem& system, int boundary_marker, int active_boundary_marker);

} // namespace constraints
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_CONSTRAINTS_NORMAL_COMPONENT_CONSTRAINT_H
