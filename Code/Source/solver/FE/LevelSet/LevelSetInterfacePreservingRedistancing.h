#pragma once

/**
 * @file
 * @ingroup fe_level_set
 * @brief Redistancing of a P1 level set to the exact distance of its own zero
 *        polygon, with the open polygon ends continued across the boundary.
 */

#include "Assembly/Assembler.h"
#include "Core/Types.h"
#include "Dofs/DofHandler.h"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace svmp::FE::level_set {

/**
 * @brief Outcome of one redistancing.  All values are communicator-global.
 */
struct LevelSetZeroPolygonRedistancingResult {
    bool success{false};
    // True when at least one coefficient changed.
    bool applied{false};
    std::size_t interface_segments{0u};
    // Polygon end points that lie on one segment only (on the mesh boundary,
    // e.g. contact points); each is continued by a ray.
    std::size_t open_ends{0u};
    std::size_t redistanced_dofs{0u};
    Real max_abs_change{0.0};
    std::string diagnostic{};
};

/**
 * @brief Replace every nodal value by the signed distance to the zero polygon.
 *
 * The zero polygon is the piecewise-linear zero set of the P1 field (one
 * segment per cut triangle, edge crossings computed in a canonical edge
 * orientation so that neighbouring cells share them bitwise).  An end point
 * that belongs to a single segment lies on the mesh boundary (a contact point
 * on a boundary, or an interface leaving through an open boundary); there the
 * end segment is continued by a ray beyond the boundary, so that near a
 * contact point the new field is the distance to the continued interface
 * line and its gradient keeps the discrete contact angle.  Each value is
 * isovalue -/+ min(distance to segments, distance to rays), with the sign of
 * the input value (negative for values below the isovalue).
 *
 * Where the zero polygon is straight inside a cell, the new values keep its
 * edge crossings exactly; elsewhere the crossings move by second-order
 * amounts.  Callers that must keep the interface (for example the active-side
 * measure) correct the result locally afterwards, e.g. with
 * reconcileLevelSetWithKinematicFlux() and a zero velocity, which restores the
 * lumped interface position node by node and leaves pure rescalings
 * untouched.
 *
 * Supported cells are affine Triangle3 with one scalar DOF per vertex.  The
 * coefficient span is the complete (replicated) field slice.  On a
 * distributed mesh every rank contributes the segments of its owned cells,
 * the segment list is gathered on the DOF communicator, and each value is a
 * minimum over that common list, so the result does not depend on the
 * partition.  There is no numerical parameter.
 */
[[nodiscard]] LevelSetZeroPolygonRedistancingResult
redistanceLevelSetToZeroPolygon(const assembly::IMeshAccess& mesh,
                                const dofs::DofHandler& level_set_dofs,
                                Real isovalue,
                                std::span<const Real> level_set,
                                std::vector<Real>& redistanced_level_set);

/**
 * @brief All DOFs of the cells that contain at least one of @p dofs
 *        (ascending, communicator-global, identical on every rank).
 */
[[nodiscard]] std::vector<std::size_t> levelSetDofCellClosure(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    std::span<const std::size_t> dofs);

/**
 * @brief Interface motion scale for the redistancing trigger.
 *
 * max_speed is the largest nodal speed |w| over the nodes of cut cells
 * (cells whose vertex values lie on both sides of the isovalue): the
 * vertices of a P1 velocity, every Lagrange node of a higher-order velocity
 * whose space is given; min_edge is the smallest edge length of those cells.
 * Communicator-global.
 */
struct LevelSetInterfaceMotionScale {
    bool success{false};
    Real max_speed{0.0};
    Real min_edge{0.0};
    std::string diagnostic{};
};

[[nodiscard]] LevelSetInterfaceMotionScale levelSetInterfaceMotionScale(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    const dofs::DofHandler& velocity_dofs,
    Real isovalue,
    std::span<const Real> level_set,
    std::span<const Real> velocity,
    const spaces::FunctionSpace* velocity_space = nullptr);

/// Largest speed of a cell's velocity at the equispaced Lagrange points of
/// its order on the reference simplex of the given dimension.
[[nodiscard]] Real levelSetVelocityNodalSpeed(const spaces::FunctionSpace& velocity_space,
                                              GlobalIndex cell,
                                              int dimension,
                                              const std::vector<Real>& cell_coefficients);

/**
 * @brief Change of the zero polygon between two P1 fields on the same mesh.
 */
struct LevelSetZeroPolygonChange {
    bool success{false};
    // Largest displacement of an edge crossing present in both fields.
    Real max_crossing_shift{0.0};
    // Largest distance from an open end (boundary crossing) of the first
    // field to the nearest open end of the second.
    Real max_open_end_shift{0.0};
    // Largest coordinate magnitude of the vertices of the cells cut in either
    // field: the scale of the rounding of every crossing, and so of both
    // shifts above.
    Real coordinate_scale{0.0};
    // Owned cells whose set of cut edges differs.
    std::size_t cells_with_changed_cut{0u};
    std::size_t open_ends_first{0u};
    std::size_t open_ends_second{0u};
    std::string diagnostic{};
};

[[nodiscard]] LevelSetZeroPolygonChange measureLevelSetZeroPolygonChange(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    Real isovalue,
    std::span<const Real> first,
    std::span<const Real> second);

/**
 * @brief True when @p candidate moves no shared crossing and no open end of
 *        the zero set farther than @p reference does, beyond the rounding of
 *        the measured coordinates.
 *
 * Both changes are successful measures (measureLevelSetZeroPolygonChange or
 * measureLevelSetZeroSurfaceChange) from the same first field.  A shift of
 * the candidate that exceeds the reference's is still no farther when the
 * excess is within 128 machine epsilons of the larger coordinate scale of the
 * two (systems::finiteResidualWithin, which takes the scale as at least one).
 * The factor bounds the rounding of two shifts to first order, in units of
 * epsilon times the coordinate scale: each coordinate of a crossing
 * x_a + s (x_b - x_a), s = f_a / (f_a - f_b), is within about 7 of the exact
 * crossing of its two values (rounding of s, of the edge difference, of the
 * product and of the sum), a point of three coordinates within 12; a shift
 * adds the rounding of its two points and of the distance itself (in 3D a
 * midpoint and a projection onto a segment), at most about 40 in all; two
 * shifts measured from one first field differ by rounding alone by at most
 * about 80.  The outcome therefore does not depend on the rounding of the
 * coordinates, which the reduction order of the restored values or a change
 * below the solver tolerances can move, while a larger excess is still
 * refused.  The result depends only on the two communicator-global
 * measures, so it is the same on every rank.
 */
[[nodiscard]] bool levelSetZeroSetChangeNoFarther(const LevelSetZeroPolygonChange& candidate,
                                                  const LevelSetZeroPolygonChange& reference) noexcept;

} // namespace svmp::FE::level_set
