/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_INTERFACES_SNAPSHOTFIELDEVALUATOR_H
#define SVMP_FE_INTERFACES_SNAPSHOTFIELDEVALUATOR_H

/**
 * @file SnapshotFieldEvaluator.h
 * @brief Point evaluators of FE fields at snapshot rule points.
 *
 * The evaluators return the value (and the physical or reference gradient)
 * of one FE field at a reference point of a parent cell, from a solution
 * vector in FE order: the callbacks for evaluating fields on level-set
 * geometry snapshots (LevelSetGeometrySnapshot.h).  What they read of the field is a
 * SnapshotFieldAccess, which systems::snapshotFieldAccess builds from an FE
 * system.
 *
 * The file also holds the sign census of counts under a measure and the
 * centroid-secant kinematics of finalised means.
 */

#include "Core/Types.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {

namespace assembly {
class IMeshAccess;
} // namespace assembly

namespace spaces {
class FunctionSpace;
} // namespace spaces

namespace interfaces {

/// What a snapshot field evaluator reads of one FE field.
struct SnapshotFieldAccess {
    /// The function space of the field.
    std::shared_ptr<const spaces::FunctionSpace> space{};
    /// The number of components of the field.
    int components{1};
    /// The offset of the field's DOFs in the solution vector.
    GlobalIndex dof_offset{-1};
    /// The mesh of the field; called when an evaluator needs it.
    std::function<const assembly::IMeshAccess&()> mesh{};
    /// The field's DOFs of a cell, looked up at every use.
    std::function<std::span<const GlobalIndex>(GlobalIndex cell)> cell_dofs{};
};

/**
 * @brief Vector values and physical gradients of a vector field.
 *
 * The field must have at least the mesh dimension of components.  A product
 * of a plain H1 scalar space is evaluated with one basis evaluation shared
 * by the components (bitwise as ProductSpace::evaluate and
 * evaluate_jacobian) unless @p allow_scalar_product_fast_path is false.  The
 * evaluator keeps the coefficients and geometry mapping of the last cell, so
 * it is single-threaded. @p diagnostic_context prefixes errors and
 * @p field_name identifies the vector quantity in them.
 */
[[nodiscard]] SnapshotVectorEvaluator makeSnapshotVectorFieldEvaluator(
    const SnapshotFieldAccess& field,
    std::span<const Real> solution,
    std::string_view diagnostic_context,
    bool allow_scalar_product_fast_path = true,
    std::string_view field_name = "vector");

/// Values and reference gradients of a scalar field (one component).
[[nodiscard]] LevelSetGeometryScalarEvaluator makeSnapshotScalarFieldEvaluator(
    const SnapshotFieldAccess& field,
    std::span<const Real> solution,
    std::string_view diagnostic_context);

// ---------------------------------------------------------------------------
// The sign census of counts under a measure.
// ---------------------------------------------------------------------------

/// The sign census of a boundary's points: Absent when its measure is not
/// positive, otherwise from the counts of points above and below zero.
enum class SignCensus : std::uint8_t { Absent, Zero, Positive, Negative, Mixed };

/// The sign census of counts @p above and @p below over a measure
/// @p measure: Absent unless the measure is positive; otherwise Mixed when
/// both counts are nonzero, Positive or Negative when only that one is, and
/// Zero when neither is.
[[nodiscard]] SignCensus signCensusOf(Real measure, std::uint64_t above, std::uint64_t below) noexcept;

// ---------------------------------------------------------------------------
// Centroid-secant kinematics: the secant speed of a marker's measure-weighted
// mean position between two finalised samples, projected on their mean
// direction.
// ---------------------------------------------------------------------------

/// The finalised mean position, mean direction and mean field speed of one
/// marker, with its measure.
struct CentroidSample {
    int marker{-1};
    Real measure{0.0};
    std::array<Real, 3> mean_position{};
    std::array<Real, 3> mean_direction{};
    std::optional<Real> mean_field_speed{};
};

/// The earlier endpoint: its accepted step and time, its stage time, stage
/// state revision and snapshot revision key, and its samples.
struct CentroidSecantEndpoint {
    std::uint64_t accepted_step{0};
    Real accepted_time{0.0};
    Real stage_time{0.0};
    std::uint64_t stage_state_revision{0};
    std::uint64_t snapshot_revision_key{0};
    std::span<const CentroidSample> samples{};
};

/**
 * The centroid-secant kinematics of one marker between two endpoints: the
 * earlier endpoint's words, the stage time interval, the earlier mean
 * position, the unit projection direction (the normalised sum of the two
 * unit mean directions), the projected centroid speed (the projected
 * displacement of the mean position over the interval), the current mean
 * field speed and their difference.
 */
struct CentroidSecantKinematics {
    int boundary_marker{-1};
    std::uint64_t previous_accepted_step{0};
    Real previous_accepted_time{0.0};
    Real previous_stage_time{0.0};
    std::uint64_t previous_stage_state_revision{0};
    std::uint64_t previous_snapshot_revision_key{0};
    Real stage_time_interval{0.0};
    std::array<Real, 3> previous_mean_position{};
    std::array<Real, 3> projection_direction{};
    Real projected_centroid_speed{0.0};
    Real mean_field_speed{0.0};
    Real field_minus_geometric_speed{0.0};

    [[nodiscard]] friend bool operator==(const CentroidSecantKinematics&,
                                         const CentroidSecantKinematics&) = default;
};

/**
 * The kinematics of every current sample with a positive measure, a mean
 * field speed and finite means whose marker has such a sample at
 * @p previous too, in the order of @p current.  Empty unless
 * @p current_step > previous.accepted_step and the earlier accepted time,
 * both stage times and their interval are finite, the interval is positive
 * and the earlier stage state revision and snapshot key are nonzero.  A
 * marker is skipped when a mean direction has a norm not above 64 eps, the
 * two unit directions do not have a positive dot product, their sum has a
 * norm not above 64 eps, or a speed is not finite.
 */
[[nodiscard]] std::vector<CentroidSecantKinematics> deriveCentroidSecantKinematics(
    const CentroidSecantEndpoint& previous,
    std::uint64_t current_step,
    Real current_stage_time,
    std::span<const CentroidSample> current);

/**
 * The first of the five consistency checks of a recorded @p secant against
 * the current sample @p current that fails, each finiteValuesAgree with
 * @p factor: 0 the projection direction has unit norm (the square root of
 * the sum of its squared components from +0.0); 1 the interval is
 * @p current_stage_time minus the earlier stage time; 2 the projected speed
 * is the projected displacement (the sum from +0.0 of the components of the
 * mean position's change times the direction) over the interval; 3 the
 * field speed is the current mean field speed; 4 the mismatch is the field
 * speed minus the projected speed.  std::nullopt when all five hold.
 */
[[nodiscard]] std::optional<std::size_t> centroidSecantKinematicsFailure(
    const CentroidSecantKinematics& secant,
    const CentroidSample& current,
    Real current_stage_time,
    Real factor) noexcept;

} // namespace interfaces
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_INTERFACES_SNAPSHOTFIELDEVALUATOR_H
