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
 * The file also holds what is evaluated with them on the boundary rules of a
 * snapshot: the point frames, a declared per-point law and declared moments
 * (sampleSnapshot), their reduction and finalisation, and the centroid-secant
 * kinematics of finalised means.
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

namespace systems {
class CollectiveCommunicator;
} // namespace systems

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
// Point frames, a declared per-point law and declared moments on the
// boundary rules of a snapshot (sampleSnapshot), reduced across ranks
// (reduceSnapshotSamples) and finalised to means and a sign census
// (finalizeSnapshotSamples).
// ---------------------------------------------------------------------------

/// The point frames sampleSnapshot builds; the value indexes the per-frame
/// arrays of the accumulators and the summary.
enum class SnapshotFrameKind : std::uint8_t {
    /// A point of a retained, rank-owned rule of role Contact on a selected
    /// boundary marker.
    BoundarySubset = 0,
    /// A point of a retained, rank-owned rule of the active side's
    /// exterior-boundary role (activeExteriorBoundaryRole) on a selected
    /// boundary marker.
    ExteriorBoundary = 1
};

/**
 * The frame of a BoundarySubset point at weight w and point x.  The unit
 * vectors are the input vectors divided by their Euclidean norm.
 */
struct BoundarySubsetPointFrame {
    Real weight{0.0};
    std::array<Real, 3> point{};
    /// n: the unit rule normal, negated when the active side is Positive.
    std::array<Real, 3> normal{};
    /// n_b: the unit boundary normal.
    std::array<Real, 3> boundary_normal{};
    /// c = clamp(n . n_b, -1, 1).
    Real cosine{0.0};
    /// -c, and acos(clamp(-c, -1, 1)).
    Real interior_cosine{0.0};
    Real interior_angle{0.0};
    /// m = (n - c n_b) / |n - c n_b|, the unit conormal.
    std::array<Real, 3> conormal{};
    /// t = (n_b x m) / |n_b x m|.
    std::array<Real, 3> tangent{};
    /// u: the value of the declared field slot.
    std::array<Real, 3> field_value{};
    /// s = u . m.
    Real conormal_component{0.0};
};

/// The frame of an ExteriorBoundary point at weight w and point x.
struct ExteriorBoundaryPointFrame {
    Real weight{0.0};
    std::array<Real, 3> point{};
    /// n_b: the unit boundary normal.
    std::array<Real, 3> boundary_normal{};
    /// u: the value of the declared field slot.
    std::array<Real, 3> field_value{};
    /// u . n_b.
    Real normal_component{0.0};
    /// u_t = u - (u . n_b) n_b, its squared norm and its norm.
    std::array<Real, 3> tangential_part{};
    Real tangential_squared{0.0};
    Real tangential_magnitude{0.0};
};

/// The frame of one point: exactly one pointer, the one of @p kind, is set.
struct SnapshotPointFrame {
    SnapshotFrameKind kind{SnapshotFrameKind::BoundarySubset};
    const BoundarySubsetPointFrame* boundary_subset{nullptr};
    const ExteriorBoundaryPointFrame* exterior_boundary{nullptr};
};

/**
 * The inputs of a per-point law: the tag word of the point's boundary marker,
 * the declared field-slot values at the point in slot order, and the
 * marker's coefficient values in declared order.
 */
struct SnapshotLawInputs {
    std::uint32_t tags{0};
    std::span<const Real> fields{};
    std::span<const Real> coefficients{};
};

/**
 * A declared per-point law: writes its outputs (law quantities) from the
 * frame and its inputs only.  A plain function, so it holds no state; the
 * outputs are zero when it is called.
 */
using SnapshotPointLaw = void (*)(const SnapshotPointFrame& frame,
                                  const SnapshotLawInputs& inputs,
                                  std::span<Real> outputs);

/// The quantities of a point frame a SampleQuantity of source Frame names.
enum class SnapshotFrameQuantity : std::uint16_t {
    Point,                // both frames, 3 components
    BoundaryNormal,       // both frames, 3
    FieldValue,           // both frames, 3
    Normal,               // BoundarySubset, 3
    Cosine,               // BoundarySubset, 1
    InteriorCosine,       // BoundarySubset, 1
    InteriorAngle,        // BoundarySubset, 1
    Conormal,             // BoundarySubset, 3
    Tangent,              // BoundarySubset, 3
    ConormalComponent,    // BoundarySubset, 1
    NormalComponent,      // ExteriorBoundary, 1
    TangentialPart,       // ExteriorBoundary, 3
    TangentialSquared,    // ExteriorBoundary, 1
    TangentialMagnitude   // ExteriorBoundary, 1
};

/// A frame quantity (index: a SnapshotFrameQuantity) or a law output (index:
/// the output, one component).
struct SampleQuantity {
    enum class Source : std::uint8_t { Frame, Law };
    Source source{Source::Frame};
    std::uint16_t index{0};
    std::uint8_t components{1};
};

/// The frame quantity @p quantity with its component count.
[[nodiscard]] SampleQuantity frameQuantity(SnapshotFrameQuantity quantity) noexcept;

/// Output @p index of the per-point law.
[[nodiscard]] constexpr SampleQuantity lawOutput(std::uint16_t index) noexcept
{
    return SampleQuantity{SampleQuantity::Source::Law, index, 1};
}

/**
 * The kinds of moment: Integral sums q w per component; SquaredNorm sums
 * (q . q) w, the dot product over the components in index order;
 * AbsoluteIntegral sums |q| w of a one-component quantity.
 */
enum class SampleMomentKind : std::uint8_t { Integral, SquaredNorm, AbsoluteIntegral };

/// A declared moment: one accumulator per component (Integral) or one
/// (SquaredNorm, AbsoluteIntegral), fed at every point of @p frame.
struct SampleMoment {
    SnapshotFrameKind frame{SnapshotFrameKind::BoundarySubset};
    SampleQuantity quantity{};
    SampleMomentKind kind{SampleMomentKind::Integral};
};

/// The number of accumulators of @p moment.
[[nodiscard]] constexpr std::size_t sampleMomentWidth(const SampleMoment& moment) noexcept
{
    return moment.kind == SampleMomentKind::Integral ? moment.quantity.components : 1u;
}

/// A selected boundary marker, its tag word and its coefficient values in
/// declared order (the law's inputs).
struct SnapshotSampleMarker {
    int marker{-1};
    std::uint32_t tags{0};
    std::vector<Real> coefficients{};
};

/// The texts sampleSnapshot throws (std::invalid_argument), by the check that
/// fails; they are the caller's data.
struct SnapshotSampleTexts {
    std::string_view incomplete_revision{};
    std::string_view inactive_side{};
    std::string_view missing_field{};
    std::string_view mismatched_rule_points{};
    std::string_view invalid_exterior_boundary_geometry{};
    std::string_view degenerate_exterior_boundary_normal{};
    std::string_view nonfinite_exterior_boundary_field{};
    std::string_view nonfinite_tangential_part{};
    std::string_view invalid_boundary_subset_geometry{};
    std::string_view degenerate_boundary_subset_normal{};
    std::string_view degenerate_conormal{};
    std::string_view degenerate_tangent{};
    std::string_view nonfinite_boundary_subset_field{};
};

/**
 * What sampleSnapshot samples: the active side (Negative or Positive), the
 * selected boundary markers in strictly ascending order, the evaluator of
 * the one declared field slot, the moments, the census quantity (a
 * one-component quantity of census_frame) and the per-point law with its
 * output count.  The law is not part of any digest or comparison.
 */
struct SnapshotSampleSpec {
    geometry::CutIntegrationSide active_side{geometry::CutIntegrationSide::Negative};
    std::vector<SnapshotSampleMarker> markers{};
    const SnapshotVectorEvaluator* field{nullptr};
    std::vector<SampleMoment> moments{};
    std::optional<SampleQuantity> census_quantity{};
    SnapshotFrameKind census_frame{SnapshotFrameKind::BoundarySubset};
    SnapshotPointLaw law{nullptr};
    std::size_t law_output_count{0};
    SnapshotSampleTexts texts{};
};

/**
 * The additive samples of every selected marker: per frame kind the point
 * count and the measure (the sum of the weights), one sum per accumulator of
 * the moments in declared order, and the census counts (points whose census
 * quantity is above and below zero; the other points of the census frame
 * count as zero).
 */
struct SnapshotSampleAccumulators {
    struct Marker {
        int marker{-1};
        std::array<std::uint64_t, 2> point_counts{};
        std::array<Real, 2> measures{};
        std::vector<Real> sums{};
        std::uint64_t census_above{0};
        std::uint64_t census_below{0};
    };
    /// The moments the sums hold, in order.
    std::vector<SampleMoment> moments{};
    /// The frame the census counts, when there is a census.
    std::optional<SnapshotFrameKind> census_frame{};
    std::vector<Marker> markers{};
};

/// The sign census of a marker: Absent when its census frame has no positive
/// measure (or there is no census), otherwise from the above/below counts.
enum class SignCensus : std::uint8_t { Absent, Zero, Positive, Negative, Mixed };

/// The sign census of counts @p above and @p below over a frame of measure
/// @p measure: Absent unless the measure is positive; otherwise Mixed when
/// both counts are nonzero, Positive or Negative when only that one is, and
/// Zero when neither is.
[[nodiscard]] SignCensus signCensusOf(Real measure, std::uint64_t above, std::uint64_t below) noexcept;

/// The finalised samples: the means (sum * (1 / measure) of the moment's
/// frame; absent unless that measure is positive), one per accumulator, and
/// the sign census.
struct SnapshotSampleSummary {
    struct Marker {
        int marker{-1};
        std::array<std::uint64_t, 2> point_counts{};
        std::array<Real, 2> measures{};
        std::vector<std::optional<Real>> means{};
        SignCensus census{SignCensus::Absent};
    };
    std::vector<Marker> markers{};
};

/**
 * Samples the retained, rank-owned rules of @p snapshot (rules() order,
 * points in rule order) of role Contact and of the active side's
 * exterior-boundary role whose boundary marker is selected: builds each
 * point's frame, calls the law and adds the point to its marker's
 * accumulators.  Throws std::invalid_argument with the texts of @p spec when
 * the snapshot is not revision-complete, the side is not Negative or
 * Positive, a marker is selected without a field that evaluates values, or
 * a point's geometry or field value cannot form its frame.
 */
[[nodiscard]] SnapshotSampleAccumulators sampleSnapshot(
    const LevelSetGeometrySnapshot& snapshot,
    const SnapshotSampleSpec& spec);

/**
 * Sums every count, measure and accumulator of @p samples over the ranks of
 * @p comm, one collective per value in marker order (collectiveSumSize for
 * counts, collectiveSumDouble for reals).  Collective; every rank holds the
 * same markers and moments.
 */
void reduceSnapshotSamples(SnapshotSampleAccumulators& samples,
                           const systems::CollectiveCommunicator& comm);

/// The means and sign census of @p samples.
[[nodiscard]] SnapshotSampleSummary finalizeSnapshotSamples(
    const SnapshotSampleAccumulators& samples);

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
