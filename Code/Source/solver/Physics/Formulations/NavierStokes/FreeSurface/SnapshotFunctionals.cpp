/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/SnapshotFunctionals.h"

#include "FE/Interfaces/SnapshotFieldEvaluator.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

using namespace svmp::FE;
using namespace svmp::FE::interfaces;

namespace {

// The texts of the layout's boundary markers (activeSideBoundaryMarkers).
constexpr SnapshotMarkerTexts kLayoutMarkerTexts{
    .exterior_boundary_rule_without_marker =
        "free-surface functional encountered exterior-boundary geometry without a physical marker",
    .contact_rule_without_marker =
        "free-surface functional encountered contact geometry without a physical marker",
};

// The texts of the contact samples (sampleSnapshot).
constexpr SnapshotSampleTexts kContactSampleTexts{
    .incomplete_revision =
        "free-surface dynamic-contact evaluation requires a revision-complete snapshot",
    .inactive_side =
        "free-surface dynamic-contact evaluation requires a physical liquid side",
    .missing_field =
        "free-surface dynamic-contact evaluation requires a velocity evaluator",
    .mismatched_rule_points =
        "free-surface dynamic-contact rule has inconsistent reference and physical point counts",
    .invalid_exterior_boundary_geometry =
        "free-surface dynamic-contact wall rule has invalid physical geometry",
    .degenerate_exterior_boundary_normal =
        "free-surface dynamic-contact wall rule has a degenerate normal",
    .nonfinite_exterior_boundary_field =
        "free-surface dynamic-contact wall velocity evaluator returned a non-finite value",
    .nonfinite_tangential_part =
        "free-surface dynamic-contact wall slip is non-finite",
    .invalid_boundary_subset_geometry =
        "free-surface dynamic-contact rule has invalid physical geometry",
    .degenerate_boundary_subset_normal =
        "free-surface dynamic-contact rule has a degenerate normal",
    .degenerate_conormal =
        "free-surface dynamic-contact rule has no wall-tangential footprint direction",
    .degenerate_tangent =
        "free-surface dynamic-contact rule has no oriented contact-line tangent",
    .nonfinite_boundary_subset_field =
        "free-surface dynamic-contact velocity evaluator returned a non-finite value",
};

// The coefficient slots of a wall's contact law, in declared order: the
// group's surface tension, then the wall's coefficients.
enum ContactCoefficient : std::size_t {
    kSurfaceTension,
    kEquilibriumAngle,
    kMobility,
    kSlipLength,
    kDynamicViscosity,
};

// The outputs of the contact law.
enum ContactLawOutput : std::uint16_t {
    kConstitutiveResidual,
    kLineFrictionDensity,
    kSlipDissipationDensity,
    kContactLawOutputCount,
};

// The contact law at a point.  At a contact point (frame BoundarySubset, s
// the conormal component of the velocity, cos theta_d the interior cosine)
// the constitutive residual L s - gamma (cos theta_e - cos theta_d) and the
// line-friction density L s s, with L = 1 / M for the dynamic Ren-E law and
// 0 for a prescribed angle; at a wetted-wall point (frame ExteriorBoundary)
// the Navier slip density (mu / l) |u_t|^2.
void contactPointLaw(const SnapshotPointFrame& frame,
                     const SnapshotLawInputs& inputs,
                     std::span<Real> outputs)
{
    const auto& coefficients = inputs.coefficients;
    if (frame.kind == SnapshotFrameKind::ExteriorBoundary) {
        outputs[kSlipDissipationDensity] =
            coefficients[kDynamicViscosity] / coefficients[kSlipLength] *
            frame.exterior_boundary->tangential_squared;
        return;
    }
    const Real line_friction =
        static_cast<FreeSurfaceContactLaw>(inputs.tags) ==
                FreeSurfaceContactLaw::DynamicRenE
            ? Real{1.0} / coefficients[kMobility]
            : Real{0.0};
    const Real equilibrium_cosine =
        std::cos(coefficients[kEquilibriumAngle]);
    const Real contact_speed = frame.boundary_subset->conormal_component;
    outputs[kConstitutiveResidual] =
        line_friction * contact_speed -
        coefficients[kSurfaceTension] *
            (equilibrium_cosine - frame.boundary_subset->interior_cosine);
    outputs[kLineFrictionDensity] =
        line_friction * contact_speed * contact_speed;
}

using WallState = FreeSurfaceDynamicContactWallState;

// One moment of the contact samples and the wall-state fields it fills: its
// sum (or three sums) and, when the record keeps one, its mean (a vector mean
// absent on a wall without measure is zero).
struct ContactMoment {
    SampleMoment moment{};
    Real WallState::* sum{nullptr};
    std::array<Real, 3> WallState::* sums{nullptr};
    std::optional<Real> WallState::* mean{nullptr};
    std::array<Real, 3> WallState::* means{nullptr};
};

const std::vector<ContactMoment>& contactMoments()
{
    constexpr auto subset = SnapshotFrameKind::BoundarySubset;
    constexpr auto exterior = SnapshotFrameKind::ExteriorBoundary;
    using Q = SnapshotFrameQuantity;
    using K = SampleMomentKind;
    static const std::vector<ContactMoment> moments{
        {{subset, frameQuantity(Q::InteriorAngle), K::Integral},
         &WallState::dynamic_angle_integral, nullptr,
         &WallState::mean_dynamic_angle_radians, nullptr},
        {{subset, frameQuantity(Q::InteriorCosine), K::Integral},
         &WallState::dynamic_cosine_integral, nullptr,
         &WallState::mean_dynamic_cosine, nullptr},
        {{subset, frameQuantity(Q::ConormalComponent), K::Integral},
         &WallState::contact_speed_integral, nullptr,
         &WallState::mean_contact_speed, nullptr},
        {{subset, frameQuantity(Q::ConormalComponent), K::SquaredNorm},
         &WallState::contact_speed_squared_integral, nullptr, nullptr, nullptr},
        {{subset, lawOutput(kConstitutiveResidual), K::Integral},
         &WallState::constitutive_residual_integral, nullptr,
         &WallState::mean_constitutive_residual, nullptr},
        {{subset, lawOutput(kConstitutiveResidual), K::AbsoluteIntegral},
         &WallState::absolute_constitutive_residual_integral, nullptr,
         &WallState::mean_absolute_constitutive_residual, nullptr},
        {{subset, lawOutput(kLineFrictionDensity), K::Integral},
         &WallState::line_friction_dissipation, nullptr, nullptr, nullptr},
        {{subset, frameQuantity(Q::Point), K::Integral},
         nullptr, &WallState::contact_position_integral,
         nullptr, &WallState::mean_contact_position},
        {{subset, frameQuantity(Q::BoundaryNormal), K::Integral},
         nullptr, &WallState::wall_normal_integral,
         nullptr, &WallState::mean_wall_normal},
        {{subset, frameQuantity(Q::Conormal), K::Integral},
         nullptr, &WallState::footprint_direction_integral,
         nullptr, &WallState::mean_footprint_direction},
        {{subset, frameQuantity(Q::Tangent), K::Integral},
         nullptr, &WallState::contact_line_tangent_integral,
         nullptr, &WallState::mean_contact_line_tangent},
        {{exterior, frameQuantity(Q::TangentialMagnitude), K::Integral},
         &WallState::wall_slip_speed_integral, nullptr,
         &WallState::mean_wall_slip_speed, nullptr},
        {{exterior, frameQuantity(Q::TangentialSquared), K::Integral},
         &WallState::wall_slip_speed_squared_integral, nullptr, nullptr, nullptr},
        {{exterior, lawOutput(kSlipDissipationDensity), K::Integral},
         &WallState::wall_slip_dissipation, nullptr, nullptr, nullptr},
        {{exterior, frameQuantity(Q::TangentialPart), K::Integral},
         nullptr, &WallState::wall_tangential_velocity_integral,
         nullptr, &WallState::mean_wall_tangential_velocity},
    };
    return moments;
}

constexpr auto kContactFrame =
    static_cast<std::size_t>(SnapshotFrameKind::BoundarySubset);
constexpr auto kWettedWallFrame =
    static_cast<std::size_t>(SnapshotFrameKind::ExteriorBoundary);

// The samples of the walls of @p state (its additive fields).
SnapshotSampleAccumulators contactSamples(
    const FreeSurfaceDynamicContactState& state)
{
    SnapshotSampleAccumulators samples;
    for (const auto& row : contactMoments()) {
        samples.moments.push_back(row.moment);
    }
    samples.census_frame = SnapshotFrameKind::BoundarySubset;
    samples.markers.reserve(state.walls.size());
    for (const auto& wall : state.walls) {
        SnapshotSampleAccumulators::Marker marker;
        marker.marker = wall.boundary_marker;
        marker.point_counts[kContactFrame] = wall.owned_quadrature_point_count;
        marker.point_counts[kWettedWallFrame] =
            wall.owned_wetted_wall_quadrature_point_count;
        marker.measures[kContactFrame] = wall.owned_contact_measure;
        marker.measures[kWettedWallFrame] = wall.owned_wetted_wall_measure;
        for (const auto& row : contactMoments()) {
            if (row.sum != nullptr) {
                marker.sums.push_back(wall.*row.sum);
            } else {
                const auto& sums = wall.*row.sums;
                marker.sums.insert(marker.sums.end(), sums.begin(), sums.end());
            }
        }
        marker.census_above = wall.owned_advancing_point_count;
        marker.census_below = wall.owned_receding_point_count;
        samples.markers.push_back(std::move(marker));
    }
    return samples;
}

// The additive fields of @p wall from its samples; the stationary count is
// the census remainder.
void assignContactSamples(const SnapshotSampleAccumulators::Marker& samples,
                          WallState& wall)
{
    wall.owned_quadrature_point_count = samples.point_counts[kContactFrame];
    wall.owned_advancing_point_count = samples.census_above;
    wall.owned_receding_point_count = samples.census_below;
    wall.owned_stationary_point_count = samples.point_counts[kContactFrame] -
                                        samples.census_above -
                                        samples.census_below;
    wall.owned_contact_measure = samples.measures[kContactFrame];
    wall.owned_wetted_wall_quadrature_point_count =
        samples.point_counts[kWettedWallFrame];
    wall.owned_wetted_wall_measure = samples.measures[kWettedWallFrame];
    std::size_t offset = 0u;
    for (const auto& row : contactMoments()) {
        if (row.sum != nullptr) {
            wall.*row.sum = samples.sums.at(offset);
        } else {
            for (std::size_t component = 0u; component < 3u; ++component) {
                (wall.*row.sums)[component] = samples.sums.at(offset + component);
            }
        }
        offset += sampleMomentWidth(row.moment);
    }
}

// The means and motion of @p wall from its finalised samples.
void assignContactMeans(const SnapshotSampleSummary::Marker& summary,
                        WallState& wall)
{
    std::size_t offset = 0u;
    for (const auto& row : contactMoments()) {
        if (row.mean != nullptr) {
            wall.*row.mean = summary.means.at(offset);
        } else if (row.means != nullptr) {
            for (std::size_t component = 0u; component < 3u; ++component) {
                (wall.*row.means)[component] =
                    summary.means.at(offset + component).value_or(Real{0.0});
            }
        }
        offset += sampleMomentWidth(row.moment);
    }
    switch (summary.census) {
    case SignCensus::Absent: wall.motion = FreeSurfaceContactMotion::Absent; break;
    case SignCensus::Zero: wall.motion = FreeSurfaceContactMotion::Stationary; break;
    case SignCensus::Positive: wall.motion = FreeSurfaceContactMotion::Advancing; break;
    case SignCensus::Negative: wall.motion = FreeSurfaceContactMotion::Receding; break;
    case SignCensus::Mixed: wall.motion = FreeSurfaceContactMotion::Mixed; break;
    }
}

} // namespace

FreeSurfaceDiscreteFunctionalParameters freeSurfaceDiscreteFunctionalParameters(
    const FE::level_set::FunctionalGroupDeclaration& declaration)
{
    using Coefficient = post::FreeSurfaceFunctionalCoefficient;
    using Wall = post::FreeSurfaceBoundaryCoefficient;
    // A declared value, or the coefficient's default when the declaration gives none.
    const auto real = [](const std::optional<FE::params::Value>& value) {
        return value.has_value() ? FE::params::get<Real>(*value).value_or(Real{0.0}) : Real{0.0};
    };
    FreeSurfaceDiscreteFunctionalParameters parameters;
    parameters.active_side = declaration.active_side;
    parameters.surface_tension = real(declaration.coefficients[Coefficient::surface_tension]);
    parameters.volume_multiplier = real(declaration.coefficients[Coefficient::volume_multiplier]);
    for (const auto& boundary : declaration.boundaries) {
        const Real angle = real(boundary.coefficients[Wall::equilibrium_contact_angle_radians]);
        parameters.young_wall_coefficients.push_back(
            {.boundary_marker = boundary.marker, .equilibrium_contact_angle_radians = angle});
        if ((boundary.tags & StageEvaluated) == 0u) {
            continue;
        }
        parameters.dynamic_contact_coefficients.push_back(
            {.boundary_marker = boundary.marker,
             .equilibrium_contact_angle_radians = angle,
             .law = static_cast<FreeSurfaceContactLaw>(boundary.tags),
             .mobility = real(boundary.coefficients[Wall::mobility]),
             .slip_length = real(boundary.coefficients[Wall::slip_length]),
             .dynamic_viscosity = real(boundary.coefficients[Wall::dynamic_viscosity])});
    }
    return parameters;
}

FreeSurfaceDiscreteFunctionalState freeSurfaceDiscreteFunctionalLayout(
    const LevelSetGeometrySnapshot& snapshot,
    const FreeSurfaceDiscreteFunctionalParameters& parameters)
{
    if (!snapshot.revision().complete()) {
        throw std::invalid_argument(
            "free-surface functional requires a revision-complete snapshot");
    }
    if (!std::isfinite(parameters.surface_tension) ||
        parameters.surface_tension < Real{0.0}) {
        throw std::invalid_argument(
            "free-surface functional requires finite nonnegative surface tension");
    }
    if (!std::isfinite(parameters.volume_multiplier)) {
        throw std::invalid_argument(
            "free-surface functional requires a finite volume multiplier");
    }
    std::map<int, FreeSurfaceDiscreteWallFunctionalState> walls;
    std::vector<int> declared_walls;
    for (const auto& coefficient : parameters.young_wall_coefficients) {
        if (coefficient.boundary_marker < 0 ||
            !std::isfinite(
                coefficient.equilibrium_contact_angle_radians) ||
            !(coefficient.equilibrium_contact_angle_radians > Real{0.0}) ||
            !(coefficient.equilibrium_contact_angle_radians <
              std::numbers::pi_v<Real>)) {
            throw std::invalid_argument(
                "free-surface functional wall coefficient requires a nonnegative marker and an angle strictly between zero and pi");
        }
        FreeSurfaceDiscreteWallFunctionalState wall;
        wall.boundary_marker = coefficient.boundary_marker;
        wall.equilibrium_contact_angle_radians =
            coefficient.equilibrium_contact_angle_radians;
        if (!walls.emplace(coefficient.boundary_marker, wall).second) {
            throw std::invalid_argument(
                "free-surface functional has duplicate coefficients for one physical boundary");
        }
        declared_walls.push_back(coefficient.boundary_marker);
    }

    FreeSurfaceDiscreteFunctionalState state;
    state.snapshot_revision_key =
        snapshot.revision().snapshot_revision_key;
    state.active_side = parameters.active_side;
    state.surface_tension = parameters.surface_tension;
    state.volume_multiplier = parameters.volume_multiplier;

    // The walls with a coefficient and every wall the snapshot's domains or
    // its owned retained rules of the liquid side touch.
    const auto boundary_markers = activeSideBoundaryMarkers(
        snapshot, parameters.active_side, declared_walls, kLayoutMarkerTexts);
    state.walls.reserve(boundary_markers.size());
    for (const int boundary_marker : boundary_markers) {
        auto& wall = walls[boundary_marker];
        wall.boundary_marker = boundary_marker;
        state.walls.push_back(wall);
    }
    return state;
}

FreeSurfaceDiscreteFunctionalVariationState
freeSurfaceDiscreteFunctionalVariationLayout(
    const LevelSetGeometrySnapshot& snapshot,
    const FreeSurfaceDiscreteFunctionalParameters& parameters)
{
    if (parameters.active_side != geometry::CutIntegrationSide::Negative &&
        parameters.active_side != geometry::CutIntegrationSide::Positive) {
        throw std::invalid_argument(
            "free-surface functional first variation requires a physical liquid side");
    }

    // The layout's validation and wall canonicalization, so the walls of
    // the variation are the walls of the record.
    const auto layout = freeSurfaceDiscreteFunctionalLayout(snapshot, parameters);

    FreeSurfaceDiscreteFunctionalVariationState state;
    state.snapshot_revision_key = layout.snapshot_revision_key;
    state.active_side = layout.active_side;
    state.surface_tension = layout.surface_tension;
    state.volume_multiplier = layout.volume_multiplier;
    state.walls.reserve(layout.walls.size());
    for (const auto& layout_wall : layout.walls) {
        state.walls.push_back(
            FreeSurfaceDiscreteWallFunctionalVariationState{
                .boundary_marker = layout_wall.boundary_marker,
                .equilibrium_contact_angle_radians =
                    layout_wall.equilibrium_contact_angle_radians,
            });
    }
    return state;
}

void finalizeFreeSurfaceDynamicContactState(
    FreeSurfaceDynamicContactState& state)
{
    // The means and sign census of every wall (FE::interfaces::
    // finalizeSnapshotSamples); the checks, dissipations and totals stay here.
    const auto summary = finalizeSnapshotSamples(contactSamples(state));
    state.owned_contact_measure = Real{0.0};
    state.owned_wetted_wall_measure = Real{0.0};
    state.line_friction_dissipation = Real{0.0};
    state.wall_slip_dissipation = Real{0.0};
    state.total_dissipation = Real{0.0};
    for (std::size_t wall_index = 0u; wall_index < state.walls.size();
         ++wall_index) {
        auto& wall = state.walls[wall_index];
        const bool prescribed_angle =
            wall.law == FreeSurfaceContactLaw::PrescribedAngle;
        const bool dynamic_ren_e =
            wall.law == FreeSurfaceContactLaw::DynamicRenE;
        const auto count = wall.owned_advancing_point_count +
                           wall.owned_receding_point_count +
                           wall.owned_stationary_point_count;
        const auto finite_array = [](const auto& values) {
            return std::all_of(values.begin(), values.end(), [](Real value) {
                return std::isfinite(value);
            });
        };
        if (wall.boundary_marker < 0 ||
            !std::isfinite(wall.equilibrium_contact_angle_radians) ||
            !(wall.equilibrium_contact_angle_radians > Real{0.0}) ||
            !(wall.equilibrium_contact_angle_radians <
              std::numbers::pi_v<Real>) ||
            !std::isfinite(wall.mobility) ||
            (!prescribed_angle && !dynamic_ren_e) ||
            (dynamic_ren_e && !(wall.mobility > Real{0.0})) ||
            (prescribed_angle && wall.mobility != Real{0.0}) ||
            !std::isfinite(wall.slip_length) ||
            !(wall.slip_length > Real{0.0}) ||
            !std::isfinite(wall.dynamic_viscosity) ||
            !(wall.dynamic_viscosity > Real{0.0}) ||
            count != wall.owned_quadrature_point_count ||
            !std::isfinite(wall.owned_contact_measure) ||
            wall.owned_contact_measure < Real{0.0} ||
            ((wall.owned_contact_measure > Real{0.0}) !=
             (wall.owned_quadrature_point_count > 0u)) ||
            !std::isfinite(wall.dynamic_angle_integral) ||
            !std::isfinite(wall.dynamic_cosine_integral) ||
            !std::isfinite(wall.contact_speed_integral) ||
            !std::isfinite(wall.contact_speed_squared_integral) ||
            wall.contact_speed_squared_integral < Real{0.0} ||
            !std::isfinite(wall.constitutive_residual_integral) ||
            !std::isfinite(
                wall.absolute_constitutive_residual_integral) ||
            wall.absolute_constitutive_residual_integral < Real{0.0} ||
            !std::isfinite(wall.line_friction_dissipation) ||
            wall.line_friction_dissipation < Real{0.0} ||
            !std::isfinite(wall.owned_wetted_wall_measure) ||
            wall.owned_wetted_wall_measure < Real{0.0} ||
            ((wall.owned_wetted_wall_measure > Real{0.0}) !=
             (wall.owned_wetted_wall_quadrature_point_count > 0u)) ||
            !std::isfinite(wall.wall_slip_speed_integral) ||
            wall.wall_slip_speed_integral < Real{0.0} ||
            !std::isfinite(wall.wall_slip_speed_squared_integral) ||
            wall.wall_slip_speed_squared_integral < Real{0.0} ||
            !std::isfinite(wall.wall_slip_dissipation) ||
            wall.wall_slip_dissipation < Real{0.0} ||
            !finite_array(wall.wall_tangential_velocity_integral) ||
            !finite_array(wall.contact_position_integral) ||
            !finite_array(wall.wall_normal_integral) ||
            !finite_array(wall.footprint_direction_integral) ||
            !finite_array(wall.contact_line_tangent_integral)) {
            throw std::invalid_argument(
                "free-surface dynamic-contact state has invalid additive data");
        }
        const Real wall_slip_cauchy_scale = std::max(
            {Real{1.0},
             wall.wall_slip_speed_squared_integral *
                 wall.owned_wetted_wall_measure,
             wall.wall_slip_speed_integral *
                 wall.wall_slip_speed_integral});
        Real tangential_integral_norm_squared = Real{0.0};
        for (const auto component :
             wall.wall_tangential_velocity_integral) {
            tangential_integral_norm_squared += component * component;
        }
        const Real wall_slip_cauchy_tolerance =
            Real{1024.0} * std::numeric_limits<Real>::epsilon() *
            wall_slip_cauchy_scale;
        if (wall.wall_slip_speed_squared_integral *
                    wall.owned_wetted_wall_measure -
                wall.wall_slip_speed_integral *
                    wall.wall_slip_speed_integral <
                -wall_slip_cauchy_tolerance ||
            wall.wall_slip_speed_squared_integral *
                        wall.owned_wetted_wall_measure -
                    tangential_integral_norm_squared <
                -wall_slip_cauchy_tolerance) {
            throw std::invalid_argument(
                "free-surface dynamic-contact wall-slip integrals violate their measure bounds");
        }
        wall.line_friction_dissipation = dynamic_ren_e
            ? wall.contact_speed_squared_integral / wall.mobility
            : Real{0.0};
        wall.wall_slip_dissipation =
            wall.dynamic_viscosity / wall.slip_length *
            wall.wall_slip_speed_squared_integral;
        state.owned_contact_measure += wall.owned_contact_measure;
        state.owned_wetted_wall_measure +=
            wall.owned_wetted_wall_measure;
        state.line_friction_dissipation +=
            wall.line_friction_dissipation;
        state.wall_slip_dissipation += wall.wall_slip_dissipation;
        assignContactMeans(summary.markers.at(wall_index), wall);
    }
    state.total_dissipation = state.line_friction_dissipation +
                              state.wall_slip_dissipation;
    if (!std::isfinite(state.owned_contact_measure) ||
        !std::isfinite(state.owned_wetted_wall_measure) ||
        !std::isfinite(state.line_friction_dissipation) ||
        !std::isfinite(state.wall_slip_dissipation) ||
        !std::isfinite(state.total_dissipation)) {
        throw std::invalid_argument(
            "free-surface dynamic-contact state produced a non-finite total");
    }
}

FreeSurfaceDynamicContactState evaluateFreeSurfaceDynamicContactState(
    const LevelSetGeometrySnapshot& snapshot,
    const FreeSurfaceDiscreteFunctionalParameters& parameters,
    const SnapshotVectorEvaluator& velocity)
{
    // The snapshot, side and evaluator checks are sampleSnapshot's
    // (kContactSampleTexts); the coefficient checks are the law's.
    if (!std::isfinite(parameters.surface_tension) ||
        parameters.surface_tension < Real{0.0}) {
        throw std::invalid_argument(
            "free-surface dynamic-contact evaluation requires finite nonnegative surface tension");
    }

    std::map<int, FreeSurfaceDynamicContactWallState> walls;
    for (const auto& coefficient :
         parameters.dynamic_contact_coefficients) {
        const bool prescribed_angle =
            coefficient.law == FreeSurfaceContactLaw::PrescribedAngle;
        const bool dynamic_ren_e =
            coefficient.law == FreeSurfaceContactLaw::DynamicRenE;
        if (coefficient.boundary_marker < 0 ||
            !std::isfinite(
                coefficient.equilibrium_contact_angle_radians) ||
            !(coefficient.equilibrium_contact_angle_radians > Real{0.0}) ||
            !(coefficient.equilibrium_contact_angle_radians <
              std::numbers::pi_v<Real>) ||
            !std::isfinite(coefficient.mobility) ||
            (!prescribed_angle && !dynamic_ren_e) ||
            (dynamic_ren_e && !(coefficient.mobility > Real{0.0})) ||
            (prescribed_angle && coefficient.mobility != Real{0.0}) ||
            !std::isfinite(coefficient.slip_length) ||
            !(coefficient.slip_length > Real{0.0}) ||
            !std::isfinite(coefficient.dynamic_viscosity) ||
            !(coefficient.dynamic_viscosity > Real{0.0})) {
            throw std::invalid_argument(
                "free-surface contact coefficient requires a supported law, a nonnegative marker, an angle strictly between zero and pi, law-consistent mobility, positive slip length, and positive dynamic viscosity");
        }
        const auto young = std::find_if(
            parameters.young_wall_coefficients.begin(),
            parameters.young_wall_coefficients.end(),
            [&](const auto& candidate) {
                return candidate.boundary_marker ==
                       coefficient.boundary_marker;
            });
        if (young == parameters.young_wall_coefficients.end() ||
            young->equilibrium_contact_angle_radians !=
                coefficient.equilibrium_contact_angle_radians) {
            throw std::invalid_argument(
                "free-surface dynamic-contact coefficient requires a matching Young wall coefficient");
        }
        FreeSurfaceDynamicContactWallState wall;
        wall.boundary_marker = coefficient.boundary_marker;
        wall.equilibrium_contact_angle_radians =
            coefficient.equilibrium_contact_angle_radians;
        wall.law = coefficient.law;
        wall.mobility = coefficient.mobility;
        wall.slip_length = coefficient.slip_length;
        wall.dynamic_viscosity = coefficient.dynamic_viscosity;
        if (!walls.emplace(coefficient.boundary_marker, wall).second) {
            throw std::invalid_argument(
                "free-surface dynamic-contact evaluation has duplicate wall coefficients");
        }
    }

    SnapshotSampleSpec spec;
    spec.active_side = parameters.active_side;
    spec.markers.reserve(walls.size());
    for (const auto& [boundary_marker, wall] : walls) {
        spec.markers.push_back(SnapshotSampleMarker{
            .marker = boundary_marker,
            .tags = static_cast<std::uint32_t>(wall.law),
            .coefficients = {parameters.surface_tension,
                             wall.equilibrium_contact_angle_radians,
                             wall.mobility,
                             wall.slip_length,
                             wall.dynamic_viscosity},
        });
    }
    spec.field = &velocity;
    for (const auto& row : contactMoments()) {
        spec.moments.push_back(row.moment);
    }
    spec.census_quantity =
        frameQuantity(SnapshotFrameQuantity::ConormalComponent);
    spec.census_frame = SnapshotFrameKind::BoundarySubset;
    spec.law = &contactPointLaw;
    spec.law_output_count = kContactLawOutputCount;
    spec.texts = kContactSampleTexts;
    const auto samples = sampleSnapshot(snapshot, spec);

    FreeSurfaceDynamicContactState state;
    state.snapshot_revision_key =
        snapshot.revision().snapshot_revision_key;
    state.active_side = parameters.active_side;
    state.surface_tension = parameters.surface_tension;
    state.walls.reserve(walls.size());
    std::size_t wall_index = 0u;
    for (auto& [boundary_marker, wall] : walls) {
        (void)boundary_marker;
        assignContactSamples(samples.markers.at(wall_index++), wall);
        state.walls.push_back(std::move(wall));
    }
    finalizeFreeSurfaceDynamicContactState(state);
    return state;
}

void reduceFreeSurfaceDynamicContactState(
    FreeSurfaceDynamicContactState& state,
    const FE::systems::CollectiveCommunicator& comm)
{
    auto samples = contactSamples(state);
    reduceSnapshotSamples(samples, comm);
    for (std::size_t wall_index = 0u; wall_index < state.walls.size();
         ++wall_index) {
        assignContactSamples(samples.markers.at(wall_index),
                             state.walls[wall_index]);
    }
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
