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

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
