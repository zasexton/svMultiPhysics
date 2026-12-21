/* Copyright (c) Stanford University, The Regents of the
 * University of California, and others.
 *
 * All Rights Reserved.
 *
 * See License file.
 */

#pragma once

// A free-surface functional declaration together with the energy
// functionals the Navier-Stokes formulation declares for it (D49 steps E3
// and E4), for tests that build an FE system without the formulation.  The
// records and the static minimizer read the declared functionals, as in a
// run, where IncompressibleNavierStokesVMSModule::registerOn declares both.

#include "FE/Forms/IntegrationDomain.h"
#include "FE/Geometry/CutQuadrature.h"
#include "FE/Spaces/FunctionSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FunctionalForms.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <string>
#include <utility>

namespace application_test::declared_free_surface_functionals {

/// Declares @p declaration in the functional records of @p system and the
/// formulation's energy functionals of the same interface, with the
/// coefficients of the declaration (post::freeSurfaceEnergyFunctionals), and
/// the measures of its walls (post::freeSurfaceWallMeasureFunctionals).
/// Without a velocity space only the functionals of the geometry are
/// declared (liquid volume, liquid-gas area and surface energy, the same
/// forms, and the wall measures).  Call before the system is set up.
inline void declareFreeSurfaceFunctionalWithForms(
    svmp::FE::systems::FESystem& system,
    svmp::FE::level_set::FunctionalGroupDeclaration declaration,
    const svmp::FE::spaces::FunctionSpace* velocity_space,
    int dimension)
{
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;
    if (velocity_space == nullptr) {
        using svmp::FE::forms::FormExpr;
        using Kind = svmp::FE::systems::FunctionalKind;
        const int m = declaration.interface.interface_marker;
        const auto side = declaration.active_side == svmp::FE::geometry::CutIntegrationSide::Positive
                              ? svmp::FE::forms::CutVolumeSide::Positive
                              : svmp::FE::forms::CutVolumeSide::Negative;
        const auto gamma = svmp::FE::params::get<svmp::FE::Real>(
                               declaration.coefficients[post::FreeSurfaceFunctionalCoefficient::surface_tension].value())
                               .value();
        const auto walls = post::freeSurfaceContactWallStatements(declaration);
        const std::string owner = "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary";
        svmp::FE::level_set::functionalGroupHistory(system).declare(std::move(declaration),
                                                                    free_surface::freeSurfaceFunctionalGroupTexts());
        const auto one = FormExpr::constant(1.0);
        svmp::FE::systems::declareFunctionalForm(
            system, {.name = post::freeSurfaceFunctionalName(m, "liquid_volume"), .kind = Kind::Measure,
                     .form = one.dCutVolume(m, side), .owner = owner});
        svmp::FE::systems::declareFunctionalForm(
            system, {.name = post::freeSurfaceFunctionalName(m, "liquid_gas_area"), .kind = Kind::Measure,
                     .form = one.dI(m), .owner = owner});
        svmp::FE::systems::declareFunctionalForm(
            system, {.name = post::freeSurfaceFunctionalName(m, "liquid_gas_surface_energy"), .kind = Kind::Stored,
                     .form = FormExpr::constant(gamma).dI(m), .owner = owner});
        for (auto& measure : post::freeSurfaceWallMeasureFunctionals(m, gamma, walls)) {
            svmp::FE::systems::declareWallFunctionalForm(system, std::move(measure));
        }
        return;
    }
    const auto statement = post::freeSurfaceEnergyStatement(declaration, *velocity_space, dimension);
    const auto walls = post::freeSurfaceContactWallStatements(declaration);
    svmp::FE::level_set::functionalGroupHistory(system).declare(std::move(declaration),
                                                                free_surface::freeSurfaceFunctionalGroupTexts());
    for (auto& functional : post::freeSurfaceEnergyFunctionals(statement)) {
        svmp::FE::systems::declareFunctionalForm(system, std::move(functional));
    }
    for (auto& measure : post::freeSurfaceWallMeasureFunctionals(statement.interface_marker, statement.surface_tension, walls)) {
        svmp::FE::systems::declareWallFunctionalForm(system, std::move(measure));
    }
}

/// The same for a declaration stated in the evaluators' coefficient form.
inline void declareFreeSurfaceFunctionalWithForms(
    svmp::FE::systems::FESystem& system,
    const svmp::Physics::test::FunctionalGroupDeclarationValues& declaration,
    const svmp::FE::spaces::FunctionSpace* velocity_space,
    int dimension)
{
    declareFreeSurfaceFunctionalWithForms(system, declaration.build(), velocity_space, dimension);
}

} // namespace application_test::declared_free_surface_functionals
