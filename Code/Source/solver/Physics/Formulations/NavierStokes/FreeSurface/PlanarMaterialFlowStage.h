/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "FE/Core/Types.h"
#include <memory>
#include <string>

namespace svmp::FE::assembly { class CutIntegrationContext; }
namespace svmp::FE::dofs { class PlanarMaterialP1Layout; }
namespace svmp::FE::interfaces { class PlanarMaterialCut; }
namespace svmp::FE::systems { class FESystem; }

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// The one-phase flow variables and material measure registered by the
/// fluid formulation. The geometry service owns the transported domain.
struct PlanarMaterialFlowDomain {
    FE::FieldId velocity{FE::INVALID_FIELD_ID}, pressure{FE::INVALID_FIELD_ID};
    FE::FieldId level_set{FE::INVALID_FIELD_ID};
    int marker{-1};
    std::string domain_id;
    FE::Real density{};
    FE::Real displacement_tolerance{1.e-9};
};
struct PlanarMaterialFlowStage {
    std::shared_ptr<const FE::dofs::PlanarMaterialP1Layout> layout;
    std::shared_ptr<const FE::assembly::CutIntegrationContext> context;
};

/// Build the velocity and pressure maps on the same frozen support and frame
/// as the native weak forms. Collective on the FE system's communicator.
[[nodiscard]] PlanarMaterialFlowStage preparePlanarMaterialFlowStage(const FE::systems::FESystem&,
    const FE::interfaces::PlanarMaterialCut&, FE::Real map_elapsed, FE::Real assembly_elapsed);
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
