/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "FE/Core/Types.h"
#include "FE/Forms/FormExpr.h"
#include "FE/Systems/PlanarMaterialComponentBalance.h"
#include <memory>
#include <string>
#include <string_view>
#include <vector>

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
    FE::systems::PlanarMaterialFieldBalanceTexts balance_texts{};
};
struct PlanarMaterialFlowStage {
    std::shared_ptr<const FE::dofs::PlanarMaterialP1Layout> layout;
    std::shared_ptr<const FE::assembly::CutIntegrationContext> context;
};

/// Reject reads of current liquid pressure outside the verified pressure terms,
/// including reads through auxiliary inputs and deployed model values.
/// The formulation supplies its own symbol for the verified pressure occurrences.
void requireCarriedPressureIndependent(const FE::systems::FESystem&, const FE::forms::FormExpr& dimensioned_expression,
    const FE::forms::FormExpr& pressure_test, FE::FieldId pressure, std::string_view subject,
    const FE::forms::FormExprNode* intrinsic_pressure = nullptr);

/// Check the pressure constants when a frozen P1 stage is set up.
void requirePlanarMaterialPressureWork(FE::systems::FESystem&, const std::string& operator_tag,
    const PlanarMaterialFlowDomain&, std::vector<FE::forms::ExteriorBoundaryMeasure> weak_walls);

/// Build the velocity and pressure maps on the same frozen support and frame
/// as the native weak forms. Collective on the FE system's communicator.
[[nodiscard]] PlanarMaterialFlowStage preparePlanarMaterialFlowStage(const FE::systems::FESystem&,
    const FE::interfaces::PlanarMaterialCut&, FE::Real map_elapsed, FE::Real assembly_elapsed);
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
