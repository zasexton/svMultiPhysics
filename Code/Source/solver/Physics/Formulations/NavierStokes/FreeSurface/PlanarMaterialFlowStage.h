/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "FE/Core/Types.h"
#include "FE/Forms/FormExpr.h"
#include <string>
#include <string_view>
#include <vector>

namespace svmp::FE::systems { class FESystem; }

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// Reject reads of current liquid pressure outside the verified pressure terms,
/// including reads through auxiliary inputs and deployed model values.
/// The formulation supplies its own symbol for the verified pressure occurrences.
void requireCarriedPressureIndependent(const FE::systems::FESystem&, const FE::forms::FormExpr& dimensioned_expression,
    const FE::forms::FormExpr& pressure_test, FE::FieldId pressure, std::string_view subject,
    const FE::forms::FormExprNode* intrinsic_pressure = nullptr);

/// Check the pressure constants when a frozen P1 stage is set up.
void requirePlanarMaterialPressureWork(FE::systems::FESystem&, const std::string& operator_tag,
    FE::FieldId velocity, FE::FieldId pressure, int marker, std::vector<FE::forms::ExteriorBoundaryMeasure> weak_walls);
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
