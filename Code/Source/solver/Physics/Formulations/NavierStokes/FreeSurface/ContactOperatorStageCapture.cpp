/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactOperatorStageCapture.h"

#include "FE/Systems/MeshBoundaryRecordSupport.h"

namespace svmp::Physics::formulations::navier_stokes::free_surface {

std::uint64_t dynamicContactWallBoundaryFingerprint(
    const svmp::FE::assembly::IMeshAccess& mesh,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations)
{
  std::vector<int> wall_markers;
  for (const auto& declaration : declarations) {
    for (const auto& coefficient :
         declaration.parameters.dynamic_contact_coefficients) {
      wall_markers.push_back(coefficient.boundary_marker);
    }
  }
  constexpr std::uint64_t contract_tag =
      0x44594e57414c4c31ull; // "DYNWALL1"
  return svmp::FE::systems::record_support::boundaryFaceIncidenceFingerprint(
      mesh, wall_markers, contract_tag,
      {.invalid_marker =
           "Dynamic-contact wall provenance contains an invalid boundary "
           "marker.",
       .empty_set =
           "Dynamic-contact wall provenance requires at least one wall marker.",
       .invalid_incidence =
           "Dynamic-contact wall provenance encountered invalid "
           "boundary incidence."});
}

std::vector<svmp::FE::FieldId> dynamicContactStageFields(
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations)
{
  std::vector<svmp::FE::FieldId> fields;
  fields.reserve(declarations.size() * 2u);
  for (const auto& declaration : declarations) {
    if (declaration.parameters.dynamic_contact_coefficients.empty()) {
      continue;
    }
    fields.push_back(declaration.level_set_field);
    fields.push_back(declaration.velocity_field);
  }
  return fields;
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
