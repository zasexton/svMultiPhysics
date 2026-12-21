/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactOperatorStageCapture.h"

#include "FE/Systems/MeshBoundaryRecordSupport.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

namespace svmp::Physics::formulations::navier_stokes::free_surface {

std::uint64_t dynamicContactWallBoundaryFingerprint(
    const svmp::FE::assembly::IMeshAccess& mesh,
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration>
        declarations)
{
  std::vector<int> wall_markers;
  for (const auto& declaration : declarations) {
    for (const auto& boundary : declaration.boundaries) {
      if ((boundary.tags & StageEvaluated) != 0u) {
        wall_markers.push_back(boundary.marker);
      }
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
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration>
        declarations)
{
  std::vector<svmp::FE::FieldId> fields;
  fields.reserve(declarations.size() * 2u);
  for (const auto& declaration : declarations) {
    if (!svmp::FE::level_set::hasStageBoundary(declaration)) {
      continue;
    }
    fields.push_back(declaration.interface.level_set_field);
    fields.push_back(
        declaration.fields[post::FreeSurfaceFunctionalSlot::velocity_field].requirement.field);
  }
  return fields;
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
