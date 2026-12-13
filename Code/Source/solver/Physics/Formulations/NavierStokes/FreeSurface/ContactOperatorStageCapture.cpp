/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactOperatorStageCapture.h"

#include "FE/Systems/MeshBoundaryRecordSupport.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/StepParticipants.h"

#include <stdexcept>
#include <string_view>
#include <utility>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

using namespace svmp::FE;
using namespace svmp::FE::timestepping;


bool dynamicContactStageMeshRevisionMatches(
    const svmp::FE::timestepping::CandidateStageMeshRevision& captured,
    const svmp::FE::assembly::IMeshAccess& live_mesh)
{
  // An exactly captured stage retains the operator-stage phi/velocity slices,
  // then the Application deliberately publishes endpoint cut geometry before
  // reconstructing that stage. Generated-domain publication may attach mesh
  // fields and rewrite generated labels, so those two global mesh epochs are
  // expected to advance. The retained slices are checked independently
  // against the current FE field layout before overlay.
  return svmp::FE::systems::record_support::operatorStageBaseGeometryMatches(
      captured, live_mesh);
}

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

bool dynamicContactStageProvenanceMatches(
    const DynamicContactOperatorStageCapture& captured,
    const svmp::FE::assembly::IMeshAccess& live_mesh,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations)
{
  return captured.contact_wall_boundary_fingerprint != 0u &&
         dynamicContactStageMeshRevisionMatches(
             captured.mesh_revision, live_mesh) &&
         captured.contact_wall_boundary_fingerprint ==
             dynamicContactWallBoundaryFingerprint(
                 live_mesh, declarations);
}

DynamicContactOperatorStageCapture makeDynamicContactOperatorStageCapture(
    const svmp::FE::timestepping::CandidateStageObservation& observation,
    svmp::FE::GlobalIndex expected_state_size)
{
  // The issued level: of an integrator that requires exact capture, at
  // temporal order one, ready (step, attempt, two distinct vectors of the
  // state size, stage stamp), in the parameter shape its answers certify,
  // with finite times and a positive step; then its times and integrator
  // parameters agree with each other.
  const auto& level = observation.time_level;
  const auto identities =
      svmp::FE::systems::operatorStageTimeIdentities(level, svmp::FE::Real{512.0});
  if (!level.capabilities.exact_capture_required ||
      level.temporal_order != 1 ||
      !svmp::FE::timestepping::candidateStageObservationReady(
          observation, expected_state_size) ||
      !identities.shape || !identities.finite_times ||
      !identities.positive_step) {
    throw std::invalid_argument(
        "Dynamic-contact generalized-alpha provenance requires one complete "
        "temporal-order-one candidate-stage observation.");
  }
  if (!svmp::FE::timestepping::timeLevelParametersAgree(level, level.dt).all() ||
      !identities.end_time || !identities.state_time ||
      !identities.rate_time) {
    throw std::invalid_argument(
        "Dynamic-contact generalized-alpha provenance has inconsistent "
        "scheme parameters or stage times.");
  }
  return DynamicContactOperatorStageCapture{
      .time_level = level,
      .mesh_revision = *level.expected_stage_geometry,
  };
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

svmp::FE::systems::OperatorStageMeasurementMetadata
resolveFreeSurfaceContactStageTimeLevel(
    const svmp::FE::systems::OperatorStageCapabilities& capabilities,
    std::string_view record_name,
    int temporal_order,
    const svmp::FE::timestepping::TimeHistory& history,
    int expected_attempt_index,
    const std::optional<DynamicContactOperatorStageCapture>& captured)
{
  auto resolved = svmp::FE::timestepping::resolveAttemptTimeLevel(
      capabilities,
      record_name,
      temporal_order,
      history,
      expected_attempt_index,
      captured.has_value() ? &captured->time_level : nullptr);
  switch (resolved.status) {
    case svmp::FE::timestepping::AttemptTimeLevelStatus::Resolved:
      return std::move(resolved.level);
    case svmp::FE::timestepping::AttemptTimeLevelStatus::UnexpectedCapture:
      throw std::logic_error(
          "Endpoint contact-stage construction received generalized-alpha "
          "provenance.");
    case svmp::FE::timestepping::AttemptTimeLevelStatus::Stale:
      throw std::logic_error(
          "Dynamic-contact generalized-alpha stage provenance is stale for the "
          "current candidate step.");
    case svmp::FE::timestepping::AttemptTimeLevelStatus::MissingCapture:
      break;
  }
  throw std::logic_error(
      "Dynamic-contact generalized-alpha stage construction is missing its "
      "authentic candidate-stage provenance.");
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
