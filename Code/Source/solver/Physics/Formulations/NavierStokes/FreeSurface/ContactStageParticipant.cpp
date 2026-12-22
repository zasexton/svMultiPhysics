/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactStageParticipant.h"

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactLineStageObservables.h"
#include "FE/LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "FE/Systems/FESystem.h"

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

using namespace svmp::FE;
using namespace svmp::FE::level_set;


namespace {

using svmp::FE::systems::requireCollectivePhasePreparation;

} // namespace

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH

namespace {

/// What FE's operator-stage capture reads of the contact stages: the run's
/// FE system and communicator, whether the run's integrator requires exact
/// capture on a system of temporal order one, the level-set and velocity
/// fields of the dynamic-contact declarations, the fingerprint of their walls
/// and the texts.
svmp::FE::timestepping::AttemptStageContext dynamicContactAttemptStageContext(
    const svmp::FE::timestepping::StepContext& context,
    bool has_dynamic_contact_stage,
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration> declarations,
    svmp::FE::GlobalIndex state_size)
{
  return svmp::FE::timestepping::AttemptStageContext{
      .system = context.sim.fe_system.get(),
      .comm = context.active_comm,
      .declared = has_dynamic_contact_stage,
      .stage_capabilities = context.transient_scheme.stage_capabilities,
      .stage_record_name = context.transient_scheme.stage_record_name,
      .state_size = state_size,
      .captured_fields = dynamicContactStageFields(declarations),
      .boundary_fingerprint =
          [declarations](const svmp::FE::assembly::IMeshAccess& mesh) {
            return dynamicContactWallBoundaryFingerprint(mesh, declarations);
          },
      .identity_factor = svmp::FE::Real{512.0},
      .texts = kDynamicContactAttemptStageTexts,
      .slice_texts = kDynamicContactStageSliceTexts,
  };
}

} // namespace

ContactStageParticipant::ContactStageParticipant(
    const svmp::FE::timestepping::StepContext& context,
    bool has_dynamic_contact_stage,
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration>
        free_surface_declarations,
    svmp::FE::GlobalIndex fitted_ale_operator_stage_state_size)
    : svmp::FE::timestepping::AttemptStageParticipant(
          dynamicContactAttemptStageContext(
              context, has_dynamic_contact_stage, free_surface_declarations,
              fitted_ale_operator_stage_state_size)),
      svmp::FE::timestepping::StepContext(context),
      has_dynamic_contact_stage(has_dynamic_contact_stage)
{
}

svmp::FE::systems::OperatorStageMeasurementMetadata
ContactStageParticipant::resolveTimeLevelCollectively(
    const svmp::FE::timestepping::TimeHistory& history,
    int expected_attempt_index,
    std::string_view phase)
{
  return agreedAttemptTimeLevel(history, expected_attempt_index, phase);
}

void ContactStageParticipant::clearPendingProvenance() noexcept
{
  pending_contact_stages.clear();
  pending_contact_stage_constraints.clear();
  pending_contact_stage_solution.clear();
  pending_contact_stage_endpoint_algebraic_revision = 0u;
}

void ContactStageParticipant::bindAcceptedStagesToEndpoint(
    std::span<const svmp::FE::Real> endpoint_solution,
    std::uint64_t pending_pre_maintenance_endpoint_state_revision)
{
  if (has_dynamic_contact_stage) {
    svmp::FE::systems::requireEndpointUnchanged(
        pending_contact_stage_endpoint_algebraic_revision,
        endpoint_solution,
        active_comm,
        svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText,
        kAcceptedContactStageEndpointChangedText);
    svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
        std::span(pending_contact_stages),
        pending_pre_maintenance_endpoint_state_revision,
        pending_contact_stage_solution,
        active_comm,
        kAcceptedContactStageBindingTexts);
  }
}

#endif

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
