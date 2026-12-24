/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/LevelSetPhaseGeometryReconciliation.h"

#include "Core/NumericValidation.h"
#include "LevelSet/LevelSetConservativePhaseState.h"
#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetVolume.h"
#include "Systems/ExactAccumulator.h"
#include "Systems/FESystem.h"
#include "Systems/SummationRounding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

// Moved from Application/Core/ApplicationDriver.cpp (lines 24052-24075 at 7d9ddc8a)
// with bodies, messages and collective order unchanged.

ConservativePhaseMomentMismatch conservativePhaseMomentMismatch(
    std::span<const svmp::FE::Real> current,
    std::span<const svmp::FE::Real> target)
{
  if (current.size() != target.size()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Conservative phase moment vectors have incompatible layouts.");
  }
  ConservativePhaseMomentMismatch mismatch;
  svmp::FE::Real squared_norm{0.0};
  for (std::size_t node = 0u; node < current.size(); ++node) {
    const auto residual = target[node] - current[node];
    if (!std::isfinite(residual)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Conservative phase geometry reconciliation found a non-finite local moment residual.");
    }
    mismatch.maximum_nodal_residual = std::max(
        mismatch.maximum_nodal_residual, std::abs(residual));
    squared_norm += residual * residual;
    mismatch.total_residual += residual;
  }
  mismatch.residual_norm = std::sqrt(squared_norm);
  return mismatch;
}

// Moved from Application/Core/ApplicationDriver.cpp (lines 25605-25912 at 7d9ddc8a)
// with bodies, messages and collective order unchanged.

ConservativePhaseGeometryReconciliationResult
reconcileConservativePhaseGeometry(
    const ConservativePhaseWorkflowHost& host,
    ConservativePhaseRequest& request,
    std::span<const svmp::FE::Real> target_active_phase_mass,
    std::vector<svmp::FE::Real>& candidate,
    ConservativePhaseGeometryTransaction& transaction,
    std::span<const std::uint8_t> contact_protected_nodes)
{
  ConservativePhaseGeometryReconciliationResult result;
  if (!host.fe_system) {
    result.diagnostic =
        "Conservative phase geometry reconciliation requires an FE system";
    return result;
  }
  auto& system = *host.fe_system;
  auto& graph = requireCurrentConservativePhaseGraph(
      system, request, /*allow_graph_rebuild=*/false);
  if (target_active_phase_mass.size() != graph.nodes) {
    result.diagnostic =
        "Conservative phase geometry reconciliation target does not match the phase graph";
    return result;
  }
  if (!contact_protected_nodes.empty() &&
      contact_protected_nodes.size() != graph.nodes) {
    result.diagnostic =
        "Conservative phase geometry reconciliation contact mask does not match the phase graph";
    return result;
  }
  result.contact_protected_nodes = static_cast<std::size_t>(std::count_if(
      contact_protected_nodes.begin(),
      contact_protected_nodes.end(),
      [](std::uint8_t value) { return value != 0u; }));
  const auto phase_field = system.findFieldByName(
      request.configuration->transport.conservative_phase.phase_indicator.field_name);
  const auto level_set_field = system.findFieldByName(
      request.configuration->transport.level_set.field_name);
  if (phase_field == svmp::FE::INVALID_FIELD_ID ||
      level_set_field == svmp::FE::INVALID_FIELD_ID) {
    result.diagnostic =
        "Conservative phase geometry reconciliation could not resolve its phase or level-set field";
    return result;
  }
  const auto raw_level_set_offset =
      system.fieldDofOffset(level_set_field);
  const auto raw_level_set_count =
      system.fieldDofHandler(level_set_field).getNumDofs();
  if (raw_level_set_offset < 0 || raw_level_set_count < 0) {
    result.diagnostic =
        "Conservative phase geometry reconciliation found an invalid level-set layout";
    return result;
  }
  const auto level_set_offset =
      static_cast<std::size_t>(raw_level_set_offset);
  const auto level_set_count =
      static_cast<std::size_t>(raw_level_set_count);
  if (level_set_count != graph.nodes ||
      level_set_offset > candidate.size() ||
      level_set_count > candidate.size() - level_set_offset) {
    result.diagnostic =
        "Conservative phase geometry reconciliation requires identical P1 phase and level-set layouts";
    return result;
  }

  const auto projection_options = conservativePhaseProjectionOptions(
      system, request);
  const auto volume_options = volumeOptionsForCutMaintenance(
      request.configuration->volume_cut_request,
      request.configuration->transport.level_set.field_name,
      request.configuration->isovalue);
  const auto moment_tolerance =
      request.configuration->transport.conservative_phase.geometry_measure_tolerance *
      std::max({svmp::FE::Real{1.0}, graph.physical_measure,
                std::accumulate(target_active_phase_mass.begin(),
                                target_active_phase_mass.end(),
                                svmp::FE::Real{0.0})});
  if (!std::isfinite(moment_tolerance) ||
      !(moment_tolerance > svmp::FE::Real{0.0})) {
    result.diagnostic =
        "Conservative phase geometry reconciliation has an invalid local moment tolerance";
    return result;
  }

  result.moment_tolerance = moment_tolerance;
  ++result.geometry_refresh_requests;
  result.geometry_rebuilds +=
      transaction.refresh(candidate).refreshed ? 1 : 0;
  for (int iteration = 0;
       iteration <
       request.configuration->transport.conservative_phase.geometry_correction_max_iterations;
       ++iteration) {
    const auto projection = projectCurrentConservativePhaseGeometry(
        system, request, /*allow_graph_rebuild=*/false);
    if (!projection.success) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Conservative phase local geometry projection failed: " +
          projection.diagnostic);
    }
    const auto mismatch = conservativePhaseMomentMismatch(
        projection.active_phase_mass, target_active_phase_mass);
    if (iteration == 0) {
      result.initial_residual_norm = mismatch.residual_norm;
    }
    result.final_residual_norm = mismatch.residual_norm;
    result.maximum_final_nodal_residual =
        mismatch.maximum_nodal_residual;
    result.final_total_residual = mismatch.total_residual;
    if (mismatch.maximum_nodal_residual <= moment_tolerance &&
        std::abs(mismatch.total_residual) <= moment_tolerance) {
      result.success = true;
      result.target_reached = true;
      result.diagnostic = "ok";
      return result;
    }

    const auto sensitivity =
        svmp::FE::level_set::buildLevelSetP1PhaseGeometrySensitivity(
            system,
            level_set_field,
            phase_field,
            graph,
            projection_options,
            candidate);
    if (!sensitivity.success) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Conservative phase local geometry sensitivity failed: " +
          sensitivity.diagnostic);
    }
    if (iteration == 0) {
      result.allowed_interface_displacement =
          request.configuration->transport.conservative_phase
              .maximum_geometry_displacement_fraction *
          sensitivity.minimum_cell_node_distance;
    }
    const auto current_level_set = std::span<const svmp::FE::Real>(
        candidate.data() + level_set_offset, level_set_count);
    svmp::FE::level_set::LevelSetP1PhaseGeometryCorrectionOptions
        correction_options;
    correction_options.isovalue = volume_options.isovalue;
    correction_options.invariant_tolerance =
        request.configuration->transport.conservative_phase.invariant_tolerance;
    // The moment gate above accepts a nodal mismatch up to moment_tolerance;
    // the same mismatch at nodes without interface support must not refuse
    // the correction of the others.
    correction_options.inactive_mismatch_tolerance = moment_tolerance;
    correction_options.relative_linear_tolerance = std::max(
        request.configuration->transport.conservative_phase.invariant_tolerance,
        std::min(svmp::FE::Real{1.0e-8},
                 request.configuration->transport.conservative_phase.geometry_measure_tolerance));
    auto correction =
        svmp::FE::level_set::solveLevelSetP1PhaseGeometryCorrection(
            sensitivity,
            projection_options.active_side,
            current_level_set,
            projection.active_phase_mass,
            target_active_phase_mass,
            correction_options);
    result.correction_absolute_tolerance = correction.absolute_tolerance;
    result.correction_inactive_residual = correction.inactive_residual;
    result.correction_projected_norm = correction.projected_right_hand_side_norm;
    if (!correction.success) {
      result.rejecting_gate = "shape_update";
      result.diagnostic =
          "Conservative phase local geometry correction has no admissible shape update: " +
          correction.diagnostic;
      return result;
    }

    for (std::size_t node = 0u;
         node < correction.level_set_increment.size(); ++node) {
      if (!contact_protected_nodes.empty() &&
          contact_protected_nodes[node] != 0u) {
        result.maximum_removed_contact_increment = std::max(
            result.maximum_removed_contact_increment,
            std::abs(correction.level_set_increment[node]));
        correction.level_set_increment[node] = svmp::FE::Real{0.0};
      }
    }

    svmp::FE::Real maximum_increment{0.0};
    for (const auto increment : correction.level_set_increment) {
      maximum_increment = std::max(
          maximum_increment, std::abs(increment));
    }
    if (!(maximum_increment > svmp::FE::Real{0.0}) ||
        !std::isfinite(maximum_increment)) {
      result.diagnostic = result.contact_protected_nodes > 0u
          ? "Conservative phase local geometry correction cannot close the nodal moments without changing accepted wall-contact parent cells"
          : "Conservative phase local geometry correction produced a zero or non-finite update";
      return result;
    }
    const auto full_step_displacement =
        maximum_increment / sensitivity.minimum_level_set_gradient;
    const auto remaining_displacement =
        result.allowed_interface_displacement -
        result.accumulated_interface_displacement_bound;
    if (!(remaining_displacement > svmp::FE::Real{0.0})) {
      result.limited_by_displacement = true;
      result.diagnostic =
          "Conservative phase local geometry correction exhausted its cumulative displacement contract";
      return result;
    }
    svmp::FE::Real step_scale = std::min(
        svmp::FE::Real{1.0},
        remaining_displacement / full_step_displacement);
    if (step_scale < svmp::FE::Real{1.0}) {
      result.limited_by_displacement = true;
    }

    const auto sign_margin =
        request.configuration->transport.conservative_phase.invariant_tolerance *
        std::max(svmp::FE::Real{1.0},
                 std::abs(*std::max_element(
                     current_level_set.begin(), current_level_set.end(),
                     [](svmp::FE::Real first, svmp::FE::Real second) {
                       return std::abs(first) < std::abs(second);
                     })));
    for (std::size_t node = 0u; node < level_set_count; ++node) {
      const auto signed_value =
          current_level_set[node] - volume_options.isovalue;
      const auto increment = correction.level_set_increment[node];
      if (signed_value * increment < svmp::FE::Real{0.0}) {
        const auto safe_magnitude =
            std::abs(signed_value) - sign_margin;
        if (!(safe_magnitude > svmp::FE::Real{0.0})) {
          result.limited_by_topology = true;
          result.diagnostic =
              "Conservative phase local geometry correction encountered a level-set node inside its topology margin";
          return result;
        }
        step_scale = std::min(
            step_scale,
            svmp::FE::Real{0.9} * safe_magnitude /
                std::abs(increment));
      }
    }
    if (!(step_scale > svmp::FE::Real{0.0}) ||
        !std::isfinite(step_scale)) {
      result.limited_by_topology = true;
      result.diagnostic =
          "Conservative phase local geometry correction has no topology-stable step";
      return result;
    }

    bool accepted_line_search = false;
    constexpr int maximum_line_search_evaluations = 16;
    for (int line_search = 0;
         line_search < maximum_line_search_evaluations;
         ++line_search) {
      ++result.line_search_evaluations;
      auto trial = candidate;
      for (std::size_t node = 0u; node < level_set_count; ++node) {
        trial[level_set_offset + node] =
            current_level_set[node] +
            step_scale * correction.level_set_increment[node];
      }
      svmp::FE::level_set::LevelSetP1PhaseProjectionResult
          trial_projection;
      try {
        ++result.geometry_refresh_requests;
        result.geometry_rebuilds +=
            transaction.refresh(trial).refreshed ? 1 : 0;
        trial_projection = projectCurrentConservativePhaseGeometry(
            system, request, /*allow_graph_rebuild=*/false);
      } catch (const std::exception& exception) {
        ++result.rejected_geometry_trials;
        result.last_rejected_trial_diagnostic = exception.what();
        step_scale *= svmp::FE::Real{0.5};
        continue;
      }
      if (!trial_projection.success) {
        ++result.rejected_geometry_trials;
        result.last_rejected_trial_diagnostic =
            trial_projection.diagnostic;
        step_scale *= svmp::FE::Real{0.5};
        continue;
      }
      const auto trial_mismatch = conservativePhaseMomentMismatch(
          trial_projection.active_phase_mass,
          target_active_phase_mass);
      const bool trial_reached =
          trial_mismatch.maximum_nodal_residual <= moment_tolerance &&
          std::abs(trial_mismatch.total_residual) <= moment_tolerance;
      const bool sufficient_decrease =
          trial_mismatch.residual_norm <
          mismatch.residual_norm *
              (svmp::FE::Real{1.0} -
               svmp::FE::Real{1.0e-4} * step_scale);
      if (trial_reached || sufficient_decrease) {
        candidate = std::move(trial);
        result.accumulated_interface_displacement_bound +=
            step_scale * full_step_displacement;
        result.final_residual_norm = trial_mismatch.residual_norm;
        result.maximum_final_nodal_residual =
            trial_mismatch.maximum_nodal_residual;
        result.final_total_residual = trial_mismatch.total_residual;
        result.iterations = iteration + 1;
        if (trial_reached) {
          // Also on the last allowed iteration: the geometry already holds
          // this candidate.
          result.success = true;
          result.target_reached = true;
          result.diagnostic = "ok";
          return result;
        }
        accepted_line_search = true;
        break;
      }
      step_scale *= svmp::FE::Real{0.5};
    }
    if (!accepted_line_search) {
      ++result.geometry_refresh_requests;
      result.geometry_rebuilds +=
          transaction.refresh(candidate).refreshed ? 1 : 0;
      result.rejecting_gate = "moment";
      result.diagnostic =
          "Conservative phase local geometry correction line search did not reduce the nodal moment residual";
      if (!result.last_rejected_trial_diagnostic.empty()) {
        result.diagnostic += ": " +
                             result.last_rejected_trial_diagnostic;
      }
      return result;
    }
  }

  result.rejecting_gate = "moment";
  result.diagnostic =
      "Conservative phase local geometry correction did not reach its nodal moment tolerance within the bounded iteration count";
  return result;
}

// ---------------------------------------------------------------------------
// Phase-integral audit of a maintenance step
// ---------------------------------------------------------------------------

namespace {

using svmp::FE::Real;

/// The Euclidean norm of three components: the square root of their exact
/// sum of squares, rounded once.
[[nodiscard]] Real componentNorm(const std::array<Real, 3>& value) noexcept
{
  systems::ExactAccumulator squared;
  for (const Real component : value) {
    squared.addProduct(component, component);
  }
  return std::sqrt(std::max(Real{0.0}, squared.value()));
}

/// Two values of an audit agree within 64 machine epsilons.
[[nodiscard]] bool auditValuesAgree(Real lhs, Real rhs) noexcept
{
  return systems::finiteValuesAgree(lhs, rhs, Real{64.0});
}

[[nodiscard]] PhaseIntegralAuditSide auditSide(
    const PhaseIntegralSideState& raw,
    const PhaseIntegralSideState& corrected,
    Real relative_tolerance,
    const PhaseIntegralAuditTexts& texts)
{
  if (raw.side != corrected.side || !std::isfinite(raw.coefficient) ||
      !std::isfinite(corrected.coefficient) ||
      !(raw.coefficient > Real{0.0}) ||
      raw.coefficient != corrected.coefficient ||
      !std::isfinite(raw.measure) || !std::isfinite(corrected.measure) ||
      !std::isfinite(raw.weighted_measure) ||
      !std::isfinite(corrected.weighted_measure) ||
      raw.measure < Real{0.0} || corrected.measure < Real{0.0} ||
      raw.weighted_measure < Real{0.0} ||
      corrected.weighted_measure < Real{0.0} ||
      !auditValuesAgree(raw.weighted_measure,
                        raw.coefficient * raw.measure) ||
      !auditValuesAgree(corrected.weighted_measure,
                        corrected.coefficient * corrected.measure) ||
      !std::ranges::all_of(raw.integral, numeric::isFinite) ||
      !std::ranges::all_of(corrected.integral, numeric::isFinite)) {
    throw std::invalid_argument(std::string(texts.invalid_side_states));
  }
  PhaseIntegralAuditSide side;
  side.side = raw.side;
  side.coefficient = raw.coefficient;
  side.raw_measure = raw.measure;
  side.corrected_measure = corrected.measure;
  side.raw_weighted_measure = raw.weighted_measure;
  side.corrected_weighted_measure = corrected.weighted_measure;
  side.raw_integral = raw.integral;
  side.corrected_integral = corrected.integral;
  for (std::size_t component = 0u; component < 3u; ++component) {
    side.delta[component] =
        corrected.integral[component] - raw.integral[component];
  }
  side.delta_norm = componentNorm(side.delta);
  side.maximum_pointwise_norm = std::max(raw.maximum_pointwise_norm,
                                         corrected.maximum_pointwise_norm);
  side.integral_scale =
      std::max(raw.weighted_measure, corrected.weighted_measure) *
      side.maximum_pointwise_norm;
  side.reference_norm =
      std::max({componentNorm(raw.integral),
                componentNorm(corrected.integral), side.integral_scale});
  side.allowed_delta =
      relative_tolerance * side.reference_norm +
      side.coefficient * side.maximum_pointwise_norm *
          std::abs(corrected.measure - raw.measure);
  side.satisfied = side.delta_norm <= side.allowed_delta;
  return side;
}

void requireConsistentAuditSide(
    const PhaseIntegralAuditSide& side,
    geometry::CutIntegrationSide expected_side,
    Real relative_tolerance,
    const PhaseIntegralAuditTexts& texts)
{
  if (side.side != expected_side || !std::isfinite(side.coefficient) ||
      !(side.coefficient > Real{0.0}) ||
      !std::isfinite(side.raw_measure) ||
      !std::isfinite(side.corrected_measure) ||
      !std::isfinite(side.raw_weighted_measure) ||
      !std::isfinite(side.corrected_weighted_measure) ||
      side.raw_measure < Real{0.0} ||
      side.corrected_measure < Real{0.0} ||
      side.raw_weighted_measure < Real{0.0} ||
      side.corrected_weighted_measure < Real{0.0} ||
      !auditValuesAgree(side.raw_weighted_measure,
                        side.coefficient * side.raw_measure) ||
      !auditValuesAgree(side.corrected_weighted_measure,
                        side.coefficient * side.corrected_measure) ||
      !std::ranges::all_of(side.raw_integral, numeric::isFinite) ||
      !std::ranges::all_of(side.corrected_integral, numeric::isFinite) ||
      !std::ranges::all_of(side.delta, numeric::isFinite) ||
      !std::isfinite(side.delta_norm) ||
      !std::isfinite(side.reference_norm) ||
      !std::isfinite(side.integral_scale) ||
      !std::isfinite(side.maximum_pointwise_norm) ||
      !std::isfinite(side.allowed_delta) ||
      side.integral_scale < Real{0.0} ||
      side.maximum_pointwise_norm < Real{0.0} ||
      side.delta_norm < Real{0.0} ||
      side.reference_norm < Real{0.0} ||
      side.allowed_delta < Real{0.0}) {
    throw std::invalid_argument(std::string(texts.side_invalid));
  }
  std::array<Real, 3> expected_delta{};
  for (std::size_t component = 0u; component < 3u; ++component) {
    expected_delta[component] =
        side.corrected_integral[component] - side.raw_integral[component];
    if (!auditValuesAgree(side.delta[component],
                          expected_delta[component])) {
      throw std::invalid_argument(std::string(texts.delta_inconsistent));
    }
  }
  const Real expected_delta_norm = componentNorm(expected_delta);
  const Real expected_reference_norm =
      std::max({componentNorm(side.raw_integral),
                componentNorm(side.corrected_integral), side.integral_scale});
  const Real expected_allowed =
      relative_tolerance * expected_reference_norm +
      side.coefficient * side.maximum_pointwise_norm *
          std::abs(side.corrected_measure - side.raw_measure);
  const bool expected_satisfied = expected_delta_norm <= expected_allowed;
  if (!auditValuesAgree(side.delta_norm, expected_delta_norm) ||
      !auditValuesAgree(side.reference_norm, expected_reference_norm) ||
      !auditValuesAgree(side.allowed_delta, expected_allowed) ||
      side.satisfied != expected_satisfied) {
    throw std::invalid_argument(std::string(texts.side_gate_inconsistent));
  }
}

/// Whether two geometry revisions describe one source, mesh and quadrature.
[[nodiscard]] bool sameAuditedGeometry(
    const interfaces::LevelSetGeometryRevision& raw,
    const interfaces::LevelSetGeometryRevision& corrected) noexcept
{
  return raw.source_id == corrected.source_id &&
         raw.domain_id == corrected.domain_id &&
         raw.isovalue == corrected.isovalue &&
         raw.source_layout_revision == corrected.source_layout_revision &&
         raw.mesh_geometry_revision == corrected.mesh_geometry_revision &&
         raw.mesh_topology_revision == corrected.mesh_topology_revision &&
         raw.ownership_revision == corrected.ownership_revision &&
         raw.numbering_revision == corrected.numbering_revision &&
         raw.quadrature_policy_key == corrected.quadrature_policy_key;
}

} // namespace

PhaseIntegralAudit auditPhaseIntegral(
    int interface_marker,
    const PhaseIntegralState& raw,
    const PhaseIntegralState& corrected,
    svmp::FE::Real relative_tolerance,
    const PhaseIntegralAuditTexts& texts)
{
  const auto& raw_geometry = raw.geometry_revision;
  const auto& corrected_geometry = corrected.geometry_revision;
  if (interface_marker < 0 || !std::isfinite(relative_tolerance) ||
      !(relative_tolerance > Real{0.0}) || raw.algebraic_revision == 0u ||
      corrected.algebraic_revision == 0u ||
      raw.evaluated_snapshot_revision_key == 0u ||
      corrected.evaluated_snapshot_revision_key == 0u ||
      !raw_geometry.complete() || !corrected_geometry.complete() ||
      raw_geometry.interface_marker != interface_marker ||
      corrected_geometry.interface_marker != interface_marker ||
      raw_geometry.snapshot_revision_key !=
          raw.evaluated_snapshot_revision_key ||
      corrected_geometry.snapshot_revision_key !=
          corrected.evaluated_snapshot_revision_key ||
      !sameAuditedGeometry(raw_geometry, corrected_geometry)) {
    throw std::invalid_argument(std::string(texts.provenance_invalid));
  }
  PhaseIntegralAudit audit;
  audit.interface_marker = interface_marker;
  audit.raw_geometry_revision = raw_geometry;
  audit.corrected_geometry_revision = corrected_geometry;
  audit.raw_algebraic_revision = raw.algebraic_revision;
  audit.corrected_algebraic_revision = corrected.algebraic_revision;
  audit.relative_tolerance = relative_tolerance;
  audit.field_update_applied = false;
  for (std::size_t index = 0u; index < audit.sides.size(); ++index) {
    audit.sides[index] = auditSide(raw.sides[index], corrected.sides[index],
                                   relative_tolerance, texts);
  }
  audit.satisfied = audit.sides[0].satisfied && audit.sides[1].satisfied;
  requireConsistentPhaseIntegralAudit(audit, texts);
  return audit;
}

void requireConsistentPhaseIntegralAudit(const PhaseIntegralAudit& audit,
                                         const PhaseIntegralAuditTexts& texts)
{
  const auto& raw_geometry = audit.raw_geometry_revision;
  const auto& corrected_geometry = audit.corrected_geometry_revision;
  if (audit.interface_marker < 0 ||
      !std::isfinite(audit.relative_tolerance) ||
      !(audit.relative_tolerance > Real{0.0}) ||
      audit.raw_algebraic_revision == 0u ||
      audit.corrected_algebraic_revision == 0u ||
      audit.field_update_applied || !raw_geometry.complete() ||
      !corrected_geometry.complete() ||
      raw_geometry.interface_marker != audit.interface_marker ||
      corrected_geometry.interface_marker != audit.interface_marker ||
      raw_geometry.snapshot_revision_key == 0u ||
      corrected_geometry.snapshot_revision_key == 0u ||
      !sameAuditedGeometry(raw_geometry, corrected_geometry)) {
    throw std::invalid_argument(std::string(texts.metadata_invalid));
  }
  requireConsistentAuditSide(audit.sides[0],
                             geometry::CutIntegrationSide::Negative,
                             audit.relative_tolerance, texts);
  requireConsistentAuditSide(audit.sides[1],
                             geometry::CutIntegrationSide::Positive,
                             audit.relative_tolerance, texts);
  if (audit.satisfied != (audit.sides[0].satisfied && audit.sides[1].satisfied)) {
    throw std::invalid_argument(std::string(texts.verdict_inconsistent));
  }
}

const ConservativePhaseRequest* matchingConservativePhaseRequest(
    std::span<const ConservativePhaseRequest> requests,
    const LevelSetGeometryDeclaration& interface,
    std::string_view level_set_field_name,
    std::size_t& match_count)
{
  const auto maintains = [&](const ConservativePhaseRequest& request) {
    const auto& configuration = *request.configuration;
    return configuration.transport.conservative_phase.enabled &&
           configuration.transport.conservative_phase.reconcile_geometry &&
           configuration.transport.level_set.field_name ==
               level_set_field_name &&
           configuration.isovalue == interface.isovalue &&
           configuration.transport.advection.source ==
               LevelSetAdvectionSource::MaterialInterfacePhasePair &&
           configuration.transport.advection.material_interface_marker ==
               interface.interface_marker;
  };
  match_count = static_cast<std::size_t>(
      std::count_if(requests.begin(), requests.end(), maintains));
  const auto first = std::find_if(requests.begin(), requests.end(), maintains);
  return first == requests.end() ? nullptr : &*first;
}

void appendPhaseIntegralAuditWords(CanonicalWords& words, const PhaseIntegralAudit& audit)
{
    appendCanonicalZeroExtended(words, audit.interface_marker);
    interfaces::appendLevelSetGeometryRevisionWords(words, audit.raw_geometry_revision);
    interfaces::appendLevelSetGeometryRevisionWords(words, audit.corrected_geometry_revision);
    appendCanonicalWord(words, audit.raw_algebraic_revision);
    appendCanonicalWord(words, audit.corrected_algebraic_revision);
    appendCanonicalReal(words, audit.relative_tolerance);
    appendCanonicalWord(words, audit.field_update_applied ? 1u : 0u);
    appendCanonicalWord(words, audit.satisfied ? 1u : 0u);
    for (const auto& side : audit.sides) {
        appendCanonicalZeroExtended(words, side.side);
        for (const Real value : {side.coefficient, side.raw_measure, side.corrected_measure, side.raw_weighted_measure,
                                 side.corrected_weighted_measure, side.delta_norm, side.maximum_pointwise_norm,
                                 side.integral_scale, side.reference_norm, side.allowed_delta}) {
            appendCanonicalReal(words, value);
        }
        for (const auto* vector : {&side.raw_integral, &side.corrected_integral, &side.delta}) {
            for (const Real value : *vector) {
                appendCanonicalReal(words, value);
            }
        }
        appendCanonicalWord(words, side.satisfied ? 1u : 0u);
    }
}

} // namespace level_set
} // namespace FE
} // namespace svmp
