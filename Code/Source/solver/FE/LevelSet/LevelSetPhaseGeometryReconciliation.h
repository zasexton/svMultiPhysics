/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_LEVELSET_LEVELSETPHASEGEOMETRYRECONCILIATION_H
#define SVMP_FE_LEVELSET_LEVELSETPHASEGEOMETRYRECONCILIATION_H

/**
 * @file LevelSetPhaseGeometryReconciliation.h
 * @brief Moves a P1 level set until its cut geometry carries given nodal
 *        active-side moments.
 *
 * After a conservative transport stage the active-side moments that the cut
 * geometry projects onto the phase graph differ from the transported ones.
 * reconcileConservativePhaseGeometry corrects the level set by
 * sensitivity-based steps on those moments (solveLevelSetP1PhaseGeometry-
 * Correction) with a backtracking line search, within a cumulative
 * interface-displacement bound and a sign margin that keeps the cut topology,
 * refreshing the cut geometry through a transaction for every trial.
 * Accepted wall-contact parents can be held fixed.
 */

#include "Core/Types.h"
#include "Geometry/CutQuadrature.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

struct ConservativePhaseRequest;
struct ConservativePhaseWorkflowHost;
class ConservativePhaseGeometryTransaction;
struct LevelSetGeometryDeclaration;

/// Nodal residual target - current: largest magnitude, Euclidean norm, sum.
// Moved from Application/Core/ApplicationDriver.cpp (lines 24046-24050 at 7d9ddc8a)
// with bodies, messages and collective order unchanged.
struct ConservativePhaseMomentMismatch {
  svmp::FE::Real maximum_nodal_residual{0.0};
  svmp::FE::Real residual_norm{0.0};
  svmp::FE::Real total_residual{0.0};
};

/// The residual target - current of two nodal moment vectors; throws on
/// different sizes or a non-finite residual.  Rank-local.
[[nodiscard]] ConservativePhaseMomentMismatch conservativePhaseMomentMismatch(
    std::span<const svmp::FE::Real> current,
    std::span<const svmp::FE::Real> target);

/// Outcome and accounting of reconcileConservativePhaseGeometry.
// Moved from Application/Core/ApplicationDriver.cpp (lines 24077-24097 at 7d9ddc8a)
// with bodies, messages and collective order unchanged.
struct ConservativePhaseGeometryReconciliationResult {
  bool success{false};
  bool target_reached{false};
  bool limited_by_displacement{false};
  bool limited_by_topology{false};
  int iterations{0};
  int line_search_evaluations{0};
  int geometry_refresh_requests{0};
  int geometry_rebuilds{0};
  int rejected_geometry_trials{0};
  std::size_t contact_protected_nodes{0u};
  svmp::FE::Real allowed_interface_displacement{0.0};
  svmp::FE::Real accumulated_interface_displacement_bound{0.0};
  svmp::FE::Real initial_residual_norm{0.0};
  svmp::FE::Real final_residual_norm{0.0};
  svmp::FE::Real maximum_final_nodal_residual{0.0};
  svmp::FE::Real final_total_residual{0.0};
  svmp::FE::Real maximum_removed_contact_increment{0.0};
  // The two acceptance gates.  The moment gate accepts when the largest nodal
  // and the total moment residual are within moment_tolerance; the last shape
  // correction reports its own gate (LevelSetP1PhaseGeometryCorrectionResult).
  // rejecting_gate names the gate that ended an unsuccessful reconciliation:
  // "shape_update" (no admissible correction), "moment" (iterations ended
  // with the moment residual above its tolerance), or empty.
  svmp::FE::Real moment_tolerance{0.0};
  svmp::FE::Real correction_absolute_tolerance{0.0};
  svmp::FE::Real correction_inactive_residual{0.0};
  svmp::FE::Real correction_projected_norm{0.0};
  std::string rejecting_gate{};
  std::string last_rejected_trial_diagnostic{};
  std::string diagnostic{};
};

/**
 * @brief Corrects the level-set slice of @p candidate until the projected
 *        nodal active-side moments match @p target_active_phase_mass.
 *
 * Uses host.fe_system.  Every trial refreshes the cut geometry through
 * @p transaction; on return the transaction holds the geometry of the
 * returned @p candidate.  Increments at nodes flagged in
 * @p contact_protected_nodes (graph size, or empty) are removed.  Collective
 * over the FE system's active communicator.
 */
[[nodiscard]] ConservativePhaseGeometryReconciliationResult
reconcileConservativePhaseGeometry(
    const ConservativePhaseWorkflowHost& host,
    ConservativePhaseRequest& request,
    std::span<const svmp::FE::Real> target_active_phase_mass,
    std::vector<svmp::FE::Real>& candidate,
    ConservativePhaseGeometryTransaction& transaction,
    std::span<const std::uint8_t> contact_protected_nodes = {});

// ---------------------------------------------------------------------------
// Phase-integral audit of a maintenance step
//
// auditPhaseIntegral compares, side by side, the coefficient-weighted integral
// of a field that maintenance does not edit before and after a maintenance
// step moved the level set (PhaseIntegralAudit).  The two states are one
// time level, the state the step started from and the state it produced, each
// evaluated on its own snapshot with its own algebraic revision.
// ---------------------------------------------------------------------------

/// One side of a level set at one state, as a phase-integral audit reads it:
/// the side, the side's coefficient, its measure, its coefficient-weighted
/// measure, the integral of the audited field over the side (three
/// components) and that field's largest pointwise norm on the side.
struct PhaseIntegralSideState {
  geometry::CutIntegrationSide side{geometry::CutIntegrationSide::Negative};
  svmp::FE::Real coefficient{0.0};
  svmp::FE::Real measure{0.0};
  svmp::FE::Real weighted_measure{0.0};
  std::array<svmp::FE::Real, 3> integral{{0.0, 0.0, 0.0}};
  svmp::FE::Real maximum_pointwise_norm{0.0};
};

/// One state of a level set as a phase-integral audit reads it: the geometry
/// revision of the snapshot its sides were evaluated on, the snapshot
/// revision key that evaluation recorded, the algebraic revision of the state
/// and its two sides, negative first.
struct PhaseIntegralState {
  interfaces::LevelSetGeometryRevision geometry_revision{};
  std::uint64_t evaluated_snapshot_revision_key{0u};
  std::uint64_t algebraic_revision{0u};
  std::array<PhaseIntegralSideState, 2> sides{};
};

/// One side's comparison of the raw and the corrected state.
struct PhaseIntegralAuditSide {
  geometry::CutIntegrationSide side{geometry::CutIntegrationSide::Negative};
  svmp::FE::Real coefficient{0.0};
  svmp::FE::Real raw_measure{0.0};
  svmp::FE::Real corrected_measure{0.0};
  svmp::FE::Real raw_weighted_measure{0.0};
  svmp::FE::Real corrected_weighted_measure{0.0};
  std::array<svmp::FE::Real, 3> raw_integral{{0.0, 0.0, 0.0}};
  std::array<svmp::FE::Real, 3> corrected_integral{{0.0, 0.0, 0.0}};
  std::array<svmp::FE::Real, 3> delta{{0.0, 0.0, 0.0}};
  svmp::FE::Real delta_norm{0.0};
  /// The larger of the two states' largest pointwise norms of the field.
  svmp::FE::Real maximum_pointwise_norm{0.0};
  /// The larger weighted measure times maximum_pointwise_norm, an upper
  /// bound of the integral's norm.  A field near zero has an integral near
  /// zero, so the change is measured against this scale as well.
  svmp::FE::Real integral_scale{0.0};
  /// max(|raw integral|, |corrected integral|, integral_scale).
  svmp::FE::Real reference_norm{0.0};
  /// relative_tolerance * reference_norm plus what the changed measure can
  /// carry, coefficient * maximum_pointwise_norm * |measure change|: a move
  /// of the level set that moves measure between the sides moves the
  /// field's integral over that measure with it.
  svmp::FE::Real allowed_delta{0.0};
  bool satisfied{false};

  [[nodiscard]] friend bool operator==(const PhaseIntegralAuditSide&,
                                       const PhaseIntegralAuditSide&) = default;
};

/// The audit of one interface across a maintenance step: both states'
/// geometry and algebraic revisions, the tolerance, whether the audited field
/// was edited (never: the audit admits no edit of it), the verdict and the
/// two sides, negative first.
struct PhaseIntegralAudit {
  int interface_marker{-1};
  interfaces::LevelSetGeometryRevision raw_geometry_revision{};
  interfaces::LevelSetGeometryRevision corrected_geometry_revision{};
  std::uint64_t raw_algebraic_revision{0u};
  std::uint64_t corrected_algebraic_revision{0u};
  svmp::FE::Real relative_tolerance{0.0};
  bool field_update_applied{false};
  bool satisfied{false};
  std::array<PhaseIntegralAuditSide, 2> sides{};
};

/// The refusal texts of a phase-integral audit (the owner's data), each
/// thrown as std::invalid_argument.
struct PhaseIntegralAuditTexts {
  /// A side state is invalid: the two states' sides or coefficients differ,
  /// a coefficient is not positive, a measure, weighted measure or integral
  /// is not finite, a measure or weighted measure is negative, or a weighted
  /// measure is not the coefficient times the measure.
  std::string_view invalid_side_states{};
  /// A side of an audit is invalid (the side counterpart of
  /// invalid_side_states, over the audit's own members).
  std::string_view side_invalid{};
  /// A side's delta is not its corrected integral minus its raw integral.
  std::string_view delta_inconsistent{};
  /// A side's delta norm, reference norm, allowed delta or verdict is not
  /// the one its members give.
  std::string_view side_gate_inconsistent{};
  /// The inputs' provenance is invalid: a negative marker, a tolerance that
  /// is not positive and finite, a zero revision, an incomplete geometry
  /// revision, a geometry revision of another marker or snapshot, or two
  /// geometry revisions of different sources, meshes or quadrature.
  std::string_view provenance_invalid{};
  /// An audit's own provenance is invalid (the counterpart of
  /// provenance_invalid), or it records an edit of the field.
  std::string_view metadata_invalid{};
  /// An audit's verdict is not the conjunction of its sides' verdicts.
  std::string_view verdict_inconsistent{};
};

/**
 * @brief Audits the coefficient-weighted integral of a field that a
 *        maintenance step does not edit, over each side of the level set
 *        @p interface_marker, between the @p raw state the step started from
 *        and the @p corrected state it produced, at one time level.
 *
 * When maintenance moves a level set, the integral of a field it does not
 * edit may change over each side only by @p relative_tolerance times the
 * side's reference norm plus what the changed measure can carry (coefficient
 * times the field's largest pointwise norm times the measure change).
 *
 * Refuses, in order: invalid provenance (texts.provenance_invalid), invalid
 * side states (texts.invalid_side_states, negative side first), then every
 * check of requireConsistentPhaseIntegralAudit on the result.  Weighted
 * measures agree with coefficient times measure through
 * systems::finiteValuesAgree with factor 64.  The audit is satisfied when
 * both sides are.  Rank-local.
 */
[[nodiscard]] PhaseIntegralAudit auditPhaseIntegral(
    int interface_marker,
    const PhaseIntegralState& raw,
    const PhaseIntegralState& corrected,
    svmp::FE::Real relative_tolerance,
    const PhaseIntegralAuditTexts& texts);

/**
 * @brief Refuses an inconsistent or non-finite phase-integral audit.
 *
 * In order: the audit's provenance and the absence of a field edit
 * (texts.metadata_invalid); for the negative and then the positive side, its
 * members (texts.side_invalid), its delta component by component
 * (texts.delta_inconsistent) and its gate (texts.side_gate_inconsistent);
 * then the verdict (texts.verdict_inconsistent).  Values agree through
 * systems::finiteValuesAgree with factor 64.  Rank-local.
 */
void requireConsistentPhaseIntegralAudit(const PhaseIntegralAudit& audit,
                                         const PhaseIntegralAuditTexts& texts);

/// The canonical words of @p audit: the interface marker, the raw and the
/// corrected geometry revisions (interfaces::appendLevelSetGeometryRevisionWords),
/// the two algebraic revisions, the tolerance, the update and verdict flags,
/// then each side: the side, its coefficient, measures, weighted measures,
/// delta norm, largest pointwise norm, integral scale, reference norm,
/// allowed delta, its raw and corrected integrals and delta, and its verdict.
void appendPhaseIntegralAuditWords(CanonicalWords& words, const PhaseIntegralAudit& audit);

/**
 * @brief The first conservative-phase request that maintains the level set
 *        @p interface, and in @p match_count how many do.
 *
 * A request maintains @p interface when its conservative-phase transport is
 * enabled with geometry reconciliation, its level-set field is
 * @p level_set_field_name, its isovalue is the interface's, and it advects
 * by the phase pair of the interface's marker.  Returns nullptr when none
 * does.  Rank-local.
 */
[[nodiscard]] const ConservativePhaseRequest* matchingConservativePhaseRequest(
    std::span<const ConservativePhaseRequest> requests,
    const LevelSetGeometryDeclaration& interface,
    std::string_view level_set_field_name,
    std::size_t& match_count);

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_LEVELSETPHASEGEOMETRYRECONCILIATION_H
