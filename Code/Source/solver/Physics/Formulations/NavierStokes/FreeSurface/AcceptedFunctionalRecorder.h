/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_FREE_SURFACE_ACCEPTED_FUNCTIONAL_RECORDER_H
#define SVMP_PHYSICS_FREE_SURFACE_ACCEPTED_FUNCTIONAL_RECORDER_H

/**
 * @file AcceptedFunctionalRecorder.h
 * @brief Evaluation and recording of the declared discrete functionals of
 *        an FE system on its authoritative level-set geometry snapshot.
 *
 * The declared functional groups (FE level_set AcceptedInterfaceRecords) are evaluated on
 * the snapshot of the system's cut-integration context at an accepted
 * endpoint: the stored functionals, endpoint powers, active-volume energies
 * and dissipation, exterior-pressure powers and backward-Euler kinetic
 * work, with communicator-consistent coverage and revisions.  Their values
 * are the measured 0-forms the formulation declares (Systems/FunctionalForms,
 * D49 steps E3 and E4), evaluated with an exact reduction.  The accepted
 * group is recorded in the functional records, and the level-set
 * maintenance reads the same values (LevelSetAuthoritativeFunctionalValue).
 *
 * Functions that take an FESystemHandle are collective over the system's
 * active communicator and must be called on every rank in the same order.
 */

#include "FE/Core/LogRecord.h"
#include "FE/Core/Types.h"
#include "FE/Forms/FormExpr.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/LevelSetMaintenanceWorkLedger.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FESystemHandle.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/SnapshotFunctionals.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/**
 * The values of one declared group in the recorder's own form
 * (SnapshotFunctionals' states), as it evaluates them: the interface, its
 * geometry provenance, the eight values with one state per wall, and each
 * optional channel group.  functionalGroupRecordOf writes the record.
 */
struct FreeSurfaceFunctionalGroupStates {
  int interface_marker{-1};
  FE::interfaces::LevelSetGeometryRevision geometry_revision{};
  bool geometry_pruning_occurred{false};
  FreeSurfaceDiscreteFunctionalState state{};
  std::optional<FreeSurfaceDiscreteFunctionalVariationState> endpoint_functional_power{};
  std::optional<FreeSurfaceActiveVolumeEnergyState> active_volume_energy{};
  std::optional<FreeSurfaceActiveVolumeDissipationState> active_volume_dissipation{};
  std::optional<FreeSurfaceExternalPressurePowerState> external_pressure_power{};
  std::optional<FreeSurfaceBackwardEulerKineticWorkState> backward_euler_kinetic_work{};
};

/// The record of @p group under @p declaration: each value entered under its
/// channel name in a table that starts from the catalogue's all-absent row,
/// converted once (FE::systems::rowFromValues); one boundary row per wall.
[[nodiscard]] FE::level_set::FunctionalGroupRecord functionalGroupRecordOf(
    const FreeSurfaceFunctionalGroupStates& group,
    const FE::level_set::FunctionalGroupDeclaration& declaration);

/// The recorder's values of @p record, read by catalogue position: an absent
/// optional group is absent; an absent plain value is a quiet NaN.
[[nodiscard]] FreeSurfaceFunctionalGroupStates functionalGroupStatesOf(
    const FE::level_set::FunctionalGroupRecord& record);

/**
 * @brief The accepted records of the declared functional groups of the
 *        current geometry without their values (collective).
 *
 * One record per declaration, in declaration order: the geometry revision of
 * the interface's snapshot and one boundary row per wall, with
 * communicator-consistent declarations and snapshots.  Every value is zero;
 * the values are the declared functionals (evaluateDeclaredAcceptedFunctionals,
 * recordAcceptedFunctionals, levelSetMaintenanceFunctionalValues).
 */
std::vector<FE::level_set::FunctionalGroupRecord>
currentAcceptedFunctionalLayouts(const FE::systems::FESystemHandle& sim);

/**
 * @brief The accepted records of the current geometry with the values of the
 *        declared functionals on @p solution (collective).
 *
 * The layouts, the solution channels the declarations name (endpoint power,
 * active-volume energy, dissipation, exterior-pressure power; only with a
 * nonempty @p solution) and the values of the measured 0-forms the
 * formulation declares, with the exact reduction.  Throws when a recorded
 * quantity has no declared functional.
 */
std::vector<FE::level_set::FunctionalGroupRecord>
evaluateDeclaredAcceptedFunctionals(
    const FE::systems::FESystemHandle& sim,
    std::span<const FE::Real> solution,
    FE::Real time = 0.0,
    FE::Real dt = 0.0);

/// The functional values that the level-set maintenance ledger reads, from
/// @p records (one per declaration, in declaration order) evaluated on
/// @p solution.
std::vector<LevelSetAuthoritativeFunctionalValue>
levelSetMaintenanceFunctionalValues(
    const FE::systems::FESystemHandle& sim,
    std::span<const FE::level_set::FunctionalGroupRecord> records,
    std::span<const FE::Real> solution,
    FE::Real time = 0.0,
    FE::Real dt = 0.0);

/**
 * @brief Map entry R2.113, without collectives: the reason this rank cannot
 *        bind the kinetic work of the accepted group to the latest accepted
 *        group, or empty when it binds or no record carries kinetic work.
 *
 * The rule, for each record with kinetic work: with a zero step length its
 * previous and endpoint revisions are equal.  Otherwise a step after the
 * latest accepted one needs a history of at least one record per
 * declaration, whose last records share one step and time and hold the
 * declarations in order (content keys), and the record's row among them
 * carries kinetic work whose endpoint revision is the record's previous
 * revision.  A step that is not after the latest accepted one has no reason;
 * when several records fail, the last one names it.  Reads the accepted step
 * and dt; each record's kinetic work (previous and endpoint revisions); the
 * latest rows' step, time, declaration and kinetic work (endpoint
 * revision); each declaration's content key.  Requires
 * accepted_records.size() == declarations.size().
 */
[[nodiscard]] std::string kineticWorkBindingFailure(
    std::uint64_t accepted_step,
    FE::Real dt,
    std::span<const FE::level_set::FunctionalGroupRecord>
        accepted_records,
    std::span<const FE::level_set::FunctionalGroupRecord>
        existing_history,
    std::span<const FE::level_set::FunctionalGroupDeclaration>
        declarations);

/**
 * @brief Map entry R2.113 (printed by the root), without collectives: the
 *        record of a kinetic-work binding that some rank could not establish,
 *        with this rank's reason, or failure_on_another_rank when it has none.
 */
[[nodiscard]] FE::LogRecord kineticWorkBindingRecord(
    std::uint64_t accepted_step,
    const std::string& local_binding_failure);

/**
 * @brief Evaluate the declared functionals at an accepted endpoint and
 *        record the group (FE::level_set::FunctionalGroupHistory::record).
 *
 * @return the recorded records, in declaration order
 */
std::vector<FE::level_set::FunctionalGroupRecord>
recordAcceptedFunctionals(
    const FE::systems::FESystemHandle& sim,
    std::uint64_t accepted_step,
    FE::Real accepted_time,
    FE::Real dt,
    std::uint64_t pre_maintenance_endpoint_state_revision,
    std::uint64_t state_revision,
    std::span<const FE::level_set::AcceptedInterfaceStage>
        contact_stages = {},
    std::span<const FE::Real> accepted_solution = {},
    std::span<const FE::Real> backward_euler_previous_solution = {},
    std::optional<std::uint64_t> accepted_extension_map_revision =
        std::nullopt,
    bool* backward_euler_kinetic_work_bound = nullptr);

/**
 * @brief Record the initial accepted functional group (dt = 0), with the
 *        accepted contact stages of the initial state
 *        (Interfaces/ContactLineStageObservables).
 */
void recordInitialAcceptedFunctionalBaseline(
    const FE::systems::FESystemHandle& sim,
    std::uint64_t initial_step,
    FE::Real initial_time,
    std::span<const FE::Real> initial_solution,
    bool record_backward_euler_kinetic_baseline = false,
    std::optional<std::uint64_t> initial_extension_map_revision =
        std::nullopt);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface

#endif // SVMP_PHYSICS_FREE_SURFACE_ACCEPTED_FUNCTIONAL_RECORDER_H
