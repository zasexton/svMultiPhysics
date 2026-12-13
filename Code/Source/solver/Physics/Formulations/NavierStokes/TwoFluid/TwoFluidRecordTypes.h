/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_TWO_FLUID_TWO_FLUID_RECORD_TYPES_H
#define SVMP_PHYSICS_TWO_FLUID_TWO_FLUID_RECORD_TYPES_H

/**
 * @file TwoFluidRecordTypes.h
 * @brief Data types of the two-fluid accepted-stage diagnostic records:
 *        declarations, stage states, aggregation evidence, numerics (with
 *        the solve telemetry of FE/TimeStepping/NewtonSolver.h) and history
 *        records.
 *
 * The two-fluid formulation owns these coefficients and acceptance records.
 */

#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "FE/Core/Types.h"
#include "FE/Interfaces/LevelSetGeometrySnapshot.h"
#include "Physics/Formulations/NavierStokes/TwoFluid/IncompressibleTwoFluidDiagnostics.h"
#include "FE/Systems/OperatorRegistry.h"
#include "FE/Systems/OperatorStageMetadata.h"
#include "FE/TimeStepping/NewtonSolver.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::two_fluid {

/** Setup-time owner for one sharp incompressible two-fluid history stream. */
struct TwoFluidAcceptedStageDiagnosticDeclaration {
    int interface_marker{-1};
    FE::FieldId level_set_field{FE::INVALID_FIELD_ID};
    FE::FieldId negative_velocity_field{FE::INVALID_FIELD_ID};
    FE::FieldId negative_pressure_field{FE::INVALID_FIELD_ID};
    FE::FieldId positive_velocity_field{FE::INVALID_FIELD_ID};
    FE::FieldId positive_pressure_field{FE::INVALID_FIELD_ID};
    FE::systems::OperatorTag operator_tag{};
    std::string geometry_domain_id{};
    FE::Real level_set_isovalue{0.0};
    bool require_conservative_phase_momentum_reconciliation{false};
    bool require_accepted_stage_numerics{false};
    FE::Real pressure_stabilization_coefficient{0.0};
    IncompressibleTwoFluidDiagnosticParameters parameters{};
    std::string owner_component{};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStageDiagnosticDeclaration&,
        const TwoFluidAcceptedStageDiagnosticDeclaration&) = default;
};

/**
 * One already reduced state bound to its immutable communicator-canonical
 * snapshot revision and the rank-local mesh stamp used to validate it.
 */
struct AcceptedTwoFluidStageDiagnosticState {
    int interface_marker{-1};
    FE::interfaces::LevelSetGeometryRevision geometry_revision{};
    FE::interfaces::LevelSetGeometryLocalMeshRevision local_mesh_revision{};
    IncompressibleTwoFluidDiagnosticState diagnostics{};
};

/** Exact rank-invariant subset of an aggregation publication identity. */
struct TwoFluidAcceptedStageAggregationGeometryTelemetry {
    FE::constraints::SmallCutAggregationGeometryIdentityKind kind{
        FE::constraints::SmallCutAggregationGeometryIdentityKind::Unavailable};
    bool available{false};
    bool communicator_fingerprint_consensus_validated{false};
    std::string source_id{};
    std::string domain_id{};
    int interface_marker{-1};
    FE::Real isovalue{0.0};
    std::uint64_t source_layout_revision{0u};
    std::uint64_t source_value_revision{0u};
    std::uint64_t quadrature_policy_key{0u};
    std::uint64_t snapshot_revision_key{0u};
    std::uint64_t distributed_mesh_geometry_revision{0u};
    std::uint64_t distributed_mesh_topology_revision{0u};
    std::uint64_t distributed_ownership_revision{0u};
    std::uint64_t distributed_numbering_revision{0u};
    std::uint64_t canonical_fingerprint{0u};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStageAggregationGeometryTelemetry&,
        const TwoFluidAcceptedStageAggregationGeometryTelemetry&) = default;
};

/** Vector-free canonical subset of a successive aggregation transition. */
struct TwoFluidAcceptedStageAggregationTransitionTelemetry {
    TwoFluidAcceptedStageAggregationGeometryTelemetry
        geometry_identity_before{};
    TwoFluidAcceptedStageAggregationGeometryTelemetry
        geometry_identity_after{};
    std::uint64_t canonical_feature_class_fingerprint_before{0u};
    std::uint64_t canonical_feature_class_fingerprint_after{0u};
    std::uint64_t canonical_slave_set_fingerprint_before{0u};
    std::uint64_t canonical_slave_set_fingerprint_after{0u};
    std::size_t canonical_active_feature_count_before{0u};
    std::size_t canonical_active_feature_count_after{0u};
    std::size_t canonical_features_entered{0u};
    std::size_t canonical_features_exited{0u};
    std::size_t canonical_features_persisted{0u};
    std::size_t canonical_feature_classification_changes{0u};
    std::size_t canonical_features_became_rooted{0u};
    std::size_t canonical_features_became_rootless{0u};
    std::size_t canonical_aggregate_slaves_before{0u};
    std::size_t canonical_aggregate_slaves_after{0u};
    std::size_t canonical_aggregate_slaves_entered{0u};
    std::size_t canonical_aggregate_slaves_left{0u};
    FE::Real canonical_rootless_active_physical_volume_before{0.0};
    FE::Real canonical_rootless_active_physical_volume_after{0.0};
    FE::Real canonical_rootless_active_physical_volume_delta{0.0};
    bool canonical_topology_changed{false};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStageAggregationTransitionTelemetry&,
        const TwoFluidAcceptedStageAggregationTransitionTelemetry&) = default;
};

/** Canonical guard, topology, and aggregate-count evidence for one field. */
struct TwoFluidAcceptedStageAggregationTelemetry {
    TwoFluidAcceptedStageAggregationGeometryTelemetry geometry_identity{};
    std::uint64_t canonical_feature_class_fingerprint{0u};
    std::uint64_t canonical_slave_set_fingerprint{0u};
    std::size_t maximum_root_path_length{0u};
    std::size_t maximum_observed_root_path{0u};
    std::size_t root_path_guard_rejections{0u};
    FE::Real maximum_reference_extrapolation_distance{0.0};
    FE::Real maximum_observed_reference_extrapolation{0.0};
    std::size_t extrapolation_guard_rejections{0u};
    FE::Real maximum_absolute_coefficient{0.0};
    FE::Real maximum_observed_absolute_coefficient{0.0};
    FE::Real maximum_row_l1_norm{0.0};
    FE::Real maximum_observed_row_l1_norm{0.0};
    std::size_t line_guard_rejections{0u};
    std::size_t canonical_candidate_vertices{0u};
    std::size_t canonical_rooted_candidate_vertices{0u};
    std::size_t canonical_rootless_candidate_vertices{0u};
    std::size_t canonical_owned_aggregate_dofs{0u};
    std::size_t canonical_owned_pinned_dofs{0u};
    std::size_t canonical_strong_suppressed_dofs{0u};
    std::size_t canonical_active_feature_count{0u};
    std::size_t canonical_rooted_active_feature_count{0u};
    std::size_t canonical_rootless_active_feature_count{0u};
    FE::Real canonical_rootless_active_physical_volume{0.0};
    std::optional<TwoFluidAcceptedStageAggregationTransitionTelemetry>
        canonical_topology_transition{};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStageAggregationTelemetry&,
        const TwoFluidAcceptedStageAggregationTelemetry&) = default;
};

struct TwoFluidAcceptedStagePressureStabilizationTelemetry {
    FE::Real coefficient{0.0};
    std::optional<FE::Real> accepted_stage_work{};
    std::string work_reason{};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStagePressureStabilizationTelemetry&,
        const TwoFluidAcceptedStagePressureStabilizationTelemetry&) = default;
};

enum class TwoFluidAcceptedStageLinearIterationScope : std::uint8_t {
    SharedCoupledSolve,
    PhaseResolved,
};

enum class TwoFluidAcceptedStageNonlinearIterationScope : std::uint8_t {
    SharedCoupledSolve,
    PhaseResolved,
};

struct TwoFluidAcceptedStagePhaseNumerics {
    FE::geometry::CutIntegrationSide side{
        FE::geometry::CutIntegrationSide::Negative};
    TwoFluidAcceptedStageAggregationTelemetry velocity_aggregation{};
    TwoFluidAcceptedStageAggregationTelemetry pressure_aggregation{};
    TwoFluidAcceptedStagePressureStabilizationTelemetry
        pressure_stabilization{};
    TwoFluidAcceptedStageLinearIterationScope linear_iteration_scope{
        TwoFluidAcceptedStageLinearIterationScope::SharedCoupledSolve};
    std::optional<int> linear_iterations{};
    std::string linear_reason{};
    TwoFluidAcceptedStageNonlinearIterationScope nonlinear_iteration_scope{
        TwoFluidAcceptedStageNonlinearIterationScope::SharedCoupledSolve};
    std::optional<int> nonlinear_iterations{};
    std::string nonlinear_reason{};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStagePhaseNumerics&,
        const TwoFluidAcceptedStagePhaseNumerics&) = default;
};

struct TwoFluidAcceptedStageNumerics {
    FE::timestepping::AcceptedSolveTelemetry solve{};
    TwoFluidAcceptedStagePhaseNumerics negative_phase{};
    TwoFluidAcceptedStagePhaseNumerics positive_phase{};

    [[nodiscard]] friend bool operator==(
        const TwoFluidAcceptedStageNumerics&,
        const TwoFluidAcceptedStageNumerics&) = default;
};

/** Pending or accepted two-fluid diagnostics at the converged operator stage. */
struct TwoFluidAcceptedStageDiagnosticHistoryRecord {
    TwoFluidAcceptedStageDiagnosticDeclaration declaration{};
    FE::systems::OperatorStageMeasurementMetadata stage{};
    AcceptedTwoFluidStageDiagnosticState state{};
    std::optional<IncompressibleTwoFluidMomentumReconciliation>
        momentum_reconciliation{};
    std::optional<TwoFluidAcceptedStageNumerics> numerics{};
};

} // namespace svmp::Physics::formulations::navier_stokes::two_fluid

#endif // SVMP_PHYSICS_TWO_FLUID_TWO_FLUID_RECORD_TYPES_H
