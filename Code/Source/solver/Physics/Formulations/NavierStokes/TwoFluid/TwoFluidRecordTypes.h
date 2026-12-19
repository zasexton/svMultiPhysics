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
 *        declarations, stage states, numerics (with the solve telemetry of
 *        FE/TimeStepping/NewtonSolver.h and the aggregation evidence of
 *        FE/Constraints/SmallCutAggregationConstraint.h) and history records.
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
    FE::constraints::SmallCutAggregationEvidence velocity_aggregation{};
    FE::constraints::SmallCutAggregationEvidence pressure_aggregation{};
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
