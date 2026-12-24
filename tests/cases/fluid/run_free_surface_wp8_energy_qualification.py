#!/usr/bin/env python3
"""Run the frozen WP-8 geometry-coupling and energy prerequisite matrix.

Only ``--requested-claim low_level_prerequisite`` is accepted. Requests for
FSR-09, WP-8, or complete-energy closure fail before build or test execution.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIRECTORY))

_SHARED_RUNNER_IMPORT_PATH = (
    SCRIPT_DIRECTORY / "run_free_surface_wp2_geometry_qualification.py"
)
_SHARED_RUNNER_MODULE_NAME = (
    "_free_surface_wp8_private_geometry_qualification_runner"
)
_SHARED_RUNNER_SPEC = importlib.util.spec_from_file_location(
    _SHARED_RUNNER_MODULE_NAME,
    _SHARED_RUNNER_IMPORT_PATH,
)
if _SHARED_RUNNER_SPEC is None or _SHARED_RUNNER_SPEC.loader is None:
    raise ImportError(f"cannot load shared runner: {_SHARED_RUNNER_IMPORT_PATH}")
strict_runner = importlib.util.module_from_spec(_SHARED_RUNNER_SPEC)
sys.modules[_SHARED_RUNNER_MODULE_NAME] = strict_runner
_SHARED_RUNNER_SPEC.loader.exec_module(strict_runner)


SCRIPT_PATH = Path(__file__).resolve()
REPOSITORY_ROOT = SCRIPT_PATH.parents[3]
PARAMETERS_HEADER = (
    REPOSITORY_ROOT / "Code" / "Source" / "solver" / "Parameters.h"
)
PARAMETERS_SOURCE = (
    REPOSITORY_ROOT / "Code" / "Source" / "solver" / "Parameters.cpp"
)
APPLICATION_DRIVER_SOURCE = (
    REPOSITORY_ROOT
    / "Code"
    / "Source"
    / "solver"
    / "Application"
    / "Core"
    / "ApplicationDriver.cpp"
)
# The production sources that the contract searches for symbols (every C++
# source and header under the solver tree outside Tests directories), so that
# a definition is found wherever a refactoring moves it.
PRODUCTION_SOURCE_ROOT = REPOSITORY_ROOT / "Code" / "Source" / "solver"
PRODUCTION_SOURCE_SUFFIXES = (".cpp", ".h", ".hpp")
# Fail-closed tests read a mutated copy in place of a production source.
SOURCE_OVERRIDES: dict[Path, Path] = {}
DEFAULT_REGISTRY = SCRIPT_PATH.with_name(
    "free_surface_wp8_energy_qualification_matrix.json"
)
EXPECTED_REGISTRY_SHA256 = (
    "9f105f0f5ad5034e91f4b8365aff696de46540d2edcf618f3907cafee1ccb729"
)
SHARED_RUNNER_PATH = Path(strict_runner.__file__).resolve()
SHARED_RUNNER_SHA256 = strict_runner.sha256_file(SHARED_RUNNER_PATH)

EXPECTED_ARCHITECTURE_RECORD = (
    "Documentation/free_surface_wp8_geometry_energy_architecture.md"
)
EXPECTED_SOURCE_TEST_FILES = {
    "FreeSurfaceGeometrySnapshot": (
        "Code/Source/solver/FE/Tests/Unit/Geometry/"
        "test_GeneratedActiveBoundaryDomain.cpp"
    ),
    "NewtonSolverExternalStateFixedPoint": (
        "Code/Source/solver/FE/Tests/Unit/TimeStepping/test_NewtonSolver.cpp"
    ),
    "TimeLoopConvergence": (
        "Code/Source/solver/FE/Tests/Unit/TimeStepping/"
        "test_TimeLoopConvergence.cpp"
    ),
    "GeneralSimulationParameters": (
        "Code/Source/solver/Application/Tests/Unit/test_OpenVesselExamples.cpp"
    ),
    "ApplicationDriverLevelSetWorkflows": (
        "Code/Source/solver/Application/Tests/Unit/"
        "test_ApplicationDriverLevelSetWorkflows.cpp"
    ),
    "ApplicationDriverConservativePhaseCandidatesTest": (
        "Code/Source/solver/Application/Tests/Unit/"
        "test_ApplicationDriverLevelSetWorkflows.cpp"
    ),
    "ApplicationDriverLevelSetVolumeCorrection": (
        "Code/Source/solver/Application/Tests/Unit/"
        "test_ApplicationDriverLevelSetWorkflows.cpp"
    ),
    "FreeSurfaceEnergyLedger": (
        "Code/Source/solver/Application/Tests/Unit/"
        "test_FreeSurfaceEnergyLedger.cpp"
    ),
    "ApplicationDriverLevelSetWorkflowsMPI": (
        "Code/Source/solver/Application/Tests/Unit/"
        "test_ApplicationDriverLevelSetWorkflowsMPI.cpp"
    ),
    "OpenVesselExamples": (
        "Code/Source/solver/Application/Tests/Unit/test_OpenVesselExamples.cpp"
    ),
}
EXPECTED_FREEZE_SCOPE = (
    "This matrix freezes prerequisite evidence for explicit production selection "
    "between generalized-alpha and backward Euler, the backward-Euler endpoint "
    "transaction, the selected generated-state outer fixed point, transactional "
    "rollback, discrete surface/wall/volume functional evaluation, a "
    "fixed-topology first variation, extension refresh behavior, topology-event "
    "diagnostics, the accepted/rejected level-set maintenance ledger, and the "
    "prospective complete-channel ledger validation/publication contract. The "
    "maintenance evidence covers ordered transport, limiting, reinitialization, "
    "geometry-reconciliation, and global-correction potential-change rows with "
    "explicit revision provenance. The prospective ledger tests validate "
    "completeness, ownership, endpoint continuity, attempt sequencing, "
    "fixed-topology acceptance, and zero accepted contribution for rejection; "
    "they do not establish production channel assembly, a backward-Euler energy "
    "balance, an energy-stable split, a complete physical and numerical energy "
    "identity, outer contraction, topology-event acceptance, or any WP-8 "
    "simulation exit."
)
EXPECTED_SELECTED_STRATEGY = {
    "strategy": "energy_stable_partitioned_outer_iteration_target",
    "implemented_solver_form": (
        "regenerate_generated_state_then_solve_frozen_inner_newton_problem"
    ),
    "generated_state": [
        "authoritative_cut_geometry",
        "projected_curvature",
        "state_dependent_constraints",
        "bounded_velocity_extension_map",
    ],
    "inner_problem": "R(u,G_k)=0_with_G_k_frozen",
    "current_convergence_certificate": (
        "zero_inner_update_after_regenerating_G_from_the_same_algebraic_state"
    ),
    "complete_shape_tangent_selected": False,
    "discrete_energy_stability_proved": False,
    "wp8_closure_claimed": False,
}
EXPECTED_TRANSIENT_SCHEME_PREREQUISITE = {
    "xml_parameter": "Transient_time_integration_scheme",
    "default": "GeneralizedAlpha",
    "exact_supported_values": [
        "GeneralizedAlpha",
        "BackwardEuler",
    ],
    "backward_euler_contract": {
        "stage_alpha_f": 1.0,
        "spectral_radius": "inapplicable",
        "pde_rate_initialization": False,
        "generated_state_time": "accepted_endpoint",
    },
    "qualification_boundary": (
        "Selection, rejection, and one-step endpoint transaction only; no "
        "backward-Euler free-surface energy identity, refinement result, or "
        "WP-8 simulation exit is claimed."
    ),
}
EXPECTED_IMPLEMENTED_ENERGY_CHANNELS = [
    "liquid_gas_surface_functional",
    "young_wetted_wall_functional",
    "volume_constraint_potential",
    "accepted_dynamic_contact_line_dissipation",
    "accepted_sharp_wall_slip_dissipation",
    "maintenance_transport_surface_wall_volume_potential_change",
    "maintenance_limiting_surface_wall_volume_potential_change",
    "maintenance_reinitialization_surface_wall_volume_potential_change",
    "maintenance_geometry_reconciliation_surface_wall_volume_potential_change",
    "maintenance_global_correction_surface_wall_volume_potential_change",
    "maintenance_rejected_attempt_zero_accepted_contribution",
    "maintenance_zero_row_accepted_and_rejected_attempt_outcomes",
    "prospective_complete_channel_ledger_validation_and_publication_contract",
]
EXPECTED_MISSING_ENERGY_CHANNELS = [
    "kinetic_energy",
    "gravitational_energy",
    "gas_or_compressibility_energy_when_applicable",
    "bulk_viscous_dissipation",
    "external_pressure_work",
    "body_force_work",
    "vms_pspg_numerical_work",
    "ghost_penalty_or_aggregation_numerical_work",
    "extension_numerical_work",
    "pruning_numerical_work",
    "complete_rejected_attempt_energy_account_across_all_channels",
]
EXPECTED_THRESHOLD_BASIS_KEYS = {
    "functional_first_variation",
    "ghost_exclusion",
    "outer_fixed_point",
    "maintenance_ledger",
    "energy_account",
}
EXPECTED_GROUP_TESTS = {
    "discrete_functional_variation_serial": (
        "geometry",
        1,
        1,
        [
            "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
            "FreeSurfaceGeometrySnapshot.DiscreteFunctionalExcludesGhostRuleContributions",
        ],
    ),
    "generated_state_outer_fixed_point_serial": (
        "systems",
        1,
        1,
        [
            "NewtonSolverExternalStateFixedPoint.RequiresFreshlyRegeneratedResidualBeforeConvergence",
            "NewtonSolverExternalStateFixedPoint.OuterIterationFailureRestoresSolutionHistoryAndRateState",
            "NewtonSolverExternalStateFixedPoint.RefreshFailureRestoresAuxiliaryAndBorderedStateBeforeCallback",
            "NewtonSolverExternalStateFixedPoint.StageTimeConstraintIsEstablishedBeforeSnapshotAndRollback",
            "NewtonSolverExternalStateFixedPoint.ReallocatesJacobianAfterOuterConstraintSparsityChange",
            "NewtonSolverExternalStateFixedPoint.FirstGeneratedConstraintRefreshDefinesCanonicalRollbackEntry",
            "TimeLoopConvergence.BackwardEulerExternalStateFixedPointPreservesEndpointTransaction",
        ],
    ),
    "complete_energy_ledger_contract_serial": (
        "application",
        1,
        1,
        [
            "FreeSurfaceEnergyLedger.CommitsOneCompleteBackwardEulerFixedTopologyBalance",
            "FreeSurfaceEnergyLedger.AcceptedHistoryRequiresContinuousEndpointAndOwnerProvenance",
            "FreeSurfaceEnergyLedger.RejectedHistoryAlsoLocksChannelOwnerProvenance",
            "FreeSurfaceEnergyLedger.UnstagedRejectionPreservesReasonWithoutInventingBalanceValues",
            "FreeSurfaceEnergyLedger.PartialEndpointProvenanceCannotStageOrClaimTopologyChange",
            "FreeSurfaceEnergyLedger.TopologyChangeCannotCommitAndRejectedAttemptContributesZero",
            "FreeSurfaceEnergyLedger.MissingChannelsAndNegativeDissipationFailClosed",
            "FreeSurfaceEnergyLedger.EveryChannelRequiresOneNamedApplicableOwner",
            "FreeSurfaceEnergyLedger.RequiresOneEndpointIntervalAndIncreasingTransactionIdentifiers",
            "FreeSurfaceEnergyLedger.GasApplicabilityMustBeExplicitAndStableAcrossTheStep",
        ],
    ),
    "application_geometry_energy_prerequisites_serial": (
        "application",
        1,
        1,
        [
            "GeneralSimulationParameters.ParsesOptionalTransientTimeIntegrationScheme",
            "ApplicationDriverLevelSetWorkflows.SelectsBackwardEulerAndRejectsUnsupportedTransientScheme",
            "ApplicationDriverLevelSetWorkflows.OuterFixedPointReportsFrozenInnerJacobianGeometry",
            "ApplicationDriverLevelSetWorkflows.CutTopologyChangeTraceIdentifiesNonsmoothNewtonEvent",
            "ApplicationDriverLevelSetWorkflows.RefreshesMultipleGeneratedCutDomainsIntoOneContext",
            "ApplicationDriverLevelSetWorkflows.AcceptedFunctionalUsesAuthoritativeSnapshotAndRecordsGlobalState",
            "ApplicationDriverLevelSetWorkflows.AlgebraicExtensionRefreshReprojectsStateAndChangesRevision",
            "ApplicationDriverLevelSetWorkflows.ReducedD38MapFailureUsesBoundedRefreshNeutralFallback",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerPublishesReinitializationOnlyAtCommit",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerKeepsReinitializationAndCorrectionAdditive",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerReportsSameStateAsZeroWork",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerRollbackPublishesNoAcceptedRow",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerRejectsDiscontinuousRows",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerPublishesZeroRowAttemptOutcomes",
            "ApplicationDriverLevelSetWorkflows.MaintenanceWorkLedgerRequiresExplicitCutTopologyProvenance",
            "ApplicationDriverLevelSetWorkflows.ConvergedMaintenanceAppliesOneRepresentationDeltaToEveryHistoryLevel",
            "ApplicationDriverConservativePhaseCandidatesTest.StagesAndCommitsTheTransportedPhaseAgainstAuthoritativeGeometry",
            "ApplicationDriverLevelSetVolumeCorrection.CandidateGeometryFailureRestoresCompleteMaintenanceTransaction",
        ],
    ),
    "energy_law_accounting_serial": (
        "application",
        1,
        1,
        [
            "OpenVesselExamples.CodeBuiltDropStagesAndAcceptsTheWorkOfEveryStepUnderAnInteriorStageLaw",
            "OpenVesselExamples.CodeBuiltDropEvaluatesAnEndStateLawWithoutACapture",
            "OpenVesselExamples.CodeBuiltDropPrintsAnAdjustedLastStepAsNotEvaluated",
            "OpenVesselExamples.CarriedFreeSurfaceAdvancesARealXmlDeckToItsFirstOutputs",
            "ApplicationDriverLevelSetWorkflows.EnergyParticipantEvaluatesTheAttemptsOfARestartWithAnotherStepFromTheSecond",
            "ApplicationDriverLevelSetWorkflows.LawSampleCaptureWithoutAContactStageIsClearedByARejectedAttempt",
        ],
    ),
    "distributed_geometry_refresh_prerequisite": (
        "application_mpi",
        2,
        2,
        [
            "ApplicationDriverLevelSetWorkflowsMPI.ActiveCutRefreshUsesCommunicatorWideSortedBoundaryMarkerUnion",
            "ApplicationDriverLevelSetWorkflowsMPI.MaintenanceWorkRowsAreIdenticalAcrossTwoRanks",
            "ApplicationDriverLevelSetWorkflowsMPI.MaintenanceAlgebraicRevisionRejectsRankLocalSlices",
        ],
    ),
}
EXPECTED_QUANTITATIVE_EVIDENCE = {
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_first_variation_fd_case_count",
    ): ("integer", "equal", 2),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_surface_area_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_surface_energy_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_wetted_wall_area_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_young_wall_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_volume_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_volume_potential_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalFirstVariationMatchesCentralDifference",
        "functional_total_fd_max_relative_error",
    ): ("real", "less_than_or_equal", 2.0e-7),
    (
        "FreeSurfaceGeometrySnapshot.DiscreteFunctionalExcludesGhostRuleContributions",
        "functional_first_variation_ghost_contribution_count",
    ): ("integer", "equal", 0),
}
EXPECTED_METHOD_EXITS = {
    "partitioned_split_discrete_energy_argument",
    "backward_euler_constant_surface_tension_closed_balance",
    "complete_accepted_state_energy_dissipation_external_and_numerical_work_ledger",
    "common_stage_geometry_state_transport_contact_and_maintenance_contract",
    "same_state_full_geometry_curvature_constraint_and_extension_refresh_neutrality",
    "geometry_dependent_residual_directional_derivative_matrix",
    "outer_fixed_point_contraction_under_h_dt_cut_shift_and_mpi_refinement",
    "topology_detection_snapshot_invalidation_restart_or_rejection_energy_jump_and_minimum_feature_policy",
    "generalized_alpha_stage_consistency_after_backward_euler_closure",
    "energy_residual_threshold_and_refinement_rule_frozen_before_simulation",
}
EXPECTED_SIMULATION_EXITS = {
    "static_cap_complete_energy_residual_refinement",
    "capillary_relaxation_complete_energy_residual_refinement",
    "linear_capillary_wave_complete_energy_residual_refinement",
    "droplet_oscillation_complete_energy_residual_refinement",
    "sloshing_complete_energy_residual_refinement",
    "wetting_relaxation_complete_energy_residual_refinement",
}
EXPECTED_CLOSURE_REQUEST_POLICY = {
    "accepted_claim": "low_level_prerequisite",
    "rejected_claims": [
        "fsr09_closure",
        "wp8_closure",
        "q3_closure",
        "q4_closure",
        "q5_closure",
        "complete_energy_law",
    ],
    "reject_any_claim_suffix": "_closure",
    "diagnostic": (
        "The frozen prerequisite slice verifies the implemented maintenance "
        "ledger but does not prove split-energy stability, complete the "
        "physical and numerical energy identity, establish contraction, "
        "define topology-event acceptance, or execute the required "
        "simulations."
    ),
}
EXPECTED_DISPOSITION = {
    "prerequisite_evidence_frozen": True,
    "fsr09_closed": False,
    "wp8_closed": False,
    "q3_closed": False,
    "q4_closed": False,
    "q5_closed": False,
    "complete_energy_law_available": False,
}
EXPECTED_SCOPE = (
    "WP-8 transient-scheme, endpoint-transaction, maintenance-ledger, and "
    "existing low-level prerequisite evidence only; this matrix does not "
    "close FSR-09, WP-8, Q3, Q4, or Q5 and does not establish a complete "
    "discrete energy law."
)


def _require_tokens_in_order(
    source: str, tokens: tuple[str, ...], label: str
) -> None:
    offset = 0
    for token in tokens:
        location = source.find(token, offset)
        if location < 0:
            raise ValueError(
                f"WP-8 production source contract lost {label}: {token}"
            )
        offset = location + len(token)


def _production_sources(token: str) -> list[tuple[Path, str]]:
    """The production sources that contain token, with their text."""
    sources = []
    for path in sorted(PRODUCTION_SOURCE_ROOT.rglob("*")):
        if (
            path.suffix not in PRODUCTION_SOURCE_SUFFIXES
            or "Tests" in path.relative_to(PRODUCTION_SOURCE_ROOT).parts
            or not path.is_file()
        ):
            continue
        text = SOURCE_OVERRIDES.get(path, path).read_text(encoding="utf-8")
        if token in text:
            sources.append((path, text))
    return sources


def _skip_blanks_and_comments(text: str, index: int) -> int:
    while index < len(text):
        if text[index].isspace():
            index += 1
        elif text.startswith("//", index):
            end = text.find("\n", index)
            index = len(text) if end < 0 else end + 1
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = len(text) if end < 0 else end + 2
        else:
            break
    return index


def _closing_bracket(text: str, index: int) -> int:
    """Index just past the bracket that closes text[index] (one of '({['),
    skipping comments and string and character literals; -1 when the text
    ends first."""
    closing = {"(": ")", "{": "}", "[": "]"}
    stack = [closing[text[index]]]
    position = index + 1
    while position < len(text):
        character = text[position]
        if text.startswith("//", position):
            end = text.find("\n", position)
            if end < 0:
                return -1
            position = end + 1
            continue
        if text.startswith("/*", position):
            end = text.find("*/", position + 2)
            if end < 0:
                return -1
            position = end + 2
            continue
        raw = re.match(r'R"([^ ()\\\t\n]{0,16})\(', text[position:position + 20])
        if raw and (position == 0 or not (text[position - 1].isalnum() or text[position - 1] == "_")):
            end = text.find(")" + raw.group(1) + '"', position + raw.end())
            if end < 0:
                return -1
            position = end + len(raw.group(1)) + 2
            continue
        if character == '"' or (
            character == "'" and not text[position - 1].isalnum()
        ):
            end = position + 1
            while end < len(text) and text[end] != character:
                end += 2 if text[end] == "\\" else 1
            if end >= len(text):
                return -1
            position = end + 1
            continue
        if character in closing:
            stack.append(closing[character])
        elif character in ")}]":
            if not stack or stack.pop() != character:
                return -1
            if not stack:
                return position + 1
        position += 1
    return -1


def _function_definitions(text: str, declarator: re.Pattern[str]) -> list[str]:
    """The text of every function definition in text whose declarator matches
    declarator (a pattern that ends at the opening parenthesis of the
    parameters), from the match to the brace that closes the body.
    Declarations, deleted and defaulted functions are not definitions."""
    definitions = []
    for match in declarator.finditer(text):
        index = _closing_bracket(text, match.end() - 1)
        if index < 0:
            continue
        index = _skip_blanks_and_comments(text, index)
        while True:
            qualifier = re.match(r"(?:const|noexcept|override|final)\b", text[index:])
            if qualifier is None:
                break
            index = _skip_blanks_and_comments(text, index + qualifier.end())
            if text.startswith("(", index):
                index = _skip_blanks_and_comments(
                    text, _closing_bracket(text, index)
                )
        if text.startswith(":", index) and not text.startswith("::", index):
            # constructor initializer list
            index = _skip_blanks_and_comments(text, index + 1)
            while index < len(text):
                member = re.match(r"[A-Za-z_][\w:]*(?:<[^<>;{}]*>)?", text[index:])
                if member is None:
                    break
                index = _skip_blanks_and_comments(text, index + member.end())
                if index >= len(text) or text[index] not in "({":
                    break
                index = _skip_blanks_and_comments(
                    text, _closing_bracket(text, index)
                )
                if text.startswith(",", index):
                    index = _skip_blanks_and_comments(text, index + 1)
                    continue
                break
        if not text.startswith("{", index):
            continue
        end = _closing_bracket(text, index)
        if end < 0:
            continue
        definitions.append(text[match.start():end])
    return definitions


def _isolate_production_definition(
    declarator: re.Pattern[str], token: str, label: str
) -> tuple[Path, str]:
    """The one production definition that declarator names, wherever it is."""
    found = [
        (path, definition)
        for path, text in _production_sources(token)
        for definition in _function_definitions(text, declarator)
    ]
    if len(found) != 1:
        raise ValueError(
            f"WP-8 production source contract cannot isolate the {label}"
        )
    return found[0]


# The contact stage of an attempt is the time level the integrator issued for
# it: FE's attempt-stage participant maps FE's attempt resolution to its
# texts (AttemptStageParticipant::attemptTimeLevel), and its agreed resolver
# (AttemptStageParticipant::agreedAttemptTimeLevel) applies it with the run's
# own capability row and record name, which the driver hands to the
# participant's context from the run's integrator.
CONTACT_STAGE_TIME_LEVEL_RESOLVER = re.compile(
    r"\b(?:\w+::)*OperatorStageMeasurementMetadata\s+"
    r"(?:\w+::)*attemptTimeLevel\s*\("
)
COLLECTIVE_CONTACT_STAGE_TIME_LEVEL_RESOLVER = re.compile(
    r"\b(?:\w+::)*agreedAttemptTimeLevel\s*\("
)
# FE/TimeStepping: the time level of an attempt, the membership of a captured
# level in an attempt, and what each integrator certifies about its stages.
ATTEMPT_TIME_LEVEL_RESOLVER = re.compile(
    r"\b(?:\w+::)*AttemptTimeLevel\s+(?:\w+::)*resolveAttemptTimeLevel\s*\("
)
ATTEMPT_TIME_LEVEL_MEMBERSHIP = re.compile(
    r"\bbool\s+(?:\w+::)*timeLevelBelongsToAttempt\s*\("
)
STAGE_CAPABILITY_TABLE = re.compile(
    r"\b(?:\w+::)*OperatorStageCapabilities\s+"
    r"(?:\w+::)*operatorStageCapabilities\s*\("
)
# A requested first-rate initialization applies under generalized-alpha only,
# wherever FE/TimeStepping states it.
FIRST_RATE_INITIALIZATION_GUARD = re.compile(
    r"\bscheme\s*==\s*SchemeKind::GeneralizedAlpha\s*&&\s*"
    r"(?:options_\.)?initialize_first_order_rate_from_pde\b"
)


def _derived_class(base: str) -> re.Pattern[str]:
    """A class or struct whose first base is base (public or default)."""
    return re.compile(
        r"\b(?:class|struct)\s+(\w+)(?:\s+final)?\s*:\s*(?:public\s+)?"
        rf"(?:\w+::)*{base}\b"
    )


def contact_stage_time_level_resolver_source() -> Path:
    """The production source that defines the contact-stage time-level
    resolver."""
    return _isolate_production_definition(
        CONTACT_STAGE_TIME_LEVEL_RESOLVER,
        "attemptTimeLevel",
        "contact stage time-level resolver",
    )[0]


def first_rate_initialization_guards() -> list[tuple[Path, int]]:
    """The FE/TimeStepping sources that guard a requested first-rate
    initialization by the generalized-alpha integrator, with their counts."""
    guards = []
    for path, text in _production_sources(
        "initialize_first_order_rate_from_pde"
    ):
        parts = path.relative_to(PRODUCTION_SOURCE_ROOT).parts
        count = len(FIRST_RATE_INITIALIZATION_GUARD.findall(text))
        if parts[:2] == ("FE", "TimeStepping") and count:
            guards.append((path, count))
    return guards


def _step_participant_definitions() -> list[str]:
    """The member function definitions of every production step participant
    (a class derived from FE's IStepParticipant): the code that the
    transient loop composes through its step callbacks."""
    # A class derived from IStepParticipant is a participant, and so is a
    # class derived from a participant.
    found: set[str] = set()
    frontier = {"IStepParticipant"}
    while frontier:
        derived = {
            match.group(1)
            for base in frontier
            for _, text in _production_sources(base)
            for match in _derived_class(base).finditer(text)
        }
        frontier = derived - found
        found |= derived
    names = sorted(found)
    definitions = []
    for name in names:
        member = re.compile(rf"\b{name}::~?\w+\s*\(")
        for _, text in _production_sources(f"{name}::"):
            definitions.extend(_function_definitions(text, member))
    if not names or not definitions:
        raise ValueError(
            "WP-8 production source contract cannot isolate the step "
            "participants of the transient loop"
        )
    return definitions


def validate_wp8_production_source_contract() -> dict[str, int]:
    parameters_header = PARAMETERS_HEADER.read_text(encoding="utf-8")
    parameters_source = PARAMETERS_SOURCE.read_text(encoding="utf-8")
    application_source = APPLICATION_DRIVER_SOURCE.read_text(
        encoding="utf-8"
    )

    if (
        parameters_header.count(
            "Parameter<std::string> transient_time_integration_scheme;"
        )
        != 1
    ):
        raise ValueError(
            "WP-8 production source contract requires one typed transient "
            "scheme parameter"
        )
    for registration in (
        (
            'set_parameter("Spectral_radius_of_infinite_time_step", 0.5, '
            "!required, spectral_radius_of_infinite_time_step);"
        ),
        (
            'set_parameter("Transient_time_integration_scheme", '
            '"GeneralizedAlpha",\n'
            "      !required, transient_time_integration_scheme);"
        ),
    ):
        if parameters_source.count(registration) != 1:
            raise ValueError(
                "WP-8 production source contract requires optional "
                "spectral-radius and transient-scheme defaults"
            )

    resolver_start = application_source.find(
        "TransientTimeIntegrationSelection "
        "resolveTransientTimeIntegrationSelection("
    )
    resolver_end = application_source.find(
        "double parseDoubleEnv(", resolver_start
    )
    if resolver_start < 0 or resolver_end < 0:
        raise ValueError(
            "WP-8 production source contract cannot locate the transient "
            "scheme resolver"
        )
    resolver = application_source[resolver_start:resolver_end]
    # Configuration only: the two admitted names, no spectral radius for
    # backward Euler.  What a scheme certifies about its stages is FE's
    # capability table, pinned below.
    _require_tokens_in_order(
        resolver,
        (
            "parseTransientTimeIntegrationScheme(",
            "if (scheme == "
            "svmp::FE::timestepping::SchemeKind::BackwardEuler)",
            "selection.generalized_alpha_rho_inf = std::nullopt;",
            "return selection;",
            "const double rho_inf =",
            "spectral_radius_of_infinite_time_step.value();",
            "selection.generalized_alpha_rho_inf = rho_inf;",
        ),
        "fail-closed scheme semantics",
    )
    scheme_table_match = re.search(
        (
            r"constexpr\s+std::array\s*<\s*std::pair\s*<"
            r"\s*std::string_view\s*,"
            r"\s*svmp::FE::timestepping::SchemeKind\s*>\s*,"
            r"\s*(?P<declared_count>\d+)\s*>\s*"
            r"kTransientTimeIntegrationSchemes\s*\{\{"
            r"(?P<entries>.*?)"
            r"\}\};"
        ),
        application_source,
        flags=re.DOTALL,
    )
    if scheme_table_match is None:
        raise ValueError(
            "WP-8 production source contract requires an exact-two "
            "transient scheme table"
        )
    scheme_entry_pattern = re.compile(
        (
            r"\{\s*\"(?P<name>[^\"]+)\"\s*,"
            r"\s*svmp::FE::timestepping::SchemeKind::"
            r"(?P<kind>[A-Za-z0-9_]+)\s*\}"
        )
    )
    scheme_entries_text = scheme_table_match.group("entries")
    scheme_entries = [
        (match.group("name"), match.group("kind"))
        for match in scheme_entry_pattern.finditer(scheme_entries_text)
    ]
    scheme_table_residue = scheme_entry_pattern.sub(
        "", scheme_entries_text
    ).strip(" \t\r\n,")
    expected_scheme_entries = [
        ("GeneralizedAlpha", "GeneralizedAlpha"),
        ("BackwardEuler", "BackwardEuler"),
    ]
    if (
        int(scheme_table_match.group("declared_count")) != 2
        or scheme_entries != expected_scheme_entries
        or scheme_table_residue
    ):
        raise ValueError(
            "WP-8 production source contract requires exactly two canonical "
            "transient scheme entries"
        )
    _require_tokens_in_order(
        application_source,
        (
            "\"'. Supported values are exactly 'GeneralizedAlpha' and \"",
            "\"'BackwardEuler'.\"",
        ),
        "exact unsupported scheme diagnostic",
    )

    transient_start = application_source.find(
        "void ApplicationDriver::runTransient("
    )
    transient_end = application_source.find(
        "void ApplicationDriver::outputResults(", transient_start
    )
    if transient_start < 0 or transient_end < 0:
        raise ValueError(
            "WP-8 production source contract cannot isolate runTransient"
        )
    transient = application_source[transient_start:transient_end]
    _require_tokens_in_order(
        transient,
        (
            "resolveTransientTimeIntegrationSelection(",
            "svmp::FE::timestepping::TimeLoopOptions opts{};",
            "opts.scheme = transient_scheme.scheme;",
            "if (transient_scheme.generalized_alpha_rho_inf.has_value())",
            "opts.initialize_first_order_rate_from_pde =",
            "sim.time_history->repack(*sim.backend);",
        ),
        "pre-solve scheme selection and rate initialization",
    )
    # The integrator applies a requested first-rate initialization only
    # under generalized-alpha: one guard, in FE/TimeStepping.
    rate_guards = first_rate_initialization_guards()
    if [count for _, count in rate_guards] != [1]:
        raise ValueError(
            "WP-8 production source contract requires one generalized-alpha "
            "guard of the first-rate initialization in FE/TimeStepping"
        )

    # Unsupported schemes: contact stages exist for an integrator whose stage
    # is the endpoint or whose stage is captured exactly; theta, TRBDF2,
    # Newmark and the DG and CG collocation schemes certify neither, and DG0
    # is observed only.  The run refuses them with this diagnostic.
    _, capability_table = _isolate_production_definition(
        STAGE_CAPABILITY_TABLE,
        "operatorStageCapabilities",
        "integrator capability table",
    )
    _require_tokens_in_order(
        capability_table,
        (
            "case SchemeKind::BackwardEuler:",
            "return {.observation_available = true, .endpoint_stage = true, "
            ".endpoint_work_eligible = true};",
            "case SchemeKind::DG0:",
            "return {.observation_available = true};",
            "case SchemeKind::GeneralizedAlpha:",
            "return {.observation_available = true, "
            ".exact_capture_required = true};",
            "case SchemeKind::BDF2:",
            "case SchemeKind::VSVO_BDF:",
            "return {.endpoint_stage = true};",
            "case SchemeKind::ThetaMethod:",
            "case SchemeKind::TRBDF2:",
            "case SchemeKind::Newmark:",
            "case SchemeKind::DG1:",
            "case SchemeKind::DG:",
            "case SchemeKind::CG1:",
            "case SchemeKind::CG2:",
            "case SchemeKind::CG:",
            "break;",
            "return {};",
        ),
        "contact stages of supported schemes only",
    )
    if transient.count(
        "\"[svMultiPhysics::Application] Dynamic contact-stage provenance "
        "currently supports backward Euler, BDF2, VSVO BDF, and "
        "generalized-alpha time integration only.\""
    ) != 1:
        raise ValueError(
            "WP-8 production source contract requires the unsupported "
            "contact-stage scheme diagnostic"
        )

    # Authentic capture: an endpoint integrator's contact stage is the level
    # the participant captured for the attempt when the run's own row issued
    # it, and the attempt's endpoint level when nothing was captured; an
    # exact-capture integrator's is the level it issued and the participant
    # captured, never a nominal one.
    _, attempt_resolver = _isolate_production_definition(
        ATTEMPT_TIME_LEVEL_RESOLVER,
        "resolveAttemptTimeLevel",
        "attempt time-level resolver",
    )
    _require_tokens_in_order(
        attempt_resolver,
        (
            "if (capabilities.endpoint_stage)",
            "if (captured == nullptr)",
            "endpointTimeLevel(capabilities, record_name, temporal_order, "
            "history, attempt)",
            "if (!timeLevelBelongsToAttempt(*captured, history, attempt))",
            "AttemptTimeLevelStatus::Stale",
            "captured->capabilities != capabilities",
            "captured->scheme_name != record_name",
            "captured->temporal_order != temporal_order",
            "AttemptTimeLevelStatus::UnexpectedCapture",
            ".level = *captured",
            "if (!capabilities.exact_capture_required || captured == nullptr)",
            "AttemptTimeLevelStatus::MissingCapture",
            "if (!timeLevelBelongsToAttempt(*captured, history, attempt))",
            "AttemptTimeLevelStatus::Stale",
            ".level = *captured",
        ),
        "endpoint and authentic captured contact stages",
    )
    # Stale attempts: a captured level belongs to the attempt only with the
    # attempt's step, attempt index, start, step length and end.
    _, attempt_membership = _isolate_production_definition(
        ATTEMPT_TIME_LEVEL_MEMBERSHIP,
        "timeLevelBelongsToAttempt",
        "attempt time-level membership",
    )
    _require_tokens_in_order(
        attempt_membership,
        (
            "level.prospective_accepted_step == "
            "static_cast<std::uint64_t>(history.stepIndex() + 1)",
            "level.prospective_attempt == static_cast<std::uint64_t>(attempt)",
            "level.step_start_time, static_cast<Real>(history.time())",
            "level.dt, static_cast<Real>(history.dt())",
            "level.step_end_time, static_cast<Real>(history.attemptEndTime())",
        ),
        "stale captured contact stages",
    )
    _, contact_resolver = _isolate_production_definition(
        CONTACT_STAGE_TIME_LEVEL_RESOLVER,
        "attemptTimeLevel",
        "contact stage time-level resolver",
    )
    _require_tokens_in_order(
        contact_resolver,
        (
            "resolveAttemptTimeLevel(",
            "&pending_->time_level",
            "AttemptTimeLevelStatus::Resolved:",
            "return std::move(resolved.level);",
        ),
        "contact stages as the integrator's attempt time levels",
    )
    resolved_contact_stage = (
        "resolve_contact_stage_time_level_collectively("
    )
    if transient.count(resolved_contact_stage) != 2:
        raise ValueError(
            "WP-8 production source contract requires the resolved endpoint "
            "stage at both contact-stage sites"
        )
    _require_tokens_in_order(
        transient,
        (
            "const auto build_contact_stage_candidate =",
            resolved_contact_stage,
            "callbacks.on_step_candidate_ready =",
            resolved_contact_stage,
        ),
        "resolved prospective and final contact stages",
    )
    # Both contact-stage sites resolve through the agreed resolver of the
    # contact stage's attempt-stage participant, which applies the resolver
    # above with the capability row and record name of its context's run
    # part; the driver builds that run part from the run's step context, the
    # run's actual integrator.
    _, collective_resolver = _isolate_production_definition(
        COLLECTIVE_CONTACT_STAGE_TIME_LEVEL_RESOLVER,
        "agreedAttemptTimeLevel",
        "collective contact stage time-level resolver",
    )
    _require_tokens_in_order(
        collective_resolver,
        (
            "attemptTimeLevel(",
            "transient_scheme.stage_capabilities,",
            "transient_scheme.stage_record_name,",
        ),
        "collective resolution of the actual scheme's contact stage",
    )
    _require_tokens_in_order(
        transient,
        (
            "svmp::FE::level_set::stageCaptureContext(",
            "svmp::FE::timestepping::candidateStageRun(free_surface_step_context),",
        ),
        "contact-stage capture context from the actual scheme",
    )
    _require_tokens_in_order(
        transient,
        (
            "const auto resolve_contact_stage_time_level_collectively =",
            "agreedAttemptTimeLevel(",
        ),
        "contact-stage sites bound to the collective resolver",
    )
    # The scheme-independent transient body: runTransient and the step
    # participants it composes (code that left runTransient for them).
    transient_body = (transient, *_step_participant_definitions())
    if any("transient_scheme.stage_alpha_f" in part for part in transient_body):
        raise ValueError(
            "WP-8 production source contract forbids replacing authentic "
            "contact-stage provenance with the nominal scheme stage"
        )
    if any("generalizedAlphaFirstOrderFromRhoInf(" in part for part in transient_body):
        raise ValueError(
            "WP-8 production source contract forbids generalized-alpha "
            "parameter construction in the scheme-independent transient body"
        )
    if 'oopCout() << " rho_inf=n/a";' not in transient:
        raise ValueError(
            "WP-8 production source contract requires explicit inapplicable "
            "spectral-radius logging"
        )
    return {
        "exact_supported_scheme_count": 2,
        "endpoint_stage_sites": 2,
        "optional_scheme_defaults": 1,
        "scheme_guarded_rate_initialization_sites": 1,
    }


def _validate_unqualified_exits(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, list):
        raise ValueError(f"WP-8 {label} list is missing")
    identifiers: set[str] = set()
    for entry in value:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"id", "status"}
            or entry.get("status") != "REQUIRED_NOT_CLAIMED"
            or not isinstance(entry.get("id"), str)
        ):
            raise ValueError(f"WP-8 {label} entry is invalid")
        identifiers.add(entry["id"])
    if identifiers != expected or len(identifiers) != len(value):
        raise ValueError(f"WP-8 {label} list changed after freeze")


def _validate_source_definitions(registry: dict[str, Any]) -> None:
    if registry.get("source_test_files") != EXPECTED_SOURCE_TEST_FILES:
        raise ValueError("WP-8 source-test mapping changed after freeze")
    source_text: dict[str, str] = {}
    for suite, relative_path in EXPECTED_SOURCE_TEST_FILES.items():
        path = REPOSITORY_ROOT / relative_path
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"WP-8 source-test file is unavailable: {path}")
        source_text[suite] = path.read_text(encoding="utf-8")

    for group in registry.get("groups", []):
        for full_name in group.get("tests", []):
            suite, test = full_name.split(".", 1)
            if suite not in source_text:
                raise ValueError(
                    f"WP-8 test suite has no frozen source: {suite}"
                )
            pattern = re.compile(
                r"\bTEST(?:_F|_P)?\(\s*"
                + re.escape(suite)
                + r"\s*,\s*"
                + re.escape(test)
                + r"\s*\)",
                re.MULTILINE,
            )
            occurrences = len(pattern.findall(source_text[suite]))
            if occurrences != 1:
                raise ValueError(
                    f"WP-8 source definition count for {full_name} is "
                    f"{occurrences}, expected 1"
                )


def validate_wp8_contract(registry: dict[str, Any]) -> dict[str, Any]:
    if registry.get("prospective_tests") != []:
        raise ValueError("WP-8 cannot freeze with prospective tests")
    if registry.get("freeze_scope") != EXPECTED_FREEZE_SCOPE:
        raise ValueError("WP-8 prerequisite freeze scope changed")
    if registry.get("architecture_record") != EXPECTED_ARCHITECTURE_RECORD:
        raise ValueError("WP-8 architecture-record path changed after freeze")
    if registry.get("selected_ad5_strategy") != EXPECTED_SELECTED_STRATEGY:
        raise ValueError("WP-8 AD-5 strategy changed after freeze")
    if (
        registry.get("transient_scheme_prerequisite")
        != EXPECTED_TRANSIENT_SCHEME_PREREQUISITE
    ):
        raise ValueError(
            "WP-8 transient-scheme prerequisite changed after freeze"
        )

    coverage = registry.get("current_energy_account_coverage")
    if (
        not isinstance(coverage, dict)
        or set(coverage)
        != {
            "implemented_low_level_channels",
            "not_yet_complete_channels",
            "complete_balance_residual_available",
        }
        or coverage.get("implemented_low_level_channels")
        != EXPECTED_IMPLEMENTED_ENERGY_CHANNELS
        or coverage.get("not_yet_complete_channels") != EXPECTED_MISSING_ENERGY_CHANNELS
        or coverage.get("complete_balance_residual_available") is not False
    ):
        raise ValueError("WP-8 energy-account coverage changed after freeze")

    threshold_basis = registry.get("numeric_threshold_basis")
    if (
        not isinstance(threshold_basis, dict)
        or set(threshold_basis) != EXPECTED_THRESHOLD_BASIS_KEYS
        or any(
            not isinstance(value, str) or not value.strip()
            for value in threshold_basis.values()
        )
    ):
        raise ValueError("WP-8 numeric threshold basis is incomplete")

    groups = registry.get("groups")
    if not isinstance(groups, list):
        raise ValueError("WP-8 execution groups are missing")
    actual_groups: dict[str, tuple[str, int, int, list[str]]] = {}
    all_tests: set[str] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("WP-8 execution group must be an object")
        group_id = group.get("id")
        tests = group.get("tests")
        if not isinstance(group_id, str) or not isinstance(tests, list):
            raise ValueError("WP-8 execution group id or tests are invalid")
        if group_id in actual_groups:
            raise ValueError(f"duplicate WP-8 execution group: {group_id}")
        actual_groups[group_id] = (
            group.get("binary"),
            group.get("mpi_ranks"),
            group.get("gtest_output_copies"),
            tests,
        )
        for test in tests:
            if not isinstance(test, str) or not re.fullmatch(
                r"[A-Za-z0-9_]+\.[A-Za-z0-9_]+", test
            ):
                raise ValueError(f"invalid WP-8 test name in {group_id}")
            if test in all_tests:
                raise ValueError(f"duplicate WP-8 test across groups: {test}")
            all_tests.add(test)
        if group.get("recorded_properties", []) != []:
            raise ValueError("WP-8 distributed recorded-property gates are not frozen")
    if actual_groups != EXPECTED_GROUP_TESTS:
        raise ValueError("WP-8 execution groups changed after freeze")
    _validate_source_definitions(registry)

    quantitative = registry.get("quantitative_evidence")
    if not isinstance(quantitative, list):
        raise ValueError("WP-8 quantitative evidence list is missing")
    actual_quantitative: dict[tuple[str, str], tuple[str, str, int | float]] = {}
    for evidence in quantitative:
        if not isinstance(evidence, dict) or set(evidence) != {
            "test",
            "property",
            "type",
            "relation",
            "threshold",
        }:
            raise ValueError("invalid WP-8 quantitative evidence entry")
        key = (evidence.get("test"), evidence.get("property"))
        if key in actual_quantitative:
            raise ValueError(f"duplicate WP-8 quantitative evidence: {key}")
        actual_quantitative[key] = (
            evidence.get("type"),
            evidence.get("relation"),
            evidence.get("threshold"),
        )
    if actual_quantitative != EXPECTED_QUANTITATIVE_EVIDENCE:
        raise ValueError("WP-8 quantitative gates changed after freeze")

    _validate_unqualified_exits(
        registry.get("unqualified_required_method_exits"),
        EXPECTED_METHOD_EXITS,
        "required method exits",
    )
    _validate_unqualified_exits(
        registry.get("unqualified_required_simulations"),
        EXPECTED_SIMULATION_EXITS,
        "required simulation exits",
    )
    claims = registry.get("closure_contract")
    if (
        not isinstance(claims, list)
        or not claims
        or any(
            not isinstance(claim, dict)
            or set(claim) != {"claim", "evidence"}
            or not isinstance(claim.get("claim"), str)
            or not claim["claim"].startswith("prerequisite_")
            for claim in claims
        )
    ):
        raise ValueError("WP-8 evidence contracts must be prerequisite-only")
    if registry.get("closure_request_policy") != EXPECTED_CLOSURE_REQUEST_POLICY:
        raise ValueError("WP-8 closure-request policy changed after freeze")
    if registry.get("qualification_disposition") != EXPECTED_DISPOSITION:
        raise ValueError("WP-8 nonclosure disposition changed after freeze")
    if registry.get("qualification_scope") != EXPECTED_SCOPE:
        raise ValueError("WP-8 qualification scope changed after freeze")
    validate_wp8_production_source_contract()
    return registry


strict_runner.SCRIPT_PATH = SCRIPT_PATH
strict_runner.DEFAULT_REGISTRY = DEFAULT_REGISTRY
strict_runner.EXPECTED_MATRIX_ID = "free_surface_wp8_energy_prerequisite_v3"
strict_runner.EXPECTED_MATRIX_STATUS = "FROZEN_BEFORE_EXECUTION"
strict_runner.EXPECTED_WORK_PACKAGE = "WP-8"
strict_runner.__doc__ = __doc__

if not hasattr(strict_runner, "_wp8_base_load_registry"):
    strict_runner._wp8_base_load_registry = strict_runner.load_registry
    strict_runner._wp8_base_write_json = strict_runner.write_json
    strict_runner._wp8_base_write_text = strict_runner.write_text
_shared_load_registry = strict_runner._wp8_base_load_registry
_shared_write_json = strict_runner._wp8_base_write_json
_shared_write_text = strict_runner._wp8_base_write_text


def load_registry(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if strict_runner.sha256_file(resolved) != EXPECTED_REGISTRY_SHA256:
        raise ValueError("WP-8 frozen registry bytes changed")
    return validate_wp8_contract(_shared_load_registry(resolved))


def write_json(path: Path, value: Any) -> None:
    if strict_runner.sha256_file(SHARED_RUNNER_PATH) != SHARED_RUNNER_SHA256:
        raise RuntimeError("shared qualification runner changed during execution")
    if isinstance(value, dict) and path.name in {
        "build_preflight.json",
        "manifest.json",
        "summary.json",
        "final_provenance.json",
    }:
        value = copy.deepcopy(value)
        value["shared_runner_dependency"] = {
            "path": str(SHARED_RUNNER_PATH),
            "sha256": SHARED_RUNNER_SHA256,
        }
        value["qualification_scope"] = EXPECTED_SCOPE
        value["selected_ad5_strategy"] = EXPECTED_SELECTED_STRATEGY
        value["transient_scheme_prerequisite"] = (
            EXPECTED_TRANSIENT_SCHEME_PREREQUISITE
        )
        value["matrix_sha256"] = EXPECTED_REGISTRY_SHA256
        value["qualification_disposition"] = EXPECTED_DISPOSITION
        value["requested_claim"] = "low_level_prerequisite"
        value["unqualified_method_exit_count"] = len(EXPECTED_METHOD_EXITS)
        value["unqualified_simulation_exit_count"] = len(EXPECTED_SIMULATION_EXITS)
    _shared_write_json(path, value)


def write_text(path: Path, value: str) -> None:
    if path.name == "record.md":
        value = value.replace(
            "# WP-2 authoritative-geometry qualification record",
            "# WP-8 geometry-coupling and energy prerequisite qualification record",
            1,
        )
        value += (
            "\n## Scope boundary\n\n"
            + EXPECTED_SCOPE
            + "\n\n"
            + "The frozen registry records "
            + str(len(EXPECTED_METHOD_EXITS))
            + " unresolved method exits and "
            + str(len(EXPECTED_SIMULATION_EXITS))
            + " unresolved simulation exits.\n"
        )
    _shared_write_text(path, value)


strict_runner.load_registry = load_registry
strict_runner.write_json = write_json
strict_runner.write_text = write_text


def requested_claim(
    arguments: list[str],
) -> tuple[str, bool, bool, list[str]]:
    if "-h" in arguments or "--help" in arguments:
        print(
            "WP-8 wrapper options:\n"
            "  --requested-claim low_level_prerequisite\n"
            "      Select the only claim this low-level matrix may establish.\n"
            "      Every closure claim and complete_energy_law are rejected.\n"
            "  --validate-only\n"
            "      Validate the frozen schema and claim boundary without builds.\n"
            "  --list-only --geometry-binary PATH --systems-binary PATH\n"
            "      --application-binary PATH --application-mpi-binary PATH\n"
            "      Check frozen test names without executing tests or writing "
            "artifacts.\n"
        )
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--requested-claim",
        default=EXPECTED_CLOSURE_REQUEST_POLICY["accepted_claim"],
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--list-only", action="store_true")
    parsed, remaining = parser.parse_known_args(arguments)
    if parsed.validate_only and parsed.list_only:
        raise ValueError("--validate-only and --list-only are mutually exclusive")
    claim = parsed.requested_claim
    allowed = EXPECTED_CLOSURE_REQUEST_POLICY["accepted_claim"]
    rejected = set(EXPECTED_CLOSURE_REQUEST_POLICY["rejected_claims"])
    rejected_suffix = EXPECTED_CLOSURE_REQUEST_POLICY["reject_any_claim_suffix"]
    if claim in rejected or claim.endswith(rejected_suffix):
        raise ValueError(
            f"requested claim {claim!r} is outside this matrix: "
            f"{EXPECTED_CLOSURE_REQUEST_POLICY['diagnostic']}"
        )
    if claim != allowed:
        raise ValueError(
            f"unsupported WP-8 requested claim {claim!r}; expected {allowed!r}"
        )
    return claim, parsed.validate_only, parsed.list_only, remaining


def validation_summary(registry: dict[str, Any], claim: str) -> dict[str, Any]:
    return {
        "matrix_id": registry["matrix_id"],
        "matrix_sha256": EXPECTED_REGISTRY_SHA256,
        "status": registry["status"],
        "requested_claim": claim,
        "prospective_test_count": len(registry["prospective_tests"]),
        "group_count": len(registry["groups"]),
        "test_count": sum(len(group["tests"]) for group in registry["groups"]),
        "serial_quantitative_gate_count": len(registry["quantitative_evidence"]),
        "unqualified_method_exit_count": len(
            registry["unqualified_required_method_exits"]
        ),
        "unqualified_simulation_exit_count": len(
            registry["unqualified_required_simulations"]
        ),
        "production_source_contract": (
            validate_wp8_production_source_contract()
        ),
        **registry["qualification_disposition"],
        "outcome": "PASS_PREREQUISITE_NONCLOSURE",
    }


def tests_for_binary(registry: dict[str, Any], binary_key: str) -> list[str]:
    return [
        test
        for group in registry["groups"]
        if group["binary"] == binary_key
        for test in group["tests"]
    ]


def parse_list_binary_arguments(
    arguments: list[str],
) -> dict[str, Path]:
    parser = argparse.ArgumentParser(prog=f"{SCRIPT_PATH.name} --list-only")
    parser.add_argument("--geometry-binary", type=Path, required=True)
    parser.add_argument("--systems-binary", type=Path, required=True)
    parser.add_argument("--application-binary", type=Path, required=True)
    parser.add_argument("--application-mpi-binary", type=Path, required=True)
    parsed = parser.parse_args(arguments)
    return {
        "geometry": parsed.geometry_binary.resolve(),
        "systems": parsed.systems_binary.resolve(),
        "application": parsed.application_binary.resolve(),
        "application_mpi": parsed.application_mpi_binary.resolve(),
    }


def require_executable(path: Path) -> None:
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"test binary is not executable: {path}")


def run_list_only(claim: str, remaining: list[str]) -> int:
    binaries = parse_list_binary_arguments(remaining)
    for binary in binaries.values():
        require_executable(binary)
    registry = load_registry(DEFAULT_REGISTRY)
    missing_by_binary: dict[str, list[str]] = {}
    listed_counts: dict[str, int] = {}
    binary_hashes: dict[str, str] = {}
    for key, binary in binaries.items():
        expected = set(tests_for_binary(registry, key))
        listed = strict_runner.listed_gtests(binary)
        missing_by_binary[key] = sorted(expected - listed)
        listed_counts[key] = len(expected & listed)
        binary_hashes[key] = strict_runner.sha256_file(binary)
    missing = any(missing_by_binary.values())
    print(
        json.dumps(
            {
                **validation_summary(registry, claim),
                "binary_sha256": binary_hashes,
                "listed_expected_test_count": listed_counts,
                "missing_tests": missing_by_binary,
                "tests_executed": 0,
                "artifacts_written": 0,
                "outcome": ("FAIL" if missing else "PASS_PREREQUISITE_NONCLOSURE"),
            },
            sort_keys=True,
        )
    )
    return 2 if missing else 0


def main(arguments: list[str] | None = None) -> int:
    provided = sys.argv[1:] if arguments is None else arguments
    claim, validate_only, list_only, remaining = requested_claim(provided)
    if validate_only:
        if remaining:
            raise ValueError("--validate-only does not accept execution arguments")
        registry = load_registry(DEFAULT_REGISTRY)
        print(json.dumps(validation_summary(registry, claim), sort_keys=True))
        return 0
    if list_only:
        return run_list_only(claim, remaining)
    sys.argv = [sys.argv[0], *remaining]
    return strict_runner.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        print(f"error: {error}", file=strict_runner.sys.stderr)
        raise SystemExit(2)
