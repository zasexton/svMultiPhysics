import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = (
    ROOT
    / "tests"
    / "cases"
    / "fluid"
    / "run_free_surface_wp10_capability_boundary_qualification.py"
)
MATRIX_PATH = RUNNER_PATH.with_name("free_surface_wp10_capability_boundary_matrix.json")


def load_runner():
    specification = importlib.util.spec_from_file_location(
        "free_surface_wp10_capability_boundary_runner",
        RUNNER_PATH,
    )
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def canonical_matrix():
    return json.loads(MATRIX_PATH.read_text(encoding="utf-8"))


def validate_mutated_matrix(runner, tmp_path, mutation):
    document = copy.deepcopy(canonical_matrix())
    mutation(document)
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    canonical = runner.DEFAULT_MATRIX
    try:
        runner.DEFAULT_MATRIX = path
        return runner.validate_matrix(path)
    finally:
        runner.DEFAULT_MATRIX = canonical


def test_canonical_boundary_is_strict_and_explicitly_open(tmp_path):
    runner = load_runner()
    matrix = runner.validate_matrix(MATRIX_PATH)
    guard = runner.validate_scope_guard_contract(matrix, ROOT)

    assert matrix["status"] == "FROZEN_CAPABILITY_BOUNDARY"
    assert matrix["matrix_id"] == "free_surface_wp10_capability_boundary_v5"
    assert matrix["schema_version"] == 3
    assert (
        matrix["current_capability_boundary"]
        ["capability_boundary_schema_version"]
        == 5
    )
    assert (
        matrix["current_capability_boundary"]
        ["incompressible_two_fluid_implemented"]
        is True
    )
    assert (
        matrix["current_capability_boundary"]
        ["incompressible_two_fluid_qualified"]
        is False
    )
    assert matrix["current_capability_boundary"]["wp10_closure_claimed"] is False
    assert matrix["current_capability_boundary"]["q7_closure_claimed"] is False
    momentum_check = next(
        check
        for check in matrix["source_checks"]
        if check["id"] == "explicit_one_phase_momentum_artifact"
    )
    # The fitted contact-capability block of the artifact was retired with
    # the CurvatureTraction route (decision D47 Q2); the artifact keeps its
    # qualification label.
    assert momentum_check["path"] == (
        "Code/Source/solver/Physics/Options/NavierStokesOptionSchema.cpp"
    )
    for fragment in (
        "supported_configuration_envelope",
        '",\\"physical_model\\":"',
        '"one_phase_liquid_sharp_interface"',
    ):
        assert fragment in momentum_check["required_fragments"]
    application_preflight = next(
        check
        for check in matrix["source_checks"]
        if check["id"] == "application_fitted_capability_preflight"
    )
    assert application_preflight["path"] == (
        "Code/Source/solver/Application/Core/SimulationBuilder.cpp"
    )
    assert "preflightFittedSurfaceContactCapability(" in (
        application_preflight["required_fragments"]
    )
    application_group = next(
        group
        for group in matrix["groups"]
        if group["id"] == "application_physical_model_boundary_serial"
    )
    assert (
        "OpenVesselExamples."
        "SimulationBuilderPreflightsFittedCapabilityBeforeWetExtensionMutation"
    ) in application_group["tests"]
    two_fluid_module = next(
        check
        for check in matrix["source_checks"]
        if check["id"] == "incompressible_two_fluid_module"
    )
    for fragment in (
        'out << "{\\"artifact_schema_version\\":3"',
        "incompressible_two_phase_sharp_interface_initial_envelope",
        "complementary_weighted_every_node",
        "phasewise_fail_closed_no_hidden_velocity_update",
        "shared_coupled_nonlinear_linear_report",
        "generic_fallback_allowed",
    ):
        assert fragment in two_fluid_module["required_fragments"]
    # The two-fluid checks follow the code they guard: the accepted-stage
    # records are FE's two-sided stage groups, their shared-solve reason and
    # record layout the formulation's texts, their fixed solve words its
    # record layout, and the solver block names the two-fluid field
    # registration, where each field names the block it heads.
    checks = {check["id"]: check for check in matrix["source_checks"]}
    assert checks["two_fluid_accepted_stage_telemetry"]["path"] == (
        "Code/Source/solver/FE/LevelSet/AcceptedInterfaceRecords.cpp"
    )
    assert checks["two_fluid_accepted_stage_telemetry_texts"]["path"] == (
        "Code/Source/solver/Physics/Formulations/NavierStokes/"
        "IncompressibleNavierStokesVMSModule.h"
    )
    assert "twoSidedStageHistory(system).declare(" in (
        checks["incompressible_two_fluid_module_stages"]["required_fragments"]
    )
    assert checks["two_fluid_accepted_stage_telemetry_record_layout"][
        "path"
    ] == (
        "Code/Source/solver/Physics/Formulations/NavierStokes/"
        "IncompressibleNavierStokesVMSModule.h"
    )
    assert checks["two_fluid_application_builder_block_names"]["path"] == (
        "Code/Source/solver/Physics/Options/NavierStokesRegistration.cpp"
    )
    # The six-field layout contract is the module's unknown-field order,
    # checked by the FE predicates the builder calls.
    for fragment in ("unknownFieldOrderHolds(", "layout.isSaddlePartition("):
        assert fragment in (
            checks["two_fluid_application_builder"]["required_fragments"]
        )
    assert checks["two_fluid_application_builder_field_order"]["path"] == (
        "Code/Source/solver/Physics/Formulations/NavierStokes/"
        "IncompressibleNavierStokesVMSModule.h"
    )
    # The group freezes the shared-boundary test under the name it took when
    # shared nonhomogeneous velocity data on an exterior marker became
    # supported (registered once, installed on both phase restrictions); the
    # earlier rejection name no longer exists in the binary.
    two_fluid_application_group = next(
        group
        for group in matrix["groups"]
        if group["id"] == "incompressible_two_fluid_application_serial"
    )
    assert two_fluid_application_group["binary_argument"] == (
        "application_binary"
    )
    assert len(two_fluid_application_group["tests"]) == 19
    assert (
        "OpenVesselExamples."
        "MaterialInterfaceDependencyRegistersSharedNonhomogeneousVelocityBoundary"
    ) in two_fluid_application_group["tests"]
    assert (
        "OpenVesselExamples."
        "MaterialInterfaceDependencyPreflightRejects"
        "NonhomogeneousVelocityBoundaryBeforeMutation"
    ) not in two_fluid_application_group["tests"]
    fe_group = next(
        group
        for group in matrix["groups"]
        if group["id"] == "two_fluid_material_interface_transport_serial"
    )
    assert fe_group["binary_argument"] == "fe_binary"
    assert (
        "MaterialInterfaceTransportVelocity."
        "SelectsSharpBulkValuesAndTheComplementaryTrace"
    ) in fe_group["tests"]
    assert (
        "LevelSetTransport."
        "MaterialInterfacePhasePairFailsBeforeConservativeFieldMutation"
    ) in fe_group["tests"]
    staged = matrix["staged_wp10_capabilities"]
    assert all(
        entry["status"] == "STAGED_UNQUALIFIED"
        for entry in staged
    )
    assert all(
        entry["status"] == "BLOCKED_BY_MISSING_QUALIFICATION"
        for entry in matrix["blocked_wp10_qualification_exits"]
    )
    assert matrix["deferred_gas_requirements"] == [
        {
            "id": "gas_dynamics_and_thermodynamic_closure",
            "status": "NOT_IMPLEMENTED_OUTSIDE_INCOMPRESSIBLE_WP10",
        }
    ]
    assert guard["diagnostic"] == ("unsupported_two_phase_or_jump_free_surface_scope")
    assert guard["accepted_case_count"] == 3
    assert guard["rejected_case_count"] == 21
    assert guard["invalid_case_count"] == 2
    assert guard["outcome"] == "PASS"

    with pytest.raises(ValueError, match="scope guard contract changed"):
        validate_mutated_matrix(
            runner,
            tmp_path,
            lambda document: document["scope_guard_contract"].__setitem__(
                "diagnostic", "weakened_scope_diagnostic"
            ),
        )
    with pytest.raises(ValueError, match="top-level contract changed"):
        validate_mutated_matrix(
            runner,
            tmp_path,
            lambda document: document.__setitem__("wp10_closed", True),
        )
    with pytest.raises(ValueError, match="current capability boundary changed"):
        validate_mutated_matrix(
            runner,
            tmp_path,
            lambda document: document["current_capability_boundary"].__setitem__(
                "artifact_schema_version", 2
            ),
        )
    with pytest.raises(ValueError, match="source checks changed after freeze"):
        validate_mutated_matrix(
            runner,
            tmp_path,
            lambda document: next(
                check
                for check in document["source_checks"]
                if check["id"] == "explicit_one_phase_momentum_artifact"
            )["required_fragments"].remove(
                "supported_configuration_envelope"
            ),
        )

    duplicate_path = tmp_path / "duplicate.json"
    duplicate_path.write_text(
        MATRIX_PATH.read_text(encoding="utf-8").replace(
            '  "qualification_scope": ',
            '  "qualification_scope": "premature",\n'
            '  "qualification_scope": ',
            1,
        ),
        encoding="utf-8",
    )
    canonical = runner.DEFAULT_MATRIX
    try:
        runner.DEFAULT_MATRIX = duplicate_path
        with pytest.raises(
            ValueError,
            match="duplicate JSON key: qualification_scope",
        ):
            runner.validate_matrix(duplicate_path)
    finally:
        runner.DEFAULT_MATRIX = canonical

    with pytest.raises(ValueError, match="test groups changed after freeze"):
        validate_mutated_matrix(
            runner,
            tmp_path,
            lambda document: document["groups"][0]["execution"].__setitem__(
                "wall_time_seconds", 301
            ),
        )
    with pytest.raises(ValueError, match="invalid test-group contract"):
        validate_mutated_matrix(
            runner,
            tmp_path,
            lambda document: document["groups"][0]["execution"].__setitem__(
                "wall_time_seconds", True
            ),
        )


@pytest.mark.parametrize(
    "claim",
    [
        "fsr08_closure",
        "wp10_closure",
        "q7_closure",
        "incompressible_two_fluid_qualification",
        "gas_sensitive_qualification",
    ],
)
def test_every_unsupported_closure_claim_is_rejected(claim):
    runner = load_runner()
    matrix = runner.validate_matrix(MATRIX_PATH)

    with pytest.raises(ValueError, match="outside this matrix"):
        runner.validate_requested_claim(matrix, claim)


def test_unknown_claim_is_rejected():
    runner = load_runner()
    matrix = runner.validate_matrix(MATRIX_PATH)

    with pytest.raises(ValueError, match="unsupported requested claim"):
        runner.validate_requested_claim(matrix, "unregistered_claim")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda matrix: matrix["current_capability_boundary"].__setitem__(
                "incompressible_two_fluid_implemented", False
            ),
            "current capability boundary changed",
        ),
        (
            lambda matrix: matrix["staged_wp10_capabilities"][0].__setitem__(
                "status", "QUALIFIED"
            ),
            "invalid staged WP-10 capabilities entry",
        ),
        (
            lambda matrix: matrix["blocked_wp10_qualification_exits"].pop(),
            "blocked WP-10 exits changed",
        ),
        (
            lambda matrix: matrix["blocked_q7_progression"][0].__setitem__(
                "status", "PASS"
            ),
            "blocked Q7 progression changed",
        ),
        (
            lambda matrix: matrix["closure_request_policy"].__setitem__(
                "accepted_claim", "wp10_closure"
            ),
            "closure request policy changed",
        ),
    ],
)
def test_matrix_rejects_premature_scope_promotion(tmp_path, mutation, message):
    runner = load_runner()

    with pytest.raises(ValueError, match=message):
        validate_mutated_matrix(runner, tmp_path, mutation)


def test_source_boundary_rejects_repository_escape(tmp_path):
    runner = load_runner()
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / ".git").mkdir()
    outside = tmp_path / "outside.cpp"
    outside.write_text("required", encoding="utf-8")
    matrix = {
        "source_checks": [
            {
                "id": "escape",
                "path": "../outside.cpp",
                "required_fragments": ["required"],
                "forbidden_fragments": [],
            }
        ]
    }

    with pytest.raises(ValueError, match="repository relative"):
        runner.validate_source_boundary(matrix, source_root)


def test_source_boundary_rejects_symlink_escape(tmp_path):
    runner = load_runner()
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / ".git").mkdir()
    outside = tmp_path / "outside.cpp"
    outside.write_text("required", encoding="utf-8")
    (source_root / "linked.cpp").symlink_to(outside)
    matrix = {
        "source_checks": [
            {
                "id": "linked_escape",
                "path": "linked.cpp",
                "required_fragments": ["required"],
                "forbidden_fragments": [],
            }
        ]
    }

    with pytest.raises(ValueError, match="source-check path is missing"):
        runner.validate_source_boundary(matrix, source_root)

    real_guard = source_root / "real_guard.py"
    real_guard.write_text("guard = True\n", encoding="utf-8")
    linked_guard = source_root / "linked_guard.py"
    linked_guard.symlink_to(real_guard.name)
    guard_matrix = {
        "scope_guard_contract": {
            "path": linked_guard.name,
        }
    }
    with pytest.raises(ValueError, match="symbolic-link component"):
        runner.validate_scope_guard_contract(guard_matrix, source_root)


def test_cli_rejects_closure_before_binary_or_output_validation(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER_PATH),
            "--requested-claim",
            "wp10_closure",
            "--physics-binary",
            str(tmp_path / "missing-physics"),
            "--fe-binary",
            str(tmp_path / "missing-fe"),
            "--application-binary",
            str(tmp_path / "missing-application"),
            "--output",
            str(tmp_path / "must-not-exist"),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "outside this matrix" in result.stderr
    assert not (tmp_path / "must-not-exist").exists()


def test_validate_only_reports_boundary_without_claiming_closure():
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--validate-only"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    summary = json.loads(result.stdout)

    assert summary["outcome"] == "PASS"
    assert summary["requested_claim"] == "staged_two_fluid_capability_boundary"
    assert summary["source_check_count"] == 24
    assert summary["group_count"] == 5
    assert summary["test_count"] == 38
    assert summary["staged_wp10_capability_count"] == 8
    assert summary["deferred_gas_requirement_count"] == 1
    assert summary["blocked_wp10_exit_count"] == 8
    assert summary["blocked_q7_exit_count"] == 8
    assert summary["scope_guard_accepted_case_count"] == 3
    assert summary["scope_guard_rejected_case_count"] == 21
    assert summary["scope_guard_invalid_case_count"] == 2
    assert summary["wp10_closed"] is False
    assert summary["q7_closed"] is False
