"""Tests of the 2D Ren-E benchmark generator and verifier (no solver runs)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "tests/cases/fluid/free_surface_benchmarks/ren_e_2d"
# The Python mirror of the free-surface method profiles (decision D47, P4).
_profiles_spec = importlib.util.spec_from_file_location(
    "free_surface_profile_decks", ROOT / "tests/cases/fluid" / "free_surface_profile_decks.py")
profiles = importlib.util.module_from_spec(_profiles_spec)
sys.modules[_profiles_spec.name] = profiles
_profiles_spec.loader.exec_module(profiles)


def deck_keys(text):
    """The free-surface and level-set keys a deck resolves to (its profile's
    values for the keys it does not state)."""
    return profiles.effective_deck_keys(text)


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"ren_e_2d_{name}", BENCHMARK / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def free_surface(root: ET.Element) -> ET.Element:
    for bc in root.iter("Add_BC"):
        if bc.attrib.get("name") == "free_surface":
            return bc
    raise AssertionError("no free-surface condition")


@pytest.mark.parametrize("level", [8, 16, 32])
def test_slip_ratio_and_schedule(level: int):
    generate = load("generate_case")
    h = generate.RADIUS / level
    assert math.isclose(generate.SLIP_LENGTH / h, {8: 2.0, 16: 4.0, 32: 8.0}[level])
    for divisor, (steps, cadence) in {1: (200, 10), 2: (400, 20), 4: (800, 40)}.items():
        schedule = generate.schedule(divisor)
        assert schedule["steps"] == steps
        assert schedule["output_cadence"] == cadence
        assert math.isclose(schedule["dt"] * steps, generate.END_TIME)
    # dt0 is stable at the finest mesh (capillary limit with the sessile safety factor).
    finest_h = generate.RADIUS / max(generate.LEVELS)
    limit = (1.0 / math.sqrt(2.0)) * math.sqrt(finest_h ** 3 / (2.0 * math.pi))
    assert generate.DT0 < limit


def test_predicted_speed_sign_convention():
    generate = load("generate_case")
    assert generate.predicted_speed(generate.CASES["advancing"]) > 0.0
    assert generate.predicted_speed(generate.CASES["receding"]) < 0.0
    assert generate.predicted_speed(generate.EQUILIBRIUM_ANGLE_DEG) == pytest.approx(0.0, abs=1e-15)


def test_generated_deck_is_the_sessile_deck_with_dynamic_ren_e(tmp_path: Path):
    generate = load("generate_case")
    case = generate.generate(16, "advancing", 2, tmp_path / "run")
    root = ET.parse(tmp_path / "run" / "solver.xml").getroot()
    general = root.find("GeneralSimulationParameters")
    assert general.findtext("Number_of_time_steps") == "400"
    assert float(general.findtext("Time_step_size")) == pytest.approx(generate.DT0 / 2)
    assert general.findtext("Increment_in_saving_VTK_files") == "20"
    strong_text = (tmp_path / "run" / "solver.xml").read_text()
    resolved_bc, level_set = deck_keys(strong_text)
    assert level_set["Advection_velocity_extension_method"] == "pde_harmonic"
    assert level_set["Enable_kinematic_reconciliation"] == "true"
    assert level_set["Enable_sign_definite_patch_bounds"] == "true"
    bc = free_surface(root)
    assert bc.findtext("Free_surface_profile") == "Wetting@1"
    assert bc.findtext("Contact_line_model") == "DynamicRenE"
    assert float(bc.findtext("Contact_line_mobility")) == generate.MOBILITY
    assert float(bc.findtext("Wall_slip_length")) == generate.SLIP_LENGTH
    assert bc.findtext("Wall_slip_model") == "Navier"
    assert resolved_bc["Small_cut_aggregation"] == "true"
    assert float(bc.findtext("Contact_angle_degrees")) == generate.EQUILIBRIUM_ANGLE_DEG
    # Decision D39: the law is imposed exactly by default (the Wetting profile
    # states it for DynamicRenE); Weak states the earlier law, and neither
    # carries the sessile redistancing.
    assert resolved_bc["Contact_line_law_enforcement"] == "Strong"
    assert bc.find("Contact_line_law_enforcement") is None
    assert level_set["Enable_interface_preserving_redistancing"] == "false"
    generate.generate(16, "advancing", 2, tmp_path / "weak", law_enforcement="Weak")
    weak_text = (tmp_path / "weak" / "solver.xml").read_text()
    assert deck_keys(weak_text)[0]["Contact_line_law_enforcement"] == "Weak"
    assert weak_text.replace(
        "\n      <Contact_line_law_enforcement>Weak</Contact_line_law_enforcement>", "") == strong_text
    walls = {b.attrib["name"]: b for b in root.iter("Add_BC") if b.attrib.get("name", "").startswith("wall_")}
    assert walls["wall_bottom"].findtext("Effective_direction") == "0 1"
    # The sessile deck's linear solver (OD-P7-1 (a)): FSILS GMRES with
    # row-column scaling and the aggregation multigrid right preconditioner.
    assert [(ls.get("type"), ls.find("Linear_algebra").get("type"),
             ls.findtext("Linear_algebra/Preconditioner").strip(),
             ls.findtext("Right_preconditioner").strip())
            for ls in root.findall("Add_equation/LS")] == [("GMRES", "fsils", "rcs", "amg")] * 2
    # Equal-area initial caps for the two cases.
    other = generate.generate(16, "receding", 1, tmp_path / "run2")
    assert case["initial_cap"]["area"] == pytest.approx(other["initial_cap"]["area"], rel=1e-13)
    assert case["initial_contact_vertex_gap_over_h"] > 1.0e-3
    assert case["initial_predicted_contact_line_speed"] > 0.0
    assert other["initial_predicted_contact_line_speed"] < 0.0


def test_measure_state_recovers_cap_angles_and_wall_speed(tmp_path: Path):
    generate = load("generate_case")
    verify = load("verify")
    case = generate.generate(32, "advancing", 1, tmp_path / "run")
    grid = pv.read(tmp_path / "run" / "mesh" / "mesh-complete.mesh.vtu")
    points = np.asarray(grid.points)
    # Outward-spreading wall velocity u_x = x (outward speed |x| at the roots).
    velocity = np.zeros((points.shape[0], 3))
    velocity[:, 0] = points[:, 0]
    grid.point_data["Velocity"] = velocity
    state = verify.measure_state(grid, case)
    left, right = state["contacts"]
    assert left["side"] == "left" and right["side"] == "right"
    # The sampled circle's wall chords give the initial angle to within the P1 chord error.
    for contact in (left, right):
        assert contact["dynamic_angle_degrees"] == pytest.approx(case["initial_angle_degrees"], abs=2.0)
        assert contact["wall_fluid_speed"] == pytest.approx(abs(contact["x"]), rel=1e-12)
        assert contact["predicted_speed"] > 0.0
    assert state["liquid_area"] == pytest.approx(case["initial_cap"]["area"], rel=5e-3)


def strip_snapshot(wall_phi, top_phi, mirror=False):
    """A one-cell-high triangulated strip with one interior fan per wall vertex."""
    n = len(wall_phi)
    points = np.array([(x, y, 0.) for y in (0., 1.) for x in range(n)], dtype=float)
    if mirror:
        points[:, 0] *= -1
    cells = np.array([tri for i in range(n - 1)
                      for tri in ((i, i + 1, i + n + 1), (i, i + n + 1, i + n))])
    velocity = np.zeros_like(points)
    velocity[:, 0] = points[:, 0]
    return {"points": points, "cells": cells, "phi": np.r_[wall_phi, top_phi], "Velocity": velocity}


@pytest.mark.parametrize("mirror,theta_e", [(False, 60.), (True, 120.)])
def test_vertex_contact_uses_the_actual_interior_segment(mirror, theta_e):
    verify = load("verify")
    # At x=3 both incident wall triangles are sign definite apart from the
    # shared zero. The contour in the interior triangle ends at (3.1, 1).
    state = strip_snapshot([1, -1, -1, 0, 1], [1, -1, -1.2, -.2, 1.8], mirror)
    case = {"contact_wall_y": 0., "h": 1., "surface_tension": 1., "mobility": 1.,
            "equilibrium_angle_degrees": theta_e}
    contact = verify.measure_state(state, case)["contacts"][0 if mirror else 1]
    cosine = -0.1 / math.hypot(0.1, 1.)
    assert contact["x"] == pytest.approx(-3. if mirror else 3.)
    assert contact["dynamic_angle_degrees"] == pytest.approx(math.degrees(math.acos(cosine)))
    assert contact["predicted_speed"] == pytest.approx(math.cos(math.radians(theta_e)) - cosine)
    assert contact["wall_fluid_speed"] == pytest.approx(3.)


def test_strict_crossing_next_to_a_vertex_keeps_its_cut_cell_angle():
    verify = load("verify")
    # Both segment endpoints round to x=3, but the P1 contour in its
    # nonzero-measure wall triangle has normal proportional to (1, 0.8).
    state = strip_snapshot([1, -1, -1, -1e-20, 1], [1, -1, -1.2, -.2, 1.8])
    case = {"contact_wall_y": 0., "h": 1., "surface_tension": 1., "mobility": 1.,
            "equilibrium_angle_degrees": 60.}
    right = verify.measure_state(state, case)["contacts"][1]
    assert right["dynamic_angle_degrees"] == pytest.approx(math.degrees(math.acos(0.8 / math.hypot(1., 0.8))))


@pytest.mark.parametrize("prefix", [[1, 0, 1], [1, 0, 0, 1], [0, 1]])
def test_ignores_wall_tangency_zero_interval_and_endpoint(prefix):
    verify = load("verify")
    # The right root follows a radial edge shared by two triangles.
    wall = np.array(prefix + [1, -1, -1, 0, 1], dtype=float)
    top = wall - .2
    top[-2] = 0.
    case = {"contact_wall_y": 0., "h": 1., "surface_tension": 1., "mobility": 1.,
            "equilibrium_angle_degrees": 90.}
    contacts = verify.measure_state(strip_snapshot(wall, top), case)["contacts"]
    assert [p["x"] for p in contacts] == pytest.approx([len(prefix) + .5, len(prefix) + 3])
    assert contacts[1]["dynamic_angle_degrees"] == pytest.approx(90.)


def test_rejects_multiple_contour_branches_at_one_contact():
    verify = load("verify")
    state = strip_snapshot([1, -1, -1, 0, 1], [1, -1, -1, 1, -1])
    case = {"contact_wall_y": 0., "h": 1., "surface_tension": 1., "mobility": 1.,
            "equilibrium_angle_degrees": 60.}
    with pytest.raises(ValueError, match="unique interface segment"):
        verify.measure_state(state, case)


def test_liquid_area_is_exact_for_linear_phi():
    verify = load("verify")
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    cells = np.array([[0, 1, 2], [0, 2, 3]])
    phi = points[:, 0] + 0.5 * points[:, 1] - 0.6     # liquid where x + y/2 < 0.6
    # Exact area of {x + y/2 < 0.6} in the unit square: integral of clip(0.6 - y/2, 0, 1) dy.
    assert verify.liquid_area(points, cells, phi) == pytest.approx(0.6 - 0.25, rel=1e-14)


def test_gate_logic():
    verify = load("verify")
    tolerances = json.loads((BENCHMARK / "tolerances.json").read_text())

    def run(case, level, divisor, fluid, geometric, displacement, drift=1e-6, signs=True):
        return {"case": case, "level": level, "dt_divisor": divisor, "complete": True,
                "signs_agree": signs, "max_area_drift": drift,
                "rms_fluid_speed_relative_error": fluid, "rms_geometric_speed_relative_error": geometric,
                "final_mean_outward_displacement": displacement}

    results = []
    for case in ("advancing", "receding"):
        for level, error in ((8, 0.3), (16, 0.15), (32, 0.07)):
            results.append(run(case, level, 4, error, error, 0.05))
        results.append(run(case, 32, 2, 0.08, 0.08, 0.0505))
    report = verify.gate(results, tolerances, "weak")       # superseded weak-law criteria
    assert report["outcome"] == "PASS"
    results[2]["rms_fluid_speed_relative_error"] = 0.2      # finest not below 0.10, not decreasing
    report = verify.gate(results, tolerances, "weak")
    assert report["gates"]["advancing_finest_accuracy"] is False
    assert report["gates"]["advancing_mesh_convergence"] is False
    assert report["outcome"] == "FAIL"


def test_gate_logic_for_the_exactly_imposed_law():
    # Decision D39: geometric RMS <= 10% and mean signed geometric error within
    # +/-2% at every level of the dt0/4 study; no strict decrease; the fluid
    # law error and the displacement self-convergence are reported only.
    verify = load("verify")
    tolerances = json.loads((BENCHMARK / "tolerances.json").read_text())

    def run(level, divisor, rms_g, mean_g, disp):
        return {"case": "advancing", "level": level, "dt_divisor": divisor, "complete": True,
                "signs_agree": True, "max_area_drift": 1e-6,
                "rms_fluid_speed_relative_error": 0.0, "rms_geometric_speed_relative_error": rms_g,
                "mean_signed_fluid_speed_relative_error": 0.0,
                "mean_signed_geometric_speed_relative_error": mean_g,
                "final_mean_outward_displacement": disp}

    good = [run(lv, d, 0.02 + 0.01 * (lv == 32), 0.005, 0.03 + 1e-3 / lv)
            for lv in (8, 16, 32) for d in (2, 4)]
    report = verify.gate(good, tolerances)
    assert report["outcome"] == "PASS", report["gates"]
    assert "advancing_mesh_convergence" not in report["gates"]
    sc = report["studies"]["advancing"]["displacement_self_convergence"]
    assert sc["levels"] == [8, 16, 32] and sc["observed_order"] == pytest.approx(1.0)
    biased = [dict(r, mean_signed_geometric_speed_relative_error=0.03) if r["level"] == 8 else r
              for r in good]
    report = verify.gate(biased, tolerances)
    assert report["gates"]["advancing_geometric_mean_signed_every_level"] is False
    assert report["gates"]["advancing_geometric_rms_every_level"] is True
    coarse = [dict(r, rms_geometric_speed_relative_error=0.12) if r["level"] == 8 else r
              for r in good]
    assert verify.gate(coarse, tolerances)["gates"]["advancing_geometric_rms_every_level"] is False
