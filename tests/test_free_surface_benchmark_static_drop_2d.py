"""Checks of the static_drop_2d benchmark scripts on synthetic data (no solver run)."""

import importlib.util
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

BENCHMARK = (Path(__file__).resolve().parent
             / "cases/fluid/free_surface_benchmarks/static_drop_2d")


def load(name):
    spec = importlib.util.spec_from_file_location(f"static_drop_2d_{name}", BENCHMARK / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = load("generate_case")
ver = load("verify")
# The Python mirror of the free-surface method profiles (decision D47, P4).
_spec = importlib.util.spec_from_file_location(
    "free_surface_profile_decks", BENCHMARK.parents[1] / "free_surface_profile_decks.py")
profiles = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = profiles
_spec.loader.exec_module(profiles)


def deck_keys(text):
    """The free-surface and level-set keys a deck resolves to (its profile's
    values for the keys it does not state)."""
    return profiles.effective_deck_keys(text)


def unit_square():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    return points, tris


def test_liquid_area_of_half_plane_is_exact():
    points, tris = unit_square()
    area, centroid = ver.liquid_area_centroid(points, tris, points[:, 0] - 0.3)
    assert area == pytest.approx(0.3, abs=1e-15)
    assert centroid == pytest.approx([0.15, 0.5], abs=1e-15)


def test_liquid_area_of_sampled_circle_converges_at_second_order():
    errors = []
    for level in (8, 16, 32):
        points, tris, _, _ = gen.structured_triangle_mesh(level)
        centre = np.array([1.5 + gen.CENTRE_OFFSET[0], 1.5 + gen.CENTRE_OFFSET[1]])
        phi = np.hypot(*(points[:, :2] - centre).T) - 1.0
        area, c = ver.liquid_area_centroid(points[:, :2], tris, phi)
        errors.append(abs(area - math.pi) / math.pi)
        assert c == pytest.approx(centre, abs=1e-3 / level)
    assert ver.observed_order([8, 16, 32], errors) > 1.8


def test_interior_pressure_mean_and_interface_points():
    points, tris, _, _ = gen.structured_triangle_mesh(16)
    points = points[:, :2]
    centre = np.array([1.5, 1.5])
    mean, n = ver.interior_mean_pressure(points, tris, 2.0 + 0.0 * points[:, 0], centre, 0.5)
    assert mean == pytest.approx(2.0) and n > 0
    # A linear field has the value at the region centroid, which is the disc centre by symmetry.
    mean, _ = ver.interior_mean_pressure(points, tris, points[:, 0], centre, 0.5)
    assert mean == pytest.approx(1.5, abs=1e-12)
    iface = ver.interface_points(points, tris, points[:, 0] - 1.3 - 1e-3 * points[:, 1])
    assert len(iface) > 0
    assert np.abs(iface[:, 0] - 1.3 - 1e-3 * iface[:, 1]).max() < 1e-12


def test_observed_order_recovers_power_law():
    assert ver.observed_order([8, 16, 32], [0.04, 0.01, 0.0025]) == pytest.approx(2.0)


def test_generated_case_is_complete_and_respects_time_step_rule(tmp_path):
    case = gen.generate(8, "surface_stress", 12.0, tmp_path / "c")
    root = ET.parse(tmp_path / "c/solver.xml").getroot()
    text = (tmp_path / "c/solver.xml").read_text()
    assert "<Free_surface_profile>Capillary@1</Free_surface_profile>" in text
    assert "<Geometry_tangent_policy>" not in text      # stated by the profile
    assert deck_keys(text)[0]["Geometry_tangent_policy"] == "RefreshedFrozenQuadrature"
    assert "Curvature_projection" not in text and "Curvature_field" not in text
    assert root.find("GeneralSimulationParameters/Number_of_time_steps").text == str(case["steps"])
    # D13: one fixed physical step at every level, 0.02 at La = 12 and 0.01 at La = 120.
    assert case["dt"] == 0.02 and case["dt_rule"] == "protocol_fixed" and case["dt_divisor"] == 1
    assert case["steps"] == 618 and case["output_cadence"] == 6
    for level in gen.LEVELS:
        assert gen.time_schedule(level, 12.0, 5.0, 100)["dt"] == 0.02
        assert gen.time_schedule(level, 120.0, 5.0, 100)["dt"] == 0.01
    assert gen.time_schedule(32, 120.0, 5.0, 100)["steps"] == 3900
    assert 5.0 * case["viscous_time"] <= case["end_time"] < 5.0 * case["viscous_time"] + 6 * 0.02
    # Other Laplace numbers keep the capillary-limit rule (dt_B, rounded to 100 outputs).
    dt_b = math.sqrt(case["h"] ** 3 / (4.0 * math.pi))
    other = gen.time_schedule(8, 50.0, 5.0, 100)
    assert other["dt_multiple_of_capillary_limit"] == 1.0
    assert other["dt"] <= dt_b * (1 + 1e-12) and other["steps"] % 100 == 0
    assert gen.dt_rule(50.0) == "protocol_capillary_limit"
    assert case["viscosity"] == pytest.approx(math.sqrt(2.0 / 12.0))
    assert case["min_abs_phi_over_h"] > 1e-3
    for wall in gen.WALLS:
        assert (tmp_path / f"c/mesh/mesh-surfaces/{wall}.vtp").is_file()
    # OD-P7-1 (a): both linear-solver blocks are FSILS GMRES with row-column
    # scaling and the aggregation multigrid as right preconditioner.
    assert [(ls.get("type"), ls.find("Linear_algebra").get("type"),
             ls.findtext("Linear_algebra/Preconditioner").strip(),
             ls.findtext("Right_preconditioner").strip())
            for ls in root.findall("Add_equation/LS")] == [("GMRES", "fsils", "rcs", "amg")] * 2
    stress = gen.solver_xml("surface_stress", gen.time_schedule(8, 12.0, 5.0, 100), 10, 1)
    assert "Curvature_field" not in stress
    pde = gen.solver_xml("surface_stress", gen.time_schedule(8, 12.0, 5.0, 100), 10, 1,
                         "pde_harmonic_monolithic")
    _, level_set = deck_keys(pde)
    assert level_set["Advection_velocity_extension_method"] == "pde_harmonic"
    assert level_set["Advection_velocity_extension_coupling"] == "monolithic"
    assert level_set["Velocity_source"] == "prescribed_data"
    assert "<Velocity_source>" not in pde               # the profile's velocity
    _, prescribed = deck_keys(gen.solver_xml("surface_stress", gen.time_schedule(8, 12.0, 5.0, 100),
                                             10, 1, "pde_normal_prescribed"))
    assert prescribed["Advection_velocity_extension_method"] == "pde_normal"
    assert prescribed["Advection_velocity_extension_coupling"] == "prescribed"
    assert "Use_wet_extension_advection_velocity" not in pde
    with pytest.raises(ValueError):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "bad", level_set_velocity="wet")


def test_retired_kag_forms_are_rejected(tmp_path, capsys):
    """Decision D48 retired kag_lumped and kag_consistent; nothing is written."""
    schedule = gen.time_schedule(8, 12.0, 5.0, 100)
    for form in ("kag_lumped", "kag_consistent"):
        with pytest.raises(ValueError, match="D48.*SurfaceStress"):
            gen.generate(8, form, 12.0, tmp_path / form)
        with pytest.raises(ValueError, match="D48.*SurfaceStress"):
            gen.solver_xml(form, schedule, 10, 1)
        with pytest.raises(SystemExit):
            gen.main(["--level", "8", "--capillary-form", form, "--laplace-number", "12",
                      "--output-dir", str(tmp_path / f"cli_{form}")])
        assert "D48" in capsys.readouterr().err
        assert not (tmp_path / form).exists() and not (tmp_path / f"cli_{form}").exists()
    # --capillary-form is optional; its default is surface_stress.
    assert gen.main(["--level", "8", "--laplace-number", "12", "--max-steps", "2",
                     "--output-dir", str(tmp_path / "default")]) == 0
    assert gen.main(["--level", "8", "--capillary-form", "surface_stress", "--laplace-number",
                     "12", "--max-steps", "2", "--output-dir", str(tmp_path / "explicit")]) == 0
    for name in ("solver.xml", "case.json", "mesh/mesh-complete.mesh.vtu"):
        assert ((tmp_path / "default" / name).read_bytes()
                == (tmp_path / "explicit" / name).read_bytes())


def test_centre_offset_moves_the_circle_and_its_default_is_the_protocol_centre(tmp_path):
    """--centre-offset X Y (units of R) replaces the transcendental protocol offset; at its
    default every written file is the protocol's, and a zero offset puts exactly the four axis
    points of the circle on grid vertices at every level (the exact-node case)."""
    argv = ["--level", "8", "--laplace-number", "12", "--max-steps", "2"]
    assert gen.main(argv + ["--output-dir", str(tmp_path / "protocol")]) == 0
    offset = [gen.CENTRE_OFFSET[0] / gen.RADIUS, gen.CENTRE_OFFSET[1] / gen.RADIUS]
    assert gen.main(argv + ["--centre-offset", *map(repr, offset),
                            "--output-dir", str(tmp_path / "stated")]) == 0
    for name in ("solver.xml", "case.json", "mesh/mesh-complete.mesh.vtu"):
        assert ((tmp_path / "protocol" / name).read_bytes()
                == (tmp_path / "stated" / name).read_bytes())
    for level in gen.LEVELS:
        case = gen.generate(level, "surface_stress", 12.0, tmp_path / f"zero{level}",
                            max_steps=2, centre_offset=(0.0, 0.0))
        assert case["centre"] == [1.5, 1.5] and case["centre_offset"] == [0.0, 0.0]
        assert case["min_abs_phi_over_h"] == 0.0 and case["wall_gap_over_h"] == 0.5 * level
        points, _, _, _ = gen.structured_triangle_mesh(level)
        phi = np.hypot(points[:, 0] - 1.5, points[:, 1] - 1.5) - 1.0
        on_circle = points[phi == 0.0, :2]
        assert sorted(map(tuple, on_circle)) == [(0.5, 1.5), (1.5, 0.5), (1.5, 2.5), (2.5, 1.5)]
    shifted = gen.generate(8, "surface_stress", 12.0, tmp_path / "shifted", max_steps=2,
                           centre_offset=(0.25, -0.125))
    assert shifted["centre"] == [1.75, 1.375] and shifted["wall_gap_over_h"] == 2.0
    with pytest.raises(ValueError, match="inside the box"):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "outside", centre_offset=(0.5, 0.0))
    assert not (tmp_path / "outside").exists()


def write_synthetic_run(run, level, speed_scale, growth=False, pressure_error=None, drop_last=False,
                        dt_divisor=1, model="free_surface"):
    """Emulate solver output: static phi, decaying velocity, near-Laplace pressure.  The
    two-fluid model writes its four phase fields: the drop's pressure is 0 (the solver's
    gauge), the exterior's -gamma/R_eff (times 1 + error), and the exterior moves twice
    as fast as the drop."""
    case = gen.generate(level, "surface_stress", 12.0, run, snapshots=8, dt_divisor=dt_divisor,
                        model=model)
    grid_points, tris, _, _ = gen.structured_triangle_mesh(level)
    centre = np.array(case["centre"])
    phi = np.hypot(*(grid_points[:, :2] - centre).T) - 1.0
    area, _ = ver.liquid_area_centroid(grid_points[:, :2], tris, phi)
    r_eff = math.sqrt(area / math.pi)
    err = 0.004 * 8 / level if pressure_error is None else pressure_error
    pressure = np.full(len(phi), (1.0 + err) / r_eff)
    rel = grid_points[:, :2] - centre
    tangential = np.column_stack([-rel[:, 1], rel[:, 0], np.zeros(len(phi))])
    entries = []
    times = [k * case["output_cadence"] * case["dt"]
             for k in range(1, case["steps"] // case["output_cadence"] + 1)]
    for k, t in enumerate(times, start=1):
        if drop_last and k == len(times):
            break
        amp = speed_scale * (math.exp(t / case["viscous_time"]) if growth
                             else math.exp(-t / case["viscous_time"]))
        name = f"result_{k * case['output_cadence']:03d}.vtu"
        if model == "two_fluid":
            fields = {"level_set": ("Float64", phi),
                      "u_negative": ("Float64", amp * tangential[:, :2]),
                      "p_negative": ("Float64", np.zeros(len(phi))),
                      "u_positive": ("Float64", 2.0 * amp * tangential[:, :2]),
                      "p_positive": ("Float64", -pressure)}
        else:
            fields = {"phi": ("Float64", phi), "Velocity": ("Float64", amp * tangential),
                      "Pressure": ("Float64", pressure)}
        gen.write_vtu(run / name, grid_points, tris, fields,
                      {"GlobalElementID": ("Int64", np.arange(len(tris)))})
        entries.append(f'<DataSet timestep="{t:.16f}" group="" part="0" file="{name}"/>')
    (run / "result.pvd").write_text('<?xml version="1.0"?>\n<VTKFile type="Collection">'
                                    "<Collection>" + "".join(entries) + "</Collection></VTKFile>\n")
    return case


@pytest.fixture
def study(tmp_path):
    pytest.importorskip("pyvista")

    def make(overrides=None, dt_divisor=1, levels=(8, 16, 32), tag="", model="free_surface"):
        overrides = overrides or {}
        runs = []
        for level in levels:
            opts = {"speed_scale": 2e-5 * 8 / level}
            opts.update(overrides.get(level, {}))
            run = tmp_path / f"L{level}_dt{dt_divisor}{tag}"
            write_synthetic_run(run, level, dt_divisor=dt_divisor, model=model, **opts)
            runs.append(str(run))
        return runs
    return make


def test_synthetic_refinement_study_passes(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    assert ver.main([*study(), "--json", str(out)]) == 0
    # A single time step: the D13 time-step criterion is reported, not failed.
    assert "[NOT EVALUATED] time_step" in capsys.readouterr().out
    report = json.loads(out.read_text())
    assert report["time_step_criterion"][0]["evaluated"] is False
    group = report["groups"][0]
    assert group["passed"] and group["dt_divisor"] == 1
    run8 = group["runs"][0]
    assert run8["pressure_jump_relative_error"] == pytest.approx(0.004, rel=1e-9)
    assert run8["liquid_area_relative_drift_max"] == 0.0


def test_growth_and_nonmonotone_capillary_number_fail(study, capsys):
    runs = study({16: {"speed_scale": 5e-5, "growth": True}})
    assert ver.main(runs) == 1
    out = capsys.readouterr().out
    assert "[FAIL] no_velocity_growth" in out
    assert "[FAIL] parasitic_capillary_number" in out
    assert "[PASS] pressure_jump" in out


def test_large_but_decreasing_capillary_number_passes(study, capsys):
    # No absolute limit: only strict decrease under refinement is gated.
    runs = study({8: {"speed_scale": 4e-2}, 16: {"speed_scale": 2e-2},
                  32: {"speed_scale": 1e-2}})
    assert ver.main(runs) == 0
    out = capsys.readouterr().out
    assert "[PASS] parasitic_capillary_number" in out
    assert "(reported)" in out


def test_pressure_order_below_one_fails(study, capsys):
    runs = study({16: {"pressure_error": 0.0035}, 32: {"pressure_error": 0.003}})
    assert ver.main(runs) == 1
    assert "[FAIL] pressure_jump" in capsys.readouterr().out


def test_missing_and_incomplete_data_fail_clearly(study, tmp_path, capsys):
    runs = study()
    assert ver.main(runs[:2]) == 1                      # no R/h = 32 run
    assert "missing run at R/h=32" in capsys.readouterr().out
    incomplete = tmp_path / "incomplete"
    write_synthetic_run(incomplete, 8, 1e-5, drop_last=True)
    assert ver.main([str(incomplete)]) == 2
    assert "incomplete run" in capsys.readouterr().err
    empty = tmp_path / "empty"
    gen.generate(8, "surface_stress", 12.0, empty)
    assert ver.main([str(empty)]) == 2
    assert "no solver output" in capsys.readouterr().err


def test_default_transport_is_the_harmonic_pde_extension(tmp_path):
    case = gen.generate(8, "surface_stress", 12.0, tmp_path / "c")
    text = (tmp_path / "c/solver.xml").read_text()
    assert case["level_set_velocity"] == "pde_harmonic_monolithic"
    assert deck_keys(text)[1]["Advection_velocity_extension_method"] == "pde_harmonic"
    assert deck_keys(text)[1]["Advection_velocity_extension_coupling"] == "monolithic"
    old = gen.generate(8, "surface_stress", 12.0, tmp_path / "old",
                       level_set_velocity="coupled_field")
    _, coupled = deck_keys((tmp_path / "old/solver.xml").read_text())
    # A stated velocity source takes the whole advection velocity.
    assert coupled["Velocity_source"] == "coupled_field"
    assert "Advection_velocity_extension_method" not in coupled
    assert old["dt"] == case["dt"]


def test_kinematic_reconciliation_is_on_by_default_and_can_be_disabled(tmp_path):
    case = gen.generate(8, "surface_stress", 12.0, tmp_path / "on")
    assert case["kinematic_reconciliation"] is True
    assert deck_keys((tmp_path / "on/solver.xml").read_text())[1][
        "Enable_kinematic_reconciliation"] == "true"
    off = gen.generate(8, "surface_stress", 12.0, tmp_path / "off", kinematic_reconciliation=False)
    root = ET.parse(tmp_path / "off/solver.xml").getroot()
    assert off["kinematic_reconciliation"] is False
    assert root.findtext("Add_equation[@type='level_set']/Enable_kinematic_reconciliation") == "false"


def test_time_step_study_options_and_semi_implicit_term(tmp_path):
    protocol = gen.generate(8, "surface_stress", 12.0, tmp_path / "p")
    text = (tmp_path / "p/solver.xml").read_text()
    # D13: the lagged normal-increment term is on by default, in the free-surface block.
    assert deck_keys(text)[0]["Surface_tension_semi_implicit"] == "NormalIncrement"
    assert "Surface_tension_semi_implicit" not in text   # stated by the profile
    assert protocol["surface_tension_semi_implicit"] == "NormalIncrement"
    assert protocol["dt_rule"] == "protocol_fixed"

    # The half-step check refines the step exactly and keeps the output times.
    half = gen.generate(8, "surface_stress", 12.0, tmp_path / "half", dt_divisor=2)
    assert half["dt"] == protocol["dt"] / 2 and half["dt_base"] == protocol["dt"]
    assert half["dt_divisor"] == 2 and half["steps"] == 2 * protocol["steps"] == 1236
    assert half["output_cadence"] == 2 * protocol["output_cadence"]
    assert half["end_time"] == pytest.approx(protocol["end_time"], rel=1e-14)
    with pytest.raises(ValueError):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "d3", dt_divisor=3)

    # A multiple of dt_B is rounded down to 100 output intervals.
    four = gen.generate(8, "surface_stress", 12.0, tmp_path / "m4", dt_multiple_override=4.0)
    assert four["dt_multiple_of_capillary_limit"] == 4.0
    assert four["steps"] % 100 == 0
    assert four["dt"] <= 4.0 * gen.DT_SAFETY * gen.capillary_dt_limit(1.0 / 8) + 1e-15
    assert math.isclose(four["end_time"], 5.0 * four["viscous_time"], rel_tol=1e-12)

    # A fixed step is kept exactly; nested steps share their output times.
    runs = {dt: gen.generate(8, "surface_stress", 12.0, tmp_path / f"dt{dt}", fixed_dt=dt,
                             semi_implicit="NormalIncrement")
            for dt in (0.04, 0.02, 0.01)}
    for dt, case in runs.items():
        assert case["dt"] == dt and case["dt_rule"] == "fixed"
        assert case["steps"] % case["output_cadence"] == 0
        assert case["end_time"] >= case["viscous_times"] * case["viscous_time"] - 1e-12
        assert math.isclose(case["end_time"], case["steps"] * dt, rel_tol=1e-12)
        xml = (tmp_path / f"dt{dt}/solver.xml").read_text()
        assert deck_keys(xml)[0]["Surface_tension_semi_implicit"] == "NormalIncrement"
    outputs = {dt: [k * c["output_cadence"] * dt for k in range(1, c["steps"] // c["output_cadence"] + 1)]
               for dt, c in runs.items()}
    assert np.allclose(outputs[0.04], outputs[0.02]) and np.allclose(outputs[0.02], outputs[0.01])
    with pytest.raises(ValueError):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "both", dt_multiple_override=2.0,
                     fixed_dt=0.02)
    with pytest.raises(ValueError):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "bad", semi_implicit="Implicit")


def test_old_protocol_is_reproducible(tmp_path):
    """--dt-multiple <m> --surface-tension-semi-implicit None gives decks that
    resolve to those before D13."""
    for laplace, multiple in ((12.0, 2.0), (120.0, 1.0)):
        out = tmp_path / f"old{laplace:g}"
        assert gen.main(["--level", "16", "--capillary-form", "surface_stress",
                         "--laplace-number", f"{laplace:g}", "--output-dir", str(out),
                         "--dt-multiple", f"{multiple:g}",
                         "--surface-tension-semi-implicit", "None"]) == 0
        case = json.loads((out / "case.json").read_text())
        text = (out / "solver.xml").read_text()
        assert deck_keys(text)[0]["Surface_tension_semi_implicit"] == "None"
        assert case["dt_rule"] == "multiple_override" and case["dt_divisor"] == 1
        assert case["dt_multiple_of_capillary_limit"] == multiple
        assert case["steps"] % 100 == 0 and case["output_cadence"] * 100 == case["steps"]
        assert case["dt"] <= multiple * gen.DT_SAFETY * gen.capillary_dt_limit(1.0 / 16) * (1 + 1e-12)
        assert case["end_time"] == pytest.approx(5.0 * case["viscous_time"], rel=1e-12)
    # The earlier step counts at R/h = 16 (tracker: 1,400 at La = 12, 8,800 at La = 120).
    assert json.loads((tmp_path / "old12/case.json").read_text())["steps"] == 1400
    assert json.loads((tmp_path / "old120/case.json").read_text())["steps"] == 8800


def test_time_step_criterion_passes_at_dt_and_dt_over_2(study, tmp_path, capsys):
    runs = study()                                     # pressure errors 0.004 / 0.002 / 0.001
    half = study({8: {"pressure_error": 0.004}, 16: {"pressure_error": 0.0015},
                  32: {"pressure_error": 0.0005}}, dt_divisor=2)
    out = tmp_path / "dt.json"
    assert ver.main([*runs, *half, "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "dt divisor 1, dt = 0.02" in text and "dt divisor 2, dt = 0.01" in text
    assert "[PASS] time_step: R/h=32 (finest common level)" in text
    assert "parasitic_capillary_number_final (dt / dt/2, reported)" in text
    report = json.loads(out.read_text())
    assert [g["dt_divisor"] for g in report["groups"]] == [1, 2]
    crit = report["time_step_criterion"][0]
    assert crit["evaluated"] and crit["passed"] and crit["level"] == 32
    assert crit["change"] == pytest.approx(0.0005 / 1.0005, rel=1e-6)


def test_time_step_criterion_fails_when_the_pressure_jump_moves(study, capsys):
    runs = study()
    half = study({8: {"pressure_error": 0.02}, 16: {"pressure_error": 0.008},
                  32: {"pressure_error": 0.003}}, dt_divisor=2)
    assert ver.main([*runs, *half]) == 1
    text = capsys.readouterr().out
    assert "[FAIL] time_step" in text and "> 0.001" in text
    assert "[FAIL] pressure_jump" not in text           # both refinement studies pass their gates


def test_every_gate_applies_at_dt_over_2(study, capsys):
    runs = study()
    growing = study({16: {"speed_scale": 5e-5, "growth": True}}, dt_divisor=2)
    assert ver.main([*runs, *growing]) == 1
    text = capsys.readouterr().out
    assert "[FAIL] no_velocity_growth" in text
    partial = study(dt_divisor=2, levels=(8, 16), tag="p")   # the dt/2 study needs every level
    assert ver.main([*runs, *partial]) == 1
    text = capsys.readouterr().out
    assert "missing run at R/h=32" in text
    assert "[PASS] time_step: R/h=16 (finest common level)" in text


def test_two_fluid_case_takes_its_equations_from_the_wp10_deck_renderer(tmp_path):
    """--model two_fluid: the level-set and fluid equations are the WP-10 renderer's for the
    drop's properties (plus gamma and the four no-slip walls), the general block is the
    free-surface deck's, and the mesh holds both phases' fields in the solver's gauge."""
    case = gen.generate(8, "surface_stress", 12.0, tmp_path / "tf", model="two_fluid",
                        centre_offset=(0.0, 0.0))
    text = (tmp_path / "tf/solver.xml").read_text()
    root = ET.fromstring(text)
    wp10 = gen.two_fluid_decks.load_wp10_deck_renderer()
    mu = math.sqrt(2.0 / 12.0)
    reference = ET.fromstring(wp10.render_solver(wp10.load_matrix(), {
        "negative_density": 1.0, "negative_viscosity": mu,
        "positive_density": 1.0, "positive_viscosity": mu}))

    def children(element, skip=()):
        return [(child.tag, child.attrib, (child.text or "").strip(),
                 children(child)) for child in element if child.tag not in skip]

    level_set = root.find("Add_equation[@type='level_set']")
    assert children(level_set) == children(reference.find("Add_equation[@type='level_set']"))
    fluid = root.find("Add_equation[@type='fluid']")
    expected = children(reference.find("Add_equation[@type='fluid']"))
    expected = [("Two_fluid_surface_tension", {}, "1", []) if tag == "Two_fluid_surface_tension"
                else (tag, attrib, value, sub) for tag, attrib, value, sub in expected]
    assert children(fluid, ("Add_BC",)) == expected
    # The two-fluid module refuses Module_options; its default JIT policy compiles.
    assert "Module_options" not in text
    assert [bc.get("name") for bc in fluid.findall("Add_BC")] == list(gen.WALLS)
    assert {(bc.findtext("Type"), bc.findtext("Value")) for bc in fluid.findall("Add_BC")} == {
        ("Dir", "0")}
    assert fluid.findtext("Negative_phase_dynamic_viscosity") == format(mu, ".17g")
    assert root.find("Add_mesh").findtext("Ghost_layers") == reference.find(
        "Add_mesh").findtext("Ghost_layers")
    assert [face.findtext("Face_file_path") for face in root.findall("Add_mesh/Add_face")] == [
        f"mesh/mesh-surfaces/{wall}.vtp" for wall in gen.WALLS]
    schedule = gen.time_schedule(8, 12.0, 5.0, 100, model="two_fluid")
    general = ET.fromstring(gen.general_parameters_block(schedule, case["steps"],
                                                        case["output_cadence"]))
    assert children(root.find("GeneralSimulationParameters")) == children(general)
    # Generalized-alpha by default; the set file's backward_euler edit applies once.
    assert root.find("GeneralSimulationParameters/Transient_time_integration_scheme") is None
    sets = json.loads((BENCHMARK.parent / "benchmark_sets.json").read_text())
    for pattern, replacement in sets["edits"]["backward_euler"]:
        edited, count = re.subn(pattern, replacement, text)
        assert count == 1
    assert ET.fromstring(edited).findtext(
        "GeneralSimulationParameters/Transient_time_integration_scheme") == "BackwardEuler"

    # No lagged capillary term: the capillary limit of the two-sided density sum.
    h = 1.0 / 8.0
    assert case["dt_rule"] == "two_fluid_capillary_limit" and case["model"] == "two_fluid"
    assert case["dt"] <= math.sqrt(2.0 * h ** 3 / (4.0 * math.pi)) * (1 + 1e-12)
    assert case["steps"] == 700 and case["steps"] % 100 == 0
    assert case["capillary_form"] == "interface_area_variation"
    assert case["surface_tension_semi_implicit"] == "None" and not case["kinematic_reconciliation"]
    assert case["external_pressure"] is None and case["min_abs_phi_over_h"] == 0.0
    heavy = gen.time_schedule(8, 12.0, 5.0, 100, model="two_fluid", density_ratio=10.0)
    assert heavy["dt_capillary_limit"] == pytest.approx(math.sqrt(11.0) * gen.capillary_dt_limit(h))

    mesh = ET.parse(tmp_path / "tf/mesh/mesh-complete.mesh.vtu").getroot()
    arrays = {a.get("Name"): a for a in mesh.find(".//PointData")}
    assert list(arrays) == ["GlobalNodeID", "level_set", "u_negative", "p_negative",
                            "u_positive", "p_positive"]
    values = {name: np.array(a.text.split(), dtype=float) for name, a in arrays.items()}
    assert arrays["u_negative"].get("NumberOfComponents") == "2"
    assert np.all(values["p_negative"] == 0.0) and np.all(values["p_positive"] == -1.0)
    assert np.count_nonzero(values["level_set"] == 0.0) == 4


def test_two_fluid_options_are_checked(tmp_path):
    ratios = gen.generate(8, "surface_stress", 12.0, tmp_path / "ratios", model="two_fluid",
                          density_ratio=10.0, viscosity_ratio=10.0, max_steps=2)
    fluid = ET.parse(tmp_path / "ratios/solver.xml").getroot().find("Add_equation[@type='fluid']")
    assert float(fluid.findtext("Positive_phase_density")) == 10.0
    assert float(fluid.findtext("Positive_phase_dynamic_viscosity")) == pytest.approx(
        10.0 * ratios["viscosity"])
    assert ratios["exterior_density"] == 10.0 and ratios["density_ratio"] == 10.0
    for options in ({"semi_implicit": "None"}, {"kinematic_reconciliation": False},
                    {"level_set_velocity": "coupled_field"}):
        with pytest.raises(ValueError, match="free-surface model only"):
            gen.generate(8, "surface_stress", 12.0, tmp_path / "bad", model="two_fluid", **options)
    with pytest.raises(ValueError, match="two-fluid model only"):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "bad", density_ratio=2.0)
    with pytest.raises(ValueError, match="positive"):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "bad", model="two_fluid",
                     viscosity_ratio=0.0)
    with pytest.raises(ValueError, match="--model"):
        gen.generate(8, "surface_stress", 12.0, tmp_path / "bad", model="void")
    assert not (tmp_path / "bad").exists()
    assert gen.main(["--level", "8", "--laplace-number", "12", "--model", "two_fluid",
                     "--max-steps", "2", "--output-dir", str(tmp_path / "cli")]) == 0
    assert json.loads((tmp_path / "cli/case.json").read_text())["model"] == "two_fluid"


def test_two_fluid_study_measures_the_jump_between_the_phases(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    runs = study(model="two_fluid", tag="_tf") + study(tag="_fs")
    assert ver.main([*runs, "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "== two_fluid rho_out/rho_in=1 mu_out/mu_in=1, interface_area_variation, La = 12" in text
    assert "== surface_stress, La = 12" in text
    report = json.loads(out.read_text())
    groups = {group["model"]: group for group in report["groups"]}
    assert set(groups) == {"free_surface", "two_fluid rho_out/rho_in=1 mu_out/mu_in=1"}
    run8 = groups["two_fluid rho_out/rho_in=1 mu_out/mu_in=1"]["runs"][0]
    # The exterior's pressure is -(1 + err)/R_eff and the drop's 0: the same jump error.
    assert run8["pressure_jump_relative_error"] == pytest.approx(0.004, rel=1e-9)
    assert run8["exterior_pressure"] == pytest.approx(-run8["pressure_jump"], rel=1e-12)
    assert run8["exterior_pressure_region_triangles"] > 0
    # The speeds are each vertex's own phase's: the faster exterior sets the maximum.
    fs8 = groups["free_surface"]["runs"][0]
    assert run8["max_speed_final"] > 1.5 * fs8["max_speed_final"]
    assert {t["model"] for t in report["time_step_criterion"]} == set(groups)
