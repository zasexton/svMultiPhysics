"""Checks of the linear_sloshing_2d benchmark scripts on synthetic data (no solver run)."""

import cmath
import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

BENCHMARK = (Path(__file__).resolve().parent
             / "cases/fluid/free_surface_benchmarks/linear_sloshing_2d")


def load(name):
    spec = importlib.util.spec_from_file_location(f"linear_sloshing_2d_{name}",
                                                  BENCHMARK / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = load("generate_case")
ver = load("verify")
# The Python mirror of the free-surface method profiles (decision D47, P4).
_profiles_spec = importlib.util.spec_from_file_location(
    "free_surface_profile_decks", BENCHMARK.parents[1] / "free_surface_profile_decks.py")
profiles = importlib.util.module_from_spec(_profiles_spec)
sys.modules[_profiles_spec.name] = profiles
_profiles_spec.loader.exec_module(profiles)


def deck_keys(text):
    """The free-surface and level-set keys a deck resolves to (its profile's
    values for the keys it does not state)."""
    return profiles.effective_deck_keys(text)


def test_dispersion_relation_limits():
    k = math.pi
    omega0 = gen.inviscid_frequency(1.0, k, 0.5)
    # Weak viscosity: frequency -> omega0, damping -> Lamb's 2 nu k^2 with the
    # free-surface boundary-layer correction -(1/sqrt 2) sqrt(nu k^2/omega0).
    nu = 1e-5
    s = gen.viscous_root(1.0, k, 0.5, nu)
    assert abs(gen.viscous_dispersion(s, 1.0, k, 0.5, nu)) < 1e-12
    assert s.imag == pytest.approx(omega0, rel=1e-6)
    ratio = -s.real / (2 * nu * k * k)
    assert ratio == pytest.approx(1 - math.sqrt(nu * k * k / omega0) / math.sqrt(2), abs=5e-4)
    # Deep water: Lamb (1932, art. 349), (s + 2 nu k^2)^2 + g k = 4 nu^2 k^3 m.
    nu = 1e-3

    def lamb(z):
        m = cmath.sqrt(k * k + z / nu)
        return (z + 2 * nu * k * k) ** 2 + k - 4 * nu * nu * k ** 3 * m

    z = complex(-2 * nu * k * k, math.sqrt(k))
    for _ in range(50):
        d = 1e-7
        z -= lamb(z) / ((lamb(z + d) - lamb(z - d)) / (2 * d))
    assert gen.viscous_root(1.0, k, 12.0, nu) == pytest.approx(z, rel=1e-10)


def test_reference_values_of_the_protocol():
    ref = gen.reference()
    assert ref["omega_inviscid"] == pytest.approx(math.sqrt(math.pi * math.tanh(math.pi * 65 / 128)))
    assert ref["omega_reference"] / ref["omega_inviscid"] - 1 == pytest.approx(-2.03e-4, rel=0.01)
    assert ref["damping_rate_reference"] / ref["damping_rate_lamb"] == pytest.approx(0.9649, abs=1e-4)
    assert ref["viscous_parameter_nu_k2_over_omega"] < 5e-3


def test_fit_recovers_a_damped_oscillation():
    t = np.linspace(0.0, 15.0, 129)
    y = 0.001 + 0.005 * np.exp(-0.0095 * t) * np.cos(1.70062 * t + 0.3)
    fit = ver.fit_damped_oscillation(t, y, 1.6)
    assert fit["omega"] == pytest.approx(1.70062, rel=1e-10)
    assert fit["damping_rate"] == pytest.approx(0.0095, rel=1e-8)
    assert fit["amplitude"] == pytest.approx(0.005, rel=1e-9)
    assert fit["offset"] == pytest.approx(0.001, abs=1e-12)


def test_probe_elevation_modal_fit_and_area():
    points, tris, _, _ = gen.structured_triangle_mesh(32)
    points = points[:, :2]
    k = math.pi
    a = 0.004
    phi = points[:, 1] - gen.MEAN_DEPTH - a * np.cos(k * points[:, 0])
    assert ver.probe_elevation(points, phi, 0.0, 1 / 32) == pytest.approx(gen.MEAN_DEPTH + a, abs=1e-15)
    assert ver.probe_elevation(points, phi, 1.0, 1 / 32) == pytest.approx(gen.MEAN_DEPTH - a, abs=1e-15)
    coef = ver.modal_coefficients(ver.interface_points(points, tris, phi), k)
    assert coef[0] == pytest.approx(gen.MEAN_DEPTH, abs=1e-6)
    assert coef[1] == pytest.approx(a, rel=2e-3)
    # The cosine has zero mean, so the P1 area differs from L*H0 only by interpolation.
    assert ver.liquid_area(points, tris, phi) == pytest.approx(gen.MEAN_DEPTH, rel=1e-6)
    with pytest.raises(ver.DataError):
        ver.probe_elevation(points, phi, 0.01, 1 / 32)


def test_generated_case_has_free_slip_walls_and_the_d10_schedule(tmp_path):
    case = gen.generate(16, tmp_path / "c")
    text = (tmp_path / "c/solver.xml").read_text()
    root = ET.parse(tmp_path / "c/solver.xml").getroot()
    bcs = {bc.get("name"): bc for bc in root.iter("Add_BC")}
    assert bcs["wall_left"].find("Effective_direction").text == "1 0"
    assert bcs["wall_right"].find("Effective_direction").text == "1 0"
    assert bcs["wall_bottom"].find("Effective_direction").text == "0 1"
    assert "wall_top" not in bcs
    assert "<Surface_tension>0.0</Surface_tension>" in text
    assert float(root.find(".//Viscosity/Value").text) == pytest.approx(5e-4)
    # D9: the protocol advects phi with the PDE extension (prescribed field).
    assert case["level_set_velocity"] == gen.PROTOCOL_LEVEL_SET_VELOCITY
    assert case["kinematic_reconciliation"] is True
    # The Gravity_wave profile states the protocol (decision D47, P4).
    assert "<Free_surface_profile>Gravity_wave@1</Free_surface_profile>" in text
    _, level_set = deck_keys(text)
    assert level_set["Enable_kinematic_reconciliation"] == "true"
    plain = gen.solver_xml(gen.time_schedule(16), 10, 1, kinematic_reconciliation=False)
    assert deck_keys(plain)[1]["Enable_kinematic_reconciliation"] == "false"
    method, coupling = gen.PROTOCOL_LEVEL_SET_VELOCITY.rsplit("_", 1)
    assert level_set["Advection_velocity_extension_method"] == method
    assert level_set["Advection_velocity_extension_coupling"] == coupling
    assert "Use_wet_extension_advection_velocity" not in text
    # D10: every level of the spatial study uses the same step.
    assert case["steps_per_period"] == 128 and case["steps"] == 512
    assert case["study_roles"] == ["spatial"] and case["protocol_run"]
    assert case["end_time"] == pytest.approx(4 * case["period_inviscid"])
    assert case["interface_band_vertex_gap_over_h"] > 0.04
    assert gen.study_roles(32, 128) == ["spatial", "time"]
    assert gen.study_roles(32, 64) == ["time"] and gen.study_roles(32, 256) == ["time"]
    assert gen.study_roles(16, 64) == [] and gen.study_roles(64, 256) == []
    for level in (32, 64):
        schedule = gen.time_schedule(level)
        assert schedule["steps_per_period"] == 128
        assert schedule["steps"] // schedule["output_cadence"] == 128
    # The initial pressure vanishes on the free surface to second order in A.
    x = np.linspace(0.0, 1.0, 11)
    surface = np.column_stack([x, gen.MEAN_DEPTH + gen.AMPLITUDE * np.cos(math.pi * x)])
    p = gen.initial_fields(surface, math.pi)["pressure"]
    assert np.max(np.abs(p)) < 2 * math.pi * gen.AMPLITUDE ** 2


def slab_material(x, y, *, clockwise_every=3):
    """The region between y = 0 and the polyline (x_i, y_i) as separate triangles.

    Each segment's slab is split into three triangles at a point halfway up its
    left side, so that side is two edges where the neighbour's right side is
    one (T junctions, as in the carried material's slab triangulation); every
    triangle has its own three points, as the solver writes them, and every
    `clockwise_every`-th triangle is listed clockwise.
    """
    points, tris = [], []
    for i in range(len(x) - 1):
        a, b = (x[i], 0.0), (x[i + 1], 0.0)
        c, d, m = (x[i + 1], y[i + 1]), (x[i], y[i]), (x[i], 0.5 * y[i])
        for tri in ((a, b, m), (m, b, c), (m, c, d)):
            if clockwise_every and len(tris) % clockwise_every == clockwise_every - 1:
                tri = tri[::-1]
            tris.append([len(points), len(points) + 1, len(points) + 2])
            points.extend(tri)
    return np.asarray(points, dtype=float), np.asarray(tris, dtype=np.int64)


def polyline_cos_integral(x, y, k):
    """Exact integral of y cos(k x) dx along the polyline (x_i, y_i), segment by segment."""
    total = 0.0
    for x0, y0, x1, y1 in zip(x, y, x[1:], y[1:]):
        s = (y1 - y0) / (x1 - x0)
        c0 = y0 - s * x0

        def primitive(t):
            return c0 * math.sin(k * t) / k + s * (t * math.sin(k * t) / k + math.cos(k * t) / k ** 2)

        total += primitive(x1) - primitive(x0)
    return total


def carried_deck(run):
    """Apply the benchmark set's carried_interface edit to the run's solver.xml."""
    import re
    edits = json.loads((BENCHMARK.parent / "benchmark_sets.json").read_text())["edits"]["carried_interface"]
    text = (run / "solver.xml").read_text()
    for pattern, replacement in edits:
        text, count = re.subn(pattern, replacement, text)
        assert count == 1, pattern
    (run / "solver.xml").write_text(text)


def write_synthetic_run(run, level, omega_error, *, steps_per_period=128,
                        level_set_velocity=None, damping_scale=1.0,
                        samples_per_period=8, area_leak=0.0, drop_last=False,
                        second_mode=0.0, element="Triangle3", carried=False):
    """Emulate solver output: a damped standing wave with a prescribed frequency error.

    `second_mode` adds a symmetric cos(2 k x) mode of that fraction of the
    amplitude, undamped and at the inviscid frequency of mode 2, which enters
    the wall probe but not the modal amplitude of cos(k x).

    `carried` emulates a run with Carry_material_interface: the deck carries
    the benchmark set's edit, the background has no velocity at vertices
    outside the liquid (NaN, as the solver writes), and each output has its
    material part (part 1 of result.pvd): the region below the polyline of
    eta through the mesh's vertical lines and their midpoints, which at t = 0
    is the zero contour of the initial phi_h.  The background phi then carries
    1.5 times the wave, so a reading of phi_h instead of the material would
    show it.
    """
    case = gen.generate(level, run, steps_per_period=steps_per_period,
                        level_set_velocity=level_set_velocity or gen.PROTOCOL_LEVEL_SET_VELOCITY,
                        element=element, kinematic_reconciliation=element == "Triangle3")
    if carried:
        carried_deck(run)
    points, tris, _, _ = gen.background_mesh(level, element)
    k = case["wavenumber"]
    omega = case["omega_reference"] * (1.0 + omega_error)
    gamma = case["damping_rate_reference"] * damping_scale
    n = round(case["periods"] * samples_per_period)
    lines = np.linspace(0.0, case["tank_length"], 2 * level + 1)
    entries = []
    for i in range(1, n + 1):
        if drop_last and i == n:
            break
        t = case["end_time"] * i / n

        def elevation(x):
            eta = case["amplitude"] * math.exp(-gamma * t) * math.cos(omega * t) * np.cos(k * x)
            if second_mode:
                omega2 = math.sqrt(2.0 * k * gen.GRAVITY * math.tanh(2.0 * k * case["mean_depth"]))
                eta = eta + second_mode * case["amplitude"] * math.cos(omega2 * t) * np.cos(2.0 * k * x)
            return eta

        eta = elevation(points[:, 0]) * (1.5 if carried else 1.0)
        phi = points[:, 1] - case["mean_depth"] - eta - area_leak * t
        velocity = np.zeros((len(phi), 3))
        if carried:
            velocity[phi > 0.0] = np.nan
        name = f"result_{i:03d}.vtu"
        gen.write_vtu(run / name, points, tris,
                      {"phi": ("Float64", phi), "Velocity": ("Float64", velocity)},
                      {"GlobalElementID": ("Int64", np.arange(len(tris)))})
        entries.append(f'<DataSet timestep="{t:.16f}" group="" part="0" file="{name}"/>')
        if carried:
            # Linear between the mesh's vertical lines, as the initial zero contour.
            nodes = case["mean_depth"] + elevation(lines[::2]) + area_leak * t
            mp, mt = slab_material(lines, np.interp(lines, lines[::2], nodes))
            material = f"result_{i:03d}_material.vtu"
            gen.write_vtu(run / material, np.column_stack([mp, np.zeros(len(mp))]), mt,
                          {"Velocity": ("Float64", np.zeros((len(mp), 3)))},
                          {"GlobalCellID": ("Int64", np.arange(len(mt)))})
            entries.append(f'<DataSet timestep="{t:.16f}" group="" part="1" file="{material}"/>')
    (run / "result.pvd").write_text('<?xml version="1.0"?>\n<VTKFile type="Collection">'
                                    "<Collection>" + "".join(entries) + "</Collection></VTKFile>\n")
    return case


TIME_COEFFICIENT = -4.2e-3 * 32 ** 2        # e_time(spp) = C / spp^2 (generalized alpha)


@pytest.fixture
def study(tmp_path):
    """Spatial study (all levels at 128 steps/T) plus the time study at L/h = 32."""
    pytest.importorskip("pyvista")
    calls = []

    def make(spatial_errors, *, time_study=True, transport=None, **kwargs):
        calls.append(len(calls))
        base = tmp_path / f"study{len(calls)}"
        runs = []
        for level, err in spatial_errors.items():
            run = base / f"L{level}_T128"
            write_synthetic_run(run, level, err + TIME_COEFFICIENT / 128 ** 2,
                                level_set_velocity=transport, **kwargs)
            runs.append(str(run))
        if time_study:
            for spp in (64, 256):
                run = base / f"L32_T{spp}"
                write_synthetic_run(run, 32, spatial_errors[32] + TIME_COEFFICIENT / spp ** 2,
                                    steps_per_period=spp, level_set_velocity=transport,
                                    **kwargs)
                runs.append(str(run))
        return runs
    return make


def test_converging_study_passes_with_the_time_error_removed(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    runs = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4})
    assert ver.main([*runs, "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    group = report["groups"][0]
    assert group["protocol"]
    assert group["time_study"]["observed_temporal_order"] == pytest.approx(2.0, abs=1e-3)
    assert group["time_study"]["time_error_at_spatial_step"] == pytest.approx(
        TIME_COEFFICIENT / 128 ** 2, rel=1e-4)
    spatial = {r["level"]: r for r in group["runs"] if r["steps_per_period"] == 128}
    assert spatial[16]["frequency_spatial_signed_error"] == pytest.approx(4e-3, rel=1e-4)
    assert spatial[64]["frequency_spatial_signed_error"] == pytest.approx(2.5e-4, rel=1e-3)
    # The modal amplitude comes from the P1 interface points, which carry a
    # small sampling error; the damping is still within 1e-4 of the input.
    assert spatial[64]["damping_rate_over_reference"] == pytest.approx(1.0, abs=1e-4)
    text = capsys.readouterr().out
    assert "observed order 2.00" in text and "[PASS] damping" in text


def test_time_error_uses_the_observed_order_of_a_first_order_integrator(tmp_path):
    # A first-order time error C/spp: the study's own order (1) removes it
    # exactly, where the second-order factor 4/3 would leave a third of it.
    coefficient = 0.5
    group = [{"level": 32, "steps_per_period": spp, "frequency_signed_error": 1e-3 + coefficient / spp,
              "damping_rate_over_reference": 1.0} for spp in (64, 128, 256)]
    group += [{"level": level, "steps_per_period": 128, "frequency_signed_error": err + coefficient / 128,
               "damping_rate_over_reference": 1.0} for level, err in ((16, 4e-3), (64, 2.5e-4))]
    protocol = json.loads((ver.HERE / "tolerances.json").read_text())["protocol"]
    summary = ver.remove_time_error(group, protocol)
    assert summary["observed_temporal_order"] == pytest.approx(1.0, abs=1e-9)
    assert summary["time_error_at_spatial_step"] == pytest.approx(coefficient / 128, rel=1e-9)
    spatial = {r["level"]: r for r in group if r["steps_per_period"] == 128}
    assert spatial[16]["frequency_spatial_signed_error"] == pytest.approx(4e-3, rel=1e-9)
    assert spatial[32]["frequency_spatial_signed_error"] == pytest.approx(1e-3, rel=1e-9)
    assert spatial[64]["frequency_spatial_signed_error"] == pytest.approx(2.5e-4, rel=1e-6)


@pytest.mark.parametrize("errors", [(1e-3, 2e-3, 1.5e-3), (1e-3, 1e-3, 5e-4)])
def test_time_error_is_unavailable_without_a_positive_order(errors):
    # Changes of opposite sign, or a zero change, define no order: the time
    # error is reported unavailable and no spatial error is corrected.
    group = [{"level": 32, "steps_per_period": spp, "frequency_signed_error": err,
              "damping_rate_over_reference": 1.0} for spp, err in zip((64, 128, 256), errors)]
    protocol = json.loads((ver.HERE / "tolerances.json").read_text())["protocol"]
    summary = ver.remove_time_error(group, protocol)
    assert math.isnan(summary["observed_temporal_order"])
    assert summary["time_error_at_spatial_step"] is None
    assert "time_error_unavailable" in summary
    assert all("frequency_spatial_signed_error" not in r for r in group)


def test_cancelling_space_and_time_errors_no_longer_pass(study, capsys):
    # Raw errors that decrease only because the time error cancels the
    # spatial error: once the time error is removed the study must fail.
    assert ver.main(study({16: 4e-3, 32: 4e-3, 64: 4e-3})) == 1
    assert "[FAIL] frequency" in capsys.readouterr().out
    assert ver.main(study({16: 8e-2, 32: 4e-2, 64: 2e-2})) == 1
    assert "L/h=64: 0.02 > 0.01" in capsys.readouterr().out


def test_damping_limit_is_five_percent_at_the_finest_level(study, capsys):
    assert ver.main(study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, damping_scale=1.08)) == 1
    out = capsys.readouterr().out
    assert "[FAIL] damping" in out and "[PASS] frequency" in out


def test_frequency_and_damping_are_judged_on_the_modal_amplitude(study, tmp_path, capsys):
    # D35: a symmetric cos(2kx) mode biases the wall-probe fit but not the
    # modal amplitude of cos(kx), which the frequency and damping gates use.
    out = tmp_path / "report.json"
    runs = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, second_mode=0.3)
    assert ver.main([*runs, "--json", str(out)]) == 0
    group = json.loads(out.read_text())["groups"][0]
    spatial = {r["level"]: r for r in group["runs"] if r["steps_per_period"] == 128}
    finest = spatial[64]
    assert finest["fit_source"] == "modal_amplitude"
    assert finest["frequency_spatial_signed_error"] == pytest.approx(2.5e-4, rel=1e-3)
    assert finest["damping_rate_over_reference"] == pytest.approx(1.0, abs=1e-4)
    assert finest["damping_rate_relative_error"] == pytest.approx(
        abs(finest["damping_rate"] / finest["damping_rate_reference"] - 1.0))
    assert abs(finest["probe_damping_rate_over_reference"] - 1.0) > 0.05
    assert "probe fe" in capsys.readouterr().out


def test_convergence_floor_rule():
    # D36: strict decrease and minimum order are skipped only when every
    # level is strictly below the floor.
    crit = {"monotone": "strictly_decreasing", "minimum_observed_order": 1.0,
            "convergence_error_floor": 1e-3}
    below = ver.convergence_floor(crit, [2e-4, 5e-4, 9.99e-4])
    assert not below["gated"]
    assert below["message"] == ("decrease and order not gated: all errors below the error "
                                "floor 1e-3 (D36)")
    at_floor = ver.convergence_floor(crit, [2e-4, 5e-4, 1e-3])
    assert at_floor["gated"] and "decrease and order gated" in at_floor["message"]
    assert ver.convergence_floor(crit, None)["gated"]
    assert ver.convergence_floor({"minimum_observed_order": 1.0}, [1e-9])["gated"]
    tolerances = json.loads((ver.HERE / "tolerances.json").read_text())
    frequency = next(c for c in tolerances["criteria"] if c["id"] == "frequency")
    assert frequency["convergence_error_floor"] == 0.001
    assert "D36" in frequency["source"]
    assert all("convergence_error_floor" not in c
               for c in tolerances["criteria"] if c["id"] != "frequency")


def test_convergence_is_not_gated_below_the_error_floor(study, tmp_path, capsys):
    # The modal frequency errors of the protocol runs sit at a floor far
    # inside the limit: increasing, negative order, every level below 1e-3.
    out = tmp_path / "report.json"
    runs = study({16: 2e-4, 32: 5e-4, 64: 6e-4})
    assert ver.main([*runs, "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "[PASS] frequency" in text
    assert "decreasing over L/h=16/32/64: NO" in text
    assert "observed order -" in text and "< 1.0" in text
    assert "decrease and order not gated: all errors below the error floor 1e-3 (D36)" in text
    frequency = next(v for v in json.loads(out.read_text())["groups"][0]["criteria"]
                     if v["id"] == "frequency")
    assert frequency["passed"] and frequency["convergence_gated"] is False
    assert frequency["convergence_error_floor"] == 0.001


def test_one_level_above_the_floor_gates_convergence(study, capsys):
    assert ver.main(study({16: 2e-4, 32: 5e-4, 64: 1.5e-3})) == 1
    text = capsys.readouterr().out
    assert "[FAIL] frequency" in text and "L/h=64: 0.0015 <= 0.01" in text
    assert "decrease and order gated: not all errors below the error floor 1e-3 (D36)" in text


def test_volume_criterion_gates_every_run(study, capsys):
    assert ver.main(study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, area_leak=1e-5)) == 1
    out = capsys.readouterr().out
    assert "[FAIL] volume_drift" in out and "steps/T=64" in out


def test_missing_and_incomplete_data_fail_clearly(study, tmp_path, capsys):
    assert ver.main(study({16: 4e-3, 32: 1e-3}, time_study=True)) == 1
    assert "missing run at L/h=64" in capsys.readouterr().out
    assert ver.main(study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, time_study=False)) == 1
    assert "time-step study incomplete" in capsys.readouterr().out
    incomplete = tmp_path / "incomplete"
    write_synthetic_run(incomplete, 16, 0.0, drop_last=True)
    assert ver.main([str(incomplete)]) == 2
    assert "incomplete run" in capsys.readouterr().err
    smoke = tmp_path / "smoke"
    gen.generate(16, smoke, max_steps=5)
    assert ver.main([str(smoke)]) == 2
    assert "no solver output" in capsys.readouterr().err


def test_other_transports_are_reported_but_not_gated(study, capsys):
    runs = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4})
    others = study({16: 5e-2, 32: 5e-2, 64: 5e-2}, transport="coupled_field")
    assert ver.main([*runs, *others]) == 0
    out = capsys.readouterr().out
    assert "[comparison, not gated]" in out and "[INFO] frequency" in out
    assert ver.main(others) == 1
    assert "no runs of the protocol transport" in capsys.readouterr().out


def test_solver_log_summary(tmp_path):
    import gzip
    lines = [
        "[svMultiPhysics::Application] TimeLoop: nonlinear_done step=0 time=0.0e+00 converged=1 "
        "iters=5 ||r||=1.84e-11 outer_iters=5 inner_iters_total=5",
        "[svMultiPhysics::Application] TimeLoop: nonlinear_done step=1 time=1.1e-01 converged=0 "
        "iters=3 ||r||=2.30e-11 outer_iters=4 inner_iters_total=3",
    ]
    with gzip.open(tmp_path / "solver_run.log.gz", "wt") as handle:
        handle.write("\n".join(lines) + "\n")
    (tmp_path / "run.txt").write_text("exit=0 elapsed_s=10 end=now\n")
    summary = ver.solver_log_summary(tmp_path)
    assert summary["steps_logged"] == 2 and summary["nonconverged_steps"] == 1
    assert summary["outer_passes_mean"] == 4.5 and summary["newton_iterations_mean"] == 4.0
    assert summary["final_residual_max"] == 2.30e-11 and summary["wall_seconds_per_step"] == 5.0


def test_retired_wet_extension_variant_is_rejected(tmp_path):
    # The algebraic wet extension was retired (decisions D47 and D55).
    assert "wet_extension" not in gen.LEVEL_SET_VELOCITY
    with pytest.raises(ValueError):
        gen.generate(16, tmp_path / "w", level_set_velocity="wet_extension")
    with pytest.raises(ValueError):
        gen.level_set_velocity_block("wet_extension")
    protocol = gen.generate(16, tmp_path / "p")
    assert protocol["protocol_run"]
    assert "Use_wet_extension" not in (tmp_path / "p/solver.xml").read_text()
    with pytest.raises(ValueError):
        gen.generate(16, tmp_path / "bad", level_set_velocity="other")


def test_mean_depth_diagnostic_variant(tmp_path):
    case = gen.generate(16, tmp_path / "d", mean_depth=0.5 + 1 / 32)
    assert not case["protocol_run"]
    assert case["interface_cell_position"] == pytest.approx(0.5)
    assert case["omega_inviscid"] == pytest.approx(
        math.sqrt(math.pi * math.tanh(math.pi * (0.5 + 1 / 32))))
    assert case["interface_band_vertex_gap_over_h"] > 0.3
    assert gen.generate(16, tmp_path / "p")["interface_cell_position"] == pytest.approx(0.125)
    with pytest.raises(ValueError):
        gen.generate(16, tmp_path / "bad", mean_depth=0.7)


# ---------------------------------------------------------------------------
# Quad4 mode (owner decision OD-V1-9 (d)): the same criteria on quadrilaterals
# ---------------------------------------------------------------------------
def test_quad4_mode_writes_the_protocol_vertices_as_quadrilaterals(tmp_path):
    pytest.importorskip("pyvista")
    import pyvista as pv
    case = gen.generate(16, tmp_path / "q", element="Quad4", kinematic_reconciliation=False)
    tri = gen.generate(16, tmp_path / "t")
    assert case["element"] == "Quad4" and tri["element"] == "Triangle3"
    assert case["n_cells"] == 16 * 10 and tri["n_cells"] == 2 * 16 * 10
    for key in ("dt", "steps", "output_cadence", "end_time", "omega_reference",
                "damping_rate_reference", "mean_depth", "study_roles", "protocol_run"):
        assert case[key] == tri[key], key
    grid = pv.read(tmp_path / "q/mesh/mesh-complete.mesh.vtu")
    assert set(np.asarray(grid.celltypes)) == {9}
    points, _, _, _ = gen.structured_triangle_mesh(16)
    np.testing.assert_array_equal(np.asarray(grid.points), points)
    # Every wall facet is an edge of the cell it names.
    _, quads, faces, _ = gen.structured_quad_mesh(16)
    for wall, (node_ids, parents) in faces.items():
        for (a, b), parent in zip(zip(node_ids, node_ids[1:]), parents):
            assert {a, b} <= set(quads[parent]), wall
    # The reconciliation accepts only affine simplices: Quad4 decks state it off.
    _, level_set = deck_keys((tmp_path / "q/solver.xml").read_text())
    assert level_set["Enable_kinematic_reconciliation"] == "false"
    assert case["kinematic_reconciliation"] is False
    with pytest.raises(ValueError, match="kinematic-reconciliation off"):
        gen.generate(16, tmp_path / "bad", element="Quad4")
    with pytest.raises(ValueError):
        gen.generate(16, tmp_path / "other", element="Hexa8", kinematic_reconciliation=False)


def test_q1_liquid_area_is_exact():
    # A straight zero contour: the bilinear interpolant of a linear function is
    # that function, so the area is the clipped polygon's.
    points, quads, _, _ = gen.structured_quad_mesh(16)
    points = points[:, :2]
    phi = points[:, 1] - 0.3 - 0.1 * points[:, 0]
    assert ver.liquid_area(points, quads, phi) == pytest.approx(0.35, rel=1e-14)
    # A hyperbolic zero contour on the unit square: phi = (x - 1/2)(y - 1/2) - c
    # is its own Q1 interpolant; {phi < 0} has area 1/2 + 2 c (1 - ln(4 c)) for
    # 0 < c < 1/4.
    c = 0.03
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    values = (square[:, 0] - 0.5) * (square[:, 1] - 0.5) - c
    exact = 0.5 + 2.0 * c * (1.0 - math.log(4.0 * c))
    assert ver.liquid_area(square, np.array([[0, 1, 2, 3]]), values) == pytest.approx(exact, rel=1e-13)
    # The protocol's initial level set: a zero-mean cosine, so the Q1 area is L * H0.
    k = math.pi
    phi = points[:, 1] - gen.MEAN_DEPTH - gen.AMPLITUDE * np.cos(k * points[:, 0])
    assert ver.liquid_area(points, quads, phi) == pytest.approx(gen.MEAN_DEPTH, rel=1e-14)
    # A cell that is not a parallelogram is refused.
    bent = square.copy()
    bent[2] = [1.2, 1.1]
    with pytest.raises(ver.DataError, match="parallelograms"):
        ver.liquid_area(bent, np.array([[0, 1, 2, 3]]), values)


def test_quad4_interface_points_and_probe():
    points, quads, _, _ = gen.structured_quad_mesh(32)
    points = points[:, :2]
    k = math.pi
    a = 0.004
    phi = points[:, 1] - gen.MEAN_DEPTH - a * np.cos(k * points[:, 0])
    iface = ver.interface_points(points, quads, phi)
    # One crossing per vertical mesh line: the surface band holds no vertex row.
    assert len(iface) == 33
    np.testing.assert_allclose(np.sort(iface[:, 0]), np.linspace(0.0, 1.0, 33), atol=1e-15)
    coef = ver.modal_coefficients(iface, k)
    assert coef[1] == pytest.approx(a, rel=1e-12)
    assert ver.probe_elevation(points, phi, 0.0, 1 / 32) == pytest.approx(gen.MEAN_DEPTH + a, abs=1e-15)


def test_quad4_study_is_gated_with_the_frozen_criteria(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    runs = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, element="Quad4")
    assert ver.main([*runs, "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    (group,) = report["groups"]
    assert group["element"] == "Quad4" and group["protocol"]
    assert all(r["element"] == "Quad4" for r in group["runs"])
    assert group["time_study"]["observed_temporal_order"] == pytest.approx(2.0, abs=1e-3)
    spatial = {r["level"]: r for r in group["runs"] if r["steps_per_period"] == 128}
    assert spatial[64]["frequency_spatial_signed_error"] == pytest.approx(2.5e-4, rel=1e-3)
    assert spatial[64]["damping_rate_over_reference"] == pytest.approx(1.0, abs=1e-4)
    assert spatial[64]["liquid_area_relative_drift_max"] < 1e-12
    text = capsys.readouterr().out
    assert "== Quad4, level-set velocity pde_harmonic_monolithic" in text and "[PROTOCOL]" in text
    assert "[PASS] frequency" in text and "[PASS] damping" in text and "[PASS] volume_drift" in text


def test_each_element_is_its_own_gated_study(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    triangles = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4})
    quads = study({16: 8e-2, 32: 4e-2, 64: 2e-2}, element="Quad4")
    assert ver.main([*triangles, *quads, "--json", str(out)]) == 1
    groups = {g["element"]: g for g in json.loads(out.read_text())["groups"]}
    assert groups["Triangle3"]["protocol"] and groups["Quad4"]["protocol"]
    assert all(v["passed"] for v in groups["Triangle3"]["criteria"])
    frequency = next(v for v in groups["Quad4"]["criteria"] if v["id"] == "frequency")
    assert not frequency["passed"] and "L/h=64: 0.02 > 0.01" in frequency["details"]
    text = capsys.readouterr().out
    assert text.index("== Triangle3,") < text.index("== Quad4,")
    # A protocol without the elements list gates Triangle3 only, as before.
    tolerances = json.loads((ver.HERE / "tolerances.json").read_text())
    assert tolerances["protocol"]["elements"] == ["Triangle3", "Quad4"]
    del tolerances["protocol"]["elements"]
    legacy = tmp_path / "triangles_only.json"
    legacy.write_text(json.dumps(tolerances))
    assert ver.main([*triangles, *quads, "--tolerances", str(legacy)]) == 0
    assert "== Quad4, level-set velocity pde_harmonic_monolithic, H0 = 0.5078125  [comparison, not gated]" \
        in capsys.readouterr().out


def test_a_run_read_as_the_wrong_element_is_refused(tmp_path, capsys):
    pytest.importorskip("pyvista")
    run = tmp_path / "q"
    write_synthetic_run(run, 16, 0.0, element="Quad4")
    case = json.loads((run / "case.json").read_text())
    case["element"] = "Triangle3"
    (run / "case.json").write_text(json.dumps(case))
    assert ver.main([str(run)]) == 2
    assert "expected a pure Triangle3 mesh" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Carried material interface (owner decision OD-FV2D-2 (a)): the material part
# ---------------------------------------------------------------------------
def test_material_measures_are_the_exact_segment_integrals_of_the_interface():
    # A kinked polyline over the tank, triangulated with T junctions and mixed
    # orientation: the area is the trapezoid sum, and the modal amplitude is
    # (2/L) times the exact integral of y cos(k x) dx along the polyline.
    k, length = math.pi, 1.0
    x = np.concatenate([[0.0], np.sort(np.random.default_rng(7).uniform(0.0, 1.0, 37)), [1.0]])
    y = gen.MEAN_DEPTH + 0.004 * np.cos(k * x) + 1e-5 * np.where(np.arange(len(x)) % 2, 1.0, -1.0)
    points, tris = slab_material(x, y)
    area, moment = ver.material_measures(points, tris, k)
    assert area == pytest.approx(float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)), rel=1e-14)
    a1 = ver.modal_amplitude_of_region(moment, length, k)
    assert a1 == pytest.approx(2.0 / length * polyline_cos_integral(x, y, k), rel=1e-12)
    # The same region listed counterclockwise throughout gives the same numbers.
    same = ver.material_measures(*slab_material(x, y, clockwise_every=0), k)
    assert same == pytest.approx((area, moment), rel=1e-14)
    # The probe is the polyline's end on the wall, across the T junction there.
    assert ver.material_probe_elevation(points, tris, 0.0, 1 / 16) == y[0]
    assert ver.material_probe_elevation(points, tris, 1.0, 1 / 16) == y[-1]
    # The lowest piece of material on the line counts, not a drop above it.
    drop = np.array([[0.0, y[0] + 0.05], [0.01, y[0] + 0.055], [0.0, y[0] + 0.06]])
    with_drop = np.vstack([points, drop]), np.vstack([tris, len(points) + np.arange(3)[None, :]])
    assert ver.material_probe_elevation(*with_drop, 0.0, 1 / 16) == y[0]
    # A gap below the T junction would split the wall column; none is merged away.
    split = points.copy()
    split[tris[0], 1] = np.where(split[tris[0], 1] > 0.0, 0.25 * y[0], 0.0)
    assert ver.material_probe_elevation(split, tris, 0.0, 1 / 16) == pytest.approx(0.25 * y[0])
    with pytest.raises(ver.DataError, match="no carried material on the probe line"):
        ver.material_probe_elevation(points, tris, 0.5 * (x[3] + x[4]), 1 / 16)


def test_carried_initial_contour_reads_like_the_material():
    # At t = 0 a carried run is read from the zero contour of the sampled
    # initial level set with the same exact integrals: on the structured mesh
    # that contour is the polyline through the vertical mesh lines.
    points, tris, _, _ = gen.structured_triangle_mesh(16)
    points = points[:, :2]
    phi = gen.initial_fields(points, math.pi)["phi"]
    area, moment = ver.exact_liquid_measures(points, tris, phi, math.pi)
    x = np.linspace(0.0, 1.0, 17)
    y = gen.MEAN_DEPTH + gen.AMPLITUDE * np.cos(math.pi * x)
    assert area == pytest.approx(ver.liquid_area(points, tris, phi), rel=1e-14)
    assert ver.modal_amplitude_of_region(moment, 1.0, math.pi) == pytest.approx(
        2.0 * polyline_cos_integral(x, y, math.pi), rel=1e-12)


def test_velocity_must_be_finite_at_liquid_vertices_only(tmp_path):
    pytest.importorskip("pyvista")
    case = gen.generate(16, tmp_path / "c")
    points, tris, _, _ = gen.background_mesh(16)
    phi = points[:, 1] - case["mean_depth"]
    velocity = np.zeros((len(phi), 3))
    velocity[phi > 0.0] = np.nan               # no value outside the material, as a carried run writes

    def written(name, values, level_set):
        gen.write_vtu(tmp_path / name, points, tris,
                      {"phi": ("Float64", level_set), "Velocity": ("Float64", values)}, {})
        return tmp_path / name

    snap = ver.read_snapshot(written("dry_nan.vtu", velocity, phi), case)
    assert np.isnan(snap["velocity"][phi > 0.0]).all() and np.isfinite(snap["velocity"][phi < 0.0]).all()
    wet = velocity.copy()
    wet[np.argmin(phi)] = np.nan
    with pytest.raises(ver.DataError, match="non-finite values in velocity at liquid vertices"):
        ver.read_snapshot(written("wet_nan.vtu", wet, phi), case)
    level_set = phi.copy()
    level_set[np.argmax(phi)] = np.nan
    with pytest.raises(ver.DataError, match="non-finite values in phi"):
        ver.read_snapshot(written("phi_nan.vtu", np.zeros_like(velocity), level_set), case)


def test_series_reads_one_part_of_the_collection(tmp_path):
    case = {"dt": 0.5}
    entries = "".join(f'<DataSet timestep="{t:.16f}" group="" part="{part}" '
                      f'file="result_{i:03d}{suffix}.vtu"/>'
                      for i, t in ((1, 0.5), (2, 1.0)) for part, suffix in (("0", ""), ("1", "_material")))
    (tmp_path / "result.pvd").write_text('<?xml version="1.0"?>\n<VTKFile type="Collection"><Collection>'
                                         + entries + "</Collection></VTKFile>\n")
    assert [p.name for _, p in ver.output_series(tmp_path, case)] == ["result_001.vtu", "result_002.vtu"]
    assert [p.name for _, p in ver.output_series(tmp_path, case, ver.MATERIAL_PART)] == [
        "result_001_material.vtu", "result_002_material.vtu"]
    # Without the collection the file names give the same two series.
    (tmp_path / "result.pvd").unlink()
    for name in ("result_001.vtu", "result_001_material.vtu", "result_002.pvtu", "result_002_material.pvtu"):
        (tmp_path / name).write_text("")
    assert [(t, p.name) for t, p in ver.output_series(tmp_path, case)] == [
        (0.5, "result_001.vtu"), (1.0, "result_002.pvtu")]
    assert [(t, p.name) for t, p in ver.output_series(tmp_path, case, ver.MATERIAL_PART)] == [
        (0.5, "result_001_material.vtu"), (1.0, "result_002_material.pvtu")]


def test_a_deck_carries_the_material_interface_by_its_key(tmp_path):
    gen.generate(16, tmp_path / "p")
    assert not ver.carries_material_interface(tmp_path / "p")
    gen.generate(16, tmp_path / "c")
    carried_deck(tmp_path / "c")
    assert ver.carries_material_interface(tmp_path / "c")
    text = (tmp_path / "c/solver.xml").read_text()
    (tmp_path / "c/solver.xml").write_text(text.replace(
        "<Carry_material_interface>true<", "<Carry_material_interface> 1 <"))
    assert ver.carries_material_interface(tmp_path / "c")
    (tmp_path / "c/solver.xml").write_text(text.replace(
        "<Carry_material_interface>true<", "<Carry_material_interface>false<"))
    assert not ver.carries_material_interface(tmp_path / "c")
    assert not ver.carries_material_interface(tmp_path / "missing")


def test_carried_study_is_read_from_the_material_and_gated(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    runs = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, carried=True)
    assert ver.main([*runs, "--json", str(out)]) == 0
    (group,) = json.loads(out.read_text())["groups"]
    assert group["protocol"] and group["interface_reading"] == ver.CARRIED_READING
    assert all(r["interface_reading"] == ver.CARRIED_READING for r in group["runs"])
    assert group["time_study"]["observed_temporal_order"] == pytest.approx(2.0, abs=1e-3)
    spatial = {r["level"]: r for r in group["runs"] if r["steps_per_period"] == 128}
    assert spatial[16]["frequency_spatial_signed_error"] == pytest.approx(4e-3, rel=1e-4)
    assert spatial[64]["frequency_spatial_signed_error"] == pytest.approx(2.5e-4, rel=1e-3)
    assert spatial[64]["damping_rate_over_reference"] == pytest.approx(1.0, abs=1e-4)
    # The material carries the wave and the initial contour its amplitude; the
    # background phi carries 1.5 times the wave, which this reading ignores.
    # The modal amplitude of the material is that of its polyline through the
    # mesh lines, the exact projection of the linear interpolant of cos(k x).
    for level, r in spatial.items():
        x = np.linspace(0.0, 1.0, level + 1)
        projection = 2.0 * polyline_cos_integral(x, np.cos(math.pi * x), math.pi)
        assert r["fit_amplitude_over_initial"] == pytest.approx(projection, rel=1e-8)
        assert r["probe_fit_amplitude_over_initial"] == pytest.approx(1.0, rel=1e-8)
        assert r["liquid_area_relative_drift_max"] < 1e-13
    text = capsys.readouterr().out
    assert "H0 = 0.5078125, carried material interface  [PROTOCOL]" in text
    assert "[PASS] frequency" in text and "[PASS] damping" in text and "[PASS] volume_drift" in text
    # The same files read through phi_h alone see the wave 1.5 times larger.
    run = tmp_path / "run"
    write_synthetic_run(run, 16, 0.0, carried=True)
    carried = ver.analyse_run(run)
    (run / "solver.xml").write_text((run / "solver.xml").read_text().replace(
        "<Carry_material_interface>true</Carry_material_interface>", ""))
    level_set = ver.analyse_run(run)
    assert level_set["interface_reading"] == ver.LEVEL_SET_READING
    a_carried = np.asarray(carried["history"]["modal_amplitude"][1:])
    a_level_set = np.asarray(level_set["history"]["modal_amplitude"][1:])
    peak = np.argmax(np.abs(a_carried))
    assert a_level_set[peak] / a_carried[peak] == pytest.approx(1.5, rel=1e-2)


def test_carried_runs_are_their_own_gated_study(study, tmp_path, capsys):
    out = tmp_path / "report.json"
    level_set = study({16: 4e-3, 32: 1e-3, 64: 2.5e-4})
    carried = study({16: 8e-2, 32: 4e-2, 64: 2e-2}, carried=True)
    assert ver.main([*level_set, *carried, "--json", str(out)]) == 1
    groups = {g["interface_reading"]: g for g in json.loads(out.read_text())["groups"]}
    assert groups[ver.LEVEL_SET_READING]["protocol"] and groups[ver.CARRIED_READING]["protocol"]
    assert all(v["passed"] for v in groups[ver.LEVEL_SET_READING]["criteria"])
    frequency = next(v for v in groups[ver.CARRIED_READING]["criteria"] if v["id"] == "frequency")
    assert not frequency["passed"] and "L/h=64: 0.02 > 0.01" in frequency["details"]
    text = capsys.readouterr().out
    assert text.index("H0 = 0.5078125  [PROTOCOL]") < text.index("carried material interface  [PROTOCOL]")
    # The area criterion reads the material too.
    assert ver.main(study({16: 4e-3, 32: 1e-3, 64: 2.5e-4}, carried=True, area_leak=1e-5)) == 1
    assert "[FAIL] volume_drift" in capsys.readouterr().out


def test_a_carried_run_needs_its_material_part(tmp_path, capsys):
    pytest.importorskip("pyvista")
    run = tmp_path / "c"
    write_synthetic_run(run, 16, 0.0, carried=True)
    pvd = (run / "result.pvd").read_text()
    (run / "result.pvd").write_text(pvd.replace('part="1" file="result_007_material.vtu"/>',
                                                'part="2" file="x"/>'))
    assert ver.main([str(run)]) == 2
    assert "carried material part is not written at every output" in capsys.readouterr().err
    (run / "result.pvd").write_text(pvd)
    (run / "result_007_material.vtu").unlink()
    assert ver.main([str(run)]) == 2
    assert "missing output file" in capsys.readouterr().err
