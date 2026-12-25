import argparse
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


def _load_smoke_module():
    repo = Path(__file__).resolve().parents[1]
    script = (
        repo
        / "tests"
        / "cases"
        / "fluid"
        / "open_vessel_free_surface"
        / "run_test05_velocity_growth_smoke.py"
    )
    spec = importlib.util.spec_from_file_location(
        "run_test05_velocity_growth_smoke", script
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_validation_mesh_generator():
    repo = Path(__file__).resolve().parents[1]
    script = (
        repo
        / "tests"
        / "cases"
        / "fluid"
        / "open_vessel_free_surface"
        / "generate_validation_meshes.py"
    )
    name = "generate_open_vessel_validation_meshes_for_tests"
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_dry_bed_pressure_is_signed_vertical_continuation_independent_of_gate_side():
    generator = _load_validation_mesh_generator()
    gate_x = 1.2
    height = 0.55
    points = generator.np.asarray([
        [gate_x - 0.1, height - 0.02, 0.0],
        [gate_x + 0.1, height - 0.02, 0.0],
        [gate_x - 0.1, height, 0.0],
        [gate_x + 0.1, height + 0.02, 0.0],
    ])

    pressure = generator.dam_break_dry_bed_column_pressure(
        points, gate_x=gate_x, dam_height=height)
    scale = generator.WATER_DENSITY * generator.GRAVITY

    assert generator.np.allclose(pressure, scale * (height - points[:, 1]))
    assert pressure[0] == pressure[1]
    assert pressure[2] == 0.0
    assert pressure[3] < 0.0


def test_wet_bed_pressure_uses_each_local_surface_with_negative_cut_support_values():
    generator = _load_validation_mesh_generator()
    gate_x = 0.6
    dam_height = 0.30
    wet_depth = 0.038
    points = generator.np.asarray([
        [gate_x - 0.01, dam_height - 0.01, 0.0],
        [gate_x - 0.01, dam_height + 0.01, 0.0],
        [gate_x + 0.01, wet_depth - 0.01, 0.0],
        [gate_x + 0.01, wet_depth + 0.01, 0.0],
    ])

    pressure = generator.dam_break_wet_bed_pressure(
        points,
        gate_x=gate_x,
        dam_height=dam_height,
        wet_depth=wet_depth,
    )
    scale = generator.WATER_DENSITY * generator.GRAVITY
    expected = scale * generator.np.asarray([0.01, -0.01, 0.01, -0.01])

    assert generator.np.allclose(pressure, expected)
    assert pressure[1] < 0.0
    assert pressure[3] < 0.0


def test_validation_solver_generator_preserves_mesh_ghost_layers():
    generator = _load_validation_mesh_generator()
    with tempfile.TemporaryDirectory() as temp_dir:
        case_dir = Path(temp_dir)
        generator.write_solver_xml(
            case_dir,
            mesh_path="mesh/background/mesh-complete.mesh.vtu",
            faces=["wall_top"],
            fitted=False,
            fill_height=0.1,
            time_step=0.001,
            time_steps=1,
            ghost_layers=3,
            level_set_outflow_faces=["wall_top"],
        )

        root = ET.parse(case_dir / "solver.xml").getroot()
        mesh = root.find("Add_mesh")
        assert mesh is not None
        assert mesh.findtext("Ghost_layers") == "3"
        level_set = next(
            equation
            for equation in root.findall("Add_equation")
            if equation.get("type") == "level_set"
        )
        # The bound-preserving limiter was retired (decision D51); the
        # generator no longer writes its keys at all.
        assert level_set.find("Enable_bound_preserving_limiter") is None
        assert level_set.find("Bound_preserving_bound_tolerance") is None
        assert level_set.find("Bound_preserving_sign_tolerance") is None
        top = next(
            bc
            for bc in level_set.findall("Add_BC")
            if bc.get("name") == "wall_top"
        )
        assert top.findtext("Type") == "LevelSetOutflow"


def _small_box_grid(generator):
    import numpy as np

    coords = np.linspace(0.0, 1.0, 4)
    return generator.structured_tet_grid(coords, coords, coords)


def test_validation_generator_rejects_overlapping_face_files(tmp_path):
    # Decision D35: the centroid selection with a 0.35 h tolerance also picks
    # the faces of the adjacent plane at the box edges; such face files share
    # boundary faces and fail closed unless the legacy opt-out is given.
    generator = _load_validation_mesh_generator()
    grid = _small_box_grid(generator)
    box = generator.Box(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    h = 1.0 / 3.0
    specs = generator.surface_specs_for_box(box, 0.35 * h, fitted=True)

    surface_dir = tmp_path / "mesh-surfaces"
    with pytest.raises(RuntimeError) as error:
        generator.write_surfaces(grid, specs, surface_dir)
    message = str(error.value)
    assert "face files overlap" in message
    assert "wall_left.vtp, wall_bottom.vtp" in message
    assert "GlobalNodeID" in message
    assert "--allow-overlapping-face-files" in message
    assert not list(surface_dir.glob("*.vtp"))

    with pytest.warns(UserWarning, match="face files overlap"):
        generator.write_surfaces(
            grid, specs, surface_dir, allow_overlapping_face_files=True)
    assert sorted(path.stem for path in surface_dir.glob("*.vtp")) == sorted(
        spec.name for spec in specs)


def test_validation_generator_accepts_disjoint_face_files(tmp_path):
    import warnings

    generator = _load_validation_mesh_generator()
    grid = _small_box_grid(generator)
    h = 1.0 / 3.0
    specs = [
        generator.SurfaceSpec("wall_left", generator.plane_predicate(0, 0.0, 0.01 * h)),
        generator.SurfaceSpec("wall_right", generator.plane_predicate(0, 1.0, 0.01 * h)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        generator.write_surfaces(grid, specs, tmp_path)
    assert sorted(path.stem for path in tmp_path.glob("*.vtp")) == [
        "wall_left", "wall_right"]


def test_validation_solver_generator_declares_the_face_overlap_opt_out_only_for_legacy_decks(
        tmp_path):
    generator = _load_validation_mesh_generator()
    common = dict(
        mesh_path="mesh/background/mesh-complete.mesh.vtu",
        faces=["wall_top"],
        fitted=False,
        fill_height=0.1,
        time_step=0.001,
        time_steps=1,
    )
    default_dir = tmp_path / "default"
    legacy_dir = tmp_path / "legacy"
    default_dir.mkdir()
    legacy_dir.mkdir()
    generator.write_solver_xml(default_dir, **common)
    generator.write_solver_xml(legacy_dir, allow_overlapping_face_files=True, **common)

    default_text = (default_dir / "solver.xml").read_text()
    legacy_text = (legacy_dir / "solver.xml").read_text()
    assert "Allow_overlapping_face_files" not in default_text
    mesh = ET.parse(legacy_dir / "solver.xml").getroot().find("Add_mesh")
    assert mesh.findtext("Allow_overlapping_face_files") == "true"
    assert legacy_text.replace(
        "\n  <Allow_overlapping_face_files>true</Allow_overlapping_face_files>", "") == default_text


def test_validation_solver_generator_writes_the_triggered_redistancing_by_default(tmp_path):
    # Decision D39 (D35 item 1): the SPHERIC decks enable the triggered
    # interface-preserving redistancing with the reconciliation and the patch
    # bounds; off writes the same decks without that one line.
    generator = _load_validation_mesh_generator()
    assert generator.INTERFACE_PRESERVING_REDISTANCING is True
    common = dict(
        mesh_path="mesh/background/mesh-complete.mesh.vtu",
        faces=["wall_top"],
        fitted=False,
        fill_height=0.1,
        time_step=0.001,
        time_steps=1,
        level_set_maintenance=True,
    )
    on_dir, off_dir = tmp_path / "on", tmp_path / "off"
    on_dir.mkdir()
    off_dir.mkdir()
    generator.write_solver_xml(on_dir, interface_preserving_redistancing=True, **common)
    generator.write_solver_xml(off_dir, interface_preserving_redistancing=False, **common)
    key = "<Enable_interface_preserving_redistancing>true</Enable_interface_preserving_redistancing>"
    text_on = (on_dir / "solver.xml").read_text()
    text_off = (off_dir / "solver.xml").read_text()
    assert key in text_on and key not in text_off
    assert text_on.replace("\n  " + key, "") == text_off
    with pytest.raises(ValueError, match="part of the level-set maintenance"):
        generator.write_solver_xml(
            tmp_path, interface_preserving_redistancing=True,
            **{**common, "level_set_maintenance": False})
    assert "redistancing (D39)" in generator.level_set_protocol_note(True)
    assert "D39" not in generator.level_set_protocol_note(False)


def test_validation_generator_writes_free_slip_walls_by_default(tmp_path):
    # Decision D58: the SPHERIC decks fix only the normal velocity on every
    # wall, the obstacle included (one face file per obstacle plane);
    # "--wall-condition no-slip" writes no-slip walls.
    generator = _load_validation_mesh_generator()
    assert generator.SPHERIC_FREE_SLIP_WALLS is True
    assert generator.SPHERIC_3D_GHOST_LAYERS == 1 + 9 + 8
    assert generator.free_slip_effective_directions(
        ["wall_left", "wall_bottom", "wall_top"], 2) == {
            "wall_left": "1 0", "wall_bottom": "0 1", "wall_top": "0 1"}
    assert generator.free_slip_effective_directions(
        ["wall_back", "obstacle_xmax", "obstacle_top", "obstacle_zmin"], 3) == {
            "wall_back": "0 0 1", "obstacle_xmax": "1 0 0", "obstacle_top": "0 1 0",
            "obstacle_zmin": "0 0 1"}
    with pytest.raises(ValueError, match="no known normal axis"):
        generator.free_slip_effective_directions(["obstacle"], 3)
    with pytest.raises(ValueError, match="normal along axis 2 in 2D"):
        generator.free_slip_effective_directions(["wall_front"], 2)

    # The per-plane obstacle files cover the obstacle exactly once.
    grid = _small_box_grid(generator)
    obstacle = generator.Box(1.0 / 3.0, 2.0 / 3.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0)
    grid = generator.remove_cells_inside(grid, [obstacle])
    box = generator.Box(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    specs = generator.surface_specs_for_box(box, 1.0e-9, fitted=False, exact_planes=True)
    specs += generator.obstacle_plane_specs(obstacle, 1.0e-9)
    generator.write_surfaces(grid, specs, tmp_path, require_complete_coverage=True)
    assert sorted(path.stem for path in tmp_path.glob("obstacle_*.vtp")) == [
        "obstacle_top", "obstacle_xmax", "obstacle_xmin", "obstacle_zmax", "obstacle_zmin"]

    # write_solver_xml writes one free-slip condition per obstacle plane.
    common = dict(mesh_path="mesh/background/mesh-complete.mesh.vtu", fitted=False,
                  fill_height=0.1, time_step=0.001, time_steps=1, include_obstacle_bc=True)
    faces = [spec.name for spec in specs]
    slip_dir, noslip_dir = tmp_path / "slip", tmp_path / "noslip"
    slip_dir.mkdir()
    noslip_dir.mkdir()
    generator.write_solver_xml(
        slip_dir, faces=faces,
        wall_effective_directions=generator.free_slip_effective_directions(faces, 3), **common)
    generator.write_solver_xml(noslip_dir, faces=faces, **common)
    fluid = next(equation for equation in ET.parse(slip_dir / "solver.xml").getroot().findall("Add_equation")
                 if equation.get("type") == "fluid")
    directions = {bc.get("name"): bc.findtext("Effective_direction")
                  for bc in fluid.findall("Add_BC") if bc.findtext("Type") == "Dir"}
    assert directions == {
        "wall_left": "1 0 0", "wall_right": "1 0 0", "wall_bottom": "0 1 0",
        "wall_front": "0 0 1", "wall_back": "0 0 1",
        "obstacle_xmin": "1 0 0", "obstacle_xmax": "1 0 0", "obstacle_zmin": "0 0 1",
        "obstacle_zmax": "0 0 1", "obstacle_top": "0 1 0"}
    assert "Effective_direction" not in (noslip_dir / "solver.xml").read_text()


SPHERIC_UNFITTED_DECKS = {
    "spheric_test02_dambreak_obstacle": 3,
    "spheric_test05_wet_bed_d18": 2,
    "spheric_test05_wet_bed_d38": 2,
    "spheric_test10_lateral_water_1x": 3,
}


def _vtk_ascii_arrays(path):
    """The named ascii DataArrays of a VTK XML file, as integer lists."""
    arrays = {}
    for element in ET.parse(path).getroot().iter("DataArray"):
        name = element.get("Name")
        values = (element.text or "").split()
        if name in ("GlobalNodeID", "connectivity", "offsets", "types") and values:
            arrays.setdefault(name, [int(float(value)) for value in values])
    return arrays


def _vtk_points(path):
    """The point coordinates of an ascii VTK XML file."""
    import numpy as np

    element = ET.parse(path).getroot().find(".//Points/DataArray")
    return np.asarray([float(value) for value in element.text.split()]).reshape(-1, 3)


def _vtk_point_data(path, name):
    """A named ascii point-data array of a VTK XML file, one row per point."""
    import numpy as np

    element = ET.parse(path).getroot().find(f".//PointData/DataArray[@Name='{name}']")
    values = np.asarray([float(value) for value in element.text.split()])
    return values.reshape(-1, int(element.get("NumberOfComponents", "1")))


def _vtk_facets(arrays, global_ids=None):
    """The cells of a VTK XML file as sorted node tuples (global ids if given)."""
    connectivity, offsets = arrays["connectivity"], arrays["offsets"]
    start, facets = 0, []
    for end in offsets:
        nodes = connectivity[start:end]
        if global_ids is not None:
            nodes = [global_ids[node] for node in nodes]
        facets.append(tuple(sorted(nodes)))
        start = end
    return facets


@pytest.mark.parametrize("case_name", sorted(SPHERIC_UNFITTED_DECKS))
def test_spheric_unfitted_decks_have_disjoint_face_files(case_name):
    # The regenerated SPHERIC decks (M5): every boundary face of the mesh is in
    # exactly one face file, so no face takes another wall's condition, and
    # the decks do not declare the overlapping-face opt-out of D35.
    repo = Path(__file__).resolve().parents[1]
    case_dir = repo / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set" / case_name
    root = ET.parse(case_dir / "solver.xml").getroot()
    mesh = root.find("Add_mesh")
    assert mesh.find("Allow_overlapping_face_files") is None
    dimension = SPHERIC_UNFITTED_DECKS[case_name]
    assert root.find("GeneralSimulationParameters").findtext(
        "Number_of_spatial_dimensions") == str(dimension)

    owners = {}
    for face in mesh.findall("Add_face"):
        arrays = _vtk_ascii_arrays(case_dir / face.findtext("Face_file_path"))
        for facet in _vtk_facets(arrays, arrays["GlobalNodeID"]):
            owners.setdefault(facet, []).append(face.get("name"))
    shared = {facet: names for facet, names in owners.items() if len(names) > 1}
    assert not shared, f"{len(shared)} faces in more than one face file"

    cells = _vtk_facets(_vtk_ascii_arrays(case_dir / mesh.findtext("Mesh_file_path")))
    counts = {}
    for cell in cells:
        assert len(cell) == dimension + 1
        for skip in range(len(cell)):
            facet = cell[:skip] + cell[skip + 1:]
            counts[facet] = counts.get(facet, 0) + 1
    boundary = {facet for facet, count in counts.items() if count == 1}
    assert set(owners) == boundary


def test_flat_hydrostatic_deck_roots_every_cut_cell_in_an_uncut_active_neighbour():
    # The Quad4 flat hydrostatic deck, regenerated at 8 x 8 cells.  At 2 x 2
    # every active cell was cut, so small-cut aggregation had no uncut active
    # cell to root the cut cells in and refused the deck at setup.  The mesh
    # carries the analytic state of expected_results.json (phi = y - h,
    # p = rho g (h - y), zero velocity); the frozen tolerances are unchanged.
    import numpy as np

    case_dir = (Path(__file__).resolve().parents[1]
                / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set")
    expected = json.loads((case_dir / "expected_results.json").read_text())
    assert expected["analytic_solution"]["free_surface_height"] == 0.45
    assert expected["verification"]["suggested_tolerances"] == {
        "area_abs": 1.0e-5, "centroid_abs": 1.0e-5, "interface_height_abs": 1.0e-5,
        "pressure_wet_rms_abs": 5.0e-2, "pressure_wet_max_abs": 1.0e-1,
        "velocity_wet_max": 1.0e-12, "wet_volume_relative_drift": 1.0e-5}
    assert expected["mesh"]["cells"] == [8, 8]
    height = expected["analytic_solution"]["free_surface_height"]
    rho_g = expected["fluid"]["density"] * expected["fluid"]["gravity"]

    mesh = ET.parse(case_dir / "solver.xml").getroot().find("Add_mesh")
    mesh_path = case_dir / mesh.findtext("Mesh_file_path")
    arrays = _vtk_ascii_arrays(mesh_path)
    points = _vtk_points(mesh_path)
    assert arrays["GlobalNodeID"] == list(range(81))
    assert set(arrays["types"]) == {9} and len(arrays["types"]) == 64
    assert arrays["offsets"] == list(range(4, 257, 4))
    cells = np.asarray(arrays["connectivity"]).reshape(-1, 4)
    grid = np.linspace(0.0, 1.0, 9)
    np.testing.assert_array_equal(np.unique(points[:, 0]), grid)
    np.testing.assert_array_equal(np.unique(points[:, 1]), grid)

    y = points[:, 1]
    phi = _vtk_point_data(mesh_path, "phi")[:, 0]
    np.testing.assert_allclose(phi, y - height, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(_vtk_point_data(mesh_path, "Pressure")[:, 0], rho_g * (height - y),
                               rtol=1.0e-15, atol=0.0)
    assert not np.any(_vtk_point_data(mesh_path, "Velocity"))

    # LevelSetNegative is the active side: three uncut rows, the cut row above them.
    uncut_active = np.all(phi[cells] < 0.0, axis=1)
    cut = (phi[cells].min(axis=1) < 0.0) & (phi[cells].max(axis=1) > 0.0)
    assert (int(uncut_active.sum()), int(cut.sum())) == (24, 8)
    edges_of = [{tuple(sorted((int(cell[k]), int(cell[(k + 1) % 4])))) for k in range(4)}
                for cell in cells]
    roots = np.flatnonzero(uncut_active)
    for index in np.flatnonzero(cut):
        assert any(edges_of[index] & edges_of[root] for root in roots)

    # Every boundary edge is in exactly one face file, at the mesh's coordinates.
    counts = {}
    for edges in edges_of:
        for edge in edges:
            counts[edge] = counts.get(edge, 0) + 1
    owners = {}
    for face in mesh.findall("Add_face"):
        face_path = case_dir / face.findtext("Face_file_path")
        face_arrays = _vtk_ascii_arrays(face_path)
        np.testing.assert_array_equal(_vtk_points(face_path), points[face_arrays["GlobalNodeID"]])
        for edge in _vtk_facets(face_arrays, face_arrays["GlobalNodeID"]):
            owners.setdefault(edge, []).append(face.get("name"))
    assert all(len(names) == 1 for names in owners.values())
    assert set(owners) == {edge for edge, count in counts.items() if count == 1}


def test_tilt_settling_intercept_limit_admits_contact_points_held_at_the_no_slip_walls(tmp_path):
    # The square tank's walls are no-slip, so the contact points stay at the
    # fill height and the line fitted through the two wall roots cannot reach
    # the hydrostatic intercept.  A straight line of the kept area and slope s
    # has intercept error (s_eq - s)/2, so the settling profile's intercept
    # limit is that error at its own slope-progress limit; the equilibrium
    # companion keeps 0.02.  States are sampled at the deck's Q1 vertices and
    # read with the case's own verifier.
    pytest.importorskip("pyvista")
    import subprocess

    import numpy as np

    source = (Path(__file__).resolve().parents[1]
              / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/square_tank_tilt_settling")
    committed = json.loads((source / "expected_results.json").read_text())
    generated = {}
    for profile, args in (("settling", []), ("equilibrium", ["--initial-state", "equilibrium", "--time-steps", "5"])):
        case_dir = tmp_path / profile
        shutil.copytree(source, case_dir)
        subprocess.run([sys.executable, "generate_case.py", *args], cwd=case_dir, check=True,
                       capture_output=True)
        generated[profile] = json.loads((case_dir / "expected_results.json").read_text())
    settling, equilibrium = generated["settling"], generated["equilibrium"]
    assert settling["verification"]["profile"] == committed["verification"]["profile"] == "settling"
    assert equilibrium["verification"]["profile"] == "equilibrium"
    tolerances = committed["verification"]["suggested_tolerances"]
    assert settling["verification"]["suggested_tolerances"] == tolerances
    assert equilibrium["verification"]["suggested_tolerances"]["interface_intercept_abs"] == 2.0e-2
    line = committed["analytic_equilibrium"]["free_surface_line"]
    slope_eq, intercept_eq = line["slope"], line["intercept"]
    progress_min = tolerances["interface_slope_progress_min"]
    assert progress_min == 0.5
    assert tolerances["interface_intercept_abs"] == pytest.approx(0.5 * (1.0 - progress_min) * slope_eq,
                                                                  rel=1.0e-15)

    case_dir = tmp_path / "settling"
    spec = importlib.util.spec_from_file_location("square_tank_tilt_settling_verifier",
                                                  case_dir / "verify_expected_results.py")
    verifier = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = verifier  # the verifier's dataclasses look their module up
    spec.loader.exec_module(verifier)
    grid = verifier.pv.read(case_dir / "mesh/background/mesh-complete.mesh.vtu")
    points = np.asarray(grid.points)
    cells = verifier.quad_cells(grid)
    x, y = points[:, 0], points[:, 1]

    def intercept_error_and_progress(phi):
        crossings = verifier.edge_zero_crossings(points, phi, cells)
        slope, intercept = verifier.fit_interface_line(crossings)
        return abs(intercept - intercept_eq), verifier.slope_progress_fraction(slope, committed)

    # A straight line of the kept area at the slope-progress limit sits on the intercept limit.
    slope = progress_min * slope_eq
    error, progress = intercept_error_and_progress(y - (0.5 - 0.5 * slope + slope * x))
    assert progress == pytest.approx(progress_min, rel=1.0e-12)
    assert error == pytest.approx(tolerances["interface_intercept_abs"], rel=1.0e-12)
    # The hydrostatic surface with its two contact points held at the fill height fails the
    # former limit 0.02 and passes this one.
    held = y - (intercept_eq + slope_eq * x)
    wall = (x == 0.0) | (x == 1.0)
    held[wall] = y[wall] - 0.5
    error, progress = intercept_error_and_progress(held)
    assert 2.0e-2 < error < tolerances["interface_intercept_abs"]
    assert progress_min < progress < 1.0
    # The equilibrium itself is exact.
    error, progress = intercept_error_and_progress(y - (intercept_eq + slope_eq * x))
    assert error == pytest.approx(0.0, abs=1.0e-15)
    assert progress == pytest.approx(1.0, rel=1.0e-14)


def test_linear_sloshing_generator_writes_the_committed_deck(tmp_path):
    # The Quad4 sloshing refinement study regenerates this deck at 16, 32 and 64
    # cells, so the generator must write the committed deck's level-set method:
    # the Gravity_wave@1 profile's harmonic PDE extension of the fluid velocity,
    # not the fluid velocity itself (Velocity_source coupled_field), whose error
    # grows with refinement.  With the README's smoke override the generator
    # writes the committed solver.xml byte for byte.
    pytest.importorskip("pyvista")
    import subprocess

    source = (Path(__file__).resolve().parents[1]
              / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/linear_sloshing_2d")
    runs = {"smoke": ["--nx", "16", "--ny", "16", "--time-steps", "100", "--time-step", "0.00492423134627"],
            "n64": ["--nx", "64", "--ny", "64"]}
    decks = {}
    for name, args in runs.items():
        case_dir = tmp_path / name
        shutil.copytree(source, case_dir)
        subprocess.run([sys.executable, "generate_case.py", *args], cwd=case_dir, check=True,
                       capture_output=True)
        decks[name] = case_dir / "solver.xml"
    assert decks["smoke"].read_bytes() == (source / "solver.xml").read_bytes()
    root = ET.parse(decks["n64"]).getroot()
    level_set = root.find("Add_equation[@type='level_set']")
    assert level_set.find("Velocity_source") is None
    assert level_set.findtext("Enable_kinematic_reconciliation") == "false"
    assert root.find(".//Add_BC[@name='free_surface']").findtext("Free_surface_profile") == "Gravity_wave@1"
    assert root.findtext(".//Number_of_time_steps") == "240"


@pytest.mark.parametrize("case_name", sorted(SPHERIC_UNFITTED_DECKS))
def test_spheric_unfitted_decks_state_the_current_level_set_protocol(case_name):
    smoke = _load_smoke_module()
    solver_xml = (
        smoke.ROOT
        / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set"
        / case_name
        / "solver.xml"
    )
    # The decks name the Gravity_wave method profile (decision D47, P4); with
    # it they state the PDE extension (D55) and the accepted-step maintenance
    # of the M1-M4 protocols (D14, D21, D39).
    explicit = ET.fromstring(smoke._profile_decks().explicit_form(solver_xml.read_text()))
    assert "<Free_surface_profile>Gravity_wave@1</Free_surface_profile>" in solver_xml.read_text()
    level_set = smoke.level_set_equation(explicit)
    assert level_set.findtext("Advection_velocity_extension_method") == "pde_harmonic"
    assert level_set.findtext("Advection_velocity_extension_coupling") == "monolithic"
    assert level_set.findtext("Enable_kinematic_reconciliation") == "true"
    assert level_set.findtext("Enable_sign_definite_patch_bounds") == "true"
    assert level_set.findtext("Enable_interface_preserving_redistancing") == "true"

    import numpy as np

    # Free-slip walls (D58): every velocity Dirichlet condition is a zero
    # condition on a planar face file that fixes only the component along the
    # face normal; the Test 02 obstacle is one face file per plane.
    root = ET.parse(solver_xml).getroot()
    case_dir = solver_xml.parent
    dimension = SPHERIC_UNFITTED_DECKS[case_name]
    # The 3D decks carry the halo of the small-cut aggregation stencil at the
    # root-path guard 8: 1 + S + 8 layers, 18 for vertex-star depths S up to 9.
    # The 2D decks leave it to the solver, whose 2D value covers the guard.
    mesh = root.find("Add_mesh")
    assert mesh.findtext("Ghost_layers") == ("18" if dimension == 3 else None)
    face_files = {face.get("name"): face.findtext("Face_file_path")
                  for face in root.find("Add_mesh").findall("Add_face")}
    fluid = next(equation for equation in root.findall("Add_equation")
                 if equation.get("type") == "fluid")
    walls = [bc for bc in fluid.findall("Add_BC") if bc.findtext("Type") == "Dir"]
    assert walls
    if case_name == "spheric_test02_dambreak_obstacle":
        assert "obstacle" not in face_files
        assert {bc.get("name") for bc in walls} >= {
            "obstacle_xmin", "obstacle_xmax", "obstacle_zmin", "obstacle_zmax", "obstacle_top"}
    for bc in walls:
        assert float(bc.findtext("Value")) == 0.0
        points = _vtk_points(case_dir / face_files[bc.get("name")])[:, :dimension]
        constant = [axis for axis in range(dimension) if np.ptp(points[:, axis]) == 0.0]
        assert len(constant) == 1, bc.get("name")
        mask = ["1" if axis == constant[0] else "0" for axis in range(dimension)]
        assert bc.findtext("Effective_direction") == " ".join(mask), bc.get("name")
    # The retired algorithms (D47, D51, D55) are not mentioned at all.
    retired = ("Enable_bound_preserving_limiter", "Bound_preserving_",
               "Enable_reinitialization", "Reinitialization_",
               "Enable_volume_correction", "Volume_correction_",
               "Enable_discontinuity_capturing", "Discontinuity_capturing_",
               "Use_wet_extension_advection_velocity", "Wet_extension_")
    assert not [child.tag for child in level_set if child.tag.startswith(retired)]


def _linear_solver(element):
    """An LS element as (type, backend, preconditioner, {other keys})."""
    algebra = element.find("Linear_algebra")
    return (element.get("type"), algebra.get("type"), algebra.findtext("Preconditioner").strip(),
            {child.tag: child.text.strip() for child in element if child.tag != "Linear_algebra"})


def _fluid_linear_solver(root):
    fluid = next(equation for equation in root.findall("Add_equation")
                 if equation.get("type") == "fluid")
    return _linear_solver(fluid.find("LS"))


FREE_SURFACE_FSILS_GMRES_SOLVER = ("GMRES", "fsils", "rcs", {
    "Max_iterations": "100", "Krylov_space_dimension": "50",
    "Tolerance": "1.0e-8", "Absolute_tolerance": "1.0e-10"})
# The free-surface benchmark generators' block (fsils_gmres_block): the same
# solver with the aggregation multigrid as right preconditioner (OD-P7-1 (a),
# which set it for the benchmark generators only).
BENCHMARK_FSILS_GMRES_SOLVER = FREE_SURFACE_FSILS_GMRES_SOLVER[:3] + (
    {**FREE_SURFACE_FSILS_GMRES_SOLVER[3], "Right_preconditioner": "amg"},)


@pytest.mark.parametrize("case_name", sorted(SPHERIC_UNFITTED_DECKS))
def test_spheric_unfitted_decks_use_the_fsils_gmres_fluid_solver(case_name):
    # Decision D64 item 1: FSILS GMRES runs on any number of ranks; the serial
    # Eigen direct solver is refused above one rank.
    repo = Path(__file__).resolve().parents[1]
    solver_xml = (repo / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set"
                  / case_name / "solver.xml")
    assert _fluid_linear_solver(ET.parse(solver_xml).getroot()) == FREE_SURFACE_FSILS_GMRES_SOLVER


def test_validation_generator_writes_the_fsils_gmres_fluid_solver_by_default(tmp_path):
    # Decision D64 item 1: the SPHERIC decks take the fluid solver settings of
    # the other FSILS free-surface decks (the benchmark generators' block)
    # but for its right preconditioner, which OD-P7-1 (a) added to the
    # benchmark generators only; "--fluid-solver eigen_direct" writes the
    # serial Eigen direct solver of the earlier decks, with the same Newton
    # controls.
    generator = _load_validation_mesh_generator()
    assert generator.SPHERIC_FLUID_SOLVER == "fsils_gmres"
    benchmark = Path(__file__).resolve().parent / "cases/fluid/free_surface_benchmarks/static_drop_2d"
    spec = importlib.util.spec_from_file_location("static_drop_2d_generate_case_for_spheric",
                                                  benchmark / "generate_case.py")
    static_drop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(static_drop)
    assert _linear_solver(ET.fromstring(static_drop.fsils_gmres_block())) == \
        BENCHMARK_FSILS_GMRES_SOLVER

    common = dict(mesh_path="mesh/background/mesh-complete.mesh.vtu", faces=["wall_top"],
                  fitted=False, fill_height=0.1, time_step=0.001, time_steps=1,
                  level_set_outflow_faces=["wall_top"])
    texts = {}
    for solver in generator.SPHERIC_FLUID_SOLVERS:
        case_dir = tmp_path / solver
        case_dir.mkdir()
        generator.write_solver_xml(case_dir, spheric_fluid_solver=solver, **common)
        texts[solver] = (case_dir / "solver.xml").read_text()
    roots = {solver: ET.fromstring(text) for solver, text in texts.items()}
    assert _fluid_linear_solver(roots["fsils_gmres"]) == FREE_SURFACE_FSILS_GMRES_SOLVER
    assert _fluid_linear_solver(roots["eigen_direct"]) == ("Direct", "eigen", "none", {
        "Max_iterations": "100", "Krylov_space_dimension": "80",
        "Tolerance": "1.0e-4", "Absolute_tolerance": "1.0e-4"})

    # Only the fluid LS element differs.
    def without_fluid_solver(text):
        start = text.index('<Add_equation type="fluid">')
        begin = text.index("<LS ", start)
        return text[:begin] + text[text.index("</LS>", begin):]

    assert without_fluid_solver(texts["fsils_gmres"]) == without_fluid_solver(texts["eigen_direct"])
    with pytest.raises(ValueError, match="spheric_fluid_solver must be one of"):
        generator.write_solver_xml(tmp_path, spheric_fluid_solver="fsils_direct", **common)


def _profile_args():
    defaults = {
        "high_order_3d_benchmark_profile_qualification": True,
        "high_order_mpi_motion_smoke": False,
        "high_order_curved_3d_simplex_smoke": False,
        "case": None,
        "steps": None,
        "timeout_seconds": None,
        "max_solver_elapsed_seconds_per_accepted_step": None,
        "fsils_matrix_diagnostics_every_n": None,
        "fsils_matrix_diagnostics_max_records": None,
        "implicit_cut_quadrature_backend": None,
        "expect_selected_implicit_cut_quadrature_backend": None,
        "linear_algebra_backend": None,
        "linear_preconditioner": None,
        "linear_solver_type": None,
        "linear_relative_tolerance": None,
        "linear_absolute_tolerance": None,
        "ns_gm_max_iterations": None,
        "ns_cg_max_iterations": None,
        "ns_gm_tolerance": None,
        "ns_cg_tolerance": None,
        "adaptive_time_loop_min_dt": None,
        "adaptive_time_loop_max_dt": None,
        "adaptive_time_loop_max_retries": None,
        "adaptive_time_loop_decrease_factor": None,
        "adaptive_time_loop_increase_factor": None,
        "adaptive_time_loop_target_newton_iterations": None,
        "adaptive_time_loop_max_steps_multiplier": None,
        "newton_line_search_max_iterations": None,
        "max_fsils_matrix_missing_diag": None,
        "max_fsils_matrix_duplicate_diag_entries": None,
        "max_fsils_matrix_duplicate_diag_rows": None,
        "max_fsils_matrix_nonfinite_entries": None,
        "max_diagnostic_implicit_cut_fallback_cells": None,
        "min_diagnostic_achieved_interface_quadrature_order": None,
        "min_diagnostic_achieved_volume_quadrature_order": None,
        "max_diagnostic_assembly_timings_per_step": None,
        "max_diagnostic_extra_assembly_timings_per_step": None,
        "max_diagnostic_cut_context_rebuilds_per_step": None,
        "max_diagnostic_generated_cell_cache_full_miss_rebuilds": None,
        "max_diagnostic_process_rss_kb": None,
        "max_diagnostic_process_rss_growth_kb": None,
        "max_diagnostic_process_basis_cache_entries": None,
        "max_diagnostic_process_basis_cache_entry_growth": None,
        "max_time_loop_nonlinear_iterations_per_step": None,
        "max_time_loop_linear_iterations_per_step": None,
        "min_reference_profile_coverage": None,
        "min_reference_profile_direct_coverage": None,
        "max_reference_profile_rmse": None,
        "max_reference_profile_mae": None,
        "max_reference_profile_max_abs_error": None,
        "reference_profile_elevated_front_clearance": None,
        "max_reference_profile_elevated_front_lag": None,
    }
    return argparse.Namespace(**defaults)


def test_profile_qualification_defaults_include_memory_budgets():
    smoke = _load_smoke_module()
    args = _profile_args()

    smoke.apply_high_order_3d_benchmark_profile_qualification_defaults(args)

    assert args.require_process_memory_diagnostics is True
    assert args.max_diagnostic_process_rss_kb == 1_000_000.0
    assert args.max_diagnostic_process_rss_growth_kb == 650_000.0
    assert args.max_diagnostic_process_basis_cache_entries == 32
    assert args.max_diagnostic_process_basis_cache_entry_growth == 32
    assert args.max_fsils_matrix_duplicate_diag_entries == 0
    assert args.max_fsils_matrix_duplicate_diag_rows == 0
    assert args.adaptive_time_loop_min_dt == 1.5625e-5
    assert args.adaptive_time_loop_max_steps_multiplier == 64
    assert args.linear_relative_tolerance == 1.0e-10
    assert args.linear_absolute_tolerance == 1.0e-12


def _short_benchmark_args(*, smoke: bool, qualification: bool):
    return argparse.Namespace(
        high_order_3d_benchmark_smoke=smoke,
        high_order_3d_benchmark_qualification=qualification,
        high_order_3d_benchmark_profile_qualification=False,
        high_order_production_qualification=False,
        high_order_mpi_production_qualification=False,
        high_order_mpi_motion_smoke=False,
        high_order_curved_3d_simplex_smoke=False,
        case=None,
        steps=None,
        timeout_seconds=None,
        max_solver_elapsed_seconds_per_accepted_step=None,
        linear_algebra_backend=None,
        linear_preconditioner=None,
        linear_solver_type=None,
        ns_gm_max_iterations=None,
        ns_cg_max_iterations=None,
        ns_gm_tolerance=None,
        ns_cg_tolerance=None,
    )


@pytest.mark.parametrize(
    ("smoke_enabled", "qualification_enabled", "apply_defaults"),
    [
        (True, False, "apply_high_order_3d_benchmark_smoke_defaults"),
        (False, True, "apply_high_order_3d_benchmark_qualification_defaults"),
    ],
)
def test_short_benchmark_fsils_presets_select_supported_ns_method(
        smoke_enabled, qualification_enabled, apply_defaults):
    smoke = _load_smoke_module()
    args = _short_benchmark_args(
        smoke=smoke_enabled,
        qualification=qualification_enabled,
    )

    getattr(smoke, apply_defaults)(args)

    assert args.linear_algebra_backend == "fsils"
    assert args.linear_preconditioner == "fsils"
    assert args.linear_solver_type == "ns"
    assert args.ns_gm_max_iterations == 200
    assert args.ns_cg_max_iterations == 200
    assert args.ns_gm_tolerance == 1.0e-4
    assert args.ns_cg_tolerance == 1.0e-4


def test_solver_configuration_rejects_direct_method_with_fsils_backend():
    smoke = _load_smoke_module()
    source = (
        smoke.ROOT
        / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set"
        / "spheric_test05_wet_bed_d18/solver.xml"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        solver_xml = Path(temp_dir) / "solver.xml"
        shutil.copy2(source, solver_xml)

        with pytest.raises(ValueError, match="FSILS does not support.*Direct"):
            smoke.configure_solver(
                solver_xml,
                steps=1,
                linear_solver_type="direct",
                linear_algebra_backend="fsils",
                linear_preconditioner="fsils",
            )


def test_linear_solver_control_parser_accepts_krylov_space_dimension():
    smoke = _load_smoke_module()
    parser = argparse.ArgumentParser()
    smoke.add_linear_solver_control_arguments(parser)

    args = parser.parse_args([
        "--linear-solver-type", "gmres",
        "--linear-krylov-space-dimension", "37",
    ])

    assert args.linear_solver_type == "gmres"
    assert args.linear_krylov_space_dimension == 37


def test_solver_configuration_rewrites_only_fluid_krylov_controls():
    smoke = _load_smoke_module()
    source = (
        smoke.ROOT
        / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set"
        / "spheric_test05_wet_bed_d18/solver.xml"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        solver_xml = Path(temp_dir) / "solver.xml"
        shutil.copy2(source, solver_xml)
        before = smoke.ET.parse(solver_xml).getroot()
        level_set_krylov = (
            smoke.level_set_equation(before).find("LS").findtext(
                "Krylov_space_dimension")
        )

        smoke.configure_solver(
            solver_xml,
            steps=1,
            linear_solver_type="gmres",
            linear_algebra_backend="fsils",
            linear_preconditioner="rcs",
            linear_max_iterations=100,
            linear_krylov_space_dimension=37,
            linear_relative_tolerance=1.0e-8,
            linear_absolute_tolerance=1.0e-10,
            disable_cut_metadata_scale=True,
        )

        after = smoke.ET.parse(solver_xml).getroot()
        fluid_solver = smoke.navier_stokes_linear_solver(after)
        assert fluid_solver.attrib["type"] == "gmres"
        assert fluid_solver.findtext("Max_iterations") == "100"
        assert fluid_solver.findtext("Krylov_space_dimension") == "37"
        assert fluid_solver.findtext("Tolerance") == "1e-08"
        assert fluid_solver.findtext("Absolute_tolerance") == "1e-10"
        assert (
            smoke.level_set_equation(after).find("LS").findtext(
                "Krylov_space_dimension")
            == level_set_krylov
        )


def test_solver_configuration_writes_static_capillary_initializer_controls():
    smoke = _load_smoke_module()
    source = (
        smoke.ROOT
        / "tests/cases/fluid/open_vessel_free_surface/unfitted_level_set"
        / "spheric_test05_wet_bed_d18/solver.xml"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        solver_xml = Path(temp_dir) / "solver.xml"
        shutil.copy2(source, solver_xml)

        smoke.configure_solver(
            solver_xml,
            steps=1,
            disable_cut_metadata_scale=True,
            enable_static_capillary_equilibrium_initialization=True,
            static_capillary_volume_tolerance=1.0e-8,
            static_capillary_projected_gradient_tolerance=2.0e-7,
            static_capillary_pressure_representability_max_residual_norm=3.0e-6,
            static_capillary_pressure_representability_max_relative_distance=4.0e-5,
            static_capillary_physical_equilibrium_max_residual_norm=5.0e-4,
            static_capillary_constant_pressure_kkt_max_residual_norm=6.0e-3,
            static_capillary_constant_pressure_kkt_max_relative_distance=7.0e-2,
            static_capillary_max_iterations=83,
        )

        level_set = smoke.level_set_equation(
            smoke.ET.parse(solver_xml).getroot())
        assert level_set.findtext(
            "Enable_static_capillary_equilibrium_initialization") == "true"
        assert level_set.findtext("Static_capillary_volume_tolerance") == "1e-08"
        assert level_set.findtext(
            "Static_capillary_projected_gradient_tolerance") == "2e-07"
        assert level_set.findtext(
            "Static_capillary_pressure_representability_max_residual_norm"
        ) == "3e-06"
        assert level_set.findtext(
            "Static_capillary_pressure_representability_max_relative_distance"
        ) == "4e-05"
        assert level_set.findtext(
            "Static_capillary_physical_equilibrium_max_residual_norm"
        ) == "0.0005"
        assert level_set.findtext(
            "Static_capillary_constant_pressure_kkt_max_residual_norm"
        ) == "0.006"
        assert float(level_set.findtext(
            "Static_capillary_constant_pressure_kkt_max_relative_distance"
        )) == 0.07
        assert level_set.findtext("Static_capillary_max_iterations") == "83"


def test_high_order_motion_gates_default_advection_velocity_diagnostics():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        high_order_production_qualification=True,
        high_order_mpi_production_qualification=False,
        high_order_visible_motion_demo=False,
        high_order_mpi_motion_smoke=False,
        trace_level_set_advection_velocity=False,
        require_level_set_advection_velocity_diagnostics=False,
        advection_velocity_extension_method=None,
        expect_level_set_advection_velocity_extension_method=None,
        expect_level_set_advection_velocity_interface_sample_source=None,
    )

    smoke.apply_level_set_advection_velocity_diagnostic_gate_defaults(args)

    assert args.trace_level_set_advection_velocity is True
    assert args.require_level_set_advection_velocity_diagnostics is True
    assert (
        args.expect_level_set_advection_velocity_extension_method
        == "pde_harmonic"
    )
    assert args.expect_level_set_advection_velocity_interface_sample_source is None


def test_high_order_motion_advection_defaults_follow_requested_method():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        high_order_production_qualification=False,
        high_order_mpi_production_qualification=False,
        high_order_visible_motion_demo=True,
        high_order_mpi_motion_smoke=False,
        trace_level_set_advection_velocity=False,
        require_level_set_advection_velocity_diagnostics=False,
        advection_velocity_extension_method="pde_normal",
        expect_level_set_advection_velocity_extension_method=None,
        expect_level_set_advection_velocity_interface_sample_source=None,
    )

    smoke.apply_level_set_advection_velocity_diagnostic_gate_defaults(args)

    assert args.trace_level_set_advection_velocity is True
    assert args.require_level_set_advection_velocity_diagnostics is True
    assert (
        args.expect_level_set_advection_velocity_extension_method
        == "pde_normal"
    )
    assert args.expect_level_set_advection_velocity_interface_sample_source is None


def test_resource_ceiling_errors_reject_process_memory_over_budget():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_diagnostic_process_rss_kb=100.0,
        max_diagnostic_process_rss_growth_kb=10.0,
        max_diagnostic_process_basis_cache_entry_growth=2,
    )
    metrics = {
        "diagnostic_process_max_rss_kb": 101.0,
        "diagnostic_process_rss_growth_kb": 11.0,
        "diagnostic_process_basis_cache_entry_growth": 3,
    }

    errors = smoke.resource_ceiling_errors(metrics, args)

    assert len(errors) == 3
    assert any("process RSS" in error for error in errors)
    assert any("process RSS growth" in error for error in errors)
    assert any("basis-cache entry growth" in error for error in errors)


def test_cut_context_policy_errors_reject_fallbacks_and_downgrades():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        require_high_order_cut_context_diagnostics=True,
        expect_generated_interface_geometry=None,
        expect_implicit_cut_quadrature_backend=None,
        expect_selected_implicit_cut_quadrature_backend=None,
        expect_implicit_cut_backend_qualification="ProductionQualified",
        expect_implicit_cut_fallback_policy="Fail",
        max_diagnostic_implicit_cut_fallback_cells=0,
        min_diagnostic_achieved_interface_quadrature_order=5,
        min_diagnostic_achieved_volume_quadrature_order=4,
    )
    metrics = {
        "diagnostics": {
            "cut_context_rebuilds": [
                {
                    "generated_interface_geometry": "HighOrder",
                    "implicit_cut_quadrature_backend": "Auto",
                    "selected_implicit_cut_quadrature_backend_counts": "Auto:1",
                    "implicit_cut_backend_seconds": 0.01,
                    "implicit_cut_backend_seconds_max": 0.01,
                    "implicit_cut_fallback_policy": "Allow",
                    "implicit_cut_fallback_cells": 1,
                    "implicit_cut_backend_qualification_counts": "Experimental:1",
                    "required_implicit_cut_backend_qualification": "ProductionQualified",
                    "achieved_interface_quadrature_order": 3,
                    "achieved_volume_quadrature_order": 2,
                    "interface_rule_count": 1,
                    "interface_quadrature_point_count": 4,
                    "active_volume_rule_count": 1,
                    "active_volume_quadrature_point_count": 4,
                }
            ]
        },
        "diagnostic_implicit_cut_backend_qualification_counts": {
            "Experimental": 1,
        },
        "diagnostic_implicit_cut_fallback_policy_counts": {
            "Allow": 1,
        },
        "diagnostic_implicit_cut_fallback_cells": 1,
        "diagnostic_achieved_interface_quadrature_order_min": 3,
        "diagnostic_achieved_volume_quadrature_order_min": 2,
    }

    errors = smoke.cut_context_policy_errors(metrics, args)

    assert len(errors) == 5
    assert any("ProductionQualified" in error for error in errors)
    assert any("fallback policy" in error and "Fail" in error for error in errors)
    assert any("fallback cells" in error for error in errors)
    assert any("interface quadrature order" in error for error in errors)
    assert any("volume quadrature order" in error for error in errors)


def test_cut_context_policy_errors_reject_missing_qualification_evidence():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        require_high_order_cut_context_diagnostics=False,
        expect_generated_interface_geometry=None,
        expect_implicit_cut_quadrature_backend=None,
        expect_selected_implicit_cut_quadrature_backend=None,
        expect_implicit_cut_backend_qualification="ProductionQualified",
        expect_implicit_cut_fallback_policy=None,
        max_diagnostic_implicit_cut_fallback_cells=None,
        min_diagnostic_achieved_interface_quadrature_order=None,
        min_diagnostic_achieved_volume_quadrature_order=None,
    )
    metrics = {"diagnostics": {}}

    errors = smoke.cut_context_policy_errors(metrics, args)

    assert errors == [
        "diagnostic implicit cut backend qualification counts are unavailable"
    ]


def test_capillary_benchmark_errors_check_pressure_jump():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_capillary_pressure_jump_relative_error=0.1,
    )
    metrics = {
        "benchmark": {
            "capillary_arc_radius": 0.5,
            "initial_active_pressure": 1.0,
        },
        "surface_tension": 0.5,
        "capillary_final_pressure_jump": 1.5,
    }

    errors = smoke.capillary_benchmark_errors(metrics, args)

    assert len(errors) == 1
    assert "pressure-jump relative error" in errors[0]
    assert metrics["capillary_expected_pressure_jump"] == 1.0
    # The projected-curvature gate was retired with the projection (D48).
    assert "capillary_expected_curvature" not in metrics


def test_capillary_benchmark_errors_accept_generic_droplet_radius():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_capillary_pressure_jump_relative_error=0.01,
    )
    metrics = {
        "benchmark": {
            "capillary_radius": 0.25,
            "initial_active_pressure": 2.0,
        },
        "surface_tension": 0.5,
        "capillary_final_pressure_jump": 2.0,
    }

    errors = smoke.capillary_benchmark_errors(metrics, args)

    assert errors == []
    assert metrics["capillary_benchmark_radius"] == 0.25
    assert metrics["capillary_expected_pressure_jump"] == 2.0


def test_spatial_capillary_factor_scales_pressure_jump():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_capillary_pressure_jump_relative_error=0.01,
        max_capillary_parasitic_capillary_number=0.01,
    )
    metrics = {
        "benchmark": {
            "capillary_radius": 0.25,
            "capillary_curvature_factor": 2.0,
            "initial_active_pressure": 4.0,
            "viscosity": 0.1,
        },
        "surface_tension": 0.5,
        "capillary_final_pressure_jump": 4.0,
        "spatial_capillary_final_max_liquid_speed": 0.025,
    }

    assert smoke.capillary_benchmark_errors(metrics, args) == []
    assert metrics["capillary_expected_pressure_jump"] == 4.0
    assert metrics["capillary_final_parasitic_capillary_number"] == pytest.approx(
        0.005)


def test_capillary_pressure_jump_gate_requires_solved_final_pressure_samples():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_capillary_pressure_jump_relative_error=0.1,
    )
    metrics = {
        "benchmark": {
            "capillary_radius": 0.25,
            # A configured preload alone is not production solution evidence.
            "initial_active_pressure": 2.0,
        },
        "surface_tension": 0.5,
    }

    errors = smoke.capillary_benchmark_errors(metrics, args)

    assert errors == [
        "capillary pressure-jump gate requires final liquid/gas pressure samples"
    ]


def test_write_capillary_droplet2d_case_records_equilibrium_benchmark():
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as temp_dir:
        case_dir = Path(temp_dir) / "droplet2d"

        smoke.write_capillary_droplet2d_case(case_dir, steps=2, pressure_jump=1.25)

        benchmark = json.loads((case_dir / "benchmark.json").read_text())
        assert benchmark["capillary_geometry"] == "droplet2d"
        assert benchmark["capillary_radius"] == 0.3
        assert benchmark["initial_active_pressure"] == 1.25

        grid = smoke.pv.read(case_dir / "mesh/background/mesh-complete.mesh.vtu")
        phi = smoke.np.asarray(grid.point_data["phi"], dtype=float)
        pressure = smoke.np.asarray(grid.point_data["Pressure"], dtype=float)

        assert phi.min() < 0.0
        assert phi.max() > 0.0
        assert smoke.np.allclose(pressure, 1.25)
        assert benchmark["initial_pressure_extension"].startswith(
            "constant gamma/R on background support")


def test_write_capillary_droplet2d_case_uses_an_alternate_radius():
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as temp_dir:
        case_dir = Path(temp_dir) / "droplet2d"
        smoke.write_capillary_droplet2d_case(
            case_dir,
            steps=1,
            pressure_jump=2.5,
            nx=10,
            ny=10,
            radius=0.2,
        )

        benchmark = json.loads((case_dir / "benchmark.json").read_text())
        grid = smoke.pv.read(case_dir / "mesh/background/mesh-complete.mesh.vtu")
        center_node = smoke.np.flatnonzero(
            smoke.np.all(
                smoke.np.isclose(grid.points[:, :2], [0.5, 0.5]), axis=1
            )
        )

        assert benchmark["capillary_radius"] == 0.2
        assert center_node.size == 1
        assert grid.point_data["phi"][center_node[0]] == pytest.approx(-0.2)
        assert smoke.np.allclose(grid.point_data["Pressure"], 2.5)


@pytest.mark.parametrize("radius", [0.0, -0.1, math.inf, math.nan])
def test_write_capillary_droplet2d_case_rejects_invalid_radius(radius):
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as temp_dir:
        with pytest.raises(ValueError, match="radius must be positive and finite"):
            smoke.write_capillary_droplet2d_case(
                Path(temp_dir) / "droplet2d",
                steps=1,
                radius=radius,
            )


@pytest.mark.parametrize(
    ("radius", "center_offset"),
    [
        (0.5, (0.0, 0.0)),
        (0.2, (0.3, 0.0)),
        (0.2, (0.31, 0.0)),
    ],
)
def test_write_capillary_droplet2d_case_rejects_touching_container(
    radius, center_offset
):
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as temp_dir:
        with pytest.raises(ValueError, match="strictly inside the tank"):
            smoke.write_capillary_droplet2d_case(
                Path(temp_dir) / "droplet2d",
                steps=1,
                radius=radius,
                center_offset=center_offset,
            )


@pytest.mark.parametrize("radius", ["0", "-0.1", "inf", "nan"])
def test_capillary_droplet_radius_cli_rejects_invalid_values(radius, capsys):
    smoke = _load_smoke_module()

    with pytest.raises(SystemExit) as error:
        smoke.main(["--capillary-droplet-radius", radius])

    assert error.value.code == 2
    assert "must be positive and finite" in capsys.readouterr().err


def test_droplet_cli_generates_radius_bound_mesh_and_solver_xml(monkeypatch):
    smoke = _load_smoke_module()
    observed = {}

    class GeneratedInputsInspected(Exception):
        pass

    def inspect_generated_inputs(command, run_dir, args):
        benchmark = json.loads((run_dir / "benchmark.json").read_text())
        grid = smoke.pv.read(run_dir / "mesh/background/mesh-complete.mesh.vtu")
        center_node = smoke.np.flatnonzero(
            smoke.np.all(
                smoke.np.isclose(grid.points[:, :2], [0.5, 0.5]), axis=1
            )
        )
        root = smoke.ET.parse(run_dir / "solver.xml").getroot()
        linear_solver = smoke.navier_stokes_linear_solver(root)
        linear_algebra = linear_solver.find("Linear_algebra")

        observed.update(
            radius=benchmark["capillary_radius"],
            initial_pressure=benchmark["initial_active_pressure"],
            center_phi=float(grid.point_data["phi"][center_node[0]]),
            pressure=smoke.np.asarray(grid.point_data["Pressure"]).tolist(),
            solver_type=linear_solver.attrib["type"],
            backend=linear_algebra.attrib["type"],
            preconditioner=linear_algebra.findtext("Preconditioner"),
            max_iterations=linear_solver.findtext("Max_iterations"),
            restart=linear_solver.findtext("Krylov_space_dimension"),
            relative_tolerance=linear_solver.findtext("Tolerance"),
            absolute_tolerance=linear_solver.findtext("Absolute_tolerance"),
        )
        raise GeneratedInputsInspected

    monkeypatch.setattr(smoke, "run_solver_command", inspect_generated_inputs)

    with pytest.raises(GeneratedInputsInspected):
        smoke.main(
            [
                "--solver",
                "/bin/true",
                "--case",
                "droplet2d",
                "--high-order-capillary-droplet-equilibrium-smoke",
                "--steps",
                "1",
                "--synthetic-nx",
                "10",
                "--synthetic-ny",
                "10",
                "--surface-tension",
                "0.5",
                "--capillary-droplet-radius",
                "0.2",
            ]
        )

    assert observed["radius"] == 0.2
    assert observed["initial_pressure"] == 2.5
    assert observed["center_phi"] == pytest.approx(-0.2)
    assert observed["pressure"] == pytest.approx([2.5] * 121)
    assert observed["solver_type"] == "gmres"
    assert observed["backend"] == "fsils"
    assert observed["preconditioner"] == "rcs"
    assert observed["max_iterations"] == "100"
    assert observed["restart"] == "50"
    assert observed["relative_tolerance"] == "1e-08"
    assert observed["absolute_tolerance"] == "1e-10"


def test_write_capillary_wave2d_case_records_reference_profile():
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as temp_dir:
        case_dir = Path(temp_dir) / "capillarywave2d"

        smoke.write_capillary_wave2d_case(
            case_dir, steps=3, surface_tension=500.0, time_step_size=0.002)

        benchmark = json.loads((case_dir / "benchmark.json").read_text())
        wave = benchmark["capillary_wave"]
        assert benchmark["capillary_geometry"] == "standing_wave_2d"
        assert wave["amplitude"] == smoke.CAPILLARY_WAVE_AMPLITUDE
        assert wave["omega"] == smoke.capillary_wave_omega(500.0)
        assert wave["final_time_s"] == 0.006
        assert (
            benchmark["boundary_contract"]["required_transport_extension"]
            == "pde_harmonic"
        )

        root = smoke.ET.parse(case_dir / "solver.xml").getroot()
        fluid = smoke.fluid_equation(root)
        walls = {
            bc.attrib.get("name"): bc
            for bc in fluid.findall("Add_BC")
        }
        assert walls["wall_left"].findtext("Effective_direction") == "1 0"
        assert walls["wall_right"].findtext("Effective_direction") == "1 0"
        assert walls["wall_bottom"].findtext("Effective_direction") == "0 1"

        profile_path = Path(benchmark["reference_profiles"][0]["path"])
        profile = smoke.np.loadtxt(profile_path)
        assert profile.shape[1] == 2
        assert profile_path.exists()

        grid = smoke.pv.read(case_dir / "mesh/background/mesh-complete.mesh.vtu")
        phi = smoke.np.asarray(grid.point_data["phi"], dtype=float)
        gids = smoke.np.asarray(grid.point_data["GlobalNodeID"], dtype=int)
        gauge_node = benchmark["pressure_gauge"]["node_id"]
        gauge_index = int(smoke.np.flatnonzero(gids == gauge_node)[0])
        assert phi.min() < 0.0
        assert phi.max() > 0.0
        assert phi[gauge_index] < 0.0


def test_capillary_wave_benchmark_errors_accept_expected_profile():
    smoke = _load_smoke_module()
    surface_tension = 500.0
    k = smoke.capillary_wave_wavenumber()
    omega = smoke.capillary_wave_omega(surface_tension)
    amplitude = smoke.CAPILLARY_WAVE_AMPLITUDE
    final_time = 0.1
    args = argparse.Namespace(
        max_capillary_wave_frequency_relative_error=1.0e-12,
        max_capillary_wave_profile_relative_error=1.0e-12,
        max_capillary_wave_mean_offset=1.0e-12,
        steps=50,
        time_step_size=0.002,
    )
    metrics = {
        "benchmark": {
            "capillary_wave": {
                "amplitude": amplitude,
                "wavenumber": k,
                "density": smoke.CAPILLARY_WAVE_DENSITY,
                "surface_tension": surface_tension,
                "omega": omega,
                "depth": smoke.CAPILLARY_WAVE_DEPTH,
            },
        },
        "steps": 50,
        "capillary_wave_observed_omega": omega,
        "capillary_wave_frequency_observed_phase_span": omega * final_time,
        "final_capillary_wave_profile_available": True,
        "final_capillary_wave_cosine_amplitude": amplitude * smoke.math.cos(
            omega * final_time),
        "final_capillary_wave_sine_amplitude": 0.0,
        "final_capillary_wave_mean_offset": 0.0,
    }

    errors = smoke.capillary_wave_benchmark_errors(metrics, args)

    assert errors == []
    assert metrics["capillary_wave_profile_relative_error"] == 0.0


def test_capillary_wave_benchmark_errors_reject_wrong_profile_phase():
    smoke = _load_smoke_module()
    surface_tension = 500.0
    k = smoke.capillary_wave_wavenumber()
    omega = smoke.capillary_wave_omega(surface_tension)
    args = argparse.Namespace(
        max_capillary_wave_frequency_relative_error=None,
        max_capillary_wave_profile_relative_error=0.1,
        max_capillary_wave_mean_offset=None,
        steps=12,
        time_step_size=0.002,
    )
    metrics = {
        "benchmark": {
            "capillary_wave": {
                "amplitude": smoke.CAPILLARY_WAVE_AMPLITUDE,
                "wavenumber": k,
                "density": smoke.CAPILLARY_WAVE_DENSITY,
                "surface_tension": surface_tension,
                "omega": omega,
                "depth": smoke.CAPILLARY_WAVE_DEPTH,
            },
        },
        "steps": 12,
        "final_capillary_wave_profile_available": True,
        "final_capillary_wave_cosine_amplitude": 0.0,
        "final_capillary_wave_sine_amplitude": 0.0,
        "final_capillary_wave_mean_offset": 0.0,
    }

    errors = smoke.capillary_wave_benchmark_errors(metrics, args)

    assert len(errors) == 1
    assert "profile relative error" in errors[0]


def test_capillary_wave_temporal_liquid_volume_gate_is_distinct_and_fail_closed():
    smoke = _load_smoke_module()

    def production_record(step, time, volume, *, skipped=0, frame="physical"):
        return {
            "step": step,
            "time": time,
            "field": "phi",
            "domain_id": "open_vessel_surface",
            "marker": 1484991,
            "active_side": "LevelSetNegative",
            "isovalue": 0.0,
            "wet_volume": volume,
            "wet_volume_frame": frame,
            "reference_wet_volume": 128.0 * volume / 0.5,
            "physical_wet_volume": volume,
            "initial_wet_volume": 0.5,
            "wet_volume_drift": volume - 0.5,
            "relative_wet_volume_drift": (volume - 0.5) / 0.5,
            "volume_rule_count": 36,
            "physical_volume_rule_count": 36 - skipped,
            "skipped_physical_volume_rule_count": skipped,
        }

    metrics = {
        "benchmark": {"capillary_wave": {}},
        "solver_controls": {"transient_solve": {"t0": 0.0}},
        "time_loop": {"accepted_steps": [
            {"step": 1, "time": 0.002, "dt": 0.002},
            {"step": 2, "time": 0.004, "dt": 0.002},
            {"step": 3, "time": 0.006, "dt": 0.002},
        ]},
        "production_wet_volume_diagnostic_history": [
            production_record(0, 0.0, 0.5),
            production_record(1, 0.002, 0.499999),
            production_record(2, 0.004, 0.499995),
            production_record(3, 0.006, 0.49999),
        ],
        # A contradictory VTK-only history proves the temporal conservation
        # metric is sourced from the production diagnostic, not saved output.
        "physical_liquid_measure_history": [
            {"step": 1, "time": 0.002,
             "corrected_state_liquid_measure": 123.0},
        ],
    }
    smoke.add_capillary_wave_temporal_liquid_volume_metrics(metrics)
    args = argparse.Namespace(
        max_capillary_wave_frequency_relative_error=None,
        max_capillary_wave_profile_relative_error=None,
        max_capillary_wave_mean_offset=None,
        max_capillary_wave_temporal_liquid_volume_relative_drift=1.0e-5,
    )

    errors = smoke.capillary_wave_benchmark_errors(metrics, args)

    assert metrics["capillary_wave_temporal_liquid_volume_available"] is True
    assert metrics["capillary_wave_temporal_liquid_volume_source"] == (
        "production_physical_cut_context_diagnostic"
    )
    assert metrics["capillary_wave_temporal_liquid_volume_reference_step"] == 0
    assert metrics["capillary_wave_temporal_liquid_volume_state_count"] == 4
    assert metrics["capillary_wave_temporal_liquid_volume_reference"] == 0.5
    assert metrics["capillary_wave_temporal_liquid_volume_final"] == 0.49999
    assert abs(
        metrics["capillary_wave_temporal_liquid_volume_max_relative_drift"]
        - 2.0e-5
    ) < 1.0e-14
    assert errors == [
        "capillary-wave temporal liquid-volume relative drift 2e-05 exceeds 1e-05"
    ]

    missing = {"benchmark": {"capillary_wave": {}}}
    missing_errors = smoke.capillary_wave_benchmark_errors(missing, args)
    assert missing_errors == [
        "capillary-wave temporal liquid-volume drift diagnostic is unavailable"
    ]

    skipped = dict(metrics)
    skipped["production_wet_volume_diagnostic_history"] = [
        production_record(0, 0.0, 0.5),
        production_record(1, 0.002, 0.499999),
        production_record(2, 0.004, 0.499995, skipped=1),
        production_record(3, 0.006, 0.49999),
    ]
    smoke.add_capillary_wave_temporal_liquid_volume_metrics(skipped)
    assert skipped["capillary_wave_temporal_liquid_volume_available"] is False
    assert "complete physical rule set" in skipped[
        "capillary_wave_temporal_liquid_volume_error"]

    missing_accepted = dict(metrics)
    missing_accepted["production_wet_volume_diagnostic_history"] = [
        production_record(0, 0.0, 0.5),
        production_record(1, 0.002, 0.499999),
        production_record(3, 0.006, 0.49999),
    ]
    smoke.add_capillary_wave_temporal_liquid_volume_metrics(missing_accepted)
    assert missing_accepted[
        "capillary_wave_temporal_liquid_volume_available"] is False
    assert "initial and every accepted state" in missing_accepted[
        "capillary_wave_temporal_liquid_volume_error"]

    restarted = dict(metrics)
    restarted["solver_controls"] = {"transient_solve": {"t0": 1.0}}
    restarted["time_loop"] = {"accepted_steps": [
        {"step": 7, "time": 1.002, "dt": 0.002},
        {"step": 8, "time": 1.004, "dt": 0.002},
    ]}
    restarted["production_wet_volume_diagnostic_history"] = [
        production_record(6, 1.0, 0.5),
        production_record(7, 1.002, 0.499999),
        production_record(8, 1.004, 0.499995),
    ]
    smoke.add_capillary_wave_temporal_liquid_volume_metrics(restarted)
    assert restarted["capillary_wave_temporal_liquid_volume_available"] is True
    assert restarted["capillary_wave_temporal_liquid_volume_reference_step"] == 6


def test_parse_solver_diagnostics_retains_initial_and_accepted_wet_volumes():
    smoke = _load_smoke_module()
    prefix = "[svMultiPhysics::Application] Wet volume diagnostic"
    common = (
        " field='phi' domain_id='open_vessel_surface' marker=1484991"
        " active_side=LevelSetNegative isovalue=0"
        " wet_volume_frame=physical reference_wet_volume=128"
        " volume_rule_count=36 physical_volume_rule_count=36"
        " skipped_physical_volume_rule_count=0 cut_cell_count=8"
        " full_wet_cell_count=28 full_dry_cell_count=28"
    )
    output = "\n".join([
        "[svMultiPhysics::Application] Transient solve: t0=0 dt=0.002 "
        "t_end=0.002 max_steps=8 scheme=GeneralizedAlpha rho_inf=0.5 "
        "pde_udot_init=1 last_step_absorb_fraction=0.01 "
        "newton(max_it=8, min_it=1, abs_tol=1e-8, rel_tol=1e-6)",
        prefix + " step=0 time=0 wet_volume=0.5 physical_wet_volume=0.5"
        " initial_wet_volume=0.5 wet_volume_drift=0"
        " relative_wet_volume_drift=0" + common,
        "[svMultiPhysics::Application] TimeLoop: step_accepted "
        "step=1 time=0.002 dt=0.002",
        prefix + " step=1 time=0.002 wet_volume=0.49999"
        " physical_wet_volume=0.49999 initial_wet_volume=0.5"
        " wet_volume_drift=-1e-5 relative_wet_volume_drift=-2e-5" + common,
    ])

    diagnostics = smoke.parse_solver_diagnostics(output)

    assert diagnostics["counts"]["wet_volume_diagnostics"] == 2
    assert diagnostics["solver_controls"]["transient_solve"]["t0"] == 0.0
    assert diagnostics["solver_controls"]["transient_solve"][
        "pde_udot_init"] == 1
    assert diagnostics["solver_controls"]["transient_solve"][
        "last_step_absorb_fraction"] == 0.01
    assert [record["step"] for record in diagnostics["wet_volume_diagnostics"]] == [0, 1]
    assert diagnostics["wet_volume_diagnostics"][0]["wet_volume_frame"] == "physical"
    assert diagnostics["wet_volume_diagnostics"][1]["physical_wet_volume"] == 0.49999


def test_free_surface_conservative_balance_parser_metrics_and_gate():
    smoke = _load_smoke_module()
    output = (
        "NewtonSolver: free-surface conservative balance "
        "diagnostic=free_surface_conservative_balance available=1 rank=0 "
        "iteration=3 phase='jacobian_and_residual' "
        "sync_point=JacobianAndResidualAssembly "
        "pressure_virtual_work_norm=4 "
        "surface_energy_virtual_work_norm=6 "
        "physical_potential_virtual_work_norm=6 "
        "conservative_balance_norm=1 "
        "normalization=pressure_plus_physical_potential_norms "
        "normalized_imbalance=0.1 magnitude_mismatch=0.2 "
        "alignment_cosine=-0.9916666666666667 "
        "scope=pressure_and_physical_potential_first_variations_only "
        "contract=instantaneous_constrained_velocity_test_virtual_work "
        "excludes=line_friction_and_wetted_wall_navier_dissipation "
        "total_momentum_equilibrium_claimed=0 "
        "discrete_energy_theorem_claimed=0 "
        "pressure_representability_available=true "
        "pressure_representability_method=lsqr "
        "pressure_representability_convergence="
        "normal_equation_stationarity "
        "pressure_representability_distance_gate_applied=false "
        "pressure_representability_claimed=false "
        "pressure_representability_residual_norm=0.25 "
        "pressure_representability_relative_residual=0.025 "
        "pressure_representability_normal_residual_norm=0.01 "
        "pressure_representability_relative_normal_residual=0.001 "
        "pressure_representability_pressure_norm=2.5 "
        "pressure_representability_iterations=7 "
        "pressure_representability_converged=true "
        "pressure_representability_breakdown=false "
        "pressure_representability_norm=constrained_reduced_coefficient_l2 "
        "pressure_representability_load="
        "prescribed_external_pressure_plus_surface_area_variation_plus_"
        "young_wall_energy_plus_gravitational_potential"
    )
    diagnostics = smoke.parse_solver_diagnostics(output)
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)

    assert diagnostics["counts"]["free_surface_conservative_balances"] == 1
    assert metrics[
        "diagnostic_free_surface_conservative_balance_normalized_imbalance"
    ] == 0.1
    assert metrics["latest_free_surface_conservative_balance"][
        "discrete_energy_theorem_claimed"] == 0
    assert metrics[
        "diagnostic_free_surface_pressure_representability_relative_residual"
    ] == 0.025
    assert metrics[
        "diagnostic_free_surface_pressure_representability_iterations"
    ] == 7

    args = argparse.Namespace(
        require_free_surface_conservative_balance=True,
        max_free_surface_conservative_balance_normalized_imbalance=0.11,
    )
    assert smoke.free_surface_conservative_balance_errors(metrics, args) == []

    args.max_free_surface_conservative_balance_normalized_imbalance = 0.09
    errors = smoke.free_surface_conservative_balance_errors(metrics, args)
    assert len(errors) == 1
    assert "0.1 exceeds 0.09" in errors[0]


def test_free_surface_pressure_representability_gate_accepts_complete_telemetry():
    smoke = _load_smoke_module()
    record = {
        "pressure_representability_available": True,
        "pressure_representability_method": "lsqr",
        "pressure_representability_convergence": (
            "normal_equation_stationarity"
        ),
        "pressure_representability_distance_gate_applied": False,
        "pressure_representability_claimed": False,
        "pressure_representability_residual_norm": 0.25,
        "pressure_representability_relative_residual": 0.025,
        "pressure_representability_normal_residual_norm": 0.01,
        "pressure_representability_relative_normal_residual": 0.001,
        "pressure_representability_pressure_norm": 2.5,
        "pressure_representability_iterations": 7,
        "pressure_representability_converged": True,
        "pressure_representability_breakdown": False,
        "pressure_representability_norm": "constrained_reduced_coefficient_l2",
        "pressure_representability_load": (
            "prescribed_external_pressure_plus_surface_area_variation_plus_"
            "young_wall_energy_plus_gravitational_potential"
        ),
    }
    metrics = {
        "diagnostics": {"free_surface_conservative_balances": [record]},
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
    )

    assert smoke.free_surface_pressure_representability_errors(
        metrics, args) == []


def _complete_pressure_representability_record():
    return {
        "pressure_representability_available": True,
        "pressure_representability_method": "lsqr",
        "pressure_representability_convergence": (
            "normal_equation_stationarity"
        ),
        "pressure_representability_distance_gate_applied": False,
        "pressure_representability_claimed": False,
        "pressure_representability_residual_norm": 0.25,
        "pressure_representability_relative_residual": 0.025,
        "pressure_representability_normal_residual_norm": 0.01,
        "pressure_representability_relative_normal_residual": 0.001,
        "pressure_representability_pressure_norm": 2.5,
        "pressure_representability_iterations": 7,
        "pressure_representability_converged": True,
        "pressure_representability_breakdown": False,
        "pressure_representability_norm": "constrained_reduced_coefficient_l2",
        "pressure_representability_load": (
            "prescribed_external_pressure_plus_surface_area_variation_plus_"
            "young_wall_energy_plus_gravitational_potential"
        ),
    }


def _passing_pressure_representability_distance_gate_record():
    return {
        "accepted_static_state": 1,
        "pressure_representability_distance_gate_applied": 1,
        "pressure_representability_available": 1,
        "pressure_representability_converged": 1,
        "pressure_representability_breakdown": 0,
        "pressure_representability_relative_residual": 0.025,
        "pressure_representability_max_relative_distance": 0.05,
        "pressure_representability_distance_gate_passed": 1,
        "pressure_representability_claimed": 1,
        "pressure_representability_reason": "available",
        "reason": "within_threshold",
    }


def _passing_static_compatible_pressure_initializer_record():
    return {
        "requested": 1,
        "applied": 1,
        "passed": 1,
        "reason": "additive_initial_guess_within_threshold",
        "pressure_representability_available": 1,
        "pressure_representability_converged": 1,
        "pressure_representability_breakdown": 0,
        "pressure_representability_relative_residual": 0.025,
        "pressure_representability_max_relative_distance": 0.05,
        "pressure_update": "additive",
        "pressure_increment": "conservative_balance_residual_correction",
        "pressure_correction_method": "direct_balance_residual_lsqr",
        "existing_pressure_baseline_preserved": 1,
        "committed_history_or_rate_slots_mutated": 0,
        "scope": "one_shot_current_pressure_initial_guess",
        "force_projection_applied": 0,
        "production_capillary_operator_changed": 0,
        "balanced_force_evidence": 0,
        "total_momentum_equilibrium_claimed": 0,
    }


def _passing_static_capillary_equilibrium_initialization_record():
    return {
        "active_coefficients": 22,
        "target_liquid_volume": 0.136,
        "initial_physical_potential_energy": 0.4661,
        "final_physical_potential_energy": 0.4658,
        "final_volume_error": -1.0e-12,
        "final_projected_gradient_norm": 9.0e-7,
        "pressure_representability_available": 1,
        "pressure_representability_converged": 1,
        "pressure_representability_breakdown": 0,
        "pressure_representability_residual_norm": 0.002,
        "pressure_representability_relative_distance": 0.003,
        "production_residual_norm": 0.008,
        "constant_pressure_kkt_required": 0,
        "constant_pressure_kkt_available": 0,
        "constant_pressure_kkt_residual_norm": math.nan,
        "constant_pressure_kkt_relative_distance": math.nan,
        "iterations": 50,
        "functional_evaluations": 2387,
        "finite_difference_fourth_order_components": 22,
        "analytic_derivative_evaluations": 0,
        "derivative_resolution_step_acceptances": 0,
        "acceptance_certificate_evaluations": 1,
        "topology_epoch_transitions": 0,
        "max_topology_epoch_transitions": 64,
        "topology_change_rejections": 0,
        "constraint_change_rejections": 0,
        "production_force_projection_applied": 0,
        "qualification": "prerequisite_only",
    }


def _static_capillary_equilibrium_gate_args():
    return argparse.Namespace(
        initialize_discrete_static_capillary_equilibrium=True,
        static_capillary_volume_tolerance=1.0e-8,
        static_capillary_projected_gradient_tolerance=1.0e-6,
        static_capillary_pressure_representability_max_residual_norm=0.01,
        static_capillary_pressure_representability_max_relative_distance=0.01,
        static_capillary_physical_equilibrium_max_residual_norm=0.01,
        static_capillary_constant_pressure_kkt_max_residual_norm=1.0e-6,
        static_capillary_constant_pressure_kkt_max_relative_distance=1.0e-6,
        static_capillary_max_iterations=60,
        require_static_capillary_balance_qualification="prerequisite_only",
    )


def test_static_capillary_equilibrium_initialization_is_parsed_and_gated():
    smoke = _load_smoke_module()
    record = _passing_static_capillary_equilibrium_initialization_record()
    output = (
        "Static capillary equilibrium initialized "
        "diagnostic=static_capillary_equilibrium_initialization "
        + " ".join(f"{key}={value}" for key, value in record.items())
    )
    diagnostics = smoke.parse_solver_diagnostics(output)
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)

    assert diagnostics["counts"][
        "static_capillary_equilibrium_initializations"] == 1
    assert metrics[
        "diagnostic_static_capillary_equilibrium_initialization_count"] == 1
    assert metrics["static_capillary_active_coefficients"] == 22
    assert metrics["static_capillary_qualification"] == "prerequisite_only"
    assert smoke.static_capillary_equilibrium_initialization_errors(
        metrics, _static_capillary_equilibrium_gate_args()) == []


def test_static_capillary_equilibrium_initializer_enables_balance_operator(
        monkeypatch):
    smoke = _load_smoke_module()

    class GateArgs:
        initialize_discrete_static_capillary_equilibrium = True

        def __getattr__(self, _name):
            return None

    monkeypatch.setenv(
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", "0")
    env = smoke.solver_environment(GateArgs())
    assert env[
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"] == "1"


def test_static_capillary_equilibrium_constant_pressure_certificate_is_gated():
    smoke = _load_smoke_module()
    record = _passing_static_capillary_equilibrium_initialization_record()
    record.update({
        "constant_pressure_kkt_required": 1,
        "constant_pressure_kkt_available": 1,
        "constant_pressure_kkt_residual_norm": 3.0e-7,
        "constant_pressure_kkt_relative_distance": 4.0e-7,
    })
    metrics = {
        "diagnostics": {
            "static_capillary_equilibrium_initializations": [record],
        },
    }
    args = _static_capillary_equilibrium_gate_args()
    assert smoke.static_capillary_equilibrium_initialization_errors(
        metrics, args) == []

    record["constant_pressure_kkt_relative_distance"] = 2.0e-6
    errors = smoke.static_capillary_equilibrium_initialization_errors(
        metrics, args)
    assert any(
        "constant_pressure_kkt_relative_distance 2e-06 exceeds 1e-06"
        in error for error in errors)


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        ({"final_volume_error": -2.0e-8}, "final_volume_error"),
        ({"final_physical_potential_energy": 0.47}, "increased physical"),
        ({"pressure_representability_relative_distance": 0.02},
         "pressure_representability_relative_distance"),
        ({"qualification": "qualified"}, "reported qualification"),
        ({"constant_pressure_kkt_required": 1},
         "availability disagrees"),
    ],
)
def test_static_capillary_equilibrium_initialization_fails_closed(
        update, expected):
    smoke = _load_smoke_module()
    record = _passing_static_capillary_equilibrium_initialization_record()
    record.update(update)
    metrics = {
        "diagnostics": {
            "static_capillary_equilibrium_initializations": [record],
        },
    }
    errors = smoke.static_capillary_equilibrium_initialization_errors(
        metrics, _static_capillary_equilibrium_gate_args())
    assert errors
    assert any(expected in error for error in errors)


def test_static_capillary_equilibrium_initialization_requires_one_record():
    smoke = _load_smoke_module()
    metrics = {
        "diagnostics": {
            "static_capillary_equilibrium_initializations": [],
        },
    }
    errors = smoke.static_capillary_equilibrium_initialization_errors(
        metrics, _static_capillary_equilibrium_gate_args())
    assert errors == [
        "discrete static-capillary equilibrium initialization requires "
        "exactly one diagnostic record (observed 0)"
    ]


def test_static_compatible_pressure_initializer_is_parsed_and_required():
    smoke = _load_smoke_module()
    output = (
        "[16:27:50.936] [R0] [INFO] NewtonSolver: static compatible "
        "free-surface pressure initializer "
        "diagnostic=free_surface_static_compatible_pressure_initializer "
        "requested=1 applied=1 passed=1 "
        "reason=additive_initial_guess_within_threshold "
        "pressure_representability_available=1 "
        "pressure_representability_converged=1 "
        "pressure_representability_breakdown=0 "
        "pressure_representability_relative_residual=0.13100852456235068 "
        "pressure_representability_max_relative_distance=1 "
        "pressure_correction_residual_norm=0.15618569202969249 "
        "pressure_correction_relative_residual=0.22615207593294603 "
        "pressure_correction_load_norm=0.69062241142549341 "
        "pressure_correction_normal_residual_norm=3.2168634334811132e-14 "
        "pressure_correction_norm=159.63953187346775 "
        "pressure_correction_iterations=391 "
        "pressure_correction_method=direct_balance_residual_lsqr "
        "force_projection_applied=0 balanced_force_evidence=0 "
        "total_momentum_equilibrium_claimed=0 "
        "production_capillary_operator_changed=0 pressure_update=additive "
        "pressure_increment=conservative_balance_residual_correction "
        "existing_pressure_baseline_preserved=1 "
        "committed_history_or_rate_slots_mutated=0 "
        "scope=one_shot_current_pressure_initial_guess"
    )
    diagnostics = smoke.parse_solver_diagnostics(output)
    diagnostics["free_surface_conservative_balances"] = [
        _complete_pressure_representability_record()
    ]
    distance_gate = _passing_pressure_representability_distance_gate_record()
    distance_gate.update({
        "pressure_representability_relative_residual": 0.13100852456235068,
        "pressure_representability_max_relative_distance": 1,
    })
    diagnostics[
        "free_surface_pressure_representability_distance_gates"
    ] = [distance_gate]
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=1,
        initialize_static_compatible_pressure=True,
    )

    assert diagnostics["counts"][
        "free_surface_static_compatible_pressure_initializers"] == 1
    assert metrics[
        "diagnostic_free_surface_static_compatible_pressure_initializer_count"
    ] == 1
    assert smoke.free_surface_pressure_representability_errors(
        metrics, args) == []


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ([], "was not reported"),
        ([{
            **_passing_static_compatible_pressure_initializer_record(),
            "applied": 0,
            "passed": 0,
            "reason": "relative_distance_exceeds_threshold",
        }], "failed attempt"),
    ],
)
def test_static_compatible_pressure_initializer_fails_closed(records, expected):
    smoke = _load_smoke_module()
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                _passing_pressure_representability_distance_gate_record()
            ],
            "free_surface_static_compatible_pressure_initializers": records,
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=0.05,
        initialize_static_compatible_pressure=True,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert any(expected in error for error in errors)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pressure_update", None),
        ("pressure_update", "replacement"),
        ("pressure_increment", None),
        ("pressure_increment", "analytic_pressure_preload"),
        ("pressure_correction_method", None),
        ("pressure_correction_method", "projected_force_lsqr"),
        ("existing_pressure_baseline_preserved", None),
        ("existing_pressure_baseline_preserved", 0),
        ("committed_history_or_rate_slots_mutated", None),
        ("committed_history_or_rate_slots_mutated", 1),
        ("scope", None),
        ("scope", "committed_pressure_history"),
        ("force_projection_applied", None),
        ("force_projection_applied", 1),
        ("production_capillary_operator_changed", None),
        ("production_capillary_operator_changed", 1),
        ("balanced_force_evidence", None),
        ("balanced_force_evidence", 1),
        ("total_momentum_equilibrium_claimed", None),
        ("total_momentum_equilibrium_claimed", 1),
    ],
)
def test_static_compatible_pressure_initializer_requires_additive_ownership(
        field, value):
    smoke = _load_smoke_module()
    record = _passing_static_compatible_pressure_initializer_record()
    if value is None:
        record.pop(field)
    else:
        record[field] = value
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                _passing_pressure_representability_distance_gate_record()
            ],
            "free_surface_static_compatible_pressure_initializers": [record],
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=0.05,
        initialize_static_compatible_pressure=True,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert any(field in error for error in errors)


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ([{
            **_passing_static_compatible_pressure_initializer_record(),
            "reason": "initialized_within_threshold",
        }], "unexpected reason"),
        ([
            _passing_static_compatible_pressure_initializer_record(),
            _passing_static_compatible_pressure_initializer_record(),
        ], "exactly one applied"),
        ([
            _passing_static_compatible_pressure_initializer_record(),
            {
                **_passing_static_compatible_pressure_initializer_record(),
                "applied": 0,
                "passed": 0,
                "reason": "relative_distance_exceeds_threshold",
            },
        ], "failed attempt"),
        ([
            _passing_static_compatible_pressure_initializer_record(),
            {
                **_passing_static_compatible_pressure_initializer_record(),
                "applied": 0,
                "reason": "diagnostic_only",
            },
        ], "unexpected successful non-applied reason"),
    ],
)
def test_static_compatible_pressure_initializer_rejects_invalid_lifecycle(
        records, expected):
    smoke = _load_smoke_module()
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                _passing_pressure_representability_distance_gate_record()
            ],
            "free_surface_static_compatible_pressure_initializers": records,
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=0.05,
        initialize_static_compatible_pressure=True,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert any(expected in error for error in errors)


def test_static_compatible_pressure_initializer_allows_repeated_already_initialized():
    smoke = _load_smoke_module()
    initialized = {
        **_passing_static_compatible_pressure_initializer_record(),
        "applied": 0,
        "reason": "already_initialized",
    }
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                _passing_pressure_representability_distance_gate_record()
            ],
            "free_surface_static_compatible_pressure_initializers": [
                _passing_static_compatible_pressure_initializer_record(),
                initialized,
                {**initialized, "applied": False},
            ],
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=0.05,
        initialize_static_compatible_pressure=True,
    )

    assert smoke.free_surface_pressure_representability_errors(
        metrics, args) == []


@pytest.mark.parametrize(
    ("applied_present", "applied_value"),
    [(False, None), (True, 2)],
    ids=("missing", "invalid"),
)
def test_static_compatible_pressure_initializer_rejects_malformed_already_initialized(
        applied_present, applied_value):
    smoke = _load_smoke_module()
    already_initialized = {
        **_passing_static_compatible_pressure_initializer_record(),
        "reason": "already_initialized",
    }
    if applied_present:
        already_initialized["applied"] = applied_value
    else:
        already_initialized.pop("applied")
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                _passing_pressure_representability_distance_gate_record()
            ],
            "free_surface_static_compatible_pressure_initializers": [
                _passing_static_compatible_pressure_initializer_record(),
                already_initialized,
            ],
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=0.05,
        initialize_static_compatible_pressure=True,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert any("unexpected applied" in error for error in errors)


def test_pressure_representability_diagnostic_does_not_require_initializer():
    smoke = _load_smoke_module()
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                _passing_pressure_representability_distance_gate_record()
            ],
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
        max_free_surface_pressure_representability_relative_distance=0.05,
        initialize_static_compatible_pressure=False,
    )

    assert smoke.free_surface_pressure_representability_errors(
        metrics, args) == []


def test_accepted_static_pressure_representability_distance_gate_is_required():
    smoke = _load_smoke_module()
    output = (
        "NewtonSolver: accepted static pressure-representability distance gate "
        "diagnostic=free_surface_pressure_representability_distance_gate "
        "accepted_static_state=1 iteration=0 phase='pre_linear_convergence' "
        "pressure_representability_distance_gate_applied=1 "
        "pressure_representability_available=1 "
        "pressure_representability_converged=1 "
        "pressure_representability_breakdown=0 "
        "pressure_representability_relative_residual=0.025 "
        "pressure_representability_max_relative_distance=0.05 "
        "pressure_representability_distance_gate_passed=1 "
        "pressure_representability_claimed=1 "
        "pressure_representability_reason=available reason=within_threshold"
    )
    diagnostics = smoke.parse_solver_diagnostics(output)
    diagnostics["free_surface_conservative_balances"] = [
        _complete_pressure_representability_record()
    ]
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=False,
        max_free_surface_pressure_representability_relative_distance=0.05,
    )

    assert diagnostics["counts"][
        "free_surface_pressure_representability_distance_gates"] == 1
    assert metrics[
        "diagnostic_free_surface_pressure_representability_distance_gate_count"
    ] == 1
    assert metrics[
        "latest_free_surface_pressure_representability_distance_gate"
    ]["reason"] == "within_threshold"
    assert smoke.free_surface_pressure_representability_errors(
        metrics, args) == []


def test_accepted_static_pressure_representability_distance_gate_missing_fails_closed():
    smoke = _load_smoke_module()
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=False,
        max_free_surface_pressure_representability_relative_distance=0.05,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert any("distance gate was not reported" in error for error in errors)


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        ({
            "pressure_representability_available": 0,
            "pressure_representability_distance_gate_passed": 0,
            "pressure_representability_claimed": 0,
            "reason": "diagnostic_unavailable",
        }, "pressure_representability_available"),
        ({
            "pressure_representability_relative_residual": 0.08,
            "pressure_representability_distance_gate_passed": 0,
            "pressure_representability_claimed": 0,
            "reason": "relative_distance_exceeds_threshold",
        }, "0.08 exceeds 0.05"),
    ],
)
def test_accepted_static_pressure_representability_distance_gate_fails_closed(
        update, expected):
    smoke = _load_smoke_module()
    gate_record = _passing_pressure_representability_distance_gate_record()
    gate_record.update(update)
    metrics = {
        "diagnostics": {
            "free_surface_conservative_balances": [
                _complete_pressure_representability_record()
            ],
            "free_surface_pressure_representability_distance_gates": [
                gate_record
            ],
        },
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=False,
        max_free_surface_pressure_representability_relative_distance=0.05,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert errors
    assert any(expected in error for error in errors)


def test_pressure_representability_diagnostic_accepts_stationary_unit_residual_without_claim():
    smoke = _load_smoke_module()
    record = {
        "pressure_representability_available": True,
        "pressure_representability_method": "lsqr",
        "pressure_representability_convergence": (
            "normal_equation_stationarity"
        ),
        "pressure_representability_distance_gate_applied": False,
        "pressure_representability_claimed": False,
        "pressure_representability_residual_norm": 2.0,
        "pressure_representability_relative_residual": 1.0,
        "pressure_representability_normal_residual_norm": 0.0,
        "pressure_representability_relative_normal_residual": 0.0,
        "pressure_representability_pressure_norm": 0.0,
        "pressure_representability_iterations": 0,
        "pressure_representability_converged": True,
        "pressure_representability_breakdown": False,
        "pressure_representability_norm": "constrained_reduced_coefficient_l2",
        "pressure_representability_load": (
            "prescribed_external_pressure_plus_surface_area_variation_plus_"
            "young_wall_energy_plus_gravitational_potential"
        ),
    }
    metrics = {
        "diagnostics": {"free_surface_conservative_balances": [record]},
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
    )

    # A range-orthogonal load can be stationary with relative residual one.
    # This requirement validates diagnostic execution only; it is not a
    # residual-distance gate and must not imply representability.
    assert smoke.free_surface_pressure_representability_errors(
        metrics, args) == []


def test_pressure_representability_requirement_enables_solver_diagnostic(
        monkeypatch):
    smoke = _load_smoke_module()

    class GateArgs:
        require_free_surface_pressure_representability_diagnostic = True

        def __getattr__(self, _name):
            return None

    monkeypatch.setenv(
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", "0")

    env = smoke.solver_environment(GateArgs())

    assert env[
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"] == "1"


def test_pressure_representability_distance_threshold_enables_static_gate(
        monkeypatch):
    smoke = _load_smoke_module()

    class GateArgs:
        require_free_surface_pressure_representability_diagnostic = False
        max_free_surface_pressure_representability_relative_distance = 0.05

        def __getattr__(self, _name):
            return None

    monkeypatch.delenv(
        "SVMP_NS_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE",
        raising=False,
    )

    env = smoke.solver_environment(GateArgs())

    assert env[
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"] == "1"
    assert float(env[
        "SVMP_NS_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE"
    ]) == 0.05


def test_static_compatible_pressure_initializer_enables_solver_preload(
        monkeypatch):
    smoke = _load_smoke_module()

    class GateArgs:
        initialize_static_compatible_pressure = True
        max_free_surface_pressure_representability_relative_distance = 0.05

        def __getattr__(self, _name):
            return None

    monkeypatch.delenv(
        "SVMP_NS_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER",
        raising=False,
    )

    env = smoke.solver_environment(GateArgs())

    assert env[
        "SVMP_NS_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER"] == "1"
    assert env[
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"] == "1"


def test_static_compatible_pressure_initializer_requires_distance_gate():
    smoke = _load_smoke_module()

    class GateArgs:
        initialize_static_compatible_pressure = True
        max_free_surface_pressure_representability_relative_distance = None

        def __getattr__(self, _name):
            return None

    with pytest.raises(ValueError, match="requires"):
        smoke.solver_environment(GateArgs())


def test_assembly_timing_checks_turn_on_the_timing_gate(monkeypatch):
    # The assembleOperator timing blocks print only under SVMP_ASSEMBLY_TIMING:
    # every check that reads them sets it, and a run without such a check
    # keeps the solver's default.
    smoke = _load_smoke_module()
    monkeypatch.delenv("SVMP_ASSEMBLY_TIMING", raising=False)

    def gate_args(**values):
        class GateArgs:
            def __getattr__(self, name):
                return values.get(name)

        return GateArgs()

    for values in ({"require_assembly_timing_diagnostics": True},
                   {"max_diagnostic_assembly_timings_per_step": 4.0},
                   {"max_diagnostic_extra_assembly_timings_per_step": 3.0}):
        assert smoke.solver_environment(gate_args(**values))["SVMP_ASSEMBLY_TIMING"] == "1"
    assert "SVMP_ASSEMBLY_TIMING" not in smoke.solver_environment(gate_args())


def test_sessile_defaults_require_pressure_representability_but_dynamic_do_not():
    smoke = _load_smoke_module()
    base = argparse.Namespace(
        high_order_mpi_production_qualification=False,
        steps=None,
        time_step_size=None,
        timeout_seconds=None,
        surface_tension=None,
        require_free_surface_conservative_balance=False,
        require_free_surface_pressure_representability_diagnostic=False,
        max_free_surface_pressure_representability_relative_distance=None,
        initialize_static_compatible_pressure=None,
    )

    sessile = smoke.case_args_for_run("sessile2d", base)
    dynamic = smoke.case_args_for_run("dynamiccontact2d", base)

    assert sessile.require_free_surface_conservative_balance is True
    assert (
        sessile.require_free_surface_pressure_representability_diagnostic
        is True
    )
    assert (
        sessile.max_free_surface_pressure_representability_relative_distance ==
        smoke.STATIC_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE
    )
    assert sessile.initialize_static_compatible_pressure is True
    assert dynamic.require_free_surface_conservative_balance is False
    assert (
        dynamic.require_free_surface_pressure_representability_diagnostic
        is False
    )
    assert (
        dynamic.max_free_surface_pressure_representability_relative_distance
        is None
    )
    assert dynamic.initialize_static_compatible_pressure is False

    discrete_args = argparse.Namespace(**vars(base))
    discrete_args.initialize_discrete_static_capillary_equilibrium = True
    discrete = smoke.case_args_for_run("sessile2d", discrete_args)
    assert discrete.initialize_static_compatible_pressure is False


def test_spatial_static_defaults_select_dimension_specific_physical_gates():
    smoke = _load_smoke_module()
    base = argparse.Namespace(
        high_order_mpi_production_qualification=False,
        steps=None,
        time_step_size=None,
        timeout_seconds=None,
        surface_tension=None,
        require_free_surface_conservative_balance=False,
        require_free_surface_pressure_representability_diagnostic=False,
        max_free_surface_pressure_representability_relative_distance=None,
        initialize_static_compatible_pressure=None,
    )

    sphere = smoke.case_args_for_run("sphere3d", base)
    sessile = smoke.case_args_for_run("sessile3d", base)

    assert sphere.max_capillary_pressure_jump_relative_error == 0.15
    assert sphere.max_capillary_parasitic_capillary_number == 1.0e-2
    assert getattr(
        sphere, "max_sessile_contact_angle_error_degrees", None
    ) is None
    assert sessile.max_sessile_contact_angle_error_degrees == 5.0
    assert sessile.max_sessile_liquid_area_relative_error is None
    assert sessile.max_sessile_liquid_volume_relative_error == 0.05
    assert sessile.max_sessile_base_radius_relative_error == 0.05
    assert sessile.max_sessile_apex_height_relative_error == 0.05
    for configured in (sphere, sessile):
        assert configured.require_free_surface_energy_history is True
        assert configured.require_free_surface_conservative_balance is True
        assert (
            configured.require_free_surface_pressure_representability_diagnostic
            is True
        )
        assert configured.initialize_static_compatible_pressure is True


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        ({"pressure_representability_available": False}, "unavailable"),
        ({"pressure_representability_method": "cg"}, "unexpected"),
        ({"pressure_representability_convergence": "residual"}, "unexpected"),
        ({"pressure_representability_distance_gate_applied": True}, "unexpected"),
        ({"pressure_representability_claimed": True}, "unexpected"),
        ({"pressure_representability_residual_norm": math.inf}, "nonfinite"),
        ({"pressure_representability_relative_residual": -1.0}, "negative"),
        ({"pressure_representability_iterations": -1}, "negative"),
        ({"pressure_representability_converged": False}, "did not converge"),
        ({"pressure_representability_breakdown": True}, "breakdown"),
    ],
)
def test_free_surface_pressure_representability_gate_fails_closed(
        update, expected):
    smoke = _load_smoke_module()
    record = {
        "pressure_representability_available": True,
        "pressure_representability_method": "lsqr",
        "pressure_representability_convergence": (
            "normal_equation_stationarity"
        ),
        "pressure_representability_distance_gate_applied": False,
        "pressure_representability_claimed": False,
        "pressure_representability_residual_norm": 0.25,
        "pressure_representability_relative_residual": 0.025,
        "pressure_representability_normal_residual_norm": 0.01,
        "pressure_representability_relative_normal_residual": 0.001,
        "pressure_representability_pressure_norm": 2.5,
        "pressure_representability_iterations": 7,
        "pressure_representability_converged": True,
        "pressure_representability_breakdown": False,
        "pressure_representability_norm": "constrained_reduced_coefficient_l2",
        "pressure_representability_load": (
            "prescribed_external_pressure_plus_surface_area_variation_plus_"
            "young_wall_energy_plus_gravitational_potential"
        ),
    }
    record.update(update)
    metrics = {
        "diagnostics": {"free_surface_conservative_balances": [record]},
    }
    args = argparse.Namespace(
        require_free_surface_pressure_representability_diagnostic=True,
    )

    errors = smoke.free_surface_pressure_representability_errors(metrics, args)

    assert errors
    assert any(expected in error for error in errors)


def test_free_surface_conservative_balance_gate_fails_closed_and_enables_solver(
        monkeypatch):
    smoke = _load_smoke_module()

    class GateArgs:
        enable_free_surface_conservative_balance_diagnostic = False
        require_free_surface_conservative_balance = True
        max_free_surface_conservative_balance_normalized_imbalance = None

        def __getattr__(self, _name):
            return None

    args = GateArgs()
    metrics = {
        "diagnostics": {"free_surface_conservative_balances": [{
            "available": 0,
            "reason": "operator_not_installed",
        }]},
    }

    errors = smoke.free_surface_conservative_balance_errors(metrics, args)
    assert len(errors) == 1
    assert "operator_not_installed" in errors[0]

    monkeypatch.setenv(
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", "0")
    env = smoke.solver_environment(args)
    assert env[
        "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"] == "1"


def test_free_surface_balance_assemblies_do_not_inflate_production_efficiency_metrics():
    smoke = _load_smoke_module()
    diagnostics = smoke.parse_solver_diagnostics("")
    diagnostic_ops = sorted(
        smoke.FREE_SURFACE_CONSERVATIVE_BALANCE_OPERATOR_TAGS)
    diagnostics["assembly_timings"] = [
        {"op": "equations", "total": 1.0},
        *({"op": op, "total": 0.1} for op in diagnostic_ops),
    ]
    diagnostics["newton_assemblies"] = [
        {"op": "equations", "phase": "jacobian_and_residual",
         "sync_point": "JacobianAndResidualAssembly",
         "want_matrix": 1, "want_vector": 1, "iteration": 0},
        *({"op": op, "phase": "free_surface_conservative_balance",
           "sync_point": "JacobianAndResidualAssembly",
           "want_matrix": int(op.endswith("pressure_representability_pair")),
           "want_vector": int(not op.endswith("pressure_representability_pair")),
           "iteration": 0}
          for op in diagnostic_ops),
    ]
    diagnostics["time_loop"]["summary"] = {
        "accepted_steps": 1,
        "nonlinear_iterations_total": 1,
    }
    metrics = {}

    smoke.add_diagnostic_metrics(metrics, diagnostics)

    assert metrics["diagnostic_assembly_timing_count"] == 1
    assert metrics["diagnostic_assembly_timings_per_accepted_step"] == 1.0
    assert metrics[
        "diagnostic_extra_assembly_timings_per_accepted_step"] == 0.0
    assert metrics["diagnostic_newton_assembly_count"] == 1
    assert metrics["diagnostic_newton_assemblies_per_accepted_step"] == 1.0
    assert metrics["diagnostic_newton_matrix_assembly_count"] == 1
    assert metrics["diagnostic_newton_vector_assembly_count"] == 1
    assert metrics[
        "diagnostic_free_surface_conservative_balance_assembly_timing_count"
    ] == 4
    assert metrics[
        "diagnostic_free_surface_pressure_representability_assembly_timing_count"
    ] == 1
    assert metrics[
        "diagnostic_free_surface_conservative_balance_newton_assembly_count"
    ] == 4
    assert metrics[
        "diagnostic_free_surface_conservative_balance_newton_matrix_assembly_count"
    ] == 1
    assert metrics[
        "diagnostic_free_surface_conservative_balance_newton_vector_assembly_count"
    ] == 3
    assert metrics[
        "diagnostic_free_surface_pressure_representability_newton_assembly_count"
    ] == 1
    assert metrics[
        "diagnostic_free_surface_pressure_representability_newton_matrix_assembly_count"
    ] == 1


def test_parse_solver_diagnostics_accepts_outer_fixed_point_nonlinear_record():
    smoke = _load_smoke_module()
    output = (
        "[svMultiPhysics::Application] TimeLoop: nonlinear_done step=0 "
        "time=0 converged=1 iters=14 ||r||=4.8e-11 "
        "outer_iters=5 inner_iters_total=14 outer_state_change_norm=0 "
        "||r_field||=4.8e-11 ||r_aux||=0 "
        "(linear: converged=1 iters=31 rel=4.2e-8)"
    )

    diagnostics = smoke.parse_solver_diagnostics(output)

    records = diagnostics["time_loop"]["nonlinear_records"]
    assert len(records) == 1
    assert records[0]["converged"] == 1
    assert records[0]["outer_iterations"] == 5
    assert records[0]["inner_iterations_total"] == 14
    assert records[0]["outer_state_change_norm"] == 0.0
    assert records[0]["linear_converged"] == 1
    summary = smoke.summarize_time_loop(diagnostics["time_loop"])
    assert summary["external_state_fixed_point_records"] == 1
    assert summary["outer_iterations_max"] == 5
    assert summary["inner_iterations_total_max"] == 14
    assert summary["outer_state_change_norm"]["max"] == 0.0

    rejected_output = (
        "[svMultiPhysics::Application] TimeLoop: step_rejected step=0 "
        "time=0 dt=0.001 reason=NonlinearFailure "
        "(newton: converged=0 iters=19 outer_iters=3 "
        "inner_iters_total=19 ||r||=2e-5 ||r_field||=2e-5 "
        "||r_aux||=0)"
    )
    rejected = smoke.parse_solver_diagnostics(rejected_output)["time_loop"][
        "rejected_steps"]
    assert len(rejected) == 1
    assert rejected[0]["outer_iterations"] == 3
    assert rejected[0]["inner_iterations_total"] == 19


def test_capillary_wave_boundary_contract_gate_rejects_retired_transport():
    smoke = _load_smoke_module()
    args = argparse.Namespace(high_order_capillary_wave_smoke=True)
    metrics = {
        "capillary_wave_boundary_contract_valid": False,
        "capillary_wave_boundary_contract_errors": [
            "capillary-wave transport must use the pde_harmonic extension"
        ],
    }

    errors = smoke.capillary_wave_boundary_contract_errors(metrics, args)

    assert len(errors) == 1
    assert "pde_harmonic" in errors[0]


def test_capillary_stability_errors_reject_unstable_time_loop_and_speed():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_capillary_rejected_steps=0,
        max_capillary_dt_updates=0,
        max_capillary_speed_per_surface_tension=2.0,
        max_capillary_nonlinear_residual=1.0e-6,
        max_capillary_linear_relative_residual=1.0e-4,
    )
    metrics = {
        "surface_tension": 0.5,
        "max_speed": 2.0,
        "time_loop": {
            "summary": {
                "rejected_steps": 1,
                "dt_updates": 2,
                "nonlinear_residual": {"max": 2.0e-6},
                "linear_relative_residual": {"max": 2.0e-4},
            },
        },
    }

    errors = smoke.capillary_stability_errors(metrics, args)

    assert len(errors) == 5
    assert any("rejected steps" in error for error in errors)
    assert any("dt updates" in error for error in errors)
    assert any("speed per surface tension" in error for error in errors)
    assert any("nonlinear residual" in error for error in errors)
    assert any("linear relative residual" in error for error in errors)
    assert metrics["capillary_stability_speed_per_surface_tension"] == 4.0


def _curvature_projection_state(args):
    """Names of the retired curvature-projection settings found in args."""
    return sorted(
        name for name in vars(args)
        if "curvature_projection" in name or name in (
            "projected_curvature_field",
            "max_capillary_curvature_relative_error",
        )
    )


def test_capillary_droplet_defaults_enable_equilibrium_gates():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        high_order_capillary_droplet_equilibrium_smoke=True,
        case=None,
        steps=None,
        timeout_seconds=None,
        max_solver_elapsed_seconds_per_accepted_step=None,
        min_max_speed=1.0e-2,
        min_wet_mean_speed=2.5e-4,
        min_gate_mean_ux=1.0e-4,
        min_front_mean_ux=1.0e-4,
    )

    smoke.apply_high_order_capillary_droplet_equilibrium_smoke_defaults(args)

    assert args.case == ["droplet2d"]
    assert args.steps == 3
    assert args.use_high_order_implicit_cuts is True
    assert args.required_implicit_cut_backend_qualification == "ProductionQualified"
    assert args.surface_tension == 0.5
    # SurfaceStress reads no curvature field; decision D48 retired the
    # level-set curvature projection.
    assert _curvature_projection_state(args) == []
    assert args.max_capillary_pressure_jump_relative_error == 0.15
    assert args.max_capillary_rejected_steps == 0
    assert args.max_capillary_dt_updates == 0
    assert args.max_capillary_speed_per_surface_tension == 1.0e-5
    assert args.max_capillary_balance_speed_per_surface_tension == 1.0e-5
    assert args.linear_solver_type == "gmres"
    assert args.linear_algebra_backend == "fsils"
    assert args.linear_preconditioner == "rcs"
    assert args.linear_max_iterations == 100
    assert args.linear_krylov_space_dimension == 50
    assert args.linear_relative_tolerance == 1.0e-8
    assert args.linear_absolute_tolerance == 1.0e-10
    assert args.require_eigen_factorization_diagnostics is False
    assert args.enable_fsils_matrix_diagnostics is True
    assert args.require_fsils_matrix_diagnostics is True
    assert args.max_fsils_matrix_zero_rows == 0
    assert args.max_fsils_matrix_missing_diag == 0
    assert args.max_fsils_matrix_diag_col_mismatch == 0
    assert args.max_fsils_matrix_duplicate_diag_entries == 0
    assert args.max_fsils_matrix_duplicate_diag_rows == 0
    assert args.max_fsils_matrix_zero_diag == 0
    assert args.max_fsils_matrix_nonfinite_entries == 0
    assert args.max_solver_elapsed_seconds_per_accepted_step is None
    assert getattr(args, "max_time_loop_nonlinear_iterations_per_step", None) is None
    assert getattr(args, "max_time_loop_linear_iterations_per_step", None) is None
    assert args.min_max_speed == 0.0
    assert args.min_wet_mean_speed == 0.0


def test_physical_surface_stress_defaults_do_not_reintroduce_resource_ceilings():
    smoke = _load_smoke_module()
    common = dict(
        use_high_order_implicit_cuts=True,
        generated_interface_geometry=None,
        implicit_cut_quadrature_backend=None,
        implicit_cut_fallback_policy=None,
        implicit_cut_root_tolerance=None,
        implicit_cut_max_subdivision_depth=None,
        generated_interface_quadrature_order=None,
        interface_quadrature_order=None,
        volume_quadrature_order=None,
        linear_algebra_backend="fsils",
        disable_cut_stabilization=False,
        mms_nx=None,
        mms_ny=None,
        max_diagnostic_assembly_timings_per_step=None,
        max_diagnostic_extra_assembly_timings_per_step=None,
        max_diagnostic_cut_context_rebuilds_per_step=None,
        max_diagnostic_process_rss_kb=None,
        max_diagnostic_process_rss_growth_kb=None,
        max_diagnostic_process_basis_cache_entries=None,
        max_diagnostic_process_basis_cache_entry_growth=None,
        expect_generated_interface_geometry=None,
        expect_implicit_cut_quadrature_backend=None,
        expect_selected_implicit_cut_quadrature_backend=None,
        expect_implicit_cut_fallback_policy=None,
        max_diagnostic_implicit_cut_fallback_cells=0,
        min_diagnostic_achieved_volume_quadrature_order=2,
    )
    args = argparse.Namespace(
        **common,
        high_order_capillary_droplet_equilibrium_smoke=True,
        high_order_capillary_wave_smoke=False,
    )

    smoke.apply_high_order_implicit_defaults(args)

    assert args.max_diagnostic_assembly_timings_per_step is None
    assert args.max_diagnostic_extra_assembly_timings_per_step is None
    assert args.max_diagnostic_cut_context_rebuilds_per_step is None
    assert args.max_diagnostic_process_rss_kb is None
    assert args.max_diagnostic_process_rss_growth_kb is None
    assert args.max_diagnostic_process_basis_cache_entries is None
    assert args.max_diagnostic_process_basis_cache_entry_growth is None

    explicit = argparse.Namespace(
        **{
            **common,
            "max_diagnostic_assembly_timings_per_step": 9.0,
            "max_diagnostic_process_basis_cache_entries": 12,
        },
        high_order_capillary_droplet_equilibrium_smoke=False,
        high_order_capillary_wave_smoke=True,
    )
    smoke.apply_high_order_implicit_defaults(explicit)
    assert explicit.max_diagnostic_assembly_timings_per_step == 9.0
    assert explicit.max_diagnostic_process_basis_cache_entries == 12


def test_capillary_wave_defaults_enable_reference_profile_gates():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        high_order_capillary_wave_smoke=True,
        case=None,
        steps=None,
        time_step_size=None,
        timeout_seconds=None,
        max_solver_elapsed_seconds_per_accepted_step=None,
        min_max_speed=1.0e-2,
        min_wet_mean_speed=2.5e-4,
        min_gate_mean_ux=1.0e-4,
        min_front_mean_ux=1.0e-4,
    )

    smoke.apply_high_order_capillary_wave_smoke_defaults(args)

    assert args.case == ["capillarywave2d"]
    assert args.steps == 107
    assert args.time_step_size == 2.0e-3
    phase_per_step = (
        smoke.capillary_wave_omega(args.surface_tension) * args.time_step_size
    )
    assert (
        args.steps * phase_per_step
        >= smoke.CAPILLARY_WAVE_MINIMUM_FREQUENCY_PHASE_SPAN
    )
    assert (
        (args.steps - 1) * phase_per_step
        < smoke.CAPILLARY_WAVE_MINIMUM_FREQUENCY_PHASE_SPAN
    )
    assert args.use_high_order_implicit_cuts is True
    assert args.require_reference_profile_comparison is True
    assert args.enable_physical_history_instrumentation is True
    assert args.surface_tension == 50.0
    assert args.advection_velocity_extension_method == "pde_harmonic"
    assert _curvature_projection_state(args) == []
    assert args.max_capillary_wave_frequency_relative_error == 0.10
    assert args.max_capillary_wave_profile_relative_error == 0.25
    assert args.max_capillary_wave_mean_offset == 4.0e-3
    assert (
        args.max_capillary_wave_temporal_liquid_volume_relative_drift
        == smoke.CAPILLARY_WAVE_MAX_TEMPORAL_LIQUID_VOLUME_RELATIVE_DRIFT
        == 1.0e-5
    )
    assert args.linear_solver_type == "gmres"
    assert args.linear_algebra_backend == "fsils"
    assert args.linear_preconditioner == "rcs"
    assert args.linear_krylov_space_dimension == 50
    assert args.require_eigen_factorization_diagnostics is False
    assert args.enable_fsils_matrix_diagnostics is True
    assert args.require_fsils_matrix_diagnostics is True
    assert args.max_fsils_matrix_zero_rows == 0
    assert args.max_fsils_matrix_missing_diag == 0
    assert args.max_fsils_matrix_diag_col_mismatch == 0
    assert args.max_fsils_matrix_duplicate_diag_entries == 0
    assert args.max_fsils_matrix_duplicate_diag_rows == 0
    assert args.max_fsils_matrix_zero_diag == 0
    assert args.max_fsils_matrix_nonfinite_entries == 0
    assert args.reference_profile_sample_radius == 0.02
    assert args.max_reference_profile_rmse == 0.01
    assert args.max_solver_elapsed_seconds_per_accepted_step is None
    assert getattr(args, "max_time_loop_nonlinear_iterations_per_step", None) is None
    assert getattr(args, "max_time_loop_linear_iterations_per_step", None) is None
    assert args.min_interface_height_change == 1.0e-7
    assert args.min_wet_mean_speed == 0.0
    assert args.require_compiled_cut_volume_jit is True
    assert args.enable_jit_specialization_trace is True
    assert args.enable_jit_cache_diagnostics is True


def test_capillary_compiled_cut_volume_jit_gate_accepts_complete_evidence():
    smoke = _load_smoke_module()
    diagnostics = {
        "jit_specialization_traces": [
            {
                "event": "generic_compile",
                "kind": "SymbolicNonlinearFormKernel",
            },
            {
                "event": "compile",
                "trigger": "runtime",
                "domain": "CutVolume",
                "role": "Tangent",
            },
            {
                "event": "compile",
                "trigger": "runtime",
                "domain": "CutVolume",
                "role": "Residual",
            },
        ],
        "jit_cache_diagnostics": [{"groups": 2, "local_stores": 2}],
        "jit_failure_messages": [],
    }

    assert smoke.compiled_cut_volume_jit_errors(diagnostics) == []


def test_capillary_compiled_cut_volume_jit_gate_rejects_missing_or_failed_evidence():
    smoke = _load_smoke_module()
    diagnostics = {
        "jit_specialization_traces": [
            {
                "event": "compile_failed",
                "trigger": "runtime",
                "domain": "CutVolume",
                "role": "Tangent",
            },
        ],
        "jit_cache_diagnostics": [],
        "jit_failure_messages": ["JIT: runtime failure in computeCell"],
    }

    errors = smoke.compiled_cut_volume_jit_errors(diagnostics)

    assert any("generic JIT compile evidence" in error for error in errors)
    assert any("JIT cache diagnostics" in error for error in errors)
    assert any("Tangent, Residual" in error for error in errors)
    assert any("compile/runtime failure" in error for error in errors)


def test_compiled_cut_volume_jit_gate_forces_runtime_policy_and_diagnostics(monkeypatch):
    smoke = _load_smoke_module()

    class GateArgs:
        require_compiled_cut_volume_jit = True

        def __getattr__(self, _name):
            return None

    monkeypatch.setenv("SVMP_OOP_JIT_ENABLE", "0")
    monkeypatch.setenv("SVMP_OOP_JIT_SPECIALIZATION_ENABLE", "0")

    env = smoke.solver_environment(GateArgs())

    assert env["SVMP_OOP_JIT_ENABLE"] == "1"
    assert env["SVMP_OOP_JIT_SPECIALIZATION_ENABLE"] == "1"
    assert env["SVMP_JIT_TRACE_SPECIALIZATION"] == "1"
    assert env["SVMP_JIT_CACHE_DIAGNOSTICS"] == "1"


def test_solver_diagnostics_capture_jit_compile_and_runtime_failures():
    smoke = _load_smoke_module()
    diagnostics = smoke.parse_solver_diagnostics("\n".join([
        "[WARN] JIT: failed to compile specialized variant for kernel 'ns'",
        "[WARN] JIT: runtime failure in computeCell for kernel 'ns'",
        "[WARN] JIT requested for kernel 'ns', but unavailable; using interpreter.",
    ]))

    assert len(diagnostics["jit_failure_messages"]) == 3


def test_capillary_wave_defaults_preserve_explicit_step_count():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        high_order_capillary_wave_smoke=True,
        case=None,
        steps=3,
        time_step_size=None,
        timeout_seconds=None,
        max_solver_elapsed_seconds_per_accepted_step=None,
        min_max_speed=1.0e-2,
        min_wet_mean_speed=2.5e-4,
        min_gate_mean_ux=1.0e-4,
        min_front_mean_ux=1.0e-4,
    )

    smoke.apply_high_order_capillary_wave_smoke_defaults(args)

    assert args.steps == 3
    assert _curvature_projection_state(args) == []


def test_capillary_convergence_rate_errors_reject_low_rate():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        min_capillary_convergence_rate=1.5,
        min_capillary_convergence_points=2,
        capillary_convergence_resolution_key="nx",
        capillary_convergence_metric=["capillary_pressure_jump_relative_error"],
    )
    probes = [
        {
            "passed": True,
            "nx": 8,
            "capillary_pressure_jump_relative_error": 0.20,
        },
        {
            "passed": True,
            "nx": 16,
            "capillary_pressure_jump_relative_error": 0.12,
        },
    ]

    errors = smoke.capillary_convergence_rate_errors(probes, args)

    assert len(errors) == 1
    assert "convergence rate" in errors[0]
    assert "capillary_pressure_jump_relative_error" in errors[0]


def test_capillary_convergence_rate_errors_accept_expected_rate():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        min_capillary_convergence_rate=1.5,
        min_capillary_convergence_points=3,
        capillary_convergence_resolution_key="nx",
        capillary_convergence_metric=[
            "capillary_wave_profile_relative_error,"
            "capillary_pressure_jump_relative_error"
        ],
    )
    probes = [
        {
            "passed": True,
            "nx": 8,
            "capillary_wave_profile_relative_error": 0.16,
            "capillary_pressure_jump_relative_error": 0.08,
        },
        {
            "passed": True,
            "nx": 16,
            "capillary_wave_profile_relative_error": 0.04,
            "capillary_pressure_jump_relative_error": 0.02,
        },
        {
            "passed": True,
            "nx": 32,
            "capillary_wave_profile_relative_error": 0.01,
            "capillary_pressure_jump_relative_error": 0.005,
        },
    ]

    errors = smoke.capillary_convergence_rate_errors(probes, args)

    assert errors == []


def test_capillary_convergence_rate_errors_require_enough_samples():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        min_capillary_convergence_rate=1.0,
        min_capillary_convergence_points=2,
        capillary_convergence_resolution_key="nx",
        capillary_convergence_metric=["capillary_pressure_jump_relative_error"],
    )
    probes = [
        {
            "passed": True,
            "nx": 8,
            "capillary_pressure_jump_relative_error": 0.1,
        },
    ]

    errors = smoke.capillary_convergence_rate_errors(probes, args)

    assert len(errors) == 1
    assert "usable sample" in errors[0]


def test_capillary_convergence_rate_errors_require_a_metric():
    # The default metric was the projected-curvature error, retired with the
    # curvature projection (decision D48).
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        min_capillary_convergence_rate=1.0,
        min_capillary_convergence_points=2,
        capillary_convergence_resolution_key="nx",
        capillary_convergence_metric=None,
    )
    probes = [
        {"passed": True, "nx": 8, "capillary_pressure_jump_relative_error": 0.1},
        {"passed": True, "nx": 16, "capillary_pressure_jump_relative_error": 0.05},
    ]

    errors = smoke.capillary_convergence_rate_errors(probes, args)

    assert errors == [
        "capillary convergence requires --capillary-convergence-metric"
    ]


def test_curvature_projection_options_fail_closed(capsys):
    smoke = _load_smoke_module()
    options = smoke.RETIRED_CURVATURE_PROJECTION_OPTIONS
    assert len(options) == len({option for option, _ in options}) == 37
    for option, flag in options:
        with pytest.raises(SystemExit) as raised:
            smoke.main(["--case", "mini2d", option] + ([] if flag else ["1"]))
        assert raised.value.code == 2
        error = capsys.readouterr().err
        assert f"{option}: the level-set curvature projection was retired" in error
        assert "decision D48" in error and "SurfaceStress" in error

    # Every retired option of one command is named, once.
    with pytest.raises(SystemExit):
        smoke.main([
            "--case", "droplet2d",
            "--high-order-capillary-droplet-equilibrium-smoke",
            "--projected-curvature-field", "kappa_projected",
            "--require-curvature-projection-diagnostics",
            "--projected-curvature-field", "kappa",
        ])
    error = capsys.readouterr().err
    assert (
        "--projected-curvature-field, --require-curvature-projection-diagnostics:"
        in error
    )
    assert error.count("--projected-curvature-field") == 1


def test_retired_wet_extension_option_fails_closed(capsys):
    smoke = _load_smoke_module()
    for option, flag in smoke.RETIRED_WET_EXTENSION_OPTIONS:
        for method in ("wall_compatible_normal", "nearest_interface_point",
                       "pde_harmonic"):
            with pytest.raises(SystemExit) as raised:
                smoke.main(["--case", "mini2d", option] +
                           ([] if flag else [method]))
            assert raised.value.code == 2
            error = capsys.readouterr().err
            assert f"{option}: the algebraic wall-compatible wet extension" in error
            assert "decisions D47 and D55" in error


def test_solver_elapsed_time_errors_reject_runtime_budget_overrun():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_solver_elapsed_wall_seconds=10.0,
        max_solver_elapsed_seconds_per_accepted_step=1.0,
    )
    metrics = {
        "solver_elapsed_wall_seconds": 12.0,
        "result_step": 6,
    }

    errors = smoke.solver_elapsed_time_errors(metrics, args)

    assert len(errors) == 2
    assert any("wall time" in error for error in errors)
    assert any("per accepted step" in error for error in errors)
    assert metrics["solver_elapsed_seconds_per_accepted_step"] == 2.0


def test_time_loop_convergence_errors_reject_iteration_ceiling_overrun():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        require_time_loop_convergence=True,
        enable_adaptive_time_loop=False,
        max_time_loop_nonlinear_iterations_per_step=3,
        max_time_loop_linear_iterations_per_step=10,
    )
    metrics = {
        "steps": 5,
        "time_loop": {
            "summary": {
                "accepted_steps": 4,
                "all_nonlinear_converged": False,
                "all_linear_converged": False,
                "nonlinear_iterations_max": 4,
                "linear_iterations_max": 11,
            }
        },
    }

    errors = smoke.time_loop_convergence_errors(metrics, args)

    assert len(errors) == 5
    assert any("accepted steps" in error for error in errors)
    assert any("not all nonlinear" in error for error in errors)
    assert any("not all linear" in error for error in errors)
    assert any("nonlinear iterations" in error for error in errors)
    assert any("linear iterations" in error for error in errors)


def test_time_loop_outer_fixed_point_uses_explicit_iteration_ceiling_names():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        require_time_loop_convergence=True,
        enable_adaptive_time_loop=False,
        max_time_loop_nonlinear_iterations_per_step=None,
        max_time_loop_linear_iterations_per_step=None,
        max_time_loop_outer_iterations_per_step=4,
        max_time_loop_inner_iterations_total_per_step=12,
    )
    metrics = {
        "steps": 1,
        "time_loop": {
            "summary": {
                "accepted_steps": 1,
                "all_nonlinear_converged": True,
                "all_linear_converged": True,
                "outer_iterations_max": 5,
                "inner_iterations_total_max": 14,
            }
        },
    }

    errors = smoke.time_loop_convergence_errors(metrics, args)

    assert len(errors) == 2
    assert any("outer iterations" in error for error in errors)
    assert any("total inner iterations" in error for error in errors)


def test_adaptive_failure_uses_solver_controls_for_requested_horizon():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        require_time_loop_convergence=True,
        enable_adaptive_time_loop=True,
        max_time_loop_nonlinear_iterations_per_step=None,
        max_time_loop_linear_iterations_per_step=None,
    )
    metrics = {
        "solver_controls": {
            "time_stepping": {
                "number_of_time_steps": 562,
                "time_step_size": 5.0e-4,
            }
        },
        "time_loop": {
            "summary": {
                "accepted_steps": 1,
                "final_accepted_time": 5.0e-4,
                "all_nonlinear_converged": True,
                "all_linear_converged": True,
                "nonlinear_iterations_max": 1,
                "linear_iterations_max": 2,
            }
        },
    }

    errors = smoke.time_loop_convergence_errors(metrics, args)

    assert len(errors) == 2
    assert any("accepted steps 1 below requested steps 562" in error
               for error in errors)
    assert any("final accepted time 0.0005 below requested time 0.281" in error
               for error in errors)


def test_sessile_physical_errors_accept_solution_derived_metrics_within_bounds():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_sessile_contact_angle_error_degrees=5.0,
        max_sessile_pressure_jump_relative_error=0.15,
        max_sessile_liquid_area_relative_error=0.05,
        max_sessile_parasitic_capillary_number=1.0e-2,
        require_ren_e_speed_sign=True,
        max_ren_e_speed_relative_error=0.50,
    )
    metrics = {
        "sessile_final_fitted_circle_contact_angle_absolute_error_degrees": 2.0,
        "sessile_final_pressure_jump_relative_error": 0.10,
        "sessile_final_liquid_area_relative_error": 0.03,
        "sessile_final_parasitic_capillary_number": 5.0e-3,
        "ren_e_contact_fluid_evaluation_source": (
            smoke.GENERALIZED_ALPHA_REN_E_VELOCITY_SOURCE),
        "ren_e_contact_fluid_speed_sign_agrees": True,
        "ren_e_contact_fluid_speed_relative_error": 0.25,
    }

    assert smoke.sessile_physical_errors(metrics, args) == []


def test_sessile_physical_errors_reject_each_out_of_bound_or_wrong_sign_metric():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_sessile_contact_angle_error_degrees=5.0,
        max_sessile_pressure_jump_relative_error=0.15,
        max_sessile_liquid_area_relative_error=0.05,
        max_sessile_parasitic_capillary_number=1.0e-2,
        require_ren_e_speed_sign=True,
        max_ren_e_speed_relative_error=0.50,
    )
    metrics = {
        "sessile_final_fitted_circle_contact_angle_absolute_error_degrees": 6.0,
        "sessile_final_pressure_jump_relative_error": 0.16,
        "sessile_final_liquid_area_relative_error": 0.06,
        "sessile_final_parasitic_capillary_number": 2.0e-2,
        "ren_e_contact_fluid_evaluation_source": (
            smoke.GENERALIZED_ALPHA_REN_E_VELOCITY_SOURCE),
        "ren_e_contact_fluid_speed_sign_agrees": False,
        "ren_e_contact_fluid_speed_relative_error": 0.60,
    }

    errors = smoke.sessile_physical_errors(metrics, args)

    assert len(errors) == 6
    assert any("contact-angle" in error for error in errors)
    assert any("pressure-jump" in error for error in errors)
    assert any("liquid-area" in error for error in errors)
    assert any("parasitic capillary" in error for error in errors)
    assert any("speed relative error" in error for error in errors)
    assert any("advancing/receding sign" in error for error in errors)


def test_dynamic_contact_operator_diagnostic_is_parsed_and_promoted():
    smoke = _load_smoke_module()
    output = (
        "[INFO] DynamicContactAngle operator-consistent contact geometry "
        "diagnostic=dynamic_contact_operator_angle status=available "
        "normal_source=generated_interface_rule_geometry samples=2 "
        "mean_dynamic_cos=0.1032814350927828 "
        "mean_young_gap=-0.1032814350927828 "
        "min_wall_tangential_normal_norm=0.994652172955539 "
        "transversality_satisfied=true"
    )
    diagnostics = smoke.parse_solver_diagnostics(output)
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)

    assert len(diagnostics["dynamic_contact_operator_angles"]) == 1
    record = diagnostics["dynamic_contact_operator_angles"][0]
    assert record["status"] == "available"
    assert math.isclose(record["mean_dynamic_cos"], 0.1032814350927828)
    assert record["transversality_satisfied"] is True
    assert metrics["diagnostic_dynamic_contact_operator_angle_count"] == 1
    assert metrics[
        "diagnostic_dynamic_contact_operator_angle_available_count"] == 1
    assert metrics["latest_dynamic_contact_operator_angle"] == record
    assert math.isclose(
        metrics[
            "diagnostic_dynamic_contact_operator_angle_min_wall_tangential_normal_norm"
        ], 0.994652172955539)


def test_sessile_physical_errors_do_not_accept_missing_solved_field_metric():
    smoke = _load_smoke_module()
    args = argparse.Namespace(
        max_sessile_contact_angle_error_degrees=None,
        max_sessile_pressure_jump_relative_error=0.15,
        max_sessile_liquid_area_relative_error=None,
        max_sessile_parasitic_capillary_number=None,
        require_ren_e_speed_sign=False,
        max_ren_e_speed_relative_error=None,
    )

    errors = smoke.sessile_physical_errors({}, args)

    assert errors == [
        "sessile pressure-jump relative error is unavailable from the solved time history"
    ]


def test_output_free_run_cannot_bypass_enabled_sessile_physical_gate():
    smoke = _load_smoke_module()

    class DefaultNoneArgs(argparse.Namespace):
        def __getattr__(self, _name):
            return None

    args = DefaultNoneArgs(
        max_sessile_contact_angle_error_degrees=None,
        max_sessile_pressure_jump_relative_error=0.15,
        max_sessile_liquid_area_relative_error=None,
        max_sessile_parasitic_capillary_number=None,
        require_ren_e_speed_sign=False,
        max_ren_e_speed_relative_error=None,
    )
    metrics = {
        "case": "sessile2d",
        "diagnostics": {},
        "output_metrics_skipped": True,
        "output_metrics_skip_reason": "VTK output disabled",
    }

    errors = smoke.evaluate(metrics, args)

    assert (
        "sessile pressure-jump relative error is unavailable from the solved time history"
        in errors
    )


def test_fsils_accepted_true_residual_gate_accepts_explicit_small_inexact_solve():
    smoke = _load_smoke_module()
    args = argparse.Namespace(max_fsils_accepted_true_residual_norm=1.0e-9)
    metrics = {
        "diagnostics": {
            "fsils_solve_summaries": [
                {"converged": 0, "final_residual_norm": 5.0e-10},
                {"converged": 1, "final_residual_norm": 2.0e-8},
            ]
        }
    }

    assert smoke.fsils_accepted_true_residual_errors(metrics, args) == []


def test_fsils_accepted_true_residual_gate_rejects_large_or_missing_residual():
    smoke = _load_smoke_module()
    args = argparse.Namespace(max_fsils_accepted_true_residual_norm=1.0e-9)
    metrics = {
        "diagnostics": {
            "fsils_solve_summaries": [
                {"converged": 0, "final_residual_norm": 2.0e-9},
                {"converged": False},
            ]
        }
    }

    errors = smoke.fsils_accepted_true_residual_errors(metrics, args)

    assert len(errors) == 2
    assert any("2e-09 exceeds 1e-09" in error for error in errors)
    assert any("no finite assembled true residual" in error for error in errors)


def test_fsils_accepted_true_residual_gate_rejects_invalid_threshold():
    smoke = _load_smoke_module()
    args = argparse.Namespace(max_fsils_accepted_true_residual_norm=-1.0)

    assert smoke.fsils_accepted_true_residual_errors({}, args) == [
        "maximum accepted FSILS true residual must be finite and nonnegative"
    ]


def test_fsils_diag_col_mismatch_is_parsed_aggregated_and_gated():
    smoke = _load_smoke_module()
    solver_output = "\n".join((
        "[INFO] FsilsLinearSolver: prepared matrix diagnostics "
        "diagnostic=fsils_prepared_matrix rows=324 zero_rows=0 "
        "missing_diag=0 diag_col_mismatch=0 duplicate_diag_entries=0 "
        "duplicate_diag_rows=0 zero_diag=0",
        "[INFO] FsilsLinearSolver: prepared matrix diagnostics "
        "diagnostic=fsils_prepared_matrix rows=324 zero_rows=0 "
        "missing_diag=0 diag_col_mismatch=2 duplicate_diag_entries=3 "
        "duplicate_diag_rows=2 zero_diag=0",
    ))

    diagnostics = smoke.parse_solver_diagnostics(solver_output)
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)

    assert diagnostics["fsils_prepared_matrices"][0]["diag_col_mismatch"] == 0
    assert diagnostics["fsils_prepared_matrices"][1]["diag_col_mismatch"] == 2
    assert metrics[
        "diagnostic_fsils_prepared_matrix_max_diag_col_mismatch"
    ] == 2
    assert metrics[
        "diagnostic_fsils_prepared_matrix_max_duplicate_diag_entries"
    ] == 3
    assert metrics[
        "diagnostic_fsils_prepared_matrix_max_duplicate_diag_rows"
    ] == 2
    assert smoke.fsils_matrix_diag_col_mismatch_errors(
        metrics,
        argparse.Namespace(max_fsils_matrix_diag_col_mismatch=2),
    ) == []
    assert smoke.fsils_matrix_diag_col_mismatch_errors(
        metrics,
        argparse.Namespace(max_fsils_matrix_diag_col_mismatch=0),
    ) == [
        "FSILS prepared-matrix diagonal-column mismatches 2 exceed 0"
    ]
    assert smoke.fsils_matrix_duplicate_diag_errors(
        metrics,
        argparse.Namespace(
            max_fsils_matrix_duplicate_diag_entries=3,
            max_fsils_matrix_duplicate_diag_rows=2,
        ),
    ) == []
    assert smoke.fsils_matrix_duplicate_diag_errors(
        metrics,
        argparse.Namespace(
            max_fsils_matrix_duplicate_diag_entries=0,
            max_fsils_matrix_duplicate_diag_rows=0,
        ),
    ) == [
        "FSILS prepared-matrix duplicate diagonal entries 3 exceed 0",
        "FSILS prepared-matrix rows with duplicate diagonals 2 exceed 0",
    ]


def test_fsils_diag_col_mismatch_gate_requires_metric_when_enabled():
    smoke = _load_smoke_module()

    assert smoke.fsils_matrix_diag_col_mismatch_errors(
        {},
        argparse.Namespace(max_fsils_matrix_diag_col_mismatch=0),
    ) == [
        "FSILS prepared-matrix diagonal-column mismatch diagnostics are unavailable"
    ]


def test_fsils_duplicate_diag_gate_fails_closed_for_legacy_parser_record():
    smoke = _load_smoke_module()
    diagnostics = smoke.parse_solver_diagnostics(
        "[INFO] diagnostic=fsils_prepared_matrix rows=324 zero_diag=0"
    )
    metrics = {}
    smoke.add_diagnostic_metrics(metrics, diagnostics)

    assert smoke.fsils_matrix_duplicate_diag_errors(
        metrics,
        argparse.Namespace(
            max_fsils_matrix_duplicate_diag_entries=0,
            max_fsils_matrix_duplicate_diag_rows=0,
        ),
    ) == [
        "FSILS prepared-matrix duplicate diagonal entries diagnostics are unavailable",
        "FSILS prepared-matrix rows with duplicate diagonals diagnostics are unavailable",
    ]


def test_qualification_log_uses_compact_diagnostic_evidence(tmp_path):
    smoke = _load_smoke_module()
    run_dir = tmp_path / "preserved_run"
    diagnostics = {
        "counts": {
            "cut_volume_assemblies": 240,
            "free_surface_conservative_balances": 120,
        },
        "cut_volume_assemblies": [
            {"payload": "x" * 4096},
            {"payload": "y" * 4096},
        ],
    }
    probe = {
        "case": "sessile2d",
        "run_dir": str(run_dir),
        "passed": True,
        "diagnostics": diagnostics,
        "diagnostic_free_surface_conservative_balance_count": 120,
    }
    output = tmp_path / "qualification.json"

    smoke.write_qualification_log(
        output,
        tmp_path / "solver",
        [probe],
        complete=True,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    serialized_probe = payload["probes"][0]
    assert payload["schema_version"] == 2
    assert payload["complete"] is True
    assert "diagnostics" not in serialized_probe
    assert serialized_probe[
        "diagnostic_free_surface_conservative_balance_count"
    ] == 120
    assert serialized_probe["diagnostic_evidence"] == {
        "full_records_embedded": False,
        "record_counts": diagnostics["counts"],
        "retention_requires_preserve_run_dir": True,
        "solver_log_path": str(run_dir / "solver_run.log"),
    }
    assert probe["diagnostics"] is diagnostics
    assert output.stat().st_size < 4096
