#!/usr/bin/env python3
"""Write one resolution level of the 2D capillary-wave benchmark (tracker M3).

A deep one-phase liquid layer with zero gravity and exterior pressure
p_ext = 0 is released from rest with the surface elevation
y0 + a0*cos(kx).  Half a wavelength is simulated between two free-slip
walls, which are the mirror planes of the standing cosine mode.  The
amplitude history is compared with Prosperetti's initial-value solution
(prosperetti_reference.py) by verify.py.

Time step (decision D13, 2026-10-05): the lagged normal-increment capillary
term (Surface_tension_semi_implicit = NormalIncrement) is on, and every level
uses 50 steps per inviscid period, one step shared by all levels;
--dt-divisor 2 gives the 100-steps-per-period check.  The earlier protocol, one
shared step at the capillary limit of the finest level (decision D10), is
reproduced by --dt-rule capillary-limit --surface-tension-semi-implicit None.
--transport selects the level-set advection velocity (decision D9).

The case is written for the new OOP solver: solver.xml, an affine Triangle3
background mesh with the initial fields, the four wall face files, and
case.json with every parameter that verify.py needs.  See README.md.

--model two_fluid writes the same wave between two fluids: an upper fluid of
the lower fluid's kinematic viscosity (the registered two-fluid reference,
Denner 2016, needs it) fills a box twice a wavelength high instead of void,
all four walls are free slip for both phases, and the equations are those of
the frozen WP-10 two-fluid deck renderer.  It has no lagged capillary term,
so its time step is the capillary-limit rule (D10) of the two-sided density
sum.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import prosperetti_reference as reference  # noqa: E402


def _load_shared(name: str):
    """A shared deck module of tests/cases/fluid, loaded once."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parents[1] / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# The two-fluid decks from the frozen WP-10 renderer (shared with static_drop_2d).
two_fluid_decks = _load_shared("free_surface_two_fluid_decks")

# ---------------------------------------------------------------------------
# Protocol constants.  They are fixed for every level and every capillary form
# (principle P1); README.md gives the source or the derivation of each one.
# ---------------------------------------------------------------------------
LEVELS = (16, 32, 64)                       # wavelength / h
CAPILLARY_FORMS = ("surface_stress",)
# Decision D48 (2026-10-22) retired the KinematicAreaGradientTraction forms
# (kag_consistent, kag_lumped); SurfaceStress is the only capillary route.
RETIRED_CAPILLARY_FORMS = ("kag_consistent", "kag_lumped")
DT_DIVISORS = (1, 2, 4)                     # time-step study (D10, D13)
# Time-step rule.  "steps-per-period" (protocol since 2026-10-05, D13): the
# inviscid period 2 pi / omega0 in STEPS_PER_PERIOD steps at every level.
# "capillary-limit" (earlier protocol, D10): the largest step within the
# capillary limit of the finest level that divides the run into the outputs.
DT_RULES = ("steps-per-period", "capillary-limit")
DEFAULT_DT_RULE = "steps-per-period"
STEPS_PER_PERIOD = 50
# Semi-implicit capillary term (Surface_tension_semi_implicit, decision D13);
# NormalIncrement since 2026-10-05, None before.
SEMI_IMPLICIT_OPTIONS = ("None", "NormalIncrement")
DEFAULT_SEMI_IMPLICIT = "NormalIncrement"
# Level-set advection velocity (decision D9).  "pde_extension" (default) is
# the harmonic PDE velocity extension with monolithic coupling, as in
# linear_sloshing_2d, static_drop_2d and sessile_drop_2d; "coupled" is the
# fluid velocity itself (dry vertices then carry zero velocity, which D9
# retires).  The algebraic wall-compatible wet extension, the earlier D9
# comparison baseline, was retired (decisions D47 and D55).
TRANSPORTS = ("pde_extension", "coupled")
DEFAULT_TRANSPORT = "pde_extension"
# Accepted-step kinematic reconciliation of the transported level set
# (Enable_kinematic_reconciliation; FE/LevelSet/LevelSetKinematicReconciliation.h):
# each step's change of the sharp liquid area equals the interface flux of the
# transport velocity.  Local and parameter-free; "off" reproduces earlier decks.
KINEMATIC_RECONCILIATION = True
# The method profile of the capillary protocol (decision D47, step P4;
# Physics/Options/FreeSurfaceProfiles.cpp): it states the harmonic PDE
# extension with monolithic coupling (DEFAULT_TRANSPORT), SUPG, kinematic
# reconciliation (KINEMATIC_RECONCILIATION), LinearCorner geometry with
# refreshed-frozen tangents and interface order 2, the cut-facet pressure
# penalty, small-cut aggregation and the semi-implicit term
# DEFAULT_SEMI_IMPLICIT.  A deck writes a key only when its option differs
# from the profile.
FREE_SURFACE_PROFILE = "Capillary@1"
DENSITY = 1.0                               # rho
SURFACE_TENSION = 1.0                       # gamma
WAVELENGTH = 1.0                            # lambda (length unit)
WAVENUMBER = 2.0 * math.pi / WAVELENGTH
AMPLITUDE_OVER_WAVELENGTH = 0.01            # a0 / lambda (Popinet 2009)
DEFAULT_LAPLACE_NUMBER = 3000.0             # La = rho gamma lambda / mu^2 (Popinet 2009)
BOX_WIDTH = 0.5 * WAVELENGTH                # walls at the crest (x = 0) and trough (x = lambda/2)
BOX_HEIGHT = 1.25 * WAVELENGTH
# Mean liquid depth: one wavelength (k H = 2 pi, deep liquid: tanh(kH) = 1 - 7e-6)
# plus an irrational offset, so the mean level lies on no grid line of the
# nested dyadic meshes and the sampled surface cannot pass exactly through a
# vertex.  sqrt(2)/100 keeps min |phi|/h >= 0.03 on all three levels.
MEAN_LEVEL = WAVELENGTH * (1.0 + math.sqrt(2.0) / 100.0)
EXTERNAL_PRESSURE = 0.0
DEFAULT_PERIODS = 4.0                       # run length in inviscid periods 2 pi / omega0
DEFAULT_SNAPSHOTS = 100                     # VTU outputs per run
# Capillary time-step limit (Brackbill, Kothe & Zemach 1992) evaluated with
# the one-sided density sum of a free surface (rho_liquid + rho_void = rho):
#   dt <= sqrt(rho h^3 / (4 pi gamma)) = SAFETY * sqrt(rho h^3 / (2 pi gamma)).
DT_SAFETY = 1.0 / math.sqrt(2.0)
MIN_PHI_OVER_H_WARNING = 1.0e-6             # "vertex touch" warning threshold
LEVEL_SET_FIELD = "phi"
INTERFACE_DOMAIN_ID = "capillary_wave_surface"
WALLS = ("wall_left", "wall_right", "wall_bottom", "wall_top")
# Strong zero-velocity components: the side walls and the bottom are
# impermeable free-slip walls (normal component only); the top boundary is
# in the dry region and never touches the liquid.
WALL_EFFECTIVE_DIRECTION = {"wall_left": "1 0", "wall_right": "1 0",
                            "wall_bottom": "0 1", "wall_top": None}

# Two-fluid model (--model two_fluid).  The liquid below the interface (phi < 0)
# and an upper fluid are two incompressible fluids, each with its own velocity
# and pressure, coupled by the WP-10 interface forms
# (Documentation/free_surface_wp10_two_fluid_method.md; deck from
# tests/cases/fluid/free_surface_two_fluid_decks.py).  The upper fluid has the
# density rho_upper = r rho (--density-ratio r, default 1) and the lower
# fluid's kinematic viscosity, the condition of the registered reference
# (Denner 2016, Equations 12-13; registry v2 and its executable reference
# run_free_surface_wp10_capillary_wave_reference.py).  The box is two
# wavelengths high, so the upper layer is as deep as the lower one
# (k H = 2 pi (1 - 0.014)), and every wall is free slip for both phases.
MODELS = ("free_surface", "two_fluid")
TWO_FLUID_BOX_HEIGHT = 2.0 * WAVELENGTH
TWO_FLUID_WALL_EFFECTIVE_DIRECTION = {"wall_left": "1 0", "wall_right": "1 0",
                                      "wall_bottom": "0 1", "wall_top": "0 1"}
# No lagged capillary term, so no D13 step: the earlier rule, the capillary
# limit of the finest level (D10), with the two-sided density sum.
TWO_FLUID_DT_RULE = "capillary-limit"


def viscosity_from_laplace(laplace: float) -> float:
    """mu from La = rho*gamma*lambda/mu^2."""
    return math.sqrt(DENSITY * SURFACE_TENSION * WAVELENGTH / laplace)


def capillary_dt_limit(h: float, density_sum: float = DENSITY) -> float:
    """Tracker form sqrt(rho h^3 / (2 pi gamma)), before the safety factor; rho is
    the density sum across the interface (rho for a free surface)."""
    return math.sqrt(density_sum * h ** 3 / (2.0 * math.pi * SURFACE_TENSION))


def two_fluid_parameters(laplace: float, density_ratio: float) -> dict:
    """The two-fluid wave: omega0^2 = gamma k^3 / (rho + rho_upper), the deep-layer
    weak damping 2 nu k^2 of equal kinematic viscosities, and omega0 with both
    finite depths (gamma k^3 / (rho coth(k H_lower) + rho_upper coth(k H_upper)))."""
    mu = viscosity_from_laplace(laplace)
    nu = mu / DENSITY
    rho_upper = DENSITY * density_ratio
    density_sum = DENSITY + rho_upper
    omega0 = math.sqrt(SURFACE_TENSION * WAVENUMBER ** 3 / density_sum)
    upper_depth = TWO_FLUID_BOX_HEIGHT - MEAN_LEVEL
    finite = math.sqrt(SURFACE_TENSION * WAVENUMBER ** 3
                       / (DENSITY / math.tanh(WAVENUMBER * MEAN_LEVEL)
                          + rho_upper / math.tanh(WAVENUMBER * upper_depth)))
    return {
        "viscosity": mu,
        "kinematic_viscosity": nu,
        "ohnesorge_number": mu / math.sqrt(DENSITY * SURFACE_TENSION * WAVELENGTH),
        "omega0": omega0,
        "inviscid_period": 2.0 * math.pi / omega0,
        "finite_depth_factor": (finite / omega0) ** 2,
        "omega0_finite_depth": finite,
        "epsilon": nu * WAVENUMBER ** 2 / omega0,
        "weak_damping_rate": reference.weak_damping_rate(WAVENUMBER, nu),
        "normal_mode_omega": None,
        "normal_mode_damping_rate": None,
        "boundary_layer_thickness": math.sqrt(2.0 * nu / omega0),
        "upper_density": rho_upper,
        "upper_viscosity": nu * rho_upper,
        "density_sum": density_sum,
    }


def physical_parameters(laplace: float) -> dict:
    mu = viscosity_from_laplace(laplace)
    nu = mu / DENSITY
    omega0 = reference.inviscid_frequency(WAVENUMBER, SURFACE_TENSION, DENSITY)
    mode = reference.normal_mode(wavenumber=WAVENUMBER, kinematic_viscosity=nu,
                                 surface_tension=SURFACE_TENSION, density=DENSITY)
    return {
        "viscosity": mu,
        "kinematic_viscosity": nu,
        "ohnesorge_number": mu / math.sqrt(DENSITY * SURFACE_TENSION * WAVELENGTH),
        "omega0": omega0,
        "inviscid_period": 2.0 * math.pi / omega0,
        "finite_depth_factor": math.tanh(WAVENUMBER * MEAN_LEVEL),
        "omega0_finite_depth": reference.inviscid_frequency(
            WAVENUMBER, SURFACE_TENSION, DENSITY, depth=MEAN_LEVEL),
        "epsilon": nu * WAVENUMBER ** 2 / omega0,
        "weak_damping_rate": reference.weak_damping_rate(WAVENUMBER, nu),
        "normal_mode_omega": mode["omega"],
        "normal_mode_damping_rate": mode["beta"],
        "boundary_layer_thickness": math.sqrt(2.0 * nu / omega0),
    }


def time_schedule(level: int, laplace: float, periods: float, snapshots: int,
                  dt_divisor: int = 1, dt_rule: str = DEFAULT_DT_RULE,
                  model: str = "free_surface", density_ratio: float = 1.0) -> dict:
    """Time step shared by all levels, refined by dt_divisor.

    "steps-per-period" (D13): dt = T0 / STEPS_PER_PERIOD with T0 = 2 pi/omega0;
    the run of `periods` periods must be a whole number of such steps, and the
    output cadence is the largest divisor of the step count that still gives
    at least `snapshots` outputs.  "capillary-limit" (D10): the largest dt
    within the capillary limit of the finest level, DT_SAFETY *
    sqrt(rho h_min^3 / (2 pi gamma)), that divides the run into `snapshots`
    equal output intervals.  Either step is the same at every level.  A
    divisor d refines it exactly to dt/d (d times the cadence), so the output
    times are unchanged.  The two-fluid model takes its period and its
    capillary limit from the two-sided density sum.
    """
    if dt_rule not in DT_RULES:
        raise ValueError(f"--dt-rule must be one of {DT_RULES}")
    h = WAVELENGTH / level
    h_min = WAVELENGTH / max(LEVELS)
    if model == "two_fluid":
        phys = two_fluid_parameters(laplace, density_ratio)
        density_sum = phys["density_sum"]
    else:
        phys = physical_parameters(laplace)
        density_sum = DENSITY
    end_time = periods * phys["inviscid_period"]
    dt_max = DT_SAFETY * capillary_dt_limit(h_min, density_sum)
    if dt_rule == "steps-per-period":
        base_steps = round(periods * STEPS_PER_PERIOD)
        if base_steps < 1 or not math.isclose(base_steps, periods * STEPS_PER_PERIOD,
                                              abs_tol=1e-9):
            raise ValueError(f"--periods times {STEPS_PER_PERIOD} steps per period must be a "
                             "whole number of steps")
        base_cadence = max([c for c in range(1, base_steps + 1)
                            if base_steps % c == 0 and base_steps // c >= min(snapshots, base_steps)])
        cadence = base_cadence * dt_divisor
        steps = base_steps * dt_divisor
    else:
        cadence = max(1, math.ceil(end_time / (snapshots * dt_max))) * dt_divisor
        steps = snapshots * cadence
    return {
        "h": h,
        "end_time": end_time,
        "dt_capillary_limit": capillary_dt_limit(h, density_sum),
        "dt_capillary_limit_finest_level": capillary_dt_limit(h_min, density_sum),
        "dt_max": dt_max,
        "dt": end_time / steps,
        "dt_over_capillary_limit":
            end_time / steps / (DT_SAFETY * capillary_dt_limit(h, density_sum)),
        "steps_per_period": steps / periods,
        "steps": steps,
        "output_cadence": cadence,
        **phys,
    }


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------
def structured_triangle_mesh(level: int, box_height: float = BOX_HEIGHT):
    """Rectangle [0, BOX_WIDTH] x [0, box_height] split into right triangles.

    The diagonal alternates with (i + j) parity (as in static_drop_2d).  With
    an even number of columns the pattern is mirror-symmetric about the
    vertical centre line x = lambda/4, the node line of the cosine mode.
    """
    h = WAVELENGTH / level
    nx, ny = int(round(BOX_WIDTH / h)), int(round(box_height / h))
    if not (math.isclose(nx * h, BOX_WIDTH, abs_tol=1e-12)
            and math.isclose(ny * h, box_height, abs_tol=1e-12)):
        raise ValueError("box sides must be integer numbers of cells")
    xs, ys = np.linspace(0.0, BOX_WIDTH, nx + 1), np.linspace(0.0, box_height, ny + 1)
    xx, yy = np.meshgrid(xs, ys)                    # row j = y index
    points = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    cells = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            if (i + j) % 2 == 0:
                cells += [(a, b, c), (a, c, d)]
            else:
                cells += [(a, b, d), (b, c, d)]
    cells = np.asarray(cells, dtype=np.int64)

    # Parent triangle of each wall segment (see static_drop_2d).
    def parent(i: int, j: int, side: str) -> int:
        even = (i + j) % 2 == 0
        second = {"bottom": False, "top": True, "left": even, "right": not even}[side]
        return 2 * (j * nx + i) + int(second)

    faces = {
        "wall_bottom": ([vid(i, 0) for i in range(nx + 1)],
                        [parent(i, 0, "bottom") for i in range(nx)]),
        "wall_top": ([vid(i, ny) for i in range(nx + 1)],
                     [parent(i, ny - 1, "top") for i in range(nx)]),
        "wall_left": ([vid(0, j) for j in range(ny + 1)],
                      [parent(0, j, "left") for j in range(ny)]),
        "wall_right": ([vid(nx, j) for j in range(ny + 1)],
                       [parent(nx - 1, j, "right") for j in range(ny)]),
    }
    return points, cells, faces, (nx, ny)


def initial_level_set(points: np.ndarray) -> np.ndarray:
    """phi = y - y0 - a0 cos(kx); liquid where phi < 0."""
    a0 = AMPLITUDE_OVER_WAVELENGTH * WAVELENGTH
    return points[:, 1] - MEAN_LEVEL - a0 * np.cos(WAVENUMBER * points[:, 0])


def initial_pressure(points: np.ndarray) -> np.ndarray:
    """Linear pressure of the released state (u = 0, t = 0+).

    Harmonic, zero normal derivative at the bottom y = 0, and equal to the
    capillary pressure gamma*kappa = gamma a0 k^2 cos(kx) at the mean level.
    It is continued smoothly through the dry vertices, which cut cells need.
    """
    a0 = AMPLITUDE_OVER_WAVELENGTH * WAVELENGTH
    k = WAVENUMBER
    return (EXTERNAL_PRESSURE + SURFACE_TENSION * a0 * k ** 2 * np.cos(k * points[:, 0])
            * np.cosh(k * points[:, 1]) / math.cosh(k * MEAN_LEVEL))


def two_fluid_initial_pressures(points: np.ndarray, density_ratio: float):
    """Linear pressures of the released two-fluid state (u = 0, t = 0+).

    Each is harmonic with zero normal derivative at its own wall (the bottom
    y = 0, the top y = H); at the mean level they jump by the capillary
    pressure gamma a0 k^2 cos(kx) and give equal normal accelerations,
    (1/rho) dp/dy, across the interface.  The lower pressure is A cos(kx)
    cosh(ky)/cosh(k y0), the upper -A (rho_upper/rho) (tanh(k y0)/tanh(k (H -
    y0))) cos(kx) cosh(k (H - y))/cosh(k (H - y0)), and A follows from the
    jump.  Both are continued through the other phase's vertices.
    """
    a0 = AMPLITUDE_OVER_WAVELENGTH * WAVELENGTH
    k, y0, top = WAVENUMBER, MEAN_LEVEL, TWO_FLUID_BOX_HEIGHT
    ratio = density_ratio * math.tanh(k * y0) / math.tanh(k * (top - y0))
    lower = SURFACE_TENSION * a0 * k ** 2 / (1.0 + ratio)
    x, y = points[:, 0], points[:, 1]
    p_lower = lower * np.cos(k * x) * np.cosh(k * y) / math.cosh(k * y0)
    p_upper = -lower * ratio * np.cos(k * x) * np.cosh(k * (top - y)) / math.cosh(k * (top - y0))
    return p_lower, p_upper


def _ascii(values, fmt: str) -> str:
    flat = np.asarray(values).ravel()
    return "\n".join(" ".join(fmt.format(v) for v in flat[s:s + 6])
                     for s in range(0, flat.size, 6))


def _data_array(vtk_type: str, name: str, values, fmt: str) -> list[str]:
    values = np.asarray(values)
    ncomp = 1 if values.ndim == 1 else values.shape[1]
    return [f'<DataArray type="{vtk_type}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">',
            _ascii(values, fmt), '</DataArray>']


def write_vtu(path: Path, points, cells, point_data: dict, cell_data: dict) -> None:
    """ASCII VTU with Triangle3 cells (same layout as static_drop_2d)."""
    n_cells = cells.shape[0]
    out = ['<?xml version="1.0"?>',
           '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
           '<UnstructuredGrid>',
           f'<Piece NumberOfPoints="{points.shape[0]}" NumberOfCells="{n_cells}">', '<PointData>']
    for name, (vtk_type, values) in point_data.items():
        out += _data_array(vtk_type, name, values,
                           "{:d}" if vtk_type.startswith("Int") else "{:.17g}")
    out += ['</PointData>', '<CellData>']
    for name, (vtk_type, values) in cell_data.items():
        out += _data_array(vtk_type, name, values, "{:d}")
    out += ['</CellData>', '<Points>']
    out += _data_array("Float64", "Points", points, "{:.17g}")
    out += ['</Points>', '<Cells>']
    out += _data_array("Int64", "connectivity", cells.ravel(), "{:d}")
    out += _data_array("Int64", "offsets", 3 * np.arange(1, n_cells + 1), "{:d}")
    out += _data_array("UInt8", "types", np.full(n_cells, 5), "{:d}")    # VTK_TRIANGLE
    out += ['</Cells>', '</Piece>', '</UnstructuredGrid>', '</VTKFile>']
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_face_vtp(path: Path, points, node_ids, parent_cells) -> None:
    node_ids = np.asarray(node_ids, dtype=np.int64)
    n_lines = node_ids.size - 1
    local = np.column_stack([np.arange(n_lines), np.arange(1, n_lines + 1)])
    out = ['<?xml version="1.0"?>',
           '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
           '<PolyData>',
           f'<Piece NumberOfPoints="{node_ids.size}" NumberOfVerts="0" NumberOfLines="{n_lines}" '
           'NumberOfStrips="0" NumberOfPolys="0">', '<PointData>']
    out += _data_array("Int64", "GlobalNodeID", node_ids, "{:d}")
    out += ['</PointData>', '<CellData>']
    out += _data_array("Int64", "GlobalElementID", parent_cells, "{:d}")
    out += ['</CellData>', '<Points>']
    out += _data_array("Float64", "Points", points[node_ids], "{:.17g}")
    out += ['</Points>', '<Lines>']
    out += _data_array("Int64", "connectivity", local.ravel(), "{:d}")
    out += _data_array("Int64", "offsets", 2 * np.arange(1, n_lines + 1), "{:d}")
    out += ['</Lines>', '</Piece>', '</PolyData>', '</VTKFile>']
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Solver input
# ---------------------------------------------------------------------------
def fsils_gmres_block() -> str:
    """The linear solver of static_drop_2d: FSILS GMRES(50) with row-column
    scaling and the aggregation multigrid right preconditioner (OD-P7-1 (a))."""
    return """    <LS type="GMRES">
      <Linear_algebra type="fsils">
        <Preconditioner>rcs</Preconditioner>
      </Linear_algebra>
      <Right_preconditioner>amg</Right_preconditioner>
      <Max_iterations>100</Max_iterations>
      <Krylov_space_dimension>50</Krylov_space_dimension>
      <Tolerance>1.0e-8</Tolerance>
      <Absolute_tolerance>1.0e-10</Absolute_tolerance>
    </LS>"""


def level_set_velocity_block(transport: str) -> str:
    """The level-set advection velocity keys (decision D9) that differ from
    the profile, each line starting with a newline: the profile states the
    harmonic PDE extension with monolithic coupling (pde_extension); a stated
    Velocity_source replaces all of it."""
    if transport == "coupled":
        return """
    <Velocity_source>coupled_field</Velocity_source>
    <Velocity_field_name>Velocity</Velocity_field_name>
    <Auto_register_velocity_field>true</Auto_register_velocity_field>"""
    if transport != "pde_extension":
        raise ValueError(f"--transport must be one of {TRANSPORTS}")
    return ""


def wall_bc(name: str) -> str:
    direction = WALL_EFFECTIVE_DIRECTION[name]
    effective = (f"\n      <Effective_direction>{direction}</Effective_direction>"
                 if direction else "")
    return f"""    <Add_BC name="{name}">
      <Type>Dir</Type>
      <Value>0.0</Value>{effective}
    </Add_BC>"""


def check_capillary_form(form: str) -> None:
    """Raise ValueError unless form is surface_stress (the KAG forms: decision D48)."""
    if form in RETIRED_CAPILLARY_FORMS:
        raise ValueError(f"capillary form {form!r} was retired by decision D48: SurfaceStress "
                         "(surface_stress) is the only capillary route")
    if form not in CAPILLARY_FORMS:
        raise ValueError(f"--capillary-form must be one of {CAPILLARY_FORMS}")


def general_parameters_block(schedule: dict, steps: int, cadence: int) -> str:
    """The deck's GeneralSimulationParameters (generalized-alpha, rho_inf 0.5;
    the "backward_euler" deck edit of benchmark_sets.json replaces the
    spectral-radius line), shared by both models."""
    return f"""  <GeneralSimulationParameters>
    <Use_new_OOP_solver>true</Use_new_OOP_solver>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_spatial_dimensions>2</Number_of_spatial_dimensions>
    <Number_of_time_steps>{steps}</Number_of_time_steps>
    <Time_step_size>{schedule['dt']:.17g}</Time_step_size>
    <Spectral_radius_of_infinite_time_step>0.50</Spectral_radius_of_infinite_time_step>
    <Searched_file_name_to_trigger_stop>STOP_SIM</Searched_file_name_to_trigger_stop>
    <Save_results_to_VTK_format>true</Save_results_to_VTK_format>
    <Combine_time_series>true</Combine_time_series>
    <Name_prefix_of_saved_VTK_files>result</Name_prefix_of_saved_VTK_files>
    <Increment_in_saving_VTK_files>{cadence}</Increment_in_saving_VTK_files>
    <Start_saving_after_time_step>{cadence}</Start_saving_after_time_step>
    <Increment_in_saving_restart_files>{steps}</Increment_in_saving_restart_files>
    <Convert_BIN_to_VTK_format>0</Convert_BIN_to_VTK_format>
    <Verbose>1</Verbose>
    <Warning>0</Warning>
    <Debug>0</Debug>
  </GeneralSimulationParameters>"""


def two_fluid_solver_xml(schedule: dict, steps: int, cadence: int) -> str:
    """The two-fluid deck: the WP-10 renderer's equations for the two layers'
    properties, with this case's general block, mesh, free-slip walls and gamma."""
    properties = two_fluid_decks.phase_properties(DENSITY, schedule["viscosity"],
                                                  schedule["upper_density"],
                                                  schedule["upper_viscosity"])
    return two_fluid_decks.solver_xml(
        general_parameters_block(schedule, steps, cadence), properties,
        [(wall, TWO_FLUID_WALL_EFFECTIVE_DIRECTION[wall]) for wall in WALLS], SURFACE_TENSION,
        "capillary_wave_2d benchmark, two-fluid model; generated by generate_case.py from the "
        "WP-10 deck renderer")


def solver_xml(form: str, schedule: dict, steps: int, cadence: int,
               transport: str = DEFAULT_TRANSPORT,
               kinematic_reconciliation: bool = KINEMATIC_RECONCILIATION,
               semi_implicit: str = DEFAULT_SEMI_IMPLICIT) -> str:
    if semi_implicit not in SEMI_IMPLICIT_OPTIONS:
        raise ValueError(f"semi_implicit must be one of {SEMI_IMPLICIT_OPTIONS}")
    semi_implicit_bc = ("" if semi_implicit == "NormalIncrement" else
                        f"\n      <Surface_tension_semi_implicit>{semi_implicit}"
                        "</Surface_tension_semi_implicit>")
    velocity = level_set_velocity_block(transport)
    reconciliation = ("" if kinematic_reconciliation else
                      "\n    <Enable_kinematic_reconciliation>false</Enable_kinematic_reconciliation>")
    check_capillary_form(form)
    walls = "\n".join(wall_bc(w) for w in WALLS)
    faces = "\n".join(
        f'    <Add_face name="{w}"><Face_file_path>mesh/mesh-surfaces/{w}.vtp</Face_file_path></Add_face>'
        for w in WALLS)
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- capillary_wave_2d benchmark, capillary form {form}, transport {transport}; generated by generate_case.py -->
<svMultiPhysicsFile version="0.1">
{general_parameters_block(schedule, steps, cadence)}

  <Add_mesh name="tank">
    <Mesh_file_path>mesh/mesh-complete.mesh.vtu</Mesh_file_path>
{faces}
  </Add_mesh>

  <Add_equation type="level_set">
    <Coupled>true</Coupled>
    <Min_iterations>1</Min_iterations>
    <Max_iterations>4</Max_iterations>
    <Tolerance>1.0e-4</Tolerance>
    <Module_options>jit=true; jit_specialization=true</Module_options>
    <Level_set_field_name>{LEVEL_SET_FIELD}</Level_set_field_name>{velocity}{reconciliation}
    <Output type="Spatial">
      <Level_set>true</Level_set>
    </Output>
    <Output type="Volume_integral">
      <Volume>true</Volume>
    </Output>
{fsils_gmres_block()}
  </Add_equation>

  <Add_equation type="fluid">
    <Coupled>true</Coupled>
    <Min_iterations>1</Min_iterations>
    <Max_iterations>8</Max_iterations>
    <Tolerance>1.0e-4</Tolerance>
    <Module_options>jit=true; jit_specialization=true</Module_options>
    <Backflow_stabilization_coefficient>0.0</Backflow_stabilization_coefficient>
    <Density>{DENSITY:.17g}</Density>
    <Force_x>0.0</Force_x>
    <Force_y>0.0</Force_y>
    <Force_z>0.0</Force_z>
    <Hydrostatic_pressure_initialization>false</Hydrostatic_pressure_initialization>
    <Viscosity model="Constant">
      <Value>{schedule['viscosity']:.17g}</Value>
    </Viscosity>
    <Output type="Spatial">
      <Velocity>true</Velocity>
      <Pressure>true</Pressure>
    </Output>
    <Output type="Volume_integral">
      <Volume>true</Volume>
    </Output>
{fsils_gmres_block()}
{walls}
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Free_surface_profile>{FREE_SURFACE_PROFILE}</Free_surface_profile>
      <Level_set_field_name>{LEVEL_SET_FIELD}</Level_set_field_name>
      <Generated_interface_domain_id>{INTERFACE_DOMAIN_ID}</Generated_interface_domain_id>
      <Active_domain>LevelSetNegative</Active_domain>
      <External_pressure>{EXTERNAL_PRESSURE:.17g}</External_pressure>
      <Surface_tension>{SURFACE_TENSION:.17g}</Surface_tension>{semi_implicit_bc}
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
"""


# ---------------------------------------------------------------------------
def generate(level: int, form: str, output_dir: Path, *,
             laplace: float = DEFAULT_LAPLACE_NUMBER,
             periods: float = DEFAULT_PERIODS,
             snapshots: int = DEFAULT_SNAPSHOTS,
             dt_divisor: int = 1, transport: str = DEFAULT_TRANSPORT,
             kinematic_reconciliation: bool = KINEMATIC_RECONCILIATION,
             max_steps: int | None = None, force: bool = False,
             dt_rule: str | None = None,
             semi_implicit: str = DEFAULT_SEMI_IMPLICIT,
             model: str = "free_surface", density_ratio: float = 1.0) -> dict:
    if model not in MODELS:
        raise ValueError(f"--model must be one of {MODELS}")
    two_fluid = model == "two_fluid"
    if dt_rule is None:
        dt_rule = TWO_FLUID_DT_RULE if two_fluid else DEFAULT_DT_RULE
    if level not in LEVELS:
        raise ValueError(f"--level must be one of {LEVELS}")
    check_capillary_form(form)
    if dt_divisor not in DT_DIVISORS:
        raise ValueError(f"--dt-divisor must be one of {DT_DIVISORS}")
    level_set_velocity_block(transport)                 # validates the transport choice
    if dt_rule not in DT_RULES:
        raise ValueError(f"--dt-rule must be one of {DT_RULES}")
    if semi_implicit not in SEMI_IMPLICIT_OPTIONS:
        raise ValueError(f"--surface-tension-semi-implicit must be one of {SEMI_IMPLICIT_OPTIONS}")
    if not (math.isfinite(laplace) and laplace > 0.0):
        raise ValueError("--laplace-number must be positive and finite")
    if not (periods > 0.0 and snapshots >= 4):
        raise ValueError("need periods > 0 and at least 4 snapshots")
    if two_fluid:
        if not (math.isfinite(density_ratio) and density_ratio > 0.0):
            raise ValueError("--density-ratio must be positive and finite")
        stated = [name for name, value, default in (
            ("--transport", transport, DEFAULT_TRANSPORT),
            ("--kinematic-reconciliation", kinematic_reconciliation, KINEMATIC_RECONCILIATION),
            ("--surface-tension-semi-implicit", semi_implicit, DEFAULT_SEMI_IMPLICIT))
            if value != default]
        if stated:
            raise ValueError(f"{', '.join(stated)} applies to the free-surface model only: the "
                             "two-fluid model takes its transport and interface forms from the "
                             "WP-10 deck renderer")
    elif density_ratio != 1.0:
        raise ValueError("--density-ratio applies to the two-fluid model only")
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(f"{output_dir} is not empty (use --force)")

    schedule = time_schedule(level, laplace, periods, snapshots, dt_divisor, dt_rule,
                             model=model, density_ratio=density_ratio)
    steps, cadence, truncated = schedule["steps"], schedule["output_cadence"], False
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("--max-steps must be positive")
        if max_steps < steps:
            steps, cadence, truncated = max_steps, 1, True

    box_height = TWO_FLUID_BOX_HEIGHT if two_fluid else BOX_HEIGHT
    points, cells, faces, (nx, ny) = structured_triangle_mesh(level, box_height)
    phi = initial_level_set(points)
    h = schedule["h"]
    a0 = AMPLITUDE_OVER_WAVELENGTH * WAVELENGTH
    min_phi_over_h = float(np.min(np.abs(phi)) / h)
    top_gap_over_h = float((box_height - MEAN_LEVEL - a0) / h)

    mesh_dir = output_dir / "mesh"
    (mesh_dir / "mesh-surfaces").mkdir(parents=True, exist_ok=True)
    n_points = points.shape[0]
    if two_fluid:
        point_data = two_fluid_decks.mesh_point_data(
            phi, *two_fluid_initial_pressures(points, density_ratio))
    else:
        point_data = {"GlobalNodeID": ("Int64", np.arange(n_points)),
                      LEVEL_SET_FIELD: ("Float64", phi),
                      "Velocity": ("Float64", np.zeros((n_points, 3))),
                      "Pressure": ("Float64", initial_pressure(points))}
    write_vtu(mesh_dir / "mesh-complete.mesh.vtu", points, cells, point_data,
              {"GlobalElementID": ("Int64", np.arange(cells.shape[0]))})
    for wall in WALLS:
        node_ids, parents = faces[wall]
        write_face_vtp(mesh_dir / "mesh-surfaces" / f"{wall}.vtp", points, node_ids, parents)
    if two_fluid:
        deck = two_fluid_solver_xml(schedule, steps, cadence)
    else:
        deck = solver_xml(form, schedule, steps, cadence, transport, kinematic_reconciliation,
                          semi_implicit)
    (output_dir / "solver.xml").write_text(deck, encoding="utf-8")
    walls = TWO_FLUID_WALL_EFFECTIVE_DIRECTION if two_fluid else WALL_EFFECTIVE_DIRECTION

    case = {
        "benchmark": "capillary_wave_2d",
        "generator": "tests/cases/fluid/free_surface_benchmarks/capillary_wave_2d/generate_case.py",
        "level_lambda_over_h": level,
        "capillary_form": two_fluid_decks.CAPILLARY_FORM if two_fluid else form,
        "transport": two_fluid_decks.LEVEL_SET_VELOCITY if two_fluid else transport,
        "kinematic_reconciliation": False if two_fluid else bool(kinematic_reconciliation),
        "surface_tension_semi_implicit": "None" if two_fluid else semi_implicit,
        "laplace_number": laplace,
        "density": DENSITY,
        "surface_tension": SURFACE_TENSION,
        "viscosity": schedule["viscosity"],
        "kinematic_viscosity": schedule["kinematic_viscosity"],
        "ohnesorge_number": schedule["ohnesorge_number"],
        "wavelength": WAVELENGTH,
        "wavenumber": WAVENUMBER,
        "initial_amplitude": a0,
        "amplitude_over_wavelength": AMPLITUDE_OVER_WAVELENGTH,
        "mean_level": MEAN_LEVEL,
        "box": [0.0, BOX_WIDTH, 0.0, box_height],
        "cells": [nx, ny],
        "h": h,
        "n_vertices": int(n_points),
        "n_triangles": int(cells.shape[0]),
        "external_pressure": EXTERNAL_PRESSURE,
        "level_set_field": two_fluid_decks.LEVEL_SET_FIELD if two_fluid else LEVEL_SET_FIELD,
        "interface_domain_id": "material_interface" if two_fluid else INTERFACE_DOMAIN_ID,
        "liquid_side": "phi<0",
        "wall_conditions": {w: ("u.n = 0 (free slip)" if walls[w] else
                                "u = 0 (dry)") for w in WALLS},
        "omega0": schedule["omega0"],
        "omega0_finite_depth": schedule["omega0_finite_depth"],
        "finite_depth_factor": schedule["finite_depth_factor"],
        "inviscid_period": schedule["inviscid_period"],
        "epsilon": schedule["epsilon"],
        "weak_damping_rate": schedule["weak_damping_rate"],
        "normal_mode_omega": schedule["normal_mode_omega"],
        "normal_mode_damping_rate": schedule["normal_mode_damping_rate"],
        "boundary_layer_thickness": schedule["boundary_layer_thickness"],
        "boundary_layer_thickness_over_h": schedule["boundary_layer_thickness"] / h,
        "periods": periods,
        "end_time_protocol": schedule["end_time"],
        "dt_capillary_limit": schedule["dt_capillary_limit"],
        "dt_capillary_limit_finest_level": schedule["dt_capillary_limit_finest_level"],
        "dt_safety_factor": DT_SAFETY,
        "dt_rule": dt_rule,
        "time_step_rule": ("shared by all levels: 50 steps per inviscid period (D13)"
                           if dt_rule == "steps-per-period" else
                           "shared by all levels: capillary limit of the finest level (D10)"
                           + (", two-sided density sum" if two_fluid else "")),
        "dt_divisor": dt_divisor,
        "steps_per_period": schedule["steps_per_period"],
        "dt_over_capillary_limit": schedule["dt_over_capillary_limit"],
        "dt": schedule["dt"],
        "steps_protocol": schedule["steps"],
        "steps": steps,
        "end_time": steps * schedule["dt"],
        "output_cadence": cadence,
        "truncated": truncated,
        "min_abs_phi_over_h": min_phi_over_h,
        "top_gap_over_h": top_gap_over_h,
        "result_prefix": "result",
    }
    if two_fluid:
        case.update({
            "model": model,
            "density_ratio": density_ratio,
            "upper_density": schedule["upper_density"],
            "upper_viscosity": schedule["upper_viscosity"],
            "velocity_field": two_fluid_decks.FIELDS["velocity_field"],
            "pressure_field": two_fluid_decks.FIELDS["pressure_field"],
            "velocity_field_positive": two_fluid_decks.FIELDS["velocity_field_positive"],
            "pressure_field_positive": two_fluid_decks.FIELDS["pressure_field_positive"],
            "upper_side": "phi>0",
            "reference": "Denner 2016 Equations 12-13, two fluids of equal kinematic viscosity "
                         "(registry v2; run_free_surface_wp10_capillary_wave_reference.py)",
            "deck_renderer": "tests/cases/fluid/" + two_fluid_decks.WP10_DECK_RENDERER.name,
        })
    (output_dir / "case.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    return case


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, required=True, choices=LEVELS, help="lambda/h")
    parser.add_argument("--capillary-form", default="surface_stress", metavar="{surface_stress}",
                        help="capillary form: surface_stress (SurfaceStress), the only one since "
                             "decision D48 retired kag_lumped and kag_consistent")
    parser.add_argument("--transport", default=DEFAULT_TRANSPORT, choices=TRANSPORTS,
                        help="level-set advection velocity (decision D9; default "
                             f"{DEFAULT_TRANSPORT}, the harmonic PDE extension)")
    parser.add_argument("--laplace-number", type=float, default=DEFAULT_LAPLACE_NUMBER,
                        help="La = rho*gamma*lambda/mu^2 (protocol value 3000)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--periods", type=float, default=DEFAULT_PERIODS,
                        help="run length in inviscid periods 2*pi/omega0 (protocol value 4)")
    parser.add_argument("--snapshots", type=int, default=DEFAULT_SNAPSHOTS,
                        help="number of VTU outputs over the run (protocol value 100)")
    parser.add_argument("--dt-divisor", type=int, default=1, choices=DT_DIVISORS,
                        help="divide the shared time step by this factor with unchanged output "
                             "times (2: the 100-steps-per-period check of D13)")
    parser.add_argument("--dt-rule", default=None, choices=DT_RULES,
                        help=f"time-step rule (protocol: steps-per-period, {STEPS_PER_PERIOD} "
                             "steps per inviscid period, D13; capillary-limit with "
                             "--surface-tension-semi-implicit None reproduces the earlier protocol; "
                             f"the two-fluid model's default is {TWO_FLUID_DT_RULE})")
    parser.add_argument("--surface-tension-semi-implicit", choices=SEMI_IMPLICIT_OPTIONS,
                        default=DEFAULT_SEMI_IMPLICIT,
                        help="Surface_tension_semi_implicit of the free surface (protocol value "
                             f"{DEFAULT_SEMI_IMPLICIT}, D13; None reproduces the earlier decks)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="smoke runs only: stop after this many steps; the case is "
                             "marked truncated and verify.py rejects it for acceptance")
    parser.add_argument("--force", action="store_true", help="allow a non-empty output dir")
    parser.add_argument("--kinematic-reconciliation", choices=("on", "off"),
                        default="on" if KINEMATIC_RECONCILIATION else "off",
                        help="accepted-step kinematic reconciliation of the level set "
                             "(protocol: on; off reproduces the earlier decks)")
    parser.add_argument("--model", choices=MODELS, default="free_surface",
                        help="free_surface: a liquid layer under void (the protocol); two_fluid: "
                             "an upper fluid of the same kinematic viscosity, with the equations "
                             "of the WP-10 deck renderer")
    parser.add_argument("--density-ratio", type=float, default=1.0,
                        help="two-fluid model: upper density over lower density (default 1)")
    args = parser.parse_args(argv)
    try:
        check_capillary_form(args.capillary_form)
    except ValueError as error:
        parser.error(str(error))

    try:
        case = generate(args.level, args.capillary_form, args.output_dir,
                        laplace=args.laplace_number, periods=args.periods,
                        snapshots=args.snapshots, dt_divisor=args.dt_divisor,
                        transport=args.transport,
                        kinematic_reconciliation=args.kinematic_reconciliation == "on",
                        max_steps=args.max_steps, force=args.force, dt_rule=args.dt_rule,
                        semi_implicit=args.surface_tension_semi_implicit, model=args.model,
                        density_ratio=args.density_ratio)
    except (ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.output_dir}")
    for key in ("level_lambda_over_h", "capillary_form", "transport", "laplace_number", "viscosity",
                "epsilon", "omega0", "normal_mode_omega", "normal_mode_damping_rate",
                "end_time", "dt_rule", "dt", "dt_capillary_limit", "dt_over_capillary_limit",
                "dt_divisor", "steps_per_period", "surface_tension_semi_implicit", "steps",
                "output_cadence", "n_vertices", "n_triangles", "min_abs_phi_over_h",
                "top_gap_over_h", "boundary_layer_thickness_over_h", "truncated"):
        print(f"  {key} = {case[key]}")
    if case.get("model") == "two_fluid":
        for key in ("model", "density_ratio", "upper_density", "upper_viscosity"):
            print(f"  {key} = {case[key]}")
    if case["min_abs_phi_over_h"] < MIN_PHI_OVER_H_WARNING:
        print(f"WARNING: min |phi|/h = {case['min_abs_phi_over_h']:.3e} < "
              f"{MIN_PHI_OVER_H_WARNING:g}: the sampled surface nearly touches a vertex",
              file=sys.stderr)
    if case["top_gap_over_h"] < 2.0:
        print("WARNING: the crest is less than two cells from the top boundary", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
