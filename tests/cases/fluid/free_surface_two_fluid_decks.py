#!/usr/bin/env python3
"""Two-fluid decks of the free-surface benchmarks, from the frozen WP-10 renderer.

The two-fluid modes of the benchmark generators (free_surface_benchmarks/
static_drop_2d and capillary_wave_2d, --model two_fluid) take the level-set
and fluid equations of the frozen WP-10 two-fluid deck renderer: render_solver
of run_free_surface_wp10_constant_state_qualification.py with its frozen
matrix (phase transport, interface kinematics, Nitsche parameter, block
solver and field names).  solver_xml changes only what a benchmark case
needs: the case's general block, its mesh and wall faces, the wall conditions
(both phases), the phase properties and the surface tension.  Kernels are
compiled by both modules' default JIT policy (enabled, specialized); the
two-fluid module refuses Module_options (unsupported_two_fluid_module_options),
so a deck states none, as the WP-10 decks do.

The drop or the lower layer is the negative phase (phi < 0) and owns the first
field pair; the solver's pressure gauge sets the first free negative-phase
pressure DOF to 0, as in the WP-10 decks.
"""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import numpy as np

WP10_DECK_RENDERER = (Path(__file__).resolve().parent
                      / "run_free_surface_wp10_constant_state_qualification.py")
LEVEL_SET_FIELD = "level_set"
FIELDS = {"velocity_field": "u_negative", "pressure_field": "p_negative",
          "velocity_field_positive": "u_positive", "pressure_field_positive": "p_positive"}
# The capillary route of the two-fluid model: the discrete area variation of
# the interface form (no curvature, no lagged term).
CAPILLARY_FORM = "interface_area_variation"
# Its level-set velocity: the transport velocity the phase pair declares.
LEVEL_SET_VELOCITY = "material_interface_phase_pair"


def load_wp10_deck_renderer():
    """The frozen WP-10 constant-state runner as a module (its renderer and matrix)."""
    name = "free_surface_two_fluid_decks_wp10_renderer"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, WP10_DECK_RENDERER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the WP-10 deck renderer {WP10_DECK_RENDERER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def phase_properties(negative_density: float, negative_viscosity: float,
                     positive_density: float, positive_viscosity: float) -> dict:
    """The phase properties in the WP-10 renderer's case keys."""
    return {"negative_density": negative_density, "negative_viscosity": negative_viscosity,
            "positive_density": positive_density, "positive_viscosity": positive_viscosity}


def mesh_point_data(phi: np.ndarray, pressure_negative: np.ndarray,
                    pressure_positive: np.ndarray, dimension: int = 2) -> dict:
    """The initial point fields of a two-fluid mesh in the generators' write_vtu
    form (name: (VTK type, values)): both phases at rest with the given
    pressures."""
    n_points = phi.shape[0]
    return {"GlobalNodeID": ("Int64", np.arange(n_points)),
            LEVEL_SET_FIELD: ("Float64", phi),
            FIELDS["velocity_field"]: ("Float64", np.zeros((n_points, dimension))),
            FIELDS["pressure_field"]: ("Float64", pressure_negative),
            FIELDS["velocity_field_positive"]: ("Float64", np.zeros((n_points, dimension))),
            FIELDS["pressure_field_positive"]: ("Float64", pressure_positive)}


def solver_xml(general_block: str, properties: dict,
               walls: Sequence[tuple[str, str | None]], surface_tension: float,
               comment: str) -> str:
    """The two-fluid deck of a benchmark case.

    general_block is the case's GeneralSimulationParameters element; walls
    lists each wall face (mesh/mesh-surfaces/<name>.vtp) with its strong zero
    velocity of both phases, all components (None) or only the stated
    Effective_direction (free slip)."""
    wp10 = load_wp10_deck_renderer()
    root = ET.fromstring(wp10.render_solver(wp10.load_matrix(), properties))
    general = root.find("GeneralSimulationParameters")
    mesh = root.find("Add_mesh")
    fluid = root.find("Add_equation[@type='fluid']")
    if general is None or mesh is None or fluid is None or mesh.find("Mesh_file_path") is None:
        raise RuntimeError("the WP-10 deck renderer's template changed")
    tension = fluid.find("Two_fluid_surface_tension")
    if tension is None:
        raise RuntimeError("the WP-10 deck renderer states no Two_fluid_surface_tension")
    where = list(root).index(general)
    root.remove(general)
    root.insert(where, ET.fromstring(general_block))
    root.insert(0, ET.Comment(f" {comment} "))
    mesh.find("Mesh_file_path").text = "mesh/mesh-complete.mesh.vtu"
    for name, _ in walls:
        face = ET.SubElement(mesh, "Add_face", {"name": name})
        ET.SubElement(face, "Face_file_path").text = f"mesh/mesh-surfaces/{name}.vtp"
    tension.text = format(float(surface_tension), ".17g")
    # The WP-10 two-fluid wall (its pressure-jump runner's), before the solver block.
    linear_solver = fluid.find("LS")
    at = list(fluid).index(linear_solver) if linear_solver is not None else len(fluid)
    for offset, (name, direction) in enumerate(walls):
        boundary = ET.Element("Add_BC", {"name": name})
        ET.SubElement(boundary, "Type").text = "Dir"
        ET.SubElement(boundary, "Time_dependence").text = "Steady"
        ET.SubElement(boundary, "Value").text = "0"
        if direction is not None:
            ET.SubElement(boundary, "Effective_direction").text = direction
        fluid.insert(at + offset, boundary)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
