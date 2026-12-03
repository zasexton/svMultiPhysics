/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowStage.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowBalance.h"
#include "FE/TimeStepping/TimeLoop.h"

namespace svmp::FE::level_set { class LevelSetGeometryService; }

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// The backend must be constructed after the receiving field layout is installed.
struct PlanarMaterialFlowSolvers {
    std::unique_ptr<FE::backends::BackendFactory> factory;
    std::unique_ptr<FE::backends::LinearSolver> linear;
};

/// Connections between incoming and outgoing components on each accepted map.
/// The observer can be installed on just the rank that needs the measurements.
using PlanarMaterialFlowBalanceObserver = std::function<void(int, std::span<const PlanarMaterialFlowIntervalBalance>)>;

struct PlanarMaterialFlowStep {
    PlanarMaterialFlowSolvers solvers;
    FE::timestepping::TimeHistory history;
    std::shared_ptr<const FE::interfaces::PlanarMaterialCut> material;
    std::shared_ptr<const FE::dofs::PlanarMaterialP1Layout> layout;
    FE::Real map_elapsed{}; // duration of the map installed on the accepted endpoint
    int geometry_iterations{};
    FE::Real kinematic_defect{}; // dt times the maximum stage velocity mismatch
    FE::Real stage_position_correction{}; // largest correction in physical length
};

/// Advance one attempted interval from the committed history. Each inner
/// Newton solve uses a fixed cut and the history projected from that same
/// accepted source. A rejected geometry iterate rolls back before the retry.
[[nodiscard]] PlanarMaterialFlowStep advancePlanarMaterialFlow(
    FE::systems::TransientSystem&, FE::level_set::LevelSetGeometryService&,
    const FE::timestepping::TimeHistory& committed, const FE::timestepping::TimeLoopOptions&,
    int max_geometry_iterations, FE::Real displacement_tolerance,
    const std::function<PlanarMaterialFlowSolvers()>& create_solvers,
    const std::function<void(const FE::timestepping::TimeHistory&)>& refresh_geometry);

/// Run the configured transient schedule. Observers see the active stage or
/// transferred endpoint in the host's history and backend. A rejected physical
/// interval returns to the committed geometry before retry. A representable
/// shared boundary span caps the physical interval independently of an error
/// controller. The shortened solve recomputes both stage and endpoint maps.
[[nodiscard]] FE::timestepping::TimeLoopReport runPlanarMaterialFlow(
    FE::systems::TransientSystem&, FE::level_set::LevelSetGeometryService&,
    FE::timestepping::TimeHistory&, std::unique_ptr<FE::backends::BackendFactory>&,
    std::unique_ptr<FE::backends::LinearSolver>&, const FE::timestepping::TimeLoopOptions&,
    int max_geometry_iterations, FE::Real displacement_tolerance,
    const std::function<PlanarMaterialFlowSolvers()>& create_solvers,
    const std::function<void(const FE::timestepping::TimeHistory&)>& refresh_geometry,
    const FE::timestepping::TimeLoopCallbacks& observers = {},
    const std::function<void(const FE::interfaces::PlanarMaterialCut&, const FE::dofs::PlanarMaterialP1Layout&,
                             FE::Real map_elapsed, FE::Real next_dt)>& on_material_accepted = {},
    const PlanarMaterialFlowBalanceObserver& on_component_balance = {},
    FE::Real initial_step_ceiling = 0.);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
