/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "FE/Systems/PlanarMaterialComponentBalance.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "FE/Systems/PlanarMaterialP1Projection.h"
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
using PlanarMaterialFlowBalanceObserver =
    std::function<void(int, std::span<const FE::systems::PlanarMaterialFieldBalance>)>;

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

/// The slots and clock of a history, as FE::systems::capturePlanarMaterialSlots reads them.
[[nodiscard]] FE::systems::PlanarMaterialHistorySlots
planarMaterialHistorySlots(const FE::timestepping::TimeHistory& history);

/// Carry a slot snapshot to the support of the arriving cut
/// (FE::systems::restorePlanarMaterialSlots) into a history allocated with the
/// receiving factory, the snapshot's clock and its slots.
[[nodiscard]] FE::timestepping::TimeHistory restorePlanarMaterialHistory(
    const FE::systems::PlanarMaterialSlotSnapshot& snapshot, const FE::dofs::PlanarMaterialP1Layout& source_layout,
    const FE::dofs::PlanarMaterialP1Layout& target_layout, const FE::interfaces::PlanarMaterialCut& arriving,
    const FE::systems::FESystem& receiving_system, const FE::backends::BackendFactory& receiving_factory,
    int quadrature_order, const FE::systems::PlanarMaterialSourceWeight& weight = {});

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
