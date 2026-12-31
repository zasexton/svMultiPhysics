/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_APPLICATION_TESTS_SUPPORT_TWO_FLUID_CONSTANT_STATE_DECK_H
#define SVMP_APPLICATION_TESTS_SUPPORT_TWO_FLUID_CONSTANT_STATE_DECK_H

/**
 * @file TwoFluidConstantStateDeck.h
 * @brief A one-step two-fluid deck at rest, run through the application
 *        driver, for whole-line goldens of the records the run prints.
 *
 * The deck is case x061_extreme_mpi2_negative of the WP-10 constant-state
 * qualification, byte for byte as
 * tests/cases/fluid/run_free_surface_wp10_constant_state_qualification.py
 * renders it (render_solver, render_mesh): a 4 x 4 triangle mesh of the unit
 * square, a planar interface at x = 0.61, phase densities 10000 and 1, one
 * backward-Euler step with conservative-phase transport and geometry and
 * momentum reconciliation.  Every field starts at zero and nothing drives
 * the flow, so the step stays at rest: the solve converges on entry and
 * every moment the records print is exact; only the nonlinear residual norms
 * of the state at rest are round-off of zero (kRoundOffValues).  The run
 * prints the momentum reconciliation (map entry R1.180) at the candidate gate
 * and the accepted interface record (R1.9) when the step is accepted, on one
 * rank and on two.
 *
 * The run writes its effective configuration into the working directory, so
 * the deck lives in a directory of its own (DeckDirectory).  Collective:
 * every rank of the world communicator calls runDeck.
 */

#include "Application/Core/ApplicationDriver.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "Mesh/Core/MeshComm.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace application_test::two_fluid_constant_state {

inline constexpr const char* kSolverXml = R"xml(<?xml version="1.0" encoding="UTF-8"?>
<svMultiPhysicsFile version="0.1">
  <GeneralSimulationParameters>
    <Use_new_OOP_solver>true</Use_new_OOP_solver>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_spatial_dimensions>2</Number_of_spatial_dimensions>
    <Number_of_time_steps>1</Number_of_time_steps>
    <Time_step_size>0.01</Time_step_size>
    <Transient_time_integration_scheme>BackwardEuler</Transient_time_integration_scheme>
    <Spectral_radius_of_infinite_time_step>0.5</Spectral_radius_of_infinite_time_step>
    <Save_results_to_VTK_format>false</Save_results_to_VTK_format>
    <Start_saving_after_time_step>0</Start_saving_after_time_step>
  </GeneralSimulationParameters>
  <Add_mesh name="background">
    <Mesh_file_path>mesh.vtu</Mesh_file_path>
    <Ghost_layers>8</Ghost_layers>
  </Add_mesh>
  <Add_equation type="level_set">
    <Coupled>true</Coupled>
    <Level_set_field_name>level_set</Level_set_field_name>
    <Level_set_source>unknown</Level_set_source>
    <Auto_register_level_set_field>true</Auto_register_level_set_field>
    <Velocity_source>material_interface_phase_pair</Velocity_source>
    <Material_interface_marker>71</Material_interface_marker>
    <Transport_form>advective</Transport_form>
    <Enable_conservative_phase_transport>true</Enable_conservative_phase_transport>
    <Conservative_phase_field_name>phase</Conservative_phase_field_name>
    <Auto_register_conservative_phase_field>true</Auto_register_conservative_phase_field>
    <Conservative_phase_reconcile_geometry>true</Conservative_phase_reconcile_geometry>
    <Conservative_phase_momentum_relative_tolerance>1.0e-10</Conservative_phase_momentum_relative_tolerance>
    <Enable_interface_kinematic>true</Enable_interface_kinematic>
    <Interface_kinematic_marker>71</Interface_kinematic_marker>
    <LS type="GMRES">
      <Linear_algebra type="fsils">
        <Preconditioner>fsils</Preconditioner>
      </Linear_algebra>
      <Tolerance>1.0e-10</Tolerance>
      <Absolute_tolerance>1.0e-13</Absolute_tolerance>
    </LS>
  </Add_equation>
  <Add_equation type="fluid">
    <Coupled>true</Coupled>
    <Free_surface_physical_model>IncompressibleTwoFluid</Free_surface_physical_model>
    <Level_set_field_name>level_set</Level_set_field_name>
    <Generated_interface_domain_id>material_interface</Generated_interface_domain_id>
    <Material_interface_marker>71</Material_interface_marker>
    <Negative_phase_density>10000</Negative_phase_density>
    <Negative_phase_dynamic_viscosity>0.10000000000000001</Negative_phase_dynamic_viscosity>
    <Positive_phase_density>1</Positive_phase_density>
    <Positive_phase_dynamic_viscosity>0.001</Positive_phase_dynamic_viscosity>
    <Two_fluid_surface_tension>0</Two_fluid_surface_tension>
    <Two_fluid_interface_nitsche_gamma>24</Two_fluid_interface_nitsche_gamma>
    <Force_x>0</Force_x>
    <Force_y>0</Force_y>
    <Force_z>0</Force_z>
    <LS type="NS">
      <Linear_algebra type="fsils">
        <Preconditioner>fsils</Preconditioner>
      </Linear_algebra>
      <Max_iterations>100</Max_iterations>
      <Tolerance>1.0e-10</Tolerance>
      <Absolute_tolerance>1.0e-13</Absolute_tolerance>
    </LS>
  </Add_equation>
</svMultiPhysicsFile>
)xml";

inline constexpr const char* kMeshVtu = R"vtu(<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="25" NumberOfCells="32">
      <PointData>
        <DataArray type="Int64" Name="GlobalNodeID" format="ascii">
          1 2 3 4 5 6 7 8
          9 10 11 12 13 14 15 16
          17 18 19 20 21 22 23 24
          25
        </DataArray>
        <DataArray type="Float64" Name="level_set" format="ascii">
          -0.60999999999999999 -0.35999999999999999 -0.10999999999999999 0.14000000000000001 0.39000000000000001 -0.60999999999999999 -0.35999999999999999 -0.10999999999999999
          0.14000000000000001 0.39000000000000001 -0.60999999999999999 -0.35999999999999999 -0.10999999999999999 0.14000000000000001 0.39000000000000001 -0.60999999999999999
          -0.35999999999999999 -0.10999999999999999 0.14000000000000001 0.39000000000000001 -0.60999999999999999 -0.35999999999999999 -0.10999999999999999 0.14000000000000001
          0.39000000000000001
        </DataArray>
        <DataArray type="Float64" Name="u_negative" NumberOfComponents="2" format="ascii">
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0
        </DataArray>
        <DataArray type="Float64" Name="p_negative" format="ascii">
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0
        </DataArray>
        <DataArray type="Float64" Name="u_positive" NumberOfComponents="2" format="ascii">
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0
        </DataArray>
        <DataArray type="Float64" Name="p_positive" format="ascii">
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0 0 0 0 0 0 0 0
          0
        </DataArray>
      </PointData>
      <CellData>
        <DataArray type="Int64" Name="GlobalElementID" format="ascii">
          1 2 3 4 5 6 7 8
          9 10 11 12 13 14 15 16
          17 18 19 20 21 22 23 24
          25 26 27 28 29 30 31 32
        </DataArray>
      </CellData>
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          0 0 0 0.25 0 0
          0.5 0 0 0.75 0 0
          1 0 0 0 0.25 0
          0.25 0.25 0 0.5 0.25 0
          0.75 0.25 0 1 0.25 0
          0 0.5 0 0.25 0.5 0
          0.5 0.5 0 0.75 0.5 0
          1 0.5 0 0 0.75 0
          0.25 0.75 0 0.5 0.75 0
          0.75 0.75 0 1 0.75 0
          0 1 0 0.25 1 0
          0.5 1 0 0.75 1 0
          1 1 0
        </DataArray>
      </Points>
      <Cells>
        <DataArray type="Int64" Name="connectivity" format="ascii">
          0 1 6 0 6 5 1 2 6 2 7 6
          2 3 8 2 8 7 3 4 8 4 9 8
          5 6 10 6 11 10 6 7 12 6 12 11
          7 8 12 8 13 12 8 9 14 8 14 13
          10 11 16 10 16 15 11 12 16 12 17 16
          12 13 18 12 18 17 13 14 18 14 19 18
          15 16 20 16 21 20 16 17 22 16 22 21
          17 18 22 18 23 22 18 19 24 18 24 23
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">
          3 6 9 12 15 18 21 24
          27 30 33 36 39 42 45 48
          51 54 57 60 63 66 69 72
          75 78 81 84 87 90 93 96
        </DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">
          5 5 5 5 5 5 5 5
          5 5 5 5 5 5 5 5
          5 5 5 5 5 5 5 5
          5 5 5 5 5 5 5 5
        </DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
)vtu";

/**
 * @brief The deck in a new directory under the system's temporary
 *        directory, which is the working directory while this lives.
 *
 * Collective over the world communicator: rank 0 writes the deck and
 * removes the directory at the end; every rank works in it.
 */
class DeckDirectory {
public:
    DeckDirectory()
        : previous_(std::filesystem::current_path()), owner_(svmp::MeshComm::world().rank() == 0)
    {
        const auto world = svmp::MeshComm::world();
        std::uint64_t id = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
#if FE_HAS_MPI
        if (world.is_parallel()) {
            MPI_Bcast(&id, 1, MPI_UINT64_T, 0, world.native());
        }
#endif
        directory_ = std::filesystem::temp_directory_path() /
                     ("svmp_two_fluid_constant_state_" + std::to_string(id));
        if (owner_) {
            std::filesystem::create_directories(directory_);
            std::ofstream(directory_ / "solver.xml") << kSolverXml;
            std::ofstream(directory_ / "mesh.vtu") << kMeshVtu;
        }
        barrier();
        std::filesystem::current_path(directory_);
    }

    ~DeckDirectory()
    {
        barrier();
        std::error_code ignored;
        std::filesystem::current_path(previous_, ignored);
        if (owner_) {
            std::filesystem::remove_all(directory_, ignored);
        }
    }

    DeckDirectory(const DeckDirectory&) = delete;
    DeckDirectory& operator=(const DeckDirectory&) = delete;

    /// The deck's solver.xml.
    [[nodiscard]] std::filesystem::path xml() const { return directory_ / "solver.xml"; }

private:
    static void barrier()
    {
#if FE_HAS_MPI
        const auto world = svmp::MeshComm::world();
        if (world.is_parallel()) {
            MPI_Barrier(world.native());
        }
#endif
    }

    std::filesystem::path previous_;
    std::filesystem::path directory_;
    bool owner_;
};

/// The console format main() sets before it runs the driver (main.cpp:
/// scientific notation, 16 digits); the TimeLoop lines print in it.
inline constexpr int kMainConsolePrecision = 16;

/**
 * @brief Runs the deck through ApplicationDriver::run and returns what the
 *        run printed, as golden lines (test::capturedLogLines).
 *
 * The console stream starts as main() leaves it (kMainConsolePrecision,
 * scientific), so the console lines show the precision the run's records
 * leave on it.
 * Its format is restored afterwards.  Collective over the world
 * communicator.
 */
inline std::vector<std::string> runDeck()
{
    const DeckDirectory deck;
    const auto flags = std::cout.flags();
    std::cout << std::scientific;
    auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange(
        [&] { ::application::core::ApplicationDriver::run(deck.xml().string()); },
        kMainConsolePrecision);
    std::cout.flags(flags);
    return lines;
}

/**
 * @brief The values of the deck's records that are round-off of an exact
 *        zero, which the goldens hold within the tolerance of the run
 *        comparison: the nonlinear residual norms of the state at rest.
 *
 * Compiled kernels may fuse a multiply into the add it feeds, which rounds
 * once instead of twice, so terms that cancel exactly in separately rounded
 * arithmetic (a * b - a * b) can leave the rounding error of one product.
 * Every other word of a record is compared in bytes.
 */
inline const svmp::FE::test::ToleratedLineValues kRoundOffValues{
    {"nonlinear_initial_residual_norm", "nonlinear_final_residual_norm"}};

/**
 * @brief The accepted interface record (map entry R1.9) of the deck's
 *        backward-Euler run on one rank, as the driver prints it.
 *
 * The run is at rest, so every value is exact but those of kRoundOffValues,
 * and the two-rank run prints the same values: only the snapshot's revision
 * keys and the algebraic revisions, which follow the rank count, differ
 * (withoutRevisionKeys).
 */
inline constexpr const char* kInterfaceRecord =
    "[INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics "
    "diagnostic=two_fluid_interface_history semantics=operator_stage scheme='BackwardEuler' "
    "accepted_step=1 attempt=0 state_time=0.01 interface_marker=71 "
    "snapshot_revision=15947026554533694356 transient_penalty_effective_dt=0.01 "
    "interface_quadrature_points=16 interface_measure=1 interface_normal_integral_0=1 "
    "interface_normal_integral_1=0 interface_normal_integral_2=0 velocity_jump_sq=0 "
    "velocity_jump_normal_sq=0 velocity_jump_tangential_sq=0 negative_normal_flux=0 "
    "positive_normal_flux=0 normal_flux_jump=0 negative_mass_flux=0 positive_mass_flux=0 "
    "mean_pressure_jump=0 pressure_jump_sq=0 pressure_jump_integral=0 traction_jump_sq=0 "
    "traction_jump_normal_integral=0 negative_traction_integral_0=0 negative_traction_integral_1=0 "
    "negative_traction_integral_2=0 positive_traction_integral_0=0 positive_traction_integral_1=0 "
    "positive_traction_integral_2=0 traction_jump_integral_0=0 traction_jump_integral_1=0 "
    "traction_jump_integral_2=0 viscous_traction_jump_sq=0 negative_viscous_traction_integral_0=0 "
    "negative_viscous_traction_integral_1=0 negative_viscous_traction_integral_2=0 "
    "positive_viscous_traction_integral_0=0 positive_viscous_traction_integral_1=0 "
    "positive_viscous_traction_integral_2=0 viscous_traction_jump_integral_0=0 "
    "viscous_traction_jump_integral_1=0 viscous_traction_jump_integral_2=0 surface_energy_work=0 "
    "nitsche_consistency_work=0 nitsche_adjoint_work=0 nitsche_penalty_work=0 "
    "negative_phase_quadrature_points=84 negative_density=10000 negative_volume=0.61 "
    "negative_mass=6100 negative_momentum_0=0 negative_momentum_1=0 "
    "negative_momentum_2=0 negative_mean_velocity_0=0 negative_mean_velocity_1=0 "
    "negative_mean_velocity_2=0 negative_maximum_quadrature_speed=0 negative_kinetic_energy=0 "
    "negative_pressure_integral=0 negative_mean_pressure=0 negative_pressure_squared_integral=0 "
    "negative_pressure_gradient_integral_0=0 negative_pressure_gradient_integral_1=0 "
    "negative_pressure_gradient_integral_2=0 negative_body_force_density_integral_0=0 "
    "negative_body_force_density_integral_1=0 negative_body_force_density_integral_2=0 "
    "negative_hydrostatic_residual_integral_0=0 negative_hydrostatic_residual_integral_1=0 "
    "negative_hydrostatic_residual_integral_2=0 negative_hydrostatic_residual_sq=0 "
    "positive_phase_quadrature_points=60 positive_density=1 positive_volume=0.39 "
    "positive_mass=0.39 positive_momentum_0=0 positive_momentum_1=0 "
    "positive_momentum_2=0 positive_mean_velocity_0=0 positive_mean_velocity_1=0 "
    "positive_mean_velocity_2=0 positive_maximum_quadrature_speed=0 positive_kinetic_energy=0 "
    "positive_pressure_integral=0 positive_mean_pressure=0 positive_pressure_squared_integral=0 "
    "positive_pressure_gradient_integral_0=0 positive_pressure_gradient_integral_1=0 "
    "positive_pressure_gradient_integral_2=0 positive_body_force_density_integral_0=0 "
    "positive_body_force_density_integral_1=0 positive_body_force_density_integral_2=0 "
    "positive_hydrostatic_residual_integral_0=0 positive_hydrostatic_residual_integral_1=0 "
    "positive_hydrostatic_residual_integral_2=0 positive_hydrostatic_residual_sq=0 "
    "prescribed_pressure_jump_applicable=false prescribed_viscous_traction_jump_applicable=false "
    "prescribed_stress_jump_residual_applicable=false momentum_reconciliation_applicable=true "
    "corrected_snapshot_revision=15947026554533694356 raw_algebraic_revision=16193283668203482397 "
    "corrected_algebraic_revision=16193283668203482397 momentum_relative_tolerance=1e-10 "
    "velocity_update_applied=false negative_momentum_delta_norm=0 negative_allowed_momentum_delta=0 "
    "positive_momentum_delta_norm=0 positive_allowed_momentum_delta=0 "
    "momentum_reconciliation_satisfied=true accepted_stage_numerics_applicable=true "
    "nonlinear_converged=true nonlinear_iterations=0 nonlinear_initial_residual_norm=0 "
    "nonlinear_final_residual_norm=0 nonlinear_reason='converged' linear_converged=true "
    "linear_iterations=0 linear_relative_residual=0 "
    "linear_reason='not_required_exact_entry_convergence' blockschur_outer_iterations=0 "
    "negative_velocity_aggregate_dofs=10 negative_pressure_aggregate_dofs=5 "
    "positive_velocity_aggregate_dofs=10 positive_pressure_aggregate_dofs=5 "
    "pressure_stabilization_work=unavailable phase_iteration_scope=shared_coupled_solve";

/**
 * @brief @p line with the value of each of its revision keys replaced by
 *        "<revision>": snapshot_revision, corrected_snapshot_revision,
 *        raw_algebraic_revision and corrected_algebraic_revision (the words
 *        of the snapshot and of the state, which follow the rank count).
 */
inline std::string withoutRevisionKeys(const std::string& line)
{
    std::string out;
    std::istringstream words(line);
    std::string word;
    while (words >> word) {
        const auto equals = word.find('=');
        const auto key = word.substr(0, equals);
        if (equals != std::string::npos &&
            (key == "snapshot_revision" || key == "corrected_snapshot_revision" ||
             key == "raw_algebraic_revision" || key == "corrected_algebraic_revision")) {
            word = key + "=<revision>";
        }
        out += out.empty() ? word : " " + word;
    }
    return out;
}

/**
 * @brief The record lines of a two-fluid run that its goldens compare.
 *
 * Every momentum-reconciliation record (diagnostic
 * two_fluid_momentum_reconciliation) and accepted interface record
 * (two_fluid_interface_history), in the order printed, each accepted
 * interface record followed by the line after it: the console line that
 * shows the precision the step's records leave on the console stream.
 */
inline std::vector<std::string> recordLines(const std::vector<std::string>& lines)
{
    const auto names = [](const std::string& line, std::string_view diagnostic) {
        const std::string key = " diagnostic=" + std::string(diagnostic) + " ";
        return line.find(key) != std::string::npos;
    };
    std::vector<std::string> records;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (names(lines[index], "two_fluid_momentum_reconciliation")) {
            records.push_back(lines[index]);
        } else if (names(lines[index], "two_fluid_interface_history")) {
            records.push_back(lines[index]);
            if (index + 1 < lines.size()) {
                records.push_back(lines[index + 1]);
            }
        }
    }
    return records;
}

} // namespace application_test::two_fluid_constant_state

#endif // SVMP_APPLICATION_TESTS_SUPPORT_TWO_FLUID_CONSTANT_STATE_DECK_H
