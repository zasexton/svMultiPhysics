#pragma once

#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyBalance.h"
#include "FE/LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "FE/Systems/OperatorStageMetadata.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace svmp::FE::level_set { class LevelSetGeometryService; }

class Parameters;

namespace application {
namespace core {

struct SimulationComponents;
struct VtkTimeSeriesCollection;

// The maintenance ledger is FE's; the free-surface formulation declares its channels and owns the endpoint channels.
using svmp::FE::systems::EnergyBalanceAttemptStatus;
using svmp::FE::level_set::MaintenanceSubstage;
using svmp::FE::level_set::LevelSetMaintenanceScheduleStage;
using svmp::FE::level_set::InterfaceChannelValues;
using svmp::FE::level_set::MaintenanceLedgerTransaction;
using svmp::FE::level_set::MaintenanceSubstageRow;
using svmp::FE::level_set::SubstageAccountChange;
using svmp::FE::level_set::SubstageAccountBreakdown;
using svmp::FE::level_set::MaintenanceLedgerAttempt;
using svmp::FE::level_set::MaintenanceStepAccount;
using svmp::FE::level_set::accumulateMaintenanceStepAccount;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceResidualWorkChannels;
using svmp::Physics::formulations::navier_stokes::free_surface::evaluateFreeSurfaceResidualWorkChannels;
using svmp::Physics::formulations::navier_stokes::free_surface::evaluateLevelSetMaintenancePhysicalEndpointChannels;
using svmp::FE::level_set::MaintenanceSubstageLedger;
using svmp::FE::level_set::LevelSetMaintenanceTransactionDecision;
using svmp::FE::level_set::collectiveLevelSetMaintenanceTransactionDecision;

class ApplicationDriver {
public:
  // How far ApplicationDriver::run goes.  Full runs the simulation.
  // ResolveOnly (svMultiPhysics --resolve-only XML_FILE) builds the
  // simulation as a full run does, writes effective_configuration.json and
  // stops before the first solve: the resolved configuration of a deck can
  // be compared without running it.
  enum class RunMode {
    Full,
    ResolveOnly,
  };

  static bool shouldUseNewSolver(const std::string& xml_file);
  static void run(const std::string& xml_file, RunMode mode = RunMode::Full);

private:
  static void runWithParameters(const Parameters& params, RunMode mode);
  static void runSteadyState(SimulationComponents& sim, const Parameters& params, VtkTimeSeriesCollection* pvd);
  static void runTransient(SimulationComponents& sim, const Parameters& params, VtkTimeSeriesCollection* pvd);
  static void outputResults(const SimulationComponents& sim, const Parameters& params, int step,
                            double time, VtkTimeSeriesCollection* pvd,
                            std::optional<svmp::FE::systems::OperatorStageCapabilities> stage_capabilities = std::nullopt,
                            svmp::FE::level_set::LevelSetGeometryService* material_geometry = nullptr,
                            bool material_distance_current = false);
};

} // namespace core
} // namespace application
