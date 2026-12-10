#include "Physics/Formulations/NavierStokes/FreeSurface/SnapshotFunctionals.h"

#include "Application/Core/ApplicationDriver.h"
#include "Application/Core/BackendEnvironment.h"
#include "FE/Core/LogRecord.h"

#include "Application/Core/ActiveDomainOutput.h"
#include "Application/Core/LevelSetCutConfiguration.h"
#include "Application/Core/LevelSetMaintenanceConfiguration.h"
#include "Application/Core/LevelSetMaintenanceTransactionConsensus.h"
#include "Application/Core/LevelSetPdeVelocityExtension.h"
#include "Application/Core/OopMpiLog.h"
#include "Application/Core/SimulationBuilder.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Options/NavierStokesRegistration.h"
#include "Application/Translators/EquationTranslator.h"
#include "Application/Translators/LevelSetConfigurationParsing.h"

#include "FE/Assembly/Assembler.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Assembly/CutGeometryMemoryReport.h"
#include "FE/Assembly/GlobalSystemView.h"
#include "FE/Basis/BasisCache.h"
#include "FE/Basis/NodeOrderingConventions.h"
#include "FE/Backends/Interfaces/GenericVector.h"
#include "FE/Backends/MUMPS/MumpsDistributedSolver.h"
#include "FE/Constraints/AffineConstraints.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/LevelSet/LevelSetCutTopology.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/ContactStageParticipant.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowStep.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/Assembly/MeshAccess.h"
#include "Application/Core/PlanarMaterialResults.h"
#include "Application/Core/PlanarMaterialRestart.h"
#include "FE/Auxiliary/AuxiliaryStateManager.h"
#include "FE/LevelSet/LevelSetCellEvaluator.h"
#include "FE/LevelSet/LevelSetConservativePhaseOperator.h"
#include "FE/LevelSet/LevelSetConservativePhaseArtifact.h"
#include "FE/LevelSet/LevelSetConservativePhaseRegions.h"
#include "FE/LevelSet/LevelSetConservativePhaseState.h"
#include "FE/LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "FE/LevelSet/LevelSetMaintenanceSchedule.h"
#include "FE/LevelSet/Maintenance/LevelSetMaintenanceConfiguration.h"
#include "FE/Core/FEException.h"
#include "FE/LevelSet/Maintenance/LevelSetMaintenancePipeline.h"
#include "FE/LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "FE/LevelSet/Maintenance/LevelSetWallAwareMaintenance.h"
#include "FE/LevelSet/LevelSetImplicitCutQuadratureBackend.h"
#include "FE/LevelSet/LevelSetInterfaceLifecycle.h"
#include "FE/LevelSet/LevelSetKinematicReconciliation.h"
#include "FE/LevelSet/LevelSetSignDefinitePatchBounds.h"
#include "FE/LevelSet/LevelSetInterfacePreservingRedistancing.h"
#include "FE/LevelSet/LevelSetInterfacePreservingRedistancing3D.h"
#include "FE/LevelSet/LevelSetTransport.h"
#include "FE/LevelSet/LevelSetVelocityExtensionConstraint.h"
#include "FE/LevelSet/Extension/LevelSetVelocityExtensionRefresh.h"
#include "FE/LevelSet/LevelSetVolume.h"
#include "FE/LevelSet/LevelSetWallContactConstraint.h"
#include "FE/Geometry/MappingFactory.h"
#include "FE/Geometry/CutQuadratureMapping.h"
#include "FE/Interfaces/GeneratedActiveBoundaryDomain.h"
#include "FE/Core/DeterministicParallel.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/CertificateEnvironment.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/LevelSetRecords.h"
#include "FE/Core/AggregationGuardDiagnostics.h"
#include "FE/Core/HaloDiagnostics.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/ContactLineStageObservables.h"
#include "FE/Interfaces/LevelSetGeometrySnapshot.h"
#include "Physics/Formulations/NavierStokes/TwoFluid/IncompressibleTwoFluidDiagnostics.h"
#include "FE/Interfaces/MaterialInterfaceTransportVelocity.h"
#include "FE/Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"
#include "FE/PostProcessing/DerivedResultTypes.h"
#include "FE/PostProcessing/DerivedResultEvaluator.h"
#include "FE/PostProcessing/ScalarHistory.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/CutIntegrationInvalidation.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/TimeStepping/FieldRepairPublication.h"
#include "FE/TimeStepping/GeneratedState.h"
#include "FE/TimeStepping/MeshNormalStageParticipant.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/ContactOperatorStageCapture.h"
#include "FE/Analysis/ConstraintRangeCertificate.h"
#include "FE/TimeStepping/NewtonSolver.h"
#include "FE/TimeStepping/OverlappingFieldInitialization.h"
#include "FE/TimeStepping/StepContext.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/StepParticipants.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Core/MeshComm.h"
#include "Mesh/Topology/CellTopology.h"
#include "Mesh/Topology/DistributedTopology.h"
#include "Physics/Core/PhysicsModule.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/AcceptedFunctionalRecorder.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyParticipant.h"
#include "FE/LevelSet/LevelSetVolumeConstrainedMinimizer.h"
#include "Physics/Formulations/NavierStokes/TwoFluid/TwoFluidAcceptedStage.h"
#include "Physics/Formulations/NavierStokes/TwoFluid/TwoFluidStageParticipant.h"
#include "Parameters.h"
#include "tinyxml2.h"
#include "FE/Systems/ALEBinding.h"
#include "FE/Systems/FieldBinding.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/FunctionalRecords.h"
#include "Physics/Formulations/NavierStokes/TwoFluid/TwoFluidStageRecords.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef MESH_HAS_MPI
#include <mpi.h>
#endif

namespace application::core {

// The complete energy record of a level-set run
// (Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyBalance.h) on the FE energy-balance ledger
// (FE/Systems/EnergyBalanceLedger.h).
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceAcceptedEnergyGroup;
using svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceEnergyBalanceCatalogue;
using svmp::Physics::formulations::navier_stokes::free_surface::summarizeAcceptedFreeSurfaceEnergyGroup;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCompleteEnergyCandidate;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCompleteEnergyBuildResult;
using svmp::Physics::formulations::navier_stokes::free_surface::buildFixedTopologyOnePhaseEnergyCandidate;
using svmp::Physics::formulations::navier_stokes::free_surface::buildUnstagedFreeSurfaceEnergyAttemptMetadata;
using svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceEnergyRejectionReasonForStepReject;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceAggregationEnergyClassification;
using svmp::Physics::formulations::navier_stokes::free_surface::classifyAcceptedAggregationEnergy;
using svmp::Physics::formulations::navier_stokes::free_surface::logLevelSetMaintenanceWorkPublishedSince;
using svmp::Physics::formulations::navier_stokes::free_surface::logLevelSetMaintenancePhysicalEndpointChannels;

} // namespace application::core

namespace {

using Clock = std::chrono::steady_clock;
using application::core::ActiveCutVolumeRequest;
using application::core::LevelSetMaintenanceConfigurationHandle;
using application::core::LevelSetActiveSide;
using application::core::activeCutVolumeRequests;

double secondsSince(Clock::time_point start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void writeEffectiveConfigurationArtifact(
    const application::core::SimulationComponents& sim,
    const Parameters& params,
    const svmp::MeshComm& comm)
{
  if (comm.rank() != 0) {
    return;
  }

  std::vector<svmp::Physics::EffectiveConfigurationArtifact> artifacts;
  artifacts.reserve(sim.physics_modules.size());
  for (const auto& module : sim.physics_modules) {
    if (!module) {
      continue;
    }
    if (auto artifact = module->effectiveConfigurationArtifact()) {
      if (artifact->component.empty() || artifact->json.empty()) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] A physics module returned an incomplete effective-configuration artifact.");
      }
      artifacts.push_back(std::move(*artifact));
    }
  }
  if (artifacts.empty()) {
    return;
  }

  std::sort(artifacts.begin(), artifacts.end(), [](const auto& lhs, const auto& rhs) {
    return std::tie(lhs.component, lhs.json) < std::tie(rhs.component, rhs.json);
  });

  std::filesystem::path output_directory = ".";
  if (params.general_simulation_parameters.save_results_in_folder.defined() &&
      !params.general_simulation_parameters.save_results_in_folder.value().empty()) {
    output_directory =
        params.general_simulation_parameters.save_results_in_folder.value();
  }
  std::filesystem::create_directories(output_directory);

  const auto output_path = output_directory / "effective_configuration.json";
  const auto temporary_path =
      output_directory / "effective_configuration.json.tmp";
  {
    std::ofstream output(temporary_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Failed to open effective-configuration artifact '" +
          temporary_path.string() + "'.");
    }
    output << "{\"artifact_schema_version\":1,\"modules\":[";
    for (std::size_t i = 0; i < artifacts.size(); ++i) {
      if (i != 0u) {
        output << ',';
      }
      output << artifacts[i].json;
    }
    output << "]";
    if (const auto environment_names = application::core::applicationEnvironmentRegistry().configurationRecord();
        !environment_names.empty()) {
      output << ',' << environment_names;
    }
    output << "}\n";
    output.flush();
    if (!output.good()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Failed to write effective-configuration artifact '" +
          temporary_path.string() + "'.");
    }
  }

  std::error_code rename_error;
  std::filesystem::rename(temporary_path, output_path, rename_error);
  if (rename_error) {
    std::error_code remove_error;
    std::filesystem::remove(output_path, remove_error);
    rename_error.clear();
    std::filesystem::rename(temporary_path, output_path, rename_error);
  }
  if (rename_error) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Failed to publish effective-configuration artifact '" +
        output_path.string() + "': " + rename_error.message());
  }

  svmp::FE::logRecord(
      svmp::FE::LogRecord("ApplicationDriver", "wrote effective configuration")
          .diagnostic("effective_configuration")
          .quoted("path", output_path.string())
          .rootOnly());
}

// The writer of scalar_history.csv in the results folder when the deck sets
// <Write_scalar_history>: one row per accepted step with every scalar the
// formulations record (FE/PostProcessing/ScalarHistory.h).  Null when the
// key is off.
std::shared_ptr<svmp::FE::post::ScalarHistoryWriter> makeScalarHistoryWriter(
    const application::core::SimulationComponents& sim,
    const Parameters& params, const application::core::PlanarMaterialRestart* restart = nullptr,
    const std::filesystem::path& prefix = {}, bool retain_prefix = false)
{
  const auto& general = params.general_simulation_parameters;
  if (!general.write_scalar_history.value()) {
    return nullptr;
  }
  std::filesystem::path directory = ".";
  if (general.save_results_in_folder.defined() &&
      !general.save_results_in_folder.value().empty()) {
    directory = general.save_results_in_folder.value();
  }
  const svmp::FE::systems::CollectiveCommunicator comm(svmp::FE::systems::activeMeshCommunicator(*sim.fe_system));
  std::exception_ptr failure;
  if (comm.rank() == 0) try { std::filesystem::create_directories(directory); }
  catch (...) { failure = std::current_exception(); }
  svmp::FE::systems::requireCollectivePhasePreparation(failure, comm, "prepare scalar history directory");
  const auto path = directory / "scalar_history.csv";
  std::optional<std::string> installed;
  if (restart) {
    bool new_segment = false;
    installed = application::core::restoreMaterialScalarHistory(path, svmp::FE::post::scalarHistoryHeader(*sim.fe_system),
        *restart, prefix, sim.time_history->time(), comm, new_segment);
    if (new_segment && comm.rank() == 0)
      application::core::oopCout() << "[svMultiPhysics::Application] Starting a scalar history segment at accepted step "
                << static_cast<std::int64_t>(restart->accepted_step)+1 << std::endl;
  }
  auto writer = std::make_shared<svmp::FE::post::ScalarHistoryWriter>(
      *sim.fe_system, path.string(), comm, std::move(installed), retain_prefix);
  svmp::FE::logRecord(
      svmp::FE::LogRecord("ApplicationDriver", "writing scalar history")
          .diagnostic("scalar_history")
          .quoted("path", path.string())
          .integer("columns", svmp::FE::post::scalarHistoryColumns(*sim.fe_system).size())
          .rootOnly());
  return writer;
}

// Registers the free-surface step participants of a transient run before
// the base callbacks, in the order they observe each converged operator
// stage: the accepted contact stages, the fitted-ALE operator-stage
// measurements, the two-fluid accepted-stage diagnostics and the energy
// account.  The candidate-discarded and step-rejected hooks unwind in the
// reverse order (FE/TimeStepping/StepParticipants.h).
void addFreeSurfaceStepParticipants(
    svmp::FE::timestepping::StepParticipantList& list,
    std::shared_ptr<svmp::FE::timestepping::IStepParticipant> contact_stage,
    std::shared_ptr<svmp::FE::timestepping::IStepParticipant> fitted_ale_stage,
    std::shared_ptr<svmp::FE::timestepping::IStepParticipant> two_fluid_stage,
    std::shared_ptr<svmp::FE::timestepping::IStepParticipant> energy)
{
  list.add(std::move(contact_stage));
  list.add(std::move(fitted_ale_stage));
  list.add(std::move(two_fluid_stage));
  list.add(std::move(energy));
}

svmp::MeshComm activeFESystemCommunicator(
    const svmp::FE::systems::FESystem& system)
{
#if defined(MESH_HAS_MPI) && FE_HAS_MPI
  return svmp::MeshComm(system.activeMpiCommunicator());
#else
  (void)system;
  return svmp::MeshComm::self();
#endif
}

svmp::FE::systems::CollectiveCommunicator feCollectiveCommunicator(
    const svmp::MeshComm& comm)
{
#if defined(MESH_HAS_MPI) && FE_HAS_MPI
  return svmp::FE::systems::CollectiveCommunicator(
      comm.native(), static_cast<int>(comm.rank()), comm.size());
#else
  (void)comm;
  return {};
#endif
}

// The generated cut-context lifecycle lives in
// FE/LevelSet/LevelSetGeometryService.h; the driver keeps its own spellings.
std::vector<int> communicatorWideBoundaryMarkers(
    const svmp::FE::assembly::IMeshAccess& mesh,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::communicatorWideBoundaryMarkers(
      mesh, feCollectiveCommunicator(comm));
}

std::vector<std::size_t> communicatorWideIndexUnion(
    std::vector<std::size_t> local_indices,
    std::size_t upper_bound,
    const svmp::MeshComm& comm,
    std::string_view purpose)
{
  return svmp::FE::systems::collectiveIndexUnion(
      std::move(local_indices), upper_bound, feCollectiveCommunicator(comm),
      purpose);
}



using OutputTimingStats = svmp::FE::systems::CollectiveTimingStatistics;

using svmp::FE::level_set::cutGeometryMemoryReportEnabled;
using svmp::FE::level_set::logCutGeometryMemory;

OutputTimingStats reduceOutputTiming(double local, const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveTimingStatistics(
      local, feCollectiveCommunicator(comm));
}

void printOutputTimingLine(const char* label,
                           const OutputTimingStats& stats,
                           bool mpi_parallel,
                           double parent_seconds = 0.0)
{
  const double pct = parent_seconds > 0.0 ? 100.0 * stats.local / parent_seconds : 0.0;
  if (mpi_parallel) {
    std::fprintf(stderr,
                 "  %-24s %10.6f s  (%5.1f%%)  rank min/mean/max %10.6f / %10.6f / %10.6f s\n",
                 label,
                 stats.local,
                 pct,
                 stats.min,
                 stats.mean,
                 stats.max);
  } else {
    std::fprintf(stderr,
                 "  %-24s %10.6f s  (%5.1f%%)\n",
                 label,
                 stats.local,
                 pct);
  }
}

/// @brief Detect the number of physical CPU cores (excluding hyperthreads).
/// Falls back to std::thread::hardware_concurrency() if detection fails.
int detectPhysicalCores()
{
  int physical = 0;
#if defined(__linux__)
  // Count unique physical cores from sysfs topology.
  // Each /sys/devices/system/cpu/cpuN/topology/thread_siblings_list contains
  // the list of sibling logical CPUs sharing one physical core. We count
  // unique "first sibling" entries to get the physical core count.
  std::set<int> seen_first_siblings;
  for (int cpu = 0; cpu < 4096; ++cpu) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    std::ifstream f(path);
    if (!f.is_open()) break;
    int first_sibling = -1;
    // thread_siblings_list format: "0-1" or "0,1" or "0" — first integer is
    // the lowest-numbered sibling.
    f >> first_sibling;
    if (first_sibling >= 0) {
      seen_first_siblings.insert(first_sibling);
    }
  }
  physical = static_cast<int>(seen_first_siblings.size());
#endif
  if (physical <= 0) {
    physical = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  }
  return physical;
}

/// @brief Automatically configure OpenMP thread count based on physical cores
/// and number of MPI ranks sharing this node. If OMP_NUM_THREADS is already set
/// by the user, that value is respected.
///
/// Uses physical cores (not logical/hyperthreaded) because FEM workloads are
/// memory-bandwidth-bound and hyperthreading typically hurts performance.
///
/// Logic: threads_per_rank = floor(physical_cores / ranks_on_this_node)
///        clamped to [1, physical_cores].
void configureOpenMPThreads(const svmp::MeshComm& comm)
{
#ifdef _OPENMP
  // If user explicitly set OMP_NUM_THREADS, respect it.
  if (std::getenv("OMP_NUM_THREADS")) {
    return;
  }

  const int physical_cores = detectPhysicalCores();

  // Determine how many MPI ranks share this physical node.
  int ranks_on_node = 1;
#ifdef MESH_HAS_MPI
  int mpi_initialized = 0;
  MPI_Initialized(&mpi_initialized);
  if (mpi_initialized) {
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(comm.native(), MPI_COMM_TYPE_SHARED, comm.rank(),
                        MPI_INFO_NULL, &node_comm);
    if (node_comm != MPI_COMM_NULL) {
      MPI_Comm_size(node_comm, &ranks_on_node);
      MPI_Comm_free(&node_comm);
    }
  }
#else
  (void)comm;
#endif

  if (ranks_on_node < 1) ranks_on_node = 1;
  int threads = std::max(1, physical_cores / ranks_on_node);
  omp_set_num_threads(threads);
#else
  (void)comm;
#endif
}

std::string trim_copy(std::string s)
{
  auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
  s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
  return s;
}

bool parseBoolValue(const char* env, bool default_value)
{
  if (!env) {
    return default_value;
  }
  std::string v(env);
  std::transform(v.begin(), v.end(), v.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (v == "1" || v == "true" || v == "on" || v == "yes") {
    return true;
  }
  if (v == "0" || v == "false" || v == "off" || v == "no") {
    return false;
  }
  return default_value;
}

bool parseBoolEnv(const char* name, bool default_value)
{
  return parseBoolValue(svmp::FE::environment::value(name), default_value);
}

// <Generalized_alpha_initial_rate> chooses the first generalized-alpha rate
// uDot_0: Consistent (default) solves the PDE-consistent rate, Zero starts
// from zero.
bool generalizedAlphaInitialRateIsConsistent(
    const GeneralSimulationParameters& general)
{
  const auto& key = general.generalized_alpha_initial_rate;
  if (!key.defined()) {
    return true;
  }
  std::string token = trim_copy(key.value());
  std::transform(token.begin(), token.end(), token.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (token == "consistent") {
    return true;
  }
  if (token == "zero") {
    return false;
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] <Generalized_alpha_initial_rate> must "
      "be Consistent or Zero; got '" + key.value() + "'.");
}

bool generalizedAlphaPdeRateInitializationRequested(
    const GeneralSimulationParameters& general,
    bool active_cut_domain_present)
{
  // Active-cut systems used to default this solve off because their dt-only
  // operator contains exact zero rows outside the retained physical domain.
  // TimeLoop now regularizes precisely those rows, so an active cut is not a
  // reason to replace the PDE-consistent initial rate with zero.  Keep the
  // argument explicit so this policy remains covered at the application
  // boundary if active-cut startup handling changes again.
  (void)active_cut_domain_present;
  return generalizedAlphaInitialRateIsConsistent(general);
}

struct TransientTimeIntegrationSelection {
  svmp::FE::timestepping::SchemeKind scheme{
      svmp::FE::timestepping::SchemeKind::GeneralizedAlpha};
  std::string_view canonical_name{"GeneralizedAlpha"};
  std::optional<double> generalized_alpha_rho_inf{0.5};
  svmp::FE::Real stage_alpha_f{svmp::FE::Real{1.0}};
};

constexpr std::array<std::pair<
    std::string_view,
    svmp::FE::timestepping::SchemeKind>, 2>
    kTransientTimeIntegrationSchemes{{
        {"GeneralizedAlpha",
         svmp::FE::timestepping::SchemeKind::GeneralizedAlpha},
        {"BackwardEuler",
         svmp::FE::timestepping::SchemeKind::BackwardEuler},
    }};

svmp::FE::timestepping::SchemeKind parseTransientTimeIntegrationScheme(
    std::string_view name)
{
  const auto entry = std::find_if(
      kTransientTimeIntegrationSchemes.begin(),
      kTransientTimeIntegrationSchemes.end(),
      [name](const auto& candidate) {
        return candidate.first == name;
      });
  if (entry == kTransientTimeIntegrationSchemes.end()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Unsupported "
        "<Transient_time_integration_scheme> '" +
        std::string(name) +
        "'. Supported values are exactly 'GeneralizedAlpha' and "
        "'BackwardEuler'.");
  }
  return entry->second;
}

std::string_view transientTimeIntegrationSchemeName(
    svmp::FE::timestepping::SchemeKind scheme)
{
  const auto entry = std::find_if(
      kTransientTimeIntegrationSchemes.begin(),
      kTransientTimeIntegrationSchemes.end(),
      [scheme](const auto& candidate) {
        return candidate.second == scheme;
      });
  if (entry == kTransientTimeIntegrationSchemes.end()) {
    throw std::logic_error(
        "[svMultiPhysics::Application] Transient scheme is outside the "
        "application-supported set.");
  }
  return entry->first;
}

TransientTimeIntegrationSelection resolveTransientTimeIntegrationSelection(
    const GeneralSimulationParameters& parameters)
{
  const auto scheme =
      parseTransientTimeIntegrationScheme(
          parameters.transient_time_integration_scheme.value());
  TransientTimeIntegrationSelection selection;
  selection.scheme = scheme;
  selection.canonical_name = transientTimeIntegrationSchemeName(scheme);
  if (scheme == svmp::FE::timestepping::SchemeKind::BackwardEuler) {
    // A spectral radius is deliberately inapplicable to backward Euler,
    // which uses the accepted endpoint.
    selection.generalized_alpha_rho_inf = std::nullopt;
    selection.stage_alpha_f = svmp::FE::Real{1.0};
    return selection;
  }

  const double rho_inf =
      parameters.spectral_radius_of_infinite_time_step.value();
  const auto generalized_alpha =
      svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(
          rho_inf);
  selection.generalized_alpha_rho_inf = rho_inf;
  selection.stage_alpha_f =
      static_cast<svmp::FE::Real>(generalized_alpha.alpha_f);
  return selection;
}

double parseDoubleEnv(const char* name, double default_value,
                      const svmp::FE::environment::EnvironmentNameRegistry& registry =
                          svmp::FE::environment::EnvironmentNameRegistry::solver())
{
  const char* env = registry.value(name);
  if (!env) {
    return default_value;
  }
  char* end = nullptr;
  const double value = std::strtod(env, &end);
  if (end == env || !std::isfinite(value)) {
    return default_value;
  }
  return value;
}

int parseIntEnv(const char* name, int default_value)
{
  const char* env = svmp::FE::environment::value(name);
  if (!env) {
    return default_value;
  }
  char* end = nullptr;
  const long value = std::strtol(env, &end, 10);
  if (end == env || value < static_cast<long>(std::numeric_limits<int>::min()) ||
      value > static_cast<long>(std::numeric_limits<int>::max())) {
    return default_value;
  }
  return static_cast<int>(value);
}

void applyNewtonLineSearchEnvOptions(svmp::FE::timestepping::NewtonOptions& opts)
{
  opts.line_search_max_iterations =
      std::max(1, parseIntEnv("SVMP_NEWTON_LINE_SEARCH_MAX_ITERATIONS",
                              opts.line_search_max_iterations));
  opts.line_search_alpha_min =
      parseDoubleEnv("SVMP_NEWTON_LINE_SEARCH_ALPHA_MIN",
                     opts.line_search_alpha_min);
  opts.line_search_shrink =
      parseDoubleEnv("SVMP_NEWTON_LINE_SEARCH_SHRINK",
                     opts.line_search_shrink);
  opts.line_search_c1 =
      parseDoubleEnv("SVMP_NEWTON_LINE_SEARCH_C1",
                     opts.line_search_c1);
  opts.line_search_fail_on_no_reduction =
      parseBoolEnv("SVMP_NEWTON_LINE_SEARCH_FAIL_ON_NO_REDUCTION",
                   opts.line_search_fail_on_no_reduction);
}

void applyNewtonToleranceXmlOptions(
    const GeneralSimulationParameters& general_params,
    svmp::FE::timestepping::NewtonOptions& opts)
{
  if (general_params.newton_absolute_tolerance.defined()) {
    const double value = general_params.newton_absolute_tolerance.value();
    if (!std::isfinite(value) || value < 0.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Newton_absolute_tolerance must be finite and nonnegative.");
    }
    opts.abs_tolerance = value;
  }
  if (general_params.newton_relative_tolerance.defined()) {
    const double value = general_params.newton_relative_tolerance.value();
    if (!std::isfinite(value) || value < 0.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Newton_relative_tolerance must be finite and nonnegative.");
    }
    opts.rel_tolerance = value;
  }
}

void applyNewtonIterationXmlOptions(
    const GeneralSimulationParameters& general_params,
    svmp::FE::timestepping::NewtonOptions& opts)
{
  if (general_params.newton_max_iterations.defined()) {
    const int value = general_params.newton_max_iterations.value();
    if (value < 1) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Newton_max_iterations must be positive.");
    }
    opts.max_iterations = value;
  }
}

void applyNewtonLineSearchXmlOptions(
    const GeneralSimulationParameters& general_params,
    svmp::FE::timestepping::NewtonOptions& opts)
{
  if (general_params.newton_line_search_max_iterations.defined()) {
    opts.line_search_max_iterations =
        std::max(1, general_params.newton_line_search_max_iterations.value());
  }
  if (general_params.newton_line_search_fail_on_no_reduction.defined()) {
    opts.line_search_fail_on_no_reduction =
        general_params.newton_line_search_fail_on_no_reduction.value();
  }
}

void applyNewtonPseudoTransientEnvOptions(svmp::FE::timestepping::NewtonOptions& opts)
{
  auto& ptc = opts.pseudo_transient;
  ptc.enabled =
      parseBoolEnv("SVMP_NEWTON_PTC", ptc.enabled);
  ptc.activate_on_linear_failure =
      parseBoolEnv("SVMP_NEWTON_PTC_ACTIVATE_ON_LINEAR_FAILURE",
                   ptc.activate_on_linear_failure);
  ptc.gamma_initial =
      std::max(0.0,
               parseDoubleEnv("SVMP_NEWTON_PTC_GAMMA_INITIAL",
                              ptc.gamma_initial));

  const double gamma_growth =
      parseDoubleEnv("SVMP_NEWTON_PTC_GAMMA_GROWTH", ptc.gamma_growth);
  if (gamma_growth > 1.0) {
    ptc.gamma_growth = gamma_growth;
  }

  ptc.gamma_max =
      std::max(0.0,
               parseDoubleEnv("SVMP_NEWTON_PTC_GAMMA_MAX",
                              ptc.gamma_max));
  ptc.gamma_drop_tolerance =
      std::max(0.0,
               parseDoubleEnv("SVMP_NEWTON_PTC_GAMMA_DROP_TOLERANCE",
                              ptc.gamma_drop_tolerance));
  ptc.max_linear_retries =
      std::max(1,
               parseIntEnv("SVMP_NEWTON_PTC_MAX_LINEAR_RETRIES",
                           ptc.max_linear_retries));
  ptc.update_from_residual_ratio =
      parseBoolEnv("SVMP_NEWTON_PTC_UPDATE_FROM_RESIDUAL_RATIO",
                   ptc.update_from_residual_ratio);
}

std::string lower_copy(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

bool oopStateTraceEnabled()
{
  const char* env = svmp::FE::environment::value("SVMP_OOP_SOLVER_TRACE");
  if (env == nullptr) {
    return false;
  }
  const auto v = lower_copy(env);
  return !(v == "0" || v == "false" || v == "off" || v == "no");
}

void traceStateVectorFields(const svmp::FE::systems::FESystem& system,
                            svmp::FE::backends::GenericVector& vector,
                            const char* label)
{
  if (!oopStateTraceEnabled()) {
    return;
  }
  const auto view = vector.createAssemblyView();
  if (!view) {
    return;
  }
  const auto& fields = system.fieldMap();
  svmp::FE::LogRecord record("ApplicationDriver", "state vector");
  record.diagnostic("state_vector_fields").quoted("label", label).rootOnly();
  for (std::size_t field = 0; field < fields.numFields(); ++field) {
    const auto& rec = fields.getField(field);
    const auto range = fields.getFieldDofRange(field);
    double sq_norm = 0.0;
    double sum = 0.0;
    double min_value = std::numeric_limits<double>::infinity();
    double max_value = -std::numeric_limits<double>::infinity();
    std::uint64_t count = 0;
    for (svmp::FE::GlobalIndex dof = range.first; dof < range.second; ++dof) {
      const double value = static_cast<double>(view->getVectorEntry(dof));
      sq_norm += value * value;
      sum += value;
      min_value = std::min(min_value, value);
      max_value = std::max(max_value, value);
      ++count;
    }
    const double mean = count > 0 ? sum / static_cast<double>(count) : 0.0;
    record.child("state_vector_field", {"label"})
        .quoted("field", rec.name)
        .value("dofs", count)
        .value("norm", std::sqrt(std::max(0.0, sq_norm)))
        .value("mean", mean)
        .value("min", count > 0 ? min_value : 0.0)
        .value("max", count > 0 ? max_value : 0.0);
  }
  svmp::FE::logRecord(record);
}

bool parse_bool_relaxed(const std::string& raw)
{
  const auto v = lower_copy(trim_copy(raw));
  if (v == "true" || v == "1" || v == "yes" || v == "on") {
    return true;
  }
  if (v == "false" || v == "0" || v == "no" || v == "off") {
    return false;
  }
  return false;
}

std::string normalized_token(std::string value)
{
  value = lower_copy(trim_copy(std::move(value)));
  value.erase(std::remove_if(value.begin(), value.end(),
                             [](unsigned char c) {
                               return c == '_' || c == '-' || std::isspace(c);
                             }),
              value.end());
  return value;
}

std::optional<std::string> first_defined_parameter(
    const std::map<std::string, std::string>& params,
    std::initializer_list<const char*> keys)
{
  for (const char* key : keys) {
    const auto it = params.find(key);
    if (it != params.end() && !trim_copy(it->second).empty()) {
      return it->second;
    }
  }
  return std::nullopt;
}

std::optional<int> first_defined_int_parameter(
    const std::map<std::string, std::string>& params,
    std::initializer_list<const char*> keys)
{
  if (const auto value = first_defined_parameter(params, keys)) {
    return std::stoi(*value);
  }
  return std::nullopt;
}

std::string step_reject_reason_to_string(svmp::FE::timestepping::StepRejectReason r)
{
  return svmp::FE::timestepping::stepRejectReasonName(r);
}

bool requestsCarriedComponentVolume(const Parameters& params, const application::core::SimulationComponents& sim)
{
  for (std::size_t i = 0; i < params.equation_parameters.size(); ++i) {
    const auto* equation = params.equation_parameters[i];
    if (!equation || !equation->type.defined()) continue;
    const bool volume = std::any_of(equation->outputs.begin(), equation->outputs.end(), [](auto* output) {
      return output && output->type.value() == "Volume_integral" && output->get_output_value("Volume");
    });
    if (!volume) continue;
    const auto& level_set = sim.resolved_level_set_equations_by_input_index.at(i);
    if (level_set && level_set->carried_material_interface) return true;
    const auto type = lower_copy(trim_copy(equation->type.value()));
    if (type == "fluid" || type == "stokes") {
      const auto input = application::translators::EquationTranslator::buildInput(*equation, sim.meshes);
      if (svmp::Physics::formulations::navier_stokes::carriedFreeSurfaceLevelSet(input)) return true;
    }
  }
  return false;
}

const EquationParameters* first_equation(const Parameters& params)
{
  for (const auto* e : params.equation_parameters) {
    if (e) {
      return e;
    }
  }
  return nullptr;
}

const EquationParameters* primary_solver_equation(const Parameters& params)
{
  const auto* first = first_equation(params);
  if (first == nullptr) {
    return nullptr;
  }

  if (first->type.defined() && lower_copy(first->type.value()) == "level_set") {
    for (const auto* e : params.equation_parameters) {
      if (e && e->type.defined() && lower_copy(e->type.value()) == "fluid") {
        return e;
      }
    }
  }

  return first;
}

std::vector<const EquationParameters*>
monolithic_solver_control_equations(const Parameters& params)
{
  std::vector<const EquationParameters*> coupled;
  for (auto* equation : params.equation_parameters) {
    if (equation != nullptr && equation->coupled.defined() &&
        equation->coupled.value()) {
      coupled.push_back(equation);
    }
  }
  if (!coupled.empty()) {
    return coupled;
  }

  if (const auto* primary = primary_solver_equation(params)) {
    return {primary};
  }
  return {};
}

void applyMonolithicEquationNewtonControls(
    const Parameters& params,
    svmp::FE::timestepping::NewtonOptions& options)
{
  const auto equations = monolithic_solver_control_equations(params);
  std::optional<int> maximum_iterations;
  std::optional<int> minimum_iterations;
  std::optional<double> strictest_tolerance;
  std::optional<double> strictest_non_level_set_tolerance;

  for (const auto* equation : equations) {
    if (equation->max_iterations.defined()) {
      maximum_iterations = maximum_iterations.has_value()
          ? std::max(*maximum_iterations, equation->max_iterations.value())
          : equation->max_iterations.value();
    }
    if (equation->min_iterations.defined()) {
      const int value = std::max(0, equation->min_iterations.value());
      minimum_iterations = minimum_iterations.has_value()
          ? std::max(*minimum_iterations, value)
          : value;
    }
    if (equation->tolerance.defined()) {
      const double value = equation->tolerance.value();
      if (value > 0.0) {
        strictest_tolerance = strictest_tolerance.has_value()
            ? std::min(*strictest_tolerance, value)
            : value;
        const auto type = equation->type.defined()
            ? normalized_token(equation->type.value())
            : std::string{};
        if (type != "levelset" && type != "levelsettransport") {
          strictest_non_level_set_tolerance =
              strictest_non_level_set_tolerance.has_value()
              ? std::min(*strictest_non_level_set_tolerance, value)
              : value;
        }
      }
    }
  }

  if (maximum_iterations.has_value()) {
    options.max_iterations = *maximum_iterations;
  }
  if (minimum_iterations.has_value()) {
    options.min_iterations = *minimum_iterations;
  }
  if (strictest_tolerance.has_value()) {
    // Coupled level-set equations receive an owned/global named-field gate
    // below.  Apply the monolithic relative criterion to the remaining
    // equations so a dimensionally smaller transport block cannot force an
    // unrelated momentum/pressure block to its tolerance (or be masked by
    // it).  If the solve contains only level-set equations, retain their
    // strictest tolerance as the monolithic fallback.
    options.rel_tolerance = strictest_non_level_set_tolerance.value_or(
        *strictest_tolerance);
    // Equation <Tolerance> is a relative nonlinear target, not a raw-residual
    // absolute tolerance.  Preserve Newton's configured absolute tolerance;
    // callers may override it explicitly through the Newton options/env path.
  }
}

// The FE run state of the field (the redistancing trigger), with the
// static-capillary initialization state and the conservative-phase graph.
struct LevelSetMaintenanceRuntimeState
    : svmp::FE::level_set::LevelSetMaintenanceRuntime {
  bool static_capillary_equilibrium_initialized{false};
  std::optional<svmp::FE::Real> measured_static_capillary_target{};
  bool conservative_phase_initialized{false};
  std::optional<svmp::FE::level_set::LevelSetP1PhaseTransportGraph>
      conservative_phase_graph{};
};

struct LevelSetMaintenanceRequest {
  explicit LevelSetMaintenanceRequest(
      LevelSetMaintenanceConfigurationHandle configured)
      : configuration(std::move(configured))
  {
    if (!configuration) {
      throw std::invalid_argument(
          "[svMultiPhysics::Application] Level-set maintenance requires a nonnull immutable configuration.");
    }
  }

  LevelSetMaintenanceConfigurationHandle configuration;
  LevelSetMaintenanceRuntimeState runtime{};
};

void logAcceptedRedistancingSummary(std::span<const LevelSetMaintenanceRequest> requests)
{
  for (const auto& request : requests) {
    if (request.configuration->transport.interface_preserving_redistancing.enabled) {
      svmp::FE::logRecord(svmp::FE::LogRecord("ApplicationDriver", "redistancing summary")
          .diagnostic("accepted_level_set_redistancing")
          .rootOnly()
          .quoted("field", request.configuration->transport.level_set.field_name)
          .value("completed_triggers", request.runtime.redistancing_calls)
          .value("skipped_triggers", request.runtime.redistancing_skips)
          .value("failed_restorations", request.runtime.redistancing_restoration_failures));
    }
  }
}

std::vector<LevelSetMaintenanceRequest> makeLevelSetMaintenanceRequests(
    std::span<const LevelSetMaintenanceConfigurationHandle> configurations)
{
  std::vector<LevelSetMaintenanceRequest> requests;
  requests.reserve(configurations.size());
  for (const auto& configuration : configurations) {
    requests.emplace_back(configuration);
  }
  return requests;
}

application::core::StaticCapillaryEquilibriumOptions
effectiveStaticCapillaryEquilibriumOptions(
    const LevelSetMaintenanceRequest& request)
{
  auto options = request.configuration->static_capillary_equilibrium;
  if (request.runtime.measured_static_capillary_target.has_value()) {
    options.target_active_measure =
        *request.runtime.measured_static_capillary_target;
  }
  return options;
}

bool hasExplicitUnsupportedConservativePhasePointwiseWallContract(
    std::span<const LevelSetMaintenanceRequest> requests) noexcept
{
  return std::any_of(
      requests.begin(), requests.end(), [](const auto& request) {
        return request.configuration->transport.conservative_phase.enabled &&
               request
                   .configuration->transport.conservative_phase.pointwise_impermeable_velocity_tolerance_explicitly_requested;
      });
}

// The schedule stages, the canonical words of the FE configuration and run
// state of a request, the live-geometry words and their agreement are in
// FE/LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h.  The driver
// adds the static capillary equilibrium: action bit 11 and its words.
using svmp::FE::level_set::LevelSetMaintenanceScheduleStage;

// The schedule words and their append helpers are in
// FE/LevelSet/LevelSetMaintenanceSchedule.h.
using svmp::FE::level_set::CanonicalLevelSetMaintenanceSchedule;
using svmp::FE::level_set::appendMaintenanceScheduleBool;
using svmp::FE::level_set::appendMaintenanceScheduleEnum;
using svmp::FE::level_set::appendMaintenanceScheduleReal;
using svmp::FE::level_set::appendMaintenanceScheduleSigned;
using svmp::FE::level_set::appendMaintenanceScheduleString;
using svmp::FE::level_set::appendMaintenanceScheduleWord;

using svmp::FE::level_set::CanonicalLevelSetMaintenanceGeometryState;
using svmp::FE::level_set::appendCanonicalLevelSetMaintenanceGeometrySection;
using svmp::FE::level_set::appendCanonicalLevelSetMaintenanceScheduleSection;
using svmp::FE::level_set::appendLevelSetMaintenanceConfigurationScheduleWords;
using svmp::FE::level_set::appendLevelSetMaintenanceScheduleHeader;
using svmp::FE::level_set::appendMaintenanceScheduleGraphMetadata;

// The FE action bits of the request with bit 11, the static capillary
// equilibrium.
std::uint64_t levelSetMaintenanceRequestActionBits(
    const LevelSetMaintenanceRequest& request,
    int completed_step)
{
  std::uint64_t bits =
      svmp::FE::level_set::levelSetMaintenanceRequestActionBits(
          *request.configuration, completed_step);
  bits |= request.configuration->static_capillary_equilibrium_enabled
              ? (1ull << 11u)
              : 0u;
  return bits;
}

CanonicalLevelSetMaintenanceSchedule
canonicalLevelSetMaintenanceRequestSchedule(
    const std::vector<LevelSetMaintenanceRequest>& requests,
    LevelSetMaintenanceScheduleStage stage,
    int completed_step)
{
  CanonicalLevelSetMaintenanceSchedule schedule;
  auto& words = schedule.words;
  words.reserve(32u + 224u * requests.size());
  std::uint64_t aggregate_action_bits = 0u;
  for (const auto& request : requests) {
    aggregate_action_bits |=
        levelSetMaintenanceRequestActionBits(
            request, completed_step);
  }
  appendLevelSetMaintenanceScheduleHeader(
      words, stage, completed_step, requests.size(), aggregate_action_bits);

  for (const auto& request : requests) {
    const auto capillary_options = effectiveStaticCapillaryEquilibriumOptions(request);
    appendMaintenanceScheduleWord(
        words,
        levelSetMaintenanceRequestActionBits(
            request, completed_step));
    schedule.supported =
        appendLevelSetMaintenanceConfigurationScheduleWords(
            words, *request.configuration) &&
        schedule.supported;

    appendMaintenanceScheduleBool(
        words, request.configuration->static_capillary_equilibrium_enabled);
    appendMaintenanceScheduleReal(
        words,
        capillary_options.target_active_measure);
    appendMaintenanceScheduleReal(
        words,
        capillary_options.volume_tolerance);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .projected_gradient_tolerance);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .pressure_representability_max_residual_norm);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .pressure_representability_max_relative_distance);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .physical_equilibrium_max_residual_norm);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .constant_pressure_kkt_max_residual_norm);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .constant_pressure_kkt_max_relative_distance);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .finite_difference_reference_coefficient_scale);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .finite_difference_relative_step);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .minimum_finite_difference_step);
    appendMaintenanceScheduleSigned(
        words,
        capillary_options
            .finite_difference_max_shrinks);
    appendMaintenanceScheduleSigned(
        words,
        capillary_options.max_iterations);
    appendMaintenanceScheduleSigned(
        words,
        capillary_options
            .max_line_search_iterations);
    appendMaintenanceScheduleSigned(
        words,
        capillary_options
            .max_topology_epoch_transitions);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .projected_gradient_inverse_stiffness);
    appendMaintenanceScheduleReal(
        words,
        capillary_options.tangent_trust_radius);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .maximum_coefficient_update_linf);
    appendMaintenanceScheduleReal(
        words,
        capillary_options.line_search_shrink);
    appendMaintenanceScheduleReal(
        words,
        capillary_options.armijo_fraction);
    appendMaintenanceScheduleSigned(
        words,
        capillary_options
            .limited_memory_history_size);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .limited_memory_curvature_tolerance);
    appendMaintenanceScheduleReal(
        words,
        capillary_options
            .minimum_volume_merit_penalty);
    appendMaintenanceScheduleBool(
        words, request.runtime.static_capillary_equilibrium_initialized);

    appendMaintenanceScheduleBool(
        words, request.runtime.conservative_phase_initialized);
    appendMaintenanceScheduleGraphMetadata(
        words, request.runtime.conservative_phase_graph);
  }
  return schedule;
}

// The FE part of the driver's requests: the configuration handle and a copy
// of the FE run state.
std::vector<svmp::FE::level_set::LevelSetMaintenanceRequest>
feLevelSetMaintenanceRequests(
    std::span<const LevelSetMaintenanceRequest> requests)
{
  std::vector<svmp::FE::level_set::LevelSetMaintenanceRequest> fe_requests;
  fe_requests.reserve(requests.size());
  for (const auto& request : requests) {
    fe_requests.push_back(svmp::FE::level_set::LevelSetMaintenanceRequest{
        .configuration = request.configuration,
        .runtime = static_cast<
            const svmp::FE::level_set::LevelSetMaintenanceRuntime&>(
            request.runtime),
    });
  }
  return fe_requests;
}

CanonicalLevelSetMaintenanceGeometryState
canonicalLevelSetMaintenanceGeometryState(
    const application::core::SimulationComponents& sim,
    const std::vector<LevelSetMaintenanceRequest>& requests)
{
  return svmp::FE::level_set::canonicalLevelSetMaintenanceGeometryState(
      sim.fe_system.get(), feLevelSetMaintenanceRequests(requests));
}

void requireCollectiveLevelSetMaintenanceRequestSchedule(
    const std::vector<LevelSetMaintenanceRequest>& requests,
    LevelSetMaintenanceScheduleStage stage,
    int completed_step,
    const svmp::MeshComm& comm)
{
  svmp::FE::level_set::requireCollectiveLevelSetMaintenanceRequestSchedule(
      canonicalLevelSetMaintenanceRequestSchedule(
          requests, stage, completed_step),
      feCollectiveCommunicator(comm));
}

// One advection-velocity extension request of a level-set equation
// (FE/LevelSet/Extension/LevelSetVelocityExtensionRefresh.h).
using LevelSetAdvectionVelocityRequest =
    svmp::FE::level_set::LevelSetVelocityExtensionRequest;

namespace level_set_configuration =
    application::translators::level_set::configuration;

std::vector<std::string> splitFaceNameList(std::string_view raw)
{
  std::vector<std::string> names;
  std::string token;
  const auto append = [&]() {
    const auto value = trim_copy(token);
    if (!value.empty() &&
        std::find(names.begin(), names.end(), value) == names.end()) {
      names.push_back(value);
    }
    token.clear();
  };
  for (const char character : raw) {
    if (character == ';' || character == ',') {
      append();
    } else {
      token.push_back(character);
    }
  }
  append();
  return names;
}

// The refresh report, the cut-topology attempt tracker and the topology
// fingerprints live in FE/LevelSet/LevelSetCutTopology.h.
using svmp::FE::level_set::ActiveCutContextRefreshReport;
using svmp::FE::level_set::ActiveCutTopologySnapshotBinding;
using svmp::FE::level_set::CutTopologyFingerprintMultiset;
using svmp::FE::level_set::TransientCutTopologyAttemptTracker;
using svmp::FE::level_set::activeCutTopologyRequestIdentity;
using svmp::FE::level_set::avalancheCutTopologyFingerprint;
using svmp::FE::level_set::cutContextTopologyKey;
using svmp::FE::level_set::finalizeCutTopologyFingerprintMultiset;
using svmp::FE::level_set::freeSurfaceRuleSemanticTopologyFingerprint;
using svmp::FE::level_set::kCutContextHashOffset;
using svmp::FE::level_set::kCutContextHashPrime;
using svmp::FE::level_set::mixCutContextHash;
using svmp::FE::level_set::transientCutTopologyFingerprintSupportsRequests;

struct WetVolumeDiagnostic {
  std::string level_set_field_name{};
  std::string domain_id{};
  int marker{-1};
  std::uint64_t level_set_snapshot_revision_key{0};
  std::uint64_t source_value_revision{0};
  LevelSetActiveSide active_side{LevelSetActiveSide::Negative};
  double isovalue{0.0};
  svmp::FE::Real wet_volume{0.0};
  svmp::FE::Real reference_wet_volume{0.0};
  svmp::FE::Real physical_wet_volume{0.0};
  std::string wet_volume_frame{"physical"};
  std::size_t volume_rule_count{0};
  std::size_t physical_volume_rule_count{0};
  std::size_t skipped_physical_volume_rule_count{0};
  std::size_t cut_cell_count{0};
  std::size_t full_wet_cell_count{0};
  std::size_t full_dry_cell_count{0};
};

struct ActiveFluidReport {
  std::size_t total_vertices{0};
  std::size_t active_vertices{0};
  std::size_t dry_vertices{0};
};

double globalSumDouble(double local, const svmp::MeshComm& comm);
std::size_t globalSumSize(std::size_t local, const svmp::MeshComm& comm);
std::pair<std::uint64_t, std::uint64_t> globalMinMaxUint64(
    std::uint64_t local,
    const svmp::MeshComm& comm);
bool globalAnyBool(bool local, const svmp::MeshComm& comm);
void requireCollectivePhasePreparation(
    const std::exception_ptr& local_failure,
    const svmp::MeshComm& comm,
    std::string_view phase);

/// The extension request of one level-set equation from the keys of its
/// equation element, as the translator resolves them
/// (levelSetEquationSchema()), or std::nullopt when they name no PDE
/// extension.  The schema rejects any other method and a source velocity
/// field without one, except with prescribed advection data.  There a fluid
/// equation owns the velocity the field names, which needs a method too;
/// without one (a level-set-only run) the prescribed velocity is advected
/// directly.  The wall-face list of the impermeability rows is a C++ option
/// of the keys (empty: the walls with a strong velocity Dirichlet
/// condition).
std::optional<LevelSetAdvectionVelocityRequest> levelSetAdvectionVelocityRequest(
    const Parameters& params,
    const std::vector<ActiveCutVolumeRequest>& active_requests,
    const svmp::FE::options::ResolvedOptions<application::core::LevelSetEquationKeys>&
        resolved)
{
  const auto& keys = resolved.value;
  if (!keys.advection_velocity_extension_method.has_value()) {
    const bool fluid_equation = std::any_of(
        params.equation_parameters.begin(), params.equation_parameters.end(),
        [](const auto* equation) {
          return equation != nullptr && equation->type.defined() &&
                 lower_copy(equation->type.value()) == "fluid";
        });
    if (!keys.source_velocity_field_name.empty() && fluid_equation) {
      throw std::runtime_error(
          "[Level-set equation] Source_velocity_field_name: requires "
          "Advection_velocity_extension_method");
    }
    return std::nullopt;
  }

  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = keys.transport.level_set.field_name;
  if (!keys.source_velocity_field_name.empty()) {
    request.source_velocity_field_name = keys.source_velocity_field_name;
  }
  if (resolved.isExplicit("Velocity_field_name")) {
    request.target_velocity_field_name = keys.transport.velocity.field_name;
  }
  request.operator_tag = keys.transport.operator_tag;
  if (request.operator_tag.empty()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wet-extension operator tag must be non-empty.");
  }
  if (request.target_velocity_field_name == request.source_velocity_field_name) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wet-extension level-set advection requires "
        "Velocity_field_name to be distinct from the physical source velocity field.");
  }

  if (keys.transport.velocity.source !=
      svmp::FE::level_set::LevelSetVelocitySource::PrescribedData) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wet-extension level-set advection requires "
        "<Velocity_source>prescribed_data</Velocity_source> so the transport equation uses "
        "the generated prescribed advection field.");
  }

  request.extension_method =
      std::string(application::core::pdeVelocityExtensionOperatorName(
          *keys.advection_velocity_extension_method));
  // Wet_extension_band_layers and Wet_extension_enforce_wall_impermeability,
  // which no deck, runner or test set, were removed (decision D47): the
  // extension covers every dry vertex and enforces wall impermeability.
  bool explicit_wall_faces = false;
  if (!keys.wet_extension_wall_faces.empty()) {
    request.wall_face_names = splitFaceNameList(keys.wet_extension_wall_faces);
    explicit_wall_faces = true;
    if (request.enforce_wall_impermeability &&
        request.wall_face_names.empty()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Wet-extension wall-face list is empty.");
    }
  }
  if (request.enforce_wall_impermeability) {
    const auto append_wall_faces = [&](std::string_view raw) {
      for (auto name : splitFaceNameList(raw)) {
        if (std::find(request.wall_face_names.begin(),
                      request.wall_face_names.end(),
                      name) == request.wall_face_names.end()) {
          request.wall_face_names.push_back(std::move(name));
        }
      }
    };
    // A wall of the extension is a strong velocity Dirichlet condition:
    // homogeneous, or with a prescribed velocity (time- or space-varying,
    // nonzero, or from a file), which the extension takes from the source
    // velocity on the constrained components.
    const auto incompatibility = [](
        const BoundaryConditionParameters& boundary)
        -> std::optional<std::string> {
      if (!boundary.type.defined()) {
        return std::string{"has no boundary-condition type"};
      }
      const auto boundary_type = normalized_token(boundary.type.value());
      if (boundary_type != "dir" && boundary_type != "dirichlet") {
        return std::string{"is not a velocity Dirichlet condition"};
      }
      if (boundary.weakly_applied.value()) {
        return std::string{"is weakly applied, not a strong constraint"};
      }
      if (!std::isfinite(boundary.value.value())) {
        return std::string{"prescribes a non-finite velocity"};
      }
      return std::nullopt;
    };
    const auto prescribed_velocity = [](
        const BoundaryConditionParameters& boundary) {
      const auto time_dependence =
          normalized_token(boundary.time_dependence.value());
      const auto has_file = [](const auto& path) {
        return path.defined() && !trim_copy(path.value()).empty();
      };
      return (!time_dependence.empty() && time_dependence != "steady") ||
             std::abs(boundary.value.value()) > 1.0e-14 ||
             has_file(boundary.temporal_and_spatial_values_file_path) ||
             has_file(boundary.temporal_values_file_path) ||
             has_file(boundary.spatial_values_file_path) ||
             has_file(boundary.bct_file_path);
    };

    const EquationParameters* velocity_equation = nullptr;
    for (const auto* candidate_equation : params.equation_parameters) {
      if (candidate_equation == nullptr ||
          !candidate_equation->type.defined() ||
          lower_copy(candidate_equation->type.value()) != "fluid") {
        continue;
      }
      if (velocity_equation != nullptr) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wet-extension wall constraint "
            "discovery found multiple fluid equations. The owner of source "
            "velocity field '" + request.source_velocity_field_name +
            "' is ambiguous.");
      }
      velocity_equation = candidate_equation;
    }
    if (velocity_equation == nullptr) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Wet-extension wall constraint "
          "discovery requires exactly one fluid equation owning source "
          "velocity field '" + request.source_velocity_field_name + "'.");
    }

    for (auto* boundary : velocity_equation->boundary_conditions) {
      if (boundary == nullptr) {
        continue;
      }
      if (!explicit_wall_faces && boundary->name.defined() &&
          !incompatibility(*boundary).has_value()) {
          append_wall_faces(boundary->name.value());
      }
      // The plural contact-wall face spellings read here were removed
      // (decision D47); the singular Contact_line_wall_face was never read
      // by this discovery, so no accepted deck changes.
    }

    for (const auto& wall_face_name : request.wall_face_names) {
      const BoundaryConditionParameters* matching_dirichlet = nullptr;
      for (auto* boundary : velocity_equation->boundary_conditions) {
        if (boundary == nullptr || !boundary->name.defined() ||
            trim_copy(boundary->name.value()) != wall_face_name ||
            !boundary->type.defined()) {
          continue;
        }
        const auto boundary_type = normalized_token(boundary->type.value());
        if (boundary_type != "dir" && boundary_type != "dirichlet") {
          continue;
        }
        if (matching_dirichlet != nullptr) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Wet-extension wall face '" +
              wall_face_name +
              "' has multiple velocity Dirichlet records in its owning "
              "fluid equation; its strong component mask is ambiguous.");
        }
        matching_dirichlet = boundary;
      }
      if (matching_dirichlet == nullptr) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wet-extension wall face '" +
            wall_face_name +
            "' has no matching velocity Dirichlet condition. A wall of the "
            "extension requires a strong velocity Dirichlet condition.");
      }
      if (const auto reason = incompatibility(*matching_dirichlet)) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wet-extension wall face '" +
            wall_face_name + "' " + *reason + ".");
      }
      request.wall_constraints.push_back(
          LevelSetAdvectionVelocityRequest::WallConstraint{
              .face_name = wall_face_name,
              .effective_direction =
                  matching_dirichlet->effective_direction.defined()
                      ? matching_dirichlet->effective_direction.value()
                      : std::vector<int>{},
              .prescribed_velocity =
                  prescribed_velocity(*matching_dirichlet)});
    }
  }

  request.isovalue = keys.level_set_isovalue;

  for (std::size_t active_request_index = 0u;
       active_request_index < active_requests.size();
       ++active_request_index) {
    const auto& active_request = active_requests[active_request_index];
    if (active_request.level_set_field_name != request.level_set_field_name) {
      continue;
    }
    request.domain_id = active_request.domain_id;
    request.isovalue = active_request.isovalue;
    request.requested_interface_marker =
        active_request.requested_interface_marker;
    request.active_cut_request_index = active_request_index;
    request.active_side = active_request.active_side;
    break;
  }

  return request;
}

std::vector<LevelSetAdvectionVelocityRequest>
levelSetAdvectionVelocityRequests(const Parameters& params)
{
  std::vector<LevelSetAdvectionVelocityRequest> requests;
  const auto active_requests = activeCutVolumeRequests(params);

  for (auto* eq : params.equation_parameters) {
    if (eq == nullptr || !eq->type.defined()) {
      continue;
    }
    const auto type = normalized_token(eq->type.value());
    if (type != "levelset" && type != "levelsettransport") {
      continue;
    }
    if (auto request = levelSetAdvectionVelocityRequest(
            params, active_requests,
            level_set_configuration::resolveLevelSetEquationKeys(
                level_set_configuration::levelSetEquationInput(*eq)))) {
      requests.push_back(std::move(*request));
    }
  }

  return requests;
}

bool activeSideContains(double phi, const ActiveCutVolumeRequest& request)
{
  return request.active_side == LevelSetActiveSide::Negative
             ? phi <= request.isovalue
             : phi >= request.isovalue;
}

using svmp::FE::level_set::activeSideName;

using svmp::FE::level_set::cutIntegrationSide;

// Moving-quadrature consistency probe (SVMP_CUT_RULE_DUMP=1): emit every
// retained generated volume rule with its physical quadrature points and
// weights so an offline tool can integrate known monomials over the active
// domain and compare against the analytic moving-domain integrals (exact in
// the MMS family). One block per accepted step.
void dumpActiveCutVolumeRulesForProbe(const svmp::FE::systems::FESystem& system,
                                      int step)
{
  const auto* context = system.cutIntegrationContext();
  if (context == nullptr) {
    return;
  }
  context->assertAllLevelSetGeometrySnapshotsCurrent(system.meshAccess());
  const auto& rules = context->volumeRules();
  const auto& metadata = context->metadata();
  svmp::FE::LogRecord dump("ApplicationDriver", "cut rule dump");
  dump.diagnostic("cut_rule_dump")
      .value("step", step)
      .value("n_rules", rules.size())
      .rootOnly();
  for (std::size_t i = 0; i < rules.size() && i < metadata.size(); ++i) {
    std::optional<svmp::FE::geometry::CutQuadratureRule> materialized;
    if (context->volumeRuleIsClassificationOnly(i)) {
      materialized.emplace(context->materializedVolumeRule(i));
    }
    const auto& rule = materialized ? *materialized : rules[i];
    if (rule.kind != svmp::FE::geometry::CutQuadratureKind::Volume) {
      continue;
    }
    const auto& meta = metadata[i];
    const auto cell = meta.cell >= 0 ? meta.cell : meta.parent_entity;
    const auto side_name = [](svmp::FE::geometry::CutIntegrationSide s) {
      return s == svmp::FE::geometry::CutIntegrationSide::Negative   ? "neg"
             : s == svmp::FE::geometry::CutIntegrationSide::Positive ? "pos"
                                                                     : "ifc";
    };
    const char* side = side_name(rule.side);
    auto& rule_line = dump.child("cut_rule", {"step"});
    rule_line.value("idx", i)
        .value("cell", cell)
        .value("side", side)
        .value("mside", side_name(meta.side))
        .value("full", rule.full_cell_equivalent ? 1 : 0)
        .value("measure", rule.measure)
        .value("parent_measure", rule.parent_measure)
        .value("vf", rule.volume_fraction)
        .value("mvf", meta.volume_fraction)
        .value("n_qp", rule.points.size());
    for (const auto& q : rule.points) {
      rule_line.child("cut_rule_point", {"step", "cell", "side"})
          .value("x", q.point[0])
          .value("y", q.point[1])
          .value("z", q.point[2])
          .value("w", q.weight);
    }
  }
  svmp::FE::logRecord(dump);
}

std::string fieldNameToken(std::string value)
{
  value = trim_copy(std::move(value));
  for (auto& c : value) {
    const auto uc = static_cast<unsigned char>(c);
    if (!std::isalnum(uc)) {
      c = '_';
    }
  }
  value.erase(std::unique(value.begin(), value.end(),
                          [](char a, char b) {
                            return a == '_' && b == '_';
                          }),
              value.end());
  while (!value.empty() && value.front() == '_') {
    value.erase(value.begin());
  }
  while (!value.empty() && value.back() == '_') {
    value.pop_back();
  }
  return value.empty() ? std::string{"free_surface"} : value;
}

std::string wetVolumeFractionFieldName(
    const ActiveCutVolumeRequest& request,
    std::size_t request_index)
{
  if (request_index == 0u) {
    return "WetVolumeFraction";
  }
  return "WetVolumeFraction_" + fieldNameToken(request.domain_id);
}

std::string wetVolumeMeasureFieldName(
    const ActiveCutVolumeRequest& request,
    std::size_t request_index)
{
  if (request_index == 0u) {
    return "WetVolumeMeasure";
  }
  return "WetVolumeMeasure_" + fieldNameToken(request.domain_id);
}

std::optional<int> generatedVolumeMarkerForRequest(
    const svmp::FE::assembly::CutIntegrationContext& cut_context,
    const ActiveCutVolumeRequest& request,
    std::size_t request_index)
{
  if (request.requested_interface_marker >= 0) {
    return request.requested_interface_marker;
  }
  const auto& markers = cut_context.generatedVolumeMarkers();
  if (request_index < markers.size()) {
    return markers[request_index];
  }
  return std::nullopt;
}

// Driver spellings of the FE topology collectives (svmp::MeshComm).
CutTopologyFingerprintMultiset collectiveCutTopologyFingerprintMultiset(
    const CutTopologyFingerprintMultiset& local,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::collectiveCutTopologyFingerprintMultiset(
      local, feCollectiveCommunicator(comm));
}

std::uint64_t collectivePartitionIndependentCutTopologyFingerprint(
    std::span<const std::uint64_t> request_identities,
    std::span<const std::uint64_t> local_owned_rule_fingerprints,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::
      collectivePartitionIndependentCutTopologyFingerprint(
          request_identities,
          local_owned_rule_fingerprints,
          feCollectiveCommunicator(comm));
}

std::uint64_t activeCutContextTopologyFingerprint(
    std::span<const ActiveCutTopologySnapshotBinding> bindings,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::activeCutContextTopologyFingerprint(
      bindings, feCollectiveCommunicator(comm));
}

// The generated-state synchronization-point predicates live in
// FE/TimeStepping/GeneratedState.h.
const char* stateSyncPointName(
    svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint point) noexcept
{
  return svmp::FE::timestepping::generatedStateSyncPointName(point);
}

using svmp::FE::timestepping::refreshesFrozenLevelSetExtensionAtStateSync;
using svmp::FE::timestepping::restoresAcceptedTimeStepGeneratedState;
using svmp::FE::timestepping::synchronizeTransientLineSearchTrials;

std::string geometryTangentPolicySummary(
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  std::set<std::string> policies;
  for (const auto& request : requests) {
    policies.insert(svmp::FE::level_set::geometryTangentPolicyName(
        request.geometry_tangent_policy));
  }
  if (policies.empty()) {
    return {};
  }
  std::ostringstream oss;
  bool first = true;
  for (const auto& policy : policies) {
    if (!first) {
      oss << ",";
    }
    first = false;
    oss << policy;
  }
  return oss.str();
}

void applyJacobianCheckGeometryProvenance(
    svmp::FE::timestepping::NewtonOptions& options,
    const std::vector<ActiveCutVolumeRequest>& requests,
    bool refresh_generated_geometry_within_solve,
    bool has_frozen_algebraic_level_set_extension = false,
    bool use_external_state_fixed_point = false)
{
  if (use_external_state_fixed_point && !requests.empty()) {
    options.jacobian_check_geometry_mode =
        svmp::FE::timestepping::JacobianCheckGeometryMode::FixedGeometry;
    const auto policy = geometryTangentPolicySummary(requests);
    options.jacobian_check_geometry_tangent_policy =
        "outer-fixed-point frozen geometry";
    if (!policy.empty()) {
      options.jacobian_check_geometry_tangent_policy += " (" + policy + ")";
    }
  } else if (refresh_generated_geometry_within_solve && !requests.empty()) {
    // A finite-difference perturbation traverses R(u, G(u)) whenever the
    // synchronization callback regenerates any active cut geometry.  This is
    // true for LinearCorner as well as HighOrderImplicit requests; describing
    // the former as fixed geometry hides the same omitted dG/du terms from the
    // Jacobian diagnostic.
    options.jacobian_check_geometry_mode =
        svmp::FE::timestepping::JacobianCheckGeometryMode::RefreshedGeometry;
    options.jacobian_check_geometry_tangent_policy =
        geometryTangentPolicySummary(requests);
  } else if (has_frozen_algebraic_level_set_extension) {
    options.jacobian_check_geometry_mode =
        svmp::FE::timestepping::JacobianCheckGeometryMode::FixedGeometry;
    options.jacobian_check_geometry_tangent_policy =
        "fixed-topology algebraic wet-extension solve";
  }
}

// The generated state of a solve declared without a participant: the
// accepted-step maintenance and a moving domain.
std::vector<svmp::FE::timestepping::DeclaredGeneratedState>
generatedStateWithoutParticipant(
    const svmp::FE::systems::FESystem& system,
    const std::vector<LevelSetMaintenanceRequest>& maintenance)
{
  namespace ts = svmp::FE::timestepping;
  std::vector<svmp::FE::FieldId> maintained_fields;
  for (const auto& request : maintenance) {
    if (!request.configuration) {
      continue;
    }
    const auto field = system.findFieldByName(
        request.configuration->transport.level_set.field_name);
    if (field != svmp::FE::INVALID_FIELD_ID &&
        std::find(maintained_fields.begin(), maintained_fields.end(), field) ==
            maintained_fields.end()) {
      maintained_fields.push_back(field);
    }
  }
  const auto* moving_domain = svmp::FE::systems::findMovingDomain(system);
  std::vector<ts::DeclaredGeneratedState> declarations;
  declarations.push_back(
      {.name = "level_set_maintenance",
       .descriptor = ts::maintenanceGeneratedStateDescriptor(maintained_fields)});
  declarations.push_back(
      {.name = "moving_domain",
       .descriptor = ts::movingDomainGeneratedStateDescriptor(
           moving_domain ? moving_domain->displacement
                         : svmp::FE::INVALID_FIELD_ID)});
  return declarations;
}

// The schedule inputs of a solve: its unknowns, the overrides and the field
// convergence criteria its installs declared.
svmp::FE::timestepping::GeneratedStateScheduleInputs generatedStateScheduleInputs(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::timestepping::GeneratedStateSolve solve,
    svmp::FE::timestepping::GeneratedStatePurpose purpose,
    bool per_step_only,
    const svmp::FE::timestepping::OuterFixedPointOverrides& overrides)
{
  return {.solve = solve,
          .purpose = purpose,
          .block_fields = system.unknownFieldIdsInDofMapOrder(),
          .per_step_only = per_step_only,
          .overrides = overrides,
          .field_criteria = system.fieldConvergenceCriteria()};
}

// The schedule of a solve, compiled before its participants are registered
// from what they will declare: the cut geometry (always registered), the
// extension of the advection velocities (registered when there are requests,
// an FE system and a mesh), the shadows (registered by a transient solve
// that has any), then the state generated without a participant.
// requireDeclaredGeneratedState checks it against the registered
// participants.
svmp::FE::timestepping::GeneratedStatePlan planGeneratedState(
    const application::core::SimulationComponents& sim,
    const svmp::FE::timestepping::GeneratedStateScheduleInputs& inputs,
    const std::vector<ActiveCutVolumeRequest>& cut_requests,
    const std::vector<LevelSetAdvectionVelocityRequest>& extension_requests,
    const std::vector<LevelSetMaintenanceRequest>& maintenance)
{
  namespace ts = svmp::FE::timestepping;
  const auto& system = *sim.fe_system;
  std::vector<ts::DeclaredGeneratedState> declarations;
  std::size_t position = 0;
  declarations.push_back(
      {.name = "level_set_geometry",
       .role = ts::GeneratedStateRole::Geometry,
       .position = position++,
       .descriptor = svmp::FE::level_set::levelSetGeometryDescriptor(
           &system, cut_requests, inputs.purpose)});
  if (!extension_requests.empty() && sim.primary_mesh) {
    declarations.push_back(
        {.name = "level_set_advection_velocity",
         .role = ts::GeneratedStateRole::Extension,
         .position = position++,
         .descriptor = svmp::FE::level_set::levelSetVelocityExtensionDescriptor(
             system, extension_requests, inputs.purpose)});
  }
  if (inputs.solve == ts::GeneratedStateSolve::Transient &&
      !svmp::FE::systems::shadowFields(system).empty()) {
    declarations.push_back(
        {.name = "shadow_fields",
         .role = ts::GeneratedStateRole::Reference,
         .position = position++,
         .descriptor = ts::shadowFieldDescriptor(system, inputs.purpose)});
  }
  for (auto& declaration : generatedStateWithoutParticipant(system, maintenance)) {
    declaration.position = position++;
    declaration.registry_participant = false;
    declarations.push_back(std::move(declaration));
  }
  return ts::compileGeneratedStateSchedule(
      inputs, declarations, ts::residualGeneratedStateReads(system));
}

// Before the first collective of the solve: the registered participants
// declare the schedule @p plan was compiled for, their declarations pass the
// checks (decision D66 item 1), and every rank holds the same plan.  The
// lagged shadows are the generated values some participant must refresh.
void requireDeclaredGeneratedState(
    const svmp::FE::systems::FESystem& system,
    const svmp::FE::timestepping::GeneratedStateRegistry& registry,
    const svmp::FE::timestepping::GeneratedStateScheduleInputs& inputs,
    const std::vector<LevelSetMaintenanceRequest>& maintenance,
    const svmp::FE::timestepping::GeneratedStatePlan& plan)
{
  namespace ts = svmp::FE::timestepping;
  std::vector<ts::GeneratedResource> generated_values;
  for (const auto& shadow : svmp::FE::systems::shadowFields(system)) {
    generated_values.push_back(
        {.kind = ts::ResourceKind::Field, .field = shadow.shadow});
  }
  ts::requireGeneratedStateSchedule(
      system,
      inputs,
      ts::declaredGeneratedState(registry, inputs.purpose,
                                 generatedStateWithoutParticipant(system, maintenance)),
      ts::residualGeneratedStateReads(system),
      generated_values,
      plan);
}

using svmp::FE::level_set::logCutTopologyChange;

std::size_t writeWetVolumeFractionOutput(
    svmp::Mesh& mesh,
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::assembly::CutIntegrationContext* cut_context)
{
  if (requests.empty() || cut_context == nullptr) {
    return 0u;
  }

  std::size_t fields_written = 0u;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    const auto marker = generatedVolumeMarkerForRequest(
        *cut_context, request, i);
    if (!marker.has_value()) {
      continue;
    }

    // Write the field also where this rank has no active-side rule (zero
    // wet fraction) so every partition carries the same field set.
    const auto side = cutIntegrationSide(request.active_side);
    const auto rules =
        cut_context->generatedVolumeRulesForMarkerAndSide(*marker, side);

    const auto field_name = wetVolumeFractionFieldName(request, i);
    const auto measure_field_name = wetVolumeMeasureFieldName(request, i);
    fields_written +=
        application::core::writeWetVolumeFractionField(
            mesh, field_name, rules, measure_field_name);
  }

  return fields_written;
}

std::vector<WetVolumeDiagnostic> collectWetVolumeDiagnostics(
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::assembly::CutIntegrationContext* cut_context,
    const svmp::FE::assembly::IMeshAccess& mesh,
    std::size_t n_cells,
    const svmp::MeshComm& comm)
{
  std::vector<WetVolumeDiagnostic> diagnostics;
  if (requests.empty() || cut_context == nullptr) {
    return diagnostics;
  }

  diagnostics.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    const auto marker = generatedVolumeMarkerForRequest(
        *cut_context, request, i);
    if (!marker.has_value()) {
      continue;
    }

    const auto side = cutIntegrationSide(request.active_side);
    const auto rules =
        cut_context->generatedVolumeRulesForMarkerAndSide(*marker, side);
    // A fully dry partition holds no active-side rule; the diagnostics below
    // reduce over the communicator, so skip only when no rank has one.
    if (!globalAnyBool(!rules.empty(), comm)) {
      continue;
    }

    std::vector<double> wet_fraction(n_cells, 0.0);
    WetVolumeDiagnostic diagnostic;
    diagnostic.level_set_field_name = request.level_set_field_name;
    diagnostic.domain_id = request.domain_id;
    diagnostic.marker = *marker;
    diagnostic.active_side = request.active_side;
    diagnostic.isovalue = request.isovalue;
    if (cut_context->hasLevelSetGeometrySnapshotForMarker(*marker)) {
      diagnostic.level_set_snapshot_revision_key =
          cut_context->levelSetGeometrySnapshotRevisionForMarker(*marker);
      const auto& snapshots = cut_context->levelSetGeometrySnapshots();
      const auto found = std::find_if(
          snapshots.begin(), snapshots.end(), [&](const auto& candidate) {
            return candidate &&
                   candidate->revision().snapshot_revision_key ==
                       diagnostic.level_set_snapshot_revision_key;
          });
      if (found == snapshots.end()) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wet-volume diagnostic could not "
            "resolve its authoritative geometry snapshot revision.");
      }
      diagnostic.source_value_revision =
          (*found)->revision().source_value_revision;
      const auto [minimum_snapshot_revision, maximum_snapshot_revision] =
          globalMinMaxUint64(
              diagnostic.level_set_snapshot_revision_key, comm);
      const auto [minimum_source_revision, maximum_source_revision] =
          globalMinMaxUint64(diagnostic.source_value_revision, comm);
      if (minimum_snapshot_revision != maximum_snapshot_revision ||
          minimum_source_revision != maximum_source_revision) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wet-volume geometry revision "
            "differs across the FE communicator.");
      }
    }
    const auto local_measure_summary =
        application::core::collectCutVolumeMeasures(mesh, rules, cut_context);
    if (local_measure_summary.revisioned_rule_count != 0u &&
        (local_measure_summary.level_set_snapshot_revision_key !=
             diagnostic.level_set_snapshot_revision_key ||
         local_measure_summary.source_value_revision !=
             diagnostic.source_value_revision)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Wet-volume measure does not match "
          "the authoritative geometry snapshot revision.");
    }
    application::core::CutVolumeMeasureSummary measure_summary;
    measure_summary.level_set_snapshot_revision_key =
        diagnostic.level_set_snapshot_revision_key;
    measure_summary.source_value_revision =
        diagnostic.source_value_revision;
    measure_summary.reference_measure = static_cast<svmp::FE::Real>(
        globalSumDouble(
            static_cast<double>(local_measure_summary.reference_measure),
            comm));
    measure_summary.physical_measure = static_cast<svmp::FE::Real>(
        globalSumDouble(
            static_cast<double>(local_measure_summary.physical_measure),
            comm));
    measure_summary.rule_count =
        globalSumSize(local_measure_summary.rule_count, comm);
    measure_summary.revisioned_rule_count =
        globalSumSize(local_measure_summary.revisioned_rule_count, comm);
    measure_summary.physical_rule_count =
        globalSumSize(local_measure_summary.physical_rule_count, comm);
    measure_summary.skipped_physical_rule_count =
        globalSumSize(local_measure_summary.skipped_physical_rule_count, comm);
    diagnostic.reference_wet_volume = measure_summary.reference_measure;
    diagnostic.physical_wet_volume = measure_summary.physical_measure;
    diagnostic.volume_rule_count = measure_summary.rule_count;
    diagnostic.physical_volume_rule_count =
        measure_summary.physical_rule_count;
    diagnostic.skipped_physical_volume_rule_count =
        measure_summary.skipped_physical_rule_count;
    const auto selected_wet_volume =
        application::core::selectWetVolumeForDrift(measure_summary);
    diagnostic.wet_volume = selected_wet_volume.wet_volume;
    diagnostic.wet_volume_frame = selected_wet_volume.frame;
    for (const auto* rule : rules) {
      if (rule != nullptr) {
        const auto cell = rule->provenance.parent_entity;
        if (cell >= 0 && static_cast<std::size_t>(cell) < wet_fraction.size() &&
            mesh.isOwnedCell(cell)) {
          wet_fraction[static_cast<std::size_t>(cell)] = std::clamp(
              wet_fraction[static_cast<std::size_t>(cell)] +
                  static_cast<double>(rule->volume_fraction),
              0.0,
              1.0);
        }
      }
    }
    constexpr double fraction_tol = 1.0e-12;
    for (std::size_t cell = 0; cell < wet_fraction.size(); ++cell) {
      if (!mesh.isOwnedCell(static_cast<svmp::FE::GlobalIndex>(cell))) {
        continue;
      }
      const auto fraction = wet_fraction[cell];
      if (fraction <= fraction_tol) {
        ++diagnostic.full_dry_cell_count;
      } else if (fraction >= 1.0 - fraction_tol) {
        ++diagnostic.full_wet_cell_count;
      } else {
        ++diagnostic.cut_cell_count;
      }
    }
    diagnostic.cut_cell_count =
        globalSumSize(diagnostic.cut_cell_count, comm);
    diagnostic.full_wet_cell_count =
        globalSumSize(diagnostic.full_wet_cell_count, comm);
    diagnostic.full_dry_cell_count =
        globalSumSize(diagnostic.full_dry_cell_count, comm);
    diagnostics.push_back(std::move(diagnostic));
  }

  return diagnostics;
}

void logActiveCutVolumeAvailabilityWarnings(
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::assembly::CutIntegrationContext* cut_context,
    int step,
    double time)
{
  if (requests.empty()) {
    return;
  }
  if (cut_context == nullptr) {
    svmp::FE::logRecord(
        svmp::FE::LogRecord("ApplicationDriver", "active-domain cut context is unavailable", svmp::FE::LogLevel::WARNING)
            .diagnostic("missing_active_cut_context")
            .value("step", step)
            .value("time", time)
            .value("requests", requests.size())
            .rootOnly());
    return;
  }

  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    const auto marker = generatedVolumeMarkerForRequest(
        *cut_context, request, i);
    if (!marker.has_value()) {
      svmp::FE::logRecord(
          svmp::FE::LogRecord("ApplicationDriver", "active-domain cut context has no generated marker", svmp::FE::LogLevel::WARNING)
              .diagnostic("missing_generated_cut_marker")
              .value("step", step)
              .value("time", time)
              .quoted("field", request.level_set_field_name)
              .quoted("domain_id", request.domain_id)
              .value("requested_marker", request.requested_interface_marker)
              .value("generated_marker_count", cut_context->generatedVolumeMarkers().size())
              .rootOnly());
      continue;
    }

    const auto side = cutIntegrationSide(request.active_side);
    const auto rules =
        cut_context->generatedVolumeRulesForMarkerAndSide(*marker, side);
    if (rules.empty()) {
      svmp::FE::logRecord(
          svmp::FE::LogRecord("ApplicationDriver", "active-domain cut context has no retained volume rules", svmp::FE::LogLevel::WARNING)
              .diagnostic("empty_active_cut_volume_rules")
              .value("step", step)
              .value("time", time)
              .value("marker", *marker)
              .quoted("field", request.level_set_field_name)
              .quoted("domain_id", request.domain_id)
              .value("active_side", activeSideName(request.active_side))
              .value("isovalue", request.isovalue)
              .value("pruned_volume_rules", cut_context->generatedPrunedVolumeRuleCount())
              .value("pruned_volume", cut_context->generatedPrunedVolumeMeasure())
              .rootOnly());
    }
  }
}

void logActiveFluidWetFractionDisagreementWarnings(
    const svmp::Mesh& mesh,
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::assembly::CutIntegrationContext* cut_context,
    int step,
    double time)
{
  if (requests.empty() || cut_context == nullptr) {
    return;
  }

  constexpr double fraction_tol = 1.0e-12;
  constexpr double strong_disagreement_threshold = 0.5;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    if (!mesh.has_field(svmp::EntityKind::Vertex,
                        request.level_set_field_name)) {
      continue;
    }
    const auto phi_handle =
        mesh.field_handle(svmp::EntityKind::Vertex,
                          request.level_set_field_name);
    if (mesh.field_type(phi_handle) != svmp::FieldScalarType::Float64 ||
        mesh.field_components(phi_handle) != 1u) {
      continue;
    }
    const auto* phi = static_cast<const double*>(mesh.field_data(phi_handle));
    if (phi == nullptr) {
      continue;
    }

    const auto marker = generatedVolumeMarkerForRequest(
        *cut_context, request, i);
    if (!marker.has_value()) {
      continue;
    }
    const auto side = cutIntegrationSide(request.active_side);
    const auto rules =
        cut_context->generatedVolumeRulesForMarkerAndSide(*marker, side);
    if (rules.empty()) {
      continue;
    }

    std::vector<double> wet_fraction(mesh.n_cells(), 0.0);
    for (const auto* rule : rules) {
      if (rule == nullptr) {
        continue;
      }
      const auto cell = rule->provenance.parent_entity;
      if (cell < 0 ||
          static_cast<std::size_t>(cell) >= wet_fraction.size()) {
        continue;
      }
      auto& fraction = wet_fraction[static_cast<std::size_t>(cell)];
      fraction = std::clamp(
          fraction + static_cast<double>(rule->volume_fraction),
          0.0,
          1.0);
    }

    std::size_t compared_cut_cell_count = 0u;
    std::size_t disagreeing_cut_cell_count = 0u;
    double max_abs_difference = 0.0;
    svmp::FE::MeshIndex max_difference_cell =
        static_cast<svmp::FE::MeshIndex>(-1);
    for (std::size_t c = 0; c < wet_fraction.size(); ++c) {
      const auto cut_fraction = wet_fraction[c];
      if (cut_fraction <= fraction_tol ||
          cut_fraction >= 1.0 - fraction_tol) {
        continue;
      }
      const auto [vertices, vertex_count] =
          mesh.cell_vertices_span(static_cast<svmp::index_t>(c));
      if (vertices == nullptr || vertex_count == 0u) {
        continue;
      }
      std::size_t active_vertex_count = 0u;
      std::size_t valid_vertex_count = 0u;
      for (std::size_t j = 0; j < vertex_count; ++j) {
        const auto vertex = vertices[j];
        if (vertex < 0 ||
            static_cast<std::size_t>(vertex) >= mesh.n_vertices()) {
          continue;
        }
        ++valid_vertex_count;
        if (activeSideContains(phi[static_cast<std::size_t>(vertex)],
                               request)) {
          ++active_vertex_count;
        }
      }
      if (valid_vertex_count == 0u) {
        continue;
      }

      ++compared_cut_cell_count;
      const auto vertex_fraction =
          static_cast<double>(active_vertex_count) /
          static_cast<double>(valid_vertex_count);
      const auto abs_difference =
          std::abs(vertex_fraction - cut_fraction);
      if (abs_difference > max_abs_difference) {
        max_abs_difference = abs_difference;
        max_difference_cell = static_cast<svmp::FE::MeshIndex>(c);
      }
      if (abs_difference >= strong_disagreement_threshold) {
        ++disagreeing_cut_cell_count;
      }
    }

    if (disagreeing_cut_cell_count == 0u) {
      continue;
    }
    svmp::FE::logRecord(
        svmp::FE::LogRecord("ApplicationDriver", "ActiveFluid and WetVolumeFraction disagree", svmp::FE::LogLevel::WARNING)
            .diagnostic("active_fluid_wet_fraction_disagreement")
            .value("step", step)
            .value("time", time)
            .quoted("field", request.level_set_field_name)
            .quoted("domain_id", request.domain_id)
            .value("marker", *marker)
            .value("active_side", activeSideName(request.active_side))
            .value("isovalue", request.isovalue)
            .value("compared_cut_cell_count", compared_cut_cell_count)
            .value("disagreeing_cut_cell_count", disagreeing_cut_cell_count)
            .value("threshold", strong_disagreement_threshold)
            .value("max_abs_difference", max_abs_difference)
            .value("max_difference_cell", max_difference_cell)
            .rootOnly());
  }
}

void logWetVolumeDiagnostics(
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::assembly::CutIntegrationContext* cut_context,
    const svmp::FE::assembly::IMeshAccess& mesh,
    std::size_t n_cells,
    const svmp::MeshComm& comm,
    int step,
    double time,
    std::map<std::string, svmp::FE::Real>& initial_wet_volume_by_key)
{
  if (cut_context != nullptr) {
    cut_context->assertAllLevelSetGeometrySnapshotsCurrent(mesh);
  }
  logActiveCutVolumeAvailabilityWarnings(requests, cut_context, step, time);
  const auto diagnostics =
      collectWetVolumeDiagnostics(
          requests, cut_context, mesh, n_cells, comm);
  namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;
  const double drift_warning_threshold = parseDoubleEnv(
      free_surface::wetVolumeDriftWarningControl, 1.0e-3, free_surface::environmentRegistry());
  for (const auto& diagnostic : diagnostics) {
    const std::string key = diagnostic.level_set_field_name + "|" +
                            diagnostic.domain_id + "|" +
                            std::to_string(diagnostic.marker);
    const auto drift = application::core::computeWetVolumeDrift(
        key, diagnostic.wet_volume, initial_wet_volume_by_key);
    svmp::FE::logRecord(
        svmp::FE::LogRecord("ApplicationDriver", "wet volume")
            .diagnostic("wet_volume")
            .value("step", step)
            .value("time", time)
            .quoted("field", diagnostic.level_set_field_name)
            .quoted("domain_id", diagnostic.domain_id)
            .value("marker", diagnostic.marker)
            .value("free_surface_snapshot_revision_key", diagnostic.level_set_snapshot_revision_key)
            .value("source_value_revision", diagnostic.source_value_revision)
            .value("active_side", activeSideName(diagnostic.active_side))
            .value("isovalue", diagnostic.isovalue)
            .value("wet_volume", diagnostic.wet_volume)
            .value("wet_volume_frame", diagnostic.wet_volume_frame)
            .value("reference_wet_volume", diagnostic.reference_wet_volume)
            .value("physical_wet_volume", diagnostic.physical_wet_volume)
            .value("initial_wet_volume", drift.initial_wet_volume)
            .value("wet_volume_drift", drift.wet_volume_drift)
            .value("relative_wet_volume_drift", drift.relative_wet_volume_drift)
            .value("volume_rule_count", diagnostic.volume_rule_count)
            .value("physical_volume_rule_count", diagnostic.physical_volume_rule_count)
            .value("skipped_physical_volume_rule_count", diagnostic.skipped_physical_volume_rule_count)
            .value("cut_cell_count", diagnostic.cut_cell_count)
            .value("full_wet_cell_count", diagnostic.full_wet_cell_count)
            .value("full_dry_cell_count", diagnostic.full_dry_cell_count)
            .rootOnly());
    if (drift_warning_threshold > 0.0 &&
        std::abs(static_cast<double>(drift.relative_wet_volume_drift)) >
            drift_warning_threshold) {
      svmp::FE::logRecord(
          svmp::FE::LogRecord("ApplicationDriver", "wet-volume drift exceeds the diagnostic threshold", svmp::FE::LogLevel::WARNING)
              .diagnostic("nonconservative_level_set_volume_drift")
              .value("step", step)
              .value("time", time)
              .quoted("field", diagnostic.level_set_field_name)
              .quoted("domain_id", diagnostic.domain_id)
              .value("marker", diagnostic.marker)
              .value("active_side", activeSideName(diagnostic.active_side))
              .value("relative_wet_volume_drift", drift.relative_wet_volume_drift)
              .value("threshold", drift_warning_threshold)
              .rootOnly());
    }
  }
}

ActiveFluidReport writeActiveFluidVisualizationOutput(
    svmp::Mesh& mesh,
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  constexpr const char* kActiveFluidVisualizationField = "ActiveFluid";
  ActiveFluidReport report{};
  report.total_vertices = mesh.n_vertices();
  if (requests.empty()) {
    return report;
  }

  // The current OOP free-surface path supports one active-domain level set for
  // the Navier-Stokes volume. If more are present, use the first one for the
  // visualization indicator instead of inventing ambiguous multi-interface
  // semantics here.
  const auto& request = requests.front();
  if (!mesh.has_field(svmp::EntityKind::Vertex, request.level_set_field_name)) {
    return report;
  }
  const auto phi_handle =
      mesh.field_handle(svmp::EntityKind::Vertex, request.level_set_field_name);
  if (mesh.field_type(phi_handle) != svmp::FieldScalarType::Float64 ||
      mesh.field_components(phi_handle) != 1u) {
    return report;
  }
  const auto* phi = static_cast<const double*>(mesh.field_data(phi_handle));
  if (phi == nullptr) {
    return report;
  }

  svmp::FieldHandle active_handle;
  if (mesh.has_field(svmp::EntityKind::Vertex, kActiveFluidVisualizationField)) {
    active_handle = mesh.field_handle(svmp::EntityKind::Vertex,
                                      kActiveFluidVisualizationField);
    if (mesh.field_type(active_handle) != svmp::FieldScalarType::Float64 ||
        mesh.field_components(active_handle) != 1u) {
      mesh.remove_field(active_handle);
      active_handle = mesh.attach_field(svmp::EntityKind::Vertex,
                                        kActiveFluidVisualizationField,
                                        svmp::FieldScalarType::Float64,
                                        1u);
    }
  } else {
    active_handle = mesh.attach_field(svmp::EntityKind::Vertex,
                                      kActiveFluidVisualizationField,
                                      svmp::FieldScalarType::Float64,
                                      1u);
  }
  auto* active = static_cast<double*>(mesh.field_data(active_handle));
  if (active == nullptr) {
    return report;
  }

  for (std::size_t v = 0; v < mesh.n_vertices(); ++v) {
    const bool is_active = activeSideContains(phi[v], request);
    active[v] = is_active ? 1.0 : 0.0;
    report.dry_vertices += is_active ? 0u : 1u;
    report.active_vertices += is_active ? 1u : 0u;
  }

  return report;
}

void logLevelSetMaintenanceCoverageDiagnostics(
    const std::vector<ActiveCutVolumeRequest>& active_requests,
    const std::vector<LevelSetMaintenanceRequest>& maintenance_requests)
{
  if (active_requests.empty()) {
    return;
  }

  std::set<std::string> transport_maintained_fields;
  for (const auto& request : maintenance_requests) {
    if (request.configuration->transport.kinematic_reconciliation.enabled ||
        request.configuration->transport.sign_definite_patch_bounds.enabled ||
        request.configuration->transport.interface_preserving_redistancing.enabled) {
      transport_maintained_fields.insert(request.configuration->transport.level_set.field_name);
    }
    // Map entry S9.138 (tests/cases/fluid/free_surface_log_record_map.json).
    const auto& transport = request.configuration->transport;
    svmp::FE::LogRecord configuration(
        "LevelSetMaintenancePipeline", "maintenance configuration");
    configuration.diagnostic("level_set_maintenance_configuration")
        .rootOnly()
        .quoted("field", transport.level_set.field_name)
        .text("kinematic_reconciliation",
              transport.kinematic_reconciliation.enabled ? "enabled" : "disabled")
        .text("sign_definite_patch_bounds",
              transport.sign_definite_patch_bounds.enabled ? "enabled" : "disabled");
    if (transport.interface_preserving_redistancing.enabled) {
      configuration.text("interface_preserving_redistancing", "enabled");
    }
    configuration.text(
        "conservation_diagnostic",
        svmp::FE::level_set::levelSetConservationDiagnosticName(
            svmp::FE::level_set::levelSetConservationDiagnostic(
                transport.transport_form)));
    svmp::FE::logRecord(configuration);
  }

  std::set<std::string> warned_fields;
  for (const auto& request : active_requests) {
    if (transport_maintained_fields.find(request.level_set_field_name) !=
        transport_maintained_fields.end()) {
      continue;
    }
    if (!warned_fields.insert(request.level_set_field_name).second) {
      continue;
    }
    // Map entry S9.182: a warning, so stderr.
    svmp::FE::logRecord(
        svmp::FE::LogRecord(
            "ApplicationDriver",
            "unfitted free-surface level set has no accepted-state maintenance",
            svmp::FE::LogLevel::WARNING)
            .diagnostic("plain_level_set_advection_not_conservative")
            .rootOnly()
            .quoted("field", request.level_set_field_name)
            .quoted("domain_id", request.domain_id)
            .text("active_side", activeSideName(request.active_side)));
  }
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    svmp::FE::backends::GenericVector& solution)
{
  std::vector<svmp::FE::Real> values(static_cast<std::size_t>(solution.size()), 0.0);
  auto view = solution.createAssemblyView();
  if (!view) {
    const auto span = solution.localSpan();
    if (span.size() != values.size()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Could not gather FE-ordered solution values.");
    }
    std::copy(span.begin(), span.end(), values.begin());
    return values;
  }

  constexpr svmp::FE::GlobalIndex chunk_size = 4096;
  std::vector<svmp::FE::GlobalIndex> dofs;
  std::vector<svmp::FE::Real> chunk_values;
  dofs.reserve(static_cast<std::size_t>(std::min(solution.size(), chunk_size)));
  chunk_values.reserve(dofs.capacity());
  for (svmp::FE::GlobalIndex offset = 0; offset < solution.size();
       offset += chunk_size) {
    const auto chunk =
        std::min<svmp::FE::GlobalIndex>(chunk_size, solution.size() - offset);
    dofs.resize(static_cast<std::size_t>(chunk));
    chunk_values.resize(static_cast<std::size_t>(chunk));
    for (svmp::FE::GlobalIndex i = 0; i < chunk; ++i) {
      dofs[static_cast<std::size_t>(i)] = offset + i;
    }
    view->getVectorEntries(
        std::span<const svmp::FE::GlobalIndex>(dofs.data(), dofs.size()),
        std::span<svmp::FE::Real>(chunk_values.data(), chunk_values.size()));
    std::copy(chunk_values.begin(), chunk_values.end(),
              values.begin() + static_cast<std::ptrdiff_t>(offset));
  }
  return values;
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    const svmp::FE::systems::SystemStateView& state)
{
  if (state.u_vector != nullptr) {
    auto* solution =
        const_cast<svmp::FE::backends::GenericVector*>(state.u_vector);
    return gatherFeOrderedSolution(*solution);
  }
  if (!state.u.empty()) {
    return std::vector<svmp::FE::Real>(state.u.begin(), state.u.end());
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] Could not gather FE-ordered state values.");
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    svmp::FE::backends::GenericVector& solution,
    const svmp::MeshComm& comm);

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    const svmp::FE::systems::SystemStateView& state,
    const svmp::MeshComm& comm);

double globalMaxDouble(double local, const svmp::MeshComm& comm);
std::size_t globalSumSize(std::size_t local, const svmp::MeshComm& comm);

void scatterFeOrderedSolution(
    svmp::FE::backends::GenericVector& solution,
    std::span<const svmp::FE::Real> values)
{
  svmp::FE::systems::scatterFeOrderedSolution(solution, values);
}

double globalMaxAbsDifference(std::span<const svmp::FE::Real> left,
                              std::span<const svmp::FE::Real> right,
                              const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveMaxAbsDifference(
      left, right, feCollectiveCommunicator(comm));
}

double globalSumDouble(double local, const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveSumDouble(
      local, feCollectiveCommunicator(comm));
}

double globalMinDouble(double local, const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveMinDouble(
      local, feCollectiveCommunicator(comm));
}

double globalMaxDouble(double local, const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveMaxDouble(
      local, feCollectiveCommunicator(comm));
}

std::pair<std::uint64_t, std::uint64_t> globalMinMaxUint64(
    std::uint64_t local,
    const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveMinMaxUint64(
      local, feCollectiveCommunicator(comm));
}

std::pair<int, int> globalMinMaxInt(int local,
                                    const svmp::MeshComm& comm)
{
#ifdef MESH_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized && comm.size() > 1) {
    int minimum = 0;
    int maximum = 0;
    MPI_Allreduce(&local, &minimum, 1, MPI_INT, MPI_MIN, comm.native());
    MPI_Allreduce(&local, &maximum, 1, MPI_INT, MPI_MAX, comm.native());
    return {minimum, maximum};
  }
#else
  (void)comm;
#endif

  return {local, local};
}

using svmp::FE::level_set::requireActiveCutRequestConsensus;

std::size_t globalSumSize(std::size_t local, const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveSumSize(
      local, feCollectiveCommunicator(comm));
}

bool globalAnyBool(bool local, const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveAnyTrue(
      local, feCollectiveCommunicator(comm));
}

void requireCollectivePhasePreparation(
    const std::exception_ptr& local_failure,
    const svmp::MeshComm& comm,
    std::string_view phase)
{
  svmp::FE::systems::requireCollectivePhasePreparation(
      local_failure, feCollectiveCommunicator(comm), phase);
}

// The accepted contact stages are FE services: the operator-stage capture
// (FE/TimeStepping/OperatorStageCapture.h), the contact-line stage
// observables (FE/Interfaces/ContactLineStageObservables.h), the accepted
// wall-contact cells (FE/LevelSet/Maintenance/LevelSetWallAwareMaintenance.h)
// and the step participant (FE/LevelSet/LevelSetContactStageParticipant.h).
using svmp::Physics::formulations::navier_stokes::free_surface::firstOrderGeneralizedAlphaContactProvenanceValid;
using svmp::Physics::formulations::navier_stokes::free_surface::contactStageRealValuesMatch;
using svmp::Physics::formulations::navier_stokes::free_surface::DynamicContactOperatorStageFieldSlice;
using svmp::Physics::formulations::navier_stokes::free_surface::DynamicContactOperatorStageState;
using svmp::Physics::formulations::navier_stokes::free_surface::DynamicContactFirstOrderGeneralizedAlphaObservation;
using svmp::Physics::formulations::navier_stokes::free_surface::dynamicContactStageMeshRevisionMatches;
using svmp::Physics::formulations::navier_stokes::free_surface::dynamicContactWallBoundaryFingerprint;
using svmp::Physics::formulations::navier_stokes::free_surface::dynamicContactStageProvenanceMatches;
using svmp::Physics::formulations::navier_stokes::free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation;
using svmp::Physics::formulations::navier_stokes::free_surface::captureDynamicContactOperatorStageState;
using svmp::Physics::formulations::navier_stokes::free_surface::overlayDynamicContactOperatorStageState;
using svmp::Physics::formulations::navier_stokes::free_surface::requireDynamicContactOperatorStageObservationConsensus;
using svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactStageTemporalCoordinates;
using svmp::Physics::formulations::navier_stokes::free_surface::resolveFreeSurfaceContactStageTemporalCoordinates;
using svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageRevision;
using svmp::Physics::formulations::navier_stokes::free_surface::evaluateAcceptedFreeSurfaceContactStages;
using svmp::FE::level_set::makeAcceptedSnapshotWallConstraint;
using svmp::FE::level_set::canonicalizeAcceptedWallConstraints;
using svmp::Physics::formulations::navier_stokes::free_surface::captureAcceptedContactStageWallConstraints;
using svmp::Physics::formulations::navier_stokes::free_surface::bindAcceptedFreeSurfaceContactStagesToEndpointRevision;
using svmp::Physics::formulations::navier_stokes::free_surface::assertAcceptedFreeSurfaceContactStageEndpointUnchanged;

std::shared_ptr<svmp::FE::geometry::GeometryMapping>
createCellGeometryMapping(
    const svmp::FE::assembly::IMeshAccess& mesh,
    svmp::FE::GlobalIndex cell);

std::uint64_t collectiveLevelSetMaintenanceAlgebraicRevision(
    std::span<const svmp::FE::Real> state,
    const svmp::MeshComm& comm);

// The accepted discrete functionals are Navier-Stokes free-surface physics
// (FE/LevelSet/AcceptedFunctionalRecorder.h).
using svmp::Physics::formulations::navier_stokes::free_surface::acceptedFunctionalDeclarationContentKey;
using svmp::Physics::formulations::navier_stokes::free_surface::currentAcceptedFunctionalLayouts;
using svmp::Physics::formulations::navier_stokes::free_surface::evaluateDeclaredAcceptedFunctionals;
using svmp::Physics::formulations::navier_stokes::free_surface::evaluateDeclaredFreeSurfaceFunctionals;
using svmp::Physics::formulations::navier_stokes::free_surface::collectiveFieldRevision;
using svmp::Physics::formulations::navier_stokes::free_surface::levelSetMaintenanceFunctionalValues;
using svmp::Physics::formulations::navier_stokes::free_surface::AcceptedFunctionalCoverage;
using svmp::Physics::formulations::navier_stokes::free_surface::requireCommunicatorConsistentAcceptedFunctionalCoverage;
using svmp::Physics::formulations::navier_stokes::free_surface::recordAcceptedFunctionals;

// The accepted-stage diagnostics of the two-fluid interface are an FE
// service (FE/LevelSet/TwoFluidAcceptedStage.h);
// buildCurrentTwoFluidMomentumReconciliations of the driver's maintenance
// requests follows ConservativePhaseRequestViews below.
using svmp::Physics::formulations::navier_stokes::two_fluid::evaluateCurrentTwoFluidStageDiagnostics;
using svmp::Physics::formulations::navier_stokes::two_fluid::TwoFluidMomentumReconciliationBatch;
using svmp::Physics::formulations::navier_stokes::two_fluid::makeTwoFluidAcceptedStageSolveTelemetry;

// The algebraic state revision is in
// FE/LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h.
using svmp::FE::level_set::levelSetMaintenanceAlgebraicRevision;

std::uint64_t collectiveLevelSetMaintenanceAlgebraicRevision(
    std::span<const svmp::FE::Real> state,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::collectiveLevelSetMaintenanceAlgebraicRevision(
      state, feCollectiveCommunicator(comm));
}

std::uint64_t avalancheMeshBoundaryStateWord(
    std::uint64_t value) noexcept
{
  value ^= value >> 30u;
  value *= 0xbf58476d1ce4e5b9ull;
  value ^= value >> 27u;
  value *= 0x94d049bb133111ebull;
  value ^= value >> 31u;
  return value;
}

std::uint64_t meshBoundaryExpectedOwnedIndexSum(
    std::uint64_t size) noexcept
{
  return size % 2u == 0u
      ? (size / 2u) * (size - (size == 0u ? 0u : 1u))
      : size * ((size - 1u) / 2u);
}

std::uint64_t meshBoundaryExpectedOwnedIndexXor(
    std::uint64_t size) noexcept
{
  if (size == 0u) {
    return 0u;
  }
  const auto last = size - 1u;
  switch (last & 3u) {
    case 0u:
      return last;
    case 1u:
      return 1u;
    case 2u:
      return last + 1u;
    default:
      return 0u;
  }
}

std::uint64_t collectiveMeshBoundaryStateFingerprint(
    const svmp::FE::backends::GenericVector& state,
    const svmp::MeshComm& comm)
{
  static_assert(
      sizeof(svmp::FE::Real) == sizeof(std::uint64_t),
      "Mesh-boundary state history requires a 64-bit FE scalar.");

  std::array<std::uint64_t, 5> local_sums{{0u, 0u, 0u, 0u, 0u}};
  std::array<std::uint64_t, 4> local_xors{{0u, 0u, 0u, 0u}};
  std::vector<svmp::FE::GlobalIndex> owned_dofs;
  std::exception_ptr local_fingerprint_failure;
  try {
    if (state.size() < 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Mesh-boundary algebraic state has a negative global size.");
    }
    owned_dofs = state.ownedGlobalRows();
    if (!std::is_sorted(owned_dofs.begin(), owned_dofs.end()) ||
        std::adjacent_find(owned_dofs.begin(), owned_dofs.end()) !=
            owned_dofs.end()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Mesh-boundary algebraic-state backend ownership is not strictly sorted and unique.");
    }

    // Backend read views may refresh internal caches but do not alter the
    // represented algebraic values. Keep that logical mutation contained so
    // candidate-stage snapshots remain const to every caller.
    auto view = const_cast<svmp::FE::backends::GenericVector&>(state)
                    .createAssemblyView();
    if (!view) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Mesh-boundary algebraic state has no readable assembly view.");
    }

    constexpr std::size_t chunk_capacity = 4096u;
    std::array<svmp::FE::Real, chunk_capacity> values{};
    for (std::size_t offset = 0u; offset < owned_dofs.size();
         offset += chunk_capacity) {
      const auto count =
          std::min(chunk_capacity, owned_dofs.size() - offset);
      const auto dofs = std::span<const svmp::FE::GlobalIndex>(
          owned_dofs.data() + static_cast<std::ptrdiff_t>(offset), count);
      const auto chunk =
          std::span<svmp::FE::Real>(values.data(), count);
      for (const auto dof : dofs) {
        if (dof < 0 || dof >= state.size()) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Mesh-boundary algebraic-state ownership contains an out-of-range row.");
        }
      }
      view->getVectorEntries(dofs, chunk);
      for (std::size_t i = 0u; i < count; ++i) {
        const auto dof = static_cast<std::uint64_t>(dofs[i]);
        const auto bits = std::bit_cast<std::uint64_t>(chunk[i]);
        const auto first = avalancheMeshBoundaryStateWord(
            bits ^ avalancheMeshBoundaryStateWord(
                       dof ^ 0x243f6a8885a308d3ull));
        const auto second = avalancheMeshBoundaryStateWord(
            std::rotl(bits, 23) ^
            avalancheMeshBoundaryStateWord(
                dof ^ 0x13198a2e03707344ull));
        const auto third = avalancheMeshBoundaryStateWord(
            first + std::rotl(second, 31) +
            0xa4093822299f31d0ull);
        ++local_sums[0];
        local_sums[1] += dof;
        local_sums[2] += first;
        local_sums[3] += second;
        local_sums[4] += third;
        local_xors[0] ^= dof;
        local_xors[1] ^= first;
        local_xors[2] ^= second;
        local_xors[3] ^= third;
      }
    }
  } catch (...) {
    local_fingerprint_failure = std::current_exception();
  }

  if (globalAnyBool(local_fingerprint_failure != nullptr, comm)) {
    if (local_fingerprint_failure != nullptr) {
      std::rethrow_exception(local_fingerprint_failure);
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Another active FE communicator rank could not fingerprint its backend-owned mesh-boundary algebraic-state rows.");
  }

  const auto global_size = static_cast<std::uint64_t>(state.size());
  const auto [minimum_global_size, maximum_global_size] =
      globalMinMaxUint64(global_size, comm);
  if (minimum_global_size != maximum_global_size) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Mesh-boundary algebraic-state size differs across the active FE communicator.");
  }

  constexpr std::size_t occupancy_capacity = 65536u;
  std::vector<std::uint32_t> local_occupancy;
  std::vector<std::uint32_t> global_occupancy;
  std::exception_ptr local_occupancy_failure;
  try {
    const auto capacity = static_cast<std::size_t>(
        std::min<std::uint64_t>(global_size, occupancy_capacity));
    local_occupancy.resize(capacity, 0u);
    global_occupancy.resize(capacity, 0u);
  } catch (...) {
    local_occupancy_failure = std::current_exception();
  }
  if (globalAnyBool(local_occupancy_failure != nullptr, comm)) {
    if (local_occupancy_failure != nullptr) {
      std::rethrow_exception(local_occupancy_failure);
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Another active FE communicator rank could not allocate bounded ownership-validation storage.");
  }

  std::size_t owned_cursor = 0u;
  for (std::uint64_t chunk_begin = 0u; chunk_begin < global_size;
       chunk_begin += occupancy_capacity) {
    const auto chunk_size = static_cast<std::size_t>(
        std::min<std::uint64_t>(
            occupancy_capacity, global_size - chunk_begin));
    std::fill_n(local_occupancy.begin(), chunk_size, 0u);
    const auto chunk_end = chunk_begin + chunk_size;
    while (owned_cursor < owned_dofs.size() &&
           static_cast<std::uint64_t>(owned_dofs[owned_cursor]) <
               chunk_end) {
      const auto row =
          static_cast<std::uint64_t>(owned_dofs[owned_cursor]);
      local_occupancy[static_cast<std::size_t>(row - chunk_begin)] = 1u;
      ++owned_cursor;
    }
    std::copy_n(
        local_occupancy.begin(), chunk_size, global_occupancy.begin());
#ifdef MESH_HAS_MPI
    if (comm.is_parallel()) {
#ifdef MPI_UINT32_T
      const MPI_Datatype occupancy_type = MPI_UINT32_T;
#else
      const MPI_Datatype occupancy_type = MPI_UNSIGNED;
#endif
      MPI_Allreduce(
          local_occupancy.data(),
          global_occupancy.data(),
          static_cast<int>(chunk_size),
          occupancy_type,
          MPI_SUM,
          comm.native());
    }
#else
    if (comm.is_parallel()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Distributed mesh-boundary algebraic-state ownership validation requires MPI.");
    }
#endif
    if (std::any_of(
            global_occupancy.begin(),
            global_occupancy.begin() +
                static_cast<std::ptrdiff_t>(chunk_size),
            [](std::uint32_t count) { return count != 1u; })) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Mesh-boundary algebraic-state backend ownership does not cover every global row exactly once.");
    }
  }
  const bool local_cursor_incomplete = owned_cursor != owned_dofs.size();
  if (globalAnyBool(local_cursor_incomplete, comm)) {
    if (local_cursor_incomplete) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Mesh-boundary algebraic-state ownership validation did not consume every local row.");
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Another active FE communicator rank did not consume every backend-owned row.");
  }

  auto global_sums = local_sums;
  auto global_xors = local_xors;
#ifdef MESH_HAS_MPI
  if (comm.is_parallel()) {
#ifdef MPI_UINT64_T
    const MPI_Datatype revision_type = MPI_UINT64_T;
#else
    const MPI_Datatype revision_type = MPI_UNSIGNED_LONG_LONG;
#endif
    MPI_Allreduce(
        local_sums.data(),
        global_sums.data(),
        static_cast<int>(local_sums.size()),
        revision_type,
        MPI_SUM,
        comm.native());
    MPI_Allreduce(
        local_xors.data(),
        global_xors.data(),
        static_cast<int>(local_xors.size()),
        revision_type,
        MPI_BXOR,
        comm.native());
  }
#else
  if (comm.is_parallel()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Distributed mesh-boundary algebraic-state fingerprinting requires MPI.");
  }
#endif

  if (global_sums[0] != global_size ||
      global_sums[1] != meshBoundaryExpectedOwnedIndexSum(global_size) ||
      global_xors[0] != meshBoundaryExpectedOwnedIndexXor(global_size)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Mesh-boundary algebraic-state ownership fingerprint is inconsistent with the certified global row range.");
  }

  std::uint64_t revision = kCutContextHashOffset;
  mixCutContextHash(revision, global_size);
  for (const auto word : global_sums) {
    mixCutContextHash(revision, word);
  }
  for (const auto word : global_xors) {
    mixCutContextHash(revision, word);
  }
  return revision == 0u ? 1u : revision;
}

void recordAcceptedMeshBoundaryProvenanceAtEndpoint(
    application::core::SimulationComponents& sim,
    std::uint64_t accepted_step,
    svmp::FE::Real accepted_time,
    svmp::FE::Real dt)
{
  auto& system = *sim.fe_system;
  const auto comm = activeFESystemCommunicator(system);
  const auto normal_declarations =
      system.meshNormalBoundaryConstraints();
  const auto tangential_declarations =
      system.meshTangentialBoundaryPolicies();
  const auto [minimum_normal_count, maximum_normal_count] =
      globalMinMaxUint64(
          static_cast<std::uint64_t>(normal_declarations.size()),
          comm);
  const auto [minimum_tangential_count, maximum_tangential_count] =
      globalMinMaxUint64(
          static_cast<std::uint64_t>(tangential_declarations.size()),
          comm);
  if (minimum_normal_count != maximum_normal_count ||
      minimum_tangential_count != maximum_tangential_count) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Mesh normal or tangential boundary "
        "history declaration count differs across the active FE "
        "communicator.");
  }
  if (maximum_normal_count == 0u &&
      maximum_tangential_count == 0u) {
    return;
  }

  const auto state_fingerprint =
      collectiveMeshBoundaryStateFingerprint(
          sim.time_history->u(), comm);
  system.recordAcceptedMeshBoundaryProvenance(
      accepted_step,
      accepted_time,
      dt,
      state_fingerprint);
}

void reimposeAcceptedMasterBearingState(
    svmp::FE::timestepping::TimeHistory& history,
    const svmp::FE::systems::FESystem& system)
{
  // TimeLoop repeats this operation after on_step_accepted returns. Apply it
  // here as soon as accepted maintenance has refreshed the constraint set so
  // mesh-boundary provenance and all later endpoint artifacts observe the
  // same constraint-consistent values. The repeated operation is idempotent.
  if (parseBoolValue(svmp::FE::environment::value("SVMP_NO_MPC_STATE_DISTRIBUTE"), false)) {
    return;
  }
  const auto& constraints = system.constraints();
  // Constraint lines are rank-local (a partition that does not touch the
  // interface holds no master-bearing line), while updateGhosts() below is
  // collective: decide on every rank of the FE communicator together.
  if (!globalAnyBool(!constraints.empty() &&
                         constraints.hasMasterBearingLines(),
                     activeFESystemCommunicator(system))) {
    return;
  }
  history.updateGhosts();
  constraints.distributeMasterBearing(history.u());
  constraints.distributeMasterBearing(history.uPrev());
  if (history.hasUDotState()) {
    constraints.distributeMasterBearingHomogeneous(history.uDot());
  }
  if (history.hasUDDotState()) {
    constraints.distributeMasterBearingHomogeneous(history.uDDot());
  }
}

using svmp::Physics::formulations::navier_stokes::free_surface::recordInitialAcceptedFunctionalBaseline;

// The accepted-step maintenance pipeline is in
// FE/LevelSet/Maintenance/LevelSetMaintenancePipeline.h.  The driver passes
// the FE part of its requests (the configuration handle and a copy of the FE
// run state) and copies the run state back.
using svmp::FE::level_set::LevelSetMaintenanceStageObserver;

svmp::FE::level_set::LevelSetMaintenanceHost levelSetMaintenanceHost(
    const application::core::SimulationComponents& sim)
{
  svmp::FE::level_set::LevelSetMaintenanceHost host;
  host.fe_system = sim.fe_system.get();
  return host;
}

// The accepted wall-contact cells of one maintained level-set field (the
// conservative-phase reconciliation leaves them unchanged), and the accepted
// dynamic contact stage they were taken from, if any.
struct LevelSetWallAwareMaintenanceContext {
  std::vector<svmp::FE::level_set::LevelSetWallContactConstraint>
      local_constraints{};
  svmp::FE::Real stage_time{0.0};
  svmp::FE::Real stage_alpha_f{1.0};
  std::optional<svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceFirstOrderGeneralizedAlphaProvenance>
      first_order_generalized_alpha{};
  std::uint64_t previous_state_revision{0u};
  std::uint64_t endpoint_state_revision{0u};
  std::uint64_t stage_state_revision{0u};
};

LevelSetWallAwareMaintenanceContext
resolveLevelSetWallAwareMaintenanceContext(
    application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    svmp::FE::FieldId level_set_field,
    svmp::FE::Real endpoint_time,
    std::span<const svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceAcceptedContactStageState>
        accepted_contact_stages,
    std::span<const svmp::FE::level_set::LevelSetWallContactConstraint>
        accepted_contact_stage_constraints)
{
  LevelSetWallAwareMaintenanceContext resolved;
  const auto declarations =
      svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations();
  const auto comm = activeFESystemCommunicator(*sim.fe_system);
  std::uint64_t declaration_signature = 1469598103934665603ull;
  const auto mix_declaration_value = [&declaration_signature](
                                         std::uint64_t value) {
    declaration_signature ^= value;
    declaration_signature *= 1099511628211ull;
  };
  const auto mix_declaration_real = [&](svmp::FE::Real value) {
    static_assert(sizeof(value) <= sizeof(std::uint64_t));
    std::uint64_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(value));
    mix_declaration_value(bits);
  };
  mix_declaration_value(static_cast<std::uint64_t>(declarations.size()));
  for (const auto& declaration : declarations) {
    mix_declaration_value(static_cast<std::uint64_t>(
        static_cast<std::int64_t>(declaration.level_set_field)));
    mix_declaration_value(static_cast<std::uint64_t>(
        static_cast<std::int64_t>(declaration.interface_marker)));
    mix_declaration_value(static_cast<std::uint64_t>(
        declaration.parameters.active_side));
    mix_declaration_value(static_cast<std::uint64_t>(
        declaration.capillary_balance_method));
    mix_declaration_value(static_cast<std::uint64_t>(
        declaration.capillary_balance_qualification));
    mix_declaration_value(static_cast<std::uint64_t>(
        declaration.parameters.young_wall_coefficients.size()));
    for (const auto& coefficient :
         declaration.parameters.young_wall_coefficients) {
      mix_declaration_value(static_cast<std::uint64_t>(
          static_cast<std::int64_t>(coefficient.boundary_marker)));
      mix_declaration_real(
          coefficient.equilibrium_contact_angle_radians);
    }
    mix_declaration_value(static_cast<std::uint64_t>(
        declaration.parameters.dynamic_contact_coefficients.size()));
    for (const auto& coefficient :
         declaration.parameters.dynamic_contact_coefficients) {
      mix_declaration_value(static_cast<std::uint64_t>(
          static_cast<std::int64_t>(coefficient.boundary_marker)));
      mix_declaration_real(
          coefficient.equilibrium_contact_angle_radians);
      mix_declaration_value(static_cast<std::uint64_t>(coefficient.law));
      mix_declaration_real(coefficient.mobility);
      mix_declaration_real(coefficient.slip_length);
      mix_declaration_real(coefficient.dynamic_viscosity);
    }
  }
  const auto [minimum_declaration_signature,
              maximum_declaration_signature] =
      globalMinMaxUint64(declaration_signature, comm);
  if (minimum_declaration_signature != maximum_declaration_signature) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wall-aware level-set maintenance declarations differ across the FE communicator.");
  }
  const bool has_matching_wall_law = std::any_of(
      declarations.begin(), declarations.end(), [&](const auto& declaration) {
        return declaration.level_set_field == level_set_field &&
               (!declaration.parameters.young_wall_coefficients.empty() ||
                !declaration.parameters.dynamic_contact_coefficients.empty());
      });
  if (globalMinDouble(has_matching_wall_law ? 1.0 : 0.0, comm) !=
      globalMaxDouble(has_matching_wall_law ? 1.0 : 0.0, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wall-aware level-set maintenance field coverage differs across the FE communicator.");
  }
  if (!has_matching_wall_law) {
    return resolved;
  }

  const double local_stage_count =
      static_cast<double>(accepted_contact_stages.size());
  if (globalMinDouble(local_stage_count, comm) !=
      globalMaxDouble(local_stage_count, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wall-aware level-set maintenance received inconsistent accepted contact-stage coverage.");
  }
  std::map<
      int,
      const svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceAcceptedContactStageState*>
      stage_by_interface;
  bool local_stage_map_valid = true;
  for (const auto& stage : accepted_contact_stages) {
    const int marker = stage.geometry_revision.interface_marker;
    local_stage_map_valid =
        marker >= 0 && stage_by_interface.emplace(marker, &stage).second &&
        local_stage_map_valid;
  }
  if (globalMinDouble(local_stage_map_valid ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wall-aware level-set maintenance requires unique accepted contact stages with nonnegative interface markers.");
  }

  // Decision D4: the momentum-side Young term is the only owner of the
  // contact angle, so a constraint carries only the identity of an accepted
  // contact cell, on a prescribed or a dynamic wall alike.  Walls differ only
  // in which accepted state supplies their contact rules.  The host validates
  // its declarations and accepted stages and states the walls of the field;
  // FE resolves the geometry (resolveLevelSetWallContactConstraints).
  using svmp::FE::level_set::LevelSetWallContactSource;
  svmp::FE::level_set::LevelSetWallAwareMaintenanceInput input;
  bool dynamic_stage_initialized = false;
  for (const auto& declaration : declarations) {
    if (declaration.level_set_field != level_set_field ||
        (declaration.parameters.young_wall_coefficients.empty() &&
         declaration.parameters.dynamic_contact_coefficients.empty())) {
      continue;
    }
    std::map<int, LevelSetWallContactSource> contact_source_by_wall;
    for (const auto& coefficient :
         declaration.parameters.young_wall_coefficients) {
      contact_source_by_wall.emplace(
          coefficient.boundary_marker,
          LevelSetWallContactSource::EndpointSnapshot);
    }
    for (const auto& coefficient :
         declaration.parameters.dynamic_contact_coefficients) {
      if (coefficient.law !=
          svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE) {
        continue;
      }
      // A dynamic law supersedes the equilibrium Young datum on the same
      // wall.  The latter remains the momentum-side energy coefficient; the
      // accepted stage owns the redistancing geometry.
      contact_source_by_wall[coefficient.boundary_marker] =
          LevelSetWallContactSource::AcceptedStage;
    }
    auto& field_interface = input.interfaces.emplace_back();
    field_interface.interface_marker = declaration.interface_marker;
    if (contact_source_by_wall.empty()) {
      continue;
    }
    std::map<int, bool> owned_contact_by_wall;

    const bool has_dynamic_contact_law = std::any_of(
        declaration.parameters.dynamic_contact_coefficients.begin(),
        declaration.parameters.dynamic_contact_coefficients.end(),
        [](const auto& coefficient) {
          return coefficient.law ==
                 svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE;
        });
    if (has_dynamic_contact_law) {
      const auto stage_it =
          stage_by_interface.find(declaration.interface_marker);
      const auto* accepted_dynamic_stage =
          stage_it != stage_by_interface.end() ? stage_it->second : nullptr;
      const auto expected_stage_time =
          endpoint_time -
          (svmp::FE::Real{1.0} -
           (accepted_dynamic_stage != nullptr
                ? accepted_dynamic_stage->stage_alpha_f
                : svmp::FE::Real{0.0})) *
              static_cast<svmp::FE::Real>(history.dt());
      const auto stage_time_tolerance =
          svmp::FE::Real{256.0} *
          std::numeric_limits<svmp::FE::Real>::epsilon() *
          std::max(
              {svmp::FE::Real{1.0},
               std::abs(expected_stage_time),
               accepted_dynamic_stage != nullptr
                   ? std::abs(accepted_dynamic_stage->stage_time)
                   : svmp::FE::Real{0.0}});
      const bool local_temporal_provenance_valid =
          accepted_dynamic_stage != nullptr &&
          (!accepted_dynamic_stage->first_order_generalized_alpha.has_value()
               ? accepted_dynamic_stage->stage_alpha_f ==
                     svmp::FE::Real{1.0}
               : firstOrderGeneralizedAlphaContactProvenanceValid(
                     *accepted_dynamic_stage
                          ->first_order_generalized_alpha) &&
                     contactStageRealValuesMatch(
                         accepted_dynamic_stage->stage_alpha_f,
                         accepted_dynamic_stage
                             ->first_order_generalized_alpha->alpha_f) &&
                     contactStageRealValuesMatch(
                         static_cast<svmp::FE::Real>(history.dt()),
                         accepted_dynamic_stage
                             ->first_order_generalized_alpha->dt));
      const bool local_stage_valid =
          accepted_dynamic_stage != nullptr &&
          std::isfinite(accepted_dynamic_stage->stage_time) &&
          std::isfinite(accepted_dynamic_stage->stage_alpha_f) &&
          accepted_dynamic_stage->stage_alpha_f > svmp::FE::Real{0.0} &&
          accepted_dynamic_stage->stage_alpha_f <= svmp::FE::Real{1.0} &&
          accepted_dynamic_stage->previous_state_revision != 0u &&
          accepted_dynamic_stage->endpoint_state_revision != 0u &&
          accepted_dynamic_stage->stage_state_revision != 0u &&
          accepted_dynamic_stage->geometry_revision.complete() &&
          accepted_dynamic_stage->geometry_revision.interface_marker ==
              declaration.interface_marker &&
          accepted_dynamic_stage->state.snapshot_revision_key ==
              accepted_dynamic_stage->geometry_revision
                  .snapshot_revision_key &&
          local_temporal_provenance_valid &&
          std::abs(accepted_dynamic_stage->stage_time -
                   expected_stage_time) <= stage_time_tolerance;
      if (globalMinDouble(local_stage_valid ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wall-aware level-set maintenance rejected incomplete, stale, or time-inconsistent accepted dynamic contact provenance for interface marker " +
            std::to_string(declaration.interface_marker) + ".");
      }
      const auto [minimum_stage_revision, maximum_stage_revision] =
          globalMinMaxUint64(
              accepted_dynamic_stage->stage_state_revision, comm);
      const auto [minimum_previous_revision, maximum_previous_revision] =
          globalMinMaxUint64(
              accepted_dynamic_stage->previous_state_revision, comm);
      const auto [minimum_endpoint_revision, maximum_endpoint_revision] =
          globalMinMaxUint64(
              accepted_dynamic_stage->endpoint_state_revision, comm);
      const auto minimum_stage_time = globalMinDouble(
          static_cast<double>(accepted_dynamic_stage->stage_time), comm);
      const auto maximum_stage_time = globalMaxDouble(
          static_cast<double>(accepted_dynamic_stage->stage_time), comm);
      const auto minimum_stage_alpha = globalMinDouble(
          static_cast<double>(accepted_dynamic_stage->stage_alpha_f), comm);
      const auto maximum_stage_alpha = globalMaxDouble(
          static_cast<double>(accepted_dynamic_stage->stage_alpha_f), comm);
      const auto [minimum_generalized_alpha_present,
                  maximum_generalized_alpha_present] =
          globalMinMaxUint64(
              accepted_dynamic_stage->first_order_generalized_alpha.has_value()
                  ? 1u
                  : 0u,
              comm);
      if (minimum_stage_revision != maximum_stage_revision ||
          minimum_previous_revision != maximum_previous_revision ||
          minimum_endpoint_revision != maximum_endpoint_revision ||
          minimum_stage_time != maximum_stage_time ||
          minimum_stage_alpha != maximum_stage_alpha ||
          minimum_generalized_alpha_present !=
              maximum_generalized_alpha_present) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wall-aware level-set maintenance received different accepted dynamic stages across ranks for interface marker " +
            std::to_string(declaration.interface_marker) + ".");
      }
      if (maximum_generalized_alpha_present != 0u) {
        const auto& provenance =
            *accepted_dynamic_stage->first_order_generalized_alpha;
        const std::array<double, 4> local_parameters{{
            static_cast<double>(provenance.alpha_m),
            static_cast<double>(provenance.alpha_f),
            static_cast<double>(provenance.gamma),
            static_cast<double>(provenance.dt),
        }};
        for (const auto parameter : local_parameters) {
          if (globalMinDouble(parameter, comm) !=
              globalMaxDouble(parameter, comm)) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Wall-aware level-set maintenance received different generalized-alpha contact-stage parameters across ranks for interface marker " +
                std::to_string(declaration.interface_marker) + ".");
          }
        }
      }
      if (!dynamic_stage_initialized) {
        resolved.stage_time = accepted_dynamic_stage->stage_time;
        resolved.stage_alpha_f = accepted_dynamic_stage->stage_alpha_f;
        resolved.first_order_generalized_alpha =
            accepted_dynamic_stage->first_order_generalized_alpha;
        resolved.previous_state_revision =
            accepted_dynamic_stage->previous_state_revision;
        resolved.endpoint_state_revision =
            accepted_dynamic_stage->endpoint_state_revision;
        resolved.stage_state_revision =
            accepted_dynamic_stage->stage_state_revision;
        dynamic_stage_initialized = true;
      } else {
        const bool local_same_stage_provenance =
            resolved.stage_time == accepted_dynamic_stage->stage_time &&
            resolved.stage_alpha_f ==
                accepted_dynamic_stage->stage_alpha_f &&
            resolved.first_order_generalized_alpha ==
                accepted_dynamic_stage->first_order_generalized_alpha &&
            resolved.previous_state_revision ==
                accepted_dynamic_stage->previous_state_revision &&
            resolved.endpoint_state_revision ==
                accepted_dynamic_stage->endpoint_state_revision;
        if (globalMinDouble(local_same_stage_provenance ? 1.0 : 0.0, comm) !=
            1.0) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] One maintained level-set field cannot use multiple accepted dynamic contact stages.");
        }
      }
      field_interface.accepted_stage_geometry_revision =
          accepted_dynamic_stage->geometry_revision.snapshot_revision_key;
      for (const auto& [boundary_marker, source] : contact_source_by_wall) {
        if (source != LevelSetWallContactSource::AcceptedStage) {
          continue;
        }
        const int dynamic_boundary_marker = boundary_marker;
        const auto wall_count = static_cast<std::size_t>(std::count_if(
            accepted_dynamic_stage->state.walls.begin(),
            accepted_dynamic_stage->state.walls.end(),
            [dynamic_boundary_marker](const auto& wall) {
              return wall.boundary_marker == dynamic_boundary_marker;
            }));
        const auto wall_it = std::find_if(
            accepted_dynamic_stage->state.walls.begin(),
            accepted_dynamic_stage->state.walls.end(),
            [dynamic_boundary_marker](const auto& wall) {
              return wall.boundary_marker == dynamic_boundary_marker;
            });
        const bool local_wall_state_valid =
            wall_count == 1u &&
            wall_it != accepted_dynamic_stage->state.walls.end() &&
            std::isfinite(wall_it->owned_contact_measure) &&
            wall_it->owned_contact_measure >= svmp::FE::Real{0.0};
        if (globalMinDouble(local_wall_state_valid ? 1.0 : 0.0, comm) !=
            1.0) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Wall-aware level-set maintenance is missing the accepted dynamic wall state for boundary marker " +
              std::to_string(boundary_marker) + ".");
        }
        owned_contact_by_wall[boundary_marker] =
            wall_it->owned_quadrature_point_count > 0u ||
            wall_it->owned_contact_measure > svmp::FE::Real{0.0};
      }
    }
    for (const auto& [boundary_marker, source] : contact_source_by_wall) {
      field_interface.walls.push_back(
          svmp::FE::level_set::LevelSetWallAwareWall{
              .boundary_marker = boundary_marker,
              .source = source,
              .accepted_stage_has_owned_contact =
                  source == LevelSetWallContactSource::AcceptedStage &&
                  owned_contact_by_wall[boundary_marker],
          });
    }
  }
  resolved.local_constraints =
      svmp::FE::level_set::resolveLevelSetWallContactConstraints(
          *sim.fe_system, input, accepted_contact_stage_constraints);
  return resolved;
}

void assignPostacceptMaintenanceVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    std::span<const svmp::FE::Real> values,
    const svmp::MeshComm& comm);

std::vector<svmp::FE::Real>
captureFeOrderedVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    const svmp::MeshComm& comm);

std::vector<svmp::FE::Real>
capturePostacceptMaintenanceVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    const svmp::MeshComm& comm);

using svmp::FE::level_set::LevelSetKinematicBaseline;
using svmp::FE::level_set::LevelSetMaintenanceCandidateValidator;

LevelSetKinematicBaseline makeLevelSetKinematicBaseline(
    const svmp::FE::systems::FESystem& system,
    const LevelSetMaintenanceRequest& request,
    std::span<const svmp::FE::Real> fe_solution,
    int step)
{
  return svmp::FE::level_set::makeLevelSetKinematicBaseline(
      system, *request.configuration, fe_solution, step);
}

bool applyLevelSetMaintenance(
    application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    std::vector<LevelSetMaintenanceRequest>& requests,
    // The accepted contact-stage inputs fed the retired projection
    // reinitialization (decision D47); the slots stay while the driver keeps
    // its call sites.
    std::span<const svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceAcceptedContactStageState>
        /*accepted_contact_stages*/ = {},
    std::span<const svmp::FE::level_set::LevelSetWallContactConstraint>
        /*accepted_contact_stage_constraints*/ = {},
    std::span<const svmp::FE::Real> /*accepted_contact_stage_solution*/ = {},
    const LevelSetMaintenanceCandidateValidator& validate_candidate = {},
    const LevelSetMaintenanceStageObserver& observe_stage = {},
    std::vector<svmp::FE::LogRecord>* deferred_commit_logs = nullptr,
    bool* rate_publication_started = nullptr,
    std::span<const LevelSetKinematicBaseline> kinematic_baselines = {})
{
  auto fe_requests = feLevelSetMaintenanceRequests(requests);
  const bool changed = svmp::FE::level_set::applyLevelSetMaintenance(
      levelSetMaintenanceHost(sim),
      history,
      fe_requests,
      validate_candidate,
      observe_stage,
      deferred_commit_logs,
      rate_publication_started,
      kinematic_baselines);
  // The FE pipeline updates the run state only when it succeeds.
  for (std::size_t index = 0u; index < requests.size(); ++index) {
    static_cast<svmp::FE::level_set::LevelSetMaintenanceRuntime&>(
        requests[index].runtime) = fe_requests[index].runtime;
  }
  return changed;
}

svmp::FE::systems::SystemStateView stateViewForHistory(
    const svmp::FE::timestepping::TimeHistory& history)
{
  svmp::FE::systems::SystemStateView state;
  state.time = history.time();
  state.dt = history.dt();
  state.dt_prev = history.dtPrev();
  state.u = history.uSpan();
  state.u_prev = history.uPrevSpan();
  state.u_prev2 = history.uPrev2Span();
  state.u_vector = &history.u();
  state.u_prev_vector = &history.uPrev();
  state.u_prev2_vector = &history.uPrev2();
  state.u_history = history.uHistorySpans();
  state.dt_history = history.dtHistory();
  return state;
}

using svmp::FE::level_set::evaluateVertexField;

std::shared_ptr<svmp::FE::geometry::GeometryMapping> createCellGeometryMapping(
    const svmp::FE::assembly::IMeshAccess& mesh,
    svmp::FE::GlobalIndex cell)
{
  if (cell < 0 || cell >= mesh.numCells()) {
    return nullptr;
  }

  std::vector<std::array<svmp::FE::Real, 3>> coords;
  mesh.getCellCoordinates(cell, coords);
  if (coords.empty()) {
    return nullptr;
  }

  std::vector<svmp::FE::math::Vector<svmp::FE::Real, 3>> nodes;
  nodes.reserve(coords.size());
  for (const auto& coord : coords) {
    svmp::FE::math::Vector<svmp::FE::Real, 3> node{};
    node[0] = coord[0];
    node[1] = coord[1];
    node[2] = coord[2];
    nodes.push_back(node);
  }

  svmp::FE::geometry::MappingRequest map_request;
  map_request.element_type = mesh.getCellType(cell);
  map_request.geometry_order = mesh.getCellGeometryOrder(cell);
  map_request.use_affine = map_request.geometry_order <= 1;
  return svmp::FE::geometry::MappingFactory::create(map_request, nodes);
}

std::optional<int> generatedCutContextMarkerForMaintenance(
    const svmp::FE::systems::FESystem& system,
    const LevelSetMaintenanceRequest& request)
{
  return svmp::FE::level_set::generatedCutContextMarkerForMaintenance(
      system, request.configuration->volume_cut_request);
}

// SVMP_PDE_EXTENSION_FACTORIZATION selects the dry-region factorization of
// the PDE velocity extension: lu_colamd (default), the opt-in ldlt_amd, or
// the opt-in mumps (distributed over all ranks) or mumps_serial (sequential
// per component, deterministic; both FE_ENABLE_MUMPS builds).
application::core::PdeVelocityExtensionFactorization
pdeVelocityExtensionFactorizationSetting()
{
  static const auto setting = [] {
    const char* text = svmp::FE::environment::value("SVMP_PDE_EXTENSION_FACTORIZATION");
    if (text == nullptr || text[0] == '\0') {
      return application::core::PdeVelocityExtensionFactorization::LuColamd;
    }
    const auto parsed =
        application::core::pdeVelocityExtensionFactorizationFromToken(text);
    if (!parsed.has_value()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] SVMP_PDE_EXTENSION_FACTORIZATION='" +
          std::string(text) +
          "' is not one of lu_colamd, ldlt_amd, mumps, mumps_serial.");
    }
    if ((*parsed == application::core::PdeVelocityExtensionFactorization::Mumps ||
         *parsed ==
             application::core::PdeVelocityExtensionFactorization::MumpsSerial) &&
        !svmp::FE::backends::mumpsAvailable()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] SVMP_PDE_EXTENSION_FACTORIZATION=" +
          std::string(text) + " needs a build with FE_ENABLE_MUMPS=ON.");
    }
    return *parsed;
  }();
  return setting;
}

// The refresh of the extension is in
// FE/LevelSet/Extension/LevelSetVelocityExtensionRefresh.h.
using svmp::FE::level_set::PdeVelocityExtensionCaches;

// The dry-region factorization caches of the solves: factorizations are
// reused while their content key is unchanged (one cache per target field;
// see PdeVelocityExtensionCache).  The static-certificate probe keeps its own.
PdeVelocityExtensionCaches& solvePdeExtensionCaches()
{
  static PdeVelocityExtensionCaches caches;
  return caches;
}

bool levelSetAdvectionTraceEnabled()
{
  return parseBoolValue(svmp::FE::environment::value("SVMP_TRACE_LEVEL_SET_ADVECTION"), false) ||
         application::core::oopTraceEnabled();
}

// pde_extension_caches: the caches to use; nullptr uses the caches of the
// solves.
bool updateLevelSetAdvectionVelocitiesFromState(
    application::core::SimulationComponents& sim,
    const svmp::FE::systems::SystemStateView& state,
    const std::vector<LevelSetAdvectionVelocityRequest>& requests,
    bool refresh_frozen_algebraic_map = true,
    PdeVelocityExtensionCaches* pde_extension_caches = nullptr)
{
  if (!sim.fe_system || !sim.primary_mesh || requests.empty()) {
    return false;
  }
  return svmp::FE::level_set::refreshLevelSetVelocityExtensions(
      *sim.fe_system,
      *sim.primary_mesh,
      state,
      requests,
      svmp::FE::level_set::LevelSetVelocityExtensionRefreshOptions{
          .refresh_frozen_rows = refresh_frozen_algebraic_map,
          .factorization = pdeVelocityExtensionFactorizationSetting(),
          .trace = levelSetAdvectionTraceEnabled()},
      pde_extension_caches != nullptr ? *pde_extension_caches
                                      : solvePdeExtensionCaches());
}

// Registers the generated-state participant of the velocity extension
// (FE/LevelSet/Extension/LevelSetVelocityExtensionRefresh.h) when the run
// extends a level-set advection velocity.
void addLevelSetVelocityExtensionParticipant(
    svmp::FE::timestepping::GeneratedStateRegistry& generated_state,
    application::core::SimulationComponents& sim,
    const std::vector<LevelSetAdvectionVelocityRequest>& requests,
    svmp::FE::timestepping::GeneratedStateSolve solve,
    bool outer_fixed_point)
{
  if (requests.empty() || !sim.fe_system || !sim.primary_mesh) {
    return;
  }
  generated_state.add(
      std::make_shared<svmp::FE::level_set::LevelSetVelocityExtensionParticipant>(
          *sim.fe_system,
          *sim.primary_mesh,
          requests,
          svmp::FE::level_set::LevelSetVelocityExtensionParticipant::Options{
              .solve = solve,
              .outer_fixed_point = outer_fixed_point,
              .factorization = pdeVelocityExtensionFactorizationSetting(),
              .trace = levelSetAdvectionTraceEnabled()},
          solvePdeExtensionCaches()));
}

bool updateLevelSetAdvectionVelocities(
    application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    const std::vector<LevelSetAdvectionVelocityRequest>& requests)
{
  const auto state = stateViewForHistory(history);
  return updateLevelSetAdvectionVelocitiesFromState(sim, state, requests, true);
}

// Accepted states that the kinematic reconciliation and the sign-definite
// patch bounds of the next step compare against.  Conservative-phase requests
// skip accepted-step maintenance, so the patch bounds need no baseline there.
bool levelSetKinematicBaselineNeeded(const LevelSetMaintenanceRequest& request)
{
  const auto& transport = request.configuration->transport;
  return transport.kinematic_reconciliation.enabled ||
         (transport.sign_definite_patch_bounds.enabled &&
          !transport.conservative_phase.enabled);
}

std::vector<LevelSetKinematicBaseline> captureLevelSetKinematicBaselines(
    const application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    std::span<const LevelSetMaintenanceRequest> maintenance)
{
  std::vector<LevelSetKinematicBaseline> baselines;
  if (std::none_of(maintenance.begin(), maintenance.end(),
                   levelSetKinematicBaselineNeeded)) {
    return baselines;
  }
  const auto solution = gatherFeOrderedSolution(
      history.u(), activeFESystemCommunicator(*sim.fe_system));
  for (const auto& request : maintenance) {
    if (levelSetKinematicBaselineNeeded(request)) {
      baselines.push_back(makeLevelSetKinematicBaseline(
          *sim.fe_system, request, solution, history.stepIndex()));
    }
  }
  return baselines;
}

// The baselines of the first step.  Until the first step entry refreshes it,
// the velocity extension holds its initial value; refresh it from the initial
// state first, so a moving start compares against the extension of its
// initial velocity, as every later step does.
std::vector<LevelSetKinematicBaseline> initialLevelSetKinematicBaselines(
    application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    std::span<const LevelSetMaintenanceRequest> maintenance,
    const std::vector<LevelSetAdvectionVelocityRequest>& advection_velocity)
{
  if (std::any_of(maintenance.begin(), maintenance.end(),
                  levelSetKinematicBaselineNeeded)) {
    (void)updateLevelSetAdvectionVelocities(sim, history, advection_velocity);
  }
  return captureLevelSetKinematicBaselines(sim, history, maintenance);
}

// FNV-1a fingerprint of a name that enters the extension revision.
std::uint64_t velocityExtensionNameFingerprint(std::string_view key) noexcept
{
  std::uint64_t fingerprint = 1469598103934665603ull;
  for (const char character : key) {
    fingerprint ^=
        static_cast<std::uint64_t>(static_cast<unsigned char>(character));
    fingerprint *= 1099511628211ull;
  }
  return fingerprint == 0u ? 1u : fingerprint;
}

// The revision of the installed frozen extension rows of every monolithic
// request, or nullopt when no request has frozen rows (prescribed coupling).
std::optional<std::uint64_t> currentLevelSetVelocityExtensionRevision(
    const svmp::FE::systems::FESystem& system,
    const std::vector<LevelSetAdvectionVelocityRequest>& requests)
{
  std::uint64_t revision = 1469598103934665603ull;
  constexpr std::uint64_t prime = 1099511628211ull;
  const auto mix = [&](std::uint64_t value) {
    for (std::size_t byte = 0u; byte < sizeof(value); ++byte) {
      revision ^= (value >> (byte * 8u)) & 0xffu;
      revision *= prime;
    }
  };
  bool found_current = false;
  for (const auto& request : requests) {
    const auto target =
        system.findFieldByName(request.target_velocity_field_name);
    if (target == svmp::FE::INVALID_FIELD_ID) {
      continue;
    }
    const auto kernel = svmp::FE::level_set::
        findLevelSetVelocityExtensionConstraintKernel(
            system, request.operator_tag, target);
    if (!kernel || !kernel->hasFrozenMap()) {
      continue;
    }
    found_current = true;
    mix(velocityExtensionNameFingerprint(request.level_set_field_name));
    mix(velocityExtensionNameFingerprint(request.target_velocity_field_name));
    mix(velocityExtensionNameFingerprint(request.operator_tag));
    mix(static_cast<std::uint64_t>(target));
    mix(kernel->frozenMapRevision());
  }
  std::optional<std::uint64_t> resolved;
  if (found_current) {
    resolved = revision == 0u ? std::uint64_t{1u} : revision;
  }
  const auto [minimum, maximum] = globalMinMaxUint64(
      resolved.value_or(0u), activeFESystemCommunicator(system));
  if (minimum != maximum) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set maintenance extension-map revision differs across the FE communicator.");
  }
  return resolved;
}

// ---- generated cut data on deep ghost cells --------------------------------
//
// Generated cut data is kept on the owned cells and on ghost cells at most
// ActiveCutVolumeRequest::generated_cut_ghost_layers face layers away from
// them (default 2; -1 keeps every stored cell); the mesh halo, the DOF layout and the numbering
// are unchanged.  On the production path no consumer reads cut data beyond
// the first ghost layer: assembly (ReverseScatter) assembles owned cells and
// the interior faces of owned cells, small-cut aggregation classifies owned
// cells and copies the canonical classes of ghosts from their owners, and
// the active-side vertex constraint routes its marks through cell owners.
// Runs keeping one or two ghost layers were bitwise identical to runs
// keeping all twelve (3D sphere and sessile drop on 8 and 16 ranks, 2D
// sessile drop, capillary wave and rise, the extended reference decks); the
// withheld layers only cost generation bookkeeping, snapshot records and
// their checks in every consumer.  The owned-rows assembly policy reads
// deeper (it assembles every stored cell) and keeps every layer.  The
// rank-local curvature recoveries that also did were retired with the
// level-set curvature projection (decisions D47 and D48).
[[nodiscard]] bool generatedCutNeedsEveryGhostLayer(
    const application::core::SimulationComponents& sim,
    const std::vector<ActiveCutVolumeRequest>& /*requests*/)
{
  return sim.fe_system->assemblyGhostPolicy() !=
         svmp::FE::assembly::GhostPolicy::ReverseScatter;
}

// The cut-context lifecycle (refresh, cache, signatures, resync, reinstall,
// restore retention and the geometry transaction) lives in
// FE/LevelSet/LevelSetGeometryService.h.  The driver keeps its old
// signatures as forwards: the host comes from SimulationComponents and the
// requests are parsed from the parameters, as before, at every call.
using svmp::FE::level_set::ActiveCutContextRefreshCache;
using svmp::FE::level_set::ActiveCutContextRefreshSignature;
using svmp::FE::level_set::CurrentCandidateProducerLinkageResult;
using svmp::FE::level_set::GhostCutWithholding;
using svmp::FE::level_set::armActiveCutRestoreRetention;
using svmp::FE::level_set::ghostCellLayers;
using svmp::FE::level_set::observeActiveCutContextRefresh;
using svmp::FE::level_set::releaseActiveCutRestoreRetention;
using svmp::FE::level_set::withholdGhostCutLayersBeyond;

svmp::FE::level_set::LevelSetGeometryHost levelSetGeometryHost(
    application::core::SimulationComponents& sim)
{
  namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;
  static const bool keep_full_cell_points = free_surface::keepFullCellPointsFromEnvironment();
  return svmp::FE::level_set::LevelSetGeometryHost{
      .fe_system = sim.fe_system.get(),
      .primary_mesh = sim.primary_mesh.get(),
      .level_set_geometry_snapshot_cache =
          sim.level_set_geometry_snapshot_cache,
      .level_set_geometry_snapshot_reuse_caches =
          sim.level_set_geometry_snapshot_reuse_caches,
      .validate_cut_volume_consumer =
          [](const svmp::FE::systems::FESystem& system,
             const ActiveCutVolumeRequest& request,
             int resolved_marker) {
            application::core::validateEquationLevelCutVolumeConsumer(
                system, request, resolved_marker);
          },
      .generated_cut_needs_every_ghost_layer =
          [&sim](const std::vector<ActiveCutVolumeRequest>& requests) {
            return generatedCutNeedsEveryGhostLayer(sim, requests);
          },
      .consumer_requires_full_cell_volume_points =
          keep_full_cell_points || (sim.fe_system &&
          !svmp::Physics::formulations::navier_stokes::two_fluid::twoFluidStageRecords(std::as_const(*sim.fe_system))
               .twoFluidAcceptedStageDiagnosticDeclarations()
               .empty()),
      .record_labels = free_surface::levelSetRecordLabels,
  };
}

// The geometry reads a const SimulationComponents only through these
// functions, which do not modify it.
svmp::FE::level_set::LevelSetGeometryHost levelSetGeometryHost(
    const application::core::SimulationComponents& sim)
{
  return levelSetGeometryHost(
      const_cast<application::core::SimulationComponents&>(sim));
}

std::size_t syncActiveLevelSetVertexFieldsFromSolution(
    application::core::SimulationComponents& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::span<const svmp::FE::Real> fe_solution)
{
  return svmp::FE::level_set::syncActiveLevelSetVertexFieldsFromSolution(
      levelSetGeometryHost(sim), requests, fe_solution);
}

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextFromSolution(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    std::span<const svmp::FE::Real> fe_solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    const char* provenance,
    const char* solution_source = nullptr,
    bool request_consensus_already_checked = false)
{
  const auto requests = activeCutVolumeRequests(params);
  return svmp::FE::level_set::refreshActiveCutIntegrationContextFromSolution(
      levelSetGeometryHost(sim),
      requests,
      fe_solution,
      lifecycle,
      provenance,
      solution_source,
      request_consensus_already_checked);
}

std::optional<ActiveCutContextRefreshSignature> activeCutContextRefreshSignature(
    const application::core::SimulationComponents& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::span<const svmp::FE::Real> fe_solution)
{
  return svmp::FE::level_set::activeCutContextRefreshSignature(
      levelSetGeometryHost(sim), requests, fe_solution);
}

std::optional<ActiveCutContextRefreshSignature> activeCutContextRefreshSignature(
    const application::core::SimulationComponents& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::backends::GenericVector& fe_solution)
{
  return svmp::FE::level_set::activeCutContextRefreshSignature(
      levelSetGeometryHost(sim), requests, fe_solution);
}

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextFromSolutionCached(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    std::span<const svmp::FE::Real> fe_solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance,
    const char* solution_source = nullptr)
{
  const auto requests = activeCutVolumeRequests(params);
  return svmp::FE::level_set::refreshActiveCutIntegrationContextFromSolutionCached(
      levelSetGeometryHost(sim),
      requests,
      fe_solution,
      lifecycle,
      cache,
      provenance,
      solution_source);
}

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextCached(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    svmp::FE::backends::GenericVector& solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance)
{
  const auto requests = activeCutVolumeRequests(params);
  return svmp::FE::level_set::refreshActiveCutIntegrationContextCached(
      levelSetGeometryHost(sim),
      requests,
      solution,
      lifecycle,
      cache,
      provenance);
}

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextCached(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    const svmp::FE::systems::SystemStateView& state,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance)
{
  const auto requests = activeCutVolumeRequests(params);
  return svmp::FE::level_set::refreshActiveCutIntegrationContextCached(
      levelSetGeometryHost(sim),
      requests,
      state,
      lifecycle,
      cache,
      provenance);
}

void retainActiveCutContextAtAttemptEntry(
    const application::core::SimulationComponents& sim,
    ActiveCutContextRefreshCache& cache,
    bool outer_fixed_point_state,
    bool projected_outer_fixed_point_state)
{
  svmp::FE::level_set::retainActiveCutContextAtAttemptEntry(
      levelSetGeometryHost(sim),
      cache,
      outer_fixed_point_state,
      projected_outer_fixed_point_state);
}

std::optional<ActiveCutContextRefreshReport>
reinstallRetainedActiveCutContextForRestoredState(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    const svmp::FE::systems::SystemStateView& state,
    ActiveCutContextRefreshCache& cache,
    const char* provenance)
{
  const auto requests = activeCutVolumeRequests(params);
  return svmp::FE::level_set::reinstallRetainedActiveCutContextForRestoredState(
      levelSetGeometryHost(sim), requests, state, cache, provenance);
}

// The geometry transaction of the driver: the FE transaction with the
// driver's constructor and its refresh and producer-linkage spellings, which
// parse the cut-volume requests from the parameters at every call as before.
// It is also the geometry transaction of the conservative-phase workflow.
class LevelSetMaintenanceGeometryTransaction final
    : public svmp::FE::level_set::LevelSetGeometryTransaction {
public:
  LevelSetMaintenanceGeometryTransaction(
      application::core::SimulationComponents& sim,
      svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
      ActiveCutContextRefreshCache& refresh_cache,
      const std::vector<ActiveCutVolumeRequest>& requests,
      std::span<const svmp::FE::FieldId> prescribed_fields = {})
      : LevelSetGeometryTransaction(
            levelSetGeometryHost(sim),
            lifecycle,
            refresh_cache,
            requests,
            prescribed_fields)
  {
  }

  using LevelSetGeometryTransaction::currentCandidateProducerLinkage;
  using LevelSetGeometryTransaction::refresh;

  [[nodiscard]] ActiveCutContextRefreshReport refresh(
      const Parameters& params,
      std::span<const svmp::FE::Real> candidate,
      bool force_rebuild = false)
  {
    return LevelSetGeometryTransaction::refresh(
        activeCutVolumeRequests(params), candidate, force_rebuild);
  }

  [[nodiscard]] CurrentCandidateProducerLinkageResult
  currentCandidateProducerLinkage(
      const Parameters& params,
      std::span<const svmp::FE::Real> candidate,
      const ActiveCutContextRefreshReport& refresh_report) const
  {
    return LevelSetGeometryTransaction::currentCandidateProducerLinkage(
        activeCutVolumeRequests(params), candidate, refresh_report);
  }
};

enum class PostacceptMaintenanceTopologyDecision : std::uint8_t {
  Commit,
  RejectMaintenance,
  InvariantFailure,
};

struct PostacceptMaintenanceTopologyEvidence {
  bool baseline_present{false};
  std::uint64_t baseline_key{0u};
  bool final_present{false};
  std::uint64_t final_key{0u};
  bool keys_equal{false};
};

PostacceptMaintenanceTopologyEvidence
postacceptMaintenanceTopologyEvidence(
    const std::optional<std::uint64_t>& baseline,
    const std::optional<std::uint64_t>& final) noexcept
{
  const bool baseline_present = baseline.has_value();
  const bool final_present = final.has_value();
  const auto baseline_key = baseline.value_or(0u);
  const auto final_key = final.value_or(0u);
  return PostacceptMaintenanceTopologyEvidence{
      .baseline_present = baseline_present,
      .baseline_key = baseline_key,
      .final_present = final_present,
      .final_key = final_key,
      .keys_equal = baseline_present && final_present &&
                    baseline_key == final_key,
  };
}

PostacceptMaintenanceTopologyDecision
classifyPostacceptMaintenanceTopologyEvidence(
    const PostacceptMaintenanceTopologyEvidence& evidence) noexcept
{
  const bool expected_equality =
      evidence.baseline_present && evidence.final_present &&
      evidence.baseline_key == evidence.final_key;
  if (!evidence.baseline_present || evidence.baseline_key == 0u ||
      !evidence.final_present || evidence.final_key == 0u ||
      evidence.keys_equal != expected_equality) {
    return PostacceptMaintenanceTopologyDecision::InvariantFailure;
  }
  return evidence.keys_equal
      ? PostacceptMaintenanceTopologyDecision::Commit
      : PostacceptMaintenanceTopologyDecision::RejectMaintenance;
}

bool collectivePostacceptMaintenanceRecoveryPhaseReady(
    bool local_ready,
    const svmp::MeshComm& comm)
{
  return !globalAnyBool(!local_ready, comm);
}

bool postacceptMaintenanceRejectionEvidenceMayPublish(
    bool geometry_restored,
    bool checkpoint_restored,
    bool restored_topology_verified,
    bool ledger_rejection_preflight_ready) noexcept
{
  return geometry_restored && checkpoint_restored &&
         restored_topology_verified &&
         ledger_rejection_preflight_ready;
}

void requirePostacceptMaintenanceRecoveryPhase(
    const std::exception_ptr& local_failure,
    const svmp::MeshComm& comm,
    std::string_view phase)
{
  if (collectivePostacceptMaintenanceRecoveryPhaseReady(
          local_failure == nullptr, comm)) {
    return;
  }
  if (local_failure != nullptr) {
    std::rethrow_exception(local_failure);
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] Another active FE communicator rank "
      "failed postaccept maintenance recovery phase '" +
      std::string(phase) + "'.");
}

std::vector<svmp::FE::Real>
captureFeOrderedVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    const svmp::MeshComm& comm)
{
  return svmp::FE::systems::captureFeOrderedVectorCollectively(
      solution, feCollectiveCommunicator(comm));
}

std::vector<svmp::FE::Real>
capturePostacceptMaintenanceVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    const svmp::MeshComm& comm)
{
  return captureFeOrderedVectorCollectively(solution, comm);
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    svmp::FE::backends::GenericVector& solution,
    const svmp::MeshComm& comm)
{
  return captureFeOrderedVectorCollectively(solution, comm);
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    const svmp::FE::systems::SystemStateView& state,
    const svmp::MeshComm& comm)
{
  if (state.u_vector != nullptr) {
    auto* solution =
        const_cast<svmp::FE::backends::GenericVector*>(state.u_vector);
    return gatherFeOrderedSolution(*solution, comm);
  }
  if (!state.u.empty()) {
    return std::vector<svmp::FE::Real>(state.u.begin(), state.u.end());
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] Could not collectively gather FE-ordered state values.");
}

void assignPostacceptMaintenanceVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    std::span<const svmp::FE::Real> values,
    const svmp::MeshComm& comm)
{
  svmp::FE::systems::assignFeOrderedVectorCollectively(
      solution, values, feCollectiveCommunicator(comm));
}

enum class PostacceptMaintenanceRollbackReason : std::uint8_t {
  MaintenanceCutTopologyChanged,
  CollectiveConsensusRejection,
  CandidateException,
};

const char* postacceptMaintenanceRollbackReasonName(
    PostacceptMaintenanceRollbackReason reason) noexcept
{
  switch (reason) {
    case PostacceptMaintenanceRollbackReason::
        MaintenanceCutTopologyChanged:
      return "maintenance_cut_topology_changed";
    case PostacceptMaintenanceRollbackReason::
        CollectiveConsensusRejection:
      return "collective_consensus_rejection";
    case PostacceptMaintenanceRollbackReason::CandidateException:
      return "candidate_exception";
  }
  return "unknown";
}

enum class PostacceptMaintenanceRollbackScope : std::uint8_t {
  AcceptedEndpointMaintenanceOnly,
};

const char* postacceptMaintenanceRollbackScopeName(
    PostacceptMaintenanceRollbackScope scope) noexcept
{
  switch (scope) {
    case PostacceptMaintenanceRollbackScope::
        AcceptedEndpointMaintenanceOnly:
      return "accepted_endpoint_maintenance_only";
  }
  return "unknown";
}

enum class LevelSetMaintenancePublicationState : std::uint8_t {
  Staged,
  Publishing,
  Published,
  PublicationFailed,
};

const char* levelSetMaintenancePublicationStateName(
    LevelSetMaintenancePublicationState state) noexcept
{
  switch (state) {
    case LevelSetMaintenancePublicationState::Staged:
      return "staged";
    case LevelSetMaintenancePublicationState::Publishing:
      return "publishing";
    case LevelSetMaintenancePublicationState::Published:
      return "published";
    case LevelSetMaintenancePublicationState::PublicationFailed:
      return "publication_failed";
  }
  return "unknown";
}

// The conservative-phase workflow is in
// FE/LevelSet/LevelSetConservativePhaseWorkflow and
// FE/LevelSet/LevelSetPhaseGeometryReconciliation; its host adapter follows
// the contact-stage builder below.
using svmp::FE::level_set::ConservativePhaseCandidateResult;
using svmp::FE::level_set::ConservativePhaseCandidateStageSnapshot;
struct ConservativePhaseContactStageCandidate {
  std::vector<svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceAcceptedContactStageState> stages{};
  std::vector<svmp::FE::level_set::LevelSetWallContactConstraint> constraints{};
  std::vector<svmp::FE::Real> stage_solution{};
};
using svmp::FE::level_set::ConservativePhaseFixedGraphBinding;
using svmp::FE::level_set::ConservativePhaseGeometryReconciliationResult;
using svmp::FE::level_set::appendConservativePhaseSplitStageProvenanceWords;
using svmp::FE::level_set::mixConservativePhaseArtifactFingerprint;
using svmp::FE::level_set::rollbackConservativePhaseCandidate;
using svmp::FE::level_set::sameConservativePhaseGraphIdentity;
using svmp::FE::level_set::sameConservativePhaseStageRealBits;

using ConservativePhaseContactStageBuilder = std::function<
    ConservativePhaseContactStageCandidate(
        std::span<const svmp::FE::Real>,
        LevelSetMaintenanceGeometryTransaction*)>;

template <typename RestoreEndpoint>
void restoreAcceptedContactStageEndpointAndRequireCollectiveSuccess(
    const std::exception_ptr& local_stage_failure,
    RestoreEndpoint&& restore_endpoint,
    const svmp::MeshComm& comm)
{
  // Every rank must restore the endpoint before any rank reports a local
  // stage failure.  Otherwise successful ranks can advance to commit
  // consensus while a failed rank has already unwound the callback.
  auto local_failure = local_stage_failure;
  try {
    std::forward<RestoreEndpoint>(restore_endpoint)();
  } catch (...) {
    // Keep the original stage diagnostic when both stage evaluation and
    // endpoint restoration fail locally.
    if (local_failure == nullptr) {
      local_failure = std::current_exception();
    }
  }
  requireCollectivePhasePreparation(
      local_failure,
      comm,
      "accepted_contact_stage_evaluation_and_endpoint_restore");
}

ConservativePhaseContactStageCandidate
buildAcceptedFreeSurfaceContactStageCandidate(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& refresh_cache,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    svmp::FE::Real stage_time,
    svmp::FE::Real stage_alpha_f,
    svmp::FE::Real step_length,
    std::uint64_t previous_state_revision,
    std::uint64_t endpoint_state_revision,
    std::span<const svmp::FE::Real> previous_solution,
    std::span<const svmp::FE::Real> endpoint_solution,
    LevelSetMaintenanceGeometryTransaction* active_transaction,
    const std::optional<svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceFirstOrderGeneralizedAlphaProvenance>&
        first_order_generalized_alpha = std::nullopt,
    const DynamicContactFirstOrderGeneralizedAlphaObservation*
        exact_operator_stage_observation = nullptr)
{
  const auto comm = activeFESystemCommunicator(*sim.fe_system);
  ConservativePhaseContactStageCandidate contact_stage;
  std::optional<LevelSetMaintenanceGeometryTransaction>
      owned_transaction;
  const bool locally_owns_transaction = active_transaction == nullptr;
  const bool any_owned_transaction =
      globalAnyBool(locally_owns_transaction, comm);
  const bool any_reused_transaction =
      globalAnyBool(!locally_owns_transaction, comm);
  if (any_owned_transaction && any_reused_transaction) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Contact-stage reconstruction transaction ownership differs across the FE communicator.");
  }

  std::exception_ptr local_preparation_failure;
  try {
    if (!locally_owns_transaction && !active_transaction->active()) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Contact-stage reconstruction received an inactive geometry transaction.");
    }
    if (endpoint_solution.size() != previous_solution.size()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Contact-stage reconstruction requires equal endpoint and previous solution layouts.");
    }
    contact_stage.stage_solution.assign(
        endpoint_solution.size(), svmp::FE::Real{0.0});
    for (std::size_t i = 0; i < contact_stage.stage_solution.size(); ++i) {
      contact_stage.stage_solution[i] =
          (svmp::FE::Real{1.0} - stage_alpha_f) * previous_solution[i] +
          stage_alpha_f * endpoint_solution[i];
    }
    if (first_order_generalized_alpha.has_value() !=
        (exact_operator_stage_observation != nullptr)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] First-order generalized-alpha "
          "contact-stage construction requires its exact operator-stage "
          "field snapshot.");
    }
    if (exact_operator_stage_observation != nullptr) {
      const auto& observation = *exact_operator_stage_observation;
      if (observation.provenance != *first_order_generalized_alpha ||
          !contactStageRealValuesMatch(
              observation.state_time, stage_time) ||
          !contactStageRealValuesMatch(
              observation.provenance.alpha_f, stage_alpha_f) ||
          !dynamicContactStageProvenanceMatches(
              observation,
              sim.fe_system->meshAccess(),
              svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations())) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Exact generalized-alpha "
            "operator-stage base-mesh or contact-wall snapshot is stale "
            "for contact-stage "
            "construction.");
      }
      overlayDynamicContactOperatorStageState(
          *sim.fe_system,
          svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations(),
          observation.operator_stage_state,
          contact_stage.stage_solution);
    }
  } catch (...) {
    local_preparation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_preparation_failure,
      comm,
      "accepted_contact_stage_geometry_refresh");
  const auto [minimum_exact_stage_present,
              maximum_exact_stage_present] =
      globalMinMaxUint64(
          exact_operator_stage_observation != nullptr ? 1u : 0u, comm);
  if (minimum_exact_stage_present != maximum_exact_stage_present) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Exact generalized-alpha "
        "operator-stage snapshot presence differs across the FE "
        "communicator.");
  }
  if (exact_operator_stage_observation != nullptr) {
    requireDynamicContactOperatorStageObservationConsensus(
        *exact_operator_stage_observation, comm);
  }

  std::exception_ptr local_transaction_begin_failure;
  try {
    if (locally_owns_transaction) {
      // In-place storage avoids an allocation before the transaction
      // constructor's communicator-coordinated preparation phases.
      owned_transaction.emplace(
          sim, lifecycle, refresh_cache, active_cut_requests);
      active_transaction = &*owned_transaction;
    }
  } catch (...) {
    local_transaction_begin_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_transaction_begin_failure,
      comm,
      "accepted_contact_stage_transaction_begin");

  std::exception_ptr local_stage_failure;
  try {
    (void)active_transaction->refresh(
        params,
        std::span<const svmp::FE::Real>(
            contact_stage.stage_solution.data(),
            contact_stage.stage_solution.size()));
    contact_stage.stages = evaluateAcceptedFreeSurfaceContactStages(
        *sim.fe_system,
        svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations(),
        stage_time,
        stage_alpha_f,
        step_length,
        previous_state_revision,
        endpoint_state_revision,
        contact_stage.stage_solution,
        first_order_generalized_alpha);
    contact_stage.constraints =
        captureAcceptedContactStageWallConstraints(
            *sim.fe_system,
            svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations(),
            contact_stage.stages);
  } catch (...) {
    local_stage_failure = std::current_exception();
  }

  restoreAcceptedContactStageEndpointAndRequireCollectiveSuccess(
      local_stage_failure,
      [&] {
        (void)active_transaction->refresh(params, endpoint_solution);
      },
      comm);
  std::exception_ptr local_commit_failure;
  try {
    if (owned_transaction.has_value()) {
      owned_transaction->commit();
    }
  } catch (...) {
    local_commit_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_commit_failure,
      comm,
      "accepted_contact_stage_transaction_commit");
  return contact_stage;
}

// ---------------------------------------------------------------------------
// Host adapter of the FE conservative-phase workflow.  The request views, the
// geometry transaction and the host callbacks bind the workflow to this
// driver's maintenance requests, cut-context transaction and maintenance
// stages; each callback calls the driver function the workflow called before
// it moved to FE, with the same arguments.  The functions after them keep the
// driver signatures that runSteady, runTransient and the white-box tests use.
// ---------------------------------------------------------------------------

/// Views of maintenance requests for the FE workflow.  They refer to each
/// request's configuration and conservative-phase state and are valid while
/// the requests are.
class ConservativePhaseRequestViews {
public:
  // The workflow changes the referenced state only in functions that take
  // mutable requests; views of const requests go only to functions that
  // take const requests.
  explicit ConservativePhaseRequestViews(
      std::span<const LevelSetMaintenanceRequest> requests)
  {
    configurations_.reserve(requests.size());
    views_.reserve(requests.size());
    for (const auto& request : requests) {
      configurations_.push_back(
          svmp::FE::level_set::ConservativePhaseRequest::Configuration{
              request.configuration->transport,
              request.configuration->volume_cut_request,
              request.configuration->isovalue});
    }
    for (std::size_t index = 0u; index < requests.size(); ++index) {
      auto& runtime = const_cast<LevelSetMaintenanceRuntimeState&>(
          requests[index].runtime);
      views_.push_back(svmp::FE::level_set::ConservativePhaseRequest{
          &configurations_[index],
          {runtime.conservative_phase_initialized,
           runtime.conservative_phase_graph}});
    }
  }

  ConservativePhaseRequestViews(const ConservativePhaseRequestViews&) = delete;
  ConservativePhaseRequestViews& operator=(
      const ConservativePhaseRequestViews&) = delete;

  [[nodiscard]] std::span<svmp::FE::level_set::ConservativePhaseRequest>
  all() noexcept
  {
    return views_;
  }

  [[nodiscard]] svmp::FE::level_set::ConservativePhaseRequest& front() noexcept
  {
    return views_.front();
  }

private:
  std::vector<svmp::FE::level_set::ConservativePhaseRequest::Configuration>
      configurations_{};
  std::vector<svmp::FE::level_set::ConservativePhaseRequest> views_{};
};

/// The two-fluid momentum reconciliation of the driver's maintenance
/// requests, which the Physics function reads through conservative-phase
/// request views.
TwoFluidMomentumReconciliationBatch
buildCurrentTwoFluidMomentumReconciliations(
    application::core::SimulationComponents& sim,
    std::span<const LevelSetMaintenanceRequest> maintenance_requests,
    std::span<const svmp::FE::Real> corrected_solution,
    std::uint64_t corrected_algebraic_revision,
    svmp::FE::Real effective_dt,
    const svmp::MeshComm& comm)
{
  ConservativePhaseRequestViews views(maintenance_requests);
  return svmp::Physics::formulations::navier_stokes::two_fluid::buildCurrentTwoFluidMomentumReconciliations(
      sim,
      views.all(),
      corrected_solution,
      corrected_algebraic_revision,
      effective_dt,
      comm);
}

/// The driver transaction behind a workflow transaction (null for null).
LevelSetMaintenanceGeometryTransaction* driverGeometryTransaction(
    svmp::FE::level_set::ConservativePhaseGeometryTransaction* transaction)
{
  if (transaction == nullptr) {
    return nullptr;
  }
  auto* const driver_transaction =
      dynamic_cast<LevelSetMaintenanceGeometryTransaction*>(transaction);
  if (driver_transaction == nullptr) {
    throw std::logic_error(
        "[svMultiPhysics::Application] Conservative phase geometry transaction was not created by the Application driver.");
  }
  return driver_transaction;
}

/// The workflow host of @p sim: system, history, vertex-field evaluation on
/// the primary mesh (evaluateVertexField) and the wall-aware maintenance
/// context (resolveLevelSetWallAwareMaintenanceContext).
svmp::FE::level_set::ConservativePhaseWorkflowHost
conservativePhaseWorkflowHost(
    application::core::SimulationComponents& sim,
    const ConservativePhaseContactStageCandidate* contact = nullptr)
{
  svmp::FE::level_set::ConservativePhaseWorkflowHost host;
  host.record_schema = svmp::Physics::formulations::navier_stokes::free_surface::conservativePhaseRecordSchema;
  host.fe_system = sim.fe_system.get();
  host.time_history = sim.time_history.get();
  if (sim.fe_system && sim.primary_mesh) {
    host.evaluate_vertex_field =
        [&sim](svmp::FE::FieldId field,
               const svmp::FE::systems::SystemStateView& state,
               std::size_t components,
               std::string_view action) {
          return evaluateVertexField(
              *sim.fe_system,
              *sim.primary_mesh,
              field,
              state,
              components,
              action);
        };
    host.primary_mesh_vertex_count = [&sim] {
      return sim.primary_mesh->n_vertices();
    };
  }
  host.wall_contact_constraints =
      [&sim, contact](svmp::FE::timestepping::TimeHistory& history,
                      svmp::FE::FieldId level_set_field,
                      svmp::FE::Real endpoint_time) {
        static const ConservativePhaseContactStageCandidate empty;
        const auto& stage = contact ? *contact : empty;
        return resolveLevelSetWallAwareMaintenanceContext(
                   sim,
                   history,
                   level_set_field,
                   endpoint_time,
                   stage.stages,
                   stage.constraints)
            .local_constraints;
      };
  return host;
}

/// Adds to @p host the request schedule
/// (canonicalLevelSetMaintenanceRequestSchedule) of the driver's
/// @p requests.
void bindConservativePhaseMaintenance(
    svmp::FE::level_set::ConservativePhaseWorkflowHost& host,
    std::vector<LevelSetMaintenanceRequest>& requests)
{
  host.prospective_request_schedule = [&requests](int completed_step) {
    return canonicalLevelSetMaintenanceRequestSchedule(
        requests,
        LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
        completed_step);
  };
}

svmp::FE::level_set::LevelSetP1PhaseTransportGraph&
requireCurrentConservativePhaseGraph(
    svmp::FE::systems::FESystem& system,
    LevelSetMaintenanceRequest& request,
    bool allow_graph_rebuild = true)
{
  ConservativePhaseRequestViews views(
      std::span<const LevelSetMaintenanceRequest>(&request, 1u));
  return svmp::FE::level_set::requireCurrentConservativePhaseGraph(
      system, views.front(), allow_graph_rebuild);
}

svmp::FE::level_set::LevelSetP1PhaseProjectionResult
projectCurrentConservativePhaseGeometry(
    svmp::FE::systems::FESystem& system,
    LevelSetMaintenanceRequest& request,
    bool allow_graph_rebuild = true)
{
  ConservativePhaseRequestViews views(
      std::span<const LevelSetMaintenanceRequest>(&request, 1u));
  return svmp::FE::level_set::projectCurrentConservativePhaseGeometry(
      system, views.front(), allow_graph_rebuild);
}

void initializeConservativePhaseStates(
    application::core::SimulationComponents& sim,
    std::vector<LevelSetMaintenanceRequest>& requests)
{
  ConservativePhaseRequestViews views(requests);
  svmp::FE::level_set::initializeConservativePhaseStates(
      conservativePhaseWorkflowHost(sim), views.all());
}

std::vector<std::array<svmp::FE::Real, 3>>
sampleConservativePhaseVelocity(
    application::core::SimulationComponents& sim,
    const LevelSetMaintenanceRequest& request,
    const svmp::FE::level_set::LevelSetP1PhaseTransportGraph& graph,
    const svmp::FE::systems::SystemStateView& state)
{
  ConservativePhaseRequestViews views(
      std::span<const LevelSetMaintenanceRequest>(&request, 1u));
  return svmp::FE::level_set::sampleConservativePhaseVelocity(
      conservativePhaseWorkflowHost(sim), views.front(), graph, state);
}

std::vector<std::uint8_t> conservativePhaseContactProtectedNodes(
    const svmp::FE::systems::FESystem& system,
    const LevelSetMaintenanceRequest& request,
    const svmp::FE::level_set::LevelSetP1PhaseTransportGraph& graph,
    std::span<const svmp::FE::level_set::LevelSetWallContactConstraint>
        constraints)
{
  ConservativePhaseRequestViews views(
      std::span<const LevelSetMaintenanceRequest>(&request, 1u));
  return svmp::FE::level_set::conservativePhaseContactProtectedNodes(
      system, views.front(), graph, constraints);
}

bool collectiveConservativePhaseVelocityBitsAgree(
    std::span<const std::array<svmp::FE::Real, 3>> velocity,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::collectiveConservativePhaseVelocityBitsAgree(
      velocity, feCollectiveCommunicator(comm));
}

bool collectiveConservativePhaseCandidateStageSnapshotAgrees(
    const ConservativePhaseCandidateStageSnapshot& stage,
    const svmp::MeshComm& comm)
{
  return svmp::FE::level_set::
      collectiveConservativePhaseCandidateStageSnapshotAgrees(
          stage, feCollectiveCommunicator(comm));
}

std::vector<ConservativePhaseFixedGraphBinding>
captureConservativePhaseFixedGraphBindings(
    const svmp::FE::systems::FESystem& system,
    const std::vector<LevelSetMaintenanceRequest>& requests,
    const svmp::MeshComm& comm)
{
  ConservativePhaseRequestViews views(requests);
  return svmp::FE::level_set::captureConservativePhaseFixedGraphBindings(
      system, views.all(), feCollectiveCommunicator(comm));
}

void requireConservativePhaseFixedGraphBindingsCurrent(
    const svmp::FE::systems::FESystem& system,
    const std::vector<LevelSetMaintenanceRequest>& requests,
    std::span<const ConservativePhaseFixedGraphBinding> bindings,
    const svmp::MeshComm& comm,
    std::string_view phase)
{
  ConservativePhaseRequestViews views(requests);
  svmp::FE::level_set::requireConservativePhaseFixedGraphBindingsCurrent(
      system, views.all(), bindings, feCollectiveCommunicator(comm), phase);
}

ConservativePhaseCandidateStageSnapshot
buildConservativePhaseCandidateStageSnapshot(
    application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    std::vector<LevelSetMaintenanceRequest>& requests,
    std::span<const ConservativePhaseFixedGraphBinding> fixed_graph_bindings,
    const svmp::FE::timestepping::CandidateStageObservation& observation,
    const svmp::MeshComm& comm)
{
  auto host = conservativePhaseWorkflowHost(sim);
  bindConservativePhaseMaintenance(host, requests);
  host.operator_state_fingerprint =
      [&comm](const svmp::FE::backends::GenericVector& state) {
        return collectiveMeshBoundaryStateFingerprint(state, comm);
      };
  ConservativePhaseRequestViews views(requests);
  return svmp::FE::level_set::buildConservativePhaseCandidateStageSnapshot(
      host,
      history,
      views.all(),
      fixed_graph_bindings,
      observation,
      feCollectiveCommunicator(comm));
}

void writeAcceptedConservativePhaseArtifacts(
    const Parameters& params,
    const std::vector<LevelSetMaintenanceRequest>& requests,
    const ConservativePhaseCandidateResult& candidate,
    std::uint64_t accepted_step,
    svmp::FE::Real accepted_time,
    svmp::FE::Real time_step,
    std::uint64_t state_revision,
    const svmp::MeshComm& comm)
{
  const auto& save_results_in_folder =
      params.general_simulation_parameters.save_results_in_folder;
  const std::string results_folder = save_results_in_folder.defined()
      ? save_results_in_folder.value()
      : std::string{};
  ConservativePhaseRequestViews views(requests);
  svmp::FE::level_set::writeAcceptedConservativePhaseArtifacts(
      results_folder,
      views.all(),
      candidate,
      accepted_step,
      accepted_time,
      time_step,
      state_revision,
      feCollectiveCommunicator(comm),
      svmp::Physics::formulations::navier_stokes::free_surface::conservativePhaseRecordSchema);
}

ConservativePhaseGeometryReconciliationResult
reconcileConservativePhaseGeometry(
    application::core::SimulationComponents& sim,
    LevelSetMaintenanceRequest& request,
    const Parameters& params,
    std::span<const svmp::FE::Real> target_active_phase_mass,
    std::vector<svmp::FE::Real>& candidate,
    LevelSetMaintenanceGeometryTransaction& transaction,
    std::span<const std::uint8_t> contact_protected_nodes = {})
{
  ConservativePhaseRequestViews views(
      std::span<const LevelSetMaintenanceRequest>(&request, 1u));
  // The transaction refreshes with the cut-volume requests of its begin,
  // which every caller parses from these parameters.
  (void)params;
  return svmp::FE::level_set::reconcileConservativePhaseGeometry(
      conservativePhaseWorkflowHost(sim),
      views.front(),
      target_active_phase_mass,
      candidate,
      transaction,
      contact_protected_nodes);
}

ConservativePhaseCandidateResult applyConservativePhaseCandidates(
    application::core::SimulationComponents& sim,
    svmp::FE::timestepping::TimeHistory& history,
    std::vector<LevelSetMaintenanceRequest>& requests,
    const Parameters& params,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& refresh_cache,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    ConservativePhaseCandidateStageSnapshot& temporal_stage,
    std::span<const ConservativePhaseFixedGraphBinding>
        fixed_graph_bindings,
    std::uint64_t expected_attempt,
    const ConservativePhaseContactStageBuilder& contact_stage_builder = {},
    const LevelSetMaintenanceStageObserver& observe_stage = {})
{
  ConservativePhaseContactStageCandidate staged_contact;
  auto host = conservativePhaseWorkflowHost(sim, &staged_contact);
  bindConservativePhaseMaintenance(host, requests);
  host.begin_geometry_transaction =
      [&]() -> std::unique_ptr<
                svmp::FE::level_set::ConservativePhaseGeometryTransaction> {
    return std::make_unique<LevelSetMaintenanceGeometryTransaction>(
        sim, lifecycle, refresh_cache, active_cut_requests);
  };
  svmp::FE::level_set::ConservativePhaseContactStageCallback
      contact_stage_callback;
  if (contact_stage_builder) {
    contact_stage_callback =
        [&contact_stage_builder, &staged_contact](
            std::span<const svmp::FE::Real> endpoint_solution,
            svmp::FE::level_set::ConservativePhaseGeometryTransaction*
                transaction) {
          staged_contact = contact_stage_builder(
              endpoint_solution, driverGeometryTransaction(transaction));
        };
  }
  ConservativePhaseRequestViews views(requests);
  return svmp::FE::level_set::applyConservativePhaseCandidates(
      host,
      history,
      views.all(),
      temporal_stage,
      fixed_graph_bindings,
      expected_attempt,
      contact_stage_callback,
      observe_stage);
}

using svmp::FE::systems::ZeroTimeDerivativeIntegrator;

std::uint64_t collectiveConstraintSemanticsKey(
    const svmp::FE::systems::FESystem& system,
    const svmp::MeshComm& comm)
{
  return svmp::FE::systems::collectiveConstraintSemanticsKey(
      system, feCollectiveCommunicator(comm));
}

struct StaticCapillaryPressureCertificate {
  svmp::FE::timestepping::NewtonReport report{};
  std::vector<svmp::FE::Real> certified_solution{};
  // The probed certificate; its results are reached through it.
  std::shared_ptr<svmp::FE::analysis::ConstraintRangeCertificate> certificate{};
};

// The probe is one Newton step on a copy of the candidate.  A monolithic
// (algebraic) advection velocity extension assembles its frozen map, which
// the production solves refresh before a nonlinear solve and keep frozen
// within it.  The probe therefore synchronizes its generated state as those
// solves do, with the Extension participant of the algebraic extensions of
// extension_requests only: at the probe's first accepted nonlinear state
// (the candidate) it refreshes their frozen maps, with PDE extension caches
// of its own, and keeps them frozen for the rest of the probe.  The kernels'
// maps are restored exactly afterwards.  Without an algebraic extension the
// probe has no state synchronization.
StaticCapillaryPressureCertificate
evaluateStaticCapillaryPressureCertificate(
    application::core::SimulationComponents& sim,
    std::span<const svmp::FE::Real> candidate,
    const application::core::StaticCapillaryEquilibriumOptions&
        certificate_options,
    bool initialize_compatible_pressure,
    const std::vector<LevelSetAdvectionVelocityRequest>& extension_requests = {})
{
  if (!sim.fe_system || !sim.backend || !sim.linear_solver ||
      !sim.time_history) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary pressure certificate requires an FE system, backend, linear solver, and time history.");
  }
  if (candidate.empty() ||
      candidate.size() >
          static_cast<std::size_t>(
              std::numeric_limits<svmp::FE::GlobalIndex>::max())) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary pressure certificate received an invalid candidate layout.");
  }

  auto& system = *sim.fe_system;
  const auto comm = activeFESystemCommunicator(system);
  const auto auxiliary_state = system.checkpointAuxiliaryState();
  const auto bordered_state = system.borderedCoupling();
  struct FrozenExtensionMap {
    std::shared_ptr<svmp::FE::level_set::LevelSetVelocityExtensionConstraintKernel>
        kernel{};
    svmp::FE::level_set::LevelSetVelocityExtensionConstraintKernel::
        FrozenMapState state{};
  };
  std::vector<LevelSetAdvectionVelocityRequest> algebraic_extension_requests;
  std::vector<FrozenExtensionMap> frozen_extension_maps;
  for (const auto& request : extension_requests) {
    const auto target =
        system.findFieldByName(request.target_velocity_field_name);
    if (target == svmp::FE::INVALID_FIELD_ID ||
        system.fieldRecord(target).source_kind !=
            svmp::FE::systems::FieldSourceKind::Unknown) {
      continue;
    }
    auto kernel = svmp::FE::level_set::
        findLevelSetVelocityExtensionConstraintKernel(
            system, request.operator_tag, target);
    if (!kernel) {
      continue;
    }
    algebraic_extension_requests.push_back(request);
    auto state = kernel->frozenMapState();
    frozen_extension_maps.push_back(FrozenExtensionMap{
        .kernel = std::move(kernel),
        .state = std::move(state),
    });
  }
  const auto restore_system_state = [&] {
    system.restoreAuxiliaryState(auxiliary_state);
    system.borderedCoupling() = bordered_state;
    for (const auto& frozen : frozen_extension_maps) {
      frozen.kernel->restoreFrozenMapState(frozen.state);
    }
  };

  try {
    // The residual observers the environment switches on, and the probe's
    // own certificate: the deck's range threshold, no environment gates,
    // the initializer on request.
    auto analysis_method =
        svmp::Physics::formulations::navier_stokes::free_surface::newtonAnalysisMethodFromEnvironment();
    analysis_method.constraint_range =
        svmp::FE::analysis::ConstraintRangeMethod{
            .max_range_distance = static_cast<double>(
                certificate_options
                    .pressure_representability_max_relative_distance),
            .initialize_constraint_field = initialize_compatible_pressure,
            .reassemble_each_sample = analysis_method.constraint_range.reassemble_each_sample,
            .record_vocabulary = analysis_method.constraint_range.record_vocabulary};
    const auto analysis =
        svmp::FE::analysis::buildNewtonAnalysisExtensions(
            system, analysis_method);
    auto options = svmp::FE::analysis::constraintRangeProbeOptions(
        "equations", analysis);

    PdeVelocityExtensionCaches probe_pde_extension_caches;
    bool probe_extension_maps_refreshed = false;
    if (!algebraic_extension_requests.empty()) {
      namespace ts = svmp::FE::timestepping;
      using svmp::FE::timestepping::FunctionGeneratedStateParticipant;
      using svmp::FE::timestepping::GeneratedStateRole;
      using svmp::FE::timestepping::GeneratedStateSync;
      // The probe refreshes the frozen rows of the algebraic extensions once,
      // at its first accepted nonlinear state, from the velocity it solved
      // for; it never selects the outer fixed point.
      const auto probe_declaration = [&](ts::GeneratedStatePurpose) {
        ts::GeneratedStateDescriptor descriptor;
        descriptor.enablement = ts::OuterEnablement::Never;
        for (const auto& request : algebraic_extension_requests) {
          const auto source =
              system.findFieldByName(request.source_velocity_field_name);
          if (source != svmp::FE::INVALID_FIELD_ID) {
            descriptor.reads.push_back(
                {.what = {.kind = ts::ResourceKind::Field, .field = source},
                 .version = ts::StateVersion::CurrentTrial});
          }
          descriptor.writes.push_back(
              {.what = {.kind = ts::ResourceKind::FrozenRows,
                        .field = system.findFieldByName(
                            request.target_velocity_field_name),
                        .operator_tag = request.operator_tag},
               .phase = ts::WritePhase::InnerTransaction,
               .residual_defining = true,
               .requires_fresh_residual = true});
        }
        return descriptor;
      };
      const auto probe_plan = ts::compileGeneratedStateSchedule(
          generatedStateScheduleInputs(
              system,
              ts::GeneratedStateSolve::Steady,
              ts::GeneratedStatePurpose::CertificateProbe,
              /*per_step_only=*/false,
              /*overrides=*/{}),
          {{.name = "level_set_advection_velocity",
            .role = GeneratedStateRole::Extension,
            .descriptor =
                probe_declaration(ts::GeneratedStatePurpose::CertificateProbe)}},
          ts::residualGeneratedStateReads(system));
      const auto generated_state =
          std::make_shared<svmp::FE::timestepping::GeneratedStateRegistry>(
              probe_plan.selection.policy);
      generated_state->add(std::make_shared<FunctionGeneratedStateParticipant>(
          "level_set_advection_velocity",
          GeneratedStateRole::Extension,
          FunctionGeneratedStateParticipant::Callbacks{
              .synchronize =
                  [&](const svmp::FE::systems::SystemStateView& state,
                      GeneratedStateSync& sync) {
                    if (probe_extension_maps_refreshed ||
                        sync.point !=
                            svmp::FE::timestepping::NewtonOptions::
                                StateSynchronizationPoint::
                                    AcceptedNonlinearState) {
                      return;
                    }
                    (void)updateLevelSetAdvectionVelocitiesFromState(
                        sim,
                        state,
                        algebraic_extension_requests,
                        /*refresh_frozen_algebraic_map=*/true,
                        &probe_pde_extension_caches);
                    probe_extension_maps_refreshed = true;
                  },
              .describe = probe_declaration}));
      generated_state->bind(options);
    }

    svmp::FE::timestepping::NewtonSolver probe(options);
    svmp::FE::timestepping::NewtonWorkspace workspace;
    probe.allocateWorkspace(system, *sim.backend, workspace);

    const auto history_depth =
        std::max(2, sim.time_history->historyDepth());
    auto history = svmp::FE::timestepping::TimeHistory::allocate(
        *sim.backend,
        static_cast<svmp::FE::GlobalIndex>(candidate.size()),
        history_depth,
        sim.time_history->hasSecondOrderState() ||
            system.temporalOrder() > 1);
    scatterFeOrderedSolution(history.u(), candidate);
    for (int slot = 1; slot <= history.historyDepth(); ++slot) {
      scatterFeOrderedSolution(history.uPrevK(slot), candidate);
    }
    const double dt =
        std::isfinite(sim.time_history->dt()) &&
                sim.time_history->dt() > 0.0
            ? sim.time_history->dt()
            : 1.0;
    history.setTime(sim.time_history->time());
    history.setDt(dt);
    history.setPrevDt(dt);
    history.primeDtHistory(dt);
    history.setStepIndex(sim.time_history->stepIndex());
    history.updateGhosts();

    const auto integrator =
        std::make_shared<const ZeroTimeDerivativeIntegrator>();
    svmp::FE::systems::TransientSystem transient(
        system, integrator);
    auto report = probe.solveStep(
        transient,
        *sim.linear_solver,
        history.time(),
        history,
        workspace);
    auto certified_solution =
        captureFeOrderedVectorCollectively(
            history.u(), comm);
    restore_system_state();
    return StaticCapillaryPressureCertificate{
        .report = std::move(report),
        .certified_solution = std::move(certified_solution),
        .certificate = analysis.constraint_range,
    };
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      restore_system_state();
    } catch (...) {
      std::throw_with_nested(std::runtime_error(
          "[svMultiPhysics::Application] Static capillary pressure certificate failed and could not restore auxiliary solver state."));
    }
    std::rethrow_exception(failure);
  }
}

void zeroHistoryFieldRateSlice(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId field,
    svmp::FE::backends::GenericVector& rate,
    const svmp::MeshComm& comm)
{
  auto values = captureFeOrderedVectorCollectively(
      rate, comm);
  const auto raw_offset = system.fieldDofOffset(field);
  const auto raw_count =
      system.fieldDofHandler(field).getNumDofs();
  if (raw_offset < 0 || raw_count < 0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization found an invalid rate-field layout.");
  }
  const auto offset = static_cast<std::size_t>(raw_offset);
  const auto count = static_cast<std::size_t>(raw_count);
  if (offset > values.size() ||
      count > values.size() - offset) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization rate-field slice exceeds the FE layout.");
  }
  std::fill(
      values.begin() + static_cast<std::ptrdiff_t>(offset),
      values.begin() +
          static_cast<std::ptrdiff_t>(offset + count),
      svmp::FE::Real{0.0});
  scatterFeOrderedSolution(rate, values);
}

std::string staticCapillaryHistoryPublicationTargetLayoutError(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId level_set_field,
    svmp::FE::FieldId pressure_field,
    std::span<const svmp::FE::Real> certified_solution,
    const svmp::FE::timestepping::TimeHistory& history)
{
  if (level_set_field == svmp::FE::INVALID_FIELD_ID ||
      pressure_field == svmp::FE::INVALID_FIELD_ID ||
      level_set_field == pressure_field ||
      history.historyDepth() < 0 ||
      certified_solution.size() !=
          static_cast<std::size_t>(history.u().size())) {
    return "[svMultiPhysics::Application] Static capillary publication received an invalid solution or field layout.";
  }

  for (const auto field : {level_set_field, pressure_field}) {
    const auto raw_field_offset = system.fieldDofOffset(field);
    const auto raw_field_count =
        system.fieldDofHandler(field).getNumDofs();
    if (raw_field_offset < 0 || raw_field_count <= 0) {
      return "[svMultiPhysics::Application] Static capillary publication received an invalid stationary-field layout.";
    }
    const auto field_offset =
        static_cast<std::size_t>(raw_field_offset);
    const auto field_count =
        static_cast<std::size_t>(raw_field_count);
    if (field_offset > certified_solution.size() ||
        field_count >
            certified_solution.size() - field_offset) {
      return "[svMultiPhysics::Application] Static capillary publication stationary-field slice exceeds the FE layout.";
    }
  }

  for (int slot = 1; slot <= history.historyDepth(); ++slot) {
    if (static_cast<std::size_t>(
            history.uPrevK(slot).size()) !=
            certified_solution.size()) {
      return "[svMultiPhysics::Application] Static capillary publication target-history layout differs from the certified solution.";
    }
  }
  if ((history.hasUDotState() &&
       static_cast<std::size_t>(history.uDot().size()) !=
           certified_solution.size()) ||
      (history.hasUDDotState() &&
       static_cast<std::size_t>(history.uDDot().size()) !=
           certified_solution.size())) {
    return "[svMultiPhysics::Application] Static capillary publication rate layout differs from the certified solution.";
  }
  return {};
}

std::string staticCapillaryHistoryPublicationLayoutError(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId level_set_field,
    svmp::FE::FieldId pressure_field,
    std::span<const svmp::FE::Real> certified_solution,
    std::span<const std::vector<svmp::FE::Real>>
        preserved_history,
    const svmp::FE::timestepping::TimeHistory& history)
{
  const auto target_error =
      staticCapillaryHistoryPublicationTargetLayoutError(
          system,
          level_set_field,
          pressure_field,
          certified_solution,
          history);
  if (!target_error.empty()) {
    return target_error;
  }
  if (preserved_history.size() !=
      static_cast<std::size_t>(history.historyDepth())) {
    return "[svMultiPhysics::Application] Static capillary publication preserved-history depth differs from the target history.";
  }
  for (const auto& values : preserved_history) {
    if (values.size() != certified_solution.size()) {
      return "[svMultiPhysics::Application] Static capillary publication preserved-history layout differs from the certified solution.";
    }
  }
  return {};
}

void stageStaticCapillaryHistoryForPublication(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId level_set_field,
    svmp::FE::FieldId pressure_field,
    std::span<const svmp::FE::Real> certified_solution,
    std::span<const std::vector<svmp::FE::Real>>
        preserved_history,
    svmp::FE::timestepping::TimeHistory& history)
{
  const auto layout_error =
      staticCapillaryHistoryPublicationLayoutError(
          system,
          level_set_field,
          pressure_field,
          certified_solution,
          preserved_history,
          history);
  if (!layout_error.empty()) {
    throw std::runtime_error(layout_error);
  }

  const auto comm = activeFESystemCommunicator(system);

  scatterFeOrderedSolution(history.u(), certified_solution);
  for (int slot = 1; slot <= history.historyDepth(); ++slot) {
    auto accepted_history = preserved_history[
        static_cast<std::size_t>(slot - 1)];
    for (const auto field : {level_set_field, pressure_field}) {
      const auto field_offset = static_cast<std::size_t>(
          system.fieldDofOffset(field));
      const auto field_count = static_cast<std::size_t>(
          system.fieldDofHandler(field).getNumDofs());
      std::copy(
          certified_solution.begin() +
              static_cast<std::ptrdiff_t>(field_offset),
          certified_solution.begin() +
              static_cast<std::ptrdiff_t>(
                  field_offset + field_count),
          accepted_history.begin() +
              static_cast<std::ptrdiff_t>(field_offset));
    }
    scatterFeOrderedSolution(
        history.uPrevK(slot), accepted_history);
  }
  if (history.hasUDotState()) {
    for (const auto field : {level_set_field, pressure_field}) {
      zeroHistoryFieldRateSlice(
          system, field, history.uDot(), comm);
    }
  }
  if (history.hasUDDotState()) {
    for (const auto field : {level_set_field, pressure_field}) {
      zeroHistoryFieldRateSlice(
          system, field, history.uDDot(), comm);
    }
  }
  history.updateGhosts();
}

struct StaticCapillaryFunctionalCandidate {
  svmp::FE::level_set::LevelSetVolumeConstrainedEvaluation
      evaluation;
  std::vector<svmp::FE::Real> candidate;
};

// The static cap as the minimizer's problem: two energy components, and
// the three acceptance checks of the certificate probe of the unprojected
// physical-potential load, in this order.
enum StaticCapillaryEnergyComponent : std::size_t {
  kStaticCapillarySurfaceWallEnergy = 0u,
  kStaticCapillaryGravitationalPotentialEnergy = 1u,
};

// The acceptance checks, each named by the probe result it reads: the
// certificate's range distance, the production residual of the probed
// state, and the certificate's constant-field KKT distance.
constexpr std::array<std::string_view, 3> kStaticCapillaryChecks{
    "constraint_range.range_distance",
    "production_residual",
    "constraint_range.constant_field_kkt_distance",
};

svmp::FE::level_set::LevelSetVolumeConstrainedProblem
staticCapillaryEquilibriumProblem(
    const application::core::StaticCapillaryEquilibriumOptions& options)
{
  svmp::FE::level_set::LevelSetVolumeConstrainedProblem problem;
  problem.records = svmp::Physics::formulations::navier_stokes::free_surface::staticCapillaryMinimizerRecords;
  problem.energy_components = {"surface_wall_energy",
                               "gravitational_potential_energy"};
  // The constrained pressure-space certificate.
  svmp::FE::level_set::LevelSetVolumeConstrainedAcceptanceCheck pressure;
  pressure.name = std::string(kStaticCapillaryChecks[0]);
  pressure.limits = {options.pressure_representability_max_residual_norm,
                     options.pressure_representability_max_relative_distance};
  pressure.invalid_state_diagnostic =
      "candidate_evaluator_returned_invalid_pressure_representability_state";
  pressure.unavailable_diagnostic =
      "pressure_representability_unavailable_at_parameter_stationary_geometry";
  pressure.failed_diagnostic =
      "pressure_representability_gate_failed_at_parameter_stationary_geometry";
  // The production residual (always measured with the certificate).
  svmp::FE::level_set::LevelSetVolumeConstrainedAcceptanceCheck equilibrium;
  equilibrium.name = std::string(kStaticCapillaryChecks[1]);
  equilibrium.limits = {options.physical_equilibrium_max_residual_norm};
  equilibrium.failed_diagnostic =
      "physical_equilibrium_residual_gate_failed_at_parameter_stationary_geometry";
  // The constant-pressure KKT certificate, required when the pressure
  // constraints keep the constant mode at zero gravity.
  svmp::FE::level_set::LevelSetVolumeConstrainedAcceptanceCheck kkt;
  kkt.name = std::string(kStaticCapillaryChecks[2]);
  kkt.limits = {options.constant_pressure_kkt_max_residual_norm,
                options.constant_pressure_kkt_max_relative_distance};
  kkt.invalid_state_diagnostic =
      "candidate_evaluator_returned_invalid_constant_pressure_kkt_state";
  kkt.unavailable_diagnostic =
      "constant_pressure_kkt_unavailable_at_parameter_stationary_geometry";
  kkt.failed_diagnostic =
      "constant_pressure_kkt_gate_failed_at_parameter_stationary_geometry";
  problem.acceptance_checks = {std::move(pressure), std::move(equilibrium),
                               std::move(kkt)};
  problem.forbidden_substitution_evaluation_diagnostic =
      "candidate_evaluator_projected_production_force";
  problem.forbidden_substitution_diagnostic =
      "production_force_projection_is_forbidden";
  return problem;
}

// The value of the acceptance check @p id on a candidate, from the
// evidence of its certificate probe, or unmeasured (a functional trial,
// @p evidence null).
svmp::FE::level_set::LevelSetVolumeConstrainedCheckValue
staticCapillaryCheckValue(
    std::string_view id,
    const svmp::FE::analysis::ConstraintRangeProbeEvidence* evidence)
{
  using svmp::FE::Real;
  constexpr auto nan = std::numeric_limits<Real>::quiet_NaN();
  svmp::FE::level_set::LevelSetVolumeConstrainedCheckValue value;
  if (id == kStaticCapillaryChecks[0]) {
    value.converged = false;
    value.values = {nan, nan};
    if (evidence != nullptr) {
      value.available = evidence->range_available;
      value.converged = evidence->range_converged;
      value.breakdown = evidence->range_breakdown;
      value.values = {static_cast<Real>(evidence->range_residual_norm),
                      static_cast<Real>(evidence->range_relative_distance)};
    }
  } else if (id == kStaticCapillaryChecks[1]) {
    value.available = true;
    value.values = {nan};
    if (evidence != nullptr) {
      value.values = {static_cast<Real>(evidence->production_residual_norm)};
    }
  } else if (id == kStaticCapillaryChecks[2]) {
    value.values = {nan, nan};
    if (evidence != nullptr) {
      value.required = evidence->constant_field_kkt_required;
      value.available = evidence->constant_field_kkt_available;
      value.values = {
          static_cast<Real>(evidence->constant_field_kkt_residual_norm),
          static_cast<Real>(evidence->constant_field_kkt_relative_distance)};
    }
  } else {
    throw std::logic_error(
        "[svMultiPhysics::Application] Static capillary acceptance check '" +
        std::string(id) + "' is not a check of the certificate probe.");
  }
  return value;
}

// The values of the acceptance checks of a candidate, in the problem's
// order (staticCapillaryCheckValue).
std::vector<svmp::FE::level_set::LevelSetVolumeConstrainedCheckValue>
staticCapillaryCheckValues(
    const svmp::FE::analysis::ConstraintRangeProbeEvidence* evidence)
{
  std::vector<svmp::FE::level_set::LevelSetVolumeConstrainedCheckValue>
      values;
  values.reserve(kStaticCapillaryChecks.size());
  for (const auto id : kStaticCapillaryChecks) {
    values.push_back(staticCapillaryCheckValue(id, evidence));
  }
  return values;
}

// The certificate evidence of the accepted candidate on the static-capillary
// record line, under the record's labels, which qualification scripts parse:
// the constant-pressure fit and its comparison with the minimizer's
// multiplier, the pressure range certificate, the production residual and
// the constant-pressure KKT.
void writeStaticCapillaryCertificateEvidence(
    std::ostream& stream,
    const svmp::FE::analysis::ConstraintRangeProbeEvidence& certified,
    svmp::FE::Real final_volume_multiplier)
{
  const bool multiplier_comparison_available =
      certified.constant_field_kkt_available &&
      certified.constant_field_kkt_required;
  stream
      << " constant_pressure_jump="
      << certified.constant_field_jump
      << " constant_pressure_volume_multiplier="
      << certified.constant_field_multiplier
      << " parameter_to_physical_multiplier_comparison_available="
      << (multiplier_comparison_available ? 1 : 0)
      << " parameter_to_physical_multiplier_difference="
      << (multiplier_comparison_available
              ? final_volume_multiplier -
                    certified.constant_field_multiplier
              : std::numeric_limits<double>::quiet_NaN())
      << " pressure_representability_available="
      << (certified.range_available ? 1 : 0)
      << " pressure_representability_converged="
      << (certified.range_converged ? 1 : 0)
      << " pressure_representability_breakdown="
      << (certified.range_breakdown ? 1 : 0)
      << " pressure_representability_residual_norm="
      << certified.range_residual_norm
      << " pressure_representability_relative_distance="
      << certified.range_relative_distance
      << " production_residual_norm="
      << certified.production_residual_norm
      << " constant_pressure_kkt_required="
      << (certified.constant_field_kkt_required ? 1 : 0)
      << " constant_pressure_kkt_available="
      << (certified.constant_field_kkt_available ? 1 : 0)
      << " constant_pressure_kkt_residual_norm="
      << certified.constant_field_kkt_residual_norm
      << " constant_pressure_kkt_relative_distance="
      << certified.constant_field_kkt_relative_distance;
}

// One energy component of the minimizer's result (NaN before the initial
// candidate is evaluated).
svmp::FE::Real staticCapillaryEnergy(
    std::span<const svmp::FE::Real> components,
    StaticCapillaryEnergyComponent component)
{
  return component < components.size()
             ? components[component]
             : std::numeric_limits<svmp::FE::Real>::quiet_NaN();
}

StaticCapillaryFunctionalCandidate
evaluateStaticCapillaryFunctionalCandidate(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    const LevelSetMaintenanceRequest& request,
    const svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalDeclaration&
        declaration,
    std::span<const svmp::FE::Real> baseline,
    LevelSetMaintenanceGeometryTransaction& transaction,
    std::span<const svmp::FE::Real> coefficients,
    svmp::FE::level_set::LevelSetVolumeConstrainedEvaluationPurpose purpose)
{
  StaticCapillaryFunctionalCandidate result;
  auto& evaluation = result.evaluation;
  auto& candidate = result.candidate;
  auto& system = *sim.fe_system;
  auto& history = *sim.time_history;
  const auto comm = activeFESystemCommunicator(system);
  const auto level_set_field = declaration.level_set_field;
  const auto marker = declaration.interface_marker;
  const auto raw_field_offset = system.fieldDofOffset(level_set_field);
  const auto raw_field_count =
      system.fieldDofHandler(level_set_field).getNumDofs();
  const auto field_offset = static_cast<std::size_t>(raw_field_offset);
  const auto field_count = static_cast<std::size_t>(raw_field_count);
  const double constraint_dt =
      std::isfinite(history.dt()) && history.dt() > 0.0
          ? history.dt()
          : 1.0;

  if (globalAnyBool(coefficients.size() != field_count, comm)) {
    evaluation.diagnostic =
        "candidate_level_set_coefficient_count_mismatch";
    return result;
  }
  (void)collectiveLevelSetMaintenanceAlgebraicRevision(
      coefficients, comm);

  candidate.assign(baseline.begin(), baseline.end());
  std::copy(
      coefficients.begin(),
      coefficients.end(),
      candidate.begin() + static_cast<std::ptrdiff_t>(field_offset));
  std::optional<std::uint64_t> previous_constraint_key;
  std::uint64_t constraint_key = 0u;
  ActiveCutContextRefreshReport refresh_report;
  bool fixed_point_reached = false;
  constexpr int maximum_projection_passes = 4;
  for (int pass = 0; pass < maximum_projection_passes; ++pass) {
    refresh_report = transaction.refresh(
        params,
        candidate,
        purpose ==
                    svmp::FE::level_set::
                        LevelSetVolumeConstrainedEvaluationPurpose::
                            AcceptanceCertificate &&
                pass == 0);
    if (refresh_report.topology_key == 0u) {
      evaluation.diagnostic =
          "candidate_cut_topology_key_unavailable";
      return result;
    }
    system.updateConstraints(history.time(), constraint_dt);
    constraint_key = collectiveConstraintSemanticsKey(system, comm);
    auto projected = candidate;
    system.constraints().distribute(projected);
    const bool projected_values_finite = std::all_of(
        projected.begin(), projected.end(), [](svmp::FE::Real value) {
          return std::isfinite(value);
        });
    if (globalAnyBool(!projected_values_finite, comm)) {
      evaluation.diagnostic =
          "candidate_constraint_projection_is_nonfinite";
      return result;
    }
    const auto projection_change =
        globalMaxAbsDifference(candidate, projected, comm);
    candidate = std::move(projected);
    if (pass > 0 && previous_constraint_key.has_value() &&
        *previous_constraint_key == constraint_key &&
        projection_change == 0.0) {
      fixed_point_reached = true;
      break;
    }
    previous_constraint_key = constraint_key;
  }
  if (!fixed_point_reached) {
    evaluation.diagnostic =
        "candidate_constraint_geometry_fixed_point_failed";
    return result;
  }

  auto states = currentAcceptedFunctionalLayouts(sim);
  // D49 step E4: the volume and the energies are the declared functionals
  // of the interface (measured 0-forms, exact reduction) on the candidate:
  // the liquid volume, the liquid-gas surface energy plus the Young energy
  // of the walls (one form), and the gravitational energy.
  const std::array<std::vector<std::string_view>, 3> declared_quantities{{
      {"liquid_volume"},
      {"liquid_gas_surface_energy", "young_wall_energy"},
      {"gravitational_energy"}}};
  const auto declared_values = evaluateDeclaredFreeSurfaceFunctionals(
      sim, marker, declared_quantities, candidate, history.time(), history.dt());
  if (!declared_values.has_value()) {
    evaluation.diagnostic =
        "candidate_declared_functional_unavailable";
    return result;
  }
  const bool local_functional_available =
      states.size() == 1u &&
      states.front().interface_marker == marker;
  if (globalAnyBool(!local_functional_available, comm)) {
    evaluation.diagnostic =
        "candidate_authoritative_functional_unavailable";
    return result;
  }
  const auto& state = states.front();
  const auto volume = (*declared_values)[0];
  const auto energy = (*declared_values)[1];
  const auto gravitational_energy = (*declared_values)[2];
  const bool local_functional_valid =
      std::isfinite(energy) && std::isfinite(gravitational_energy) &&
      std::isfinite(energy + gravitational_energy) &&
      std::isfinite(volume) && volume >= svmp::FE::Real{0.0};
  if (globalAnyBool(!local_functional_valid, comm)) {
    evaluation.diagnostic =
        "candidate_authoritative_functional_is_nonfinite";
    return result;
  }
  const auto [minimum_snapshot_revision, maximum_snapshot_revision] =
      globalMinMaxUint64(
          state.geometry_revision.snapshot_revision_key, comm);
  const bool functional_decision_data_identical =
      minimum_snapshot_revision == maximum_snapshot_revision &&
      globalMinDouble(static_cast<double>(energy), comm) ==
          globalMaxDouble(static_cast<double>(energy), comm) &&
      globalMinDouble(static_cast<double>(gravitational_energy), comm) ==
          globalMaxDouble(static_cast<double>(gravitational_energy), comm) &&
      globalMinDouble(static_cast<double>(volume), comm) ==
          globalMaxDouble(static_cast<double>(volume), comm);
  if (!functional_decision_data_identical) {
    evaluation.diagnostic =
        "candidate_functional_decision_data_differs_across_communicator";
    return result;
  }

  evaluation.success = true;
  evaluation.snapshot_revision_key =
      state.geometry_revision.snapshot_revision_key;
  evaluation.cut_topology_key = refresh_report.topology_key;
  evaluation.constraint_semantics_key = constraint_key;
  evaluation.energy_components = {energy, gravitational_energy};
  evaluation.active_measure = volume;
  // Difference gradients: the functional supplies no derivatives (the
  // kinematic-area-gradient producer of exact derivatives was retired with
  // decision D48).
  evaluation.functional_derivatives_available = false;
  evaluation.checks = staticCapillaryCheckValues(nullptr);
  evaluation.forbidden_substitution_applied = false;
  evaluation.diagnostic = "functional_trial_available";
  return result;
}

void appendStaticCapillaryFailureState(
    std::ostream& stream,
    const svmp::FE::level_set::LevelSetVolumeConstrainedFailureState& state)
{
  using Status =
      svmp::FE::level_set::LevelSetVolumeConstrainedFailureStateStatus;
  constexpr auto capacity =
      svmp::FE::level_set::
          kLevelSetVolumeConstrainedFailureStateCoefficientCapacity;

  bool recognized_status = true;
  const char* status_name = "invalid_record";
  switch (state.status) {
  case Status::NotApplicable:
    status_name = "not_applicable";
    break;
  case Status::Available:
    status_name = "available";
    break;
  case Status::CapacityExceeded:
    status_name = "capacity_exceeded";
    break;
  case Status::RecordingFailed:
    status_name = "recording_failed";
    break;
  default:
    recognized_status = false;
    break;
  }

  bool available_record_valid = false;
  if (state.status == Status::Available) {
    const bool shape_valid =
        state.coefficient_count <= capacity &&
        state.active_coefficient_count <= capacity &&
        state.coefficients.size() == state.coefficient_count &&
        state.active_coefficient_indices.size() ==
            state.active_coefficient_count &&
        state.energy_gradient.size() == state.active_coefficient_count &&
        state.volume_gradient.size() == state.active_coefficient_count &&
        state.direction.size() == state.active_coefficient_count;
    if (shape_valid) {
      const auto finite_values = [](const auto& values) {
        return std::all_of(
            values.begin(), values.end(), [](const auto value) {
              return std::isfinite(value);
            });
      };
      const bool finite =
          std::isfinite(state.current_merit) &&
          std::isfinite(state.merit_penalty) &&
          finite_values(state.coefficients) &&
          finite_values(state.energy_gradient) &&
          finite_values(state.volume_gradient) &&
          finite_values(state.direction);
      bool indices_valid = true;
      for (std::size_t active = 0u;
           finite && active < state.active_coefficient_indices.size();
           ++active) {
        const auto coefficient = state.active_coefficient_indices[active];
        if (coefficient >= state.coefficient_count ||
            (active > 0u &&
             coefficient <= state.active_coefficient_indices[active - 1u])) {
          indices_valid = false;
          break;
        }
      }
      available_record_valid = finite && indices_valid;
    }
    if (!available_record_valid) {
      status_name = "invalid_record";
    }
  } else if (!recognized_status) {
    status_name = "invalid_record";
  }

  std::ostringstream formatted;
  formatted.imbue(std::locale::classic());
  formatted << std::setprecision(
      std::numeric_limits<svmp::FE::Real>::max_digits10);
  formatted
      << " line_search_failure_state_summary={status=" << status_name
      << ",coefficient_count=" << state.coefficient_count
      << ",active_count=" << state.active_coefficient_count
      << ",capacity=" << capacity
      << ",accepted_iteration_index=" << state.accepted_iteration_index
      << ",snapshot_revision_key=" << state.snapshot_revision_key
      << ",cut_topology_key=" << state.cut_topology_key
      << ",constraint_semantics_key=" << state.constraint_semantics_key
      << ",current_merit=" << state.current_merit
      << ",merit_penalty=" << state.merit_penalty << "}";
  if (available_record_valid) {
    for (std::size_t index = 0u;
         index < state.coefficients.size();
         ++index) {
      formatted
          << " line_search_failure_coefficient={index=" << index
          << ",value=" << state.coefficients[index] << "}";
    }
    for (std::size_t active = 0u;
         active < state.active_coefficient_indices.size();
         ++active) {
      formatted
          << " line_search_failure_active={index=" << active
          << ",coefficient_index="
          << state.active_coefficient_indices[active]
          << ",energy_gradient=" << state.energy_gradient[active]
          << ",volume_gradient=" << state.volume_gradient[active]
          << ",direction=" << state.direction[active] << "}";
    }
  }
  stream << formatted.str();
}

// extension_requests: the advection velocity extensions of the solve; the
// acceptance certificate's probe refreshes the frozen maps of the algebraic
// ones (evaluateStaticCapillaryPressureCertificate).
bool initializeDiscreteStaticCapillaryEquilibrium(
    application::core::SimulationComponents& sim,
    const Parameters& params,
    std::vector<LevelSetMaintenanceRequest>& requests,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& refresh_cache,
    const std::vector<LevelSetAdvectionVelocityRequest>& extension_requests = {})
{
  const auto enabled_count = static_cast<std::size_t>(std::count_if(
      requests.begin(), requests.end(), [](const auto& request) {
        return request.configuration->static_capillary_equilibrium_enabled &&
               !request.runtime.static_capillary_equilibrium_initialized;
      }));
  if (enabled_count == 0u) {
    return false;
  }
  if (enabled_count != 1u || !sim.fe_system || !sim.primary_mesh ||
      !sim.time_history || !sim.backend || !sim.linear_solver) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization currently requires exactly one enabled level-set request and a complete FE solve context.");
  }
  const auto active_requests = activeCutVolumeRequests(params);
  if (active_requests.size() != 1u) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization currently requires exactly one authoritative active cut-volume request.");
  }

  auto request_it = std::find_if(
      requests.begin(), requests.end(), [](const auto& request) {
        return request.configuration->static_capillary_equilibrium_enabled &&
               !request.runtime.static_capillary_equilibrium_initialized;
      });
  auto& request = *request_it;
  if (!request.configuration->volume_cut_request.has_value()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires a matching authoritative cut-volume request.");
  }

  auto& system = *sim.fe_system;
  auto& history = *sim.time_history;
  const auto comm = activeFESystemCommunicator(system);
  const auto level_set_field =
      system.findFieldByName(request.configuration->transport.level_set.field_name);
  if (level_set_field == svmp::FE::INVALID_FIELD_ID) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization could not resolve level-set field '" +
        request.configuration->transport.level_set.field_name + "'.");
  }
  const auto marker =
      generatedCutContextMarkerForMaintenance(system, request);
  if (globalAnyBool(!marker.has_value(), comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization could not resolve its authoritative interface marker.");
  }

  const auto declarations =
      svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(system).functionalDeclarations();
  const bool local_declaration_matches =
      declarations.size() == 1u &&
      declarations.front().interface_marker == *marker &&
      declarations.front().level_set_field == level_set_field &&
      declarations.front().geometry_domain_id ==
          request.configuration->volume_cut_request->domain_id &&
      declarations.front().parameters.active_side ==
          cutIntegrationSide(
              request.configuration->volume_cut_request->active_side) &&
      declarations.front().parameters.surface_tension >
          svmp::FE::Real{0.0} &&
      declarations.front().capillary_balance_method ==
          svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
              DiscreteEnergyVolumeStationarity &&
      declarations.front().capillary_balance_qualification ==
          svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
              PrerequisiteOnly;
  if (globalAnyBool(!local_declaration_matches, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires one matching positive-tension, active-side-consistent, prerequisite-only discrete-energy free-surface declaration.");
  }
  const auto& declaration = declarations.front();

  const auto declaration_content_key =
      acceptedFunctionalDeclarationContentKey(declaration);
  const auto [minimum_declaration_content_key,
              maximum_declaration_content_key] =
      globalMinMaxUint64(declaration_content_key, comm);
  if (minimum_declaration_content_key !=
      maximum_declaration_content_key) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization free-surface declaration content differs across the FE communicator.");
  }

  const bool local_body_force_contract_incomplete =
      !declaration.active_volume_energy_parameters.has_value() ||
      !declaration.static_conservative_body_force_complete;
  if (globalAnyBool(local_body_force_contract_incomplete, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires an active-volume energy declaration whose gravitational acceleration is the complete velocity-independent body acceleration in the production static momentum residual.");
  }
  const bool gravitational_acceleration_is_zero =
      std::all_of(
          declaration.active_volume_energy_parameters
              ->gravitational_acceleration.begin(),
          declaration.active_volume_energy_parameters
              ->gravitational_acceleration.end(),
          [](svmp::FE::Real value) {
            return value == svmp::FE::Real{0.0};
          });

  const auto baseline =
      captureFeOrderedVectorCollectively(
          history.u(), comm);
  const bool local_velocity_field_declared =
      declaration.velocity_field != svmp::FE::INVALID_FIELD_ID;
  if (globalMinDouble(
          local_velocity_field_declared ? 1.0 : 0.0, comm) !=
      globalMaxDouble(
          local_velocity_field_declared ? 1.0 : 0.0, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization velocity-field availability differs across the FE communicator.");
  }
  if (!local_velocity_field_declared) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires a declared velocity field so the zero-static-state preflight cannot be bypassed.");
  }

  svmp::FE::GlobalIndex raw_velocity_offset{-1};
  svmp::FE::GlobalIndex raw_velocity_count{0};
  std::string velocity_field_name;
  bool local_velocity_metadata_valid = false;
  try {
    const auto unknown_fields =
        system.unknownFieldIdsInDofMapOrder();
    const auto velocity_is_unknown =
        std::find(
            unknown_fields.begin(),
            unknown_fields.end(),
            declaration.velocity_field) != unknown_fields.end();
    if (velocity_is_unknown) {
      const auto& velocity_record =
          system.fieldRecord(declaration.velocity_field);
      const auto& velocity_dofs =
          system.fieldDofHandler(declaration.velocity_field);
      raw_velocity_offset =
          system.fieldDofOffset(declaration.velocity_field);
      raw_velocity_count = velocity_dofs.getNumDofs();
      const int dimension = system.meshAccess().dimension();
      local_velocity_metadata_valid =
          dimension >= 1 && dimension <= 3 &&
          velocity_record.id == declaration.velocity_field &&
          velocity_record.scope ==
              svmp::FE::systems::FieldScope::VolumeCell &&
          velocity_record.space != nullptr &&
          velocity_record.components >= dimension &&
          velocity_record.space->value_dimension() >= dimension &&
          raw_velocity_offset >= 0 && raw_velocity_count > 0;
      velocity_field_name = velocity_record.name;
    }
  } catch (...) {
    local_velocity_metadata_valid = false;
  }
  if (globalAnyBool(!local_velocity_metadata_valid, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires its declared velocity field to be a registered, finalized, dimension-compatible unknown vector volume field on every rank.");
  }
  {
    const bool local_velocity_layout_valid =
        raw_velocity_offset >= 0 && raw_velocity_count > 0 &&
        static_cast<std::size_t>(raw_velocity_offset) <= baseline.size() &&
        static_cast<std::size_t>(raw_velocity_count) <=
            baseline.size() -
                static_cast<std::size_t>(raw_velocity_offset);
    if (globalAnyBool(!local_velocity_layout_valid, comm)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Static capillary initialization found an invalid declared velocity-field layout.");
    }
    const auto velocity_begin =
        baseline.begin() +
        static_cast<std::ptrdiff_t>(raw_velocity_offset);
    const auto velocity_end =
        velocity_begin +
        static_cast<std::ptrdiff_t>(raw_velocity_count);
    const bool local_velocity_is_static =
        std::all_of(velocity_begin, velocity_end, [](svmp::FE::Real value) {
          return std::isfinite(value) &&
                 value == svmp::FE::Real{0.0};
        });
    if (globalAnyBool(!local_velocity_is_static, comm)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Static capillary initialization requires an exactly zero finite current velocity field because the current discrete minimizer and physical certificate omit kinetic, inertial, advective, and viscous contributions; field '" +
          velocity_field_name + "'.");
    }
  }

  const auto initial_states =
      currentAcceptedFunctionalLayouts(sim);
  const bool local_initial_functional_available =
      initial_states.size() == 1u &&
      initial_states.front().interface_marker == *marker;
  if (globalAnyBool(
          !local_initial_functional_available, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization could not evaluate its initial authoritative functional.");
  }
  // D49 step E4: the target is the declared liquid volume of the initial
  // geometry (a measured 0-form that reads no field).
  const std::array<std::vector<std::string_view>, 1> volume_quantity{{
      {"liquid_volume"}}};
  const auto declared_volume = evaluateDeclaredFreeSurfaceFunctionals(
      sim, *marker, volume_quantity, {}, history.time(), history.dt());
  if (!declared_volume.has_value()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires the declared liquid volume free_surface." +
        std::to_string(*marker) +
        ".liquid_volume of its interface; the minimizer reads the functionals the formulation declares.");
  }
  const auto target_volume = declared_volume->front();
  const bool local_target_volume_valid =
      std::isfinite(target_volume) &&
      target_volume > svmp::FE::Real{0.0};
  if (globalAnyBool(!local_target_volume_valid, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization requires a finite positive initial liquid volume.");
  }
  if (globalMinDouble(
          static_cast<double>(target_volume), comm) !=
      globalMaxDouble(
          static_cast<double>(target_volume), comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization target volume differs across the FE communicator.");
  }
  request.runtime.measured_static_capillary_target =
      target_volume;
  const auto capillary_options = effectiveStaticCapillaryEquilibriumOptions(request);

  const auto raw_field_offset =
      system.fieldDofOffset(level_set_field);
  const auto raw_field_count =
      system.fieldDofHandler(level_set_field).getNumDofs();
  if (globalAnyBool(
          raw_field_offset < 0 || raw_field_count <= 0,
          comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization found an invalid level-set coefficient layout.");
  }
  const auto field_offset =
      static_cast<std::size_t>(raw_field_offset);
  const auto field_count =
      static_cast<std::size_t>(raw_field_count);
  const bool local_field_layout_valid =
      field_offset <= baseline.size() &&
      field_count <= baseline.size() - field_offset;
  if (globalAnyBool(!local_field_layout_valid, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization level-set coefficients exceed the FE solution layout.");
  }

  std::vector<svmp::FE::Real> parameters(
      baseline.begin() +
          static_cast<std::ptrdiff_t>(field_offset),
      baseline.begin() +
          static_cast<std::ptrdiff_t>(
              field_offset + field_count));
  (void)collectiveLevelSetMaintenanceAlgebraicRevision(
      parameters, comm);

  const auto [minimum_field_count, maximum_field_count] =
      globalMinMaxUint64(
          static_cast<std::uint64_t>(field_count), comm);
  if (minimum_field_count != maximum_field_count) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization level-set coefficient count differs across the FE communicator.");
  }

  // The difference gradients stay in the initial cut-topology epoch and keep
  // the authoritative cut-cell support of the interface.
  std::vector<std::size_t> local_active_parameters;
  bool local_active_support_invalid = false;
  try {
    const auto* cut_context = system.cutIntegrationContext();
    if (cut_context == nullptr ||
        !cut_context->hasLevelSetGeometrySnapshotForMarker(*marker)) {
      local_active_support_invalid = true;
    } else {
      const auto bound_revision =
          cut_context->levelSetGeometrySnapshotRevisionForMarker(
              *marker);
      const auto& snapshots =
          cut_context->levelSetGeometrySnapshots();
      const auto snapshot = std::find_if(
          snapshots.begin(), snapshots.end(),
          [&](const auto& candidate) {
            return candidate != nullptr &&
                   candidate->revision().interface_marker == *marker &&
                   candidate->revision().snapshot_revision_key ==
                       bound_revision;
          });
      if (snapshot == snapshots.end()) {
        local_active_support_invalid = true;
      } else {
        const auto& field_dofs =
            system.fieldDofHandler(level_set_field);
        for (const auto cell :
             (*snapshot)->interfaceDomain().cutCells()) {
          for (const auto dof : field_dofs.getCellDofs(cell)) {
            if (dof < 0 ||
                static_cast<std::uint64_t>(dof) >=
                    static_cast<std::uint64_t>(field_count)) {
              local_active_support_invalid = true;
              continue;
            }
            local_active_parameters.push_back(
                static_cast<std::size_t>(dof));
          }
        }
      }
    }
  } catch (...) {
    local_active_support_invalid = true;
  }
  if (globalAnyBool(local_active_support_invalid, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization could not resolve its active level-set support on every FE communicator rank.");
  }
  auto active_parameters = communicatorWideIndexUnion(
      std::move(local_active_parameters),
      field_count,
      comm,
      "Static capillary active level-set support");
  if (active_parameters.empty()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary initialization authoritative interface has no active level-set coefficients.");
  }

  LevelSetMaintenanceGeometryTransaction transaction(
      sim,
      lifecycle,
      refresh_cache,
      active_requests);
  auto minimization_options =
      capillary_options;
  minimization_options.allow_topology_epoch_transitions = false;
  // The solution and the evidence of the last certificate probe; when the
  // minimizer succeeds, those of the candidate it accepted.
  std::vector<svmp::FE::Real> certified_solution;
  svmp::FE::analysis::ConstraintRangeProbeEvidence certified{};
  const auto evaluator =
      [&](std::span<const svmp::FE::Real> coefficients,
          svmp::FE::level_set::
              LevelSetVolumeConstrainedEvaluationPurpose purpose) {
        auto functional = evaluateStaticCapillaryFunctionalCandidate(
            sim,
            params,
            request,
            declaration,
            baseline,
            transaction,
            coefficients,
            purpose);
        auto evaluation = std::move(functional.evaluation);
        if (!evaluation.success) {
          return evaluation;
        }
        auto candidate = std::move(functional.candidate);
        const auto constraint_key =
            evaluation.constraint_semantics_key;

        if (purpose ==
            svmp::FE::level_set::
                LevelSetVolumeConstrainedEvaluationPurpose::
                    AcceptanceCertificate) {
          auto certificate =
              evaluateStaticCapillaryPressureCertificate(
                  sim,
                  candidate,
                  capillary_options,
                  /*initialize_compatible_pressure=*/true,
                  extension_requests);
          const auto& report = certificate.report;
          const auto post_certificate_constraint_key =
              collectiveConstraintSemanticsKey(system, comm);
          if (post_certificate_constraint_key !=
              constraint_key) {
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_changed_constraint_semantics";
            return evaluation;
          }
          const bool local_certified_solution_valid =
              certificate.certified_solution.size() == candidate.size() &&
              std::all_of(
                  certificate.certified_solution.begin(),
                  certificate.certified_solution.end(),
                  [](svmp::FE::Real value) {
                    return std::isfinite(value);
                  });
          if (globalAnyBool(
                  !local_certified_solution_valid, comm)) {
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_solution_is_invalid";
            return evaluation;
          }
          // The certificate checks that its evidence is finite and the
          // same on every rank; a constant pressure is a physical mode of
          // the static cap at zero gravity.
          const auto evidence = certificate.certificate->probeEvidence(
              report,
              system,
              /*constant_field_is_physical=*/gravitational_acceleration_is_zero,
              /*distinct_field=*/level_set_field);
          using Defect =
              svmp::FE::analysis::ConstraintRangeProbeEvidence::Defect;
          switch (evidence.defect) {
          case Defect::None:
            break;
          case Defect::ProductionResidualNonfinite:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_production_residual_is_nonfinite";
            return evaluation;
          case Defect::ProductionResidualDiffersAcrossRanks:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_production_residual_differs_across_communicator";
            return evaluation;
          case Defect::ConstantFieldKktNonfinite:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_constant_kkt_scalar_is_nonfinite";
            return evaluation;
          case Defect::ConstraintFieldInvalid:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_field_is_invalid";
            return evaluation;
          case Defect::RangeNonfinite:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_representability_scalar_is_nonfinite";
            return evaluation;
          case Defect::AvailabilityDiffersAcrossRanks:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_availability_differs_across_communicator";
            return evaluation;
          case Defect::RangeDiffersAcrossRanks:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_representability_scalars_differ_across_communicator";
            return evaluation;
          case Defect::ConstantFieldKktDiffersAcrossRanks:
            evaluation.success = false;
            evaluation.diagnostic =
                "pressure_certificate_constant_kkt_scalars_differ_across_communicator";
            return evaluation;
          }
          evaluation.checks = staticCapillaryCheckValues(&evidence);
          evaluation.diagnostic =
              evidence.range_available
                  ? "acceptance_certificate_available"
                  : "acceptance_certificate_pressure_unavailable:" +
                        evidence.range_reason;
          certified = evidence;
          certified_solution =
              std::move(certificate.certified_solution);
        }
        return evaluation;
      };

  std::vector<svmp::FE::Real> accepted_parameters;
  svmp::FE::level_set::LevelSetVolumeConstrainedMinimizerResult result;
  try {
    result =
        svmp::FE::level_set::
            minimizeLevelSetVolumeConstrained(
                minimization_options,
                staticCapillaryEquilibriumProblem(minimization_options),
                parameters,
                active_parameters,
                evaluator,
                accepted_parameters);
  } catch (...) {
    transaction.rollback();
    throw;
  }
  const bool local_prepublication_result_valid =
      result.success &&
      result.converged &&
      result.accepted_coefficients_assigned &&
      accepted_parameters.size() == field_count &&
      certified_solution.size() == baseline.size() &&
      certified.constraint_field != svmp::FE::INVALID_FIELD_ID &&
      certified.constraint_field != level_set_field &&
      (!certified.constant_field_kkt_required ||
       (certified.constant_field_kkt_available &&
        std::isfinite(certified.constant_field_jump) &&
        std::isfinite(certified.constant_field_multiplier)));
  if (globalAnyBool(
          !local_prepublication_result_valid, comm)) {
    transaction.rollback();
    const auto line_search_phase_name =
        [](svmp::FE::level_set::LevelSetVolumeConstrainedLineSearchPhase
               phase) {
          using Phase = svmp::FE::level_set::
              LevelSetVolumeConstrainedLineSearchPhase;
          switch (phase) {
          case Phase::Trial:
            return "trial";
          case Phase::DeferredReproduction:
            return "deferred_reproduction";
          }
          return "unknown";
        };
    const auto line_search_disposition_name =
        [](svmp::FE::level_set::
               LevelSetVolumeConstrainedLineSearchDisposition disposition) {
          using Disposition = svmp::FE::level_set::
              LevelSetVolumeConstrainedLineSearchDisposition;
          switch (disposition) {
          case Disposition::UnavailableOrForbidden:
            return "unavailable_or_forbidden";
          case Disposition::TopologyRejected:
            return "topology_rejected";
          case Disposition::ConstraintRejected:
            return "constraint_rejected";
          case Disposition::Deferred:
            return "deferred";
          case Disposition::SameTopologyMeritRejected:
            return "same_topology_merit_rejected";
          case Disposition::ArmijoAccepted:
            return "armijo_accepted";
          case Disposition::DerivativeResolutionAccepted:
            return "derivative_resolution_accepted";
          case Disposition::ReproductionAccepted:
            return "reproduction_accepted";
          case Disposition::ReproductionRejected:
            return "reproduction_rejected";
          }
          return "unknown";
        };
    std::ostringstream message;
    message
        << "[svMultiPhysics::Application] Static capillary initialization failed before publication: "
        << result.diagnostic
        << " active_coefficients=" << active_parameters.size()
        << " iterations=" << result.iterations
        << " functional_evaluations=" << result.functional_evaluations
        << " finite_difference_step_shrinks="
        << result.finite_difference_step_shrinks
        << " finite_difference_fourth_order_components="
        << result.finite_difference_fourth_order_components
        << " minimum_finite_difference_step_used="
        << result.minimum_finite_difference_step_used
        << " maximum_finite_difference_step_used="
        << result.maximum_finite_difference_step_used
        << " maximum_energy_derivative_relative_correction="
        << result.maximum_energy_derivative_relative_correction
        << " maximum_volume_derivative_relative_correction="
        << result.maximum_volume_derivative_relative_correction
        << " analytic_derivative_evaluations="
        << result.analytic_derivative_evaluations
        << " derivative_resolution_step_acceptances="
        << result.derivative_resolution_step_acceptances
        << " line_search_rejections=" << result.line_search_rejections
        << " topology_change_rejections="
        << result.topology_change_rejections
        << " topology_epoch_transitions="
        << result.topology_epoch_transitions
        << " max_topology_epoch_transitions="
        << minimization_options.max_topology_epoch_transitions
        << " constraint_change_rejections="
        << result.constraint_change_rejections
        << " limited_memory_updates="
        << result.limited_memory_updates
        << " limited_memory_resets="
        << result.limited_memory_resets
        << " limited_memory_peak_history="
        << result.limited_memory_peak_history
        << " projected_gradient_fallbacks="
        << result.projected_gradient_fallbacks
        << " final_projected_gradient_norm="
        << std::setprecision(17)
        << result.final_projected_gradient_norm
        << " final_volume_error=" << result.final_volume_error
        << " initial_physical_potential_energy="
        << result.initial_energy
        << " final_physical_potential_energy="
        << result.final_energy
        << " line_search_trace_summary={total_attempt_count="
        << result.line_search_trace_total_attempt_count
        << ",retained_count=" << result.line_search_trace.size()
        << ",omitted_count="
        << result.line_search_trace_omitted_count << "}";
    for (const auto& record : result.line_search_trace) {
      message
          << " line_search_trace_record={accepted_iteration_index="
          << record.accepted_iteration_index
          << ",line_search_trial_index="
          << record.line_search_trial_index
          << ",phase=" << line_search_phase_name(record.phase)
          << ",disposition="
          << line_search_disposition_name(record.disposition)
          << ",evaluation_available="
          << record.evaluation_available
          << ",used_limited_memory_direction="
          << record.used_limited_memory_direction
          << ",used_projected_gradient_fallback_direction="
          << record.used_projected_gradient_fallback_direction
          << ",step_size=" << record.step_size
          << ",current_cut_topology_key="
          << record.current_cut_topology_key
          << ",trial_cut_topology_key="
          << record.trial_cut_topology_key
          << ",current_constraint_semantics_key="
          << record.current_constraint_semantics_key
          << ",trial_constraint_semantics_key="
          << record.trial_constraint_semantics_key
          << ",current_merit=" << record.current_merit
          << ",trial_merit=" << record.trial_merit
          << ",armijo_bound=" << record.armijo_bound
          << ",predicted_merit_decrease="
          << record.predicted_merit_decrease
          << ",trial_volume_error="
          << record.trial_volume_error << "}";
    }
    message
        << " line_search_failure_field={field_id=" << level_set_field
        << ",field_offset=" << field_offset
        << ",coefficient_order=raw_field}";
    appendStaticCapillaryFailureState(
        message, result.line_search_failure_state);
    throw std::runtime_error(message.str());
  }

  (void)collectiveLevelSetMaintenanceAlgebraicRevision(
      certified_solution, comm);

  // Backend gather/scatter operations can enter communicator assembly.
  // Reject deterministic vector-layout drift collectively before the first
  // publication backup or mutation so every rank follows the same path.
  const auto local_target_layout_error =
      staticCapillaryHistoryPublicationTargetLayoutError(
          system,
          level_set_field,
          certified.constraint_field,
          certified_solution,
          history);
  if (globalAnyBool(
          !local_target_layout_error.empty(), comm)) {
    transaction.rollback();
    if (!local_target_layout_error.empty()) {
      throw std::runtime_error(local_target_layout_error);
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary target-history layout validation failed on another FE communicator rank.");
  }

  const auto current_backup =
      captureFeOrderedVectorCollectively(
          history.u(), comm);
  std::vector<std::vector<svmp::FE::Real>> history_backups;
  history_backups.reserve(
      static_cast<std::size_t>(history.historyDepth()));
  for (int slot = 1; slot <= history.historyDepth(); ++slot) {
    history_backups.push_back(
        captureFeOrderedVectorCollectively(
            history.uPrevK(slot), comm));
  }
  std::optional<std::vector<svmp::FE::Real>> u_dot_backup;
  std::optional<std::vector<svmp::FE::Real>> u_ddot_backup;
  if (history.hasUDotState()) {
    u_dot_backup = captureFeOrderedVectorCollectively(
        history.uDot(), comm);
  }
  if (history.hasUDDotState()) {
    u_ddot_backup = captureFeOrderedVectorCollectively(
        history.uDDot(), comm);
  }
  const auto local_staging_layout_error =
      staticCapillaryHistoryPublicationLayoutError(
          system,
          level_set_field,
          certified.constraint_field,
          certified_solution,
          history_backups,
          history);
  if (globalAnyBool(
          !local_staging_layout_error.empty(), comm)) {
    transaction.rollback();
    if (!local_staging_layout_error.empty()) {
      throw std::runtime_error(local_staging_layout_error);
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary history layout validation failed on another FE communicator rank.");
  }
  const auto restore_history = [&] {
    scatterFeOrderedSolution(history.u(), current_backup);
    for (int slot = 1; slot <= history.historyDepth(); ++slot) {
      scatterFeOrderedSolution(
          history.uPrevK(slot),
          history_backups[
              static_cast<std::size_t>(slot - 1)]);
    }
    if (u_dot_backup.has_value()) {
      scatterFeOrderedSolution(
          history.uDot(), *u_dot_backup);
    }
    if (u_ddot_backup.has_value()) {
      scatterFeOrderedSolution(
          history.uDDot(), *u_ddot_backup);
    }
    history.updateGhosts();
  };

  std::exception_ptr local_staging_failure;
  try {
    stageStaticCapillaryHistoryForPublication(
        system,
        level_set_field,
        certified.constraint_field,
        certified_solution,
        history_backups,
        history);
  } catch (...) {
    local_staging_failure = std::current_exception();
  }
  if (globalAnyBool(
          local_staging_failure != nullptr, comm)) {
    std::exception_ptr rollback_failure;
    try {
      restore_history();
    } catch (...) {
      rollback_failure = std::current_exception();
    }
    try {
      transaction.rollback();
    } catch (...) {
      if (!rollback_failure) {
        rollback_failure = std::current_exception();
      }
    }
    if (rollback_failure) {
      std::rethrow_exception(rollback_failure);
    }
    if (local_staging_failure) {
      std::rethrow_exception(local_staging_failure);
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Static capillary history staging failed on another FE communicator rank.");
  }

  try {
    transaction.commit();
  } catch (...) {
    const auto failure = std::current_exception();
    if (!transaction.publicationStarted()) {
      std::exception_ptr rollback_failure;
      try {
        restore_history();
      } catch (...) {
        rollback_failure = std::current_exception();
      }
      try {
        transaction.rollback();
      } catch (...) {
        if (!rollback_failure) {
          rollback_failure = std::current_exception();
        }
      }
      if (rollback_failure) {
        std::rethrow_exception(rollback_failure);
      }
    }
    std::rethrow_exception(failure);
  }

  request.runtime.static_capillary_equilibrium_initialized = true;
  auto& initialized_record = application::core::oopCout();
  initialized_record
      << std::setprecision(17)
      << "[svMultiPhysics::Application] Static capillary equilibrium initialized"
      << " diagnostic=static_capillary_equilibrium_initialization"
      << " field='" << request.configuration->transport.level_set.field_name << "'"
      << " marker=" << *marker
      << " active_coefficients=" << active_parameters.size()
      << " target_liquid_volume="
      << capillary_options.target_active_measure
      << " initial_surface_wall_energy="
      << staticCapillaryEnergy(result.initial_energy_components,
                               kStaticCapillarySurfaceWallEnergy)
      << " final_surface_wall_energy="
      << staticCapillaryEnergy(result.final_energy_components,
                               kStaticCapillarySurfaceWallEnergy)
      << " initial_gravitational_potential_energy="
      << staticCapillaryEnergy(result.initial_energy_components,
                               kStaticCapillaryGravitationalPotentialEnergy)
      << " final_gravitational_potential_energy="
      << staticCapillaryEnergy(result.final_energy_components,
                               kStaticCapillaryGravitationalPotentialEnergy)
      << " initial_physical_potential_energy="
      << result.initial_energy
      << " final_physical_potential_energy="
      << result.final_energy
      << " final_volume_error=" << result.final_volume_error
      << " final_projected_gradient_norm="
      << result.final_projected_gradient_norm
      << " final_volume_multiplier="
      << result.final_volume_multiplier;
  writeStaticCapillaryCertificateEvidence(
      initialized_record, certified, result.final_volume_multiplier);
  initialized_record
      << " volume_tolerance="
      << capillary_options.volume_tolerance
      << " projected_gradient_tolerance="
      << capillary_options
             .projected_gradient_tolerance
      << " pressure_representability_max_residual_norm="
      << capillary_options
             .pressure_representability_max_residual_norm
      << " pressure_representability_max_relative_distance="
      << capillary_options
             .pressure_representability_max_relative_distance
      << " physical_equilibrium_max_residual_norm="
      << capillary_options
             .physical_equilibrium_max_residual_norm
      << " constant_pressure_kkt_max_residual_norm="
      << capillary_options
             .constant_pressure_kkt_max_residual_norm
      << " constant_pressure_kkt_max_relative_distance="
      << capillary_options
             .constant_pressure_kkt_max_relative_distance
      << " limited_memory_history_size="
      << capillary_options
             .limited_memory_history_size
      << " limited_memory_curvature_tolerance="
      << capillary_options
             .limited_memory_curvature_tolerance
      << " initial_snapshot_revision_key="
      << result.initial_snapshot_revision_key
      << " final_snapshot_revision_key="
      << result.final_snapshot_revision_key
      << " cut_topology_key="
      << result.cut_topology_key
      << " constraint_semantics_key="
      << result.constraint_semantics_key
      << " iterations=" << result.iterations
      << " functional_evaluations="
      << result.functional_evaluations
      << " acceptance_certificate_evaluations="
      << result.acceptance_certificate_evaluations
      << " finite_difference_step_shrinks="
      << result.finite_difference_step_shrinks
      << " finite_difference_fourth_order_components="
      << result.finite_difference_fourth_order_components
      << " minimum_finite_difference_step_used="
      << result.minimum_finite_difference_step_used
      << " maximum_finite_difference_step_used="
      << result.maximum_finite_difference_step_used
      << " maximum_energy_derivative_relative_correction="
      << result.maximum_energy_derivative_relative_correction
      << " maximum_volume_derivative_relative_correction="
      << result.maximum_volume_derivative_relative_correction
      << " analytic_derivative_evaluations="
      << result.analytic_derivative_evaluations
      << " derivative_resolution_step_acceptances="
      << result.derivative_resolution_step_acceptances
      << " line_search_rejections="
      << result.line_search_rejections
      << " topology_change_rejections="
      << result.topology_change_rejections
      << " topology_epoch_transitions="
      << result.topology_epoch_transitions
      << " max_topology_epoch_transitions="
      << minimization_options.max_topology_epoch_transitions
      << " constraint_change_rejections="
      << result.constraint_change_rejections
      << " limited_memory_updates="
      << result.limited_memory_updates
      << " limited_memory_resets="
      << result.limited_memory_resets
      << " limited_memory_peak_history="
      << result.limited_memory_peak_history
      << " projected_gradient_fallbacks="
      << result.projected_gradient_fallbacks
      << " production_force_projection_applied=0"
      << " qualification=prerequisite_only"
      << std::endl;
  return true;
}

// How one level_set equation advects its level set.
// How a level_set equation transports its field, for the schedule
// requirements of lagged copies (ShadowField::schedule_requirement).
struct LevelSetTransportFacts {
  std::string level_set_field_name{};
  svmp::FE::level_set::LevelSetVelocitySource velocity_source{
      svmp::FE::level_set::LevelSetVelocitySource::CoupledField};
  // Field that advects the level set (the fluid velocity for coupled_field,
  // the extension target for prescribed_data).
  std::string advection_velocity_field_name{};
  // prescribed_data only: the method that fills the advection velocity from
  // the fluid velocity (empty: none) and its source field.
  std::string extension_method{};
  std::string extension_source_velocity_field_name{};
};

// A refusal of a lagged copy's schedule requirement, which the owner names.
[[noreturn]] void rejectShadowSchedule(const std::string& requirement,
                                       const std::string& reason)
{
  throw std::runtime_error("[svMultiPhysics::Application] " + requirement +
                           " " + reason);
}

// The level set must move with the velocity of the lagged copy (the velocity
// whose increment the owner's term linearizes).  Returns an empty string when
// it does, else the reason.
std::string levelSetTransportMismatch(
    const LevelSetTransportFacts& transport,
    const std::string& velocity_name)
{
  namespace ls = svmp::FE::level_set;
  // A velocity extension (prescribed coupling, or an algebraic unknown with
  // monolithic coupling) qualifies only when it equals the fluid velocity on
  // every vertex of the retained interface cells at the refresh, which the
  // PDE extensions guarantee by construction.
  if (!transport.extension_method.empty() ||
      !transport.extension_source_velocity_field_name.empty()) {
    if (transport.extension_method.empty()) {
      return "advects the level set with an extension of unknown method";
    }
    if (!ls::pdeVelocityExtensionOperatorFromToken(transport.extension_method)
             .has_value()) {
      return "advects the level set with the '" + transport.extension_method +
             "' extension, whose frozen algebraic map is not the fluid "
             "velocity of the refreshed iterate; use coupled_field or a PDE "
             "extension (pde_harmonic, pde_normal)";
    }
    if (transport.extension_source_velocity_field_name != velocity_name) {
      return "extends velocity '" +
             transport.extension_source_velocity_field_name +
             "', not the free-surface velocity '" + velocity_name + "'";
    }
    return {};
  }
  switch (transport.velocity_source) {
  case ls::LevelSetVelocitySource::CoupledField:
    if (transport.advection_velocity_field_name == velocity_name) {
      return {};
    }
    return "advects the level set with coupled field '" +
           transport.advection_velocity_field_name +
           "', not the free-surface velocity '" + velocity_name + "'";
  case ls::LevelSetVelocitySource::PrescribedData:
    return "advects the level set with prescribed data '" +
           transport.advection_velocity_field_name +
           "' that is not an extension of the fluid velocity";
  case ls::LevelSetVelocitySource::ConstantVector:
    return "advects the level set with a constant vector";
  case ls::LevelSetVelocitySource::MaterialInterfacePhasePair:
    return "advects the level set with a material-interface phase pair";
  }
  return "uses an unsupported level-set velocity source";
}

// The lagged copy with a schedule requirement (ShadowField::
// schedule_requirement; the semi-implicit capillary term,
// Surface_tension_semi_implicit=NormalIncrement), or nullptr when no shadow
// has one.  Requires a transient solve with the outer fixed point, and every
// level set that a functional declaration pairs with the copy's source to be
// transported by that velocity or by a PDE extension of it.  The owner's
// requirement starts each refusal.
const svmp::FE::systems::ShadowField* scheduleRequiredShadow(
    const svmp::FE::systems::FESystem& system,
    const std::vector<svmp::FE::systems::ShadowField>& shadows,
    std::span<const LevelSetTransportFacts> transports,
    bool transient_solve,
    bool outer_fixed_point)
{
  using svmp::FE::FieldId;
  using svmp::FE::INVALID_FIELD_ID;
  const auto reference = std::find_if(
      shadows.begin(), shadows.end(),
      [](const svmp::FE::systems::ShadowField& shadow) {
        return !shadow.schedule_requirement.empty();
      });
  if (reference == shadows.end()) {
    return nullptr;
  }
  const auto& requirement = reference->schedule_requirement;
  if (!transient_solve) {
    rejectShadowSchedule(
        requirement,
        "requires a transient solve; the term is defined by the effective "
        "time step of the time integrator");
  }
  if (!outer_fixed_point) {
    rejectShadowSchedule(
        requirement,
        "requires the generated-state outer fixed point, which refreshes "
        "the reference velocity with the interface geometry");
  }

  // The owning module declares one discrete functional per unfitted
  // SurfaceStress free surface; all of them name the lagged velocity.
  std::set<FieldId> level_set_fields;
  for (const auto& declaration :
       svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(system).functionalDeclarations()) {
    if (declaration.velocity_field == INVALID_FIELD_ID) {
      continue;
    }
    if (declaration.velocity_field != reference->source) {
      rejectShadowSchedule(
          requirement,
          "requires all unfitted free surfaces to share one velocity field");
    }
    if (declaration.level_set_field != INVALID_FIELD_ID) {
      level_set_fields.insert(declaration.level_set_field);
    }
  }
  if (level_set_fields.empty()) {
    rejectShadowSchedule(
        requirement,
        "found no declared unfitted free-surface velocity and level set");
  }
  const auto& velocity_name = system.fieldRecord(reference->source).name;
  for (const auto level_set_field : level_set_fields) {
    const auto& level_set_name = system.fieldRecord(level_set_field).name;
    bool transported = false;
    for (const auto& transport : transports) {
      if (transport.level_set_field_name != level_set_name) {
        continue;
      }
      transported = true;
      const auto mismatch = levelSetTransportMismatch(transport, velocity_name);
      if (!mismatch.empty()) {
        rejectShadowSchedule(requirement,
                             "cannot use level set '" + level_set_name +
                                 "': its level_set equation " + mismatch);
      }
    }
    if (!transported) {
      rejectShadowSchedule(requirement,
                           "requires level set '" + level_set_name +
                               "' to be transported by a level_set equation");
    }
  }
  return &*reference;
}

} // namespace

namespace application {
namespace core {

namespace {

void write_pvd_collection(const VtkTimeSeriesCollection& pvd)
{
  if (pvd.pvd_path.empty() || pvd.entries.empty()) {
    return;
  }

  std::ofstream out(pvd.pvd_path);
  if (!out.is_open()) {
    throw std::runtime_error("[svMultiPhysics::Application] Failed to open PVD file '" + pvd.pvd_path.string() + "'.");
  }

  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out << "  <Collection>\n";

  for (const auto& e : pvd.entries) {
    std::ostringstream time;
    time << std::setprecision(16) << std::fixed << e.time;
    tinyxml2::XMLPrinter element(nullptr, true);
    element.OpenElement("DataSet");
    element.PushAttribute("timestep", time.str().c_str());
    element.PushAttribute("group", "");
    element.PushAttribute("part", e.part);
    element.PushAttribute("file", e.file.c_str());
    element.CloseElement();
    out << "    " << element.CStr() << '\n';
  }

  out << "  </Collection>\n";
  out << "</VTKFile>\n";
}

} // namespace

bool ApplicationDriver::shouldUseNewSolver(const std::string& xml_file)
{
  tinyxml2::XMLDocument doc;
  if (doc.LoadFile(xml_file.c_str()) != tinyxml2::XML_SUCCESS) {
    return false;
  }

  auto* root = doc.FirstChildElement(Parameters::FSI_FILE.c_str());
  if (!root) {
    return false;
  }

  auto* general = root->FirstChildElement("GeneralSimulationParameters");
  if (!general) {
    return false;
  }

  auto* flag_elem = general->FirstChildElement("Use_new_OOP_solver");
  if (!flag_elem || !flag_elem->GetText()) {
    return false;
  }

  return parse_bool_relaxed(flag_elem->GetText());
}

void ApplicationDriver::run(const std::string& xml_file, RunMode mode)
{
  oopCout() << "[svMultiPhysics::Application] ApplicationDriver::run(xml_file='" << xml_file << "')" << std::endl;
  if (!xml_file.empty()) {
    std::error_code ec;
    const auto abs = std::filesystem::absolute(xml_file, ec);
    if (!ec) {
      oopCout() << "[svMultiPhysics::Application] XML path: " << abs.string() << std::endl;
    }
  }

  Parameters params;
  params.read_xml(xml_file);
  // A Free_surface boundary condition may name a method profile; its values
  // become parameters of the input before anything reads it.
  application::translators::EquationTranslator::applyFreeSurfaceProfiles(params);
  runWithParameters(params, mode);
}

void ApplicationDriver::runWithParameters(const Parameters& params, RunMode mode)
{
  const auto comm = svmp::MeshComm::world();

  // Auto-configure OpenMP threads: hardware_cores / MPI_ranks_per_node.
  // Respects OMP_NUM_THREADS if the user has set it explicitly. With threaded
  // assembly requested (<Assembly_threads> above one)
  // OpenMP stays at one thread instead: OpenMP threads change the FSILS
  // reduction order and select the coloured cell assembly, so results would
  // depend on the core count (FE/Docs/ThreadedAssembly.md).
  int assembly_threads = 1;
  {
    const auto& deck = params.general_simulation_parameters.assembly_threads;
    if (deck.defined() && deck.value() >= 1) {
      assembly_threads = deck.value();
    }
  }
  if (assembly_threads > 1 && std::getenv("OMP_NUM_THREADS") == nullptr) {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
  } else {
    configureOpenMPThreads(comm);
  }

  {
    int omp_threads = 1;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif
    oopCout() << "[svMultiPhysics::Application] Threading: MPI ranks=" << comm.size()
              << " OMP threads/rank=" << omp_threads
              << " (physical cores=" << detectPhysicalCores()
              << " logical cores=" << std::thread::hardware_concurrency() << ")" << std::endl;
  }

  if (comm.is_parallel() && comm.rank() == 0 && !oopTraceEnabled()) {
    oopCout() << "[svMultiPhysics::Application] MPI ranks=" << comm.size()
              << "; suppressing non-root log output (set SVMP_OOP_SOLVER_TRACE=1 for per-rank logs)." << std::endl;
  }

  oopCout() << "[svMultiPhysics::Application] <Use_new_OOP_solver>=true; running new OOP solver path." << std::endl;
  oopCout()
      << "[svMultiPhysics::Application] Supported (initial): equation types heatS/heatF (Poisson), fluid, stokes, level_set, mesh_motion, ustruct; "
         "single <Add_mesh>; steady constant BCs; selected file-driven temporal BCs; transient time loop (Generalized-α)."
      << std::endl;
  oopCout() << "[svMultiPhysics::Application] Not supported yet: Domain_file_path, multiple domains, "
               "general spatial/temporal BC files, user-defined profiles, restart outside carried planar flow, FSI/etc. "
               "Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver."
            << std::endl;

  const auto mesh_blocks =
      static_cast<int>(std::count_if(params.mesh_parameters.begin(), params.mesh_parameters.end(),
                                     [](const auto* p) { return p != nullptr; }));
  const auto equation_blocks =
      static_cast<int>(std::count_if(params.equation_parameters.begin(), params.equation_parameters.end(),
                                     [](const auto* p) { return p != nullptr; }));
  oopCout() << "[svMultiPhysics::Application] Input summary: meshes=" << mesh_blocks
            << " equations=" << equation_blocks << std::endl;
  // Validate the initial-rate key before the setup work (it is applied by
  // the transient solve).
  (void)generalizedAlphaInitialRateIsConsistent(params.general_simulation_parameters);

  SimulationBuilder builder(params);
  auto sim = builder.build();
  const auto& general = params.general_simulation_parameters;
  if (mode != RunMode::ResolveOnly && sim.fe_system &&
      (general.increment_in_saving_restart_files.value() > 0 ||
       (general.continue_previous_simulation.defined() && general.continue_previous_simulation.value())) &&
      sim.fe_system->findAttachment<svmp::Physics::formulations::navier_stokes::free_surface::PlanarMaterialFlowDomain>()) {
    std::exception_ptr failure;
    try {
      if (const auto* aux = sim.fe_system->auxiliaryStateManagerIfPresent()) {
        for (std::size_t i = 0; i < aux->blockCount(); ++i) {
          const auto& block = aux->state().block(i);
          if (block.storageSize())
            throw std::invalid_argument("Carried material restart cannot persist auxiliary state block " + block.name());
        }
      }
    } catch (...) { failure = std::current_exception(); }
    svmp::FE::systems::requireCollectivePhasePreparation(failure, comm, "check carried material restart auxiliary state");
  }
  if (mode != RunMode::ResolveOnly && general.increment_in_saving_restart_files.value() > 0 &&
      general.save_results_in_folder.defined() && sim.fe_system &&
      sim.fe_system->findAttachment<svmp::Physics::formulations::navier_stokes::free_surface::PlanarMaterialFlowDomain>())
    prepareMaterialRestartDirectory(general.save_results_in_folder.value(), comm);
  writeEffectiveConfigurationArtifact(sim, params, comm);
  if (mode == RunMode::ResolveOnly) {
    oopCout() << "[svMultiPhysics::Application] --resolve-only: the effective "
                 "configuration is written; stopping before the first solve."
              << std::endl;
    return;
  }

  if (sim.primary_mesh) {
    const auto global_verts = sim.primary_mesh->global_n_vertices();
    const auto global_cells = sim.primary_mesh->global_n_cells();
    const auto global_faces = sim.primary_mesh->global_n_faces();

    oopCout() << "[svMultiPhysics::Application] Loaded mesh '" << sim.primary_mesh_name << "' (global): "
              << global_verts << " vertices, " << global_cells << " cells, " << global_faces << " faces."
              << std::endl;
  } else {
    oopCout() << "[svMultiPhysics::Application] No meshes were loaded from <Add_mesh>." << std::endl;
  }

  oopCout() << "[svMultiPhysics::Application] Components: fe_system=" << (sim.fe_system ? "yes" : "no")
            << " physics_modules=" << static_cast<int>(sim.physics_modules.size())
            << " backend=" << (sim.backend ? svmp::FE::backends::backendKindToString(sim.backend->backendKind()) : "none")
            << " linear_solver=" << (sim.linear_solver ? svmp::FE::backends::backendKindToString(sim.linear_solver->backendKind()) : "none")
            << " time_history=" << (sim.time_history ? "yes" : "no") << std::endl;
  if (sim.fe_system) {
    oopCout() << "[svMultiPhysics::Application] FE system: ndofs=" << sim.fe_system->dofHandler().getNumDofs()
              << " constraints=" << sim.fe_system->constraints().numConstraints() << std::endl;
  }
  if (sim.time_history) {
    oopCout() << "[svMultiPhysics::Application] TimeHistory: time=" << sim.time_history->time()
              << " dt=" << sim.time_history->dt() << " step=" << sim.time_history->stepIndex()
              << " depth=" << sim.time_history->historyDepth() << std::endl;
  }

  const int num_steps = params.general_simulation_parameters.number_of_time_steps.value();
  const double dt = params.general_simulation_parameters.time_step_size.value();
  oopCout() << "[svMultiPhysics::Application] Time stepping: Number_of_time_steps=" << num_steps
            << " Time_step_size=" << dt << std::endl;
  bool requires_time_advancement = true;
  if (sim.fe_system) {
    const int temporal_order = sim.fe_system->temporalOrder();
    const bool has_explicit_time_terms = sim.fe_system->hasExplicitTimeDependency();
    const bool has_time_dependent_constraints = sim.fe_system->hasTimeDependentConstraints();
    requires_time_advancement = sim.fe_system->requiresTimeAdvancement();
    oopCout() << "[svMultiPhysics::Application] FE temporal dependency: max_dt_order=" << temporal_order
              << " explicit_time_terms=" << (has_explicit_time_terms ? "yes" : "no")
              << " time_dependent_constraints=" << (has_time_dependent_constraints ? "yes" : "no")
              << " requires_time_advancement=" << (requires_time_advancement ? "yes" : "no")
              << std::endl;
  }

  VtkTimeSeriesCollection pvd{};
  VtkTimeSeriesCollection* pvd_ptr = nullptr;
  if (params.general_simulation_parameters.combine_time_series.defined() &&
      params.general_simulation_parameters.combine_time_series.value()) {
    const bool vtk_enabled = params.general_simulation_parameters.save_results_to_vtk_format.defined() &&
                             params.general_simulation_parameters.save_results_to_vtk_format.value();
    if (!vtk_enabled) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] <Combine_time_series> is only implemented for VTK output "
          "(.pvd collection file). Other output formats are not implemented.");
    }

    std::filesystem::path out_dir = ".";
    if (params.general_simulation_parameters.save_results_in_folder.defined() &&
        !params.general_simulation_parameters.save_results_in_folder.value().empty()) {
      out_dir = params.general_simulation_parameters.save_results_in_folder.value();
    }

    std::string prefix = "result";
    if (params.general_simulation_parameters.name_prefix_of_saved_vtk_files.defined() &&
        !params.general_simulation_parameters.name_prefix_of_saved_vtk_files.value().empty()) {
      prefix = params.general_simulation_parameters.name_prefix_of_saved_vtk_files.value();
    }

    pvd.pvd_path = out_dir / (prefix + ".pvd");
    pvd_ptr = &pvd;
  }

  const bool run_quasi_static = (num_steps == 0) || (sim.fe_system && !requires_time_advancement);
  if (run_quasi_static) {
    if (num_steps > 0 && !requires_time_advancement) {
      oopCout() << "[svMultiPhysics::Application] No time-dependent FE terms or constraints detected; "
                   "running a single quasi-static solve instead of a transient time loop."
                << std::endl;
    }
    oopCout() << "[svMultiPhysics::Application] Starting steady-state solve." << std::endl;
    runSteadyState(sim, params, pvd_ptr);
  } else {
    oopCout() << "[svMultiPhysics::Application] Starting transient solve." << std::endl;
    runTransient(sim, params, pvd_ptr);
  }
}

void ApplicationDriver::runSteadyState(SimulationComponents& sim, const Parameters& params, VtkTimeSeriesCollection* pvd)
{
  if (!sim.fe_system) {
    throw std::runtime_error("[svMultiPhysics::Application] Steady solve requires an FE system.");
  }
  if (!sim.backend || !sim.linear_solver) {
    throw std::runtime_error("[svMultiPhysics::Application] Steady solve requires a backend + linear solver.");
  }
  if (!sim.time_history) {
    throw std::runtime_error("[svMultiPhysics::Application] Steady solve requires a TimeHistory.");
  }

  if (params.general_simulation_parameters.continue_previous_simulation.defined() &&
      params.general_simulation_parameters.continue_previous_simulation.value()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] <Continue_previous_simulation> is not supported by the new solver yet. "
        "Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
  }

  svmp::FE::timestepping::NewtonOptions newton_opts{};
  applyMonolithicEquationNewtonControls(params, newton_opts);

  // Use the unified "equations" operator tag (same as transient).
  newton_opts.residual_op = "equations";
  newton_opts.jacobian_op = "equations";
  const auto steady_active_cut_requests = activeCutVolumeRequests(params);
  // Generated active-domain cuts can make full Newton trial states invalid
  // before line search has a chance to reject them.
  newton_opts.use_line_search =
      parseBoolEnv("SVMP_NEWTON_LINE_SEARCH",
                   !steady_active_cut_requests.empty());
  applyNewtonLineSearchXmlOptions(params.general_simulation_parameters,
                                  newton_opts);
  applyNewtonLineSearchEnvOptions(newton_opts);
  applyNewtonToleranceXmlOptions(params.general_simulation_parameters,
                                 newton_opts);
  applyNewtonIterationXmlOptions(params.general_simulation_parameters,
                                 newton_opts);
  newton_opts.accept_inexact_linear_solutions =
      parseBoolEnv("SVMP_NEWTON_ACCEPT_INEXACT_LINEAR", false);
  applyNewtonPseudoTransientEnvOptions(newton_opts);

  // Modified Newton: reuse Jacobian across multiple iterations.
  // Period 1 = full Newton (default), 2 = rebuild every 2nd iteration, etc.
  if (const char* jrp = svmp::FE::environment::value("SVMP_JACOBIAN_REBUILD_PERIOD")) {
    newton_opts.jacobian_rebuild_period = std::atoi(jrp);
  }

  // The cut geometry of the solve; the aliases keep its members' names.
  auto cut_geometry =
      std::make_shared<svmp::FE::level_set::LevelSetGeometryService>(
          levelSetGeometryHost(sim), steady_active_cut_requests);
  auto cut_lifecycle =
      std::shared_ptr<svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle>(
          cut_geometry, &cut_geometry->lifecycle());
  auto cut_refresh_cache = std::shared_ptr<ActiveCutContextRefreshCache>(
      cut_geometry, &cut_geometry->refreshCache());
  const auto maintenance_active_requests = activeCutVolumeRequests(params);
  const auto maintenance_configurations = resolveLevelSetMaintenanceConfigurations(
      sim.resolved_level_set_equations_by_input_index,
      maintenance_active_requests);
  auto level_set_maintenance = makeLevelSetMaintenanceRequests(
      maintenance_configurations);
  requireCollectiveLevelSetMaintenanceRequestSchedule(
      level_set_maintenance,
      LevelSetMaintenanceScheduleStage::SteadyInitialization,
      sim.time_history->stepIndex(),
      activeFESystemCommunicator(*sim.fe_system));
  // A lagged copy with a schedule requirement (the semi-implicit capillary
  // term) needs the transient outer fixed point; a steady solve fails closed
  // here.
  (void)scheduleRequiredShadow(
      *sim.fe_system,
      svmp::FE::systems::shadowFields(*sim.fe_system),
      {},
      /*transient_solve=*/false,
      /*outer_fixed_point=*/false);
  requireCollectiveLevelSetMaintenanceRequestSchedule(
      level_set_maintenance,
      LevelSetMaintenanceScheduleStage::SteadyInitialization,
      sim.time_history->stepIndex(),
      activeFESystemCommunicator(*sim.fe_system));
  const auto steady_level_set_advection_velocity =
      levelSetAdvectionVelocityRequests(params);
  // The schedule compiled from the declarations of the generated state; a
  // steady solve reads no outer fixed-point input.
  const auto steady_schedule_inputs = generatedStateScheduleInputs(
      *sim.fe_system,
      svmp::FE::timestepping::GeneratedStateSolve::Steady,
      svmp::FE::timestepping::GeneratedStatePurpose::SteadySolve,
      /*per_step_only=*/false,
      /*overrides=*/{});
  const auto steady_plan = planGeneratedState(
      sim, steady_schedule_inputs, steady_active_cut_requests,
      steady_level_set_advection_velocity, level_set_maintenance);
  const auto& steady_selection = steady_plan.selection;
  newton_opts.field_residual_criteria = steady_plan.field_criteria;
  const bool use_steady_external_state_fixed_point =
      steady_selection.policy.outer_fixed_point;
  newton_opts.external_state_fixed_point = steady_plan.fixed_point;
  newton_opts.accepted_state_sync_invalidates_residual =
      steady_selection.accepted_state_sync_invalidates_residual;
  applyJacobianCheckGeometryProvenance(
      newton_opts,
      steady_active_cut_requests,
      steady_selection.jacobian_check_refreshes_geometry_within_solve,
      steady_selection.jacobian_check_frozen_algebraic_extension,
      use_steady_external_state_fixed_point);
  using StateSyncPoint =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;
  // The generated state of the solve, synchronized by the registry: the cut
  // geometry, then the advection velocity extended from it.
  using svmp::FE::timestepping::FunctionGeneratedStateParticipant;
  using svmp::FE::timestepping::GeneratedStateRole;
  using svmp::FE::timestepping::GeneratedStateSync;
  const auto generated_state =
      std::make_shared<svmp::FE::timestepping::GeneratedStateRegistry>(
          steady_selection.policy);
  generated_state->add(
      std::make_shared<svmp::FE::level_set::LevelSetGeometryParticipant>(
          cut_geometry,
          svmp::FE::level_set::LevelSetGeometryParticipant::Options{
              .solve = svmp::FE::timestepping::GeneratedStateSolve::Steady}));
  addLevelSetVelocityExtensionParticipant(
      *generated_state,
      sim,
      steady_level_set_advection_velocity,
      svmp::FE::timestepping::GeneratedStateSolve::Steady,
      use_steady_external_state_fixed_point);
  generated_state->bind(newton_opts);

  const auto integrator = std::make_shared<const ZeroTimeDerivativeIntegrator>();
  svmp::FE::systems::TransientSystem transient(*sim.fe_system, integrator);

  newton_opts.extensions =
      svmp::FE::analysis::buildNewtonAnalysisExtensions(
          *sim.fe_system,
          svmp::Physics::formulations::navier_stokes::free_surface::newtonAnalysisMethodFromEnvironment())
          .extensions;
  svmp::FE::timestepping::NewtonSolver newton(newton_opts);
  svmp::FE::timestepping::NewtonWorkspace workspace;

  oopCout() << "[svMultiPhysics::Application] Steady: allocating Newton workspace." << std::endl;
  newton.allocateWorkspace(transient.system(), *sim.backend, workspace);
  oopCout() << "[svMultiPhysics::Application] Steady: Newton workspace allocated." << std::endl;

  // Ensure time-history vectors use the same backend layout as the Newton workspace.
  oopCout() << "[svMultiPhysics::Application] Steady: repacking TimeHistory for backend layout." << std::endl;
  sim.time_history->repack(*sim.backend);
  oopCout() << "[svMultiPhysics::Application] Steady: TimeHistory repacked." << std::endl;

  (void)cut_geometry->refreshCached(sim.time_history->u(), "steady_initial");
  requireDeclaredGeneratedState(*sim.fe_system, *generated_state,
                                steady_schedule_inputs, level_set_maintenance,
                                steady_plan);
  if (initializeDiscreteStaticCapillaryEquilibrium(
          sim,
          params,
          level_set_maintenance,
          *cut_lifecycle,
          *cut_refresh_cache,
          steady_level_set_advection_velocity)) {
    (void)cut_geometry->refreshCached(
        sim.time_history->u(), "steady_static_capillary_accepted");
  }
  initializeConservativePhaseStates(sim, level_set_maintenance);
  (void)updateLevelSetAdvectionVelocities(
      sim, *sim.time_history, steady_level_set_advection_velocity);
  logLevelSetMaintenanceCoverageDiagnostics(
      steady_active_cut_requests,
      level_set_maintenance);

  const double solve_time = sim.time_history->time();
  oopCout() << "[svMultiPhysics::Application] Steady solve: time=" << solve_time
            << " newton(max_it=" << newton_opts.max_iterations << ", min_it=" << newton_opts.min_iterations
            << ", abs_tol=" << newton_opts.abs_tolerance
            << ", rel_tol=" << newton_opts.rel_tolerance << ")" << std::endl;

  const auto report = newton.solveStep(transient, *sim.linear_solver, solve_time, *sim.time_history, workspace);
  oopCout() << "[svMultiPhysics::Application] Steady Newton: converged=" << report.converged
            << " iterations=" << report.iterations << " residual_norm=" << report.residual_norm
            << " outer_iterations=" << report.outer_iterations
            << " inner_iterations_total=" << report.inner_iterations_total
            << " outer_state_change_norm=" << report.outer_state_change_norm
            << " field_residual_norm=" << report.field_residual_norm
            << " auxiliary_residual_norm=" << report.auxiliary_residual_norm
            << " outer_dynamic_relaxation_enabled="
            << report.outer_dynamic_relaxation_enabled
            << " outer_dynamic_relaxation_updates="
            << report.outer_dynamic_relaxation_updates
            << " outer_dynamic_relaxation_safeguards="
            << report.outer_dynamic_relaxation_safeguards
            << " outer_dynamic_relaxation_resets="
            << report.outer_dynamic_relaxation_resets
            << " outer_dynamic_relaxation_factor="
            << report.outer_dynamic_relaxation_factor
            << " outer_relaxed_state_change_norm="
            << report.outer_relaxed_state_change_norm
            << " outer_raw_contraction_ratio="
            << report.outer_raw_contraction_ratio << std::endl;

  if (!report.converged) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Steady solve did not converge (Newton reached max iterations). "
        "Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
  }

  sim.fe_system->commitTimeStep();
  (void)cut_geometry->refreshCached(sim.time_history->u(), "steady_accepted");
  (void)updateLevelSetAdvectionVelocities(
      sim, *sim.time_history, steady_level_set_advection_velocity);
  const auto steady_free_surface_coverage =
      requireCommunicatorConsistentAcceptedFunctionalCoverage(
          svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations(),
          activeFESystemCommunicator(*sim.fe_system));
  if (steady_free_surface_coverage.has_functional) {
    const auto steady_comm =
        activeFESystemCommunicator(*sim.fe_system);
    const auto steady_solution = gatherFeOrderedSolution(
        sim.time_history->u(), steady_comm);
    const auto steady_state_revision =
        collectiveLevelSetMaintenanceAlgebraicRevision(
            steady_solution, steady_comm);
    const auto steady_contact_stages =
        evaluateAcceptedFreeSurfaceContactStages(
            *sim.fe_system,
            svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords(*sim.fe_system).functionalDeclarations(),
            static_cast<svmp::FE::Real>(solve_time),
            svmp::FE::Real{1.0},
            sim.time_history->dt(),
            steady_state_revision,
            steady_state_revision,
            std::span<const svmp::FE::Real>(
                steady_solution.data(), steady_solution.size()));
    (void)recordAcceptedFunctionals(
        sim,
        /*accepted_step=*/1u,
        solve_time,
        sim.time_history->dt(),
        steady_state_revision,
        steady_state_revision,
        steady_contact_stages,
        std::span<const svmp::FE::Real>(
            steady_solution.data(), steady_solution.size()),
        std::span<const svmp::FE::Real>{},
        currentLevelSetVelocityExtensionRevision(
            *sim.fe_system, steady_level_set_advection_velocity));
  }
  recordAcceptedMeshBoundaryProvenanceAtEndpoint(
      sim,
      /*accepted_step=*/1u,
      solve_time,
      sim.time_history->dt());
  // The scalar history (<Write_scalar_history>) of a steady solve: one row,
  // step 1 as in the output.
  if (auto scalar_history = makeScalarHistoryWriter(sim, params)) {
    svmp::FE::systems::SystemStateView state;
    state.time = solve_time;
    state.dt = sim.time_history->dt();
    state.effective_dt = state.dt;
    state.u = sim.time_history->uSpan();
    state.u_vector = &sim.time_history->u();
    scalar_history->write(/*step=*/1u, state);
  }
  outputResults(sim, params, /*step=*/1, solve_time, pvd);

  const auto comm = svmp::MeshComm::world();
  if (pvd && comm.rank() == 0) {
    write_pvd_collection(*pvd);
    if (!pvd->entries.empty()) {
      oopCout() << "[svMultiPhysics::Application] Wrote PVD: " << pvd->pvd_path.string() << std::endl;
    }
  }
}

void ApplicationDriver::runTransient(SimulationComponents& sim, const Parameters& params, VtkTimeSeriesCollection* pvd)
{
  if (!sim.fe_system) {
    throw std::runtime_error("[svMultiPhysics::Application] Transient solve requires an FE system.");
  }
  if (!sim.backend || !sim.linear_solver) {
    throw std::runtime_error("[svMultiPhysics::Application] Transient solve requires a backend + linear solver.");
  }
  if (!sim.time_history) {
    throw std::runtime_error("[svMultiPhysics::Application] Transient solve requires a TimeHistory.");
  }

  namespace material_flow = svmp::Physics::formulations::navier_stokes::free_surface;
  const auto* carried_flow = sim.fe_system->findAttachment<material_flow::PlanarMaterialFlowDomain>();
  const auto& restart_options = params.general_simulation_parameters;
  const bool continuing = restart_options.continue_previous_simulation.defined() &&
                          restart_options.continue_previous_simulation.value();
  if (continuing && !carried_flow) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] <Continue_previous_simulation> requires a carried planar material restart. "
        "Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
  }
  const svmp::FE::systems::CollectiveCommunicator material_comm = activeFESystemCommunicator(*sim.fe_system);
  const auto restart_interval = restart_options.increment_in_saving_restart_files.value();
  if (carried_flow && restart_interval < 0)
    throw std::invalid_argument("A carried material restart interval must be nonnegative");
  const std::filesystem::path restart_directory =
      restart_options.save_results_in_folder.defined() ? restart_options.save_results_in_folder.value() : "";
  const auto restart_prefix = restart_directory / restart_options.restart_file_name.value();
  std::optional<PlanarMaterialRestart> restart;
  if (continuing)
    restart = readPlanarMaterialRestart(restart_prefix, material_comm);
  const auto carried_equation = std::find_if(sim.resolved_level_set_equations_by_input_index.begin(),
      sim.resolved_level_set_equations_by_input_index.end(),
      [](const auto& equation) { return equation && equation->carried_material_interface; });
  const int num_steps = params.general_simulation_parameters.number_of_time_steps.value();
  if (num_steps < 1) {
    throw std::runtime_error("[svMultiPhysics::Application] runTransient() requires Number_of_time_steps >= 1.");
  }

  const double dt = sim.time_history->dt();
  if (!(dt > 0.0)) {
    throw std::runtime_error("[svMultiPhysics::Application] Transient solve requires Time_step_size > 0.");
  }

  const auto transient_scheme =
      resolveTransientTimeIntegrationSelection(
          params.general_simulation_parameters);
  svmp::FE::timestepping::TimeLoopOptions opts{};
  opts.t0 = params.general_simulation_parameters.start_time.defined()
                ? params.general_simulation_parameters.start_time.value()
                : 0.0;
  opts.dt = dt;
  opts.t_end = opts.t0 + static_cast<double>(num_steps) * dt;
  opts.max_steps = num_steps;
  opts.scheme = transient_scheme.scheme;
  if (transient_scheme.generalized_alpha_rho_inf.has_value()) {
    opts.generalized_alpha_rho_inf =
        *transient_scheme.generalized_alpha_rho_inf;
  }

  applyMonolithicEquationNewtonControls(params, opts.newton);
  // NOTE: Newton update scaling for dt(·) fields is available in the FE library
  // (NewtonOptions::scale_dt_increments), but enabling it globally can severely
  // slow convergence for linear problems (e.g., Stokes). Keep it off by default.
  opts.newton.scale_dt_increments = false;

  // Use the unified "equations" operator tag installed by the NS module (and
  // Poisson, etc.). Setting both tags equal enables same_op=true in NewtonSolver,
  // which uses the combined assembleJacobianAndResidual() path and reduces the
  // number of mesh traversals per Newton iteration.
  opts.newton.residual_op = "equations";
  opts.newton.jacobian_op = "equations";
  opts.newton.extensions =
      svmp::FE::analysis::buildNewtonAnalysisExtensions(
          *sim.fe_system,
          svmp::Physics::formulations::navier_stokes::free_surface::newtonAnalysisMethodFromEnvironment())
          .extensions;

  const auto transient_cut_topology_preflight_comm =
      activeFESystemCommunicator(*sim.fe_system);
  std::vector<ActiveCutVolumeRequest> transient_active_cut_requests;
  std::exception_ptr local_cut_request_preparation_failure;
  try {
    transient_active_cut_requests = activeCutVolumeRequests(params);
  } catch (...) {
    local_cut_request_preparation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_cut_request_preparation_failure,
      transient_cut_topology_preflight_comm,
      "transient_cut_topology_request_preflight");
  const bool local_transient_cut_topology_fingerprint_supported =
      transientCutTopologyFingerprintSupportsRequests(
          transient_active_cut_requests);
  if (globalAnyBool(
          !local_transient_cut_topology_fingerprint_supported,
          transient_cut_topology_preflight_comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Transient fixed cut-topology "
        "acceptance requires, for every active-cut request, "
        "geometry_mode=LinearCorner (the rule fingerprint) or "
        "HighOrderImplicit with the SayeHyperrectangle, HighOrderSubcell or "
        "Auto backend and the Fail fallback (the cut-structure key); refusing "
        "to start the transient solve rather than disabling the gate.");
  }
  // A first-order generalized-alpha state is (u_n, uDot_n).  Starting an
  // active-cut free-surface problem with uDot_n=0 is generally inconsistent
  // with gravity, pressure, and capillary forces and excites the algorithmic
  // startup mode (the capillary-wave benchmark lost roughly half its apparent
  // stiffness this way).  TimeLoop regularizes only exact zero-mass rows
  // outside a retained cut domain, so the PDE-consistent solve is also the
  // correctness default for active-cut systems.  <Generalized_alpha_initial_rate>
  // Zero is the explicit opt-out (the capillary-rise protocol uses it).
  opts.initialize_first_order_rate_from_pde =
      opts.scheme == svmp::FE::timestepping::SchemeKind::GeneralizedAlpha &&
      generalizedAlphaPdeRateInitializationRequested(
          params.general_simulation_parameters,
          !transient_active_cut_requests.empty());
  auto level_set_advection_velocity = levelSetAdvectionVelocityRequests(params);
  if (carried_flow) {
    const auto& field = sim.fe_system->fieldRecord(carried_flow->level_set).name;
    std::erase_if(level_set_advection_velocity, [&](const auto& request) { return request.level_set_field_name == field; });
  }
  // Generated level-set active domains need line search to reject trial states
  // that temporarily erase or severely distort the retained wet side.
  opts.newton.use_line_search =
      parseBoolEnv("SVMP_NEWTON_LINE_SEARCH",
                   !transient_active_cut_requests.empty() ||
                       !level_set_advection_velocity.empty());
  applyNewtonLineSearchXmlOptions(params.general_simulation_parameters,
                                  opts.newton);
  applyNewtonLineSearchEnvOptions(opts.newton);
  applyNewtonToleranceXmlOptions(params.general_simulation_parameters,
                                 opts.newton);
  applyNewtonIterationXmlOptions(params.general_simulation_parameters,
                                 opts.newton);
  opts.newton.accept_inexact_linear_solutions =
      parseBoolEnv("SVMP_NEWTON_ACCEPT_INEXACT_LINEAR", false);

  // Modified Newton: reuse Jacobian across multiple iterations.
  if (const char* jrp = svmp::FE::environment::value("SVMP_JACOBIAN_REBUILD_PERIOD")) {
    opts.newton.jacobian_rebuild_period = std::atoi(jrp);
  }

  // Pseudo-transient continuation (PTC): if the linear solve stalls on distorted meshes,
  // add a lumped dt-only diagonal to regularize early Newton iterations and relax it
  // as the nonlinear residual decreases.
  opts.newton.pseudo_transient.enabled = true;
  opts.newton.pseudo_transient.activate_on_linear_failure = true;
  applyNewtonPseudoTransientEnvOptions(opts.newton);

  const auto& general_params = params.general_simulation_parameters;
  const bool adaptive_time_loop_from_xml =
      general_params.enable_adaptive_time_loop.defined() &&
      general_params.enable_adaptive_time_loop.value();
  std::optional<svmp::FE::timestepping::SimpleStepControllerOptions> adaptive_policy;
  int max_steps_multiplier = 1;
  double resumed_step_ceiling = 0.;
  PlanarMaterialScheduleOrigin budget_origin{sim.time_history->stepIndex(), opts.t0};
  if (adaptive_time_loop_from_xml) {
    auto& controller_opts = adaptive_policy.emplace();
    controller_opts.min_dt =
        general_params.adaptive_time_loop_min_dt.defined()
            ? general_params.adaptive_time_loop_min_dt.value()
            : dt * 0.0625;
    controller_opts.max_dt =
        general_params.adaptive_time_loop_max_dt.defined()
            ? general_params.adaptive_time_loop_max_dt.value()
            : dt;
    controller_opts.max_retries = std::max(
        0, general_params.adaptive_time_loop_max_retries.defined()
               ? general_params.adaptive_time_loop_max_retries.value()
               : 8);
    controller_opts.decrease_factor =
        general_params.adaptive_time_loop_decrease_factor.defined()
            ? general_params.adaptive_time_loop_decrease_factor.value()
            : 0.5;
    controller_opts.increase_factor =
        general_params.adaptive_time_loop_increase_factor.defined()
            ? general_params.adaptive_time_loop_increase_factor.value()
            : 1.0;
    controller_opts.target_newton_iterations = std::max(
        1, general_params.adaptive_time_loop_target_newton_iterations.defined()
               ? general_params.adaptive_time_loop_target_newton_iterations.value()
               : 6);
    opts.step_controller =
        std::make_shared<svmp::FE::timestepping::SimpleStepController>(controller_opts);
    max_steps_multiplier = std::max(
        1, general_params.adaptive_time_loop_max_steps_multiplier.defined()
               ? general_params.adaptive_time_loop_max_steps_multiplier.value()
               : 8);
    opts.max_steps = static_cast<int>(std::min<std::int64_t>(std::numeric_limits<int>::max(),
        static_cast<std::int64_t>(num_steps) * max_steps_multiplier));
    oopCout() << "[svMultiPhysics::Application] TimeLoop adaptive controller enabled:"
              << " min_dt=" << controller_opts.min_dt
              << " max_dt=" << controller_opts.max_dt
              << " max_retries=" << controller_opts.max_retries
              << " decrease_factor=" << controller_opts.decrease_factor
              << " increase_factor=" << controller_opts.increase_factor
              << " target_newton_iterations=" << controller_opts.target_newton_iterations
              << " max_steps=" << opts.max_steps << std::endl;
  }
  opts.last_step_absorb_fraction =
      parseDoubleEnv("SVMP_TIMELOOP_LAST_STEP_ABSORB_FRACTION",
                     opts.step_controller ? 1.0e-2 : 0.0);

  oopCout() << "[svMultiPhysics::Application] Transient solve: t0="
            << opts.t0 << " dt=" << opts.dt
            << " t_end=" << opts.t_end << " max_steps=" << opts.max_steps
            << " scheme=" << transient_scheme.canonical_name;
  if (transient_scheme.generalized_alpha_rho_inf.has_value()) {
    oopCout() << " rho_inf="
              << *transient_scheme.generalized_alpha_rho_inf;
  } else {
    oopCout() << " rho_inf=n/a";
  }
  oopCout() << " pde_udot_init="
            << (opts.initialize_first_order_rate_from_pde ? 1 : 0)
            << " last_step_absorb_fraction="
            << opts.last_step_absorb_fraction
            << " newton(max_it=" << opts.newton.max_iterations
            << ", min_it=" << opts.newton.min_iterations
            << ", abs_tol=" << opts.newton.abs_tolerance
            << ", rel_tol=" << opts.newton.rel_tolerance << ")"
            << std::endl;

  // Ensure time-history vectors use the same backend layout as the solver workspace.
  oopCout() << "[svMultiPhysics::Application] Transient: repacking TimeHistory for backend layout." << std::endl;
  traceStateVectorFields(*sim.fe_system, sim.time_history->u(), "before_transient_repack");
  sim.time_history->repack(*sim.backend);
  traceStateVectorFields(*sim.fe_system, sim.time_history->u(), "after_transient_repack");
  oopCout() << "[svMultiPhysics::Application] Transient: TimeHistory repacked." << std::endl;

  auto bdf1 = std::make_shared<const svmp::FE::systems::BDFIntegrator>(1);
  svmp::FE::systems::TransientSystem transient(*sim.fe_system, std::move(bdf1));
  const auto maintenance_active_requests = activeCutVolumeRequests(params);
  const auto maintenance_configurations = resolveLevelSetMaintenanceConfigurations(
      sim.resolved_level_set_equations_by_input_index,
      maintenance_active_requests);
  auto level_set_maintenance = makeLevelSetMaintenanceRequests(
      maintenance_configurations);
  requireCollectiveLevelSetMaintenanceRequestSchedule(
      level_set_maintenance,
      LevelSetMaintenanceScheduleStage::TransientInitialization,
      sim.time_history->stepIndex(),
      activeFESystemCommunicator(*sim.fe_system));
  // The transient outer fixed-point preset (decision D28) with the overrides
  // of the input: Outer_fixed_point_max_passes,
  // Max_cut_topology_restarts_per_step (0 restores the stop-and-reject
  // behavior), Outer_fixed_point_relaxation_start_pass and
  // Outer_fixed_point_constraint_cycle_exit_pass.
  svmp::FE::timestepping::OuterFixedPointOverrides outer_fixed_point_overrides;
  {
    const auto& general = params.general_simulation_parameters;
    if (general.outer_fixed_point_max_passes.defined()) {
      outer_fixed_point_overrides.max_passes =
          general.outer_fixed_point_max_passes.value();
    }
    if (general.max_cut_topology_restarts_per_step.defined()) {
      outer_fixed_point_overrides.topology_restarts =
          general.max_cut_topology_restarts_per_step.value();
    }
    if (general.outer_fixed_point_relaxation_start_pass.defined()) {
      outer_fixed_point_overrides.relaxation_start_pass =
          general.outer_fixed_point_relaxation_start_pass.value();
    }
    if (general.outer_fixed_point_constraint_cycle_exit_pass.defined()) {
      outer_fixed_point_overrides.cycle_exit_pass =
          general.outer_fixed_point_constraint_cycle_exit_pass.value();
    }
  }
  // The schedule compiled from the declarations of the generated state.
  const auto transient_schedule_inputs = generatedStateScheduleInputs(
      *sim.fe_system,
      svmp::FE::timestepping::GeneratedStateSolve::Transient,
      svmp::FE::timestepping::GeneratedStatePurpose::TransientAttempt,
      svmp::FE::timestepping::perStepOnlyGeneratedState(),
      outer_fixed_point_overrides);
  const auto transient_plan = planGeneratedState(
      sim, transient_schedule_inputs, transient_active_cut_requests,
      level_set_advection_velocity, level_set_maintenance);
  const auto& transient_selection = transient_plan.selection;
  opts.newton.field_residual_criteria = transient_plan.field_criteria;
  const bool use_transient_external_state_fixed_point =
      transient_selection.policy.outer_fixed_point;
  opts.newton.external_state_fixed_point = transient_plan.fixed_point;
  const char* cut_topology_restart_limit_source =
      outer_fixed_point_overrides.topology_restarts.value_or(-1) >= 0
          ? "xml"
          : "outer_iteration_limit";
  if (use_transient_external_state_fixed_point) {
    oopCout()
        << "[svMultiPhysics::Application] Level-set nonlinear geometry policy: "
           "outer_fixed_point (regenerate cuts, curvature, constraints, and "
           "wet-extension map; solve each inner Newton problem with frozen "
           "generated state), max_outer_iterations="
        << opts.newton.external_state_fixed_point.max_iterations
        << ", max_discontinuity_restarts="
        << opts.newton.external_state_fixed_point
               .max_discontinuity_restarts
        << " (" << cut_topology_restart_limit_source << ")"
        << ", dynamic_relaxation="
        << (opts.newton.external_state_fixed_point.dynamic_relaxation.enabled
                ? "enabled"
                : "disabled")
        << ", dynamic_relaxation_start_pass="
        << (opts.newton.external_state_fixed_point.dynamic_relaxation.enabled
                ? opts.newton.external_state_fixed_point.dynamic_relaxation
                          .start_iteration +
                      1
                : 0)
        << ", constraint_cycle_exit_pass="
        << opts.newton.external_state_fixed_point
                   .constraint_cycle_exit_start_iteration +
               1
        << std::endl;
  } else if (transient_selection.jacobian_check_frozen_algebraic_extension) {
    oopCout()
        << "[svMultiPhysics::Application] Level-set nonlinear geometry policy: "
           "legacy fixed_topology comparison mode."
        << std::endl;
  }
  std::vector<LevelSetTransportFacts> semi_implicit_transports;
  for (const auto& equation : sim.resolved_level_set_equations_by_input_index) {
    if (!equation) {
      continue;
    }
    LevelSetTransportFacts transport;
    transport.level_set_field_name = equation->options.level_set.field_name;
    transport.velocity_source = equation->options.velocity.source;
    transport.advection_velocity_field_name =
        equation->options.velocity.field_name;
    transport.extension_source_velocity_field_name =
        equation->options.velocity.algebraic_extension_source_field_name;
    for (const auto& request : level_set_advection_velocity) {
      if (request.level_set_field_name == transport.level_set_field_name &&
          request.target_velocity_field_name ==
              transport.advection_velocity_field_name) {
        transport.extension_method = request.extension_method;
        transport.extension_source_velocity_field_name =
            request.source_velocity_field_name;
      }
    }
    semi_implicit_transports.push_back(std::move(transport));
  }
  // The lagged copies of the unknowns (FieldBinding::lagged), refreshed at
  // the generated-state synchronizations and before each physical solve.
  const auto shadows = svmp::FE::systems::shadowFields(*sim.fe_system);
  const auto shadow_fields =
      shadows.empty()
          ? std::shared_ptr<svmp::FE::timestepping::IGeneratedStateParticipant>{}
          : svmp::FE::timestepping::makeShadowFieldParticipant(*sim.fe_system);
  const auto* semi_implicit_velocity = scheduleRequiredShadow(
      *sim.fe_system,
      shadows,
      semi_implicit_transports,
      /*transient_solve=*/true,
      use_transient_external_state_fixed_point);
  // Initial observables can read a shadow before TimeLoop starts the first attempt.
  if (shadow_fields) {
    svmp::FE::timestepping::GeneratedStateSync sync{};
    sync.attempt_entry = true;
    shadow_fields->synchronize(stateViewForHistory(*sim.time_history), sync);
  }
  if (semi_implicit_velocity) {
    svmp::FE::logRecord(
        svmp::FE::LogRecord("ApplicationDriver", "semi-implicit capillary term")
            .diagnostic("free_surface_semi_implicit_reference")
            .text("surface_tension_semi_implicit", "NormalIncrement")
            .text("reference_field",
                  sim.fe_system->fieldRecord(semi_implicit_velocity->shadow).name)
            .text("velocity_field",
                  sim.fe_system->fieldRecord(semi_implicit_velocity->source).name)
            .text("reference_refresh",
                  "projected_outer|endpoint|restored|before_solve")
            .rootOnly());
  }
  opts.newton.accepted_state_sync_invalidates_residual =
      transient_selection.accepted_state_sync_invalidates_residual;
  // The cut geometry of the run; the aliases keep its members' names.
  auto cut_geometry =
      std::make_shared<svmp::FE::level_set::LevelSetGeometryService>(
          levelSetGeometryHost(sim), transient_active_cut_requests);
  auto cut_lifecycle =
      std::shared_ptr<svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle>(
          cut_geometry, &cut_geometry->lifecycle());
  auto cut_refresh_cache = std::shared_ptr<ActiveCutContextRefreshCache>(
      cut_geometry, &cut_geometry->refreshCache());
  // Seed wet-volume drift diagnostics from the actual initialized level-set
  // state.  Waiting until the first accepted step silently made that state
  // the reference and hid all first-step volume loss.
  struct IslandPinHistory {
    std::size_t accepted_steps{0};
    int first_step{0};
    int last_step{0};
    std::size_t max_islands{0};
    std::size_t max_pinned_dofs{0};
    svmp::FE::Real max_physical_volume{0};
  };
  using IslandPinKey = std::tuple<svmp::FE::FieldId, int, svmp::FE::geometry::CutIntegrationSide>;
  std::map<IslandPinKey, IslandPinHistory> island_pin_history;
  std::map<std::string, svmp::FE::Real> initial_wet_volume_by_key;
  (void)cut_geometry->refreshCached(sim.time_history->u(), "initial");
  if (restart) {
    if (restart->scheme != static_cast<std::uint64_t>(opts.scheme) ||
        (opts.scheme == svmp::FE::timestepping::SchemeKind::GeneralizedAlpha &&
         restart->spectral_radius != opts.generalized_alpha_rho_inf) ||
        restart->density != carried_flow->density)
      throw std::invalid_argument("Carried material checkpoint has a different time scheme or density");
    auto& system = *sim.fe_system;
    const auto seed = cut_geometry->captureMaterialSource(carried_flow->domain_id);
    const svmp::FE::assembly::MeshAccess mesh(*sim.primary_mesh);
    const auto cut = std::make_shared<svmp::FE::interfaces::PlanarMaterialCut>(
        svmp::FE::systems::restorePlanarMaterialCheckpoint(seed->domain.request(), mesh, restart->geometry, material_comm));
    restoreMaterialBackgroundField(sim, carried_flow->level_set, restart->background);
    cut_geometry->setMaterialSource(carried_flow->domain_id, cut);
    (void)cut_geometry->refreshCached(sim.time_history->u(), "material_restart");
    const auto stage = material_flow::preparePlanarMaterialFlowStage(system, *cut, restart->map_elapsed, restart->map_elapsed);
    system.setCutIntegrationContext(stage.context);
    system.rebindCutFieldLayout();
    auto solvers = createSimulationSolvers(params, system, false);
    auto restored = material_flow::restorePlanarMaterialTimeHistory(system, *solvers.backend, carried_flow->velocity,
        carried_flow->pressure, *stage.layout, *cut, restart->history);
    const double time_tolerance = 1000 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(opts.t_end));
    if (restored.stepIndex() != restart->accepted_step || restored.time() < opts.t0 ||
        (restart->policy && restart->policy->accepted_time != restored.time()) ||
        restored.time() > opts.t_end + time_tolerance)
      throw std::invalid_argument("Carried material checkpoint lies outside the requested time schedule");
    const auto signature = opts.step_controller ? opts.step_controller->checkpointSignature() : std::string{"fixed"};
    const bool same_policy = restart->policy && restart->policy->nominal_dt == dt &&
                             restart->policy->controller == signature;
    budget_origin = same_policy && restart->policy->budget_origin ? *restart->policy->budget_origin
        : PlanarMaterialScheduleOrigin{restored.stepIndex(), restored.time()};
    // Count the entire requested schedule from its origin, then subtract the
    // physical steps already spent under it. The XML gives the exact nominal
    // count when the schedule started at its configured initial time.
    const double nominal_steps = budget_origin.time == opts.t0 ? num_steps
        : std::ceil(std::max(0., opts.t_end - budget_origin.time) / dt);
    const int allowance = static_cast<int>(std::min<double>(std::numeric_limits<int>::max() - budget_origin.step,
                                                            nominal_steps * max_steps_multiplier));
    const int steps_left = allowance - (restored.stepIndex() - budget_origin.step);
    if (steps_left <= 0 && restored.time() + time_tolerance < opts.t_end)
      throw std::invalid_argument("Carried material continuation exhausted its physical step budget");
    opts.max_steps = std::max(1, steps_left);
    // Historical packets may have rounded their accepted endpoint just beyond
    // the requested horizon. Their stored epoch is the no-op continuation.
    opts.t_end = std::max(opts.t_end, restored.time());
    opts.t0 = restored.time();
    if (same_policy) {
      opts.dt = restart->next_dt;
    } else {
      opts.dt = adaptive_policy
          ? svmp::FE::timestepping::utils::clampDt(restart->policy ? dt : restart->next_dt,
                adaptive_policy->min_dt, adaptive_policy->max_dt)
          : dt;
      if (adaptive_policy) resumed_step_ceiling = adaptive_policy->max_dt;
      oopCout() << "[svMultiPhysics::Application] " << (restart->policy ? "Changed" : "Legacy")
                << " carried step policy, first proposed dt=" << opts.dt << std::endl;
    }
    system.updateConstraints(restored.time(), restored.dtPrev());
    *sim.time_history = std::move(restored);
    sim.backend = std::move(solvers.backend);
    sim.linear_solver = std::move(solvers.linear_solver);
    initial_wet_volume_by_key = restart->initial_wet_volume;
    if (pvd) {
      const auto missing = restoreMaterialOutputCollection(*pvd, *restart, restart_prefix, material_comm);
      if (missing)
        oopCout() << "[svMultiPhysics::Application] " << missing
                  << " previous VTK outputs are unavailable for the resumed PVD collection." << std::endl;
    }
  } else if (initializeDiscreteStaticCapillaryEquilibrium(
          sim,
          params,
          level_set_maintenance,
          *cut_lifecycle,
          *cut_refresh_cache,
          level_set_advection_velocity)) {
    (void)cut_geometry->refreshCached(
        sim.time_history->u(), "static_capillary_accepted");
  }
  initializeConservativePhaseStates(sim, level_set_maintenance);
  // A system that declares overlapping fields (a cell-local field copying
  // another field's space, rate rows on their sum) has a singular combined
  // mass: its initial state, split, multiplier and carried rate are made
  // consistent here, once the initial state is final and before the first
  // step (every scheme).
  if (svmp::FE::timestepping::findOverlappingFields(*sim.fe_system) != nullptr) {
    const auto overlap_report = svmp::FE::timestepping::initializeOverlappingFields(
        *sim.fe_system, *sim.backend, *sim.linear_solver, *sim.time_history,
        {.time = sim.time_history->time()});
    oopCout() << "[svMultiPhysics::Application] Overlapping-field initialization:"
              << " constraint_defect_before=" << overlap_report.constraint_defect_before
              << " split_defect_before=" << overlap_report.split_defect_before
              << " constraint_defect=" << overlap_report.constraint_defect
              << " split_defect=" << overlap_report.split_defect
              << " rate_defect=" << overlap_report.rate_defect
              << " state_change=" << overlap_report.state_change << std::endl;
  }
  if (parseBoolEnv("SVMP_CUT_RULE_DUMP", false)) {
    dumpActiveCutVolumeRulesForProbe(*sim.fe_system,
                                     sim.time_history->stepIndex());
  }
  auto transported_cut_requests = transient_active_cut_requests;
  if (carried_flow) {
    std::erase_if(transported_cut_requests, [&](const auto& r) { return r.domain_id == carried_flow->domain_id; });
  }
  logLevelSetMaintenanceCoverageDiagnostics(transported_cut_requests, level_set_maintenance);
  logWetVolumeDiagnostics(
      activeCutVolumeRequests(params),
      sim.fe_system->cutIntegrationContext(),
      sim.fe_system->meshAccess(),
      sim.primary_mesh ? sim.primary_mesh->n_cells() : 0u,
      activeFESystemCommunicator(*sim.fe_system),
      sim.time_history->stepIndex(),
      sim.time_history->time(),
      initial_wet_volume_by_key);

  svmp::FE::timestepping::TimeLoopCallbacks callbacks{};
  application::core::LevelSetMaintenanceWorkLedger
      level_set_maintenance_work;
  std::uint64_t level_set_maintenance_transaction_sequence = restart ? restart->maintenance_sequence : 0u;
  std::uint64_t step_acceptance_attempt{0u};
  std::optional<int> step_acceptance_attempt_step{};
  const auto velocity_extension_artifact_comm =
      activeFESystemCommunicator(*sim.fe_system);
  // What a maintenance work row records of a candidate state.
  const auto maintenance_rows_at = [&](svmp::FE::Real time, svmp::FE::Real dt) {
    return svmp::Physics::formulations::navier_stokes::free_surface::LevelSetMaintenanceWorkRowSource{
          .functional_values =
              [&, time, dt](std::span<const svmp::FE::Real> candidate) {
                return levelSetMaintenanceFunctionalValues(
                    sim,
                    currentAcceptedFunctionalLayouts(sim),
                    candidate, time, dt);
              },
          .algebraic_state_revision =
              [&](std::span<const svmp::FE::Real> candidate) {
                return collectiveLevelSetMaintenanceAlgebraicRevision(
                    candidate, velocity_extension_artifact_comm);
              },
          .extension_map_revision =
              [&] {
                return currentLevelSetVelocityExtensionRevision(
                    *sim.fe_system, level_set_advection_velocity);
              },
      };
  };
  const bool local_has_conservative_phase = std::any_of(
      level_set_maintenance.begin(),
      level_set_maintenance.end(),
      [](const auto& request) {
        return request.configuration->transport.conservative_phase.enabled;
      });
  const auto [minimum_has_conservative_phase,
              maximum_has_conservative_phase] =
      globalMinMaxUint64(
          local_has_conservative_phase ? 1u : 0u,
          velocity_extension_artifact_comm);
  if (minimum_has_conservative_phase !=
      maximum_has_conservative_phase) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Conservative phase enablement differs across the active FE communicator.");
  }
  const bool has_conservative_phase =
      maximum_has_conservative_phase == 1u;
  const bool local_pointwise_wall_contract_requested =
      hasExplicitUnsupportedConservativePhasePointwiseWallContract(
          level_set_maintenance);
  const auto [minimum_pointwise_wall_contract_requested,
              maximum_pointwise_wall_contract_requested] =
      globalMinMaxUint64(
          local_pointwise_wall_contract_requested ? 1u : 0u,
          velocity_extension_artifact_comm);
  if (minimum_pointwise_wall_contract_requested !=
      maximum_pointwise_wall_contract_requested) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Conservative phase pointwise wall-velocity contract configuration differs across the active FE communicator.");
  }
  if (maximum_pointwise_wall_contract_requested != 0u) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Conservative_phase_impermeable_normal_velocity_tolerance requests a pointwise velocity-normal wall contract that the current conservative-phase split does not implement; the configured boundary policy enforces only discrete q-flux and can be blind where q=0.");
  }
  const bool local_conservative_phase_scheme_supported =
      !local_has_conservative_phase ||
      (opts.scheme ==
           svmp::FE::timestepping::SchemeKind::BackwardEuler &&
       sim.fe_system->temporalOrder() == 1);
  const auto [minimum_conservative_phase_scheme_supported,
              maximum_conservative_phase_scheme_supported] =
      globalMinMaxUint64(
          local_conservative_phase_scheme_supported ? 1u : 0u,
          velocity_extension_artifact_comm);
  if (minimum_conservative_phase_scheme_supported !=
      maximum_conservative_phase_scheme_supported) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Conservative phase temporal-split support differs across the active FE communicator.");
  }
  if (has_conservative_phase &&
      maximum_conservative_phase_scheme_supported == 0u) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Conservative phase split transport currently supports only temporal-order-one Backward Euler; generalized-alpha, DG, BDF, and other time schemes fail closed before TimeLoop.");
  }
  std::vector<ConservativePhaseFixedGraphBinding>
      conservative_phase_fixed_graph_bindings;
  std::optional<ConservativePhaseCandidateStageSnapshot>
      pending_conservative_phase_stage;
  if (has_conservative_phase) {
    conservative_phase_fixed_graph_bindings =
        captureConservativePhaseFixedGraphBindings(
            *sim.fe_system,
            level_set_maintenance,
            velocity_extension_artifact_comm);
    requireConservativePhaseFixedGraphBindingsCurrent(
        *sim.fe_system,
        level_set_maintenance,
        conservative_phase_fixed_graph_bindings,
        velocity_extension_artifact_comm,
        "initial_fixed_background_before_time_loop");
  }
  // The free-surface step participants share an FE step context
  // (FE/TimeStepping/StepContext.h): the run's FE system, time-integration
  // selection, active FE communicator and the driver services they call.
  const svmp::FE::timestepping::StepContext free_surface_step_context{
      .sim = svmp::FE::timestepping::RunComponents(sim),
      .transient = transient,
      .opts = {.scheme = opts.scheme},
      .transient_scheme =
          {.scheme = transient_scheme.scheme,
           .canonical_name = transient_scheme.canonical_name,
           .stage_capabilities =
               svmp::FE::timestepping::operatorStageCapabilities(opts),
           .stage_record_name =
               svmp::FE::timestepping::operatorStageRecordName(opts)},
      .active_comm = velocity_extension_artifact_comm,
      .collectiveMeshBoundaryStateFingerprint =
          [](const svmp::FE::backends::GenericVector& state,
             const svmp::MeshComm& comm) {
            return collectiveMeshBoundaryStateFingerprint(state, comm);
          },
      .current_velocity_extension_revision =
          [&] {
            return currentLevelSetVelocityExtensionRevision(
                *sim.fe_system, level_set_advection_velocity);
          },
  };
  // Fitted-ALE operator-stage measurements: FE mesh-normal stage participant
  // (FE/TimeStepping/MeshNormalStageParticipant.h) on the run's FE system,
  // time-integration selection and active FE communicator.
  const auto fitted_ale_stage_participant =
      std::make_shared<svmp::FE::timestepping::MeshNormalStageParticipant>(
          svmp::FE::timestepping::MeshNormalStageContext{
              .system = sim.fe_system.get(),
              .stage_capabilities =
                  svmp::FE::timestepping::operatorStageCapabilities(opts),
              .scheme_name = transient_scheme.canonical_name,
              .comm = feCollectiveCommunicator(velocity_extension_artifact_comm),
              .state_fingerprint =
                  [comm = velocity_extension_artifact_comm](
                      const svmp::FE::backends::GenericVector& state) {
                    return collectiveMeshBoundaryStateFingerprint(state, comm);
                  },
          });
  auto& fitted_ale_stage = *fitted_ale_stage_participant;
  const bool& evaluate_fitted_ale_operator_stage =
      fitted_ale_stage.evaluate_fitted_ale_operator_stage;
  const auto& fitted_ale_operator_stage_state_size =
      fitted_ale_stage.fitted_ale_operator_stage_state_size;
  // Two-fluid accepted-stage diagnostics: FE step participant
  // (FE/LevelSet/TwoFluidStageParticipant.h).
  const auto two_fluid_stage_participant =
      std::make_shared<svmp::Physics::formulations::navier_stokes::two_fluid::TwoFluidStageParticipant>(
          free_surface_step_context);
  auto& two_fluid_stage = *two_fluid_stage_participant;
  const bool& evaluate_two_fluid_stage =
      two_fluid_stage.evaluate_two_fluid_stage;
  const bool& reconcile_two_fluid_momentum =
      two_fluid_stage.reconcile_two_fluid_momentum;
  // Free-surface energy account: FE step participant
  // (Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyParticipant.h).
  const auto energy_participant =
      std::make_shared<svmp::Physics::formulations::navier_stokes::free_surface::EnergyParticipant>(
          free_surface_step_context);
  auto& energy = *energy_participant;
  if (restart) {
    energy.free_surface_energy_transaction_sequence = restart->energy_sequence;
    energy.free_surface_energy_history_contiguous = restart->energy_history_contiguous;
  }
  const auto& free_surface_declarations = energy.free_surface_declarations;
  const bool& has_dynamic_contact_stage = energy.has_dynamic_contact_stage;
  const bool& evaluate_free_surface_residual_work =
      energy.evaluate_free_surface_residual_work;
  const std::uint64_t& free_surface_energy_attempt =
      energy.free_surface_energy_attempt;
  // Accepted contact stages: FE step participant
  // (FE/LevelSet/LevelSetContactStageParticipant.h).
  const auto contact_stage_participant =
      std::make_shared<svmp::Physics::formulations::navier_stokes::free_surface::ContactStageParticipant>(
          free_surface_step_context,
          has_dynamic_contact_stage,
          free_surface_declarations,
          fitted_ale_operator_stage_state_size);
  auto& contact_stage = *contact_stage_participant;
  const bool& capture_dynamic_contact_generalized_alpha =
      contact_stage.capture_dynamic_contact_generalized_alpha;
  auto& pending_dynamic_contact_generalized_alpha_observation =
      contact_stage.pending_dynamic_contact_generalized_alpha_observation;
  const int& dynamic_contact_solve_attempt_index =
      contact_stage.dynamic_contact_solve_attempt_index;
  auto& pending_contact_stages = contact_stage.pending_contact_stages;
  auto& pending_contact_stage_constraints =
      contact_stage.pending_contact_stage_constraints;
  auto& pending_contact_stage_solution =
      contact_stage.pending_contact_stage_solution;
  auto& pending_contact_stage_endpoint_algebraic_revision =
      contact_stage.pending_contact_stage_endpoint_algebraic_revision;
  const auto resolve_contact_stage_temporal_coordinates_collectively =
      [&](const svmp::FE::timestepping::TimeHistory& history,
          int expected_attempt_index,
          std::string_view phase) {
        return contact_stage.resolveTemporalCoordinatesCollectively(
            history, expected_attempt_index, phase);
      };
  const bool track_transient_cut_topology =
      transient_selection.track_cut_topology && !carried_flow;
  auto cut_topology_attempt_tracker =
      std::shared_ptr<TransientCutTopologyAttemptTracker>(
          cut_geometry, &cut_geometry->topologyTracker());
  if (track_transient_cut_topology) {
    cut_geometry->trackTopology();
  }
  // The generated state of the transient solve, synchronized by the
  // registry; its participants are registered and bound to the Newton
  // options with the synchronization hook below.
  const auto generated_state =
      std::make_shared<svmp::FE::timestepping::GeneratedStateRegistry>(
          transient_selection.policy);
  const auto invalidate_transient_cut_topology_dependent_state = [&] {
    generated_state->invalidate();
  };
  // Accepted states that the kinematic reconciliation and the sign-definite
  // patch bounds of the next step compare against: captured before the first
  // step and after every accepted step, once its maintenance has committed or
  // rolled back.
  std::vector<LevelSetKinematicBaseline> kinematic_baselines;
  const auto capture_kinematic_baselines =
      [&](svmp::FE::timestepping::TimeHistory& history) {
        kinematic_baselines = captureLevelSetKinematicBaselines(
            sim, history, level_set_maintenance);
      };
  callbacks.on_step_start = [&](const svmp::FE::timestepping::TimeHistory& h) {
    energy.requireNoResidualWorkStageAtStepStart();
    contact_stage.beginAttempt(h);
    if (has_conservative_phase) {
      const auto [minimum_pending_stage, maximum_pending_stage] =
          globalMinMaxUint64(
              pending_conservative_phase_stage.has_value() ? 1u : 0u,
              velocity_extension_artifact_comm);
      if (minimum_pending_stage != maximum_pending_stage ||
          maximum_pending_stage != 0u) {
        throw std::logic_error(
            "[svMultiPhysics::Application] A conservative phase operator-stage snapshot survived into a new solve/retry attempt.");
      }
      requireCollectiveLevelSetMaintenanceRequestSchedule(
          level_set_maintenance,
          LevelSetMaintenanceScheduleStage::
              ProspectiveAcceptedEndpoint,
          h.stepIndex() + 1,
          velocity_extension_artifact_comm);
      requireConservativePhaseFixedGraphBindingsCurrent(
          *sim.fe_system,
          level_set_maintenance,
          conservative_phase_fixed_graph_bindings,
          velocity_extension_artifact_comm,
          "step_start_fixed_background_before_physical_solve");
    }
    if (!step_acceptance_attempt_step.has_value() ||
        *step_acceptance_attempt_step != h.stepIndex()) {
      step_acceptance_attempt_step = h.stepIndex();
      step_acceptance_attempt = 0u;
    }
    energy.beginAttempt(h);
    oopCout() << "[svMultiPhysics::Application] TimeLoop: step_start step=" << h.stepIndex()
              << " time=" << h.time() << " dt=" << h.dt() << std::endl;
    logCutGeometryMemory("step_start");
  };
  applyJacobianCheckGeometryProvenance(
      opts.newton,
      transient_active_cut_requests,
      transient_selection.jacobian_check_refreshes_geometry_within_solve,
      transient_selection.jacobian_check_frozen_algebraic_extension,
      use_transient_external_state_fixed_point);
  const auto expected_cut_request_policy_key =
      activeCutVolumeRequestPolicyKey(transient_active_cut_requests);
  using svmp::FE::timestepping::FunctionGeneratedStateParticipant;
  using svmp::FE::timestepping::GeneratedStateRole;
  using svmp::FE::timestepping::GeneratedStateSync;
  // The cut geometry first (it provides the cut-topology epochs of the outer
  // fixed point), then the advection velocity extended from it and the
  // semi-implicit reference state.
  generated_state->add(
      std::make_shared<svmp::FE::level_set::LevelSetGeometryParticipant>(
          cut_geometry,
          svmp::FE::level_set::LevelSetGeometryParticipant::Options{
              .solve = svmp::FE::timestepping::GeneratedStateSolve::Transient,
              .track_topology = track_transient_cut_topology,
              .reinstall_after_contact_stage_endpoint =
                  has_dynamic_contact_stage &&
                  !parseBoolEnv("SVMP_DISABLE_CUT_CONTEXT_REINSTALL", false),
              .expected_request_policy_key = expected_cut_request_policy_key,
              .externally_staged = carried_flow != nullptr}));
  addLevelSetVelocityExtensionParticipant(
      *generated_state,
      sim,
      level_set_advection_velocity,
      svmp::FE::timestepping::GeneratedStateSolve::Transient,
      use_transient_external_state_fixed_point);
  if (shadow_fields) {
    // A lagged copy := the projected iterate that generated this geometry,
    // so the semi-implicit capillary term vanishes in the fresh residual.
    generated_state->add(shadow_fields);
  }
  generated_state->bind(opts.newton);
  requireDeclaredGeneratedState(*sim.fe_system, *generated_state,
                                transient_schedule_inputs,
                                level_set_maintenance, transient_plan);
  // The cut geometry's part of each time step (the cut-topology attempt and
  // the restore retention), composed with the callbacks below.
  svmp::FE::timestepping::StepParticipantList cut_geometry_step_participants;
  if (!carried_flow) svmp::FE::level_set::LevelSetGeometryStepParticipant::addTo(
      cut_geometry_step_participants,
      cut_geometry,
      {.track_topology = track_transient_cut_topology});
  callbacks.on_before_physics_solve =
      [&](svmp::FE::timestepping::TimeHistory& h, double /*solve_time*/, double /*dt*/) {
        // The cut geometry step participant has armed the restore
        // retention, refreshed the geometry from this attempt-entry state
        // and checked the accepted topology baseline.
        (void)updateLevelSetAdvectionVelocities(
            sim, h, level_set_advection_velocity);
        energy.recordInitialBaseline(h);
        return true;
      };
  callbacks.on_nonlinear_done = [&](const svmp::FE::timestepping::TimeHistory& h,
                                   const svmp::FE::timestepping::NewtonReport& nr) {
    oopCout() << "[svMultiPhysics::Application] TimeLoop: nonlinear_done step=" << h.stepIndex()
              << " time=" << h.time() << " converged=" << nr.converged
              << " iters=" << nr.iterations << " ||r||=" << nr.residual_norm
              << " outer_iters=" << nr.outer_iterations
              << " inner_iters_total=" << nr.inner_iterations_total
              << " outer_state_change_norm="
              << nr.outer_state_change_norm
              << " ||r_field||=" << nr.field_residual_norm
              << " ||r_aux||=" << nr.auxiliary_residual_norm
              << " (linear: converged=" << nr.linear.converged
              << " iters=" << nr.linear.iterations
              << " rel=" << nr.linear.relative_residual << ")"
              << " outer_dynamic_relaxation_enabled="
              << nr.outer_dynamic_relaxation_enabled
              << " outer_dynamic_relaxation_updates="
              << nr.outer_dynamic_relaxation_updates
              << " outer_dynamic_relaxation_safeguards="
              << nr.outer_dynamic_relaxation_safeguards
              << " outer_dynamic_relaxation_resets="
              << nr.outer_dynamic_relaxation_resets
              << " outer_dynamic_relaxation_factor="
              << nr.outer_dynamic_relaxation_factor
              << " outer_relaxed_state_change_norm="
              << nr.outer_relaxed_state_change_norm
              << " outer_raw_contraction_ratio="
              << nr.outer_raw_contraction_ratio
              << " external_state_discontinuity="
              << nr.external_state_discontinuity
              << " external_state_discontinuity_restarts="
              << nr.external_state_discontinuity_restarts
              << " failure_message=" << std::quoted(nr.failure_message)
              << std::endl;
  };
  if (has_conservative_phase) {
    callbacks.on_candidate_stage =
        [&](const svmp::FE::timestepping::CandidateStageObservation&
                observation) {
          const auto [minimum_pending_stage, maximum_pending_stage] =
              globalMinMaxUint64(
                  pending_conservative_phase_stage.has_value() ? 1u : 0u,
                  velocity_extension_artifact_comm);
          if (minimum_pending_stage != maximum_pending_stage ||
              maximum_pending_stage != 0u) {
            throw std::logic_error(
                "[svMultiPhysics::Application] Conservative phase candidate-stage observation is not one-shot on every active FE rank.");
          }
          pending_conservative_phase_stage.emplace(
              buildConservativePhaseCandidateStageSnapshot(
                  sim,
                  *sim.time_history,
                  level_set_maintenance,
                  conservative_phase_fixed_graph_bindings,
                  observation,
                  velocity_extension_artifact_comm));
        };
  }
  const bool has_precommit_maintenance = has_conservative_phase;
  if (has_dynamic_contact_stage &&
      opts.scheme != svmp::FE::timestepping::SchemeKind::BackwardEuler &&
      opts.scheme != svmp::FE::timestepping::SchemeKind::BDF2 &&
      opts.scheme != svmp::FE::timestepping::SchemeKind::VSVO_BDF &&
      opts.scheme != svmp::FE::timestepping::SchemeKind::GeneralizedAlpha) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Dynamic contact-stage provenance currently supports backward Euler, BDF2, VSVO BDF, and generalized-alpha time integration only.");
  }
  ConservativePhaseCandidateResult pending_phase_candidate;
  ConservativePhaseCandidateResult accepted_phase_candidate;
  LevelSetMaintenancePublicationState
      pending_phase_publication_state{
          LevelSetMaintenancePublicationState::Staged};
  bool pending_phase_geometry_commit_required{false};
  bool pending_phase_geometry_commit_returned{false};
  bool pending_phase_ledger_transaction_inactive{false};
  svmp::Physics::formulations::navier_stokes::free_surface::LevelSetMaintenanceWorkMark pending_phase_work_mark{};
  const auto clear_pending_contact_provenance = [&] {
    contact_stage.clearPendingProvenance();
    energy.clearPendingAccount();
  };
  const auto reject_pending_phase_work = [&] {
    if (!level_set_maintenance_work.transactionActive()) {
      return;
    }
    level_set_maintenance_work.rejectTransaction();
    logLevelSetMaintenanceWorkPublishedSince(
        level_set_maintenance_work,
        pending_phase_work_mark,
        application::core::LevelSetMaintenanceWorkStatus::Rejected);
  };
  const auto commit_pending_phase_work = [&] {
    if (!level_set_maintenance_work.transactionActive()) {
      return;
    }
    level_set_maintenance_work.commitTransaction();
    logLevelSetMaintenanceWorkPublishedSince(
        level_set_maintenance_work,
        pending_phase_work_mark,
        application::core::LevelSetMaintenanceWorkStatus::Accepted);
  };
  const auto rollback_and_reject_pending_phase =
      [&](svmp::FE::timestepping::TimeHistory& h,
          std::string_view reason) {
        const bool publication_began =
            pending_phase_publication_state !=
            LevelSetMaintenancePublicationState::Staged;
        if (publication_began) {
          svmp::FE::logRecord(
              svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                  .diagnostic("level_set_maintenance_transaction")
                  .rootOnly()
                  .value("step", h.stepIndex() + 1)
                  .quoted("reason", reason)
                  .text("outcome", "publication_failed")
                  .value("publication_state", levelSetMaintenancePublicationStateName(pending_phase_publication_state))
                  .boolean("rollback_claimed", false)
                  .boolean("candidate_geometry_and_state_restored", false)
                  .boolean("ledger_transaction_inactive", !level_set_maintenance_work.transactionActive()));
          throw std::runtime_error(
              "[svMultiPhysics::Application] Conservative phase "
              "publication had already begun; candidate discard is "
              "fail-stop and cannot roll back geometry, algebraic state, "
              "or the maintenance ledger.");
        }
        std::string recovery_failure;
        const auto record_failure =
            [&](std::string_view resource,
                std::string_view diagnostic) {
              if (!recovery_failure.empty()) {
                recovery_failure += "; ";
              }
              recovery_failure += std::string(resource);
              recovery_failure += ": ";
              recovery_failure += std::string(diagnostic);
            };
        try {
          rollbackConservativePhaseCandidate(
              h, pending_phase_candidate);
        } catch (const std::exception& error) {
          record_failure("candidate_geometry_or_state", error.what());
        } catch (...) {
          record_failure(
              "candidate_geometry_or_state", "unknown failure");
        }
        try {
          reject_pending_phase_work();
        } catch (const std::exception& error) {
          record_failure("maintenance_ledger", error.what());
        } catch (...) {
          record_failure("maintenance_ledger", "unknown failure");
        }
        const bool candidate_restored =
            !pending_phase_candidate.geometry_transaction &&
            !pending_phase_candidate.changed;
        const bool ledger_rejected =
            !level_set_maintenance_work.transactionActive();
        const bool restored =
            recovery_failure.empty() &&
            candidate_restored &&
            ledger_rejected;
        svmp::FE::logRecord(
            svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                .diagnostic("level_set_maintenance_transaction")
                .rootOnly()
                .value("step", h.stepIndex() + 1)
                .quoted("reason", reason)
                .text("outcome", restored ? "rolled_back" : "rollback_failed")
                .value("publication_state", levelSetMaintenancePublicationStateName(pending_phase_publication_state))
                .boolean("rollback_claimed", restored)
                .boolean("candidate_geometry_and_state_restored", candidate_restored)
                .boolean("ledger_rejected", ledger_rejected));
        if (!restored) {
          if (recovery_failure.empty()) {
            recovery_failure =
                "covered rollback resources remain unresolved";
          }
          throw std::runtime_error(
              "[svMultiPhysics::Application] Conservative phase "
              "candidate rollback/rejection failed: " +
              recovery_failure);
        }
      };
  callbacks.on_before_step_accept =
      [&](svmp::FE::timestepping::TimeHistory& h,
          const svmp::FE::timestepping::NewtonReport& nr) {
        requireCollectiveLevelSetMaintenanceRequestSchedule(
            level_set_maintenance,
            LevelSetMaintenanceScheduleStage::
                ProspectiveAcceptedEndpoint,
            h.stepIndex() + 1,
            velocity_extension_artifact_comm);
        const auto maintenance_work_rows = maintenance_rows_at(h.attemptEndTime(), h.dt());
        (void)nr;
        std::optional<ConservativePhaseCandidateStageSnapshot>
            consumed_conservative_phase_stage;
        if (has_conservative_phase) {
          const auto [minimum_pending_stage, maximum_pending_stage] =
              globalMinMaxUint64(
                  pending_conservative_phase_stage.has_value() ? 1u : 0u,
                  velocity_extension_artifact_comm);
          if (minimum_pending_stage != maximum_pending_stage ||
              maximum_pending_stage != 1u) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Conservative phase acceptance requires exactly one immutable endpoint-stage snapshot on every active FE rank.");
          }
          consumed_conservative_phase_stage =
              std::move(pending_conservative_phase_stage);
          pending_conservative_phase_stage.reset();
          if (consumed_conservative_phase_stage->attempt <=
              step_acceptance_attempt) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Conservative phase candidate-stage attempt provenance is stale or non-monotone for the current physical step.");
          }
          step_acceptance_attempt =
              consumed_conservative_phase_stage->attempt;
          if (step_acceptance_attempt !=
              free_surface_energy_attempt) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Conservative phase and free-surface energy attempt provenance disagree for the current physical step.");
          }
        } else {
          step_acceptance_attempt = free_surface_energy_attempt;
        }
        energy.requireStagedResidualWorkForAcceptance(
            h, step_acceptance_attempt);
        clear_pending_contact_provenance();
        if (pending_phase_publication_state !=
            LevelSetMaintenancePublicationState::Staged) {
          throw std::logic_error(
              "[svMultiPhysics::Application] A conservative phase "
              "publication remained non-staged at the start of a new "
              "acceptance attempt.");
        }
        if (pending_phase_candidate.geometry_transaction) {
          throw std::logic_error(
              "[svMultiPhysics::Application] A conservative phase candidate remained active at the start of a new acceptance attempt.");
        }
        if (level_set_maintenance_work.transactionActive()) {
          throw std::logic_error(
              "[svMultiPhysics::Application] A level-set maintenance work transaction remained active at the start of a new acceptance attempt.");
        }
        pending_phase_work_mark = level_set_maintenance_work.mark();
        pending_phase_candidate = ConservativePhaseCandidateResult{};
        try {
          std::vector<
              application::core::LevelSetAuthoritativeFunctionalValue>
              staged_phase_functionals;
          if (has_precommit_maintenance) {
            level_set_maintenance_work.beginTransaction(
                application::core::LevelSetMaintenanceWorkTransaction{
                    .transaction_id =
                        ++level_set_maintenance_transaction_sequence,
                    .step = static_cast<std::uint64_t>(
                        h.stepIndex() + 1),
                    .attempt = step_acceptance_attempt,
                    .time = h.attemptEndTime(),
                    .dt = h.dt(),
                    .declared_stage =
                        application::core::
                            LevelSetMaintenanceDeclaredStage::
                                ProspectiveAcceptedEndpoint,
                    .extension_map_revision =
                        currentLevelSetVelocityExtensionRevision(
                            *sim.fe_system, level_set_advection_velocity),
                });
            const auto staged_phase_solution =
                gatherFeOrderedSolution(
                    h.u(), velocity_extension_artifact_comm);
            staged_phase_functionals =
                maintenance_work_rows.functional_values(
                    staged_phase_solution);
          }
          const auto build_contact_stage_candidate =
              [&](std::span<const svmp::FE::Real> endpoint_solution,
                  LevelSetMaintenanceGeometryTransaction*
                      active_transaction) {
                if (!has_dynamic_contact_stage) {
                  return ConservativePhaseContactStageCandidate{};
                }
                const auto temporal_coordinates =
                    resolve_contact_stage_temporal_coordinates_collectively(
                        h,
                        dynamic_contact_solve_attempt_index,
                        "prospective_contact_stage_temporal_provenance");
                std::vector<svmp::FE::Real> previous_solution;
                std::exception_ptr local_state_preparation_failure;
                try {
                  previous_solution = gatherFeOrderedSolution(
                      h.uPrev(), velocity_extension_artifact_comm);
                  const auto expected_size = static_cast<std::size_t>(
                      sim.fe_system->dofHandler().getNumDofs());
                  if (previous_solution.size() != expected_size ||
                      endpoint_solution.size() != expected_size) {
                    throw std::runtime_error(
                        "Prospective contact-stage endpoint/history state "
                        "does not match the current FE layout.");
                  }
                } catch (...) {
                  local_state_preparation_failure =
                      std::current_exception();
                }
                requireCollectivePhasePreparation(
                    local_state_preparation_failure,
                    velocity_extension_artifact_comm,
                    "prospective_contact_stage_state_preparation");
                const auto previous_state_revision =
                    collectiveLevelSetMaintenanceAlgebraicRevision(
                        previous_solution,
                        velocity_extension_artifact_comm);
                const auto endpoint_state_revision =
                    collectiveLevelSetMaintenanceAlgebraicRevision(
                        endpoint_solution,
                        velocity_extension_artifact_comm);
                const auto* exact_operator_stage_observation =
                    temporal_coordinates.first_order_generalized_alpha
                            .has_value()
                        ? &pending_dynamic_contact_generalized_alpha_observation
                               .value()
                        : nullptr;
                return buildAcceptedFreeSurfaceContactStageCandidate(
                    sim,
                    params,
                    *cut_lifecycle,
                    *cut_refresh_cache,
                    transient_active_cut_requests,
                    temporal_coordinates.stage_time,
                    temporal_coordinates.stage_alpha_f,
                    h.dt(),
                    previous_state_revision,
                    endpoint_state_revision,
                    previous_solution,
                    endpoint_solution,
                    active_transaction,
                    temporal_coordinates.first_order_generalized_alpha,
                    exact_operator_stage_observation);
              };
          ConservativePhaseContactStageBuilder contact_stage_builder;
          if (has_dynamic_contact_stage) {
            contact_stage_builder = build_contact_stage_candidate;
          }
          const LevelSetMaintenanceStageObserver observe_phase_stage =
              [&](application::core::LevelSetMaintenanceWorkSubstage
                      substage,
                  std::span<const svmp::FE::Real> before_candidate,
                  std::span<const svmp::FE::Real> after_candidate) {
                svmp::Physics::formulations::navier_stokes::free_surface::stageLevelSetMaintenanceWorkRow(
                    level_set_maintenance_work,
                    maintenance_work_rows,
                    staged_phase_functionals,
                    substage,
                    before_candidate,
                    after_candidate);
              };
          if (has_conservative_phase) {
            pending_phase_candidate = applyConservativePhaseCandidates(
                sim,
                h,
                level_set_maintenance,
                params,
                *cut_lifecycle,
                *cut_refresh_cache,
                transient_active_cut_requests,
                *consumed_conservative_phase_stage,
                conservative_phase_fixed_graph_bindings,
                step_acceptance_attempt,
                contact_stage_builder,
                observe_phase_stage);
          }
          if (!pending_phase_candidate.accept_step) {
            clear_pending_contact_provenance();
            pending_dynamic_contact_generalized_alpha_observation.reset();
            rollback_and_reject_pending_phase(
                h, "candidate_contract_rejection");
            return false;
          }
          if (reconcile_two_fluid_momentum) {
            const auto corrected_solution = gatherFeOrderedSolution(
                h.u(), velocity_extension_artifact_comm);
            const auto corrected_algebraic_revision =
                collectiveMeshBoundaryStateFingerprint(
                    h.u(), velocity_extension_artifact_comm);
            auto reconciliation =
                buildCurrentTwoFluidMomentumReconciliations(
                    sim,
                    level_set_maintenance,
                    corrected_solution,
                    corrected_algebraic_revision,
                    static_cast<svmp::FE::Real>(h.dt()),
                    velocity_extension_artifact_comm);
            for (const auto& record : reconciliation.records) {
              // The streamed line this record replaces set stdout to 17 digits; the
              // unconverted stdout lines (TimeLoop, Transient solve) print with it.
              oopCout() << std::setprecision(17);
              // Map entry R1.180 (tests/cases/fluid/free_surface_log_record_map.json).
              svmp::FE::logRecord(
                  svmp::FE::LogRecord("TwoFluidAcceptedStage", "momentum reconciliation")
                      .diagnostic("two_fluid_momentum_reconciliation")
                      .rootOnly()
                      .value("marker", record.interface_marker)
                      .value("raw_snapshot", record.raw_geometry_revision.snapshot_revision_key)
                      .value("corrected_snapshot", record.corrected_geometry_revision.snapshot_revision_key)
                      .value("raw_algebraic_revision", record.raw_algebraic_revision)
                      .value("corrected_algebraic_revision", record.corrected_algebraic_revision)
                      .real("tolerance", record.relative_tolerance)
                      .real("negative_delta_norm", record.negative_phase.momentum_delta_norm)
                      .real("negative_momentum_scale", record.negative_phase.momentum_scale)
                      .real("negative_allowed_delta", record.negative_phase.allowed_momentum_delta)
                      .real("positive_delta_norm", record.positive_phase.momentum_delta_norm)
                      .real("positive_momentum_scale", record.positive_phase.momentum_scale)
                      .real("positive_allowed_delta", record.positive_phase.allowed_momentum_delta)
                      .boolean("velocity_update_applied", false)
                      .text("status", record.satisfied ? "satisfied" : "rejected"));
            }
            if (!reconciliation.satisfied) {
              clear_pending_contact_provenance();
              pending_dynamic_contact_generalized_alpha_observation.reset();
              rollback_and_reject_pending_phase(
                  h, "momentum_reconciliation_rejection");
              return false;
            }
            svmp::Physics::formulations::navier_stokes::two_fluid::twoFluidStageRecords(*sim.fe_system)
                .bindPendingTwoFluidMomentumReconciliations(
                    reconciliation.records);
          }
          return true;
        } catch (...) {
          const auto failure = std::current_exception();
          clear_pending_contact_provenance();
          pending_dynamic_contact_generalized_alpha_observation.reset();
          try {
            rollback_and_reject_pending_phase(
                h, "candidate_exception");
          } catch (const std::exception& recovery_error) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Conservative phase "
                "candidate recovery failed after an exception: " +
                std::string(recovery_error.what()));
          }
          std::rethrow_exception(failure);
        }
      };
  callbacks.on_step_candidate_discarded =
      [&](svmp::FE::timestepping::TimeHistory& h) {
        energy.discardCandidate();
        pending_conservative_phase_stage.reset();
        pending_dynamic_contact_generalized_alpha_observation.reset();
        two_fluid_stage.resetAggregationEvidence();
        fitted_ale_stage.discardCandidate();
        two_fluid_stage.discardCandidate();
        clear_pending_contact_provenance();
        rollback_and_reject_pending_phase(
            h, "time_loop_candidate_discarded");
        pending_phase_candidate = ConservativePhaseCandidateResult{};
      };
  const auto kinematic_candidate_rejection =
      [&](svmp::FE::timestepping::TimeHistory& h)
          -> std::optional<svmp::FE::timestepping::StepRejectReason> {
        const int prospective_step = h.stepIndex() + 1;
        std::optional<std::vector<svmp::FE::Real>> endpoint;
        for (const auto& request : level_set_maintenance) {
          const auto& transport = request.configuration->transport;
          if (transport.conservative_phase.enabled ||
              !svmp::FE::level_set::shouldApplyLevelSetKinematicReconciliation(
                  transport.kinematic_reconciliation, prospective_step)) {
            continue;
          }
          if (!endpoint) {
            endpoint = gatherFeOrderedSolution(h.u(), velocity_extension_artifact_comm);
          }
          if (const auto rejection = svmp::FE::level_set::levelSetKinematicCandidateRejection(
                  *sim.fe_system, *request.configuration, prospective_step, h.dt(),
                  *endpoint, kinematic_baselines)) {
            oopCout() << "[svMultiPhysics::Application] diagnostic=kinematic_candidate_rejected"
                      << " field=" << transport.level_set.field_name << " step=" << prospective_step
                      << " dt=" << h.dt() << " reason=" << *rejection << std::endl;
            return svmp::FE::timestepping::StepRejectReason::ErrorTooLarge;
          }
        }
        return std::nullopt;
      };
  callbacks.on_step_candidate_ready =
      [&](svmp::FE::timestepping::TimeHistory& h,
          const svmp::FE::timestepping::NewtonReport& newton_report)
          -> std::optional<svmp::FE::timestepping::StepRejectReason> {
        try {
          if (has_dynamic_contact_stage) {
            std::vector<svmp::FE::Real> endpoint_solution;
            std::vector<svmp::FE::Real> previous_solution;
            std::exception_ptr local_state_preparation_failure;
            try {
              endpoint_solution = gatherFeOrderedSolution(
                  h.u(), velocity_extension_artifact_comm);
              previous_solution = gatherFeOrderedSolution(
                  h.uPrev(), velocity_extension_artifact_comm);
            } catch (...) {
              local_state_preparation_failure =
                  std::current_exception();
            }
            requireCollectivePhasePreparation(
                local_state_preparation_failure,
                velocity_extension_artifact_comm,
                "final_candidate_contact_state_fingerprint");
            const auto previous_state_revision =
                collectiveLevelSetMaintenanceAlgebraicRevision(
                    previous_solution,
                    velocity_extension_artifact_comm);
            const auto endpoint_state_revision =
                collectiveLevelSetMaintenanceAlgebraicRevision(
                    endpoint_solution,
                    velocity_extension_artifact_comm);
            const auto temporal_coordinates =
                resolve_contact_stage_temporal_coordinates_collectively(
                    h,
                    dynamic_contact_solve_attempt_index,
                    "final_candidate_contact_stage_temporal_provenance");
            const auto* exact_operator_stage_observation =
                temporal_coordinates.first_order_generalized_alpha.has_value()
                    ? &pending_dynamic_contact_generalized_alpha_observation
                           .value()
                    : nullptr;
            auto contact_stage =
                buildAcceptedFreeSurfaceContactStageCandidate(
                    sim,
                    params,
                    *cut_lifecycle,
                    *cut_refresh_cache,
                    transient_active_cut_requests,
                    temporal_coordinates.stage_time,
                    temporal_coordinates.stage_alpha_f,
                    h.dt(),
                    previous_state_revision,
                    endpoint_state_revision,
                    previous_solution,
                    endpoint_solution,
                    driverGeometryTransaction(
                        pending_phase_candidate.geometry_transaction.get()),
                    temporal_coordinates.first_order_generalized_alpha,
                    exact_operator_stage_observation);
            std::exception_ptr local_stage_storage_failure;
            try {
              pending_contact_stages =
                  std::move(contact_stage.stages);
              pending_contact_stage_constraints =
                  std::move(contact_stage.constraints);
              pending_contact_stage_solution =
                  std::move(contact_stage.stage_solution);
              pending_contact_stage_endpoint_algebraic_revision =
                  endpoint_state_revision;
            } catch (...) {
              local_stage_storage_failure =
                  std::current_exception();
            }
            requireCollectivePhasePreparation(
                local_stage_storage_failure,
                velocity_extension_artifact_comm,
                "final_candidate_cut_context_refresh");
            pending_dynamic_contact_generalized_alpha_observation.reset();
          }

          // The reinstall window of the endpoint/contact-stage geometry ends
          // with the contact-stage reconstruction.
          cut_refresh_cache->closeReinstallWindow();
          // Dynamic-contact reconstruction may finish with an endpoint refresh,
          // but every candidate takes this uniform final path.  In particular,
          // per-step-only generated state can skip every within-solve endpoint
          // synchronization, so the authoritative gate must observe h.u()
          // itself immediately before deciding.
          if (carried_flow) {
            const auto* installed = sim.fe_system->cutIntegrationContext();
            if (!installed || !installed->materialTrajectoryBinding(carried_flow->marker))
              throw std::logic_error("The carried candidate gate requires its solved endpoint geometry.");
            two_fluid_stage.bindCandidateNumerics(newton_report);
            return kinematic_candidate_rejection(h);
          }
          const auto final_cut_report = cut_geometry->refreshCached(
              h.u(), "final_candidate_topology_gate");
          two_fluid_stage.bindCandidateNumerics(newton_report);
          if (track_transient_cut_topology &&
              final_cut_report.request_policy_key != expected_cut_request_policy_key) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Active cut request policy changed at the final transient candidate gate.");
          }
          if (!track_transient_cut_topology || !cut_topology_attempt_tracker->candidateMustReject(
                  cut_refresh_cache->topology_key)) {
            return kinematic_candidate_rejection(h);
          }

          oopCout()
              << "[svMultiPhysics::Application] Transient cut-topology candidate"
              << " diagnostic=cut_topology_acceptance_gate"
              << " step=" << h.stepIndex()
              << " action=reject"
              << " accepted_topology_key="
              << cut_topology_attempt_tracker->acceptedTopologyKey()
                     .value_or(0u)
              << " attempt_topology_key="
              << cut_topology_attempt_tracker->attemptTopologyKey()
                     .value_or(0u)
              << " final_topology_key="
              << final_cut_report.topology_key
              << " first_mismatched_topology_key="
              << cut_topology_attempt_tracker
                     ->firstMismatchedTopologyKey()
                     .value_or(0u)
              << " first_mismatch_provenance="
              << (cut_topology_attempt_tracker
                          ->firstMismatchProvenance()
                          .empty()
                      ? "unknown"
                      : cut_topology_attempt_tracker
                            ->firstMismatchProvenance())
              << std::endl;
          invalidate_transient_cut_topology_dependent_state();
          return svmp::FE::timestepping::StepRejectReason::
              CutTopologyChanged;
        } catch (...) {
          clear_pending_contact_provenance();
          pending_dynamic_contact_generalized_alpha_observation.reset();
          two_fluid_stage.resetAggregationEvidence();
          throw;
        }
      };
  callbacks.on_step_commit_ready =
      [&](svmp::FE::timestepping::TimeHistory& h) {
        energy.requireStagedResidualWorkAtCommitReady(
            h, step_acceptance_attempt);
        if (capture_dynamic_contact_generalized_alpha) {
          const auto [minimum_pending_stage, maximum_pending_stage] =
              globalMinMaxUint64(
                  pending_dynamic_contact_generalized_alpha_observation
                          .has_value()
                      ? 1u
                      : 0u,
                  velocity_extension_artifact_comm);
          if (minimum_pending_stage != maximum_pending_stage ||
              maximum_pending_stage != 0u) {
            throw std::logic_error(
                "[svMultiPhysics::Application] Dynamic-contact generalized-"
                "alpha provenance reached commit-ready without one-shot "
                "consumption.");
          }
        }
        if (has_conservative_phase) {
          const auto [minimum_pending_stage, maximum_pending_stage] =
              globalMinMaxUint64(
                  pending_conservative_phase_stage.has_value() ? 1u : 0u,
                  velocity_extension_artifact_comm);
          if (minimum_pending_stage != maximum_pending_stage ||
              maximum_pending_stage != 0u) {
            throw std::logic_error(
                "[svMultiPhysics::Application] A conservative phase operator-stage snapshot reached commit-ready without one-shot consumption.");
          }
          requireConservativePhaseFixedGraphBindingsCurrent(
              *sim.fe_system,
              level_set_maintenance,
              conservative_phase_fixed_graph_bindings,
              velocity_extension_artifact_comm,
              "commit_ready_fixed_background");
        }
        const bool local_cut_topology_commit_invalid =
            track_transient_cut_topology &&
            cut_topology_attempt_tracker->candidateMustReject(
                cut_refresh_cache->topology_key);
        if (globalAnyBool(
                local_cut_topology_commit_invalid,
                velocity_extension_artifact_comm)) {
          throw std::logic_error(
              "[svMultiPhysics::Application] A transient cut-topology "
              "candidate reached commit-ready without passing the "
              "fixed-topology gate on every active FE communicator rank.");
        }
        const bool changed = pending_phase_candidate.changed;
        if (has_precommit_maintenance) {
          std::vector<std::uint64_t> commit_state_words;
          bool local_commit_invariants_satisfied = false;
          std::exception_ptr local_commit_state_preparation_failure;
          try {
            commit_state_words.reserve(
                16u + 3u * static_cast<std::size_t>(
                                std::max(0, h.historyDepth())));
            appendMaintenanceScheduleWord(commit_state_words, 1u);
          appendMaintenanceScheduleBool(
              commit_state_words,
              static_cast<bool>(
                  pending_phase_candidate.geometry_transaction));
          appendMaintenanceScheduleBool(
              commit_state_words,
              pending_phase_candidate.geometry_transaction &&
                  pending_phase_candidate.geometry_transaction
                      ->active());
          appendMaintenanceScheduleBool(
              commit_state_words,
              pending_phase_candidate.accept_step);
          appendMaintenanceScheduleBool(
              commit_state_words,
              pending_phase_candidate.changed);
          const auto endpoint_solution =
              gatherFeOrderedSolution(
                  h.u(), velocity_extension_artifact_comm);
          // Content is bound by the algebraic revision of the gathered
          // vector.  GenericVector::valueRevision() counts rank-local
          // modifications and differs between ranks, so it must not enter
          // the cross-rank commit words.
          appendMaintenanceScheduleWord(
              commit_state_words,
              levelSetMaintenanceAlgebraicRevision(
                  endpoint_solution));
          appendMaintenanceScheduleWord(
              commit_state_words,
              static_cast<std::uint64_t>(
                  endpoint_solution.size()));
          appendMaintenanceScheduleSigned(
              commit_state_words, h.historyDepth());
          for (int level = 1; level <= h.historyDepth(); ++level) {
            const auto history_solution =
                gatherFeOrderedSolution(
                    h.uPrevK(level),
                    velocity_extension_artifact_comm);
            appendMaintenanceScheduleWord(
                commit_state_words,
                levelSetMaintenanceAlgebraicRevision(
                    history_solution));
            appendMaintenanceScheduleWord(
                commit_state_words,
                static_cast<std::uint64_t>(
                    history_solution.size()));
          }
          const auto request_schedule =
              canonicalLevelSetMaintenanceRequestSchedule(
                  level_set_maintenance,
                  LevelSetMaintenanceScheduleStage::
                      ProspectiveAcceptedEndpoint,
                  h.stepIndex() + 1);
          appendCanonicalLevelSetMaintenanceScheduleSection(
              commit_state_words, request_schedule);
          const auto geometry_state =
              canonicalLevelSetMaintenanceGeometryState(
                  sim, level_set_maintenance);
          appendCanonicalLevelSetMaintenanceGeometrySection(
              commit_state_words, geometry_state);
          appendMaintenanceScheduleWord(
              commit_state_words,
              static_cast<std::uint64_t>(
                  pending_phase_candidate.maintenance_ledgers.size()));
          bool local_split_stage_provenance_satisfied =
              !has_conservative_phase ||
              pending_phase_candidate.maintenance_ledgers.size() ==
                  level_set_maintenance.size();
          if (has_conservative_phase &&
              pending_phase_candidate.maintenance_ledgers.size() ==
                  level_set_maintenance.size()) {
            for (std::size_t index = 0u;
                 index < level_set_maintenance.size(); ++index) {
              const auto& request = level_set_maintenance[index];
              const auto& ledger =
                  pending_phase_candidate.maintenance_ledgers[index];
              appendMaintenanceScheduleBool(
                  commit_state_words,
                  request.configuration->transport.conservative_phase.enabled);
              appendConservativePhaseSplitStageProvenanceWords(
                  commit_state_words,
                  ledger.split_stage_provenance);
              if (!request.configuration->transport.conservative_phase.enabled) {
                continue;
              }
              const auto live_flux_ledger_digest =
                  svmp::FE::level_set::levelSetP1PhaseFluxLedgerDigest(
                      ledger.transport_stage);
              const auto live_velocity_revision =
                  svmp::FE::level_set::
                      levelSetP1PhaseVelocityContentRevision(
                          ledger.transport_stage
                              .sampled_nodal_velocity);
              appendMaintenanceScheduleWord(
                  commit_state_words, live_flux_ledger_digest);
              appendMaintenanceScheduleWord(
                  commit_state_words, live_velocity_revision);
              appendMaintenanceScheduleReal(
                  commit_state_words,
                  ledger.transport_stage.time_step);
              appendMaintenanceScheduleReal(
                  commit_state_words,
                  ledger.maximum_nodal_boundary_mass_transfer);
              appendMaintenanceScheduleReal(
                  commit_state_words,
                  ledger.boundary_mass_tolerance);
              appendMaintenanceScheduleEnum(
                  commit_state_words,
                  ledger.boundary_flux_policy);
              const auto* provenance =
                  ledger.split_stage_provenance.has_value()
                      ? &*ledger.split_stage_provenance
                      : nullptr;
              local_split_stage_provenance_satisfied =
                  provenance != nullptr &&
                  ledger.transport_stage.success &&
                  provenance->scheme ==
                      svmp::FE::level_set::
                          LevelSetP1PhaseSplitScheme::
                              BackwardEulerExplicitIndicatorEndpointVelocity &&
                  provenance->transport_mesh_policy ==
                      svmp::FE::level_set::
                          LevelSetP1PhaseTransportMeshPolicy::
                              FixedBackground &&
                  provenance->temporal_order == 1 &&
                  provenance->prospective_step ==
                      static_cast<std::uint64_t>(h.stepIndex() + 1) &&
                  provenance->attempt == step_acceptance_attempt &&
                  provenance->operator_state_revision != 0u &&
                  provenance->previous_q_revision != 0u &&
                  provenance->nodal_velocity_revision ==
                      live_velocity_revision &&
                  provenance->final_flux_ledger_digest ==
                      live_flux_ledger_digest &&
                  sameConservativePhaseStageRealBits(
                      provenance->step_start_time, h.time()) &&
                  sameConservativePhaseStageRealBits(
                      provenance->step_end_time,
                      h.attemptEndTime()) &&
                  sameConservativePhaseStageRealBits(
                      provenance->q_input_time, h.time()) &&
                  sameConservativePhaseStageRealBits(
                      provenance->velocity_state_time,
                      h.attemptEndTime()) &&
                  sameConservativePhaseStageRealBits(
                      provenance->time_step, h.dt()) &&
                  sameConservativePhaseStageRealBits(
                      ledger.transport_stage.time_step, h.dt()) &&
                  std::isfinite(
                      ledger.maximum_nodal_boundary_mass_transfer) &&
                  std::isfinite(ledger.boundary_mass_tolerance) &&
                  ledger.boundary_mass_tolerance >=
                      svmp::FE::Real{0.0} &&
                  ledger.boundary_flux_policy ==
                      request.configuration->transport.conservative_phase
                          .boundary_flux_policy &&
                  svmp::FE::level_set::
                      levelSetConservativePhaseBoundaryFluxSatisfied(
                          ledger.boundary_flux_policy,
                          ledger.maximum_nodal_boundary_mass_transfer,
                          ledger.transport_stage.correction
                              .total_physical_boundary_mass_transfer,
                          ledger.boundary_mass_tolerance) &&
                  sameConservativePhaseStageRealBits(
                      provenance->stage_options.invariant_tolerance,
                      ledger.transport_stage.executed_options
                          .invariant_tolerance) &&
                  sameConservativePhaseStageRealBits(
                      provenance->stage_options
                          .component_activity_tolerance,
                      ledger.transport_stage.executed_options
                          .component_activity_tolerance) &&
                  sameConservativePhaseStageRealBits(
                      provenance->stage_options.maximum_courant,
                      ledger.transport_stage.executed_options
                          .maximum_courant) &&
                  provenance->stage_options.enforce_courant_limit ==
                      ledger.transport_stage.executed_options
                          .enforce_courant_limit &&
                  provenance->stage_options
                          .require_constant_preservation ==
                      ledger.transport_stage.executed_options
                          .require_constant_preservation &&
                  sameConservativePhaseGraphIdentity(
                      provenance->previous_graph_identity,
                      conservative_phase_fixed_graph_bindings[index]
                          .identity) &&
                  sameConservativePhaseGraphIdentity(
                      provenance->operator_graph_identity,
                      conservative_phase_fixed_graph_bindings[index]
                          .identity) &&
                  local_split_stage_provenance_satisfied;
            }
          }
            local_commit_invariants_satisfied =
              pending_phase_candidate.accept_step &&
              request_schedule.supported &&
              geometry_state.supported &&
              local_split_stage_provenance_satisfied &&
              (!pending_phase_candidate.changed ||
               (pending_phase_candidate.geometry_transaction &&
                pending_phase_candidate.geometry_transaction
                    ->active())) &&
              (!pending_phase_candidate.geometry_transaction ||
               pending_phase_candidate.geometry_transaction
                   ->active());
          } catch (...) {
            local_commit_state_preparation_failure =
                std::current_exception();
          }
          requireCollectivePhasePreparation(
              local_commit_state_preparation_failure,
              velocity_extension_artifact_comm,
              "conservative_phase_commit_state_preparation");
          const auto decision =
              application::core::
                  collectiveLevelSetMaintenanceTransactionDecision(
                      level_set_maintenance_work,
                      local_commit_invariants_satisfied,
                      velocity_extension_artifact_comm,
                      commit_state_words);
          if (decision ==
              application::core::
                  LevelSetMaintenanceTransactionDecision::Reject) {
            clear_pending_contact_provenance();
            rollback_and_reject_pending_phase(
                h, "collective_consensus_rejection");
            pending_phase_candidate =
                ConservativePhaseCandidateResult{};
            throw std::runtime_error(
                "[svMultiPhysics::Application] Conservative phase maintenance transaction was rejected by collective commit consensus.");
          }
        }
        if (has_precommit_maintenance) {
          pending_phase_geometry_commit_required =
              static_cast<bool>(
                  pending_phase_candidate.geometry_transaction);
          pending_phase_geometry_commit_returned =
              !pending_phase_geometry_commit_required;
          pending_phase_ledger_transaction_inactive =
              !level_set_maintenance_work.transactionActive();
          pending_phase_publication_state =
              LevelSetMaintenancePublicationState::Publishing;
          try {
            if (pending_phase_candidate.geometry_transaction) {
              pending_phase_candidate.geometry_transaction->commit();
              pending_phase_geometry_commit_returned = true;
            }
            commit_pending_phase_work();
            pending_phase_ledger_transaction_inactive =
                !level_set_maintenance_work.transactionActive();
            svmp::FE::logRecord(
                svmp::FE::LogRecord("LevelSetConservativePhase", "candidate")
                    .diagnostic("conservative_phase_candidate")
                    .rootOnly()
                    .value("step", h.stepIndex() + 1)
                    .text("outcome", "committed")
                    .boolean("geometry_validated_before_commit", true)
                    .boolean("accepted_state_change", changed));
            pending_phase_publication_state =
                LevelSetMaintenancePublicationState::Published;
          } catch (...) {
            pending_phase_publication_state =
                LevelSetMaintenancePublicationState::PublicationFailed;
            pending_phase_ledger_transaction_inactive =
                !level_set_maintenance_work.transactionActive();
            svmp::FE::logRecord(
                svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                    .diagnostic("level_set_maintenance_transaction")
                    .rootOnly()
                    .value("step", h.stepIndex() + 1)
                    .text("outcome", "publication_failed")
                    .boolean("geometry_commit_required", pending_phase_geometry_commit_required)
                    .boolean("geometry_commit_returned", pending_phase_geometry_commit_returned)
                    .boolean("ledger_transaction_inactive", pending_phase_ledger_transaction_inactive)
                    .boolean("rollback_claimed", false));
            throw;
          }
        }
        accepted_phase_candidate = std::move(pending_phase_candidate);
        pending_phase_candidate = ConservativePhaseCandidateResult{};
  };
  double vtk_total_time = 0.0;
  callbacks.on_step_accepted = [&](svmp::FE::timestepping::TimeHistory& h) {
    requireCollectiveLevelSetMaintenanceRequestSchedule(
        level_set_maintenance,
        LevelSetMaintenanceScheduleStage::
            AcceptedEndpointPostStep,
        h.stepIndex(),
        velocity_extension_artifact_comm);
    const auto maintenance_work_rows = maintenance_rows_at(h.time(), h.dt());
    energy.requireAcceptedResidualWorkStage(h);
    fitted_ale_stage.commitAccepted(h);
    two_fluid_stage.commitAccepted(h);
    energy.bindAcceptedEndpoint(h, contact_stage);
    oopCout() << "[svMultiPhysics::Application] TimeLoop: step_accepted step=" << h.stepIndex()
              << " time=" << h.time() << " dt=" << h.dt() << std::endl;
    logCutGeometryMemory("step_accepted");
    const auto accepted_post_maintenance_state_revision =
        has_conservative_phase
            ? collectiveMeshBoundaryStateFingerprint(
                  h.u(), velocity_extension_artifact_comm)
            : 0u;
    writeAcceptedConservativePhaseArtifacts(
        params,
        level_set_maintenance,
        accepted_phase_candidate,
        static_cast<std::uint64_t>(h.stepIndex()),
        static_cast<svmp::FE::Real>(h.time()),
        static_cast<svmp::FE::Real>(h.dt()),
        accepted_post_maintenance_state_revision,
        velocity_extension_artifact_comm);
    accepted_phase_candidate = ConservativePhaseCandidateResult{};
    pending_phase_publication_state =
        LevelSetMaintenancePublicationState::Staged;
    pending_phase_geometry_commit_required = false;
    pending_phase_geometry_commit_returned = false;
    pending_phase_ledger_transaction_inactive = false;
    const bool maintenance_work_due = std::any_of(
        level_set_maintenance.begin(),
        level_set_maintenance.end(),
        [&](const auto& request) {
          return !request.configuration->transport.conservative_phase.enabled &&
                 (svmp::FE::level_set::
                      shouldApplyLevelSetKinematicReconciliation(
                          request.configuration->transport
                              .kinematic_reconciliation,
                          h.stepIndex()) ||
                  svmp::FE::level_set::
                      shouldApplyLevelSetSignDefinitePatchBounds(
                          request.configuration->transport
                              .sign_definite_patch_bounds,
                          h.stepIndex()) ||
                  svmp::FE::level_set::
                      shouldApplyLevelSetInterfacePreservingRedistancing(
                          request.configuration->transport
                              .interface_preserving_redistancing,
                          h.stepIndex()));
        });
    const bool postaccept_maintenance_topology_tracking_required =
        maintenance_work_due && track_transient_cut_topology;
    std::optional<std::uint64_t>
        postaccept_maintenance_baseline_topology_key;
    std::optional<std::uint64_t>
        postaccept_maintenance_final_topology_key;
    ActiveCutContextRefreshReport cut_report{};
    if (postaccept_maintenance_topology_tracking_required) {
      // Establish the geometry of the already accepted physical endpoint
      // before any maintenance functional is evaluated or any geometry
      // checkpoint is captured.  The work ledger, geometry transaction backup,
      // and topology baseline must all describe this same authoritative
      // endpoint.  A cached refresh keeps the installed context only when its
      // content signature (level-set bytes, level-set DOF layout, mesh
      // revisions, request policy) and its snapshot source revisions prove
      // that it was generated from this endpoint; otherwise it rebuilds.
      // SVMP_DISABLE_POSTACCEPT_CUT_REUSE=1 restores the unconditional
      // rebuild.
      if (parseBoolEnv("SVMP_DISABLE_POSTACCEPT_CUT_REUSE", false)) {
        cut_refresh_cache->last_signature.reset();
        cut_refresh_cache->last_vector_signature.reset();
      }
      const auto accepted_endpoint_report =
          refreshActiveCutIntegrationContextCached(
              sim,
              params,
              h.u(),
              *cut_lifecycle,
              *cut_refresh_cache,
              "accepted_endpoint_before_postaccept_maintenance");
      const bool local_baseline_complete =
          (accepted_endpoint_report.refreshed ||
           accepted_endpoint_report.reused_installed_context) &&
          accepted_endpoint_report.request_policy_key ==
              expected_cut_request_policy_key &&
          accepted_endpoint_report.topology_key != 0u &&
          cut_refresh_cache->topology_key.has_value() &&
          *cut_refresh_cache->topology_key ==
              accepted_endpoint_report.topology_key;
      const auto [minimum_baseline_present,
                  maximum_baseline_present] =
          globalMinMaxUint64(
              local_baseline_complete ? 1u : 0u,
              velocity_extension_artifact_comm);
      const auto [minimum_baseline_key,
                  maximum_baseline_key] =
          globalMinMaxUint64(
              local_baseline_complete
                  ? accepted_endpoint_report.topology_key
                  : 0u,
              velocity_extension_artifact_comm);
      if (minimum_baseline_present != 1u ||
          maximum_baseline_present != 1u ||
          minimum_baseline_key == 0u ||
          minimum_baseline_key != maximum_baseline_key) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Postaccept level-set "
            "maintenance requires one complete communicator-consistent "
            "accepted-endpoint cut-topology baseline.");
      }
      postaccept_maintenance_baseline_topology_key =
          accepted_endpoint_report.topology_key;
      cut_report = accepted_endpoint_report;
    }
    std::vector<
        svmp::Physics::formulations::navier_stokes::free_surface::AcceptedFreeSurfaceDiscreteFunctionalState>
        pre_maintenance_functionals;
    std::vector<svmp::FE::Real> pre_maintenance_solution;
    if (maintenance_work_due) {
      pre_maintenance_solution =
          gatherFeOrderedSolution(
              h.u(), velocity_extension_artifact_comm);
      pre_maintenance_functionals =
          currentAcceptedFunctionalLayouts(sim);
    }
    std::vector<svmp::FE::LogRecord> maintenance_commit_logs;
    std::unique_ptr<LevelSetMaintenanceGeometryTransaction>
        maintenance_geometry_transaction;
    bool level_set_maintenance_changed = false;
    const auto maintenance_work_mark = level_set_maintenance_work.mark();
    auto staged_maintenance_functionals =
        levelSetMaintenanceFunctionalValues(
            sim,
            pre_maintenance_functionals,
            pre_maintenance_solution, h.time(), h.dt());
    std::vector<LevelSetMaintenanceRequest>
        maintenance_requests_before_transaction;
    std::vector<svmp::FE::Real>
        maintenance_current_before_transaction;
    std::vector<std::vector<svmp::FE::Real>>
        maintenance_history_before_transaction;
    std::optional<svmp::FE::timestepping::TimeHistory::RateStateSnapshot>
        maintenance_rate_before_transaction;
    bool maintenance_checkpoint_restored = false;
    bool maintenance_requests_checkpoint_restored = false;
    bool maintenance_current_checkpoint_restored = false;
    bool maintenance_rate_checkpoint_restored = false;
    bool maintenance_rate_publication_started = false;
    std::vector<std::uint8_t>
        maintenance_history_checkpoint_levels_restored;
    bool maintenance_checkpoint_ghosts_restored = false;
    if (maintenance_work_due) {
      const auto local_checkpoint_history_depth = h.historyDepth();
      if (globalAnyBool(
              local_checkpoint_history_depth <= 0,
              velocity_extension_artifact_comm)) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Postaccept maintenance checkpoint "
            "requires positive history depth on every FE communicator rank.");
      }
      const auto [minimum_checkpoint_history_depth,
                  maximum_checkpoint_history_depth] =
          globalMinMaxUint64(
              static_cast<std::uint64_t>(local_checkpoint_history_depth),
              velocity_extension_artifact_comm);
      if (minimum_checkpoint_history_depth !=
          maximum_checkpoint_history_depth) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Postaccept maintenance checkpoint "
            "history depth differs across the FE communicator.");
      }
      std::vector<svmp::FE::backends::GenericVector*> checkpoint_targets;
      std::exception_ptr local_checkpoint_failure;
      try {
        if (!sim.backend) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Postaccept maintenance rate "
              "checkpoint requires an active backend factory.");
        }
        maintenance_requests_before_transaction =
            level_set_maintenance;
        checkpoint_targets.resize(
            static_cast<std::size_t>(local_checkpoint_history_depth) + 1u);
        checkpoint_targets.front() = &h.u();
        maintenance_history_before_transaction.resize(
            static_cast<std::size_t>(local_checkpoint_history_depth));
        maintenance_history_checkpoint_levels_restored.assign(
            static_cast<std::size_t>(local_checkpoint_history_depth), 0u);
        for (int level = 1; level <= local_checkpoint_history_depth;
             ++level) {
          checkpoint_targets[static_cast<std::size_t>(level)] =
              &h.uPrevK(level);
        }
      } catch (...) {
        local_checkpoint_failure = std::current_exception();
      }
      requireCollectivePhasePreparation(
          local_checkpoint_failure,
          velocity_extension_artifact_comm,
          "postaccept_maintenance_checkpoint_schedule");

      local_checkpoint_failure = nullptr;
      try {
        maintenance_rate_before_transaction.emplace(
            h.snapshotRateState(*sim.backend));
      } catch (...) {
        local_checkpoint_failure = std::current_exception();
      }
      requireCollectivePhasePreparation(
          local_checkpoint_failure,
          velocity_extension_artifact_comm,
          "postaccept_maintenance_rate_checkpoint_capture");

      auto captured_current =
          capturePostacceptMaintenanceVectorCollectively(
              *checkpoint_targets.front(),
              velocity_extension_artifact_comm);
      maintenance_current_before_transaction.swap(captured_current);
      for (int level = 1; level <= local_checkpoint_history_depth;
           ++level) {
        auto captured_history =
            capturePostacceptMaintenanceVectorCollectively(
                *checkpoint_targets[static_cast<std::size_t>(level)],
                velocity_extension_artifact_comm);
        maintenance_history_before_transaction[
            static_cast<std::size_t>(level - 1)]
            .swap(captured_history);
      }

      std::exception_ptr local_ledger_begin_failure;
      try {
        level_set_maintenance_work.beginTransaction(
            application::core::LevelSetMaintenanceWorkTransaction{
                .transaction_id =
                    ++level_set_maintenance_transaction_sequence,
                .step = static_cast<std::uint64_t>(h.stepIndex()),
                .attempt = std::max<std::uint64_t>(
                    1u, step_acceptance_attempt),
                .time = h.time(),
                .dt = h.dt(),
                .declared_stage =
                    application::core::
                        LevelSetMaintenanceDeclaredStage::
                            AcceptedEndpointPostStep,
                .extension_map_revision =
                    currentLevelSetVelocityExtensionRevision(
                        *sim.fe_system, level_set_advection_velocity),
            });
      } catch (...) {
        local_ledger_begin_failure = std::current_exception();
      }
      requireCollectivePhasePreparation(
          local_ledger_begin_failure,
          velocity_extension_artifact_comm,
          "postaccept_maintenance_ledger_begin");
    }
    const auto restore_maintenance_checkpoint = [&] {
      if (!maintenance_work_due ||
          maintenance_checkpoint_restored) {
        return;
      }
      if (!maintenance_requests_checkpoint_restored) {
        std::exception_ptr local_request_restore_failure;
        bool local_request_restore_completed = false;
        try {
          level_set_maintenance =
              maintenance_requests_before_transaction;
          local_request_restore_completed = true;
        } catch (...) {
          local_request_restore_failure = std::current_exception();
        }
        requirePostacceptMaintenanceRecoveryPhase(
            local_request_restore_failure,
            velocity_extension_artifact_comm,
            "restore_request_checkpoint");
        maintenance_requests_checkpoint_restored =
            local_request_restore_completed;
      }
      if (!maintenance_current_checkpoint_restored) {
        assignPostacceptMaintenanceVectorCollectively(
            h.u(),
            maintenance_current_before_transaction,
            velocity_extension_artifact_comm);
        maintenance_current_checkpoint_restored = true;
      }

      const bool history_depth_matches =
          maintenance_history_before_transaction.size() ==
              static_cast<std::size_t>(h.historyDepth()) &&
          maintenance_history_checkpoint_levels_restored.size() ==
              maintenance_history_before_transaction.size();
      if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
              history_depth_matches,
              velocity_extension_artifact_comm)) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set maintenance "
            "rollback history depth changed or diverged across the "
            "communicator.");
      }
      for (int level = 1; level <= h.historyDepth(); ++level) {
        const auto index =
            static_cast<std::size_t>(level - 1);
        if (maintenance_history_checkpoint_levels_restored[index] !=
            0u) {
          continue;
        }
        assignPostacceptMaintenanceVectorCollectively(
            h.uPrevK(level),
            maintenance_history_before_transaction[index],
            velocity_extension_artifact_comm);
        maintenance_history_checkpoint_levels_restored[index] = 1u;
      }
      const bool all_history_levels_restored =
          history_depth_matches &&
          std::all_of(
              maintenance_history_checkpoint_levels_restored.begin(),
              maintenance_history_checkpoint_levels_restored.end(),
              [](std::uint8_t value) { return value != 0u; });
      if (!maintenance_rate_checkpoint_restored) {
        const auto [minimum_rate_publication_started,
                    maximum_rate_publication_started] =
            globalMinMaxUint64(
                maintenance_rate_publication_started ? 1u : 0u,
                velocity_extension_artifact_comm);
        (void)minimum_rate_publication_started;
        const bool restore_rate_checkpoint =
            maximum_rate_publication_started != 0u;
        const bool local_rate_restore_ready =
            !restore_rate_checkpoint ||
            maintenance_rate_before_transaction.has_value();
        if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                local_rate_restore_ready,
                velocity_extension_artifact_comm)) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Level-set maintenance rate "
              "rollback lacks a captured RateStateSnapshot on at least one "
              "communicator rank.");
        }
        if (restore_rate_checkpoint) {
          // The explicit target/start flag is set before any uDot mutation.
          // Never infer rollback need from a backend value revision.
          h.restoreRateState(*maintenance_rate_before_transaction);
        }
        maintenance_rate_checkpoint_restored = true;
      }
      if (!maintenance_checkpoint_ghosts_restored &&
          maintenance_requests_checkpoint_restored &&
          maintenance_current_checkpoint_restored &&
          all_history_levels_restored &&
          maintenance_rate_checkpoint_restored) {
        const bool local_restore_complete =
            maintenance_requests_checkpoint_restored &&
            maintenance_current_checkpoint_restored &&
            all_history_levels_restored &&
            maintenance_rate_checkpoint_restored;
        if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                local_restore_complete,
                velocity_extension_artifact_comm)) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Level-set maintenance "
              "rollback is incomplete on another communicator rank.");
        }
        // Each generic state assignment completed its own ghost refresh.  A
        // restored RateStateSnapshot already owns the captured backend-native
        // overlap state, so no unfenced multi-vector refresh remains here.
        maintenance_checkpoint_ghosts_restored = true;
      }
      maintenance_checkpoint_restored =
          maintenance_requests_checkpoint_restored &&
          maintenance_current_checkpoint_restored &&
          all_history_levels_restored &&
          maintenance_rate_checkpoint_restored &&
          maintenance_checkpoint_ghosts_restored;
      if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
              maintenance_checkpoint_restored,
              velocity_extension_artifact_comm)) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set maintenance "
            "rollback checkpoint remains incomplete on at least one "
            "communicator rank.");
      }
    };
    bool maintenance_transaction_published = false;
    bool maintenance_transaction_rejected = false;
    bool maintenance_publication_started = false;
    bool maintenance_geometry_commit_required = false;
    bool maintenance_geometry_commit_returned = false;
    bool maintenance_ledger_commit_completed = false;
    bool maintenance_rejection_records_logged = false;
    const auto rollback_and_reject_maintenance =
        [&](PostacceptMaintenanceRollbackReason reason) {
          const auto rollback_scope =
              PostacceptMaintenanceRollbackScope::
                  AcceptedEndpointMaintenanceOnly;
          std::exception_ptr local_geometry_restore_failure;
          if (maintenance_geometry_transaction) {
            try {
              maintenance_geometry_transaction->rollback();
            } catch (...) {
              local_geometry_restore_failure =
                  std::current_exception();
            }
          }
          const bool local_geometry_restored =
              local_geometry_restore_failure == nullptr &&
              (!maintenance_geometry_transaction ||
               !maintenance_geometry_transaction->active());
          if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                  local_geometry_restored,
                  velocity_extension_artifact_comm)) {
            if (local_geometry_restore_failure != nullptr) {
              std::rethrow_exception(
                  local_geometry_restore_failure);
            }
            throw std::runtime_error(
                "[svMultiPhysics::Application] Another active FE "
                "communicator rank failed to roll back postaccept "
                "maintenance geometry/cache state.");
          }
          if (maintenance_geometry_transaction &&
              !maintenance_geometry_transaction->active()) {
            maintenance_geometry_transaction.reset();
          }

          restore_maintenance_checkpoint();
          const bool local_checkpoint_restored =
              !maintenance_work_due ||
              maintenance_checkpoint_restored;
          if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                  local_checkpoint_restored,
                  velocity_extension_artifact_comm)) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Postaccept maintenance "
                "request/current/history rollback is incomplete on at "
                "least one communicator rank.");
          }

          bool restored_topology_verified =
              !postaccept_maintenance_topology_tracking_required;
          if (postaccept_maintenance_topology_tracking_required) {
            cut_refresh_cache->last_signature.reset();
            cut_refresh_cache->last_vector_signature.reset();
            const auto restored_endpoint_report =
                refreshActiveCutIntegrationContextCached(
                    sim,
                    params,
                    h.u(),
                    *cut_lifecycle,
                    *cut_refresh_cache,
                    "postaccept_maintenance_rollback_verification");
            const bool local_restored_topology_complete =
                postaccept_maintenance_baseline_topology_key
                    .has_value() &&
                *postaccept_maintenance_baseline_topology_key != 0u &&
                restored_endpoint_report.refreshed &&
                restored_endpoint_report.request_policy_key ==
                    expected_cut_request_policy_key &&
                restored_endpoint_report.topology_key ==
                    *postaccept_maintenance_baseline_topology_key &&
                cut_refresh_cache->topology_key.has_value() &&
                *cut_refresh_cache->topology_key ==
                    *postaccept_maintenance_baseline_topology_key;
            const auto [minimum_restored_topology_key,
                        maximum_restored_topology_key] =
                globalMinMaxUint64(
                    local_restored_topology_complete
                        ? restored_endpoint_report.topology_key
                        : 0u,
                    velocity_extension_artifact_comm);
            restored_topology_verified =
                local_restored_topology_complete &&
                minimum_restored_topology_key != 0u &&
                minimum_restored_topology_key ==
                    maximum_restored_topology_key &&
                minimum_restored_topology_key ==
                    *postaccept_maintenance_baseline_topology_key;
            if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                    restored_topology_verified,
                    velocity_extension_artifact_comm)) {
              throw std::runtime_error(
                  "[svMultiPhysics::Application] Postaccept maintenance "
                  "rollback could not verify the accepted-endpoint "
                  "cut-topology baseline communicator-wide.");
            }
            cut_report = restored_endpoint_report;
          }

          const auto staged_trial_row_count =
              level_set_maintenance_work.trialRows().size();
          const auto [minimum_staged_trial_row_count,
                      maximum_staged_trial_row_count] =
              globalMinMaxUint64(
                  static_cast<std::uint64_t>(
                      staged_trial_row_count),
                  velocity_extension_artifact_comm);
          const bool local_ledger_rejection_preflight_ready =
              level_set_maintenance_work.transactionActive() &&
              level_set_maintenance_work.acceptedRows().size() ==
                  maintenance_work_mark.accepted_rows &&
              level_set_maintenance_work.rejectedRows().size() ==
                  maintenance_work_mark.rejected_rows &&
              level_set_maintenance_work.acceptedAttempts().size() ==
                  maintenance_work_mark.accepted_attempts &&
              level_set_maintenance_work.rejectedAttempts().size() ==
                  maintenance_work_mark.rejected_attempts &&
              minimum_staged_trial_row_count ==
                  maximum_staged_trial_row_count &&
              minimum_staged_trial_row_count ==
                  static_cast<std::uint64_t>(
                      staged_trial_row_count);
          const bool local_rejection_evidence_may_publish =
              postacceptMaintenanceRejectionEvidenceMayPublish(
                  local_geometry_restored,
                  local_checkpoint_restored,
                  restored_topology_verified,
                  local_ledger_rejection_preflight_ready);
          if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                  local_rejection_evidence_may_publish,
                  velocity_extension_artifact_comm)) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Postaccept maintenance "
                "rollback recovery did not reach the collective terminal "
                "ledger-rejection preflight; no rejected work evidence "
                "was published.");
          }

          std::exception_ptr local_ledger_rejection_failure;
          try {
            level_set_maintenance_work.rejectTransaction();
          } catch (...) {
            local_ledger_rejection_failure =
                std::current_exception();
          }
          requirePostacceptMaintenanceRecoveryPhase(
              local_ledger_rejection_failure,
              velocity_extension_artifact_comm,
              "terminal_maintenance_ledger_rejection");
          const bool local_terminal_rejection_complete =
              !level_set_maintenance_work.transactionActive() &&
              level_set_maintenance_work.acceptedRows().size() ==
                  maintenance_work_mark.accepted_rows &&
              level_set_maintenance_work.acceptedAttempts().size() ==
                  maintenance_work_mark.accepted_attempts &&
              level_set_maintenance_work.rejectedRows().size() ==
                  maintenance_work_mark.rejected_rows +
                      staged_trial_row_count &&
              level_set_maintenance_work.rejectedAttempts().size() ==
                  maintenance_work_mark.rejected_attempts + 1u &&
              level_set_maintenance_work.trialRows().empty();
          if (!collectivePostacceptMaintenanceRecoveryPhaseReady(
                  local_terminal_rejection_complete,
                  velocity_extension_artifact_comm)) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Postaccept maintenance "
                "terminal ledger rejection is inconsistent across the "
                "communicator; rejected rows were not logged.");
          }

          maintenance_transaction_rejected = true;
          level_set_maintenance_changed = false;
          maintenance_commit_logs.clear();

          if (!maintenance_rejection_records_logged) {
            logLevelSetMaintenanceWorkPublishedSince(
                level_set_maintenance_work,
                maintenance_work_mark,
                application::core::LevelSetMaintenanceWorkStatus::Rejected);
            maintenance_rejection_records_logged = true;
          }

          const auto topology_evidence =
              postacceptMaintenanceTopologyEvidence(
                  postaccept_maintenance_baseline_topology_key,
                  postaccept_maintenance_final_topology_key);
          svmp::FE::logRecord(
              svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                  .diagnostic("level_set_maintenance_transaction")
                  .rootOnly()
                  .value("step", h.stepIndex())
                  .value("reason_code", postacceptMaintenanceRollbackReasonName(reason))
                  .value("rollback_scope", postacceptMaintenanceRollbackScopeName(rollback_scope))
                  .text("outcome", "maintenance_transaction_rejected")
                  .boolean("physical_step_retained", true)
                  .boolean("full_time_step_rollback", false)
                  .boolean("maintenance_state_change_retained", false)
                  .boolean("geometry_state_restored", true)
                  .boolean("request_current_history_state_restored", true)
                  .boolean("restored_topology_verified", restored_topology_verified)
                  .boolean("maintenance_work_ledger_rejected", true)
                  .boolean("free_surface_energy_ledger_rejected", false)
                  .boolean("topology_baseline_present", topology_evidence.baseline_present)
                  .value("topology_baseline_key", topology_evidence.baseline_key)
                  .boolean("topology_final_present", topology_evidence.final_present)
                  .value("topology_final_key", topology_evidence.final_key)
                  .boolean("topology_keys_equal", topology_evidence.keys_equal));
        };
    try {
      const auto ensure_maintenance_geometry_transaction = [&] {
        if (!maintenance_geometry_transaction) {
          std::unique_ptr<LevelSetMaintenanceGeometryTransaction>
              prepared_transaction;
          std::exception_ptr local_transaction_prepare_failure;
          try {
            prepared_transaction =
                std::make_unique<LevelSetMaintenanceGeometryTransaction>(
                    sim,
                    *cut_lifecycle,
                    *cut_refresh_cache,
                    transient_active_cut_requests);
          } catch (...) {
            local_transaction_prepare_failure =
                std::current_exception();
          }
          requireCollectivePhasePreparation(
              local_transaction_prepare_failure,
              velocity_extension_artifact_comm,
              "postaccept_maintenance_geometry_transaction_begin");
          maintenance_geometry_transaction =
              std::move(prepared_transaction);
        }
      };
      const LevelSetMaintenanceStageObserver observe_stage =
          [&](application::core::LevelSetMaintenanceWorkSubstage
                  substage,
              std::span<const svmp::FE::Real> before_candidate,
              std::span<const svmp::FE::Real> after_candidate) {
            ensure_maintenance_geometry_transaction();
            const bool redistancing = substage == application::core::
                LevelSetMaintenanceWorkSubstage::Reinitialization;
            std::optional<std::string> geometry_rejection;
            std::exception_ptr failure;
            try {
              cut_report = maintenance_geometry_transaction->refresh(params, after_candidate);
            } catch (const svmp::FE::InadmissibleGeneratedGeometry& error) {
              if (!redistancing) {
                throw;
              }
              geometry_rejection = error.what();
            } catch (...) {
              if (!redistancing) {
                throw;
              }
              failure = std::current_exception();
            }
            if (redistancing) {
              requireCollectivePhasePreparation(failure, velocity_extension_artifact_comm,
                                                "redistancing_candidate_geometry");
              if (globalAnyBool(geometry_rejection.has_value(), velocity_extension_artifact_comm)) {
                // A failed partial refresh may have installed candidate rows.
                // Rebuild every rank from the last admissible stage before its
                // geometry, rate history or work record can be published.
                try {
                  cut_report = maintenance_geometry_transaction->refresh(
                      params, before_candidate, /*force_rebuild=*/true);
                } catch (...) {
                  failure = std::current_exception();
                }
                requireCollectivePhasePreparation(failure, velocity_extension_artifact_comm,
                                                  "redistancing_preceding_geometry_restore");
                throw svmp::FE::level_set::RedistancingGeometryRejected(geometry_rejection.value_or(
                    "another rank rejected the generated redistancing geometry"));
              }
            }
            svmp::Physics::formulations::navier_stokes::free_surface::stageLevelSetMaintenanceWorkRow(
                level_set_maintenance_work,
                maintenance_work_rows,
                staged_maintenance_functionals,
                substage,
                before_candidate,
                after_candidate);
          };
      const LevelSetMaintenanceCandidateValidator validate_candidate =
          [&](std::span<const svmp::FE::Real> candidate) {
            ensure_maintenance_geometry_transaction();
            // The final candidate usually equals the after-candidate of the
            // last maintenance stage, whose refresh already generated its
            // geometry.  The cached refresh keeps that context only when its
            // content signature and snapshot source revisions prove it, so
            // the topology key below is the one a rebuild would produce.
            // SVMP_DISABLE_POSTACCEPT_CUT_REUSE=1 restores the forced rebuild.
            auto validator_report = maintenance_geometry_transaction->refresh(
                params,
                candidate,
                /*force_rebuild=*/parseBoolEnv(
                    "SVMP_DISABLE_POSTACCEPT_CUT_REUSE", false));
            const bool keep_generating_report =
                validator_report.reused_installed_context &&
                cut_report.refreshed &&
                cut_report.topology_key == validator_report.topology_key &&
                cut_report.evaluated_state_source_revisions ==
                    validator_report.evaluated_state_source_revisions;
            if (!keep_generating_report) {
              // Otherwise cut_report keeps the full report of the refresh
              // that generated the installed context, for the accepted-step
              // log below.
              cut_report = std::move(validator_report);
            }
            if (postaccept_maintenance_topology_tracking_required &&
                cut_report.request_policy_key ==
                    expected_cut_request_policy_key &&
                cut_report.topology_key != 0u &&
                cut_refresh_cache->topology_key.has_value() &&
                *cut_refresh_cache->topology_key ==
                    cut_report.topology_key) {
              // This validator runs once after every maintenance transform.
              // Intermediate stage/line-search refreshes deliberately do not
              // contribute to the publication decision.
              postaccept_maintenance_final_topology_key =
                  cut_report.topology_key;
            } else if (
                postaccept_maintenance_topology_tracking_required) {
              postaccept_maintenance_final_topology_key.reset();
            }
          };
      level_set_maintenance_changed = applyLevelSetMaintenance(
          sim,
          h,
          level_set_maintenance,
          pending_contact_stages,
          pending_contact_stage_constraints,
          pending_contact_stage_solution,
          validate_candidate,
          observe_stage,
          &maintenance_commit_logs,
          &maintenance_rate_publication_started,
          kinematic_baselines);
      if (postaccept_maintenance_topology_tracking_required &&
          !level_set_maintenance_changed) {
        // Even a no-op maintenance schedule receives an explicit final
        // validator refresh.  Do not infer equality merely from the absence
        // of an algebraic update.
        const auto unchanged_final_candidate =
            gatherFeOrderedSolution(
                h.u(), velocity_extension_artifact_comm);
        validate_candidate(unchanged_final_candidate);
      }
      if (maintenance_work_due) {
        const auto topology_evidence =
            postacceptMaintenanceTopologyEvidence(
                postaccept_maintenance_baseline_topology_key,
                postaccept_maintenance_final_topology_key);
        const auto local_topology_decision =
            postaccept_maintenance_topology_tracking_required
                ? classifyPostacceptMaintenanceTopologyEvidence(
                      topology_evidence)
                : PostacceptMaintenanceTopologyDecision::Commit;
        const std::array<std::uint64_t, 7>
            local_topology_evidence_words{{
                postaccept_maintenance_topology_tracking_required
                    ? 1u
                    : 0u,
                topology_evidence.baseline_present ? 1u : 0u,
                topology_evidence.baseline_key,
                topology_evidence.final_present ? 1u : 0u,
                topology_evidence.final_key,
                topology_evidence.keys_equal ? 1u : 0u,
                static_cast<std::uint64_t>(local_topology_decision),
            }};
        bool topology_evidence_identical_across_communicator =
            true;
        for (const auto word : local_topology_evidence_words) {
          const auto [minimum_word, maximum_word] =
              globalMinMaxUint64(
                  word, velocity_extension_artifact_comm);
          topology_evidence_identical_across_communicator =
              minimum_word == maximum_word &&
              topology_evidence_identical_across_communicator;
        }
        const bool communicator_complete_equal_topology =
            postaccept_maintenance_topology_tracking_required &&
            topology_evidence_identical_across_communicator &&
            local_topology_decision ==
                PostacceptMaintenanceTopologyDecision::Commit;
        const bool communicator_complete_topology_mismatch =
            postaccept_maintenance_topology_tracking_required &&
            topology_evidence_identical_across_communicator &&
            local_topology_decision ==
                PostacceptMaintenanceTopologyDecision::
                    RejectMaintenance;
        std::vector<std::uint64_t> commit_state_words;
        commit_state_words.reserve(
            27u + 3u * static_cast<std::size_t>(
                            std::max(0, h.historyDepth())));
        for (const auto word : local_topology_evidence_words) {
          appendMaintenanceScheduleWord(
              commit_state_words, word);
        }
        appendMaintenanceScheduleWord(commit_state_words, 1u);
        appendMaintenanceScheduleBool(
            commit_state_words,
            static_cast<bool>(maintenance_geometry_transaction));
        appendMaintenanceScheduleBool(
            commit_state_words,
            maintenance_geometry_transaction &&
                maintenance_geometry_transaction->active());
        appendMaintenanceScheduleBool(
            commit_state_words, level_set_maintenance_changed);
        const auto current_after_maintenance =
            gatherFeOrderedSolution(
                h.u(), velocity_extension_artifact_comm);
        // Content is bound by the algebraic revisions of the gathered
        // vectors.  GenericVector::valueRevision() counts rank-local
        // modifications and differs between ranks, so it must not enter
        // the cross-rank commit words.
        appendMaintenanceScheduleWord(
            commit_state_words,
            levelSetMaintenanceAlgebraicRevision(
                current_after_maintenance));
        appendMaintenanceScheduleSigned(
            commit_state_words, h.historyDepth());
        bool local_transaction_invariants_satisfied =
            maintenance_history_before_transaction.size() ==
                static_cast<std::size_t>(h.historyDepth()) &&
            current_after_maintenance.size() ==
                maintenance_current_before_transaction.size() &&
            (!level_set_maintenance_changed ||
             (maintenance_geometry_transaction &&
              maintenance_geometry_transaction->active())) &&
            (!maintenance_geometry_transaction ||
             maintenance_geometry_transaction->active()) &&
            topology_evidence_identical_across_communicator &&
            (!postaccept_maintenance_topology_tracking_required ||
             local_topology_decision !=
                 PostacceptMaintenanceTopologyDecision::
                     InvariantFailure);
        for (int level = 1; level <= h.historyDepth(); ++level) {
          const auto history_after_maintenance =
              gatherFeOrderedSolution(
                  h.uPrevK(level),
                  velocity_extension_artifact_comm);
          appendMaintenanceScheduleWord(
              commit_state_words,
              levelSetMaintenanceAlgebraicRevision(
                  history_after_maintenance));
          appendMaintenanceScheduleWord(
              commit_state_words,
              static_cast<std::uint64_t>(
                  history_after_maintenance.size()));
          const auto index =
              static_cast<std::size_t>(level - 1);
          local_transaction_invariants_satisfied =
              index <
                  maintenance_history_before_transaction.size() &&
              history_after_maintenance.size() ==
                  maintenance_history_before_transaction[index].size() &&
              local_transaction_invariants_satisfied;
        }
        const auto [minimum_u_dot_present, maximum_u_dot_present] =
            globalMinMaxUint64(
                h.hasUDotState() ? 1u : 0u,
                velocity_extension_artifact_comm);
        const auto [minimum_u_ddot_present, maximum_u_ddot_present] =
            globalMinMaxUint64(
                h.hasUDDotState() ? 1u : 0u,
                velocity_extension_artifact_comm);
        const bool u_dot_presence_agrees =
            minimum_u_dot_present == maximum_u_dot_present;
        const bool u_ddot_presence_agrees =
            minimum_u_ddot_present == maximum_u_ddot_present;
        appendMaintenanceScheduleBool(
            commit_state_words, h.hasUDotState());
        appendMaintenanceScheduleBool(
            commit_state_words, h.hasUDDotState());
        appendMaintenanceScheduleBool(
            commit_state_words,
            maintenance_rate_publication_started);
        if (u_dot_presence_agrees && maximum_u_dot_present != 0u) {
          const auto u_dot_after_maintenance =
              gatherFeOrderedSolution(
                  h.uDot(), velocity_extension_artifact_comm);
          appendMaintenanceScheduleWord(
              commit_state_words,
              levelSetMaintenanceAlgebraicRevision(
                  u_dot_after_maintenance));
          appendMaintenanceScheduleWord(
              commit_state_words,
              static_cast<std::uint64_t>(
                  u_dot_after_maintenance.size()));
          local_transaction_invariants_satisfied =
              u_dot_after_maintenance.size() ==
                  current_after_maintenance.size() &&
              local_transaction_invariants_satisfied;
        } else {
          appendMaintenanceScheduleWord(commit_state_words, 0u);
          appendMaintenanceScheduleWord(commit_state_words, 0u);
        }
        if (u_ddot_presence_agrees && maximum_u_ddot_present != 0u) {
          const auto u_ddot_after_maintenance =
              gatherFeOrderedSolution(
                  h.uDDot(), velocity_extension_artifact_comm);
          appendMaintenanceScheduleWord(
              commit_state_words,
              levelSetMaintenanceAlgebraicRevision(
                  u_ddot_after_maintenance));
          appendMaintenanceScheduleWord(
              commit_state_words,
              static_cast<std::uint64_t>(
                  u_ddot_after_maintenance.size()));
          local_transaction_invariants_satisfied =
              u_ddot_after_maintenance.size() ==
                  current_after_maintenance.size() &&
              local_transaction_invariants_satisfied;
        } else {
          appendMaintenanceScheduleWord(commit_state_words, 0u);
          appendMaintenanceScheduleWord(commit_state_words, 0u);
        }
        local_transaction_invariants_satisfied =
            u_dot_presence_agrees &&
            u_ddot_presence_agrees &&
            (!maintenance_rate_publication_started ||
             maximum_u_dot_present != 0u) &&
            local_transaction_invariants_satisfied;
        const auto request_schedule =
            canonicalLevelSetMaintenanceRequestSchedule(
                level_set_maintenance,
                LevelSetMaintenanceScheduleStage::
                    AcceptedEndpointPostStep,
                h.stepIndex());
        appendCanonicalLevelSetMaintenanceScheduleSection(
            commit_state_words, request_schedule);
        const auto geometry_state =
            canonicalLevelSetMaintenanceGeometryState(
                sim, level_set_maintenance);
        appendCanonicalLevelSetMaintenanceGeometrySection(
            commit_state_words, geometry_state);
        local_transaction_invariants_satisfied =
            request_schedule.supported &&
            geometry_state.supported &&
            local_transaction_invariants_satisfied;
        const auto non_topology_decision =
            application::core::
                collectiveLevelSetMaintenanceTransactionDecision(
                    level_set_maintenance_work,
                    local_transaction_invariants_satisfied,
                    velocity_extension_artifact_comm,
                    commit_state_words);
        if (non_topology_decision ==
            application::core::
                LevelSetMaintenanceTransactionDecision::Reject) {
          rollback_and_reject_maintenance(
              PostacceptMaintenanceRollbackReason::
                  CollectiveConsensusRejection);
          throw std::runtime_error(
              "[svMultiPhysics::Application] Postaccept level-set "
              "maintenance failed invariant/consensus validation; "
              "the accepted physical endpoint was restored and retained.");
        }
        if (communicator_complete_topology_mismatch) {
          rollback_and_reject_maintenance(
              PostacceptMaintenanceRollbackReason::
                  MaintenanceCutTopologyChanged);
        } else if (
            postaccept_maintenance_topology_tracking_required &&
            !communicator_complete_equal_topology) {
          rollback_and_reject_maintenance(
              PostacceptMaintenanceRollbackReason::
                  CollectiveConsensusRejection);
          throw std::logic_error(
              "[svMultiPhysics::Application] Postaccept maintenance "
              "topology evidence passed non-topology consensus without a "
              "complete equal or complete mismatched classification.");
        }
      }
      if (!maintenance_transaction_rejected) {
        maintenance_publication_started = true;
        maintenance_geometry_commit_required =
            static_cast<bool>(maintenance_geometry_transaction);
        maintenance_geometry_commit_returned =
            !maintenance_geometry_commit_required;
        try {
          if (maintenance_geometry_transaction) {
            maintenance_geometry_transaction->commit();
          }
          maintenance_geometry_commit_returned = true;
          if (level_set_maintenance_work.transactionActive()) {
            level_set_maintenance_work.commitTransaction();
          }
          maintenance_ledger_commit_completed = true;
          maintenance_transaction_published = true;
        } catch (...) {
          maintenance_ledger_commit_completed =
              !level_set_maintenance_work.transactionActive();
          svmp::FE::logRecord(
              svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                  .diagnostic("level_set_maintenance_transaction")
                  .rootOnly()
                  .value("step", h.stepIndex())
                  .text("outcome", "publication_failed")
                  .boolean("geometry_commit_required", maintenance_geometry_commit_required)
                  .boolean("geometry_commit_returned", maintenance_geometry_commit_returned)
                  .boolean("ledger_transaction_inactive", maintenance_ledger_commit_completed)
                  .boolean("rollback_claimed", false));
          throw;
        }
      }
      if (maintenance_transaction_published &&
          maintenance_geometry_transaction) {
        svmp::FE::logRecord(
            svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                .diagnostic("level_set_maintenance_transaction")
                .rootOnly()
                .value("step", h.stepIndex())
                .text("outcome", "committed")
                .boolean("geometry_validated_before_commit", true)
                .boolean("accepted_state_change", level_set_maintenance_changed));
      }
      if (maintenance_transaction_published) {
        logLevelSetMaintenanceWorkPublishedSince(
            level_set_maintenance_work,
            maintenance_work_mark,
            application::core::LevelSetMaintenanceWorkStatus::Accepted);
      }
    } catch (...) {
      const auto failure = std::current_exception();
      if (maintenance_transaction_published ||
          maintenance_transaction_rejected) {
        std::rethrow_exception(failure);
      }
      if (maintenance_publication_started) {
        svmp::FE::logRecord(
            svmp::FE::LogRecord("LevelSetMaintenance", "maintenance transaction")
                .diagnostic("level_set_maintenance_transaction")
                .rootOnly()
                .value("step", h.stepIndex())
                .text("outcome", "publication_failed")
                .boolean("geometry_commit_required", maintenance_geometry_commit_required)
                .boolean("geometry_commit_returned", maintenance_geometry_commit_returned)
                .boolean("ledger_transaction_inactive", maintenance_ledger_commit_completed)
                .boolean("rollback_claimed", false));
        std::rethrow_exception(failure);
      }
      try {
        rollback_and_reject_maintenance(
            PostacceptMaintenanceRollbackReason::
                CandidateException);
      } catch (const std::exception& recovery_error) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set maintenance "
            "recovery failed after candidate failure: " +
            std::string(recovery_error.what()));
      }
      std::rethrow_exception(failure);
    }
    energy.recordAcceptedStepMaintenanceAccount(
        h,
        level_set_maintenance_work,
        pending_phase_work_mark.accepted_attempts,
        pending_phase_work_mark.accepted_rows,
        step_acceptance_attempt);
    if (!level_set_maintenance_changed && !carried_flow) {
      cut_report = refreshActiveCutIntegrationContextCached(
          sim, params, h.u(), *cut_lifecycle, *cut_refresh_cache,
          "accepted_step");
    }
    svmp::FE::logRecords(maintenance_commit_logs);
    if (parseBoolEnv("SVMP_CUT_RULE_DUMP", false)) {
      dumpActiveCutVolumeRulesForProbe(*sim.fe_system, h.stepIndex());
    }
    (void)updateLevelSetAdvectionVelocities(
        sim, h, level_set_advection_velocity);
    reimposeAcceptedMasterBearingState(h, *sim.fe_system);
    recordAcceptedMeshBoundaryProvenanceAtEndpoint(
        sim,
        static_cast<std::uint64_t>(h.stepIndex()),
        h.time(),
        h.dt());
    energy.publishAcceptedEnergy(h, pending_contact_stages);
    clear_pending_contact_provenance();
    if (level_set_maintenance_changed && cut_report.refreshed) {
      svmp::FE::logRecord(
          svmp::FE::LogRecord("LevelSetMaintenancePipeline", "refreshed cut context")
              .diagnostic("level_set_maintenance_cut_context_refresh")
              .rootOnly()
              .value("step", h.stepIndex())
              .value("cut_context_revision", cut_report.value_revision)
              .value("cell_count", cut_report.cell_count)
              .value("corner_linearized_cells", cut_report.corner_linearized_cell_count)
              .value("active_cut_cells", cut_report.active_cut_cells)
              .value("active_quadrature_points", cut_report.active_quadrature_points)
              .value("domain_interface_quadrature_point_count", cut_report.domain_interface_quadrature_point_count)
              .value("domain_volume_quadrature_point_count", cut_report.domain_volume_quadrature_point_count)
              .value("domain_total_quadrature_point_count", cut_report.domain_total_quadrature_point_count)
              .value("backend_volume_quadrature_point_count", cut_report.backend_volume_quadrature_point_count)
              .value("backend_interface_quadrature_point_count", cut_report.backend_interface_quadrature_point_count)
              .value("backend_total_quadrature_point_count", cut_report.backend_volume_quadrature_point_count + cut_report.backend_interface_quadrature_point_count)
              .value("backend_elapsed_seconds", cut_report.backend_elapsed_seconds)
              .value("generated_cell_cache_hits", cut_report.generated_cell_cache_hits)
              .value("generated_cell_cache_misses", cut_report.generated_cell_cache_misses)
              .value("generated_cell_cache_unchanged_dof_hits", cut_report.generated_cell_cache_unchanged_dof_hits)
              .value("generated_cell_refresh_candidates", cut_report.generated_cell_refresh_candidates)
              .value("generated_cell_directly_affected", cut_report.generated_cell_directly_affected)
              .value("generated_cell_affected_neighborhood", cut_report.generated_cell_affected_neighborhood)
              .value("generated_domain_cache_hits", cut_report.generated_domain_cache_hits)
              .value("process_vm_kb", cut_report.process_vm_kb)
              .value("process_rss_kb", cut_report.process_rss_kb)
              .value("basis_cache_entries", cut_report.basis_cache_entries)
              .value("negative_volume", cut_report.negative_volume)
              .value("negative_reference_volume", cut_report.negative_volume)
              .value("negative_physical_volume", cut_report.negative_physical_volume)
              .value("positive_volume", cut_report.positive_volume)
              .value("positive_reference_volume", cut_report.positive_volume)
              .value("positive_physical_volume", cut_report.positive_physical_volume)
              .value("cut_adjacent_facets", cut_report.cut_adjacent_facets));
    }
    capture_kinematic_baselines(h);
    logWetVolumeDiagnostics(
        activeCutVolumeRequests(params),
        sim.fe_system->cutIntegrationContext(),
        sim.fe_system->meshAccess(),
        sim.primary_mesh ? sim.primary_mesh->n_cells() : 0u,
        activeFESystemCommunicator(*sim.fe_system),
        h.stepIndex(),
        h.time(),
        initial_wet_volume_by_key);
    auto vtk_start = std::chrono::steady_clock::now();
    const bool redistance_carried = carried_flow && carried_equation != sim.resolved_level_set_equations_by_input_index.end() &&
        svmp::FE::level_set::shouldApplyLevelSetInterfacePreservingRedistancing(
            (*carried_equation)->equation_keys.transport.interface_preserving_redistancing, h.stepIndex());
    if (redistance_carried) {
      const auto source = cut_geometry->captureMaterialSource(carried_flow->domain_id);
      const auto distance = updatePlanarMaterialDistance(sim, *source, *carried_flow);
      svmp::FE::logRecord(svmp::FE::LogRecord("ApplicationDriver", "carried interface redistancing")
          .diagnostic("carried_interface_redistancing").rootOnly().value("step", h.stepIndex())
          .text("field", sim.fe_system->fieldRecord(carried_flow->level_set).name)
          .value("interface_segments", distance.interface_segments).value("open_ends", distance.open_ends)
          .value("trajectory_source_digest", source->trajectorySourceDigest()));
    }
    outputResults(sim, params, h.stepIndex(), h.time(), pvd, opts.scheme,
                  carried_flow ? cut_geometry.get() : nullptr, redistance_carried);
    vtk_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - vtk_start).count();
    if (svmp::MeshComm::world().rank() == 0) {
      for (const auto& pins : sim.fe_system->rootlessIslandPins()) {
        auto& history = island_pin_history[{pins.field, pins.interface_marker, pins.active_side}];
        if (history.accepted_steps == 0) {
          history.first_step = h.stepIndex();
        }
        ++history.accepted_steps;
        history.last_step = h.stepIndex();
        history.max_islands = std::max(history.max_islands, pins.islands);
        history.max_pinned_dofs = std::max(history.max_pinned_dofs, pins.pinned_dofs);
        history.max_physical_volume = std::max(history.max_physical_volume, pins.physical_volume);
      }
    }
  };
  callbacks.on_step_rejected = [&](const svmp::FE::timestepping::TimeHistory& h,
                                  svmp::FE::timestepping::StepRejectReason reason,
                                  const svmp::FE::timestepping::NewtonReport& nr) {
    if (nr.external_state_discontinuity) {
      if (reason != svmp::FE::timestepping::StepRejectReason::
                        CutTopologyChanged) {
        throw std::logic_error(
            "[svMultiPhysics::Application] An external-state discontinuity was not mapped to a cut-topology step rejection.");
      }
      oopCout()
          << "[svMultiPhysics::Application] Transient cut-topology attempt"
          << " diagnostic=cut_topology_early_step_rejection"
          << " accepted_topology_key="
          << cut_topology_attempt_tracker
                 ->acceptedTopologyKey()
                 .value_or(0u)
          << " first_mismatched_topology_key="
          << cut_topology_attempt_tracker
                 ->firstMismatchedTopologyKey()
                 .value_or(0u)
          << " last_observed_topology_key="
          << cut_topology_attempt_tracker
                 ->lastObservedTopologyKey()
                 .value_or(0u)
          << " restored_topology_key="
          << cut_refresh_cache->topology_key.value_or(0u)
          << " first_mismatch_provenance="
          << (cut_topology_attempt_tracker
                      ->firstMismatchProvenance()
                      .empty()
                  ? "unknown"
                  : cut_topology_attempt_tracker
                        ->firstMismatchProvenance())
          << " action=invalidate_and_retry" << std::endl;
      invalidate_transient_cut_topology_dependent_state();
    }
    energy.recordRejectedAttempt(h, reason);
    oopCout() << "[svMultiPhysics::Application] TimeLoop: step_rejected step=" << h.stepIndex()
              << " time=" << h.time() << " dt=" << h.dt() << " reason=" << step_reject_reason_to_string(reason)
              << " (newton: converged=" << nr.converged << " iters=" << nr.iterations
              << " outer_iters=" << nr.outer_iterations
              << " inner_iters_total=" << nr.inner_iterations_total
              << " ||r||=" << nr.residual_norm
              << " ||r_field||=" << nr.field_residual_norm
              << " ||r_aux||=" << nr.auxiliary_residual_norm << ")"
              << " outer_dynamic_relaxation_enabled="
              << nr.outer_dynamic_relaxation_enabled
              << " outer_dynamic_relaxation_updates="
              << nr.outer_dynamic_relaxation_updates
              << " outer_dynamic_relaxation_safeguards="
              << nr.outer_dynamic_relaxation_safeguards
              << " outer_dynamic_relaxation_resets="
              << nr.outer_dynamic_relaxation_resets
              << " outer_dynamic_relaxation_factor="
              << nr.outer_dynamic_relaxation_factor
              << " outer_relaxed_state_change_norm="
              << nr.outer_relaxed_state_change_norm
              << " outer_raw_contraction_ratio="
              << nr.outer_raw_contraction_ratio
              << " external_state_discontinuity="
              << nr.external_state_discontinuity
              << " external_state_discontinuity_restarts="
              << nr.external_state_discontinuity_restarts
              << std::endl;
  };
  callbacks.on_dt_updated = [&](double old_dt, double new_dt, int step_index, int attempt_index) {
    if (!oopTraceEnabled()) {
      return;
    }
    oopCout() << "[svMultiPhysics::Application] TimeLoop: dt_updated step=" << step_index
              << " attempt=" << attempt_index << " old_dt=" << old_dt << " new_dt=" << new_dt << std::endl;
  };

  // The free-surface step participants observe each converged operator
  // stage, in this order, before the conservative-phase snapshot of the
  // base callback.
  svmp::FE::timestepping::StepParticipantList free_surface_step_participants;
  addFreeSurfaceStepParticipants(free_surface_step_participants,
                                 contact_stage_participant,
                                 fitted_ale_stage_participant,
                                 two_fluid_stage_participant,
                                 energy_participant);
  callbacks = free_surface_step_participants.callbacks(std::move(callbacks));
  // The cut geometry's step participants: the entry part before each of its
  // callbacks, the exit part before the discard and after the commit.
  callbacks = cut_geometry_step_participants.callbacks(std::move(callbacks));
  // The scalar history (<Write_scalar_history>), after every other
  // participant of an accepted step.
  const auto scalar_history = makeScalarHistoryWriter(sim, params, restart ? &*restart : nullptr,
      restart_prefix, carried_flow && restart_interval > 0);
  if (scalar_history) {
    svmp::FE::timestepping::StepParticipantList scalar_history_participants;
    scalar_history_participants.add(
        scalar_history, svmp::FE::timestepping::StepParticipantOrder::AfterBase);
    callbacks = scalar_history_participants.callbacks(std::move(callbacks));
  }

  kinematic_baselines = initialLevelSetKinematicBaselines(
      sim, *sim.time_history, level_set_maintenance,
      level_set_advection_velocity);
  svmp::FE::timestepping::TimeLoop loop(opts);
  oopCout() << "[svMultiPhysics::Application] TimeLoop: entering loop.run()" << std::endl;
  auto loop_start = std::chrono::steady_clock::now();
  svmp::FE::timestepping::TimeLoopReport rep;
  try {
    if (carried_flow) {
      const int max_geometry_iterations = opts.newton.external_state_fixed_point.max_iterations;
      opts.newton.external_state_fixed_point.enabled = false;
      const auto make_solvers = [&] {
        auto s = createSimulationSolvers(params, *sim.fe_system, false);
        return material_flow::PlanarMaterialFlowSolvers{std::move(s.backend), std::move(s.linear_solver)};
      };
      const auto refresh = [&](const svmp::FE::timestepping::TimeHistory& h) {
        (void)cut_geometry->refreshCached(stateViewForHistory(h), "carried_material");
      };
      std::optional<RetainedMaterialScalarHistory> retained_scalars;
      const auto save = [&](const svmp::FE::interfaces::PlanarMaterialCut& cut,
                            const svmp::FE::dofs::PlanarMaterialP1Layout& layout, double map_elapsed, double next_dt) {
        const auto& history = *sim.time_history;
        const auto time_tolerance = 1000 * std::numeric_limits<double>::epsilon() *
            std::max({1., std::abs(opts.t_end), std::abs(opts.t0), opts.max_steps * opts.dt});
        if (restart_interval == 0 || (history.stepIndex() % restart_interval != 0 &&
                                     history.time() + time_tolerance < opts.t_end)) return;
        if (!scalar_history && !retained_scalars) {
          // A disabled writer only needs its inherited observations when publishing a checkpoint.
          retained_scalars = restart
              ? retainMaterialScalarHistory(restart_directory / "scalar_history.csv", *restart,
                                            restart_prefix, opts.t0, material_comm)
              : RetainedMaterialScalarHistory{};
        }
        const svmp::FE::assembly::MeshAccess mesh(*sim.primary_mesh);
        PlanarMaterialRestart accepted;
        accepted.scheme = static_cast<std::uint64_t>(opts.scheme);
        accepted.spectral_radius = opts.generalized_alpha_rho_inf;
        accepted.density = carried_flow->density;
        accepted.map_elapsed = map_elapsed;
        accepted.next_dt = next_dt;
        accepted.accepted_step = history.stepIndex();
        accepted.geometry = svmp::FE::systems::packPlanarMaterialCheckpoint(cut, mesh, material_comm);
        accepted.history = material_flow::packPlanarMaterialTimeHistory(*sim.fe_system, history, carried_flow->velocity,
            carried_flow->pressure, layout, cut);
        accepted.background = packMaterialBackgroundField(sim, carried_flow->level_set);
        std::exception_ptr metadata_failure;
        if (material_comm.rank() == 0) try {
          accepted.policy = PlanarMaterialRestartPolicy{dt, history.time(),
              opts.step_controller ? opts.step_controller->checkpointSignature() : std::string{"fixed"}, budget_origin};
          accepted.initial_wet_volume = initial_wet_volume_by_key;
          accepted.maintenance_sequence = level_set_maintenance_transaction_sequence;
          accepted.energy_sequence = energy.free_surface_energy_transaction_sequence;
          accepted.energy_history_contiguous = energy.free_surface_energy_history_contiguous;
          if (scalar_history) {
            accepted.scalar_history = scalar_history->acceptedPrefix().value();
            accepted.scalar_endpoint = PlanarMaterialStepTime{history.stepIndex(), history.time()};
            accepted.output_directory = restart_directory.empty() ? std::filesystem::path{"."} : restart_directory;
          } else {
            accepted.scalar_history = retained_scalars->bytes;
            accepted.scalar_endpoint = retained_scalars->endpoint;
          }
          if (pvd) {
            accepted.outputs = pvd->entries;
            accepted.output_directory = pvd->pvd_path.has_parent_path() ? pvd->pvd_path.parent_path() : std::filesystem::path{"."};
          }
        } catch (...) { metadata_failure = std::current_exception(); }
        svmp::FE::systems::requireCollectivePhasePreparation(metadata_failure, material_comm, "capture carried checkpoint metadata");
        writePlanarMaterialRestart(restart_prefix, restart_options.overwrite_restart_file.value(), accepted, material_comm);
      };
      material_flow::PlanarMaterialFlowBalanceObserver report_components;
      if (requestsCarriedComponentVolume(params, sim) && material_comm.rank() == 0)
        report_components = [&](int step, auto intervals) {
          logPlanarMaterialComponentBalances(carried_flow->domain_id, step, intervals);
        };
      energy.recordInitialBaseline(*sim.time_history);
      rep = material_flow::runPlanarMaterialFlow(transient, *cut_geometry, *sim.time_history, sim.backend,
          sim.linear_solver, opts, max_geometry_iterations, carried_flow->displacement_tolerance,
          make_solvers, refresh, callbacks, save, report_components, resumed_step_ceiling);
    } else {
      rep = loop.run(transient, *sim.backend, *sim.linear_solver, *sim.time_history, callbacks);
    }
  } catch (...) {
    logAcceptedRedistancingSummary(level_set_maintenance);
    throw;
  }
  double loop_total = std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_start).count();
  oopCout() << "[svMultiPhysics::Application] TimeLoop: loop.run() returned success=" << rep.success
            << " steps_taken=" << rep.steps_taken << " final_time=" << rep.final_time
            << " message='" << rep.message << "'" << std::endl;

  // ===== PRINT TOP-LEVEL TIMING =====
  {
    const auto mpi_comm = svmp::MeshComm::world();
    if (mpi_comm.rank() == 0) {
      double solve_time = loop_total - vtk_total_time;
      fprintf(stderr,
        "\n*** TOP-LEVEL TIMING SUMMARY (rank 0) ***\n"
        "  Total time loop:      %10.6f s\n"
        "  Solve (Newton+linear):%10.6f s  (%5.1f%%)\n"
        "  VTK output:           %10.6f s  (%5.1f%%)\n"
        "*******************************************\n",
        loop_total,
        solve_time, 100.0 * solve_time / loop_total,
        vtk_total_time, 100.0 * vtk_total_time / loop_total);
    }
  }
  // ====================================

  // Whether the ghost halo was deep enough for a partition-independent
  // discretization (communicator-global totals; nonzero values mean the
  // result depends on the partition and <Ghost_layers> should grow).
  if (svmp::MeshComm::world().size() > 1 && svmp::MeshComm::world().rank() == 0) {
    oopCout() << "[svMultiPhysics::Application] Halo correctness "
              << svmp::FE::diagnostics::haloCorrectnessSummary() << std::endl;
  }
  logAcceptedRedistancingSummary(level_set_maintenance);
  for (const auto& [key, history] : island_pin_history) {
    const auto& [field, marker, side] = key;
    svmp::FE::logRecord(svmp::FE::LogRecord("ApplicationDriver", "rootless island pins")
        .diagnostic("accepted_rootless_island_pins")
        .rootOnly()
        .quoted("field", sim.fe_system->fieldRecord(field).name)
        .value("marker", marker)
        .text("active_side", side == svmp::FE::geometry::CutIntegrationSide::Negative ? "Negative" : "Positive")
        .value("accepted_steps", history.accepted_steps)
        .value("first_step", history.first_step)
        .value("last_step", history.last_step)
        .value("max_islands", history.max_islands)
        .value("max_pinned_dofs", history.max_pinned_dofs)
        .value("max_pinned_physical_volume", history.max_physical_volume));
  }
  // Small-cut aggregation candidates that had no root inside the aggregation
  // guards and received the rootless-island policy (opt-in
  // Small_cut_aggregation_rootless_fallback, D33; canonical totals).  A
  // nonzero candidates_total flags a result that relies on it.
  if (const auto guard_totals = svmp::FE::diagnostics::aggregationGuardRootlessTotals();
      (guard_totals.fallback_enabled ||
       guard_totals.root_path_guard_candidates_total +
               guard_totals.proposal_guard_candidates_total >
           0) &&
      svmp::MeshComm::world().rank() == 0) {
    oopCout() << "[svMultiPhysics::Application] Aggregation guard fallback "
              << svmp::FE::diagnostics::aggregationGuardRootlessSummary() << std::endl;
  }

  if (!rep.success) {
    throw std::runtime_error("[svMultiPhysics::Application] Transient solve failed: " + rep.message +
                             ". Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
  }

  const auto comm = svmp::MeshComm::world();
  if (pvd && comm.rank() == 0) {
    write_pvd_collection(*pvd);
    if (!pvd->entries.empty()) {
      oopCout() << "[svMultiPhysics::Application] Wrote PVD: " << pvd->pvd_path.string() << std::endl;
    }
  }
}

void ApplicationDriver::outputResults(const SimulationComponents& sim, const Parameters& params, int step, double time,
                                      VtkTimeSeriesCollection* pvd,
                                      std::optional<svmp::FE::timestepping::SchemeKind> transient_scheme,
                                      svmp::FE::level_set::LevelSetGeometryService* material_geometry,
                                      bool material_distance_current)
{
  if (!params.general_simulation_parameters.save_results_to_vtk_format.defined() ||
      !params.general_simulation_parameters.save_results_to_vtk_format.value()) {
    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: disabled (<Save_results_to_VTK_format>=false)." << std::endl;
    }
    return;
  }

  if (!sim.primary_mesh || !sim.fe_system || !sim.time_history) {
    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: missing mesh/system/history; skipping." << std::endl;
    }
    return;
  }

  const int save_incr = std::max(1, params.general_simulation_parameters.increment_in_saving_vtk_files.value());
  const int save_ats = std::max(0, params.general_simulation_parameters.start_saving_after_time_step.value());
  bool force_final_time_output = false;
  if (parseBoolEnv("SVMP_VTK_OUTPUT_FINAL_TIME", false) &&
      params.general_simulation_parameters.number_of_time_steps.defined() &&
      params.general_simulation_parameters.time_step_size.defined()) {
    const double final_time =
        static_cast<double>(params.general_simulation_parameters.number_of_time_steps.value()) *
        params.general_simulation_parameters.time_step_size.value();
    const double final_tol =
        100.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(final_time));
    force_final_time_output = time + final_tol >= final_time;
  }
  if (!force_final_time_output && (step < save_ats || (step % save_incr) != 0)) {
    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: skipping step=" << step
                << " (start_after=" << save_ats << " increment=" << save_incr << ")" << std::endl;
    }
    return;
  }

  const auto output_total_start = Clock::now();
  const auto setup_start = Clock::now();
  const auto comm = svmp::MeshComm::world();
  const bool is_root = (comm.rank() == 0);
  const bool mpi_parallel = (comm.size() > 1);

  std::filesystem::path out_dir = ".";
  if (params.general_simulation_parameters.save_results_in_folder.defined() &&
      !params.general_simulation_parameters.save_results_in_folder.value().empty()) {
    out_dir = params.general_simulation_parameters.save_results_in_folder.value();
  }
  std::filesystem::create_directories(out_dir);

  std::string prefix = "result";
  if (params.general_simulation_parameters.name_prefix_of_saved_vtk_files.defined() &&
      !params.general_simulation_parameters.name_prefix_of_saved_vtk_files.value().empty()) {
    prefix = params.general_simulation_parameters.name_prefix_of_saved_vtk_files.value();
  }

  std::ostringstream fname;
  fname << prefix << "_" << std::setw(3) << std::setfill('0') << step << (mpi_parallel ? ".pvtu" : ".vtu");
  const auto out_path = out_dir / fname.str();
  const auto* carried = sim.fe_system->findAttachment<
      svmp::Physics::formulations::navier_stokes::free_surface::PlanarMaterialFlowDomain>();
  std::filesystem::path material_path;
  struct OutputDistanceRestore {
    svmp::Mesh* mesh{};
    svmp::FieldHandle field{};
    std::vector<double> before;
    ~OutputDistanceRestore() {
      if (!mesh) return;
      if (!field.id) {
        mesh->remove_field(mesh->field_handle(svmp::EntityKind::Vertex, field.name));
      } else if (!before.empty()) {
        std::copy(before.begin(), before.end(), mesh->field_data_as<double>(field));
      }
    }
  } distance_restore;
  if (material_geometry && carried) {
    const auto cut = material_geometry->captureMaterialSource(carried->domain_id);
    if (!material_distance_current) {
      auto& background = *sim.primary_mesh;
      const auto& field = sim.fe_system->fieldRecord(carried->level_set).name;
      std::exception_ptr capture_failure;
      try {
        distance_restore.field = background.field_handle(svmp::EntityKind::Vertex, field);
        if (distance_restore.field.id && background.n_vertices() > 0) {
          if (background.field_type(distance_restore.field) != svmp::FieldScalarType::Float64)
            throw std::invalid_argument("A prescribed material seed must use Float64 mesh values");
          const auto* values = background.field_data_as<double>(distance_restore.field);
          const auto count = background.field_components(distance_restore.field) * background.n_vertices();
          distance_restore.before.assign(values, values + count);
        }
        distance_restore.mesh = &background;
      } catch (...) { capture_failure = std::current_exception(); }
      svmp::FE::systems::requireCollectivePhasePreparation(capture_failure,
          svmp::FE::systems::activeMeshCommunicator(*sim.fe_system), "retain material output seed");
      (void)updatePlanarMaterialDistance(sim, *cut, *carried, MaterialDistanceUse::Visualization);
    }
    material_path = out_dir / (out_path.stem().string() + "_material" + out_path.extension().string());
    writePlanarMaterialResults(sim, *cut, *carried, {.format=mpi_parallel ? "pvtu" : "vtu",
        .path=material_path.string(), .kv={{"binary", "true"}, {"streaming", "true"}}});
  }
  if (oopTraceEnabled() && is_root) {
    oopCout() << "[svMultiPhysics::Application] VTK output: begin step=" << step << " time=" << time
              << " file='" << out_path.string() << "'" << std::endl;
  }

  svmp::FE::systems::SystemStateView state;
  state.time = time;
  state.dt = sim.time_history->dt();
  state.dt_prev = sim.time_history->dtPrev();
  state.u = sim.time_history->uSpan();
  state.u_prev = sim.time_history->uPrevSpan();
  state.u_prev2 = sim.time_history->uPrev2Span();
  state.u_vector = &sim.time_history->u();
  state.u_prev_vector = &sim.time_history->uPrev();
  state.u_prev2_vector = &sim.time_history->uPrev2();
  state.u_history = sim.time_history->uHistorySpans();
  state.dt_history = sim.time_history->dtHistory();

  auto& mesh = *sim.primary_mesh;
  const int mesh_dim = mesh.dim();
  const auto& coords = mesh.X_ref();

  const auto ensure_point_field = [&](const std::string& name, std::size_t components) -> svmp::FieldHandle {
    return prepareVtkPointField(mesh, name, components);
  };

  const double setup_seconds = secondsSince(setup_start);

  const auto output_fields = sim.fe_system->unknownFieldIdsInDofMapOrder();
  double primary_field_seconds = 0.0;
  std::vector<std::pair<std::string, double>> field_timings;
  std::vector<std::pair<std::string, bool>> field_fast_paths;
  field_timings.reserve(output_fields.size());
  field_fast_paths.reserve(output_fields.size());
  const auto write_point_field = [&](svmp::FE::FieldId source_field, const std::string& output_name,
                                     const svmp::FE::systems::SystemStateView& coefficients) {
    const auto field_start = Clock::now();
    const auto& rec = sim.fe_system->fieldRecord(source_field);
    const auto ncomp = static_cast<std::size_t>(std::max(1, rec.components));

    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: evaluating field '" << output_name
                << "' components=" << ncomp << std::endl;
    }

    auto h = ensure_point_field(output_name, ncomp);
    auto* data = static_cast<double*>(mesh.field_data(h));
    if (!data && mesh.n_vertices() != 0u) {
      throw std::runtime_error("[svMultiPhysics::Application] Failed to allocate VTK field '" + output_name + "'.");
    }

    const auto nv = static_cast<svmp::FE::GlobalIndex>(mesh.n_vertices());
    const auto values = std::span<double>(data, static_cast<std::size_t>(nv) * ncomp);
    const bool fast = sim.fe_system->evaluateFieldAtVertices(source_field, coefficients, nv, values);

    if (!fast) {
      // Fallback: per-vertex spatial search + basis evaluation
      for (std::size_t v = 0; v < mesh.n_vertices(); ++v) {
        std::array<svmp::FE::Real, 3> p{0.0, 0.0, 0.0};
        for (int d = 0; d < mesh_dim; ++d) {
          p[static_cast<std::size_t>(d)] = static_cast<svmp::FE::Real>(coords[v * static_cast<std::size_t>(mesh_dim) +
                                                                             static_cast<std::size_t>(d)]);
        }

        const auto val = sim.fe_system->evaluateFieldAtPoint(source_field, coefficients, p);
        if (!val) {
          throw std::runtime_error("[svMultiPhysics::Application] Failed to evaluate field '" + output_name +
                                   "' at a mesh vertex for VTK output.");
        }

        for (std::size_t c = 0; c < ncomp; ++c) {
          data[v * ncomp + c] = static_cast<double>((*val)[c]);
        }
      }
    }

    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: field '" << output_name << "' done." << std::endl;
    }
    const double field_seconds = secondsSince(field_start);
    primary_field_seconds += field_seconds;
    field_timings.emplace_back(output_name, field_seconds);
    field_fast_paths.emplace_back(output_name, fast);
    return values;
  };

  for (const auto field_id : output_fields) {
    if (!material_path.empty() && (field_id == carried->velocity || field_id == carried->pressure)) continue;
    const auto& rec = sim.fe_system->fieldRecord(field_id);
    if (rec.scope != svmp::FE::systems::FieldScope::Global) {
      write_point_field(field_id, rec.name, state);
    }
  }

  // Coupled ALE registers velocity as a time derivative of its displacement.
  // The PVD timestamp and displacement are both at the accepted endpoint.
  if (const auto velocity = sim.fe_system->meshMotionField(svmp::FE::systems::MeshMotionFieldRole::Velocity)) {
    const auto& rec = sim.fe_system->fieldRecord(*velocity);
    if (rec.source_kind == svmp::FE::systems::FieldSourceKind::DerivedFromUnknown) {
      const auto source = rec.derived.source_field;
      if (!transient_scheme) {
        const auto components = static_cast<std::size_t>(rec.components);
        const auto h = ensure_point_field(rec.name, components);
        std::fill_n(static_cast<double*>(mesh.field_data(h)), mesh.n_vertices() * components, 0.0);
      } else {
        using svmp::FE::timestepping::SchemeKind;
        const bool backward_euler = *transient_scheme == SchemeKind::BackwardEuler;
        // acceptStep has already shifted u_{n+1} into uPrev and u_n into uPrev2.
        auto& history = *sim.time_history;
        auto& coefficients = backward_euler ? history.uPrev2() : history.uDot();
        coefficients.updateGhosts();
        auto rate_state = state;
        rate_state.u_vector = &coefficients;
        rate_state.u = coefficients.localSpan();
        const auto values = write_point_field(source, rec.name, rate_state);
        if (backward_euler) {
          const auto& displacement = sim.fe_system->fieldRecord(source);
          const auto h = mesh.field_handle(svmp::EntityKind::Vertex, displacement.name);
          const auto* current = static_cast<const double*>(mesh.field_data(h));
          for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = (current[i] - values[i]) / history.dtPrev();
          }
        }
      }
    }
  }

  const auto derived = sim.fe_system->derivedResults();
  double derived_seconds = 0.0;
  std::vector<std::pair<std::string, double>> derived_timings;
  derived_timings.reserve(derived.size());
  if (!derived.empty()) {
    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: evaluating "
                << derived.size() << " derived result field(s)." << std::endl;
      for (const auto& def : derived) {
        oopCout() << "[svMultiPhysics::Application] VTK output: derived field '" << def.name
                  << "' scope=" << svmp::FE::post::toString(def.scope)
                  << " policy=" << svmp::FE::post::toString(def.policy)
                  << " components=" << svmp::FE::post::componentCount(def.shape)
                  << std::endl;
      }
    }
    svmp::FE::post::DerivedResultEvaluator derived_evaluator(*sim.fe_system, state);
    for (const auto& def : derived) {
      const auto derived_start = Clock::now();
      derived_evaluator.evaluateToMeshField(mesh.local_mesh(), def);
      const double field_seconds = secondsSince(derived_start);
      derived_seconds += field_seconds;
      derived_timings.emplace_back(def.name, field_seconds);
    }
    if (oopTraceEnabled()) {
      oopCout() << "[svMultiPhysics::Application] VTK output: derived result fields done." << std::endl;
    }
  }

  const auto active_output_requests = activeCutVolumeRequests(params);
  if (const auto* cut_context = sim.fe_system->cutIntegrationContext()) {
    cut_context->assertAllLevelSetGeometrySnapshotsCurrent(
        sim.fe_system->meshAccess());
  }
  if (!active_output_requests.empty() && is_root) {
    oopCout()
        << "[svMultiPhysics::Application] VTK output: ActiveFluid is a vertex-sign visualization indicator; "
        << "WetVolumeFraction is the generated cut-volume active-domain diagnostic."
        << std::endl;
  }
  const auto wet_fraction_fields = writeWetVolumeFractionOutput(
      mesh,
      active_output_requests,
      sim.fe_system->cutIntegrationContext());
  if (wet_fraction_fields > 0u && is_root) {
    oopCout() << "[svMultiPhysics::Application] VTK output: wrote "
              << wet_fraction_fields
              << " wet volume diagnostic cell field(s) from generated cut metadata."
              << std::endl;
  } else if (!active_output_requests.empty() && is_root) {
    oopCout()
        << "[svMultiPhysics::Application] WARNING VTK output did not write "
        << "WetVolumeFraction from generated cut metadata"
        << " step=" << step
        << " time=" << time
        << " requests=" << active_output_requests.size()
        << " has_cut_context="
        << (sim.fe_system->cutIntegrationContext() != nullptr ? "true" : "false")
        << " diagnostic=missing_wet_volume_fraction_output"
        << std::endl;
  }
  logActiveFluidWetFractionDisagreementWarnings(
      mesh,
      active_output_requests,
      sim.fe_system->cutIntegrationContext(),
      step,
      time);
  const auto active_fluid_report = writeActiveFluidVisualizationOutput(
      mesh,
      active_output_requests);
  if (!active_output_requests.empty() &&
      active_fluid_report.total_vertices > 0u &&
      active_fluid_report.active_vertices == 0u &&
      is_root) {
    oopCout()
        << "[svMultiPhysics::Application] WARNING ActiveFluid output indicator has "
        << "zero active vertices"
        << " step=" << step
        << " time=" << time
        << " total_vertices=" << active_fluid_report.total_vertices
        << " dry_vertices=" << active_fluid_report.dry_vertices
        << " diagnostic=active_fluid_vertex_indicator_empty"
        << std::endl;
  }

  svmp::MeshIOOptions io{};
  io.format = mpi_parallel ? "pvtu" : "vtu";
  io.path = out_path.string();
  io.kv["binary"] = "true";
  io.kv["streaming"] = "true";
  const auto save_start = Clock::now();
  mesh.save_parallel(io);
  const double save_seconds = secondsSince(save_start);

  const auto pvd_start = Clock::now();
  if (is_root) {
    oopCout() << "[svMultiPhysics::Application] Wrote VTK: " << out_path.string() << std::endl;
    if (pvd && !pvd->pvd_path.empty()) {
      std::error_code ec;
      auto rel = std::filesystem::relative(out_path, pvd->pvd_path.parent_path(), ec);
      if (ec) {
        rel = out_path.filename();
      }
      const std::string rel_file = rel.generic_string();
      const auto material_file = (rel.parent_path() / material_path.filename()).generic_string();
      if (pvd->entries.empty() || pvd->entries.back().file != (material_path.empty() ? rel_file : material_file)) {
        pvd->entries.push_back(VtkTimeSeriesCollection::Entry{time, rel_file});
        if (!material_path.empty()) {
          pvd->entries.push_back(VtkTimeSeriesCollection::Entry{time, material_file, 1});
        }
      }
    }
  }
  const double pvd_seconds = secondsSince(pvd_start);

  const double output_total_seconds = secondsSince(output_total_start);
  const double accounted_seconds = setup_seconds + primary_field_seconds + derived_seconds +
                                   save_seconds + pvd_seconds;
  const double other_seconds = std::max(0.0, output_total_seconds - accounted_seconds);

  const auto total_stats = reduceOutputTiming(output_total_seconds, comm);
  const auto setup_stats = reduceOutputTiming(setup_seconds, comm);
  const auto primary_stats = reduceOutputTiming(primary_field_seconds, comm);
  const auto derived_stats = reduceOutputTiming(derived_seconds, comm);
  const auto save_stats = reduceOutputTiming(save_seconds, comm);
  const auto pvd_stats = reduceOutputTiming(pvd_seconds, comm);
  const auto other_stats = reduceOutputTiming(other_seconds, comm);

  std::vector<OutputTimingStats> field_stats;
  field_stats.reserve(field_timings.size());
  for (const auto& [_, seconds] : field_timings) {
    field_stats.push_back(reduceOutputTiming(seconds, comm));
  }

  std::vector<OutputTimingStats> derived_stats_by_field;
  derived_stats_by_field.reserve(derived_timings.size());
  for (const auto& [_, seconds] : derived_timings) {
    derived_stats_by_field.push_back(reduceOutputTiming(seconds, comm));
  }

  if (is_root) {
    std::fprintf(stderr,
                 "\n*** VTK OUTPUT SUB-TIMING step=%d time=%.16e (rank 0) ***\n",
                 step,
                 time);
    printOutputTimingLine("Total", total_stats, mpi_parallel, output_total_seconds);
    printOutputTimingLine("Setup/state", setup_stats, mpi_parallel, output_total_seconds);
    printOutputTimingLine("Primary fields", primary_stats, mpi_parallel, output_total_seconds);
    for (std::size_t i = 0; i < field_timings.size(); ++i) {
      const auto& [name, _] = field_timings[i];
      const auto fast = i < field_fast_paths.size() && field_fast_paths[i].second;
      const std::string label = "field " + name + (fast ? " [direct]" : " [fallback]");
      printOutputTimingLine(label.c_str(), field_stats[i], mpi_parallel, output_total_seconds);
    }
    printOutputTimingLine("Derived fields", derived_stats, mpi_parallel, output_total_seconds);
    for (std::size_t i = 0; i < derived_timings.size(); ++i) {
      const auto& [name, _] = derived_timings[i];
      const std::string label = "derived " + name;
      printOutputTimingLine(label.c_str(), derived_stats_by_field[i], mpi_parallel, output_total_seconds);
    }
    printOutputTimingLine("Mesh save_parallel", save_stats, mpi_parallel, output_total_seconds);
    printOutputTimingLine("PVD bookkeeping", pvd_stats, mpi_parallel, output_total_seconds);
    printOutputTimingLine("Other", other_stats, mpi_parallel, output_total_seconds);
    std::fprintf(stderr, "*******************************************************\n");
  }

  if (oopTraceEnabled() && is_root) {
    oopCout() << "[svMultiPhysics::Application] VTK output: done step=" << step << " time=" << time << std::endl;
  }
}

} // namespace core
} // namespace application
