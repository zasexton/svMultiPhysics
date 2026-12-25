#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "Application/Core/MeshCollection.h"
#include "Application/Core/ResolvedMovingDomainConfiguration.h"
#include "Mesh/Mesh.h"

class Parameters;

namespace svmp {
namespace FE {
namespace systems {
class FESystem;
} // namespace systems

namespace interfaces {
class LevelSetGeometrySnapshotCache;
class LevelSetGeometrySnapshotReuseCache;
} // namespace interfaces

namespace backends {
class BackendFactory;
class LinearSolver;
struct BlockLayout;
struct SolverOptions;
enum class BackendKind : std::uint8_t;
enum class SolverMethod : std::uint8_t;
} // namespace backends

namespace timestepping {
class TimeHistory;
} // namespace timestepping
} // namespace FE

namespace Physics {
class PhysicsModule;
} // namespace Physics
} // namespace svmp

namespace application {
namespace core {

struct SimulationComponents {
  MeshCollection mesh_collection{};
  std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{};
  std::shared_ptr<svmp::Mesh> primary_mesh{};
  std::string primary_mesh_name{};

  std::unique_ptr<svmp::FE::systems::FESystem> fe_system{};
  std::unique_ptr<svmp::FE::interfaces::LevelSetGeometrySnapshotCache>
      level_set_geometry_snapshot_cache{};
  // Previous snapshot build of each generated domain, for reusing its
  // full-cell records in the next rebuild (keyed by domain id).
  std::map<std::string,
           std::unique_ptr<
               svmp::FE::interfaces::LevelSetGeometrySnapshotReuseCache>>
      level_set_geometry_snapshot_reuse_caches{};
  std::vector<std::unique_ptr<svmp::Physics::PhysicsModule>> physics_modules{};
  std::vector<ResolvedLevelSetEquationHandle>
      resolved_level_set_equations_by_input_index{};

  std::unique_ptr<svmp::FE::backends::BackendFactory> backend{};
  std::unique_ptr<svmp::FE::backends::LinearSolver> linear_solver{};

  std::unique_ptr<svmp::FE::timestepping::TimeHistory> time_history{};

  SimulationComponents();
  SimulationComponents(SimulationComponents&&) noexcept;
  SimulationComponents& operator=(SimulationComponents&&) noexcept;
  ~SimulationComponents();

  SimulationComponents(const SimulationComponents&) = delete;
  SimulationComponents& operator=(const SimulationComponents&) = delete;
};

struct SimulationSolvers {
  std::unique_ptr<svmp::FE::backends::BackendFactory> backend;
  std::unique_ptr<svmp::FE::backends::LinearSolver> linear_solver;
};

/// Build and prime the configured backend against the installed FE numbering.
SimulationSolvers createSimulationSolvers(const Parameters& params, svmp::FE::systems::FESystem& system,
                                          bool report_setup);

namespace detail {

/**
 * Validate cross-equation Physics dependencies before predeclaring fields.
 *
 * Kept as one testable ordering boundary: every Navier--Stokes fitted
 * surface/contact capability is checked before future wet-extension velocity
 * ownership is allowed to mutate the FE system.
 */
void preflightAndPreRegisterPhysicsModuleDependencies(
    const Parameters& params,
    SimulationComponents& components);

/**
 * Enforce the solver envelope and the field contract of a declared
 * material-interface/two-fluid pair, and require @p layout (from
 * systems::deriveBlockLayout) to be its two-block partition.  Systems without
 * either declaration pass.
 */
void requireTwoFluidMaterialInterfaceSolverLayout(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::backends::BackendKind backend_kind,
    svmp::FE::backends::SolverMethod solver_method,
    const svmp::FE::backends::BlockLayout& layout);

/**
 * The backend solver options that the deck's linear-solver blocks select for
 * @p backend_kind: method, tolerances, budgets, preconditioner and right
 * preconditioner, before the block layout is derived from the FE system.
 */
[[nodiscard]] svmp::FE::backends::SolverOptions translateSolverOptions(
    const Parameters& params,
    svmp::FE::backends::BackendKind backend_kind);

} // namespace detail

class SimulationBuilder {
public:
  explicit SimulationBuilder(const Parameters& params);
  SimulationComponents build();

private:
  void loadMeshes();
  void createFESystem();
  void createPhysicsModules();
  void setupSystem();
  void allocateHistory();

  const Parameters& params_;
  SimulationComponents components_{};
};

} // namespace core
} // namespace application
