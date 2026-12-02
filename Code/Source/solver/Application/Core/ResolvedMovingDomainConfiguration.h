#pragma once

#include "Application/Core/LevelSetEquationInputSnapshot.h"
#include "FE/LevelSet/Extension/LevelSetPdeVelocityExtension.h"
#include "FE/LevelSet/LevelSetOptions.h"
#include "FE/LevelSet/LevelSetVolumeConstrainedMinimizer.h"
#include "FE/Systems/FormsInstaller.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace svmp {
class MeshBase;

namespace FE::spaces {
class FunctionSpace;
} // namespace FE::spaces
} // namespace svmp

namespace application::core {

// The options of the static-capillary initialization: the FE minimizer's
// options and the limits of the Navier-Stokes pressure certificates it must
// pass (the acceptance checks of the minimizer's problem).
struct StaticCapillaryEquilibriumOptions
    : svmp::FE::level_set::LevelSetVolumeConstrainedMinimizerOptions {
  svmp::FE::Real pressure_representability_max_residual_norm{1.0e-10};
  svmp::FE::Real pressure_representability_max_relative_distance{1.0e-8};
  svmp::FE::Real physical_equilibrium_max_residual_norm{1.0e-10};
  svmp::FE::Real constant_pressure_kkt_max_residual_norm{1.0e-10};
  svmp::FE::Real constant_pressure_kkt_max_relative_distance{1.0e-8};
};

// How the transport sees the PDE extension of its advection velocity:
// written into a prescribed advection field (lagged by one outer pass), or
// installed as frozen rows of an algebraic extension unknown, so that Newton
// sees dR_phi/du.
enum class LevelSetVelocityExtensionCoupling : std::uint8_t {
  Monolithic,
  Prescribed,
};

// The application supplies the field name used by existing level-set decks.
inline svmp::FE::level_set::LevelSetTransportOptions defaultLevelSetTransportOptions()
{
  svmp::FE::level_set::LevelSetTransportOptions options;
  options.conservative_phase.phase_indicator.field_name = "liquid_indicator";
  return options;
}

// The keys of a level-set equation as one value, as levelSetEquationSchema()
// (Application/Translators/LevelSetConfigurationParsing.h) resolves them
// (decision D47, step P3): the transport options and the keys that select a
// transport value without being one.
struct LevelSetEquationKeys {
  svmp::FE::level_set::LevelSetTransportOptions transport{defaultLevelSetTransportOptions()};
  // Coupled: the transport joins the monolithic operator ("equations").
  bool coupled{false};
  // The interface of the maintained field and of the extension; a C++
  // option, not a key of the equation (decision 18A of 2026-10-31).
  double level_set_isovalue{0.0};
  // The PDE extension of the advection velocity into the dry region: its
  // method, its coupling, the physical velocity it extends (empty: not
  // given) and the wall faces of its impermeability rows (empty: the walls
  // with a strong zero velocity; the list is a C++ option, decision 18A).
  std::optional<svmp::FE::level_set::PdeVelocityExtensionOperator>
      advection_velocity_extension_method{};
  std::optional<LevelSetVelocityExtensionCoupling>
      advection_velocity_extension_coupling{};
  std::string source_velocity_field_name{};
  std::string wet_extension_wall_faces{};
  // The static-capillary initialization of the field (a Navier-Stokes
  // free-surface option read from the level-set equation).  The step and
  // line-search controls of the minimizer are C++ options (decision 18A);
  // the input states the switch, the tolerances, the certificate limits and
  // the iteration and limited-memory controls.
  bool static_capillary_equilibrium_enabled{false};
  StaticCapillaryEquilibriumOptions static_capillary_equilibrium{};
};

struct ResolvedLevelSetEquationConfiguration {
  std::shared_ptr<svmp::MeshBase> source_mesh{};
  std::string source_mesh_name{};
  std::shared_ptr<const svmp::FE::spaces::FunctionSpace> level_set_space{};
  svmp::FE::level_set::LevelSetTransportOptions options{defaultLevelSetTransportOptions()};
  svmp::FE::systems::FormInstallOptions install_options{};
  // The keys of the equation element alone, before its domain elements and
  // the extension: what the maintenance of the field reads.
  LevelSetEquationKeys equation_keys{};
  // The "resolved" section of the transport's effective-configuration
  // artifact: every key of the schema with its value and source.
  std::string resolved_input_json{};
  LevelSetEquationInputHandle input_snapshot{};
  // The carried boundary supplies this background field after the initial seed.
  bool carried_material_interface{false};
};

using ResolvedLevelSetEquationHandle =
    std::shared_ptr<const ResolvedLevelSetEquationConfiguration>;

} // namespace application::core
