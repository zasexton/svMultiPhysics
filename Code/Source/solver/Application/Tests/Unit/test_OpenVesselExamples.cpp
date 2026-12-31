#include "Application/Core/LevelSetMaintenanceConfiguration.h"
#include "FE/Interfaces/PlanarMaterialCut.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include <gtest/gtest.h>

#include "Application/Core/LevelSetCutConfiguration.h"
#include "Application/Core/LevelSetEquationInputSnapshot.h"
#include "Application/Core/ApplicationDriver.h"
#include "Application/Core/PlanarMaterialRestart.h"
#include "Application/Core/PlanarMaterialResults.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "Application/Core/SimulationBuilder.h"
#include "Application/Translators/EquationTranslator.h"
#include "Application/Translators/LevelSetEquationTranslator.h"
#include "Application/Translators/MeshTranslator.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Interfaces/LevelSetInterfaceDomain.h"
#include "FE/Spaces/SpaceFactory.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialComponentBalance.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "FE/TimeStepping/TimeHistoryCheckpoint.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"
#include "Parameters.h"
#include "Physics/Options/FreeSurfaceProfiles.h"
#include "tinyxml2.h"

#if FE_HAS_MPI || defined(MESH_HAS_MPI)
#include <mpi.h>
#include <cstdlib>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <bit>
#include <cmath>
#include <cstdio>
#include "FE/Auxiliary/AuxiliaryStateManager.h"
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "../Support/TwoFluidConstantStateDeck.h"


namespace {
// Every small-cut aggregation prolongation report requested in this test
// binary is also built at its closure and compared bit for bit with the
// report built on request.
[[maybe_unused]] const bool small_cut_aggregation_lazy_report_verification =
    [] {
        svmp::FE::constraints::
            setSmallCutAggregationLazyReportVerificationForTesting(true);
        return true;
    }();
} // namespace


namespace {

namespace fs = std::filesystem;

#if FE_HAS_MPI || defined(MESH_HAS_MPI)
void finalize_mpi_if_needed()
{
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (!finalized) {
    MPI_Finalize();
  }
}
#endif

void ensure_mpi_initialized_for_open_vessel_builder()
{
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    int argc = 0;
    char** argv = nullptr;
    MPI_Init(&argc, &argv);
    std::atexit(finalize_mpi_if_needed);
  }
#endif
}

class ScopedCurrentPath {
public:
  explicit ScopedCurrentPath(const fs::path& path)
      : previous_(fs::current_path())
  {
    fs::current_path(path);
  }

  ~ScopedCurrentPath()
  {
    fs::current_path(previous_);
  }

  ScopedCurrentPath(const ScopedCurrentPath&) = delete;
  ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;

private:
  fs::path previous_;
};

std::string trimCopy(std::string value)
{
  const auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
  value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
  value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
  return value;
}

fs::path repositoryRoot()
{
  fs::path path = fs::current_path();
  for (int depth = 0; depth < 12; ++depth) {
    if (fs::exists(path / "tests/cases/fluid/open_vessel_free_surface")) {
      return path;
    }
    if (!path.has_parent_path() || path == path.parent_path()) {
      break;
    }
    path = path.parent_path();
  }
  throw std::runtime_error("could not locate repository root from current path");
}

fs::path openVesselCaseDir(std::string_view case_name)
{
  return repositoryRoot() / "tests/cases/fluid/open_vessel_free_surface" /
         std::string(case_name);
}

std::shared_ptr<svmp::Mesh> makeTranslatorQuadMesh(
    bool register_free_surface_label = true)
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      1.0, 1.0,
      0.0, 1.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
  const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Quad;
  shape.num_corners = 4;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape});
  base->finalize();
  const auto phi_handle = svmp::MeshFields::attach_field(
      *base,
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto* phi = svmp::MeshFields::field_data_as<svmp::real_t>(*base, phi_handle);
  phi[0] = -1.0;
  phi[1] = -1.0;
  phi[2] = 1.0;
  phi[3] = 1.0;
  base->register_label("wall_left", 1);
  base->register_label("wall_right", 2);
  base->register_label("wall_bottom", 3);
  base->register_label(
      register_free_surface_label ? "free_surface" : "wall_top", 4);

  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeTranslatorTriangleMesh(
    svmp::MeshComm comm = svmp::MeshComm::world())
{
  auto base = std::make_shared<svmp::MeshBase>();
  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      0.0, 1.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 3};
  const std::vector<svmp::index_t> cell2vertex = {0, 1, 2};
  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Triangle;
  shape.num_corners = 3;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape});
  base->finalize();
  return svmp::create_mesh(std::move(base), comm);
}

void loadXml(const fs::path& path, tinyxml2::XMLDocument& doc)
{
  const auto status = doc.LoadFile(path.string().c_str());
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error("failed to load " + path.string() + ": " + doc.ErrorStr());
  }
}

const tinyxml2::XMLElement& child(const tinyxml2::XMLElement& parent,
                                  const char* name)
{
  const auto* element = parent.FirstChildElement(name);
  if (element == nullptr) {
    throw std::runtime_error(std::string("missing child element ") + name);
  }
  return *element;
}

const tinyxml2::XMLElement& childWithAttribute(const tinyxml2::XMLElement& parent,
                                               const char* child_name,
                                               const char* attribute_name,
                                               std::string_view attribute_value)
{
  for (const auto* element = parent.FirstChildElement(child_name);
       element != nullptr;
       element = element->NextSiblingElement(child_name)) {
    const char* value = element->Attribute(attribute_name);
    if (value != nullptr && attribute_value == value) {
      return *element;
    }
  }
  throw std::runtime_error(
      std::string("missing ") + child_name + " with " + attribute_name + "='" +
      std::string(attribute_value) + "'");
}

bool hasChildWithAttribute(const tinyxml2::XMLElement& parent,
                           const char* child_name,
                           const char* attribute_name,
                           std::string_view attribute_value)
{
  for (const auto* element = parent.FirstChildElement(child_name);
       element != nullptr;
       element = element->NextSiblingElement(child_name)) {
    const char* value = element->Attribute(attribute_name);
    if (value != nullptr && attribute_value == value) {
      return true;
    }
  }
  return false;
}

tinyxml2::XMLElement& mutableChildWithAttribute(tinyxml2::XMLElement& parent,
                                                const char* child_name,
                                                const char* attribute_name,
                                                std::string_view attribute_value)
{
  for (auto* element = parent.FirstChildElement(child_name);
       element != nullptr;
       element = element->NextSiblingElement(child_name)) {
    const char* value = element->Attribute(attribute_name);
    if (value != nullptr && attribute_value == value) {
      return *element;
    }
  }
  throw std::runtime_error(
      std::string("missing ") + child_name + " with " + attribute_name + "='" +
      std::string(attribute_value) + "'");
}

std::unique_ptr<EquationParameters> equationParametersFromElement(
    tinyxml2::XMLElement& element)
{
  const char* type = nullptr;
  element.QueryStringAttribute("type", &type);
  if (type == nullptr) {
    throw std::runtime_error("missing Add_equation type");
  }

  auto params = std::make_unique<EquationParameters>();
  params->type.set(std::string(type));
  params->set_values(&element);
  return params;
}

std::unique_ptr<Parameters> profileEquations(tinyxml2::XMLElement& root)
{
  auto params = std::make_unique<Parameters>();
  for (auto* equation = root.FirstChildElement("Add_equation"); equation != nullptr;
       equation = equation->NextSiblingElement("Add_equation")) {
    params->equation_parameters.push_back(
        equationParametersFromElement(*equation).release());
  }
  application::translators::EquationTranslator::applyFreeSurfaceProfiles(*params);
  return params;
}

EquationParameters& profileEquation(Parameters& params, std::string_view type)
{
  for (auto* equation : params.equation_parameters) {
    if (equation != nullptr && equation->type.value() == type) {
      return *equation;
    }
  }
  throw std::runtime_error("missing equation " + std::string(type));
}

std::unique_ptr<EquationParameters> equationParametersFromText(
    const char* xml)
{
  tinyxml2::XMLDocument document;
  if (document.Parse(xml) != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error(
        std::string("failed to parse equation fixture: ") +
        document.ErrorStr());
  }
  auto* equation = document.FirstChildElement("Add_equation");
  if (equation == nullptr) {
    throw std::runtime_error("equation fixture has no Add_equation root");
  }
  return equationParametersFromElement(*equation);
}

std::unique_ptr<EquationParameters> materialInterfaceLevelSetEquation()
{
  return equationParametersFromText(R"xml(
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
  <Conservative_phase_momentum_relative_tolerance>1e-10</Conservative_phase_momentum_relative_tolerance>
  <Enable_interface_kinematic>true</Enable_interface_kinematic>
  <Interface_kinematic_marker>71</Interface_kinematic_marker>
</Add_equation>
)xml");
}

std::unique_ptr<EquationParameters> incompressibleTwoFluidEquation()
{
  return equationParametersFromText(R"xml(
<Add_equation type="fluid">
  <Coupled>true</Coupled>
  <Free_surface_physical_model>IncompressibleTwoFluid</Free_surface_physical_model>
  <Level_set_field_name>level_set</Level_set_field_name>
  <Generated_interface_domain_id>material_interface</Generated_interface_domain_id>
  <Material_interface_marker>71</Material_interface_marker>
  <Negative_phase_density>1000.0</Negative_phase_density>
  <Negative_phase_dynamic_viscosity>0.01</Negative_phase_dynamic_viscosity>
  <Positive_phase_density>1.0</Positive_phase_density>
  <Positive_phase_dynamic_viscosity>0.001</Positive_phase_dynamic_viscosity>
  <Two_fluid_surface_tension>0.072</Two_fluid_surface_tension>
  <Two_fluid_interface_nitsche_gamma>24.0</Two_fluid_interface_nitsche_gamma>
  <LS type="NS">
    <Linear_algebra type="fsils">
      <Preconditioner>none</Preconditioner>
    </Linear_algebra>
  </LS>
</Add_equation>
)xml");
}

void appendTwoFluidMaterialInterfaceEquations(
    Parameters& parameters,
    bool level_set_first)
{
  auto level_set = materialInterfaceLevelSetEquation();
  auto fluid = incompressibleTwoFluidEquation();
  if (level_set_first) {
    parameters.equation_parameters.push_back(level_set.release());
    parameters.equation_parameters.push_back(fluid.release());
  } else {
    parameters.equation_parameters.push_back(fluid.release());
    parameters.equation_parameters.push_back(level_set.release());
  }
}

std::string text(const tinyxml2::XMLElement& parent, const char* name)
{
  const auto& element = child(parent, name);
  return trimCopy(element.GetText() == nullptr ? std::string{} : element.GetText());
}

void expectText(const tinyxml2::XMLElement& parent,
                const char* name,
                std::string_view expected)
{
  EXPECT_EQ(text(parent, name), expected) << name;
}

using svmp::Physics::options::FreeSurfaceProfileElement;

// The text of a key of a deck element, or the value the deck's method
// profile states when the element leaves the key to the profile (decision
// D47, P4).
std::string resolvedText(const tinyxml2::XMLElement& parent,
                         const char* name,
                         std::string_view profile,
                         FreeSurfaceProfileElement element)
{
  if (parent.FirstChildElement(name) != nullptr) {
    return text(parent, name);
  }
  for (const auto& value :
       svmp::Physics::options::freeSurfaceProfile(profile).values) {
    if (value.element == element && value.key == name) {
      return value.value;
    }
  }
  return {};
}

void expectResolvedText(const tinyxml2::XMLElement& parent,
                        const char* name,
                        std::string_view expected,
                        std::string_view profile,
                        FreeSurfaceProfileElement element)
{
  EXPECT_EQ(resolvedText(parent, name, profile, element), expected) << name;
}

// The equations of a deck with the values of the method profile its
// free-surface boundary names stated as parameters, as the driver does after
// reading the input (decision D47, P4).
std::unique_ptr<Parameters> profileEquations(tinyxml2::XMLElement& root);

void expectReviewedP1LevelSetTransportControls(
    const tinyxml2::XMLElement& level_set,
    std::string_view profile)
{
  constexpr auto element = FreeSurfaceProfileElement::LevelSetEquation;
  expectResolvedText(level_set, "Enable_SUPG", "true", profile, element);
  expectResolvedText(level_set, "SUPG_tau_scale", "0.5", profile, element);
  expectResolvedText(level_set, "SUPG_transient_scale", "2.0", profile, element);
  // Level-set discontinuity capturing (decision D47) and the
  // bound-preserving limiter (decision D51) were retired; the decks state
  // none of their keys.
  for (const char* name :
       {"Enable_discontinuity_capturing",
        "Discontinuity_capturing_scale",
        "Discontinuity_capturing_gradient_epsilon",
        "Discontinuity_capturing_max_courant",
        "Enable_bound_preserving_limiter",
        "Bound_preserving_bound_tolerance",
        "Bound_preserving_sign_tolerance",
        "Bound_preserving_maximum_courant",
        "Bound_preserving_enforce_courant_limit",
        "Bound_preserving_enforce_impermeable_boundaries",
        "Bound_preserving_impermeable_normal_velocity_tolerance"}) {
    EXPECT_EQ(level_set.FirstChildElement(name), nullptr) << name;
  }
}

void setOrAppendText(tinyxml2::XMLDocument& doc,
                     tinyxml2::XMLElement& parent,
                     const char* name,
                     const char* value)
{
  auto* element = parent.FirstChildElement(name);
  if (element == nullptr) {
    element = doc.NewElement(name);
    parent.InsertEndChild(element);
  }
  element->SetText(value);
}

fs::path writeBuilderRegressionXml(const fs::path& case_dir)
{
  tinyxml2::XMLDocument doc;
  loadXml(case_dir / "solver.xml", doc);
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  if (root == nullptr) {
    throw std::runtime_error("solver.xml has no svMultiPhysicsFile root");
  }
  auto& fluid =
      mutableChildWithAttribute(*root, "Add_equation", "type", "fluid");
  auto& level_set =
      mutableChildWithAttribute(*root, "Add_equation", "type", "level_set");
  auto* level_set_solver = level_set.FirstChildElement("LS");
  auto* fluid_solver = fluid.FirstChildElement("LS");
  if (level_set_solver == nullptr || fluid_solver == nullptr) {
    throw std::runtime_error("builder regression requires both LS blocks");
  }
  setOrAppendText(doc, *level_set_solver, "Tolerance", "1.0e-6");
  setOrAppendText(doc, *level_set_solver, "Absolute_tolerance", "1.0e-10");
  setOrAppendText(doc, *fluid_solver, "Tolerance", "1.0e-4");
  setOrAppendText(doc, *fluid_solver, "Absolute_tolerance", "1.0e-4");
  setOrAppendText(doc, fluid, "Enable_level_set_cut_domain", "true");
  setOrAppendText(doc, fluid, "Level_set_field_name", "phi");
  setOrAppendText(doc, fluid, "Generated_interface_domain_id",
                  "open_vessel_surface");
  setOrAppendText(doc, fluid, "Interface_marker", "101");
  setOrAppendText(doc, fluid, "Active_domain", "LevelSetNegative");

  const auto xml_path = fs::temp_directory_path() /
                        "svmp_open_vessel_unfitted_builder_cut_domain.xml";
  const auto status = doc.SaveFile(xml_path.string().c_str());
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error("failed to write " + xml_path.string() + ": " +
                             doc.ErrorStr());
  }
  return xml_path;
}

struct DriverSetupRegressionVariant {
  std::string_view name{};
  int number_of_time_steps{0};
  std::string_view transient_scheme{"BackwardEuler"};
  bool continue_previous_simulation{false};
  bool zero_newton_iterations{false};
  bool missing_fitted_inflow_face{false};
  bool invalid_static_capillary_tolerance{false};
};

struct DriverSetupRegressionPaths {
  fs::path xml{};
  fs::path results{};
};

DriverSetupRegressionPaths writeDriverSetupRegressionXml(
    const fs::path& case_dir,
    const DriverSetupRegressionVariant& variant)
{
  tinyxml2::XMLDocument doc;
  loadXml(case_dir / "solver.xml", doc);
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  if (root == nullptr) {
    throw std::runtime_error("solver.xml has no svMultiPhysicsFile root");
  }
  auto* general = root->FirstChildElement("GeneralSimulationParameters");
  if (general == nullptr) {
    throw std::runtime_error(
        "builder regression requires GeneralSimulationParameters");
  }
  auto& fluid =
      mutableChildWithAttribute(*root, "Add_equation", "type", "fluid");
  auto& level_set =
      mutableChildWithAttribute(*root, "Add_equation", "type", "level_set");
  auto* level_set_solver = level_set.FirstChildElement("LS");
  auto* fluid_solver = fluid.FirstChildElement("LS");
  if (level_set_solver == nullptr || fluid_solver == nullptr) {
    throw std::runtime_error("builder regression requires both LS blocks");
  }

  const auto nonce = std::chrono::steady_clock::now()
                         .time_since_epoch()
                         .count();
  const auto stem = std::string{"svmp_driver_setup_"} +
                    std::string(variant.name) + "_" +
                    std::to_string(nonce);
  DriverSetupRegressionPaths paths;
  paths.xml = fs::temp_directory_path() / (stem + ".xml");
  paths.results = fs::temp_directory_path() / (stem + "_results");

  const auto steps = std::to_string(variant.number_of_time_steps);
  setOrAppendText(doc, *general, "Number_of_time_steps", steps.c_str());
  setOrAppendText(doc, *general, "Time_step_size", "0.0025");
  setOrAppendText(
      doc,
      *general,
      "Continue_previous_simulation",
      variant.continue_previous_simulation ? "true" : "false");
  setOrAppendText(
      doc,
      *general,
      "Transient_time_integration_scheme",
      std::string(variant.transient_scheme).c_str());
  if (variant.zero_newton_iterations) {
    setOrAppendText(doc, *general, "Newton_max_iterations", "0");
  }
  setOrAppendText(doc, *general, "Save_results_to_VTK_format", "false");
  setOrAppendText(doc, *general, "Combine_time_series", "false");
  setOrAppendText(
      doc,
      *general,
      "Save_results_in_folder",
      paths.results.string().c_str());

  setOrAppendText(doc, *level_set_solver, "Tolerance", "1.0e-6");
  setOrAppendText(
      doc, *level_set_solver, "Absolute_tolerance", "1.0e-10");
  setOrAppendText(doc, *fluid_solver, "Tolerance", "1.0e-4");
  setOrAppendText(doc, *fluid_solver, "Absolute_tolerance", "1.0e-4");
  setOrAppendText(doc, fluid, "Enable_level_set_cut_domain", "true");
  setOrAppendText(doc, fluid, "Level_set_field_name", "phi");
  setOrAppendText(
      doc,
      fluid,
      "Generated_interface_domain_id",
      "open_vessel_surface");
  setOrAppendText(doc, fluid, "Interface_marker", "101");
  setOrAppendText(doc, fluid, "Active_domain", "LevelSetNegative");
  // An unparsable static-capillary value: the installation resolves it
  // with the other level-set keys and fails before the setup.
  if (variant.invalid_static_capillary_tolerance) {
    setOrAppendText(
        doc,
        level_set,
        "Static_capillary_volume_tolerance",
        "invalid");
  }

  if (variant.missing_fitted_inflow_face) {
    auto* boundary = doc.NewElement("Add_BC");
    boundary->SetAttribute("name", "missing_fitted_inflow");
    auto* type = doc.NewElement("Type");
    type->SetText("LevelSetInflow");
    boundary->InsertEndChild(type);
    auto* value = doc.NewElement("Value");
    value->SetText("0.0");
    boundary->InsertEndChild(value);
    level_set.InsertEndChild(boundary);
  }

  const auto status = doc.SaveFile(paths.xml.string().c_str());
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error(
        "failed to write " + paths.xml.string() + ": " + doc.ErrorStr());
  }
  return paths;
}

class ScopedDriverSetupEnvironment {
public:
  ScopedDriverSetupEnvironment()
  {
    static constexpr std::array<const char*, 17> keys{{
        "SVMP_JACOBIAN_REBUILD_PERIOD",
        "SVMP_NEWTON_ACCEPT_INEXACT_LINEAR",
        "SVMP_NEWTON_LINE_SEARCH",
        "SVMP_NEWTON_LINE_SEARCH_ALPHA_MIN",
        "SVMP_NEWTON_LINE_SEARCH_C1",
        "SVMP_NEWTON_LINE_SEARCH_FAIL_ON_NO_REDUCTION",
        "SVMP_NEWTON_LINE_SEARCH_MAX_ITERATIONS",
        "SVMP_NEWTON_LINE_SEARCH_SHRINK",
        "SVMP_NEWTON_PTC",
        "SVMP_NEWTON_PTC_ACTIVATE_ON_LINEAR_FAILURE",
        "SVMP_NEWTON_PTC_GAMMA_DROP_TOLERANCE",
        "SVMP_NEWTON_PTC_GAMMA_GROWTH",
        "SVMP_NEWTON_PTC_GAMMA_INITIAL",
        "SVMP_NEWTON_PTC_GAMMA_MAX",
        "SVMP_NEWTON_PTC_MAX_LINEAR_RETRIES",
        "SVMP_NEWTON_PTC_UPDATE_FROM_RESIDUAL_RATIO",
        "SVMP_TIMELOOP_LAST_STEP_ABSORB_FRACTION",
    }};
    original_.reserve(keys.size());
    for (const char* key : keys) {
      const char* value = std::getenv(key);
      original_.emplace_back(
          key,
          value == nullptr ? std::optional<std::string>{}
                           : std::optional<std::string>{value});
      ::unsetenv(key);
    }
  }

  ~ScopedDriverSetupEnvironment()
  {
    for (const auto& [key, value] : original_) {
      if (value.has_value()) {
        ::setenv(key.c_str(), value->c_str(), 1);
      } else {
        ::unsetenv(key.c_str());
      }
    }
  }

private:
  std::vector<std::pair<std::string, std::optional<std::string>>> original_{};
};

fs::path writeWetExtensionOrderRegressionXml(const fs::path& case_dir,
                                              bool include_fluid_owner,
                                              std::string_view fitted_exclusion =
                                                  {})
{
  tinyxml2::XMLDocument doc;
  loadXml(case_dir / "solver.xml", doc);
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  if (root == nullptr) {
    throw std::runtime_error("solver.xml has no svMultiPhysicsFile root");
  }
  auto& level_set =
      mutableChildWithAttribute(*root, "Add_equation", "type", "level_set");
  auto& fluid =
      mutableChildWithAttribute(*root, "Add_equation", "type", "fluid");
  auto* fluid_solver = fluid.FirstChildElement("LS");
  if (fluid_solver == nullptr) {
    throw std::runtime_error(
        "wet-extension order regression requires a fluid LS block");
  }
  fluid_solver->SetAttribute("type", "ns");

  setOrAppendText(doc, level_set, "Velocity_source", "prescribed_data");
  if (auto* constant = level_set.FirstChildElement("Constant_velocity")) {
    level_set.DeleteChild(constant);
  }
  setOrAppendText(doc,
                  level_set,
                  "Velocity_field_name",
                  "LevelSetAdvectionVelocity");
  setOrAppendText(doc, level_set, "Auto_register_velocity_field", "true");
  setOrAppendText(doc, level_set, "Source_velocity_field_name", "Velocity");
  setOrAppendText(doc,
                  level_set,
                  "Advection_velocity_extension_method",
                  "pde_harmonic");
  setOrAppendText(doc,
                  level_set,
                  "Advection_velocity_extension_coupling",
                  "monolithic");

  if (!fitted_exclusion.empty()) {
    auto& free_surface =
        mutableChildWithAttribute(fluid, "Add_BC", "name", "free_surface");
    setOrAppendText(doc, free_surface, "Implementation", "FittedALE");
    if (fitted_exclusion == "PrescribedAngle" ||
        fitted_exclusion == "DynamicRenE") {
      setOrAppendText(doc,
                      free_surface,
                      "Contact_line_model",
                      std::string(fitted_exclusion).c_str());
      setOrAppendText(
          doc, free_surface, "Contact_angle_degrees", "60.0");
      setOrAppendText(
          doc, free_surface, "Contact_line_wall_face", "wall_left");
      setOrAppendText(
          doc, free_surface, "Contact_line_wall_normal", "1.0 0.0 0.0");
      if (fitted_exclusion == "DynamicRenE") {
        setOrAppendText(
            doc, free_surface, "Contact_line_mobility", "0.5");
        setOrAppendText(doc, free_surface, "Wall_slip_model", "Navier");
        setOrAppendText(doc, free_surface, "Wall_slip_length", "0.2");
      }
    } else {
      throw std::invalid_argument(
          "unknown fitted capability exclusion requested by test");
    }
  }

  if (!include_fluid_owner) {
    root->DeleteChild(&fluid);
  }

  const auto suffix = !fitted_exclusion.empty()
                          ? ("rejected_fitted_" +
                             std::string(fitted_exclusion))
                          : (include_fluid_owner ? "future_fluid"
                                                 : "missing_fluid");
  const auto xml_path =
      fs::temp_directory_path() /
      (std::string{"svmp_wet_extension_equation_order_"} + suffix + ".xml");
  const auto status = doc.SaveFile(xml_path.string().c_str());
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error("failed to write " + xml_path.string() + ": " +
                             doc.ErrorStr());
  }
  return xml_path;
}

fs::path writeUnfittedGuardRegressionXml(
    const fs::path& case_dir,
    std::string_view suffix,
    const std::vector<std::pair<std::string, std::string>>& free_surface_overrides,
    bool append_second_active_free_surface = false)
{
  tinyxml2::XMLDocument doc;
  loadXml(case_dir / "solver.xml", doc);
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  if (root == nullptr) {
    throw std::runtime_error("solver.xml has no svMultiPhysicsFile root");
  }
  auto& fluid =
      mutableChildWithAttribute(*root, "Add_equation", "type", "fluid");
  auto& free_surface =
      mutableChildWithAttribute(fluid, "Add_BC", "name", "free_surface");
  for (const auto& [name, value] : free_surface_overrides) {
    setOrAppendText(doc, free_surface, name.c_str(), value.c_str());
  }

  if (append_second_active_free_surface) {
    auto* clone_node = free_surface.DeepClone(&doc);
    auto* clone = clone_node == nullptr ? nullptr : clone_node->ToElement();
    if (clone == nullptr) {
      throw std::runtime_error("failed to clone free_surface BC");
    }
    clone->SetAttribute("name", "free_surface_duplicate");
    setOrAppendText(doc, *clone, "Generated_interface_domain_id",
                    "duplicate_open_vessel_surface");
    setOrAppendText(doc, *clone, "Interface_marker", "909");
    fluid.InsertEndChild(clone);
  }

  const auto xml_path = fs::temp_directory_path() /
                        ("svmp_open_vessel_unfitted_guard_" +
                         std::string(suffix) + ".xml");
  const auto status = doc.SaveFile(xml_path.string().c_str());
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error("failed to write " + xml_path.string() + ": " +
                             doc.ErrorStr());
  }
  return xml_path;
}

void expectReferencedFileExists(const fs::path& base_dir,
                                const tinyxml2::XMLElement& parent,
                                const char* path_element)
{
  const auto relative = text(parent, path_element);
  ASSERT_FALSE(relative.empty()) << path_element;
  EXPECT_TRUE(fs::exists(base_dir / relative))
      << "missing referenced file " << (base_dir / relative).string();
}

const tinyxml2::XMLElement& expectFace(const fs::path& base_dir,
                                       const tinyxml2::XMLElement& mesh,
                                       std::string_view name)
{
  const auto& face = childWithAttribute(mesh, "Add_face", "name", name);
  expectReferencedFileExists(base_dir, face, "Face_file_path");
  return face;
}

const tinyxml2::XMLElement& expectBoundaryCondition(const tinyxml2::XMLElement& equation,
                                                    std::string_view name,
                                                    std::string_view type)
{
  const auto& bc = childWithAttribute(equation, "Add_BC", "name", name);
  expectText(bc, "Type", type);
  return bc;
}

void expectOutputFields(const tinyxml2::XMLElement& equation,
                        std::string_view output_type,
                        std::vector<std::string_view> fields)
{
  const auto& output = childWithAttribute(equation, "Output", "type", output_type);
  for (const auto field : fields) {
    expectText(output, std::string(field).c_str(), "true");
  }
}

void expectGmresSolver(const tinyxml2::XMLElement& equation)
{
  const auto& solver = childWithAttribute(equation, "LS", "type", "GMRES");
  EXPECT_FALSE(text(solver, "Max_iterations").empty());
  EXPECT_FALSE(text(solver, "Krylov_space_dimension").empty());
  EXPECT_FALSE(text(solver, "Tolerance").empty());
}

// The fluid solver of the SPHERIC decks (decision D64 item 1): FSILS GMRES,
// which runs on any number of ranks, with the settings of the other FSILS
// free-surface decks.
void expectFreeSurfaceFsilsGmresSolver(const tinyxml2::XMLElement& equation)
{
  const auto& solver = childWithAttribute(equation, "LS", "type", "GMRES");
  const auto& linear_algebra =
      childWithAttribute(solver, "Linear_algebra", "type", "fsils");
  expectText(linear_algebra, "Preconditioner", "rcs");
  expectText(solver, "Max_iterations", "100");
  expectText(solver, "Krylov_space_dimension", "50");
  expectText(solver, "Tolerance", "1.0e-8");
  expectText(solver, "Absolute_tolerance", "1.0e-10");
}

bool fileContains(const fs::path& path, std::string_view needle)
{
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("failed to open " + path.string());
  }
  const std::string contents((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
  return contents.find(needle) != std::string::npos;
}

bool startsWith(std::string_view value, std::string_view prefix)
{
  return value.size() >= prefix.size() &&
         value.substr(0, prefix.size()) == prefix;
}

} // namespace

TEST(EquationParameters,
     ParsesConservativePhaseOperationalControlsThroughAliases)
{
  struct Fixture {
    const char* naming;
    const char* xml;
    std::map<std::string, std::string> expected;
  };
  const std::array fixtures{
      Fixture{
          "underscore",
          R"xml(
<Add_equation type="level_set">
  <Conservative_phase_write_flux_artifacts>true</Conservative_phase_write_flux_artifacts>
  <Conservative_phase_flux_artifact_cadence_steps>3</Conservative_phase_flux_artifact_cadence_steps>
</Add_equation>
)xml",
          {{"Conservative_phase_write_flux_artifacts", "true"},
           {"Conservative_phase_flux_artifact_cadence_steps", "3"}}},
  };

  for (const auto& fixture : fixtures) {
    SCOPED_TRACE(fixture.naming);
    std::unique_ptr<EquationParameters> parameters;
    ASSERT_NO_THROW(parameters = equationParametersFromText(fixture.xml));
    ASSERT_NE(parameters, nullptr);
    const auto parsed = parameters->get_parameter_list();
    for (const auto& [name, value] : fixture.expected) {
      const auto entry = parsed.find(name);
      ASSERT_NE(entry, parsed.end()) << name;
      EXPECT_EQ(entry->second, value) << name;
    }
  }

  // The component activity tolerance, the satellite classification and the
  // fixed-flux regions are C++ options of the phase transport (decision 18A
  // of 2026-10-31): the XML reader rejects them.
  for (const std::string key :
       {"Conservative_phase_component_activity_tolerance",
        "Conservative_phase_classify_nonprimary_components_as_satellites",
        "Conservative_phase_fixed_flux_regions"}) {
    SCOPED_TRACE(key);
    const auto xml = "<Add_equation type=\"level_set\"><" + key + ">1</" + key +
                     "></Add_equation>";
    EXPECT_THROW((void)equationParametersFromText(xml.c_str()), std::runtime_error);
  }

  // The compact (CamelCase) spellings were removed (decision D47): the XML
  // reader rejects them.
  EXPECT_THROW((void)equationParametersFromText(R"xml(
<Add_equation type="level_set">
  <ConservativePhaseComponentActivityTolerance>8e-8</ConservativePhaseComponentActivityTolerance>
</Add_equation>
)xml"),
               std::runtime_error);
}

TEST(GeneralSimulationParameters, ParsesOptionalStartTime)
{
  tinyxml2::XMLDocument doc;
  const auto status = doc.Parse(R"xml(
<svMultiPhysicsFile>
  <GeneralSimulationParameters>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_time_steps>2</Number_of_time_steps>
    <Save_results_to_VTK_format>true</Save_results_to_VTK_format>
    <Spectral_radius_of_infinite_time_step>0.5</Spectral_radius_of_infinite_time_step>
    <Start_saving_after_time_step>1</Start_saving_after_time_step>
    <Start_time>0.9</Start_time>
    <Time_step_size>0.000625</Time_step_size>
  </GeneralSimulationParameters>
</svMultiPhysicsFile>
)xml");
  ASSERT_EQ(status, tinyxml2::XML_SUCCESS) << doc.ErrorStr();

  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);

  GeneralSimulationParameters general;
  general.set_values(root);

  ASSERT_TRUE(general.start_time.defined());
  EXPECT_DOUBLE_EQ(general.start_time.value(), 0.9);
}

TEST(GeneralSimulationParameters, ReadsWriteScalarHistoryOffByDefault)
{
  const auto read = [](const std::string& extra) {
    tinyxml2::XMLDocument doc;
    const std::string text = R"xml(
<svMultiPhysicsFile>
  <GeneralSimulationParameters>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_time_steps>2</Number_of_time_steps>
    <Save_results_to_VTK_format>true</Save_results_to_VTK_format>
    <Start_saving_after_time_step>1</Start_saving_after_time_step>
    <Time_step_size>0.000625</Time_step_size>
)xml" + extra + R"xml(
  </GeneralSimulationParameters>
</svMultiPhysicsFile>
)xml";
    EXPECT_EQ(doc.Parse(text.c_str()), tinyxml2::XML_SUCCESS) << doc.ErrorStr();
    auto general = std::make_unique<GeneralSimulationParameters>();
    general->set_values(doc.FirstChildElement("svMultiPhysicsFile"));
    return general;
  };

  const auto omitted = read("");
  EXPECT_FALSE(omitted->write_scalar_history.defined());
  EXPECT_FALSE(omitted->write_scalar_history.value());

  const auto on = read("    <Write_scalar_history> true </Write_scalar_history>\n");
  EXPECT_TRUE(on->write_scalar_history.defined());
  EXPECT_TRUE(on->write_scalar_history.value());

  const auto off = read("    <Write_scalar_history>false</Write_scalar_history>\n");
  EXPECT_TRUE(off->write_scalar_history.defined());
  EXPECT_FALSE(off->write_scalar_history.value());

  EXPECT_THROW((void)read("    <Write_scalar_history>sometimes</Write_scalar_history>\n"), std::exception);
}

TEST(GeneralSimulationParameters, ParsesOptionalTransientTimeIntegrationScheme)
{
  tinyxml2::XMLDocument explicit_doc;
  const auto explicit_status = explicit_doc.Parse(R"xml(
<svMultiPhysicsFile>
  <GeneralSimulationParameters>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_time_steps>2</Number_of_time_steps>
    <Save_results_to_VTK_format>true</Save_results_to_VTK_format>
    <Start_saving_after_time_step>1</Start_saving_after_time_step>
    <Time_step_size>0.000625</Time_step_size>
    <Transient_time_integration_scheme>BackwardEuler</Transient_time_integration_scheme>
  </GeneralSimulationParameters>
</svMultiPhysicsFile>
)xml");
  ASSERT_EQ(explicit_status, tinyxml2::XML_SUCCESS)
      << explicit_doc.ErrorStr();

  auto* explicit_root =
      explicit_doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(explicit_root, nullptr);
  GeneralSimulationParameters explicit_general;
  ASSERT_NO_THROW(explicit_general.set_values(explicit_root));
  ASSERT_TRUE(
      explicit_general.transient_time_integration_scheme.defined());
  EXPECT_EQ(
      explicit_general.transient_time_integration_scheme.value(),
      "BackwardEuler");
  EXPECT_FALSE(
      explicit_general.spectral_radius_of_infinite_time_step.defined());
  EXPECT_DOUBLE_EQ(
      explicit_general.spectral_radius_of_infinite_time_step.value(),
      0.5);

  tinyxml2::XMLDocument omitted_doc;
  const auto omitted_status = omitted_doc.Parse(R"xml(
<svMultiPhysicsFile>
  <GeneralSimulationParameters>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_time_steps>2</Number_of_time_steps>
    <Save_results_to_VTK_format>true</Save_results_to_VTK_format>
    <Start_saving_after_time_step>1</Start_saving_after_time_step>
    <Time_step_size>0.000625</Time_step_size>
  </GeneralSimulationParameters>
</svMultiPhysicsFile>
)xml");
  ASSERT_EQ(omitted_status, tinyxml2::XML_SUCCESS)
      << omitted_doc.ErrorStr();

  auto* omitted_root =
      omitted_doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(omitted_root, nullptr);
  GeneralSimulationParameters omitted_general;
  ASSERT_NO_THROW(omitted_general.set_values(omitted_root));
  EXPECT_FALSE(
      omitted_general.transient_time_integration_scheme.defined());
  EXPECT_EQ(
      omitted_general.transient_time_integration_scheme.value(),
      "GeneralizedAlpha");
  EXPECT_FALSE(
      omitted_general.spectral_radius_of_infinite_time_step.defined());
  EXPECT_DOUBLE_EQ(
      omitted_general.spectral_radius_of_infinite_time_step.value(),
      0.5);
}

TEST(GeneralSimulationParameters, ParsesOptionalNewtonControls)
{
  tinyxml2::XMLDocument doc;
  const auto status = doc.Parse(R"xml(
<svMultiPhysicsFile>
  <GeneralSimulationParameters>
    <Continue_previous_simulation>false</Continue_previous_simulation>
    <Number_of_time_steps>1</Number_of_time_steps>
    <Save_results_to_VTK_format>false</Save_results_to_VTK_format>
    <Start_saving_after_time_step>1</Start_saving_after_time_step>
    <Time_step_size>0.0001</Time_step_size>
    <Newton_absolute_tolerance>5e-10</Newton_absolute_tolerance>
    <Newton_relative_tolerance>0</Newton_relative_tolerance>
    <Newton_max_iterations>3</Newton_max_iterations>
  </GeneralSimulationParameters>
</svMultiPhysicsFile>
)xml");
  ASSERT_EQ(status, tinyxml2::XML_SUCCESS) << doc.ErrorStr();

  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);
  GeneralSimulationParameters general;
  ASSERT_NO_THROW(general.set_values(root));
  ASSERT_TRUE(general.newton_absolute_tolerance.defined());
  ASSERT_TRUE(general.newton_relative_tolerance.defined());
  ASSERT_TRUE(general.newton_max_iterations.defined());
  EXPECT_DOUBLE_EQ(general.newton_absolute_tolerance.value(), 5.0e-10);
  EXPECT_DOUBLE_EQ(general.newton_relative_tolerance.value(), 0.0);
  EXPECT_EQ(general.newton_max_iterations.value(), 3);
}

TEST(OpenVesselExamples, UnfittedLevelSetCaseDeclaresRequiredControls)
{
  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  tinyxml2::XMLDocument doc;
  ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
  const auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);

  const auto& general = child(*root, "GeneralSimulationParameters");
  expectText(general, "Use_new_OOP_solver", "true");
  expectText(general, "Number_of_time_steps", "20");
  expectText(general, "Time_step_size", "0.0025");

  const auto& mesh = childWithAttribute(*root, "Add_mesh", "name", "tank");
  expectReferencedFileExists(case_dir, mesh, "Mesh_file_path");
  expectFace(case_dir, mesh, "wall_left");
  expectFace(case_dir, mesh, "wall_right");
  expectFace(case_dir, mesh, "wall_bottom");
  expectFace(case_dir, mesh, "wall_top");

  const auto mesh_path = case_dir / text(mesh, "Mesh_file_path");
  EXPECT_TRUE(fileContains(mesh_path, "Name=\"phi\""));
  EXPECT_TRUE(fileContains(mesh_path, "Name=\"Pressure\""));
  EXPECT_TRUE(fileContains(mesh_path, "Name=\"Velocity\""));

  // The deck names the Gravity_wave method profile (decision D47, P4).
  constexpr std::string_view profile = "Gravity_wave@1";
  const auto& level_set = childWithAttribute(*root, "Add_equation", "type", "level_set");
  expectText(level_set, "Level_set_field_name", "phi");
  expectResolvedText(level_set, "Level_set_source", "prescribed_data", profile,
                     FreeSurfaceProfileElement::LevelSetEquation);
  expectText(level_set, "Velocity_source", "constant");
  expectText(level_set, "Constant_velocity", "0.0 0.0 0.0");
  expectReviewedP1LevelSetTransportControls(level_set, profile);
  // Projection reinitialization was retired (decision D47).
  EXPECT_EQ(level_set.FirstChildElement("Enable_reinitialization"), nullptr);
  EXPECT_EQ(level_set.FirstChildElement("Reinitialization_method"), nullptr);
  EXPECT_EQ(level_set.FirstChildElement("Reinitialization_cadence_steps"),
            nullptr);
  // The global volume correction was retired (decision D47).
  EXPECT_EQ(level_set.FirstChildElement("Enable_volume_correction"), nullptr);
  EXPECT_EQ(level_set.FirstChildElement("Volume_correction_use_initial_volume"),
            nullptr);
  EXPECT_EQ(level_set.FirstChildElement("Volume_correction_cadence_steps"),
            nullptr);
  expectGmresSolver(level_set);
  expectOutputFields(level_set, "Spatial",
                     {"Level_set", "Generated_interface", "Surface_position"});
  expectOutputFields(level_set, "Volume_integral", {"Volume"});

  const auto& fluid = childWithAttribute(*root, "Add_equation", "type", "fluid");
  expectText(fluid, "Force_x", "0.0");
  expectText(fluid, "Force_y", "-9.81");
  expectText(fluid, "Force_z", "0.0");
  expectText(fluid, "Hydrostatic_pressure_initialization", "true");
  expectText(fluid, "Hydrostatic_pressure_reference_point", "0.0 0.45 0.0");
  EXPECT_EQ(fluid.FirstChildElement("Node_pressure_constraints"), nullptr);
  expectGmresSolver(fluid);
  expectOutputFields(fluid, "Spatial", {"Velocity", "Pressure"});
  expectOutputFields(fluid, "Volume_integral", {"Volume"});

  expectBoundaryCondition(fluid, "wall_left", "Dir");
  expectBoundaryCondition(fluid, "wall_right", "Dir");
  expectBoundaryCondition(fluid, "wall_bottom", "Dir");
  const auto& free_surface = expectBoundaryCondition(fluid, "free_surface", "Free_surface");
  constexpr auto boundary = FreeSurfaceProfileElement::Boundary;
  expectText(free_surface, "Implementation", "UnfittedLevelSet");
  expectText(free_surface, "Free_surface_profile", profile);
  expectResolvedText(free_surface, "Small_cut_aggregation", "true", profile, boundary);
  expectText(free_surface, "Level_set_field_name", "phi");
  expectText(free_surface, "Generated_interface_domain_id", "open_vessel_surface");
  expectResolvedText(free_surface, "Level_set_isovalue", "0.0", profile, boundary);
  expectText(free_surface, "External_pressure", "0.0");
  expectText(free_surface, "Surface_tension", "0.0");
  expectResolvedText(free_surface, "Enable_cut_cell_stabilization", "true", profile, boundary);
  EXPECT_EQ(free_surface.FirstChildElement("Use_cut_metadata_scale"), nullptr);
  EXPECT_EQ(free_surface.FirstChildElement("Cut_cell_velocity_gradient_penalty"),
            nullptr);
  expectResolvedText(free_surface, "Cut_cell_pressure_gradient_penalty", "1.0", profile,
                     boundary);
}

TEST(OpenVesselExamples, UnfittedLevelSetCaseBuildsOopInputs)
{
  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  tinyxml2::XMLDocument doc;
  ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);

  auto mesh = makeTranslatorQuadMesh(
      /*register_free_surface_label=*/false);
  const std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{{"tank", mesh}};

  auto profile_params = profileEquations(*root);
  auto* level_set_params = &profileEquation(*profile_params, "level_set");
  const auto level_set_input =
      application::translators::EquationTranslator::buildInput(
          *level_set_params,
          meshes);

  EXPECT_EQ(level_set_input.equation_type, "level_set");
  EXPECT_EQ(level_set_input.mesh_name, "tank");
  EXPECT_EQ(level_set_input.equation_params.at("Level_set_field_name").value, "phi");
  EXPECT_EQ(level_set_input.equation_params.at("Level_set_source").value,
            "prescribed_data");

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::EquationTranslator::createModule(
      *level_set_params,
      system,
      meshes);
  ASSERT_TRUE(module);
  const auto phi = system.findFieldByName("phi");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
  EXPECT_TRUE(system.fieldParticipatesInUnknownVector(phi));
  EXPECT_TRUE(system.hasOperator("equations"));
  EXPECT_FALSE(system.hasOperator("level_set"));

  auto* fluid_params = &profileEquation(*profile_params, "fluid");
  const auto fluid_input =
      application::translators::EquationTranslator::buildInput(
          *fluid_params,
          meshes);

  const auto free_surface = std::find_if(
      fluid_input.boundary_conditions.begin(),
      fluid_input.boundary_conditions.end(),
      [](const svmp::Physics::BoundaryConditionInput& bc) {
        return bc.name == "free_surface";
      });
  ASSERT_NE(free_surface, fluid_input.boundary_conditions.end());
  EXPECT_EQ(free_surface->boundary_marker, svmp::INVALID_LABEL);
  EXPECT_EQ(free_surface->params.at("Implementation").value, "UnfittedLevelSet");
  EXPECT_EQ(free_surface->params.at("Level_set_field_name").value, "phi");
  EXPECT_EQ(free_surface->params.at("Generated_interface_domain_id").value,
            "open_vessel_surface");
}

TEST(OpenVesselExamples, ScopedEquationCutDomainRegistersWithUnfittedFreeSurface)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  tinyxml2::XMLDocument doc;
  ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);
  auto& fluid =
      mutableChildWithAttribute(*root, "Add_equation", "type", "fluid");

  setOrAppendText(doc, fluid, "Enable_level_set_cut_domain", "true");
  setOrAppendText(doc, fluid, "Level_set_field_name", "phi");
  setOrAppendText(doc, fluid, "Generated_interface_domain_id",
                  "open_vessel_surface");
  setOrAppendText(doc, fluid, "Interface_marker", "101");
  setOrAppendText(doc, fluid, "Active_domain", "LevelSetNegative");

  auto mesh = makeTranslatorQuadMesh();
  const std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{{"tank", mesh}};

  auto profile_params = profileEquations(*root);
  auto* level_set_params = &profileEquation(*profile_params, "level_set");
  svmp::FE::systems::FESystem system(mesh);
  auto level_set_module =
      application::translators::EquationTranslator::createModule(
          *level_set_params,
          system,
          meshes);
  ASSERT_TRUE(level_set_module);

  auto* fluid_params = &profileEquation(*profile_params, "fluid");
  const auto requests = application::core::activeCutVolumeRequests(*fluid_params);
  const auto equation_request = std::find_if(
      requests.begin(),
      requests.end(),
      [](const application::core::ActiveCutVolumeRequest& request) {
        return request.origin ==
               application::core::ActiveCutVolumeRequestOrigin::Equation;
      });
  ASSERT_NE(equation_request, requests.end());
  const auto phi = system.findFieldByName("phi");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
  std::vector<svmp::FE::systems::FESystem::FormCellDomainRestriction>
      restrictions{
          svmp::FE::systems::FESystem::FormCellDomainRestriction{
              .interface_marker = equation_request->requested_interface_marker,
              .side = svmp::FE::geometry::CutIntegrationSide::Negative,
              .level_set_field = phi,
              .isovalue = static_cast<svmp::FE::Real>(equation_request->isovalue),
              .enable_level_set_shape_tangent = true,
              .diagnostic =
                  "test_equation_level_level_set_cut_domain_unfitted_free_surface"}};
  ASSERT_FALSE(restrictions.empty());

  const auto previous = system.formInstallCellDomainRestrictions();
  system.setFormInstallCellDomainRestrictions(restrictions);
  std::unique_ptr<svmp::Physics::PhysicsModule> fluid_module;
  {
    const ScopedCurrentPath cwd(case_dir);
    ASSERT_NO_THROW(
        fluid_module =
            application::translators::EquationTranslator::createModule(
                *fluid_params,
                system,
                meshes));
  }
  system.setFormInstallCellDomainRestrictions(previous);

  ASSERT_TRUE(fluid_module);
  EXPECT_GT(system.cutVolumeKernelCount(
                equation_request->requested_interface_marker,
                svmp::FE::geometry::CutIntegrationSide::Negative),
            0u);
  EXPECT_NO_THROW(application::core::validateEquationLevelCutVolumeConsumer(
      system,
      *equation_request,
      equation_request->requested_interface_marker));
  EXPECT_TRUE(system.formInstallCellDomainRestrictions().empty());
#endif
}

TEST(OpenVesselExamples, SimulationBuilderRegistersEquationCutDomainWithUnfittedFreeSurface)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  const auto xml_path = writeBuilderRegressionXml(case_dir);

  Parameters params;
  {
    const ScopedCurrentPath cwd(case_dir);
    ASSERT_NO_THROW(params.read_xml(xml_path.string()));
    application::core::SimulationBuilder builder(params);
    auto components = builder.build();

    ASSERT_TRUE(components.fe_system);
    EXPECT_EQ(components.primary_mesh_name, "tank");
    ASSERT_EQ(components.physics_modules.size(), 2u);
    ASSERT_FALSE(
        components.fe_system->operatorDefinition("equations").cut_volumes.empty());
    EXPECT_TRUE(components.fe_system->formInstallCellDomainRestrictions().empty());

    const auto phi = components.fe_system->findFieldByName("phi");
    ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
    EXPECT_TRUE(components.fe_system->fieldParticipatesInUnknownVector(phi));
    EXPECT_TRUE(components.time_history);
    ASSERT_TRUE(components.linear_solver);
    EXPECT_DOUBLE_EQ(components.linear_solver->getOptions().rel_tol, 1.0e-6);
    EXPECT_DOUBLE_EQ(components.linear_solver->getOptions().abs_tol, 1.0e-10);
  }

  std::error_code ec;
  fs::remove(xml_path, ec);
#endif
}

TEST(SimulationBuilderSolverOptions, EveryFsilsPreconditionerNameSelectsItsScaling)
{
  // The deck reader accepts "rcs" and "row-column-scaling" as the same FSILS
  // row-column scaling (consts::preconditioner_name_to_type).  On a fluid
  // block with neither an unfitted free surface nor a structure, no override
  // applies, so the deck name alone selects the scaling.
  using svmp::FE::backends::PreconditionerType;
  const std::pair<const char*, PreconditionerType> cases[] = {
      {"fsils", PreconditionerType::Diagonal},
      {"rcs", PreconditionerType::RowColumnScaling},
      {"row-column-scaling", PreconditionerType::RowColumnScaling},
  };
  for (const auto& [name, expected] : cases) {
    SCOPED_TRACE(name);
    const std::string xml = std::string(R"xml(
<Add_equation type="fluid">
  <Coupled>true</Coupled>
  <Min_iterations>1</Min_iterations>
  <Max_iterations>4</Max_iterations>
  <Tolerance>1.0e-4</Tolerance>
  <Density>1</Density>
  <Viscosity model="Constant"><Value>0.01</Value></Viscosity>
  <LS type="GMRES">
    <Linear_algebra type="fsils">
      <Preconditioner>)xml") + name + R"xml(</Preconditioner>
    </Linear_algebra>
    <Max_iterations>100</Max_iterations>
    <Krylov_space_dimension>50</Krylov_space_dimension>
    <Tolerance>1.0e-8</Tolerance>
  </LS>
</Add_equation>
)xml";
    Parameters params;
    params.equation_parameters.push_back(
        equationParametersFromText(xml.c_str()).release());
    const auto options = application::core::detail::translateSolverOptions(
        params, svmp::FE::backends::BackendKind::FSILS);
    EXPECT_EQ(options.method, svmp::FE::backends::SolverMethod::GMRES);
    EXPECT_EQ(options.preconditioner, expected);
    EXPECT_EQ(options.fsils_use_rcs,
              expected == PreconditionerType::RowColumnScaling);
  }
}

TEST(OpenVesselExamples,
     PublicDriverPreservesBuilderInstallationAndSetupErrorOrder)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  const ScopedDriverSetupEnvironment environment;
  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  enum class ExceptionCategory { InvalidArgument, RuntimeError };
  struct ExpectedCase {
    DriverSetupRegressionVariant variant;
    ExceptionCategory category;
    std::string expected_diagnostic;
    bool builder_succeeds;
    bool requires_time_advancement;
  };
  const std::vector<ExpectedCase> cases{
      {DriverSetupRegressionVariant{
           .name = "steady_invalid_static_capillary_tolerance",
           .number_of_time_steps = 0,
           .invalid_static_capillary_tolerance = true},
       ExceptionCategory::RuntimeError,
       "[Level-set equation] Static_capillary_volume_tolerance: expected a "
       "number, got 'invalid'",
       false,
       false},
      {DriverSetupRegressionVariant{
           .name = "transient_invalid_static_capillary_tolerance",
           .number_of_time_steps = 1,
           .transient_scheme = "BackwardEuler",
           .invalid_static_capillary_tolerance = true},
       ExceptionCategory::RuntimeError,
       "[Level-set equation] Static_capillary_volume_tolerance: expected a "
       "number, got 'invalid'",
       false,
       true},
      {DriverSetupRegressionVariant{
           .name = "steady_newton_zero",
           .number_of_time_steps = 0,
           .zero_newton_iterations = true},
       ExceptionCategory::RuntimeError,
       "[svMultiPhysics::Application] Newton_max_iterations must be positive.",
       true,
       false},
      {DriverSetupRegressionVariant{
           .name = "transient_continue_previous",
           .number_of_time_steps = 1,
           .transient_scheme = "BackwardEuler",
           .continue_previous_simulation = true},
       ExceptionCategory::RuntimeError,
       "[svMultiPhysics::Application] <Continue_previous_simulation> requires "
       "a carried planar material restart. Set <Use_new_OOP_solver>false"
       "</Use_new_OOP_solver> to use the legacy solver.",
       true,
       true},
      {DriverSetupRegressionVariant{
           .name = "transient_crank_nicolson",
           .number_of_time_steps = 1,
           .transient_scheme = "CrankNicolson"},
       ExceptionCategory::RuntimeError,
       "[svMultiPhysics::Application] Unsupported "
       "<Transient_time_integration_scheme> 'CrankNicolson'. Supported "
       "values are exactly 'GeneralizedAlpha' and 'BackwardEuler'.",
       true,
       true},
      {DriverSetupRegressionVariant{
           .name = "missing_fitted_inflow_face",
           .number_of_time_steps = 0,
           .missing_fitted_inflow_face = true},
       ExceptionCategory::RuntimeError,
       "[svMultiPhysics::Application] Boundary condition references face "
       "'missing_fitted_inflow', but that face is not registered. Ensure "
       "<Add_face name=\"missing_fitted_inflow\"> exists under the mesh and "
       "<Add_BC name=\"missing_fitted_inflow\"> references it, or set "
       "<Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.",
       false,
       false},
  };

  for (const auto& expected : cases) {
    SCOPED_TRACE(expected.variant.name);
    const auto builder_paths =
        writeDriverSetupRegressionXml(case_dir, expected.variant);
    Parameters params;
    {
      const ScopedCurrentPath cwd(case_dir);
      ASSERT_NO_THROW(params.read_xml(builder_paths.xml.string()));
      application::core::SimulationBuilder builder(params);
      if (expected.builder_succeeds) {
        auto components = builder.build();
        ASSERT_TRUE(components.fe_system);
        EXPECT_EQ(components.primary_mesh_name, "tank");
        ASSERT_EQ(components.physics_modules.size(), 2u);
        ASSERT_FALSE(
            components.fe_system
                ->operatorDefinition("equations")
                .cut_volumes.empty());
        EXPECT_TRUE(
            components.fe_system->formInstallCellDomainRestrictions().empty());
        const auto phi = components.fe_system->findFieldByName("phi");
        ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
        EXPECT_TRUE(
            components.fe_system->fieldParticipatesInUnknownVector(phi));
        ASSERT_TRUE(components.time_history);
        ASSERT_TRUE(components.linear_solver);
        EXPECT_DOUBLE_EQ(
            components.linear_solver->getOptions().rel_tol, 1.0e-6);
        EXPECT_DOUBLE_EQ(
            components.linear_solver->getOptions().abs_tol, 1.0e-10);
        const auto resolved = std::find_if(
            components.resolved_level_set_equations_by_input_index.begin(),
            components.resolved_level_set_equations_by_input_index.end(),
            [](const auto& candidate) {
              return candidate != nullptr;
            });
        ASSERT_NE(
            resolved,
            components.resolved_level_set_equations_by_input_index.end());
        ASSERT_TRUE((*resolved)->input_snapshot);
        ASSERT_TRUE(
            (*resolved)->input_snapshot->legacy_maintenance_input.has_value());
        if (expected.requires_time_advancement) {
          EXPECT_TRUE(components.fe_system->requiresTimeAdvancement());
        }
      } else {
        try {
          (void)builder.build();
          FAIL() << "Expected builder capture to fail";
        } catch (const std::runtime_error& error) {
          EXPECT_EQ(std::string(error.what()), expected.expected_diagnostic);
        }
      }
    }

    const auto driver_paths =
        writeDriverSetupRegressionXml(case_dir, expected.variant);
    bool caught_expected_category = false;
    try {
      const ScopedCurrentPath cwd(case_dir);
      application::core::ApplicationDriver::run(
          driver_paths.xml.string());
      FAIL() << "Expected public driver setup to fail";
    } catch (const std::invalid_argument& error) {
      caught_expected_category =
          expected.category == ExceptionCategory::InvalidArgument;
      EXPECT_EQ(std::string(error.what()), expected.expected_diagnostic);
    } catch (const std::runtime_error& error) {
      caught_expected_category =
          expected.category == ExceptionCategory::RuntimeError;
      EXPECT_EQ(std::string(error.what()), expected.expected_diagnostic);
    }
    EXPECT_TRUE(caught_expected_category);

    std::error_code ec;
    fs::remove(builder_paths.xml, ec);
    ec.clear();
    fs::remove_all(builder_paths.results, ec);
    ec.clear();
    fs::remove(driver_paths.xml, ec);
    ec.clear();
    fs::remove_all(driver_paths.results, ec);
  }
#endif
}

TEST(OpenVesselExamples,
     SimulationBuilderResolvesWetExtensionVelocityOwnedByLaterFluidEquation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  const auto xml_path =
      writeWetExtensionOrderRegressionXml(case_dir, /*include_fluid_owner=*/true);

  Parameters params;
  {
    const ScopedCurrentPath cwd(case_dir);
    ASSERT_NO_THROW(params.read_xml(xml_path.string()));
    application::core::SimulationBuilder builder(params);
    auto components = builder.build();

    ASSERT_TRUE(components.fe_system);
    ASSERT_EQ(components.physics_modules.size(), 2u);
    const auto physical_velocity =
        components.fe_system->findFieldByName("Velocity");
    const auto extension_velocity =
        components.fe_system->findFieldByName("LevelSetAdvectionVelocity");
    ASSERT_NE(physical_velocity, svmp::FE::INVALID_FIELD_ID);
    ASSERT_NE(extension_velocity, svmp::FE::INVALID_FIELD_ID);
    EXPECT_TRUE(components.fe_system->fieldParticipatesInUnknownVector(
        physical_velocity));
    EXPECT_TRUE(components.fe_system->fieldParticipatesInUnknownVector(
        extension_velocity));
    EXPECT_EQ(components.fe_system->fieldRecord(physical_velocity).components,
              components.fe_system->fieldRecord(extension_velocity).components);
    EXPECT_TRUE(components.fe_system->hasOperator("equations"));

    ASSERT_EQ(
        components.resolved_level_set_equations_by_input_index.size(),
        params.equation_parameters.size());
    const auto level_set = std::find_if(
        params.equation_parameters.begin(),
        params.equation_parameters.end(),
        [](const auto* equation) {
          return equation != nullptr && equation->type.defined() &&
                 equation->type.value() == "level_set";
        });
    ASSERT_NE(level_set, params.equation_parameters.end());
    const auto level_set_index = static_cast<std::size_t>(
        std::distance(params.equation_parameters.begin(), level_set));
    ASSERT_TRUE(
        components.resolved_level_set_equations_by_input_index[level_set_index]);
    EXPECT_EQ(
        components
            .resolved_level_set_equations_by_input_index[level_set_index]
            ->options.advection.algebraic_extension_source_field_name,
        "Velocity");

    ASSERT_TRUE(components.linear_solver);
    const auto& solver_options = components.linear_solver->getOptions();
    ASSERT_TRUE(solver_options.block_layout.has_value());
    const auto& layout = *solver_options.block_layout;
    ASSERT_EQ(layout.blocks.size(), 2u);
    EXPECT_EQ(layout.blocks[0].name,
              "VelocityAuxiliaryComputationalPrimary");
    EXPECT_EQ(layout.blocks[0].start_component, 0);
    const int expected_primary_components =
        static_cast<int>(
            components.fe_system->fieldRecord(physical_velocity).components +
            components.fe_system->fieldRecord(extension_velocity).components +
            1u);
    EXPECT_EQ(layout.blocks[0].n_components, expected_primary_components);
    EXPECT_EQ(layout.blocks[0].role,
              svmp::FE::backends::BlockRole::PrimaryField);
    EXPECT_EQ(layout.blocks[1].name, "Pressure");
    EXPECT_EQ(layout.blocks[1].start_component,
              expected_primary_components);
    EXPECT_EQ(layout.blocks[1].n_components, 1);
    EXPECT_EQ(layout.blocks[1].role,
              svmp::FE::backends::BlockRole::ConstraintField);
    ASSERT_TRUE(layout.primary_block.has_value());
    ASSERT_TRUE(layout.constraint_block.has_value());
    EXPECT_EQ(*layout.primary_block, 0);
    EXPECT_EQ(*layout.constraint_block, 1);
  }

  std::error_code ec;
  fs::remove(xml_path, ec);
#endif
}

TEST(OpenVesselExamples, CarriedFreeSurfaceRegistersOnePrescribedSeedInEitherEquationOrder)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires the native Triangle3 mesh";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  for (const bool fluid_first : {false, true}) {
    SCOPED_TRACE(fluid_first);
    Parameters params;
    auto level_set = equationParametersFromText(R"xml(
      <Add_equation type="level_set"><Level_set_field_name>phi</Level_set_field_name>
      <Level_set_source>prescribed_data</Level_set_source></Add_equation>)xml");
    auto fluid = equationParametersFromText(R"xml(
      <Add_equation type="fluid"><Density>1</Density><Viscosity model="Constant"><Value>.01</Value></Viscosity>
      <Add_BC name="front"><Type>Free_surface</Type><Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name><Active_domain>LevelSetNegative</Active_domain>
      <Generated_interface_domain_id>front</Generated_interface_domain_id>
      <Carry_material_interface>true</Carry_material_interface>
      <Material_interface_displacement_tolerance>2e-9</Material_interface_displacement_tolerance></Add_BC></Add_equation>)xml");
    params.equation_parameters = {level_set.release(), fluid.release()};
    if (fluid_first) std::swap(params.equation_parameters[0], params.equation_parameters[1]);
    // Each process owns a complete triangle and its serial Eigen vector.
    auto mesh = makeTranslatorTriangleMesh(svmp::MeshComm::self());
    application::core::SimulationComponents components;
    components.primary_mesh_name = "triangle";
    components.primary_mesh = mesh;
    components.meshes.emplace("triangle", mesh);
    components.fe_system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
    auto& system = *components.fe_system;
    application::core::detail::preflightAndPreRegisterPhysicsModuleDependencies(params, components);
    const auto phi = system.findFieldByName("phi");
    ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
    EXPECT_EQ(system.fieldRecord(phi).source_kind, svmp::FE::systems::FieldSourceKind::PrescribedData);
    const auto& conf = components.resolved_level_set_equations_by_input_index[fluid_first ? 1 : 0];
    ASSERT_TRUE(conf);
    auto seed = svmp::MeshFields::attach_field(mesh->local_mesh(), svmp::EntityKind::Vertex, "phi",
                                                svmp::FieldScalarType::Float64, 1);
    auto* nodal = svmp::MeshFields::field_data_as<svmp::real_t>(mesh->local_mesh(), seed);
    nodal[0] = -.25;
    nodal[1] = nodal[2] = .75;
    for (std::size_t i = 0; i < params.equation_parameters.size(); ++i) {
      if (components.resolved_level_set_equations_by_input_index[i]) {
        const auto module = application::translators::level_set::createModule(*conf, system);
        ASSERT_TRUE(module->effectiveConfigurationArtifact());
        EXPECT_EQ(module->effectiveConfigurationArtifact()->component, "carried_level_set");
      } else {
        components.physics_modules.push_back(application::translators::EquationTranslator::createModule(
            *params.equation_parameters[i], system, components.meshes));
      }
    }
    using svmp::FE::systems::PlanarMaterialRegion;
    ASSERT_TRUE(system.findAttachment<PlanarMaterialRegion>());
    EXPECT_EQ(system.findAttachment<PlanarMaterialRegion>()->level_set, phi);
    system.setup();
    EXPECT_DOUBLE_EQ(system.findAttachment<PlanarMaterialRegion>()->displacement_tolerance, 2.e-9);
    const auto maintenance = application::core::resolveLevelSetMaintenanceConfigurations(
        components.resolved_level_set_equations_by_input_index, {});
    EXPECT_TRUE(maintenance.empty());
    EXPECT_EQ(system.fieldMap().numFields(), 2u);
    EXPECT_EQ(system.dofHandler().getNumDofs(), 9);
    EXPECT_EQ(system.syncPrescribedVertexFieldsFromMeshFields(), 3u);
    const auto coefficients = system.prescribedFieldCoefficients(phi);
    ASSERT_EQ(coefficients.size(), 3u);
    EXPECT_EQ(std::count(coefficients.begin(), coefficients.end(), -.25), 1);
    EXPECT_EQ(std::count(coefficients.begin(), coefficients.end(), .75), 2);
    // The state has zero velocity and pressure. Its zero entries would
    // erase the seeded cut if the service confused phi with an unknown.
    auto factory = svmp::FE::backends::BackendFactory::create(svmp::FE::backends::BackendKind::Eigen);
    auto state = factory->createVector(system.dofHandler().getNumDofs());
    state->zero();
    using namespace svmp::FE::level_set;
    const auto* material = system.findAttachment<PlanarMaterialRegion>();
    LevelSetGeometryService service({.fe_system=&system, .primary_mesh=mesh.get(),
        .level_set_geometry_snapshot_cache=components.level_set_geometry_snapshot_cache,
        .level_set_geometry_snapshot_reuse_caches=components.level_set_geometry_snapshot_reuse_caches},
        {{.level_set_field_name="phi", .domain_id="front", .requested_interface_marker=material->interface_marker}});
    (void)service.refreshCached(*state, "seed");
    const auto cut = service.captureMaterialSource("front");
    double wet = 0;
    for (const auto& region : cut->domain.volumeRegions())
        if (region.side == svmp::FE::geometry::CutIntegrationSide::Negative) wet += region.measure;
    EXPECT_NEAR(wet, 0.03125, 1.e-13);
  }
#endif
}

enum class ContinuationCheck { None, Scalars, Schedule, Legacy, Auxiliary, DecimalClock, ScalarGap, StepBudget,
                               RebasedClock, RewoundScalarGap, OrdinaryPhaseClock, DisabledLegacyNoOp,
                               IntegratorIdentity, OrdinaryPhaseIntegrator };

struct ContinuationDeck {
  double dt{1./1024}, min_dt{}, max_dt{};
  int interval{1};
  bool scalars{true}, adaptive{}, rcr{}, resolve{}, ordinary_phase{};
  double increase_factor{2.};
  int max_steps_multiplier{8};
  // The deck's time integrator and spectral radius when set.
  std::string scheme{};
  std::optional<double> spectral_radius{};
};

void editContinuationDeck(tinyxml2::XMLDocument& xml, const ContinuationDeck& options)
{
  auto* deck = xml.RootElement();
  auto* general = deck->FirstChildElement("GeneralSimulationParameters");
  const auto set = [&](auto* parent, const char* key, auto value) {
    auto* entry = parent->FirstChildElement(key);
    if (!entry) entry = parent->InsertNewChildElement(key);
    entry->SetText(value);
  };
  set(general, "Start_time", 0.);
  set(general, "Time_step_size", options.dt);
  set(general, "Save_results_to_VTK_format", false);
  set(general, "Combine_time_series", false);
  set(general, "Write_scalar_history", options.scalars);
  set(general, "Increment_in_saving_restart_files", options.interval);
  set(general, "Enable_adaptive_time_loop", options.adaptive);
  set(general, "Adaptive_time_loop_min_dt", options.min_dt);
  set(general, "Adaptive_time_loop_max_dt", options.max_dt);
  set(general, "Adaptive_time_loop_increase_factor", options.increase_factor);
  set(general, "Adaptive_time_loop_max_steps_multiplier", options.max_steps_multiplier);
  set(general, "Adaptive_time_loop_target_newton_iterations", 100);
  if (!options.scheme.empty()) set(general, "Transient_time_integration_scheme", options.scheme.c_str());
  if (options.spectral_radius) set(general, "Spectral_radius_of_infinite_time_step", *options.spectral_radius);
  auto* fluid = deck->FirstChildElement("Add_equation");
  set(fluid, "Force_x", 0.);
  set(fluid->FirstChildElement("Add_BC"), "External_pressure", 0.);
  if (options.ordinary_phase) {
    auto* surface = fluid->FirstChildElement("Add_BC");
    surface->DeleteChild(surface->FirstChildElement("Carry_material_interface"));
    auto* algebra = fluid->FirstChildElement("LS")->FirstChildElement("Linear_algebra");
    if (std::string_view(algebra->Attribute("type")) == "fsils") set(algebra, "Preconditioner", "rcs");
    auto* phase = fluid->NextSiblingElement("Add_equation");
    // The ordinary level-set module registers phi before the fluid binds its cut domain.
    deck->InsertAfterChild(deck->FirstChildElement("Add_mesh"), phase);
    set(phase, "Coupled", true);
    set(fluid, "Coupled", true);
    set(phase, "Level_set_source", "prescribed_data");
    set(phase, "Auto_register_level_set_field", true);
    set(phase, "Velocity_source", "constant");
    set(phase, "Constant_velocity", "0 0 0");
    set(phase, "Enable_conservative_phase_transport", true);
    set(phase, "Conservative_phase_field_name", "phase");
    set(phase, "Auto_register_conservative_phase_field", true);
    set(phase, "Conservative_phase_write_flux_artifacts", true);
    set(phase, "Conservative_phase_flux_artifact_cadence_steps", 1);
  }
  if (options.scalars) {
    auto* output = fluid->InsertNewChildElement("Output");
    output->SetAttribute("type", "Volume_integral");
    set(output, "Volume", true);
  }
  if (options.rcr) {
    auto* face = deck->FirstChildElement("Add_mesh")->InsertNewChildElement("Add_face");
    face->SetAttribute("name", "outlet");
    set(face, "Face_file_path", "outlet.vtp");
    auto* bc = fluid->InsertNewChildElement("Add_BC");
    bc->SetAttribute("name", "outlet");
    set(bc, "Type", "Neu");
    set(bc, "Time_dependence", "RCR");
    auto* rcr = bc->InsertNewChildElement("RCR_values");
    for (const auto* key : {"Capacitance", "Proximal_resistance", "Distal_resistance", "Initial_pressure"})
      set(rcr, key, 1.);
    set(rcr, "Distal_pressure", 0.);
  }
}

void makeScalarHistoryUnreadable(const fs::path& path)
{
  std::ofstream(path, std::ios::binary) << "unavailable legacy scalar file";
  fs::permissions(path, fs::perms::none);
  if (std::ifstream{path}) {
    // A privileged runner can read mode 000. A symlink loop also fails a real file lookup.
    fs::remove(path);
    fs::create_symlink(path.filename(), path);
  }
}

// The integrator words of @p record as a file before V7 held them: the scheme word of its identity words and
// @p spectral_radius, the deck's radius, which those writers stored for every scheme.
application::core::PlanarMaterialRestartTwoWordIntegrator
twoWordIntegrator(const application::core::PlanarMaterialRestart& record, double spectral_radius)
{
  return {std::get<std::vector<std::uint64_t>>(record.integrator).front(), spectral_radius};
}

template<class Run>
void checkCarriedContinuation(ContinuationCheck test, const svmp::MeshComm& comm, Run run)
{
  using namespace application::core;
  constexpr double unit = 1./1024;
  const bool root = comm.rank() == 0;
  const auto sync = [&] {
#if FE_HAS_MPI
    if (comm.is_parallel()) MPI_Barrier(comm.native());
#endif
  };
#if FE_HAS_MPI
  const svmp::FE::systems::CollectiveCommunicator fe_comm(comm.native());
#else
  const svmp::FE::systems::CollectiveCommunicator fe_comm;
#endif
  const auto bytes = [](const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("missing test file " + path.string());
    return std::string(std::istreambuf_iterator<char>(stream), {});
  };
  const auto rows = [&](const std::string& name) {
    std::istringstream input(bytes(fs::path(name) / "scalar_history.csv"));
    std::string line;
    std::getline(input, line);
    std::vector<std::pair<int,double>> out;
    while (std::getline(input, line)) {
      const auto comma = line.find(',');
      out.emplace_back(std::stoi(line.substr(0, comma)), std::stod(line.substr(comma+1)));
    }
    return out;
  };
  const auto stage = [&](const fs::path& packet, const std::string& folder) {
    if (root) {
      fs::create_directories(folder);
      fs::copy_file(packet, fs::path(folder)/"state_last.bin", fs::copy_options::overwrite_existing);
    }
    sync();
  };
  ContinuationDeck fixed;
  if (test == ContinuationCheck::IntegratorIdentity) {
    // A checkpoint resumes only under the integrator that wrote it: the identity words FE/TimeStepping issues, the
    // scheme word and every option of the scheme's identity (the spectral radius, for the integrator whose identity
    // holds it).  A file before V7 holds two words, the scheme word and the deck's radius, and decides the same.
    const auto resumed = [&](const std::string& folder, const ContinuationDeck& deck) -> std::string {
      try {
        run(2, true, folder, "state", &deck);
      } catch (const std::invalid_argument& error) {
        return error.what();
      }
      return "resumed";
    };
    const auto identityWords = [&](const std::string& folder) {
      return std::get<std::vector<std::uint64_t>>(readPlanarMaterialRestart(fs::path(folder)/"state", fe_comm).integrator);
    };
    const std::string refused = "Carried material checkpoint has a different time scheme or density";
    for (const std::string written : {"GeneralizedAlpha", "BackwardEuler"}) {
      SCOPED_TRACE(written);
      const bool alpha = written == "GeneralizedAlpha";
      const std::string folder = "identity_" + written;
      fixed.scheme = written;
      fixed.spectral_radius = .5;
      run(1, false, folder, "state", &fixed);
      const std::vector<std::uint64_t> issued =
          alpha ? std::vector<std::uint64_t>{4, std::bit_cast<std::uint64_t>(.5)} : std::vector<std::uint64_t>{0};
      EXPECT_EQ(identityWords(folder), issued);
      // The same checkpoint as a V6 file: the two words an earlier writer stored with every other word unchanged.
      const std::string legacy = "identity_v6_" + written;
      stage(fs::path(folder)/"state_001.bin", legacy);
      auto record = readPlanarMaterialRestart(fs::path(legacy)/"state", fe_comm);
      record.integrator = twoWordIntegrator(record, .5);
      writePlanarMaterialRestart(fs::path(legacy)/"state", true, record, fe_comm);
      ASSERT_TRUE(std::holds_alternative<PlanarMaterialRestartTwoWordIntegrator>(
          readPlanarMaterialRestart(fs::path(legacy)/"state", fe_comm).integrator));
      auto other = fixed;
      other.scheme = alpha ? "BackwardEuler" : "GeneralizedAlpha";
      auto radius = fixed;
      radius.spectral_radius = .25;
      for (const auto& checkpoint : {folder, legacy}) {
        SCOPED_TRACE(checkpoint);
        EXPECT_EQ(resumed(checkpoint, other), refused);
        EXPECT_EQ(resumed(checkpoint, radius), alpha ? refused : "resumed");
      }
      // A checkpoint written after resuming from either holds the identity words.
      if (!alpha) EXPECT_EQ(identityWords(legacy), std::vector<std::uint64_t>{0});
    }
    return;
  }
  if (test == ContinuationCheck::OrdinaryPhaseIntegrator) {
    // The conservative-phase split transport reads only each attempt's end state, so it runs only under an integrator
    // that observes every attempt at its end; any other is refused before the time loop.
    fixed.ordinary_phase = true;
    fixed.scheme = "GeneralizedAlpha";
    try {
      run(1, false, "phase_integrator", "unused", &fixed);
      ADD_FAILURE() << "the conservative-phase transport ran under generalized-alpha";
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ(error.what(),
                   "[svMultiPhysics::Application] Conservative phase split transport currently supports only "
                   "temporal-order-one Backward Euler; generalized-alpha, DG, BDF, and other time schemes fail closed "
                   "before TimeLoop.");
    }
    sync();
    return;
  }
  if (test == ContinuationCheck::DisabledLegacyNoOp) {
    const fs::path directory = "disabled_v5";
    const auto prefix = directory / "state";
    const auto csv = directory / "scalar_history.csv";
    const auto last = directory / "state_last.bin";
    fixed.scalars = false;
    run(2, false, directory.string(), "state", &fixed);
    auto legacy = readPlanarMaterialRestart(prefix, fe_comm);
    ASSERT_TRUE(legacy.policy && legacy.policy->budget_origin);
    legacy.integrator = twoWordIntegrator(legacy, .5);
    legacy.scalar_endpoint.reset(); // V5 with no embedded observations
    ASSERT_FALSE(legacy.scalar_history);
    writePlanarMaterialRestart(prefix, true, legacy, fe_comm);
    const auto before = bytes(last);
    if (root) makeScalarHistoryUnreadable(csv);
    sync();
    EXPECT_NO_THROW(run(2, true, directory.string(), "state", &fixed));
    EXPECT_EQ(bytes(last), before);
    EXPECT_FALSE(std::ifstream{csv}.good());

    // A real subsequent checkpoint must recover the preceding branch.
    EXPECT_THROW(run(3, true, directory.string(), "state", &fixed), std::exception);
    EXPECT_EQ(bytes(last), before);
    const std::string recorded = "step,time,mass\n1,0.0009765625,2.00\n2,0.001953125,3.25\n";
    if (root) {
      fs::remove(csv);
      std::ofstream(csv, std::ios::binary) << recorded << "3,0.0029296875,99\n";
    }
    sync();
    run(3, true, directory.string(), "state", &fixed);
    const auto saved = readPlanarMaterialRestart(prefix, fe_comm);
    ASSERT_TRUE(saved.scalar_endpoint);
    EXPECT_EQ(saved.scalar_endpoint->step, 2);
    EXPECT_EQ(saved.scalar_endpoint->time, 2 * unit);
    EXPECT_EQ(saved.scalar_history, recorded);
    return;
  }
  if (test == ContinuationCheck::OrdinaryPhaseClock) {
    constexpr double start = .001, end = .01, dt = end - start;
    ASSERT_NE(start + dt, end);
    fixed.dt = start;
    fixed.max_dt = end;
    fixed.increase_factor = 10.;
    fixed.interval = 0;
    fixed.adaptive = fixed.ordinary_phase = true;
    run(10, false, "phase", "unused", &fixed);
    sync();
    const auto accepted = rows("phase");
    ASSERT_EQ(accepted, (std::vector<std::pair<int, double>>{{1, start}, {2, end}}));
    const auto artifact = bytes(fs::path("phase") / "conservative_phase_flux" /
                               "conservative_phase_flux_phase_step_00000002.json");
    for (const auto& [key, value] : std::vector<std::pair<std::string, double>>{
             {"step_start_time", start}, {"q_input_time", start}, {"step_end_time", end},
             {"velocity_state_time", end}, {"time_step", dt}}) {
      const auto label = "\"" + key + "\":";
      const auto position = artifact.find(label);
      ASSERT_NE(position, std::string::npos) << key;
      EXPECT_EQ(std::stod(artifact.substr(position + label.size())), value) << key;
    }
    sync();
    return;
  }
  if (test == ContinuationCheck::RebasedClock) {
    for (const bool scalars : {true, false}) {
      const std::string name = scalars ? "recorded" : "silent";
      fixed.scalars = scalars;
      fixed.dt = .001;
      run(1, false, name, "state", &fixed);
      fixed.dt = .01;
      run(1, true, name, "state", &fixed);
      const auto packet = readPlanarMaterialRestart(fs::path(name)/"state", fe_comm);
      ASSERT_TRUE(packet.policy);
      EXPECT_EQ(packet.accepted_step, 2);
      EXPECT_EQ(packet.policy->accepted_time, .01);
      if (scalars) EXPECT_EQ(rows(name).back(), (std::pair<int,double>{2,.01}));
      const auto archive = bytes(fs::path(name)/"state_last.bin");
      run(1, true, name, "state", &fixed);
      EXPECT_EQ(bytes(fs::path(name)/"state_last.bin"), archive);
    }
    return;
  }
  if (test == ContinuationCheck::RewoundScalarGap) {
    constexpr double h = 1./64;
    fixed.dt = h;
    for (const bool same_time : {true, false}) {
      const std::string name = same_time ? "same_clock" : "new_clock";
      run(4, false, name, "state", &fixed);
      const auto path = fs::path(name);
      const auto abandoned = bytes(path/"scalar_history.csv");
      auto end = abandoned.find('\n');
      for (int i = 0; i < 2; ++i) end = abandoned.find('\n', end + 1);
      ASSERT_NE(end, std::string::npos);
      const auto prefix = abandoned.substr(0, end + 1);
      stage(path/"state_002.bin", name);
      auto disabled = fixed;
      disabled.scalars = false;
      if (!same_time) disabled.dt = 2*h;
      const int horizon = same_time ? 3 : 2;
      run(horizon, true, name, "state", &disabled);
      EXPECT_EQ(bytes(path/"scalar_history.csv"), abandoned);
      const std::string copy = name+"_copy";
      stage(path/"state_003.bin", copy);
      auto enabled = disabled;
      enabled.scalars = true;
      run(horizon, true, name, "state", &enabled);
      EXPECT_EQ(bytes(path/"scalar_history.csv"), prefix);
      run(horizon + 1, true, name, "state", &enabled);
      const auto after = rows(name);
      EXPECT_EQ(after, (std::vector<std::pair<int,double>>{{1,h}, {2,2*h}, {4,(horizon+1)*enabled.dt}}));
      // Another disabled restart in a directory containing only the archive.
      run(horizon + 1, true, copy, "state", &disabled);
      const std::string relocated = copy+"_again";
      stage(fs::path(copy)/"state_004.bin", relocated);
      run(horizon + 1, true, relocated, "state", &enabled);
      EXPECT_EQ(bytes(fs::path(relocated)/"scalar_history.csv"), prefix);
      run(horizon + 2, true, relocated, "state", &enabled);
      EXPECT_EQ(rows(relocated), (std::vector<std::pair<int,double>>{{1,h}, {2,2*h}, {5,(horizon+2)*enabled.dt}}));
    }
    return;
  }
  if (test == ContinuationCheck::DecimalClock) {
    fixed.dt = .1;
    run(6, false, "decimal", "state", &fixed);
    const auto packet = readPlanarMaterialRestart("decimal/state", fe_comm);
    ASSERT_TRUE(packet.policy);
    EXPECT_EQ(packet.accepted_step, 6);
    EXPECT_EQ(packet.policy->accepted_time, 6 * fixed.dt);
    EXPECT_EQ(rows("decimal").back(), (std::pair<int,double>{6, 6 * fixed.dt}));
    const auto csv = bytes("decimal/scalar_history.csv"), archive = bytes("decimal/state_last.bin");
    run(6, true, "decimal", "state", &fixed);
    EXPECT_EQ(bytes("decimal/scalar_history.csv"), csv);
    EXPECT_EQ(bytes("decimal/state_last.bin"), archive);
    return;
  }
  if (test == ContinuationCheck::ScalarGap) {
    run(2, false, "gap", "state", &fixed);
    const auto first = bytes("gap/scalar_history.csv");
    auto disabled = fixed;
    disabled.scalars = false;
    run(3, true, "gap", "state", &disabled);
    ASSERT_EQ(bytes("gap/scalar_history.csv"), first);
    run(3, true, "gap", "state", &fixed);
    EXPECT_EQ(bytes("gap/scalar_history.csv"), first);
    run(4, true, "gap", "state", &fixed);
    EXPECT_TRUE(bytes("gap/scalar_history.csv").starts_with(first));
    EXPECT_EQ(rows("gap"), (std::vector<std::pair<int,double>>{{1,unit}, {2,2*unit}, {4,4*unit}}));
    stage("gap/state_004.bin", "gap_branch");
    run(4, true, "gap_branch", "state", &fixed);
    EXPECT_EQ(bytes("gap_branch/scalar_history.csv"), bytes("gap/scalar_history.csv"));
    return;
  }
  if (test == ContinuationCheck::StepBudget) {
    constexpr double h = 1./64;
    auto budget = fixed;
    budget.dt = h;
    budget.adaptive = true;
    budget.max_dt = 3*h/8;
    budget.increase_factor = 1.;
    budget.max_steps_multiplier = 2;
    run(2, false, "budget", "state", &budget);
    EXPECT_EQ(rows("budget"), (std::vector<std::pair<int,double>>{{1,h}, {2,11*h/8}, {3,7*h/4}, {4,2*h}}));
    stage("budget/state_001.bin", "budget_resume");
    run(2, true, "budget_resume", "state", &budget);
    EXPECT_EQ(bytes("budget_resume/scalar_history.csv"), bytes("budget/scalar_history.csv"));
    EXPECT_EQ(readPlanarMaterialRestart("budget_resume/state", fe_comm).history,
              readPlanarMaterialRestart("budget/state", fe_comm).history);

    budget.max_dt = h/4;
    EXPECT_THROW(run(2, false, "limited", "state", &budget), std::exception);
    stage("limited/state_003.bin", "limited_resume");
    EXPECT_THROW(run(2, true, "limited_resume", "state", &budget), std::exception);
    EXPECT_EQ(rows("limited_resume"), rows("limited"));
    EXPECT_FALSE(fs::exists("limited_resume/state_005.bin"));

    // A deliberately changed policy starts at absolute step 8 and gets three
    // more accepted intervals. Its next restart must remember that baseline.
    fixed.dt = h/8;
    run(8, false, "older", "state", &fixed);
    stage("older/state_008.bin", "rebased");
    budget.max_dt = 3*h/8;
    budget.max_steps_multiplier = 3;
    run(2, true, "rebased", "state", &budget);
    ASSERT_EQ(rows("rebased").back(), (std::pair<int,double>{11,2*h}));
    stage("rebased/state_009.bin", "rebased_resume");
    run(2, true, "rebased_resume", "state", &budget);
    EXPECT_EQ(rows("rebased_resume"), rows("rebased"));
    return;
  }
  if (test == ContinuationCheck::Scalars) {
    run(4, false, "series", "state", &fixed);
    const auto original = bytes("series/scalar_history.csv");
    const auto history = rows("series");
    ASSERT_EQ(history.size(), 4u);
    for (int i=0; i<4; ++i) EXPECT_EQ(history[i], (std::pair<int,double>{i+1, (i+1)*unit}));
    run(4, true, "series", "state", &fixed);
    EXPECT_EQ(bytes("series/scalar_history.csv"), original);
    stage("series/state_002.bin", "branch");
    run(4, true, "branch", "state", &fixed);
    EXPECT_EQ(bytes("branch/scalar_history.csv"), original);
    stage("series/state_002.bin", "series");
    run(2, true, "series", "state", &fixed);
    EXPECT_EQ(rows("series").size(), 2u);
    run(4, true, "series", "state", &fixed);
    run(4, true, "series", "state", &fixed);
    EXPECT_EQ(bytes("series/scalar_history.csv"), original);
    stage("series/state_002.bin", "wrong");
    if (root) std::ofstream("wrong/scalar_history.csv") << "step,time,other\n2,0.1,123\n";
    sync();
    const auto wrong = bytes("wrong/scalar_history.csv");
    EXPECT_THROW(run(4, true, "wrong", "state", &fixed), std::exception);
    EXPECT_EQ(bytes("wrong/scalar_history.csv"), wrong);
    auto disabled=fixed; disabled.scalars=false;
    run(4, true, "wrong", "state", &disabled);
    EXPECT_EQ(bytes("wrong/scalar_history.csv"), wrong);
    run(2, false, "disabled", "state", &disabled);
    stage("disabled/state_002.bin", "enabled");
    run(4, true, "enabled", "state", &fixed);
    ASSERT_EQ(rows("enabled").size(), 2u);
    EXPECT_EQ(rows("enabled").front().first, 3);
    return;
  }
  if (test == ContinuationCheck::Auxiliary) {
    run(1, false, "rcr", "state", &fixed);
    const auto last=bytes("rcr/state_last.bin"), archived=bytes("rcr/state_001.bin");
    const auto csv=bytes("rcr/scalar_history.csv");
    if (root) std::ofstream("outlet.vtp") << R"xml(<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian"><PolyData><Piece NumberOfPoints="2" NumberOfVerts="0" NumberOfLines="1" NumberOfStrips="0" NumberOfPolys="0"><Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">1 0 0 1 1 0</DataArray></Points><Lines><DataArray type="Int32" Name="connectivity" format="ascii">0 1</DataArray><DataArray type="Int32" Name="offsets" format="ascii">2</DataArray></Lines></Piece></PolyData></VTKFile>)xml";
    sync();
    auto rcr = fixed; rcr.rcr = true; rcr.resolve = true;
    run(2, false, "rcr", "state", &rcr);
    Parameters params; params.read_xml("solver.xml");
    auto sim = SimulationBuilder(params).build();
    const auto* aux = sim.fe_system->auxiliaryStateManagerIfPresent();
    bool found = false;
    if (aux) for (std::size_t i=0; i<aux->blockCount(); ++i) {
      const auto& block = aux->state().block(i);
      const auto values = block.committed();
      found |= std::find(values.begin(), values.end(), 1.) != values.end();
    }
    ASSERT_TRUE(svmp::FE::systems::collectiveAnyTrue(found, fe_comm));
    rcr.resolve = false;
    for (const bool resume : {false, true}) {
      rcr.interval = resume ? 0 : 1;
      try { run(2, resume, "rcr", "state", &rcr); ADD_FAILURE() << "accepted incomplete auxiliary persistence"; }
      catch (const std::exception& e) { EXPECT_NE(std::string_view(e.what()).find("auxiliary"), std::string_view::npos) << e.what(); }
      EXPECT_EQ(bytes("rcr/state_last.bin"), last);
      EXPECT_EQ(bytes("rcr/state_001.bin"), archived);
      EXPECT_EQ(bytes("rcr/scalar_history.csv"), csv);
      EXPECT_FALSE(fs::exists("rcr/state_002.bin"));
    }
    // The unsupported persistence boundary is independent of ordinary model setup.
    rcr.interval=0;
    try { run(1,false,"rcr_no_persistence","state",&rcr); }
    catch (const std::exception& error) {
      EXPECT_EQ(std::string_view(error.what()).find("restart auxiliary state"), std::string_view::npos) << error.what();
      EXPECT_EQ(std::string_view(error.what()).find("persist auxiliary state"), std::string_view::npos) << error.what();
    }
    EXPECT_FALSE(fs::exists("rcr_no_persistence/state_last.bin"));
    return;
  }
  auto adaptive=fixed;
  adaptive.dt=4*unit; adaptive.adaptive=true; adaptive.max_dt=8*unit;
  run(5, false, "adaptive", "state", &adaptive);
  stage("adaptive/state_001.bin", "seed");
  const auto first=readPlanarMaterialRestart("seed/state", fe_comm);
  EXPECT_EQ(first.next_dt, 8*unit);
  if (test == ContinuationCheck::Schedule) {
    auto twice=fixed; twice.dt=2*unit;
    auto bounded=adaptive; bounded.max_dt=2*unit;
    for (const auto& [name, config] : std::vector<std::pair<std::string,ContinuationDeck>>{
           {"same", adaptive}, {"fixed", twice}, {"bounded", bounded}}) {
      stage("adaptive/state_001.bin", name);
      run(5, true, name, "state", &config);
      const auto actual=rows(name);
      ASSERT_GE(actual.size(), 2u);
      EXPECT_EQ(actual[1].second-actual[0].second, name=="same" ? 8*unit : 2*unit);
      if (name=="same") EXPECT_EQ(readPlanarMaterialRestart("same/state", fe_comm).history,
                                  readPlanarMaterialRestart("adaptive/state", fe_comm).history);
    }
    run(8, false, "short", "state", &fixed);
    stage("short/state_008.bin", "extended");
    auto coarse=fixed; coarse.dt=4*unit;
    run(4, true, "extended", "state", &coarse);
    EXPECT_EQ(rows("extended").back(), (std::pair<int,double>{10,16*unit}));

    stage("short/state_001.bin", "floor");
    auto floored = adaptive;
    floored.dt=2*unit; floored.min_dt=3*unit;
    run(4,true,"floor","state",&floored);
    ASSERT_GE(rows("floor").size(), 2u);
    EXPECT_EQ(rows("floor")[1].second, 4*unit);

    stage("adaptive/state_001.bin", "tail");
    auto capped=bounded; capped.dt=6*unit+unit/128;
    run(1,true,"tail","state",&capped);
    const auto tail=rows("tail");
    ASSERT_EQ(tail.size(), 3u);
    EXPECT_EQ(tail[1].second, 6*unit);
    EXPECT_EQ(tail[2].second, 6*unit+unit/128);

    stage("adaptive/state_001.bin", "clipped");
    auto clipped=fixed; clipped.dt=3*unit;
    run(2,true,"clipped","state",&clipped);
    EXPECT_EQ(readPlanarMaterialRestart("clipped/state",fe_comm).next_dt, 3*unit);
    run(3,true,"clipped","state",&clipped);
    EXPECT_EQ(rows("clipped").back().second, 9*unit);
    return;
  }
  // Encode the legacy outer layout around a real four-cell mesh, field and history. Its two integrator words are the
  // two identity words of the deck's integrator: the scheme word and the radius.
  const auto& identity = std::get<std::vector<std::uint64_t>>(first.integrator);
  ASSERT_EQ(identity.size(), 2u);
  for (unsigned version : {1u,2u,3u}) {
    for (const bool bounded : {false,true}) {
      const auto name = "legacy"+std::to_string(version)+(bounded?"a":"f");
      stage("adaptive/state_001.bin", name);
      if (root) {
        std::vector<std::uint64_t> w{0x53564d5046525330ull+version, identity[0],
          identity[1], std::bit_cast<std::uint64_t>(first.density),
          std::bit_cast<std::uint64_t>(first.map_elapsed), std::bit_cast<std::uint64_t>(first.next_dt),
          1,first.maintenance_sequence,first.energy_sequence,first.energy_history_contiguous};
        for (const auto* part : {&first.geometry,&first.history,&first.background}) {
          w.push_back(part->size()); w.insert(w.end(),part->begin(),part->end());
        }
        const auto text = [&](const std::string& x) {w.push_back(x.size());w.insert(w.end(),x.begin(),x.end());};
        w.push_back(first.initial_wet_volume.size());
        for (const auto& [key,value] : first.initial_wet_volume) {text(key);w.push_back(std::bit_cast<std::uint64_t>(value));}
        if(version>1) text("../adaptive");
        w.push_back(0); w.push_back(svmp::FE::systems::planarMaterialWordDigest(w));
        std::ofstream out(fs::path(name)/"state_last.bin",std::ios::binary|std::ios::trunc);
        for(auto word:w) for(unsigned j=0;j<8;++j) out.put(static_cast<char>(word>>(j*8)));
      }
      sync();
      auto current=fixed;current.dt=2*unit;current.adaptive=bounded;current.max_dt=2*unit;
      run(4,true,name,"state",&current);
      const auto actual=rows(name);
      ASSERT_FALSE(actual.empty());
      auto second=std::find_if(actual.begin(),actual.end(),[](const auto& r){return r.first==2;});
      ASSERT_NE(second,actual.end()); EXPECT_EQ(second->second,6*unit);
      EXPECT_EQ(actual.front().first,version==1?2:1);
      run(5,true,name,"state",&current);
      EXPECT_EQ(rows(name).back().second,10*unit);
    }
  }
}

void checkCarriedFreeSurfaceOutput(std::string_view scheme, bool redistance, bool restart = false, bool driven = true,
                                   ContinuationCheck continuation = ContinuationCheck::None)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && FE_HAS_EIGEN)
  GTEST_SKIP() << "Requires the native Triangle3 mesh and Eigen";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  const auto comm = svmp::MeshComm::world();
  const bool root = comm.rank() == 0;
  if (comm.size() > 2) GTEST_SKIP() << "The test mesh has two cells";
#if !FE_HAS_FSILS
  if (comm.size() == 2) GTEST_SKIP() << "The two-rank deck uses FSILS";
#endif
  std::uint64_t id = std::chrono::steady_clock::now().time_since_epoch().count();
#if FE_HAS_MPI
  if (comm.is_parallel()) MPI_Bcast(&id, 1, MPI_UINT64_T, 0, comm.native());
#endif
  const auto temp = (comm.is_parallel() ? fs::current_path() : fs::temp_directory_path()) /
                    ("svmp_carried_step_" + std::to_string(id));
  fs::create_directories(temp);
  struct Cleanup {
    fs::path directory;
    bool owner;
    ~Cleanup() { if (owner) { std::error_code ec; fs::remove_all(directory, ec); } }
  } cleanup{temp, root};
  const ScopedCurrentPath cwd(temp);
  if (root && restart) {
    // The ordinary active-domain solve needs a fully wet cell for its aggregation roots.
    // The carried cases use a closed drop free of wall-contact events.
    std::ofstream("triangle.vtu") << R"xml(<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"><UnstructuredGrid>
<Piece NumberOfPoints="5" NumberOfCells="4">
<PointData><DataArray type="Float64" Name="phi" format="ascii">)xml"
      << (continuation == ContinuationCheck::OrdinaryPhaseClock ||
          continuation == ContinuationCheck::OrdinaryPhaseIntegrator ? "-.25 -.25 .25 .25 -.25"
                                                                     : ".25 .25 .25 .25 -.25")
      << R"xml(</DataArray></PointData>
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0 1 0 0 0 1 0 1 1 0 .5 .5 0</DataArray></Points>
<Cells><DataArray type="Int32" Name="connectivity" format="ascii">0 1 4 1 3 4 3 2 4 2 0 4</DataArray>
<DataArray type="Int32" Name="offsets" format="ascii">3 6 9 12</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">5 5 5 5</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>)xml";
  } else if (root) {
  std::ofstream("triangle.vtu") << R"xml(<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"><UnstructuredGrid>
<Piece NumberOfPoints="4" NumberOfCells="2">
<PointData><DataArray type="Float64" Name="phi" NumberOfComponents=")xml" << (redistance ? 1 : 2)
    << R"xml(" format="ascii">)xml" << (redistance ? "-.25 .75 .75 1.75" : "-.25 100 .75 101 .75 102 1.75 103")
    << R"xml(</DataArray></PointData>
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0 1 0 0 0 1 0 1 1 0</DataArray></Points>
<Cells><DataArray type="Int32" Name="connectivity" format="ascii">0 1 2 1 3 2</DataArray>
<DataArray type="Int32" Name="offsets" format="ascii">3 6</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">5 5</DataArray></Cells>
</Piece></UnstructuredGrid></VTKFile>)xml";
  }
  const auto run = [&](int steps, bool resume, std::string_view folder, std::string_view restart_prefix,
                       const ContinuationDeck* settings = nullptr) {
  if (root) {
  std::ofstream("solver.xml") << R"xml(<?xml version="1.0"?>
<svMultiPhysicsFile version="0.1"><GeneralSimulationParameters>
<Use_new_OOP_solver>true</Use_new_OOP_solver><Continue_previous_simulation>)xml" << (resume ? "true" : "false")
    << R"xml(</Continue_previous_simulation><Restart_file_name>)xml" << restart_prefix << R"xml(</Restart_file_name>
<Number_of_spatial_dimensions>2</Number_of_spatial_dimensions><Searched_file_name_to_trigger_stop>STOP_SIM</Searched_file_name_to_trigger_stop>
<Combine_time_series>true</Combine_time_series><Name_prefix_of_saved_VTK_files>result</Name_prefix_of_saved_VTK_files>
<Start_time>)xml" << (restart && !driven ? .01 : 0.) << R"xml(</Start_time>
<Start_saving_after_time_step>1</Start_saving_after_time_step><Increment_in_saving_restart_files>)xml" << (restart ? (driven ? 1 : 3) : 10000) << R"xml(</Increment_in_saving_restart_files>
<Convert_BIN_to_VTK_format>0</Convert_BIN_to_VTK_format><Verbose>0</Verbose><Warning>0</Warning><Debug>0</Debug>
<Number_of_time_steps>)xml" << steps << R"xml(</Number_of_time_steps><Time_step_size>0.002</Time_step_size>
<Transient_time_integration_scheme>)xml" << scheme << R"xml(</Transient_time_integration_scheme>
<Spectral_radius_of_infinite_time_step>0.5</Spectral_radius_of_infinite_time_step>
<Save_results_to_VTK_format>true</Save_results_to_VTK_format><Save_results_in_folder>)xml" << folder << R"xml(</Save_results_in_folder>
<Increment_in_saving_VTK_files>1</Increment_in_saving_VTK_files>
</GeneralSimulationParameters><Add_mesh name="triangle"><Mesh_file_path>triangle.vtu</Mesh_file_path></Add_mesh>
<Add_equation type="fluid"><Density>1</Density><Viscosity model="Constant"><Value>.01</Value></Viscosity>
<Force_x>)xml" << (restart && driven ? .25 : 0.) << R"xml(</Force_x>
<Module_options>jit=false</Module_options>
<LS type="GMRES"><Linear_algebra type=")xml" << (comm.is_parallel() ? "fsils" : "eigen") << R"xml("/></LS>
<Add_BC name="front"><Type>Free_surface</Type><Implementation>UnfittedLevelSet</Implementation>
<External_pressure>)xml" << (restart && driven ? 1.5 : 0.) << R"xml(</External_pressure>
<Level_set_field_name>phi</Level_set_field_name><Active_domain>LevelSetNegative</Active_domain>
<Generated_interface_domain_id>front</Generated_interface_domain_id><Carry_material_interface>true</Carry_material_interface>
</Add_BC>)xml" << (!restart && redistance ? "<Output type=\"Volume_integral\"><Volume>true</Volume></Output>" : "")
    << R"xml(</Add_equation><Add_equation type="level_set"><Level_set_field_name>phi</Level_set_field_name>
<Enable_interface_preserving_redistancing>)xml" << (redistance ? "true" : "false") << R"xml(</Enable_interface_preserving_redistancing>
)xml" << (!restart && !redistance ? "<Output type=\"Volume_integral\"><Volume>true</Volume></Output>" : "")
    << "</Add_equation></svMultiPhysicsFile>";
  }
#if FE_HAS_MPI
  if (comm.is_parallel()) MPI_Barrier(comm.native());
#endif
  if (root && settings) {
    tinyxml2::XMLDocument doc;
    if (doc.LoadFile("solver.xml") != tinyxml2::XML_SUCCESS) throw std::runtime_error("cannot read fixture XML");
    editContinuationDeck(doc, *settings);
    if (doc.SaveFile("solver.xml") != tinyxml2::XML_SUCCESS) throw std::runtime_error("cannot save fixture XML");
  }
#if FE_HAS_MPI
  if (comm.is_parallel()) MPI_Barrier(comm.native());
#endif
  using Driver = application::core::ApplicationDriver;
  Driver::run((temp/"solver.xml").string(), settings && settings->resolve ? Driver::RunMode::ResolveOnly : Driver::RunMode::Full);
  };
  if (continuation != ContinuationCheck::None) {
    checkCarriedContinuation(continuation, comm, run);
    return;
  }
  if (restart) {
    const auto initial_output = temp / (driven ? "results" : "original&water");
    const auto initial_xml_folder = driven ? "results" : "original&amp;water";
    ASSERT_NO_THROW(run(1, false, initial_xml_folder, "state"));
    ASSERT_TRUE(fs::exists(initial_output / "state_last.bin"));
    ASSERT_TRUE(fs::exists(initial_output / "state_001.bin"));
    if (!driven) {
      if (root) {
        fs::create_directories(temp / "new" / "output");
        fs::create_directory_symlink(temp / "new" / "output", temp / "continued");
        fs::copy_file(initial_output / "state_last.bin", initial_output / "damaged_last.bin");
        std::fstream file(initial_output / "damaged_last.bin", std::ios::in | std::ios::out | std::ios::binary);
        char first{};
        file.read(&first, 1);
        first ^= 1;
        file.seekp(0);
        file.write(&first, 1);
      }
      try {
        run(2, true, initial_xml_folder, "damaged");
        FAIL() << "resumed from a corrupted material checkpoint";
      } catch (const std::exception& error) {
        EXPECT_NE(std::string_view(error.what()).find("corrupt or incomplete material restart file"),
                  std::string_view::npos) << error.what();
      }
    }
    const auto resumed_folder = driven ? "results" : "continued";
    const auto input_prefix = driven ? std::string("state") : (temp / initial_xml_folder / "state").string();
    ASSERT_NO_THROW(run(2, true, resumed_folder, input_prefix));
    ASSERT_TRUE(fs::exists(initial_output / "state_002.bin"));
    ASSERT_NO_THROW(run(2, false, "continuous", "reference"));
    if (!root) return;
    const auto results = temp / resumed_folder;
    const auto pvd = results / "result.pvd";
    for (const auto& entry : {"result_001_material", "result_002_material"})
      EXPECT_TRUE(fileContains(pvd, entry));
    if (!driven) {
      tinyxml2::XMLDocument series;
      ASSERT_EQ(series.LoadFile(pvd.string().c_str()), tinyxml2::XML_SUCCESS);
      const auto* collection = series.RootElement()->FirstChildElement("Collection");
      ASSERT_NE(collection, nullptr);
      std::vector<double> frame_times;
      for (const auto* frame = collection->FirstChildElement("DataSet"); frame; frame = frame->NextSiblingElement("DataSet")) {
        ASSERT_NE(frame->Attribute("file"), nullptr);
        EXPECT_TRUE(fs::is_regular_file(results / frame->Attribute("file"))) << frame->Attribute("file");
        const auto time = frame->DoubleAttribute("timestep");
        if (frame_times.empty() || frame_times.back() != time) frame_times.push_back(time);
      }
      ASSERT_EQ(frame_times.size(), 2u);
      EXPECT_NEAR(frame_times[0], .012, 1.e-14);
      EXPECT_NEAR(frame_times[1], .014, 1.e-14);
    }
    double max_speed = 0;
    for (int rank = 0; rank < comm.size(); ++rank) {
      const auto suffix = (comm.is_parallel() ? "_p" + std::to_string(rank) : std::string{}) + ".vtu";
      const auto name = "result_002_material" + suffix;
      if (fileContains(temp / "continuous" / name, "NumberOfCells=\"0\"")) {
        EXPECT_TRUE(fileContains(results / name, "NumberOfCells=\"0\""));
        continue;
      }
      const auto control = svmp::MeshBase::load({.format="vtu", .path=(temp / "continuous" / name).string()});
      const auto resumed = svmp::MeshBase::load({.format="vtu", .path=(results / name).string()});
      ASSERT_EQ(control.X_ref().size(), resumed.X_ref().size());
      for (std::size_t i = 0; i < control.X_ref().size(); ++i)
        EXPECT_NEAR(resumed.X_ref()[i], control.X_ref()[i], 1.e-14);
      for (const auto& field : {"Velocity", "Pressure"}) {
        const auto old = control.field_handle(svmp::EntityKind::Vertex, field);
        const auto fresh = resumed.field_handle(svmp::EntityKind::Vertex, field);
        const auto* expected = control.field_data_as<double>(old);
        const auto* actual = resumed.field_data_as<double>(fresh);
        ASSERT_EQ(control.field_components(old), resumed.field_components(fresh));
        for (std::size_t i = 0; i < control.n_vertices() * control.field_components(old); ++i) {
          EXPECT_NEAR(actual[i], expected[i], 1.e-12);
          if (std::string_view(field) == "Velocity") max_speed = std::max(max_speed, std::abs(expected[i]));
        }
      }
    }
    if (driven) EXPECT_GT(max_speed, 1.e-5);
    else EXPECT_DOUBLE_EQ(max_speed, 0.);
    return;
  }
  testing::internal::CaptureStdout();
  EXPECT_NO_THROW(run(2, false, "results", "state"));
  const std::string captured = testing::internal::GetCapturedStdout();
  std::istringstream log(captured);
  std::string line;
  int transfers = 0;
  while (std::getline(log, line)) {
    if (line.find("diagnostic=material_component_transfer ") == std::string::npos) continue;
    EXPECT_NE(line.find(" source=0 target=0 "), std::string::npos);
    EXPECT_NE(line.find(" departure_area=0.03125 "), std::string::npos);
    EXPECT_NE(line.find(" arrival_area=0.03125 "), std::string::npos);
    ++transfers;
  }
  EXPECT_EQ(transfers, root ? (scheme == "GeneralizedAlpha" ? 4 : 2) : 0);
  if (!root) return;
  {
    // The carried material step stages the cut context itself, so an attempt's sample off its end state would have
    // no geometry: a run whose integrator issues its energy law at an interior stage evaluates no residual work and
    // says why once, at construction, and captures no stage (no reinstall at the candidate's provenance); a run whose
    // law samples the end state evaluates it at every step.
    std::istringstream records(captured);
    std::size_t unevaluated = 0, staged = 0, reinstalls = 0;
    for (std::string record; std::getline(records, record);) {
      if (record.find(" diagnostic=free_surface_residual_work_stage ") != std::string::npos) {
        using svmp::FE::test::lineFieldValue;
        const auto status = lineFieldValue(record, "status");
        if (status == "not_evaluated") {
          ++unevaluated;
          EXPECT_EQ(lineFieldValue(record, "scheme"), "GeneralizedAlpha");
          EXPECT_EQ(lineFieldValue(record, "reason"), "energy_law_sample_geometry_unavailable");
        }
        if (status == "staged") ++staged;
      }
      if (record.find(" diagnostic=cut_context_reinstall ") != std::string::npos &&
          svmp::FE::test::lineFieldValue(record, "provenance") == "accepted_step_maintenance_candidate")
        ++reinstalls;
    }
    EXPECT_EQ(reinstalls, 0u);
    if (scheme == "GeneralizedAlpha") {
      EXPECT_EQ(unevaluated, 1u);
      EXPECT_EQ(staged, 0u);
    } else {
      EXPECT_EQ(unevaluated, 0u);
      EXPECT_EQ(staged, 2u);
    }
  }
  const auto output = temp / "results";
  bool checked_distance = false;
  std::size_t wet_cells = 0;
  for (int rank = 0; rank < comm.size(); ++rank) {
    const auto suffix = (comm.is_parallel() ? "_p" + std::to_string(rank) : std::string{}) + ".vtu";
    const auto frame = svmp::MeshBase::load({.format="vtu", .path=(output / ("result_002" + suffix)).string()});
    const auto phi_handle = frame.field_handle(svmp::EntityKind::Vertex, "phi");
    const auto* phi = frame.field_data_as<double>(phi_handle);
    ASSERT_NE(phi, nullptr);
    const auto components = frame.field_components(phi_handle);
    ASSERT_EQ(components, redistance ? 1u : 2u);
    for (std::size_t i = 0; i < frame.n_vertices(); ++i) {
      const double x = frame.X_ref()[i * frame.dim()], y = frame.X_ref()[i * frame.dim() + 1];
      EXPECT_NEAR(phi[i * components], (x + y - .25) / std::sqrt(2.), 1.e-13);
      if (!redistance)
        EXPECT_DOUBLE_EQ(phi[i * components + 1], 100. + x + 2. * y);
      if (x == 0. && y == 0.) {
        checked_distance = true;
      }
    }
    const auto piece = output / ("result_002_material" + suffix);
    ASSERT_TRUE(fs::exists(piece));
    if (fileContains(piece, "NumberOfCells=\"0\"")) {
      for (const auto& name : {"Velocity", "Pressure", "BackgroundCellID", "MaterialRegionID", "MaterialComponentID",
                               "GlobalCellID", "GlobalVertexID"})
        EXPECT_TRUE(fileContains(piece, std::string("Name=\"") + name + "\"")) << name;
      continue;
    }
    const auto material = svmp::MeshBase::load({.format="vtu", .path=piece.string()});
    wet_cells += material.n_cells();
    ASSERT_EQ(material.n_cells(), 1u);
    ASSERT_EQ(material.n_vertices(), 3u);
    const auto& x = material.X_ref();
    const auto dim = static_cast<std::size_t>(material.dim());
    const double area = .5 * std::abs((x[dim]-x[0]) * (x[2*dim+1]-x[1]) -
                                      (x[dim+1]-x[1]) * (x[2*dim]-x[0]));
    EXPECT_NEAR(area, .03125, 1.e-14);
    for (const auto& name : {"Pressure", "Velocity"}) {
      ASSERT_TRUE(material.has_field(svmp::EntityKind::Vertex, name));
      const auto handle = material.field_handle(svmp::EntityKind::Vertex, name);
      const auto* values = material.field_data_as<double>(handle);
      ASSERT_NE(values, nullptr);
      for (std::size_t i = 0; i < 3 * material.field_components(handle); ++i)
        EXPECT_DOUBLE_EQ(values[i], 0.);
    }
    EXPECT_TRUE(material.has_field(svmp::EntityKind::Volume, "BackgroundCellID"));
    ASSERT_TRUE(material.has_field(svmp::EntityKind::Volume, "MaterialComponentID"));
    const auto component = material.field_handle(svmp::EntityKind::Volume, "MaterialComponentID");
    EXPECT_EQ(material.field_data_as<std::int64_t>(component)[0], 0);
  }
  EXPECT_TRUE(checked_distance);
  EXPECT_EQ(wet_cells, 1u);
  const auto listed = comm.is_parallel() ? "result_002_material.pvtu" : "result_002_material.vtu";
  EXPECT_TRUE(fileContains(output / "result.pvd", listed));
#endif
}

TEST(OpenVesselExamples, CarriedFreeSurfaceAdvancesARealXmlDeckToItsFirstOutputs)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", true);
}

TEST(OpenVesselExamples, CarriedFreeSurfaceBackwardEulerMeasuresWorkOnItsOwnLayout)
{
  checkCarriedFreeSurfaceOutput("BackwardEuler", false);
}

TEST(OpenVesselExamples, CarriedFreeSurfaceRestartsFromTheAcceptedGeneralizedAlphaStep)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", true, true);
}

TEST(OpenVesselExamples, CarriedFreeSurfaceRestartsBackwardEulerWithRedistancingOff)
{
  checkCarriedFreeSurfaceOutput("BackwardEuler", false, true);
}

TEST(OpenVesselExamples, QuiescentCarriedFreeSurfaceRestoresItsOutputHistory)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", true, true, false);
}

TEST(OpenVesselExamples, CarriedRestartRetainsAcceptedScalarHistory)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::Scalars);
}

TEST(OpenVesselExamples, CarriedRestartUsesTheRequestedPhysicalSchedule)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::Schedule);
}

TEST(OpenVesselExamples, CarriedRestartReadsLegacyScalarAndSchedule)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::Legacy);
}

TEST(OpenVesselExamples, CarriedRestartRefusesUnencodedRcrState)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::Auxiliary);
}

TEST(OpenVesselExamples, CarriedRestartUsesOneTerminalClockForDecimalSteps)
{
  for (const auto* scheme : {"BackwardEuler", "GeneralizedAlpha"}) {
    SCOPED_TRACE(scheme);
    checkCarriedFreeSurfaceOutput(scheme, false, true, true, ContinuationCheck::DecimalClock);
  }
}

TEST(OpenVesselExamples, OrdinaryConservativePhasePublishesItsClippedAdaptiveInterval)
{
  checkCarriedFreeSurfaceOutput("BackwardEuler", false, true, true, ContinuationCheck::OrdinaryPhaseClock);
}

TEST(OpenVesselExamples, DisabledLegacyScalarNoOpLeavesAnUnreadableHistoryAlone)
{
  checkCarriedFreeSurfaceOutput("BackwardEuler", false, true, true, ContinuationCheck::DisabledLegacyNoOp);
}

TEST(OpenVesselExamples, OrdinaryConservativePhaseRefusesAnIntegratorWithoutAnObservedEnd)
{
  checkCarriedFreeSurfaceOutput("BackwardEuler", false, true, true, ContinuationCheck::OrdinaryPhaseIntegrator);
}

TEST(OpenVesselExamples, MaterialCheckpointResumesOnlyUnderItsRecordedIntegrator)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::IntegratorIdentity);
}

TEST(OpenVesselExamples, CarriedRestartReopensAnAbsoluteTerminalEpochAfterDecimalRebase)
{
  for (const auto* scheme : {"BackwardEuler", "GeneralizedAlpha"}) {
    SCOPED_TRACE(scheme);
    checkCarriedFreeSurfaceOutput(scheme, false, true, true, ContinuationCheck::RebasedClock);
  }
}

TEST(OpenVesselExamples, CarriedRestartKeepsOnlyItsRecordedPrefixThroughDisabledRewinds)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::RewoundScalarGap);
}

TEST(OpenVesselExamples, CarriedRestartPreservesScalarRowsAcrossAnOutputGap)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::ScalarGap);
}

TEST(OpenVesselExamples, CarriedRestartRetainsThePhysicalStepBudget)
{
  checkCarriedFreeSurfaceOutput("GeneralizedAlpha", false, true, true, ContinuationCheck::StepBudget);
}

TEST(OpenVesselExamples, LegacyMaterialCheckpointResolvesFramesFromItsConfiguredPrefix)
{
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto temp = fs::temp_directory_path() / ("svmp_v2_output_" + std::to_string(stamp));
  ASSERT_TRUE(fs::create_directory(temp));
  struct Cleanup {
    fs::path directory;
    ~Cleanup() { std::error_code ec; fs::remove_all(directory, ec); }
  } cleanup{temp};
  const auto archive = temp / "deep" / "archive";
  fs::create_directories(archive);
  fs::create_directory_symlink(archive, temp / "alias");
  fs::create_directory(temp / "first");
  fs::create_directory(temp / "deep" / "first");
  fs::create_directory(temp / "continued");
  std::ofstream(temp / "first" / "old.vtu") << "original";
  std::ofstream(temp / "deep" / "first" / "old.vtu") << "different file";
  std::ofstream(temp / "deep" / "first" / "physical.vtu") << "canonical V2 writer";

  // V2 wrote the frame directory relative to the configured checkpoint prefix.
  constexpr std::uint64_t one = 0x3ff0000000000000ull;
  std::vector<std::uint64_t> words{0x53564d5046525332ull, 0, one, one, one, one, 1, 0, 0, 0,
                                   1, 1, 1, 1, 1, 1, // one word in each of the three physics/geometry sections
                                   0};                // no initial wet-volume records
  const auto append_string = [&](std::string_view text) {
    words.push_back(text.size());
    words.insert(words.end(), text.begin(), text.end());
  };
  append_string("../first");
  words.push_back(2);
  for (const auto file : {"old.vtu", "physical.vtu"}) {
    words.insert(words.end(), {one, 0});
    append_string(file);
  }
  words.push_back(svmp::FE::systems::planarMaterialWordDigest(words));
  {
    std::ofstream out(archive / "state_last.bin", std::ios::binary);
    for (const auto word : words)
      for (unsigned byte = 0; byte < 8; ++byte) out.put(static_cast<char>(word >> (8 * byte)));
    ASSERT_TRUE(out.good());
  }

  const auto prefix = temp / "alias" / "state";
  const svmp::FE::systems::CollectiveCommunicator comm;
  auto state = application::core::readPlanarMaterialRestart(prefix, comm);
  application::core::VtkTimeSeriesCollection series{temp / "continued" / "result.pvd", {}};
  EXPECT_EQ(application::core::restoreMaterialOutputCollection(series, state, prefix, comm), 0u);
  ASSERT_EQ(series.entries.size(), 2u);
  EXPECT_TRUE(fs::equivalent(series.pvd_path.parent_path() / series.entries[0].file, temp / "first" / "old.vtu"));
  EXPECT_TRUE(fs::equivalent(series.pvd_path.parent_path() / series.entries[1].file,
                             temp / "deep" / "first" / "physical.vtu"));

  // Both relocation candidates exist. Only the physical CSV belongs to the accepted step.
  std::ofstream(temp/"first"/"scalar_history.csv") << "step,time,mass\n1,0.75,10\n";
  std::ofstream(temp/"deep"/"first"/"scalar_history.csv") << "step,time,mass\n1,0.5,3.2500\n2,0.75,7\n";
  bool new_segment = true;
  const auto csv = application::core::restoreMaterialScalarHistory(temp/"continued"/"scalar_history.csv",
      "step,time,mass\n", state, prefix, .5, comm, new_segment);
  EXPECT_FALSE(new_segment);
  EXPECT_EQ(csv, "step,time,mass\n1,0.5,3.2500\n");

  // Relocated V2 packets can have three compatible but different prefixes.
  const auto lexical = temp/"first"/"scalar_history.csv";
  const auto physical = temp/"deep"/"first"/"scalar_history.csv";
  const auto destination = temp/"continued"/"scalar_history.csv";
  const std::string header = "step,time,mass\n";
  const auto one_row = header + "1,0.125,2.5000\n";
  const auto two_rows = one_row + "2,0.25,4\n";
  const auto full = two_rows + "3,0.5,3.2500\n";
  auto scalar_state = state;
  scalar_state.accepted_step = 3;
  const auto restore = [&] {
    return application::core::restoreMaterialScalarHistory(destination, header, scalar_state, prefix, .5, comm, new_segment);
  };
  std::ofstream(lexical, std::ios::binary) << header;
  std::ofstream(physical, std::ios::binary) << full;
  std::ofstream(destination, std::ios::binary) << one_row;
  EXPECT_EQ(restore(), full);
  std::ofstream(lexical, std::ios::binary) << one_row;
  std::ofstream(physical, std::ios::binary) << two_rows;
  std::ofstream(destination, std::ios::binary) << full;
  EXPECT_EQ(restore(), full);
  std::ofstream(destination, std::ios::binary) << header;
  EXPECT_EQ(restore(), two_rows);
  const auto legacy_prefix = application::core::retainMaterialScalarHistory(destination, scalar_state, prefix, .5, comm);
  ASSERT_TRUE(legacy_prefix.bytes);
  EXPECT_EQ(*legacy_prefix.bytes, two_rows);
  EXPECT_EQ(legacy_prefix.endpoint.step, 2);
  EXPECT_EQ(legacy_prefix.endpoint.time, .25);

  // An accepted endpoint with missing rows can still improve. A competing file
  // with every row but the wrong checkpoint time cannot displace a valid source.
  const std::string sparse = one_row + "3,0.5,93\n";
  std::ofstream(lexical, std::ios::binary) << sparse;
  std::ofstream(physical, std::ios::binary) << full;
  EXPECT_EQ(restore(), full);
  std::ofstream(lexical, std::ios::binary) << two_rows << "3,0.51,93\n";
  std::ofstream(destination, std::ios::binary) << one_row;
  EXPECT_EQ(restore(), full);

  const std::string preferred = two_rows + "3,0.5,30.2500\n";
  std::ofstream(lexical, std::ios::binary) << preferred;
  makeScalarHistoryUnreadable(physical);
  EXPECT_NO_THROW(EXPECT_EQ(restore(), preferred));
  std::ofstream(destination, std::ios::binary) << "step,time,other\n";
  EXPECT_THROW(restore(), std::invalid_argument);
  fs::remove(destination);
  makeScalarHistoryUnreadable(destination);
  const auto retain = [&] {
    return application::core::retainMaterialScalarHistory(destination, scalar_state, prefix, .5, comm);
  };
  EXPECT_NO_THROW(EXPECT_EQ(retain().bytes, preferred));
  // With observations still missing, the unreadable candidate is relevant.
  std::ofstream(lexical, std::ios::binary) << sparse;
  EXPECT_THROW(retain(), std::exception);
  fs::remove(physical);
  fs::remove(destination);

  state.output_directory = temp / "deep" / "first";
  application::core::writePlanarMaterialRestart(prefix, true, state, comm);
  const auto current = application::core::readPlanarMaterialRestart(prefix, comm);
  EXPECT_EQ(application::core::restoreMaterialOutputCollection(series, current, prefix, comm), 0u);
  ASSERT_EQ(series.entries.size(), 2u);
  EXPECT_TRUE(fs::equivalent(series.pvd_path.parent_path() / series.entries[0].file,
                             temp / "deep" / "first" / "old.vtu"));
}

TEST(OpenVesselExamples,
     CarriedRestartRoundTripsBudgetOriginsAndRecoversDisabledScalarHistory)
{
  using namespace application::core;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto temp = fs::temp_directory_path() / ("svmp_carried_budget_" + std::to_string(stamp));
  ASSERT_TRUE(fs::create_directory(temp));
  struct Cleanup {
    fs::path directory;
    ~Cleanup() { std::error_code ec; fs::remove_all(directory, ec); }
  } cleanup{temp};
  const auto prefix = temp/"state", csv = temp/"scalar_history.csv";
  PlanarMaterialRestart s;
  s.integrator = PlanarMaterialRestartTwoWordIntegrator{1, 1.};
  s.density = 1.;
  s.map_elapsed = s.next_dt = .125;
  s.accepted_step = 7;
  s.geometry = {1}; s.history = {2}; s.background = {3};
  s.policy = PlanarMaterialRestartPolicy{.25, .875, "fixed", PlanarMaterialScheduleOrigin{3, .5}};
  writePlanarMaterialRestart(prefix, true, s, {});
  const auto saved = readPlanarMaterialRestart(prefix, {});
  ASSERT_TRUE(saved.policy && saved.policy->budget_origin);
  EXPECT_EQ(saved.policy->budget_origin->step, 3);
  EXPECT_EQ(saved.policy->budget_origin->time, .5);
  const std::string header = "step,time,mass\n", rows = header + "1,0.125,2.000\n2,0.25,3.2500\n";
  std::ofstream(csv, std::ios::binary) << rows << "8,1,9\n";
  bool new_segment = true;
  EXPECT_EQ(restoreMaterialScalarHistory(csv, header, saved, prefix, .875, {}, new_segment), rows);
  EXPECT_FALSE(new_segment);
  for (const auto invalid : {PlanarMaterialScheduleOrigin{-1, .2}, PlanarMaterialScheduleOrigin{8, .5},
                             PlanarMaterialScheduleOrigin{3, .875}}) {
    s.policy->budget_origin = invalid;
    EXPECT_THROW(writePlanarMaterialRestart(prefix, true, s, {}), std::invalid_argument);
    EXPECT_EQ(readPlanarMaterialRestart(prefix, {}).policy->budget_origin->step, 3);
  }
  // V4 stored the controller and nominal interval without an allowance origin.
  s.policy->budget_origin.reset();
  writePlanarMaterialRestart(prefix, true, s, {});
  const auto previous = readPlanarMaterialRestart(prefix, {});
  ASSERT_TRUE(previous.policy);
  EXPECT_FALSE(previous.policy->budget_origin);
  EXPECT_EQ(previous.policy->nominal_dt, s.policy->nominal_dt);

  constexpr double h = 1./64;
  const std::string recorded = header + "1,0.015625,2.000\n2,0.03125,3.2500\n";
  s.accepted_step = 2;
  s.policy->accepted_time = 2*h;
  s.scalar_history = recorded;
  for (const bool v5 : {false, true}) {
    if (v5) s.policy->budget_origin = PlanarMaterialScheduleOrigin{0, 0};
    writePlanarMaterialRestart(prefix, true, s, {});
    const auto parent = readPlanarMaterialRestart(prefix, {});
    // V4 and V5 hold the accepted writer prefix without a separate cutoff.
    ASSERT_FALSE(parent.scalar_endpoint);
    const auto inherited = retainMaterialScalarHistory(csv, parent, prefix, 2*h, {});
    EXPECT_EQ(inherited.endpoint.step, 2);
    EXPECT_EQ(inherited.endpoint.time, 2*h);
    EXPECT_EQ(inherited.bytes, s.scalar_history);
    for (const double time : {3*h, 4*h}) {
      auto off = parent;
      off.accepted_step = 3;
      off.policy->accepted_time = time;
      off.policy->budget_origin = PlanarMaterialScheduleOrigin{2, 2*h};
      off.scalar_endpoint = inherited.endpoint;
      off.scalar_history = inherited.bytes;
      std::ofstream(csv, std::ios::binary) << recorded << "3,0.046875,999.25\n4,0.0625,-28\n";
      writePlanarMaterialRestart(temp/"disabled", true, off, {});
      auto resumed = readPlanarMaterialRestart(temp/"disabled", {});
      ASSERT_TRUE(resumed.scalar_endpoint);
      EXPECT_EQ(resumed.scalar_endpoint->step, 2);
      EXPECT_EQ(restoreMaterialScalarHistory(csv, header, resumed, temp/"disabled", time, {}, new_segment), recorded);
      EXPECT_FALSE(new_segment);
      resumed.scalar_endpoint->time = h;
      EXPECT_THROW(writePlanarMaterialRestart(temp/"disabled", true, resumed, {}), std::invalid_argument);
    }
  }
}

// The carried decks record zero integrals, so the record's channel and side order is pinned here: each
// channel's integrals are its departure, then its arrival, and the channels are x, then y.
TEST(OpenVesselExamples, MaterialComponentBalanceRecordPrintsEachChannelsDepartureAndArrival)
{
  svmp::FE::systems::PlanarMaterialFieldBalance interval;
  interval.start_time = .5;
  interval.end_time = .75;
  interval.map_elapsed = .25;
  interval.geometry.transfers[{3, 4}] = {};
  interval.integrals[{3, 4}] = {{1., 2.}, {3., 4.}};
  testing::internal::CaptureStdout();
  application::core::logPlanarMaterialComponentBalances("drops", 7, std::span(&interval, 1));
  std::istringstream log(testing::internal::GetCapturedStdout());
  std::string line;
  int transfers = 0;
  while (std::getline(log, line)) {
    if (line.find("diagnostic=material_component_transfer ") == std::string::npos) continue;
    EXPECT_NE(line.find(" domain='drops' step=7 start_time=0.5 end_time=0.75 map_elapsed=0.25 source=3 target=4 "),
              std::string::npos) << line;
    EXPECT_NE(line.find(" departure_momentum_x=1 departure_momentum_y=3 arrival_momentum_x=2 arrival_momentum_y=4"),
              std::string::npos) << line;
    ++transfers;
  }
  EXPECT_EQ(transfers, 1);
}

TEST(OpenVesselExamples, MaterialRestartFileWordsKeepTheirBytes)
{
  using namespace application::core;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto temp = fs::temp_directory_path() / ("svmp_restart_words_" + std::to_string(stamp));
  ASSERT_TRUE(fs::create_directory(temp));
  struct Cleanup {
    fs::path directory;
    ~Cleanup() { std::error_code ec; fs::remove_all(directory, ec); }
  } cleanup{temp};
  const auto prefix = temp/"state";
  PlanarMaterialRestart s;
  s.integrator = PlanarMaterialRestartTwoWordIntegrator{2, .5};
  s.density = 998.25;
  s.map_elapsed = .375;
  s.next_dt = .125;
  s.accepted_step = 3;
  s.geometry = {11, 12};
  s.history = {21, 22, 23};
  s.background = {31};
  s.initial_wet_volume = {{"7", 2.5}};
  s.maintenance_sequence = 4;
  s.energy_sequence = 5;
  s.energy_history_contiguous = true;
  s.output_directory = temp/"frames";
  s.outputs = {{.5, "a.vtu", 1}};
  s.policy = PlanarMaterialRestartPolicy{.25, .75, "fixed", PlanarMaterialScheduleOrigin{2, .5}};
  s.scalar_history = "step,time,m\n1,0.25,2\n2,0.5,3.25\n";
  s.scalar_endpoint = PlanarMaterialStepTime{2, .5};
  writePlanarMaterialRestart(prefix, true, s, {});

  std::ifstream in(prefix.string() + "_last.bin", std::ios::binary);
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  ASSERT_EQ(bytes.size() % 8, 0u);
  std::vector<std::uint64_t> words(bytes.size() / 8);
  for (std::size_t i = 0; i < bytes.size(); ++i)
    words[i / 8] |= static_cast<std::uint64_t>(bytes[i]) << (8 * (i % 8));
  // Every word encode() writes, the last being the restart digest.
  const std::vector<std::uint64_t> expected{
      0x53564d5046525336ull, 2, 0x3fe0000000000000ull, 0x408f320000000000ull, 0x3fd8000000000000ull,
      0x3fc0000000000000ull, 3, 4, 5, 1,                       // format V6, scheme, reals, step, sequences, flag
      2, 11, 12, 3, 21, 22, 23, 1, 31,                         // geometry, history and background blocks
      1, 1, 0x37, 0x4004000000000000ull,                        // one initial volume: key "7", 2.5
      6, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x73,                  // output directory "frames"
      1, 0x3fe0000000000000ull, 1, 5, 0x61, 0x2e, 0x76, 0x74, 0x75, // one output: 0.5, part 1, "a.vtu"
      0x3fd0000000000000ull, 0x3fe8000000000000ull, 5, 0x66, 0x69, 0x78, 0x65, 0x64, // policy, "fixed"
      1, 32, 0x6d69742c70657473ull, 0x2e302c310a6d2c65ull, 0x302c320a322c3532ull,
      0x0a35322e332c352eull,                                    // scalar history bytes
      2, 0x3fe0000000000000ull, 2, 0x3fe0000000000000ull,      // budget origin, scalar endpoint
      0xc734d29545d6dd8cull};                                   // restart digest
  ASSERT_EQ(words.size(), expected.size());
  for (std::size_t i = 0; i < words.size(); ++i)
    EXPECT_EQ(words[i], expected[i]) << "word " << i;
}

// V7 holds the identity words FE/TimeStepping issues where V1-V6 held two integrator words: the format word, the
// counted identity words, then every word of V6 from the density on, and its digest.  A V7 record holds every section
// of V6; a record read from an earlier file keeps its two words and is written back in its own format, byte for byte.
TEST(OpenVesselExamples, MaterialRestartFileWordsHoldTheIntegratorIdentityWords)
{
  using namespace application::core;
  namespace ts = svmp::FE::timestepping;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto temp = fs::temp_directory_path() / ("svmp_restart_identity_" + std::to_string(stamp));
  ASSERT_TRUE(fs::create_directory(temp));
  struct Cleanup {
    fs::path directory;
    ~Cleanup() { std::error_code ec; fs::remove_all(directory, ec); }
  } cleanup{temp};
  const auto prefix = temp/"state";
  const auto words = [&] {
    std::ifstream in(prefix.string() + "_last.bin", std::ios::binary);
    const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<std::uint64_t> out(bytes.size() / 8);
    for (std::size_t i = 0; i < bytes.size(); ++i) out[i / 8] |= static_cast<std::uint64_t>(bytes[i]) << (8 * (i % 8));
    return out;
  };
  const auto refusal = [&](const PlanarMaterialRestart& record) -> std::string {
    try {
      writePlanarMaterialRestart(prefix, true, record, {});
    } catch (const std::invalid_argument& error) {
      return error.what();
    }
    return "written";
  };
  // The record of MaterialRestartFileWordsKeepTheirBytes.
  PlanarMaterialRestart s;
  s.integrator = PlanarMaterialRestartTwoWordIntegrator{2, .5};
  s.density = 998.25;
  s.map_elapsed = .375;
  s.next_dt = .125;
  s.accepted_step = 3;
  s.geometry = {11, 12};
  s.history = {21, 22, 23};
  s.background = {31};
  s.initial_wet_volume = {{"7", 2.5}};
  s.maintenance_sequence = 4;
  s.energy_sequence = 5;
  s.energy_history_contiguous = true;
  s.output_directory = temp/"frames";
  s.outputs = {{.5, "a.vtu", 1}};
  s.policy = PlanarMaterialRestartPolicy{.25, .75, "fixed", PlanarMaterialScheduleOrigin{2, .5}};
  s.scalar_history = "step,time,m\n1,0.25,2\n2,0.5,3.25\n";
  s.scalar_endpoint = PlanarMaterialStepTime{2, .5};
  writePlanarMaterialRestart(prefix, true, s, {});
  const auto v6 = words();
  ASSERT_GT(v6.size(), 4u);
  EXPECT_EQ(v6.front(), 0x53564d5046525336ull);
  // Read back, a V6 record keeps its two words and writes the same bytes (its frame directory, read relative to the
  // prefix, is given back as written).
  auto read6 = readPlanarMaterialRestart(prefix, {});
  ASSERT_TRUE(std::holds_alternative<PlanarMaterialRestartTwoWordIntegrator>(read6.integrator));
  EXPECT_EQ(std::get<PlanarMaterialRestartTwoWordIntegrator>(read6.integrator).scheme, 2u);
  EXPECT_EQ(std::get<PlanarMaterialRestartTwoWordIntegrator>(read6.integrator).spectral_radius, .5);
  read6.output_directory = s.output_directory;
  writePlanarMaterialRestart(prefix, true, read6, {});
  EXPECT_EQ(words(), v6);

  // The identity words of scheme word 4 with a radius of 0.5, then V6's words from the density on.
  s.integrator = std::vector<std::uint64_t>{4, 0x3fe0000000000000ull};
  writePlanarMaterialRestart(prefix, true, s, {});
  std::vector<std::uint64_t> expected{0x53564d5046525337ull, 2, 4, 0x3fe0000000000000ull};
  expected.insert(expected.end(), v6.begin() + 3, v6.end() - 1);
  expected.push_back(0x03a2e378071e671full);                // restart digest
  const auto v7 = words();
  ASSERT_EQ(v7.size(), expected.size());
  for (std::size_t i = 0; i < v7.size(); ++i)
    EXPECT_EQ(v7[i], expected[i]) << "word " << i;
  auto read7 = readPlanarMaterialRestart(prefix, {});
  EXPECT_EQ(std::get<std::vector<std::uint64_t>>(read7.integrator), (std::vector<std::uint64_t>{4, 0x3fe0000000000000ull}));
  EXPECT_EQ(read7.scalar_history, s.scalar_history);
  ASSERT_TRUE(read7.scalar_endpoint);
  EXPECT_EQ(read7.scalar_endpoint->step, 2);
  read7.output_directory = s.output_directory;
  writePlanarMaterialRestart(prefix, true, read7, {});
  EXPECT_EQ(words(), v7);

  // A V7 record holds every section of V6 and at least the scheme word; a format past V7 is not read.
  const std::string sections = "material restart identity words require the schedule, step budget origin and "
                               "retained scalar endpoint";
  auto partial = s;
  partial.scalar_endpoint.reset();
  partial.scalar_history.reset();
  EXPECT_EQ(refusal(partial), sections);
  partial = s;
  partial.policy->budget_origin.reset();
  EXPECT_EQ(refusal(partial), sections);
  partial = s;
  partial.integrator = std::vector<std::uint64_t>{};
  EXPECT_EQ(refusal(partial), "invalid accepted material restart state");
  EXPECT_EQ(words(), v7);
  auto later = v7;
  later.front() = 0x53564d5046525338ull;
  later.back() = svmp::FE::systems::planarMaterialWordDigest(std::span(later).first(later.size() - 1));
  {
    std::ofstream out(prefix.string() + "_last.bin", std::ios::binary | std::ios::trunc);
    for (const auto word : later)
      for (unsigned byte = 0; byte < 8; ++byte) out.put(static_cast<char>(word >> (8 * byte)));
  }
  try {
    (void)readPlanarMaterialRestart(prefix, {});
    ADD_FAILURE() << "read a format past V7";
  } catch (const std::invalid_argument& error) {
    EXPECT_STREQ(error.what(), "unrecognized material restart format");
  }

  // The identity words identify every scheme; the two words of an earlier file still decide through the two-word
  // comparison, which identifies only the schemes whose identity is at most a spectral radius.
  ts::TimeLoopOptions alpha;
  alpha.scheme = ts::SchemeKind::GeneralizedAlpha;
  alpha.generalized_alpha_rho_inf = .5;
  ts::TimeLoopOptions theta;
  theta.scheme = ts::SchemeKind::ThetaMethod;
  theta.theta = .75;
  ts::TimeLoopOptions euler;
  euler.scheme = ts::SchemeKind::BackwardEuler;
  auto other_radius = alpha;
  other_radius.generalized_alpha_rho_inf = .25;
  auto other_theta = theta;
  other_theta.theta = .5;
  EXPECT_TRUE(materialRestartIntegratorMatches(read7, alpha));
  EXPECT_FALSE(materialRestartIntegratorMatches(read7, other_radius));
  EXPECT_FALSE(materialRestartIntegratorMatches(read7, euler));
  PlanarMaterialRestart record;
  record.integrator = ts::integratorIdentityWords(theta);
  EXPECT_TRUE(materialRestartIntegratorMatches(record, theta));
  EXPECT_FALSE(materialRestartIntegratorMatches(record, other_theta));
  record.integrator = ts::integratorIdentityWords(euler);
  EXPECT_TRUE(materialRestartIntegratorMatches(record, euler));
  EXPECT_FALSE(materialRestartIntegratorMatches(record, alpha));
  record.integrator = PlanarMaterialRestartTwoWordIntegrator{4, .5};
  EXPECT_TRUE(materialRestartIntegratorMatches(record, alpha));
  EXPECT_FALSE(materialRestartIntegratorMatches(record, other_radius));
  record.integrator = PlanarMaterialRestartTwoWordIntegrator{0, .25};
  EXPECT_TRUE(materialRestartIntegratorMatches(record, euler));
  EXPECT_FALSE(materialRestartIntegratorMatches(record, alpha));
  record.integrator = PlanarMaterialRestartTwoWordIntegrator{2, .75};
  EXPECT_FALSE(materialRestartIntegratorMatches(record, theta));
}

TEST(OpenVesselExamples,
     SimulationDependencyPreflightResolvesTwoFluidMaterialInterfaceInEitherOrder)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  for (const bool level_set_first : {true, false}) {
    SCOPED_TRACE(level_set_first ? "level_set_then_fluid"
                                 : "fluid_then_level_set");
    Parameters parameters;
    appendTwoFluidMaterialInterfaceEquations(
        parameters, level_set_first);

    auto mesh = makeTranslatorTriangleMesh();
    application::core::SimulationComponents components;
    components.primary_mesh_name = "triangle";
    components.primary_mesh = mesh;
    components.meshes.emplace("triangle", mesh);
    components.fe_system =
        std::make_unique<svmp::FE::systems::FESystem>(mesh);

    ASSERT_NO_THROW(
        application::core::detail::
            preflightAndPreRegisterPhysicsModuleDependencies(
                parameters, components));
    ASSERT_EQ(
        components.resolved_level_set_equations_by_input_index.size(),
        parameters.equation_parameters.size());
    const std::size_t level_set_index = level_set_first ? 0u : 1u;
    const std::size_t fluid_index = level_set_first ? 1u : 0u;
    ASSERT_TRUE(
        components.resolved_level_set_equations_by_input_index[level_set_index]);
    EXPECT_FALSE(
        components.resolved_level_set_equations_by_input_index[fluid_index]);
    EXPECT_EQ(components.fe_system->registeredFieldCount(), 6u);
    ASSERT_EQ(
        components.fe_system
            ->materialInterfaceTransportVelocityDeclarations()
            .size(),
        1u);
    ASSERT_TRUE(
        svmp::FE::level_set::twoSidedStageHistory(*components.fe_system)
            .declarations()
            .empty());
    svmp::FE::backends::BlockLayout incomplete_owner_layout{};
    incomplete_owner_layout.blocks.push_back({"sentinel", 0, 1});
    EXPECT_THROW(
        application::core::detail::
            requireTwoFluidMaterialInterfaceSolverLayout(
                *components.fe_system,
                svmp::FE::backends::BackendKind::FSILS,
                svmp::FE::backends::SolverMethod::BlockSchur,
                incomplete_owner_layout),
        std::invalid_argument);
    for (std::size_t equation_index = 0u;
         equation_index < parameters.equation_parameters.size();
         ++equation_index) {
      const auto* equation = parameters.equation_parameters[equation_index];
      ASSERT_NE(equation, nullptr);
      if (equation_index == level_set_index) {
        ASSERT_NO_THROW(components.physics_modules.push_back(
            application::translators::level_set::createModule(
                *components
                     .resolved_level_set_equations_by_input_index[equation_index],
                *components.fe_system)));
      } else {
        ASSERT_NO_THROW(components.physics_modules.push_back(
            application::translators::EquationTranslator::createModule(
                *equation,
                *components.fe_system,
                components.meshes)));
      }
    }

    ASSERT_EQ(components.physics_modules.size(), 2u);
    EXPECT_TRUE(components.fe_system->hasOperator("equations"));
    const std::array<std::string_view, 6> expected_field_order{
        "level_set",
        "phase",
        "u_negative",
        "u_positive",
        "p_negative",
        "p_positive",
    };
    for (std::size_t index = 0u;
         index < expected_field_order.size(); ++index) {
      const auto name = expected_field_order[index];
      const auto field = components.fe_system->findFieldByName(name);
      ASSERT_NE(field, svmp::FE::INVALID_FIELD_ID) << name;
      EXPECT_EQ(field, static_cast<svmp::FE::FieldId>(index)) << name;
      EXPECT_EQ(components.fe_system->fieldRecord(field).name, name);
      EXPECT_TRUE(components.fe_system->fieldParticipatesInUnknownVector(
          field));
    }
    ASSERT_EQ(
        components.fe_system
            ->materialInterfaceTransportVelocityDeclarations()
            .size(),
        1u);
    EXPECT_EQ(
        components.fe_system
            ->materialInterfaceTransportVelocityDeclarations()
            .front()
            .interface_marker,
        71);
    ASSERT_EQ(
        svmp::FE::level_set::twoSidedStageHistory(*components.fe_system)
            .declarations()
            .size(),
        1u);

    // The solver roles the registration states: the level set heads the
    // primary block and the negative-phase pressure the constraint block.
    const auto& records = *components.fe_system;
    EXPECT_EQ(records.fieldRecord(0).solver_block,
              "TwoFluidMaterialInterfaceComputationalPrimary");
    EXPECT_EQ(records.fieldRecord(4).solver_block,
              "TwoFluidPressureConstraints");
    for (svmp::FE::FieldId field = 0; field < 6; ++field) {
      EXPECT_EQ(records.fieldRecord(field)
                    .solver_role.value_or(svmp::FE::systems::SolverRole::Primary),
                field >= 4 ? svmp::FE::systems::SolverRole::Constraint
                           : svmp::FE::systems::SolverRole::Primary);
    }

    svmp::FE::backends::BlockLayout layout{};
    layout.blocks.push_back({"TwoFluidMaterialInterfaceComputationalPrimary", 0, 6,
                             svmp::FE::backends::BlockRole::PrimaryField});
    layout.blocks.push_back({"TwoFluidPressureConstraints", 6, 2,
                             svmp::FE::backends::BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    EXPECT_NO_THROW(
        application::core::detail::
            requireTwoFluidMaterialInterfaceSolverLayout(
                *components.fe_system,
                svmp::FE::backends::BackendKind::FSILS,
                svmp::FE::backends::SolverMethod::BlockSchur,
                layout));
    EXPECT_THROW(
        application::core::detail::
            requireTwoFluidMaterialInterfaceSolverLayout(
                *components.fe_system,
                svmp::FE::backends::BackendKind::Eigen,
                svmp::FE::backends::SolverMethod::BlockSchur,
                layout),
        std::invalid_argument);
    EXPECT_THROW(
        application::core::detail::
            requireTwoFluidMaterialInterfaceSolverLayout(
                *components.fe_system,
                svmp::FE::backends::BackendKind::FSILS,
                svmp::FE::backends::SolverMethod::GMRES,
                layout),
        std::invalid_argument);

    // One block per field is not the split the contract requires.
    svmp::FE::backends::BlockLayout unsplit{};
    int component_offset = 0;
    for (const auto name : expected_field_order) {
      const auto field = components.fe_system->findFieldByName(name);
      const int components_count =
          components.fe_system->fieldRecord(field).components;
      unsplit.blocks.push_back(
          {std::string(name), component_offset, components_count});
      component_offset += components_count;
    }
    EXPECT_THROW(
        application::core::detail::
            requireTwoFluidMaterialInterfaceSolverLayout(
                *components.fe_system,
                svmp::FE::backends::BackendKind::FSILS,
                svmp::FE::backends::SolverMethod::BlockSchur,
                unsplit),
        std::invalid_argument);

    auto malformed_layout = layout;
    malformed_layout.blocks.push_back({"unexpected", 8, 1});
    EXPECT_THROW(
        application::core::detail::
            requireTwoFluidMaterialInterfaceSolverLayout(
                *components.fe_system,
                svmp::FE::backends::BackendKind::FSILS,
                svmp::FE::backends::SolverMethod::BlockSchur,
                malformed_layout),
        std::invalid_argument);
  }
#endif
}

TEST(OpenVesselExamples,
     SimulationDependencyPreflightRetainsLevelSetSnapshotAfterRawInputRemoval)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  for (const bool level_set_first : {true, false}) {
    SCOPED_TRACE(level_set_first ? "level_set_then_fluid"
                                 : "fluid_then_level_set");
    Parameters parameters;
    appendTwoFluidMaterialInterfaceEquations(
        parameters, level_set_first);
    const std::size_t level_set_index = level_set_first ? 0u : 1u;
    const std::size_t fluid_index = level_set_first ? 1u : 0u;

    auto mesh = makeTranslatorTriangleMesh();
    application::core::SimulationComponents components;
    components.primary_mesh_name = "triangle";
    components.primary_mesh = mesh;
    components.meshes.emplace("triangle", mesh);
    components.fe_system =
        std::make_unique<svmp::FE::systems::FESystem>(mesh);

    ASSERT_NO_THROW(
        application::core::detail::
            preflightAndPreRegisterPhysicsModuleDependencies(
                parameters, components));
    ASSERT_EQ(
        components.resolved_level_set_equations_by_input_index.size(), 2u);
    ASSERT_TRUE(
        components.resolved_level_set_equations_by_input_index[level_set_index]);
    EXPECT_EQ(components.fe_system->registeredFieldCount(), 6u);

    delete parameters.equation_parameters[level_set_index];
    parameters.equation_parameters[level_set_index] = nullptr;

    const auto& retained =
        components.resolved_level_set_equations_by_input_index[level_set_index];
    ASSERT_TRUE(retained->input_snapshot);
    EXPECT_EQ(retained->input_snapshot->installation_input.equation_type,
              "level_set");
    EXPECT_EQ(retained->input_snapshot->installation_input.mesh_name,
              "triangle");
    EXPECT_EQ(retained->input_snapshot->installation_input.equation_params
                  .at("Level_set_field_name")
                  .value,
              "level_set");
    ASSERT_TRUE(
        retained->input_snapshot->legacy_maintenance_input.has_value());
    const auto& legacy =
        *retained->input_snapshot->legacy_maintenance_input;
    EXPECT_TRUE(legacy.equation_type_defined);
    EXPECT_EQ(legacy.equation_type, "level_set");
    EXPECT_EQ(retained->equation_keys.transport.level_set.field_name,
              "level_set");

    ASSERT_NO_THROW(components.physics_modules.push_back(
        application::translators::level_set::createModule(
            *components
                 .resolved_level_set_equations_by_input_index[level_set_index],
            *components.fe_system)));
    ASSERT_NO_THROW(components.physics_modules.push_back(
        application::translators::EquationTranslator::createModule(
            *parameters.equation_parameters[fluid_index],
            *components.fe_system,
            components.meshes)));

    ASSERT_EQ(components.physics_modules.size(), 2u);
    EXPECT_NE(components.fe_system->findFieldByName("level_set"),
              svmp::FE::INVALID_FIELD_ID);
    EXPECT_NE(components.fe_system->findFieldByName("phase"),
              svmp::FE::INVALID_FIELD_ID);
    EXPECT_TRUE(components.fe_system->hasOperator("equations"));
    ASSERT_EQ(
        components.fe_system
            ->materialInterfaceTransportVelocityDeclarations()
            .size(),
        1u);
    EXPECT_EQ(
        components.fe_system
            ->materialInterfaceTransportVelocityDeclarations()
            .front()
            .level_set_field,
        components.fe_system->findFieldByName("level_set"));
  }
#endif
}

TEST(OpenVesselExamples,
     SimulationBuilderBuildsCompleteTwoFluidMaterialInterfaceSystem)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto case_dir =
      openVesselCaseDir("unfitted_level_set/two_fluid_builder");
  Parameters parameters;
  const ScopedCurrentPath cwd(case_dir);
  ASSERT_NO_THROW(parameters.read_xml("solver.xml"));

  // The input also runs as a deck: the unit square is closed by one face,
  // "wall", that holds both phase velocities at zero (no slip), so no phase
  // crosses the boundary.
  tinyxml2::XMLDocument doc;
  ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
  const auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);
  const auto& mesh_xml =
      childWithAttribute(*root, "Add_mesh", "name", "triangle");
  expectFace(case_dir, mesh_xml, "wall");
  const auto& fluid_xml =
      childWithAttribute(*root, "Add_equation", "type", "fluid");
  const auto& wall_bc = expectBoundaryCondition(fluid_xml, "wall", "Dir");
  expectText(wall_bc, "Value", "0.0");
  EXPECT_EQ(wall_bc.FirstChildElement("Effective_direction"), nullptr);

  const auto cut_requests =
      application::core::activeCutVolumeRequests(parameters);
  ASSERT_EQ(cut_requests.size(), 1u);
  EXPECT_EQ(
      cut_requests.front().origin,
      application::core::ActiveCutVolumeRequestOrigin::InternalInterface);
  EXPECT_EQ(cut_requests.front().requested_interface_marker, 71);
  EXPECT_EQ(
      cut_requests.front().volume_retention,
      application::core::ActiveCutVolumeRetention::ActiveAndInactive);

  application::core::SimulationBuilder builder(parameters);
  auto components = builder.build();

  ASSERT_TRUE(components.fe_system);
  EXPECT_EQ(components.primary_mesh_name, "triangle");
  EXPECT_EQ(components.physics_modules.size(), 2u);
  EXPECT_EQ(components.fe_system->registeredFieldCount(), 6u);
  const std::array<std::string_view, 6> expected_field_order{
      "level_set",
      "phase",
      "u_negative",
      "u_positive",
      "p_negative",
      "p_positive",
  };
  for (std::size_t index = 0u;
       index < expected_field_order.size(); ++index) {
    const auto field = components.fe_system->findFieldByName(
        expected_field_order[index]);
    ASSERT_NE(field, svmp::FE::INVALID_FIELD_ID)
        << expected_field_order[index];
    EXPECT_EQ(field, static_cast<svmp::FE::FieldId>(index));
    EXPECT_TRUE(components.fe_system->fieldParticipatesInUnknownVector(
        field));
  }
  const std::vector<svmp::FE::FieldId> expected_derivative_fields{
      components.fe_system->findFieldByName("level_set"),
      components.fe_system->findFieldByName("u_negative"),
      components.fe_system->findFieldByName("u_positive"),
  };
  EXPECT_EQ(
      components.fe_system->timeDerivativeFields("equations"),
      expected_derivative_fields);
  EXPECT_TRUE(components.fe_system->hasOperator("equations"));
  EXPECT_EQ(
      components.fe_system
          ->materialInterfaceTransportVelocityDeclarations()
          .size(),
      1u);
  EXPECT_EQ(
      svmp::FE::level_set::twoSidedStageHistory(*components.fe_system)
          .declarations()
          .size(),
      1u);

  ASSERT_TRUE(components.linear_solver);
  const auto& solver_options = components.linear_solver->getOptions();
  EXPECT_EQ(solver_options.method,
            svmp::FE::backends::SolverMethod::BlockSchur);
  EXPECT_EQ(solver_options.preconditioner,
            svmp::FE::backends::PreconditionerType::Diagonal);
  ASSERT_TRUE(solver_options.block_layout.has_value());
  const auto& layout = *solver_options.block_layout;
  ASSERT_EQ(layout.blocks.size(), 2u);
  EXPECT_EQ(layout.blocks[0].name,
            "TwoFluidMaterialInterfaceComputationalPrimary");
  EXPECT_EQ(layout.blocks[0].start_component, 0);
  EXPECT_EQ(layout.blocks[0].n_components, 6);
  EXPECT_EQ(layout.blocks[0].role,
            svmp::FE::backends::BlockRole::PrimaryField);
  EXPECT_EQ(layout.blocks[1].name, "TwoFluidPressureConstraints");
  EXPECT_EQ(layout.blocks[1].start_component, 6);
  EXPECT_EQ(layout.blocks[1].n_components, 2);
  EXPECT_EQ(layout.blocks[1].role,
            svmp::FE::backends::BlockRole::ConstraintField);
  ASSERT_TRUE(layout.primary_block.has_value());
  ASSERT_TRUE(layout.constraint_block.has_value());
  EXPECT_EQ(*layout.primary_block, 0);
  EXPECT_EQ(*layout.constraint_block, 1);
  EXPECT_TRUE(components.time_history);
  ASSERT_TRUE(components.primary_mesh);
  const auto& local_mesh = components.primary_mesh->local_mesh();
  const auto mesh_level_set = svmp::MeshFields::get_field_handle(
      local_mesh, svmp::EntityKind::Vertex, "level_set");
  ASSERT_NE(mesh_level_set.id, 0u);
  const auto* mesh_values =
      svmp::MeshFields::field_data_as<svmp::real_t>(
          local_mesh, mesh_level_set);
  ASSERT_NE(mesh_values, nullptr);
  bool has_full_negative_cell = false;
  bool has_full_positive_cell = false;
  for (svmp::index_t cell = 0;
       cell < static_cast<svmp::index_t>(local_mesh.n_cells()); ++cell) {
    const auto [vertices, vertex_count] =
        local_mesh.cell_vertices_span(cell);
    ASSERT_NE(vertices, nullptr);
    bool all_negative = true;
    bool all_positive = true;
    for (std::size_t local_vertex = 0;
         local_vertex < vertex_count; ++local_vertex) {
      const auto value =
          mesh_values[static_cast<std::size_t>(vertices[local_vertex])];
      all_negative = all_negative && value < 0.0;
      all_positive = all_positive && value > 0.0;
    }
    has_full_negative_cell = has_full_negative_cell || all_negative;
    has_full_positive_cell = has_full_positive_cell || all_positive;
  }
  EXPECT_TRUE(has_full_negative_cell);
  EXPECT_TRUE(has_full_positive_cell);

  // The wall is the whole boundary, the 10 edges of the 3 x 2 grid, and
  // every velocity component of both phases is constrained at each of its
  // vertices.
  const auto wall_label = local_mesh.label_from_name("wall");
  ASSERT_NE(wall_label, svmp::INVALID_LABEL);
  const auto wall_faces = local_mesh.faces_with_label(wall_label);
  EXPECT_EQ(wall_faces.size(), 10u);
  EXPECT_EQ(local_mesh.n_boundary_faces(), wall_faces.size());
  std::vector<svmp::index_t> wall_vertices;
  for (const auto face : wall_faces) {
    const auto face_vertices = local_mesh.face_vertices(face);
    wall_vertices.insert(
        wall_vertices.end(), face_vertices.begin(), face_vertices.end());
  }
  std::sort(wall_vertices.begin(), wall_vertices.end());
  wall_vertices.erase(
      std::unique(wall_vertices.begin(), wall_vertices.end()),
      wall_vertices.end());
  EXPECT_EQ(wall_vertices.size(), 10u);
  const auto& constraints = components.fe_system->constraints();
  for (const std::string_view velocity : {"u_negative", "u_positive"}) {
    SCOPED_TRACE(velocity);
    const auto field = components.fe_system->findFieldByName(velocity);
    ASSERT_NE(field, svmp::FE::INVALID_FIELD_ID);
    const auto* velocity_map =
        components.fe_system->fieldDofHandler(field).getEntityDofMap();
    ASSERT_NE(velocity_map, nullptr);
    const auto offset = components.fe_system->fieldDofOffset(field);
    for (const auto vertex : wall_vertices) {
      const auto dofs = velocity_map->getVertexDofs(
          static_cast<svmp::FE::GlobalIndex>(vertex));
      ASSERT_EQ(dofs.size(), 2u) << "vertex " << vertex;
      for (const auto dof : dofs) {
        EXPECT_TRUE(constraints.isConstrained(offset + dof))
            << "vertex " << vertex << " dof " << dof;
      }
    }
  }

  const auto level_set =
      components.fe_system->findFieldByName("level_set");
  ASSERT_NE(level_set, svmp::FE::INVALID_FIELD_ID);
  const auto* entity_map =
      components.fe_system->fieldDofHandler(level_set).getEntityDofMap();
  ASSERT_NE(entity_map, nullptr);
  const auto field_offset =
      components.fe_system->fieldDofOffset(level_set);
  auto state_view =
      components.time_history->u().createGhostedReadView();
  ASSERT_TRUE(state_view);
  for (svmp::FE::GlobalIndex vertex = 0;
       vertex < components.primary_mesh->n_vertices(); ++vertex) {
    const auto vertex_dofs = entity_map->getVertexDofs(vertex);
    ASSERT_EQ(vertex_dofs.size(), 1u);
    EXPECT_DOUBLE_EQ(
        state_view->getVectorEntry(field_offset + vertex_dofs.front()),
        mesh_values[static_cast<std::size_t>(vertex)]);
  }
#endif
}

// The records a two-fluid run prints, as the driver prints them on one
// rank: the momentum reconciliation (map entry R1.180) at the candidate gate,
// the accepted interface record (R1.9) when the step is accepted, and the
// console line after it, which shows the 17 digits the candidate gate's
// records leave on the console stream (the conservative-phase ledger
// records set them before the reconciliation record sets them again).  The
// run stays at rest, so every printed moment is exact; the residual norms of
// the state at rest agree within the tolerance of the run comparison
// (kRoundOffValues, TwoFluidConstantStateDeck.h).  The two-rank run is
// ApplicationDriverLevelSetWorkflowsMPI.TwoFluidRunPrintsItsRecordsOnTheRootOnly.
TEST(OpenVesselExamples, TwoFluidRunPrintsItsReconciliationAndInterfaceRecords)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#elif !FE_HAS_FSILS
  GTEST_SKIP() << "The two-fluid deck uses FSILS";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  namespace deck = application_test::two_fluid_constant_state;
  const auto records = deck::recordLines(deck::runDeck());
  svmp::FE::test::expectSameLines(records, std::vector<std::string>{
      "[INFO] TwoFluidAcceptedStage: momentum reconciliation "
      "diagnostic=two_fluid_momentum_reconciliation marker=71 raw_snapshot=15947026554533694356 "
      "corrected_snapshot=15947026554533694356 raw_algebraic_revision=16193283668203482397 "
      "corrected_algebraic_revision=16193283668203482397 tolerance=1e-10 negative_delta_norm=0 "
      "negative_momentum_scale=0 negative_allowed_delta=0 positive_delta_norm=0 "
      "positive_momentum_scale=0 positive_allowed_delta=0 velocity_update_applied=false "
      "status=satisfied",
      deck::kInterfaceRecord,
      "[svMultiPhysics::Application] TimeLoop: step_accepted step=1 time=1.00000000000000002e-02 "
      "dt=1.00000000000000002e-02",
  }, "two-fluid records", deck::kRoundOffValues);
#endif
}

TEST(OpenVesselExamples,
     SimulationDependencyPreflightSelectsStokesSolverAfterLevelSetAlias)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  for (const std::string_view alias :
       {std::string_view{"levelSet"},
        std::string_view{"level_set_transport"}}) {
    SCOPED_TRACE(alias);
    Parameters parameters;
    appendTwoFluidMaterialInterfaceEquations(
        parameters, /*level_set_first=*/true);
    ASSERT_EQ(parameters.equation_parameters.size(), 2u);
    parameters.equation_parameters[0]->type.set(std::string(alias));
    parameters.equation_parameters[1]->type.set("stokes");

    auto mesh = makeTranslatorTriangleMesh();
    application::core::SimulationComponents components;
    components.primary_mesh_name = "triangle";
    components.primary_mesh = mesh;
    components.meshes.emplace("triangle", mesh);
    components.fe_system =
        std::make_unique<svmp::FE::systems::FESystem>(mesh);

    ASSERT_NO_THROW(
        application::core::detail::
            preflightAndPreRegisterPhysicsModuleDependencies(
                parameters, components));
    EXPECT_EQ(components.fe_system->registeredFieldCount(), 6u);
    EXPECT_EQ(
        components.fe_system
            ->materialInterfaceTransportVelocityDeclarations()
            .size(),
        1u);
  }
#endif
}

TEST(OpenVesselExamples,
     SimulationDependencyPreflightRetainsBroadLevelSetSpellingButRawDispatchRejectsIt)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/false);
  ASSERT_EQ(parameters.equation_parameters.size(), 2u);
  parameters.equation_parameters[1]->type.set_raw_value(" LEVEL_SET ");

  auto mesh = makeTranslatorTriangleMesh();
  application::core::SimulationComponents components;
  components.primary_mesh_name = "triangle";
  components.primary_mesh = mesh;
  components.meshes.emplace("triangle", mesh);
  components.fe_system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);

  ASSERT_NO_THROW(
      application::core::detail::
          preflightAndPreRegisterPhysicsModuleDependencies(
              parameters, components));
  ASSERT_EQ(
      components.resolved_level_set_equations_by_input_index.size(), 2u);
  EXPECT_FALSE(components.resolved_level_set_equations_by_input_index[0]);
  ASSERT_TRUE(components.resolved_level_set_equations_by_input_index[1]);
  EXPECT_EQ(components.fe_system->registeredFieldCount(), 6u);

  try {
    (void)application::translators::EquationTranslator::createModule(
        *parameters.equation_parameters[1],
        *components.fe_system,
        components.meshes);
    FAIL() << "Expected unsupported raw level-set spelling to be rejected";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string_view(error.what()).find(
                  "Equation type ' LEVEL_SET ' is not registered"),
              std::string_view::npos)
        << error.what();
  }
  EXPECT_EQ(components.fe_system->registeredFieldCount(), 6u);
#endif
}

TEST(OpenVesselExamples,
     SimulationDependencyPreflightKeepsResolvedLevelSetSlotsInputAligned)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  parameters.equation_parameters.push_back(nullptr);
  parameters.equation_parameters.push_back(new EquationParameters());
  auto unrelated = std::make_unique<EquationParameters>();
  unrelated->type.set("poisson");
  parameters.equation_parameters.push_back(unrelated.release());
  parameters.equation_parameters.push_back(
      equationParametersFromText(R"xml(
<Add_equation type="level_set">
  <Level_set_field_name>aligned_level_set</Level_set_field_name>
</Add_equation>
)xml")
          .release());

  auto mesh = makeTranslatorTriangleMesh();
  application::core::SimulationComponents components;
  components.primary_mesh_name = "triangle";
  components.primary_mesh = mesh;
  components.meshes.emplace("triangle", mesh);
  components.fe_system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);

  ASSERT_NO_THROW(
      application::core::detail::
          preflightAndPreRegisterPhysicsModuleDependencies(
              parameters, components));
  ASSERT_EQ(
      components.resolved_level_set_equations_by_input_index.size(), 4u);
  EXPECT_FALSE(components.resolved_level_set_equations_by_input_index[0]);
  EXPECT_FALSE(components.resolved_level_set_equations_by_input_index[1]);
  EXPECT_FALSE(components.resolved_level_set_equations_by_input_index[2]);
  ASSERT_TRUE(components.resolved_level_set_equations_by_input_index[3]);
  EXPECT_EQ(
      components.resolved_level_set_equations_by_input_index[3]
          ->options.level_set.field_name,
      "aligned_level_set");
  EXPECT_EQ(components.fe_system->registeredFieldCount(), 0u);
#endif
}

TEST(OpenVesselExamples,
     TwoFluidSolverEnvelopeLeavesUnrelatedLayoutsUnchanged)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeTranslatorTriangleMesh();
  svmp::FE::systems::FESystem system(mesh);
  svmp::FE::backends::BlockLayout layout{};
  layout.blocks.push_back({"unrelated", 0, 1});

  ASSERT_NO_THROW(
      application::core::detail::
          requireTwoFluidMaterialInterfaceSolverLayout(
              system,
              svmp::FE::backends::BackendKind::Eigen,
              svmp::FE::backends::SolverMethod::GMRES,
              layout));
  ASSERT_EQ(layout.blocks.size(), 1u);
  EXPECT_EQ(layout.blocks.front().name, "unrelated");
  EXPECT_EQ(layout.blocks.front().start_component, 0);
  EXPECT_EQ(layout.blocks.front().n_components, 1);
  EXPECT_FALSE(layout.primary_block.has_value());
  EXPECT_FALSE(layout.constraint_block.has_value());
#endif
}

void expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
    Parameters& parameters,
    std::string_view expected_diagnostic)
{
  auto mesh = makeTranslatorTriangleMesh();
  application::core::SimulationComponents components;
  components.primary_mesh_name = "triangle";
  components.primary_mesh = mesh;
  components.meshes.emplace("triangle", mesh);
  components.fe_system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);

  try {
    application::core::detail::
        preflightAndPreRegisterPhysicsModuleDependencies(
            parameters, components);
    FAIL() << "Expected material-interface dependency preflight rejection: "
           << expected_diagnostic;
  } catch (const std::exception& error) {
    EXPECT_NE(
        std::string_view(error.what()).find(expected_diagnostic),
        std::string_view::npos)
        << error.what();
  }
  ASSERT_TRUE(components.fe_system);
  EXPECT_EQ(components.fe_system->fieldMap().numFields(), 0u);
  EXPECT_TRUE(
      components.fe_system
          ->materialInterfaceTransportVelocityDeclarations()
          .empty());
  EXPECT_TRUE(
      svmp::FE::level_set::twoSidedStageHistory(*components.fe_system)
          .declarations()
          .empty());
  EXPECT_FALSE(components.fe_system->hasOperator("equations"));
  EXPECT_TRUE(components.physics_modules.empty());
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsSolverEnvelopeBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto fluid_equation = [](Parameters& parameters) {
    for (auto* equation : parameters.equation_parameters) {
      if (equation != nullptr && equation->type.defined() &&
          equation->type.value() == "fluid") {
        return equation;
      }
    }
    return static_cast<EquationParameters*>(nullptr);
  };

  Parameters unsupported_backend;
  appendTwoFluidMaterialInterfaceEquations(
      unsupported_backend, /*level_set_first=*/true);
  auto* backend_owner = fluid_equation(unsupported_backend);
  ASSERT_NE(backend_owner, nullptr);
  backend_owner->linear_solver.linear_algebra.type.set("eigen");
  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      unsupported_backend,
      "two_fluid_material_interface_solver_requires_fsils");

  Parameters unsupported_method;
  appendTwoFluidMaterialInterfaceEquations(
      unsupported_method, /*level_set_first=*/false);
  auto* method_owner = fluid_equation(unsupported_method);
  ASSERT_NE(method_owner, nullptr);
  method_owner->linear_solver.type.set("GMRES");
  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      unsupported_method,
      "two_fluid_material_interface_solver_requires_block_schur");
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsAdditionalEquationBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/true);
  auto additional_equation = std::make_unique<EquationParameters>();
  additional_equation->type.set("poisson");
  parameters.equation_parameters.push_back(
      additional_equation.release());

  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      parameters,
      "two_fluid_material_interface_solver_requires_exact_equation_pair");
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsMissingOwnersBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters missing_fluid;
  missing_fluid.equation_parameters.push_back(
      materialInterfaceLevelSetEquation().release());
  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      missing_fluid,
      "material_interface_dependency_missing_two_fluid_owner");

  Parameters missing_transport;
  missing_transport.equation_parameters.push_back(
      incompressibleTwoFluidEquation().release());
  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      missing_transport,
      "two_fluid_dependency_missing_material_interface_transport");
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsMismatchAndAmbiguityBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters marker_mismatch;
  appendTwoFluidMaterialInterfaceEquations(
      marker_mismatch, /*level_set_first=*/true);
  marker_mismatch.equation_parameters.front()->set_extra_parameter_value(
      "Material_interface_marker", "72");
  marker_mismatch.equation_parameters.front()->set_extra_parameter_value(
      "Interface_kinematic_marker", "72");
  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      marker_mismatch,
      "material_interface_dependency_marker_mismatch");

  Parameters ambiguous_owner;
  ambiguous_owner.equation_parameters.push_back(
      materialInterfaceLevelSetEquation().release());
  ambiguous_owner.equation_parameters.push_back(
      incompressibleTwoFluidEquation().release());
  ambiguous_owner.equation_parameters.push_back(
      incompressibleTwoFluidEquation().release());
  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      ambiguous_owner,
      "ambiguous_material_interface_dependency_pair");
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyRegistersSharedNonhomogeneousVelocityBoundary)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/true);
  auto fluid = std::find_if(
      parameters.equation_parameters.begin(),
      parameters.equation_parameters.end(),
      [](const auto* equation) {
        return equation != nullptr && equation->type.defined() &&
               equation->type.value() == "fluid";
      });
  ASSERT_NE(fluid, parameters.equation_parameters.end());
  auto boundary = std::make_unique<BoundaryConditionParameters>();
  boundary->name.set("wall");
  boundary->type.set("Dir");
  boundary->value.set_raw_value(1.0);
  (*fluid)->boundary_conditions.push_back(boundary.release());

  auto mesh = makeTranslatorTriangleMesh();
  mesh->base().register_label("wall", 9);
  mesh->base().set_boundary_label(0, 9);
  application::core::SimulationComponents components;
  components.primary_mesh_name = "triangle";
  components.primary_mesh = mesh;
  components.meshes.emplace("triangle", mesh);
  components.fe_system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);

  ASSERT_NO_THROW(
      application::core::detail::
          preflightAndPreRegisterPhysicsModuleDependencies(
              parameters, components));
  for (const auto* equation : parameters.equation_parameters) {
    ASSERT_NE(equation, nullptr);
    ASSERT_NO_THROW(components.physics_modules.push_back(
        application::translators::EquationTranslator::createModule(
            *equation,
            *components.fe_system,
            components.meshes)));
  }
  ASSERT_TRUE(components.fe_system);
  EXPECT_EQ(components.physics_modules.size(), 2u);
  EXPECT_TRUE(components.fe_system->hasOperator("equations"));
  const auto u_negative =
      components.fe_system->findFieldByName("u_negative");
  const auto u_positive =
      components.fe_system->findFieldByName("u_positive");
  ASSERT_NE(u_negative, svmp::FE::INVALID_FIELD_ID);
  ASSERT_NE(u_positive, svmp::FE::INVALID_FIELD_ID);
  const auto shared_descriptors = static_cast<std::size_t>(std::count_if(
      components.fe_system->boundaryConditionDescriptors().begin(),
      components.fe_system->boundaryConditionDescriptors().end(),
      [&](const auto& descriptor) {
        return descriptor.boundary_marker == 9 &&
               (descriptor.primary_variable.field_id == u_negative ||
                descriptor.primary_variable.field_id == u_positive);
      }));
  EXPECT_EQ(shared_descriptors, 4u);
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsDuplicateVelocityBoundaryBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/false);
  auto fluid = std::find_if(
      parameters.equation_parameters.begin(),
      parameters.equation_parameters.end(),
      [](const auto* equation) {
        return equation != nullptr && equation->type.defined() &&
               equation->type.value() == "fluid";
      });
  ASSERT_NE(fluid, parameters.equation_parameters.end());
  for (int copy = 0; copy < 2; ++copy) {
    auto boundary = std::make_unique<BoundaryConditionParameters>();
    boundary->name.set("wall");
    boundary->type.set("Dir");
    boundary->value.set_raw_value(0.0);
    (*fluid)->boundary_conditions.push_back(boundary.release());
  }

  auto mesh = makeTranslatorTriangleMesh();
  mesh->base().register_label("wall", 9);
  mesh->base().set_boundary_label(0, 9);
  application::core::SimulationComponents components;
  components.primary_mesh_name = "triangle";
  components.primary_mesh = mesh;
  components.meshes.emplace("triangle", mesh);
  components.fe_system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);

  try {
    application::core::detail::
        preflightAndPreRegisterPhysicsModuleDependencies(
            parameters, components);
    FAIL() << "Expected duplicate phase boundary to fail preflight";
  } catch (const std::exception& error) {
    EXPECT_NE(
        std::string_view(error.what()).find(
            "unsupported_two_fluid_duplicate_velocity_boundary_marker"),
        std::string_view::npos)
        << error.what();
  }
  ASSERT_TRUE(components.fe_system);
  EXPECT_EQ(components.fe_system->registeredFieldCount(), 0u);
  EXPECT_TRUE(
      components.fe_system
          ->materialInterfaceTransportVelocityDeclarations()
          .empty());
  EXPECT_TRUE(
      svmp::FE::level_set::twoSidedStageHistory(*components.fe_system)
          .declarations()
          .empty());
  EXPECT_FALSE(components.fe_system->hasOperator("equations"));
  EXPECT_TRUE(components.physics_modules.empty());
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsNonfiniteBodyForceBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/true);
  auto fluid = std::find_if(
      parameters.equation_parameters.begin(),
      parameters.equation_parameters.end(),
      [](const auto* equation) {
        return equation != nullptr && equation->type.defined() &&
               equation->type.value() == "fluid";
      });
  ASSERT_NE(fluid, parameters.equation_parameters.end());
  ASSERT_NE((*fluid)->default_domain, nullptr);
  (*fluid)->default_domain->force_x.set_raw_value(
      std::numeric_limits<double>::infinity());

  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      parameters,
      "unsupported_two_fluid_nonfinite_body_force");
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsNonfinitePressureJumpBeforeMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/false);
  auto fluid = std::find_if(
      parameters.equation_parameters.begin(),
      parameters.equation_parameters.end(),
      [](const auto* equation) {
        return equation != nullptr && equation->type.defined() &&
               equation->type.value() == "fluid";
      });
  ASSERT_NE(fluid, parameters.equation_parameters.end());
  (*fluid)->set_extra_parameter_value(
      "Prescribed_pressure_jump", "inf");

  expectMaterialInterfaceDependencyPreflightRejectedWithoutMutation(
      parameters,
      "unsupported_two_fluid_nonfinite_prescribed_pressure_jump");
#endif
}

TEST(OpenVesselExamples,
     MaterialInterfaceDependencyPreflightRejectsIncompatibleExistingFieldWithoutMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  Parameters parameters;
  appendTwoFluidMaterialInterfaceEquations(
      parameters, /*level_set_first=*/true);
  auto mesh = makeTranslatorTriangleMesh();
  application::core::SimulationComponents components;
  components.primary_mesh_name = "triangle";
  components.primary_mesh = mesh;
  components.meshes.emplace("triangle", mesh);
  components.fe_system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);
  auto scalar_space = svmp::FE::spaces::SpaceFactory::create_h1(
      svmp::FE::ElementType::Triangle3, /*order=*/1);
  const auto existing = components.fe_system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "u_negative",
          .space = scalar_space,
          .components = 1,
          .source_kind =
              svmp::FE::systems::FieldSourceKind::PrescribedData,
      });
  ASSERT_EQ(existing, 0);

  EXPECT_THROW(
      application::core::detail::
          preflightAndPreRegisterPhysicsModuleDependencies(
              parameters, components),
      std::invalid_argument);
  EXPECT_EQ(components.fe_system->registeredFieldCount(), 1u);
  EXPECT_EQ(components.fe_system->findFieldByName("u_negative"), existing);
  EXPECT_EQ(
      components.fe_system->findFieldByName("level_set"),
      svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(
      components.fe_system->findFieldByName("phase"),
      svmp::FE::INVALID_FIELD_ID);
  EXPECT_TRUE(
      components.fe_system
          ->materialInterfaceTransportVelocityDeclarations()
          .empty());
#endif
}

TEST(OpenVesselExamples,
     SimulationBuilderPreflightsFittedCapabilityBeforeWetExtensionMutation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  // Fitted SurfaceStress is no longer excluded (decision D47 Q2(b)).
  const std::vector<std::pair<std::string_view, std::string_view>> exclusions{
      {"PrescribedAngle", "prescribed fitted contact angles are unsupported"},
      {"DynamicRenE", "supported only for sharp unfitted level-set"},
  };
  for (const auto& [request, diagnostic] : exclusions) {
    SCOPED_TRACE(request);
    const auto xml_path = writeWetExtensionOrderRegressionXml(
        case_dir,
        /*include_fluid_owner=*/true,
        request);

    Parameters params;
    {
      const ScopedCurrentPath cwd(case_dir);
      ASSERT_NO_THROW(params.read_xml(xml_path.string()));
    }

    if (request == "PrescribedAngle") {
      const auto level_set = std::find_if(
          params.equation_parameters.begin(),
          params.equation_parameters.end(),
          [](const auto* equation) {
            return equation != nullptr && equation->type.defined() &&
                   equation->type.value() == "level_set";
          });
      ASSERT_NE(level_set, params.equation_parameters.end());
      (*level_set)->set_extra_parameter_value(
          "Transport_form", "invalid_transport_form");
    }

    auto mesh = makeTranslatorQuadMesh();
    application::core::SimulationComponents components;
    components.meshes.emplace("tank", mesh);
    components.fe_system =
        std::make_unique<svmp::FE::systems::FESystem>(mesh);

    try {
      application::core::detail::
          preflightAndPreRegisterPhysicsModuleDependencies(params, components);
      FAIL() << "Expected excluded fitted request to fail preflight";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(diagnostic),
                std::string::npos)
          << error.what();
    }

    ASSERT_TRUE(components.fe_system);
    EXPECT_EQ(components.fe_system->fieldMap().numFields(), 0u);
    EXPECT_TRUE(components.fe_system->formulationRecords().empty());
    EXPECT_TRUE(
        components.fe_system->boundaryConditionDescriptors().empty());
    EXPECT_TRUE(
        components.fe_system->meshNormalBoundaryConstraints().empty());
    EXPECT_TRUE(
        components.fe_system->meshTangentialBoundaryPolicies().empty());
    EXPECT_TRUE(
        components.fe_system->meshNormalBoundaryConstraintHistory().empty());
    EXPECT_TRUE(
        components.fe_system->meshTangentialBoundaryPolicyHistory().empty());
    EXPECT_FALSE(components.fe_system->hasOperator("equations"));
    EXPECT_FALSE(components.fe_system->hasOperator("level_set"));
    EXPECT_TRUE(components.physics_modules.empty());
    EXPECT_TRUE(
        components.resolved_level_set_equations_by_input_index.empty());

    std::error_code ec;
    fs::remove(xml_path, ec);
  }
#endif
}

TEST(OpenVesselExamples,
     SimulationBuilderWetExtensionStillRejectsGenuinelyMissingVelocityOwner)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  const auto xml_path = writeWetExtensionOrderRegressionXml(
      case_dir, /*include_fluid_owner=*/false);

  Parameters params;
  const ScopedCurrentPath cwd(case_dir);
  ASSERT_NO_THROW(params.read_xml(xml_path.string()));
  application::core::SimulationBuilder builder(params);
  try {
    (void)builder.build();
    FAIL() << "Expected missing physical velocity owner to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find(
                  "references unknown physical velocity field 'Velocity'"),
              std::string::npos)
        << error.what();
  }

  std::error_code ec;
  fs::remove(xml_path, ec);
#endif
}

TEST(OpenVesselExamples, UnfittedFreeSurfaceBuilderAcceptsSurfaceTension)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  // The capillary form is SurfaceStress, which reads no curvature.
  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  const auto xml_path = writeUnfittedGuardRegressionXml(
      case_dir,
      "surface_tension",
      {{"Surface_tension", "0.0728"}});

  Parameters params;
  {
    const ScopedCurrentPath cwd(case_dir);
    ASSERT_NO_THROW(params.read_xml(xml_path.string()));
    application::core::SimulationBuilder builder(params);
    auto components = builder.build();

    ASSERT_TRUE(components.fe_system);
    const auto phi = components.fe_system->findFieldByName("phi");
    ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);

    svmp::FE::interfaces::GeneratedInterfaceMarkerKey key{};
    key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
    key.domain_id = "open_vessel_surface";
    const int interface_marker =
        svmp::FE::interfaces::stableGeneratedInterfaceMarker(key);

    const auto& equations =
        components.fe_system->operatorDefinition("equations");
    const auto has_interface_traction =
        std::any_of(equations.interface_faces.begin(),
                    equations.interface_faces.end(),
                    [interface_marker](const auto& term) {
                      return term.marker == interface_marker;
                    });

    EXPECT_TRUE(has_interface_traction);
    EXPECT_TRUE(components.fe_system->formInstallCellDomainRestrictions().empty());
  }

  std::error_code ec;
  fs::remove(xml_path, ec);
#endif
}

TEST(OpenVesselExamples, UnfittedFreeSurfaceBuilderRejectsMultipleActiveDomains)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  ensure_mpi_initialized_for_open_vessel_builder();

  const auto case_dir = openVesselCaseDir("unfitted_level_set");
  const auto xml_path = writeUnfittedGuardRegressionXml(
      case_dir,
      "multiple_active_domains",
      {},
      /*append_second_active_free_surface=*/true);

  Parameters params;
  const ScopedCurrentPath cwd(case_dir);
  ASSERT_NO_THROW(params.read_xml(xml_path.string()));
  application::core::SimulationBuilder builder(params);
  try {
    (void)builder.build();
    FAIL() << "Expected multiple active-domain free surfaces to be rejected";
  } catch (const std::invalid_argument& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("at most one active-domain free surface"),
              std::string::npos);
  }

  std::error_code ec;
  fs::remove(xml_path, ec);
#endif
}

TEST(OpenVesselExamples, FittedAleMeshNitscheDeckBuildsMeshMotionOopInputs)
{
  const auto case_dir = openVesselCaseDir("fitted_ale") /
                        "spheric_test10_lateral_water_1x_2d_meshnitsche";
  tinyxml2::XMLDocument doc;
  ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
  auto* root = doc.FirstChildElement("svMultiPhysicsFile");
  ASSERT_NE(root, nullptr);

  auto mesh = makeTranslatorQuadMesh();
  const std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{{"tank", mesh}};

  auto mesh_motion_params = equationParametersFromElement(
      mutableChildWithAttribute(*root, "Add_equation", "type", "mesh_motion"));
  const auto mesh_motion_input =
      application::translators::EquationTranslator::buildInput(
          *mesh_motion_params,
          meshes);
  EXPECT_EQ(mesh_motion_input.equation_type, "mesh_motion");
  EXPECT_EQ(mesh_motion_input.equation_params.at("Model").value, "Harmonic");
  EXPECT_EQ(mesh_motion_input.equation_params.at("Field_name").value,
            "mesh_displacement");
  EXPECT_EQ(mesh_motion_input.equation_params.at("Kappa").value, "1");
  EXPECT_EQ(mesh_motion_input.equation_params.at("Harmonic_quantity").value,
            "velocity");
  ASSERT_EQ(mesh_motion_input.boundary_conditions.size(), 3u);
}

TEST(OpenVesselExamples, FittedAleMeshNitscheDecksDeclareSlidingWallsAndDisjointFaces)
{
  // The MeshNitsche fitted SPHERIC Test 10 decks
  // (generate_spheric_test10_fitted_decks.py).
  struct DeckExpectation {
    std::string case_name;
    int dim;
    std::vector<std::pair<std::string, std::string>> walls;  // name, Effective_direction
  };
  const std::vector<DeckExpectation> decks = {
      {"spheric_test10_lateral_water_1x_2d_meshnitsche",
       2,
       {{"wall_left", "1 0"}, {"wall_right", "1 0"}, {"wall_bottom", "0 1"}}},
      {"spheric_test10_lateral_water_1x_meshnitsche",
       3,
       {{"wall_left", "1 0 0"},
        {"wall_right", "1 0 0"},
        {"wall_bottom", "0 1 0"},
        {"wall_front", "0 0 1"},
        {"wall_back", "0 0 1"}}},
  };

  for (const auto& expected : decks) {
    SCOPED_TRACE(expected.case_name);
    const auto case_dir = openVesselCaseDir("fitted_ale") / expected.case_name;
    tinyxml2::XMLDocument doc;
    ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
    const auto* root = doc.FirstChildElement("svMultiPhysicsFile");
    ASSERT_NE(root, nullptr);
    EXPECT_TRUE(fs::exists(case_dir / "benchmark.json"));

    const auto& general = child(*root, "GeneralSimulationParameters");
    expectText(general, "Use_new_OOP_solver", "true");
    expectText(general, "Number_of_spatial_dimensions", std::to_string(expected.dim));

    const auto& mesh = childWithAttribute(*root, "Add_mesh", "name", "tank");
    expectReferencedFileExists(case_dir, mesh, "Mesh_file_path");
    for (const auto& [wall, direction] : expected.walls) {
      (void)direction;
      expectFace(case_dir, mesh, wall);
    }
    expectFace(case_dir, mesh, "free_surface");
    const auto mesh_path = case_dir / text(mesh, "Mesh_file_path");
    for (const auto* field : {"GlobalNodeID", "Pressure", "Velocity", "mesh_displacement",
                              "mesh_velocity"}) {
      EXPECT_TRUE(fileContains(mesh_path, std::string("Name=\"") + field + "\"")) << field;
    }

    // The fluid registers before mesh_motion (MeshNitsche consistency term).
    const auto* first_equation = root->FirstChildElement("Add_equation");
    ASSERT_NE(first_equation, nullptr);
    EXPECT_STREQ(first_equation->Attribute("type"), "fluid");

    const auto& fluid = childWithAttribute(*root, "Add_equation", "type", "fluid");
    expectText(fluid, "Enable_ALE", "true");
    expectText(fluid, "Mesh_displacement_field", "mesh_displacement");
    expectText(fluid, "Hydrostatic_pressure_initialization", "false");
    EXPECT_EQ(fluid.FirstChildElement("Node_pressure_constraints"), nullptr)
        << "the free-surface traction fixes the pressure level";
    EXPECT_EQ(fluid.FirstChildElement("Momentum_source_temporal_and_spatial_values_file_path"),
              nullptr)
        << "the committed deck holds the tank at rest";
    expectFreeSurfaceFsilsGmresSolver(fluid);
    const auto& free_surface = expectBoundaryCondition(fluid, "free_surface", "Free_surface");
    expectText(free_surface, "Implementation", "FittedALE");
    // A fitted free surface always uses the MeshNitsche normal enforcement;
    // the decks state no enforcement or normal kinematic policy, and the
    // Fitted_ALE profile states gamma_N = 10 and a free tangential mesh
    // (decision D47, P4).
    EXPECT_EQ(free_surface.FirstChildElement("Kinematic_enforcement"), nullptr);
    expectText(free_surface, "Free_surface_profile", "Fitted_ALE@1");
    expectResolvedText(free_surface, "Kinematic_nitsche_gamma", "10", "Fitted_ALE@1",
                       FreeSurfaceProfileElement::Boundary);
    expectResolvedText(free_surface, "Tangential_mesh_policy", "Free", "Fitted_ALE@1",
                       FreeSurfaceProfileElement::Boundary);
    EXPECT_EQ(free_surface.FirstChildElement("Normal_kinematic_policy"),
              nullptr);
    expectText(free_surface, "Surface_tension", "0.0");
    expectText(free_surface, "External_pressure", "0.0");

    const auto& mesh_motion = childWithAttribute(*root, "Add_equation", "type", "mesh_motion");
    expectText(mesh_motion, "Model", "Harmonic");
    expectText(mesh_motion, "Harmonic_quantity", "velocity");
    expectText(mesh_motion, "Kappa", "1");
    EXPECT_FALSE(hasChildWithAttribute(mesh_motion, "Add_BC", "name", "free_surface"));
    for (const auto& [wall, direction] : expected.walls) {
      SCOPED_TRACE(wall);
      for (const auto* equation : {&fluid, &mesh_motion}) {
        const auto& bc = expectBoundaryCondition(*equation, wall, "Dir");
        expectText(bc, "Value", "0.0");
        expectText(bc, "Effective_direction", direction);
      }
    }

#if defined(MESH_HAS_VTK)
    // Every boundary face is in exactly one face file, so each face set keeps
    // its label and no overlap is reported.
    ensure_mpi_initialized_for_open_vessel_builder();
    MeshParameters mesh_params;
    mesh_params.name.set("tank");
    mesh_params.mesh_file_path.set((case_dir / text(mesh, "Mesh_file_path")).string());
    std::vector<std::string> names;
    for (const auto* face = mesh.FirstChildElement("Add_face"); face != nullptr;
         face = face->NextSiblingElement("Add_face")) {
      auto* params = new FaceParameters();
      params->name.set(face->Attribute("name"));
      params->face_file_path.set((case_dir / text(*face, "Face_file_path")).string());
      mesh_params.face_parameters.push_back(params);
      names.emplace_back(face->Attribute("name"));
    }
    testing::internal::CaptureStderr();
    const auto loaded = application::translators::MeshTranslator::loadMesh(mesh_params);
    const auto warnings = testing::internal::GetCapturedStderr();
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(warnings.find("are also listed in face file"), std::string::npos) << warnings;
    for (const auto& name : names) {
      const auto label = loaded->base().label_from_name(name);
      ASSERT_NE(label, svmp::INVALID_LABEL) << name;
      const auto labeled = loaded->base().faces_with_label(label).size();
      EXPECT_GT(labeled, 0u) << name;
      EXPECT_EQ(labeled, loaded->base().get_set(svmp::EntityKind::Face, name).size()) << name;
    }
#endif
  }
}

TEST(OpenVesselExamples, LiteratureValidationCasesDeclareGeneratedMeshes)
{
  // The unfitted SPHERIC validation decks written by
  // generate_validation_meshes.py (the fitted SPHERIC Test 10 decks are checked
  // by FittedAleMeshNitscheDecksDeclareSlidingWallsAndDisjointFaces): Test 02,
  // 05 (a 2D section, decision D51) and 10 with disjoint face files, the current level-set protocol (D55
  // extension, D14 reconciliation, D21 patch bounds, D39 redistancing), no
  // retired keys, free-slip walls (D58: only the normal velocity is fixed;
  // the Test 02 obstacle is one face file per plane), the FSILS GMRES fluid
  // solver (D64 item 1) and, in 3D, the halo of the small-cut aggregation
  // stencil (18 ghost layers).
  struct CaseExpectation {
    std::string representation_dir;
    std::string case_name;
    int dimension;
    bool top_wall_bc;
    std::string level_set_velocity_source;
    std::string ghost_layers;  // empty: no <Ghost_layers>
    std::vector<std::string> faces;
  };

  const std::vector<std::string> obstacle_faces = {
      "obstacle_xmin", "obstacle_xmax", "obstacle_zmin", "obstacle_zmax", "obstacle_top"};
  const std::vector<CaseExpectation> cases = {
      {"unfitted_level_set",
       "spheric_test10_lateral_water_1x",
       3,
       true,
       "prescribed_data",
       "18",
       {"wall_left", "wall_right", "wall_bottom", "wall_front", "wall_back",
        "wall_top"}},
      {"unfitted_level_set",
       "spheric_test05_wet_bed_d18",
       2,
       false,
       "prescribed_data",
       "",
       {"wall_left", "wall_right", "wall_bottom", "wall_top"}},
      {"unfitted_level_set",
       "spheric_test05_wet_bed_d38",
       2,
       false,
       "prescribed_data",
       "",
       {"wall_left", "wall_right", "wall_bottom", "wall_top"}},
      {"unfitted_level_set",
       "spheric_test02_dambreak_obstacle",
       3,
       false,
       "prescribed_data",
       "18",
       {"wall_left", "wall_right", "wall_bottom", "wall_front", "wall_back",
        "wall_top", "obstacle_xmin", "obstacle_xmax", "obstacle_zmin",
        "obstacle_zmax", "obstacle_top"}},
  };
  // The coordinate axis of each face's normal: the free-slip component.
  const auto normal_axis = [](std::string_view face) {
    if (face == "wall_left" || face == "wall_right" || face == "obstacle_xmin" ||
        face == "obstacle_xmax") {
      return 0;
    }
    if (face == "wall_bottom" || face == "wall_top" || face == "obstacle_top") {
      return 1;
    }
    return 2;
  };

  for (const auto& expected : cases) {
    SCOPED_TRACE(expected.representation_dir + "/" + expected.case_name);
    const auto case_dir =
        openVesselCaseDir(expected.representation_dir) / expected.case_name;
    tinyxml2::XMLDocument doc;
    ASSERT_NO_THROW(loadXml(case_dir / "solver.xml", doc));
    const auto* root = doc.FirstChildElement("svMultiPhysicsFile");
    ASSERT_NE(root, nullptr);
    EXPECT_TRUE(fs::exists(case_dir / "benchmark.json"));

    const auto& general = child(*root, "GeneralSimulationParameters");
    expectText(general, "Use_new_OOP_solver", "true");
    expectText(general,
               "Number_of_spatial_dimensions",
               std::to_string(expected.dimension));

    const auto& mesh = childWithAttribute(*root, "Add_mesh", "name", "tank");
    expectReferencedFileExists(case_dir, mesh, "Mesh_file_path");
    if (expected.ghost_layers.empty()) {
      EXPECT_EQ(mesh.FirstChildElement("Ghost_layers"), nullptr);
    } else {
      expectText(mesh, "Ghost_layers", expected.ghost_layers);
    }
    // The face files are disjoint, so no deck needs the D35 opt-out.
    EXPECT_EQ(mesh.FirstChildElement("Allow_overlapping_face_files"), nullptr);
    std::size_t declared_faces = 0;
    for (const auto* face = mesh.FirstChildElement("Add_face"); face != nullptr;
         face = face->NextSiblingElement("Add_face")) {
      ++declared_faces;
    }
    EXPECT_EQ(declared_faces, expected.faces.size());
    for (const auto& face : expected.faces) {
      expectFace(case_dir, mesh, face);
    }

    const auto mesh_path = case_dir / text(mesh, "Mesh_file_path");
    EXPECT_TRUE(fileContains(mesh_path, "Name=\"GlobalNodeID\""));
    EXPECT_TRUE(fileContains(mesh_path, "Name=\"Pressure\""));
    EXPECT_TRUE(fileContains(mesh_path, "Name=\"Velocity\""));
    EXPECT_TRUE(fileContains(mesh_path, "Name=\"phi\""));

    const auto& fluid = childWithAttribute(*root, "Add_equation", "type", "fluid");
    EXPECT_EQ(fluid.FirstChildElement("Node_pressure_constraints"), nullptr);
    expectFreeSurfaceFsilsGmresSolver(fluid);
    for (const auto& face : expected.faces) {
      const bool wall = startsWith(face, "wall_") || startsWith(face, "obstacle_");
      if (!wall || (!expected.top_wall_bc && face == "wall_top")) {
        continue;
      }
      SCOPED_TRACE(face);
      const auto& bc = expectBoundaryCondition(fluid, face, "Dir");
      // Free-slip (D58): a zero condition on the normal component only.
      expectText(bc, "Value", "0.0");
      std::string mask;
      for (int axis = 0; axis < expected.dimension; ++axis) {
        mask += (axis == 0 ? "" : " ");
        mask += axis == normal_axis(face) ? "1" : "0";
      }
      expectText(bc, "Effective_direction", mask);
    }
    if (!expected.top_wall_bc) {
      EXPECT_FALSE(hasChildWithAttribute(fluid, "Add_BC", "name", "wall_top"))
          << "wall_top must remain open (natural traction)";
    }
    EXPECT_FALSE(hasChildWithAttribute(fluid, "Add_BC", "name", "obstacle"))
        << "the obstacle is one face file per plane";

    const auto& free_surface =
        expectBoundaryCondition(fluid, "free_surface", "Free_surface");
    expectText(free_surface, "Implementation", "UnfittedLevelSet");

    const auto& level_set =
        childWithAttribute(*root, "Add_equation", "type", "level_set");
    const auto expected_jit_options =
        std::string("jit=true; jit_specialization=true");
    expectText(level_set, "Module_options", expected_jit_options);
    expectText(fluid, "Module_options", expected_jit_options);
    // The decks name the Gravity_wave method profile (decision D47, P4).
    constexpr std::string_view profile = "Gravity_wave@1";
    constexpr auto equation = FreeSurfaceProfileElement::LevelSetEquation;
    expectText(free_surface, "Free_surface_profile", profile);
    expectText(level_set, "Level_set_field_name", "phi");
    expectResolvedText(level_set, "Velocity_source", expected.level_set_velocity_source,
                       profile, equation);
    expectReviewedP1LevelSetTransportControls(level_set, profile);
    // The current level-set protocol: the harmonic PDE extension (D55), the
    // kinematic reconciliation (D14), the sign-definite patch bounds (D21) and
    // the triggered interface-preserving redistancing (D39).
    expectResolvedText(level_set, "Advection_velocity_extension_method", "pde_harmonic",
                       profile, equation);
    expectResolvedText(level_set, "Advection_velocity_extension_coupling", "monolithic",
                       profile, equation);
    expectResolvedText(level_set, "Enable_kinematic_reconciliation", "true", profile,
                       equation);
    expectText(level_set, "Enable_sign_definite_patch_bounds", "true");
    expectText(level_set, "Enable_interface_preserving_redistancing", "true");
    // The retired algorithms (D47, D51, D55) are not mentioned at all.
    for (const auto* element = level_set.FirstChildElement(); element != nullptr;
         element = element->NextSiblingElement()) {
      const std::string_view name = element->Name();
      for (const std::string_view retired :
           {"Enable_discontinuity_capturing", "Discontinuity_capturing_",
            "Enable_bound_preserving_limiter", "Bound_preserving_",
            "Enable_reinitialization", "Reinitialization_",
            "Enable_volume_correction", "Volume_correction_",
            "Use_wet_extension_advection_velocity", "Wet_extension_"}) {
        EXPECT_FALSE(startsWith(name, retired)) << name;
      }
    }
    if (startsWith(expected.case_name, "spheric_test05_wet_bed_")) {
      expectBoundaryCondition(level_set, "wall_top", "LevelSetOutflow");
      EXPECT_TRUE(fileContains(case_dir / "pressure_gauge.csv",
                               "node_id,pressure"));
      EXPECT_TRUE(fileContains(case_dir / "benchmark.json",
                               "\"pressure_gauge\""));
      EXPECT_TRUE(fileContains(case_dir / "benchmark.json",
                               "\"pressure_constraint_enabled\": false"));
    }
    // The hydrostatic field is the Navier-Stokes pressure (decision D60).
    EXPECT_EQ(fluid.FirstChildElement("Hydrostatic_pressure_field_name"), nullptr);
    expectText(free_surface, "Generated_interface_domain_id", "open_vessel_surface");
    expectResolvedText(free_surface, "Small_cut_aggregation", "true", profile,
                       FreeSurfaceProfileElement::Boundary);
    expectText(free_surface, "Active_domain", "LevelSetNegative");
    for (const char* name : {"Active_domain_method", "Enable_velocity_extension",
                             "Velocity_extension_diffusivity", "Kinematic_enforcement"}) {
      EXPECT_EQ(free_surface.FirstChildElement(name), nullptr) << name;
    }

#if defined(MESH_HAS_VTK)
    // Every boundary face is in exactly one face file, so each face set keeps
    // its label and no overlap is reported.
    ensure_mpi_initialized_for_open_vessel_builder();
    MeshParameters mesh_params;
    mesh_params.name.set("tank");
    mesh_params.mesh_file_path.set(mesh_path.string());
    std::vector<std::string> names;
    for (const auto* face = mesh.FirstChildElement("Add_face"); face != nullptr;
         face = face->NextSiblingElement("Add_face")) {
      auto* params = new FaceParameters();
      params->name.set(face->Attribute("name"));
      params->face_file_path.set((case_dir / text(*face, "Face_file_path")).string());
      mesh_params.face_parameters.push_back(params);
      names.emplace_back(face->Attribute("name"));
    }
    testing::internal::CaptureStderr();
    const auto loaded = application::translators::MeshTranslator::loadMesh(mesh_params);
    const auto warnings = testing::internal::GetCapturedStderr();
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(warnings.find("are also listed in face file"), std::string::npos) << warnings;
    for (const auto& name : names) {
      const auto label = loaded->base().label_from_name(name);
      ASSERT_NE(label, svmp::INVALID_LABEL) << name;
      const auto labeled = loaded->base().faces_with_label(label).size();
      EXPECT_GT(labeled, 0u) << name;
      EXPECT_EQ(labeled, loaded->base().get_set(svmp::EntityKind::Face, name).size()) << name;
    }
#endif
  }
}

namespace {

// A static drop built in code: a drop of radius 0.3 at the centre of the unit square, on n x n squares of two right
// triangles each, with one no-slip wall face around the square (on the inactive side) and the free-surface boundary
// and capillary profile of the static_drop_2d deck (surface tension 1, density 1, viscosity 0.4), steps of 0.02 from a
// start time, interpreted kernels, a direct linear solve.  The level set is transported by the velocity, or held as
// data initialized from the mesh, so that the interface and the cut topology stay fixed.
struct CodeBuiltDrop {
  std::string scheme{"GeneralizedAlpha"};
  int steps{4};
  double start_time{0.0};
  bool fixed_interface{false};
  int cells{6};
};

/// Runs @p drop in process in a fresh directory and returns rank 0's standard output.
std::string runCodeBuiltDrop(const CodeBuiltDrop& drop)
{
  ensure_mpi_initialized_for_open_vessel_builder();
  const auto temp = fs::temp_directory_path() /
                    ("svmp_code_built_drop_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(temp);
  struct Cleanup {
    fs::path directory;
    ~Cleanup() { std::error_code ec; fs::remove_all(directory, ec); }
  } cleanup{temp};
  const ScopedCurrentPath cwd(temp);
  const int n = drop.cells;
  {
    std::ofstream mesh("drop.vtu");
    mesh.imbue(std::locale::classic());
    mesh << std::setprecision(17);
    const int points = (n + 1) * (n + 1);
    mesh << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
            "<UnstructuredGrid><Piece NumberOfPoints=\"" << points << "\" NumberOfCells=\"" << 2 * n * n
         << "\"><PointData><DataArray type=\"Int64\" Name=\"GlobalNodeID\" format=\"ascii\">";
    for (int p = 0; p < points; ++p) mesh << p << ' ';
    mesh << "</DataArray><DataArray type=\"Float64\" Name=\"phi\" format=\"ascii\">";
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i)
        mesh << std::hypot(double(i) / n - .5, double(j) / n - .5) - .3 << ' ';
    mesh << "</DataArray></PointData><CellData><DataArray type=\"Int64\" Name=\"GlobalElementID\" format=\"ascii\">";
    for (int c = 0; c < 2 * n * n; ++c) mesh << c << ' ';
    mesh << "</DataArray></CellData><Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">";
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i)
        mesh << double(i) / n << ' ' << double(j) / n << " 0 ";
    mesh << "</DataArray></Points><Cells><DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">";
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const int a = j * (n + 1) + i;
        mesh << a << ' ' << a + 1 << ' ' << a + n + 2 << ' ' << a << ' ' << a + n + 2 << ' ' << a + n + 1 << ' ';
      }
    mesh << "</DataArray><DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">";
    for (int c = 1; c <= 2 * n * n; ++c) mesh << 3 * c << ' ';
    mesh << "</DataArray><DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">";
    for (int c = 0; c < 2 * n * n; ++c) mesh << "5 ";
    mesh << "</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>\n";
  }
  {
    // The wall: every boundary edge with its two vertices (by global vertex id) and its cell (the first triangle of
    // a square holds its bottom and right edges, the second its left and top edges).
    std::vector<std::array<int, 3>> edges;  // vertex, vertex, cell
    for (int i = 0; i < n; ++i) {
      edges.push_back({i, i + 1, 2 * i});
      const int top = n * (n + 1) + i;
      edges.push_back({top, top + 1, 2 * ((n - 1) * n + i) + 1});
    }
    for (int j = 0; j < n; ++j) {
      const int left = j * (n + 1);
      edges.push_back({left, left + n + 1, 2 * (j * n) + 1});
      const int right = j * (n + 1) + n;
      edges.push_back({right, right + n + 1, 2 * (j * n + n - 1)});
    }
    std::map<int, int> local;
    for (const auto& edge : edges)
      for (int k = 0; k < 2; ++k) local.emplace(edge[k], 0);
    int next = 0;
    for (auto& entry : local) entry.second = next++;
    std::ofstream face("wall.vtp");
    face.imbue(std::locale::classic());
    face << std::setprecision(17);
    face << "<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\"><PolyData>"
            "<Piece NumberOfPoints=\"" << local.size() << "\" NumberOfVerts=\"0\" NumberOfLines=\"" << edges.size()
         << "\" NumberOfStrips=\"0\" NumberOfPolys=\"0\"><PointData><DataArray type=\"Int64\" Name=\"GlobalNodeID\" "
            "format=\"ascii\">";
    for (const auto& entry : local) face << entry.first << ' ';
    face << "</DataArray></PointData><CellData><DataArray type=\"Int64\" Name=\"GlobalElementID\" format=\"ascii\">";
    for (const auto& edge : edges) face << edge[2] << ' ';
    face << "</DataArray></CellData><Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">";
    for (const auto& entry : local)
      face << double(entry.first % (n + 1)) / n << ' ' << double(entry.first / (n + 1)) / n << " 0 ";
    face << "</DataArray></Points><Lines><DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">";
    for (const auto& edge : edges) face << local.at(edge[0]) << ' ' << local.at(edge[1]) << ' ';
    face << "</DataArray><DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">";
    for (std::size_t e = 1; e <= edges.size(); ++e) face << 2 * e << ' ';
    face << "</DataArray></Lines></Piece></PolyData></VTKFile>\n";
  }
  {
    std::ofstream xml("solver.xml");
    xml.imbue(std::locale::classic());
    xml << std::setprecision(17);
    xml << R"xml(<?xml version="1.0"?>
<svMultiPhysicsFile version="0.1"><GeneralSimulationParameters>
<Use_new_OOP_solver>true</Use_new_OOP_solver><Continue_previous_simulation>false</Continue_previous_simulation>
<Number_of_spatial_dimensions>2</Number_of_spatial_dimensions>
<Number_of_time_steps>)xml" << drop.steps << R"xml(</Number_of_time_steps><Time_step_size>0.02</Time_step_size>
<Start_time>)xml" << drop.start_time << R"xml(</Start_time>
<Transient_time_integration_scheme>)xml" << drop.scheme << R"xml(</Transient_time_integration_scheme>
<Spectral_radius_of_infinite_time_step>0.5</Spectral_radius_of_infinite_time_step>
<Save_results_to_VTK_format>false</Save_results_to_VTK_format><Start_saving_after_time_step>0</Start_saving_after_time_step>
<Increment_in_saving_restart_files>0</Increment_in_saving_restart_files><Verbose>1</Verbose>
</GeneralSimulationParameters><Add_mesh name="box"><Mesh_file_path>drop.vtu</Mesh_file_path>
<Add_face name="wall"><Face_file_path>wall.vtp</Face_file_path></Add_face></Add_mesh>
<Add_equation type="level_set"><Coupled>true</Coupled><Min_iterations>1</Min_iterations><Max_iterations>4</Max_iterations>
<Tolerance>1.0e-4</Tolerance><Module_options>jit=false</Module_options><Level_set_field_name>phi</Level_set_field_name>
)xml" << (drop.fixed_interface ? "<Level_set_source>prescribed_data</Level_set_source>\n" : "") << R"xml(<LS type="Direct"><Linear_algebra type="eigen"><Preconditioner>none</Preconditioner></Linear_algebra></LS>
</Add_equation>
<Add_equation type="fluid"><Coupled>true</Coupled><Min_iterations>1</Min_iterations><Max_iterations>8</Max_iterations>
<Tolerance>1.0e-4</Tolerance><Module_options>jit=false</Module_options><Density>1</Density>
<Force_x>0.0</Force_x><Force_y>0.0</Force_y><Force_z>0.0</Force_z><Viscosity model="Constant"><Value>0.4</Value></Viscosity>
<LS type="Direct"><Linear_algebra type="eigen"><Preconditioner>none</Preconditioner></Linear_algebra></LS>
<Add_BC name="wall"><Type>Dir</Type><Value>0.0</Value></Add_BC>
<Add_BC name="free_surface"><Type>Free_surface</Type><Implementation>UnfittedLevelSet</Implementation>
<Free_surface_profile>Capillary@1</Free_surface_profile><Level_set_field_name>phi</Level_set_field_name>
<Generated_interface_domain_id>code_built_drop</Generated_interface_domain_id><Active_domain>LevelSetNegative</Active_domain>
<External_pressure>0</External_pressure><Surface_tension>1</Surface_tension></Add_BC>
</Add_equation></svMultiPhysicsFile>
)xml";
  }
  testing::internal::CaptureStdout();
  try {
    application::core::ApplicationDriver::run((temp / "solver.xml").string());
  } catch (...) {
    const auto partial = testing::internal::GetCapturedStdout();
    ADD_FAILURE() << "the code-built drop run threw; its last output:\n"
                  << partial.substr(partial.size() > 4000 ? partial.size() - 4000 : 0);
    throw;
  }
  return testing::internal::GetCapturedStdout();
}

/// The lines of @p log that print the record @p diagnostic with @p status ("" for any status).
std::vector<std::string> recordLines(const std::string& log, std::string_view diagnostic, std::string_view status = {})
{
  const std::string key = " diagnostic=" + std::string(diagnostic) + " ";
  const std::string state = status.empty() ? std::string{} : " status=" + std::string(status) + " ";
  std::vector<std::string> out;
  std::istringstream lines(log);
  for (std::string line; std::getline(lines, line);) {
    if (line.find(key) == std::string::npos) continue;
    if (!state.empty() && (line + " ").find(state) == std::string::npos) continue;
    out.push_back(line);
  }
  return out;
}

/// The value of the field @p key of @p line as a real (NaN when absent).
double recordReal(const std::string& line, std::string_view key)
{
  const auto text = svmp::FE::test::lineFieldValue(line, key);
  return text.empty() ? std::numeric_limits<double>::quiet_NaN() : std::stod(text);
}

/// The steps of @p lines, read from their field @p key, in order.
std::vector<int> recordSteps(const std::vector<std::string>& lines, std::string_view key = "step")
{
  std::vector<int> out;
  for (const auto& line : lines) out.push_back(std::stoi(svmp::FE::test::lineFieldValue(line, key)));
  return out;
}

/// The number of lines of @p log that print the record @p diagnostic at the provenance @p provenance.
std::size_t recordsAtProvenance(const std::string& log, std::string_view diagnostic, std::string_view provenance)
{
  std::size_t count = 0;
  for (const auto& line : recordLines(log, diagnostic)) {
    if (svmp::FE::test::lineFieldValue(line, "provenance") == provenance) ++count;
  }
  return count;
}

/// The energy-law terms of every accepted step's functional record (R2.6) after the first: the printed identity
/// residual is the law identity's (its row passes, or the run would have thrown), within round-off of the identity's
/// left side; the inertia work is the difference of the pairing halves; the remainder and the halves are
/// nonnegative.  Returns the accepted steps it read.
std::vector<int> expectLawTermsOfEveryStep(const std::string& log)
{
  std::vector<int> steps;
  for (const auto& line : recordLines(log, "free_surface_discrete_functional_history")) {
    const int step = std::stoi(svmp::FE::test::lineFieldValue(line, "accepted_step"));
    if (step == 0) continue;
    SCOPED_TRACE(::testing::Message() << "accepted step " << step);
    steps.push_back(step);
    const double left = recordReal(line, "energy_law_identity_left");
    const double sum = recordReal(line, "energy_law_pairing_sum_square");
    const double difference = recordReal(line, "energy_law_pairing_difference_square");
    const double remainder = recordReal(line, "energy_law_remainder");
    const double after = recordReal(line, "energy_law_energy_after");
    const double before = recordReal(line, "energy_law_energy_before");
    bool finite = true;
    for (const double value : {left, sum, difference, remainder, after, before}) {
      finite = finite && std::isfinite(value);
      EXPECT_GE(value, 0.0);
    }
    EXPECT_TRUE(finite) << line;
    if (!finite) continue;
    const double eps = std::numeric_limits<double>::epsilon();
    EXPECT_LE(std::abs(recordReal(line, "energy_law_step_integrated_inertia_work") - (sum - difference)),
              4.0 * eps * (sum + difference));
    EXPECT_LE(std::abs(recordReal(line, "energy_law_kinetic_identity_residual")),
              1.0e3 * eps * (left + after + remainder));
    EXPECT_LE(std::abs((sum + before) - left), 4.0 * eps * left);
  }
  return steps;
}

/// The energy balance of every accepted step after the first, from the records the step prints, channel by channel
/// as the free-surface energy catalogue declares it (no record publishes the complete balance: a run with interface
/// maintenance, velocity extension and a moving cut does not meet its requirements): the stored change of the kinetic,
/// gravitational, surface and Young-wall energies (R2.6 at n-1 and n), plus dt times the dissipation rates, minus the
/// external works (dt times the exterior-pressure power; the body-force work of R2.133), minus the numerical works
/// (the law's time-discretization loss and kinetic transport input, the gravitational and surface transport couplings
/// against dt times the endpoint powers, and the residual works of R2.133).  Each step's residual is divided by its
/// scale, the sum of the magnitudes of those terms.  Returns the relative residual of each step, printed.
std::vector<double> stepBalances(const std::string& log)
{
  const auto field = [](const std::string& line, std::string_view key) {
    const auto text = svmp::FE::test::lineFieldValue(line, key);
    return text.empty() ? 0.0 : std::stod(text);
  };
  std::map<int, std::string> history;
  for (const auto& line : recordLines(log, "free_surface_discrete_functional_history"))
    history[std::stoi(svmp::FE::test::lineFieldValue(line, "accepted_step"))] = line;
  std::vector<double> out;
  for (const auto& work : recordLines(log, "free_surface_residual_work_stage", "accepted")) {
    const int step = std::stoi(svmp::FE::test::lineFieldValue(work, "step"));
    if (!history.contains(step) || !history.contains(step - 1)) continue;
    const auto& a = history.at(step);
    const auto& b = history.at(step - 1);
    const double dt = field(a, "dt");
    const auto stored = [&](const std::string& line) {
      return std::array{field(line, "kinetic_energy"), field(line, "gravitational_energy"),
                        field(line, "liquid_gas_surface_energy") + field(line, "young_wall_energy")};
    };
    const auto after = stored(a), before = stored(b);
    std::vector<double> terms;  // each with the sign it enters the residual with
    for (std::size_t k = 0; k < after.size(); ++k) terms.push_back(after[k] - before[k]);
    for (const char* rate : {"bulk_viscous_dissipation_rate", "contact_stage_wall_slip_dissipation",
                             "contact_stage_line_friction_dissipation"})
      terms.push_back(dt * field(a, rate));
    terms.push_back(-dt * field(a, "exterior_pressure_power"));
    terms.push_back(-field(work, "accepted_state_nonconservative_body_force_work"));
    terms.push_back(field(a, "energy_law_time_discretization_loss"));
    terms.push_back(-(field(a, "energy_law_kinetic_transport_input") - before[0]));
    terms.push_back(-(after[1] - before[1] - dt * field(a, "gravitational_potential_power")));
    terms.push_back(-(after[2] - before[2] -
                      dt * (field(a, "endpoint_liquid_gas_surface_energy_power") +
                            field(a, "endpoint_young_wall_energy_power"))));
    for (const char* name : {"convection", "pressure_continuity", "weak_boundary", "vms_pspg", "cut_stabilization",
                             "ghost_penalty"})
      terms.push_back(-field(work, "accepted_state_" + std::string(name) + "_work"));
    double residual = 0.0, scale = 0.0;
    for (const double term : terms) {
      residual += term;
      scale += std::abs(term);
    }
    out.push_back(scale > 0.0 ? residual / scale : 0.0);
    std::printf("[energy] step %d balance residual %.3e of scale %.3e (%.3e)\n", step, residual, scale, out.back());
  }
  return out;
}

} // namespace

// A generalized-alpha energy run of a code-built drop (no contact stage, a transported interface): its integrator
// issues an energy law at an interior stage of every attempt on equal steps, so the run is armed, prints no
// not_evaluated record at construction, captures the observed stage of every attempt (the stage geometry's install
// and restore: two reinstall lines per step at the candidate's provenance), and stages and accepts the residual work
// of every step; every accepted step's record holds the law's terms, whose identity row passes, and every step's
// energy balance from its records closes to the nonlinear solve's tolerance.
TEST(OpenVesselExamples, CodeBuiltDropStagesAndAcceptsTheWorkOfEveryStepUnderAnInteriorStageLaw)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && FE_HAS_EIGEN)
  GTEST_SKIP() << "Requires the native Triangle3 mesh and Eigen";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  if (svmp::MeshComm::world().size() > 1) GTEST_SKIP() << "A serial run";
  const auto log = runCodeBuiltDrop({.scheme = "GeneralizedAlpha", .steps = 4});
  constexpr std::string_view stage = "free_surface_residual_work_stage";
  EXPECT_TRUE(recordLines(log, stage, "not_evaluated").empty());
  EXPECT_TRUE(recordLines(log, stage, "not_evaluated_attempt").empty());
  EXPECT_EQ(recordSteps(recordLines(log, stage, "staged")), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(recordSteps(recordLines(log, stage, "accepted")), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(expectLawTermsOfEveryStep(log), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(recordsAtProvenance(log, "cut_context_reinstall", "accepted_step_maintenance_candidate"), 8u);
  // What the records leave unbalanced is the nonlinear solve's: below ten times the run's Newton tolerance (1e-4)
  // of each step's energy exchange, as under the end-state law of the twin below.
  const auto balances = stepBalances(log);
  ASSERT_EQ(balances.size(), 4u);
  for (const double relative : balances) EXPECT_LE(std::abs(relative), 1.0e-3);
#endif
}

// The backward-Euler twin of the run above: its law samples the attempt's end state, so the run evaluates the law
// there without a capture (no reinstall line at the candidate's provenance) and every sample-domain term is the
// record's own: the kinetic energy after the step on the sample domain is the record's, and the transport input is
// the energy before the step on that domain.  It stages and accepts the residual work of every step.
TEST(OpenVesselExamples, CodeBuiltDropEvaluatesAnEndStateLawWithoutACapture)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && FE_HAS_EIGEN)
  GTEST_SKIP() << "Requires the native Triangle3 mesh and Eigen";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  if (svmp::MeshComm::world().size() > 1) GTEST_SKIP() << "A serial run";
  const auto log = runCodeBuiltDrop({.scheme = "BackwardEuler", .steps = 4});
  constexpr std::string_view stage = "free_surface_residual_work_stage";
  EXPECT_TRUE(recordLines(log, stage, "not_evaluated").empty());
  EXPECT_EQ(recordSteps(recordLines(log, stage, "staged")), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(recordSteps(recordLines(log, stage, "accepted")), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(expectLawTermsOfEveryStep(log), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(recordsAtProvenance(log, "cut_context_reinstall", "accepted_step_maintenance_candidate"), 0u);
  const auto balances = stepBalances(log);
  ASSERT_EQ(balances.size(), 4u);
  for (const double relative : balances) EXPECT_LE(std::abs(relative), 1.0e-3);
  for (const auto& line : recordLines(log, "free_surface_discrete_functional_history")) {
    if (svmp::FE::test::lineFieldValue(line, "accepted_step") == "0") continue;
    using svmp::FE::test::lineFieldValue;
    EXPECT_EQ(lineFieldValue(line, "energy_law_kinetic_after_on_sample_domain"),
              lineFieldValue(line, "energy_law_kinetic_after"));
    EXPECT_EQ(lineFieldValue(line, "energy_law_kinetic_transport_input"),
              lineFieldValue(line, "energy_law_kinetic_before_on_sample_domain"));
  }
#endif
}

// A generalized-alpha run whose last step is adjusted (three steps of 0.02 from t = 1000: the clock lands the last
// step on the end time, more than round-off away from the step): the integrator issues no energy law for that
// attempt (its identity holds only on equal steps), which prints one not_evaluated_attempt record with its reason and
// stages no residual work; the earlier steps stage and accept theirs, and every step still prints its complete
// energy record, so the record chain is reported to the end.
TEST(OpenVesselExamples, CodeBuiltDropPrintsAnAdjustedLastStepAsNotEvaluated)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && FE_HAS_EIGEN)
  GTEST_SKIP() << "Requires the native Triangle3 mesh and Eigen";
#else
  ensure_mpi_initialized_for_open_vessel_builder();
  if (svmp::MeshComm::world().size() > 1) GTEST_SKIP() << "A serial run";
  const auto log = runCodeBuiltDrop({.scheme = "GeneralizedAlpha", .steps = 3, .start_time = 1000.0});
  constexpr std::string_view stage = "free_surface_residual_work_stage";
  EXPECT_TRUE(recordLines(log, stage, "not_evaluated").empty());
  const auto unevaluated = recordLines(log, stage, "not_evaluated_attempt");
  ASSERT_EQ(unevaluated.size(), 1u);
  using svmp::FE::test::lineFieldValue;
  EXPECT_EQ(lineFieldValue(unevaluated[0], "step"), "3");
  EXPECT_EQ(lineFieldValue(unevaluated[0], "attempt"), "1");
  EXPECT_EQ(lineFieldValue(unevaluated[0], "reason"), "energy_law_step_change");
  EXPECT_EQ(recordSteps(recordLines(log, stage, "staged")), (std::vector<int>{1, 2}));
  EXPECT_EQ(recordSteps(recordLines(log, stage, "accepted")), (std::vector<int>{1, 2}));
  EXPECT_EQ(recordSteps(recordLines(log, "free_surface_complete_energy_record")), (std::vector<int>{1, 2, 3}));
#endif
}
