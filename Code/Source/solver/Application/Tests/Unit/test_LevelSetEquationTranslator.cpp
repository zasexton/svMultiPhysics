#include <gtest/gtest.h>

#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include "Application/Core/LevelSetEquationInputSnapshot.h"
#include "Application/Tests/Support/ConservativePhaseRegionKinds.h"
#include "Application/Core/LevelSetMaintenanceConfiguration.h"
#include "Application/Translators/EquationTranslator.h"
#include "Application/Translators/LevelSetEquationTranslator.h"
#include "FE/Backends/Interfaces/BackendFactory.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Forms/FormExpr.h"
#include "FE/Forms/JIT/JITKernelWrapper.h"
#include "FE/Forms/JIT/LLVMJITBuildInfo.h"
#include "FE/Interfaces/MaterialInterfaceTransportVelocity.h"
#include "FE/LevelSet/LevelSetConservativePhaseRegions.h"
#include "FE/Spaces/SpaceFactory.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/TimeSeries.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"
#include "Physics/Core/EquationModuleInput.h"
#include "Physics/Core/EquationModuleRegistry.h"
#include "Parameters.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "FE/Constraints/SmallCutAggregationConstraint.h"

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


namespace svmp::Physics::formulations::navier_stokes {
void forceLink_NavierStokesRegister();
}

namespace {

using svmp::FE::forms::FormExpr;
using svmp::FE::forms::FormExprNode;
using svmp::FE::forms::FormExprType;

class ScopedUnsetEnvironmentVariable {
public:
  explicit ScopedUnsetEnvironmentVariable(const char* key) : key_(key)
  {
    if (const char* value = std::getenv(key_); value != nullptr) {
      original_ = std::string(value);
    }
    unsetenv(key_);
  }

  ~ScopedUnsetEnvironmentVariable()
  {
    if (original_.has_value()) {
      setenv(key_, original_->c_str(), 1);
    } else {
      unsetenv(key_);
    }
  }

  ScopedUnsetEnvironmentVariable(const ScopedUnsetEnvironmentVariable&) =
      delete;
  ScopedUnsetEnvironmentVariable& operator=(
      const ScopedUnsetEnvironmentVariable&) = delete;

private:
  const char* key_;
  std::optional<std::string> original_{};
};

bool containsExprType(const FormExprNode* node, FormExprType target)
{
  if (node == nullptr) {
    return false;
  }
  if (node->type() == target) {
    return true;
  }
  for (const auto* child : node->children()) {
    if (containsExprType(child, target)) {
      return true;
    }
  }
  return false;
}

bool containsExprType(const FormExpr& expr, FormExprType target)
{
  return expr.isValid() && containsExprType(expr.node(), target);
}

bool formulationRecordsContain(const svmp::FE::systems::FESystem& system,
                               FormExprType target)
{
  for (const auto& record : system.formulationRecords()) {
    if (containsExprType(record.residual_expr.get(), target)) {
      return true;
    }
    for (const auto& [block, expr] : record.block_residual_exprs) {
      (void)block;
      if (containsExprType(expr.get(), target)) {
        return true;
      }
    }
  }
  return false;
}

bool containsInterfaceMarker(const FormExprNode* node, int marker)
{
  if (node == nullptr) {
    return false;
  }
  const auto found = node->interfaceMarker();
  if (found.has_value() && *found == marker) {
    return true;
  }
  for (const auto* child : node->children()) {
    if (containsInterfaceMarker(child, marker)) {
      return true;
    }
  }
  return false;
}

const svmp::FE::forms::jit::JITKernelWrapper* asJitKernel(
    const std::shared_ptr<svmp::FE::assembly::AssemblyKernel>& kernel)
{
  return dynamic_cast<const svmp::FE::forms::jit::JITKernelWrapper*>(kernel.get());
}

const svmp::FE::forms::jit::JITKernelWrapper* firstJitKernelInOperator(
    const svmp::FE::systems::FESystem& system,
    const svmp::FE::systems::OperatorTag& op)
{
  if (!system.hasOperator(op)) {
    return nullptr;
  }

  const auto& def = system.operatorDefinition(op);
  for (const auto& term : def.cells) {
    if (const auto* jit = asJitKernel(term.kernel)) {
      return jit;
    }
  }
  for (const auto& term : def.boundary) {
    if (const auto* jit = asJitKernel(term.kernel)) {
      return jit;
    }
  }
  for (const auto& term : def.interior) {
    if (const auto* jit = asJitKernel(term.kernel)) {
      return jit;
    }
  }
  for (const auto& term : def.interface_faces) {
    if (const auto* jit = asJitKernel(term.kernel)) {
      return jit;
    }
  }
  return nullptr;
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
std::shared_ptr<svmp::Mesh> makeRegistryQuadMesh()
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

  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeRegistryTriangleMesh()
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
  return svmp::create_mesh(std::move(base));
}

svmp::Physics::EquationModuleInput
makeMaintenanceCompatibilityInput(const std::shared_ptr<svmp::Mesh>& mesh)
{
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "triangle";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
  return input;
}

template <typename ExpectedException, typename Action>
std::string maintenanceCompatibilityExceptionMessage(Action&& action)
{
  try {
    std::forward<Action>(action)();
  } catch (const ExpectedException& error) {
    return error.what();
  } catch (const std::exception& error) {
    ADD_FAILURE() << "Unexpected exception category: " << error.what();
    return {};
  } catch (...) {
    ADD_FAILURE() << "Unexpected non-standard exception category.";
    return {};
  }
  ADD_FAILURE() << "Expected an exception.";
  return {};
}

std::shared_ptr<svmp::Mesh> makeRegistryBiquadraticQuadMesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      1.0, 1.0,
      0.0, 1.0,
      0.5, 0.0,
      1.0, 0.5,
      0.5, 1.0,
      0.0, 0.5,
      0.5, 0.5,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 9};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 2, 3, 4, 5, 6, 7, 8};

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Quad;
  shape.num_corners = 4;
  shape.order = 2;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}
#endif

} // namespace

TEST(FreeSurfacePhaseRegionBoxes, CanonicalizesMorphologyAndRejectsUnknownKinds) {
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  const auto boxes = svmp::FE::level_set::parseLevelSetPhaseRegionBoxes(
      "a|Wall Film|*|*|*|*|*|*;b|satellite|*|*|*|*|*|*;"
      "c|Resolved-Satellite|*|*|*|*|*|*;d|SHEET|*|*|*|*|*|*;"
      "e|Rim|*|*|*|*|*|*;f|Observer|*|*|*|*|*|*",
      &application_test::conservativePhaseRegionKinds);
  ASSERT_EQ(boxes.size(), 6u);
  EXPECT_EQ(boxes[1].kind, fs::conservativePhaseRecordSchema.nonprimary_component);
  EXPECT_EQ(boxes[0].kind, "wall_film");
  EXPECT_EQ(boxes[1].kind, "resolved_satellite");
  EXPECT_EQ(boxes[2].kind, "resolved_satellite");
  EXPECT_EQ(boxes[3].kind, "sheet");
  EXPECT_EQ(boxes[4].kind, "rim");
  EXPECT_EQ(boxes[5].kind, "observer");
  EXPECT_THROW(svmp::FE::level_set::parseLevelSetPhaseRegionBoxes(
                   "a|not_a_kind|*|*|*|*|*|*", &application_test::conservativePhaseRegionKinds),
               std::invalid_argument);
}

TEST(LevelSetEquationTranslator, RecognizesLegacyEquationTypes)
{
  EXPECT_TRUE(application::translators::level_set::isEquationType("level_set"));
  EXPECT_TRUE(application::translators::level_set::isEquationType("levelSet"));
  EXPECT_TRUE(application::translators::level_set::isEquationType("level_set_transport"));
  EXPECT_FALSE(application::translators::level_set::isEquationType("fluid"));
}

TEST(LevelSetEquationTranslator,
     MaintenanceCompatibilitySnapshotsTypedPrecisionAndDefinedMetadata)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  EquationParameters equation;
  equation.type.set("level_set");
  Parameter<double> precise_tolerance("Conservative_phase_momentum_relative_tolerance",
                                      1.2345678901234567, false);
  precise_tolerance.set_raw_value(1.2345678901234567);
  Parameter<std::string> undefined_velocity_source("Velocity_source",
                                                   "constant", false);
  equation.params_map[precise_tolerance.name()] = &precise_tolerance;
  equation.params_map[undefined_velocity_source.name()] =
      &undefined_velocity_source;

  const auto legacy_text = equation.get_parameter_list();
  const std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{
      {"triangle", mesh}};
  const auto input = application::translators::EquationTranslator::buildInput(
      equation, meshes);

  ASSERT_EQ(legacy_text.at("Conservative_phase_momentum_relative_tolerance"),
            "1.23457");
  ASSERT_EQ(input.equation_params
                .at("Conservative_phase_momentum_relative_tolerance")
                .value,
            "1.2345678901234567");
  EXPECT_TRUE(input.equation_params
                  .at("Conservative_phase_momentum_relative_tolerance")
                  .defined);
  EXPECT_EQ(legacy_text.at("Velocity_source"), "constant");
  EXPECT_FALSE(input.equation_params.at("Velocity_source").defined);
  EXPECT_EQ(input.equation_params.at("Velocity_source").value, "constant");

  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->options.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::CoupledField);
#endif
}

TEST(LevelSetEquationTranslator,
     MaintenanceCompatibilityInstallationAppliesAllParameterLayersInOrder)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_equation"};
  input.equation_params["Conservative_phase_flux_artifact_cadence_steps"] =
      svmp::Physics::ParameterValue{true, "2"};
  input.default_domain.params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_default"};
  input.default_domain.params["Transport_form"] =
      svmp::Physics::ParameterValue{true, "conservative_divergence"};
  svmp::Physics::DomainInput domain{};
  domain.id = "liquid";
  domain.params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_domain"};
  domain.params["Conservative_phase_flux_artifact_cadence_steps"] =
      svmp::Physics::ParameterValue{true, "7"};
  input.domains.push_back(std::move(domain));

  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);

  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->options.level_set.field_name, "phi_domain");
  EXPECT_EQ(resolved->options.transport_form,
            svmp::FE::level_set::LevelSetTransportForm::ConservativeDivergence);
  EXPECT_EQ(resolved->options.conservative_phase.flux_artifact_cadence_steps,
            7);
#endif
}

TEST(LevelSetEquationTranslator,
     MaintenanceCompatibilityInstallationRetainsStrictLexicalPolicy)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.25 -0.5 3.0"};
  auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->options.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{1.25, -0.5, 3.0}));

  // Commas separate the components as well as white space.
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.0, 2.0, 3.0"};
  resolved = application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->options.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{1.0, 2.0, 3.0}));

  const auto expect_error = [&](const char* key, std::string value,
                                const std::string& reason) {
    auto invalid = makeMaintenanceCompatibilityInput(mesh);
    invalid.equation_params[key] = svmp::Physics::ParameterValue{true, value};
    EXPECT_EQ(
        (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
          (void)application::translators::level_set::resolveConfiguration(
              invalid);
        })),
        "[Level-set equation] " + std::string(key) + ": " + reason);
  };
  expect_error("Constant_velocity", "1.0 2.0",
               "expected three numbers, got '1.0 2.0'");
  expect_error("Constant_velocity", "1.0 2.0 3.0 4.0",
               "expected three numbers, got '1.0 2.0 3.0 4.0'");
  expect_error("Constant_velocity", "1.0 nan 3.0",
               "expected a finite number, got 'nan'");
  expect_error("SUPG_tau_scale", "1.25tail",
               "expected a number, got '1.25tail'");
  expect_error("SUPG_tau_scale", "nan", "expected a finite number, got 'nan'");
  expect_error("SUPG_tau_scale", "1e9999", "expected a number, got '1e9999'");

  const char* count = "Conservative_phase_flux_artifact_cadence_steps";
  expect_error(count, "2tail", "expected an integer, got '2tail'");
  expect_error(count, "999999999999999999999",
               "integer '999999999999999999999' out of range");

  input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params["Enable_SUPG"] =
      svmp::Physics::ParameterValue{true, "unrecognized"};
  // A whitespace-only value counts as absent: the default count applies.
  input.equation_params["Conservative_phase_flux_artifact_cadence_steps"] =
      svmp::Physics::ParameterValue{true, "   "};
  resolved = application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_FALSE(resolved->options.supg.enabled);
  EXPECT_EQ(resolved->options.conservative_phase.flux_artifact_cadence_steps, 1);
  input.equation_params["Conservative_phase_flux_artifact_cadence_steps"] =
      svmp::Physics::ParameterValue{true, "3"};
  resolved = application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->options.conservative_phase.flux_artifact_cadence_steps, 3);
#endif
}

TEST(LevelSetEquationTranslator,
     MaintenanceCompatibilityInstallationPreservesDefinedElementOrderContract)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params["Element_order"] =
      svmp::Physics::ParameterValue{true, "  2  "};
  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  ASSERT_TRUE(resolved->level_set_space);
  EXPECT_EQ(resolved->level_set_space->polynomial_order(), 2);

  for (const std::string raw :
       {"", "   ", "0", "2tail", "999999999999999999999"}) {
    auto invalid = makeMaintenanceCompatibilityInput(mesh);
    invalid.equation_params["Element_order"] =
        svmp::Physics::ParameterValue{true, raw};
    EXPECT_EQ(
        (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
          (void)application::translators::level_set::resolveConfiguration(
              invalid);
        })),
        "[svMultiPhysics::Application] Failed to parse positive integer "
        "value '" +
            raw + "' for Element_order.");
  }
#endif
}

TEST(LevelSetEquationTranslator,
     InstallationRejectsSeparatorOnlyVelocitySource)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  for (const std::string separator_only : {"__", "-"}) {
    auto installation_input = makeMaintenanceCompatibilityInput(mesh);
    installation_input.equation_params.erase("Constant_velocity");
    installation_input.equation_params["Velocity_source"] =
        svmp::Physics::ParameterValue{true, separator_only};
    EXPECT_EQ(
        (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
          (void)application::translators::level_set::resolveConfiguration(
              installation_input);
        })),
        "[Level-set equation] Velocity_source: expected one of "
        "coupled_field | prescribed_data | constant_vector | "
        "material_interface_phase_pair, got '" +
            separator_only + "'");
  }
#endif
}

TEST(LevelSetEquationTranslator, ReportsResolvedKeysWithTheirSource)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params.erase("Constant_velocity");
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed"};
  input.equation_params["Coupled"] = svmp::Physics::ParameterValue{true, "1"};
  input.default_domain.params["SUPG_tau_scale"] =
      svmp::Physics::ParameterValue{true, "0.25"};

  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  const auto& json = resolved->resolved_input_json;
  EXPECT_EQ(json.rfind(R"({"version":1,"equation":{"Coupled":)", 0), 0u)
      << json;
  // A key the input gives is explicit, with the input text when it is not
  // the canonical text; a key from a domain element counts as well.
  for (const std::string entry :
       {R"("Coupled":{"value":"true","source":"explicit","spelling":"Coupled","input":"1"})",
        R"("Level_set_field_name":{"value":"phi","source":"explicit","spelling":"Level_set_field_name"})",
        R"("Velocity_source":{"value":"prescribed_data","source":"explicit","spelling":"Velocity_source","input":"prescribed"})",
        R"("SUPG_tau_scale":{"value":"0.25","source":"explicit","spelling":"SUPG_tau_scale"})",
        // A value that another key selects is derived.
        R"("Auto_register_velocity_field":{"value":"true","source":"derived","origin":"resolution"})",
        R"("Enable_SUPG":{"value":"false","source":"default"})"}) {
    EXPECT_NE(json.find(entry), std::string::npos) << entry << "\n" << json;
  }

  // The transport artifact ends with the section.
  svmp::FE::systems::FESystem system(mesh);
  auto module =
      application::translators::level_set::createModule(*resolved, system);
  ASSERT_TRUE(module);
  const auto artifact = module->effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  const auto suffix = ",\"resolved\":" + json + "}";
  ASSERT_GE(artifact->json.size(), suffix.size());
  EXPECT_EQ(artifact->json.substr(artifact->json.size() - suffix.size()),
            suffix);
#endif
}

TEST(LevelSetEquationTranslator,
     InstallationAppliesVelocityKeysElementByElement)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();

  // A later element's velocity source replaces an earlier constant velocity.
  auto later_direct_input = makeMaintenanceCompatibilityInput(mesh);
  later_direct_input.equation_params.erase("Velocity_source");
  later_direct_input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.0 2.0 3.0"};
  later_direct_input.default_domain.params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  const auto later_direct_installation =
      application::translators::level_set::resolveConfiguration(
          later_direct_input);
  ASSERT_TRUE(later_direct_installation);
  EXPECT_EQ(later_direct_installation->options.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::PrescribedData);
  EXPECT_TRUE(later_direct_installation->options.advection.auto_register_field);

  // A later constant velocity replaces an earlier velocity source.
  auto later_constant_input = makeMaintenanceCompatibilityInput(mesh);
  later_constant_input.equation_params.erase("Constant_velocity");
  later_constant_input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  later_constant_input.default_domain.params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "4.0 5.0 6.0"};
  const auto later_constant_installation =
      application::translators::level_set::resolveConfiguration(
          later_constant_input);
  ASSERT_TRUE(later_constant_installation);
  EXPECT_EQ(later_constant_installation->options.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector);
  EXPECT_FALSE(later_constant_installation->options.advection.auto_register_field);

  auto repeated_constant_input = makeMaintenanceCompatibilityInput(mesh);
  repeated_constant_input.equation_params.erase("Velocity_source");
  repeated_constant_input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.0 2.0 3.0"};
  repeated_constant_input.default_domain.params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "7.0 8.0 9.0"};
  const auto repeated_constant_installation =
      application::translators::level_set::resolveConfiguration(
          repeated_constant_input);
  ASSERT_TRUE(repeated_constant_installation);
  EXPECT_EQ(repeated_constant_installation->options.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector);
  EXPECT_EQ(repeated_constant_installation->options.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{7.0, 8.0, 9.0}));

  // Within one element a constant velocity wins over the stated source and
  // registration, and a kinematic marker over a disabled kinematic term.
  auto same_element_input = makeMaintenanceCompatibilityInput(mesh);
  same_element_input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  same_element_input.equation_params["Auto_register_velocity_field"] =
      svmp::Physics::ParameterValue{true, "true"};
  same_element_input.equation_params["Enable_interface_kinematic"] =
      svmp::Physics::ParameterValue{true, "false"};
  same_element_input.equation_params["Interface_kinematic_marker"] =
      svmp::Physics::ParameterValue{true, "5"};
  const auto same_element_installation =
      application::translators::level_set::resolveConfiguration(
          same_element_input);
  ASSERT_TRUE(same_element_installation);
  EXPECT_EQ(same_element_installation->options.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector);
  EXPECT_FALSE(same_element_installation->options.advection.auto_register_field);
  EXPECT_TRUE(same_element_installation->options.interface_kinematic.enabled);
  EXPECT_EQ(same_element_installation->options.interface_kinematic
                .interface_marker,
            5);
#endif
}

TEST(LevelSetEquationTranslator,
     InstallationRejectsTheNavierStokesVelocityToken)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  // The maintenance never accepted it, so no deck that runs uses it.
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params.erase("Constant_velocity");
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "navier_stokes"};

  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
        (void)application::translators::level_set::resolveConfiguration(input);
      })),
      "[Level-set equation] Velocity_source: expected one of coupled_field | "
      "prescribed_data | constant_vector | material_interface_phase_pair, "
      "got 'navier_stokes'");
#endif
}

TEST(LevelSetEquationTranslator,
     MaintenanceCompatibilityInstallationValidatesPhaseBeforeVelocity)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params.erase("Constant_velocity");
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "invalid_velocity"};
  input.equation_params["Conservative_phase_boundary_flux_policy"] =
      svmp::Physics::ParameterValue{true, "invalid_phase"};

  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
        (void)application::translators::level_set::resolveConfiguration(input);
      })),
      "[Level-set equation] Conservative_phase_boundary_flux_policy: expected "
      "one of closed_domain_discrete_q_flux_only | "
      "globally_balanced_discrete_q_flux, got 'invalid_phase'");
#endif
}

TEST(LevelSetEquationTranslator,
     MaintenanceCompatibilityInstallationPromotesPdeExtensionAfterValidation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params.erase("Constant_velocity");
  input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "extended_velocity"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  input.equation_params["Source_velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "physical_velocity"};
  input.equation_params["Advection_velocity_extension_method"] =
      svmp::Physics::ParameterValue{true, "pde_harmonic"};
  input.equation_params["Advection_velocity_extension_coupling"] =
      svmp::Physics::ParameterValue{true, "monolithic"};

  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->options.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::CoupledField);
  EXPECT_TRUE(resolved->options.advection.auto_register_field);
  EXPECT_EQ(resolved->options.advection.algebraic_extension_source_field_name,
            "physical_velocity");
  EXPECT_NE(resolved->options.advection.space, nullptr);

  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.0 2.0 3.0"};
  EXPECT_EQ((maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
              (void)application::translators::level_set::resolveConfiguration(
                  input);
            })),
            "[svMultiPhysics::Application] The PDE velocity extension requires "
            "Velocity_source=prescribed_data.");
#endif
}

TEST(LevelSetEquationTranslator,
     InputSnapshotPreservesInstallationTextAndDefinedMetadata)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  EquationParameters equation;
  equation.type.set_raw_value("level_set_transport");

  Parameter<double> precise_value(
      "Snapshot_precision_probe", 1.2345678901234567, false);
  precise_value.set_raw_value(1.2345678901234567);
  Parameter<std::string> undefined_default(
      "Snapshot_undefined_default", "default_choice", false);
  VectorParameter<double> typed_vector(
      "Snapshot_typed_vector", std::vector<double>{}, false);
  typed_vector.set("(1.25,-0.5,3.0)");
  equation.params_map[precise_value.name()] = &precise_value;
  equation.params_map[undefined_default.name()] = &undefined_default;
  equation.params_map[typed_vector.name()] = &typed_vector;
  equation.set_extra_parameter_value(
      "Snapshot_prefix_probe", "  2tail  ");

  const std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{
      {"triangle", mesh}};
  auto installation =
      application::translators::EquationTranslator::buildInput(
          equation, meshes);
  const auto snapshot = application::translators::EquationTranslator::
      snapshotLevelSetEquationInput(equation, std::move(installation));

  ASSERT_TRUE(snapshot);
  EXPECT_EQ(snapshot->installation_input.equation_type,
            "level_set_transport");
  ASSERT_TRUE(snapshot->legacy_maintenance_input.has_value());
  const auto& legacy = *snapshot->legacy_maintenance_input;
  EXPECT_TRUE(legacy.equation_type_defined);
  EXPECT_EQ(legacy.equation_type, "level_set_transport");

  const auto& installation_precise =
      snapshot->installation_input.equation_params.at(
          "Snapshot_precision_probe");
  EXPECT_TRUE(installation_precise.defined);
  EXPECT_EQ(installation_precise.value, "1.2345678901234567");

  const auto& installation_default =
      snapshot->installation_input.equation_params.at(
          "Snapshot_undefined_default");
  EXPECT_FALSE(installation_default.defined);
  EXPECT_EQ(installation_default.value, "default_choice");

  EXPECT_EQ(snapshot->installation_input.equation_params
                .at("Snapshot_prefix_probe")
                .value,
            "  2tail  ");
  EXPECT_EQ(snapshot->installation_input.equation_params
                .at("Snapshot_typed_vector")
                .value,
            " 1.25 -0.5 3");
#endif
}

TEST(LevelSetEquationTranslator,
     InputSnapshotPreservesBoundaryOrderAndDefinitionFlags)
{
  EquationParameters equation;
  equation.type.set_raw_value("levelSet");
  equation.boundary_conditions.push_back(nullptr);

  auto* inlet = new BoundaryConditionParameters();
  inlet->name.set_raw_value(" inlet ");
  inlet->type.set_raw_value("LevelSetInflow");
  inlet->set_extra_parameter_value("Level_set_value", "  0.25tail  ");
  equation.boundary_conditions.push_back(inlet);

  auto* defaulted = new BoundaryConditionParameters();
  defaulted->name.set("name", true, std::string{"default_face"});
  defaulted->type.set("Type", true, std::string{"LevelSetOutflow"});
  equation.boundary_conditions.push_back(defaulted);

  auto* outlet = new BoundaryConditionParameters();
  outlet->name.set_raw_value("outlet");
  outlet->type.set_raw_value("LevelSetOutflow");
  equation.boundary_conditions.push_back(outlet);

  const auto legacy = application::translators::EquationTranslator::
      snapshotLegacyLevelSetMaintenanceInput(equation);

  EXPECT_TRUE(legacy.equation_type_defined);
  EXPECT_EQ(legacy.equation_type, "levelSet");
  ASSERT_EQ(legacy.boundaries.size(), 3u);
  EXPECT_TRUE(legacy.boundaries[0].type_defined);
  EXPECT_TRUE(legacy.boundaries[0].name_defined);
  EXPECT_EQ(legacy.boundaries[0].type, "LevelSetInflow");
  EXPECT_EQ(legacy.boundaries[0].name, " inlet ");
  EXPECT_EQ(legacy.boundaries[0].parameters.at("Level_set_value").value,
            "  0.25tail  ");
  EXPECT_FALSE(legacy.boundaries[1].type_defined);
  EXPECT_FALSE(legacy.boundaries[1].name_defined);
  EXPECT_EQ(legacy.boundaries[1].type, "LevelSetOutflow");
  EXPECT_EQ(legacy.boundaries[1].name, "default_face");
  EXPECT_TRUE(legacy.boundaries[2].type_defined);
  EXPECT_TRUE(legacy.boundaries[2].name_defined);
  EXPECT_EQ(legacy.boundaries[2].type, "LevelSetOutflow");
  EXPECT_EQ(legacy.boundaries[2].name, "outlet");
}

TEST(LevelSetEquationTranslator,
     InputSnapshotSurvivesSourceMutationAndInstallsCapturedValues)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();
  application::core::LevelSetEquationInputHandle snapshot;
  {
    EquationParameters equation;
    equation.type.set_raw_value("level_set");
    equation.set_extra_parameter_value(
        "Level_set_field_name", "captured_phi");
    equation.set_extra_parameter_value("Velocity_source", "constant");
    equation.set_extra_parameter_value(
        "Constant_velocity", "1.25 -0.5 0.0");

    const std::map<std::string, std::shared_ptr<svmp::Mesh>> meshes{
        {"quad", mesh}};
    auto installation =
        application::translators::EquationTranslator::buildInput(
            equation, meshes);
    snapshot = application::translators::EquationTranslator::
        snapshotLevelSetEquationInput(equation, std::move(installation));

    equation.type.set_raw_value("changed_type");
    equation.set_extra_parameter_value(
        "Level_set_field_name", "changed_phi");
  }

  ASSERT_TRUE(snapshot);
  ASSERT_TRUE(snapshot->legacy_maintenance_input.has_value());
  EXPECT_EQ(snapshot->legacy_maintenance_input->equation_type, "level_set");
  EXPECT_EQ(snapshot->installation_input.equation_params
                .at("Level_set_field_name")
                .value,
            "captured_phi");

  const auto resolved =
      application::translators::level_set::resolveConfiguration(snapshot);
  ASSERT_TRUE(resolved);
  ASSERT_TRUE(resolved->input_snapshot);
  EXPECT_EQ(resolved->options.level_set.field_name, "captured_phi");
  EXPECT_EQ(resolved->options.operator_tag, "level_set");
  EXPECT_EQ(resolved->options.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{1.25, -0.5, 0.0}));

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(
      *resolved, system);
  ASSERT_TRUE(module);
  EXPECT_NE(system.findFieldByName("captured_phi"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("changed_phi"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_TRUE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     InputSnapshotRawResolutionRetainsInstallationWithoutLegacyAttachment)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto input = makeMaintenanceCompatibilityInput(mesh);
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "raw_phi"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.75 -0.25 0.0"};

  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  input = svmp::Physics::EquationModuleInput{};

  ASSERT_TRUE(resolved->input_snapshot);
  EXPECT_EQ(resolved->input_snapshot->installation_input.equation_type,
            "level_set");
  EXPECT_EQ(resolved->input_snapshot->installation_input.mesh_name,
            "triangle");
  EXPECT_EQ(resolved->input_snapshot->installation_input.equation_params
                .at("Level_set_field_name")
                .value,
            "raw_phi");
  EXPECT_FALSE(resolved->input_snapshot->legacy_maintenance_input.has_value());
  EXPECT_EQ(resolved->options.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{0.75, -0.25, 0.0}));

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(
      *resolved, system);
  ASSERT_TRUE(module);
  EXPECT_NE(system.findFieldByName("raw_phi"), svmp::FE::INVALID_FIELD_ID);
  EXPECT_TRUE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     InputSnapshotResolveOverloadRetainsExplicitLegacyAttachment)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto owned_snapshot =
      std::make_shared<application::core::LevelSetEquationInputSnapshot>();
  owned_snapshot->installation_input = makeMaintenanceCompatibilityInput(mesh);
  owned_snapshot->installation_input.equation_params[
      "Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "explicit_phi"};
  application::core::LegacyLevelSetMaintenanceInput legacy{};
  legacy.equation_type_defined = true;
  legacy.equation_type = "level_set_transport";
  owned_snapshot->legacy_maintenance_input = std::move(legacy);
  application::core::LevelSetEquationInputHandle snapshot = owned_snapshot;

  const auto resolved =
      application::translators::level_set::resolveConfiguration(snapshot);
  owned_snapshot.reset();
  snapshot.reset();

  ASSERT_TRUE(resolved);
  ASSERT_TRUE(resolved->input_snapshot);
  EXPECT_EQ(resolved->options.level_set.field_name, "explicit_phi");
  ASSERT_TRUE(
      resolved->input_snapshot->legacy_maintenance_input.has_value());
  EXPECT_EQ(resolved->input_snapshot->legacy_maintenance_input->equation_type,
            "level_set_transport");
  EXPECT_EQ(resolved->equation_keys.transport.level_set.field_name,
            "explicit_phi");
  EXPECT_EQ(resolved->input_snapshot->installation_input.equation_params
                .at("Level_set_field_name")
                .value,
            "explicit_phi");
#endif
}

TEST(LevelSetEquationTranslator,
     InputSnapshotNullHandleIsDistinctFromRawInputValidation)
{
  svmp::Physics::EquationModuleInput raw_input{};
  raw_input.equation_type = "level_set";
  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
        (void)application::translators::level_set::resolveConfiguration(
            raw_input);
      })),
      "[svMultiPhysics::Application] Level-set transport module factory "
      "received null mesh.");

  const application::core::LevelSetEquationInputHandle null_snapshot{};
  EXPECT_THROW(
      (void)application::translators::level_set::resolveConfiguration(
          null_snapshot),
      std::invalid_argument);
}

TEST(LevelSetEquationTranslator,
     ResolvedLayeredConfigurationSurvivesRawInputChanges)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_equation"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.25 -0.5 0.0"};
  input.default_domain.params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_default_domain"};
  svmp::Physics::DomainInput domain{};
  domain.id = "domain";
  domain.params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_resolved"};
  domain.params["Transport_form"] =
      svmp::Physics::ParameterValue{true, "conservative_divergence"};
  input.domains.push_back(std::move(domain));

  svmp::Physics::BoundaryConditionInput inflow{};
  inflow.name = "inlet";
  inflow.boundary_marker = 4;
  inflow.params["Type"] =
      svmp::Physics::ParameterValue{true, "LevelSetInflow"};
  inflow.params["Value"] =
      svmp::Physics::ParameterValue{true, "0.375"};
  input.boundary_conditions.push_back(std::move(inflow));

  const auto* source_mesh = input.mesh.get();
  auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  EXPECT_EQ(resolved->source_mesh.get(), source_mesh);
  EXPECT_EQ(resolved->source_mesh_name, "quad");

  input = svmp::Physics::EquationModuleInput{};

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(
      *resolved, system);

  ASSERT_TRUE(module);
  EXPECT_NE(system.findFieldByName("phi_resolved"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("phi_equation"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("phi_default_domain"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_TRUE(system.hasOperator("level_set"));
  EXPECT_TRUE(formulationRecordsContain(
      system, FormExprType::BoundaryIntegral));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::Divergence));
#endif
}

TEST(LevelSetEquationTranslator,
     ResolvedMaterialInterfaceConfigurationSuppliesCanonicalDependencyAndRegistration)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "triangle";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "level_set_resolved"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{
          true, "material_interface_phase_pair"};
  input.equation_params["Material_interface_marker"] =
      svmp::Physics::ParameterValue{true, "71"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params["Conservative_phase_field_name"] =
      svmp::Physics::ParameterValue{true, "phase_resolved"};

  const auto expected_mesh = input.mesh.get();
  auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  input = svmp::Physics::EquationModuleInput{};

  const auto dependency = application::translators::level_set::
      materialInterfaceTransportDependency(*resolved);
  ASSERT_TRUE(dependency.has_value());
  EXPECT_EQ(dependency->mesh, expected_mesh);
  EXPECT_EQ(dependency->mesh_name, "triangle");
  EXPECT_EQ(dependency->dimension, 2);
  EXPECT_EQ(dependency->interface_marker, 71);
  EXPECT_EQ(dependency->level_set_field_name, "level_set_resolved");
  EXPECT_EQ(dependency->conservative_phase_field_name, "phase_resolved");
  EXPECT_EQ(dependency->operator_tag, "level_set");

  svmp::FE::systems::FESystem system(mesh);
  application::translators::level_set::
      preRegisterMaterialInterfaceTransportFields(*resolved, system);
  const auto level_set = system.findFieldByName("level_set_resolved");
  const auto phase = system.findFieldByName("phase_resolved");
  ASSERT_NE(level_set, svmp::FE::INVALID_FIELD_ID);
  ASSERT_NE(phase, svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(level_set, static_cast<svmp::FE::FieldId>(0));
  EXPECT_EQ(phase, static_cast<svmp::FE::FieldId>(1));

  const auto velocity_space =
      svmp::FE::spaces::SpaceFactory::create_vector_h1(
          svmp::FE::ElementType::Triangle3, 1, 2);
  const auto negative_velocity =
      system.addField(svmp::FE::systems::FieldSpec{
          .name = "u_negative",
          .space = velocity_space,
          .components = 2,
      });
  const auto positive_velocity =
      system.addField(svmp::FE::systems::FieldSpec{
          .name = "u_positive",
          .space = velocity_space,
          .components = 2,
      });
  system.declareMaterialInterfaceTransportVelocity(
      svmp::FE::interfaces::MaterialInterfaceTransportVelocityDeclaration{
          .dimension = 2,
          .interface_marker = 71,
          .level_set_field = level_set,
          .negative_velocity_field = negative_velocity,
          .positive_velocity_field = positive_velocity,
          .level_set_isovalue = 0.0,
          .negative_trace_weight = 0.5,
          .positive_trace_weight = 0.5,
          .geometry_domain_id = "material_interface",
          .owner_component = "incompressible_two_fluid",
      });

  auto module = application::translators::level_set::createModule(
      *resolved, system);
  ASSERT_TRUE(module);
  EXPECT_TRUE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator, RejectsExtensionSettingsWithoutAPdeMethod)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  // The extension needs an explicit PDE method (decisions D47 and D55):
  // another method, or a source velocity field without a method and
  // without prescribed advection data, fails.  (With prescribed data the
  // driver decides, from the equations of the deck.)
  const std::string methods =
      "Advection_velocity_extension_method: expected one of pde_harmonic | "
      "pde_normal, got '";
  const std::vector<std::array<std::string, 4>> cases{
      {"Advection_velocity_extension_method", "wall_compatible_normal",
       methods + "wall_compatible_normal'", "prescribed_data"},
      {"Advection_velocity_extension_method", "nearest_interface_point",
       methods + "nearest_interface_point'", "prescribed_data"},
      {"Advection_velocity_extension_method", "nearest_active_vertex",
       methods + "nearest_active_vertex'", "prescribed_data"},
      {"Source_velocity_field_name", "physical_velocity",
       "Source_velocity_field_name: requires "
       "Advection_velocity_extension_method",
       "coupled_field"},
  };
  for (const auto& [key, value, reason, velocity_source] : cases) {
    auto mesh = makeRegistryQuadMesh();
    svmp::Physics::EquationModuleInput input{};
    input.equation_type = "level_set";
    input.mesh_name = "quad";
    input.mesh = mesh->local_mesh_ptr();
    input.equation_params["Level_set_field_name"] =
        svmp::Physics::ParameterValue{true, "phi"};
    input.equation_params["Velocity_field_name"] =
        svmp::Physics::ParameterValue{true, "advecting_velocity"};
    input.equation_params["Velocity_source"] =
        svmp::Physics::ParameterValue{true, velocity_source};
    input.equation_params[key] = svmp::Physics::ParameterValue{true, value};

    svmp::FE::systems::FESystem system(mesh);
    EXPECT_EQ(
        (maintenanceCompatibilityExceptionMessage<std::runtime_error>([&] {
          (void)application::translators::level_set::createModule(input,
                                                                  system);
        })),
        "[Level-set equation] " + reason);
  }

  // Prescribed advection data and a source field without a method: the
  // prescribed velocity is advected, no extension is installed.
  {
    auto mesh = makeRegistryQuadMesh();
    svmp::Physics::EquationModuleInput input{};
    input.equation_type = "level_set";
    input.mesh_name = "quad";
    input.mesh = mesh->local_mesh_ptr();
    input.equation_params["Level_set_field_name"] =
        svmp::Physics::ParameterValue{true, "phi"};
    input.equation_params["Velocity_field_name"] =
        svmp::Physics::ParameterValue{true, "advecting_velocity"};
    input.equation_params["Velocity_source"] =
        svmp::Physics::ParameterValue{true, "prescribed_data"};
    input.equation_params["Source_velocity_field_name"] =
        svmp::Physics::ParameterValue{true, "physical_velocity"};
    const auto resolved =
        application::translators::level_set::resolveConfiguration(input);
    ASSERT_TRUE(resolved);
    EXPECT_EQ(resolved->options.advection.source,
              svmp::FE::level_set::LevelSetAdvectionSource::PrescribedData);
    EXPECT_TRUE(
        resolved->options.advection.algebraic_extension_source_field_name
            .empty());
  }
#endif
}


TEST(LevelSetEquationTranslator, TranslatesFieldsAndBoundaries)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "advecting_velocity"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  input.equation_params["Transport_form"] =
      svmp::Physics::ParameterValue{true, "conservative_divergence"};
  input.equation_params["Enable_SUPG"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params["SUPG_tau_scale"] =
      svmp::Physics::ParameterValue{true, "0.25"};
  input.equation_params["SUPG_transient_scale"] =
      svmp::Physics::ParameterValue{true, "1.5"};
  input.equation_params["Interface_kinematic_marker"] =
      svmp::Physics::ParameterValue{true, "77"};
  input.equation_params["Interface_kinematic_weight_scale"] =
      svmp::Physics::ParameterValue{true, "1.5"};

  svmp::Physics::BoundaryConditionInput inflow{};
  inflow.name = "inlet";
  inflow.boundary_marker = 4;
  inflow.params["Type"] = svmp::Physics::ParameterValue{true, "LevelSetInflow"};
  inflow.params["Value"] = svmp::Physics::ParameterValue{true, "0.5"};
  inflow.params["Penalty_scale"] = svmp::Physics::ParameterValue{true, "2.0"};
  input.boundary_conditions.push_back(std::move(inflow));

  svmp::Physics::BoundaryConditionInput outflow{};
  outflow.name = "outlet";
  outflow.boundary_marker = 5;
  outflow.params["Type"] = svmp::Physics::ParameterValue{true, "LevelSetOutflow"};
  input.boundary_conditions.push_back(std::move(outflow));

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(input, system);

  ASSERT_TRUE(module);
  const auto phi = system.findFieldByName("phi");
  const auto velocity = system.findFieldByName("advecting_velocity");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
  ASSERT_NE(velocity, svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.fieldRecord(phi).source_kind,
            svmp::FE::systems::FieldSourceKind::Unknown);
  EXPECT_EQ(system.fieldRecord(velocity).source_kind,
            svmp::FE::systems::FieldSourceKind::PrescribedData);
  EXPECT_TRUE(system.hasOperator("level_set"));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::BoundaryIntegral));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::InterfaceIntegral));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::CellDiameter));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::Divergence));
  const auto artifact = module->effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_EQ(artifact->component, "level_set_transport");
  constexpr std::string_view expected_without_phase =
      R"json({"artifact_schema_version":1,"component":"level_set_transport","capability_label":"one_phase_interface_transport_nonlocal_conservation","units":{"system":"consistent_solver_units","length":"solver_length","time":"solver_time","volume":"solver_volume"},"operator":"level_set","transport_form":"ConservativeDivergence","conservation_diagnostic":"conservative_divergence_level_set_advection_not_locally_conservative","level_set":{"field":"phi","source":"Unknown","auto_register":true},"advection_velocity":{"field":"advecting_velocity","source":"PrescribedData","auto_register":true,"constant_value":[0,0,0],"algebraic_extension_source_field":"","dependency_direction":"physical_velocity_to_extension_to_level_set","physical_momentum_coupling_allowed":false,"map_guard_policy":"fixed_bounded_application_policy"},"supg":{"enabled":true,"tau_scale":0.25,"velocity_epsilon":9.9999999999999998e-13,"transient_scale":1.5},"interface_kinematic":{"enabled":true,"interface_marker":77,"weight_scale":1.5},"maintenance_transaction":{"ordering":"transport_then_geometry_refresh"},"boundaries":{"inflow":[{"marker":4,"value":0.5,"penalty_scale":2}],"outflow":[{"marker":5}]}})json";
  std::string expected{expected_without_phase};
  const auto schema_version = expected.find("\"artifact_schema_version\":1");
  ASSERT_NE(schema_version, std::string::npos);
  expected.replace(
      schema_version,
      std::string_view{"\"artifact_schema_version\":1"}.size(),
      "\"artifact_schema_version\":3");
  const auto phase_insertion = expected.find(",\"advection_velocity\"");
  ASSERT_NE(phase_insertion, std::string::npos);
  expected.insert(
      phase_insertion,
      R"json(,"conservative_phase":{"enabled":false,"field":"liquid_indicator","source":"Unknown","auto_register":true,"liquid_side":"Negative","invariant_tolerance":9.9999999999999998e-13,"component_activity_tolerance":1e-08,"maximum_courant":1,"enforce_courant_limit":true,"require_constant_preservation":true,"momentum_relative_tolerance":1e-10,"momentum_reconciliation_policy":"phasewise_fail_closed_no_hidden_velocity_update","write_flux_artifacts":false,"flux_artifact_cadence_steps":1,"classify_nonprimary_components_as_satellites":false,"fixed_flux_regions":[],"impermeable_normal_velocity_tolerance":1e-10,"reconcile_geometry":true,"geometry_measure_tolerance":1e-10,"geometry_correction_max_iterations":50,"maximum_geometry_displacement_fraction":0.10000000000000001,"boundary_flux_policy":"closed_boundary_only","newton_policy":"held_at_previous_accepted_endpoint"})json");
  const auto advection_velocity =
      expected.find(",\"advection_velocity\"");
  ASSERT_NE(advection_velocity, std::string::npos);
  const auto advection_auto_register =
      expected.find(",\"auto_register\":", advection_velocity);
  ASSERT_NE(advection_auto_register, std::string::npos);
  expected.insert(
      advection_auto_register,
      R"json(,"material_interface_marker":-1)json");
  const auto pointwise_contract =
      expected.find("\"impermeable_normal_velocity_tolerance\":1e-10");
  ASSERT_NE(pointwise_contract, std::string::npos);
  expected.insert(
      pointwise_contract +
          std::string_view{"\"impermeable_normal_velocity_tolerance\":1e-10"}
              .size(),
      R"json(,"pointwise_impermeable_velocity_tolerance_explicitly_requested":false,"pointwise_impermeable_velocity_contract":"unsupported_fail_closed_when_explicit")json");
  const auto boundary_contract = expected.find(
      "\"boundary_flux_policy\":\"closed_boundary_only\"");
  ASSERT_NE(boundary_contract, std::string::npos);
  expected.replace(
      boundary_contract,
      std::string_view{
          "\"boundary_flux_policy\":\"closed_boundary_only\""}
          .size(),
      "\"boundary_flux_policy\":\"closed_domain_discrete_q_flux_only\",\"boundary_flux_tolerance_source\":\"invariant_tolerance\",\"boundary_flux_blind_where_q_zero\":true");
  // The resolved section of the option schema ends the artifact (decision
  // D47, step P3; ReportsResolvedKeysWithTheirSource).
  const auto resolved = artifact->json.find(",\"resolved\":{\"version\":1,");
  ASSERT_NE(resolved, std::string::npos);
  EXPECT_EQ(artifact->json.substr(0, resolved) + "}", expected);
#endif
}

TEST(LevelSetEquationTranslator, TranslatesTemporalSpatialInflowBoundary)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  const std::string file_path = "level_set_inflow_temporal_spatial_test.dat";
  {
    std::ofstream out(file_path);
    out << "1 2 4\n";
    out << "0.0\n";
    out << "1.0\n";
    for (int node = 1; node <= 4; ++node) {
      out << node << "\n";
      out << static_cast<double>(node) << "\n";
      out << static_cast<double>(node) + 0.5 << "\n";
    }
  }

  auto mesh = makeRegistryQuadMesh();
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.0 0.0 0.0"};

  svmp::Physics::BoundaryConditionInput inflow{};
  inflow.name = "inlet";
  inflow.boundary_marker = 4;
  inflow.params["Type"] = svmp::Physics::ParameterValue{true, "LevelSetInflow"};
  inflow.params["Temporal_and_spatial_values_file_path"] =
      svmp::Physics::ParameterValue{true, file_path};
  input.boundary_conditions.push_back(std::move(inflow));

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(input, system);
  std::remove(file_path.c_str());

  ASSERT_TRUE(module);
  EXPECT_TRUE(system.hasOperator("level_set"));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::BoundaryIntegral));
  // The table is the vertex-data field phi_inflow_4, expanded in each cell's
  // basis (decision D69 item 2), not a callback of the point.
  EXPECT_FALSE(formulationRecordsContain(system, FormExprType::Coefficient));
  const auto inflow_field = system.findFieldByName("phi_inflow_4");
  ASSERT_NE(inflow_field, svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.fieldRecord(inflow_field).source_kind, svmp::FE::systems::FieldSourceKind::PrescribedData);
  // At t = 0.5 the field holds the table's values at the vertices: node n
  // (vertex n - 1) is n at t = 0 and n + 0.5 at t = 1.
  system.setup();
  svmp::FE::systems::refreshMeshVertexDataFields(system, 0.5);
  const auto coefficients = system.prescribedFieldCoefficients(inflow_field);
  const auto dofs = system.fieldDofsAtMeshVertices(inflow_field);
  ASSERT_EQ(dofs.size(), 4u);
  for (std::size_t vertex = 0; vertex < 4u; ++vertex) {
    ASSERT_NE(dofs[vertex], svmp::FE::INVALID_GLOBAL_INDEX);
    EXPECT_DOUBLE_EQ(coefficients[static_cast<std::size_t>(dofs[vertex])],
                     static_cast<double>(vertex + 1) + 0.25);
  }
#endif
}

TEST(LevelSetEquationTranslator, ReportsKinematicReconciliationOnlyWhenEnabled)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  for (const bool enabled : {false, true}) {
    auto mesh = makeRegistryQuadMesh();
    svmp::Physics::EquationModuleInput input{};
    input.equation_type = "level_set";
    input.mesh_name = "quad";
    input.mesh = mesh->local_mesh_ptr();
    input.equation_params["Level_set_field_name"] =
        svmp::Physics::ParameterValue{true, "phi"};
    input.equation_params["Velocity_source"] =
        svmp::Physics::ParameterValue{true, "constant"};
    input.equation_params["Constant_velocity"] =
        svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
    input.equation_params["Enable_kinematic_reconciliation"] =
        svmp::Physics::ParameterValue{true, enabled ? "true" : "false"};

    svmp::FE::systems::FESystem system(mesh);
    auto module = application::translators::level_set::createModule(input, system);
    ASSERT_TRUE(module);
    const auto artifact = module->effectiveConfigurationArtifact();
    ASSERT_TRUE(artifact.has_value());
    // The resolved section lists every key; the artifact before it names
    // the stage only when it is enabled.
    const auto body =
        artifact->json.substr(0, artifact->json.find(",\"resolved\":"));
    EXPECT_EQ(body.find("\"kinematic_reconciliation\":{\"enabled\":true}") !=
                  std::string::npos,
              enabled);
    EXPECT_EQ(body.find("kinematic_reconciliation") != std::string::npos, enabled);
  }
#endif
}

TEST(LevelSetEquationTranslator, ReportsSignDefinitePatchBoundsOnlyWhenEnabled)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  for (const bool enabled : {false, true}) {
    auto mesh = makeRegistryQuadMesh();
    svmp::Physics::EquationModuleInput input{};
    input.equation_type = "level_set";
    input.mesh_name = "quad";
    input.mesh = mesh->local_mesh_ptr();
    input.equation_params["Level_set_field_name"] =
        svmp::Physics::ParameterValue{true, "phi"};
    input.equation_params["Velocity_source"] =
        svmp::Physics::ParameterValue{true, "constant"};
    input.equation_params["Constant_velocity"] =
        svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
    input.equation_params["Enable_sign_definite_patch_bounds"] =
        svmp::Physics::ParameterValue{true, enabled ? "true" : "false"};

    svmp::FE::systems::FESystem system(mesh);
    auto module = application::translators::level_set::createModule(input, system);
    ASSERT_TRUE(module);
    const auto artifact = module->effectiveConfigurationArtifact();
    ASSERT_TRUE(artifact.has_value());
    // The resolved section lists every key; the artifact before it names
    // the stage only when it is enabled.
    const auto body =
        artifact->json.substr(0, artifact->json.find(",\"resolved\":"));
    EXPECT_EQ(body.find("\"sign_definite_patch_bounds\":{\"enabled\":true}") !=
                  std::string::npos,
              enabled);
    EXPECT_EQ(body.find("sign_definite_patch_bounds") != std::string::npos, enabled);
  }
#endif
}

TEST(LevelSetEquationTranslator, TranslatesConservativePhaseControls)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params["Conservative_phase_field_name"] =
      svmp::Physics::ParameterValue{true, "phase_fraction"};
  input.equation_params[
      "Conservative_phase_momentum_relative_tolerance"] =
      svmp::Physics::ParameterValue{true, "7.5e-9"};
  input.equation_params[
      "Conservative_phase_boundary_flux_policy"] =
      svmp::Physics::ParameterValue{
          true, "globally_balanced_discrete_q_flux"};
  input.equation_params[
      "Conservative_phase_write_flux_artifacts"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params[
      "Conservative_phase_flux_artifact_cadence_steps"] =
      svmp::Physics::ParameterValue{true, "3"};
  input.equation_params["Conservative_phase_reconcile_geometry"] =
      svmp::Physics::ParameterValue{true, "false"};

  // The liquid side, the tolerances, the Courant controls, the satellite
  // classification, the fixed-flux regions and the geometry-correction
  // controls are C++ options of the phase transport (decision 18A).
  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  auto configuration = *resolved;
  auto& phase_options = configuration.options.conservative_phase;
  phase_options.active_side = svmp::FE::level_set::LevelSetPhaseSide::Positive;
  phase_options.invariant_tolerance = 3.0e-11;
  phase_options.component_activity_tolerance = 4.0e-7;
  phase_options.maximum_courant = 0.45;
  phase_options.enforce_courant_limit = false;
  phase_options.require_constant_preservation = false;
  phase_options.track_nonprimary_components = true;
  phase_options.fixed_flux_regions =
      svmp::FE::level_set::parseLevelSetPhaseRegionBoxes(
          "film|wall_film|0|1|0|0.1|*|*;rim|rim|0.8|1|0.5|1|*|*",
          &application_test::conservativePhaseRegionKinds);
  phase_options.geometry_measure_tolerance = 2.0e-9;
  phase_options.geometry_correction_max_iterations = 19;
  phase_options.maximum_geometry_displacement_fraction = 0.075;

  svmp::FE::systems::FESystem system(mesh);
  auto module =
      application::translators::level_set::createModule(configuration, system);

  ASSERT_TRUE(module);
  const auto phase = system.findFieldByName("phase_fraction");
  ASSERT_NE(phase, svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.fieldRecord(phase).source_kind,
            svmp::FE::systems::FieldSourceKind::Unknown);
  EXPECT_TRUE(system.fieldParticipatesInUnknownVector(phase));
  EXPECT_TRUE(formulationRecordsContain(
      system, FormExprType::PreviousSolutionRef));

  const auto artifact = module->effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_NE(artifact->json.find(
                "\"capability_label\":\"one_phase_locally_conservative_p1_indicator_transport\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"conservative_phase\":{\"enabled\":true,\"field\":\"phase_fraction\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"liquid_side\":\"Positive\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"maximum_courant\":0.45000000000000001"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"component_activity_tolerance\":3.9999999999999998e-07"),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"enforce_courant_limit\":false"),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"write_flux_artifacts\":true"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"momentum_relative_tolerance\":7.4999999999999993e-09"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"momentum_reconciliation_policy\":\"phasewise_fail_closed_no_hidden_velocity_update\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"flux_artifact_cadence_steps\":3"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"classify_nonprimary_components_as_satellites\":true"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"fixed_flux_regions\":[{\"name\":\"film\",\"kind\":\"wall_film\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "{\"name\":\"rim\",\"kind\":\"rim\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"reconcile_geometry\":false"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"geometry_correction_max_iterations\":19"),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"artifact_schema_version\":3"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"pointwise_impermeable_velocity_tolerance_explicitly_requested\":false"),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"pointwise_impermeable_velocity_contract\":\"unsupported_fail_closed_when_explicit\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"boundary_flux_policy\":\"globally_balanced_discrete_q_flux\""),
            std::string::npos);
  EXPECT_NE(artifact->json.find(
                "\"ordering\":\"conservative_phase_transport_then_raw_geometry_rebuild_then_local_geometry_reconciliation_then_validation_then_commit\""),
            std::string::npos);
#endif
}

TEST(LevelSetEquationTranslator,
     RejectsUnknownConservativePhaseBoundaryFluxPolicyBeforeRegistration)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params[
      "Conservative_phase_boundary_flux_policy"] =
      svmp::Physics::ParameterValue{true, "unbounded_boundary_flux"};

  svmp::FE::systems::FESystem system(mesh);
  try {
    static_cast<void>(
        application::translators::level_set::createModule(input, system));
    FAIL() << "Expected an unknown boundary-flux policy to fail closed";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find(
                  "Conservative_phase_boundary_flux_policy"),
              std::string::npos);
    EXPECT_NE(std::string{error.what()}.find(
                  "globally_balanced_discrete_q_flux"),
              std::string::npos);
  }
  EXPECT_EQ(system.findFieldByName("phi"), svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("liquid_indicator"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_FALSE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     RejectsUnsupportedPointwiseConservativePhaseWallContractBeforeRegistration)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  // The pointwise wall tolerance is a C++ option (decision 18A); the phase
  // transport rejects a request for it at installation.
  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  auto configuration = *resolved;
  configuration.options.conservative_phase.impermeable_normal_velocity_tolerance =
      7.0e-9;
  configuration.options.conservative_phase
      .pointwise_impermeable_velocity_tolerance_explicitly_requested = true;

  svmp::FE::systems::FESystem system(mesh);
  try {
    static_cast<void>(
        application::translators::level_set::createModule(configuration, system));
    FAIL() << "Expected an unsupported pointwise wall contract to fail closed";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string{error.what()}.find(
                  "pointwise velocity-normal wall enforcement is unsupported"),
              std::string::npos);
    EXPECT_NE(std::string{error.what()}.find(
                  "discrete q-flux"),
              std::string::npos);
  }
  EXPECT_EQ(system.findFieldByName("phi"), svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("liquid_indicator"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_FALSE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     RejectsMalformedConservativePhaseRegionsBeforeRegistration)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();
  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  // The fixed-flux regions are a C++ option (decision 18A); the phase
  // transport validates them at installation.
  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  auto configuration = *resolved;
  svmp::FE::level_set::LevelSetPhaseRegionBox box{};
  box.name = "film";
  box.kind = "wall_film";
  box.minimum = {1.0, 0.0, -1.0};
  box.maximum = {0.0, 0.1, 1.0};
  configuration.options.conservative_phase.fixed_flux_regions = {box};

  svmp::FE::systems::FESystem system(mesh);
  EXPECT_NE(
      (maintenanceCompatibilityExceptionMessage<std::invalid_argument>([&] {
        static_cast<void>(
            application::translators::level_set::createModule(configuration,
                                                              system));
      }))
          .find("installLevelSetTransport: invalid conservative phase fixed "
                "flux region: "),
      std::string::npos);
  EXPECT_EQ(system.findFieldByName("phi"), svmp::FE::INVALID_FIELD_ID);
#endif
}

TEST(LevelSetEquationTranslator, InitializesPrescribedLevelSetFromMeshVertexField)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();
  auto& local_mesh = mesh->local_mesh();
  const auto field = svmp::MeshFields::attach_field(
      local_mesh,
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto* phi_values = svmp::MeshFields::field_data_as<svmp::real_t>(local_mesh, field);
  ASSERT_NE(phi_values, nullptr);
  for (svmp::index_t vertex = 0; vertex < local_mesh.n_vertices(); ++vertex) {
    const auto x = local_mesh.get_vertex_coords(vertex);
    phi_values[vertex] = x[0] + x[1] - 0.25;
  }

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Level_set_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(input, system);
  ASSERT_TRUE(module);
  ASSERT_NO_THROW(system.setup({}));

  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  auto state = factory->createVector(system.dofHandler().getNumDofs());
  state->zero();

  module->applyInitialConditions(system, *state);
  const auto values = state->localSpan();

  const auto phi = system.findFieldByName("phi");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
  const auto* entity_map = system.fieldDofHandler(phi).getEntityDofMap();
  ASSERT_NE(entity_map, nullptr);
  const auto offset = system.fieldDofOffset(phi);

  for (svmp::FE::GlobalIndex vertex = 0;
       vertex < static_cast<svmp::FE::GlobalIndex>(local_mesh.n_vertices());
       ++vertex) {
    const auto vertex_dofs = entity_map->getVertexDofs(vertex);
    ASSERT_EQ(vertex_dofs.size(), 1u);
    const auto dof = offset + vertex_dofs.front();
    ASSERT_GE(dof, 0);
    ASSERT_LT(static_cast<std::size_t>(dof), values.size());
    EXPECT_DOUBLE_EQ(values[static_cast<std::size_t>(dof)],
                     phi_values[static_cast<std::size_t>(vertex)]);
  }
#endif
}

TEST(LevelSetEquationTranslator, InitializesPrescribedHighOrderLevelSetFromMeshPointField)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryBiquadraticQuadMesh();
  auto& local_mesh = mesh->local_mesh();
  const auto field = svmp::MeshFields::attach_field(
      local_mesh,
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto* phi_values = svmp::MeshFields::field_data_as<svmp::real_t>(local_mesh, field);
  ASSERT_NE(phi_values, nullptr);
  for (svmp::index_t vertex = 0; vertex < local_mesh.n_vertices(); ++vertex) {
    const auto x = local_mesh.get_vertex_coords(vertex);
    phi_values[vertex] = 10.0 * x[0] + x[1] + 0.125 * static_cast<double>(vertex);
  }

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad9";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Level_set_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(input, system);
  ASSERT_TRUE(module);
  ASSERT_NO_THROW(system.setup({}));

  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  auto state = factory->createVector(system.dofHandler().getNumDofs());
  state->zero();

  module->applyInitialConditions(system, *state);
  const auto values = state->localSpan();

  const auto phi = system.findFieldByName("phi");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
  const auto* entity_map = system.fieldDofHandler(phi).getEntityDofMap();
  ASSERT_NE(entity_map, nullptr);
  for (svmp::FE::GlobalIndex vertex = 4; vertex < 9; ++vertex) {
    EXPECT_TRUE(entity_map->getVertexDofs(vertex).empty());
  }

  const auto n_field_dofs =
      static_cast<std::size_t>(system.fieldDofHandler(phi).getNumDofs());
  std::vector<svmp::FE::Real> expected_coefficients(n_field_dofs, 0.0);
  std::vector<std::uint8_t> assigned(n_field_dofs, 0u);
  const auto projection =
      system.projectMeshVertexValuesToFieldCoefficients(
          phi,
          std::span<const svmp::FE::Real>(
              phi_values,
              static_cast<std::size_t>(local_mesh.n_vertices())),
          1u,
          std::span<svmp::FE::Real>(expected_coefficients.data(),
                                    expected_coefficients.size()),
          std::span<std::uint8_t>(assigned.data(), assigned.size()),
          "LevelSetEquationTranslator test");
  ASSERT_EQ(projection.unassigned_dofs, 0u);
  ASSERT_EQ(projection.values_written, n_field_dofs);
  const auto offset = system.fieldDofOffset(phi);

  for (std::size_t local_dof = 0; local_dof < n_field_dofs; ++local_dof) {
    ASSERT_NE(assigned[local_dof], 0u);
    const auto dof =
        offset + static_cast<svmp::FE::GlobalIndex>(local_dof);
    ASSERT_GE(dof, 0);
    ASSERT_LT(static_cast<std::size_t>(dof), values.size());
    EXPECT_DOUBLE_EQ(values[static_cast<std::size_t>(dof)],
                     expected_coefficients[local_dof]);
  }

  svmp::FE::systems::SystemStateView state_view{};
  state_view.u = values;
  state_view.u_vector = state.get();
  std::vector<double> sampled(local_mesh.n_vertices(), 0.0);
  EXPECT_TRUE(system.evaluateFieldAtVertices(
      phi,
      state_view,
      static_cast<svmp::FE::GlobalIndex>(local_mesh.n_vertices()),
      sampled));
  for (svmp::index_t vertex = 0; vertex < local_mesh.n_vertices(); ++vertex) {
    EXPECT_DOUBLE_EQ(sampled[static_cast<std::size_t>(vertex)],
                     phi_values[static_cast<std::size_t>(vertex)]);
  }
#endif
}

TEST(LevelSetEquationTranslator,
     InitializesPrescribedHierarchicalLevelSetFromMeshPointField)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryBiquadraticQuadMesh();
  auto& local_mesh = mesh->local_mesh();
  const auto field = svmp::MeshFields::attach_field(
      local_mesh,
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto* phi_values =
      svmp::MeshFields::field_data_as<svmp::real_t>(local_mesh, field);
  ASSERT_NE(phi_values, nullptr);
  for (svmp::index_t vertex = 0; vertex < local_mesh.n_vertices(); ++vertex) {
    const auto x = local_mesh.get_vertex_coords(vertex);
    phi_values[vertex] =
        1.5 + 0.25 * x[0] - 0.75 * x[1] + 0.5 * x[0] * x[1];
  }

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad9";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Level_set_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "0.0 0.0 0.0"};
  // No input selects the basis; install the resolved transport on a
  // hierarchical space of the same element and order.
  const auto resolved =
      application::translators::level_set::resolveConfiguration(input);
  ASSERT_TRUE(resolved);
  auto configuration = *resolved;
  configuration.level_set_space = svmp::FE::spaces::SpaceFactory::create_h1(
      resolved->level_set_space->element_type(),
      resolved->level_set_space->polynomial_order(),
      svmp::FE::BasisType::Hierarchical);

  svmp::FE::systems::FESystem system(mesh);
  auto module =
      application::translators::level_set::createModule(configuration, system);
  ASSERT_TRUE(module);
  ASSERT_NO_THROW(system.setup({}));

  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  auto state = factory->createVector(system.dofHandler().getNumDofs());
  state->zero();

  module->applyInitialConditions(system, *state);
  const auto values = state->localSpan();

  const auto phi = system.findFieldByName("phi");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);
  ASSERT_EQ(system.fieldRecord(phi).space->element().basis().basis_type(),
            svmp::FE::BasisType::Hierarchical);

  svmp::FE::systems::SystemStateView state_view{};
  state_view.u = values;
  state_view.u_vector = state.get();
  std::vector<double> fast_values(local_mesh.n_vertices(), -1.0);
  EXPECT_FALSE(system.evaluateFieldAtVertices(
      phi,
      state_view,
      static_cast<svmp::FE::GlobalIndex>(local_mesh.n_vertices()),
      fast_values));

  for (svmp::index_t vertex = 0; vertex < local_mesh.n_vertices(); ++vertex) {
    const auto x = local_mesh.get_vertex_coords(vertex);
    const std::array<svmp::FE::Real, 3> point{
        static_cast<svmp::FE::Real>(x[0]),
        static_cast<svmp::FE::Real>(x[1]),
        0.0};
    const auto value = system.evaluateFieldAtPoint(phi, state_view, point);
    ASSERT_TRUE(value.has_value()) << "vertex " << vertex;
    EXPECT_NEAR((*value)[0],
                phi_values[static_cast<std::size_t>(vertex)],
                1.0e-10);
  }
#endif
}

TEST(LevelSetEquationTranslator, TranslatesConstantVelocity)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "unused_velocity"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "constant"};
  input.equation_params["Constant_velocity"] =
      svmp::Physics::ParameterValue{true, "1.5 -0.25 0.0"};

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(input, system);

  ASSERT_TRUE(module);
  EXPECT_NE(system.findFieldByName("phi"), svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("unused_velocity"), svmp::FE::INVALID_FIELD_ID);
  EXPECT_TRUE(system.hasOperator("level_set"));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::Constant));
  EXPECT_TRUE(formulationRecordsContain(system, FormExprType::Gradient));
  EXPECT_FALSE(formulationRecordsContain(system, FormExprType::DiscreteField));
#endif
}

TEST(LevelSetEquationTranslator,
     TranslatesMaterialInterfacePhasePairVelocity)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  const auto scalar_space =
      svmp::FE::spaces::SpaceFactory::create_h1(
          svmp::FE::ElementType::Triangle3, 1);
  const auto velocity_space =
      svmp::FE::spaces::SpaceFactory::create_vector_h1(
          svmp::FE::ElementType::Triangle3, 1, 2);
  svmp::FE::systems::FESystem system(mesh);
  const auto level_set = system.addField(svmp::FE::systems::FieldSpec{
      .name = "level_set",
      .space = scalar_space,
      .components = 1,
  });
  const auto negative_velocity =
      system.addField(svmp::FE::systems::FieldSpec{
          .name = "u_negative",
          .space = velocity_space,
          .components = 2,
      });
  const auto positive_velocity =
      system.addField(svmp::FE::systems::FieldSpec{
          .name = "u_positive",
          .space = velocity_space,
          .components = 2,
      });
  system.declareMaterialInterfaceTransportVelocity(
      svmp::FE::interfaces::MaterialInterfaceTransportVelocityDeclaration{
          .dimension = 2,
          .interface_marker = 71,
          .level_set_field = level_set,
          .negative_velocity_field = negative_velocity,
          .positive_velocity_field = positive_velocity,
          .level_set_isovalue = 0.0,
          .negative_trace_weight = 0.25,
          .positive_trace_weight = 0.75,
          .geometry_domain_id = "material_interface",
          .owner_component = "incompressible_two_fluid",
      });

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "triangle";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "level_set"};
  input.equation_params["Auto_register_level_set_field"] =
      svmp::Physics::ParameterValue{true, "false"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{
          true, "material_interface_phase_pair"};
  input.equation_params["Material_interface_marker"] =
      svmp::Physics::ParameterValue{true, "71"};
  input.equation_params["Transport_form"] =
      svmp::Physics::ParameterValue{true, "advective"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params["Conservative_phase_field_name"] =
      svmp::Physics::ParameterValue{true, "phase"};
  input.equation_params[
      "Conservative_phase_momentum_relative_tolerance"] =
      svmp::Physics::ParameterValue{true, "2.5e-8"};

  auto module =
      application::translators::level_set::createModule(input, system);

  ASSERT_TRUE(module);
  EXPECT_NE(
      system.findFieldByName("phase"), svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(
      system.findFieldByName("Velocity"), svmp::FE::INVALID_FIELD_ID);
  const auto artifact = module->effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_NE(
      artifact->json.find(
          "\"source\":\"MaterialInterfacePhasePair\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find("\"material_interface_marker\":71"),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"capability_label\":\"two_phase_material_interface_transport\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"momentum_relative_tolerance\":2.4999999999999999e-08"),
      std::string::npos);
#endif
}

TEST(LevelSetEquationTranslator,
     InitializesUnknownMaterialInterfaceLevelSetFromMeshVertexField)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryTriangleMesh();
  auto& local_mesh = mesh->local_mesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      local_mesh,
      svmp::EntityKind::Vertex,
      "level_set",
      svmp::FieldScalarType::Float64,
      1);
  auto* mesh_values = svmp::MeshFields::field_data_as<svmp::real_t>(
      local_mesh, mesh_field);
  ASSERT_NE(mesh_values, nullptr);
  const std::array<svmp::FE::Real, 3> expected{-0.25, 0.75, -0.5};
  std::copy(expected.begin(), expected.end(), mesh_values);

  const auto scalar_space = svmp::FE::spaces::SpaceFactory::create_h1(
      svmp::FE::ElementType::Triangle3, 1);
  const auto velocity_space =
      svmp::FE::spaces::SpaceFactory::create_vector_h1(
          svmp::FE::ElementType::Triangle3, 1, 2);
  svmp::FE::systems::FESystem system(mesh);
  const auto level_set = system.addField(svmp::FE::systems::FieldSpec{
      .name = "level_set",
      .space = scalar_space,
      .components = 1,
      .source_kind = svmp::FE::systems::FieldSourceKind::Unknown,
  });
  const auto negative_velocity =
      system.addField(svmp::FE::systems::FieldSpec{
          .name = "u_negative",
          .space = velocity_space,
          .components = 2,
      });
  const auto positive_velocity =
      system.addField(svmp::FE::systems::FieldSpec{
          .name = "u_positive",
          .space = velocity_space,
          .components = 2,
      });
  system.declareMaterialInterfaceTransportVelocity(
      svmp::FE::interfaces::MaterialInterfaceTransportVelocityDeclaration{
          .dimension = 2,
          .interface_marker = 71,
          .level_set_field = level_set,
          .negative_velocity_field = negative_velocity,
          .positive_velocity_field = positive_velocity,
          .level_set_isovalue = 0.0,
          .negative_trace_weight = 0.25,
          .positive_trace_weight = 0.75,
          .geometry_domain_id = "material_interface",
          .owner_component = "incompressible_two_fluid",
      });

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "triangle";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "level_set"};
  input.equation_params["Level_set_source"] =
      svmp::Physics::ParameterValue{true, "unknown"};
  input.equation_params["Auto_register_level_set_field"] =
      svmp::Physics::ParameterValue{true, "false"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "material_interface_phase_pair"};
  input.equation_params["Material_interface_marker"] =
      svmp::Physics::ParameterValue{true, "71"};
  input.equation_params["Enable_conservative_phase_transport"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params["Conservative_phase_field_name"] =
      svmp::Physics::ParameterValue{true, "phase"};

  auto module =
      application::translators::level_set::createModule(input, system);
  ASSERT_TRUE(module);
  ASSERT_NO_THROW(system.setup({}));

  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  auto state = factory->createVector(system.dofHandler().getNumDofs());
  state->zero();
  module->applyInitialConditions(system, *state);

  const auto* entity_map =
      system.fieldDofHandler(level_set).getEntityDofMap();
  ASSERT_NE(entity_map, nullptr);
  const auto offset = system.fieldDofOffset(level_set);
  const auto values = state->localSpan();
  for (svmp::FE::GlobalIndex vertex = 0; vertex < 3; ++vertex) {
    const auto vertex_dofs = entity_map->getVertexDofs(vertex);
    ASSERT_EQ(vertex_dofs.size(), 1u);
    const auto dof = offset + vertex_dofs.front();
    ASSERT_GE(dof, 0);
    ASSERT_LT(static_cast<std::size_t>(dof), values.size());
    EXPECT_DOUBLE_EQ(values[static_cast<std::size_t>(dof)],
                     expected[static_cast<std::size_t>(vertex)]);
  }
#endif
}

TEST(LevelSetEquationTranslator, RoutesCoupledTransportToEquationsOperator)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Coupled"] =
      svmp::Physics::ParameterValue{true, "true"};
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "Velocity"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "coupled_field"};
  input.equation_params["Auto_register_velocity_field"] =
      svmp::Physics::ParameterValue{true, "true"};

  svmp::FE::systems::FESystem system(mesh);
  auto module = application::translators::level_set::createModule(input, system);

  ASSERT_TRUE(module);
  EXPECT_TRUE(system.hasOperator("equations"));
  EXPECT_FALSE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator, RoutesSoleUncoupledTransportToEquationsOperator)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Coupled"] =
      svmp::Physics::ParameterValue{true, "false"};
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "prescribed_data"};
  input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "LevelSetAdvectionVelocity"};
  input.equation_params["Auto_register_velocity_field"] =
      svmp::Physics::ParameterValue{true, "true"};

  const auto resolve = [&](bool sole_equation) {
    auto snapshot =
        std::make_shared<application::core::LevelSetEquationInputSnapshot>();
    snapshot->installation_input = input;
    snapshot->sole_equation = sole_equation;
    return application::translators::level_set::resolveConfiguration(
        std::move(snapshot));
  };
  // Beside other equations an uncoupled transport keeps an operator of its
  // own; alone in its deck it is the monolithic operator.
  EXPECT_EQ(resolve(false)->options.operator_tag, "level_set");
  const auto sole = resolve(true);
  EXPECT_EQ(sole->options.operator_tag, "equations");

  svmp::FE::systems::FESystem system(mesh);
  auto module =
      application::translators::level_set::createModule(*sole, system);
  ASSERT_TRUE(module);
  EXPECT_TRUE(system.hasOperator("equations"));
  EXPECT_FALSE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     CoupledPrescribedAngleRegistersGeometryWithoutScalarResidual)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 242;
  constexpr int wall_marker = 17;
  svmp::Physics::formulations::navier_stokes::
      forceLink_NavierStokesRegister();
  auto mesh = makeRegistryQuadMesh();
  // Decision D4: a prescribed contact wall is a planar wall with Navier slip
  // and a strong normal-only velocity condition, audited on the complete
  // wall marker.  Give this fixture the right wall (outward normal +x).
  auto& local_mesh = mesh->local_mesh();
  local_mesh.register_label("prescribed_contact_wall", wall_marker);
  for (svmp::index_t face = 0;
       face < static_cast<svmp::index_t>(local_mesh.n_faces()); ++face) {
    const auto vertices = local_mesh.face_vertices(face);
    if (vertices.size() == 2u &&
        std::all_of(vertices.begin(), vertices.end(), [&](svmp::index_t vertex) {
          return local_mesh.X_ref().at(
                     static_cast<std::size_t>(2 * vertex)) == 1.0;
        })) {
      local_mesh.set_boundary_label(face, wall_marker);
    }
  }

  svmp::Physics::EquationModuleInput level_set_input{};
  level_set_input.equation_type = "level_set";
  level_set_input.mesh_name = "quad";
  level_set_input.mesh = mesh->local_mesh_ptr();
  level_set_input.equation_params["Coupled"] =
      svmp::Physics::ParameterValue{true, "true"};
  level_set_input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  level_set_input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "Velocity"};
  level_set_input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "coupled_field"};
  level_set_input.equation_params["Auto_register_velocity_field"] =
      svmp::Physics::ParameterValue{true, "true"};

  svmp::FE::systems::FESystem system(mesh);
  auto level_set_module =
      application::translators::level_set::createModule(level_set_input, system);
  ASSERT_TRUE(level_set_module);
  const auto phi = system.findFieldByName("phi");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);

  svmp::Physics::EquationModuleInput fluid_input{};
  fluid_input.equation_type = "fluid";
  fluid_input.mesh_name = "quad";
  fluid_input.mesh = mesh->local_mesh_ptr();
  fluid_input.default_domain.params["Density"] =
      svmp::Physics::ParameterValue{true, "1.0"};
  fluid_input.default_domain.params["Viscosity.model"] =
      svmp::Physics::ParameterValue{true, "Constant"};
  fluid_input.default_domain.params["Viscosity.Value"] =
      svmp::Physics::ParameterValue{true, "0.01"};

  svmp::Physics::BoundaryConditionInput free_surface{};
  free_surface.name = "free_surface";
  free_surface.boundary_marker = svmp::INVALID_LABEL;
  free_surface.params["Type"] =
      svmp::Physics::ParameterValue{true, "Free_surface"};
  free_surface.params["Implementation"] =
      svmp::Physics::ParameterValue{true, "UnfittedLevelSet"};
  free_surface.params["Interface_marker"] =
      svmp::Physics::ParameterValue{true, std::to_string(interface_marker)};
  free_surface.params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi"};
  free_surface.params["Active_domain"] =
      svmp::Physics::ParameterValue{true, "LevelSetNegative"};
  free_surface.params["Contact_line_model"] =
      svmp::Physics::ParameterValue{true, "PrescribedContactAngle"};
  free_surface.params["Contact_line_wall_markers"] =
      svmp::Physics::ParameterValue{true, std::to_string(wall_marker)};
  free_surface.params["Contact_line_wall_normal"] =
      svmp::Physics::ParameterValue{true, "1.0 0.0 0.0"};
  free_surface.params["Contact_angle_degrees"] =
      svmp::Physics::ParameterValue{true, "60.0"};
  free_surface.params["Wall_slip_model"] =
      svmp::Physics::ParameterValue{true, "Navier"};
  free_surface.params["Wall_slip_length"] =
      svmp::Physics::ParameterValue{true, "0.2"};
  fluid_input.boundary_conditions.push_back(std::move(free_surface));

  svmp::Physics::BoundaryConditionInput wall{};
  wall.name = "prescribed_contact_wall";
  wall.boundary_marker = wall_marker;
  wall.params["Type"] =
      svmp::Physics::ParameterValue{true, "Dirichlet"};
  wall.params["Value"] = svmp::Physics::ParameterValue{true, "0.0"};
  wall.params["Effective_direction"] =
      svmp::Physics::ParameterValue{true, "1 0"};
  fluid_input.boundary_conditions.push_back(std::move(wall));

  auto fluid_module =
      svmp::Physics::EquationModuleRegistry::instance().create(
          "fluid", fluid_input, system);
  ASSERT_TRUE(fluid_module);

  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source =
      svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "free_surface";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  const int contact_marker = svmp::FE::interfaces::
      stableGeneratedInterfaceBoundaryIntersectionMarker(key);

  EXPECT_TRUE(
      system.isGeneratedEmbeddedInterfaceMarkerRegistered(contact_marker));
  bool found_contact_residual = false;
  for (const auto& record : system.formulationRecords()) {
    if (!containsInterfaceMarker(record.residual_expr.get(), contact_marker)) {
      continue;
    }
    found_contact_residual = true;
  }
  EXPECT_FALSE(found_contact_residual);
  EXPECT_TRUE(system.hasOperator("equations"));
  EXPECT_FALSE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     CoupledDynamicContactAngleRoutesContactAndSharpWallGeometry)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 243;
  constexpr int wall_marker = 18;
  svmp::Physics::formulations::navier_stokes::
      forceLink_NavierStokesRegister();
  auto mesh = makeRegistryQuadMesh();
  // The production DynamicContactAngle validator audits the complete wall
  // marker, not merely the BC declaration.  Give this registry fixture the
  // right-wall topology whose physical outward normal is +x.
  auto& local_mesh = mesh->local_mesh();
  local_mesh.register_label("dynamic_contact_wall", wall_marker);
  for (svmp::index_t face = 0;
       face < static_cast<svmp::index_t>(local_mesh.n_faces()); ++face) {
    const auto vertices = local_mesh.face_vertices(face);
    if (vertices.size() == 2u &&
        std::all_of(vertices.begin(), vertices.end(), [&](svmp::index_t vertex) {
          return local_mesh.X_ref().at(
                     static_cast<std::size_t>(2 * vertex)) == 1.0;
        })) {
      local_mesh.set_boundary_label(face, wall_marker);
    }
  }

  svmp::Physics::EquationModuleInput level_set_input{};
  level_set_input.equation_type = "level_set";
  level_set_input.mesh_name = "quad";
  level_set_input.mesh = mesh->local_mesh_ptr();
  level_set_input.equation_params["Coupled"] =
      svmp::Physics::ParameterValue{true, "true"};
  level_set_input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_dynamic"};
  level_set_input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "Velocity"};
  level_set_input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "coupled_field"};
  level_set_input.equation_params["Auto_register_velocity_field"] =
      svmp::Physics::ParameterValue{true, "true"};

  svmp::FE::systems::FESystem system(mesh);
  auto level_set_module =
      application::translators::level_set::createModule(level_set_input, system);
  ASSERT_TRUE(level_set_module);
  const auto phi = system.findFieldByName("phi_dynamic");
  ASSERT_NE(phi, svmp::FE::INVALID_FIELD_ID);

  svmp::Physics::EquationModuleInput fluid_input{};
  fluid_input.equation_type = "fluid";
  fluid_input.mesh_name = "quad";
  fluid_input.mesh = mesh->local_mesh_ptr();
  fluid_input.default_domain.params["Density"] =
      svmp::Physics::ParameterValue{true, "1.0"};
  fluid_input.default_domain.params["Viscosity.model"] =
      svmp::Physics::ParameterValue{true, "Constant"};
  fluid_input.default_domain.params["Viscosity.Value"] =
      svmp::Physics::ParameterValue{true, "0.01"};

  svmp::Physics::BoundaryConditionInput free_surface{};
  free_surface.name = "free_surface";
  free_surface.boundary_marker = svmp::INVALID_LABEL;
  free_surface.params["Type"] =
      svmp::Physics::ParameterValue{true, "Free_surface"};
  free_surface.params["Implementation"] =
      svmp::Physics::ParameterValue{true, "UnfittedLevelSet"};
  free_surface.params["Interface_marker"] =
      svmp::Physics::ParameterValue{true, std::to_string(interface_marker)};
  free_surface.params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_dynamic"};
  free_surface.params["Active_domain"] =
      svmp::Physics::ParameterValue{true, "LevelSetNegative"};
  free_surface.params["Generated_interface_geometry"] =
      svmp::Physics::ParameterValue{true, "LinearCorner"};
  free_surface.params["Small_cut_aggregation"] =
      svmp::Physics::ParameterValue{true, "false"};
  free_surface.params["Surface_tension"] =
      svmp::Physics::ParameterValue{true, "0.8"};
  free_surface.params["Contact_line_model"] =
      svmp::Physics::ParameterValue{true, "DynamicContactAngle"};
  free_surface.params["Contact_line_wall_markers"] =
      svmp::Physics::ParameterValue{true, std::to_string(wall_marker)};
  free_surface.params["Contact_line_wall_normal"] =
      svmp::Physics::ParameterValue{true, "1.0 0.0 0.0"};
  free_surface.params["Contact_angle_degrees"] =
      svmp::Physics::ParameterValue{true, "60.0"};
  free_surface.params["Contact_line_mobility"] =
      svmp::Physics::ParameterValue{true, "0.5"};
  free_surface.params["Wall_slip_model"] =
      svmp::Physics::ParameterValue{true, "Navier"};
  free_surface.params["Wall_slip_length"] =
      svmp::Physics::ParameterValue{true, "0.2"};
  fluid_input.boundary_conditions.push_back(std::move(free_surface));

  svmp::Physics::BoundaryConditionInput wall{};
  wall.name = "dynamic_contact_wall";
  wall.boundary_marker = wall_marker;
  wall.params["Type"] =
      svmp::Physics::ParameterValue{true, "Dirichlet"};
  wall.params["Value"] = svmp::Physics::ParameterValue{true, "0.0"};
  wall.params["Effective_direction"] =
      svmp::Physics::ParameterValue{true, "1 0"};
  fluid_input.boundary_conditions.push_back(std::move(wall));

  auto fluid_module =
      svmp::Physics::EquationModuleRegistry::instance().create(
          "fluid", fluid_input, system);
  ASSERT_TRUE(fluid_module);
  const auto velocity = system.findFieldByName("Velocity");
  ASSERT_NE(velocity, svmp::FE::INVALID_FIELD_ID);

  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "free_surface";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  const int contact_marker = svmp::FE::interfaces::
      stableGeneratedInterfaceBoundaryIntersectionMarker(key);
  svmp::FE::interfaces::GeneratedActiveBoundaryMarkerKey active_key{};
  active_key.source =
      svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  active_key.domain_id = "free_surface";
  active_key.interface_marker = interface_marker;
  active_key.boundary_marker = wall_marker;
  active_key.side = svmp::FE::geometry::CutIntegrationSide::Negative;
  const int active_wall_marker =
      svmp::FE::interfaces::stableGeneratedActiveBoundaryMarker(active_key);

  bool found_contact_residual = false;
  bool found_sharp_wall_residual = false;
  bool found_velocity_phi_coupling = false;
  for (const auto& record : system.formulationRecords()) {
    if (record.operator_tag != "equations") {
      continue;
    }
    found_contact_residual = found_contact_residual ||
        containsInterfaceMarker(record.residual_expr.get(), contact_marker);
    found_sharp_wall_residual = found_sharp_wall_residual ||
        containsInterfaceMarker(record.residual_expr.get(), active_wall_marker);
    found_velocity_phi_coupling = found_velocity_phi_coupling ||
        std::find(record.block_couplings.begin(),
                  record.block_couplings.end(),
                  std::pair<svmp::FE::FieldId, svmp::FE::FieldId>{
                      velocity, phi}) != record.block_couplings.end();
  }
  EXPECT_TRUE(found_contact_residual);
  EXPECT_TRUE(found_sharp_wall_residual);
  EXPECT_FALSE(found_velocity_phi_coupling);
  EXPECT_TRUE(system.hasOperator("equations"));
  EXPECT_FALSE(system.hasOperator("level_set"));
#endif
}

TEST(LevelSetEquationTranslator,
     InvalidWetExtensionDoesNotRegisterTransportFields)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeRegistryQuadMesh();

  svmp::Physics::EquationModuleInput input{};
  input.equation_type = "level_set";
  input.mesh_name = "quad";
  input.mesh = mesh->local_mesh_ptr();
  input.equation_params["Level_set_field_name"] =
      svmp::Physics::ParameterValue{true, "phi_pending"};
  input.equation_params["Velocity_field_name"] =
      svmp::Physics::ParameterValue{true, "extension_pending"};
  input.equation_params["Velocity_source"] =
      svmp::Physics::ParameterValue{true, "coupled_field"};
  input.equation_params["Advection_velocity_extension_method"] =
      svmp::Physics::ParameterValue{true, "wall_compatible_normal"};

  svmp::FE::systems::FESystem system(mesh);
  EXPECT_THROW(
      (void)application::translators::level_set::createModule(input, system),
      std::runtime_error);
  EXPECT_EQ(system.findFieldByName("phi_pending"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("extension_pending"),
            svmp::FE::INVALID_FIELD_ID);
  EXPECT_FALSE(system.hasOperator("level_set"));
  EXPECT_TRUE(system.formulationRecords().empty());
#endif
}

TEST(LevelSetEquationTranslator, TranslatesJITPolicy)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  const auto make_input = [](const std::shared_ptr<svmp::Mesh>& mesh,
                             std::string module_options) {
    svmp::Physics::EquationModuleInput input{};
    input.equation_type = "level_set";
    input.mesh_name = "quad";
    input.mesh = mesh->local_mesh_ptr();
    input.module_options = std::move(module_options);
    input.equation_params["Level_set_field_name"] =
        svmp::Physics::ParameterValue{true, "phi"};
    input.equation_params["Velocity_field_name"] =
        svmp::Physics::ParameterValue{true, "unused_velocity"};
    input.equation_params["Velocity_source"] =
        svmp::Physics::ParameterValue{true, "constant"};
    input.equation_params["Constant_velocity"] =
        svmp::Physics::ParameterValue{true, "1.0 0.0 0.0"};
    return input;
  };

  {
    auto mesh = makeRegistryQuadMesh();
    auto input = make_input(mesh, "jit = true; jit_specialization = false");

    svmp::FE::systems::FESystem system(mesh);
    if (svmp::FE::forms::jit::llvmJITEnabled()) {
      auto module =
          application::translators::level_set::createModule(input, system);
      ASSERT_TRUE(module);
      const auto* jit = firstJitKernelInOperator(system, "level_set");
      ASSERT_NE(jit, nullptr);
      const auto& options = jit->jitOptions();
      EXPECT_TRUE(options.enable);
      EXPECT_EQ(options.optimization_level, 3);
      EXPECT_FALSE(options.specialization.enable);
      EXPECT_TRUE(options.specialization.specialize_n_qpts);
      EXPECT_TRUE(options.specialization.specialize_dofs);
    } else {
      try {
        (void)application::translators::level_set::createModule(input, system);
        FAIL() << "explicit level-set jit=true unexpectedly fell back";
      } catch (const std::runtime_error& error) {
        const std::string diagnostic = error.what();
        EXPECT_NE(diagnostic.find("jit=true was explicitly requested"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("FE_ENABLE_LLVM_JIT"),
                  std::string::npos);
      }
    }
  }

  {
    auto mesh = makeRegistryQuadMesh();
    auto input = make_input(mesh, "jit = false; jit_specialization = true");

    svmp::FE::systems::FESystem system(mesh);
    auto module = application::translators::level_set::createModule(input, system);

    ASSERT_TRUE(module);
    EXPECT_EQ(firstJitKernelInOperator(system, "level_set"), nullptr);
  }

  {
    ScopedUnsetEnvironmentVariable oop_jit_env("SVMP_OOP_JIT_ENABLE");
    ScopedUnsetEnvironmentVariable fe_jit_env("SVMP_FE_JIT_ENABLE");
    auto mesh = makeRegistryQuadMesh();
    auto input = make_input(mesh, "");

    svmp::FE::systems::FESystem system(mesh);
    auto module =
        application::translators::level_set::createModule(input, system);

    ASSERT_TRUE(module);
    const auto* jit = firstJitKernelInOperator(system, "level_set");
    EXPECT_EQ(jit != nullptr, svmp::FE::forms::jit::llvmJITEnabled());
  }
#endif
}
