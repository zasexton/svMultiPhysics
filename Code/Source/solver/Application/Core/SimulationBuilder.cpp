#include "Application/Core/SimulationBuilder.h"

#include "Application/Core/BackendEnvironment.h"
#include "Application/Core/LevelSetCutConfiguration.h"
#include "Application/Core/OopMpiLog.h"
#include "Application/Translators/EquationTranslator.h"
#include "Application/Translators/LevelSetEquationTranslator.h"
#include "Application/Translators/MeshTranslator.h"

#include "FE/Interfaces/LevelSetInterfaceDomain.h"
#include "FE/Backends/Interfaces/BackendFactory.h"
#include "FE/Backends/Interfaces/BackendKind.h"
#include "FE/Backends/Interfaces/GenericVector.h"
#include "FE/Backends/Interfaces/LinearSolver.h"
#include "FE/Backends/Utils/BackendOptions.h"
#include "FE/Assembly/CompositeMeshAccess.h"
#include "FE/Dofs/DofHandler.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Interfaces/LevelSetGeometrySnapshot.h"
#include "FE/Systems/ALEBinding.h"
#include "FE/Systems/FESystem.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Systems/SystemManifest.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "Mesh/Mesh.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Core/PhysicsModule.h"
#include "Physics/Core/EquationModuleInput.h"
#include "Physics/Options/NavierStokesOptionSchema.h"
#include "Physics/Options/NavierStokesRegistration.h"
#include "Parameters.h"
#include "consts.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Core/EnvironmentNames.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>


namespace {

std::string lower_copy(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string trim_copy(std::string value)
{
  const auto not_space = [](unsigned char c) { return !std::isspace(c); };
  value.erase(value.begin(),
              std::find_if(value.begin(), value.end(), not_space));
  value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(),
              value.end());
  return value;
}

svmp::FE::backends::BackendKind selectBackend(const Parameters& params);

svmp::FE::backends::SolverOptions translateSolverOptions(
    const Parameters& params,
    svmp::FE::backends::BackendKind backend_kind);

void requireTwoFluidMaterialInterfaceSolverEnvelope(
    svmp::FE::backends::BackendKind backend_kind,
    svmp::FE::backends::SolverMethod solver_method)
{
  if (backend_kind != svmp::FE::backends::BackendKind::FSILS) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] two_fluid_material_interface_solver_requires_fsils");
  }
  if (solver_method != svmp::FE::backends::SolverMethod::BlockSchur) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] two_fluid_material_interface_solver_requires_block_schur");
  }
}

void preflightNavierStokesFittedSurfaceContactCapabilities(
    const Parameters& params,
    const std::map<std::string, std::shared_ptr<svmp::Mesh>>& meshes)
{
  for (const auto* equation : params.equation_parameters) {
    if (equation == nullptr || !equation->type.defined()) {
      continue;
    }
    const auto type = lower_copy(trim_copy(equation->type.value()));
    if (type != "fluid" && type != "stokes") {
      continue;
    }
    const auto input =
        application::translators::EquationTranslator::buildInput(
            *equation, meshes);
    svmp::Physics::formulations::navier_stokes::
        preflightFittedSurfaceContactCapability(input);
  }
}

void preflightAndPreRegisterMaterialInterfaceDependencies(
    const Parameters& params,
    application::core::SimulationComponents& components)
{
  namespace level_set = application::translators::level_set;
  namespace navier_stokes =
      svmp::Physics::formulations::navier_stokes;
  const auto& meshes = components.meshes;
  auto& system = *components.fe_system;

  struct MaterialTransportCandidate {
    application::core::ResolvedLevelSetEquationHandle configuration{};
    level_set::MaterialInterfaceTransportDependency dependency{};
  };
  struct TwoFluidCandidate {
    svmp::Physics::EquationModuleInput input{};
    navier_stokes::IncompressibleTwoFluidDependency dependency{};
  };
  std::vector<MaterialTransportCandidate> transports;
  std::vector<TwoFluidCandidate> owners;
  std::optional<std::string> carried_field;
  const svmp::MeshBase* carried_mesh = nullptr;
  const auto equation_count = static_cast<std::size_t>(std::count_if(
      params.equation_parameters.begin(), params.equation_parameters.end(),
      [](const auto* equation) { return equation != nullptr; }));

  components.resolved_level_set_equations_by_input_index.assign(
      params.equation_parameters.size(), {});
  for (std::size_t equation_index = 0u;
       equation_index < params.equation_parameters.size();
       ++equation_index) {
    const auto* equation = params.equation_parameters[equation_index];
    if (equation == nullptr) {
      continue;
    }
    if (!equation->type.defined()) {
      continue;
    }
    const auto type = lower_copy(trim_copy(equation->type.value()));
    if (type != "fluid" && type != "stokes" &&
        type != "level_set" && type != "levelset" &&
        type != "level_set_transport") {
      continue;
    }
    auto input = application::translators::EquationTranslator::buildInput(
        *equation, meshes);
    if (type == "fluid" || type == "stokes") {
      if (auto field = navier_stokes::carriedFreeSurfaceLevelSet(input)) {
        if (carried_field)
          throw std::invalid_argument("multiple flows requested a carried material interface");
        carried_field = std::move(field);
        carried_mesh = input.mesh.get();
      }
      if (auto dependency =
              navier_stokes::incompressibleTwoFluidDependency(
                  input, system)) {
        owners.push_back(TwoFluidCandidate{
            .input = std::move(input),
            .dependency = std::move(*dependency),
        });
      }
      continue;
    }
    auto snapshot = application::translators::EquationTranslator::
        snapshotLevelSetEquationInput(*equation, std::move(input),
                                      equation_count == 1u);
    auto configuration = level_set::resolveConfiguration(std::move(snapshot));
    components.resolved_level_set_equations_by_input_index[equation_index] =
        configuration;
    if (auto dependency = level_set::materialInterfaceTransportDependency(
            *configuration)) {
      transports.push_back(MaterialTransportCandidate{
          .configuration = std::move(configuration),
          .dependency = std::move(*dependency),
      });
    }
  }

  if (carried_field) {
    if (!owners.empty() || !transports.empty())
      throw std::invalid_argument("a carried single-phase surface cannot own a two-fluid transport equation");
    std::shared_ptr<const svmp::FE::spaces::FunctionSpace> space;
    for (auto& equation : components.resolved_level_set_equations_by_input_index) {
      if (!equation || equation->options.level_set.field_name != *carried_field) continue;
      if (space || equation->source_mesh.get() != carried_mesh || equation->options.conservative_phase.enabled)
        throw std::invalid_argument("incompatible level-set equation for the carried surface '" + *carried_field + "'");
      auto selected = std::make_shared<application::core::ResolvedLevelSetEquationConfiguration>(*equation);
      selected->carried_material_interface = true;
      space = selected->level_set_space;
      equation = std::move(selected);
    }
    if (!space)
      space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Triangle3, 1);
    const auto existing = system.findFieldByName(*carried_field);
    if (existing == svmp::FE::INVALID_FIELD_ID) {
      system.addField({.name = *carried_field, .space = space,
                       .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
    } else {
      const auto& rec = system.fieldRecord(existing);
      if (rec.source_kind != svmp::FE::systems::FieldSourceKind::PrescribedData || rec.components != 1 ||
          !rec.space || rec.space->element_type() != svmp::FE::ElementType::Triangle3 ||
          rec.space->polynomial_order() != 1 || rec.space->space_type() != svmp::FE::spaces::SpaceType::H1)
        throw std::invalid_argument("incompatible background field for the carried surface '" + *carried_field + "'");
    }
  }

  if (transports.size() > 1u || owners.size() > 1u) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] ambiguous_material_interface_dependency_pair");
  }
  if (transports.size() == 1u && owners.empty()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] material_interface_dependency_missing_two_fluid_owner");
  }
  if (owners.size() == 1u && transports.empty()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] two_fluid_dependency_missing_material_interface_transport");
  }
  if (transports.empty()) {
    return;
  }
  if (equation_count != 2u) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] two_fluid_material_interface_solver_requires_exact_equation_pair");
  }

  const auto& transport = transports.front().dependency;
  const auto& owner = owners.front().dependency;
  if (transport.interface_marker != owner.interface_marker) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] material_interface_dependency_marker_mismatch");
  }
  if (transport.mesh == nullptr || owner.mesh == nullptr ||
      transport.mesh != owner.mesh ||
      transport.mesh_name != owner.mesh_name ||
      transport.dimension != owner.dimension ||
      transport.level_set_field_name != owner.level_set_field_name ||
      transport.operator_tag != owner.operator_tag) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] material_interface_dependency_contract_mismatch");
  }

  const std::array<std::string_view, 6> field_names{
      transport.level_set_field_name,
      transport.conservative_phase_field_name,
      owner.negative_velocity_field_name,
      owner.positive_velocity_field_name,
      owner.negative_pressure_field_name,
      owner.positive_pressure_field_name,
  };
  for (std::size_t i = 0u; i < field_names.size(); ++i) {
    if (field_names[i].empty()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] material_interface_dependency_empty_field_name");
    }
    for (std::size_t j = i + 1u; j < field_names.size(); ++j) {
      if (field_names[i] == field_names[j]) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] material_interface_dependency_field_name_collision");
      }
    }
  }

  const auto backend_kind = selectBackend(params);
  const auto solver_options =
      translateSolverOptions(params, backend_kind);
  requireTwoFluidMaterialInterfaceSolverEnvelope(
      backend_kind, solver_options.method);

  const auto register_dependencies = [&](auto& target_system) {
    level_set::preRegisterMaterialInterfaceTransportFields(
        *transports.front().configuration, target_system);
    navier_stokes::preRegisterIncompressibleTwoFluidDependencyFields(
        owners.front().input, target_system);
  };

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
  const auto mesh_it = meshes.find(transport.mesh_name);
  if (mesh_it == meshes.end() || mesh_it->second == nullptr ||
      mesh_it->second->local_mesh_ptr().get() != transport.mesh) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] material_interface_dependency_mesh_preflight_mismatch");
  }
  svmp::FE::systems::FESystem probe(mesh_it->second);
  for (std::size_t index = 0u;
       index < system.registeredFieldCount(); ++index) {
    const auto field = static_cast<svmp::FE::FieldId>(index);
    const auto& record = system.fieldRecord(field);
    const auto copied = probe.addField(svmp::FE::systems::FieldSpec{
        .name = record.name,
        .space = record.space,
        .components = record.components,
        .scope = record.scope,
        .interface_marker = record.interface_marker,
        .participant_name = record.participant_name,
        .participant_domain_id = record.participant_domain_id,
        .source_kind = record.source_kind,
        .derived = record.derived,
        .solver_role = record.solver_role,
        .solver_block = record.solver_block,
    });
    if (copied != record.id) {
      throw std::logic_error(
          "[svMultiPhysics::Application] material_interface_dependency_probe_field_order_mismatch");
    }
  }
  for (const auto& declaration :
       system.materialInterfaceTransportVelocityDeclarations()) {
    probe.declareMaterialInterfaceTransportVelocity(declaration);
  }
  register_dependencies(probe);
#else
  throw std::runtime_error(
      "[svMultiPhysics::Application] material_interface_dependency_preflight_requires_mesh_integration");
#endif

  register_dependencies(system);
}

void preRegisterFutureWetExtensionVelocity(
    const Parameters& params,
    const std::map<std::string, std::shared_ptr<svmp::Mesh>>& meshes,
    const std::vector<application::core::ResolvedLevelSetEquationHandle>&
        resolved_level_set_equations_by_input_index,
    svmp::FE::systems::FESystem& system)
{
  const EquationParameters* unique_fluid = nullptr;
  std::size_t fluid_index = 0u;
  for (std::size_t index = 0u; index < params.equation_parameters.size();
       ++index) {
    const auto* equation = params.equation_parameters[index];
    if (equation == nullptr || !equation->type.defined() ||
        lower_copy(trim_copy(equation->type.value())) != "fluid") {
      continue;
    }
    if (unique_fluid != nullptr) {
      // Existing level-set validation rejects an ambiguous/missing physical
      // source.  Do not manufacture ownership when more than one fluid could
      // provide the conventional Velocity field.
      return;
    }
    unique_fluid = equation;
    fluid_index = index;
  }
  if (unique_fluid == nullptr) {
    return;
  }

  bool needs_future_velocity = false;
  for (std::size_t index = 0u;
       index < resolved_level_set_equations_by_input_index.size();
       ++index) {
    const auto& configuration =
        resolved_level_set_equations_by_input_index[index];
    if (!configuration || configuration->carried_material_interface) {
      continue;
    }
    const auto& source =
        configuration->options.advection
            .algebraic_extension_source_field_name;
    if (source.empty()) {
      continue;
    }
    if (source == "Velocity" && index < fluid_index) {
      needs_future_velocity = true;
    }
  }

  if (!needs_future_velocity) {
    return;
  }

  const auto fluid_input =
      application::translators::EquationTranslator::buildInput(
          *unique_fluid, meshes);
  const auto field = svmp::Physics::formulations::navier_stokes::
      preRegisterPrimaryVelocityField(fluid_input, system);
  application::core::oopCout()
      << "[svMultiPhysics::Application] SimulationBuilder: pre-registered "
         "future wet-extension physical velocity field='Velocity' field_id="
      << field << std::endl;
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
  std::ostringstream oss;
  oss << "[svMultiPhysics::Application] state_vector diagnostic=state_vector_fields"
      << " label='" << label << "'";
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
    oss << " [" << rec.name
        << " dofs=" << count
        << " norm=" << std::sqrt(std::max(0.0, sq_norm))
        << " mean=" << mean
        << " min=" << (count > 0 ? min_value : 0.0)
        << " max=" << (count > 0 ? max_value : 0.0)
        << "]";
  }
  application::core::oopCout() << oss.str() << std::endl;
}

svmp::FE::backends::SolverMethod toSolverMethod(const std::string& legacy_type)
{
  using svmp::FE::backends::SolverMethod;
  const auto v = lower_copy(legacy_type);

  if (v.empty()) {
    return SolverMethod::Direct;
  }
  if (v == "direct" || v == "eigen" || v == "sparse-lu" || v == "sparselu") {
    return SolverMethod::Direct;
  }
  if (v == "cg" || v == "conjugate-gradient") {
    return SolverMethod::CG;
  }
  if (v == "gmres") {
    return SolverMethod::GMRES;
  }
  if (v == "pgmres" || v == "ksppgmres") {
    return SolverMethod::PGMRES;
  }
  if (v == "bicg" || v == "bicgs" || v == "bi-conjugate-gradient") {
    return SolverMethod::BiCGSTAB;
  }
  if (v == "ns" || v == "bi-partitioned" || v == "bpn" || v == "bipn") {
    return SolverMethod::BlockSchur;
  }

  throw std::runtime_error("[svMultiPhysics::Application] Unsupported linear solver type '" + legacy_type +
                           "' for the new solver. Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the "
                           "legacy solver.");
}

svmp::FE::backends::PreconditionerType toPreconditioner(const std::string& legacy_prec)
{
  using svmp::FE::backends::PreconditionerType;
  const auto v = lower_copy(legacy_prec);

  // The deck reader's name table is the one list of <Preconditioner> names, so every
  // spelling it accepts (for example both "rcs" and "row-column-scaling") selects the
  // same preconditioner here.
  const auto named = consts::preconditioner_name_to_type.find(v);
  if (named == consts::preconditioner_name_to_type.end()) {
    return PreconditionerType::None;
  }
  switch (named->second) {
    case consts::PreconditionerType::PREC_NONE:
      return PreconditionerType::None;
    case consts::PreconditionerType::PREC_FSILS:
      // Legacy FSILS "fsils" preconditioner corresponds to the built-in diagonal scaling.
      return PreconditionerType::Diagonal;
    case consts::PreconditionerType::PREC_RCS:
    case consts::PreconditionerType::PREC_PETSC_RCS:
      return PreconditionerType::RowColumnScaling;
    case consts::PreconditionerType::PREC_PETSC_JACOBI:
    case consts::PreconditionerType::PREC_TRILINOS_DIAGONAL:
    case consts::PreconditionerType::PREC_TRILINOS_BLOCK_JACOBI:
      return PreconditionerType::Diagonal;
    case consts::PreconditionerType::PREC_TRILINOS_ILU:
    case consts::PreconditionerType::PREC_TRILINOS_ILUT:
    case consts::PreconditionerType::PREC_TRILINOS_IC:
    case consts::PreconditionerType::PREC_TRILINOS_ICT:
      return PreconditionerType::ILU;
    case consts::PreconditionerType::PREC_TRILINOS_ML:
      return PreconditionerType::AMG;
  }
  return PreconditionerType::None;
}

svmp::FE::backends::RightPreconditionerType toRightPreconditioner(const std::string& value)
{
  using svmp::FE::backends::RightPreconditionerType;
  const auto v = lower_copy(value);
  if (v.empty() || v == "none") {
    return RightPreconditionerType::None;
  }
  if (v == "amg" || v == "sa-amg" || v == "aggregation-amg") {
    return RightPreconditionerType::Amg;
  }
  throw std::runtime_error("[svMultiPhysics::Application] Unsupported <Right_preconditioner> '" + value +
                           "'. Supported values: none, amg.");
}

svmp::FE::backends::FsilsBlockSchurSchurPreconditioner
toFsilsBlockSchurPreconditioner(const std::string& value)
{
  using svmp::FE::backends::FsilsBlockSchurSchurPreconditioner;
  const auto v = lower_copy(value);

  if (v.empty() || v == "diag-l" || v == "diagl" || v == "diag") {
    return FsilsBlockSchurSchurPreconditioner::DiagL;
  }
  if (v == "blockdiag-l" || v == "blockdiagl" || v == "blockdiag") {
    return FsilsBlockSchurSchurPreconditioner::BlockDiagL;
  }
  if (v == "ilu-l" || v == "ilul") {
    return FsilsBlockSchurSchurPreconditioner::ILUL;
  }
  if (v == "algebraic-shat" || v == "algebraic" || v == "shat") {
    return FsilsBlockSchurSchurPreconditioner::AlgebraicSchur;
  }

  throw std::runtime_error("[svMultiPhysics::Application] Unsupported FSILS BlockSchur Schur preconditioner '" +
                           value + "'.");
}

bool hasUnfittedLevelSetFreeSurface(const EquationParameters& eq)
{
  if (!eq.type.defined() || lower_copy(eq.type.value()) != "fluid") {
    return false;
  }

  // The implementation as the register resolves it (free-surface schema).
  auto is_unfitted = [](const BoundaryConditionParameters& bc) {
    const auto it = bc.extra_string_params.find("Implementation");
    if (it == bc.extra_string_params.end() || !it->second.defined()) {
      return false;
    }
    svmp::FE::options::OptionInput input;
    input.add("Implementation", it->second.value());
    return svmp::Physics::options::free_surface_application_keys(input)
               .implementation ==
           svmp::Physics::formulations::navier_stokes::
               FreeSurfaceImplementation::UnfittedLevelSet;
  };

  for (const auto* bc : eq.boundary_conditions) {
    if (bc == nullptr || !bc->type.defined()) {
      continue;
    }
    if (lower_copy(bc->type.value()) != "free_surface") {
      continue;
    }
    if (is_unfitted(*bc)) {
      return true;
    }
  }
  return false;
}

svmp::FE::backends::FsilsBlockSchurPrimaryApproximation
toFsilsBlockSchurPrimaryApproximation(const std::string& value)
{
  using svmp::FE::backends::FsilsBlockSchurPrimaryApproximation;
  const auto v = lower_copy(value);

  if (v.empty() || v == "diag-k" || v == "diagk" || v == "diag") {
    return FsilsBlockSchurPrimaryApproximation::DiagK;
  }
  if (v == "blockdiag-k" || v == "blockdiagk" || v == "blockdiag") {
    return FsilsBlockSchurPrimaryApproximation::BlockDiagK;
  }
  if (v == "ilu-k" || v == "iluk" || v == "ilu") {
    return FsilsBlockSchurPrimaryApproximation::ILUK;
  }
  if (v == "asm-k" || v == "asm") {
    return FsilsBlockSchurPrimaryApproximation::ASM;
  }

  throw std::runtime_error("[svMultiPhysics::Application] Unsupported FSILS BlockSchur momentum approximation '" +
                           value + "'.");
}

const EquationParameters* selectSolverEquation(const Parameters& params);

svmp::FE::backends::BackendKind selectBackend(const Parameters& params)
{
  using svmp::FE::backends::BackendKind;

  const EquationParameters* eq = selectSolverEquation(params);

  if (!eq || !eq->linear_solver.linear_algebra.defined()) {
    return BackendKind::FSILS;
  }

  const auto type = lower_copy(eq->linear_solver.linear_algebra.type.value());
  if (type == "fsils") {
    return BackendKind::FSILS;
  }
  if (type == "petsc") {
    return BackendKind::PETSc;
  }
  if (type == "trilinos") {
    return BackendKind::Trilinos;
  }
  if (type == "eigen") {
    return BackendKind::Eigen;
  }

  return BackendKind::FSILS;
}

bool applyFsilsLocalityOrderingEnv(svmp::FE::dofs::DofDistributionOptions& options)
{
  const char* env = svmp::FE::environment::value("SVMP_FSILS_LOCALITY_ORDERING");
  if (env == nullptr || env[0] == '\0') {
    return false;
  }

  const auto v = lower_copy(std::string(env));
  using S = svmp::FE::dofs::DofNumberingStrategy;
  if (v == "off" || v == "none" || v == "interleaved") {
    options.numbering = S::Interleaved;
    return true;
  }
  if (v == "auto" || v == "morton") {
    options.numbering = S::Morton;
    return true;
  }
  if (v == "hilbert") {
    options.numbering = S::Hilbert;
    return true;
  }
  if (v == "rcm" || v == "cuthill-mckee") {
    options.numbering = S::CuthillMcKee;
    return true;
  }

  throw std::runtime_error("[svMultiPhysics::Application] Unsupported SVMP_FSILS_LOCALITY_ORDERING='" +
                           std::string(env) + "'. Supported values: off, auto, morton, hilbert, rcm.");
}

std::string codim1StorageName(svmp::MeshCodim1StorageMode mode)
{
  switch (mode) {
    case svmp::MeshCodim1StorageMode::None:
      return "none";
    case svmp::MeshCodim1StorageMode::BoundaryOnly:
      return "boundary-only";
    case svmp::MeshCodim1StorageMode::Full:
      return "full";
    case svmp::MeshCodim1StorageMode::Explicit:
      return "explicit";
  }
  return "unknown";
}

const EquationParameters* firstEquation(const Parameters& params)
{
  for (const auto* e : params.equation_parameters) {
    if (e) {
      return e;
    }
  }
  return nullptr;
}

const EquationParameters* selectSolverEquation(const Parameters& params)
{
  const auto* first = firstEquation(params);
  if (first == nullptr) {
    return nullptr;
  }

  if (first->type.defined() &&
      application::translators::level_set::isEquationType(
          trim_copy(first->type.value()))) {
    for (const auto* e : params.equation_parameters) {
      if (!e || !e->type.defined()) {
        continue;
      }
      const auto owner_type = lower_copy(trim_copy(e->type.value()));
      if (owner_type == "fluid" || owner_type == "stokes") {
        return e;
      }
    }
  }

  return first;
}

std::vector<const EquationParameters*>
monolithicLinearControlEquations(const Parameters& params,
                                 const EquationParameters* selected)
{
  std::vector<const EquationParameters*> equations;
  for (const auto* equation : params.equation_parameters) {
    if (equation != nullptr && equation->coupled.defined() &&
        equation->coupled.value() &&
        equation->linear_solver.type.defined()) {
      equations.push_back(equation);
    }
  }
  if (equations.empty() && selected != nullptr) {
    equations.push_back(selected);
  }
  return equations;
}

svmp::FE::geometry::CutIntegrationSide toCutIntegrationSide(
    application::core::LevelSetActiveSide side) noexcept
{
  return side == application::core::LevelSetActiveSide::Positive
             ? svmp::FE::geometry::CutIntegrationSide::Positive
             : svmp::FE::geometry::CutIntegrationSide::Negative;
}

struct EquationCellDomainRestriction {
  application::core::ActiveCutVolumeRequest request{};
  svmp::FE::systems::FESystem::FormCellDomainRestriction restriction{};
};

std::vector<EquationCellDomainRestriction>
equationCellDomainRestrictions(
    const svmp::FE::systems::FESystem& system,
    const EquationParameters& equation)
{
  std::vector<EquationCellDomainRestriction> restrictions;
  const auto requests = application::core::activeCutVolumeRequests(equation);
  for (const auto& request : requests) {
    if (request.origin != application::core::ActiveCutVolumeRequestOrigin::Equation) {
      continue;
    }

    const auto field_id = system.findFieldByName(request.level_set_field_name);
    const int marker =
        application::core::requireResolvedActiveCutVolumeInterfaceMarker(
            system, request);

    const std::string equation_type =
        equation.type.defined() ? equation.type.value() : std::string{};
    restrictions.push_back(
        EquationCellDomainRestriction{
            .request = request,
            .restriction =
                svmp::FE::systems::FESystem::FormCellDomainRestriction{
                    .interface_marker = marker,
                    .side = toCutIntegrationSide(request.active_side),
                    .level_set_field = field_id,
                    .isovalue = static_cast<svmp::FE::Real>(request.isovalue),
                    .enable_level_set_shape_tangent =
                        field_id != svmp::FE::INVALID_FIELD_ID,
                    .diagnostic =
                        "equation_level_level_set_cut_domain equation_type='" +
                        equation_type + "' domain_id='" + request.domain_id +
                        "' level_set_field='" +
                        request.level_set_field_name + "'"}});
  }
  return restrictions;
}

svmp::FE::backends::SolverOptions translateSolverOptions(const Parameters& params,
                                                         svmp::FE::backends::BackendKind backend_kind)
{
  using svmp::FE::backends::SolverOptions;

  SolverOptions opts{};
  opts.passthrough.emplace_back(SolverOptions::primary_solve_record_option, "momentum");

  const EquationParameters* eq = selectSolverEquation(params);

  if (!eq) {
    return opts;
  }

  if (eq->linear_solver.type.defined()) {
    opts.method = toSolverMethod(eq->linear_solver.type.value());
  }

  if (eq->linear_solver.tolerance.defined()) {
    opts.rel_tol = static_cast<svmp::FE::Real>(eq->linear_solver.tolerance.value());
  }
  if (eq->linear_solver.absolute_tolerance.defined()) {
    opts.abs_tol = static_cast<svmp::FE::Real>(eq->linear_solver.absolute_tolerance.value());
  } else {
    // Match legacy defaults (LinearSolverParameters::Absolute_tolerance) when not explicitly set.
    opts.abs_tol = static_cast<svmp::FE::Real>(1.0e-10);
  }

  // The selected (usually fluid) solver owns the monolithic method, backend,
  // preconditioner, and BlockSchur controls.  Its stopping tolerances must,
  // however, honor every equation assembled into that coupled solve.  Using
  // only the fluid LS block can otherwise accept a linear update too coarse
  // for a transported level-set field.
  for (const auto* control :
       monolithicLinearControlEquations(params, eq)) {
    if (control->linear_solver.tolerance.defined()) {
      const auto value = static_cast<svmp::FE::Real>(
          control->linear_solver.tolerance.value());
      if (value > svmp::FE::Real{0.0}) {
        opts.rel_tol = std::min(opts.rel_tol, value);
      }
    }
    const auto absolute = static_cast<svmp::FE::Real>(
        control->linear_solver.absolute_tolerance.defined()
            ? control->linear_solver.absolute_tolerance.value()
            : 1.0e-10);
    if (absolute > svmp::FE::Real{0.0}) {
      opts.abs_tol = std::min(opts.abs_tol, absolute);
    }
  }
  if (eq->linear_solver.max_iterations.defined()) {
    opts.max_iter = eq->linear_solver.max_iterations.value();
  }
  if (eq->linear_solver.krylov_space_dimension.defined()) {
    opts.krylov_dim = eq->linear_solver.krylov_space_dimension.value();
  }

  if (eq->linear_solver.linear_algebra.defined()) {
    const auto& la = eq->linear_solver.linear_algebra;
    opts.preconditioner = toPreconditioner(la.preconditioner.value());
    opts.fsils_use_rcs = (opts.preconditioner == svmp::FE::backends::PreconditionerType::RowColumnScaling);

    if (backend_kind == svmp::FE::backends::BackendKind::Trilinos && la.configuration_file.defined()) {
      opts.trilinos_xml_file = la.configuration_file.value();
    }
  }

  const bool is_oop_ustruct =
      eq->type.defined() && lower_copy(eq->type.value()) == "ustruct";
  const bool is_fsils_gmres_family =
      backend_kind == svmp::FE::backends::BackendKind::FSILS &&
      (opts.method == svmp::FE::backends::SolverMethod::GMRES ||
       opts.method == svmp::FE::backends::SolverMethod::PGMRES ||
       opts.method == svmp::FE::backends::SolverMethod::FGMRES);
  const bool has_diagonal_like_scaling =
      opts.preconditioner == svmp::FE::backends::PreconditionerType::None ||
      opts.preconditioner == svmp::FE::backends::PreconditionerType::Diagonal;
  if (is_fsils_gmres_family &&
      hasUnfittedLevelSetFreeSurface(*eq) &&
      has_diagonal_like_scaling) {
    opts.preconditioner = svmp::FE::backends::PreconditionerType::RowColumnScaling;
    opts.fsils_use_rcs = true;
  }
  if (is_fsils_gmres_family && hasUnfittedLevelSetFreeSurface(*eq)) {
    opts.fsils_residual_check_policy =
        svmp::FE::backends::FsilsResidualCheckPolicy::Always;
  }
  if (backend_kind == svmp::FE::backends::BackendKind::FSILS &&
      is_oop_ustruct &&
      opts.method != svmp::FE::backends::SolverMethod::Direct &&
      opts.method != svmp::FE::backends::SolverMethod::BlockSchur &&
      has_diagonal_like_scaling) {
    opts.preconditioner = svmp::FE::backends::PreconditionerType::RowColumnScaling;
    opts.fsils_use_rcs = true;
  }

  // FSILS GMRES legacy semantics:
  // - <Max_iterations> is the outer restart count (RI.mItr),
  // - <Krylov_space_dimension> is the restart length (RI.sD, default 50).
  //
  // The FE linear-solver contract uses `max_iter` as a total Krylov-step budget, so convert:
  //   max_iter_total = mItr * (sD + 1)
  // and ensure krylov_dim is populated even if the XML omitted it (to match legacy defaults).
  if (backend_kind == svmp::FE::backends::BackendKind::FSILS &&
      (opts.method == svmp::FE::backends::SolverMethod::GMRES ||
       opts.method == svmp::FE::backends::SolverMethod::PGMRES ||
       opts.method == svmp::FE::backends::SolverMethod::FGMRES) &&
      eq->linear_solver.max_iterations.defined()) {
    // FSILS GMRES default: sD = 250 (see fsils_ls_create in ls.cpp).
    // The old hardcoded default of 50 was too small, causing restarted GMRES
    // to stagnate on ill-conditioned systems (e.g. 2nd Newton iteration of
    // Navier-Stokes with diagonal preconditioning).
    const int legacy_restart_len = eq->linear_solver.krylov_space_dimension.defined()
                                      ? eq->linear_solver.krylov_space_dimension.value()
                                      : 250;
    const int restart_len = std::max(0, legacy_restart_len);
    opts.krylov_dim = restart_len;

    using i64 = long long;
    const i64 outer = static_cast<i64>(eq->linear_solver.max_iterations.value());
    const i64 per_restart = static_cast<i64>(restart_len) + 1LL;
    const i64 total = outer * per_restart;
    if (total > static_cast<i64>(std::numeric_limits<int>::max())) {
      opts.max_iter = std::numeric_limits<int>::max();
    } else if (total > 0) {
      opts.max_iter = static_cast<int>(total);
    }
  }

  // Opt-in Krylov right preconditioner (aggregation multigrid).
  opts.right_preconditioner = toRightPreconditioner(eq->linear_solver.right_preconditioner.value());

  // FSILS BlockSchur sub-solver knobs: pass GM/CG sub-solver controls
  // through.  The Schur preconditioner is the algebraic S-hat and the
  // momentum inverse the ILU of K.
  if (backend_kind == svmp::FE::backends::BackendKind::FSILS &&
      opts.method == svmp::FE::backends::SolverMethod::BlockSchur) {
    opts.fsils_blockschur_gm_max_iter = eq->linear_solver.ns_gm_max_iterations.value();
    opts.fsils_blockschur_cg_max_iter = eq->linear_solver.ns_cg_max_iterations.value();
    opts.fsils_blockschur_gm_rel_tol = static_cast<svmp::FE::Real>(eq->linear_solver.ns_gm_tolerance.value());
    opts.fsils_blockschur_cg_rel_tol = static_cast<svmp::FE::Real>(eq->linear_solver.ns_cg_tolerance.value());
    opts.fsils_blockschur_schur_preconditioner =
        svmp::FE::backends::FsilsBlockSchurSchurPreconditioner::AlgebraicSchur;
    opts.fsils_blockschur_primary_approximation =
        svmp::FE::backends::FsilsBlockSchurPrimaryApproximation::ILUK;

    const char* schur_pc_env = svmp::FE::environment::value("SVMP_FSILS_BLOCKSCHUR_SCHUR_PC");
    if (schur_pc_env && schur_pc_env[0]) {
      opts.fsils_blockschur_schur_preconditioner = toFsilsBlockSchurPreconditioner(schur_pc_env);
    }
    const char* momentum_hat_env = svmp::FE::environment::value("SVMP_FSILS_BLOCKSCHUR_PRIMARY_HAT");
    if (!momentum_hat_env || !momentum_hat_env[0]) {
      momentum_hat_env = application::core::applicationEnvironmentRegistry().value(
          application::core::legacyPrimaryApproximationControl);
    }
    if (momentum_hat_env && momentum_hat_env[0]) {
      opts.fsils_blockschur_primary_approximation =
          toFsilsBlockSchurPrimaryApproximation(momentum_hat_env);
    }
  }

  return opts;
}

std::shared_ptr<const svmp::FE::backends::DofPermutation> build_fsils_dof_permutation(const svmp::FE::systems::FESystem& system,
                                                                                      int dof_per_node,
                                                                                      const svmp::FE::dofs::DofDistributionOptions& dof_options)
{
  using svmp::FE::GlobalIndex;
  using svmp::FE::backends::DofPermutation;
  (void)dof_options;

  if (dof_per_node <= 0) {
    return {};
  }

  const GlobalIndex total_dofs = system.dofHandler().getNumDofs();
  if (total_dofs <= 0) {
    return {};
  }

  // Derive node-block permutation from the field map (requires equal-order fields).
  const auto& fmap = system.fieldMap();
  const auto n_fields = fmap.numFields();
  if (n_fields == 0) {
    return {};
  }

  GlobalIndex n_nodes = -1;
  int expected_dof_per_node = 0;
  for (std::size_t f = 0; f < n_fields; ++f) {
    const auto& field = fmap.getField(f);
    expected_dof_per_node += field.n_components;
    if (field.n_components <= 0) {
      throw std::runtime_error("[svMultiPhysics::Application] FSILS backend requires component-wise fields.");
    }
    if (field.n_dofs % field.n_components != 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] FSILS backend requires field DOF counts divisible by the number of components.");
    }
    const GlobalIndex n_per_component = field.n_dofs / field.n_components;
    if (n_nodes < 0) {
      n_nodes = n_per_component;
    } else if (n_nodes != n_per_component) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] FSILS backend requires all fields to have the same number of DOFs per "
          "component (e.g., equal-order nodal spaces).");
    }
  }

  if (expected_dof_per_node != dof_per_node) {
    throw std::runtime_error("[svMultiPhysics::Application] FSILS backend dof_per_node mismatch.");
  }
  if (n_nodes <= 0) {
    return {};
  }
  if (total_dofs != static_cast<GlobalIndex>(dof_per_node) * n_nodes) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] FSILS backend requires total DOFs == dof_per_node * n_nodes; check field spaces.");
  }

  // In MPI runs the application does not have globally complete node ownership/coordinate information,
  // so any owner/spatial-based global permutation would be rank-dependent and incorrect. Use the
  // canonical node ordering (node_id == local_dof index) for a deterministic, globally consistent
  // node-block permutation.
  std::vector<GlobalIndex> node_to_backend(static_cast<std::size_t>(n_nodes), svmp::FE::INVALID_GLOBAL_INDEX);
  for (GlobalIndex node = 0; node < n_nodes; ++node) {
    node_to_backend[static_cast<std::size_t>(node)] = node;
  }

  auto perm = std::make_shared<DofPermutation>();
  perm->dof_per_node = dof_per_node;
  perm->forward.assign(static_cast<std::size_t>(total_dofs), svmp::FE::INVALID_GLOBAL_INDEX);
  perm->inverse.assign(static_cast<std::size_t>(total_dofs), svmp::FE::INVALID_GLOBAL_INDEX);

  for (GlobalIndex node = 0; node < n_nodes; ++node) {
    const GlobalIndex backend_node = node_to_backend[static_cast<std::size_t>(node)];
    if (backend_node < 0) {
      throw std::runtime_error("[svMultiPhysics::Application] FSILS permutation: missing backend node id.");
    }
    int comp_offset = 0;
    for (std::size_t f = 0; f < n_fields; ++f) {
      const auto& field = fmap.getField(f);
      for (svmp::FE::LocalIndex c = 0; c < field.n_components; ++c) {
        const GlobalIndex fe_dof = fmap.componentToGlobal(f, c, node);
        const GlobalIndex fs_dof =
            backend_node * static_cast<GlobalIndex>(dof_per_node) + static_cast<GlobalIndex>(comp_offset);
        perm->forward[static_cast<std::size_t>(fe_dof)] = fs_dof;
        perm->inverse[static_cast<std::size_t>(fs_dof)] = fe_dof;
        ++comp_offset;
      }
    }
  }

  for (std::size_t i = 0; i < perm->forward.size(); ++i) {
    if (perm->forward[i] == svmp::FE::INVALID_GLOBAL_INDEX) {
      throw std::runtime_error("[svMultiPhysics::Application] FSILS backend DOF permutation is incomplete.");
    }
  }
  for (std::size_t i = 0; i < perm->inverse.size(); ++i) {
    if (perm->inverse[i] == svmp::FE::INVALID_GLOBAL_INDEX) {
      throw std::runtime_error("[svMultiPhysics::Application] FSILS backend DOF permutation is incomplete.");
    }
  }

  return perm;
}

// Assembly threads per rank: <Assembly_threads> in GeneralSimulationParameters.
// Values below one are ignored.
int requestedAssemblyThreads(const Parameters& params, std::string& source)
{
  int threads = 1;
  source = "default";
  const auto& deck = params.general_simulation_parameters.assembly_threads;
  if (deck.defined() && deck.value() >= 1) {
    threads = deck.value();
    source = "Assembly_threads";
  }
  return threads;
}

/// What the module inputs need from the other equations of the input: the
/// static-capillary initialization of a level-set equation needs the
/// conservative-balance diagnostic operators of the flow module, because its
/// startup certificate reads them.  The switch is a key of the equation
/// element, as the installation resolved it (levelSetEquationSchema()).
svmp::Physics::DerivedModuleRequests derivedModuleRequests(
    const std::vector<application::core::ResolvedLevelSetEquationHandle>&
        resolved_level_set_equations_by_input_index)
{
  svmp::Physics::DerivedModuleRequests requests{};
  for (const auto& equation : resolved_level_set_equations_by_input_index) {
    if (equation &&
        equation->equation_keys.static_capillary_equilibrium_enabled) {
      requests.conservative_balance_diagnostics = true;
    }
  }
  return requests;
}

} // namespace

namespace application {
namespace core {

SimulationComponents::SimulationComponents() = default;

SimulationComponents::SimulationComponents(SimulationComponents&&) noexcept = default;

SimulationComponents& SimulationComponents::operator=(SimulationComponents&&) noexcept = default;

SimulationComponents::~SimulationComponents() = default;

namespace {

// The unknown order of the two-fluid solver contract (the module's
// kTwoFluidUnknownFieldOrder: the level set, the phase indicator, the two
// velocities and the two pressures), with the declarations naming those
// fields.
bool twoFluidMaterialInterfaceFieldContractHolds(
    const svmp::FE::systems::FESystem& system)
{
  namespace ns = svmp::Physics::formulations::navier_stokes;
  const auto& material =
      system.materialInterfaceTransportVelocityDeclarations();
  const auto diagnostics =
      svmp::FE::level_set::twoSidedStageHistory(system).declarations();
  using Slot = ns::TwoFluidStageSlot;
  using Field = ns::TwoFluidUnknownField;
  if (material.size() != 1u || diagnostics.size() != 1u ||
      diagnostics.front().fields.size() != Slot::count) {
    return false;
  }

  const auto& velocity = material.front();
  const auto& diagnostic = diagnostics.front();
  if (velocity.dimension != 2 && velocity.dimension != 3) {
    return false;
  }
  const auto slot_field = [&](std::size_t slot) {
    return diagnostic.fields[slot].requirement.field;
  };
  if (velocity.interface_marker != diagnostic.interface.interface_marker ||
      velocity.level_set_field != Field::level_set ||
      diagnostic.interface.level_set_field != Field::level_set ||
      velocity.negative_velocity_field != Field::negative_velocity ||
      velocity.positive_velocity_field != Field::positive_velocity ||
      slot_field(Slot::negative_velocity) != Field::negative_velocity ||
      slot_field(Slot::positive_velocity) != Field::positive_velocity ||
      slot_field(Slot::negative_pressure) != Field::negative_pressure ||
      slot_field(Slot::positive_pressure) != Field::positive_pressure ||
      velocity.geometry_domain_id != diagnostic.interface.domain_id ||
      velocity.level_set_isovalue != diagnostic.interface.isovalue) {
    return false;
  }
  return svmp::FE::systems::unknownFieldOrderHolds(
      system, ns::kTwoFluidUnknownFieldOrder, velocity.dimension);
}

} // namespace

svmp::FE::backends::SolverOptions detail::translateSolverOptions(
    const Parameters& params,
    svmp::FE::backends::BackendKind backend_kind)
{
  return ::translateSolverOptions(params, backend_kind);
}

void detail::requireTwoFluidMaterialInterfaceSolverLayout(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::backends::BackendKind backend_kind,
    svmp::FE::backends::SolverMethod solver_method,
    const svmp::FE::backends::BlockLayout& layout)
{
  const auto material_count =
      system.materialInterfaceTransportVelocityDeclarations().size();
  const auto diagnostic_count =
      svmp::FE::level_set::twoSidedStageHistory(system).declarations().size();
  if (material_count == 0u && diagnostic_count == 0u) {
    return;
  }
  if (material_count != 1u || diagnostic_count != 1u) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] two_fluid_material_interface_solver_declaration_pair_required");
  }
  requireTwoFluidMaterialInterfaceSolverEnvelope(
      backend_kind, solver_method);

  if (!twoFluidMaterialInterfaceFieldContractHolds(system)) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] two_fluid_material_interface_solver_layout_contract_mismatch");
  }
  const int dimension =
      system.materialInterfaceTransportVelocityDeclarations().front().dimension;
  namespace ns = svmp::Physics::formulations::navier_stokes;
  using svmp::FE::systems::SolverRole;
  using svmp::FE::systems::unknownFieldOrderComponents;
  if (!layout.isSaddlePartition(
          unknownFieldOrderComponents(ns::kTwoFluidUnknownFieldOrder,
                                      SolverRole::Primary, dimension),
          unknownFieldOrderComponents(ns::kTwoFluidUnknownFieldOrder,
                                      SolverRole::Constraint, dimension))) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] two_fluid_material_interface_solver_layout_contract_mismatch");
  }
}

void detail::preflightAndPreRegisterPhysicsModuleDependencies(
    const Parameters& params,
    SimulationComponents& components)
{
  if (!components.fe_system) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Physics dependency preflight requires an FE system.");
  }
  preflightNavierStokesFittedSurfaceContactCapabilities(
      params, components.meshes);
  preflightAndPreRegisterMaterialInterfaceDependencies(
      params, components);
  preRegisterFutureWetExtensionVelocity(
      params,
      components.meshes,
      components.resolved_level_set_equations_by_input_index,
      *components.fe_system);
}

SimulationBuilder::SimulationBuilder(const Parameters& params)
  : params_(params)
{
}

SimulationComponents SimulationBuilder::build()
{
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: loadMeshes()" << std::endl;
  loadMeshes();

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: createFESystem()" << std::endl;
  createFESystem();
  components_.fe_system->attachment<svmp::FE::level_set::LevelSetRecordLabels>() =
      svmp::Physics::formulations::navier_stokes::free_surface::levelSetRecordLabels;

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: createPhysicsModules()" << std::endl;
  createPhysicsModules();

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: setupSystem()" << std::endl;
  setupSystem();

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: createSolvers()" << std::endl;
  auto solvers = createSimulationSolvers(params_, *components_.fe_system, true);
  components_.backend = std::move(solvers.backend);
  components_.linear_solver = std::move(solvers.linear_solver);

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: allocateHistory()" << std::endl;
  allocateHistory();

  return std::move(components_);
}

void SimulationBuilder::loadMeshes()
{
  components_.mesh_collection.clear();
  components_.meshes.clear();
  components_.primary_mesh.reset();
  components_.primary_mesh_name.clear();

  const auto declared =
      static_cast<int>(std::count_if(params_.mesh_parameters.begin(), params_.mesh_parameters.end(),
                                     [](const auto* p) { return p != nullptr; }));
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: meshes declared=" << declared << std::endl;

  // Distributed small-cut aggregation slaves a DOF to the vertices of a root
  // cell a few cells away. Every rank that condenses the slave (in its owned
  // cells or their face neighbors) must carry those masters, otherwise a less
  // preferred root is used and the discretization depends on the partition;
  // every rank owning a row that couples to the slave must carry them too,
  // otherwise its Jacobian rows lose the condensed master columns. Ghost
  // layers are face-adjacent: on triangles the cells touching an owned vertex
  // reach three layers out, and a root may lie up to the root-path guard (8
  // cells) beyond the cut cells around the slave, so a 2D deck that leaves
  // <Ghost_layers> unset requests 3 + 8 + 1 = 12 layers (the last for the
  // face neighbours of owned cells, which also condense the slave).  Eight
  // layers (roots at most two cells beyond the cut band) failed on the
  // capillary rise at level 40 on 8 ranks: a slave next to the wall had roots
  // only 5 and 8 cells along a wall film, and an assembling rank saw neither
  // (incomplete_distributed_aggregation_halo).  A tetrahedral
  // vertex star spans about five face layers, so 3D decks request 5 + 5 + 2 =
  // 12: with 8 layers the 3D static sphere (R/h = 8) dropped up to 952
  // constraint-fill columns per rebuild on 16 ranks, lost condensed master
  // columns in up to 36 rows and took partition-dependent roots; with 12 none
  // of these occurred at 16 ranks, in about the same time.
  constexpr int kAggregationGhostLayers2D = 12;
  constexpr int kAggregationGhostLayers3D = 12;
  const int kAggregationGhostLayers =
      params_.general_simulation_parameters.number_of_spatial_dimensions.value() >= 3
          ? kAggregationGhostLayers3D
          : kAggregationGhostLayers2D;
  int minimum_ghost_layers = 0;
  std::vector<application::core::ActiveCutVolumeRequest> cut_volume_requests;
  if (svmp::MeshComm::world().size() > 1) {
    cut_volume_requests = application::core::activeCutVolumeRequests(params_);
    for (const auto& request : cut_volume_requests) {
      if (request.origin ==
              application::core::ActiveCutVolumeRequestOrigin::InterfaceBoundary &&
          request.volume_retention ==
              application::core::ActiveCutVolumeRetention::ActiveAndInactive) {
        minimum_ghost_layers = kAggregationGhostLayers;
        break;
      }
    }
  }

  // Startup partition weighting (<Partition_weighting>, MeshParameters in
  // Parameters.h): by default a multi-rank run with an unfitted level-set
  // free surface weights the partition by the sign of the initial level set.
  // Only full active and cut cells carry the cut-volume (flow) terms, so a
  // cell-count partition leaves the ranks that own the liquid with most of
  // that work; ParMETIS then balances the cell count and the cut-volume
  // work.  'none' keeps the cell-count partition.
  const auto unfitted_free_surface =
      application::translators::MeshTranslator::unfittedFreeSurfaceLevelSet(cut_volume_requests);
  const auto partition_weights_for =
      [&](const MeshParameters& mesh_params) -> application::translators::MeshPartitionWeights {
    return application::translators::MeshTranslator::startupPartitionWeights(
        mesh_params, unfitted_free_surface, svmp::MeshComm::world().size());
  };

  for (const auto* mesh_params : params_.mesh_parameters) {
    if (!mesh_params) {
      continue;
    }

    const auto mesh_name = mesh_params->name.value();
    if (mesh_name.empty()) {
      throw std::runtime_error("[svMultiPhysics::Application] <Add_mesh> is missing required name attribute.");
    }

    if (components_.meshes.count(mesh_name) != 0) {
      throw std::runtime_error("[svMultiPhysics::Application] Duplicate <Add_mesh name=\"" + mesh_name +
                               "\"> detected.");
    }

    const auto mesh_path = mesh_params->mesh_file_path.value();
    oopCout() << "[svMultiPhysics::Application]   Loading mesh '" << mesh_name << "' path='" << mesh_path << "'"
              << " faces=" << static_cast<int>(mesh_params->face_parameters.size());
    if (mesh_params->domain_id.defined()) {
      oopCout() << " domain_id=" << mesh_params->domain_id.value();
    }
    oopCout() << std::endl;

    auto mesh = application::translators::MeshTranslator::loadMesh(
        *mesh_params, minimum_ghost_layers, partition_weights_for(*mesh_params));
    auto participant = MeshParticipant::fromLoadedMesh(*mesh_params, mesh);
    components_.mesh_collection.addParticipant(std::move(participant));
    components_.meshes.emplace(mesh_name, mesh);

    if (mesh) {
      oopCout() << "[svMultiPhysics::Application]   Mesh '" << mesh_name << "': dim=" << mesh->dim()
                << " local_vertices=" << mesh->n_vertices() << " local_cells=" << mesh->n_cells()
                << " local_faces=" << mesh->n_faces() << std::endl;
    }

    if (!components_.primary_mesh) {
      components_.primary_mesh = mesh;
      components_.primary_mesh_name = mesh_name;
    }
  }

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: meshes loaded="
            << static_cast<int>(components_.meshes.size()) << " primary='" << components_.primary_mesh_name << "'"
            << std::endl;
}

void SimulationBuilder::createFESystem()
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  throw std::runtime_error(
      "[svMultiPhysics::Application] The new OOP solver path requires FE_WITH_MESH (SVMP_FE_WITH_MESH=1). "
      "Rebuild with FE_WITH_MESH enabled or set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
#else
  if (!components_.primary_mesh) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] No mesh was loaded; cannot create FE system for the new solver. "
        "Check your <Add_mesh> section or set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
  }

  const auto& loaded_participants = components_.mesh_collection.participants();
  if (loaded_participants.size() <= 1u) {
    svmp::FE::systems::MeshParticipantInfo participant_info{};
    participant_info.name = components_.primary_mesh_name.empty() ? "mesh" : components_.primary_mesh_name;
    if (!loaded_participants.empty()) {
      participant_info.name = loaded_participants.front().name;
      participant_info.domain_id = loaded_participants.front().domain_id;
    }

    // The reference configuration until a formulation declares a moving
    // domain (movingDomain(), Navier-Stokes with ALE), which makes the current
    // configuration the assembly frame; createPhysicsModules() logs the frame.
    components_.fe_system = std::make_unique<svmp::FE::systems::FESystem>(
        components_.primary_mesh,
        std::move(participant_info),
        svmp::Configuration::Reference);
    return;
  }

  std::vector<svmp::FE::assembly::CompositeMeshParticipant> composite_participants;
  composite_participants.reserve(loaded_participants.size());
  for (const auto& participant : loaded_participants) {
    if (!participant.mesh) {
      throw std::runtime_error("[svMultiPhysics::Application] Mesh participant '" + participant.name +
                               "' has no loaded mesh.");
    }
    composite_participants.push_back(svmp::FE::assembly::CompositeMeshParticipant{
        .name = participant.name,
        .mesh = participant.mesh.get(),
        .domain_id = participant.domain_id});
  }

  auto composite_access = std::make_shared<svmp::FE::assembly::CompositeMeshAccess>(
      std::move(composite_participants));
  components_.fe_system = std::make_unique<svmp::FE::systems::FESystem>(std::move(composite_access));
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: created FE system from "
            << static_cast<int>(loaded_participants.size()) << " mesh participants" << std::endl;
#endif
}

void SimulationBuilder::createPhysicsModules()
{
  if (!components_.fe_system) {
    throw std::runtime_error("[svMultiPhysics::Application] createPhysicsModules() called before createFESystem().");
  }

  const auto declared =
      static_cast<int>(std::count_if(params_.equation_parameters.begin(), params_.equation_parameters.end(),
                                     [](const auto* p) { return p != nullptr; }));
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: equations declared=" << declared << std::endl;

  detail::preflightAndPreRegisterPhysicsModuleDependencies(
      params_, components_);
  const auto derived_requests = derivedModuleRequests(
      components_.resolved_level_set_equations_by_input_index);

  components_.physics_modules.clear();
  for (std::size_t equation_index = 0u;
       equation_index < params_.equation_parameters.size();
       ++equation_index) {
    const auto* eq_params = params_.equation_parameters[equation_index];
    if (!eq_params) {
      continue;
    }

    oopCout() << "[svMultiPhysics::Application]   Translating equation type='" << eq_params->type.value() << "'"
              << " domains=" << static_cast<int>(eq_params->domains.size())
              << " bcs=" << static_cast<int>(eq_params->boundary_conditions.size()) << std::endl;

    const auto equation_cut_restrictions =
        equationCellDomainRestrictions(*components_.fe_system, *eq_params);
    std::vector<svmp::FE::systems::FESystem::FormCellDomainRestriction>
        cell_restrictions;
    cell_restrictions.reserve(equation_cut_restrictions.size());
    for (const auto& cut_restriction : equation_cut_restrictions) {
      cell_restrictions.push_back(cut_restriction.restriction);
    }
    if (!cell_restrictions.empty()) {
      oopCout() << "[svMultiPhysics::Application]   Applying equation-level cut-domain cell restriction count="
                << static_cast<int>(cell_restrictions.size()) << std::endl;
    }
    auto cell_restriction_scope =
        components_.fe_system->scopedFormInstallCellDomainRestrictions(
            std::move(cell_restrictions));
    std::unique_ptr<svmp::Physics::PhysicsModule> module;
    const auto& resolved_level_set =
        components_
            .resolved_level_set_equations_by_input_index[equation_index];
    if (resolved_level_set && eq_params->type.defined() &&
        application::translators::level_set::isEquationType(
            eq_params->type.value())) {
      module = application::translators::level_set::createModule(
          *resolved_level_set, *components_.fe_system);
    } else {
      module = application::translators::EquationTranslator::createModule(
          *eq_params, *components_.fe_system, components_.meshes,
          derived_requests);
    }
    cell_restriction_scope.restore();
    for (const auto& cut_restriction : equation_cut_restrictions) {
      application::core::validateEquationLevelCutVolumeConsumer(
          *components_.fe_system,
          cut_restriction.request,
          cut_restriction.restriction.interface_marker);
    }
    components_.physics_modules.push_back(std::move(module));
  }

  if (components_.physics_modules.empty()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] No equations were provided via <Add_equation>; the new solver requires at least "
        "one equation. Set <Use_new_OOP_solver>false</Use_new_OOP_solver> to use the legacy solver.");
  }

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
  // The formulations chose the assembly frame while they registered.
  if (components_.fe_system->hasSingleNativeMesh()) {
    const char* frame = "reference";
    if (components_.fe_system->coordinateConfiguration() == svmp::Configuration::Current) {
      frame = svmp::FE::systems::findMovingDomain(*components_.fe_system) != nullptr
                  ? "current (coupled mesh-displacement ALE)"
                  : "current";
    }
    oopCout() << "[svMultiPhysics::Application] SimulationBuilder: created FE system from primary mesh '"
              << components_.primary_mesh_name << "' assembly_frame=" << frame << std::endl;
  }
#endif
}

void SimulationBuilder::setupSystem()
{
  if (!components_.fe_system) {
    throw std::runtime_error("[svMultiPhysics::Application] setupSystem() called before createFESystem().");
  }

  // All module registrations must occur before setup finalizes dof maps/sparsity/etc.
  svmp::FE::systems::SetupOptions setup_opts{};
  {
    const auto comm = svmp::MeshComm::world();
    setup_opts.dof_options.my_rank = comm.rank();
    setup_opts.dof_options.world_size = comm.size();
#if FE_HAS_MPI
    setup_opts.dof_options.mpi_comm = comm.native();
#endif
  }

  // FSILS is a point-block backend: its sparse graph is node-blocked, with
  // field components carried inside each block.  Default to Morton node
  // ordering for locality; keep SVMP_FSILS_LOCALITY_ORDERING and
  // SVMP_DOF_NUMBERING as explicit overrides for benchmarking/debugging.
  const bool fsils_backend = selectBackend(params_) == svmp::FE::backends::BackendKind::FSILS;
  if (fsils_backend) {
    if (applyFsilsLocalityOrderingEnv(setup_opts.dof_options)) {
      oopCout() << "[svMultiPhysics::Application] SVMP_FSILS_LOCALITY_ORDERING="
                << svmp::FE::environment::value("SVMP_FSILS_LOCALITY_ORDERING")
                << " -> FSILS locality numbering override applied" << std::endl;
    } else if (!svmp::FE::environment::isSet("SVMP_DOF_NUMBERING")) {
      setup_opts.dof_options.numbering = svmp::FE::dofs::DofNumberingStrategy::Morton;
      oopCout() << "[svMultiPhysics::Application] FSILS backend: defaulting locality numbering to Morton"
                << std::endl;
    }
  }
  if (fsils_backend && components_.fe_system->hasGlobalFields()) {
    // FSILS needs one block of DOFs per node: global multipliers take the
    // bordered lowering (D54), out of the matrix, solved by Newton's
    // bordered correction.
    setup_opts.multiplier_lowering = svmp::FE::systems::MultiplierLowering::Bordered;
    oopCout() << "[svMultiPhysics::Application] FSILS backend: global multipliers take the bordered lowering"
              << std::endl;
  }
  if (fsils_backend) {
    setup_opts.use_backend_row_ownership_for_assembly = true;
    // FSILS matrices hold constraint-fill columns beyond the ghost layers as
    // operator-only ghost nodes.  SVMP_FSILS_REJECT_FILL_BEYOND_HALO=1 restores
    // the rejection (off_rank_constraint_fill_outside_halo) for comparison.
    {
      const char* env = svmp::FE::environment::value("SVMP_FSILS_REJECT_FILL_BEYOND_HALO");
      const bool reject = env != nullptr && env[0] != '\0' && std::string(env) != "0";
      setup_opts.backend_accepts_columns_beyond_ghost_rows = !reject;
    }
    if (setup_opts.dof_options.world_size > 1) {
      setup_opts.retain_serial_sparsity = false;
      oopCout() << "[svMultiPhysics::Application] FSILS backend: retaining distributed sparsity only in MPI"
                << std::endl;
    }
  }

  // Allow env var override for DOF numbering strategy
  if (const char* env = svmp::FE::environment::value("SVMP_DOF_NUMBERING"); env != nullptr) {
    const std::string val = lower_copy(std::string(env));
    using S = svmp::FE::dofs::DofNumberingStrategy;
    if (val == "rcm" || val == "cuthill-mckee") {
      setup_opts.dof_options.numbering = S::CuthillMcKee;
    } else if (val == "morton") {
      setup_opts.dof_options.numbering = S::Morton;
    } else if (val == "hilbert") {
      setup_opts.dof_options.numbering = S::Hilbert;
    } else if (val == "sequential") {
      setup_opts.dof_options.numbering = S::Sequential;
    } else if (val == "interleaved") {
      setup_opts.dof_options.numbering = S::Interleaved;
    } else if (val == "block") {
      setup_opts.dof_options.numbering = S::Block;
    }
    oopCout() << "[svMultiPhysics::Application] SVMP_DOF_NUMBERING=" << env
              << " -> numbering override applied" << std::endl;
  }

  // Opt-in threaded assembly (FE/Docs/ThreadedAssembly.md); results do not
  // depend on the thread count.
  {
    std::string source;
    setup_opts.assembly_options.num_threads = requestedAssemblyThreads(params_, source);
    if (setup_opts.assembly_options.num_threads > 1 || source != "default") {
      oopCout() << "[svMultiPhysics::Application] Assembly threads per rank="
                << setup_opts.assembly_options.num_threads << " (" << source << ")" << std::endl;
    }
  }

  components_.fe_system->setup(setup_opts);
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
  if (components_.fe_system->hasSingleNativeMesh()) {
    for (const auto& equation : components_.resolved_level_set_equations_by_input_index) {
      if (!equation || !equation->carried_material_interface) continue;
      const auto& seed = equation->options.level_set.field_name;
      if (!components_.primary_mesh->has_field(svmp::EntityKind::Vertex, seed))
        throw std::runtime_error("The carried free surface requires the initial mesh vertex field '" + seed + "'.");
    }
    const auto prescribed_values_from_mesh =
        components_.fe_system->syncPrescribedVertexFieldsFromMeshFields();
    if (prescribed_values_from_mesh > 0u) {
      oopCout() << "[svMultiPhysics::Application] SimulationBuilder: prescribed vertex field values synchronized from mesh="
                << prescribed_values_from_mesh << std::endl;
    }
  }
#endif
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: FE storage plan "
            << components_.fe_system->setupStoragePlan().summary() << std::endl;
  // Ordered kernel and constraint manifests at the debug log level
  // (FE_LOG_LEVEL=DEBUG): they show that a refactoring of a formulation leaves
  // the installed system unchanged.  Rank-local output of definition-time
  // data; no collective operation.
  if (oopDiagnosticsEnabled(svmp::FE::LogLevel::DEBUG)) {
    for (const auto& line : svmp::FE::systems::kernelManifestLines(*components_.fe_system)) {
      std::cout << "[svMultiPhysics::Application] manifest " << line << '\n';
    }
    for (const auto& line : components_.fe_system->constraintManifestLines(
             svmp::Physics::formulations::navier_stokes::free_surface::activeBoundarySubsetLabel)) {
      std::cout << "[svMultiPhysics::Application] manifest " << line << '\n';
    }
    std::cout << std::flush;
  }
  if (components_.primary_mesh) {
    const auto& base = components_.primary_mesh->base();
    oopCout() << "[svMultiPhysics::Application] SimulationBuilder: mesh storage materialized codim1="
              << codim1StorageName(base.codim1_storage_mode())
              << " faces=" << base.n_faces()
              << " edges=" << base.n_edges() << std::endl;
  }

  // Materialize deployed auxiliary models (RCR, resistance BCs, etc.) into
  // the AuxiliaryStateManager so their output buffers are allocated and
  // steppers are ready.  Must happen after setup() (mesh/DOF info needed)
  // and before the time loop uses auxiliary output values.
  components_.fe_system->finalizeAuxiliaryLayout();

  const auto n_dofs = components_.fe_system->dofHandler().getNumDofs();
  {
    const auto& part = components_.fe_system->dofHandler().getPartition();
    const bool owned_contiguous = part.locallyOwned().contiguousRange().has_value();
    oopCout() << "[svMultiPhysics::Application] SimulationBuilder: DOF partition global=" << part.globalSize()
              << " owned=" << part.localOwnedSize() << " ghost=" << part.ghostSize()
              << " relevant=" << part.localRelevantSize() << " owned_contiguous=" << (owned_contiguous ? "true" : "false")
              << std::endl;
  }
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: FE system setup complete; ndofs=" << n_dofs
            << " constraints=" << components_.fe_system->constraints().numConstraints() << std::endl;

  const auto& fmap = components_.fe_system->fieldMap();
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: fields=" << static_cast<int>(fmap.numFields())
            << std::endl;
  for (std::size_t i = 0; i < fmap.numFields(); ++i) {
    const auto& f = fmap.getField(i);
    oopCout() << "[svMultiPhysics::Application]   field[" << i << "] name='" << f.name
              << "' components=" << f.n_components << " dofs=" << f.n_dofs << " offset=" << f.dof_offset
              << std::endl;
  }
}

SimulationSolvers createSimulationSolvers(const Parameters& params, svmp::FE::systems::FESystem& system,
                                          bool report_setup)
{
  if (!system.isSetup()) {
    throw std::runtime_error("[svMultiPhysics::Application] createSolvers() requires setupSystem() to run first.");
  }

  SimulationSolvers solvers;
  const auto backend_kind = selectBackend(params);
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: backend="
            << svmp::FE::backends::backendKindToString(backend_kind) << std::endl;
  // Eigen holds the whole system on each rank but every rank assembles only
  // its own cells: on more than one rank the rows of the other ranks stay
  // empty.  Refuse it here rather than at the first factorization or
  // collective state capture.
  if (const int ranks = svmp::MeshComm::world().size();
      backend_kind == svmp::FE::backends::BackendKind::Eigen && ranks > 1) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] SimulationBuilder: Linear_algebra type=eigen is a serial backend and "
        "this run has " + std::to_string(ranks) +
        " ranks; run it on one rank or select fsils, petsc or trilinos.");
  }

  svmp::FE::backends::BackendFactory::CreateOptions create_options{};
  const auto permutation = system.dofPermutation();
  const bool per_dof_layout = system.mixesCellLocalFields();
  if (permutation && permutation->dof_per_node > 0 &&
      (backend_kind == svmp::FE::backends::BackendKind::FSILS || per_dof_layout)) {
    create_options.dof_per_node = permutation->dof_per_node;
    if (backend_kind == svmp::FE::backends::BackendKind::FSILS)
      create_options.dof_permutation = permutation;
  } else if (per_dof_layout) {
    // Cell-local and non-cell-local fields share no backend node block.
    create_options.dof_per_node = 1;
  } else {
    const auto& fields = system.fieldMap();
    int components = 0;
    for (std::size_t i = 0; i < fields.numFields(); ++i)
      components += fields.getField(i).n_components;
    create_options.dof_per_node = std::max(1, components);
  }

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: dof_per_node=" << create_options.dof_per_node
            << std::endl;

#if FE_HAS_MPI
  {
    const auto comm = svmp::MeshComm::world();
    create_options.mpi_comm = comm.native();
  }
#endif

  if (backend_kind == svmp::FE::backends::BackendKind::FSILS && system.hasGlobalFields() &&
      !system.hasBorderedGlobalFields()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] SimulationBuilder: a global field (a multiplier) has no mesh node, "
        "and FSILS needs one block of DOFs per node, so its multipliers take the bordered lowering; the "
        "system was set up with the " +
        std::string(svmp::FE::systems::multiplierLoweringName(system.multiplierLowering())) +
        " lowering.");
  }
  if (backend_kind == svmp::FE::backends::BackendKind::FSILS &&
      (create_options.dof_per_node > 1 || per_dof_layout)) {
    oopCout() << "[svMultiPhysics::Application] SimulationBuilder: configuring FSILS DOF permutation." << std::endl;
    svmp::FE::dofs::DofDistributionOptions dof_options{};
    {
      const auto comm = svmp::MeshComm::world();
      dof_options.my_rank = comm.rank();
      dof_options.world_size = comm.size();
#if FE_HAS_MPI
      dof_options.mpi_comm = comm.native();
#endif
    }

    // Prefer the permutation built by the FE system setup (MPI-safe and consistent with any
    // node-interleaved distributed sparsity / backend indexing).
    create_options.dof_permutation = system.dofPermutation();
    if (!create_options.dof_permutation || create_options.dof_permutation->empty()) {
      if (dof_options.world_size > 1) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] FSILS requires a node-interleaved DOF permutation in MPI runs, but the FE "
            "system did not provide one. This typically indicates distributed sparsity/permutation setup failed.");
      }
      // One row per DOF in serial needs no permutation.
      if (!per_dof_layout) {
        create_options.dof_permutation =
            build_fsils_dof_permutation(system, create_options.dof_per_node, dof_options);
      }
    }

    oopCout() << "[svMultiPhysics::Application] SimulationBuilder: FSILS DOF permutation="
              << (create_options.dof_permutation ? "enabled" : "disabled") << std::endl;
  }

  solvers.backend = svmp::FE::backends::BackendFactory::create(backend_kind, create_options);
  if (!solvers.backend) {
    throw std::runtime_error("[svMultiPhysics::Application] Failed to create FE backend factory.");
  }

  auto solver_options = translateSolverOptions(params, backend_kind);

  // A trace multiplier without a stabilization term has a zero diagonal on its
  // active rows (D54 T1), which FSILS's diagonal and row-column scaling and its
  // iterative solvers cannot handle; its gathered direct solve pivots.
  if (backend_kind == svmp::FE::backends::BackendKind::FSILS &&
      solver_options.method != svmp::FE::backends::SolverMethod::Direct) {
    const auto unstabilized = system.unstabilizedTraceMultiplierFields();
    if (!unstabilized.empty()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] SimulationBuilder: the trace multiplier '" +
          system.fieldRecord(unstabilized.front()).name +
          "' has no stabilization term, so its rows have a zero diagonal, which the iterative FSILS solvers "
          "cannot handle; use the FSILS direct solve, add a stabilization term (for example "
          "bc::Multiplier{.field = lambda, .stabilization = beta} with beta > 0), or a backend with a direct or "
          "saddle-point solve (Eigen, PETSc).");
    }
  }

  // The block layout follows the solver roles the fields state: FSILS
  // BlockSchur solves a two-way split of the primary and the constraint
  // fields, and its saddle-point solves, and FSILS's coupled-boundary GMRES
  // solves of two fields, name the momentum and constraint blocks.
  if (system.fieldMap().numFields() > 0) {
    const bool fsils = backend_kind == svmp::FE::backends::BackendKind::FSILS;
    const bool block_schur =
        solver_options.method == svmp::FE::backends::SolverMethod::BlockSchur;
    auto layout = svmp::FE::systems::deriveBlockLayout(
        system,
        svmp::FE::systems::BlockLayoutRequest{
            .split_by_role = fsils && block_schur,
            .name_saddle_pair =
                block_schur ||
                (fsils && system.fieldMap().numFields() == 2u)});
    detail::requireTwoFluidMaterialInterfaceSolverLayout(
        system,
        backend_kind,
        solver_options.method,
        layout);
    solver_options.block_layout = std::move(layout);
  }

  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: linear solver method="
            << svmp::FE::backends::solverMethodToString(solver_options.method)
            << " preconditioner=" << svmp::FE::backends::preconditionerToString(solver_options.preconditioner)
            << " rel_tol=" << solver_options.rel_tol << " abs_tol=" << solver_options.abs_tol
            << " max_iter=" << solver_options.max_iter;
  if (solver_options.right_preconditioner == svmp::FE::backends::RightPreconditionerType::Amg) {
    oopCout() << " right_preconditioner="
              << svmp::FE::backends::rightPreconditionerToString(solver_options.right_preconditioner)
              << " amg_smoother_degree=" << solver_options.amg_smoother_degree
              << " amg_coarse_nodes=" << solver_options.amg_coarse_nodes
              << " amg_max_levels=" << solver_options.amg_max_levels
              << " amg_prolongator=" << (solver_options.amg_smooth_prolongator ? "smoothed" : "plain")
              << " amg_lambda_iterations=" << solver_options.amg_lambda_iterations
              << " amg_strength_threshold=" << solver_options.amg_strength_threshold;
  }
  if (solver_options.block_layout) {
    oopCout() << " block_layout=[";
    for (std::size_t i = 0; i < solver_options.block_layout->blocks.size(); ++i) {
      if (i > 0) oopCout() << ", ";
      const auto& blk = solver_options.block_layout->blocks[i];
      oopCout() << blk.name << "(" << blk.start_component << ":" << blk.n_components << ")";
    }
    oopCout() << "]";
    if (solver_options.block_layout->hasSaddlePoint()) {
      oopCout() << " saddle_point=(" << *solver_options.block_layout->primary_block
                << "," << *solver_options.block_layout->constraint_block << ")";
    }
  }
  oopCout() << std::endl;

  system.setAnalysisSolverOptions(solver_options);
  const char* analysis_log = svmp::FE::environment::value("SVMP_FE_ANALYSIS_LOG");
  const auto analysis_log_mode = analysis_log ? lower_copy(analysis_log) : std::string{};
  const bool mpi_setup_analysis_requested = !analysis_log_mode.empty();
  const bool parallel_run = svmp::MeshComm::world().is_parallel();
  if (report_setup && (!parallel_run || mpi_setup_analysis_requested)) {
    if (parallel_run && mpi_setup_analysis_requested) {
      oopCout() << "[svMultiPhysics::Application] SVMP_FE_ANALYSIS_LOG requested during MPI setup; "
                << "running setup analysis before FSILS priming." << std::endl;
    }
    const auto& report = system.analysisReport();
    if (analysis_log_mode == "full") {
      report.print(oopCout());
    } else {
      report.printApplicationLog(oopCout());
      if (analysis_log_mode == "trace") {
        report.printTraceLog(oopCout(), system.latestAnalysisSummaries());
      }
    }
  } else if (report_setup && oopTraceEnabled()) {
    oopCout() << "[svMultiPhysics::Application] SimulationBuilder: skipping implicit setup analysis report in MPI; "
              << "set SVMP_FE_ANALYSIS_LOG to request it." << std::endl;
  }

  solvers.linear_solver = solvers.backend->createLinearSolver(solver_options);
  if (!solvers.linear_solver) {
    throw std::runtime_error("[svMultiPhysics::Application] Failed to create FE linear solver.");
  }

  // Prime backend layout (notably FSILS) by creating the system matrix once.
  if (backend_kind == svmp::FE::backends::BackendKind::FSILS) {
    const auto* dist = system.distributedSparsityIfAvailable("equations");
    if (dist) {
      oopCout() << "[svMultiPhysics::Application] SimulationBuilder: priming FSILS matrix layout; distributed rows="
                << dist->globalRows() << " cols=" << dist->globalCols()
                << " local_nnz=" << dist->getLocalNnz() << std::endl;
      (void)solvers.backend->createMatrix(*dist);
    } else {
      const auto& pat = system.sparsity("equations");
      oopCout() << "[svMultiPhysics::Application] SimulationBuilder: priming FSILS matrix layout; pattern rows="
                << pat.numRows() << " cols=" << pat.numCols() << " nnz=" << pat.getNnz() << std::endl;
      (void)solvers.backend->createMatrix(pat);
    }
  }
  return solvers;
}

void SimulationBuilder::allocateHistory()
{
  if (!components_.fe_system || !components_.fe_system->isSetup()) {
    throw std::runtime_error("[svMultiPhysics::Application] allocateHistory() requires setupSystem() to run first.");
  }
  if (!components_.backend) {
    throw std::runtime_error("[svMultiPhysics::Application] allocateHistory() requires createSolvers() to run first.");
  }

  const auto ndofs = components_.fe_system->dofHandler().getNumDofs();
  const int history_depth = 2;
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: allocating TimeHistory ndofs=" << ndofs
            << " depth=" << history_depth << std::endl;

  auto history = svmp::FE::timestepping::TimeHistory::allocate(*components_.backend, ndofs, history_depth,
                                                               /*allocate_second_order_state=*/false);
  const auto& start_time = params_.general_simulation_parameters.start_time;
  history.setTime(start_time.defined() ? start_time.value() : 0.0);
  double dt = params_.general_simulation_parameters.time_step_size.value();
  if (!(dt > 0.0)) {
    dt = 1.0;
    oopCout() << "[svMultiPhysics::Application] Time_step_size is not set or <= 0; using dt=1.0." << std::endl;
  }
  history.setDt(dt);
  history.setPrevDt(dt);
  history.setStepIndex(0);
  history.primeDtHistory(dt);

  for (const auto& module : components_.physics_modules) {
    if (module) {
      module->applyInitialConditions(*components_.fe_system, history.u());
      traceStateVectorFields(*components_.fe_system, history.u(), "after_module_initial_conditions");
    }
  }
  for (int k = 1; k <= history.historyDepth(); ++k) {
    history.uPrevK(k).copyFrom(history.u());
  }
  traceStateVectorFields(*components_.fe_system, history.u(), "after_history_copy");
  history.updateGhosts();
  traceStateVectorFields(*components_.fe_system, history.u(), "after_history_update_ghosts");

  components_.time_history = std::make_unique<svmp::FE::timestepping::TimeHistory>(std::move(history));
  oopCout() << "[svMultiPhysics::Application] SimulationBuilder: TimeHistory initialized time="
            << components_.time_history->time() << " dt=" << components_.time_history->dt()
            << " step=" << components_.time_history->stepIndex() << std::endl;
}

} // namespace core
} // namespace application
