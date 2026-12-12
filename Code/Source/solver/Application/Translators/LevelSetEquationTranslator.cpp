#include "Application/Translators/LevelSetEquationTranslator.h"

#include "Application/Core/LevelSetEquationInputSnapshot.h"
#include "Application/Core/LevelSetPdeVelocityExtension.h"
#include "Application/Translators/LevelSetConfigurationParsing.h"
#include "Physics/Core/EquationModuleInput.h"
#include "Physics/Core/JITRuntimePolicy.h"
#include "Physics/Core/PhysicsModule.h"

#include "FE/Dofs/EntityDofMap.h"
#include "FE/Forms/JIT/LLVMJITBuildInfo.h"
#include "FE/LevelSet/LevelSetTransport.h"
#include "FE/Spaces/SpaceFactory.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"

#ifdef MESH_HAS_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace ls = svmp::FE::level_set;
namespace parsing = application::translators::level_set::configuration;

struct LevelSetTemporalSpatialInflowValues {
  int num_time_points{0};
  std::string file_path{};
  std::vector<double> t{};
  double period{0.0};
  /// The local mesh vertex of each stored node.
  std::vector<svmp::index_t> vertices{};
  std::vector<svmp::FE::Real> values{};

  [[nodiscard]] svmp::FE::Real sample(std::size_t node, int time_index) const
  {
    const auto idx =
        node * static_cast<std::size_t>(num_time_points) + static_cast<std::size_t>(time_index);
    if (idx >= values.size()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Internal error: level-set temporal/spatial inflow index out of range.");
    }
    return values[idx];
  }

  [[nodiscard]] double wrapTime(double time) const noexcept
  {
    if (!(period > 0.0) || !std::isfinite(period) || num_time_points < 2) {
      return time;
    }
    auto wrapped = std::fmod(time, period);
    if (wrapped < 0.0) {
      wrapped += period;
    }
    return wrapped;
  }

  [[nodiscard]] svmp::FE::Real interpolateTime(std::size_t node,
                                               svmp::FE::Real time) const
  {
    if (num_time_points <= 0) {
      return svmp::FE::Real{0.0};
    }
    if (num_time_points == 1) {
      return sample(node, 0);
    }

    const auto tt = wrapTime(static_cast<double>(time));
    int i0 = 0;
    for (int i = 0; i < num_time_points - 1; ++i) {
      if (t[static_cast<std::size_t>(i + 1)] >= tt) {
        i0 = i;
        break;
      }
    }
    const auto t0 = t[static_cast<std::size_t>(i0)];
    const auto t1 = t[static_cast<std::size_t>(i0 + 1)];
    const auto alpha = (t1 > t0) ? ((tt - t0) / (t1 - t0)) : 0.0;
    const auto v0 = static_cast<double>(sample(node, i0));
    const auto v1 = static_cast<double>(sample(node, i0 + 1));
    return static_cast<svmp::FE::Real>((1.0 - alpha) * v0 + alpha * v1);
  }

  /// The values at @p time at the mesh vertices: the table's at its nodes,
  /// zero at the other vertices (a vertex off the inflow face does not enter
  /// the face's trace).
  void fillVertexValues(svmp::FE::Real time, std::span<svmp::FE::Real> out) const
  {
    std::fill(out.begin(), out.end(), svmp::FE::Real{0.0});
    for (std::size_t node = 0; node < vertices.size(); ++node) {
      const auto vertex = static_cast<std::size_t>(vertices[node]);
      if (vertices[node] < 0 || vertex >= out.size()) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Internal error: level-set temporal/spatial inflow vertex out of range.");
      }
      out[vertex] = interpolateTime(node, time);
    }
  }
};

/// Whether @p local holds on some rank of the run (MPI_COMM_WORLD, as the
/// mesh translator's collectives use), or on this process when MPI does not
/// run.  Every rank reads the same input, so every rank reaches the call.
bool holdsOnSomeRank(bool local)
{
#ifdef MESH_HAS_MPI
  int initialized = 0;
  int finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized != 0 && finalized == 0) {
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size > 1) {
      int value = local ? 1 : 0;
      MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      return value != 0;
    }
  }
#endif
  return local;
}

std::shared_ptr<LevelSetTemporalSpatialInflowValues>
read_level_set_temporal_spatial_inflow_file(const svmp::MeshBase& mesh,
                                            const std::string& file_path)
{
  std::ifstream input(file_path);
  if (!input.is_open()) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Failed to open level-set temporal/spatial inflow file '" +
        file_path + "'.");
  }

  int ndof = 0;
  int num_times = 0;
  int num_nodes = 0;
  input >> ndof >> num_times >> num_nodes;
  if (ndof < 1 || num_times <= 0 || num_nodes <= 0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Invalid header in level-set temporal/spatial inflow file '" +
        file_path + "' (expected: <ndof> <num_ts> <num_nodes>).");
  }

  const int dim = mesh.dim();
  if (dim < 1 || dim > 3) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Invalid mesh dimension for level-set temporal/spatial inflow parsing.");
  }

  auto out = std::make_shared<LevelSetTemporalSpatialInflowValues>();
  out->num_time_points = num_times;
  out->file_path = file_path;
  out->t.resize(static_cast<std::size_t>(num_times));

  for (int i = 0; i < num_times; ++i) {
    double time = 0.0;
    input >> time;
    out->t[static_cast<std::size_t>(i)] = time;
    if (i == 0) {
      if (std::abs(time) > 1.0e-14) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set temporal/spatial inflow file '" +
            file_path + "': first time value must be 0.");
      }
    } else if (!(time > out->t[static_cast<std::size_t>(i - 1)])) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set temporal/spatial inflow file '" +
          file_path + "': time values must be increasing.");
    }
  }
  out->period = out->t.back();

  for (int node = 0; node < num_nodes; ++node) {
    long long node_id_1based = 0;
    input >> node_id_1based;
    if (node_id_1based <= 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set temporal/spatial inflow file '" +
          file_path + "': node ids must be one-based positive ids.");
    }
    const auto local = mesh.global_to_local_vertex(static_cast<svmp::gid_t>(node_id_1based - 1));
    const bool keep = local != svmp::INVALID_INDEX;
    if (keep) {
      out->vertices.push_back(local);
    }

    for (int time = 0; time < num_times; ++time) {
      for (int comp = 0; comp < ndof; ++comp) {
        double value = 0.0;
        input >> value;
        if (keep && comp == 0) {
          out->values.push_back(static_cast<svmp::FE::Real>(value));
        }
      }
    }
  }

  // A rank whose part of the mesh does not touch the inflow face holds none
  // of the table's nodes; the table must match a vertex on some rank.
  if (!holdsOnSomeRank(!out->vertices.empty())) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set temporal/spatial inflow file '" +
        file_path + "' did not match any mesh vertex.");
  }
  return out;
}

std::string json_string(std::string_view value)
{
  static constexpr char hex[] = "0123456789abcdef";
  std::string out;
  out.reserve(value.size() + 2u);
  out.push_back('"');
  for (const unsigned char c : value) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          out += "\\u00";
          out.push_back(hex[(c >> 4u) & 0x0fu]);
          out.push_back(hex[c & 0x0fu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string json_real(svmp::FE::Real value)
{
  if (!std::isfinite(value)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Effective level-set configuration contains a non-finite scalar.");
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(
             std::numeric_limits<svmp::FE::Real>::max_digits10)
      << value;
  return out.str();
}

constexpr const char* json_bool(bool value) noexcept
{
  return value ? "true" : "false";
}

std::string phase_region_boxes_json(
    const std::vector<ls::LevelSetPhaseRegionBox>& boxes)
{
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << '[';
  for (std::size_t index = 0u; index < boxes.size(); ++index) {
    if (index != 0u) {
      out << ',';
    }
    const auto& box = boxes[index];
    out << "{\"name\":" << json_string(box.name)
        << ",\"kind\":"
        << json_string(box.kind)
        << ",\"minimum\":["
        << json_real(box.minimum[0]) << ','
        << json_real(box.minimum[1]) << ','
        << json_real(box.minimum[2]) << ']'
        << ",\"maximum\":["
        << json_real(box.maximum[0]) << ','
        << json_real(box.maximum[1]) << ','
        << json_real(box.maximum[2]) << "]}";
  }
  out << ']';
  return out.str();
}

std::string json_scalar_value(const ls::ScalarValue& value)
{
  if (const auto* literal = std::get_if<svmp::FE::Real>(&value)) {
    return json_real(*literal);
  }
  if (std::holds_alternative<svmp::FE::forms::ScalarCoefficient>(value)) {
    return R"({"kind":"spatial_coefficient"})";
  }
  if (std::holds_alternative<svmp::FE::forms::TimeScalarCoefficient>(value)) {
    return R"({"kind":"time_coefficient"})";
  }
  return R"({"kind":"form_expression"})";
}

const char* level_set_field_source_name(ls::LevelSetFieldSource source) noexcept
{
  return source == ls::LevelSetFieldSource::Unknown
             ? "Unknown"
             : "PrescribedData";
}

const char* level_set_velocity_source_name(
    ls::LevelSetAdvectionSource source) noexcept
{
  switch (source) {
    case ls::LevelSetAdvectionSource::CoupledField: return "CoupledField";
    case ls::LevelSetAdvectionSource::PrescribedData: return "PrescribedData";
    case ls::LevelSetAdvectionSource::ConstantVector: return "ConstantVector";
    case ls::LevelSetAdvectionSource::MaterialInterfacePhasePair:
      return "MaterialInterfacePhasePair";
  }
  return "Unknown";
}

const char* level_set_transport_form_name(ls::LevelSetTransportForm form) noexcept
{
  return form == ls::LevelSetTransportForm::Advective
             ? "Advective"
             : "ConservativeDivergence";
}

const char* level_set_phase_side_name(ls::LevelSetPhaseSide side) noexcept
{
  return side == ls::LevelSetPhaseSide::Negative ? "Negative" : "Positive";
}

svmp::Physics::EffectiveConfigurationArtifact
make_level_set_effective_configuration(const ls::LevelSetTransportOptions& options,
                                       const std::string& resolved_input_json)
{
  auto inflow = options.boundaries.inflow;
  auto outflow = options.boundaries.outflow;
  std::sort(inflow.begin(), inflow.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.boundary_marker < rhs.boundary_marker;
  });
  std::sort(outflow.begin(), outflow.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.boundary_marker < rhs.boundary_marker;
  });

  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{\"artifact_schema_version\":3"
      << ",\"component\":\"level_set_transport\""
      << ",\"capability_label\":"
      << json_string(
             options.advection.source ==
                     ls::LevelSetAdvectionSource::MaterialInterfacePhasePair
                 ? "two_phase_material_interface_transport"
             : options.conservative_phase.enabled
                 ? "one_phase_locally_conservative_p1_indicator_transport"
                 : "one_phase_interface_transport_nonlocal_conservation")
      << ",\"units\":{\"system\":\"consistent_solver_units\",\"length\":\"solver_length\",\"time\":\"solver_time\",\"volume\":\"solver_volume\"}"
      << ",\"operator\":" << json_string(options.operator_tag)
      << ",\"transport_form\":"
      << json_string(level_set_transport_form_name(options.transport_form))
      << ",\"conservation_diagnostic\":"
      << json_string(ls::levelSetConservationDiagnosticName(
             ls::levelSetConservationDiagnostic(options)))
      << ",\"level_set\":{\"field\":"
      << json_string(options.level_set.field_name)
      << ",\"source\":"
      << json_string(level_set_field_source_name(options.level_set.source))
      << ",\"auto_register\":"
      << json_bool(options.level_set.auto_register_field) << '}'
      << ",\"conservative_phase\":{\"enabled\":"
      << json_bool(options.conservative_phase.enabled)
      << ",\"field\":"
      << json_string(
             options.conservative_phase.phase_indicator.field_name)
      << ",\"source\":"
      << json_string(level_set_field_source_name(
             options.conservative_phase.phase_indicator.source))
      << ",\"auto_register\":"
      << json_bool(
             options.conservative_phase.phase_indicator.auto_register_field)
      << ",\"liquid_side\":"
      << json_string(level_set_phase_side_name(
             options.conservative_phase.active_side))
      << ",\"invariant_tolerance\":"
      << json_real(options.conservative_phase.invariant_tolerance)
      << ",\"component_activity_tolerance\":"
      << json_real(options.conservative_phase.component_activity_tolerance)
      << ",\"maximum_courant\":"
      << json_real(options.conservative_phase.maximum_courant)
      << ",\"enforce_courant_limit\":"
      << json_bool(options.conservative_phase.enforce_courant_limit)
      << ",\"require_constant_preservation\":"
      << json_bool(
             options.conservative_phase.require_constant_preservation)
      << ",\"momentum_relative_tolerance\":"
      << json_real(options.conservative_phase.phase_integral_relative_tolerance)
      << ",\"momentum_reconciliation_policy\":\"phasewise_fail_closed_no_hidden_velocity_update\""
      << ",\"write_flux_artifacts\":"
      << json_bool(options.conservative_phase.write_flux_artifacts)
      << ",\"flux_artifact_cadence_steps\":"
      << options.conservative_phase.flux_artifact_cadence_steps
      << ",\"classify_nonprimary_components_as_satellites\":"
      << json_bool(options.conservative_phase
                       .track_nonprimary_components)
      << ",\"fixed_flux_regions\":"
      << phase_region_boxes_json(
             options.conservative_phase.fixed_flux_regions)
      << ",\"impermeable_normal_velocity_tolerance\":"
      << json_real(options.conservative_phase
                       .impermeable_normal_velocity_tolerance)
      << ",\"pointwise_impermeable_velocity_tolerance_explicitly_requested\":"
      << json_bool(options.conservative_phase
                       .pointwise_impermeable_velocity_tolerance_explicitly_requested)
      << ",\"pointwise_impermeable_velocity_contract\":\"unsupported_fail_closed_when_explicit\""
      << ",\"reconcile_geometry\":"
      << json_bool(options.conservative_phase.reconcile_geometry)
      << ",\"geometry_measure_tolerance\":"
      << json_real(options.conservative_phase.geometry_measure_tolerance)
      << ",\"geometry_correction_max_iterations\":"
      << options.conservative_phase.geometry_correction_max_iterations
      << ",\"maximum_geometry_displacement_fraction\":"
      << json_real(options.conservative_phase
                       .maximum_geometry_displacement_fraction)
      << ",\"boundary_flux_policy\":"
      << json_string(
             ls::levelSetConservativePhaseBoundaryFluxPolicyName(
                 options.conservative_phase.boundary_flux_policy))
      << ",\"boundary_flux_tolerance_source\":\"invariant_tolerance\""
      << ",\"boundary_flux_blind_where_q_zero\":true"
      << ",\"newton_policy\":\"held_at_previous_accepted_endpoint\"}"
      << ",\"advection_velocity\":{\"field\":"
      << json_string(options.advection.field_name)
      << ",\"source\":"
      << json_string(level_set_velocity_source_name(options.advection.source))
      << ",\"material_interface_marker\":"
      << options.advection.material_interface_marker
      << ",\"auto_register\":"
      << json_bool(options.advection.auto_register_field)
      << ",\"constant_value\":["
      << json_real(options.advection.constant_value[0]) << ','
      << json_real(options.advection.constant_value[1]) << ','
      << json_real(options.advection.constant_value[2]) << ']'
      << ",\"algebraic_extension_source_field\":"
      << json_string(options.advection.algebraic_extension_source_field_name)
      << ",\"dependency_direction\":\"physical_velocity_to_extension_to_level_set\""
      << ",\"physical_momentum_coupling_allowed\":false"
      << ",\"map_guard_policy\":\"fixed_bounded_application_policy\"}"
      << ",\"supg\":{\"enabled\":" << json_bool(options.supg.enabled)
      << ",\"tau_scale\":" << json_real(options.supg.tau_scale)
      << ",\"velocity_epsilon\":"
      << json_real(options.supg.velocity_epsilon)
      << ",\"transient_scale\":"
      << json_real(options.supg.transient_scale) << '}'
      << ",\"interface_kinematic\":{\"enabled\":"
      << json_bool(options.interface_kinematic.enabled)
      << ",\"interface_marker\":"
      << options.interface_kinematic.interface_marker
      << ",\"weight_scale\":"
      << json_real(options.interface_kinematic.weight_scale) << '}'
      << ",\"maintenance_transaction\":{\"ordering\":"
      << json_string(
             options.conservative_phase.enabled
                 ? "conservative_phase_transport_then_raw_geometry_rebuild_then_local_geometry_reconciliation_then_validation_then_commit"
                 : "transport_then_geometry_refresh");
  // Present only when enabled, so existing configurations keep their
  // artifact unchanged.
  if (options.kinematic_reconciliation.enabled) {
    out << ",\"kinematic_reconciliation\":{\"enabled\":true";
    if (options.kinematic_reconciliation.component_handoff.enabled) {
      out << ",\"component_handoff\":{\"enabled\":true}";
    }
    out << "}";
  }
  if (options.sign_definite_patch_bounds.enabled) {
    out << ",\"sign_definite_patch_bounds\":{\"enabled\":true}";
  }
  if (options.interface_preserving_redistancing.enabled) {
    out << ",\"interface_preserving_redistancing\":{\"enabled\":true}";
  }
  out << '}'
      << ",\"boundaries\":{\"inflow\":[";
  for (std::size_t i = 0; i < inflow.size(); ++i) {
    if (i != 0u) out << ',';
    out << "{\"marker\":" << inflow[i].boundary_marker
        << ",\"value\":" << json_scalar_value(inflow[i].value)
        << ",\"penalty_scale\":" << json_real(inflow[i].penalty_scale)
        << '}';
  }
  out << "],\"outflow\":[";
  for (std::size_t i = 0; i < outflow.size(); ++i) {
    if (i != 0u) out << ',';
    out << "{\"marker\":" << outflow[i].boundary_marker << '}';
  }
  out << "]}";
  if (!resolved_input_json.empty()) {
    out << ",\"resolved\":" << resolved_input_json;
  }
  out << '}';

  return svmp::Physics::EffectiveConfigurationArtifact{
      .component = "level_set_transport",
      .json = out.str(),
  };
}

class CarriedLevelSetInput final : public svmp::Physics::PhysicsModule {
public:
  explicit CarriedLevelSetInput(std::string field) : field_(std::move(field)) {}

  void registerOn(svmp::FE::systems::FESystem& system) const override
  {
    const auto id = system.findFieldByName(field_);
    if (id == svmp::FE::INVALID_FIELD_ID ||
        system.fieldRecord(id).source_kind != svmp::FE::systems::FieldSourceKind::PrescribedData)
      throw std::invalid_argument("missing prescribed carried level-set field '" + field_ + "'");
  }

  [[nodiscard]] std::optional<svmp::Physics::EffectiveConfigurationArtifact>
  effectiveConfigurationArtifact() const override
  {
    return svmp::Physics::EffectiveConfigurationArtifact{
        .component = "carried_level_set",
        .json = "{\"field\":" + json_string(field_) +
                ",\"initial_source\":\"mesh_vertex_field\",\"geometry\":\"carried_interface\"}"};
  }
private:
  std::string field_;
};

class LevelSetTransportInputAdapter final : public svmp::Physics::PhysicsModule {
public:
  LevelSetTransportInputAdapter(
      std::shared_ptr<const svmp::FE::spaces::FunctionSpace> level_set_space,
      ls::LevelSetTransportOptions options,
      svmp::FE::systems::FormInstallOptions install_options,
      std::string resolved_input_json)
      : level_set_space_(std::move(level_set_space)),
        options_(std::move(options)),
        install_options_(std::move(install_options)),
        resolved_input_json_(std::move(resolved_input_json))
  {
  }

  void registerOn(svmp::FE::systems::FESystem& system) const override
  {
    effective_configuration_artifact_.reset();
    (void)ls::installLevelSetTransport(
        system,
        level_set_space_,
        options_,
        install_options_);
    effective_configuration_artifact_ =
        make_level_set_effective_configuration(options_, resolved_input_json_);
  }

  [[nodiscard]] std::optional<svmp::Physics::EffectiveConfigurationArtifact>
  effectiveConfigurationArtifact() const override
  {
    return effective_configuration_artifact_;
  }

  void applyInitialConditions(const svmp::FE::systems::FESystem& system,
                              svmp::FE::backends::GenericVector& u0) const override
  {
    const bool initialize_from_mesh =
        options_.level_set.source == ls::LevelSetFieldSource::PrescribedData ||
        options_.advection.source ==
            ls::LevelSetAdvectionSource::MaterialInterfacePhasePair;
    if (!initialize_from_mesh) {
      return;
    }

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    const auto phi_id = system.findFieldByName(options_.level_set.field_name);
    if (phi_id == svmp::FE::INVALID_FIELD_ID) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set initial condition could not find field '" +
          options_.level_set.field_name + "'.");
    }

    const auto& rec = system.fieldRecord(phi_id);
    if (rec.components != 1) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set initial condition field '" +
          rec.name + "' must be scalar.");
    }

    const auto& mesh = system.singleMesh("Level-set initial condition");
    const auto& local_mesh = mesh.local_mesh();
    const auto mesh_field = svmp::MeshFields::get_field_handle(
        local_mesh,
        svmp::EntityKind::Vertex,
        options_.level_set.field_name);
    if (mesh_field.id == 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set initial condition requires vertex field '" +
          options_.level_set.field_name + "' in the input mesh.");
    }

    const auto mesh_components = svmp::MeshFields::field_components(local_mesh, mesh_field);
    if (mesh_components < 1u) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set input mesh field '" +
          options_.level_set.field_name + "' has no components.");
    }

    const auto* mesh_values = svmp::MeshFields::field_data_as<svmp::real_t>(local_mesh, mesh_field);
    if (mesh_values == nullptr) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set input mesh field '" +
          options_.level_set.field_name + "' has no data.");
    }

    const auto mesh_entity_count =
        svmp::MeshFields::field_entity_count(local_mesh, mesh_field);
    if (mesh_entity_count < mesh.n_vertices()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set input mesh field '" +
          options_.level_set.field_name + "' has fewer entries than mesh vertices.");
    }

    const auto& field_dofs = system.fieldDofHandler(phi_id);
    const auto phi_offset = system.fieldDofOffset(phi_id);
    const auto n_field_dofs = static_cast<std::size_t>(field_dofs.getNumDofs());
    std::vector<svmp::FE::Real> coefficients(n_field_dofs, 0.0);
    std::vector<std::uint8_t> assigned(n_field_dofs, 0u);
    const auto projection =
        system.projectMeshVertexValuesToFieldCoefficients(
            phi_id,
            std::span<const svmp::FE::Real>(
                mesh_values, mesh_entity_count * mesh_components),
            mesh_components,
            std::span<svmp::FE::Real>(coefficients.data(), coefficients.size()),
            std::span<std::uint8_t>(assigned.data(), assigned.size()),
            "Level-set initial condition");
    if (projection.unassigned_dofs != 0u) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set initial condition field '" +
          rec.name + "' left " +
          std::to_string(projection.unassigned_dofs) +
          " coefficient(s) without a safe mesh-vertex projection.");
    }

    std::vector<svmp::FE::GlobalIndex> dofs;
    std::vector<svmp::FE::Real> values;
    dofs.reserve(n_field_dofs);
    values.reserve(n_field_dofs);

    for (std::size_t local_dof = 0; local_dof < n_field_dofs; ++local_dof) {
      if (assigned[local_dof] == 0u) {
        continue;
      }
      dofs.push_back(phi_offset +
                     static_cast<svmp::FE::GlobalIndex>(local_dof));
      values.push_back(coefficients[local_dof]);
    }

    if (dofs.empty()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set initial condition found no field DOFs.");
    }

    auto view = u0.createAssemblyView();
    if (!view) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set initial condition could not create a vector view.");
    }
    view->beginAssemblyPhase();
    view->setVectorEntries(dofs, values);
    view->endAssemblyPhase();
    view->finalizeAssembly();
#else
    (void)system;
    (void)u0;
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set mesh initialization requires mesh support.");
#endif
  }

private:
  std::shared_ptr<const svmp::FE::spaces::FunctionSpace> level_set_space_{};
  ls::LevelSetTransportOptions options_{};
  svmp::FE::systems::FormInstallOptions install_options_{};
  std::string resolved_input_json_{};
  mutable std::optional<svmp::Physics::EffectiveConfigurationArtifact>
      effective_configuration_artifact_{};
};

std::string trim_copy(std::string s)
{
  return application::translators::level_set::configuration::trimCopy(
      std::move(s));
}

std::string normalized_token(std::string s)
{
  return application::translators::level_set::configuration::normalizedToken(
      std::move(s));
}

const svmp::Physics::ParameterValue* find_param(const svmp::Physics::ParameterMap& params,
                                                std::string_view key)
{
  const auto it = params.find(std::string(key));
  return (it == params.end()) ? nullptr : &it->second;
}

// The boundary-condition and space keys are not keys of the equation schema:
// the first of `keys` that the input defines with a value gives the trimmed
// text, and a real must be finite and use the whole text.
std::optional<std::string> get_defined_string(
    const svmp::Physics::ParameterMap& params,
    std::initializer_list<std::string_view> keys)
{
  for (const auto key : keys) {
    const auto* parameter = find_param(params, key);
    if (parameter == nullptr || !parameter->defined) {
      continue;
    }
    auto text = trim_copy(parameter->value);
    if (!text.empty()) {
      return text;
    }
  }
  return std::nullopt;
}

std::optional<svmp::FE::Real> get_defined_real(
    const svmp::Physics::ParameterMap& params,
    std::initializer_list<std::string_view> keys,
    std::string_view context)
{
  const auto text = get_defined_string(params, keys);
  if (!text) {
    return std::nullopt;
  }
  try {
    std::size_t consumed = 0u;
    const auto value = std::stod(*text, &consumed);
    if (consumed != text->size() || !std::isfinite(value)) {
      throw std::runtime_error("");
    }
    return static_cast<svmp::FE::Real>(value);
  } catch (...) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Failed to parse numeric value '" +
        *text + "' for " + std::string(context) + ".");
  }
}

svmp::FE::systems::FormInstallOptions level_set_install_options(
    const svmp::Physics::core::PhysicsJITPolicy& policy)
{
  svmp::FE::systems::FormInstallOptions options{};
  options.compiler_options.jit.enable =
      svmp::Physics::core::effectivePhysicsJITEnable(policy);
  options.compiler_options.jit.optimization_level = policy.optimization_level;
  options.compiler_options.jit.specialization.enable = policy.specialization;
  options.compiler_options.jit.specialization.specialize_n_qpts = policy.specialize_n_qpts;
  options.compiler_options.jit.specialization.specialize_dofs = policy.specialize_dofs;
  return options;
}

svmp::FE::ElementType infer_base_element_type(const svmp::MeshBase& mesh)
{
  if (mesh.n_cells() == 0) {
    throw std::runtime_error("[svMultiPhysics::Application] Mesh has no cells; cannot infer FE element type.");
  }

  const auto& shapes = mesh.cell_shapes();
  if (shapes.empty()) {
    throw std::runtime_error("[svMultiPhysics::Application] Mesh has no cell shapes; cannot infer FE element type.");
  }

  if (shapes.front().is_mixed_order) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Mixed-order meshes are not supported by the level-set transport module.");
  }

  const auto family = shapes.front().family;
  for (const auto& s : shapes) {
    if (s.family != family) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Mixed cell families are not supported by the level-set transport module.");
    }
  }

  switch (family) {
    case svmp::CellFamily::Line: return svmp::FE::ElementType::Line2;
    case svmp::CellFamily::Triangle: return svmp::FE::ElementType::Triangle3;
    case svmp::CellFamily::Quad: return svmp::FE::ElementType::Quad4;
    case svmp::CellFamily::Tetra: return svmp::FE::ElementType::Tetra4;
    case svmp::CellFamily::Hex: return svmp::FE::ElementType::Hex8;
    case svmp::CellFamily::Wedge: return svmp::FE::ElementType::Wedge6;
    case svmp::CellFamily::Pyramid: return svmp::FE::ElementType::Pyramid5;
    default:
      break;
  }

  throw std::runtime_error("[svMultiPhysics::Application] Unsupported mesh cell family for level-set transport.");
}

int infer_polynomial_order(const svmp::MeshBase& mesh)
{
  const auto& shapes = mesh.cell_shapes();
  if (shapes.empty()) {
    return 1;
  }

  const int order = shapes.front().order > 0 ? shapes.front().order : 1;
  for (const auto& s : shapes) {
    const int s_order = s.order > 0 ? s.order : 1;
    if (s_order != order) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Mixed polynomial orders are not supported by the level-set transport module.");
    }
  }

  return order;
}

int resolve_element_order(const svmp::Physics::EquationModuleInput& input, int inferred_order)
{
  if (const auto* p = find_param(input.equation_params, "Element_order"); p && p->defined) {
    return parsing::parseStrictPositiveInteger(p->value, "Element_order");
  }
  return inferred_order;
}

void apply_level_set_bcs(const svmp::Physics::EquationModuleInput& input,
                         ls::LevelSetTransportOptions& options)
{
  for (const auto& bc : input.boundary_conditions) {
    if (bc.boundary_marker == svmp::INVALID_LABEL) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set boundary condition '" + bc.name +
          "' has invalid boundary marker; ensure <Add_face name=\"...\"> exists and is referenced correctly.");
    }

    const auto* type_param = find_param(bc.params, "Type");
    const std::string type = type_param ? normalized_token(type_param->value) : std::string{};

    if (type == "levelsetinflow" || type == "inflow" || type == "levelsetdirichlet") {
      ls::LevelSetInflowBoundary inflow{};
      inflow.boundary_marker = bc.boundary_marker;
      const auto* temporal_spatial_file =
          find_param(bc.params, "Temporal_and_spatial_values_file_path");
      const bool has_temporal_spatial_file =
          temporal_spatial_file != nullptr &&
          temporal_spatial_file->defined &&
          !trim_copy(temporal_spatial_file->value).empty();
      const auto value = get_defined_real(
          bc.params,
          {"Value", "Level_set_value"},
          "Add_BC/Value");
      if (has_temporal_spatial_file && value.has_value()) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set inflow boundary '" + bc.name +
            "' must define either Value/Level_set_value or Temporal_and_spatial_values_file_path, not both.");
      }
      if (has_temporal_spatial_file) {
        if (!input.mesh) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Level-set temporal/spatial inflow boundary '" + bc.name +
              "' requires an input mesh.");
        }
        auto data = read_level_set_temporal_spatial_inflow_file(
            *input.mesh,
            trim_copy(temporal_spatial_file->value));
        inflow.vertex_value = svmp::FE::systems::MeshVertexData{
            .space = svmp::FE::spaces::SpaceFactory::create_h1(
                infer_base_element_type(*input.mesh), infer_polynomial_order(*input.mesh)),
            .components = 1,
            .values = [data](svmp::FE::Real t, std::span<svmp::FE::Real> out) {
              data->fillVertexValues(t, out);
            },
        };
      } else if (value.has_value()) {
        inflow.value = *value;
      }
      if (const auto penalty = get_defined_real(
              bc.params,
              {"Penalty_scale", "Penalty"},
              "Add_BC/Penalty_scale")) {
        inflow.penalty_scale = *penalty;
      }
      options.boundaries.inflow.push_back(std::move(inflow));
      continue;
    }

    if (type == "levelsetoutflow" || type == "outflow") {
      options.boundaries.outflow.push_back(ls::LevelSetOutflowBoundary{.boundary_marker = bc.boundary_marker});
      continue;
    }

    throw std::runtime_error(
        "[svMultiPhysics::Application] Boundary condition type '" +
        (type_param ? trim_copy(type_param->value) : std::string{}) +
        "' is not supported for the level-set transport module. Supported types: LevelSetInflow, LevelSetOutflow.");
  }
}

application::core::ResolvedLevelSetEquationConfiguration
translate_level_set_transport_input(
    const svmp::Physics::EquationModuleInput& input)
{
  if (!input.mesh) {
    throw std::runtime_error("[svMultiPhysics::Application] Level-set transport module factory received null mesh.");
  }

  const auto element_type = infer_base_element_type(*input.mesh);
  const int order = resolve_element_order(input, infer_polynomial_order(*input.mesh));
  // A level-set field is a nodal Lagrange field (no input selects another
  // basis).
  const auto basis_type = svmp::FE::BasisType::Lagrange;
  const int dim = input.mesh->dim();
  if (dim < 1 || dim > 3) {
    throw std::runtime_error("[svMultiPhysics::Application] Level-set transport requires a mesh dimension in [1, 3].");
  }

  auto level_set_space = svmp::FE::spaces::SpaceFactory::create_h1(
      element_type, order, basis_type);
  auto velocity_scalar_space = svmp::FE::spaces::SpaceFactory::create_h1(
      element_type, order, basis_type);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(
          velocity_scalar_space, dim);

  const auto install_options =
      level_set_install_options(svmp::Physics::core::resolveOopJitPolicy(input));

  // The equation element, then its default domain and its domain element,
  // each over the values before it.
  application::core::LevelSetEquationKeys keys{};
  std::vector<svmp::FE::options::OptionInput> element_inputs;
  const auto apply_element = [&](svmp::FE::options::OptionInput element_input) {
    element_inputs.push_back(std::move(element_input));
    keys = parsing::resolveLevelSetEquationKeys(element_inputs.back(),
                                                std::move(keys))
               .value;
  };
  apply_element(parsing::levelSetEquationInput(input.equation_params));
  const auto equation_keys = keys;
  apply_element(parsing::levelSetDomainInput(input.default_domain.params));
  if (!input.domains.empty()) {
    if (input.domains.size() != 1u) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Multiple <Domain> blocks are not supported by the level-set transport module.");
    }
    apply_element(parsing::levelSetDomainInput(input.domains.front().params));
  }
  auto& options = keys.transport;
  apply_level_set_bcs(input, options);

  const bool material_interface_velocity =
      options.advection.source ==
      ls::LevelSetAdvectionSource::MaterialInterfacePhasePair;
  if (material_interface_velocity) {
    if (options.advection.material_interface_marker < 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Material_interface_marker is required for material-interface phase-pair velocity.");
    }
    const auto& schema = parsing::levelSetEquationSchema();
    for (const auto& element : element_inputs) {
      const auto kinematic = schema.resolve(element.selectSpellings(
          schema.spellings({"Enable_interface_kinematic"})));
      if (kinematic.isExplicit("Enable_interface_kinematic") &&
          !kinematic.value.transport.interface_kinematic.enabled) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Material-interface phase-pair velocity requires interface kinematic enforcement.");
      }
    }
    if (options.interface_kinematic.interface_marker >= 0 &&
        options.interface_kinematic.interface_marker !=
            options.advection.material_interface_marker) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Material-interface velocity and kinematic markers must match.");
    }
    options.interface_kinematic.enabled = true;
    options.interface_kinematic.interface_marker =
        options.advection.material_interface_marker;
    if (!options.conservative_phase.enabled ||
        !options.conservative_phase.reconcile_geometry ||
        options.transport_form != ls::LevelSetTransportForm::Advective ||
        options.advection.auto_register_field ||
        !options.advection.algebraic_extension_source_field_name.empty() ||
        !options.boundaries.inflow.empty() ||
        !options.boundaries.outflow.empty()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Material-interface phase-pair velocity requires advective-form conservative phase transport with geometry reconciliation, interface kinematic enforcement, no separate velocity registration or extension, and no declared inflow or outflow boundary.");
    }
  }

  // The extension keys of the equation element.  The PDE extension is
  // recomputed from the physical velocity at every geometry refresh; its
  // coupling is explicit (LevelSetVelocityExtensionCoupling).
  if (const auto& method = equation_keys.advection_velocity_extension_method) {
    if (options.advection.source !=
        ls::LevelSetAdvectionSource::PrescribedData) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] The PDE velocity extension requires "
          "Velocity_source=prescribed_data.");
    }
    const auto coupling = equation_keys.advection_velocity_extension_coupling;
    if (coupling == application::core::LevelSetVelocityExtensionCoupling::
                        Monolithic) {
      options.advection.algebraic_extension_source_field_name =
          equation_keys.source_velocity_field_name.empty()
              ? std::string{"Velocity"}
              : equation_keys.source_velocity_field_name;
      if (options.advection.algebraic_extension_source_field_name ==
          options.advection.field_name) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] The PDE velocity extension source "
            "must name a distinct physical velocity field.");
      }
      options.advection.source = ls::LevelSetAdvectionSource::CoupledField;
    } else if (!coupling.has_value()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Advection_velocity_extension_method=" +
          std::string(application::core::pdeVelocityExtensionOperatorName(
              *method)) +
          " requires Advection_velocity_extension_coupling=monolithic or "
          "prescribed.");
    }
    options.advection.auto_register_field = true;
  }

  // The keys as read, the later element first, describe the resolved
  // options.
  svmp::FE::options::OptionInput read_input;
  for (auto element = element_inputs.rbegin(); element != element_inputs.rend();
       ++element) {
    for (const auto& entry : element->entries()) {
      read_input.add(entry.spelling, entry.text);
    }
  }
  auto resolved_input_json =
      parsing::resolvedLevelSetEquationJson(read_input, keys);

  if (!material_interface_velocity) {
    options.advection.space = velocity_space;
  }
  return application::core::ResolvedLevelSetEquationConfiguration{
      .source_mesh = input.mesh,
      .source_mesh_name = input.mesh_name,
      .level_set_space = std::move(level_set_space),
      .options = std::move(options),
      .install_options = install_options,
      .equation_keys = equation_keys,
      .resolved_input_json = std::move(resolved_input_json),
  };
}

std::unique_ptr<svmp::Physics::PhysicsModule>
create_level_set_transport_from_configuration(
    const application::core::ResolvedLevelSetEquationConfiguration&
        configuration,
    svmp::FE::systems::FESystem& system)
{

  if (configuration.carried_material_interface) {
    auto module = std::make_unique<CarriedLevelSetInput>(configuration.options.level_set.field_name);
    module->registerOn(system);
    return module;
  }
  auto module = std::make_unique<LevelSetTransportInputAdapter>(
      configuration.level_set_space,
      configuration.options,
      configuration.install_options,
      configuration.resolved_input_json);
  module->registerOn(system);
  return module;
}

[[nodiscard]] svmp::FE::systems::FieldSourceKind
translatedFieldSource(ls::LevelSetFieldSource source) noexcept
{
  return source == ls::LevelSetFieldSource::Unknown
             ? svmp::FE::systems::FieldSourceKind::Unknown
             : svmp::FE::systems::FieldSourceKind::PrescribedData;
}

[[nodiscard]] bool compatibleScalarTransportSpace(
    const svmp::FE::spaces::FunctionSpace& lhs,
    const svmp::FE::spaces::FunctionSpace& rhs) noexcept
{
  return lhs.space_type() == rhs.space_type() &&
         lhs.field_type() == rhs.field_type() &&
         lhs.value_dimension() == rhs.value_dimension() &&
         lhs.topological_dimension() == rhs.topological_dimension() &&
         lhs.polynomial_order() == rhs.polynomial_order() &&
         lhs.element_type() == rhs.element_type();
}

void preflightScalarTransportField(
    const svmp::FE::systems::FESystem& system,
    const ls::LevelSetFieldOptions& requested,
    const std::shared_ptr<const svmp::FE::spaces::FunctionSpace>& space,
    std::string_view role)
{
  if (requested.field_name.empty() || !space ||
      space->value_dimension() != 1) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] material-interface " +
        std::string(role) + " field requires a named scalar space");
  }
  if (requested.source != ls::LevelSetFieldSource::Unknown) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] material-interface " +
        std::string(role) + " field must be an unknown");
  }
  const auto existing = system.findFieldByName(requested.field_name);
  if (existing == svmp::FE::INVALID_FIELD_ID) {
    if (!requested.auto_register_field) {
      throw std::invalid_argument(
          "[svMultiPhysics::Application] material-interface " +
          std::string(role) + " field '" + requested.field_name +
          "' is missing and auto-registration is disabled");
    }
    return;
  }
  const auto& record = system.fieldRecord(existing);
  if (record.source_kind != translatedFieldSource(requested.source) ||
      record.components != 1 || !record.space ||
      !compatibleScalarTransportSpace(*record.space, *space)) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] material-interface " +
        std::string(role) + " field '" + requested.field_name +
        "' is incompatible with the requested scalar unknown");
  }
}

[[nodiscard]] svmp::FE::FieldId ensureScalarTransportField(
    svmp::FE::systems::FESystem& system,
    const ls::LevelSetFieldOptions& requested,
    const std::shared_ptr<const svmp::FE::spaces::FunctionSpace>& space)
{
  const auto existing = system.findFieldByName(requested.field_name);
  if (existing != svmp::FE::INVALID_FIELD_ID) {
    return existing;
  }
  return system.addField(svmp::FE::systems::FieldSpec{
      .name = requested.field_name,
      .space = space,
      .components = 1,
      .source_kind = translatedFieldSource(requested.source),
  });
}

} // namespace

namespace application {
namespace translators {
namespace level_set {

bool isEquationType(std::string_view type)
{
  return type == "level_set" ||
         type == "levelSet" ||
         type == "level_set_transport";
}

std::vector<std::string> equationTypes()
{
  return {"level_set", "levelSet", "level_set_transport"};
}

std::shared_ptr<
    const application::core::ResolvedLevelSetEquationConfiguration>
resolveConfiguration(const svmp::Physics::EquationModuleInput& input)
{
  auto snapshot =
      std::make_shared<application::core::LevelSetEquationInputSnapshot>();
  snapshot->installation_input = input;
  return resolveConfiguration(std::move(snapshot));
}

application::core::ResolvedLevelSetEquationHandle
resolveConfiguration(application::core::LevelSetEquationInputHandle input)
{
  if (!input) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] Cannot resolve a null level-set input snapshot.");
  }
  auto configuration =
      translate_level_set_transport_input(input->installation_input);
  // The application drives one monolithic operator; an equation alone in
  // its deck is that operator, coupled or not.
  if (input->sole_equation) {
    configuration.options.operator_tag = "equations";
  }
  configuration.options.residual_criterion = input->residual_criterion;
  configuration.input_snapshot = std::move(input);
  return std::make_shared<
      application::core::ResolvedLevelSetEquationConfiguration>(
      std::move(configuration));
}

std::optional<MaterialInterfaceTransportDependency>
materialInterfaceTransportDependency(
    const application::core::ResolvedLevelSetEquationConfiguration&
        configuration)
{
  const auto& options = configuration.options;
  if (options.advection.source !=
      ls::LevelSetAdvectionSource::MaterialInterfacePhasePair) {
    return std::nullopt;
  }
  if (!configuration.source_mesh || options.operator_tag.empty() ||
      options.level_set.field_name.empty() ||
      options.conservative_phase.phase_indicator.field_name.empty()) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] incomplete material-interface transport dependency");
  }
  return MaterialInterfaceTransportDependency{
      .mesh = configuration.source_mesh.get(),
      .mesh_name = configuration.source_mesh_name,
      .dimension = configuration.source_mesh->dim(),
      .interface_marker = options.advection.material_interface_marker,
      .level_set_field_name = options.level_set.field_name,
      .conservative_phase_field_name =
          options.conservative_phase.phase_indicator.field_name,
      .operator_tag = options.operator_tag,
  };
}

void preRegisterMaterialInterfaceTransportFields(
    const application::core::ResolvedLevelSetEquationConfiguration&
        configuration,
    svmp::FE::systems::FESystem& system)
{
  const auto& options = configuration.options;
  if (options.advection.source !=
      ls::LevelSetAdvectionSource::MaterialInterfacePhasePair) {
    throw std::invalid_argument(
        "preRegisterMaterialInterfaceTransportFields requires material-interface phase-pair velocity");
  }
  if (options.level_set.field_name ==
      options.conservative_phase.phase_indicator.field_name) {
    throw std::invalid_argument(
        "[svMultiPhysics::Application] material-interface level-set and phase field names must be distinct");
  }

  preflightScalarTransportField(
      system,
      options.level_set,
      configuration.level_set_space,
      "level-set");
  preflightScalarTransportField(
      system,
      options.conservative_phase.phase_indicator,
      configuration.level_set_space,
      "conservative-phase");

  (void)ensureScalarTransportField(
      system, options.level_set, configuration.level_set_space);
  (void)ensureScalarTransportField(
      system,
      options.conservative_phase.phase_indicator,
      configuration.level_set_space);
}

std::unique_ptr<svmp::Physics::PhysicsModule>
createModule(
    const application::core::ResolvedLevelSetEquationConfiguration&
        configuration,
    svmp::FE::systems::FESystem& system)
{
  return create_level_set_transport_from_configuration(
      configuration, system);
}

std::optional<MaterialInterfaceTransportDependency>
materialInterfaceTransportDependency(
    const svmp::Physics::EquationModuleInput& input)
{
  const auto configuration = resolveConfiguration(input);
  return materialInterfaceTransportDependency(*configuration);
}

void preRegisterMaterialInterfaceTransportFields(
    const svmp::Physics::EquationModuleInput& input,
    svmp::FE::systems::FESystem& system)
{
  const auto configuration = resolveConfiguration(input);
  preRegisterMaterialInterfaceTransportFields(*configuration, system);
}

std::unique_ptr<svmp::Physics::PhysicsModule>
createModule(const svmp::Physics::EquationModuleInput& input,
             svmp::FE::systems::FESystem& system)
{
  const auto configuration = resolveConfiguration(input);
  return createModule(*configuration, system);
}

} // namespace level_set
} // namespace translators
} // namespace application
