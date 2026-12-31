#include "Application/Tests/Support/ConservativePhaseRegionKinds.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include <gtest/gtest.h>

#include "Application/Translators/EquationTranslator.h"
#include "Application/Translators/LevelSetConfigurationParsing.h"

// The workflow helper under test currently has internal linkage in the
// application driver.  Include the implementation, as the serial workflow
// tests do, so these tests exercise the production workflow helpers.
#include "../../Core/ApplicationDriver.cpp"

#include "Application/Translators/MeshTranslator.h"
#include "FE/Assembly/AssemblyContext.h"
#include "FE/Assembly/AssemblyKernel.h"
#include "FE/Backends/FSILS/FsilsFactory.h"
#include "FE/Backends/FSILS/FsilsMatrix.h"
#include "FE/Backends/FSILS/FsilsVector.h"
#include "FE/Backends/Utils/BackendOptions.h"
#include "FE/Forms/Forms.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/LevelSet/Extension/LevelSetVelocityExtensionSeed.h"
#include "FE/Sparsity/DistributedSparsityPattern.h"
#include "FE/Spaces/SpaceFactory.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "FE/Tests/Support/RecordingStepParticipant.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/DistributedTopology.h"
#include "FE/Spaces/H1Space.h"
#include "Mesh/Fields/MeshFields.h"
#include "NativeManufacturedChannelMPIHarness.h"
#include "Parameters.h"
#include "tinyxml2.h"

#ifdef MESH_HAS_VTK
#include "Mesh/IO/VTKWriter.h"
#endif

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "../Support/DeclaredFreeSurfaceFunctionals.h"
#include "../Support/TwoFluidConstantStateDeck.h"

// The positions of the maintenance ledger's channels in its rows (catalogue position constants, NavierStokesPostProcessing.h).
using MaintenanceChannel = svmp::Physics::formulations::navier_stokes::post::MaintenanceLedgerInterfaceChannel;
using MaintenanceEndpointChannel = svmp::Physics::formulations::navier_stokes::post::MaintenanceLedgerEndpointChannel;
using MaintenanceRow = std::vector<std::optional<svmp::FE::Real>>;

// The known set of the level-set velocity extension is an FE service
// (FE/LevelSet/Extension/LevelSetVelocityExtensionSeed.h).
using svmp::FE::level_set::markVelocityExtensionTraceSupportCells;
using svmp::FE::level_set::synchronizeVelocityExtensionTraceSupportMask;

// Catalogue positions of the free-surface records (NavierStokesPostProcessing.h data).
using StageWall = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageBoundaryChannel;
using StageTotal = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageChannel;
using GroupChannel = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalChannel;
using svmp::Physics::formulations::navier_stokes::free_surface::functionalGroupCoverageTexts;
using svmp::Physics::test::rowHolds;
using svmp::Physics::test::rowValue;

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

// What the certificate of a static-capillary probe recorded in its report,
// read through the certificate.
const svmp::FE::analysis::ConstraintRangeReport& probeRecord(
    const StaticCapillaryPressureCertificate& probe)
{
  return probe.certificate->record(probe.report);
}

using MaintenanceConfiguration = application::core::
    ResolvedLevelSetMaintenanceCompatibilityConfiguration;

LevelSetMaintenanceRequest freezeMaintenanceConfiguration(
    MaintenanceConfiguration configuration)
{
  return LevelSetMaintenanceRequest(
      std::make_shared<const MaintenanceConfiguration>(std::move(configuration)));
}

template <typename Configure>
LevelSetMaintenanceRequest withMaintenanceConfiguration(
    const LevelSetMaintenanceRequest& request, Configure configure)
{
  auto configuration = *request.configuration;
  configure(configuration);
  auto result = freezeMaintenanceConfiguration(std::move(configuration));
  result.runtime = request.runtime;
  return result;
}

std::vector<LevelSetMaintenanceRequest> legacyMaintenanceRequestsForTest(
    const Parameters& parameters)
{
  const auto active_requests = activeCutVolumeRequests(parameters);
  std::vector<LevelSetMaintenanceRequest> requests;
  for (const auto* equation : parameters.equation_parameters) {
    if (equation == nullptr) {
      continue;
    }
    const auto input = application::translators::EquationTranslator::
        snapshotLegacyLevelSetMaintenanceInput(*equation);
    // A level-set equation is maintained from the keys of its equation
    // element, as the translator resolves them.
    std::shared_ptr<application::core::ResolvedLevelSetEquationConfiguration>
        installation;
    const auto type = normalized_token(input.equation_type);
    if (type == "levelset" || type == "levelsettransport") {
      namespace parsing = application::translators::level_set::configuration;
      installation = std::make_shared<
          application::core::ResolvedLevelSetEquationConfiguration>();
      installation->equation_keys =
          parsing::resolveLevelSetEquationKeys(
              parsing::levelSetEquationInput(*equation))
              .value;
    }
    const auto configuration = application::core::
        resolveLegacyLevelSetMaintenanceConfiguration(input, active_requests,
                                                      installation);
    if (configuration) {
      requests.emplace_back(*configuration);
    }
  }
  return requests;
}

namespace channel_ns =
    svmp::Physics::formulations::navier_stokes;

class MpiWorkflowScopedEnvVar {
public:
  MpiWorkflowScopedEnvVar(const char* key,
                          std::optional<std::string> value)
      : key_(key)
  {
    if (const char* old = std::getenv(key)) {
      original_ = std::string(old);
    }
    set(std::move(value));
  }

  ~MpiWorkflowScopedEnvVar() { set(original_); }

private:
  void set(const std::optional<std::string>& value) const
  {
    if (value.has_value()) {
      ::setenv(key_, value->c_str(), 1);
    } else {
      ::unsetenv(key_);
    }
  }

  const char* key_;
  std::optional<std::string> original_{};
};

constexpr int kCellCount = 8;
constexpr svmp::label_t kHorizontalWall = 4242;
constexpr svmp::label_t kLeftOnlyWall = 5101;
constexpr svmp::label_t kLeftOnlyExtraWall = 5102;
constexpr svmp::label_t kRightOnlyWall = 5201;

class MpiWorkflowScaledMassKernel final
    : public svmp::FE::assembly::AssemblyKernel {
public:
  MpiWorkflowScaledMassKernel(svmp::FE::Real matrix_scale,
                              svmp::FE::Real vector_scale)
      : matrix_scale_(matrix_scale),
        vector_scale_(vector_scale)
  {
  }

  [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData()
      const override
  {
    using svmp::FE::assembly::RequiredData;
    return RequiredData::BasisValues |
           RequiredData::IntegrationWeights;
  }

  [[nodiscard]] bool hasStateIndependentMatrix()
      const noexcept override
  {
    return true;
  }

  void computeCell(
      const svmp::FE::assembly::AssemblyContext& context,
      svmp::FE::assembly::KernelOutput& output) override
  {
    const auto test_dofs = context.numTestDofs();
    const auto trial_dofs = context.numTrialDofs();
    const bool want_matrix = output.has_matrix;
    const bool want_vector = output.has_vector;
    output.reserve(
        test_dofs,
        trial_dofs,
        want_matrix,
        want_vector);

    for (svmp::FE::LocalIndex q = 0;
         q < context.numQuadraturePoints();
         ++q) {
      const auto weight = context.integrationWeight(q);
      for (svmp::FE::LocalIndex i = 0; i < test_dofs; ++i) {
        const auto test_value = context.basisValue(i, q);
        if (want_vector) {
          output.vectorEntry(i) +=
              vector_scale_ * weight * test_value;
        }
        if (!want_matrix) {
          continue;
        }
        for (svmp::FE::LocalIndex j = 0;
             j < trial_dofs;
             ++j) {
          output.matrixEntry(i, j) +=
              matrix_scale_ * weight * test_value *
              context.trialBasisValue(j, q);
        }
      }
    }
  }

  [[nodiscard]] std::string name() const override
  {
    return "MpiWorkflowScaledMassKernel";
  }

private:
  svmp::FE::Real matrix_scale_{0.0};
  svmp::FE::Real vector_scale_{0.0};
};

void installMpiWorkflowExactConstantPressureCertificate(
    svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId velocity,
    svmp::FE::FieldId pressure)
{
  constexpr std::array<const char*, 6> diagnostic_operators{
      "equations_diagnostic_ns_free_surface_pressure_virtual_work",
      "equations_diagnostic_ns_free_surface_surface_energy_virtual_work",
      "equations_diagnostic_ns_free_surface_gravitational_potential_virtual_work",
      "equations_diagnostic_ns_free_surface_physical_potential_virtual_work",
      "equations_diagnostic_ns_free_surface_pressure_representability_load_virtual_work",
      "equations_diagnostic_ns_free_surface_conservative_balance",
  };
  constexpr std::array<svmp::FE::Real, 6> vector_scales{
      -2.0, 2.0, 0.0, 2.0, 2.0, 0.0};
  for (std::size_t i = 0u;
       i < diagnostic_operators.size();
       ++i) {
    system.addOperator(diagnostic_operators[i]);
    system.addCellKernel(
        diagnostic_operators[i],
        velocity,
        velocity,
        std::make_shared<MpiWorkflowScaledMassKernel>(
            /*matrix_scale=*/0.0,
            vector_scales[i]));
  }

  constexpr const char* pair_operator =
      "equations_diagnostic_ns_free_surface_pressure_representability_pair";
  system.addOperator(pair_operator);
  // Declared as a formulation declares the certificate's operators.
  constexpr const char* set = "workflow_constraint_range";
  auto& registry = svmp::FE::systems::diagnosticRegistry(system);
  registry.declareSet(set, {});
  const auto handle = [&](const char* tag) { return registry.handle(set, tag); };
  registry.declare(
      set,
      svmp::FE::analysis::ConstraintRangeDeclaration{
          .primary_field = velocity,
          .constraint_field = pressure,
          .constraint_work = handle(diagnostic_operators[0]),
          .potential_work_parts = {handle(diagnostic_operators[1]),
                                   handle(diagnostic_operators[2])},
          .potential_work = handle(diagnostic_operators[3]),
          .load = handle(diagnostic_operators[4]),
          .balance = handle(diagnostic_operators[5]),
          .pair = handle(pair_operator)});
  system.addCellKernel(
      pair_operator,
      velocity,
      pressure,
      std::make_shared<MpiWorkflowScaledMassKernel>(
          /*matrix_scale=*/1.0,
          /*vector_scale=*/0.0));
  system.addCellKernel(
      pair_operator,
      pressure,
      velocity,
      std::make_shared<MpiWorkflowScaledMassKernel>(
          /*matrix_scale=*/1.0,
          /*vector_scale=*/0.0));
}

void labelHorizontalWalls(svmp::Mesh& mesh)
{
  auto& local_mesh = mesh.local_mesh();
  for (const auto face : local_mesh.boundary_faces()) {
    const auto normal = local_mesh.face_normal(face);
    if (std::abs(normal[1]) > 0.9 * std::abs(normal[0])) {
      mesh.set_boundary_label(face, kHorizontalWall);
    }
  }
}

struct QuadStripArrays {
  std::vector<svmp::real_t> coordinates;
  std::vector<svmp::offset_t> offsets;
  std::vector<svmp::index_t> connectivity;
  std::vector<svmp::CellShape> shapes;
};

[[nodiscard]] svmp::index_t stripVertex(int x_plane, int y)
{
  return static_cast<svmp::index_t>(2 * x_plane + y);
}

[[nodiscard]] QuadStripArrays makeQuadStripArrays()
{
  QuadStripArrays arrays;
  arrays.coordinates.reserve(
      static_cast<std::size_t>(2 * (kCellCount + 1)) * 2u);
  for (int x = 0; x <= kCellCount; ++x) {
    for (int y = 0; y <= 1; ++y) {
      arrays.coordinates.push_back(static_cast<svmp::real_t>(x));
      arrays.coordinates.push_back(static_cast<svmp::real_t>(y));
    }
  }

  arrays.offsets.assign(static_cast<std::size_t>(kCellCount) + 1u, 0);
  arrays.connectivity.reserve(static_cast<std::size_t>(kCellCount) * 4u);
  svmp::CellShape quad{};
  quad.family = svmp::CellFamily::Quad;
  quad.num_corners = 4;
  quad.order = 1;
  arrays.shapes.assign(static_cast<std::size_t>(kCellCount), quad);
  for (int cell = 0; cell < kCellCount; ++cell) {
    arrays.connectivity.push_back(stripVertex(cell, 0));
    arrays.connectivity.push_back(stripVertex(cell + 1, 0));
    arrays.connectivity.push_back(stripVertex(cell + 1, 1));
    arrays.connectivity.push_back(stripVertex(cell, 1));
    arrays.offsets[static_cast<std::size_t>(cell) + 1u] =
        static_cast<svmp::offset_t>(arrays.connectivity.size());
  }
  return arrays;
}

#ifdef MESH_HAS_VTK
constexpr svmp::gid_t kTranslatorVertexGidBase = 7000;
constexpr svmp::gid_t kTranslatorCellGidBase = 8000;

[[nodiscard]] double translatorPhiValue(svmp::gid_t gid)
{
  return -0.75 +
         0.125 * static_cast<double>(gid - kTranslatorVertexGidBase);
}

[[nodiscard]] double translatorPressureValue(svmp::gid_t gid)
{
  return 100.0 +
         2.5 * static_cast<double>(gid - kTranslatorVertexGidBase);
}

void writeMeshTranslatorGhostLayerFixture(
    const std::filesystem::path& volume_path,
    const std::filesystem::path& bottom_face_path)
{
  const auto arrays = makeQuadStripArrays();
  svmp::MeshBase volume;
  volume.build_from_arrays(/*spatial_dim=*/2,
                           arrays.coordinates,
                           arrays.offsets,
                           arrays.connectivity,
                           arrays.shapes);

  std::vector<svmp::gid_t> vertex_gids(volume.n_vertices());
  for (std::size_t vertex = 0; vertex < volume.n_vertices(); ++vertex) {
    vertex_gids[vertex] =
        kTranslatorVertexGidBase + static_cast<svmp::gid_t>(vertex);
  }
  std::vector<svmp::gid_t> cell_gids(volume.n_cells());
  for (std::size_t cell = 0; cell < volume.n_cells(); ++cell) {
    cell_gids[cell] =
        kTranslatorCellGidBase + static_cast<svmp::gid_t>(cell);
  }
  volume.set_vertex_gids(std::move(vertex_gids));
  volume.set_cell_gids(std::move(cell_gids));

  // These deliberately have no FieldDescriptor.  The SPHERIC Test 05 decks
  // carry the same descriptorless VTU point arrays, and the halo builder must
  // preserve their values on vertices introduced only by a ghost cell.
  const auto phi_handle = volume.attach_field(
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  const auto pressure_handle = volume.attach_field(
      svmp::EntityKind::Vertex,
      "Pressure",
      svmp::FieldScalarType::Float64,
      1);
  const auto node_id_handle = volume.attach_field(
      svmp::EntityKind::Vertex,
      "GlobalNodeID",
      svmp::FieldScalarType::Int32,
      1);
  auto* phi = volume.field_data_as<double>(phi_handle);
  auto* pressure = volume.field_data_as<double>(pressure_handle);
  auto* node_ids = volume.field_data_as<std::int32_t>(node_id_handle);
  const auto& gids = volume.vertex_gids();
  for (std::size_t vertex = 0; vertex < volume.n_vertices(); ++vertex) {
    phi[vertex] = translatorPhiValue(gids[vertex]);
    pressure[vertex] = translatorPressureValue(gids[vertex]);
    node_ids[vertex] = static_cast<std::int32_t>(gids[vertex]);
  }
  // Match the checked-in SPHERIC VTU convention: GlobalNodeID is a regular
  // point-data array rather than VTK's designated GlobalIds array.  The VTK
  // reader must use it for mesh numbering and still retain it as a field.
  volume.set_vertex_gids({});
  volume.finalize();

  svmp::MeshIOOptions volume_options{};
  volume_options.path = volume_path.string();
  volume_options.format = "vtu";
  volume_options.kv["codim1_topology"] = "none";
  volume_options.kv["edge_topology"] = "false";
  svmp::VTKWriter::write(volume, volume_options);

  svmp::MeshBase bottom_face;
  std::vector<svmp::real_t> face_coordinates;
  face_coordinates.reserve(static_cast<std::size_t>(kCellCount + 1) * 2u);
  std::vector<svmp::gid_t> face_vertex_gids;
  face_vertex_gids.reserve(static_cast<std::size_t>(kCellCount + 1));
  for (int x = 0; x <= kCellCount; ++x) {
    face_coordinates.push_back(static_cast<svmp::real_t>(x));
    face_coordinates.push_back(0.0);
    face_vertex_gids.push_back(
        kTranslatorVertexGidBase +
        static_cast<svmp::gid_t>(stripVertex(x, 0)));
  }

  std::vector<svmp::offset_t> face_offsets(
      static_cast<std::size_t>(kCellCount) + 1u,
      0);
  std::vector<svmp::index_t> face_connectivity;
  face_connectivity.reserve(static_cast<std::size_t>(kCellCount) * 2u);
  svmp::CellShape line{};
  line.family = svmp::CellFamily::Line;
  line.num_corners = 2;
  line.order = 1;
  std::vector<svmp::CellShape> face_shapes(
      static_cast<std::size_t>(kCellCount),
      line);
  for (int cell = 0; cell < kCellCount; ++cell) {
    face_connectivity.push_back(static_cast<svmp::index_t>(cell));
    face_connectivity.push_back(static_cast<svmp::index_t>(cell + 1));
    face_offsets[static_cast<std::size_t>(cell) + 1u] =
        static_cast<svmp::offset_t>(face_connectivity.size());
  }
  bottom_face.build_from_arrays(/*spatial_dim=*/2,
                                std::move(face_coordinates),
                                std::move(face_offsets),
                                std::move(face_connectivity),
                                std::move(face_shapes));
  bottom_face.set_vertex_gids(std::move(face_vertex_gids));
  const auto face_node_id_handle = bottom_face.attach_field(
      svmp::EntityKind::Vertex,
      "GlobalNodeID",
      svmp::FieldScalarType::Int32,
      1);
  auto* face_node_ids =
      bottom_face.field_data_as<std::int32_t>(face_node_id_handle);
  const auto& bottom_gids = bottom_face.vertex_gids();
  for (std::size_t vertex = 0; vertex < bottom_face.n_vertices(); ++vertex) {
    face_node_ids[vertex] =
        static_cast<std::int32_t>(bottom_gids[vertex]);
  }
  bottom_face.set_vertex_gids({});
  bottom_face.finalize();

  svmp::MeshIOOptions face_options{};
  face_options.path = bottom_face_path.string();
  face_options.format = "vtp";
  face_options.kv["codim1_topology"] = "none";
  face_options.kv["edge_topology"] = "false";
  svmp::VTKWriter::write(bottom_face, face_options);
}
#endif

[[nodiscard]] std::shared_ptr<svmp::Mesh> makeSerialQuadStrip()
{
  const auto arrays = makeQuadStripArrays();
  auto base = std::make_shared<svmp::MeshBase>();
  base->build_from_arrays(/*spatial_dim=*/2,
                          arrays.coordinates,
                          arrays.offsets,
                          arrays.connectivity,
                          arrays.shapes);
  std::vector<svmp::gid_t> vertex_gids(base->n_vertices(), 0);
  for (std::size_t vertex = 0; vertex < vertex_gids.size(); ++vertex) {
    vertex_gids[vertex] = static_cast<svmp::gid_t>(vertex);
  }
  std::vector<svmp::gid_t> cell_gids(base->n_cells(), 0);
  for (std::size_t cell = 0; cell < cell_gids.size(); ++cell) {
    cell_gids[cell] = static_cast<svmp::gid_t>(cell);
  }
  base->set_vertex_gids(std::move(vertex_gids));
  base->set_cell_gids(std::move(cell_gids));
  base->finalize();
  auto mesh =
      svmp::create_mesh(std::move(base), svmp::MeshComm(MPI_COMM_SELF));
  labelHorizontalWalls(*mesh);
  return mesh;
}

[[nodiscard]] std::shared_ptr<svmp::Mesh> makePartitionedQuadStrip()
{
  const auto arrays = makeQuadStripArrays();
  auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  mesh->build_from_arrays_global_and_partition(
      /*spatial_dim=*/2,
      arrays.coordinates,
      arrays.offsets,
      arrays.connectivity,
      arrays.shapes,
      svmp::PartitionHint::Cells,
      /*ghost_layers=*/1,
      {{"partition_method", "block"}});
  labelHorizontalWalls(*mesh);
  return mesh;
}

[[nodiscard]] std::shared_ptr<svmp::Mesh>
makePartitionedFlatCapillaryFanMesh(int normal_axis)
{
  if (normal_axis != 0 && normal_axis != 1) {
    throw std::invalid_argument(
        "flat capillary fan normal axis must be zero or one");
  }

  std::vector<svmp::real_t> coordinates{
      0.0, 0.0,
      3.0, 0.0,
      3.0, 1.0,
      0.0, 1.0,
      1.5, 0.25,
  };
  if (normal_axis == 0) {
    for (std::size_t vertex = 0u;
         vertex < coordinates.size() / 2u;
         ++vertex) {
      const auto x = coordinates[2u * vertex];
      const auto y = coordinates[2u * vertex + 1u];
      coordinates[2u * vertex] = y;
      coordinates[2u * vertex + 1u] = 3.0 - x;
    }
  }
  const std::vector<svmp::offset_t> offsets{0, 3, 6, 9, 12};
  const std::vector<svmp::index_t> connectivity{
      0, 1, 4,
      1, 2, 4,
      2, 3, 4,
      3, 0, 4,
  };
  svmp::CellShape triangle{};
  triangle.family = svmp::CellFamily::Triangle;
  triangle.num_corners = 3;
  triangle.order = 1;
  const std::vector<svmp::CellShape> shapes(4u, triangle);

  auto mesh = std::make_shared<svmp::Mesh>(
      svmp::MeshComm(MPI_COMM_WORLD));
  mesh->build_from_arrays_global_and_partition(
      /*spatial_dim=*/2,
      coordinates,
      offsets,
      connectivity,
      shapes,
      svmp::PartitionHint::Cells,
      /*ghost_layers=*/1,
      {{"partition_method", "block"}});
  return mesh;
}

[[nodiscard]] std::shared_ptr<svmp::Mesh>
makePartitionedHydrostaticPressureMesh(
    int normal_axis,
    bool column_major_cells,
    bool reverse_vertex_numbering,
    bool reverse_cell_order = false,
    int ghost_layers = 1)
{
  if (normal_axis != 0 && normal_axis != 1) {
    throw std::invalid_argument(
        "hydrostatic pressure mesh normal axis must be zero or one");
  }

  constexpr std::size_t columns = 5u;
  const std::array<std::array<svmp::real_t, columns>, 5> x_rows{{
      {{0.0, 0.75, 1.50, 2.25, 3.0}},
      {{0.0, 0.68, 1.47, 2.29, 3.0}},
      {{0.0, 0.81, 1.55, 2.18, 3.0}},
      {{0.0, 0.72, 1.42, 2.33, 3.0}},
      {{0.0, 0.75, 1.50, 2.25, 3.0}},
  }};
  constexpr std::array<svmp::real_t, 5> y_rows{{
      0.0, 0.2, 0.4, 0.7, 1.0}};

  std::vector<svmp::real_t> coordinates;
  coordinates.reserve(2u * columns * y_rows.size());
  for (std::size_t row = 0u; row < y_rows.size(); ++row) {
    for (std::size_t column = 0u; column < columns; ++column) {
      coordinates.push_back(x_rows[row][column]);
      coordinates.push_back(y_rows[row]);
    }
  }
  if (normal_axis == 0) {
    for (std::size_t vertex = 0u;
         vertex < coordinates.size() / 2u;
         ++vertex) {
      const auto tangent_coordinate = coordinates[2u * vertex];
      const auto normal_coordinate = coordinates[2u * vertex + 1u];
      coordinates[2u * vertex] = normal_coordinate;
      coordinates[2u * vertex + 1u] = 3.0 - tangent_coordinate;
    }
  }

  const auto vertex_count = coordinates.size() / 2u;
  if (reverse_vertex_numbering) {
    std::vector<svmp::real_t> reversed_coordinates(coordinates.size());
    for (std::size_t old_vertex = 0u;
         old_vertex < vertex_count;
         ++old_vertex) {
      const auto new_vertex = vertex_count - 1u - old_vertex;
      for (std::size_t component = 0u; component < 2u; ++component) {
        reversed_coordinates[2u * new_vertex + component] =
            coordinates[2u * old_vertex + component];
      }
    }
    coordinates = std::move(reversed_coordinates);
  }

  std::vector<svmp::offset_t> offsets{0};
  std::vector<svmp::index_t> connectivity;
  std::vector<svmp::CellShape> shapes;
  svmp::CellShape triangle{};
  triangle.family = svmp::CellFamily::Triangle;
  triangle.num_corners = 3;
  triangle.order = 1;
  const auto vertex_index = [&](std::size_t row, std::size_t column) {
    auto vertex = row * columns + column;
    if (reverse_vertex_numbering) {
      vertex = vertex_count - 1u - vertex;
    }
    return static_cast<svmp::index_t>(vertex);
  };
  const auto append_triangle = [&](svmp::index_t first,
                                   svmp::index_t second,
                                   svmp::index_t third) {
    connectivity.insert(connectivity.end(), {first, second, third});
    offsets.push_back(static_cast<svmp::offset_t>(connectivity.size()));
    shapes.push_back(triangle);
  };
  const auto append_quad = [&](std::size_t row, std::size_t column) {
    const auto lower_left = vertex_index(row, column);
    const auto lower_right = vertex_index(row, column + 1u);
    const auto upper_left = vertex_index(row + 1u, column);
    const auto upper_right = vertex_index(row + 1u, column + 1u);
    if ((row + column) % 2u == 0u) {
      append_triangle(lower_left, lower_right, upper_right);
      append_triangle(lower_left, upper_right, upper_left);
    } else {
      append_triangle(lower_left, lower_right, upper_left);
      append_triangle(lower_right, upper_right, upper_left);
    }
  };
  if (column_major_cells) {
    for (std::size_t column = 0u; column + 1u < columns; ++column) {
      for (std::size_t row = 0u; row + 1u < y_rows.size(); ++row) {
        append_quad(row, column);
      }
    }
  } else {
    for (std::size_t row = 0u; row + 1u < y_rows.size(); ++row) {
      for (std::size_t column = 0u; column + 1u < columns; ++column) {
        append_quad(row, column);
      }
    }
  }
  if (reverse_cell_order) {
    const auto cell_count = shapes.size();
    std::vector<svmp::index_t> reversed_connectivity;
    reversed_connectivity.reserve(connectivity.size());
    for (std::size_t reverse_index = 0u;
         reverse_index < cell_count;
         ++reverse_index) {
      const auto cell = cell_count - 1u - reverse_index;
      reversed_connectivity.insert(
          reversed_connectivity.end(),
          connectivity.begin() +
              static_cast<std::ptrdiff_t>(3u * cell),
          connectivity.begin() +
              static_cast<std::ptrdiff_t>(3u * (cell + 1u)));
    }
    connectivity = std::move(reversed_connectivity);
  }

  auto mesh = std::make_shared<svmp::Mesh>(
      svmp::MeshComm(MPI_COMM_WORLD));
  mesh->build_from_arrays_global_and_partition(
      /*spatial_dim=*/2,
      coordinates,
      offsets,
      connectivity,
      shapes,
      svmp::PartitionHint::Cells,
      ghost_layers,
      {{"partition_method", "block"}});
  return mesh;
}

[[nodiscard]] std::shared_ptr<svmp::Mesh>
makePartitionedHydrostaticPressureMesh3D(
    int normal_axis,
    bool tangent_major_cells,
    bool reverse_vertex_numbering)
{
  if (normal_axis < 0 || normal_axis >= 3) {
    throw std::invalid_argument(
        "three-dimensional hydrostatic pressure mesh normal axis must be "
        "zero, one, or two");
  }

  constexpr std::array<svmp::real_t, 3> first_tangent_coordinates{{
      0.0, 1.5, 3.0}};
  constexpr std::array<svmp::real_t, 3> second_tangent_coordinates{{
      0.0, 1.0, 2.0}};
  constexpr std::array<svmp::real_t, 5> normal_coordinates{{
      0.0, 0.2, 0.4, 0.7, 1.0}};
  constexpr std::array<std::array<std::size_t, 4>, 6> tetrahedra{{
      {{0, 1, 2, 6}},
      {{0, 2, 3, 6}},
      {{0, 3, 7, 6}},
      {{0, 7, 4, 6}},
      {{0, 4, 5, 6}},
      {{0, 5, 1, 6}},
  }};

  const int first_tangent_axis = (normal_axis + 1) % 3;
  const int second_tangent_axis = (normal_axis + 2) % 3;
  const auto unnumbered_vertex_index =
      [&](std::size_t first_tangent,
          std::size_t second_tangent,
          std::size_t normal) {
        return first_tangent +
               first_tangent_coordinates.size() *
                   (second_tangent +
                    second_tangent_coordinates.size() * normal);
      };
  const auto vertex_count =
      first_tangent_coordinates.size() *
      second_tangent_coordinates.size() * normal_coordinates.size();
  const auto vertex_index = [&](std::size_t first_tangent,
                                std::size_t second_tangent,
                                std::size_t normal) {
    auto vertex = unnumbered_vertex_index(
        first_tangent, second_tangent, normal);
    if (reverse_vertex_numbering) {
      vertex = vertex_count - 1u - vertex;
    }
    return static_cast<svmp::index_t>(vertex);
  };

  std::vector<svmp::real_t> coordinates(3u * vertex_count, 0.0);
  for (std::size_t normal = 0u;
       normal < normal_coordinates.size();
       ++normal) {
    for (std::size_t second_tangent = 0u;
         second_tangent < second_tangent_coordinates.size();
         ++second_tangent) {
      for (std::size_t first_tangent = 0u;
           first_tangent < first_tangent_coordinates.size();
           ++first_tangent) {
        auto first_tangent_coordinate =
            first_tangent_coordinates[first_tangent];
        auto second_tangent_coordinate =
            second_tangent_coordinates[second_tangent];
        if (first_tangent > 0u &&
            first_tangent + 1u < first_tangent_coordinates.size()) {
          const auto phase = static_cast<int>(
              (3u * normal + 2u * second_tangent + first_tangent) % 5u) -
                             2;
          first_tangent_coordinate +=
              svmp::real_t{0.035} * static_cast<svmp::real_t>(phase);
        }
        if (second_tangent > 0u &&
            second_tangent + 1u < second_tangent_coordinates.size()) {
          const auto phase = static_cast<int>(
              (2u * normal + first_tangent + second_tangent) % 5u) -
                             2;
          second_tangent_coordinate +=
              svmp::real_t{0.04} * static_cast<svmp::real_t>(phase);
        }
        std::array<svmp::real_t, 3> point{};
        point[static_cast<std::size_t>(normal_axis)] =
            normal_coordinates[normal];
        point[static_cast<std::size_t>(first_tangent_axis)] =
            first_tangent_coordinate;
        point[static_cast<std::size_t>(second_tangent_axis)] =
            second_tangent_coordinate;
        const auto vertex = static_cast<std::size_t>(
            vertex_index(first_tangent, second_tangent, normal));
        for (std::size_t component = 0u; component < 3u; ++component) {
          coordinates[3u * vertex + component] = point[component];
        }
      }
    }
  }

  std::vector<svmp::offset_t> offsets{0};
  std::vector<svmp::index_t> connectivity;
  std::vector<svmp::CellShape> shapes;
  const auto append_hexahedron =
      [&](std::size_t first_tangent,
          std::size_t second_tangent,
          std::size_t normal) {
        const std::array<svmp::index_t, 8> nodes{{
            vertex_index(first_tangent, second_tangent, normal),
            vertex_index(first_tangent + 1u, second_tangent, normal),
            vertex_index(
                first_tangent + 1u, second_tangent + 1u, normal),
            vertex_index(first_tangent, second_tangent + 1u, normal),
            vertex_index(first_tangent, second_tangent, normal + 1u),
            vertex_index(
                first_tangent + 1u, second_tangent, normal + 1u),
            vertex_index(first_tangent + 1u,
                         second_tangent + 1u,
                         normal + 1u),
            vertex_index(
                first_tangent, second_tangent + 1u, normal + 1u),
        }};
        for (const auto& tetrahedron : tetrahedra) {
          for (const auto local_vertex : tetrahedron) {
            connectivity.push_back(nodes[local_vertex]);
          }
          offsets.push_back(
              static_cast<svmp::offset_t>(connectivity.size()));
          shapes.push_back(
              svmp::CellShape{svmp::CellFamily::Tetra, 4, 1});
        }
      };
  if (tangent_major_cells) {
    for (std::size_t first_tangent = 0u;
         first_tangent + 1u < first_tangent_coordinates.size();
         ++first_tangent) {
      for (std::size_t second_tangent = 0u;
           second_tangent + 1u < second_tangent_coordinates.size();
           ++second_tangent) {
        for (std::size_t normal = 0u;
             normal + 1u < normal_coordinates.size();
             ++normal) {
          append_hexahedron(first_tangent, second_tangent, normal);
        }
      }
    }
  } else {
    for (std::size_t normal = 0u;
         normal + 1u < normal_coordinates.size();
         ++normal) {
      for (std::size_t second_tangent = 0u;
           second_tangent + 1u < second_tangent_coordinates.size();
           ++second_tangent) {
        for (std::size_t first_tangent = 0u;
             first_tangent + 1u < first_tangent_coordinates.size();
             ++first_tangent) {
          append_hexahedron(first_tangent, second_tangent, normal);
        }
      }
    }
  }

  auto mesh = std::make_shared<svmp::Mesh>(
      svmp::MeshComm(MPI_COMM_WORLD));
  mesh->build_from_arrays_global_and_partition(
      /*spatial_dim=*/3,
      coordinates,
      offsets,
      connectivity,
      shapes,
      svmp::PartitionHint::Cells,
      /*ghost_layers=*/1,
      {{"partition_method", "block"}});
  return mesh;
}

[[nodiscard]] std::shared_ptr<svmp::Mesh>
makePartitionedQuadStripWithRankDisjointWallMarkers()
{
  const auto arrays = makeQuadStripArrays();
  auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  mesh->build_from_arrays_global_and_partition(
      /*spatial_dim=*/2,
      arrays.coordinates,
      arrays.offsets,
      arrays.connectivity,
      arrays.shapes,
      svmp::PartitionHint::Cells,
      /*ghost_layers=*/1,
      {{"partition_method", "block"}});

  auto& local_mesh = mesh->local_mesh();
  for (const auto face : local_mesh.boundary_faces()) {
    const auto center = local_mesh.face_center(face);
    if (std::abs(center[0]) <= 1.0e-12) {
      mesh->set_boundary_label(face, kLeftOnlyWall);
    } else if (std::abs(center[0] - static_cast<double>(kCellCount)) <=
               1.0e-12) {
      mesh->set_boundary_label(face, kRightOnlyWall);
    } else if (std::abs(center[1]) <= 1.0e-12 && center[0] < 1.0) {
      // Rank 0 deliberately owns one more marker than rank 1.  Before the
      // communicator-wide union, this made the collective sequence in the
      // active-cut refresh differ across ranks.
      mesh->set_boundary_label(face, kLeftOnlyExtraWall);
    }
  }
  return mesh;
}

[[nodiscard]] std::unique_ptr<Parameters>
parseMpiWorkflowParametersXml(const char* xml)
{
  tinyxml2::XMLDocument doc;
  const auto status = doc.Parse(xml);
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error(doc.ErrorStr());
  }
  auto* root = doc.FirstChildElement(Parameters::FSI_FILE.c_str());
  if (root == nullptr) {
    throw std::runtime_error("missing root solver element");
  }
  auto params = std::make_unique<Parameters>();
  params->set_equation_values(root);
  return params;
}

/// The setup of an FE system partitioned over MPI_COMM_WORLD in these tests:
/// owner-contiguous numbering with lowest-rank ownership, deterministic
/// assembly with reverse-scattered ghosts, and the backend's row ownership.
[[nodiscard]] svmp::FE::systems::SetupOptions
partitionedWorkflowSetupOptions(int rank, int size)
{
  svmp::FE::systems::SetupOptions setup_options;
  setup_options.assembler_name = "StandardAssembler";
  setup_options.assembly_options.ghost_policy =
      svmp::FE::assembly::GhostPolicy::ReverseScatter;
  setup_options.assembly_options.deterministic = true;
  setup_options.assembly_options.overlap_communication = false;
  setup_options.dof_options.global_numbering =
      svmp::FE::dofs::GlobalNumberingMode::OwnerContiguous;
  setup_options.dof_options.ownership =
      svmp::FE::dofs::OwnershipStrategy::LowestRank;
  setup_options.dof_options.my_rank = rank;
  setup_options.dof_options.world_size = size;
  setup_options.dof_options.mpi_comm = MPI_COMM_WORLD;
  setup_options.use_backend_row_ownership_for_assembly = true;
  setup_options.retain_serial_sparsity = false;
  return setup_options;
}

} // namespace

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ActiveCutTopologyFingerprintIsInvariantToOwnedRuleRedistribution)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP()
        << "This topology-fingerprint fixture requires exactly two ranks.";
  }

  constexpr std::uint64_t request_a = 0x101u;
  constexpr std::uint64_t request_b = 0x202u;
  const std::array<std::uint64_t, 2> request_order =
      rank == 0
          ? std::array<std::uint64_t, 2>{request_a, request_b}
          : std::array<std::uint64_t, 2>{request_b, request_a};
  constexpr std::array<std::uint64_t, 5> global_rules{
      0x1101u, 0x2202u, 0x3303u, 0x4404u, 0x5505u};

  std::vector<std::uint64_t> first_partition;
  if (rank == 0) {
    first_partition = {global_rules[0], global_rules[2], global_rules[4]};
  } else {
    first_partition = {global_rules[1], global_rules[3]};
  }
  const auto comm = svmp::MeshComm(MPI_COMM_WORLD);
  const auto first_fingerprint =
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order, first_partition, comm);
  EXPECT_NE(first_fingerprint, 0u);
  EXPECT_EQ(
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order, global_rules, svmp::MeshComm::self()),
      first_fingerprint);

  std::vector<std::uint64_t> redistributed_partition;
  if (rank == 0) {
    redistributed_partition = {global_rules[3], global_rules[0]};
  } else {
    redistributed_partition = {
        global_rules[4], global_rules[2], global_rules[1]};
  }
  EXPECT_EQ(
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order, redistributed_partition, comm),
      first_fingerprint);

  // Concentrating every owned identity on one rank emulates another valid
  // ownership partition without changing the global semantic topology.
  std::vector<std::uint64_t> concentrated_partition;
  if (rank == 0) {
    concentrated_partition.assign(global_rules.rbegin(), global_rules.rend());
  }
  EXPECT_EQ(
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order, concentrated_partition, comm),
      first_fingerprint);

  auto changed_partition = redistributed_partition;
  if (rank == 0) {
    changed_partition.front() ^= 0x8000000000000000ull;
  }
  EXPECT_NE(
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order, changed_partition, comm),
      first_fingerprint);

  const auto [minimum_fingerprint, maximum_fingerprint] =
      globalMinMaxUint64(first_fingerprint, comm);
  EXPECT_EQ(minimum_fingerprint, maximum_fingerprint);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ActiveCutTopologyFingerprintCoordinatesRankLocalPreparationFailure)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP()
        << "This topology-fingerprint fixture requires exactly two ranks.";
  }

  std::vector<ActiveCutTopologySnapshotBinding> bindings;
  if (rank == 0) {
    bindings.push_back(ActiveCutTopologySnapshotBinding{});
  }
  EXPECT_THROW(
      activeCutContextTopologyFingerprint(
          bindings, svmp::MeshComm(MPI_COMM_WORLD)),
      std::runtime_error);
}

TEST(MeshTranslatorGhostLayersMPI,
     PreservesDescriptorlessFreeSurfaceFieldsAndBoundaryLabels)
{
#ifndef MESH_HAS_VTK
  GTEST_SKIP() << "VTK support is required for MeshTranslator MPI I/O coverage.";
#else
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2)
      << "This MeshTranslator ghost-layer test requires exactly two MPI ranks.";

  long long fixture_stamp = 0;
  if (rank == 0) {
    fixture_stamp = static_cast<long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  }
  MPI_Bcast(&fixture_stamp,
            1,
            MPI_LONG_LONG,
            0,
            MPI_COMM_WORLD);
  const auto fixture_stem =
      std::filesystem::temp_directory_path() /
      ("svmp_mesh_translator_ghost_mpi_" +
       std::to_string(fixture_stamp));
  auto volume_path = fixture_stem;
  volume_path += ".vtu";
  auto bottom_face_path = fixture_stem;
  bottom_face_path += "_wall_bottom.vtp";

  int fixture_written = 1;
  std::string fixture_error;
  if (rank == 0) {
    try {
      writeMeshTranslatorGhostLayerFixture(volume_path, bottom_face_path);
    } catch (const std::exception& error) {
      fixture_written = 0;
      fixture_error = error.what();
    }
  }
  MPI_Bcast(&fixture_written, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (fixture_written == 0) {
    if (rank == 0) {
      ADD_FAILURE() << "Could not write the MeshTranslator MPI fixture: "
                    << fixture_error;
    }
    return;
  }
  MPI_Barrier(MPI_COMM_WORLD);

  MeshParameters parameters;
  parameters.name.set("tank");
  parameters.mesh_file_path.set(volume_path.string());
  parameters.ghost_layers.set("1");
  auto* bottom_face = new FaceParameters();
  bottom_face->name.set("wall_bottom");
  bottom_face->face_file_path.set(bottom_face_path.string());
  parameters.face_parameters.push_back(bottom_face);

  std::shared_ptr<svmp::Mesh> mesh;
  int local_load_ok = 1;
  std::string load_error;
  try {
    mesh = application::translators::MeshTranslator::loadMesh(parameters);
  } catch (const std::exception& error) {
    local_load_ok = 0;
    load_error = error.what();
  }
  int load_ok = 0;
  MPI_Allreduce(&local_load_ok,
                &load_ok,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  if (load_ok == 0) {
    if (local_load_ok == 0) {
      ADD_FAILURE() << "MeshTranslator load failed on rank " << rank << ": "
                    << load_error;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
      std::error_code error;
      std::filesystem::remove(volume_path, error);
      std::filesystem::remove(bottom_face_path, error);
    }
    return;
  }

  auto& local_mesh = mesh->local_mesh();
  const bool local_fields_present =
      local_mesh.has_field(svmp::EntityKind::Vertex, "phi") &&
      local_mesh.has_field(svmp::EntityKind::Vertex, "Pressure") &&
      local_mesh.has_field(svmp::EntityKind::Vertex, "GlobalNodeID");
  int local_fields_present_int = local_fields_present ? 1 : 0;
  int fields_present = 0;
  MPI_Allreduce(&local_fields_present_int,
                &fields_present,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(fields_present, 1)
      << "All D18/D38 free-surface input fields must survive VTU distribution.";
  if (fields_present == 0) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
      std::error_code error;
      std::filesystem::remove(volume_path, error);
      std::filesystem::remove(bottom_face_path, error);
    }
    return;
  }

  const auto phi_handle =
      local_mesh.field_handle(svmp::EntityKind::Vertex, "phi");
  const auto pressure_handle =
      local_mesh.field_handle(svmp::EntityKind::Vertex, "Pressure");
  const auto node_id_handle =
      local_mesh.field_handle(svmp::EntityKind::Vertex, "GlobalNodeID");
  const auto* phi = local_mesh.field_data_as<const double>(phi_handle);
  const auto* pressure =
      local_mesh.field_data_as<const double>(pressure_handle);
  const auto* node_ids =
      local_mesh.field_data_as<const std::int32_t>(node_id_handle);
  const bool local_field_layout_ok =
      local_mesh.field_type(phi_handle) == svmp::FieldScalarType::Float64 &&
      local_mesh.field_components(phi_handle) == 1u &&
      local_mesh.field_type(pressure_handle) ==
          svmp::FieldScalarType::Float64 &&
      local_mesh.field_components(pressure_handle) == 1u &&
      local_mesh.field_type(node_id_handle) ==
          svmp::FieldScalarType::Int32 &&
      local_mesh.field_components(node_id_handle) == 1u && phi != nullptr &&
      pressure != nullptr && node_ids != nullptr;
  int local_field_layout_ok_int = local_field_layout_ok ? 1 : 0;
  int field_layout_ok = 0;
  MPI_Allreduce(&local_field_layout_ok_int,
                &field_layout_ok,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(field_layout_ok, 1)
      << "VTU field scalar types and component counts must remain unchanged.";
  if (field_layout_ok == 0) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
      std::error_code error;
      std::filesystem::remove(volume_path, error);
      std::filesystem::remove(bottom_face_path, error);
    }
    return;
  }

  // VTK arrays do not carry the solver's optional FieldDescriptor.  This
  // confirms the regression really exercises the previously omitted
  // descriptorless-field path rather than a registered solver field.
  EXPECT_EQ(local_mesh.field_descriptor(phi_handle), nullptr);
  EXPECT_EQ(local_mesh.field_descriptor(pressure_handle), nullptr);
  EXPECT_EQ(local_mesh.field_descriptor(node_id_handle), nullptr);

  EXPECT_GT(mesh->n_ghost_cells(), 0u);
  EXPECT_GT(mesh->n_ghost_vertices(), 0u);
  const auto& vertex_gids = mesh->vertex_gids();
  EXPECT_EQ(vertex_gids.size(), mesh->n_vertices());
  int local_checked_ghost_vertices = 0;
  if (vertex_gids.size() == mesh->n_vertices()) {
    for (svmp::index_t vertex = 0;
         vertex < static_cast<svmp::index_t>(mesh->n_vertices());
         ++vertex) {
      if (!mesh->is_ghost_vertex(vertex)) {
        continue;
      }
      ++local_checked_ghost_vertices;
      const auto gid = vertex_gids[static_cast<std::size_t>(vertex)];
      EXPECT_NE(mesh->owner_rank_vertex(vertex), rank)
          << "rank=" << rank << " gid=" << gid;
      EXPECT_GE(mesh->owner_rank_vertex(vertex), 0)
          << "rank=" << rank << " gid=" << gid;
      EXPECT_NEAR(phi[static_cast<std::size_t>(vertex)],
                  translatorPhiValue(gid),
                  1.0e-12)
          << "rank=" << rank << " ghost gid=" << gid;
      EXPECT_NEAR(pressure[static_cast<std::size_t>(vertex)],
                  translatorPressureValue(gid),
                  1.0e-12)
          << "rank=" << rank << " ghost gid=" << gid;
      EXPECT_EQ(node_ids[static_cast<std::size_t>(vertex)],
                static_cast<std::int32_t>(gid))
          << "rank=" << rank << " ghost gid=" << gid;
    }
  }
  int checked_ghost_vertices = 0;
  MPI_Allreduce(&local_checked_ghost_vertices,
                &checked_ghost_vertices,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_GT(local_checked_ghost_vertices, 0)
      << "Each rank must validate fields on vertices introduced by its halo.";
  EXPECT_GT(checked_ghost_vertices, 0);

  const auto bottom_label = local_mesh.label_from_name("wall_bottom");
  EXPECT_NE(bottom_label, svmp::INVALID_LABEL);
  int local_bottom_faces = 0;
  bool local_bottom_geometry_ok = true;
  bool local_bottom_adjacency_owned = true;
  if (bottom_label != svmp::INVALID_LABEL) {
    const auto labeled_faces = local_mesh.faces_with_label(bottom_label);
    local_bottom_faces = static_cast<int>(labeled_faces.size());
    for (const auto face : labeled_faces) {
      auto [vertices, count] = local_mesh.face_vertices_span(face);
      if (vertices == nullptr || count != 2u) {
        local_bottom_geometry_ok = false;
        continue;
      }
      for (std::size_t i = 0; i < count; ++i) {
        const auto vertex = vertices[i];
        const auto y = local_mesh.X_ref()[
            2u * static_cast<std::size_t>(vertex) + 1u];
        if (std::abs(static_cast<double>(y)) > 1.0e-12) {
          local_bottom_geometry_ok = false;
        }
      }

      const auto adjacent_cells =
          local_mesh.face2cell().at(static_cast<std::size_t>(face));
      const auto cell = adjacent_cells[0] != svmp::INVALID_INDEX
                            ? adjacent_cells[0]
                            : adjacent_cells[1];
      if (cell == svmp::INVALID_INDEX || !mesh->is_owned_cell(cell)) {
        local_bottom_adjacency_owned = false;
      }
    }
  }
  int bottom_faces = 0;
  MPI_Allreduce(&local_bottom_faces,
                &bottom_faces,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(bottom_faces, kCellCount)
      << "Every physical bottom-wall segment must be labeled exactly once.";
  EXPECT_TRUE(local_bottom_geometry_ok);
  EXPECT_TRUE(local_bottom_adjacency_owned)
      << "MPI face reconstruction must attach labels to owned volume cells.";

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::error_code error;
    std::filesystem::remove(volume_path, error);
    std::filesystem::remove(bottom_face_path, error);
  }
#endif
}

TEST(MeshTranslatorGhostLayersMPI,
     OverlappingFaceFilesFailClosedOnEveryRankWithTheGlobalCount)
{
#ifndef MESH_HAS_VTK
  GTEST_SKIP() << "VTK support is required for MeshTranslator MPI I/O coverage.";
#else
  // Decision D35: face files that share boundary faces stop the run on every
  // rank with the same message, whose count sums the rank-local matches; the
  // legacy opt-out keeps the last-listed labeling.
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2)
      << "This MeshTranslator overlap test requires exactly two MPI ranks.";

  long long fixture_stamp = 0;
  if (rank == 0) {
    fixture_stamp = static_cast<long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  }
  MPI_Bcast(&fixture_stamp, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
  const auto fixture_stem =
      std::filesystem::temp_directory_path() /
      ("svmp_mesh_translator_overlap_mpi_" + std::to_string(fixture_stamp));
  auto volume_path = fixture_stem;
  volume_path += ".vtu";
  auto bottom_face_path = fixture_stem;
  bottom_face_path += "_wall_bottom.vtp";

  int fixture_written = 1;
  if (rank == 0) {
    try {
      writeMeshTranslatorGhostLayerFixture(volume_path, bottom_face_path);
    } catch (const std::exception&) {
      fixture_written = 0;
    }
  }
  MPI_Bcast(&fixture_written, 1, MPI_INT, 0, MPI_COMM_WORLD);
  ASSERT_EQ(fixture_written, 1) << "Could not write the MeshTranslator MPI fixture.";
  MPI_Barrier(MPI_COMM_WORLD);

  const auto configure = [&](MeshParameters& parameters) {
    parameters.name.set("tank");
    parameters.mesh_file_path.set(volume_path.string());
    parameters.ghost_layers.set("1");
    for (const auto* name : {"wall_bottom", "wall_bottom_copy"}) {
      auto* face = new FaceParameters();
      face->name.set(name);
      face->face_file_path.set(bottom_face_path.string());
      parameters.face_parameters.push_back(face);
    }
  };

  int local_threw = 0;
  long long local_count = -1;
  {
    MeshParameters parameters;
    configure(parameters);
    try {
      (void)application::translators::MeshTranslator::loadMesh(parameters);
    } catch (const std::runtime_error& error) {
      local_threw = 1;
      const std::string message = error.what();
      const std::string marker = "') share ";
      const auto at = message.find(marker);
      if (at != std::string::npos &&
          message.find("<Add_face name=\"wall_bottom\">") != std::string::npos &&
          message.find("<Add_face name=\"wall_bottom_copy\">") != std::string::npos) {
        local_count = std::stoll(message.substr(at + marker.size()));
      }
    }
  }
  int all_threw = 0;
  MPI_Allreduce(&local_threw, &all_threw, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  long long min_count = 0;
  long long max_count = 0;
  MPI_Allreduce(&local_count, &min_count, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local_count, &max_count, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  EXPECT_EQ(all_threw, 1);
  EXPECT_EQ(min_count, static_cast<long long>(kCellCount));
  EXPECT_EQ(max_count, static_cast<long long>(kCellCount));

  int local_loaded = 0;
  std::size_t local_labeled = 0;
  {
    MeshParameters parameters;
    configure(parameters);
    parameters.allow_overlapping_face_files.set("true");
    testing::internal::CaptureStderr();
    try {
      auto mesh = application::translators::MeshTranslator::loadMesh(parameters);
      local_loaded = mesh ? 1 : 0;
      if (mesh) {
        // Boundary faces are rebuilt on the ranks that own their cells, so
        // the rank-local label counts sum to the global count.
        auto& local_mesh = mesh->local_mesh();
        const auto label = local_mesh.label_from_name("wall_bottom_copy");
        if (label != svmp::INVALID_LABEL) {
          local_labeled = local_mesh.faces_with_label(label).size();
        }
      }
    } catch (const std::exception&) {
      local_loaded = 0;
    }
    (void)testing::internal::GetCapturedStderr();
  }
  int all_loaded = 0;
  MPI_Allreduce(&local_loaded, &all_loaded, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  unsigned long long labeled = 0;
  unsigned long long local_labeled_ull = local_labeled;
  MPI_Allreduce(&local_labeled_ull, &labeled, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(all_loaded, 1);
  EXPECT_EQ(labeled, static_cast<unsigned long long>(kCellCount));

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::error_code error;
    std::filesystem::remove(volume_path, error);
    std::filesystem::remove(bottom_face_path, error);
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ActiveSystemCommunicatorUsesFESystemCommunicator)
{
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  ASSERT_EQ(world_size, 2);

  const auto mesh = makeSerialQuadStrip();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  svmp::FE::systems::FESystem system(mesh);
  system.addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  svmp::FE::systems::SetupOptions setup_options;
  setup_options.dof_options.my_rank = 0;
  setup_options.dof_options.world_size = 1;
  setup_options.dof_options.mpi_comm = MPI_COMM_SELF;
  ASSERT_NO_THROW(system.setup(setup_options));

  const auto active_comm = activeFESystemCommunicator(system);
  EXPECT_EQ(active_comm.size(), 1);
  EXPECT_EQ(active_comm.rank(), 0);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     StaticCapillaryActiveSupportUnionIsCollectiveAndBounded)
{
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  ASSERT_EQ(world_size, 2);

  const svmp::MeshComm comm(MPI_COMM_WORLD);
  const auto gathered = communicatorWideIndexUnion(
      {std::size_t{2}, static_cast<std::size_t>(rank), std::size_t{2}},
      /*upper_bound=*/4u,
      comm,
      "static-capillary MPI test support");
  EXPECT_EQ(
      gathered,
      (std::vector<std::size_t>{0u, 1u, 2u}));

  const std::vector<std::size_t> invalid =
      rank == 1 ? std::vector<std::size_t>{4u}
                : std::vector<std::size_t>{0u};
  EXPECT_THROW(
      (void)communicatorWideIndexUnion(
          invalid,
          /*upper_bound=*/4u,
          comm,
          "static-capillary MPI invalid support"),
      std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     TraceSupportMaskPromotesRemotelyDiscoveredOwnerVertices)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2)
      << "This owner-promotion test requires exactly two MPI ranks.";

  const auto mesh = makePartitionedQuadStrip();
  ASSERT_GT(mesh->n_ghost_vertices(), 0u);
  std::vector<std::uint8_t> trace_support(mesh->n_vertices(), 0u);
  long long selected_gid = -1;

  if (rank == 0) {
    const auto& local_mesh = mesh->local_mesh();
    svmp::index_t remote_owned_cell = svmp::INVALID_INDEX;
    for (svmp::index_t cell = 0; cell < local_mesh.n_cells(); ++cell) {
      if (mesh->owner_rank_cell(cell) == 1) {
        remote_owned_cell = cell;
        break;
      }
    }
    ASSERT_NE(remote_owned_cell, svmp::INVALID_INDEX)
        << "Rank 0 must retain a one-cell ghost owned by rank 1.";
    const std::array<svmp::FE::MeshIndex, 1> cells{{
        static_cast<svmp::FE::MeshIndex>(remote_owned_cell)}};
    ASSERT_GT(markVelocityExtensionTraceSupportCells(
                  *mesh,
                  std::span<const svmp::FE::MeshIndex>(cells),
                  trace_support),
              0u);

    auto [vertices, count] =
        local_mesh.cell_vertices_span(remote_owned_cell);
    ASSERT_NE(vertices, nullptr);
    const auto& gids = mesh->vertex_gids();
    for (std::size_t local = 0; local < count; ++local) {
      const auto vertex = static_cast<std::size_t>(vertices[local]);
      if (mesh->owner_rank_vertex(
              static_cast<svmp::index_t>(vertex)) == 1) {
        selected_gid = static_cast<long long>(gids[vertex]);
        break;
      }
    }
    ASSERT_GE(selected_gid, 0)
        << "The remote-owned ghost cell must contain a rank-1-owned vertex.";
  }
  MPI_Bcast(&selected_gid, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
  ASSERT_GE(selected_gid, 0);

  const auto find_selected_vertex = [&]() -> std::optional<std::size_t> {
    const auto& gids = mesh->vertex_gids();
    const auto found = std::find(
        gids.begin(),
        gids.end(),
        static_cast<svmp::gid_t>(selected_gid));
    if (found == gids.end()) {
      return std::nullopt;
    }
    return static_cast<std::size_t>(
        std::distance(gids.begin(), found));
  };
  const auto selected_vertex = find_selected_vertex();
  ASSERT_TRUE(selected_vertex.has_value());
  if (rank == 1) {
    ASSERT_EQ(trace_support[*selected_vertex], 0u)
        << "The owner must begin unmarked so the test exercises remote discovery.";
  }

  ASSERT_GT(synchronizeVelocityExtensionTraceSupportMask(
                *mesh, svmp::MeshComm(MPI_COMM_WORLD), trace_support),
            0u);
  ASSERT_EQ(trace_support[*selected_vertex], 1u);

  // The owner counts the promoted vertex once in the global trace-support
  // count, so the known set of the extension is the same on every rank.
  int owned_selected = 0;
  if (mesh->owner_rank_vertex(static_cast<svmp::index_t>(*selected_vertex)) ==
      rank) {
    owned_selected = 1;
  }
  int global_owned_selected = 0;
  MPI_Allreduce(&owned_selected,
                &global_owned_selected,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(global_owned_selected, 1);
  if (rank == 1) {
    EXPECT_EQ(owned_selected, 1);
  }
}

// Decision D4: the accepted wall-contact constraint is the identity of the
// accepted contact cell.  Its canonical form is the same on every rank, and
// two identities for one parent cell on one rank fail closed on every rank.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     AcceptedSnapshotWallConstraintsArePartitionInvariantAndConflictsFailClosed)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_GE(size, 2)
      << "This partition-invariance test requires at least two MPI ranks.";

  constexpr int interface_marker = 1721;
  constexpr int wall_marker = 151;
  constexpr std::uint64_t revision = 73u;
  constexpr svmp::FE::GlobalIndex parent = 23;

  svmp::FE::interfaces::LevelSetGeometryRuleRecord record;
  record.role =
      svmp::FE::interfaces::LevelSetGeometryRuleRole::Contact;
  record.retention =
      svmp::FE::interfaces::LevelSetGeometryRetention::Retained;
  record.physical_boundary_marker = wall_marker;
  record.locally_owned = true;
  record.reference_rule.geometric_dimension = 0;
  record.reference_rule.provenance.parent_entity_global_id = parent;
  record.reference_rule.provenance.level_set_snapshot_revision_key =
      revision;
  record.reference_rule.points.resize(1u);
  record.physical_rule.geometric_dimension = 0;
  record.physical_rule.level_set_snapshot_revision_key = revision;
  record.physical_rule.physical_measure = 1.0;
  const auto constraint =
      makeAcceptedSnapshotContactConstraint(record, interface_marker, revision);

  const auto canonical = canonicalizeAcceptedContactConstraints(
      std::vector{constraint, constraint},
      feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD)),
      "MPI wall-constraint duplicate test");
  ASSERT_EQ(canonical.size(), 1u);
  const std::array<double, 4> payload{{
      static_cast<double>(canonical.front().interface_marker),
      static_cast<double>(canonical.front().boundary_marker),
      static_cast<double>(canonical.front().parent_cell_global_id),
      static_cast<double>(canonical.front().geometry_revision),
  }};
  double local_max_difference = 0.0;
  for (const auto value : payload) {
    double minimum = 0.0;
    double maximum = 0.0;
    MPI_Allreduce(&value,
                  &minimum,
                  1,
                  MPI_DOUBLE,
                  MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&value,
                  &maximum,
                  1,
                  MPI_DOUBLE,
                  MPI_MAX,
                  MPI_COMM_WORLD);
    local_max_difference =
        std::max(local_max_difference, std::abs(maximum - minimum));
  }
  EXPECT_DOUBLE_EQ(local_max_difference, 0.0);
  if (rank == 0) {
    ::testing::Test::RecordProperty(
        "application_wall_constraint_mpi_max_difference",
        local_max_difference);
  }

  auto second_wall = constraint;
  second_wall.boundary_marker += 1;
  std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
      rank_local_constraints{constraint};
  if (rank == 0) {
    rank_local_constraints.push_back(second_wall);
  }
  const auto two_walls = canonicalizeAcceptedContactConstraints(
      rank_local_constraints, feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD)),
      "MPI two-wall contact test");
  EXPECT_EQ(two_walls.size(), rank == 0 ? 2u : 1u);
  if (rank == 0) {
    rank_local_constraints.back().geometry_revision += 1;
  }
  EXPECT_THROW(
      (void)canonicalizeAcceptedContactConstraints(
          std::move(rank_local_constraints),
          feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD)),
          "MPI wall-constraint conflict test"),
      std::runtime_error);
}


TEST(ApplicationDriverLevelSetWorkflowsMPI,
     StaticCapillaryPublicationIsCollectiveWithExactSyntheticCertificate)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP()
        << "This static-capillary publication fixture requires two ranks.";
  }

  constexpr int interface_marker = 723;
  auto mesh = makePartitionedQuadStrip();
  ASSERT_GT(mesh->n_ghost_vertices(), 0u);
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(
      svmp::MeshFields::field_data_as<svmp::real_t>(
          mesh->local_mesh(), mesh_field),
      nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto velocity_space =
      svmp::FE::spaces::SpaceFactory::create_vector_h1(
          svmp::FE::ElementType::Quad4,
          /*order=*/1,
          /*components=*/2);
  auto system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "phi",
          .space = scalar_space,
          .components = 1});
  const auto velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "synthetic_velocity",
          .space = velocity_space,
          .components = 2});
  const auto pressure = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "synthetic_pressure",
          .space = scalar_space,
          .components = 1});

  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "mpi_static_capillary_publication",
          "ApplicationDriverLevelSetWorkflowsMPI.StaticCapillaryPublication")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{1.0})
          .select(svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
                      DiscreteEnergyVolumeStationarity,
                  svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
                      PrerequisiteOnly)
          .enable("active_volume_energy")
          .coefficient("density", svmp::FE::Real{1.0})
          .coefficient("gravitational_acceleration",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .coefficient("gravitational_reference_point",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .enable("static_conservative_body_force_complete")
          .build(),
      velocity_space.get(),
      /*dimension=*/2);

  system->addOperator("equations");
  for (const auto field : {phi, velocity, pressure}) {
    system->addCellKernel(
        "equations",
        field,
        field,
        std::make_shared<MpiWorkflowScaledMassKernel>(
            /*matrix_scale=*/1.0,
            /*vector_scale=*/0.0));
  }
  // The full-domain mass pair isolates collective publication mechanics. It
  // is not a physical static-cap or cut-pressure qualification result.
  installMpiWorkflowExactConstantPressureCertificate(
      *system, velocity, pressure);

  ASSERT_NO_THROW(
      system->setup(partitionedWorkflowSetupOptions(rank, size)));
  ASSERT_TRUE(system->dofPermutation());

  const auto solution_size = static_cast<std::size_t>(
      system->dofHandler().getNumDofs());
  std::vector<svmp::FE::Real> local_solution(
      solution_size, 0.0);
  std::vector<svmp::FE::Real> solution(
      solution_size, 0.0);
  const auto& phi_dofs = system->fieldDofHandler(phi);
  const auto* phi_entity_map = phi_dofs.getEntityDofMap();
  ASSERT_NE(phi_entity_map, nullptr);
  const auto phi_offset = system->fieldDofOffset(phi);
  ASSERT_GE(phi_offset, 0);
  const auto& coordinates = mesh->X_ref();
  for (std::size_t vertex = 0u;
       vertex < mesh->n_vertices();
       ++vertex) {
    const auto dofs = phi_entity_map->getVertexDofs(
        static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(dofs.size(), 1u);
    const auto dof = dofs.front();
    ASSERT_GE(dof, 0);
    if (!phi_dofs.getDofMap().isOwnedDof(dof)) {
      continue;
    }
    const auto index = static_cast<std::size_t>(
        phi_offset + dof);
    ASSERT_LT(index, local_solution.size());
    local_solution[index] =
        static_cast<svmp::FE::Real>(
            coordinates[2u * vertex + 1u]) -
        svmp::FE::Real{0.5};
  }
  MPI_Allreduce(
      local_solution.data(),
      solution.data(),
      static_cast<int>(solution.size()),
      MPI_DOUBLE,
      MPI_SUM,
      MPI_COMM_WORLD);

  auto previous = solution;
  auto older = solution;
  const auto velocity_offset =
      system->fieldDofOffset(velocity);
  const auto velocity_count =
      system->fieldDofHandler(velocity).getNumDofs();
  const auto pressure_offset =
      system->fieldDofOffset(pressure);
  const auto pressure_count =
      system->fieldDofHandler(pressure).getNumDofs();
  for (svmp::FE::GlobalIndex i = 0;
       i < phi_dofs.getNumDofs();
       ++i) {
    previous[static_cast<std::size_t>(phi_offset + i)] +=
        svmp::FE::Real{1.0};
    older[static_cast<std::size_t>(phi_offset + i)] +=
        svmp::FE::Real{2.0};
  }
  for (svmp::FE::GlobalIndex i = 0;
       i < velocity_count;
       ++i) {
    previous[
        static_cast<std::size_t>(velocity_offset + i)] =
        svmp::FE::Real{3.0};
    older[
        static_cast<std::size_t>(velocity_offset + i)] =
        svmp::FE::Real{4.0};
  }
  for (svmp::FE::GlobalIndex i = 0;
       i < pressure_count;
       ++i) {
    previous[
        static_cast<std::size_t>(pressure_offset + i)] =
        svmp::FE::Real{5.0};
    older[
        static_cast<std::size_t>(pressure_offset + i)] =
        svmp::FE::Real{6.0};
  }
  const auto previous_velocity_revision =
      collectiveFieldRevision(
          *system,
          velocity,
          previous,
          activeFESystemCommunicator(*system),
          {.slice_outside_state =
               "[svMultiPhysics::Application] MPI previous velocity revision field slice is outside the FE-ordered solution.",
           .divergence =
               svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText});
  auto unrelated_fields_changed = previous;
  for (svmp::FE::GlobalIndex i = 0;
       i < phi_dofs.getNumDofs();
       ++i) {
    unrelated_fields_changed[
        static_cast<std::size_t>(phi_offset + i)] +=
        svmp::FE::Real{7.0};
  }
  for (svmp::FE::GlobalIndex i = 0;
       i < pressure_count;
       ++i) {
    unrelated_fields_changed[
        static_cast<std::size_t>(pressure_offset + i)] +=
        svmp::FE::Real{8.0};
  }
  EXPECT_EQ(
      collectiveFieldRevision(
          *system,
          velocity,
          unrelated_fields_changed,
          activeFESystemCommunicator(*system),
          {.slice_outside_state =
               "[svMultiPhysics::Application] MPI unchanged velocity revision field slice is outside the FE-ordered solution.",
           .divergence =
               svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText}),
      previous_velocity_revision);
  EXPECT_NE(
      collectiveFieldRevision(
          *system,
          velocity,
          older,
          activeFESystemCommunicator(*system),
          {.slice_outside_state =
               "[svMultiPhysics::Application] MPI changed velocity revision field slice is outside the FE-ordered solution.",
           .divergence =
               svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText}),
      previous_velocity_revision);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  sim.backend =
      std::make_unique<svmp::FE::backends::FsilsFactory>(
          /*dofs_per_node=*/4,
          sim.fe_system->dofPermutation(),
          MPI_COMM_WORLD);
  ASSERT_NE(sim.backend, nullptr);
  const auto* distributed_equations =
      sim.fe_system->distributedSparsityIfAvailable("equations");
  ASSERT_NE(distributed_equations, nullptr);
  auto backend_layout_matrix =
      sim.backend->createMatrix(*distributed_equations);
  ASSERT_NE(backend_layout_matrix, nullptr);
  svmp::FE::backends::SolverOptions linear_options;
  linear_options.method =
      svmp::FE::backends::SolverMethod::GMRES;
  linear_options.preconditioner =
      svmp::FE::backends::PreconditionerType::Diagonal;
  linear_options.rel_tol = 1.0e-12;
  linear_options.abs_tol = 1.0e-13;
  linear_options.max_iter = 500;
  sim.linear_solver =
      sim.backend->createLinearSolver(linear_options);
  ASSERT_NE(sim.linear_solver, nullptr);

  auto allocated_history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *sim.backend,
          sim.fe_system->dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/false);
  sim.time_history =
      std::make_unique<
          svmp::FE::timestepping::TimeHistory>(
          std::move(allocated_history));
  sim.time_history->setTime(0.2);
  sim.time_history->setDt(0.1);
  sim.time_history->setPrevDt(0.1);
  scatterFeOrderedSolution(
      sim.time_history->u(), solution);
  scatterFeOrderedSolution(
      sim.time_history->uPrev(), previous);
  scatterFeOrderedSolution(
      sim.time_history->uPrev2(), older);
  const auto owned_rows =
      sim.time_history->u().ownedGlobalRows();
  ASSERT_FALSE(owned_rows.empty());
  EXPECT_LT(owned_rows.size(), solution_size);
  const auto local_owned_row_count =
      static_cast<unsigned long long>(owned_rows.size());
  unsigned long long global_owned_row_count = 0u;
  ASSERT_EQ(
      MPI_Allreduce(&local_owned_row_count,
                    &global_owned_row_count,
                    1,
                    MPI_UNSIGNED_LONG_LONG,
                    MPI_SUM,
                    MPI_COMM_WORLD),
      MPI_SUCCESS);
  EXPECT_EQ(global_owned_row_count,
            static_cast<unsigned long long>(solution_size));

  auto params = parseMpiWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_projected_gradient_tolerance>1.0e100</Static_capillary_projected_gradient_tolerance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>mpi_static_capillary_publication</Generated_interface_domain_id>
      <Interface_marker>723</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle
      lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto initial_report =
      refreshActiveCutIntegrationContextCached(
          sim,
          *params,
          sim.time_history->u(),
          lifecycle,
          refresh_cache,
          "application-driver-mpi-static-capillary-publication-initial");
  ASSERT_TRUE(initial_report.refreshed);
  ASSERT_NE(initial_report.topology_key, 0u);

  const auto expected_pressure_certificate =
      evaluateStaticCapillaryPressureCertificate(
          sim,
          solution,
          effectiveStaticCapillaryEquilibriumOptions(requests.front()),
          /*initialize_compatible_pressure=*/true);
  ASSERT_TRUE(
      probeRecord(expected_pressure_certificate).initializer.passed)
      << probeRecord(expected_pressure_certificate).initializer.reason;
  const auto& expected_solution =
      expected_pressure_certificate.certified_solution;
  ASSERT_EQ(expected_solution.size(), solution.size());
  svmp::FE::Real maximum_pressure_update = 0.0;
  for (svmp::FE::GlobalIndex i = 0; i < pressure_count; ++i) {
    const auto index = static_cast<std::size_t>(pressure_offset + i);
    maximum_pressure_update =
        std::max(maximum_pressure_update,
                 std::abs(expected_solution[index] - solution[index]));
  }
  EXPECT_GT(maximum_pressure_update, svmp::FE::Real{0.0});

  bool initialized = false;
  ASSERT_NO_THROW(
      initialized =
          initializeDiscreteStaticCapillaryEquilibrium(
              sim,
              *params,
              requests,
              lifecycle,
              refresh_cache));
  ASSERT_TRUE(initialized);
  ASSERT_TRUE(
      requests.front().runtime.static_capillary_equilibrium_initialized);
  EXPECT_NEAR(
      effectiveStaticCapillaryEquilibriumOptions(requests.front())
          .target_active_measure,
      4.0,
      1.0e-12);
  EXPECT_FALSE(
      sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());

  auto expected_previous = previous;
  auto expected_older = older;
  std::copy(
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_dofs.getNumDofs()),
      expected_previous.begin() +
          static_cast<std::ptrdiff_t>(phi_offset));
  std::copy(
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_dofs.getNumDofs()),
      expected_older.begin() +
          static_cast<std::ptrdiff_t>(phi_offset));
  std::copy(
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      expected_previous.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset));
  std::copy(
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_solution.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      expected_older.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset));
  const auto final_solution =
      captureFeOrderedVectorCollectively(
          sim.time_history->u(),
          activeFESystemCommunicator(*sim.fe_system));
  EXPECT_EQ(final_solution, expected_solution);
  EXPECT_EQ(
      captureFeOrderedVectorCollectively(
          sim.time_history->uPrev(),
          activeFESystemCommunicator(*sim.fe_system)),
      expected_previous);
  EXPECT_EQ(
      captureFeOrderedVectorCollectively(
          sim.time_history->uPrev2(),
          activeFESystemCommunicator(*sim.fe_system)),
      expected_older);

  const auto final_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          final_solution,
          svmp::MeshComm(MPI_COMM_WORLD));
  const auto [minimum_revision, maximum_revision] =
      globalMinMaxUint64(
          final_revision,
          svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_EQ(minimum_revision, maximum_revision);
  ASSERT_TRUE(refresh_cache.topology_key.has_value());
  const auto [minimum_topology, maximum_topology] =
      globalMinMaxUint64(
          *refresh_cache.topology_key,
          svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_EQ(minimum_topology, maximum_topology);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     PhysicalFlatCapillaryEquilibriumMatchesAcrossTwoRankPartition)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP()
        << "This physical flat-capillary fixture requires two ranks.";
  }

  constexpr int interface_marker = 724;
  constexpr int first_wall_marker = 7241;
  constexpr int second_wall_marker = 7242;
  constexpr int lower_anchor_marker = 7243;
  constexpr int upper_anchor_marker = 7244;
  constexpr svmp::FE::Real pi =
      svmp::FE::Real{3.141592653589793238462643383279502884};
  constexpr svmp::FE::Real contact_angle =
      pi / svmp::FE::Real{2.0};
  MpiWorkflowScopedEnvVar conservative_balance_diagnostic(
      "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC",
      std::string("1"));

  constexpr std::array<svmp::FE::Real, 6> normal_offsets{
      svmp::FE::Real{0.3},
      svmp::FE::Real{0.3},
      svmp::FE::Real{0.3},
      svmp::FE::Real{0.35},
      svmp::FE::Real{0.5},
      svmp::FE::Real{0.65},
  };
  std::size_t case_count = 0u;
  std::size_t support_case_count = 0u;
  std::size_t support_reversed_ownership_case_count = 0u;
  std::size_t support_active_gauge_case_count = 0u;
  svmp::FE::Real maximum_kkt_residual = 0.0;
  svmp::FE::Real maximum_kkt_relative_distance = 0.0;
  svmp::FE::Real maximum_pressure_jump_error = 0.0;
  svmp::FE::Real maximum_volume_error = 0.0;
  svmp::FE::Real maximum_surface_energy_error = 0.0;
  svmp::FE::Real maximum_phi_update_across_cases = 0.0;

  for (int normal_axis = 0; normal_axis < 2; ++normal_axis) {
    const int tangent_axis = 1 - normal_axis;
    for (const bool positive_side : {false, true}) {
      for (std::size_t offset_index = 0u;
           offset_index < normal_offsets.size();
           ++offset_index) {
        const bool support_scoped = offset_index < 3u;
        if (support_scoped && (normal_axis != 1 || positive_side)) {
          continue;
        }
        const bool reverse_support_ownership = offset_index == 1u;
        const bool install_supported_pressure_gauge = offset_index == 2u;
        const auto normal_offset = normal_offsets[offset_index];
        SCOPED_TRACE(::testing::Message()
                     << "rank=" << rank
                     << " support_scoped=" << support_scoped
                     << " reverse_support_ownership="
                     << reverse_support_ownership
                     << " supported_pressure_gauge="
                     << install_supported_pressure_gauge
                     << " normal_axis=" << normal_axis
                     << " active_side="
                     << (positive_side ? "positive" : "negative")
                     << " normal_offset=" << normal_offset);
        if (support_scoped) {
          ++support_case_count;
          support_reversed_ownership_case_count +=
              reverse_support_ownership ? 1u : 0u;
          support_active_gauge_case_count +=
              install_supported_pressure_gauge ? 1u : 0u;
        } else {
          ++case_count;
        }

        auto mesh = support_scoped
                        ? makePartitionedHydrostaticPressureMesh(
                              normal_axis,
                              /*column_major_cells=*/false,
                              /*reverse_vertex_numbering=*/false,
                              reverse_support_ownership,
                              /*ghost_layers=*/8)
                        : makePartitionedFlatCapillaryFanMesh(normal_axis);
        ASSERT_GT(mesh->n_ghost_vertices(), 0u);
        auto& local_mesh = mesh->local_mesh();
        std::array<int, 4> local_marker_present{};
        constexpr svmp::FE::Real coordinate_tolerance = 1.0e-12;
        const auto physical_boundary_faces =
            support_scoped
                ? svmp::DistributedTopology::global_boundary_faces(
                      *mesh, /*owned_only=*/false)
                : local_mesh.boundary_faces();
        for (const auto face : physical_boundary_faces) {
          const auto vertices = local_mesh.face_vertices(face);
          ASSERT_EQ(vertices.size(), 2u);
          bool on_first_wall = true;
          bool on_second_wall = true;
          bool on_lower_anchor = true;
          bool on_upper_anchor = true;
          for (const auto vertex : vertices) {
            const auto point = local_mesh.get_vertex_coords(vertex);
            on_first_wall =
                on_first_wall &&
                std::abs(point[tangent_axis]) <=
                    coordinate_tolerance;
            on_second_wall =
                on_second_wall &&
                std::abs(point[tangent_axis] -
                         svmp::FE::Real{3.0}) <=
                    coordinate_tolerance;
            on_lower_anchor =
                on_lower_anchor &&
                std::abs(point[normal_axis]) <=
                    coordinate_tolerance;
            on_upper_anchor =
                on_upper_anchor &&
                std::abs(point[normal_axis] -
                         svmp::FE::Real{1.0}) <=
                    coordinate_tolerance;
          }
          if (on_first_wall) {
            mesh->set_boundary_label(face, first_wall_marker);
            local_marker_present[0] = 1;
          } else if (on_second_wall) {
            mesh->set_boundary_label(face, second_wall_marker);
            local_marker_present[1] = 1;
          } else if (on_lower_anchor) {
            mesh->set_boundary_label(face, lower_anchor_marker);
            local_marker_present[2] = 1;
          } else if (on_upper_anchor) {
            mesh->set_boundary_label(face, upper_anchor_marker);
            local_marker_present[3] = 1;
          } else {
            FAIL()
                << "Distributed flat-capillary fixture found an unclassified face.";
          }
        }
        std::array<int, 4> global_marker_present{};
        ASSERT_EQ(
            MPI_Allreduce(local_marker_present.data(),
                          global_marker_present.data(),
                          static_cast<int>(local_marker_present.size()),
                          MPI_INT,
                          MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
        for (const auto present : global_marker_present) {
          EXPECT_EQ(present, 1);
        }

        const auto mesh_field =
            svmp::MeshFields::attach_field(
                local_mesh,
                svmp::EntityKind::Vertex,
                "phi_physical_flat_mpi",
                svmp::FieldScalarType::Float64,
                1);
        auto* mesh_phi =
            svmp::MeshFields::field_data_as<svmp::real_t>(
                local_mesh, mesh_field);
        ASSERT_NE(mesh_phi, nullptr);
        if (install_supported_pressure_gauge) {
          const auto& mesh_coordinates = mesh->X_ref();
          ASSERT_EQ(mesh_coordinates.size(), 2u * mesh->n_vertices());
          for (std::size_t vertex = 0u;
               vertex < mesh->n_vertices();
               ++vertex) {
            mesh_phi[vertex] =
                mesh_coordinates[
                    2u * vertex +
                    static_cast<std::size_t>(normal_axis)] -
                normal_offset;
          }
        }

        auto scalar_space =
            svmp::FE::spaces::SpaceFactory::create_h1(
                svmp::FE::ElementType::Triangle3,
                /*order=*/1);
        auto velocity_space =
            svmp::FE::spaces::SpaceFactory::create_vector_h1(
                svmp::FE::ElementType::Triangle3,
                /*order=*/1,
                /*components=*/2);
        auto system =
            std::make_unique<svmp::FE::systems::FESystem>(mesh);
        const auto phi = system->addField(
            svmp::FE::systems::FieldSpec{
                .name = "phi_physical_flat_mpi",
                .space = scalar_space,
                .components = 1});

        channel_ns::IncompressibleNavierStokesVMSOptions options;
        options.velocity_field_name = "u_physical_flat_mpi";
        options.pressure_field_name = "p_physical_flat_mpi";
        options.density = 1.0;
        options.viscosity = 0.01;
        options.enable_convection = false;
        options.enable_vms = false;
        options.jit_policy.enable = false;
        svmp::gid_t support_gauge_gid =
            std::numeric_limits<svmp::gid_t>::max();
        if (install_supported_pressure_gauge) {
          const auto& vertex_gids = local_mesh.vertex_gids();
          ASSERT_EQ(vertex_gids.size(), mesh->n_vertices());
          auto local_gauge_gid =
              std::numeric_limits<svmp::gid_t>::max();
          for (std::size_t vertex = 0u;
               vertex < mesh->n_vertices();
               ++vertex) {
            const auto point = local_mesh.get_vertex_coords(
                static_cast<svmp::index_t>(vertex));
            if (std::abs(point[normal_axis]) <=
                coordinate_tolerance) {
              local_gauge_gid =
                  std::min(local_gauge_gid, vertex_gids[vertex]);
            }
          }
          ASSERT_EQ(MPI_Allreduce(&local_gauge_gid,
                                  &support_gauge_gid,
                                  1,
                                  MPI_INT64_T,
                                  MPI_MIN,
                                  MPI_COMM_WORLD),
                    MPI_SUCCESS);
          ASSERT_NE(support_gauge_gid,
                    std::numeric_limits<svmp::gid_t>::max());
          options.node_pressure_constraints.id_type =
              channel_ns::IncompressibleNavierStokesVMSOptions::
                  NodePressureConstraintIdType::GlobalVertexGid;
          options.node_pressure_constraints.values.push_back(
              channel_ns::IncompressibleNavierStokesVMSOptions::
                  NodePressureConstraint{
                      .node_id = static_cast<svmp::FE::GlobalIndex>(
                          support_gauge_gid),
                      .pressure = 0.0,
                  });
        }
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = lower_anchor_marker,
                    .value = {0.0, 0.0, 0.0},
                });
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = upper_anchor_marker,
                    .value = {0.0, 0.0, 0.0},
                });
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = first_wall_marker,
                    .value = {0.0, 0.0, 0.0},
                    .active_components = {tangent_axis == 0,
                                          tangent_axis == 1,
                                          false},
                });
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = second_wall_marker,
                    .value = {0.0, 0.0, 0.0},
                    .active_components = {tangent_axis == 0,
                                          tangent_axis == 1,
                                          false},
                });

        using ContactLine =
            channel_ns::IncompressibleNavierStokesVMSOptions::
                FreeSurfaceContactLine;
        auto free_surface =
            channel_ns::IncompressibleNavierStokesVMSOptions::
                FreeSurfaceBoundary{
                    .implementation =
                        channel_ns::FreeSurfaceImplementation::
                            UnfittedLevelSet,
                    .interface_marker = interface_marker,
                    .level_set_field_name =
                        "phi_physical_flat_mpi",
                    .generated_interface_domain_id =
                        "physical_flat_capillary_mpi",
                    .generated_interface_geometry =
                        channel_ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
                    .active_domain =
                        positive_side
                            ? channel_ns::FreeSurfaceActiveDomain::
                                  LevelSetPositive
                            : channel_ns::FreeSurfaceActiveDomain::
                                  LevelSetNegative,
                    .external_pressure = 0.0,
                    .surface_tension = 1.0,
                    .small_cut_aggregation = support_scoped,
                };
        free_surface.contact_lines.push_back(
            ContactLine{
                .configuration = ContactLine::DynamicRenE{
                    .wall_boundary_marker = first_wall_marker,
                    .contact_line_marker = -1,
                    .equilibrium_contact_angle_radians =
                        contact_angle,
                    .wall_normal = {
                        tangent_axis == 0 ? -1.0 : 0.0,
                        tangent_axis == 1 ? -1.0 : 0.0,
                        0.0},
                    .mobility = 1.0,
                    .slip_length = 1.0,
                }});
        free_surface.contact_lines.push_back(
            ContactLine{
                .configuration = ContactLine::DynamicRenE{
                    .wall_boundary_marker = second_wall_marker,
                    .contact_line_marker = -1,
                    .equilibrium_contact_angle_radians =
                        contact_angle,
                    .wall_normal = {
                        tangent_axis == 0 ? 1.0 : 0.0,
                        tangent_axis == 1 ? 1.0 : 0.0,
                        0.0},
                    .mobility = 1.0,
                    .slip_length = 1.0,
                }});
        options.free_surface.push_back(std::move(free_surface));

        channel_ns::IncompressibleNavierStokesVMSModule module(
            velocity_space, scalar_space, std::move(options));
        module.registerOn(*system);
        ASSERT_NO_THROW(
            system->setup(partitionedWorkflowSetupOptions(rank, size)));
        ASSERT_TRUE(system->dofPermutation());

        const auto velocity =
            system->findFieldByName("u_physical_flat_mpi");
        const auto pressure =
            system->findFieldByName("p_physical_flat_mpi");
        ASSERT_NE(velocity, svmp::FE::INVALID_FIELD_ID);
        ASSERT_NE(pressure, svmp::FE::INVALID_FIELD_ID);

        const auto solution_size = static_cast<std::size_t>(
            system->dofHandler().getNumDofs());
        ASSERT_LE(
            solution_size,
            static_cast<std::size_t>(
                std::numeric_limits<int>::max()));
        std::vector<svmp::FE::Real> local_solution(
            solution_size, 0.0);
        std::vector<svmp::FE::Real> current(
            solution_size, 0.0);
        const auto& phi_dofs = system->fieldDofHandler(phi);
        const auto* phi_entity_map = phi_dofs.getEntityDofMap();
        ASSERT_NE(phi_entity_map, nullptr);
        const auto phi_offset = system->fieldDofOffset(phi);
        ASSERT_GE(phi_offset, 0);
        const auto& coordinates = mesh->X_ref();
        for (std::size_t vertex = 0u;
             vertex < mesh->n_vertices();
             ++vertex) {
          const auto dofs = phi_entity_map->getVertexDofs(
              static_cast<svmp::FE::GlobalIndex>(vertex));
          ASSERT_EQ(dofs.size(), 1u);
          const auto dof = dofs.front();
          ASSERT_GE(dof, 0);
          if (!phi_dofs.getDofMap().isOwnedDof(dof)) {
            continue;
          }
          const auto index = static_cast<std::size_t>(
              phi_offset + dof);
          ASSERT_LT(index, local_solution.size());
          const auto signed_coordinate =
              static_cast<svmp::FE::Real>(
                  coordinates[2u * vertex +
                              static_cast<std::size_t>(normal_axis)]) -
              normal_offset;
          local_solution[index] =
              positive_side ? -signed_coordinate
                            : signed_coordinate;
        }
        ASSERT_EQ(
            MPI_Allreduce(local_solution.data(),
                          current.data(),
                          static_cast<int>(current.size()),
                          MPI_DOUBLE,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);

        application::core::SimulationComponents sim;
        sim.primary_mesh = mesh;
        sim.fe_system = std::move(system);
        sim.backend =
            std::make_unique<svmp::FE::backends::FsilsFactory>(
                /*dofs_per_node=*/4,
                sim.fe_system->dofPermutation(),
                MPI_COMM_WORLD);
        ASSERT_NE(sim.backend, nullptr);
        const auto* distributed_equations =
            sim.fe_system->distributedSparsityIfAvailable("equations");
        ASSERT_NE(distributed_equations, nullptr);
        auto backend_layout_matrix =
            sim.backend->createMatrix(*distributed_equations);
        ASSERT_NE(backend_layout_matrix, nullptr);
        svmp::FE::backends::SolverOptions linear_options;
        linear_options.method =
            svmp::FE::backends::SolverMethod::GMRES;
        linear_options.preconditioner =
            svmp::FE::backends::PreconditionerType::Diagonal;
        linear_options.rel_tol = 1.0e-12;
        linear_options.abs_tol = 1.0e-13;
        linear_options.max_iter = 500;
        sim.linear_solver =
            sim.backend->createLinearSolver(linear_options);
        ASSERT_NE(sim.linear_solver, nullptr);

        auto allocated_history =
            svmp::FE::timestepping::TimeHistory::allocate(
                *sim.backend,
                sim.fe_system->dofHandler().getNumDofs(),
                /*history_depth=*/2,
                /*allocate_second_order_state=*/true);
        sim.time_history =
            std::make_unique<
                svmp::FE::timestepping::TimeHistory>(
                std::move(allocated_history));
        sim.time_history->setTime(0.0);
        sim.time_history->setDt(0.1);
        sim.time_history->setPrevDt(0.1);
        scatterFeOrderedSolution(sim.time_history->u(), current);
        scatterFeOrderedSolution(sim.time_history->uPrev(), current);
        scatterFeOrderedSolution(sim.time_history->uPrev2(), current);
        sim.time_history->uDot().zero();
        sim.time_history->uDDot().zero();
        sim.time_history->updateGhosts();
        const auto owned_rows =
            sim.time_history->u().ownedGlobalRows();
        ASSERT_FALSE(owned_rows.empty());
        EXPECT_LT(owned_rows.size(), solution_size);
        const auto local_owned_row_count =
            static_cast<unsigned long long>(owned_rows.size());
        unsigned long long global_owned_row_count = 0u;
        ASSERT_EQ(
            MPI_Allreduce(&local_owned_row_count,
                          &global_owned_row_count,
                          1,
                          MPI_UNSIGNED_LONG_LONG,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
        EXPECT_EQ(global_owned_row_count,
                  static_cast<unsigned long long>(solution_size));

        const char* active_domain_name =
            positive_side ? "LevelSetPositive"
                          : "LevelSetNegative";
        const char* contact_wall_normals =
            tangent_axis == 0
                ? "-1.0 0.0 0.0; 1.0 0.0 0.0"
                : "0.0 -1.0 0.0; 0.0 1.0 0.0";
        const std::string parameter_xml =
            std::string(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_physical_flat_mpi</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_volume_tolerance>1.0e-11</Static_capillary_volume_tolerance>
    <Static_capillary_projected_gradient_tolerance>2.0e-6</Static_capillary_projected_gradient_tolerance>
    <Static_capillary_constant_pressure_kkt_max_residual_norm>2.0e-10</Static_capillary_constant_pressure_kkt_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_relative_distance>2.0e-10</Static_capillary_constant_pressure_kkt_max_relative_distance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="physical_flat_capillary_mpi">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_physical_flat_mpi</Level_set_field_name>
      <Generated_interface_domain_id>physical_flat_capillary_mpi</Generated_interface_domain_id>
      <Interface_marker>724</Interface_marker>
      <Generated_interface_geometry>LinearCorner</Generated_interface_geometry>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>)xml") + active_domain_name +
            R"xml(</Active_domain>
      <Small_cut_aggregation>)xml" +
            (support_scoped ? "true" : "false") +
            R"xml(</Small_cut_aggregation>
      <Surface_tension>1.0</Surface_tension>
      <Contact_line_model>DynamicContactAngle</Contact_line_model>
      <Contact_angle_degrees>90.0</Contact_angle_degrees>
      <Contact_line_wall_face>first_contact_wall; second_contact_wall</Contact_line_wall_face>
      <Contact_line_wall_normal>)xml" + contact_wall_normals +
            R"xml(</Contact_line_wall_normal>
      <Contact_line_mobility>1.0</Contact_line_mobility>
      <Wall_slip_model>Navier</Wall_slip_model>
      <Wall_slip_length>1.0</Wall_slip_length>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml";
        auto params =
            parseMpiWorkflowParametersXml(parameter_xml.c_str());
        auto requests = legacyMaintenanceRequestsForTest(*params);
        ASSERT_EQ(requests.size(), 1u);
        ASSERT_TRUE(
            requests.front().configuration->static_capillary_equilibrium_enabled);

        svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle
            lifecycle;
        ActiveCutContextRefreshCache refresh_cache;
        const auto initial_report =
            refreshActiveCutIntegrationContextCached(
                sim,
                *params,
                sim.time_history->u(),
                lifecycle,
                refresh_cache,
                "application-driver-mpi-physical-flat-initial");
        ASSERT_TRUE(initial_report.refreshed);
        ASSERT_NE(initial_report.topology_key, 0u);
        if (support_scoped) {
          const auto prolongations = sim.fe_system
                                         ->finalizedSmallCutAggregationProlongations();
          const auto pressure_prolongation = std::find_if(
              prolongations.begin(),
              prolongations.end(),
              [pressure](const auto& candidate) {
                return candidate != nullptr &&
                       candidate->field == pressure;
              });
          const auto pressure_prolongation_count = std::count_if(
              prolongations.begin(),
              prolongations.end(),
              [pressure](const auto& candidate) {
                return candidate != nullptr &&
                       candidate->field == pressure;
              });
          const int local_report_valid =
              pressure_prolongation_count == 1 &&
                      pressure_prolongation != prolongations.end()
                  ? 1
                  : 0;
          int all_reports_valid = 0;
          ASSERT_EQ(MPI_Allreduce(&local_report_valid,
                                  &all_reports_valid,
                                  1,
                                  MPI_INT,
                                  MPI_MIN,
                                  MPI_COMM_WORLD),
                    MPI_SUCCESS);
          ASSERT_EQ(all_reports_valid, 1);
          const auto& prolongation = **pressure_prolongation;
          ASSERT_EQ(prolongation.field, pressure);
          ASSERT_TRUE(prolongation.trace_bound_eligible);
          ASSERT_NE(prolongation.canonical_content_digest, 0u);
          ASSERT_FALSE(prolongation.active_cells.empty());

          const auto pressure_begin =
              sim.fe_system->fieldDofOffset(pressure);
          const auto pressure_count = sim.fe_system
                                          ->fieldDofHandler(pressure)
                                          .getNumDofs();
          const auto pressure_end = pressure_begin + pressure_count;
          std::set<svmp::FE::GlobalIndex> retained_pressure_support;
          svmp::FE::Real locally_owned_retained_volume = 0.0;
          std::size_t locally_owned_active_cell_count = 0u;
          for (const auto& cell : prolongation.active_cells) {
            ASSERT_TRUE(std::isfinite(cell.retained_physical_volume));
            ASSERT_GT(cell.retained_physical_volume, 0.0);
            ASSERT_FALSE(cell.field_dofs.empty());
            for (const auto dof : cell.field_dofs) {
              EXPECT_GE(dof, pressure_begin);
              EXPECT_LT(dof, pressure_end);
              retained_pressure_support.insert(dof);
            }
            if (cell.owner_rank == rank) {
              ++locally_owned_active_cell_count;
              locally_owned_retained_volume +=
                  cell.retained_physical_volume;
            }
          }
          ASSERT_FALSE(retained_pressure_support.empty());

          std::size_t locally_owned_mesh_cell_count = 0u;
          for (std::size_t cell = 0u;
               cell < mesh->n_cells();
               ++cell) {
            if (mesh->owner_rank_cell(
                    static_cast<svmp::index_t>(cell)) == rank) {
              ++locally_owned_mesh_cell_count;
            }
          }
          EXPECT_GT(locally_owned_mesh_cell_count, 0u);
          const int zero_active_rank =
              reverse_support_ownership ? 0 : 1;
          if (rank == zero_active_rank) {
            EXPECT_EQ(locally_owned_active_cell_count, 0u);
            EXPECT_DOUBLE_EQ(locally_owned_retained_volume, 0.0);
          } else {
            EXPECT_GT(locally_owned_active_cell_count, 0u);
            EXPECT_GT(locally_owned_retained_volume, 0.0);
          }

          std::size_t local_inactive_pin_count = 0u;
          bool local_inactive_pins_valid = true;
          sim.fe_system->constraints().forEach(
              [&](const svmp::FE::constraints::AffineConstraints::
                      ConstraintView& line) {
                if (line.slave_dof < pressure_begin ||
                    line.slave_dof >= pressure_end ||
                    retained_pressure_support.contains(line.slave_dof)) {
                  return;
                }
                ++local_inactive_pin_count;
                local_inactive_pins_valid =
                    local_inactive_pins_valid && line.entries.empty() &&
                    std::isfinite(line.inhomogeneity) &&
                    line.inhomogeneity == 0.0;
              });
          const unsigned long long local_inactive_pin_count_wire =
              static_cast<unsigned long long>(local_inactive_pin_count);
          unsigned long long global_inactive_pin_count = 0u;
          int all_inactive_pins_valid = 0;
          const int local_inactive_pins_valid_wire =
              local_inactive_pins_valid ? 1 : 0;
          ASSERT_EQ(MPI_Allreduce(&local_inactive_pin_count_wire,
                                  &global_inactive_pin_count,
                                  1,
                                  MPI_UNSIGNED_LONG_LONG,
                                  MPI_SUM,
                                  MPI_COMM_WORLD),
                    MPI_SUCCESS);
          ASSERT_EQ(MPI_Allreduce(&local_inactive_pins_valid_wire,
                                  &all_inactive_pins_valid,
                                  1,
                                  MPI_INT,
                                  MPI_MIN,
                                  MPI_COMM_WORLD),
                    MPI_SUCCESS);
          EXPECT_GT(global_inactive_pin_count, 0u);
          EXPECT_EQ(all_inactive_pins_valid, 1);

          if (install_supported_pressure_gauge) {
            const auto& pressure_dofs =
                sim.fe_system->fieldDofHandler(pressure);
            const auto* pressure_entity_map =
                pressure_dofs.getEntityDofMap();
            ASSERT_NE(pressure_entity_map, nullptr);
            std::optional<svmp::FE::GlobalIndex> local_gauge_dof;
            const auto& vertex_gids = local_mesh.vertex_gids();
            for (std::size_t vertex = 0u;
                 vertex < vertex_gids.size();
                 ++vertex) {
              if (vertex_gids[vertex] != support_gauge_gid) {
                continue;
              }
              const auto dofs = pressure_entity_map->getVertexDofs(
                  static_cast<svmp::FE::GlobalIndex>(vertex));
              ASSERT_EQ(dofs.size(), 1u);
              local_gauge_dof = dofs.front();
              break;
            }
            const int local_gauge_owned =
                local_gauge_dof.has_value() &&
                        pressure_dofs.getDofMap().isOwnedDof(
                            *local_gauge_dof)
                    ? 1
                    : 0;
            int global_gauge_owner_count = 0;
            ASSERT_EQ(MPI_Allreduce(&local_gauge_owned,
                                    &global_gauge_owner_count,
                                    1,
                                    MPI_INT,
                                    MPI_SUM,
                                    MPI_COMM_WORLD),
                      MPI_SUCCESS);
            EXPECT_EQ(global_gauge_owner_count, 1);
            if (local_gauge_dof.has_value()) {
              const auto gauge_dof =
                  pressure_begin + *local_gauge_dof;
              EXPECT_TRUE(retained_pressure_support.contains(gauge_dof));
              const auto gauge_line =
                  sim.fe_system->constraints().getConstraint(gauge_dof);
              ASSERT_TRUE(gauge_line.has_value());
              EXPECT_TRUE(gauge_line->entries.empty());
              EXPECT_DOUBLE_EQ(gauge_line->inhomogeneity, 0.0);
            }
          }

          const auto support_probe =
              evaluateStaticCapillaryPressureCertificate(
                  sim,
                  current,
                  effectiveStaticCapillaryEquilibriumOptions(requests.front()),
                  /*initialize_compatible_pressure=*/false);
          ASSERT_TRUE(probeRecord(support_probe).sampled);
          EXPECT_TRUE(probeRecord(support_probe).constant_field_kkt.unit_coefficients_represent_constant);
          EXPECT_EQ(probeRecord(support_probe).constant_field_kkt.constraint_scope,
                    "retained_volume");
          EXPECT_EQ(
              probeRecord(support_probe).constant_field_kkt.constraint_scope_reason,
              "available");
          if (install_supported_pressure_gauge) {
            EXPECT_FALSE(probeRecord(support_probe).constant_field_kkt.constraints_preserve_constants);
            EXPECT_FALSE(
                probeRecord(support_probe).constant_field_kkt.available);
            EXPECT_EQ(
                probeRecord(support_probe).constant_field_kkt.reason,
                "pressure_constraints_do_not_preserve_constants");
          } else {
            EXPECT_TRUE(probeRecord(support_probe).constant_field_kkt.constraints_preserve_constants);
            ASSERT_TRUE(
                probeRecord(support_probe).constant_field_kkt.available)
                << probeRecord(support_probe).constant_field_kkt.reason;
            EXPECT_EQ(probeRecord(support_probe).constant_field_kkt.reason,
                      "available");
            EXPECT_NEAR(
                probeRecord(support_probe).constant_field_kkt.jump,
                0.0,
                2.0e-10);
          }

          if (!reverse_support_ownership &&
              !install_supported_pressure_gauge) {
            const auto* current_context =
                sim.fe_system->cutIntegrationContext();
            ASSERT_NE(current_context, nullptr);
            auto replacement_context = std::make_shared<
                svmp::FE::assembly::CutIntegrationContext>(
                    *current_context);
            ASSERT_NO_THROW(sim.fe_system->setCutIntegrationContext(
                std::move(replacement_context)));
            EXPECT_TRUE(sim.fe_system
                            ->finalizedSmallCutAggregationProlongations()
                            .empty());
            EXPECT_TRUE(sim.fe_system
                            ->constraintStateStaleForCurrentRevisions());

            const auto refreshed_support_probe =
                evaluateStaticCapillaryPressureCertificate(
                    sim,
                    current,
                    effectiveStaticCapillaryEquilibriumOptions(requests.front()),
                    /*initialize_compatible_pressure=*/false);
            EXPECT_TRUE(probeRecord(refreshed_support_probe).constant_field_kkt.constraints_preserve_constants);
            EXPECT_EQ(
                probeRecord(refreshed_support_probe).constant_field_kkt.constraint_scope,
                "retained_volume");
            EXPECT_EQ(
                probeRecord(refreshed_support_probe).constant_field_kkt.constraint_scope_reason,
                "available");
            EXPECT_TRUE(probeRecord(refreshed_support_probe).constant_field_kkt.available);
            EXPECT_FALSE(sim.fe_system
                             ->constraintStateStaleForCurrentRevisions());
            const auto refreshed_prolongations =
                sim.fe_system
                    ->finalizedSmallCutAggregationProlongations();
            EXPECT_EQ(
                std::count_if(
                    refreshed_prolongations.begin(),
                    refreshed_prolongations.end(),
                    [pressure](const auto& candidate) {
                      return candidate != nullptr &&
                             candidate->field == pressure;
                    }),
                1);
          }

          continue;
        }
        const auto initial_functionals =
            svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, {}, 0.0, 0.0);
        ASSERT_EQ(initial_functionals.size(), 1u);
        const auto expected_volume =
            svmp::FE::Real{3.0} * normal_offset;
        EXPECT_NEAR(
            rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_volume),
            expected_volume,
            1.0e-13);
        EXPECT_NEAR(
            rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_gas_surface_energy),
            svmp::FE::Real{3.0},
            1.0e-13);
        EXPECT_NEAR(
            rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::young_wall_energy),
            svmp::FE::Real{0.0},
            1.0e-13);

        bool initialized = false;
        ASSERT_NO_THROW(
            initialized =
                initializeDiscreteStaticCapillaryEquilibrium(
                    sim,
                    *params,
                    requests,
                    lifecycle,
                    refresh_cache));
        ASSERT_TRUE(initialized);
        ASSERT_TRUE(
            requests.front().runtime.static_capillary_equilibrium_initialized);

        const auto certified_solution =
            capturePostacceptMaintenanceVectorCollectively(
                sim.time_history->u(),
                activeFESystemCommunicator(*sim.fe_system));
        const auto pressure_certificate =
            evaluateStaticCapillaryPressureCertificate(
                sim,
                certified_solution,
                effectiveStaticCapillaryEquilibriumOptions(requests.front()),
                /*initialize_compatible_pressure=*/false);
        ASSERT_TRUE(
            probeRecord(pressure_certificate).sampled);
        ASSERT_TRUE(probeRecord(pressure_certificate).constant_field_kkt.available)
            << probeRecord(pressure_certificate).constant_field_kkt.reason;
        EXPECT_LE(
            probeRecord(pressure_certificate).constant_field_kkt.residual_norm,
            2.0e-10);
        EXPECT_LE(
            probeRecord(pressure_certificate).constant_field_kkt.relative_distance,
            2.0e-10);
        EXPECT_NEAR(
            probeRecord(pressure_certificate).constant_field_kkt.jump,
            0.0,
            2.0e-10);

        const auto final_functionals =
            svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, {}, 0.0, 0.0);
        ASSERT_EQ(final_functionals.size(), 1u);
        const auto volume_error = std::abs(
            rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_volume) -
            expected_volume);
        const auto surface_energy_error = std::abs(
            rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_gas_surface_energy) -
            svmp::FE::Real{3.0});
        EXPECT_LE(volume_error, 1.0e-11);
        EXPECT_LE(surface_energy_error, 2.0e-10);
        EXPECT_NEAR(
            rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::young_wall_energy),
            svmp::FE::Real{0.0},
            1.0e-13);

        const auto field_count = static_cast<std::size_t>(
            sim.fe_system->fieldDofHandler(phi).getNumDofs());
        svmp::FE::Real maximum_phi_update = 0.0;
        for (std::size_t i = 0u; i < field_count; ++i) {
          maximum_phi_update = std::max(
              maximum_phi_update,
              std::abs(
                  certified_solution[
                      static_cast<std::size_t>(phi_offset) + i] -
                  current[
                      static_cast<std::size_t>(phi_offset) + i]));
        }
        EXPECT_LE(maximum_phi_update, 2.0e-7);

        const auto communicator =
            activeFESystemCommunicator(*sim.fe_system);
        for (const auto scalar : {
                 probeRecord(pressure_certificate).constant_field_kkt.residual_norm,
                 probeRecord(pressure_certificate).constant_field_kkt.relative_distance,
                 probeRecord(pressure_certificate).constant_field_kkt.jump,
                 static_cast<double>(volume_error),
                 static_cast<double>(surface_energy_error),
                 static_cast<double>(maximum_phi_update)}) {
          EXPECT_EQ(globalMinDouble(scalar, communicator),
                    globalMaxDouble(scalar, communicator));
        }
        const auto final_revision =
            collectiveLevelSetMaintenanceAlgebraicRevision(
                certified_solution, communicator);
        const auto [minimum_revision, maximum_revision] =
            globalMinMaxUint64(final_revision, communicator);
        EXPECT_EQ(minimum_revision, maximum_revision);

        maximum_kkt_residual = std::max(
            maximum_kkt_residual,
            static_cast<svmp::FE::Real>(
                probeRecord(pressure_certificate).constant_field_kkt.residual_norm));
        maximum_kkt_relative_distance = std::max(
            maximum_kkt_relative_distance,
            static_cast<svmp::FE::Real>(
                probeRecord(pressure_certificate).constant_field_kkt.relative_distance));
        maximum_pressure_jump_error = std::max(
            maximum_pressure_jump_error,
            static_cast<svmp::FE::Real>(std::abs(
                probeRecord(pressure_certificate).constant_field_kkt.jump)));
        maximum_volume_error =
            std::max(maximum_volume_error, volume_error);
        maximum_surface_energy_error = std::max(
            maximum_surface_energy_error, surface_energy_error);
        maximum_phi_update_across_cases = std::max(
            maximum_phi_update_across_cases,
            maximum_phi_update);
      }
    }
  }

  EXPECT_EQ(case_count, 12u);
  EXPECT_EQ(support_case_count, 3u);
  EXPECT_EQ(support_reversed_ownership_case_count, 1u);
  EXPECT_EQ(support_active_gauge_case_count, 1u);
  RecordProperty("wp4_physical_flat_mpi_rank_count", size);
  RecordProperty("wp4_physical_flat_mpi_partition_layout_count", 1);
  RecordProperty(
      "wp4_physical_flat_mpi_coordinate_direction_count", 2);
  RecordProperty(
      "wp4_physical_flat_mpi_wall_orientation_count", 2);
  RecordProperty(
      "wp4_physical_flat_mpi_active_side_count", 2);
  RecordProperty("wp4_physical_flat_mpi_cut_offset_count", 3);
  RecordProperty("wp4_physical_flat_mpi_matrix_case_count",
                 case_count);
  RecordProperty("wp4_physical_flat_mpi_support_case_count",
                 support_case_count);
  RecordProperty(
      "wp4_physical_flat_mpi_support_reversed_ownership_case_count",
      support_reversed_ownership_case_count);
  RecordProperty(
      "wp4_physical_flat_mpi_support_active_gauge_case_count",
      support_active_gauge_case_count);
  RecordProperty(
      "wp4_physical_flat_mpi_constant_pressure_kkt_residual_norm",
      maximum_kkt_residual);
  RecordProperty(
      "wp4_physical_flat_mpi_constant_pressure_kkt_relative_distance",
      maximum_kkt_relative_distance);
  RecordProperty(
      "wp4_physical_flat_mpi_pressure_jump_absolute_error",
      maximum_pressure_jump_error);
  RecordProperty("wp4_physical_flat_mpi_volume_error",
                 maximum_volume_error);
  RecordProperty("wp4_physical_flat_mpi_surface_energy_error",
                 maximum_surface_energy_error);
  RecordProperty("wp4_physical_flat_mpi_maximum_phi_update",
                 maximum_phi_update_across_cases);
}

namespace {

// One case of the two-rank hydrostatic fixed-gauge matrix: the partition and
// numbering variant of the partitioned mesh and DOF layout, and the physical
// case (active side, cut offset, gravity direction) of the serial twin
// StaticCapillaryInitializationBalancesHydrostaticGravityWithFixedPressureGauge.
struct HydrostaticFixedGaugeMpiCase {
  int spatial_dimension = 2;
  int normal_axis = 0;
  bool reverse_vertex_numbering = false;
  bool alternate_cell_order = false;
  bool highest_rank_dof_ownership = false;
  bool dense_global_dof_numbering = false;
  bool positive_side = false;
  svmp::FE::Real normal_offset = 0.0;
  svmp::FE::Real gravity_direction = 0.0;
};

struct HydrostaticFixedGaugeMpiSummary {
  std::size_t case_count = 0u;
  std::size_t two_dimensional_case_count = 0u;
  std::size_t three_dimensional_case_count = 0u;
  std::size_t owner_contiguous_nonidentity_case_count = 0u;
  std::size_t three_dimensional_owner_contiguous_nonidentity_case_count = 0u;
  std::size_t three_dimensional_shared_vertex_case_count = 0u;
  svmp::FE::Real maximum_pressure_residual = 0.0;
  svmp::FE::Real maximum_pressure_relative_distance = 0.0;
  svmp::FE::Real maximum_exact_field_production_residual = 0.0;
  svmp::FE::Real maximum_production_residual = 0.0;
  svmp::FE::Real maximum_initializer_pressure_representative_distance = 0.0;
  svmp::FE::Real maximum_exact_initializer_pressure_update = 0.0;
  svmp::FE::Real maximum_gravitational_energy_error = 0.0;
  svmp::FE::Real maximum_volume_error = 0.0;
  svmp::FE::Real maximum_surface_energy_error = 0.0;
  svmp::FE::Real maximum_phi_update = 0.0;
};

constexpr std::array<svmp::FE::Real, 3> kHydrostaticNormalOffsets{
    svmp::FE::Real{0.35},
    svmp::FE::Real{0.5},
    svmp::FE::Real{0.65},
};

// Runs one two-rank hydrostatic fixed-gauge case and folds its counts and
// errors into `summary`. A fatal failure returns early; callers stop the
// matrix on ::testing::Test::HasFatalFailure().
void runHydrostaticFixedGaugeMpiCase(
    const HydrostaticFixedGaugeMpiCase& hydrostatic_case,
    HydrostaticFixedGaugeMpiSummary& summary)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  constexpr int interface_marker = 725;
  constexpr int first_wall_marker = 7251;
  constexpr int second_wall_marker = 7252;
  constexpr int lower_anchor_marker = 7253;
  constexpr int upper_anchor_marker = 7254;
  constexpr int third_wall_marker = 7255;
  constexpr int fourth_wall_marker = 7256;
  constexpr svmp::FE::Real density = 1.25;
  constexpr svmp::FE::Real gravity_magnitude = 0.4;
  constexpr svmp::FE::Real pi =
      svmp::FE::Real{3.141592653589793238462643383279502884};
  constexpr svmp::FE::Real contact_angle =
      pi / svmp::FE::Real{2.0};
  const int spatial_dimension = hydrostatic_case.spatial_dimension;
  const int normal_axis = hydrostatic_case.normal_axis;
  const bool reverse_vertex_numbering =
      hydrostatic_case.reverse_vertex_numbering;
  const bool column_major_cells = hydrostatic_case.alternate_cell_order;
  const bool highest_rank_dof_ownership =
      hydrostatic_case.highest_rank_dof_ownership;
  const bool dense_global_dof_numbering =
      hydrostatic_case.dense_global_dof_numbering;
  std::array<int, 2> tangent_axes{};
  std::size_t tangent_axis_count = 0u;
  for (int axis = 0; axis < spatial_dimension; ++axis) {
    if (axis != normal_axis) {
      tangent_axes[tangent_axis_count++] = axis;
    }
  }
  ASSERT_EQ(tangent_axis_count,
            static_cast<std::size_t>(spatial_dimension - 1));
  const int tangent_axis = tangent_axes.front();
  const bool positive_side = hydrostatic_case.positive_side;
  const auto gauge_normal_coordinate =
      positive_side ? svmp::FE::Real{1.0} : svmp::FE::Real{0.0};
  const auto normal_offset = hydrostatic_case.normal_offset;
  const svmp::FE::Real gravity_direction = hydrostatic_case.gravity_direction;
  const auto gravity = gravity_direction * gravity_magnitude;
  const auto external_pressure =
      density * gravity *
      (normal_offset - gauge_normal_coordinate);
  SCOPED_TRACE(::testing::Message()
               << "rank=" << rank
               << " spatial_dimension=" << spatial_dimension
               << " cell_order="
               << (column_major_cells ? "column-major"
                                      : "row-major")
               << " vertex_numbering="
               << (reverse_vertex_numbering ? "reversed"
                                            : "forward")
               << " dof_ownership="
               << (highest_rank_dof_ownership ? "highest-rank"
                                              : "lowest-rank")
               << " fe_global_numbering="
               << (dense_global_dof_numbering ? "dense-global-ids"
                                              : "owner-contiguous")
               << " normal_axis=" << normal_axis
               << " active_side="
               << (positive_side ? "positive" : "negative")
               << " normal_offset=" << normal_offset
               << " gravity=" << gravity
               << " external_pressure=" << external_pressure);
  ++summary.case_count;
  if (spatial_dimension == 2) {
    ++summary.two_dimensional_case_count;
  } else {
    ++summary.three_dimensional_case_count;
  }

  auto mesh = spatial_dimension == 2
                  ? makePartitionedHydrostaticPressureMesh(
                        normal_axis,
                        column_major_cells,
                        reverse_vertex_numbering)
                  : makePartitionedHydrostaticPressureMesh3D(
                        normal_axis,
                        column_major_cells,
                        reverse_vertex_numbering);
  ASSERT_GT(mesh->n_ghost_vertices(), 0u);
  auto& local_mesh = mesh->local_mesh();
  unsigned long long local_owned_cell_count = 0u;
  for (std::size_t cell = 0u;
       cell < mesh->n_cells();
       ++cell) {
    const auto local_cell = static_cast<svmp::index_t>(cell);
    if (mesh->owner_rank_cell(local_cell) != rank) {
      continue;
    }
    ++local_owned_cell_count;
  }
  std::array<unsigned long long, 2> owned_cell_counts{};
  ASSERT_EQ(MPI_Allgather(&local_owned_cell_count,
                          1,
                          MPI_UNSIGNED_LONG_LONG,
                          owned_cell_counts.data(),
                          1,
                          MPI_UNSIGNED_LONG_LONG,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  const auto expected_owned_cell_count =
      spatial_dimension == 2 ? 16u : 48u;
  EXPECT_EQ(owned_cell_counts[0], expected_owned_cell_count);
  EXPECT_EQ(owned_cell_counts[1], expected_owned_cell_count);

  if (spatial_dimension == 2) {
    std::array<int, 2> local_probe_counts{};
    std::array<int, 2> local_probe_owner_plus_one{};
    for (std::size_t cell = 0u;
         cell < mesh->n_cells();
         ++cell) {
      const auto local_cell = static_cast<svmp::index_t>(cell);
      if (mesh->owner_rank_cell(local_cell) != rank) {
        continue;
      }
      const auto center = local_mesh.cell_center(local_cell);
      const auto logical_tangent_coordinate =
          normal_axis == 0
              ? svmp::FE::Real{3.0} - center[tangent_axis]
              : center[tangent_axis];
      const bool lower_right =
          logical_tangent_coordinate > svmp::FE::Real{2.25} &&
          center[normal_axis] < svmp::FE::Real{0.2};
      const bool upper_left =
          logical_tangent_coordinate < svmp::FE::Real{0.81} &&
          center[normal_axis] > svmp::FE::Real{0.7};
      if (lower_right) {
        ++local_probe_counts[0];
        local_probe_owner_plus_one[0] = rank + 1;
      }
      if (upper_left) {
        ++local_probe_counts[1];
        local_probe_owner_plus_one[1] = rank + 1;
      }
    }
    std::array<int, 2> global_probe_counts{};
    std::array<int, 2> global_probe_owner_plus_one{};
    ASSERT_EQ(
        MPI_Allreduce(local_probe_counts.data(),
                      global_probe_counts.data(),
                      static_cast<int>(local_probe_counts.size()),
                      MPI_INT,
                      MPI_SUM,
                      MPI_COMM_WORLD),
        MPI_SUCCESS);
    ASSERT_EQ(
        MPI_Allreduce(
            local_probe_owner_plus_one.data(),
            global_probe_owner_plus_one.data(),
            static_cast<int>(local_probe_owner_plus_one.size()),
            MPI_INT,
            MPI_MAX,
            MPI_COMM_WORLD),
        MPI_SUCCESS);
    EXPECT_EQ(global_probe_counts,
              (std::array<int, 2>{2, 2}));
    EXPECT_EQ(
        global_probe_owner_plus_one,
        (column_major_cells ? std::array<int, 2>{2, 1}
                            : std::array<int, 2>{1, 2}));
  }

  struct ContactWall {
    int marker = -1;
    int axis = 0;
    svmp::FE::Real coordinate = 0.0;
    svmp::FE::Real outward_normal = 0.0;
  };
  const std::array<int, 4> wall_markers{{
      first_wall_marker,
      second_wall_marker,
      third_wall_marker,
      fourth_wall_marker,
  }};
  std::vector<ContactWall> contact_walls;
  contact_walls.reserve(2u * tangent_axis_count);
  for (std::size_t tangent = 0u;
       tangent < tangent_axis_count;
       ++tangent) {
    const auto axis = tangent_axes[tangent];
    const auto maximum_coordinate =
        spatial_dimension == 2 || axis == (normal_axis + 1) % 3
            ? svmp::FE::Real{3.0}
            : svmp::FE::Real{2.0};
    contact_walls.push_back(ContactWall{
        .marker = wall_markers[2u * tangent],
        .axis = axis,
        .coordinate = 0.0,
        .outward_normal = -1.0,
    });
    contact_walls.push_back(ContactWall{
        .marker = wall_markers[2u * tangent + 1u],
        .axis = axis,
        .coordinate = maximum_coordinate,
        .outward_normal = 1.0,
    });
  }
  ASSERT_EQ(contact_walls.size(),
            static_cast<std::size_t>(
                2 * (spatial_dimension - 1)));

  std::array<int, 6> local_marker_present{};
  constexpr svmp::FE::Real coordinate_tolerance = 1.0e-12;
  const auto physical_boundary_faces =
      svmp::DistributedTopology::global_boundary_faces(
          *mesh, /*owned_only=*/false);
  for (const auto face : physical_boundary_faces) {
    const auto vertices = local_mesh.face_vertices(face);
    ASSERT_EQ(vertices.size(),
              static_cast<std::size_t>(spatial_dimension));
    std::array<bool, 4> on_contact_wall{{true, true, true, true}};
    bool on_lower_anchor = true;
    bool on_upper_anchor = true;
    for (const auto vertex : vertices) {
      const auto point = local_mesh.get_vertex_coords(vertex);
      for (std::size_t wall = 0u;
           wall < contact_walls.size();
           ++wall) {
        on_contact_wall[wall] =
            on_contact_wall[wall] &&
            std::abs(point[contact_walls[wall].axis] -
                     contact_walls[wall].coordinate) <=
                coordinate_tolerance;
      }
      on_lower_anchor =
          on_lower_anchor &&
          std::abs(point[normal_axis]) <= coordinate_tolerance;
      on_upper_anchor =
          on_upper_anchor &&
          std::abs(point[normal_axis] - svmp::FE::Real{1.0}) <=
              coordinate_tolerance;
    }
    bool classified = false;
    for (std::size_t wall = 0u;
         wall < contact_walls.size();
         ++wall) {
      if (on_contact_wall[wall]) {
        mesh->set_boundary_label(face, contact_walls[wall].marker);
        local_marker_present[wall] = 1;
        classified = true;
        break;
      }
    }
    if (classified) {
      continue;
    }
    if (on_lower_anchor) {
      mesh->set_boundary_label(face, lower_anchor_marker);
      local_marker_present[4] = 1;
    } else if (on_upper_anchor) {
      mesh->set_boundary_label(face, upper_anchor_marker);
      local_marker_present[5] = 1;
    } else {
      FAIL() << "Distributed hydrostatic fixture found an "
                "unclassified physical boundary face.";
    }
  }
  std::array<int, 6> global_marker_present{};
  ASSERT_EQ(
      MPI_Allreduce(local_marker_present.data(),
                    global_marker_present.data(),
                    static_cast<int>(local_marker_present.size()),
                    MPI_INT,
                    MPI_MAX,
                    MPI_COMM_WORLD),
      MPI_SUCCESS);
  for (std::size_t wall = 0u;
       wall < contact_walls.size();
       ++wall) {
    EXPECT_EQ(global_marker_present[wall], 1);
  }
  EXPECT_EQ(global_marker_present[4], 1);
  EXPECT_EQ(global_marker_present[5], 1);

  std::array<unsigned long long, 6> local_marker_face_counts{};
  const auto owned_physical_boundary_faces =
      svmp::DistributedTopology::global_boundary_faces(
          *mesh, /*owned_only=*/true);
  for (const auto face : owned_physical_boundary_faces) {
    const auto marker = mesh->boundary_label(face);
    for (std::size_t wall = 0u;
         wall < contact_walls.size();
         ++wall) {
      if (marker == contact_walls[wall].marker) {
        ++local_marker_face_counts[wall];
      }
    }
    if (marker == lower_anchor_marker) {
      ++local_marker_face_counts[4];
    } else if (marker == upper_anchor_marker) {
      ++local_marker_face_counts[5];
    }
  }
  std::array<unsigned long long, 6> global_marker_face_counts{};
  ASSERT_EQ(
      MPI_Allreduce(local_marker_face_counts.data(),
                    global_marker_face_counts.data(),
                    static_cast<int>(
                        local_marker_face_counts.size()),
                    MPI_UNSIGNED_LONG_LONG,
                    MPI_SUM,
                    MPI_COMM_WORLD),
      MPI_SUCCESS);
  const auto expected_contact_wall_face_count =
      spatial_dimension == 2 ? 4u : 16u;
  const auto expected_anchor_face_count =
      spatial_dimension == 2 ? 4u : 8u;
  for (std::size_t wall = 0u;
       wall < contact_walls.size();
       ++wall) {
    EXPECT_EQ(global_marker_face_counts[wall],
              expected_contact_wall_face_count);
  }
  EXPECT_EQ(global_marker_face_counts[4],
            expected_anchor_face_count);
  EXPECT_EQ(global_marker_face_counts[5],
            expected_anchor_face_count);

  const auto& vertex_gids = local_mesh.vertex_gids();
  ASSERT_EQ(vertex_gids.size(), mesh->n_vertices());
  auto local_max_vertex_gid = svmp::gid_t{-1};
  for (const auto gid : vertex_gids) {
    local_max_vertex_gid = std::max(local_max_vertex_gid, gid);
  }
  svmp::gid_t global_max_vertex_gid = svmp::gid_t{-1};
  ASSERT_EQ(MPI_Allreduce(&local_max_vertex_gid,
                          &global_max_vertex_gid,
                          1,
                          MPI_INT64_T,
                          MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_GE(global_max_vertex_gid, svmp::gid_t{0});
  const auto global_vertex_count =
      static_cast<std::size_t>(global_max_vertex_gid + 1);
  std::vector<int> local_owned_cell_vertex_adjacency(
      global_vertex_count, 0);
  for (std::size_t cell = 0u; cell < mesh->n_cells(); ++cell) {
    const auto local_cell = static_cast<svmp::index_t>(cell);
    if (mesh->owner_rank_cell(local_cell) != rank) {
      continue;
    }
    for (const auto vertex : local_mesh.cell_vertices(local_cell)) {
      ASSERT_GE(vertex, svmp::index_t{0});
      ASSERT_LT(static_cast<std::size_t>(vertex),
                vertex_gids.size());
      const auto gid =
          vertex_gids[static_cast<std::size_t>(vertex)];
      ASSERT_GE(gid, svmp::gid_t{0});
      ASSERT_LT(static_cast<std::size_t>(gid),
                global_vertex_count);
      local_owned_cell_vertex_adjacency[
          static_cast<std::size_t>(gid)] = 1;
    }
  }
  std::vector<int> global_owned_cell_vertex_adjacency(
      global_vertex_count, 0);
  ASSERT_LE(global_vertex_count,
            static_cast<std::size_t>(
                std::numeric_limits<int>::max()));
  ASSERT_EQ(MPI_Allreduce(
                local_owned_cell_vertex_adjacency.data(),
                global_owned_cell_vertex_adjacency.data(),
                static_cast<int>(global_vertex_count),
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD),
            MPI_SUCCESS);
  auto shared_vertex_gid = svmp::gid_t{-1};
  for (std::size_t gid = 0u;
       gid < global_owned_cell_vertex_adjacency.size();
       ++gid) {
    if (global_owned_cell_vertex_adjacency[gid] == size) {
      shared_vertex_gid = static_cast<svmp::gid_t>(gid);
      break;
    }
  }
  ASSERT_GE(shared_vertex_gid, svmp::gid_t{0});
  auto local_gauge_gid = std::numeric_limits<svmp::gid_t>::max();
  for (std::size_t vertex = 0u;
       vertex < mesh->n_vertices();
       ++vertex) {
    const auto point = local_mesh.get_vertex_coords(
        static_cast<svmp::index_t>(vertex));
    if (std::abs(point[normal_axis] - gauge_normal_coordinate) <=
        coordinate_tolerance) {
      local_gauge_gid =
          std::min(local_gauge_gid, vertex_gids[vertex]);
    }
  }
  svmp::gid_t gauge_gid =
      std::numeric_limits<svmp::gid_t>::max();
  ASSERT_EQ(MPI_Allreduce(&local_gauge_gid,
                          &gauge_gid,
                          1,
                          MPI_INT64_T,
                          MPI_MIN,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_NE(gauge_gid, std::numeric_limits<svmp::gid_t>::max());
  ASSERT_GE(gauge_gid, svmp::gid_t{0});
  const auto upper_gauge_layer_first_gid =
      spatial_dimension == 2 ? 20 : 36;
  const auto expected_gauge_gid = static_cast<svmp::gid_t>(
      reverse_vertex_numbering
          ? (positive_side ? 0 : upper_gauge_layer_first_gid)
          : (positive_side ? upper_gauge_layer_first_gid : 0));
  EXPECT_EQ(gauge_gid, expected_gauge_gid);

  const auto mesh_field = svmp::MeshFields::attach_field(
      local_mesh,
      svmp::EntityKind::Vertex,
      "phi_physical_hydrostatic_fixed_gauge_mpi",
      svmp::FieldScalarType::Float64,
      1);
  auto* mesh_phi =
      svmp::MeshFields::field_data_as<svmp::real_t>(
          local_mesh, mesh_field);
  ASSERT_NE(mesh_phi, nullptr);
  const auto& coordinates = mesh->X_ref();
  ASSERT_EQ(coordinates.size(),
            static_cast<std::size_t>(spatial_dimension) *
                mesh->n_vertices());
  for (std::size_t vertex = 0u;
       vertex < mesh->n_vertices();
       ++vertex) {
    mesh_phi[vertex] =
        coordinates[static_cast<std::size_t>(spatial_dimension) *
                        vertex +
                    static_cast<std::size_t>(normal_axis)] -
        normal_offset;
  }

  const auto element_type =
      spatial_dimension == 2
          ? svmp::FE::ElementType::Triangle3
          : svmp::FE::ElementType::Tetra4;
  auto scalar_space =
      svmp::FE::spaces::SpaceFactory::create_h1(
          element_type,
          /*order=*/1);
  auto velocity_space =
      svmp::FE::spaces::SpaceFactory::create_vector_h1(
          element_type,
          /*order=*/1,
          /*components=*/spatial_dimension);
  auto system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "phi_physical_hydrostatic_fixed_gauge_mpi",
          .space = scalar_space,
          .components = 1});

  channel_ns::IncompressibleNavierStokesVMSOptions options;
  options.velocity_field_name =
      "u_physical_hydrostatic_fixed_gauge_mpi";
  options.pressure_field_name =
      "p_physical_hydrostatic_fixed_gauge_mpi";
  options.density = density;
  options.viscosity = 0.01;
  options.body_force[normal_axis] = gravity;
  options.enable_convection = false;
  options.enable_vms = false;
  options.jit_policy.enable = false;
  options.velocity_dirichlet.push_back(
      channel_ns::IncompressibleNavierStokesVMSOptions::
          VelocityDirichletBC{
              .boundary_marker =
                  positive_side ? upper_anchor_marker
                                : lower_anchor_marker,
              .value = {0.0, 0.0, 0.0},
          });
  for (const auto& wall : contact_walls) {
    options.velocity_dirichlet.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            VelocityDirichletBC{
                .boundary_marker = wall.marker,
                .value = {0.0, 0.0, 0.0},
                .active_components = {wall.axis == 0,
                                      wall.axis == 1,
                                      wall.axis == 2},
            });
  }
  options.node_pressure_constraints.id_type =
      channel_ns::IncompressibleNavierStokesVMSOptions::
          NodePressureConstraintIdType::GlobalVertexGid;
  options.node_pressure_constraints.values.push_back(
      channel_ns::IncompressibleNavierStokesVMSOptions::
          NodePressureConstraint{
              .node_id =
                  static_cast<svmp::FE::GlobalIndex>(gauge_gid),
              .pressure = 0.0,
          });

  using ContactLine =
      channel_ns::IncompressibleNavierStokesVMSOptions::
          FreeSurfaceContactLine;
  auto free_surface =
      channel_ns::IncompressibleNavierStokesVMSOptions::
          FreeSurfaceBoundary{
              .implementation =
                  channel_ns::FreeSurfaceImplementation::
                      UnfittedLevelSet,
              .interface_marker = interface_marker,
              .level_set_field_name =
                  "phi_physical_hydrostatic_fixed_gauge_mpi",
              .generated_interface_domain_id =
                  "physical_hydrostatic_fixed_gauge_mpi",
              .generated_interface_geometry =
                  channel_ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
              .active_domain =
                  positive_side
                      ? channel_ns::FreeSurfaceActiveDomain::
                            LevelSetPositive
                      : channel_ns::FreeSurfaceActiveDomain::
                            LevelSetNegative,
              .external_pressure = external_pressure,
              .surface_tension = 1.0,
              .small_cut_aggregation = false,
  };
  for (const auto& wall : contact_walls) {
    free_surface.contact_lines.push_back(
        ContactLine{
            .configuration = ContactLine::DynamicRenE{
                .wall_boundary_marker = wall.marker,
                .contact_line_marker = -1,
                .equilibrium_contact_angle_radians = contact_angle,
                .wall_normal = {
                    wall.axis == 0 ? wall.outward_normal : 0.0,
                    wall.axis == 1 ? wall.outward_normal : 0.0,
                    wall.axis == 2 ? wall.outward_normal : 0.0},
                .mobility = 1.0,
                .slip_length = 1.0,
            }});
  }
  options.free_surface.push_back(std::move(free_surface));

  channel_ns::IncompressibleNavierStokesVMSModule module(
      velocity_space, scalar_space, std::move(options));
  module.registerOn(*system);
  const auto velocity = system->findFieldByName(
      "u_physical_hydrostatic_fixed_gauge_mpi");
  const auto pressure = system->findFieldByName(
      "p_physical_hydrostatic_fixed_gauge_mpi");
  ASSERT_NE(velocity, svmp::FE::INVALID_FIELD_ID);
  ASSERT_NE(pressure, svmp::FE::INVALID_FIELD_ID);

  auto setup_options = partitionedWorkflowSetupOptions(rank, size);
  if (dense_global_dof_numbering) {
    setup_options.dof_options.global_numbering =
        svmp::FE::dofs::GlobalNumberingMode::DenseGlobalIds;
  }
  if (highest_rank_dof_ownership) {
    setup_options.dof_options.ownership =
        svmp::FE::dofs::OwnershipStrategy::HighestRank;
  }
  ASSERT_NO_THROW(system->setup(setup_options));
  ASSERT_TRUE(system->dofPermutation());

  const auto solution_size = static_cast<std::size_t>(
      system->dofHandler().getNumDofs());
  ASSERT_LE(solution_size,
            static_cast<std::size_t>(
                std::numeric_limits<int>::max()));
  std::vector<svmp::FE::Real> local_current(solution_size, 0.0);
  std::vector<svmp::FE::Real> local_exact(solution_size, 0.0);
  std::vector<svmp::FE::Real> current(solution_size, 0.0);
  std::vector<svmp::FE::Real> exact_solution(solution_size, 0.0);
  const auto& phi_dofs = system->fieldDofHandler(phi);
  const auto* phi_entity_map = phi_dofs.getEntityDofMap();
  ASSERT_NE(phi_entity_map, nullptr);
  const auto& pressure_dofs = system->fieldDofHandler(pressure);
  const auto* pressure_entity_map =
      pressure_dofs.getEntityDofMap();
  ASSERT_NE(pressure_entity_map, nullptr);
  const auto phi_offset = system->fieldDofOffset(phi);
  const auto pressure_offset = system->fieldDofOffset(pressure);
  ASSERT_GE(phi_offset, 0);
  ASSERT_GE(pressure_offset, 0);
  std::size_t shared_ownership_probe_vertex_count = 0u;
  unsigned long long local_pressure_numbering_mismatch_count = 0u;
  for (std::size_t vertex = 0u;
       vertex < mesh->n_vertices();
       ++vertex) {
    const auto normal_coordinate =
        static_cast<svmp::FE::Real>(
            coordinates[static_cast<std::size_t>(spatial_dimension) *
                            vertex +
                        static_cast<std::size_t>(normal_axis)]);
    const auto signed_coordinate =
        normal_coordinate - normal_offset;
    const auto phi_vertex_dofs =
        phi_entity_map->getVertexDofs(
            static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(phi_vertex_dofs.size(), 1u);
    const auto phi_dof = phi_vertex_dofs.front();
    ASSERT_GE(phi_dof, 0);
    if (phi_dofs.getDofMap().isOwnedDof(phi_dof)) {
      const auto index =
          static_cast<std::size_t>(phi_offset + phi_dof);
      ASSERT_LT(index, solution_size);
      local_current[index] = signed_coordinate;
      local_exact[index] = signed_coordinate;
    }

    const auto pressure_vertex_dofs =
        pressure_entity_map->getVertexDofs(
            static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(pressure_vertex_dofs.size(), 1u);
    const auto pressure_dof = pressure_vertex_dofs.front();
    ASSERT_GE(pressure_dof, 0);
    const auto pressure_vertex_gid = static_cast<svmp::FE::GlobalIndex>(
        vertex_gids[vertex]);
    if (dense_global_dof_numbering) {
      EXPECT_EQ(pressure_dof, pressure_vertex_gid);
    }
    if (pressure_dofs.getDofMap().isOwnedDof(pressure_dof) &&
        pressure_dof != pressure_vertex_gid) {
      ++local_pressure_numbering_mismatch_count;
    }
    bool is_ownership_probe_vertex =
        pressure_vertex_gid == shared_vertex_gid;
    if (spatial_dimension == 2) {
      const auto logical_tangent_coordinate =
          normal_axis == 0
              ? svmp::FE::Real{3.0} -
                    static_cast<svmp::FE::Real>(
                        coordinates[
                            static_cast<std::size_t>(
                                spatial_dimension) *
                                vertex +
                            static_cast<std::size_t>(tangent_axis)])
              : static_cast<svmp::FE::Real>(
                    coordinates[
                        static_cast<std::size_t>(spatial_dimension) *
                            vertex +
                        static_cast<std::size_t>(tangent_axis)]);
      is_ownership_probe_vertex =
          std::abs(normal_coordinate - svmp::FE::Real{0.4}) <=
              coordinate_tolerance &&
          std::abs(logical_tangent_coordinate -
                   svmp::FE::Real{1.55}) <= coordinate_tolerance;
    }
    if (is_ownership_probe_vertex) {
      ++shared_ownership_probe_vertex_count;
      EXPECT_EQ(
          pressure_dofs.getDofMap().getDofOwner(pressure_dof),
          highest_rank_dof_ownership ? 1 : 0);
    }
    if (pressure_dofs.getDofMap().isOwnedDof(pressure_dof)) {
      const auto index =
          static_cast<std::size_t>(pressure_offset + pressure_dof);
      ASSERT_LT(index, solution_size);
      local_exact[index] =
          density * gravity *
          (normal_coordinate - gauge_normal_coordinate);
    }
  }
  EXPECT_EQ(shared_ownership_probe_vertex_count, 1u);
  if (spatial_dimension == 3) {
    ++summary.three_dimensional_shared_vertex_case_count;
  }
  unsigned long long pressure_numbering_mismatch_count = 0u;
  ASSERT_EQ(MPI_Allreduce(
                &local_pressure_numbering_mismatch_count,
                &pressure_numbering_mismatch_count,
                1,
                MPI_UNSIGNED_LONG_LONG,
                MPI_SUM,
                MPI_COMM_WORLD),
            MPI_SUCCESS);
  if (dense_global_dof_numbering) {
    EXPECT_EQ(pressure_numbering_mismatch_count, 0u);
  } else if (pressure_numbering_mismatch_count > 0u) {
    ++summary.owner_contiguous_nonidentity_case_count;
    if (spatial_dimension == 3) {
      ++summary.three_dimensional_owner_contiguous_nonidentity_case_count;
    }
  }
  ASSERT_EQ(MPI_Allreduce(local_current.data(),
                          current.data(),
                          static_cast<int>(solution_size),
                          MPI_DOUBLE,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(local_exact.data(),
                          exact_solution.data(),
                          static_cast<int>(solution_size),
                          MPI_DOUBLE,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  system->updateConstraints(/*time=*/0.0, /*dt=*/0.1);
  system->constraints().distribute(current);
  system->constraints().distribute(exact_solution);
  std::fill(local_current.begin(), local_current.end(), 0.0);
  std::fill(local_exact.begin(), local_exact.end(), 0.0);
  for (const auto field : {phi, velocity, pressure}) {
    const auto field_offset = system->fieldDofOffset(field);
    const auto& field_dofs = system->fieldDofHandler(field);
    ASSERT_GE(field_offset, 0);
    ASSERT_GE(field_dofs.getNumDofs(), 0);
    for (svmp::FE::GlobalIndex dof = 0;
         dof < field_dofs.getNumDofs();
         ++dof) {
      if (!field_dofs.getDofMap().isOwnedDof(dof)) {
        continue;
      }
      const auto index =
          static_cast<std::size_t>(field_offset + dof);
      ASSERT_LT(index, solution_size);
      local_current[index] = current[index];
      local_exact[index] = exact_solution[index];
    }
  }
  std::vector<svmp::FE::Real> constrained_current(
      solution_size, 0.0);
  std::vector<svmp::FE::Real> constrained_exact(
      solution_size, 0.0);
  ASSERT_EQ(MPI_Allreduce(local_current.data(),
                          constrained_current.data(),
                          static_cast<int>(solution_size),
                          MPI_DOUBLE,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(local_exact.data(),
                          constrained_exact.data(),
                          static_cast<int>(solution_size),
                          MPI_DOUBLE,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  current = std::move(constrained_current);
  exact_solution = std::move(constrained_exact);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  sim.backend =
      std::make_unique<svmp::FE::backends::FsilsFactory>(
          /*dofs_per_node=*/spatial_dimension + 2,
          sim.fe_system->dofPermutation(),
          MPI_COMM_WORLD);
  ASSERT_NE(sim.backend, nullptr);
  const auto* distributed_equations =
      sim.fe_system->distributedSparsityIfAvailable("equations");
  ASSERT_NE(distributed_equations, nullptr);
  auto backend_layout_matrix =
      sim.backend->createMatrix(*distributed_equations);
  ASSERT_NE(backend_layout_matrix, nullptr);
  svmp::FE::backends::SolverOptions linear_options;
  linear_options.method =
      svmp::FE::backends::SolverMethod::GMRES;
  linear_options.preconditioner =
      svmp::FE::backends::PreconditionerType::Diagonal;
  linear_options.rel_tol = 1.0e-12;
  linear_options.abs_tol = 1.0e-13;
  linear_options.max_iter = 500;
  sim.linear_solver =
      sim.backend->createLinearSolver(linear_options);
  ASSERT_NE(sim.linear_solver, nullptr);

  auto allocated_history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *sim.backend,
          sim.fe_system->dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/true);
  sim.time_history =
      std::make_unique<svmp::FE::timestepping::TimeHistory>(
          std::move(allocated_history));
  sim.time_history->setTime(0.0);
  sim.time_history->setDt(0.1);
  sim.time_history->setPrevDt(0.1);
  scatterFeOrderedSolution(sim.time_history->u(), current);
  scatterFeOrderedSolution(sim.time_history->uPrev(), current);
  scatterFeOrderedSolution(sim.time_history->uPrev2(), current);
  sim.time_history->uDot().zero();
  sim.time_history->uDDot().zero();
  sim.time_history->updateGhosts();
  const auto owned_rows =
      sim.time_history->u().ownedGlobalRows();
  ASSERT_FALSE(owned_rows.empty());
  EXPECT_LT(owned_rows.size(), solution_size);
  const auto local_owned_row_count =
      static_cast<unsigned long long>(owned_rows.size());
  unsigned long long global_owned_row_count = 0u;
  ASSERT_EQ(MPI_Allreduce(&local_owned_row_count,
                          &global_owned_row_count,
                          1,
                          MPI_UNSIGNED_LONG_LONG,
                          MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  EXPECT_EQ(global_owned_row_count,
            static_cast<unsigned long long>(solution_size));

  std::ostringstream contact_wall_faces_xml;
  std::ostringstream contact_wall_normals_xml;
  for (std::size_t wall_index = 0u;
       wall_index < contact_walls.size();
       ++wall_index) {
    if (wall_index > 0u) {
      contact_wall_faces_xml << "; ";
      contact_wall_normals_xml << "; ";
    }
    const auto& wall = contact_walls[wall_index];
    contact_wall_faces_xml << "contact_wall_" << wall.marker;
    for (int component = 0; component < 3; ++component) {
      if (component > 0) {
        contact_wall_normals_xml << ' ';
      }
      contact_wall_normals_xml
          << (component == wall.axis ? wall.outward_normal : 0.0);
    }
  }
  std::ostringstream parameter_xml;
  parameter_xml << std::setprecision(17) << R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_physical_hydrostatic_fixed_gauge_mpi</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_volume_tolerance>1.0e-11</Static_capillary_volume_tolerance>
    <Static_capillary_projected_gradient_tolerance>2.0e-6</Static_capillary_projected_gradient_tolerance>
    <Static_capillary_pressure_representability_max_residual_norm>2.0e-10</Static_capillary_pressure_representability_max_residual_norm>
    <Static_capillary_pressure_representability_max_relative_distance>2.0e-10</Static_capillary_pressure_representability_max_relative_distance>
    <Static_capillary_physical_equilibrium_max_residual_norm>2.0e-10</Static_capillary_physical_equilibrium_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_residual_norm>2.0e-10</Static_capillary_constant_pressure_kkt_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_relative_distance>2.0e-10</Static_capillary_constant_pressure_kkt_max_relative_distance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="physical_hydrostatic_fixed_gauge_mpi">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_physical_hydrostatic_fixed_gauge_mpi</Level_set_field_name>
      <Generated_interface_domain_id>physical_hydrostatic_fixed_gauge_mpi</Generated_interface_domain_id>
      <Interface_marker>725</Interface_marker>
      <Generated_interface_geometry>LinearCorner</Generated_interface_geometry>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>)xml"
                << (positive_side ? "LevelSetPositive"
                                  : "LevelSetNegative")
                << R"xml(</Active_domain>
      <Small_cut_aggregation>false</Small_cut_aggregation>
      <External_pressure>)xml"
                << external_pressure
                << R"xml(</External_pressure>
      <Surface_tension>1.0</Surface_tension>
      <Contact_line_model>DynamicContactAngle</Contact_line_model>
      <Contact_angle_degrees>90.0</Contact_angle_degrees>
      <Contact_line_wall_face>)xml"
                << contact_wall_faces_xml.str()
                << R"xml(</Contact_line_wall_face>
      <Contact_line_wall_normal>)xml"
                << contact_wall_normals_xml.str()
                << R"xml(</Contact_line_wall_normal>
      <Contact_line_mobility>1.0</Contact_line_mobility>
      <Wall_slip_model>Navier</Wall_slip_model>
      <Wall_slip_length>1.0</Wall_slip_length>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml";
  const auto parameter_text = parameter_xml.str();
  auto params =
      parseMpiWorkflowParametersXml(parameter_text.c_str());
  auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  ASSERT_TRUE(
      requests.front().configuration->static_capillary_equilibrium_enabled);

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle
      lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto initial_report =
      refreshActiveCutIntegrationContextCached(
          sim,
          *params,
          sim.time_history->u(),
          lifecycle,
          refresh_cache,
          "application-driver-mpi-hydrostatic-fixed-gauge-initial");
  ASSERT_TRUE(initial_report.refreshed);
  ASSERT_NE(initial_report.topology_key, 0u);
  auto initial_functionals =
      svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, current, 0.0, 0.0);
  ASSERT_EQ(initial_functionals.size(), 1u);
  ASSERT_TRUE(
      rowHolds(initial_functionals.front().values, GroupChannel::active_volume_qpoints));
  const auto tangent_measure =
      spatial_dimension == 2 ? svmp::FE::Real{3.0}
                             : svmp::FE::Real{6.0};
  const auto expected_volume =
      tangent_measure *
      (positive_side
           ? svmp::FE::Real{1.0} - normal_offset
           : normal_offset);
  const auto active_first_moment =
      svmp::FE::Real{0.5} * tangent_measure *
      (positive_side
           ? svmp::FE::Real{1.0} -
                 normal_offset * normal_offset
           : normal_offset * normal_offset);
  const auto expected_gravitational_energy =
      -density * gravity * active_first_moment;
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_volume),
      expected_volume,
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_gas_surface_energy),
      tangent_measure,
      1.0e-13);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::young_wall_energy),
              svmp::FE::Real{0.0},
              1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::gravitational_energy),
      expected_gravitational_energy,
      2.0e-13);

  const auto pressure_offset_index =
      static_cast<std::size_t>(pressure_offset);
  const auto pressure_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(pressure).getNumDofs());
  const std::vector<svmp::FE::Real>
      expected_pressure_coefficients(
          exact_solution.begin() +
              static_cast<std::ptrdiff_t>(pressure_offset_index),
          exact_solution.begin() +
              static_cast<std::ptrdiff_t>(pressure_offset_index +
                                          pressure_count));
  const auto exact_pressure_certificate =
      evaluateStaticCapillaryPressureCertificate(
          sim,
          exact_solution,
          effectiveStaticCapillaryEquilibriumOptions(requests.front()),
          /*initialize_compatible_pressure=*/false);
  const auto& exact_certificate =
      exact_pressure_certificate.report;
  ASSERT_TRUE(
      probeRecord(exact_pressure_certificate).sampled);
  EXPECT_LE(exact_certificate.residual_norm, 2.0e-12);

  const auto exact_initialized_pressure_certificate =
      evaluateStaticCapillaryPressureCertificate(
          sim,
          exact_solution,
          effectiveStaticCapillaryEquilibriumOptions(requests.front()),
          /*initialize_compatible_pressure=*/true);
  const auto& exact_initialized_report =
      exact_initialized_pressure_certificate.report;
  ASSERT_TRUE(
      probeRecord(exact_initialized_pressure_certificate).initializer.applied);
  ASSERT_TRUE(
      probeRecord(exact_initialized_pressure_certificate).initializer.passed);
  EXPECT_LE(exact_initialized_report.residual_norm, 2.0e-12);
  ASSERT_EQ(
      exact_initialized_pressure_certificate.certified_solution.size(),
      exact_solution.size());
  svmp::FE::Real exact_initializer_pressure_update = 0.0;
  for (std::size_t i = 0u; i < pressure_count; ++i) {
    exact_initializer_pressure_update =
        std::max(
            exact_initializer_pressure_update,
            std::abs(
                exact_initialized_pressure_certificate
                    .certified_solution[pressure_offset_index + i] -
                exact_solution[pressure_offset_index + i]));
  }
  EXPECT_LE(exact_initializer_pressure_update, 2.0e-12);

  bool initialized = false;
  ASSERT_NO_THROW(
      initialized = initializeDiscreteStaticCapillaryEquilibrium(
          sim,
          *params,
          requests,
          lifecycle,
          refresh_cache));
  ASSERT_TRUE(initialized);
  ASSERT_TRUE(
      requests.front().runtime.static_capillary_equilibrium_initialized);

  const auto communicator =
      activeFESystemCommunicator(*sim.fe_system);
  const auto certified_solution =
      capturePostacceptMaintenanceVectorCollectively(
          sim.time_history->u(), communicator);
  const auto pressure_certificate =
      evaluateStaticCapillaryPressureCertificate(
          sim,
          certified_solution,
          effectiveStaticCapillaryEquilibriumOptions(requests.front()),
          /*initialize_compatible_pressure=*/false);
  const auto& certificate = pressure_certificate.report;
  ASSERT_TRUE(
      probeRecord(pressure_certificate).sampled);
  ASSERT_TRUE(probeRecord(pressure_certificate).range.available)
      << probeRecord(pressure_certificate).range.reason;
  EXPECT_TRUE(probeRecord(pressure_certificate).range.converged);
  EXPECT_FALSE(probeRecord(pressure_certificate).range.breakdown);
  EXPECT_LE(probeRecord(pressure_certificate).range.residual_norm,
            2.0e-10);
  EXPECT_LE(probeRecord(pressure_certificate).range.relative_distance,
            2.0e-10);
  EXPECT_LE(certificate.residual_norm, 2.0e-10);
  EXPECT_FALSE(
      probeRecord(pressure_certificate).constant_field_kkt.constraints_preserve_constants);
  EXPECT_FALSE(probeRecord(pressure_certificate).constant_field_kkt.available);

  svmp::FE::Real initializer_pressure_representative_distance =
      0.0;
  for (std::size_t i = 0u;
       i < expected_pressure_coefficients.size();
       ++i) {
    initializer_pressure_representative_distance =
        std::max(
            initializer_pressure_representative_distance,
            std::abs(certified_solution[
                         pressure_offset_index + i] -
                     expected_pressure_coefficients[i]));
  }
  EXPECT_TRUE(std::isfinite(
      initializer_pressure_representative_distance));

  const auto phi_offset_index =
      static_cast<std::size_t>(phi_offset);
  const auto phi_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(phi).getNumDofs());
  svmp::FE::Real phi_update = 0.0;
  for (std::size_t i = 0u; i < phi_count; ++i) {
    phi_update =
        std::max(phi_update,
                 std::abs(certified_solution[
                              phi_offset_index + i] -
                          current[phi_offset_index + i]));
  }
  EXPECT_LE(phi_update, 2.0e-7);

  auto final_functionals =
      svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, certified_solution, 0.0, 0.0);
  ASSERT_EQ(final_functionals.size(), 1u);
  ASSERT_TRUE(
      rowHolds(final_functionals.front().values, GroupChannel::active_volume_qpoints));
  const auto gravitational_energy_error = std::abs(
      rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::gravitational_energy) -
      expected_gravitational_energy);
  const auto volume_error = std::abs(
      rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_volume) -
      expected_volume);
  const auto surface_energy_error = std::abs(
      rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_gas_surface_energy) -
      tangent_measure);
  EXPECT_LE(gravitational_energy_error, 2.0e-10);
  EXPECT_LE(volume_error, 1.0e-11);
  EXPECT_LE(surface_energy_error, 2.0e-10);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::young_wall_energy),
              svmp::FE::Real{0.0},
              1.0e-13);

  for (const auto scalar : {
           static_cast<double>(exact_certificate.residual_norm),
           static_cast<double>(
               exact_initializer_pressure_update),
           static_cast<double>(
               probeRecord(pressure_certificate).range.residual_norm),
           static_cast<double>(
               probeRecord(pressure_certificate).range.relative_distance),
           static_cast<double>(certificate.residual_norm),
           static_cast<double>(
               initializer_pressure_representative_distance),
           static_cast<double>(gravitational_energy_error),
           static_cast<double>(volume_error),
           static_cast<double>(surface_energy_error),
           static_cast<double>(phi_update)}) {
    EXPECT_EQ(globalMinDouble(scalar, communicator),
              globalMaxDouble(scalar, communicator));
  }
  const auto final_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          certified_solution, communicator);
  const auto [minimum_revision, maximum_revision] =
      globalMinMaxUint64(final_revision, communicator);
  EXPECT_EQ(minimum_revision, maximum_revision);

  summary.maximum_pressure_residual =
      std::max(summary.maximum_pressure_residual,
               static_cast<svmp::FE::Real>(
                   probeRecord(pressure_certificate).range.residual_norm));
  summary.maximum_pressure_relative_distance =
      std::max(summary.maximum_pressure_relative_distance,
               static_cast<svmp::FE::Real>(
                   probeRecord(pressure_certificate).range.relative_distance));
  summary.maximum_exact_field_production_residual =
      std::max(summary.maximum_exact_field_production_residual,
               static_cast<svmp::FE::Real>(
                   exact_certificate.residual_norm));
  summary.maximum_production_residual =
      std::max(summary.maximum_production_residual,
               static_cast<svmp::FE::Real>(
                   certificate.residual_norm));
  summary.maximum_initializer_pressure_representative_distance =
      std::max(
          summary.maximum_initializer_pressure_representative_distance,
          initializer_pressure_representative_distance);
  summary.maximum_exact_initializer_pressure_update =
      std::max(summary.maximum_exact_initializer_pressure_update,
               exact_initializer_pressure_update);
  summary.maximum_gravitational_energy_error =
      std::max(summary.maximum_gravitational_energy_error,
               gravitational_energy_error);
  summary.maximum_volume_error =
      std::max(summary.maximum_volume_error, volume_error);
  summary.maximum_surface_energy_error =
      std::max(summary.maximum_surface_energy_error,
               surface_energy_error);
  summary.maximum_phi_update =
      std::max(summary.maximum_phi_update, phi_update);
}

} // namespace

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     HydrostaticGravityWithFixedPressureGaugeMatchesAcrossTwoRankPartition)
{
  // Exhaustive matrix: every partition, vertex numbering, DOF ownership and
  // FE global numbering variant of every serial-twin case (960 cases, about
  // 45 minutes). Kept for the frozen WP-4 qualification registries, which
  // gate its properties; the default CTest entry excludes it and runs the
  // covering matrices below instead (see Tests/CMakeLists.txt).
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP()
        << "This hydrostatic fixed-gauge fixture requires two ranks.";
  }

  MpiWorkflowScopedEnvVar conservative_balance_diagnostic(
      "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC",
      std::string("1"));

  const auto& normal_offsets = kHydrostaticNormalOffsets;
  constexpr std::size_t partition_layout_count = 2u;
  constexpr std::size_t vertex_numbering_count = 2u;
  constexpr std::size_t normal_axis_count = 2u;
  constexpr std::size_t three_dimensional_normal_axis_count = 3u;
  constexpr std::size_t dof_ownership_strategy_count = 2u;
  constexpr std::size_t fe_global_numbering_mode_count = 2u;
  HydrostaticFixedGaugeMpiSummary summary;

  struct HydrostaticMeshVariant {
    int spatial_dimension = 2;
    int normal_axis = 0;
    bool reverse_vertex_numbering = false;
    bool alternate_cell_order = false;
    bool highest_rank_dof_ownership = false;
    bool dense_global_dof_numbering = false;
  };
  std::vector<HydrostaticMeshVariant> mesh_variants;
  const auto two_dimensional_mesh_variant_count =
      partition_layout_count * vertex_numbering_count * normal_axis_count *
      dof_ownership_strategy_count * fe_global_numbering_mode_count;
  const auto three_dimensional_mesh_variant_count =
      partition_layout_count * vertex_numbering_count *
      three_dimensional_normal_axis_count * dof_ownership_strategy_count *
      fe_global_numbering_mode_count;
  mesh_variants.reserve(two_dimensional_mesh_variant_count +
                        three_dimensional_mesh_variant_count);
  for (std::size_t mesh_variant = 0u;
       mesh_variant < two_dimensional_mesh_variant_count;
       ++mesh_variant) {
    mesh_variants.push_back(HydrostaticMeshVariant{
        .spatial_dimension = 2,
        .normal_axis = static_cast<int>(mesh_variant % normal_axis_count),
        .reverse_vertex_numbering =
            ((mesh_variant / normal_axis_count) % vertex_numbering_count) !=
            0u,
        .alternate_cell_order =
            ((mesh_variant /
              (normal_axis_count * vertex_numbering_count)) %
             partition_layout_count) != 0u,
        .highest_rank_dof_ownership =
            ((mesh_variant /
              (normal_axis_count * vertex_numbering_count *
               partition_layout_count)) %
             dof_ownership_strategy_count) != 0u,
        .dense_global_dof_numbering =
            (mesh_variant /
             (normal_axis_count * vertex_numbering_count *
              partition_layout_count * dof_ownership_strategy_count)) != 0u,
    });
  }
  for (std::size_t mesh_variant = 0u;
       mesh_variant < three_dimensional_mesh_variant_count;
       ++mesh_variant) {
    mesh_variants.push_back(HydrostaticMeshVariant{
        .spatial_dimension = 3,
        .normal_axis = static_cast<int>(
            mesh_variant % three_dimensional_normal_axis_count),
        .reverse_vertex_numbering =
            ((mesh_variant / three_dimensional_normal_axis_count) %
             vertex_numbering_count) != 0u,
        .alternate_cell_order =
            ((mesh_variant /
              (three_dimensional_normal_axis_count *
               vertex_numbering_count)) %
             partition_layout_count) != 0u,
        .highest_rank_dof_ownership =
            ((mesh_variant /
              (three_dimensional_normal_axis_count *
               vertex_numbering_count * partition_layout_count)) %
             dof_ownership_strategy_count) != 0u,
        .dense_global_dof_numbering =
            (mesh_variant /
             (three_dimensional_normal_axis_count *
              vertex_numbering_count * partition_layout_count *
              dof_ownership_strategy_count)) != 0u,
    });
  }

  for (const auto& mesh_variant : mesh_variants) {
    for (const bool positive_side : {false, true}) {
      for (const auto normal_offset : normal_offsets) {
        for (const svmp::FE::Real gravity_direction :
             {svmp::FE::Real{-1.0}, svmp::FE::Real{1.0}}) {
          runHydrostaticFixedGaugeMpiCase(
              HydrostaticFixedGaugeMpiCase{
                  .spatial_dimension = mesh_variant.spatial_dimension,
                  .normal_axis = mesh_variant.normal_axis,
                  .reverse_vertex_numbering =
                      mesh_variant.reverse_vertex_numbering,
                  .alternate_cell_order = mesh_variant.alternate_cell_order,
                  .highest_rank_dof_ownership =
                      mesh_variant.highest_rank_dof_ownership,
                  .dense_global_dof_numbering =
                      mesh_variant.dense_global_dof_numbering,
                  .positive_side = positive_side,
                  .normal_offset = normal_offset,
                  .gravity_direction = gravity_direction,
              },
              summary);
          if (::testing::Test::HasFatalFailure()) {
            return;
          }
        }
      }
    }
  }

  EXPECT_EQ(summary.two_dimensional_case_count, 384u);
  EXPECT_EQ(summary.three_dimensional_case_count, 576u);
  EXPECT_EQ(summary.case_count, 960u);
  EXPECT_EQ(summary.owner_contiguous_nonidentity_case_count,
            summary.case_count / fe_global_numbering_mode_count);
  EXPECT_EQ(summary.three_dimensional_owner_contiguous_nonidentity_case_count,
            summary.three_dimensional_case_count /
                fe_global_numbering_mode_count);
  EXPECT_EQ(summary.three_dimensional_shared_vertex_case_count,
            summary.three_dimensional_case_count);
  RecordProperty("wp4_hydrostatic_mpi_rank_count", size);
  RecordProperty("wp4_hydrostatic_mpi_partition_layout_count",
                 partition_layout_count);
  RecordProperty("wp4_hydrostatic_mpi_global_vertex_numbering_count",
                 vertex_numbering_count);
  RecordProperty("wp4_hydrostatic_mpi_dof_ownership_strategy_count",
                 dof_ownership_strategy_count);
  RecordProperty("wp4_hydrostatic_mpi_fe_global_numbering_mode_count",
                 fe_global_numbering_mode_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_owner_contiguous_nonidentity_case_count",
      summary.owner_contiguous_nonidentity_case_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_three_dimensional_partition_layout_count",
      partition_layout_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_three_dimensional_global_vertex_numbering_count",
      vertex_numbering_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_three_dimensional_dof_ownership_strategy_count",
      dof_ownership_strategy_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_three_dimensional_fe_global_numbering_mode_count",
      fe_global_numbering_mode_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_three_dimensional_owner_contiguous_nonidentity_"
      "case_count",
      summary.three_dimensional_owner_contiguous_nonidentity_case_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_three_dimensional_shared_vertex_case_count",
      summary.three_dimensional_shared_vertex_case_count);
  RecordProperty("wp4_hydrostatic_mpi_spatial_dimension", 3);
  RecordProperty("wp4_hydrostatic_mpi_spatial_dimension_count", 2);
  RecordProperty("wp4_hydrostatic_mpi_coordinate_direction_count", 3);
  RecordProperty("wp4_hydrostatic_mpi_dimension_coordinate_pair_count", 5);
  RecordProperty("wp4_hydrostatic_mpi_wall_orientation_count", 3);
  RecordProperty("wp4_hydrostatic_mpi_active_side_count", 2);
  RecordProperty("wp4_hydrostatic_mpi_cut_offset_count",
                 normal_offsets.size());
  RecordProperty("wp4_hydrostatic_mpi_gravity_direction_count", 2);
  RecordProperty("wp4_hydrostatic_mpi_two_dimensional_case_count",
                 summary.two_dimensional_case_count);
  RecordProperty("wp4_hydrostatic_mpi_three_dimensional_case_count",
                 summary.three_dimensional_case_count);
  RecordProperty("wp4_hydrostatic_mpi_fixed_zero_pressure_gauge_case_count",
                 summary.case_count);
  RecordProperty("wp4_hydrostatic_mpi_matrix_case_count", summary.case_count);
  RecordProperty(
      "wp4_hydrostatic_mpi_pressure_representability_residual_norm",
      summary.maximum_pressure_residual);
  RecordProperty("wp4_hydrostatic_mpi_pressure_relative_distance",
                 summary.maximum_pressure_relative_distance);
  RecordProperty(
      "wp4_hydrostatic_mpi_exact_field_production_residual_norm",
      summary.maximum_exact_field_production_residual);
  RecordProperty("wp4_hydrostatic_mpi_production_residual_norm",
                 summary.maximum_production_residual);
  RecordProperty(
      "wp4_hydrostatic_mpi_initializer_pressure_representative_distance",
      summary.maximum_initializer_pressure_representative_distance);
  RecordProperty(
      "wp4_hydrostatic_mpi_exact_initializer_pressure_update",
      summary.maximum_exact_initializer_pressure_update);
  RecordProperty("wp4_hydrostatic_mpi_gravitational_energy_error",
                 summary.maximum_gravitational_energy_error);
  RecordProperty("wp4_hydrostatic_mpi_volume_error",
                 summary.maximum_volume_error);
  RecordProperty("wp4_hydrostatic_mpi_surface_energy_error",
                 summary.maximum_surface_energy_error);
  RecordProperty("wp4_hydrostatic_mpi_maximum_phi_update",
                 summary.maximum_phi_update);
}

namespace {

// Covering design of the two-rank hydrostatic fixed-gauge matrix, the default
// CTest workload. Every physical case of the serial twin
// StaticCapillaryInitializationBalancesHydrostaticGravityWithFixedPressureGauge
// (normal axis, active side, cut offset, gravity direction: 24 cases in 2D, 36
// in 3D) runs once, in the serial twin's order, with one partition and
// numbering variant given by the bit mask of the case:
//   1: alternate cell order (the other block partition layout),
//   2: reversed global vertex numbering,
//   4: highest-rank DOF ownership,
//   8: dense global DOF ids.
// Within each dimension the masks give
//   - all 16 variant combinations;
//   - for each normal axis, every (cell order, active side, cut offset)
//     combination, so each partition layout meets every interface position,
//     including an interface inside one rank's block and a rank whose block is
//     entirely inactive;
//   - every (cell order, vertex numbering, DOF ownership, active side)
//     combination, which puts the pressure gauge vertex on either rank with
//     either owner;
//   - every value of each numbering and ownership flag together with every
//     normal axis, active side, cut offset and gravity direction.
// verifyHydrostaticCoveringDesign() checks these properties. The exhaustive
// product of all 16 variants with every case (960 cases) remains available as
// HydrostaticGravityWithFixedPressureGaugeMatchesAcrossTwoRankPartition.
constexpr std::array<std::uint8_t, 24> kHydrostaticCoveringVariants2D{{
    15, 2, 0, 11, 7, 12, 11, 6, 8, 13, 12, 1,
    9, 4, 6, 5, 10, 1, 5, 8, 14, 3, 10, 7,
}};
constexpr std::array<std::uint8_t, 36> kHydrostaticCoveringVariants3D{{
    14, 3, 11, 14, 0, 9, 7, 2, 12, 13, 1, 0,
    5, 10, 12, 13, 10, 7, 4, 13, 6, 1, 0, 11,
    12, 3, 13, 8, 12, 15, 9, 2, 0, 15, 5, 14,
}};

[[nodiscard]] std::vector<HydrostaticFixedGaugeMpiCase>
hydrostaticCoveringCases(int spatial_dimension)
{
  const std::uint8_t* masks = spatial_dimension == 2
                                  ? kHydrostaticCoveringVariants2D.data()
                                  : kHydrostaticCoveringVariants3D.data();
  std::vector<HydrostaticFixedGaugeMpiCase> cases;
  cases.reserve(static_cast<std::size_t>(12 * spatial_dimension));
  std::size_t index = 0u;
  for (int normal_axis = 0; normal_axis < spatial_dimension; ++normal_axis) {
    for (const bool positive_side : {false, true}) {
      for (const auto normal_offset : kHydrostaticNormalOffsets) {
        for (const svmp::FE::Real gravity_direction :
             {svmp::FE::Real{-1.0}, svmp::FE::Real{1.0}}) {
          const auto mask = masks[index++];
          cases.push_back(HydrostaticFixedGaugeMpiCase{
              .spatial_dimension = spatial_dimension,
              .normal_axis = normal_axis,
              .reverse_vertex_numbering = (mask & 2u) != 0u,
              .alternate_cell_order = (mask & 1u) != 0u,
              .highest_rank_dof_ownership = (mask & 4u) != 0u,
              .dense_global_dof_numbering = (mask & 8u) != 0u,
              .positive_side = positive_side,
              .normal_offset = normal_offset,
              .gravity_direction = gravity_direction,
          });
        }
      }
    }
  }
  return cases;
}

void verifyHydrostaticCoveringDesign(
    const std::vector<HydrostaticFixedGaugeMpiCase>& cases,
    int spatial_dimension)
{
  ASSERT_EQ(cases.size(), static_cast<std::size_t>(12 * spatial_dimension));
  const auto offset_index = [](const HydrostaticFixedGaugeMpiCase& c) {
    for (std::size_t i = 0u; i < kHydrostaticNormalOffsets.size(); ++i) {
      if (c.normal_offset == kHydrostaticNormalOffsets[i]) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };
  const auto layout = [](const HydrostaticFixedGaugeMpiCase& c) {
    return static_cast<int>(c.alternate_cell_order);
  };
  const auto numbering = [](const HydrostaticFixedGaugeMpiCase& c) {
    return static_cast<int>(c.reverse_vertex_numbering);
  };
  const auto ownership = [](const HydrostaticFixedGaugeMpiCase& c) {
    return static_cast<int>(c.highest_rank_dof_ownership);
  };
  const auto global_ids = [](const HydrostaticFixedGaugeMpiCase& c) {
    return static_cast<int>(c.dense_global_dof_numbering);
  };
  const auto side = [](const HydrostaticFixedGaugeMpiCase& c) {
    return static_cast<int>(c.positive_side);
  };
  const auto gravity = [](const HydrostaticFixedGaugeMpiCase& c) {
    return static_cast<int>(c.gravity_direction > svmp::FE::Real{0.0});
  };
  const auto axis = [](const HydrostaticFixedGaugeMpiCase& c) {
    return c.normal_axis;
  };
  const auto expect_all = [&](const std::string& name,
                              const auto& key_of,
                              std::size_t expected) {
    std::set<std::vector<int>> seen;
    for (const auto& c : cases) {
      seen.insert(key_of(c));
    }
    EXPECT_EQ(seen.size(), expected)
        << "spatial_dimension=" << spatial_dimension << " coverage of "
        << name;
  };
  const auto axes = static_cast<std::size_t>(spatial_dimension);
  expect_all("all variant combinations",
             [&](const auto& c) {
               return std::vector<int>{
                   layout(c), numbering(c), ownership(c), global_ids(c)};
             },
             16u);
  expect_all("normal axis x cell order x active side x cut offset",
             [&](const auto& c) {
               return std::vector<int>{
                   axis(c), layout(c), side(c), offset_index(c)};
             },
             axes * 12u);
  expect_all("cell order x vertex numbering x DOF ownership x active side",
             [&](const auto& c) {
               return std::vector<int>{
                   layout(c), numbering(c), ownership(c), side(c)};
             },
             16u);
  using CaseKey = int (*)(const HydrostaticFixedGaugeMpiCase&);
  const std::array<std::pair<const char*, CaseKey>, 3> flags{{
      {"vertex numbering", +numbering},
      {"DOF ownership", +ownership},
      {"global DOF ids", +global_ids},
  }};
  const std::array<std::tuple<const char*, CaseKey, std::size_t>, 4>
      physical{{
          {"normal axis", +axis, axes},
          {"active side", +side, 2u},
          {"cut offset", +offset_index, kHydrostaticNormalOffsets.size()},
          {"gravity direction", +gravity, 2u},
      }};
  for (const auto& [flag_name, flag] : flags) {
    for (const auto& [physical_name, value, count] : physical) {
      expect_all(std::string(flag_name) + " x " + physical_name,
                 [&](const auto& c) {
                   return std::vector<int>{flag(c), value(c)};
                 },
                 2u * count);
    }
  }
}

// Runs the covering cases of one dimension (one normal axis when
// `normal_axis` >= 0) and records their properties under `prefix`.
void runHydrostaticCoveringMatrix(int spatial_dimension,
                                  int normal_axis,
                                  const std::string& prefix)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP()
        << "This hydrostatic fixed-gauge fixture requires two ranks.";
  }
  MpiWorkflowScopedEnvVar conservative_balance_diagnostic(
      "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC",
      std::string("1"));

  const auto cases = hydrostaticCoveringCases(spatial_dimension);
  verifyHydrostaticCoveringDesign(cases, spatial_dimension);
  if (::testing::Test::HasFatalFailure()) {
    return;
  }

  HydrostaticFixedGaugeMpiSummary summary;
  std::size_t owner_contiguous_case_count = 0u;
  for (const auto& hydrostatic_case : cases) {
    if (normal_axis >= 0 && hydrostatic_case.normal_axis != normal_axis) {
      continue;
    }
    if (!hydrostatic_case.dense_global_dof_numbering) {
      ++owner_contiguous_case_count;
    }
    runHydrostaticFixedGaugeMpiCase(hydrostatic_case, summary);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }

  const auto expected_case_count =
      normal_axis >= 0 ? std::size_t{12u}
                       : static_cast<std::size_t>(12 * spatial_dimension);
  EXPECT_EQ(summary.case_count, expected_case_count);
  EXPECT_EQ(spatial_dimension == 2 ? summary.two_dimensional_case_count
                                   : summary.three_dimensional_case_count,
            expected_case_count);
  // Owner-contiguous numbering differs from the global vertex ids in every
  // case, as in the exhaustive matrix.
  EXPECT_EQ(summary.owner_contiguous_nonidentity_case_count,
            owner_contiguous_case_count);
  if (spatial_dimension == 3) {
    EXPECT_EQ(
        summary.three_dimensional_owner_contiguous_nonidentity_case_count,
        owner_contiguous_case_count);
    EXPECT_EQ(summary.three_dimensional_shared_vertex_case_count,
              expected_case_count);
  }

  using ::testing::Test;
  Test::RecordProperty(prefix + "rank_count", size);
  Test::RecordProperty(prefix + "spatial_dimension", spatial_dimension);
  Test::RecordProperty(prefix + "normal_axis", normal_axis);
  Test::RecordProperty(prefix + "case_count", summary.case_count);
  Test::RecordProperty(prefix + "owner_contiguous_nonidentity_case_count",
                       summary.owner_contiguous_nonidentity_case_count);
  Test::RecordProperty(prefix + "pressure_representability_residual_norm",
                       summary.maximum_pressure_residual);
  Test::RecordProperty(prefix + "pressure_relative_distance",
                       summary.maximum_pressure_relative_distance);
  Test::RecordProperty(prefix + "exact_field_production_residual_norm",
                       summary.maximum_exact_field_production_residual);
  Test::RecordProperty(prefix + "production_residual_norm",
                       summary.maximum_production_residual);
  Test::RecordProperty(
      prefix + "initializer_pressure_representative_distance",
      summary.maximum_initializer_pressure_representative_distance);
  Test::RecordProperty(prefix + "exact_initializer_pressure_update",
                       summary.maximum_exact_initializer_pressure_update);
  Test::RecordProperty(prefix + "gravitational_energy_error",
                       summary.maximum_gravitational_energy_error);
  Test::RecordProperty(prefix + "volume_error", summary.maximum_volume_error);
  Test::RecordProperty(prefix + "surface_energy_error",
                       summary.maximum_surface_energy_error);
  Test::RecordProperty(prefix + "maximum_phi_update",
                       summary.maximum_phi_update);
}

} // namespace

// The covering matrix is split by dimension and normal axis so that CTest
// shards run the 3D cases (about 4.5 s each on two ranks) side by side.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     HydrostaticFixedGaugeCoveringMatrixMatchesAcrossTwoRankPartition2D)
{
  runHydrostaticCoveringMatrix(
      /*spatial_dimension=*/2, /*normal_axis=*/-1,
      "wp4_hydrostatic_mpi_covering_2d_");
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     HydrostaticFixedGaugeCoveringMatrixMatchesAcrossTwoRankPartition3DAxis0)
{
  runHydrostaticCoveringMatrix(
      /*spatial_dimension=*/3, /*normal_axis=*/0,
      "wp4_hydrostatic_mpi_covering_3d_axis0_");
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     HydrostaticFixedGaugeCoveringMatrixMatchesAcrossTwoRankPartition3DAxis1)
{
  runHydrostaticCoveringMatrix(
      /*spatial_dimension=*/3, /*normal_axis=*/1,
      "wp4_hydrostatic_mpi_covering_3d_axis1_");
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     HydrostaticFixedGaugeCoveringMatrixMatchesAcrossTwoRankPartition3DAxis2)
{
  runHydrostaticCoveringMatrix(
      /*spatial_dimension=*/3, /*normal_axis=*/2,
      "wp4_hydrostatic_mpi_covering_3d_axis2_");
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ActiveCutRefreshUsesCommunicatorWideSortedBoundaryMarkerUnion)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2)
      << "This boundary-marker union test requires exactly two MPI ranks.";

  auto mesh = makePartitionedQuadStripWithRankDisjointWallMarkers();
  ASSERT_GT(mesh->n_ghost_vertices(), 0u);

  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_field),
            nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto phase = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phase", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  svmp::Physics::test::FunctionalGroupDeclarationBuilder functional_declaration(
      721, phi, "mpi_disjoint_wall_interface",
      "ApplicationDriverLevelSetWorkflowsMPI.FunctionalFixture");
  functional_declaration.velocityField(velocity)
      .side(svmp::FE::geometry::CutIntegrationSide::Negative)
      .coefficient("surface_tension", svmp::FE::Real{0.75});
  const svmp::FE::Real equilibrium_angle =
      std::acos(svmp::FE::Real{2.0} / svmp::FE::Real{3.0});
  for (const int marker : {static_cast<int>(kLeftOnlyWall),
                           static_cast<int>(kRightOnlyWall)}) {
    functional_declaration.wall(marker, equilibrium_angle)
        .contactWall(marker, equilibrium_angle,
                     svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                     svmp::FE::Real{0.5}, svmp::FE::Real{0.2},
                     svmp::FE::Real{0.4});
  }
  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      functional_declaration.build(),
      velocity_space.get(),
      /*dimension=*/2);

  system->addOperator("equations");
  for (const auto field : {phi, phase, velocity}) {
    system->addCellKernel(
        "equations",
        field,
        field,
        std::make_shared<MpiWorkflowScaledMassKernel>(
            /*matrix_scale=*/1.0,
            /*vector_scale=*/0.0));
  }

  ASSERT_NO_THROW(
      system->setup(partitionedWorkflowSetupOptions(rank, size)));

  const auto local_markers =
      svmp::FE::interfaces::boundaryMarkers(system->meshAccess());
  if (rank == 0) {
    EXPECT_EQ(local_markers,
              (std::vector<int>{kLeftOnlyWall, kLeftOnlyExtraWall}));
  } else {
    EXPECT_EQ(local_markers, (std::vector<int>{kRightOnlyWall}));
  }
  const auto global_markers = communicatorWideBoundaryMarkers(
      system->meshAccess(), activeFESystemCommunicator(*system));
  EXPECT_EQ(global_markers,
            (std::vector<int>{kLeftOnlyWall,
                              kLeftOnlyExtraWall,
                              kRightOnlyWall}));

  const auto& field_dofs = system->fieldDofHandler(phi);
  const auto* entity_map = field_dofs.getEntityDofMap();
  ASSERT_NE(entity_map, nullptr);
  const auto field_offset = system->fieldDofOffset(phi);
  ASSERT_GE(field_offset, 0);
  const auto solution_size =
      static_cast<std::size_t>(system->dofHandler().getNumDofs());
  std::vector<svmp::FE::Real> local_solution(solution_size, 0.0);
  std::vector<svmp::FE::Real> solution(solution_size, 0.0);
  const auto& coordinates = mesh->X_ref();
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    const auto dofs = entity_map->getVertexDofs(
        static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(dofs.size(), 1u);
    const auto dof = dofs.front();
    ASSERT_GE(dof, 0);
    if (field_dofs.getDofMap().isOwnedDof(dof)) {
      const auto index = static_cast<std::size_t>(field_offset + dof);
      ASSERT_LT(index, local_solution.size());
      local_solution[index] =
          svmp::FE::Real{2.0} *
          (static_cast<svmp::FE::Real>(coordinates[2u * vertex + 1u]) -
           svmp::FE::Real{0.5});
    }
  }
  const auto& velocity_dofs = system->fieldDofHandler(velocity);
  const auto velocity_offset = system->fieldDofOffset(velocity);
  ASSERT_GE(velocity_offset, 0);
  for (svmp::FE::GlobalIndex cell = 0;
       cell < static_cast<svmp::FE::GlobalIndex>(mesh->n_cells());
       ++cell) {
    for (const auto dof : velocity_dofs.getCellDofs(cell)) {
      ASSERT_GE(dof, 0);
      if (!velocity_dofs.getDofMap().isOwnedDof(dof)) {
        continue;
      }
      const auto index = static_cast<std::size_t>(velocity_offset + dof);
      ASSERT_LT(index, local_solution.size());
      local_solution[index] = svmp::FE::Real{0.25};
    }
  }
  MPI_Allreduce(local_solution.data(),
                solution.data(),
                static_cast<int>(solution.size()),
                MPI_DOUBLE,
                MPI_SUM,
                MPI_COMM_WORLD);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  sim.backend =
      std::make_unique<svmp::FE::backends::FsilsFactory>(
          /*dofs_per_node=*/4,
          sim.fe_system->dofPermutation(),
          MPI_COMM_WORLD);
  ASSERT_NE(sim.backend, nullptr);
  const auto* distributed_equations =
      sim.fe_system->distributedSparsityIfAvailable("equations");
  ASSERT_NE(distributed_equations, nullptr);
  auto backend_layout_matrix =
      sim.backend->createMatrix(*distributed_equations);
  ASSERT_NE(backend_layout_matrix, nullptr);
  auto params = parseMpiWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>mpi_disjoint_wall_interface</Generated_interface_domain_id>
      <Interface_marker>721</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  ActiveCutContextRefreshReport report{};
  ASSERT_NO_THROW(
      report = refreshActiveCutIntegrationContextFromSolutionCached(
          sim,
          *params,
          std::span<const svmp::FE::Real>(solution.data(), solution.size()),
          lifecycle,
          refresh_cache,
          "application-driver-mpi-boundary-marker-union-test"));
  EXPECT_TRUE(report.refreshed);
  // The serial eight-cell strip has reference area 32 (the Quad4 parent area
  // is four) and physical area eight.  phi=y-0.5 bisects both exactly.  Ghost
  // cells must remain in each local cut context but must not enter these
  // communicator-global lifecycle/physical totals a second time.
  EXPECT_EQ(report.cell_count, static_cast<std::size_t>(kCellCount));
  EXPECT_EQ(report.interface_fragments,
            static_cast<std::size_t>(kCellCount));
  EXPECT_EQ(report.active_volume_regions,
            static_cast<std::size_t>(kCellCount));
  EXPECT_EQ(report.domain_interface_quadrature_point_count, 16u);
  EXPECT_EQ(report.domain_volume_quadrature_point_count, 96u);
  EXPECT_NEAR(report.negative_volume, 16.0, 1.0e-12);
  EXPECT_NEAR(report.positive_volume, 16.0, 1.0e-12);
  EXPECT_NEAR(report.negative_physical_volume, 4.0, 1.0e-12);
  EXPECT_NEAR(report.positive_physical_volume, 4.0, 1.0e-12);
  EXPECT_NE(report.topology_key, 0u);
  const auto [minimum_refresh_topology, maximum_refresh_topology] =
      globalMinMaxUint64(
          report.topology_key,
          svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_EQ(minimum_refresh_topology, maximum_refresh_topology);
  const auto current_functionals =
      svmp::FE::level_set::functionalGroupLayouts(*sim.fe_system);
  const auto maintenance_functionals =
      levelSetMaintenanceInterfaceValues(sim, solution, 0.0, 0.0, nullptr);
  ASSERT_EQ(maintenance_functionals.size(), 1u);
  EXPECT_NE(
      maintenance_functionals.front().cut_topology_revision, 0u);
  const auto [minimum_cut_topology, maximum_cut_topology] =
      globalMinMaxUint64(
          maintenance_functionals.front().cut_topology_revision,
          svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_EQ(minimum_cut_topology, maximum_cut_topology);

  const auto active_cut_requests = activeCutVolumeRequests(*params);
  ASSERT_EQ(active_cut_requests.size(), 1u);
  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration geometry_request_configuration;
  geometry_request_configuration.transport.level_set.field_name = "phi";
  geometry_request_configuration.volume_cut_request =
      active_cut_requests.front();
  geometry_request_configuration.transport.conservative_phase.enabled = true;
  geometry_request_configuration.transport.conservative_phase.phase_indicator.field_name =
      "phase";
  auto geometry_request = freezeMaintenanceConfiguration(
      std::move(geometry_request_configuration));
  geometry_request.runtime.conservative_phase_initialized = true;
  geometry_request.runtime.conservative_phase_graph =
      svmp::FE::level_set::buildLevelSetP1PhaseTransportGraph(
          *sim.fe_system, phase);
  ASSERT_TRUE(geometry_request.runtime.conservative_phase_graph->success)
      << geometry_request.runtime.conservative_phase_graph->diagnostic;
  ASSERT_TRUE(
      geometry_request.runtime.conservative_phase_graph->distributed);
  ASSERT_TRUE(
      geometry_request.runtime.conservative_phase_graph
          ->replicated_sparse_graph);
  const auto& distributed_graph =
      *geometry_request.runtime.conservative_phase_graph;
  EXPECT_EQ(
      distributed_graph.geometry_revision,
      sim.fe_system->meshAccess().geometryRevision());
  EXPECT_EQ(
      distributed_graph.topology_revision,
      sim.fe_system->meshAccess().topologyRevision());
  EXPECT_EQ(
      distributed_graph.ownership_revision,
      sim.fe_system->meshAccess().ownershipRevision());
  EXPECT_EQ(
      distributed_graph.numbering_revision,
      sim.fe_system->meshAccess().numberingRevision());
  const auto [minimum_graph_geometry, maximum_graph_geometry] =
      globalMinMaxUint64(
          distributed_graph.geometry_revision,
          svmp::MeshComm(MPI_COMM_WORLD));
  const auto [minimum_graph_topology, maximum_graph_topology] =
      globalMinMaxUint64(
          distributed_graph.topology_revision,
          svmp::MeshComm(MPI_COMM_WORLD));
  const auto [minimum_graph_ownership, maximum_graph_ownership] =
      globalMinMaxUint64(
          distributed_graph.ownership_revision,
          svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_TRUE(
      minimum_graph_geometry != maximum_graph_geometry ||
      minimum_graph_topology != maximum_graph_topology ||
      minimum_graph_ownership != maximum_graph_ownership)
      << "The fixture must retain unequal partition-local mesh revision "
         "stamps to exercise cut-context publication.";
  const std::vector<LevelSetMaintenanceRequest>
      geometry_requests{geometry_request};
  int stage_callback_sentinel = 0;
  ASSERT_NO_THROW({
    requireCollectiveLevelSetMaintenanceRequestSchedule(
        geometry_requests,
        LevelSetMaintenanceScheduleStage::
            ProspectiveAcceptedEndpoint,
        /*completed_step=*/3,
        svmp::MeshComm(MPI_COMM_WORLD));
    ++stage_callback_sentinel;
  });
  int every_rank_reached_stage_callback = 0;
  MPI_Allreduce(
      &stage_callback_sentinel,
      &every_rank_reached_stage_callback,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  EXPECT_EQ(every_rank_reached_stage_callback, 1);
  const auto geometry_state =
      canonicalLevelSetMaintenanceGeometryState(
          sim, geometry_requests);
  ASSERT_TRUE(geometry_state.supported);
  ASSERT_FALSE(geometry_state.words.empty());
  EXPECT_TRUE(
      svmp::FE::level_set::
          collectiveLevelSetMaintenanceCanonicalWordsAgree(
              geometry_state.words,
              svmp::MeshComm(MPI_COMM_WORLD)));
  auto drifted_geometry_words = geometry_state.words;
  if (rank + 1 == size) {
    // The canonical stream ends in the final authoritative snapshot
    // revision key.  Alter it on one rank to model live-geometry revision
    // drift without mutating the shared production fixture.
    ++drifted_geometry_words.back();
  }
  EXPECT_FALSE(
      svmp::FE::level_set::
          collectiveLevelSetMaintenanceCanonicalWordsAgree(
              drifted_geometry_words,
              svmp::MeshComm(MPI_COMM_WORLD)));
  const auto* original_context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(original_context, nullptr);
  const auto lifecycle_revision_before_transaction =
      lifecycle.valueRevision();
  const auto constraint_revision_before_transaction =
      sim.fe_system->constraintLayoutRevision();
  const auto sparsity_revision_before_transaction =
      sim.fe_system->sparsityPatternRevision();
  const auto constraint_count_before_transaction =
      sim.fe_system->constraints().numConstraints();
  const auto mesh_revisions_before_transaction =
      mesh->event_bus().revision_state();
  const auto refresh_cache_before_transaction = refresh_cache;
  const auto mesh_phi_count =
      mesh->field_components(mesh_field) *
      mesh->field_entity_count(mesh_field);
  const auto* mesh_phi_data_before_transaction =
      static_cast<const svmp::real_t*>(mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_before_transaction, nullptr);
  const std::vector<svmp::real_t> mesh_phi_before_transaction(
      mesh_phi_data_before_transaction,
      mesh_phi_data_before_transaction + mesh_phi_count);

  auto candidate_solution = solution;
  for (std::size_t field_dof = 0;
       field_dof < static_cast<std::size_t>(field_dofs.getNumDofs());
       ++field_dof) {
    const auto index = static_cast<std::size_t>(field_offset) + field_dof;
    ASSERT_LT(index, candidate_solution.size());
    candidate_solution[index] += svmp::FE::Real{0.2};
  }
  LevelSetMaintenanceGeometryTransaction geometry_transaction(
      sim, lifecycle, refresh_cache, active_cut_requests);
  ActiveCutContextRefreshReport candidate_report{};
  ASSERT_NO_THROW(candidate_report = geometry_transaction.refresh(
                      *params,
                      std::span<const svmp::FE::Real>(
                          candidate_solution.data(),
                          candidate_solution.size())));
  EXPECT_TRUE(candidate_report.refreshed);
  EXPECT_TRUE(geometry_transaction.currentCandidateProducerLinkage(
      *params, candidate_solution, candidate_report).success);
  auto one_rank_stale_candidate = candidate_solution;
  if (rank == 0) {
    const auto changed_index = static_cast<std::size_t>(field_offset);
    ASSERT_LT(changed_index, one_rank_stale_candidate.size());
    one_rank_stale_candidate[changed_index] += svmp::FE::Real{0.03125};
  }
  const auto one_rank_stale_linkage =
      geometry_transaction.currentCandidateProducerLinkage(
          *params, one_rank_stale_candidate, candidate_report);
  EXPECT_FALSE(one_rank_stale_linkage.success);
  EXPECT_EQ(
      one_rank_stale_linkage.diagnostic,
      "current_candidate_producer_linkage_span_signature_mismatch");
  EXPECT_TRUE(geometry_transaction.currentCandidateProducerLinkage(
      *params, candidate_solution, candidate_report).success);
  const auto refreshed_positive_report = geometry_transaction.refresh(
      *params,
      std::span<const svmp::FE::Real>(
          candidate_solution.data(), candidate_solution.size()),
      /*force_rebuild=*/true);
  ASSERT_TRUE(refreshed_positive_report.refreshed);
  EXPECT_TRUE(geometry_transaction.currentCandidateProducerLinkage(
      *params, candidate_solution, refreshed_positive_report).success);
  EXPECT_NE(sim.fe_system->cutIntegrationContext(), original_context);
  EXPECT_TRUE(sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_TRUE(lifecycle.transactionActive());
  ASSERT_NO_THROW(geometry_transaction.rollback());

  EXPECT_EQ(sim.fe_system->cutIntegrationContext(), original_context);
  EXPECT_FALSE(sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());
  EXPECT_EQ(lifecycle.valueRevision(),
            lifecycle_revision_before_transaction);
  EXPECT_EQ(sim.fe_system->constraintLayoutRevision(),
            constraint_revision_before_transaction);
  EXPECT_EQ(sim.fe_system->sparsityPatternRevision(),
            sparsity_revision_before_transaction);
  EXPECT_EQ(sim.fe_system->constraints().numConstraints(),
            constraint_count_before_transaction);
  ASSERT_EQ(refresh_cache.last_signature.has_value(),
            refresh_cache_before_transaction.last_signature.has_value());
  if (refresh_cache.last_signature.has_value()) {
    EXPECT_TRUE(*refresh_cache.last_signature ==
                *refresh_cache_before_transaction.last_signature);
  }
  ASSERT_EQ(
      refresh_cache.last_vector_signature.has_value(),
      refresh_cache_before_transaction.last_vector_signature.has_value());
  if (refresh_cache.last_vector_signature.has_value()) {
    EXPECT_TRUE(*refresh_cache.last_vector_signature ==
                *refresh_cache_before_transaction.last_vector_signature);
  }
  const auto mesh_revisions_after_transaction =
      mesh->event_bus().revision_state();
  EXPECT_EQ(mesh_revisions_after_transaction.geometry,
            mesh_revisions_before_transaction.geometry);
  EXPECT_EQ(mesh_revisions_after_transaction.reference_geometry,
            mesh_revisions_before_transaction.reference_geometry);
  EXPECT_EQ(mesh_revisions_after_transaction.current_geometry,
            mesh_revisions_before_transaction.current_geometry);
  EXPECT_EQ(mesh_revisions_after_transaction.reference_rebase,
            mesh_revisions_before_transaction.reference_rebase);
  EXPECT_EQ(mesh_revisions_after_transaction.topology,
            mesh_revisions_before_transaction.topology);
  EXPECT_EQ(mesh_revisions_after_transaction.ownership,
            mesh_revisions_before_transaction.ownership);
  EXPECT_EQ(mesh_revisions_after_transaction.numbering,
            mesh_revisions_before_transaction.numbering);
  EXPECT_EQ(mesh_revisions_after_transaction.field_layout,
            mesh_revisions_before_transaction.field_layout);
  EXPECT_EQ(mesh_revisions_after_transaction.labels,
            mesh_revisions_before_transaction.labels);
  EXPECT_EQ(mesh_revisions_after_transaction.active_configuration,
            mesh_revisions_before_transaction.active_configuration);
  const auto* mesh_phi_data_after_transaction =
      static_cast<const svmp::real_t*>(mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_after_transaction, nullptr);
  EXPECT_EQ(std::vector<svmp::real_t>(
                mesh_phi_data_after_transaction,
                mesh_phi_data_after_transaction + mesh_phi_count),
            mesh_phi_before_transaction);

  const auto cached_restored_report =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim,
          *params,
          std::span<const svmp::FE::Real>(solution.data(), solution.size()),
          lifecycle,
          refresh_cache,
          "application-driver-mpi-maintenance-transaction-restored");
  EXPECT_FALSE(cached_restored_report.refreshed);
  EXPECT_EQ(sim.fe_system->cutIntegrationContext(), original_context);
  EXPECT_EQ(lifecycle.valueRevision(),
            lifecycle_revision_before_transaction);

  const int local_transaction_restored =
      sim.fe_system->cutIntegrationContext() == original_context &&
              lifecycle.valueRevision() ==
                  lifecycle_revision_before_transaction &&
              mesh_revisions_after_transaction.active_configuration ==
                  mesh_revisions_before_transaction.active_configuration
          ? 1
          : 0;
  int communicator_transaction_restored = 0;
  MPI_Allreduce(&local_transaction_restored,
                &communicator_transaction_restored,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_transaction_restored, 1);

  ASSERT_TRUE(sim.fe_system->dofPermutation());
  auto time_history = svmp::FE::timestepping::TimeHistory::allocate(
      *sim.backend,
      sim.fe_system->dofHandler().getNumDofs(),
      /*history_depth=*/2,
      /*allocate_second_order_state=*/false);
  time_history.setTime(0.10);
  time_history.setDt(0.05);
  time_history.setPrevDt(0.05);
  time_history.setStepIndex(2);
  scatterFeOrderedSolution(time_history.u(), solution);
  scatterFeOrderedSolution(time_history.uPrev(), solution);
  scatterFeOrderedSolution(time_history.uPrev2(), solution);

  const auto accepted_endpoint =
      capturePostacceptMaintenanceVectorCollectively(
          time_history.u(),
          activeFESystemCommunicator(*sim.fe_system));
  EXPECT_EQ(accepted_endpoint, solution);
  const auto previous_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          std::span<const svmp::FE::Real>(
              solution.data(), solution.size()),
          activeFESystemCommunicator(*sim.fe_system));
  const auto endpoint_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          std::span<const svmp::FE::Real>(
              accepted_endpoint.data(),
              accepted_endpoint.size()),
          activeFESystemCommunicator(*sim.fe_system));
  const auto declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations();
  EXPECT_THROW((void)svmp::Physics::test::interfaceStagesAt(
      *sim.fe_system, declarations,
      svmp::FE::timestepping::endpointTimeLevel(0.10),
      rank == 0 ? 0.05 : 0.025, previous_state_revision,
      endpoint_state_revision, solution), std::runtime_error);
  // A channel whose declared wall functional is renamed to one no wall
  // declares is refused on both ranks before any value is evaluated: the
  // evaluation that follows completes on both.
  {
    std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> uncovered(
        declarations.begin(), declarations.end());
    ASSERT_EQ(uncovered.size(), 1u);
    ASSERT_TRUE(uncovered.front().stage_evaluation);
    auto data = *uncovered.front().stage_evaluation;
    ASSERT_FALSE(data.boundary_functionals.empty());
    data.boundary_functionals.front().quantity = "undeclared_wall_quantity";
    uncovered.front().stage_evaluation =
        std::make_shared<const svmp::FE::level_set::InterfaceStageData>(
            std::move(data));
    std::string refusal = "accepted";
    try {
      (void)svmp::Physics::test::interfaceStagesAt(
          *sim.fe_system, uncovered,
          svmp::FE::timestepping::endpointTimeLevel(svmp::FE::Real{0.10}),
          svmp::FE::Real{0.05}, previous_state_revision,
          endpoint_state_revision,
          std::span<const svmp::FE::Real>(solution.data(), solution.size()));
    } catch (const std::invalid_argument& error) {
      refusal = error.what();
    }
    EXPECT_EQ(refusal,
              "[svMultiPhysics::Application] Dynamic contact-stage wall "
              "channels lack their declared wall functionals for marker 721.");
  }
  auto contact_stage_lists = svmp::Physics::test::interfaceStagesAt(
      *sim.fe_system,
      declarations,
      svmp::FE::timestepping::endpointTimeLevel(svmp::FE::Real{0.10}),
      svmp::FE::Real{0.05},
      previous_state_revision,
      endpoint_state_revision,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()));
  ASSERT_EQ(contact_stage_lists.size(), 1u);
  auto& contact_stages = contact_stage_lists.front().stages;
  ASSERT_EQ(contact_stages.size(), 1u);
  const auto contact_stage_constraints =
      svmp::FE::level_set::captureAcceptedStageBoundaryConstraints(
          *sim.fe_system,
          declarations,
          svmp::FE::level_set::stageOnlyRecords(declarations, contact_stage_lists, {}));
  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration contact_protection_request_configuration;
  contact_protection_request_configuration.transport.conservative_phase.phase_indicator.field_name =
      "phi";
  auto contact_protection_request = freezeMaintenanceConfiguration(
      std::move(contact_protection_request_configuration));
  svmp::FE::level_set::LevelSetP1PhaseTransportGraph contact_graph{};
  contact_graph.nodes =
      static_cast<std::size_t>(field_dofs.getNumDofs());
  const auto contact_protected_nodes =
      conservativePhaseContactProtectedNodes(
          *sim.fe_system,
          contact_protection_request,
          contact_graph,
          contact_stage_constraints);
  ASSERT_EQ(contact_protected_nodes.size(), contact_graph.nodes);
  const auto protected_count = static_cast<unsigned long long>(std::count(
      contact_protected_nodes.begin(),
      contact_protected_nodes.end(),
      std::uint8_t{1u}));
  EXPECT_EQ(protected_count, 8u);
  unsigned long long minimum_protected_count = 0u;
  unsigned long long maximum_protected_count = 0u;
  MPI_Allreduce(&protected_count,
                &minimum_protected_count,
                1,
                MPI_UNSIGNED_LONG_LONG,
                MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&protected_count,
                &maximum_protected_count,
                1,
                MPI_UNSIGNED_LONG_LONG,
                MPI_MAX,
                MPI_COMM_WORLD);
  EXPECT_EQ(minimum_protected_count, maximum_protected_count);
  time_history.updateGhosts();
  const auto pre_maintenance_endpoint_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          std::span<const svmp::FE::Real>(
              solution.data(), solution.size()),
          activeFESystemCommunicator(*sim.fe_system));
  EXPECT_EQ(contact_stages.front().endpoint_state_revision,
            pre_maintenance_endpoint_state_revision);
  const auto local_pre_maintenance_revision =
      static_cast<unsigned long long>(
          pre_maintenance_endpoint_state_revision);
  unsigned long long minimum_pre_maintenance_revision = 0u;
  unsigned long long maximum_pre_maintenance_revision = 0u;
  MPI_Allreduce(&local_pre_maintenance_revision,
                &minimum_pre_maintenance_revision,
                1,
                MPI_UNSIGNED_LONG_LONG,
                MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_pre_maintenance_revision,
                &maximum_pre_maintenance_revision,
                1,
                MPI_UNSIGNED_LONG_LONG,
                MPI_MAX,
                MPI_COMM_WORLD);
  EXPECT_EQ(minimum_pre_maintenance_revision,
            maximum_pre_maintenance_revision);
  ASSERT_NO_THROW(
      svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
          std::span(contact_stages),
          pre_maintenance_endpoint_state_revision,
          std::span<const svmp::FE::Real>(
              solution.data(), solution.size()),
          activeFESystemCommunicator(*sim.fe_system),
          svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.binding));
  EXPECT_EQ(
      contact_stages.front().endpoint_state_revision,
      pre_maintenance_endpoint_state_revision);
  ActiveCutContextRefreshReport endpoint_report{};
  ASSERT_NO_THROW(
      endpoint_report = refreshActiveCutIntegrationContextFromSolution(
          sim,
          *params,
          std::span<const svmp::FE::Real>(solution.data(), solution.size()),
          lifecycle,
          "application-driver-mpi-contact-endpoint-finalization-test"));
  EXPECT_TRUE(endpoint_report.refreshed);
  const auto endpoint_snapshot_revision =
      sim.fe_system->cutIntegrationContext()
          ->levelSetGeometrySnapshotRevisionForMarker(721);
  EXPECT_NE(endpoint_snapshot_revision,
            contact_stages.front()
                .geometry_revision.snapshot_revision_key);

  // Decision D47 retired the projection reinitialization that maintained
  // this endpoint; the accepted state is the endpoint itself.
  const auto accepted_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          std::span<const svmp::FE::Real>(solution.data(), solution.size()),
          activeFESystemCommunicator(*sim.fe_system));
  EXPECT_EQ(accepted_state_revision, pre_maintenance_endpoint_state_revision);
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 2u, .time = svmp::FE::Real{0.10}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = pre_maintenance_endpoint_state_revision,
       .state_revision = accepted_state_revision},
      svmp::FE::level_set::stageOnlyRecords(declarations, contact_stage_lists, {}),
      {},
      {},
      functionalGroupCoverageTexts));
  const auto functional_history =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(functional_history.size(), 1u);
  const svmp::FE::level_set::FunctionalGroupRecord functional_record = functional_history.front();
  EXPECT_EQ(functional_record.stamp.step, 2u);
  EXPECT_EQ(
      functional_record.pre_maintenance_state_revision,
      pre_maintenance_endpoint_state_revision);
  EXPECT_EQ(
      functional_record.pre_maintenance_state_revision,
      functional_record.state_revision);
  EXPECT_EQ(functional_record.state_revision,
            accepted_state_revision);
  EXPECT_NE(functional_record.cut_topology_revision, 0u);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(functional_record.values, GroupChannel::liquid_volume), 4.0, 1.0e-12);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(functional_record.values, GroupChannel::liquid_gas_area), 8.0, 1.0e-12);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(functional_record.values, GroupChannel::liquid_gas_surface_energy),
              6.0,
              1.0e-12);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(functional_record.values, GroupChannel::young_wall_energy), -0.5, 1.0e-12);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(functional_record.values, GroupChannel::total_potential), 5.5, 1.0e-12);
  ASSERT_EQ(functional_record.boundaries.size(), 3u);
  for (const auto& wall : functional_record.boundaries) {
    const bool dynamic_wall =
        wall.marker == kLeftOnlyWall ||
        wall.marker == kRightOnlyWall;
    const auto& declared = functional_record.declaration.boundaries;
    EXPECT_EQ(std::any_of(declared.begin(), declared.end(),
                          [&](const auto& boundary) { return boundary.marker == wall.marker; }),
              dynamic_wall);
  }
  ASSERT_FALSE(functional_record.stages.empty());
  const auto& contact_stage = functional_record.stages.back();
  const auto stage_total = [&](std::size_t position) { return rowValue<svmp::FE::Real>(contact_stage.values, position); };
  EXPECT_EQ(
      contact_stage.endpoint_state_revision,
      functional_record.pre_maintenance_state_revision);
  EXPECT_DOUBLE_EQ(contact_stage.stage_level.state_time, svmp::FE::Real{0.10});
  EXPECT_DOUBLE_EQ(contact_stage.stage_level.stage_fraction, svmp::FE::Real{1.0});
  EXPECT_NEAR(stage_total(StageTotal::contact_stage_measure), 2.0, 1.0e-12);
  EXPECT_NEAR(stage_total(StageTotal::contact_stage_line_friction_dissipation),
              0.25,
              1.0e-12);
  EXPECT_NEAR(stage_total(StageTotal::contact_stage_wetted_wall_measure),
              1.0,
              1.0e-12);
  EXPECT_NEAR(stage_total(StageTotal::contact_stage_wall_slip_dissipation),
              0.125,
              1.0e-12);
  EXPECT_NEAR(stage_total(StageTotal::contact_stage_total_dissipation),
              0.375,
              1.0e-12);
  ASSERT_EQ(contact_stage.boundaries.size(), 2u);
  std::size_t contact_qpoints = 0u;
  for (const auto& row : contact_stage.boundaries) {
    const auto& wall = row.values;
    contact_qpoints += rowValue<std::uint64_t>(wall, StageWall::contact_qpoints);
    EXPECT_EQ(rowValue<std::uint64_t>(wall, StageWall::contact_motion),
              static_cast<std::uint64_t>(svmp::FE::interfaces::SignCensus::Positive));
    ASSERT_FALSE(std::holds_alternative<std::monostate>(wall[StageWall::contact_mean_speed]));
    ASSERT_FALSE(std::holds_alternative<std::monostate>(wall[StageWall::contact_mean_constitutive_residual]));
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_mean_speed), 0.25, 1.0e-12);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_mean_constitutive_residual), 0.0, 1.0e-12);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_speed_squared_integral), 0.0625, 1.0e-12);
    EXPECT_EQ(rowValue<std::uint64_t>(wall, StageWall::contact_wetted_wall_qpoints), 2u);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_wetted_wall_measure), 0.5, 1.0e-12);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_wall_slip_speed_squared_integral),
                0.03125,
                1.0e-12);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_wall_slip_dissipation), 0.0625, 1.0e-12);
    ASSERT_FALSE(std::holds_alternative<std::monostate>(wall[StageWall::contact_mean_wall_slip_speed]));
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_mean_wall_slip_speed), 0.25, 1.0e-12);
  }
  EXPECT_EQ(contact_qpoints, 2u);

  const auto* cut_context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(cut_context, nullptr);
  const auto local_retained_negative_rules = static_cast<int>(
      cut_context
          ->generatedVolumeRulesForMarkerAndSide(
              721, svmp::FE::geometry::CutIntegrationSide::Negative)
          .size());
  int summed_rank_local_retained_negative_rules = 0;
  MPI_Allreduce(&local_retained_negative_rules,
                &summed_rank_local_retained_negative_rules,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(local_retained_negative_rules, 5);
  EXPECT_EQ(summed_rank_local_retained_negative_rules, 10)
      << "One ghost-cell rule per rank is intentionally retained for halo "
         "assembly; owned global metrics above must still equal the serial "
         "eight-cell result.";

  const auto contact_rule_count = [&](int boundary_marker) {
    svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key;
    key.source =
        svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
    key.domain_id = "mpi_disjoint_wall_interface";
    key.isovalue = 0.0;
    key.interface_marker = 721;
    key.boundary_marker = boundary_marker;
    const auto marker = svmp::FE::interfaces::
        stableGeneratedInterfaceBoundaryIntersectionMarker(key);
    const auto* context = sim.fe_system->cutIntegrationContext();
    return context == nullptr
               ? 0
               : static_cast<int>(
                     context->interfaceRulesForMarker(marker).size());
  };

  const int local_left_rules = contact_rule_count(kLeftOnlyWall);
  const int local_extra_rules = contact_rule_count(kLeftOnlyExtraWall);
  const int local_right_rules = contact_rule_count(kRightOnlyWall);
  int global_left_rules = 0;
  int global_extra_rules = 0;
  int global_right_rules = 0;
  MPI_Allreduce(&local_left_rules,
                &global_left_rules,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_extra_rules,
                &global_extra_rules,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_right_rules,
                &global_right_rules,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(global_left_rules, 1);
  EXPECT_EQ(global_extra_rules, 0);
  EXPECT_EQ(global_right_rules, 1);

  auto& graph_before_rank_local_invalidation =
      requireCurrentConservativePhaseGraph(
          *sim.fe_system, geometry_request);
  ASSERT_EQ(graph_before_rank_local_invalidation.diagnostic, "ok");
  const auto collective_state_before_rank_local_invalidation =
      graph_before_rank_local_invalidation.collective_state;
  ASSERT_TRUE(collective_state_before_rank_local_invalidation);
  if (rank == 0) {
    mesh->event_bus().notify(svmp::MeshEvent::GeometryChanged);
  } else {
    graph_before_rank_local_invalidation.diagnostic =
        "cached graph sentinel";
  }
  const bool local_graph_is_stale =
      graph_before_rank_local_invalidation.geometry_revision !=
      sim.fe_system->meshAccess().geometryRevision();
  int local_stale_count = local_graph_is_stale ? 1 : 0;
  int global_stale_count = 0;
  MPI_Allreduce(&local_stale_count,
                &global_stale_count,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  ASSERT_EQ(global_stale_count, 1)
      << "Exactly one rank must invalidate its local graph cache stamp.";

  auto& graph_after_collective_rebuild =
      requireCurrentConservativePhaseGraph(
          *sim.fe_system, geometry_request);
  EXPECT_NE(
      graph_after_collective_rebuild.collective_state,
      collective_state_before_rank_local_invalidation);
  EXPECT_EQ(graph_after_collective_rebuild.diagnostic, "ok");
  EXPECT_EQ(
      graph_after_collective_rebuild.geometry_revision,
      sim.fe_system->meshAccess().geometryRevision());
  EXPECT_EQ(
      graph_after_collective_rebuild.topology_revision,
      sim.fe_system->meshAccess().topologyRevision());
  EXPECT_EQ(
      graph_after_collective_rebuild.ownership_revision,
      sim.fe_system->meshAccess().ownershipRevision());
  EXPECT_EQ(
      graph_after_collective_rebuild.numbering_revision,
      sim.fe_system->meshAccess().numberingRevision());
  EXPECT_EQ(
      graph_after_collective_rebuild.dof_layout_revision,
      sim.fe_system->fieldDofHandler(phase).dofLayoutRevision());
  EXPECT_EQ(
      graph_after_collective_rebuild.nodes,
      static_cast<std::size_t>(
          sim.fe_system->fieldDofHandler(phase).getNumDofs()));
  const bool local_rebuild_completed =
      graph_after_collective_rebuild.success &&
      graph_after_collective_rebuild.diagnostic == "ok" &&
      graph_after_collective_rebuild.collective_state !=
          collective_state_before_rank_local_invalidation &&
      graph_after_collective_rebuild.geometry_revision ==
          sim.fe_system->meshAccess().geometryRevision() &&
      graph_after_collective_rebuild.topology_revision ==
          sim.fe_system->meshAccess().topologyRevision() &&
      graph_after_collective_rebuild.ownership_revision ==
          sim.fe_system->meshAccess().ownershipRevision() &&
      graph_after_collective_rebuild.numbering_revision ==
          sim.fe_system->meshAccess().numberingRevision() &&
      graph_after_collective_rebuild.dof_layout_revision ==
          sim.fe_system->fieldDofHandler(phase).dofLayoutRevision() &&
      graph_after_collective_rebuild.nodes ==
          static_cast<std::size_t>(
              sim.fe_system->fieldDofHandler(phase).getNumDofs());
  const int local_rebuild_completed_value =
      local_rebuild_completed ? 1 : 0;
  int every_rank_rebuilt = 0;
  MPI_Allreduce(&local_rebuild_completed_value,
                &every_rank_rebuilt,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(every_rank_rebuilt, 1);

  ASSERT_NE(sim.fe_system->cutIntegrationContext(), nullptr);
  const auto* current_context =
      sim.fe_system->cutIntegrationContext();
  const auto level_set_markers =
      current_context->generatedLevelSetInterfaceMarkers();
  ASSERT_EQ(level_set_markers.size(), 1u);
  const auto* level_set_provenance =
      current_context
          ->findGeneratedLevelSetInterfacePublicationProvenance(
              level_set_markers.front());
  ASSERT_NE(level_set_provenance, nullptr);
  auto level_set_policy_request = level_set_provenance->request;
  if (rank == 0) {
    level_set_policy_request.tolerance *= 2.0;
  }
  auto level_set_policy_candidate =
      std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
  level_set_policy_candidate->addGeneratedInterfaceDomain(
      svmp::FE::interfaces::LevelSetInterfaceDomain(
          std::move(level_set_policy_request)),
      level_set_provenance->volume_side_filter,
      level_set_provenance->publication_domain_id);
  ASSERT_THROW(
      sim.fe_system->setCutIntegrationContext(
          level_set_policy_candidate),
      svmp::FE::InvalidArgumentException);

  const svmp::FE::assembly::
      GeneratedInterfaceBoundaryPublicationProvenance*
          boundary_provenance = nullptr;
  for (const int marker :
       current_context->generatedInterfaceMarkers()) {
    const auto* candidate =
        current_context
            ->findGeneratedInterfaceBoundaryPublicationProvenance(
                marker);
    if (candidate != nullptr &&
        (boundary_provenance == nullptr ||
         candidate->stable_owner_key <
             boundary_provenance->stable_owner_key)) {
      boundary_provenance = candidate;
    }
  }
  ASSERT_NE(boundary_provenance, nullptr);
  auto boundary_policy_request = boundary_provenance->request;
  if (rank == 0) {
    ++boundary_policy_request.quadrature_order;
  }
  auto boundary_policy_candidate =
      std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
  boundary_policy_candidate
      ->addGeneratedInterfaceBoundaryIntersectionDomain(
          svmp::FE::interfaces::
              GeneratedInterfaceBoundaryIntersectionDomain(
                  std::move(boundary_policy_request)));
  ASSERT_THROW(
      sim.fe_system->setCutIntegrationContext(
          boundary_policy_candidate),
      svmp::FE::InvalidArgumentException);

  if (rank == 0) {
    sim.fe_system->addCutIntegrationContextUpdateCallback(
        svmp::FE::systems::CutIntegrationContextUpdateCallback{
            .name = "rank_specific_publication_callback",
            .callback = [](const auto*) {},
        });
  }
  const auto publication_candidate =
      std::make_shared<svmp::FE::assembly::CutIntegrationContext>(
          *sim.fe_system->cutIntegrationContext());
  EXPECT_THROW(
      sim.fe_system->setCutIntegrationContext(publication_candidate),
      svmp::FE::InvalidArgumentException);
}

namespace {

/// The partitioned strip of the accepted-functional recorder's rank-scope
/// goldens: one interface (marker 731) declared as in the serial recorder
/// golden, with the active-volume energy as the only optional channel, so a
/// step with a previous solution carries kinetic work; phi = y - 1/2 on every
/// vertex (the interface crosses both partitions), the velocity 1/2 at the
/// accepted state and 1/4 at the previous one, and the cut context refreshed
/// at the accepted state.
struct RecorderScopeRun {
  application::core::SimulationComponents sim;
  std::unique_ptr<Parameters> params;
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  std::vector<svmp::FE::Real> accepted;
  std::vector<svmp::FE::Real> previous;
  std::uint64_t state_revision{0};
};

/// Builds @p run on MPI_COMM_WORLD (collective: every rank calls it).  A
/// failed setup check is fatal; call it under ASSERT_NO_FATAL_FAILURE.
void buildRecorderScopeRun(RecorderScopeRun& run, int rank, int size)
{
  constexpr int interface_marker = 731;
  auto mesh = makePartitionedQuadStrip();
  ASSERT_GT(mesh->n_ghost_vertices(), 0u);
  (void)svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  // The declaration of the serial recorder golden: the active-volume energy
  // is the only optional channel, so the step carries kinetic work.
  application_test::declared_free_surface_functionals::
      declareFreeSurfaceFunctionalWithForms(
          *system,
          svmp::Physics::test::FunctionalGroupDeclarationBuilder(
              interface_marker, phi, "mpi_recorder_scope",
              "ApplicationDriverLevelSetWorkflowsMPI.RecorderScope")
              .velocityField(velocity)
              .side(svmp::FE::geometry::CutIntegrationSide::Negative)
              .coefficient("surface_tension", svmp::FE::Real{0.65})
              .enable("active_volume_energy")
              .coefficient("density", svmp::FE::Real{2.0})
              .coefficient("gravitational_acceleration",
                           std::array<svmp::FE::Real, 3>{0.0, -1.0, 0.0})
              .coefficient("gravitational_reference_point",
                           std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
              .build(),
          velocity_space.get(),
          /*dimension=*/2);
  ASSERT_NO_THROW(
      system->setup(partitionedWorkflowSetupOptions(rank, size)));

  // phi = y - 1/2 on every vertex (the interface crosses both partitions),
  // the velocity 1/2 at the accepted state and 1/4 at the previous one.
  const auto solution_size =
      static_cast<std::size_t>(system->dofHandler().getNumDofs());
  std::vector<svmp::FE::Real> owned_phi(solution_size, 0.0);
  const auto& phi_dofs = system->fieldDofHandler(phi);
  const auto* phi_entity_map = phi_dofs.getEntityDofMap();
  ASSERT_NE(phi_entity_map, nullptr);
  const auto phi_offset = system->fieldDofOffset(phi);
  ASSERT_GE(phi_offset, 0);
  const auto& coordinates = mesh->X_ref();
  for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
    const auto dofs = phi_entity_map->getVertexDofs(
        static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(dofs.size(), 1u);
    if (!phi_dofs.getDofMap().isOwnedDof(dofs.front())) {
      continue;
    }
    const auto index = static_cast<std::size_t>(phi_offset + dofs.front());
    ASSERT_LT(index, owned_phi.size());
    owned_phi[index] =
        static_cast<svmp::FE::Real>(coordinates[2u * vertex + 1u]) -
        svmp::FE::Real{0.5};
  }
  auto& accepted = run.accepted;
  accepted.assign(solution_size, 0.0);
  MPI_Allreduce(owned_phi.data(),
                accepted.data(),
                static_cast<int>(accepted.size()),
                MPI_DOUBLE,
                MPI_SUM,
                MPI_COMM_WORLD);
  auto& previous = run.previous;
  previous = accepted;
  const auto velocity_offset = system->fieldDofOffset(velocity);
  ASSERT_GE(velocity_offset, 0);
  const auto velocity_count =
      system->fieldDofHandler(velocity).getNumDofs();
  for (svmp::FE::GlobalIndex i = 0; i < velocity_count; ++i) {
    const auto index = static_cast<std::size_t>(velocity_offset + i);
    accepted[index] = svmp::FE::Real{0.5};
    previous[index] = svmp::FE::Real{0.25};
  }

  auto& sim = run.sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto& params = run.params;
  params = parseMpiWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>mpi_recorder_scope</Generated_interface_domain_id>
      <Interface_marker>731</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  const std::span<const svmp::FE::Real> accepted_solution(
      accepted.data(), accepted.size());
  auto& lifecycle = run.lifecycle;
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      accepted_solution,
      lifecycle,
      "application-driver-mpi-recorder-scope"));
  run.state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          accepted_solution, activeFESystemCommunicator(*sim.fe_system));
}

} // namespace

// Byte golden of the rank scope of the accepted-functional recorder's
// records at two ranks (F0.4).  The serial goldens of test_application cannot
// pin it: that binary never initializes MPI.  A first accepted step with
// kinetic work and no previously accepted endpoint prints, in order:
// - the kinetic-work binding record (map entry R2.113, scope root): on the
//   printing rank only, the bytes of the serial golden;
// - the history record (R2.6) and the absolute-mass record (R2.12), each with
//   a wall child line, both of scope every: the same bytes on every rank.
// The console line after the records keeps the precision set before them.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     RecorderPrintsTheBindingRecordOnTheRootAndTheMassRecordOnEveryRank)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This record-scope fixture requires two ranks.";
  }
  if (svmp::FE::rank_log::oopTraceEnabled()) {
    GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
  }

  RecorderScopeRun run;
  ASSERT_NO_FATAL_FAILURE(buildRecorderScopeRun(run, rank, size));
  auto& sim = run.sim;
  const auto state_revision = run.state_revision;
  const std::span<const svmp::FE::Real> accepted_solution(run.accepted);
  const std::span<const svmp::FE::Real> previous_solution(run.previous);

  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange(
      [&] {
        // The attempt's law and level, as the energy participant passes them.
        const auto attempt_law = svmp::FE::timestepping::test::issuedAttemptLaw(
            svmp::FE::timestepping::SchemeKind::BackwardEuler,
            {.step = 1u, .attempt = 0u, .start = 0.0, .end = 0.05, .dt = 0.05});
        ASSERT_NO_THROW((void)svmp::FE::level_set::recordAcceptedFunctionalGroups(
            *sim.fe_system,
            {.stamp = {.step = 1u, .time = svmp::FE::Real{0.05}, .dt = svmp::FE::Real{0.05}},
             .pre_maintenance_state_revision = state_revision,
             .state_revision = state_revision,
             .level = attempt_law.levelOrNull(),
             .law = attempt_law.lawOrNull()},
            {},
            accepted_solution,
            previous_solution,
            functionalGroupCoverageTexts));
      });

  // Every rank prints the history record and the absolute-mass record, each
  // with one child line for the labelled horizontal walls of the strip.
  const std::vector<std::string> every_rank_lines{
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.05 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=11377539649519643957 "
          "state_revision=11377539649519643957 extension_map_revision_available=false "
          "extension_map_revision=0 interface_marker=731 level_set_field=0 velocity_field=1 "
          "capillary_balance_method=unselected capillary_balance_qualification=unselected "
          "geometry_source_id='field:0' geometry_domain_id='mpi_recorder_scope' geometry_isovalue=0 "
          "source_layout_revision=2 source_value_revision=1 mesh_geometry_revision=8378366375073454331 "
          "mesh_topology_revision=9683695365548188298 ownership_revision=15266936757698723507 "
          "numbering_revision=15227311889734229068 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=1792601263639198726 cut_topology_revision=15022285252610601996 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=4 liquid_gas_area=8 wetted_wall_area=8 contact_measure=0 "
          "liquid_gas_surface_energy=5.2 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=5.2 wall_count=1 owner='ApplicationDriverLevelSetWorkflowsMPI.RecorderScope' "
          "active_volume_qpoints=48 active_volume_liquid_measure=4 kinetic_energy=2.0000000000000004 "
          "gravitational_energy=2.0000000000000004 gravitational_potential_power=4 "
          "active_volume_total_energy=4.000000000000001 "
          "energy_law_previous_velocity_revision=13546781538408915314 "
          "energy_law_endpoint_velocity_revision=16956503235468756594 "
          "energy_law_kinetic_before_on_sample_domain=0.5000000000000001 "
          "energy_law_kinetic_after=2.0000000000000004 "
          "energy_law_kinetic_change_on_sample_domain=1.5000000000000004 "
          "energy_law_step_integrated_inertia_work=2.0000000000000004 "
          "energy_law_time_discretization_loss=0.5 energy_law_kinetic_identity_residual=-3.3306690738754696e-16 "
          "energy_law_kinetic_after_on_sample_domain=2.0000000000000004 energy_law_energy_after=2.000000000000001 "
          "energy_law_energy_before=0.5000000000000002 energy_law_remainder=0.5000000000000001 "
          "energy_law_pairing_sum_square=2.2500000000000004 energy_law_pairing_difference_square=0.25000000000000006 "
          "energy_law_identity_left=2.750000000000001 energy_law_kinetic_transport_input=0.5000000000000001 "
          "energy_law_sample_qpoints=48",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_wall_history accepted_step=1 interface_marker=731 wall_marker=4242 "
          "wall_equilibrium_contact_angle_radians=none wall_wetted_area=8 wall_contact_measure=0 "
          "wall_young_energy=0",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=1 interface_marker=731 liquid_volume=4 "
          "liquid_gas_area=8 liquid_gas_surface_energy=5.2 kinetic_energy=2.0000000000000004 "
          "gravitational_energy=2.0000000000000004 gravitational_potential_power=4 "
          "kinetic_energy_before_on_sample_domain=0.5000000000000001 "
          "time_discretization_loss=0.5000000000000001",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass_wall accepted_step=1 interface_marker=731 wall_marker=4242 "
          "wetted_area=8 contact_measure=0",
  };
  std::vector<std::string> expected;
  const bool printing_rank = svmp::FE::rank_log::oopShouldLog();
  if (printing_rank) {
    expected.emplace_back(
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
        "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=1 "
        "reason=no_previously_accepted_endpoint action=record_unbound_and_continue");
  }
  expected.insert(
      expected.end(), every_rank_lines.begin(), every_rank_lines.end());
  if (printing_rank) {
    expected.emplace_back(svmp::FE::test::kConsoleLineAfterPrecisionChange);
  }
  EXPECT_EQ(lines, expected) << "rank " << rank;
  // A mismatch on any rank fails the test on every rank, so rank 0 reports it.
  EXPECT_FALSE(svmp::FE::systems::collectiveAnyTrue(
      lines != expected,
      feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD))))
      << "a rank printed lines other than its golden";
}

// Byte golden of every kinetic-work binding reason the accepted-functional
// recorder prints at two ranks (map entry R2.113, scope root; F2.5), on the
// strip of the test above.  One capture holds eight accepted steps:
// - step 0 is a zero-duration baseline whose velocity endpoints differ (the
//   history then refuses it), step 1 has no previously accepted endpoint and
//   step 2 a previous velocity that is not the recorded endpoint;
// - step 3 binds and step 4 has no kinetic work, so step 5's previous endpoint
//   has none;
// - before step 6 the rank that does not print drops the kinetic work of its
//   latest record: the printing rank binds, the other cannot, so the root
//   prints that another rank failed;
// - before step 7 every rank changes the owner of its latest record's
//   declaration: the root prints the misaligned group, then every rank refuses
//   the latest group.
// The history (R2.6) and absolute-mass (R2.12) records are pinned by the test
// above and left out.  The other rank prints no binding record.  The history
// size is checked on every rank after each step, and a mismatch on any rank
// fails the test on every rank.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     RecorderPrintsEachBindingReasonOnTheRoot)
{
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This record-scope fixture requires two ranks.";
  }
  if (svmp::FE::rank_log::oopTraceEnabled()) {
    GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
  }

  RecorderScopeRun run;
  ASSERT_NO_FATAL_FAILURE(buildRecorderScopeRun(run, rank, size));
  const std::span<const svmp::FE::Real> accepted(run.accepted);
  const std::span<const svmp::FE::Real> previous(run.previous);
  const auto record = [&](std::uint64_t step, svmp::FE::Real time,
                          svmp::FE::Real dt,
                          std::span<const svmp::FE::Real> kinetic_previous) {
    // The attempt's law and level, as the energy participant passes them.
    const auto attempt_law = svmp::FE::timestepping::test::issuedAttemptLaw(
        svmp::FE::timestepping::SchemeKind::BackwardEuler,
        {.step = step, .attempt = 0u, .start = time - dt, .end = time, .dt = dt});
    (void)svmp::FE::level_set::recordAcceptedFunctionalGroups(
        *run.sim.fe_system,
        {.stamp = {.step = step, .time = time, .dt = dt},
         .pre_maintenance_state_revision = run.state_revision,
         .state_revision = run.state_revision,
         .level = attempt_law.levelOrNull(),
         .law = attempt_law.lawOrNull()},
        {}, accepted, kinetic_previous, functionalGroupCoverageTexts);
  };
  // The functional history, written here as no production call writes it.
  auto& history = run.sim.fe_system->attachment<svmp::FE::level_set::FunctionalGroupStore>()
                      .groups.history;
  const bool printing_rank = svmp::FE::rank_log::oopShouldLog();
  std::vector<std::size_t> history_sizes;
  std::string refusal;
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    EXPECT_ANY_THROW(record(0u, 0.0, 0.0, previous));
    history_sizes.push_back(history.size());
    EXPECT_NO_THROW(record(1u, 0.05, 0.05, previous));
    history_sizes.push_back(history.size());
    EXPECT_NO_THROW(record(2u, 0.1, 0.05, previous));
    history_sizes.push_back(history.size());
    EXPECT_NO_THROW(record(3u, 0.15, 0.05, accepted));
    history_sizes.push_back(history.size());
    EXPECT_NO_THROW(record(4u, 0.2, 0.05, {}));
    history_sizes.push_back(history.size());
    EXPECT_NO_THROW(record(5u, 0.25, 0.05, accepted));
    history_sizes.push_back(history.size());
    if (!printing_rank) {
      // The endpoint-difference work group, absent.
      using Channel = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalChannel;
      for (std::size_t k = Channel::energy_law_previous_velocity_revision;
           k <= Channel::energy_law_kinetic_identity_residual; ++k) {
        history.back().values[k] = svmp::FE::RecordValue{};
      }
    }
    EXPECT_NO_THROW(record(6u, 0.3, 0.05, accepted));
    history_sizes.push_back(history.size());
    history.back().declaration.owner =
        "ApplicationDriverLevelSetWorkflowsMPI.RecorderScope.Changed";
    try {
      record(7u, 0.35, 0.05, accepted);
      ADD_FAILURE() << "the misaligned latest group was accepted";
    } catch (const std::runtime_error& error) {
      refusal = error.what();
    }
    history_sizes.push_back(history.size());
  });
  const auto binding_lines = svmp::FE::test::withoutDiagnostics(
      lines,
      {"free_surface_discrete_functional_history", "free_surface_wall_history",
       "functional_absolute_mass", "functional_absolute_mass_wall"});

  const std::string expected_refusal =
      "[svMultiPhysics::Application] Latest accepted free-surface history is "
      "not one complete declaration-aligned provenance group on every rank.";
  const std::vector<std::size_t> expected_sizes{0u, 1u, 2u, 3u, 4u, 5u, 6u, 6u};
  std::vector<std::string> expected;
  if (printing_rank) {
    expected = {
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
            "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=0 "
            "reason=zero_duration_baseline_with_distinct_velocity_endpoints action=record_unbound_and_continue",
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
            "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=1 "
            "reason=no_previously_accepted_endpoint action=record_unbound_and_continue",
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
            "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=2 "
            "reason=previous_velocity_differs_from_recorded_endpoint action=record_unbound_and_continue",
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
            "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=5 "
            "reason=previous_endpoint_without_kinetic_work action=record_unbound_and_continue",
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
            "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=6 "
            "reason=failure_on_another_rank action=record_unbound_and_continue",
        "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
            "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=7 "
            "reason=latest_accepted_group_not_declaration_aligned action=record_unbound_and_continue",
        svmp::FE::test::kConsoleLineAfterPrecisionChange,
    };
  }
  EXPECT_EQ(binding_lines, expected) << "rank " << rank;
  EXPECT_EQ(refusal, expected_refusal) << "rank " << rank;
  EXPECT_EQ(history_sizes, expected_sizes) << "rank " << rank;
  // A mismatch on any rank fails the test on every rank, so rank 0 reports it.
  EXPECT_FALSE(svmp::FE::systems::collectiveAnyTrue(
      binding_lines != expected || refusal != expected_refusal ||
          history_sizes != expected_sizes,
      feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD))))
      << "a rank printed lines or kept a history other than its golden";
}

// The energy participant prints its records on the communicator root only
// (map scope "root", F0.5).  At two ranks rank 0 prints the residual-work
// stage of a generalized-alpha run (map entry R2.133, not evaluated), the
// discarded residual-work stage of an attempt (R2.133, discarded) and the
// physical endpoint channels of an accepted-step account (R2.139), then the
// console line at the 17 digits the discarded stage sets; rank 1 prints
// nothing.  The expected lines follow from the rank, not from the logger's
// printing predicate, so the test skips where SVMP_OOP_SOLVER_TRACE makes
// every rank print.  A mismatch on any rank fails the test on every rank.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     EnergyParticipantPrintsItsRecordsOnTheRootOnly)
{
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This record-scope fixture requires two ranks.";
  }
  if (svmp::FE::rank_log::oopTraceEnabled()) {
    GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
  }
  const bool root = rank == 0;
  ASSERT_EQ(svmp::FE::rank_log::oopShouldLog(), root);

  // One declared interface and seven inapplicable residual-work channels
  // on the partitioned strip; nothing is evaluated.
  auto mesh = makePartitionedQuadStrip();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/1);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  {
    auto records = svmp::FE::level_set::functionalGroupHistory(*system);
    svmp::Physics::test::declareFunctionalGroup(
        *system, svmp::Physics::test::FunctionalGroupDeclarationBuilder(
                     733, phi, "mpi_energy_scope", "ApplicationDriverLevelSetWorkflowsMPI.EnergyScope")
                     .velocityField(svmp::FE::INVALID_FIELD_ID)
                     .side(svmp::FE::geometry::CutIntegrationSide::Negative)
                     .coefficient("surface_tension", svmp::FE::Real{0.65})
                     .build());
    using Channel = fs::FreeSurfaceResidualWorkChannel;
    for (const auto channel :
         {Channel::Convection, Channel::PressureContinuity,
          Channel::NonconservativeBodyForce, Channel::WeakBoundary,
          Channel::VmsPspg, Channel::CutStabilization, Channel::GhostPenalty}) {
      records.declareResidualWork(svmp::FE::systems::ResidualWorkDeclaration{
          .channel = std::string(svmp::Physics::formulations::navier_stokes::free_surface::residualWorkChannelNames[static_cast<std::size_t>(channel)]),
          .source = {.applicability =
                         svmp::FE::systems::EnergyChannelApplicability::NotApplicable,
                     .owner = std::string("EnergyScope.") +
                              std::string(svmp::Physics::formulations::navier_stokes::free_surface::residualWorkChannelNames[static_cast<std::size_t>(channel)])},
      }, fs::residualWorkChannelNames, fs::freeSurfaceResidualWorkTexts());
    }
  }
  ASSERT_NO_THROW(
      system->setup(partitionedWorkflowSetupOptions(rank, size)));
  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  const auto run_row = ts::test::issuedRow(ts::SchemeKind::GeneralizedAlpha);
  const ts::StepContext context{
      .sim = sim,
      .transient_scheme = {.canonical_name = "generalized_alpha",
                           .stage_capabilities = run_row.capabilities,
                           .stage_record_name = run_row.record_name},
      .active_comm = activeFESystemCommunicator(*sim.fe_system),
      .current_extension_map_revision =
          [] { return std::optional<std::uint64_t>{}; },
  };

  // An accepted-step account with a post-transport endpoint of one
  // interface, and its physical endpoint channels.
  application::core::InterfaceChannelValues value{.interface_marker = 733, .snapshot_revision = 41u, .mesh_topology_revision = 42u, .cut_topology_revision = 43u, .values = MaintenanceRow(MaintenanceChannel::count)};
  value.values[MaintenanceChannel::active_measure] = 0.5;
  value.values[MaintenanceChannel::liquid_gas_area] = 2.0;
  value.values[MaintenanceChannel::surface_energy] = 1.3;
  value.values[MaintenanceChannel::total_potential] = 1.3;
  value.values[MaintenanceChannel::wetted_wall_area] = 0.0;
  value.values[MaintenanceChannel::contact_measure] = 0.0;
  value.values[MaintenanceChannel::young_wall_energy] = 0.0;
  value.values[MaintenanceChannel::volume_constraint_potential] = 0.0;
  application::core::MaintenanceSubstageLedger maintenance(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  maintenance.beginTransaction(
      application::core::MaintenanceLedgerTransaction{
          .transaction_id = 1u,
          .step = 3u,
          .attempt = 1u,
          .time = 0.15,
          .dt = 0.05,
          .declared_stage = application::core::LevelSetMaintenanceScheduleStage::
              ProspectiveAcceptedEndpoint,
      });
  maintenance.stageRow(
      application::core::MaintenanceSubstage::Transport, 51u, 52u,
      {value}, {value});
  maintenance.commitTransaction();
  const auto account = svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
      maintenance.acceptedAttempts(), maintenance.acceptedRows());
  ASSERT_TRUE(account.has_value());
  const std::array<std::pair<std::string, std::optional<svmp::FE::Real>>, 2> preceding{{
      {"preceding_gravitational_energy", std::nullopt}, {"preceding_surface_wall_energy", 1.25}}};
  const auto channels = application::core::maintenanceStepEndpointChannels(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(), *account, preceding);

  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange(
      [&] {
        svmp::FE::level_set::EnergyBalanceStepParticipant energy(
            context, svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyStepSources());
        EXPECT_FALSE(energy.evaluate_residual_work);
        energy.pending_residual_work.emplace(
            svmp::FE::level_set::EnergyBalanceStepParticipant::StagedResidualWork{
                .step = 3u, .attempt_index = 1});
        energy.discardCandidate();
        auto logged = channels;
        logged.setAbsent("owner_interface_marker");
        svmp::FE::level_set::logAccountEndpointChannels(
            svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyStepSources(), *account, logged,
            svmp::FE::systems::EnergyBalanceEndpoint{
                .accepted_step = 2u, .accepted_time = 0.1, .state_revision = 61u, .snapshot_set_revision = 62u,
                .mesh_topology_set_revision = 63u, .cut_topology_set_revision = 64u},
            1u);
      },
      svmp::FE::test::kDefaultConsolePrecision);
  std::vector<std::string> expected;
  if (root) {
    expected = {
        "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
            "status=not_evaluated scheme=generalized_alpha temporal_order=0 "
            "reason=energy_law_or_observation_unavailable",
        "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
            "status=discarded step=3 attempt_index=1 accepted_state_convection_work=0 "
            "accepted_state_pressure_continuity_work=0 accepted_state_nonconservative_body_force_work=0 "
            "accepted_state_weak_boundary_work=0 accepted_state_vms_pspg_work=0 "
            "accepted_state_cut_stabilization_work=0 accepted_state_ghost_penalty_work=0",
        "[INFO] LevelSetEnergyBalance: maintenance physical endpoint channels "
            "diagnostic=level_set_maintenance_physical_endpoint_channels step=3 attempt=1 time=0.15 dt=0.05 "
            "preceding_accepted_step=2 preceding_accepted_time=0.1 preceding_state_revision=61 "
            "preceding_snapshot_set_revision=62 preceding_mesh_topology_set_revision=63 "
            "preceding_cut_topology_set_revision=64 preceding_extension_map_revision_available=false "
            "preceding_extension_map_revision=0 preceding_functional_count=1 preceding_surface_wall_energy=1.25 "
            "post_transport_algebraic_state_revision=52 post_transport_snapshot_set_revision=4352230386802321249 "
            "post_transport_mesh_topology_set_revision=6584545793769910658 "
            "post_transport_cut_topology_set_revision=8816861200737500067 post_transport_extension_map_revision=0 "
            "active_volume_owner_available=false active_volume_owner_interface_marker=-1 "
            "preceding_gravitational_energy_available=false preceding_gravitational_energy=0 "
            "surface_wall_energy_change_available=true surface_wall_energy_change=0.050000000000000044 "
            "surface_transport_coupling_work_available=false surface_transport_coupling_work=0 "
            "gravitational_energy_change_available=false gravitational_energy_change=0 "
            "gravitational_transport_coupling_work_available=false gravitational_transport_coupling_work=0 "
            "bulk_viscous_dissipation_rate_available=false bulk_viscous_dissipation_rate=0 "
            "external_pressure_work_available=false external_pressure_work=0 convection_work_available=false "
            "convection_work=0 pressure_continuity_work_available=false pressure_continuity_work=0 "
            "nonconservative_body_force_work_available=false nonconservative_body_force_work=0 "
            "weak_boundary_work_available=false weak_boundary_work=0 vms_pspg_work_available=false "
            "vms_pspg_work=0 cut_stabilization_work_available=false cut_stabilization_work=0 "
            "ghost_penalty_work_available=false ghost_penalty_work=0 complete_energy_record_connected=false",
        svmp::FE::test::kConsoleLineAfterPrecisionChange,
    };
  }
  EXPECT_EQ(lines, expected) << "rank " << rank;
  EXPECT_FALSE(svmp::FE::systems::collectiveAnyTrue(
      lines != expected,
      feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD))))
      << "a rank printed lines other than its golden";
}

// The step participants of a two-fluid run, as the driver composes them
// (addFreeSurfaceStepParticipants, before the base callbacks).  Hook
// presence: of the four production participants built on the run's system
// as the driver builds them, only the two-fluid stage takes part, in the
// candidate stage.  Registration order: participants that take part in a
// hook run in the order accepted contact stages, fitted-ALE stage, two-fluid
// stage, energy account, then the base; the candidate-discarded and
// step-rejected hooks unwind in reverse, after the base.  Recording
// participants stand in for the production ones, with their hook sets.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     TwoFluidRunComposesItsStepParticipantsInRegistrationOrder)
{
#if !FE_HAS_FSILS
  GTEST_SKIP() << "The two-fluid deck uses FSILS";
#else
  namespace deck = application_test::two_fluid_constant_state;
  namespace ts = svmp::FE::timestepping;
  using Calls = std::vector<std::string>;
  // The run's components, as the driver has them when it builds the
  // participants of its transient loop.
  const deck::DeckDirectory directory;
  Parameters parameters;
  parameters.read_xml(directory.xml().string());
  auto sim = application::core::SimulationBuilder(parameters).build();
  ASSERT_TRUE(sim.fe_system);
  const auto active_comm = activeFESystemCommunicator(*sim.fe_system);
  const auto run_row = ts::test::issuedRow(ts::SchemeKind::BackwardEuler);
  const ts::StepContext context{
      .sim = sim,
      .transient_scheme = {.canonical_name = "backward_euler",
                           .stage_capabilities = run_row.capabilities,
                           .stage_record_name = run_row.record_name,
                           .integration_source = run_row.integration_source},
      .active_comm = active_comm,
      .collectiveMeshBoundaryStateFingerprint =
          [](const svmp::FE::backends::GenericVector& state,
             const svmp::MeshComm& comm) {
            return collectiveMeshBoundaryStateFingerprint(state, comm);
          },
      .current_extension_map_revision =
          [] { return std::optional<std::uint64_t>{}; },
  };
  const auto candidate_stage_context = ts::candidateStageContext(context);
  const auto fitted_ale =
      std::make_shared<ts::MeshNormalStageParticipant>(candidate_stage_context);
  const auto two_fluid = std::make_shared<svmp::FE::level_set::TwoSidedStageParticipant>(
      candidate_stage_context,
      svmp::Physics::formulations::navier_stokes::kTwoFluidStageParticipantTexts);
  const auto energy = std::make_shared<svmp::FE::level_set::EnergyBalanceStepParticipant>(
      context, svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyStepSources());
  const auto contact = std::make_shared<svmp::FE::timestepping::AttemptStageParticipant>(
      svmp::FE::level_set::stageCaptureContext(
          *context.sim.fe_system, ts::candidateStageRun(context),
          energy->declarations,
          fitted_ale->fitted_ale_operator_stage_state_size, energy->energy_law_evaluated));
  EXPECT_EQ(contact->hooks(), ts::StepHook::None);
  EXPECT_EQ(fitted_ale->hooks(), ts::StepHook::None);
  EXPECT_EQ(two_fluid->hooks(), ts::StepHook::CandidateStage);
  EXPECT_EQ(energy->hooks(), ts::StepHook::None);
  EXPECT_TRUE(two_fluid->armed());
  EXPECT_TRUE(two_fluid->auditsPhaseIntegrals());

  // The calls of each composed hook, for participants with the given hook
  // sets and a base that takes part in every hook.
  const auto trace = [&](std::array<ts::StepHook, 4> hooks) {
    Calls calls;
    ts::StepParticipantList base;
    base.add(std::make_shared<svmp::FE::test::RecordingStepParticipant>(
        "base", svmp::FE::test::kAllStepHooks, calls));
    ts::StepParticipantList list;
    addFreeSurfaceStepParticipants(
        list,
        std::make_shared<svmp::FE::test::RecordingStepParticipant>("contact", hooks[0], calls),
        std::make_shared<svmp::FE::test::RecordingStepParticipant>("fitted_ale", hooks[1], calls),
        std::make_shared<svmp::FE::test::RecordingStepParticipant>("two_fluid", hooks[2], calls),
        std::make_shared<svmp::FE::test::RecordingStepParticipant>("energy", hooks[3], calls));
    const auto composed = list.callbacks(base.callbacks());
    ts::TimeHistory history;
    const ts::NewtonReport report{};
    std::vector<Calls> traced;
    const auto record = [&](auto&& hook) {
      calls.clear();
      hook();
      traced.push_back(calls);
    };
    record([&] { composed.on_step_start(history); });
    record([&] { (void)composed.on_before_physics_solve(history, 0.1, 0.1); });
    record([&] { composed.on_nonlinear_done(history, report); });
    record([&] { composed.on_candidate_stage(ts::CandidateStageObservation{}); });
    record([&] { (void)composed.on_before_step_accept(history, report); });
    record([&] { (void)composed.on_step_candidate_ready(history, report); });
    record([&] { composed.on_step_candidate_discarded(history); });
    record([&] { composed.on_step_rejected(history, ts::StepRejectReason::ErrorTooLarge, report); });
    record([&] { composed.on_step_commit_ready(history); });
    record([&] { composed.on_step_accepted(history); });
    record([&] { composed.on_dt_updated(0.1, 0.05, 1, 1); });
    return traced;
  };

  // The production hook sets: the two-fluid stage before the base in the
  // candidate stage; every other hook is the base's alone.
  EXPECT_EQ(trace({contact->hooks(), fitted_ale->hooks(), two_fluid->hooks(), energy->hooks()}),
            (std::vector<Calls>{
                {"base.start"},
                {"base.before_solve"},
                {"base.nonlinear_done"},
                {"two_fluid.stage", "base.stage"},
                {"base.before_accept"},
                {"base.ready"},
                {"base.discarded"},
                {"base.rejected"},
                {"base.commit_ready"},
                {"base.accepted"},
                {"base.dt"},
            }));
  // Every hook declared: the registration order, and its reverse for the
  // discard and rejection hooks.
  const auto all = svmp::FE::test::kAllStepHooks;
  EXPECT_EQ(trace({all, all, all, all}),
            (std::vector<Calls>{
                {"contact.start", "fitted_ale.start", "two_fluid.start", "energy.start", "base.start"},
                {"contact.before_solve", "fitted_ale.before_solve", "two_fluid.before_solve",
                 "energy.before_solve", "base.before_solve"},
                {"contact.nonlinear_done", "fitted_ale.nonlinear_done", "two_fluid.nonlinear_done",
                 "energy.nonlinear_done", "base.nonlinear_done"},
                {"contact.stage", "fitted_ale.stage", "two_fluid.stage", "energy.stage", "base.stage"},
                {"contact.before_accept", "fitted_ale.before_accept", "two_fluid.before_accept",
                 "energy.before_accept", "base.before_accept"},
                {"contact.ready", "fitted_ale.ready", "two_fluid.ready", "energy.ready", "base.ready"},
                {"base.discarded", "energy.discarded", "two_fluid.discarded", "fitted_ale.discarded",
                 "contact.discarded"},
                {"base.rejected", "energy.rejected", "two_fluid.rejected", "fitted_ale.rejected",
                 "contact.rejected"},
                {"contact.commit_ready", "fitted_ale.commit_ready", "two_fluid.commit_ready",
                 "energy.commit_ready", "base.commit_ready"},
                {"contact.accepted", "fitted_ale.accepted", "two_fluid.accepted", "energy.accepted",
                 "base.accepted"},
                {"contact.dt", "fitted_ale.dt", "two_fluid.dt", "energy.dt", "base.dt"},
            }));
#endif
}

// A two-fluid run keeps no full-cell point for its two-sided group: the
// group's declared functionals integrate the cut integration context, so the
// driver's geometry host asks the snapshot to keep full-cell points only
// under the switch.  The authoritative snapshot of the interface then stores
// the full cells of the request's inactive side classification-only, as for
// any level-set domain (its revision key is the materialized snapshot's, so
// the run's records keep their bytes: kInterfaceRecord); the context keeps
// every point of both sides, since each phase's operator integrates its own
// side; and the group's evaluation runs on that snapshot.  Any rank count;
// the suite's two-rank entry runs it partitioned.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     TwoFluidGroupKeepsNoFullCellPointsInItsSnapshot)
{
#if !FE_HAS_FSILS
  GTEST_SKIP() << "The two-fluid deck uses FSILS";
#else
  namespace deck = application_test::two_fluid_constant_state;
  namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace interfaces = svmp::FE::interfaces;
  const bool host_switch = svmp::FE::level_set::fullCellPointsRequested(
      free_surface::environmentRegistry, free_surface::keepDryCellPointsControl);
  const bool solver_switch = svmp::FE::level_set::fullCellPointsRequested(
      svmp::FE::environment::EnvironmentNameRegistry::solver(), "SVMP_KEEP_FULL_CELL_POINTS");
  const deck::DeckDirectory directory;
  Parameters parameters;
  parameters.read_xml(directory.xml().string());
  auto sim = application::core::SimulationBuilder(parameters).build();
  ASSERT_TRUE(sim.fe_system);
  auto history = svmp::FE::level_set::twoSidedStageHistory(*sim.fe_system);
  const auto declarations = history.declarations();
  ASSERT_EQ(declarations.size(), 1u);
  EXPECT_EQ(levelSetGeometryHost(sim).consumer_requires_full_cell_volume_points, host_switch);
  if (host_switch || solver_switch) {
    GTEST_SKIP() << "A switch asks the snapshot to keep every full-cell point.";
  }

  const auto requests = application::core::activeCutVolumeRequests(parameters);
  ASSERT_EQ(requests.size(), 1u);
  const auto active_side = svmp::FE::level_set::cutIntegrationSide(requests.front().active_side);
  const auto inactive_side = active_side == svmp::FE::geometry::CutIntegrationSide::Negative
                                 ? svmp::FE::geometry::CutIntegrationSide::Positive
                                 : svmp::FE::geometry::CutIntegrationSide::Negative;
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto report = refreshActiveCutIntegrationContextCached(
      sim, parameters, sim.time_history->u(), lifecycle, refresh_cache,
      "two-fluid-full-cell-points");
  ASSERT_TRUE(report.refreshed);
  const auto* context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(context, nullptr);
  const auto snapshot = context->levelSetGeometrySnapshotForInterfaceMarker(
      declarations[0].interface.interface_marker);
  ASSERT_TRUE(snapshot);
  ASSERT_TRUE(snapshot->policy().classification_only_full_cell_side.has_value());
  EXPECT_EQ(*snapshot->policy().classification_only_full_cell_side, inactive_side);
  EXPECT_FALSE(snapshot->policy().classification_only_full_cells_on_both_sides);
  EXPECT_EQ(context->classificationOnlyVolumeRuleCount(), 0u);

  // The rank-owned full-cell volume records of each side, and those of them
  // stored classification-only.
  std::array<std::size_t, 2> full{};
  std::array<std::size_t, 2> released{};
  for (const auto& record : snapshot->rules()) {
    if (!record.locally_owned || !record.reference_rule.full_cell_equivalent) {
      continue;
    }
    for (std::size_t side = 0; side < 2u; ++side) {
      const auto role = interfaces::activeVolumeRole(side == 0u ? active_side : inactive_side);
      if (record.role == role) {
        ++full[side];
        released[side] += record.classification_only ? 1u : 0u;
      }
    }
  }
  const auto comm = svmp::FE::systems::activeCollectiveCommunicator(*sim.fe_system);
  for (std::size_t side = 0; side < 2u; ++side) {
    full[side] = svmp::FE::systems::collectiveSumSize(full[side], comm);
    released[side] = svmp::FE::systems::collectiveSumSize(released[side], comm);
  }
  EXPECT_GT(full[0], 0u);
  EXPECT_EQ(released[0], 0u);
  EXPECT_GT(full[1], 0u);
  EXPECT_EQ(released[1], full[1]);

  const auto state = svmp::FE::systems::captureFeOrderedVectorCollectively(sim.time_history->u(), comm);
  svmp::FE::systems::OperatorStageMeasurementMetadata level;
  level.state_time = 0.01;
  level.rate_stencil_time = 0.01;
  ASSERT_TRUE(history.texts().has_value());
  const auto records = svmp::FE::level_set::evaluateTwoSidedStages(
      *sim.fe_system, declarations, state, level, comm, history.texts()->evaluation);
  ASSERT_EQ(records.size(), 1u);
  EXPECT_EQ(records[0].geometry_revision.snapshot_revision_key,
            snapshot->revision().snapshot_revision_key);
#endif
}

// The records of a two-fluid run at two ranks, as the driver prints them:
// rank 0 prints the momentum reconciliation (map entry R1.180, a root-only
// record) and the accepted interface record (R1.9, which the record store
// prints on rank 0 of the system's communicator), with the console line
// after them at the 17 digits the candidate gate's records leave; rank 1
// prints neither.  The record's values are the serial run's
// (OpenVesselExamples.TwoFluidRunPrintsItsReconciliationAndInterfaceRecords,
// kInterfaceRecord): only the revision keys differ, and the residual norms of
// the state at rest agree within the tolerance of the run comparison
// (kRoundOffValues).
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     TwoFluidRunPrintsItsRecordsOnTheRootOnly)
{
#if !FE_HAS_FSILS
  GTEST_SKIP() << "The two-fluid deck uses FSILS";
#else
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This record-scope run requires two ranks.";
  }
  if (svmp::FE::rank_log::oopTraceEnabled()) {
    GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
  }
  namespace deck = application_test::two_fluid_constant_state;
  const auto records = deck::recordLines(deck::runDeck());
  std::vector<std::string> expected;
  if (rank == 0) {
    expected = {
        "[INFO] TwoFluidAcceptedStage: momentum reconciliation "
        "diagnostic=two_fluid_momentum_reconciliation marker=71 raw_snapshot=634360546206968320 "
        "corrected_snapshot=634360546206968320 raw_algebraic_revision=9103690219105555619 "
        "corrected_algebraic_revision=9103690219105555619 tolerance=1e-10 negative_delta_norm=0 "
        "negative_momentum_scale=0 negative_allowed_delta=0 positive_delta_norm=0 "
        "positive_momentum_scale=0 positive_allowed_delta=0 velocity_update_applied=false "
        "status=satisfied",
        "[INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics "
        "diagnostic=two_fluid_interface_history semantics=operator_stage scheme='BackwardEuler' "
        "accepted_step=1 attempt=0 state_time=0.01 interface_marker=71 "
        "snapshot_revision=634360546206968320 transient_penalty_effective_dt=0.01 "
        "interface_quadrature_points=16 interface_measure=1 "
        "interface_normal_integral_0=1 interface_normal_integral_1=0 "
        "interface_normal_integral_2=0 velocity_jump_sq=0 velocity_jump_normal_sq=0 "
        "velocity_jump_tangential_sq=0 negative_normal_flux=0 positive_normal_flux=0 normal_flux_jump=0 "
        "negative_mass_flux=0 positive_mass_flux=0 mean_pressure_jump=0 pressure_jump_sq=0 "
        "pressure_jump_integral=0 traction_jump_sq=0 traction_jump_normal_integral=0 "
        "negative_traction_integral_0=0 negative_traction_integral_1=0 negative_traction_integral_2=0 "
        "positive_traction_integral_0=0 positive_traction_integral_1=0 positive_traction_integral_2=0 "
        "traction_jump_integral_0=0 traction_jump_integral_1=0 traction_jump_integral_2=0 "
        "viscous_traction_jump_sq=0 negative_viscous_traction_integral_0=0 "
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
        "corrected_snapshot_revision=634360546206968320 raw_algebraic_revision=9103690219105555619 "
        "corrected_algebraic_revision=9103690219105555619 momentum_relative_tolerance=1e-10 "
        "velocity_update_applied=false negative_momentum_delta_norm=0 negative_allowed_momentum_delta=0 "
        "positive_momentum_delta_norm=0 positive_allowed_momentum_delta=0 "
        "momentum_reconciliation_satisfied=true accepted_stage_numerics_applicable=true "
        "nonlinear_converged=true nonlinear_iterations=0 nonlinear_initial_residual_norm=0 "
        "nonlinear_final_residual_norm=0 nonlinear_reason='converged' linear_converged=true "
        "linear_iterations=0 linear_relative_residual=0 "
        "linear_reason='not_required_exact_entry_convergence' blockschur_outer_iterations=0 "
        "negative_velocity_aggregate_dofs=10 negative_pressure_aggregate_dofs=5 "
        "positive_velocity_aggregate_dofs=10 positive_pressure_aggregate_dofs=5 "
        "pressure_stabilization_work=unavailable phase_iteration_scope=shared_coupled_solve",
        "[svMultiPhysics::Application] TimeLoop: step_accepted step=1 time=1.00000000000000002e-02 "
        "dt=1.00000000000000002e-02",
    };
  }
  const bool golden = svmp::FE::test::expectSameLines(records, expected, "rank " + std::to_string(rank) + " records",
                                                      deck::kRoundOffValues);
  // The two ranks evaluate the values of one rank: the accepted interface
  // record is the one-rank run's (kInterfaceRecord) but for its revision keys.
  const bool same_values =
      rank != 0 || (records.size() == 3u &&
                    svmp::FE::test::sameLine(deck::withoutRevisionKeys(records[1]),
                                             deck::withoutRevisionKeys(deck::kInterfaceRecord), deck::kRoundOffValues));
  EXPECT_TRUE(same_values) << "the two-rank record's values differ from the one-rank run's";
  EXPECT_FALSE(svmp::FE::systems::collectiveAnyTrue(
      !golden || !same_values,
      feCollectiveCommunicator(svmp::MeshComm(MPI_COMM_WORLD))))
      << "a rank printed records other than its golden";
#endif
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ConservativePhaseArtifactPublishesOnceAfterCollectivePreflight)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2);

  std::uint64_t unique = 0u;
  if (rank == 0) {
    unique = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  }
  MPI_Bcast(&unique, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
  const auto output_directory =
      std::filesystem::temp_directory_path() /
      ("svmp-conservative-phase-mpi-artifact-" +
       std::to_string(unique));

  Parameters params;
  params.general_simulation_parameters.save_results_in_folder.set(
      output_directory.string());
  MaintenanceConfiguration request_configuration;
  request_configuration.transport.level_set.field_name = "phi";
  request_configuration.transport.conservative_phase.enabled = true;
  request_configuration.transport.conservative_phase.write_flux_artifacts = true;
  request_configuration.transport.conservative_phase.flux_artifact_cadence_steps = 1;
  request_configuration.transport.conservative_phase.phase_indicator.field_name = "phase";
  request_configuration.volume_cut_request = ActiveCutVolumeRequest{};
  request_configuration.volume_cut_request->domain_id = "mpi_phase_interface";
  std::vector<LevelSetMaintenanceRequest> requests{
      freezeMaintenanceConfiguration(std::move(request_configuration))};
  auto& request = requests.front();
  svmp::FE::level_set::LevelSetP1PhaseTransportGraph graph;
  graph.success = true;
  graph.geometry_revision = 2u;
  graph.topology_revision = 3u;
  graph.ownership_revision = 4u;
  graph.numbering_revision = 5u;
  graph.dof_layout_revision = 6u;
  graph.dimension = 2;
  graph.nodes = 2u;
  graph.edges = {
      svmp::FE::level_set::LevelSetP1PhaseGradientEdge{
          .first_node = 0,
          .second_node = 1,
          .owner_rank = 0,
      },
  };
  request.runtime.conservative_phase_graph = std::move(graph);

  const std::array<svmp::FE::Real, 2> volumes{1.0, 1.0};
  const std::array<svmp::FE::Real, 2> previous{0.75, 0.25};
  // The production split certifies the exact clipped q^n one-ring bounds.
  // Both nodes share the single canonical edge in this fixture.
  const std::array<svmp::FE::Real, 2> lower{0.25, 0.25};
  const std::array<svmp::FE::Real, 2> upper{0.75, 0.75};
  const std::array<svmp::FE::level_set::LevelSetPhaseFluxEdge, 1>
      flux_edges{
          svmp::FE::level_set::LevelSetPhaseFluxEdge{
              0, 1, -0.05, 0.20},
      };
  auto correction = svmp::FE::level_set::
      applyLevelSetConservativePhaseFluxCorrection(
          svmp::FE::level_set::LevelSetPhaseFluxStageView{
              .lumped_control_volume = volumes,
              .previous_phase_indicator = previous,
              .lower_phase_indicator = lower,
              .upper_phase_indicator = upper,
              .interior_edges = flux_edges,
          });
  ASSERT_TRUE(correction.success) << correction.diagnostic;

  ConservativePhaseCandidateResult candidate;
  candidate.maintenance_ledgers.resize(1u);
  auto& stage = candidate.maintenance_ledgers.front().transport_stage;
  stage.success = true;
  stage.courant_satisfied = true;
  stage.low_order_coefficients_nonnegative = true;
  stage.strong_form_decomposition_satisfied = true;
  stage.replicated_stage_inputs_satisfied = true;
  stage.maximum_courant = 0.25;
  constexpr svmp::FE::Real time_step = 0.05;
  constexpr svmp::FE::Real step_start_time = 0.55;
  const svmp::FE::Real accepted_time = step_start_time + time_step;
  stage.time_step = time_step;
  stage.sampled_nodal_velocity = {
      std::array<svmp::FE::Real, 3>{1.0, 0.0, 0.0},
      std::array<svmp::FE::Real, 3>{0.5, 0.25, 0.0},
  };
  stage.nodal_courant = {0.25, 0.25};
  stage.physical_boundary_mass_transfer = {0.0, 0.0};
  stage.discrete_divergence_mass_source = {0.0, 0.0};
  stage.flux_edges.assign(flux_edges.begin(), flux_edges.end());
  stage.correction = std::move(correction);
  candidate.maintenance_ledgers.front().region_ledger =
      svmp::FE::level_set::buildLevelSetPhaseRegionLedgers(
          stage.correction,
          std::span<const
              svmp::FE::level_set::LevelSetPhaseRegionDefinition>{});
  ASSERT_TRUE(candidate.maintenance_ledgers.front().region_ledger.success)
      << candidate.maintenance_ledgers.front().region_ledger.diagnostic;
  auto& maintenance_ledger = candidate.maintenance_ledgers.front();
  maintenance_ledger.maximum_nodal_boundary_mass_transfer = 0.0;
  maintenance_ledger.boundary_mass_tolerance = 1.0e-12;
  const auto graph_identity =
      svmp::FE::level_set::levelSetP1PhaseGraphIdentity(
          *request.runtime.conservative_phase_graph);
  maintenance_ledger.split_stage_provenance =
      svmp::FE::level_set::LevelSetP1PhaseSplitStageProvenance{
          .scheme = svmp::FE::level_set::LevelSetP1PhaseSplitScheme::
              ExplicitIndicatorEndpointAdvection,
          .transport_mesh_policy =
              svmp::FE::level_set::LevelSetP1PhaseTransportMeshPolicy::
                  FixedBackground,
          .temporal_order = 1,
          .prospective_step = 12u,
          .attempt = 1u,
          .step_start_time = step_start_time,
          .step_end_time = accepted_time,
          .q_input_time = step_start_time,
          .stage_state_time = accepted_time,
          .time_step = time_step,
          .operator_state_revision = 0x71u,
          .previous_q_revision =
              svmp::FE::level_set::levelSetP1PhaseScalarContentRevision(
                  previous),
          .nodal_advection_revision =
              svmp::FE::level_set::levelSetP1PhaseVelocityContentRevision(
                  stage.sampled_nodal_velocity),
          .previous_graph_identity = graph_identity,
          .operator_graph_identity = graph_identity,
          .final_flux_ledger_digest =
              svmp::FE::level_set::levelSetP1PhaseFluxLedgerDigest(stage),
          .stage_options = stage.executed_options,
      };

  auto inconsistent_requests = requests;
  if (rank == 1) {
    inconsistent_requests.front() = withMaintenanceConfiguration(
        inconsistent_requests.front(), [&](auto& configured) {
          configured.transport.conservative_phase
              .write_flux_artifacts = false;
        });
  }
  EXPECT_THROW(
      writeAcceptedConservativePhaseArtifacts(
          params,
          inconsistent_requests,
          candidate,
          12u,
          accepted_time,
          time_step,
          17u,
          svmp::MeshComm::world()),
      std::runtime_error);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    EXPECT_FALSE(std::filesystem::exists(output_directory));
  }
  MPI_Barrier(MPI_COMM_WORLD);

  auto inconsistent_region_requests = requests;
  if (rank == 1) {
    inconsistent_region_requests.front() = withMaintenanceConfiguration(
        inconsistent_region_requests.front(), [&](auto& configured) {
          configured.transport.conservative_phase
              .fixed_flux_regions =
              svmp::FE::level_set::parseLevelSetPhaseRegionBoxes(
              "rank_one_only|observer|*|*|*|*|*|*",
              &application_test::conservativePhaseRegionKinds);
        });
  }
  EXPECT_THROW(
      writeAcceptedConservativePhaseArtifacts(
          params,
          inconsistent_region_requests,
          candidate,
          12u,
          accepted_time,
          time_step,
          17u,
          svmp::MeshComm::world()),
      std::runtime_error);
  MPI_Barrier(MPI_COMM_WORLD);

  auto different_kinds = requests;
  different_kinds.front() = withMaintenanceConfiguration(
      different_kinds.front(), [&](auto& configured) {
        svmp::FE::level_set::LevelSetPhaseRegionBox box;
        box.name = "probe";
        box.kind = rank == 1 ? "rim" : "sheet";
        configured.transport.conservative_phase.fixed_flux_regions = {box};
      });
  EXPECT_THROW(writeAcceptedConservativePhaseArtifacts(
                   params, different_kinds, candidate, 12u, accepted_time,
                   time_step, 17u, svmp::MeshComm::world()),
               std::runtime_error);
  if (rank == 0) {
    EXPECT_FALSE(std::filesystem::exists(output_directory / "conservative_phase_flux"));
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    EXPECT_FALSE(std::filesystem::exists(output_directory));
  }
  MPI_Barrier(MPI_COMM_WORLD);

  ConservativePhaseCandidateResult locally_invalid_candidate;
  locally_invalid_candidate.maintenance_ledgers =
      candidate.maintenance_ledgers;
  if (rank == 1) {
    locally_invalid_candidate.maintenance_ledgers.clear();
  }
  EXPECT_THROW(
      writeAcceptedConservativePhaseArtifacts(
          params,
          requests,
          locally_invalid_candidate,
          12u,
          accepted_time,
          time_step,
          17u,
          svmp::MeshComm::world()),
      std::runtime_error);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    EXPECT_FALSE(std::filesystem::exists(output_directory));
  }
  MPI_Barrier(MPI_COMM_WORLD);

  ASSERT_NO_THROW(writeAcceptedConservativePhaseArtifacts(
      params,
      requests,
      candidate,
      12u,
      accepted_time,
      time_step,
      17u,
      svmp::MeshComm::world()));
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const auto artifact_path =
        output_directory / "conservative_phase_flux" /
        "conservative_phase_flux_phase_step_00000012.json";
    ASSERT_TRUE(std::filesystem::is_regular_file(artifact_path));
    EXPECT_FALSE(std::filesystem::exists(
        std::filesystem::path(artifact_path.string() + ".tmp")));
    std::ifstream input(artifact_path);
    ASSERT_TRUE(input.is_open());
    const std::string contents{
        std::istreambuf_iterator<char>{input},
        std::istreambuf_iterator<char>{}};
    EXPECT_NE(contents.find("\"accepted_step\":12"),
              std::string::npos);
    EXPECT_NE(contents.find("\"nodes\":[{"),
              std::string::npos);
    std::error_code cleanup_error;
    std::filesystem::remove_all(output_directory, cleanup_error);
    EXPECT_FALSE(cleanup_error);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     MaintenanceWorkRowsAreIdenticalAcrossTwoRanks)
{
  int size = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This equality fixture requires two ranks.";
  }

  const auto value = [](double total, std::uint64_t snapshot) {
    application::core::InterfaceChannelValues built{.interface_marker = 902, .snapshot_revision = snapshot, .mesh_topology_revision = 44u, .cut_topology_revision = 45u, .values = MaintenanceRow(MaintenanceChannel::count)};
    built.values[MaintenanceChannel::active_measure] = 1.5;
    built.values[MaintenanceChannel::liquid_gas_area] = 2.25;
    built.values[MaintenanceChannel::wetted_wall_area] = 0.625;
    built.values[MaintenanceChannel::contact_measure] = 0.25;
    built.values[MaintenanceChannel::surface_energy] = 3.5;
    built.values[MaintenanceChannel::young_wall_energy] = -0.375;
    built.values[MaintenanceChannel::volume_constraint_potential] = total - 3.125;
    built.values[MaintenanceChannel::total_potential] = total;
    built.values[MaintenanceChannel::kinetic_energy] = 1.0;
    built.values[MaintenanceChannel::gravitational_energy] = 2.0;
    built.values[MaintenanceChannel::gravitational_potential_power] = -0.5;
    built.values[MaintenanceChannel::surface_wall_potential_power] = 0.25;
    built.values[MaintenanceChannel::volume_constraint_potential_power] = -0.125;
    built.values[MaintenanceChannel::bulk_viscous_dissipation_rate] = 0.75;
    built.values[MaintenanceChannel::external_pressure_power] = -0.4;
    built.values[MaintenanceChannel::modeled_stored_energy] = 6.125;
    return built;
  };

  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(
      application::core::MaintenanceLedgerTransaction{
          .transaction_id = 601u,
          .step = 12u,
          .attempt = 3u,
          .time = 0.6,
          .dt = 0.05,
          .declared_stage =
              application::core::LevelSetMaintenanceScheduleStage::
                  ProspectiveAcceptedEndpoint,
          .extension_map_revision = 77u,
      });
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      7001u,
      7002u,
      {value(4.0, 810u)},
      {value(4.2, 811u)});
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          GlobalCorrection,
      7002u,
      7003u,
      {value(4.2, 811u)},
      {value(4.1, 812u)});
  ledger.commitTransaction();
  ASSERT_EQ(ledger.acceptedRows().size(), 2u);
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);

  const auto& attempt = ledger.acceptedAttempts().front();
  const std::array<std::uint64_t, 10> local_attempt_metadata{
      attempt.transaction_id,
      static_cast<std::uint64_t>(attempt.status),
      attempt.step,
      attempt.attempt,
      static_cast<std::uint64_t>(attempt.declared_stage),
      attempt.extension_map_revision.value_or(0u),
      static_cast<std::uint64_t>(attempt.row_count),
      static_cast<std::uint64_t>(
          attempt.accepted_numerical_work != 0.0),
      static_cast<std::uint64_t>(
          attempt.modeled_energy_numerical_work.has_value()),
      static_cast<std::uint64_t>(
          attempt.accepted_modeled_energy_numerical_work
              .has_value())};
  std::array<std::uint64_t, 10> minimum_attempt_metadata{};
  std::array<std::uint64_t, 10> maximum_attempt_metadata{};
  MPI_Allreduce(
      local_attempt_metadata.data(),
      minimum_attempt_metadata.data(),
      static_cast<int>(local_attempt_metadata.size()),
      MPI_UINT64_T,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      local_attempt_metadata.data(),
      maximum_attempt_metadata.data(),
      static_cast<int>(local_attempt_metadata.size()),
      MPI_UINT64_T,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_EQ(minimum_attempt_metadata, maximum_attempt_metadata);
  ASSERT_EQ(minimum_attempt_metadata[8], 1u);
  ASSERT_EQ(minimum_attempt_metadata[9], 1u);
  const std::array<double, 4> local_attempt_values{
      attempt.numerical_work,
      attempt.accepted_numerical_work,
      *attempt.modeled_energy_numerical_work,
      *attempt.accepted_modeled_energy_numerical_work};
  std::array<double, 4> minimum_attempt_values{};
  std::array<double, 4> maximum_attempt_values{};
  MPI_Allreduce(
      local_attempt_values.data(),
      minimum_attempt_values.data(),
      static_cast<int>(local_attempt_values.size()),
      MPI_DOUBLE,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      local_attempt_values.data(),
      maximum_attempt_values.data(),
      static_cast<int>(local_attempt_values.size()),
      MPI_DOUBLE,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_EQ(minimum_attempt_values, maximum_attempt_values);

  const auto& breakdown = attempt.modeled_energy_breakdown;
  const auto substage_metadata =
      [](const application::core::
             SubstageAccountChange& substage) {
        return std::array<std::uint64_t, 3>{
            static_cast<std::uint64_t>(substage.row_count),
            static_cast<std::uint64_t>(
                substage.modeled_energy_change.has_value()),
            static_cast<std::uint64_t>(
                substage.accepted_modeled_energy_change.has_value())};
      };
  const std::array<
      application::core::SubstageAccountChange,
      6>
      breakdown_substages{
          breakdown.transport,
          breakdown.limiting,
          breakdown.reinitialization,
          breakdown.geometry_reconciliation,
          breakdown.global_correction,
          breakdown.numerical_maintenance_total};
  std::array<std::uint64_t, 18> local_breakdown_metadata{};
  for (std::size_t index = 0u;
       index < breakdown_substages.size();
       ++index) {
    const auto metadata =
        substage_metadata(breakdown_substages[index]);
    std::copy(
        metadata.begin(),
        metadata.end(),
        local_breakdown_metadata.begin() +
            static_cast<std::ptrdiff_t>(3u * index));
  }
  std::array<std::uint64_t, 18> minimum_breakdown_metadata{};
  std::array<std::uint64_t, 18> maximum_breakdown_metadata{};
  MPI_Allreduce(
      local_breakdown_metadata.data(),
      minimum_breakdown_metadata.data(),
      static_cast<int>(local_breakdown_metadata.size()),
      MPI_UINT64_T,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      local_breakdown_metadata.data(),
      maximum_breakdown_metadata.data(),
      static_cast<int>(local_breakdown_metadata.size()),
      MPI_UINT64_T,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_EQ(
      minimum_breakdown_metadata, maximum_breakdown_metadata);
  EXPECT_EQ(breakdown.transport.row_count, 0u);
  EXPECT_EQ(breakdown.limiting.row_count, 0u);
  EXPECT_EQ(breakdown.reinitialization.row_count, 1u);
  EXPECT_EQ(breakdown.geometry_reconciliation.row_count, 0u);
  EXPECT_EQ(breakdown.global_correction.row_count, 1u);
  EXPECT_EQ(
      breakdown.numerical_maintenance_total.row_count, 2u);
  ASSERT_TRUE(
      breakdown.reinitialization.modeled_energy_change.has_value());
  ASSERT_TRUE(
      breakdown.reinitialization.accepted_modeled_energy_change
          .has_value());
  ASSERT_TRUE(
      breakdown.global_correction.modeled_energy_change
          .has_value());
  ASSERT_TRUE(
      breakdown.global_correction.accepted_modeled_energy_change
          .has_value());
  ASSERT_TRUE(
      breakdown.numerical_maintenance_total.modeled_energy_change
          .has_value());
  ASSERT_TRUE(
      breakdown.numerical_maintenance_total
          .accepted_modeled_energy_change.has_value());
  const std::array<double, 6> local_breakdown_values{
      *breakdown.reinitialization.modeled_energy_change,
      *breakdown.reinitialization.accepted_modeled_energy_change,
      *breakdown.global_correction.modeled_energy_change,
      *breakdown.global_correction.accepted_modeled_energy_change,
      *breakdown.numerical_maintenance_total.modeled_energy_change,
      *breakdown.numerical_maintenance_total
           .accepted_modeled_energy_change};
  std::array<double, 6> minimum_breakdown_values{};
  std::array<double, 6> maximum_breakdown_values{};
  MPI_Allreduce(
      local_breakdown_values.data(),
      minimum_breakdown_values.data(),
      static_cast<int>(local_breakdown_values.size()),
      MPI_DOUBLE,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      local_breakdown_values.data(),
      maximum_breakdown_values.data(),
      static_cast<int>(local_breakdown_values.size()),
      MPI_DOUBLE,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_EQ(minimum_breakdown_values, maximum_breakdown_values);
  EXPECT_NEAR(
      *breakdown.numerical_maintenance_total
           .modeled_energy_change,
      *breakdown.reinitialization.modeled_energy_change +
          *breakdown.global_correction.modeled_energy_change,
      1.0e-15);

  auto after_limiting = value(4.05, 813u);
  after_limiting.values[MaintenanceChannel::kinetic_energy] = 0.95;
  after_limiting.values[MaintenanceChannel::modeled_stored_energy] = 6.075;
  ledger.beginTransaction(
      application::core::MaintenanceLedgerTransaction{
          .transaction_id = 602u,
          .step = 12u,
          .attempt = 3u,
          .time = 0.6,
          .dt = 0.05,
          .declared_stage =
              application::core::LevelSetMaintenanceScheduleStage::
                  AcceptedEndpointPostStep,
          .extension_map_revision = 77u,
      });
  ledger.stageRow(
      application::core::MaintenanceSubstage::Limiting,
      7003u,
      7004u,
      {value(4.1, 812u)},
      {after_limiting});
  ledger.commitTransaction();
  ASSERT_EQ(ledger.acceptedRows().size(), 3u);
  ASSERT_EQ(ledger.acceptedAttempts().size(), 2u);

  const auto step_account =
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              ledger.acceptedAttempts(), ledger.acceptedRows());
  ASSERT_TRUE(step_account.has_value());
  const auto& step_breakdown =
      step_account->modeled_energy_breakdown;
  ASSERT_TRUE(step_account->maintenance_start.has_value());
  ASSERT_TRUE(step_account->post_transport.has_value());
  ASSERT_TRUE(step_account->maintenance_end.has_value());
  ASSERT_TRUE(
      step_account->maintenance_start->values[MaintenanceEndpointChannel::modeled_stored_energy]
          .has_value());
  ASSERT_TRUE(
      step_account->post_transport->values[MaintenanceEndpointChannel::modeled_stored_energy]
          .has_value());
  ASSERT_TRUE(
      step_account->maintenance_end->values[MaintenanceEndpointChannel::modeled_stored_energy]
          .has_value());
  ASSERT_TRUE(
      step_account->maintenance_end
          ->values[MaintenanceEndpointChannel::gravitational_potential_power].has_value());
  ASSERT_TRUE(
      step_account->maintenance_end
          ->values[MaintenanceEndpointChannel::surface_wall_potential_power].has_value());
  ASSERT_TRUE(
      step_account->maintenance_end
          ->values[MaintenanceEndpointChannel::volume_constraint_potential_power].has_value());
  ASSERT_TRUE(
      step_account->maintenance_end
          ->values[MaintenanceEndpointChannel::bulk_viscous_dissipation_rate].has_value());
  ASSERT_TRUE(
      step_account->maintenance_end
          ->values[MaintenanceEndpointChannel::external_pressure_power].has_value());
  EXPECT_FALSE(
      step_account->physical_transport_endpoint_residual
          .has_value());
  ASSERT_TRUE(
      step_account->numerical_maintenance_endpoint_residual
          .has_value());
  ASSERT_TRUE(
      step_breakdown.limiting.accepted_modeled_energy_change
          .has_value());
  ASSERT_TRUE(
      step_breakdown.reinitialization
          .accepted_modeled_energy_change.has_value());
  ASSERT_TRUE(
      step_breakdown.global_correction
          .accepted_modeled_energy_change.has_value());
  ASSERT_TRUE(
      step_breakdown.numerical_maintenance_total
          .accepted_modeled_energy_change.has_value());
  const std::array<std::pair<std::string, std::optional<svmp::FE::Real>>, 2> preceding{{
      {"preceding_gravitational_energy", 2.1}, {"preceding_surface_wall_energy", 3.0}}};
  const auto physical_channels =
      application::core::maintenanceStepEndpointChannels(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(), *step_account, preceding);
  ASSERT_TRUE(
      physical_channels.real("surface_wall_energy_change").has_value());
  ASSERT_TRUE(
      physical_channels.real("surface_transport_coupling_work")
          .has_value());
  ASSERT_TRUE(
      physical_channels.real("gravitational_energy_change").has_value());
  ASSERT_TRUE(
      physical_channels.real("gravitational_transport_coupling_work")
          .has_value());
  ASSERT_TRUE(
      physical_channels.real("bulk_viscous_dissipation_rate")
          .has_value());
  ASSERT_TRUE(
      physical_channels.real("external_pressure_work").has_value());
  const std::array<std::uint64_t, 11> local_step_metadata{
      step_account->step,
      step_account->attempt,
      static_cast<std::uint64_t>(
          step_account->transaction_count),
      static_cast<std::uint64_t>(step_account->row_count),
      static_cast<std::uint64_t>(
          step_breakdown.transport.row_count),
      static_cast<std::uint64_t>(
          step_breakdown.limiting.row_count),
      static_cast<std::uint64_t>(
          step_breakdown.reinitialization.row_count),
      static_cast<std::uint64_t>(
          step_breakdown.global_correction.row_count),
      step_account->maintenance_start
          ->algebraic_state_revision,
      step_account->post_transport
          ->algebraic_state_revision,
      step_account->maintenance_end
          ->algebraic_state_revision,
  };
  std::array<std::uint64_t, 11> minimum_step_metadata{};
  std::array<std::uint64_t, 11> maximum_step_metadata{};
  MPI_Allreduce(
      local_step_metadata.data(),
      minimum_step_metadata.data(),
      static_cast<int>(local_step_metadata.size()),
      MPI_UINT64_T,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      local_step_metadata.data(),
      maximum_step_metadata.data(),
      static_cast<int>(local_step_metadata.size()),
      MPI_UINT64_T,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_EQ(minimum_step_metadata, maximum_step_metadata);
  EXPECT_EQ(step_account->transaction_count, 2u);
  EXPECT_EQ(step_account->row_count, 3u);
  const std::array<double, 21> local_step_values{
      step_account->time,
      step_account->dt,
      *step_breakdown.limiting.accepted_modeled_energy_change,
      *step_breakdown.reinitialization
           .accepted_modeled_energy_change,
      *step_breakdown.global_correction
           .accepted_modeled_energy_change,
      *step_breakdown.numerical_maintenance_total
           .accepted_modeled_energy_change,
      *step_account->maintenance_start->values[MaintenanceEndpointChannel::modeled_stored_energy],
      *step_account->post_transport->values[MaintenanceEndpointChannel::modeled_stored_energy],
      *step_account->maintenance_end->values[MaintenanceEndpointChannel::modeled_stored_energy],
      *step_account->numerical_maintenance_endpoint_residual,
      *step_account->maintenance_end
           ->values[MaintenanceEndpointChannel::gravitational_potential_power],
      *step_account->maintenance_end
           ->values[MaintenanceEndpointChannel::surface_wall_potential_power],
      *step_account->maintenance_end
           ->values[MaintenanceEndpointChannel::volume_constraint_potential_power],
      *step_account->maintenance_end
           ->values[MaintenanceEndpointChannel::bulk_viscous_dissipation_rate],
      *step_account->maintenance_end
           ->values[MaintenanceEndpointChannel::external_pressure_power],
      *physical_channels.real("surface_wall_energy_change"),
      *physical_channels.real("surface_transport_coupling_work"),
      *physical_channels.real("gravitational_energy_change"),
      *physical_channels.real("gravitational_transport_coupling_work"),
      *physical_channels.real("bulk_viscous_dissipation_rate"),
      *physical_channels.real("external_pressure_work"),
  };
  std::array<double, 21> minimum_step_values{};
  std::array<double, 21> maximum_step_values{};
  MPI_Allreduce(
      local_step_values.data(),
      minimum_step_values.data(),
      static_cast<int>(local_step_values.size()),
      MPI_DOUBLE,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      local_step_values.data(),
      maximum_step_values.data(),
      static_cast<int>(local_step_values.size()),
      MPI_DOUBLE,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_EQ(minimum_step_values, maximum_step_values);
  EXPECT_NEAR(
      *step_breakdown.numerical_maintenance_total
           .accepted_modeled_energy_change,
      -0.05,
      1.0e-15);
  EXPECT_NEAR(
      *physical_channels.real("surface_transport_coupling_work"),
      0.1125,
      1.0e-15);
  EXPECT_NEAR(
      *physical_channels.real("gravitational_transport_coupling_work"),
      -0.075,
      1.0e-15);
  EXPECT_NEAR(
      *physical_channels.real("external_pressure_work"),
      -0.02,
      1.0e-15);

  for (const auto& row : ledger.acceptedRows()) {
    const std::array<std::uint64_t, 16> local_metadata{
        row.transaction_id,
        static_cast<std::uint64_t>(row.status),
        static_cast<std::uint64_t>(row.substage),
        row.step,
        row.attempt,
        row.algebraic_state_revision_before,
        row.algebraic_state_revision_after,
        row.snapshot_set_revision_before,
        row.snapshot_set_revision_after,
        row.mesh_topology_set_revision_before,
        row.mesh_topology_set_revision_after,
        row.cut_topology_set_revision_before,
        row.cut_topology_set_revision_after,
        row.extension_map_revision_before.value_or(0u),
        row.extension_map_revision_after.value_or(0u),
        static_cast<std::uint64_t>(row.declared_stage),
    };
    std::array<std::uint64_t, 16> minimum_metadata{};
    std::array<std::uint64_t, 16> maximum_metadata{};
    MPI_Allreduce(
        local_metadata.data(),
        minimum_metadata.data(),
        static_cast<int>(local_metadata.size()),
        MPI_UINT64_T,
        MPI_MIN,
        MPI_COMM_WORLD);
    MPI_Allreduce(
        local_metadata.data(),
        maximum_metadata.data(),
        static_cast<int>(local_metadata.size()),
        MPI_UINT64_T,
        MPI_MAX,
        MPI_COMM_WORLD);
    EXPECT_EQ(minimum_metadata, maximum_metadata);

    ASSERT_EQ(row.before.size(), 1u);
    ASSERT_EQ(row.after.size(), 1u);
    const auto& before = row.before.front();
    const auto& after = row.after.front();
    const std::array<std::uint64_t, 18> local_channel_presence{
        before.values[MaintenanceChannel::kinetic_energy].has_value(),
        before.values[MaintenanceChannel::gravitational_energy].has_value(),
        before.values[MaintenanceChannel::gravitational_potential_power].has_value(),
        before.values[MaintenanceChannel::surface_wall_potential_power].has_value(),
        before.values[MaintenanceChannel::volume_constraint_potential_power].has_value(),
        before.values[MaintenanceChannel::bulk_viscous_dissipation_rate].has_value(),
        before.values[MaintenanceChannel::external_pressure_power].has_value(),
        before.values[MaintenanceChannel::modeled_stored_energy].has_value(),
        after.values[MaintenanceChannel::kinetic_energy].has_value(),
        after.values[MaintenanceChannel::gravitational_energy].has_value(),
        after.values[MaintenanceChannel::gravitational_potential_power].has_value(),
        after.values[MaintenanceChannel::surface_wall_potential_power].has_value(),
        after.values[MaintenanceChannel::volume_constraint_potential_power].has_value(),
        after.values[MaintenanceChannel::bulk_viscous_dissipation_rate].has_value(),
        after.values[MaintenanceChannel::external_pressure_power].has_value(),
        after.values[MaintenanceChannel::modeled_stored_energy].has_value(),
        row.modeled_energy_numerical_work.has_value(),
        row.accepted_modeled_energy_numerical_work.has_value(),
    };
    std::array<std::uint64_t, 18> minimum_channel_presence{};
    std::array<std::uint64_t, 18> maximum_channel_presence{};
    MPI_Allreduce(
        local_channel_presence.data(),
        minimum_channel_presence.data(),
        static_cast<int>(local_channel_presence.size()),
        MPI_UINT64_T,
        MPI_MIN,
        MPI_COMM_WORLD);
    MPI_Allreduce(
        local_channel_presence.data(),
        maximum_channel_presence.data(),
        static_cast<int>(local_channel_presence.size()),
        MPI_UINT64_T,
        MPI_MAX,
        MPI_COMM_WORLD);
    EXPECT_EQ(minimum_channel_presence, maximum_channel_presence);
    ASSERT_TRUE(std::all_of(
        minimum_channel_presence.begin(),
        minimum_channel_presence.end(),
        [](std::uint64_t present) { return present == 1u; }));
    const std::array<double, 24> local_values{
        row.time,
        row.dt,
        before.values[MaintenanceChannel::total_potential].value(),
        after.values[MaintenanceChannel::total_potential].value(),
        *before.values[MaintenanceChannel::kinetic_energy],
        *after.values[MaintenanceChannel::kinetic_energy],
        *before.values[MaintenanceChannel::gravitational_energy],
        *after.values[MaintenanceChannel::gravitational_energy],
        *before.values[MaintenanceChannel::gravitational_potential_power],
        *after.values[MaintenanceChannel::gravitational_potential_power],
        *before.values[MaintenanceChannel::surface_wall_potential_power],
        *after.values[MaintenanceChannel::surface_wall_potential_power],
        *before.values[MaintenanceChannel::volume_constraint_potential_power],
        *after.values[MaintenanceChannel::volume_constraint_potential_power],
        *before.values[MaintenanceChannel::bulk_viscous_dissipation_rate],
        *after.values[MaintenanceChannel::bulk_viscous_dissipation_rate],
        *before.values[MaintenanceChannel::external_pressure_power],
        *after.values[MaintenanceChannel::external_pressure_power],
        *before.values[MaintenanceChannel::modeled_stored_energy],
        *after.values[MaintenanceChannel::modeled_stored_energy],
        row.numerical_work,
        row.accepted_numerical_work,
        *row.modeled_energy_numerical_work,
        *row.accepted_modeled_energy_numerical_work,
    };
    std::array<double, 24> minimum_values{};
    std::array<double, 24> maximum_values{};
    MPI_Allreduce(
        local_values.data(),
        minimum_values.data(),
        static_cast<int>(local_values.size()),
        MPI_DOUBLE,
        MPI_MIN,
        MPI_COMM_WORLD);
    MPI_Allreduce(
        local_values.data(),
        maximum_values.data(),
        static_cast<int>(local_values.size()),
        MPI_DOUBLE,
        MPI_MAX,
        MPI_COMM_WORLD);
    EXPECT_EQ(minimum_values, maximum_values);
  }
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ContactStageBindingUsesCollectiveContentAndConsensusCoverage)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This collective provenance fixture requires two ranks.";
  }

  // On rank 0 a contact-stage wall without a Young angle; none on rank 1.
  svmp::Physics::test::FunctionalGroupDeclarationBuilder inconsistent(
      -1, svmp::FE::INVALID_FIELD_ID, "", "");
  inconsistent.velocityField(svmp::FE::INVALID_FIELD_ID);
  if (rank == 0) {
    inconsistent.contactWall(
        -1, svmp::FE::Real{0.0}, svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
        svmp::FE::Real{0.0}, svmp::FE::Real{0.0}, svmp::FE::Real{0.0});
  }
  auto inconsistent_declaration = inconsistent.build();
  if (rank == 0) {
    inconsistent_declaration.boundaries.front().coefficients
        [svmp::Physics::formulations::navier_stokes::post::FreeSurfaceBoundaryCoefficient::equilibrium_contact_angle_radians] =
            std::nullopt;
  }
  const std::array<
      svmp::FE::level_set::FunctionalGroupDeclaration,
      1u>
      inconsistent_declarations{{inconsistent_declaration}};
  bool local_declaration_mismatch_rejected = false;
  try {
    (void)svmp::FE::level_set::requireFunctionalGroupCoverage(
        inconsistent_declarations, svmp::MeshComm::world(),
        svmp::Physics::formulations::navier_stokes::free_surface::functionalGroupCoverageTexts);
  } catch (const std::runtime_error&) {
    local_declaration_mismatch_rejected = true;
  }
  const int local_declaration_rejection =
      local_declaration_mismatch_rejected ? 1 : 0;
  int communicator_declaration_rejection = 0;
  MPI_Allreduce(&local_declaration_rejection,
                &communicator_declaration_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_declaration_rejection, 1);

  svmp::Physics::test::FunctionalGroupDeclarationBuilder inconsistent_method(
      701, svmp::FE::INVALID_FIELD_ID, "", "");
  inconsistent_method.velocityField(svmp::FE::INVALID_FIELD_ID);
  if (rank == 0) {
    inconsistent_method.select(
        svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
            DiscreteEnergyVolumeStationarity,
        svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
            PrerequisiteOnly);
  }
  const std::array<
      svmp::FE::level_set::FunctionalGroupDeclaration,
      1u>
      inconsistent_method_declarations{{
          inconsistent_method.build()}};
  bool local_method_mismatch_rejected = false;
  try {
    (void)svmp::FE::level_set::requireFunctionalGroupCoverage(
        inconsistent_method_declarations, svmp::MeshComm::world(),
        svmp::Physics::formulations::navier_stokes::free_surface::functionalGroupCoverageTexts);
  } catch (const std::runtime_error&) {
    local_method_mismatch_rejected = true;
  }
  const int local_method_rejection =
      local_method_mismatch_rejected ? 1 : 0;
  int communicator_method_rejection = 0;
  MPI_Allreduce(&local_method_rejection,
                &communicator_method_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_method_rejection, 1);

  svmp::FE::backends::FsilsVector local_full_state(4);
  {
    const std::array<svmp::FE::Real, 4> values{
        1.0, -2.0, 3.5, 4.25};
    auto state = local_full_state.localSpan();
    std::copy(values.begin(), values.end(), state.begin());
  }
  const auto raw_revision_before_rank_local_access =
      local_full_state.valueRevision();
  if (rank == 0) {
    (void)local_full_state.localSpan();
    EXPECT_NE(local_full_state.valueRevision(),
              raw_revision_before_rank_local_access);
  } else {
    EXPECT_EQ(local_full_state.valueRevision(),
              raw_revision_before_rank_local_access);
  }
  const auto [minimum_raw_revision, maximum_raw_revision] =
      globalMinMaxUint64(
          local_full_state.valueRevision(), svmp::MeshComm::world());
  EXPECT_NE(minimum_raw_revision, maximum_raw_revision);

  const auto& const_local_full_state = local_full_state;
  const auto full_ordered_state = const_local_full_state.localSpan();
  const auto content_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          full_ordered_state, svmp::MeshComm::world());
  const auto [minimum_content_revision, maximum_content_revision] =
      globalMinMaxUint64(content_revision, svmp::MeshComm::world());
  EXPECT_EQ(minimum_content_revision, maximum_content_revision);

  auto rank_inconsistent_state = std::vector<svmp::FE::Real>(
      full_ordered_state.begin(), full_ordered_state.end());
  if (rank == 0) {
    rank_inconsistent_state.back() += svmp::FE::Real{0.125};
  }
  bool local_content_mismatch_rejected = false;
  try {
    (void)collectiveLevelSetMaintenanceAlgebraicRevision(
        rank_inconsistent_state, svmp::MeshComm::world());
  } catch (const std::runtime_error&) {
    local_content_mismatch_rejected = true;
  }
  const int local_content_rejection =
      local_content_mismatch_rejected ? 1 : 0;
  int communicator_content_rejection = 0;
  MPI_Allreduce(&local_content_rejection,
                &communicator_content_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_content_rejection, 1);

  // The level a generalized-alpha integrator issues at alpha_f = 1/2 for
  // attempt 0 of step 2 from 0.05 to 0.10.
  svmp::FE::timestepping::AttemptStageSnapshot
      rank_inconsistent_operator_stage{
          .time_level = svmp::FE::timestepping::test::issuedParameterLevel(
              {.alpha_m = 0.5, .alpha_f = 0.5, .gamma = 0.5},
              {.step = 2u,
               .attempt = 0u,
               .start = svmp::FE::Real{0.05},
               .end = svmp::FE::Real{0.10},
               .dt = svmp::FE::Real{0.05}},
              svmp::FE::Real{0.075}, svmp::FE::Real{0.075}),
          .slices = {
              .full_state_size = 4,
              .slices = {{
                  .field = 0,
                  .offset = 0,
                  .count = 4,
                  .values = std::vector<svmp::FE::Real>(
                      full_ordered_state.begin(), full_ordered_state.end()),
              }},
          },
      };
  if (rank == 0) {
    rank_inconsistent_operator_stage.slices.slices.front()
        .values.back() += svmp::FE::Real{0.125};
  }
  bool local_operator_stage_mismatch_rejected = false;
  try {
    svmp::FE::systems::requireFieldSliceSnapshotConsensus(
        rank_inconsistent_operator_stage.time_level,
        rank_inconsistent_operator_stage.slices,
        svmp::MeshComm::world(),
        svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts);
  } catch (const std::runtime_error&) {
    local_operator_stage_mismatch_rejected = true;
  }
  const int local_operator_stage_rejection =
      local_operator_stage_mismatch_rejected ? 1 : 0;
  int communicator_operator_stage_rejection = 0;
  MPI_Allreduce(&local_operator_stage_rejection,
                &communicator_operator_stage_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_operator_stage_rejection, 1);

  rank_inconsistent_operator_stage.slices.slices.front()
      .values.assign(full_ordered_state.begin(), full_ordered_state.end());
  rank_inconsistent_operator_stage.slices.slices.front()
      .values.front() = rank == 0 ? svmp::FE::Real{-0.0}
                                  : svmp::FE::Real{0.0};
  bool local_signed_zero_mismatch_rejected = false;
  try {
    svmp::FE::systems::requireFieldSliceSnapshotConsensus(
        rank_inconsistent_operator_stage.time_level,
        rank_inconsistent_operator_stage.slices,
        svmp::MeshComm::world(),
        svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts);
  } catch (const std::runtime_error&) {
    local_signed_zero_mismatch_rejected = true;
  }
  const int local_signed_zero_rejection =
      local_signed_zero_mismatch_rejected ? 1 : 0;
  int communicator_signed_zero_rejection = 0;
  MPI_Allreduce(&local_signed_zero_rejection,
                &communicator_signed_zero_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_signed_zero_rejection, 1);

  svmp::FE::systems::AcceptedStageProvenance stage;
  stage.stage_level = rank_inconsistent_operator_stage.time_level;
  stage.previous_state_revision = content_revision;
  stage.endpoint_state_revision = 17u;
  stage.stage_state_revision = 19u;
  stage.geometry_revision.snapshot_revision_key = 23u;
  std::vector<svmp::FE::level_set::AcceptedInterfaceStage>
      stages{svmp::Physics::test::InterfaceStageBuilder(stage).build()};
  const auto endpoint_revision_before_rejected_bind =
      stages.front().endpoint_state_revision;
  const auto stage_revision_before_rejected_bind =
      stages.front().stage_state_revision;

  auto rank_inconsistent_stage_solution =
      std::vector<svmp::FE::Real>(
          full_ordered_state.begin(), full_ordered_state.end());
  if (rank == 0) {
    rank_inconsistent_stage_solution.front() +=
        svmp::FE::Real{0.25};
  }
  bool local_stage_bind_rejected = false;
  try {
    svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
        std::span(stages),
        content_revision,
        rank_inconsistent_stage_solution,
        svmp::MeshComm::world(),
        svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.binding);
  } catch (const std::runtime_error&) {
    local_stage_bind_rejected = true;
  }
  const int local_stage_bind_rejection =
      local_stage_bind_rejected ? 1 : 0;
  int communicator_stage_bind_rejection = 0;
  MPI_Allreduce(&local_stage_bind_rejection,
                &communicator_stage_bind_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_stage_bind_rejection, 1);
  EXPECT_EQ(stages.front().endpoint_state_revision,
            endpoint_revision_before_rejected_bind);
  EXPECT_EQ(stages.front().stage_state_revision,
            stage_revision_before_rejected_bind);

  const auto consistent_stage_solution =
      std::vector<svmp::FE::Real>(
          full_ordered_state.begin(), full_ordered_state.end());
  auto rank_inconsistent_provenance_stages = stages;
  if (rank == 0) {
    const auto rank_zero_parameters =
        svmp::FE::timestepping::utils::
            generalizedAlphaFirstOrderFromRhoInf(0.2);
    // Rank 0 holds the parameters of rho_inf = 0.2 at the same stage time
    // and stage fraction.
    rank_inconsistent_provenance_stages.front()
        .stage_level.integrator_parameters =
        svmp::FE::timestepping::test::issuedParameterLevel(
            rank_zero_parameters,
            {.step = 2u,
             .attempt = 0u,
             .start = svmp::FE::Real{0.05},
             .end = svmp::FE::Real{0.10},
             .dt = svmp::FE::Real{0.05}},
            svmp::FE::Real{0.075}, svmp::FE::Real{0.075})
            .integrator_parameters;
  }
  bool local_provenance_bind_rejected = false;
  try {
    svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
        std::span(rank_inconsistent_provenance_stages),
        content_revision,
        consistent_stage_solution,
        svmp::MeshComm::world(),
        svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.binding);
  } catch (const std::runtime_error&) {
    local_provenance_bind_rejected = true;
  }
  const int local_provenance_rejection =
      local_provenance_bind_rejected ? 1 : 0;
  int communicator_provenance_rejection = 0;
  MPI_Allreduce(&local_provenance_rejection,
                &communicator_provenance_rejection,
                1,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD);
  EXPECT_EQ(communicator_provenance_rejection, 1);
  EXPECT_EQ(
      rank_inconsistent_provenance_stages.front().endpoint_state_revision,
      endpoint_revision_before_rejected_bind);
  EXPECT_EQ(
      rank_inconsistent_provenance_stages.front().stage_state_revision,
      stage_revision_before_rejected_bind);

  ASSERT_NO_THROW(
      svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
          std::span(stages),
          content_revision,
          consistent_stage_solution,
          svmp::MeshComm::world(),
          svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.binding));
  EXPECT_EQ(stages.front().endpoint_state_revision, content_revision);
  EXPECT_EQ(
      stages.front().stage_state_revision,
      svmp::FE::systems::acceptedStageRevision(
          stages.front().previous_state_revision,
          content_revision,
          stages.front().geometry_revision.snapshot_revision_key,
          stages.front().stage_level,
          consistent_stage_solution));
  const auto [minimum_bound_stage_revision,
              maximum_bound_stage_revision] =
      globalMinMaxUint64(
          stages.front().stage_state_revision,
          svmp::MeshComm::world());
  EXPECT_EQ(minimum_bound_stage_revision,
            maximum_bound_stage_revision);
}

// The wall-aware maintenance context's rank agreement of an interface's
// accepted dynamic contact stage, pinned on the stage's time level before the
// stage holds that level (F1.7): every rank holds the same stage time, stage
// fraction and number of integrator parameters, then the same value of each
// parameter in list order.  Each rank's stage alone is accepted; a stage that
// differs across ranks is refused on every rank with its text, and a stage
// that every rank holds reaches the geometry snapshot this system does not
// have.  Requires two ranks.
TEST(ApplicationDriverLevelSetWorkflowsMPI,
     WallAwareMaintenanceAgreesOnTheAcceptedDynamicStageAcrossRanks)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This wall-aware stage agreement fixture requires two ranks.";
  }
  namespace ts = svmp::FE::timestepping;
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
  constexpr int interface_marker = 741;
  constexpr int wall_marker = static_cast<int>(kHorizontalWall);
  auto mesh = makePartitionedQuadStrip();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  constexpr svmp::FE::Real angle = 1.04719755119659774615421446109316763;
  svmp::Physics::test::declareFunctionalGroup(*system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "mpi_wall_aware_stage",
          "ApplicationDriverLevelSetWorkflowsMPI.WallAwareStage")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{0.75})
          .wall(wall_marker, angle)
          .contactWall(wall_marker, angle, fs::FreeSurfaceContactLaw::DynamicRenE,
                       svmp::FE::Real{0.5}, svmp::FE::Real{0.2}, svmp::FE::Real{0.4})
          .build());
  ASSERT_NO_THROW(
      system->setup(partitionedWorkflowSetupOptions(rank, size)));
  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  const auto factory = ts::test::createTestFactory();
  if (!factory) {
    GTEST_SKIP() << "Requires a serial backend for the step history.";
  }
  // The context reads only the step length of the history.
  auto history = ts::TimeHistory::allocate(*factory, 1);
  history.setTime(0.05);
  history.setDt(0.05);
  history.setPrevDt(0.05);
  history.setStepIndex(1);
  const ts::test::IssuedAttempt attempt{
      .step = 2u, .attempt = 0u, .start = 0.05, .end = 0.10, .dt = 0.05};
  const auto uniform =
      ts::test::issuedParameterLevel(0.5, attempt);
  // The same stage fraction and stage time as `uniform`, with the
  // parameters of a step after one twice as long.
  const auto nonuniform = ts::test::issuedParameterLevel(
      ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, 0.05), attempt);
  const auto unit_fraction = ts::test::issuedParameterLevel(0.0, attempt);
  const auto endpoint =
      ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt);

  // The text the context raises on this rank when this rank's stage is at
  // @p level.
  const auto outcome = [&](const Level& level) {
    svmp::FE::systems::AcceptedStageProvenance provenance;
    provenance.stage_level = level;
    provenance.previous_state_revision = 11u;
    provenance.endpoint_state_revision = 12u;
    provenance.stage_state_revision = 13u;
    provenance.geometry_revision.source_id = "field:" + std::to_string(phi);
    provenance.geometry_revision.domain_id = "mpi_wall_aware_stage";
    provenance.geometry_revision.interface_marker = interface_marker;
    provenance.geometry_revision.source_value_revision = 5u;
    provenance.geometry_revision.snapshot_revision_key = 17u;
    svmp::Physics::test::InterfaceStageBuilder stage(std::move(provenance));
    (void)stage.boundary(wall_marker);
    const std::vector<svmp::FE::level_set::AcceptedInterfaceStage> stages{stage.build()};
    try {
      (void)resolveLevelSetWallAwareMaintenanceContext(
          sim, history, phi, svmp::FE::Real{0.10},
          svmp::Physics::test::stageCarrierRecords(stages), {});
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string("accepted without a snapshot");
  };
  const std::string accepted =
      "[svMultiPhysics::Application] Wall-aware level-set maintenance "
      "requires an authoritative geometry snapshot on every rank.";
  const std::string different_stage =
      "[svMultiPhysics::Application] Wall-aware level-set maintenance "
      "received different accepted dynamic stages across ranks for "
      "interface marker 741.";
  const std::string different_parameters =
      "[svMultiPhysics::Application] Wall-aware level-set maintenance "
      "received different generalized-alpha contact-stage parameters across "
      "ranks for interface marker 741.";

  for (const auto& level : {uniform, nonuniform, unit_fraction, endpoint}) {
    EXPECT_EQ(outcome(level), accepted);
  }
  // Another stage time and stage fraction on rank 1.
  EXPECT_EQ(outcome(rank == 0 ? uniform
                              : ts::test::issuedParameterLevel(1.0, attempt)),
            different_stage);
  // The same stage time and fraction one, with four parameters on rank 0
  // and none on rank 1.
  EXPECT_EQ(outcome(rank == 0 ? unit_fraction : endpoint), different_stage);
  // The same stage time, fraction and count, with other parameter values on
  // rank 1.
  EXPECT_EQ(outcome(rank == 0 ? uniform : nonuniform), different_parameters);
  // Another attempt of the same level on rank 1.
  auto retried = uniform;
  retried.prospective_attempt = 3u;
  EXPECT_EQ(outcome(rank == 0 ? uniform : retried), accepted);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ContactStageFailureRestoresEveryRankBeforeCollectiveRejection)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This contact-stage failure fixture requires two ranks.";
  }

  std::exception_ptr local_stage_failure;
  if (rank == 0) {
    local_stage_failure = std::make_exception_ptr(
        std::runtime_error("rank-zero contact-stage failure"));
  }
  int endpoint_restore_count = 0;
  bool rejected = false;
  std::string diagnostic;
  try {
    restoreAcceptedContactStageEndpointAndRequireCollectiveSuccess(
        local_stage_failure,
        [&] { ++endpoint_restore_count; },
        svmp::MeshComm(MPI_COMM_WORLD));
  } catch (const std::runtime_error& error) {
    rejected = true;
    diagnostic = error.what();
  }

  const int local_rejected = rejected ? 1 : 0;
  int every_rank_rejected = 0;
  int minimum_restore_count = 0;
  int maximum_restore_count = 0;
  MPI_Allreduce(
      &local_rejected,
      &every_rank_rejected,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      &endpoint_restore_count,
      &minimum_restore_count,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      &endpoint_restore_count,
      &maximum_restore_count,
      1,
      MPI_INT,
      MPI_MAX,
      MPI_COMM_WORLD);

  EXPECT_EQ(every_rank_rejected, 1);
  EXPECT_EQ(minimum_restore_count, 1);
  EXPECT_EQ(maximum_restore_count, 1);
  if (rank == 0) {
    EXPECT_EQ(diagnostic, "rank-zero contact-stage failure");
  } else {
    EXPECT_NE(
        diagnostic.find(
            "accepted_contact_stage_evaluation_and_endpoint_restore"),
        std::string::npos);
  }
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     MaintenanceAlgebraicRevisionRejectsRankLocalSlices)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This collective provenance fixture requires two ranks.";
  }

  const std::vector<svmp::FE::Real> gathered_fe_state{
      1.0, -2.0, 3.5, 4.25};
  const auto revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          gathered_fe_state, svmp::MeshComm(MPI_COMM_WORLD));
  const auto [minimum_revision, maximum_revision] =
      globalMinMaxUint64(
          revision, svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_EQ(minimum_revision, maximum_revision);

  const std::vector<svmp::FE::Real> rank_local_slice{
      static_cast<svmp::FE::Real>(rank + 1)};
  EXPECT_THROW(
      (void)collectiveLevelSetMaintenanceAlgebraicRevision(
          rank_local_slice, svmp::MeshComm(MPI_COMM_WORLD)),
      std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     CollectiveFeOrderedGatherReconstructsDisjointOwnedRows)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This collective gather fixture requires two ranks.";
  }

  using svmp::FE::GlobalIndex;
  using svmp::FE::Real;
  using svmp::FE::sparsity::DistributedSparsityPattern;
  using svmp::FE::sparsity::IndexRange;

  constexpr GlobalIndex global_size = 4;
  const IndexRange owned =
      rank == 0 ? IndexRange{0, 2} : IndexRange{2, 4};
  DistributedSparsityPattern pattern(
      owned, owned, global_size, global_size);
  pattern.ensureDiagonal();
  if (rank == 0) {
    pattern.addEntry(1, 2);
  } else {
    pattern.addEntry(2, 1);
  }
  pattern.finalize();
  if (rank == 0) {
    pattern.setGhostRows(
        std::vector<GlobalIndex>{2},
        std::vector<GlobalIndex>{0, 2},
        std::vector<GlobalIndex>{1, 2});
  } else {
    pattern.setGhostRows(
        std::vector<GlobalIndex>{1},
        std::vector<GlobalIndex>{0, 2},
        std::vector<GlobalIndex>{1, 2});
  }

  svmp::FE::backends::FsilsFactory factory(
      /*dof_per_node=*/1, {}, MPI_COMM_WORLD);
  auto layout_matrix = factory.createMatrix(pattern);
  auto vector = factory.createVector(global_size);
  ASSERT_NE(layout_matrix, nullptr);
  ASSERT_NE(vector, nullptr);

  const auto owned_rows = vector->ownedGlobalRows();
  ASSERT_EQ(owned_rows.size(), 2u);
  std::vector<Real> owned_values;
  owned_values.reserve(owned_rows.size());
  for (const auto row : owned_rows) {
    owned_values.push_back(Real{10.0} + static_cast<Real>(row));
  }
  auto view = vector->createAssemblyView();
  ASSERT_NE(view, nullptr);
  view->beginAssemblyPhase();
  view->setVectorEntries(owned_rows, owned_values);
  view->finalizeAssembly();
  vector->updateGhosts();

  const auto gathered = gatherFeOrderedSolution(
      *vector, svmp::MeshComm(MPI_COMM_WORLD));
  ASSERT_EQ(gathered.size(), 4u);
  EXPECT_DOUBLE_EQ(gathered[0], 10.0);
  EXPECT_DOUBLE_EQ(gathered[1], 11.0);
  EXPECT_DOUBLE_EQ(gathered[2], 12.0);
  EXPECT_DOUBLE_EQ(gathered[3], 13.0);

  const auto revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          gathered, svmp::MeshComm(MPI_COMM_WORLD));
  const auto [minimum_revision, maximum_revision] =
      globalMinMaxUint64(
          revision, svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_EQ(minimum_revision, maximum_revision);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     MaintenanceRequestScheduleRejectsRankSpecificDriftBeforeStageCallbacks)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This request-schedule fixture requires two ranks.";
  }

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration first_configuration;
  first_configuration.transport.level_set.field_name = "phi_first";
  first_configuration.transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector;
  first_configuration.static_capillary_equilibrium_enabled = true;
  first_configuration.static_capillary_equilibrium.target_active_measure = 1.25;
  auto first = freezeMaintenanceConfiguration(
      std::move(first_configuration));
  svmp::FE::level_set::LevelSetP1PhaseTransportGraph first_graph;
  first_graph.success = true;
  first_graph.dimension = 2;
  first_graph.parallel_size = size;
  first_graph.nodes = 2u;
  first_graph.dof_layout_revision = 41u;
  first_graph.lumped_control_volume = {0.4, 0.6};
  first_graph.diagonal_gradient.resize(2u);
  first_graph.boundary_column_sum.resize(2u);
  first.runtime.conservative_phase_graph = std::move(first_graph);

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration second_configuration;
  second_configuration.transport.level_set.field_name = "phi_second";
  second_configuration.transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector;
  second_configuration.transport.kinematic_reconciliation.enabled = true;
  auto second = freezeMaintenanceConfiguration(
      std::move(second_configuration));
  const std::vector<LevelSetMaintenanceRequest> baseline{
      first, second};

  using Mutation =
      std::function<void(std::vector<LevelSetMaintenanceRequest>&)>;
  const std::array<std::pair<const char*, Mutation>, 8> cases{{
      {"request_count",
       [](auto& requests) { requests.pop_back(); }},
      {"request_order",
       [](auto& requests) {
         std::swap(requests[0], requests[1]);
       }},
      {"sign_definite_patch_bounds",
       [](auto& requests) {
         requests[0] = withMaintenanceConfiguration(
             requests[0], [&](auto& configured) {
               configured.transport.sign_definite_patch_bounds.enabled = true;
             });
       }},
      {"velocity_source",
       [](auto& requests) {
         requests[0] = withMaintenanceConfiguration(
             requests[0], [&](auto& configured) {
               configured.transport.advection.source =
                   svmp::FE::level_set::LevelSetAdvectionSource::
                   CoupledField;
             });
       }},
      {"static_capillary_kkt_tolerance",
       [](auto& requests) {
         requests[0] = withMaintenanceConfiguration(
             requests[0], [&](auto& configured) {
               configured.static_capillary_equilibrium
                   .constant_pressure_kkt_max_relative_distance *= 2.0;
             });
       }},
      {"measured_static_capillary_target",
       [](auto& requests) {
         requests[0].runtime.measured_static_capillary_target =
             effectiveStaticCapillaryEquilibriumOptions(requests[0])
                 .target_active_measure + 0.5;
       }},
      {"kinematic_reconciliation",
       [](auto& requests) {
         requests[1] = withMaintenanceConfiguration(
             requests[1], [&](auto& configured) {
               configured.transport.kinematic_reconciliation.enabled = false;
             });
       }},
      {"graph_dof_layout_revision",
       [](auto& requests) {
         ++requests[0].runtime.conservative_phase_graph->dof_layout_revision;
       }},
  }};

  for (const auto& [name, mutate] : cases) {
    auto requests = baseline;
    if (rank + 1 == size) {
      mutate(requests);
    }
    bool rejected = false;
    int stage_callback_sentinel = 0;
    try {
      requireCollectiveLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::
              ProspectiveAcceptedEndpoint,
          /*completed_step=*/6,
          svmp::MeshComm(MPI_COMM_WORLD));
      ++stage_callback_sentinel;
    } catch (const std::runtime_error&) {
      rejected = true;
    }

    const int local_rejected = rejected ? 1 : 0;
    int every_rank_rejected = 0;
    int maximum_stage_callback_sentinel = 0;
    MPI_Allreduce(
        &local_rejected,
        &every_rank_rejected,
        1,
        MPI_INT,
        MPI_MIN,
        MPI_COMM_WORLD);
    MPI_Allreduce(
        &stage_callback_sentinel,
        &maximum_stage_callback_sentinel,
        1,
        MPI_INT,
        MPI_MAX,
        MPI_COMM_WORLD);
    EXPECT_EQ(every_rank_rejected, 1) << name;
    EXPECT_EQ(maximum_stage_callback_sentinel, 0) << name;
  }

  int no_drift_callback_sentinel = 0;
  bool no_drift_rejected = false;
  try {
    requireCollectiveLevelSetMaintenanceRequestSchedule(
        baseline,
        LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
        /*completed_step=*/6,
        svmp::MeshComm(MPI_COMM_WORLD));
    ++no_drift_callback_sentinel;
  } catch (const std::runtime_error&) {
    no_drift_rejected = true;
  }
  const int local_no_drift_passed = no_drift_rejected ? 0 : 1;
  int every_rank_no_drift_passed = 0;
  int minimum_no_drift_callback_sentinel = 0;
  MPI_Allreduce(
      &local_no_drift_passed,
      &every_rank_no_drift_passed,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      &no_drift_callback_sentinel,
      &minimum_no_drift_callback_sentinel,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  EXPECT_EQ(every_rank_no_drift_passed, 1);
  EXPECT_EQ(minimum_no_drift_callback_sentinel, 1);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI, IntegratesOwnedQuadraticVelocityOnceAcrossPartitions)
{
  using namespace svmp::FE;
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2);
  application::core::SimulationComponents sim;
  sim.primary_mesh = makePartitionedQuadStrip();
  sim.fe_system = std::make_unique<systems::FESystem>(sim.primary_mesh);
  auto& sys = *sim.fe_system;
  const auto phase = sys.addField({.name = "q", .space = spaces::SpaceFactory::create_h1(ElementType::Quad4, 1),
                                   .components = 1});
  const auto velocity = sys.addField({.name = "u", .space = spaces::SpaceFactory::create_vector_h1(
      ElementType::Quad4, 2, 2), .components = 2});
  systems::SetupOptions setup;
  setup.dof_options.global_numbering = dofs::GlobalNumberingMode::OwnerContiguous;
  setup.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
  setup.dof_options.my_rank = rank;
  setup.dof_options.world_size = size;
  setup.dof_options.mpi_comm = MPI_COMM_WORLD;
  sys.setup(setup);
  const auto graph = level_set::buildLevelSetP1PhaseTransportGraph(sys, phase);
  ASSERT_TRUE(graph.success) << graph.diagnostic;

  std::vector<Real> cell_values;
  using Value = spaces::FunctionSpace::Value;
  sys.fieldRecord(velocity).space->interpolate([](const Value& xi) {
    return Value{0.0, 1.0 - xi[0] * xi[0], 0.0};
  }, cell_values);
  std::vector<Real> solution(sys.dofHandler().getNumDofs(), 0.0);
  sys.meshAccess().forEachOwnedCell([&](GlobalIndex cell) {
    const auto cell_dofs = sys.fieldDofHandler(velocity).getCellDofs(cell);
    ASSERT_EQ(cell_dofs.size(), cell_values.size());
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
      solution[sys.fieldDofOffset(velocity) + cell_dofs[i]] = cell_values[i];
    }
  });
  MPI_Allreduce(MPI_IN_PLACE, solution.data(), static_cast<int>(solution.size()),
                MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  systems::SystemStateView state;
  state.u = solution;
  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration configuration;
  configuration.transport.conservative_phase.phase_indicator.field_name = "q";
  configuration.transport.advection.field_name = "u";
  configuration.transport.advection.source = level_set::LevelSetAdvectionSource::CoupledField;
  auto request = freezeMaintenanceConfiguration(std::move(configuration));
  ConservativePhaseRequestViews views(std::span<const LevelSetMaintenanceRequest>(&request, 1u));
  std::vector<Real> couplings;
  const auto samples = level_set::sampleConservativePhaseVelocity(
      conservativePhaseWorkflowHost(sim), views.front(), graph, state, couplings);
  const std::vector<Real> q(graph.nodes, 0.5);
  const auto stage = level_set::advanceLevelSetP1ConservativePhaseStage(
      graph, q, q, q, samples, 0.01, {}, couplings);
  ASSERT_TRUE(stage.success) << stage.diagnostic;
  EXPECT_GT(stage.maximum_courant, 0.001);
  Real inflow = 0, outflow = 0;
  for (const auto transfer : stage.physical_boundary_mass_transfer) {
    inflow += std::max(transfer, 0.0);
    outflow += std::min(transfer, 0.0);
  }
  // The top and bottom flux of each unit square is q * integral(1-xi^2) = 1/3.
  EXPECT_NEAR(inflow, 0.01 * kCellCount / 3.0, 1.e-12);
  EXPECT_NEAR(outflow, -inflow, 1.e-12);
  ASSERT_FALSE(couplings.empty());
  if (rank == 1) couplings[0] += 0.125;
  const auto invalid = level_set::advanceLevelSetP1ConservativePhaseStage(
      graph, q, q, q, samples, 0.01, {}, couplings);
  EXPECT_FALSE(invalid.success);
  EXPECT_NE(invalid.diagnostic.find("integrated velocity coupling"), std::string::npos);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     ConservativePhaseCandidateStageRejectsRankOnlyDriftWithoutMutation)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This candidate-stage fixture requires two ranks.";
  }

  ConservativePhaseCandidateStageSnapshot baseline;
  baseline.temporal_order = 1;
  baseline.prospective_step = 7u;
  baseline.attempt = 3u;
  baseline.step_start_time = 0.5;
  baseline.step_end_time = 0.6;
  baseline.q_input_time = 0.5;
  baseline.stage_state_time = 0.6;
  baseline.time_step = 0.1;
  baseline.operator_state_revision = 0x8412u;
  baseline.request_schedule_words = {0x11u, 0x22u};
  baseline.requests.resize(1u);
  auto& baseline_request = baseline.requests.front();
  baseline_request.enabled = true;
  baseline_request.phase_field_name = "phase";
  baseline_request.advection_field_name = "velocity";
  baseline_request.advection_source =
      svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector;
  baseline_request.graph_identity.dimension = 2;
  baseline_request.graph_identity.nodes = 2u;
  baseline_request.graph_identity.edges = 1u;
  baseline_request.graph_identity.dof_layout_revision = 0x31u;
  baseline_request.graph_identity.content_revision = 0x42u;
  baseline_request.sampled_nodal_velocity = {
      std::array<svmp::FE::Real, 3>{1.0, 0.0, 0.0},
      std::array<svmp::FE::Real, 3>{0.5, -0.25, 0.0},
  };

  using Mutation =
      std::function<void(ConservativePhaseCandidateStageSnapshot&)>;
  const std::array<std::pair<const char*, Mutation>, 3> cases{{
      {"request",
       [](auto& stage) {
         stage.requests.front().phase_field_name = "rank_only_phase";
       }},
      {"velocity",
       [](auto& stage) {
         stage.requests.front().sampled_nodal_velocity.front()[0] =
             svmp::FE::Real{1.25};
       }},
      {"attempt",
       [](auto& stage) { ++stage.attempt; }},
  }};
  const std::vector<svmp::FE::Real> retained_candidate_state{
      0.2, 0.4, 0.6};
  const auto comm = svmp::MeshComm(MPI_COMM_WORLD);

  for (const auto& [name, mutate] : cases) {
    auto stage = baseline;
    auto candidate_state = retained_candidate_state;
    if (rank + 1 == size) {
      mutate(stage);
    }
    const bool stage_agrees =
        collectiveConservativePhaseCandidateStageSnapshotAgrees(
            stage, comm);
    if (stage_agrees) {
      candidate_state.front() = svmp::FE::Real{9.0};
    }
    EXPECT_FALSE(stage_agrees) << name;
    EXPECT_EQ(candidate_state, retained_candidate_state) << name;

    int reached_sentinel = 1;
    int every_rank_reached_sentinel = 0;
    MPI_Allreduce(
        &reached_sentinel,
        &every_rank_reached_sentinel,
        1,
        MPI_INT,
        MPI_MIN,
        MPI_COMM_WORLD);
    EXPECT_EQ(every_rank_reached_sentinel, 1) << name;
  }

  auto rank_asymmetric_velocity =
      baseline.requests.front().sampled_nodal_velocity;
  if (rank + 1 == size) {
    rank_asymmetric_velocity.push_back(
        std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0});
  }
  EXPECT_FALSE(collectiveConservativePhaseVelocityBitsAgree(
      rank_asymmetric_velocity, comm));
  int reached_size_mismatch_sentinel = 1;
  int every_rank_reached_size_mismatch_sentinel = 0;
  MPI_Allreduce(
      &reached_size_mismatch_sentinel,
      &every_rank_reached_size_mismatch_sentinel,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  EXPECT_EQ(every_rank_reached_size_mismatch_sentinel, 1);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     PostacceptMaintenanceTopologyRequiresCommunicatorConsistentEvidence)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This topology-evidence fixture requires two ranks.";
  }

  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(
      application::core::MaintenanceLedgerTransaction{
          .transaction_id = 901u,
          .step = 17u,
          .attempt = 2u,
          .time = 0.85,
          .dt = 0.05,
          .declared_stage =
              application::core::LevelSetMaintenanceScheduleStage::
                  AcceptedEndpointPostStep,
          .extension_map_revision = 71u,
      });
  const auto comm = svmp::MeshComm(MPI_COMM_WORLD);
  const auto collective_decision =
      [&](const PostacceptMaintenanceTopologyEvidence& evidence,
          PostacceptMaintenanceTopologyDecision local_decision) {
        const std::array<std::uint64_t, 7> evidence_words{{
            /*tracking_required=*/1u,
            evidence.baseline_present ? 1u : 0u,
            evidence.baseline_key,
            evidence.final_present ? 1u : 0u,
            evidence.final_key,
            evidence.keys_equal ? 1u : 0u,
            static_cast<std::uint64_t>(local_decision),
        }};
        return application::core::
            collectiveLevelSetMaintenanceTransactionDecision(
                ledger,
                local_decision !=
                    PostacceptMaintenanceTopologyDecision::
                        InvariantFailure,
                comm,
                evidence_words);
      };

  constexpr std::uint64_t baseline_key = 0x51a7u;
  constexpr std::uint64_t changed_key = 0x62b8u;

  // A communicator-consistent complete mismatch first passes the
  // non-topology transaction consensus.  The driver then maps that exact
  // evidence to its typed maintenance-only topology rollback.
  const auto consistent_mismatch =
      postacceptMaintenanceTopologyEvidence(
          std::optional<std::uint64_t>{baseline_key},
          std::optional<std::uint64_t>{changed_key});
  const auto consistent_mismatch_classification =
      classifyPostacceptMaintenanceTopologyEvidence(
          consistent_mismatch);
  EXPECT_EQ(
      consistent_mismatch_classification,
      PostacceptMaintenanceTopologyDecision::RejectMaintenance);
  EXPECT_EQ(
      collective_decision(
          consistent_mismatch,
          consistent_mismatch_classification),
      application::core::
          LevelSetMaintenanceTransactionDecision::Commit);

  // One rank seeing A/A while the other sees A/B is evidence divergence,
  // not a communicator-wide typed topology mismatch.
  const auto asymmetric_final =
      postacceptMaintenanceTopologyEvidence(
          std::optional<std::uint64_t>{baseline_key},
          std::optional<std::uint64_t>{
              rank == 0 ? baseline_key : changed_key});
  const auto asymmetric_final_classification =
      classifyPostacceptMaintenanceTopologyEvidence(
          asymmetric_final);
  const auto local_asymmetric_classification =
      static_cast<std::uint64_t>(asymmetric_final_classification);
  std::uint64_t minimum_asymmetric_classification = 0u;
  std::uint64_t maximum_asymmetric_classification = 0u;
  MPI_Allreduce(
      &local_asymmetric_classification,
      &minimum_asymmetric_classification,
      1,
      MPI_UINT64_T,
      MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      &local_asymmetric_classification,
      &maximum_asymmetric_classification,
      1,
      MPI_UINT64_T,
      MPI_MAX,
      MPI_COMM_WORLD);
  EXPECT_NE(
      minimum_asymmetric_classification,
      maximum_asymmetric_classification);
  EXPECT_EQ(
      collective_decision(
          asymmetric_final,
          asymmetric_final_classification),
      application::core::
          LevelSetMaintenanceTransactionDecision::Reject);

  // Even locally stable A/A versus B/B evidence must reject through exact
  // canonical-word consensus rather than becoming a topology event.
  const auto rank_local_stable_key =
      rank == 0 ? baseline_key : changed_key;
  const auto asymmetric_stable =
      postacceptMaintenanceTopologyEvidence(
          std::optional<std::uint64_t>{rank_local_stable_key},
          std::optional<std::uint64_t>{rank_local_stable_key});
  const auto asymmetric_stable_classification =
      classifyPostacceptMaintenanceTopologyEvidence(
          asymmetric_stable);
  EXPECT_EQ(
      asymmetric_stable_classification,
      PostacceptMaintenanceTopologyDecision::Commit);
  EXPECT_EQ(
      collective_decision(
          asymmetric_stable,
          asymmetric_stable_classification),
      application::core::
          LevelSetMaintenanceTransactionDecision::Reject);

  int reached_after_topology_consensus = 1;
  int every_rank_reached_after_topology_consensus = 0;
  MPI_Allreduce(
      &reached_after_topology_consensus,
      &every_rank_reached_after_topology_consensus,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  EXPECT_EQ(every_rank_reached_after_topology_consensus, 1);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     PostacceptMaintenanceRecoveryFailureSuppressesRejectedEvidence)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This recovery-readiness fixture requires two ranks.";
  }

  const bool local_geometry_recovery_ready = rank == 0;
  const bool geometry_recovery_ready =
      collectivePostacceptMaintenanceRecoveryPhaseReady(
          local_geometry_recovery_ready,
          svmp::MeshComm(MPI_COMM_WORLD));
  EXPECT_FALSE(geometry_recovery_ready);

  const bool terminal_rejected_evidence_may_publish =
      postacceptMaintenanceRejectionEvidenceMayPublish(
          geometry_recovery_ready,
          /*checkpoint_restored=*/true,
          /*restored_topology_verified=*/true,
          /*ledger_rejection_preflight_ready=*/true);
  EXPECT_FALSE(terminal_rejected_evidence_may_publish);

  int reached_after_failed_recovery_phase = 1;
  int every_rank_reached_after_failed_recovery_phase = 0;
  MPI_Allreduce(
      &reached_after_failed_recovery_phase,
      &every_rank_reached_after_failed_recovery_phase,
      1,
      MPI_INT,
      MPI_MIN,
      MPI_COMM_WORLD);
  EXPECT_EQ(every_rank_reached_after_failed_recovery_phase, 1);
}

TEST(ApplicationDriverLevelSetWorkflowsMPI,
     NativeCertifiedManufacturedChannelIsRepartitionIndependent)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This manufactured-channel fixture requires two ranks.";
  }

  namespace fixture = native_manufactured_channel_mpi;
  using ActiveSide = svmp::FE::geometry::CutIntegrationSide;
  constexpr std::array<const char*, 2> partition_methods{{
      "block",
      "metis",
  }};
  constexpr std::array<ActiveSide, 2> active_sides{{
      ActiveSide::Negative,
      ActiveSide::Positive,
  }};
  constexpr std::array<svmp::FE::Real, 11> wet_fractions{{
      0.0,
      1.0e-8,
      1.0e-6,
      1.0e-4,
      1.0e-2,
      0.1,
      0.25,
      0.49,
      0.5,
      0.51,
      1.0,
  }};
  constexpr std::array<svmp::FE::Real, 3> parent_measures{{
      fixture::window_height * fixture::channel_depth,
      fixture::window_height * fixture::channel_depth,
      fixture::channel_length * fixture::window_height,
  }};
  constexpr std::array<svmp::FE::Real, 3> full_work{{
      fixture::Harness::expectedFullForceWork(),
      fixture::Harness::expectedFullFluxWork(),
      fixture::Harness::expectedFullPenaltyWork(),
  }};

  using SideSamples = std::array<std::vector<fixture::Sample>, 2>;
  std::array<SideSamples, 2> samples_by_partition;
  std::array<std::vector<int>, 2> partition_owners;
  svmp::FE::Real maximum_analytic_measure_error = 0.0;
  svmp::FE::Real maximum_analytic_work_error = 0.0;
  svmp::FE::Real maximum_partition_measure_difference = 0.0;
  svmp::FE::Real maximum_partition_work_difference = 0.0;
  svmp::FE::Real maximum_side_reversal_work_difference = 0.0;
  svmp::FE::Real maximum_vertex_limit_mismatch = 0.0;
  svmp::FE::Real maximum_trace_bound = 0.0;
  svmp::FE::Real maximum_trace_ratio = 0.0;
  std::size_t maximum_factorized_input_dimension = 0u;
  std::size_t maximum_trace_patch_count = 0u;
  std::size_t maximum_localized_trace_patch_count = 0u;
  std::size_t maximum_trace_support_overlap = 0u;

  for (std::size_t partition_index = 0u;
       partition_index < partition_methods.size();
       ++partition_index) {
    for (std::size_t side_index = 0u;
         side_index < active_sides.size();
         ++side_index) {
      fixture::Harness harness(
          active_sides[side_index],
          /*upper_subdivisions=*/2,
          partition_methods[partition_index]);
      if (side_index == 0u) {
        partition_owners[partition_index] = harness.partitionOwners();
      } else {
        EXPECT_EQ(harness.partitionOwners(),
                  partition_owners[partition_index]);
      }
      auto& samples =
          samples_by_partition[partition_index][side_index];
      samples.reserve(wet_fractions.size());
      for (const auto fraction : wet_fractions) {
        SCOPED_TRACE(::testing::Message()
                     << "partition_method="
                     << partition_methods[partition_index]
                     << " active_side_index=" << side_index
                     << " wet_fraction=" << fraction);
        samples.push_back(harness.sample(fraction));
        const auto& sample = samples.back();
        EXPECT_EQ(sample.target_wet_fraction, fraction);
        EXPECT_NE(sample.trace_certificate_digest, 0u);
        EXPECT_TRUE(sample.trace_revision_match);
        EXPECT_TRUE(sample.trace_factorized_proof_valid);
        EXPECT_LE(sample.trace_maximum_factorized_input_dimension,
                  svmp::FE::math::dense_exact_dyadic_maximum_dimension);
        EXPECT_LE(sample.trace_grouped_symmetric_ratio,
                  (1.0 - 0.25) * (1.0 - 0.25));
        EXPECT_EQ(sample.physical_role_boundary_term_count, 0u);
        maximum_trace_ratio = std::max(
            maximum_trace_ratio,
            sample.trace_grouped_symmetric_ratio);
        maximum_trace_bound = std::max(
            maximum_trace_bound,
            sample.trace_global_conservative_upper_bound);
        maximum_factorized_input_dimension = std::max(
            maximum_factorized_input_dimension,
            sample.trace_maximum_factorized_input_dimension);
        maximum_trace_patch_count = std::max(
            maximum_trace_patch_count,
            sample.trace_patch_count);
        maximum_localized_trace_patch_count = std::max(
            maximum_localized_trace_patch_count,
            sample.trace_localized_support_patch_count);
        maximum_trace_support_overlap = std::max(
            maximum_trace_support_overlap,
            sample.trace_maximum_support_overlap);
        for (std::size_t role = 0u; role < parent_measures.size(); ++role) {
          SCOPED_TRACE(::testing::Message() << "boundary_role=" << role);
          EXPECT_GT(sample.generated_route_term_counts[role], 0u);
          EXPECT_NEAR(sample.parent_measures[role],
                      parent_measures[role],
                      5.0e-11);
          EXPECT_NEAR(sample.active_measures[role],
                      fraction * parent_measures[role],
                      5.0e-11);
          EXPECT_NEAR(sample.operator_work[role],
                      fraction * full_work[role],
                      5.0e-10);
          maximum_analytic_measure_error = std::max(
              maximum_analytic_measure_error,
              std::abs(sample.parent_measures[role] -
                       parent_measures[role]));
          maximum_analytic_measure_error = std::max(
              maximum_analytic_measure_error,
              std::abs(sample.active_measures[role] -
                       fraction * parent_measures[role]));
          maximum_analytic_work_error = std::max(
              maximum_analytic_work_error,
              std::abs(sample.operator_work[role] -
                       fraction * full_work[role]));
        }
        if (fraction == 0.0) {
          EXPECT_EQ(sample.active_rule_counts,
                    (std::array<std::size_t, 3>{{0u, 0u, 0u}}));
          EXPECT_EQ(sample.retained_active_rule_counts,
                    (std::array<std::size_t, 3>{{0u, 0u, 0u}}));
          EXPECT_EQ(sample.operator_work,
                    (std::array<svmp::FE::Real, 3>{{0.0, 0.0, 0.0}}));
          EXPECT_EQ(sample.trace_patch_count, 0u);
          EXPECT_EQ(sample.trace_boundary_rule_count, 0u);
        } else {
          for (std::size_t role = 0u;
               role < sample.active_rule_counts.size();
               ++role) {
            EXPECT_GT(sample.active_rule_counts[role], 0u);
            EXPECT_LE(sample.retained_active_rule_counts[role],
                      sample.active_rule_counts[role]);
          }
          EXPECT_GT(sample.retained_active_rule_counts[2], 0u);
          EXPECT_GT(sample.trace_patch_count, 0u);
          EXPECT_EQ(sample.trace_boundary_rule_count,
                    sample.retained_active_rule_counts[2]);
        }

        unsigned long long local_digest =
            static_cast<unsigned long long>(
                sample.trace_certificate_digest);
        unsigned long long minimum_digest = 0u;
        unsigned long long maximum_digest = 0u;
        MPI_Allreduce(&local_digest,
                      &minimum_digest,
                      1,
                      MPI_UNSIGNED_LONG_LONG,
                      MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(&local_digest,
                      &maximum_digest,
                      1,
                      MPI_UNSIGNED_LONG_LONG,
                      MPI_MAX,
                      MPI_COMM_WORLD);
        EXPECT_EQ(minimum_digest, maximum_digest);
      }

      ASSERT_EQ(samples.size(), wet_fractions.size());
      constexpr std::size_t left_index = 7u;
      constexpr std::size_t crossing_index = 8u;
      constexpr std::size_t right_index = 9u;
      for (std::size_t role = 0u; role < full_work.size(); ++role) {
        const auto left_limit =
            samples[left_index].operator_work[role] +
            0.01 * full_work[role];
        const auto right_limit =
            samples[right_index].operator_work[role] -
            0.01 * full_work[role];
        const auto crossing =
            samples[crossing_index].operator_work[role];
        maximum_vertex_limit_mismatch = std::max(
            maximum_vertex_limit_mismatch,
            std::max(std::abs(left_limit - crossing),
                     std::abs(right_limit - crossing)));
      }
    }
  }

  ASSERT_EQ(partition_owners[0].size(), partition_owners[1].size());
  EXPECT_NE(partition_owners[0], partition_owners[1]);
  for (std::size_t partition_index = 0u;
       partition_index < partition_methods.size();
       ++partition_index) {
    const auto& negative = samples_by_partition[partition_index][0];
    const auto& positive = samples_by_partition[partition_index][1];
    ASSERT_EQ(negative.size(), positive.size());
    for (std::size_t sample_index = 0u;
         sample_index < negative.size();
         ++sample_index) {
      for (std::size_t role = 0u; role < full_work.size(); ++role) {
        maximum_side_reversal_work_difference = std::max(
            maximum_side_reversal_work_difference,
            std::abs(negative[sample_index].operator_work[role] -
                     positive[sample_index].operator_work[role]));
      }
    }
  }

  for (std::size_t side_index = 0u;
       side_index < active_sides.size();
       ++side_index) {
    const auto& block = samples_by_partition[0][side_index];
    const auto& graph = samples_by_partition[1][side_index];
    ASSERT_EQ(block.size(), graph.size());
    for (std::size_t sample_index = 0u;
         sample_index < block.size();
         ++sample_index) {
      SCOPED_TRACE(::testing::Message()
                   << "partition_comparison_side=" << side_index
                   << " wet_fraction=" << wet_fractions[sample_index]);
      EXPECT_EQ(block[sample_index].active_rule_counts,
                graph[sample_index].active_rule_counts);
      EXPECT_EQ(block[sample_index].retained_active_rule_counts,
                graph[sample_index].retained_active_rule_counts);
      EXPECT_EQ(block[sample_index].active_markers,
                graph[sample_index].active_markers);
      EXPECT_EQ(block[sample_index].trace_patch_count,
                graph[sample_index].trace_patch_count);
      EXPECT_EQ(block[sample_index].trace_localized_support_patch_count,
                graph[sample_index].trace_localized_support_patch_count);
      EXPECT_EQ(block[sample_index].trace_boundary_rule_count,
                graph[sample_index].trace_boundary_rule_count);
      EXPECT_EQ(block[sample_index].trace_maximum_support_overlap,
                graph[sample_index].trace_maximum_support_overlap);
      EXPECT_EQ(block[sample_index].trace_global_conservative_upper_bound,
                graph[sample_index].trace_global_conservative_upper_bound);
      EXPECT_EQ(block[sample_index].trace_grouped_symmetric_ratio,
                graph[sample_index].trace_grouped_symmetric_ratio);
      const auto& block_patches =
          block[sample_index].trace_partition_invariant_patches;
      const auto& graph_patches =
          graph[sample_index].trace_partition_invariant_patches;
      ASSERT_EQ(block_patches.size(), graph_patches.size());
      for (std::size_t patch_index = 0u;
           patch_index < block_patches.size();
           ++patch_index) {
        SCOPED_TRACE(
            ::testing::Message() << "trace_patch_index=" << patch_index);
        const auto& block_patch = block_patches[patch_index];
        const auto& graph_patch = graph_patches[patch_index];
        EXPECT_EQ(block_patch.localized_support_patch,
                  graph_patch.localized_support_patch);
        EXPECT_EQ(block_patch.root_cell_gid, graph_patch.root_cell_gid);
        EXPECT_EQ(block_patch.support_cell_gids,
                  graph_patch.support_cell_gids);
        EXPECT_EQ(block_patch.boundary_rule_physical_keys,
                  graph_patch.boundary_rule_physical_keys);
        EXPECT_EQ(block_patch.boundary_rule_count,
                  graph_patch.boundary_rule_count);
        EXPECT_EQ(block_patch.raw_support_dof_count,
                  graph_patch.raw_support_dof_count);
        EXPECT_EQ(block_patch.terminal_tangent_dof_count,
                  graph_patch.terminal_tangent_dof_count);
        EXPECT_EQ(block_patch.rigid_mode_candidate_count,
                  graph_patch.rigid_mode_candidate_count);
        EXPECT_EQ(block_patch.structural_rigid_mode_count,
                  graph_patch.structural_rigid_mode_count);
        EXPECT_EQ(block_patch.rigid_mode_constraint_rank,
                  graph_patch.rigid_mode_constraint_rank);
        EXPECT_EQ(block_patch.maximum_cell_support_overlap,
                  graph_patch.maximum_cell_support_overlap);
        EXPECT_EQ(block_patch.retained_support_physical_volume,
                  graph_patch.retained_support_physical_volume);
        EXPECT_EQ(block_patch.generated_boundary_physical_measure,
                  graph_patch.generated_boundary_physical_measure);
        EXPECT_EQ(block_patch.directly_proven_upper_bound,
                  graph_patch.directly_proven_upper_bound);
        EXPECT_EQ(block_patch.rigid_mode_quotient_status,
                  graph_patch.rigid_mode_quotient_status);
        EXPECT_EQ(block_patch.proof_input, graph_patch.proof_input);
        EXPECT_EQ(block_patch.exact_rigid_factor_action_proven,
                  graph_patch.exact_rigid_factor_action_proven);
        EXPECT_EQ(block_patch.denominator_positive_definite_proven,
                  graph_patch.denominator_positive_definite_proven);
        EXPECT_EQ(block_patch.numerator_positive_semidefinite_proven,
                  graph_patch.numerator_positive_semidefinite_proven);
        EXPECT_EQ(block_patch.upper_inequality_proven,
                  graph_patch.upper_inequality_proven);
        EXPECT_EQ(block_patch.exact_factorized_materialization_proven,
                  graph_patch.exact_factorized_materialization_proven);
        EXPECT_EQ(block_patch.exact_sparse_map_applied,
                  graph_patch.exact_sparse_map_applied);
        EXPECT_EQ(block_patch.exact_common_kernel_proven,
                  graph_patch.exact_common_kernel_proven);
        EXPECT_EQ(block_patch.exact_dimension,
                  graph_patch.exact_dimension);
        EXPECT_EQ(block_patch.denominator_rank,
                  graph_patch.denominator_rank);
        EXPECT_EQ(block_patch.numerator_rank,
                  graph_patch.numerator_rank);
        EXPECT_EQ(block_patch.numerator_gram_block_count,
                  graph_patch.numerator_gram_block_count);
        EXPECT_EQ(block_patch.denominator_gram_block_count,
                  graph_patch.denominator_gram_block_count);
        EXPECT_EQ(block_patch.numerator_gram_row_count,
                  graph_patch.numerator_gram_row_count);
        EXPECT_EQ(block_patch.denominator_gram_row_count,
                  graph_patch.denominator_gram_row_count);
        EXPECT_EQ(block_patch.numerator_weight_term_count,
                  graph_patch.numerator_weight_term_count);
        EXPECT_EQ(block_patch.denominator_weight_term_count,
                  graph_patch.denominator_weight_term_count);
        EXPECT_EQ(block_patch.factorized_input_dimension,
                  graph_patch.factorized_input_dimension);
        EXPECT_EQ(block_patch.exact_common_kernel_nullity,
                  graph_patch.exact_common_kernel_nullity);
      }
      for (std::size_t role = 0u; role < full_work.size(); ++role) {
        maximum_partition_measure_difference = std::max(
            maximum_partition_measure_difference,
            std::abs(block[sample_index].active_measures[role] -
                     graph[sample_index].active_measures[role]));
        maximum_partition_work_difference = std::max(
            maximum_partition_work_difference,
            std::abs(block[sample_index].operator_work[role] -
                     graph[sample_index].operator_work[role]));
      }
    }
  }

  EXPECT_LE(maximum_analytic_measure_error, 5.0e-11);
  EXPECT_LE(maximum_analytic_work_error, 5.0e-10);
  EXPECT_LE(maximum_partition_measure_difference, 5.0e-11);
  EXPECT_LE(maximum_partition_work_difference, 5.0e-10);
  EXPECT_LE(maximum_side_reversal_work_difference, 5.0e-10);
  EXPECT_LE(maximum_vertex_limit_mismatch, 5.0e-10);
  EXPECT_LE(maximum_factorized_input_dimension,
            svmp::FE::math::dense_exact_dyadic_maximum_dimension);

  if (rank == 0) {
    const auto record_real = [](const char* name, svmp::FE::Real value) {
      std::ostringstream text;
      text << std::setprecision(
                  std::numeric_limits<svmp::FE::Real>::max_digits10)
           << value;
      ::testing::Test::RecordProperty(name, text.str());
    };
    ::testing::Test::RecordProperty(
        "native_channel_mpi_partition_count",
        static_cast<int>(partition_methods.size()));
    ::testing::Test::RecordProperty(
        "native_channel_mpi_active_side_count",
        static_cast<int>(active_sides.size()));
    ::testing::Test::RecordProperty(
        "native_channel_mpi_wet_fraction_count",
        static_cast<int>(wet_fractions.size()));
    ::testing::Test::RecordProperty(
        "native_channel_mpi_overlap_layers",
        fixture::aggregation_overlap_layers);
    ::testing::Test::RecordProperty(
        "native_channel_mpi_maximum_factorized_input_dimension",
        static_cast<int>(maximum_factorized_input_dimension));
    record_real(
        "native_channel_mpi_maximum_trace_bound",
        maximum_trace_bound);
    record_real(
        "native_channel_mpi_maximum_trace_ratio",
        maximum_trace_ratio);
    ::testing::Test::RecordProperty(
        "native_channel_mpi_maximum_trace_patch_count",
        static_cast<int>(maximum_trace_patch_count));
    ::testing::Test::RecordProperty(
        "native_channel_mpi_maximum_localized_trace_patch_count",
        static_cast<int>(maximum_localized_trace_patch_count));
    ::testing::Test::RecordProperty(
        "native_channel_mpi_maximum_trace_support_overlap",
        static_cast<int>(maximum_trace_support_overlap));
    record_real(
        "native_channel_mpi_maximum_partition_measure_difference",
        maximum_partition_measure_difference);
    record_real(
        "native_channel_mpi_maximum_partition_work_difference",
        maximum_partition_work_difference);
    record_real(
        "native_channel_mpi_maximum_side_reversal_work_difference",
        maximum_side_reversal_work_difference);
    record_real(
        "native_channel_mpi_maximum_vertex_limit_mismatch",
        maximum_vertex_limit_mismatch);
    std::cout
        << std::setprecision(
               std::numeric_limits<svmp::FE::Real>::max_digits10)
        << "native_channel_mpi_summary partitions="
        << partition_methods.size()
        << " active_sides=" << active_sides.size()
        << " wet_fractions=" << wet_fractions.size()
        << " overlap_layers=" << fixture::aggregation_overlap_layers
        << " maximum_trace_bound=" << maximum_trace_bound
        << " maximum_trace_ratio=" << maximum_trace_ratio
        << " maximum_factorized_input_dimension="
        << maximum_factorized_input_dimension
        << " maximum_trace_patches=" << maximum_trace_patch_count
        << " maximum_localized_trace_patches="
        << maximum_localized_trace_patch_count
        << " maximum_trace_support_overlap="
        << maximum_trace_support_overlap
        << " maximum_partition_measure_difference="
        << maximum_partition_measure_difference
        << " maximum_partition_work_difference="
        << maximum_partition_work_difference
        << " maximum_side_reversal_work_difference="
        << maximum_side_reversal_work_difference
        << " maximum_vertex_limit_mismatch="
        << maximum_vertex_limit_mismatch << '\n';
  }
}

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  MPI_Finalize();
  return result;
}
