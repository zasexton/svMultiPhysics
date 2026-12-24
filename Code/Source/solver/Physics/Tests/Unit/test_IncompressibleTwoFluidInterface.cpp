/* Copyright (c) Stanford University, The Regents of the University of
 * California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Physics/Formulations/NavierStokes/NavierStokesBCFactories.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include "FE/Forms/FormCompiler.h"
#include "FE/Tests/Unit/Forms/FormsTestHelpers.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Assembly/GlobalSystemView.h"
#include "FE/Dofs/EntityDofMap.h"
#include "Physics/Formulations/NavierStokes/TwoFluid/IncompressibleTwoFluidPointLaw.h"
#include "FE/Interfaces/LevelSetInterfaceDomain.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/DiagnosticRegistry.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/SystemManifest.h"
#include "FE/Systems/TimeIntegrator.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#  include "Mesh/Fields/MeshFields.h"
#  include "Mesh/Mesh.h"
#  include "Mesh/Topology/CellShape.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "Physics/Tests/Support/TwoFluidStageRecordBuilder.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/FunctionalFormEvaluator.h"
#include "FE/Systems/MeshBoundaryRecordSupport.h"
#include "FE/Systems/SnapshotFieldAccess.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "FE/Tests/Support/SnapshotSystemFixture.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "FE/TimeStepping/StepContext.h"

#if FE_HAS_MPI
#include <mpi.h>
#endif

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

namespace FE = svmp::FE;
namespace ns = svmp::Physics::formulations::navier_stokes;
namespace two_fluid_group = svmp::Physics::test::two_fluid_group;

struct InterfaceExpressions {
  std::shared_ptr<FE::spaces::H1Space> scalar_space;
  std::shared_ptr<FE::spaces::ProductSpace> vector_space;
  FE::forms::FormExpr u_negative;
  FE::forms::FormExpr p_negative;
  FE::forms::FormExpr v_negative;
  FE::forms::FormExpr q_negative;
  FE::forms::FormExpr u_positive;
  FE::forms::FormExpr p_positive;
  FE::forms::FormExpr v_positive;
  FE::forms::FormExpr q_positive;
};

class RevisionTrackedTriangleMeshAccess final
    : public FE::assembly::IMeshAccess {
 public:
  [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
  [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
  [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
  [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
  [[nodiscard]] int dimension() const override { return 2; }
  [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
  [[nodiscard]] std::uint64_t geometryRevision() const override {
    return geometry_revision_;
  }
  /// Moves the mesh to the geometry revision @p revision: a snapshot built
  /// before no longer matches it.
  void moveGeometryTo(std::uint64_t revision) { geometry_revision_ = revision; }
  [[nodiscard]] bool isOwnedCell(FE::GlobalIndex) const override { return true; }
  [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex) const override {
    return FE::ElementType::Triangle3;
  }
  void getCellNodes(FE::GlobalIndex,
                    std::vector<FE::GlobalIndex>& nodes) const override {
    nodes = {0, 1, 2};
  }
  [[nodiscard]] std::array<FE::Real, 3>
  getNodeCoordinates(FE::GlobalIndex node) const override {
    return coordinates_.at(static_cast<std::size_t>(node));
  }
  void getCellCoordinates(
      FE::GlobalIndex,
      std::vector<std::array<FE::Real, 3>>& coordinates) const override {
    coordinates.assign(coordinates_.begin(), coordinates_.end());
  }
  [[nodiscard]] FE::LocalIndex
  getLocalFaceIndex(FE::GlobalIndex, FE::GlobalIndex) const override {
    return 0;
  }
  [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex) const override {
    return -1;
  }
  [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
  getInteriorFaceCells(FE::GlobalIndex) const override {
    return {0, 0};
  }
  void forEachCell(
      std::function<void(FE::GlobalIndex)> callback) const override {
    callback(0);
  }
  void forEachOwnedCell(
      std::function<void(FE::GlobalIndex)> callback) const override {
    callback(0);
  }
  void forEachBoundaryFace(
      int,
      std::function<void(FE::GlobalIndex, FE::GlobalIndex)>) const override {}
  void forEachInteriorFace(
      std::function<void(
          FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>) const override {}

 private:
  const std::array<std::array<FE::Real, 3>, 3> coordinates_{
      {{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}}};
  std::uint64_t geometry_revision_{0};
};

InterfaceExpressions makeExpressions(int dimension = 3) {
  auto scalar_space =
      std::make_shared<FE::spaces::H1Space>(
          dimension == 2 ? FE::ElementType::Triangle3 : FE::ElementType::Tetra4, 1);
  auto vector_space =
      std::make_shared<FE::spaces::ProductSpace>(scalar_space, dimension);
  return InterfaceExpressions{
      .scalar_space = scalar_space,
      .vector_space = vector_space,
      .u_negative = FE::forms::TrialFunction(*vector_space, "u_negative"),
      .p_negative = FE::forms::TrialFunction(*scalar_space, "p_negative"),
      .v_negative = FE::forms::TestFunction(*vector_space, "v_negative"),
      .q_negative = FE::forms::TestFunction(*scalar_space, "q_negative"),
      .u_positive = FE::forms::TrialFunction(*vector_space, "u_positive"),
      .p_positive = FE::forms::TrialFunction(*scalar_space, "p_positive"),
      .v_positive = FE::forms::TestFunction(*vector_space, "v_positive"),
      .q_positive = FE::forms::TestFunction(*scalar_space, "q_positive"),
  };
}

ns::Factories::IncompressibleTwoFluidInterfaceParameters makeParameters() {
  return ns::Factories::IncompressibleTwoFluidInterfaceParameters{
      .dimension = 3,
      .interface_marker = 71,
      .negative_density = FE::Real{1000.0},
      .positive_density = FE::Real{1.0},
      .negative_viscosity = FE::Real{0.01},
      .positive_viscosity = FE::Real{0.001},
      .nitsche_gamma = FE::Real{24.0},
      .surface_tension = FE::Real{0.072},
      .include_transient_penalty = false,
  };
}

ns::Factories::IncompressibleTwoFluidInterfaceForms
build(const ns::Factories::IncompressibleTwoFluidInterfaceParameters &parameters) {
  const auto expressions = makeExpressions();
  return ns::Factories::buildIncompressibleTwoFluidInterfaceForms(
      expressions.u_negative, expressions.p_negative, expressions.v_negative,
      expressions.q_negative, expressions.u_positive, expressions.p_positive,
      expressions.v_positive, expressions.q_positive, parameters);
}

std::shared_ptr<const FE::interfaces::LevelSetGeometrySnapshot>
makeTwoFluidDiagnosticSnapshot(
    const FE::assembly::IMeshAccess& mesh,
    int marker) {
  FE::interfaces::CutInterfaceDomainRequest request;
  request.source = FE::interfaces::LevelSetInterfaceSource::fromField(
      FE::FieldId{0}, 0u, 7u);
  request.generated_domain_id = "two_fluid_interface";
  request.interface_marker = marker;
  request.quadrature_order = 1;
  request.interface_quadrature_order = 1;
  request.volume_quadrature_order = 1;
  request.implicit_geometry_mode = "LinearCorner";
  request.implicit_quadrature_backend = "LinearCorner";
  request.implicit_fallback_status = "None";

  FE::interfaces::LevelSetInterfaceDomain domain(request);
  FE::interfaces::CutInterfaceFragment fragment;
  fragment.interface_marker = marker;
  fragment.parent_cell = 0;
  fragment.local_fragment_index = 0;
  fragment.stable_id = 1u;
  fragment.kind = FE::interfaces::CutInterfaceFragmentKind::Segment;
  fragment.measure = FE::Real{0.5};
  fragment.normal = {{1.0, 0.0, 0.0}};
  fragment.min_gradient_norm = FE::Real{1.0};
  fragment.vertices = {
      FE::interfaces::CutInterfaceVertex{
          .point = {{0.5, 0.0, 0.0}},
          .parent_coordinate = {{0.5, 0.0, 0.0}}},
      FE::interfaces::CutInterfaceVertex{
          .point = {{0.5, 0.5, 0.0}},
          .parent_coordinate = {{0.5, 0.5, 0.0}}},
  };
  fragment.quadrature_points = {
      FE::interfaces::CutInterfaceQuadraturePoint{
          .point = {{0.5, 0.25, 0.0}},
          .parent_coordinate = {{0.5, 0.25, 0.0}},
          .normal = fragment.normal,
          .weight = FE::Real{0.5},
          .reference_measure_factor = FE::Real{0.5},
          .gradient_norm = FE::Real{1.0}},
  };
  domain.addFragment(std::move(fragment));

  const auto add_volume = [&](FE::geometry::CutIntegrationSide side,
                              FE::LocalIndex local_index,
                              FE::GlobalIndex stable_id,
                              FE::Real measure,
                              std::array<FE::Real, 3> centroid) {
    FE::interfaces::CutInterfaceVolumeRegion region;
    region.interface_marker = marker;
    region.parent_cell = 0;
    region.local_region_index = local_index;
    region.stable_id = stable_id;
    region.side = side;
    region.measure = measure;
    region.parent_measure = FE::Real{0.5};
    region.volume_fraction = measure / region.parent_measure;
    region.centroid = centroid;
    region.normal = side == FE::geometry::CutIntegrationSide::Negative
                        ? std::array<FE::Real, 3>{{1.0, 0.0, 0.0}}
                        : std::array<FE::Real, 3>{{-1.0, 0.0, 0.0}};
    region.quadrature_points = {
        FE::geometry::CutQuadraturePoint{
            .point = centroid,
            .normal = region.normal,
            .weight = measure,
            .parent_coordinate = centroid,
            .reference_measure_factor = measure},
    };
    domain.addVolumeRegion(std::move(region));
  };
  add_volume(FE::geometry::CutIntegrationSide::Negative,
             0u,
             2,
             FE::Real{0.375},
             {{FE::Real{2.0} / FE::Real{9.0},
               FE::Real{7.0} / FE::Real{18.0},
               0.0}});
  add_volume(FE::geometry::CutIntegrationSide::Positive,
             1u,
             3,
             FE::Real{0.125},
             {{FE::Real{2.0} / FE::Real{3.0},
               FE::Real{1.0} / FE::Real{6.0},
               0.0}});

  FE::interfaces::LevelSetGeometrySnapshotPolicy policy;
  policy.require_complete_exterior_boundary_partition = false;
  policy.minimum_achieved_quadrature_order = 1;
  FE::interfaces::LevelSetGeometryScalarEvaluator scalar;
  scalar.value = [](FE::GlobalIndex,
                    const std::array<FE::Real, 3>& point,
                    const FE::geometry::CutQuadratureProvenance&) {
    return point[0] - FE::Real{0.5};
  };
  scalar.reference_gradient =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{1.0, 0.0, 0.0}};
      };
  return FE::interfaces::buildLevelSetGeometrySnapshot(
      std::move(domain),
      {},
      {},
      mesh,
      policy,
      std::move(scalar),
      "two-fluid-diagnostic-test");
}

bool expressionContains(const FE::forms::FormExpr &expression,
                        FE::forms::FormExprType target) {
  if (!expression.isValid()) {
    return false;
  }
  std::vector<const FE::forms::FormExprNode *> pending{expression.node()};
  while (!pending.empty()) {
    const auto *node = pending.back();
    pending.pop_back();
    if (node->type() == target) {
      return true;
    }
    for (const auto *child : node->children()) {
      if (child != nullptr) {
        pending.push_back(child);
      }
    }
  }
  return false;
}

struct TwoFluidRegistrationFixture {
  std::shared_ptr<RevisionTrackedTriangleMeshAccess> mesh{
      std::make_shared<RevisionTrackedTriangleMeshAccess>()};
  std::shared_ptr<FE::spaces::H1Space> scalar_space{
      std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1)};
  std::shared_ptr<FE::spaces::ProductSpace> velocity_space{
      std::make_shared<FE::spaces::ProductSpace>(scalar_space, 2)};
  FE::systems::FESystem system{mesh};

  TwoFluidRegistrationFixture() {
    (void)system.addField(FE::systems::FieldSpec{
        .name = "level_set",
        .space = scalar_space,
        .components = 1,
        .source_kind = FE::systems::FieldSourceKind::PrescribedData,
    });
  }

  [[nodiscard]] ns::IncompressibleNavierStokesVMSModule makeModule(
      ns::IncompressibleTwoFluidOptions options = {}) const {
    return ns::IncompressibleNavierStokesVMSModule(
        velocity_space, scalar_space, velocity_space, scalar_space,
        std::move(options));
  }
};


#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
[[nodiscard]] std::shared_ptr<svmp::Mesh>
makeTwoTriangleTwoFluidBoundaryMesh(int boundary_marker) {
  auto base = std::make_shared<svmp::MeshBase>();
  const std::vector<svmp::real_t> coordinates{
      0.0, 0.0,
      1.0, 0.0,
      0.0, 1.0,
      1.0, 1.0,
  };
  const std::vector<svmp::offset_t> cell_offsets{0, 3, 6};
  const std::vector<svmp::index_t> cell_vertices{
      0, 1, 2,
      1, 3, 2,
  };
  const svmp::CellShape triangle{
      svmp::CellFamily::Triangle, 3, 1};
  base->build_from_arrays(
      /*spatial_dim=*/2,
      coordinates,
      cell_offsets,
      cell_vertices,
      std::vector<svmp::CellShape>(2u, triangle));
  base->finalize();

  base->register_label(
      "two_fluid_wall", static_cast<svmp::label_t>(boundary_marker));
  const auto& face_cells = base->face2cell();
  for (svmp::index_t face = 0;
       face < static_cast<svmp::index_t>(face_cells.size());
       ++face) {
    const auto& cells = face_cells[static_cast<std::size_t>(face)];
    const bool first_valid = cells[0] != svmp::INVALID_INDEX;
    const bool second_valid = cells[1] != svmp::INVALID_INDEX;
    if (first_valid == second_valid) {
      continue;
    }
    base->set_boundary_label(
        face, static_cast<svmp::label_t>(boundary_marker));
  }

  const auto phi_handle = svmp::MeshFields::attach_field(
      *base,
      svmp::EntityKind::Vertex,
      "level_set",
      svmp::FieldScalarType::Float64,
      1);
  auto* phi = svmp::MeshFields::field_data_as<svmp::real_t>(
      *base, phi_handle);
  if (phi == nullptr) {
    throw std::runtime_error(
        "two-fluid boundary test could not allocate its level-set field");
  }
  phi[0] = -1.0;
  phi[1] = 0.0;
  phi[2] = 0.0;
  phi[3] = 1.0;
  return svmp::create_mesh(std::move(base));
}
#endif

TEST(IncompressibleTwoFluidModule,
     RejectsUnsupportedConfigurationSemanticsBeforeMutation)
{
  const auto expect_rejected = [](
      const std::function<void(ns::IncompressibleTwoFluidOptions&)>& configure,
      std::string_view expected_diagnostic) {
    TwoFluidRegistrationFixture fixture;
    ns::IncompressibleTwoFluidOptions options;
    configure(options);
    auto module = fixture.makeModule(std::move(options));

    try {
      module.registerOn(fixture.system);
      FAIL() << "Expected unsupported two-fluid configuration semantics to be rejected";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(
          std::string_view(error.what()).find(expected_diagnostic),
          std::string_view::npos)
          << error.what();
    }
    EXPECT_EQ(fixture.system.registeredFieldCount(), 1u);
    EXPECT_EQ(fixture.system.findFieldByName("u_negative"),
              FE::INVALID_FIELD_ID);
    EXPECT_EQ(fixture.system.findFieldByName("u_positive"),
              FE::INVALID_FIELD_ID);
    EXPECT_FALSE(fixture.system.hasOperator("equations"));
    EXPECT_TRUE(
        fixture.system.materialInterfaceTransportVelocityDeclarations()
            .empty());
    EXPECT_TRUE(
        FE::level_set::twoSidedStageHistory(fixture.system).declarations()
            .empty());
  };

  expect_rejected(
      [](auto& options) {
        options.body_force[0] =
            std::numeric_limits<FE::Real>::infinity();
      },
      "unsupported_two_fluid_nonfinite_body_force");
  expect_rejected(
      [](auto& options) { options.body_force[2] = FE::Real{1.0}; },
      "unsupported_two_fluid_out_of_plane_body_force");
  expect_rejected(
      [](auto& options) {
        options.prescribed_pressure_jump =
            std::numeric_limits<FE::Real>::infinity();
      },
      "unsupported_two_fluid_nonfinite_prescribed_pressure_jump");
  expect_rejected(
      [](auto& options) {
        options.prescribed_viscous_traction_jump =
            std::array<FE::Real, 3>{{
                FE::Real{1.0},
                std::numeric_limits<FE::Real>::infinity(),
                FE::Real{0.0}}};
      },
      "unsupported_two_fluid_nonfinite_prescribed_viscous_traction_jump");
  expect_rejected(
      [](auto& options) {
        options.prescribed_viscous_traction_jump =
            std::array<FE::Real, 3>{{
                FE::Real{1.0}, FE::Real{2.0}, FE::Real{3.0}}};
      },
      "unsupported_two_fluid_out_of_plane_prescribed_viscous_traction_jump");
  expect_rejected(
      [](auto& options) {
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            boundary;
        boundary.boundary_marker = 7;
        boundary.value[0] =
            ns::IncompressibleNavierStokesVMSOptions::ScalarValue{1.0};
        options.negative_phase.velocity_dirichlet.push_back(
            std::move(boundary));
      },
      "unsupported_two_fluid_nonhomogeneous_velocity_boundary");
  expect_rejected(
      [](auto& options) {
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            boundary;
        boundary.boundary_marker = 7;
        boundary.value[0] =
            ns::IncompressibleNavierStokesVMSOptions::ScalarValue{
                std::numeric_limits<FE::Real>::infinity()};
        options.shared_velocity_dirichlet.push_back(std::move(boundary));
      },
      "unsupported_two_fluid_nonfinite_shared_velocity_boundary");
  expect_rejected(
      [](auto& options) {
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            boundary;
        boundary.boundary_marker = 7;
        boundary.value[0] = FE::forms::FormExpr::constant(FE::Real{1.0});
        options.shared_velocity_dirichlet.push_back(std::move(boundary));
      },
      "unsupported_two_fluid_shared_velocity_form_expression");
  expect_rejected(
      [](auto& options) {
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            boundary;
        boundary.boundary_marker = 7;
        boundary.value[0] = FE::forms::ScalarCoefficient{};
        options.shared_velocity_dirichlet.push_back(std::move(boundary));
      },
      "unsupported_two_fluid_empty_shared_velocity_coefficient");
  expect_rejected(
      [](auto& options) {
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            shared;
        shared.boundary_marker = 7;
        options.shared_velocity_dirichlet.push_back(std::move(shared));
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            phase_local;
        phase_local.boundary_marker = 7;
        options.negative_phase.velocity_dirichlet.push_back(
            std::move(phase_local));
      },
      "unsupported_two_fluid_overlapping_shared_velocity_boundary_marker");
  expect_rejected(
      [](auto& options) {
        ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC
            boundary;
        boundary.boundary_marker = 7;
        options.positive_phase.velocity_dirichlet = {boundary, boundary};
      },
      "unsupported_two_fluid_duplicate_velocity_boundary_marker");
  expect_rejected(
      [](auto& options) {
        options.shared_pressure_gauge =
            ns::IncompressibleTwoFluidSharedPressureGauge{
                .vertex_gid = -1,
                .pressure = FE::Real{0.0},
            };
      },
      "unsupported_two_fluid_negative_shared_pressure_gauge_vertex_gid");
  expect_rejected(
      [](auto& options) {
        options.shared_pressure_gauge =
            ns::IncompressibleTwoFluidSharedPressureGauge{
                .vertex_gid = 1,
                .pressure =
                    std::numeric_limits<FE::Real>::infinity(),
            };
      },
      "unsupported_two_fluid_nonfinite_shared_pressure_gauge_value");
}

TEST(IncompressibleTwoFluidModule,
     RegistersSharedNonhomogeneousVelocityBoundaryOnBothPhases) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC boundary;
  boundary.boundary_marker = 7;
  boundary.active_components = {{true, true, false}};
  boundary.value[0] =
      ns::IncompressibleNavierStokesVMSOptions::ScalarValue{1.0};
  boundary.value[1] = FE::forms::TimeScalarCoefficient{
      [](FE::Real x, FE::Real, FE::Real, FE::Real time) {
        return x + time;
      }};
  options.shared_velocity_dirichlet.push_back(std::move(boundary));
  auto module = fixture.makeModule(std::move(options));

  ASSERT_NO_THROW(module.registerOn(fixture.system));
  const auto u_negative = fixture.system.findFieldByName("u_negative");
  const auto u_positive = fixture.system.findFieldByName("u_positive");
  ASSERT_NE(u_negative, FE::INVALID_FIELD_ID);
  ASSERT_NE(u_positive, FE::INVALID_FIELD_ID);
  const auto shared_descriptors = static_cast<std::size_t>(std::count_if(
      fixture.system.boundaryConditionDescriptors().begin(),
      fixture.system.boundaryConditionDescriptors().end(),
      [&](const auto& descriptor) {
        return descriptor.boundary_marker == 7 &&
               (descriptor.primary_variable.field_id == u_negative ||
                descriptor.primary_variable.field_id == u_positive);
      }));
  EXPECT_EQ(shared_descriptors, 4u);
  const auto artifact = module.effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_NE(artifact->json.find("\"shared_velocity_dirichlet_count\":1"),
            std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"shared_velocity_dirichlet_policy\":\"identical_external_data_on_both_phase_restrictions\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"shared_velocity_dirichlet\":[{\"marker\":7,\"active_components\":[true,true],\"values\":[{\"kind\":\"literal\",\"value\":1},{\"kind\":\"time_coefficient\"}]}]"),
      std::string::npos);
}

TEST(IncompressibleTwoFluidModule,
     PhaseModulesShareTheSystemDiagnosticRegistry) {
  // Both phase modules declare the Navier-Stokes diagnostic sets in the
  // system's registry and install the pressure-row operators there: the
  // positive phase's declaration keeps what the negative phase installed,
  // and each operator holds the rows of both phases.
  constexpr const char* kSwitch = "SVMP_NS_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC";
  const char* prior = std::getenv(kSwitch);
  const std::optional<std::string> saved =
      prior != nullptr ? std::optional<std::string>(prior) : std::nullopt;
  ::setenv(kSwitch, "1", 1);
  TwoFluidRegistrationFixture fixture;
  auto module = fixture.makeModule();
  bool registered = false;
  try {
    module.registerOn(fixture.system);
    registered = true;
  } catch (const std::exception& error) {
    ADD_FAILURE() << error.what();
  }
  if (saved.has_value()) {
    ::setenv(kSwitch, saved->c_str(), 1);
  } else {
    ::unsetenv(kSwitch);
  }
  ASSERT_TRUE(registered);

  const auto* registry = FE::systems::findDiagnosticRegistry(fixture.system);
  ASSERT_NE(registry, nullptr);
  EXPECT_NO_THROW((void)registry->enabled(ns::post::kConservativeBalanceDiagnostics));
  const auto operators =
      registry->operators(ns::post::kPressureRowContributionDiagnostics);
  ASSERT_FALSE(operators.empty());
  EXPECT_EQ(operators.front(), "equations_diagnostic_ns_galerkin_continuity");
  for (const auto& tag : operators) {
    EXPECT_EQ(std::count(operators.begin(), operators.end(), tag), 1) << tag;
  }
  // Both phases declare the same pressure-row operators once.
  const auto* rows =
      registry->findDeclaration<FE::analysis::RowContributionDeclaration>();
  ASSERT_NE(rows, nullptr);
  ASSERT_EQ(rows->operators.size(), 6u);
  EXPECT_EQ(rows->operators.front().tag, operators.front());
  EXPECT_TRUE(rows->operators.front().installedOn(fixture.system));
  EXPECT_EQ(rows->row_field_name, "Pressure");
  EXPECT_EQ(rows->coupling_field_name, "Velocity");
  bool negative_rows = false;
  bool positive_rows = false;
  for (const auto& line : FE::systems::kernelManifestLines(fixture.system)) {
    if (line.rfind("kernel op=equations_diagnostic_ns_galerkin_continuity ", 0) != 0) {
      continue;
    }
    negative_rows = negative_rows || line.find(":p_negative trial=") != std::string::npos;
    positive_rows = positive_rows || line.find(":p_positive trial=") != std::string::npos;
  }
  EXPECT_TRUE(negative_rows);
  EXPECT_TRUE(positive_rows);
}

TEST(IncompressibleTwoFluidModule,
     EffectiveArtifactDistinguishesStokesAndConvectiveMomentum) {
  TwoFluidRegistrationFixture stokes_fixture;
  ns::IncompressibleTwoFluidOptions stokes_options;
  stokes_options.enable_convection = false;
  auto stokes_module = stokes_fixture.makeModule(std::move(stokes_options));
  stokes_module.registerOn(stokes_fixture.system);
  const auto stokes_artifact =
      stokes_module.effectiveConfigurationArtifact();
  ASSERT_TRUE(stokes_artifact.has_value());
  EXPECT_NE(stokes_artifact->json.find("\"momentum_operator\":\"stokes\""),
            std::string::npos);

  TwoFluidRegistrationFixture convective_fixture;
  auto convective_module = convective_fixture.makeModule({});
  convective_module.registerOn(convective_fixture.system);
  const auto convective_artifact =
      convective_module.effectiveConfigurationArtifact();
  ASSERT_TRUE(convective_artifact.has_value());
  EXPECT_NE(
      convective_artifact->json.find(
          "\"momentum_operator\":\"navier_stokes\""),
      std::string::npos);
}

TEST(IncompressibleTwoFluidModule,
     SharedNonhomogeneousVelocityBoundaryOwnsInactiveExteriorTraceDofs) {
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires native mesh support.";
#else
  constexpr int wall_marker = 73;
  auto mesh = makeTwoTriangleTwoFluidBoundaryMesh(wall_marker);
  auto pressure_space =
      std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
  auto velocity_space =
      std::make_shared<FE::spaces::ProductSpace>(pressure_space, 2);
  FE::systems::FESystem system(mesh);
  (void)system.addField(FE::systems::FieldSpec{
      .name = "level_set",
      .space = pressure_space,
      .components = 1,
      .source_kind = FE::systems::FieldSourceKind::PrescribedData,
  });

  ns::IncompressibleTwoFluidOptions options;
  options.interface_marker = 7301;
  options.enable_convection = false;
  ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC wall;
  wall.boundary_marker = wall_marker;
  wall.active_components = {{true, true, false}};
  wall.value[0] =
      ns::IncompressibleNavierStokesVMSOptions::ScalarValue{1.25};
  wall.value[1] =
      ns::IncompressibleNavierStokesVMSOptions::ScalarValue{-0.75};
  options.shared_velocity_dirichlet.push_back(std::move(wall));

  ns::IncompressibleNavierStokesVMSModule module(
      velocity_space,
      pressure_space,
      velocity_space,
      pressure_space,
      std::move(options));
  ASSERT_NO_THROW(module.registerOn(system));
  ASSERT_NO_THROW(system.setup({}));

  constexpr std::array<FE::Real, 2> expected{{1.25, -0.75}};
  const auto expect_physical_trace = [&] {
    for (const std::string_view field : {"u_negative", "u_positive"}) {
      for (int component = 0; component < 2; ++component) {
        const auto dofs = system.fieldMap()
                              .getComponentDofs(
                                  std::string(field),
                                  static_cast<FE::LocalIndex>(component))
                              .toVector();
        ASSERT_EQ(dofs.size(), 4u);
        for (const auto dof : dofs) {
          const auto constraint = system.constraints().getConstraint(dof);
          ASSERT_TRUE(constraint.has_value());
          EXPECT_TRUE(constraint->isDirichlet());
          EXPECT_NEAR(
              constraint->inhomogeneity,
              expected[static_cast<std::size_t>(component)],
              FE::Real{1.0e-14});
        }
      }
    }
  };
  expect_physical_trace();
#endif
}

TEST(IncompressibleTwoFluidModule,
     ExplicitSharedPressureGaugePinsRequestedGlobalVertex) {
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires native mesh support.";
#else
  constexpr int wall_marker = 73;
  auto mesh = makeTwoTriangleTwoFluidBoundaryMesh(wall_marker);
  mesh->base().set_vertex_gids({101, 102, 103, 104});
  auto pressure_space =
      std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
  auto velocity_space =
      std::make_shared<FE::spaces::ProductSpace>(pressure_space, 2);
  FE::systems::FESystem system(mesh);
  (void)system.addField(FE::systems::FieldSpec{
      .name = "level_set",
      .space = pressure_space,
      .components = 1,
      .source_kind = FE::systems::FieldSourceKind::PrescribedData,
  });

  ns::IncompressibleTwoFluidOptions options;
  options.interface_marker = 7301;
  options.enable_convection = false;
  options.shared_pressure_gauge =
      ns::IncompressibleTwoFluidSharedPressureGauge{
          .vertex_gid = 101,
          .pressure = FE::Real{4.25},
      };
  ns::IncompressibleNavierStokesVMSModule module(
      velocity_space,
      pressure_space,
      velocity_space,
      pressure_space,
      std::move(options));
  ASSERT_NO_THROW(module.registerOn(system));

  const auto artifact = module.effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_NE(
      artifact->json.find(
          "\"shared_gauge_policy\":\"explicit_global_vertex_gid\""),
      std::string::npos);
  EXPECT_NE(artifact->json.find("\"shared_gauge_vertex_gid\":101"),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"shared_gauge_value\":4.25"),
            std::string::npos);

  ASSERT_NO_THROW(system.setup({}));
  const auto pressure = system.findFieldByName("p_negative");
  ASSERT_NE(pressure, FE::INVALID_FIELD_ID);
  const auto* entity_map =
      system.fieldDofHandler(pressure).getEntityDofMap();
  ASSERT_NE(entity_map, nullptr);
  const auto vertex_dofs = entity_map->getVertexDofs(0);
  ASSERT_EQ(vertex_dofs.size(), 1u);
  const auto constraint = system.constraints().getConstraint(
      system.fieldDofOffset(pressure) + vertex_dofs.front());
  ASSERT_TRUE(constraint.has_value());
  EXPECT_TRUE(constraint->isDirichlet());
  EXPECT_DOUBLE_EQ(constraint->inhomogeneity, FE::Real{4.25});
#endif
}

TEST(IncompressibleTwoFluidInterface, PhaseBundlesPreserveEveryOrderedChannel) {
  using namespace FE::forms;
  using Forms = ns::Factories::IncompressibleTwoFluidInterfaceForms;
  using Phase = ns::Factories::IncompressiblePhaseSymbols;
  const std::array<std::pair<const char*, FormExpr Forms::*>, 12> channels{{
      {"consistency", &Forms::consistency}, {"adjoint", &Forms::adjoint},
      {"penalty", &Forms::penalty}, {"surface energy", &Forms::surface_energy},
      {"pressure jump", &Forms::prescribed_pressure_jump},
      {"viscous jump", &Forms::prescribed_viscous_traction_jump}, {"residual", &Forms::residual},
      {"negative viscous traction", &Forms::negative_viscous_traction},
      {"negative pressure traction", &Forms::negative_pressure_traction},
      {"positive viscous traction", &Forms::positive_viscous_traction},
      {"positive pressure traction", &Forms::positive_pressure_traction},
      {"penalty scale", &Forms::penalty_scale}}};
  for (const int dimension : {2, 3}) {
    const auto e = makeExpressions(dimension);
    const Phase negative{e.u_negative, e.p_negative, e.v_negative, e.q_negative};
    const Phase positive{e.u_positive, e.p_positive, e.v_positive, e.q_positive};
    for (const bool transient : {false, true}) {
      for (const bool surface : {false, true}) {
        for (const bool jumps : {false, true}) {
          SCOPED_TRACE(::testing::Message() << dimension << ' ' << transient << ' ' << surface << ' ' << jumps);
          auto parameters = makeParameters();
          parameters.dimension = dimension;
          parameters.include_transient_penalty = transient;
          parameters.surface_tension = surface ? 0.072 : 0.0;
          if (jumps) {
            parameters.prescribed_pressure_jump = 3.0;
            parameters.prescribed_viscous_traction_jump =
                std::array<FE::Real, 3>{2.0, -4.0, dimension == 3 ? 1.0 : 0.0};
          }
          const auto actual = ns::Factories::buildIncompressibleTwoFluidInterfaceForms(negative, positive, parameters);
          const auto positional = ns::Factories::buildIncompressibleTwoFluidInterfaceForms(
              e.u_negative, e.p_negative, e.v_negative, e.q_negative,
              e.u_positive, e.p_positive, e.v_positive, e.q_positive, parameters);
          const auto weights = ns::Factories::incompressibleTwoFluidInterfaceWeights(parameters);
          EXPECT_NE(weights.negative_traction, weights.positive_traction);
          EXPECT_DOUBLE_EQ(actual.weights.negative_traction, weights.negative_traction);
          EXPECT_DOUBLE_EQ(actual.weights.positive_traction, weights.positive_traction);
          EXPECT_DOUBLE_EQ(actual.weights.negative_complement, weights.negative_complement);
          EXPECT_DOUBLE_EQ(actual.weights.positive_complement, weights.positive_complement);
          EXPECT_DOUBLE_EQ(actual.weights.harmonic_viscosity, weights.harmonic_viscosity);
          EXPECT_DOUBLE_EQ(actual.weights.harmonic_density, weights.harmonic_density);

          // Spell the original expanded terms independently of the new phase
          // bundles and helpers. The ordered left folds are part of this contract.
          Forms expected;
          const auto n = FormExpr::normal();
          const auto identity = FormExpr::identity(dimension);
          const std::array velocities{e.u_negative, e.u_positive};
          const std::array pressures{e.p_negative, e.p_positive};
          const std::array tests{e.v_negative, e.v_positive};
          const std::array pressure_tests{e.q_negative, e.q_positive};
          const std::array viscosities{parameters.negative_viscosity, parameters.positive_viscosity};
          const std::array traction_weights{weights.negative_traction, weights.positive_traction};
          const auto measure = [&](const FormExpr& form) { return form.dI(parameters.interface_marker); };
          const auto append = [](FormExpr& form, const FormExpr& term) { form = form.isValid() ? form + term : term; };
          for (std::size_t phase = 0; phase < 2; ++phase) {
            const auto w = FormExpr::constant(traction_weights[phase]);
            const auto mu = FormExpr::constant(viscosities[phase]);
            const auto traction = (FormExpr::constant(2.0) * mu * sym(grad(velocities[phase]))) * n;
            const auto pressure_traction = (-pressures[phase] * identity) * n;
            (phase == 0 ? expected.negative_viscous_traction : expected.positive_viscous_traction) = traction;
            (phase == 0 ? expected.negative_pressure_traction : expected.positive_pressure_traction) =
                pressure_traction;
            append(expected.consistency, measure(-w * inner(traction, e.v_negative)));
            append(expected.consistency, measure(-w * inner(pressure_traction, e.v_negative)));
            append(expected.consistency, measure(w * inner(traction, e.v_positive)));
            append(expected.consistency, measure(w * inner(pressure_traction, e.v_positive)));
            const auto test_traction = (FormExpr::constant(2.0) * mu * sym(grad(tests[phase]))) * n;
            const auto pressure_test_traction = (pressure_tests[phase] * identity) * n;
            append(expected.adjoint, measure(-w * inner(test_traction, e.u_negative)));
            append(expected.adjoint, measure(-w * inner(pressure_test_traction, e.u_negative)));
            append(expected.adjoint, measure(w * inner(test_traction, e.u_positive)));
            append(expected.adjoint, measure(w * inner(pressure_test_traction, e.u_positive)));
          }
          auto penalty = FormExpr::constant(weights.harmonic_viscosity) / hNormal();
          if (transient) {
            penalty = penalty + FormExpr::constant(weights.harmonic_density) * hNormal() / FormExpr::effectiveTimeStep();
          }
          penalty = FormExpr::constant(parameters.nitsche_gamma) * penalty;
          expected.penalty_scale = penalty;
          expected.penalty = measure(penalty * inner(e.u_negative, e.v_negative)) +
                             measure(-penalty * inner(e.u_negative, e.v_positive)) +
                             measure(-penalty * inner(e.u_positive, e.v_negative)) +
                             measure(penalty * inner(e.u_positive, e.v_positive));
          expected.residual = expected.consistency + expected.adjoint + expected.penalty;
          const auto wn = FormExpr::constant(weights.negative_complement);
          const auto wp = FormExpr::constant(weights.positive_complement);
          if (jumps) {
            const auto pressure = FormExpr::constant(*parameters.prescribed_pressure_jump);
            expected.prescribed_pressure_jump = measure(pressure * wn * inner(n, e.v_negative)) +
                                                measure(pressure * wp * inner(n, e.v_positive));
            expected.residual = expected.residual + expected.prescribed_pressure_jump;
            std::vector<FormExpr> components;
            for (int component = 0; component < dimension; ++component) {
              components.push_back(FormExpr::constant((*parameters.prescribed_viscous_traction_jump)[component]));
            }
            const auto target = FormExpr::asVector(std::move(components));
            expected.prescribed_viscous_traction_jump = measure(-wn * inner(target, e.v_negative)) +
                                                       measure(-wp * inner(target, e.v_positive));
            expected.residual = expected.residual + expected.prescribed_viscous_traction_jump;
          }
          if (surface) {
            const auto gamma = FormExpr::constant(parameters.surface_tension);
            const auto projector = identity - outer(n, n);
            expected.surface_energy = measure(gamma * wn * inner(projector, grad(e.v_negative))) +
                                      measure(gamma * wp * inner(projector, grad(e.v_positive)));
            expected.residual = expected.residual + expected.surface_energy;
          }
          for (const auto& [name, member] : channels) {
            SCOPED_TRACE(name);
            const auto& want = expected.*member;
            for (const auto* result : {&actual, &positional}) {
              const auto& got = (*result).*member;
              ASSERT_EQ(got.isValid(), want.isValid());
              if (want.isValid()) {
                EXPECT_EQ(FE::systems::formExprTreeHash(got), FE::systems::formExprTreeHash(want));
                EXPECT_EQ(got.toString(), want.toString());
              }
            }
          }
        }
      }
    }
  }
}

TEST(IncompressibleTwoFluidInterface, PhaseBundlesPreserveValidationOrderAndMessages) {
  using Phase = ns::Factories::IncompressiblePhaseSymbols;
  Phase negative;
  Phase positive;
  auto parameters = makeParameters();
  const auto expect_error = [&](const std::string& expected) {
    const auto check = [&](const auto& invoke) {
      try {
        (void)invoke();
        FAIL() << "Expected " << expected;
      } catch (const std::invalid_argument& error) {
        EXPECT_EQ(error.what(), expected);
      }
    };
    check([&] { return ns::Factories::buildIncompressibleTwoFluidInterfaceForms(negative, positive, parameters); });
    check([&] { return ns::Factories::buildIncompressibleTwoFluidInterfaceForms(
        negative.velocity, negative.pressure, negative.velocity_test, negative.pressure_test,
        positive.velocity, positive.pressure, positive.velocity_test, positive.pressure_test, parameters); });
  };
  parameters.dimension = 1;
  expect_error("incompressible two-fluid interface requires dimension 2 or 3");
  parameters = makeParameters();
  const auto e = makeExpressions();
  const std::array originals{e.u_negative, e.p_negative, e.v_negative, e.q_negative,
                             e.u_positive, e.p_positive, e.v_positive, e.q_positive};
  const std::array slots{&negative.velocity, &negative.pressure, &negative.velocity_test, &negative.pressure_test,
                         &positive.velocity, &positive.pressure, &positive.velocity_test, &positive.pressure_test};
  const std::array names{"negative velocity", "negative pressure", "negative velocity test", "negative pressure test",
                         "positive velocity", "positive pressure", "positive velocity test", "positive pressure test"};
  for (std::size_t i = 0; i < slots.size(); ++i) {
    expect_error(std::string("incompressible two-fluid interface requires ") + names[i]);
    *slots[i] = originals[i];
  }
  EXPECT_NO_THROW((void)ns::Factories::buildIncompressibleTwoFluidInterfaceForms(negative, positive, parameters));
}

TEST(IncompressibleTwoFluidInterface,
     ViscosityWeightsAreComplementaryAndSideReversalInvariant) {
  const auto parameters = makeParameters();
  const auto weights = ns::Factories::incompressibleTwoFluidInterfaceWeights(parameters);
  EXPECT_NEAR(weights.negative_traction + weights.positive_traction,
              FE::Real{1.0},
              FE::Real{4.0} * std::numeric_limits<FE::Real>::epsilon());
  EXPECT_DOUBLE_EQ(weights.negative_complement, weights.positive_traction);
  EXPECT_DOUBLE_EQ(weights.positive_complement, weights.negative_traction);

  auto reversed = parameters;
  std::swap(reversed.negative_density, reversed.positive_density);
  std::swap(reversed.negative_viscosity, reversed.positive_viscosity);
  const auto reversed_weights =
      ns::Factories::incompressibleTwoFluidInterfaceWeights(reversed);
  EXPECT_DOUBLE_EQ(reversed_weights.negative_traction,
                   weights.positive_traction);
  EXPECT_DOUBLE_EQ(reversed_weights.positive_traction,
                   weights.negative_traction);
  EXPECT_DOUBLE_EQ(reversed_weights.harmonic_viscosity,
                   weights.harmonic_viscosity);
  EXPECT_DOUBLE_EQ(reversed_weights.harmonic_density, weights.harmonic_density);
}

TEST(IncompressibleTwoFluidInterface,
     WeightsRemainFiniteWithoutOverflowAtExtremeMaterialScales) {
  auto parameters = makeParameters();
  parameters.negative_density = std::numeric_limits<FE::Real>::max();
  parameters.positive_density =
      std::numeric_limits<FE::Real>::max() / FE::Real{2.0};
  parameters.negative_viscosity =
      std::numeric_limits<FE::Real>::max() / FE::Real{4.0};
  parameters.positive_viscosity =
      std::numeric_limits<FE::Real>::max() / FE::Real{2.0};
  const auto weights = ns::Factories::incompressibleTwoFluidInterfaceWeights(parameters);
  EXPECT_TRUE(std::isfinite(weights.negative_traction));
  EXPECT_TRUE(std::isfinite(weights.positive_traction));
  EXPECT_TRUE(std::isfinite(weights.harmonic_viscosity));
  EXPECT_TRUE(std::isfinite(weights.harmonic_density));
  EXPECT_NEAR(weights.negative_traction + weights.positive_traction,
              FE::Real{1.0},
              FE::Real{4.0} * std::numeric_limits<FE::Real>::epsilon());
}

TEST(IncompressibleTwoFluidInterface,
     ResidualCompilesAsFourFieldGeneratedInterfaceCoupling) {
  const auto forms = build(makeParameters());
  EXPECT_TRUE(forms.consistency.isValid());
  EXPECT_TRUE(forms.adjoint.isValid());
  EXPECT_TRUE(forms.penalty.isValid());
  EXPECT_TRUE(forms.surface_energy.isValid());
  EXPECT_TRUE(forms.residual.isValid());

  FE::forms::FormCompiler compiler;
  const auto mixed =
      compiler.compileMixed(forms.residual, FE::forms::FormKind::Residual);
  EXPECT_EQ(mixed.numTestFields(), 4u);
  EXPECT_EQ(mixed.numTrialFields(), 4u);
  EXPECT_TRUE(mixed.domainSummary().has_interface_face_terms);
  ASSERT_EQ(mixed.domainSummary().interface_markers.size(), 1u);
  EXPECT_EQ(mixed.domainSummary().interface_markers.front(), 71);
  EXPECT_EQ(mixed.numActiveBlocks(), 12u);
}

TEST(IncompressibleTwoFluidInterface,
     LiteralZeroSurfaceTensionOmitsSurfaceEnergyTree) {
  auto parameters = makeParameters();
  parameters.surface_tension = FE::Real{0.0};
  const auto forms = build(parameters);
  EXPECT_FALSE(forms.surface_energy.isValid());
  EXPECT_TRUE(forms.residual.isValid());
}

TEST(IncompressibleTwoFluidInterface,
     PrescribedPlanarPressureJumpUsesBothComplementaryTestTraces) {
  auto parameters = makeParameters();
  parameters.surface_tension = FE::Real{0.0};
  parameters.prescribed_pressure_jump = FE::Real{3.0};
  const auto forms = build(parameters);
  ASSERT_TRUE(forms.prescribed_pressure_jump.isValid());
  EXPECT_FALSE(forms.surface_energy.isValid());
  EXPECT_TRUE(forms.residual.isValid());
  const auto expression = forms.prescribed_pressure_jump.toString();
  EXPECT_NE(expression.find("inner(n, v_negative)"), std::string::npos);
  EXPECT_NE(expression.find("inner(n, v_positive)"), std::string::npos);
  EXPECT_NE(expression.find("3"), std::string::npos);
}

TEST(IncompressibleTwoFluidInterface,
     PrescribedViscousTractionJumpUsesGlobalVectorAndComposesWithPressure) {
  auto parameters = makeParameters();
  parameters.surface_tension = FE::Real{0.0};
  parameters.prescribed_pressure_jump = FE::Real{3.0};
  parameters.prescribed_viscous_traction_jump =
      std::array<FE::Real, 3>{{
          FE::Real{2.0}, FE::Real{-4.0}, FE::Real{1.0}}};
  const auto forms = build(parameters);

  ASSERT_TRUE(forms.prescribed_pressure_jump.isValid());
  ASSERT_TRUE(forms.prescribed_viscous_traction_jump.isValid());
  EXPECT_TRUE(forms.residual.isValid());
  const auto expression = forms.prescribed_viscous_traction_jump.toString();
  EXPECT_NE(expression.find("inner(as_vector(2, -4, 1), v_negative)"),
            std::string::npos)
      << expression;
  EXPECT_NE(expression.find("inner(as_vector(2, -4, 1), v_positive)"),
            std::string::npos)
      << expression;
}

TEST(IncompressibleTwoFluidInterface,
     TransientPenaltyRetainsEffectiveStepTerminal) {
  auto parameters = makeParameters();
  parameters.include_transient_penalty = true;
  parameters.surface_tension = FE::Real{0.0};
  const auto forms = build(parameters);
  EXPECT_TRUE(expressionContains(forms.penalty,
                                 FE::forms::FormExprType::EffectiveTimeStep));
}

TEST(IncompressibleTwoFluidInterface, RejectsInvalidParameters) {
  auto parameters = makeParameters();
  parameters.dimension = 1;
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.interface_marker = -1;
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.negative_density = FE::Real{0.0};
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.positive_viscosity = std::numeric_limits<FE::Real>::quiet_NaN();
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.nitsche_gamma = FE::Real{-1.0};
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.surface_tension = FE::Real{-1.0};
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.prescribed_pressure_jump =
      std::numeric_limits<FE::Real>::quiet_NaN();
  EXPECT_THROW(build(parameters), std::invalid_argument);

  parameters = makeParameters();
  parameters.prescribed_viscous_traction_jump =
      std::array<FE::Real, 3>{{
          FE::Real{0.0},
          std::numeric_limits<FE::Real>::quiet_NaN(),
          FE::Real{0.0}}};
  EXPECT_THROW(build(parameters), std::invalid_argument);
}

TEST(IncompressibleTwoFluidInterface, RejectsMissingExpression) {
  const auto expressions = makeExpressions();
  EXPECT_THROW((void)ns::Factories::buildIncompressibleTwoFluidInterfaceForms(
                   FE::forms::FormExpr{}, expressions.p_negative,
                   expressions.v_negative, expressions.q_negative,
                   expressions.u_positive, expressions.p_positive,
                   expressions.v_positive, expressions.q_positive,
                   makeParameters()),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The measured 0-forms of the group (Factories::incompressibleTwoFluidStageFunctionals)
// ---------------------------------------------------------------------------

namespace stage_functionals {

namespace quad_cut = FE::testing::quad_cut;
using FE::forms::FormExpr;
using Functionals = std::vector<FE::systems::FunctionalFormDeclaration>;
using Values = std::map<std::string, FE::systems::FunctionalFormValue, std::less<>>;
using Masses = std::map<std::string, FE::Real, std::less<>>;
using Phase = ns::Factories::IncompressiblePhaseSymbols;
using PlaneVector = std::array<FE::Real, 2>;
constexpr FE::Real kEpsilon = std::numeric_limits<FE::Real>::epsilon();

/// The parameters of the tests: unequal phases, surface tension, the
/// transient penalty and both prescribed jumps.
ns::Factories::IncompressibleTwoFluidInterfaceParameters stageParameters(int dimension = 2) {
  return ns::Factories::IncompressibleTwoFluidInterfaceParameters{
      .dimension = dimension,
      .interface_marker = 71,
      .negative_density = FE::Real{4.0},
      .positive_density = FE::Real{2.0},
      .negative_viscosity = FE::Real{2.0},
      .positive_viscosity = FE::Real{0.5},
      .nitsche_gamma = FE::Real{6.0},
      .surface_tension = FE::Real{0.5},
      .include_transient_penalty = true,
      .prescribed_pressure_jump = FE::Real{3.0},
      .prescribed_viscous_traction_jump = std::array<FE::Real, 3>{{6.0, 7.0, 0.0}},
  };
}

/// The names the functionals must have, in order: the evaluation
/// catalogue's sums of the interface, then those of each phase (negative
/// first), a vector sum per component; the prescribed jumps' sums as
/// @p pressure_target and @p viscous_target hold.
std::vector<std::string> expectedNames(bool pressure_target, bool viscous_target) {
  std::vector<std::string> names;
  const auto add = [&](const std::string& name, int components) {
    if (components == 1) {
      names.push_back(name);
      return;
    }
    for (int k = 0; k < components; ++k) {
      names.push_back(name + "." + std::to_string(k));
    }
  };
  for (const auto& [name, components] : std::vector<std::pair<std::string, int>>{
           {"interface_quadrature_points", 1}, {"interface_measure", 1}, {"interface_normal_integral", 3},
           {"velocity_jump_sq", 1}, {"velocity_jump_normal_sq", 1}, {"velocity_jump_tangential_sq", 1},
           {"negative_normal_flux", 1}, {"positive_normal_flux", 1}, {"negative_traction_integral", 3},
           {"positive_traction_integral", 3}, {"traction_jump_integral", 3}, {"traction_jump_normal_integral", 1},
           {"traction_jump_sq", 1}, {"negative_viscous_traction_integral", 3},
           {"positive_viscous_traction_integral", 3}, {"viscous_traction_jump_integral", 3},
           {"viscous_traction_jump_sq", 1}, {"pressure_jump_integral", 1}, {"pressure_jump_sq", 1},
           {"surface_energy_work", 1}, {"nitsche_consistency_work", 1}, {"nitsche_adjoint_work", 1},
           {"nitsche_penalty_work", 1}}) {
    add(name, components);
  }
  if (pressure_target) {
    add("prescribed_pressure_jump_error_sq", 1);
  }
  if (viscous_target) {
    add("prescribed_viscous_traction_jump_error_sq", 1);
  }
  if (pressure_target || viscous_target) {
    add("prescribed_stress_jump_residual_sq", 1);
  }
  for (const char* phase : {"negative", "positive"}) {
    for (const auto& [quantity, components] : std::vector<std::pair<std::string, int>>{
             {"quadrature_point_count", 1}, {"volume", 1}, {"velocity_integral", 3},
             {"velocity_squared_integral", 1}, {"maximum_velocity_squared", 1}, {"pressure_integral", 1},
             {"pressure_squared_integral", 1}, {"pressure_gradient_integral", 3},
             {"hydrostatic_residual_integral", 3}, {"hydrostatic_residual_squared", 1}}) {
      add(std::string(phase) + "." + quantity, components);
    }
  }
  return names;
}

/// Whether the functional @p name is read as its point count (the group's
/// counts) or as its largest value (a phase's largest squared speed).
bool countRead(std::string_view name) {
  return name == "interface_quadrature_points" || name.ends_with(".quadrature_point_count");
}
bool maximumRead(std::string_view name) { return name.ends_with(".maximum_velocity_squared"); }

/// The frozen state of two phases and the interface forms built with it in
/// their test slots.
struct FrozenState {
  FormExpr u_negative{};
  FormExpr p_negative{};
  FormExpr u_positive{};
  FormExpr p_positive{};
  ns::Factories::IncompressibleTwoFluidInterfaceForms forms{};
};

FrozenState frozenState(const Phase& negative, const Phase& positive,
                        const ns::Factories::IncompressibleTwoFluidInterfaceParameters& parameters) {
  using FE::forms::frozen;
  FrozenState s{frozen(negative.velocity), frozen(negative.pressure), frozen(positive.velocity),
                frozen(positive.pressure), {}};
  s.forms = ns::Factories::buildIncompressibleTwoFluidInterfaceForms(
      {s.u_negative, s.p_negative, s.u_negative, s.p_negative}, {s.u_positive, s.p_positive, s.u_positive, s.p_positive},
      parameters);
  return s;
}

/// The two phases on a snapshot system (SnapshotSystemFixture.h): u- (field
/// 0), p- (1), u+ (2), p+ (3) on one P1 space of the cell, two velocity
/// components, and the level set phi (4, the snapshot's source), with the
/// phases' state and test symbols.
struct StageSystem {
  quad_cut::SnapshotSystem s{};
  Phase negative{};
  Phase positive{};
  ns::Factories::IncompressibleTwoFluidInterfaceParameters parameters{};
  std::array<FE::Real, 3> body_force{{0.5, -2.0, 0.0}};
  std::vector<FE::Real> state{};

  [[nodiscard]] FE::systems::FESystem& system() const { return *s.system; }
  [[nodiscard]] Functionals functionals() const {
    return ns::Factories::incompressibleTwoFluidStageFunctionals(negative, positive, parameters, body_force);
  }
  [[nodiscard]] FrozenState frozen() const { return frozenState(negative, positive, parameters); }
};

/// The stage system on the quadrilateral cut at x = 1/2 (@p quad) or on the
/// triangle cut by the level set of corner values @p triangle_cut, with
/// @p parameters at the cut's interface marker.  With @p channels each
/// channel of the interface forms at the system's symbols is installed as an
/// operator of its own on the fields it tests: "consistency", "adjoint",
/// "penalty", "surface".
StageSystem stageSystem(bool quad, ns::Factories::IncompressibleTwoFluidInterfaceParameters parameters,
                        bool channels = false,
                        const std::array<FE::Real, 3>& triangle_cut = {{-0.5, -0.5, 0.5}}) {
  StageSystem e;
  const auto type = quad ? FE::ElementType::Quad4 : FE::ElementType::Triangle3;
  parameters.interface_marker = quad ? 107 : 151;
  e.parameters = parameters;
  const auto prepare = [&](FE::systems::FESystem& system) {
    using namespace FE::forms;
    const auto scalar = std::make_shared<FE::spaces::H1Space>(type, 1);
    const auto vector = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    const auto u_minus = system.addField(FE::systems::FieldSpec{.name = "u_minus", .space = vector, .components = 2});
    const auto p_minus = system.addField(FE::systems::FieldSpec{.name = "p_minus", .space = scalar, .components = 1});
    const auto u_plus = system.addField(FE::systems::FieldSpec{.name = "u_plus", .space = vector, .components = 2});
    const auto p_plus = system.addField(FE::systems::FieldSpec{.name = "p_plus", .space = scalar, .components = 1});
    (void)system.addField(FE::systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
    e.negative = {StateField(u_minus, *vector, "u_minus"), StateField(p_minus, *scalar, "p_minus"),
                  TestField(u_minus, *vector, "v_minus"), TestField(p_minus, *scalar, "q_minus")};
    e.positive = {StateField(u_plus, *vector, "u_plus"), StateField(p_plus, *scalar, "p_plus"),
                  TestField(u_plus, *vector, "v_plus"), TestField(p_plus, *scalar, "q_plus")};
    if (channels) {
      // Each channel on the fields it tests (the velocities, and for the adjoint the pressures too), every field
      // its unknown.
      const auto forms = ns::Factories::buildIncompressibleTwoFluidInterfaceForms(e.negative, e.positive, e.parameters);
      const std::vector<FE::FieldId> velocities{u_minus, u_plus};
      const std::vector<FE::FieldId> all{u_minus, p_minus, u_plus, p_plus};
      const std::array<std::tuple<const char*, FormExpr, const std::vector<FE::FieldId>*>, 4> installed{{
          {"consistency", forms.consistency, &velocities},
          {"adjoint", forms.adjoint, &all},
          {"penalty", forms.penalty, &velocities},
          {"surface", forms.surface_energy, &velocities}}};
      for (const auto& [op, channel, fields] : installed) {
        FE::systems::FormInstallOptions options;
        options.extra_trial_fields = all;
        (void)FE::systems::installFormulation(system, op, std::span<const FE::FieldId>(*fields), channel, options);
      }
    }
    FE::systems::SetupOptions setup;
    setup.use_constraints_in_assembly = false;
    system.setup(setup);
  };
  e.s = quad ? quad_cut::quadSystem(prepare) : quad_cut::triangleSystemCutBy(triangle_cut, prepare);
  e.state.assign(static_cast<std::size_t>(e.system().dofHandler().getNumDofs()), FE::Real{0.0});
  return e;
}

/// Sets the nodal values of field @p name of @p e to @p f at the cell's
/// vertices (component c to f(x, y)[c]; a scalar field to f(x, y)[0]).
void setField(StageSystem& e, const char* name, const std::function<PlaneVector(FE::Real, FE::Real)>& f) {
  auto& system = e.system();
  const auto field = system.findFieldByName(name);
  ASSERT_NE(field, FE::INVALID_FIELD_ID);
  const auto offset = system.fieldDofOffset(field);
  std::vector<FE::GlobalIndex> nodes;
  e.s.mesh->getCellNodes(0, nodes);
  for (const auto node : nodes) {
    const auto x = e.s.mesh->getNodeCoordinates(node);
    const auto value = f(x[0], x[1]);
    const auto dofs = system.fieldDofHandler(field).getEntityDofMap()->getVertexDofs(node);
    ASSERT_LE(dofs.size(), 2u);
    for (std::size_t c = 0; c < dofs.size(); ++c) {
      e.state.at(static_cast<std::size_t>(offset + dofs[c])) = value[c];
    }
  }
}

/// The affine phases of the tests: a pressure and a normal velocity jump on
/// either cut, each component of one sign at every vertex.
PlaneVector negativeVelocity(FE::Real x, FE::Real y) { return {1.0 + 2.0 * x + 0.5 * y, -1.0 - x + 0.5 * y}; }
PlaneVector positiveVelocity(FE::Real x, FE::Real y) { return {-0.5 - x - y, 2.0 + 0.25 * x + y}; }
PlaneVector negativePressure(FE::Real x, FE::Real y) { return {3.0 + x + 2.0 * y, 0.0}; }
PlaneVector positivePressure(FE::Real x, FE::Real y) { return {1.0 + 0.5 * x + 0.25 * y, 0.0}; }

void setAffinePhases(StageSystem& e) {
  setField(e, "u_minus", negativeVelocity);
  setField(e, "u_plus", positiveVelocity);
  setField(e, "p_minus", negativePressure);
  setField(e, "p_plus", positivePressure);
}

/// The values of @p forms on @p e at its state, at time 0 and step @p dt.
std::vector<FE::systems::FunctionalFormValue> evaluateForms(const StageSystem& e, const std::vector<FormExpr>& forms,
                                                            FE::Real dt) {
  FE::systems::SystemStateView view;
  view.time = 0.0;
  view.dt = dt;
  view.u = std::span<const FE::Real>(e.state);
  return FE::systems::evaluateFunctionalForms(e.system(), forms, view,
                                              FE::systems::activeCollectiveCommunicator(e.system()));
}

/// The values of @p functionals on @p e at its state and step @p dt, by name.
Values evaluate(const StageSystem& e, const Functionals& functionals, FE::Real dt) {
  std::vector<FormExpr> forms;
  for (const auto& functional : functionals) {
    forms.push_back(functional.form);
  }
  const auto values = evaluateForms(e, forms, dt);
  Values named;
  for (std::size_t i = 0; i < functionals.size(); ++i) {
    named.emplace(functionals[i].name, values[i]);
  }
  return named;
}

/// The scale form of each functional of @p e whose integrand holds a
/// difference of the phases' values: the integrand with each difference
/// a- - a+ replaced by |a-| + |a+| and each squared difference |a- - a+|^2 by
/// 2 |a- - a+| (|a-| + |a+|), a target counted as a third value.
std::map<std::string, FormExpr, std::less<>> scaleForms(const StageSystem& e) {
  using namespace FE::forms;
  const auto s = e.frozen();
  const auto& p = e.parameters;
  const int m = p.interface_marker;
  const auto on_interface = [m](const FormExpr& integrand) { return integrand.dI(m); };
  const auto n = FormExpr::normal();
  const auto two = FormExpr::constant(FE::Real{2.0});
  const auto& tn_negative = s.forms.negative_viscous_traction;
  const auto& tn_positive = s.forms.positive_viscous_traction;
  const auto& pn_negative = s.forms.negative_pressure_traction;
  const auto& pn_positive = s.forms.positive_pressure_traction;
  const auto t_negative = tn_negative + pn_negative;
  const auto t_positive = tn_positive + pn_positive;
  const auto jump = s.u_negative - s.u_positive;
  const auto velocity_scale = norm(s.u_negative) + norm(s.u_positive);
  const auto flux_negative = inner(s.u_negative, n);
  const auto flux_positive = inner(s.u_positive, n);
  const auto flux_scale = abs(flux_negative) + abs(flux_positive);
  const auto pressure_scale = abs(s.p_negative) + abs(s.p_positive);
  const auto w_negative = FormExpr::constant(s.forms.weights.negative_traction);
  const auto w_positive = FormExpr::constant(s.forms.weights.positive_traction);
  std::map<std::string, FormExpr, std::less<>> scale;
  scale["velocity_jump_sq"] = on_interface(two * norm(jump) * velocity_scale);
  scale["velocity_jump_normal_sq"] = on_interface(two * abs(flux_negative - flux_positive) * flux_scale);
  scale["velocity_jump_tangential_sq"] = on_interface(two * norm(jump) * velocity_scale +
                                                      two * abs(flux_negative - flux_positive) * flux_scale);
  for (int k = 0; k < p.dimension; ++k) {
    const auto component = "." + std::to_string(k);
    scale["traction_jump_integral" + component] =
        on_interface(abs(t_negative.component(k)) + abs(t_positive.component(k)));
    scale["viscous_traction_jump_integral" + component] =
        on_interface(abs(tn_negative.component(k)) + abs(tn_positive.component(k)));
  }
  scale["traction_jump_normal_integral"] = on_interface(abs(inner(t_negative, n)) + abs(inner(t_positive, n)));
  scale["traction_jump_sq"] = on_interface(two * norm(t_negative - t_positive) * (norm(t_negative) + norm(t_positive)));
  scale["viscous_traction_jump_sq"] =
      on_interface(two * norm(tn_negative - tn_positive) * (norm(tn_negative) + norm(tn_positive)));
  scale["pressure_jump_integral"] = on_interface(pressure_scale);
  scale["pressure_jump_sq"] = on_interface(two * abs(s.p_negative - s.p_positive) * pressure_scale);
  scale["nitsche_consistency_work"] =
      on_interface((w_negative * norm(t_negative) + w_positive * norm(t_positive)) * velocity_scale);
  scale["nitsche_adjoint_work"] = on_interface(
      (w_negative * norm(tn_negative - pn_negative) + w_positive * norm(tn_positive - pn_positive)) * velocity_scale);
  scale["nitsche_penalty_work"] = on_interface(s.forms.penalty_scale * two * norm(jump) * velocity_scale);
  const auto target_scale = [](const std::array<FE::Real, 3>& target) {
    return FormExpr::constant(std::sqrt(target[0] * target[0] + target[1] * target[1] + target[2] * target[2]));
  };
  if (p.prescribed_pressure_jump.has_value()) {
    const auto error = s.p_negative - s.p_positive - FormExpr::constant(*p.prescribed_pressure_jump);
    scale["prescribed_pressure_jump_error_sq"] = on_interface(
        two * abs(error) * (pressure_scale + FormExpr::constant(std::abs(*p.prescribed_pressure_jump))));
  }
  if (p.prescribed_viscous_traction_jump.has_value()) {
    const auto error = tn_negative - tn_positive - constantVector(*p.prescribed_viscous_traction_jump, p.dimension);
    scale["prescribed_viscous_traction_jump_error_sq"] =
        on_interface(two * norm(error) *
                     (norm(tn_negative) + norm(tn_positive) + target_scale(*p.prescribed_viscous_traction_jump)));
  }
  if (p.prescribed_pressure_jump.has_value() || p.prescribed_viscous_traction_jump.has_value()) {
    auto residual = t_negative - t_positive;
    auto residual_scale = norm(t_negative) + norm(t_positive);
    if (p.prescribed_viscous_traction_jump.has_value()) {
      residual = residual - constantVector(*p.prescribed_viscous_traction_jump, p.dimension);
      residual_scale = residual_scale + target_scale(*p.prescribed_viscous_traction_jump);
    }
    if (p.prescribed_pressure_jump.has_value()) {
      residual = residual + FormExpr::constant(*p.prescribed_pressure_jump) * n;
      residual_scale = residual_scale + FormExpr::constant(std::abs(*p.prescribed_pressure_jump));
    }
    scale["prescribed_stress_jump_residual_sq"] = on_interface(two * norm(residual) * residual_scale);
  }
  return scale;
}

/// The absolute masses of the scale forms of @p e at its state and step @p dt.
Masses scaleMasses(const StageSystem& e, FE::Real dt) {
  const auto forms = scaleForms(e);
  std::vector<FormExpr> list;
  for (const auto& [name, form] : forms) {
    list.push_back(form);
  }
  const auto values = evaluateForms(e, list, dt);
  Masses masses;
  std::size_t i = 0;
  for (const auto& [name, form] : forms) {
    masses.emplace(name, values[i++].absolute_mass);
  }
  return masses;
}

/// (N + 32) eps M: how far two evaluations of the sum @p value may differ, N
/// its points and M the absolute mass of its scale form when @p masses holds
/// one for @p name, else its own.
FE::Real allowed(const FE::systems::FunctionalFormValue& value, const Masses& masses, std::string_view name) {
  const auto scale = masses.find(name);
  const FE::Real mass = scale == masses.end() ? value.absolute_mass : scale->second;
  return (static_cast<FE::Real>(value.point_count) + FE::Real{32.0}) * kEpsilon * mass;
}

/// The sums of the group's point law on the snapshot of @p e at its state
/// (FE::level_set::sampleTwoSidedStage with the evaluators of its fields,
/// FE::level_set::twoSidedStageSums) with the time word @p dt.
FE::RecordValues lawSums(const StageSystem& e, FE::Real dt) {
  const auto& p = e.parameters;
  const auto d = two_fluid_group::declaration(
      two_fluid_group::Coefficients{.dimension = p.dimension,
                                    .negative_density = p.negative_density,
                                    .positive_density = p.positive_density,
                                    .negative_viscosity = p.negative_viscosity,
                                    .positive_viscosity = p.positive_viscosity,
                                    .nitsche_gamma = p.nitsche_gamma,
                                    .surface_tension = p.surface_tension,
                                    .include_transient_penalty = p.include_transient_penalty,
                                    .prescribed_pressure_jump = p.prescribed_pressure_jump,
                                    .prescribed_viscous_traction_jump = p.prescribed_viscous_traction_jump,
                                    .body_force = e.body_force},
      p.interface_marker);
  const auto access = [&](const char* name) {
    return FE::systems::snapshotFieldAccess(e.system(), e.system().findFieldByName(name));
  };
  const auto u_minus = FE::interfaces::makeSnapshotVectorFieldEvaluator(access("u_minus"), e.state, "u-");
  const auto p_minus = FE::interfaces::makeSnapshotScalarFieldEvaluator(access("p_minus"), e.state, "p-");
  const auto u_plus = FE::interfaces::makeSnapshotVectorFieldEvaluator(access("u_plus"), e.state, "u+");
  const auto p_plus = FE::interfaces::makeSnapshotScalarFieldEvaluator(access("p_plus"), e.state, "p+");
  constexpr auto negative = FE::geometry::CutIntegrationSide::Negative;
  constexpr auto positive = FE::geometry::CutIntegrationSide::Positive;
  const std::array<FE::interfaces::SnapshotSlotSample, 4> slots{{{.vector = &u_minus, .side = negative},
                                                                 {.scalar = &p_minus, .side = negative},
                                                                 {.vector = &u_plus, .side = positive},
                                                                 {.scalar = &p_plus, .side = positive}}};
  const FE::Real parent_measure =
      e.s.mesh->getCellType(0) == FE::ElementType::Quad4 ? FE::Real{1.0} : FE::Real{0.5};
  const auto samples = FE::level_set::sampleTwoSidedStage(
      *e.s.snapshot, d, slots, [parent_measure](FE::GlobalIndex) { return parent_measure; },
      two_fluid_group::stepFlags(*d.evaluation_catalogue), dt, ns::twoFluidStageTexts().evaluation);
  return FE::level_set::twoSidedStageSums(d, *samples.group);
}

/// The point law's value of the functional @p name in @p sums: its
/// channel's sum, component k of an array sum for "<channel>.<k>".
FE::Real lawValue(const FE::RecordValues& sums, const std::string& name) {
  const auto dot = name.rfind('.');
  if (dot != std::string::npos && dot + 2u == name.size() &&
      std::isdigit(static_cast<unsigned char>(name.back())) != 0) {
    const auto* array = sums.find(name.substr(0, dot));
    if (array != nullptr && std::holds_alternative<std::vector<FE::Real>>(*array)) {
      return std::get<std::vector<FE::Real>>(*array).at(static_cast<std::size_t>(name.back() - '0'));
    }
  }
  const auto* value = sums.find(name);
  if (value == nullptr) {
    throw std::logic_error("the point law has no sum " + name);
  }
  if (std::holds_alternative<std::uint64_t>(*value)) {
    return static_cast<FE::Real>(std::get<std::uint64_t>(*value));
  }
  return std::get<FE::Real>(*value);
}

/// The residual of the operator @p op of @p e assembled alone at its state
/// and step @p dt, contracted with the state.
FE::Real assembledWork(const StageSystem& e, const char* op, FE::Real dt) {
  auto& system = e.system();
  const auto dofs = system.dofHandler().getNumDofs();
  FE::systems::SystemStateView view;
  view.dt = dt;
  view.effective_dt = dt;
  view.u = std::span<const FE::Real>(e.state);
  view.u_prev = std::span<const FE::Real>(e.state);
  FE::assembly::DenseVectorView residual(dofs);
  residual.zero();
  FE::systems::AssemblyRequest request;
  request.op = op;
  request.want_vector = true;
  const auto result = system.assemble(request, view, nullptr, &residual);
  EXPECT_TRUE(result.success) << result.error_message;
  FE::Real work{0.0};
  for (FE::GlobalIndex i = 0; i < dofs; ++i) {
    work += residual.getVectorEntry(i) * e.state[static_cast<std::size_t>(i)];
  }
  return work;
}

/// The phases' state symbols on the spaces of @p e (fields 0 to 3) with its
/// test functions.
std::pair<Phase, Phase> phaseSymbols(const InterfaceExpressions& e) {
  using namespace FE::forms;
  return {Phase{StateField(0, *e.vector_space, "u_negative"), StateField(1, *e.scalar_space, "p_negative"),
                e.v_negative, e.q_negative},
          Phase{StateField(2, *e.vector_space, "u_positive"), StateField(3, *e.scalar_space, "p_positive"),
                e.v_positive, e.q_positive}};
}

} // namespace stage_functionals

// The functionals of the group are the sums of its evaluation catalogue in
// the catalogue's order, named by their catalogue entries (a vector sum per
// component, a phase's sums once for each phase), the prescribed jumps' sums
// only when their targets are declared; the counts and measures are
// measures, the rest integrals; every form is a measured 0-form of the
// frozen state, one integral each but the surface work, which is the
// interface forms' surface channel with the frozen state in its test slots
// (the zero form without surface tension); the three Nitsche works are one
// integral each of a product with the jump formed at the point; no owner is
// set; in 2D and 3D.  A symbol that is not a state field is refused.
TEST(IncompressibleTwoFluidInterface, StageFunctionalsAreTheEvaluationSumsInCatalogueOrder) {
  using namespace FE::forms;
  using Kind = FE::systems::FunctionalKind;
  for (const int dimension : {2, 3}) {
    const auto e = makeExpressions(dimension);
    const auto [negative, positive] = stage_functionals::phaseSymbols(e);
    const std::array<FE::Real, 3> body_force{{0.5, -2.0, dimension == 3 ? 1.0 : 0.0}};
    for (const bool pressure_target : {false, true}) {
      for (const bool viscous_target : {false, true}) {
        for (const bool surface : {false, true}) {
          SCOPED_TRACE(::testing::Message() << dimension << ' ' << pressure_target << ' ' << viscous_target << ' '
                                            << surface);
          auto parameters = stage_functionals::stageParameters(dimension);
          if (!pressure_target) {
            parameters.prescribed_pressure_jump.reset();
          }
          if (!viscous_target) {
            parameters.prescribed_viscous_traction_jump.reset();
          }
          parameters.surface_tension = surface ? FE::Real{0.5} : FE::Real{0.0};
          const auto functionals =
              ns::Factories::incompressibleTwoFluidStageFunctionals(negative, positive, parameters, body_force);
          std::vector<std::string> names;
          for (const auto& functional : functionals) {
            names.push_back(functional.name);
          }
          EXPECT_EQ(names, stage_functionals::expectedNames(pressure_target, viscous_target));
          EXPECT_EQ(functionals.size(), 69u + (pressure_target ? 1u : 0u) + (viscous_target ? 1u : 0u) +
                                            (pressure_target || viscous_target ? 1u : 0u));
          for (const auto& functional : functionals) {
            SCOPED_TRACE(functional.name);
            const bool measure = functional.name == "interface_quadrature_points" ||
                                 functional.name == "interface_measure" ||
                                 functional.name.ends_with(".quadrature_point_count") ||
                                 functional.name.ends_with(".volume");
            EXPECT_EQ(functional.kind, measure ? Kind::Measure : Kind::Integral);
            EXPECT_TRUE(functional.owner.empty());
            EXPECT_TRUE(FE::systems::isSumOfIntegrals(functional.form));
            EXPECT_EQ(FE::systems::isSingleIntegral(functional.form),
                      !(surface && functional.name == "surface_energy_work"));
            for (const auto type :
                 {FormExprType::StateField, FormExprType::TestFunction, FormExprType::TrialFunction}) {
              EXPECT_FALSE(expressionContains(functional.form, type));
            }
          }
          const auto form = [&](std::string_view name) {
            for (const auto& functional : functionals) {
              if (functional.name == name) {
                return functional.form;
              }
            }
            ADD_FAILURE() << "no functional " << name;
            return FormExpr{};
          };
          const auto s = stage_functionals::frozenState(negative, positive, parameters);
          const int m = parameters.interface_marker;
          if (surface) {
            EXPECT_EQ(FE::systems::formExprTreeHash(form("surface_energy_work")),
                      FE::systems::formExprTreeHash(s.forms.surface_energy));
          } else {
            EXPECT_EQ(form("surface_energy_work").toString(), FormExpr::constant(0.0).dI(m).toString());
          }
          const auto jump = s.u_negative - s.u_positive;
          const auto w_negative = FormExpr::constant(s.forms.weights.negative_traction);
          const auto w_positive = FormExpr::constant(s.forms.weights.positive_traction);
          const auto t_negative = s.forms.negative_viscous_traction + s.forms.negative_pressure_traction;
          const auto t_positive = s.forms.positive_viscous_traction + s.forms.positive_pressure_traction;
          const std::array<std::pair<const char*, FormExpr>, 3> works{{
              {"nitsche_consistency_work", (-inner(w_negative * t_negative + w_positive * t_positive, jump)).dI(m)},
              {"nitsche_adjoint_work",
               (-inner(w_negative * (s.forms.negative_viscous_traction - s.forms.negative_pressure_traction) +
                           w_positive * (s.forms.positive_viscous_traction - s.forms.positive_pressure_traction),
                       jump))
                   .dI(m)},
              {"nitsche_penalty_work", (s.forms.penalty_scale * inner(jump, jump)).dI(m)},
          }};
          for (const auto& [name, expected] : works) {
            SCOPED_TRACE(name);
            EXPECT_EQ(FE::systems::formExprTreeHash(form(name)), FE::systems::formExprTreeHash(expected));
            EXPECT_EQ(form(name).toString(), expected.toString());
          }
        }
      }
    }
  }
  const auto e = makeExpressions(2);
  auto [negative, positive] = stage_functionals::phaseSymbols(e);
  negative.velocity = e.u_negative;
  EXPECT_THROW((void)ns::Factories::incompressibleTwoFluidStageFunctionals(negative, positive,
                                                                           stage_functionals::stageParameters(),
                                                                           {{0.0, 0.0, 0.0}}),
               std::invalid_argument);
}

// On the quadrilateral cut at x = 1/2 and on the triangle cut at y = 1/2,
// with affine phases, both prescribed jumps, surface tension and the
// transient penalty, every functional agrees with the sum of the group's
// point law on the same snapshot and state (FE::level_set::sampleTwoSidedStage):
// a count equals it; a largest value and a sum agree within (N + 32) eps of
// the absolute mass of its scale form (or of its own), N its points.  The
// counts, measures, normal integral, normal fluxes, pressure-jump integral
// and the phases' volumes and first moments have their hand values; the
// normal points from the negative into the positive phase.
TEST(IncompressibleTwoFluidInterface, StageFunctionalsAgreeWithThePointLawOnTheQuadrilateralAndTheTriangle) {
  for (const bool quad : {true, false}) {
    SCOPED_TRACE(quad ? "Quad4" : "Triangle3");
    auto e = stage_functionals::stageSystem(quad, stage_functionals::stageParameters());
    stage_functionals::setAffinePhases(e);
    constexpr FE::Real dt = 0.25;
    const auto functionals = e.functionals();
    ASSERT_EQ(functionals.size(), 72u);
    const auto values = stage_functionals::evaluate(e, functionals, dt);
    const auto sums = stage_functionals::lawSums(e, dt);
    const auto masses = stage_functionals::scaleMasses(e, dt);
    FE::Real largest_ratio{0.0};
    for (const auto& functional : functionals) {
      SCOPED_TRACE(functional.name);
      const auto& value = values.at(functional.name);
      const auto law = stage_functionals::lawValue(sums, functional.name);
      if (stage_functionals::countRead(functional.name)) {
        EXPECT_EQ(static_cast<FE::Real>(value.point_count), law);
      } else if (stage_functionals::maximumRead(functional.name)) {
        ASSERT_TRUE(value.maximum.has_value());
        EXPECT_LE(std::abs(*value.maximum - law), FE::Real{32.0} * stage_functionals::kEpsilon * std::abs(law))
            << *value.maximum << " against " << law;
      } else {
        const FE::Real allowed = stage_functionals::allowed(value, masses, functional.name);
        EXPECT_LE(std::abs(value.value - law), allowed) << value.value << " against " << law;
        if (allowed > 0.0) {
          largest_ratio = std::max(largest_ratio, std::abs(value.value - law) / allowed);
        }
      }
    }
    RecordProperty(quad ? "largest_ratio_to_bound_quad4" : "largest_ratio_to_bound_triangle3",
                   ::testing::PrintToString(largest_ratio));

    // The hand values: the quadrilateral's interface x = 1/2 of length 1 with normal +x, its phases the halves
    // x < 1/2 and x > 1/2 with one point each at their centroids; the triangle's interface y = 1/2 for x in
    // [0, 1/2] with normal +y, its phases the trapezoid below (3/8) and the triangle above (1/8).
    const FE::Real length = quad ? 1.0 : 0.5;
    const std::size_t normal = quad ? 0u : 1u;
    const auto on_interface = [&](const std::function<stage_functionals::PlaneVector(FE::Real, FE::Real)>& f,
                                   std::size_t k) {
      // An affine f integrated over the interface: its value at the midpoint times the length.
      return length * (quad ? f(0.5, 0.5) : f(0.25, 0.5))[k];
    };
    const auto near = [](FE::Real value, FE::Real expected) {
      EXPECT_NEAR(value, expected, FE::Real{16.0} * stage_functionals::kEpsilon * std::max(FE::Real{1.0},
                                                                                          std::abs(expected)));
    };
    if (quad) {
      EXPECT_EQ(values.at("interface_quadrature_points").point_count, 2u);
      EXPECT_EQ(values.at("negative.quadrature_point_count").point_count, 1u);
      EXPECT_EQ(values.at("positive.quadrature_point_count").point_count, 1u);
    }
    near(values.at("interface_measure").value, length);
    for (std::size_t k = 0; k < 3u; ++k) {
      near(values.at("interface_normal_integral." + std::to_string(k)).value, k == normal ? length : 0.0);
    }
    near(values.at("negative_normal_flux").value, on_interface(stage_functionals::negativeVelocity, normal));
    near(values.at("positive_normal_flux").value, on_interface(stage_functionals::positiveVelocity, normal));
    near(values.at("pressure_jump_integral").value,
         on_interface(stage_functionals::negativePressure, 0u) - on_interface(stage_functionals::positivePressure, 0u));
    near(values.at("negative.volume").value, quad ? 0.5 : 0.375);
    near(values.at("positive.volume").value, quad ? 0.5 : 0.125);
    if (quad) {
      near(values.at("negative.velocity_integral.0").value, 0.5 * stage_functionals::negativeVelocity(0.25, 0.5)[0]);
      near(values.at("negative.velocity_integral.1").value, 0.5 * stage_functionals::negativeVelocity(0.25, 0.5)[1]);
      near(values.at("positive.pressure_integral").value, 0.5 * stage_functionals::positivePressure(0.75, 0.5)[0]);
    }
    // The orientation: the normal integral and both fluxes have the law's signs, and are not zero.
    for (const char* name : {"negative_normal_flux", "positive_normal_flux"}) {
      SCOPED_TRACE(name);
      EXPECT_NE(values.at(name).value, 0.0);
      EXPECT_EQ(std::signbit(values.at(name).value), std::signbit(stage_functionals::lawValue(sums, name)));
    }
    const auto normal_name = "interface_normal_integral." + std::to_string(normal);
    EXPECT_GT(values.at(normal_name).value, 0.0);
    EXPECT_GT(stage_functionals::lawValue(sums, normal_name), 0.0);
  }
}

// The four works against the operator's channels: the interface forms with
// the state in their test slots, evaluated, and each channel's residual
// assembled alone at the state and contracted with it.  On both cells, with
// a pressure and a normal velocity jump (so the adjoint's pressure term
// counts), each work agrees with both within (N + 32) eps of the channel's
// absolute mass, N its points; the surface work is the channel, bit for bit.
TEST(IncompressibleTwoFluidInterface, StageWorksEqualTheOperatorChannelsAtTheState) {
  for (const bool quad : {true, false}) {
    SCOPED_TRACE(quad ? "Quad4" : "Triangle3");
    auto e = stage_functionals::stageSystem(quad, stage_functionals::stageParameters(), /*channels=*/true);
    stage_functionals::setAffinePhases(e);
    constexpr FE::Real dt = 0.25;
    const auto values = stage_functionals::evaluate(e, e.functionals(), dt);
    const auto s = e.frozen();
    const std::array<std::tuple<const char*, const char*, FE::forms::FormExpr>, 4> works{{
        {"surface_energy_work", "surface", s.forms.surface_energy},
        {"nitsche_consistency_work", "consistency", s.forms.consistency},
        {"nitsche_adjoint_work", "adjoint", s.forms.adjoint},
        {"nitsche_penalty_work", "penalty", s.forms.penalty},
    }};
    std::vector<FE::forms::FormExpr> channel_forms;
    for (const auto& [name, op, channel] : works) {
      channel_forms.push_back(channel);
    }
    const auto channels = stage_functionals::evaluateForms(e, channel_forms, dt);
    for (std::size_t i = 0; i < works.size(); ++i) {
      const auto& [name, op, channel] = works[i];
      SCOPED_TRACE(name);
      const auto& work = values.at(name);
      const auto& value = channels[i];
      const FE::Real assembled = stage_functionals::assembledWork(e, op, dt);
      const FE::Real allowed = (static_cast<FE::Real>(value.point_count) + FE::Real{32.0}) *
                               stage_functionals::kEpsilon * value.absolute_mass;
      EXPECT_GT(std::abs(work.value), FE::Real{1.0e-3} * value.absolute_mass);
      EXPECT_LE(std::abs(work.value - value.value), allowed) << work.value << " against " << value.value;
      EXPECT_LE(std::abs(work.value - assembled), allowed) << work.value << " against " << assembled;
      RecordProperty(std::string(quad ? "quad4." : "triangle3.") + name,
                     ::testing::PrintToString(std::array<FE::Real, 3>{
                         {work.value, std::abs(work.value - value.value) / allowed,
                          std::abs(work.value - assembled) / allowed}}));
    }
    EXPECT_EQ(FE::timestepping::test::bits(values.at("surface_energy_work").value),
              FE::timestepping::test::bits(channels[0].value));
    EXPECT_GT(std::abs(values.at("nitsche_adjoint_work").value - values.at("nitsche_consistency_work").value),
              FE::Real{1.0e-3} * channels[2].absolute_mass);
  }
}

// Nearly equal phases (one space for both, equal viscosities, one pressure,
// zero prescribed jumps): with identical phases every jump sum and the three
// Nitsche works are exactly +0; with the velocity jump at 1e-8 and 1e-12 of
// the velocity, each jump sum and work is within (N + 32) eps of its scale
// form's mass of its hand value, the velocity jump sums and the penalty work
// are positive and the projection identity |[u]|^2 = ([u].n)^2 + tangential
// holds within 512 eps; at 1e-12 the interface forms' four-term penalty
// channel at the state agrees with the penalty work within (N + 32) eps of
// its own mass, whatever its sign.
TEST(IncompressibleTwoFluidInterface, StageJumpSumsOfNearlyEqualPhasesStayWithinTheScaleOfTheirTraces) {
  using stage_functionals::kEpsilon;
  constexpr FE::Real dt = 0.25;
  const std::array<FE::Real, 2> direction{{0.6, 0.8}};
  constexpr FE::Real speed = 4.0;
  for (const bool quad : {true, false}) {
    SCOPED_TRACE(quad ? "Quad4" : "Triangle3");
    auto parameters = stage_functionals::stageParameters();
    parameters.positive_viscosity = parameters.negative_viscosity;
    parameters.prescribed_pressure_jump = FE::Real{0.0};
    parameters.prescribed_viscous_traction_jump = std::array<FE::Real, 3>{{0.0, 0.0, 0.0}};
    for (const FE::Real relative : {0.0, 1.0e-8, 1.0e-12}) {
      SCOPED_TRACE(relative);
      auto e = stage_functionals::stageSystem(quad, parameters);
      const FE::Real delta = relative * speed;
      stage_functionals::setField(e, "u_plus", stage_functionals::negativeVelocity);
      stage_functionals::setField(e, "u_minus", [&](FE::Real x, FE::Real y) {
        auto value = stage_functionals::negativeVelocity(x, y);
        value[0] += delta * direction[0];
        value[1] += delta * direction[1];
        return value;
      });
      stage_functionals::setField(e, "p_minus", stage_functionals::negativePressure);
      stage_functionals::setField(e, "p_plus", stage_functionals::negativePressure);
      const auto values = stage_functionals::evaluate(e, e.functionals(), dt);
      const auto masses = stage_functionals::scaleMasses(e, dt);

      // The hand values: [u] = delta e with |e| = 1; the tractions of both phases equal; the works from the one
      // traction t = mu (G + G^T) n - p n, G the velocity gradient, p affine along the interface.
      const FE::Real length = quad ? 1.0 : 0.5;
      const std::array<FE::Real, 2> n = quad ? std::array<FE::Real, 2>{{1.0, 0.0}} : std::array<FE::Real, 2>{{0.0, 1.0}};
      const FE::Real pressure = stage_functionals::negativePressure(quad ? 0.5 : 0.25, 0.5)[0];
      const std::array<std::array<FE::Real, 2>, 2> gradient{{{{2.0, 0.5}}, {{-1.0, 0.5}}}};
      const FE::Real mu = parameters.negative_viscosity;
      FE::Real viscous_along_jump{0.0};
      for (std::size_t r = 0; r < 2u; ++r) {
        for (std::size_t c = 0; c < 2u; ++c) {
          viscous_along_jump += direction[r] * mu * (gradient[r][c] + gradient[c][r]) * n[c];
        }
      }
      const FE::Real normal_part = direction[0] * n[0] + direction[1] * n[1];
      const auto weights = ns::Factories::incompressibleTwoFluidInterfaceWeights(e.parameters);
      const FE::Real normal_length = FE::Real{2.0} * (quad ? 1.0 : 0.5) / length;
      const FE::Real penalty_scale =
          parameters.nitsche_gamma * (weights.harmonic_viscosity / normal_length +
                                      weights.harmonic_density * normal_length / dt);
      std::map<std::string, FE::Real, std::less<>> hand{
          {"velocity_jump_sq", delta * delta * length},
          {"velocity_jump_normal_sq", delta * delta * normal_part * normal_part * length},
          {"velocity_jump_tangential_sq", delta * delta * (FE::Real{1.0} - normal_part * normal_part) * length},
          {"traction_jump_normal_integral", 0.0},
          {"traction_jump_sq", 0.0},
          {"viscous_traction_jump_sq", 0.0},
          {"pressure_jump_integral", 0.0},
          {"pressure_jump_sq", 0.0},
          {"prescribed_pressure_jump_error_sq", 0.0},
          {"prescribed_viscous_traction_jump_error_sq", 0.0},
          {"prescribed_stress_jump_residual_sq", 0.0},
          {"nitsche_consistency_work", -delta * (viscous_along_jump * length - normal_part * pressure * length)},
          {"nitsche_adjoint_work", -delta * (viscous_along_jump * length + normal_part * pressure * length)},
          {"nitsche_penalty_work", penalty_scale * delta * delta * length},
      };
      for (std::size_t k = 0; k < 3u; ++k) {
        hand["traction_jump_integral." + std::to_string(k)] = 0.0;
        hand["viscous_traction_jump_integral." + std::to_string(k)] = 0.0;
      }
      for (const auto& [name, expected] : hand) {
        SCOPED_TRACE(name);
        const auto& value = values.at(name);
        if (relative == 0.0) {
          EXPECT_EQ(value.value, 0.0);
          EXPECT_FALSE(std::signbit(value.value));
        } else {
          EXPECT_LE(std::abs(value.value - expected), stage_functionals::allowed(value, masses, name))
              << value.value << " against " << expected;
        }
      }
      if (relative == 0.0) {
        continue;
      }
      const FE::Real v = values.at("velocity_jump_sq").value;
      const FE::Real normal_sq = values.at("velocity_jump_normal_sq").value;
      const FE::Real tangential = values.at("velocity_jump_tangential_sq").value;
      EXPECT_GT(v, 0.0);
      EXPECT_GT(normal_sq, 0.0);
      EXPECT_GT(tangential, 0.0);
      EXPECT_GT(values.at("nitsche_penalty_work").value, 0.0);
      EXPECT_LE(std::abs(v - normal_sq - tangential),
                FE::Real{512.0} * kEpsilon *
                    std::max({FE::Real{1.0}, std::abs(v), std::abs(normal_sq), std::abs(tangential)}));
      if (relative == 1.0e-12) {
        const auto channel = stage_functionals::evaluateForms(e, {e.frozen().forms.penalty}, dt).front();
        EXPECT_LE(std::abs(values.at("nitsche_penalty_work").value - channel.value),
                  (static_cast<FE::Real>(channel.point_count) + FE::Real{32.0}) * kEpsilon * channel.absolute_mass)
            << values.at("nitsche_penalty_work").value << " against " << channel.value;
      }
    }
  }
}

// Side reversal: the triangle cut by the negated level set holds the other
// phase on each side, with the opposite normal; with the phases' fields and
// coefficients exchanged every sum maps to its mirror: the phases' sums
// exchange, the normal integral, the fluxes, the tractions (exchanged), the
// normal traction jump and the pressure jump change sign, every other sum
// keeps it; each within (N + 32) eps of the larger absolute mass, the counts
// exactly.
TEST(IncompressibleTwoFluidInterface, StageFunctionalsMapToTheirMirrorsUnderSideReversal) {
  auto parameters = stage_functionals::stageParameters();
  parameters.prescribed_pressure_jump.reset();
  parameters.prescribed_viscous_traction_jump.reset();
  auto reversed_parameters = parameters;
  std::swap(reversed_parameters.negative_density, reversed_parameters.positive_density);
  std::swap(reversed_parameters.negative_viscosity, reversed_parameters.positive_viscosity);
  auto a = stage_functionals::stageSystem(false, parameters);
  auto b = stage_functionals::stageSystem(false, reversed_parameters, false, {{0.5, 0.5, -0.5}});
  stage_functionals::setAffinePhases(a);
  stage_functionals::setField(b, "u_minus", stage_functionals::positiveVelocity);
  stage_functionals::setField(b, "u_plus", stage_functionals::negativeVelocity);
  stage_functionals::setField(b, "p_minus", stage_functionals::positivePressure);
  stage_functionals::setField(b, "p_plus", stage_functionals::negativePressure);
  constexpr FE::Real dt = 0.25;
  const auto functionals = a.functionals();
  const auto values_a = stage_functionals::evaluate(a, functionals, dt);
  const auto values_b = stage_functionals::evaluate(b, b.functionals(), dt);
  const auto swapped = [](std::string name, std::string_view from, std::string_view to) {
    if (name.starts_with(from)) {
      name.replace(0, from.size(), to);
    }
    return name;
  };
  std::size_t exact = 0;
  for (const auto& functional : functionals) {
    const auto& name = functional.name;
    std::string mirror = name;
    FE::Real sign = 1.0;
    if (name.starts_with("negative.") || name.starts_with("positive.")) {
      mirror = name.starts_with("negative.") ? swapped(name, "negative.", "positive.")
                                             : swapped(name, "positive.", "negative.");
    } else if (name.starts_with("negative_") || name.starts_with("positive_")) {
      mirror = name.starts_with("negative_") ? swapped(name, "negative_", "positive_")
                                             : swapped(name, "positive_", "negative_");
      sign = -1.0;
    } else if (name.starts_with("interface_normal_integral") || name == "traction_jump_normal_integral" ||
               name == "pressure_jump_integral") {
      sign = -1.0;
    }
    SCOPED_TRACE(name + " -> " + mirror);
    const auto& value = values_a.at(name);
    const auto& reversed = values_b.at(mirror);
    EXPECT_EQ(value.point_count, reversed.point_count);
    if (stage_functionals::maximumRead(name)) {
      ASSERT_TRUE(value.maximum.has_value() && reversed.maximum.has_value());
      EXPECT_LE(std::abs(*value.maximum - *reversed.maximum),
                FE::Real{32.0} * stage_functionals::kEpsilon * std::abs(*value.maximum));
      continue;
    }
    EXPECT_LE(std::abs(sign * value.value - reversed.value),
              (static_cast<FE::Real>(value.point_count) + FE::Real{32.0}) * stage_functionals::kEpsilon *
                  std::max(value.absolute_mass, reversed.absolute_mass))
        << value.value << " against " << reversed.value;
    exact += sign * value.value == reversed.value ? 1u : 0u;
  }
  RecordProperty("exact_mirrors", static_cast<int>(exact));
}

// The penalty work follows the step it is evaluated at: on the quadrilateral,
// with a velocity jump and the transient penalty, at steps a few units in the
// last place apart and at twice the step it is positive and changes by at
// most its transient part's relative change of the step, W |dt' - dt| / dt,
// beyond (N + 32) eps of its scale form's mass.
TEST(IncompressibleTwoFluidInterface, StagePenaltyWorkFollowsItsStepWithinTheStepTerm) {
  auto e = stage_functionals::stageSystem(true, stage_functionals::stageParameters());
  stage_functionals::setAffinePhases(e);
  const auto functionals = e.functionals();
  const auto work_at = [&](FE::Real dt) { return stage_functionals::evaluate(e, functionals, dt).at("nitsche_penalty_work"); };
  constexpr FE::Real dt = 0.1;
  const auto masses = stage_functionals::scaleMasses(e, dt);
  const auto old_work = work_at(dt);
  EXPECT_GT(old_work.value, 0.0);
  FE::Real nearby = dt;
  for (int i = 0; i < 6; ++i) {
    nearby = std::nextafter(nearby, FE::Real{1.0});
  }
  for (const FE::Real step : {nearby, FE::Real{2.0} * dt}) {
    SCOPED_TRACE(step);
    const auto new_work = work_at(step);
    EXPECT_GT(new_work.value, 0.0);
    EXPECT_LE(new_work.value, old_work.value);
    EXPECT_LE(std::abs(new_work.value - old_work.value),
              new_work.value * std::abs(step - dt) / dt +
                  stage_functionals::allowed(new_work, masses, "nitsche_penalty_work"));
  }
}

// The group of the module sampled on one snapshot with point evaluators of
// each phase's velocity and pressure (FE::level_set::sampleTwoSidedStage)
// and finalised (finalizeTwoSidedStage): the raw interface and phase
// measures of the record.
TEST(IncompressibleTwoFluidDiagnostics,
     EvaluatesRawInterfaceAndPhaseMeasuresOnOneSnapshot) {
  using namespace two_fluid_group;
  RevisionTrackedTriangleMeshAccess mesh;
  const auto snapshot = makeTwoFluidDiagnosticSnapshot(mesh, 71);

  FE::interfaces::SnapshotVectorEvaluator u_negative;
  u_negative.value =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{1.0, 2.0, 0.0}};
      };
  u_negative.physical_gradient =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return FE::interfaces::
            SnapshotVectorGradient{{
                {{1.0, 2.0, 0.0}},
                {{3.0, 4.0, 0.0}},
                {{0.0, 0.0, 0.0}},
            }};
      };
  FE::interfaces::LevelSetGeometryScalarEvaluator p_negative;
  p_negative.value =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return FE::Real{5.0};
      };
  p_negative.reference_gradient =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{2.0, -1.0, 0.0}};
      };

  FE::interfaces::SnapshotVectorEvaluator u_positive;
  u_positive.value =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{0.0, 1.0, 0.0}};
      };
  u_positive.physical_gradient =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return FE::interfaces::
            SnapshotVectorGradient{{
                {{-1.0, 1.0, 0.0}},
                {{2.0, 0.0, 0.0}},
                {{0.0, 0.0, 0.0}},
            }};
      };
  FE::interfaces::LevelSetGeometryScalarEvaluator p_positive;
  p_positive.value =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return FE::Real{2.0};
      };
  p_positive.reference_gradient =
      [](FE::GlobalIndex,
         const std::array<FE::Real, 3>&,
         const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{3.0, -1.0, 0.0}};
      };

  const Coefficients parameters{
      .dimension = 2,
      .negative_density = FE::Real{4.0},
      .positive_density = FE::Real{2.0},
      .negative_viscosity = FE::Real{2.0},
      .positive_viscosity = FE::Real{1.0},
      .nitsche_gamma = FE::Real{6.0},
      .surface_tension = FE::Real{0.5},
      .include_transient_penalty = true,
      .prescribed_pressure_jump = FE::Real{3.0},
      .body_force = {{FE::Real{0.5}, FE::Real{-0.25}, FE::Real{0.0}}},
  };
  // The record of the group with the coefficients @p with, sampled with
  // @p negative_pressure as the negative phase's pressure; the parent cell's
  // measure is 1/2.
  const auto evaluate = [&](const Coefficients& with,
                            const FE::interfaces::LevelSetGeometryScalarEvaluator& negative_pressure) {
    const auto d = declaration(with, 71);
    const std::array<FE::interfaces::SnapshotSlotSample, 4> slots{{
        {.vector = &u_negative, .side = FE::geometry::CutIntegrationSide::Negative},
        {.scalar = &negative_pressure, .side = FE::geometry::CutIntegrationSide::Negative},
        {.vector = &u_positive, .side = FE::geometry::CutIntegrationSide::Positive},
        {.scalar = &p_positive, .side = FE::geometry::CutIntegrationSide::Positive},
    }};
    const auto samples = FE::level_set::sampleTwoSidedStage(
        *snapshot, d, slots, [](FE::GlobalIndex) { return FE::Real{0.5}; }, stepFlags(*d.evaluation_catalogue),
        FE::Real{0.25}, ns::twoFluidStageTexts().evaluation);
    return valuesOf(finalize(d, FE::level_set::twoSidedStageSums(d, *samples.group), snapshot->revision(),
                             FE::Real{0.25}));
  };
  const auto state = evaluate(parameters, p_negative);
  constexpr FE::Real tolerance = FE::Real{1.0e-13};

  EXPECT_EQ(count(state, "snapshot_revision"),
            snapshot->revision().snapshot_revision_key);
  ASSERT_TRUE(present(state, "transient_penalty_effective_dt"));
  EXPECT_NEAR(real(state, "transient_penalty_effective_dt"),
              FE::Real{0.25},
              tolerance);
  EXPECT_EQ(count(state, "interface_quadrature_points"), 1u);
  EXPECT_NEAR(real(state, "interface_measure"), FE::Real{0.5}, tolerance);
  EXPECT_NEAR(real(state, "velocity_jump_sq"), FE::Real{1.0}, tolerance);
  EXPECT_NEAR(real(state, "velocity_jump_normal_sq"), FE::Real{0.5}, tolerance);
  EXPECT_NEAR(real(state, "velocity_jump_tangential_sq"),
              FE::Real{0.5},
              tolerance);
  EXPECT_NEAR(real(state, "negative_normal_flux"), FE::Real{0.5}, tolerance);
  EXPECT_NEAR(real(state, "positive_normal_flux"), FE::Real{0.0}, tolerance);
  EXPECT_NEAR(real(state, "normal_flux_jump"), FE::Real{0.5}, tolerance);
  EXPECT_NEAR(real(state, "negative_mass_flux"), FE::Real{2.0}, tolerance);
  EXPECT_NEAR(real(state, "positive_mass_flux"), FE::Real{0.0}, tolerance);
  EXPECT_NEAR(reals(state, "negative_traction_integral")[0],
              FE::Real{-0.5},
              tolerance);
  EXPECT_NEAR(reals(state, "negative_traction_integral")[1],
              FE::Real{5.0},
              tolerance);
  EXPECT_NEAR(reals(state, "positive_traction_integral")[0],
              FE::Real{-2.0},
              tolerance);
  EXPECT_NEAR(reals(state, "positive_traction_integral")[1],
              FE::Real{1.5},
              tolerance);
  EXPECT_NEAR(reals(state, "traction_jump_integral")[0],
              FE::Real{1.5},
              tolerance);
  EXPECT_NEAR(reals(state, "traction_jump_integral")[1],
              FE::Real{3.5},
              tolerance);
  EXPECT_NEAR(real(state, "traction_jump_sq"), FE::Real{29.0}, tolerance);
  EXPECT_NEAR(real(state, "traction_jump_normal_integral"),
              FE::Real{1.5},
              tolerance);
  EXPECT_NEAR(real(state, "pressure_jump_integral"), FE::Real{1.5}, tolerance);
  EXPECT_NEAR(real(state, "mean_pressure_jump"), FE::Real{3.0}, tolerance);
  EXPECT_NEAR(real(state, "pressure_jump_sq"), FE::Real{4.5}, tolerance);
  ASSERT_TRUE(present(state, "prescribed_pressure_jump_error_sq"));
  EXPECT_NEAR(real(state, "prescribed_pressure_jump_error_sq"),
              FE::Real{0.0},
              tolerance);
  ASSERT_TRUE(present(state, "prescribed_stress_jump_residual_sq"));
  EXPECT_NEAR(real(state, "prescribed_stress_jump_residual_sq"),
              FE::Real{42.5},
              tolerance);
  EXPECT_NEAR(real(state, "surface_energy_work"),
              FE::Real{2.0} / FE::Real{3.0},
              tolerance);
  EXPECT_NEAR(real(state, "nitsche_consistency_work"),
              FE::Real{-7.0} / FE::Real{6.0},
              tolerance);
  // The adjoint reverses the pressure part {p}_w [u].n = 3 * 1 * 0.5.
  EXPECT_NEAR(real(state, "nitsche_adjoint_work"),
              FE::Real{-25.0} / FE::Real{6.0},
              tolerance);
  EXPECT_NEAR(real(state, "nitsche_penalty_work"), FE::Real{132.0}, tolerance);

  EXPECT_EQ(count(state, "negative.quadrature_point_count"), 1u);
  EXPECT_NEAR(real(state, "negative.volume"), FE::Real{0.375}, tolerance);
  EXPECT_NEAR(real(state, "negative.mass"), FE::Real{1.5}, tolerance);
  EXPECT_NEAR(reals(state, "negative.momentum")[0], FE::Real{1.5}, tolerance);
  EXPECT_NEAR(reals(state, "negative.momentum")[1], FE::Real{3.0}, tolerance);
  EXPECT_EQ(reals(state, "negative.mean_velocity"),
            (std::vector<FE::Real>{1.0, 2.0, 0.0}));
  EXPECT_NEAR(real(state, "negative.maximum_quadrature_speed"),
              std::sqrt(FE::Real{5.0}),
              tolerance);
  EXPECT_NEAR(real(state, "negative.kinetic_energy"),
              FE::Real{3.75},
              tolerance);
  EXPECT_NEAR(real(state, "negative.pressure_integral"),
              FE::Real{1.875},
              tolerance);
  EXPECT_NEAR(real(state, "negative.mean_pressure"),
              FE::Real{5.0},
              tolerance);
  EXPECT_NEAR(real(state, "negative.pressure_squared_integral"),
              FE::Real{9.375},
              tolerance);
  EXPECT_EQ(reals(state, "negative.pressure_gradient_integral"),
            (std::vector<FE::Real>{0.75, -0.375, 0.0}));
  EXPECT_EQ(reals(state, "negative.body_force_density_integral"),
            (std::vector<FE::Real>{0.75, -0.375, 0.0}));
  EXPECT_EQ(reals(state, "negative.hydrostatic_residual_integral"),
            (std::vector<FE::Real>{0.0, 0.0, 0.0}));
  EXPECT_NEAR(real(state, "negative.hydrostatic_residual_squared"),
              FE::Real{0.0},
              tolerance);
  EXPECT_EQ(count(state, "positive.quadrature_point_count"), 1u);
  EXPECT_NEAR(real(state, "positive.volume"), FE::Real{0.125}, tolerance);
  EXPECT_NEAR(real(state, "positive.mass"), FE::Real{0.25}, tolerance);
  EXPECT_NEAR(reals(state, "positive.momentum")[0], FE::Real{0.0}, tolerance);
  EXPECT_NEAR(reals(state, "positive.momentum")[1], FE::Real{0.25}, tolerance);
  EXPECT_EQ(reals(state, "positive.mean_velocity"),
            (std::vector<FE::Real>{0.0, 1.0, 0.0}));
  EXPECT_NEAR(real(state, "positive.maximum_quadrature_speed"),
              FE::Real{1.0},
              tolerance);
  EXPECT_NEAR(real(state, "positive.kinetic_energy"),
              FE::Real{0.125},
              tolerance);
  EXPECT_NEAR(real(state, "positive.pressure_integral"),
              FE::Real{0.25},
              tolerance);
  EXPECT_NEAR(real(state, "positive.mean_pressure"),
              FE::Real{2.0},
              tolerance);
  EXPECT_NEAR(real(state, "positive.pressure_squared_integral"),
              FE::Real{0.5},
              tolerance);
  EXPECT_EQ(reals(state, "positive.pressure_gradient_integral"),
            (std::vector<FE::Real>{0.375, -0.125, 0.0}));
  EXPECT_EQ(reals(state, "positive.body_force_density_integral"),
            (std::vector<FE::Real>{0.125, -0.0625, 0.0}));
  EXPECT_EQ(reals(state, "positive.hydrostatic_residual_integral"),
            (std::vector<FE::Real>{0.25, -0.0625, 0.0}));
  EXPECT_NEAR(real(state, "positive.hydrostatic_residual_squared"),
              FE::Real{0.53125},
              tolerance);

  auto composed_parameters = parameters;
  composed_parameters.prescribed_viscous_traction_jump =
      std::array<FE::Real, 3>{{
          FE::Real{6.0}, FE::Real{7.0}, FE::Real{0.0}}};
  const auto composed_state = evaluate(composed_parameters, p_negative);
  EXPECT_EQ(reals(composed_state, "interface_normal_integral"),
            (std::vector<FE::Real>{0.5, 0.0, 0.0}));
  EXPECT_EQ(reals(composed_state, "viscous_traction_jump_integral"),
            (std::vector<FE::Real>{3.0, 3.5, 0.0}));
  EXPECT_NEAR(real(composed_state, "viscous_traction_jump_sq"),
              FE::Real{42.5},
              tolerance);
  ASSERT_TRUE(present(composed_state, "prescribed_viscous_traction_jump_error_sq"));
  EXPECT_NEAR(
      real(composed_state, "prescribed_viscous_traction_jump_error_sq"),
      FE::Real{0.0},
      tolerance);
  ASSERT_TRUE(present(composed_state, "prescribed_stress_jump_residual_sq"));
  EXPECT_NEAR(real(composed_state, "prescribed_stress_jump_residual_sq"),
              FE::Real{0.0},
              tolerance);

  auto missing_pressure_gradient = p_negative;
  missing_pressure_gradient.reference_gradient = {};
  EXPECT_THROW((void)evaluate(parameters, missing_pressure_gradient), std::invalid_argument);

  // A non-finite body force gives a non-finite hydrostatic residual, which
  // the phase-volume point refuses.
  auto nonfinite_body_force = parameters;
  nonfinite_body_force.body_force[0] =
      std::numeric_limits<FE::Real>::quiet_NaN();
  EXPECT_THROW((void)evaluate(nonfinite_body_force, p_negative), std::invalid_argument);

  // The install admits the coefficients (their specs, at the spatial
  // dimension): a non-finite body force and one out of the plane are refused.
  const auto inadmissible = [&](const Coefficients& with) {
    const auto d = declaration(with, 71);
    return FE::systems::firstInadmissibleCoefficient(d.catalogue->coefficient_specs,
                                                    d.catalogue->coefficient_conditions, d.switches,
                                                    d.coefficients, 2);
  };
  EXPECT_FALSE(inadmissible(parameters).has_value());
  EXPECT_EQ(inadmissible(nonfinite_body_force), std::optional<std::size_t>(Coefficient::body_force));
  auto out_of_plane_body_force = parameters;
  out_of_plane_body_force.body_force[2] = FE::Real{1.0};
  EXPECT_EQ(inadmissible(out_of_plane_body_force), std::optional<std::size_t>(Coefficient::body_force));
}

TEST(IncompressibleTwoFluidDiagnostics,
     SeparatesViscousTargetErrorFromComposedStressTargetResidual) {
  using namespace two_fluid_group;
  const auto d = declaration(Coefficients{
      .dimension = 2,
      .negative_density = FE::Real{4.0},
      .positive_density = FE::Real{2.0},
      .negative_viscosity = FE::Real{2.0},
      .positive_viscosity = FE::Real{1.0},
      .nitsche_gamma = FE::Real{6.0},
      .surface_tension = FE::Real{0.0},
      .include_transient_penalty = false,
      .prescribed_pressure_jump = FE::Real{3.0},
      .prescribed_viscous_traction_jump =
          std::array<FE::Real, 3>{{
              FE::Real{6.0}, FE::Real{7.0}, FE::Real{0.0}}},
  });
  auto sums = zeroSums(d);
  sums.set("interface_quadrature_points", std::uint64_t{1});
  sums.set("interface_measure", FE::Real{0.5});
  sums.set("interface_normal_integral", std::vector<FE::Real>{0.5, 0.0, 0.0});
  sums.set("negative_traction_integral", std::vector<FE::Real>{-0.5, 5.0, 0.0});
  sums.set("positive_traction_integral", std::vector<FE::Real>{-2.0, 1.5, 0.0});
  sums.set("traction_jump_integral", std::vector<FE::Real>{1.5, 3.5, 0.0});
  sums.set("traction_jump_normal_integral", FE::Real{1.5});
  sums.set("traction_jump_sq", FE::Real{29.0});
  sums.set("negative_viscous_traction_integral", std::vector<FE::Real>{2.0, 5.0, 0.0});
  sums.set("positive_viscous_traction_integral", std::vector<FE::Real>{-1.0, 1.5, 0.0});
  sums.set("viscous_traction_jump_integral", std::vector<FE::Real>{3.0, 3.5, 0.0});
  sums.set("viscous_traction_jump_sq", FE::Real{42.5});
  sums.set("pressure_jump_integral", FE::Real{1.5});
  sums.set("pressure_jump_sq", FE::Real{4.5});
  sums.set("prescribed_pressure_jump_error_sq", FE::Real{0.0});
  sums.set("prescribed_viscous_traction_jump_error_sq", FE::Real{0.0});
  sums.set("prescribed_stress_jump_residual_sq", FE::Real{0.0});
  sums.set("negative.quadrature_point_count", std::uint64_t{1});
  sums.set("negative.volume", FE::Real{0.25});
  sums.set("positive.quadrature_point_count", std::uint64_t{1});
  sums.set("positive.volume", FE::Real{0.25});

  const auto state = valuesOf(finalize(d, sums, geometryRevision(d), FE::Real{0.1}));
  EXPECT_EQ(reals(state, "negative_viscous_traction_integral"),
            (std::vector<FE::Real>{2.0, 5.0, 0.0}));
  EXPECT_EQ(reals(state, "positive_viscous_traction_integral"),
            (std::vector<FE::Real>{-1.0, 1.5, 0.0}));
  EXPECT_EQ(reals(state, "viscous_traction_jump_integral"),
            (std::vector<FE::Real>{3.0, 3.5, 0.0}));
  EXPECT_DOUBLE_EQ(real(state, "viscous_traction_jump_sq"), FE::Real{42.5});
  ASSERT_TRUE(present(state, "prescribed_viscous_traction_jump_error_sq"));
  EXPECT_DOUBLE_EQ(real(state, "prescribed_viscous_traction_jump_error_sq"), FE::Real{0.0});
  ASSERT_TRUE(present(state, "prescribed_stress_jump_residual_sq"));
  EXPECT_DOUBLE_EQ(real(state, "prescribed_stress_jump_residual_sq"), FE::Real{0.0});
}

// The finalize checks each jump integral, per component, as the difference
// of the two sides' integrals within 2048 epsilons of the largest of the
// three magnitudes (one at least).  The moment bounds have slack here, so each
// case reaches the difference check.
TEST(IncompressibleTwoFluidDiagnostics,
     FinalizeChecksEachJumpIntegralAsTheDifferenceOfTheSides) {
  using namespace two_fluid_group;
  const auto d = declaration(Coefficients{
      .dimension = 2,
      .negative_density = FE::Real{4.0},
      .positive_density = FE::Real{2.0},
      .negative_viscosity = FE::Real{2.0},
      .positive_viscosity = FE::Real{1.0},
      .nitsche_gamma = FE::Real{6.0},
      .surface_tension = FE::Real{0.0},
      .include_transient_penalty = false,
  });
  auto base = zeroSums(d);
  base.set("interface_quadrature_points", std::uint64_t{1});
  base.set("interface_measure", FE::Real{0.5});
  base.set("interface_normal_integral", std::vector<FE::Real>{0.5, 0.0, 0.0});
  base.set("negative_traction_integral", std::vector<FE::Real>{-0.5, 5.0, 0.0});
  base.set("positive_traction_integral", std::vector<FE::Real>{-2.0, 1.5, 0.0});
  base.set("traction_jump_integral", std::vector<FE::Real>{1.5, 3.5, 0.0});
  base.set("traction_jump_sq", FE::Real{64.0});
  base.set("negative_viscous_traction_integral", std::vector<FE::Real>{2.0, 5.0, 0.0});
  base.set("positive_viscous_traction_integral", std::vector<FE::Real>{-1.0, 1.5, 0.0});
  base.set("viscous_traction_jump_integral", std::vector<FE::Real>{3.0, 3.5, 0.0});
  base.set("viscous_traction_jump_sq", FE::Real{64.0});
  base.set("negative.quadrature_point_count", std::uint64_t{1});
  base.set("negative.volume", FE::Real{0.25});
  base.set("positive.quadrature_point_count", std::uint64_t{1});
  base.set("positive.volume", FE::Real{0.25});
  const auto finalize = [&](const FE::RecordValues& sums) { return finalizeText(d, sums); };
  constexpr FE::Real eps = std::numeric_limits<FE::Real>::epsilon();
  constexpr FE::Real inf = std::numeric_limits<FE::Real>::infinity();
  const std::string traction_refused =
      "incompressible two-fluid diagnostics traction-jump integral identity failed";
  const std::string viscous_refused =
      "incompressible two-fluid diagnostics viscous-traction-jump integral identity failed";
  EXPECT_EQ(finalize(base), "finalized");

  // Traction, component 0: 1.5 = -0.5 - (-2.0); the scale is |-2.0|.
  const FE::Real traction_tolerance = FE::Real{2048.0} * eps * FE::Real{2.0};
  for (const FE::Real edge : {FE::Real{1.5} + traction_tolerance, FE::Real{1.5} - traction_tolerance}) {
    auto sums = base;
    setComponent(sums, "traction_jump_integral", 0, edge);
    EXPECT_EQ(finalize(sums), "finalized") << edge;
    setComponent(sums, "traction_jump_integral", 0, std::nextafter(edge, edge > FE::Real{1.5} ? inf : -inf));
    EXPECT_EQ(finalize(sums), traction_refused) << edge;
  }
  {
    auto reversed = base;
    setComponent(reversed, "traction_jump_integral", 0, FE::Real{-1.5});
    EXPECT_EQ(finalize(reversed), traction_refused);
  }

  // Viscous traction, component 1: 3.5 = 5.0 - 1.5; the scale is |5.0|.
  const FE::Real viscous_tolerance = FE::Real{2048.0} * eps * FE::Real{5.0};
  for (const FE::Real edge : {FE::Real{3.5} + viscous_tolerance, FE::Real{3.5} - viscous_tolerance}) {
    auto sums = base;
    setComponent(sums, "viscous_traction_jump_integral", 1, edge);
    EXPECT_EQ(finalize(sums), "finalized") << edge;
    setComponent(sums, "viscous_traction_jump_integral", 1, std::nextafter(edge, edge > FE::Real{3.5} ? inf : -inf));
    EXPECT_EQ(finalize(sums), viscous_refused) << edge;
  }
  {
    auto reversed = base;
    setComponent(reversed, "viscous_traction_jump_integral", 1, FE::Real{-3.5});
    EXPECT_EQ(finalize(reversed), viscous_refused);
  }
}

TEST(IncompressibleTwoFluidDiagnostics,
     AcceptsHighContrastHydrostaticIdentityWithinOperandScaledRoundoff) {
  using namespace two_fluid_group;
  const Coefficients parameters{
      .dimension = 2,
      .negative_density = FE::Real{10000.0},
      .positive_density = FE::Real{1.0},
      .negative_viscosity = FE::Real{0.01},
      .positive_viscosity = FE::Real{0.001},
      .nitsche_gamma = FE::Real{24.0},
      .surface_tension = FE::Real{0.0},
      .include_transient_penalty = false,
      .body_force = {{FE::Real{-9.81}, FE::Real{0.0}, FE::Real{0.0}}},
  };
  const auto d = declaration(parameters);
  auto sums = zeroSums(d);
  sums.set("interface_quadrature_points", std::uint64_t{1});
  sums.set("interface_measure", FE::Real{1.0});
  sums.set("negative.quadrature_point_count", std::uint64_t{1});
  sums.set("negative.volume", FE::Real{0.37});
  sums.set("positive.quadrature_point_count", std::uint64_t{1});
  sums.set("positive.volume", FE::Real{0.63});

  const FE::Real negative_body_force_moment =
      parameters.negative_density * parameters.body_force[0] * FE::Real{0.37};
  FE::Real rounded_pressure_gradient_moment = negative_body_force_moment;
  for (int offset = 0; offset < 8; ++offset) {
    rounded_pressure_gradient_moment = std::nextafter(
        rounded_pressure_gradient_moment,
        std::numeric_limits<FE::Real>::infinity());
  }
  setComponent(sums, "negative.pressure_gradient_integral", 0, rounded_pressure_gradient_moment);

  const FE::Real positive_body_force_moment =
      parameters.positive_density * parameters.body_force[0] * FE::Real{0.63};
  setComponent(sums, "positive.pressure_gradient_integral", 0, positive_body_force_moment);

  EXPECT_EQ(finalizeText(d, sums), "finalized");
}

TEST(IncompressibleTwoFluidDiagnostics,
     AcceptsTractionDifferenceWithinPhaseOperandScaledRoundoff) {
  using namespace two_fluid_group;
  const auto d = declaration(Coefficients{
      .dimension = 2,
      .negative_density = FE::Real{10000.0},
      .positive_density = FE::Real{1.0},
      .negative_viscosity = FE::Real{0.01},
      .positive_viscosity = FE::Real{0.001},
      .nitsche_gamma = FE::Real{24.0},
      .surface_tension = FE::Real{0.0},
      .include_transient_penalty = false,
  });
  auto sums = zeroSums(d);
  sums.set("interface_quadrature_points", std::uint64_t{1});
  sums.set("interface_measure", FE::Real{1.0});
  sums.set("negative.quadrature_point_count", std::uint64_t{1});
  sums.set("negative.volume", FE::Real{0.37});
  sums.set("positive.quadrature_point_count", std::uint64_t{1});
  sums.set("positive.volume", FE::Real{0.63});

  constexpr FE::Real hydrostatic_traction = FE::Real{36297.0};
  setComponent(sums, "negative_traction_integral", 0, hydrostatic_traction);
  setComponent(sums, "positive_traction_integral", 0,
               std::nextafter(hydrostatic_traction, -std::numeric_limits<FE::Real>::infinity()));

  EXPECT_EQ(finalizeText(d, sums), "finalized");
}

// The finalize on overflowed operands (OD-F3-3 (b)).  Each sum is finite,
// and one bound, identity or expansion compares against an expected value
// that overflows.  The evaluation catalogue's rows compare through the
// finite-refusing comparators (momentBoundHolds, finiteResidualWithin), so
// each is refused with the text of its check; the finalize accepted them
// before (a bound or a residual compared with an infinite tolerance never
// exceeded it).
namespace finalize_overflow {

two_fluid_group::Coefficients parameters() {
  return two_fluid_group::Coefficients{
      .dimension = 2,
      .negative_density = FE::Real{1.0},
      .positive_density = FE::Real{1.0},
      .negative_viscosity = FE::Real{2.0},
      .positive_viscosity = FE::Real{1.0},
      .nitsche_gamma = FE::Real{6.0},
      .surface_tension = FE::Real{0.0},
      .include_transient_penalty = false,
  };
}

FE::RecordValues sums(const two_fluid_group::Declaration& d) {
  auto value = two_fluid_group::zeroSums(d);
  value.set("interface_quadrature_points", std::uint64_t{1});
  value.set("interface_measure", FE::Real{1.0});
  value.set("negative.quadrature_point_count", std::uint64_t{1});
  value.set("negative.volume", FE::Real{1.0});
  value.set("positive.quadrature_point_count", std::uint64_t{1});
  value.set("positive.volume", FE::Real{1.0});
  return value;
}

constexpr FE::Real kHuge = FE::Real{1.0e308};

}  // namespace finalize_overflow

// The normal-flux bound measure * |[u].n|^2 = 2 * 1e308 overflows.
TEST(IncompressibleTwoFluidDiagnostics, FinalizeRefusesAnInterfaceBoundWhoseProductOverflows) {
  using namespace finalize_overflow;
  const auto d = two_fluid_group::declaration(parameters());
  auto value = sums(d);
  value.set("interface_measure", FE::Real{2.0});
  value.set("velocity_jump_sq", kHuge);
  value.set("velocity_jump_normal_sq", kHuge);
  ASSERT_TRUE(std::isinf(FE::Real{2.0} * kHuge));
  EXPECT_EQ(two_fluid_group::finalizeText(d, value),
            "incompressible two-fluid diagnostics normal-flux moment bound failed");
}

// The negative phase's velocity bound volume * int |u|^2 = 2 * 1e308 and its
// largest-speed bound volume * max |u|^2 overflow.
TEST(IncompressibleTwoFluidDiagnostics, FinalizeRefusesAPhaseBoundWhoseProductOverflows) {
  using namespace finalize_overflow;
  const auto d = two_fluid_group::declaration(parameters());
  auto value = sums(d);
  value.set("negative.volume", FE::Real{2.0});
  value.set("negative.velocity_squared_integral", kHuge);
  value.set("negative.maximum_velocity_squared", kHuge);
  ASSERT_TRUE(std::isinf(FE::Real{2.0} * kHuge));
  EXPECT_EQ(two_fluid_group::finalizeText(d, value),
            "incompressible two-fluid diagnostics phase velocity, pressure, or hydrostatic moment identity failed");
}

// The negative phase's hydrostatic identity expects int grad p - rho b V =
// 1e308 - (-1e308), which overflows; every operand is finite.
TEST(IncompressibleTwoFluidDiagnostics, FinalizeRefusesAHydrostaticIdentityWhoseExpectationOverflows) {
  using namespace finalize_overflow;
  auto with = parameters();
  with.body_force = {{-kHuge, FE::Real{0.0}, FE::Real{0.0}}};
  const auto d = two_fluid_group::declaration(with);
  auto value = sums(d);
  value.set("negative.pressure_gradient_integral", std::vector<FE::Real>{kHuge, 0.0, 0.0});
  value.set("negative.hydrostatic_residual_integral", std::vector<FE::Real>{1.0e154, 0.0, 0.0});
  value.set("negative.hydrostatic_residual_squared", kHuge);
  value.set("positive.pressure_gradient_integral", std::vector<FE::Real>{-kHuge, 0.0, 0.0});
  ASSERT_TRUE(std::isinf(kHuge - with.negative_density * with.body_force[0] * FE::Real{1.0}));
  EXPECT_EQ(two_fluid_group::finalizeText(d, value),
            "incompressible two-fluid diagnostics phase velocity, pressure, or hydrostatic moment identity failed");
}

// The pressure-jump expansion's terms 2 T int [p] and T^2 measure overflow
// for the target T = 1e308.
TEST(IncompressibleTwoFluidDiagnostics, FinalizeRefusesAnExpansionWhoseTermOverflows) {
  using namespace finalize_overflow;
  auto with = parameters();
  with.prescribed_pressure_jump = kHuge;
  const auto d = two_fluid_group::declaration(with);
  auto value = sums(d);
  value.set("pressure_jump_integral", FE::Real{1.0});
  value.set("pressure_jump_sq", FE::Real{1.0});
  value.set("prescribed_pressure_jump_error_sq", FE::Real{0.0});
  value.set("prescribed_stress_jump_residual_sq", FE::Real{0.0});
  ASSERT_TRUE(std::isinf(FE::Real{2.0} * kHuge * FE::Real{1.0}));
  EXPECT_EQ(two_fluid_group::finalizeText(d, value),
            "incompressible two-fluid diagnostics prescribed-pressure-jump moment identity failed");
}

// The negative phase's body-force moment rho b V = 1e308 * 2 overflows by
// itself.  It was refused as a non-finite finalized state after its
// hydrostatic identity passed against an infinite tolerance; the identity's
// row now refuses the non-finite term, one check earlier, with its own text.
TEST(IncompressibleTwoFluidDiagnostics, FinalizeRefusesAnOverflowedBodyForceMomentByItsHydrostaticIdentity) {
  using namespace finalize_overflow;
  auto with = parameters();
  with.body_force = {{kHuge, FE::Real{0.0}, FE::Real{0.0}}};
  const auto d = two_fluid_group::declaration(with);
  auto value = sums(d);
  value.set("negative.volume", FE::Real{2.0});
  value.set("positive.pressure_gradient_integral", std::vector<FE::Real>{kHuge, 0.0, 0.0});
  ASSERT_TRUE(std::isinf(with.negative_density * with.body_force[0] * FE::Real{2.0}));
  EXPECT_EQ(two_fluid_group::finalizeText(d, value),
            "incompressible two-fluid diagnostics phase velocity, pressure, or hydrostatic moment identity failed");
}

// The momentum reconciliation is FE's phase-integral audit
// (FE level_set::auditPhaseIntegral; its arithmetic and its refusal order are
// FE's PhaseIntegralAudit tests).  Each phase is a side: its density the
// coefficient, its volume, mass and momentum the measure, weighted measure
// and integral, its largest quadrature speed the field's largest pointwise
// norm.  A refusal throws the module's text.
TEST(IncompressibleTwoFluidDiagnostics,
     MomentumReconciliationAuditsEachPhaseAsASide) {
  namespace ns = svmp::Physics::formulations::navier_stokes;
  using namespace two_fluid_group;
  const auto d = declaration(Coefficients{.negative_density = FE::Real{1000.0}, .positive_density = FE::Real{1.0}});
  const std::array<PhaseChannels, 2> raw_phases{{
      {.density = FE::Real{1000.0}, .volume = FE::Real{0.2}, .mass = FE::Real{200.0},
       .momentum = {{100.0, -50.0, 0.0}}, .maximum_quadrature_speed = FE::Real{0.75}},
      {.density = FE::Real{1.0}, .volume = FE::Real{0.8}, .mass = FE::Real{0.8},
       .momentum = {{0.4, -0.2, 0.0}}, .maximum_quadrature_speed = FE::Real{0.5}},
  }};
  auto corrected_phases = raw_phases;
  corrected_phases[0].maximum_quadrature_speed = FE::Real{1.5};

  FE::interfaces::LevelSetGeometryRevision raw_geometry;
  raw_geometry.source_id = "field:0";
  raw_geometry.domain_id = "material_interface";
  raw_geometry.interface_marker = 71;
  raw_geometry.source_value_revision = 11u;
  raw_geometry.snapshot_revision_key = 101u;
  auto corrected_geometry = raw_geometry;
  corrected_geometry.source_value_revision = 12u;
  corrected_geometry.snapshot_revision_key = 102u;
  const auto raw = phaseIntegralRecord(d, raw_geometry, raw_phases);
  const auto corrected = phaseIntegralRecord(d, corrected_geometry, corrected_phases);

  const auto raw_state = FE::level_set::twoSidedPhaseIntegralState(raw, 201u);
  EXPECT_EQ(raw_state.evaluated_snapshot_revision_key, 101u);
  EXPECT_EQ(raw_state.algebraic_revision, 201u);
  EXPECT_EQ(raw_state.geometry_revision.snapshot_revision_key, 101u);
  for (std::size_t index = 0; index < 2u; ++index) {
    const auto& side = raw_state.sides[index];
    EXPECT_EQ(side.side, index == 0u ? FE::geometry::CutIntegrationSide::Negative
                                     : FE::geometry::CutIntegrationSide::Positive);
    EXPECT_EQ(side.coefficient, raw_phases[index].density);
    EXPECT_EQ(side.measure, raw_phases[index].volume);
    EXPECT_EQ(side.weighted_measure, raw_phases[index].mass);
    EXPECT_EQ(side.integral, raw_phases[index].momentum);
    EXPECT_EQ(side.maximum_pointwise_norm, raw_phases[index].maximum_quadrature_speed);
  }

  const auto record = FE::level_set::auditPhaseIntegral(
      71, raw_state, FE::level_set::twoSidedPhaseIntegralState(corrected, 202u),
      FE::Real{1.0e-12}, ns::twoFluidPhaseIntegralAuditTexts);
  EXPECT_TRUE(record.satisfied);
  EXPECT_EQ(record.sides[0].maximum_pointwise_norm, FE::Real{1.5});
  EXPECT_EQ(record.sides[0].integral_scale, FE::Real{200.0} * FE::Real{1.5});
  EXPECT_NO_THROW(FE::level_set::requireConsistentPhaseIntegralAudit(
      record, ns::twoFluidPhaseIntegralAuditTexts));

  const auto refusal = [&](auto&& call) -> std::string {
    try {
      call();
    } catch (const std::invalid_argument& error) {
      return error.what();
    }
    return {};
  };
  EXPECT_EQ(refusal([&] {
              (void)FE::level_set::auditPhaseIntegral(
                  71, raw_state, FE::level_set::twoSidedPhaseIntegralState(corrected, 202u),
                  FE::Real{0.0}, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation provenance is invalid");
  auto heavier_phases = corrected_phases;
  heavier_phases[0].mass = FE::Real{201.0};
  const auto heavier = phaseIntegralRecord(d, corrected_geometry, heavier_phases);
  EXPECT_EQ(refusal([&] {
              (void)FE::level_set::auditPhaseIntegral(
                  71, raw_state, FE::level_set::twoSidedPhaseIntegralState(heavier, 202u),
                  FE::Real{1.0e-12}, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation received invalid phase states");
  auto malformed = record;
  malformed.sides[0].delta[0] = FE::Real{1.0};
  EXPECT_EQ(refusal([&] {
              FE::level_set::requireConsistentPhaseIntegralAudit(
                  malformed, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation delta is inconsistent");
  malformed = record;
  malformed.field_update_applied = true;
  EXPECT_EQ(refusal([&] {
              FE::level_set::requireConsistentPhaseIntegralAudit(
                  malformed, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation metadata is invalid");
  malformed = record;
  malformed.sides[1].allowed_delta = FE::Real{-1.0};
  EXPECT_EQ(refusal([&] {
              FE::level_set::requireConsistentPhaseIntegralAudit(
                  malformed, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation phase record is invalid");
  malformed = record;
  malformed.sides[1].reference_norm = FE::Real{2.0};
  EXPECT_EQ(refusal([&] {
              FE::level_set::requireConsistentPhaseIntegralAudit(
                  malformed, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation phase gate is inconsistent");
  malformed = record;
  malformed.satisfied = false;
  EXPECT_EQ(refusal([&] {
              FE::level_set::requireConsistentPhaseIntegralAudit(
                  malformed, ns::twoFluidPhaseIntegralAuditTexts);
            }),
            "incompressible two-fluid momentum reconciliation aggregate gate is inconsistent");
}

// OD-F3-3 (b): every operand of the negative phase's mass identity is finite,
// but the product it is compared with, density * volume = 1e300 * 1e10,
// overflows.  The reconciliation refuses the phase with the text of invalid
// phase states; it accepted it before its identities compared through
// finiteValuesAgree.
TEST(IncompressibleTwoFluidDiagnostics,
     MomentumReconciliationRefusesAnOverflowedMassOperand) {
  namespace ns = svmp::Physics::formulations::navier_stokes;
  using namespace two_fluid_group;
  const auto d = declaration(Coefficients{.negative_density = FE::Real{1.0e300}, .positive_density = FE::Real{1.0}});
  const std::array<PhaseChannels, 2> phases{{
      {.density = FE::Real{1.0e300}, .volume = FE::Real{1.0e10}, .mass = FE::Real{1.0e300}},
      {.density = FE::Real{1.0}, .volume = FE::Real{0.8}, .mass = FE::Real{0.8}},
  }};
  ASSERT_TRUE(std::isinf(phases[0].density * phases[0].volume));

  FE::interfaces::LevelSetGeometryRevision raw_geometry;
  raw_geometry.source_id = "field:0";
  raw_geometry.domain_id = "material_interface";
  raw_geometry.interface_marker = 71;
  raw_geometry.source_value_revision = 41u;
  raw_geometry.snapshot_revision_key = 701u;
  auto corrected_geometry = raw_geometry;
  corrected_geometry.source_value_revision = 42u;
  corrected_geometry.snapshot_revision_key = 702u;
  const auto raw = phaseIntegralRecord(d, raw_geometry, phases);
  const auto corrected = phaseIntegralRecord(d, corrected_geometry, phases);

  std::string refusal;
  try {
    (void)FE::level_set::auditPhaseIntegral(
        71, FE::level_set::twoSidedPhaseIntegralState(raw, 801u),
        FE::level_set::twoSidedPhaseIntegralState(corrected, 802u), FE::Real{1.0e-10},
        ns::twoFluidPhaseIntegralAuditTexts);
  } catch (const std::invalid_argument& error) {
    refusal = error.what();
  }
  EXPECT_EQ(refusal,
            "incompressible two-fluid momentum reconciliation received invalid phase states");
}

TEST(IncompressibleTwoFluidInterface,
     InternalInterfacePenaltyAssemblesWithTheCutInterfaceMeasure) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  options.interface_marker = 71;
  options.surface_tension = FE::Real{0.0};
  options.include_transient_interface_penalty = false;
  options.enable_convection = false;
  auto module = fixture.makeModule(std::move(options));
  module.registerOn(fixture.system);

  auto context = std::make_shared<FE::assembly::CutIntegrationContext>();
  context->addLevelSetGeometrySnapshot(
      makeTwoFluidDiagnosticSnapshot(*fixture.mesh, 71));
  FE::assembly::CutFacetSetHandle facet_set;
  facet_set.marker = 71;
  facet_set.name = "generated-cut-adjacent-facets";
  context->addFacetSetHandle(std::move(facet_set));
  fixture.system.setCutIntegrationContext(context);
  fixture.system.setup({});

  const auto dofs = fixture.system.dofHandler().getNumDofs();
  std::vector<FE::Real> solution(
      static_cast<std::size_t>(dofs), FE::Real{0.0});
  const auto previous = solution;
  FE::systems::SystemStateView state;
  state.dt = FE::Real{0.1};
  state.effective_dt = state.dt;
  state.u = std::span<const FE::Real>(solution);
  state.u_prev = std::span<const FE::Real>(previous);
  const FE::systems::BackwardDifferenceIntegrator integrator;
  const auto time_context =
      integrator.buildContext(/*max_time_derivative_order=*/1, state);
  state.time_integration = &time_context;

  FE::assembly::DenseMatrixView matrix(dofs);
  matrix.zero();
  FE::systems::AssemblyRequest request;
  request.op = "equations";
  request.want_matrix = true;
  const auto result =
      fixture.system.assemble(request, state, &matrix, nullptr);
  ASSERT_TRUE(result.success) << result.error_message;
  FE::Real maximum_entry{0.0};
  for (const auto value : matrix.data()) {
    ASSERT_TRUE(std::isfinite(value));
    maximum_entry = std::max(maximum_entry, std::abs(value));
  }
  EXPECT_GT(maximum_entry, FE::Real{0.0});
}

TEST(IncompressibleTwoFluidInterface,
     UnitPressureTestOfContinuityLeavesOnlyTheExteriorFlux) {
  // The unit triangle is split at x = 1/2 with u- = (x, 0) and u+ = (x - 1, 0).
  // Both phases have unit divergence (total 1/2), [u].n = 1 on the interface
  // of length 1/2, and the exterior flux vanishes. Testing continuity with
  // q = 1 in both phases must return that exterior flux, so the interface
  // term has to be -<{q}_w, [u].n>.
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  options.interface_marker = 71;
  options.surface_tension = FE::Real{0.0};
  options.include_transient_interface_penalty = false;
  options.enable_convection = false;
  auto module = fixture.makeModule(std::move(options));
  module.registerOn(fixture.system);

  auto context = std::make_shared<FE::assembly::CutIntegrationContext>();
  context->addLevelSetGeometrySnapshot(
      makeTwoFluidDiagnosticSnapshot(*fixture.mesh, 71));
  FE::assembly::CutFacetSetHandle facet_set;
  facet_set.marker = 71;
  facet_set.name = "generated-cut-adjacent-facets";
  context->addFacetSetHandle(std::move(facet_set));
  fixture.system.setCutIntegrationContext(context);
  // Keep every pressure row, including the one the shared gauge pins.
  FE::systems::SetupOptions setup;
  setup.use_constraints_in_assembly = false;
  fixture.system.setup(setup);

  const auto field = [&](const char* name) {
    const auto id = fixture.system.findFieldByName(name);
    EXPECT_NE(id, FE::INVALID_FIELD_ID);
    return id;
  };
  const auto u_negative = field("u_negative");
  const auto u_positive = field("u_positive");
  const auto dofs = fixture.system.dofHandler().getNumDofs();
  std::vector<FE::Real> solution(
      static_cast<std::size_t>(dofs), FE::Real{0.0});
  for (FE::GlobalIndex vertex = 0; vertex < 3; ++vertex) {
    const FE::Real x = fixture.mesh->getNodeCoordinates(vertex)[0];
    for (const auto& [velocity, shift] :
         {std::pair{u_negative, FE::Real{0.0}},
          std::pair{u_positive, FE::Real{1.0}}}) {
      const auto vertex_dofs = fixture.system.fieldDofHandler(velocity)
                                   .getEntityDofMap()
                                   ->getVertexDofs(vertex);
      ASSERT_EQ(vertex_dofs.size(), 2u);
      solution[static_cast<std::size_t>(
          fixture.system.fieldDofOffset(velocity) + vertex_dofs[0])] =
          x - shift;
    }
  }
  FE::systems::SystemStateView state;
  state.dt = FE::Real{0.1};
  state.effective_dt = state.dt;
  state.u = std::span<const FE::Real>(solution);
  state.u_prev = std::span<const FE::Real>(solution);
  const FE::systems::BackwardDifferenceIntegrator integrator;
  const auto time_context =
      integrator.buildContext(/*max_time_derivative_order=*/1, state);
  state.time_integration = &time_context;

  FE::assembly::DenseVectorView residual(dofs);
  residual.zero();
  FE::systems::AssemblyRequest request;
  request.op = "equations";
  request.want_vector = true;
  const auto result =
      fixture.system.assemble(request, state, nullptr, &residual);
  ASSERT_TRUE(result.success) << result.error_message;

  FE::Real unit_pressure_work{0.0};
  for (const auto* name : {"p_negative", "p_positive"}) {
    const auto pressure = field(name);
    const auto offset = fixture.system.fieldDofOffset(pressure);
    const auto count = fixture.system.fieldDofHandler(pressure).getNumDofs();
    ASSERT_EQ(count, 3);
    for (FE::GlobalIndex local = 0; local < count; ++local) {
      unit_pressure_work += residual.getVectorEntry(offset + local);
    }
  }
  EXPECT_NEAR(unit_pressure_work, FE::Real{0.0}, FE::Real{1.0e-13});
}

TEST(IncompressibleTwoFluidModule,
     RegistersFourPhaseFieldsOneInterfaceBlockAndOneSharedGauge) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  options.surface_tension = FE::Real{0.072};
  options.body_force =
      {{FE::Real{0.5}, FE::Real{-0.25}, FE::Real{0.0}}};
  auto module = fixture.makeModule(std::move(options));
  module.registerOn(fixture.system);

  const auto u_negative = fixture.system.findFieldByName("u_negative");
  const auto p_negative = fixture.system.findFieldByName("p_negative");
  const auto u_positive = fixture.system.findFieldByName("u_positive");
  const auto p_positive = fixture.system.findFieldByName("p_positive");
  EXPECT_NE(u_negative, FE::INVALID_FIELD_ID);
  EXPECT_NE(p_negative, FE::INVALID_FIELD_ID);
  EXPECT_NE(u_positive, FE::INVALID_FIELD_ID);
  EXPECT_NE(p_positive, FE::INVALID_FIELD_ID);
  EXPECT_TRUE(fixture.system.hasOperator("equations"));

  const auto level_set = fixture.system.findFieldByName("level_set");
  FE::interfaces::GeneratedInterfaceMarkerKey marker_key{};
  marker_key.source =
      FE::interfaces::LevelSetInterfaceSource::fromField(level_set);
  marker_key.domain_id = "two_fluid_interface";
  marker_key.isovalue = FE::Real{0.0};
  const auto interface_marker =
      FE::interfaces::stableGeneratedInterfaceMarker(marker_key);
  const auto negative_cut_terms = fixture.system.cutVolumeKernelCount(
      interface_marker, FE::geometry::CutIntegrationSide::Negative);
  const auto positive_cut_terms = fixture.system.cutVolumeKernelCount(
      interface_marker, FE::geometry::CutIntegrationSide::Positive);
  EXPECT_GT(negative_cut_terms, 0u);
  EXPECT_EQ(negative_cut_terms, positive_cut_terms);

  const auto& equations = fixture.system.operatorDefinition("equations");
  std::size_t negative_pressure_facet_terms = 0u;
  std::size_t positive_pressure_facet_terms = 0u;
  for (const auto& term : equations.interior) {
    if (term.test_field == p_negative && term.trial_field == p_negative) {
      ++negative_pressure_facet_terms;
      EXPECT_EQ(term.side, FE::geometry::CutIntegrationSide::Negative);
    }
    if (term.test_field == p_positive && term.trial_field == p_positive) {
      ++positive_pressure_facet_terms;
      EXPECT_EQ(term.side, FE::geometry::CutIntegrationSide::Positive);
    }
  }
  EXPECT_GT(negative_pressure_facet_terms, 0u);
  EXPECT_GT(positive_pressure_facet_terms, 0u);

  const auto interface_records = static_cast<std::size_t>(std::count_if(
      fixture.system.formulationRecords().begin(),
      fixture.system.formulationRecords().end(),
      [](const auto &record) {
        return record.operator_tag == "equations" &&
               record.active_fields.size() == 4u &&
               std::find(record.active_domains.begin(),
                         record.active_domains.end(),
                         FE::analysis::DomainKind::InterfaceFace) !=
                   record.active_domains.end();
      }));
  EXPECT_EQ(interface_records, 1u);
  EXPECT_TRUE(svmp::FE::level_set::functionalGroupHistory(std::as_const(fixture.system)).residualWork().empty());
  EXPECT_FALSE(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(fixture.system)).externalWorkCoverage().has_value());
  EXPECT_TRUE(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(fixture.system)).declarations().empty());
  const auto diagnostic_declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(diagnostic_declarations.size(), 1u);
  using two_fluid_group::Coefficient;
  const auto& diagnostic = diagnostic_declarations.front();
  EXPECT_EQ(diagnostic.interface.interface_marker, interface_marker);
  EXPECT_EQ(diagnostic.fields[ns::TwoFluidStageSlot::negative_velocity].requirement.field, u_negative);
  EXPECT_EQ(diagnostic.fields[ns::TwoFluidStageSlot::positive_velocity].requirement.field, u_positive);
  EXPECT_EQ(diagnostic.coefficients[Coefficient::negative_density],
            std::optional<FE::params::Value>(FE::Real{1000.0}));
  EXPECT_EQ(diagnostic.coefficients[Coefficient::positive_density],
            std::optional<FE::params::Value>(FE::Real{1.0}));
  EXPECT_EQ(diagnostic.coefficients[Coefficient::body_force],
            std::optional<FE::params::Value>(FE::params::Vector3{{0.5, -0.25, 0.0}}));
  EXPECT_FALSE(diagnostic.coefficients[Coefficient::prescribed_pressure_jump].has_value());
  const auto transport_velocity_declarations =
      fixture.system.materialInterfaceTransportVelocityDeclarations();
  ASSERT_EQ(transport_velocity_declarations.size(), 1u);
  const auto& transport_velocity =
      transport_velocity_declarations.front();
  EXPECT_EQ(transport_velocity.interface_marker, interface_marker);
  EXPECT_EQ(transport_velocity.level_set_field, level_set);
  EXPECT_EQ(transport_velocity.negative_velocity_field, u_negative);
  EXPECT_EQ(transport_velocity.positive_velocity_field, u_positive);
  EXPECT_NEAR(
      transport_velocity.negative_trace_weight,
      FE::Real{0.001} / FE::Real{0.00101},
      FE::Real{1.0e-15});
  EXPECT_NEAR(
      transport_velocity.positive_trace_weight,
      FE::Real{0.00001} / FE::Real{0.00101},
      FE::Real{1.0e-15});

  const auto shared_gauge_evidence = static_cast<std::size_t>(std::count_if(
      fixture.system.gaugeRegistry().anchoring().begin(),
      fixture.system.gaugeRegistry().anchoring().end(),
      [](const auto &evidence) {
        return evidence.source ==
               "Coupled two-fluid shared pressure gauge constraint";
      }));
  EXPECT_EQ(shared_gauge_evidence, 2u);
  EXPECT_EQ(fixture.system.gaugeRegistry().anchoring().size(), 2u);

  const auto artifact_before_setup =
      module.effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact_before_setup.has_value());

  fixture.system.setup({});
  std::size_t pressure_pins = 0u;
  for (const auto field : {p_negative, p_positive}) {
    const auto offset = fixture.system.fieldDofOffset(field);
    const auto count = fixture.system.fieldDofHandler(field).getNumDofs();
    for (FE::GlobalIndex local = 0; local < count; ++local) {
      const auto line = fixture.system.constraints().getConstraint(
          offset + local);
      if (line.has_value() && line->entries.empty()) {
        ++pressure_pins;
      }
    }
  }
  EXPECT_EQ(pressure_pins, 1u);

  const auto artifact = module.effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_EQ(artifact->json, artifact_before_setup->json);
  EXPECT_EQ(artifact->component, "incompressible_two_fluid");
  EXPECT_NE(artifact->json.find("\"artifact_schema_version\":3"),
            std::string::npos);
  EXPECT_NE(artifact->json.find("\"shared_gauge_count\":1"),
            std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"shared_gauge_policy\":\"automatic_first_unconstrained_pressure_dof\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"conservative_graph_velocity\":\"complementary_weighted_every_node\""),
      std::string::npos);
  EXPECT_NE(artifact->json.find("\"compressible_gas\""),
            std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"prescribed_pressure_jump_applicable\":false"),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"prescribed_pressure_jump_mode\":\"manufactured_normal_traction_and_diagnostic_target\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"generic_fallback_allowed\":false"),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"accepted_stage_evidence\":{\"required\":true"),
      std::string::npos);
  EXPECT_NE(artifact->json.find("\"body_force\":[0.5,-0.25]"),
            std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"hydrostatic_balance_diagnostic\":\"phasewise_integrated_pressure_gradient_minus_density_body_force\""),
      std::string::npos);

  TwoFluidRegistrationFixture repeated_fixture;
  ns::IncompressibleTwoFluidOptions repeated_options;
  repeated_options.surface_tension = FE::Real{0.072};
  repeated_options.body_force =
      {{FE::Real{0.5}, FE::Real{-0.25}, FE::Real{0.0}}};
  auto repeated_module =
      repeated_fixture.makeModule(std::move(repeated_options));
  repeated_module.registerOn(repeated_fixture.system);
  const auto repeated_artifact =
      repeated_module.effectiveConfigurationArtifact();
  ASSERT_TRUE(repeated_artifact.has_value());
  EXPECT_EQ(repeated_artifact->component, artifact->component);
  EXPECT_EQ(repeated_artifact->json, artifact->json);
}

TEST(IncompressibleTwoFluidModule,
     PrescribedPlanarPressureJumpChangesInstalledInterfaceResidual) {
  const auto installed_interface_residual = [](const auto& options) {
    TwoFluidRegistrationFixture fixture;
    auto module = fixture.makeModule(options);
    module.registerOn(fixture.system);
    const auto& records = fixture.system.formulationRecords();
    const auto interface_record = std::find_if(
        records.begin(), records.end(), [](const auto& record) {
          return record.active_fields.size() == 4u;
        });
    EXPECT_NE(interface_record, records.end());
    if (interface_record == records.end() ||
        interface_record->residual_expr == nullptr) {
      return std::string{};
    }
    return interface_record->residual_expr->toString();
  };

  ns::IncompressibleTwoFluidOptions baseline;
  baseline.surface_tension = FE::Real{0.0};
  baseline.include_transient_interface_penalty = false;
  auto prescribed = baseline;
  prescribed.prescribed_pressure_jump = FE::Real{3.0};

  const auto baseline_residual = installed_interface_residual(baseline);
  const auto prescribed_residual = installed_interface_residual(prescribed);
  ASSERT_FALSE(baseline_residual.empty());
  ASSERT_FALSE(prescribed_residual.empty());
  EXPECT_NE(prescribed_residual, baseline_residual);
}

/// The record of @p declaration (the module's) finalised from the sums of a
/// uniform interface state on the snapshot 91 of its interface
/// (two_fluid_group::geometryRevision): two interface points of measure 1/2
/// with the normal flux 1/4 on each side, the pressure jump 3, the traction of
/// the viscous target minus 3 n and the viscous traction of the target over
/// half the interface, three points of volume 1/4 per phase at rest under the
/// declared body force, the prescribed residues of the pressure jump 3
/// against the declared targets (zero for the target 3), the effective step
/// 0.1.
two_fluid_group::Record makeAcceptedTwoFluidDiagnosticState(const two_fluid_group::Declaration& declaration) {
  using two_fluid_group::Coefficient;
  const auto& target = declaration.coefficients[Coefficient::prescribed_viscous_traction_jump];
  const auto viscous_target =
      target.has_value() ? *FE::params::get<FE::params::Vector3>(*target) : std::array<FE::Real, 3>{};
  const std::array<FE::Real, 3> traction_point{{
      viscous_target[0] - FE::Real{3.0},
      viscous_target[1],
      viscous_target[2],
  }};
  const auto half = [](const std::array<FE::Real, 3>& value) {
    return std::vector<FE::Real>{FE::Real{0.5} * value[0], FE::Real{0.5} * value[1], FE::Real{0.5} * value[2]};
  };
  auto sums = two_fluid_group::zeroSums(declaration);
  sums.set("interface_quadrature_points", std::uint64_t{2});
  sums.set("interface_measure", FE::Real{0.5});
  sums.set("interface_normal_integral", std::vector<FE::Real>{0.5, 0.0, 0.0});
  sums.set("negative_normal_flux", FE::Real{0.25});
  sums.set("positive_normal_flux", FE::Real{0.25});
  sums.set("pressure_jump_integral", FE::Real{1.5});
  sums.set("pressure_jump_sq", FE::Real{4.5});
  sums.set("negative_traction_integral", half(traction_point));
  sums.set("traction_jump_integral", half(traction_point));
  sums.set("traction_jump_normal_integral", FE::Real{0.5} * traction_point[0]);
  sums.set("traction_jump_sq",
           FE::Real{0.5} * (traction_point[0] * traction_point[0] + traction_point[1] * traction_point[1] +
                            traction_point[2] * traction_point[2]));
  sums.set("negative_viscous_traction_integral", half(viscous_target));
  sums.set("viscous_traction_jump_integral", half(viscous_target));
  sums.set("viscous_traction_jump_sq",
           FE::Real{0.5} * (viscous_target[0] * viscous_target[0] + viscous_target[1] * viscous_target[1] +
                            viscous_target[2] * viscous_target[2]));
  // The prescribed-target residues of the constant pressure jump 3: the
  // pressure error and the composed stress residual are |3 - T|^2 over the
  // measure (T = 0 when no pressure target is declared); the viscous
  // traction equals its target.
  const auto& pressure_target = declaration.coefficients[Coefficient::prescribed_pressure_jump];
  const FE::Real pressure_miss =
      FE::Real{3.0} - (pressure_target.has_value() ? *FE::params::get<FE::Real>(*pressure_target) : FE::Real{0.0});
  if (pressure_target.has_value()) {
    sums.set("prescribed_pressure_jump_error_sq", FE::Real{0.5} * pressure_miss * pressure_miss);
  }
  if (pressure_target.has_value() || target.has_value()) {
    sums.set("prescribed_stress_jump_residual_sq", FE::Real{0.5} * pressure_miss * pressure_miss);
  }
  // Each phase at rest under the declared body force: the hydrostatic
  // residual is -rho b at every point, so its moment is 0 - (rho b) V (+0
  // without a body force).
  const auto body_force = *FE::params::get<FE::params::Vector3>(*declaration.coefficients[Coefficient::body_force]);
  for (const auto& side : declaration.evaluation->sides) {
    const auto density = *FE::params::get<FE::Real>(*declaration.coefficients[
        side == "negative" ? Coefficient::negative_density : Coefficient::positive_density]);
    const FE::Real volume{0.25};
    std::vector<FE::Real> residual(3u, FE::Real{0.0});
    FE::Real residual_squared{0.0};
    for (std::size_t k = 0u; k < 3u; ++k) {
      residual[k] = FE::Real{0.0} - density * body_force[k] * volume;
      residual_squared += (density * body_force[k]) * (density * body_force[k]) * volume;
    }
    sums.set(side + ".quadrature_point_count", std::uint64_t{3});
    sums.set(side + ".volume", volume);
    sums.set(side + ".hydrostatic_residual_integral", residual);
    sums.set(side + ".hydrostatic_residual_squared", residual_squared);
  }
  return two_fluid_group::finalize(declaration, std::move(sums), two_fluid_group::geometryRevision(declaration),
                                   FE::Real{0.1});
}

namespace ts = svmp::FE::timestepping;

/// The attempt of the stage metadata below: attempt 1 of step 1 from t = 0 to
/// 0.1 with dt = 0.1.
constexpr ts::test::IssuedAttempt kTwoFluidAttempt{
    .step = 1u, .attempt = 1u, .start = 0.0, .end = 0.1, .dt = 0.1};

/// @p level as the step participant certifies it on the test mesh: the live
/// stage stamp and the state and rate revisions 41 and 42.
FE::systems::OperatorStageMeasurementMetadata certifiedTwoFluidStage(
    FE::systems::OperatorStageMeasurementMetadata level) {
  level.expected_stage_geometry = FE::systems::OperatorStageGeometryMetadata{};
  level.state_revision = 41u;
  level.rate_revision = 42u;
  return level;
}

/// A level that carries no stencil and states the step @p step, the step
/// deltat_eff() takes at it (FE::systems::operatorStageEffectiveTimeStep).
FE::systems::OperatorStageMeasurementMetadata twoFluidLevelOfStep(FE::Real step) {
  FE::systems::OperatorStageMeasurementMetadata level;
  level.state_time = FE::Real{0.1};
  level.rate_stencil_time = step;
  return level;
}

/// The certified level the integrator issues under the options of @p scheme
/// for attempt @p attempt of step 1 from t = 0 to 0.1 with dt = 0.1.
FE::systems::OperatorStageMeasurementMetadata makeTwoFluidStageMetadata(
    std::uint64_t attempt = 1u,
    ts::SchemeKind scheme = ts::SchemeKind::BackwardEuler) {
  auto stage_attempt = kTwoFluidAttempt;
  stage_attempt.attempt = attempt;
  return certifiedTwoFluidStage(
      ts::test::issuedEndpointLevel(scheme, stage_attempt));
}

void bindAcceptedTwoFluidStageNumerics(
    FE::systems::FESystem& system,
    const two_fluid_group::Declaration& declaration,
    const two_fluid_group::Record& state);

TEST(IncompressibleTwoFluidModule,
     AcceptedStageAllowsTractionDifferenceWithinPhaseOperandRoundoff) {
  TwoFluidRegistrationFixture fixture;
  auto module = fixture.makeModule({});
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  constexpr FE::Real hydrostatic_traction = FE::Real{36297.0};
  const auto state = two_fluid_group::edited(
      makeAcceptedTwoFluidDiagnosticState(declarations.front()), [&](FE::RecordValues& values) {
        two_fluid_group::setComponent(values, "negative_traction_integral", 0, hydrostatic_traction);
        two_fluid_group::setComponent(values, "positive_traction_integral", 0,
                                      std::nextafter(hydrostatic_traction,
                                                     -std::numeric_limits<FE::Real>::infinity()));
        two_fluid_group::setComponent(values, "traction_jump_integral", 0, FE::Real{0.0});
      });
  const std::array states{state};

  EXPECT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));
}

// The transient interface penalty uses the effective time step of the stage
// rate, 1/|a_0| = gamma alpha_f dt / alpha_m under generalized-alpha.  At
// rho_inf = 0.5 the stage offset alpha_f dt is 25% larger, which recorded the
// transient Nitsche work 20% low.
TEST(IncompressibleTwoFluidModule,
     AcceptedStageTransientPenaltyUsesTheStageRateStencilTime) {
  constexpr FE::Real dt = FE::Real{0.1};
  constexpr FE::Real alpha_f = FE::Real{2.0} / FE::Real{3.0};
  constexpr FE::Real alpha_m = FE::Real{5.0} / FE::Real{6.0};
  constexpr FE::Real gamma = FE::Real{0.5} + alpha_m - alpha_f;
  auto metadata = certifiedTwoFluidStage(ts::test::issuedParameterLevel(
      {.alpha_m = alpha_m, .alpha_f = alpha_f, .gamma = gamma},
      kTwoFluidAttempt, alpha_f * dt, alpha_m * dt));
  EXPECT_NEAR(metadata.rate_stencil_time, gamma * alpha_f * dt / alpha_m,
              1.0e-15);
  EXPECT_NEAR(makeTwoFluidStageMetadata().rate_stencil_time, dt, 1.0e-15);

  const auto stage_with = [&](FE::Real effective_dt) {
    TwoFluidRegistrationFixture fixture;
    auto module = fixture.makeModule({});
    module.registerOn(fixture.system);
    fixture.system.setup({});
    const auto declarations =
        FE::level_set::twoSidedStageHistory(fixture.system)
            .declarations();
    EXPECT_EQ(declarations.size(), 1u);
    EXPECT_EQ(declarations.front().coefficients[two_fluid_group::Coefficient::include_transient_penalty],
              std::optional<FE::params::Value>(true));
    const auto state = two_fluid_group::edited(
        makeAcceptedTwoFluidDiagnosticState(declarations.front()),
        [&](FE::RecordValues& values) { values.set("transient_penalty_effective_dt", effective_dt); });
    const std::array states{state};
    try {
      FE::level_set::twoSidedStageHistory(fixture.system)
          .stage(metadata, states);
    } catch (const FE::InvalidArgumentException&) {
      return false;
    }
    return true;
  };
  EXPECT_TRUE(stage_with(gamma * alpha_f * dt / alpha_m));
  EXPECT_FALSE(stage_with(alpha_f * dt));

  // At alpha_f=3/4, alpha_m=1 for every step ratio. The actual gamma
  // distinguishes the rate stencil on a half step from its uniform-grid value.
  metadata = certifiedTwoFluidStage(ts::test::issuedParameterLevel(
      {.alpha_m = 1.0, .alpha_f = 0.75, .gamma = 0.8}, kTwoFluidAttempt,
      0.75 * dt, dt));
  EXPECT_TRUE(stage_with(0.6 * dt));
  EXPECT_FALSE(stage_with(0.5625 * dt));
}

// The prescribed-pressure-jump identity compares the directly accumulated
// residual with its expansion int dp^2 - 2 J int dp + J^2 |Gamma|, which
// cancels terms of size J^2.  A uniform jump 1024 + 2^-18 Pa against
// J = 1024 Pa has the residual 2^-36, and the expansion rounds to zero.
TEST(IncompressibleTwoFluidDiagnostics,
     AcceptsPrescribedPressureJumpIdentityWithinOperandScaledRoundoff) {
  constexpr FE::Real target = FE::Real{1024.0};
  const FE::Real jump = target + std::ldexp(FE::Real{1.0}, -18);
  using namespace two_fluid_group;
  const auto d = declaration(Coefficients{
      .dimension = 2,
      .negative_density = FE::Real{1000.0},
      .positive_density = FE::Real{1.0},
      .negative_viscosity = FE::Real{0.01},
      .positive_viscosity = FE::Real{0.001},
      .nitsche_gamma = FE::Real{24.0},
      .surface_tension = FE::Real{0.0},
      .include_transient_penalty = false,
      .prescribed_pressure_jump = target,
  });
  auto sums = zeroSums(d);
  sums.set("interface_quadrature_points", std::uint64_t{1});
  sums.set("interface_measure", FE::Real{1.0});
  sums.set("negative.quadrature_point_count", std::uint64_t{1});
  sums.set("negative.volume", FE::Real{0.5});
  sums.set("positive.quadrature_point_count", std::uint64_t{1});
  sums.set("positive.volume", FE::Real{0.5});
  sums.set("pressure_jump_integral", jump);
  sums.set("pressure_jump_sq", jump * jump);
  sums.set("prescribed_pressure_jump_error_sq", (jump - target) * (jump - target));
  // Zero traction against the prescribed stress jump -J n.
  sums.set("prescribed_stress_jump_residual_sq", target * target);

  EXPECT_EQ((jump - target) * (jump - target), std::ldexp(FE::Real{1.0}, -36));
  EXPECT_EQ(finalizeText(d, sums), "finalized");
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageRejectsMalformedPhasePressureAndHydrostaticMoments) {
  const auto expect_rejected = [](const auto& mutate) {
    TwoFluidRegistrationFixture fixture;
    auto module = fixture.makeModule({});
    module.registerOn(fixture.system);
    fixture.system.setup({});

    const auto declarations =
        FE::level_set::twoSidedStageHistory(fixture.system).declarations();
    ASSERT_EQ(declarations.size(), 1u);
    const auto state =
        two_fluid_group::edited(makeAcceptedTwoFluidDiagnosticState(declarations.front()), mutate);
    const std::array states{state};

    EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
                     makeTwoFluidStageMetadata(), states),
                 FE::InvalidArgumentException);
    EXPECT_TRUE(
        FE::level_set::twoSidedStageHistory(fixture.system).pending().empty());
  };

  expect_rejected([](FE::RecordValues& phase) {
    phase.set("negative.pressure_integral", std::numeric_limits<FE::Real>::quiet_NaN());
  });
  expect_rejected([](FE::RecordValues& phase) {
    phase.set("negative.pressure_integral", FE::Real{0.25});
    phase.set("negative.pressure_squared_integral", FE::Real{0.25});
    phase.set("negative.mean_pressure", FE::Real{0.0});
  });
  expect_rejected([](FE::RecordValues& phase) {
    two_fluid_group::setComponent(phase, "negative.pressure_gradient_integral", 0, FE::Real{1.0});
    two_fluid_group::setComponent(phase, "negative.hydrostatic_residual_integral", 0, FE::Real{0.0});
    phase.set("negative.hydrostatic_residual_squared", FE::Real{4.0});
  });
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageRejectsMalformedPhaseSpeedTelemetry) {
  const auto expect_rejected = [](const auto& mutate) {
    TwoFluidRegistrationFixture fixture;
    auto module = fixture.makeModule({});
    module.registerOn(fixture.system);
    fixture.system.setup({});

    const auto declarations =
        FE::level_set::twoSidedStageHistory(fixture.system).declarations();
    ASSERT_EQ(declarations.size(), 1u);
    const auto state =
        two_fluid_group::edited(makeAcceptedTwoFluidDiagnosticState(declarations.front()), mutate);
    const std::array states{state};

    EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
                     makeTwoFluidStageMetadata(), states),
                 FE::InvalidArgumentException);
    EXPECT_TRUE(
        FE::level_set::twoSidedStageHistory(fixture.system).pending().empty());
  };

  expect_rejected([](FE::RecordValues& phase) {
    two_fluid_group::setComponent(phase, "negative.mean_velocity", 0, std::numeric_limits<FE::Real>::quiet_NaN());
  });
  expect_rejected([](FE::RecordValues& phase) {
    phase.set("negative.maximum_quadrature_speed", FE::Real{-1.0});
  });
  expect_rejected([](FE::RecordValues& phase) {
    two_fluid_group::setComponent(phase, "negative.mean_velocity", 0, FE::Real{1.0});
    phase.set("negative.maximum_quadrature_speed", FE::Real{1.0});
  });
  expect_rejected([](FE::RecordValues& phase) {
    phase.set("negative.kinetic_energy", FE::Real{1.0});
    phase.set("negative.maximum_quadrature_speed", FE::Real{0.0});
  });
}

// The text a refused stage throws, and which text wins when several checks
// fail.  The interface checks (coverage, then the values; one text) run
// before the phase and prescribed-error checks (one text), and those before
// the two traction differences, which are checked component by component,
// each with a text of its own; the three prescribed-target residues run
// last, in their own order.
TEST(IncompressibleTwoFluidModule, StagingRefusalsKeepTheirTextsAndOrder) {
  const std::string prefix =
      "FESystem::stageTwoFluidAcceptedStageDiagnostics: ";
  const std::string interface_text =
      prefix +
      "supplied interface state violates its declaration, snapshot, raw "
      "identity, or applicability contract";
  const std::string phase_text =
      prefix + "supplied phase state or prescribed-target error is invalid";
  const std::string traction_text =
      prefix +
      "traction-jump integral does not equal the phase traction difference";
  const std::string viscous_text =
      prefix +
      "viscous-traction-jump integral does not equal the phase "
      "viscous-traction difference";
  const std::string pressure_target_text =
      prefix +
      "prescribed-pressure-jump error does not match its raw moments";
  const std::string viscous_target_text =
      prefix +
      "prescribed-viscous-traction-jump error does not match its raw "
      "moments";
  const std::string stress_target_text =
      prefix +
      "composed stress-jump residual does not match its raw moments";

  // The message staging refuses the edited state with, on a system with both
  // prescribed jumps (the targets of the record goldens); empty when it is
  // accepted.  A refused stage leaves nothing pending.
  const auto refusal = [](const auto& edit) {
    ns::IncompressibleTwoFluidOptions options;
    options.prescribed_pressure_jump = FE::Real{3.0};
    options.prescribed_viscous_traction_jump =
        std::array<FE::Real, 3>{{0.0, 2.0, 0.0}};
    TwoFluidRegistrationFixture fixture;
    auto module = fixture.makeModule(std::move(options));
    module.registerOn(fixture.system);
    fixture.system.setup({});
    auto records = FE::level_set::twoSidedStageHistory(fixture.system);
    auto state = makeAcceptedTwoFluidDiagnosticState(
        records.declarations().front());
    auto values = two_fluid_group::valuesOf(state);
    edit(values, state.geometry_revision);
    state = two_fluid_group::withValues(state, values);
    const std::array states{state};
    try {
      records.stage(
          makeTwoFluidStageMetadata(), states);
    } catch (const FE::InvalidArgumentException& error) {
      EXPECT_TRUE(records.pending().empty());
      return error.message();
    }
    return std::string{};
  };

  EXPECT_EQ(refusal([](FE::RecordValues&, auto&) {}), "");
  // A value identity of the interface and one of a phase: the interface text.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("velocity_jump_sq", FE::Real{1.0});
              s.set("negative.mean_pressure", FE::Real{5.0});
            }),
            interface_text);
  // A coverage failure (the source) with a value identity: one text.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto& revision) {
              revision.source_id = "another_source";
              s.set("mean_pressure_jump", FE::Real{7.0});
            }),
            interface_text);
  // A phase identity alone, on either phase.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("negative.mean_pressure", FE::Real{5.0});
            }),
            phase_text);
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("positive.mass", FE::Real{1.0});
            }),
            phase_text);
  // A negative prescribed error: the phase text, before its residue.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("prescribed_pressure_jump_error_sq", FE::Real{-1.0});
            }),
            phase_text);
  // The traction difference fails at component 1 and the viscous one at
  // component 0: the component decides, so the viscous text.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              two_fluid_group::addToComponent(s, "negative_traction_integral", 1, FE::Real{1.0});
              two_fluid_group::addToComponent(s, "negative_viscous_traction_integral", 0, FE::Real{1.0});
            }),
            viscous_text);
  // Both fail at component 0: the traction text.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              two_fluid_group::addToComponent(s, "negative_traction_integral", 0, FE::Real{1.0});
              two_fluid_group::addToComponent(s, "negative_viscous_traction_integral", 0, FE::Real{1.0});
            }),
            traction_text);
  // Each prescribed-target residue alone, then all three.
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("prescribed_pressure_jump_error_sq", FE::Real{0.25});
            }),
            pressure_target_text);
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("prescribed_viscous_traction_jump_error_sq", FE::Real{0.25});
            }),
            viscous_target_text);
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("prescribed_stress_jump_residual_sq", FE::Real{0.25});
            }),
            stress_target_text);
  EXPECT_EQ(refusal([](FE::RecordValues& s, auto&) {
              s.set("prescribed_pressure_jump_error_sq", FE::Real{0.25});
              s.set("prescribed_viscous_traction_jump_error_sq", FE::Real{0.25});
              s.set("prescribed_stress_jump_residual_sq", FE::Real{0.25});
            }),
            pressure_target_text);
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageHistoryDiscardsRejectsAndReplaysExactly) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  options.prescribed_pressure_jump = FE::Real{3.0};
  options.prescribed_viscous_traction_jump =
      std::array<FE::Real, 3>{{0.0, 2.0, 0.0}};
  auto module = fixture.makeModule(std::move(options));
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const auto state = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array states{state};

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));
  EXPECT_EQ(FE::level_set::twoSidedStageHistory(fixture.system).pending().size(),
            1u);
  EXPECT_TRUE(FE::level_set::twoSidedStageHistory(fixture.system).history().empty());
  FE::level_set::twoSidedStageHistory(fixture.system).discardPending();
  EXPECT_TRUE(
      FE::level_set::twoSidedStageHistory(fixture.system).pending().empty());

  auto wrong_source = state;
  wrong_source.geometry_revision.source_id = "field:999";
  const std::array wrong_source_states{wrong_source};
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
                   makeTwoFluidStageMetadata(), wrong_source_states),
               FE::InvalidArgumentException);
  EXPECT_TRUE(
      FE::level_set::twoSidedStageHistory(fixture.system).pending().empty());

  auto stale_local_mesh = state;
  stale_local_mesh.local_mesh_revision.mesh_geometry_revision = 1u;
  const std::array stale_local_mesh_states{stale_local_mesh};
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
                   makeTwoFluidStageMetadata(), stale_local_mesh_states),
               FE::InvalidArgumentException);
  EXPECT_TRUE(
      FE::level_set::twoSidedStageHistory(fixture.system).pending().empty());

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));
  ASSERT_NO_THROW(bindAcceptedTwoFluidStageNumerics(
      fixture.system, declarations.front(), state));
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
      1u, FE::Real{0.1}, FE::Real{0.1}));
  ASSERT_EQ(FE::level_set::twoSidedStageHistory(fixture.system).history().size(),
            1u);
  const auto accepted = two_fluid_group::valuesOf(
      FE::level_set::twoSidedStageHistory(fixture.system).history().front());
  EXPECT_DOUBLE_EQ(two_fluid_group::real(accepted, "mean_pressure_jump"), FE::Real{3.0});
  EXPECT_TRUE(two_fluid_group::present(accepted, "prescribed_pressure_jump_error_sq"));
  EXPECT_TRUE(two_fluid_group::present(accepted, "prescribed_viscous_traction_jump_error_sq"));

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));
  ASSERT_NO_THROW(bindAcceptedTwoFluidStageNumerics(
      fixture.system, declarations.front(), state));
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
      1u, FE::Real{0.1}, FE::Real{0.1}));
  EXPECT_EQ(FE::level_set::twoSidedStageHistory(fixture.system).history().size(),
            1u);

  const auto changed = two_fluid_group::edited(
      state, [](FE::RecordValues& values) { values.set("surface_energy_work", FE::Real{1.0}); });
  const std::array changed_states{changed};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), changed_states));
  ASSERT_NO_THROW(bindAcceptedTwoFluidStageNumerics(
      fixture.system, declarations.front(), changed));
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
                   1u, FE::Real{0.1}, FE::Real{0.1}),
               FE::InvalidArgumentException);
  FE::level_set::twoSidedStageHistory(fixture.system).discardPending();
  EXPECT_EQ(FE::level_set::twoSidedStageHistory(fixture.system).history().size(),
            1u);
}

TEST(IncompressibleTwoFluidModule,
     RequiredMomentumReconciliationBindsBeforeAcceptedHistoryCommit) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  options.require_conservative_phase_momentum_reconciliation = true;
  auto module = fixture.makeModule(std::move(options));
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  EXPECT_NE(declarations.front().switches & two_fluid_group::kAudit, 0u);
  const auto raw = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array raw_states{raw};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), raw_states));
  ASSERT_NO_THROW(bindAcceptedTwoFluidStageNumerics(
      fixture.system, declarations.front(), raw));
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
                   1u, FE::Real{0.1}, FE::Real{0.1}),
               FE::InvalidArgumentException);
  // The reconciliation's raw side: the group at the endpoint before
  // maintenance (here the staged state and its revision).
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system)
                      .stagePreMaintenanceEndpoint(raw_states, 41u));

  const auto corrected = two_fluid_group::onSnapshot(raw, 8u, 92u);
  const auto valid = FE::level_set::auditPhaseIntegral(
      declarations.front().interface.interface_marker,
      FE::level_set::twoSidedPhaseIntegralState(raw, /*algebraic_revision=*/41u),
      FE::level_set::twoSidedPhaseIntegralState(corrected, /*algebraic_revision=*/43u),
      FE::Real{1.0e-10},
      svmp::Physics::formulations::navier_stokes::twoFluidPhaseIntegralAuditTexts);

  auto wrong_revision = valid;
  wrong_revision.raw_algebraic_revision = 99u;
  const std::array wrong_revision_records{wrong_revision};
  EXPECT_THROW(
      FE::level_set::twoSidedStageHistory(fixture.system).bindPhaseIntegralAudits(
          wrong_revision_records),
      FE::InvalidArgumentException);
  ASSERT_EQ(
      FE::level_set::twoSidedStageHistory(fixture.system).pending().size(), 1u);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .phase_integral_audit.has_value());

  const auto changed = two_fluid_group::edited(corrected, [](FE::RecordValues& values) {
    two_fluid_group::setComponent(values, "negative.momentum", 0, FE::Real{1.0});
    values.set("negative.kinetic_energy", FE::Real{1.0});
  });
  const auto failed = FE::level_set::auditPhaseIntegral(
      declarations.front().interface.interface_marker,
      FE::level_set::twoSidedPhaseIntegralState(raw, 41u),
      FE::level_set::twoSidedPhaseIntegralState(changed, 43u),
      FE::Real{1.0e-10},
      svmp::Physics::formulations::navier_stokes::twoFluidPhaseIntegralAuditTexts);
  ASSERT_FALSE(failed.satisfied);
  const std::array failed_records{failed};
  EXPECT_THROW(
      FE::level_set::twoSidedStageHistory(fixture.system).bindPhaseIntegralAudits(
          failed_records),
      FE::InvalidArgumentException);

  const std::array valid_records{valid};
  ASSERT_NO_THROW(
      FE::level_set::twoSidedStageHistory(fixture.system).bindPhaseIntegralAudits(
          valid_records));
  ASSERT_TRUE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                  .front()
                  .phase_integral_audit.has_value());
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
      1u, FE::Real{0.1}, FE::Real{0.1}));
  const auto history =
      FE::level_set::twoSidedStageHistory(fixture.system).history();
  ASSERT_EQ(history.size(), 1u);
  ASSERT_TRUE(history.front().phase_integral_audit.has_value());
  const auto& accepted = *history.front().phase_integral_audit;
  EXPECT_EQ(accepted.interface_marker, valid.interface_marker);
  EXPECT_EQ(accepted.raw_algebraic_revision,
            valid.raw_algebraic_revision);
  EXPECT_EQ(accepted.corrected_algebraic_revision,
            valid.corrected_algebraic_revision);
  EXPECT_EQ(accepted.relative_tolerance, valid.relative_tolerance);
  EXPECT_EQ(accepted.sides[0], valid.sides[0]);
  EXPECT_EQ(accepted.sides[1], valid.sides[1]);
}

std::array<FE::constraints::SmallCutAggregationRefreshReport, 4>
makeTwoFluidAcceptedStageAggregationReports(
    const two_fluid_group::Declaration& declaration,
    const two_fluid_group::Record& state) {
  const auto make_report = [&](FE::FieldId field,
                               FE::geometry::CutIntegrationSide side,
                               std::size_t candidate_vertices) {
    FE::constraints::SmallCutAggregationRefreshReport report;
    report.field = field;
    report.active_side = side;
    report.interface_marker = declaration.interface.interface_marker;
    report.geometry_identity.kind = FE::constraints::
        SmallCutAggregationGeometryIdentityKind::
            AuthoritativeLevelSetSnapshot;
    report.geometry_identity.available = true;
    report.geometry_identity.communicator_fingerprint_consensus_validated =
        true;
    report.geometry_identity.source_id = state.geometry_revision.source_id;
    report.geometry_identity.domain_id = state.geometry_revision.domain_id;
    report.geometry_identity.interface_marker =
        state.geometry_revision.interface_marker;
    report.geometry_identity.isovalue = state.geometry_revision.isovalue;
    report.geometry_identity.source_layout_revision =
        state.geometry_revision.source_layout_revision;
    report.geometry_identity.source_value_revision =
        state.geometry_revision.source_value_revision;
    report.geometry_identity.quadrature_policy_key =
        state.geometry_revision.quadrature_policy_key;
    report.geometry_identity.snapshot_revision_key =
        state.geometry_revision.snapshot_revision_key;
    report.geometry_identity.distributed_mesh_geometry_revision =
        state.geometry_revision.mesh_geometry_revision;
    report.geometry_identity.distributed_mesh_topology_revision =
        state.geometry_revision.mesh_topology_revision;
    report.geometry_identity.distributed_ownership_revision =
        state.geometry_revision.ownership_revision;
    report.geometry_identity.distributed_numbering_revision =
        state.geometry_revision.numbering_revision;
    report.geometry_identity.canonical_fingerprint = 700u;
    report.summary.canonical_feature_class_fingerprint = 800u + field;
    report.summary.canonical_slave_set_fingerprint = 900u + field;
    report.summary.maximum_root_path_length = 4u;
    report.summary.maximum_observed_root_path = 2u;
    report.summary.maximum_reference_extrapolation_distance = FE::Real{1.5};
    report.summary.maximum_observed_reference_extrapolation = FE::Real{0.25};
    report.summary.maximum_absolute_coefficient = FE::Real{8.0};
    report.summary.maximum_observed_absolute_coefficient = FE::Real{1.25};
    report.summary.maximum_row_l1_norm = FE::Real{12.0};
    report.summary.maximum_observed_row_l1_norm = FE::Real{2.0};
    report.summary.canonical_candidate_vertices = candidate_vertices;
    report.summary.canonical_rooted_candidate_vertices = candidate_vertices;
    report.summary.canonical_owned_aggregate_dofs = candidate_vertices + 1u;
    report.summary.canonical_active_feature_count = 1u;
    report.summary.canonical_rooted_active_feature_count = 1u;
    return report;
  };

  return {
      make_report(declaration.fields[ns::TwoFluidStageSlot::negative_velocity].requirement.field,
                  FE::geometry::CutIntegrationSide::Negative,
                  2u),
      make_report(declaration.fields[ns::TwoFluidStageSlot::negative_pressure].requirement.field,
                  FE::geometry::CutIntegrationSide::Negative,
                  3u),
      make_report(declaration.fields[ns::TwoFluidStageSlot::positive_velocity].requirement.field,
                  FE::geometry::CutIntegrationSide::Positive,
                  5u),
      make_report(declaration.fields[ns::TwoFluidStageSlot::positive_pressure].requirement.field,
                  FE::geometry::CutIntegrationSide::Positive,
                  7u),
  };
}

FE::timestepping::AcceptedSolveTelemetry
convergedSolveTelemetry() {
  return FE::timestepping::AcceptedSolveTelemetry{
      .nonlinear =
          FE::timestepping::AcceptedNonlinearSolveTelemetry{
              .converged = true,
              .iterations = 3,
              .outer_iterations = 1,
              .inner_iterations_total = 3,
              .initial_residual_norm = FE::Real{2.0},
              .final_residual_norm = FE::Real{1.0e-9},
              .reason = "converged",
          },
      .linear =
          FE::timestepping::AcceptedLinearSolveTelemetry{
              .converged = true,
              .numerical_breakdown = false,
              .iterations = 17,
              .initial_residual_norm = FE::Real{1.0},
              .final_residual_norm = FE::Real{2.0e-10},
              .relative_residual = FE::Real{2.0e-10},
              .blockschur_outer_iterations = 6,
              .blockschur_primary_solve_calls = 6,
              .blockschur_primary_iterations = 12,
              .blockschur_schur_solve_calls = 6,
              .blockschur_schur_iterations = 9,
              .reason = "relative residual target reached",
          },
  };
}

void bindAcceptedTwoFluidStageNumerics(
    FE::systems::FESystem& system,
    const two_fluid_group::Declaration& declaration,
    const two_fluid_group::Record& state) {
  const auto reports =
      makeTwoFluidAcceptedStageAggregationReports(declaration, state);
  FE::level_set::twoSidedStageHistory(system).bindSolveEvidence(
      convergedSolveTelemetry(), reports);
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageNumericsRequireCanonicalPhaseCoverageBeforeCommit) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleTwoFluidOptions options;
  options.pressure_gradient_penalty = FE::Real{2.5};
  auto module = fixture.makeModule(std::move(options));
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  EXPECT_NE(declarations.front().switches & two_fluid_group::kEvidence, 0u);
  EXPECT_EQ(declarations.front().coefficients[two_fluid_group::Coefficient::pressure_stabilization_coefficient],
            std::optional<FE::params::Value>(FE::Real{2.5}));
  const auto state = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array states{state};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));

  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
                   1u, FE::Real{0.1}, FE::Real{0.1}),
               FE::InvalidArgumentException);
  ASSERT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  const auto solve = convergedSolveTelemetry();
  auto reports = makeTwoFluidAcceptedStageAggregationReports(
      declarations.front(), state);
  auto mismatched = reports;
  mismatched.back().geometry_identity.snapshot_revision_key += 1u;
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   solve, mismatched),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
      solve, reports));
  const auto pending =
      FE::level_set::twoSidedStageHistory(fixture.system).pending();
  ASSERT_EQ(pending.size(), 1u);
  ASSERT_TRUE(pending.front().solve_evidence.has_value());
  const auto& numerics = *pending.front().solve_evidence;
  EXPECT_EQ(numerics.solve, solve);
  // Each side's evidence holds its slots' aggregation evidence in slot order:
  // the velocity's, then the pressure's.
  EXPECT_EQ(numerics.sides[0].side,
            FE::geometry::CutIntegrationSide::Negative);
  EXPECT_EQ(numerics.sides[1].side,
            FE::geometry::CutIntegrationSide::Positive);
  EXPECT_EQ(numerics.sides[0].aggregation[0]
                .summary.canonical_candidate_vertices,
            2u);
  EXPECT_EQ(numerics.sides[1].aggregation[1]
                .summary.canonical_candidate_vertices,
            7u);
  EXPECT_EQ(numerics.sides[0].stabilization.coefficient,
            FE::Real{2.5});
  EXPECT_EQ(numerics.sides[0].linear_scope,
            FE::level_set::SideSolveScope::SharedCoupledSolve);
  EXPECT_FALSE(numerics.sides[0].linear_iterations.has_value());
  EXPECT_EQ(numerics.sides[0].linear_reason,
            "not_individually_resolved_by_shared_coupled_backend");
  EXPECT_EQ(numerics.sides[0].nonlinear_scope,
            FE::level_set::SideSolveScope::SharedCoupledSolve);
  EXPECT_FALSE(numerics.sides[0].nonlinear_iterations.has_value());
  EXPECT_EQ(numerics.sides[0].nonlinear_reason,
            "not_individually_resolved_by_shared_coupled_backend");
  EXPECT_FALSE(numerics.sides[0].stabilization
                   .accepted_stage_work.has_value());
  EXPECT_EQ(numerics.sides[0].stabilization.work_reason,
            "not_separately_resolved_by_coupled_operator");

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
      1u, FE::Real{0.1}, FE::Real{0.1}));
  const auto history =
      FE::level_set::twoSidedStageHistory(fixture.system).history();
  ASSERT_EQ(history.size(), 1u);
  ASSERT_TRUE(history.front().solve_evidence.has_value());
  EXPECT_EQ(history.front().solve_evidence->solve.linear.iterations, 17);
  EXPECT_EQ(history.front().solve_evidence->sides[1].aggregation[1]
                .summary.canonical_owned_aggregate_dofs,
            8u);
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageNumericsRejectInvalidOrDuplicateEvidenceTransactionally) {
  TwoFluidRegistrationFixture fixture;
  auto module = fixture.makeModule();
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const auto state = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array states{state};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));

  const auto solve = convergedSolveTelemetry();
  const auto reports = makeTwoFluidAcceptedStageAggregationReports(
      declarations.front(), state);
  const std::array missing{reports[0], reports[1], reports[2]};
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   solve, missing),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  auto invalid_solve = solve;
  invalid_solve.linear.final_residual_norm =
      std::numeric_limits<FE::Real>::infinity();
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   invalid_solve, reports),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  auto unattempted_solve = solve;
  unattempted_solve.linear.attempted = false;
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   unattempted_solve, reports),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  auto wrong_side = reports;
  wrong_side.front().active_side =
      FE::geometry::CutIntegrationSide::Positive;
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   solve, wrong_side),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  auto violated_guard = reports;
  violated_guard.front().summary.maximum_observed_root_path =
      violated_guard.front().summary.maximum_root_path_length + 1u;
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   solve, violated_guard),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  auto exhausted_search = reports;
  exhausted_search.front().summary.root_path_guard_rejections = 1u;
  auto records = FE::level_set::twoSidedStageHistory(fixture.system);
  EXPECT_THROW(records.bindSolveEvidence(solve, exhausted_search),
               FE::InvalidArgumentException);
  EXPECT_FALSE(records.pending().front().solve_evidence.has_value());

  auto stale_transition = reports;
  auto& transition =
      stale_transition.front().canonical_topology_transition.emplace();
  transition.geometry_identity_before =
      stale_transition.front().geometry_identity;
  transition.geometry_identity_after =
      stale_transition.front().geometry_identity;
  transition.geometry_identity_after.snapshot_revision_key += 1u;
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   solve, stale_transition),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  std::vector<FE::constraints::SmallCutAggregationRefreshReport> duplicate(
      reports.begin(), reports.end());
  duplicate.push_back(reports.front());
  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   solve, duplicate),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());

  std::vector<FE::constraints::SmallCutAggregationRefreshReport> complete(
      reports.begin(), reports.end());
  auto unrelated = reports.front();
  unrelated.interface_marker += 100;
  complete.push_back(std::move(unrelated));
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
      solve, complete));
  EXPECT_TRUE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                  .front()
                  .solve_evidence.has_value());
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageNumericsRejectSameInterfaceUnexpectedFieldTransactionally) {
  TwoFluidRegistrationFixture fixture;
  auto module = fixture.makeModule();
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const auto state = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array states{state};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));

  const auto baseline_reports = makeTwoFluidAcceptedStageAggregationReports(
      declarations.front(), state);
  std::vector<FE::constraints::SmallCutAggregationRefreshReport> reports(
      baseline_reports.begin(), baseline_reports.end());
  auto unexpected = reports.front();
  unexpected.field = declarations.front().interface.level_set_field;
  reports.push_back(std::move(unexpected));

  EXPECT_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
                   convergedSolveTelemetry(), reports),
               FE::InvalidArgumentException);
  EXPECT_FALSE(FE::level_set::twoSidedStageHistory(fixture.system).pending()
                   .front()
                   .solve_evidence.has_value());
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageNumericsAdmitExactEntryConvergenceWithoutLinearSolve) {
  TwoFluidRegistrationFixture fixture;
  auto module = fixture.makeModule();
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const auto state = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array states{state};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));

  const auto reports = makeTwoFluidAcceptedStageAggregationReports(
      declarations.front(), state);
  const FE::timestepping::AcceptedSolveTelemetry solve{
      .nonlinear =
          FE::timestepping::AcceptedNonlinearSolveTelemetry{
              .converged = true,
              .outer_iterations = 1,
              .reason = "entry state satisfies nonlinear tolerances",
          },
      .linear =
          FE::timestepping::AcceptedLinearSolveTelemetry{
              .attempted = false,
              .converged = true,
              .reason =
                  "not required: entry state satisfies nonlinear tolerances",
          },
  };

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
      solve, reports));
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).commitAccepted(
      1u, FE::Real{0.1}, FE::Real{0.1}));

  const auto history =
      FE::level_set::twoSidedStageHistory(fixture.system).history();
  ASSERT_EQ(history.size(), 1u);
  ASSERT_TRUE(history.front().solve_evidence.has_value());
  EXPECT_FALSE(history.front().solve_evidence->solve.linear.attempted);
  EXPECT_EQ(history.front().solve_evidence->solve.linear.iterations, 0);
}

TEST(IncompressibleTwoFluidModule,
     AcceptedStageNumericsAdmitCanonicalGeneratedPublicationIdentity) {
  TwoFluidRegistrationFixture fixture;
  auto module = fixture.makeModule();
  module.registerOn(fixture.system);
  fixture.system.setup({});

  const auto declarations =
      FE::level_set::twoSidedStageHistory(fixture.system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const auto state = makeAcceptedTwoFluidDiagnosticState(declarations.front());
  const std::array states{state};
  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).stage(
      makeTwoFluidStageMetadata(), states));

  auto reports = makeTwoFluidAcceptedStageAggregationReports(
      declarations.front(), state);
  std::uint64_t local_ordinal = 1u;
  for (auto& report : reports) {
    report.geometry_identity.kind = FE::constraints::
        SmallCutAggregationGeometryIdentityKind::
            GeneratedPublicationSource;
    report.geometry_identity.snapshot_revision_key = 0u;
    report.geometry_identity.distributed_mesh_geometry_revision = 0u;
    report.geometry_identity.distributed_mesh_topology_revision = 0u;
    report.geometry_identity.distributed_ownership_revision = 0u;
    report.geometry_identity.distributed_numbering_revision = 0u;
    report.local_lineage.successful_publication_ordinal = local_ordinal++;
    report.local_lineage.mesh_geometry_revision = 100u + local_ordinal;
  }

  ASSERT_NO_THROW(FE::level_set::twoSidedStageHistory(fixture.system).bindSolveEvidence(
      convergedSolveTelemetry(), reports));
  const auto pending =
      FE::level_set::twoSidedStageHistory(fixture.system).pending();
  ASSERT_TRUE(pending.front().solve_evidence.has_value());
  EXPECT_EQ(pending.front()
                .solve_evidence->sides[0].aggregation[0]
                .geometry_identity.kind,
            FE::constraints::SmallCutAggregationGeometryIdentityKind::
                GeneratedPublicationSource);
  EXPECT_EQ(pending.front()
                .solve_evidence->sides[1].aggregation[1]
                .geometry_identity.snapshot_revision_key,
            0u);
}

TEST(IncompressibleTwoFluidModule,
     MissingLevelSetFailsBeforePhaseFieldsOrOperatorAreAdded) {
  auto mesh =
      std::make_shared<FE::forms::test::SingleTriangleMeshAccess>();
  auto scalar_space =
      std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
  auto velocity_space =
      std::make_shared<FE::spaces::ProductSpace>(scalar_space, 2);
  FE::systems::FESystem system(mesh);
  ns::IncompressibleNavierStokesVMSModule module(
      velocity_space, scalar_space, velocity_space, scalar_space);

  EXPECT_THROW(module.registerOn(system), std::invalid_argument);
  EXPECT_EQ(system.findFieldByName("u_negative"), FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("p_negative"), FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("u_positive"), FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("p_positive"), FE::INVALID_FIELD_ID);
  EXPECT_FALSE(system.hasOperator("equations"));
  EXPECT_FALSE(module.effectiveConfigurationArtifact().has_value());
}

TEST(IncompressibleTwoFluidModule,
     RejectsSpacesOutsideAffineSimplexEnvelopeBeforeMutation) {
  auto mesh =
      std::make_shared<FE::forms::test::SingleTriangleMeshAccess>();
  auto scalar_space =
      std::make_shared<FE::spaces::H1Space>(FE::ElementType::Quad4, 1);
  auto velocity_space =
      std::make_shared<FE::spaces::ProductSpace>(scalar_space, 2);
  FE::systems::FESystem system(mesh);
  (void)system.addField(FE::systems::FieldSpec{
      .name = "level_set",
      .space = scalar_space,
      .components = 1,
      .source_kind = FE::systems::FieldSourceKind::PrescribedData,
  });
  ns::IncompressibleNavierStokesVMSModule module(
      velocity_space, scalar_space, velocity_space, scalar_space);

  EXPECT_THROW(module.registerOn(system), std::invalid_argument);
  EXPECT_EQ(system.findFieldByName("u_negative"), FE::INVALID_FIELD_ID);
  EXPECT_EQ(system.findFieldByName("u_positive"), FE::INVALID_FIELD_ID);
  EXPECT_FALSE(system.hasOperator("equations"));
}

TEST(IncompressibleTwoFluidModule,
     InternalPhaseRoleRejectsExteriorTractionBeforeMutation) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleNavierStokesVMSOptions options;
  options.velocity_field_name = "phase_velocity";
  options.pressure_field_name = "phase_pressure";
  ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary interface;
  interface.role =
      ns::FreeSurfaceBoundaryRole::InternalMaterialInterfaceVolume;
  interface.implementation =
      ns::FreeSurfaceImplementation::UnfittedLevelSet;
  interface.interface_marker = 481;
  interface.level_set_field_name = "level_set";
  interface.generated_interface_domain_id = "invalid_internal_phase";
  interface.active_domain =
      ns::FreeSurfaceActiveDomain::LevelSetNegative;
  interface.external_pressure = FE::Real{1.0};
  interface.surface_tension = FE::Real{0.0};
  interface.normal_kinematic_policy =
      ns::FreeSurfaceNormalKinematicPolicy::None;
  interface.tangential_mesh_policy =
      ns::FreeSurfaceTangentialMeshPolicy::Free;
  options.free_surface.push_back(std::move(interface));
  ns::IncompressibleNavierStokesVMSModule module(
      fixture.velocity_space, fixture.scalar_space, std::move(options));

  EXPECT_THROW(module.registerOn(fixture.system), std::invalid_argument);
  EXPECT_EQ(fixture.system.findFieldByName("phase_velocity"),
            FE::INVALID_FIELD_ID);
  EXPECT_EQ(fixture.system.findFieldByName("phase_pressure"),
            FE::INVALID_FIELD_ID);
  EXPECT_FALSE(fixture.system.hasOperator("equations"));
}

TEST(IncompressibleTwoFluidModule,
     InternalPhaseRoleSerializesVolumeOnlyOwnership) {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleNavierStokesVMSOptions options;
  options.velocity_field_name = "phase_velocity";
  options.pressure_field_name = "phase_pressure";
  options.enable_convection = false;
  ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary interface;
  interface.role =
      ns::FreeSurfaceBoundaryRole::InternalMaterialInterfaceVolume;
  interface.implementation =
      ns::FreeSurfaceImplementation::UnfittedLevelSet;
  interface.interface_marker = 482;
  interface.level_set_field_name = "level_set";
  interface.generated_interface_domain_id = "valid_internal_phase";
  interface.active_domain =
      ns::FreeSurfaceActiveDomain::LevelSetNegative;
  interface.external_pressure = FE::Real{0.0};
  interface.surface_tension = FE::Real{0.0};
  interface.normal_kinematic_policy =
      ns::FreeSurfaceNormalKinematicPolicy::None;
  interface.tangential_mesh_policy =
      ns::FreeSurfaceTangentialMeshPolicy::Free;
  interface.cut_cell_stabilization.enabled = true;
  interface.small_cut_aggregation = true;
  options.free_surface.push_back(std::move(interface));
  ns::IncompressibleNavierStokesVMSModule module(
      fixture.velocity_space, fixture.scalar_space, std::move(options));

  ASSERT_NO_THROW(module.registerOn(fixture.system));
  const auto artifact = module.effectiveConfigurationArtifact();
  ASSERT_TRUE(artifact.has_value());
  EXPECT_NE(
      artifact->json.find(
          "\"capability_label\":\"internal_material_interface_phase_volume\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"role\":\"InternalMaterialInterfaceVolume\""),
      std::string::npos);
  EXPECT_NE(
      artifact->json.find(
          "\"surface_tension_form_effective\":\"NotApplicableInternalVolume\""),
      std::string::npos);
  EXPECT_FALSE(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(fixture.system)).externalWorkCoverage().has_value());
  EXPECT_TRUE(svmp::FE::level_set::functionalGroupHistory(std::as_const(fixture.system)).residualWork().empty());
  EXPECT_TRUE(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(fixture.system)).declarations().empty());
}

// ---------------------------------------------------------------------------
// The accepted two-fluid interface record (map entry R1.9), as the record
// store prints it when it publishes the pending group of an accepted step,
// and the replay identity of the published words.  Whole-line byte goldens
// of the production store: stage, bind the solve numerics (and the momentum
// reconciliation when declared), commit.
// ---------------------------------------------------------------------------

/// A registered and set-up two-fluid system, staged, bound and committed as
/// the two-fluid step participant does.
struct InterfaceRecordRun {
  TwoFluidRegistrationFixture fixture;
  ns::IncompressibleNavierStokesVMSModule module;

  explicit InterfaceRecordRun(ns::IncompressibleTwoFluidOptions options)
      : module(fixture.makeModule(std::move(options))) {
    module.registerOn(fixture.system);
    fixture.system.setup({});
  }

  [[nodiscard]] FE::level_set::TwoSidedStageHistory records() {
    return FE::level_set::twoSidedStageHistory(fixture.system);
  }
  [[nodiscard]] two_fluid_group::Declaration
  declaration() {
    return records().declarations().front();
  }
  [[nodiscard]] two_fluid_group::Record state() {
    return makeAcceptedTwoFluidDiagnosticState(declaration());
  }

  /// Stages @p state at @p metadata, then binds @p solve with the
  /// aggregation evidence of @p state, and @p reconciliation when given
  /// (its raw side @p state at the endpoint before maintenance).
  void stage(const FE::systems::OperatorStageMeasurementMetadata& metadata,
             const two_fluid_group::Record& state,
             const std::optional<FE::level_set::PhaseIntegralAudit>&
                 reconciliation = std::nullopt,
             const FE::timestepping::AcceptedSolveTelemetry& solve =
                 convergedSolveTelemetry()) {
    const std::array states{state};
    records().stage(metadata, states);
    if (reconciliation.has_value()) {
      records().stagePreMaintenanceEndpoint(
          states, reconciliation->raw_algebraic_revision);
      const std::array reconciliations{*reconciliation};
      records().bindPhaseIntegralAudits(reconciliations);
    }
    records().bindSolveEvidence(
        solve, makeTwoFluidAcceptedStageAggregationReports(declaration(),
                                                           state));
  }

  /// The lines the commit of step 1 at t = 0.1, dt = 0.1 prints, then the
  /// console line after it, from the default console precision.
  [[nodiscard]] std::vector<std::string> commitLines() {
    return FE::test::capturedLogLinesAfterPrecisionChange(
        [&] {
          records().commitAccepted(
              1u, FE::Real{0.1}, FE::Real{0.1});
        },
        FE::test::kDefaultConsolePrecision);
  }
};

/// The operator stage of a first-order generalized-alpha attempt of step 1
/// from t = 0 with dt = 0.1 at rho_inf = 1/2 (alpha_f = 2/3, alpha_m = 5/6,
/// gamma = 1/2 + alpha_m - alpha_f): the state at alpha_f dt, the rate at
/// alpha_m dt.
FE::systems::OperatorStageMeasurementMetadata
makeGeneralizedAlphaTwoFluidStageMetadata(std::uint64_t attempt) {
  constexpr FE::Real dt = FE::Real{0.1};
  constexpr FE::Real alpha_f = FE::Real{2.0} / FE::Real{3.0};
  constexpr FE::Real alpha_m = FE::Real{5.0} / FE::Real{6.0};
  auto stage_attempt = kTwoFluidAttempt;
  stage_attempt.attempt = attempt;
  return certifiedTwoFluidStage(ts::test::issuedParameterLevel(
      {.alpha_m = alpha_m,
       .alpha_f = alpha_f,
       .gamma = FE::Real{0.5} + alpha_m - alpha_f},
      stage_attempt, alpha_f * dt, alpha_m * dt));
}

/// The reconciliation of @p raw against a corrected snapshot (revision 92)
/// with the same moments: raw algebraic revision 41 (the stage's state
/// revision), corrected 43, tolerance 1e-10.
FE::level_set::PhaseIntegralAudit
makeUnchangedTwoFluidMomentumReconciliation(
    const two_fluid_group::Record& raw,
    std::uint64_t corrected_algebraic_revision = 43u) {
  const auto corrected = two_fluid_group::onSnapshot(raw, 8u, 92u);
  return FE::level_set::auditPhaseIntegral(
      raw.declaration.interface.interface_marker,
      FE::level_set::twoSidedPhaseIntegralState(raw, /*algebraic_revision=*/41u),
      FE::level_set::twoSidedPhaseIntegralState(corrected, corrected_algebraic_revision),
      FE::Real{1.0e-10},
      svmp::Physics::formulations::navier_stokes::twoFluidPhaseIntegralAuditTexts);
}

// Each conditional group of the record both ways: the prescribed jumps
// (case A yes; B, C no), the momentum reconciliation (B yes), the transient
// penalty's effective time step (A, C yes; B not_applicable), and the three
// scheme names a stage carries (BackwardEuler, DG0, generalized-alpha with
// its stage time).  The solve numerics are always applicable: the module
// always declares them.  The record leaves the console precision alone.
TEST(IncompressibleTwoFluidModule, AcceptedInterfaceRecordKeepsItsBytes) {
  {
    ns::IncompressibleTwoFluidOptions options;
    options.prescribed_pressure_jump = FE::Real{3.0};
    options.prescribed_viscous_traction_jump =
        std::array<FE::Real, 3>{{0.0, 2.0, 0.0}};
    InterfaceRecordRun run(std::move(options));
    ASSERT_NO_THROW(run.stage(makeTwoFluidStageMetadata(), run.state()));
    const auto lines = run.commitLines();
    EXPECT_EQ(lines, (std::vector<std::string>{
        "[INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics "
        "diagnostic=two_fluid_interface_history semantics=operator_stage scheme='BackwardEuler' "
        "accepted_step=1 attempt=1 state_time=0.1 interface_marker=1529715 snapshot_revision=91 "
        "transient_penalty_effective_dt=0.1 interface_quadrature_points=2 interface_measure=0.5 "
        "interface_normal_integral_0=0.5 interface_normal_integral_1=0 interface_normal_integral_2=0 "
        "velocity_jump_sq=0 velocity_jump_normal_sq=0 velocity_jump_tangential_sq=0 "
        "negative_normal_flux=0.25 positive_normal_flux=0.25 normal_flux_jump=0 negative_mass_flux=250 "
        "positive_mass_flux=0.25 mean_pressure_jump=3 pressure_jump_sq=4.5 pressure_jump_integral=1.5 "
        "traction_jump_sq=6.5 traction_jump_normal_integral=-1.5 negative_traction_integral_0=-1.5 "
        "negative_traction_integral_1=1 negative_traction_integral_2=0 positive_traction_integral_0=0 "
        "positive_traction_integral_1=0 positive_traction_integral_2=0 traction_jump_integral_0=-1.5 "
        "traction_jump_integral_1=1 traction_jump_integral_2=0 viscous_traction_jump_sq=2 "
        "negative_viscous_traction_integral_0=0 negative_viscous_traction_integral_1=1 "
        "negative_viscous_traction_integral_2=0 positive_viscous_traction_integral_0=0 "
        "positive_viscous_traction_integral_1=0 positive_viscous_traction_integral_2=0 "
        "viscous_traction_jump_integral_0=0 viscous_traction_jump_integral_1=1 "
        "viscous_traction_jump_integral_2=0 surface_energy_work=0 nitsche_consistency_work=0 "
        "nitsche_adjoint_work=0 nitsche_penalty_work=0 negative_phase_quadrature_points=3 "
        "negative_density=1000 negative_volume=0.25 negative_mass=250 negative_momentum_0=0 "
        "negative_momentum_1=0 negative_momentum_2=0 negative_mean_velocity_0=0 "
        "negative_mean_velocity_1=0 negative_mean_velocity_2=0 negative_maximum_quadrature_speed=0 "
        "negative_kinetic_energy=0 negative_pressure_integral=0 negative_mean_pressure=0 "
        "negative_pressure_squared_integral=0 negative_pressure_gradient_integral_0=0 "
        "negative_pressure_gradient_integral_1=0 negative_pressure_gradient_integral_2=0 "
        "negative_body_force_density_integral_0=0 negative_body_force_density_integral_1=0 "
        "negative_body_force_density_integral_2=0 negative_hydrostatic_residual_integral_0=0 "
        "negative_hydrostatic_residual_integral_1=0 negative_hydrostatic_residual_integral_2=0 "
        "negative_hydrostatic_residual_sq=0 positive_phase_quadrature_points=3 positive_density=1 "
        "positive_volume=0.25 positive_mass=0.25 positive_momentum_0=0 positive_momentum_1=0 "
        "positive_momentum_2=0 positive_mean_velocity_0=0 positive_mean_velocity_1=0 "
        "positive_mean_velocity_2=0 positive_maximum_quadrature_speed=0 positive_kinetic_energy=0 "
        "positive_pressure_integral=0 positive_mean_pressure=0 positive_pressure_squared_integral=0 "
        "positive_pressure_gradient_integral_0=0 positive_pressure_gradient_integral_1=0 "
        "positive_pressure_gradient_integral_2=0 positive_body_force_density_integral_0=0 "
        "positive_body_force_density_integral_1=0 positive_body_force_density_integral_2=0 "
        "positive_hydrostatic_residual_integral_0=0 positive_hydrostatic_residual_integral_1=0 "
        "positive_hydrostatic_residual_integral_2=0 positive_hydrostatic_residual_sq=0 "
        "prescribed_pressure_jump_applicable=true prescribed_pressure_jump_target=3 "
        "prescribed_pressure_jump_error_sq=0 prescribed_viscous_traction_jump_applicable=true "
        "prescribed_viscous_traction_jump_target_0=0 prescribed_viscous_traction_jump_target_1=2 "
        "prescribed_viscous_traction_jump_target_2=0 prescribed_viscous_traction_jump_error_sq=0 "
        "prescribed_stress_jump_residual_applicable=true prescribed_stress_jump_residual_sq=0 "
        "momentum_reconciliation_applicable=false accepted_stage_numerics_applicable=true "
        "nonlinear_converged=true nonlinear_iterations=3 nonlinear_initial_residual_norm=2 "
        "nonlinear_final_residual_norm=1e-09 nonlinear_reason='converged' linear_converged=true "
        "linear_iterations=17 linear_relative_residual=2e-10 linear_reason='relative residual target "
        "reached' blockschur_outer_iterations=6 negative_velocity_aggregate_dofs=3 "
        "negative_pressure_aggregate_dofs=4 positive_velocity_aggregate_dofs=6 "
        "positive_pressure_aggregate_dofs=8 pressure_stabilization_work=unavailable "
        "phase_iteration_scope=shared_coupled_solve",
        FE::test::kConsoleLineAtDefaultPrecision,
    }));
  }
  {
    ns::IncompressibleTwoFluidOptions options;
    options.include_transient_interface_penalty = false;
    options.require_conservative_phase_momentum_reconciliation = true;
    InterfaceRecordRun run(std::move(options));
    const auto state = run.state();
    const auto metadata = makeTwoFluidStageMetadata(1u, ts::SchemeKind::DG0);
    ASSERT_NO_THROW(run.stage(
        metadata, state, makeUnchangedTwoFluidMomentumReconciliation(state)));
    const auto lines = run.commitLines();
    EXPECT_EQ(lines, (std::vector<std::string>{
        "[INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics "
        "diagnostic=two_fluid_interface_history semantics=operator_stage scheme='DG0' accepted_step=1 "
        "attempt=1 state_time=0.1 interface_marker=1529715 snapshot_revision=91 "
        "transient_penalty_effective_dt=not_applicable interface_quadrature_points=2 "
        "interface_measure=0.5 interface_normal_integral_0=0.5 interface_normal_integral_1=0 "
        "interface_normal_integral_2=0 velocity_jump_sq=0 velocity_jump_normal_sq=0 "
        "velocity_jump_tangential_sq=0 negative_normal_flux=0.25 positive_normal_flux=0.25 "
        "normal_flux_jump=0 negative_mass_flux=250 positive_mass_flux=0.25 mean_pressure_jump=3 "
        "pressure_jump_sq=4.5 pressure_jump_integral=1.5 traction_jump_sq=4.5 "
        "traction_jump_normal_integral=-1.5 negative_traction_integral_0=-1.5 "
        "negative_traction_integral_1=0 negative_traction_integral_2=0 positive_traction_integral_0=0 "
        "positive_traction_integral_1=0 positive_traction_integral_2=0 traction_jump_integral_0=-1.5 "
        "traction_jump_integral_1=0 traction_jump_integral_2=0 viscous_traction_jump_sq=0 "
        "negative_viscous_traction_integral_0=0 negative_viscous_traction_integral_1=0 "
        "negative_viscous_traction_integral_2=0 positive_viscous_traction_integral_0=0 "
        "positive_viscous_traction_integral_1=0 positive_viscous_traction_integral_2=0 "
        "viscous_traction_jump_integral_0=0 viscous_traction_jump_integral_1=0 "
        "viscous_traction_jump_integral_2=0 surface_energy_work=0 nitsche_consistency_work=0 "
        "nitsche_adjoint_work=0 nitsche_penalty_work=0 negative_phase_quadrature_points=3 "
        "negative_density=1000 negative_volume=0.25 negative_mass=250 negative_momentum_0=0 "
        "negative_momentum_1=0 negative_momentum_2=0 negative_mean_velocity_0=0 "
        "negative_mean_velocity_1=0 negative_mean_velocity_2=0 negative_maximum_quadrature_speed=0 "
        "negative_kinetic_energy=0 negative_pressure_integral=0 negative_mean_pressure=0 "
        "negative_pressure_squared_integral=0 negative_pressure_gradient_integral_0=0 "
        "negative_pressure_gradient_integral_1=0 negative_pressure_gradient_integral_2=0 "
        "negative_body_force_density_integral_0=0 negative_body_force_density_integral_1=0 "
        "negative_body_force_density_integral_2=0 negative_hydrostatic_residual_integral_0=0 "
        "negative_hydrostatic_residual_integral_1=0 negative_hydrostatic_residual_integral_2=0 "
        "negative_hydrostatic_residual_sq=0 positive_phase_quadrature_points=3 positive_density=1 "
        "positive_volume=0.25 positive_mass=0.25 positive_momentum_0=0 positive_momentum_1=0 "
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
        "corrected_snapshot_revision=92 raw_algebraic_revision=41 corrected_algebraic_revision=43 "
        "momentum_relative_tolerance=1e-10 velocity_update_applied=false negative_momentum_delta_norm=0 "
        "negative_allowed_momentum_delta=0 positive_momentum_delta_norm=0 "
        "positive_allowed_momentum_delta=0 momentum_reconciliation_satisfied=true "
        "accepted_stage_numerics_applicable=true nonlinear_converged=true nonlinear_iterations=3 "
        "nonlinear_initial_residual_norm=2 nonlinear_final_residual_norm=1e-09 "
        "nonlinear_reason='converged' linear_converged=true linear_iterations=17 "
        "linear_relative_residual=2e-10 linear_reason='relative residual target reached' "
        "blockschur_outer_iterations=6 negative_velocity_aggregate_dofs=3 "
        "negative_pressure_aggregate_dofs=4 positive_velocity_aggregate_dofs=6 "
        "positive_pressure_aggregate_dofs=8 pressure_stabilization_work=unavailable "
        "phase_iteration_scope=shared_coupled_solve",
        FE::test::kConsoleLineAtDefaultPrecision,
    }));
  }
  {
    InterfaceRecordRun run({});
    const auto metadata = makeGeneralizedAlphaTwoFluidStageMetadata(2u);
    // The stencil time of this stage's rate (staging checks it against the
    // level's rate_stencil_time).
    const auto state = two_fluid_group::edited(run.state(), [](FE::RecordValues& values) {
      values.set("transient_penalty_effective_dt", FE::Real{0.053333333333333344});
    });
    ASSERT_NO_THROW(run.stage(metadata, state));
    const auto lines = run.commitLines();
    EXPECT_EQ(lines, (std::vector<std::string>{
        "[INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics "
        "diagnostic=two_fluid_interface_history semantics=operator_stage "
        "scheme='GeneralizedAlphaFirstOrder' accepted_step=1 attempt=2 state_time=0.06666666666666667 "
        "interface_marker=1529715 snapshot_revision=91 "
        "transient_penalty_effective_dt=0.053333333333333344 interface_quadrature_points=2 "
        "interface_measure=0.5 interface_normal_integral_0=0.5 interface_normal_integral_1=0 "
        "interface_normal_integral_2=0 velocity_jump_sq=0 velocity_jump_normal_sq=0 "
        "velocity_jump_tangential_sq=0 negative_normal_flux=0.25 positive_normal_flux=0.25 "
        "normal_flux_jump=0 negative_mass_flux=250 positive_mass_flux=0.25 mean_pressure_jump=3 "
        "pressure_jump_sq=4.5 pressure_jump_integral=1.5 traction_jump_sq=4.5 "
        "traction_jump_normal_integral=-1.5 negative_traction_integral_0=-1.5 "
        "negative_traction_integral_1=0 negative_traction_integral_2=0 positive_traction_integral_0=0 "
        "positive_traction_integral_1=0 positive_traction_integral_2=0 traction_jump_integral_0=-1.5 "
        "traction_jump_integral_1=0 traction_jump_integral_2=0 viscous_traction_jump_sq=0 "
        "negative_viscous_traction_integral_0=0 negative_viscous_traction_integral_1=0 "
        "negative_viscous_traction_integral_2=0 positive_viscous_traction_integral_0=0 "
        "positive_viscous_traction_integral_1=0 positive_viscous_traction_integral_2=0 "
        "viscous_traction_jump_integral_0=0 viscous_traction_jump_integral_1=0 "
        "viscous_traction_jump_integral_2=0 surface_energy_work=0 nitsche_consistency_work=0 "
        "nitsche_adjoint_work=0 nitsche_penalty_work=0 negative_phase_quadrature_points=3 "
        "negative_density=1000 negative_volume=0.25 negative_mass=250 negative_momentum_0=0 "
        "negative_momentum_1=0 negative_momentum_2=0 negative_mean_velocity_0=0 "
        "negative_mean_velocity_1=0 negative_mean_velocity_2=0 negative_maximum_quadrature_speed=0 "
        "negative_kinetic_energy=0 negative_pressure_integral=0 negative_mean_pressure=0 "
        "negative_pressure_squared_integral=0 negative_pressure_gradient_integral_0=0 "
        "negative_pressure_gradient_integral_1=0 negative_pressure_gradient_integral_2=0 "
        "negative_body_force_density_integral_0=0 negative_body_force_density_integral_1=0 "
        "negative_body_force_density_integral_2=0 negative_hydrostatic_residual_integral_0=0 "
        "negative_hydrostatic_residual_integral_1=0 negative_hydrostatic_residual_integral_2=0 "
        "negative_hydrostatic_residual_sq=0 positive_phase_quadrature_points=3 positive_density=1 "
        "positive_volume=0.25 positive_mass=0.25 positive_momentum_0=0 positive_momentum_1=0 "
        "positive_momentum_2=0 positive_mean_velocity_0=0 positive_mean_velocity_1=0 "
        "positive_mean_velocity_2=0 positive_maximum_quadrature_speed=0 positive_kinetic_energy=0 "
        "positive_pressure_integral=0 positive_mean_pressure=0 positive_pressure_squared_integral=0 "
        "positive_pressure_gradient_integral_0=0 positive_pressure_gradient_integral_1=0 "
        "positive_pressure_gradient_integral_2=0 positive_body_force_density_integral_0=0 "
        "positive_body_force_density_integral_1=0 positive_body_force_density_integral_2=0 "
        "positive_hydrostatic_residual_integral_0=0 positive_hydrostatic_residual_integral_1=0 "
        "positive_hydrostatic_residual_integral_2=0 positive_hydrostatic_residual_sq=0 "
        "prescribed_pressure_jump_applicable=false prescribed_viscous_traction_jump_applicable=false "
        "prescribed_stress_jump_residual_applicable=false momentum_reconciliation_applicable=false "
        "accepted_stage_numerics_applicable=true nonlinear_converged=true nonlinear_iterations=3 "
        "nonlinear_initial_residual_norm=2 nonlinear_final_residual_norm=1e-09 "
        "nonlinear_reason='converged' linear_converged=true linear_iterations=17 "
        "linear_relative_residual=2e-10 linear_reason='relative residual target reached' "
        "blockschur_outer_iterations=6 negative_velocity_aggregate_dofs=3 "
        "negative_pressure_aggregate_dofs=4 positive_velocity_aggregate_dofs=6 "
        "positive_pressure_aggregate_dofs=8 pressure_stabilization_work=unavailable "
        "phase_iteration_scope=shared_coupled_solve",
        FE::test::kConsoleLineAtDefaultPrecision,
    }));
  }
}

// The store prints only on a publication: not when it stages, binds or
// discards an attempt, not on an identical replay of the accepted step, and
// not when a replay with different words is refused (history unchanged).
TEST(IncompressibleTwoFluidModule, UnpublishedInterfaceRecordsPrintNothing) {
  InterfaceRecordRun run({});
  const auto state = run.state();
  // Nothing but the console line after the action, at the default precision.
  const auto silent = [](auto&& action) {
    return FE::test::capturedLogLinesAfterPrecisionChange(
               action, FE::test::kDefaultConsolePrecision) ==
           std::vector<std::string>{FE::test::kConsoleLineAtDefaultPrecision};
  };

  EXPECT_TRUE(silent([&] {
    run.stage(makeTwoFluidStageMetadata(), state);
    run.records().discardPending();
  }));
  EXPECT_TRUE(run.records().pending().empty());
  EXPECT_TRUE(run.records().history().empty());

  ASSERT_NO_THROW(run.stage(makeTwoFluidStageMetadata(), state));
  const auto published = run.commitLines();
  ASSERT_EQ(published.size(), 2u);
  EXPECT_EQ(published.front().rfind(
                "[INFO] TwoFluidStageRecords: accepted two-fluid interface "
                "diagnostics diagnostic=two_fluid_interface_history "
                "semantics=operator_stage scheme='BackwardEuler' "
                "accepted_step=1 attempt=1 state_time=0.1 ",
                0),
            0u);
  EXPECT_EQ(published.back(), FE::test::kConsoleLineAtDefaultPrecision);
  ASSERT_EQ(run.records().history().size(), 1u);

  EXPECT_TRUE(silent([&] {
    run.stage(makeTwoFluidStageMetadata(), state);
    run.records().commitAccepted(
        1u, FE::Real{0.1}, FE::Real{0.1});
  }));
  EXPECT_TRUE(run.records().pending().empty());
  EXPECT_EQ(run.records().history().size(), 1u);

  const auto changed = two_fluid_group::edited(
      state, [](FE::RecordValues& values) { values.set("surface_energy_work", FE::Real{1.0}); });
  ASSERT_NO_THROW(run.stage(makeTwoFluidStageMetadata(), changed));
  EXPECT_TRUE(silent([&] {
    EXPECT_THROW(run.records().commitAccepted(
                     1u, FE::Real{0.1}, FE::Real{0.1}),
                 FE::InvalidArgumentException);
  }));
  run.records().discardPending();
  EXPECT_EQ(run.records().history().size(), 1u);
}

// Every field of the accepted interface record from a value of its own: no
// two fields of the line print the same value, but for the three out-of-plane
// components a two-dimensional declaration holds at zero (the body-force
// moments of both phases and the viscous-traction target).  Every
// conditional group prints.  The state satisfies every staging identity; its
// derived values are computed as staging computes them.
TEST(IncompressibleTwoFluidModule,
     AcceptedInterfaceRecordPrintsEachFieldFromItsOwnValue) {
  ns::IncompressibleTwoFluidOptions options;
  options.negative_phase.density = FE::Real{6.5};
  options.positive_phase.density = FE::Real{0.75};
  options.body_force = {FE::Real{0.375}, FE::Real{-2.25}, FE::Real{0.0}};
  options.prescribed_pressure_jump = FE::Real{1.25};
  options.prescribed_viscous_traction_jump =
      std::array<FE::Real, 3>{{0.625, -1.75, 0.0}};
  options.require_conservative_phase_momentum_reconciliation = true;
  InterfaceRecordRun run(std::move(options));
  const auto declaration = run.declaration();

  // Every value of the record, each set by name over a record of the
  // declaration.
  FE::RecordValues s = two_fluid_group::valuesOf(makeAcceptedTwoFluidDiagnosticState(declaration));
  s.set("snapshot_revision", std::uint64_t{91});
  // The rate's stencil time of the stage below.
  s.set("transient_penalty_effective_dt", FE::Real{0.053333333333333344});
  s.set("interface_quadrature_points", std::uint64_t{5});
  s.set("interface_measure", FE::Real{0.6875});
  s.set("interface_normal_integral", std::vector<FE::Real>{0.40625, -0.21875, 0.09375});
  s.set("velocity_jump_normal_sq", FE::Real{0.1875});
  s.set("velocity_jump_tangential_sq", FE::Real{0.34375});
  s.set("velocity_jump_sq", FE::Real{0.1875} + FE::Real{0.34375});
  s.set("negative_normal_flux", FE::Real{0.3125});
  s.set("positive_normal_flux", FE::Real{0.078125});
  s.set("normal_flux_jump", FE::Real{0.3125} - FE::Real{0.078125});
  s.set("negative_mass_flux", FE::Real{6.5} * FE::Real{0.3125});
  s.set("positive_mass_flux", FE::Real{0.75} * FE::Real{0.078125});
  s.set("pressure_jump_integral", FE::Real{1.65625});
  s.set("mean_pressure_jump", FE::Real{1.65625} / FE::Real{0.6875});
  s.set("pressure_jump_sq", FE::Real{4.375});
  const std::array<FE::Real, 3> negative_traction{{-1.15625, 0.84375, 0.296875}};
  const std::array<FE::Real, 3> positive_traction{{0.1484375, -0.265625, 0.0546875}};
  const std::array<FE::Real, 3> negative_viscous_traction{{0.46875, -1.03125, 0.171875}};
  const std::array<FE::Real, 3> positive_viscous_traction{{0.0390625, 0.1171875, -0.0234375}};
  std::array<FE::Real, 3> traction_jump{};
  std::array<FE::Real, 3> viscous_traction_jump{};
  for (std::size_t k = 0u; k < 3u; ++k) {
    traction_jump[k] = negative_traction[k] - positive_traction[k];
    viscous_traction_jump[k] = negative_viscous_traction[k] - positive_viscous_traction[k];
  }
  s.set("negative_traction_integral", negative_traction);
  s.set("positive_traction_integral", positive_traction);
  s.set("traction_jump_integral", traction_jump);
  s.set("negative_viscous_traction_integral", negative_viscous_traction);
  s.set("positive_viscous_traction_integral", positive_viscous_traction);
  s.set("viscous_traction_jump_integral", viscous_traction_jump);
  s.set("traction_jump_normal_integral", FE::Real{-0.90625});
  s.set("traction_jump_sq", FE::Real{4.625});
  s.set("viscous_traction_jump_sq", FE::Real{2.3125});
  s.set("surface_energy_work", FE::Real{-0.359375});
  s.set("nitsche_consistency_work", FE::Real{0.890625});
  s.set("nitsche_adjoint_work", FE::Real{-0.0703125});
  s.set("nitsche_penalty_work", FE::Real{0.01953125});
  // The three prescribed-target residues of the values above.
  s.set("prescribed_pressure_jump_error_sq", FE::Real{1.30859375});
  s.set("prescribed_viscous_traction_jump_error_sq", FE::Real{0.1298828125});
  s.set("prescribed_stress_jump_residual_sq", FE::Real{9.7294921875});
  const auto body_force = *FE::params::get<FE::params::Vector3>(
      *declaration.coefficients[two_fluid_group::Coefficient::body_force]);
  const auto set_phase = [&](const std::string& phase,
                             std::uint64_t quadrature_points, FE::Real density,
                             FE::Real volume,
                             std::array<FE::Real, 3> mean_velocity,
                             FE::Real speed, FE::Real kinetic_energy,
                             FE::Real pressure_integral,
                             FE::Real pressure_squared_integral,
                             std::array<FE::Real, 3> pressure_gradient,
                             FE::Real hydrostatic_residual_squared) {
    s.set(phase + ".quadrature_point_count", quadrature_points);
    s.set(phase + ".density", density);
    s.set(phase + ".volume", volume);
    s.set(phase + ".mass", density * volume);
    s.set(phase + ".mean_velocity", mean_velocity);
    s.set(phase + ".maximum_quadrature_speed", speed);
    s.set(phase + ".kinetic_energy", kinetic_energy);
    s.set(phase + ".pressure_integral", pressure_integral);
    s.set(phase + ".mean_pressure", pressure_integral / volume);
    s.set(phase + ".pressure_squared_integral", pressure_squared_integral);
    s.set(phase + ".pressure_gradient_integral", pressure_gradient);
    std::array<FE::Real, 3> momentum{};
    std::array<FE::Real, 3> body_force_density_integral{};
    std::array<FE::Real, 3> hydrostatic_residual_integral{};
    for (std::size_t k = 0u; k < 3u; ++k) {
      momentum[k] = density * volume * mean_velocity[k];
      body_force_density_integral[k] = density * body_force[k] * volume;
      hydrostatic_residual_integral[k] = pressure_gradient[k] - body_force_density_integral[k];
    }
    // One ulp away from the gradient moment it would otherwise equal (the
    // identity holds within its tolerance).
    hydrostatic_residual_integral[2] =
        std::nextafter(hydrostatic_residual_integral[2], std::numeric_limits<FE::Real>::infinity());
    s.set(phase + ".momentum", momentum);
    s.set(phase + ".body_force_density_integral", body_force_density_integral);
    s.set(phase + ".hydrostatic_residual_integral", hydrostatic_residual_integral);
    s.set(phase + ".hydrostatic_residual_squared", hydrostatic_residual_squared);
  };
  set_phase("negative", 7u,
            FE::Real{6.5}, FE::Real{0.15625}, {{0.28125, -0.140625, 0.046875}},
            FE::Real{0.4375}, FE::Real{0.0712890625}, FE::Real{-0.484375},
            FE::Real{1.59375}, {{0.5625, -1.3125, 0.203125}}, FE::Real{6.875});
  set_phase("positive", 11u,
            FE::Real{0.75}, FE::Real{0.546875},
            {{-0.6640625, 0.2578125, -0.1015625}}, FE::Real{0.8125},
            FE::Real{0.1279296875}, FE::Real{0.3046875}, FE::Real{0.2265625},
            {{-0.0947265625, 0.4609375, -0.0625}}, FE::Real{3.8125});
  const auto state = two_fluid_group::withValues(makeAcceptedTwoFluidDiagnosticState(declaration), s);

  // A reconciliation whose corrected momenta differ from the raw ones, by a
  // different amount in each phase.
  const auto corrected =
      two_fluid_group::edited(two_fluid_group::onSnapshot(state, 8u, 92u), [](FE::RecordValues& values) {
        two_fluid_group::addToComponent(values, "negative.momentum", 0, FE::Real{0.0859375});
        two_fluid_group::addToComponent(values, "positive.momentum", 1, -FE::Real{0.03515625});
      });
  const auto reconciliation = FE::level_set::auditPhaseIntegral(
      declaration.interface.interface_marker,
      FE::level_set::twoSidedPhaseIntegralState(state, /*algebraic_revision=*/41u),
      FE::level_set::twoSidedPhaseIntegralState(corrected, /*algebraic_revision=*/43u),
      FE::Real{0.375},
      svmp::Physics::formulations::navier_stokes::twoFluidPhaseIntegralAuditTexts);

  auto solve = convergedSolveTelemetry();
  solve.nonlinear.iterations = 13;
  solve.nonlinear.initial_residual_norm = FE::Real{2.5};
  solve.nonlinear.final_residual_norm = FE::Real{3.0e-9};
  solve.linear.iterations = 19;
  solve.linear.relative_residual = FE::Real{4.0e-10};
  solve.linear.blockschur_outer_iterations = 9;

  ASSERT_NO_THROW(run.stage(makeGeneralizedAlphaTwoFluidStageMetadata(2u),
                            state, reconciliation, solve));
  EXPECT_EQ(run.commitLines(), (std::vector<std::string>{
        "[INFO] TwoFluidStageRecords: accepted two-fluid interface diagnostics "
        "diagnostic=two_fluid_interface_history semantics=operator_stage "
        "scheme='GeneralizedAlphaFirstOrder' accepted_step=1 attempt=2 state_time=0.06666666666666667 "
        "interface_marker=1529715 snapshot_revision=91 "
        "transient_penalty_effective_dt=0.053333333333333344 interface_quadrature_points=5 "
        "interface_measure=0.6875 interface_normal_integral_0=0.40625 "
        "interface_normal_integral_1=-0.21875 interface_normal_integral_2=0.09375 "
        "velocity_jump_sq=0.53125 velocity_jump_normal_sq=0.1875 velocity_jump_tangential_sq=0.34375 "
        "negative_normal_flux=0.3125 positive_normal_flux=0.078125 normal_flux_jump=0.234375 "
        "negative_mass_flux=2.03125 positive_mass_flux=0.05859375 "
        "mean_pressure_jump=2.409090909090909 pressure_jump_sq=4.375 pressure_jump_integral=1.65625 "
        "traction_jump_sq=4.625 traction_jump_normal_integral=-0.90625 "
        "negative_traction_integral_0=-1.15625 negative_traction_integral_1=0.84375 "
        "negative_traction_integral_2=0.296875 positive_traction_integral_0=0.1484375 "
        "positive_traction_integral_1=-0.265625 positive_traction_integral_2=0.0546875 "
        "traction_jump_integral_0=-1.3046875 traction_jump_integral_1=1.109375 "
        "traction_jump_integral_2=0.2421875 viscous_traction_jump_sq=2.3125 "
        "negative_viscous_traction_integral_0=0.46875 negative_viscous_traction_integral_1=-1.03125 "
        "negative_viscous_traction_integral_2=0.171875 positive_viscous_traction_integral_0=0.0390625 "
        "positive_viscous_traction_integral_1=0.1171875 "
        "positive_viscous_traction_integral_2=-0.0234375 viscous_traction_jump_integral_0=0.4296875 "
        "viscous_traction_jump_integral_1=-1.1484375 viscous_traction_jump_integral_2=0.1953125 "
        "surface_energy_work=-0.359375 nitsche_consistency_work=0.890625 "
        "nitsche_adjoint_work=-0.0703125 nitsche_penalty_work=0.01953125 "
        "negative_phase_quadrature_points=7 negative_density=6.5 negative_volume=0.15625 "
        "negative_mass=1.015625 negative_momentum_0=0.28564453125 negative_momentum_1=-0.142822265625 "
        "negative_momentum_2=0.047607421875 negative_mean_velocity_0=0.28125 "
        "negative_mean_velocity_1=-0.140625 negative_mean_velocity_2=0.046875 "
        "negative_maximum_quadrature_speed=0.4375 negative_kinetic_energy=0.0712890625 "
        "negative_pressure_integral=-0.484375 negative_mean_pressure=-3.1 "
        "negative_pressure_squared_integral=1.59375 negative_pressure_gradient_integral_0=0.5625 "
        "negative_pressure_gradient_integral_1=-1.3125 negative_pressure_gradient_integral_2=0.203125 "
        "negative_body_force_density_integral_0=0.380859375 "
        "negative_body_force_density_integral_1=-2.28515625 negative_body_force_density_integral_2=0 "
        "negative_hydrostatic_residual_integral_0=0.181640625 "
        "negative_hydrostatic_residual_integral_1=0.97265625 "
        "negative_hydrostatic_residual_integral_2=0.20312500000000003 "
        "negative_hydrostatic_residual_sq=6.875 positive_phase_quadrature_points=11 "
        "positive_density=0.75 positive_volume=0.546875 positive_mass=0.41015625 "
        "positive_momentum_0=-0.272369384765625 positive_momentum_1=0.105743408203125 "
        "positive_momentum_2=-0.041656494140625 positive_mean_velocity_0=-0.6640625 "
        "positive_mean_velocity_1=0.2578125 positive_mean_velocity_2=-0.1015625 "
        "positive_maximum_quadrature_speed=0.8125 positive_kinetic_energy=0.1279296875 "
        "positive_pressure_integral=0.3046875 positive_mean_pressure=0.5571428571428572 "
        "positive_pressure_squared_integral=0.2265625 "
        "positive_pressure_gradient_integral_0=-0.0947265625 "
        "positive_pressure_gradient_integral_1=0.4609375 "
        "positive_pressure_gradient_integral_2=-0.0625 "
        "positive_body_force_density_integral_0=0.15380859375 "
        "positive_body_force_density_integral_1=-0.9228515625 "
        "positive_body_force_density_integral_2=0 "
        "positive_hydrostatic_residual_integral_0=-0.24853515625 "
        "positive_hydrostatic_residual_integral_1=1.3837890625 "
        "positive_hydrostatic_residual_integral_2=-0.06249999999999999 "
        "positive_hydrostatic_residual_sq=3.8125 prescribed_pressure_jump_applicable=true "
        "prescribed_pressure_jump_target=1.25 prescribed_pressure_jump_error_sq=1.30859375 "
        "prescribed_viscous_traction_jump_applicable=true "
        "prescribed_viscous_traction_jump_target_0=0.625 "
        "prescribed_viscous_traction_jump_target_1=-1.75 prescribed_viscous_traction_jump_target_2=0 "
        "prescribed_viscous_traction_jump_error_sq=0.1298828125 "
        "prescribed_stress_jump_residual_applicable=true "
        "prescribed_stress_jump_residual_sq=9.7294921875 momentum_reconciliation_applicable=true "
        "corrected_snapshot_revision=92 raw_algebraic_revision=41 corrected_algebraic_revision=43 "
        "momentum_relative_tolerance=0.375 velocity_update_applied=false "
        "negative_momentum_delta_norm=0.0859375 negative_allowed_momentum_delta=0.1666259765625 "
        "positive_momentum_delta_norm=0.03515625 positive_allowed_momentum_delta=0.124969482421875 "
        "momentum_reconciliation_satisfied=true accepted_stage_numerics_applicable=true "
        "nonlinear_converged=true nonlinear_iterations=13 nonlinear_initial_residual_norm=2.5 "
        "nonlinear_final_residual_norm=3e-09 nonlinear_reason='converged' linear_converged=true "
        "linear_iterations=19 linear_relative_residual=4e-10 linear_reason='relative residual target "
        "reached' blockschur_outer_iterations=9 negative_velocity_aggregate_dofs=3 "
        "negative_pressure_aggregate_dofs=4 positive_velocity_aggregate_dofs=6 "
        "positive_pressure_aggregate_dofs=8 pressure_stabilization_work=unavailable "
        "phase_iteration_scope=shared_coupled_solve",
        FE::test::kConsoleLineAtDefaultPrecision,
    }));
}

// The words a published record is identified by (the two-fluid consensus
// tokens).  A replay of an accepted step publishes nothing when its words
// equal the accepted record's, and is refused when any word differs.  This
// pins which words take part, group by group, and not their order or
// encoding: the stage's attempt, its state revision and its rate revision,
// the geometry revision, a raw moment, the solve numerics, the aggregation
// evidence, the momentum reconciliation; the rank-local lineage of the
// aggregation evidence is not a word.  The stage's state revision is checked
// on a run without the momentum reconciliation: a bound reconciliation
// carries that revision as its raw algebraic revision, a word of its own, so
// with one the row could not show that the stage's word refuses the replay.
TEST(IncompressibleTwoFluidModule,
     AcceptedStageReplayAgreesOnlyOnIdenticalRecordWords) {
  struct Row {
    const char* name;
    bool agrees;
    std::function<void(FE::systems::OperatorStageMeasurementMetadata&,
                       two_fluid_group::Record&,
                       FE::timestepping::AcceptedSolveTelemetry&,
                       std::uint64_t&)>
        edit;
    std::function<void(std::array<
                       FE::constraints::SmallCutAggregationRefreshReport,
                       4>&)>
        edit_reports{};
    bool reconciled{true};
  };
  const std::vector<Row> rows{
      {"identical", true, [](auto&, auto&, auto&, auto&) {}},
      {"attempt", false,
       [](auto& metadata, auto&, auto&, auto&) {
         metadata.prospective_attempt = 2u;
       }},
      {"identical_unreconciled", true, [](auto&, auto&, auto&, auto&) {},
       {}, /*reconciled=*/false},
      {"state_revision", false,
       [](auto& metadata, auto&, auto&, auto&) {
         metadata.state_revision = 44u;
       },
       {}, /*reconciled=*/false},
      {"rate_revision", false,
       [](auto& metadata, auto&, auto&, auto&) {
         metadata.rate_revision = 52u;
       }},
      {"geometry_source_value_revision", false,
       [](auto&, auto& state, auto&, auto&) {
         state.geometry_revision.source_value_revision = 9u;
       }},
      {"raw_moment", false,
       [](auto&, auto& state, auto&, auto&) {
         state = two_fluid_group::edited(
             state, [](FE::RecordValues& values) { values.set("surface_energy_work", FE::Real{1.0}); });
       }},
      {"nonlinear_iterations", false,
       [](auto&, auto&, auto& solve, auto&) {
         solve.nonlinear.iterations = 4;
       }},
      {"corrected_algebraic_revision", false,
       [](auto&, auto&, auto&, auto& corrected) { corrected = 44u; }},
      {"aggregate_dofs", false, [](auto&, auto&, auto&, auto&) {},
       [](auto& reports) {
         ++reports.front().summary.canonical_owned_aggregate_dofs;
       }},
      {"local_lineage", true, [](auto&, auto&, auto&, auto&) {},
       [](auto& reports) {
         reports.front().local_lineage.successful_publication_ordinal = 7u;
         reports.front().local_lineage.mesh_geometry_revision = 1007u;
       }},
  };

  for (const auto& row : rows) {
    SCOPED_TRACE(row.name);
    ns::IncompressibleTwoFluidOptions options;
    options.require_conservative_phase_momentum_reconciliation = row.reconciled;
    InterfaceRecordRun run(std::move(options));
    const auto accepted_state = run.state();
    std::optional<FE::level_set::PhaseIntegralAudit>
        accepted_reconciliation;
    if (row.reconciled) {
      accepted_reconciliation =
          makeUnchangedTwoFluidMomentumReconciliation(accepted_state);
    }
    ASSERT_NO_THROW(run.stage(makeTwoFluidStageMetadata(), accepted_state,
                              accepted_reconciliation));
    ASSERT_NO_THROW(run.records().commitAccepted(
        1u, FE::Real{0.1}, FE::Real{0.1}));

    auto metadata = makeTwoFluidStageMetadata();
    auto state = accepted_state;
    auto solve = convergedSolveTelemetry();
    std::uint64_t corrected = 43u;
    row.edit(metadata, state, solve, corrected);
    auto reports = makeTwoFluidAcceptedStageAggregationReports(
        run.declaration(), state);
    if (row.edit_reports) {
      row.edit_reports(reports);
    }
    const std::array states{state};
    ASSERT_NO_THROW(run.records().stage(
        metadata, states));
    if (row.reconciled) {
      const std::array reconciliations{
          makeUnchangedTwoFluidMomentumReconciliation(state, corrected)};
      ASSERT_NO_THROW(run.records().stagePreMaintenanceEndpoint(
          states, reconciliations.front().raw_algebraic_revision));
      ASSERT_NO_THROW(run.records().bindPhaseIntegralAudits(
          reconciliations));
    }
    ASSERT_NO_THROW(run.records().bindSolveEvidence(
        solve, reports));
    bool refused = false;
    try {
      run.records().commitAccepted(
          1u, FE::Real{0.1}, FE::Real{0.1});
    } catch (const FE::InvalidArgumentException& error) {
      refused = true;
      EXPECT_NE(std::string(error.what())
                    .find("an accepted step cannot be replayed with "
                          "different diagnostics or provenance"),
                std::string::npos)
          << error.what();
    }
    EXPECT_EQ(refused, !row.agrees);
    run.records().discardPending();
    EXPECT_EQ(run.records().history().size(),
              1u);
  }
}


// ---------------------------------------------------------------------------
// The store's and the step participant's decisions on the time levels the
// integrator issues.  Every level is built by the time-stepping level bodies
// with the capability row and record name of its integrator's options
// (TimeSteppingTestHelpers.h), as the time loop issues it.
// ---------------------------------------------------------------------------

// The store's decisions on the levels the integrator issues: the
// backward-Euler, DG0 and generalized-alpha levels (also at alpha_f = 1) are
// accepted, and an inconsistent level is rejected with the text of the branch
// it falls in.  A rejection text follows the parameter shape the integrator
// certifies, so a level whose parameters do not match its answers keeps the
// text of its integrator's branch.
TEST(IncompressibleTwoFluidModule,
     AcceptedStageAcceptsEveryObservedLevelAndKeepsItsRejectionTexts) {
  using Level = FE::systems::OperatorStageMeasurementMetadata;
  using ts::test::issuedEndpointLevel;
  using ts::test::issuedParameterLevel;
  using ts::test::movedByEpsilons;
  ns::IncompressibleTwoFluidOptions options;
  // Without the transient penalty the interface state does not depend on the
  // stage's rate-stencil time.
  options.include_transient_interface_penalty = false;
  InterfaceRecordRun run(std::move(options));
  const std::array states{run.state()};
  const auto stage = [&](const Level& level) -> std::string {
    try {
      run.records().stage(level, states);
    } catch (const FE::InvalidArgumentException& error) {
      return error.what();
    }
    run.records().discardPending();
    return {};
  };
  const auto backward_euler = certifiedTwoFluidStage(
      issuedEndpointLevel(ts::SchemeKind::BackwardEuler, kTwoFluidAttempt));
  const auto dg0 = certifiedTwoFluidStage(
      issuedEndpointLevel(ts::SchemeKind::DG0, kTwoFluidAttempt));
  const auto rho_half =
      certifiedTwoFluidStage(issuedParameterLevel(0.5, kTwoFluidAttempt));
  const auto alpha_f_one =
      certifiedTwoFluidStage(issuedParameterLevel(0.0, kTwoFluidAttempt));
  // The DG0 level is endpoint-shaped: no parameters, state = rate = end.
  ASSERT_EQ(dg0.scheme_name, "DG0");
  ASSERT_TRUE(dg0.integrator_parameters.empty());
  ASSERT_FALSE(dg0.capabilities.endpoint_stage);
  ASSERT_EQ(alpha_f_one.stage_fraction, 1.0);
  for (const auto* level : {&backward_euler, &dg0, &rho_half, &alpha_f_one}) {
    SCOPED_TRACE(level->scheme_name + " stage fraction " +
                 std::to_string(level->stage_fraction));
    EXPECT_EQ(stage(*level), "");
    // Every time within 64 epsilons of its identity is still accepted.
    auto near = *level;
    near.step_end_time = movedByEpsilons(near.step_end_time, 60.0);
    near.state_time = movedByEpsilons(near.state_time, 60.0);
    near.rate_time = movedByEpsilons(near.rate_time, 60.0);
    EXPECT_EQ(stage(near), "");
  }

  const std::string invalid =
      "setup, operator-stage metadata, pending state, or declaration "
      "coverage is invalid";
  const std::string end_time = "step end does not match start plus dt";
  const std::string endpoint_branch =
      "endpoint schemes require endpoint state/rate times";
  const std::string parameter_branch =
      "generalized-alpha times do not match their coordinates";
  struct Row {
    std::string name;
    Level level;
    const std::string* text;
  };
  std::vector<Row> rows;
  const auto with = [&](const char* name, const Level& base,
                        const std::string& text, auto&& edit) {
    auto level = base;
    edit(level);
    rows.push_back({name, std::move(level), &text});
  };
  const auto none = [](Level&) {};
  const auto with_gamma = [&](double gamma) {
    auto p = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    p.gamma = gamma;
    return certifiedTwoFluidStage(issuedParameterLevel(p, kTwoFluidAttempt));
  };
  const double later = 1.0e-6;
  with("a scheme without observed levels",
       certifiedTwoFluidStage(
           issuedEndpointLevel(ts::SchemeKind::BDF2, kTwoFluidAttempt)),
       invalid, none);
  // The integrator's row at temporal order two observes no attempt
  // (OD-TM-4 (a): the stage holds no order test of its own).
  with("temporal order two", dg0, invalid, [](Level& l) {
    l.temporal_order = 2;
    l.capabilities = ts::test::issuedRow(ts::SchemeKind::DG0, 2).capabilities;
  });
  with("prospective step 0", rho_half, invalid,
       [](Level& l) { l.prospective_accepted_step = 0u; });
  with("a zero state revision", backward_euler, invalid,
       [](Level& l) { l.state_revision = 0u; });
  with("a zero rate revision", rho_half, invalid,
       [](Level& l) { l.rate_revision = 0u; });
  with("a non-finite rate time", rho_half, invalid, [](Level& l) {
    l.rate_time = std::numeric_limits<double>::infinity();
  });
  with("a step of length zero", backward_euler, invalid,
       [](Level& l) { l.dt = 0.0; });
  with("an end time off the step", rho_half, end_time,
       [&](Level& l) { l.step_end_time += later; });
  with("an end time 65 epsilons off the step", rho_half, end_time,
       [](Level& l) { l.step_end_time = movedByEpsilons(l.step_end_time, 65.0); });
  with("DG0 with integrator parameters", dg0, endpoint_branch, [&](Level& l) {
    l.integrator_parameters = rho_half.integrator_parameters;
  });
  with("a DG0 state time off the end", dg0, endpoint_branch,
       [&](Level& l) { l.state_time += later; });
  with("a backward-Euler rate time off the end", backward_euler,
       endpoint_branch, [&](Level& l) { l.rate_time += later; });
  with("a DG0 rate time 65 epsilons off the end", dg0, endpoint_branch,
       [](Level& l) { l.rate_time = movedByEpsilons(l.rate_time, 65.0); });
  with("generalized-alpha without parameters", rho_half, parameter_branch,
       [](Level& l) {
         l.integrator_parameters.clear();
       });
  with("a negative gamma", with_gamma(-0.75), parameter_branch, none);
  with("a NaN gamma", with_gamma(std::numeric_limits<double>::quiet_NaN()),
       parameter_branch, none);
  with("a generalized-alpha state time off the stage", rho_half,
       parameter_branch, [&](Level& l) { l.state_time += later; });
  with("a generalized-alpha state time 65 epsilons off the stage", rho_half,
       parameter_branch,
       [](Level& l) { l.state_time = movedByEpsilons(l.state_time, 65.0); });
  with("a rate time off the stage at alpha_f = 1", alpha_f_one,
       parameter_branch, [&](Level& l) { l.rate_time += later; });
  for (const auto& row : rows) {
    SCOPED_TRACE(row.name);
    const auto message = stage(row.level);
    EXPECT_NE(message.find(*row.text), std::string::npos) << message;
  }
  EXPECT_TRUE(run.records().pending().empty());
}

// The store checks the neutral identities of the level it receives, so a
// level whose stage fraction lies outside (0, 1] is refused with the first
// text even when its times agree with its parameters (a level the integrator
// never issues: its stage fraction is one or the alpha_f entry, in [1/2, 1]).
TEST(IncompressibleTwoFluidModule,
     AcceptedStageRefusesAStageFractionOutsideTheStep) {
  ns::IncompressibleTwoFluidOptions options;
  options.include_transient_interface_penalty = false;
  InterfaceRecordRun run(std::move(options));
  const std::array states{run.state()};
  for (const double stage_fraction :
       {0.0, -0.5, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    SCOPED_TRACE(stage_fraction);
    auto level = certifiedTwoFluidStage(
        ts::test::issuedParameterLevel(0.5, kTwoFluidAttempt));
    level.stage_fraction = stage_fraction;
    std::string message;
    try {
      run.records().stage(level, states);
    } catch (const FE::InvalidArgumentException& error) {
      message = error.what();
    }
    EXPECT_NE(message.find("setup, operator-stage metadata, pending state, "
                           "or declaration coverage is invalid"),
              std::string::npos)
        << message;
  }
  EXPECT_TRUE(run.records().pending().empty());
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
/// A two-fluid system on the one-triangle mesh with the cut context of its
/// generated interface (marker 71), held as a host holds its run components
/// (FE system, solution history, backend factory), and the state and rate
/// vectors of its stages: what a step participant is built on.
struct TwoFluidParticipantRun {
  std::shared_ptr<RevisionTrackedTriangleMeshAccess> mesh{
      std::make_shared<RevisionTrackedTriangleMeshAccess>()};
  std::shared_ptr<FE::spaces::H1Space> scalar_space{
      std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1)};
  std::shared_ptr<FE::spaces::ProductSpace> velocity_space{
      std::make_shared<FE::spaces::ProductSpace>(scalar_space, 2)};
  std::unique_ptr<FE::systems::FESystem> fe_system{
      std::make_unique<FE::systems::FESystem>(mesh)};
  std::unique_ptr<ts::TimeHistory> time_history{};
  std::unique_ptr<FE::backends::BackendFactory> backend{
      ts::test::createTestFactory()};
  std::optional<ns::IncompressibleNavierStokesVMSModule> module{};
  std::unique_ptr<FE::backends::GenericVector> state{};
  std::unique_ptr<FE::backends::GenericVector> rate{};
  std::vector<FE::FieldId> derivative_fields{};

  TwoFluidParticipantRun() {
    (void)fe_system->addField(FE::systems::FieldSpec{
        .name = "level_set",
        .space = scalar_space,
        .components = 1,
        .source_kind = FE::systems::FieldSourceKind::PrescribedData,
    });
    ns::IncompressibleTwoFluidOptions options;
    options.interface_marker = 71;
    // The domain of the snapshot below (makeTwoFluidDiagnosticSnapshot).
    options.generated_interface_domain_id = "two-fluid-diagnostic-test";
    options.surface_tension = FE::Real{0.0};
    options.enable_convection = false;
    module.emplace(velocity_space, scalar_space, velocity_space, scalar_space,
                   std::move(options));
    module->registerOn(*fe_system);
    auto context = std::make_shared<FE::assembly::CutIntegrationContext>();
    context->addLevelSetGeometrySnapshot(
        makeTwoFluidDiagnosticSnapshot(*mesh, 71));
    FE::assembly::CutFacetSetHandle facet_set;
    facet_set.marker = 71;
    facet_set.name = "generated-cut-adjacent-facets";
    context->addFacetSetHandle(std::move(facet_set));
    fe_system->setCutIntegrationContext(context);
    fe_system->setup({});
    if (backend != nullptr) {
      const auto dofs = fe_system->dofHandler().getNumDofs();
      state = backend->createVector(dofs);
      rate = backend->createVector(dofs);
    }
    for (const auto* name : {"u_negative", "u_positive"}) {
      derivative_fields.push_back(fe_system->findFieldByName(name));
    }
    std::sort(derivative_fields.begin(), derivative_fields.end());
  }

  /// The step context of a run of @p scheme: state revision 41, rate
  /// revision 42.
  [[nodiscard]] ts::StepContext context(ts::SchemeKind scheme) {
    const auto run_row = ts::test::issuedRow(scheme);
    return ts::StepContext{
        .sim = *this,
        .transient_scheme = {.canonical_name = "test_scheme",
                             .stage_capabilities = run_row.capabilities,
                             .stage_record_name = run_row.record_name},
        .active_comm = svmp::MeshComm{},
        .collectiveMeshBoundaryStateFingerprint =
            [this](const FE::backends::GenericVector& vector,
                   const svmp::MeshComm&) {
              return &vector == state.get() ? std::uint64_t{41u}
                                            : std::uint64_t{42u};
            },
        .current_extension_map_revision =
            [] { return std::optional<std::uint64_t>{}; },
    };
  }

  /// The observation the time loop issues with @p level, on this run's
  /// vectors and derivative fields.
  [[nodiscard]] ts::CandidateStageObservation observed(
      const FE::systems::OperatorStageMeasurementMetadata& level) const {
    return ts::test::issuedObservation(level, derivative_fields, state.get(),
                                       rate.get());
  }

  [[nodiscard]] FE::level_set::TwoSidedStageHistory records() {
    return FE::level_set::twoSidedStageHistory(*fe_system);
  }

  /// The two-fluid group's participant of the run under @p scheme.
  [[nodiscard]] FE::level_set::TwoSidedStageParticipant participant(ts::SchemeKind scheme) {
    return FE::level_set::TwoSidedStageParticipant(ts::candidateStageContext(context(scheme)),
                                                   ns::kTwoFluidStageParticipantTexts);
  }
};
#endif

// The participant observes the run when its integrator issues an observation
// at every attempt (backward Euler, DG0, generalized-alpha) and refuses, on a
// system that declares two-fluid diagnostics, an integrator that does not.
TEST(IncompressibleTwoFluidModule,
     StageParticipantRequiresAnObservedIntegrator) {
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "the step context needs the mesh library";
#else
  TwoFluidParticipantRun run;
  ASSERT_NE(run.backend, nullptr);
  ASSERT_EQ(run.fe_system->temporalOrder(), 1);
  for (const auto scheme :
       {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0,
        ts::SchemeKind::GeneralizedAlpha}) {
    SCOPED_TRACE(static_cast<int>(scheme));
    auto participant = run.participant(scheme);
    EXPECT_EQ(participant.hooks(), ts::StepHook::CandidateStage);
  }
  for (const auto scheme :
       {ts::SchemeKind::BDF2, ts::SchemeKind::ThetaMethod,
        ts::SchemeKind::VSVO_BDF}) {
    SCOPED_TRACE(static_cast<int>(scheme));
    std::string message = "no exception";
    try {
      auto participant = run.participant(scheme);
    } catch (const std::exception& error) {
      message = error.what();
    }
    EXPECT_EQ(message,
              "[svMultiPhysics::Application] Two-fluid accepted-stage "
              "diagnostics require temporal-order-one Backward Euler, DG0, or "
              "first-order generalized-alpha.");
  }
#endif
}

// The participant stages an observation only when it carries a level of the
// run's own integrator that is observed, at temporal order one and in the
// parameter shape the integrator certifies, with distinct state and rate
// vectors of the system's size and a stage stamp; otherwise it rejects it
// with its readiness text before the store is reached.  The staged record
// holds the issued level: its consensus words are the level's, so a
// generalized-alpha record carries the integrator's issued parameters, and
// the interface state is evaluated with the step deltat_eff() takes at the
// level (FE::systems::operatorStageEffectiveTimeStep): its rate-stencil time
// when it carries no stencil, and the integrator's 1/|a_0| when it does,
// which from t = 1 is not the clock difference.
TEST(IncompressibleTwoFluidModule,
     StageParticipantStagesTheIssuedLevelOfTheRunsIntegrator) {
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "the step context needs the mesh library";
#else
  using ts::test::issuedEndpointLevel;
  using ts::test::issuedParameterLevel;
  TwoFluidParticipantRun run;
  ASSERT_NE(run.backend, nullptr);
  const auto words =
      [](const FE::systems::OperatorStageMeasurementMetadata& level) {
        FE::CanonicalWords tokens;
        FE::systems::record_support::appendOperatorStageMeasurementMetadata(
            tokens, level);
        return tokens;
      };
  const auto stage = [&](ts::SchemeKind scheme,
                         const ts::CandidateStageObservation& observation)
      -> std::string {
    auto participant = run.participant(scheme);
    try {
      participant.onCandidateStage(observation);
    } catch (const std::exception& error) {
      return error.what();
    }
    return {};
  };

  struct Accepted {
    const char* name;
    ts::SchemeKind scheme;
    FE::systems::OperatorStageMeasurementMetadata level;
  };
  const std::vector<Accepted> accepted{
      {"backward Euler", ts::SchemeKind::BackwardEuler,
       issuedEndpointLevel(ts::SchemeKind::BackwardEuler, kTwoFluidAttempt)},
      {"DG0", ts::SchemeKind::DG0,
       issuedEndpointLevel(ts::SchemeKind::DG0, kTwoFluidAttempt)},
      {"generalized-alpha", ts::SchemeKind::GeneralizedAlpha,
       issuedParameterLevel(0.5, kTwoFluidAttempt)},
      {"generalized-alpha at alpha_f = 1", ts::SchemeKind::GeneralizedAlpha,
       issuedParameterLevel(0.0, kTwoFluidAttempt)},
      {"backward Euler from t = 1 with its stencil", ts::SchemeKind::BackwardEuler,
       [] {
         auto level = issuedEndpointLevel(
             ts::SchemeKind::BackwardEuler,
             {.step = 1u, .attempt = 1u, .start = 1.0, .end = 1.1, .dt = 0.1});
         const std::vector<FE::Real> zeros(1u, FE::Real{0.0});
         const std::array<std::span<const FE::Real>, 1> history{
             std::span<const FE::Real>(zeros)};
         FE::systems::SystemStateView view;
         view.dt = level.dt;
         view.u_history = history;
         level.rate_stencil = FE::systems::BackwardDifferenceIntegrator{}
                                  .buildContext(1, view)
                                  .dt1;
         return level;
       }()},
  };
  for (const auto& row : accepted) {
    SCOPED_TRACE(row.name);
    const auto observation = run.observed(row.level);
    ASSERT_EQ(stage(row.scheme, observation), "");
    const auto pending = run.records().pending();
    ASSERT_EQ(pending.size(), 1u);
    // The issued level with the revisions the participant certifies.
    auto expected = observation.time_level;
    expected.state_revision = 41u;
    expected.rate_revision = 42u;
    const auto& staged = pending.front().stage;
    EXPECT_EQ(staged, expected);
    EXPECT_EQ(words(staged), words(expected));
    EXPECT_EQ(staged.integrator_parameters, row.level.integrator_parameters);
    EXPECT_EQ(staged.expected_stage_geometry,
              observation.time_level.expected_stage_geometry);
    const auto values = two_fluid_group::valuesOf(pending.front());
    ASSERT_TRUE(two_fluid_group::present(values, "transient_penalty_effective_dt"));
    EXPECT_EQ(ts::test::bits(two_fluid_group::real(values, "transient_penalty_effective_dt")),
              ts::test::bits(FE::systems::operatorStageEffectiveTimeStep(row.level)));
    run.records().discardPending();
  }
  // From t = 1 the stencil's step 0.1 is not the clock difference 1.1 - 1.
  const auto& from_one = accepted.back().level;
  ASSERT_TRUE(from_one.rate_stencil.has_value());
  EXPECT_EQ(ts::test::bits(FE::systems::operatorStageEffectiveTimeStep(from_one)),
            std::uint64_t{0x3fb999999999999au});
  EXPECT_EQ(ts::test::bits(from_one.rate_stencil_time), std::uint64_t{0x3fb99999999999a0u});
  // The generalized-alpha record carries the four issued parameters.
  ASSERT_EQ(accepted[2].level.integrator_parameters.size(), 4u);

  const std::string not_ready =
      "[svMultiPhysics::Application] Two-fluid accepted-stage diagnostics "
      "require matching temporal-order-one state/rate vectors, scheme "
      "coordinates, and a complete mesh revision.";
  const auto backward_euler = run.observed(accepted[0].level);
  const auto dg0 = run.observed(accepted[1].level);
  const auto rho_half = run.observed(accepted[2].level);
  struct Refused {
    const char* name;
    ts::SchemeKind run;
    ts::CandidateStageObservation observation;
  };
  std::vector<Refused> refused{
      {"a DG0 level in a backward-Euler run", ts::SchemeKind::BackwardEuler,
       dg0},
      {"a backward-Euler level in a DG0 run", ts::SchemeKind::DG0,
       backward_euler},
      {"a backward-Euler level in a generalized-alpha run",
       ts::SchemeKind::GeneralizedAlpha, backward_euler},
      {"a generalized-alpha level in a backward-Euler run",
       ts::SchemeKind::BackwardEuler, rho_half},
  };
  const auto with = [&](const char* name, ts::SchemeKind scheme,
                        const ts::CandidateStageObservation& base,
                        auto&& edit) {
    auto observation = base;
    edit(observation);
    refused.push_back({name, scheme, std::move(observation)});
  };
  with("generalized-alpha without parameters",
       ts::SchemeKind::GeneralizedAlpha, rho_half, [](auto& o) {
         o.time_level.integrator_parameters.clear();
       });
  with("backward Euler with parameters", ts::SchemeKind::BackwardEuler,
       backward_euler, [&](auto& o) {
         o.time_level.integrator_parameters =
             rho_half.time_level.integrator_parameters;
       });
  with("temporal order two", ts::SchemeKind::DG0, dg0, [](auto& o) {
    o.time_level.temporal_order = 2;
    o.time_level.capabilities =
        ts::test::issuedRow(ts::SchemeKind::DG0, 2).capabilities;
  });
  with("the rate vector is the state vector", ts::SchemeKind::BackwardEuler,
       backward_euler, [](auto& o) { o.rate_vector = o.state_vector; });
  with("no stage stamp", ts::SchemeKind::GeneralizedAlpha, rho_half,
       [](auto& o) {
         o.time_level.expected_stage_geometry.reset();
       });
  for (const auto& row : refused) {
    SCOPED_TRACE(row.name);
    EXPECT_EQ(stage(row.run, row.observation), not_ready);
    EXPECT_TRUE(run.records().pending().empty());
  }
#endif
}

// The evaluation agrees the currency of the snapshots across ranks: when one
// rank's snapshot no longer matches its mesh, every rank refuses with the
// formulation's stale text for the interface, instead of that rank alone
// throwing the context's assertion while the others enter the next
// collective.  Each rank holds the two-fluid system on its one-triangle mesh
// with the snapshot of interface 71; the last rank's mesh then moves to
// another geometry revision (at one rank, the only rank's).  A rank whose
// outcome differs fails the test on every rank.  Registered at 2 ranks in
// Physics_Tests_MPI_2.
TEST(IncompressibleTwoFluidModuleMPI,
     EveryRankRefusesTheEvaluationWhenOneRankHoldsAStaleSnapshot) {
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "the run fixture needs the mesh library";
#else
#if FE_HAS_MPI
  const FE::systems::CollectiveCommunicator world(MPI_COMM_WORLD);
#else
  const FE::systems::CollectiveCommunicator world;
#endif
  TwoFluidParticipantRun run;
  const auto& system = *run.fe_system;
  const auto declarations =
      FE::level_set::twoSidedStageHistory(system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const std::vector<FE::Real> state(
      static_cast<std::size_t>(system.dofHandler().getNumDofs()),
      FE::Real{0.0});
  const auto outcome = [&]() -> std::string {
    try {
      return "records " +
             std::to_string(FE::level_set::evaluateTwoSidedStages(
                                system, declarations, state,
                                twoFluidLevelOfStep(FE::Real{0.1}), world,
                                ns::twoFluidStageTexts().evaluation)
                                .size());
    } catch (const std::exception& error) {
      return error.what();
    }
  };
  const auto current = outcome();
  EXPECT_EQ(current, "records 1");
  if (world.rank() == world.size() - 1) {
    run.mesh->moveGeometryTo(1u);
  }
  const auto stale = outcome();
  const std::string expected =
      "[svMultiPhysics::Application] Two-fluid geometry snapshot is stale or "
      "incomplete on at least one rank for marker 71.";
  EXPECT_EQ(stale, expected);
  EXPECT_FALSE(FE::systems::collectiveAnyTrue(
      current != "records 1" || stale != expected, world))
      << "a rank's evaluation differs from the agreed outcome";
#endif
}

// The evaluation runs the one collective sampling body of the interface
// groups: it agrees the group's coefficient words before it samples, and
// refuses a local failure of the samples on every rank with one text naming
// the interface.  Each rank holds the two-fluid system on its one-triangle
// mesh with the snapshot of interface 71.  The last rank then evaluates a
// copy of the declaration with another surface tension: every rank refuses
// with the formulation's coefficient text (at one rank the only rank's copy
// is evaluated).  Then the last rank evaluates with a non-finite time word,
// which its own samples refuse: every rank refuses with the formulation's
// evaluation-failed text for the interface.  Then the last rank evaluates a
// copy without its record catalogue, whose words that rank reads without a
// throw but with no reals: every rank refuses with the coefficient text (at
// one rank the copy is the only rank's, and its samples refuse it with the
// evaluation-failed text).  Every rank evaluating that copy refuses with the
// evaluation-failed text.  A rank whose outcome differs fails the test on
// every rank.  Registered at 2 ranks in Physics_Tests_MPI_2.
TEST(IncompressibleTwoFluidModuleMPI,
     EveryRankRefusesTheEvaluationWithOneTextWhenOneRankDiffers) {
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "the run fixture needs the mesh library";
#else
#if FE_HAS_MPI
  const FE::systems::CollectiveCommunicator world(MPI_COMM_WORLD);
#else
  const FE::systems::CollectiveCommunicator world;
#endif
  using Declarations = std::span<const FE::level_set::TwoSidedStageDeclaration>;
  TwoFluidParticipantRun run;
  const auto& system = *run.fe_system;
  const Declarations declarations =
      FE::level_set::twoSidedStageHistory(system).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  const std::vector<FE::Real> state(
      static_cast<std::size_t>(system.dofHandler().getNumDofs()),
      FE::Real{0.0});
  const bool last = world.rank() == world.size() - 1;
  const auto outcome = [&](Declarations declared,
                           FE::Real time_word) -> std::string {
    try {
      return "records " +
             std::to_string(FE::level_set::evaluateTwoSidedStages(
                                system, declared, state,
                                twoFluidLevelOfStep(time_word), world,
                                ns::twoFluidStageTexts().evaluation)
                                .size());
    } catch (const std::exception& error) {
      return error.what();
    }
  };
  const std::string differ_text =
      "[svMultiPhysics::Application] Two-fluid diagnostic coefficients "
      "differ across the FE communicator.";
  const std::string failure_text =
      "[svMultiPhysics::Application] Two-fluid stage diagnostics evaluation "
      "failed on at least one rank for marker 71.";
  const auto agreed = outcome(declarations, FE::Real{0.1});
  EXPECT_EQ(agreed, "records 1");

  auto other = declarations[0];
  other.coefficients[ns::post::TwoFluidStageCoefficient::surface_tension] =
      FE::params::Value{FE::Real{0.5}};
  const std::array<FE::level_set::TwoSidedStageDeclaration, 1> others{other};
  const auto coefficients =
      outcome(last ? Declarations(others) : declarations, FE::Real{0.1});
  const std::string coefficient_text =
      world.size() > 1 ? differ_text : "records 1";
  EXPECT_EQ(coefficients, coefficient_text);

  const auto failure = outcome(
      declarations,
      last ? std::numeric_limits<FE::Real>::quiet_NaN() : FE::Real{0.1});
  EXPECT_EQ(failure, failure_text);

  auto uncatalogued = declarations[0];
  uncatalogued.catalogue = nullptr;
  const std::array<FE::level_set::TwoSidedStageDeclaration, 1> without{
      uncatalogued};
  const auto one_without =
      outcome(last ? Declarations(without) : declarations, FE::Real{0.1});
  const std::string one_without_text =
      world.size() > 1 ? differ_text : failure_text;
  EXPECT_EQ(one_without, one_without_text);
  const auto all_without = outcome(without, FE::Real{0.1});
  EXPECT_EQ(all_without, failure_text);
  EXPECT_FALSE(FE::systems::collectiveAnyTrue(
      agreed != "records 1" || coefficients != coefficient_text ||
          failure != failure_text || one_without != one_without_text ||
          all_without != failure_text,
      world))
      << "a rank's evaluation differs from the agreed outcome";
#endif
}

} // namespace
