/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Basis/NodeOrderingConventions.h"
#include "Core/Logger.h"
#include "LevelSet/Extension/LevelSetPdeVelocityExtension.h"
#include "LevelSet/Extension/LevelSetVelocityExtensionRefresh.h"
#include "LevelSet/Extension/LevelSetVelocityExtensionSeed.h"
#include "LevelSet/LevelSetGeometryService.h"
#include "LevelSet/LevelSetVelocityExtensionConstraint.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Sparsity/SparsityPattern.h"
#include "Systems/FESystem.h"
#include "Systems/SystemState.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using svmp::FE::level_set::PdeVelocityExtensionOperator;
using svmp::FE::level_set::PdeVelocityExtensionOptions;
using svmp::FE::level_set::BoundaryVelocityExtensionConstraint;
using svmp::FE::level_set::extendVelocityByPde;
using svmp::FE::level_set::pdeVelocityExtensionOperatorFromToken;

constexpr svmp::label_t kSideWall = 11;
constexpr svmp::label_t kBottomWall = 12;
constexpr svmp::label_t kTopWall = 13;

// Unit square split into n x n cells, two triangles each, diagonal
// alternating with cell parity.  Side, bottom and top faces are labeled.
// interior_shift > 0 moves the interior vertices along x by
// interior_shift * sin(pi x) sin(pi y) (the boundary is unchanged).
std::shared_ptr<svmp::Mesh> makeSquareTriangleMesh(int n,
                                                   double interior_shift = 0.0)
{
  auto base = std::make_shared<svmp::MeshBase>();
  std::vector<svmp::real_t> x;
  for (int j = 0; j <= n; ++j) {
    for (int i = 0; i <= n; ++i) {
      const double xi = static_cast<double>(i) / n;
      const double yj = static_cast<double>(j) / n;
      x.push_back(static_cast<svmp::real_t>(
          xi + interior_shift * std::sin(std::numbers::pi * xi) *
                    std::sin(std::numbers::pi * yj)));
      x.push_back(static_cast<svmp::real_t>(j) / n);
    }
  }
  const auto vid = [n](int i, int j) {
    return static_cast<svmp::index_t>(j * (n + 1) + i);
  };
  std::vector<svmp::offset_t> offsets{0};
  std::vector<svmp::index_t> connectivity;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const auto a = vid(i, j), b = vid(i + 1, j), c = vid(i + 1, j + 1),
                 d = vid(i, j + 1);
      const std::array<std::array<svmp::index_t, 3>, 2> tris =
          (i + j) % 2 == 0
              ? std::array<std::array<svmp::index_t, 3>, 2>{{{a, b, c}, {a, c, d}}}
              : std::array<std::array<svmp::index_t, 3>, 2>{{{a, b, d}, {b, c, d}}};
      for (const auto& tri : tris) {
        connectivity.insert(connectivity.end(), tri.begin(), tri.end());
        offsets.push_back(static_cast<svmp::offset_t>(connectivity.size()));
      }
    }
  }
  svmp::CellShape triangle{};
  triangle.family = svmp::CellFamily::Triangle;
  triangle.num_corners = 3;
  triangle.order = 1;
  base->build_from_arrays(2, x, offsets, connectivity,
                          std::vector<svmp::CellShape>(offsets.size() - 1u,
                                                       triangle));
  base->finalize();
  auto mesh = svmp::create_mesh(std::move(base));
  auto& local = mesh->local_mesh();
  for (const auto face : local.boundary_faces()) {
    const auto center = local.face_center(face);
    if (std::abs(center[0]) < 1e-12 || std::abs(center[0] - 1.0) < 1e-12) {
      mesh->set_boundary_label(face, kSideWall);
    } else if (std::abs(center[1]) < 1e-12) {
      mesh->set_boundary_label(face, kBottomWall);
    } else {
      mesh->set_boundary_label(face, kTopWall);
    }
  }
  return mesh;
}

std::array<double, 2> vertexPoint(const svmp::Mesh& mesh, std::size_t v)
{
  const auto& x = mesh.X_ref();
  return {static_cast<double>(x[2 * v]), static_cast<double>(x[2 * v + 1])};
}

struct Setup {
  std::vector<double> phi;
  std::vector<double> source;
  std::vector<std::uint8_t> known;
};

// Known set: wet vertices (phi < 0) plus every vertex of a cell the zero
// level set crosses, as in the production trace seed.
Setup makeSetup(const svmp::Mesh& mesh,
                const std::function<double(double, double)>& phi_fn,
                const std::function<std::array<double, 2>(double, double)>& u_fn)
{
  Setup s;
  const auto n = mesh.n_vertices();
  s.phi.resize(n);
  s.source.resize(2 * n);
  s.known.assign(n, 0u);
  for (std::size_t v = 0; v < n; ++v) {
    const auto p = vertexPoint(mesh, v);
    s.phi[v] = phi_fn(p[0], p[1]);
    const auto u = u_fn(p[0], p[1]);
    s.source[2 * v] = u[0];
    s.source[2 * v + 1] = u[1];
    s.known[v] = s.phi[v] < 0.0 ? 1u : 0u;
  }
  const auto& local = mesh.local_mesh();
  for (svmp::index_t c = 0; c < local.n_cells(); ++c) {
    auto [cv, count] = local.cell_vertices_span(c);
    bool neg = false, pos = false;
    for (std::size_t i = 0; i < count; ++i) {
      neg = neg || s.phi[static_cast<std::size_t>(cv[i])] < 0.0;
      pos = pos || s.phi[static_cast<std::size_t>(cv[i])] >= 0.0;
    }
    if (neg && pos) {
      for (std::size_t i = 0; i < count; ++i) {
        s.known[static_cast<std::size_t>(cv[i])] = 1u;
      }
    }
  }
  return s;
}

// Largest residual of the algebraic rows at the extension w for the source
// u (components values per vertex).
double maxRowResidual(
    const std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>& rows,
    const std::vector<double>& w, const std::vector<double>& u,
    std::size_t components)
{
  double max_residual = 0.0;
  for (const auto& row : rows) {
    double residual = w[components * static_cast<std::size_t>(row.vertex) +
                        static_cast<std::size_t>(row.component)];
    for (const auto& dep : row.dependencies) {
      const auto index = components * static_cast<std::size_t>(dep.vertex) +
                         static_cast<std::size_t>(dep.component);
      const bool source =
          dep.field ==
          svmp::FE::level_set::VelocityExtensionDependencyField::SourceVelocity;
      residual -= dep.coefficient * (source ? u[index] : w[index]);
    }
    max_residual = std::max(max_residual, std::abs(residual));
  }
  return max_residual;
}

// True when the row ties its own vertex and component to the source velocity
// (w_c = u_c).
bool isSourceRow(const svmp::FE::level_set::VelocityExtensionConstraintRow& row)
{
  return row.dependencies.size() == 1u &&
         row.dependencies.front().field ==
             svmp::FE::level_set::VelocityExtensionDependencyField::
                 SourceVelocity &&
         row.dependencies.front().vertex == row.vertex &&
         row.dependencies.front().component == row.component &&
         row.dependencies.front().coefficient == 1.0;
}

std::vector<double> run(const svmp::Mesh& mesh, const Setup& s,
                        PdeVelocityExtensionOperator op,
                        const std::vector<BoundaryVelocityExtensionConstraint>& walls,
                        svmp::FE::level_set::PdeVelocityExtensionReport* report = nullptr,
                        int band_layers = 0)
{
  std::vector<double> out;
  PdeVelocityExtensionOptions options;
  options.op = op;
  options.band_layers = band_layers;
  options.enforce_wall_impermeability = !walls.empty();
  const auto r = extendVelocityByPde(
      mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
      std::span<const BoundaryVelocityExtensionConstraint>(walls), options, out);
  if (report != nullptr) {
    *report = r;
  }
  return out;
}

} // namespace

TEST(LevelSetPdeVelocityExtension, ParsesOnlyExplicitPdeMethodTokens)
{
  EXPECT_EQ(pdeVelocityExtensionOperatorFromToken("pde_harmonic"),
            PdeVelocityExtensionOperator::Harmonic);
  EXPECT_EQ(pdeVelocityExtensionOperatorFromToken("PDE-Harmonic"),
            PdeVelocityExtensionOperator::Harmonic);
  EXPECT_EQ(pdeVelocityExtensionOperatorFromToken("pde_normal"),
            PdeVelocityExtensionOperator::LeastSquaresNormal);
  EXPECT_EQ(pdeVelocityExtensionOperatorFromToken("pde_least_squares_normal"),
            PdeVelocityExtensionOperator::LeastSquaresNormal);
  EXPECT_FALSE(pdeVelocityExtensionOperatorFromToken("wall_compatible_normal"));
  EXPECT_FALSE(pdeVelocityExtensionOperatorFromToken("harmonic"));
  EXPECT_FALSE(pdeVelocityExtensionOperatorFromToken(""));
}

// The known set of the production extension: the wet vertices plus every
// vertex of the cells the nodal level set crosses (moved from the
// application with the retired algebraic wet extension, decision D55).
TEST(LevelSetVelocityExtensionSeed, NodalInterfaceCellsMarkTheKnownSet)
{
  using svmp::FE::level_set::globalOwnedVelocityExtensionMaskCount;
  using svmp::FE::level_set::globalVelocityExtensionGeometrySampleCount;
  using svmp::FE::level_set::markVelocityExtensionTraceSupportCells;
  using svmp::FE::level_set::nodalVelocityExtensionInterfaceCells;
  using svmp::FE::level_set::synchronizeVelocityExtensionTraceSupportMask;

  const auto mesh = makeSquareTriangleMesh(4);
  const auto setup = makeSetup(
      *mesh,
      [](double x, double) { return x - 0.4; },
      [](double, double) { return std::array<double, 2>{1.0, 0.0}; });
  const auto cells =
      nodalVelocityExtensionInterfaceCells(*mesh, setup.phi, /*isovalue=*/0.0);
  ASSERT_FALSE(cells.empty());
  const auto& local = mesh->local_mesh();
  std::size_t crossing_cells = 0u;
  for (svmp::index_t c = 0; c < local.n_cells(); ++c) {
    auto [cv, count] = local.cell_vertices_span(c);
    bool negative = false;
    bool positive = false;
    for (std::size_t i = 0; i < count; ++i) {
      negative = negative || setup.phi[static_cast<std::size_t>(cv[i])] < 0.0;
      positive = positive || setup.phi[static_cast<std::size_t>(cv[i])] > 0.0;
    }
    const bool listed =
        std::find(cells.begin(), cells.end(),
                  static_cast<svmp::FE::MeshIndex>(c)) != cells.end();
    EXPECT_EQ(listed, negative && positive) << "cell " << c;
    crossing_cells += (negative && positive) ? 1u : 0u;
  }
  EXPECT_EQ(cells.size(), crossing_cells);

  std::vector<std::uint8_t> trace_support(mesh->n_vertices(), 0u);
  const auto marked = markVelocityExtensionTraceSupportCells(
      *mesh,
      std::span<const svmp::FE::MeshIndex>(cells.data(), cells.size()),
      trace_support);
  const auto marked_count = static_cast<std::size_t>(
      std::count(trace_support.begin(), trace_support.end(), 1u));
  EXPECT_EQ(marked, marked_count);
  EXPECT_EQ(markVelocityExtensionTraceSupportCells(
                *mesh,
                std::span<const svmp::FE::MeshIndex>(cells.data(),
                                                     cells.size()),
                trace_support),
            0u)
      << "marking the same cells again marks nothing new";
  EXPECT_EQ(synchronizeVelocityExtensionTraceSupportMask(
                *mesh, svmp::MeshComm::self(), trace_support),
            marked_count);
  EXPECT_EQ(globalOwnedVelocityExtensionMaskCount(
                *mesh, svmp::MeshComm::self(), trace_support),
            marked_count);
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    const bool known = setup.phi[v] < 0.0 || trace_support[v] != 0u;
    EXPECT_EQ(known, setup.known[v] != 0u) << "vertex " << v;
  }
  EXPECT_EQ(globalVelocityExtensionGeometrySampleCount(
                7u, svmp::MeshComm::self()),
            7u);

  const std::vector<double> short_phi(mesh->n_vertices() - 1u, 0.0);
  EXPECT_THROW((void)nodalVelocityExtensionInterfaceCells(*mesh, short_phi, 0.0),
               std::runtime_error);
  const std::array<svmp::FE::MeshIndex, 1> invalid_cell{
      static_cast<svmp::FE::MeshIndex>(local.n_cells())};
  EXPECT_THROW((void)markVelocityExtensionTraceSupportCells(
                   *mesh,
                   std::span<const svmp::FE::MeshIndex>(invalid_cell),
                   trace_support),
               std::runtime_error);
}

// The frozen-map revision of a monolithic extension changes with every input
// domain it keys and is equal for equal inputs.
TEST(LevelSetVelocityExtensionSeed, MapRevisionTracksEveryRevisionDomain)
{
  using svmp::FE::level_set::VelocityExtensionMapRevision;
  using svmp::FE::level_set::velocityExtensionMapRevision;

  const std::vector<double> phi{-0.5, 0.25, 0.75, 1.5};
  const std::vector<std::uint8_t> known{1u, 1u, 0u, 0u};
  const auto base = velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u, phi, known);
  EXPECT_TRUE(base.complete());
  EXPECT_NE(base.key(), 0u);
  EXPECT_EQ(velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u, phi, known), base);

  auto changed_phi = phi;
  changed_phi[2] = std::nextafter(changed_phi[2], 2.0);
  auto changed_known = known;
  changed_known[2] = 1u;
  const std::vector<VelocityExtensionMapRevision> changed{
      velocityExtensionMapRevision(9u, 2u, 3u, 4u, 5u, phi, known),
      velocityExtensionMapRevision(1u, 9u, 3u, 4u, 5u, phi, known),
      velocityExtensionMapRevision(1u, 2u, 9u, 4u, 5u, phi, known),
      velocityExtensionMapRevision(1u, 2u, 3u, 9u, 5u, phi, known),
      velocityExtensionMapRevision(1u, 2u, 3u, 4u, 9u, phi, known),
      velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u, changed_phi, known),
      velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u, phi, changed_known),
  };
  for (std::size_t i = 0; i < changed.size(); ++i) {
    EXPECT_NE(changed[i], base) << "domain " << i;
    EXPECT_NE(changed[i].key(), base.key()) << "domain " << i;
  }

  const std::vector<std::uint8_t> short_known{1u, 1u, 0u};
  EXPECT_THROW((void)velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u, phi,
                                                  short_known),
               std::invalid_argument);
  auto nonfinite = phi;
  nonfinite[1] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u,
                                                  nonfinite, known),
               std::invalid_argument);
  auto non_binary = known;
  non_binary[0] = 2u;
  EXPECT_THROW((void)velocityExtensionMapRevision(1u, 2u, 3u, 4u, 5u, phi,
                                                  non_binary),
               std::invalid_argument);
}

// The refresh of a prescribed advection velocity: the same extension as the
// direct PDE solve with the production known set, written into the field.
TEST(LevelSetVelocityExtensionRefresh, PrescribedFieldMatchesTheDirectExtension)
{
  using svmp::FE::level_set::LevelSetVelocityExtensionRefreshOptions;
  using svmp::FE::level_set::LevelSetVelocityExtensionRequest;
  using svmp::FE::level_set::PdeVelocityExtensionCaches;

  const auto mesh = makeSquareTriangleMesh(4);
  const auto setup = makeSetup(
      *mesh,
      [](double x, double) { return x - 0.4; },
      [](double x, double y) {
        return std::array<double, 2>{1.0 + x * y, 0.5 - 2.0 * y};
      });
  const auto expected = run(*mesh, setup, PdeVelocityExtensionOperator::Harmonic,
                            {});

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3, /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  svmp::FE::systems::FESystem system(mesh);
  const auto prescribed = svmp::FE::systems::FieldSourceKind::PrescribedData;
  const auto phi = system.addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1,
      .source_kind = prescribed});
  const auto velocity = system.addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity", .space = vector_space, .components = 2,
      .source_kind = prescribed});
  const auto extension = system.addField(svmp::FE::systems::FieldSpec{
      .name = "LevelSetAdvectionVelocity", .space = vector_space,
      .components = 2, .source_kind = prescribed});
  ASSERT_NO_THROW(system.setup());
  const auto prescribe = [&](svmp::FE::FieldId field,
                             const std::vector<double>& vertex_values,
                             std::size_t components) {
    std::vector<svmp::FE::Real> coefficients(
        static_cast<std::size_t>(system.fieldDofHandler(field).getNumDofs()),
        0.0);
    const auto projection = system.projectMeshVertexValuesToFieldCoefficients(
        field, vertex_values, components, coefficients);
    ASSERT_EQ(projection.unassigned_dofs, 0u);
    system.setPrescribedFieldCoefficients(field, coefficients);
  };
  prescribe(phi, setup.phi, 1u);
  prescribe(velocity, setup.source, 2u);

  LevelSetVelocityExtensionRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.extension_method = "pde_harmonic";
  request.enforce_wall_impermeability = false;
  PdeVelocityExtensionCaches caches;
  const std::vector<LevelSetVelocityExtensionRequest> requests{request};
  auto& logger = svmp::FE::Logger::instance();
  const auto saved_level = logger.get_level();
  logger.set_level(svmp::FE::LogLevel::INFO);
  testing::internal::CaptureStdout();
  bool refreshed_data = false;
  EXPECT_NO_THROW(refreshed_data = svmp::FE::level_set::refreshLevelSetVelocityExtensions(
      system, *mesh, svmp::FE::systems::SystemStateView{}, requests,
      LevelSetVelocityExtensionRefreshOptions{.trace = true}, caches));
  const auto trace = testing::internal::GetCapturedStdout();
  logger.set_level(saved_level);
  EXPECT_TRUE(refreshed_data);
  for (const auto* column : {" inactive_vertices=", " inactive_trace_support_vertices=",
                             " max_inactive_extended_speed=", " active_to_inactive_amplification="}) {
    EXPECT_NE(trace.find(column), std::string::npos) << column;
  }
  EXPECT_EQ(caches.size(), 1u);
  const auto refreshed = svmp::FE::level_set::evaluateVertexField(
      system, *mesh, extension, svmp::FE::systems::SystemStateView{}, 2u,
      "velocity-extension refresh test");
  ASSERT_EQ(refreshed.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_DOUBLE_EQ(refreshed[i], expected[i]) << "value " << i;
  }

  // The generated-state participant refreshes the same field at a
  // synchronization point; with a prescribed target there are no frozen
  // rows to drop.
  prescribe(extension, std::vector<double>(expected.size(), 0.0), 2u);
  svmp::FE::level_set::LevelSetVelocityExtensionParticipant participant(
      system, *mesh, requests,
      svmp::FE::level_set::LevelSetVelocityExtensionParticipant::Options{},
      caches);
  EXPECT_EQ(participant.name(), "level_set_advection_velocity");
  EXPECT_EQ(participant.role(),
            svmp::FE::timestepping::GeneratedStateRole::Extension);
  svmp::FE::timestepping::GeneratedStateSync sync{};
  sync.point = svmp::FE::timestepping::NewtonOptions::
      StateSynchronizationPoint::AcceptedNonlinearState;
  participant.synchronize(svmp::FE::systems::SystemStateView{}, sync);
  const auto synchronized = svmp::FE::level_set::evaluateVertexField(
      system, *mesh, extension, svmp::FE::systems::SystemStateView{}, 2u,
      "velocity-extension participant test");
  ASSERT_EQ(synchronized.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_DOUBLE_EQ(synchronized[i], expected[i]) << "value " << i;
  }
  EXPECT_NO_THROW(participant.invalidate());

  // Its declaration: the source velocity and the level set as the projected
  // pass left them, and the prescribed target written in that pass.
  namespace ts = svmp::FE::timestepping;
  const auto descriptor =
      participant.describe(ts::GeneratedStatePurpose::TransientAttempt);
  EXPECT_TRUE(descriptor.present);
  EXPECT_EQ(descriptor.enablement, ts::OuterEnablement::RequiredWhenPresent);
  ASSERT_EQ(descriptor.reads.size(), 2u);
  EXPECT_EQ(descriptor.reads[0].what.field, velocity);
  EXPECT_EQ(descriptor.reads[1].what.field, phi);
  EXPECT_EQ(descriptor.reads[1].version, ts::StateVersion::ProjectedStage);
  ASSERT_EQ(descriptor.writes.size(), 1u);
  EXPECT_EQ(descriptor.writes[0].what.kind, ts::ResourceKind::Field);
  EXPECT_EQ(descriptor.writes[0].what.field, extension);
  EXPECT_EQ(descriptor.writes[0].phase, ts::WritePhase::ProjectedRefresh);
  EXPECT_TRUE(descriptor.writes[0].requires_fresh_residual);
  EXPECT_FALSE(descriptor.writes[0].writes_state_vector);
  const auto probe = participant.describe(ts::GeneratedStatePurpose::CertificateProbe);
  ASSERT_EQ(probe.reads.size(), 2u);
  EXPECT_EQ(probe.reads[0].version, ts::StateVersion::CurrentTrial);

  // The algebraic wet extension was retired (decisions D47 and D55).
  auto retired = request;
  retired.extension_method = "wall_compatible_normal";
  try {
    (void)svmp::FE::level_set::refreshLevelSetVelocityExtensions(
        system, *mesh, svmp::FE::systems::SystemStateView{},
        std::span<const LevelSetVelocityExtensionRequest>(&retired, 1u),
        LevelSetVelocityExtensionRefreshOptions{}, caches);
    ADD_FAILURE() << "retired extension method accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("decisions D47 and D55"),
              std::string::npos)
        << error.what();
  }
}

// The dry vertices of the retained cut cells (trace seeds) carry the
// physical velocity, so the wet-to-dry amplification guard counts them as
// data (free-surface audit A41: counted as extended vertices, they gave a
// ratio of 1.4e12 against the guard 16 for phi = x + y - 0.99, u = (x, -y)).
TEST(LevelSetVelocityExtensionRefresh, AmplificationGuardCountsTheTraceSeedsAsData)
{
  using svmp::FE::level_set::kVelocityExtensionMaxActiveToInactiveAmplification;
  using svmp::FE::level_set::velocityExtensionSpeeds;
  const auto mesh = makeSquareTriangleMesh(1);
  const auto s = makeSetup(
      *mesh, [](double x, double y) { return x + y - 0.99; },
      [](double x, double y) { return std::array<double, 2>{x, -y}; });
  // Every vertex belongs to a cut cell: the extension is the source.
  ASSERT_TRUE(std::all_of(s.known.begin(), s.known.end(), [](auto k) { return k != 0u; }));
  constexpr double floor = 1.0e-12;
  const auto speeds = velocityExtensionSpeeds(s.source, 2u, 2u, s.known);
  EXPECT_NEAR(speeds.known, std::sqrt(2.0), 1e-15);
  EXPECT_EQ(speeds.extended, 0.0);
  EXPECT_LE(speeds.extended / std::max(speeds.known, floor), kVelocityExtensionMaxActiveToInactiveAmplification);

  std::vector<std::uint8_t> wet(s.phi.size(), 0u);
  for (std::size_t v = 0; v < wet.size(); ++v) {
    wet[v] = s.phi[v] < 0.0 ? 1u : 0u;
  }
  const auto wet_only = velocityExtensionSpeeds(s.source, 2u, 2u, wet);
  EXPECT_GT(wet_only.extended / std::max(wet_only.known, floor), 1.0e12);
}

TEST(LevelSetVelocityExtensionRefresh, WallMasksFollowTheEffectiveDirection)
{
  using svmp::FE::level_set::strongZeroVelocityComponentMask;
  const std::vector<int> none{};
  const std::vector<int> normal_x{1, 0};
  const std::vector<int> all_active{1, 1};
  const std::vector<int> all_zero{0, 0};
  EXPECT_EQ(strongZeroVelocityComponentMask(none, 2),
            (std::array<bool, 3>{true, true, true}));
  EXPECT_EQ(strongZeroVelocityComponentMask(normal_x, 2),
            (std::array<bool, 3>{true, false, false}));
  EXPECT_EQ(strongZeroVelocityComponentMask(all_active, 2),
            (std::array<bool, 3>{true, true, true}));
  EXPECT_EQ(strongZeroVelocityComponentMask(all_zero, 2),
            (std::array<bool, 3>{true, true, true}));
  EXPECT_THROW((void)strongZeroVelocityComponentMask(none, 0),
               std::invalid_argument);
}

TEST(LevelSetPdeVelocityExtension, HarmonicReproducesLinearFieldWithDirichletBoundary)
{
  const auto mesh = makeSquareTriangleMesh(8);
  auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double x, double y) {
        return std::array<double, 2>{0.3 + 1.7 * x - 0.4 * y,
                                     -0.2 + 0.5 * x + 2.1 * y};
      });
  // Dirichlet data on the whole boundary: a P1 linear field is then the
  // exact discrete harmonic extension.
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    const auto p = vertexPoint(*mesh, v);
    if (p[0] < 1e-12 || p[0] > 1 - 1e-12 || p[1] < 1e-12 || p[1] > 1 - 1e-12) {
      s.known[v] = 1u;
    }
  }
  svmp::FE::level_set::PdeVelocityExtensionReport report;
  const auto w = run(*mesh, s, PdeVelocityExtensionOperator::Harmonic, {}, &report);
  EXPECT_GT(report.extension_vertices, 0u);
  for (std::size_t i = 0; i < w.size(); ++i) {
    EXPECT_NEAR(w[i], s.source[i], 1e-12) << "entry " << i;
  }
}

TEST(LevelSetPdeVelocityExtension, NormalExtensionIsConstantAlongNormals)
{
  const auto mesh = makeSquareTriangleMesh(10);
  // Tilted flat interface: n is proportional to (-0.2, 1).  A field that is
  // linear in the tangential coordinate t = x + 0.2 y is constant along n.
  const auto phi = [](double x, double y) { return (y - 0.4) - 0.2 * (x - 0.5); };
  const auto u = [](double x, double y) {
    const double t = x + 0.2 * y;
    return std::array<double, 2>{0.7 - 1.3 * t, 0.1 + 2.2 * t};
  };
  const auto s = makeSetup(*mesh, phi, u);
  svmp::FE::level_set::PdeVelocityExtensionReport report;
  const auto w =
      run(*mesh, s, PdeVelocityExtensionOperator::LeastSquaresNormal, {}, &report);
  EXPECT_GT(report.extension_vertices, 20u);
  EXPECT_LT(report.max_relative_residual, 1e-10);
  for (std::size_t i = 0; i < w.size(); ++i) {
    EXPECT_NEAR(w[i], s.source[i], 1e-11) << "entry " << i;
  }
  // The harmonic extension of the same data (natural outer boundary) is not
  // constant along the normals.
  const auto h = run(*mesh, s, PdeVelocityExtensionOperator::Harmonic, {});
  double max_difference = 0.0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    max_difference = std::max(max_difference, std::abs(h[i] - s.source[i]));
  }
  EXPECT_GT(max_difference, 1e-3);
}

TEST(LevelSetPdeVelocityExtension, KnownVerticesKeepTheSourceVelocity)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto s = makeSetup(
      *mesh, [](double x, double y) { return y - 0.37 - 0.1 * std::sin(6 * x); },
      [](double x, double y) {
        return std::array<double, 2>{std::sin(3 * x) * std::cosh(y),
                                     std::cos(3 * x) * std::sinh(y)};
      });
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    const auto w = run(*mesh, s, op, {});
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
      if (s.known[v] != 0u) {
        EXPECT_EQ(w[2 * v], s.source[2 * v]);
        EXPECT_EQ(w[2 * v + 1], s.source[2 * v + 1]);
      }
    }
  }
}

// A homogeneous wall holds the constrained component of a dry vertex only
// against inflow: the flow u_x > 0 enters through the left wall, where the
// dry vertices are held at w_x = 0, and leaves through the right wall, where
// they keep the extension; the tangential component stays free.
TEST(LevelSetPdeVelocityExtension, WallsHoldOnlyTheConstrainedComponentAgainstInflow)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double x, double y) {
        return std::array<double, 2>{0.4 + x * (1 - x) + 0.2 * y, 1.0 + 0.3 * x};
      });
  // Free slip on the side walls (x component), no condition on the top.
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kSideWall, .constrained_components = {true, false, false}},
      {.boundary_label = kBottomWall, .constrained_components = {false, true, false}}};
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    svmp::FE::level_set::PdeVelocityExtensionReport report;
    const auto w = run(*mesh, s, op, walls, &report);
    EXPECT_EQ(report.max_wall_normal_velocity, 0.0);
    EXPECT_GT(report.wall_fixed[0], 0u);
    EXPECT_EQ(report.wall_fixed[1], 0u);  // the bottom wall is wet
    bool saw_tangential = false;
    std::size_t outflow_vertices = 0u;
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
      const auto p = vertexPoint(*mesh, v);
      if (s.known[v] != 0u) {
        continue;
      }
      if (p[0] < 1e-12) {
        EXPECT_EQ(w[2 * v], 0.0) << "inflow wall vertex " << v;
        saw_tangential = saw_tangential || std::abs(w[2 * v + 1]) > 0.5;
      } else if (p[0] > 1 - 1e-12) {
        EXPECT_GT(w[2 * v], 0.0) << "outflow wall vertex " << v;
        ++outflow_vertices;
      }
    }
    EXPECT_TRUE(saw_tangential);
    EXPECT_GT(outflow_vertices, 0u);
    if (op == PdeVelocityExtensionOperator::LeastSquaresNormal) {
      // n = e_y: the tangential (y) component is carried up the wall unchanged.
      for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        const auto p = vertexPoint(*mesh, v);
        if (p[0] < 1e-12 && s.known[v] == 0u) {
          EXPECT_NEAR(w[2 * v + 1], 1.0, 1e-11);
        }
      }
    }
  }
}

// A liquid translating toward a slip wall: the dry vertices of the wall keep
// the approach velocity w = (U, 0) (free-surface audit A27; holding w_x = 0
// there slowed the front), and a liquid receding from the wall, which would
// draw the extension in through it, holds them at w_x = 0.
TEST(LevelSetPdeVelocityExtension, DryWallVerticesKeepTheApproachAndHoldOnlyInflow)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kSideWall, .constrained_components = {true, false, false}},
      {.boundary_label = kBottomWall, .constrained_components = {false, true, false}}};
  for (const double U : {1.0, -1.0}) {
    SCOPED_TRACE(U > 0.0 ? "approaching" : "receding");
    const auto s = makeSetup(
        *mesh, [](double x, double) { return x - 0.6; },
        [U](double, double) { return std::array<double, 2>{U, 0.0}; });
    for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                          PdeVelocityExtensionOperator::LeastSquaresNormal}) {
      std::vector<double> w;
      std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
      PdeVelocityExtensionOptions options;
      options.op = op;
      const auto report = extendVelocityByPde(
          *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
          std::span<const BoundaryVelocityExtensionConstraint>(walls), options, w, &rows);
      EXPECT_LT(maxRowResidual(rows, w, s.source, 2u), 1e-12);
      std::size_t right_wall = 0u;
      for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        const auto p = vertexPoint(*mesh, v);
        if (s.known[v] != 0u || p[0] < 1 - 1e-12) {
          continue;
        }
        ++right_wall;
        EXPECT_NEAR(w[2 * v], U > 0.0 ? U : 0.0, 1e-12) << "dry right-wall vertex " << v;
        EXPECT_NEAR(w[2 * v + 1], 0.0, 1e-12) << "dry right-wall vertex " << v;
      }
      EXPECT_GT(right_wall, 0u);
      EXPECT_EQ(report.wall_fixed[0], U > 0.0 ? 0u : right_wall);
    }
  }
}

// A wall whose velocity is prescribed (any value) is known data: on its dry
// vertices the constrained components keep the source velocity, which
// carries the prescribed value there, the other components stay free, and
// the algebraic row ties the extension to the source.
TEST(LevelSetPdeVelocityExtension, PrescribedWallsAreKnownData)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double x, double y) {
        return std::array<double, 2>{0.4 + x * (1 - x) + 0.2 * y, 1.0 + 0.3 * x};
      });
  // Side walls moving in their normal direction; the bottom wall is wet.
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kSideWall,
       .constrained_components = {true, false, false},
       .prescribed_velocity = true},
      {.boundary_label = kBottomWall,
       .constrained_components = {false, true, false},
       .prescribed_velocity = true}};
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    SCOPED_TRACE(svmp::FE::level_set::pdeVelocityExtensionOperatorName(op));
    std::vector<double> w;
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
    PdeVelocityExtensionOptions options;
    options.op = op;
    const auto report = extendVelocityByPde(
        *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
        std::span<const BoundaryVelocityExtensionConstraint>(walls), options, w,
        &rows);
    EXPECT_GT(report.wall_fixed[0], 0u);
    EXPECT_EQ(report.wall_fixed[1], 0u);
    EXPECT_EQ(report.max_wall_normal_velocity, 0.0);
    // u_x = 0.4 + 0.2 y on the dry side walls (y > 0.43).
    EXPECT_GT(report.max_prescribed_wall_speed, 0.48);
    EXPECT_GE(report.max_known_speed, report.max_prescribed_wall_speed);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    EXPECT_LT(maxRowResidual(rows, w, s.source, 2u), 1e-11);
    std::size_t dry_wall_vertices = 0u;
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
      const auto p = vertexPoint(*mesh, v);
      if (s.known[v] != 0u || (p[0] > 1e-12 && p[0] < 1 - 1e-12)) {
        continue;
      }
      ++dry_wall_vertices;
      EXPECT_EQ(w[2 * v], s.source[2 * v]) << "dry side-wall vertex " << v;
      EXPECT_TRUE(isSourceRow(rows[2 * v])) << "dry side-wall vertex " << v;
      EXPECT_FALSE(isSourceRow(rows[2 * v + 1])) << "dry side-wall vertex " << v;
    }
    EXPECT_GT(dry_wall_vertices, 0u);
  }
}

// Prescribed velocity on every outer boundary: with that Dirichlet data a
// linear field is the exact discrete harmonic extension, as with a known
// boundary.
TEST(LevelSetPdeVelocityExtension, HarmonicReproducesLinearFieldWithPrescribedWalls)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double x, double y) {
        return std::array<double, 2>{0.3 + 1.7 * x - 0.4 * y,
                                     -0.2 + 0.5 * x + 2.1 * y};
      });
  std::vector<BoundaryVelocityExtensionConstraint> walls;
  for (const auto label : {kSideWall, kBottomWall, kTopWall}) {
    walls.push_back({.boundary_label = label,
                     .constrained_components = {true, true, true},
                     .prescribed_velocity = true});
  }
  svmp::FE::level_set::PdeVelocityExtensionReport report;
  const auto w = run(*mesh, s, PdeVelocityExtensionOperator::Harmonic, walls,
                     &report);
  EXPECT_GT(report.extension_vertices, 0u);
  EXPECT_GT(report.wall_fixed[0], 0u);
  EXPECT_EQ(report.wall_fixed[0], report.wall_fixed[1]);
  for (std::size_t i = 0; i < w.size(); ++i) {
    EXPECT_NEAR(w[i], s.source[i], 1e-12) << "entry " << i;
  }
}

// A prescribed wall velocity that is zero gives the homogeneous wall's
// extension bit for bit where the homogeneous wall holds every dry vertex
// (the flow would enter through both side walls); only the wall rows differ
// (w_c = u_c instead of w_c = 0).
TEST(LevelSetPdeVelocityExtension, ZeroPrescribedWallMatchesTheHomogeneousWall)
{
  const auto mesh = makeSquareTriangleMesh(8);
  auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double x, double y) {
        return std::array<double, 2>{(0.5 - x) * (1 + y), 1.0 + 0.3 * x};
      });
  // The source carries the zero prescribed value on the dry side walls.
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    const auto p = vertexPoint(*mesh, v);
    if (s.known[v] == 0u && (p[0] < 1e-12 || p[0] > 1 - 1e-12)) {
      s.source[2 * v] = 0.0;
    }
  }
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    SCOPED_TRACE(svmp::FE::level_set::pdeVelocityExtensionOperatorName(op));
    PdeVelocityExtensionOptions options;
    options.op = op;
    std::array<std::vector<double>, 2> w;
    std::array<std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>,
               2>
        rows;
    std::array<svmp::FE::level_set::PdeVelocityExtensionReport, 2> report;
    for (const std::size_t k : {0u, 1u}) {
      const std::vector<BoundaryVelocityExtensionConstraint> walls{
          {.boundary_label = kSideWall,
           .constrained_components = {true, false, false},
           .prescribed_velocity = k == 1u}};
      report[k] = extendVelocityByPde(
          *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
          std::span<const BoundaryVelocityExtensionConstraint>(walls), options,
          w[k], &rows[k]);
    }
    ASSERT_EQ(w[0].size(), w[1].size());
    EXPECT_EQ(std::memcmp(w[0].data(), w[1].data(),
                          w[0].size() * sizeof(double)),
              0);
    EXPECT_EQ(report[0].unknowns, report[1].unknowns);
    EXPECT_EQ(report[0].wall_fixed, report[1].wall_fixed);
    EXPECT_EQ(report[0].max_wall_normal_velocity, 0.0);
    EXPECT_EQ(report[1].max_prescribed_wall_speed, 0.0);
    ASSERT_EQ(rows[0].size(), rows[1].size());
    std::size_t wall_rows = 0u;
    for (std::size_t r = 0; r < rows[0].size(); ++r) {
      if (isSourceRow(rows[1][r]) && !isSourceRow(rows[0][r])) {
        ++wall_rows;
        EXPECT_TRUE(rows[0][r].dependencies.empty()) << "row " << r;
      } else {
        EXPECT_EQ(rows[0][r].dependencies.size(),
                  rows[1][r].dependencies.size())
            << "row " << r;
      }
    }
    EXPECT_EQ(wall_rows, report[0].wall_fixed[0]);
  }
}

TEST(LevelSetPdeVelocityExtension, BandTruncationLeavesOutsideVerticesAtZero)
{
  const auto mesh = makeSquareTriangleMesh(10);
  const auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.33; },
      [](double x, double) { return std::array<double, 2>{1.0 + x, 2.0}; });
  svmp::FE::level_set::PdeVelocityExtensionReport full_report;
  svmp::FE::level_set::PdeVelocityExtensionReport band_report;
  (void)run(*mesh, s, PdeVelocityExtensionOperator::Harmonic, {}, &full_report);
  const auto band = run(*mesh, s, PdeVelocityExtensionOperator::Harmonic, {},
                        &band_report, /*band_layers=*/2);
  EXPECT_EQ(full_report.outside_vertices, 0u);
  EXPECT_GT(band_report.outside_vertices, 0u);
  EXPECT_LT(band_report.extension_vertices, full_report.extension_vertices);
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    if (vertexPoint(*mesh, v)[1] > 0.95) {
      EXPECT_EQ(band[2 * v], 0.0);
      EXPECT_EQ(band[2 * v + 1], 0.0);
    }
  }
}

TEST(LevelSetPdeVelocityExtension, RejectsInvalidInput)
{
  const auto mesh = makeSquareTriangleMesh(4);
  auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double, double) { return std::array<double, 2>{1.0, 0.0}; });
  std::vector<double> out;
  PdeVelocityExtensionOptions options;
  options.enforce_wall_impermeability = false;
  const std::vector<double> short_phi(3, 0.0);
  EXPECT_THROW((void)extendVelocityByPde(*mesh, svmp::MeshComm::self(), short_phi,
                                         s.source, 2u, s.known, 2u, {}, options, out),
               std::invalid_argument);
  options.enforce_wall_impermeability = true;
  EXPECT_THROW((void)extendVelocityByPde(*mesh, svmp::MeshComm::self(), s.phi,
                                         s.source, 2u, s.known, 2u, {}, options, out),
               std::invalid_argument);
  const std::vector<BoundaryVelocityExtensionConstraint> projected{
      {.boundary_label = kSideWall,
       .constrained_components = {true, false, false},
       .project_boundary_normal = true}};
  EXPECT_THROW((void)extendVelocityByPde(
                   *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known,
                   2u, std::span<const BoundaryVelocityExtensionConstraint>(projected),
                   options, out),
               std::invalid_argument);
  // A mask that does not constrain the wall normal is not impermeable.
  const std::vector<BoundaryVelocityExtensionConstraint> tangential{
      {.boundary_label = kSideWall, .constrained_components = {false, true, false}}};
  EXPECT_THROW((void)extendVelocityByPde(
                   *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known,
                   2u, std::span<const BoundaryVelocityExtensionConstraint>(tangential),
                   options, out),
               std::runtime_error);
  // The normal is undefined where the level set is flat.
  options.enforce_wall_impermeability = false;
  options.op = PdeVelocityExtensionOperator::LeastSquaresNormal;
  auto flat = s;
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    if (flat.known[v] == 0u) {
      flat.phi[v] = 1.0;
    }
  }
  EXPECT_THROW((void)extendVelocityByPde(*mesh, svmp::MeshComm::self(), flat.phi,
                                         flat.source, 2u, flat.known, 2u, {},
                                         options, out),
               std::runtime_error);
}

// ---- every first-order cell type ------------------------------------------

namespace {


// A mesh from vertex coordinates (dim per vertex) and cells of one shape each.
std::shared_ptr<svmp::Mesh> makeCellMesh(
    int dim,
    const std::vector<double>& coordinates,
    const std::vector<std::vector<svmp::index_t>>& cells,
    const std::vector<svmp::CellShape>& shapes)
{
  auto base = std::make_shared<svmp::MeshBase>();
  std::vector<svmp::real_t> x(coordinates.begin(), coordinates.end());
  std::vector<svmp::offset_t> offsets{0};
  std::vector<svmp::index_t> connectivity;
  for (const auto& cell : cells) {
    connectivity.insert(connectivity.end(), cell.begin(), cell.end());
    offsets.push_back(static_cast<svmp::offset_t>(connectivity.size()));
  }
  base->build_from_arrays(dim, x, offsets, connectivity, shapes);
  base->finalize();
  return svmp::create_mesh(std::move(base));
}

svmp::CellShape firstOrderShape(svmp::CellFamily family, int corners)
{
  svmp::CellShape shape{};
  shape.family = family;
  shape.num_corners = corners;
  shape.order = 1;
  return shape;
}

// The unit-cube cells of an nx x ny x nz grid, split by the type of each
// column of cubes (x index): Hex8, two Wedge6 (the xy square cut along one
// diagonal, the same in every cube) or six Pyramid5 around a centre vertex.
enum class CubeSplit { Hex, Wedge, Pyramid };

std::shared_ptr<svmp::Mesh> makeCubeMesh(
    int nx, int ny, int nz,
    const std::function<CubeSplit(int)>& split_of_column)
{
  std::vector<double> x;
  const auto vid = [&](int i, int j, int k) {
    return static_cast<svmp::index_t>((k * (ny + 1) + j) * (nx + 1) + i);
  };
  for (int k = 0; k <= nz; ++k) {
    for (int j = 0; j <= ny; ++j) {
      for (int i = 0; i <= nx; ++i) {
        x.insert(x.end(), {static_cast<double>(i), static_cast<double>(j),
                           static_cast<double>(k)});
      }
    }
  }
  const auto point = [&](svmp::index_t v) {
    const auto o = static_cast<std::size_t>(3 * v);
    return std::array<double, 3>{x[o], x[o + 1], x[o + 2]};
  };
  std::vector<std::vector<svmp::index_t>> cells;
  std::vector<svmp::CellShape> shapes;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const auto a = vid(i, j, k), b = vid(i + 1, j, k),
                   c = vid(i + 1, j + 1, k), d = vid(i, j + 1, k);
        const auto e = vid(i, j, k + 1), f = vid(i + 1, j, k + 1),
                   g = vid(i + 1, j + 1, k + 1), h = vid(i, j + 1, k + 1);
        switch (split_of_column(i)) {
        case CubeSplit::Hex:
          cells.push_back({a, b, c, d, e, f, g, h});
          shapes.push_back(firstOrderShape(svmp::CellFamily::Hex, 8));
          break;
        case CubeSplit::Wedge:
          cells.push_back({a, b, c, e, f, g});
          cells.push_back({a, c, d, e, g, h});
          shapes.push_back(firstOrderShape(svmp::CellFamily::Wedge, 6));
          shapes.push_back(firstOrderShape(svmp::CellFamily::Wedge, 6));
          break;
        case CubeSplit::Pyramid: {
          const auto centre = static_cast<svmp::index_t>(x.size() / 3u);
          x.insert(x.end(), {i + 0.5, j + 0.5, k + 0.5});
          const std::array<std::array<svmp::index_t, 4>, 6> faces{{
              {a, b, c, d}, {e, f, g, h}, {a, b, f, e},
              {b, c, g, f}, {c, d, h, g}, {d, a, e, h}}};
          for (auto face : faces) {
            // Base normal towards the apex (positive volume).
            const auto p0 = point(face[0]), p1 = point(face[1]),
                       p2 = point(face[2]), apex = point(centre);
            const std::array<double, 3> u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const std::array<double, 3> v{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const std::array<double, 3> w{apex[0] - p0[0], apex[1] - p0[1],
                                          apex[2] - p0[2]};
            const double volume = (u[1] * v[2] - u[2] * v[1]) * w[0] +
                                  (u[2] * v[0] - u[0] * v[2]) * w[1] +
                                  (u[0] * v[1] - u[1] * v[0]) * w[2];
            if (volume < 0.0) {
              std::swap(face[1], face[3]);
            }
            cells.push_back({face[0], face[1], face[2], face[3], centre});
            shapes.push_back(firstOrderShape(svmp::CellFamily::Pyramid, 5));
          }
          break;
        }
        }
      }
    }
  }
  return makeCellMesh(3, x, cells, shapes);
}

// The unit-square cells of an n x n grid: Quad4 in the columns where
// `quad_column` holds, two Triangle3 elsewhere.
std::shared_ptr<svmp::Mesh> makeSquareMesh(
    int n, const std::function<bool(int)>& quad_column)
{
  std::vector<double> x;
  for (int j = 0; j <= n; ++j) {
    for (int i = 0; i <= n; ++i) {
      x.insert(x.end(), {static_cast<double>(i) / n, static_cast<double>(j) / n});
    }
  }
  const auto vid = [n](int i, int j) {
    return static_cast<svmp::index_t>(j * (n + 1) + i);
  };
  std::vector<std::vector<svmp::index_t>> cells;
  std::vector<svmp::CellShape> shapes;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const auto a = vid(i, j), b = vid(i + 1, j), c = vid(i + 1, j + 1),
                 d = vid(i, j + 1);
      if (quad_column(i)) {
        cells.push_back({a, b, c, d});
        shapes.push_back(firstOrderShape(svmp::CellFamily::Quad, 4));
      } else {
        cells.push_back({a, b, c});
        cells.push_back({a, c, d});
        shapes.push_back(firstOrderShape(svmp::CellFamily::Triangle, 3));
        shapes.push_back(firstOrderShape(svmp::CellFamily::Triangle, 3));
      }
    }
  }
  return makeCellMesh(2, x, cells, shapes);
}

// Phi, a linear source of `components` components and the production known
// set (wet vertices plus every vertex of a cell the zero level crosses),
// optionally with every boundary vertex of the box known as well.
struct CellSetup {
  std::vector<double> phi;
  std::vector<double> source;
  std::vector<std::uint8_t> known;
  std::size_t components{0u};
};

CellSetup makeCellSetup(
    const svmp::Mesh& mesh,
    const std::function<double(const std::array<double, 3>&)>& phi_fn,
    const std::function<std::array<double, 3>(const std::array<double, 3>&)>&
        u_fn,
    bool boundary_known)
{
  CellSetup s;
  const auto n = mesh.n_vertices();
  const int dim = mesh.dim();
  s.components = static_cast<std::size_t>(dim);
  s.phi.resize(n);
  s.source.resize(n * s.components);
  s.known.assign(n, 0u);
  std::array<double, 3> lo{1e300, 1e300, 1e300};
  std::array<double, 3> hi{-1e300, -1e300, -1e300};
  std::vector<std::array<double, 3>> points(n);
  for (std::size_t v = 0; v < n; ++v) {
    for (int d = 0; d < dim; ++d) {
      points[v][static_cast<std::size_t>(d)] = static_cast<double>(
          mesh.X_ref()[v * static_cast<std::size_t>(dim) +
                       static_cast<std::size_t>(d)]);
      lo[static_cast<std::size_t>(d)] =
          std::min(lo[static_cast<std::size_t>(d)], points[v][static_cast<std::size_t>(d)]);
      hi[static_cast<std::size_t>(d)] =
          std::max(hi[static_cast<std::size_t>(d)], points[v][static_cast<std::size_t>(d)]);
    }
  }
  for (std::size_t v = 0; v < n; ++v) {
    s.phi[v] = phi_fn(points[v]);
    const auto u = u_fn(points[v]);
    for (std::size_t c = 0; c < s.components; ++c) {
      s.source[v * s.components + c] = u[c];
    }
    s.known[v] = s.phi[v] < 0.0 ? 1u : 0u;
    if (boundary_known) {
      for (int d = 0; d < dim; ++d) {
        const auto c = static_cast<std::size_t>(d);
        if (std::abs(points[v][c] - lo[c]) < 1e-12 ||
            std::abs(points[v][c] - hi[c]) < 1e-12) {
          s.known[v] = 1u;
        }
      }
    }
  }
  const auto& local = mesh.local_mesh();
  for (svmp::index_t c = 0; c < local.n_cells(); ++c) {
    auto [cv, count] = local.cell_vertices_span(c);
    bool neg = false, pos = false;
    for (std::size_t i = 0; i < count; ++i) {
      neg = neg || s.phi[static_cast<std::size_t>(cv[i])] < 0.0;
      pos = pos || s.phi[static_cast<std::size_t>(cv[i])] >= 0.0;
    }
    if (neg && pos) {
      for (std::size_t i = 0; i < count; ++i) {
        s.known[static_cast<std::size_t>(cv[i])] = 1u;
      }
    }
  }
  return s;
}

std::vector<double> runCells(const svmp::Mesh& mesh, const CellSetup& s,
                             PdeVelocityExtensionOperator op,
                             svmp::FE::level_set::PdeVelocityExtensionReport*
                                 report = nullptr)
{
  std::vector<double> out;
  PdeVelocityExtensionOptions options;
  options.op = op;
  options.enforce_wall_impermeability = false;
  const auto r = extendVelocityByPde(
      mesh, svmp::MeshComm::self(), s.phi, s.source, s.components, s.known,
      s.components, std::span<const BoundaryVelocityExtensionConstraint>{}, options,
      out);
  if (report != nullptr) {
    *report = r;
  }
  return out;
}

struct NamedMesh {
  std::string name;
  std::shared_ptr<svmp::Mesh> mesh;
};

// Every first-order cell type FE has a Lagrange element for, alone and mixed.
std::vector<NamedMesh> everyCellTypeMesh()
{
  return {
      {"Quad4", makeSquareMesh(4, [](int) { return true; })},
      {"Triangle3+Quad4", makeSquareMesh(4, [](int i) { return i % 2 == 0; })},
      {"Hex8", makeCubeMesh(3, 3, 3, [](int) { return CubeSplit::Hex; })},
      {"Wedge6", makeCubeMesh(3, 3, 3, [](int) { return CubeSplit::Wedge; })},
      {"Pyramid5", makeCubeMesh(2, 2, 2, [](int) { return CubeSplit::Pyramid; })},
      {"Hex8+Wedge6+Pyramid5",
       makeCubeMesh(3, 2, 2,
                    [](int i) {
                      return i == 0 ? CubeSplit::Hex
                                    : i == 1 ? CubeSplit::Wedge
                                             : CubeSplit::Pyramid;
                    })},
  };
}

} // namespace

// Every boundary vertex known: a field linear in x is the exact discrete
// harmonic extension on every cell type (FE reproduces linear fields and
// its quadrature integrates the basis gradients exactly on these affine
// cells), as for simplices.
TEST(LevelSetPdeVelocityExtensionCells, HarmonicReproducesLinearFields)
{
  for (const auto& [name, mesh] : everyCellTypeMesh()) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    const auto s = makeCellSetup(
        *mesh,
        [dim](const std::array<double, 3>& p) {
          return p[static_cast<std::size_t>(dim - 1)] -
                 (dim == 2 ? 0.43 : 0.37);
        },
        [](const std::array<double, 3>& p) {
          return std::array<double, 3>{0.3 + 1.7 * p[0] - 0.4 * p[1] + 0.2 * p[2],
                                       -0.2 + 0.5 * p[0] + 2.1 * p[1] - 0.3 * p[2],
                                       0.9 - 0.6 * p[0] + 0.1 * p[1] + 1.1 * p[2]};
        },
        /*boundary_known=*/true);
    svmp::FE::level_set::PdeVelocityExtensionReport report;
    const auto w =
        runCells(*mesh, s, PdeVelocityExtensionOperator::Harmonic, &report);
    EXPECT_GT(report.extension_vertices, 0u);
    EXPECT_GT(report.extension_cells, 0u);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    ASSERT_EQ(w.size(), s.source.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
      EXPECT_NEAR(w[i], s.source[i], 1e-10) << "entry " << i;
    }
  }
}

// The least-squares normal extension of a field that is constant along the
// (tilted) level-set normal is that field on every cell type; the normal is
// evaluated at every quadrature point.
TEST(LevelSetPdeVelocityExtensionCells, NormalExtensionIsConstantAlongNormals)
{
  for (const auto& [name, mesh] : everyCellTypeMesh()) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    // n is proportional to (-0.2, 1) in 2D and (-0.2, 0.1, 1) in 3D.
    const auto phi = [dim](const std::array<double, 3>& p) {
      return dim == 2 ? (p[1] - 0.4) - 0.2 * (p[0] - 0.5)
                      : (p[2] - 0.37) - 0.2 * (p[0] - 0.5) + 0.1 * (p[1] - 0.5);
    };
    // Linear in the coordinates orthogonal to n.
    const auto u = [dim](const std::array<double, 3>& p) {
      const double t = p[0] + 0.2 * (dim == 2 ? p[1] : p[2]);
      const double r = dim == 2 ? 0.0 : p[1] - 0.1 * p[2];
      return std::array<double, 3>{0.7 - 1.3 * t + 0.4 * r, 0.1 + 2.2 * t - r,
                                   -0.5 + 0.3 * t + 0.6 * r};
    };
    const auto s = makeCellSetup(*mesh, phi, u, /*boundary_known=*/true);
    svmp::FE::level_set::PdeVelocityExtensionReport report;
    const auto w = runCells(
        *mesh, s, PdeVelocityExtensionOperator::LeastSquaresNormal, &report);
    EXPECT_GT(report.extension_vertices, 0u);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    for (std::size_t i = 0; i < w.size(); ++i) {
      EXPECT_NEAR(w[i], s.source[i], 1e-10) << "entry " << i;
    }
  }
}

// With the natural condition on the outer boundary of the dry region, a
// constant field is reproduced and the known vertices keep their values
// bit for bit.
TEST(LevelSetPdeVelocityExtensionCells, HarmonicKeepsConstantsAndKnownValues)
{
  for (const auto& [name, mesh] : everyCellTypeMesh()) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    auto s = makeCellSetup(
        *mesh,
        [dim](const std::array<double, 3>& p) {
          return p[static_cast<std::size_t>(dim - 1)] -
                 (dim == 2 ? 0.43 : 0.37);
        },
        [](const std::array<double, 3>&) {
          return std::array<double, 3>{0.25, -1.5, 3.0};
        },
        /*boundary_known=*/false);
    const auto w = runCells(*mesh, s, PdeVelocityExtensionOperator::Harmonic);
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
      for (std::size_t c = 0; c < s.components; ++c) {
        const auto i = v * s.components + c;
        if (s.known[v] != 0u) {
          EXPECT_EQ(w[i], s.source[i]) << "known vertex " << v;
        } else {
          EXPECT_NEAR(w[i], s.source[i], 1e-12) << "dry vertex " << v;
        }
      }
    }
  }
}

// ---- high-order Lagrange cells -------------------------------------------

namespace {

// The unit square (Quad9, or two Triangle6 per square) or the unit cube
// (Hex27, or six Tetra10 per cube around its main diagonal) split into n
// cells per side.  Every cell places its nodes by the FE reference node
// layout of its type, the node order Mesh and FE share, so the mid-edge,
// face and centre nodes are mesh vertices like the corners.  curve > 0 then
// moves every vertex by curve * sin(pi x) sin(pi y) [sin(pi z)] along x:
// the boundary stays, the interior cells become curved isoparametric cells.
// Boundary faces are labelled like makeSquareTriangleMesh: kSideWall at
// x = 0 and x = 1, kBottomWall at the lowest last coordinate, kTopWall
// elsewhere.
std::shared_ptr<svmp::Mesh> makeQuadraticBoxMesh(svmp::CellFamily family,
                                                 int n, double curve = 0.0)
{
  const bool simplex = family == svmp::CellFamily::Triangle ||
                       family == svmp::CellFamily::Tetra;
  const int dim = (family == svmp::CellFamily::Hex ||
                   family == svmp::CellFamily::Tetra)
                      ? 3
                      : 2;
  const auto canonical =
      family == svmp::CellFamily::Quad       ? svmp::FE::ElementType::Quad4
      : family == svmp::CellFamily::Triangle ? svmp::FE::ElementType::Triangle3
      : family == svmp::CellFamily::Hex      ? svmp::FE::ElementType::Hex8
                                             : svmp::FE::ElementType::Tetra4;
  const auto reference =
      svmp::FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(canonical,
                                                                      2);
  // Corners of one box cell in lattice units (one unit = half a cell).
  std::vector<std::vector<std::array<int, 3>>> pieces;
  const auto corner = [](int a, int b, int c) {
    return std::array<int, 3>{2 * a, 2 * b, 2 * c};
  };
  if (!simplex) {
    pieces.push_back({corner(0, 0, 0)});
  } else if (dim == 2) {
    pieces.push_back({corner(0, 0, 0), corner(1, 0, 0), corner(1, 1, 0)});
    pieces.push_back({corner(0, 0, 0), corner(1, 1, 0), corner(0, 1, 0)});
  } else {
    // The six paths from (0,0,0) to (1,1,1) along the axes.
    const std::array<std::array<int, 3>, 6> orders{
        {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
    for (const auto& order : orders) {
      std::array<int, 3> p{0, 0, 0};
      std::vector<std::array<int, 3>> tet{p};
      for (const int axis : order) {
        p[static_cast<std::size_t>(axis)] += 2;
        tet.push_back(p);
      }
      // Positive volume: swap two vertices of a left-handed path.
      const auto edge = [&](int k) {
        return std::array<int, 3>{tet[k][0] - tet[0][0], tet[k][1] - tet[0][1],
                                  tet[k][2] - tet[0][2]};
      };
      const auto a = edge(1), b = edge(2), c = edge(3);
      const int volume = a[0] * (b[1] * c[2] - b[2] * c[1]) -
                         a[1] * (b[0] * c[2] - b[2] * c[0]) +
                         a[2] * (b[0] * c[1] - b[1] * c[0]);
      if (volume < 0) {
        std::swap(tet[1], tet[2]);
      }
      pieces.push_back(tet);
    }
  }

  std::map<std::array<int, 3>, svmp::index_t> index_of;
  std::vector<std::array<int, 3>> lattice;
  std::vector<std::vector<svmp::index_t>> cells;
  const int nz = dim == 3 ? n : 1;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const std::array<int, 3> origin{2 * i, 2 * j, dim == 3 ? 2 * k : 0};
        for (const auto& piece : pieces) {
          std::vector<svmp::index_t> cell;
          for (const auto& xi : reference) {
            std::array<int, 3> point{};
            for (int d = 0; d < 3; ++d) {
              const auto c = static_cast<std::size_t>(d);
              double value = 0.0;
              if (!simplex) {
                // [-1, 1] -> [0, 2] lattice units.
                value = d < dim ? static_cast<double>(xi[c]) + 1.0 : 0.0;
              } else {
                value = piece[0][c];
                for (int m = 0; m < dim; ++m) {
                  value += static_cast<double>(xi[static_cast<std::size_t>(m)]) *
                           (piece[static_cast<std::size_t>(m + 1)][c] -
                            piece[0][c]);
                }
              }
              point[c] = origin[c] + static_cast<int>(std::lround(value));
            }
            const auto [found, inserted] = index_of.try_emplace(
                point, static_cast<svmp::index_t>(lattice.size()));
            if (inserted) {
              lattice.push_back(point);
            }
            cell.push_back(found->second);
          }
          cells.push_back(std::move(cell));
        }
      }
    }
  }
  std::vector<double> x;
  for (const auto& point : lattice) {
    std::array<double, 3> p{};
    for (int d = 0; d < dim; ++d) {
      p[static_cast<std::size_t>(d)] =
          static_cast<double>(point[static_cast<std::size_t>(d)]) / (2.0 * n);
    }
    double bump = std::sin(std::numbers::pi * p[0]) *
                  std::sin(std::numbers::pi * p[1]);
    if (dim == 3) {
      bump *= std::sin(std::numbers::pi * p[2]);
    }
    p[0] += curve * bump;
    x.insert(x.end(), p.begin(), p.begin() + dim);
  }
  svmp::CellShape shape{};
  shape.family = family;
  shape.num_corners = family == svmp::CellFamily::Quad       ? 4
                      : family == svmp::CellFamily::Triangle ? 3
                      : family == svmp::CellFamily::Hex      ? 8
                                                             : 4;
  shape.order = 2;
  auto mesh = makeCellMesh(dim, x, cells,
                           std::vector<svmp::CellShape>(cells.size(), shape));
  auto& local = mesh->local_mesh();
  for (const auto face : local.boundary_faces()) {
    const auto center = local.face_center(face);
    if (std::abs(center[0]) < 1e-12 || std::abs(center[0] - 1.0) < 1e-12) {
      mesh->set_boundary_label(face, kSideWall);
    } else if (std::abs(center[static_cast<std::size_t>(dim - 1)]) < 1e-12) {
      mesh->set_boundary_label(face, kBottomWall);
    } else {
      mesh->set_boundary_label(face, kTopWall);
    }
  }
  return mesh;
}

// Quadratic meshes of every high-order cell type FE builds cheaply.
std::vector<NamedMesh> everyQuadraticCellMesh(double curve = 0.0)
{
  return {
      {"Quad9", makeQuadraticBoxMesh(svmp::CellFamily::Quad, 4, curve)},
      {"Triangle6", makeQuadraticBoxMesh(svmp::CellFamily::Triangle, 4, curve)},
      {"Hex27", makeQuadraticBoxMesh(svmp::CellFamily::Hex, 2, curve)},
      {"Tetra10", makeQuadraticBoxMesh(svmp::CellFamily::Tetra, 2, curve)},
  };
}

} // namespace

// Every boundary vertex known: a harmonic quadratic field lies in the P2/Q2
// space and is its own discrete harmonic extension, at the corner, mid-edge,
// face and centre vertices alike.  A wrong node order of any cell type would
// break this.
TEST(LevelSetPdeVelocityExtensionHighOrderCells, HarmonicReproducesQuadraticHarmonicFields)
{
  for (const auto& [name, mesh] : everyQuadraticCellMesh()) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    const auto s = makeCellSetup(
        *mesh,
        [dim](const std::array<double, 3>& p) {
          return p[static_cast<std::size_t>(dim - 1)] -
                 (dim == 2 ? 0.43 : 0.37);
        },
        // Harmonic in 2D (z = 0) and in 3D.
        [](const std::array<double, 3>& p) {
          return std::array<double, 3>{
              p[0] * p[0] - p[1] * p[1] + 0.3 * p[0] + 0.2 * p[2],
              2.0 * p[0] * p[1] - 0.5 * p[1] + p[1] * p[2] + 0.2,
              p[0] * p[0] - p[2] * p[2] + p[0] * p[1] - 0.7};
        },
        /*boundary_known=*/true);
    svmp::FE::level_set::PdeVelocityExtensionReport report;
    const auto w =
        runCells(*mesh, s, PdeVelocityExtensionOperator::Harmonic, &report);
    EXPECT_GT(report.extension_vertices, 0u);
    EXPECT_GT(report.extension_cells, 0u);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    ASSERT_EQ(w.size(), s.source.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
      EXPECT_NEAR(w[i], s.source[i], 1e-10) << "entry " << i;
    }
  }
}

// On curved isoparametric cells the space still holds the linear fields and
// the stiffness quadrature integrates them exactly, so they are reproduced.
TEST(LevelSetPdeVelocityExtensionHighOrderCells, HarmonicReproducesLinearFieldsOnCurvedCells)
{
  for (const auto& [name, mesh] : everyQuadraticCellMesh(/*curve=*/0.04)) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    const auto s = makeCellSetup(
        *mesh,
        [dim](const std::array<double, 3>& p) {
          return p[static_cast<std::size_t>(dim - 1)] -
                 (dim == 2 ? 0.43 : 0.37);
        },
        [](const std::array<double, 3>& p) {
          return std::array<double, 3>{0.3 + 1.7 * p[0] - 0.4 * p[1] + 0.2 * p[2],
                                       -0.2 + 0.5 * p[0] + 2.1 * p[1] - 0.3 * p[2],
                                       0.9 - 0.6 * p[0] + 0.1 * p[1] + 1.1 * p[2]};
        },
        /*boundary_known=*/true);
    svmp::FE::level_set::PdeVelocityExtensionReport report;
    const auto w =
        runCells(*mesh, s, PdeVelocityExtensionOperator::Harmonic, &report);
    EXPECT_GT(report.extension_vertices, 0u);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    for (std::size_t i = 0; i < w.size(); ++i) {
      EXPECT_NEAR(w[i], s.source[i], 1e-10) << "entry " << i;
    }
  }
}

// A field that is quadratic along the level set and constant along its
// (tilted) normal lies in the space and is its own least-squares normal
// extension; the normal of the P2 level set is evaluated at every
// quadrature point.
TEST(LevelSetPdeVelocityExtensionHighOrderCells, NormalExtensionIsConstantAlongNormals)
{
  for (const auto& [name, mesh] : everyQuadraticCellMesh()) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    const auto phi = [dim](const std::array<double, 3>& p) {
      return dim == 2 ? (p[1] - 0.4) - 0.2 * (p[0] - 0.5)
                      : (p[2] - 0.37) - 0.2 * (p[0] - 0.5) + 0.1 * (p[1] - 0.5);
    };
    const auto u = [dim](const std::array<double, 3>& p) {
      const double t = p[0] + 0.2 * (dim == 2 ? p[1] : p[2]);
      const double r = dim == 2 ? 0.0 : p[1] - 0.1 * p[2];
      return std::array<double, 3>{0.7 - 1.3 * t + 0.4 * r + 0.8 * t * t,
                                   0.1 + 2.2 * t - r - 0.6 * t * r,
                                   -0.5 + 0.3 * t + 0.6 * r + 0.5 * r * r};
    };
    const auto s = makeCellSetup(*mesh, phi, u, /*boundary_known=*/true);
    svmp::FE::level_set::PdeVelocityExtensionReport report;
    const auto w = runCells(
        *mesh, s, PdeVelocityExtensionOperator::LeastSquaresNormal, &report);
    EXPECT_GT(report.extension_vertices, 0u);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    for (std::size_t i = 0; i < w.size(); ++i) {
      EXPECT_NEAR(w[i], s.source[i], 1e-10) << "entry " << i;
    }
  }
}

// With the natural condition on the outer boundary of the dry region a
// constant field is reproduced, and the known vertices (every node of the
// cut cells) keep their values bit for bit.
TEST(LevelSetPdeVelocityExtensionHighOrderCells, HarmonicKeepsConstantsAndKnownValues)
{
  for (const auto& [name, mesh] : everyQuadraticCellMesh(/*curve=*/0.04)) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    auto s = makeCellSetup(
        *mesh,
        [dim](const std::array<double, 3>& p) {
          return p[static_cast<std::size_t>(dim - 1)] -
                 (dim == 2 ? 0.43 : 0.37);
        },
        [](const std::array<double, 3>&) {
          return std::array<double, 3>{0.25, -1.5, 3.0};
        },
        /*boundary_known=*/false);
    const auto w = runCells(*mesh, s, PdeVelocityExtensionOperator::Harmonic);
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
      for (std::size_t c = 0; c < s.components; ++c) {
        const auto i = v * s.components + c;
        if (s.known[v] != 0u) {
          EXPECT_EQ(w[i], s.source[i]) << "known vertex " << v;
        } else {
          EXPECT_NEAR(w[i], s.source[i], 1e-12) << "dry vertex " << v;
        }
      }
    }
  }
}

// The owner-local rows of a quadratic mesh: one per vertex (corner, mid-edge
// and centre) and component, satisfied by the solved extension, with the
// strong wall masks on the high-order wall nodes as well (against inflow).
TEST(LevelSetPdeVelocityExtensionHighOrderCells, AlgebraicRowsAreSatisfiedAndInflowWallNodesAreMasked)
{
  for (const auto family :
       {svmp::CellFamily::Quad, svmp::CellFamily::Triangle}) {
    const auto mesh = makeQuadraticBoxMesh(family, 6, /*curve=*/0.03);
    SCOPED_TRACE(family == svmp::CellFamily::Quad ? "Quad9" : "Triangle6");
    const auto s = makeSetup(
        *mesh,
        [](double x, double y) { return y - 0.41 - 0.05 * std::sin(5 * x); },
        [](double x, double y) {
          return std::array<double, 2>{std::sin(2 * x) * std::cosh(y),
                                       std::cos(2 * x) * std::sinh(y)};
        });
    const std::vector<BoundaryVelocityExtensionConstraint> walls{
        {.boundary_label = kSideWall,
         .constrained_components = {true, false, false}},
        {.boundary_label = kBottomWall,
         .constrained_components = {false, true, false}}};
    for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                          PdeVelocityExtensionOperator::LeastSquaresNormal}) {
      std::vector<double> w;
      std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
      PdeVelocityExtensionOptions options;
      options.op = op;
      (void)extendVelocityByPde(
          *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
          std::span<const BoundaryVelocityExtensionConstraint>(walls), options, w,
          &rows);
      ASSERT_EQ(rows.size(), 2u * mesh->n_vertices());
      double max_residual = 0.0;
      for (const auto& row : rows) {
        double residual = w[2 * static_cast<std::size_t>(row.vertex) +
                            static_cast<std::size_t>(row.component)];
        double sum = 0.0;
        bool from_extension = false;
        for (const auto& dep : row.dependencies) {
          const auto index = 2 * static_cast<std::size_t>(dep.vertex) +
                             static_cast<std::size_t>(dep.component);
          const bool source = dep.field == svmp::FE::level_set::
                                               VelocityExtensionDependencyField::
                                                   SourceVelocity;
          residual -= dep.coefficient * (source ? s.source[index] : w[index]);
          sum += dep.coefficient;
          from_extension = from_extension || !source;
        }
        if (from_extension) {
          EXPECT_NEAR(sum, 1.0, 1e-12);  // constants are reproduced
        }
        max_residual = std::max(max_residual, std::abs(residual));
      }
      EXPECT_LT(max_residual, 1e-11)
          << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);

      // Dry vertices on the left wall, mid-edge nodes included, where the
      // flow (u_x > 0) would enter, carry no normal velocity; those of the
      // right wall, where it leaves, keep it.
      std::size_t masked_mid_edge = 0u;
      std::size_t outflow = 0u;
      for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        const auto p = vertexPoint(*mesh, v);
        if (s.known[v] != 0u) {
          continue;
        }
        if (std::abs(p[0] - 1.0) < 1e-12) {
          EXPECT_GT(w[2 * v], 0.0) << "dry outflow-wall vertex " << v;
          ++outflow;
          continue;
        }
        if (std::abs(p[0]) > 1e-12) {
          continue;
        }
        EXPECT_EQ(w[2 * v], 0.0) << "dry inflow-wall vertex " << v;
        const double steps = p[1] * 6.0;
        masked_mid_edge +=
            std::abs(steps - std::round(steps)) > 0.25 ? 1u : 0u;
      }
      EXPECT_GT(masked_mid_edge, 0u);
      EXPECT_GT(outflow, 0u);
    }
  }
}

// Prescribed velocity on the whole boundary of quadratic meshes: every dry
// wall node (corner, mid-edge, face) keeps the source velocity and ties to
// it in its row, so a harmonic quadratic field is reproduced on every
// quadratic cell type.
TEST(LevelSetPdeVelocityExtensionHighOrderCells, PrescribedWallNodesKeepTheSourceVelocity)
{
  for (const auto& [name, mesh] : everyQuadraticCellMesh()) {
    SCOPED_TRACE(name);
    const int dim = mesh->dim();
    const auto s = makeCellSetup(
        *mesh,
        [dim](const std::array<double, 3>& p) {
          return p[static_cast<std::size_t>(dim - 1)] -
                 (dim == 2 ? 0.43 : 0.37);
        },
        [](const std::array<double, 3>& p) {
          return std::array<double, 3>{
              p[0] * p[0] - p[1] * p[1] + 0.3 * p[0] + 0.2 * p[2],
              2.0 * p[0] * p[1] - 0.5 * p[1] + p[1] * p[2] + 0.2,
              p[0] * p[0] - p[2] * p[2] + p[0] * p[1] - 0.7};
        },
        /*boundary_known=*/false);
    std::vector<BoundaryVelocityExtensionConstraint> walls;
    for (const auto label : {kSideWall, kBottomWall, kTopWall}) {
      walls.push_back({.boundary_label = label,
                       .constrained_components = {true, true, true},
                       .prescribed_velocity = true});
    }
    PdeVelocityExtensionOptions options;
    options.op = PdeVelocityExtensionOperator::Harmonic;
    std::vector<double> w;
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
    const auto report = extendVelocityByPde(
        *mesh, svmp::MeshComm::self(), s.phi, s.source, s.components, s.known,
        s.components, std::span<const BoundaryVelocityExtensionConstraint>(walls),
        options, w, &rows);
    EXPECT_GT(report.extension_vertices, 0u);
    EXPECT_GT(report.wall_fixed[0], 0u);
    EXPECT_GT(report.max_prescribed_wall_speed, 0.0);
    EXPECT_LT(report.max_relative_residual, 1e-10);
    EXPECT_LT(maxRowResidual(rows, w, s.source, s.components), 1e-10);
    ASSERT_EQ(w.size(), s.source.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
      EXPECT_NEAR(w[i], s.source[i], 1e-10) << "entry " << i;
    }
    // The dry wall rows are exactly the source rows of the dry vertices.
    std::size_t dry_source_rows = 0u;
    for (const auto& row : rows) {
      dry_source_rows +=
          s.known[static_cast<std::size_t>(row.vertex)] == 0u &&
                  isSourceRow(row)
              ? 1u
              : 0u;
    }
    EXPECT_EQ(dry_source_rows,
              report.wall_fixed[0] * static_cast<std::size_t>(dim));
  }
}

namespace {

std::shared_ptr<svmp::FE::spaces::H1Space> quadraticScalarSpace(
    svmp::CellFamily family)
{
  return std::make_shared<svmp::FE::spaces::H1Space>(
      family == svmp::CellFamily::Quad ? svmp::FE::ElementType::Quad4
                                       : svmp::FE::ElementType::Triangle3,
      /*order=*/2);
}

// The field coefficients of mesh-vertex values (every DOF of a nodal field
// whose nodes are the mesh vertices).
std::vector<svmp::FE::Real> vertexCoefficients(
    const svmp::FE::systems::FESystem& system, svmp::FE::FieldId field,
    const std::vector<double>& vertex_values, std::size_t components)
{
  std::vector<svmp::FE::Real> coefficients(
      static_cast<std::size_t>(system.fieldDofHandler(field).getNumDofs()),
      0.0);
  const auto projection = system.projectMeshVertexValuesToFieldCoefficients(
      field, vertex_values, components, coefficients);
  EXPECT_EQ(projection.unassigned_dofs, 0u);
  return coefficients;
}

} // namespace

// P2 level-set, source and target fields on quadratic cells: the prescribed
// refresh writes the direct extension of the vertex values, at the corner,
// mid-edge and centre DOFs alike.
TEST(LevelSetVelocityExtensionRefresh, PrescribedP2FieldMatchesTheDirectExtension)
{
  using svmp::FE::level_set::LevelSetVelocityExtensionRefreshOptions;
  using svmp::FE::level_set::LevelSetVelocityExtensionRequest;
  using svmp::FE::level_set::PdeVelocityExtensionCaches;

  for (const auto family :
       {svmp::CellFamily::Quad, svmp::CellFamily::Triangle}) {
    SCOPED_TRACE(family == svmp::CellFamily::Quad ? "Quad9" : "Triangle6");
    const auto mesh = makeQuadraticBoxMesh(family, 4, /*curve=*/0.03);
    const auto setup = makeSetup(
        *mesh, [](double x, double y) { return x - 0.41 + 0.05 * y; },
        [](double x, double y) {
          return std::array<double, 2>{1.0 + x * y, 0.5 - 2.0 * y * y};
        });
    const auto expected =
        run(*mesh, setup, PdeVelocityExtensionOperator::Harmonic, {});

    const auto scalar_space = quadraticScalarSpace(family);
    auto vector_space =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
    svmp::FE::systems::FESystem system(mesh);
    const auto prescribed = svmp::FE::systems::FieldSourceKind::PrescribedData;
    const auto phi = system.addField(svmp::FE::systems::FieldSpec{
        .name = "phi", .space = scalar_space, .components = 1,
        .source_kind = prescribed});
    const auto velocity = system.addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity", .space = vector_space, .components = 2,
        .source_kind = prescribed});
    const auto extension = system.addField(svmp::FE::systems::FieldSpec{
        .name = "LevelSetAdvectionVelocity", .space = vector_space,
        .components = 2, .source_kind = prescribed});
    ASSERT_NO_THROW(system.setup());
    system.setPrescribedFieldCoefficients(
        phi, vertexCoefficients(system, phi, setup.phi, 1u));
    system.setPrescribedFieldCoefficients(
        velocity, vertexCoefficients(system, velocity, setup.source, 2u));
    system.setPrescribedFieldCoefficients(
        extension, std::vector<svmp::FE::Real>(
                       static_cast<std::size_t>(
                           system.fieldDofHandler(extension).getNumDofs()),
                       0.0));
    // Every P2 DOF is a mesh vertex.
    EXPECT_EQ(static_cast<std::size_t>(
                  system.fieldDofHandler(phi).getNumDofs()),
              mesh->n_vertices());

    LevelSetVelocityExtensionRequest request{};
    request.level_set_field_name = "phi";
    request.source_velocity_field_name = "Velocity";
    request.target_velocity_field_name = "LevelSetAdvectionVelocity";
    request.extension_method = "pde_harmonic";
    request.enforce_wall_impermeability = false;
    PdeVelocityExtensionCaches caches;
    EXPECT_TRUE(svmp::FE::level_set::refreshLevelSetVelocityExtensions(
        system, *mesh, svmp::FE::systems::SystemStateView{},
        std::span<const LevelSetVelocityExtensionRequest>(&request, 1u),
        LevelSetVelocityExtensionRefreshOptions{}, caches));
    const auto refreshed = svmp::FE::level_set::evaluateVertexField(
        system, *mesh, extension, svmp::FE::systems::SystemStateView{}, 2u,
        "velocity-extension P2 refresh test");
    ASSERT_EQ(refreshed.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      EXPECT_DOUBLE_EQ(refreshed[i], expected[i]) << "value " << i;
    }
  }
}

// The refresh with walls whose velocity is prescribed, P1 on Triangle3 and
// P2 on Quad9 and Triangle6: the source velocity of the dry wall vertices is
// the wall data, and the result equals the direct extension with those
// walls.  Without any wall condition the refresh still refuses.
TEST(LevelSetVelocityExtensionRefresh, PrescribedWallVelocityIsTakenFromTheSource)
{
  using svmp::FE::level_set::LevelSetVelocityExtensionRefreshOptions;
  using svmp::FE::level_set::LevelSetVelocityExtensionRequest;
  using svmp::FE::level_set::PdeVelocityExtensionCaches;

  struct Case {
    const char* name;
    std::shared_ptr<svmp::Mesh> mesh;
    std::shared_ptr<svmp::FE::spaces::H1Space> scalar_space;
  };
  const std::vector<Case> cases{
      {"Triangle3", makeSquareTriangleMesh(4),
       std::make_shared<svmp::FE::spaces::H1Space>(
           svmp::FE::ElementType::Triangle3, /*order=*/1)},
      {"Quad9", makeQuadraticBoxMesh(svmp::CellFamily::Quad, 4, 0.03),
       quadraticScalarSpace(svmp::CellFamily::Quad)},
      {"Triangle6", makeQuadraticBoxMesh(svmp::CellFamily::Triangle, 4, 0.03),
       quadraticScalarSpace(svmp::CellFamily::Triangle)}};
  for (const auto& [name, mesh, scalar_space] : cases) {
    SCOPED_TRACE(name);
    mesh->local_mesh().register_label("side_walls", kSideWall);
    // The side walls move in their normal direction: u_x = 0.6 + 0.4 y there.
    const auto setup = makeSetup(
        *mesh, [](double, double y) { return y - 0.41; },
        [](double x, double y) {
          return std::array<double, 2>{0.6 + 0.4 * y + x * (1 - x),
                                       0.5 - 2.0 * y * y};
        });
    const std::vector<BoundaryVelocityExtensionConstraint> walls{
        {.boundary_label = kSideWall,
         .constrained_components = {true, false, false},
         .prescribed_velocity = true}};
    const auto expected =
        run(*mesh, setup, PdeVelocityExtensionOperator::Harmonic, walls);

    auto vector_space =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
    svmp::FE::systems::FESystem system(mesh);
    const auto prescribed = svmp::FE::systems::FieldSourceKind::PrescribedData;
    const auto phi = system.addField(svmp::FE::systems::FieldSpec{
        .name = "phi", .space = scalar_space, .components = 1,
        .source_kind = prescribed});
    const auto velocity = system.addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity", .space = vector_space, .components = 2,
        .source_kind = prescribed});
    const auto extension = system.addField(svmp::FE::systems::FieldSpec{
        .name = "LevelSetAdvectionVelocity", .space = vector_space,
        .components = 2, .source_kind = prescribed});
    ASSERT_NO_THROW(system.setup());
    system.setPrescribedFieldCoefficients(
        phi, vertexCoefficients(system, phi, setup.phi, 1u));
    system.setPrescribedFieldCoefficients(
        velocity, vertexCoefficients(system, velocity, setup.source, 2u));
    system.setPrescribedFieldCoefficients(
        extension, std::vector<svmp::FE::Real>(
                       static_cast<std::size_t>(
                           system.fieldDofHandler(extension).getNumDofs()),
                       0.0));

    LevelSetVelocityExtensionRequest request{};
    request.level_set_field_name = "phi";
    request.source_velocity_field_name = "Velocity";
    request.target_velocity_field_name = "LevelSetAdvectionVelocity";
    request.extension_method = "pde_harmonic";
    request.enforce_wall_impermeability = true;
    PdeVelocityExtensionCaches caches;
    try {
      (void)svmp::FE::level_set::refreshLevelSetVelocityExtensions(
          system, *mesh, svmp::FE::systems::SystemStateView{},
          std::span<const LevelSetVelocityExtensionRequest>(&request, 1u),
          LevelSetVelocityExtensionRefreshOptions{}, caches);
      ADD_FAILURE() << "wall impermeability without walls accepted";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find("with a prescribed velocity"),
                std::string::npos)
          << error.what();
    }
    request.wall_constraints.push_back(
        LevelSetVelocityExtensionRequest::WallConstraint{
            .face_name = "side_walls",
            .effective_direction = {1, 0},
            .prescribed_velocity = true});
    EXPECT_TRUE(svmp::FE::level_set::refreshLevelSetVelocityExtensions(
        system, *mesh, svmp::FE::systems::SystemStateView{},
        std::span<const LevelSetVelocityExtensionRequest>(&request, 1u),
        LevelSetVelocityExtensionRefreshOptions{}, caches));
    const auto refreshed = svmp::FE::level_set::evaluateVertexField(
        system, *mesh, extension, svmp::FE::systems::SystemStateView{}, 2u,
        "velocity-extension prescribed-wall refresh test");
    ASSERT_EQ(refreshed.size(), expected.size());
    std::size_t dry_wall_vertices = 0u;
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
      EXPECT_DOUBLE_EQ(refreshed[2 * v], expected[2 * v]) << "vertex " << v;
      EXPECT_DOUBLE_EQ(refreshed[2 * v + 1], expected[2 * v + 1])
          << "vertex " << v;
      const auto p = vertexPoint(*mesh, v);
      if (setup.known[v] == 0u && (p[0] < 1e-12 || p[0] > 1 - 1e-12)) {
        ++dry_wall_vertices;
        EXPECT_DOUBLE_EQ(refreshed[2 * v], setup.source[2 * v])
            << "dry side-wall vertex " << v;
      }
    }
    EXPECT_GT(dry_wall_vertices, 0u);
  }
}

// A P1 field on quadratic cells has no DOF at the mid-edge and centre
// vertices: the refresh names the requirement instead of extending a
// partial node set.
TEST(LevelSetVelocityExtensionRefresh, RejectsFieldsWhoseNodesAreNotTheMeshVertices)
{
  using svmp::FE::level_set::LevelSetVelocityExtensionRefreshOptions;
  using svmp::FE::level_set::LevelSetVelocityExtensionRequest;
  using svmp::FE::level_set::PdeVelocityExtensionCaches;

  const auto mesh = makeQuadraticBoxMesh(svmp::CellFamily::Quad, 2);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  svmp::FE::systems::FESystem system(mesh);
  const auto prescribed = svmp::FE::systems::FieldSourceKind::PrescribedData;
  (void)system.addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1,
      .source_kind = prescribed});
  (void)system.addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity", .space = vector_space, .components = 2,
      .source_kind = prescribed});
  (void)system.addField(svmp::FE::systems::FieldSpec{
      .name = "LevelSetAdvectionVelocity", .space = vector_space,
      .components = 2, .source_kind = prescribed});
  ASSERT_NO_THROW(system.setup());
  LevelSetVelocityExtensionRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.extension_method = "pde_harmonic";
  request.enforce_wall_impermeability = false;
  PdeVelocityExtensionCaches caches;
  try {
    (void)svmp::FE::level_set::refreshLevelSetVelocityExtensions(
        system, *mesh, svmp::FE::systems::SystemStateView{},
        std::span<const LevelSetVelocityExtensionRequest>(&request, 1u),
        LevelSetVelocityExtensionRefreshOptions{}, caches);
    ADD_FAILURE() << "P1 fields on Quad9 cells accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("at every mesh vertex"),
              std::string::npos)
        << error.what();
  }
}

// The constraint kernel on quadratic cells: rows of mid-edge and centre
// vertices resolve to the edge and cell-interior DOFs whose node they are,
// the kernel's sparsity holds every coupling of the rows, and the residual
// vanishes at the solved extension.
TEST(LevelSetVelocityExtensionConstraint, QuadraticCellRowsResolveEveryNodeDof)
{
  for (const auto family :
       {svmp::CellFamily::Quad, svmp::CellFamily::Triangle}) {
    SCOPED_TRACE(family == svmp::CellFamily::Quad ? "Quad9" : "Triangle6");
    const auto mesh = makeQuadraticBoxMesh(family, 4, /*curve=*/0.03);
    const auto s = makeSetup(
        *mesh,
        [](double x, double y) { return y - 0.41 - 0.05 * std::sin(5 * x); },
        [](double x, double y) {
          return std::array<double, 2>{std::sin(2 * x) * std::cosh(y),
                                       std::cos(2 * x) * std::sinh(y)};
        });
    const std::vector<BoundaryVelocityExtensionConstraint> walls{
        {.boundary_label = kSideWall,
         .constrained_components = {true, false, false}},
        {.boundary_label = kBottomWall,
         .constrained_components = {false, true, false}}};
    std::vector<double> w;
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
    (void)extendVelocityByPde(
        *mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
        std::span<const BoundaryVelocityExtensionConstraint>(walls),
        PdeVelocityExtensionOptions{}, w, &rows);

    const auto scalar_space = quadraticScalarSpace(family);
    auto vector_space =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
    svmp::FE::systems::FESystem system(mesh);
    const auto velocity = system.addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity", .space = vector_space, .components = 2});
    const auto extension = system.addField(svmp::FE::systems::FieldSpec{
        .name = "LevelSetAdvectionVelocity", .space = vector_space,
        .components = 2});
    ASSERT_NO_THROW(system.setup());

    svmp::FE::level_set::LevelSetVelocityExtensionConstraintKernel kernel({
        .extension_field = extension,
        .source_velocity_field = velocity,
        .components = 2,
        .operator_tag = "equations",
    });
    kernel.setFrozenRows(rows, /*revision=*/1u);
    const auto n = system.dofHandler().getNumDofs();
    svmp::FE::sparsity::SparsityPattern pattern(n);
    ASSERT_NO_THROW(kernel.addSparsityCouplings(system, pattern));
    pattern.finalize();

    std::vector<svmp::FE::Real> u(static_cast<std::size_t>(n), 0.0);
    const auto place = [&](svmp::FE::FieldId field,
                           const std::vector<double>& vertex_values) {
      const auto coefficients =
          vertexCoefficients(system, field, vertex_values, 2u);
      const auto offset = system.fieldDofOffset(field);
      for (std::size_t i = 0; i < coefficients.size(); ++i) {
        u[static_cast<std::size_t>(offset) + i] = coefficients[i];
      }
    };
    place(velocity, s.source);
    place(extension, w);
    svmp::FE::systems::SystemStateView state;
    state.u = std::span<const svmp::FE::Real>(u);
    svmp::FE::assembly::DenseMatrixView jacobian(n);
    svmp::FE::assembly::DenseVectorView residual(n);
    jacobian.zero();
    residual.zero();
    svmp::FE::systems::AssemblyRequest request;
    request.op = "equations";
    request.want_matrix = true;
    request.want_vector = true;
    request.suppress_constraint_inhomogeneity = true;
    (void)kernel.assemble(system, request, state, &jacobian, &residual);

    const auto begin = system.fieldDofOffset(extension);
    const auto end =
        begin + system.fieldDofHandler(extension).getNumDofs();
    double max_residual = 0.0;
    std::size_t missing_couplings = 0u;
    for (svmp::FE::GlobalIndex row = 0; row < n; ++row) {
      if (row < begin || row >= end) {
        EXPECT_EQ(residual.getVectorEntry(row), 0.0) << "row " << row;
        continue;
      }
      // One row per extension DOF: every P2 DOF is some vertex's.
      EXPECT_EQ(jacobian(row, row), 1.0) << "row " << row;
      max_residual =
          std::max(max_residual, std::abs(residual.getVectorEntry(row)));
      for (svmp::FE::GlobalIndex column = 0; column < n; ++column) {
        if (jacobian(row, column) != 0.0 && !pattern.hasEntry(row, column)) {
          ++missing_couplings;
        }
      }
    }
    EXPECT_LT(max_residual, 1e-11);
    EXPECT_EQ(missing_couplings, 0u);
  }
}

// Cells FE has no Lagrange element for (here a serendipity quadrilateral)
// still fail on every rank with a message that names them.
TEST(LevelSetPdeVelocityExtension, RejectsUnsupportedDryCellsByName)
{
  svmp::CellShape quad8{};
  quad8.family = svmp::CellFamily::Quad;
  quad8.num_corners = 4;
  quad8.order = 2;
  const auto mesh = makeCellMesh(
      2,
      {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0,
       0.0, 0.5},
      {{0, 1, 2, 3, 4, 5, 6, 7}}, {quad8});
  auto s = makeCellSetup(
      *mesh, [](const std::array<double, 3>& p) { return p[0] - 0.25; },
      [](const std::array<double, 3>&) {
        return std::array<double, 3>{1.0, 1.0, 0.0};
      },
      /*boundary_known=*/false);
  // Only the wet vertices are known, so the cell holds dry vertices.
  for (std::size_t v = 0; v < s.known.size(); ++v) {
    s.known[v] = s.phi[v] < 0.0 ? 1u : 0u;
  }
  try {
    (void)runCells(*mesh, s, PdeVelocityExtensionOperator::Harmonic);
    ADD_FAILURE() << "unsupported dry cell accepted";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("Quad cell with 8 vertices (order 2)"),
              std::string::npos)
        << message;
    EXPECT_NE(message.find("requires Lagrange cells"), std::string::npos)
        << message;
  }
}

TEST(LevelSetPdeVelocityExtension, AlgebraicRowsAreSatisfiedByTheSolvedExtension)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto s = makeSetup(
      *mesh, [](double x, double y) { return y - 0.41 - 0.05 * std::sin(5 * x); },
      [](double x, double y) {
        return std::array<double, 2>{std::sin(2 * x) * std::cosh(y),
                                     std::cos(2 * x) * std::sinh(y)};
      });
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kSideWall, .constrained_components = {true, false, false}},
      {.boundary_label = kBottomWall, .constrained_components = {false, true, false}}};
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    std::vector<double> w;
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
    PdeVelocityExtensionOptions options;
    options.op = op;
    (void)extendVelocityByPde(*mesh, svmp::MeshComm::self(), s.phi, s.source, 2u,
                              s.known, 2u,
                              std::span<const BoundaryVelocityExtensionConstraint>(walls),
                              options, w, &rows);
    ASSERT_EQ(rows.size(), 2u * mesh->n_vertices());
    double max_residual = 0.0;
    bool harmonic_rows_are_convex = true;
    for (const auto& row : rows) {
      double residual = w[2 * static_cast<std::size_t>(row.vertex) +
                          static_cast<std::size_t>(row.component)];
      double sum = 0.0;
      bool from_extension = false;
      for (const auto& dep : row.dependencies) {
        const auto index = 2 * static_cast<std::size_t>(dep.vertex) +
                           static_cast<std::size_t>(dep.component);
        const bool source = dep.field ==
            svmp::FE::level_set::VelocityExtensionDependencyField::SourceVelocity;
        residual -= dep.coefficient * (source ? s.source[index] : w[index]);
        sum += dep.coefficient;
        from_extension = from_extension || !source;
        harmonic_rows_are_convex = harmonic_rows_are_convex && dep.coefficient >= -1e-14;
      }
      if (from_extension) {
        EXPECT_NEAR(sum, 1.0, 1e-12);  // constants are reproduced
      }
      max_residual = std::max(max_residual, std::abs(residual));
    }
    EXPECT_LT(max_residual, 1e-11)
        << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);
    if (op == PdeVelocityExtensionOperator::Harmonic) {
      // Right-triangle P1 stiffness has nonpositive off-diagonals: each dry
      // value is a convex combination of its neighbors.
      EXPECT_TRUE(harmonic_rows_are_convex);
    }
  }
}

namespace {

using svmp::FE::level_set::PdeVelocityExtensionCache;
using svmp::FE::level_set::PdeVelocityExtensionMeshRevisions;
using svmp::FE::level_set::PdeVelocityExtensionReport;
using ExtensionRows =
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>;

struct CachedRun {
  std::vector<double> extended;
  ExtensionRows rows;
  PdeVelocityExtensionReport report;
};

CachedRun runCached(const svmp::Mesh& mesh, const Setup& s,
                    PdeVelocityExtensionOperator op,
                    const std::vector<BoundaryVelocityExtensionConstraint>& walls,
                    PdeVelocityExtensionCache* cache,
                    const PdeVelocityExtensionMeshRevisions& revisions = {},
                    bool with_rows = true, int band_layers = 0)
{
  CachedRun out;
  PdeVelocityExtensionOptions options;
  options.op = op;
  options.band_layers = band_layers;
  options.enforce_wall_impermeability = !walls.empty();
  out.report = extendVelocityByPde(
      mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
      std::span<const BoundaryVelocityExtensionConstraint>(walls), options,
      out.extended, with_rows ? &out.rows : nullptr, cache, revisions);
  return out;
}

bool sameBits(double a, double b)
{
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// Extension values, rows and solve metrics agree bit for bit.
void expectBitwiseEqual(const CachedRun& a, const CachedRun& b)
{
  ASSERT_EQ(a.extended.size(), b.extended.size());
  for (std::size_t i = 0; i < a.extended.size(); ++i) {
    EXPECT_TRUE(sameBits(a.extended[i], b.extended[i])) << "entry " << i;
  }
  ASSERT_EQ(a.rows.size(), b.rows.size());
  for (std::size_t r = 0; r < a.rows.size(); ++r) {
    const auto& ra = a.rows[r];
    const auto& rb = b.rows[r];
    EXPECT_EQ(ra.vertex, rb.vertex);
    EXPECT_EQ(ra.component, rb.component);
    ASSERT_EQ(ra.dependencies.size(), rb.dependencies.size()) << "row " << r;
    for (std::size_t d = 0; d < ra.dependencies.size(); ++d) {
      EXPECT_EQ(ra.dependencies[d].field, rb.dependencies[d].field);
      EXPECT_EQ(ra.dependencies[d].vertex, rb.dependencies[d].vertex);
      EXPECT_EQ(ra.dependencies[d].component, rb.dependencies[d].component);
      EXPECT_TRUE(sameBits(ra.dependencies[d].coefficient,
                           rb.dependencies[d].coefficient))
          << "row " << r << " dependency " << d;
    }
  }
  EXPECT_TRUE(sameBits(a.report.max_relative_residual,
                       b.report.max_relative_residual));
  EXPECT_TRUE(sameBits(a.report.max_extended_speed, b.report.max_extended_speed));
  EXPECT_EQ(a.report.unknowns, b.report.unknowns);
  EXPECT_EQ(a.report.wall_fixed, b.report.wall_fixed);
  EXPECT_EQ(a.report.extension_cells, b.report.extension_cells);
}

const std::vector<BoundaryVelocityExtensionConstraint>& cacheTestWalls()
{
  static const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kSideWall, .constrained_components = {true, false, false}},
      {.boundary_label = kBottomWall, .constrained_components = {false, true, false}}};
  return walls;
}

double wavyPhi(double x, double y) { return y - 0.41 - 0.05 * std::sin(5 * x); }

// The flows of the cache tests leave through both side walls, so their
// homogeneous walls hold no dry vertex and every call solves once.
std::array<double, 2> firstVelocity(double x, double y)
{
  return {std::sin(2 * x - 1) * std::cosh(y), std::cos(2 * x - 1) * std::sinh(y)};
}

std::array<double, 2> secondVelocity(double x, double y)
{
  return {(x - 0.5) * (1.0 + 0.8 * y), 1.1 + 0.25 * std::cos(3 * x)};
}

} // namespace

TEST(LevelSetPdeVelocityExtensionCache, ReusesTheFactorizationWhileTheKeyIsUnchanged)
{
  const auto mesh = makeSquareTriangleMesh(10);
  const auto first = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto second = makeSetup(*mesh, wavyPhi, secondVelocity);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;

  PdeVelocityExtensionCache cache;
  EXPECT_TRUE(cache.empty());
  const auto miss = runCached(*mesh, first, op, walls, &cache);
  EXPECT_FALSE(miss.report.reused_factorization);
  EXPECT_FALSE(cache.empty());
  EXPECT_EQ(cache.statistics().misses, 1u);
  EXPECT_EQ(cache.statistics().hits, 0u);
  EXPECT_GT(cache.statistics().bytes, 0u);

  // A new velocity with the same mesh, known set and walls reuses everything.
  const auto hit = runCached(*mesh, second, op, walls, &cache);
  EXPECT_TRUE(hit.report.reused_factorization);
  const auto hit_again = runCached(*mesh, first, op, walls, &cache);
  EXPECT_TRUE(hit_again.report.reused_factorization);
  // A call without rows (prescribed coupling) reuses the same entry.
  const auto hit_without_rows =
      runCached(*mesh, second, op, walls, &cache, {}, /*with_rows=*/false);
  EXPECT_TRUE(hit_without_rows.report.reused_factorization);
  EXPECT_TRUE(hit_without_rows.rows.empty());
  EXPECT_EQ(cache.statistics().misses, 1u);
  EXPECT_EQ(cache.statistics().hits, 3u);
  EXPECT_GE(cache.statistics().peak_bytes, cache.statistics().bytes);

  const auto first_reference = runCached(*mesh, first, op, walls, nullptr);
  const auto second_reference = runCached(*mesh, second, op, walls, nullptr);
  EXPECT_FALSE(first_reference.report.reused_factorization);
  expectBitwiseEqual(miss, first_reference);
  expectBitwiseEqual(hit, second_reference);
  expectBitwiseEqual(hit_again, first_reference);
  ASSERT_EQ(hit_without_rows.extended.size(), second_reference.extended.size());
  for (std::size_t i = 0; i < hit_without_rows.extended.size(); ++i) {
    EXPECT_TRUE(sameBits(hit_without_rows.extended[i],
                         second_reference.extended[i]));
  }
}

TEST(LevelSetPdeVelocityExtensionCache, RefactorsWhenTheKnownSetWallsOrMeshChange)
{
  const auto mesh = makeSquareTriangleMesh(10);
  const auto base = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  PdeVelocityExtensionCache cache(1u);   // each change evicts the previous entry

  const auto expect_miss_matching_reference =
      [&](const svmp::Mesh& m, const auto& s,
          const std::vector<BoundaryVelocityExtensionConstraint>& w,
          const PdeVelocityExtensionMeshRevisions& revisions,
          const char* what) {
        SCOPED_TRACE(what);
        const auto cached = runCached(m, s, op, w, &cache, revisions);
        EXPECT_FALSE(cached.report.reused_factorization);
        expectBitwiseEqual(cached, runCached(m, s, op, w, nullptr));
        const auto again = runCached(m, s, op, w, &cache, revisions);
        EXPECT_TRUE(again.report.reused_factorization);
        expectBitwiseEqual(again, cached);
      };

  expect_miss_matching_reference(*mesh, base, walls, {}, "initial");

  // Known set: one more dry interior vertex becomes known.
  auto more_known = base;
  bool marked = false;
  for (std::size_t v = 0; v < mesh->n_vertices() && !marked; ++v) {
    const auto p = vertexPoint(*mesh, v);
    if (more_known.known[v] == 0u && p[0] > 0.25 && p[0] < 0.75 && p[1] > 0.7) {
      more_known.known[v] = 1u;
      marked = true;
    }
  }
  ASSERT_TRUE(marked);
  expect_miss_matching_reference(*mesh, more_known, walls, {}, "known set");
  expect_miss_matching_reference(*mesh, base, walls, {}, "known set restored");

  // A different mesh with the same topology and the same revisions: the
  // element matrices differ, so the content key differs.
  const auto moved = makeSquareTriangleMesh(10, /*interior_shift=*/0.02);
  const auto moved_setup = makeSetup(*moved, wavyPhi, firstVelocity);
  expect_miss_matching_reference(*moved, moved_setup, walls, {}, "moved mesh");
  expect_miss_matching_reference(*mesh, base, walls, {}, "original mesh");

  // Band truncation changes the dry region.
  {
    SCOPED_TRACE("band layers");
    const auto banded = runCached(*mesh, base, op, walls, &cache, {}, true, 2);
    EXPECT_FALSE(banded.report.reused_factorization);
    expectBitwiseEqual(banded,
                       runCached(*mesh, base, op, walls, nullptr, {}, true, 2));
  }

  // Walls: the side walls alone, then no wall condition, then the same
  // masks with a prescribed velocity (same matrix, other rows and data).
  const std::vector<BoundaryVelocityExtensionConstraint> side_only{walls.front()};
  expect_miss_matching_reference(*mesh, base, side_only, {}, "walls");
  expect_miss_matching_reference(*mesh, base, {}, {}, "no walls");
  auto prescribed_walls = walls;
  prescribed_walls.front().prescribed_velocity = true;
  expect_miss_matching_reference(*mesh, base, prescribed_walls, {},
                                 "prescribed wall velocity");
  expect_miss_matching_reference(*mesh, base, walls, {}, "walls restored");

  // Mesh revisions: any revision change refactors.
  expect_miss_matching_reference(*mesh, base, walls,
                                 PdeVelocityExtensionMeshRevisions{.geometry = 1u},
                                 "geometry revision");
  expect_miss_matching_reference(
      *mesh, base, walls,
      PdeVelocityExtensionMeshRevisions{.geometry = 1u, .topology = 2u},
      "topology revision");
  expect_miss_matching_reference(
      *mesh, base, walls,
      PdeVelocityExtensionMeshRevisions{
          .geometry = 1u, .topology = 2u, .ownership = 3u},
      "ownership revision");
  expect_miss_matching_reference(
      *mesh, base, walls,
      PdeVelocityExtensionMeshRevisions{
          .geometry = 1u, .topology = 2u, .ownership = 3u, .numbering = 4u},
      "numbering revision");
}

// A time-dependent wall velocity, as in the traveling-interface MMS: a
// uniform flow U(t) with the exact velocity prescribed on the side and
// bottom walls.  The wall data change from step to step but the matrix does
// not, so the factorization is reused; the extension is U(t) everywhere and
// equals the uncached solve bit for bit.
TEST(LevelSetPdeVelocityExtensionCache, PrescribedWallVelocityChangesReuseTheFactorization)
{
  const auto mesh = makeSquareTriangleMesh(10);
  std::vector<BoundaryVelocityExtensionConstraint> walls;
  for (const auto label : {kSideWall, kBottomWall}) {
    walls.push_back({.boundary_label = label,
                     .constrained_components = {true, true, true},
                     .prescribed_velocity = true});
  }
  PdeVelocityExtensionCache cache;
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    SCOPED_TRACE(svmp::FE::level_set::pdeVelocityExtensionOperatorName(op));
    cache.clear();
    for (const double t : {0.0, 0.1, 0.35}) {
      const double U = 0.1 * std::cos(2.0 * std::numbers::pi * t);
      const auto s = makeSetup(
          *mesh, wavyPhi,
          [U](double, double) { return std::array<double, 2>{U, 0.0}; });
      const auto cached = runCached(*mesh, s, op, walls, &cache);
      EXPECT_EQ(cached.report.reused_factorization, t > 0.0);
      expectBitwiseEqual(cached, runCached(*mesh, s, op, walls, nullptr));
      for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        EXPECT_NEAR(cached.extended[2 * v], U, 1e-13) << "vertex " << v;
        EXPECT_NEAR(cached.extended[2 * v + 1], 0.0, 1e-13) << "vertex " << v;
      }
    }
  }
}

TEST(LevelSetPdeVelocityExtensionCache, NormalOperatorReusesOnlyIdenticalNormals)
{
  const auto mesh = makeSquareTriangleMesh(10);
  // Tilted flat interface; a field linear in t = x + 0.2 y is constant along
  // the normals and is therefore reproduced exactly.
  const auto phi = [](double x, double y) { return (y - 0.4) - 0.2 * (x - 0.5); };
  const auto linear_u = [](double x, double y) {
    const double t = x + 0.2 * y;
    return std::array<double, 2>{0.7 - 1.3 * t, 0.1 + 2.2 * t};
  };
  const auto op = PdeVelocityExtensionOperator::LeastSquaresNormal;
  const auto first = makeSetup(*mesh, phi, firstVelocity);
  const auto linear = makeSetup(*mesh, phi, linear_u);
  PdeVelocityExtensionCache cache;

  const auto miss = runCached(*mesh, first, op, {}, &cache);
  EXPECT_FALSE(miss.report.reused_factorization);
  expectBitwiseEqual(miss, runCached(*mesh, first, op, {}, nullptr));

  const auto hit = runCached(*mesh, linear, op, {}, &cache);
  EXPECT_TRUE(hit.report.reused_factorization);
  expectBitwiseEqual(hit, runCached(*mesh, linear, op, {}, nullptr));
  EXPECT_LT(hit.report.max_relative_residual, 1e-10);
  for (std::size_t i = 0; i < hit.extended.size(); ++i) {
    EXPECT_NEAR(hit.extended[i], linear.source[i], 1e-11) << "entry " << i;
  }

  // Doubling phi is exact in binary and leaves every normal bitwise
  // unchanged: the matrix is identical and is reused.
  auto doubled = linear;
  for (auto& value : doubled.phi) {
    value *= 2.0;
  }
  const auto doubled_hit = runCached(*mesh, doubled, op, {}, &cache);
  EXPECT_TRUE(doubled_hit.report.reused_factorization);
  expectBitwiseEqual(doubled_hit, runCached(*mesh, doubled, op, {}, nullptr));

  // Bending phi in the dry region keeps the known set but changes the
  // normals there: the operator is refactored.
  auto bent = linear;
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    const auto p = vertexPoint(*mesh, v);
    if (p[1] > 0.7) {
      bent.phi[v] += 0.1 * (p[0] - 0.5) * (p[1] - 0.7);
    }
  }
  const auto bent_miss = runCached(*mesh, bent, op, {}, &cache);
  EXPECT_FALSE(bent_miss.report.reused_factorization);
  expectBitwiseEqual(bent_miss, runCached(*mesh, bent, op, {}, nullptr));
  EXPECT_EQ(cache.statistics().hits, 2u);
  EXPECT_EQ(cache.statistics().misses, 2u);
}

TEST(LevelSetPdeVelocityExtensionCache, CachedAndUncachedResultsAreBitwiseIdentical)
{
  const auto mesh = makeSquareTriangleMesh(12);
  const auto first = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto second = makeSetup(*mesh, wavyPhi, secondVelocity);
  const std::vector<BoundaryVelocityExtensionConstraint> no_walls;
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    for (const auto* walls : {&cacheTestWalls(), &no_walls}) {
      for (const bool with_rows : {true, false}) {
        for (const int band_layers : {0, 3}) {
          SCOPED_TRACE(std::string(svmp::FE::level_set::pdeVelocityExtensionOperatorName(op)) +
                       (walls->empty() ? " no walls" : " walls") +
                       (with_rows ? " rows" : " no rows") + " band " +
                       std::to_string(band_layers));
          PdeVelocityExtensionCache cache;
          const auto miss = runCached(*mesh, first, op, *walls, &cache, {},
                                      with_rows, band_layers);
          const auto hit = runCached(*mesh, second, op, *walls, &cache, {},
                                     with_rows, band_layers);
          EXPECT_FALSE(miss.report.reused_factorization);
          EXPECT_TRUE(hit.report.reused_factorization);
          expectBitwiseEqual(miss, runCached(*mesh, first, op, *walls, nullptr,
                                             {}, with_rows, band_layers));
          expectBitwiseEqual(hit, runCached(*mesh, second, op, *walls, nullptr,
                                            {}, with_rows, band_layers));
        }
      }
    }
  }
}

TEST(LevelSetPdeVelocityExtensionCache, RowsAreBuiltOnFirstRequestAfterAReuse)
{
  const auto mesh = makeSquareTriangleMesh(10);
  const auto first = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto second = makeSetup(*mesh, wavyPhi, secondVelocity);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  PdeVelocityExtensionCache cache;
  const auto without_rows =
      runCached(*mesh, first, op, walls, &cache, {}, /*with_rows=*/false);
  EXPECT_FALSE(without_rows.report.reused_factorization);
  const auto with_rows = runCached(*mesh, second, op, walls, &cache);
  EXPECT_TRUE(with_rows.report.reused_factorization);
  EXPECT_FALSE(with_rows.rows.empty());
  expectBitwiseEqual(with_rows, runCached(*mesh, second, op, walls, nullptr));
  const auto rows_again = runCached(*mesh, first, op, walls, &cache);
  EXPECT_TRUE(rows_again.report.reused_factorization);
  expectBitwiseEqual(rows_again, runCached(*mesh, first, op, walls, nullptr));
}

TEST(LevelSetPdeVelocityExtensionCache, AFailedCallLeavesTheCacheEmpty)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto good = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  PdeVelocityExtensionCache cache;
  (void)runCached(*mesh, good, op, walls, &cache);
  ASSERT_FALSE(cache.empty());

  // Same key, but a non-finite known velocity: the call throws and drops the
  // cached entry.
  auto bad = good;
  std::size_t known_vertex = mesh->n_vertices();
  for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
    if (bad.known[v] != 0u) {
      known_vertex = v;
      break;
    }
  }
  ASSERT_LT(known_vertex, mesh->n_vertices());
  bad.source[2 * known_vertex] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)runCached(*mesh, bad, op, walls, &cache), std::runtime_error);
  EXPECT_TRUE(cache.empty());
  EXPECT_EQ(cache.statistics().bytes, 0u);

  const auto rebuilt = runCached(*mesh, good, op, walls, &cache);
  EXPECT_FALSE(rebuilt.report.reused_factorization);
  expectBitwiseEqual(rebuilt, runCached(*mesh, good, op, walls, nullptr));

  // A failure on the build path leaves no entry either.
  const std::vector<BoundaryVelocityExtensionConstraint> tangential{
      {.boundary_label = kSideWall, .constrained_components = {false, true, false}}};
  EXPECT_THROW((void)runCached(*mesh, good, op, tangential, &cache),
               std::runtime_error);
  EXPECT_TRUE(cache.empty());
}

namespace {

// Sets an environment variable for the lifetime of the object.
class ScopedEnvironment {
public:
  ScopedEnvironment(const char* name, const char* value) : name_(name)
  {
    if (const char* previous = std::getenv(name); previous != nullptr) {
      previous_ = std::string(previous);
    }
    ::setenv(name, value, 1);
  }
  ~ScopedEnvironment()
  {
    if (previous_.has_value()) {
      ::setenv(name_, previous_->c_str(), 1);
    } else {
      ::unsetenv(name_);
    }
  }
  ScopedEnvironment(const ScopedEnvironment&) = delete;
  ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

private:
  const char* name_;
  std::optional<std::string> previous_;
};

// Known set of the wavy interface plus the interior vertices with
// x in (x0, x1) and y > 0.7 (a dry patch that becomes known).
Setup patchedSetup(const svmp::Mesh& mesh, double x0, double x1)
{
  auto s = makeSetup(mesh, wavyPhi, firstVelocity);
  for (std::size_t v = 0; v < mesh.n_vertices(); ++v) {
    const auto p = vertexPoint(mesh, v);
    if (p[0] > x0 && p[0] < x1 && p[1] > 0.7 && p[1] < 0.95) {
      s.known[v] = 1u;
    }
  }
  return s;
}

CachedRun runWithFactorization(
    const svmp::Mesh& mesh, const Setup& s, PdeVelocityExtensionOperator op,
    const std::vector<BoundaryVelocityExtensionConstraint>& walls,
    PdeVelocityExtensionCache* cache,
    svmp::FE::level_set::PdeVelocityExtensionFactorization factorization)
{
  CachedRun out;
  PdeVelocityExtensionOptions options;
  options.op = op;
  options.enforce_wall_impermeability = !walls.empty();
  options.factorization = factorization;
  out.report = extendVelocityByPde(
      mesh, svmp::MeshComm::self(), s.phi, s.source, 2u, s.known, 2u,
      std::span<const BoundaryVelocityExtensionConstraint>(walls), options,
      out.extended, &out.rows, cache, {});
  return out;
}

} // namespace

TEST(LevelSetPdeVelocityExtensionCache, KeepsRecentEntriesUpToItsCapacity)
{
  const auto mesh = makeSquareTriangleMesh(10);
  const auto a = patchedSetup(*mesh, 0.05, 0.3);
  const auto b = patchedSetup(*mesh, 0.35, 0.6);
  const auto c = patchedSetup(*mesh, 0.65, 0.95);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  PdeVelocityExtensionCache cache(2u);
  EXPECT_EQ(cache.capacity(false), 2u);
  EXPECT_EQ(cache.capacity(true), 2u);

  struct Step {
    const decltype(a)* setup;
    bool hit;
    std::size_t entries;
    const char* what;
  };
  // Most recently used first: A, B -> [B A]; A -> [A B]; B -> [B A];
  // C evicts A -> [C B]; A evicts B -> [A C]; C -> [C A]; B evicts A.
  const std::vector<Step> steps{
      {&a, false, 1u, "A"},       {&b, false, 2u, "B"},
      {&a, true, 2u, "A again"},  {&b, true, 2u, "B again"},
      {&c, false, 2u, "C"},       {&a, false, 2u, "A evicted"},
      {&c, true, 2u, "C kept"},   {&b, false, 2u, "B evicted"}};
  std::uint64_t hits = 0u;
  for (const auto& step : steps) {
    SCOPED_TRACE(step.what);
    const auto cached = runCached(*mesh, *step.setup, op, walls, &cache);
    EXPECT_EQ(cached.report.reused_factorization, step.hit);
    EXPECT_FALSE(cached.report.distributed_solves);
    EXPECT_EQ(cached.report.cache_entries, step.entries);
    EXPECT_EQ(cache.size(), step.entries);
    expectBitwiseEqual(cached, runCached(*mesh, *step.setup, op, walls, nullptr));
    hits += step.hit ? 1u : 0u;
  }
  EXPECT_EQ(cache.statistics().hits, hits);
  EXPECT_EQ(cache.statistics().misses, steps.size() - hits);
  EXPECT_GE(cache.statistics().peak_bytes, cache.statistics().bytes);

  // Capacity 1 keeps only the last entry.
  PdeVelocityExtensionCache single(1u);
  EXPECT_FALSE(runCached(*mesh, a, op, walls, &single).report.reused_factorization);
  EXPECT_FALSE(runCached(*mesh, b, op, walls, &single).report.reused_factorization);
  EXPECT_FALSE(runCached(*mesh, a, op, walls, &single).report.reused_factorization);
  EXPECT_TRUE(runCached(*mesh, a, op, walls, &single).report.reused_factorization);
  EXPECT_EQ(single.size(), 1u);

  // The capacity is clamped to [1, kMaxEntries]; the environment sets the
  // default, which otherwise depends on distributed solves.
  EXPECT_EQ(PdeVelocityExtensionCache(0u).capacity(false), 1u);
  EXPECT_EQ(PdeVelocityExtensionCache(100u).capacity(true),
            PdeVelocityExtensionCache::kMaxEntries);
  {
    ScopedEnvironment entries("SVMP_PDE_EXTENSION_CACHE_ENTRIES", "5");
    EXPECT_EQ(PdeVelocityExtensionCache().capacity(false), 5u);
    EXPECT_EQ(PdeVelocityExtensionCache().capacity(true), 5u);
  }
  {
    ScopedEnvironment entries("SVMP_PDE_EXTENSION_CACHE_ENTRIES", "bogus");
    EXPECT_EQ(PdeVelocityExtensionCache().capacity(false),
              PdeVelocityExtensionCache::kDefaultEntries);
    EXPECT_EQ(PdeVelocityExtensionCache().capacity(true),
              PdeVelocityExtensionCache::kDefaultDistributedEntries);
  }
}

// The default capacity is the larger of the default entries and the most
// systems one call has solved, at most kMaxEntries; clearing the entries keeps
// the count, and a fixed capacity (constructor or environment) is kept.
TEST(LevelSetPdeVelocityExtensionCache, DefaultCapacityFollowsTheMostSystemsOfOneCall)
{
  ScopedEnvironment unset("SVMP_PDE_EXTENSION_CACHE_ENTRIES", "");
  PdeVelocityExtensionCache cache;
  EXPECT_EQ(cache.capacity(false), PdeVelocityExtensionCache::kDefaultEntries);
  EXPECT_EQ(cache.capacity(true), PdeVelocityExtensionCache::kDefaultDistributedEntries);
  cache.noteSystemsPerCall(1u);
  EXPECT_EQ(cache.capacity(false), PdeVelocityExtensionCache::kDefaultEntries);
  EXPECT_EQ(cache.capacity(true), PdeVelocityExtensionCache::kDefaultDistributedEntries);
  cache.noteSystemsPerCall(3u);
  EXPECT_EQ(cache.capacity(false), 3u);
  EXPECT_EQ(cache.capacity(true), 3u);
  cache.noteSystemsPerCall(5u);
  cache.noteSystemsPerCall(2u);  // the most systems is kept
  EXPECT_EQ(cache.capacity(false), 5u);
  EXPECT_EQ(cache.capacity(true), 5u);
  cache.clear();
  EXPECT_EQ(cache.capacity(false), 5u);
  cache.noteSystemsPerCall(100u);
  EXPECT_EQ(cache.capacity(false), PdeVelocityExtensionCache::kMaxEntries);
  EXPECT_EQ(cache.capacity(true), PdeVelocityExtensionCache::kMaxEntries);
  const PdeVelocityExtensionCache moved(std::move(cache));
  EXPECT_EQ(moved.capacity(false), PdeVelocityExtensionCache::kMaxEntries);

  PdeVelocityExtensionCache fixed(2u);
  fixed.noteSystemsPerCall(5u);
  EXPECT_EQ(fixed.capacity(false), 2u);
  EXPECT_EQ(fixed.capacity(true), 2u);
  {
    ScopedEnvironment four("SVMP_PDE_EXTENSION_CACHE_ENTRIES", "4");
    PdeVelocityExtensionCache from_environment;
    from_environment.noteSystemsPerCall(6u);
    EXPECT_EQ(from_environment.capacity(false), 4u);
    EXPECT_EQ(from_environment.capacity(true), 4u);
  }
}

// A source that enters through both side walls (u_x > 0 at the left wall,
// u_x < 0 at the right): the first harmonic solve holds the constrained
// component of the dry wall vertices it finds entering, the solve with them
// held finds more, and the third finds none, so one call solves three systems
// (the held set grows twice).  The default cache follows that count and
// the same call repeated reuses all three factorizations; two fixed entries
// (the default before the capacity followed the calls) evict, on each system,
// the entry the next one needs, so every system of every call refactorizes.
TEST(LevelSetPdeVelocityExtensionCache, ARepeatedCallOfThreeSystemsReusesAllThree)
{
  ScopedEnvironment unset("SVMP_PDE_EXTENSION_CACHE_ENTRIES", "");
  const auto mesh = makeSquareTriangleMesh(10);
  const auto s = makeSetup(
      *mesh, [](double, double y) { return y - 0.43; },
      [](double x, double) {
        return std::array<double, 2>{(1 - x) * (1 - x) - 0.2 * x + 0.1, 1.0};
      });
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  const auto reference = runCached(*mesh, s, op, walls, nullptr);
  EXPECT_GT(reference.report.wall_fixed[0], 0u);

  PdeVelocityExtensionCache cache;
  const auto first = runCached(*mesh, s, op, walls, &cache);
  EXPECT_FALSE(first.report.reused_factorization);
  EXPECT_EQ(cache.statistics().misses, 3u);
  EXPECT_EQ(cache.statistics().hits, 0u);
  EXPECT_EQ(first.report.cache_capacity, 3u);
  EXPECT_EQ(first.report.cache_entries, 3u);
  const auto second = runCached(*mesh, s, op, walls, &cache);
  EXPECT_TRUE(second.report.reused_factorization);
  EXPECT_EQ(cache.statistics().misses, 3u);
  EXPECT_EQ(cache.statistics().hits, 3u);
  EXPECT_EQ(second.report.cache_entries, 3u);
  expectBitwiseEqual(first, reference);
  expectBitwiseEqual(second, reference);

  PdeVelocityExtensionCache two(2u);
  for (int call = 0; call < 2; ++call) {
    SCOPED_TRACE(call);
    const auto fixed = runCached(*mesh, s, op, walls, &two);
    EXPECT_FALSE(fixed.report.reused_factorization);
    EXPECT_EQ(fixed.report.cache_capacity, 2u);
    expectBitwiseEqual(fixed, reference);
  }
  EXPECT_EQ(two.statistics().misses, 6u);
  EXPECT_EQ(two.statistics().hits, 0u);
}

TEST(LevelSetPdeVelocityExtensionCache, AFailureDropsEveryEntry)
{
  const auto mesh = makeSquareTriangleMesh(8);
  const auto a = patchedSetup(*mesh, 0.05, 0.3);
  const auto b = patchedSetup(*mesh, 0.35, 0.6);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  PdeVelocityExtensionCache cache(3u);
  (void)runCached(*mesh, a, op, walls, &cache);
  (void)runCached(*mesh, b, op, walls, &cache);
  ASSERT_EQ(cache.size(), 2u);
  const std::vector<BoundaryVelocityExtensionConstraint> tangential{
      {.boundary_label = kSideWall, .constrained_components = {false, true, false}}};
  EXPECT_THROW((void)runCached(*mesh, a, op, tangential, &cache),
               std::runtime_error);
  EXPECT_TRUE(cache.empty());
  EXPECT_EQ(cache.statistics().bytes, 0u);
}

TEST(LevelSetPdeVelocityExtensionCache, SelfCheckComparesWithTheUncachedSolve)
{
  const auto mesh = makeSquareTriangleMesh(10);
  const auto first = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto second = makeSetup(*mesh, wavyPhi, secondVelocity);
  const auto& walls = cacheTestWalls();
  const auto op = PdeVelocityExtensionOperator::Harmonic;
  PdeVelocityExtensionCache cache(2u);
  {
    const auto off = runCached(*mesh, first, op, walls, &cache);
    EXPECT_FALSE(off.report.self_checked);
  }
  ScopedEnvironment self_check("SVMP_PDE_EXTENSION_SELF_CHECK", "1");
  const auto hit = runCached(*mesh, second, op, walls, &cache);
  EXPECT_TRUE(hit.report.reused_factorization);
  EXPECT_TRUE(hit.report.self_checked);
  const auto uncached = runCached(*mesh, second, op, walls, nullptr);
  EXPECT_FALSE(uncached.report.self_checked);
  expectBitwiseEqual(hit, uncached);
}

TEST(LevelSetPdeVelocityExtension, ParsesFactorizationTokens)
{
  using svmp::FE::level_set::PdeVelocityExtensionFactorization;
  using svmp::FE::level_set::pdeVelocityExtensionFactorizationFromToken;
  using svmp::FE::level_set::pdeVelocityExtensionFactorizationName;
  EXPECT_EQ(pdeVelocityExtensionFactorizationFromToken("lu_colamd"),
            PdeVelocityExtensionFactorization::LuColamd);
  EXPECT_EQ(pdeVelocityExtensionFactorizationFromToken("Default"),
            PdeVelocityExtensionFactorization::LuColamd);
  EXPECT_EQ(pdeVelocityExtensionFactorizationFromToken("LDLT-AMD"),
            PdeVelocityExtensionFactorization::LdltAmd);
  EXPECT_EQ(pdeVelocityExtensionFactorizationFromToken("ldlt"),
            PdeVelocityExtensionFactorization::LdltAmd);
  EXPECT_FALSE(pdeVelocityExtensionFactorizationFromToken("cholmod").has_value());
  EXPECT_EQ(pdeVelocityExtensionFactorizationName(
                PdeVelocityExtensionFactorization::LdltAmd),
            "ldlt_amd");
}

TEST(LevelSetPdeVelocityExtension, LdltFactorizationAgreesWithLuToRoundOff)
{
  using svmp::FE::level_set::PdeVelocityExtensionFactorization;
  const auto mesh = makeSquareTriangleMesh(16, 0.03);
  const auto first = makeSetup(*mesh, wavyPhi, firstVelocity);
  const auto second = makeSetup(*mesh, wavyPhi, secondVelocity);
  const auto& walls = cacheTestWalls();
  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    SCOPED_TRACE(std::string(
        svmp::FE::level_set::pdeVelocityExtensionOperatorName(op)));
    PdeVelocityExtensionCache cache(2u);
    const auto lu = runWithFactorization(*mesh, first, op, walls, nullptr,
                                         PdeVelocityExtensionFactorization::LuColamd);
    const auto ldlt = runWithFactorization(
        *mesh, first, op, walls, &cache, PdeVelocityExtensionFactorization::LdltAmd);
    const auto ldlt_uncached = runWithFactorization(
        *mesh, first, op, walls, nullptr, PdeVelocityExtensionFactorization::LdltAmd);
    expectBitwiseEqual(ldlt, ldlt_uncached);
    const bool harmonic = op == PdeVelocityExtensionOperator::Harmonic;
    EXPECT_LT(ldlt.report.max_relative_residual, harmonic ? 1e-12 : 1e-10);
    ASSERT_EQ(lu.extended.size(), ldlt.extended.size());
    double scale = 0.0;
    double difference = 0.0;
    for (std::size_t i = 0; i < lu.extended.size(); ++i) {
      scale = std::max(scale, std::abs(lu.extended[i]));
      difference = std::max(difference, std::abs(lu.extended[i] - ldlt.extended[i]));
    }
    EXPECT_LE(difference, (harmonic ? 1e-12 : 1e-8) * std::max(scale, 1.0));
    // The rows do not depend on the factorization.
    ASSERT_EQ(lu.rows.size(), ldlt.rows.size());
    for (std::size_t r = 0; r < lu.rows.size(); ++r) {
      ASSERT_EQ(lu.rows[r].dependencies.size(), ldlt.rows[r].dependencies.size());
      for (std::size_t d = 0; d < lu.rows[r].dependencies.size(); ++d) {
        EXPECT_TRUE(sameBits(lu.rows[r].dependencies[d].coefficient,
                             ldlt.rows[r].dependencies[d].coefficient));
      }
    }
    // Reuse of the LDLT entry; an LU call does not reuse it.
    const auto ldlt_hit = runWithFactorization(
        *mesh, second, op, walls, &cache, PdeVelocityExtensionFactorization::LdltAmd);
    EXPECT_TRUE(ldlt_hit.report.reused_factorization);
    expectBitwiseEqual(ldlt_hit,
                       runWithFactorization(*mesh, second, op, walls, nullptr,
                                            PdeVelocityExtensionFactorization::LdltAmd));
    const auto lu_cached = runWithFactorization(
        *mesh, second, op, walls, &cache, PdeVelocityExtensionFactorization::LuColamd);
    EXPECT_FALSE(lu_cached.report.reused_factorization);
    expectBitwiseEqual(lu_cached,
                       runWithFactorization(*mesh, second, op, walls, nullptr,
                                            PdeVelocityExtensionFactorization::LuColamd));
  }
}
