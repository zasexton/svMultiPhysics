/**
 * @file test_SystemConstraints.cpp
 * @brief Unit tests for Systems boundary-DOF extraction helpers
 *
 * The marker and face-set lookups are checked against the node coordinates of
 * each DOF: on structured grids of the unit square and cube, a DOF lies on a
 * boundary side exactly when its Lagrange node does.  The grids cover the
 * linear and the quadratic cells of each family with fields of order 1 to 3,
 * built both ways the solver meets a mesh: with every face at build time, and
 * with the boundary faces only, completed by FESystem::setup().
 */

#include <gtest/gtest.h>

#include "Systems/FESystem.h"
#include "Systems/BoundaryConditionManager.h"
#include "Constraints/SystemConstraint.h"
#include "Constraints/SystemConstraints.h"
#include "Constraints/StrongDirichletConstraint.h"
#include "Forms/ConstraintBCs.h"
#include "Forms/FormExpr.h"

#include "Assembly/AssemblyKernel.h"
#include "Assembly/GlobalSystemView.h"

#include "Basis/LagrangeBasis.h"
#include "Geometry/MappingFactory.h"
#include "Spaces/H1Space.h"

#include "Mesh/Mesh.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Topology/CellShape.h"

#include "Tests/Unit/Forms/FormsTestHelpers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

using svmp::CellFamily;
using svmp::CellShape;
using svmp::Mesh;
using svmp::MeshBase;
using svmp::EntityKind;
using svmp::INVALID_INDEX;

using svmp::FE::ElementType;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;

using svmp::FE::assembly::DenseMatrixView;
using svmp::FE::assembly::MassKernel;

using svmp::FE::spaces::H1Space;

using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldSpec;
using svmp::FE::systems::SystemStateView;

namespace {

std::shared_ptr<Mesh> build_single_quad_mesh_with_left_edge_marker(int marker, std::string set_name)
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/2, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    // Find left edge (vertices {0,3}) and mark it.
    for (svmp::index_t f = 0; f < static_cast<svmp::index_t>(base->n_faces()); ++f) {
        const auto verts = base->face_vertices(f);
        if (verts.size() != 2u) {
            continue;
        }
        const bool has0 = (verts[0] == 0 || verts[1] == 0);
        const bool has3 = (verts[0] == 3 || verts[1] == 3);
        if (has0 && has3) {
            base->set_boundary_label(f, marker);
            base->add_to_set(EntityKind::Face, set_name, f);
            break;
        }
    }

    return svmp::create_mesh(std::move(base));
}

} // namespace

TEST(SystemConstraints, MarkerAndFaceSetExtractionAgree)
{
    const int marker = 7;
    const std::string set_name = "left";

    auto mesh = build_single_quad_mesh_with_left_edge_marker(marker, set_name);
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.setup();

    auto by_marker = svmp::FE::constraints::boundaryDofsByMarker(*mesh, sys.dofHandler(), marker);
    auto by_set = svmp::FE::constraints::boundaryDofsByFaceSet(*mesh, sys.dofHandler(), set_name);

    EXPECT_EQ(by_marker, by_set);
    EXPECT_EQ(by_marker.size(), 2u);  // vertices 0 and 3 for Q1
}

TEST(SystemConstraints, DirichletBCViaFaceSetAffectsAssembly)
{
    const int marker = 7;
    const std::string set_name = "left";

    auto mesh = build_single_quad_mesh_with_left_edge_marker(marker, set_name);
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));

    sys.setup();

    sys.addConstraint(svmp::FE::constraints::makeDirichletConstantByFaceSet(*mesh, sys.dofHandler(),
                                                                       set_name, /*value=*/0.0));
    sys.setup();

    DenseMatrixView mass(sys.dofHandler().getNumDofs());
    SystemStateView state;
    sys.assembleMass(state, mass);

    // Constrained rows should be identity-like (diag=1, off-diagonals=0).
    const auto constrained = svmp::FE::constraints::boundaryDofsByFaceSet(*mesh, sys.dofHandler(), set_name);
    ASSERT_EQ(constrained.size(), 2u);
    for (auto dof : constrained) {
        EXPECT_NEAR(mass.getMatrixEntry(dof, dof), 1.0, 1e-12);
        for (GlobalIndex j = 0; j < mass.numCols(); ++j) {
            if (j == dof) continue;
            EXPECT_NEAR(mass.getMatrixEntry(dof, j), 0.0, 1e-12);
        }
    }
}

TEST(SystemConstraints, ReturnsEmptyForNonExistentFaceSet)
{
    const int marker = 7;
    const std::string set_name = "left";

    auto mesh = build_single_quad_mesh_with_left_edge_marker(marker, set_name);
    auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);

    FESystem sys(mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.setup();

    auto result = svmp::FE::constraints::boundaryDofsByFaceSet(*mesh, sys.dofHandler(), "non_existent_set");
    EXPECT_TRUE(result.empty());
}

namespace {

/// How a test grid gets its faces.
enum class FaceRoute {
    /// Every face at build time (MeshBase::finalize), as in a mesh read whole.
    AllFacesAtBuild,
    /// Only the labelled boundary faces, as the solver builds a mesh from its
    /// boundary face files; FESystem::setup() completes the topology.
    BoundaryFacesOnly
};

struct GridCase {
    std::string name;
    CellFamily family;
    int geometry_order;  ///< 1: linear cells; 2: quadratic cells (Triangle6, Quad9).
    int field_order;
    FaceRoute route;
};

std::ostream& operator<<(std::ostream& os, const GridCase& c) { return os << c.name; }

/// Side labels of the unit square or cube: x = 0, 1 are 1, 2; y = 0, 1 are 3, 4; z = 0, 1 are 5, 6.
int sideLabel(int axis, bool upper) { return 2 * axis + (upper ? 2 : 1); }

struct Grid {
    std::shared_ptr<Mesh> mesh;
    int dim{0};
    ElementType linear_type{ElementType::Unknown};
    std::vector<std::array<Real, 3>> points;
    std::vector<std::vector<svmp::index_t>> cell_corners;
};

/**
 * The structured grid of a case on the unit square (n x n squares) or cube
 * (n x n x n cubes), on a lattice of (g n + 1)^dim points for geometry order g.
 * Squares split into two triangles along one diagonal, cubes into six
 * tetrahedra about their main diagonal (a conforming split).  Each boundary
 * face is labelled by its side and put in the face set "side<label>".
 */
Grid buildGrid(const GridCase& c, int n)
{
    Grid grid;
    const bool solid = (c.family == CellFamily::Tetra || c.family == CellFamily::Hex);
    grid.dim = solid ? 3 : 2;
    const int g = c.geometry_order;
    const int m = g * n;
    const int nz = solid ? m : 0;
    const auto id = [&](int i, int j, int k) {
        return static_cast<svmp::index_t>((k * (m + 1) + j) * (m + 1) + i);
    };

    std::vector<svmp::real_t> X;
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= m; ++j) {
            for (int i = 0; i <= m; ++i) {
                const std::array<Real, 3> x{Real(i) / Real(m), Real(j) / Real(m), solid ? Real(k) / Real(m) : Real(0)};
                grid.points.push_back(x);
                for (int d = 0; d < grid.dim; ++d) {
                    X.push_back(static_cast<svmp::real_t>(x[static_cast<std::size_t>(d)]));
                }
            }
        }
    }

    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> conn;
    std::vector<CellShape> shapes;
    CellShape shape{};
    shape.family = c.family;
    shape.order = g;
    // Lattice index of the midpoint of two lattice points of the corner sublattice.
    const auto mid = [&](std::array<int, 3> a, std::array<int, 3> b) {
        return id((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
    };
    const auto at = [&](std::array<int, 3> a) { return id(a[0], a[1], a[2]); };
    const auto add_cell = [&](const std::vector<std::array<int, 3>>& corners, std::vector<svmp::index_t> extra) {
        std::vector<svmp::index_t> ids;
        for (const auto& a : corners) {
            ids.push_back(at(a));
        }
        grid.cell_corners.push_back(ids);
        conn.insert(conn.end(), ids.begin(), ids.end());
        conn.insert(conn.end(), extra.begin(), extra.end());
        offsets.push_back(static_cast<svmp::offset_t>(conn.size()));
        shapes.push_back(shape);
    };

    if (c.family == CellFamily::Triangle) {
        grid.linear_type = ElementType::Triangle3;
        shape.num_corners = 3;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::array<int, 3> p00{g * i, g * j, 0}, p10{g * (i + 1), g * j, 0};
                const std::array<int, 3> p11{g * (i + 1), g * (j + 1), 0}, p01{g * i, g * (j + 1), 0};
                for (const auto& tri : {std::array{p00, p10, p11}, std::array{p00, p11, p01}}) {
                    std::vector<svmp::index_t> extra;
                    if (g == 2) {
                        extra = {mid(tri[0], tri[1]), mid(tri[1], tri[2]), mid(tri[2], tri[0])};
                    }
                    add_cell({tri[0], tri[1], tri[2]}, extra);
                }
            }
        }
    } else if (c.family == CellFamily::Quad) {
        grid.linear_type = ElementType::Quad4;
        shape.num_corners = 4;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::array<int, 3> p00{g * i, g * j, 0}, p10{g * (i + 1), g * j, 0};
                const std::array<int, 3> p11{g * (i + 1), g * (j + 1), 0}, p01{g * i, g * (j + 1), 0};
                std::vector<svmp::index_t> extra;
                if (g == 2) {
                    extra = {mid(p00, p10), mid(p10, p11), mid(p11, p01), mid(p01, p00), mid(p00, p11)};
                }
                add_cell({p00, p10, p11, p01}, extra);
            }
        }
    } else if (c.family == CellFamily::Hex) {
        grid.linear_type = ElementType::Hex8;
        shape.num_corners = 8;
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    add_cell({{i, j, k}, {i + 1, j, k}, {i + 1, j + 1, k}, {i, j + 1, k},
                              {i, j, k + 1}, {i + 1, j, k + 1}, {i + 1, j + 1, k + 1}, {i, j + 1, k + 1}},
                             {});
                }
            }
        }
    } else {
        grid.linear_type = ElementType::Tetra4;
        shape.num_corners = 4;
        const std::array<std::array<int, 3>, 6> axis_orders{{{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                                             {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    for (const auto& order : axis_orders) {
                        std::vector<std::array<int, 3>> path{{i, j, k}};
                        for (const int axis : order) {
                            auto next = path.back();
                            next[static_cast<std::size_t>(axis)] += 1;
                            path.push_back(next);
                        }
                        // Keep the volume positive: an odd axis order reverses it.
                        const bool odd = (order == std::array<int, 3>{0, 2, 1} ||
                                          order == std::array<int, 3>{1, 0, 2} ||
                                          order == std::array<int, 3>{2, 1, 0});
                        if (odd) {
                            std::swap(path[1], path[2]);
                        }
                        add_cell(path, {});
                    }
                }
            }
        }
    }

    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(grid.dim, X, offsets, conn, shapes);
    svmp::MeshFinalizeOptions options{};
    if (c.route == FaceRoute::BoundaryFacesOnly) {
        options.codim1_storage = svmp::MeshCodim1StorageMode::BoundaryOnly;
        options.edge_storage = false;
    }
    base->finalize(options);

    for (svmp::index_t f = 0; f < static_cast<svmp::index_t>(base->n_faces()); ++f) {
        const auto [verts, count] = base->face_vertices_span(f);
        for (int axis = 0; axis < grid.dim; ++axis) {
            for (const bool upper : {false, true}) {
                const Real value = upper ? Real(1) : Real(0);
                bool on_side = count > 0u;
                for (std::size_t v = 0; v < count; ++v) {
                    const auto& x = grid.points[static_cast<std::size_t>(verts[v])];
                    on_side = on_side && std::abs(x[static_cast<std::size_t>(axis)] - value) < 1e-12;
                }
                if (on_side) {
                    const int label = sideLabel(axis, upper);
                    base->set_boundary_label(f, label);
                    base->add_to_set(EntityKind::Face, "side" + std::to_string(label), f);
                }
            }
        }
    }
    grid.mesh = svmp::create_mesh(std::move(base));
    return grid;
}

/// The DOFs of a scalar Lagrange field whose nodes lie on each side, by side label.
std::map<int, std::vector<GlobalIndex>> sideDofsByNodeCoordinates(const Grid& grid,
                                                                  const FESystem& sys,
                                                                  const H1Space& space)
{
    const auto* lagrange = dynamic_cast<const svmp::FE::basis::LagrangeBasis*>(&space.element().basis());
    EXPECT_NE(lagrange, nullptr);
    std::map<int, std::vector<GlobalIndex>> sides;
    if (lagrange == nullptr) {
        return sides;
    }
    const auto& nodes = lagrange->nodes();
    const auto& map = sys.dofHandler().getDofMap();
    for (std::size_t cell = 0; cell < grid.cell_corners.size(); ++cell) {
        std::vector<svmp::FE::math::Vector<Real, 3>> corners;
        for (const auto v : grid.cell_corners[cell]) {
            const auto& x = grid.points[static_cast<std::size_t>(v)];
            corners.push_back(svmp::FE::math::Vector<Real, 3>{x[0], x[1], x[2]});
        }
        svmp::FE::geometry::MappingRequest request;
        request.element_type = grid.linear_type;
        request.geometry_order = 1;
        request.use_affine = (grid.linear_type == ElementType::Triangle3 || grid.linear_type == ElementType::Tetra4);
        const auto mapping = svmp::FE::geometry::MappingFactory::create(request, corners);
        const auto dofs = map.getCellDofs(static_cast<GlobalIndex>(cell));
        EXPECT_EQ(dofs.size(), nodes.size());
        for (std::size_t k = 0; k < nodes.size() && k < dofs.size(); ++k) {
            const auto x = mapping->map_to_physical(nodes[k]);
            for (int axis = 0; axis < grid.dim; ++axis) {
                for (const bool upper : {false, true}) {
                    const Real value = upper ? Real(1) : Real(0);
                    if (std::abs(x[static_cast<std::size_t>(axis)] - value) < 1e-12) {
                        sides[sideLabel(axis, upper)].push_back(dofs[k]);
                    }
                }
            }
        }
    }
    for (auto& [label, dofs] : sides) {
        std::sort(dofs.begin(), dofs.end());
        dofs.erase(std::unique(dofs.begin(), dofs.end()), dofs.end());
    }
    return sides;
}

class BoundaryDofsOnGrids : public ::testing::TestWithParam<GridCase> {};

} // namespace

/**
 * boundaryDofsByMarker and boundaryDofsByFaceSet return, for each side, the
 * DOFs whose nodes lie on that side: no DOF of another edge or face, and none
 * missing.  A side of k n + 1 nodes (2D) or (k n + 1)^2 nodes (3D) for order k.
 */
TEST_P(BoundaryDofsOnGrids, SideDofsAreTheDofsWithNodesOnTheSide)
{
    const auto& c = GetParam();
    const int n = (c.family == CellFamily::Tetra || c.family == CellFamily::Hex) ? 2 : 3;
    const auto grid = buildGrid(c, n);
    auto space = std::make_shared<H1Space>(grid.linear_type, c.field_order);

    FESystem sys(grid.mesh);
    auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    sys.setup();

    const auto expected = sideDofsByNodeCoordinates(grid, sys, *space);
    ASSERT_EQ(expected.size(), static_cast<std::size_t>(2 * grid.dim));
    const auto per_line = static_cast<std::size_t>(c.field_order * n + 1);
    for (const auto& [label, dofs] : expected) {
        SCOPED_TRACE("side " + std::to_string(label));
        EXPECT_EQ(dofs.size(), grid.dim == 2 ? per_line : per_line * per_line);
        EXPECT_EQ(svmp::FE::constraints::boundaryDofsByMarker(*grid.mesh, sys.dofHandler(), label), dofs);
        EXPECT_EQ(svmp::FE::constraints::boundaryDofsByFaceSet(*grid.mesh, sys.dofHandler(),
                                                               "side" + std::to_string(label)),
                  dofs);
    }
}

INSTANTIATE_TEST_SUITE_P(
    SystemConstraints,
    BoundaryDofsOnGrids,
    ::testing::Values(
        GridCase{"Triangle3P1AllFaces", CellFamily::Triangle, 1, 1, FaceRoute::AllFacesAtBuild},
        GridCase{"Triangle3P2AllFaces", CellFamily::Triangle, 1, 2, FaceRoute::AllFacesAtBuild},
        GridCase{"Triangle3P2BoundaryFaces", CellFamily::Triangle, 1, 2, FaceRoute::BoundaryFacesOnly},
        GridCase{"Triangle3P3AllFaces", CellFamily::Triangle, 1, 3, FaceRoute::AllFacesAtBuild},
        GridCase{"Triangle3P3BoundaryFaces", CellFamily::Triangle, 1, 3, FaceRoute::BoundaryFacesOnly},
        GridCase{"Triangle6P2AllFaces", CellFamily::Triangle, 2, 2, FaceRoute::AllFacesAtBuild},
        GridCase{"Triangle6P2BoundaryFaces", CellFamily::Triangle, 2, 2, FaceRoute::BoundaryFacesOnly},
        GridCase{"Quad4Q1AllFaces", CellFamily::Quad, 1, 1, FaceRoute::AllFacesAtBuild},
        GridCase{"Quad4Q2AllFaces", CellFamily::Quad, 1, 2, FaceRoute::AllFacesAtBuild},
        GridCase{"Quad4Q2BoundaryFaces", CellFamily::Quad, 1, 2, FaceRoute::BoundaryFacesOnly},
        GridCase{"Quad4Q3AllFaces", CellFamily::Quad, 1, 3, FaceRoute::AllFacesAtBuild},
        GridCase{"Quad9Q2AllFaces", CellFamily::Quad, 2, 2, FaceRoute::AllFacesAtBuild},
        GridCase{"Quad9Q2BoundaryFaces", CellFamily::Quad, 2, 2, FaceRoute::BoundaryFacesOnly},
        GridCase{"Tetra4P2AllFaces", CellFamily::Tetra, 1, 2, FaceRoute::AllFacesAtBuild},
        GridCase{"Tetra4P2BoundaryFaces", CellFamily::Tetra, 1, 2, FaceRoute::BoundaryFacesOnly},
        GridCase{"Tetra4P3AllFaces", CellFamily::Tetra, 1, 3, FaceRoute::AllFacesAtBuild},
        GridCase{"Hex8Q2AllFaces", CellFamily::Hex, 1, 2, FaceRoute::AllFacesAtBuild},
        GridCase{"Hex8Q2BoundaryFaces", CellFamily::Hex, 1, 2, FaceRoute::BoundaryFacesOnly}),
    [](const ::testing::TestParamInfo<GridCase>& info) { return info.param.name; });

// ============================================================================
// Keeping the closed constraint state of an unchanged rebuild
// ============================================================================

namespace {

using svmp::FE::constraints::AffineConstraints;
using svmp::FE::constraints::ConstraintInputKey;

/// What a KeyedPin saw: its input, whether it states a key, and the calls the
/// system made, in one log shared by every pin of a system.
struct PinProbe {
    Real value{1.0};
    bool keyed{true};
    bool throw_in_apply{false};
    int applies{0};
    int keys{0};
    int hooks{0};
    int releases{0};
    /// For each apply or hook, whether it saw the marker its rebuild's
    /// inputKey() kept.
    std::vector<bool> saw_kept_marker{};
};

/// A pin of one DOF to its probe's value, keyed by that value.
class KeyedPin final : public svmp::FE::constraints::ISystemConstraint {
public:
    KeyedPin(GlobalIndex dof, PinProbe* probe, std::vector<std::string>* order, std::string name,
             bool states_key = true, bool time_dependent = false)
        : dof_(dof), probe_(probe), order_(order), name_(std::move(name)), states_key_(states_key),
          time_dependent_(time_dependent)
    {
    }

    void apply(const FESystem&, AffineConstraints& constraints) override
    {
        ++probe_->applies;
        order_->push_back("apply " + name_);
        probe_->saw_kept_marker.push_back(kept_marker_);
        if (probe_->throw_in_apply) {
            throw std::runtime_error("KeyedPin: apply refused");
        }
        constraints.addDirichlet(dof_, probe_->value);
    }

    bool updateValues(const FESystem&, AffineConstraints& constraints, double time, double) override
    {
        if (!time_dependent_) {
            return false;
        }
        constraints.updateInhomogeneity(dof_, probe_->value + time);
        return true;
    }

    [[nodiscard]] bool isTimeDependent() const noexcept override { return time_dependent_; }

    [[nodiscard]] svmp::FE::systems::SetupStorageRequirements storageRequirements() const noexcept override
    {
        return {};
    }

    [[nodiscard]] std::optional<ConstraintInputKey> inputKey(const FESystem&) override
    {
        ++probe_->keys;
        kept_marker_ = true;
        if (!probe_->keyed) {
            return std::nullopt;
        }
        return ConstraintInputKey{
            {std::bit_cast<std::uint64_t>(static_cast<double>(probe_->value)), static_cast<std::uint64_t>(dof_)}};
    }

    void releaseInputKey() noexcept override
    {
        ++probe_->releases;
        kept_marker_ = false;
    }

    [[nodiscard]] bool statesInputKey() const noexcept override { return states_key_; }

    void onLinesKept(const FESystem&, const AffineConstraints&) override
    {
        ++probe_->hooks;
        order_->push_back("hook " + name_);
        probe_->saw_kept_marker.push_back(kept_marker_);
    }

private:
    GlobalIndex dof_{-1};
    PinProbe* probe_{nullptr};
    std::vector<std::string>* order_{nullptr};
    std::string name_{};
    bool states_key_{true};
    bool time_dependent_{false};
    bool kept_marker_{false};
};

/// Every closed line by its bits: slave, value, flag, then masters and weights.
std::vector<std::vector<std::uint64_t>> closedLineWords(const AffineConstraints& constraints)
{
    std::vector<std::vector<std::uint64_t>> lines;
    constraints.forEach([&](const AffineConstraints::ConstraintView& line) {
        std::vector<std::uint64_t> words{static_cast<std::uint64_t>(line.slave_dof),
                                         std::bit_cast<std::uint64_t>(line.inhomogeneity),
                                         line.instantaneous ? 1u : 0u};
        for (const auto& entry : line.entries) {
            words.push_back(static_cast<std::uint64_t>(entry.master_dof));
            words.push_back(std::bit_cast<std::uint64_t>(entry.weight));
        }
        lines.push_back(std::move(words));
    });
    return lines;
}

/// A one-quad system holding pins of DOFs 0 and 1 (and of 2 when @p third is
/// given), set up.
struct PinnedQuadSystem {
    std::shared_ptr<Mesh> mesh{build_single_quad_mesh_with_left_edge_marker(7, "left")};
    std::unique_ptr<FESystem> system{};
    std::vector<std::string> order{};
    PinProbe a{};
    PinProbe b{};
    PinProbe c{};

    explicit PinnedQuadSystem(bool third = false, bool third_states_key = true, bool time_dependent = false)
    {
        system = std::make_unique<FESystem>(mesh);
        auto space = std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
        auto u = system->addField(FieldSpec{.name = "u", .space = space, .components = 1});
        system->addOperator("mass");
        system->addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
        system->addSystemConstraint(std::make_unique<KeyedPin>(0, &a, &order, "a", true, time_dependent));
        system->addSystemConstraint(std::make_unique<KeyedPin>(1, &b, &order, "b"));
        if (third) {
            system->addSystemConstraint(std::make_unique<KeyedPin>(2, &c, &order, "c", third_states_key));
        }
        system->setup();
    }

    [[nodiscard]] std::uint64_t kept() const { return system->constraintStateRebuildStatistics().kept_rebuilds; }
    [[nodiscard]] std::uint64_t full() const { return system->constraintStateRebuildStatistics().full_rebuilds; }
};

/// The closed lines a fresh system builds for the same inputs.
std::vector<std::vector<std::uint64_t>> freshLines(Real a, Real b)
{
    PinnedQuadSystem fresh;
    fresh.a.value = a;
    fresh.b.value = b;
    fresh.system->rebuildConstraintState();
    return closedLineWords(fresh.system->constraints());
}

} // namespace

TEST(ConstraintStateKeep, AnUnchangedRebuildAppliesNothingAndRefreshesEachConstraintInOrder)
{
    PinnedQuadSystem s;
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.full(), 1u);
    EXPECT_EQ(s.kept(), 0u);
    const auto applies_a = s.a.applies;
    const auto applies_b = s.b.applies;
    const auto object_revision = s.system->constraints().constraintLayoutRevision();
    const auto snapshot = s.system->constraintRevisionSnapshot();

    s.order.clear();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 1u);
    EXPECT_EQ(s.full(), 1u);
    EXPECT_EQ(s.a.applies, applies_a);
    EXPECT_EQ(s.b.applies, applies_b);
    EXPECT_EQ(s.a.hooks, 1);
    EXPECT_EQ(s.b.hooks, 1);
    EXPECT_EQ(s.order, (std::vector<std::string>{"hook a", "hook b"}));
    EXPECT_EQ(closedLineWords(s.system->constraints()), freshLines(1.0, 1.0));
    // The kept object's content did not change, so its own revision stays; the
    // system's revision words advance as on a full rebuild.
    EXPECT_EQ(s.system->constraints().constraintLayoutRevision(), object_revision);
    EXPECT_GT(s.system->constraintRevisionSnapshot().fe_constraint_layout, snapshot.fe_constraint_layout);
    EXPECT_FALSE(s.system->constraintRebuildIncomplete());
    // Every rebuild released what its key pass kept.
    EXPECT_EQ(s.a.releases, 2);
    EXPECT_EQ(s.b.releases, 2);

    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 2u);
}

TEST(ConstraintStateKeep, AChangedKeyOrAConstraintWithoutAKeyRebuildsInFull)
{
    PinnedQuadSystem s;
    s.system->rebuildConstraintState();
    s.system->rebuildConstraintState();
    ASSERT_EQ(s.kept(), 1u);

    s.a.value = 2.5;
    const auto applies = s.a.applies;
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 1u);
    EXPECT_EQ(s.full(), 2u);
    EXPECT_EQ(s.a.applies, applies + 1);
    EXPECT_EQ(closedLineWords(s.system->constraints()), freshLines(2.5, 1.0));

    s.b.keyed = false;
    s.system->rebuildConstraintState();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 1u);
    EXPECT_EQ(s.full(), 4u);

    // The memo of a rebuild without b's key holds "no key" there, so the first
    // rebuild with the key again is full and the next one keeps.
    s.b.keyed = true;
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.full(), 5u);
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 2u);
    EXPECT_EQ(closedLineWords(s.system->constraints()), freshLines(2.5, 1.0));
}

TEST(ConstraintStateKeep, TheMemoHoldsTheKeysOfEveryInputThatBuiltTheKeptSet)
{
    PinnedQuadSystem s;
    s.system->rebuildConstraintState();
    s.system->rebuildConstraintState();
    ASSERT_EQ(s.kept(), 1u);

    // Both change: a full rebuild that computes every key once.
    s.a.value = 3.0;
    s.b.value = 4.0;
    const auto keys_a = s.a.keys;
    const auto keys_b = s.b.keys;
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.full(), 2u);
    EXPECT_EQ(s.a.keys, keys_a + 1);
    EXPECT_EQ(s.b.keys, keys_b + 1);

    // b changes back, a stays: not a keep against b's key of an older rebuild.
    s.b.value = 1.0;
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.full(), 3u);
    EXPECT_EQ(s.kept(), 1u);
    EXPECT_EQ(closedLineWords(s.system->constraints()), freshLines(3.0, 1.0));

    // Nothing changes: the last full rebuild filled every position.
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 2u);
    EXPECT_EQ(closedLineWords(s.system->constraints()), freshLines(3.0, 1.0));
}

TEST(ConstraintStateKeep, AClassThatStatesNoKeyLeavesEveryRebuildFullWithoutAKeyPass)
{
    PinnedQuadSystem s(/*third=*/true, /*third_states_key=*/false);
    const auto keys_a = s.a.keys;
    s.system->rebuildConstraintState();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 0u);
    EXPECT_EQ(s.full(), 2u);
    EXPECT_EQ(s.a.keys, keys_a);
    EXPECT_EQ(s.c.keys, 0);
    EXPECT_EQ(s.a.releases, 0);
}

TEST(ConstraintStateKeep, SetupAValueUpdateOrARollbackMakeTheNextRebuildFull)
{
    PinnedQuadSystem s(/*third=*/false, /*third_states_key=*/true, /*time_dependent=*/true);
    s.system->rebuildConstraintState();
    s.system->rebuildConstraintState();
    ASSERT_EQ(s.kept(), 1u);

    s.system->setup();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 1u);
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 2u);

    // An in-place value update changes the content epoch (and the clock of the
    // time-dependent pin).
    s.system->updateConstraints(0.5);
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 2u);
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 3u);
    // The kept set holds the value at the constraint clock, as a full rebuild.
    const auto dof0 = s.system->constraints().getConstraint(0);
    ASSERT_TRUE(dof0.has_value());
    EXPECT_EQ(dof0->inhomogeneity, 1.5);

    // A rollback assigns the backed-up set, which has a fresh epoch.
    s.system->beginCutIntegrationContextTransaction();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 4u);
    s.system->rollbackCutIntegrationContextTransaction();
    const auto full = s.full();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.full(), full + 1u);
    EXPECT_EQ(s.kept(), 4u);

    // A mesh geometry change is a change of a system word.
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 5u);
    const auto geometry = s.mesh->local_mesh().geometry_revision();
    s.mesh->local_mesh().set_current_coords({0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0});
    ASSERT_NE(s.mesh->local_mesh().geometry_revision(), geometry);
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 5u);
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.kept(), 6u);
}

// The mesh revision words are system words of a kept state; a mesh access that
// tracks no revisions could not show a moved or renumbered mesh, so a system on
// one rebuilds in full every time, although every constraint states a key.
TEST(ConstraintStateKeep, ASystemWhoseMeshTracksNoRevisionsNeverKeeps)
{
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    ASSERT_FALSE(mesh->revisionTrackingAvailable());
    auto space = std::make_shared<H1Space>(ElementType::Tetra4, /*order=*/1);
    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    PinProbe a{};
    PinProbe b{};
    std::vector<std::string> order;
    sys.addSystemConstraint(std::make_unique<KeyedPin>(0, &a, &order, "a"));
    sys.addSystemConstraint(std::make_unique<KeyedPin>(1, &b, &order, "b"));
    svmp::FE::dofs::MeshTopologyInfo topology;
    topology.n_cells = 1;
    topology.n_vertices = 4;
    topology.dim = 3;
    topology.cell2vertex_offsets = {0, 4};
    topology.cell2vertex_data = {0, 1, 2, 3};
    topology.vertex_gids = {0, 1, 2, 3};
    topology.cell_gids = {0};
    topology.cell_owner_ranks = {0};
    svmp::FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topology);
    sys.setup({}, inputs);
    const auto applies_a = a.applies;
    for (int pass = 0; pass < 3; ++pass) {
        sys.rebuildConstraintState();
    }
    EXPECT_EQ(sys.constraintStateRebuildStatistics().kept_rebuilds, 0u);
    EXPECT_EQ(sys.constraintStateRebuildStatistics().full_rebuilds, 3u);
    EXPECT_EQ(a.applies, applies_a + 3);
    EXPECT_EQ(a.hooks, 0);
    EXPECT_EQ(b.hooks, 0);
    // The key pass ran and released what it kept in every rebuild.
    EXPECT_EQ(a.keys, 3);
    EXPECT_EQ(a.releases, 3);
}

// The affine conditions' lines read only their definitions and system words:
// a periodic condition keeps its lines until the mesh geometry changes, then
// rebuilds in full once and keeps again.
TEST(ConstraintStateKeep, APeriodicConditionKeepsUntilTheMeshGeometryChanges)
{
    const GridCase c{"Quad4Q1", CellFamily::Quad, 1, 1, FaceRoute::AllFacesAtBuild};
    const auto grid = buildGrid(c, 2);
    auto space = std::make_shared<H1Space>(grid.linear_type, c.field_order);
    FESystem sys(grid.mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("mass");
    sys.addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
    svmp::FE::systems::BoundaryConditionManager bcs;
    // The side x = 1 maps onto the side x = 0.
    bcs.add(std::make_unique<svmp::FE::forms::bc::PeriodicBC>(sideLabel(0, false), sideLabel(0, true),
                                                              std::vector<double>{-1.0, 0.0, 0.0}));
    bcs.applyAll(sys, u);
    sys.setup();
    const auto statistics = [&] { return sys.constraintStateRebuildStatistics(); };

    sys.rebuildConstraintState();
    const auto full = closedLineWords(sys.constraints());
    ASSERT_EQ(full.size(), 3u);
    sys.rebuildConstraintState();
    EXPECT_EQ(statistics().kept_rebuilds, 1u);
    EXPECT_EQ(closedLineWords(sys.constraints()), full);

    // The grid moves by half its width: its geometry revision changes, so the
    // next rebuild pairs the moved nodes again (the same pairs), and the one
    // after it keeps.
    std::vector<svmp::real_t> moved;
    for (const auto& x : grid.points) {
        moved.push_back(static_cast<svmp::real_t>(x[0] + Real(0.5)));
        moved.push_back(static_cast<svmp::real_t>(x[1]));
    }
    const auto geometry = grid.mesh->local_mesh().geometry_revision();
    grid.mesh->local_mesh().set_current_coords(moved);
    ASSERT_NE(grid.mesh->local_mesh().geometry_revision(), geometry);
    const auto full_rebuilds = statistics().full_rebuilds;
    sys.rebuildConstraintState();
    EXPECT_EQ(statistics().full_rebuilds, full_rebuilds + 1u);
    EXPECT_EQ(statistics().kept_rebuilds, 1u);
    EXPECT_EQ(closedLineWords(sys.constraints()), full);
    sys.rebuildConstraintState();
    EXPECT_EQ(statistics().kept_rebuilds, 2u);
    EXPECT_EQ(closedLineWords(sys.constraints()), full);
}

TEST(ConstraintStateKeep, WhatAKeyPassKeptReachesOnlyTheApplyOrHookOfItsRebuild)
{
    PinnedQuadSystem s;
    // setup() applies without a key pass.
    ASSERT_EQ(s.a.saw_kept_marker, std::vector<bool>{false});
    s.system->rebuildConstraintState();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.a.saw_kept_marker, (std::vector<bool>{false, true, true}));
    EXPECT_EQ(s.b.saw_kept_marker, (std::vector<bool>{false, true, true}));

    // A rebuild that fails in b's apply still releases every constraint, and
    // the following setup() pass sees no kept marker.
    s.a.value = 2.0;
    s.b.throw_in_apply = true;
    EXPECT_ANY_THROW(s.system->rebuildConstraintState());
    EXPECT_TRUE(s.system->constraintRebuildIncomplete());
    EXPECT_EQ(s.a.releases, s.a.keys);
    EXPECT_EQ(s.b.releases, s.b.keys);
    s.b.throw_in_apply = false;
    s.system->setup();
    EXPECT_FALSE(s.a.saw_kept_marker.back());
    EXPECT_FALSE(s.b.saw_kept_marker.back());

    // After the failure the memo is gone: the next rebuild is full.
    const auto full = s.full();
    s.system->rebuildConstraintState();
    EXPECT_EQ(s.full(), full + 1u);
    EXPECT_EQ(closedLineWords(s.system->constraints()), freshLines(2.0, 1.0));
}

// The kept path is element-generic: strong conditions on two opposite sides of
// a grid of each linear family keep, on an unchanged rebuild, the closed set a
// full rebuild builds.
class ConstraintStateKeepOnGrids : public ::testing::TestWithParam<GridCase> {};

TEST_P(ConstraintStateKeepOnGrids, AKeptSetIsTheSetAFullRebuildBuilds)
{
    const auto& c = GetParam();
    const auto grid = buildGrid(c, 2);
    auto space = std::make_shared<H1Space>(grid.linear_type, c.field_order);
    const auto make = [&] {
        auto sys = std::make_unique<FESystem>(grid.mesh);
        auto u = sys->addField(FieldSpec{.name = "u", .space = space, .components = 1});
        sys->addOperator("mass");
        sys->addCellKernel("mass", u, std::make_shared<MassKernel>(1.0));
        sys->addSystemConstraint(std::make_unique<svmp::FE::constraints::StrongDirichletConstraint>(
            u, sideLabel(0, false), svmp::FE::forms::FormExpr::constant(2.0)));
        sys->addSystemConstraint(std::make_unique<svmp::FE::constraints::StrongDirichletConstraint>(
            u, sideLabel(0, true), svmp::FE::forms::FormExpr::constant(3.0)));
        sys->setup();
        return sys;
    };
    auto sys = make();
    sys->rebuildConstraintState();
    const auto full = closedLineWords(sys->constraints());
    EXPECT_FALSE(full.empty());
    sys->rebuildConstraintState();
    EXPECT_EQ(sys->constraintStateRebuildStatistics().kept_rebuilds, 1u);
    EXPECT_EQ(closedLineWords(sys->constraints()), full);
    auto fresh = make();
    fresh->rebuildConstraintState();
    EXPECT_EQ(closedLineWords(fresh->constraints()), full);
}

INSTANTIATE_TEST_SUITE_P(
    SystemConstraints,
    ConstraintStateKeepOnGrids,
    ::testing::Values(
        GridCase{"Triangle3P1", CellFamily::Triangle, 1, 1, FaceRoute::AllFacesAtBuild},
        GridCase{"Quad4Q1", CellFamily::Quad, 1, 1, FaceRoute::AllFacesAtBuild},
        GridCase{"Tetra4P1", CellFamily::Tetra, 1, 1, FaceRoute::AllFacesAtBuild},
        GridCase{"Hex8Q1", CellFamily::Hex, 1, 1, FaceRoute::AllFacesAtBuild}),
    [](const ::testing::TestParamInfo<GridCase>& param_info) { return param_info.param.name; });
