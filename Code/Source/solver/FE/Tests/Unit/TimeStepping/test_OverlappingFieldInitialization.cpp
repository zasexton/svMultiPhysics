/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_OverlappingFieldInitialization.cpp
 * @brief Consistent initial data of a constrained system with an overlapping
 *        cell-local copy (timestepping::initializeOverlappingFields).
 *
 * Model problem (a constrained field with a cell-local copy): the resolved
 * vector field u (H1, order 1, zero on the boundary), its cell-local vector
 * copy z (L2, order 1) and a continuous multiplier p (H1, order 1, one node
 * held at zero) solve
 *
 *   (dt(u), v) + (dt(z), v) + kappa (grad u, grad v) - (p, div v) - (f, v) = 0,
 *   (dt(u), w) + (dt(z), w) + beta (z, w) + (grad p, w) - (f, w)        = 0,
 *   (q, div u) - (grad q, z)                                             = 0,
 *
 * every rate term its own integral.  The rate rows act on the sum U = u + z,
 * so every (v, -E v) is in the kernel of the mass (E: the coefficients of u
 * in the copy), the rows tested with (v, -E v) give the split equation
 * kappa (grad u, grad v) = beta (z, v), and the constraint sees only the sum,
 * (q, div u) - (grad q, z) = -(grad q, U).
 *
 * Tri3 and Quad4 grids of the unit square and Tet4 and Hex8 grids of the
 * unit cube, interior nodes moved (non-affine quadrilaterals and hexahedra).
 * The reference is computed here in total variables from the installed
 * operator of a system without the overlap declaration (its mass and spatial
 * Jacobians and its load, assembled densely with the time-term weights; a
 * steady system of the spatial terms alone would not do: without rate terms
 * and strong values its problem analysis anchors the constant mode of the
 * stiffness itself): the
 * M-orthogonal projection of the given sum onto the constraint set, the split
 * on the reduced operator in u with z = U - E u, and the total rate and the
 * multiplier from the rate rows of the copy and the differentiated
 * constraint.  The time-loop runs measure the start-up impulse of the
 * multiplier with and without the service.
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Constraints/AffineConstraints.h"
#include "Constraints/SystemConstraint.h"
#include "Forms/FormExpr.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/Vocabulary.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/StageEndpointMap.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/OverlappingFieldInitialization.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

using svmp::FE::ElementType;
using svmp::FE::FieldId;
using svmp::FE::GlobalIndex;
using svmp::FE::LocalIndex;
using svmp::FE::Real;
namespace assembly = svmp::FE::assembly;
namespace forms = svmp::FE::forms;
namespace spaces = svmp::FE::spaces;
namespace systems = svmp::FE::systems;
namespace ts = svmp::FE::timestepping;
namespace ts_test = svmp::FE::timestepping::test;

using Vec = std::vector<double>;

// ---------------------------------------------------------------------------
// Mesh: an N x N grid of the unit square (N x N x N of the unit cube),
// interior nodes moved; every cell owned; no faces (the model has no face
// terms).
// ---------------------------------------------------------------------------

class GridMeshAccess final : public assembly::IMeshAccess {
public:
    GridMeshAccess(ElementType type, int dim, std::vector<std::array<Real, 3>> nodes,
                   std::vector<std::vector<GlobalIndex>> cells, std::vector<bool> boundary)
        : type_(type)
        , dim_(dim)
        , nodes_(std::move(nodes))
        , cells_(std::move(cells))
        , boundary_(std::move(boundary))
    {
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return numCells(); }
    [[nodiscard]] GlobalIndex numVertices() const override { return static_cast<GlobalIndex>(nodes_.size()); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return dim_; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return type_; }

    void getCellNodes(GlobalIndex cell, std::vector<GlobalIndex>& nodes) const override
    {
        nodes = cells_.at(static_cast<std::size_t>(cell));
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node) const override
    {
        return nodes_.at(static_cast<std::size_t>(node));
    }

    void getCellCoordinates(GlobalIndex cell, std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell));
        coords.resize(c.size());
        for (std::size_t i = 0; i < c.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(c[i]));
        }
    }

    [[nodiscard]] bool supportsCoordinateFrame(assembly::CoordinateFrame frame) const override
    {
        return frame == assembly::CoordinateFrame::Active || frame == assembly::CoordinateFrame::Reference ||
               frame == assembly::CoordinateFrame::Current;
    }

    void getCellCoordinates(GlobalIndex cell, assembly::CoordinateFrame,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        getCellCoordinates(cell, coords);
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override { return 0; }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return -1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            callback(c);
        }
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { forEachCell(callback); }
    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)>) const override {}
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

    [[nodiscard]] svmp::FE::dofs::MeshTopologyInfo topology() const
    {
        svmp::FE::dofs::MeshTopologyInfo topo;
        topo.n_cells = numCells();
        topo.n_vertices = numVertices();
        topo.dim = dim_;
        topo.cell2vertex_offsets.push_back(0);
        for (const auto& c : cells_) {
            for (const auto v : c) {
                topo.cell2vertex_data.push_back(static_cast<svmp::FE::MeshIndex>(v));
            }
            topo.cell2vertex_offsets.push_back(static_cast<svmp::FE::MeshOffset>(topo.cell2vertex_data.size()));
        }
        for (GlobalIndex v = 0; v < numVertices(); ++v) {
            topo.vertex_gids.push_back(v);
        }
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            topo.cell_gids.push_back(c);
            topo.cell_owner_ranks.push_back(0);
        }
        return topo;
    }

    [[nodiscard]] const std::vector<std::vector<GlobalIndex>>& cells() const { return cells_; }
    [[nodiscard]] bool onBoundary(GlobalIndex vertex) const { return boundary_.at(static_cast<std::size_t>(vertex)); }

private:
    ElementType type_;
    int dim_;
    std::vector<std::array<Real, 3>> nodes_;
    std::vector<std::vector<GlobalIndex>> cells_;
    std::vector<bool> boundary_;
};

double signedTetVolume(const std::array<Real, 3>& a, const std::array<Real, 3>& b, const std::array<Real, 3>& c,
                       const std::array<Real, 3>& d)
{
    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const double w[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) +
            u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0;
}

const char* elementName(ElementType type)
{
    switch (type) {
        case ElementType::Triangle3: return "Tri3";
        case ElementType::Quad4: return "Quad4";
        case ElementType::Tetra4: return "Tet4";
        case ElementType::Hex8: return "Hex8";
        default: return "?";
    }
}

int dimensionOf(ElementType type)
{
    return (type == ElementType::Tetra4 || type == ElementType::Hex8) ? 3 : 2;
}

/// Grid divisions: 4 in 2D; 3 hexahedra or 2 cubes of six tetrahedra per
/// direction in 3D (dense references stay below a thousand unknowns).
int gridOf(ElementType type)
{
    return type == ElementType::Hex8 ? 3 : (type == ElementType::Tetra4 ? 2 : 4);
}

std::shared_ptr<GridMeshAccess> makeGrid(ElementType type, int n)
{
    const int dim = dimensionOf(type);
    const int nz = (dim == 3) ? n : 0;
    std::vector<std::array<Real, 3>> nodes;
    std::vector<bool> boundary;
    std::vector<std::vector<GlobalIndex>> cells;
    const auto id = [n](int i, int j, int k) { return static_cast<GlobalIndex>((k * (n + 1) + j) * (n + 1) + i); };
    const double h = 1.0 / n;
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                double x = h * i;
                double y = h * j;
                double z = (dim == 3) ? h * k : 0.0;
                const bool on_boundary =
                    (i == 0 || j == 0 || i == n || j == n || (dim == 3 && (k == 0 || k == n)));
                if (!on_boundary) {
                    x += 0.13 * h * ((i + 2 * j + k) % 3 - 1);
                    y += 0.11 * h * ((2 * i + j + 2 * k) % 3 - 1);
                    if (dim == 3) {
                        z += 0.09 * h * ((i + j + 2 * k) % 3 - 1);
                    }
                }
                nodes.push_back({x, y, z});
                boundary.push_back(on_boundary);
            }
        }
    }
    for (int k = 0; k < std::max(nz, 1); ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                if (type == ElementType::Quad4) {
                    cells.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0)});
                } else if (type == ElementType::Triangle3) {
                    if ((i + j) % 2 == 0) {
                        cells.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0)});
                        cells.push_back({id(i, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0)});
                    } else {
                        cells.push_back({id(i, j, 0), id(i + 1, j, 0), id(i, j + 1, 0)});
                        cells.push_back({id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0)});
                    }
                } else if (type == ElementType::Hex8) {
                    cells.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
                                     id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1),
                                     id(i, j + 1, k + 1)});
                } else {
                    // Six tetrahedra around the cube's main diagonal (corner c = a + 2b + 4d).
                    const auto corner = [&](int c) { return id(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1)); };
                    const std::array<std::array<int, 2>, 6> paths{{{1, 3}, {1, 5}, {2, 3}, {2, 6}, {4, 5}, {4, 6}}};
                    for (const auto& path : paths) {
                        std::vector<GlobalIndex> c{corner(0), corner(path[0]), corner(path[1]), corner(7)};
                        if (signedTetVolume(nodes[static_cast<std::size_t>(c[0])], nodes[static_cast<std::size_t>(c[1])],
                                            nodes[static_cast<std::size_t>(c[2])],
                                            nodes[static_cast<std::size_t>(c[3])]) < 0.0) {
                            std::swap(c[1], c[2]);
                        }
                        cells.push_back(c);
                    }
                }
            }
        }
    }
    return std::make_shared<GridMeshAccess>(type, dim, std::move(nodes), std::move(cells), std::move(boundary));
}

// ---------------------------------------------------------------------------
// The model system.
// ---------------------------------------------------------------------------

constexpr double kKappa = 0.7;
constexpr double kBeta = 40.0;

/// u = 0 at the boundary nodes (every component) and p = 0 at node 0.
class HeldDofs final : public svmp::FE::constraints::ISystemConstraint {
public:
    HeldDofs(std::shared_ptr<GridMeshAccess> mesh, FieldId u, FieldId p) : mesh_(std::move(mesh)), u_(u), p_(p) {}

    void apply(const systems::FESystem& system, svmp::FE::constraints::AffineConstraints& constraints) override
    {
        const auto& u_map = system.fieldDofHandler(u_).getDofMap();
        const auto& p_map = system.fieldDofHandler(p_).getDofMap();
        const auto u_offset = system.fieldDofOffset(u_);
        const auto p_offset = system.fieldDofOffset(p_);
        std::set<GlobalIndex> held;
        for (GlobalIndex c = 0; c < mesh_->numCells(); ++c) {
            const auto& vertices = mesh_->cells().at(static_cast<std::size_t>(c));
            const auto u_dofs = u_map.getCellDofs(c);
            const auto p_dofs = p_map.getCellDofs(c);
            const auto nv = vertices.size();
            const auto dim = static_cast<std::size_t>(mesh_->dimension());
            for (std::size_t i = 0; i < nv; ++i) {
                if (mesh_->onBoundary(vertices[i])) {
                    for (std::size_t c = 0; c < dim; ++c) {
                        held.insert(u_dofs[c * nv + i] + u_offset);
                    }
                }
                if (vertices[i] == 0) {
                    held.insert(p_dofs[i] + p_offset);
                }
            }
        }
        for (const auto dof : held) {
            constraints.addDirichlet(dof, 0.0);
        }
    }

    bool updateValues(const systems::FESystem&, svmp::FE::constraints::AffineConstraints&, double, double) override
    {
        return false;
    }

    [[nodiscard]] bool isTimeDependent() const noexcept override { return false; }

    [[nodiscard]] systems::SetupStorageRequirements storageRequirements() const noexcept override { return {}; }

private:
    std::shared_ptr<GridMeshAccess> mesh_;
    FieldId u_;
    FieldId p_;
};

/// The load f(x, t): smooth, time dependent, not in any discrete space.
forms::FormExpr load(int dim)
{
    const auto x = forms::x();
    const auto t = forms::t();
    const auto c = [](double v) { return forms::FormExpr::constant(v); };
    const auto x0 = forms::component(x, 0);
    const auto x1 = forms::component(x, 1);
    const auto a = (c(1.0) + t + c(3.0) * t * t) * (c(1.0) + x0 - c(2.0) * x1 * x1);
    const auto b = forms::exp(-t) * (x0 * x1 - c(0.5) * x0 + c(0.25));
    if (dim == 2) {
        return forms::as_vector({a, b});
    }
    const auto x2 = forms::component(x, 2);
    return forms::as_vector({a + t * x2, b, (c(2.0) + t) * (c(1.0) - x2 + x0 * x1)});
}

struct Model {
    std::shared_ptr<GridMeshAccess> mesh;
    std::unique_ptr<systems::FESystem> sys;
    FieldId u{svmp::FE::INVALID_FIELD_ID};
    FieldId z{svmp::FE::INVALID_FIELD_ID};
    FieldId p{svmp::FE::INVALID_FIELD_ID};
    std::size_t n{0};
};

/// The load of the model.
enum class Load {
    Smooth,     ///< load(dim)
    Zero,       ///< f = 0
    Gradient,   ///< f = grad(phi), phi = x + 2 y (+ 3 z): balanced by p = phi at rest
};

/// phi of Load::Gradient (zero at node 0, the held multiplier node, the origin).
double restPotential(const std::array<Real, 3>& x)
{
    return x[0] + 2.0 * x[1] + 3.0 * x[2];
}

struct BuildOptions {
    bool declare_overlap{true};
    Load load{Load::Smooth};
    /// Also install "plain": the same rows with each rate term in its own
    /// field's row only (a nonsingular mass, no overlap).
    bool second_operator{false};
    /// The rate of u's rows on u alone, (dt(u), v) without (dt(z), v): the
    /// rate rows no longer act on the sum (a malformed closure).  The u rows
    /// then couple to z through (z, v / 2), as the coarse correction (z, L* v)
    /// of a closure does.
    bool covered_row_rate_on_u_only{false};
};

systems::FormInstallOptions compiledInstall()
{
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    return install;
}

Model buildModel(ElementType type, const BuildOptions& build = {})
{
    Model m;
    m.mesh = makeGrid(type, gridOf(type));
    m.sys = std::make_unique<systems::FESystem>(m.mesh);
    systems::FieldBinding fields(*m.sys, "overlap initialization test");
    const int dim = dimensionOf(type);
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, type, 1, dim));
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, type, 1, dim));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, type, 1, 1));
    m.u = U.id;
    m.z = Z.id;
    m.p = P.id;
    m.sys->addOperator("op");

    const auto kappa = forms::FormExpr::constant(kKappa);
    const auto beta = forms::FormExpr::constant(kBeta);
    const auto c = [](double v) { return forms::FormExpr::constant(v); };
    const auto f = build.load == Load::Smooth ? load(dim)
                   : build.load == Load::Zero
                       ? (dim == 2 ? forms::as_vector({c(0.0), c(0.0)}) : forms::as_vector({c(0.0), c(0.0), c(0.0)}))
                       : (dim == 2 ? forms::as_vector({c(1.0), c(2.0)}) : forms::as_vector({c(1.0), c(2.0), c(3.0)}));
    const auto rates =
        build.covered_row_rate_on_u_only
            ? forms::inner(forms::dt(U.state), U.test).dx() + forms::inner(forms::dt(U.state), Z.test).dx() +
                  forms::inner(forms::dt(Z.state), Z.test).dx()
            : forms::inner(forms::dt(U.state), U.test).dx() + forms::inner(forms::dt(Z.state), U.test).dx() +
                  forms::inner(forms::dt(U.state), Z.test).dx() + forms::inner(forms::dt(Z.state), Z.test).dx();
    const auto spatial = (kappa * forms::inner(forms::grad(U.state), forms::grad(U.test))).dx() -
                         (P.state * forms::div(U.test)).dx() - forms::inner(f, U.test).dx() +
                         (beta * forms::inner(Z.state, Z.test)).dx() +
                         forms::inner(forms::grad(P.state), Z.test).dx() - forms::inner(f, Z.test).dx() +
                         (P.test * forms::div(U.state)).dx() - forms::inner(forms::grad(P.test), Z.state).dx();
    const auto coarse_coupling = build.covered_row_rate_on_u_only
                                     ? (c(0.5) * forms::inner(Z.state, U.test)).dx() + spatial
                                     : spatial;
    (void)systems::installFormulation(*m.sys, "op", {m.u, m.z, m.p}, rates + coarse_coupling, compiledInstall());
    if (build.second_operator) {
        m.sys->addOperator("plain");
        const auto own_rates =
            forms::inner(forms::dt(U.state), U.test).dx() + forms::inner(forms::dt(Z.state), Z.test).dx();
        (void)systems::installFormulation(*m.sys, "plain", {m.u, m.z, m.p}, own_rates + spatial, compiledInstall());
    }
    m.sys->addSystemConstraint(std::make_unique<HeldDofs>(m.mesh, m.u, m.p));
    m.sys->attachment<svmp::FE::systems::EndpointAlgebraicFields>().algebraic_fields.insert(m.p);
    if (build.declare_overlap) {
        ts::declareOverlappingFields(*m.sys, "op", m.u, m.z, compiledInstall());
    }
    systems::SetupInputs inputs;
    inputs.topology_override = m.mesh->topology();
    m.sys->setup({}, inputs);
    m.n = static_cast<std::size_t>(m.sys->dofHandler().getNumDofs());
    return m;
}

/// Global DOFs of every field, and the held ones.
struct DofSets {
    std::vector<std::size_t> u_free{};
    std::vector<std::size_t> u_held{};
    std::vector<std::size_t> z{};
    std::vector<std::size_t> p_free{};
    std::vector<std::size_t> p_held{};
    /// u DOF of (vertex, component), for nodal data.
    std::map<std::pair<GlobalIndex, int>, std::size_t> u_node{};
};

DofSets dofSets(const Model& m)
{
    DofSets d;
    std::set<std::size_t> held;
    const auto& constraints = m.sys->constraints();
    constraints.forEach([&](const auto& line) { held.insert(static_cast<std::size_t>(line.slave_dof)); });
    const auto range = [&](FieldId f) {
        const auto first = static_cast<std::size_t>(m.sys->fieldDofOffset(f));
        const auto count = static_cast<std::size_t>(m.sys->fieldDofHandler(f).getNumDofs());
        return std::make_pair(first, first + count);
    };
    for (auto [i, e] = range(m.u); i < e; ++i) {
        (held.contains(i) ? d.u_held : d.u_free).push_back(i);
    }
    for (auto [i, e] = range(m.z); i < e; ++i) {
        d.z.push_back(i);
    }
    for (auto [i, e] = range(m.p); i < e; ++i) {
        (held.contains(i) ? d.p_held : d.p_free).push_back(i);
    }
    const auto& map = m.sys->fieldDofHandler(m.u).getDofMap();
    const auto offset = static_cast<std::size_t>(m.sys->fieldDofOffset(m.u));
    for (GlobalIndex c = 0; c < m.mesh->numCells(); ++c) {
        const auto& vertices = m.mesh->cells().at(static_cast<std::size_t>(c));
        const auto dofs = map.getCellDofs(c);
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            for (int c = 0; c < m.mesh->dimension(); ++c) {
                d.u_node[{vertices[i], c}] =
                    static_cast<std::size_t>(dofs[static_cast<std::size_t>(c) * vertices.size() + i]) + offset;
            }
        }
    }
    return d;
}

/// The cell kernels of @p op that do not run compiled (residual and tangent).
std::string interpretedCellTerms(const systems::FESystem& sys, const std::string& op)
{
    std::string out;
    int kernels = 0;
    const auto check = [&](const std::shared_ptr<assembly::AssemblyKernel>& kernel, bool residual, bool tangent,
                           const std::string& label) {
        ++kernels;
        const auto* wrapper = dynamic_cast<const forms::jit::JITKernelWrapper*>(kernel.get());
        if (wrapper == nullptr) {
            out += label + " without a JIT wrapper; ";
            return;
        }
        if (residual && !wrapper->hasCompiledResidualDispatch(forms::IntegralDomain::Cell, -1)) {
            out += label + " residual interpreted; ";
        }
        if (tangent && !wrapper->hasCompiledTangentDispatch(forms::IntegralDomain::Cell, -1)) {
            out += label + " tangent interpreted; ";
        }
    };
    for (const auto& term : sys.operatorDefinition(op).cells) {
        const auto* fused = dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get());
        if (fused == nullptr) {
            check(term.kernel, true, true, "cell term");
            continue;
        }
        for (std::size_t b = 0; b < fused->numBlocks(); ++b) {
            const auto& block = fused->blockSpec(b);
            if (!block.fallback_kernel || (!block.want_vector && !block.want_matrix)) {
                continue;
            }
            check(block.fallback_kernel, block.want_vector, block.want_matrix,
                  "block (" + std::to_string(block.test_field) + "," + std::to_string(block.trial_field) + ")");
        }
    }
    if (kernels == 0) {
        out += "no cell kernels; ";
    }
    return out;
}

// ---------------------------------------------------------------------------
// Dense algebra.
// ---------------------------------------------------------------------------

struct Dense {
    std::size_t rows{0};
    std::size_t cols{0};
    Vec a{};
    Dense() = default;
    Dense(std::size_t r, std::size_t c) : rows(r), cols(c), a(r * c, 0.0) {}
    double& operator()(std::size_t i, std::size_t j) { return a[i * cols + j]; }
    double operator()(std::size_t i, std::size_t j) const { return a[i * cols + j]; }
};

Dense sub(const Dense& A, const std::vector<std::size_t>& r, const std::vector<std::size_t>& c)
{
    Dense S(r.size(), c.size());
    for (std::size_t i = 0; i < r.size(); ++i) {
        for (std::size_t j = 0; j < c.size(); ++j) {
            S(i, j) = A(r[i], c[j]);
        }
    }
    return S;
}

Vec sub(const Vec& x, const std::vector<std::size_t>& r)
{
    Vec s(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) {
        s[i] = x[r[i]];
    }
    return s;
}

Vec mul(const Dense& A, const Vec& x)
{
    Vec y(A.rows, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < A.cols; ++j) {
            s += A(i, j) * x[j];
        }
        y[i] = s;
    }
    return y;
}

Dense mul(const Dense& A, const Dense& B)
{
    Dense C(A.rows, B.cols);
    for (std::size_t i = 0; i < A.rows; ++i) {
        for (std::size_t k = 0; k < A.cols; ++k) {
            const double a = A(i, k);
            if (a == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < B.cols; ++j) {
                C(i, j) += a * B(k, j);
            }
        }
    }
    return C;
}

Dense transpose(const Dense& A)
{
    Dense T(A.cols, A.rows);
    for (std::size_t i = 0; i < A.rows; ++i) {
        for (std::size_t j = 0; j < A.cols; ++j) {
            T(j, i) = A(i, j);
        }
    }
    return T;
}

Dense axpby(double a, const Dense& A, double b, const Dense& B)
{
    Dense C(A.rows, A.cols);
    for (std::size_t i = 0; i < C.a.size(); ++i) {
        C.a[i] = a * A.a[i] + b * B.a[i];
    }
    return C;
}

Vec axpby(double a, const Vec& x, double b, const Vec& y)
{
    Vec out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = a * x[i] + b * y[i];
    }
    return out;
}

/// Solve A X = B (B with several columns) by Gaussian elimination with partial pivoting.
Dense solve(Dense A, Dense B)
{
    const auto n = A.rows;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t piv = k;
        for (std::size_t i = k + 1; i < n; ++i) {
            if (std::abs(A(i, k)) > std::abs(A(piv, k))) {
                piv = i;
            }
        }
        if (piv != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A(k, j), A(piv, j));
            }
            for (std::size_t j = 0; j < B.cols; ++j) {
                std::swap(B(k, j), B(piv, j));
            }
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const double f = A(i, k) / A(k, k);
            if (f == 0.0) {
                continue;
            }
            for (std::size_t j = k; j < n; ++j) {
                A(i, j) -= f * A(k, j);
            }
            for (std::size_t j = 0; j < B.cols; ++j) {
                B(i, j) -= f * B(k, j);
            }
        }
    }
    Dense X(n, B.cols);
    for (std::size_t c = 0; c < B.cols; ++c) {
        for (std::size_t i = n; i-- > 0;) {
            double s = B(i, c);
            for (std::size_t j = i + 1; j < n; ++j) {
                s -= A(i, j) * X(j, c);
            }
            X(i, c) = s / A(i, i);
        }
    }
    return X;
}

Vec solve(const Dense& A, const Vec& b)
{
    Dense B(b.size(), 1);
    B.a = b;
    return solve(A, B).a;
}

/// [A B^T; B 0] [x; l] = [f; g].
std::pair<Vec, Vec> solveSaddle(const Dense& A, const Dense& Bt, const Dense& B, const Vec& f, const Vec& g)
{
    const auto n = A.rows;
    const auto m = B.rows;
    Dense K(n + m, n + m);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            K(i, j) = A(i, j);
        }
        for (std::size_t j = 0; j < m; ++j) {
            K(i, n + j) = Bt(i, j);
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            K(n + i, j) = B(i, j);
        }
    }
    Vec rhs(f);
    rhs.insert(rhs.end(), g.begin(), g.end());
    const auto x = solve(K, rhs);
    return {Vec(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(n)),
            Vec(x.begin() + static_cast<std::ptrdiff_t>(n), x.end())};
}

double norm(const Vec& x)
{
    double s = 0.0;
    for (const auto v : x) {
        s += v * v;
    }
    return std::sqrt(s);
}

double relativeDifference(const Vec& a, const Vec& b)
{
    return norm(axpby(1.0, a, -1.0, b)) / std::max(norm(b), 1e-300);
}

/// M-norm of x.
double massNorm(const Dense& M, const Vec& x)
{
    const auto Mx = mul(M, x);
    double s = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        s += x[i] * Mx[i];
    }
    return std::sqrt(std::max(s, 0.0));
}

/// A deterministic vector of the given size.
Vec pattern(std::size_t n, double phase)
{
    Vec x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::sin(0.91 * static_cast<double>(i) + phase) + 0.4 * std::cos(2.3 * static_cast<double>(i) - phase);
    }
    return x;
}

/// The operator at the zero state with the rate terms (unit stencil) and the
/// other terms weighted by @p rate_weight and @p spatial_weight.
systems::SystemStateView zeroState(const Vec& zero, double t, assembly::TimeIntegrationContext& context,
                                   double rate_weight, double spatial_weight)
{
    systems::SystemStateView state;
    state.time = t;
    state.dt = 1.0;
    state.u = std::span<const Real>(zero.data(), zero.size());
    state.u_prev = state.u;
    const systems::BackwardDifferenceIntegrator bdf1;
    context = bdf1.buildContext(1, state);
    context.time_derivative_term_weight = rate_weight;
    context.non_time_derivative_term_weight = spatial_weight;
    state.time_integration = &context;
    return state;
}

Dense assembleJacobian(const Model& m, double rate_weight, double spatial_weight)
{
    Vec zero(m.n, 0.0);
    assembly::TimeIntegrationContext context;
    const auto state = zeroState(zero, 0.0, context, rate_weight, spatial_weight);
    systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    assembly::DenseMatrixView J(static_cast<GlobalIndex>(m.n));
    J.zero();
    const auto result = m.sys->assemble(req, state, &J, nullptr);
    EXPECT_TRUE(result.success) << result.error_message;
    Dense A(m.n, m.n);
    for (std::size_t i = 0; i < m.n; ++i) {
        for (std::size_t j = 0; j < m.n; ++j) {
            A(i, j) = J.getMatrixEntry(static_cast<GlobalIndex>(i), static_cast<GlobalIndex>(j));
        }
    }
    return A;
}

// ---------------------------------------------------------------------------
// The reference in total variables.
// ---------------------------------------------------------------------------

struct Consistent {
    Vec y{};        ///< state with the multiplier
    Vec total_rate; ///< E u' + z' on the copy's DOFs
    Vec multiplier; ///< p on its free DOFs
    Vec rate_u{};   ///< u' on the free DOFs of u (the differentiated split)
    Vec rate_z{};   ///< z' = G - E u'
};

struct Reference {
    std::size_t n{0};
    DofSets d{};
    Dense M{};
    Dense K{};
    Model plain{};   ///< the model without the overlap declaration
    Dense E{};       ///< z coefficients of the free u DOFs: M_zz^{-1} M_zu
    Dense Mzz{};
    Dense Cz{};      ///< constraint rows (free p) on the copy
    Dense Kzp{};     ///< copy rows, free p columns
    Dense Asplit{};  ///< split rows on u with z = U - E u: (K_uu - E^T K_zu) - (K_uz - E^T K_zz) E
    Dense Bsplit{};  ///< split rows on U: K_uz - E^T K_zz

    [[nodiscard]] Vec load(double t) const
    {
        Vec zero(n, 0.0);
        assembly::TimeIntegrationContext context;
        const auto state = zeroState(zero, t, context, 0.0, 1.0);
        systems::AssemblyRequest req;
        req.op = "op";
        req.want_vector = true;
        assembly::DenseVectorView R(static_cast<GlobalIndex>(n));
        R.zero();
        const auto result = plain.sys->assemble(req, state, nullptr, &R);
        EXPECT_TRUE(result.success) << result.error_message;
        Vec b(n);
        for (std::size_t i = 0; i < n; ++i) {
            b[i] = -static_cast<double>(R.getVectorEntry(static_cast<GlobalIndex>(i)));
        }
        return b;
    }

    /// The total U = E u + z of a state.
    [[nodiscard]] Vec total(const Vec& y) const
    {
        return axpby(1.0, sub(y, d.z), 1.0, mul(E, sub(y, d.u_free)));
    }

    /// The consistent data at time t from the given state (held DOFs zero).
    [[nodiscard]] Consistent consistent(const Vec& given, double t) const
    {
        // 1. M-orthogonal projection of the total onto {C_z U = 0}.
        const auto U_given = total(given);
        const auto [U, unused] =
            solveSaddle(Mzz, transpose(Cz), Cz, mul(Mzz, U_given), Vec(Cz.rows, 0.0));
        (void)unused;
        // 2. The split: Asplit u + Bsplit U = b_u - E^T b_z (the multiplier drops out).
        const auto b = load(t);
        const auto rhs_split = axpby(1.0, axpby(1.0, sub(b, d.u_free), -1.0, mul(transpose(E), sub(b, d.z))), -1.0,
                                     mul(Bsplit, U));
        const auto u = solve(Asplit, rhs_split);
        const auto z = axpby(1.0, U, -1.0, mul(E, u));
        Consistent c;
        c.y.assign(n, 0.0);
        for (std::size_t i = 0; i < d.u_free.size(); ++i) {
            c.y[d.u_free[i]] = u[i];
        }
        for (std::size_t i = 0; i < d.z.size(); ++i) {
            c.y[d.z[i]] = z[i];
        }
        // 3. Rate and multiplier: M_zz G + K_zp p = b_z - K_zu u - K_zz z, C_z G = 0.
        const auto Kz_u = sub(K, d.z, d.u_free);
        const auto Kz_z = sub(K, d.z, d.z);
        const auto f_z = axpby(1.0, sub(b, d.z), -1.0, axpby(1.0, mul(Kz_u, u), 1.0, mul(Kz_z, z)));
        auto [G, p] = solveSaddle(Mzz, Kzp, Cz, f_z, Vec(Cz.rows, 0.0));
        c.total_rate = G;
        c.multiplier = p;
        // 4. The split differentiated in time (its data cancel between the
        //    rows): Asplit u' + Bsplit G = 0, z' = G - E u'.
        auto split_rate_rhs = mul(Bsplit, G);
        for (auto& v : split_rate_rhs) {
            v = -v;
        }
        c.rate_u = solve(Asplit, split_rate_rhs);
        c.rate_z = axpby(1.0, G, -1.0, mul(E, c.rate_u));
        for (std::size_t i = 0; i < d.p_free.size(); ++i) {
            c.y[d.p_free[i]] = p[i];
        }
        return c;
    }

    /// |U - P U|_M / |U|_M: the part of a total (or a total rate) that violates the constraint.
    [[nodiscard]] double incompatibleFraction(const Vec& U) const
    {
        const auto [PU, unused] = solveSaddle(Mzz, transpose(Cz), Cz, mul(Mzz, U), Vec(Cz.rows, 0.0));
        (void)unused;
        return massNorm(Mzz, axpby(1.0, U, -1.0, PU)) / massNorm(Mzz, U);
    }
};

Reference buildReference(ElementType type)
{
    Reference ref;
    ref.plain = buildModel(type, {.declare_overlap = false});
    ref.d = dofSets(ref.plain);
    ref.n = ref.plain.n;
    // Only free rows and columns are read: the held ones carry the constraints.
    ref.M = assembleJacobian(ref.plain, 1.0, 0.0);
    ref.K = assembleJacobian(ref.plain, 0.0, 1.0);
    const auto& d = ref.d;
    ref.Mzz = sub(ref.M, d.z, d.z);
    ref.E = solve(ref.Mzz, sub(ref.M, d.z, d.u_free));
    ref.Cz = sub(ref.K, d.p_free, d.z);
    ref.Kzp = sub(ref.K, d.z, d.p_free);
    const auto Et = transpose(ref.E);
    const auto Kuu = axpby(1.0, sub(ref.K, d.u_free, d.u_free), -1.0, mul(Et, sub(ref.K, d.z, d.u_free)));
    ref.Bsplit = axpby(1.0, sub(ref.K, d.u_free, d.z), -1.0, mul(Et, sub(ref.K, d.z, d.z)));
    ref.Asplit = axpby(1.0, Kuu, -1.0, mul(ref.Bsplit, ref.E));
    return ref;
}

// ---------------------------------------------------------------------------
// Service and time-loop runs.
// ---------------------------------------------------------------------------

/// A sparse direct solve.  It is one LU factorization; its residual check,
/// relative only, detects a failed factorization: the 1/dt-scaled saddle-point
/// systems of the smallest steps leave relative residuals near 1e-10.
svmp::FE::backends::SolverOptions directSolve()
{
    auto opts = ts_test::directSolve();
    opts.abs_tol = 0.0;
    opts.rel_tol = 1e-8;
    return opts;
}

Vec copyOf(std::span<const Real> s)
{
    return Vec(s.begin(), s.end());
}

void setVector(svmp::FE::backends::GenericVector& v, const Vec& values)
{
    ts_test::setVectorByDof(v, std::vector<Real>(values.begin(), values.end()));
}

struct ServiceResult {
    ts::OverlapInitializationReport report{};
    Vec y{};
    Vec rate{};
    std::string message{};
    bool ok{false};
};

ServiceResult runService(ElementType type, const Vec& given, const BuildOptions& build = {})
{
    ServiceResult r;
    auto m = buildModel(type, build);
    auto factory = ts_test::createTestFactory();
    if (!factory) {
        r.message = "Eigen backend not available";
        return r;
    }
    auto linear = factory->createLinearSolver(directSolve());
    auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        setVector(history.uPrevK(k), given);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(0.01);
    try {
        r.report = ts::initializeOverlappingFields(*m.sys, *factory, *linear, history, {.time = 0.0});
        r.ok = true;
    } catch (const std::exception& e) {
        r.message = e.what();
        return r;
    }
    r.y = copyOf(history.uSpan());
    r.rate = copyOf(history.uDotSpan());
    for (int k = 1; k <= history.historyDepth(); ++k) {
        EXPECT_EQ(copyOf(history.uPrevKSpan(k)), r.y) << "history slot " << k;
    }
    return r;
}

enum class Scheme { BDF1, BDF2, GeneralizedAlpha };

const char* schemeName(Scheme s)
{
    switch (s) {
        case Scheme::BDF1: return "BE";
        case Scheme::BDF2: return "BDF2+CN";
        case Scheme::GeneralizedAlpha: return "GA(0.5)";
    }
    return "?";
}

constexpr double kRhoInf = 0.5;

struct RunSpec {
    Scheme scheme{Scheme::GeneralizedAlpha};
    double dt{1e-2};
    int steps{1};
    Vec state{};
    std::optional<Vec> rate{};
    bool service{false};
    bool rate_from_pde{true};
    bool declare_overlap{true};
    bool second_operator{false};
    std::string operator_tag{"op"};
};

struct RunRecord {
    bool ok{false};
    std::string message{};
    std::vector<Vec> stages{};    ///< GA stage states
    std::vector<Vec> endpoints{}; ///< accepted states
    std::vector<Vec> rates{};     ///< accepted carried rates (GA)
    Vec initial{};
    std::string interpreted{};
};

RunRecord runLoop(ElementType type, const RunSpec& spec)
{
    RunRecord rec;
    auto m = buildModel(type, {.declare_overlap = spec.declare_overlap, .second_operator = spec.second_operator});
    auto factory = ts_test::createTestFactory();
    if (!factory) {
        rec.message = "Eigen backend not available";
        return rec;
    }
    auto linear = factory->createLinearSolver(directSolve());
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        setVector(history.uPrevK(k), spec.state);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(spec.dt);
    if (spec.rate) {
        history.ensureSecondOrderState(*factory);
        setVector(history.uDot(), *spec.rate);
    }
    try {
        if (spec.service) {
            (void)ts::initializeOverlappingFields(*m.sys, *factory, *linear, history, {.time = 0.0});
        }
        rec.initial = copyOf(history.uSpan());

        ts::TimeLoopOptions opts;
        opts.t0 = 0.0;
        opts.t_end = spec.dt * spec.steps;
        opts.dt = spec.dt;
        opts.max_steps = spec.steps + 2;
        opts.newton.residual_op = spec.operator_tag;
        opts.newton.jacobian_op = spec.operator_tag;
        opts.newton.max_iterations = 3;
        opts.newton.min_iterations = 1;
        // The model is linear: the one Newton step taken (min_iterations)
        // solves it to round-off; the tolerances only accept that step at
        // every step size (the residual floor grows like 1/dt).
        opts.newton.abs_tolerance = 1e-9;
        opts.newton.rel_tolerance = 1e-10;
        opts.initialize_first_order_rate_from_pde = spec.rate_from_pde;
        switch (spec.scheme) {
            case Scheme::BDF1: opts.scheme = ts::SchemeKind::BackwardEuler; break;
            case Scheme::BDF2: opts.scheme = ts::SchemeKind::BDF2; break;
            case Scheme::GeneralizedAlpha:
                opts.scheme = ts::SchemeKind::GeneralizedAlpha;
                opts.generalized_alpha_rho_inf = kRhoInf;
                break;
        }
        ts::TimeLoopCallbacks callbacks;
        callbacks.on_step_accepted = [&](ts::TimeHistory& h) {
            rec.endpoints.push_back(copyOf(h.uSpan()));
            rec.rates.push_back(h.hasUDotState() ? copyOf(h.uDotSpan()) : Vec{});
        };
        if (spec.scheme == Scheme::GeneralizedAlpha) {
            callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& stage) {
                rec.stages.push_back(copyOf(stage.state_vector->localSpan()));
            };
        }
        ts::TimeLoop loop(opts);
        const auto report = loop.run(transient, *factory, *linear, history, callbacks);
        rec.ok = report.success;
        rec.message = report.message;
    } catch (const std::exception& e) {
        rec.ok = false;
        rec.message = e.what();
    }
    rec.interpreted = interpretedCellTerms(*m.sys, "op");
    return rec;
}

/// The multiplier entries of a state.
Vec multiplierOf(const Reference& ref, const Vec& y)
{
    return sub(y, ref.d.p_free);
}

/// The multiplier the first step of @p run solved for: the stage value under
/// generalized alpha, the endpoint otherwise.
Vec firstMultiplier(const Reference& ref, const RunRecord& run, Scheme scheme)
{
    const auto& y = (scheme == Scheme::GeneralizedAlpha) ? run.stages.at(0) : run.endpoints.at(0);
    return multiplierOf(ref, y);
}

std::string fmt(double v)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3e", v);
    return buf;
}

/// Base data: the nodal interpolant of a smooth field (zero on the boundary
/// by the constraint), a copy and a multiplier that are pseudo-random.
Vec baseData(const Reference& ref, const Model& m)
{
    Vec y(ref.n, 0.0);
    for (const auto& [key, dof] : ref.d.u_node) {
        const auto xyz = m.mesh->getNodeCoordinates(key.first);
        const double x = xyz[0];
        const double yy = xyz[1];
        const double zz = xyz[2];
        const double bump = x * (1.0 - x) * yy * (1.0 - yy) * (m.mesh->dimension() == 3 ? 4.0 * zz * (1.0 - zz) : 1.0);
        y[dof] = (key.second == 0) ? 16.0 * bump * (1.0 + x)
                 : (key.second == 1) ? 8.0 * bump * (2.0 - 3.0 * yy + x)
                                     : 12.0 * bump * (1.0 + yy - zz);
    }
    const auto zz = pattern(ref.d.z.size(), 0.4);
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        y[ref.d.z[i]] = 0.05 * zz[i];
    }
    const auto pp = pattern(ref.d.p_free.size(), 1.7);
    for (std::size_t i = 0; i < ref.d.p_free.size(); ++i) {
        y[ref.d.p_free[i]] = 0.3 * pp[i];
    }
    for (const auto i : ref.d.u_held) {
        y[i] = 0.0;
    }
    return y;
}

/// The total rate of the rate rows of the copy alone, without the
/// multiplier: M_zz G = b_z - K_zu u - K_zz z.
Vec massOnlyTotalRate(const Reference& ref, const Consistent& c)
{
    const auto b = ref.load(0.0);
    const auto f_z = axpby(1.0, sub(b, ref.d.z), -1.0,
                           axpby(1.0, mul(sub(ref.K, ref.d.z, ref.d.u_free), sub(c.y, ref.d.u_free)), 1.0,
                                 mul(sub(ref.K, ref.d.z, ref.d.z), sub(c.y, ref.d.z))));
    return solve(ref.Mzz, f_z);
}

class OverlappingFieldInitialization : public ::testing::TestWithParam<ElementType> {};

// ---------------------------------------------------------------------------
// P2-D-1: exactness against the reference, from three incompatible inputs.
// ---------------------------------------------------------------------------

TEST_P(OverlappingFieldInitialization, RepairsIncompatibleDataExactly)
{
    const auto type = GetParam();
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const auto ref = buildReference(type);
    const auto probe_model = buildModel(type);
    const auto base = baseData(ref, probe_model);
    const auto star = ref.consistent(base, 0.0);

    // (C) only the constraint violated: an incompatible total change with
    // the split response of u, so the split rows still hold.
    const auto dU = pattern(ref.d.z.size(), 2.9);
    const auto du = solve(ref.Asplit, axpby(-1.0, mul(ref.Bsplit, dU), 0.0, mul(ref.Bsplit, dU)));
    const auto dz = axpby(1.0, dU, -1.0, mul(ref.E, du));
    Vec input_c = star.y;
    for (std::size_t i = 0; i < ref.d.u_free.size(); ++i) {
        input_c[ref.d.u_free[i]] += 0.2 * du[i];
    }
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        input_c[ref.d.z[i]] += 0.2 * dz[i];
    }
    // (S) only the split violated: a kernel vector (k, -E k).
    const auto k = pattern(ref.d.u_free.size(), 0.8);
    const auto Ek = mul(ref.E, k);
    Vec input_s = star.y;
    for (std::size_t i = 0; i < ref.d.u_free.size(); ++i) {
        input_s[ref.d.u_free[i]] += 0.1 * k[i];
    }
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        input_s[ref.d.z[i]] -= 0.1 * Ek[i];
    }
    // (G) generic data: everything violated, the multiplier too.
    const auto& input_g = base;

    std::printf("[P2-D-1] %s grid %d: n = %zu (u free %zu, z %zu, p free %zu)\n", elementName(type), gridOf(type),
                ref.n, ref.d.u_free.size(), ref.d.z.size(), ref.d.p_free.size());
    const struct {
        const char* name;
        const Vec* input;
    } cases[] = {{"constraint", &input_c}, {"split", &input_s}, {"generic", &input_g}};
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const auto expected = ref.consistent(*c.input, 0.0);
        const auto result = runService(type, *c.input);
        ASSERT_TRUE(result.ok) << result.message;
        const auto& rep = result.report;
        const double state_diff = relativeDifference(sub(result.y, ref.d.u_free), sub(expected.y, ref.d.u_free)) +
                                  relativeDifference(sub(result.y, ref.d.z), sub(expected.y, ref.d.z));
        const double multiplier_diff = relativeDifference(multiplierOf(ref, result.y), expected.multiplier);
        // The total rate E u' + z' of the service's carried rate.
        const auto service_total_rate = ref.total(result.rate);
        const double rate_diff = relativeDifference(service_total_rate, expected.total_rate);
        const double incompatible_in = ref.incompatibleFraction(ref.total(*c.input));
        // The rates of the two fields (individually compatible).
        const double rate_u_diff = relativeDifference(sub(result.rate, ref.d.u_free), expected.rate_u);
        const double rate_z_diff = relativeDifference(sub(result.rate, ref.d.z), expected.rate_z);
        std::printf("[P2-D-1]   %-10s in: incompatible %s constraint %s split %s | out: state %s multiplier %s rate %s"
                    " | defects constraint %s split %s rate %s hidden %s (rate incompatible %s) | structure %s %s %s %s"
                    " derived %s %s | its %d %d | per-field rates u %s z %s split %s\n",
                    c.name, fmt(incompatible_in).c_str(), fmt(rep.constraint_defect_before).c_str(),
                    fmt(rep.split_defect_before).c_str(), fmt(state_diff).c_str(), fmt(multiplier_diff).c_str(),
                    fmt(rate_diff).c_str(), fmt(rep.constraint_defect).c_str(), fmt(rep.split_defect).c_str(),
                    fmt(rep.rate_defect).c_str(), fmt(rep.rate_constraint_defect).c_str(),
                    fmt(ref.incompatibleFraction(service_total_rate)).c_str(),
                    fmt(rep.mass_kernel_defect).c_str(), fmt(rep.constraint_kernel_defect).c_str(),
                    fmt(rep.split_multiplier_defect).c_str(), fmt(rep.constraint_multiplier_defect).c_str(),
                    fmt(rep.split_rows_defect).c_str(), fmt(rep.rows_operator_defect).c_str(),
                    rep.projection_iterations, rep.split_iterations, fmt(rate_u_diff).c_str(),
                    fmt(rate_z_diff).c_str(), fmt(rep.rate_split_defect).c_str());
        EXPECT_LE(state_diff, 1e-11);
        EXPECT_LE(multiplier_diff, 1e-11);
        EXPECT_LE(rate_diff, 1e-11);
        EXPECT_LE(rep.constraint_defect, 1e-12);
        EXPECT_LE(rep.split_defect, 1e-12);
        EXPECT_LE(rep.rate_defect, 1e-12);
        EXPECT_LE(rep.rate_constraint_defect, 1e-12);
        EXPECT_LE(rep.mass_kernel_defect, 1e-12);
        EXPECT_LE(rep.constraint_kernel_defect, 1e-12);
        EXPECT_LE(rep.split_multiplier_defect, 1e-12);
        EXPECT_LE(rep.constraint_multiplier_defect, 1e-12);
        EXPECT_LE(rep.split_rows_defect, 1e-12);
        EXPECT_LE(rep.rows_operator_defect, 1e-12);
        // The rates of u and z each match the differentiated split; p has none.
        EXPECT_LE(rate_u_diff, 1e-11);
        EXPECT_LE(rate_z_diff, 1e-11);
        EXPECT_LE(rep.rate_split_defect, 1e-12);
        EXPECT_GE(norm(expected.rate_u), 1e-3 * norm(expected.rate_z));
        EXPECT_EQ(norm(sub(result.rate, ref.d.p_free)), 0.0);
        if (std::string(c.name) == "constraint") {
            EXPECT_GE(rep.constraint_defect_before, 1e-3);
            EXPECT_LE(rep.split_defect_before, 1e-12);
        } else if (std::string(c.name) == "split") {
            EXPECT_LE(rep.constraint_defect_before, 1e-12);
            EXPECT_GE(rep.split_defect_before, 1e-3);
            // The split-violated data are the consistent data moved along the kernel.
            EXPECT_LE(relativeDifference(result.y, star.y), 1e-11);
        } else {
            EXPECT_GE(rep.constraint_defect_before, 1e-3);
            EXPECT_GE(rep.split_defect_before, 1e-3);
        }
    }
    // (R) a carried rate that violates only the differentiated constraint:
    // the rate of the mass rows alone at the consistent state.  The service
    // recomputes the rate from the state, so its result is that of (S).
    {
        const auto G = massOnlyTotalRate(ref, star);
        const double incompatible = ref.incompatibleFraction(G);
        const auto result = runService(type, star.y);
        ASSERT_TRUE(result.ok) << result.message;
        const double rate_diff = relativeDifference(ref.total(result.rate), star.total_rate);
        std::printf("[P2-D-1]   rate       in: mass-only rate incompatible %s | out: rate %s hidden %s\n",
                    fmt(incompatible).c_str(), fmt(rate_diff).c_str(),
                    fmt(result.report.rate_constraint_defect).c_str());
        EXPECT_GE(incompatible, 1e-3);
        EXPECT_LE(rate_diff, 1e-11);
    }

    // Compiled residual and tangent of the operator and the derived ones.
    const auto m = buildModel(type);
    EXPECT_EQ(interpretedCellTerms(*m.sys, "op"), "");
    EXPECT_EQ(interpretedCellTerms(*m.sys, "op.overlap_split"), "");
    EXPECT_EQ(interpretedCellTerms(*m.sys, "op.overlap_rows"), "");
}

// ---------------------------------------------------------------------------
// P2-D-3: only the total of the carried rate reaches a solved field.
// ---------------------------------------------------------------------------

TEST_P(OverlappingFieldInitialization, CarriedRateKernelNeverReachesTheFields)
{
    const auto type = GetParam();
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const auto ref = buildReference(type);
    const auto base = baseData(ref, buildModel(type));
    const auto star = ref.consistent(base, 0.0);
    Vec rate(ref.n, 0.0);
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        rate[ref.d.z[i]] = star.total_rate[i];
    }
    const auto k = pattern(ref.d.u_free.size(), 3.3);
    const auto Ek = mul(ref.E, k);
    Vec shifted = rate;
    for (std::size_t i = 0; i < ref.d.u_free.size(); ++i) {
        shifted[ref.d.u_free[i]] += k[i];
    }
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        shifted[ref.d.z[i]] -= Ek[i];
    }
    RunSpec a{.scheme = Scheme::GeneralizedAlpha, .dt = 0.05, .steps = 5, .state = star.y, .rate = rate};
    RunSpec b = a;
    b.rate = shifted;
    const auto ra = runLoop(type, a);
    const auto rb = runLoop(type, b);
    ASSERT_TRUE(ra.ok) << ra.message;
    ASSERT_TRUE(rb.ok) << rb.message;
    ASSERT_EQ(ra.endpoints.size(), 5u);
    ASSERT_EQ(rb.endpoints.size(), 5u);
    double field_diff = 0.0;
    double rate_diff = 0.0;
    for (std::size_t s = 0; s < ra.endpoints.size(); ++s) {
        field_diff = std::max(field_diff, relativeDifference(rb.endpoints[s], ra.endpoints[s]));
        field_diff = std::max(field_diff, relativeDifference(rb.stages[s], ra.stages[s]));
        rate_diff = std::max(rate_diff, relativeDifference(rb.rates[s], ra.rates[s]));
    }
    std::printf("[P2-D-3] %s GA(0.5) 5 steps: fields max rel diff %s, per-field carried rates max rel diff %s\n",
                elementName(type), fmt(field_diff).c_str(), fmt(rate_diff).c_str());
    EXPECT_LE(field_diff, 1e-12);
    EXPECT_GE(rate_diff, 1e-3);
}

// ---------------------------------------------------------------------------
// P2-D-4: the start-up rate solve refuses a declared overlap without a rate.
// ---------------------------------------------------------------------------

TEST_P(OverlappingFieldInitialization, TimeLoopRefusesTheMassOnlyStartUpRate)
{
    const auto type = GetParam();
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const auto ref = buildReference(type);
    const auto base = baseData(ref, buildModel(type));
    const auto refused = runLoop(type, {.scheme = Scheme::GeneralizedAlpha, .dt = 0.01, .steps = 1, .state = base});
    EXPECT_FALSE(refused.ok);
    std::printf("[P2-D-4] %s refusal: %s\n", elementName(type), refused.message.c_str());
    EXPECT_NE(refused.message.find("initializeOverlappingFields"), std::string::npos) << refused.message;
    EXPECT_NE(refused.message.find("'z' overlaps field 'u'"), std::string::npos) << refused.message;
    EXPECT_TRUE(refused.endpoints.empty());
    const auto served =
        runLoop(type, {.scheme = Scheme::GeneralizedAlpha, .dt = 0.01, .steps = 1, .state = base, .service = true});
    EXPECT_TRUE(served.ok) << served.message;
    EXPECT_EQ(served.interpreted, "");
    // The refusal is for the declared operator only: another operator of the
    // same system, without the overlap, starts with its own rate solve.
    RunSpec other{.scheme = Scheme::GeneralizedAlpha, .dt = 0.01, .steps = 1, .state = base};
    other.second_operator = true;
    other.operator_tag = "plain";
    const auto plain = runLoop(type, other);
    EXPECT_TRUE(plain.ok) << plain.message;
    other.operator_tag = "op";
    const auto declared = runLoop(type, other);
    EXPECT_FALSE(declared.ok);
    EXPECT_NE(declared.message.find("initializeOverlappingFields"), std::string::npos) << declared.message;
}

// ---------------------------------------------------------------------------
// P2-D-2: the start-up impulse across steps.
// ---------------------------------------------------------------------------

TEST(OverlappingFieldInitializationImpulse, StartUpImpulseAcrossSteps)
{
    const auto type = ElementType::Triangle3;
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const auto ref = buildReference(type);
    const auto base = baseData(ref, buildModel(type));
    const auto star = ref.consistent(base, 0.0);
    // (C) constraint-violating data: the base data (the generic input) has an
    // incompatible total; the consistent multiplier of its repaired data is
    // the reference of every run from it.
    const auto& p_ref = star.multiplier;
    const double p_norm = norm(p_ref);
    // The individually compatible rates of the consistent data.
    Vec consistent_rate(ref.n, 0.0);
    for (std::size_t i = 0; i < ref.d.u_free.size(); ++i) {
        consistent_rate[ref.d.u_free[i]] = star.rate_u[i];
    }
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        consistent_rate[ref.d.z[i]] = star.rate_z[i];
    }
    // (R) the rate of the mass rows alone, without the multiplier.
    Vec mass_only_rate(ref.n, 0.0);
    {
        const auto G = massOnlyTotalRate(ref, star);
        for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
            mass_only_rate[ref.d.z[i]] = G[i];
        }
        std::printf("[P2-D-2] mass-only rate: incompatible fraction %s of its total\n",
                    fmt(ref.incompatibleFraction(G)).c_str());
    }
    // (S) split-violated data.
    const auto kk = pattern(ref.d.u_free.size(), 0.8);
    const auto Ek = mul(ref.E, kk);
    Vec input_s = star.y;
    Vec kernel(ref.n, 0.0);
    for (std::size_t i = 0; i < ref.d.u_free.size(); ++i) {
        input_s[ref.d.u_free[i]] += 0.1 * kk[i];
        kernel[ref.d.u_free[i]] = 0.1 * kk[i];
    }
    for (std::size_t i = 0; i < ref.d.z.size(); ++i) {
        input_s[ref.d.z[i]] -= 0.1 * Ek[i];
        kernel[ref.d.z[i]] = -0.1 * Ek[i];
    }

    const std::vector<double> steps{1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
    std::map<std::string, std::vector<double>> impulse;
    const auto measure = [&](const std::string& label, Scheme scheme, const RunSpec& spec) {
        const auto run = runLoop(type, spec);
        if (!run.ok || (scheme == Scheme::GeneralizedAlpha ? run.stages.empty() : run.endpoints.empty())) {
            ADD_FAILURE() << label << " dt " << spec.dt << ": " << run.message;
            impulse[label].push_back(std::nan(""));
            return run;
        }
        impulse[label].push_back(norm(axpby(1.0, firstMultiplier(ref, run, scheme), -1.0, p_ref)) / p_norm);
        return run;
    };
    std::vector<double> split_ratio_without;
    std::vector<double> split_diff_with;
    std::vector<double> split_diff_without;
    for (const double dt : steps) {
        for (const auto scheme : {Scheme::BDF1, Scheme::BDF2, Scheme::GeneralizedAlpha}) {
            const std::string s = schemeName(scheme);
            (void)measure(s + " service", scheme, {.scheme = scheme, .dt = dt, .state = base, .service = true});
            RunSpec without{.scheme = scheme, .dt = dt, .state = base};
            if (scheme == Scheme::GeneralizedAlpha) {
                without.rate_from_pde = false;  // the declared overlap refuses the mass-only rate
            }
            (void)measure(s + " no service", scheme, without);
        }
        // (R) consistent state, incompatible carried rate (GA).
        (void)measure("GA rate no service", Scheme::GeneralizedAlpha,
                      {.scheme = Scheme::GeneralizedAlpha, .dt = dt, .state = star.y, .rate = mass_only_rate});
        (void)measure("GA rate service", Scheme::GeneralizedAlpha,
                      {.scheme = Scheme::GeneralizedAlpha, .dt = dt, .state = star.y, .rate = mass_only_rate,
                       .service = true});
        // (S) split-violated state, consistent total rate (GA): the first
        // endpoint moves by -(1 - alpha_f)/alpha_f times the kernel vector.
        const auto consistent_run = runLoop(
            type, {.scheme = Scheme::GeneralizedAlpha, .dt = dt, .state = star.y, .rate = consistent_rate});
        const auto split_run = runLoop(
            type, {.scheme = Scheme::GeneralizedAlpha, .dt = dt, .state = input_s, .rate = consistent_rate});
        const auto split_service = runLoop(type, {.scheme = Scheme::GeneralizedAlpha, .dt = dt, .state = input_s,
                                                  .rate = consistent_rate, .service = true});
        ASSERT_TRUE(consistent_run.ok && split_run.ok && split_service.ok)
            << consistent_run.message << split_run.message << split_service.message;
        const auto params = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(kRhoInf);
        const double factor = -(1.0 - params.alpha_f) / params.alpha_f;
        const auto moved = axpby(1.0, split_run.endpoints.at(0), -1.0, consistent_run.endpoints.at(0));
        const auto expected = axpby(factor, kernel, 0.0, kernel);
        split_ratio_without.push_back(relativeDifference(sub(moved, ref.d.u_free), sub(expected, ref.d.u_free)));
        split_diff_with.push_back(relativeDifference(split_service.endpoints.at(0), consistent_run.endpoints.at(0)));
        split_diff_without.push_back(relativeDifference(split_run.endpoints.at(0), consistent_run.endpoints.at(0)));
    }

    std::printf("[P2-D-2] Tri3 grid %d, I(dt) = |p_first - p0| / |p0| (GA: stage, BE/BDF2: first endpoint)\n",
                gridOf(type));
    std::printf("[P2-D-2] %-22s", "run \\ dt");
    for (const double dt : steps) {
        std::printf(" %10s", fmt(dt).c_str());
    }
    std::printf("\n");
    for (const auto& [label, values] : impulse) {
        std::printf("[P2-D-2] %-22s", label.c_str());
        for (const double v : values) {
            std::printf(" %10s", fmt(v).c_str());
        }
        std::printf("\n");
    }
    std::printf("[P2-D-2] %-22s", "GA split: endpoint err");
    for (const double v : split_ratio_without) {
        std::printf(" %10s", fmt(v).c_str());
    }
    std::printf("   (|du1 - factor k| / |factor k|, no service)\n");
    std::printf("[P2-D-2] %-22s", "GA split: service diff");
    for (const double v : split_diff_with) {
        std::printf(" %10s", fmt(v).c_str());
    }
    std::printf("   (|y1 - y1*| / |y1*|)\n");
    std::printf("[P2-D-2] %-22s", "GA split: no-service diff");
    for (const double v : split_diff_without) {
        std::printf(" %10s", fmt(v).c_str());
    }
    std::printf("   (|y1 - y1*| / |y1*|)\n");

    // (a) with the service the first multiplier converges to p0 like dt.
    for (const auto scheme : {Scheme::BDF1, Scheme::BDF2, Scheme::GeneralizedAlpha}) {
        const auto& v = impulse[std::string(schemeName(scheme)) + " service"];
        ASSERT_EQ(v.size(), steps.size());
        EXPECT_LE(v.back(), 1e-4) << schemeName(scheme);
        for (std::size_t i = 1; i < v.size(); ++i) {
            EXPECT_LT(v[i], v[i - 1]) << schemeName(scheme) << " at dt " << steps[i];
        }
    }
    // (b) constraint-violating data without the service: a 1/dt impulse,
    //     every tenfold smaller step a tenfold larger multiplier.
    for (const auto scheme : {Scheme::BDF1, Scheme::BDF2, Scheme::GeneralizedAlpha}) {
        const auto& v = impulse[std::string(schemeName(scheme)) + " no service"];
        EXPECT_GE(v.back() / v.front(), 1e3) << schemeName(scheme);
        for (std::size_t i = 1; i < v.size(); ++i) {
            EXPECT_NEAR(v[i] / v[i - 1], 10.0, 1.0) << schemeName(scheme) << " at dt " << steps[i];
        }
    }
    // (c) an incompatible carried rate leaves the stage error -(1 - alpha_m/gamma)
    //     = 1/4 of the multiplier at rho_inf = 0.5 (derivation section 5), which
    //     the service removes.
    EXPECT_NEAR(impulse["GA rate no service"].back(), 0.25, 1e-3);
    EXPECT_LE(impulse["GA rate service"].back(), 1e-4);
    // (d) the split.
    // With the service the first endpoint equals the consistent one up to
    // round-off, which the step amplifies with its 1/dt conditioning.
    for (std::size_t i = 0; i < steps.size(); ++i) {
        EXPECT_LE(split_ratio_without[i], 1e-10) << "dt " << steps[i];
        EXPECT_LE(split_diff_with[i], 1e-14 / steps[i]) << "dt " << steps[i];
    }
}

INSTANTIATE_TEST_SUITE_P(Elements, OverlappingFieldInitialization,
                         ::testing::Values(ElementType::Triangle3, ElementType::Quad4, ElementType::Tetra4,
                                           ElementType::Hex8),
                         [](const ::testing::TestParamInfo<ElementType>& param_info) {
                             return std::string(elementName(param_info.param));
                         });

// ---------------------------------------------------------------------------
// P2-D-7: the refusal reaches the caller under a retrying step controller.
// ---------------------------------------------------------------------------

// A start from rest: zero data (zero state, load and rates), and a
// hydrostatic rest (u = z = 0, p = phi linear, load grad(phi)), whose rows
// vanish because each of their terms does or because the load is balanced by
// the multiplier.  The relative defects then compare round-off with round
// off; the data are accepted at round-off of the operator applied to them:
// the rates vanish and the multiplier is phi.
TEST(OverlappingFieldInitializationRest, StartsFromRest)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4, ElementType::Tetra4, ElementType::Hex8}) {
        for (const auto load : {Load::Zero, Load::Gradient}) {
            // The hydrostatic balance is exact on affine cells (on the moved
            // multilinear cells the quadrature of the balance is not).
            const bool affine = type == ElementType::Triangle3 || type == ElementType::Tetra4;
            if (load == Load::Gradient && !affine) {
                continue;
            }
            SCOPED_TRACE(std::string(elementName(type)) + (load == Load::Zero ? " zero data" : " hydrostatic rest"));
            auto m = buildModel(type, {.load = load});
            auto factory = ts_test::createTestFactory();
            if (!factory) {
                GTEST_SKIP() << "Eigen backend not available";
            }
            auto linear = factory->createLinearSolver(directSolve());
            Vec given(m.n, 0.0);
            Vec phi(m.n, 0.0);
            if (load == Load::Gradient) {
                const auto& map = m.sys->fieldDofHandler(m.p).getDofMap();
                const auto offset = static_cast<std::size_t>(m.sys->fieldDofOffset(m.p));
                for (GlobalIndex cell = 0; cell < m.mesh->numCells(); ++cell) {
                    const auto& vertices = m.mesh->cells().at(static_cast<std::size_t>(cell));
                    const auto dofs = map.getCellDofs(cell);
                    for (std::size_t i = 0; i < vertices.size(); ++i) {
                        phi[static_cast<std::size_t>(dofs[i]) + offset] =
                            restPotential(m.mesh->getNodeCoordinates(vertices[i]));
                    }
                }
                given = phi;
            }
            auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
            for (int k = 1; k <= history.historyDepth(); ++k) {
                setVector(history.uPrevK(k), given);
            }
            history.resetCurrentToPrevious();
            history.setPrevDt(0.01);
            ts::OverlapInitializationReport report{};
            ASSERT_NO_THROW(report = ts::initializeOverlappingFields(*m.sys, *factory, *linear, history, {.time = 0.0}));
            const auto y = copyOf(history.uSpan());
            const auto rate = copyOf(history.uDotSpan());
            double state_error = 0.0, rate_size = 0.0, phi_size = 0.0;
            for (std::size_t i = 0; i < m.n; ++i) {
                state_error = std::max(state_error, std::abs(y[i] - phi[i]));
                rate_size = std::max(rate_size, std::abs(rate[i]));
                phi_size = std::max(phi_size, std::abs(phi[i]));
            }
            std::printf("rest %s %s: rate_defect=%.3g residual_roundoff=%.3g rate_roundoff=%.3g |y - phi|=%.3g "
                        "|rate|=%.3g\n",
                        elementName(type), load == Load::Zero ? "zero" : "hydrostatic", report.rate_defect,
                        report.residual_roundoff, report.rate_roundoff, state_error, rate_size);
            if (load == Load::Zero) {
                EXPECT_EQ(state_error, 0.0);
                EXPECT_EQ(rate_size, 0.0);
            } else {
                EXPECT_LE(state_error, 1e-12 * phi_size);
                // Round-off of the rate rows over the mass: |J| |phi| eps / |M| in size.
                EXPECT_LE(rate_size, 1e-10 * phi_size);
            }
        }
    }
}

TEST(OverlappingFieldInitializationController, RefusalReachesTheCallerOfARetryingLoop)
{
    const auto type = ElementType::Triangle3;
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const auto ref = buildReference(type);
    const auto base = baseData(ref, buildModel(type));
    auto m = buildModel(type);
    auto factory = ts_test::createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        setVector(history.uPrevK(k), base);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(1e-2);
    ts::TimeLoopOptions opts;
    opts.t0 = 0.0;
    opts.t_end = 2e-2;
    opts.dt = 1e-2;
    opts.max_steps = 10;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 3;
    opts.newton.abs_tolerance = 1e-9;
    opts.newton.rel_tolerance = 1e-10;
    opts.scheme = ts::SchemeKind::GeneralizedAlpha;
    opts.generalized_alpha_rho_inf = kRhoInf;
    opts.step_controller = std::make_shared<ts::SimpleStepController>(ts::SimpleStepControllerOptions{});
    int accepted = 0;
    int rejected = 0;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_step_accepted = [&](ts::TimeHistory&) { ++accepted; };
    callbacks.on_step_rejected = [&](const ts::TimeHistory&, ts::StepRejectReason, const ts::NewtonReport&) {
        ++rejected;
    };
    std::string message;
    bool ok = false;
    try {
        const auto report = ts::TimeLoop(opts).run(transient, *factory, *linear, history, callbacks);
        ok = report.success;
        message = report.message;
    } catch (const std::exception& e) {
        message = e.what();
    }
    const auto pos = message.find("TimeLoop:");
    std::printf("[P2-D-7] GA + SimpleStepController, declared overlap, no service: ok %d accepted %d rejected %d: %s\n",
                ok, accepted, rejected, message.substr(pos == std::string::npos ? 0 : pos).c_str());
    EXPECT_FALSE(ok);
    EXPECT_EQ(accepted, 0);
    EXPECT_EQ(rejected, 0);
    EXPECT_NE(message.find("'z' overlaps field 'u'"), std::string::npos) << message;
    EXPECT_NE(message.find("initializeOverlappingFields"), std::string::npos) << message;
}

// ---------------------------------------------------------------------------
// P2-D-8: individually compatible rates on a nonlinear model.
//
// The structure the planned application installs: the resolved field u
// advects (skew form in its rows, T_u v = rho [(u . grad) v + div(u) v / 2]),
// the copy carries -(z, T_u v) in the rows of u and (T_u u, w) in its own,
// a damping beta(|u|) = sqrt(b0^2 + (ca |u|)^2), and rate rows rho (dt(u) +
// dt(z)) in both rows.  The reference uses residual assemblies of the model
// without the declaration only: the mass and the constraint by unit columns,
// the split by dense Newton with central finite-difference Jacobians, the
// total rate and the multiplier from a KKT solve, and the rates of the two
// fields from the differentiated split, (S_u - S_z E) u' = -S_z G.
// ---------------------------------------------------------------------------

constexpr double kDensity = 1.3;
constexpr double kDamping0 = 40.0;
constexpr double kDampingSpeed = 25.0;
/// The amplitude of the far start (NonlinearSplitConvergesFromFarData).
constexpr double kFarStartAmplitude = 20.0;
constexpr double kFarStartKappa = 0.01;
constexpr double kFarStartDamping0 = 1.0;
constexpr double kFarStartSpeed = 5.0;

/// The coefficients of the nonlinear model (defaults: the P2-D-8 model).
struct NonlinearCoefficients {
    double kappa{kKappa};
    double damping0{kDamping0};
    double damping_speed{kDampingSpeed};
};

Model buildNonlinearModel(ElementType type, bool declare, const NonlinearCoefficients& coefficients = {})
{
    Model m;
    m.mesh = makeGrid(type, gridOf(type));
    m.sys = std::make_unique<systems::FESystem>(m.mesh);
    systems::FieldBinding fields(*m.sys, "nonlinear overlap initialization test");
    const int dim = dimensionOf(type);
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, type, 1, dim));
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, type, 1, dim));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, type, 1, 1));
    m.u = U.id;
    m.z = Z.id;
    m.p = P.id;
    m.sys->addOperator("op");
    using forms::FormExpr;
    const auto c = [](double v) { return FormExpr::constant(v); };
    const auto rho = c(kDensity);
    const auto kappa = c(coefficients.kappa);
    const auto f = load(dim);
    const auto a = U.state;
    const auto T = [&](const FormExpr& v) { return rho * (forms::advect(a, v) + c(0.5) * forms::div(a) * v); };
    const auto beta = forms::sqrt(c(coefficients.damping0 * coefficients.damping0) +
                                  c(coefficients.damping_speed * coefficients.damping_speed) * forms::inner(a, a));
    const auto rates = (rho * forms::inner(forms::dt(U.state), U.test)).dx() +
                       (rho * forms::inner(forms::dt(Z.state), U.test)).dx() +
                       (rho * forms::inner(forms::dt(U.state), Z.test)).dx() +
                       (rho * forms::inner(forms::dt(Z.state), Z.test)).dx();
    const auto u_rows =
        (c(0.5) * rho *
         (forms::inner(forms::advect(a, U.state), U.test) - forms::inner(forms::advect(a, U.test), U.state)))
            .dx() +
        (kappa * forms::inner(forms::grad(U.state), forms::grad(U.test))).dx() - (P.state * forms::div(U.test)).dx() -
        forms::inner(Z.state, T(U.test)).dx() - forms::inner(f, U.test).dx();
    const auto z_rows = forms::inner(T(U.state), Z.test).dx() + forms::inner(forms::grad(P.state), Z.test).dx() +
                        (beta * forms::inner(Z.state, Z.test)).dx() - forms::inner(f, Z.test).dx();
    const auto p_rows = (P.test * forms::div(U.state)).dx() - forms::inner(forms::grad(P.test), Z.state).dx();
    (void)systems::installFormulation(*m.sys, "op", {m.u, m.z, m.p}, rates + u_rows + z_rows + p_rows,
                                      compiledInstall());
    m.sys->addSystemConstraint(std::make_unique<HeldDofs>(m.mesh, m.u, m.p));
    m.sys->attachment<svmp::FE::systems::EndpointAlgebraicFields>().algebraic_fields.insert(m.p);
    if (declare) {
        ts::declareOverlappingFields(*m.sys, "op", m.u, m.z, compiledInstall());
    }
    systems::SetupInputs inputs;
    inputs.topology_override = m.mesh->topology();
    m.sys->setup({}, inputs);
    m.n = static_cast<std::size_t>(m.sys->dofHandler().getNumDofs());
    return m;
}

/// The residual of "op" at the state @p y with the rate @p rate (unit
/// stencil: previous = y - rate), its terms weighted as given.
Vec residualAt(const Model& m, const Vec& y, const Vec& rate, double rate_weight = 1.0, double spatial_weight = 1.0)
{
    const Vec previous = axpby(1.0, y, -1.0, rate);
    systems::SystemStateView state;
    state.time = 0.0;
    state.dt = 1.0;
    state.u = std::span<const Real>(y.data(), y.size());
    state.u_prev = std::span<const Real>(previous.data(), previous.size());
    const systems::BackwardDifferenceIntegrator bdf1;
    auto context = bdf1.buildContext(1, state);
    context.time_derivative_term_weight = rate_weight;
    context.non_time_derivative_term_weight = spatial_weight;
    state.time_integration = &context;
    systems::AssemblyRequest req;
    req.op = "op";
    req.want_vector = true;
    assembly::DenseVectorView R(static_cast<GlobalIndex>(m.n));
    R.zero();
    const auto result = m.sys->assemble(req, state, nullptr, &R);
    EXPECT_TRUE(result.success) << result.error_message;
    Vec r(m.n);
    for (std::size_t i = 0; i < m.n; ++i) {
        r[i] = static_cast<double>(R.getVectorEntry(static_cast<GlobalIndex>(i)));
    }
    return r;
}

struct FiniteDifferenceReference {
    Vec y{};       ///< state with the multiplier
    Vec G{};       ///< total rate on the copy's DOFs
    Vec rate_u{};  ///< u' (the differentiated split)
    Vec rate_z{};  ///< G - E u'
    int split_iterations{0};
};

FiniteDifferenceReference finiteDifferenceReference(const Model& plain, const DofSets& d, const Vec& given)
{
    const std::size_t n = plain.n;
    const Vec zero(n, 0.0);
    FiniteDifferenceReference out;
    std::vector<std::size_t> differential = d.u_free;
    differential.insert(differential.end(), d.z.begin(), d.z.end());
    Dense M(n, n);
    for (const auto j : differential) {
        Vec e(n, 0.0);
        e[j] = 1.0;
        const auto r = residualAt(plain, given, e, 1.0, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            M(i, j) = r[i];
        }
    }
    const auto Mzz = sub(M, d.z, d.z);
    const auto E = solve(Mzz, sub(M, d.z, d.u_free));
    // The constraint rows (linear in the state), by unit columns.
    const auto r0 = residualAt(plain, zero, zero, 0.0, 1.0);
    Dense Cz(d.p_free.size(), d.z.size());
    for (std::size_t j = 0; j < d.z.size(); ++j) {
        Vec e(n, 0.0);
        e[d.z[j]] = 1.0;
        const auto r = residualAt(plain, e, zero, 0.0, 1.0);
        for (std::size_t i = 0; i < d.p_free.size(); ++i) {
            Cz(i, j) = r[d.p_free[i]] - r0[d.p_free[i]];
        }
    }
    // 1. The total onto {C_z U = 0} in the M_zz norm.
    const auto U_given = axpby(1.0, sub(given, d.z), 1.0, mul(E, sub(given, d.u_free)));
    const auto [U, unused] = solveSaddle(Mzz, transpose(Cz), Cz, mul(Mzz, U_given), Vec(Cz.rows, 0.0));
    (void)unused;
    // 2. The split by dense Newton on R_u - E^T R_z with z = U - E u.
    const auto stateOf = [&](const Vec& u, const Vec& z, const Vec& with_multiplier) {
        Vec y = with_multiplier;
        for (const auto i : d.u_held) {
            y[i] = 0.0;
        }
        for (std::size_t i = 0; i < d.u_free.size(); ++i) {
            y[d.u_free[i]] = u[i];
        }
        for (std::size_t i = 0; i < d.z.size(); ++i) {
            y[d.z[i]] = z[i];
        }
        for (const auto i : d.p_held) {
            y[i] = 0.0;
        }
        return y;
    };
    const auto splitRows = [&](const Vec& u, const Vec& z) {
        const auto r = residualAt(plain, stateOf(u, z, given), zero, 0.0, 1.0);
        return axpby(1.0, sub(r, d.u_free), -1.0, mul(transpose(E), sub(r, d.z)));
    };
    const auto splitOfU = [&](const Vec& u) { return splitRows(u, axpby(1.0, U, -1.0, mul(E, u))); };
    const auto jacobianOfU = [&](const Vec& u) {
        Dense J(u.size(), u.size());
        for (std::size_t j = 0; j < u.size(); ++j) {
            const double h = 1e-6 * std::max(1.0, std::abs(u[j]));
            Vec up = u;
            Vec um = u;
            up[j] += h;
            um[j] -= h;
            const auto sp = splitOfU(up);
            const auto sm = splitOfU(um);
            for (std::size_t i = 0; i < u.size(); ++i) {
                J(i, j) = (sp[i] - sm[i]) / (2.0 * h);
            }
        }
        return J;
    };
    Vec u = sub(given, d.u_free);
    const double scale = std::max(1.0, norm(sub(residualAt(plain, given, zero, 0.0, 1.0), d.u_free)));
    for (int it = 0; it < 30; ++it) {
        const auto r = splitOfU(u);
        if (norm(r) <= 1e-15 * scale) {
            break;
        }
        u = axpby(1.0, u, -1.0, solve(jacobianOfU(u), r));
        ++out.split_iterations;
    }
    const auto z = axpby(1.0, U, -1.0, mul(E, u));
    // 3. Rate and multiplier: R_z(y, (0, G), p) = 0, C_z G = 0 (R_z affine in G and p).
    const auto y_no_multiplier = stateOf(u, z, Vec(n, 0.0));
    const auto F = sub(residualAt(plain, y_no_multiplier, zero, 0.0, 1.0), d.z);
    Dense Kzp(d.z.size(), d.p_free.size());
    for (std::size_t j = 0; j < d.p_free.size(); ++j) {
        Vec y = y_no_multiplier;
        y[d.p_free[j]] = 1.0;
        const auto r = sub(residualAt(plain, y, zero, 0.0, 1.0), d.z);
        for (std::size_t i = 0; i < d.z.size(); ++i) {
            Kzp(i, j) = r[i] - F[i];
        }
    }
    auto [G, p] = solveSaddle(Mzz, Kzp, Cz, axpby(-1.0, F, 0.0, F), Vec(Cz.rows, 0.0));
    out.G = G;
    out.y = y_no_multiplier;
    for (std::size_t i = 0; i < d.p_free.size(); ++i) {
        out.y[d.p_free[i]] = p[i];
    }
    // 4. (S_u - S_z E) u' = -S_z G at the solution, z' = G - E u'.
    const double h = 1e-6;
    const auto SzG = axpby(0.5 / h, splitRows(u, axpby(1.0, z, h, G)), -0.5 / h, splitRows(u, axpby(1.0, z, -h, G)));
    out.rate_u = solve(jacobianOfU(u), axpby(-1.0, SzG, 0.0, SzG));
    out.rate_z = axpby(1.0, G, -1.0, mul(E, out.rate_u));
    return out;
}

struct NewtonPath {
    bool ok{false};
    std::string message{};
    std::vector<Vec> endpoints{};
    std::vector<int> iterations{};
};

NewtonPath runNonlinearGA(ElementType type, const Vec& state, const Vec& rate, double dt, int steps)
{
    NewtonPath out;
    auto m = buildNonlinearModel(type, true);
    auto factory = ts_test::createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        setVector(history.uPrevK(k), state);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(dt);
    history.ensureSecondOrderState(*factory);
    setVector(history.uDot(), rate);
    ts::TimeLoopOptions opts;
    opts.t0 = 0.0;
    opts.t_end = dt * steps;
    opts.dt = dt;
    opts.max_steps = steps + 2;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 20;
    opts.newton.abs_tolerance = 1e-10;
    opts.newton.rel_tolerance = 1e-12;
    opts.scheme = ts::SchemeKind::GeneralizedAlpha;
    opts.generalized_alpha_rho_inf = kRhoInf;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_step_accepted = [&](ts::TimeHistory& h) { out.endpoints.push_back(copyOf(h.uSpan())); };
    callbacks.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& nr) {
        out.iterations.push_back(nr.iterations);
    };
    try {
        const auto report = ts::TimeLoop(opts).run(transient, *factory, *linear, history, callbacks);
        out.ok = report.success;
        out.message = report.message;
    } catch (const std::exception& e) {
        out.message = e.what();
    }
    return out;
}

class OverlappingFieldInitializationNonlinear : public ::testing::TestWithParam<ElementType> {};

TEST_P(OverlappingFieldInitializationNonlinear, RatesAreIndividuallyCompatible)
{
    const auto type = GetParam();
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const auto plain = buildNonlinearModel(type, false);
    const auto d = dofSets(plain);
    // Given data of the base kind, at twice the amplitude (a nonlinear split).
    Vec given(plain.n, 0.0);
    for (const auto& [key, dof] : d.u_node) {
        const auto xyz = plain.mesh->getNodeCoordinates(key.first);
        const double x = xyz[0];
        const double yy = xyz[1];
        const double zz = xyz[2];
        const double bump =
            x * (1.0 - x) * yy * (1.0 - yy) * (plain.mesh->dimension() == 3 ? 4.0 * zz * (1.0 - zz) : 1.0);
        given[dof] = 2.0 * ((key.second == 0) ? 16.0 * bump * (1.0 + x)
                            : (key.second == 1) ? 8.0 * bump * (2.0 - 3.0 * yy + x)
                                                : 12.0 * bump * (1.0 + yy - zz));
    }
    const auto zpattern = pattern(d.z.size(), 0.4);
    for (std::size_t i = 0; i < d.z.size(); ++i) {
        given[d.z[i]] = 0.05 * zpattern[i];
    }
    const auto ppattern = pattern(d.p_free.size(), 1.7);
    for (std::size_t i = 0; i < d.p_free.size(); ++i) {
        given[d.p_free[i]] = 0.3 * ppattern[i];
    }
    for (const auto i : d.u_held) {
        given[i] = 0.0;
    }
    const auto ref = finiteDifferenceReference(plain, d, given);

    // The service on the declared model.
    auto m = buildNonlinearModel(type, true);
    auto factory = ts_test::createTestFactory();
    auto linear = factory->createLinearSolver(directSolve());
    auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        setVector(history.uPrevK(k), given);
    }
    history.resetCurrentToPrevious();
    history.setPrevDt(0.01);
    ts::OverlapInitializationReport rep;
    ASSERT_NO_THROW(rep = ts::initializeOverlappingFields(*m.sys, *factory, *linear, history, {.time = 0.0}));
    const auto y = copyOf(history.uSpan());
    const auto rate = copyOf(history.uDotSpan());
    const double du = relativeDifference(sub(y, d.u_free), sub(ref.y, d.u_free));
    const double dz = relativeDifference(sub(y, d.z), sub(ref.y, d.z));
    const double dp = relativeDifference(sub(y, d.p_free), sub(ref.y, d.p_free));
    // The service's total rate E u' + z' and its rates of the two fields.
    Dense M(m.n, m.n);
    std::vector<std::size_t> differential = d.u_free;
    differential.insert(differential.end(), d.z.begin(), d.z.end());
    for (const auto j : differential) {
        Vec e(m.n, 0.0);
        e[j] = 1.0;
        const auto r = residualAt(plain, y, e, 1.0, 0.0);
        for (std::size_t i = 0; i < m.n; ++i) {
            M(i, j) = r[i];
        }
    }
    const auto E = solve(sub(M, d.z, d.z), sub(M, d.z, d.u_free));
    const auto total = axpby(1.0, sub(rate, d.z), 1.0, mul(E, sub(rate, d.u_free)));
    const double dG = relativeDifference(total, ref.G);
    const double du_rate = relativeDifference(sub(rate, d.u_free), ref.rate_u);
    const double dz_rate = relativeDifference(sub(rate, d.z), ref.rate_z);
    std::printf("[P2-D-8] %s nonlinear: its %d %d (reference split %d) | service vs reference: u %s z %s p %s G %s"
                " u' %s z' %s | |u'| / |z'| %s | rate split %s rate rows %s\n",
                elementName(type), rep.projection_iterations, rep.split_iterations, ref.split_iterations,
                fmt(du).c_str(), fmt(dz).c_str(), fmt(dp).c_str(), fmt(dG).c_str(), fmt(du_rate).c_str(),
                fmt(dz_rate).c_str(), fmt(norm(ref.rate_u) / norm(ref.rate_z)).c_str(),
                fmt(rep.rate_split_defect).c_str(), fmt(rep.rate_defect).c_str());
    EXPECT_LE(du, 1e-9);
    EXPECT_LE(dz, 1e-9);
    EXPECT_LE(dp, 1e-9);
    EXPECT_LE(dG, 1e-9);
    EXPECT_LE(du_rate, 1e-6);
    EXPECT_LE(dz_rate, 1e-6);
    EXPECT_LE(rep.rate_split_defect, 1e-12);

    // The Newton path of generalized alpha from the service's rates and from
    // the reference's individually compatible rates.
    Vec reference_rate(m.n, 0.0);
    for (std::size_t i = 0; i < d.u_free.size(); ++i) {
        reference_rate[d.u_free[i]] = ref.rate_u[i];
    }
    for (std::size_t i = 0; i < d.z.size(); ++i) {
        reference_rate[d.z[i]] = ref.rate_z[i];
    }
    for (const double dt : {1e-2, 1e-4}) {
        const auto a = runNonlinearGA(type, y, rate, dt, 3);
        const auto b = runNonlinearGA(type, y, reference_rate, dt, 3);
        ASSERT_TRUE(a.ok && b.ok) << a.message << b.message;
        ASSERT_EQ(a.endpoints.size(), 3u);
        ASSERT_EQ(b.endpoints.size(), 3u);
        double fields = 0.0;
        for (std::size_t s = 0; s < a.endpoints.size(); ++s) {
            fields = std::max(fields, relativeDifference(a.endpoints[s], b.endpoints[s]));
        }
        std::string its_a;
        std::string its_b;
        for (const int i : a.iterations) {
            its_a += std::to_string(i) + " ";
        }
        for (const int i : b.iterations) {
            its_b += std::to_string(i) + " ";
        }
        std::printf("[P2-D-8] %s nonlinear GA dt %s: Newton iterations service %s| reference %s| fields %s\n",
                    elementName(type), fmt(dt).c_str(), its_a.c_str(), its_b.c_str(), fmt(fields).c_str());
        EXPECT_EQ(a.iterations, b.iterations) << "dt " << dt;
        EXPECT_LE(fields, 1e-9) << "dt " << dt;
    }
}

// A far start of the nonlinear (self-advecting) split: the resolved field at
// a large amplitude, the copy and the multiplier at zero, weak diffusion and
// damping.  Undamped and with 10 iterations the split Newton stops at a
// relative residual of 7e-2; with the step halved until the residual
// decreases and 50 iterations it converges (21 and 25 iterations).
TEST(OverlappingFieldInitializationFarStart, NonlinearSplitConvergesFromFarData)
{
    if (!ts_test::createTestFactory()) {
        GTEST_SKIP() << "Eigen backend not available";
    }
    const double amplitude = kFarStartAmplitude;
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4}) {
        SCOPED_TRACE(elementName(type));
        // Weak diffusion and damping against the advection: a strongly nonlinear split.
        const NonlinearCoefficients far{
            .kappa = kFarStartKappa, .damping0 = kFarStartDamping0, .damping_speed = kFarStartSpeed};
        auto m = buildNonlinearModel(type, true, far);
        const auto d = dofSets(m);
        Vec given(m.n, 0.0);
        for (const auto& [key, dof] : d.u_node) {
            const auto xyz = m.mesh->getNodeCoordinates(key.first);
            const double bump = xyz[0] * (1.0 - xyz[0]) * xyz[1] * (1.0 - xyz[1]);
            given[dof] = amplitude * bump * (key.second == 0 ? 16.0 * (1.0 + xyz[0]) : 8.0 * (2.0 - 3.0 * xyz[1]));
        }
        for (const auto i : d.u_held) {
            given[i] = 0.0;
        }
        auto factory = ts_test::createTestFactory();
        auto linear = factory->createLinearSolver(directSolve());
        auto history = ts::TimeHistory::allocate(*factory, static_cast<GlobalIndex>(m.n), 2);
        for (int k = 1; k <= history.historyDepth(); ++k) {
            setVector(history.uPrevK(k), given);
        }
        history.resetCurrentToPrevious();
        history.setPrevDt(0.01);
        ts::OverlapInitializationReport report{};
        ASSERT_NO_THROW(report = ts::initializeOverlappingFields(*m.sys, *factory, *linear, history, {.time = 0.0}));
        std::printf("far start %s amplitude %.3g: split before %.3g, split iterations %d, split %.3g, rate %.3g\n",
                    elementName(type), amplitude, report.split_defect_before, report.split_iterations,
                    report.split_defect, report.rate_defect);
        EXPECT_LE(report.split_defect, 1e-10);
        EXPECT_LE(report.rate_defect, 1e-10);
    }
}

INSTANTIATE_TEST_SUITE_P(Elements, OverlappingFieldInitializationNonlinear,
                         ::testing::Values(ElementType::Triangle3, ElementType::Quad4, ElementType::Hex8),
                         [](const ::testing::TestParamInfo<ElementType>& param_info) {
                             return std::string(elementName(param_info.param));
                         });

// A closure whose covered rows carry the rate of u alone, (dt(u), v) without
// (dt(z), v), has a combined mass without the (v, -E v) kernel.  The service
// refuses it by name, before writing any data (the dynamic-subscale builder,
// Forms/DynamicSubscale.h, leaves the coarse rate (rho dt(u + z), v) to the
// formulation and relies on this refusal).
TEST(OverlappingFieldInitializationStructure, RateRowsNotActingOnTheSumAreRefused)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Quad4}) {
        SCOPED_TRACE(elementName(type));
        const auto m = buildModel(type);
        Vec given(m.n);
        for (std::size_t i = 0; i < m.n; ++i) given[i] = 0.1 * std::sin(1.0 + 0.7 * static_cast<double>(i));
        const auto refused = runService(type, given, {.covered_row_rate_on_u_only = true});
        std::printf("[structure] %s coarse rate on u alone: %s\n", elementName(type), refused.message.c_str());
        EXPECT_FALSE(refused.ok);
        EXPECT_NE(refused.message.find("has no (v, -E v) kernel"), std::string::npos) << refused.message;
        EXPECT_NE(refused.message.find("the rate rows do not act on the sum"), std::string::npos) << refused.message;
        // The same data on the rows that act on the sum are accepted.
        const auto accepted = runService(type, given);
        EXPECT_TRUE(accepted.ok) << accepted.message;
    }
}

} // namespace
