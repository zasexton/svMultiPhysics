/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_CellLocalFieldTimeIntegration.cpp
 * @brief A vector-valued cell-local (L2) field with a time derivative under
 *        every time integrator.
 *
 * Model problem (a per-cell ODE system): on a fitted mesh of several cells,
 * the vector L2 field z (order 1, one copy per dimension) and a scalar H1
 * field y solve
 *
 *   (dt(z), w) + (beta z, w) - (g(x, t), w) = 0,
 *   (dt(y), v) + (beta_y y, v) - (g_y(x, t), v) = 0,
 *
 * each rate term its own integral.  With the mass matrix M, the reaction
 * matrix K and the load b(t) of the same forms (assembled as steady
 * operators), the semi-discrete system is M x' + K x = b(t); the z block of M
 * and K is block diagonal over cells.  Each scheme's discrete solution is
 * computed here independently from its closed-form recurrence:
 *
 *   BDF (any order, variable steps):  (a_0 M + K) x^{n+1} = b(t_{n+1}) - M sum_{j>=1} a_j x^{n+1-j},
 *       a_j the derivative at t_{n+1} of the Lagrange basis on the accepted step nodes;
 *   CN start of BDF2 (theta = 1/2):  (M/dt + K/2) x^1 = (M/dt - K/2) x^0 + (b(t_1) + b(t_0))/2;
 *   generalized alpha, first order (Jansen, Whiting and Hulbert), with the carried rate g:
 *       g^0 = M^{-1} (b(t_0) - K x^0),
 *       (c M + K) x_s = b(t_n + alpha_f dt) + M (c x^n - c_0 g^n),  c = alpha_m / (gamma alpha_f dt),
 *       c_0 = 1 - alpha_m / gamma,  x^{n+1} = x_s / alpha_f + (1 - 1/alpha_f) x^n,
 *       g^{n+1} = (x^{n+1} - x^n) / (gamma dt) - (1 - gamma) / gamma g^n.
 *
 * The run must reproduce these to round-off (1e-13 relative).  A rejected
 * candidate (rejected after its endpoint and rate update) must leave no
 * trace: the retry equals a replay that restarts a fresh time loop from a copy
 * of the accepted history (1e-12).  The operator's sparsity couples the
 * field's DOFs only within their cell, and the installed cell kernels run
 * compiled.
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Forms/FormExpr.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/Vocabulary.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"
#include "TimeStepping/VSVO_BDF_Controller.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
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
// Meshes: every cell owned, no faces (the model has no face terms).
// ---------------------------------------------------------------------------

class CellListMeshAccess final : public assembly::IMeshAccess {
public:
    CellListMeshAccess(ElementType type, int dim, std::vector<std::array<Real, 3>> nodes,
                       std::vector<std::vector<GlobalIndex>> cells)
        : type_(type), dim_(dim), nodes_(std::move(nodes)), cells_(std::move(cells))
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

private:
    ElementType type_;
    int dim_;
    std::vector<std::array<Real, 3>> nodes_;
    std::vector<std::vector<GlobalIndex>> cells_;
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

/// Small fitted meshes with distorted interior nodes (distinct cell masses,
/// non-affine quadrilaterals and hexahedra).
std::shared_ptr<CellListMeshAccess> makeMesh(ElementType type)
{
    std::vector<std::array<Real, 3>> nodes;
    std::vector<std::vector<GlobalIndex>> cells;
    if (type == ElementType::Triangle3 || type == ElementType::Quad4) {
        const int nx = (type == ElementType::Quad4) ? 3 : 2;
        const int ny = 2;
        const auto id = [nx](int i, int j) { return static_cast<GlobalIndex>(j * (nx + 1) + i); };
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                Real x = 0.5 * i;
                Real y = 0.5 * j;
                if (i > 0 && i < nx && j > 0 && j < ny) {
                    x += 0.07 * (i % 2 == 0 ? -1.0 : 1.0);
                    y -= 0.05 + 0.02 * i;
                }
                nodes.push_back({x, y, 0.0});
            }
        }
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (type == ElementType::Quad4) {
                    cells.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)});
                } else if ((i + j) % 2 == 0) {
                    cells.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
                    cells.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
                } else {
                    cells.push_back({id(i, j), id(i + 1, j), id(i, j + 1)});
                    cells.push_back({id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)});
                }
            }
        }
        return std::make_shared<CellListMeshAccess>(type, 2, std::move(nodes), std::move(cells));
    }
    if (type == ElementType::Tetra4) {
        // The unit cube (one corner moved) in the six tetrahedra around its main diagonal.
        for (int k = 0; k <= 1; ++k) {
            for (int j = 0; j <= 1; ++j) {
                for (int i = 0; i <= 1; ++i) {
                    nodes.push_back({static_cast<Real>(i), static_cast<Real>(j), static_cast<Real>(k)});
                }
            }
        }
        nodes[7] = {1.1, 0.95, 1.05};
        const std::array<std::array<GlobalIndex, 2>, 6> paths{{{1, 3}, {1, 5}, {2, 3}, {2, 6}, {4, 5}, {4, 6}}};
        for (const auto& p : paths) {
            std::vector<GlobalIndex> c{0, p[0], p[1], 7};
            if (signedTetVolume(nodes[0], nodes[static_cast<std::size_t>(p[0])],
                                nodes[static_cast<std::size_t>(p[1])], nodes[7]) < 0.0) {
                std::swap(c[1], c[2]);
            }
            cells.push_back(c);
        }
        return std::make_shared<CellListMeshAccess>(type, 3, std::move(nodes), std::move(cells));
    }
    // Hexahedra: 2 x 2 x 1 cells, the middle column of nodes moved.
    const int nx = 2;
    const int ny = 2;
    const int nz = 1;
    const auto id = [](int i, int j, int k) { return static_cast<GlobalIndex>(k * 9 + j * 3 + i); };
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                Real x = 0.5 * i;
                Real y = 0.5 * j;
                const Real z = 0.6 * k;
                if (i == 1 && j == 1) {
                    x += 0.06;
                    y -= 0.04 + 0.03 * k;
                }
                nodes.push_back({x, y, z});
            }
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            cells.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1),
                             id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
        }
    }
    return std::make_shared<CellListMeshAccess>(type, 3, std::move(nodes), std::move(cells));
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

// ---------------------------------------------------------------------------
// The model system.
// ---------------------------------------------------------------------------

constexpr double kBeta = 2.5;
constexpr double kBetaY = 1.5;

struct ModelSystem {
    std::shared_ptr<CellListMeshAccess> mesh;
    std::unique_ptr<systems::FESystem> sys;
    FieldId z{svmp::FE::INVALID_FIELD_ID};
    FieldId y{svmp::FE::INVALID_FIELD_ID};
    int dim{0};
    GlobalIndex n{0};
};

/// The load g(x, t) of the cell-local field: a vector linear in x with
/// time factors (representable in the field's space), and that of y.
forms::FormExpr cellLocalLoad(int dim)
{
    const auto x = forms::x();
    const auto t = forms::t();
    const auto one = forms::FormExpr::constant(1.0);
    const auto c = [](double v) { return forms::FormExpr::constant(v); };
    const auto x0 = forms::component(x, 0);
    const auto x1 = forms::component(x, 1);
    const auto a = (one + t - t * t) * (one + c(2.0) * x0 - x1);
    const auto b = forms::exp(-t) * (x0 + c(3.0) * x1);
    if (dim == 2) {
        return forms::as_vector({a, b});
    }
    const auto x2 = forms::component(x, 2);
    return forms::as_vector({a + (one + t - t * t) * x2, b, (c(2.0) + t) * (one - x2 + x0)});
}

forms::FormExpr scalarLoad()
{
    const auto x = forms::x();
    const auto one = forms::FormExpr::constant(1.0);
    return (one + forms::t()) * (forms::FormExpr::constant(2.0) - forms::component(x, 0) + forms::component(x, 1));
}

enum class ModelOperator { Transient, Mass, Spatial };

/// @p which selects the residual: the transient model, its mass operator
/// (z, w) + (y, v), or its spatial part (beta z, w) - (g, w) + ...
ModelSystem buildModel(ElementType type, ModelOperator which)
{
    ModelSystem m;
    m.mesh = makeMesh(type);
    m.dim = m.mesh->dimension();
    m.sys = std::make_unique<systems::FESystem>(m.mesh);
    systems::FieldBinding fields(*m.sys, "cell-local field test");
    const auto z_space = spaces::Space(spaces::SpaceType::L2, type, 1, m.dim);
    const auto y_space = spaces::Space(spaces::SpaceType::H1, type, 1, 1);
    const auto Z = fields.unknown("z", z_space);
    const auto Y = fields.unknown("y", y_space);
    m.z = Z.id;
    m.y = Y.id;
    m.sys->addOperator("op");

    const auto beta = forms::FormExpr::constant(kBeta);
    const auto beta_y = forms::FormExpr::constant(kBetaY);
    const auto g = cellLocalLoad(m.dim);
    const auto gy = scalarLoad();
    forms::FormExpr residual;
    switch (which) {
        case ModelOperator::Transient:
            // Every rate term is its own integral (VOCABULARY.md, dt row).
            residual = forms::inner(forms::dt(Z.state), Z.test).dx() + (beta * forms::inner(Z.state, Z.test)).dx() -
                       forms::inner(g, Z.test).dx() + (forms::dt(Y.state) * Y.test).dx() +
                       (beta_y * Y.state * Y.test).dx() - (gy * Y.test).dx();
            break;
        case ModelOperator::Mass:
            residual = forms::inner(Z.state, Z.test).dx() + (Y.state * Y.test).dx();
            break;
        case ModelOperator::Spatial:
            residual = (beta * forms::inner(Z.state, Z.test)).dx() - forms::inner(g, Z.test).dx() +
                       (beta_y * Y.state * Y.test).dx() - (gy * Y.test).dx();
            break;
    }
    // The production install: compiled residual and symbolic tangent.
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    (void)systems::installFormulation(*m.sys, "op", {m.z, m.y}, residual, install);
    systems::SetupInputs inputs;
    inputs.topology_override = m.mesh->topology();
    m.sys->setup({}, inputs);
    m.n = m.sys->dofHandler().getNumDofs();
    return m;
}

/// The global DOFs of @p field on every cell.
std::vector<std::vector<GlobalIndex>> cellDofs(const ModelSystem& m, FieldId field)
{
    std::vector<std::vector<GlobalIndex>> out;
    const auto& map = m.sys->fieldDofHandler(field).getDofMap();
    const auto offset = m.sys->fieldDofOffset(field);
    for (GlobalIndex c = 0; c < m.mesh->numCells(); ++c) {
        std::vector<GlobalIndex> dofs;
        for (const auto d : map.getCellDofs(c)) {
            dofs.push_back(d + offset);
        }
        out.push_back(std::move(dofs));
    }
    return out;
}

/// The cell kernels of operator "op" that do not run compiled (residual and
/// tangent), empty when all do.
std::string interpretedCellTerms(const systems::FESystem& sys, int* compiled_kernels = nullptr)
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
    for (const auto& term : sys.operatorDefinition("op").cells) {
        const auto* fused = dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get());
        if (fused == nullptr) {
            check(term.kernel, true, true, "cell term");
            continue;
        }
        // The assembler runs the per-block kernels of a fused kernel unless
        // its own dispatch is opted into (SVMP_FE_ENABLE_MONOLITHIC_COMPILED_DISPATCH),
        // so every block must be compiled either way.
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
    if (compiled_kernels != nullptr) {
        *compiled_kernels = kernels;
    }
    return out;
}

// ---------------------------------------------------------------------------
// The reference: M, K and b(t) from steady operators, dense algebra.
// ---------------------------------------------------------------------------

Vec solveDense(Vec A, Vec b)
{
    const auto n = b.size();
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1; i < n; ++i) {
            if (std::abs(A[i * n + k]) > std::abs(A[p * n + k])) {
                p = i;
            }
        }
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[k * n + j], A[p * n + j]);
            }
            std::swap(b[k], b[p]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const double f = A[i * n + k] / A[k * n + k];
            if (f == 0.0) {
                continue;
            }
            for (std::size_t j = k; j < n; ++j) {
                A[i * n + j] -= f * A[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    Vec x(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double s = b[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            s -= A[i * n + j] * x[j];
        }
        x[i] = s / A[i * n + i];
    }
    return x;
}

Vec matVec(const Vec& A, const Vec& x)
{
    const auto n = x.size();
    Vec y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            s += A[i * n + j] * x[j];
        }
        y[i] = s;
    }
    return y;
}

Vec axpby(double a, const Vec& x, double b, const Vec& y)
{
    Vec out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = a * x[i] + b * y[i];
    }
    return out;
}

double relativeDifference(const Vec& a, const Vec& b)
{
    double d2 = 0.0;
    double r2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d2 += (a[i] - b[i]) * (a[i] - b[i]);
        r2 += b[i] * b[i];
    }
    return std::sqrt(d2) / std::max(std::sqrt(r2), 1e-300);
}

struct Reference {
    std::size_t n{0};
    Vec M;
    Vec K;
    ModelSystem spatial;

    /// b(t): minus the spatial residual at the zero state.
    [[nodiscard]] Vec load(double t) const
    {
        Vec zero(n, 0.0);
        systems::SystemStateView state;
        state.time = t;
        state.dt = 1.0;
        state.u = std::span<const Real>(zero.data(), zero.size());
        systems::AssemblyRequest req;
        req.op = "op";
        req.want_vector = true;
        assembly::DenseVectorView R(static_cast<GlobalIndex>(n));
        R.zero();
        const auto result = spatial.sys->assemble(req, state, nullptr, &R);
        EXPECT_TRUE(result.success) << result.error_message;
        Vec b(n);
        for (std::size_t i = 0; i < n; ++i) {
            b[i] = -static_cast<double>(R.getVectorEntry(static_cast<GlobalIndex>(i)));
        }
        return b;
    }
};

Vec assembleJacobian(const ModelSystem& m)
{
    const auto n = static_cast<std::size_t>(m.n);
    Vec zero(n, 0.0);
    systems::SystemStateView state;
    state.time = 0.0;
    state.dt = 1.0;
    state.u = std::span<const Real>(zero.data(), zero.size());
    systems::AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    assembly::DenseMatrixView J(static_cast<GlobalIndex>(n));
    J.zero();
    const auto result = m.sys->assemble(req, state, &J, nullptr);
    EXPECT_TRUE(result.success) << result.error_message;
    Vec A(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            A[i * n + j] = J.getMatrixEntry(static_cast<GlobalIndex>(i), static_cast<GlobalIndex>(j));
        }
    }
    return A;
}

Reference buildReference(ElementType type)
{
    Reference ref;
    auto mass = buildModel(type, ModelOperator::Mass);
    ref.spatial = buildModel(type, ModelOperator::Spatial);
    ref.n = static_cast<std::size_t>(mass.n);
    ref.M = assembleJacobian(mass);
    ref.K = assembleJacobian(ref.spatial);
    return ref;
}

/// The derivative at nodes[0] of the Lagrange basis on @p nodes.
Vec lagrangeDerivativeWeights(const Vec& nodes)
{
    const auto p = nodes.size();
    Vec a(p, 0.0);
    for (std::size_t k = 1; k < p; ++k) {
        a[0] += 1.0 / (nodes[0] - nodes[k]);
    }
    for (std::size_t j = 1; j < p; ++j) {
        double num = 1.0;
        double den = 1.0;
        for (std::size_t k = 0; k < p; ++k) {
            if (k != j) {
                den *= nodes[j] - nodes[k];
                if (k != 0) {
                    num *= nodes[0] - nodes[k];
                }
            }
        }
        a[j] = num / den;
    }
    return a;
}

/// x^{n+1} from (a_0 M + K) x^{n+1} = b(t) - M sum_j a_j x^{n+1-j} on the
/// step nodes {0, -dt_{n+1}, -(dt_{n+1} + dt_n), ...}.
Vec bdfStep(const Reference& ref, const std::vector<const Vec*>& previous, const Vec& steps, double t)
{
    Vec nodes{0.0};
    double acc = 0.0;
    for (std::size_t j = 0; j < previous.size(); ++j) {
        acc += steps[j];
        nodes.push_back(-acc);
    }
    const auto a = lagrangeDerivativeWeights(nodes);
    Vec history(ref.n, 0.0);
    for (std::size_t j = 0; j < previous.size(); ++j) {
        history = axpby(1.0, history, a[j + 1], *previous[j]);
    }
    const auto rhs = axpby(1.0, ref.load(t), -1.0, matVec(ref.M, history));
    return solveDense(axpby(a[0], ref.M, 1.0, ref.K), rhs);
}

// ---------------------------------------------------------------------------
// Runs.
// ---------------------------------------------------------------------------

enum class Scheme { BDF1, BDF2, GeneralizedAlpha, VSVO };

const char* schemeName(Scheme s)
{
    switch (s) {
        case Scheme::BDF1: return "BDF1";
        case Scheme::BDF2: return "BDF2+CN";
        case Scheme::GeneralizedAlpha: return "GA(0.5)";
        case Scheme::VSVO: return "VSVO-BDF";
    }
    return "?";
}

constexpr double kRhoInf = 0.5;
constexpr double kDt = 1.0 / 16.0;
constexpr double kTEnd = 0.75;

/// Accepts every converged attempt and keeps its step; retries a rejected
/// attempt with @p retry_factor times its step.
class RetryController final : public ts::StepController {
public:
    explicit RetryController(double retry_factor) : retry_factor_(retry_factor) {}
    [[nodiscard]] int maxRetries() const noexcept override { return 2; }
    [[nodiscard]] ts::StepDecision onAccepted(const ts::StepAttemptInfo& info) override
    {
        return ts::StepDecision{.accept = true, .retry = false, .next_dt = info.dt};
    }
    [[nodiscard]] ts::StepDecision onRejected(const ts::StepAttemptInfo& info, ts::StepRejectReason) override
    {
        return ts::StepDecision{.accept = false, .retry = true, .next_dt = retry_factor_ * info.dt};
    }

private:
    double retry_factor_;
};

/// The VSVO-BDF controller, recording the order of each accepted attempt; a
/// rejection forced by the test retries the same step and order without
/// touching the controller's state.
class RecordingVsvoController final : public ts::VSVO_BDF_Controller {
public:
    using ts::VSVO_BDF_Controller::VSVO_BDF_Controller;
    [[nodiscard]] ts::StepDecision onAccepted(const ts::StepAttemptInfo& info) override
    {
        auto decision = ts::VSVO_BDF_Controller::onAccepted(info);
        if (decision.accept) {
            last_accepted_order = info.scheme_order;
        }
        return decision;
    }
    [[nodiscard]] ts::StepDecision onRejected(const ts::StepAttemptInfo& info, ts::StepRejectReason reason) override
    {
        if (forced_rejection_pending) {
            forced_rejection_pending = false;
            return ts::StepDecision{
                .accept = false, .retry = true, .next_dt = info.dt, .next_order = info.scheme_order};
        }
        return ts::VSVO_BDF_Controller::onRejected(info, reason);
    }
    int last_accepted_order{0};
    bool forced_rejection_pending{false};
};

ts::VSVO_BDF_ControllerOptions vsvoOptions()
{
    ts::VSVO_BDF_ControllerOptions o;
    o.abs_tol = 1e-7;
    o.rel_tol = 1e-6;
    o.min_order = 1;
    o.max_order = 3;
    o.initial_order = 1;
    o.max_retries = 10;
    return o;
}

/// The accepted history of a run, restorable into a fresh TimeHistory.
struct HistoryCheckpoint {
    std::vector<Vec> stored{};
    Vec u{};
    std::optional<Vec> u_dot{};
    std::optional<Vec> u_ddot{};
    double time{0.0};
    double dt{0.0};
    double dt_prev{0.0};
    Vec dt_history{};
    int step_index{0};
};

Vec copyOf(std::span<const Real> s)
{
    return Vec(s.begin(), s.end());
}

HistoryCheckpoint capture(const ts::TimeHistory& h)
{
    HistoryCheckpoint c;
    for (int k = 1; k <= h.historyDepth(); ++k) {
        c.stored.push_back(copyOf(h.uPrevKSpan(k)));
    }
    c.u = copyOf(h.uSpan());
    if (h.hasUDotState()) {
        c.u_dot = copyOf(h.uDotSpan());
    }
    if (h.hasUDDotState()) {
        c.u_ddot = copyOf(h.uDDotSpan());
    }
    c.time = h.time();
    c.dt = h.dt();
    c.dt_prev = h.dtPrev();
    c.dt_history.assign(h.dtHistory().begin(), h.dtHistory().end());
    c.step_index = h.stepIndex();
    return c;
}

void setVector(svmp::FE::backends::GenericVector& v, const Vec& values)
{
    ts_test::setVectorByDof(v, std::vector<Real>(values.begin(), values.end()));
}

ts::TimeHistory restore(const HistoryCheckpoint& c, const svmp::FE::backends::BackendFactory& factory)
{
    auto h = ts::TimeHistory::allocate(factory, static_cast<GlobalIndex>(c.u.size()),
                                       static_cast<int>(c.stored.size()));
    for (std::size_t k = 0; k < c.stored.size(); ++k) {
        setVector(h.uPrevK(static_cast<int>(k + 1u)), c.stored[k]);
    }
    setVector(h.u(), c.u);
    if (c.u_dot || c.u_ddot) {
        h.ensureSecondOrderState(factory);
        if (c.u_dot) {
            setVector(h.uDot(), *c.u_dot);
        }
        if (c.u_ddot) {
            setVector(h.uDDot(), *c.u_ddot);
        }
    }
    h.setTime(c.time);
    h.setDt(c.dt);
    h.setPrevDt(c.dt_prev);
    h.setDtHistory(c.dt_history);
    h.setStepIndex(c.step_index);
    return h;
}

struct RunControl {
    /// Reject the first attempt of the step taken from this many accepted
    /// steps, after its endpoint and rate update.
    std::optional<int> reject_step{};
    double retry_factor{1.0};
    /// Capture the accepted history once this many steps are accepted.
    std::optional<int> checkpoint_at{};
    /// Restart from this checkpoint instead of the initial data.
    const HistoryCheckpoint* start_from{nullptr};
    double dt{kDt};
    bool observe_stages{false};
};

struct RunRecord {
    bool success{false};
    std::string message{};
    Vec initial{};
    Vec times{};
    Vec steps{};
    std::vector<int> orders{};
    std::vector<Vec> states{};
    std::vector<Vec> rates{};
    Vec stage_times{};
    std::vector<Vec> stage_states{};
    int rejections{0};
    int forced_rejections{0};
    /// |candidate - accepted state before the step| / |accepted state| at the forced rejection.
    double rejected_change{0.0};
    double rejected_rate_change{0.0};
    std::optional<HistoryCheckpoint> checkpoint{};
    std::string interpreted{};
    int cell_kernels{0};
};

Vec initialData(std::size_t n)
{
    Vec x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = 0.3 + 0.2 * std::sin(1.7 * static_cast<double>(i) + 0.3);
    }
    return x;
}

RunRecord runModel(ElementType type, Scheme scheme, const RunControl& control = {})
{
    RunRecord rec;
    auto m = buildModel(type, ModelOperator::Transient);
    const auto n = static_cast<std::size_t>(m.n);
    auto factory = ts_test::createTestFactory();
    if (!factory) {
        rec.message = "Eigen backend not available";
        return rec;
    }
    auto linear = factory->createLinearSolver(ts_test::directSolve());
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());

    const int depth = (scheme == Scheme::VSVO) ? 5 : 2;
    ts::TimeHistory history;
    if (control.start_from != nullptr) {
        history = restore(*control.start_from, *factory);
        rec.initial = control.start_from->u;
    } else {
        history = ts::TimeHistory::allocate(*factory, m.n, depth);
        rec.initial = initialData(n);
        for (int k = 1; k <= history.historyDepth(); ++k) {
            setVector(history.uPrevK(k), rec.initial);
        }
        history.resetCurrentToPrevious();
        history.setPrevDt(control.dt);
    }

    ts::TimeLoopOptions opts;
    opts.t0 = (control.start_from != nullptr) ? control.start_from->time : 0.0;
    opts.t_end = kTEnd;
    opts.dt = control.dt;
    opts.max_steps = 10000;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 4;
    opts.newton.min_iterations = 1;
    opts.newton.abs_tolerance = 1e-12;
    opts.newton.rel_tolerance = 0.0;
    std::shared_ptr<RecordingVsvoController> vsvo;
    switch (scheme) {
        case Scheme::BDF1: opts.scheme = ts::SchemeKind::BackwardEuler; break;
        case Scheme::BDF2: opts.scheme = ts::SchemeKind::BDF2; break;
        case Scheme::GeneralizedAlpha:
            opts.scheme = ts::SchemeKind::GeneralizedAlpha;
            opts.generalized_alpha_rho_inf = kRhoInf;
            break;
        case Scheme::VSVO:
            opts.scheme = ts::SchemeKind::VSVO_BDF;
            opts.t_end = 2.0;
            vsvo = std::make_shared<RecordingVsvoController>(vsvoOptions());
            opts.step_controller = vsvo;
            break;
    }
    if (scheme != Scheme::VSVO && (control.reject_step || control.start_from != nullptr)) {
        opts.step_controller = std::make_shared<RetryController>(control.retry_factor);
    }

    ts::TimeLoopCallbacks callbacks;
    bool forced = false;
    callbacks.on_step_accepted = [&](ts::TimeHistory& h) {
        rec.times.push_back(h.time());
        rec.steps.push_back(h.dtPrev());
        rec.states.push_back(copyOf(h.uSpan()));
        rec.rates.push_back(h.hasUDotState() ? copyOf(h.uDotSpan()) : Vec{});
        rec.orders.push_back(vsvo ? vsvo->last_accepted_order : 0);
        if (control.checkpoint_at && h.stepIndex() == *control.checkpoint_at) {
            rec.checkpoint = capture(h);
        }
    };
    callbacks.on_step_rejected = [&](const ts::TimeHistory&, ts::StepRejectReason, const ts::NewtonReport&) {
        ++rec.rejections;
    };
    if (control.reject_step) {
        callbacks.on_step_candidate_ready =
            [&](ts::TimeHistory& h, const ts::NewtonReport&) -> std::optional<ts::StepRejectReason> {
            if (forced || h.stepIndex() != *control.reject_step) {
                return std::nullopt;
            }
            forced = true;
            ++rec.forced_rejections;
            const auto candidate = copyOf(h.uSpan());
            const auto accepted = copyOf(h.uPrevSpan());
            rec.rejected_change = relativeDifference(candidate, accepted);
            if (h.hasUDotState() && !rec.rates.empty() && !rec.rates.back().empty()) {
                rec.rejected_rate_change = relativeDifference(copyOf(h.uDotSpan()), rec.rates.back());
            }
            if (vsvo) {
                vsvo->forced_rejection_pending = true;
            }
            return ts::StepRejectReason::ErrorTooLarge;
        };
    }
    if (control.observe_stages) {
        callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& stage) {
            rec.stage_times.push_back(stage.time_level.state_time);
            rec.stage_states.push_back(copyOf(stage.state_vector->localSpan()));
        };
    }
    if (control.checkpoint_at && *control.checkpoint_at == 0) {
        rec.checkpoint = capture(history);
    }

    ts::TimeLoop loop(opts);
    try {
        const auto report = loop.run(transient, *factory, *linear, history, callbacks);
        rec.success = report.success;
        rec.message = report.message;
    } catch (const std::exception& e) {
        rec.success = false;
        rec.message = e.what();
    }
    rec.interpreted = interpretedCellTerms(*m.sys, &rec.cell_kernels);
    return rec;
}

/// The scheme's exact discrete solution on the steps @p run accepted.
struct ExactRun {
    std::vector<Vec> states{};
    std::vector<Vec> rates{};
    std::vector<Vec> stage_states{};
};

ExactRun exactSolution(const Reference& ref, Scheme scheme, const RunRecord& run)
{
    ExactRun out;
    Vec x = run.initial;
    std::vector<Vec> past{x};  // x^n, x^{n-1}, ...
    Vec past_steps{};          // dt_n, dt_{n-1}, ...
    Vec g;
    double t = 0.0;
    const auto params = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(kRhoInf);
    // Jansen, Whiting and Hulbert (2000), written out here.
    const double alpha_m = (3.0 - kRhoInf) / (2.0 * (1.0 + kRhoInf));
    const double alpha_f = 1.0 / (1.0 + kRhoInf);
    const double gamma = 0.5 + alpha_m - alpha_f;
    EXPECT_DOUBLE_EQ(params.alpha_m, alpha_m);
    EXPECT_DOUBLE_EQ(params.alpha_f, alpha_f);
    EXPECT_DOUBLE_EQ(params.gamma, gamma);
    if (scheme == Scheme::GeneralizedAlpha) {
        g = solveDense(ref.M, axpby(1.0, ref.load(t), -1.0, matVec(ref.K, x)));
    }
    for (std::size_t s = 0; s < run.steps.size(); ++s) {
        const double dt = run.steps[s];
        const double t1 = run.times[s];
        Vec next;
        switch (scheme) {
            case Scheme::BDF1: next = bdfStep(ref, {&past[0]}, {dt}, t1); break;
            case Scheme::BDF2:
                if (s == 0) {
                    // The code's Crank-Nicolson start: rate terms at weight 1,
                    // the rate-free residual averaged at both endpoints.
                    const auto rhs = axpby(1.0, matVec(axpby(1.0 / dt, ref.M, -0.5, ref.K), x), 0.5,
                                           axpby(1.0, ref.load(t1), 1.0, ref.load(t)));
                    next = solveDense(axpby(1.0 / dt, ref.M, 0.5, ref.K), rhs);
                } else {
                    next = bdfStep(ref, {&past[0], &past[1]}, {dt, past_steps[0]}, t1);
                }
                break;
            case Scheme::VSVO: {
                const auto order = static_cast<std::size_t>(run.orders[s]);
                EXPECT_GE(order, 1u);
                EXPECT_LE(order, past.size());
                std::vector<const Vec*> prev;
                Vec steps{dt};
                for (std::size_t j = 0; j < order; ++j) {
                    prev.push_back(&past[j]);
                    if (j + 1 < order) {
                        steps.push_back(past_steps[j]);
                    }
                }
                next = bdfStep(ref, prev, steps, t1);
                break;
            }
            case Scheme::GeneralizedAlpha: {
                const double c = alpha_m / (gamma * alpha_f * dt);
                const double c0 = 1.0 - alpha_m / gamma;
                const auto rhs = axpby(1.0, ref.load(t + alpha_f * dt), 1.0,
                                       matVec(ref.M, axpby(c, x, -c0, g)));
                const auto stage = solveDense(axpby(c, ref.M, 1.0, ref.K), rhs);
                out.stage_states.push_back(stage);
                next = axpby(1.0 / alpha_f, stage, 1.0 - 1.0 / alpha_f, x);
                g = axpby(1.0 / (gamma * dt), axpby(1.0, next, -1.0, x), -(1.0 - gamma) / gamma, g);
                out.rates.push_back(g);
                break;
            }
        }
        out.states.push_back(next);
        past.insert(past.begin(), next);
        past_steps.insert(past_steps.begin(), dt);
        x = next;
        t = t1;
    }
    return out;
}

struct Comparison {
    double states{0.0};
    double rates{0.0};
    double stages{0.0};
};

Comparison compare(const RunRecord& run, const ExactRun& exact)
{
    Comparison c;
    for (std::size_t s = 0; s < run.states.size() && s < exact.states.size(); ++s) {
        c.states = std::max(c.states, relativeDifference(run.states[s], exact.states[s]));
    }
    for (std::size_t s = 0; s < run.rates.size() && s < exact.rates.size(); ++s) {
        c.rates = std::max(c.rates, relativeDifference(run.rates[s], exact.rates[s]));
    }
    for (std::size_t s = 0; s < run.stage_states.size() && s < exact.stage_states.size(); ++s) {
        c.stages = std::max(c.stages, relativeDifference(run.stage_states[s], exact.stage_states[s]));
    }
    return c;
}

const std::array<ElementType, 4> kElements{ElementType::Triangle3, ElementType::Quad4, ElementType::Tetra4,
                                           ElementType::Hex8};

void printLine(const std::string& line)
{
    std::cout << "[cell-local] " << line << std::endl;
}

std::string sci(double a)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3e", a);
    return buf;
}

std::string fixed2(double a)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f", a);
    return buf;
}

} // namespace

// The field's DOFs couple only within their own cell: every column of a z row
// is a z DOF of the same cell, each cell block is full, and no DOF is shared.
TEST(CellLocalFieldTimeIntegration, SparsityIsCellBlockDiagonal)
{
    for (const auto type : kElements) {
        SCOPED_TRACE(elementName(type));
        auto m = buildModel(type, ModelOperator::Transient);
        const auto z_cells = cellDofs(m, m.z);
        const auto y_cells = cellDofs(m, m.y);
        std::map<GlobalIndex, GlobalIndex> z_owner;
        for (std::size_t c = 0; c < z_cells.size(); ++c) {
            EXPECT_EQ(z_cells[c].size(), static_cast<std::size_t>(m.dim) * m.mesh->topology().cell2vertex_data.size() /
                                             z_cells.size());
            for (const auto d : z_cells[c]) {
                const bool inserted = z_owner.emplace(d, static_cast<GlobalIndex>(c)).second;
                EXPECT_TRUE(inserted) << "z DOF " << d << " belongs to two cells";
            }
        }
        const auto& pattern = m.sys->sparsity("op");
        std::size_t inter_cell = 0;
        std::size_t z_to_y = 0;
        std::size_t z_nnz = 0;
        for (std::size_t c = 0; c < z_cells.size(); ++c) {
            const std::set<GlobalIndex> own_z(z_cells[c].begin(), z_cells[c].end());
            const std::set<GlobalIndex> own_y(y_cells[c].begin(), y_cells[c].end());
            for (const auto row : z_cells[c]) {
                std::size_t z_columns = 0;
                for (const auto col : pattern.getRowIndices(row)) {
                    if (own_z.count(col) != 0u) {
                        ++z_columns;
                    } else if (own_y.count(col) != 0u) {
                        ++z_to_y;
                    } else {
                        ++inter_cell;
                        ADD_FAILURE() << "z row " << row << " of cell " << c << " couples to DOF " << col;
                    }
                }
                EXPECT_EQ(z_columns, own_z.size()) << "z row " << row << " misses part of its cell block";
                z_nnz += z_columns;
            }
        }
        // No y row may reach a z DOF of another cell either.
        for (std::size_t c = 0; c < y_cells.size(); ++c) {
            for (const auto row : y_cells[c]) {
                for (const auto col : pattern.getRowIndices(row)) {
                    const auto it = z_owner.find(col);
                    if (it == z_owner.end()) {
                        continue;
                    }
                    const auto& y_of_z_cell = y_cells[static_cast<std::size_t>(it->second)];
                    EXPECT_NE(std::find(y_of_z_cell.begin(), y_of_z_cell.end(), row), y_of_z_cell.end())
                        << "y row " << row << " couples to z DOF " << col << " of a cell without it";
                }
            }
        }
        EXPECT_EQ(inter_cell, 0u);
        printLine(std::string(elementName(type)) + " cells=" + std::to_string(z_cells.size()) +
                  " z_dofs=" + std::to_string(z_owner.size()) + " z_z_nnz=" + std::to_string(z_nnz) +
                  " (= cells x block^2: " +
                  std::to_string(z_cells.size() * z_cells[0].size() * z_cells[0].size()) +
                  ") inter_cell=" + std::to_string(inter_cell) + " same_cell_z_to_y=" + std::to_string(z_to_y));

        // The assembled mass matrix of z is block diagonal over cells in value.
        auto mass = buildModel(type, ModelOperator::Mass);
        const auto M = assembleJacobian(mass);
        const auto n = static_cast<std::size_t>(mass.n);
        double off_block = 0.0;
        for (const auto& [row, row_cell] : z_owner) {
            for (std::size_t col = 0; col < n; ++col) {
                const auto it = z_owner.find(static_cast<GlobalIndex>(col));
                const bool same = it != z_owner.end() && it->second == row_cell;
                if (!same) {
                    off_block = std::max(off_block, std::abs(M[static_cast<std::size_t>(row) * n + col]));
                }
            }
        }
        EXPECT_EQ(off_block, 0.0);
    }
}

// Every scheme reproduces its exact discrete solution on every element family,
// and the installed cell kernels run compiled (residual and tangent).
TEST(CellLocalFieldTimeIntegration, PerCellOdeMatchesEachSchemesExactDiscreteSolution)
{
    for (const auto type : kElements) {
        const auto ref = buildReference(type);
        for (const auto scheme : {Scheme::BDF1, Scheme::BDF2, Scheme::GeneralizedAlpha, Scheme::VSVO}) {
            SCOPED_TRACE(std::string(elementName(type)) + " " + schemeName(scheme));
            RunControl control;
            control.observe_stages = (scheme == Scheme::GeneralizedAlpha);
            const auto run = runModel(type, scheme, control);
            ASSERT_TRUE(run.success) << run.message;
            ASSERT_FALSE(run.states.empty());
            EXPECT_EQ(run.interpreted, "");
            const auto exact = exactSolution(ref, scheme, run);
            const auto cmp = compare(run, exact);
            EXPECT_LE(cmp.states, 1e-13);
            if (scheme == Scheme::GeneralizedAlpha) {
                ASSERT_EQ(run.rates.size(), exact.rates.size());
                ASSERT_EQ(run.stage_states.size(), exact.stage_states.size());
                // The carried rate is a difference quotient of states: its relative error is the state
                // error amplified by |x| / (gamma dt |g|), so it is gated one decade above the states.
                EXPECT_LE(cmp.rates, 1e-12);
                EXPECT_LE(cmp.stages, 1e-13);
            }
            std::string orders;
            if (scheme == Scheme::VSVO) {
                std::map<int, int> count;
                for (const auto o : run.orders) {
                    ++count[o];
                }
                for (const auto& [o, k] : count) {
                    orders += " order" + std::to_string(o) + "x" + std::to_string(k);
                }
                orders += " rejected=" + std::to_string(run.rejections);
                EXPECT_GE(count.rbegin()->first, 2) << "VSVO never raised the order";
            }
            printLine(std::string(elementName(type)) + " " + schemeName(scheme) + " steps=" +
                      std::to_string(run.states.size()) + " max_rel_state=" + sci(cmp.states) +
                      (scheme == Scheme::GeneralizedAlpha
                           ? " max_rel_rate=" + sci(cmp.rates) + " max_rel_stage=" + sci(cmp.stages)
                           : std::string{}) +
                      orders + " compiled=" +
                      (run.interpreted.empty() ? "all " + std::to_string(run.cell_kernels) + " cell kernels"
                                               : run.interpreted));
        }
    }
}

// A candidate rejected after its endpoint and rate update leaves no trace: the
// retry equals a replay that restarts a fresh time loop from a copy of the
// accepted history, and (same step) the exact discrete solution.
TEST(CellLocalFieldTimeIntegration, RejectedCandidateRetryMatchesReplayFromAcceptedCheckpoint)
{
    struct Case {
        Scheme scheme;
        int reject_step;
        double retry_factor;
    };
    const std::vector<Case> cases{{Scheme::BDF1, 2, 1.0},   {Scheme::BDF1, 2, 0.5},
                                  {Scheme::BDF2, 0, 1.0},   {Scheme::BDF2, 3, 1.0},
                                  {Scheme::GeneralizedAlpha, 0, 1.0}, {Scheme::GeneralizedAlpha, 3, 1.0},
                                  {Scheme::GeneralizedAlpha, 3, 0.5}};
    for (const auto type : {ElementType::Quad4, ElementType::Hex8}) {
        const auto ref = buildReference(type);
        for (const auto& item : cases) {
            SCOPED_TRACE(std::string(elementName(type)) + " " + schemeName(item.scheme) + " reject step " +
                         std::to_string(item.reject_step) + " retry factor " + fixed2(item.retry_factor));
            RunControl control;
            control.reject_step = item.reject_step;
            control.retry_factor = item.retry_factor;
            control.checkpoint_at = item.reject_step;
            const auto run = runModel(type, item.scheme, control);
            ASSERT_TRUE(run.success) << run.message;
            ASSERT_EQ(run.forced_rejections, 1);
            ASSERT_TRUE(run.checkpoint.has_value());
            EXPECT_GT(run.rejected_change, 1e-3) << "the rejected candidate did not change the state";
            if (item.scheme == Scheme::GeneralizedAlpha && item.reject_step > 0) {
                EXPECT_GT(run.rejected_rate_change, 1e-3) << "the rejected candidate did not change the rate";
            }

            RunControl replay_control;
            replay_control.dt = item.retry_factor * kDt;
            replay_control.start_from = (item.reject_step > 0) ? &*run.checkpoint : nullptr;
            const auto replay = runModel(type, item.scheme, replay_control);
            ASSERT_TRUE(replay.success) << replay.message;
            ASSERT_EQ(replay.rejections, 0);
            const auto offset = static_cast<std::size_t>(item.reject_step);
            ASSERT_EQ(run.states.size(), offset + replay.states.size());
            double states = 0.0;
            double rates = 0.0;
            for (std::size_t s = 0; s < replay.states.size(); ++s) {
                EXPECT_EQ(run.times[offset + s], replay.times[s]);
                states = std::max(states, relativeDifference(run.states[offset + s], replay.states[s]));
                if (!replay.rates[s].empty()) {
                    rates = std::max(rates, relativeDifference(run.rates[offset + s], replay.rates[s]));
                }
            }
            EXPECT_LE(states, 1e-12);
            EXPECT_LE(rates, 1e-12);
            std::string exact_note;
            if (item.retry_factor == 1.0) {
                const auto cmp = compare(run, exactSolution(ref, item.scheme, run));
                EXPECT_LE(cmp.states, 1e-13);
                EXPECT_LE(cmp.rates, 1e-12);  // difference-quotient amplification, as above
                exact_note = " vs_exact_state=" + sci(cmp.states) + " vs_exact_rate=" + sci(cmp.rates);
            }
            printLine(std::string(elementName(type)) + " " + schemeName(item.scheme) + " reject_step=" +
                      std::to_string(item.reject_step) + " retry_factor=" + fixed2(item.retry_factor) +
                      " candidate_change=" + sci(run.rejected_change) +
                      " candidate_rate_change=" + sci(run.rejected_rate_change) + " retry_vs_replay_state=" +
                      sci(states) + " retry_vs_replay_rate=" + sci(rates) + exact_note);
        }
    }
}

// VSVO-BDF: natural rejections and a forced rejection (same step and order)
// change nothing: the run equals the run without the forced rejection and the
// exact discrete solution on the accepted stencils.
TEST(CellLocalFieldTimeIntegration, VsvoForcedRejectionChangesNothing)
{
    for (const auto type : {ElementType::Triangle3, ElementType::Hex8}) {
        SCOPED_TRACE(elementName(type));
        const auto ref = buildReference(type);
        const auto plain = runModel(type, Scheme::VSVO);
        ASSERT_TRUE(plain.success) << plain.message;
        ASSERT_GE(plain.states.size(), 6u);
        RunControl control;
        control.reject_step = 5;
        const auto forced = runModel(type, Scheme::VSVO, control);
        ASSERT_TRUE(forced.success) << forced.message;
        ASSERT_EQ(forced.forced_rejections, 1);
        EXPECT_GT(forced.rejected_change, 1e-4);
        ASSERT_EQ(forced.states.size(), plain.states.size());
        double states = 0.0;
        for (std::size_t s = 0; s < plain.states.size(); ++s) {
            EXPECT_EQ(forced.times[s], plain.times[s]);
            EXPECT_EQ(forced.orders[s], plain.orders[s]);
            states = std::max(states, relativeDifference(forced.states[s], plain.states[s]));
        }
        EXPECT_LE(states, 1e-12);
        const auto cmp = compare(forced, exactSolution(ref, Scheme::VSVO, forced));
        EXPECT_LE(cmp.states, 1e-13);
        printLine(std::string(elementName(type)) + " VSVO forced_reject_step=5 natural_rejections=" +
                  std::to_string(plain.rejections) + " candidate_change=" + sci(forced.rejected_change) +
                  " forced_vs_plain_state=" + sci(states) + " vs_exact_state=" + sci(cmp.states));
    }
}
