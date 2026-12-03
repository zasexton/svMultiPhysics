/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_UNIT_TIMESTEPPING_DYNAMIC_SUBSCALE_TEST_SUPPORT_H
#define SVMP_FE_TESTS_UNIT_TIMESTEPPING_DYNAMIC_SUBSCALE_TEST_SUPPORT_H

// Shared pieces of the dynamic-subscale model tests: a cell-list mesh with
// per-cell coordinates (so a periodic grid is a torus in its topology),
// structured Tri3/Quad4/Tet4/Hex8 grids of the unit square and cube, dense
// assembly of an operator (steady or through an integrator), the physical
// coordinates of Lagrange DOFs, and the compiled-dispatch check of F1.

#include "Assembly/Assembler.h"
#include "Assembly/GlobalSystemView.h"
#include "Basis/LagrangeBasis.h"
#include "Core/FEException.h"
#include "Core/Types.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/MonolithicCellKernel.h"
#include "Geometry/MappingFactory.h"
#include "Systems/FESystem.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace svmp::FE::timestepping::test::subscale {

using Point = std::array<Real, 3>;

/// Cells as vertex lists with their own coordinates; a vertex shared in the
/// topology may sit at different coordinates in different cells (periodic
/// identification).  No faces: the models have none.
class CellListMesh final : public assembly::IMeshAccess {
public:
    CellListMesh(ElementType type, int dim, std::vector<Point> vertices, std::vector<std::vector<GlobalIndex>> cells,
                 std::vector<std::vector<Point>> cell_coordinates)
        : type_(type), dim_(dim), vertices_(std::move(vertices)), cells_(std::move(cells)),
          coords_(std::move(cell_coordinates))
    {
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return numCells(); }
    [[nodiscard]] GlobalIndex numVertices() const override { return static_cast<GlobalIndex>(vertices_.size()); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return dim_; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return type_; }
    void getCellNodes(GlobalIndex cell, std::vector<GlobalIndex>& nodes) const override
    {
        nodes = cells_.at(static_cast<std::size_t>(cell));
    }
    [[nodiscard]] Point getNodeCoordinates(GlobalIndex node) const override
    {
        return vertices_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(GlobalIndex cell, std::vector<Point>& coords) const override
    {
        coords = coords_.at(static_cast<std::size_t>(cell));
    }
    [[nodiscard]] bool supportsCoordinateFrame(assembly::CoordinateFrame frame) const override
    {
        return frame == assembly::CoordinateFrame::Active || frame == assembly::CoordinateFrame::Reference ||
               frame == assembly::CoordinateFrame::Current;
    }
    void getCellCoordinates(GlobalIndex cell, assembly::CoordinateFrame, std::vector<Point>& coords) const override
    {
        getCellCoordinates(cell, coords);
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override { return 0; }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return -1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override { return {0, 0}; }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) callback(c);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { forEachCell(callback); }
    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)>) const override {}
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

    [[nodiscard]] dofs::MeshTopologyInfo topology() const
    {
        dofs::MeshTopologyInfo topo;
        topo.n_cells = numCells();
        topo.n_vertices = numVertices();
        topo.dim = dim_;
        topo.cell2vertex_offsets.push_back(0);
        for (const auto& c : cells_) {
            for (const auto v : c) topo.cell2vertex_data.push_back(static_cast<MeshIndex>(v));
            topo.cell2vertex_offsets.push_back(static_cast<MeshOffset>(topo.cell2vertex_data.size()));
        }
        for (GlobalIndex v = 0; v < numVertices(); ++v) topo.vertex_gids.push_back(v);
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            topo.cell_gids.push_back(c);
            topo.cell_owner_ranks.push_back(0);
        }
        return topo;
    }

    [[nodiscard]] ElementType type() const noexcept { return type_; }
    /// Vertices on the boundary of the grid (none on a periodic grid).
    void setBoundaryVertices(std::vector<bool> flags) { boundary_ = std::move(flags); }
    [[nodiscard]] bool isBoundaryVertex(GlobalIndex v) const
    {
        return !boundary_.empty() && boundary_.at(static_cast<std::size_t>(v));
    }
    [[nodiscard]] const std::vector<Point>& vertices() const noexcept { return vertices_; }
    [[nodiscard]] const std::vector<std::vector<GlobalIndex>>& cells() const noexcept { return cells_; }
    [[nodiscard]] const std::vector<std::vector<Point>>& cellCoordinates() const noexcept { return coords_; }

private:
    ElementType type_;
    int dim_;
    std::vector<Point> vertices_;
    std::vector<std::vector<GlobalIndex>> cells_;
    std::vector<std::vector<Point>> coords_;
    std::vector<bool> boundary_{};
};

/// How a structured grid of the unit square or cube is built.
struct GridOptions {
    int cells{4};                 ///< per direction
    bool periodic{false};         ///< torus topology (vertex ids wrap; cell coordinates do not)
    Real perturbation{0.0};       ///< random interior-vertex displacement, in cell sizes
    bool multilinear_warp{false}; ///< the map (X + Y Z / 5, Y + X Z / 7, Z + X Y / 11) of the centered cube (2D: (X + X Y / 5, Y - X Y / 7))
    unsigned seed{7u};
};

namespace detail {

inline Real signedTetVolume(const Point& a, const Point& b, const Point& c, const Point& d)
{
    const Real u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const Real v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const Real w[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) +
            u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0;
}

} // namespace detail

/// A structured grid of @p type (Tri3, Quad4, Tet4, Hex8) of the unit square or cube.
inline std::shared_ptr<CellListMesh> structuredGrid(ElementType type, const GridOptions& o)
{
    const bool three_d = type == ElementType::Tetra4 || type == ElementType::Hex8;
    const int dim = three_d ? 3 : 2;
    const int n = o.cells;
    const int nz = three_d ? n : 0;
    const int axis = o.periodic ? n : n + 1;   // distinct vertices per direction
    const Real h = 1.0 / n;
    const auto vid = [&](int i, int j, int k) {
        const int a = o.periodic ? i % n : i;
        const int b = o.periodic ? j % n : j;
        const int c = three_d ? (o.periodic ? k % n : k) : 0;
        return static_cast<GlobalIndex>(a + axis * (b + axis * c));
    };
    // Lattice coordinates (unwrapped), perturbed and warped.
    std::mt19937 rng(o.seed);
    std::uniform_real_distribution<Real> uniform(-1.0, 1.0);
    std::vector<Point> lattice(static_cast<std::size_t>((n + 1) * (n + 1) * (nz + 1)));
    const auto lid = [&](int i, int j, int k) { return static_cast<std::size_t>(i + (n + 1) * (j + (n + 1) * k)); };
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                Point p{i * h, j * h, three_d ? k * h : 0.0};
                const bool interior = i > 0 && i < n && j > 0 && j < n && (!three_d || (k > 0 && k < nz));
                if (o.perturbation > 0.0 && interior && !o.periodic) {
                    for (int d = 0; d < dim; ++d) p[static_cast<std::size_t>(d)] += o.perturbation * h * uniform(rng);
                }
                if (o.multilinear_warp) {
                    // The report's warped map on the centered cube [-1, 1]^3, scaled to the unit cube.
                    const Real X = 2.0 * p[0] - 1.0, Y = 2.0 * p[1] - 1.0, Z = three_d ? 2.0 * p[2] - 1.0 : 0.0;
                    Point q{X + Y * Z / 5.0, Y + X * Z / 7.0, three_d ? Z + X * Y / 11.0 : 0.0};
                    if (!three_d) q = {X + X * Y / 5.0, Y - X * Y / 7.0, 0.0};
                    p = {0.5 * (q[0] + 1.0), 0.5 * (q[1] + 1.0), three_d ? 0.5 * (q[2] + 1.0) : 0.0};
                }
                lattice[lid(i, j, k)] = p;
            }
        }
    }
    std::vector<Point> vertices(static_cast<std::size_t>(axis * axis * (three_d ? axis : 1)));
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i)
                if (!o.periodic || (i < n && j < n && (!three_d || k < n)))
                    vertices[static_cast<std::size_t>(vid(i, j, k))] = lattice[lid(i, j, k)];

    std::vector<std::vector<GlobalIndex>> cells;
    std::vector<std::vector<Point>> coords;
    const auto add = [&](const std::vector<std::array<int, 3>>& corners) {
        std::vector<GlobalIndex> c;
        std::vector<Point> x;
        for (const auto& ijk : corners) {
            c.push_back(vid(ijk[0], ijk[1], ijk[2]));
            x.push_back(lattice[lid(ijk[0], ijk[1], ijk[2])]);
        }
        cells.push_back(std::move(c));
        coords.push_back(std::move(x));
    };
    for (int k = 0; k < std::max(nz, 1); ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                if (type == ElementType::Quad4) {
                    add({{i, j, 0}, {i + 1, j, 0}, {i + 1, j + 1, 0}, {i, j + 1, 0}});
                } else if (type == ElementType::Triangle3) {
                    if ((i + j) % 2 == 0) {
                        add({{i, j, 0}, {i + 1, j, 0}, {i + 1, j + 1, 0}});
                        add({{i, j, 0}, {i + 1, j + 1, 0}, {i, j + 1, 0}});
                    } else {
                        add({{i, j, 0}, {i + 1, j, 0}, {i, j + 1, 0}});
                        add({{i + 1, j, 0}, {i + 1, j + 1, 0}, {i, j + 1, 0}});
                    }
                } else if (type == ElementType::Hex8) {
                    add({{i, j, k}, {i + 1, j, k}, {i + 1, j + 1, k}, {i, j + 1, k},
                         {i, j, k + 1}, {i + 1, j, k + 1}, {i + 1, j + 1, k + 1}, {i, j + 1, k + 1}});
                } else {
                    // Six tetrahedra around the main diagonal of each cube, positively oriented.
                    const std::array<int, 3> o000{i, j, k}, o111{i + 1, j + 1, k + 1};
                    const std::array<std::array<std::array<int, 3>, 2>, 6> paths{{
                        {{{i + 1, j, k}, {i + 1, j + 1, k}}}, {{{i + 1, j, k}, {i + 1, j, k + 1}}},
                        {{{i, j + 1, k}, {i + 1, j + 1, k}}}, {{{i, j + 1, k}, {i, j + 1, k + 1}}},
                        {{{i, j, k + 1}, {i + 1, j, k + 1}}}, {{{i, j, k + 1}, {i, j + 1, k + 1}}}}};
                    for (const auto& p : paths) {
                        std::vector<std::array<int, 3>> corners{o000, p[0], p[1], o111};
                        if (detail::signedTetVolume(lattice[lid(o000[0], o000[1], o000[2])],
                                                    lattice[lid(p[0][0], p[0][1], p[0][2])],
                                                    lattice[lid(p[1][0], p[1][1], p[1][2])],
                                                    lattice[lid(o111[0], o111[1], o111[2])]) < 0.0) {
                            std::swap(corners[1], corners[2]);
                        }
                        add(corners);
                    }
                }
            }
        }
    }
    std::vector<bool> boundary(vertices.size(), false);
    if (!o.periodic) {
        for (int k = 0; k <= nz; ++k)
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i)
                    boundary[static_cast<std::size_t>(vid(i, j, k))] =
                        i == 0 || i == n || j == 0 || j == n || (three_d && (k == 0 || k == nz));
    }
    auto mesh = std::make_shared<CellListMesh>(type, dim, std::move(vertices), std::move(cells), std::move(coords));
    mesh->setBoundaryVertices(std::move(boundary));
    return mesh;
}

/// Dense row-major matrix of an operator's Jacobian, assembled steadily (no
/// integrator) at @p state and @p time.
inline std::vector<Real> steadyJacobian(systems::FESystem& sys, const std::string& op,
                                        std::span<const Real> state, double time = 0.0)
{
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    systems::AssemblyRequest req;
    req.op = op;
    req.want_matrix = true;
    systems::SystemStateView view;
    view.time = time;
    view.dt = 1.0;
    view.u = state;
    assembly::DenseMatrixView out(static_cast<GlobalIndex>(n));
    out.zero();
    const auto result = sys.assemble(req, view, &out, nullptr);
    FE_THROW_IF(!result.success, FEException, "steadyJacobian(" + op + "): " + result.error_message);
    std::vector<Real> a(n * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            a[i * n + j] = out.getMatrixEntry(static_cast<GlobalIndex>(i), static_cast<GlobalIndex>(j));
    return a;
}

/// The residual vector of an operator, assembled steadily at @p state and @p time.
inline std::vector<Real> steadyResidual(systems::FESystem& sys, const std::string& op,
                                        std::span<const Real> state, double time)
{
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    systems::AssemblyRequest req;
    req.op = op;
    req.want_vector = true;
    systems::SystemStateView view;
    view.time = time;
    view.dt = 1.0;
    view.u = state;
    assembly::DenseVectorView out(static_cast<GlobalIndex>(n));
    out.zero();
    const auto result = sys.assemble(req, view, nullptr, &out);
    FE_THROW_IF(!result.success, FEException, "steadyResidual(" + op + "): " + result.error_message);
    std::vector<Real> r(n);
    for (std::size_t i = 0; i < n; ++i) r[i] = out.getVectorEntry(static_cast<GlobalIndex>(i));
    return r;
}

struct TransientJacobian {
    std::vector<Real> matrix{};
    Real leading_coefficient{0.0};   ///< a0 of the integrator's dt() stencil (the rate's derivative in the unknown)
};

/// The Jacobian of @p op at a zero state through @p integrator for a step @p step
/// (every earlier step of the same length), and the stencil's leading coefficient.
inline TransientJacobian transientJacobian(systems::FESystem& sys, const std::string& op,
                                           std::shared_ptr<const systems::TimeIntegrator> integrator, double step)
{
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    systems::TransientSystem transient(sys, integrator);
    const std::vector<Real> zero(n, 0.0);
    constexpr int kSlots = 4;
    const std::vector<std::span<const Real>> history(kSlots, std::span<const Real>(zero));
    const std::vector<double> steps(kSlots, step);
    systems::SystemStateView view;
    view.time = step;
    view.dt = step;
    view.dt_prev = step;
    view.u = zero;
    view.u_prev = history[0];
    view.u_prev2 = history[1];
    view.u_history = history;
    view.dt_history = steps;
    const auto context = integrator->buildContext(1, view);
    FE_THROW_IF(!context.dt1, FEException, "transientJacobian: the integrator has no dt() stencil");
    systems::AssemblyRequest req;
    req.op = op;
    req.want_matrix = true;
    assembly::DenseMatrixView out(static_cast<GlobalIndex>(n));
    out.zero();
    const auto result = transient.assemble(req, view, &out, nullptr);
    FE_THROW_IF(!result.success, FEException, "transientJacobian(" + op + "): " + result.error_message);
    TransientJacobian j;
    j.matrix.resize(n * n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c)
            j.matrix[r * n + c] = out.getMatrixEntry(static_cast<GlobalIndex>(r), static_cast<GlobalIndex>(c));
    j.leading_coefficient = context.dt1->coeff(0);
    return j;
}

/// The physical coordinates of each DOF (field-local index) of a scalar
/// Lagrange field (H1 or L2) on the cells of @p mesh, through the vertex map.
inline std::vector<Point> lagrangeDofCoordinates(const systems::FESystem& sys, FieldId field,
                                                 const assembly::IMeshAccess& mesh)
{
    const auto& space = *sys.fieldRecord(field).space;
    const auto* lagrange = dynamic_cast<const basis::LagrangeBasis*>(&space.element().basis());
    FE_THROW_IF(lagrange == nullptr, InvalidArgumentException, "lagrangeDofCoordinates: not a Lagrange space");
    const auto& handler = sys.fieldDofHandler(field);
    std::vector<Point> out(static_cast<std::size_t>(handler.getNumDofs()));
    std::vector<Point> coords;
    for (GlobalIndex c = 0; c < mesh.numCells(); ++c) {
        mesh.getCellCoordinates(c, coords);
        std::vector<math::Vector<Real, 3>> nodes;
        for (const auto& p : coords) nodes.push_back({p[0], p[1], p[2]});
        const auto map = geometry::MappingFactory::create(
            geometry::MappingRequest{.element_type = mesh.getCellType(c), .geometry_order = 1, .use_affine = false,
                                     .basis = nullptr},
            nodes);
        const auto dofs = handler.getDofMap().getCellDofs(c);
        FE_THROW_IF(dofs.size() != lagrange->nodes().size(), InvalidArgumentException,
                    "lagrangeDofCoordinates: DOF count differs from the basis node count");
        for (std::size_t a = 0; a < dofs.size(); ++a) {
            const auto x = map->map_to_physical(lagrange->nodes()[a]);
            out.at(static_cast<std::size_t>(dofs[a])) = {x[0], x[1], x[2]};
        }
    }
    return out;
}

/// The cell kernels of @p op that do not run compiled (residual and tangent);
/// empty when all do.  @p kernels receives the number checked.
inline std::string interpretedCellTerms(const systems::FESystem& sys, const std::string& op, int* kernels = nullptr)
{
    std::string out;
    int count = 0;
    const auto check = [&](const std::shared_ptr<assembly::AssemblyKernel>& kernel, bool residual, bool tangent,
                           const std::string& label) {
        ++count;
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
    // The blocks of a fused cell kernel or a mixed block set run their own kernels.
    const auto checkBlocks = [&](const auto& set) {
        for (std::size_t b = 0; b < set.numBlocks(); ++b) {
            const auto& block = set.blockSpec(b);
            if (!block.fallback_kernel || (!block.want_vector && !block.want_matrix)) continue;
            check(block.fallback_kernel, block.want_vector, block.want_matrix,
                  "block (" + std::to_string(block.test_field) + "," + std::to_string(block.trial_field) + ")");
        }
    };
    for (const auto& term : sys.operatorDefinition(op).cells) {
        if (const auto* fused = dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get())) {
            checkBlocks(*fused);
        } else if (const auto* mixed = dynamic_cast<const forms::MixedBlockKernelSet*>(term.kernel.get())) {
            checkBlocks(*mixed);
        } else {
            check(term.kernel, true, true, "cell term");
        }
    }
    if (count == 0) out += "no cell kernels; ";
    if (kernels != nullptr) *kernels = count;
    return out;
}

/// The global DOFs of @p field (monolithic numbering).
inline std::vector<std::size_t> fieldDofs(const systems::FESystem& sys, FieldId field)
{
    const auto offset = static_cast<std::size_t>(sys.fieldDofOffset(field));
    const auto count = static_cast<std::size_t>(sys.fieldDofHandler(field).getNumDofs());
    std::vector<std::size_t> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = offset + i;
    return out;
}

/// The submatrix A(rows, cols) of a dense n x n matrix.
inline std::vector<Real> submatrix(const std::vector<Real>& a, std::size_t n, const std::vector<std::size_t>& rows,
                                   const std::vector<std::size_t>& cols)
{
    std::vector<Real> out(rows.size() * cols.size());
    for (std::size_t r = 0; r < rows.size(); ++r)
        for (std::size_t c = 0; c < cols.size(); ++c) out[r * cols.size() + c] = a[rows[r] * n + cols[c]];
    return out;
}

} // namespace svmp::FE::timestepping::test::subscale

#endif // SVMP_FE_TESTS_UNIT_TIMESTEPPING_DYNAMIC_SUBSCALE_TEST_SUPPORT_H
