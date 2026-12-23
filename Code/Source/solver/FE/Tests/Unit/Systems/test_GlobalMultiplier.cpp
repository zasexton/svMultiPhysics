/**
 * @file test_GlobalMultiplier.cpp
 * @brief Global multipliers as forms: the global field, its rows and the G1-G3 cases
 *
 * A global field lives on a GlobalSpace and has one DOF for the whole domain.
 * Its test function's row is a measured 0-form plus dGlobal terms; the
 * element kernels give the row's Jacobian and a GlobalRowKernel adds its
 * residual entry exactly.
 *
 * G1 (mean-constrained Poisson): on (0,1) x (0,b), -Delta u = lambda with
 * u = 0 at x = 0 and x = 1 and mean(u) = c gives u = 6c x(1-x) and
 * lambda = 12c.  Q2 is exact; on Q1 the nodal values are those of u and the
 * trapezoidal mean gives lambda_h = 12c / (1 - h^2), so the error is O(h^2).
 *
 * G2 (pure Neumann, mean zero): the multiplier's row fixes the constant of u,
 * so the gauge adds nothing, and u_h equals the solution under the automatic
 * weighted mean-zero gauge.  G3 (Taylor-Hood Stokes with a mean-zero pressure
 * multiplier): the multiplier's row fixes the pressure constant of the
 * enclosed flow, which otherwise the automatic gauge fixes; the velocities
 * equal those under the gauge, and the pressures differ by a constant.
 *
 * The bordered lowering (LM2): the bordered blocks are the in-matrix row and
 * column bit for bit, Newton's bordered solve gives the in-matrix solution,
 * and gauge-type multipliers (G2, G3) and time derivatives are refused.
 *
 * dt() of a global field in a dGlobal term (in-matrix): the scalar ODE
 * C X' + X / R = f(t) as a global unknown follows, step by step, the same ODE
 * on a volume field with a uniform initial value, under backward Euler and
 * generalized alpha.
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Constraints/AffineConstraints.h"
#include "Constraints/DirichletBC.h"
#include "Core/FEException.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/BoundaryConditions.h"
#include "Forms/Vocabulary.h"
#include "Forms/JIT/LLVMJITBuildInfo.h"
#include "Spaces/GlobalSpace.h"
#include "Spaces/H1Space.h"
#include "Spaces/L2Space.h"
#include "Spaces/ProductSpace.h"
#include "Sparsity/SparsityPattern.h"
#include "Constraints/GaugeRegistry.h"
#include "Auxiliary/AuxiliaryModelDSL.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormulationBuilder.h"
#include "Systems/FormsInstaller.h"
#include "Systems/FormsInstallerDetail.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemManifest.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "PostProcessing/ScalarHistory.h"
#include "TimeStepping/GeneratedState.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/BackendKind.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Backends/Utils/BackendOptions.h"

#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace svmp::FE::systems::test_global_multiplier {
namespace {

using forms::FormExpr;

constexpr int kLeft = 1;
constexpr int kRight = 2;
constexpr int kBottom = 3;
constexpr int kTop = 4;

/**
 * A grid of nx x ny quadrilaterals (Quad4 for order 1, Quad9 for order 2) on
 * (0, lx) x (0, ly), with its boundary edges labelled left 1, right 2,
 * bottom 3 and top 4.
 */
std::shared_ptr<svmp::Mesh> buildGrid(int nx, int ny, Real lx, Real ly, int order)
{
    auto base = std::make_shared<svmp::MeshBase>();
    const int px = order * nx;
    const int py = order * ny;
    const auto id = [&](int i, int j) { return static_cast<svmp::index_t>(j * (px + 1) + i); };

    std::vector<svmp::real_t> X;
    X.reserve(static_cast<std::size_t>(2 * (px + 1) * (py + 1)));
    for (int j = 0; j <= py; ++j) {
        for (int i = 0; i <= px; ++i) {
            X.push_back(static_cast<svmp::real_t>(lx * static_cast<Real>(i) / static_cast<Real>(px)));
            X.push_back(static_cast<svmp::real_t>(ly * static_cast<Real>(j) / static_cast<Real>(py)));
        }
    }

    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> conn;
    std::vector<svmp::CellShape> shapes;
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = order;
    const auto cell_of = [&](int cx, int cy) { return static_cast<svmp::index_t>(cy * nx + cx); };
    for (int cy = 0; cy < ny; ++cy) {
        for (int cx = 0; cx < nx; ++cx) {
            const int i0 = order * cx;
            const int j0 = order * cy;
            if (order == 1) {
                conn.insert(conn.end(), {id(i0, j0), id(i0 + 1, j0), id(i0 + 1, j0 + 1), id(i0, j0 + 1)});
            } else {
                conn.insert(conn.end(), {id(i0, j0), id(i0 + 2, j0), id(i0 + 2, j0 + 2), id(i0, j0 + 2),
                                         id(i0 + 1, j0), id(i0 + 2, j0 + 1), id(i0 + 1, j0 + 2),
                                         id(i0, j0 + 1), id(i0 + 1, j0 + 1)});
            }
            offsets.push_back(static_cast<svmp::offset_t>(conn.size()));
            shapes.push_back(shape);
        }
    }
    base->build_from_arrays(/*spatial_dim=*/2, X, offsets, conn, shapes);

    std::vector<svmp::CellShape> face_shapes;
    std::vector<svmp::offset_t> face_offsets{0};
    std::vector<svmp::index_t> face_conn;
    std::vector<std::array<svmp::index_t, 2>> face_cells;
    std::vector<int> labels;
    svmp::CellShape line{};
    line.family = svmp::CellFamily::Line;
    line.num_corners = 2;
    line.order = 1;
    const auto add_face = [&](svmp::index_t a, svmp::index_t b, svmp::index_t cell, int label) {
        face_shapes.push_back(line);
        face_conn.insert(face_conn.end(), {a, b});
        face_offsets.push_back(static_cast<svmp::offset_t>(face_conn.size()));
        face_cells.push_back({cell, svmp::INVALID_INDEX});
        labels.push_back(label);
    };
    for (int cx = 0; cx < nx; ++cx) {
        add_face(id(order * cx, 0), id(order * (cx + 1), 0), cell_of(cx, 0), kBottom);
    }
    for (int cy = 0; cy < ny; ++cy) {
        add_face(id(px, order * cy), id(px, order * (cy + 1)), cell_of(nx - 1, cy), kRight);
    }
    for (int cx = 0; cx < nx; ++cx) {
        add_face(id(order * (cx + 1), py), id(order * cx, py), cell_of(cx, ny - 1), kTop);
    }
    for (int cy = 0; cy < ny; ++cy) {
        add_face(id(0, order * (cy + 1)), id(0, order * cy), cell_of(0, cy), kLeft);
    }
    base->set_faces_from_arrays(std::move(face_shapes),
                                std::move(face_offsets),
                                std::move(face_conn),
                                std::move(face_cells),
                                svmp::MeshCodim1StorageMode::BoundaryOnly);
    for (std::size_t f = 0; f < labels.size(); ++f) {
        base->set_boundary_label(static_cast<svmp::index_t>(f), labels[f]);
    }
    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<spaces::H1Space> quadSpace(int order)
{
    return std::make_shared<spaces::H1Space>(order == 1 ? ElementType::Quad4 : ElementType::Quad9, order);
}

/**
 * The n x n grid of the unit square, each square split into two Triangle3
 * cells along its diagonal, with the boundary edges labelled as buildGrid.
 * Fields of any order live on these linear cells.
 */
std::shared_ptr<svmp::Mesh> buildTriangleGrid(int n)
{
    auto base = std::make_shared<svmp::MeshBase>();
    const auto id = [&](int i, int j) { return static_cast<svmp::index_t>(j * (n + 1) + i); };
    std::vector<svmp::real_t> X;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            X.push_back(static_cast<svmp::real_t>(static_cast<Real>(i) / static_cast<Real>(n)));
            X.push_back(static_cast<svmp::real_t>(static_cast<Real>(j) / static_cast<Real>(n)));
        }
    }
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> conn;
    std::vector<svmp::CellShape> shapes;
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Triangle;
    shape.num_corners = 3;
    shape.order = 1;
    // Cell 2 (j n + i) is the lower triangle of square (i, j), 2 (j n + i) + 1 the upper.
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            conn.insert(conn.end(), {id(i, j), id(i + 1, j), id(i + 1, j + 1)});
            offsets.push_back(static_cast<svmp::offset_t>(conn.size()));
            conn.insert(conn.end(), {id(i, j), id(i + 1, j + 1), id(i, j + 1)});
            offsets.push_back(static_cast<svmp::offset_t>(conn.size()));
            shapes.push_back(shape);
            shapes.push_back(shape);
        }
    }
    base->build_from_arrays(/*spatial_dim=*/2, X, offsets, conn, shapes);

    std::vector<svmp::CellShape> face_shapes;
    std::vector<svmp::offset_t> face_offsets{0};
    std::vector<svmp::index_t> face_conn;
    std::vector<std::array<svmp::index_t, 2>> face_cells;
    std::vector<int> labels;
    svmp::CellShape line{};
    line.family = svmp::CellFamily::Line;
    line.num_corners = 2;
    line.order = 1;
    const auto lower = [&](int i, int j) { return static_cast<svmp::index_t>(2 * (j * n + i)); };
    const auto add_face = [&](svmp::index_t a, svmp::index_t b, svmp::index_t cell, int label) {
        face_shapes.push_back(line);
        face_conn.insert(face_conn.end(), {a, b});
        face_offsets.push_back(static_cast<svmp::offset_t>(face_conn.size()));
        face_cells.push_back({cell, svmp::INVALID_INDEX});
        labels.push_back(label);
    };
    for (int i = 0; i < n; ++i) {
        add_face(id(i, 0), id(i + 1, 0), lower(i, 0), kBottom);
        add_face(id(i + 1, n), id(i, n), lower(i, n - 1) + 1, kTop);
    }
    for (int j = 0; j < n; ++j) {
        add_face(id(n, j), id(n, j + 1), lower(n - 1, j), kRight);
        add_face(id(0, j + 1), id(0, j), lower(0, j) + 1, kLeft);
    }
    base->set_faces_from_arrays(std::move(face_shapes),
                                std::move(face_offsets),
                                std::move(face_conn),
                                std::move(face_cells),
                                svmp::MeshCodim1StorageMode::BoundaryOnly);
    for (std::size_t f = 0; f < labels.size(); ++f) {
        base->set_boundary_label(static_cast<svmp::index_t>(f), labels[f]);
    }
    return svmp::create_mesh(std::move(base));
}

/// Solves A x = b (dense, partial pivoting; the saddle-point diagonal has zeros).
std::vector<Real> solveDense(std::vector<Real> a, std::vector<Real> b)
{
    const auto n = b.size();
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1; i < n; ++i) {
            if (std::abs(a[i * n + k]) > std::abs(a[p * n + k])) {
                p = i;
            }
        }
        EXPECT_GT(std::abs(a[p * n + k]), 1e-14) << "singular matrix at column " << k;
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(a[k * n + j], a[p * n + j]);
            }
            std::swap(b[k], b[p]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const Real f = a[i * n + k] / a[k * n + k];
            if (f == Real(0.0)) {
                continue;
            }
            for (std::size_t j = k; j < n; ++j) {
                a[i * n + j] -= f * a[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    std::vector<Real> x(n, 0.0);
    for (std::size_t k = n; k-- > 0;) {
        Real s = b[k];
        for (std::size_t j = k + 1; j < n; ++j) {
            s -= a[k * n + j] * x[j];
        }
        x[k] = s / a[k * n + k];
    }
    return x;
}

/// Mean-constrained Poisson on a grid: u, its multiplier lambda, and the operator.
struct MeanConstrainedPoisson {
    std::shared_ptr<svmp::Mesh> mesh;
    std::shared_ptr<spaces::H1Space> u_space;
    std::shared_ptr<spaces::GlobalSpace> r1;
    std::unique_ptr<FESystem> system;
    FieldId u{INVALID_FIELD_ID};
    FieldId lambda{INVALID_FIELD_ID};
};

struct BuildOptions {
    bool dirichlet{true};  ///< u = 0 at x = 0 and x = 1
    bool point_term{true}; ///< the dGlobal term; without it the integral of u is 0
    int threads{1};        ///< assembly threads
    MultiplierLowering lowering{MultiplierLowering::Auto};
    Real stabilization{0.0}; ///< eps of a -(eps lambda mu) dGlobal term (D = -eps)
};

/**
 * R = (grad u . grad v - lambda v) dx - (mu u) dx + (mu c |Omega|) dGlobal:
 * -Delta u = lambda, the integral of u equal to c |Omega| (mean c).  The
 * coupling blocks are transposes, so the Jacobian is symmetric.
 */
MeanConstrainedPoisson buildMeanConstrainedPoisson(int nx, int ny, Real height, int order, Real c,
                                                   BuildOptions build = {})
{
    MeanConstrainedPoisson out;
    out.mesh = buildGrid(nx, ny, Real(1.0), height, order);
    out.u_space = quadSpace(order);
    out.r1 = std::make_shared<spaces::GlobalSpace>(1);
    out.system = std::make_unique<FESystem>(out.mesh);
    auto& sys = *out.system;
    out.u = sys.addField(FieldSpec{.name = "u", .space = out.u_space});
    out.lambda = sys.addField(FieldSpec{.name = "lambda", .space = out.r1, .scope = FieldScope::Global});
    sys.addOperator("poisson");

    const auto u = forms::StateField(out.u, *out.u_space, "u");
    const auto v = forms::TestField(out.u, *out.u_space, "v");
    const auto lam = forms::StateField(out.lambda, *out.r1, "lambda");
    const auto mu = forms::TestField(out.lambda, *out.r1, "mu");
    auto residual = (forms::inner(forms::grad(u), forms::grad(v)) - lam * v).dx() - (mu * u).dx();
    if (build.point_term) {
        residual = residual + (mu * FormExpr::constant(c * height)).dGlobal();
    }
    if (build.stabilization != 0.0) {
        residual = residual - (FormExpr::constant(build.stabilization) * lam * mu).dGlobal();
    }
    (void)installFormulation(sys, "poisson", {out.u, out.lambda}, residual);

    if (build.dirichlet) {
        const std::array<forms::bc::StrongDirichlet, 2> bcs{
            forms::bc::strongDirichlet(out.u, kLeft, FormExpr::constant(0.0), "u"),
            forms::bc::strongDirichlet(out.u, kRight, FormExpr::constant(0.0), "u")};
        installStrongDirichlet(sys, std::span<const forms::bc::StrongDirichlet>(bcs));
    }
    SetupOptions options;
    options.assembly_options.num_threads = build.threads;
    options.multiplier_lowering = build.lowering;
    sys.setup(options);
    return out;
}

struct Assembled {
    std::vector<Real> matrix;
    std::vector<Real> vector;
};

Assembled assembleAt(FESystem& sys, std::span<const Real> u, bool want_matrix = true,
                     const OperatorTag& op = "poisson")
{
    const auto n = sys.dofHandler().getNumDofs();
    assembly::DenseSystemView out(n);
    out.zero();
    SystemStateView state;
    state.u = u;
    AssemblyRequest request;
    request.op = op;
    request.want_matrix = want_matrix;
    request.want_vector = true;
    request.suppress_constraint_inhomogeneity = true;
    const auto result = sys.assemble(request, state, &out, &out);
    EXPECT_TRUE(result.success);
    Assembled assembled;
    assembled.matrix.assign(out.matrixData().begin(), out.matrixData().end());
    assembled.vector.assign(out.vectorData().begin(), out.vectorData().end());
    return assembled;
}

/// One Newton step from 0 (the problem is linear): the solution.
std::vector<Real> solveFromZero(FESystem& sys, const OperatorTag& op = "poisson")
{
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> zero(n, 0.0);
    const auto assembled = assembleAt(sys, zero, /*want_matrix=*/true, op);
    std::vector<Real> rhs(n);
    for (std::size_t i = 0; i < n; ++i) {
        rhs[i] = -assembled.vector[i];
    }
    return solveDense(assembled.matrix, rhs);
}

/// The message of the FEException @p f throws (empty if it throws none).
template <typename F>
std::string feMessage(F&& f)
{
    try {
        f();
    } catch (const FEException& e) {
        return e.what();
    }
    return {};
}

/// Every DOF of the field (they are a contiguous block of the monolithic numbering).
std::vector<GlobalIndex> fieldDofs(const FESystem& sys, FieldId field)
{
    std::vector<GlobalIndex> dofs;
    const auto offset = sys.fieldDofOffset(field);
    for (GlobalIndex d = 0; d < sys.fieldDofHandler(field).getNumDofs(); ++d) {
        dofs.push_back(offset + d);
    }
    return dofs;
}

} // namespace

// ---------------------------------------------------------------------------
// Fields and setup
// ---------------------------------------------------------------------------

TEST(GlobalField, ScopeFollowsTheGlobalSpace)
{
    auto mesh = buildGrid(2, 1, 1.0, 1.0, 1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    auto h1 = quadSpace(1);
    FESystem sys(mesh);
    const auto lam = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    EXPECT_EQ(sys.fieldRecord(lam).scope, FieldScope::Global);
    EXPECT_TRUE(sys.hasGlobalFields());
    EXPECT_THROW((void)sys.addField(FieldSpec{.name = "w", .space = h1, .scope = FieldScope::Global}),
                 FEException);
    EXPECT_THROW((void)sys.addField(FieldSpec{.name = "m",
                                              .space = r1,
                                              .scope = FieldScope::InterfaceFace,
                                              .interface_marker = 3}),
                 FEException);
    // Global data (the previous or lagged value of a multiplier) is a
    // prescribed global field: no unknown, and not a multiplier.
    const auto data = sys.addField(FieldSpec{.name = "d", .space = r1, .source_kind = FieldSourceKind::PrescribedData});
    EXPECT_EQ(sys.fieldRecord(data).scope, FieldScope::Global);
    EXPECT_FALSE(sys.fieldParticipatesInUnknownVector(data));
    EXPECT_THROW((void)sys.addField(FieldSpec{.name = "e",
                                              .space = r1,
                                              .source_kind = FieldSourceKind::DerivedFromUnknown}),
                 FEException);

    FESystem plain(mesh);
    (void)plain.addField(FieldSpec{.name = "u", .space = h1});
    (void)plain.addField(FieldSpec{.name = "d", .space = r1, .source_kind = FieldSourceKind::PrescribedData});
    EXPECT_FALSE(plain.hasGlobalFields());
}

TEST(GlobalField, DofsFollowTheFieldDofsAndCoupleToEveryCell)
{
    auto problem = buildMeanConstrainedPoisson(4, 2, 0.5, 1, 1.0, {.point_term = false});
    auto& sys = *problem.system;

    const auto n_u = sys.fieldDofHandler(problem.u).getNumDofs();
    EXPECT_EQ(n_u, 15);
    EXPECT_EQ(sys.fieldDofHandler(problem.lambda).getNumDofs(), 1);
    EXPECT_EQ(sys.fieldDofOffset(problem.lambda), n_u);
    EXPECT_EQ(sys.dofHandler().getNumDofs(), n_u + 1);

    const auto lam = sys.fieldDofOffset(problem.lambda);
    const auto& map = sys.dofHandler().getDofMap();
    EXPECT_TRUE(map.isOwnedDof(lam));
    for (GlobalIndex cell = 0; cell < sys.meshAccess().numCells(); ++cell) {
        const auto dofs = map.getCellDofs(cell);
        EXPECT_EQ(std::count(dofs.begin(), dofs.end(), lam), 1) << "cell " << cell;
    }

    // The global DOF has no mesh entity.
    const auto* entities = sys.dofHandler().getEntityDofMap();
    ASSERT_NE(entities, nullptr);
    EXPECT_FALSE(entities->getDofEntity(lam).has_value());

    // The row and the column of lambda are dense over u (the lambda-lambda
    // entry is structural: every cell lists the DOF).
    const auto& pattern = sys.sparsity("poisson");
    for (const auto dof : fieldDofs(sys, problem.u)) {
        EXPECT_TRUE(pattern.hasEntry(lam, dof)) << dof;
        EXPECT_TRUE(pattern.hasEntry(dof, lam)) << dof;
    }
    EXPECT_EQ(pattern.getRowNnz(lam), n_u + 1);

    // The rows of the global test function use the highest field's rule.
    EXPECT_EQ(problem.r1->quadratureOrder(), problem.u_space->element().quadrature()->order());
    EXPECT_TRUE(problem.r1->hasBoundQuadrature(ElementType::Quad4));
}

TEST(GlobalField, ColoredAssemblyIsRefused)
{
    auto mesh = buildGrid(2, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("op");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    (void)installFormulation(sys, "op", {u_id, lam_id},
                             (forms::inner(forms::grad(u), forms::grad(v)) + lam * v).dx() + (mu * u).dx());
    SetupOptions options;
    options.assembly_options.use_coloring = true;
    EXPECT_THROW(sys.setup(options), FEException);
}

TEST(GlobalField, FieldBindingChecksTheScope)
{
    auto mesh = buildGrid(2, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    FESystem sys(mesh);
    FieldBinding fields(sys, "Test::registerOn");
    const auto lam = fields.global("lambda", "multiplier");
    EXPECT_EQ(sys.fieldRecord(lam).scope, FieldScope::Global);
    EXPECT_EQ(sys.fieldRecord(lam).space->space_type(), spaces::SpaceType::Global);
    // The registered global field is reused, by global() or by its spec.
    EXPECT_EQ(fields.global("lambda", "multiplier"), lam);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    EXPECT_EQ(fields.unknown(FieldSpec{.name = "lambda", .space = r1, .scope = FieldScope::Global}, "multiplier"),
              lam);
    // A volume field of that name is not a global field, and the reverse; the
    // scope is named before the components and the space, which differ too.
    const auto message = [](const auto& bind) {
        try {
            bind();
        } catch (const std::invalid_argument& e) {
            return std::string(e.what());
        }
        return std::string("no exception");
    };
    const auto u = fields.unknown(FieldSpec{.name = "u", .space = h1}, "unknown");
    EXPECT_EQ(message([&] { (void)fields.global("u", "multiplier"); }),
              "Test::registerOn multiplier: existing field 'u' is a volume field, expected a global field");
    EXPECT_EQ(message([&] { (void)fields.unknown(FieldSpec{.name = "lambda", .space = h1}, "unknown"); }),
              "Test::registerOn unknown: existing field 'lambda' is a global field, expected a volume field");
    auto velocity_space = std::make_shared<spaces::ProductSpace>(h1, 2);
    (void)fields.unknown(FieldSpec{.name = "w", .space = velocity_space, .components = 2}, "velocity");
    EXPECT_EQ(message([&] { (void)fields.global("w", "multiplier"); }),
              "Test::registerOn multiplier: existing field 'w' is a volume field, expected a global field");
    EXPECT_EQ(fields.unknown(FieldSpec{.name = "u", .space = h1}, "unknown"), u);
    // The same space with another scope is another field.
    try {
        (void)fields.unknown(
            FieldSpec{.name = "u", .space = h1, .scope = FieldScope::InterfaceFace, .interface_marker = 3},
            "trace");
        ADD_FAILURE() << "a volume field was reused as an interface field";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("is a volume field, expected an interface field on marker 3"),
                  std::string::npos)
            << e.what();
    }
}

TEST(GlobalField, LoweringIsInMatrixByDefaultAndRequestsMustAgree)
{
    {
        auto problem = buildMeanConstrainedPoisson(4, 1, 0.5, 1, 1.0);
        EXPECT_EQ(problem.system->multiplierLowering(), MultiplierLowering::InMatrix);
        EXPECT_FALSE(problem.system->hasBorderedGlobalFields());
    }
    {
        auto problem = buildMeanConstrainedPoisson(4, 1, 0.5, 1, 1.0,
                                                   BuildOptions{.lowering = MultiplierLowering::Bordered});
        EXPECT_EQ(problem.system->multiplierLowering(), MultiplierLowering::Bordered);
        EXPECT_TRUE(problem.system->hasBorderedGlobalFields());
    }
    auto mesh = buildGrid(2, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    FormulationBuilder F(sys, "op", FormInstallOptions{});
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    F.multiplierLowering(MultiplierLowering::Bordered);
    (void)F.install({u_id, lam_id}, (forms::inner(forms::grad(u), forms::grad(v)) + lam * v).dx() + (mu * u).dx());
    // A second, different request is refused; the same one is accepted.
    EXPECT_NO_THROW(sys.requestMultiplierLowering(MultiplierLowering::Bordered, "other"));
    EXPECT_THROW(sys.requestMultiplierLowering(MultiplierLowering::InMatrix, "other"), FEException);
    // Options that contradict the request are refused at setup.
    SetupOptions options;
    options.multiplier_lowering = MultiplierLowering::InMatrix;
    const auto conflict = feMessage([&] { sys.setup(options); });
    EXPECT_NE(conflict.find("asks for Bordered"), std::string::npos) << conflict;
}

TEST(GlobalField, AConstrainedMultiplierIsRefused)
{
    auto mesh = buildGrid(3, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("op");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    (void)installFormulation(sys, "op", {u_id, lam_id},
                             (forms::inner(forms::grad(u), forms::grad(v)) + lam * v).dx() + (mu * u).dx());
    // The multiplier's DOF follows u's 8 DOFs.
    sys.addConstraint(std::make_unique<constraints::DirichletBC>(std::vector<GlobalIndex>{8}, 0.0));
    const auto message = feMessage([&] { sys.setup(); });
    EXPECT_NE(message.find("the DOF of the global field 'lambda' is constrained"), std::string::npos) << message;
}

TEST(GlobalField, AMultiplierAndAnEssentialConditionOnTheSameDofsAreRefused)
{
    // One Q1 cell: every DOF of u is on a Dirichlet boundary, so the mean
    // constraint has nothing left to act on.
    auto mesh = buildGrid(1, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("op");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    (void)installFormulation(sys, "op", {u_id, lam_id},
                             (forms::inner(forms::grad(u), forms::grad(v)) - lam * v).dx() - (mu * u).dx() +
                                 (mu * FormExpr::constant(1.0)).dGlobal());
    const std::array<forms::bc::StrongDirichlet, 2> bcs{
        forms::bc::strongDirichlet(u_id, kLeft, FormExpr::constant(0.0), "u"),
        forms::bc::strongDirichlet(u_id, kRight, FormExpr::constant(0.0), "u")};
    installStrongDirichlet(sys, std::span<const forms::bc::StrongDirichlet>(bcs));
    const auto message = feMessage([&] { sys.setup(); });
    EXPECT_NE(message.find("every DOF the row of the multiplier 'lambda' couples to"), std::string::npos)
        << message;
}

TEST(GlobalField, AMultiplierNeedsItsRowAndItsColumn)
{
    auto mesh = buildGrid(2, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("op");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    const auto no_row = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, lam_id},
                                 (forms::inner(forms::grad(u), forms::grad(v)) + lam * v).dx());
    });
    EXPECT_NE(no_row.find("the global field 'lambda' has no row"), std::string::npos) << no_row;
    const auto no_column = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, lam_id},
                                 (forms::inner(forms::grad(u), forms::grad(v))).dx() + (mu * u).dx());
    });
    EXPECT_NE(no_column.find("the global field 'lambda' enters no row"), std::string::npos) << no_column;

    // Its own row counts: a multiplier fixed by its own row alone (here
    // lambda = 0 next to mean(u) = 0) has a column, and is installed.
    FESystem own(mesh);
    const auto w_id = own.addField(FieldSpec{.name = "u", .space = h1});
    const auto nu_id = own.addField(FieldSpec{.name = "lambda", .space = r1});
    own.addOperator("op");
    const auto w = forms::StateField(w_id, *h1, "u");
    const auto z = forms::TestField(w_id, *h1, "v");
    const auto nu = forms::StateField(nu_id, *r1, "lambda");
    const auto eta = forms::TestField(nu_id, *r1, "mu");
    const auto own_row = feMessage([&] {
        (void)installFormulation(own, "op", {w_id, nu_id},
                                 (forms::inner(forms::grad(w), forms::grad(z))).dx() + (eta * w).dx() +
                                     (nu * eta).dGlobal());
    });
    EXPECT_TRUE(own_row.empty()) << own_row;
}

// ---------------------------------------------------------------------------
// Installation of a global row
// ---------------------------------------------------------------------------

TEST(GlobalRow, IsLoweredToAGlobalKernelAndMatrixOnlyElementKernels)
{
    auto problem = buildMeanConstrainedPoisson(4, 1, 0.5, 1, 1.0);
    const auto lines = kernelManifestLines(*problem.system);
    std::string manifest;
    for (const auto& line : lines) {
        manifest += line + "\n";
    }
    EXPECT_NE(manifest.find("GlobalRowKernel"), std::string::npos) << manifest;
}

TEST(GlobalRow, ResidualEntryIsTheExactMeasuredFormPlusThePointTerms)
{
    const Real c = 0.75;
    const Real height = 0.5;
    auto problem = buildMeanConstrainedPoisson(6, 2, height, 1, c);
    auto& sys = *problem.system;
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    const auto lam = static_cast<std::size_t>(sys.fieldDofOffset(problem.lambda));

    std::vector<Real> state(n);
    for (std::size_t i = 0; i < n; ++i) {
        state[i] = std::sin(0.7 * static_cast<Real>(i) + 0.3);
    }
    sys.constraints().distribute(state);
    const auto assembled = assembleAt(sys, state);

    // The entry: -(integral of u) + c |Omega|, the integral evaluated exactly.
    SystemStateView view;
    view.u = state;
    const auto u = forms::StateField(problem.u, *problem.u_space, "u");
    const std::array<FormExpr, 1> forms{(-u).dx()};
    const auto integral = evaluateFunctionalForms(sys, forms, view, CollectiveCommunicator{});
    EXPECT_EQ(assembled.vector[lam], integral.front().value + c * height);

    // The row is linear in u: its Jacobian row reproduces the residual change.
    std::vector<Real> direction(n, 0.0);
    for (std::size_t i = 0; i < lam; ++i) {
        direction[i] = std::cos(1.3 * static_cast<Real>(i));
    }
    sys.constraints().distributeHomogeneous(direction);
    auto shifted = state;
    for (std::size_t i = 0; i < n; ++i) {
        shifted[i] += direction[i];
    }
    const auto assembled_shifted = assembleAt(sys, shifted, /*want_matrix=*/false);
    Real predicted = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        predicted += assembled.matrix[lam * n + j] * direction[j];
    }
    EXPECT_NEAR(assembled_shifted.vector[lam] - assembled.vector[lam], predicted, 1e-13);
    EXPECT_EQ(assembled.matrix[lam * n + lam], 0.0);
}

TEST(GlobalRow, ThreadedAssemblyEqualsSerialAssembly)
{
    auto serial = buildMeanConstrainedPoisson(8, 3, 0.5, 2, 0.75);
    auto threaded = buildMeanConstrainedPoisson(8, 3, 0.5, 2, 0.75, {.threads = 4});
    const auto n = static_cast<std::size_t>(serial.system->dofHandler().getNumDofs());
    std::vector<Real> state(n);
    for (std::size_t i = 0; i < n; ++i) {
        state[i] = std::cos(0.41 * static_cast<Real>(i));
    }
    serial.system->constraints().distribute(state);
    const auto one = assembleAt(*serial.system, state);
    const auto four = assembleAt(*threaded.system, state);
    EXPECT_EQ(one.vector, four.vector);
    EXPECT_EQ(one.matrix, four.matrix);
}

TEST(GlobalRow, PointTermsWithTheMultiplierGiveTheDBlock)
{
    auto mesh = buildGrid(3, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("poisson");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    const Real eps = 0.25;
    const auto residual = (forms::inner(forms::grad(u), forms::grad(v)) - lam * v).dx() -
                          (mu * u).dx() - (FormExpr::constant(eps) * lam * lam * mu).dGlobal() +
                          (FormExpr::constant(2.0) * mu).dGlobal();
    (void)installFormulation(sys, "poisson", {u_id, lam_id}, residual);
    sys.setup();

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    const auto row = static_cast<std::size_t>(sys.fieldDofOffset(lam_id));
    EXPECT_TRUE(sys.sparsity("poisson").hasEntry(static_cast<GlobalIndex>(row),
                                                 static_cast<GlobalIndex>(row)));
    std::vector<Real> state(n, 0.0);
    state[row] = 3.0;
    const auto assembled = assembleAt(sys, state);
    EXPECT_DOUBLE_EQ(assembled.vector[row], -eps * 9.0 + 2.0);
    EXPECT_DOUBLE_EQ(assembled.matrix[row * n + row], -2.0 * eps * 3.0);
}

TEST(GlobalRow, PointTermsHoldOnlyGlobalSymbols)
{
    auto mesh = buildGrid(2, 1, 1.0, 1.0, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("op");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    const auto base = (forms::inner(forms::grad(u), forms::grad(v)) + lam * v).dx() + (mu * u).dx();

    // A field that is not global inside dGlobal.
    const auto volume_field = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, lam_id}, base + (mu * u).dGlobal());
    });
    EXPECT_NE(volume_field.find("a field that is not global"), std::string::npos) << volume_field;
    // A spatial terminal inside dGlobal.
    const auto spatial = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, lam_id},
                                 base + (mu * forms::component(FormExpr::coordinate(), 0)).dGlobal());
    });
    EXPECT_NE(spatial.find("spatial or unsupported"), std::string::npos) << spatial;
    // A dGlobal term in the row of a volume field.
    const auto volume_row = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, lam_id}, base + (lam * v).dGlobal());
    });
    EXPECT_NE(volume_row.find("tests field 'u'"), std::string::npos) << volume_row;
    // dGlobal nested inside another node.
    const auto nested = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, lam_id},
                                 base + FormExpr::constant(2.0) * (mu * lam).dGlobal());
    });
    EXPECT_NE(nested.find("must be a term of the residual's sum"), std::string::npos) << nested;
    // The row of a global field through the one-block installer.
    const auto one_block = feMessage([&] {
        (void)installResidualForm(sys, "op", lam_id, u_id, (mu * u).dx());
    });
    EXPECT_NE(one_block.find("installed by installFormulation"), std::string::npos) << one_block;
}

// ---------------------------------------------------------------------------
// G1: mean-constrained Poisson
// ---------------------------------------------------------------------------

TEST(GlobalMultiplierG1, QuadraticElementsAreExact)
{
    const Real c = 1.5;
    const Real height = 0.5;
    auto problem = buildMeanConstrainedPoisson(4, 1, height, 2, c);
    auto& sys = *problem.system;
    const auto solution = solveFromZero(sys);
    const auto lam = static_cast<std::size_t>(sys.fieldDofOffset(problem.lambda));
    EXPECT_NEAR(solution[lam], 12.0 * c, 1e-11 * 12.0 * c);

    SystemStateView state;
    state.u = solution;
    for (const Real x : {0.1, 0.3, 0.5, 0.77, 0.95}) {
        for (const Real y : {0.05, 0.25, 0.45}) {
            const auto value = sys.evaluateFieldAtPoint(problem.u, state, {x, y, 0.0});
            ASSERT_TRUE(value.has_value()) << x << "," << y;
            EXPECT_NEAR((*value)[0], 6.0 * c * x * (1.0 - x), 1e-11) << x << "," << y;
        }
    }
}

TEST(GlobalMultiplierG1, BilinearElementsConvergeAtSecondOrder)
{
    const Real c = 1.5;
    const Real height = 0.5;
    std::vector<Real> errors;
    for (const int nx : {4, 8, 16, 32}) {
        auto problem = buildMeanConstrainedPoisson(nx, 1, height, 1, c);
        auto& sys = *problem.system;
        const auto solution = solveFromZero(sys);
        const Real lambda_h = solution[static_cast<std::size_t>(sys.fieldDofOffset(problem.lambda))];
        // Exact nodal values, trapezoidal mean: lambda_h = 12c / (1 - h^2).
        const Real h = 1.0 / static_cast<Real>(nx);
        EXPECT_NEAR(lambda_h, 12.0 * c / (1.0 - h * h), 1e-11 * 12.0 * c) << "nx=" << nx;
        errors.push_back(std::abs(lambda_h - 12.0 * c));
    }
    for (std::size_t i = 1; i < errors.size(); ++i) {
        const Real rate = std::log2(errors[i - 1] / errors[i]);
        EXPECT_NEAR(rate, 2.0, 0.1) << "level " << i;
    }
}

// ---------------------------------------------------------------------------
// G2: pure Neumann, mean zero
// ---------------------------------------------------------------------------

namespace {

/// One Newton step from 0, the constraints' slaves filled in from their masters.
std::vector<Real> solveConstrainedFromZero(FESystem& sys, const OperatorTag& op = "poisson")
{
    auto solution = solveFromZero(sys, op);
    sys.constraints().distribute(solution);
    return solution;
}

} // namespace

TEST(GlobalMultiplierG1, TheStationarityOfTheLagrangianIsTheMeanConstrainedResidual)
{
    // L = 1/2 |grad u|^2 dx - lambda u dx + lambda c |Omega| dGlobal: its
    // derivative in (u, lambda) along (v, mu) is the residual of
    // buildMeanConstrainedPoisson.
    const Real c = 0.75;
    const Real height = 0.5;
    auto expected = buildMeanConstrainedPoisson(4, 2, height, 1, c);

    MeanConstrainedPoisson derived;
    derived.mesh = buildGrid(4, 2, Real(1.0), height, 1);
    derived.u_space = quadSpace(1);
    derived.r1 = std::make_shared<spaces::GlobalSpace>(1);
    derived.system = std::make_unique<FESystem>(derived.mesh);
    auto& sys = *derived.system;
    FieldBinding fields(sys, "test");
    const auto U = fields.unknownSymbols(FieldSpec{.name = "u", .space = derived.u_space}, "u", "u", "v");
    const auto Lambda = fields.unknownSymbols(
        FieldSpec{.name = "lambda", .space = derived.r1, .scope = FieldScope::Global}, "lambda", "lambda", "mu");
    sys.addOperator("poisson");
    const auto lagrangian = (0.5 * forms::inner(forms::grad(U.state), forms::grad(U.state)) - Lambda.state * U.state).dx() +
                            (Lambda.state * FormExpr::constant(c * height)).dGlobal();
    (void)installFormulation(sys, "poisson", {U.id, Lambda.id}, derivative(lagrangian, {U, Lambda}));
    const std::array<forms::bc::StrongDirichlet, 2> bcs{
        forms::bc::strongDirichlet(U.id, kLeft, FormExpr::constant(0.0), "u"),
        forms::bc::strongDirichlet(U.id, kRight, FormExpr::constant(0.0), "u")};
    installStrongDirichlet(sys, std::span<const forms::bc::StrongDirichlet>(bcs));
    sys.setup();

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    ASSERT_EQ(n, static_cast<std::size_t>(expected.system->dofHandler().getNumDofs()));
    std::vector<Real> state(n);
    for (std::size_t i = 0; i < n; ++i) {
        state[i] = std::sin(0.7 * static_cast<Real>(i) + 0.3);
    }
    sys.constraints().distribute(state);
    const auto a = assembleAt(sys, state);
    const auto b = assembleAt(*expected.system, state);
    for (std::size_t i = 0; i < a.vector.size(); ++i) {
        EXPECT_NEAR(a.vector[i], b.vector[i], 1e-12) << "row " << i;
    }
    for (std::size_t i = 0; i < a.matrix.size(); ++i) {
        EXPECT_NEAR(a.matrix[i], b.matrix[i], 1e-12) << "entry " << i;
    }
}

TEST(GlobalMultiplierG1, TheRateOfAQuadraticPotentialIsTwiceItsValue)
{
    // D = 1/2 k |grad u|^2: derivative(D, U, u) = k |grad u|^2 = 2 D, and its
    // value is the exact rank-independent sum of the functional evaluator.
    auto problem = buildMeanConstrainedPoisson(4, 2, 0.5, 1, 1.0);
    auto& sys = *problem.system;
    const BoundUnknown U{problem.u, forms::StateField(problem.u, *problem.u_space, "u"),
                         forms::TestField(problem.u, *problem.u_space, "v")};
    const auto potential = (0.5 * 3.0 * forms::inner(forms::grad(U.state), forms::grad(U.state))).dx();
    const auto rate = derivative(potential, U, U.state);
    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> state(n);
    for (std::size_t i = 0; i < n; ++i) {
        state[i] = std::cos(0.4 * static_cast<Real>(i));
    }
    SystemStateView view;
    view.u = state;
    const std::array<FormExpr, 2> forms{potential, rate};
    const auto values = evaluateFunctionalForms(sys, forms, view, CollectiveCommunicator{});
    EXPECT_NEAR(values[1].value, 2.0 * values[0].value, 1e-13 * std::abs(values[0].value));
}

TEST(GlobalMultiplierG2, TheRowOfUMinusItsFrozenCopyFixesTheConstantOfU)
{
    // The row (mu (u - frozen(u))).dx() is zero, and its Jacobian is that of
    // (mu u).dx(): the frozen copy is data.  It fixes the constant of u as
    // (mu u).dx() does, and no gauge is added for u.
    const auto f = FormExpr::constant(1.0);
    for (const bool frozen_copy : {false, true}) {
        SCOPED_TRACE(frozen_copy ? "(mu (u - frozen(u))).dx()" : "(mu u).dx()");
        auto h1 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        auto r1 = std::make_shared<spaces::GlobalSpace>(1);
        FESystem sys(buildTriangleGrid(4));
        const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
        const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
        sys.addOperator("poisson");
        const auto u = forms::StateField(u_id, *h1, "u");
        const auto v = forms::TestField(u_id, *h1, "v");
        const auto lam = forms::StateField(lam_id, *r1, "lambda");
        const auto mu = forms::TestField(lam_id, *r1, "mu");
        const auto mean = frozen_copy ? u - forms::frozen(u) : u;
        (void)installFormulation(sys, "poisson", {u_id, lam_id},
                                 (forms::inner(forms::grad(u), forms::grad(v)) - f * v - lam * v).dx() -
                                     (mu * mean).dx());
        sys.setup();
        bool anchored_by_row = false;
        for (const auto& evidence : sys.gaugeRegistry().anchoring()) {
            anchored_by_row = anchored_by_row ||
                              (evidence.field == u_id &&
                               evidence.source.find("multiplier 'lambda': its row fixes the constant") !=
                                   std::string::npos);
        }
        EXPECT_TRUE(anchored_by_row);
        EXPECT_EQ(sys.constraints().numConstraints(), 0) << "no gauge for u";
    }
}

TEST(GlobalMultiplierG2, MeanZeroMultiplierMatchesTheAutomaticGauge)
{
    // u = cos(pi x) cos(pi y) on the unit square: -Delta u = 2 pi^2 u with
    // natural boundaries and mean zero.  The multiplier's row fixes the
    // constant of u, so the gauge adds nothing for u, and u_h equals the
    // solution under the automatic weighted mean-zero gauge (on P1 triangles
    // its weights are the integrals of the basis functions); lambda_h is the
    // mean of the discrete load and goes to 0.
    constexpr Real pi = 3.14159265358979323846;
    const auto f = FormExpr::coefficient("f", [](Real x, Real y, Real) {
        return 2.0 * pi * pi * std::cos(pi * x) * std::cos(pi * y);
    });
    std::vector<Real> lambdas;
    for (const int n : {4, 8, 16}) {
        auto h1 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        auto r1 = std::make_shared<spaces::GlobalSpace>(1);

        FESystem with_multiplier(buildTriangleGrid(n));
        const auto u_id = with_multiplier.addField(FieldSpec{.name = "u", .space = h1});
        const auto lam_id = with_multiplier.addField(FieldSpec{.name = "lambda", .space = r1});
        with_multiplier.addOperator("poisson");
        const auto u = forms::StateField(u_id, *h1, "u");
        const auto v = forms::TestField(u_id, *h1, "v");
        const auto lam = forms::StateField(lam_id, *r1, "lambda");
        const auto mu = forms::TestField(lam_id, *r1, "mu");
        (void)installFormulation(with_multiplier, "poisson", {u_id, lam_id},
                                 (forms::inner(forms::grad(u), forms::grad(v)) - f * v - lam * v).dx() -
                                     (mu * u).dx());
        with_multiplier.setup();
        EXPECT_EQ(with_multiplier.constraints().numConstraints(), 0) << "no gauge for u or lambda";
        const auto* registry = with_multiplier.gaugeRegistryIfPresent();
        if (registry != nullptr) {
            for (const auto& candidate : registry->candidates()) {
                EXPECT_NE(candidate.field, lam_id) << "a multiplier is never a gauge candidate";
            }
            for (const auto& mode : registry->resolvedModes()) {
                if (mode.candidate.field == u_id) {
                    EXPECT_EQ(mode.status, gauge::GaugeStatus::Anchored);
                    EXPECT_EQ(mode.policy, gauge::EnforcementPolicy::None);
                }
            }
        }

        FESystem gauged(buildTriangleGrid(n));
        const auto w_id = gauged.addField(FieldSpec{.name = "u", .space = h1});
        gauged.addOperator("poisson");
        const auto w = forms::StateField(w_id, *h1, "u");
        const auto z = forms::TestField(w_id, *h1, "v");
        (void)installFormulation(gauged, "poisson", {w_id},
                                 (forms::inner(forms::grad(w), forms::grad(z)) - f * z).dx());
        gauged.setup();
        EXPECT_GT(gauged.constraints().numConstraints(), 0) << "the automatic gauge fixes u";

        const auto multiplier_solution = solveFromZero(with_multiplier);
        const auto gauged_solution = solveConstrainedFromZero(gauged);
        const auto n_u = static_cast<std::size_t>(with_multiplier.fieldDofHandler(u_id).getNumDofs());
        ASSERT_EQ(gauged_solution.size(), n_u);
        Real scale = 0.0;
        for (std::size_t i = 0; i < n_u; ++i) {
            scale = std::max(scale, std::abs(gauged_solution[i]));
        }
        for (std::size_t i = 0; i < n_u; ++i) {
            EXPECT_NEAR(multiplier_solution[i], gauged_solution[i], 1e-10 * scale) << "n=" << n << " dof " << i;
        }
        lambdas.push_back(std::abs(multiplier_solution[n_u]));
    }
    // lambda_h -> 0 (the discrete load's mean, O(h^2)).
    EXPECT_LT(lambdas[1], lambdas[0]);
    EXPECT_LT(lambdas[2], lambdas[1]);
    EXPECT_LT(lambdas[2], 0.05);
}

// ---------------------------------------------------------------------------
// G3: Taylor-Hood Stokes with a mean-zero pressure multiplier
// ---------------------------------------------------------------------------

namespace {

struct StokesSystem {
    std::unique_ptr<FESystem> system;
    FieldId u{INVALID_FIELD_ID};
    FieldId p{INVALID_FIELD_ID};
    FieldId lambda{INVALID_FIELD_ID};
};

/**
 * P2/P1 Stokes on the unit square with u = 0 on the boundary and the forcing of
 * u = curl(sin^2(pi x) sin^2(pi y)), p = cos(pi x) cos(pi y):
 * (grad u : grad v - p div v - q div u - f . v) dx, plus, with the multiplier,
 * (lambda q) dx + (mu p) dx (mean-zero pressure).  Without the multiplier no
 * boundary is natural for u, so nothing anchors the pressure constant and the
 * automatic gauge fixes it.
 */
StokesSystem buildStokes(int n, bool multiplier, MultiplierLowering lowering = MultiplierLowering::Auto)
{
    constexpr Real pi = 3.14159265358979323846;
    StokesSystem out;
    auto p2 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 2);
    auto velocity_space = std::make_shared<spaces::ProductSpace>(p2, 2);
    auto pressure_space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    out.system = std::make_unique<FESystem>(buildTriangleGrid(n));
    auto& sys = *out.system;
    out.u = sys.addField(FieldSpec{.name = "u", .space = velocity_space, .components = 2});
    out.p = sys.addField(FieldSpec{.name = "p", .space = pressure_space});
    if (multiplier) {
        out.lambda = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    }
    sys.addOperator("stokes");
    const auto f = FormExpr::coefficient("f", [](Real x, Real y, Real) {
        const Real two_pi_cubed = 2.0 * pi * pi * pi;
        return std::array<Real, 3>{
            -two_pi_cubed * std::sin(2.0 * pi * y) * (2.0 * std::cos(2.0 * pi * x) - 1.0) -
                pi * std::sin(pi * x) * std::cos(pi * y),
            two_pi_cubed * std::sin(2.0 * pi * x) * (2.0 * std::cos(2.0 * pi * y) - 1.0) -
                pi * std::cos(pi * x) * std::sin(pi * y),
            0.0};
    });
    const auto u = forms::StateField(out.u, *velocity_space, "u");
    const auto v = forms::TestField(out.u, *velocity_space, "v");
    const auto p = forms::StateField(out.p, *pressure_space, "p");
    const auto q = forms::TestField(out.p, *pressure_space, "q");
    auto residual = (forms::inner(forms::grad(u), forms::grad(v)) - p * forms::div(v) - forms::inner(f, v)).dx() -
                    (q * forms::div(u)).dx();
    if (multiplier) {
        const auto lam = forms::StateField(out.lambda, *r1, "lambda");
        const auto mu = forms::TestField(out.lambda, *r1, "mu");
        residual = residual + (lam * q).dx() + (mu * p).dx();
        (void)installFormulation(sys, "stokes", {out.u, out.p, out.lambda}, residual);
    } else {
        (void)installFormulation(sys, "stokes", {out.u, out.p}, residual);
    }
    std::vector<forms::bc::StrongDirichlet> bcs;
    for (const int marker : {kLeft, kRight, kBottom, kTop}) {
        for (const int component : {0, 1}) {
            bcs.push_back(forms::bc::strongDirichlet(out.u, marker, FormExpr::constant(0.0), "u", component));
        }
    }
    installStrongDirichlet(sys, std::span<const forms::bc::StrongDirichlet>(bcs));
    SetupOptions options;
    options.multiplier_lowering = lowering;
    sys.setup(options);
    return out;
}

} // namespace

TEST(GlobalMultiplierG3, MeanZeroPressureMultiplierMatchesTheAutomaticGauge)
{
    for (const int n : {4, 8}) {
        auto with_multiplier = buildStokes(n, /*multiplier=*/true);
        auto gauged = buildStokes(n, /*multiplier=*/false);

        // Without the multiplier the pressure constant is a null mode: the
        // integration-by-parts evidence finds no natural boundary of u, and
        // the automatic gauge fixes p.
        const auto* registry = gauged.system->gaugeRegistryIfPresent();
        ASSERT_NE(registry, nullptr);
        for (const auto& evidence : registry->anchoring()) {
            EXPECT_FALSE(evidence.field == gauged.p && evidence.verdict == gauge::AnchoringVerdict::Anchored)
                << "n=" << n << " " << evidence.source;
        }
        bool p_mode = false;
        for (const auto& mode : registry->resolvedModes()) {
            if (mode.candidate.field == gauged.p) {
                p_mode = true;
                EXPECT_EQ(mode.status, gauge::GaugeStatus::ExactNullspace) << "n=" << n;
                EXPECT_NE(mode.policy, gauge::EnforcementPolicy::None) << "n=" << n;
            }
        }
        EXPECT_TRUE(p_mode) << "n=" << n;

        // The multiplier's row fixes the pressure constant: no constraint on
        // p or lambda.
        auto& sys = *with_multiplier.system;
        const auto p_offset = sys.fieldDofOffset(with_multiplier.p);
        const auto p_count = sys.fieldDofHandler(with_multiplier.p).getNumDofs();
        for (GlobalIndex d = p_offset; d < p_offset + p_count + 1; ++d) {
            EXPECT_FALSE(sys.constraints().isConstrained(d)) << "n=" << n << " dof " << d;
        }
        // The pressure constant is a candidate of the field block (the
        // multiplier's row left out), and the row anchors it.
        const auto* multiplier_registry = sys.gaugeRegistryIfPresent();
        ASSERT_NE(multiplier_registry, nullptr);
        bool p_anchored = false;
        for (const auto& mode : multiplier_registry->resolvedModes()) {
            if (mode.candidate.field == with_multiplier.p) {
                p_anchored = mode.status == gauge::GaugeStatus::Anchored &&
                             mode.policy == gauge::EnforcementPolicy::None;
            }
        }
        EXPECT_TRUE(p_anchored) << "n=" << n;

        const auto a = solveFromZero(sys, "stokes");
        const auto b = solveConstrainedFromZero(*gauged.system, "stokes");
        const auto n_u = static_cast<std::size_t>(sys.fieldDofHandler(with_multiplier.u).getNumDofs());
        const auto n_p = static_cast<std::size_t>(p_count);
        Real velocity_scale = 0.0;
        for (std::size_t i = 0; i < n_u; ++i) {
            velocity_scale = std::max(velocity_scale, std::abs(b[i]));
        }
        for (std::size_t i = 0; i < n_u; ++i) {
            EXPECT_NEAR(a[i], b[i], 1e-10 * velocity_scale) << "n=" << n << " velocity dof " << i;
        }
        // The pressures differ by a constant only.
        Real lowest = std::numeric_limits<Real>::max();
        Real highest = std::numeric_limits<Real>::lowest();
        Real pressure_scale = 0.0;
        for (std::size_t i = n_u; i < n_u + n_p; ++i) {
            lowest = std::min(lowest, a[i] - b[i]);
            highest = std::max(highest, a[i] - b[i]);
            pressure_scale = std::max(pressure_scale, std::abs(a[i]));
        }
        EXPECT_LT(highest - lowest, 1e-9 * pressure_scale) << "n=" << n;
        // The multiplier's pressure has zero integral, and the multiplier is 0:
        // the divergence of a velocity that vanishes on the boundary integrates
        // to 0.
        SystemStateView state;
        state.u = a;
        const auto p = forms::StateField(with_multiplier.p, *sys.fieldRecord(with_multiplier.p).space, "p");
        const std::array<FormExpr, 1> mean{p.dx()};
        const auto integral = evaluateFunctionalForms(sys, mean, state, CollectiveCommunicator{});
        EXPECT_LT(std::abs(integral.front().value), 1e-12 * pressure_scale) << "n=" << n;
        EXPECT_LT(std::abs(a[n_u + n_p]), 1e-10 * pressure_scale) << "n=" << n;
    }
}

// ---------------------------------------------------------------------------
// One cell rule per coupled install
// ---------------------------------------------------------------------------
//
// A coupled install integrates every block with the rule of its highest-order
// field.  With a global field its blocks are assembled one by one (the fused
// cell kernels do not take global rows), and each row took its own test
// element's rule: on Wedge6 P2/P1 the continuity rows (8 points, order 2)
// under-integrated q div u while the momentum rows (27 points) integrated
// p div v, so B_qu was not -B_vp^T (by 4.6e-3 against entries of 2.8e-2).
// Without a global field the fused cell kernels took the rule of the field
// listed first: listing p first integrated the P2 velocity block with the P1
// rule.

namespace {

/// n^3 unit-cube cells on (0,1)^3: Hex8, or each cube split into two Wedge6.
std::shared_ptr<svmp::Mesh> buildBox(svmp::CellFamily family, int n)
{
    std::vector<svmp::real_t> X;
    const auto vertex = [n](int i, int j, int k) {
        return static_cast<svmp::index_t>((k * (n + 1) + j) * (n + 1) + i);
    };
    for (int k = 0; k <= n; ++k) {
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                X.push_back(static_cast<Real>(i) / n);
                X.push_back(static_cast<Real>(j) / n);
                X.push_back(static_cast<Real>(k) / n);
            }
        }
    }
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> conn;
    std::vector<svmp::CellShape> shapes;
    const auto add = [&](std::initializer_list<svmp::index_t> cell) {
        conn.insert(conn.end(), cell.begin(), cell.end());
        offsets.push_back(static_cast<svmp::offset_t>(conn.size()));
        svmp::CellShape shape{};
        shape.family = family;
        shape.num_corners = static_cast<int>(cell.size());
        shape.order = 1;
        shapes.push_back(shape);
    };
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::array<svmp::index_t, 8> c{vertex(i, j, k),         vertex(i + 1, j, k),
                                                     vertex(i + 1, j + 1, k), vertex(i, j + 1, k),
                                                     vertex(i, j, k + 1),     vertex(i + 1, j, k + 1),
                                                     vertex(i + 1, j + 1, k + 1), vertex(i, j + 1, k + 1)};
                if (family == svmp::CellFamily::Hex) {
                    add({c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]});
                } else {
                    add({c[0], c[1], c[2], c[4], c[5], c[6]});
                    add({c[0], c[2], c[3], c[4], c[6], c[7]});
                }
            }
        }
    }
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(/*spatial_dim=*/3, X, offsets, conn, shapes);
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

/// The Stokes Jacobian's velocity and coupling blocks, by field-local DOF.
struct TaylorHoodBlocks {
    std::size_t n_u{0};
    std::size_t n_p{0};
    std::vector<Real> uu; ///< [a * n_u + b]
    std::vector<Real> up; ///< B_vp, [a * n_p + b]
    std::vector<Real> pu; ///< B_qu, [b * n_u + a]
};

/**
 * (grad u : grad v - p div v + q div u) dx on the 2x2x2 box, u P2 and p P1,
 * at u = p = 0; with the multiplier, + (lambda q + mu p) dx.  The fields are
 * installed in the order given.
 */
TaylorHoodBlocks taylorHoodBlocks(svmp::CellFamily family, ElementType type, bool multiplier,
                                  bool pressure_first, bool compiled)
{
    FESystem sys(buildBox(family, 2));
    auto p2 = std::make_shared<spaces::H1Space>(type, 2);
    auto velocity_space = std::make_shared<spaces::ProductSpace>(p2, 3);
    auto pressure_space = std::make_shared<spaces::H1Space>(type, 1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FieldId u_id = INVALID_FIELD_ID;
    FieldId p_id = INVALID_FIELD_ID;
    if (pressure_first) {
        p_id = sys.addField(FieldSpec{.name = "p", .space = pressure_space});
        u_id = sys.addField(FieldSpec{.name = "u", .space = velocity_space, .components = 3});
    } else {
        u_id = sys.addField(FieldSpec{.name = "u", .space = velocity_space, .components = 3});
        p_id = sys.addField(FieldSpec{.name = "p", .space = pressure_space});
    }
    FieldId lambda_id = INVALID_FIELD_ID;
    if (multiplier) {
        lambda_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    }
    sys.addOperator("stokes");
    const auto u = forms::StateField(u_id, *velocity_space, "u");
    const auto v = forms::TestField(u_id, *velocity_space, "v");
    const auto p = forms::StateField(p_id, *pressure_space, "p");
    const auto q = forms::TestField(p_id, *pressure_space, "q");
    auto residual = (forms::inner(forms::grad(u), forms::grad(v)) - p * forms::div(v) + q * forms::div(u)).dx();
    std::vector<FieldId> fields = pressure_first ? std::vector<FieldId>{p_id, u_id} : std::vector<FieldId>{u_id, p_id};
    if (multiplier) {
        const auto lam = forms::StateField(lambda_id, *r1, "lambda");
        const auto mu = forms::TestField(lambda_id, *r1, "mu");
        residual = residual + (lam * q).dx() + (mu * p).dx();
        fields.push_back(lambda_id);
    }
    FormInstallOptions options;
    options.compiler_options.jit.enable = compiled;
    (void)installFormulation(sys, "stokes", std::span<const FieldId>(fields), residual, options);
    sys.setup();

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    const std::vector<Real> zero(n, 0.0);
    const auto assembled = assembleAt(sys, zero, /*want_matrix=*/true, "stokes");
    const auto u0 = static_cast<std::size_t>(sys.fieldDofOffset(u_id));
    const auto p0 = static_cast<std::size_t>(sys.fieldDofOffset(p_id));
    TaylorHoodBlocks out;
    out.n_u = static_cast<std::size_t>(sys.fieldDofHandler(u_id).getNumDofs());
    out.n_p = static_cast<std::size_t>(sys.fieldDofHandler(p_id).getNumDofs());
    const auto at = [&](std::size_t row, std::size_t col) { return assembled.matrix[row * n + col]; };
    for (std::size_t a = 0; a < out.n_u; ++a) {
        for (std::size_t b = 0; b < out.n_u; ++b) {
            out.uu.push_back(at(u0 + a, u0 + b));
        }
        for (std::size_t b = 0; b < out.n_p; ++b) {
            out.up.push_back(at(u0 + a, p0 + b));
        }
    }
    for (std::size_t b = 0; b < out.n_p; ++b) {
        for (std::size_t a = 0; a < out.n_u; ++a) {
            out.pu.push_back(at(p0 + b, u0 + a));
        }
    }
    return out;
}

/// max |B_qu + B_vp^T| and max |B_vp|.
std::pair<Real, Real> transposeDefect(const TaylorHoodBlocks& blocks)
{
    Real defect = 0.0;
    Real scale = 0.0;
    for (std::size_t a = 0; a < blocks.n_u; ++a) {
        for (std::size_t b = 0; b < blocks.n_p; ++b) {
            const Real vp = blocks.up[a * blocks.n_p + b];
            defect = std::max(defect, std::abs(blocks.pu[b * blocks.n_u + a] + vp));
            scale = std::max(scale, std::abs(vp));
        }
    }
    return {defect, scale};
}

} // namespace

TEST(CoupledInstallRule, WedgeTaylorHoodCouplingBlocksAreOppositeTransposes)
{
    std::vector<bool> compiled{false};
    if (svmp::FE::forms::jit::llvmJITEnabled()) {
        compiled.push_back(true);
    }
    for (const bool jit : compiled) {
        for (const bool multiplier : {false, true}) {
            const auto blocks = taylorHoodBlocks(svmp::CellFamily::Wedge, ElementType::Wedge6, multiplier,
                                                 /*pressure_first=*/false, jit);
            const auto [defect, scale] = transposeDefect(blocks);
            ASSERT_GT(scale, 1e-3);
            EXPECT_LE(defect, 1e-14 * scale) << "multiplier " << multiplier << " compiled " << jit;
        }
    }
}

TEST(CoupledInstallRule, VelocityBlockDoesNotDependOnTheFieldOrder)
{
    for (const auto& [family, type] : {std::pair{svmp::CellFamily::Hex, ElementType::Hex8},
                                       std::pair{svmp::CellFamily::Wedge, ElementType::Wedge6}}) {
        const auto u_first = taylorHoodBlocks(family, type, /*multiplier=*/false, /*pressure_first=*/false, false);
        const auto p_first = taylorHoodBlocks(family, type, /*multiplier=*/false, /*pressure_first=*/true, false);
        ASSERT_EQ(u_first.uu.size(), p_first.uu.size());
        Real scale = 0.0;
        Real difference = 0.0;
        for (std::size_t i = 0; i < u_first.uu.size(); ++i) {
            scale = std::max(scale, std::abs(u_first.uu[i]));
            difference = std::max(difference, std::abs(u_first.uu[i] - p_first.uu[i]));
        }
        ASSERT_GT(scale, 0.1);
        EXPECT_LE(difference, 1e-14 * scale) << "cell type " << static_cast<int>(type);
        const auto [defect, coupling_scale] = transposeDefect(p_first);
        EXPECT_LE(defect, 1e-14 * coupling_scale) << "cell type " << static_cast<int>(type);
    }
}

// ---------------------------------------------------------------------------
// The bordered lowering (D54, LM2): global DOFs kept out of the matrix
// ---------------------------------------------------------------------------

namespace {

/// The same state for both lowerings: u_i = sin(0.3 i + 0.2), lambda = 0.7.
std::vector<Real> borderedTestState(std::size_t n_field)
{
    std::vector<Real> u(n_field);
    for (std::size_t i = 0; i < n_field; ++i) {
        u[i] = std::sin(0.3 * static_cast<Real>(i) + 0.2);
    }
    return u;
}

struct NewtonSolution {
    std::vector<Real> u;
    std::vector<Real> lambda;
    bool converged{false};
};

/// A steady Newton solve of @p op from 0 with the Eigen direct solver.
NewtonSolution solveWithNewton(FESystem& sys, FieldId lambda, const OperatorTag& op = "poisson",
                               bool line_search = false)
{
    NewtonSolution out;
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    EXPECT_NE(factory, nullptr);
    if (!factory) {
        return out;
    }
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    direct.preconditioner = backends::PreconditionerType::None;
    direct.rel_tol = 1e-14;
    direct.abs_tol = 1e-14;
    direct.max_iter = 1;
    auto linear = factory->createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<ZeroTimeDerivativeIntegrator>());
    const auto n = sys.dofHandler().getNumDofs();
    auto history = timestepping::TimeHistory::allocate(*factory, n);
    history.setDt(1.0);
    history.setPrevDt(1.0);
    timestepping::NewtonOptions options;
    options.residual_op = op;
    options.jacobian_op = op;
    options.max_iterations = 6;
    options.abs_tolerance = 1e-12;
    options.rel_tolerance = 1e-12;
    options.use_line_search = line_search;
    timestepping::NewtonSolver newton(options);
    timestepping::NewtonWorkspace workspace;
    newton.allocateWorkspace(sys, *factory, workspace);
    const auto report = newton.solveStep(transient, *linear, /*solve_time=*/0.0, history, workspace);
    out.converged = report.converged;
    auto view = history.u().createAssemblyView();
    out.u.resize(static_cast<std::size_t>(n));
    for (GlobalIndex i = 0; i < n; ++i) {
        out.u[static_cast<std::size_t>(i)] = view->getVectorEntry(i);
    }
    SystemStateView state;
    state.u_vector = &history.u();
    state.u = history.uSpan();
    out.lambda = sys.globalFieldValues(lambda, state);
    return out;
}

} // namespace

TEST(GlobalBordered, TheBorderedBlocksAreTheInMatrixRowAndColumn)
{
    for (const int order : {1, 2}) {
        auto in_matrix = buildMeanConstrainedPoisson(4, 2, 0.5, order, 1.5);
        auto bordered = buildMeanConstrainedPoisson(4, 2, 0.5, order, 1.5,
                                                    BuildOptions{.lowering = MultiplierLowering::Bordered});
        auto& sys = *bordered.system;
        const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
        ASSERT_EQ(static_cast<std::size_t>(in_matrix.system->dofHandler().getNumDofs()), n + 1);
        EXPECT_EQ(in_matrix.system->fieldDofOffset(in_matrix.lambda), static_cast<GlobalIndex>(n));
        EXPECT_EQ(sys.fieldDofOffset(bordered.lambda), static_cast<GlobalIndex>(n));
        EXPECT_EQ(sys.numBorderedGlobalDofs(), 1);
        EXPECT_EQ(sys.fieldMap().numFields(), 1u) << "the field map holds the field DOFs only";

        const auto field_state = borderedTestState(n);
        auto full_state = field_state;
        full_state.push_back(0.7);
        const std::array<Real, 1> lambda_value{0.7};
        sys.setBorderedGlobalValues(lambda_value);

        const auto full = assembleAt(*in_matrix.system, full_state);
        const auto split = assembleAt(sys, field_state);
        const auto& bc = sys.borderedCoupling();
        ASSERT_TRUE(bc.active);
        ASSERT_EQ(bc.n_aux, 1);
        ASSERT_EQ(bc.n_field_dofs, n);
        ASSERT_EQ(bc.aux_blocks.size(), 1u);
        EXPECT_EQ(bc.aux_blocks[0].global_field, bordered.lambda);
        // The field block bit for bit: the same element matrices reach the
        // same entries in the same order.  The bordered row and column are
        // the exact sums of the same contributions (rounded once), the
        // matrix holds their sums in assembly order: equal to round-off.
        // The residual entry of the row is one exact functional, bit for bit.
        const auto m = n + 1;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                EXPECT_EQ(split.matrix[i * n + j], full.matrix[i * m + j]) << "order " << order << " K " << i << "," << j;
            }
            EXPECT_DOUBLE_EQ(bc.B[i], full.matrix[i * m + n]) << "order " << order << " B " << i;
            EXPECT_DOUBLE_EQ(bc.Ct[i], full.matrix[n * m + i]) << "order " << order << " Ct " << i;
            EXPECT_EQ(split.vector[i], full.vector[i]) << "order " << order << " r " << i;
        }
        EXPECT_DOUBLE_EQ(bc.D[0], full.matrix[n * m + n]) << "order " << order;
        EXPECT_EQ(bc.g[0], full.vector[n]) << "order " << order;
    }
}

TEST(GlobalBordered, NewtonSolvesTheBorderedSystemAsTheMatrixDoes)
{
    // G1 on Q2: lambda = 12c (exact), and the bordered solve gives the
    // in-matrix solution to round-off.
    constexpr Real c = 1.5;
    auto in_matrix = buildMeanConstrainedPoisson(4, 2, 0.5, 2, c);
    auto bordered = buildMeanConstrainedPoisson(4, 2, 0.5, 2, c,
                                                BuildOptions{.lowering = MultiplierLowering::Bordered});
    const auto a = solveWithNewton(*in_matrix.system, in_matrix.lambda);
    const auto b = solveWithNewton(*bordered.system, bordered.lambda);
    ASSERT_TRUE(a.converged);
    ASSERT_TRUE(b.converged);
    ASSERT_EQ(a.lambda.size(), 1u);
    ASSERT_EQ(b.lambda.size(), 1u);
    EXPECT_NEAR(a.lambda[0], 12.0 * c, 1e-10 * 12.0 * c);
    EXPECT_NEAR(b.lambda[0], a.lambda[0], 1e-10 * std::abs(a.lambda[0]));
    ASSERT_EQ(a.u.size(), b.u.size() + 1);
    Real scale = 0.0;
    for (const auto value : b.u) {
        scale = std::max(scale, std::abs(value));
    }
    for (std::size_t i = 0; i < b.u.size(); ++i) {
        EXPECT_NEAR(b.u[i], a.u[i], 1e-10 * scale) << "dof " << i;
    }
}

TEST(GlobalBordered, AStabilizedMultiplierIsSolvedExactly)
{
    // -(eps lambda mu) dGlobal gives D = -eps, invertible.  Newton solves it
    // with the explicit bordered Schur correction, as for D = 0.
    constexpr Real c = 1.5;
    constexpr Real eps = 0.25;
    for (const int order : {1, 2}) {
        auto in_matrix = buildMeanConstrainedPoisson(4, 2, 0.5, order, c, BuildOptions{.stabilization = eps});
        auto bordered = buildMeanConstrainedPoisson(
            4, 2, 0.5, order, c, BuildOptions{.lowering = MultiplierLowering::Bordered, .stabilization = eps});
        const std::vector<Real> zero(static_cast<std::size_t>(bordered.system->dofHandler().getNumDofs()), 0.0);
        (void)assembleAt(*bordered.system, zero);
        EXPECT_EQ(bordered.system->borderedCoupling().D.at(0), -eps) << "order " << order;
        const auto a = solveWithNewton(*in_matrix.system, in_matrix.lambda);
        const auto b = solveWithNewton(*bordered.system, bordered.lambda);
        ASSERT_TRUE(a.converged);
        ASSERT_TRUE(b.converged);
        EXPECT_NEAR(b.lambda[0], a.lambda[0], 1e-10 * std::abs(a.lambda[0])) << "order " << order;
        Real scale = 0.0;
        for (const auto value : b.u) {
            scale = std::max(scale, std::abs(value));
        }
        for (std::size_t i = 0; i < b.u.size(); ++i) {
            EXPECT_NEAR(b.u[i], a.u[i], 1e-10 * scale) << "order " << order << " dof " << i;
        }
    }
}

TEST(GlobalBordered, LineSearchKeepsTheBorderedValuesConsistent)
{
    // Line search trials restore and re-apply the bordered values through
    // the auxiliary checkpoint.
    constexpr Real c = 1.5;
    auto in_matrix = buildMeanConstrainedPoisson(4, 2, 0.5, 2, c);
    auto bordered = buildMeanConstrainedPoisson(4, 2, 0.5, 2, c,
                                                BuildOptions{.lowering = MultiplierLowering::Bordered});
    const auto a = solveWithNewton(*in_matrix.system, in_matrix.lambda, "poisson", /*line_search=*/true);
    const auto b = solveWithNewton(*bordered.system, bordered.lambda, "poisson", /*line_search=*/true);
    ASSERT_TRUE(a.converged);
    ASSERT_TRUE(b.converged);
    EXPECT_NEAR(b.lambda[0], 12.0 * c, 1e-10 * 12.0 * c);
    EXPECT_NEAR(b.lambda[0], a.lambda[0], 1e-10 * std::abs(a.lambda[0]));
}

TEST(GlobalBordered, TheCheckpointAndTheStepResetCarryTheBorderedValues)
{
    auto problem = buildMeanConstrainedPoisson(4, 1, 0.5, 1, 1.0,
                                               BuildOptions{.lowering = MultiplierLowering::Bordered});
    auto& sys = *problem.system;
    ASSERT_EQ(sys.numBorderedGlobalDofs(), 1);
    EXPECT_EQ(sys.borderedGlobalValues()[0], 0.0) << "setup commits zeros";

    // Checkpoint round trip.
    const std::array<Real, 1> first{2.5};
    sys.setBorderedGlobalValues(first);
    const auto checkpoint = sys.checkpointAuxiliaryState();
    ASSERT_EQ(checkpoint.size(), 1u);
    EXPECT_EQ(checkpoint[0], 2.5);
    const std::array<Real, 1> second{-4.0};
    sys.setBorderedGlobalValues(second);
    sys.restoreAuxiliaryState(checkpoint);
    EXPECT_EQ(sys.borderedGlobalValues()[0], 2.5);
    const std::vector<Real> foreign{1.0, 2.0};
    const auto wrong_size = feMessage([&] { sys.restoreAuxiliaryState(foreign); });
    EXPECT_NE(wrong_size.find("bordered global values"), std::string::npos) << wrong_size;

    // A step that is reset or rolled back restores the committed values.
    sys.commitTimeStep();
    sys.setBorderedGlobalValues(second);
    sys.beginTimeStep(/*reset_auxiliary_state=*/true, /*invalidate_auxiliary_inputs=*/false);
    EXPECT_EQ(sys.borderedGlobalValues()[0], 2.5);
    sys.setBorderedGlobalValues(second);
    sys.rollbackAuxiliaryState();
    EXPECT_EQ(sys.borderedGlobalValues()[0], 2.5);
    sys.setBorderedGlobalValues(second);
    sys.beginTimeStep(/*reset_auxiliary_state=*/false, /*invalidate_auxiliary_inputs=*/false);
    EXPECT_EQ(sys.borderedGlobalValues()[0], -4.0) << "without the reset the values stay";
}

TEST(GlobalBordered, TheExternalStateDynamicRelaxationIsRefused)
{
    auto problem = buildMeanConstrainedPoisson(4, 1, 0.5, 1, 1.0,
                                               BuildOptions{.lowering = MultiplierLowering::Bordered});
    auto& sys = *problem.system;
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_NE(factory, nullptr);
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    direct.preconditioner = backends::PreconditionerType::None;
    auto linear = factory->createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<ZeroTimeDerivativeIntegrator>());
    auto history = timestepping::TimeHistory::allocate(*factory, sys.dofHandler().getNumDofs());
    history.setDt(1.0);
    history.setPrevDt(1.0);
    timestepping::NewtonOptions options;
    options.residual_op = "poisson";
    options.jacobian_op = "poisson";
    options.external_state_fixed_point.enabled = true;
    options.external_state_fixed_point.dynamic_relaxation.enabled = true;
    options.synchronize_state = [](const SystemStateView&, timestepping::NewtonOptions::StateSynchronizationPoint) {};
    timestepping::NewtonSolver newton(options);
    timestepping::NewtonWorkspace workspace;
    newton.allocateWorkspace(sys, *factory, workspace);
    const auto message =
        feMessage([&] { (void)newton.solveStep(transient, *linear, /*solve_time=*/0.0, history, workspace); });
    EXPECT_NE(message.find("dynamic relaxation"), std::string::npos) << message;
}

TEST(GlobalBordered, AGaugeTypeMultiplierIsRefused)
{
    // G2 (pure Neumann, mean zero): the multiplier alone fixes the constant
    // of u, so the field block is singular without it.
    auto h1 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(buildTriangleGrid(4));
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("poisson");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    (void)installFormulation(sys, "poisson", {u_id, lam_id},
                             (forms::inner(forms::grad(u), forms::grad(v)) - lam * v).dx() - (mu * u).dx());
    SetupOptions options;
    options.multiplier_lowering = MultiplierLowering::Bordered;
    const auto g2 = feMessage([&] { sys.setup(options); });
    EXPECT_NE(g2.find("the multiplier 'lambda' is a gauge: its row alone fixes the constant of field 'u'"),
              std::string::npos)
        << g2;
    EXPECT_NE(g2.find("let the automatic gauge fix the constant"), std::string::npos) << g2;
    EXPECT_NE(g2.find("InMatrix"), std::string::npos) << g2;

    // G3 (enclosed Stokes, mean-zero pressure): the same for the pressure.
    const auto g3 = feMessage([] { (void)buildStokes(4, /*multiplier=*/true, MultiplierLowering::Bordered); });
    EXPECT_NE(g3.find("the multiplier 'lambda' is a gauge: its row alone fixes the constant of field 'p'"),
              std::string::npos)
        << g3;
}

TEST(GlobalBordered, ASchemeWithoutBorderedHistoryIsRefused)
{
    auto mesh = buildGrid(4, 1, 1.0, 0.5, 1);
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(mesh);
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto lam_id = sys.addField(FieldSpec{.name = "lambda", .space = r1});
    sys.addOperator("heat");
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto v = forms::TestField(u_id, *h1, "v");
    const auto lam = forms::StateField(lam_id, *r1, "lambda");
    const auto mu = forms::TestField(lam_id, *r1, "mu");
    (void)installFormulation(sys, "heat", {u_id, lam_id},
                             (u.dt(1) * v + forms::inner(forms::grad(u), forms::grad(v)) - lam * v).dx() -
                                 (mu * u).dx() + (mu * FormExpr::constant(0.5)).dGlobal());
    SetupOptions options;
    options.multiplier_lowering = MultiplierLowering::Bordered;
    sys.setup(options);
    ASSERT_TRUE(sys.hasBorderedGlobalFields());

    // The time loop moves the bordered history for Backward Euler, BDF2, the
    // theta method and first-order generalized alpha; a collocation scheme
    // is refused before its first step.
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_NE(factory, nullptr);
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    direct.preconditioner = backends::PreconditionerType::None;
    auto linear = factory->createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<BackwardDifferenceIntegrator>());
    auto history = timestepping::TimeHistory::allocate(*factory, sys.dofHandler().getNumDofs(), 2);
    timestepping::TimeLoopOptions loop_options;
    loop_options.t0 = 0.0;
    loop_options.t_end = 0.1;
    loop_options.dt = 0.05;
    loop_options.scheme = timestepping::SchemeKind::DG1;
    loop_options.newton.residual_op = "heat";
    loop_options.newton.jacobian_op = "heat";
    timestepping::TimeLoop loop(loop_options);
    const auto message = feMessage([&] { (void)loop.run(transient, *factory, *linear, history); });
    EXPECT_NE(message.find("the bordered lowering of global fields supports Backward Euler, BDF2"),
              std::string::npos)
        << message;
}

namespace {

/// C X' + X / R = f(t) twice: on the global field X (a dGlobal row) and on
/// the volume field w (a uniform field, so every DOF follows the scalar ODE).
struct ScalarOde {
    std::unique_ptr<FESystem> system;
    FieldId w{INVALID_FIELD_ID};
    FieldId x{INVALID_FIELD_ID};
};

constexpr Real kCapacitance = 0.8;
constexpr Real kResistance = 0.5;
constexpr Real kInitialValue = 3.0;

/// With @p split_terms the rate and the other terms are separate terms of
/// each row: (C dt(w) v).dx() + ((w/R - f) v).dx() for w, and for X the
/// point term (z C dt(X)).dGlobal() with the measured term (z 2 (X/R - f)).dx()
/// on the strip of area 1/2.  The theta method weights the terms without a
/// time derivative by theta (and 1 - theta at the old state), and the
/// first rates of generalized alpha solve with the rate terms only, term by
/// term, so a row written as one term containing dt() is weighted as a whole.
ScalarOde buildScalarOde(MultiplierLowering lowering = MultiplierLowering::Auto, bool split_terms = false)
{
    ScalarOde out;
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    out.system = std::make_unique<FESystem>(buildGrid(2, 1, 1.0, 0.5, 1));
    auto& sys = *out.system;
    out.w = sys.addField(FieldSpec{.name = "w", .space = h1});
    out.x = sys.addField(FieldSpec{.name = "X", .space = r1});
    sys.addOperator("ode");
    const auto w = forms::StateField(out.w, *h1, "w");
    const auto v = forms::TestField(out.w, *h1, "v");
    const auto x = forms::StateField(out.x, *r1, "X");
    const auto z = forms::TestField(out.x, *r1, "z");
    const auto C = FormExpr::constant(kCapacitance);
    const auto R = FormExpr::constant(kResistance);
    const auto f = FormExpr::constant(2.0) + FormExpr::time() * FormExpr::time().exp();
    const auto volume = split_terms ? (C * w.dt(1) * v).dx() + ((w / R - f) * v).dx()
                                    : ((C * w.dt(1) + w / R - f) * v).dx();
    const auto row = split_terms ? (z * C * x.dt(1)).dGlobal() + (FormExpr::constant(2.0) * z * (x / R - f)).dx()
                                 : (z * (C * x.dt(1) + x / R - f)).dGlobal();
    (void)installFormulation(sys, "ode", {out.w, out.x}, volume + row);
    SetupOptions options;
    options.multiplier_lowering = lowering;
    sys.setup(options);
    return out;
}

/// The values of X and of the first DOF of w after each accepted step;
/// @p extend may add to the callbacks of the time loop.
std::vector<std::array<Real, 2>> runScalarOde(
    timestepping::SchemeKind scheme,
    const std::function<void(ScalarOde&, timestepping::TimeLoopCallbacks&)>& extend = {},
    MultiplierLowering lowering = MultiplierLowering::Auto,
    bool rate_from_pde = true,
    bool split_terms = false,
    std::vector<int>* iterations = nullptr)
{
    std::vector<std::array<Real, 2>> out;
    auto problem = buildScalarOde(lowering, split_terms);
    auto& sys = *problem.system;
    if (sys.hasBorderedGlobalFields()) {
        const std::array<Real, 1> initial{kInitialValue};
        sys.initializeBorderedGlobalState(initial);
    }
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    EXPECT_NE(factory, nullptr);
    if (!factory) {
        return out;
    }
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    direct.preconditioner = backends::PreconditionerType::None;
    direct.rel_tol = 1e-14;
    direct.abs_tol = 1e-14;
    direct.max_iter = 1;
    auto linear = factory->createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<BackwardDifferenceIntegrator>());
    const auto n = sys.dofHandler().getNumDofs();
    auto history = timestepping::TimeHistory::allocate(*factory, n, 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        auto view = history.uPrevK(k).createAssemblyView();
        view->beginAssemblyPhase();
        for (GlobalIndex i = 0; i < n; ++i) {
            view->addVectorEntry(i, kInitialValue, assembly::AddMode::Insert);
        }
        view->finalizeAssembly();
    }
    history.resetCurrentToPrevious();
    const double dt = 0.05;
    history.setPrevDt(dt);

    timestepping::TimeLoopOptions options;
    options.t0 = 0.0;
    options.t_end = 0.5;
    options.dt = dt;
    options.max_steps = 100;
    options.scheme = scheme;
    options.generalized_alpha_rho_inf = 0.5;
    options.initialize_first_order_rate_from_pde = rate_from_pde;
    options.newton.residual_op = "ode";
    options.newton.jacobian_op = "ode";
    options.newton.max_iterations = 4;
    options.newton.abs_tolerance = 1e-12;
    options.newton.rel_tolerance = 0.0;
    timestepping::TimeLoop loop(options);
    timestepping::TimeLoopCallbacks callbacks;
    const auto w_dof = sys.fieldDofOffset(problem.w);
    callbacks.on_nonlinear_done = [&](const timestepping::TimeHistory& h, const timestepping::NewtonReport& report) {
        EXPECT_TRUE(report.converged);
        if (iterations != nullptr) {
            iterations->push_back(report.iterations);
        }
        const auto u = h.uSpan();
        SystemStateView state;
        state.u = u;
        const auto x = sys.globalFieldValues(problem.x, state);
        out.push_back({x.front(), u[static_cast<std::size_t>(w_dof)]});
    };
    if (extend) {
        extend(problem, callbacks);
    }
    const auto report = loop.run(transient, *factory, *linear, history, callbacks);
    EXPECT_TRUE(report.success);
    return out;
}

} // namespace

TEST(GlobalTimeDerivative, AScalarOdeFollowsTheSchemeOfAVolumeField)
{
    for (const auto scheme : {timestepping::SchemeKind::BackwardEuler, timestepping::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(scheme == timestepping::SchemeKind::BackwardEuler ? "backward Euler" : "generalized alpha");
        const auto values = runScalarOde(scheme);
        ASSERT_EQ(values.size(), 10u);
        for (std::size_t step = 0; step < values.size(); ++step) {
            EXPECT_NEAR(values[step][0], values[step][1], 1e-13) << "step " << step;
        }
        // The state moves: the solution is not the initial value.
        EXPECT_GT(std::abs(values.back()[0] - kInitialValue), 0.1);
    }
}

// The view of a converged candidate stage states what the bordered global
// DOFs read as well: inside the candidate-stage callback of the scalar ODE with
// the bordered lowering, the operator assembled with the attempt's integrator at
// CandidateStageStateView of the observation has a field residual and a
// bordered residual (borderedCoupling().g) at the Newton tolerance, under
// backward Euler and generalized alpha.  Under generalized alpha the system's
// bordered values are already the mapped endpoint at the callback, so the same
// assembly with them in place of the observation's stage values does not
// vanish.
TEST(GlobalTimeDerivative, ACandidateStageViewReassemblesTheBorderedStageResidual)
{
    for (const auto scheme : {timestepping::SchemeKind::BackwardEuler, timestepping::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(scheme == timestepping::SchemeKind::BackwardEuler ? "backward Euler" : "generalized alpha");
        std::vector<std::array<Real, 3>> residuals;  // {field, bordered, bordered at the system's values}
        const timestepping::TimeHistory* attempt_history = nullptr;
        timestepping::TimeLoopOptions options;
        options.scheme = scheme;
        options.generalized_alpha_rho_inf = 0.5;
        (void)runScalarOde(
            scheme,
            [&](ScalarOde& problem, timestepping::TimeLoopCallbacks& callbacks) {
                auto& sys = *problem.system;
                ASSERT_TRUE(sys.hasBorderedGlobalFields());
                auto step_start = callbacks.on_step_start;
                callbacks.on_step_start = [&attempt_history, step_start](const timestepping::TimeHistory& h) {
                    attempt_history = &h;
                    if (step_start) {
                        step_start(h);
                    }
                };
                callbacks.on_candidate_stage = [&](const timestepping::CandidateStageObservation& observation) {
                    ASSERT_NE(attempt_history, nullptr);
                    const auto& h = *attempt_history;
                    EXPECT_EQ(observation.bordered_stage_values.size(),
                              static_cast<std::size_t>(sys.numBorderedGlobalDofs()));
                    const auto integration =
                        timestepping::stepIntegrationForStep(options, h.stepIndex(), h.dt(), h.dtPrev());
                    TransientSystem stage(sys, integration.integrator);
                    const timestepping::CandidateStageStateView view(observation, h, sys);
                    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
                    const auto residual = [&](const SystemStateView& state, Real& bordered) {
                        AssemblyRequest req;
                        req.op = "ode";
                        req.want_vector = true;
                        assembly::DenseVectorView out(static_cast<GlobalIndex>(n));
                        out.zero();
                        const auto result = stage.assemble(req, state, nullptr, &out);
                        EXPECT_TRUE(result.success) << result.error_message;
                        Real field = 0.0;
                        for (std::size_t i = 0; i < n; ++i) {
                            field = std::max(field, std::abs(out.data()[i]));
                        }
                        bordered = 0.0;
                        for (const Real g : sys.borderedCoupling().g) {
                            bordered = std::max(bordered, std::abs(g));
                        }
                        return field;
                    };
                    std::array<Real, 3> at{};
                    at[0] = residual(view.view(), at[1]);
                    auto system_values = view.view();
                    system_values.bordered_global_values = {};
                    (void)residual(system_values, at[2]);
                    residuals.push_back(at);
                };
            },
            MultiplierLowering::Bordered);
        ASSERT_EQ(residuals.size(), 10u);
        for (std::size_t k = 0; k < residuals.size(); ++k) {
            SCOPED_TRACE("step " + std::to_string(k));
            EXPECT_LE(residuals[k][0], 1e-11);
            EXPECT_LE(residuals[k][1], 1e-11);
            if (scheme == timestepping::SchemeKind::GeneralizedAlpha) {
                EXPECT_GT(residuals[k][2], 1e-6);
            } else {
                EXPECT_EQ(residuals[k][2], residuals[k][1]);
            }
        }
    }
}

namespace {

/// The comma-separated fields of each line of the file @p path.
std::vector<std::vector<std::string>> readCsv(const std::filesystem::path& path)
{
    std::vector<std::vector<std::string>> rows;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) {
            fields.push_back(field);
        }
        rows.push_back(std::move(fields));
    }
    return rows;
}

[[nodiscard]] Real readReal(const std::string& text)
{
    return std::strtod(text.c_str(), nullptr);
}

} // namespace

TEST(GlobalTimeDerivative, TheScalarHistoryRecordsAGlobalFieldAndAQuantityAfterEachAcceptedStep)
{
    const auto path = std::filesystem::temp_directory_path() /
                      ("svmp_scalar_history_" + std::to_string(::getpid()) + ".csv");
    const auto values = runScalarOde(timestepping::SchemeKind::BackwardEuler,
                                     [&](ScalarOde& problem, timestepping::TimeLoopCallbacks& callbacks) {
        auto& sys = *problem.system;
        post::record(sys, problem.x);
        const auto w = FormExpr::discreteField(problem.w, *sys.fieldRecord(problem.w).space, "w");
        post::record(sys, quantity("w_integral", FunctionalKind::Integral, w.dx()));
        timestepping::StepParticipantList participants;
        participants.add(std::make_shared<post::ScalarHistoryWriter>(sys, path.string(), CollectiveCommunicator{}),
                         timestepping::StepParticipantOrder::AfterBase);
        callbacks = participants.callbacks(std::move(callbacks));
    });
    ASSERT_EQ(values.size(), 10u);

    const auto rows = readCsv(path);
    std::filesystem::remove(path);
    ASSERT_EQ(rows.size(), 11u);
    EXPECT_EQ(rows[0], (std::vector<std::string>{"step", "time", "X", "w_integral"}));
    for (std::size_t k = 0; k < values.size(); ++k) {
        SCOPED_TRACE("step " + std::to_string(k + 1));
        const auto& row = rows[k + 1];
        ASSERT_EQ(row.size(), 4u);
        EXPECT_EQ(row[0], std::to_string(k + 1));
        EXPECT_NEAR(readReal(row[1]), 0.05 * static_cast<Real>(k + 1), 1e-14);
        // Backward Euler: the accepted state is the converged one; the
        // shortest decimal reads back to the same double.
        EXPECT_EQ(readReal(row[2]), values[k][0]);
        // w is uniform on the 1 x 0.5 rectangle.
        EXPECT_NEAR(readReal(row[3]), 0.5 * values[k][1], 1e-13);
    }
}

TEST(GlobalTimeDerivative, AGeneralizedAlphaOutletHistorySamplesTheModelAtTheAppliedStage)
{
    // w obeys C w' + w/R + P_out on the right edge = f(t); its flow through
    // the right edge, Q, drives an RCR circuit C_o X' = Q - (X - Pd)/Rd whose
    // pressure P_out = X + Rp Q loads that edge.  f varies, so Q varies.
    constexpr Real Rp = 0.3;
    constexpr Real Co = 0.2;
    constexpr Real Rd = 1.5;
    constexpr Real Pd = 0.1;
    constexpr Real X0 = 0.4;
    constexpr Real kRhoInf = 0.5;
    auto h1 = quadSpace(1);
    FESystem sys(buildGrid(2, 1, 1.0, 0.5, 1));
    const auto w_id = sys.addField(FieldSpec{.name = "w", .space = h1});
    sys.addOperator("ode");
    const auto w = forms::StateField(w_id, *h1, "w");
    const auto v = forms::TestField(w_id, *h1, "v");
    const auto flow = quantity("flow", FunctionalKind::Integral, w.ds(kRight));
    const auto Q = sys.auxiliaryInput(quantity("", FunctionalKind::Integral, w.ds(kRight)),
                                      AuxiliaryInputUpdateSchedule::EachNonlinearIteration);
    static const auto rcr_model = aux::model("history_rcr", [](ModelFacade& m) {
        auto q = m.input("Q");
        auto X = m.state("X");
        auto [rp, co, rd, pd] = m.params("Rp", "C", "Rd", "Pd");
        m << ddt(X) == (q - (X - pd) / rd) / co;
        m << out("P_out") == X + rp * q;
    });
    const auto rcr = sys.deploy(use(rcr_model)
                                    .name("outlet")
                                    .boundary(kRight)
                                    .monolithic()
                                    .params({{"Rp", Rp}, {"C", Co}, {"Rd", Rd}, {"Pd", Pd}})
                                    .bind("Q", Q)
                                    .initialState({{"X", X0}}));
    post::record(sys, flow);
    post::record(sys, Q, "outlet.Q");
    post::recordAuxiliaryState(sys, rcr, "X");
    post::recordAuxiliaryOutput(sys, rcr, "P_out");
    const auto C = FormExpr::constant(kCapacitance);
    const auto R = FormExpr::constant(kResistance);
    const auto f = FormExpr::constant(2.0) + FormExpr::constant(4.0) * FormExpr::time();
    (void)installFormulation(sys, "ode", {w_id},
                             ((C * w.dt(1) + w / R - f) * v).dx() + (rcr.output("P_out") * v).ds(kRight));
    sys.setup();
    sys.finalizeAuxiliaryLayout();

    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_NE(factory, nullptr);
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    direct.preconditioner = backends::PreconditionerType::None;
    auto linear = factory->createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<BackwardDifferenceIntegrator>());
    const auto n = sys.dofHandler().getNumDofs();
    auto history = timestepping::TimeHistory::allocate(*factory, n, 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        auto view = history.uPrevK(k).createAssemblyView();
        view->beginAssemblyPhase();
        for (GlobalIndex i = 0; i < n; ++i) {
            view->addVectorEntry(i, kInitialValue, assembly::AddMode::Insert);
        }
        view->finalizeAssembly();
    }
    history.resetCurrentToPrevious();
    const double dt = 0.05;
    history.setPrevDt(dt);

    timestepping::TimeLoopOptions options;
    options.t0 = 0.0;
    options.t_end = 0.25;
    options.dt = dt;
    options.max_steps = 10;
    options.scheme = timestepping::SchemeKind::GeneralizedAlpha;
    options.generalized_alpha_rho_inf = kRhoInf;
    options.newton.residual_op = "ode";
    options.newton.jacobian_op = "ode";
    options.newton.max_iterations = 8;
    options.newton.abs_tolerance = 1e-12;
    options.newton.rel_tolerance = 0.0;

    // The flow at the accepted state u_{n+1} and at the stage state
    // u_n + alpha_f (u_{n+1} - u_n) of first-order generalized alpha.
    const Real alpha_f = Real{1.0} / (Real{1.0} + kRhoInf);
    const auto flow_at = [&](std::span<const Real> u, double time) {
        SystemStateView state;
        state.time = time;
        state.dt = dt;
        state.u = u;
        const std::vector<forms::FormExpr> forms{flow.form()};
        return evaluateFunctionalForms(sys, forms, state, CollectiveCommunicator{}).at(0).value;
    };
    std::vector<std::array<Real, 2>> expected;  // {Q(u_{n+1}), Q(stage)}
    const auto path = std::filesystem::temp_directory_path() /
                      ("svmp_outlet_history_" + std::to_string(::getpid()) + ".csv");
    timestepping::TimeLoopCallbacks callbacks;
    callbacks.on_nonlinear_done = [&](const timestepping::TimeHistory& h, const timestepping::NewtonReport& report) {
        EXPECT_TRUE(report.converged);
        const auto u = h.uSpan();
        const auto u_prev = h.uPrevSpan();
        std::vector<Real> stage(u.size());
        for (std::size_t i = 0; i < u.size(); ++i) {
            stage[i] = u_prev[i] + alpha_f * (u[i] - u_prev[i]);
        }
        expected.push_back(std::array<Real, 2>{flow_at(u, h.time() + h.dt()),
                                               flow_at(stage, h.time() + alpha_f * h.dt())});
    };
    timestepping::StepParticipantList participants;
    participants.add(std::make_shared<post::ScalarHistoryWriter>(sys, path.string(), CollectiveCommunicator{}),
                     timestepping::StepParticipantOrder::AfterBase);
    callbacks = participants.callbacks(std::move(callbacks));
    timestepping::TimeLoop loop(options);
    const auto report = loop.run(transient, *factory, *linear, history, callbacks);
    EXPECT_TRUE(report.success);

    const auto rows = readCsv(path);
    std::filesystem::remove(path);
    ASSERT_EQ(expected.size(), 5u);
    ASSERT_EQ(rows.size(), 6u);
    EXPECT_EQ(rows[0], (std::vector<std::string>{"step", "time", "flow", "outlet.Q", "outlet@stage_time", "outlet.X",
                                                 "outlet.P_out"}));
    Real previous_x = X0;
    for (std::size_t k = 0; k < expected.size(); ++k) {
        SCOPED_TRACE("step " + std::to_string(k + 1));
        const auto& row = rows[k + 1];
        ASSERT_EQ(row.size(), 7u);
        const Real measured = readReal(row[2]);
        const Real input = readReal(row[3]);
        const Real stage_time = readReal(row[4]);
        const Real x = readReal(row[5]);
        const Real p_out = readReal(row[6]);
        // The model's columns hold at the stage the field applied them.
        EXPECT_NEAR(stage_time, dt * static_cast<Real>(k) + alpha_f * dt, 1e-14);
        // The quantity is recomputed from the accepted state.
        EXPECT_NEAR(measured, expected[k][0], 1e-13);
        // The input column is the input's cache: the flow at the stage state
        // of the last residual evaluation, not at the accepted state.
        EXPECT_NEAR(input, expected[k][1], 1e-13);
        EXPECT_GT(std::abs(input - measured), 1e-6);
        // The state is the one solved at the stage, and the pressure the
        // output there with the cached input: X_s + Rp Q_s, the applied load.
        EXPECT_NEAR(p_out, x + Rp * input, 1e-13);
        EXPECT_NE(x, previous_x);
        previous_x = x;
    }
}

TEST(GlobalField, ScalarHistoryRowsHoldTheValuesTheyRead)
{
    auto problem = buildMeanConstrainedPoisson(4, 2, 0.5, 1, 1.5);
    auto& sys = *problem.system;
    const auto u = solveFromZero(sys);
    post::record(sys, problem.lambda);
    const auto u_disc = FormExpr::discreteField(problem.u, *problem.u_space, "u");
    post::record(sys, quantity("integral_u", FunctionalKind::Integral, u_disc.dx()));
    EXPECT_EQ(post::scalarHistoryHeader(sys), "step,time,lambda,integral_u\n");

    SystemStateView state;
    state.time = 0.25;
    state.u = u;
    const auto values = post::scalarHistoryValues(sys, state, CollectiveCommunicator{});
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values[0], u[static_cast<std::size_t>(sys.fieldDofOffset(problem.lambda))]);
    EXPECT_NEAR(values[1], 1.5 * 0.5, 1e-12);  // the mean constraint
    EXPECT_EQ(post::scalarHistoryRow(3, 0.25, std::vector<Real>{0.1, -2.5e-7, 1.0 / 3.0}),
              "3,0.25,0.1,-2.5e-07,0.3333333333333333\n");

    // A column is named once, never step or time, and never with a comma.
    const auto refused = [&](const std::function<void()>& f, const std::string& reason) {
        const auto message = feMessage(f);
        EXPECT_NE(message.find(reason), std::string::npos) << message;
    };
    refused([&] { post::record(sys, problem.lambda); }, "already recorded");
    refused([&] { post::record(sys, quantity("time", FunctionalKind::Integral, u_disc.dx())); }, "step or time");
    refused([&] { post::record(sys, quantity("a,b", FunctionalKind::Integral, u_disc.dx())); }, "comma");
    refused([&] { post::record(sys, quantity("", FunctionalKind::Integral, u_disc.dx())); }, "nonempty");
    refused([&] { post::record(sys, problem.u); }, "not a global field");
}

namespace {

/// How the global row of the scalar ODE C X' + X/R = f states X' and X/R.
enum class GlobalRowForm {
    TimeDerivative,  ///< C dt(X) + X/R - f, the integrator's stencil
    Previous,        ///< C (X - previous(X)) / dt + X/R - f, backward Euler by hand
    Lagged,          ///< C dt(X) + lagged(X)/R - f, a fixed point in X/R
};

struct GlobalRowRun {
    std::vector<Real> x{};          ///< X after each accepted step
    std::vector<int> iterations{};  ///< Newton iterations of each step
    std::vector<std::array<Real, 2>> previous{};  ///< previous(X, 1) and previous(X, 2) at each solve
    int rejections{0};
};

/// Retries a rejected step with the same dt and keeps dt on acceptance.
class SameStepController final : public timestepping::StepController {
public:
    [[nodiscard]] int maxRetries() const noexcept override { return 2; }
    [[nodiscard]] timestepping::StepDecision onAccepted(const timestepping::StepAttemptInfo& info) override
    {
        return {.accept = true, .retry = false, .next_dt = info.dt};
    }
    [[nodiscard]] timestepping::StepDecision onRejected(const timestepping::StepAttemptInfo& info,
                                                        timestepping::StepRejectReason) override
    {
        return {.accept = false, .retry = true, .next_dt = info.dt};
    }
};

/// The scalar ODE of buildScalarOde with its global row written as @p form,
/// through the time loop with @p scheme (the shadow fields refreshed by the
/// generated state); the volume row stays C w' + w/R = f.
GlobalRowRun runGlobalRow(timestepping::SchemeKind scheme, GlobalRowForm form, int max_iterations = 4,
                          std::vector<int> rejected_steps = {},
                          MultiplierLowering lowering = MultiplierLowering::Auto,
                          bool refresh_within_solve = true)
{
    GlobalRowRun out;
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(buildGrid(2, 1, 1.0, 0.5, 1));
    FieldBinding fields(sys, "test");
    const auto w_id = sys.addField(FieldSpec{.name = "w", .space = h1});
    const auto x_id = fields.global("X", "state");
    sys.addOperator("ode");
    const auto w = forms::StateField(w_id, *h1, "w");
    const auto v = forms::TestField(w_id, *h1, "v");
    const BoundUnknown X{x_id, forms::StateField(x_id, *sys.fieldRecord(x_id).space, "X"),
                         forms::TestField(x_id, *sys.fieldRecord(x_id).space, "z")};
    const auto& x = X.state;
    const auto& z = X.test;
    const auto C = FormExpr::constant(kCapacitance);
    const auto R = FormExpr::constant(kResistance);
    const auto f = FormExpr::constant(2.0) + FormExpr::time() * FormExpr::time().exp();
    FormExpr row;
    switch (form) {
    case GlobalRowForm::TimeDerivative:
        row = C * x.dt(1) + x / R - f;
        break;
    case GlobalRowForm::Previous:
        row = C * (x - fields.previous(X, 1)) / FormExpr::timeStep() + x / R - f;
        (void)fields.previous(X, 2);  // refreshed with the other, in no row
        break;
    case GlobalRowForm::Lagged:
        row = C * x.dt(1) + fields.lagged(X, Refresh::GeneratedState) / R - f;
        break;
    }
    (void)installFormulation(sys, "ode", {w_id, x_id}, ((C * w.dt(1) + w / R - f) * v).dx() + (z * row).dGlobal());
    SetupOptions setup_options;
    setup_options.multiplier_lowering = lowering;
    sys.setup(setup_options);
    if (sys.hasBorderedGlobalFields()) {
        const std::array<Real, 1> initial{kInitialValue};
        sys.initializeBorderedGlobalState(initial);
    }

    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    EXPECT_NE(factory, nullptr);
    if (!factory) {
        return out;
    }
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    direct.preconditioner = backends::PreconditionerType::None;
    auto linear = factory->createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<BackwardDifferenceIntegrator>());
    const auto n = sys.dofHandler().getNumDofs();
    auto history = timestepping::TimeHistory::allocate(*factory, n, 2);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        auto view = history.uPrevK(k).createAssemblyView();
        view->beginAssemblyPhase();
        for (GlobalIndex i = 0; i < n; ++i) {
            view->addVectorEntry(i, kInitialValue, assembly::AddMode::Insert);
        }
        view->finalizeAssembly();
    }
    history.resetCurrentToPrevious();
    const double dt = 0.05;
    history.setPrevDt(dt);

    timestepping::TimeLoopOptions options;
    options.t0 = 0.0;
    options.t_end = 0.5;
    options.dt = dt;
    options.max_steps = 100;
    options.scheme = scheme;
    options.generalized_alpha_rho_inf = 0.5;
    options.newton.residual_op = "ode";
    options.newton.jacobian_op = "ode";
    options.newton.max_iterations = max_iterations;
    options.newton.abs_tolerance = 1e-12;
    options.newton.rel_tolerance = 0.0;
    auto generated_state = std::make_shared<timestepping::GeneratedStateRegistry>(
        timestepping::GeneratedStatePolicy{.solve = timestepping::GeneratedStateSolve::Transient,
                                           .refresh_within_solve = refresh_within_solve});
    if (!shadowFields(sys).empty()) {
        generated_state->add(timestepping::makeShadowFieldParticipant(sys));
        generated_state->bind(options.newton);
    }
    if (!rejected_steps.empty()) {
        options.step_controller = std::make_shared<SameStepController>();
    }
    timestepping::TimeLoop loop(options);
    timestepping::TimeLoopCallbacks callbacks;
    const auto shadows = shadowFields(sys);
    callbacks.on_nonlinear_done = [&](const timestepping::TimeHistory& h, const timestepping::NewtonReport& report) {
        EXPECT_TRUE(report.converged) << report.failure_message;
        if (form == GlobalRowForm::Previous) {
            std::array<Real, 2> previous{};
            for (const auto& shadow : shadows) {
                const auto values = sys.prescribedFieldCoefficients(shadow.shadow);
                ASSERT_FALSE(values.empty()) << "the shadow of '" << sys.fieldRecord(shadow.source).name
                                             << "' was never refreshed";
                previous[static_cast<std::size_t>(shadow.steps_back - 1)] = values.front();
            }
            out.previous.push_back(previous);
        }
        SystemStateView state;
        state.u = h.uSpan();
        out.x.push_back(sys.globalFieldValues(x_id, state).front());
        out.iterations.push_back(report.iterations);
    };
    // A rejected first attempt is retried from the accepted state.
    int attempts = 0;
    callbacks.on_before_step_accept = [&](timestepping::TimeHistory&, const timestepping::NewtonReport&) {
        const int step = static_cast<int>(out.x.size()) - out.rejections;
        const bool reject = std::find(rejected_steps.begin(), rejected_steps.end(), step) != rejected_steps.end() &&
                            attempts++ == 0;
        if (reject) {
            ++out.rejections;
            return false;
        }
        attempts = 0;
        return true;
    };
    const auto report = loop.run(transient, *factory, *linear, history, callbacks);
    EXPECT_TRUE(report.success);
    return out;
}

} // namespace

TEST(GlobalTimeDerivative, PreviousAndLaggedOfAGlobalFieldAreItsHistoryAndItsIterate)
{
    // Backward Euler by hand with previous(X) is the integrator's dt(X).
    const auto stencil = runGlobalRow(timestepping::SchemeKind::BackwardEuler, GlobalRowForm::TimeDerivative);
    const auto by_hand = runGlobalRow(timestepping::SchemeKind::BackwardEuler, GlobalRowForm::Previous);
    ASSERT_EQ(stencil.x.size(), 10u);
    ASSERT_EQ(by_hand.x.size(), 10u);
    for (std::size_t step = 0; step < stencil.x.size(); ++step) {
        EXPECT_NEAR(by_hand.x[step], stencil.x[step], 1e-13) << "step " << step;
    }
    EXPECT_GT(std::abs(stencil.x.back() - kInitialValue), 0.1);

    // previous(X, k) holds X k steps back at every solve (the initial value
    // before the first steps).
    ASSERT_EQ(by_hand.previous.size(), 10u);
    for (std::size_t step = 0; step < by_hand.previous.size(); ++step) {
        EXPECT_EQ(by_hand.previous[step][0], step >= 1 ? by_hand.x[step - 1] : kInitialValue) << "step " << step;
        EXPECT_EQ(by_hand.previous[step][1], step >= 2 ? by_hand.x[step - 2] : kInitialValue) << "step " << step;
    }

    // lagged(X) is data in the Jacobian: Newton becomes a fixed point in X/R
    // (contraction dt / (R C) = 0.125) and reaches the same solution.
    const auto lagged = runGlobalRow(timestepping::SchemeKind::BackwardEuler, GlobalRowForm::Lagged, 40);
    ASSERT_EQ(lagged.x.size(), 10u);
    for (std::size_t step = 0; step < stencil.x.size(); ++step) {
        EXPECT_NEAR(lagged.x[step], stencil.x[step], 1e-11) << "step " << step;
        EXPECT_GT(lagged.iterations[step], stencil.iterations[step]) << "step " << step;
    }
}

TEST(GlobalTimeDerivative, ARejectedStepRestoresTheGlobalStateAndItsHistory)
{
    // Steps 3 and 7 are rejected once and retried with the same dt: X, and
    // previous(X) in the row, come out as without the rejections.
    for (const auto form : {GlobalRowForm::TimeDerivative, GlobalRowForm::Previous}) {
        SCOPED_TRACE(form == GlobalRowForm::TimeDerivative ? "dt(X)" : "previous(X)");
        const auto plain = runGlobalRow(timestepping::SchemeKind::BackwardEuler, form);
        const auto retried = runGlobalRow(timestepping::SchemeKind::BackwardEuler, form, 4, {3, 7});
        EXPECT_EQ(retried.rejections, 2);
        ASSERT_EQ(plain.x.size(), 10u);
        ASSERT_EQ(retried.x.size(), 12u);
        std::vector<Real> accepted;
        for (std::size_t i = 0; i < retried.x.size(); ++i) {
            // The rejected candidates are the solves before steps 3 and 7.
            if (i == 2 || i == 7) {
                continue;
            }
            accepted.push_back(retried.x[i]);
        }
        ASSERT_EQ(accepted.size(), plain.x.size());
        for (std::size_t step = 0; step < plain.x.size(); ++step) {
            EXPECT_EQ(accepted[step], plain.x[step]) << "step " << step;
        }
    }
}

TEST(GlobalTimeDerivative, AScalarOdeFollowsBdf2LikeAVolumeField)
{
    const auto values = runScalarOde(timestepping::SchemeKind::BDF2);
    ASSERT_EQ(values.size(), 10u);
    for (std::size_t step = 0; step < values.size(); ++step) {
        EXPECT_NEAR(values[step][0], values[step][1], 1e-13) << "step " << step;
    }
    EXPECT_GT(std::abs(values.back()[0] - kInitialValue), 0.1);
    // And differs from backward Euler: the scheme is BDF2's.
    const auto euler = runScalarOde(timestepping::SchemeKind::BackwardEuler);
    EXPECT_GT(std::abs(values.back()[0] - euler.back()[0]), 1e-6);
}

namespace {

/// The residual entry and the diagonal of the global row of x at x = @p at
/// (x = 1 one step back, backward Euler, dt = 0.1) for the point row
/// @p row(x) with unit test, beside the volume row w v.
std::pair<Real, Real> globalPointRowAt(const std::function<FormExpr(const FormExpr&)>& row, bool transient,
                                       Real at = 3.0)
{
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(buildGrid(2, 1, 1.0, 0.5, 1));
    const auto w_id = sys.addField(FieldSpec{.name = "w", .space = h1});
    const auto x_id = sys.addField(FieldSpec{.name = "x", .space = r1});
    sys.addOperator("op");
    const auto w = forms::StateField(w_id, *h1, "w");
    const auto v = forms::TestField(w_id, *h1, "v");
    const auto x = forms::StateField(x_id, *r1, "x");
    const auto z = forms::TestField(x_id, *r1, "z");
    (void)installFormulation(sys, "op", {w_id, x_id}, (w * v).dx() + (z * row(x)).dGlobal());
    sys.setup();
    const auto n = sys.dofHandler().getNumDofs();
    const auto xi = static_cast<std::size_t>(sys.fieldDofOffset(x_id));
    std::vector<Real> state(static_cast<std::size_t>(n), 0.0);
    std::vector<Real> previous(static_cast<std::size_t>(n), 0.0);
    state[xi] = at;
    previous[xi] = 1.0;
    SystemStateView view;
    view.u = state;
    view.u_prev = previous;
    view.u_prev2 = previous;
    view.time = 0.1;
    view.dt = 0.1;
    view.dt_prev = 0.1;
    const BackwardDifferenceIntegrator integrator;
    const auto context = integrator.buildContext(1, view);
    if (transient) {
        view.time_integration = &context;
    }
    assembly::DenseSystemView out(n);
    out.zero();
    AssemblyRequest request;
    request.op = "op";
    request.want_matrix = true;
    request.want_vector = true;
    request.suppress_constraint_inhomogeneity = true;
    EXPECT_TRUE(sys.assemble(request, view, &out, &out).success);
    return {out.vectorData()[xi], out.getMatrixEntry(static_cast<GlobalIndex>(xi), static_cast<GlobalIndex>(xi))};
}

} // namespace

TEST(GlobalTimeDerivative, AFrozenCopyInAPointRowIsDataInTheTangent)
{
    // (2 x - frozen(x)) at x = 3: residual 3, tangent 2.  The finite
    // difference holds the frozen copy at its value, 3: the central
    // difference of 2 x - 3.
    const auto with_frozen = [](const FormExpr& x) { return 2.0 * x - forms::frozen(x); };
    const auto held = [](const FormExpr& x) { return 2.0 * x - FormExpr::constant(3.0); };
    constexpr Real h = 1e-3;
    for (const bool transient : {false, true}) {
        SCOPED_TRACE(transient ? "with dt(x)" : "without dt(x)");
        // With dt(x), backward Euler from x = 1 and dt = 0.1 adds 20 to the
        // residual and 10 to the tangent.
        const auto frozen_row = [&](const FormExpr& x) {
            return transient ? x.dt(1) + with_frozen(x) : with_frozen(x);
        };
        const auto held_row = [&](const FormExpr& x) { return transient ? x.dt(1) + held(x) : held(x); };
        const auto [r, J] = globalPointRowAt(frozen_row, transient);
        EXPECT_NEAR(r, transient ? 23.0 : 3.0, 1e-12);
        EXPECT_NEAR(J, transient ? 12.0 : 2.0, 1e-12);
        const auto plus = globalPointRowAt(held_row, transient, 3.0 + h).first;
        const auto minus = globalPointRowAt(held_row, transient, 3.0 - h).first;
        EXPECT_NEAR((plus - minus) / (2.0 * h), J, 1e-9);
        EXPECT_NEAR(globalPointRowAt(held_row, transient).first, r, 1e-12);
    }
}

TEST(GlobalTimeDerivative, AMeasuredTermOfTheRowTakesTheTermWeightOfTheScheme)
{
    // The theta method weights the terms without a time derivative by theta
    // at the new state and 1 - theta at the old one (BDF2 starts with the
    // Crank-Nicolson step), and the first rates of generalized alpha solve
    // with the rate terms alone.  With the non-rate terms of X's row
    // measured, X follows the volume field w written term by term in the
    // same way, step by step, and Newton solves each step of this linear
    // problem in one update.
    for (const auto scheme : {timestepping::SchemeKind::BackwardEuler, timestepping::SchemeKind::ThetaMethod,
                              timestepping::SchemeKind::BDF2, timestepping::SchemeKind::GeneralizedAlpha}) {
        SCOPED_TRACE(static_cast<int>(scheme));
        std::vector<int> iterations;
        const auto values =
            runScalarOde(scheme, {}, MultiplierLowering::Auto, true, /*split_terms=*/true, &iterations);
        ASSERT_EQ(values.size(), 10u);
        for (std::size_t step = 0; step < values.size(); ++step) {
            EXPECT_NEAR(values[step][0], values[step][1], 1e-12) << "step " << step;
            EXPECT_LE(iterations[step], 2) << "step " << step;
        }
        EXPECT_GT(std::abs(values.back()[0] - kInitialValue), 0.1);
    }
}

TEST(GlobalTimeDerivative, TheRowDeclaresItsTimeDerivatives)
{
    auto problem = buildScalarOde();
    auto& sys = *problem.system;
    EXPECT_EQ(sys.temporalOrder(), 1);
    const auto fields = sys.timeDerivativeFields();
    EXPECT_NE(std::find(fields.begin(), fields.end(), problem.x), fields.end());
    EXPECT_TRUE(sys.fieldRecord(problem.x).time_dependent);

    // Without a time-integration context the row is refused by name.
    const auto n = sys.dofHandler().getNumDofs();
    const std::vector<Real> zero(static_cast<std::size_t>(n), 0.0);
    assembly::DenseSystemView out(n);
    out.zero();
    SystemStateView view;
    view.u = zero;
    AssemblyRequest request;
    request.op = "ode";
    request.want_vector = true;
    request.suppress_constraint_inhomogeneity = true;
    const auto message = feMessage([&] { (void)sys.assemble(request, view, nullptr, &out); });
    EXPECT_NE(message.find("holds dt() of a global field and needs a transient time-integration context"),
              std::string::npos)
        << message;
}

TEST(GlobalTimeDerivative, OnlyGlobalFieldsTakeTimeDerivativesInDGlobal)
{
    auto h1 = quadSpace(1);
    auto r1 = std::make_shared<spaces::GlobalSpace>(1);
    FESystem sys(buildGrid(2, 1, 1.0, 0.5, 1));
    const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
    const auto x_id = sys.addField(FieldSpec{.name = "X", .space = r1});
    const auto u = forms::StateField(u_id, *h1, "u");
    const auto r = forms::TestField(u_id, *h1, "r");
    const auto x = forms::StateField(x_id, *r1, "X");
    const auto z = forms::TestField(x_id, *r1, "z");
    const auto message = feMessage([&] {
        (void)installFormulation(sys, "op", {u_id, x_id},
                                 (u * r).dx() + (z * (x.dt(1) + u.dt(1))).dGlobal());
    });
    EXPECT_NE(message.find("a time derivative of something other than a global field"), std::string::npos)
        << message;
}

TEST(GlobalBordered, AScalarOdeFollowsTheSchemeOfAVolumeField)
{
    // The bordered X keeps its values, rates and history in the system; it
    // follows the scheme of the volume field w step by step, and the
    // in-matrix X.
    struct Case {
        timestepping::SchemeKind scheme;
        bool rate_from_pde;
        const char* name;
    };
    for (const auto& c : {Case{timestepping::SchemeKind::BackwardEuler, true, "backward Euler"},
                          Case{timestepping::SchemeKind::BDF2, true, "BDF2 (theta starter)"},
                          Case{timestepping::SchemeKind::ThetaMethod, true, "theta"},
                          Case{timestepping::SchemeKind::GeneralizedAlpha, true, "generalized alpha, PDE rates"},
                          Case{timestepping::SchemeKind::GeneralizedAlpha, false, "generalized alpha, history rates"}}) {
        // As one term containing dt(), and term by term with the row's
        // non-rate terms measured (the term weights of theta and of the
        // BDF2 starter, and the rate-only startup of generalized alpha).
        for (const bool split_terms : {false, true}) {
            SCOPED_TRACE(std::string(c.name) + (split_terms ? ", term by term" : ", one term"));
            const auto bordered =
                runScalarOde(c.scheme, {}, MultiplierLowering::Bordered, c.rate_from_pde, split_terms);
            const auto in_matrix =
                runScalarOde(c.scheme, {}, MultiplierLowering::InMatrix, c.rate_from_pde, split_terms);
            ASSERT_EQ(bordered.size(), 10u);
            ASSERT_EQ(in_matrix.size(), 10u);
            for (std::size_t step = 0; step < bordered.size(); ++step) {
                EXPECT_NEAR(bordered[step][0], bordered[step][1], 1e-12) << "step " << step;
                EXPECT_NEAR(bordered[step][0], in_matrix[step][0], 1e-12) << "step " << step;
                EXPECT_NEAR(bordered[step][1], in_matrix[step][1], 1e-12) << "step " << step;
            }
            EXPECT_GT(std::abs(bordered.back()[0] - kInitialValue), 0.1);
        }
    }
}

TEST(GlobalTimeDerivative, GeneralizedAlphaPreviousFieldsHoldBothAcceptedValuesThroughRetries)
{
    std::vector<Real> in_matrix;
    for (const auto lowering : {MultiplierLowering::InMatrix, MultiplierLowering::Bordered}) {
        SCOPED_TRACE(lowering == MultiplierLowering::Bordered ? "bordered" : "in-matrix");
        const auto run = runGlobalRow(timestepping::SchemeKind::GeneralizedAlpha, GlobalRowForm::Previous,
                                      4, {3, 7}, lowering, /*refresh_within_solve=*/false);
        ASSERT_EQ(run.rejections, 2);
        ASSERT_EQ(run.x.size(), 12u);
        ASSERT_EQ(run.previous.size(), run.x.size());
        std::array<Real, 2> accepted{kInitialValue, kInitialValue};
        for (std::size_t i = 0; i < run.x.size(); ++i) {
            SCOPED_TRACE(i);
            EXPECT_EQ(run.previous[i], accepted);
            if (i != 2 && i != 7) accepted = {run.x[i], accepted[0]};
        }
        if (lowering == MultiplierLowering::InMatrix) {
            in_matrix = run.x;
        } else {
            for (std::size_t i = 0; i < run.x.size(); ++i) EXPECT_NEAR(run.x[i], in_matrix[i], 1e-13);
        }
    }
}

TEST(GlobalBordered, PreviousLaggedAndARejectedStepKeepTheBorderedHistory)
{
    // previous(X, k) and lagged(X) of a bordered X read the system's history
    // and iterate: the in-matrix values, step by step.
    for (const auto form : {GlobalRowForm::TimeDerivative, GlobalRowForm::Previous, GlobalRowForm::Lagged}) {
        SCOPED_TRACE(form == GlobalRowForm::TimeDerivative ? "dt(X)"
                     : form == GlobalRowForm::Previous     ? "previous(X)"
                                                           : "lagged(X)");
        const int iterations = form == GlobalRowForm::Lagged ? 40 : 4;
        const auto in_matrix =
            runGlobalRow(timestepping::SchemeKind::BackwardEuler, form, iterations, {}, MultiplierLowering::InMatrix);
        const auto bordered =
            runGlobalRow(timestepping::SchemeKind::BackwardEuler, form, iterations, {}, MultiplierLowering::Bordered);
        ASSERT_EQ(bordered.x.size(), 10u);
        ASSERT_EQ(in_matrix.x.size(), 10u);
        for (std::size_t step = 0; step < bordered.x.size(); ++step) {
            EXPECT_NEAR(bordered.x[step], in_matrix.x[step], 1e-13) << "step " << step;
        }
        ASSERT_EQ(bordered.previous.size(), in_matrix.previous.size());
        for (std::size_t step = 0; step < bordered.previous.size(); ++step) {
            EXPECT_NEAR(bordered.previous[step][0], in_matrix.previous[step][0], 1e-13) << "step " << step;
            EXPECT_NEAR(bordered.previous[step][1], in_matrix.previous[step][1], 1e-13) << "step " << step;
        }
    }
    // Steps 3 and 7 are rejected once and retried with the same dt: the
    // bordered values, rates and history are those of the accepted steps.
    for (const auto scheme : {timestepping::SchemeKind::BackwardEuler, timestepping::SchemeKind::GeneralizedAlpha}) {
        for (const auto form : {GlobalRowForm::TimeDerivative, GlobalRowForm::Previous}) {
            SCOPED_TRACE(std::string(scheme == timestepping::SchemeKind::BackwardEuler ? "backward Euler, "
                                                                                       : "generalized alpha, ") +
                         (form == GlobalRowForm::TimeDerivative ? "dt(X)" : "previous(X)"));
            const auto plain = runGlobalRow(scheme, form, 4, {}, MultiplierLowering::Bordered);
            const auto retried = runGlobalRow(scheme, form, 4, {3, 7}, MultiplierLowering::Bordered);
            EXPECT_EQ(retried.rejections, 2);
            ASSERT_EQ(plain.x.size(), 10u);
            ASSERT_EQ(retried.x.size(), 12u);
            std::vector<Real> accepted;
            for (std::size_t i = 0; i < retried.x.size(); ++i) {
                if (i == 2 || i == 7) {
                    continue;
                }
                accepted.push_back(retried.x[i]);
            }
            ASSERT_EQ(accepted.size(), plain.x.size());
            for (std::size_t step = 0; step < plain.x.size(); ++step) {
                EXPECT_EQ(accepted[step], plain.x[step]) << "step " << step;
            }
        }
    }
}


// A measured term of a global row that reads the explicit reference or
// current frame (currentCoordinate(), currentJacobianDeterminant(),
// currentMeasure(), referencePosition()): the row holds the integral
// the interpreted ordinary rows of a piecewise-constant field hold for the
// same integrand (the cell functional threw "data not set": it prepared the
// active frame only).
TEST(GlobalRowFrameTerminals, MeasuredTermsReadTheCellFrames)
{
    for (const bool jit : {false, true}) {
        for (int which = 0; which < 4; ++which) {
            SCOPED_TRACE(::testing::Message() << "integrand " << which << (jit ? ", compiled" : ", interpreted"));
            FESystem sys(buildGrid(2, 2, Real(1.0), Real(0.5), 1));
            auto h1 = quadSpace(1);
            auto dg0 = std::make_shared<spaces::L2Space>(ElementType::Quad4, 0);
            auto r1 = std::make_shared<spaces::GlobalSpace>(1);
            const auto u_id = sys.addField(FieldSpec{.name = "u", .space = h1});
            const auto c_id = sys.addField(FieldSpec{.name = "cells", .space = dg0});
            const auto l_id = sys.addField(FieldSpec{.name = "lambda", .space = r1, .scope = FieldScope::Global});
            sys.addOperator("row");
            sys.addOperator("cells");
            const auto u = forms::StateField(u_id, *h1, "u");
            const auto v = forms::TestField(u_id, *h1, "v");
            const auto c = forms::StateField(c_id, *dg0, "c");
            const auto w = forms::TestField(c_id, *dg0, "w");
            const auto lam = forms::StateField(l_id, *r1, "lambda");
            const auto mu = forms::TestField(l_id, *r1, "mu");
            const FormExpr integrand =
                which == 0   ? forms::currentCoordinate().component(0) * forms::currentCoordinate().component(1)
                : which == 1 ? forms::currentJacobianDeterminant()
                : which == 2 ? forms::currentMeasure()
                             : forms::referencePosition().component(0);
            FormInstallOptions install;
            install.compiler_options.jit.enable = jit;
            (void)installFormulation(sys, "row", {u_id, l_id},
                                     (u * v).dx() + (mu * (integrand - lam)).dx() + (mu * lam).dGlobal(), install);
            FormInstallOptions interpreted;
            interpreted.compiler_options.jit.enable = false;
            (void)installFormulation(sys, "cells", {c_id}, ((c + integrand) * w).dx(), interpreted);
            sys.setup();
            const auto n = sys.dofHandler().getNumDofs();
            const std::vector<Real> U(static_cast<std::size_t>(n), 0.0);
            SystemStateView state;
            state.u = U;
            const auto assemble = [&](const char* op) {
                assembly::DenseVectorView R(n);
                R.zero();
                AssemblyRequest request;
                request.op = op;
                request.want_vector = true;
                EXPECT_TRUE(sys.assemble(request, state, nullptr, &R).success);
                std::vector<Real> out(static_cast<std::size_t>(n));
                for (GlobalIndex i = 0; i < n; ++i) {
                    out[static_cast<std::size_t>(i)] = R.getVectorEntry(i);
                }
                return out;
            };
            const auto rows = assemble("row");
            const auto cells = assemble("cells");
            Real expected = 0.0;
            const auto c0 = sys.fieldDofOffset(c_id);
            for (GlobalIndex i = c0; i < c0 + sys.fieldDofHandler(c_id).getNumDofs(); ++i) {
                expected += cells[static_cast<std::size_t>(i)];
            }
            EXPECT_GT(std::abs(expected), 1e-3);
            EXPECT_NEAR(rows[static_cast<std::size_t>(sys.fieldDofOffset(l_id))], expected, 1e-14);
        }
    }
}

} // namespace svmp::FE::systems::test_global_multiplier
