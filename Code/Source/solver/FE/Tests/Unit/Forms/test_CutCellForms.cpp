#include "Forms/CutCellForms.h"
#include "Forms/CutSurfaceGeometry.h"
#include "Forms/IntegrationDomain.h"

#include <gtest/gtest.h>

#include "Assembly/AssemblyContext.h"
#include "Assembly/CutDomainAssembler.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/StandardAssembler.h"
#include "Basis/NodeOrderingConventions.h"
#include "Core/AlignedAllocator.h"
#include "Geometry/CutQuadrature.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/JITFunctionalKernelWrapper.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/JIT/JITValidation.h"
#include "Forms/Vocabulary.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Spaces/H1Space.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Spaces/ProductSpace.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/Forms/JITTestHelpers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace svmp::FE::forms;

namespace {

using svmp::FE::AlignedAllocator;
using svmp::FE::kFEPreferredAlignmentBytes;
using svmp::FE::Real;
using svmp::FE::assembly::AssemblyContext;
using svmp::FE::forms::CutCellParameterSlots;
using svmp::FE::geometry::CutIntegrationSide;
using svmp::FE::geometry::CutQuadratureKind;
using svmp::FE::geometry::CutQuadratureRule;
using svmp::FE::assembly::ContextType;
using svmp::FE::assembly::RequiredData;

using JITConstants = std::vector<Real, AlignedAllocator<Real, kFEPreferredAlignmentBytes>>;

[[nodiscard]] bool containsFormExprType(const FormExprNode& node,
                                        FormExprType type)
{
    if (node.type() == type) {
        return true;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsFormExprType(*child, type)) {
            return true;
        }
    }
    return false;
}
bool containsCutSurfaceComponent(const FormExprNode &node, CutSurfaceComponent component)
{
    if (node.type() == FormExprType::CutSurfaceVariation &&
        node.componentIndex0() == static_cast<int>(component)) {
        return true;
    }
    for (const auto *child : node.children()) {
        if (child && containsCutSurfaceComponent(*child, component)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] FormExprNode::SpaceSignature spaceSignatureFor(
    const svmp::FE::spaces::FunctionSpace& space)
{
    FormExprNode::SpaceSignature sig;
    sig.space_type = space.space_type();
    sig.field_type = space.field_type();
    sig.continuity = space.continuity();
    sig.value_dimension = space.value_dimension();
    sig.topological_dimension = space.topological_dimension();
    sig.polynomial_order = space.polynomial_order();
    sig.element_type = space.element_type();
    return sig;
}

[[nodiscard]] bool spaceSignaturesEqual(const FormExprNode::SpaceSignature& a,
                                        const FormExprNode::SpaceSignature& b)
{
    return a.space_type == b.space_type &&
           a.field_type == b.field_type &&
           a.continuity == b.continuity &&
           a.value_dimension == b.value_dimension &&
           a.topological_dimension == b.topological_dimension &&
           a.polynomial_order == b.polynomial_order &&
           a.element_type == b.element_type;
}

[[nodiscard]] JITConstants makeCutConstants(const CutQuadratureRule& rule,
                                            Real side_indicator,
                                            Real stabilization_scale,
                                            Real quadrature_weight_sensitivity)
{
    const CutCellParameterSlots slots;
    auto parameters = cutCellParametersForRule(
        rule, slots, stabilization_scale, quadrature_weight_sensitivity);
    JITConstants constants(parameters.begin(), parameters.end());
    constants[slots.side_indicator] = side_indicator;
    return constants;
}

[[nodiscard]] AssemblyContext makeCutAssemblyContext(const CutQuadratureRule& rule,
                                                     std::span<const Real> constants)
{
    AssemblyContext ctx;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    if (rule.kind == CutQuadratureKind::Interface) {
        ctx.configureFace(/*face_id=*/0, /*cell_id=*/0, /*local_face_id=*/0,
                          space, space, RequiredData::None, ContextType::BoundaryFace);
    } else {
        ctx.configure(/*cell_id=*/0, space, space, RequiredData::None);
    }
    ctx.reserve(/*max_dofs=*/space.dofs_per_element(),
                static_cast<svmp::FE::LocalIndex>(rule.points.size()),
                /*dim=*/3);

    std::vector<AssemblyContext::Point3D> points;
    std::vector<AssemblyContext::Vector3D> normals;
    std::vector<Real> weights;
    points.reserve(rule.points.size());
    normals.reserve(rule.points.size());
    weights.reserve(rule.points.size());
    for (const auto& qp : rule.points) {
        points.push_back(qp.point);
        normals.push_back(qp.normal);
        weights.push_back(qp.weight);
    }

    ctx.setQuadratureData(points, weights);
    ctx.setPhysicalPoints(points);
    ctx.setNormals(normals);
    ctx.setIntegrationWeights(weights);
    ctx.setEntityMeasures(/*cell_diameter=*/Real(1.0),
                          rule.kind == CutQuadratureKind::Volume ? rule.measure : Real(0.0),
                          rule.kind == CutQuadratureKind::Interface ? rule.measure : Real(0.0));
    ctx.setJITConstants(constants);
    return ctx;
}

[[nodiscard]] FormExpr cutMetadataIntegrand(bool include_quadrature_normal)
{
    const auto terminals = cutCellTerminals();
    const auto x = FormExpr::coordinate();
    auto integrand =
        terminals.volume_fraction * Real(2.0) +
        terminals.side_indicator * Real(0.125) +
        terminals.stabilization_scale * Real(0.5) +
        terminals.quadrature_weight_sensitivity * Real(0.25) +
        x.component(0) * Real(0.5) +
        x.component(1) * Real(0.25) +
        x.component(2) * Real(0.125);

    if (include_quadrature_normal) {
        const auto n = FormExpr::normal();
        const auto embedded_normal_alignment =
            terminals.embedded_normal.component(0) * n.component(0) +
            terminals.embedded_normal.component(1) * n.component(1) +
            terminals.embedded_normal.component(2) * n.component(2);
        integrand = integrand + embedded_normal_alignment * Real(0.75);
    }

    return integrand;
}

[[nodiscard]] Real manualCutMetadataIntegral(const CutQuadratureRule& rule,
                                             std::span<const Real> constants,
                                             bool include_quadrature_normal)
{
    const CutCellParameterSlots slots;
    Real total = 0.0;
    for (const auto& qp : rule.points) {
        const Real normal_alignment =
            constants[slots.embedded_normal[0]] * qp.normal[0] +
            constants[slots.embedded_normal[1]] * qp.normal[1] +
            constants[slots.embedded_normal[2]] * qp.normal[2];
        Real value =
            constants[slots.volume_fraction] * Real(2.0) +
            constants[slots.side_indicator] * Real(0.125) +
            constants[slots.stabilization_scale] * Real(0.5) +
            constants[slots.quadrature_weight_sensitivity] * Real(0.25) +
            qp.point[0] * Real(0.5) +
            qp.point[1] * Real(0.25) +
            qp.point[2] * Real(0.125);
        if (include_quadrature_normal) {
            value += normal_alignment * Real(0.75);
        }
        total += value * qp.weight;
    }
    return total;
}

[[nodiscard]] Real assembleInterpreterCellTotal(const FormExpr& integrand,
                                                const AssemblyContext& ctx)
{
    auto kernel = svmp::FE::forms::test::makeFunctionalFormKernel(
        integrand, FunctionalFormKernel::Domain::Cell);
    return kernel->evaluateCellTotal(ctx);
}

[[nodiscard]] Real assembleJITCellTotal(const FormExpr& integrand,
                                        const AssemblyContext& ctx)
{
    auto fallback = svmp::FE::forms::test::makeThrowingTotalKernelFor(
        integrand, /*has_cell=*/true, /*has_boundary=*/false);
    svmp::FE::forms::jit::JITFunctionalKernelWrapper kernel(
        fallback, integrand, svmp::FE::forms::jit::JITFunctionalKernelWrapper::Domain::Cell,
        svmp::FE::forms::test::makeUnitTestJITOptions());
    return kernel.evaluateCellTotal(ctx);
}

[[nodiscard]] Real assembleInterpreterInterfaceTotal(const FormExpr& integrand,
                                                     const AssemblyContext& ctx,
                                                     int marker)
{
    auto kernel = svmp::FE::forms::test::makeFunctionalFormKernel(
        integrand, FunctionalFormKernel::Domain::BoundaryFace);
    return kernel->evaluateBoundaryFaceTotal(ctx, marker);
}

[[nodiscard]] Real assembleJITInterfaceTotal(const FormExpr& integrand,
                                             const AssemblyContext& ctx,
                                             int marker)
{
    auto fallback = svmp::FE::forms::test::makeThrowingTotalKernelFor(
        integrand, /*has_cell=*/false, /*has_boundary=*/true);
    svmp::FE::forms::jit::JITFunctionalKernelWrapper kernel(
        fallback, integrand, svmp::FE::forms::jit::JITFunctionalKernelWrapper::Domain::BoundaryFace,
        svmp::FE::forms::test::makeUnitTestJITOptions());
    return kernel.evaluateBoundaryFaceTotal(ctx, marker);
}

/// The compiled values of @p integrand at every point of @p ctx (a cell, or
/// with @p marker a boundary face; the fallback throws) are the
/// interpreter's, to the integrand's round-off.
void expectCompiledPointValuesAreTheInterpreters(const FormExpr& integrand,
                                                 const AssemblyContext& ctx,
                                                 std::optional<int> marker)
{
    using Wrapper = svmp::FE::forms::jit::JITFunctionalKernelWrapper;
    const bool face = marker.has_value();
    auto interp = svmp::FE::forms::test::makeFunctionalFormKernel(
        integrand, face ? FunctionalFormKernel::Domain::BoundaryFace : FunctionalFormKernel::Domain::Cell);
    auto fallback = svmp::FE::forms::test::makeThrowingTotalKernelFor(integrand, /*has_cell=*/!face,
                                                                      /*has_boundary=*/face);
    Wrapper kernel(fallback, integrand, face ? Wrapper::Domain::BoundaryFace : Wrapper::Domain::Cell,
                   svmp::FE::forms::test::makeUnitTestJITOptions());
    std::vector<Real> compiled(static_cast<std::size_t>(ctx.numQuadraturePoints()));
    if (face) {
        kernel.evaluateBoundaryFacePoints(ctx, *marker, compiled);
    } else {
        kernel.evaluateCellPoints(ctx, compiled);
    }
    ASSERT_GT(compiled.size(), 1u);
    for (svmp::FE::LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
        const Real expected = face ? interp->evaluateBoundaryFace(ctx, q, *marker) : interp->evaluateCell(ctx, q);
        EXPECT_NEAR(compiled[static_cast<std::size_t>(q)], expected,
                    Real(8.0) * std::numeric_limits<Real>::epsilon() * std::max(Real(1.0), std::abs(expected)))
            << "point " << q;
    }
}

void expectCutMetadataResidualTangentConsistent(const FormExpr& residual,
                                                const svmp::FE::spaces::FunctionSpace& space,
                                                std::span<const Real> constants,
                                                const std::vector<Real>& solution,
                                                Real finite_difference_eps,
                                                Real finite_difference_tol)
{
    const auto n_dofs = static_cast<svmp::FE::GlobalIndex>(space.dofs_per_element());
    ASSERT_EQ(static_cast<svmp::FE::GlobalIndex>(solution.size()), n_dofs);

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    auto dof_map = svmp::FE::forms::test::createSingleTetraDofMap();

    FormCompiler compiler;
    auto ad_ir = compiler.compileResidual(residual);
    auto symbolic_ir = compiler.compileResidual(residual);
    auto symbolic_vector_ir = compiler.compileResidual(residual);

    NonlinearFormKernel ad_kernel(
        std::move(ad_ir), ADMode::Forward, NonlinearKernelOutput::Both);
    SymbolicNonlinearFormKernel symbolic_kernel(
        std::move(symbolic_ir), NonlinearKernelOutput::Both);
    SymbolicNonlinearFormKernel symbolic_vector_kernel(
        std::move(symbolic_vector_ir), NonlinearKernelOutput::VectorOnly);
    symbolic_kernel.resolveInlinableConstitutives();
    symbolic_vector_kernel.resolveInlinableConstitutives();

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setJITConstants(constants);

    svmp::FE::assembly::DenseMatrixView ad_jacobian(n_dofs);
    svmp::FE::assembly::DenseMatrixView symbolic_jacobian(n_dofs);
    svmp::FE::assembly::DenseVectorView ad_residual(n_dofs);
    svmp::FE::assembly::DenseVectorView symbolic_residual(n_dofs);
    ad_jacobian.zero();
    symbolic_jacobian.zero();
    ad_residual.zero();
    symbolic_residual.zero();

    assembler.setCurrentSolution(solution);
    (void)assembler.assembleBoth(mesh, space, space, ad_kernel, ad_jacobian, ad_residual);
    assembler.setCurrentSolution(solution);
    (void)assembler.assembleBoth(mesh, space, space, symbolic_kernel,
                                 symbolic_jacobian, symbolic_residual);

    for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
        EXPECT_NEAR(ad_residual.getVectorEntry(i), symbolic_residual.getVectorEntry(i), 1.0e-12);
        for (svmp::FE::GlobalIndex j = 0; j < n_dofs; ++j) {
            EXPECT_NEAR(ad_jacobian.getMatrixEntry(i, j),
                        symbolic_jacobian.getMatrixEntry(i, j),
                        1.0e-10);
        }
    }

    for (svmp::FE::GlobalIndex j = 0; j < n_dofs; ++j) {
        auto solution_plus = solution;
        auto solution_minus = solution;
        solution_plus[static_cast<std::size_t>(j)] += finite_difference_eps;
        solution_minus[static_cast<std::size_t>(j)] -= finite_difference_eps;

        svmp::FE::assembly::DenseVectorView residual_plus(n_dofs);
        svmp::FE::assembly::DenseVectorView residual_minus(n_dofs);
        residual_plus.zero();
        residual_minus.zero();

        assembler.setCurrentSolution(solution_plus);
        (void)assembler.assembleVector(mesh, space, symbolic_vector_kernel, residual_plus);
        assembler.setCurrentSolution(solution_minus);
        (void)assembler.assembleVector(mesh, space, symbolic_vector_kernel, residual_minus);

        for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
            const Real finite_difference =
                (residual_plus.getVectorEntry(i) - residual_minus.getVectorEntry(i)) /
                (Real(2.0) * finite_difference_eps);
            EXPECT_NEAR(symbolic_jacobian.getMatrixEntry(i, j),
                        finite_difference,
                        finite_difference_tol);
        }
    }
}

[[nodiscard]] std::vector<Real> solveSmallDenseSystem(const svmp::FE::assembly::DenseMatrixView& matrix,
                                                      const svmp::FE::assembly::DenseVectorView& rhs,
                                                      svmp::FE::GlobalIndex n_dofs)
{
    const auto n = static_cast<std::size_t>(n_dofs);
    std::vector<Real> a(n * n, Real(0.0));
    std::vector<Real> b(n, Real(0.0));
    for (std::size_t i = 0; i < n; ++i) {
        b[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n; ++j) {
            a[i * n + j] = matrix.getMatrixEntry(
                static_cast<svmp::FE::GlobalIndex>(i),
                static_cast<svmp::FE::GlobalIndex>(j));
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        Real pivot_abs = std::abs(a[k * n + k]);
        for (std::size_t row = k + 1; row < n; ++row) {
            const Real value = std::abs(a[row * n + k]);
            if (value > pivot_abs) {
                pivot = row;
                pivot_abs = value;
            }
        }
        if (!(pivot_abs > Real(1.0e-14))) {
            throw std::runtime_error("solveSmallDenseSystem: singular Newton tangent");
        }
        if (pivot != k) {
            for (std::size_t col = k; col < n; ++col) {
                std::swap(a[k * n + col], a[pivot * n + col]);
            }
            std::swap(b[k], b[pivot]);
        }

        const Real diagonal = a[k * n + k];
        for (std::size_t col = k; col < n; ++col) {
            a[k * n + col] /= diagonal;
        }
        b[k] /= diagonal;

        for (std::size_t row = k + 1; row < n; ++row) {
            const Real factor = a[row * n + k];
            if (factor == Real(0.0)) {
                continue;
            }
            for (std::size_t col = k; col < n; ++col) {
                a[row * n + col] -= factor * a[k * n + col];
            }
            b[row] -= factor * b[k];
        }
    }

    std::vector<Real> solution(n, Real(0.0));
    for (std::size_t ii = 0; ii < n; ++ii) {
        const auto i = n - 1u - ii;
        Real value = b[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            value -= a[i * n + j] * solution[j];
        }
        solution[i] = value;
    }
    return solution;
}

[[nodiscard]] Real vectorMaxAbs(const svmp::FE::assembly::DenseVectorView& vector,
                                svmp::FE::GlobalIndex n_dofs)
{
    Real max_abs = Real(0.0);
    for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
        max_abs = std::max(max_abs, std::abs(vector.getVectorEntry(i)));
    }
    return max_abs;
}

struct CutNewtonResult {
    std::vector<Real> solution;
    std::vector<Real> residual_norms;
};

[[nodiscard]] CutNewtonResult runCutMetadataNewtonIterations(
    const FormExpr& residual,
    const svmp::FE::spaces::FunctionSpace& space,
    std::span<const Real> constants,
    std::vector<Real> solution,
    int max_iterations)
{
    const auto n_dofs = static_cast<svmp::FE::GlobalIndex>(space.dofs_per_element());
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    auto dof_map = svmp::FE::forms::test::createSingleTetraDofMap();

    FormCompiler compiler;
    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    kernel.resolveInlinableConstitutives();

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setJITConstants(constants);

    CutNewtonResult result;
    result.solution = std::move(solution);
    for (int iteration = 0; iteration <= max_iterations; ++iteration) {
        svmp::FE::assembly::DenseMatrixView jacobian(n_dofs);
        svmp::FE::assembly::DenseVectorView residual_vector(n_dofs);
        jacobian.zero();
        residual_vector.zero();

        assembler.setCurrentSolution(result.solution);
        (void)assembler.assembleBoth(mesh, space, space, kernel, jacobian, residual_vector);
        result.residual_norms.push_back(vectorMaxAbs(residual_vector, n_dofs));
        if (iteration == max_iterations) {
            break;
        }

        svmp::FE::assembly::DenseVectorView rhs(n_dofs);
        rhs.zero();
        for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
            rhs.addVectorEntry(i, -residual_vector.getVectorEntry(i));
        }

        const auto correction = solveSmallDenseSystem(jacobian, rhs, n_dofs);
        for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
            result.solution[static_cast<std::size_t>(i)] +=
                correction[static_cast<std::size_t>(i)];
        }
    }

    return result;
}

[[nodiscard]] Real maxAbsDifference(std::span<const Real> a, std::span<const Real> b)
{
    Real max_abs = Real(0.0);
    const auto n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::abs(a[i] - b[i]));
    }
    return max_abs;
}

[[nodiscard]] svmp::FE::dofs::DofMap createSingleCellDofMap(std::size_t n_dofs)
{
    const auto local_n = static_cast<svmp::FE::LocalIndex>(n_dofs);
    const auto global_n = static_cast<svmp::FE::GlobalIndex>(n_dofs);
    svmp::FE::dofs::DofMap dof_map(1, global_n, local_n);
    std::vector<svmp::FE::GlobalIndex> cell_dofs(n_dofs);
    for (std::size_t i = 0u; i < n_dofs; ++i) {
        cell_dofs[i] = static_cast<svmp::FE::GlobalIndex>(i);
    }
    dof_map.setCellDofs(0, cell_dofs);
    dof_map.setNumDofs(global_n);
    dof_map.setNumLocalDofs(global_n);
    dof_map.finalize();
    return dof_map;
}

[[nodiscard]] std::vector<Real> deterministicScalarCoefficients(std::size_t n_dofs)
{
    std::vector<Real> coeffs(n_dofs);
    for (std::size_t i = 0u; i < n_dofs; ++i) {
        const Real sign = (i % 2u == 0u) ? Real(1.0) : Real(-1.0);
        coeffs[i] = sign * (Real(0.07) + Real(0.011) * static_cast<Real>(i));
    }
    return coeffs;
}

[[nodiscard]] CutQuadratureRule makeReferenceTetraCutRule(
    CutIntegrationSide side,
    std::vector<svmp::FE::geometry::CutQuadraturePoint> points,
    Real parent_measure = Real(1.0) / Real(6.0))
{
    CutQuadratureRule rule;
    rule.kind = CutQuadratureKind::Volume;
    rule.side = side;
    rule.parent_measure = parent_measure;
    rule.measure = Real(0.0);
    for (const auto& qp : points) {
        rule.measure += qp.weight;
    }
    rule.volume_fraction = rule.measure / parent_measure;
    rule.exact_for_constants = true;
    rule.provenance.parent_entity = 0;
    rule.provenance.cut_topology_revision = 101u + static_cast<std::uint64_t>(side);
    rule.provenance.cut_topology_id =
        side == CutIntegrationSide::Negative ? "negative-reference-tetra-cut"
                                             : "positive-reference-tetra-cut";
    rule.points = std::move(points);
    return rule;
}

[[nodiscard]] CutQuadratureRule makeManyPointReferenceTetraCutRule(
    CutIntegrationSide side,
    std::size_t points_per_axis = 4u)
{
    std::vector<svmp::FE::geometry::CutQuadraturePoint> points;
    points.reserve(points_per_axis * points_per_axis * points_per_axis);
    const Real weight = Real(0.0015);
    for (std::size_t i = 0u; i < points_per_axis; ++i) {
        for (std::size_t j = 0u; j < points_per_axis; ++j) {
            for (std::size_t k = 0u; k < points_per_axis; ++k) {
                const Real xi = Real(0.05) + Real(0.10) * static_cast<Real>(i);
                const Real eta = Real(0.04) + Real(0.08) * static_cast<Real>(j);
                const Real zeta = Real(0.03) + Real(0.06) * static_cast<Real>(k);
                points.push_back({{{xi, eta, zeta}}, {{0.0, 0.0, 1.0}}, weight});
            }
        }
    }
    return makeReferenceTetraCutRule(side, std::move(points));
}

void markRuleAsHighOrderImplicit(CutQuadratureRule& rule,
                                 int marker,
                                 const std::string& topology_id,
                                 int quadrature_order)
{
    rule.exact_polynomial_order = quadrature_order;
    rule.curved_geometry = true;
    rule.policy.kind = svmp::FE::geometry::CutQuadratureConstructionKind::MomentFittedImplicit;
    rule.policy.polynomial_order = quadrature_order;
    rule.policy.moment_fitted = true;
    rule.policy.name = "fixed-geometry-high-order-implicit";
    rule.provenance.marker = marker;
    rule.provenance.parent_entity = 0;
    rule.provenance.cut_topology_id = topology_id;
    rule.provenance.cut_topology_revision = 401u;
    rule.provenance.construction =
        svmp::FE::geometry::CutQuadratureConstructionKind::MomentFittedImplicit;
    rule.provenance.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.implicit_geometry_mode = "curved-level-set";
    rule.provenance.implicit_quadrature_backend = "moment-fitted-implicit";
    rule.provenance.implicit_fallback_policy = "none";
    rule.provenance.requested_quadrature_order = quadrature_order;
    rule.provenance.achieved_quadrature_order = quadrature_order;
    rule.frame = svmp::FE::geometry::CutGeometryFrame::Reference;
}

[[nodiscard]] CutQuadratureRule makeHighOrderReferenceTetraInterfaceRule(int marker)
{
    CutQuadratureRule rule;
    rule.kind = CutQuadratureKind::Interface;
    rule.side = CutIntegrationSide::Interface;
    rule.parent_measure = Real(1.0) / Real(6.0);
    rule.points = {
        {{{0.22, 0.18, 0.12}}, {{1.0, 0.0, 0.0}}, Real(0.019)},
        {{{0.24, 0.32, 0.10}}, {{1.0, 0.0, 0.0}}, Real(0.017)},
        {{{0.20, 0.15, 0.30}}, {{1.0, 0.0, 0.0}}, Real(0.016)},
        {{{0.28, 0.20, 0.19}}, {{1.0, 0.0, 0.0}}, Real(0.013)}
    };
    for (const auto& qp : rule.points) {
        rule.measure += qp.weight;
    }
    rule.volume_fraction = Real(0.0);
    rule.exact_for_constants = true;
    rule.provenance_id = "fixed-geometry-interface";
    markRuleAsHighOrderImplicit(rule,
                                marker,
                                "fixed-geometry-interface",
                                /*quadrature_order=*/4);
    return rule;
}

[[nodiscard]] CutQuadratureRule makeManyPointReferenceTetraInterfaceRule(int marker,
                                                                         std::size_t points_per_axis = 4u)
{
    CutQuadratureRule rule;
    rule.kind = CutQuadratureKind::Interface;
    rule.side = CutIntegrationSide::Interface;
    rule.parent_measure = Real(1.0) / Real(6.0);
    rule.points.reserve(points_per_axis * points_per_axis * points_per_axis);
    const Real weight = Real(0.00125);
    for (std::size_t i = 0u; i < points_per_axis; ++i) {
        for (std::size_t j = 0u; j < points_per_axis; ++j) {
            for (std::size_t k = 0u; k < points_per_axis; ++k) {
                const Real xi = Real(0.05) + Real(0.10) * static_cast<Real>(i);
                const Real eta = Real(0.04) + Real(0.08) * static_cast<Real>(j);
                const Real zeta = Real(0.03) + Real(0.06) * static_cast<Real>(k);
                rule.points.push_back({{{xi, eta, zeta}}, {{1.0, 0.0, 0.0}}, weight});
            }
        }
    }
    for (const auto& qp : rule.points) {
        rule.measure += qp.weight;
    }
    rule.volume_fraction = Real(0.0);
    rule.exact_for_constants = true;
    rule.provenance_id = "many-point-fixed-geometry-interface";
    markRuleAsHighOrderImplicit(rule,
                                marker,
                                "many-point-fixed-geometry-interface",
                                /*quadrature_order=*/6);
    return rule;
}

[[nodiscard]] Real quadraticLevelSetAt(const std::array<Real, 3>& x)
{
    return Real(-0.18) +
           x[0] +
           Real(0.35) * x[1] -
           Real(0.25) * x[2] +
           Real(0.40) * x[0] * x[0] +
           Real(0.20) * x[1] * x[1] -
           Real(0.10) * x[2] * x[2] +
           Real(0.15) * x[0] * x[1];
}

[[nodiscard]] AssemblyContext::Point3D pointOnQuadraticLevelSet(Real y, Real z)
{
    const Real a = Real(0.40);
    const Real b = Real(1.0) + Real(0.15) * y;
    const Real c =
        Real(-0.18) +
        Real(0.35) * y -
        Real(0.25) * z +
        Real(0.20) * y * y -
        Real(0.10) * z * z;
    const Real disc = b * b - Real(4.0) * a * c;
    if (!(disc >= Real(0.0))) {
        throw std::runtime_error("pointOnQuadraticLevelSet: no real root");
    }
    const Real x = (-b + std::sqrt(disc)) / (Real(2.0) * a);
    if (!(x >= Real(0.0) && x + y + z <= Real(1.0))) {
        throw std::runtime_error(
            "pointOnQuadraticLevelSet: root outside reference tetrahedron");
    }
    return {{x, y, z}};
}

[[nodiscard]] std::vector<Real> quadraticTetraP2LevelSetCoefficients(
    const svmp::FE::spaces::FunctionSpace& space)
{
    const auto n_dofs = space.dofs_per_element();
    if (n_dofs != svmp::FE::basis::ReferenceNodeLayout::num_nodes(svmp::FE::ElementType::Tetra10)) {
        throw std::runtime_error(
            "quadraticTetraP2LevelSetCoefficients expects a Tetra P2 scalar space");
    }

    std::vector<Real> coeffs(n_dofs, Real(0.0));
    for (std::size_t i = 0u; i < coeffs.size(); ++i) {
        const auto xi =
            svmp::FE::basis::ReferenceNodeLayout::get_node_coords(svmp::FE::ElementType::Tetra10, i);
        coeffs[i] = quadraticLevelSetAt({xi[0], xi[1], xi[2]});
    }
    return coeffs;
}

[[nodiscard]] AssemblyContext::Vector3D normalized3(const AssemblyContext::Vector3D& v)
{
    const Real n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (!(n > Real(1.0e-14))) {
        throw std::runtime_error("normalized3: degenerate vector");
    }
    return {{v[0] / n, v[1] / n, v[2] / n}};
}

[[nodiscard]] CutQuadratureRule makeQuadraticLevelSetReferenceTetraInterfaceRule(
    int marker,
    const svmp::FE::spaces::FunctionSpace& space,
    std::span<const Real> level_set_coefficients)
{
    const auto n_dofs = space.dofs_per_element();
    if (level_set_coefficients.size() != n_dofs) {
        throw std::runtime_error(
            "makeQuadraticLevelSetReferenceTetraInterfaceRule: coefficient size mismatch");
    }
    const std::array<AssemblyContext::Point3D, 4> qpts{{
        pointOnQuadraticLevelSet(Real(0.17), Real(0.11)),
        pointOnQuadraticLevelSet(Real(0.28), Real(0.09)),
        pointOnQuadraticLevelSet(Real(0.12), Real(0.16)),
        pointOnQuadraticLevelSet(Real(0.19), Real(0.25)),
    }};
    const std::array<Real, 4> base_weights{{
        Real(0.019),
        Real(0.017),
        Real(0.016),
        Real(0.013),
    }};

    CutQuadratureRule rule;
    rule.kind = CutQuadratureKind::Interface;
    rule.side = CutIntegrationSide::Interface;
    rule.parent_measure = Real(1.0) / Real(6.0);
    rule.points.reserve(qpts.size());

    const auto& basis = space.element().basis();
    std::vector<Real> values;
    std::vector<svmp::FE::basis::Gradient> gradients;
    std::vector<svmp::FE::basis::Hessian> hessians;
    for (std::size_t q = 0u; q < qpts.size(); ++q) {
        auto qp = qpts[q];
        svmp::FE::math::Vector<Real, 3> xi{qp[0], qp[1], qp[2]};
        basis.evaluate_all(xi, values, gradients, hessians);
        if (values.size() != n_dofs ||
            gradients.size() != n_dofs ||
            hessians.size() != n_dofs) {
            throw std::runtime_error(
                "makeQuadraticLevelSetReferenceTetraInterfaceRule: basis size mismatch");
        }

        AssemblyContext::Vector3D gradient{{0.0, 0.0, 0.0}};
        for (std::size_t a = 0u; a < n_dofs; ++a) {
            const Real coeff = level_set_coefficients[a];
            for (int d = 0; d < 3; ++d) {
                gradient[static_cast<std::size_t>(d)] +=
                    coeff * gradients[a][static_cast<std::size_t>(d)];
            }
        }
        const Real weight=base_weights[q];
        rule.points.push_back({qp, normalized3(gradient), weight});
        rule.measure += weight;
    }
    rule.volume_fraction = Real(0.0);
    rule.exact_for_constants = true;
    rule.provenance_id = "quadrature-local-level-set-shape-interface";
    markRuleAsHighOrderImplicit(rule,
                                marker,
                                "quadrature-local-level-set-shape-interface",
                                /*quadrature_order=*/4);
    return rule;
}

[[nodiscard]] svmp::FE::assembly::CutIntegrationContext
makeQuadraticLevelSetReferenceTetraInterfaceContext(
    int marker,
    const svmp::FE::spaces::FunctionSpace& space,
    std::span<const Real> level_set_coefficients)
{
    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addInterfaceRule(
        makeQuadraticLevelSetReferenceTetraInterfaceRule(
            marker,
            space,
            level_set_coefficients));
    return cut_context;
}

[[nodiscard]] Real levelSetGradientNormAtReferencePoint(
    const svmp::FE::spaces::FunctionSpace& space,
    std::span<const Real> level_set_coefficients,
    const AssemblyContext::Point3D& point)
{
    const auto n_dofs = space.dofs_per_element();
    if (level_set_coefficients.size() != n_dofs) {
        throw std::runtime_error(
            "levelSetGradientNormAtReferencePoint: coefficient size mismatch");
    }

    const auto& basis = space.element().basis();
    std::vector<svmp::FE::basis::Gradient> gradients;
    svmp::FE::math::Vector<Real, 3> xi{point[0], point[1], point[2]};
    basis.evaluate_gradients(xi, gradients);
    if (gradients.size() != n_dofs) {
        throw std::runtime_error(
            "levelSetGradientNormAtReferencePoint: basis gradient size mismatch");
    }

    AssemblyContext::Vector3D gradient{{0.0, 0.0, 0.0}};
    for (std::size_t a = 0u; a < n_dofs; ++a) {
        for (int d = 0; d < 3; ++d) {
            gradient[static_cast<std::size_t>(d)] +=
                level_set_coefficients[a] *
                gradients[a][static_cast<std::size_t>(d)];
        }
    }
    return std::sqrt(gradient[0] * gradient[0] +
                     gradient[1] * gradient[1] +
                     gradient[2] * gradient[2]);
}

[[nodiscard]] Real basisValueAtReferencePoint(
    const svmp::FE::spaces::FunctionSpace& space,
    std::size_t dof,
    const AssemblyContext::Point3D& point)
{
    const auto n_dofs = space.dofs_per_element();
    if (dof >= n_dofs) {
        throw std::runtime_error("basisValueAtReferencePoint: DOF out of range");
    }

    const auto& basis = space.element().basis();
    std::vector<Real> values;
    svmp::FE::math::Vector<Real, 3> xi{point[0], point[1], point[2]};
    basis.evaluate_values(xi, values);
    if (values.size() != n_dofs) {
        throw std::runtime_error(
            "basisValueAtReferencePoint: basis value size mismatch");
    }
    return values[dof];
}

[[nodiscard]] svmp::FE::assembly::CutIntegrationContext
makeQuadraticLevelSetReferenceTetraVolumeShapeFDContext(
    int marker,
    CutIntegrationSide side,
    const svmp::FE::spaces::FunctionSpace& space,
    std::span<const Real> level_set_coefficients,
    int perturb_dof = -1,
    Real perturbation = Real(0.0))
{
    auto volume_rule = makeManyPointReferenceTetraCutRule(side);
    markRuleAsHighOrderImplicit(volume_rule,
                                marker,
                                "quadrature-local-level-set-shape-volume",
                                /*quadrature_order=*/4);

    const auto interface_rule =
        makeQuadraticLevelSetReferenceTetraInterfaceRule(
            marker, space, level_set_coefficients);

    if (perturb_dof >= 0 && perturbation != Real(0.0)) {
        const auto p = static_cast<std::size_t>(perturb_dof);
        const Real side_sign =
            side == CutIntegrationSide::Negative ? Real{-1.0} : Real{1.0};
        for (const auto& qp : interface_rule.points) {
            const Real basis_value =
                basisValueAtReferencePoint(space, p, qp.point);
            const Real grad_norm =
                levelSetGradientNormAtReferencePoint(
                    space, level_set_coefficients, qp.point);
            if (!(grad_norm > Real(1.0e-14))) {
                throw std::runtime_error(
                    "makeQuadraticLevelSetReferenceTetraVolumeShapeFDContext: degenerate level-set gradient");
            }
            const Real delta_weight =
                side_sign * perturbation * basis_value * qp.weight / grad_norm;
            volume_rule.points.push_back(
                svmp::FE::geometry::CutQuadraturePoint{
                    qp.point, qp.normal, delta_weight});
            volume_rule.measure += delta_weight;
        }
        volume_rule.volume_fraction =
            volume_rule.measure / volume_rule.parent_measure;
    }

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.volume_fraction = volume_rule.volume_fraction;
    metadata.side = side;
    metadata.embedded_normal = volume_rule.points.front().normal;
    metadata.cut_topology_id = volume_rule.provenance.cut_topology_id;
    metadata.cut_topology_revision = volume_rule.provenance.cut_topology_revision;

    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addVolumeRule(std::move(metadata), std::move(volume_rule));
    cut_context.addInterfaceRule(interface_rule);
    return cut_context;
}

void populateP1ReferenceTetraCutContext(AssemblyContext& ctx,
                                        const CutQuadratureRule& rule,
                                        const svmp::FE::spaces::FunctionSpace& space,
                                        RequiredData required,
                                        std::span<const Real> constants,
                                        std::span<const Real> solution)
{
    ctx.configure(/*cell_id=*/0, space, space, required);
    ctx.reserve(/*max_dofs=*/static_cast<svmp::FE::LocalIndex>(space.dofs_per_element()),
                static_cast<svmp::FE::LocalIndex>(rule.points.size()),
                /*dim=*/3);

    std::vector<AssemblyContext::Point3D> qpts;
    std::vector<AssemblyContext::Vector3D> normals;
    std::vector<AssemblyContext::Matrix3x3> jacobians;
    std::vector<AssemblyContext::Matrix3x3> inverse_jacobians;
    std::vector<Real> jacobian_dets;
    std::vector<Real> weights;
    std::vector<Real> basis_values;
    std::vector<AssemblyContext::Vector3D> basis_gradients;

    const AssemblyContext::Matrix3x3 identity{{{{1.0, 0.0, 0.0}},
                                               {{0.0, 1.0, 0.0}},
                                               {{0.0, 0.0, 1.0}}}};
    const std::array<AssemblyContext::Vector3D, 4> p1_gradients{{
        {{-1.0, -1.0, -1.0}},
        {{ 1.0,  0.0,  0.0}},
        {{ 0.0,  1.0,  0.0}},
        {{ 0.0,  0.0,  1.0}}}};

    qpts.reserve(rule.points.size());
    normals.reserve(rule.points.size());
    jacobians.reserve(rule.points.size());
    inverse_jacobians.reserve(rule.points.size());
    jacobian_dets.reserve(rule.points.size());
    weights.reserve(rule.points.size());
    basis_values.reserve(rule.points.size() * 4u);
    basis_gradients.reserve(rule.points.size() * 4u);

    for (const auto& qp : rule.points) {
        qpts.push_back(qp.point);
        normals.push_back(qp.normal);
        jacobians.push_back(identity);
        inverse_jacobians.push_back(identity);
        jacobian_dets.push_back(Real(1.0));
        weights.push_back(qp.weight);

        const Real xi = qp.point[0];
        const Real eta = qp.point[1];
        const Real zeta = qp.point[2];
        const std::array<Real, 4> phi{{Real(1.0) - xi - eta - zeta, xi, eta, zeta}};
        for (std::size_t i = 0u; i < phi.size(); ++i) {
            basis_values.push_back(phi[i]);
            basis_gradients.push_back(p1_gradients[i]);
        }
    }

    ctx.setQuadratureData(qpts, weights);
    ctx.setPhysicalPoints(qpts);
    ctx.setJacobianData(jacobians, inverse_jacobians, jacobian_dets);
    ctx.setIntegrationWeights(weights);
    ctx.setNormals(normals);
    ctx.setEntityMeasures(/*cell_diameter=*/std::sqrt(Real(2.0)),
                          rule.measure,
                          /*facet_area=*/Real(0.0));
    ctx.setTestBasisDataQptMajor(/*n_dofs=*/4, basis_values, basis_gradients);
    ctx.setPhysicalGradients(
        basis_gradients, std::span<const AssemblyContext::Vector3D>{});
    ctx.setSolutionCoefficients(solution);
    ctx.setJITConstants(constants);
}

struct ManualResidualTangent {
    std::vector<Real> residual;
    std::vector<Real> tangent;
};

[[nodiscard]] ManualResidualTangent manualReferenceTetraCutResidualTangent(
    const svmp::FE::assembly::CutIntegrationContext& cut_context,
    std::span<const Real> solution)
{
    const CutCellParameterSlots slots;
    ManualResidualTangent manual;
    manual.residual.assign(4u, Real(0.0));
    manual.tangent.assign(16u, Real(0.0));

    const std::array<AssemblyContext::Vector3D, 4> p1_gradients{{
        {{-1.0, -1.0, -1.0}},
        {{ 1.0,  0.0,  0.0}},
        {{ 0.0,  1.0,  0.0}},
        {{ 0.0,  0.0,  1.0}}}};

    for (std::size_t rule_index = 0u; rule_index < cut_context.volumeRules().size(); ++rule_index) {
        const auto& rule = cut_context.volumeRules()[rule_index];
        auto constants = cutCellParametersForRule(
            rule, slots, Real(0.20) + Real(0.05) * static_cast<Real>(rule_index),
            Real(0.01));
        const Real coefficient =
            Real(1.10) +
            constants[slots.volume_fraction] * Real(0.70) +
            constants[slots.side_indicator] * Real(0.05) +
            constants[slots.embedded_normal[0]] * Real(0.20) +
            constants[slots.embedded_normal[1]] * Real(0.10) +
            constants[slots.stabilization_scale] * Real(0.125) +
            constants[slots.quadrature_weight_sensitivity] * Real(0.40);

        for (const auto& qp : rule.points) {
            const Real xi = qp.point[0];
            const Real eta = qp.point[1];
            const Real zeta = qp.point[2];
            const std::array<Real, 4> phi{{Real(1.0) - xi - eta - zeta, xi, eta, zeta}};

            Real u_value = Real(0.0);
            AssemblyContext::Vector3D u_gradient{{0.0, 0.0, 0.0}};
            for (std::size_t j = 0u; j < 4u; ++j) {
                u_value += solution[j] * phi[j];
                u_gradient[0] += solution[j] * p1_gradients[j][0];
                u_gradient[1] += solution[j] * p1_gradients[j][1];
                u_gradient[2] += solution[j] * p1_gradients[j][2];
            }

            for (std::size_t i = 0u; i < 4u; ++i) {
                const Real grad_dot_test =
                    u_gradient[0] * p1_gradients[i][0] +
                    u_gradient[1] * p1_gradients[i][1] +
                    u_gradient[2] * p1_gradients[i][2];
                const Real value_term = (u_value * u_value +
                                         u_value * u_value * u_value * Real(0.125)) * phi[i];
                const Real gradient_term =
                    Real(0.20) * (Real(1.0) + u_value * Real(0.50)) * grad_dot_test;
                manual.residual[i] += qp.weight * coefficient * (value_term + gradient_term);

                for (std::size_t j = 0u; j < 4u; ++j) {
                    const Real grad_trial_dot_test =
                        p1_gradients[j][0] * p1_gradients[i][0] +
                        p1_gradients[j][1] * p1_gradients[i][1] +
                        p1_gradients[j][2] * p1_gradients[i][2];
                    const Real tangent_value =
                        (Real(2.0) * u_value + Real(0.375) * u_value * u_value) *
                        phi[j] * phi[i];
                    const Real tangent_gradient =
                        Real(0.20) *
                        (Real(0.50) * phi[j] * grad_dot_test +
                         (Real(1.0) + u_value * Real(0.50)) * grad_trial_dot_test);
                    manual.tangent[i * 4u + j] +=
                        qp.weight * coefficient * (tangent_value + tangent_gradient);
                }
            }
        }
    }

    return manual;
}

void expectHighOrderCutVolumeJacobianMatchesCentralFD(
    const svmp::FE::assembly::CutIntegrationContext& cut_context,
    int marker,
    CutIntegrationSide side,
    const svmp::FE::spaces::FunctionSpace& space,
    const FormExpr& residual,
    const std::vector<Real>& solution,
    Real eps,
    Real tol)
{
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    const auto n_dofs = dof_map.getNumDofs();

    FormCompiler compiler;
    auto matrix_ir = compiler.compileResidual(residual);
    auto vector_ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel matrix_kernel(
        std::move(matrix_ir), NonlinearKernelOutput::Both);
    SymbolicNonlinearFormKernel vector_kernel(
        std::move(vector_ir), NonlinearKernelOutput::VectorOnly);
    matrix_kernel.resolveInlinableConstitutives();
    vector_kernel.resolveInlinableConstitutives();

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    svmp::FE::assembly::DenseMatrixView jacobian(n_dofs);
    svmp::FE::assembly::DenseVectorView residual_vector(n_dofs);
    jacobian.zero();
    residual_vector.zero();

    assembler.setCurrentSolution(solution);
    const auto assembled = assembler.assembleCutVolumes(
        mesh, cut_context, marker, side, space, space, matrix_kernel,
        &jacobian, &residual_vector, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_EQ(assembled.elements_assembled, svmp::FE::GlobalIndex{1});

    for (svmp::FE::GlobalIndex j = 0; j < n_dofs; ++j) {
        auto solution_plus = solution;
        auto solution_minus = solution;
        solution_plus[static_cast<std::size_t>(j)] += eps;
        solution_minus[static_cast<std::size_t>(j)] -= eps;

        svmp::FE::assembly::DenseVectorView residual_plus(n_dofs);
        svmp::FE::assembly::DenseVectorView residual_minus(n_dofs);
        residual_plus.zero();
        residual_minus.zero();

        assembler.setCurrentSolution(solution_plus);
        (void)assembler.assembleCutVolumes(
            mesh, cut_context, marker, side, space, space, vector_kernel,
            nullptr, &residual_plus, /*assemble_matrix=*/false, /*assemble_vector=*/true);
        assembler.setCurrentSolution(solution_minus);
        (void)assembler.assembleCutVolumes(
            mesh, cut_context, marker, side, space, space, vector_kernel,
            nullptr, &residual_minus, /*assemble_matrix=*/false, /*assemble_vector=*/true);

        for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
            const Real finite_difference =
                (residual_plus.getVectorEntry(i) - residual_minus.getVectorEntry(i)) /
                (Real(2.0) * eps);
            EXPECT_NEAR(jacobian.getMatrixEntry(i, j), finite_difference, tol);
        }
    }
}

void expectHighOrderCutInterfaceJacobianMatchesCentralFD(
    const svmp::FE::assembly::CutIntegrationContext& cut_context,
    const svmp::FE::spaces::FunctionSpace& space,
    const FormExpr& residual,
    const std::vector<Real>& solution,
    Real eps,
    Real tol)
{
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    const auto n_dofs = dof_map.getNumDofs();

    FormCompiler compiler;
    auto matrix_ir = compiler.compileResidual(residual);
    auto vector_ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel matrix_kernel(
        std::move(matrix_ir), NonlinearKernelOutput::Both);
    SymbolicNonlinearFormKernel vector_kernel(
        std::move(vector_ir), NonlinearKernelOutput::VectorOnly);
    matrix_kernel.resolveInlinableConstitutives();
    vector_kernel.resolveInlinableConstitutives();

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    svmp::FE::assembly::DenseMatrixView jacobian(n_dofs);
    svmp::FE::assembly::DenseVectorView residual_vector(n_dofs);
    jacobian.zero();
    residual_vector.zero();

    assembler.setCurrentSolution(solution);
    const auto assembled = assembler.assembleCutInterfaces(
        mesh, cut_context, /*interface_marker=*/-1, space, space, matrix_kernel,
        &jacobian, &residual_vector, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_EQ(assembled.interface_faces_assembled, svmp::FE::GlobalIndex{1});

    for (svmp::FE::GlobalIndex j = 0; j < n_dofs; ++j) {
        auto solution_plus = solution;
        auto solution_minus = solution;
        solution_plus[static_cast<std::size_t>(j)] += eps;
        solution_minus[static_cast<std::size_t>(j)] -= eps;

        svmp::FE::assembly::DenseVectorView residual_plus(n_dofs);
        svmp::FE::assembly::DenseVectorView residual_minus(n_dofs);
        residual_plus.zero();
        residual_minus.zero();

        assembler.setCurrentSolution(solution_plus);
        (void)assembler.assembleCutInterfaces(
            mesh, cut_context, /*interface_marker=*/-1, space, space, vector_kernel,
            nullptr, &residual_plus, /*assemble_matrix=*/false, /*assemble_vector=*/true);
        assembler.setCurrentSolution(solution_minus);
        (void)assembler.assembleCutInterfaces(
            mesh, cut_context, /*interface_marker=*/-1, space, space, vector_kernel,
            nullptr, &residual_minus, /*assemble_matrix=*/false, /*assemble_vector=*/true);

        for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
            const Real finite_difference =
                (residual_plus.getVectorEntry(i) - residual_minus.getVectorEntry(i)) /
                (Real(2.0) * eps);
            EXPECT_NEAR(jacobian.getMatrixEntry(i, j), finite_difference, tol);
        }
    }
}

} // namespace

TEST(CutCellForms, VolumeIntegrationDomainFactoriesAreExplicitValues)
{
    static_assert(!std::is_default_constructible_v<VolumeIntegrationDomain>);
    static_assert(std::is_copy_constructible_v<VolumeIntegrationDomain>);
    static_assert(std::is_copy_assignable_v<VolumeIntegrationDomain>);
    static_assert(std::is_move_constructible_v<VolumeIntegrationDomain>);
    static_assert(std::is_move_assignable_v<VolumeIntegrationDomain>);

    constexpr int marker = 41;
    constexpr int other_marker = 42;
    const auto full = VolumeIntegrationDomain::fullVolume();
    const auto full_same = VolumeIntegrationDomain::fullVolume();
    const auto negative = VolumeIntegrationDomain::cutVolume(
        marker, CutVolumeSide::Negative);
    const auto negative_same = VolumeIntegrationDomain::cutVolume(
        marker, CutVolumeSide::Negative);
    const auto positive = VolumeIntegrationDomain::cutVolume(
        marker, CutVolumeSide::Positive);
    const auto other_marker_negative = VolumeIntegrationDomain::cutVolume(
        other_marker, CutVolumeSide::Negative);

    EXPECT_EQ(full.scope(), VolumeIntegrationScope::FullVolume);
    EXPECT_FALSE(full.interfaceMarker().has_value());
    EXPECT_FALSE(full.side().has_value());

    EXPECT_EQ(negative.scope(), VolumeIntegrationScope::CutVolume);
    ASSERT_TRUE(negative.interfaceMarker().has_value());
    EXPECT_EQ(*negative.interfaceMarker(), marker);
    ASSERT_TRUE(negative.side().has_value());
    EXPECT_EQ(*negative.side(), CutVolumeSide::Negative);

    EXPECT_EQ(full, full_same);
    EXPECT_EQ(negative, negative_same);
    EXPECT_NE(negative, positive);
    EXPECT_NE(negative, other_marker_negative);
    EXPECT_NE(full, negative);

    EXPECT_THROW(
        (void)VolumeIntegrationDomain::cutVolume(
            -1, CutVolumeSide::Negative),
        std::invalid_argument);
    EXPECT_THROW(
        (void)VolumeIntegrationDomain::cutVolume(
            0, static_cast<CutVolumeSide>(0xff)),
        std::invalid_argument);
}

TEST(CutCellForms, VolumeIntegrationDomainLowersToExistingMeasures)
{
    constexpr int negative_marker = 41;
    constexpr int positive_marker = 42;
    svmp::FE::spaces::H1Space space(
        svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto integrand =
        inner(grad(u), grad(v)) + Real(2.0) * u * v;

    const auto selected_full = integrate(
        integrand, VolumeIntegrationDomain::fullVolume());
    const auto direct_full = integrand.dx();
    ASSERT_NE(selected_full.node(), nullptr);
    ASSERT_NE(direct_full.node(), nullptr);
    EXPECT_EQ(selected_full.node()->type(), FormExprType::CellIntegral);
    EXPECT_EQ(selected_full.node()->type(), direct_full.node()->type());
    EXPECT_FALSE(selected_full.node()->interfaceMarker().has_value());
    EXPECT_FALSE(selected_full.node()->cutVolumeSide().has_value());
    EXPECT_EQ(selected_full.toString(), direct_full.toString());

    FormCompiler compiler;
    const auto expect_ir_equivalence =
        [](const FormIR& selected_ir,
           const FormIR& direct_ir,
           IntegralDomain expected_domain,
           int expected_marker,
           CutVolumeSide expected_side) {
            EXPECT_EQ(selected_ir.kind(), FormKind::Bilinear);
            EXPECT_EQ(selected_ir.kind(), direct_ir.kind());
            ASSERT_EQ(selected_ir.terms().size(), 2u);
            ASSERT_EQ(direct_ir.terms().size(), 2u);
            for (std::size_t i = 0; i < selected_ir.terms().size(); ++i) {
                const auto& selected_term = selected_ir.terms()[i];
                const auto& direct_term = direct_ir.terms()[i];
                EXPECT_EQ(selected_term.domain, expected_domain);
                EXPECT_EQ(selected_term.domain, direct_term.domain);
                EXPECT_EQ(selected_term.boundary_marker,
                          direct_term.boundary_marker);
                EXPECT_EQ(selected_term.interface_marker,
                          direct_term.interface_marker);
                EXPECT_EQ(selected_term.cut_volume_side,
                          direct_term.cut_volume_side);
                EXPECT_EQ(selected_term.time_derivative_order,
                          direct_term.time_derivative_order);
                EXPECT_EQ(selected_term.integrand.toString(),
                          direct_term.integrand.toString());
                EXPECT_EQ(selected_term.debug_string,
                          direct_term.debug_string);
                EXPECT_EQ(selected_term.required_data,
                          direct_term.required_data);
                EXPECT_EQ(selected_term.exterior_boundary_measure,
                          direct_term.exterior_boundary_measure);
                if (expected_domain == IntegralDomain::CutVolume) {
                    EXPECT_EQ(selected_term.interface_marker,
                              expected_marker);
                    EXPECT_EQ(selected_term.cut_volume_side,
                              expected_side);
                } else {
                    EXPECT_EQ(selected_term.interface_marker, -1);
                }
            }
        };
    const auto selected_full_ir = compiler.compileBilinear(selected_full);
    const auto direct_full_ir = compiler.compileBilinear(direct_full);
    expect_ir_equivalence(
        selected_full_ir,
        direct_full_ir,
        IntegralDomain::Cell,
        /*expected_marker=*/-1,
        CutVolumeSide::Negative);

    const auto expect_cut_lowering =
        [&](int marker, CutVolumeSide side) {
            const auto domain =
                VolumeIntegrationDomain::cutVolume(marker, side);
            const auto selected = integrate(integrand, domain);
            const auto direct = integrand.dCutVolume(marker, side);
            ASSERT_NE(selected.node(), nullptr);
            ASSERT_NE(direct.node(), nullptr);
            EXPECT_EQ(selected.node()->type(),
                      FormExprType::CutVolumeIntegral);
            EXPECT_EQ(selected.node()->type(), direct.node()->type());
            ASSERT_TRUE(selected.node()->interfaceMarker().has_value());
            ASSERT_TRUE(direct.node()->interfaceMarker().has_value());
            EXPECT_EQ(*selected.node()->interfaceMarker(), marker);
            EXPECT_EQ(selected.node()->interfaceMarker(),
                      direct.node()->interfaceMarker());
            ASSERT_TRUE(selected.node()->cutVolumeSide().has_value());
            ASSERT_TRUE(direct.node()->cutVolumeSide().has_value());
            EXPECT_EQ(*selected.node()->cutVolumeSide(), side);
            EXPECT_EQ(selected.node()->cutVolumeSide(),
                      direct.node()->cutVolumeSide());
            EXPECT_EQ(selected.toString(), direct.toString());

            const auto selected_ir = compiler.compileBilinear(selected);
            const auto direct_ir = compiler.compileBilinear(direct);
            expect_ir_equivalence(
                selected_ir,
                direct_ir,
                IntegralDomain::CutVolume,
                marker,
                side);
        };

    expect_cut_lowering(negative_marker, CutVolumeSide::Negative);
    expect_cut_lowering(positive_marker, CutVolumeSide::Positive);
}

TEST(CutCellForms, CutAdjacentFacetVocabularyReusesInteriorFaceOperators)
{
    constexpr int facet_set_marker = 37;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");

    EXPECT_EQ(cutAdjacentFacetJump(u).toString(), jump(u).toString());
    EXPECT_EQ(cutAdjacentFacetAverage(grad(u)).toString(), avg(grad(u)).toString());
    EXPECT_EQ(cutAdjacentFacetGradientJump(u).toString(), jump(grad(u)).toString());
    EXPECT_EQ(cutAdjacentFacetHessianJump(u).toString(), jump(hessian(u)).toString());
    const auto n_minus = FormExpr::normal().minus();
    EXPECT_EQ(cutAdjacentFacetSecondNormalDerivativeJump(u).toString(),
              inner(jump(hessian(u)), outer(n_minus, n_minus)).toString());

    const auto integrand =
        cutAdjacentFacetJump(u) * cutAdjacentFacetJump(v) +
        cutAdjacentFacetNormalGradientJump(u) * cutAdjacentFacetJump(v);
    const auto residual =
        cutAdjacentFacetIntegral(integrand, facet_set_marker);

    FormCompiler compiler;
    const auto ir = compiler.compileResidual(residual);
    EXPECT_TRUE(ir.hasInteriorFaceTerms());
    ASSERT_EQ(ir.terms().size(), 2u);
    for (const auto& term : ir.terms()) {
        EXPECT_EQ(term.domain, IntegralDomain::InteriorFace);
        EXPECT_EQ(term.interface_marker, facet_set_marker);
        EXPECT_FALSE(term.interior_facet_side.has_value());
    }

    const auto negative_residual = cutAdjacentFacetIntegral(
        integrand, facet_set_marker, CutVolumeSide::Negative);
    const auto negative_ir = compiler.compileResidual(negative_residual);
    ASSERT_EQ(negative_ir.terms().size(), 2u);
    for (const auto& term : negative_ir.terms()) {
        ASSERT_TRUE(term.interior_facet_side.has_value());
        EXPECT_EQ(*term.interior_facet_side, CutVolumeSide::Negative);
    }
    EXPECT_NE(negative_residual.toString().find("_negative"),
              std::string::npos);
    EXPECT_NE(negative_ir.dump().find("dS(37,Negative)"),
              std::string::npos);
    EXPECT_THROW(
        (void)cutAdjacentFacetIntegral(cutAdjacentFacetJump(u), -1),
        std::invalid_argument);
    EXPECT_THROW(
        (void)cutAdjacentFacetIntegral(
            cutAdjacentFacetJump(u), -1, CutVolumeSide::Negative),
        std::invalid_argument);
}

TEST(CutCellForms, CutAdjacentSecondNormalDerivativeJumpRequiresHessians)
{
    constexpr int facet_set_marker = 38;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");

    const auto bilinear = cutAdjacentFacetIntegral(
        cutAdjacentFacetSecondNormalDerivativeJump(u) *
            cutAdjacentFacetSecondNormalDerivativeJump(v),
        facet_set_marker);

    FormCompiler compiler;
    const auto ir = compiler.compileBilinear(bilinear);
    EXPECT_TRUE(ir.hasInteriorFaceTerms());
    EXPECT_TRUE(svmp::FE::assembly::hasFlag(
        ir.requiredData(), svmp::FE::assembly::RequiredData::BasisHessians));
    ASSERT_EQ(ir.terms().size(), 1u);
    EXPECT_EQ(ir.terms().front().domain, IntegralDomain::InteriorFace);
    EXPECT_EQ(ir.terms().front().interface_marker, facet_set_marker);
}

TEST(CutCellForms, GhostPenaltyUsesOnePositiveWeightOnBothTraces)
{
    using namespace svmp::FE;
    constexpr int marker = 39;
    const auto facets = FacetDomain::cutAdjacent(marker);
    assembly::CutFacetSetHandle handle;
    handle.marker = marker;
    handle.facets = {0};
    assembly::CutIntegrationContext cut;
    cut.addFacetSetHandle(std::move(handle));
    const auto material = FormExpr::cellDomainId();
    for (const auto ids : {std::array{4, 1}, std::array{1, 4}}) {
        forms::test::TwoTetraSharedFaceMeshAccess mesh(1.0, ids);
        for (int order : {1, 2}) {
            SCOPED_TRACE(::testing::Message() << "order=" << order << ", materials=" << ids[0] << ',' << ids[1]);
            spaces::H1Space space(ElementType::Tetra4, order);
            const auto node_type = order == 1 ? ElementType::Tetra4 : ElementType::Tetra10;
            const auto n = basis::ReferenceNodeLayout::num_nodes(node_type);
            dofs::DofMap dofs(2, 2 * n, n);
            std::vector<Real> state(2 * n);
            for (int cell = 0; cell < 2; ++cell) {
                std::vector<GlobalIndex> rows(n);
                std::iota(rows.begin(), rows.end(), cell * n);
                dofs.setCellDofs(cell, rows);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto xi = basis::ReferenceNodeLayout::get_node_coords(node_type, i);
                    // s = x + y + z - 1 vanishes on the shared face.
                    const Real s = cell == 0 ? xi[0] + xi[1] + xi[2] - 1 : 2 * xi[2];
                    state[rows[i]] = (cell == 0 ? 2.0 : 1.0) * (order == 1 ? s : s * s);
                }
            }
            dofs.setNumDofs(2 * n);
            dofs.setNumLocalDofs(2 * n);
            dofs.finalize();
            const auto p = TrialFunction(space, "p");
            const auto q = TestFunction(space, "q");
            FormCompiler compiler;
            assembly::StandardAssembler assembler;
            assembler.setDofMap(dofs);
            assembler.setCutIntegrationContext(&cut);
            const auto check = [&](assembly::AssemblyKernel& kernel, Real expected) {
                assembly::DenseMatrixView matrix(2 * n);
                assembler.assembleInteriorFaces(mesh, space, space, kernel, matrix, nullptr, marker);
                Real work = 0;
                for (std::size_t i = 0; i < state.size(); ++i) {
                    for (std::size_t j = 0; j < state.size(); ++j) {
                        EXPECT_NEAR(matrix.getMatrixEntry(i, j), matrix.getMatrixEntry(j, i), 2e-13);
                        work += state[i] * matrix.getMatrixEntry(i, j) * state[j];
                    }
                }
                EXPECT_NEAR(work, expected, 2e-13);
            };
            // h = 1/sqrt(3), area = sqrt(3)/2. For 2s versus s, |[grad p]|² = 3.
            // For 2s² versus s² the first derivatives match and [d_nn p]² = 36.
            const Real geometry = order == 1 ? 0.5 : 2.0;
            for (const bool divide : {false, true}) {
                const auto coefficient = divide ? FormExpr::constant(1.0) : material;
                const auto stiffness = divide ? material : FormExpr{};
                const Real weight = divide ? (1.0 / 4 + 1.0) / 2 : (4.0 + 1.0) / 2;
                const auto penalty = ghostPenalty(p, q, order, coefficient, stiffness, facets);
                FormKernel interpreted(compiler.compileBilinear(penalty));
                check(interpreted, geometry * weight);
#if SVMP_FE_ENABLE_LLVM_JIT
                auto source = std::make_shared<FormKernel>(compiler.compileBilinear(penalty));
                jit::JITKernelWrapper compiled(source, forms::test::makeUnitTestJITOptions());
                check(compiled, geometry * weight);
                ASSERT_TRUE(compiled.isJITReady());
#endif
            }
        }
    }
}

TEST(CutCellForms, GhostPenaltyIsTheHandWrittenFacetPenalty)
{
    constexpr int facet_set_marker = 39;
    const auto facets = FacetDomain::cutAdjacent(facet_set_marker, CutVolumeSide::Negative);
    for (const auto element : {svmp::FE::ElementType::Triangle3, svmp::FE::ElementType::Quad4,
                               svmp::FE::ElementType::Tetra4, svmp::FE::ElementType::Hex8,
                               svmp::FE::ElementType::Wedge6, svmp::FE::ElementType::Pyramid5}) {
        for (const int order : {1, 2}) {
            svmp::FE::spaces::H1Space space(element, order);
            const auto p = TrialFunction(space, "p");
            const auto q = TestFunction(space, "q");
            const auto gamma = FormExpr::constant(2.0) * FormExpr::constant(0.01);
            const auto nu = FormExpr::constant(1.0e-3) + FormExpr::constant(1.0e-12);

            const auto h = avg(hNormal());
            const auto h3 = h * h * h;
            auto expected = (avg(gamma / nu) * h3 * inner(jump(grad(p)), jump(grad(q)))).dS(facets);
            auto undivided = (avg(gamma) * h3 * inner(jump(grad(p)), jump(grad(q)))).dS(facets);
            if (order > 1) {
                const auto n_minus = FormExpr::normal().minus();
                const auto dnn = [&](const FormExpr& e) {
                    return inner(jump(hessian(e)), outer(n_minus, n_minus));
                };
                expected = expected + (avg(gamma / nu) * (h3 * h * h) * dnn(p) * dnn(q)).dS(facets);
                undivided = undivided + (avg(gamma) * (h3 * h * h) * dnn(p) * dnn(q)).dS(facets);
            }
            const auto penalty = ghostPenalty(p, q, order, gamma, nu, facets);
            EXPECT_EQ(penalty.toString(), expected.toString());
            EXPECT_EQ(ghostPenalty(p, q, order, gamma, FormExpr{}, facets).toString(), undivided.toString());

            FormCompiler compiler;
            const auto ir = compiler.compileBilinear(penalty);
            ASSERT_EQ(ir.terms().size(), static_cast<std::size_t>(order));
            for (const auto& term : ir.terms()) {
                EXPECT_EQ(term.domain, IntegralDomain::InteriorFace);
                EXPECT_EQ(term.interface_marker, facet_set_marker);
                ASSERT_TRUE(term.interior_facet_side.has_value());
                EXPECT_EQ(*term.interior_facet_side, CutVolumeSide::Negative);
            }
            EXPECT_EQ(svmp::FE::assembly::hasFlag(ir.requiredData(),
                                                  svmp::FE::assembly::RequiredData::BasisHessians),
                      order > 1);
        }
    }

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, 1);
    const auto p = TrialFunction(space, "p");
    const auto q = TestFunction(space, "q");
    EXPECT_THROW((void)ghostPenalty(p, q, 0, FormExpr::constant(1.0), FormExpr{}, facets),
                 std::invalid_argument);
    EXPECT_THROW((void)ghostPenalty(p, q, 3, FormExpr::constant(1.0), FormExpr{}, facets),
                 std::invalid_argument);
}

TEST(CutCellForms, BuildsParameterBackedCutMetadataTerminals)
{
    CutCellParameterSlots slots;
    slots.volume_fraction = 10;
    slots.side_indicator = 11;
    slots.embedded_normal = {{12, 13, 14}};
    slots.stabilization_scale = 15;
    slots.measure_sensitivity = {{16, 17, 18}};
    slots.normal_sensitivity = {{19, 20, 21}};
    slots.quadrature_weight_sensitivity = 22;

    const auto terminals = cutCellTerminals(slots);
    EXPECT_NE(terminals.volume_fraction.toString().find("param[10]"), std::string::npos);
    EXPECT_NE(terminals.side_indicator.toString().find("param[11]"), std::string::npos);
    EXPECT_NE(terminals.embedded_normal.toString().find("param[12]"), std::string::npos);
    EXPECT_NE(terminals.embedded_normal.toString().find("param[14]"), std::string::npos);
    EXPECT_NE(terminals.stabilization_scale.toString().find("param[15]"), std::string::npos);
    EXPECT_NE(terminals.measure_sensitivity.toString().find("param[16]"), std::string::npos);
    EXPECT_NE(terminals.measure_sensitivity.toString().find("param[18]"), std::string::npos);
    EXPECT_NE(terminals.normal_sensitivity.toString().find("param[19]"), std::string::npos);
    EXPECT_NE(terminals.normal_sensitivity.toString().find("param[21]"), std::string::npos);
    EXPECT_NE(terminals.quadrature_weight_sensitivity.toString().find("param[22]"), std::string::npos);
}

TEST(CutCellForms, CutVolumeIntegralJITMatchesInterpreterOnSameCutQuadrature)
{
    requireLLVMJITOrSkip();

    const auto rule = svmp::FE::geometry::makeAxisAlignedBoxCutVolumeQuadrature(
        {{0.0, 0.0, 0.0}},
        {{1.0, 1.0, 1.0}},
        /*axis=*/0,
        /*cut_coordinate=*/Real(0.25),
        CutIntegrationSide::Negative,
        "jit-volume-plane");
    ASSERT_EQ(rule.kind, CutQuadratureKind::Volume);
    ASSERT_FALSE(rule.points.empty());

    const auto constants = makeCutConstants(
        rule, /*side_indicator=*/Real(-1.0), /*stabilization_scale=*/Real(0.375),
        /*quadrature_weight_sensitivity=*/Real(0.0625));
    auto ctx = makeCutAssemblyContext(rule, constants);
    const auto integrand = cutMetadataIntegrand(/*include_quadrature_normal=*/false);

    const Real expected = manualCutMetadataIntegral(rule, constants, /*include_quadrature_normal=*/false);
    const Real interp = assembleInterpreterCellTotal(integrand, ctx);
    const Real jit = assembleJITCellTotal(integrand, ctx);

    EXPECT_NEAR(interp, expected, 1.0e-13);
    EXPECT_NEAR(jit, expected, 1.0e-13);
    EXPECT_NEAR(jit, interp, 1.0e-13);
}

TEST(CutCellForms, HighOrderGeneratedCutRulesJITMatchInterpreter)
{
    requireLLVMJITOrSkip();

    auto volume_rule = makeManyPointReferenceTetraCutRule(CutIntegrationSide::Negative);
    markRuleAsHighOrderImplicit(volume_rule,
                                /*marker=*/87,
                                "jit-parity-high-order-volume",
                                /*quadrature_order=*/6);
    const auto volume_constants = makeCutConstants(
        volume_rule, /*side_indicator=*/Real(-1.0), /*stabilization_scale=*/Real(0.25),
        /*quadrature_weight_sensitivity=*/Real(0.0625));
    auto volume_ctx = makeCutAssemblyContext(volume_rule, volume_constants);
    const auto volume_integrand = cutMetadataIntegrand(/*include_quadrature_normal=*/false);

    const Real volume_interp = assembleInterpreterCellTotal(volume_integrand, volume_ctx);
    const Real volume_jit = assembleJITCellTotal(volume_integrand, volume_ctx);
    EXPECT_NEAR(volume_jit, volume_interp, Real(1.0e-13));
    expectCompiledPointValuesAreTheInterpreters(volume_integrand, volume_ctx, std::nullopt);

    auto interface_rule = makeManyPointReferenceTetraInterfaceRule(/*marker=*/88);
    const auto interface_constants = makeCutConstants(
        interface_rule, /*side_indicator=*/Real(0.0), /*stabilization_scale=*/Real(0.125),
        /*quadrature_weight_sensitivity=*/Real(0.03125));
    auto interface_ctx = makeCutAssemblyContext(interface_rule, interface_constants);
    const auto interface_integrand =
        cutMetadataIntegrand(/*include_quadrature_normal=*/true) +
        FormExpr::facetArea() * Real(0.015625);

    const Real interface_interp =
        assembleInterpreterInterfaceTotal(interface_integrand, interface_ctx, /*marker=*/88);
    const Real interface_jit =
        assembleJITInterfaceTotal(interface_integrand, interface_ctx, /*marker=*/88);
    EXPECT_NEAR(interface_jit, interface_interp, Real(1.0e-13));
    expectCompiledPointValuesAreTheInterpreters(interface_integrand, interface_ctx, /*marker=*/88);
}

TEST(CutCellForms, CutVolumeIntegralJITCompilerEmitsMarkerSideKernels)
{
    requireLLVMJITOrSkip();

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto residual =
        (Real(2.0) * u * v).dCutVolume(51, CutVolumeSide::Negative) +
        (Real(3.0) * u * v).dCutVolume(51, CutVolumeSide::Positive) +
        (Real(5.0) * u * v).dCutVolume(52, CutVolumeSide::Negative);

    FormCompiler compiler;
    const auto ir = compiler.compileResidual(residual);
    auto jit = svmp::FE::forms::jit::JITCompiler::getOrCreate(
        svmp::FE::forms::test::makeUnitTestJITOptions());
    ASSERT_NE(jit, nullptr);

    const auto compiled = jit->compile(ir);
    ASSERT_TRUE(compiled.ok) << compiled.message;

    bool saw_51_negative = false;
    bool saw_51_positive = false;
    bool saw_52_negative = false;
    for (const auto& kernel : compiled.kernels) {
        ASSERT_NE(kernel.address, std::uintptr_t{0});
        EXPECT_EQ(kernel.domain, IntegralDomain::CutVolume);
        if (kernel.interface_marker == 51 &&
            kernel.cut_volume_side == CutVolumeSide::Negative) {
            saw_51_negative = true;
        }
        if (kernel.interface_marker == 51 &&
            kernel.cut_volume_side == CutVolumeSide::Positive) {
            saw_51_positive = true;
        }
        if (kernel.interface_marker == 52 &&
            kernel.cut_volume_side == CutVolumeSide::Negative) {
            saw_52_negative = true;
        }
    }

    EXPECT_TRUE(saw_51_negative);
    EXPECT_TRUE(saw_51_positive);
    EXPECT_TRUE(saw_52_negative);
}

TEST(CutCellForms, SymbolicTangentPreservesCutVolumeMeasure)
{
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto residual =
        ((u * u + Real(0.25) * u) * v).dCutVolume(73, CutVolumeSide::Positive);

    FormCompiler compiler;
    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);

    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());
    const auto& tangent = kernel.tangentIR();
    ASSERT_TRUE(tangent.isCompiled());
    EXPECT_TRUE(tangent.hasCutVolumeTerms());
    EXPECT_FALSE(tangent.hasCellTerms());
    ASSERT_FALSE(tangent.terms().empty());
    for (const auto& term : tangent.terms()) {
        EXPECT_EQ(term.domain, IntegralDomain::CutVolume);
        EXPECT_EQ(term.interface_marker, 73);
        EXPECT_EQ(term.cut_volume_side, CutVolumeSide::Positive);
    }
}

TEST(CutCellForms, SymbolicTangentCacheSeparatesCutVolumeSides)
{
    constexpr int marker = 74;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto nonlinear_integrand = (u * u + Real(0.25) * u) * v;

    FormCompiler compiler;
    auto negative_ir = compiler.compileResidual(
        nonlinear_integrand.dCutVolume(marker, CutVolumeSide::Negative));
    SymbolicNonlinearFormKernel negative_kernel(
        std::move(negative_ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(negative_kernel.resolveInlinableConstitutives());

    const auto& negative_tangent = negative_kernel.tangentIR();
    ASSERT_FALSE(negative_tangent.terms().empty());
    for (const auto& term : negative_tangent.terms()) {
        EXPECT_EQ(term.domain, IntegralDomain::CutVolume);
        EXPECT_EQ(term.interface_marker, marker);
        EXPECT_EQ(term.cut_volume_side, CutVolumeSide::Negative);
    }

    auto positive_ir = compiler.compileResidual(
        nonlinear_integrand.dCutVolume(marker, CutVolumeSide::Positive));
    SymbolicNonlinearFormKernel positive_kernel(
        std::move(positive_ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(positive_kernel.resolveInlinableConstitutives());

    const auto& positive_tangent = positive_kernel.tangentIR();
    ASSERT_FALSE(positive_tangent.terms().empty());
    for (const auto& term : positive_tangent.terms()) {
        EXPECT_EQ(term.domain, IntegralDomain::CutVolume);
        EXPECT_EQ(term.interface_marker, marker);
        EXPECT_EQ(term.cut_volume_side, CutVolumeSide::Positive);
    }
}

TEST(CutCellForms, HighOrderCutVolumeTangentMatchesFixedGeometryFiniteDifference)
{
    constexpr int marker = 81;
    auto rule = makeReferenceTetraCutRule(
        CutIntegrationSide::Negative,
        {
            {{{0.10, 0.20, 0.15}}, {{0.0, 0.0, 1.0}}, Real(0.010)},
            {{{0.28, 0.12, 0.18}}, {{0.0, 0.0, 1.0}}, Real(0.012)},
            {{{0.18, 0.30, 0.11}}, {{0.0, 0.0, 1.0}}, Real(0.014)},
            {{{0.12, 0.15, 0.32}}, {{0.0, 0.0, 1.0}}, Real(0.011)},
            {{{0.24, 0.18, 0.20}}, {{0.0, 0.0, 1.0}}, Real(0.009)}
        });
    markRuleAsHighOrderImplicit(rule,
                                marker,
                                "fixed-geometry-volume",
                                /*quadrature_order=*/4);

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.side = CutIntegrationSide::Negative;
    metadata.embedded_normal = rule.points.front().normal;
    metadata.cut_topology_id = rule.provenance.cut_topology_id;
    metadata.cut_topology_revision = rule.provenance.cut_topology_revision;

    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addVolumeRule(std::move(metadata), std::move(rule));

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto x = FormExpr::coordinate();
    const auto terminals = cutCellTerminals();
    const auto coefficient =
        FormExpr::constant(Real(1.15)) +
        terminals.volume_fraction * Real(0.35) +
        terminals.side_indicator * Real(0.075) +
        x.component(0) * Real(0.20) +
        x.component(1) * Real(0.10);
    const auto residual =
        (coefficient *
         ((u * u + u * u * u * Real(0.08)) * v +
          Real(0.12) * (FormExpr::constant(Real(1.0)) + u * Real(0.25)) *
              inner(grad(u), grad(v)))).dCutVolume(marker, CutVolumeSide::Negative);

    expectHighOrderCutVolumeJacobianMatchesCentralFD(
        cut_context,
        marker,
        CutIntegrationSide::Negative,
        space,
        residual,
        deterministicScalarCoefficients(space.dofs_per_element()),
        /*eps=*/Real(2.0e-6),
        /*tol=*/Real(2.0e-6));
}

TEST(CutCellForms, HighOrderCutVolumeManyPointRuleKeepsBasisEvaluation)
{
    constexpr int marker = 83;
    auto rule = makeManyPointReferenceTetraCutRule(CutIntegrationSide::Negative);
    markRuleAsHighOrderImplicit(rule,
                                marker,
                                "many-point-fixed-geometry-volume",
                                /*quadrature_order=*/6);
    const Real expected_measure = rule.measure;

    std::vector<Real> expected(16u, Real(0.0));
    for (const auto& qp : rule.points) {
        const Real xi = qp.point[0];
        const Real eta = qp.point[1];
        const Real zeta = qp.point[2];
        const std::array<Real, 4> phi{{
            Real(1.0) - xi - eta - zeta,
            xi,
            eta,
            zeta}};
        for (std::size_t i = 0u; i < phi.size(); ++i) {
            for (std::size_t j = 0u; j < phi.size(); ++j) {
                expected[i * phi.size() + j] += qp.weight * phi[i] * phi[j];
            }
        }
    }

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.side = CutIntegrationSide::Negative;
    metadata.embedded_normal = rule.points.front().normal;
    metadata.cut_topology_id = rule.provenance.cut_topology_id;
    metadata.cut_topology_revision = rule.provenance.cut_topology_revision;

    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addVolumeRule(std::move(metadata), std::move(rule));

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    svmp::FE::assembly::DenseMatrixView mass(dof_map.getNumDofs());
    mass.zero();

    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    FormCompiler compiler;
    FormKernel kernel(
        compiler.compileBilinear((u * v).dCutVolume(marker, CutVolumeSide::Negative)));

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    const auto assembled = assembler.assembleCutVolumes(
        mesh, cut_context, marker, CutIntegrationSide::Negative, space, space, kernel,
        &mass, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);

    ASSERT_EQ(assembled.elements_assembled, svmp::FE::GlobalIndex{1});
    ASSERT_EQ(cut_context.volumeRules().front().points.size(), 64u);
    Real assembled_measure = Real(0.0);
    for (svmp::FE::GlobalIndex i = 0; i < dof_map.getNumDofs(); ++i) {
        for (svmp::FE::GlobalIndex j = 0; j < dof_map.getNumDofs(); ++j) {
            const auto idx = static_cast<std::size_t>(i * dof_map.getNumDofs() + j);
            const Real entry = mass.getMatrixEntry(i, j);
            EXPECT_NEAR(entry, expected[idx], Real(1.0e-13));
            assembled_measure += entry;
        }
    }
    EXPECT_NEAR(assembled_measure, expected_measure, Real(1.0e-13));
}

TEST(CutCellForms, HighOrderCutVolumePolynomialMomentsMatchGeneratedRule)
{
    constexpr int marker = 85;
    auto rule = makeManyPointReferenceTetraCutRule(CutIntegrationSide::Negative);
    markRuleAsHighOrderImplicit(rule,
                                marker,
                                "polynomial-moment-fixed-geometry-volume",
                                /*quadrature_order=*/6);

    Real expected_linear = Real(0.0);
    Real expected_quadratic = Real(0.0);
    for (const auto& qp : rule.points) {
        const Real x = qp.point[0];
        const Real y = qp.point[1];
        const Real z = qp.point[2];
        expected_linear += qp.weight * (x + Real(2.0) * y - Real(0.5) * z);
        expected_quadratic += qp.weight * (x * x + y * z + Real(0.25));
    }

    svmp::FE::assembly::CutCellAssemblyMetadata metadata;
    metadata.parent_entity = 0;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.side = CutIntegrationSide::Negative;
    metadata.embedded_normal = rule.points.front().normal;
    metadata.cut_topology_id = rule.provenance.cut_topology_id;
    metadata.cut_topology_revision = rule.provenance.cut_topology_revision;

    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addVolumeRule(std::move(metadata), std::move(rule));

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto x = FormExpr::coordinate();

    const auto assemble_moment = [&](const FormExpr& coefficient) {
        FormCompiler compiler;
        FormKernel kernel(
            compiler.compileBilinear((coefficient * u * v).dCutVolume(marker, CutVolumeSide::Negative)));
        svmp::FE::assembly::DenseMatrixView mass(dof_map.getNumDofs());
        mass.zero();
        const auto assembled = assembler.assembleCutVolumes(
            mesh, cut_context, marker, CutIntegrationSide::Negative, space, space, kernel,
            &mass, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);
        EXPECT_EQ(assembled.elements_assembled, svmp::FE::GlobalIndex{1});
        Real sum = Real(0.0);
        for (svmp::FE::GlobalIndex i = 0; i < dof_map.getNumDofs(); ++i) {
            for (svmp::FE::GlobalIndex j = 0; j < dof_map.getNumDofs(); ++j) {
                sum += mass.getMatrixEntry(i, j);
            }
        }
        return sum;
    };

    const auto linear =
        x.component(0) + Real(2.0) * x.component(1) - Real(0.5) * x.component(2);
    const auto quadratic =
        x.component(0) * x.component(0) +
        x.component(1) * x.component(2) +
        FormExpr::constant(Real(0.25));

    EXPECT_NEAR(assemble_moment(linear), expected_linear, Real(1.0e-13));
    EXPECT_NEAR(assemble_moment(quadratic), expected_quadratic, Real(1.0e-13));
}

TEST(CutCellForms, HighOrderCutInterfaceTangentMatchesFixedGeometryFiniteDifference)
{
    constexpr int marker = 82;
    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addInterfaceRule(makeHighOrderReferenceTetraInterfaceRule(marker));

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto x = FormExpr::coordinate();
    const auto n = FormExpr::normal();
    const auto coefficient =
        FormExpr::constant(Real(0.80)) +
        x.component(0) * Real(0.15) +
        x.component(1) * Real(0.05) +
        n.component(0) * Real(0.10);
    const auto residual =
        (coefficient * (u * u + u * Real(0.20)) * v +
         Real(0.06) * (FormExpr::constant(Real(1.0)) + u * Real(0.15)) *
             inner(grad(u), n) * v).dI(marker);

    expectHighOrderCutInterfaceJacobianMatchesCentralFD(
        cut_context,
        space,
        residual,
        deterministicScalarCoefficients(space.dofs_per_element()),
        /*eps=*/Real(2.0e-6),
        /*tol=*/Real(2.0e-6));
}

namespace {
enum class MovingMeasure { ChordArea, VolumeFraction, SquaredFraction, ActiveWall };

enum class CutSelection { Matching, OtherMarker, OppositeSide };

struct MovingCutOptions {
    bool compiled{};
    CutSelection selection{CutSelection::Matching};
    int tetra_order{};
    bool fused_volume{};
};

void checkMovingCutMeasure(MovingMeasure measure, bool positive, const MovingCutOptions& settings = {})
{
    const auto [compiled, selection, tetra_order, fused_volume] = settings;
    using namespace svmp::FE;
    namespace a = assembly;
    namespace it = interfaces;
    namespace fixture = svmp::FE::testing::quad_cut;
    constexpr int cut_marker = 43, wall_marker = 7, subset_marker = 61;
    constexpr FieldId field = 4;
    const auto side = positive ? CutIntegrationSide::Positive : CutIntegrationSide::Negative;
    const auto form_side = positive ? CutVolumeSide::Positive : CutVolumeSide::Negative;
    class TetraWall final : public test::SingleTetraMeshAccess {
    public:
        GlobalIndex numBoundaryFaces() const override { return 1; }
        LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override { return 0; }
        int getBoundaryFaceMarker(GlobalIndex) const override { return 7; }
        void forEachBoundaryFace(int marker, std::function<void(GlobalIndex, GlobalIndex)> callback) const override {
            if (marker < 0 || marker == 7) callback(0, 0);
        }
    } tetra;
    fixture::SingleQuadBoundaryMesh quad(wall_marker);
    const a::IMeshAccess& mesh = tetra_order ? static_cast<const a::IMeshAccess&>(tetra) : quad;
    const auto type = mesh.getCellType(0);
    spaces::H1Space space(type, 1);
    auto dofs = createSingleCellDofMap(4);
    const auto u = TrialFunction(space, "phi"), v = TestFunction(space, "v");
    // The zero source slot makes the primal integrand exactly 1, while the
    // residual retains its declared nonlinear field and test space.
    auto integrand = (1. + FormExpr::parameterRef(9) * u) * v;
    const int fraction_power = measure == MovingMeasure::VolumeFraction ? 1 : measure == MovingMeasure::SquaredFraction ? 2 : 0;
    if (fraction_power != 0) integrand = pow(cutVolumeFraction(), fraction_power) * integrand;
    const bool wall = measure == MovingMeasure::ActiveWall;
    auto residual = wall ? integrand.dExteriorBoundary(
        ExteriorBoundaryMeasure::generatedActiveSubset(wall_marker, subset_marker))
                               : integrand.dCutVolume(cut_marker, form_side);
    if (fraction_power) residual = residual + v.dCutVolume(cut_marker + 1, form_side);
    FormCompiler compiler, frozen;
    auto options = compiler.options();
    options.geometry_sensitivity.mode = GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        {.level_set_field = field, .interface_marker = cut_marker + (selection == CutSelection::OtherMarker),
         .side = selection == CutSelection::OppositeSide
             ? (positive ? CutVolumeSide::Negative : CutVolumeSide::Positive) : form_side});
    compiler.setOptions(options);
    auto tangent = std::make_shared<SymbolicNonlinearFormKernel>(compiler.compileResidual(residual), NonlinearKernelOutput::Both);
    SymbolicNonlinearFormKernel primal(frozen.compileResidual(residual), NonlinearKernelOutput::VectorOnly);
    tangent->resolveInlinableConstitutives();
    primal.resolveInlinableConstitutives();
    std::unique_ptr<jit::JITKernelWrapper> compiled_tangent;
    if (compiled) {
        JITOptions options;
        options.enable = true;
        options.specialization.enable = false;
        compiled_tangent = std::make_unique<jit::JITKernelWrapper>(tangent, options);
        const auto eligibility = jit::canCompile(tangent->tangentIR());
        ASSERT_TRUE(eligibility.ok) << (eligibility.first_issue ? eligibility.first_issue->message : "");
    }
    a::AssemblyKernel& derivative = compiled_tangent ? static_cast<a::AssemblyKernel&>(*compiled_tangent) : *tangent;

    const auto evaluate = [&](const std::array<Real, 4>& phi, bool matrix) {
        auto request = fixture::interfaceRequest(cut_marker);
        it::LevelSetInterfaceDomain domain(request);
        it::LevelSetCellCutInput input;
        input.element_type = type;
        input.parent_cell = 0;
        for (int i = 0; i < 4; ++i) {
            const auto xi = basis::ReferenceNodeLayout::get_node_coords(type, i);
            input.node_coordinates.push_back({xi[0], xi[1], xi[2]});
        }
        input.level_set_values.assign(phi.begin(), phi.end());
        if (tetra_order) it::appendLinearLevelSetCellCut3D(domain, input);
        else it::appendLinearLevelSetCellCut2D(domain, input);
        a::CutIntegrationContext context;
        context.addGeneratedInterfaceDomain(domain);
        if (wall) {
            const auto contact = it::buildGeneratedInterfaceBoundaryIntersectionDomain(
                fixture::contactRequest(cut_marker, wall_marker), domain, mesh);
            auto active = fixture::activeRequest(cut_marker, wall_marker, side);
            active.active_boundary_marker = subset_marker;
            if (tetra_order) active.quadrature_order = tetra_order;
            it::GeneratedActiveBoundaryScalarField source;
            source.value_at_node = [&](GlobalIndex node) { return phi.at(node); };
            context.addGeneratedActiveBoundaryDomain(it::buildGeneratedActiveBoundaryDomain(
                active, domain, contact, mesh, source));
        }
        const std::array<a::FieldSolutionAccess, 1> access{{{
            .field = field, .space = &space, .dof_map = &dofs,
            .coefficient_source = a::FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = phi, .prescribed_revision = 1}}};
        const std::array<Real, 10> globals{};
        a::StandardAssembler assembler;
        assembler.setDofMap(dofs);
        assembler.setFieldSolutionAccess(access);
        assembler.setCurrentSolution(phi);
        assembler.setJITConstants(globals);
        a::DenseMatrixView jac(4);
        a::DenseVectorView load(4);
        a::AssemblyKernel& kernel = matrix ? derivative : primal;
        if (!wall) {
            if (fused_volume) {
                const std::array<a::FusedCellTerm, 1> terms{{{
                    .test_space = &space, .trial_space = &space, .kernel = &kernel,
                    .row_dof_map = &dofs, .col_dof_map = &dofs, .matrix_view = matrix ? &jac : nullptr,
                    .vector_view = &load, .assemble_matrix = matrix, .assemble_vector = true}}};
                assembler.assembleCutVolumesFused(mesh, context, cut_marker, side, terms);
            } else {
                assembler.assembleCutVolumes(mesh, context, cut_marker, side, space, space, kernel,
                                             matrix ? &jac : nullptr, &load, matrix, true);
            }
        }
        if (matrix || wall) {
            assembler.assembleCutInterfaces(mesh, context, wall ? subset_marker : cut_marker,
                                            space, space, kernel, matrix ? &jac : nullptr,
                                            wall ? &load : nullptr, matrix, wall);
        }
        if (matrix && fraction_power) {
            // The same kernel has a constant source on a different, held-fixed rule.
            // That marker has no source interface and needs no fraction derivative.
            a::CutIntegrationContext fixed;
            const auto& rules = context.volumeRules();
            auto rule = *std::find_if(rules.begin(), rules.end(), [&](const auto& r) { return r.side == side; });
            rule.provenance.marker = cut_marker + 1;
            a::CutCellAssemblyMetadata metadata;
            metadata.parent_entity = 0;
            metadata.side = side;
            metadata.volume_fraction = rule.volume_fraction;
            fixed.addGeneratedVolumeRule(cut_marker + 1, metadata, rule);
            a::DenseMatrixView fixed_matrix(4);
            a::DenseVectorView fixed_load(4);
            assembler.assembleCutVolumes(mesh, fixed, cut_marker + 1, side, space, space, kernel,
                                         &fixed_matrix, &fixed_load, true, true);
            Real total = 0.;
            for (int i = 0; i < 4; ++i) {
                total += fixed_load.getVectorEntry(i);
                for (int j = 0; j < 4; ++j) EXPECT_DOUBLE_EQ(fixed_matrix.getMatrixEntry(i, j), 0.);
            }
            EXPECT_NEAR(total, rule.volume_fraction / (tetra_order ? 6. : 1.), 2.e-14);
        }
        struct Result { std::array<Real, 4> load{}; std::array<std::array<Real, 4>, 4> jacobian{}; } result;
        for (int i = 0; i < 4; ++i) {
            result.load[i] = load.getVectorEntry(i);
            for (int j = 0; j < 4; ++j) result.jacobian[i][j] = jac.getMatrixEntry(i, j);
        }
        return result;
    };

    // On the unit square, x+y-1/2 cuts a triangle of area 1/8. The
    // perturbation xy vanishes on both cut edges, so its chord is unchanged.
    // For x-1/4+t, the negative area and bottom-edge length both equal 1/4-t.
    const bool chord = measure == MovingMeasure::ChordArea;
    auto phi = chord ? std::array{-.5, .5, 1.5, .5} : std::array{-.25, .75, .75, -.25};
    if (tetra_order) phi = {-.25, .75, -.25, -.25};
    const auto direction = chord ? std::array{0., 0., 1., 0.} : std::array{1., 1., 1., 1.};
    const Real sign = positive ? 1. : -1.;
    const Real fraction = tetra_order && !wall ? (positive ? 27./64 : 37./64) : (positive ? .75 : .25);
    // Tet4 has reference volume 1/6. Its positive phase is a tetrahedron of side 3/4+t.
    const Real parent_volume = tetra_order ? 1./6 : 1.;
    const Real fraction_rate = sign * (tetra_order && !wall ? 27./16 : 1.);
    const Real expected_value = tetra_order && wall ? (positive ? 9./32 : 7./32) :
        chord ? (positive ? .875 : .125) : parent_volume * std::pow(fraction, fraction_power + 1);
    const Real expected_derivative = tetra_order && wall ? .75 * sign : chord ? 0. :
        parent_volume * (fraction_power + 1) * std::pow(fraction, fraction_power) * fraction_rate;
    const auto base = evaluate(phi, true);
    constexpr Real h = 1.e-6;
    auto plus = phi, minus = phi;
    for (int j = 0; j < 4; ++j) {
        plus[j] += h * direction[j];
        minus[j] -= h * direction[j];
    }
    const auto plus_load = evaluate(plus, false).load, minus_load = evaluate(minus, false).load;
    Real sum_derivative = 0;
    for (int i = 0; i < 4; ++i) {
        const Real difference = (plus_load[i] - minus_load[i]) / (2*h);
        const Real action = std::inner_product(base.jacobian[i].begin(), base.jacobian[i].end(), direction.begin(), 0.);
        EXPECT_NEAR(action, selection == CutSelection::Matching ? difference : 0., 2.e-9) << "test row " << i;
        sum_derivative += action;
    }
    EXPECT_NEAR(std::accumulate(base.load.begin(), base.load.end(), 0.), expected_value, 2.e-14);
    EXPECT_NEAR(sum_derivative, selection == CutSelection::Matching ? expected_derivative : 0., 2.e-12);
    if (compiled_tangent) {
        if (fraction_power) EXPECT_TRUE(compiled_tangent->hasCompiledTangentDispatch(IntegralDomain::CutVolume, cut_marker));
        EXPECT_TRUE(compiled_tangent->hasCompiledTangentDispatch(IntegralDomain::InterfaceFace, wall ? subset_marker : cut_marker));
    }
}
} // namespace

TEST(CutCellForms, CutVolumeTangentUsesRetainedChordMotion) {
    for (const bool positive : {false, true}) checkMovingCutMeasure(MovingMeasure::ChordArea, positive);
}

TEST(CutCellForms, CutVolumeTangentDifferentiatesItsRuleLocalFraction) {
    for (const bool positive : {false, true}) {
        for (const bool fused : {false, true}) {
            for (auto measure : {MovingMeasure::VolumeFraction, MovingMeasure::SquaredFraction}) {
                checkMovingCutMeasure(measure, positive, {.fused_volume = fused});
            }
        }
    }
}

TEST(CutCellForms, TetrahedralRuleLocalFractionUsesTheReferenceParentVolume) {
    for (const bool positive : {false, true}) {
        checkMovingCutMeasure(MovingMeasure::VolumeFraction, positive, {.tetra_order = 2});
        checkMovingCutMeasure(MovingMeasure::SquaredFraction, positive, {.tetra_order = 2, .fused_volume = true});
    }
}

TEST(CutCellForms, CompiledCutVolumeFractionIncludesItsInteriorAndBoundaryTerms) {
    requireLLVMJITOrSkip();
    for (const bool positive : {false, true}) {
        for (auto measure : {MovingMeasure::VolumeFraction, MovingMeasure::SquaredFraction}) {
            checkMovingCutMeasure(measure, positive, {.compiled = true});
        }
    }
}

TEST(CutCellForms, ActiveWallTangentUsesItsSourceInterfaceAcrossDistinctMarkers) {
    for (const bool positive : {false, true}) {
        for (const auto selection : {CutSelection::Matching, CutSelection::OtherMarker, CutSelection::OppositeSide}) {
            checkMovingCutMeasure(MovingMeasure::ActiveWall, positive, {.selection = selection});
        }
    }
}

TEST(CutCellForms, TetrahedralClippedWallTangentTracksEveryFanTriangleAtEachRuleOrder) {
    for (const bool positive : {false, true}) {
        for (int order = 1; order <= 5; ++order) {
            checkMovingCutMeasure(MovingMeasure::ActiveWall, positive, {.tetra_order = order});
        }
    }
}

TEST(CutCellForms, CompiledCutVolumeChordAndActiveWallFollowRegeneratedGeometry) {
    requireLLVMJITOrSkip();
    for (const bool positive : {false, true}) {
        checkMovingCutMeasure(MovingMeasure::ChordArea, positive, {.compiled = true});
        checkMovingCutMeasure(MovingMeasure::ActiveWall, positive, {.compiled = true});
    }
}

enum class TractionLoad { Pressure, PlanarSum, NormalSize, PositiveNormal, History, TestGradient };

struct TractionCase {
    TractionLoad load = TractionLoad::Pressure;
    std::array<Real, 4> signed_values{{-.25, .75, -.25, -.25}};
    int order = 2;
    Real isovalue = 0;
    bool stale_source = false;
    bool jit = false;
};

// Every perturbation rebuilds the production LinearCorner fragment and remaps the
// residual at its own locations, normals and weights. The FD uses a frozen kernel.
void checkRegeneratedSurfaceTangent(const svmp::FE::assembly::IMeshAccess &mesh, const TractionCase &setup = {})
{
    const auto &[load, signed_values, order, isovalue, stale, jit] = setup;
    const bool planar_sum = load == TractionLoad::PlanarSum;
    const bool normal_size = load == TractionLoad::NormalSize;
    const bool positive_normal = load == TractionLoad::PositiveNormal;
    const bool history = load == TractionLoad::History;
    const bool test_gradient = load == TractionLoad::TestGradient;
    auto origin = signed_values;
    namespace a = svmp::FE::assembly;
    namespace f = svmp::FE::forms;
    namespace it = svmp::FE::interfaces;
    using namespace svmp::FE;
    constexpr int marker = 43;
    constexpr FieldId field = 17;
    const auto cell_type = mesh.getCellType(0);
    const bool quad = cell_type == ElementType::Quad4 || cell_type == ElementType::Quad9;
    const auto type = mesh.dimension() == 3 ? ElementType::Tetra4
                      : quad                ? ElementType::Quad4
                                            : ElementType::Triangle3;
    spaces::H1Space space(type, 1);
    const auto phi = f::TrialFunction(space, "phi"), v = f::TestFunction(space, "v");
    const auto x = f::FormExpr::coordinate();
    const auto n = f::FormExpr::normal();
    auto pressure = f::FormExpr::constant(1.) + phi * phi;
    if (!planar_sum) {
        pressure = pressure + .07 * f::FormExpr::referenceCellCoordinate().component(0) +
                   .1 * f::FormExpr::jacobianDeterminant();
        if (jit) {
            pressure = pressure + .3 * x.component(0) * x.component(0) - .2 * x.component(1) +
                       .4 * x.component(2) * x.component(2) + .5 * x.component(2);
        } else {
            pressure = pressure + f::FormExpr::coefficient("spatial pressure",
                f::ScalarCoefficient([](Real x, Real y, Real z) {
                    return .3 * x * x - .2 * y + .4 * z * z + .5 * z;
                }));
        }
    }
    auto traction = pressure * n.component(0);
    if (!planar_sum) {
        traction = traction + .4 * n.component(1);
    }
    if (mesh.dimension() == 3 && !planar_sum) {
        traction = traction - .25 * n.component(2);
    }
    if (normal_size) {
        traction = f::hNormal() * (1. + phi * phi);
    }
    if (positive_normal) {
        traction = pressure * (n.component(0) + .4 * n.component(1)).plus();
    }
    if (history) {
        traction = (1. + f::FormExpr::previousSolution()) * traction;
    }
    const auto residual = (traction * (test_gradient ? f::grad(v).component(0) : v)).dI(marker);
    f::FormCompiler compiler, frozen;
    auto options = compiler.options();
    options.geometry_sensitivity.mode = f::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        {.level_set_field = field, .interface_marker = marker, .side = f::CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));
    auto tangent = std::make_shared<f::SymbolicNonlinearFormKernel>(compiler.compileResidual(residual),
                                                                    f::NonlinearKernelOutput::Both);
    f::SymbolicNonlinearFormKernel force(frozen.compileResidual(residual),
                                         f::NonlinearKernelOutput::VectorOnly);
    tangent->resolveInlinableConstitutives();
    force.resolveInlinableConstitutives();
    std::unique_ptr<f::jit::JITKernelWrapper> jit_tangent;
    if (jit) {
        f::JITOptions jit_options;
        jit_options.enable = true;
        jit_options.specialization.enable = false;
        jit_tangent = std::make_unique<f::jit::JITKernelWrapper>(tangent, jit_options);
        const auto result = f::jit::canCompile(tangent->tangentIR());
        ASSERT_TRUE(result.ok) << (result.first_issue ? result.first_issue->message : "");
    }
    a::AssemblyKernel &matrix_kernel = jit_tangent ? static_cast<a::AssemblyKernel &>(*jit_tangent) : *tangent;
    auto dofs = createSingleCellDofMap(space.dofs_per_element());
    const int count = static_cast<int>(space.dofs_per_element());
    for (auto &value : origin) {
        value += isovalue;
    }
    const auto evaluate = [&](const std::array<Real, 4> &p, bool matrix) {
        it::CutInterfaceDomainRequest request;
        request.interface_marker = marker;
        request.source = it::LevelSetInterfaceSource::fromField(field, 1u, 1u);
        request.quadrature_order = order;
        request.isovalue = isovalue;
        it::LevelSetCellCutInput input;
        input.parent_cell = 0;
        input.element_type = type;
        for (int i = 0; i < count; ++i) {
            const auto xi = basis::ReferenceNodeLayout::get_node_coords(type, i);
            input.node_coordinates.push_back({xi[0], xi[1], xi[2]});
        }
        input.level_set_values.assign(p.begin(), p.begin() + count);
        if (stale) {
            for (auto &value : input.level_set_values) {
                value += .01;
            }
        }
        auto cut = mesh.dimension() == 2 ? it::cutLinearLevelSetCell2D(request, input)
                                         : it::cutLinearLevelSetCell3D(request, input);
        a::CutIntegrationContext context;
        if (positive_normal) {
            it::LevelSetInterfaceDomain domain(request);
            for (auto &fragment : cut.fragments) {
                domain.addFragment(std::move(fragment));
            }
            for (auto &region : cut.volume_regions) {
                domain.addVolumeRegion(std::move(region));
            }
            context.addGeneratedInterfaceDomain(domain);
        } else {
            for (const auto &fragment : cut.fragments) {
                if (fragment.active()) {
                    context.addInterfaceRule(fragment.toCutQuadratureRule(request));
                }
            }
        }
        std::array<a::FieldSolutionAccess, 1> access{
            {{.field = field,
              .space = &space,
              .dof_map = &dofs,
              .dof_offset = 0,
              .coefficient_source = a::FieldSolutionAccess::CoefficientSource::PrescribedData,
              .prescribed_coefficients = p,
              .prescribed_revision = 1}}};
        a::StandardAssembler assembler;
        assembler.setDofMap(dofs);
        assembler.setFieldSolutionAccess(access);
        assembler.setCurrentSolution(p);
        const std::array<Real, 4> previous{{.9, -.4, .57, -.3}};
        a::TimeIntegrationContext time{};
        if (history) {
            time.dt1 = a::TimeDerivativeStencil{.order = 1, .a = {1., -1.}};
            assembler.setTimeIntegrationContext(&time);
            assembler.setPreviousSolution(previous);
        }
        a::DenseMatrixView m(4);
        a::DenseVectorView r(4);
        m.zero();
        r.zero();
        assembler.assembleCutInterfaces(mesh, context, marker, space, space, matrix ? matrix_kernel : force,
                                        matrix ? &m : nullptr, &r, matrix, true);
        std::array<Real, 20> out{};
        for (int i = 0; i < count; ++i) {
            out[i] = r.getVectorEntry(i);
            for (int j = 0; j < count; ++j) {
                out[4 + 4 * i + j] = m.getMatrixEntry(i, j);
            }
        }
        return out;
    };
    if (stale) {
        EXPECT_THROW((void)evaluate(origin, true), std::invalid_argument);
        if (jit) EXPECT_TRUE(jit_tangent->isJITReady());
        return;
    }
    const auto base = evaluate(origin, true);
    if (jit) {
        ASSERT_TRUE(jit_tangent->isJITReady());
        ASSERT_TRUE(jit_tangent->hasCompiledTangentDispatch(f::IntegralDomain::InterfaceFace, marker));
    }
    if (planar_sum) {
        EXPECT_NEAR(std::accumulate(base.begin(), base.begin() + 4, 0.), 9. / 32., 1.e-13);
        EXPECT_NEAR(std::accumulate(base.begin() + 4, base.end(), 0.), .75, 1.e-10);
    }
    if (normal_size) {
        // The residual sums to 2 V_parent at a zero isovalue, independent of cut position.
        EXPECT_NEAR(std::accumulate(base.begin() + 4, base.end(), 0.), 0., 1.e-10);
    }
    for (int j = 0; j < count; ++j) {
        constexpr Real h = 2.e-6;
        auto plus = origin, minus = origin;
        plus[j] += h;
        minus[j] -= h;
        const auto rp = evaluate(plus, false), rm = evaluate(minus, false);
        for (int i = 0; i < count; ++i) {
            EXPECT_NEAR(base[4 + 4 * i + j], (rp[i] - rm[i]) / (2 * h), 3.e-8)
                << "row " << i << " column " << j;
        }
    }
}

TEST(CutCellForms, CutFractionDerivativeTracksRepresentableMotionAcrossALargeCoefficientJump)
{
    namespace fe = svmp::FE;
    namespace it = fe::interfaces;
    constexpr Real magnitude = 1.0e308;
    it::CutInterfaceDomainRequest request;
    request.source = it::LevelSetInterfaceSource::fromField(fe::FieldId{0});
    request.interface_marker = 24;
    request.coefficient_classification_policy = it::LevelSetCoefficientClassificationPolicy::ExactRepresentedZero;
    const it::LevelSetCellCutInput input{
        .parent_cell = 0, .element_type = fe::ElementType::Triangle3,
        .node_coordinates = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}},
        .level_set_values = {magnitude, -magnitude, magnitude}};
    const auto cut = it::cutLinearLevelSetCell2D(request, input);
    ASSERT_EQ(cut.fragments.size(), 1u);
    const auto rule = cut.fragments.front().toCutQuadratureRule(request);
    fe::spaces::H1Space field(input.element_type, 1);
    const auto derivative = cut_surface::referenceFractionDerivative(
        rule, input.element_type, 0, field, input.level_set_values, field, 2.0);
    // A uniform coefficient increment moves x = 1/2 right by 1/(2M);
    // the negative fraction (1-x)^2 has slope -1 there.
    EXPECT_NEAR(magnitude * std::accumulate(derivative.begin(), derivative.end(), 0.0), -0.5, 2.0e-14);
}

TEST(CutCellForms, GeneratedTetrahedralTractionDifferentiatesTheMovingEdgeIntersections)
{
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    checkRegeneratedSurfaceTangent(mesh, {.load = TractionLoad::PlanarSum});
}

TEST(CutCellForms, DifferentiatedGeneratedTractionRunsCompiledAndMatchesRecutting)
{
    requireLLVMJITOrSkip();
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    checkRegeneratedSurfaceTangent(mesh, {.load = TractionLoad::PlanarSum, .jit = true});
    svmp::FE::forms::test::CurvedTetra10MeshAccess curved;
    for (auto load : {TractionLoad::PositiveNormal, TractionLoad::TestGradient, TractionLoad::NormalSize}) {
        checkRegeneratedSurfaceTangent(curved, {.load = load, .signed_values = {-.7, 1.7, .2, -.48},
                                                .isovalue = .37, .jit = true});
    }
    checkRegeneratedSurfaceTangent(mesh, {.load = TractionLoad::PlanarSum, .stale_source = true, .jit = true});
}

TEST(CutCellForms, GeneratedTractionOnACurvedParentDifferentiatesMappedPointNormalAndArea)
{
    svmp::FE::forms::test::CurvedTetra10MeshAccess mesh;
    checkRegeneratedSurfaceTangent(mesh);
}

TEST(CutCellForms, FourEdgeTetrahedralFanStaysOnItsParentEdges)
{
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    for (int order : {1, 2}) {
        checkRegeneratedSurfaceTangent(
            mesh, {.signed_values = {.7, -1.7, -.2, .48}, .order = order, .isovalue = .37});
        checkRegeneratedSurfaceTangent(mesh,
                                       {.signed_values = {1., 1., -1., -1.}, .order = order, .isovalue = .37});
    }
}

TEST(CutCellForms, GeneratedSegmentDifferentiatesMappedPressureAtAllGaussOrders)
{
    svmp::FE::forms::test::CurvedSingleCellMeshAccess mesh(svmp::FE::ElementType::Quad9);
    for (int order : {1, 2, 5}) {
        checkRegeneratedSurfaceTangent(
            mesh, {.signed_values = {-.61, .34, .74, -.22}, .order = order, .isovalue = .37});
    }
}

TEST(CutCellForms, PositiveTraceUsesTheOutwardNormalOfTheGeneratedSide)
{
    svmp::FE::forms::test::CurvedTetra10MeshAccess mesh;
    checkRegeneratedSurfaceTangent(
        mesh, {.load = TractionLoad::PositiveNormal, .signed_values = {-.7, 1.7, .2, -.48}, .isovalue = .37});
}

TEST(CutCellForms, PreviousSolutionTraceMovesWithTheDifferentiatedCut)
{
    svmp::FE::forms::test::CurvedTetra10MeshAccess mesh;
    checkRegeneratedSurfaceTangent(
        mesh, {.load = TractionLoad::History, .signed_values = {-.7, 1.7, .2, -.48}, .isovalue = .37});
}

TEST(CutCellForms, MovingCutSamplesTheGradientOnAnEmbeddedCurvedQuadrilateral)
{
    svmp::FE::forms::test::CurvedSingleCellMeshAccess mesh(svmp::FE::ElementType::Quad9);
    checkRegeneratedSurfaceTangent(
        mesh, {.load = TractionLoad::TestGradient, .signed_values = {-.61, .34, .74, -.22}, .isovalue = .37});
}

TEST(CutCellForms, CutFacetMeasureDifferentiatesTheNormalSizeDenominator)
{
    svmp::FE::forms::test::CurvedTetra10MeshAccess mesh;
    checkRegeneratedSurfaceTangent(mesh, {.load = TractionLoad::NormalSize});
}

TEST(CutCellForms, StaleSourceCoefficientsCannotDifferentiateARetainedSurface)
{
    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    checkRegeneratedSurfaceTangent(mesh, {.isovalue = .37, .stale_source = true});
}

TEST(CutCellForms, LevelSetCutDomainSymbolicTangentAddsInterfaceMeasureTerm)
{
    constexpr int marker = 83;
    constexpr svmp::FE::FieldId phi_field = 17;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);

    const auto phi = TrialFunction(space, "phi");
    const auto v = TestFunction(space, "v");
    const auto residual = (phi * v).dI(marker);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode = GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(LevelSetCutDomainSensitivity{
        .level_set_field = phi_field, .interface_marker = marker, .side = CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));

    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());

    int marker_interface_terms = 0;
    bool found_quadrature_variation = false;
    for (const auto &term : kernel.tangentIR().terms()) {
        if (term.domain != IntegralDomain::InterfaceFace || term.interface_marker != marker) {
            continue;
        }
        ++marker_interface_terms;
        if (term.integrand.node() != nullptr &&
            containsFormExprType(*term.integrand.node(), FormExprType::CutSurfaceVariation)) {
            found_quadrature_variation = true;
        }
    }

    EXPECT_GE(marker_interface_terms, 2);
    EXPECT_TRUE(found_quadrature_variation);
}

TEST(CutCellForms, LevelSetCutDomainSymbolicTangentAddsNormalTerminalVariation)
{
    constexpr int marker = 84;
    constexpr svmp::FE::FieldId phi_field = 17;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);

    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto n = FormExpr::normal();
    const auto residual = ((u + n.component(0)) * v).dI(marker);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode = GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(LevelSetCutDomainSensitivity{
        .level_set_field = phi_field, .interface_marker = marker, .side = CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));

    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());

    bool found_normal_variation_term = false;
    for (const auto &term : kernel.tangentIR().terms()) {
        if (term.domain != IntegralDomain::InterfaceFace || term.interface_marker != marker ||
            term.integrand.node() == nullptr) {
            continue;
        }
        const auto &integrand = *term.integrand.node();
        if (containsFormExprType(integrand, FormExprType::CutSurfaceVariation) &&
            containsFormExprType(integrand, FormExprType::TrialFunction)) {
            found_normal_variation_term = true;
        }
    }

    EXPECT_TRUE(found_normal_variation_term);
}

TEST(CutCellForms, LevelSetCutDomainShapeTangentUsesConfiguredLevelSetSpace)
{
    constexpr int marker = 187;
    constexpr svmp::FE::FieldId phi_field = 17;
    svmp::FE::spaces::H1Space residual_space(svmp::FE::ElementType::Tetra4,
                                             /*order=*/1);
    svmp::FE::spaces::H1Space level_set_space(svmp::FE::ElementType::Tetra4,
                                              /*order=*/2);

    const auto u = TrialFunction(residual_space, "u");
    const auto v = TestFunction(residual_space, "v");
    const auto residual =
        ((u + FormExpr::constant(Real{0.5})) * v)
            .dCutVolume(marker, CutVolumeSide::Negative);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode =
        GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative,
            .level_set_space = spaceSignatureFor(level_set_space)});
    compiler.setOptions(std::move(options));

    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());

    ASSERT_TRUE(kernel.tangentIR().trialSpace().has_value());
    EXPECT_TRUE(spaceSignaturesEqual(*kernel.tangentIR().trialSpace(),
                                     spaceSignatureFor(level_set_space)));

    const auto field_requirements = kernel.fieldRequirements();
    const auto phi_requirement =
        std::find_if(field_requirements.begin(),
                     field_requirements.end(),
                     [](const svmp::FE::assembly::FieldRequirement& req) {
                         return req.field == phi_field;
                     });
    ASSERT_NE(phi_requirement, field_requirements.end());
    EXPECT_TRUE(svmp::FE::assembly::hasFlag(
        phi_requirement->required,
        svmp::FE::assembly::RequiredData::SolutionGradients));
}

TEST(CutCellForms, ManuallySuppliedCurvedRuleRequiresADerivativeBinding)
{
    constexpr int marker = 85;
    constexpr svmp::FE::FieldId phi_field = 17;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);
    const auto n_dofs = static_cast<svmp::FE::GlobalIndex>(space.dofs_per_element());
    const auto level_set_coefficients =
        quadraticTetraP2LevelSetCoefficients(space);

    const auto phi = TrialFunction(space, "phi");
    const auto v = TestFunction(space, "v");
    const auto n = FormExpr::normal();
    const auto residual =
        ((Real(0.37) * phi +
          Real(1.15) * n.component(0) -
          Real(0.22) * n.component(1) +
          Real(0.09) * n.component(2)) * v).dI(marker);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode =
        GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));

    auto matrix_ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel matrix_kernel(
        std::move(matrix_ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(matrix_kernel.resolveInlinableConstitutives());

    EXPECT_TRUE(svmp::FE::assembly::hasFlag(matrix_kernel.getRequiredData(),
                                            RequiredData::CutSurfaceVariations));

    FormCompiler vector_compiler;
    auto vector_ir = vector_compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel vector_kernel(
        std::move(vector_ir), NonlinearKernelOutput::VectorOnly);
    ASSERT_NO_THROW(vector_kernel.resolveInlinableConstitutives());

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    std::array<svmp::FE::assembly::FieldSolutionAccess, 1> field_access{{
        svmp::FE::assembly::FieldSolutionAccess{
            .field = phi_field,
            .space = &space,
            .dof_map = &dof_map,
            .dof_offset = 0,
            .coefficient_source =
                svmp::FE::assembly::FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = std::span<const Real>(level_set_coefficients),
            .prescribed_revision = 1u,
        }
    }};

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setFieldSolutionAccess(field_access);

    const auto base_context =
        makeQuadraticLevelSetReferenceTetraInterfaceContext(
            marker, space, level_set_coefficients);

    svmp::FE::assembly::DenseMatrixView jacobian(n_dofs);
    svmp::FE::assembly::DenseVectorView residual_vector(n_dofs);
    jacobian.zero();
    residual_vector.zero();

    assembler.setCurrentSolution(level_set_coefficients);
    EXPECT_THROW((void)assembler.assembleCutInterfaces(
        mesh, base_context, marker, space, space, matrix_kernel,
        &jacobian, &residual_vector,
        /*assemble_matrix=*/true,
        /*assemble_vector=*/true), std::invalid_argument);
}

TEST(CutCellForms, LevelSetCutDomainCutVolumeShapeTangentMatchesQuadratureLocalFD)
{
    constexpr int marker = 86;
    constexpr svmp::FE::FieldId phi_field = 17;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);
    const auto n_dofs = static_cast<svmp::FE::GlobalIndex>(space.dofs_per_element());
    const auto level_set_coefficients =
        quadraticTetraP2LevelSetCoefficients(space);

    const auto phi = TrialFunction(space, "phi");
    const auto v = TestFunction(space, "v");
    const auto x = FormExpr::coordinate();
    const auto residual =
        ((Real(0.43) * phi +
          Real(0.21) * x.component(0) -
          Real(0.14) * x.component(1) +
          Real(0.08) * x.component(2) +
          FormExpr::constant(Real(0.62))) * v)
             .dCutVolume(marker, CutVolumeSide::Negative);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode =
        GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));

    auto matrix_ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel matrix_kernel(
        std::move(matrix_ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(matrix_kernel.resolveInlinableConstitutives());

    FormCompiler vector_compiler;
    auto vector_ir = vector_compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel vector_kernel(
        std::move(vector_ir), NonlinearKernelOutput::VectorOnly);
    ASSERT_NO_THROW(vector_kernel.resolveInlinableConstitutives());

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    std::array<svmp::FE::assembly::FieldSolutionAccess, 1> field_access{{
        svmp::FE::assembly::FieldSolutionAccess{
            .field = phi_field,
            .space = &space,
            .dof_map = &dof_map,
            .dof_offset = 0,
            .coefficient_source =
                svmp::FE::assembly::FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = std::span<const Real>(level_set_coefficients),
            .prescribed_revision = 1u,
        }
    }};

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setFieldSolutionAccess(field_access);

    const auto base_context =
        makeQuadraticLevelSetReferenceTetraVolumeShapeFDContext(
            marker,
            CutIntegrationSide::Negative,
            space,
            level_set_coefficients);

    svmp::FE::assembly::DenseMatrixView jacobian(n_dofs);
    svmp::FE::assembly::DenseVectorView residual_vector(n_dofs);
    jacobian.zero();
    residual_vector.zero();

    assembler.setCurrentSolution(level_set_coefficients);
    const auto volume_assembled = assembler.assembleCutVolumes(
        mesh, base_context, marker, CutIntegrationSide::Negative, space, space,
        matrix_kernel, &jacobian, &residual_vector,
        /*assemble_matrix=*/true,
        /*assemble_vector=*/true);
    ASSERT_EQ(volume_assembled.elements_assembled, svmp::FE::GlobalIndex{1});
    const auto interface_assembled = assembler.assembleCutInterfaces(
        mesh, base_context, marker, space, space, matrix_kernel,
        &jacobian, nullptr,
        /*assemble_matrix=*/true,
        /*assemble_vector=*/false);
    ASSERT_EQ(interface_assembled.interface_faces_assembled,
              svmp::FE::GlobalIndex{1});

    const Real eps = Real(1.0e-6);
    const Real tolerance = Real(7.5e-6);
    for (svmp::FE::GlobalIndex j = 0; j < n_dofs; ++j) {
        auto solution_plus = level_set_coefficients;
        auto solution_minus = level_set_coefficients;
        solution_plus[static_cast<std::size_t>(j)] += eps;
        solution_minus[static_cast<std::size_t>(j)] -= eps;

        const auto plus_context =
            makeQuadraticLevelSetReferenceTetraVolumeShapeFDContext(
                marker,
                CutIntegrationSide::Negative,
                space,
                level_set_coefficients,
                static_cast<int>(j),
                eps);
        const auto minus_context =
            makeQuadraticLevelSetReferenceTetraVolumeShapeFDContext(
                marker,
                CutIntegrationSide::Negative,
                space,
                level_set_coefficients,
                static_cast<int>(j),
                -eps);

        svmp::FE::assembly::DenseVectorView residual_plus(n_dofs);
        svmp::FE::assembly::DenseVectorView residual_minus(n_dofs);
        residual_plus.zero();
        residual_minus.zero();

        assembler.setCurrentSolution(solution_plus);
        (void)assembler.assembleCutVolumes(
            mesh, plus_context, marker, CutIntegrationSide::Negative, space,
            space, vector_kernel, nullptr, &residual_plus,
            /*assemble_matrix=*/false,
            /*assemble_vector=*/true);
        assembler.setCurrentSolution(solution_minus);
        (void)assembler.assembleCutVolumes(
            mesh, minus_context, marker, CutIntegrationSide::Negative, space,
            space, vector_kernel, nullptr, &residual_minus,
            /*assemble_matrix=*/false,
            /*assemble_vector=*/true);

        for (svmp::FE::GlobalIndex i = 0; i < n_dofs; ++i) {
            const Real finite_difference =
                (residual_plus.getVectorEntry(i) -
                 residual_minus.getVectorEntry(i)) /
                (Real(2.0) * eps);
            EXPECT_NEAR(jacobian.getMatrixEntry(i, j),
                        finite_difference,
                        tolerance)
                << "row=" << i << " col=" << j;
        }
    }
}

TEST(CutCellForms, LevelSetCutDomainInterfaceMeasureTangentExpandsAllMarkers)
{
    constexpr int marker_a = 183;
    constexpr int marker_b = 184;
    constexpr svmp::FE::FieldId phi_field = 17;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);

    const auto phi = TrialFunction(space, "phi");
    const auto v = TestFunction(space, "v");
    const auto residual = (phi * v).dI();

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode =
        GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker_a,
            .side = CutVolumeSide::Negative});
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_field,
            .interface_marker = marker_b,
            .side = CutVolumeSide::Positive});
    compiler.setOptions(std::move(options));

    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());

    std::vector<int> measure_term_markers;
    for (const auto& term : kernel.tangentIR().terms()) {
        if (term.domain != IntegralDomain::InterfaceFace ||
            term.integrand.node() == nullptr ||
            !containsCutSurfaceComponent(*term.integrand.node(), CutSurfaceComponent::RelativeWeight)) {
            continue;
        }
        measure_term_markers.push_back(term.interface_marker);
    }
    std::sort(measure_term_markers.begin(), measure_term_markers.end());

    const std::vector<int> expected_markers = {marker_a, marker_b};
    EXPECT_EQ(measure_term_markers, expected_markers);
}

TEST(CutCellForms, LevelSetCutDomainInterfaceTangentKeepsDistinctFieldsOnSameMarker)
{
    constexpr int marker = 185;
    constexpr svmp::FE::FieldId phi_a = 17;
    constexpr svmp::FE::FieldId phi_b = 18;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);

    const auto phi = TrialFunction(space, "phi");
    const auto v = TestFunction(space, "v");
    const auto residual = (phi * v).dI(marker);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode =
        GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_a,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative});
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_a,
            .interface_marker = marker,
            .side = CutVolumeSide::Positive});
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_b,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));

    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());

    int measure_terms = 0;
    for (const auto& term : kernel.tangentIR().terms()) {
        if (term.domain != IntegralDomain::InterfaceFace ||
            term.interface_marker != marker ||
            term.integrand.node() == nullptr ||
            !containsCutSurfaceComponent(*term.integrand.node(), CutSurfaceComponent::RelativeWeight)) {
            continue;
        }
        ++measure_terms;
    }

    EXPECT_EQ(measure_terms, 2);
}

TEST(CutCellForms,
     LevelSetCutDomainTangentDifferentiatesEachConfiguredLevelSetField)
{
    constexpr int marker = 186;
    constexpr svmp::FE::FieldId phi_a = 17;
    constexpr svmp::FE::FieldId phi_b = 18;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/2);

    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto phi_a_state = FormExpr::stateField(phi_a, space, "phi_a");
    const auto phi_b_state = FormExpr::stateField(phi_b, space, "phi_b");
    const auto integrand =
        (phi_a_state + Real(2.0) * phi_b_state + Real(0.0) * u) * v;
    const auto residual =
        integrand.dI(marker) +
        integrand.dCutVolume(marker, CutVolumeSide::Negative);

    FormCompiler compiler;
    auto options = compiler.options();
    options.geometry_sensitivity.mode =
        GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_a,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative});
    options.geometry_sensitivity.level_set_cut_domains.push_back(
        LevelSetCutDomainSensitivity{
            .level_set_field = phi_b,
            .interface_marker = marker,
            .side = CutVolumeSide::Negative});
    compiler.setOptions(std::move(options));

    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);
    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());

    int interface_integrand_derivative_terms = 0;
    int cut_volume_integrand_derivative_terms = 0;
    for (const auto& term : kernel.tangentIR().terms()) {
        if (term.integrand.node() == nullptr) {
            continue;
        }
        const auto text = term.integrand.node()->toString();
        const bool has_trial_variation =
            text.find("du") != std::string::npos;
        const bool has_curvature_measure =
            containsFormExprType(*term.integrand.node(),
                                 FormExprType::Divergence);
        if (term.domain == IntegralDomain::InterfaceFace &&
            term.interface_marker == marker && !has_curvature_measure &&
            has_trial_variation) {
            ++interface_integrand_derivative_terms;
        }
        if (term.domain == IntegralDomain::CutVolume &&
            term.interface_marker == marker &&
            term.cut_volume_side == CutVolumeSide::Negative &&
            has_trial_variation) {
            ++cut_volume_integrand_derivative_terms;
        }
    }

    EXPECT_GE(interface_integrand_derivative_terms, 2);
    EXPECT_GE(cut_volume_integrand_derivative_terms, 2);
}

TEST(CutCellForms, HighOrderCutInterfaceManyPointRuleRemapsBasisEvaluation)
{
    constexpr int marker = 84;
    auto rule = makeManyPointReferenceTetraInterfaceRule(marker);

    std::vector<Real> expected(16u, Real(0.0));
    for (const auto& qp : rule.points) {
        const Real xi = qp.point[0];
        const Real eta = qp.point[1];
        const Real zeta = qp.point[2];
        const std::array<Real, 4> phi{{
            Real(1.0) - xi - eta - zeta,
            xi,
            eta,
            zeta}};
        for (std::size_t i = 0u; i < phi.size(); ++i) {
            for (std::size_t j = 0u; j < phi.size(); ++j) {
                expected[i * phi.size() + j] += qp.weight * phi[i] * phi[j];
            }
        }
    }

    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addInterfaceRule(std::move(rule));

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    svmp::FE::assembly::DenseMatrixView mass(dof_map.getNumDofs());
    mass.zero();

    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    FormCompiler compiler;
    FormKernel kernel(compiler.compileBilinear((u * v).dI(marker)));

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    const auto assembled = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        &mass, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);

    ASSERT_EQ(assembled.interface_faces_assembled, svmp::FE::GlobalIndex{1});
    ASSERT_EQ(cut_context.interfaceRules().front().points.size(), 64u);
    for (svmp::FE::GlobalIndex i = 0; i < dof_map.getNumDofs(); ++i) {
        for (svmp::FE::GlobalIndex j = 0; j < dof_map.getNumDofs(); ++j) {
            const auto idx = static_cast<std::size_t>(i * dof_map.getNumDofs() + j);
            EXPECT_NEAR(mass.getMatrixEntry(i, j), expected[idx], Real(1.0e-13));
        }
    }
}

TEST(CutCellForms, HighOrderCutInterfaceSurfaceTractionMatchesGeneratedRule)
{
    constexpr int marker = 86;
    auto rule = makeManyPointReferenceTetraInterfaceRule(marker);
    Real expected_traction = Real(0.0);
    for (const auto& qp : rule.points) {
        expected_traction += qp.weight * qp.normal[0];
    }

    svmp::FE::assembly::CutIntegrationContext cut_context;
    cut_context.addInterfaceRule(std::move(rule));

    svmp::FE::forms::test::SingleTetraMeshAccess mesh;
    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(space.dofs_per_element());
    svmp::FE::assembly::DenseVectorView rhs(dof_map.getNumDofs());
    rhs.zero();

    const auto v = TestFunction(space, "v");
    const auto n = FormExpr::normal();
    FormCompiler compiler;
    FormKernel kernel(compiler.compileLinear((n.component(0) * v).dI(marker)));

    svmp::FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    const auto assembled = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        nullptr, &rhs, /*assemble_matrix=*/false, /*assemble_vector=*/true);

    ASSERT_EQ(assembled.interface_faces_assembled, svmp::FE::GlobalIndex{1});
    Real assembled_traction = Real(0.0);
    for (svmp::FE::GlobalIndex i = 0; i < dof_map.getNumDofs(); ++i) {
        assembled_traction += rhs.getVectorEntry(i);
    }
    EXPECT_NEAR(assembled_traction, expected_traction, Real(1.0e-13));
}

TEST(CutCellForms, ZeroTangentProbeSupportsMixedCutVolumeBlocks)
{
    requireLLVMJITOrSkip();

    auto base = std::make_shared<svmp::FE::spaces::H1Space>(
        svmp::FE::ElementType::Tetra4, /*order=*/1);
    svmp::FE::spaces::ProductSpace velocity_space(base, /*components=*/3);
    svmp::FE::spaces::H1Space pressure_space(svmp::FE::ElementType::Tetra4, /*order=*/1);

    const auto u = TrialFunction(velocity_space, "u");
    const auto q = TestFunction(pressure_space, "q");
    const auto residual =
        (FormExpr::constant(0.0) * u.component(0) * q).dCutVolume(91, CutVolumeSide::Negative);

    FormCompiler compiler;
    auto ir = compiler.compileResidual(residual);
    SymbolicNonlinearFormKernel kernel(std::move(ir), NonlinearKernelOutput::Both);

    ASSERT_NO_THROW(kernel.resolveInlinableConstitutives());
    ASSERT_TRUE(kernel.tangentIR().isCompiled());

    auto jit = svmp::FE::forms::jit::JITCompiler::getOrCreate(
        svmp::FE::forms::test::makeUnitTestJITOptions());
    ASSERT_NE(jit, nullptr);
    const auto compiled = jit->compile(kernel.tangentIR());
    ASSERT_TRUE(compiled.ok) << compiled.message;
}

TEST(CutCellForms, CutMetadataResidualTangentMatchesADAndFiniteDifferenceVerification)
{
    const auto rule = svmp::FE::geometry::makeAxisAlignedBoxCutVolumeQuadrature(
        {{0.0, 0.0, 0.0}},
        {{1.0, 1.0, 1.0}},
        /*axis=*/0,
        /*cut_coordinate=*/Real(0.375),
        CutIntegrationSide::Negative,
        "residual-tangent-plane");
    ASSERT_EQ(rule.kind, CutQuadratureKind::Volume);
    ASSERT_FALSE(rule.points.empty());

    auto constants = makeCutConstants(
        rule, /*side_indicator=*/Real(-1.0), /*stabilization_scale=*/Real(0.25),
        /*quadrature_weight_sensitivity=*/Real(0.03125));
    const CutCellParameterSlots slots;
    constants[slots.measure_sensitivity[0]] = Real(0.05);
    constants[slots.measure_sensitivity[1]] = Real(-0.025);
    constants[slots.measure_sensitivity[2]] = Real(0.075);
    constants[slots.normal_sensitivity[0]] = Real(0.0125);
    constants[slots.normal_sensitivity[1]] = Real(-0.01875);
    constants[slots.normal_sensitivity[2]] = Real(0.00625);

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto terminals = cutCellTerminals();

    const auto cut_coefficient =
        FormExpr::constant(Real(1.25)) +
        terminals.volume_fraction * Real(0.70) +
        terminals.side_indicator * Real(0.05) +
        terminals.embedded_normal.component(0) * Real(0.20) +
        terminals.embedded_normal.component(1) * Real(0.10) +
        terminals.stabilization_scale * Real(0.125) +
        terminals.measure_sensitivity.component(0) * Real(0.30) +
        terminals.measure_sensitivity.component(2) * Real(0.15) +
        terminals.normal_sensitivity.component(1) * Real(0.20) +
        terminals.quadrature_weight_sensitivity * Real(0.40);

    const auto nonlinear_value = u * u + (u * u * u) * Real(0.125);
    const auto nonlinear_gradient =
        inner(grad(u), grad(v)) * (FormExpr::constant(Real(1.0)) + u * Real(0.50));
    const auto residual =
        (cut_coefficient * (nonlinear_value * v + nonlinear_gradient * Real(0.20))).dx();

    const std::vector<Real> solution = {Real(0.16), Real(-0.11), Real(0.08), Real(0.03)};
    expectCutMetadataResidualTangentConsistent(
        residual, space, constants, solution,
        /*finite_difference_eps=*/Real(1.0e-6),
        /*finite_difference_tol=*/Real(5.0e-6));
}

TEST(CutCellForms, CutDomainAssemblerUsesCutRulesForResidualAndTangentKernels)
{
    using svmp::FE::assembly::CutCellAssemblyMetadata;
    using svmp::FE::assembly::CutDomainAssemblyOptions;
    using svmp::FE::assembly::CutIntegrationAssemblyPath;
    using svmp::FE::assembly::CutIntegrationBinding;
    using svmp::FE::assembly::CutIntegrationContext;

    CutIntegrationContext cut_context;
    auto negative_rule = makeReferenceTetraCutRule(
        CutIntegrationSide::Negative,
        {
            {{{0.10, 0.20, 0.15}}, {{ 1.0, 0.0, 0.0}}, Real(0.018)},
            {{{0.24, 0.12, 0.18}}, {{ 1.0, 0.0, 0.0}}, Real(0.027)}
        });
    auto positive_rule = makeReferenceTetraCutRule(
        CutIntegrationSide::Positive,
        {
            {{{0.18, 0.16, 0.20}}, {{-1.0, 0.0, 0.0}}, Real(0.015)},
            {{{0.12, 0.28, 0.10}}, {{-1.0, 0.0, 0.0}}, Real(0.020)}
        });

    CutCellAssemblyMetadata negative_metadata;
    negative_metadata.parent_entity = 0;
    negative_metadata.volume_fraction = negative_rule.volume_fraction;
    negative_metadata.side = CutIntegrationSide::Negative;
    negative_metadata.embedded_normal = negative_rule.points.front().normal;
    negative_metadata.cut_topology_revision = 11u;
    cut_context.addVolumeRule(negative_metadata, std::move(negative_rule));

    CutCellAssemblyMetadata positive_metadata;
    positive_metadata.parent_entity = 0;
    positive_metadata.volume_fraction = positive_rule.volume_fraction;
    positive_metadata.side = CutIntegrationSide::Positive;
    positive_metadata.embedded_normal = positive_rule.points.front().normal;
    positive_metadata.cut_topology_revision = 11u;
    cut_context.addVolumeRule(positive_metadata, std::move(positive_rule));

    for (std::size_t i = 0u; i < cut_context.volumeRules().size(); ++i) {
        CutIntegrationBinding binding;
        binding.parent_entity = 0;
        binding.kind = CutQuadratureKind::Volume;
        binding.side = cut_context.volumeRules()[i].side;
        binding.cut_topology_revision = 11u;
        binding.visible_to_paths = {
            CutIntegrationAssemblyPath::Standard,
            CutIntegrationAssemblyPath::AD,
            CutIntegrationAssemblyPath::SymbolicTangent};
        cut_context.addBinding(std::move(binding));
    }

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto terminals = cutCellTerminals();
    const auto cut_coefficient =
        FormExpr::constant(Real(1.10)) +
        terminals.volume_fraction * Real(0.70) +
        terminals.side_indicator * Real(0.05) +
        terminals.embedded_normal.component(0) * Real(0.20) +
        terminals.embedded_normal.component(1) * Real(0.10) +
        terminals.stabilization_scale * Real(0.125) +
        terminals.quadrature_weight_sensitivity * Real(0.40);
    const auto residual =
        (cut_coefficient *
         ((u * u + (u * u * u) * Real(0.125)) * v +
          Real(0.20) * (FormExpr::constant(Real(1.0)) + u * Real(0.50)) *
              inner(grad(u), grad(v)))).dx();

    FormCompiler compiler;
    auto ad_ir = compiler.compileResidual(residual);
    auto symbolic_ir = compiler.compileResidual(residual);
    NonlinearFormKernel ad_kernel(std::move(ad_ir), ADMode::Forward, NonlinearKernelOutput::Both);
    SymbolicNonlinearFormKernel symbolic_kernel(
        std::move(symbolic_ir), NonlinearKernelOutput::Both);
    symbolic_kernel.resolveInlinableConstitutives();

    const std::vector<Real> solution = {Real(0.16), Real(-0.04), Real(0.09), Real(0.02)};
    std::vector<JITConstants> cut_rule_constants;
    cut_rule_constants.reserve(cut_context.volumeRules().size());
    for (std::size_t rule_index = 0u; rule_index < cut_context.volumeRules().size(); ++rule_index) {
        auto parameters = cutCellParametersForRule(
            cut_context.volumeRules()[rule_index],
            CutCellParameterSlots{},
            Real(0.20) + Real(0.05) * static_cast<Real>(rule_index),
            Real(0.01));
        cut_rule_constants.emplace_back(parameters.begin(), parameters.end());
    }
    const auto make_builder = [&](RequiredData required) {
        return [&, required](const svmp::FE::assembly::CutRuleAssemblyRequest& request,
                             AssemblyContext& ctx) {
            ASSERT_NE(request.rule, nullptr);
            populateP1ReferenceTetraCutContext(
                ctx, *request.rule, space, required,
                cut_rule_constants.at(request.rule_index),
                solution);
        };
    };

    CutDomainAssemblyOptions options;
    options.path = CutIntegrationAssemblyPath::AD;
    options.include_interface_rules = false;
    const auto ad_summary = svmp::FE::assembly::assembleCutDomains(
        cut_context, ad_kernel, make_builder(ad_kernel.getRequiredData()), options);

    options.path = CutIntegrationAssemblyPath::SymbolicTangent;
    const auto symbolic_summary = svmp::FE::assembly::assembleCutDomains(
        cut_context, symbolic_kernel, make_builder(symbolic_kernel.getRequiredData()), options);

    ASSERT_EQ(ad_summary.volume_rule_count, std::size_t{2});
    ASSERT_EQ(symbolic_summary.volume_rule_count, std::size_t{2});
    ASSERT_TRUE(ad_summary.hasMatrix());
    ASSERT_TRUE(ad_summary.hasVector());
    ASSERT_TRUE(symbolic_summary.hasMatrix());
    ASSERT_TRUE(symbolic_summary.hasVector());

    const auto manual = manualReferenceTetraCutResidualTangent(cut_context, solution);
    ASSERT_EQ(ad_summary.total_output.local_vector.size(), manual.residual.size());
    ASSERT_EQ(ad_summary.total_output.local_matrix.size(), manual.tangent.size());
    ASSERT_EQ(symbolic_summary.total_output.local_vector.size(), manual.residual.size());
    ASSERT_EQ(symbolic_summary.total_output.local_matrix.size(), manual.tangent.size());

    for (std::size_t i = 0u; i < manual.residual.size(); ++i) {
        EXPECT_NEAR(ad_summary.total_output.local_vector[i], manual.residual[i], Real(1.0e-13));
        EXPECT_NEAR(symbolic_summary.total_output.local_vector[i], manual.residual[i], Real(1.0e-13));
    }
    for (std::size_t i = 0u; i < manual.tangent.size(); ++i) {
        EXPECT_NEAR(ad_summary.total_output.local_matrix[i], manual.tangent[i], Real(1.0e-12));
        EXPECT_NEAR(symbolic_summary.total_output.local_matrix[i], manual.tangent[i], Real(1.0e-12));
    }

    options.path = CutIntegrationAssemblyPath::JIT;
    const auto skipped_summary = svmp::FE::assembly::assembleCutDomains(
        cut_context, ad_kernel, make_builder(ad_kernel.getRequiredData()), options);
    EXPECT_EQ(skipped_summary.volume_rule_count, std::size_t{0});
    EXPECT_EQ(skipped_summary.skipped_rule_count, cut_context.volumeRules().size());
    EXPECT_FALSE(skipped_summary.hasMatrix());
    EXPECT_FALSE(skipped_summary.hasVector());
}

TEST(CutCellForms, CutVolumeFormTermsFilterByMarkerAndSide)
{
    using svmp::FE::assembly::CutCellAssemblyMetadata;
    using svmp::FE::assembly::CutDomainAssemblyOptions;
    using svmp::FE::assembly::CutIntegrationContext;

    CutIntegrationContext cut_context;
    auto add_volume_rule =
        [&](int marker, CutIntegrationSide side, CutQuadratureRule rule) {
            rule.side = side;
            rule.provenance.marker = marker;
            rule.provenance.parent_entity = 0;

            CutCellAssemblyMetadata metadata;
            metadata.parent_entity = 0;
            metadata.volume_fraction = rule.volume_fraction;
            metadata.side = side;
            cut_context.addVolumeRule(std::move(metadata), std::move(rule));
        };

    auto negative_rule = makeReferenceTetraCutRule(
        CutIntegrationSide::Negative,
        {
            {{{0.10, 0.20, 0.15}}, {{1.0, 0.0, 0.0}}, Real(0.018)},
            {{{0.24, 0.12, 0.18}}, {{1.0, 0.0, 0.0}}, Real(0.027)}
        });
    auto positive_rule = makeReferenceTetraCutRule(
        CutIntegrationSide::Positive,
        {
            {{{0.18, 0.16, 0.20}}, {{-1.0, 0.0, 0.0}}, Real(0.015)},
            {{{0.12, 0.28, 0.10}}, {{-1.0, 0.0, 0.0}}, Real(0.020)}
        });
    auto other_marker_rule = makeReferenceTetraCutRule(
        CutIntegrationSide::Negative,
        {
            {{{0.20, 0.10, 0.15}}, {{1.0, 0.0, 0.0}}, Real(0.050)}
        });

    add_volume_rule(51, CutIntegrationSide::Negative, std::move(negative_rule));
    add_volume_rule(51, CutIntegrationSide::Positive, std::move(positive_rule));
    add_volume_rule(52, CutIntegrationSide::Negative, std::move(other_marker_rule));

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto residual =
        (Real(2.0) * u * v).dCutVolume(51, CutVolumeSide::Negative) +
        (Real(3.0) * u * v).dCutVolume(51, CutVolumeSide::Positive) +
        (Real(11.0) * u * v).dCutVolume(52, CutVolumeSide::Negative);

    FormCompiler compiler;
    auto ir = compiler.compileResidual(residual);
    NonlinearFormKernel kernel(std::move(ir), ADMode::Forward, NonlinearKernelOutput::Both);
    auto jit_ir = compiler.compileResidual(residual);
    auto jit_fallback = std::make_shared<NonlinearFormKernel>(
        std::move(jit_ir), ADMode::Forward, NonlinearKernelOutput::Both);
    JITOptions jit_options;
    jit_options.enable = true;
    jit_options.specialization.enable = false;
    svmp::FE::forms::jit::JITKernelWrapper jit_kernel(jit_fallback, jit_options);

    const std::vector<Real> solution = {Real(0.16), Real(-0.04), Real(0.09), Real(0.02)};
    const JITConstants constants;
    CutDomainAssemblyOptions options;
    options.include_interface_rules = false;
    options.volume_marker = 51;

    auto assemble_with = [&](svmp::FE::assembly::AssemblyKernel& active_kernel) {
        return svmp::FE::assembly::assembleCutDomains(
            cut_context,
            active_kernel,
            [&](const svmp::FE::assembly::CutRuleAssemblyRequest& request,
                AssemblyContext& ctx) {
                ASSERT_NE(request.rule, nullptr);
                populateP1ReferenceTetraCutContext(
                    ctx, *request.rule, space, active_kernel.getRequiredData(), constants, solution);
            },
            options);
    };

    const auto summary = assemble_with(kernel);
    const auto jit_summary = assemble_with(jit_kernel);

    std::vector<Real> expected_vector(4u, Real(0.0));
    std::vector<Real> expected_matrix(16u, Real(0.0));
    auto accumulate_expected = [&](const CutQuadratureRule& rule, Real coefficient) {
        for (const auto& qp : rule.points) {
            const Real xi = qp.point[0];
            const Real eta = qp.point[1];
            const Real zeta = qp.point[2];
            const std::array<Real, 4> phi{{Real(1.0) - xi - eta - zeta,
                                           xi,
                                           eta,
                                           zeta}};
            Real u_q = Real(0.0);
            for (std::size_t j = 0u; j < phi.size(); ++j) {
                u_q += phi[j] * solution[j];
            }
            for (std::size_t i = 0u; i < phi.size(); ++i) {
                expected_vector[i] += coefficient * qp.weight * phi[i] * u_q;
                for (std::size_t j = 0u; j < phi.size(); ++j) {
                    expected_matrix[i * phi.size() + j] +=
                        coefficient * qp.weight * phi[i] * phi[j];
                }
            }
        }
    };
    accumulate_expected(cut_context.volumeRules()[0], Real(2.0));
    accumulate_expected(cut_context.volumeRules()[1], Real(3.0));

    auto expect_summary = [&](const auto& actual) {
        ASSERT_EQ(actual.volume_rule_count, std::size_t{2});
        EXPECT_EQ(actual.skipped_rule_count, std::size_t{1});
        ASSERT_TRUE(actual.hasVector());
        ASSERT_TRUE(actual.hasMatrix());
        ASSERT_EQ(actual.total_output.local_vector.size(), expected_vector.size());
        ASSERT_EQ(actual.total_output.local_matrix.size(), expected_matrix.size());
        for (std::size_t i = 0u; i < expected_vector.size(); ++i) {
            EXPECT_NEAR(actual.total_output.local_vector[i], expected_vector[i], Real(1.0e-13));
        }
        for (std::size_t i = 0u; i < expected_matrix.size(); ++i) {
            EXPECT_NEAR(actual.total_output.local_matrix[i], expected_matrix[i], Real(1.0e-13));
        }
    };
    expect_summary(summary);
    expect_summary(jit_summary);
}

TEST(CutCellForms, CutSensitivityTerminalsDriveSymbolicNewtonTangentConvergence)
{
    const auto rule = svmp::FE::geometry::makeAxisAlignedBoxCutVolumeQuadrature(
        {{0.0, 0.0, 0.0}},
        {{1.0, 1.0, 1.0}},
        /*axis=*/1,
        /*cut_coordinate=*/Real(0.40),
        CutIntegrationSide::Positive,
        "newton-sensitivity-plane");
    ASSERT_EQ(rule.kind, CutQuadratureKind::Volume);
    ASSERT_FALSE(rule.points.empty());

    auto constants = makeCutConstants(
        rule, /*side_indicator=*/Real(1.0), /*stabilization_scale=*/Real(0.1875),
        /*quadrature_weight_sensitivity=*/Real(0.045));
    const CutCellParameterSlots slots;
    constants[slots.measure_sensitivity[0]] = Real(0.080);
    constants[slots.measure_sensitivity[1]] = Real(-0.035);
    constants[slots.measure_sensitivity[2]] = Real(0.055);
    constants[slots.normal_sensitivity[0]] = Real(0.020);
    constants[slots.normal_sensitivity[1]] = Real(0.015);
    constants[slots.normal_sensitivity[2]] = Real(-0.010);

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Tetra4, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto x = FormExpr::coordinate();
    const auto terminals = cutCellTerminals();

    const auto target = FormExpr::constant(Real(0.12));
    const auto displacement = u - target;
    const auto value_weight =
        FormExpr::constant(Real(1.40)) +
        terminals.volume_fraction * Real(0.35) +
        terminals.side_indicator * Real(0.025) +
        terminals.measure_sensitivity.component(0) * (FormExpr::constant(Real(0.50)) + x.component(0)) +
        terminals.measure_sensitivity.component(1) * (FormExpr::constant(Real(0.25)) + x.component(1)) +
        terminals.normal_sensitivity.component(2) * (FormExpr::constant(Real(0.30)) + x.component(2)) +
        terminals.quadrature_weight_sensitivity * (FormExpr::constant(Real(0.20)) + x.component(0));
    const auto gradient_weight =
        FormExpr::constant(Real(0.30)) +
        terminals.stabilization_scale * Real(0.20) +
        terminals.embedded_normal.component(1) * Real(0.05) +
        terminals.measure_sensitivity.component(2) * (FormExpr::constant(Real(0.10)) + x.component(2)) +
        terminals.normal_sensitivity.component(0) * (FormExpr::constant(Real(0.15)) + x.component(0)) +
        terminals.quadrature_weight_sensitivity * Real(0.10);

    const auto residual =
        (value_weight * (displacement + displacement * displacement * Real(0.70)) * v +
         gradient_weight * (FormExpr::constant(Real(1.0)) + displacement * Real(0.40)) *
             inner(grad(u), grad(v))).dx();

    const std::vector<Real> initial = {Real(0.19), Real(0.04), Real(0.16), Real(0.10)};
    auto inactive_constants = constants;
    inactive_constants[slots.measure_sensitivity[0]] = Real(0.0);
    inactive_constants[slots.measure_sensitivity[1]] = Real(0.0);
    inactive_constants[slots.measure_sensitivity[2]] = Real(0.0);
    inactive_constants[slots.normal_sensitivity[0]] = Real(0.0);
    inactive_constants[slots.normal_sensitivity[1]] = Real(0.0);
    inactive_constants[slots.normal_sensitivity[2]] = Real(0.0);
    inactive_constants[slots.quadrature_weight_sensitivity] = Real(0.0);

    const auto active_first_step =
        runCutMetadataNewtonIterations(residual, space, constants, initial, /*max_iterations=*/1);
    const auto inactive_first_step =
        runCutMetadataNewtonIterations(residual, space, inactive_constants, initial, /*max_iterations=*/1);
    EXPECT_GT(maxAbsDifference(active_first_step.solution, inactive_first_step.solution), Real(1.0e-6));

    const auto active_newton =
        runCutMetadataNewtonIterations(residual, space, constants, initial, /*max_iterations=*/6);
    ASSERT_GE(active_newton.residual_norms.size(), std::size_t{4});
    EXPECT_LT(active_newton.residual_norms[1], active_newton.residual_norms[0]);
    EXPECT_LT(active_newton.residual_norms[2], active_newton.residual_norms[1]);
    EXPECT_LT(active_newton.residual_norms.back(), Real(1.0e-11));
    for (const auto value : active_newton.solution) {
        EXPECT_NEAR(value, Real(0.12), Real(1.0e-10));
    }
}

TEST(CutCellForms, CutInterfaceIntegralJITMatchesInterpreterOnSameCutQuadrature)
{
    requireLLVMJITOrSkip();

    auto rule = svmp::FE::geometry::makeAxisAlignedBoxCutInterfaceQuadrature(
        {{0.0, 0.0, 0.0}},
        {{1.0, 1.0, 1.0}},
        /*axis=*/0,
        /*cut_coordinate=*/Real(0.25),
        "jit-interface-plane");
    rule.volume_fraction = Real(1.0);
    ASSERT_EQ(rule.kind, CutQuadratureKind::Interface);
    ASSERT_FALSE(rule.points.empty());

    const auto constants = makeCutConstants(
        rule, /*side_indicator=*/Real(0.0), /*stabilization_scale=*/Real(0.125),
        /*quadrature_weight_sensitivity=*/Real(0.5));
    auto ctx = makeCutAssemblyContext(rule, constants);
    const auto integrand =
        cutMetadataIntegrand(/*include_quadrature_normal=*/true) + FormExpr::facetArea() * Real(0.03125);

    const Real expected =
        manualCutMetadataIntegral(rule, constants, /*include_quadrature_normal=*/true) +
        rule.measure * rule.measure * Real(0.03125);
    const Real interp = assembleInterpreterInterfaceTotal(integrand, ctx, /*marker=*/17);
    const Real jit = assembleJITInterfaceTotal(integrand, ctx, /*marker=*/17);

    EXPECT_NEAR(interp, expected, 1.0e-13);
    EXPECT_NEAR(jit, expected, 1.0e-13);
    EXPECT_NEAR(jit, interp, 1.0e-13);
}

TEST(CutCellForms, CutInterfaceSurfaceTractionSignFollowsQuadratureNormal)
{
    auto rule = svmp::FE::geometry::makeAxisAlignedBoxCutInterfaceQuadrature(
        {{0.0, 0.0, 0.0}},
        {{1.0, 1.0, 1.0}},
        /*axis=*/0,
        /*cut_coordinate=*/Real(0.25),
        "traction-plane");
    ASSERT_EQ(rule.kind, CutQuadratureKind::Interface);
    ASSERT_FALSE(rule.points.empty());

    for (auto& point : rule.points) {
        point.normal = {{1.0, 0.0, 0.0}};
    }
    const auto traction = FormExpr::asVector({
        FormExpr::constant(2.0),
        FormExpr::constant(-3.0),
        FormExpr::constant(0.5),
    });
    const auto normal_traction = inner(traction, FormExpr::normal());
    std::vector<Real> constants;

    const auto positive_ctx = makeCutAssemblyContext(rule, constants);
    const Real positive =
        assembleInterpreterInterfaceTotal(normal_traction, positive_ctx, /*marker=*/19);

    for (auto& point : rule.points) {
        point.normal = {{-1.0, 0.0, 0.0}};
    }
    const auto negative_ctx = makeCutAssemblyContext(rule, constants);
    const Real negative =
        assembleInterpreterInterfaceTotal(normal_traction, negative_ctx, /*marker=*/19);

    EXPECT_NEAR(positive, 2.0 * rule.measure, 1.0e-13);
    EXPECT_NEAR(negative, -2.0 * rule.measure, 1.0e-13);
}

TEST(CutCellForms, InterfaceNormalUsesEachMappedQuadraturePoint)
{
    requireLLVMJITOrSkip();
    class StretchedTetra : public svmp::FE::forms::test::SingleTetraMeshAccess {
        std::array<Real, 3> getNodeCoordinates(svmp::FE::GlobalIndex id) const override {
            auto x = SingleTetraMeshAccess::getNodeCoordinates(id);
            x[0] *= 2;
            return x;
        }
        void getCellCoordinates(svmp::FE::GlobalIndex,
                                std::vector<std::array<Real, 3>>& coordinates) const override {
            coordinates.clear();
            for (int i = 0; i < 4; ++i) coordinates.push_back(getNodeCoordinates(i));
        }
    } mesh;

    constexpr int marker = 19;
    const Real s = 1 / std::sqrt(2.0);
    auto rule = makeHighOrderReferenceTetraInterfaceRule(marker);
    rule.points = {{.point = {0.2, 0.1, 0.1}, .normal = {1, 0, 0}, .weight = 0.1},
                   {.point = {0.2, 0.3, 0.1}, .normal = {s, s, 0}, .weight = 0.2}};
    rule.measure = 0.3;
    const auto constants = makeCutConstants(rule, 0, 0, 0);
    const auto mapped = svmp::FE::geometry::mapCutQuadratureRuleToPhysical(mesh, rule);
    rule.measure = mapped.physical_measure;
    for (std::size_t q = 0; q < rule.points.size(); ++q) {
        rule.points[q].normal = mapped.points[q].normal;
        rule.points[q].weight = mapped.points[q].physical_weight;
    }
    const auto ctx = makeCutAssemblyContext(rule, constants);
    // For J = diag(2,1,1), the y component of the oriented area vector doubles.
    const Real expected = 0.2 * 2 * s;
    const auto y_normal = cutInterfaceNormal().component(1);
    EXPECT_NEAR(assembleInterpreterInterfaceTotal(y_normal, ctx, marker), expected, 1e-14);
    EXPECT_NEAR(assembleJITInterfaceTotal(y_normal, ctx, marker), expected, 1e-14);
    const auto rule_y = cutRuleNormal().component(1);
    EXPECT_DOUBLE_EQ(assembleInterpreterInterfaceTotal(rule_y, ctx, marker), 0.0);
    EXPECT_DOUBLE_EQ(assembleJITInterfaceTotal(rule_y, ctx, marker), 0.0);
}

namespace {

using svmp::FE::FieldId;
using svmp::FE::GlobalIndex;
using svmp::FE::LocalIndex;
using svmp::FE::assembly::AssemblyKernel;
using svmp::FE::assembly::KernelOutput;
using svmp::FE::forms::jit::JITKernelWrapper;

struct ReferencePoint {
    AssemblyContext::Point3D point;
    Real weight;
};

[[nodiscard]] std::string batchElementLabel(svmp::FE::ElementType type)
{
    switch (type) {
        case svmp::FE::ElementType::Triangle3: return "Triangle3";
        case svmp::FE::ElementType::Quad4: return "Quad4";
        case svmp::FE::ElementType::Tetra4: return "Tetra4";
        default: return "element " + std::to_string(static_cast<int>(type));
    }
}

// Points inside each reference cell; they need not form a quadrature rule,
// since every path integrates the same points.
[[nodiscard]] std::vector<ReferencePoint> batchReferencePoints(svmp::FE::ElementType type)
{
    switch (type) {
        case svmp::FE::ElementType::Triangle3:
            return {{{0.2, 0.1, 0.0}, 0.10}, {{0.55, 0.3, 0.0}, 0.15}, {{0.1, 0.6, 0.0}, 0.12}};
        case svmp::FE::ElementType::Quad4:
            return {{{-0.6, -0.4, 0.0}, 0.9}, {{0.5, -0.7, 0.0}, 1.1},
                    {{0.45, 0.55, 0.0}, 0.8}, {{-0.3, 0.75, 0.0}, 1.2}};
        case svmp::FE::ElementType::Tetra4:
            return {{{0.1, 0.2, 0.15}, 0.020}, {{0.3, 0.1, 0.2}, 0.030},
                    {{0.15, 0.4, 0.1}, 0.025}, {{0.2, 0.2, 0.4}, 0.015}};
        default:
            throw std::invalid_argument("batchReferencePoints: element type without test points");
    }
}

// A cell batch as an assembler hands it to a kernel. Cell c is its reference
// cell scaled by 1 + c/5 (J = s I), with its own points, weights and
// coefficients. The first cut_cells cells carry the cut-volume domain
// (marker, side) unless side is Interface; with a fraction field, each of
// them also carries its own rule-fraction derivative unless it is listed in
// cells_without_fraction.
class ScaledReferenceCellBatch {
public:
    static constexpr std::size_t kCells = 4;

    ScaledReferenceCellBatch(const svmp::FE::spaces::FunctionSpace& space,
                             RequiredData required,
                             int marker,
                             CutIntegrationSide side,
                             std::size_t cut_cells = kCells,
                             std::optional<FieldId> fraction_field = std::nullopt,
                             std::vector<std::size_t> cells_without_fraction = {})
    {
        const int dim = space.topological_dimension();
        const auto active_dims = static_cast<std::size_t>(dim);
        const auto n_dofs = static_cast<LocalIndex>(space.dofs_per_element());
        const auto dof_count = space.dofs_per_element();
        const auto& basis = space.element().basis();
        const auto base = batchReferencePoints(space.element_type());
        for (std::size_t c = 0; c < kCells; ++c) {
            auto ctx = std::make_unique<AssemblyContext>();
            ctx->configure(static_cast<GlobalIndex>(c), space, space, required);
            ctx->reserve(n_dofs, static_cast<LocalIndex>(base.size()), dim);

            const Real scale = Real(1) + Real(0.2) * static_cast<Real>(c);
            const Real shrink = Real(1) - Real(0.1) * static_cast<Real>(c);
            const Real det = std::pow(scale, dim);
            AssemblyContext::Matrix3x3 jacobian{}, inverse{};
            for (std::size_t d = 0; d < 3; ++d) {
                jacobian[d][d] = d < active_dims ? scale : Real(1);
                inverse[d][d] = d < active_dims ? Real(1) / scale : Real(1);
            }

            std::vector<AssemblyContext::Point3D> points, physical;
            std::vector<Real> weights, integration, dets;
            std::vector<AssemblyContext::Matrix3x3> jacobians, inverses;
            std::vector<Real> values;
            std::vector<AssemblyContext::Vector3D> gradients, physical_gradients;
            std::vector<Real> point_values;
            std::vector<svmp::FE::basis::Gradient> point_gradients;
            for (const auto& reference : base) {
                AssemblyContext::Point3D xi{};
                AssemblyContext::Point3D x{};
                for (std::size_t d = 0; d < active_dims; ++d) {
                    xi[d] = shrink * reference.point[d];
                    x[d] = scale * xi[d];
                }
                const Real weight = reference.weight * (Real(1) + Real(0.05) * static_cast<Real>(c));
                points.push_back(xi);
                physical.push_back(x);
                weights.push_back(weight);
                integration.push_back(weight * det);
                jacobians.push_back(jacobian);
                inverses.push_back(inverse);
                dets.push_back(det);

                basis.evaluate_values(svmp::FE::math::Vector<Real, 3>{xi[0], xi[1], xi[2]}, point_values);
                basis.evaluate_gradients(svmp::FE::math::Vector<Real, 3>{xi[0], xi[1], xi[2]}, point_gradients);
                for (std::size_t i = 0; i < dof_count; ++i) {
                    values.push_back(point_values[i]);
                    AssemblyContext::Vector3D g{}, pg{};
                    for (std::size_t d = 0; d < active_dims; ++d) {
                        g[d] = point_gradients[i][d];
                        pg[d] = g[d] / scale;
                    }
                    gradients.push_back(g);
                    physical_gradients.push_back(pg);
                }
            }

            ctx->setQuadratureData(points, weights);
            ctx->setPhysicalPoints(physical);
            ctx->setJacobianData(jacobians, inverses, dets);
            ctx->setIntegrationWeights(integration);
            ctx->setEntityMeasures(/*cell_diameter=*/scale, /*cell_volume=*/det, /*facet_area=*/Real(0));
            ctx->setTestBasisDataQptMajor(n_dofs, values, gradients);
            ctx->setPhysicalGradients(physical_gradients, std::span<const AssemblyContext::Vector3D>{});

            std::vector<Real> solution;
            for (std::size_t i = 0; i < dof_count; ++i) {
                solution.push_back(Real(0.2) + Real(0.15) * std::sin(Real(1.7) * static_cast<Real>(i) +
                                                                     Real(0.9) * static_cast<Real>(c)));
            }
            ctx->setSolutionCoefficients(solution);

            if (side != CutIntegrationSide::Interface && c < cut_cells) {
                ctx->setCutVolumeDomain(marker, side);
                const bool without = std::find(cells_without_fraction.begin(), cells_without_fraction.end(), c) !=
                                     cells_without_fraction.end();
                if (fraction_field && !without) {
                    std::vector<Real> columns;
                    for (std::size_t j = 0; j < dof_count; ++j) {
                        columns.push_back(Real(0.05) * static_cast<Real>(j + 1) *
                                          (Real(1) + Real(0.3) * static_cast<Real>(c)) *
                                          (j % 2 != 0 ? Real(-1) : Real(1)));
                    }
                    bindings_.push_back(std::make_unique<cut_surface::Binding>(*ctx, *fraction_field, columns));
                }
            }
            pointers_.push_back(ctx.get());
            contexts_.push_back(std::move(ctx));
        }
    }

    [[nodiscard]] std::span<const AssemblyContext* const> contexts() const noexcept { return pointers_; }

private:
    std::vector<std::unique_ptr<AssemblyContext>> contexts_;
    std::vector<std::unique_ptr<cut_surface::Binding>> bindings_;  // destroyed before the contexts they bind
    std::vector<const AssemblyContext*> pointers_;
};

[[nodiscard]] std::vector<KernelOutput> computeAsBatch(AssemblyKernel& kernel, const ScaledReferenceCellBatch& cells)
{
    std::vector<KernelOutput> outputs(cells.contexts().size());
    kernel.computeCellBatch(cells.contexts(), outputs);
    return outputs;
}

[[nodiscard]] std::vector<KernelOutput> computeEachCell(AssemblyKernel& kernel, const ScaledReferenceCellBatch& cells)
{
    std::vector<KernelOutput> outputs(cells.contexts().size());
    for (std::size_t c = 0; c < outputs.size(); ++c) {
        kernel.computeCell(*cells.contexts()[c], outputs[c]);
    }
    return outputs;
}

void expectSameBits(std::span<const Real> actual, std::span<const Real> expected, const std::string& label)
{
    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(actual[i]), std::bit_cast<std::uint64_t>(expected[i]))
            << label << " entry " << i << ": " << actual[i] << " vs " << expected[i];
    }
}

void expectNearRelative(std::span<const Real> actual, std::span<const Real> expected, const std::string& label)
{
    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], Real(1e-12) * std::max(Real(1), std::abs(expected[i])))
            << label << " entry " << i;
    }
}

[[nodiscard]] Real maxOutputDifference(const std::vector<KernelOutput>& a, const std::vector<KernelOutput>& b)
{
    Real difference = 0;
    for (std::size_t c = 0; c < a.size(); ++c) {
        difference = std::max(difference, maxAbsDifference(a[c].local_matrix, b[c].local_matrix));
        difference = std::max(difference, maxAbsDifference(a[c].local_vector, b[c].local_vector));
    }
    return difference;
}

// The compiled batch calls the dispatches of the compiled per-cell path in its
// order, so the two agree bit for bit; the interpreter agrees at round-off.
void expectCompiledBatchMatches(JITKernelWrapper& compiled,
                                AssemblyKernel& compiled_source,
                                AssemblyKernel& interpreted,
                                const ScaledReferenceCellBatch& cells,
                                const std::string& label)
{
    const auto batch = computeAsBatch(compiled, cells);
    svmp::FE::forms::test::expectCompiledExecution(compiled, compiled_source);
    const auto each = computeEachCell(compiled, cells);
    svmp::FE::forms::test::expectCompiledExecution(compiled, compiled_source);
    const auto reference = computeAsBatch(interpreted, cells);
    for (std::size_t c = 0; c < batch.size(); ++c) {
        const auto cell = label + " cell " + std::to_string(c);
        EXPECT_EQ(batch[c].has_matrix, each[c].has_matrix) << cell;
        EXPECT_EQ(batch[c].has_vector, each[c].has_vector) << cell;
        EXPECT_EQ(batch[c].has_matrix, reference[c].has_matrix) << cell;
        EXPECT_EQ(batch[c].has_vector, reference[c].has_vector) << cell;
        if (batch[c].has_matrix) {
            expectSameBits(batch[c].local_matrix, each[c].local_matrix, cell + " matrix, batch vs cell path");
            expectNearRelative(batch[c].local_matrix, reference[c].local_matrix, cell + " matrix, vs interpreter");
        }
        if (batch[c].has_vector) {
            expectSameBits(batch[c].local_vector, each[c].local_vector, cell + " vector, batch vs cell path");
            expectNearRelative(batch[c].local_vector, reference[c].local_vector, cell + " vector, vs interpreter");
        }
    }
}

[[nodiscard]] JITOptions cellBatchJITOptions(bool vectorize, bool specialize)
{
    auto options = svmp::FE::forms::test::makeUnitTestJITOptions();
    options.optimization_level = 2;
    options.vectorize = vectorize;
    options.simd_batch = vectorize;
    options.specialization.enable = specialize;
    options.specialization.specialize_n_qpts = true;
    options.specialization.specialize_dofs = true;
    return options;
}

struct CellBatchDomain {
    std::string name;
    CutIntegrationSide side;
    std::size_t cut_cells;
};

// Plain cells; each side of marker 51; and a batch whose cells do not share
// one domain (it runs cell by cell).
[[nodiscard]] std::vector<CellBatchDomain> cellBatchDomains()
{
    return {{"cell", CutIntegrationSide::Interface, 0},
            {"cut 51-", CutIntegrationSide::Negative, ScaledReferenceCellBatch::kCells},
            {"cut 51+", CutIntegrationSide::Positive, ScaledReferenceCellBatch::kCells},
            {"mixed 51-/cell", CutIntegrationSide::Negative, 2}};
}

} // namespace

TEST(CutCellForms, CompiledCellBatchesWithCutVolumeTermsMatchTheCellPathAndTheInterpreter)
{
    requireLLVMJITOrSkip();
    using svmp::FE::ElementType;
    constexpr int marker = 51;

    for (const auto type : {ElementType::Triangle3, ElementType::Quad4, ElementType::Tetra4}) {
        svmp::FE::spaces::H1Space space(type, /*order=*/1);
        const auto u = TrialFunction(space, "u");
        const auto v = TestFunction(space, "v");
        // Cell terms, a term on each side of the batches' marker and one on a
        // marker no batch carries.
        const auto residual =
            (inner(grad(u), grad(v)) + u * u * v).dx() +
            (Real(2.0) * u * v + Real(0.5) * u * inner(grad(u), grad(v))).dCutVolume(marker, CutVolumeSide::Negative) +
            (Real(3.0) * u * u * v).dCutVolume(marker, CutVolumeSide::Positive) +
            (Real(7.0) * u * v).dCutVolume(marker + 1, CutVolumeSide::Negative);
        const auto bilinear =
            (inner(grad(u), grad(v)) + Real(0.5) * u * v).dx() +
            (Real(2.0) * u * v).dCutVolume(marker, CutVolumeSide::Negative) +
            (Real(3.0) * inner(grad(u), grad(v))).dCutVolume(marker, CutVolumeSide::Positive);
        const auto linear = (Real(1.5) * v).dx() + (Real(-2.5) * v).dCutVolume(marker, CutVolumeSide::Negative);
        const std::string element = batchElementLabel(type);

        FormCompiler compiler;
        for (const bool specialize : {false, true}) {
            SymbolicNonlinearFormKernel interpreted(compiler.compileResidual(residual), NonlinearKernelOutput::Both);
            interpreted.resolveInlinableConstitutives();
            auto source = std::make_shared<SymbolicNonlinearFormKernel>(
                compiler.compileResidual(residual), NonlinearKernelOutput::Both);
            JITKernelWrapper compiled(source, cellBatchJITOptions(/*vectorize=*/false, specialize));
            compiled.resolveInlinableConstitutives();
            for (const auto& domain : cellBatchDomains()) {
                const ScaledReferenceCellBatch cells(
                    space, compiled.getRequiredData(), marker, domain.side, domain.cut_cells);
                expectCompiledBatchMatches(compiled, *source, interpreted, cells,
                                           element + " residual and tangent, " + domain.name +
                                               (specialize ? ", specialized" : ""));
            }
        }

        for (const bool vectorize : {false, true}) {
            const auto options = cellBatchJITOptions(vectorize, /*specialize=*/false);
            const auto suffix = vectorize ? ", batch ABI" : ", scalar ABI";

            FormKernel bilinear_interpreted(compiler.compileBilinear(bilinear));
            auto bilinear_source = std::make_shared<FormKernel>(compiler.compileBilinear(bilinear));
            JITKernelWrapper bilinear_compiled(bilinear_source, options);

            std::vector<std::unique_ptr<LinearFormKernel>> linear_interpreted;
            std::vector<std::shared_ptr<LinearFormKernel>> linear_sources;
            std::vector<std::unique_ptr<JITKernelWrapper>> linear_compiled;
            for (const auto output : {LinearKernelOutput::Both, LinearKernelOutput::VectorOnly}) {
                linear_interpreted.push_back(std::make_unique<LinearFormKernel>(
                    compiler.compileBilinear(bilinear), compiler.compileLinear(linear), output));
                linear_sources.push_back(std::make_shared<LinearFormKernel>(
                    compiler.compileBilinear(bilinear), compiler.compileLinear(linear), output));
                linear_compiled.push_back(std::make_unique<JITKernelWrapper>(linear_sources.back(), options));
            }

            for (const auto& domain : cellBatchDomains()) {
                const ScaledReferenceCellBatch cells(
                    space, bilinear_compiled.getRequiredData(), marker, domain.side, domain.cut_cells);
                expectCompiledBatchMatches(bilinear_compiled, *bilinear_source, bilinear_interpreted, cells,
                                           element + " bilinear, " + domain.name + suffix);
                for (std::size_t k = 0; k < linear_compiled.size(); ++k) {
                    expectCompiledBatchMatches(*linear_compiled[k], *linear_sources[k], *linear_interpreted[k], cells,
                                               element + (k == 0 ? " linear both, " : " linear vector, ") +
                                                   domain.name + suffix);
                }
            }
        }

        // The cut-volume terms contribute: a batch that dropped them would
        // differ from the interpreter far beyond round-off.
        SymbolicNonlinearFormKernel reference(compiler.compileResidual(residual), NonlinearKernelOutput::Both);
        reference.resolveInlinableConstitutives();
        const ScaledReferenceCellBatch plain(
            space, reference.getRequiredData(), marker, CutIntegrationSide::Interface);
        for (const auto side : {CutIntegrationSide::Negative, CutIntegrationSide::Positive}) {
            const ScaledReferenceCellBatch cut(space, reference.getRequiredData(), marker, side);
            EXPECT_GT(maxOutputDifference(computeAsBatch(reference, cut), computeAsBatch(reference, plain)),
                      Real(1e-3))
                << element;
        }
    }
}

TEST(CutCellForms, CompiledCellBatchesPassEachRuleItsOwnFractionDerivative)
{
    requireLLVMJITOrSkip();
    using svmp::FE::ElementType;
    constexpr int marker = 51;
    constexpr FieldId fraction_field = 7;

    for (const auto type : {ElementType::Triangle3, ElementType::Quad4}) {
        svmp::FE::spaces::H1Space space(type, /*order=*/1);
        const auto u = TrialFunction(space, "u");
        const auto v = TestFunction(space, "v");
        const auto phi = FormExpr::discreteField(fraction_field, space, "phi");
        const auto fraction_variation = FormExpr::cutSurfaceVariation(
            phi, u, static_cast<int>(CutSurfaceComponent::VolumeFractionDerivative));
        const auto bilinear = inner(grad(u), grad(v)).dx() +
                              (Real(4.0) * fraction_variation * v).dCutVolume(marker, CutVolumeSide::Negative);
        const std::string element = batchElementLabel(type);

        FormCompiler compiler;
        for (const bool vectorize : {false, true}) {
            FormKernel interpreted(compiler.compileBilinear(bilinear));
            auto source = std::make_shared<FormKernel>(compiler.compileBilinear(bilinear));
            JITKernelWrapper compiled(source, cellBatchJITOptions(vectorize, /*specialize=*/false));
            ASSERT_TRUE(svmp::FE::assembly::hasFlag(compiled.getRequiredData(), RequiredData::CutFractionDerivative));
            const ScaledReferenceCellBatch cells(space, compiled.getRequiredData(), marker,
                                                 CutIntegrationSide::Negative, ScaledReferenceCellBatch::kCells,
                                                 fraction_field);
            expectCompiledBatchMatches(compiled, *source, interpreted, cells,
                                       element + " fraction derivative" + (vectorize ? ", batch ABI" : ""));
        }
    }
}

TEST(CutCellForms, CompiledCellBatchWithoutARuleFractionDerivativeFailsAsTheCellPathFails)
{
    requireLLVMJITOrSkip();
    constexpr int marker = 51;
    constexpr FieldId fraction_field = 7;

    svmp::FE::spaces::H1Space space(svmp::FE::ElementType::Triangle3, /*order=*/1);
    const auto u = TrialFunction(space, "u");
    const auto v = TestFunction(space, "v");
    const auto phi = FormExpr::discreteField(fraction_field, space, "phi");
    const auto bilinear =
        inner(grad(u), grad(v)).dx() +
        (FormExpr::cutSurfaceVariation(phi, u, static_cast<int>(CutSurfaceComponent::VolumeFractionDerivative)) * v)
            .dCutVolume(marker, CutVolumeSide::Negative);

    FormCompiler compiler;
    const auto make = [&]() {
        return std::make_unique<JITKernelWrapper>(std::make_shared<FormKernel>(compiler.compileBilinear(bilinear)),
                                                  cellBatchJITOptions(/*vectorize=*/false, /*specialize=*/false));
    };
    auto batch_kernel = make();
    auto cell_kernel = make();
    // The third rule lacks the derivative its form needs.
    const ScaledReferenceCellBatch cells(space, batch_kernel->getRequiredData(), marker, CutIntegrationSide::Negative,
                                         ScaledReferenceCellBatch::kCells, fraction_field, {2});
    EXPECT_THROW((void)computeEachCell(*cell_kernel, cells), std::exception);
    EXPECT_THROW((void)computeAsBatch(*batch_kernel, cells), std::exception);
}
