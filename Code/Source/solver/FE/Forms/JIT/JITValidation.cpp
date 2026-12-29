/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Forms/JIT/JITValidation.h"
#include "Forms/JIT/KernelIR.h"

#include "Assembly/JIT/KernelArgs.h"
#include "Core/FEException.h"
#include "Forms/Tensor/LoopStructure.h"
#include "Forms/Tensor/TensorContraction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace forms {
namespace jit {

namespace {

[[nodiscard]] bool containsExternalCall(const FormExprNode& node)
{
    bool found = false;
    const auto visit = [&](const auto& self, const FormExprNode& n) -> void {
        if (n.type() == FormExprType::Coefficient || n.type() == FormExprType::Constitutive) {
            found = true;
            return;
        }
        for (const auto& child : n.childrenShared()) {
            if (child && !found) self(self, *child);
        }
    };
    visit(visit, node);
    return found;
}

[[nodiscard]] bool containsGeneratedExteriorTwoSidedOperator(
    const FormExprNode& node)
{
    switch (node.type()) {
        case FormExprType::RestrictPlus:
        case FormExprType::Jump:
        case FormExprType::Average:
            return true;
        default:
            break;
    }
    for (const auto& child : node.childrenShared()) {
        if (child &&
            containsGeneratedExteriorTwoSidedOperator(*child)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] ValidationIssue issue(const FormExprNode& node, std::string message)
{
    ValidationIssue out;
    out.type = node.type();
    out.message = std::move(message);
    out.subexpr = node.toString();
    return out;
}

[[nodiscard]] std::string formatIndexList(const std::vector<forms::tensor::ContractionAnalysis::IndexInfo>& indices)
{
    std::string out;
    for (std::size_t k = 0; k < indices.size(); ++k) {
        if (k > 0) out += ", ";
        out += indices[k].name.empty() ? ("i" + std::to_string(indices[k].id)) : indices[k].name;
    }
    return out;
}

enum class ShapeKind : std::uint8_t { Unknown, Scalar, Vector, Matrix, Tensor3, Tensor4 };

struct Shape {
    ShapeKind kind{ShapeKind::Unknown};
    std::uint32_t d0{0};
    std::uint32_t d1{0};
    std::uint32_t d2{0};
    std::uint32_t d3{0};
};

[[nodiscard]] Shape scalarShape() noexcept { return Shape{ShapeKind::Scalar, 1u, 1u, 1u, 1u}; }
[[nodiscard]] Shape vectorShape(std::uint32_t n) noexcept { return Shape{ShapeKind::Vector, n, 1u, 1u, 1u}; }
[[nodiscard]] Shape matrixShape(std::uint32_t r, std::uint32_t c) noexcept { return Shape{ShapeKind::Matrix, r, c, 1u, 1u}; }
[[nodiscard]] Shape tensor3Shape(std::uint32_t a, std::uint32_t b, std::uint32_t c) noexcept { return Shape{ShapeKind::Tensor3, a, b, c, 1u}; }
[[nodiscard]] Shape tensor4Shape(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) noexcept
{
    return Shape{ShapeKind::Tensor4, a, b, c, d};
}

[[nodiscard]] bool sameShape(const Shape& a, const Shape& b) noexcept
{
    return a.kind == b.kind && a.d0 == b.d0 && a.d1 == b.d1 && a.d2 == b.d2 && a.d3 == b.d3;
}

[[nodiscard]] bool isScalarShape(const Shape& s) noexcept { return s.kind == ShapeKind::Scalar; }
[[nodiscard]] bool isVectorShape(const Shape& s) noexcept { return s.kind == ShapeKind::Vector; }
[[nodiscard]] bool isMatrixShape(const Shape& s) noexcept { return s.kind == ShapeKind::Matrix; }

struct ShapeContext {
    const FormExprNode::SpaceSignature* trial_sig{nullptr};
    std::optional<std::uint32_t> ambient_dimension{};
    std::unordered_map<const FormExprNode*, Shape> memo{};
};

[[nodiscard]] std::uint32_t contextDimension(
    const ShapeContext& context) noexcept
{
    if (context.ambient_dimension.has_value()) {
        return *context.ambient_dimension;
    }
    if (context.trial_sig != nullptr &&
        context.trial_sig->topological_dimension >= 1 &&
        context.trial_sig->topological_dimension <= 3) {
        return static_cast<std::uint32_t>(
            context.trial_sig->topological_dimension);
    }
    return 3u;
}

[[nodiscard]] std::optional<double> constantScalarValue(const FormExprNode& n)
{
    if (n.type() != FormExprType::Constant) return std::nullopt;
    const auto v = n.constantValue();
    if (!v) return std::nullopt;
    return static_cast<double>(*v);
}

struct ConstantMatrix {
    std::uint32_t n{0u};
    std::array<double, 9> A{}; // row-major; only first n*n entries used
};

[[nodiscard]] std::optional<ConstantMatrix> constantSquareMatrix2or3(const FormExprNode& n)
{
    if (n.type() == FormExprType::Identity) {
        const int dim = n.identityDim().value_or(3);
        if (dim != 2 && dim != 3) return std::nullopt;
        ConstantMatrix out;
        out.n = static_cast<std::uint32_t>(dim);
        out.A.fill(0.0);
        for (std::uint32_t i = 0; i < out.n; ++i) {
            out.A[i * out.n + i] = 1.0;
        }
        return out;
    }

    if (n.type() != FormExprType::AsTensor) return std::nullopt;
    const auto rows_opt = n.tensorRows();
    const auto cols_opt = n.tensorCols();
    if (!rows_opt || !cols_opt) return std::nullopt;
    const int rows = *rows_opt;
    const int cols = *cols_opt;
    if (rows != cols || (rows != 2 && rows != 3)) return std::nullopt;

    const auto kids = n.childrenShared();
    if (kids.size() != static_cast<std::size_t>(rows * cols)) return std::nullopt;

    ConstantMatrix out;
    out.n = static_cast<std::uint32_t>(rows);
    out.A.fill(0.0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const auto k = static_cast<std::size_t>(r * cols + c);
            if (!kids[k]) return std::nullopt;
            const auto v = constantScalarValue(*kids[k]);
            if (!v) return std::nullopt;
            out.A[static_cast<std::size_t>(r * cols + c)] = *v;
        }
    }
    return out;
}

[[nodiscard]] bool isSPDConstantMatrix(const ConstantMatrix& M) noexcept
{
    const std::uint32_t n = M.n;
    if (n != 2u && n != 3u) return false;

    std::array<double, 9> A = M.A;
    // Symmetrize.
    for (std::uint32_t r = 0; r < n; ++r) {
        for (std::uint32_t c = r + 1u; c < n; ++c) {
            const double s = 0.5 * (A[r * n + c] + A[c * n + r]);
            A[r * n + c] = s;
            A[c * n + r] = s;
        }
    }

    for (std::uint32_t i = 0; i < n * n; ++i) {
        if (!std::isfinite(A[i])) return false;
    }

    if (n == 2u) {
        const double a00 = A[0];
        const double a01 = A[1];
        const double a11 = A[3];
        const double det = a00 * a11 - a01 * a01;
        return (a00 > 0.0) && (det > 0.0);
    }

    const double a00 = A[0];
    const double a01 = A[1];
    const double a02 = A[2];
    const double a11 = A[4];
    const double a12 = A[5];
    const double a22 = A[8];

    const double m1 = a00;
    const double m2 = a00 * a11 - a01 * a01;
    const double det = a00 * (a11 * a22 - a12 * a12) -
                       a01 * (a01 * a22 - a12 * a02) +
                       a02 * (a01 * a12 - a11 * a02);

    return (m1 > 0.0) && (m2 > 0.0) && (det > 0.0);
}

[[nodiscard]] Shape inferShape(const FormExprNode& node, ShapeContext& ctx)
{
    if (auto it = ctx.memo.find(&node); it != ctx.memo.end()) {
        return it->second;
    }

    const auto kids = node.childrenShared();
    auto childShape = [&](std::size_t idx) -> Shape {
        if (idx >= kids.size() || !kids[idx]) return Shape{};
        return inferShape(*kids[idx], ctx);
    };

    Shape out{};

    switch (node.type()) {
        // Scalars / scalar-like terminals
        case FormExprType::TypedZero:
        case FormExprType::Constant:
        case FormExprType::ParameterSymbol:
        case FormExprType::ParameterRef:
        case FormExprType::BoundaryIntegralSymbol:
        case FormExprType::BoundaryIntegralRef:
        case FormExprType::AuxiliaryStateSymbol:
        case FormExprType::AuxiliaryStateRef:
        case FormExprType::AuxiliaryInputSymbol:
        case FormExprType::AuxiliaryInputRef:
        case FormExprType::AuxiliaryOutputSymbol:
        case FormExprType::AuxiliaryOutputRef:
        case FormExprType::MaterialStateOldRef:
        case FormExprType::MaterialStateWorkRef:
        case FormExprType::Time:
        case FormExprType::TimeStep:
        case FormExprType::EffectiveTimeStep:
        case FormExprType::JacobianDeterminant:
        case FormExprType::CurrentJacobianDeterminant:
        case FormExprType::ReferenceJacobianDeterminant:
        case FormExprType::CurrentMeanCurvature:
        case FormExprType::CurrentMeasure:
        case FormExprType::ReferenceMeasure:
        case FormExprType::CutSurfaceVariation:
        case FormExprType::CurrentMeasureVariation:
        case FormExprType::CellDiameter:
        case FormExprType::CellVolume:
        case FormExprType::FacetArea:
        case FormExprType::CellDomainId:
        case FormExprType::Less:
        case FormExprType::LessEqual:
        case FormExprType::Greater:
        case FormExprType::GreaterEqual:
        case FormExprType::Equal:
        case FormExprType::NotEqual:
            out = scalarShape();
            break;

        case FormExprType::Coordinate:
        case FormExprType::ReferenceCoordinate:
        case FormExprType::Normal:
        case FormExprType::BoundaryNormal:
        case FormExprType::MeshDisplacement:
        case FormExprType::MeshVelocity:
        case FormExprType::MeshAcceleration:
        case FormExprType::CurrentCoordinate:
        case FormExprType::PreviousCoordinate:
        case FormExprType::ReferencePhysicalCoordinate:
        case FormExprType::PreviousMeshVelocity:
        case FormExprType::PredictedMeshVelocity:
        case FormExprType::CurrentNormal:
        case FormExprType::ReferenceNormal:
        case FormExprType::GeometryTrialVectorVariation:
        case FormExprType::MeshVelocityVariation:
        case FormExprType::CurrentNormalVariation: {
            const std::uint32_t dim = contextDimension(ctx);
            out = vectorShape(dim);
            break;
        }

        case FormExprType::Jacobian:
        case FormExprType::JacobianInverse:
        case FormExprType::CurrentJacobian:
        case FormExprType::ReferenceJacobian:
        case FormExprType::SurfaceJacobian:
        case FormExprType::GeometryTrialJacobianVariation:
        case FormExprType::SurfaceJacobianVariation: {
            const std::uint32_t dim = contextDimension(ctx);
            out = matrixShape(dim, dim);
            break;
        }

        case FormExprType::Pullback:
        case FormExprType::Pushforward: {
            const auto kids = node.childrenShared();
            if (kids.size() == 1u && kids[0]) {
                out = inferShape(*kids[0], ctx);
            }
            break;
        }

        case FormExprType::Identity: {
            const int dim = node.identityDim().value_or(
                static_cast<int>(contextDimension(ctx)));
            out = matrixShape(static_cast<std::uint32_t>(std::max(1, dim)),
                              static_cast<std::uint32_t>(std::max(1, dim)));
            break;
        }

        case FormExprType::Coefficient: {
            if (node.scalarCoefficient() != nullptr || node.timeScalarCoefficient() != nullptr) {
                out = scalarShape();
            } else if (node.vectorCoefficient() != nullptr) {
                const std::uint32_t dim = contextDimension(ctx);
                out = vectorShape(dim);
            } else if (node.matrixCoefficient() != nullptr) {
                const std::uint32_t dim = contextDimension(ctx);
                out = matrixShape(dim, dim);
            } else if (node.tensor3Coefficient() != nullptr) {
                const std::uint32_t dim = contextDimension(ctx);
                out = tensor3Shape(dim, dim, dim);
            } else if (node.tensor4Coefficient() != nullptr) {
                const std::uint32_t dim = contextDimension(ctx);
                out = tensor4Shape(dim, dim, dim, dim);
            }
            break;
        }

        case FormExprType::TestFunction:
        case FormExprType::TrialFunction:
        case FormExprType::DiscreteField:
        case FormExprType::StateField: {
            const auto* sig = node.spaceSignature();
            if (!sig) break;
            const std::uint32_t vd = static_cast<std::uint32_t>(std::max(1, sig->value_dimension));
            const std::uint32_t td = static_cast<std::uint32_t>(std::max(1, sig->topological_dimension));
            switch (sig->field_type) {
                case FieldType::Scalar:
                    out = scalarShape();
                    break;
                case FieldType::Vector:
                    out = vectorShape(vd);
                    break;
                case FieldType::Tensor:
                case FieldType::SymmetricTensor:
                    if (vd == 4u) out = matrixShape(2u, 2u);
                    else if (vd == 9u) out = matrixShape(3u, 3u);
                    else if (td == 2u || td == 3u) out = matrixShape(td, td);
                    break;
                default:
                    break;
            }
            break;
        }

        case FormExprType::PreviousSolutionRef: {
            if (ctx.trial_sig == nullptr) {
                break;
            }
            const auto& sig = *ctx.trial_sig;
            const std::uint32_t vd = static_cast<std::uint32_t>(std::max(1, sig.value_dimension));
            switch (sig.field_type) {
                case FieldType::Scalar:
                    out = scalarShape();
                    break;
                case FieldType::Vector:
                    out = vectorShape(vd);
                    break;
                default:
                    break;
            }
            break;
        }

        case FormExprType::HistoryWeightedSum:
        case FormExprType::HistoryConvolution: {
            // History operators return the active trial field shape (scalar or vector).
            if (ctx.trial_sig == nullptr) {
                break;
            }
            const auto& sig = *ctx.trial_sig;
            const std::uint32_t vd = static_cast<std::uint32_t>(std::max(1, sig.value_dimension));
            switch (sig.field_type) {
                case FieldType::Scalar:
                    out = scalarShape();
                    break;
                case FieldType::Vector:
                    out = vectorShape(vd);
                    break;
                default:
                    break;
            }
            break;
        }

        // Packing
        case FormExprType::AsVector: {
            if (kids.empty()) break;
            bool all_scalar = true;
            for (std::size_t k = 0; k < kids.size(); ++k) {
                const auto s = childShape(k);
                if (!isScalarShape(s)) {
                    all_scalar = false;
                    break;
                }
            }
            if (all_scalar) {
                out = vectorShape(static_cast<std::uint32_t>(kids.size()));
            }
            break;
        }
        case FormExprType::AsTensor: {
            const auto r = node.tensorRows().value_or(0);
            const auto c = node.tensorCols().value_or(0);
            if (r > 0 && c > 0) {
                out = matrixShape(static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(c));
            }
            break;
        }

        // Indexing
        case FormExprType::Component:
        case FormExprType::IndexedAccess:
            out = scalarShape();
            break;

        // Unary ops with shape propagation
        case FormExprType::Negate:
        case FormExprType::RestrictMinus:
        case FormExprType::RestrictPlus:
        case FormExprType::Jump:
        case FormExprType::Average:
        case FormExprType::TimeDerivative:
            out = childShape(0);
            break;

        case FormExprType::AbsoluteValue:
        case FormExprType::Sign:
        case FormExprType::Sqrt:
        case FormExprType::Exp:
        case FormExprType::Log:
        case FormExprType::ArcCosine:
            if (isScalarShape(childShape(0))) {
                out = scalarShape();
            }
            break;

        case FormExprType::Normalize:
            out = childShape(0);
            break;

        case FormExprType::Transpose: {
            const auto a = childShape(0);
            if (a.kind == ShapeKind::Matrix) {
                out = matrixShape(a.d1, a.d0);
            }
            break;
        }
        case FormExprType::Trace:
        case FormExprType::Determinant:
        case FormExprType::Norm:
            out = scalarShape();
            break;

        case FormExprType::Inverse:
        case FormExprType::Cofactor:
        case FormExprType::Deviator:
        case FormExprType::SymmetricPart:
        case FormExprType::SkewPart:
            out = childShape(0);
            break;

        case FormExprType::Gradient: {
            const auto a = childShape(0);
            const auto* sig = kids.size() > 0 && kids[0] ? kids[0]->spaceSignature() : nullptr;
            const std::uint32_t dim =
                sig != nullptr && sig->topological_dimension >= 1 &&
                        sig->topological_dimension <= 3
                    ? static_cast<std::uint32_t>(
                          sig->topological_dimension)
                    : contextDimension(ctx);
            if (a.kind == ShapeKind::Scalar) {
                out = vectorShape(dim);
            } else if (a.kind == ShapeKind::Vector) {
                out = matrixShape(a.d0, dim);
            } else if (a.kind == ShapeKind::Matrix) {
                out = tensor3Shape(a.d0, a.d1, dim);
            }
            break;
        }
        case FormExprType::Divergence: {
            const auto a = childShape(0);
            if (a.kind == ShapeKind::Vector) {
                out = scalarShape();
            } else if (a.kind == ShapeKind::Matrix) {
                out = vectorShape(a.d0);
            }
            break;
        }
        case FormExprType::Curl: {
            const auto a = childShape(0);
            if (a.kind == ShapeKind::Vector) {
                out = vectorShape(3u);
            }
            break;
        }
        case FormExprType::Hessian: {
            const auto a = childShape(0);
            const auto* sig = kids.size() > 0 && kids[0] ? kids[0]->spaceSignature() : nullptr;
            const std::uint32_t dim =
                sig != nullptr && sig->topological_dimension >= 1 &&
                        sig->topological_dimension <= 3
                    ? static_cast<std::uint32_t>(
                          sig->topological_dimension)
                    : contextDimension(ctx);
            if (a.kind == ShapeKind::Scalar) {
                out = matrixShape(dim, dim);
            }
            break;
        }

        // Algebra
        case FormExprType::Add:
        case FormExprType::Subtract: {
            const auto a = childShape(0);
            const auto b = childShape(1);
            if (sameShape(a, b)) out = a;
            break;
        }
        case FormExprType::Multiply: {
            const auto a = childShape(0);
            const auto b = childShape(1);
            if (a.kind == ShapeKind::Scalar && b.kind == ShapeKind::Scalar) {
                out = scalarShape();
            } else if (a.kind == ShapeKind::Scalar && b.kind != ShapeKind::Unknown) {
                out = b;
            } else if (b.kind == ShapeKind::Scalar && a.kind != ShapeKind::Unknown) {
                out = a;
            } else if (a.kind == ShapeKind::Matrix && b.kind == ShapeKind::Vector && a.d1 == b.d0) {
                out = vectorShape(a.d0);
            } else if (a.kind == ShapeKind::Vector && b.kind == ShapeKind::Matrix && a.d0 == b.d0) {
                out = vectorShape(b.d1);
            } else if (a.kind == ShapeKind::Matrix && b.kind == ShapeKind::Matrix && a.d1 == b.d0) {
                out = matrixShape(a.d0, b.d1);
            }
            break;
        }
        case FormExprType::Divide: {
            const auto a = childShape(0);
            const auto b = childShape(1);
            if (b.kind == ShapeKind::Scalar) {
                out = a;
            }
            break;
        }
        case FormExprType::InnerProduct:
        case FormExprType::DoubleContraction:
        case FormExprType::Power:
        case FormExprType::Minimum:
        case FormExprType::Maximum:
        case FormExprType::SmoothHeaviside:
        case FormExprType::SmoothAbsoluteValue:
        case FormExprType::SmoothMin:
        case FormExprType::SmoothMax:
        case FormExprType::SmoothSign:
            out = scalarShape();
            break;

        case FormExprType::OuterProduct: {
            const auto a = childShape(0);
            const auto b = childShape(1);
            if (a.kind == ShapeKind::Vector && b.kind == ShapeKind::Vector) {
                out = matrixShape(a.d0, b.d0);
            }
            break;
        }
        case FormExprType::CrossProduct:
            out = vectorShape(3u);
            break;

        case FormExprType::Conditional: {
            const auto t = childShape(1);
            const auto f = childShape(2);
            if (sameShape(t, f)) out = t;
            break;
        }

        // Matrix functions / eigen ops (output shapes)
        case FormExprType::MatrixExponential:
        case FormExprType::MatrixLogarithm:
        case FormExprType::MatrixSqrt:
        case FormExprType::MatrixExponentialDirectionalDerivative:
        case FormExprType::MatrixLogarithmDirectionalDerivative:
        case FormExprType::MatrixSqrtDirectionalDerivative:
        case FormExprType::MatrixPowerDirectionalDerivative:
        case FormExprType::SpectralDecomposition:
        case FormExprType::SpectralDecompositionDirectionalDerivative: {
            out = childShape(0);
            break;
        }
        case FormExprType::MatrixPower: {
            out = childShape(0);
            break;
        }
        case FormExprType::SymmetricEigenvector:
        case FormExprType::SymmetricEigenvectorDirectionalDerivative: {
            const auto a = childShape(0);
            if (a.kind == ShapeKind::Matrix) {
                out = vectorShape(a.d0);
            }
            break;
        }
        case FormExprType::SymmetricEigenvalue:
        case FormExprType::SymmetricEigenvalueDirectionalDerivative:
        case FormExprType::SymmetricEigenvalueDirectionalDerivativeWrtA:
        case FormExprType::Eigenvalue:
            out = scalarShape();
            break;

        default:
            break;
    }

    ctx.memo.emplace(&node, out);
    return out;
}

[[nodiscard]] bool isSquare2or3(const Shape& s) noexcept
{
    if (!isMatrixShape(s)) return false;
    if (s.d0 != s.d1) return false;
    return (s.d0 == 2u) || (s.d0 == 3u);
}

[[nodiscard]] bool eigenIndexInRange(const FormExprNode& n, std::uint32_t dim) noexcept
{
    const int which = n.eigenIndex().value_or(0);
    return (which >= 0) && (static_cast<std::uint32_t>(which) < dim);
}

[[nodiscard]] bool needsSPDCheck(FormExprType t, bool exponent_is_zero) noexcept
{
    switch (t) {
        case FormExprType::MatrixLogarithm:
        case FormExprType::MatrixSqrt:
        case FormExprType::MatrixLogarithmDirectionalDerivative:
        case FormExprType::MatrixSqrtDirectionalDerivative:
            return true;
        case FormExprType::MatrixPower:
        case FormExprType::MatrixPowerDirectionalDerivative:
            return !exponent_is_zero;
        default:
            return false;
    }
}

struct ShapeContextSeed {
    std::optional<std::uint32_t> ambient_dimension{};
    bool consistent{true};
};

void collectShapeContextSeed(const FormExprNode& node,
                             ShapeContextSeed& seed)
{
    if (const auto* signature = node.spaceSignature();
        signature != nullptr) {
        const int dimension = signature->topological_dimension;
        if (dimension < 1 || dimension > 3) {
            seed.consistent = false;
        } else if (!seed.ambient_dimension.has_value()) {
            seed.ambient_dimension =
                static_cast<std::uint32_t>(dimension);
        } else if (*seed.ambient_dimension !=
                   static_cast<std::uint32_t>(dimension)) {
            seed.consistent = false;
        }
    }
    for (const auto& child : node.childrenShared()) {
        if (child != nullptr) {
            collectShapeContextSeed(*child, seed);
        }
    }
}

[[nodiscard]] bool isKnownShape(const Shape& shape) noexcept
{
    return shape.kind != ShapeKind::Unknown;
}

[[nodiscard]] bool isSquareMatrixShape(const Shape& shape) noexcept
{
    return isMatrixShape(shape) && shape.d0 > 0u &&
           shape.d0 == shape.d1;
}

[[nodiscard]] bool hasWellTypedShapeTree(const FormExprNode& node,
                                         ShapeContext& context)
{
    const auto children = node.childrenShared();
    for (const auto& child : children) {
        if (child == nullptr ||
            !hasWellTypedShapeTree(*child, context)) {
            return false;
        }
    }

    const auto shape = inferShape(node, context);
    if (!isKnownShape(shape)) {
        return false;
    }
    const auto childShape = [&](std::size_t index) -> Shape {
        if (index >= children.size() || children[index] == nullptr) {
            return Shape{};
        }
        return inferShape(*children[index], context);
    };
    const auto hasChildren = [&](std::size_t count) noexcept {
        return children.size() == count;
    };

    switch (node.type()) {
        case FormExprType::TypedZero:
        case FormExprType::Time:
        case FormExprType::TimeStep:
        case FormExprType::EffectiveTimeStep:
        case FormExprType::JacobianDeterminant:
        case FormExprType::CurrentJacobianDeterminant:
        case FormExprType::ReferenceJacobianDeterminant:
        case FormExprType::CurrentMeanCurvature:
        case FormExprType::CurrentMeasure:
        case FormExprType::ReferenceMeasure:
        case FormExprType::CurrentMeasureVariation:
        case FormExprType::CellDiameter:
        case FormExprType::CellVolume:
        case FormExprType::FacetArea:
        case FormExprType::CellDomainId:
        case FormExprType::Coordinate:
        case FormExprType::ReferenceCoordinate:
        case FormExprType::Normal:
        case FormExprType::MeshDisplacement:
        case FormExprType::MeshVelocity:
        case FormExprType::MeshAcceleration:
        case FormExprType::CurrentCoordinate:
        case FormExprType::PreviousCoordinate:
        case FormExprType::ReferencePhysicalCoordinate:
        case FormExprType::PreviousMeshVelocity:
        case FormExprType::PredictedMeshVelocity:
        case FormExprType::CurrentNormal:
        case FormExprType::ReferenceNormal:
        case FormExprType::GeometryTrialVectorVariation:
        case FormExprType::MeshVelocityVariation:
        case FormExprType::CurrentNormalVariation:
        case FormExprType::Jacobian:
        case FormExprType::JacobianInverse:
        case FormExprType::CurrentJacobian:
        case FormExprType::ReferenceJacobian:
        case FormExprType::SurfaceJacobian:
        case FormExprType::GeometryTrialJacobianVariation:
        case FormExprType::SurfaceJacobianVariation:
            return hasChildren(0u);

        case FormExprType::CutSurfaceVariation:
            return hasChildren(2u) && node.fieldId().has_value() && node.componentIndex0().has_value();

        case FormExprType::Constant:
            return hasChildren(0u) &&
                   node.constantValue().has_value();

        case FormExprType::ParameterSymbol: {
            const auto name = node.symbolName();
            return hasChildren(0u) && name.has_value() &&
                   !name->empty();
        }

        case FormExprType::ParameterRef:
            return hasChildren(0u) && node.slotIndex().has_value();

        case FormExprType::Coefficient: {
            const int callback_count =
                static_cast<int>(node.scalarCoefficient() != nullptr) +
                static_cast<int>(node.timeScalarCoefficient() != nullptr) +
                static_cast<int>(node.vectorCoefficient() != nullptr) +
                static_cast<int>(node.matrixCoefficient() != nullptr) +
                static_cast<int>(node.tensor3Coefficient() != nullptr) +
                static_cast<int>(node.tensor4Coefficient() != nullptr);
            return hasChildren(0u) && callback_count == 1;
        }

        case FormExprType::Identity: {
            const int dimension = node.identityDim().value_or(
                static_cast<int>(contextDimension(context)));
            return hasChildren(0u) && dimension >= 1 && dimension <= 3;
        }

        case FormExprType::TestFunction:
        case FormExprType::TrialFunction:
        case FormExprType::DiscreteField:
        case FormExprType::StateField: {
            const auto* signature = node.spaceSignature();
            const bool field_id_valid =
                node.type() != FormExprType::DiscreteField &&
                        node.type() != FormExprType::StateField
                    ? true
                    : node.fieldId().has_value() &&
                          *node.fieldId() != INVALID_FIELD_ID;
            return hasChildren(0u) && signature != nullptr &&
                   signature->topological_dimension >= 1 &&
                   signature->topological_dimension <= 3 &&
                   signature->value_dimension >= 1 && field_id_valid;
        }

        case FormExprType::AsVector: {
            if (children.empty()) {
                return false;
            }
            return std::all_of(
                children.begin(),
                children.end(),
                [&](const auto& child) {
                    return child != nullptr &&
                           isScalarShape(inferShape(*child, context));
                });
        }

        case FormExprType::AsTensor: {
            const int rows = node.tensorRows().value_or(0);
            const int columns = node.tensorCols().value_or(0);
            if (rows <= 0 || columns <= 0 ||
                children.size() !=
                    static_cast<std::size_t>(rows * columns)) {
                return false;
            }
            return std::all_of(
                children.begin(),
                children.end(),
                [&](const auto& child) {
                    return child != nullptr &&
                           isScalarShape(inferShape(*child, context));
                });
        }

        case FormExprType::Component: {
            if (!hasChildren(1u)) {
                return false;
            }
            const auto operand = childShape(0u);
            const int row = node.componentIndex0().value_or(-1);
            const auto column = node.componentIndex1();
            if (isScalarShape(operand)) {
                return row == 0 && !column.has_value();
            }
            if (isVectorShape(operand)) {
                return !column.has_value() && row >= 0 &&
                       static_cast<std::uint32_t>(row) < operand.d0;
            }
            if (isMatrixShape(operand) && column.has_value()) {
                return row >= 0 && *column >= 0 &&
                       static_cast<std::uint32_t>(row) < operand.d0 &&
                       static_cast<std::uint32_t>(*column) < operand.d1;
            }
            return false;
        }

        case FormExprType::IndexedAccess:
            // A raw indexed access can carry a free index. It is not a
            // proven scalar until contraction lowering removes that index.
            return false;

        case FormExprType::Normalize:
            return hasChildren(1u) && isVectorShape(childShape(0u));

        case FormExprType::Negate:
        case FormExprType::RestrictMinus:
        case FormExprType::RestrictPlus:
        case FormExprType::Jump:
        case FormExprType::Average:
        case FormExprType::Pullback:
        case FormExprType::Pushforward:
        case FormExprType::AbsoluteValue:
        case FormExprType::Sign:
        case FormExprType::Sqrt:
        case FormExprType::Exp:
        case FormExprType::Log:
        case FormExprType::ArcCosine:
        case FormExprType::Transpose:
        case FormExprType::Gradient:
        case FormExprType::Divergence:
        case FormExprType::Curl:
        case FormExprType::Hessian:
            return hasChildren(1u) && isKnownShape(shape);

        case FormExprType::TimeDerivative:
            return hasChildren(1u) &&
                   node.timeDerivativeOrder().value_or(1) >= 1;

        case FormExprType::Trace:
            return hasChildren(1u) &&
                   isSquareMatrixShape(childShape(0u));

        case FormExprType::Determinant: {
            const auto operand = childShape(0u);
            return hasChildren(1u) && isSquareMatrixShape(operand) &&
                   operand.d0 <= 3u;
        }

        case FormExprType::Norm:
            return hasChildren(1u) && isKnownShape(childShape(0u));

        case FormExprType::Inverse:
        case FormExprType::Cofactor: {
            const auto operand = childShape(0u);
            return hasChildren(1u) && isSquareMatrixShape(operand) &&
                   operand.d0 <= 3u;
        }

        case FormExprType::Deviator:
        case FormExprType::SymmetricPart:
        case FormExprType::SkewPart:
            return hasChildren(1u) &&
                   isSquareMatrixShape(childShape(0u)) &&
                   childShape(0u).d0 <= 3u;

        case FormExprType::Add:
        case FormExprType::Subtract:
        case FormExprType::Multiply:
        case FormExprType::Divide:
        case FormExprType::OuterProduct:
            return hasChildren(2u) && isKnownShape(shape);

        case FormExprType::InnerProduct:
            return hasChildren(2u) && isKnownShape(childShape(0u)) &&
                   sameShape(childShape(0u), childShape(1u));

        case FormExprType::DoubleContraction: {
            if (!hasChildren(2u) ||
                !sameShape(childShape(0u), childShape(1u))) {
                return false;
            }
            switch (childShape(0u).kind) {
                case ShapeKind::Scalar:
                case ShapeKind::Vector:
                case ShapeKind::Matrix:
                case ShapeKind::Tensor4:
                    return true;
                default:
                    return false;
            }
        }

        case FormExprType::Power:
        case FormExprType::Minimum:
        case FormExprType::Maximum:
            return hasChildren(2u) && isScalarShape(childShape(0u)) &&
                   isScalarShape(childShape(1u));

        case FormExprType::SmoothHeaviside:
        case FormExprType::SmoothAbsoluteValue:
        case FormExprType::SmoothSign:
            return hasChildren(2u) && isScalarShape(childShape(0u)) &&
                   isScalarShape(childShape(1u));

        case FormExprType::SmoothMin:
        case FormExprType::SmoothMax:
            return hasChildren(3u) && isScalarShape(childShape(0u)) &&
                   isScalarShape(childShape(1u)) &&
                   isScalarShape(childShape(2u));

        case FormExprType::CrossProduct:
            return hasChildren(2u) && isVectorShape(childShape(0u)) &&
                   sameShape(childShape(0u), childShape(1u)) &&
                   childShape(0u).d0 == 3u;

        case FormExprType::Less:
        case FormExprType::LessEqual:
        case FormExprType::Greater:
        case FormExprType::GreaterEqual:
        case FormExprType::Equal:
        case FormExprType::NotEqual:
            return hasChildren(2u) && isScalarShape(childShape(0u)) &&
                   isScalarShape(childShape(1u));

        case FormExprType::Conditional:
            return hasChildren(3u) && isScalarShape(childShape(0u)) &&
                   isKnownShape(childShape(1u)) &&
                   sameShape(childShape(1u), childShape(2u));

        case FormExprType::MatrixExponential:
        case FormExprType::MatrixLogarithm:
        case FormExprType::MatrixSqrt:
        case FormExprType::SpectralDecomposition:
            return hasChildren(1u) && isSquare2or3(childShape(0u));

        case FormExprType::MatrixPower:
            return hasChildren(2u) && isSquare2or3(childShape(0u)) &&
                   isScalarShape(childShape(1u));

        case FormExprType::MatrixExponentialDirectionalDerivative:
        case FormExprType::MatrixLogarithmDirectionalDerivative:
        case FormExprType::MatrixSqrtDirectionalDerivative:
        case FormExprType::SpectralDecompositionDirectionalDerivative:
            return hasChildren(2u) && isSquare2or3(childShape(0u)) &&
                   sameShape(childShape(0u), childShape(1u));

        case FormExprType::MatrixPowerDirectionalDerivative:
            return hasChildren(3u) && isSquare2or3(childShape(0u)) &&
                   sameShape(childShape(0u), childShape(1u)) &&
                   isScalarShape(childShape(2u));

        case FormExprType::SymmetricEigenvalue:
        case FormExprType::Eigenvalue:
        case FormExprType::SymmetricEigenvector: {
            const auto operand = childShape(0u);
            return hasChildren(1u) && isSquare2or3(operand) &&
                   eigenIndexInRange(node, operand.d0);
        }

        case FormExprType::SymmetricEigenvectorDirectionalDerivative: {
            const auto operand = childShape(0u);
            return hasChildren(2u) && isSquare2or3(operand) &&
                   sameShape(operand, childShape(1u)) &&
                   eigenIndexInRange(node, operand.d0);
        }

        case FormExprType::SymmetricEigenvalueDirectionalDerivative:
        case FormExprType::SymmetricEigenvalueDirectionalDerivativeWrtA:
            // These specialized nodes carry additional derivative-domain
            // contracts not represented by Shape alone.
            return false;

        default:
            return false;
    }
}

} // namespace

bool hasScalarValueShape(const FormExpr& expression,
                         int ambient_dimension)
{
    if (!expression.isValid() || expression.node() == nullptr) {
        return false;
    }
    ShapeContextSeed seed;
    if (ambient_dimension != 0) {
        if (ambient_dimension < 1 || ambient_dimension > 3) {
            return false;
        }
        seed.ambient_dimension =
            static_cast<std::uint32_t>(ambient_dimension);
    }
    collectShapeContextSeed(*expression.node(), seed);
    if (!seed.consistent) {
        return false;
    }
    ShapeContext context;
    context.ambient_dimension = seed.ambient_dimension;
    return hasWellTypedShapeTree(*expression.node(), context) &&
           isScalarShape(inferShape(*expression.node(), context));
}

ValidationResult canCompileImpl(const FormExpr& integrand,
                                const ValidationOptions& options,
                                const FormExprNode::SpaceSignature* trial_sig)
{
    ValidationResult out;
    out.ok = true;
    out.cacheable = true;

    if (!integrand.isValid() || integrand.node() == nullptr) {
        out.ok = false;
        out.first_issue = ValidationIssue{
            .type = FormExprType::Constant,
            .message = "forms::jit::canCompile: invalid expression",
            .subexpr = {},
        };
        return out;
    }

    const auto& root = *integrand.node();
    bool saw_indexed_access = false;

    const auto visit = [&](const auto& self, const FormExprNode& n) -> void {
        if (!out.ok) return;

        // Name-based terminals must be resolved to slot refs before JIT lowering.
        switch (n.type()) {
            case FormExprType::ParameterSymbol:
                out.ok = false;
                out.first_issue = issue(n, "JIT: ParameterSymbol must be resolved to ParameterRef(slot)");
                return;
            case FormExprType::BoundaryFunctionalSymbol:
            case FormExprType::BoundaryIntegralSymbol:
            case FormExprType::AuxiliaryStateSymbol:
                out.ok = false;
                out.first_issue = issue(n, "JIT: coupled placeholder must be resolved to slot-based refs");
                return;
            case FormExprType::BoundaryNormal:
                out.ok = false;
                out.first_issue = issue(
                    n,
                    "JIT: boundaryNormal() reads the boundary normals of generated boundary rules; use interpreter fallback");
                return;
            case FormExprType::AuxiliaryOutputRef:
            case FormExprType::AuxiliaryOutputSymbol:
                out.ok = false;
                out.first_issue = issue(
                    n,
                    "JIT: AuxiliaryOutputRef requires runtime entity-aware lookup; use interpreter fallback");
                return;
            case FormExprType::CellDiameterVariation:
            case FormExprType::CellVolumeVariation:
            case FormExprType::FacetAreaVariation:
                out.ok = false;
                out.first_issue = issue(
                    n,
                    "JIT: shape derivatives of h(), vol() and area() read per-node entity-measure data; use interpreter fallback");
                return;

            // Measure wrappers are handled by FormCompiler -> FormIR decomposition, not by kernel lowering.
            case FormExprType::CellIntegral:
            case FormExprType::BoundaryIntegral:
            case FormExprType::InteriorFaceIntegral:
            case FormExprType::InterfaceIntegral:
            case FormExprType::CutVolumeIntegral:
            case FormExprType::GlobalIntegral:
                out.ok = false;
                out.first_issue = issue(n, "JIT: measure nodes are not valid in integrands");
                return;

            case FormExprType::IndexedAccess:
                saw_indexed_access = true;
                break;

            default:
                break;
        }

        if (n.type() == FormExprType::Coefficient) {
            if (options.strictness == Strictness::Strict) {
                out.ok = false;
                out.first_issue = issue(n, "JIT(strict): Coefficient nodes are not allowed (runtime callback)");
                return;
            }
            out.cacheable = false;
        }

        if (n.type() == FormExprType::Constitutive) {
            if (options.strictness == Strictness::Strict) {
                out.ok = false;
                out.first_issue = issue(n, "JIT(strict): Constitutive calls are not allowed (virtual dispatch)");
                return;
            }
            out.cacheable = false;
        }

        // The compiled div(dt(.)) and curl(dt(.)) read the current values
        // only, not the history of the time stencil (grad(dt(.)) reads it).
        // div(dt(u)) of an H1 vector field is lowered as trace(grad(dt(u)))
        // and compiled; any other such form is evaluated by the interpreter.
        if (n.type() == FormExprType::Divergence || n.type() == FormExprType::Curl) {
            const auto kids = n.childrenShared();
            if (!kids.empty() && kids[0] && kids[0]->type() == FormExprType::TimeDerivative &&
                !rateOfDivergenceLoweredAsGradientTrace(n)) {
                out.ok = false;
                out.first_issue = issue(n, "JIT: curl(dt(.)), and div(dt(.)) of other than an H1 vector field, "
                                           "are evaluated by the interpreter (the compiled operators omit the "
                                           "history of the time stencil)");
                return;
            }
        }

        // Spatial derivatives of external-call coefficients require explicit derivatives.
        if (n.type() == FormExprType::Gradient ||
            n.type() == FormExprType::Divergence ||
            n.type() == FormExprType::Curl ||
            n.type() == FormExprType::Hessian) {
            const auto kids = n.childrenShared();
            if (!kids.empty() && kids[0] && containsExternalCall(*kids[0])) {
                out.ok = false;
                out.first_issue = issue(n, "JIT: derivative of external-call coefficient/model is not supported; provide explicit derivative expressions");
                return;
            }
        }

        for (const auto& child : n.childrenShared()) {
            if (child) self(self, *child);
        }
    };

    visit(visit, root);

    if (!out.ok) return out;

    // Shape/domain validation for new-physics vocabulary extensions (Section 10.1).
    ShapeContext shapes;
    shapes.trial_sig = trial_sig;
    (void)inferShape(root, shapes);

    const auto validate_shapes = [&](const auto& self, const FormExprNode& n) -> void {
        if (!out.ok) return;

        const auto nshape = inferShape(n, shapes);

        const auto fail = [&](std::string msg) -> void {
            out.ok = false;
            out.first_issue = issue(n, std::move(msg));
        };

        const auto child0shape = [&]() -> Shape {
            const auto kids = n.childrenShared();
            if (kids.empty() || !kids[0]) return Shape{};
            return inferShape(*kids[0], shapes);
        };
        const auto child1shape = [&]() -> Shape {
            const auto kids = n.childrenShared();
            if (kids.size() < 2u || !kids[1]) return Shape{};
            return inferShape(*kids[1], shapes);
        };

        switch (n.type()) {
            case FormExprType::TimeDerivative: {
                const int order = n.timeDerivativeOrder().value_or(1);
                if (order < 1 || static_cast<std::size_t>(order) > assembly::jit::kMaxTimeDerivativeOrderV6) {
                    fail("JIT: dt(order) expects 1 <= order <= " +
                         std::to_string(assembly::jit::kMaxTimeDerivativeOrderV6));
                }
                break;
            }

            case FormExprType::PreviousSolutionRef: {
                const int steps = n.historyIndex().value_or(1);
                if (steps < 1 || static_cast<std::size_t>(steps) > assembly::jit::kMaxPreviousSolutionsV6) {
                    fail("JIT: PreviousSolutionRef expects 1 <= steps_back <= " +
                         std::to_string(assembly::jit::kMaxPreviousSolutionsV6));
                }
                break;
            }

            case FormExprType::Pullback:
            case FormExprType::Pushforward: {
                const auto from = n.fromConfiguration().value_or(GeometryConfiguration::Reference);
                const auto to = n.toConfiguration().value_or(GeometryConfiguration::Current);
                if (from != to) {
                    fail("JIT: generic pullback()/pushforward() frame markers are metadata-only; write the frame transform explicitly");
                }
                break;
            }

            case FormExprType::SmoothAbsoluteValue:
            case FormExprType::SmoothSign:
            case FormExprType::SmoothHeaviside: {
                const auto x = child0shape();
                const auto eps = child1shape();
                if (!isScalarShape(x) || !isScalarShape(eps)) {
                    fail("JIT: smooth unary op expects scalar inputs");
                }
                break;
            }

            case FormExprType::SmoothMin:
            case FormExprType::SmoothMax: {
                const auto kids = n.childrenShared();
                if (kids.size() != 3u || !kids[0] || !kids[1] || !kids[2]) {
                    fail("JIT: smooth min/max expects 3 children");
                    break;
                }
                const auto a = inferShape(*kids[0], shapes);
                const auto b = inferShape(*kids[1], shapes);
                const auto eps = inferShape(*kids[2], shapes);
                if (!isScalarShape(a) || !isScalarShape(b) || !isScalarShape(eps)) {
                    fail("JIT: smooth min/max expects scalar inputs");
                }
                break;
            }

            case FormExprType::MatrixExponential:
            case FormExprType::MatrixLogarithm:
            case FormExprType::MatrixSqrt: {
                const auto A = child0shape();
                if (!isSquare2or3(A)) {
                    fail("JIT: matrix function expects a 2x2 or 3x3 square matrix");
                    break;
                }
                if (needsSPDCheck(n.type(), /*exponent_is_zero=*/false)) {
                    const auto kids = n.childrenShared();
                    if (!kids.empty() && kids[0]) {
                        if (const auto cm = constantSquareMatrix2or3(*kids[0])) {
                            if (!isSPDConstantMatrix(*cm)) {
                                fail("JIT: matrix function requires SPD matrix input");
                            }
                        }
                    }
                }
                break;
            }

            case FormExprType::MatrixPower: {
                const auto kids = n.childrenShared();
                if (kids.size() != 2u || !kids[0] || !kids[1]) {
                    fail("JIT: matrix_pow expects 2 children");
                    break;
                }
                const auto A = inferShape(*kids[0], shapes);
                const auto p = inferShape(*kids[1], shapes);
                if (!isSquare2or3(A) || !isScalarShape(p)) {
                    fail("JIT: matrix_pow expects (2x2|3x3 matrix, scalar exponent)");
                    break;
                }
                bool p_is_zero = false;
                if (const auto pv = constantScalarValue(*kids[1])) {
                    p_is_zero = (*pv == 0.0);
                }
                if (needsSPDCheck(n.type(), p_is_zero)) {
                    if (const auto cm = constantSquareMatrix2or3(*kids[0])) {
                        if (!isSPDConstantMatrix(*cm)) {
                            fail("JIT: matrix_pow requires SPD matrix input for p != 0");
                        }
                    }
                }
                (void)nshape;
                break;
            }

            case FormExprType::MatrixExponentialDirectionalDerivative:
            case FormExprType::MatrixLogarithmDirectionalDerivative:
            case FormExprType::MatrixSqrtDirectionalDerivative: {
                const auto kids = n.childrenShared();
                if (kids.size() != 2u || !kids[0] || !kids[1]) {
                    fail("JIT: matrix dd expects 2 children");
                    break;
                }
                const auto A = inferShape(*kids[0], shapes);
                const auto dA = inferShape(*kids[1], shapes);
                if (!isSquare2or3(A) || !sameShape(A, dA)) {
                    fail("JIT: matrix dd expects two 2x2/3x3 matrices with matching dims");
                    break;
                }
                if (needsSPDCheck(n.type(), /*exponent_is_zero=*/false)) {
                    if (const auto cm = constantSquareMatrix2or3(*kids[0])) {
                        if (!isSPDConstantMatrix(*cm)) {
                            fail("JIT: matrix dd requires SPD matrix input");
                        }
                    }
                }
                break;
            }

            case FormExprType::MatrixPowerDirectionalDerivative: {
                const auto kids = n.childrenShared();
                if (kids.size() != 3u || !kids[0] || !kids[1] || !kids[2]) {
                    fail("JIT: matrix_pow_dd expects 3 children");
                    break;
                }
                const auto A = inferShape(*kids[0], shapes);
                const auto dA = inferShape(*kids[1], shapes);
                const auto p = inferShape(*kids[2], shapes);
                if (!isSquare2or3(A) || !sameShape(A, dA) || !isScalarShape(p)) {
                    fail("JIT: matrix_pow_dd expects (matrix, matrix, scalar)");
                    break;
                }
                bool p_is_zero = false;
                if (const auto pv = constantScalarValue(*kids[2])) {
                    p_is_zero = (*pv == 0.0);
                }
                if (needsSPDCheck(n.type(), p_is_zero)) {
                    if (const auto cm = constantSquareMatrix2or3(*kids[0])) {
                        if (!isSPDConstantMatrix(*cm)) {
                            fail("JIT: matrix_pow_dd requires SPD matrix input for p != 0");
                        }
                    }
                }
                break;
            }

            case FormExprType::SymmetricEigenvalue:
            case FormExprType::Eigenvalue: {
                const auto A = child0shape();
                if (!isSquare2or3(A)) {
                    fail("JIT: eigenvalue expects a 2x2 or 3x3 square matrix");
                    break;
                }
                if (!eigenIndexInRange(n, A.d0)) {
                    fail("JIT: eigenvalue index out of range");
                }
                break;
            }

            case FormExprType::SymmetricEigenvector: {
                const auto A = child0shape();
                if (!isSquare2or3(A)) {
                    fail("JIT: eigvec_sym expects a 2x2 or 3x3 square matrix");
                    break;
                }
                if (!eigenIndexInRange(n, A.d0)) {
                    fail("JIT: eigvec_sym index out of range");
                }
                break;
            }

            case FormExprType::SymmetricEigenvectorDirectionalDerivative: {
                const auto kids = n.childrenShared();
                if (kids.size() != 2u || !kids[0] || !kids[1]) {
                    fail("JIT: eigvec_sym_dd expects 2 children");
                    break;
                }
                const auto A = inferShape(*kids[0], shapes);
                const auto dA = inferShape(*kids[1], shapes);
                if (!isSquare2or3(A) || !sameShape(A, dA)) {
                    fail("JIT: eigvec_sym_dd expects two 2x2/3x3 matrices with matching dims");
                    break;
                }
                if (!eigenIndexInRange(n, A.d0)) {
                    fail("JIT: eigvec_sym_dd index out of range");
                }
                break;
            }

            case FormExprType::SpectralDecomposition: {
                const auto A = child0shape();
                if (!isSquare2or3(A)) {
                    fail("JIT: spectral_decomp expects a 2x2 or 3x3 square matrix");
                }
                break;
            }

            case FormExprType::SpectralDecompositionDirectionalDerivative: {
                const auto kids = n.childrenShared();
                if (kids.size() != 2u || !kids[0] || !kids[1]) {
                    fail("JIT: spectral_decomp_dd expects 2 children");
                    break;
                }
                const auto A = inferShape(*kids[0], shapes);
                const auto dA = inferShape(*kids[1], shapes);
                if (!isSquare2or3(A) || !sameShape(A, dA)) {
                    fail("JIT: spectral_decomp_dd expects two 2x2/3x3 matrices with matching dims");
                }
                break;
            }

            case FormExprType::HistoryWeightedSum:
            case FormExprType::HistoryConvolution: {
                const auto kids = n.childrenShared();
                if (kids.size() > assembly::jit::kMaxPreviousSolutionsV6) {
                    fail("JIT: history operator weights length must be <= " +
                         std::to_string(assembly::jit::kMaxPreviousSolutionsV6));
                    break;
                }
                for (const auto& w : kids) {
                    if (!w) continue;
                    const auto ws = inferShape(*w, shapes);
                    if (!isScalarShape(ws)) {
                        fail("JIT: history operator expects scalar weights");
                        break;
                    }
                }
                break;
            }

            default:
                break;
        }

        for (const auto& child : n.childrenShared()) {
            if (child) self(self, *child);
        }
    };

    validate_shapes(validate_shapes, root);

    if (out.ok && saw_indexed_access) {
        const auto a = forms::tensor::analyzeContractions(integrand);
        if (!a.ok) {
            out.ok = false;
            out.first_issue = ValidationIssue{
                .type = FormExprType::IndexedAccess,
                .message = "JIT: invalid Einstein-index usage: " + a.message,
                .subexpr = integrand.toString(),
            };
            return out;
        }
        if (!a.free_indices.empty()) {
            out.ok = false;
            out.first_issue = ValidationIssue{
                .type = FormExprType::IndexedAccess,
                .message = "JIT: result has free indices {" + formatIndexList(a.free_indices) +
                           "} but expected scalar output (integrand must be fully contracted)",
                .subexpr = integrand.toString(),
            };
            return out;
        }

        // Validate that tensor calculus can be lowered either to loop-nest IR or
        // to a scalar-expanded fallback (einsum). This mirrors the JIT lowering
        // decision and produces clearer diagnostics for unsupported patterns.
        try {
            const auto lr = forms::tensor::lowerTensorExpressionIncremental(integrand);
            if (!lr.ok) {
                out.ok = false;
                out.first_issue = ValidationIssue{
                    .type = FormExprType::IndexedAccess,
                    .message = "JIT: tensor/loop lowering failed: " + (lr.message.empty() ? std::string{"unknown error"} : lr.message),
                    .subexpr = integrand.toString(),
                };
                return out;
            }
        } catch (const std::exception& e) {
            out.ok = false;
            out.first_issue = ValidationIssue{
                .type = FormExprType::IndexedAccess,
                .message = std::string("JIT: tensor/loop lowering threw exception: ") + e.what(),
                .subexpr = integrand.toString(),
            };
            return out;
        }
    }

    return out;
}

ValidationResult canCompile(const FormExpr& integrand, const ValidationOptions& options)
{
    return canCompileImpl(integrand, options, nullptr);
}

ValidationResult canCompile(const FormIR& ir, const ValidationOptions& options)
{
    ValidationResult out;
    out.ok = true;
    out.cacheable = true;

    if (!ir.isCompiled()) {
        out.ok = false;
        out.first_issue = ValidationIssue{
            .type = FormExprType::Constant,
            .message = "forms::jit::canCompile(FormIR): FormIR is not compiled",
            .subexpr = {},
        };
        return out;
    }

    for (const auto& term : ir.terms()) {
        if (!term.integrand.isValid() || term.integrand.node() == nullptr) {
            out.ok = false;
            out.first_issue = ValidationIssue{
                .type = FormExprType::Constant,
                .message = "forms::jit::canCompile(FormIR): term integrand is invalid",
                .subexpr = term.debug_string,
            };
            return out;
        }

        if (assembly::hasFlag(term.required_data, assembly::RequiredData::CutSurfaceVariations) &&
            (term.domain != IntegralDomain::InterfaceFace || ir.kind() != FormKind::Bilinear)) {
            out.ok = false;
            out.first_issue = issue(*term.integrand.node(), "cut surface variations require a bilinear interface form");
            return out;
        }

        if (assembly::hasFlag(term.required_data, assembly::RequiredData::CutFractionDerivative) &&
            (term.domain != IntegralDomain::CutVolume || ir.kind() != FormKind::Bilinear)) {
            out.ok = false;
            out.first_issue = issue(*term.integrand.node(), "cut fraction variation requires a bilinear cut-volume form");
            return out;
        }

        if (term.exterior_boundary_measure.has_value()) {
            const auto& measure =
                *term.exterior_boundary_measure;
            const bool full_valid =
                measure.isFullPhysical() &&
                term.domain == IntegralDomain::Boundary &&
                measure.physicalBoundaryMarker() >= 0 &&
                measure.physicalBoundaryMarker() ==
                    term.boundary_marker &&
                measure.generatedActiveBoundaryMarker() == -1;
            const bool generated_valid =
                measure.isGeneratedActiveSubset() &&
                term.domain == IntegralDomain::InterfaceFace &&
                measure.physicalBoundaryMarker() >= 0 &&
                measure.generatedActiveBoundaryMarker() >= 0 &&
                measure.generatedActiveBoundaryMarker() ==
                    term.interface_marker;
            if (!full_valid && !generated_valid) {
                out.ok = false;
                out.first_issue = ValidationIssue{
                    .type = term.integrand.node()->type(),
                    .message =
                        "forms::jit::canCompile(FormIR): exterior-boundary selection is inconsistent with the lowered domain or marker",
                    .subexpr = term.debug_string,
                };
                return out;
            }
            if (generated_valid &&
                containsGeneratedExteriorTwoSidedOperator(
                    *term.integrand.node())) {
                out.ok = false;
                out.first_issue = ValidationIssue{
                    .type = term.integrand.node()->type(),
                    .message =
                        "forms::jit::canCompile(FormIR): generated active exterior boundaries are one-sided and cannot use plus restriction, jump, or average",
                    .subexpr = term.debug_string,
                };
                return out;
            }
        }

        const auto& trial_opt = ir.trialSpace();
        const FormExprNode::SpaceSignature* trial_sig = trial_opt ? &*trial_opt : nullptr;
        auto r = canCompileImpl(term.integrand, options, trial_sig);
        if (!r.ok) {
            out.ok = false;
            out.cacheable = out.cacheable && r.cacheable;
            out.first_issue = std::move(r.first_issue);
            return out;
        }
        out.cacheable = out.cacheable && r.cacheable;
    }

    return out;
}

} // namespace jit
} // namespace forms
} // namespace FE
} // namespace svmp
