#ifndef SVMP_FE_FORMS_FORM_EXPR_H
#define SVMP_FE_FORMS_FORM_EXPR_H

/**
 * @file FormExpr.h
 * @brief Symbolic weak-form expression vocabulary (AST) for FE/Forms
 */

#include "Core/Types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Build flag (set by FE CMake). Default to 0 for non-JIT builds and for
// translation units that include this header without the library definitions.
#ifndef SVMP_FE_ENABLE_LLVM_JIT
#define SVMP_FE_ENABLE_LLVM_JIT 0
#endif

namespace svmp {
namespace FE {

namespace spaces {
enum class SpaceType : std::uint8_t;
class FunctionSpace;
}

namespace forms {

class ConstitutiveModel;
class Index;
namespace tensor {
enum class IndexVariance : std::uint8_t;
struct TensorIndex;
} // namespace tensor

// ============================================================================
// Options / Modes
// ============================================================================

/**
 * @brief AD mode for Jacobian computation
 */
enum class ADMode : std::uint8_t {
    None,
    Forward,
    Reverse,
    Taylor
};

/**
 * @brief JIT compilation options (placeholder for future codegen)
 */
enum class TensorLoweringMode : std::uint8_t {
    Off,
    Auto,
    On,
};

/**
 * @brief Coordinate configuration used by frame-explicit moving-domain helpers.
 *
 * This is intentionally a small FE/Forms vocabulary enum rather than a physics
 * concept. It lets form authors make reference/current intent explicit without
 * depending on mutable mesh active-configuration state.
 */
enum class GeometryConfiguration : std::uint8_t {
    Reference,
    Current
};

/**
 * @brief Differentiation policy for frame-explicit geometry terminals.
 *
 * The default keeps current/reference geometry constant with respect to
 * solution-field differentiation. The mesh-motion mode is an explicit request
 * for monolithic moving-mesh derivatives through a registered, physics-agnostic
 * mesh-displacement unknown.
 */
enum class GeometrySensitivityMode : std::uint8_t {
    GeometryConstant,
    MeshMotionUnknowns,
    LevelSetCutDomainUnknowns
};

/**
 * @brief How much of the geometry a mesh-motion tangent differentiates.
 *
 * FrameExplicit (the default) differentiates only the frame-explicit
 * terminals (currentCoordinate(), meshVelocity(), currentNormal(), ...) and
 * gives mesh columns only to an integrand that contains one.  Complete, an
 * opt-in, differentiates every geometric quantity of x = X + d: the physical
 * gradients, divergences and Hessians of every field, the measure of every
 * integral, J(), Jinv(), detJ(), x(), normal(), h(), vol() and area(), so
 * every integral of a moving-domain residual gets mesh columns.
 */
enum class ShapeDerivative : std::uint8_t {
    FrameExplicit,
    Complete
};

enum class GeometryTangentPath : std::uint8_t {
    Auto,
    ADReference,
    SymbolicRequired,
    SymbolicWithADCheck
};

enum class CutVolumeSide : std::uint8_t {
    Negative,
    Positive
};

enum class ExteriorBoundaryScope : std::uint8_t {
    FullPhysical,
    GeneratedActiveSubset
};

/**
 * @brief Explicit selection of a physical exterior boundary integration
 * domain.
 *
 * FullPhysical is deliberately distinct from GeneratedActiveSubset. The
 * latter retains both the physical marker requested by the formulation and
 * the generated marker used by cut assembly, so later installation can
 * validate their provenance before mutating a system.
 */
class ExteriorBoundaryMeasure {
public:
    [[nodiscard]] static ExteriorBoundaryMeasure fullPhysical(
        int physical_boundary_marker)
    {
        if (physical_boundary_marker < 0) {
            throw std::invalid_argument(
                "ExteriorBoundaryMeasure::fullPhysical requires a nonnegative physical boundary marker");
        }
        return ExteriorBoundaryMeasure(
            ExteriorBoundaryScope::FullPhysical,
            physical_boundary_marker,
            -1);
    }

    [[nodiscard]] static ExteriorBoundaryMeasure generatedActiveSubset(
        int physical_boundary_marker,
        int generated_active_boundary_marker)
    {
        if (physical_boundary_marker < 0 ||
            generated_active_boundary_marker < 0) {
            throw std::invalid_argument(
                "ExteriorBoundaryMeasure::generatedActiveSubset requires nonnegative physical and generated markers");
        }
        return ExteriorBoundaryMeasure(
            ExteriorBoundaryScope::GeneratedActiveSubset,
            physical_boundary_marker,
            generated_active_boundary_marker);
    }

    [[nodiscard]] ExteriorBoundaryScope scope() const noexcept
    {
        return scope_;
    }

    [[nodiscard]] int physicalBoundaryMarker() const noexcept
    {
        return physical_boundary_marker_;
    }

    [[nodiscard]] int generatedActiveBoundaryMarker() const noexcept
    {
        return generated_active_boundary_marker_;
    }

    [[nodiscard]] bool isFullPhysical() const noexcept
    {
        return scope_ == ExteriorBoundaryScope::FullPhysical;
    }

    [[nodiscard]] bool isGeneratedActiveSubset() const noexcept
    {
        return scope_ == ExteriorBoundaryScope::GeneratedActiveSubset;
    }

    [[nodiscard]] friend bool operator==(
        const ExteriorBoundaryMeasure&,
        const ExteriorBoundaryMeasure&) noexcept = default;

private:
    ExteriorBoundaryMeasure(
        ExteriorBoundaryScope scope,
        int physical_boundary_marker,
        int generated_active_boundary_marker) noexcept
        : scope_(scope)
        , physical_boundary_marker_(physical_boundary_marker)
        , generated_active_boundary_marker_(
              generated_active_boundary_marker)
    {
    }

    ExteriorBoundaryScope scope_{ExteriorBoundaryScope::FullPhysical};
    int physical_boundary_marker_{-1};
    int generated_active_boundary_marker_{-1};
};

// Typed integration domains (Forms/IntegrationDomain.h).
class VolumeIntegrationDomain;
class InterfaceDomain;
class ContactLineDomain;
class FacetDomain;

struct SpaceSignature {
    spaces::SpaceType space_type{};
    FieldType field_type{FieldType::Scalar};
    Continuity continuity{Continuity::C0};
    int value_dimension{1};
    int topological_dimension{0};
    int polynomial_order{1};
    ElementType element_type{ElementType::Unknown};
};

struct LevelSetCutDomainSensitivity {
    FieldId level_set_field{INVALID_FIELD_ID};
    int interface_marker{-1};
    CutVolumeSide side{CutVolumeSide::Negative};
    std::optional<SpaceSignature> level_set_space{};
};

struct GeometrySensitivityOptions {
    GeometrySensitivityMode mode{GeometrySensitivityMode::GeometryConstant};
    FieldId mesh_motion_field{INVALID_FIELD_ID};
    std::vector<LevelSetCutDomainSensitivity> level_set_cut_domains{};
    /// MeshMotionUnknowns only: which geometric quantities vary with the mesh displacement.
    ShapeDerivative shape_derivative{ShapeDerivative::FrameExplicit};
    /// Complete only: the space and trial symbol of the mesh displacement in
    /// the residual being differentiated (filled by the installer and the
    /// symbolic tangent kernel; found in the residual when empty).
    std::optional<SpaceSignature> mesh_motion_space{};
    std::optional<std::string> mesh_motion_symbol{};
};

struct TensorJITOptions {
    // Rollout default: keep tensor-calculus lowering opt-in until benchmark targets are met.
    TensorLoweringMode mode{TensorLoweringMode::Off};

    // Force loop-nest lowering even when scalar expansion is "small".
    bool force_loop_nest{false};

    // Optional feedback: log when the tensor path is selected and why.
    bool log_decisions{false};

    // Lowering knobs (LoopStructureOptions).
    bool enable_symmetry_lowering{true};
    bool enable_optimal_contraction_order{true};
    bool enable_vectorization_hints{true};
    bool enable_delta_shortcuts{true};
    std::uint64_t scalar_expansion_term_threshold{64};

    // Temporary allocation knobs (TensorAllocationOptions).
    std::size_t temp_stack_max_entries{81};
    std::size_t temp_alignment_bytes{64};
    bool temp_enable_reuse{true};

    // Optional: enable Polly-related loop metadata / passes.
    bool enable_polly{false};

    // Optional: emit tiled loop nests in LLVM tensor codegen.
    bool enable_loop_tiling{true};
    std::uint32_t tile_size{0};         // 0 => auto from hardware profile
    std::uint32_t min_tiling_extent{64};
};

struct JITSpecializationOptions {
    // Master switch for emitting and using specialized kernel variants.
    bool enable{false};

    // Which sizes to specialize when compiling variants.
    bool specialize_n_qpts{true};
    bool specialize_dofs{false};

    // Simple compile-time guards to avoid code-size explosions.
    std::uint32_t max_specialized_n_qpts{32};
    std::uint32_t max_specialized_dofs{64};

    // Per-kernel cap on (size -> variant) entries kept by the wrapper.
    std::size_t max_variants_per_kernel{8};

    // Optional loop metadata for the LLVM optimizer.
    // Full unroll for trip counts <= max_unroll_trip_count; partial unroll up
    // to 4x that limit.  0 => auto from hardware profile (typically 16 for
    // 32KB L1i).  Override at runtime via SVMP_JIT_MAX_UNROLL.
    bool enable_loop_unroll_metadata{true};
    std::uint32_t max_unroll_trip_count{0};

    // Code-size budget: estimated .text bytes before DOF-loop unrolling is
    // suppressed. When the estimated specialized kernel exceeds this limit,
    // test/trial DOF loops remain as actual loops (QP loops may still unroll
    // if they fit). 0 => auto from the current hardware profile
    // (typically 3x L1i size).
    // Override at runtime via SVMP_JIT_TEXT_BUDGET.
    std::uint32_t text_budget_bytes{0};

    // Per-helper .text cap for term-group splitting. This is independent of
    // the outer unrolling budget so helper boundaries can be constrained
    // without forcing quadrature loops to remain rolled. 0 => auto from the
    // current hardware profile (typically 3/4 of L1i size).
    std::uint32_t helper_text_budget_bytes{0};

    // Estimated bytes of machine code per KernelIR op in the final emitted
    // object, used by the code-size budgets (unroll policy, helper splitting,
    // colocation grouping). 0 => the current target's fixed value from the
    // hardware profile (HardwareProfile::code_bytes_per_op).
    std::uint32_t bytes_per_op_estimate{0};

    // Estimated bytes of machine code per KernelIR op in the unrolled loop
    // body before explicit nq/nt/nj replication factors are applied. Used by
    // the budget estimator so that DOF/QP expansion is not double-counted.
    // Canonical value: HardwareProfile::kRawBytesPerOp (10).
    std::uint32_t raw_bytes_per_op_estimate{10};
};

enum class JITFastMathMode : std::uint8_t {
    // Preserve strict IEEE-style builder flags: only the multiply-adds the
    // generator emits as llvm.fmuladd may fuse. Useful for interpreter parity
    // and validation runs.
    Strict = 0,
    // Permit only contraction (the default): any multiply feeding an add may
    // fuse into one rounding, leaving reassociation and signed-zero behavior
    // strict.
    ContractOnly = 1,
    // Enable the previous relaxed builder policy for throughput-oriented runs.
    Relaxed = 2,
};

struct JITBasisBakeOptions {
    // Bake scalar basis values and affine reference derivatives into specialized
    // LLVM kernels when the basis/quadrature tuple is known at setup time.
    bool enable{true};

    // Baked lookups need compile-time DOF/QP indices. Allow the wrapper to
    // specialize DOF trip counts for small elements even when the general DOF
    // specialization switch is off.
    bool force_dof_specialization{true};

    // Guardrails against embedding very large tables or exploding code size.
    std::uint32_t max_baked_qpts{64};
    std::uint32_t max_baked_dofs{128};
    std::uint32_t max_baked_entries{8192};
};

struct JITOptions {
    // Default-on when FE is built with LLVM JIT support; the interpreter remains
    // available as a fallback and for debugging.
    bool enable{SVMP_FE_ENABLE_LLVM_JIT != 0};
    int optimization_level{2};
    bool cache_kernels{true};
    bool vectorize{true};
    bool simd_batch{true};           // SoA SIMD vectorization across batch elements (SSE2: 2-wide)
    std::string cache_directory;
    bool cache_diagnostics{false};
    std::size_t max_in_memory_kernels{1024};  // Default to 1024 to prevent unbounded memory growth
    bool dump_kernel_ir{false};
    bool dump_llvm_ir{false};
    bool dump_llvm_ir_optimized{false};
    bool debug_info{false};
    std::string dump_directory{"svmp_fe_jit_dumps"};
    JITFastMathMode fast_math_mode{JITFastMathMode::ContractOnly};
    JITSpecializationOptions specialization{};
    JITBasisBakeOptions basis_baking{};
    TensorJITOptions tensor{};
};

/**
 * @brief Options for symbolic form compilation
 */
struct SymbolicOptions {
    ADMode ad_mode{ADMode::None};
    bool use_symbolic_tangent{false};
    GeometryTangentPath geometry_tangent_path{GeometryTangentPath::Auto};
    GeometrySensitivityOptions geometry_sensitivity{};
    JITOptions jit{};
    bool simplify_expressions{true};
    bool exploit_sparsity{true};
    bool cache_expressions{true};
    bool verbose{false};
};

// ============================================================================
// Expression node types
// ============================================================================

// Scalar entries of a generated cut-surface variation. Vector and matrix
// entries are contiguous so the form compiler can index a component or row.
enum class CutSurfaceComponent : int {
    PointX, PointY, PointZ,
    NormalX, NormalY, NormalZ,
    RelativeWeight, FacetMeasure,
    ReferencePointX, ReferencePointY, ReferencePointZ,
    FieldPointX, FieldPointY, FieldPointZ,
    RelativeJacobianDeterminant,
    JacobianXX, JacobianXY, JacobianXZ,
    JacobianYX, JacobianYY, JacobianYZ,
    JacobianZX, JacobianZY, JacobianZZ,
    InverseJacobianXX, InverseJacobianXY, InverseJacobianXZ,
    InverseJacobianYX, InverseJacobianYY, InverseJacobianYZ,
    InverseJacobianZX, InverseJacobianZY, InverseJacobianZZ,
    NormalSpeed, NegativePhaseFraction, PositivePhaseFraction, VolumeFractionDerivative
};

/**
 * @brief Node tag for the form expression AST
 */
enum class FormExprType : std::uint16_t {
	    // Terminals
	    TestFunction,
	    TrialFunction,
	    DiscreteField,
	    StateField,
	    Coefficient,
	    ParameterSymbol,          ///< Runtime scalar parameter by name (setup-time identifier)
	    ParameterRef,             ///< Runtime scalar parameter by slot (JIT-friendly)
	    Constant,
	    TypedZero,             ///< Shape-preserving zero (no children, no dead subtrees)
	    BoundaryFunctionalSymbol,
	    BoundaryIntegralSymbol,   ///< Coupled boundary-integral value by name (requires Systems registration)
	    BoundaryIntegralRef,      ///< Coupled boundary-integral value by slot (JIT-friendly)
	    AuxiliaryStateSymbol,
	    AuxiliaryStateRef,        ///< Coupled auxiliary-state value by slot (JIT-friendly)
	    AuxiliaryInputSymbol,     ///< Generalized auxiliary input by name (neutral, replaces BoundaryIntegralSymbol)
	    AuxiliaryInputRef,        ///< Generalized auxiliary input by slot (JIT-friendly)
	    AuxiliaryOutputSymbol,    ///< Auxiliary model output by name (first-class coupling surface)
	    AuxiliaryOutputRef,       ///< Auxiliary model output by slot (JIT-friendly)
	    MaterialStateOldRef,      ///< Per-qpt material state load (old) by byte offset
	    MaterialStateWorkRef,     ///< Per-qpt material state load (work/current) by byte offset
	    PreviousSolutionRef,      ///< Previous solution value u^{n-k} by history index k>=1
	    Coordinate,
	    ReferenceCoordinate,
        MeshDisplacement,
        MeshVelocity,
        MeshAcceleration,
        CurrentCoordinate,
        PreviousCoordinate,
        ReferencePhysicalCoordinate,
        PreviousMeshVelocity,
        PredictedMeshVelocity,
        CurrentJacobian,
        ReferenceJacobian,
        CurrentJacobianDeterminant,
        ReferenceJacobianDeterminant,
        CurrentNormal,
        CurrentMeanCurvature,
        ReferenceNormal,
        CurrentMeasure,
        ReferenceMeasure,
        SurfaceJacobian,
        GeometryTrialVectorVariation,
        GeometryTrialJacobianVariation,
        MeshVelocityVariation,
        CurrentMeasureVariation,
        CurrentNormalVariation,
        SurfaceJacobianVariation,
	    Time,
	    TimeStep,
	    EffectiveTimeStep,        ///< Effective dt implied by dt(·) stencil coefficient (falls back to TimeStep)
	    Identity,
	    Jacobian,
	    JacobianInverse,
	    JacobianDeterminant,
	    Normal,
    CellDiameter,
    CellVolume,
    FacetArea,
    CellDomainId,

    // Differential operators
    Gradient,
    Divergence,
    Curl,
    Hessian,
    TimeDerivative,

    // Restrictions (DG trace selection)
    RestrictMinus,
    RestrictPlus,

    // DG operators
    Jump,
    Average,

    // Algebra / composition
    Negate,
    Add,
    Subtract,
    Multiply,
    Divide,
    InnerProduct,
    DoubleContraction,
    OuterProduct,
    CrossProduct,
    Pullback,
    Pushforward,
    Power,
    Minimum,
    Maximum,

    // Comparisons / predicates (return scalar 0/1)
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,

    // Ternary
    Conditional,

    // Constructors / packing
    AsVector,
    AsTensor,

    // Indexing
    Component,
    IndexedAccess,

    // Tensor ops / scalar functions
    Transpose,
    Trace,
    Determinant,
    Inverse,
    Cofactor,
    Deviator,
    SymmetricPart,
    SkewPart,
    Norm,
    Normalize,
    AbsoluteValue,
    Sign,
    Sqrt,
    Exp,
    Log,

	    // Constitutive (material-point) operator
	    Constitutive,
	    ConstitutiveOutput,

		    // Integrals
		    CellIntegral,
		    BoundaryIntegral,
		    InteriorFaceIntegral,
		    InterfaceIntegral,
            CutVolumeIntegral,

	    // Spectral / eigen (symmetric tensors)
	    SymmetricEigenvalue,
	    SymmetricEigenvalueDirectionalDerivative,
	    SymmetricEigenvalueDirectionalDerivativeWrtA,

        // -----------------------------------------------------------------
        // Section 10.1: New-physics vocabulary extensions (Forms + LLVM JIT)
        // -----------------------------------------------------------------

	        // Matrix functions (non element-wise; small dense matrices)
	        MatrixExponential,
	        MatrixLogarithm,
	        MatrixSqrt,
	        MatrixPower,

	        // Directional derivatives of matrix functions (d/dA f(A) · dA)
	        MatrixExponentialDirectionalDerivative,
	        MatrixLogarithmDirectionalDerivative,
	        MatrixSqrtDirectionalDerivative,
	        MatrixPowerDirectionalDerivative,

        // Regularized / smooth scalar approximations
        SmoothHeaviside,
        SmoothAbsoluteValue,
        SmoothMin,
        SmoothMax,
        SmoothSign,

	        // General eigendecomposition operators
	        Eigenvalue,
	        SymmetricEigenvector,
	        SpectralDecomposition,

	        // Directional derivatives of eigen operators (d/dA op(A) · dA)
	        SymmetricEigenvectorDirectionalDerivative,
	        SpectralDecompositionDirectionalDerivative,

        // Convolution / history operators
        HistoryWeightedSum,
        HistoryConvolution,

        // Generated boundary rules.  Appended: the values above enter kernel
        // and manifest hashes.
        BoundaryNormal, ///< Outward normal of the physical boundary on a generated contact-line or active-boundary rule

        // Global measure.  Appended for the same reason.
        GlobalIntegral, ///< Unit point mass: a term with no spatial integral, added once (dGlobal)

        // Complete shape derivatives of the entity measures.  Appended for the same reason.
        CellDiameterVariation, ///< Derivative of h() in the active mesh-displacement trial function
        CellVolumeVariation,   ///< Derivative of vol() in the active mesh-displacement trial function
        FacetAreaVariation,    ///< Derivative of area() in the active mesh-displacement trial function
        CutSurfaceVariation,    ///< Component of a differentiated generated-interface sample

        // Inverse cosine of a scalar.  Appended for the same reason.
        ArcCosine,              ///< acos(a) in [0, pi]; NaN outside [-1, 1]
		};

class FormExpr;

using ScalarCoefficient = std::function<Real(Real, Real, Real)>;
using TimeScalarCoefficient = std::function<Real(Real, Real, Real, Real)>;
using VectorCoefficient = std::function<std::array<Real, 3>(Real, Real, Real)>;
using MatrixCoefficient = std::function<std::array<std::array<Real, 3>, 3>(Real, Real, Real)>;
using Tensor3Coefficient = std::function<std::array<Real, 27>(Real, Real, Real)>;
using Tensor4Coefficient = std::function<std::array<Real, 81>(Real, Real, Real)>;

/**
 * @brief Base class for AST nodes
 */
class FormExprNode {
public:
    virtual ~FormExprNode() = default;

    [[nodiscard]] virtual FormExprType type() const noexcept = 0;
    [[nodiscard]] virtual std::string toString() const = 0;
    [[nodiscard]] virtual bool hasTest() const noexcept = 0;
    [[nodiscard]] virtual bool hasTrial() const noexcept = 0;

    using SpaceSignature = ::svmp::FE::forms::SpaceSignature;

	    // Optional payload accessors (used by compiler/evaluator without RTTI)
	    [[nodiscard]] virtual std::optional<Real> constantValue() const { return std::nullopt; }
	    [[nodiscard]] virtual std::optional<int> identityDim() const { return std::nullopt; }
	    [[nodiscard]] virtual std::optional<int> boundaryMarker() const { return std::nullopt; }
	    [[nodiscard]] virtual std::optional<int> interfaceMarker() const { return std::nullopt; }
	    /// Whether an interface integral states every term of its integrand
	    /// two-sided (the derivative of a two-sided term, D70); otherwise each
	    /// term is two-sided when it holds .plus(), jump() or avg().
	    [[nodiscard]] virtual bool interfaceStatesTwoSided() const { return false; }
        [[nodiscard]] virtual std::optional<CutVolumeSide> cutVolumeSide() const { return std::nullopt; }
	    [[nodiscard]] virtual std::optional<int> componentIndex0() const { return std::nullopt; }
    [[nodiscard]] virtual std::optional<int> componentIndex1() const { return std::nullopt; }
    [[nodiscard]] virtual std::optional<int> tensorRows() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<int> tensorCols() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<int> indexRank() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::array<int, 4>> indexIds() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::array<int, 4>> indexExtents() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::array<std::string_view, 4>> indexNames() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::array<tensor::IndexVariance, 4>> indexVariances() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<int> constitutiveOutputIndex() const { return std::nullopt; }
		    [[nodiscard]] virtual const SpaceSignature* spaceSignature() const { return nullptr; }
		    [[nodiscard]] virtual std::optional<int> timeDerivativeOrder() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<FieldId> fieldId() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::string_view> symbolName() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::uint32_t> slotIndex() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<int> historyIndex() const { return std::nullopt; }
		    [[nodiscard]] virtual std::optional<std::uint32_t> stateOffsetBytes() const { return std::nullopt; }
	    [[nodiscard]] virtual std::optional<int> eigenIndex() const { return std::nullopt; }
    [[nodiscard]] virtual std::optional<GeometryConfiguration> fromConfiguration() const { return std::nullopt; }
    [[nodiscard]] virtual std::optional<GeometryConfiguration> toConfiguration() const { return std::nullopt; }

    [[nodiscard]] virtual const ScalarCoefficient* scalarCoefficient() const { return nullptr; }
    [[nodiscard]] virtual const TimeScalarCoefficient* timeScalarCoefficient() const { return nullptr; }
    [[nodiscard]] virtual const VectorCoefficient* vectorCoefficient() const { return nullptr; }
    [[nodiscard]] virtual const MatrixCoefficient* matrixCoefficient() const { return nullptr; }
    [[nodiscard]] virtual const Tensor3Coefficient* tensor3Coefficient() const { return nullptr; }
    [[nodiscard]] virtual const Tensor4Coefficient* tensor4Coefficient() const { return nullptr; }
    [[nodiscard]] virtual const ConstitutiveModel* constitutiveModel() const { return nullptr; }
    [[nodiscard]] virtual std::shared_ptr<const ConstitutiveModel> constitutiveModelShared() const { return {}; }

    /**
     * @brief Child node handles (shared ownership)
     *
     * This is primarily for compiler/evaluator use; user-facing APIs should
     * treat FormExpr as the value-semantic handle.
     */
    [[nodiscard]] virtual std::vector<std::shared_ptr<FormExprNode>> childrenShared() const {
        return {};
    }

    [[nodiscard]] virtual std::vector<const FormExprNode*> children() const {
        return {};
    }

    [[nodiscard]] virtual const ExteriorBoundaryMeasure*
    exteriorBoundaryMeasure() const
    {
        return nullptr;
    }
};

// ============================================================================
// FormExpr handle
// ============================================================================

/**
 * @brief Value-semantic handle for a weak-form expression
 */
class FormExpr {
public:
    FormExpr();
    explicit FormExpr(std::shared_ptr<FormExprNode> node);

    // ---- Terminals ----
    static FormExpr testFunction(const spaces::FunctionSpace& space, std::string name = "v");
    static FormExpr trialFunction(const spaces::FunctionSpace& space, std::string name = "u");
    static FormExpr discreteField(FieldId field, const spaces::FunctionSpace& space, std::string name = "u");
    static FormExpr stateField(FieldId field, const spaces::FunctionSpace& space, std::string name = "u");

    /// Field-bound TestFunction for same-space multi-field residuals.
    /// The FieldId enables unambiguous test-row-to-field mapping in installFormulation().
    static FormExpr testFunction(FieldId field, const spaces::FunctionSpace& space, std::string name = "v");

    // Signature-based overloads (for tooling/transforms that do not have a FunctionSpace instance).
    static FormExpr testFunction(const FormExprNode::SpaceSignature& signature, std::string name = "v");
    static FormExpr trialFunction(const FormExprNode::SpaceSignature& signature, std::string name = "u");
    static FormExpr discreteField(FieldId field, const FormExprNode::SpaceSignature& signature, std::string name = "u");
    static FormExpr stateField(FieldId field, const FormExprNode::SpaceSignature& signature, std::string name = "u");

    // NOTE: Callback-based coefficients are supported for interpreter/fallback paths,
    // but are not "JIT-fast" (opaque call boundary; no inlining/vectorization).
    static FormExpr coefficient(std::string name, ScalarCoefficient func);
    static FormExpr coefficient(std::string name, TimeScalarCoefficient func);
    static FormExpr coefficient(std::string name, VectorCoefficient func);
    static FormExpr coefficient(std::string name, MatrixCoefficient func);
    static FormExpr coefficient(std::string name, Tensor3Coefficient func);
    static FormExpr coefficient(std::string name, Tensor4Coefficient func);

    static FormExpr parameter(std::string name);
    static FormExpr parameterRef(std::uint32_t slot);
    /// A resolved named terminal retains its key so another setup can rebind it.
    static FormExpr boundParameter(std::string name, std::uint32_t slot);

    static FormExpr constant(Real value);
    static FormExpr typedZero();
    static FormExpr boundaryIntegral(FormExpr integrand, int boundary_marker, std::string name);
    static FormExpr boundaryIntegralRef(std::uint32_t slot);
    static FormExpr auxiliaryState(std::string name);
    static FormExpr auxiliaryStateRef(std::uint32_t slot);

    /// Generalized auxiliary input by name (neutral replacement for boundaryIntegralValue).
    static FormExpr auxiliaryInput(std::string name);
    /// Generalized auxiliary input by slot (JIT-friendly).
    static FormExpr auxiliaryInputRef(std::uint32_t slot);
    /// Auxiliary model output by name (first-class coupling surface).
    static FormExpr auxiliaryOutput(std::string name);
    /// Auxiliary model output by slot (JIT-friendly).
    static FormExpr auxiliaryOutputRef(std::uint32_t slot);

    static FormExpr materialStateOldRef(std::uint32_t offset_bytes);
    static FormExpr materialStateWorkRef(std::uint32_t offset_bytes);
    static FormExpr previousSolution(int steps_back = 1);
	    static FormExpr coordinate();
	    static FormExpr referenceCellCoordinate();
        static FormExpr meshDisplacement();
        static FormExpr meshVelocity();
        static FormExpr meshAcceleration();
        static FormExpr currentCoordinate();
        static FormExpr previousCoordinate();
        static FormExpr referencePosition();
        static FormExpr previousMeshVelocity();
        static FormExpr predictedMeshVelocity();
        static FormExpr currentJacobian();
        static FormExpr referenceJacobian();
        static FormExpr currentJacobianDeterminant();
        static FormExpr referenceJacobianDeterminant();
        static FormExpr currentNormal();
        static FormExpr currentMeanCurvature();
        static FormExpr referenceNormal();
        static FormExpr currentMeasure();
        static FormExpr referenceMeasure();
        static FormExpr surfaceJacobian();
        static FormExpr geometryTrialVectorVariation();
        static FormExpr geometryTrialJacobianVariation();
        static FormExpr meshVelocityVariation();
        static FormExpr currentMeasureVariation();
        static FormExpr currentNormalVariation();
        static FormExpr surfaceJacobianVariation();
        static FormExpr cellDiameterVariation();
        static FormExpr cellVolumeVariation();
        static FormExpr facetAreaVariation();
        static FormExpr cutSurfaceVariation(const FormExpr& phi, const FormExpr& trial, int component);
	    static FormExpr time();
	    static FormExpr timeStep();
	    static FormExpr effectiveTimeStep();
	    static FormExpr identity();
	    static FormExpr identity(int dim);
	    static FormExpr jacobian();
	    static FormExpr jacobianInverse();
    static FormExpr jacobianDeterminant();
    static FormExpr normal();
    /**
     * @brief Outward unit normal of the physical boundary on a generated
     * boundary rule
     *
     * On a generated contact line (dL) it is the boundary normal the rule
     * carries at each point, mapped to the physical frame; on a generated
     * active boundary subset (generatedActiveSubset ds) it is the face
     * normal.  It is the wall's normal where the rule lies, not a configured
     * one.  Evaluated by the form interpreter only (not the JIT); any other
     * integral rejects it at evaluation.
     */
    static FormExpr boundaryNormal();
    static FormExpr cellDiameter();
    static FormExpr cellVolume();
    static FormExpr facetArea();
    static FormExpr cellDomainId();

    // ---- Constructors / packing ----
    static FormExpr asVector(std::vector<FormExpr> components);
    static FormExpr asTensor(std::vector<std::vector<FormExpr>> rows);
    static FormExpr constitutive(std::shared_ptr<const ConstitutiveModel> model, const FormExpr& input);
    static FormExpr constitutive(std::shared_ptr<const ConstitutiveModel> model, std::vector<FormExpr> inputs);
    static FormExpr constitutiveOutput(const FormExpr& call, std::size_t output_index);

    // ---- Differential operators ----
    [[nodiscard]] FormExpr grad() const;
    [[nodiscard]] FormExpr div() const;
    [[nodiscard]] FormExpr curl() const;
    [[nodiscard]] FormExpr hessian() const;
    [[nodiscard]] FormExpr dt(int order = 1) const;

    // ---- Restrictions (DG trace selection) ----
    [[nodiscard]] FormExpr minus() const;
    [[nodiscard]] FormExpr plus() const;

    // ---- DG operators ----
    [[nodiscard]] FormExpr jump() const;
    [[nodiscard]] FormExpr avg() const;

    // ---- Algebra ----
    [[nodiscard]] FormExpr operator-() const;
    [[nodiscard]] FormExpr operator+(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr operator-(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr operator*(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr operator/(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr operator*(Real scalar) const;
    [[nodiscard]] FormExpr operator/(Real scalar) const;

    [[nodiscard]] FormExpr inner(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr doubleContraction(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr outer(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr cross(const FormExpr& rhs) const;
    [[nodiscard]] static FormExpr pullback(FormExpr expr,
                                           GeometryConfiguration from,
                                           GeometryConfiguration to);
    [[nodiscard]] static FormExpr pushforward(FormExpr expr,
                                              GeometryConfiguration from,
                                              GeometryConfiguration to);
    [[nodiscard]] FormExpr pow(const FormExpr& exponent) const;
    [[nodiscard]] FormExpr min(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr max(const FormExpr& rhs) const;

    [[nodiscard]] FormExpr lt(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr le(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr gt(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr ge(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr eq(const FormExpr& rhs) const;
    [[nodiscard]] FormExpr ne(const FormExpr& rhs) const;

    [[nodiscard]] FormExpr conditional(const FormExpr& then_expr, const FormExpr& else_expr) const;

    // ---- Indexing ----
	    [[nodiscard]] FormExpr component(int i, int j = -1) const;
	    [[nodiscard]] FormExpr operator()(const Index& i) const;
	    [[nodiscard]] FormExpr operator()(const Index& i, const Index& j) const;
	    [[nodiscard]] FormExpr operator()(const Index& i, const Index& j, const Index& k) const;
	    [[nodiscard]] FormExpr operator()(const Index& i, const Index& j, const Index& k, const Index& l) const;
	    [[nodiscard]] FormExpr operator()(const tensor::TensorIndex& i) const;
	    [[nodiscard]] FormExpr operator()(const tensor::TensorIndex& i, const tensor::TensorIndex& j) const;
	    [[nodiscard]] FormExpr operator()(const tensor::TensorIndex& i, const tensor::TensorIndex& j, const tensor::TensorIndex& k) const;
	    [[nodiscard]] FormExpr operator()(const tensor::TensorIndex& i, const tensor::TensorIndex& j, const tensor::TensorIndex& k, const tensor::TensorIndex& l) const;

    // Advanced: construct an IndexedAccess node with explicit index metadata.
    // This is intended for tensor-calculus transforms that must preserve
    // symbolic indices without relying on `forms::Index`'s global id counter.
	    static FormExpr indexedAccessRaw(FormExpr base,
	                                     int rank,
	                                     std::array<int, 4> ids,
	                                     std::array<int, 4> extents);
	    static FormExpr indexedAccessRawWithMetadata(FormExpr base,
	                                                 int rank,
	                                                 std::array<int, 4> ids,
	                                                 std::array<int, 4> extents,
	                                                 std::array<tensor::IndexVariance, 4> variances,
	                                                 std::array<std::string, 4> names);

    // ---- Tensor ops / scalar functions ----
    [[nodiscard]] FormExpr transpose() const;
    [[nodiscard]] FormExpr trace() const;
    [[nodiscard]] FormExpr det() const;
    [[nodiscard]] FormExpr inv() const;
    [[nodiscard]] FormExpr cofactor() const;
    [[nodiscard]] FormExpr dev() const;
    [[nodiscard]] FormExpr sym() const;
    [[nodiscard]] FormExpr skew() const;
    [[nodiscard]] FormExpr norm() const;
    [[nodiscard]] FormExpr normalize() const;
    [[nodiscard]] FormExpr abs() const;
    [[nodiscard]] FormExpr sign() const;
    [[nodiscard]] FormExpr sqrt() const;
    [[nodiscard]] FormExpr exp() const;
    [[nodiscard]] FormExpr log() const;
    [[nodiscard]] FormExpr acos() const;

	    // ---- Matrix functions (small dense matrices) ----
	    [[nodiscard]] FormExpr matrixExp() const;
	    [[nodiscard]] FormExpr matrixLog() const;
	    [[nodiscard]] FormExpr matrixSqrt() const;
	    [[nodiscard]] FormExpr matrixPow(const FormExpr& exponent) const;

	    // Directional derivatives of matrix functions (Fréchet derivatives along dA).
	    [[nodiscard]] static FormExpr matrixExpDirectionalDerivative(const FormExpr& A, const FormExpr& dA);
	    [[nodiscard]] static FormExpr matrixLogDirectionalDerivative(const FormExpr& A, const FormExpr& dA);
	    [[nodiscard]] static FormExpr matrixSqrtDirectionalDerivative(const FormExpr& A, const FormExpr& dA);
	    [[nodiscard]] static FormExpr matrixPowDirectionalDerivative(const FormExpr& A,
	                                                                 const FormExpr& dA,
	                                                                 const FormExpr& exponent);

    // ---- Smooth / regularized scalar functions ----
    [[nodiscard]] FormExpr smoothAbs(const FormExpr& eps) const;
    [[nodiscard]] FormExpr smoothSign(const FormExpr& eps) const;
    [[nodiscard]] FormExpr smoothHeaviside(const FormExpr& eps) const;
    [[nodiscard]] FormExpr smoothMin(const FormExpr& rhs, const FormExpr& eps) const;
    [[nodiscard]] FormExpr smoothMax(const FormExpr& rhs, const FormExpr& eps) const;

    // Eigenvalue `which` of the symmetric part (A + A^T)/2 (2x2 and 3x3 only;
    // eigenvalues sorted descending; 0 <= which < n, other indices refused).
    [[nodiscard]] FormExpr symmetricEigenvalue(int which) const;

	    // The values of symmetricEigenvalue(which), as an Eigenvalue node: the
	    // eigenvalues of the symmetric part, not of a nonsymmetric matrix.
	    [[nodiscard]] FormExpr eigenvalue(int which) const;
	    [[nodiscard]] FormExpr symmetricEigenvector(int which) const;
	    [[nodiscard]] FormExpr spectralDecomposition() const; // eigenvectors as columns

	    [[nodiscard]] static FormExpr symmetricEigenvectorDirectionalDerivative(const FormExpr& A,
	                                                                            const FormExpr& dA,
	                                                                            int which);
	    [[nodiscard]] static FormExpr spectralDecompositionDirectionalDerivative(const FormExpr& A,
	                                                                             const FormExpr& dA);

    // History operators (weights correspond to k=1..N, i.e. u^{n-1}, u^{n-2}, ...)
    [[nodiscard]] static FormExpr historyWeightedSum(std::vector<FormExpr> weights);
    [[nodiscard]] static FormExpr historyConvolution(std::vector<FormExpr> weights);

    // Internal helpers used by symbolic differentiation.
    [[nodiscard]] static FormExpr symmetricEigenvalueDirectionalDerivative(const FormExpr& A,
                                                                           const FormExpr& dA,
                                                                           int which);
    [[nodiscard]] static FormExpr symmetricEigenvalueDirectionalDerivativeWrtA(const FormExpr& A,
                                                                               const FormExpr& B,
                                                                               const FormExpr& dA,
                                                                               int which);

	    // ---- Measures ----
	    [[nodiscard]] FormExpr dx() const;
	    [[nodiscard]] FormExpr ds(int boundary_marker = -1) const;
	    [[nodiscard]] FormExpr dS(int interior_facet_marker = -1) const;
	    [[nodiscard]] FormExpr dS(int interior_facet_marker,
                                 CutVolumeSide side) const;
	    [[nodiscard]] FormExpr dI(int interface_marker = -1) const;
	    /// This interface integral with every term of its integrand two-sided,
	    /// whatever operators it holds: the measure of the derivative of a
	    /// two-sided term, which keeps its source term's rows and blocks (D70).
	    [[nodiscard]] FormExpr withTwoSidedTerms() const;
        [[nodiscard]] FormExpr dExteriorBoundary(
            const ExteriorBoundaryMeasure& measure) const;
        [[nodiscard]] FormExpr dCutVolume(int interface_marker,
                                          CutVolumeSide side) const;
        /**
         * Unit point mass for a term with no spatial integral, such as the
         * right-hand side of a mean-value constraint, -(mu * c).dGlobal().  Its
         * test function is a global multiplier's, and its integrand holds only
         * global symbols, constants, parameters and time; installFormulation
         * adds the term once to the multiplier's row.
         */
        [[nodiscard]] FormExpr dGlobal() const;

    // ---- Typed measures (Forms/IntegrationDomain.h) ----
    // Sugar only: each lowers to the untyped measure above, so the IR and the
    // JIT kernels are those of the untyped call.
    /// dx() for VolumeDomain::full(), dCutVolume(m, side) for VolumeDomain::cut(m, side),
    /// (eq(domainId(), k) * expr).dx() for VolumeDomain::cells(k).
    [[nodiscard]] FormExpr dx(const VolumeIntegrationDomain& domain) const;
    /// dI(domain.marker()).
    [[nodiscard]] FormExpr dI(const InterfaceDomain& domain) const;
    /// Codimension-two contact line: dI(domain.marker()).
    [[nodiscard]] FormExpr dL(const ContactLineDomain& domain) const;
    /// dExteriorBoundary(domain).
    [[nodiscard]] FormExpr ds(const ExteriorBoundaryMeasure& domain) const;
    /// dS(domain.marker()) or dS(domain.marker(), *domain.side()).
    [[nodiscard]] FormExpr dS(const FacetDomain& domain) const;

    // ---- Query ----
    [[nodiscard]] bool isValid() const noexcept { return node_ != nullptr; }
    [[nodiscard]] const FormExprNode* node() const noexcept { return node_.get(); }
    [[nodiscard]] std::shared_ptr<FormExprNode> nodeShared() const noexcept { return node_; }

    [[nodiscard]] std::string toString() const;
    [[nodiscard]] bool hasTest() const noexcept;
    [[nodiscard]] bool hasTrial() const noexcept;

    using NodeTransform = std::function<std::optional<FormExpr>(const FormExprNode&)>;
    [[nodiscard]] FormExpr transformNodes(const NodeTransform& transform) const;
    /// Rebuild this operator with new operands, preserving its node-specific metadata.
    [[nodiscard]] FormExpr withChildren(std::vector<FormExpr> children) const;

private:
    std::shared_ptr<FormExprNode> node_;
};

// Convenience free functions (EDSL-style)
//
// Multiplication by a Real is the one mixed operation that does not keep the
// written order: FormExpr::operator*(Real) builds FormExpr::constant(a) * x,
// and a * x forwards to it.  So a * x, x * a and FormExpr::constant(a) * x
// are one tree, but x * FormExpr::constant(a) is another: rewriting it as
// x * a (or as a * x) changes the expression tree, and with it the kernels,
// the manifests and the JIT cache keys.  Keep the spelled-out constant where
// a bitwise-gated tree has the constant on the right.
inline FormExpr operator*(Real scalar, const FormExpr& expr) { return expr * scalar; }

// Mixed Real/FormExpr arithmetic.  Each overload builds exactly the tree of
// the spelled-out constant on the same side, e.g. `1.0 - x` is
// `FormExpr::constant(1.0) - x` and `x / 2.0` is `x / FormExpr::constant(2.0)`,
// so kernels, manifests and JIT cache keys are those of the explicit spelling.
inline FormExpr operator+(Real a, const FormExpr& b) { return FormExpr::constant(a) + b; }
inline FormExpr operator+(const FormExpr& a, Real b) { return a + FormExpr::constant(b); }
inline FormExpr operator-(Real a, const FormExpr& b) { return FormExpr::constant(a) - b; }
inline FormExpr operator-(const FormExpr& a, Real b) { return a - FormExpr::constant(b); }
inline FormExpr operator/(Real a, const FormExpr& b) { return FormExpr::constant(a) / b; }

inline FormExpr grad(const FormExpr& expr) { return expr.grad(); }
inline FormExpr div(const FormExpr& expr) { return expr.div(); }
inline FormExpr curl(const FormExpr& expr) { return expr.curl(); }
inline FormExpr inner(const FormExpr& a, const FormExpr& b) { return a.inner(b); }
inline FormExpr dot(const FormExpr& a, const FormExpr& b) { return a.inner(b); }
inline FormExpr outer(const FormExpr& a, const FormExpr& b) { return a.outer(b); }
inline FormExpr cross(const FormExpr& a, const FormExpr& b) { return a.cross(b); }
inline FormExpr pullback(FormExpr expr,
                         GeometryConfiguration from,
                         GeometryConfiguration to)
{
    return FormExpr::pullback(std::move(expr), from, to);
}
inline FormExpr pushforward(FormExpr expr,
                            GeometryConfiguration from,
                            GeometryConfiguration to)
{
    return FormExpr::pushforward(std::move(expr), from, to);
}
inline FormExpr dt(const FormExpr& a, int order = 1) { return a.dt(order); }
inline FormExpr pow(const FormExpr& a, const FormExpr& b) { return a.pow(b); }
inline FormExpr min(const FormExpr& a, const FormExpr& b) { return a.min(b); }
inline FormExpr max(const FormExpr& a, const FormExpr& b) { return a.max(b); }
inline FormExpr lt(const FormExpr& a, const FormExpr& b) { return a.lt(b); }
inline FormExpr le(const FormExpr& a, const FormExpr& b) { return a.le(b); }
inline FormExpr gt(const FormExpr& a, const FormExpr& b) { return a.gt(b); }
inline FormExpr ge(const FormExpr& a, const FormExpr& b) { return a.ge(b); }
inline FormExpr eq(const FormExpr& a, const FormExpr& b) { return a.eq(b); }
inline FormExpr ne(const FormExpr& a, const FormExpr& b) { return a.ne(b); }

// The same functions with one Real argument: the Real becomes
// FormExpr::constant(value) in its own position (see the operators above).
inline FormExpr pow(const FormExpr& a, Real b) { return a.pow(FormExpr::constant(b)); }
inline FormExpr min(const FormExpr& a, Real b) { return a.min(FormExpr::constant(b)); }
inline FormExpr min(Real a, const FormExpr& b) { return FormExpr::constant(a).min(b); }
inline FormExpr max(const FormExpr& a, Real b) { return a.max(FormExpr::constant(b)); }
inline FormExpr max(Real a, const FormExpr& b) { return FormExpr::constant(a).max(b); }
inline FormExpr lt(const FormExpr& a, Real b) { return a.lt(FormExpr::constant(b)); }
inline FormExpr lt(Real a, const FormExpr& b) { return FormExpr::constant(a).lt(b); }
inline FormExpr le(const FormExpr& a, Real b) { return a.le(FormExpr::constant(b)); }
inline FormExpr le(Real a, const FormExpr& b) { return FormExpr::constant(a).le(b); }
inline FormExpr gt(const FormExpr& a, Real b) { return a.gt(FormExpr::constant(b)); }
inline FormExpr gt(Real a, const FormExpr& b) { return FormExpr::constant(a).gt(b); }
inline FormExpr ge(const FormExpr& a, Real b) { return a.ge(FormExpr::constant(b)); }
inline FormExpr ge(Real a, const FormExpr& b) { return FormExpr::constant(a).ge(b); }
inline FormExpr eq(const FormExpr& a, Real b) { return a.eq(FormExpr::constant(b)); }
inline FormExpr eq(Real a, const FormExpr& b) { return FormExpr::constant(a).eq(b); }
inline FormExpr ne(const FormExpr& a, Real b) { return a.ne(FormExpr::constant(b)); }
inline FormExpr ne(Real a, const FormExpr& b) { return FormExpr::constant(a).ne(b); }
inline FormExpr conditional(const FormExpr& cond, const FormExpr& t, const FormExpr& f) {
    return cond.conditional(t, f);
}
inline FormExpr component(const FormExpr& a, int i, int j = -1) { return a.component(i, j); }
inline FormExpr transpose(const FormExpr& a) { return a.transpose(); }
inline FormExpr trace(const FormExpr& a) { return a.trace(); }
inline FormExpr det(const FormExpr& a) { return a.det(); }
inline FormExpr inv(const FormExpr& a) { return a.inv(); }
inline FormExpr cofactor(const FormExpr& a) { return a.cofactor(); }
inline FormExpr dev(const FormExpr& a) { return a.dev(); }
inline FormExpr sym(const FormExpr& a) { return a.sym(); }
inline FormExpr skew(const FormExpr& a) { return a.skew(); }
inline FormExpr norm(const FormExpr& a) { return a.norm(); }
inline FormExpr normalize(const FormExpr& a) { return a.normalize(); }
inline FormExpr abs(const FormExpr& a) { return a.abs(); }
inline FormExpr sign(const FormExpr& a) { return a.sign(); }
inline FormExpr sqrt(const FormExpr& a) { return a.sqrt(); }
inline FormExpr exp(const FormExpr& a) { return a.exp(); }
inline FormExpr log(const FormExpr& a) { return a.log(); }
inline FormExpr acos(const FormExpr& a) { return a.acos(); }
inline FormExpr expm(const FormExpr& A) { return A.matrixExp(); }
inline FormExpr logm(const FormExpr& A) { return A.matrixLog(); }
inline FormExpr sqrtm(const FormExpr& A) { return A.matrixSqrt(); }
inline FormExpr powm(const FormExpr& A, const FormExpr& p) { return A.matrixPow(p); }
inline FormExpr smoothAbs(const FormExpr& a, const FormExpr& eps) { return a.smoothAbs(eps); }
inline FormExpr smoothSign(const FormExpr& a, const FormExpr& eps) { return a.smoothSign(eps); }
inline FormExpr smoothHeaviside(const FormExpr& a, const FormExpr& eps) { return a.smoothHeaviside(eps); }
inline FormExpr smoothMin(const FormExpr& a, const FormExpr& b, const FormExpr& eps) { return a.smoothMin(b, eps); }
inline FormExpr smoothMax(const FormExpr& a, const FormExpr& b, const FormExpr& eps) { return a.smoothMax(b, eps); }
inline FormExpr eigenvalue(const FormExpr& A, int which) { return A.eigenvalue(which); }
inline FormExpr eigvec_sym(const FormExpr& A, int which) { return A.symmetricEigenvector(which); }
inline FormExpr spectralDecomp(const FormExpr& A) { return A.spectralDecomposition(); }
inline FormExpr jump(const FormExpr& expr) { return expr.jump(); }
inline FormExpr avg(const FormExpr& expr) { return expr.avg(); }
inline FormExpr minus(const FormExpr& expr) { return expr.minus(); }
inline FormExpr plus(const FormExpr& expr) { return expr.plus(); }

} // namespace forms
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_FORMS_FORM_EXPR_H
