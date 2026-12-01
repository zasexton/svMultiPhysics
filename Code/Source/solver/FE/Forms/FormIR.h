#ifndef SVMP_FE_FORMS_FORM_IR_H
#define SVMP_FE_FORMS_FORM_IR_H

/**
 * @file FormIR.h
 * @brief Compiled representation for FE/Forms expressions
 */

#include "Assembly/AssemblyKernel.h"
#include "Forms/FormExpr.h"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace svmp {
namespace FE {
namespace forms {

namespace jit {
class JITCompiler;
class JITKernelWrapper;
} // namespace jit

/**
 * @brief Integration domain for an integral term
 */
enum class IntegralDomain : std::uint8_t {
    Cell,
    Boundary,
    InteriorFace,
    InterfaceFace,
    CutVolume
};

/**
 * @brief A single integral term (domain + integrand)
 */
struct IntegralTerm {
    [[nodiscard]] bool matchesInteriorFacet(int marker, geometry::CutIntegrationSide side) const noexcept;

    IntegralDomain domain{IntegralDomain::Cell};

    // For boundary integrals: marker >= 0 restricts to that marker; marker < 0 means "all".
    int boundary_marker{-1};

    // For interface integrals: marker >= 0 selects a registered interface
    // surface; marker < 0 means "all".  For InteriorFace terms, the same
    // slot carries an optional marker-backed interior facet-set id.
    int interface_marker{-1};

    // For side-selected cut-adjacent interior facets. An empty value retains
    // legacy marker-only interior-face dispatch.
    std::optional<CutVolumeSide> interior_facet_side{};

    // For cut-volume integrals: selects the level-set side under interface_marker.
    CutVolumeSide cut_volume_side{CutVolumeSide::Negative};

    // Continuous-time metadata: if > 0, this term contains dt(·,k) and represents
    // the k-th time derivative contribution (time discretization handled elsewhere).
    int time_derivative_order{0};

    // For interface integrals: whether the term reads the plus side (it
    // holds .plus(), jump() or avg()), classified from the source integrand
    // before any optimization; a derived (tangent) term keeps the
    // classification of its source term.  On a two-sided generated interface
    // a term without it belongs to the minus row and the minus-minus block
    // only (D70).
    bool interface_two_sided{false};

    // Integrand expression (no measure wrapper)
    FormExpr integrand{};

    // Cached string form for diagnostics
    std::string debug_string{};

    // Data requirements for this term
    assembly::RequiredData required_data{assembly::RequiredData::None};

    // Present only for an explicitly selected physical exterior boundary.
    // FullPhysical terms dispatch through Boundary; GeneratedActiveSubset
    // terms dispatch through InterfaceFace while retaining their physical
    // boundary identity for installation-time provenance validation.
    std::optional<ExteriorBoundaryMeasure> exterior_boundary_measure{};
};

/**
 * @brief Kind of form (how TrialFunction is interpreted during evaluation)
 */
enum class FormKind : std::uint8_t {
    Linear,     ///< L(v): TrialFunction should not appear
    Bilinear,   ///< a(u,v): TrialFunction is interpreted as basis/test-trial variation
    Residual    ///< F(u;v): TrialFunction is interpreted as the current solution field
};

/**
 * @brief Intermediate representation of a compiled form
 *
 * FormIR owns the integral-term decomposition plus per-term metadata
 * (required assembly context data, markers, etc.). Execution is performed by
 * FE/Forms kernels that evaluate each term against an AssemblyContext.
 */
class FormIR {
public:
    FormIR();
    ~FormIR();

    FormIR(FormIR&&) noexcept;
    FormIR& operator=(FormIR&&) noexcept;

    FormIR(const FormIR&) = delete;
    FormIR& operator=(const FormIR&) = delete;

    [[nodiscard]] bool isCompiled() const noexcept;
    [[nodiscard]] FormKind kind() const noexcept;
    [[nodiscard]] assembly::RequiredData requiredData() const noexcept;
    [[nodiscard]] const std::vector<assembly::FieldRequirement>& fieldRequirements() const noexcept;
    [[nodiscard]] const std::optional<FormExprNode::SpaceSignature>& testSpace() const noexcept;
    [[nodiscard]] const std::optional<FormExprNode::SpaceSignature>& trialSpace() const noexcept;
    [[nodiscard]] int maxTimeDerivativeOrder() const noexcept;
    [[nodiscard]] bool isTransient() const noexcept { return maxTimeDerivativeOrder() > 0; }
    [[nodiscard]] bool hasExplicitTimeDependency() const noexcept;
    [[nodiscard]] const GeometrySensitivityOptions& geometrySensitivityOptions() const noexcept;
    [[nodiscard]] bool hasGeometrySensitivityTerminals() const noexcept;
    [[nodiscard]] bool geometrySensitivityActive() const noexcept;

	    [[nodiscard]] bool hasCellTerms() const noexcept;
	    [[nodiscard]] bool hasBoundaryTerms() const noexcept;
	    [[nodiscard]] bool hasInteriorFaceTerms() const noexcept;
	    [[nodiscard]] bool hasInterfaceFaceTerms() const noexcept;
        [[nodiscard]] bool hasCutVolumeTerms() const noexcept;

    [[nodiscard]] assembly::RequiredData cutDomainRequiredData(int marker, geometry::CutIntegrationSide side) const noexcept;
    [[nodiscard]] assembly::RequiredData interiorFacetRequiredData(int marker, geometry::CutIntegrationSide side) const noexcept;

    /** Cut-geometry sources, in kernel-table order, for exactly this marker
     *  (-1 denotes the all-marker kernel) and optional generated-side group. */
    [[nodiscard]] std::span<const FieldId> cutSurfaceFields(
        int marker, std::optional<bool> two_sided = {}) const noexcept;

    [[nodiscard]] const std::vector<IntegralTerm>& terms() const noexcept;

    [[nodiscard]] std::string dump() const;

    /**
     * @brief Deep-copy this FormIR (explicit clone; FormIR is otherwise move-only)
     *
     * This is intended for caching and setup-time rewrites where a template FormIR
     * must be reused without mutating the cached instance.
     */
    [[nodiscard]] FormIR clone() const;

    /**
     * @brief Apply a node-level transformation to every term integrand
     *
     * This is intended for setup-time rewrites (e.g., resolving ParameterSymbol
     * terminals to ParameterRef slots). It is not used on the assembly hot path.
     */
    void transformIntegrands(const FormExpr::NodeTransform& transform);

    using TermTransform = std::function<std::optional<FormExpr>(const FormExprNode&, const IntegralTerm&)>;

    /**
     * @brief Apply a node-level transformation to every term integrand, with term context
     *
     * This overload provides access to the current IntegralTerm (domain, marker, etc.)
     * while rewriting. It is intended for setup-time rewrites that need domain-aware
     * bookkeeping (e.g., inlinable constitutive state-update programs).
     */
    void transformIntegrands(const TermTransform& transform);

private:
    friend class FormCompiler;
    friend class jit::JITCompiler;
    friend class jit::JITKernelWrapper;

    void setCompiled(bool compiled);
    void setKind(FormKind kind);
    void setRequiredData(assembly::RequiredData required);
    void setFieldRequirements(std::vector<assembly::FieldRequirement> reqs);
    void setTestSpace(std::optional<FormExprNode::SpaceSignature> sig);
    void setTrialSpace(std::optional<FormExprNode::SpaceSignature> sig);
    void setMaxTimeDerivativeOrder(int order);
    void setHasExplicitTimeDependency(bool has_time_dependency);
    void setGeometrySensitivityOptions(GeometrySensitivityOptions options);
    void setHasGeometrySensitivityTerminals(bool has_terminals);
    void setTerms(std::vector<IntegralTerm> terms);
    void setDump(std::string dump);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct InterfaceSummands {
    FormExpr one_sided;
    FormExpr two_sided;
};

/// Classify additive contributions of a generated interface before optimization or differentiation.
[[nodiscard]] InterfaceSummands splitInterfaceSummands(const FormExpr& expr);
[[nodiscard]] bool holdsTwoSidedInterfaceOperator(const FormExprNode* node) noexcept;

/// Reapply the original domain, marker and side selection to a compiled term's integrand or derivative.
[[nodiscard]] FormExpr wrapIntegralTermMeasure(const FormExpr& integrand, const IntegralTerm& term);

/// Whether an interface term reads the plus side: classified two-sided when
/// compiled, or holding .plus(), jump() or avg() (D70).
[[nodiscard]] bool interfaceTermIsTwoSided(const IntegralTerm& term) noexcept;

/// Whether the interface terms of @p ir on @p interface_marker (and on every
/// marker) mix one-sided and two-sided terms, whose rows and blocks differ
/// on a two-sided generated interface (D70).
[[nodiscard]] bool interfaceTermsMixSidesOnMarker(const FormIR& ir, int interface_marker) noexcept;

/// interfaceTermsMixSidesOnMarker() for some marker.
[[nodiscard]] bool interfaceTermsMixSides(const FormIR& ir) noexcept;

} // namespace forms
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_FORMS_FORM_IR_H
