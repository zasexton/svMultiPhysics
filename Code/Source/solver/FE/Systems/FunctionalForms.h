/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_FUNCTIONAL_FORMS_H
#define SVMP_FE_SYSTEMS_FUNCTIONAL_FORMS_H

/**
 * @file FunctionalForms.h
 * @brief Named functionals of a formulation, stated as measured 0-forms
 *
 * A functional is a scalar of the state, an energy, a power, a dissipation
 * rate or a measure, written with the same language as a residual: a sum of
 * integrals of a scalar integrand that has no test or trial function,
 *
 *   E = (0.5 * rho * inner(u, u)).dx(Omega) + gamma.dI(L.interface()),
 *
 * with the measures an evaluator integrates (dx, ds, dI, dL, dCutVolume and
 * the typed domains that lower to them; not dS, the interior facets).  A formulation declares its functionals on the FE
 * system (an attachment, in declaration order), usually through
 * FormulationBuilder::quantity; an evaluator of functionals reads the
 * declarations (D49 step E1).  Declaring a functional changes no operator,
 * kernel or constraint of the system.
 *
 * A Quantity is the one handle of a functional (design 10, step M1): the
 * same name, kind and measured 0-form is declared on the system
 * (FormulationBuilder::quantity) and drives an auxiliary model as an input
 * (FESystem::auxiliaryInput, through inputFunctional).
 */

#include "Core/Types.h"
#include "Forms/BoundaryFunctional.h"
#include "Forms/FormExpr.h"
#include "Forms/IntegrationDomain.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace interfaces { class LevelSetGeometrySnapshot; }
namespace geometry { enum class CutIntegrationSide : std::uint8_t; }
namespace systems {

class FESystem;

/// What a declared functional measures.
enum class FunctionalKind : std::uint8_t {
    Stored,          ///< an energy of the state
    Power,           ///< a rate of work done on the system
    DissipationRate, ///< a nonnegative rate of energy loss
    Measure,         ///< a length, area or volume
    Integral         ///< any other integral of the state, e.g. the flow rate through an outlet
};

/// "stored", "power", "dissipation_rate", "measure", "integral" (or "unknown").
[[nodiscard]] const char* functionalKindName(FunctionalKind kind) noexcept;

/// One named functional: a measured 0-form and the owner that declared it.
struct FunctionalFormDeclaration {
    std::string name{};
    FunctionalKind kind{FunctionalKind::Stored};
    forms::FormExpr form{};
    std::string owner{};
};

/// The functionals declared on an FE system (its attachment), in order.
struct FunctionalFormStore {
    std::vector<FunctionalFormDeclaration> declarations{};
};

/**
 * @brief Declares one functional on @p system.
 *
 * Throws InvalidArgumentException, before the system is set up, when the
 * name or the owner is empty, the name is already declared, or the form is
 * not a measured 0-form: a valid sum of integrals (dx, ds, dI, dL,
 * dCutVolume; an interior-facet integral, dS, is rejected because it is not
 * evaluated) without a test or trial function.  Throws after setup.
 */
void declareFunctionalForm(FESystem& system, FunctionalFormDeclaration declaration);

/// The functionals declared on @p system, in declaration order (empty when none).
[[nodiscard]] std::span<const FunctionalFormDeclaration> functionalForms(const FESystem& system) noexcept;

/**
 * @brief The form of the functional declared on @p system as @p prefix
 * followed by @p name.
 *
 * The first declaration, in declaration order, whose name is the
 * concatenation of @p prefix and @p name (names are unique, so the only
 * one); none when no such functional is declared.  Not collective.
 */
[[nodiscard]] std::optional<forms::FormExpr> functionalForm(const FESystem& system,
                                                            std::string_view prefix,
                                                            std::string_view name);

/// Whether @p form is a sum (+, -, unary -) of integrals.
[[nodiscard]] bool isSumOfIntegrals(const forms::FormExpr& form);

/// Whether @p form is one integral, possibly under unary minus: a sum of
/// integrals (isSumOfIntegrals) of exactly one term, whose integrand is one
/// function.
[[nodiscard]] bool isSingleIntegral(const forms::FormExpr& form);

/**
 * @brief A functional of the state: a name, a kind and a measured 0-form
 *
 * The one handle of a functional.  quantity() checks the form once; the
 * handle is then declared on the system (FormulationBuilder::quantity) or
 * drives an auxiliary model as an input (FESystem::auxiliaryInput).  A
 * quantity that is only an input may be unnamed: its input record then
 * takes the generated name of the input.
 */
class Quantity {
public:
    Quantity() = default;

    [[nodiscard]] bool isValid() const noexcept { return form_.isValid(); }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] FunctionalKind kind() const noexcept { return kind_; }
    /// The measured 0-form.
    [[nodiscard]] const forms::FormExpr& form() const noexcept { return form_; }

private:
    friend Quantity quantity(std::string name, FunctionalKind kind, forms::FormExpr measured_form);

    std::string name_{};
    FunctionalKind kind_{FunctionalKind::Stored};
    forms::FormExpr form_{};
};

/**
 * @brief The quantity @p name of kind @p kind stated by @p measured_form
 *
 * Throws InvalidArgumentException when the kind is invalid or the form is
 * not a measured 0-form: a valid sum of integrals (dx, ds, dI, dL,
 * dCutVolume; dS is rejected because it is not evaluated) without a test or
 * trial function.  The name may be empty.
 */
[[nodiscard]] Quantity quantity(std::string name, FunctionalKind kind, forms::FormExpr measured_form);

/**
 * @brief The functional record of @p quantity used as an auxiliary input
 *
 * The input path evaluates one integral over the exterior boundary or the
 * cells, so the form must be one of
 *
 *   integrand.ds(m), m >= 0, and integrand.ds(BoundaryDomain)
 *       forms::boundaryFunctional(form, name): the integrand, the physical
 *       marker, the generated marker of a generated-active boundary, a sum;
 *   integrand.dx()
 *       the domain functional: the integrand, boundary marker -1, the name,
 *       a sum, is_domain_functional and every cell (region marker -1).
 *
 * Any other measure (dI, dL, dCutVolume, ds() over every boundary) or a sum
 * of integrals throws InvalidArgumentException naming what was found.
 */
[[nodiscard]] forms::BoundaryFunctional inputFunctional(const Quantity& quantity);

/// The generated domains of a boundary that a per-boundary functional is integrated over.
enum class BoundaryFunctionalMeasure : std::uint8_t {
    ContactLines,        ///< the intersection of the interface with the boundary (dL)
    ActiveBoundarySubset ///< the part of the physical boundary on the chosen side (ds)
};

/**
 * @brief A functional of every boundary an interface meets, stated by its integrand.
 *
 * Which boundaries an interface meets, and their intersections and active boundary subsets,
 * follow the interface, so a formulation cannot name these domains when it
 * is set up.  It states the integrand instead (a scalar without a test or
 * trial function and without a measure) and which domains of a boundary it is
 * integrated over; an evaluator integrates it over those domains of each
 * boundary in the interface's geometry snapshot (boundaryFunctionalForm).  The
 * functional of boundary b is named by boundaryFunctionalName.
 */
struct BoundaryFunctionalFormDeclaration {
    std::string prefix{};   ///< the name of the interface's functionals, e.g. "interface.<marker>."
    /// The entry of one boundary's functional before its quantity; {} takes
    /// the boundary marker (catalogueEntryName).
    std::string boundary_entry{};
    std::string quantity{};
    FunctionalKind kind{FunctionalKind::Stored};
    BoundaryFunctionalMeasure measure{BoundaryFunctionalMeasure::ContactLines};
    /// The integrand of every boundary not in by_boundary (none when invalid).
    forms::FormExpr integrand{};
    /// The integrand of one boundary, by its marker.
    std::vector<std::pair<int, forms::FormExpr>> by_boundary{};
    std::string owner{};
};

/// The per-boundary functionals declared on an FE system (its attachment), in order.
struct BoundaryFunctionalFormStore {
    std::vector<BoundaryFunctionalFormDeclaration> declarations{};
};

/**
 * @brief Declares one per-boundary functional on @p system.
 *
 * Throws InvalidArgumentException, before the system is set up, when the
 * prefix, quantity or owner is empty, the pair (prefix, quantity) is already
 * declared, no integrand is given, a boundary is listed twice, the boundary
 * entry lacks {}, or an integrand is not a scalar integrand of a 0-form (it
 * must not contain a measure, a test or a trial function).  Throws after setup.
 */
void declareBoundaryFunctionalForm(FESystem& system, BoundaryFunctionalFormDeclaration declaration);

/// The per-boundary functionals declared on @p system, in declaration order (empty when none).
[[nodiscard]] std::span<const BoundaryFunctionalFormDeclaration> boundaryFunctionalForms(
    const FESystem& system) noexcept;

/// catalogueEntryName(boundary_entry + quantity, prefix, boundary): the entry, its {} taking the boundary
/// marker, under the prefix.
[[nodiscard]] std::string boundaryFunctionalName(const BoundaryFunctionalFormDeclaration& declaration, int boundary);

/**
 * @brief The functional of one boundary as a measured 0-form.
 *
 * The integrand of @p boundary (its by_boundary entry, else the integrand of every
 * boundary) integrated over @p contact_lines (dL) or @p active_boundary_subsets (ds), as the
 * declaration's measure says, summed in the order given.  Invalid when the
 * boundary has no integrand or no domain of that kind.
 */
[[nodiscard]] forms::FormExpr boundaryFunctionalForm(const BoundaryFunctionalFormDeclaration& declaration,
                                                 int boundary,
                                                 std::span<const forms::ContactLineDomain> contact_lines,
                                                 std::span<const forms::BoundaryDomain> active_boundary_subsets);

/// One declared per-boundary functional of one boundary as a measured 0-form.
struct DeclaredBoundaryFunctionalForm {
    int boundary{-1};
    std::string quantity{};
    std::string name{};   ///< boundaryFunctionalName(declaration, boundary)
    forms::FormExpr form{};
};

/**
 * @brief The per-boundary forms declaredBoundaryFunctionalForms built on an FE
 *        system (its attachment, made with the first declaration)
 *
 * Each with what decides it: the declaration (its index), the boundary and
 * the markers of the boundary's intersections with the interface and of its
 * active parts, in order.  The same inputs then return the same expression,
 * node for node, every time, without building it again (the declarations are
 * fixed once the system is set up), so an evaluation that keeps values by
 * form (evaluateFunctionalFormsOnState) finds them.
 */
struct DeclaredBoundaryFunctionalFormCache {
    struct Built {
        std::size_t declaration{0};
        int boundary{-1};
        std::vector<int> intersection_markers{};
        std::vector<int> active_part_markers{};
        /// The form and its name, or none where the boundary has no
        /// integrand or no domain of the declaration's kind.
        std::optional<DeclaredBoundaryFunctionalForm> result{};
    };
    /// At most kMaxBuilt; a boundary's domains change only when the
    /// interface meets it differently.
    static constexpr std::size_t kMaxBuilt = 1024;
    mutable std::vector<Built> built{};
};

/**
 * @brief The declared per-boundary functionals of one interface on a snapshot.
 *
 * The per-boundary functionals declared on @p system (declareBoundaryFunctionalForm)
 * under @p prefix whose quantity is one of @p quantities, as measured
 * 0-forms of each boundary of @p boundaries over its domains in @p snapshot:
 * the interface's contact lines with the boundary and the boundary's parts on
 * @p active_side.  Named by boundaryFunctionalName, by boundary in the order
 * of @p boundaries and then in declaration order; a boundary without an
 * integrand or without a domain of that kind has none.  A form built before
 * for the same declaration, boundary and domain markers is returned again
 * (DeclaredBoundaryFunctionalFormCache).  Not collective: the snapshot lists
 * the same boundary domains on every rank.
 */
[[nodiscard]] std::vector<DeclaredBoundaryFunctionalForm> declaredBoundaryFunctionalForms(
    const FESystem& system,
    std::string_view prefix,
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    std::span<const int> boundaries,
    geometry::CutIntegrationSide active_side,
    std::span<const std::string_view> quantities);

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_FUNCTIONAL_FORMS_H
