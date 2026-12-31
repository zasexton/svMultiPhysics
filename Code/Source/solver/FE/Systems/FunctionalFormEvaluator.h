/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_FUNCTIONAL_FORM_EVALUATOR_H
#define SVMP_FE_SYSTEMS_FUNCTIONAL_FORM_EVALUATOR_H

/**
 * @file FunctionalFormEvaluator.h
 * @brief Values of measured 0-forms, the same at any rank count
 *
 * A functional is a measured 0-form (FunctionalForms.h): a sum (+, -, unary
 * -) of integrals of scalar integrands without a test or trial function.
 * The evaluator integrates each integral of such a form at one state (never
 * with an operator kernel).  Where its options enable the JIT
 * (functionalIntegrandOptions: those of the system's forms) and the JIT
 * accepts an integrand (forms::jit::canCompile, its named parameters bound to
 * the system's kernel slots), its values at the quadrature points of an element
 * come from one call of its compiled kernel
 * (forms::jit::JITFunctionalKernelWrapper::evaluateCellPoints,
 * evaluateBoundaryFacePoints); otherwise, and on two-sided interface faces,
 * the form interpreter evaluates it point by point.  The two differ only by
 * the integrand's own round-off.  The measures:
 *
 *   dx                           every locally owned cell, with its standard
 *                                quadrature;
 *   ds(m), full-physical ds      the boundary faces of marker m (all markers
 *                                for m = -1) of locally owned cells;
 *   dCutVolume(m, side)          the cut context's volume rules of (m, side);
 *                                a volume rule marked full-cell equivalent,
 *                                whose measure is its parent cell's, is
 *                                integrated with the cell rule of the primary
 *                                field at no minimum order
 *                                (QuadratureFactory::cell_rule);
 *   dI(m), dL(m),                the cut context's interface rules of marker
 *   generated-active-boundary ds   m: a level-set interface, the intersection
 *                                of an interface with a boundary (dL) or a
 *                                generated active boundary;
 *
 * the cut rules on locally owned parent cells.  dS, and dI and dCutVolume
 * without a marker, are rejected.  For a generated interface the cut rules are those
 * of the authoritative geometry snapshot imported into the cut context; the
 * cut loops assert that every snapshot is current for the mesh.
 *
 * Every quadrature term w_q f_q of every rank goes into an exact accumulator
 * (ExactAccumulator), and the ranks' accumulators are combined and rounded
 * once (collectiveExactSums).  The value of a form therefore depends only on
 * the state and the rules: not on the order of the terms, the partition or
 * the number of ranks.  The absolute mass, the sum of |w_q f_q|, is reduced
 * the same way; it bounds the round-off of any other summation of the same
 * terms.
 *
 * Over the same quadrature points the evaluator also counts the points of
 * every integral of a form (a point of two integrals counts once for each)
 * and, for a form that is one integral (isSingleIntegral), takes the largest
 * value of its integrand, the integral's sign applied, and counts the points
 * at which that value is above zero and below zero (its sign census).  The
 * counts, and the counts of the points whose integrand is NaN, are reduced
 * exactly with the sums; the largest values with one collectiveMaxDoubles.
 * All are the same at every rank count.
 *
 * Every function here is collective over its communicator: every rank passes
 * the same forms in the same order.  A rank-local failure is rethrown on that
 * rank and reported on the others before any reduction.
 */

#include "Core/Types.h"
#include "Forms/FormExpr.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace assembly {
class CutIntegrationContext;
class FunctionalAssembler;
class FunctionalKernel;
} // namespace assembly
namespace geometry { enum class CutIntegrationSide : std::uint8_t; }

namespace systems {

class CollectiveCommunicator;
class FESystem;
class ParameterRegistry;
struct OperatorStageMeasurementMetadata;
struct SystemStateView;

/// The sign census of a form that is one integral (isSingleIntegral): the
/// numbers of its quadrature points, on every rank, at which its integrand,
/// the integral's sign applied, is above zero and below zero.  A point whose
/// integrand is a zero of either sign or NaN counts in neither.  Exact, the
/// same at every rank count.
struct PointSignCounts {
    std::uint64_t above{0};
    std::uint64_t below{0};

    bool operator==(const PointSignCounts&) const = default;
};

/// The value of one measured 0-form.
struct FunctionalFormValue {
    /// The sum of w_q f_q over every integral of the form, correctly rounded.
    Real value{0.0};
    /// The sum of |w_q f_q| over the same terms, correctly rounded.
    Real absolute_mass{0.0};
    /// The number of quadrature points at which the form's integrands are
    /// evaluated, over every integral of the form on every rank (a point of
    /// two integrals counts once for each), exact.
    std::uint64_t point_count{0};
    /// For a form that is one integral (isSingleIntegral): the largest value
    /// of its integrand, its sign applied, over its quadrature points on
    /// every rank; -infinity when there is none, NaN when the integrand is
    /// NaN at any of them, and +0 when the largest value is a zero.  Empty
    /// for a form of more than one integral, whose integrands are not one
    /// function.  The same at every rank count.
    std::optional<Real> maximum{};
    /// For a form that is one integral: its sign census, counted at each
    /// point as the threshold counts of post::ReductionEvaluator::accumulateThreshold
    /// at zero, unweighted; the points in neither count are point_count less
    /// both.  Empty for a form of more than one integral.
    std::optional<PointSignCounts> sign_counts{};
};

/**
 * @brief The compiler options of the evaluator's integrand kernels on @p system
 *
 * The JIT options of the system's first installed formulation
 * (analysis::FormulationRecord::jit_options), so its functionals compile with
 * the policy and the JIT engine of its forms.  No system (an assembler alone),
 * or a system with no formulation, states no JIT policy: the interpreter.
 */
[[nodiscard]] forms::SymbolicOptions functionalIntegrandOptions(const FESystem* system = nullptr);

/**
 * @brief The kernel with which the evaluator integrates @p integrand
 *
 * @p cell_measure: the integrand of a dx or dCutVolume integral (a cell
 * kernel); otherwise of a ds, dI or dL integral of @p marker (a face kernel).
 * Where @p options enable the JIT and the JIT accepts the integrand
 * (forms::jit::canCompile, its named parameters first bound to the kernel
 * slots of @p parameters), the kernel is compiled
 * (forms::jit::JITFunctionalKernelWrapper, with the interpreter as its
 * fallback); otherwise it is the form interpreter's.  The evaluator takes
 * the values of an element's points from evaluateCellPoints and
 * evaluateBoundaryFacePoints.
 */
[[nodiscard]] std::shared_ptr<assembly::FunctionalKernel> functionalIntegrandKernel(
    const forms::FormExpr& integrand,
    bool cell_measure,
    int marker,
    const ParameterRegistry* parameters = nullptr,
    const forms::SymbolicOptions& options = functionalIntegrandOptions());

/**
 * @brief Evaluates @p forms with @p assembler.
 *
 * The assembler carries the mesh, the primary space and DOF map, the field
 * bindings, the solution and the time and parameter state; its own results
 * are not used.  @p cut_context holds the rules of the cut measures and may
 * be null when no form has one.  Throws InvalidArgumentException, on every
 * rank alike, for a form that is not a measured 0-form, for an unsupported
 * measure and for a cut measure whose marker no rank's cut context knows.
 *
 * The cut integrals of one measure, marker and side, over all the forms,
 * take one pass of their rules (FunctionalAssembler::assembleCutVolumeMultiple,
 * assembleGeneratedInterfaceMultiple; on interface rules one pass for the
 * integrands of one trace and one for those of two); every other integral
 * takes a pass of its own.  The values are those of one pass per integral.
 */
[[nodiscard]] std::vector<FunctionalFormValue> evaluateFunctionalForms(
    assembly::FunctionalAssembler& assembler,
    std::span<const forms::FormExpr> forms,
    const assembly::CutIntegrationContext* cut_context,
    const CollectiveCommunicator& comm);

/**
 * @brief Evaluates @p forms on a set-up @p system at @p state.
 *
 * Every volume and global unknown field of the system is bound (the primary
 * field, the first non-global one in DOF-map order with a scalar basis, or the
 * first non-global one when none has, gives the cell quadrature), as for the
 * system's boundary functionals.  The ghost values of the state's backend
 * vectors are refreshed first.  A null @p cut_context means the system's
 * published cut integration context. A dI(marker) term visits the physical
 * facets of a registered fitted InterfaceMesh and any generated rules on the
 * same marker. Explicit plus/minus, average and jump expressions use the two
 * aligned traces at each quadrature point.  The cut and interface rules are
 * integrated with the system's rule bridge (FESystem::lendFunctionalRuleBridge),
 * so its caches persist from one evaluation to the next; the values do not
 * depend on them.
 */
[[nodiscard]] std::vector<FunctionalFormValue> evaluateFunctionalForms(
    const FESystem& system,
    std::span<const forms::FormExpr> forms,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context = nullptr);

/**
 * @brief evaluateFunctionalForms with the quadrature of @p quadrature_field
 *
 * The volume field @p quadrature_field is the primary field: its element's
 * rule integrates the cells of dx, its cell rule (QuadratureFactory::cell_rule)
 * the whole cells of dCutVolume, and the face rule of its order the faces.  The
 * rows of a global test function use the field of the largest quadrature
 * order, whose rule the global space binds on the cells.
 */
[[nodiscard]] std::vector<FunctionalFormValue> evaluateFunctionalFormsWithQuadratureOf(
    const FESystem& system,
    FieldId quadrature_field,
    std::span<const forms::FormExpr> forms,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context = nullptr);

/**
 * @brief The values a system keeps of its evaluations on plain states
 *        (evaluateFunctionalFormsOnState), by form
 *
 * The system holds one (FESystem::functionalFormValueMemo).  It is dropped
 * at a new setup and emptied whenever the system invalidates its
 * assemblers' geometry caches.  Its content is the evaluator's.  It also
 * holds the kernels of the integrands the system's evaluations used, by
 * integral (compiled once where the JIT accepts them): they depend on the
 * integrands and the setup alone, so clear() leaves them.
 */
class FunctionalFormValueMemo {
public:
    FunctionalFormValueMemo();
    ~FunctionalFormValueMemo();
    FunctionalFormValueMemo(FunctionalFormValueMemo&&) noexcept;
    FunctionalFormValueMemo& operator=(FunctionalFormValueMemo&&) noexcept;
    FunctionalFormValueMemo(const FunctionalFormValueMemo&) = delete;
    FunctionalFormValueMemo& operator=(const FunctionalFormValueMemo&) = delete;

    /// Forgets every kept value (the kept integrand kernels stay).
    void clear() noexcept;
    /// The number of states whose values are kept.
    [[nodiscard]] std::size_t keptStates() const noexcept;

    struct Content;
    [[nodiscard]] Content& content() noexcept { return *content_; }

private:
    std::unique_ptr<Content> content_;
};

/**
 * @brief evaluateFunctionalForms on a plain state: the solution @p state at
 *        the clock (@p time, @p dt), nothing else
 *
 * The view holds the solution and the clock only, and the values of such
 * evaluations are kept by the system, by form (FunctionalFormValueMemo).  A
 * form evaluated before on the same solution (bit for bit), at the same
 * clock, on the same content of the published cut integration context
 * (assembly::CutIntegrationContext::contentEpoch) and with the same mesh,
 * layout and configuration revisions of the system
 * (FESystem::operatorRevisionSnapshot, its geometry-transaction state
 * aside: sameOperatorRevisions), within one setup, takes its kept value;
 * the other forms are evaluated together.  A system with bordered global
 * fields, whose state reads the system's current global values, or whose
 * mesh keeps no revisions, keeps nothing.  Every rank decides together which
 * forms it evaluates (one collectiveMaxDoubles), so the values are those of
 * evaluateFunctionalForms, the value of a form being independent of the
 * other forms it is evaluated with.  The system keeps the values of the
 * last eight states, at most 1,024 forms each.  Collective over @p comm.
 *
 * The callables of a form (its coefficient nodes and time functions) must
 * depend on their arguments alone: one that reads data it does not take as
 * an argument, and that data changes, is served the kept value of the
 * form.
 */
[[nodiscard]] std::vector<FunctionalFormValue> evaluateFunctionalFormsOnState(
    const FESystem& system,
    std::span<const forms::FormExpr> forms,
    std::span<const Real> state,
    Real time,
    Real dt,
    const CollectiveCommunicator& comm);

/// evaluateFunctionalForms of every functional declared on @p system
/// (functionalForms(system)), in declaration order.
[[nodiscard]] std::vector<FunctionalFormValue> evaluateDeclaredFunctionalForms(
    const FESystem& system,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context = nullptr);

/**
 * @brief evaluateFunctionalForms at a time level the integrator issued.
 *
 * The clock is the state time of @p level and the length @p step_length of
 * the step it belongs to (the caller states the step: a level issued without
 * an attempt has no step of its own); the state is @p state, and no other
 * member of the view is set.  First every rank agrees on the number of forms:
 * a count that differs across @p comm throws std::runtime_error(@p count_text)
 * on every rank, before any evaluation (requireWordConsensus).  With no form
 * on any rank nothing is evaluated and the result is empty.  Otherwise the
 * values of evaluateFunctionalFormsOnState, in the order of @p forms, with
 * the system's published cut integration context.  Collective over @p comm.
 */
[[nodiscard]] std::vector<FunctionalFormValue> evaluateFunctionalFormsAtLevel(
    const FESystem& system,
    std::span<const forms::FormExpr> forms,
    std::span<const Real> state,
    const OperatorStageMeasurementMetadata& level,
    Real step_length,
    const CollectiveCommunicator& comm,
    std::string_view count_text);

/// The names of per-boundary functionals that evaluateNamedFunctionalSums
/// resolves on the snapshot of an interface (the caller's data).
struct NamedFunctionalSumNames {
    /// The quantities of the per-boundary functionals (FunctionalForms.h) that
    /// a name may select on one boundary of the snapshot.
    std::span<const std::string_view> boundary_quantities{};
    /// (total, quantity): a total is the sum of the quantity's per-boundary
    /// functionals over the boundaries of the snapshot.
    std::span<const std::pair<std::string_view, std::string_view>> totals{};
};

/**
 * @brief The values of named sums of the declared functionals of one interface.
 *
 * Each list of @p sums names functionals whose sum is evaluated as one form on
 * @p state, with the clock (@p time, @p dt) and the exact reduction of
 * evaluateFunctionalForms.  A name resolves, in this order, to
 *   - the functional declared as @p prefix followed by the name (functionalForm);
 *   - with @p active_side, the per-boundary functional of that name, one of
 *     @p names.boundary_quantities on a boundary of the snapshot bound to
 *     @p interface_marker in the system's cut integration context
 *     (declaredBoundaryFunctionalForms over snapshotBoundaryMarkers);
 *   - with @p active_side, a total of @p names.totals on that snapshot: the sum
 *     of its quantity's per-boundary functionals in boundary order, or the zero
 *     form 0 dI(@p interface_marker) when there is none.
 * When @p sums or one of its lists is empty, or a name is unresolved on some
 * rank (collectiveAnyTrue), every rank returns nothing and nothing is
 * evaluated.  The sums are evaluated on the plain state
 * (evaluateFunctionalFormsOnState).  Collective over the system's active
 * communicator (activeCollectiveCommunicator).
 */
[[nodiscard]] std::optional<std::vector<Real>> evaluateNamedFunctionalSums(
    const FESystem& system,
    std::string_view prefix,
    int interface_marker,
    std::optional<geometry::CutIntegrationSide> active_side,
    const NamedFunctionalSumNames& names,
    std::span<const std::vector<std::string_view>> sums,
    std::span<const Real> state,
    Real time,
    Real dt);

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_FUNCTIONAL_FORM_EVALUATOR_H
