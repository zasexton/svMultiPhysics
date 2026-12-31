/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/FunctionalFormEvaluator.h"

#include "Systems/BorderedGlobalViews.h"

#include "Assembly/CutIntegrationContext.h"
#include "Assembly/FunctionalAssembler.h"
#include "Assembly/GlobalSystemView.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Core/AlignedAllocator.h"
#include "Core/Alignment.h"
#include "Core/FEException.h"
#include "Core/WordDigest.h"
#include "Forms/BoundaryFunctional.h"
#include "Forms/JIT/ExternalCalls.h"
#include "Forms/JIT/JITValidation.h"
#include "Forms/ParameterBinding.h"
#include "Forms/Vocabulary.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "PostProcessing/Reduction.h"
#include "Spaces/FunctionSpace.h"
#include "Systems/ExactAccumulator.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalForms.h"
#include "Systems/GeometryTransaction.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "Systems/SystemsExceptions.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace svmp {
class InterfaceMesh;
namespace FE {
namespace systems {

namespace {

constexpr const char* kWhere = "FE::systems::evaluateFunctionalForms: ";

enum class Measure : std::uint8_t {
    Cell,
    Boundary,
    CutVolume,
    Interface
};

/// One integral of a form, with the sign it has in the form.
struct IntegralTerm {
    std::size_t form{0};
    /// The integral in the caller's form.
    forms::FormExpr integral{};
    bool negated{false};
    Measure measure{Measure::Cell};
    int marker{-1};
    geometry::CutIntegrationSide side{geometry::CutIntegrationSide::Negative};
    forms::FormExpr integrand{};
    const InterfaceMesh* fitted_interface{nullptr};
    bool generated_interface{false};
};

[[nodiscard]] bool isIntegral(forms::FormExprType type) noexcept
{
    switch (type) {
    case forms::FormExprType::CellIntegral:
    case forms::FormExprType::BoundaryIntegral:
    case forms::FormExprType::InteriorFaceIntegral:
    case forms::FormExprType::InterfaceIntegral:
    case forms::FormExprType::CutVolumeIntegral:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool containsIntegral(const forms::FormExprNode& node)
{
    if (isIntegral(node.type())) {
        return true;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsIntegral(*child)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::string formLabel(std::size_t form)
{
    return "form " + std::to_string(form) + ": ";
}

void appendIntegralTerms(const std::shared_ptr<forms::FormExprNode>& node,
                         std::size_t form,
                         bool negated,
                         std::vector<IntegralTerm>& terms)
{
    FE_THROW_IF(!node, InvalidArgumentException,
                std::string(kWhere) + formLabel(form) + "the form is not a sum of integrals");
    const auto children = node->childrenShared();
    switch (node->type()) {
    case forms::FormExprType::Add:
    case forms::FormExprType::Subtract:
        FE_THROW_IF(children.size() != 2u, InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) + "malformed sum");
        appendIntegralTerms(children[0], form, negated, terms);
        appendIntegralTerms(children[1],
                            form,
                            node->type() == forms::FormExprType::Subtract ? !negated : negated,
                            terms);
        return;
    case forms::FormExprType::Negate:
        FE_THROW_IF(children.size() != 1u, InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) + "malformed negation");
        appendIntegralTerms(children[0], form, !negated, terms);
        return;
    default:
        break;
    }
    FE_THROW_IF(!isIntegral(node->type()), InvalidArgumentException,
                std::string(kWhere) + formLabel(form) +
                    "the form is not a sum of integrals (state it with a measure: dx, ds, dI, dL, "
                    "dCutVolume)");
    FE_THROW_IF(children.size() != 1u || !children[0], InvalidArgumentException,
                std::string(kWhere) + formLabel(form) + "an integral has no integrand");
    FE_THROW_IF(containsIntegral(*children[0]), InvalidArgumentException,
                std::string(kWhere) + formLabel(form) + "an integrand contains an integral");

    IntegralTerm term;
    term.form = form;
    term.integral = forms::FormExpr(node);
    term.negated = negated;
    term.integrand = forms::FormExpr(children[0]);
    switch (node->type()) {
    case forms::FormExprType::CellIntegral:
        term.measure = Measure::Cell;
        break;
    case forms::FormExprType::BoundaryIntegral:
        term.measure = Measure::Boundary;
        term.marker = node->boundaryMarker().value_or(-1);
        break;
    case forms::FormExprType::InterfaceIntegral:
        term.measure = Measure::Interface;
        term.marker = node->interfaceMarker().value_or(-1);
        FE_THROW_IF(term.marker < 0, InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) +
                        "dI, dL and a generated ds need the marker of their rules");
        break;
    case forms::FormExprType::CutVolumeIntegral: {
        term.measure = Measure::CutVolume;
        term.marker = node->interfaceMarker().value_or(-1);
        FE_THROW_IF(term.marker < 0, InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) +
                        "dCutVolume needs the marker of its rules");
        const auto side = node->cutVolumeSide();
        FE_THROW_IF(!side.has_value(), InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) + "dCutVolume has no side");
        term.side = *side == forms::CutVolumeSide::Negative
                        ? geometry::CutIntegrationSide::Negative
                        : geometry::CutIntegrationSide::Positive;
        break;
    }
    default:
        FE_THROW(InvalidArgumentException,
                 std::string(kWhere) + formLabel(form) +
                     "dS (interior facets) is not evaluated; use dx, ds, dI, dL or dCutVolume");
    }
    terms.push_back(std::move(term));
}

[[nodiscard]] std::vector<IntegralTerm> integralTerms(std::span<const forms::FormExpr> forms)
{
    std::vector<IntegralTerm> terms;
    for (std::size_t form = 0; form < forms.size(); ++form) {
        const auto& expr = forms[form];
        FE_THROW_IF(!expr.isValid(), InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) + "the form is empty");
        FE_THROW_IF(expr.hasTest() || expr.hasTrial(), InvalidArgumentException,
                    std::string(kWhere) + formLabel(form) +
                        "the form contains a test or trial function (a functional is a 0-form)");
        appendIntegralTerms(expr.nodeShared(), form, /*negated=*/false, terms);
    }
    return terms;
}

[[nodiscard]] bool isCutMeasure(Measure measure) noexcept
{
    return measure == Measure::CutVolume || measure == Measure::Interface;
}

/// Whether this rank's cut context has rules or a publication for the marker.
[[nodiscard]] bool knowsMarker(const assembly::CutIntegrationContext& context,
                               const IntegralTerm& term)
{
    if (context.hasLevelSetGeometrySnapshotForMarker(term.marker) ||
        context.hasGeneratedLevelSetInterfaceMarker(term.marker)) {
        return true;
    }
    if (term.measure == Measure::CutVolume) {
        if (context.hasGeneratedVolumeMarker(term.marker)) {
            return true;
        }
        return std::any_of(context.volumeRules().begin(),
                           context.volumeRules().end(),
                           [&](const geometry::CutQuadratureRule& rule) {
                               return rule.kind == geometry::CutQuadratureKind::Volume &&
                                      rule.provenance.marker == term.marker;
                           });
    }
    if (context.hasGeneratedInterfaceMarker(term.marker) ||
        context.hasGeneratedActiveBoundaryMarker(term.marker) ||
        context.findGeneratedInterfaceBoundaryPublicationProvenance(term.marker) != nullptr) {
        return true;
    }
    return std::any_of(context.interfaceRules().begin(),
                       context.interfaceRules().end(),
                       [&](const geometry::CutQuadratureRule& rule) {
                           return rule.provenance.marker == term.marker;
                       });
}

/// The local totals of the terms of one form.
struct FormTotals {
    ExactAccumulator value;
    ExactAccumulator absolute_mass;
    std::uint64_t points{0};
    /// The points whose integrand value is NaN.
    std::uint64_t nan_points{0};
    /// The largest signed integrand value that is not NaN.
    Real maximum{-std::numeric_limits<Real>::infinity()};
    /// The points whose signed integrand value is above zero and below zero.
    PointSignCounts sign_counts{};
};

/// A buffer for the integrand values of one element's quadrature points.
[[nodiscard]] std::span<Real> pointValues(LocalIndex count)
{
    thread_local std::vector<Real> values;
    values.resize(static_cast<std::size_t>(count));
    return values;
}

/**
 * The integrand of one term, adding each weighted quadrature value w_q f_q
 * (with the term's sign) and |w_q f_q| to exact accumulators, counting the
 * points, taking the largest signed value of f_q and counting the points at
 * which that value is above zero and below zero.  The values f_q of an
 * element's points are taken in one call of the integrand's kernel
 * (evaluateCellPoints, evaluateBoundaryFacePoints: compiled where the kernel
 * is), on two-sided interface faces point by point.  The totals it returns
 * to the assembler are zero.
 */
class ExactTermKernel final : public assembly::FunctionalKernel {
public:
    ExactTermKernel(std::shared_ptr<assembly::FunctionalKernel> integrand,
                    bool negated,
                    int workers)
        : integrand_(std::move(integrand))
        , negated_(negated)
        , partials_(std::max(1, workers))
    {
    }

    void mergeInto(FormTotals& totals) const
    {
        for (const auto& part : partials_) {
            totals.value += part.value;
            totals.absolute_mass += part.absolute_mass;
            totals.points += part.points;
            totals.nan_points += part.nan_points;
            if (part.maximum > totals.maximum) {
                totals.maximum = part.maximum;
            }
            totals.sign_counts.above += part.above_zero.matching_count;
            totals.sign_counts.below += part.below_zero.matching_count;
        }
    }

    [[nodiscard]] assembly::RequiredData getRequiredData() const noexcept override
    {
        return integrand_->getRequiredData();
    }

    [[nodiscard]] std::vector<assembly::FieldRequirement> fieldRequirements() const override
    {
        return integrand_->fieldRequirements();
    }

    [[nodiscard]] bool hasCell() const noexcept override { return integrand_->hasCell(); }
    [[nodiscard]] bool hasBoundaryFace() const noexcept override
    {
        return integrand_->hasBoundaryFace();
    }

    [[nodiscard]] bool requiresTwoSidedInterfaceFace() const noexcept override
    {
        return integrand_->requiresTwoSidedInterfaceFace();
    }

    [[nodiscard]] Real evaluateInterfaceFaceTotal(const assembly::AssemblyContext& minus,
                                                 const assembly::AssemblyContext& plus, int marker) override
    {
        auto& sums = workerSums();
        for (LocalIndex q = 0; q < minus.numQuadraturePoints(); ++q) {
            const Real f = integrand_->evaluateInterfaceFace(minus, plus, q, marker);
            add(sums, f, f * minus.integrationWeight(q));
        }
        return Real{0.0};
    }

    [[nodiscard]] Real evaluateCell(const assembly::AssemblyContext& ctx, LocalIndex q) override
    {
        return integrand_->evaluateCell(ctx, q);
    }

    [[nodiscard]] Real evaluateCellTotal(const assembly::AssemblyContext& ctx) override
    {
        auto& sums = workerSums();
        const auto values = pointValues(ctx.numQuadraturePoints());
        integrand_->evaluateCellPoints(ctx, values);
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const Real f = values[static_cast<std::size_t>(q)];
            add(sums, f, f * ctx.integrationWeight(q));
        }
        return Real{0.0};
    }

    [[nodiscard]] Real evaluateBoundaryFace(const assembly::AssemblyContext& ctx,
                                            LocalIndex q,
                                            int boundary_marker) override
    {
        return integrand_->evaluateBoundaryFace(ctx, q, boundary_marker);
    }

    [[nodiscard]] Real evaluateBoundaryFaceTotal(const assembly::AssemblyContext& ctx,
                                                 int boundary_marker) override
    {
        auto& sums = workerSums();
        const auto values = pointValues(ctx.numQuadraturePoints());
        integrand_->evaluateBoundaryFacePoints(ctx, boundary_marker, values);
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const Real f = values[static_cast<std::size_t>(q)];
            add(sums, f, f * ctx.integrationWeight(q));
        }
        return Real{0.0};
    }

    [[nodiscard]] std::string name() const override { return "FunctionalFormTerm"; }

private:
    struct Sums {
        ExactAccumulator value;
        ExactAccumulator absolute_mass;
        std::uint64_t points{0};
        std::uint64_t nan_points{0};
        Real maximum{-std::numeric_limits<Real>::infinity()};
        post::ThresholdReductionResult above_zero{};
        post::ThresholdReductionResult below_zero{};
    };

    Sums& workerSums() noexcept
    {
#ifdef _OPENMP
        // Serial measures can run inside the caller's own parallel region.
        if (omp_get_level() > caller_level_) {
            return partials_[static_cast<std::size_t>(omp_get_thread_num())];
        }
#endif
        return partials_.front();
    }

    /// One point: its integrand value @p f and its weighted term w_q f_q.
    void add(Sums& sums, Real f, Real term) const noexcept
    {
        sums.value.add(negated_ ? -term : term);
        sums.absolute_mass.add(std::abs(term));
        ++sums.points;
        if (std::isnan(f)) {
            ++sums.nan_points;
        }
        // A NaN compares false and is not taken.
        const Real signed_f = negated_ ? -f : f;
        if (signed_f > sums.maximum) {
            sums.maximum = signed_f;
        }
        // The sign census: one unweighted sample of each threshold count at
        // zero, which neither a zero nor a NaN passes.
        const post::ReductionSample sample{.value = signed_f};
        post::ReductionEvaluator::accumulateThreshold(above_zero_, sample, sums.above_zero);
        post::ReductionEvaluator::accumulateThreshold(below_zero_, sample, sums.below_zero);
    }

    std::shared_ptr<assembly::FunctionalKernel> integrand_;
    bool negated_{false};
    const post::ThresholdReductionDefinition above_zero_{
        .sense = post::ThresholdSense::Above, .threshold = Real{0.0}, .weighted = false};
    const post::ThresholdReductionDefinition below_zero_{
        .sense = post::ThresholdSense::Below, .threshold = Real{0.0}, .weighted = false};
    std::vector<Sums> partials_;
#ifdef _OPENMP
    int caller_level_{omp_get_level()};
#endif
};

/// The integrand kernels a system keeps, by integral node (with the node, so
/// no other node takes its address), and the most it keeps: a full table is
/// emptied before the next kernel is kept.
using KeptIntegrands =
    std::unordered_map<const forms::FormExprNode*,
                       std::pair<forms::FormExpr, std::shared_ptr<assembly::FunctionalKernel>>>;
constexpr std::size_t kKeptIntegrands = 4096u;

/// The integrand kernels @p system keeps (its FunctionalFormValueMemo's).
[[nodiscard]] KeptIntegrands& keptIntegrands(const FESystem& system);

/// Where the evaluation of terms takes the kernels of their integrands from.
struct IntegrandSource {
    /// Rewrites an integrand before its kernel is made, or none.
    std::function<forms::FormExpr(const forms::FormExpr&)> rewrite{};
    const ParameterRegistry* parameters{nullptr};
    forms::SymbolicOptions options{functionalIntegrandOptions()};
    /// The system's kept kernels, or null to make every kernel anew.
    KeptIntegrands* kept{nullptr};

    [[nodiscard]] std::shared_ptr<assembly::FunctionalKernel> make(const IntegralTerm& term) const
    {
        return functionalIntegrandKernel(rewrite ? rewrite(term.integrand) : term.integrand,
                                         term.measure == Measure::Cell || term.measure == Measure::CutVolume,
                                         term.marker,
                                         parameters,
                                         options);
    }

    [[nodiscard]] std::shared_ptr<assembly::FunctionalKernel> kernel(const IntegralTerm& term) const
    {
        if (kept == nullptr) {
            return make(term);
        }
        if (const auto found = kept->find(term.integral.node()); found != kept->end()) {
            return found->second.second;
        }
        auto made = make(term);
        if (kept->size() >= kKeptIntegrands) {
            kept->clear();
        }
        kept->emplace(term.integral.node(), std::make_pair(term.integral, made));
        return made;
    }
};

/// Whether a term's cut rules are integrated in a pass of cut rules: a cut
/// measure whose rules are generated, that is its volume rules, or the
/// generated rules of a dI, dL or generated ds term.
[[nodiscard]] bool hasCutPass(const IntegralTerm& term) noexcept
{
    return isCutMeasure(term.measure) && (term.measure == Measure::CutVolume || term.generated_interface);
}

/**
 * Integrates every term on this rank, each into the exact partials of its own
 * kernel (one per term, compiled in term order).  dx and ds terms, and the
 * fitted part of a dI term, take one pass per term.  The cut terms of one
 * measure, marker and side whose kernels all read one trace or all read
 * both take one pass of their rules together
 * (FunctionalAssembler::assembleCutVolumeMultiple,
 * assembleGeneratedInterfaceMultiple), run when the first of them is
 * reached.  Exact sums do not depend on the order of their terms, so every
 * partial is the one of a pass per term.
 */
void evaluateTermsLocally(assembly::FunctionalAssembler& assembler,
                          std::span<const IntegralTerm> terms,
                          const assembly::CutIntegrationContext* cut_context,
                          const IntegrandSource& source,
                          std::vector<std::unique_ptr<ExactTermKernel>>& kernels)
{
    const int workers = assembler.getOptions().num_threads;
    const auto kernel = [&](std::size_t t) -> ExactTermKernel& {
        if (!kernels[t]) {
            kernels[t] = std::make_unique<ExactTermKernel>(source.kernel(terms[t]), terms[t].negated, workers);
        }
        return *kernels[t];
    };
    const auto check = [&](const IntegralTerm& term) {
        const auto& result = assembler.getLastResult();
        FE_THROW_IF(!result.success, InvalidStateException,
                    std::string(kWhere) + formLabel(term.form) + result.error_message);
    };
    constexpr auto local = assembly::FunctionalReduction::LocalRaw;
    std::vector<bool> cut_pass_done(terms.size(), false);
    for (std::size_t t = 0; t < terms.size(); ++t) {
        const auto& term = terms[t];
        auto& own = kernel(t);
        switch (term.measure) {
        case Measure::Cell:
            (void)assembler.assembleScalar(own, local);
            check(term);
            break;
        case Measure::Boundary:
            (void)assembler.assembleBoundaryScalar(own, term.marker, local);
            check(term);
            break;
        case Measure::CutVolume:
        case Measure::Interface:
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
            if (term.fitted_interface) {
                (void)assembler.assembleFittedInterfaceScalar(own, *term.fitted_interface, term.marker, local);
                check(term);
            }
#endif
            if (hasCutPass(term) && !cut_pass_done[t]) {
                const bool both = own.requiresTwoSidedInterfaceFace();
                std::vector<assembly::FunctionalKernel*> pass;
                for (std::size_t u = t; u < terms.size(); ++u) {
                    const auto& other = terms[u];
                    if (cut_pass_done[u] || !hasCutPass(other) || other.measure != term.measure ||
                        other.marker != term.marker ||
                        (term.measure == Measure::CutVolume && other.side != term.side) ||
                        (term.measure == Measure::Interface && kernel(u).requiresTwoSidedInterfaceFace() != both)) {
                        continue;
                    }
                    pass.push_back(&kernel(u));
                    cut_pass_done[u] = true;
                }
                if (term.measure == Measure::CutVolume) {
                    (void)assembler.assembleCutVolumeMultiple(pass, *cut_context, term.marker, term.side, local);
                } else {
                    (void)assembler.assembleGeneratedInterfaceMultiple(pass, *cut_context, term.marker, local);
                }
                check(term);
            }
            break;
        }
    }
}

/// What the evaluation of a system's forms adds to that of an assembler's.
struct SystemEvaluation {
    const FESystem* system{nullptr};
    IntegrandSource source{};
};

std::vector<FunctionalFormValue> evaluateMeasures(
    const SystemEvaluation& on,
    assembly::FunctionalAssembler& assembler,
    std::span<const forms::FormExpr> forms,
    const assembly::CutIntegrationContext* cut_context,
    const CollectiveCommunicator& comm)
{
    [[maybe_unused]] const FESystem* system = on.system;
    // The forms are the same on every rank, so these checks throw on every
    // rank alike, before any collective.
    auto terms = integralTerms(forms);
    for (auto& term : terms) {
        if (!isCutMeasure(term.measure)) continue;
        bool has_fitted = false;
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
        if (system && term.measure == Measure::Interface) {
            if (system->hasInterfaceMesh(term.marker)) term.fitted_interface = &system->interfaceMesh(term.marker);
            has_fitted = collectiveAnyTrue(term.fitted_interface != nullptr, comm);
        }
#endif
        const bool has_rules = collectiveAnyTrue(cut_context && knowsMarker(*cut_context, term), comm);
        if (has_fitted && !has_rules) continue;
        FE_THROW_IF(collectiveAnyTrue(cut_context == nullptr, comm), InvalidArgumentException,
                    std::string(kWhere) + "a cut measure (dCutVolume, dI, dL or a generated ds) needs a cut integration "
                                          "context on every rank");
        FE_THROW_IF(!has_rules, InvalidArgumentException,
                    std::string(kWhere) + formLabel(term.form) + "marker " + std::to_string(term.marker) +
                    (term.measure == Measure::CutVolume ? " has no cut-volume rules in the cut integration context"
                        : " is not an interface, contact-line or active-boundary marker of the cut integration context"));
        term.generated_interface = term.measure == Measure::Interface;
    }

    const std::size_t count = forms.size();
    std::vector<FormTotals> totals(count);
    std::exception_ptr local_failure;
    try {
        std::vector<std::unique_ptr<ExactTermKernel>> kernels(terms.size());
        evaluateTermsLocally(assembler, terms, cut_context, on.source, kernels);
        for (std::size_t t = 0; t < terms.size(); ++t) {
            kernels[t]->mergeInto(totals[terms[t].form]);
        }
    } catch (...) {
        local_failure = std::current_exception();
    }
    requireCollectivePhase(local_failure,
                           comm,
                           "failed the local evaluation of collective phase",
                           "functional_form_evaluation");

    // values[form], absolute masses[form], point counts[form], NaN point
    // counts[form] and the sign census's two counts[form], for one reduction.
    // A count is an exact integer as a double below 2^53, so its exact sum is
    // the count.
    std::vector<ExactAccumulator> sums(6u * count);
    for (std::size_t form = 0; form < count; ++form) {
        sums[form] = totals[form].value;
        sums[count + form] = totals[form].absolute_mass;
        sums[2u * count + form].add(static_cast<double>(totals[form].points));
        sums[3u * count + form].add(static_cast<double>(totals[form].nan_points));
        sums[4u * count + form].add(static_cast<double>(totals[form].sign_counts.above));
        sums[5u * count + form].add(static_cast<double>(totals[form].sign_counts.below));
    }
    const auto reduced = collectiveExactSums(sums, comm);

    // The largest values of the forms of one integral, for one reduction (the
    // same forms on every rank, so every rank calls it or none does).
    std::vector<std::size_t> single;
    std::vector<double> maxima;
    for (std::size_t form = 0; form < count; ++form) {
        if (isSingleIntegral(forms[form])) {
            single.push_back(form);
            maxima.push_back(static_cast<double>(totals[form].maximum));
        }
    }
    if (!single.empty()) {
        collectiveMaxDoubles(maxima, comm);
    }

    std::vector<FunctionalFormValue> values(count);
    for (std::size_t form = 0; form < count; ++form) {
        values[form].value = static_cast<Real>(reduced[form]);
        values[form].absolute_mass = static_cast<Real>(reduced[count + form]);
        values[form].point_count = static_cast<std::uint64_t>(reduced[2u * count + form]);
    }
    for (std::size_t k = 0; k < single.size(); ++k) {
        const std::size_t form = single[k];
        const Real largest = static_cast<Real>(maxima[k]);
        // max(-0, +0) depends on the order, so a zero is +0.
        values[form].maximum = reduced[3u * count + form] != 0.0
                                   ? std::numeric_limits<Real>::quiet_NaN()
                                   : (largest == Real{0.0} ? Real{0.0} : largest);
        values[form].sign_counts = PointSignCounts{.above = static_cast<std::uint64_t>(reduced[4u * count + form]),
                                                   .below = static_cast<std::uint64_t>(reduced[5u * count + form])};
    }
    return values;
}

std::vector<FunctionalFormValue> evaluateOnSystem(
    const FESystem& system,
    std::optional<FieldId> quadrature_field,
    std::span<const forms::FormExpr> forms,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context)
{
    FE_THROW_IF(!system.isSetup(), InvalidStateException,
                std::string(kWhere) + "the system is not set up");

    // Owner-to-ghost copies of the state's backend vectors (as for the
    // system's boundary functionals).
    std::exception_ptr ghost_failure;
    try {
        for (const auto* vector : {state.u_vector, state.u_prev_vector, state.u_prev2_vector}) {
            if (vector != nullptr) {
                const_cast<backends::GenericVector*>(vector)->updateGhosts();
            }
        }
    } catch (...) {
        ghost_failure = std::current_exception();
    }
    requireCollectivePhasePreparation(ghost_failure, comm, "functional_form_ghost_refresh");

    auto fields = system.unknownFieldIdsInDofMapOrder();
    FE_THROW_IF(fields.empty(), InvalidStateException,
                std::string(kWhere) + "the system has no unknown fields");
    if (system.hasBorderedGlobalFields()) {
        // Bordered global fields are not in the DOF map; they follow it.
        for (FieldId field = 0; static_cast<std::size_t>(field) < system.registeredFieldCount(); ++field) {
            const auto& record = system.fieldRecord(field);
            if (record.scope == FieldScope::Global && record.source_kind == FieldSourceKind::Unknown) {
                fields.push_back(field);
            }
        }
    }
    // A global field has no cell quadrature of its own, and a vector basis
    // (H(div), H(curl)) no scalar tables: the first other field gives the
    // quadrature (the first volume field when every one has a vector basis).
    FieldId primary_field = fields.front();
    bool primary_found = false;
    for (const auto field : fields) {
        const auto& record = system.fieldRecord(field);
        if (record.scope != FieldScope::Global && record.space &&
            !record.space->element().basis().is_vector_valued()) {
            primary_field = field;
            primary_found = true;
            break;
        }
    }
    for (const auto field : fields) {
        if (primary_found) {
            break;
        }
        if (system.fieldRecord(field).scope != FieldScope::Global) {
            primary_field = field;
            break;
        }
    }
    if (quadrature_field.has_value()) {
        FE_THROW_IF(std::find(fields.begin(), fields.end(), *quadrature_field) == fields.end() ||
                        system.fieldRecord(*quadrature_field).scope != FieldScope::VolumeCell,
                    InvalidArgumentException,
                    std::string(kWhere) + "the quadrature field must be a volume unknown of the system");
        primary_field = *quadrature_field;
    }
    const auto& primary = system.fieldRecord(primary_field);
    FE_CHECK_NOT_NULL(primary.space.get(), "FE::systems::evaluateFunctionalForms: primary field space");

    // The system's rule bridge keeps its caches from one evaluation to the
    // next (it outlives the assembler that integrates with it).
    const auto rule_bridge = system.lendFunctionalRuleBridge();
    assembly::FunctionalAssembler assembler;
    assembler.setRuleBridge(rule_bridge.get());
    assembler.setMesh(system.meshAccess());
    assembler.setDofMap(system.dofHandler().getDofMap());
    assembler.setPrimaryFieldDofOffset(0);
    assembler.setSpace(*primary.space);
    assembler.setPrimaryField(primary_field);
    assembler.setDofPerNode(0); // block DOF layout
    for (const auto field : fields) {
        const auto& record = system.fieldRecord(field);
        if ((record.scope != FieldScope::VolumeCell && record.scope != FieldScope::Global) ||
            !record.space) {
            continue;
        }
        const auto& dof_handler = system.fieldDofHandler(field);
        assembly::FieldSolutionBinding binding;
        binding.field = field;
        binding.space = record.space.get();
        binding.dof_map = &dof_handler.getDofMap();
        binding.dof_offset = system.fieldDofOffset(field);
        // A bordered global field is not in the cells' DOFs of the system's
        // map: its own map names its DOFs, read past the field DOFs.
        binding.field_global_size =
            system.hasBorderedGlobalFields() && record.scope == FieldScope::Global ? 0 : dof_handler.getNumDofs();
        binding.field_type = record.space->field_type();
        binding.value_dimension = record.components;
        binding.n_components = record.components;
        assembler.registerFieldBinding(binding);
    }

    assembler.setTimeIntegrationContext(state.time_integration);
    assembler.setTime(static_cast<Real>(state.time));
    assembler.setTimeStep(static_cast<Real>(state.dt));

    const auto& parameters = system.parameterRegistry();
    const bool have_parameter_contracts = !parameters.specs().empty();
    std::function<std::optional<Real>(std::string_view)> get_real_parameter{};
    std::function<std::optional<params::Value>(std::string_view)> get_parameter{};
    if (have_parameter_contracts) {
        get_real_parameter = parameters.makeRealGetter(state);
        get_parameter = parameters.makeParamGetter(state);
    }
    assembler.setRealParameterGetter(have_parameter_contracts
                                         ? &get_real_parameter
                                         : (state.getRealParam ? &state.getRealParam : nullptr));
    assembler.setParameterGetter(have_parameter_contracts
                                     ? &get_parameter
                                     : (state.getParam ? &state.getParam : nullptr));
    forms::jit::external::ExternalCallTableV1 external_calls;
    external_calls.context = state.user_data;
    assembler.setUserData(&external_calls);
    std::vector<Real, AlignedAllocator<Real, kFEPreferredAlignmentBytes>> constants;
    if (have_parameter_contracts && parameters.slotCount() > 0u) {
        const auto slots = parameters.evaluateKernelSlots(state);
        constants.assign(slots.begin(), slots.end());
    }
    assembler.setSystemJITConstants(constants, parameters.slotCount());
    assembler.setCoupledValues({}, {});

    assembler.setSolution(state.u);
    // Bordered global DOFs are read from the system.
    std::unique_ptr<assembly::GlobalSystemView> solution_view =
        makeStateReadView(system, state.u_vector, state.u, /*ghosted=*/true, state.bordered_global_values);
    if (solution_view != nullptr) {
        assembler.setSolutionView(solution_view.get());
    }
    // History spans of backend storage are not indexed by global DOF; with
    // backend vectors the previous states are read through their views.
    const bool previous_through_views =
        state.u_prev_vector != nullptr || state.u_prev2_vector != nullptr;
    if (!state.u_history.empty() && !previous_through_views) {
        for (std::size_t k = 0; k < state.u_history.size(); ++k) {
            assembler.setPreviousSolutionK(static_cast<int>(k + 1u), state.u_history[k]);
        }
    } else {
        assembler.setPreviousSolution(state.u_prev);
        assembler.setPreviousSolution2(state.u_prev2);
    }
    std::unique_ptr<assembly::GlobalSystemView> previous_view;
    std::unique_ptr<assembly::GlobalSystemView> previous2_view;
    if (system.hasBorderedGlobalFields()) {
        // The bordered global DOFs of the previous states come from the
        // system's history slots.
        const bool have_first = state.u_prev_vector != nullptr || !state.u_prev.empty() ||
                                !state.u_history.empty();
        const bool have_second = state.u_prev2_vector != nullptr || !state.u_prev2.empty() ||
                                 state.u_history.size() >= 2u;
        if (have_first) {
            previous_view = makeHistoryReadView(
                system, state.u_prev_vector,
                state.u_history.empty() ? state.u_prev : state.u_history[0], 1, /*ghosted=*/true);
            assembler.setPreviousSolutionView(previous_view.get());
        }
        if (have_second && system.borderedGlobalHistoryDepth() >= 2) {
            previous2_view = makeHistoryReadView(
                system, state.u_prev2_vector,
                state.u_history.size() >= 2u ? state.u_history[1] : state.u_prev2, 2, /*ghosted=*/true);
            assembler.setPreviousSolution2View(previous2_view.get());
        }
    } else {
        if (state.u_prev_vector != nullptr) {
            previous_view = const_cast<backends::GenericVector*>(state.u_prev_vector)->createGhostedReadView();
            assembler.setPreviousSolutionView(previous_view.get());
        }
        if (state.u_prev2_vector != nullptr) {
            previous2_view = const_cast<backends::GenericVector*>(state.u_prev2_vector)->createGhostedReadView();
            assembler.setPreviousSolution2View(previous2_view.get());
        }
    }

    SystemEvaluation on;
    on.system = &system;
    // A prebound named expression may have originated in a different system.
    // This snapshot evaluator has an explicit name getter for the receiving one.
    on.source.rewrite = [](const forms::FormExpr& integrand) {
        return integrand.transformNodes([](const forms::FormExprNode& node) -> std::optional<forms::FormExpr> {
            if (node.type() == forms::FormExprType::ParameterRef) {
                if (const auto name = node.symbolName()) {
                    return forms::FormExpr::parameter(std::string(*name));
                }
            }
            return std::nullopt;
        });
    };
    // The integrand kernels, compiled with the options of the system's forms
    // and kept by the system until its next setup.
    on.source.parameters = have_parameter_contracts ? &parameters : nullptr;
    on.source.options = functionalIntegrandOptions(&system);
    on.source.kept = &keptIntegrands(system);
    return evaluateMeasures(on, assembler, forms,
                            cut_context != nullptr ? cut_context : system.cutIntegrationContext(), comm);
}

/// The number of plain states whose values a system keeps.
constexpr std::size_t kKeptStates = 8u;

/// The number of forms whose values a system keeps for one plain state.
constexpr std::size_t kKeptFormsPerState = 1024u;

} // namespace

struct FunctionalFormValueMemo::Content {
    /// The values of the forms evaluated on one plain state, and what the
    /// values depend on besides the forms.
    struct KeptState {
        std::vector<Real> state{};
        Real time{0.0};
        Real dt{0.0};
        const assembly::CutIntegrationContext* context{nullptr};
        std::uint64_t context_epoch{0};
        OperatorRevisionSnapshot revisions{};
        /// Each form with its value; the form is kept, so its node outlives
        /// the entry and no other form can take its address.
        std::vector<std::pair<forms::FormExpr, FunctionalFormValue>> values{};
        std::uint64_t last_use{0};
    };
    std::vector<KeptState> states{};
    std::uint64_t clock{0};
    /// The kernels of the evaluated integrands (IntegrandSource); they depend
    /// on the integrands and the setup alone, so clear() leaves them.
    KeptIntegrands integrands{};
};

namespace {

KeptIntegrands& keptIntegrands(const FESystem& system)
{
    return system.functionalFormValueMemo().content().integrands;
}

} // namespace

FunctionalFormValueMemo::FunctionalFormValueMemo() : content_(std::make_unique<Content>()) {}
FunctionalFormValueMemo::~FunctionalFormValueMemo() = default;
FunctionalFormValueMemo::FunctionalFormValueMemo(FunctionalFormValueMemo&&) noexcept = default;
FunctionalFormValueMemo& FunctionalFormValueMemo::operator=(FunctionalFormValueMemo&&) noexcept = default;

void FunctionalFormValueMemo::clear() noexcept
{
    if (content_) {
        content_->states.clear();
    }
}

std::size_t FunctionalFormValueMemo::keptStates() const noexcept
{
    return content_ ? content_->states.size() : 0u;
}

std::vector<FunctionalFormValue> evaluateFunctionalFormsOnState(
    const FESystem& system,
    std::span<const forms::FormExpr> forms,
    std::span<const Real> state,
    Real time,
    Real dt,
    const CollectiveCommunicator& comm)
{
    SystemStateView view;
    view.u = state;
    view.time = time;
    view.dt = dt;
    auto& kept = system.functionalFormValueMemo().content();
    const auto* context = system.cutIntegrationContext();
    const auto revisions = system.operatorRevisionSnapshot();
    const std::uint64_t context_epoch = context != nullptr ? context->contentEpoch() : 0u;
    // Values that read the system's current global values, or a mesh whose
    // motion leaves no revision, are not kept.
    const bool keeps = !system.hasBorderedGlobalFields() && revisions.valid && revisions.mesh.valid;
    using KeptState = FunctionalFormValueMemo::Content::KeptState;
    KeptState* entry = nullptr;
    if (keeps) {
        for (auto& candidate : kept.states) {
            if (candidate.context == context && candidate.context_epoch == context_epoch &&
                canonicalRealWord(candidate.time) == canonicalRealWord(time) &&
                canonicalRealWord(candidate.dt) == canonicalRealWord(dt) &&
                candidate.state.size() == state.size() &&
                (state.empty() || std::memcmp(candidate.state.data(), state.data(), state.size_bytes()) == 0) &&
                sameOperatorRevisions(candidate.revisions, revisions)) {
                entry = &candidate;
                break;
            }
        }
    }
    const auto find = [&](const forms::FormExpr& form) -> const FunctionalFormValue* {
        if (entry == nullptr) {
            return nullptr;
        }
        for (const auto& [kept_form, value] : entry->values) {
            if (kept_form.node() == form.node()) {
                return &value;
            }
        }
        return nullptr;
    };
    // missing[i] = 1 where some rank has no value of form i; the last word is
    // 1 where some rank keeps nothing.
    std::vector<double> missing(forms.size() + 1u, 0.0);
    for (std::size_t i = 0; i < forms.size(); ++i) {
        missing[i] = find(forms[i]) != nullptr ? 0.0 : 1.0;
    }
    missing.back() = keeps ? 0.0 : 1.0;
    collectiveMaxDoubles(missing, comm);
    if (missing.back() != 0.0) {
        return evaluateFunctionalForms(system, forms, view, comm);
    }
    std::vector<forms::FormExpr> evaluated;
    for (std::size_t i = 0; i < forms.size(); ++i) {
        if (missing[i] != 0.0) {
            evaluated.push_back(forms[i]);
        }
    }
    std::vector<FunctionalFormValue> fresh;
    if (!evaluated.empty()) {
        fresh = evaluateFunctionalForms(system, evaluated, view, comm);
    }
    std::vector<FunctionalFormValue> out(forms.size());
    std::size_t next = 0;
    for (std::size_t i = 0; i < forms.size(); ++i) {
        out[i] = missing[i] != 0.0 ? fresh.at(next++) : *find(forms[i]);
    }
    if (entry == nullptr) {
        if (kept.states.size() >= kKeptStates) {
            const auto oldest = std::min_element(kept.states.begin(), kept.states.end(),
                                                 [](const KeptState& a, const KeptState& b) {
                                                     return a.last_use < b.last_use;
                                                 });
            kept.states.erase(oldest);
        }
        auto& added = kept.states.emplace_back();
        added.state.assign(state.begin(), state.end());
        added.time = time;
        added.dt = dt;
        added.context = context;
        added.context_epoch = context_epoch;
        added.revisions = revisions;
        entry = &added;
    }
    entry->last_use = ++kept.clock;
    std::size_t taken = 0;
    for (std::size_t i = 0; i < forms.size(); ++i) {
        if (missing[i] != 0.0 && entry->values.size() < kKeptFormsPerState && find(forms[i]) == nullptr) {
            entry->values.emplace_back(forms[i], fresh.at(taken));
        }
        taken += missing[i] != 0.0 ? 1u : 0u;
    }
    return out;
}

forms::SymbolicOptions functionalIntegrandOptions(const FESystem* system)
{
    forms::SymbolicOptions options;
    if (system != nullptr && !system->formulationRecords().empty()) {
        options.jit = system->formulationRecords().front().jit_options;
    } else {
        options.jit.enable = false;
    }
    return options;
}

std::shared_ptr<assembly::FunctionalKernel> functionalIntegrandKernel(
    const forms::FormExpr& integrand,
    bool cell_measure,
    int marker,
    const ParameterRegistry* parameters,
    const forms::SymbolicOptions& compile_options)
{
    auto options = compile_options;
    auto compiled = integrand;
    if (options.jit.enable) {
        std::optional<forms::FormExpr> bound;
        try {
            const std::function<std::optional<std::uint32_t>(std::string_view)> slot_of =
                [&](std::string_view name) -> std::optional<std::uint32_t> {
                    if (parameters == nullptr) return std::nullopt;
                    return parameters->kernelSlotOf(name);
                };
            bound = integrand.transformNodes([&](const forms::FormExprNode& node) {
                return forms::detail::bindNamedParameter(node, slot_of);
            });
        } catch (const InvalidArgumentException&) {
            // A parameter without a kernel slot: read by name, interpreted.
        }
        forms::jit::ValidationOptions validation;
        validation.strictness = forms::jit::Strictness::AllowExternalCalls;
        if (bound.has_value() && forms::jit::canCompile(*bound, validation).ok) {
            compiled = *bound;
        } else {
            options.jit.enable = false;
        }
    }
    if (cell_measure) {
        forms::BoundaryFunctional functional;
        functional.integrand = compiled;
        functional.is_domain_functional = true;
        return forms::compileBoundaryFunctionalKernel(functional, options);
    }
    return forms::compileBoundaryFunctionalKernel(compiled, marker, options);
}

std::vector<FunctionalFormValue> evaluateFunctionalForms(
    assembly::FunctionalAssembler& assembler, std::span<const forms::FormExpr> forms,
    const assembly::CutIntegrationContext* cut_context, const CollectiveCommunicator& comm)
{
    return evaluateMeasures(SystemEvaluation{}, assembler, forms, cut_context, comm);
}

std::vector<FunctionalFormValue> evaluateFunctionalForms(
    const FESystem& system,
    std::span<const forms::FormExpr> forms,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context)
{
    return evaluateOnSystem(system, std::nullopt, forms, state, comm, cut_context);
}

std::vector<FunctionalFormValue> evaluateFunctionalFormsWithQuadratureOf(
    const FESystem& system,
    FieldId quadrature_field,
    std::span<const forms::FormExpr> forms,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context)
{
    return evaluateOnSystem(system, quadrature_field, forms, state, comm, cut_context);
}

std::vector<FunctionalFormValue> evaluateDeclaredFunctionalForms(
    const FESystem& system,
    const SystemStateView& state,
    const CollectiveCommunicator& comm,
    const assembly::CutIntegrationContext* cut_context)
{
    const auto declarations = functionalForms(system);
    std::vector<forms::FormExpr> forms;
    forms.reserve(declarations.size());
    for (const auto& declaration : declarations) {
        forms.push_back(declaration.form);
    }
    return evaluateFunctionalForms(system, forms, state, comm, cut_context);
}

std::vector<FunctionalFormValue> evaluateFunctionalFormsAtLevel(
    const FESystem& system,
    std::span<const forms::FormExpr> forms,
    std::span<const Real> state,
    const OperatorStageMeasurementMetadata& level,
    Real step_length,
    const CollectiveCommunicator& comm,
    std::string_view count_text)
{
    const auto count = static_cast<std::uint64_t>(forms.size());
    requireWordConsensus(std::span<const std::uint64_t>(&count, 1u), comm, count_text);
    if (forms.empty()) {
        return {};
    }
    return evaluateFunctionalFormsOnState(system, forms, state, level.state_time, step_length, comm);
}

std::optional<std::vector<Real>> evaluateNamedFunctionalSums(
    const FESystem& system,
    std::string_view prefix,
    int interface_marker,
    std::optional<geometry::CutIntegrationSide> active_side,
    const NamedFunctionalSumNames& names,
    std::span<const std::vector<std::string_view>> sums,
    std::span<const Real> state,
    Real time,
    Real dt)
{
    const auto comm = activeCollectiveCommunicator(system);
    // Not collective: every rank resolves the same names on its own declarations and snapshot.
    const auto resolve = [&](std::string_view name) -> std::optional<forms::FormExpr> {
        if (auto declared = functionalForm(system, prefix, name)) {
            return declared;
        }
        const auto* context = system.cutIntegrationContext();
        const auto snapshot = context != nullptr && active_side.has_value()
                                  ? context->levelSetGeometrySnapshotForMarker(interface_marker)
                                  : nullptr;
        if (snapshot == nullptr) {
            return std::nullopt;
        }
        const auto boundaries = interfaces::snapshotBoundaryMarkers(*snapshot);
        for (auto& entry : declaredBoundaryFunctionalForms(system, prefix, *snapshot, boundaries, *active_side,
                                                           names.boundary_quantities)) {
            if (std::string_view(entry.name).substr(prefix.size()) == name) {
                return std::move(entry.form);
            }
        }
        const auto total = std::find_if(names.totals.begin(), names.totals.end(),
                                        [&](const auto& listed) { return listed.first == name; });
        if (total == names.totals.end()) {
            return std::nullopt;
        }
        forms::FormExpr sum{};
        for (const auto& entry : declaredBoundaryFunctionalForms(system, prefix, *snapshot, boundaries, *active_side,
                                                                 std::span<const std::string_view>(&total->second, 1u))) {
            sum = forms::sumOf(sum, entry.form);
        }
        return sum.isValid() ? sum : forms::FormExpr::constant(0.0).dI(interface_marker);
    };

    std::vector<forms::FormExpr> forms;
    bool complete = !sums.empty();
    for (const auto& terms : sums) {
        forms::FormExpr sum{};
        for (const auto name : terms) {
            auto form = resolve(name);
            if (!form.has_value()) {
                complete = false;
                break;
            }
            sum = forms::sumOf(sum, *form);
        }
        if (!complete || !sum.isValid()) {
            complete = false;
            break;
        }
        forms.push_back(std::move(sum));
    }
    if (collectiveAnyTrue(!complete, comm)) {
        return std::nullopt;
    }
    const auto values = evaluateFunctionalFormsOnState(system, forms, state, time, dt, comm);
    std::vector<Real> out;
    out.reserve(values.size());
    for (const auto& value : values) {
        out.push_back(value.value);
    }
    return out;
}

} // namespace systems
} // namespace FE
} // namespace svmp
