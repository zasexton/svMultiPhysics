/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Analysis/RowConsistencyHarness.h"

#include "Assembly/GlobalSystemView.h"
#include "Core/FEException.h"
#include "Systems/FormsInstaller.h"
#include "Systems/FormulationBuilder.h"
#include "Systems/TimeIntegrator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>

namespace svmp {
namespace FE {
namespace analysis {

namespace {

/// A dense vector view that accumulates the absolute value of every
/// contribution: assembled with an operator it holds, per row, the sum over
/// cells (and faces) of the absolute element contributions.
class AbsoluteContributionVectorView final : public assembly::DenseVectorView {
public:
    using assembly::DenseVectorView::DenseVectorView;

    void addVectorEntry(GlobalIndex dof, Real value, assembly::AddMode mode) override
    {
        assembly::DenseVectorView::addVectorEntry(dof, std::abs(value), mode);
    }

    void setVectorEntries(std::span<const GlobalIndex> dofs, std::span<const Real> values) override
    {
        std::vector<Real> absolute(values.size());
        std::transform(values.begin(), values.end(), absolute.begin(), [](Real v) { return std::abs(v); });
        assembly::DenseVectorView::setVectorEntries(dofs, absolute);
    }
};

/// The integrator with every time-derivative stencil reduced to its weight
/// at one level (0: the current state, j: history slot j) and the terms
/// without a time derivative switched off.  Assembled with it, a term holding
/// dt() contributes a_j times its time-derivative part at that level alone:
/// the magnitude whose cancellation across levels the stencil expresses.
class SingleLevelIntegrator final : public systems::TimeIntegrator {
public:
    SingleLevelIntegrator(const systems::TimeIntegrator& inner, std::size_t level) : inner_(inner), level_(level) {}

    [[nodiscard]] std::string name() const override { return inner_.name(); }
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override
    {
        return inner_.maxSupportedDerivativeOrder();
    }
    [[nodiscard]] bool historySlotStoresRate(int slot) const noexcept override
    {
        return inner_.historySlotStoresRate(slot);
    }
    [[nodiscard]] bool historySlotIsSolution(int slot) const noexcept override
    {
        return inner_.historySlotIsSolution(slot);
    }
    [[nodiscard]] assembly::TimeIntegrationContext buildContext(int order,
                                                                const systems::SystemStateView& state) const override
    {
        auto context = inner_.buildContext(order, state);
        auto keep = [this](std::optional<assembly::TimeDerivativeStencil>& stencil) {
            if (!stencil) {
                return;
            }
            for (std::size_t j = 0; j < stencil->a.size(); ++j) {
                if (j != level_) {
                    stencil->a[j] = Real(0);
                }
            }
        };
        keep(context.dt1);
        keep(context.dt2);
        keep(context.dt1_carried_rate);
        for (auto& stencil : context.dt_extra) {
            keep(stencil);
        }
        context.non_time_derivative_term_weight = Real(0);
        return context;
    }

private:
    const systems::TimeIntegrator& inner_;
    std::size_t level_{0};
};

/// The number of levels the time-derivative stencils of @p context weight.
[[nodiscard]] std::size_t stencilLevels(const assembly::TimeIntegrationContext& context)
{
    std::size_t levels = 0;
    auto visit = [&levels](const std::optional<assembly::TimeDerivativeStencil>& stencil) {
        if (stencil) {
            levels = std::max(levels, stencil->a.size());
        }
    };
    visit(context.dt1);
    visit(context.dt2);
    visit(context.dt1_carried_rate);
    for (const auto& stencil : context.dt_extra) {
        visit(stencil);
    }
    return levels;
}

[[nodiscard]] std::vector<Real> trajectoryValue(const std::function<void(double, std::span<Real>)>& f,
                                                double time,
                                                std::size_t n,
                                                const char* what)
{
    FE_THROW_IF(!f, InvalidArgumentException,
                std::string("checkRowConsistency: the exact trajectory has no ") + what);
    std::vector<Real> out(n, Real(0));
    f(time, out);
    return out;
}

} // namespace

RowConsistencyReport checkRowConsistency(systems::TransientSystem& transient,
                                         const ExactDiscreteTrajectory& exact,
                                         const ConsistencyStep& step,
                                         const RowConsistencyOptions& options)
{
    auto& system = transient.system();
    const auto& integrator = transient.integrator();
    FE_THROW_IF(!(step.step > 0.0) || !std::isfinite(step.step), InvalidArgumentException,
                "checkRowConsistency: the step must be finite and positive");
    FE_THROW_IF(options.residual_operator.empty(), InvalidArgumentException,
                "checkRowConsistency: no residual operator");
    FE_THROW_IF(!system.isSetup(), InvalidArgumentException, "checkRowConsistency: the system is not set up");
    FE_THROW_IF(system.hasMeshAccess() && system.meshAccess().parallelSize() > 1, InvalidArgumentException,
                "checkRowConsistency: a serial tool (dense views of the full DOF range); the system is distributed "
                "over " + std::to_string(system.meshAccess().parallelSize()) + " ranks");

    const auto n_dofs = system.dofHandler().getNumDofs();
    const auto n = static_cast<std::size_t>(n_dofs);
    const double t_n = step.step_start_time;
    const double k = step.step;
    const double t_end = t_n + k;
    const auto& map = step.stage_map;
    const double t_stage = t_end - map.stage_lag * k;

    // Current state: the stage value of the exact endpoint data.
    const auto x_n = trajectoryValue(exact.state, t_n, n, "state");
    auto current = trajectoryValue(exact.state, t_end, n, "state");
    if (map.transforms_stage) {
        FE_THROW_IF(map.stage_scale == 0.0, InvalidArgumentException,
                    "checkRowConsistency: the stage map has a zero stage scale");
        for (std::size_t i = 0; i < n; ++i) {
            current[i] = (current[i] - map.previous_scale * x_n[i]) / map.stage_scale;
        }
    }

    // History slots, as the integrator reads them: probe its stencils with
    // placeholder history (the stencil weights depend on the step lengths only).
    const int order = system.temporalOrder();
    constexpr int kProbeSlots = 8;
    const std::vector<Real> placeholder(n, Real(0));
    const std::vector<std::span<const Real>> probe_history(kProbeSlots, std::span<const Real>(placeholder));
    std::vector<double> probe_steps;
    for (int slot = 0; slot < kProbeSlots; ++slot) {
        const auto index = static_cast<std::size_t>(slot);
        probe_steps.push_back(index < step.previous_steps.size() ? step.previous_steps[index] : k);
    }
    systems::SystemStateView probe;
    probe.time = t_stage;
    probe.dt = k;
    probe.dt_prev = probe_steps.front();
    probe.effective_dt = t_stage - t_n;
    probe.u = placeholder;
    probe.u_prev = probe_history[0];
    probe.u_prev2 = probe_history[1];
    probe.u_history = probe_history;
    probe.dt_history = probe_steps;
    const auto context = integrator.buildContext(order, probe);
    int slots = 0;
    for (int derivative = 1; derivative <= std::max(order, 0); ++derivative) {
        if (const auto* s = context.stencil(derivative)) {
            slots = std::max(slots, s->requiredHistoryStates());
        }
    }
    if (context.dt1_carried_rate) {
        slots = std::max(slots, context.dt1_carried_rate->requiredHistoryStates());
    }
    slots = std::max(slots, 1);

    std::vector<std::vector<Real>> history;
    std::vector<double> dt_history;
    double t_level = t_n;
    for (int slot = 1; slot <= slots; ++slot) {
        FE_THROW_IF(!integrator.historySlotStoresRate(slot) && !integrator.historySlotIsSolution(slot),
                    InvalidArgumentException,
                    "checkRowConsistency: history slot " + std::to_string(slot) + " of integrator '" +
                        integrator.name() + "' holds neither a solution nor a rate (scheme constants)");
        if (integrator.historySlotStoresRate(slot)) {
            history.push_back(trajectoryValue(exact.rate, t_n, n, "rate"));
        } else {
            history.push_back(trajectoryValue(exact.state, t_level, n, "state"));
        }
        const auto index = static_cast<std::size_t>(slot - 1);
        const double previous = index < step.previous_steps.size() ? step.previous_steps[index] : k;
        dt_history.push_back(previous);
        t_level -= previous;
    }
    std::vector<std::span<const Real>> history_spans(history.begin(), history.end());

    systems::SystemStateView state;
    state.time = t_stage;
    state.dt = k;
    state.dt_prev = probe.dt_prev;
    state.effective_dt = probe.effective_dt;
    state.u = current;
    state.u_prev = history_spans.size() > 0 ? history_spans[0] : std::span<const Real>{};
    state.u_prev2 = history_spans.size() > 1 ? history_spans[1] : std::span<const Real>{};
    state.u_history = history_spans;
    state.dt_history = dt_history;

    auto assembleVector = [&](const systems::OperatorTag& op, assembly::DenseVectorView& out) {
        systems::AssemblyRequest request;
        request.op = op;
        request.want_vector = true;
        request.suppress_constraint_inhomogeneity = true;
        out.zero();
        const auto result = transient.assemble(request, state, nullptr, &out);
        FE_THROW_IF(!result.success, FEException,
                    "checkRowConsistency: assembling operator '" + op + "' failed: " + result.error_message);
    };

    RowConsistencyReport report;
    report.operator_time = t_stage;
    report.context = integrator.buildContext(order, state);

    assembly::DenseVectorView residual(n_dofs);
    assembleVector(options.residual_operator, residual);
    report.residual.assign(residual.data().begin(), residual.data().end());

    report.row_scale.assign(n, Real(0));
    std::vector<Real> term_sum(n, Real(0));
    const auto& scale_operators =
        options.term_operators.empty() ? std::vector<systems::OperatorTag>{options.residual_operator}
                                       : options.term_operators;
    const std::size_t levels = order > 0 ? stencilLevels(report.context) : 0;
    for (const auto& op : scale_operators) {
        AbsoluteContributionVectorView absolute(n_dofs);
        assembleVector(op, absolute);
        for (std::size_t i = 0; i < n; ++i) {
            report.row_scale[i] += absolute.data()[i];
        }
        // The time-derivative part of the term level by level: its weights
        // grow like 1/k while their sum stays bounded, so the round-off of
        // r_i is relative to these magnitudes at small steps.
        for (std::size_t level = 0; level < levels; ++level) {
            systems::TransientSystem single(system, std::make_shared<SingleLevelIntegrator>(integrator, level));
            systems::AssemblyRequest request;
            request.op = op;
            request.want_vector = true;
            request.suppress_constraint_inhomogeneity = true;
            AbsoluteContributionVectorView level_absolute(n_dofs);
            level_absolute.zero();
            const auto result = single.assemble(request, state, nullptr, &level_absolute);
            FE_THROW_IF(!result.success, FEException,
                        "checkRowConsistency: assembling operator '" + op + "' at stencil level " +
                            std::to_string(level) + " failed: " + result.error_message);
            for (std::size_t i = 0; i < n; ++i) {
                report.row_scale[i] += level_absolute.data()[i];
            }
        }
        if (!options.term_operators.empty()) {
            assembly::DenseVectorView term(n_dofs);
            assembleVector(op, term);
            for (std::size_t i = 0; i < n; ++i) {
                term_sum[i] += term.data()[i];
            }
        }
    }

    const auto& constraints = system.constraints();
    for (std::size_t f = 0; f < system.registeredFieldCount(); ++f) {
        const auto field = static_cast<FieldId>(f);
        const GlobalIndex offset = system.fieldDofOffset(field);
        const GlobalIndex rows = system.fieldDofHandler(field).getNumDofs();
        FE_THROW_IF(offset < 0 || offset + rows > n_dofs, InvalidArgumentException,
                    "checkRowConsistency: field '" + system.fieldRecord(field).name +
                        "' lies outside the dense DOF range (e.g. bordered global DOFs); not supported");
        FieldRowConsistency entry;
        entry.field = field;
        entry.name = system.fieldRecord(field).name;
        entry.first_row = offset;
        entry.rows = rows;
        for (GlobalIndex row = offset; row < offset + rows; ++row) {
            if (options.skip_constrained_rows && constraints.isConstrained(row)) {
                continue;
            }
            const auto i = static_cast<std::size_t>(row);
            const Real s = report.row_scale[i];
            const Real r = report.residual[i];
            if (!(s > 0.0)) {
                ++entry.rows_without_scale;
                if (r != 0.0) {
                    entry.max_scaled_residual = std::numeric_limits<Real>::infinity();
                    entry.worst_row = row;
                    entry.worst_residual = r;
                    entry.worst_scale = s;
                }
                continue;
            }
            ++entry.checked_rows;
            const Real scaled = std::abs(r) / s;
            if (scaled > entry.max_scaled_residual || entry.worst_row < 0) {
                entry.max_scaled_residual = std::max(entry.max_scaled_residual, scaled);
                entry.worst_row = row;
                entry.worst_residual = r;
                entry.worst_scale = s;
            }
            if (!options.term_operators.empty()) {
                report.term_sum_defect = std::max(report.term_sum_defect, std::abs(term_sum[i] - r) / s);
            }
        }
        entry.consistent = entry.max_scaled_residual <= options.tolerance;
        report.max_scaled_residual = std::max(report.max_scaled_residual, entry.max_scaled_residual);
        report.consistent = report.consistent && entry.consistent;
        report.fields.push_back(std::move(entry));
    }
    return report;
}

namespace {

std::vector<systems::OperatorTag> installTerms(systems::FESystem& system,
                                               const std::string& prefix,
                                               const std::vector<FieldId>* fields,
                                               const std::vector<forms::FormExpr>& terms)
{
    FE_THROW_IF(prefix.empty(), InvalidArgumentException, "installTermOperators: empty prefix");
    // Infer and check every term before the system is changed.
    std::vector<systems::InferredInstallFields> inferred;
    inferred.reserve(terms.size());
    for (std::size_t i = 0; i < terms.size(); ++i) {
        inferred.push_back(systems::inferInstallFields(system, terms[i]));
        if (fields == nullptr) {
            continue;
        }
        for (const auto field : inferred.back().test_fields) {
            FE_THROW_IF(std::find(fields->begin(), fields->end(), field) == fields->end(), InvalidArgumentException,
                        "installTermOperators: term " + std::to_string(i) + " holds the test function of field " +
                            std::to_string(field) + ", which is not in the field list: '" + terms[i].toString() +
                            "'");
        }
    }
    std::vector<systems::OperatorTag> tags;
    tags.reserve(terms.size());
    for (std::size_t i = 0; i < terms.size(); ++i) {
        const auto tag = prefix + "." + std::to_string(i);
        system.addOperator(tag);
        systems::FormInstallOptions install;
        install.contributes_to_problem_analysis = false;
        install.extra_trial_fields = inferred[i].extra_trial_fields;
        (void)systems::installFormulation(system, tag, std::span<const FieldId>(inferred[i].test_fields), terms[i],
                                          install);
        tags.push_back(tag);
    }
    return tags;
}

} // namespace

std::vector<systems::OperatorTag> installTermOperators(systems::FESystem& system,
                                                       const std::string& prefix,
                                                       const std::vector<FieldId>& fields,
                                                       const std::vector<forms::FormExpr>& terms)
{
    return installTerms(system, prefix, &fields, terms);
}

std::vector<systems::OperatorTag> installTermOperators(systems::FESystem& system,
                                                       const std::string& prefix,
                                                       const std::vector<forms::FormExpr>& terms)
{
    return installTerms(system, prefix, nullptr, terms);
}

} // namespace analysis
} // namespace FE
} // namespace svmp
