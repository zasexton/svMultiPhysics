/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_ANALYSIS_ROW_CONTRIBUTION_OBSERVER_H
#define SVMP_FE_ANALYSIS_ROW_CONTRIBUTION_OBSERVER_H

/**
 * @file RowContributionObserver.h
 * @brief The contributions of diagnostic operators to the rows of one field
 *
 * A formulation states, as a RowContributionDeclaration in the system's
 * diagnostic registry, the diagnostic operators whose contributions to the
 * rows of one field are sampled during a nonlinear solve, and the names of
 * that field and of the field its rows couple to.  RowContributionObserver
 * samples them at every residual assembly of a Newton solve; the
 * FieldResidualObserver samples the constrained residual itself.  Both are
 * switched on by the environment (fieldResidualObserverSwitchedOn,
 * rowContributionObserverSwitchedOn) and installed with the other analysis
 * extensions of a solve (buildNewtonAnalysisExtensions), and their log
 * lines are those the Newton solver printed before they left it.
 */

#include "Core/EnvironmentNames.h"
#include "Systems/DiagnosticRegistry.h"
#include "TimeStepping/NewtonSolver.h"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace analysis {

/**
 * The operators sampled, in order (a declared operator that is not installed
 * is reported as skipped), and the names of the row field and of the field
 * its rows couple to.
 */
struct RowContributionDeclaration {
    std::vector<systems::DiagnosticOperatorHandle> operators{};
    std::string row_field_name{};
    std::string coupling_field_name{};

    friend bool operator==(const RowContributionDeclaration&, const RowContributionDeclaration&) = default;
};

/// Resolved inputs to the row diagnostics. The matrix summary operator list
/// is re-read per observation, so a running application can change its filter.
struct RowObservationOptions {
    std::string residual_field{};
    std::vector<GlobalIndex> residual_samples{};
    std::vector<GlobalIndex> matrix_samples{};
    bool matrix_support{false};
    bool matrix_summary{false};
    std::function<const char*()> summary_operators{};
    std::string subject{"observed"};
    std::string phase_prefix{"row_contribution"};
};

/**
 * The further spellings a catalogue extension declares for the row
 * switches, each list in precedence order after the canonical name, and the
 * labels of the rows observed (empty: the defaults of RowObservationOptions).
 * A switch that observes or adds matrix output is on when any of its
 * spellings is set (EnvironmentNameRegistry::isSet); a sample list and the
 * summary operator filter come from the first spelling set to a nonempty
 * value (EnvironmentNameRegistry::firstValue).
 */
struct RowObservationAliases {
    /// SVMP_FE_ROW_CONTRIBUTION_DIAGNOSTIC.
    std::span<const std::string_view> observe{};
    /// SVMP_FE_ROW_CONTRIBUTION_MATRIX_DIAGNOSTIC.
    std::span<const std::string_view> matrix_support{};
    /// SVMP_FE_ROW_CONTRIBUTION_MATRIX_SUMMARY_DIAGNOSTIC.
    std::span<const std::string_view> matrix_summary{};
    /// SVMP_FE_ROW_CONTRIBUTION_MATRIX_SUMMARY_OPS, read at each observation.
    std::span<const std::string_view> summary_operators{};
    /// SVMP_NEWTON_FIELD_RESIDUAL_SAMPLE_DOFS.
    std::span<const std::string_view> residual_samples{};
    /// The residual field when SVMP_NEWTON_FIELD_RESIDUAL_FIELD names none.
    std::string_view residual_field{};
    std::string_view subject{};
    std::string_view phase_prefix{};
};

/// The row options the environment states, read through @p names, which
/// declares every spelling of @p aliases and outlives the options (their
/// summary operator filter reads it at each observation).
[[nodiscard]] RowObservationOptions rowObservationOptionsFromEnvironment(
    const environment::EnvironmentNameRegistry& names = environment::EnvironmentNameRegistry::solver(),
    const RowObservationAliases& aliases = {});
[[nodiscard]] std::vector<GlobalIndex> parseRowSampleDofs(std::string_view value);

/// The spellings of the row-contribution switch: SVMP_FE_ROW_CONTRIBUTION_DIAGNOSTIC,
/// then @p aliases (RowObservationAliases::observe).
[[nodiscard]] std::vector<std::string> rowContributionSwitches(std::span<const std::string_view> aliases = {});

/// Logs the norm, extremes and samples of one field's constrained residual.
class FieldResidualObserver final : public timestepping::NewtonObserver {
public:
    explicit FieldResidualObserver(RowObservationOptions options = rowObservationOptionsFromEnvironment())
        : options_(std::move(options)) {}

    [[nodiscard]] std::string_view id() const override { return "field_residual"; }
    void observe(timestepping::NewtonObservation& observation) override;

private:
    RowObservationOptions options_;
};

/// Assembles each declared operator into a scratch vector (and, with a
/// matrix switch, a scratch matrix of the Jacobian pattern) and logs its
/// contribution to the rows of the declared field before and after the
/// constrained rows are zeroed, with matrix support and summary samples.
/// Without a declaration it observes nothing.
class RowContributionObserver final : public timestepping::NewtonObserver {
public:
    /// The observer of the rows @p declaration states (none when empty).
    explicit RowContributionObserver(std::optional<RowContributionDeclaration> declaration,
                                     RowObservationOptions options = rowObservationOptionsFromEnvironment())
        : declaration_(std::move(declaration)), options_(std::move(options))
    {
        if (options_.residual_field.empty() && declaration_) {
            options_.residual_field = declaration_->row_field_name;
        }
    }

    [[nodiscard]] std::string_view id() const override { return "row_contribution"; }
    [[nodiscard]] int storageOrder() const noexcept override { return 1; }
    [[nodiscard]] std::unique_ptr<timestepping::NewtonExtensionStorage> allocate(
        const timestepping::NewtonStorageContext& context) const override;
    void refreshStorage(const timestepping::NewtonStorageContext& context,
                        timestepping::NewtonExtensionStorage* storage,
                        bool after_production) const override;
    void observe(timestepping::NewtonObservation& observation) override;

private:
    std::optional<RowContributionDeclaration> declaration_;
    RowObservationOptions options_;
};

/// Whether the environment switches on the field-residual observer
/// (SVMP_NEWTON_FIELD_RESIDUAL_DIAGNOSTIC or a row-contribution switch),
/// read through @p names with the row-contribution @p aliases.
[[nodiscard]] bool fieldResidualObserverSwitchedOn(
    const environment::EnvironmentNameRegistry& names = environment::EnvironmentNameRegistry::solver(),
    std::span<const std::string_view> aliases = {});

/// Whether the numerical row-contribution observer was requested: any
/// spelling of rowContributionSwitches(@p aliases) is set.
[[nodiscard]] bool rowContributionObserverSwitchedOn(
    const environment::EnvironmentNameRegistry& names = environment::EnvironmentNameRegistry::solver(),
    std::span<const std::string_view> aliases = {});

} // namespace analysis
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_ANALYSIS_ROW_CONTRIBUTION_OBSERVER_H
