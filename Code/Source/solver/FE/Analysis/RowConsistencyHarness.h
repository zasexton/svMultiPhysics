/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_ANALYSIS_ROW_CONSISTENCY_HARNESS_H
#define SVMP_FE_ANALYSIS_ROW_CONSISTENCY_HARNESS_H

/**
 * @file RowConsistencyHarness.h
 * @brief Row-wise strong-consistency check of a transient residual at an exact state
 *
 * A formulation is strongly consistent when the exact solution satisfies every
 * discrete row.  For a solution that the space and the time stencil represent
 * exactly (in the FE space at every time, and polynomial in time of a degree
 * the integrator differentiates exactly, e.g. linear in t for the carried-rate
 * generalized-alpha step), every row of the assembled residual is then zero up
 * to round-off.  checkRowConsistency inserts such a solution into the current
 * state and into every history slot the integrator's stencil reads, assembles
 * the residual through `systems::TransientSystem` (so the integrator's own
 * `assembly::TimeDerivativeStencil` lowers every `dt()`), and reports per
 * field max_i |r_i| / s_i.  The row scale s_i sums, over the residual's term
 * operators and over cells, the absolute element contributions to row i,
 * plus, for each level j of the time stencil, the absolute element
 * contributions of the terms' time-derivative parts with only the weight a_j
 * kept (|a_j| (M u^{n+1-j})_i for a mass term).  The stencil weights grow like
 * 1/k while their sum stays bounded, so without these level magnitudes a
 * correct row would exceed the tolerance like 1/k; with them the round-off
 * floor of r_i is a modest multiple of eps s_i at any step length.
 *
 * The state is filled without scheme branches:
 * - the operator samples t_s = t_n + k - stage_lag k of the integrator's
 *   `systems::StageEndpointMap` (identity map: the step end), and the current
 *   state is the stage value x_s = (x(t_n + k) - previous_scale x(t_n)) /
 *   stage_scale when the map transforms the stage, x(t_n + k) otherwise;
 * - history slot j (one-based) holds the rate at t_n when
 *   `TimeIntegrator::historySlotStoresRate(j)`, otherwise the solution at
 *   t_{n+1-j} (t_n, t_n - dt_n, ...; ConsistencyStep::previous_steps, the
 *   step itself when empty).  An integrator that keeps scheme constants in a
 *   slot (neither a solution nor a rate, e.g. the second-order structural
 *   schemes) is refused.
 *
 * Term operators: a formulation installs each additive term of its residual
 * under its own operator tag (installTermOperators, measurement installs that
 * do not enter the problem analysis); the harness then also reports how well
 * the terms sum to the residual operator.  Without term operators the scale
 * is that of the residual operator's own element contributions.
 *
 * Constrained rows (system constraints) are skipped by default: they hold the
 * constraint, not the formulation's equations.  Serial (single-rank) tool:
 * assembly is into dense views of the full DOF range; a distributed system and
 * a field outside that range (bordered global DOFs) are refused.
 *
 * Steps that no TimeIntegrator holds are not represented: the Crank-Nicolson
 * start of BDF2, which the TimeLoop assembles from endpoint residuals, has no
 * stencil here.  timestepping::stepIntegrationForStep gives the integrator and
 * stage map of a TimeLoop step without reading scheme parameters.
 */

#include "Assembly/TimeIntegrationContext.h"
#include "Core/Types.h"
#include "Forms/FormExpr.h"
#include "Systems/FESystem.h"
#include "Systems/StageEndpointMap.h"
#include "Systems/TransientSystem.h"

#include <functional>
#include <span>
#include <string>
#include <vector>

namespace svmp {
namespace FE {
namespace analysis {

/// The exact discrete solution: every field's DOFs at a time, and its time
/// derivative (read only for history slots that hold a rate).
struct ExactDiscreteTrajectory {
    std::function<void(double time, std::span<Real> dofs)> state{};
    std::function<void(double time, std::span<Real> dofs)> rate{};
};

/// The step t_n -> t_n + step the residual is assembled for.
struct ConsistencyStep {
    double step_start_time{0.0};
    double step{0.0};
    /// Lengths of the steps before t_n, newest first (dt_n, dt_{n-1}, ...);
    /// empty means every earlier step had length `step`.
    std::vector<double> previous_steps{};
    /// The integrator's stage-to-endpoint map for this step (identity: the
    /// operator samples the step end).
    systems::StageEndpointMap stage_map{};
};

struct RowConsistencyOptions {
    systems::OperatorTag residual_operator{};
    /// Additive terms of the residual operator, each installed as an operator.
    std::vector<systems::OperatorTag> term_operators{};
    bool skip_constrained_rows{true};
    /// A field is consistent when max_i |r_i| / s_i <= tolerance.
    Real tolerance{100.0 * std::numeric_limits<Real>::epsilon()};
};

struct FieldRowConsistency {
    FieldId field{INVALID_FIELD_ID};
    std::string name{};
    GlobalIndex first_row{0};
    GlobalIndex rows{0};
    GlobalIndex checked_rows{0};
    GlobalIndex rows_without_scale{0};   ///< rows with s_i = 0 (no contribution at all)
    Real max_scaled_residual{0.0};
    GlobalIndex worst_row{-1};
    Real worst_residual{0.0};
    Real worst_scale{0.0};
    bool consistent{true};
};

struct RowConsistencyReport {
    std::vector<FieldRowConsistency> fields{};
    Real max_scaled_residual{0.0};
    /// max_i |sum_t r_i^t - r_i| / s_i over checked rows (0 without term operators).
    Real term_sum_defect{0.0};
    bool consistent{true};
    double operator_time{0.0};
    /// The time-integration context the residual was assembled with.
    assembly::TimeIntegrationContext context{};
    std::vector<Real> residual{};
    std::vector<Real> row_scale{};
};

/**
 * @brief Assemble @p options.residual_operator of @p transient at the exact
 *        state of @p exact for @p step and report its scaled rows per field
 */
[[nodiscard]] RowConsistencyReport checkRowConsistency(systems::TransientSystem& transient,
                                                       const ExactDiscreteTrajectory& exact,
                                                       const ConsistencyStep& step,
                                                       const RowConsistencyOptions& options);

/**
 * @brief Install each of @p terms as its own measurement operator
 *        `<prefix>.<index>` (before setup) and return the operator tags
 *
 * Each term is installed with `systems::installFormulation`, not entering the
 * problem analysis, on its own fields (`systems::inferInstallFields`): the
 * fields of the test functions it holds, and as extra trial fields the other
 * unknowns whose state it holds.  A term of one row of a several-field
 * residual therefore installs on that row alone.  The test fields of every
 * term must lie in @p fields; a term holding another field's test function
 * is refused, naming it.
 */
[[nodiscard]] std::vector<systems::OperatorTag> installTermOperators(systems::FESystem& system,
                                                                     const std::string& prefix,
                                                                     const std::vector<FieldId>& fields,
                                                                     const std::vector<forms::FormExpr>& terms);

/// installTermOperators with the fields of each term inferred, unrestricted.
[[nodiscard]] std::vector<systems::OperatorTag> installTermOperators(systems::FESystem& system,
                                                                     const std::string& prefix,
                                                                     const std::vector<forms::FormExpr>& terms);

} // namespace analysis
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_ANALYSIS_ROW_CONSISTENCY_HARNESS_H
