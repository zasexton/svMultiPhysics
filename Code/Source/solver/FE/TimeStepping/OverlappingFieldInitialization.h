/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_OVERLAPPING_FIELD_INITIALIZATION_H
#define SVMP_FE_TIMESTEPPING_OVERLAPPING_FIELD_INITIALIZATION_H

/**
 * @file OverlappingFieldInitialization.h
 * @brief Consistent initial data of a system whose combined mass is singular
 *        because two differential fields overlap
 *
 * A cell-local field z (the covering field) overlaps a field u (the covered
 * field) when, on every cell, the space of z contains the restriction of the
 * space of u: u|_K = E_K u in the coefficients of z.  When the rate rows of
 * both fields act on the sum U = E u + z (rate terms (dt(u) + dt(z), v) and
 * (dt(u) + dt(z), w), each its own integral), every pair (v, -E v) lies in the
 * kernel of the combined mass.  The rate rows then hold, besides the evolution
 * of U, an algebraic equation for the split of U into u and z: testing them
 * with (v, -E v) removes every rate term,
 *
 *   R_u(y, a; v) - R_z(y, a; E v) = 0          (split rows),
 *
 * and the mass-only start-up rate solve of the time loop meets a singular
 * matrix.  The algebraic fields a (multipliers) hold constraint rows C(y) = 0
 * without rates.
 *
 * initializeOverlappingFields() returns consistent data at t0 from given data
 * (y~, a~):
 *  1. state: the total is projected onto the constraint set with the covered
 *     field held, M_z (y - y~) + K_za phi = 0, C(y) = 0 (M_z the rate rows of
 *     the covering field, K_za their multiplier coupling: the M-orthogonal
 *     projection when K_za = -C_z^T).  One step is exact for a constraint
 *     linear in the state; for a nonlinear constraint each step re-projects
 *     the current state (a fixed-point iteration, not Newton on the
 *     projection's optimality system);
 *  2. split: the split rows are solved with the total held, M_z dy = 0
 *     (Newton with step halving until the split residual decreases; one step
 *     for a split linear in the state);
 *  3. rate and multiplier: the rate rows of the covering field and the
 *     differentiated constraint, M_z (0, G) + F_z(y, a) = 0, C_y (0, G) = 0,
 *     give the total rate G and the multiplier a;
 *  4. rates of the two fields: the split rows differentiated on the solved
 *     branch, S_y psi = 0, with the total held, M_z psi = M_z (0, G) (one more
 *     solve with the split matrix): individually compatible rates, E u' + z' =
 *     G.  The rate rows of the covered field then hold as well, because they
 *     are E^T times those of the covering field plus the split rows.  The
 *     stage residuals of the time integrators see only the total, but the
 *     generalized-alpha predictor, the candidate-stage observers and uDot
 *     read each field's rate;
 *  5. every history slot holds (y, a) and the carried rate (uDot) psi.
 * Each solve uses the system's constraints (strong values at t0, gauge
 * anchors) and the caller's linear solver.  The data are written only when
 * they meet every row of the installed operator (verification_tolerance).
 *
 * The rows are derived from the forms the formulation installed.
 * declareOverlappingFields() (before setup, after the residual of the
 * operator is installed) installs two operators from it by substitution in
 * each installed residual, split by test field into R_u, R_z and R_a:
 *  - `<op>.overlap_split`: R_u + R_z with the test function of z replaced by
 *    minus that of u (exact when the covering space contains the covered one);
 *  - `<op>.overlap_rows`: R_z with the differential fields frozen outside
 *    dt() (its Jacobian is the multiplier coupling K_za), plus the rows R_a of
 *    every other field.
 * The service checks numerically that the mass has the kernel, that the
 * constraint rows see only the total and that the split rows do not see the
 * multiplier, compares the derived rows with the installed operator at the
 * given state, and verifies its result on the installed operator itself:
 * each defect within its tolerance relative to the terms that cancel in it,
 * or, for data at rest (zero rates and a zero or balanced load, whose terms
 * vanish themselves), at round-off of the operator applied to the data.
 * Installs on the operator after the declaration are detected and refused
 * here, at initialization.
 *
 * The time loop's first-order generalized-alpha start-up rate solve refuses a
 * declared overlap on its residual operator whose carried rate is not
 * initialized.
 *
 * Scope of this version: one overlapping pair per system; every other
 * differential field is refused; constraint rows without multiplier terms
 * (C_a = 0); constraint and split rows without explicit time dependence; no
 * natural (open) boundary of the covered field: its boundary traces of
 * (v, -E v) make the constraint and split rows see the split (strong values
 * and periodic boundaries are supported); time-independent strong values
 * only, although the derivation asks for the boundary rates as well (open);
 * field-bound test functions; no face terms in the rows of the covering
 * field; no bordered global fields and no auxiliary inputs or outputs in the
 * residual.
 */

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Core/Types.h"
#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"
#include "TimeStepping/TimeHistory.h"

#include <string>

namespace svmp {
namespace FE {
namespace timestepping {

/// The overlapping pair of a system (FESystem attachment).
struct OverlappingFields {
    systems::OperatorTag residual_operator{};
    FieldId covered{INVALID_FIELD_ID};
    FieldId covering{INVALID_FIELD_ID};
    /// Derived operators, installed by declareOverlappingFields().
    systems::OperatorTag split_operator{};
    systems::OperatorTag rows_operator{};
    /// Installs on the residual operator when it was declared; a later
    /// install is not in the derived operators and is refused.
    std::size_t source_installs{0};
};

/**
 * @brief Declare that @p covering overlaps @p covered on @p residual_operator
 *        and install the derived operators
 *
 * Before setup, after the residual of @p residual_operator is installed.
 * @p options are the install options of the derived operators (compiler, JIT,
 * tangent); they are installed as measurements outside the problem analysis,
 * each with the trial fields and minimum cell quadrature of its source
 * install.
 */
void declareOverlappingFields(systems::FESystem& system,
                              const systems::OperatorTag& residual_operator,
                              FieldId covered,
                              FieldId covering,
                              const systems::FormInstallOptions& options = {});

/// The declared overlap of @p system, or null.
[[nodiscard]] const OverlappingFields* findOverlappingFields(const systems::FESystem& system) noexcept;

struct OverlapInitializationOptions {
    /// The time t0 of the data (constraint values, explicit time dependence).
    double time{0.0};
    /// Projection and split: Newton converges when |r| <= newton_tolerance *
    /// scale, the scale being the size of the rows' terms at the state (for
    /// the split, at least the initial |r|).
    Real newton_tolerance{1e-12};
    /// Newton iterations of the projection and of the split each.  The split
    /// step is halved until its residual decreases (at most 10 halvings).
    int max_newton_iterations{50};
    /// Refusal threshold of the structure checks (relative defects).
    Real structure_tolerance{1e-10};
    /// The returned data must meet every row of the installed operator to
    /// this relative defect, or nothing is written.
    Real verification_tolerance{1e-10};
};

/**
 * @brief What the initialization found and did.
 *
 * Defects are norms over the unconstrained rows, each divided by the size of
 * the terms that cancel in it (0 when those vanish).
 */
struct OverlapInitializationReport {
    // Structure checks (random probes, rank-independent).
    Real mass_kernel_defect{0.0};          ///< |M (v, -E v)| / |M (v, 0)|
    Real constraint_kernel_defect{0.0};    ///< |C (v, -E v)| / |C (v, 0)|
    Real split_multiplier_defect{0.0};     ///< |K^split_a r| / |K_ua r|
    Real constraint_multiplier_defect{0.0};///< |C_a r| / |K_za r|
    /// The derived rows against the installed operator at the given state:
    /// split rows vs R_u - E^T R_z, and the residual and multiplier coupling
    /// of the multiplier/constraint rows vs the installed rows.
    Real split_rows_defect{0.0};
    Real rows_operator_defect{0.0};

    // The given data.
    Real constraint_defect_before{0.0};    ///< C(y~)
    Real split_defect_before{0.0};         ///< split rows at y~
    Real split_defect_after_projection{0.0};

    // The returned data.
    Real constraint_defect{0.0};           ///< C(y0)
    Real split_defect{0.0};                ///< split rows at y0
    Real rate_defect{0.0};                 ///< R(y0, dt y = psi, a0) on every differential row
    /// |C_y psi| / (|C_y psi_0| + |C_y (psi - psi_0)|), psi_0 the rate of
    /// the rate rows without the multiplier (M_zz G_0 = -F_z(y, 0)).
    Real rate_constraint_defect{0.0};
    Real multiplier_free_rate_constraint{0.0}; ///< |C_y psi_0| (absolute)
    /// |S_y psi| / sum over fields of |S_y psi_field|: the differentiated
    /// split rows at the returned rates.
    Real rate_split_defect{0.0};
    int projection_iterations{0};
    int split_iterations{0};
    /// Round-off floors of the defects at the returned data: eps (|J| |y| +
    /// |M| |psi|) for rows of the state, eps |J| (|psi| + (|J|/|M|) |y|) for
    /// rows applied to the rate, |J| and |M| the gains of the installed
    /// spatial Jacobian and mass on a probe.  A defect passes when it is
    /// within its tolerance relative to its terms, or when its absolute size
    /// is at most 100 floors (data at rest, whose terms vanish themselves);
    /// with a zero floor only a zero defect passes.
    Real residual_roundoff{0.0};
    Real rate_roundoff{0.0};

    Real state_change{0.0};                ///< |y0 - y~| / |y~|
    Real multiplier_change{0.0};           ///< |a0 - a~| (absolute)
};

/**
 * @brief Make the data in @p history consistent at @p options.time
 *
 * Reads the given state from history.u() (every field, the algebraic ones
 * included) and writes the consistent state into history.u() and every
 * history slot, and the carried rate into history.uDot() (allocated when
 * missing; zero on algebraic fields).  Collective.
 */
OverlapInitializationReport initializeOverlappingFields(systems::FESystem& system,
                                                        const backends::BackendFactory& factory,
                                                        backends::LinearSolver& linear,
                                                        TimeHistory& history,
                                                        const OverlapInitializationOptions& options = {});

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_OVERLAPPING_FIELD_INITIALIZATION_H
