/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_FORMS_DYNAMIC_SUBSCALE_H
#define SVMP_FE_FORMS_DYNAMIC_SUBSCALE_H

/**
 * @file DynamicSubscale.h
 * @brief The forms of a dynamic (time-dependent) algebraic subscale closure
 *
 * A residual-based subscale closure splits the primal unknown of an evolution
 * equation into a resolved part u_h and a subscale z, a cell-local
 * (discontinuous, no face terms) field with the components of u_h, and keeps
 * the rate of the total U = u_h + z.  For the strong problem
 *
 *     R(u, ...) = rho dt(u) + R_s(u, ...) = 0,     R_s the rate-free part
 *                                                  (the load, -rho f, included),
 *
 * with Galerkin rows G(u_h, ...; v, q, ...) written by the formulation, whose
 * rate term acts on the total, (rho dt(u_h + z), v), and the adjoint-applied
 * coarse test operator L*(v, q, ...) (the component of the formal adjoint of
 * the coarse operator that pairs with the subscale, applied to every coarse
 * test function), the rows are, for every coarse test function and every w of
 * the subscale space,
 *
 *     coarse rows:    (rho dt(u_h + z), v) + G_s(u_h, ...; v, q, ...) + (z, L*(v, q, ...))_h
 *     subscale row:   (rho dt(u_h + z), w)_h + (R_s, w)_h + (beta z, w)_h = 0
 *
 * with G_s the rate-free Galerkin rows.  The formulation writes the coarse
 * rate (rho dt(u_h + z), v) with its Galerkin rows; the closure adds the
 * coarse correction and the subscale row.  A coarse rate on u_h alone drops
 * (rho dt(z), v): the combined mass then loses its kernel (v, -v), which the
 * overlap initialization (TimeStepping/OverlappingFieldInitialization.h)
 * refuses, and the energy law below fails.
 *
 * where (., .)_h is the sum of cell integrals and beta (the inverse of the
 * subscale time scale tau) damps the subscale.  On a fixed space the subscale
 * row is rho dt(z) + Pi_S(beta z) = -Pi_S R(u_h): z is driven by the full
 * strong residual, rate included, and it carries its own history.
 *
 * Sign convention (stated once).  The subscale row carries -R; the coarse
 * correction enters with the PLUS sign against L*, the formal adjoint (for a
 * first-order operator a.grad, L* holds -a.grad v; for -div(k grad), it holds
 * -div(k grad v); for a constraint gradient grad(p) with the constraint
 * div(u), it holds -grad(q)).  With these signs the coarse correction and the
 * subscale residual pair the skew (first-order) parts of the operator so that
 * their work cancels when every row is tested with its own unknown, and the
 * constraint coupling -(grad q, z) cancels the multiplier work of (grad p, w):
 * eliminating z gives positive multiplier work.  The symmetric parts (a second
 * order operator, a reaction) add instead: testing with (v, q, w) = (u_h, p, z)
 * gives
 *
 *     (rho dt(U), U) + G_sym(u_h, u_h) + (beta z, z)_h + 2 (z, S u_h)_h = (rho f, U)
 *
 * with S the symmetric part of the strong operator (for -div(k grad), the
 * cross term is -2 (div(k grad u_h), z)_h), which is positive under the
 * spatial condition |beta^{-1/2} S v| <= theta G_sym(v, v)^{1/2}, theta < 1,
 * independent of the time step.  Verify the signs of a new formulation with
 * that energy identity (Analysis/DiscreteEnergyIdentity.h), not by inspection.
 *
 * Time derivatives.  The rate of the total, dt(u_h + z), is built as
 * dt(u_h) + dt(z) (VOCABULARY.md, `dt` row).  The subscale rate term is its
 * own top-level integral and holds nothing but rho, the derivative and the
 * test function, and the coarse rate term must be written the same way: the
 * compiler classifies a whole integral term that holds dt() as a rate term,
 * which sets its weight in a multistep integrator's start-up step and its
 * place in a stage integrator's start-up rate solve.  Both fields use the
 * integrator of the system: the same stage, carried rate and endpoint map.
 *
 * The combined rate mass (u_h + z, v + w) is singular whenever the subscale
 * space contains the resolved space on each cell (every (v, -v) is in its
 * kernel): the split of U into u_h and z is fixed by an algebraic equation,
 * and the initial data must satisfy it (declareOverlappingFields).
 *
 * Scope: volume integrals on a fixed (fitted) mesh.  The subscale space, its
 * registration and the choice of beta and L* belong to the formulation.
 */

#include "Forms/FormExpr.h"

#include <vector>

namespace svmp::FE::forms {

/// The data of one dynamic subscale closure.
struct DynamicSubscaleInput {
    FormExpr resolved{};           ///< u_h, the StateField of the resolved field
    FormExpr resolved_test{};      ///< v, the TestField of u_h
    FormExpr subscale{};           ///< z, the StateField of the cell-local subscale (components of u_h)
    FormExpr subscale_test{};      ///< w, the TestField of z
    /// rho: multiplies dt(u_h + z) in the subscale row (not given: 1).  A
    /// scalar, or a matrix; the energy law above needs it symmetric positive
    /// semidefinite, and the formulation's coarse rate term (rho dt(u_h + z), v)
    /// must use the same weight (a different or non-symmetric weight is
    /// accepted but breaks the law).
    FormExpr rate_weight{};
    /// R_s: the strong residual without its rate term, in the resolved unknowns
    /// and data, load included (R = rho dt(u_h) + R_s).  It holds no dt(), no
    /// test function and not the subscale.
    FormExpr spatial_residual{};
    /// L*(v, q, ...): one entry per coarse test field, each linear in that
    /// field's test function only (the primal entry, the constraint entry, ...)
    /// and of the subscale's shape.  No dt(), no subscale.
    std::vector<FormExpr> adjoint{};
    FormExpr damping{};            ///< beta (scalar or matrix), no test function or dt()
};

/// The closure's contributions, each one top-level volume integral.  The
/// coarse rate (rho dt(u_h + z), v) is the formulation's.
struct DynamicSubscaleForms {
    std::vector<FormExpr> coarse_correction{};    ///< (z, L*_c).dx(), in the order of the adjoint entries
    FormExpr subscale_rate{};                     ///< (rho dt(u_h + z), w).dx()
    FormExpr subscale_residual{};                 ///< (R_s, w).dx()
    FormExpr subscale_damping{};                  ///< (beta z, w).dx()

    /// Every contribution in the order above (e.g. as term operators of the
    /// row-wise consistency harness).
    [[nodiscard]] std::vector<FormExpr> terms() const;
    /// Their sum, to be added to the formulation's Galerkin residual (whose
    /// rate term acts on u_h + z).
    [[nodiscard]] FormExpr residual() const;
};

/**
 * @brief The forms of the dynamic subscale closure of @p input
 *
 * Throws std::invalid_argument naming the input when a field symbol is not a
 * field-bound StateField/TestField pair, when the resolved and subscale fields
 * coincide, when R_s, rho or beta hold dt(), a test function or an integral,
 * when R_s or an adjoint entry holds the subscale, or when an adjoint entry
 * does not hold the test function of exactly one coarse field.
 */
[[nodiscard]] DynamicSubscaleForms dynamicSubscaleForms(const DynamicSubscaleInput& input);

} // namespace svmp::FE::forms

#endif // SVMP_FE_FORMS_DYNAMIC_SUBSCALE_H
