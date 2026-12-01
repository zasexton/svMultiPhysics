/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_ANALYSIS_SADDLE_POINT_SCHUR_SPECTRUM_H
#define SVMP_FE_ANALYSIS_SADDLE_POINT_SCHUR_SPECTRUM_H

/**
 * @file SaddlePointSchurSpectrum.h
 * @brief Gauge-quotient spectrum of the multiplier Schur complement of a constrained system
 *
 * For assembled blocks of a constrained (saddle-point) system
 *
 *     [ H   B^T ] [x]   [f]
 *     [ B   -C  ] [p] = [g]
 *
 * with a symmetric positive definite primal operator H (a mass, or the
 * transient operator of a stage), a constraint block B and a symmetric
 * positive semidefinite multiplier block C, the multiplier Schur complement is
 * S = B H^{-1} B^T + C.  Its weak modes are measured against the reference
 *
 *     P = (lambda_m K_p^{-1} + nu M_p^{-1})^{-1}
 *
 * built from a multiplier stiffness K_p and mass M_p with caller scalars
 * lambda_m, nu >= 0 (not both zero): lambda_m = 1, nu = 0 compares S with K_p
 * (e.g. B M^{-1} B^T against K_p); a transient operator H = rho lambda M + mu K
 * takes lambda_m = rho lambda, nu = mu (both limits of S then give ratios of
 * order one).
 *
 * Only the true gauge is removed: the caller supplies its basis Z (e.g. the
 * constant multiplier), which must lie in the kernel of S and of K_p (checked;
 * a spurious mode of S is in ker S as well, but not in ker K_p).  K_p must
 * therefore be supplied whenever a gauge is, also for a mass-only reference
 * (lambda_m = 0), where it serves only this check.
 * The spectrum is computed on the quotient space by Z: S and K_p restricted to
 * the Euclidean complement of Z, and M_p replaced by its quotient form
 * min_c (x + Z c)^T M_p (x + Z c).  Every remaining eigenvalue theta of
 * S xi = theta P xi is reported; modes with theta <= near_null_tolerance *
 * theta_max are near-null (a spurious multiplier mode beyond the gauge).
 * Mode vectors are returned as the M_p-mean-free representative, scaled to
 * max-norm one with a positive largest entry.
 *
 * Dense, backend-independent (math::dense_symmetric_eigendecomposition):
 * O(n^3) time and O(n^2) memory in the multiplier count n and an LU of the
 * primal operator (O(m^3)); intended for model systems up to about 2000
 * multipliers and a few thousand primal unknowns.
 */

#include "Core/Types.h"

#include <cstddef>
#include <span>
#include <vector>

namespace svmp {
namespace FE {
namespace analysis {

/// Dense row-major blocks of [[H, B^T], [B, -C]].
struct SaddlePointBlocks {
    std::size_t primal_size{0};
    std::size_t multiplier_size{0};
    std::span<const Real> primal_operator{};    ///< H, primal_size x primal_size, SPD
    std::span<const Real> constraint{};         ///< B, multiplier_size x primal_size
    std::span<const Real> multiplier_block{};   ///< C, multiplier_size^2 (empty: zero)
};

/// The reference P = (lambda_m K_p^{-1} + nu M_p^{-1})^{-1} on the gauge quotient.
struct MultiplierReferenceNorm {
    std::span<const Real> stiffness{};   ///< K_p, n x n, symmetric PSD with kernel = gauge; required with a gauge
    std::span<const Real> mass{};        ///< M_p, n x n, SPD
    Real stiffness_weight{1.0};          ///< lambda_m
    Real mass_weight{0.0};               ///< nu
};

struct SchurSpectrumOptions {
    std::span<const Real> gauge{};       ///< Z, n x gauge_count row-major (empty: no gauge)
    std::size_t gauge_count{0};
    std::size_t mode_count{4};           ///< weakest modes returned with vectors
    Real near_null_tolerance{1e-10};     ///< relative to the largest eigenvalue
    Real gauge_tolerance{1e-10};         ///< |S z|, |K_p z| relative to |S|, |K_p| for unit z
};

struct SchurMode {
    Real value{0.0};
    std::vector<Real> multiplier{};
};

struct SchurSpectrumReport {
    std::size_t multiplier_size{0};
    std::size_t gauge_count{0};
    std::size_t quotient_size{0};
    std::vector<Real> eigenvalues{};          ///< ascending, quotient_size values
    std::vector<SchurMode> weakest_modes{};
    std::size_t near_null_count{0};
    Real largest_eigenvalue{0.0};
    Real gauge_residual{0.0};                 ///< max relative |S z| and |K_p z| over the gauge
    Real schur_asymmetry{0.0};                ///< max |S - S^T| / max |S| before symmetrization
};

/// S = B H^{-1} B^T + C (dense, multiplier_size^2, symmetrized).
[[nodiscard]] std::vector<Real> multiplierSchurComplement(const SaddlePointBlocks& blocks);

/// The gauge-quotient spectrum of S = B H^{-1} B^T + C against the reference.
[[nodiscard]] SchurSpectrumReport saddlePointSchurSpectrum(const SaddlePointBlocks& blocks,
                                                           const MultiplierReferenceNorm& reference,
                                                           const SchurSpectrumOptions& options);

/// The same spectrum for an already formed symmetric S (n x n).
[[nodiscard]] SchurSpectrumReport multiplierSchurSpectrum(std::span<const Real> schur,
                                                          std::size_t n,
                                                          const MultiplierReferenceNorm& reference,
                                                          const SchurSpectrumOptions& options);

/// theta = x^T S x / x^T P x of one multiplier vector on the gauge quotient
/// (e.g. the ratio of a known mode).
[[nodiscard]] Real multiplierSchurRatio(std::span<const Real> schur,
                                        std::size_t n,
                                        const MultiplierReferenceNorm& reference,
                                        const SchurSpectrumOptions& options,
                                        std::span<const Real> multiplier);

} // namespace analysis
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_ANALYSIS_SADDLE_POINT_SCHUR_SPECTRUM_H
