/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Analysis/SaddlePointSchurSpectrum.h"

#include "Core/FEException.h"
#include "Math/DenseLinearAlgebra.h"
#include "Systems/ExactAccumulator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <string>

namespace svmp {
namespace FE {
namespace analysis {

namespace {

using Dense = std::vector<Real>;

[[nodiscard]] Real maxAbs(std::span<const Real> a)
{
    Real m = 0.0;
    for (const Real v : a) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

/// C = A^T B for A (r x p), B (r x q), all row-major.
[[nodiscard]] Dense transposeTimes(std::span<const Real> a, std::span<const Real> b,
                                   std::size_t r, std::size_t p, std::size_t q)
{
    Dense c(p * q, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
        for (std::size_t i = 0; i < p; ++i) {
            const Real aki = a[k * p + i];
            if (aki == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < q; ++j) {
                c[i * q + j] += aki * b[k * q + j];
            }
        }
    }
    return c;
}

/// C = A B for A (p x r), B (r x q).
[[nodiscard]] Dense times(std::span<const Real> a, std::span<const Real> b,
                          std::size_t p, std::size_t r, std::size_t q)
{
    Dense c(p * q, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
        for (std::size_t k = 0; k < r; ++k) {
            const Real aik = a[i * r + k];
            if (aik == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < q; ++j) {
                c[i * q + j] += aik * b[k * q + j];
            }
        }
    }
    return c;
}

void symmetrize(Dense& a, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const Real m = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = m;
            a[j * n + i] = m;
        }
    }
}

/// W^T A W for A (n x n), W (n x q).
[[nodiscard]] Dense congruence(std::span<const Real> a, std::span<const Real> w, std::size_t n, std::size_t q)
{
    const Dense aw = times(a, w, n, n, q);
    Dense out = transposeTimes(w, aw, n, q, q);
    symmetrize(out, q);
    return out;
}

/// V f(Lambda) V^T of a symmetric positive definite A; refuses an eigenvalue
/// at or below 64 eps n max|lambda|.
template <class F>
[[nodiscard]] Dense spdFunction(const Dense& a, std::size_t n, F f, const std::string& label)
{
    const auto e = math::dense_symmetric_eigendecomposition(a, n, label);
    const Real largest = std::max(std::abs(e.eigenvalues.front()), std::abs(e.eigenvalues.back()));
    const Real floor = Real(64) * std::numeric_limits<Real>::epsilon() * static_cast<Real>(n) * largest;
    FE_THROW_IF(!(e.eigenvalues.front() > floor), InvalidArgumentException,
                label + ": not positive definite on the gauge quotient (smallest eigenvalue " +
                    std::to_string(e.eigenvalues.front()) + ", largest " + std::to_string(largest) +
                    "); a kernel beyond the supplied gauge?");
    Dense out(n * n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        const Real fk = f(e.eigenvalues[k]);
        for (std::size_t i = 0; i < n; ++i) {
            const Real vik = e.eigenvectors[i * n + k] * fk;
            for (std::size_t j = 0; j < n; ++j) {
                out[i * n + j] += vik * e.eigenvectors[j * n + k];
            }
        }
    }
    symmetrize(out, n);
    return out;
}

/// Orthonormal basis (n x g) of the gauge columns and (n x (n - g)) of their
/// Euclidean complement, by twice-repeated modified Gram-Schmidt.
struct GaugeSplit {
    Dense gauge{};        ///< n x g, orthonormal
    Dense complement{};   ///< n x q, orthonormal, orthogonal to the gauge
    std::size_t g{0};
    std::size_t q{0};
};

[[nodiscard]] GaugeSplit splitGauge(std::span<const Real> z, std::size_t n, std::size_t g)
{
    FE_THROW_IF(z.size() != n * g, InvalidArgumentException, "saddlePointSchurSpectrum: gauge size mismatch");
    FE_THROW_IF(g >= n, InvalidArgumentException, "saddlePointSchurSpectrum: the gauge spans the whole space");
    std::vector<Dense> basis;
    auto orthogonalize = [&](Dense v) -> std::optional<Dense> {
        const Real initial = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), Real(0)));
        if (!(initial > 0.0)) {
            return std::nullopt;
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                const Real c = std::inner_product(v.begin(), v.end(), b.begin(), Real(0));
                for (std::size_t i = 0; i < n; ++i) {
                    v[i] -= c * b[i];
                }
            }
        }
        const Real norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), Real(0)));
        if (!(norm > Real(1e-8) * initial)) {
            return std::nullopt;
        }
        for (auto& x : v) {
            x /= norm;
        }
        return v;
    };
    for (std::size_t c = 0; c < g; ++c) {
        Dense v(n);
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = z[i * g + c];
        }
        auto o = orthogonalize(std::move(v));
        FE_THROW_IF(!o, InvalidArgumentException,
                    "saddlePointSchurSpectrum: the gauge columns are linearly dependent");
        basis.push_back(std::move(*o));
    }
    for (std::size_t e = 0; e < n && basis.size() < n; ++e) {
        Dense v(n, 0.0);
        v[e] = 1.0;
        if (auto o = orthogonalize(std::move(v))) {
            basis.push_back(std::move(*o));
        }
    }
    FE_THROW_IF(basis.size() != n, InvalidArgumentException,
                "saddlePointSchurSpectrum: could not complete the gauge basis");
    GaugeSplit split;
    split.g = g;
    split.q = n - g;
    split.gauge.assign(n * g, 0.0);
    split.complement.assign(n * split.q, 0.0);
    for (std::size_t c = 0; c < n; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
            if (c < g) {
                split.gauge[i * g + c] = basis[c][i];
            } else {
                split.complement[i * split.q + (c - g)] = basis[c][i];
            }
        }
    }
    return split;
}

/// The reference on the quotient: L = lambda_m Kq^{-1} + nu Mq^{-1}, its
/// square root, and what the mean-free representative needs.
struct QuotientReference {
    GaugeSplit split{};
    Dense sqrt_l{};          ///< L^{1/2}, q x q
    Dense l_inverse{};       ///< P on the quotient = L^{-1}, q x q
    Dense gauge_mass{};      ///< M Z (n x g), empty without a mass
    Dense gauge_gram_inv{};  ///< (Z^T M Z)^{-1} (g x g)
    Real gauge_residual{0.0};
};

[[nodiscard]] QuotientReference buildReference(std::span<const Real> schur,
                                               std::size_t n,
                                               const MultiplierReferenceNorm& reference,
                                               const SchurSpectrumOptions& options)
{
    FE_THROW_IF(!(reference.stiffness_weight >= 0.0) || !(reference.mass_weight >= 0.0) ||
                    !(reference.stiffness_weight > 0.0 || reference.mass_weight > 0.0),
                InvalidArgumentException,
                "saddlePointSchurSpectrum: the reference weights must be nonnegative and not both zero");
    const bool use_stiffness = reference.stiffness_weight > 0.0;
    const bool have_stiffness = !reference.stiffness.empty();
    const bool have_mass = !reference.mass.empty();
    FE_THROW_IF(use_stiffness && !have_stiffness, InvalidArgumentException,
                "saddlePointSchurSpectrum: a stiffness weight needs the multiplier stiffness");
    FE_THROW_IF(have_stiffness && reference.stiffness.size() != n * n, InvalidArgumentException,
                "saddlePointSchurSpectrum: multiplier stiffness size mismatch");
    FE_THROW_IF(reference.mass_weight > 0.0 && !have_mass, InvalidArgumentException,
                "saddlePointSchurSpectrum: a mass weight needs the multiplier mass");
    FE_THROW_IF(have_mass && reference.mass.size() != n * n, InvalidArgumentException,
                "saddlePointSchurSpectrum: multiplier mass size mismatch");

    QuotientReference out;
    const std::size_t g = options.gauge_count;
    if (g > 0) {
        out.split = splitGauge(options.gauge, n, g);
    } else {
        out.split.q = n;
        out.split.complement.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            out.split.complement[i * n + i] = 1.0;
        }
    }
    const std::size_t q = out.split.q;
    const auto& w = out.split.complement;
    const auto& z = out.split.gauge;

    // Only the true gauge: it must lie in the kernel of S and of K_p.
    auto kernelResidual = [&](std::span<const Real> a) {
        const Real scale = maxAbs(a);
        Real worst = 0.0;
        if (!(scale > 0.0)) {
            return worst;
        }
        const Dense az = times(a, z, n, n, g);
        for (const Real v : az) {
            worst = std::max(worst, std::abs(v) / scale);
        }
        return worst;
    };
    // A spurious mode of S is in its kernel too; the stiffness, whose kernel is
    // the gauge, tells them apart.  It is required (at any weight, zero for a
    // mass-only reference) whenever a gauge is removed.
    if (g > 0) {
        FE_THROW_IF(!have_stiffness, InvalidArgumentException,
                    "saddlePointSchurSpectrum: removing a gauge needs the multiplier stiffness to check it against "
                    "(supply K_p, with a zero weight for a mass-only reference)");
        out.gauge_residual = kernelResidual(schur);
        out.gauge_residual = std::max(out.gauge_residual, kernelResidual(reference.stiffness));
        FE_THROW_IF(out.gauge_residual > options.gauge_tolerance, InvalidArgumentException,
                    "saddlePointSchurSpectrum: the supplied gauge is not in the kernel of the Schur operator "
                    "and the multiplier stiffness (relative residual " +
                        std::to_string(out.gauge_residual) + ")");
    }

    Dense l(q * q, 0.0);
    if (use_stiffness) {
        Dense kq = congruence(reference.stiffness, w, n, q);
        const Real lambda_m = reference.stiffness_weight;
        const Dense kinv = spdFunction(kq, q, [](Real v) { return Real(1) / v; },
                                       "saddlePointSchurSpectrum: multiplier stiffness");
        for (std::size_t i = 0; i < q * q; ++i) {
            l[i] += lambda_m * kinv[i];
        }
    }
    if (have_mass) {
        // Quotient mass: Mq = W^T M W - (W^T M Z)(Z^T M Z)^{-1}(Z^T M W).
        Dense mq = congruence(reference.mass, w, n, q);
        if (g > 0) {
            out.gauge_mass = times(reference.mass, z, n, n, g);
            Dense gram = transposeTimes(z, out.gauge_mass, n, g, g);
            symmetrize(gram, g);
            out.gauge_gram_inv = spdFunction(gram, g, [](Real v) { return Real(1) / v; },
                                             "saddlePointSchurSpectrum: gauge mass");
            const Dense wmz = transposeTimes(w, out.gauge_mass, n, q, g);
            const Dense t = times(wmz, out.gauge_gram_inv, q, g, g);
            for (std::size_t i = 0; i < q; ++i) {
                for (std::size_t j = 0; j < q; ++j) {
                    Real s = 0.0;
                    for (std::size_t a = 0; a < g; ++a) {
                        s += t[i * g + a] * wmz[j * g + a];
                    }
                    mq[i * q + j] -= s;
                }
            }
            symmetrize(mq, q);
        }
        if (reference.mass_weight > 0.0) {
            const Dense minv = spdFunction(mq, q, [](Real v) { return Real(1) / v; },
                                           "saddlePointSchurSpectrum: multiplier mass");
            for (std::size_t i = 0; i < q * q; ++i) {
                l[i] += reference.mass_weight * minv[i];
            }
        }
    }
    symmetrize(l, q);
    out.sqrt_l = spdFunction(l, q, [](Real v) { return std::sqrt(v); }, "saddlePointSchurSpectrum: reference");
    out.l_inverse = spdFunction(l, q, [](Real v) { return Real(1) / v; }, "saddlePointSchurSpectrum: reference");
    return out;
}

/// The mass-mean-free representative of W xi, max-norm one, positive largest entry.
[[nodiscard]] Dense representative(const QuotientReference& ref, std::span<const Real> xi, std::size_t n)
{
    const std::size_t q = ref.split.q;
    const std::size_t g = ref.split.g;
    Dense x = times(ref.split.complement, xi, n, q, 1);
    if (g > 0 && !ref.gauge_mass.empty()) {
        // x <- x - Z (Z^T M Z)^{-1} (M Z)^T x
        const Dense zmx = transposeTimes(ref.gauge_mass, x, n, g, 1);
        const Dense c = times(ref.gauge_gram_inv, zmx, g, g, 1);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t a = 0; a < g; ++a) {
                x[i] -= ref.split.gauge[i * g + a] * c[a];
            }
        }
    }
    std::size_t at = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (std::abs(x[i]) > std::abs(x[at])) {
            at = i;
        }
    }
    const Real scale = x[at];
    if (scale != 0.0) {
        for (auto& v : x) {
            v /= scale;
        }
    }
    return x;
}

} // namespace

std::vector<Real> multiplierSchurComplement(const SaddlePointBlocks& blocks)
{
    const std::size_t m = blocks.primal_size;
    const std::size_t n = blocks.multiplier_size;
    FE_THROW_IF(m == 0 || n == 0, InvalidArgumentException, "multiplierSchurComplement: empty blocks");
    FE_THROW_IF(blocks.primal_operator.size() != m * m || blocks.constraint.size() != n * m,
                InvalidArgumentException, "multiplierSchurComplement: block size mismatch");
    FE_THROW_IF(!blocks.multiplier_block.empty() && blocks.multiplier_block.size() != n * n,
                InvalidArgumentException, "multiplierSchurComplement: multiplier block size mismatch");

    auto asymmetry = [](std::span<const Real> a, std::size_t size) {
        Real worst = 0.0;
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = i + 1; j < size; ++j) {
                worst = std::max(worst, std::abs(a[i * size + j] - a[j * size + i]));
            }
        }
        const Real scale = maxAbs(a);
        return scale > 0.0 ? worst / scale : Real(0);
    };
    FE_THROW_IF(asymmetry(blocks.primal_operator, m) > 1e-10, InvalidArgumentException,
                "multiplierSchurComplement: the primal operator must be symmetric (a symmetric stage operator)");
    FE_THROW_IF(!blocks.multiplier_block.empty() && asymmetry(blocks.multiplier_block, n) > 1e-10,
                InvalidArgumentException, "multiplierSchurComplement: the multiplier block must be symmetric");

    const auto lu = math::factor_dense_matrix(Dense(blocks.primal_operator.begin(), blocks.primal_operator.end()), m,
                                              "multiplierSchurComplement: primal operator");
    // X = H^{-1} B^T (m x n, row-major: the solver's multi-right-hand-side layout).
    Dense x(m * n);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t k = 0; k < m; ++k) {
            x[k * n + r] = blocks.constraint[r * m + k];
        }
    }
    lu.solve_in_place(x, n);
    Dense s(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < m; ++k) {
            const Real bik = blocks.constraint[i * m + k];
            if (bik == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < n; ++j) {
                s[i * n + j] += bik * x[k * n + j];
            }
        }
    }
    if (!blocks.multiplier_block.empty()) {
        for (std::size_t i = 0; i < n * n; ++i) {
            s[i] += blocks.multiplier_block[i];
        }
    }
    symmetrize(s, n);
    return s;
}

SchurSpectrumReport multiplierSchurSpectrum(std::span<const Real> schur,
                                            std::size_t n,
                                            const MultiplierReferenceNorm& reference,
                                            const SchurSpectrumOptions& options)
{
    FE_THROW_IF(n == 0 || schur.size() != n * n, InvalidArgumentException,
                "multiplierSchurSpectrum: Schur operator size mismatch");
    SchurSpectrumReport report;
    report.multiplier_size = n;
    report.gauge_count = options.gauge_count;

    Dense s(schur.begin(), schur.end());
    const Real s_scale = maxAbs(s);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            report.schur_asymmetry = std::max(report.schur_asymmetry, std::abs(s[i * n + j] - s[j * n + i]));
        }
    }
    if (s_scale > 0.0) {
        report.schur_asymmetry /= s_scale;
    }
    symmetrize(s, n);

    const auto ref = buildReference(s, n, reference, options);
    report.gauge_residual = ref.gauge_residual;
    const std::size_t q = ref.split.q;
    report.quotient_size = q;

    // C = L^{1/2} (W^T S W) L^{1/2}; theta(C) = theta(S xi = theta P xi).
    const Dense sq = congruence(s, ref.split.complement, n, q);
    Dense c = times(times(ref.sqrt_l, sq, q, q, q), ref.sqrt_l, q, q, q);
    symmetrize(c, q);
    const auto e = math::dense_symmetric_eigendecomposition(c, q, "multiplierSchurSpectrum: normalized Schur");
    report.eigenvalues = e.eigenvalues;
    report.largest_eigenvalue = e.eigenvalues.back();
    const Real threshold = options.near_null_tolerance * std::max(report.largest_eigenvalue, Real(0));
    for (const Real v : e.eigenvalues) {
        if (v <= threshold) {
            ++report.near_null_count;
        }
    }
    const std::size_t modes = std::min(options.mode_count, q);
    for (std::size_t k = 0; k < modes; ++k) {
        Dense y(q);
        for (std::size_t i = 0; i < q; ++i) {
            y[i] = e.eigenvectors[i * q + k];
        }
        const Dense xi = times(ref.sqrt_l, y, q, q, 1);
        report.weakest_modes.push_back(SchurMode{.value = e.eigenvalues[k], .multiplier = representative(ref, xi, n)});
    }
    return report;
}

SchurSpectrumReport saddlePointSchurSpectrum(const SaddlePointBlocks& blocks,
                                             const MultiplierReferenceNorm& reference,
                                             const SchurSpectrumOptions& options)
{
    const auto s = multiplierSchurComplement(blocks);
    return multiplierSchurSpectrum(s, blocks.multiplier_size, reference, options);
}

Real multiplierSchurRatio(std::span<const Real> schur,
                          std::size_t n,
                          const MultiplierReferenceNorm& reference,
                          const SchurSpectrumOptions& options,
                          std::span<const Real> multiplier)
{
    FE_THROW_IF(n == 0 || schur.size() != n * n || multiplier.size() != n, InvalidArgumentException,
                "multiplierSchurRatio: size mismatch");
    Dense s(schur.begin(), schur.end());
    symmetrize(s, n);
    const auto ref = buildReference(s, n, reference, options);
    const std::size_t q = ref.split.q;
    const Dense xi = transposeTimes(ref.split.complement, multiplier, n, q, 1);
    const Dense sq = congruence(s, ref.split.complement, n, q);
    const Dense sxi = times(sq, xi, q, q, 1);
    const Dense pxi = times(ref.l_inverse, xi, q, q, 1);
    systems::ExactAccumulator num;
    systems::ExactAccumulator den;
    for (std::size_t i = 0; i < q; ++i) {
        num.addProduct(xi[i], sxi[i]);
        den.addProduct(xi[i], pxi[i]);
    }
    const Real denominator = den.value();
    FE_THROW_IF(!(denominator > 0.0), InvalidArgumentException,
                "multiplierSchurRatio: the multiplier vector lies in the gauge");
    return num.value() / denominator;
}

} // namespace analysis
} // namespace FE
} // namespace svmp
