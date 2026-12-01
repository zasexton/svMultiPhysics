/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// Known spectra of the multiplier Schur complement on a periodic uniform
// N x N grid of squares (h = 1/N), with blocks assembled here from the
// Lagrange bases: a vector primal field (Q1 or Q2), a scalar Q1 multiplier,
// the constraint (q, div v), the multiplier stiffness K_p and mass M_p.
//  - equal-order Q1-Q1: three spurious null modes beyond the constant gauge,
//    the nodal checkerboard and the two stripes;
//  - Q2-Q1: none;
//  - Q1-Q1 with H = lambda M + mu K and C = eps K_p: the checkerboard has
//    the ratio eps (lambda + mu kappa/m), kappa = 8/3, m = h^2/9 (B^T q_cb = 0),
//    the stripes eps (lambda + 12 mu / h^2), the smallest.

#include <gtest/gtest.h>

#include "Analysis/SaddlePointSchurSpectrum.h"
#include "Basis/LagrangeBasis.h"
#include "Core/FEException.h"
#include "Math/DenseLinearAlgebra.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <vector>

namespace svmp::FE::analysis::test {

namespace {

/// Dense blocks of the periodic model.
struct PeriodicSaddlePoint {
    int cells{4};
    Real h{0.25};
    std::size_t n_primal{0};
    std::size_t n_mult{0};
    std::vector<Real> primal_mass, primal_stiffness;   // vector field, n_primal^2
    std::vector<Real> constraint;                      // n_mult x n_primal
    std::vector<Real> mult_stiffness, mult_mass;       // n_mult^2
    std::vector<Real> checkerboard;                    // nodal (-1)^(i+j)
    std::vector<Real> stripe_x, stripe_y;              // nodal (-1)^i, (-1)^j
};

/// A Lagrange space of order p on the periodic grid: local node -> lattice offset.
struct PeriodicSpace {
    int order{1};
    int cells{4};
    basis::LagrangeBasis basis;
    std::vector<std::array<int, 2>> offset;

    PeriodicSpace(int p, int n) : order(p), cells(n), basis(p == 1 ? ElementType::Quad4 : ElementType::Quad9, p)
    {
        for (const auto& node : basis.nodes()) {
            offset.push_back({static_cast<int>(std::lround((node[0] + 1.0) * 0.5 * p)),
                              static_cast<int>(std::lround((node[1] + 1.0) * 0.5 * p))});
        }
    }
    [[nodiscard]] int axis() const { return order * cells; }
    [[nodiscard]] std::size_t size() const { return static_cast<std::size_t>(axis() * axis()); }
    [[nodiscard]] std::size_t global(int ci, int cj, std::size_t local) const
    {
        const int i = (ci * order + offset[local][0]) % axis();
        const int j = (cj * order + offset[local][1]) % axis();
        return static_cast<std::size_t>(i + axis() * j);
    }
};

[[nodiscard]] PeriodicSaddlePoint assemble(int primal_order, int cells)
{
    PeriodicSaddlePoint out;
    out.cells = cells;
    out.h = 1.0 / cells;
    const PeriodicSpace v(primal_order, cells);
    const PeriodicSpace q(1, cells);
    const std::size_t nv = v.size();
    const std::size_t nq = q.size();
    out.n_primal = 2 * nv;
    out.n_mult = nq;
    out.primal_mass.assign(out.n_primal * out.n_primal, 0.0);
    out.primal_stiffness.assign(out.n_primal * out.n_primal, 0.0);
    out.constraint.assign(nq * out.n_primal, 0.0);
    out.mult_stiffness.assign(nq * nq, 0.0);
    out.mult_mass.assign(nq * nq, 0.0);

    // 3-point Gauss in each direction (exact for these polynomial integrands).
    const std::array<Real, 3> gp{-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
    const std::array<Real, 3> gw{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
    const Real jac = 0.5 * out.h;   // x = x_c + h (xi + 1) / 2
    std::vector<Real> vv, qv;
    std::vector<basis::Gradient> vg, qg;
    for (int cj = 0; cj < cells; ++cj) {
        for (int ci = 0; ci < cells; ++ci) {
            for (std::size_t a = 0; a < 3; ++a) {
                for (std::size_t b = 0; b < 3; ++b) {
                    const math::Vector<Real, 3> xi{gp[a], gp[b], 0.0};
                    const Real w = gw[a] * gw[b] * jac * jac;
                    v.basis.evaluate_values(xi, vv);
                    v.basis.evaluate_gradients(xi, vg);
                    q.basis.evaluate_values(xi, qv);
                    q.basis.evaluate_gradients(xi, qg);
                    for (std::size_t r = 0; r < vv.size(); ++r) {
                        const auto gr = v.global(ci, cj, r);
                        for (std::size_t s = 0; s < vv.size(); ++s) {
                            const auto gs = v.global(ci, cj, s);
                            const Real m = w * vv[r] * vv[s];
                            const Real k = w * (vg[r][0] * vg[s][0] + vg[r][1] * vg[s][1]) / (jac * jac);
                            for (std::size_t c = 0; c < 2; ++c) {
                                out.primal_mass[(c * nv + gr) * out.n_primal + c * nv + gs] += m;
                                out.primal_stiffness[(c * nv + gr) * out.n_primal + c * nv + gs] += k;
                            }
                        }
                    }
                    for (std::size_t i = 0; i < qv.size(); ++i) {
                        const auto gi = q.global(ci, cj, i);
                        for (std::size_t s = 0; s < vv.size(); ++s) {
                            const auto gs = v.global(ci, cj, s);
                            for (std::size_t c = 0; c < 2; ++c) {
                                out.constraint[gi * out.n_primal + c * nv + gs] += w * qv[i] * vg[s][c] / jac;
                            }
                        }
                        for (std::size_t j = 0; j < qv.size(); ++j) {
                            const auto gj = q.global(ci, cj, j);
                            out.mult_mass[gi * nq + gj] += w * qv[i] * qv[j];
                            out.mult_stiffness[gi * nq + gj] +=
                                w * (qg[i][0] * qg[j][0] + qg[i][1] * qg[j][1]) / (jac * jac);
                        }
                    }
                }
            }
        }
    }
    out.checkerboard.resize(nq);
    out.stripe_x.resize(nq);
    out.stripe_y.resize(nq);
    for (int j = 0; j < q.axis(); ++j) {
        for (int i = 0; i < q.axis(); ++i) {
            const auto at = static_cast<std::size_t>(i + q.axis() * j);
            out.checkerboard[at] = ((i + j) % 2 == 0) ? 1.0 : -1.0;
            out.stripe_x[at] = (i % 2 == 0) ? 1.0 : -1.0;
            out.stripe_y[at] = (j % 2 == 0) ? 1.0 : -1.0;
        }
    }
    return out;
}

[[nodiscard]] std::vector<Real> combine(const std::vector<Real>& a, Real sa, const std::vector<Real>& b, Real sb)
{
    std::vector<Real> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = sa * a[i] + sb * b[i];
    }
    return out;
}

/// max_i |x_i - s y_i| with s = +-1 chosen to match (both max-norm one).
[[nodiscard]] Real distanceUpToSign(const std::vector<Real>& x, const std::vector<Real>& y)
{
    Real plus = 0.0, minus = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        plus = std::max(plus, std::abs(x[i] - y[i]));
        minus = std::max(minus, std::abs(x[i] + y[i]));
    }
    return std::min(plus, minus);
}

/// max_i |x - P x|_i / max_i |x_i|, P the orthogonal projector onto the span
/// of the mutually orthogonal @p basis.
[[nodiscard]] Real outsideSpan(const std::vector<Real>& x, const std::vector<const std::vector<Real>*>& basis)
{
    std::vector<Real> r(x);
    for (const auto* b : basis) {
        Real xb = 0.0, bb = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            xb += x[i] * (*b)[i];
            bb += (*b)[i] * (*b)[i];
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            r[i] -= xb / bb * (*b)[i];
        }
    }
    Real rmax = 0.0, xmax = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        rmax = std::max(rmax, std::abs(r[i]));
        xmax = std::max(xmax, std::abs(x[i]));
    }
    return rmax / xmax;
}

/// Q1-Q1 on a graded 4 x 4 grid of [0,1]^2 with a Dirichlet vector field
/// (interior nodes only) and a multiplier on every node: there the multiplier
/// mass does not map the constant to a multiple of itself, so the quotient
/// form of the mass matters.
struct GradedDirichletSaddlePoint {
    std::size_t n_primal{0};
    std::size_t n_mult{0};
    std::vector<Real> primal_mass, primal_stiffness, constraint, mult_stiffness, mult_mass;
};

[[nodiscard]] GradedDirichletSaddlePoint assembleGradedDirichlet()
{
    const std::array<Real, 5> xs{0.0, 0.1, 0.35, 0.6, 1.0};
    const std::array<Real, 5> ys{0.0, 0.2, 0.3, 0.7, 1.0};
    constexpr std::size_t axis = 5;
    const basis::LagrangeBasis q1(ElementType::Quad4, 1);
    std::vector<std::array<std::size_t, 2>> offset;
    for (const auto& node : q1.nodes()) {
        offset.push_back({node[0] > 0.0 ? 1u : 0u, node[1] > 0.0 ? 1u : 0u});
    }
    std::vector<long> interior(axis * axis, -1);
    std::size_t n_interior = 0;
    for (std::size_t j = 1; j + 1 < axis; ++j) {
        for (std::size_t i = 1; i + 1 < axis; ++i) {
            interior[i + axis * j] = static_cast<long>(n_interior++);
        }
    }
    GradedDirichletSaddlePoint out;
    out.n_primal = 2 * n_interior;
    out.n_mult = axis * axis;
    const std::size_t np = out.n_primal, nm = out.n_mult;
    out.primal_mass.assign(np * np, 0.0);
    out.primal_stiffness.assign(np * np, 0.0);
    out.constraint.assign(nm * np, 0.0);
    out.mult_stiffness.assign(nm * nm, 0.0);
    out.mult_mass.assign(nm * nm, 0.0);
    const std::array<Real, 3> gp{-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
    const std::array<Real, 3> gw{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
    std::vector<Real> values;
    std::vector<basis::Gradient> gradients;
    for (std::size_t cj = 0; cj + 1 < axis; ++cj) {
        for (std::size_t ci = 0; ci + 1 < axis; ++ci) {
            const Real hx = xs[ci + 1] - xs[ci];
            const Real hy = ys[cj + 1] - ys[cj];
            for (std::size_t a = 0; a < 3; ++a) {
                for (std::size_t b = 0; b < 3; ++b) {
                    const math::Vector<Real, 3> xi{gp[a], gp[b], 0.0};
                    const Real w = gw[a] * gw[b] * 0.25 * hx * hy;
                    q1.evaluate_values(xi, values);
                    q1.evaluate_gradients(xi, gradients);
                    for (std::size_t r = 0; r < 4; ++r) {
                        const std::size_t gr = (ci + offset[r][0]) + axis * (cj + offset[r][1]);
                        const Real rx = gradients[r][0] * 2.0 / hx, ry = gradients[r][1] * 2.0 / hy;
                        for (std::size_t c = 0; c < 4; ++c) {
                            const std::size_t gc = (ci + offset[c][0]) + axis * (cj + offset[c][1]);
                            const Real cx = gradients[c][0] * 2.0 / hx, cy = gradients[c][1] * 2.0 / hy;
                            out.mult_mass[gr * nm + gc] += w * values[r] * values[c];
                            out.mult_stiffness[gr * nm + gc] += w * (rx * cx + ry * cy);
                            if (interior[gr] >= 0 && interior[gc] >= 0) {
                                for (std::size_t comp = 0; comp < 2; ++comp) {
                                    const auto I = comp * n_interior + static_cast<std::size_t>(interior[gr]);
                                    const auto J = comp * n_interior + static_cast<std::size_t>(interior[gc]);
                                    out.primal_mass[I * np + J] += w * values[r] * values[c];
                                    out.primal_stiffness[I * np + J] += w * (rx * cx + ry * cy);
                                }
                            }
                            if (interior[gc] >= 0) {   // (q_r, div v_c)
                                const auto J = static_cast<std::size_t>(interior[gc]);
                                out.constraint[gr * np + J] += w * values[r] * cx;
                                out.constraint[gr * np + n_interior + J] += w * values[r] * cy;
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

/// The spectrum of S xi = theta (lambda K^{-1} + nu M^{-1})^{-1} xi on the
/// quotient by the constant, computed independently of the utility: S from an
/// explicit inverse of H, coordinates of the M-orthogonal complement of the
/// constant (e_i minus its M-mean, i < n - 1: there the quotient mass is the
/// plain mass), and explicit LU inverses of the reduced K and M.
[[nodiscard]] std::vector<Real> independentSpectrum(const GradedDirichletSaddlePoint& m,
                                                    const std::vector<Real>& h,
                                                    const std::vector<Real>& c,
                                                    Real lambda, Real nu)
{
    const std::size_t np = m.n_primal, n = m.n_mult, q = n - 1;
    const auto h_inv = math::invert_dense_matrix(h, np, "H");
    std::vector<Real> s(c);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            long double sum = 0.0L;
            for (std::size_t a = 0; a < np; ++a) {
                long double t = 0.0L;
                for (std::size_t b = 0; b < np; ++b) {
                    t += static_cast<long double>(h_inv[a * np + b]) * m.constraint[j * np + b];
                }
                sum += static_cast<long double>(m.constraint[i * np + a]) * t;
            }
            s[i * n + j] += static_cast<Real>(sum);
        }
    }
    Real ones_mass = 0.0;
    std::vector<Real> mass_of_unit(n, 0.0);   // (1^T M)_i
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            mass_of_unit[j] += m.mult_mass[i * n + j];
        }
    }
    for (const Real v : mass_of_unit) ones_mass += v;
    std::vector<Real> basis(n * q);   // column k: e_k - 1 (1^T M e_k) / (1^T M 1)
    for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            basis[i * q + k] = (i == k ? 1.0 : 0.0) - mass_of_unit[k] / ones_mass;
        }
    }
    auto reduce = [&](const std::vector<Real>& a) {
        std::vector<Real> out(q * q, 0.0);
        for (std::size_t r = 0; r < q; ++r) {
            for (std::size_t t = 0; t < q; ++t) {
                long double sum = 0.0L;
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t j = 0; j < n; ++j) {
                        sum += static_cast<long double>(basis[i * q + r]) * a[i * n + j] * basis[j * q + t];
                    }
                }
                out[r * q + t] = static_cast<Real>(sum);
            }
        }
        for (std::size_t r = 0; r < q; ++r)
            for (std::size_t t = r + 1; t < q; ++t) out[r * q + t] = out[t * q + r] = 0.5 * (out[r * q + t] + out[t * q + r]);
        return out;
    };
    const auto sv = reduce(s);
    const auto kinv = math::invert_dense_matrix(reduce(m.mult_stiffness), q, "reduced K");
    const auto minv = math::invert_dense_matrix(reduce(m.mult_mass), q, "reduced M");
    std::vector<Real> l(q * q);
    for (std::size_t i = 0; i < q * q; ++i) l[i] = lambda * kinv[i] + nu * minv[i];
    for (std::size_t r = 0; r < q; ++r)
        for (std::size_t t = r + 1; t < q; ++t) l[r * q + t] = l[t * q + r] = 0.5 * (l[r * q + t] + l[t * q + r]);
    // theta = eig(L S_V) = eig(R^T S_V R), L = R R^T with R = U D^{1/2}.
    const auto le = math::dense_symmetric_eigendecomposition(l, q, "L");
    std::vector<Real> r(q * q);
    for (std::size_t i = 0; i < q; ++i)
        for (std::size_t k = 0; k < q; ++k) r[i * q + k] = le.eigenvectors[i * q + k] * std::sqrt(le.eigenvalues[k]);
    std::vector<Real> cr(q * q, 0.0);
    for (std::size_t a = 0; a < q; ++a)
        for (std::size_t b = 0; b < q; ++b) {
            long double sum = 0.0L;
            for (std::size_t i = 0; i < q; ++i)
                for (std::size_t j = 0; j < q; ++j)
                    sum += static_cast<long double>(r[i * q + a]) * sv[i * q + j] * r[j * q + b];
            cr[a * q + b] = static_cast<Real>(sum);
        }
    for (std::size_t a = 0; a < q; ++a)
        for (std::size_t b = a + 1; b < q; ++b) cr[a * q + b] = cr[b * q + a] = 0.5 * (cr[a * q + b] + cr[b * q + a]);
    return math::dense_symmetric_eigendecomposition(cr, q, "independent").eigenvalues;
}

void printSpectrum(const char* label, const SchurSpectrumReport& r)
{
    std::printf("[schur] %s n=%zu quotient=%zu near-null=%zu min=%.6e next=%.6e max=%.6e gauge-res=%.2e asym=%.2e\n",
                label, r.multiplier_size, r.quotient_size, r.near_null_count, r.eigenvalues.front(),
                r.eigenvalues.size() > 1 ? r.eigenvalues[1] : 0.0, r.largest_eigenvalue, r.gauge_residual,
                r.schur_asymmetry);
}

} // namespace

// The periodic Q1-Q1 constraint has the symbol i sin(theta_1)(4 + 2 cos theta_2)/6
// in x (and its transpose in y): B^T q = 0 for the Fourier modes theta in
// {0, pi}^2, the constant gauge, the checkerboard and the two stripes.
TEST(SaddlePointSchurSpectrum, EqualOrderQ1Q1HasCheckerboardAndStripeKernelModes)
{
    const auto m = assemble(1, 4);
    const std::vector<Real> ones(m.n_mult, 1.0);
    SaddlePointBlocks blocks{.primal_size = m.n_primal, .multiplier_size = m.n_mult,
                             .primal_operator = m.primal_mass, .constraint = m.constraint};
    MultiplierReferenceNorm reference{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                      .stiffness_weight = 1.0, .mass_weight = 0.0};
    SchurSpectrumOptions options{.gauge = ones, .gauge_count = 1, .mode_count = 4};
    const auto report = saddlePointSchurSpectrum(blocks, reference, options);
    printSpectrum("Q1Q1 BM^-1B^T vs K_p", report);
    EXPECT_EQ(report.quotient_size, m.n_mult - 1);
    EXPECT_EQ(report.near_null_count, 3u);
    const std::vector<const std::vector<Real>*> odd_even{&m.checkerboard, &m.stripe_x, &m.stripe_y};
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_LE(report.weakest_modes[k].value, 1e-12 * report.largest_eigenvalue);
        EXPECT_LE(outsideSpan(report.weakest_modes[k].multiplier, odd_even), 1e-8) << "mode " << k;
    }
    EXPECT_GT(report.weakest_modes[3].value, 1e-3);
    const auto schur = multiplierSchurComplement(blocks);
    EXPECT_LE(multiplierSchurRatio(schur, m.n_mult, reference, options, m.checkerboard),
              1e-12 * report.largest_eigenvalue);
    EXPECT_LE(report.gauge_residual, 1e-13);
}

TEST(SaddlePointSchurSpectrum, TaylorHoodQ2Q1HasNoSpuriousMode)
{
    const auto m = assemble(2, 4);
    const std::vector<Real> ones(m.n_mult, 1.0);
    SaddlePointBlocks blocks{.primal_size = m.n_primal, .multiplier_size = m.n_mult,
                             .primal_operator = m.primal_mass, .constraint = m.constraint};
    MultiplierReferenceNorm reference{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                      .stiffness_weight = 1.0, .mass_weight = 0.0};
    const auto report = saddlePointSchurSpectrum(blocks, reference, {.gauge = ones, .gauge_count = 1});
    printSpectrum("Q2Q1 BM^-1B^T vs K_p", report);
    EXPECT_EQ(report.near_null_count, 0u);
    EXPECT_GE(report.eigenvalues.front(), 0.05);

    // Negative controls on the same blocks.
    const auto schur = multiplierSchurComplement(blocks);
    // (1) No gauge removal, mass-only reference: the constant shows as a null mode.
    MultiplierReferenceNorm mass_only{.mass = m.mult_mass, .stiffness_weight = 0.0, .mass_weight = 1.0};
    const auto no_gauge = multiplierSchurSpectrum(schur, m.n_mult, mass_only, {});
    printSpectrum("Q2Q1 no gauge removal", no_gauge);
    EXPECT_EQ(no_gauge.near_null_count, 1u);
    // Removing the gauge needs K_p to check it against (here at weight zero).
    MultiplierReferenceNorm mass_only_checked{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                              .stiffness_weight = 0.0, .mass_weight = 1.0};
    const auto with_gauge =
        multiplierSchurSpectrum(schur, m.n_mult, mass_only_checked, {.gauge = ones, .gauge_count = 1});
    EXPECT_EQ(with_gauge.near_null_count, 0u);
    // (2) A gauge that is not in the kernel is refused.
    std::vector<Real> not_a_gauge(m.n_mult);
    for (std::size_t i = 0; i < m.n_mult; ++i) {
        not_a_gauge[i] = std::cos(0.7 * static_cast<Real>(i));
    }
    EXPECT_THROW((void)multiplierSchurSpectrum(schur, m.n_mult, reference, {.gauge = not_a_gauge, .gauge_count = 1}),
                 InvalidArgumentException);
    // (3) A spurious mode injected into S (S' = P S P, P = I - w w^T / w^T w,
    //     w smooth, mean-free) is detected and returned.
    std::vector<Real> w(m.n_mult);
    const int axis = m.cells;
    for (int j = 0; j < axis; ++j) {
        for (int i = 0; i < axis; ++i) {
            w[static_cast<std::size_t>(i + axis * j)] = std::cos(2.0 * std::numbers::pi * i / axis);
        }
    }
    Real ww = 0.0;
    for (const Real x : w) ww += x * x;
    std::vector<Real> sw(m.n_mult, 0.0);
    for (std::size_t i = 0; i < m.n_mult; ++i)
        for (std::size_t j = 0; j < m.n_mult; ++j) sw[i] += schur[i * m.n_mult + j] * w[j];
    Real wsw = 0.0;
    for (std::size_t i = 0; i < m.n_mult; ++i) wsw += w[i] * sw[i];
    std::vector<Real> injected(schur);
    for (std::size_t i = 0; i < m.n_mult; ++i) {
        for (std::size_t j = 0; j < m.n_mult; ++j) {
            injected[i * m.n_mult + j] += -(w[i] * sw[j] + sw[i] * w[j]) / ww + w[i] * w[j] * wsw / (ww * ww);
        }
    }
    const auto spurious =
        multiplierSchurSpectrum(injected, m.n_mult, reference, {.gauge = ones, .gauge_count = 1, .mode_count = 1});
    printSpectrum("Q2Q1 with an injected mode", spurious);
    EXPECT_EQ(spurious.near_null_count, 1u);
    Real wmax = 0.0;
    for (const Real x : w) wmax = std::max(wmax, std::abs(x));
    std::vector<Real> w_unit(w);
    for (auto& x : w_unit) x /= wmax;
    EXPECT_LE(distanceUpToSign(spurious.weakest_modes[0].multiplier, w_unit), 1e-8);
}

TEST(SaddlePointSchurSpectrum, StabilizedTransientCheckerboardRatioIsExact)
{
    const auto m = assemble(1, 4);
    const std::vector<Real> ones(m.n_mult, 1.0);
    const Real kappa = 8.0 / 3.0;
    const Real mass_eig = m.h * m.h / 9.0;
    for (const Real k : {1.0, 1e-2, 1e-4}) {
        const Real lambda = 15.0 / (8.0 * k);   // a stage weight rho * lambda (rho = 1)
        const Real mu = 1.0;
        const Real eps = 1e-6;
        const auto h_op = combine(m.primal_mass, lambda, m.primal_stiffness, mu);
        std::vector<Real> c(m.mult_stiffness.size());
        for (std::size_t i = 0; i < c.size(); ++i) c[i] = eps * m.mult_stiffness[i];
        SaddlePointBlocks blocks{.primal_size = m.n_primal, .multiplier_size = m.n_mult,
                                 .primal_operator = h_op, .constraint = m.constraint, .multiplier_block = c};
        MultiplierReferenceNorm reference{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                          .stiffness_weight = lambda, .mass_weight = mu};
        SchurSpectrumOptions options{.gauge = ones, .gauge_count = 1, .mode_count = 2};
        const auto schur = multiplierSchurComplement(blocks);
        const Real expected = eps * kappa * (lambda / kappa + mu / mass_eig);
        const Real ratio = multiplierSchurRatio(schur, m.n_mult, reference, options, m.checkerboard);
        const auto report = multiplierSchurSpectrum(schur, m.n_mult, reference, options);
        std::printf("[schur] Q1Q1 transient k=%g checkerboard ratio=%.15e expected=%.15e min=%.15e (stripes "
                    "expected %.15e) near-null=%zu\n",
                    k, ratio, expected, report.eigenvalues.front(), eps * (lambda + 12.0 * mu / (m.h * m.h)),
                    report.near_null_count);
        EXPECT_NEAR(ratio, expected, 1e-10 * expected);
        // The stripes have kappa/m = 12/h^2: theirs is the smallest ratio (two-fold).
        const Real stripes = eps * (lambda + 12.0 * mu / (m.h * m.h));
        EXPECT_NEAR(report.eigenvalues[0], stripes, 1e-10 * stripes);
        EXPECT_NEAR(report.eigenvalues[1], stripes, 1e-10 * stripes);
        const std::vector<const std::vector<Real>*> stripe_span{&m.stripe_x, &m.stripe_y};
        EXPECT_LE(outsideSpan(report.weakest_modes[0].multiplier, stripe_span), 1e-6);
        EXPECT_LE(outsideSpan(report.weakest_modes[1].multiplier, stripe_span), 1e-6);
        Real closest = 1.0;
        for (const Real v : report.eigenvalues) {
            closest = std::min(closest, std::abs(v - expected) / expected);
        }
        EXPECT_LE(closest, 1e-10);
        EXPECT_EQ(report.near_null_count, 0u);
    }
}


// A graded Dirichlet grid, where M_p 1 is not a multiple of 1: the utility's
// gauge quotient (Euclidean complement plus the quotient form of the mass)
// and an independent computation in M-orthogonal coordinates agree.
TEST(SaddlePointSchurSpectrum, GradedDirichletSpectrumMatchesAnIndependentQuotient)
{
    const auto m = assembleGradedDirichlet();
    const Real lambda = 15.0 / (8.0 * 1e-2), mu = 1.0, eps = 1e-3;
    std::vector<Real> h(m.primal_mass.size()), c(m.mult_stiffness.size());
    for (std::size_t i = 0; i < h.size(); ++i) h[i] = lambda * m.primal_mass[i] + mu * m.primal_stiffness[i];
    for (std::size_t i = 0; i < c.size(); ++i) c[i] = eps * m.mult_stiffness[i];
    // The constant is not an eigenvector of the mass here.
    Real spread = 0.0;
    std::vector<Real> row_sum(m.n_mult, 0.0);
    for (std::size_t i = 0; i < m.n_mult; ++i)
        for (std::size_t j = 0; j < m.n_mult; ++j) row_sum[i] += m.mult_mass[i * m.n_mult + j];
    const auto [lo, hi] = std::minmax_element(row_sum.begin(), row_sum.end());
    spread = (*hi - *lo) / *hi;
    EXPECT_GT(spread, 0.1);

    const std::vector<Real> ones(m.n_mult, 1.0);
    SaddlePointBlocks blocks{.primal_size = m.n_primal, .multiplier_size = m.n_mult, .primal_operator = h,
                             .constraint = m.constraint, .multiplier_block = c};
    MultiplierReferenceNorm reference{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                      .stiffness_weight = lambda, .mass_weight = mu};
    const auto report = saddlePointSchurSpectrum(blocks, reference, {.gauge = ones, .gauge_count = 1});
    const auto expected = independentSpectrum(m, h, c, lambda, mu);
    ASSERT_EQ(report.eigenvalues.size(), expected.size());
    Real worst = 0.0;
    for (std::size_t k = 0; k < expected.size(); ++k) {
        worst = std::max(worst, std::abs(report.eigenvalues[k] - expected[k]) / expected[k]);
    }
    std::printf("[schur] graded Dirichlet Q1Q1 transient min=%.15e (independent %.15e) max=%.15e (independent %.15e) "
                "max rel diff=%.3e mass row-sum spread=%.3f\n",
                report.eigenvalues.front(), expected.front(), report.eigenvalues.back(), expected.back(), worst,
                spread);
    EXPECT_LE(worst, 1e-10);
}

// Only the true gauge: a spurious kernel mode of S passed as a gauge column is
// refused because it is not in the kernel of K_p, also for a mass-only
// reference (K_p at weight zero); a gauge without K_p is refused.
TEST(SaddlePointSchurSpectrum, SpuriousModeOfferedAsGaugeIsRefused)
{
    const auto m = assemble(1, 4);
    SaddlePointBlocks blocks{.primal_size = m.n_primal, .multiplier_size = m.n_mult,
                             .primal_operator = m.primal_mass, .constraint = m.constraint};
    const auto schur = multiplierSchurComplement(blocks);
    const std::vector<Real> ones(m.n_mult, 1.0);
    std::vector<Real> with_checkerboard(2 * m.n_mult);   // n x 2: [1, q_cb]
    for (std::size_t i = 0; i < m.n_mult; ++i) {
        with_checkerboard[2 * i] = 1.0;
        with_checkerboard[2 * i + 1] = m.checkerboard[i];
    }
    MultiplierReferenceNorm stiffness_reference{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                                .stiffness_weight = 1.0, .mass_weight = 0.0};
    MultiplierReferenceNorm mass_only_checked{.stiffness = m.mult_stiffness, .mass = m.mult_mass,
                                              .stiffness_weight = 0.0, .mass_weight = 1.0};
    MultiplierReferenceNorm mass_only_unchecked{.mass = m.mult_mass, .stiffness_weight = 0.0, .mass_weight = 1.0};
    const SchurSpectrumOptions spurious{.gauge = with_checkerboard, .gauge_count = 2};
    const SchurSpectrumOptions constant{.gauge = ones, .gauge_count = 1};
    // The checkerboard is in ker S (so the Schur check alone would accept it).
    std::vector<Real> s_cb(m.n_mult, 0.0);
    Real s_scale = 0.0, s_cb_max = 0.0;
    for (std::size_t i = 0; i < m.n_mult; ++i) {
        for (std::size_t j = 0; j < m.n_mult; ++j) {
            s_cb[i] += schur[i * m.n_mult + j] * m.checkerboard[j];
            s_scale = std::max(s_scale, std::abs(schur[i * m.n_mult + j]));
        }
        s_cb_max = std::max(s_cb_max, std::abs(s_cb[i]));
    }
    EXPECT_LE(s_cb_max, 1e-14 * s_scale);
    EXPECT_THROW((void)multiplierSchurSpectrum(schur, m.n_mult, stiffness_reference, spurious), InvalidArgumentException);
    EXPECT_THROW((void)multiplierSchurSpectrum(schur, m.n_mult, mass_only_checked, spurious), InvalidArgumentException);
    EXPECT_THROW((void)multiplierSchurSpectrum(schur, m.n_mult, mass_only_unchecked, constant), InvalidArgumentException);
    const auto accepted = multiplierSchurSpectrum(schur, m.n_mult, mass_only_checked, constant);
    std::printf("[schur] periodic Q1Q1 mass-only reference, constant gauge (K_p checked): near-null=%zu\n",
                accepted.near_null_count);
    EXPECT_EQ(accepted.near_null_count, 3u);
}

} // namespace svmp::FE::analysis::test
