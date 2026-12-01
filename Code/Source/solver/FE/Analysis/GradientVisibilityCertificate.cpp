/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Analysis/GradientVisibilityCertificate.h"

#include "Core/FEException.h"
#include "Math/DenseLinearAlgebra.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace svmp {
namespace FE {
namespace analysis {

namespace {

using Dense = std::vector<Real>;

/// The d x d Jacobian, its determinant and inverse transpose at one point.
struct CellJacobian {
    int dim{0};
    std::array<Real, 9> j{};          ///< row-major d x d
    std::array<Real, 9> inv_t{};      ///< J^{-T}, row-major d x d
    Real det{0.0};
};

[[nodiscard]] CellJacobian cellJacobian(const geometry::GeometryMapping& mapping, const math::Vector<Real, 3>& xi)
{
    const int d = mapping.dimension();
    FE_THROW_IF(d < 1 || d > 3, InvalidArgumentException, "certifyGradientVisibility: unsupported cell dimension");
    const auto full = mapping.jacobian(xi);
    CellJacobian out;
    out.dim = d;
    for (int r = 0; r < d; ++r) {
        for (int c = 0; c < d; ++c) {
            out.j[static_cast<std::size_t>(r * d + c)] = full(static_cast<std::size_t>(r), static_cast<std::size_t>(c));
        }
    }
    const auto& a = out.j;
    std::array<Real, 9> inv{};
    if (d == 1) {
        out.det = a[0];
        inv[0] = 1.0 / a[0];
    } else if (d == 2) {
        out.det = a[0] * a[3] - a[1] * a[2];
        inv = {a[3] / out.det, -a[1] / out.det, -a[2] / out.det, a[0] / out.det};
    } else {
        out.det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                  a[2] * (a[3] * a[7] - a[4] * a[6]);
        inv = {(a[4] * a[8] - a[5] * a[7]) / out.det, (a[2] * a[7] - a[1] * a[8]) / out.det,
               (a[1] * a[5] - a[2] * a[4]) / out.det, (a[5] * a[6] - a[3] * a[8]) / out.det,
               (a[0] * a[8] - a[2] * a[6]) / out.det, (a[2] * a[3] - a[0] * a[5]) / out.det,
               (a[3] * a[7] - a[4] * a[6]) / out.det, (a[1] * a[6] - a[0] * a[7]) / out.det,
               (a[0] * a[4] - a[1] * a[3]) / out.det};
    }
    FE_THROW_IF(!(std::abs(out.det) > 0.0) || !std::isfinite(out.det), InvalidArgumentException,
                "certifyGradientVisibility: singular cell map");
    for (int r = 0; r < d; ++r) {
        for (int c = 0; c < d; ++c) {
            out.inv_t[static_cast<std::size_t>(r * d + c)] = inv[static_cast<std::size_t>(c * d + r)];
        }
    }
    return out;
}

/// The extreme singular values of the d x d Jacobian.
[[nodiscard]] std::pair<Real, Real> singularValueRange(const CellJacobian& jac)
{
    const int d = jac.dim;
    Dense jtj(static_cast<std::size_t>(d * d), 0.0);
    for (int r = 0; r < d; ++r) {
        for (int c = 0; c < d; ++c) {
            Real s = 0.0;
            for (int k = 0; k < d; ++k) {
                s += jac.j[static_cast<std::size_t>(k * d + r)] * jac.j[static_cast<std::size_t>(k * d + c)];
            }
            jtj[static_cast<std::size_t>(r * d + c)] = s;
        }
    }
    const auto e = math::dense_symmetric_eigendecomposition(jtj, static_cast<std::size_t>(d),
                                                            "certifyGradientVisibility: J^T J");
    return {std::sqrt(std::max(e.eigenvalues.front(), Real(0))), std::sqrt(std::max(e.eigenvalues.back(), Real(0)))};
}

} // namespace

CellLocalScalarSet::CellLocalScalarSet(std::size_t size, Evaluate evaluate, std::string label)
    : size_(size), evaluate_(std::move(evaluate)), label_(std::move(label))
{
    FE_THROW_IF(size_ == 0 || !evaluate_, InvalidArgumentException,
                "CellLocalScalarSet: a nonempty set with an evaluator is required");
}

CellLocalScalarSet CellLocalScalarSet::fromBasis(std::shared_ptr<const basis::BasisFunction> basis)
{
    FE_THROW_IF(!basis, InvalidArgumentException, "CellLocalScalarSet::fromBasis: no basis");
    const std::size_t n = basis->size();
    return CellLocalScalarSet(
        n,
        [basis](const math::Vector<Real, 3>& xi, std::span<Real> values) {
            std::vector<Real> v;
            basis->evaluate_values(xi, v);
            FE_THROW_IF(v.size() != values.size(), InvalidArgumentException,
                        "CellLocalScalarSet::fromBasis: basis size mismatch");
            std::copy(v.begin(), v.end(), values.begin());
        },
        "basis of size " + std::to_string(n));
}

CellLocalScalarSet CellLocalScalarSet::referenceMonomials(int dimension, int degree)
{
    FE_THROW_IF(dimension < 1 || dimension > 3 || degree < 0, InvalidArgumentException,
                "CellLocalScalarSet::referenceMonomials: invalid dimension or degree");
    std::vector<std::array<int, 3>> exponents;
    for (int a = 0; a <= degree; ++a) {
        for (int b = 0; b <= (dimension > 1 ? degree - a : 0); ++b) {
            for (int c = 0; c <= (dimension > 2 ? degree - a - b : 0); ++c) {
                exponents.push_back({a, b, c});
            }
        }
    }
    const std::size_t n = exponents.size();
    return CellLocalScalarSet(
        n,
        [exponents](const math::Vector<Real, 3>& xi, std::span<Real> values) {
            for (std::size_t i = 0; i < exponents.size(); ++i) {
                values[i] = std::pow(xi[0], exponents[i][0]) * std::pow(xi[1], exponents[i][1]) *
                            std::pow(xi[2], exponents[i][2]);
            }
        },
        "total-degree " + std::to_string(degree) + " monomials in " + std::to_string(dimension) + "D");
}

GradientVisibilityCell certifyGradientVisibility(const geometry::GeometryMapping& mapping,
                                                 const basis::BasisFunction& continuous_basis,
                                                 const CellLocalScalarSet& local_space,
                                                 const quadrature::QuadratureRule& rule)
{
    const int d = mapping.dimension();
    const std::size_t nq = continuous_basis.size();
    const std::size_t ns = local_space.size();
    const std::size_t du = static_cast<std::size_t>(d);
    FE_THROW_IF(nq < 2, InvalidArgumentException, "certifyGradientVisibility: the continuous space is constant");
    FE_THROW_IF(rule.num_points() == 0, InvalidArgumentException, "certifyGradientVisibility: empty rule");

    Dense gram(nq * nq, 0.0);            // A
    Dense local_mass(ns * ns, 0.0);      // M_s
    Dense moments(du * ns * nq, 0.0);    // G, row (c, a) = c * ns + a

    GradientVisibilityCell out;
    out.min_jacobian_determinant = std::numeric_limits<Real>::infinity();
    out.max_jacobian_determinant = 0.0;
    out.min_singular_value = std::numeric_limits<Real>::infinity();
    out.max_singular_value = 0.0;

    std::vector<basis::Gradient> reference_gradients;
    std::vector<Real> s_values(ns);
    std::vector<Real> physical(nq * du);
    for (std::size_t p = 0; p < rule.num_points(); ++p) {
        const auto xi = rule.point(p);
        const auto jac = cellJacobian(mapping, xi);
        const Real det = std::abs(jac.det);
        const auto [smin, smax] = singularValueRange(jac);
        out.min_jacobian_determinant = std::min(out.min_jacobian_determinant, det);
        out.max_jacobian_determinant = std::max(out.max_jacobian_determinant, det);
        out.min_singular_value = std::min(out.min_singular_value, smin);
        out.max_singular_value = std::max(out.max_singular_value, smax);
        const Real w = rule.weight(p) * det;

        continuous_basis.evaluate_gradients(xi, reference_gradients);
        FE_THROW_IF(reference_gradients.size() != nq, InvalidArgumentException,
                    "certifyGradientVisibility: basis gradient size mismatch");
        for (std::size_t j = 0; j < nq; ++j) {
            for (std::size_t r = 0; r < du; ++r) {
                Real g = 0.0;
                for (std::size_t c = 0; c < du; ++c) {
                    g += jac.inv_t[r * du + c] * reference_gradients[j][c];
                }
                physical[j * du + r] = g;
            }
        }
        local_space.evaluate(xi, s_values);

        for (std::size_t i = 0; i < nq; ++i) {
            for (std::size_t j = 0; j < nq; ++j) {
                Real dot = 0.0;
                for (std::size_t r = 0; r < du; ++r) {
                    dot += physical[i * du + r] * physical[j * du + r];
                }
                gram[i * nq + j] += w * dot;
            }
        }
        for (std::size_t a = 0; a < ns; ++a) {
            for (std::size_t b = 0; b < ns; ++b) {
                local_mass[a * ns + b] += w * s_values[a] * s_values[b];
            }
            for (std::size_t c = 0; c < du; ++c) {
                for (std::size_t j = 0; j < nq; ++j) {
                    moments[(c * ns + a) * nq + j] += w * s_values[a] * physical[j * du + c];
                }
            }
        }
    }

    out.moment_rows = du * ns;
    out.moment_cols = nq;
    out.moment_rank = math::dense_matrix_diagnostics(moments, du * ns, nq, "certifyGradientVisibility: moments").rank;
    out.geometric_bound = (out.min_jacobian_determinant / out.max_jacobian_determinant) *
                          (out.min_singular_value / out.max_singular_value);

    // N = G^T (I_d (x) M_s^{-1}) G.
    const auto ms = math::dense_symmetric_eigendecomposition(local_mass, ns, "certifyGradientVisibility: local mass");
    const Real ms_floor = Real(64) * std::numeric_limits<Real>::epsilon() * static_cast<Real>(ns) *
                          std::abs(ms.eigenvalues.back());
    FE_THROW_IF(!(ms.eigenvalues.front() > ms_floor), InvalidArgumentException,
                "certifyGradientVisibility: the cell-local set is linearly dependent on the cell");
    // Rows of M_s^{-1/2} G per component: H = Lambda^{-1/2} V^T G_c.
    Dense n_matrix(nq * nq, 0.0);
    Dense h(ns * nq);
    for (std::size_t c = 0; c < du; ++c) {
        for (std::size_t k = 0; k < ns; ++k) {
            const Real scale = Real(1) / std::sqrt(ms.eigenvalues[k]);
            for (std::size_t j = 0; j < nq; ++j) {
                Real s = 0.0;
                for (std::size_t a = 0; a < ns; ++a) {
                    s += ms.eigenvectors[a * ns + k] * moments[(c * ns + a) * nq + j];
                }
                h[k * nq + j] = scale * s;
            }
        }
        for (std::size_t i = 0; i < nq; ++i) {
            for (std::size_t j = 0; j < nq; ++j) {
                Real s = 0.0;
                for (std::size_t k = 0; k < ns; ++k) {
                    s += h[k * nq + i] * h[k * nq + j];
                }
                n_matrix[i * nq + j] += s;
            }
        }
    }

    // The range of A (the non-constant gradients), scaled to the identity.
    const auto a_eig = math::dense_symmetric_eigendecomposition(gram, nq, "certifyGradientVisibility: gradient Gram");
    const Real a_floor = Real(1e3) * std::numeric_limits<Real>::epsilon() * static_cast<Real>(nq) *
                         std::abs(a_eig.eigenvalues.back());
    std::vector<std::size_t> range;
    for (std::size_t k = 0; k < nq; ++k) {
        if (a_eig.eigenvalues[k] > a_floor) {
            range.push_back(k);
        }
    }
    const std::size_t r = range.size();
    out.gradient_dimension = r;
    FE_THROW_IF(r == 0, InvalidArgumentException, "certifyGradientVisibility: no non-constant gradient");
    Dense basis_w(nq * r);   // W = V_r Lambda_r^{-1/2}
    for (std::size_t c = 0; c < r; ++c) {
        const Real scale = Real(1) / std::sqrt(a_eig.eigenvalues[range[c]]);
        for (std::size_t i = 0; i < nq; ++i) {
            basis_w[i * r + c] = a_eig.eigenvectors[i * nq + range[c]] * scale;
        }
    }
    Dense reduced(r * r, 0.0);
    {
        Dense nw(nq * r, 0.0);
        for (std::size_t i = 0; i < nq; ++i) {
            for (std::size_t k = 0; k < nq; ++k) {
                const Real nik = n_matrix[i * nq + k];
                for (std::size_t c = 0; c < r; ++c) {
                    nw[i * r + c] += nik * basis_w[k * r + c];
                }
            }
        }
        for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
                Real s = 0.0;
                for (std::size_t i = 0; i < nq; ++i) {
                    s += basis_w[i * r + a] * nw[i * r + b];
                }
                reduced[a * r + b] = s;
            }
        }
        for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = a + 1; b < r; ++b) {
                const Real m = 0.5 * (reduced[a * r + b] + reduced[b * r + a]);
                reduced[a * r + b] = m;
                reduced[b * r + a] = m;
            }
        }
    }
    const auto q_eig = math::dense_symmetric_eigendecomposition(reduced, r, "certifyGradientVisibility: visibility");
    out.squared_visibility = q_eig.eigenvalues.front();
    out.visibility = std::sqrt(std::clamp(out.squared_visibility, Real(0), Real(1)));

    out.weakest_mode.assign(nq, 0.0);
    for (std::size_t i = 0; i < nq; ++i) {
        for (std::size_t c = 0; c < r; ++c) {
            out.weakest_mode[i] += basis_w[i * r + c] * q_eig.eigenvectors[c * r + 0];
        }
    }
    // W spans the range of A, so the mode has no constant part.  Normalize to
    // max-norm one with a positive largest entry.
    std::size_t at = 0;
    for (std::size_t i = 1; i < nq; ++i) {
        if (std::abs(out.weakest_mode[i]) > std::abs(out.weakest_mode[at])) {
            at = i;
        }
    }
    const Real scale = out.weakest_mode[at];
    if (scale != 0.0) {
        for (auto& v : out.weakest_mode) {
            v /= scale;
        }
    }
    return out;
}

} // namespace analysis
} // namespace FE
} // namespace svmp
