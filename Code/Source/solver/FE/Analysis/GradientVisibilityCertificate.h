/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_ANALYSIS_GRADIENT_VISIBILITY_CERTIFICATE_H
#define SVMP_FE_ANALYSIS_GRADIENT_VISIBILITY_CERTIFICATE_H

/**
 * @file GradientVisibilityCertificate.h
 * @brief How much of the gradient of a continuous space a cell-local space sees
 *
 * For a cell K, a continuous scalar space Q_K (the restriction of Q_h, given
 * by its reference basis q_j) and a cell-local discontinuous vector space
 * S_K = [s]^d (the d-fold vector copy of a scalar reference set s_a, e.g.
 * P0, total-degree P1, or the cell's Lagrange basis), the certificate is
 *
 *     c_G,K = min_{q in Q_K, grad q != 0} |Pi_S grad q|_K / |grad q|_K ,
 *
 * Pi_S the L2(K) projection onto S_K, with physical gradients
 * grad q = J^{-T} grad_ref q through the cell map.  c_G,K = 0 exactly when a
 * non-constant q has a gradient orthogonal to S_K (it is invisible to a
 * subscale or multiplier living in S_K); c_G,K = 1 when S_K contains
 * grad Q_K.  The rank of the gradient-moment matrix G_{(c,a),j} =
 * (d_c q_j, s_a)_K, (d n_s) x n_q, is reported with it (rank = n_q - 1 when
 * every non-constant gradient is seen).
 *
 * It is computed as the smallest generalized eigenvalue of
 * G^T (I_d (x) M_s)^{-1} G against the gradient Gram A = (grad q_i, grad q_j)_K
 * on the range of A, with the caller's quadrature rule (choose one exact or
 * well converged for the integrands; on a non-affine map they are rational).
 * The ingredients of the a-priori multilinear-map bound (for the vector copy
 * of the cell's own tensor space Q_r)
 *     c_G,K >= (min det J / max det J) (min sigma_min(J) / max sigma_max(J))
 * are sampled at the rule's points and returned with it: geometric_bound is a
 * quadrature-sampled estimate of that bound (the sampled extremes lie inside
 * the true ones, so it can exceed the bound the theorem guarantees).
 */

#include "Basis/BasisFunction.h"
#include "Core/Types.h"
#include "Geometry/GeometryMapping.h"
#include "Math/Vector.h"
#include "Quadrature/QuadratureRule.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace svmp {
namespace FE {
namespace analysis {

/// A scalar function set on the reference cell; its d-fold vector copy is the
/// cell-local space.
class CellLocalScalarSet {
public:
    using Evaluate = std::function<void(const math::Vector<Real, 3>& xi, std::span<Real> values)>;

    CellLocalScalarSet(std::size_t size, Evaluate evaluate, std::string label);

    /// The values of a reference basis (e.g. basis::LagrangeBasis(type, 0) for P0).
    [[nodiscard]] static CellLocalScalarSet fromBasis(std::shared_ptr<const basis::BasisFunction> basis);

    /// The monomials of total degree <= @p degree in the reference coordinates
    /// of a @p dimension-dimensional cell (P_k on any cell, also on tensor cells).
    [[nodiscard]] static CellLocalScalarSet referenceMonomials(int dimension, int degree);

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] const std::string& label() const noexcept { return label_; }
    void evaluate(const math::Vector<Real, 3>& xi, std::span<Real> values) const { evaluate_(xi, values); }

private:
    std::size_t size_{0};
    Evaluate evaluate_{};
    std::string label_{};
};

struct GradientVisibilityCell {
    Real visibility{0.0};                 ///< c_G,K
    Real squared_visibility{0.0};         ///< c_G,K^2 = theta_min (a zero shows at round-off here, not in its root)
    std::size_t moment_rank{0};           ///< rank of G
    std::size_t moment_rows{0};           ///< d * n_s
    std::size_t moment_cols{0};           ///< n_q
    std::size_t gradient_dimension{0};    ///< rank of A (non-constant modes of Q_K)
    std::vector<Real> weakest_mode{};     ///< coefficients of a minimizing q (max-norm one; any one when several are invisible)
    Real min_jacobian_determinant{0.0};   ///< at the rule's points
    Real max_jacobian_determinant{0.0};
    Real min_singular_value{0.0};         ///< min over points of sigma_min(J)
    Real max_singular_value{0.0};         ///< max over points of sigma_max(J)
    Real geometric_bound{0.0};            ///< sampled estimate (min det/max det)(min sigma_min/max sigma_max)
};

/**
 * @brief The certificate of one cell with map @p mapping
 *
 * @p continuous_basis is the scalar reference basis of Q_K, @p local_space the
 * scalar set whose vector copy is S_K, @p rule the reference quadrature.
 */
[[nodiscard]] GradientVisibilityCell certifyGradientVisibility(const geometry::GeometryMapping& mapping,
                                                               const basis::BasisFunction& continuous_basis,
                                                               const CellLocalScalarSet& local_space,
                                                               const quadrature::QuadratureRule& rule);

} // namespace analysis
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_ANALYSIS_GRADIENT_VISIBILITY_CERTIFICATE_H
