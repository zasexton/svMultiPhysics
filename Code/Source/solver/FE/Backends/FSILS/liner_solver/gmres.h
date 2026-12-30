/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject
 * to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
 * IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
 * TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
 * PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
 * OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "fils_struct.hpp"
#include "distributed_solver_bundles.h"

namespace gmres {

void gmres(const fe_fsi_linear_solver::distributed_solver_bundles::VectorLinearSystem& system,
    fe_fsi_linear_solver::FSILS_subLsType& ls, const Array<double>& R, Array<double>& X);

void gmres(fe_fsi_linear_solver::FSILS_lhsType& lhs, fe_fsi_linear_solver::FSILS_subLsType& ls, const int dof,
    const Array<double>& Val, const Array<double>& R, Array<double>& X);

void gmres_s(const fe_fsi_linear_solver::distributed_solver_bundles::ScalarLinearSystem& system,
    fe_fsi_linear_solver::FSILS_subLsType& ls, Vector<double>& R,
    const Vector<double>* row_scaling = nullptr);

void gmres_s(fe_fsi_linear_solver::FSILS_lhsType& lhs, fe_fsi_linear_solver::FSILS_subLsType& ls, const int dof,
    const Vector<double>& Val, Vector<double>& R);

void gmres_v(const fe_fsi_linear_solver::distributed_solver_bundles::VectorLinearSystem& system,
    fe_fsi_linear_solver::FSILS_subLsType& ls, Array<double>& R,
    const Array<double>* row_scaling = nullptr);

void gmres_v(fe_fsi_linear_solver::FSILS_lhsType& lhs, fe_fsi_linear_solver::FSILS_subLsType& ls, const int dof,
    const Array<double>& Val, Array<double>& R);

/// The Arnoldi step of a GMRES whose basis columns are flat arrays: column j
/// starts at basis + j * ld and holds n_all entries, of which the first
/// n_owned are owned (the others are ghost copies: updated, never summed).
/// Orthogonalizes w against the columns 0..i by modified Gram-Schmidt: for j
/// in increasing order, h[j] = column_j . w over the owned entries, then
/// w = w + (-h[j]) column_j on every entry.  The update by column j - 1 and the
/// product with column j share one pass over w, and the update by column i
/// shares one with |w|^2 (dot::ordered_axpy_dot), so the step makes i + 2
/// passes over w and i + 2 reductions, against 2 (i + 1) + 1 passes for the
/// separate products and updates.  Each entry gets the operations of that
/// separate sequence, and every sum is in the fixed order of dot::ordered_dot.
/// Writes h[0..i] and returns |w| after the projection.
double orthogonalize_against_columns(const double* basis, fe_fsi_linear_solver::fsils_int ld, int i, double* w,
    fe_fsi_linear_solver::fsils_int n_all, fe_fsi_linear_solver::fsils_int n_owned,
    fe_fsi_linear_solver::FSILS_commuType& commu, double* h);

namespace test {

double fused_dot_zz_v_for_test(const int dof,
    const fe_fsi_linear_solver::fsils_int mynNo,
    Array3<double>& u,
    const int i,
    const Array<double>& u_next,
    std::vector<double>& h_col,
    const int num_threads = 1);

/// Test-only: when true, the serial Gram-Schmidt dot for dof 6 and 8 uses the
/// generic fused_dot_zz_v_dyn kernel (the reference of the two-lane kernel).
/// Default false.
void set_dot_dynamic_kernel_forced(bool forced) noexcept;

/// Test-only: when true, the serial Gram-Schmidt update for dof > 4 uses the
/// loop of fused_update_norm_v_dyn (the reference of the register-blocked
/// kernel).  Default false.
void set_update_dynamic_kernel_forced(bool forced) noexcept;

/// The Gram-Schmidt update and norm of the GMRES iteration:
/// u_next -= sum_j h_factors[j] * u(:,:,j) for j = 0..i, then the norm of the
/// owned entries.
double fused_update_norm_v_for_test(const int dof,
    const fe_fsi_linear_solver::fsils_int nNo,
    const fe_fsi_linear_solver::fsils_int mynNo,
    fe_fsi_linear_solver::FSILS_commuType& commu,
    Array3<double>& u,
    const int i,
    Array<double>& u_next,
    const std::vector<double>& h_factors);

void fused_update_v_inplace_for_test(const int dof,
    const fe_fsi_linear_solver::fsils_int nNo,
    Array3<double>& u,
    const int i,
    Array<double>& u_next,
    const std::vector<double>& h_factors);

void apply_givens_rotation_for_test(Array<double>& h,
    Vector<double>& c,
    Vector<double>& s,
    Vector<double>& err,
    const int i);

bool backsolve_hessenberg_for_test(const Array<double>& h,
    const Vector<double>& rhs,
    const int last_i,
    const double initial_norm,
    const double eps,
    Vector<double>& y);

} // namespace test

};
