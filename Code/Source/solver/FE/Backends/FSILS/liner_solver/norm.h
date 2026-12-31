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

namespace norm {

using namespace fe_fsi_linear_solver;

double fsi_ls_norm_sq_local_s(const fsils_int nNo, const Vector<double>& U);

double fsi_ls_norm_sq_local_v(const int dof, const fsils_int nNo, const Array<double>& U);

double fsi_ls_norms(const fsils_int nNo, FSILS_commuType& commu, const Vector<double>& U);

double fsi_ls_normv(const int dof, const fsils_int nNo, FSILS_commuType& commu, const Array<double>& U);

// Norms of the original system's residual.  A Krylov kernel iterates on the
// system its diagonal or row-column scaling made; the scaled residual of row
// i is the original one times the row's scale, so each owned value is divided
// by its scale (a vanishing or non-finite scale leaves it as it is).  Without
// a scaling these are the plain norms.  The local sums are those of the owned
// rows, for a kernel that reduces them with its own values in one call.

double original_residual_norm_sq_local_s(const fsils_int mynNo, const Vector<double>& residual,
    const Vector<double>* row_scaling);

double original_residual_norm_sq_local_v(const int dof, const fsils_int mynNo, const Array<double>& residual,
    const Array<double>* row_scaling);

double original_residual_norm_s(const fsils_int mynNo, FSILS_commuType& commu, const Vector<double>& residual,
    const Vector<double>* row_scaling);

double original_residual_norm_v(const int dof, const fsils_int mynNo, FSILS_commuType& commu,
    const Array<double>& residual, const Array<double>* row_scaling);

// The reference norm of a solve's relative tolerance: the norm of the
// original right-hand side when the solve recorded it
// (FSILS_subLsType::convergence_ref_norm), otherwise the fallback.
double convergence_reference_norm(const FSILS_subLsType& ls, const double fallback_norm);

// The stopping target max(absTol, relTol * reference_norm).
double convergence_target(const FSILS_subLsType& ls, const double reference_norm);

// The target an estimate of the residual must meet before a Krylov cycle ends
// on it: max(absTol / 10, relTol * reference_norm), the absolute part a decade
// inside convergence_target's.  Only a computed residual checked against
// convergence_target ends the solve, so a cycle that ends on its estimate
// leaves that margin under the absolute part of the target.
double convergence_estimate_target(const FSILS_subLsType& ls, const double reference_norm);

};
