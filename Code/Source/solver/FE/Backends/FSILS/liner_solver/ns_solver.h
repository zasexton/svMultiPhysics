/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved.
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

#ifndef FSI_LINEAR_SOLVER_NS_SOLVER_H
#define FSI_LINEAR_SOLVER_NS_SOLVER_H

#include "fils_struct.hpp"

namespace ns_solver {

/// Compute boundary condition normal norms for coupled faces.
/// @param mom_ncomp  Number of field-A (momentum) components.
void bc_pre(fe_fsi_linear_solver::FSILS_lhsType& lhs, const int mom_ncomp, const int dof,
            const fe_fsi_linear_solver::fsils_int nNo, const fe_fsi_linear_solver::fsils_int mynNo);

/// Extract sub-blocks K, G, D, L from the monolithic matrix Val (scalar constraint).
/// Block positions are specified by (mom_start, mom_ncomp, con_start, con_ncomp).
void depart(fe_fsi_linear_solver::FSILS_lhsType& lhs,
            const int mom_start, const int mom_ncomp,
            const int con_start, const int con_ncomp,
            const int dof,
            const fe_fsi_linear_solver::fsils_int nNo, const fe_fsi_linear_solver::fsils_int nnz,
            const Array<double>& Val, Array<double>& mK, Array<double>& mG,
            Array<double>& mD, Vector<double>& mL);

/// Extract sub-blocks K, G, D, L for multi-component constraint (con_ncomp > 1).
/// mG(mom_ncomp*con_ncomp, nnz), mD(con_ncomp*mom_ncomp, nnz), mL(con_ncomp*con_ncomp, nnz).
void depart_mc(fe_fsi_linear_solver::FSILS_lhsType& lhs,
               const int mom_start, const int mom_ncomp,
               const int con_start, const int con_ncomp,
               const int dof,
               const fe_fsi_linear_solver::fsils_int nNo, const fe_fsi_linear_solver::fsils_int nnz,
               const Array<double>& Val, Array<double>& mK, Array<double>& mG,
               Array<double>& mD, Array<double>& mL);

/// Fractional-step block Schur complement solver.
/// Block layout is read from ls.mom_start/mom_ncomp/con_start/con_ncomp.
/// If ls.mom_ncomp == 0, falls back to legacy behavior (nsd = dof - 1).
///
/// The outer iteration runs on the (scaled) system it is given.  It stops when
/// the residual of the original system, the scaled one divided row by row by
/// @p row_scaling (norm::original_residual_norm_v), meets
/// max(absTol, relTol * reference), with the reference
/// norm::convergence_reference_norm; ls.RI.iNorm and ls.RI.fNorm are those
/// norms.  Without a scaling the original system is the scaled one.
void ns_solver(fe_fsi_linear_solver::FSILS_lhsType& lhs, fe_fsi_linear_solver::FSILS_lsType& ls,
               const int dof, const Array<double>& Val, Array<double>& Ri,
               const Array<double>* row_scaling = nullptr);

} // namespace ns_solver

#endif
