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

// The dot product between two scaler-vector container vectors are
// calculated here.
//
// Only the part of U and V which are owned by this processor is
// included in dot product calculation
// In order to have the correct answer it is needed that COMMU has
// been done before calling this function (or the ansesters of U and
// V are passed through COMMU)

#include "dot.h"

#include "fils_struct.hpp"

#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dot {

using namespace fe_fsi_linear_solver;

namespace {

/// The lanes of one stretch [begin, end) of an inner product, begin a multiple
/// of kSumLanes: lane[i mod kSumLanes] += a[i] * b[i] in increasing i.
inline void add_to_lanes(const double* __restrict__ a, const double* __restrict__ b,
                         const fsils_int begin, const fsils_int end, double* __restrict__ lane)
{
  double l[kSumLanes];
  for (int k = 0; k < kSumLanes; ++k) {
    l[k] = lane[k];
  }
  fsils_int i = begin;
  for (; i + kSumLanes <= end; i += kSumLanes) {
    for (int k = 0; k < kSumLanes; ++k) {
      l[k] += a[i + k] * b[i + k];
    }
  }
  for (int k = 0; i < end; ++i, ++k) {
    l[k] += a[i] * b[i];
  }
  for (int k = 0; k < kSumLanes; ++k) {
    lane[k] = l[k];
  }
}

/// One stretch [begin, end) of ordered_axpy_dot, begin a multiple of kSumLanes:
/// w[i] = w[i] + c x[i], then lane[i mod kSumLanes] += y[i] * w[i].
inline void axpy_dot_lanes(double* __restrict__ w, const double* __restrict__ x, const double c,
                           const double* __restrict__ y, const fsils_int begin, const fsils_int end,
                           double* __restrict__ lane)
{
  double l[kSumLanes];
  for (int k = 0; k < kSumLanes; ++k) {
    l[k] = lane[k];
  }
  fsils_int i = begin;
  for (; i + kSumLanes <= end; i += kSumLanes) {
    for (int k = 0; k < kSumLanes; ++k) {
      const double wk = w[i + k] + c * x[i + k];
      w[i + k] = wk;
      l[k] += y[i + k] * wk;
    }
  }
  for (int k = 0; i < end; ++i, ++k) {
    const double wi = w[i] + c * x[i];
    w[i] = wi;
    l[k] += y[i] * wi;
  }
  for (int k = 0; k < kSumLanes; ++k) {
    lane[k] = l[k];
  }
}

/// The same with y = w: lane[i mod kSumLanes] += w[i] * w[i] after the update.
inline void axpy_self_lanes(double* __restrict__ w, const double* __restrict__ x, const double c,
                            const fsils_int begin, const fsils_int end, double* __restrict__ lane)
{
  double l[kSumLanes];
  for (int k = 0; k < kSumLanes; ++k) {
    l[k] = lane[k];
  }
  fsils_int i = begin;
  for (; i + kSumLanes <= end; i += kSumLanes) {
    for (int k = 0; k < kSumLanes; ++k) {
      const double wk = w[i + k] + c * x[i + k];
      w[i + k] = wk;
      l[k] += wk * wk;
    }
  }
  for (int k = 0; i < end; ++i, ++k) {
    const double wi = w[i] + c * x[i];
    w[i] = wi;
    l[k] += wi * wi;
  }
  for (int k = 0; k < kSumLanes; ++k) {
    lane[k] = l[k];
  }
}

[[nodiscard]] inline fsils_int chunk_count(const fsils_int n) noexcept
{
  return (n + kSumChunk - 1) / kSumChunk;
}

[[nodiscard]] bool threaded(const fsils_int n) noexcept
{
#ifdef _OPENMP
  return n >= kSumThreadedFrom && omp_get_max_threads() > 1;
#else
  (void)n;
  return false;
#endif
}

} // namespace

void ordered_detail::for_each_chunk(const fsils_int chunks, const fsils_int n_summed,
                                    void (*chunk)(fsils_int, void*), void* context)
{
  if (threaded(n_summed)) {
    #pragma omp parallel for schedule(static)
    for (fsils_int c = 0; c < chunks; ++c) {
      chunk(c, context);
    }
    return;
  }
  for (fsils_int c = 0; c < chunks; ++c) {
    chunk(c, context);
  }
}

double ordered_dot(const double* a, const double* b, const fsils_int n)
{
  const fsils_int chunks = chunk_count(n);
  double result = 0.0;
  if (threaded(n)) {
    std::vector<double> part(static_cast<std::size_t>(chunks));
    #pragma omp parallel for schedule(static)
    for (fsils_int c = 0; c < chunks; ++c) {
      double lane[kSumLanes] = {};
      add_to_lanes(a, b, c * kSumChunk, std::min((c + 1) * kSumChunk, n), lane);
      part[static_cast<std::size_t>(c)] = ordered_detail::combine_lanes(lane);
    }
    for (fsils_int c = 0; c < chunks; ++c) {
      result += part[static_cast<std::size_t>(c)];
    }
    return result;
  }
  for (fsils_int c = 0; c < chunks; ++c) {
    double lane[kSumLanes] = {};
    add_to_lanes(a, b, c * kSumChunk, std::min((c + 1) * kSumChunk, n), lane);
    result += ordered_detail::combine_lanes(lane);
  }
  return result;
}

double ordered_axpy_dot(double* w, const double* x, const double c, const double* y, const fsils_int n_update,
                        const fsils_int n_sum)
{
  const bool self = (y == w);
  const fsils_int chunks = chunk_count(n_sum);
  auto chunk_sum = [=](const fsils_int ci) {
    double lane[kSumLanes] = {};
    const fsils_int begin = ci * kSumChunk;
    const fsils_int end = std::min(begin + kSumChunk, n_sum);
    if (self) {
      axpy_self_lanes(w, x, c, begin, end, lane);
    } else {
      axpy_dot_lanes(w, x, c, y, begin, end, lane);
    }
    return ordered_detail::combine_lanes(lane);
  };
  double result = 0.0;
  if (threaded(n_sum)) {
    std::vector<double> part(static_cast<std::size_t>(chunks));
    #pragma omp parallel for schedule(static)
    for (fsils_int ci = 0; ci < chunks; ++ci) {
      part[static_cast<std::size_t>(ci)] = chunk_sum(ci);
    }
    for (fsils_int ci = 0; ci < chunks; ++ci) {
      result += part[static_cast<std::size_t>(ci)];
    }
  } else {
    for (fsils_int ci = 0; ci < chunks; ++ci) {
      result += chunk_sum(ci);
    }
  }
  for (fsils_int i = n_sum; i < n_update; ++i) {
    w[i] = w[i] + c * x[i];
  }
  return result;
}

/// @brief Reproduces 'FUNCTION FSILS_DOTS(nNo, commu, U, V)'.
//
double fsils_dot_s(const fsils_int nNo, FSILS_commuType& commu, const Vector<double>& U, const Vector<double>& V)
{
  double result = ordered_dot(U.data(), V.data(), nNo);

  if (commu.nTasks == 1) {
    return result;
  }

  double tmp{0.0};
  fsils_allreduce_sum(&result, &tmp, 1, cm_mod::mpreal, commu);

  return tmp;
}

/// @brief Reproduces 'FUNCTION FSILS_DOTV(dof, nNo, commu, U, V)'.
//
double fsils_dot_v(const int dof, const fsils_int nNo, FSILS_commuType& commu, const Array<double>& U, const Array<double>& V)
{
  const fsils_int n = static_cast<fsils_int>(dof) * nNo;
  double result = ordered_dot(U.data(), V.data(), n);

  if (commu.nTasks == 1) {
    return result;
  }

  double tmp{0.0};
  fsils_allreduce_sum(&result, &tmp, 1, cm_mod::mpreal, commu);

  return tmp;
}

/// @brief Reproduces Fortran 'FSILS_NCDOTS(nNo, , U, V)'.
//
double fsils_nc_dot_s(const fsils_int nNo, const Vector<double>& U, const Vector<double>& V)
{
  return ordered_dot(U.data(), V.data(), nNo);
}

/// @brief Reproduces 'FUNCTION FSILS_NCDOTV(dof, nNo, U, V) RESULT(FSILS_DOTV)'.
///
/// The Array<double>(dof, nNo) is column-major: data[row + col*nrows],
/// so the entire dof*nNo block is contiguous. We use a flat raw-pointer
/// loop to help the compiler vectorize (AVX2/SSE) without per-element
/// index arithmetic.
//
double fsils_nc_dot_v(const int dof, const fsils_int nNo, const Array<double>& U, const Array<double>& V)
{
  const fsils_int n = static_cast<fsils_int>(dof) * nNo;
  return ordered_dot(U.data(), V.data(), n);
}

};

