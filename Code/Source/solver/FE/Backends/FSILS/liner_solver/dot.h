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

#ifndef FSI_LINEAR_SOLVER_DOT_H
#define FSI_LINEAR_SOLVER_DOT_H

#include "fils_struct.hpp"

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace dot {

using namespace fe_fsi_linear_solver;

// ---------------------------------------------------------------------------
// The summation order of the local inner products.
//
// The summed entries 0..n-1 are split into consecutive chunks of kSumChunk
// entries.  In a chunk, the value of entry i is added to lane i mod kSumLanes,
// each lane in increasing i; the lanes are combined as
// ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)), and the chunk sums are
// added in chunk order.  The result depends only on the values and their
// order, not on the OpenMP thread count, the vector width or the compiler's
// vectorization: threads split the chunks, never a chunk.  A distributed sum
// adds the ranks' local sums in the communicator's allreduce, so for a given
// partition it is the same for every thread count.
// ---------------------------------------------------------------------------
inline constexpr fsils_int kSumChunk = 4096;
inline constexpr int kSumLanes = 8;
/// Below this many summed entries the chunks run on one thread.
inline constexpr fsils_int kSumThreadedFrom = 10000;

namespace ordered_detail {

[[nodiscard]] inline double combine_lanes(const double* lane) noexcept
{
  return ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
}

/// Calls chunk(c, context) for c = 0..chunks-1, on several OpenMP threads when
/// n_summed reaches kSumThreadedFrom and more than one thread is available.
/// The calls must write disjoint data.
void for_each_chunk(fsils_int chunks, fsils_int n_summed, void (*chunk)(fsils_int, void*), void* context);

/// One chunk [begin, end) of ordered_sums: begin is a multiple of kSumChunk.
template <int N, class Body>
inline void chunk_sums(const fsils_int begin, const fsils_int end, Body& body, double* out)
{
  constexpr std::size_t kN = static_cast<std::size_t>(N);
  double lane[kN][kSumLanes] = {};
  double v[kN];
  fsils_int i = begin;
  for (; i + kSumLanes <= end; i += kSumLanes) {
    for (int l = 0; l < kSumLanes; ++l) {
      body(i + l, v);
      for (int k = 0; k < N; ++k) {
        lane[k][l] += v[k];
      }
    }
  }
  for (int l = 0; i < end; ++i, ++l) {
    body(i, v);
    for (int k = 0; k < N; ++k) {
      lane[k][l] += v[k];
    }
  }
  for (int k = 0; k < N; ++k) {
    out[k] = combine_lanes(lane[k]);
  }
}

}  // namespace ordered_detail

/// N sums over the entries 0..n_sum-1 in the order above, fused with an update
/// of the entries 0..n_update-1.  body(i, v) updates entry i and writes the N
/// values of that entry that are summed to v[0..N-1]; sums[k] is the sum of the
/// v[k].  Entries from n_sum on are updated only (their values are not summed).
/// Each sum has the bits of the same sum computed alone.  The chunks may run on
/// several threads, so body must touch only entry i.
template <int N, class Body>
void ordered_sums(const fsils_int n_update, const fsils_int n_sum, Body&& body, double* sums)
{
  using BodyType = std::remove_reference_t<Body>;
  struct Context {
    BodyType* body;
    fsils_int n_sum;
    double* part;
  };
  constexpr std::size_t kN = static_cast<std::size_t>(N);
  const fsils_int chunks = (n_sum + kSumChunk - 1) / kSumChunk;
  constexpr std::size_t kStackChunks = 16;
  double stack_part[kStackChunks * kN];
  std::vector<double> heap_part;
  double* part = stack_part;
  if (static_cast<std::size_t>(chunks) > kStackChunks) {
    heap_part.resize(static_cast<std::size_t>(chunks) * kN);
    part = heap_part.data();
  }
  Context context{&body, n_sum, part};
  ordered_detail::for_each_chunk(chunks, n_sum, [](const fsils_int c, void* data) {
    auto& ctx = *static_cast<Context*>(data);
    ordered_detail::chunk_sums<N>(c * kSumChunk, std::min((c + 1) * kSumChunk, ctx.n_sum), *ctx.body,
                                  ctx.part + static_cast<std::size_t>(c) * kN);
  }, &context);
  for (std::size_t k = 0; k < kN; ++k) {
    sums[k] = 0.0;
  }
  for (fsils_int c = 0; c < chunks; ++c) {
    for (std::size_t k = 0; k < kN; ++k) {
      sums[k] += part[static_cast<std::size_t>(c) * kN + k];
    }
  }
  double unused[kN];
  for (fsils_int i = n_sum; i < n_update; ++i) {
    body(i, unused);
  }
}

/// The local inner product of the entries 0..n-1 of a and b, in the order above.
[[nodiscard]] double ordered_dot(const double* a, const double* b, fsils_int n);

/// w[i] = w[i] + c * x[i] for the entries 0..n_update-1 (w distinct from x), and
/// in the same pass the inner product of the updated w with y over the entries
/// 0..n_sum-1, in the order above: the bits of the axpy followed by
/// ordered_dot(y, w, n_sum).  y may be w itself (then the sum is |w|^2).
[[nodiscard]] double ordered_axpy_dot(double* w, const double* x, double c, const double* y, fsils_int n_update,
                                      fsils_int n_sum);

double fsils_dot_s(const fsils_int nNo, FSILS_commuType& commu, const Vector<double>& U, const Vector<double>& V);

double fsils_dot_v(const int dof, const fsils_int nNo, FSILS_commuType& commu, const Array<double>& U, const Array<double>& V);

double fsils_nc_dot_s(const fsils_int nNo, const Vector<double>& U, const Vector<double>& V);

double fsils_nc_dot_v(const int dof, const fsils_int nNo, const Array<double>& U, const Array<double>& V);

};

#endif  // FSI_LINEAR_SOLVER_DOT_H
