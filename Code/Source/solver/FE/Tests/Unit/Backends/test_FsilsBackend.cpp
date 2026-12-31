/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Assembly/AssemblyConstraintDistributor.h"
#include "Constraints/AffineConstraints.h"
#include "Analysis/SparseMatrixSummaryScanner.h"
#include "Backends/FSILS/FsilsMatrix.h"
#include "Backends/Interfaces/DofPermutation.h"
#include "Backends/FSILS/FsilsVector.h"
#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Utils/BackendOptions.h"
#include "Core/FEException.h"
#include "Sparsity/SparsityPattern.h"

#include "Backends/FSILS/FsilsDirectSolver.h"
#include "Backends/FSILS/FsilsFactory.h"
#include "Backends/FSILS/FsilsLinearSolver.h"
#include "Backends/FSILS/FsilsSystemDump.h"
#include "FsilsDirectSolveTestUtils.h"
#include "Backends/FSILS/liner_solver/add_bc_mul.h"
#include "Backends/FSILS/liner_solver/bcast.h"
#include "Backends/FSILS/liner_solver/bicgs.h"
#include "Backends/FSILS/liner_solver/block_schur_strategy_selector.h"
#include "Backends/FSILS/liner_solver/cgrad.h"
#include "Backends/FSILS/liner_solver/dot.h"
#include "Backends/FSILS/liner_solver/ge.h"
#include "Backends/FSILS/liner_solver/gmres.h"
#include "Backends/FSILS/liner_solver/norm.h"
#include "Backends/FSILS/liner_solver/ns_solver.h"
#include "Backends/FSILS/liner_solver/omp_la.h"
#include "Backends/FSILS/liner_solver/precond.h"
#include "Backends/FSILS/liner_solver/spar_mul.h"

#include "Array.h"
#include "Array3.h"
#include "Vector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <optional>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace svmp::FE::backends {

namespace {

[[maybe_unused]] sparsity::SparsityPattern make_2x2_pattern()
{
    sparsity::SparsityPattern p(2, 2);
    p.addEntry(0, 0);
    p.addEntry(0, 1);
    p.addEntry(1, 0);
    p.addEntry(1, 1);
    p.finalize();
    return p;
}

[[maybe_unused]] sparsity::SparsityPattern make_dense_pattern(GlobalIndex n)
{
    sparsity::SparsityPattern p(n, n);
    for (GlobalIndex r = 0; r < n; ++r) {
        for (GlobalIndex c = 0; c < n; ++c) {
            p.addEntry(r, c);
        }
    }
    p.finalize();
    return p;
}

class ScopedEnvVar final {
public:
    ScopedEnvVar(const char* key, const char* value) : key_(key)
    {
        if (const char* prior = std::getenv(key_)) {
            prior_value_ = std::string(prior);
        }
        ::setenv(key_, value, 1);
    }

    ~ScopedEnvVar()
    {
        if (prior_value_) {
            ::setenv(key_, prior_value_->c_str(), 1);
        } else {
            ::unsetenv(key_);
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    const char* key_{nullptr};
    std::optional<std::string> prior_value_{};
};

class ScopedUnsetEnvVar final {
public:
    explicit ScopedUnsetEnvVar(const char* key) : key_(key)
    {
        if (const char* prior = std::getenv(key_)) {
            prior_value_ = std::string(prior);
        }
        ::unsetenv(key_);
    }

    ~ScopedUnsetEnvVar()
    {
        if (prior_value_) {
            ::setenv(key_, prior_value_->c_str(), 1);
        }
    }

    ScopedUnsetEnvVar(const ScopedUnsetEnvVar&) = delete;
    ScopedUnsetEnvVar& operator=(const ScopedUnsetEnvVar&) = delete;

private:
    const char* key_{nullptr};
    std::optional<std::string> prior_value_{};
};

template <typename T>
class ScopedVectorLegacyStatics final {
public:
    ScopedVectorLegacyStatics()
        : num_allocated_(Vector<T>::num_allocated)
        , active_(Vector<T>::active)
        , memory_in_use_(Vector<T>::memory_in_use)
        , memory_returned_(Vector<T>::memory_returned)
        , write_enabled_(Vector<T>::write_enabled)
        , show_index_check_message_(Vector<T>::show_index_check_message)
    {
    }

    ~ScopedVectorLegacyStatics()
    {
        Vector<T>::num_allocated = num_allocated_;
        Vector<T>::active = active_;
        Vector<T>::memory_in_use = memory_in_use_;
        Vector<T>::memory_returned = memory_returned_;
        Vector<T>::write_enabled = write_enabled_;
        Vector<T>::show_index_check_message = show_index_check_message_;
    }

    ScopedVectorLegacyStatics(const ScopedVectorLegacyStatics&) = delete;
    ScopedVectorLegacyStatics& operator=(const ScopedVectorLegacyStatics&) = delete;

private:
    int num_allocated_{0};
    int active_{0};
    double memory_in_use_{0.0};
    double memory_returned_{0.0};
    bool write_enabled_{false};
    bool show_index_check_message_{true};
};

template <typename T>
class ScopedArrayLegacyStatics final {
public:
    ScopedArrayLegacyStatics()
        : id_(Array<T>::id)
        , num_allocated_(Array<T>::num_allocated)
        , active_(Array<T>::active)
        , memory_in_use_(Array<T>::memory_in_use)
        , memory_returned_(Array<T>::memory_returned)
        , write_enabled_(Array<T>::write_enabled)
        , show_index_check_message_(Array<T>::show_index_check_message)
    {
    }

    ~ScopedArrayLegacyStatics()
    {
        Array<T>::id = id_;
        Array<T>::num_allocated = num_allocated_;
        Array<T>::active = active_;
        Array<T>::memory_in_use = memory_in_use_;
        Array<T>::memory_returned = memory_returned_;
        Array<T>::write_enabled = write_enabled_;
        Array<T>::show_index_check_message = show_index_check_message_;
    }

    ScopedArrayLegacyStatics(const ScopedArrayLegacyStatics&) = delete;
    ScopedArrayLegacyStatics& operator=(const ScopedArrayLegacyStatics&) = delete;

private:
    int id_{0};
    int num_allocated_{0};
    int active_{0};
    double memory_in_use_{0.0};
    double memory_returned_{0.0};
    bool write_enabled_{false};
    bool show_index_check_message_{true};
};

template <typename T>
class ScopedArray3LegacyStatics final {
public:
    ScopedArray3LegacyStatics()
        : num_allocated_(Array3<T>::num_allocated)
        , active_(Array3<T>::active)
        , memory_in_use_(Array3<T>::memory_in_use)
        , memory_returned_(Array3<T>::memory_returned)
        , write_enabled_(Array3<T>::write_enabled)
        , show_index_check_message_(Array3<T>::show_index_check_message)
    {
    }

    ~ScopedArray3LegacyStatics()
    {
        Array3<T>::num_allocated = num_allocated_;
        Array3<T>::active = active_;
        Array3<T>::memory_in_use = memory_in_use_;
        Array3<T>::memory_returned = memory_returned_;
        Array3<T>::write_enabled = write_enabled_;
        Array3<T>::show_index_check_message = show_index_check_message_;
    }

    ScopedArray3LegacyStatics(const ScopedArray3LegacyStatics&) = delete;
    ScopedArray3LegacyStatics& operator=(const ScopedArray3LegacyStatics&) = delete;

private:
    int num_allocated_{0};
    int active_{0};
    double memory_in_use_{0.0};
    double memory_returned_{0.0};
    bool write_enabled_{false};
    bool show_index_check_message_{true};
};

template <typename T>
void resetVectorLegacyStatics()
{
    Vector<T>::num_allocated = 0;
    Vector<T>::active = 0;
    Vector<T>::memory_in_use = 0.0;
    Vector<T>::memory_returned = 0.0;
    Vector<T>::write_enabled = false;
    Vector<T>::show_index_check_message = true;
}

template <typename T>
void resetArrayLegacyStatics()
{
    Array<T>::id = 0;
    Array<T>::num_allocated = 0;
    Array<T>::active = 0;
    Array<T>::memory_in_use = 0.0;
    Array<T>::memory_returned = 0.0;
    Array<T>::write_enabled = false;
    Array<T>::show_index_check_message = true;
}

template <typename T>
void resetArray3LegacyStatics()
{
    Array3<T>::num_allocated = 0;
    Array3<T>::active = 0;
    Array3<T>::memory_in_use = 0.0;
    Array3<T>::memory_returned = 0.0;
    Array3<T>::write_enabled = false;
    Array3<T>::show_index_check_message = true;
}

std::shared_ptr<DofPermutation> makeIdentityPermutation(GlobalIndex size)
{
    auto permutation = std::make_shared<DofPermutation>();
    permutation->forward.resize(static_cast<std::size_t>(size));
    permutation->inverse.resize(static_cast<std::size_t>(size));
    permutation->owner_rank.resize(static_cast<std::size_t>(size), 0);
    for (GlobalIndex i = 0; i < size; ++i) {
        permutation->forward[static_cast<std::size_t>(i)] = i;
        permutation->inverse[static_cast<std::size_t>(i)] = i;
    }
    return permutation;
}

std::shared_ptr<DofPermutation> makePermutation(std::vector<GlobalIndex> forward)
{
    auto permutation = std::make_shared<DofPermutation>();
    permutation->forward = std::move(forward);
    permutation->inverse.assign(permutation->forward.size(), INVALID_GLOBAL_INDEX);
    permutation->owner_rank.assign(permutation->forward.size(), 0);
    for (GlobalIndex fe_dof = 0; fe_dof < static_cast<GlobalIndex>(permutation->forward.size()); ++fe_dof) {
        const auto backend_dof = permutation->forward[static_cast<std::size_t>(fe_dof)];
        if (backend_dof < 0 ||
            static_cast<std::size_t>(backend_dof) >= permutation->inverse.size()) {
            continue;
        }
        permutation->inverse[static_cast<std::size_t>(backend_dof)] = fe_dof;
    }
    return permutation;
}

void addRankOneContributionSerial(FsilsFactory& factory,
                                  GenericVector& y,
                                  GenericVector& x,
                                  std::span<const RankOneUpdate> updates)
{
    if (updates.empty()) {
        return;
    }

    auto corr = factory.createVector(y.size());
    corr->zero();
    auto view = corr->createAssemblyView();
    ASSERT_NE(view, nullptr);
    view->beginAssemblyPhase();

    auto x_view = x.createAssemblyView();
    ASSERT_NE(x_view, nullptr);
    for (const auto& update : updates) {
        Real dot = 0.0;
        for (const auto& [dof, val] : update.v) {
            dot += val * x_view->getVectorEntry(dof);
        }
        const Real scale = update.sigma * dot;
        if (std::abs(scale) <= Real(1e-30)) {
            continue;
        }
        for (const auto& [dof, val] : update.v) {
            view->addVectorEntry(dof, scale * val, assembly::AddMode::Add);
        }
    }
    view->finalizeAssembly();

    auto ys = y.localSpan();
    const auto cs = corr->localSpan();
    ASSERT_EQ(ys.size(), cs.size());
    for (std::size_t i = 0; i < ys.size(); ++i) {
        ys[i] += cs[i];
    }
}

void addReducedFieldContributionSerial(FsilsFactory& factory,
                                       GenericVector& y,
                                       GenericVector& x,
                                       std::span<const ReducedFieldUpdate> updates)
{
    if (updates.empty()) {
        return;
    }

    auto corr = factory.createVector(y.size());
    corr->zero();
    auto view = corr->createAssemblyView();
    ASSERT_NE(view, nullptr);
    view->beginAssemblyPhase();

    auto x_view = x.createAssemblyView();
    ASSERT_NE(x_view, nullptr);
    for (const auto& update : updates) {
        Real dot = 0.0;
        for (const auto& [dof, val] : update.right) {
            dot += val * x_view->getVectorEntry(dof);
        }
        const Real scale = update.sigma * dot;
        if (std::abs(scale) <= Real(1e-30)) {
            continue;
        }
        for (const auto& [dof, val] : update.left) {
            view->addVectorEntry(dof, scale * val, assembly::AddMode::Add);
        }
    }
    view->finalizeAssembly();

    auto ys = y.localSpan();
    const auto cs = corr->localSpan();
    ASSERT_EQ(ys.size(), cs.size());
    for (std::size_t i = 0; i < ys.size(); ++i) {
        ys[i] += cs[i];
    }
}

Real fullOperatorRelativeResidualSerial(FsilsFactory& factory,
                                        const GenericMatrix& A,
                                        GenericVector& x,
                                        const GenericVector& b,
                                        std::span<const RankOneUpdate> updates)
{
    auto Ax = factory.createVector(b.size());
    A.mult(x, *Ax);
    addRankOneContributionSerial(factory, *Ax, x, updates);

    auto r = factory.createVector(b.size());
    auto rs = r->localSpan();
    const auto bs = b.localSpan();
    const auto axs = Ax->localSpan();
    EXPECT_EQ(rs.size(), bs.size());
    EXPECT_EQ(rs.size(), axs.size());
    if (rs.size() != bs.size() || rs.size() != axs.size()) {
        return std::numeric_limits<Real>::infinity();
    }
    for (std::size_t i = 0; i < rs.size(); ++i) {
        rs[i] = bs[i] - axs[i];
    }

    return r->norm() / std::max<Real>(b.norm(), 1e-30);
}

Real fullOperatorRelativeResidualSerial(FsilsFactory& factory,
                                        const GenericMatrix& A,
                                        GenericVector& x,
                                        const GenericVector& b,
                                        std::span<const ReducedFieldUpdate> updates)
{
    auto Ax = factory.createVector(b.size());
    A.mult(x, *Ax);
    addReducedFieldContributionSerial(factory, *Ax, x, updates);

    auto r = factory.createVector(b.size());
    auto rs = r->localSpan();
    const auto bs = b.localSpan();
    const auto axs = Ax->localSpan();
    EXPECT_EQ(rs.size(), bs.size());
    EXPECT_EQ(rs.size(), axs.size());
    if (rs.size() != bs.size() || rs.size() != axs.size()) {
        return std::numeric_limits<Real>::infinity();
    }
    for (std::size_t i = 0; i < rs.size(); ++i) {
        rs[i] = bs[i] - axs[i];
    }

    return r->norm() / std::max<Real>(b.norm(), 1e-30);
}

void expectVectorMatches(std::span<const Real> actual,
                         std::span<const Real> expected,
                         Real tol = 1e-12)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol) << "mismatch at dof " << i;
    }
}

struct DenseFsilsCsrFixture {
    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    Array<fe_fsi_linear_solver::fsils_int> row_ptr;
    Vector<fe_fsi_linear_solver::fsils_int> col_ptr;
    Vector<fe_fsi_linear_solver::fsils_int> diag_ptr;
    std::vector<fe_fsi_linear_solver::fsils_int> entry_row;
};

DenseFsilsCsrFixture makeDenseFsilsCsr(fe_fsi_linear_solver::fsils_int n_nodes,
                                       fe_fsi_linear_solver::fsils_int owned_nodes)
{
    DenseFsilsCsrFixture fixture{
        .row_ptr = Array<fe_fsi_linear_solver::fsils_int>(2, static_cast<int>(n_nodes)),
        .col_ptr = Vector<fe_fsi_linear_solver::fsils_int>(static_cast<int>(n_nodes * n_nodes)),
        .diag_ptr = Vector<fe_fsi_linear_solver::fsils_int>(static_cast<int>(n_nodes)),
        .entry_row = std::vector<fe_fsi_linear_solver::fsils_int>(static_cast<std::size_t>(n_nodes * n_nodes), 0),
    };

    fixture.lhs.gnNo = n_nodes;
    fixture.lhs.nNo = n_nodes;
    fixture.lhs.mynNo = owned_nodes;
    fixture.lhs.nnz = n_nodes * n_nodes;
    fixture.lhs.nFaces = 0;
    fixture.lhs.commu.task = 0;
    fixture.lhs.commu.master = 0;
    fixture.lhs.commu.masF = 1;
    fixture.lhs.commu.nTasks = 1;
    fixture.lhs.commu.comm = MPI_COMM_SELF;

    fe_fsi_linear_solver::fsils_int entry = 0;
    for (fe_fsi_linear_solver::fsils_int row = 0; row < n_nodes; ++row) {
        fixture.row_ptr(0, static_cast<int>(row)) = entry;
        for (fe_fsi_linear_solver::fsils_int col = 0; col < n_nodes; ++col) {
            fixture.col_ptr(static_cast<int>(entry)) = col;
            fixture.entry_row[static_cast<std::size_t>(entry)] = row;
            if (row == col) {
                fixture.diag_ptr(static_cast<int>(row)) = entry;
            }
            ++entry;
        }
        fixture.row_ptr(1, static_cast<int>(row)) = entry - 1;
    }

    return fixture;
}

std::vector<Real> denseVvReference(const DenseFsilsCsrFixture& fixture,
                                   int dof,
                                   const Array<Real>& values,
                                   const Array<Real>& input)
{
    std::vector<Real> expected(static_cast<std::size_t>(fixture.lhs.nNo * dof), 0.0);
    for (fe_fsi_linear_solver::fsils_int row = 0; row < fixture.lhs.mynNo; ++row) {
        for (fe_fsi_linear_solver::fsils_int entry = fixture.row_ptr(0, static_cast<int>(row));
             entry <= fixture.row_ptr(1, static_cast<int>(row));
             ++entry) {
            const auto col = fixture.col_ptr(static_cast<int>(entry));
            for (int out = 0; out < dof; ++out) {
                Real sum = 0.0;
                for (int in = 0; in < dof; ++in) {
                    sum += values(out * dof + in, static_cast<int>(entry)) *
                           input(in, static_cast<int>(col));
                }
                expected[static_cast<std::size_t>(row * dof + out)] += sum;
            }
        }
    }
    return expected;
}

void expectArrayMatchesFlat(const Array<Real>& actual,
                            std::span<const Real> expected,
                            Real tol = 1e-12)
{
    ASSERT_EQ(static_cast<std::size_t>(actual.size()), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual(static_cast<int>(i)), expected[i], tol) << "flat index " << i;
    }
}

fe_fsi_linear_solver::FSILS_commuType makeSelfCommu()
{
    fe_fsi_linear_solver::FSILS_commuType commu{};
    commu.task = 0;
    commu.master = 0;
    commu.masF = 1;
    commu.nTasks = 1;
    commu.comm = MPI_COMM_SELF;
    return commu;
}

Real arrayValue(int node, int comp, Real seed)
{
    const Real signed_scale = ((node + comp) % 2 == 0) ? Real(1.0) : Real(-1.0);
    return signed_scale * (seed + Real(0.37) * Real(node + 1) + Real(0.11) * Real(comp + 2));
}

Real referenceDotOwned(const Array<Real>& a,
                       const Array<Real>& b,
                       int dof,
                       int owned_nodes)
{
    Real sum = 0.0;
    for (int node = 0; node < owned_nodes; ++node) {
        for (int comp = 0; comp < dof; ++comp) {
            sum += a(comp, node) * b(comp, node);
        }
    }
    return sum;
}

Real referenceNormOwned(const Array<Real>& a, int dof, int owned_nodes)
{
    return std::sqrt(referenceDotOwned(a, a, dof, owned_nodes));
}

void fillGmresBasis(Array3<Real>& basis, int dof, int n_nodes, int n_slices)
{
    for (int s = 0; s < n_slices; ++s) {
        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                basis(comp, node, s) =
                    arrayValue(node, comp, Real(0.2) * Real(s + 1)) +
                    Real(0.03) * Real((s + 1) * (comp + 1));
            }
        }
    }
}

// Sparse FSILS CSR with rows of different lengths (diagonal included,
// columns sorted); owned_nodes < n_nodes leaves ghost rows.
DenseFsilsCsrFixture makeSparseFsilsCsr(int n_nodes, int owned_nodes, unsigned seed)
{
    using fe_fsi_linear_solver::fsils_int;
    std::mt19937 rng(seed);
    std::vector<std::vector<fsils_int>> row_cols(static_cast<std::size_t>(n_nodes));
    fsils_int total = 0;
    for (int row = 0; row < n_nodes; ++row) {
        auto& cols = row_cols[static_cast<std::size_t>(row)];
        cols.push_back(row);
        const unsigned density = 2u + static_cast<unsigned>(row % 4);
        for (int col = 0; col < n_nodes; ++col) {
            if (col != row && rng() % density == 0) {
                cols.push_back(col);
            }
        }
        std::sort(cols.begin(), cols.end());
        total += static_cast<fsils_int>(cols.size());
    }

    DenseFsilsCsrFixture fixture{
        .row_ptr = Array<fsils_int>(2, n_nodes),
        .col_ptr = Vector<fsils_int>(static_cast<int>(total)),
        .diag_ptr = Vector<fsils_int>(n_nodes),
        .entry_row = std::vector<fsils_int>(static_cast<std::size_t>(total), 0),
    };
    fixture.lhs.gnNo = n_nodes;
    fixture.lhs.nNo = n_nodes;
    fixture.lhs.mynNo = owned_nodes;
    fixture.lhs.nnz = total;
    fixture.lhs.nFaces = 0;
    fixture.lhs.commu.task = 0;
    fixture.lhs.commu.master = 0;
    fixture.lhs.commu.masF = 1;
    fixture.lhs.commu.nTasks = 1;
    fixture.lhs.commu.comm = MPI_COMM_SELF;

    fsils_int entry = 0;
    for (int row = 0; row < n_nodes; ++row) {
        fixture.row_ptr(0, row) = entry;
        for (const fsils_int col : row_cols[static_cast<std::size_t>(row)]) {
            fixture.col_ptr(static_cast<int>(entry)) = col;
            fixture.entry_row[static_cast<std::size_t>(entry)] = row;
            if (col == row) {
                fixture.diag_ptr(row) = entry;
            }
            ++entry;
        }
        fixture.row_ptr(1, row) = entry - 1;
    }
    return fixture;
}

// Finite values with signed zeros and subnormals mixed in, over several
// decades (IEEE corner cases for the bit-for-bit kernel tests).
Real cornerCaseValue(std::mt19937_64& rng)
{
    std::normal_distribution<Real> normal(0.0, 1.0);
    switch (rng() % 10) {
        case 0: return Real(-0.0);
        case 1: return Real(0.0);
        case 2: return std::numeric_limits<Real>::denorm_min() * Real(1 + rng() % 5);
        case 3: return -std::numeric_limits<Real>::denorm_min() * Real(1 + rng() % 3);
        default: return normal(rng) * std::pow(Real(10.0), Real(static_cast<int>(rng() % 9) - 4));
    }
}

void expectSameBits(const Real* actual, const Real* expected, std::size_t n, const std::string& what)
{
    int reported = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::memcmp(actual + i, expected + i, sizeof(Real)) != 0 && reported++ < 5) {
            ADD_FAILURE() << what << ": bits differ at flat index " << i << ": " << std::hexfloat
                          << actual[i] << " vs " << expected[i] << std::defaultfloat;
        }
    }
}

void expectSameBits(const Array<Real>& actual, const Array<Real>& expected, const std::string& what)
{
    ASSERT_EQ(actual.size(), expected.size()) << what;
    expectSameBits(actual.data(), expected.data(), static_cast<std::size_t>(actual.size()), what);
}

// Restores the OpenMP thread count of the test process.
class OmpThreadCountGuard {
public:
    OmpThreadCountGuard()
    {
#ifdef _OPENMP
        saved_ = omp_get_max_threads();
#endif
    }
    ~OmpThreadCountGuard()
    {
#ifdef _OPENMP
        omp_set_num_threads(saved_);
#endif
    }
    static void set(int threads)
    {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
    }

private:
    int saved_{1};
};

TEST(FsilsBackendLegacyKernels, GalerkinCoefficientsScaleWithTheResidual)
{
    // Gram matrix of (2,0) and (1,1), with known solution (2,-1)*scale.
    Array<double> gram(2, 2);
    gram(0, 0) = 4;
    gram(0, 1) = gram(1, 0) = gram(1, 1) = 2;
    for (const double scale : {1.0, 1e8, 1e-12}) {
        Vector<double> rhs(2);
        rhs(0) = 6 * scale;
        rhs(1) = 2 * scale;
        ASSERT_TRUE(ge::ge(2, 2, gram, rhs)) << scale;
        EXPECT_NEAR(rhs(0) / scale, 2, 1e-13);
        EXPECT_NEAR(rhs(1) / scale, -1, 1e-13);
    }
}

TEST(FsilsBackendLegacyKernels, EffectiveTimeStepStoresPositiveFiniteValuesAndFallsBack)
{
    SolverOptions opts;
    FsilsLinearSolver solver(opts);

    EXPECT_NEAR(solver.effectiveTimeStepForTesting(), 1.0, 0.0);

    solver.setEffectiveTimeStep(0.125);
    EXPECT_NEAR(solver.effectiveTimeStepForTesting(), 0.125, 0.0);

    solver.setEffectiveTimeStep(0.0);
    EXPECT_NEAR(solver.effectiveTimeStepForTesting(), 1.0, 0.0);

    solver.setEffectiveTimeStep(-2.0);
    EXPECT_NEAR(solver.effectiveTimeStepForTesting(), 1.0, 0.0);

    solver.setEffectiveTimeStep(std::numeric_limits<double>::infinity());
    EXPECT_NEAR(solver.effectiveTimeStepForTesting(), 1.0, 0.0);

    solver.setEffectiveTimeStep(std::numeric_limits<double>::quiet_NaN());
    EXPECT_NEAR(solver.effectiveTimeStepForTesting(), 1.0, 0.0);
}

TEST(FsilsBackendLegacyKernels, EffectiveTimeStepStageScalingPreservesExternalBlockSchurOperator)
{
    ScopedEnvVar enable_stage_scaling("SVMP_FSILS_ENABLE_BLOCKSCHUR_STAGE_SCALING", "1");
    ScopedUnsetEnvVar disable_stage_scaling("SVMP_FSILS_DISABLE_BLOCKSCHUR_STAGE_SCALING");

    constexpr Real dt_eff = 0.25;
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);
    auto x = factory.createVector(3);
    auto x_exact = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    {
        auto xs = x_exact->localSpan();
        ASSERT_EQ(xs.size(), 3u);
        xs[0] = 1.0;
        xs[1] = -0.5;
        xs[2] = 0.25;
    }

    RankOneUpdate upd{};
    upd.sigma = 80.0;
    upd.active_components = {0, 1};
    upd.v = {
        {0, 0.20},
        {1, -0.10},
    };

    A->mult(*x_exact, *b);
    addRankOneContributionSerial(factory, *b, *x_exact, std::span<const RankOneUpdate>(&upd, 1));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-12;
    opts.max_iter = 30;
    opts.krylov_dim = 50;
    opts.fsils_blockschur_gm_max_iter = 160;
    opts.fsils_blockschur_cg_max_iter = 160;
    opts.fsils_blockschur_gm_rel_tol = 1e-10;
    opts.fsils_blockschur_cg_rel_tol = 1e-10;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    ASSERT_TRUE(solver->supportsNativeRankOneUpdates());
    solver->setEffectiveTimeStep(dt_eff);
    solver->setRankOneUpdates(std::span<const RankOneUpdate>(&upd, 1));

    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged) << rep.message;

    const Real unscaled_rel = fullOperatorRelativeResidualSerial(
        factory, *A, *x, *b, std::span<const RankOneUpdate>(&upd, 1));
    EXPECT_LE(unscaled_rel, 1e-8);

    RankOneUpdate incorrectly_scaled = upd;
    incorrectly_scaled.sigma *= dt_eff;
    const Real scaled_rel = fullOperatorRelativeResidualSerial(
        factory, *A, *x, *b, std::span<const RankOneUpdate>(&incorrectly_scaled, 1));
    EXPECT_GT(scaled_rel, unscaled_rel * Real(100.0));
}

TEST(FsilsBackendLegacyKernels, BcastSerialPathLeavesScalarAndVectorsUnchanged)
{
    auto commu = makeSelfCommu();

    double scalar = -3.25;
    bcast::fsils_bcast(scalar, commu);
    EXPECT_DOUBLE_EQ(scalar, -3.25);

    Vector<Real> legacy_vec(4);
    for (int i = 0; i < legacy_vec.size(); ++i) {
        legacy_vec(i) = Real(1.0 + 0.25 * i);
    }
    bcast::fsils_bcast_v(legacy_vec.size(), legacy_vec, commu);
    for (int i = 0; i < legacy_vec.size(); ++i) {
        EXPECT_DOUBLE_EQ(legacy_vec(i), Real(1.0 + 0.25 * i));
    }

    std::vector<Real> std_vec{2.0, -4.0, 8.0};
    bcast::fsils_bcast_v(static_cast<int>(std_vec.size()), std_vec, commu);
    ASSERT_EQ(std_vec.size(), 3u);
    EXPECT_DOUBLE_EQ(std_vec[0], 2.0);
    EXPECT_DOUBLE_EQ(std_vec[1], -4.0);
    EXPECT_DOUBLE_EQ(std_vec[2], 8.0);
}

TEST(FsilsBackendLegacyKernels, DotNormAndOmpSumVectorKernelsMatchReferences)
{
    auto commu = makeSelfCommu();
    constexpr int n_nodes = 5;
    constexpr int owned_nodes = 3;

    for (const int dof : {1, 2, 3, 4, 5}) {
        SCOPED_TRACE(::testing::Message() << "dof=" << dof);
        Array<Real> a(dof, n_nodes);
        Array<Real> b(dof, n_nodes);
        Array<Real> original(dof, n_nodes);

        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                a(comp, node) = arrayValue(node, comp, 0.5);
                b(comp, node) = arrayValue(node, comp, -0.25);
                original(comp, node) = a(comp, node);
            }
        }
        for (int node = owned_nodes; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                a(comp, node) = Real(1.0e6 + 100.0 * comp + node);
                b(comp, node) = Real(-2.0e6 - 50.0 * comp - node);
                original(comp, node) = a(comp, node);
            }
        }

        const Real dot_ref = referenceDotOwned(a, b, dof, owned_nodes);
        EXPECT_NEAR(dot::fsils_nc_dot_v(dof, owned_nodes, a, b), dot_ref, 1e-12);

        const Real norm_ref = referenceNormOwned(a, dof, owned_nodes);
        EXPECT_NEAR(norm::fsi_ls_normv(dof, owned_nodes, commu, a), norm_ref, 1e-12);

        constexpr Real scale = -0.375;
        omp_la::omp_sum_v(dof, n_nodes, scale, a, b);
        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                const Real expected = original(comp, node) + scale * b(comp, node);
                EXPECT_NEAR(a(comp, node), expected, 1e-14)
                    << "node=" << node << " comp=" << comp;
            }
        }

        omp_la::omp_sum_v(dof, n_nodes, 0.0, a, b);
        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                const Real expected = original(comp, node) + scale * b(comp, node);
                EXPECT_NEAR(a(comp, node), expected, 1e-14)
                    << "zero-scale node=" << node << " comp=" << comp;
            }
        }
    }
}

// The fixed order of the FSILS inner products, written out: chunks of 4096
// entries, entry i to lane i mod 8, the lanes combined pairwise, the chunk
// sums added in order.
Real referenceOrderedDot(const Real* a, const Real* b, std::int64_t n)
{
    Real total = 0.0;
    for (std::int64_t c0 = 0; c0 < n; c0 += 4096) {
        Real lane[8] = {};
        for (std::int64_t i = c0; i < std::min<std::int64_t>(c0 + 4096, n); ++i) {
            lane[i % 8] += a[i] * b[i];
        }
        total += ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    }
    return total;
}

// Values spread over many binary orders of magnitude and both signs, so that
// any other summation order changes the last bits.
std::vector<Real> spreadValues(std::size_t n, std::uint64_t seed)
{
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<Real> mant(-1.0, 1.0);
    std::uniform_int_distribution<int> expo(-20, 20);
    std::vector<Real> v(n);
    for (auto& x : v) {
        x = std::ldexp(mant(gen), expo(gen));
    }
    return v;
}

TEST(FsilsBackendLegacyKernels, InnerProductsFollowTheFixedChunkAndLaneOrderForAnyThreadCount)
{
    OmpThreadCountGuard thread_guard;
    const auto a = spreadValues(40000, 11);
    const auto b = spreadValues(40000, 12);
    for (const std::int64_t n : {0, 1, 7, 8, 9, 31, 4095, 4096, 4097, 12289, 40000}) {
        SCOPED_TRACE(::testing::Message() << "n=" << n);
        const Real expected = referenceOrderedDot(a.data(), b.data(), n);
        for (const int threads : {1, 2, 3, 4}) {
            OmpThreadCountGuard::set(threads);
            const Real actual = dot::ordered_dot(a.data(), b.data(), n);
            expectSameBits(&actual, &expected, 1, "threads " + std::to_string(threads));
            Real sums[2];
            dot::ordered_sums<2>(n, n, [&](std::int64_t i, Real* v) {
                v[0] = a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(i)];
                v[1] = b[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(i)];
            }, sums);
            const Real expected_bb = referenceOrderedDot(b.data(), b.data(), n);
            expectSameBits(&sums[0], &expected, 1, "fused sum 0");
            expectSameBits(&sums[1], &expected_bb, 1, "fused sum 1");
        }
    }

    // The container entry points use the same order over their owned entries.
    OmpThreadCountGuard::set(1);
    auto commu = makeSelfCommu();
    Vector<Real> u(12289), w(12289);
    std::copy(a.begin(), a.begin() + 12289, u.data());
    std::copy(b.begin(), b.begin() + 12289, w.data());
    const Real owned = referenceOrderedDot(a.data(), b.data(), 12000);
    const Real nc = dot::fsils_nc_dot_s(12000, u, w);
    const Real global = dot::fsils_dot_s(12000, commu, u, w);
    expectSameBits(&nc, &owned, 1, "fsils_nc_dot_s");
    expectSameBits(&global, &owned, 1, "fsils_dot_s");
}

TEST(FsilsBackendLegacyKernels, ElementwiseVectorKernelsKeepTheirEntrywiseBits)
{
    OmpThreadCountGuard thread_guard;
    constexpr int n = 20011;
    constexpr int dof = 3;
    const auto a = spreadValues(n * dof, 31);
    const auto b = spreadValues(n * dof, 32);
    const auto c = spreadValues(n * dof, 33);
    constexpr Real alpha = -0.6180339887498949;
    constexpr Real beta = 1.4142135623730951;
    auto fill = [](Vector<Real>& v, const std::vector<Real>& src) { std::copy(src.begin(), src.begin() + v.size(), v.data()); };
    auto fillA = [](Array<Real>& v, const std::vector<Real>& src) { std::copy(src.begin(), src.begin() + v.size(), v.data()); };
    for (const int threads : {1, 4}) {
        SCOPED_TRACE(::testing::Message() << "threads=" << threads);
        OmpThreadCountGuard::set(threads);
        Vector<Real> A(n), B(n), C(n), Y(n);
        fill(A, a); fill(B, b); fill(C, c);
        std::vector<Real> ref(static_cast<std::size_t>(n));

        Y = A;
        omp_la::omp_mul_s(n, alpha, Y);
        for (int i = 0; i < n; ++i) ref[static_cast<std::size_t>(i)] = alpha * a[static_cast<std::size_t>(i)];
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_mul_s");

        Y = A;
        omp_la::omp_sum_s(n, alpha, Y, B);
        for (int i = 0; i < n; ++i) ref[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] + alpha * b[static_cast<std::size_t>(i)];
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_sum_s");

        omp_la::omp_axpby_s(n, Y, A, alpha, B);
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_axpby_s");
        Y = A;
        omp_la::omp_axpby_s(n, Y, Y, alpha, B);  // output aliases the first input
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_axpby_s in place");
        Y = B;
        omp_la::omp_axpby_s(n, Y, A, alpha, Y);  // output aliases the second input
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_axpby_s on its second input");

        omp_la::omp_axpbypgz_s(n, Y, A, alpha, B, beta, C);
        for (int i = 0; i < n; ++i) {
            ref[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] + alpha * b[static_cast<std::size_t>(i)] + beta * c[static_cast<std::size_t>(i)];
        }
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_axpbypgz_s");
        Y = A;
        omp_la::omp_axpbypgz_s(n, Y, Y, alpha, B, beta, C);
        expectSameBits(Y.data(), ref.data(), ref.size(), "omp_axpbypgz_s in place");

        Array<Real> AV(dof, n), BV(dof, n), CV(dof, n), YV(dof, n);
        fillA(AV, a); fillA(BV, b); fillA(CV, c);
        std::vector<Real> refv(static_cast<std::size_t>(n * dof));
        omp_la::omp_axpby_v(dof, n, YV, AV, alpha, BV);
        for (int i = 0; i < n * dof; ++i) refv[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] + alpha * b[static_cast<std::size_t>(i)];
        expectSameBits(YV.data(), refv.data(), refv.size(), "omp_axpby_v");
        omp_la::omp_axpbypgz_v(dof, n, YV, AV, alpha, BV, beta, CV);
        for (int i = 0; i < n * dof; ++i) {
            refv[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] + alpha * b[static_cast<std::size_t>(i)] + beta * c[static_cast<std::size_t>(i)];
        }
        expectSameBits(YV.data(), refv.data(), refv.size(), "omp_axpbypgz_v");
    }
}

TEST(FsilsBackendLegacyKernels, ArnoldiStepIsModifiedGramSchmidtOverFlatColumnsBitwise)
{
    OmpThreadCountGuard thread_guard;
    auto commu = makeSelfCommu();
    // More owned entries than the threaded threshold, and ghost entries past
    // them that are updated but never summed.
    constexpr std::int64_t n_all = 12500;
    constexpr std::int64_t n_owned = 12300;
    constexpr std::int64_t ld = n_all + 3;
    constexpr int count = 6;
    std::mt19937_64 gen(41);
    std::uniform_real_distribution<Real> unit(-1.0, 1.0);
    // An orthonormal set over the owned entries; the ghost entries carry
    // arbitrary copies.
    std::vector<Real> basis(static_cast<std::size_t>(ld * count));
    for (auto& x : basis) x = unit(gen);
    auto col = [&](int j) { return basis.data() + static_cast<std::size_t>(j) * ld; };
    for (int j = 0; j < count; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                const Real r = referenceOrderedDot(col(k), col(j), n_owned);
                for (std::int64_t i = 0; i < n_all; ++i) col(j)[i] -= r * col(k)[i];
            }
        }
        const Real nrm = std::sqrt(referenceOrderedDot(col(j), col(j), n_owned));
        for (std::int64_t i = 0; i < n_all; ++i) col(j)[i] /= nrm;
    }
    const auto w0 = spreadValues(static_cast<std::size_t>(n_all), 43);

    // Modified Gram-Schmidt written out as separate passes: the product with
    // column j, then the axpy w = w + (-h_j) column_j on every entry, then |w|.
    std::vector<Real> w_ref = w0;
    std::vector<Real> h_ref(count, 0.0);
    for (int j = 0; j < count; ++j) {
        h_ref[static_cast<std::size_t>(j)] = referenceOrderedDot(col(j), w_ref.data(), n_owned);
        const Real coefficient = -h_ref[static_cast<std::size_t>(j)];
        for (std::int64_t i = 0; i < n_all; ++i) {
            w_ref[static_cast<std::size_t>(i)] = w_ref[static_cast<std::size_t>(i)] + coefficient * col(j)[i];
        }
    }
    const Real norm_ref = std::sqrt(std::max(Real(0), referenceOrderedDot(w_ref.data(), w_ref.data(), n_owned)));

    for (const int threads : {1, 4}) {
        SCOPED_TRACE(::testing::Message() << "threads=" << threads);
        OmpThreadCountGuard::set(threads);
        std::vector<Real> w = w0;
        std::vector<Real> h(count, 0.0);
        const Real norm = gmres::orthogonalize_against_columns(basis.data(), ld, count - 1, w.data(), n_all, n_owned,
                                                               commu, h.data());
        expectSameBits(h.data(), h_ref.data(), h.size(), "coefficients");
        expectSameBits(w.data(), w_ref.data(), w.size(), "projected vector, ghost entries included");
        expectSameBits(&norm, &norm_ref, 1, "returned norm");
        for (int j = 0; j < count; ++j) {
            EXPECT_LE(std::abs(referenceOrderedDot(col(j), w.data(), n_owned)), 1e-12 * norm) << "column " << j;
        }
    }
}

// A scalar dense FSILS system on one rank: nNo nodes, all owned, rowPtr and
// colPtr in the lhs.
DenseFsilsCsrFixture makeDenseScalarLhs(fe_fsi_linear_solver::fsils_int n)
{
    auto fixture = makeDenseFsilsCsr(n, n);
    fixture.lhs.rowPtr = fixture.row_ptr;
    fixture.lhs.colPtr = fixture.col_ptr;
    fixture.lhs.diagPtr = fixture.diag_ptr;
    return fixture;
}

void addCoupledFace(fe_fsi_linear_solver::FSILS_lhsType& lhs, int nsd, const std::vector<int>& nodes, Real res)
{
    lhs.face.emplace_back();
    lhs.nFaces = static_cast<int>(lhs.face.size());
    auto& face = lhs.face.back();
    face.coupledFlag = true;
    face.sharedFlag = false;
    face.incFlag = true;
    face.bGrp = fe_fsi_linear_solver::BcType::BC_TYPE_Neu;
    face.dof = nsd;
    face.res = res;
    face.nNo = static_cast<int>(nodes.size());
    face.glob = Vector<int>(face.nNo);
    face.valM = Array<Real>(nsd, face.nNo);
    for (int a = 0; a < face.nNo; ++a) {
        face.glob(a) = nodes[static_cast<std::size_t>(a)];
        for (int c = 0; c < nsd; ++c) {
            face.valM(c, a) = 0.1 * Real(c + 1) * Real(a + 1) * (lhs.nFaces % 2 == 0 ? -1.0 : 1.0);
        }
    }
}

struct ScalarSchurFixture {
    DenseFsilsCsrFixture csr;
    int nsd = 2;
    Array<Real> K{}, D{}, G{};
    Vector<Real> L{};
    Vector<Real> rhs{};
};

// L diagonally dominant, D and G small, K a dominant block diagonal: the
// approximate Schur complement L - D (I + faces)^-1 G is well conditioned.
ScalarSchurFixture makeScalarSchurFixture(int n_nodes, int faces)
{
    ScalarSchurFixture f{.csr = makeDenseScalarLhs(n_nodes)};
    const int nnz = n_nodes * n_nodes;
    f.K = Array<Real>(f.nsd * f.nsd, nnz);
    f.D = Array<Real>(f.nsd, nnz);
    f.G = Array<Real>(f.nsd, nnz);
    f.L = Vector<Real>(nnz);
    for (int e = 0; e < nnz; ++e) {
        const int row = static_cast<int>(f.csr.entry_row[static_cast<std::size_t>(e)]);
        const int colv = static_cast<int>(f.csr.col_ptr(e));
        const Real off = Real(1) / Real(1 + std::abs(row - colv));
        for (int a = 0; a < f.nsd; ++a) {
            for (int b = 0; b < f.nsd; ++b) {
                f.K(a * f.nsd + b, e) = (a == b) ? ((row == colv) ? 6.0 : -0.3 * off) : 0.0;
            }
            f.D(a, e) = 0.05 * Real(a + 1) * std::sin(Real(row + 2 * colv + a));
            f.G(a, e) = 0.04 * Real(a + 2) * std::cos(Real(2 * row + colv - a));
        }
        f.L(e) = (row == colv) ? 4.0 + 0.1 * Real(row) : -0.2 * off;
    }
    if (faces >= 1) addCoupledFace(f.csr.lhs, f.nsd, {0, 1, 2}, 2.0);
    if (faces >= 2) addCoupledFace(f.csr.lhs, f.nsd, {n_nodes - 3, n_nodes - 2, n_nodes - 1}, 3.0);
    ns_solver::bc_pre(f.csr.lhs, f.nsd, f.nsd + 1, f.csr.lhs.nNo, f.csr.lhs.mynNo);
    f.rhs = Vector<Real>(n_nodes);
    for (int i = 0; i < n_nodes; ++i) f.rhs(i) = arrayValue(i, 0, 0.3);
    return f;
}

// The operator the face-only scalar Schur solve inverts: L p - D (G p with the
// coupled faces' Sherman-Morrison correction).
Vector<Real> applyScalarSchurOperator(ScalarSchurFixture& f, const Vector<Real>& p)
{
    auto& lhs = f.csr.lhs;
    Array<Real> gp(f.nsd, lhs.nNo);
    Vector<Real> sp(lhs.nNo), dgp(lhs.nNo), out(lhs.nNo);
    spar_mul::fsils_spar_mul_sv(lhs, lhs.rowPtr, lhs.colPtr, f.nsd, f.G, p, gp);
    add_bc_mul::add_bc_mul(lhs, fe_fsi_linear_solver::BcopType::BCOP_TYPE_PRE, f.nsd, gp, gp);
    spar_mul::fsils_spar_mul_vs(lhs, lhs.rowPtr, lhs.colPtr, f.nsd, f.D, gp, dgp);
    spar_mul::fsils_spar_mul_ss(lhs, lhs.rowPtr, lhs.colPtr, f.L, p, sp);
    for (int i = 0; i < lhs.nNo; ++i) out(i) = sp(i) - dgp(i);
    return out;
}

fe_fsi_linear_solver::FSILS_subLsType makeSubLs(int max_iterations, Real rel_tol)
{
    fe_fsi_linear_solver::FSILS_subLsType ls{};
    ls.mItr = max_iterations;
    ls.sD = 0;
    ls.relTol = rel_tol;
    ls.absTol = 1e-30;
    ls.itr = 0;
    ls.callD = 0.0;
    return ls;
}

// Two calls of a kernel record two calls, the sum of the calls' own counts and
// the sum of their own durations.
void expectStatsOfTwoCalls(const fe_fsi_linear_solver::FSILS_subLsType& ls, int itr1, Real time1, int itr2,
                           Real time2)
{
    EXPECT_EQ(ls.stats.solve_calls, 2);
    EXPECT_EQ(ls.stats.iterations_total, itr1 + itr2);
    EXPECT_EQ(ls.stats.max_iterations, std::max(itr1, itr2));
    EXPECT_GT(itr1, 1);
    EXPECT_GE(time1, 0.0);
    EXPECT_GE(time2, 0.0);
    EXPECT_DOUBLE_EQ(ls.stats.solve_time, time1 + time2);
}

TEST(FsilsBackendLegacyKernels, ScalarSchurSolvesConvergeAndRecordEachCallsOwnCountAndTime)
{
    // 2 coupled faces: GMRES; 1 face: BiCGSTAB (face-only scalar solve);
    // 0 faces: the multi-component BiCGSTAB with its Schur preconditioner.
    for (const int faces : {2, 1, 0}) {
        SCOPED_TRACE(::testing::Message() << "faces=" << faces);
        auto f = makeScalarSchurFixture(10, faces);
        auto ls = makeSubLs(60, 1e-12);
        auto momentum_ls = makeSubLs(60, 1e-12);
        int itr[2] = {};
        Real time[2] = {};
        Vector<Real> x;
        for (int call = 0; call < 2; ++call) {
            x = f.rhs;
            bicgs::schur(f.csr.lhs, ls, momentum_ls, f.nsd, f.K, f.D, f.G, f.L, x);
            itr[call] = ls.itr;
            time[call] = ls.callD;
            EXPECT_TRUE(ls.suc) << "call " << call;
        }
        bicgs::reset_schur_cache(ls);
        expectStatsOfTwoCalls(ls, itr[0], time[0], itr[1], time[1]);
        EXPECT_EQ(itr[0], itr[1]);
        if (faces > 0) {
            const auto ax = applyScalarSchurOperator(f, x);
            Real res = 0.0, ref = 0.0;
            for (int i = 0; i < f.rhs.size(); ++i) {
                res += (ax(i) - f.rhs(i)) * (ax(i) - f.rhs(i));
                ref += f.rhs(i) * f.rhs(i);
            }
            EXPECT_LE(std::sqrt(res), 1e-9 * std::sqrt(ref));
        }
    }
}

TEST(FsilsBackendLegacyKernels, KrylovKernelsRecordEachCallsOwnCountAndTime)
{
    constexpr int n = 12;
    auto fixture = makeDenseScalarLhs(n);
    auto& lhs = fixture.lhs;
    const int nnz = n * n;
    // Symmetric, diagonally dominant: every kernel converges.
    Vector<Real> Ks(nnz);
    constexpr int dof = 2;
    Array<Real> Kv(dof * dof, nnz);
    for (int e = 0; e < nnz; ++e) {
        const int row = static_cast<int>(fixture.entry_row[static_cast<std::size_t>(e)]);
        const int colv = static_cast<int>(fixture.col_ptr(e));
        const Real value = (row == colv) ? 5.0 + 0.25 * Real(row) : -0.4 / Real(1 + std::abs(row - colv));
        Ks(e) = value;
        for (int a = 0; a < dof; ++a) {
            for (int b = 0; b < dof; ++b) {
                Kv(a * dof + b, e) = (a == b) ? value : 0.0;
            }
        }
    }
    Vector<Real> rs(n);
    Array<Real> rv(dof, n);
    for (int i = 0; i < n; ++i) {
        rs(i) = arrayValue(i, 0, 0.7);
        for (int a = 0; a < dof; ++a) rv(a, i) = arrayValue(i, a, 0.2);
    }
    struct Kernel {
        const char* name;
        std::function<void(fe_fsi_linear_solver::FSILS_subLsType&)> run;
    };
    const std::vector<Kernel> kernels = {
        {"gmres_s", [&](auto& ls) { Vector<Real> r = rs; ls.sD = 5; gmres::gmres_s(lhs, ls, 1, Ks, r); }},
        {"gmres_v", [&](auto& ls) { Array<Real> r = rv; ls.sD = 5; gmres::gmres_v(lhs, ls, dof, Kv, r); }},
        {"bicgss", [&](auto& ls) { Vector<Real> r = rs; bicgs::bicgss(lhs, ls, Ks, r); }},
        {"bicgsv", [&](auto& ls) { Array<Real> r = rv; bicgs::bicgsv(lhs, ls, dof, Kv, r); }},
        {"cgrad_s", [&](auto& ls) { Vector<Real> r = rs; cgrad::cgrad_s(lhs, ls, Ks, r); }},
        {"cgrad_v", [&](auto& ls) { Array<Real> r = rv; cgrad::cgrad_v(lhs, ls, dof, Kv, r); }},
    };
    for (const auto& kernel : kernels) {
        SCOPED_TRACE(kernel.name);
        auto ls = makeSubLs(40, 1e-12);
        int itr[2] = {};
        Real time[2] = {};
        for (int call = 0; call < 2; ++call) {
            kernel.run(ls);
            itr[call] = ls.itr;
            time[call] = ls.callD;
        }
        expectStatsOfTwoCalls(ls, itr[0], time[0], itr[1], time[1]);
    }
}

// A two-component system on one rank whose matrix is diagonal: component 0 of
// every node has the value 1, component 1 of node i the value 2 + i / (n - 1).
// The right side is 1 on component 0 and `second` on component 1, so GMRES
// removes component 0 in its first iteration and then reduces component 1 by
// about a factor 9 per iteration.
struct DiagonalTwoComponentSystem {
    static constexpr int dof = 2;
    DenseFsilsCsrFixture csr;
    Array<Real> values{};
    Array<Real> rhs{};

    [[nodiscard]] Real diagonal(int component, int node) const
    {
        const int n = static_cast<int>(csr.lhs.nNo);
        return component == 0 ? 1.0 : 2.0 + Real(node) / Real(n - 1);
    }
};

DiagonalTwoComponentSystem makeDiagonalTwoComponentSystem(int n, Real second)
{
    DiagonalTwoComponentSystem s{.csr = makeDenseScalarLhs(n)};
    constexpr int dof = DiagonalTwoComponentSystem::dof;
    const int nnz = n * n;
    s.values = Array<Real>(dof * dof, nnz);
    s.values = 0.0;
    for (int e = 0; e < nnz; ++e) {
        const int row = static_cast<int>(s.csr.entry_row[static_cast<std::size_t>(e)]);
        if (row != static_cast<int>(s.csr.col_ptr(e))) {
            continue;
        }
        for (int c = 0; c < dof; ++c) {
            s.values(c * dof + c, e) = s.diagonal(c, row);
        }
    }
    s.rhs = Array<Real>(dof, n);
    for (int i = 0; i < n; ++i) {
        s.rhs(0, i) = 1.0;
        s.rhs(1, i) = second;
    }
    return s;
}

TEST(FsilsBackendLegacyKernels, GmresCycleEndsOnItsResidualEstimateADecadeInsideTheTarget)
{
    // The estimate's target: the absolute part a decade inside the solve's target, the relative part unchanged.
    {
        auto ls = makeSubLs(1, 1e-6);
        ls.absTol = 1e-8;
        EXPECT_EQ(norm::convergence_target(ls, 1.0), 1e-6);
        EXPECT_EQ(norm::convergence_estimate_target(ls, 1.0), 1e-6);
        EXPECT_EQ(norm::convergence_target(ls, 1e-4), 1e-8);
        EXPECT_EQ(norm::convergence_estimate_target(ls, 1e-4), 1e-8 / 10.0);
    }

    // Without a row scaling the estimate is GMRES's own residual.  A one-cycle
    // solve of k iterations with no absolute target leaves the residual r_k of
    // k iterations (computed once the cycle ends without success).
    constexpr int n = 12;
    constexpr int dof = DiagonalTwoComponentSystem::dof;
    auto s = makeDiagonalTwoComponentSystem(n, 1e-4);
    auto residual_after = [&](int k) {
        auto ls = makeSubLs(1, 1e-14);
        ls.sD = k;
        Array<Real> x = s.rhs;
        gmres::gmres_v(s.csr.lhs, ls, dof, s.values, x);
        EXPECT_FALSE(ls.suc) << "k=" << k;
        EXPECT_EQ(ls.itr, k + 1) << "k=" << k;
        return ls.fNorm;
    };
    const Real r2 = residual_after(2);
    const Real r3 = residual_after(3);
    ASSERT_GT(r2, 2.0 * r3);
    ASSERT_LT(r2, 50.0 * r3);

    // An absolute target that r2 already meets, but whose decade margin only r3
    // meets: the first cycle ends at iteration 3, not 2, and the next cycle's
    // start finds the computed residual within the target.
    const Real abs_tol = 10.0 * std::sqrt(r2 * r3);
    ASSERT_LE(r2, abs_tol);
    ASSERT_GT(r2, abs_tol / 10.0);
    auto ls = makeSubLs(4, 1e-14);
    ls.sD = 10;
    ls.absTol = abs_tol;
    Array<Real> x = s.rhs;
    gmres::gmres_v(s.csr.lhs, ls, dof, s.values, x);
    EXPECT_TRUE(ls.suc);
    EXPECT_EQ(ls.itr, 1 + 3 + 1);
    EXPECT_EQ(ls.stats.restart_cycles_total, 2);
    EXPECT_LE(ls.fNorm, abs_tol / 10.0);
    EXPECT_NEAR(ls.fNorm, r3, 1e-12 * r3);
}

TEST(FsilsBackendLegacyKernels, GmresChecksTheComputedResidualBeforeAnEstimateEndsTheSolve)
{
    // Component 1 has the row scale 1e-3, so its residual counts 1e3 times more
    // in the original (unscaled) norm than in the scaled one GMRES iterates on.
    // At the start the scaled residual is almost all component 0, and the
    // unscaled-to-scaled ratio is about 1; once the first iteration has removed
    // component 0, the residual left is component 1's, and the estimate (that
    // ratio times the scaled residual) is about 1e3 times too small.
    constexpr int n = 12;
    constexpr int dof = DiagonalTwoComponentSystem::dof;
    auto s = makeDiagonalTwoComponentSystem(n, 1e-4);
    Array<Real> scaling(dof, n);
    for (int i = 0; i < n; ++i) {
        scaling(0, i) = 1.0;
        scaling(1, i) = 1e-3;
    }
    const auto system =
        fe_fsi_linear_solver::distributed_solver_bundles::make_vector_linear_system(s.csr.lhs, dof, s.values);
    auto unscaled_residual = [&](const Array<Real>& x) {
        Real sum = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < dof; ++c) {
                const Real r = (s.rhs(c, i) - s.diagonal(c, i) * x(c, i)) / scaling(c, i);
                sum += r * r;
            }
        }
        return std::sqrt(sum);
    };
    constexpr Real abs_tol = 0.05;

    // One cycle: it ends on its estimate after one iteration (about 5e-4, inside
    // abs_tol / 10), but the computed residual (about 0.5) misses the target, so
    // the solve reports no success and the computed residual.
    {
        auto ls = makeSubLs(1, 1e-14);
        ls.sD = 20;
        ls.absTol = abs_tol;
        Array<Real> x = s.rhs;
        gmres::gmres_v(system, ls, x, &scaling);
        EXPECT_EQ(ls.itr, 2);
        EXPECT_FALSE(ls.suc);
        EXPECT_GT(ls.fNorm, abs_tol);
        EXPECT_NEAR(ls.fNorm, unscaled_residual(x), 1e-12 * ls.fNorm);
    }

    // More cycles: the next cycle starts from the computed residual, its ratio
    // (about 1e3) makes the estimate follow the unscaled residual, and the
    // solve ends within the target.
    {
        auto ls = makeSubLs(5, 1e-14);
        ls.sD = 20;
        ls.absTol = abs_tol;
        Array<Real> x = s.rhs;
        gmres::gmres_v(system, ls, x, &scaling);
        EXPECT_TRUE(ls.suc);
        EXPECT_GT(ls.itr, 3);
        EXPECT_GE(ls.stats.restart_cycles_total, 3);
        EXPECT_LE(ls.fNorm, abs_tol);
        EXPECT_NEAR(ls.fNorm, unscaled_residual(x), 1e-12 * abs_tol);
    }
}

TEST(FsilsBackendLegacyKernels, FusedGmresDotAndUpdateMatchUnfusedReferences)
{
    constexpr int n_nodes = 6;
    constexpr int owned_nodes = 4;

    for (const int dof : {1, 2, 3, 4, 5}) {
        SCOPED_TRACE(::testing::Message() << "dof=" << dof);
        constexpr int last_i = 2;
        constexpr int n_slices = last_i + 1;
        Array3<Real> basis(dof, n_nodes, n_slices);
        Array<Real> candidate(dof, n_nodes);
        fillGmresBasis(basis, dof, n_nodes, n_slices);

        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                candidate(comp, node) = arrayValue(node, comp, 0.875);
            }
        }
        for (int node = owned_nodes; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                candidate(comp, node) = Real(1.0e5 + 10.0 * node + comp);
            }
        }

        std::vector<Real> h_col(static_cast<std::size_t>(last_i + 2), -999.0);
        const Real zz = gmres::test::fused_dot_zz_v_for_test(
            dof, owned_nodes, basis, last_i, candidate, h_col, /*num_threads=*/1);

        Real zz_ref = 0.0;
        for (int node = 0; node < owned_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                zz_ref += candidate(comp, node) * candidate(comp, node);
            }
        }
        EXPECT_NEAR(zz, zz_ref, 1e-12);

        for (int s = 0; s <= last_i; ++s) {
            Real ref = 0.0;
            for (int node = 0; node < owned_nodes; ++node) {
                for (int comp = 0; comp < dof; ++comp) {
                    ref += basis(comp, node, s) * candidate(comp, node);
                }
            }
            EXPECT_NEAR(h_col[static_cast<std::size_t>(s)], ref, 1e-12)
                << "slice=" << s;
        }
        EXPECT_DOUBLE_EQ(h_col[static_cast<std::size_t>(last_i + 1)], -999.0);

        for (const int depth : {0, 1, 2}) {
            SCOPED_TRACE(::testing::Message() << "depth=" << depth);
            Array<Real> update(dof, n_nodes);
            std::vector<Real> expected(static_cast<std::size_t>(dof * n_nodes), 0.0);
            std::vector<Real> h_factors(static_cast<std::size_t>(depth + 1), 0.0);
            for (int j = 0; j <= depth; ++j) {
                h_factors[static_cast<std::size_t>(j)] =
                    ((j % 2 == 0) ? Real(0.4) : Real(-0.2)) * Real(j + 1);
            }
            for (int node = 0; node < n_nodes; ++node) {
                for (int comp = 0; comp < dof; ++comp) {
                    update(comp, node) = arrayValue(node, comp, -1.125);
                    Real ref = update(comp, node);
                    for (int j = 0; j <= depth; ++j) {
                        ref -= h_factors[static_cast<std::size_t>(j)] *
                               basis(comp, node, j);
                    }
                    expected[static_cast<std::size_t>(node * dof + comp)] = ref;
                }
            }

            gmres::test::fused_update_v_inplace_for_test(
                dof, n_nodes, basis, depth, update, h_factors);
            expectArrayMatchesFlat(update, expected, 1e-13);
        }
    }
}

// The serial Gram-Schmidt dot for dof 6 and 8 (two basis vectors per
// two-lane register) must give the bits of fused_dot_zz_v_dyn for every
// number of basis vectors, over several 256-node tiles, with ghost entries
// and signed zeros, subnormals and infinities in the data.
TEST(FsilsBackendLegacyKernels, FusedGmresDotDof6And8MatchesDynamicKernelBitwise)
{
    struct ForcedDynamicReset {
        ~ForcedDynamicReset() { gmres::test::set_dot_dynamic_kernel_forced(false); }
    } reset_switch;

    constexpr int n_nodes = 613;
    constexpr int owned_nodes = 600;
    constexpr int n_slices = 14;
    for (const int dof : {6, 8}) {
        SCOPED_TRACE(::testing::Message() << "dof=" << dof);
        std::mt19937_64 rng(31u * static_cast<unsigned>(dof));
        Array3<Real> basis(dof, n_nodes, n_slices);
        Array<Real> candidate(dof, n_nodes);
        for (int s = 0; s < n_slices; ++s) {
            for (int node = 0; node < n_nodes; ++node) {
                for (int comp = 0; comp < dof; ++comp) {
                    basis(comp, node, s) = cornerCaseValue(rng);
                }
            }
        }
        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                candidate(comp, node) = cornerCaseValue(rng);
            }
        }
        candidate(1, 17) = std::numeric_limits<Real>::infinity();
        basis(2, 401, 5) = -std::numeric_limits<Real>::infinity();

        for (int last_i = 0; last_i < n_slices - 1; ++last_i) {
            SCOPED_TRACE(::testing::Message() << "last_i=" << last_i);
            std::vector<Real> h_ref(static_cast<std::size_t>(n_slices + 1), -999.0);
            std::vector<Real> h_new(static_cast<std::size_t>(n_slices + 1), -999.0);
            gmres::test::set_dot_dynamic_kernel_forced(true);
            const Real zz_ref = gmres::test::fused_dot_zz_v_for_test(
                dof, owned_nodes, basis, last_i, candidate, h_ref, /*num_threads=*/1);
            gmres::test::set_dot_dynamic_kernel_forced(false);
            const Real zz_new = gmres::test::fused_dot_zz_v_for_test(
                dof, owned_nodes, basis, last_i, candidate, h_new, /*num_threads=*/1);
            expectSameBits(h_new.data(), h_ref.data(), h_ref.size(), "h_col");
            expectSameBits(&zz_new, &zz_ref, 1, "zz");
            EXPECT_EQ(h_new[static_cast<std::size_t>(last_i + 1)], -999.0);
        }
    }
}

// The serial Gram-Schmidt update for dof > 4 (entries kept in registers
// across the basis vectors) must give the bits of the loop of
// fused_update_norm_v_dyn, and keep its h_j == 0 skip.  Factors are nonzero
// for j % 3 == 0 and +-0.0 otherwise.  Probe entry (0, 9) starts at -0.0;
// its basis entries are +0.0 where the factor is nonzero (the sign
// survives: -0.0 - h * 0.0 = -0.0) and -2.5 where it is zero, so applying a
// zero factor instead of skipping it would give +0.0.  An infinite basis
// entry under a zero factor must leave its entry finite.
TEST(FsilsBackendLegacyKernels, FusedGmresUpdateDofAbove4MatchesDynamicKernelBitwise)
{
    struct ForcedDynamicReset {
        ~ForcedDynamicReset() { gmres::test::set_update_dynamic_kernel_forced(false); }
    } reset_switch;
    OmpThreadCountGuard thread_guard;
    OmpThreadCountGuard::set(1);

    constexpr int n_nodes = 517;
    constexpr int owned_nodes = 503;
    constexpr int n_slices = 12;
    auto commu = makeSelfCommu();
    for (const int dof : {5, 6, 7, 8}) {
        SCOPED_TRACE(::testing::Message() << "dof=" << dof);
        std::mt19937_64 rng(53u * static_cast<unsigned>(dof));
        Array3<Real> basis(dof, n_nodes, n_slices);
        Array<Real> start(dof, n_nodes);
        for (int s = 0; s < n_slices; ++s) {
            for (int node = 0; node < n_nodes; ++node) {
                for (int comp = 0; comp < dof; ++comp) {
                    basis(comp, node, s) = cornerCaseValue(rng);
                }
            }
        }
        for (int node = 0; node < n_nodes; ++node) {
            for (int comp = 0; comp < dof; ++comp) {
                start(comp, node) = cornerCaseValue(rng);
            }
        }
        const auto factor = [&rng](int j) {
            if (j % 3 != 0) {
                return (j % 2 == 0) ? Real(0.0) : Real(-0.0);
            }
            return Real(0.75) + Real(0.5) * std::abs(cornerCaseValue(rng));
        };
        start(0, 9) = Real(-0.0);
        for (int s = 0; s < n_slices; ++s) {
            basis(0, 9, s) = (s % 3 == 0) ? Real(0.0) : Real(-2.5);
        }
        basis(dof - 1, 300, 4) = std::numeric_limits<Real>::infinity();

        for (int last_i = 0; last_i < n_slices; ++last_i) {
            SCOPED_TRACE(::testing::Message() << "last_i=" << last_i);
            std::vector<Real> h(static_cast<std::size_t>(last_i + 1));
            for (int j = 0; j <= last_i; ++j) {
                h[static_cast<std::size_t>(j)] = factor(j);
            }

            for (const bool owned_only : {false, true}) {
                const int update_nodes = owned_only ? owned_nodes : n_nodes;
                Array<Real> v_ref(start);
                Array<Real> v_new(start);
                gmres::test::set_update_dynamic_kernel_forced(true);
                const Real norm_ref = gmres::test::fused_update_norm_v_for_test(
                    dof, update_nodes, owned_nodes, commu, basis, last_i, v_ref, h);
                gmres::test::set_update_dynamic_kernel_forced(false);
                const Real norm_new = gmres::test::fused_update_norm_v_for_test(
                    dof, update_nodes, owned_nodes, commu, basis, last_i, v_new, h);
                expectSameBits(v_new, v_ref, owned_only ? "owned-only update" : "full update");
                expectSameBits(&norm_new, &norm_ref, 1, "norm");
                EXPECT_TRUE(std::signbit(v_new(0, 9)) && v_new(0, 9) == Real(0.0))
                    << "the -0.0 probe entry became " << v_new(0, 9);
                EXPECT_TRUE(std::isfinite(v_new(dof - 1, 300)));
            }
        }
    }
}

// Adds a Dirichlet face: val = 0 on the listed (node, component) pairs and 1
// on the other components of the listed nodes.
void addDirichletFace(fe_fsi_linear_solver::FSILS_lhsType& lhs, int dof,
                      const std::vector<std::pair<int, int>>& node_components)
{
    std::vector<int> nodes;
    for (const auto& [node, comp] : node_components) {
        (void)comp;
        if (std::find(nodes.begin(), nodes.end(), node) == nodes.end()) {
            nodes.push_back(node);
        }
    }
    lhs.face.emplace_back();
    lhs.nFaces = static_cast<int>(lhs.face.size());
    auto& face = lhs.face.back();
    face.incFlag = true;
    face.dof = dof;
    face.bGrp = fe_fsi_linear_solver::BcType::BC_TYPE_Dir;
    face.nNo = static_cast<int>(nodes.size());
    face.glob = Vector<int>(face.nNo);
    face.val = Array<double>(dof, face.nNo);
    face.val = 1.0;
    for (int a = 0; a < face.nNo; ++a) {
        face.glob(a) = nodes[static_cast<std::size_t>(a)];
        for (const auto& [node, comp] : node_components) {
            if (node == nodes[static_cast<std::size_t>(a)]) {
                face.val(comp, a) = 0.0;
            }
        }
    }
}

struct RcsOutputs {
    Array<Real> values;
    Array<Real> rhs;
    Array<Real> row_weights;
    Array<Real> col_weights;
};

RcsOutputs runPrecondRcs(DenseFsilsCsrFixture& fixture, int dof, const Array<Real>& values,
                         const Array<Real>& rhs, bool generic_code)
{
    const int n_nodes = static_cast<int>(fixture.lhs.nNo);
    RcsOutputs out{values, rhs, Array<Real>(dof, n_nodes), Array<Real>(dof, n_nodes)};
    precond::test::set_rcs_generic_kernel_forced(generic_code);
    precond::precond_rcs(fixture.lhs, fixture.row_ptr, fixture.col_ptr, fixture.diag_ptr, dof,
                         out.values, out.rhs, out.row_weights, out.col_weights);
    precond::test::set_rcs_generic_kernel_forced(false);
    return out;
}

void expectSameRcsOutputs(const RcsOutputs& actual, const RcsOutputs& expected, const std::string& what)
{
    expectSameBits(actual.values, expected.values, what + " scaled matrix");
    expectSameBits(actual.rhs, expected.rhs, what + " scaled rhs");
    expectSameBits(actual.row_weights, expected.row_weights, what + " row weights Wr");
    expectSameBits(actual.col_weights, expected.col_weights, what + " column weights Wc");
}

// precond_rcs for dof 5-8 (one pass for row and column maxima, one fused
// row-then-column scaling pass) must give the bits of its generic dof > 4
// code: scaled matrix, scaled rhs and both weight vectors, with Dirichlet
// rows and columns, ghost rows, owned-row scaling, entries over twelve
// decades with signed zeros and subnormals (several scaling sweeps).
TEST(FsilsBackendLegacyKernels, PrecondRcsDof5To8MatchesGenericCodeBitwise)
{
    struct GenericReset {
        ~GenericReset() { precond::test::set_rcs_generic_kernel_forced(false); }
    } reset_switch;

    for (const int dof : {5, 6, 7, 8}) {
        for (const bool owned_rows : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "dof=" << dof << " owned_row_operator=" << owned_rows);
            auto fixture = makeSparseFsilsCsr(/*n_nodes=*/29, /*owned_nodes=*/owned_rows ? 25 : 29,
                                              /*seed=*/200u + static_cast<unsigned>(dof));
            fixture.lhs.owned_row_operator = owned_rows;
            addDirichletFace(fixture.lhs, dof, {{0, 0}, {0, 1}, {7, dof - 1}, {12, 2}, {28, 0}});
            const int nnz = static_cast<int>(fixture.lhs.nnz);
            const int n_nodes = static_cast<int>(fixture.lhs.nNo);
            std::mt19937_64 rng(97u * static_cast<unsigned>(dof) + (owned_rows ? 1u : 0u));
            std::normal_distribution<Real> normal(0.0, 1.0);

            Array<Real> values(dof * dof, nnz);
            for (int e = 0; e < values.size(); ++e) {
                const int kind = static_cast<int>(rng() % 12);
                values(e) = kind == 0 ? Real(-0.0)
                          : kind == 1 ? std::numeric_limits<Real>::denorm_min() * Real(1 + rng() % 9)
                          : normal(rng) * std::pow(Real(10.0), Real(static_cast<int>(rng() % 13) - 6));
            }
            for (int node = 0; node < n_nodes; ++node) {
                const int d = static_cast<int>(fixture.diag_ptr(node));
                for (int c = 0; c < dof; ++c) {
                    values(c * dof + c, d) = Real(1.0 + rng() % 1000) * std::pow(Real(10.0), Real(node % 7 - 3));
                }
            }
            Array<Real> rhs(dof, n_nodes);
            for (int e = 0; e < rhs.size(); ++e) {
                rhs(e) = cornerCaseValue(rng);
            }

            const auto expected = runPrecondRcs(fixture, dof, values, rhs, /*generic_code=*/true);
            const auto actual = runPrecondRcs(fixture, dof, values, rhs, /*generic_code=*/false);
            expectSameRcsOutputs(actual, expected, "dof " + std::to_string(dof));
        }
    }
}

std::vector<std::string> splitFileList(const char* text)
{
    std::vector<std::string> out;
    std::string cur;
    for (const char* p = text ? text : ""; *p != '\0'; ++p) {
        if (*p == ',' || *p == ' ' || *p == '\n' || *p == '\t' || *p == ';') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(*p);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

// The dof 5-8 kernels against their references on recorded FSILS systems
// (snapshots written with SVMP_FSILS_DUMP_SYSTEM_PREFIX, listed in
// SVMP_LINEAR_REPLAY_FILES as for LinearSolverReplay; skipped otherwise):
// precond_rcs (scaled matrix, rhs, Wr, Wc), then on the scaled matrix the
// block product, the Gram-Schmidt dot and the Gram-Schmidt update.
TEST(FsilsBackendLegacyKernels, RecordedSystemsMatchGenericKernelsBitwise)
{
    const auto files = splitFileList(std::getenv("SVMP_LINEAR_REPLAY_FILES"));
    if (files.empty()) {
        GTEST_SKIP() << "SVMP_LINEAR_REPLAY_FILES not set";
    }
    struct SwitchReset {
        ~SwitchReset()
        {
            precond::test::set_rcs_generic_kernel_forced(false);
            spar_mul::test::set_vv_dynamic_kernel_forced(false);
            gmres::test::set_dot_dynamic_kernel_forced(false);
            gmres::test::set_update_dynamic_kernel_forced(false);
        }
    } reset_switches;
    OmpThreadCountGuard thread_guard;
    OmpThreadCountGuard::set(1);
    auto commu = makeSelfCommu();

    int checked = 0;
    for (const auto& file : files) {
        SCOPED_TRACE(file);
        const auto snap = readFsilsSystemSnapshot(file);
        const int dof = snap.dof;
        if (dof < 5 || dof > 8) {
            continue;
        }
        const int n_nodes = snap.n_nodes;
        const int nnz = static_cast<int>(snap.cols.size());

        DenseFsilsCsrFixture fixture{
            .row_ptr = Array<fe_fsi_linear_solver::fsils_int>(2, n_nodes),
            .col_ptr = Vector<fe_fsi_linear_solver::fsils_int>(nnz),
            .diag_ptr = Vector<fe_fsi_linear_solver::fsils_int>(n_nodes),
            .entry_row = {},
        };
        fixture.lhs.gnNo = n_nodes;
        fixture.lhs.nNo = n_nodes;
        fixture.lhs.mynNo = n_nodes;
        fixture.lhs.nnz = nnz;
        fixture.lhs.nFaces = 0;
        fixture.lhs.commu = makeSelfCommu();
        for (int row = 0; row < n_nodes; ++row) {
            fixture.row_ptr(0, row) = snap.row_ptr[static_cast<std::size_t>(row)];
            fixture.row_ptr(1, row) = snap.row_ptr[static_cast<std::size_t>(row) + 1] - 1;
            fixture.diag_ptr(row) = -1;
            for (auto e = snap.row_ptr[static_cast<std::size_t>(row)];
                 e < snap.row_ptr[static_cast<std::size_t>(row) + 1]; ++e) {
                fixture.col_ptr(static_cast<int>(e)) = snap.cols[static_cast<std::size_t>(e)];
                if (snap.cols[static_cast<std::size_t>(e)] == row) {
                    fixture.diag_ptr(row) = e;
                }
            }
            ASSERT_GE(fixture.diag_ptr(row), 0) << "row " << row << " has no diagonal block";
        }
        std::vector<std::pair<int, int>> dirichlet;
        for (const auto id : snap.dirichlet_dofs) {
            dirichlet.emplace_back(static_cast<int>(id / dof), static_cast<int>(id % dof));
        }
        if (!dirichlet.empty()) {
            addDirichletFace(fixture.lhs, dof, dirichlet);
        }

        Array<Real> values(dof * dof, nnz);
        std::copy(snap.values.begin(), snap.values.end(), values.data());
        Array<Real> rhs(dof, n_nodes);
        std::copy(snap.rhs.begin(), snap.rhs.end(), rhs.data());

        const auto expected = runPrecondRcs(fixture, dof, values, rhs, /*generic_code=*/true);
        const auto actual = runPrecondRcs(fixture, dof, values, rhs, /*generic_code=*/false);
        expectSameRcsOutputs(actual, expected, file);

        // Krylov-like basis from repeated products with the scaled matrix.
        constexpr int n_slices = 12;
        Array3<Real> basis(dof, n_nodes, n_slices);
        Array<Real> x(dof, n_nodes);
        std::copy(snap.solution.begin(), snap.solution.end(), x.data());
        for (int s = 0; s < n_slices; ++s) {
            Array<Real> y_ref(dof, n_nodes);
            Array<Real> y_new(dof, n_nodes);
            spar_mul::test::set_vv_dynamic_kernel_forced(true);
            spar_mul::fsils_spar_mul_vv(fixture.lhs, fixture.row_ptr, fixture.col_ptr, dof,
                                        expected.values, x, y_ref);
            spar_mul::test::set_vv_dynamic_kernel_forced(false);
            spar_mul::fsils_spar_mul_vv(fixture.lhs, fixture.row_ptr, fixture.col_ptr, dof,
                                        expected.values, x, y_new);
            expectSameBits(y_new, y_ref, "block product " + std::to_string(s));
            const Real scale = Real(1.0) / std::max(Real(1e-300), referenceNormOwned(y_ref, dof, n_nodes));
            for (int e = 0; e < x.size(); ++e) {
                x(e) = y_ref(e) * scale;
                basis(e % dof, e / dof, s) = x(e);
            }
        }

        Array<Real> w(dof, n_nodes);
        std::copy(snap.rhs.begin(), snap.rhs.end(), w.data());
        for (int last_i = 0; last_i < n_slices - 1; ++last_i) {
            if (dof == 6 || dof == 8) {
                std::vector<Real> h_ref(static_cast<std::size_t>(n_slices + 1), 0.0);
                std::vector<Real> h_new(static_cast<std::size_t>(n_slices + 1), 0.0);
                gmres::test::set_dot_dynamic_kernel_forced(true);
                const Real zz_ref = gmres::test::fused_dot_zz_v_for_test(dof, n_nodes, basis, last_i, w, h_ref, 1);
                gmres::test::set_dot_dynamic_kernel_forced(false);
                const Real zz_new = gmres::test::fused_dot_zz_v_for_test(dof, n_nodes, basis, last_i, w, h_new, 1);
                expectSameBits(h_new.data(), h_ref.data(), h_ref.size(), "dot h_col " + std::to_string(last_i));
                expectSameBits(&zz_new, &zz_ref, 1, "dot zz " + std::to_string(last_i));
            }
            std::vector<Real> h(static_cast<std::size_t>(last_i + 1));
            for (int j = 0; j <= last_i; ++j) {
                h[static_cast<std::size_t>(j)] = (j % 4 == 3) ? Real(0.0) : Real(0.1) * Real(j + 1);
            }
            Array<Real> v_ref(w);
            Array<Real> v_new(w);
            gmres::test::set_update_dynamic_kernel_forced(true);
            const Real norm_ref = gmres::test::fused_update_norm_v_for_test(dof, n_nodes, n_nodes, commu, basis,
                                                                            last_i, v_ref, h);
            gmres::test::set_update_dynamic_kernel_forced(false);
            const Real norm_new = gmres::test::fused_update_norm_v_for_test(dof, n_nodes, n_nodes, commu, basis,
                                                                            last_i, v_new, h);
            expectSameBits(v_new, v_ref, "update " + std::to_string(last_i));
            expectSameBits(&norm_new, &norm_ref, 1, "update norm " + std::to_string(last_i));
        }
        ++checked;
    }
    std::printf("[RecordedSystemsMatchGenericKernelsBitwise] checked %d of %zu snapshots\n", checked, files.size());
    EXPECT_GT(checked, 0);
}

TEST(FsilsBackendLegacyKernels, GivensRotationAndHessenbergBacksolveMatchReferences)
{
    Array<Real> h(4, 4);
    Vector<Real> c(4);
    Vector<Real> s(4);
    Vector<Real> err(4);

    h = 0.0;
    h(0, 2) = 2.0;
    h(1, 2) = -1.5;
    h(2, 2) = 4.0;
    h(3, 2) = -3.0;
    c(0) = 0.8;
    s(0) = 0.6;
    c(1) = 5.0 / 13.0;
    s(1) = -12.0 / 13.0;
    err(0) = 10.0;
    err(1) = -2.0;
    err(2) = 7.5;
    err(3) = 0.0;

    Array<Real> h_ref(h);
    Vector<Real> err_ref(err);
    for (int j = 0; j <= 1; ++j) {
        const Real tmp = c(j) * h_ref(j, 2) + s(j) * h_ref(j + 1, 2);
        h_ref(j + 1, 2) = -s(j) * h_ref(j, 2) + c(j) * h_ref(j + 1, 2);
        h_ref(j, 2) = tmp;
    }
    const Real hypot_ref = std::hypot(h_ref(2, 2), h_ref(3, 2));
    const Real c2_ref = h_ref(2, 2) / hypot_ref;
    const Real s2_ref = h_ref(3, 2) / hypot_ref;
    h_ref(2, 2) = hypot_ref;
    h_ref(3, 2) = 0.0;
    err_ref(3) = -s2_ref * err_ref(2);
    err_ref(2) = c2_ref * err_ref(2);

    gmres::test::apply_givens_rotation_for_test(h, c, s, err, /*i=*/2);

    EXPECT_NEAR(c(2), c2_ref, 1e-15);
    EXPECT_NEAR(s(2), s2_ref, 1e-15);
    EXPECT_NEAR(c(2) * c(2) + s(2) * s(2), 1.0, 1e-15);
    for (int row = 0; row < 4; ++row) {
        EXPECT_NEAR(h(row, 2), h_ref(row, 2), 1e-15) << "h row=" << row;
        EXPECT_NEAR(err(row), err_ref(row), 1e-15) << "err row=" << row;
    }

    Array<Real> h_zero(2, 2);
    Vector<Real> c_zero(2);
    Vector<Real> s_zero(2);
    Vector<Real> err_zero(2);
    h_zero = 0.0;
    c_zero = 0.0;
    s_zero = 0.0;
    err_zero(0) = -4.0;
    err_zero(1) = 123.0;
    gmres::test::apply_givens_rotation_for_test(h_zero, c_zero, s_zero, err_zero, /*i=*/0);
    EXPECT_DOUBLE_EQ(c_zero(0), 1.0);
    EXPECT_DOUBLE_EQ(s_zero(0), 0.0);
    EXPECT_DOUBLE_EQ(h_zero(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(h_zero(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(err_zero(0), -4.0);
    EXPECT_DOUBLE_EQ(err_zero(1), 0.0);

    Array<Real> tri(4, 4);
    Vector<Real> rhs(4);
    Vector<Real> y(4);
    tri = 0.0;
    tri(0, 0) = 4.0;
    tri(0, 1) = -2.0;
    tri(0, 2) = 1.0;
    tri(1, 1) = -3.0;
    tri(1, 2) = 0.5;
    tri(2, 2) = 2.0;
    rhs(0) = 1.0;
    rhs(1) = -8.0;
    rhs(2) = 5.0;
    ASSERT_TRUE(gmres::test::backsolve_hessenberg_for_test(
        tri, rhs, /*last_i=*/2, /*initial_norm=*/10.0, /*eps=*/1e-14, y));
    EXPECT_NEAR(y(2), 2.5, 1e-15);
    EXPECT_NEAR(y(1), 3.0833333333333335, 1e-15);
    EXPECT_NEAR(y(0), 1.1666666666666667, 1e-15);

    tri(1, 1) = 0.0;
    rhs(1) = 0.0;
    rhs(0) = 0.0;
    y = 99.0;
    EXPECT_TRUE(gmres::test::backsolve_hessenberg_for_test(
        tri, rhs, /*last_i=*/1, /*initial_norm=*/1.0, /*eps=*/1e-12, y));
    EXPECT_DOUBLE_EQ(y(1), 0.0);

    rhs(1) = 1.0;
    EXPECT_FALSE(gmres::test::backsolve_hessenberg_for_test(
        tri, rhs, /*last_i=*/1, /*initial_norm=*/1.0, /*eps=*/1e-12, y));
}

TEST(FsilsBackendLegacyKernels, BoundaryPreprocessingComputesCoupledFaceNorms)
{
    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    lhs.nFaces = 3;
    lhs.nNo = 4;
    lhs.mynNo = 2;
    lhs.commu = makeSelfCommu();
    lhs.face.resize(static_cast<std::size_t>(lhs.nFaces));

    lhs.face[0].coupledFlag = false;
    lhs.face[0].nS = 123.0;

    auto& face = lhs.face[1];
    face.coupledFlag = true;
    face.sharedFlag = false;
    face.nNo = 2;
    face.dof = 3;
    face.glob = Vector<int>(2);
    face.glob(0) = 0;
    face.glob(1) = 1;
    face.valM = Array<Real>(3, 2);
    face.valM(0, 0) = 1.0;
    face.valM(1, 0) = -2.0;
    face.valM(2, 0) = 50.0;
    face.valM(0, 1) = 3.0;
    face.valM(1, 1) = 4.0;
    face.valM(2, 1) = -60.0;

    auto& shared_face = lhs.face[2];
    shared_face.coupledFlag = true;
    shared_face.sharedFlag = true;
    shared_face.nNo = 3;
    shared_face.dof = 3;
    shared_face.glob = Vector<int>(3);
    shared_face.glob(0) = 0;
    shared_face.glob(1) = 2;
    shared_face.glob(2) = 3;
    shared_face.valM = Array<Real>(3, 3);
    shared_face.valM(0, 0) = -1.5;
    shared_face.valM(1, 0) = 2.5;
    shared_face.valM(2, 0) = 99.0;
    shared_face.valM(0, 1) = 10.0;
    shared_face.valM(1, 1) = 20.0;
    shared_face.valM(2, 1) = 30.0;
    shared_face.valM(0, 2) = -40.0;
    shared_face.valM(1, 2) = 50.0;
    shared_face.valM(2, 2) = -60.0;

    ns_solver::bc_pre(lhs, /*mom_ncomp=*/2, /*dof=*/3, lhs.nNo, lhs.mynNo);

    EXPECT_DOUBLE_EQ(lhs.face[0].nS, 123.0);
    EXPECT_NEAR(lhs.face[1].nS, 1.0 + 4.0 + 9.0 + 16.0, 1e-14);
    EXPECT_NEAR(lhs.face[2].nS, 2.25 + 6.25, 1e-14);

    // A legacy/externally supplied compact physical-velocity face remains
    // safe when the BlockSchur computational primary is wider than the face.
    // All three stored rows contribute, but preprocessing must not read the
    // nonexistent auxiliary rows 3:7.
    ns_solver::bc_pre(lhs, /*mom_ncomp=*/7, /*dof=*/8, lhs.nNo, lhs.mynNo);
    EXPECT_NEAR(lhs.face[1].nS,
                1.0 + 4.0 + 2500.0 + 9.0 + 16.0 + 3600.0,
                1e-14);
    EXPECT_NEAR(lhs.face[2].nS, 2.25 + 6.25 + 9801.0, 1e-14);
}

TEST(FsilsBackendLegacyKernels, PrecondDiagAppliesExactSymmetricDof3Scaling)
{
    auto fixture = makeDenseFsilsCsr(/*n_nodes=*/2, /*owned_nodes=*/2);
    constexpr int dof = 3;
    constexpr int block_size = dof * dof;
    Array<Real> values(block_size, static_cast<int>(fixture.lhs.nnz));
    Array<Real> rhs(dof, static_cast<int>(fixture.lhs.nNo));
    Array<Real> weights(dof, static_cast<int>(fixture.lhs.nNo));

    for (int entry = 0; entry < values.ncols(); ++entry) {
        for (int i = 0; i < block_size; ++i) {
            values(i, entry) = static_cast<Real>(0.25 * (1 + i) + 0.5 * (1 + entry));
        }
    }

    values(0, 0) = 4.0;
    values(4, 0) = -9.0;
    values(8, 0) = 0.0;
    values(0, 3) = 16.0;
    values(4, 3) = 25.0;
    values(8, 3) = -36.0;

    for (int node = 0; node < rhs.ncols(); ++node) {
        for (int c = 0; c < dof; ++c) {
            rhs(c, node) = static_cast<Real>(10.0 * (node + 1) + (c + 1));
        }
    }

    const Array<Real> original_values(values);
    const Array<Real> original_rhs(rhs);

    precond::precond_diag(fixture.lhs,
                          fixture.row_ptr,
                          fixture.col_ptr,
                          fixture.diag_ptr,
                          dof,
                          values,
                          rhs,
                          weights);

    const Real expected_weights[dof][2] = {
        {0.5, 0.25},
        {1.0 / 3.0, 0.2},
        {1.0, 1.0 / 6.0},
    };

    for (int node = 0; node < 2; ++node) {
        for (int c = 0; c < dof; ++c) {
            EXPECT_NEAR(weights(c, node), expected_weights[c][node], 1e-14)
                << "weight component " << c << " node " << node;
            EXPECT_NEAR(rhs(c, node),
                        original_rhs(c, node) * expected_weights[c][node],
                        1e-14)
                << "rhs component " << c << " node " << node;
        }
    }

    for (int entry = 0; entry < values.ncols(); ++entry) {
        const int row = static_cast<int>(fixture.entry_row[static_cast<std::size_t>(entry)]);
        const int col = static_cast<int>(fixture.col_ptr(entry));
        for (int out = 0; out < dof; ++out) {
            for (int in = 0; in < dof; ++in) {
                const int block_index = out * dof + in;
                const Real expected = original_values(block_index, entry) *
                                      expected_weights[out][row] *
                                      expected_weights[in][col];
                EXPECT_NEAR(values(block_index, entry), expected, 1e-14)
                    << "entry " << entry << " block(" << out << "," << in << ")";
            }
        }
    }
}

TEST(FsilsBackendLegacyKernels, SparseMulPublicVariantsMatchReferenceAndZeroGhostRows)
{
    auto fixture = makeDenseFsilsCsr(/*n_nodes=*/3, /*owned_nodes=*/2);
    constexpr int dof = 3;

    Vector<Real> scalar_values(static_cast<int>(fixture.lhs.nnz));
    Vector<Real> scalar_input(static_cast<int>(fixture.lhs.nNo));
    Vector<Real> scalar_output(static_cast<int>(fixture.lhs.nNo));
    Array<Real> block_values(dof, static_cast<int>(fixture.lhs.nnz));
    Array<Real> vector_input(dof, static_cast<int>(fixture.lhs.nNo));
    Array<Real> vector_output(dof, static_cast<int>(fixture.lhs.nNo));
    Array<Real> vv_values(dof * dof, static_cast<int>(fixture.lhs.nnz));
    Array<Real> vv_output(dof, static_cast<int>(fixture.lhs.nNo));

    for (int entry = 0; entry < static_cast<int>(fixture.lhs.nnz); ++entry) {
        scalar_values(entry) = static_cast<Real>(0.5 + 0.25 * entry);
        for (int c = 0; c < dof; ++c) {
            block_values(c, entry) = static_cast<Real>((c + 1) * (entry + 2) * 0.125);
        }
        for (int r = 0; r < dof; ++r) {
            for (int c = 0; c < dof; ++c) {
                vv_values(r * dof + c, entry) =
                    static_cast<Real>(0.05 * (entry + 1) + 0.1 * (r + 1) - 0.025 * c);
            }
        }
    }
    for (int node = 0; node < static_cast<int>(fixture.lhs.nNo); ++node) {
        scalar_input(node) = static_cast<Real>(1.0 + 0.5 * node);
        scalar_output(node) = -99.0;
        for (int c = 0; c < dof; ++c) {
            vector_input(c, node) = static_cast<Real>(2.0 + node - 0.25 * c);
            vector_output(c, node) = -99.0;
            vv_output(c, node) = -99.0;
        }
    }

    spar_mul::fsils_spar_mul_ss(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                scalar_values, scalar_input, scalar_output);
    for (int row = 0; row < static_cast<int>(fixture.lhs.nNo); ++row) {
        Real expected = 0.0;
        if (row < fixture.lhs.mynNo) {
            for (auto entry = fixture.row_ptr(0, row); entry <= fixture.row_ptr(1, row); ++entry) {
                expected += scalar_values(static_cast<int>(entry)) *
                            scalar_input(static_cast<int>(fixture.col_ptr(static_cast<int>(entry))));
            }
        }
        EXPECT_NEAR(scalar_output(row), expected, 1e-14) << "SS row " << row;
    }

    spar_mul::fsils_spar_mul_sv(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                dof, block_values, scalar_input, vector_output);
    for (int row = 0; row < static_cast<int>(fixture.lhs.nNo); ++row) {
        for (int c = 0; c < dof; ++c) {
            Real expected = 0.0;
            if (row < fixture.lhs.mynNo) {
                for (auto entry = fixture.row_ptr(0, row); entry <= fixture.row_ptr(1, row); ++entry) {
                    expected += block_values(c, static_cast<int>(entry)) *
                                scalar_input(static_cast<int>(fixture.col_ptr(static_cast<int>(entry))));
                }
            }
            EXPECT_NEAR(vector_output(c, row), expected, 1e-14)
                << "SV component " << c << " row " << row;
        }
    }

    scalar_output = -99.0;
    spar_mul::fsils_spar_mul_vs(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                dof, block_values, vector_input, scalar_output);
    for (int row = 0; row < static_cast<int>(fixture.lhs.nNo); ++row) {
        Real expected = 0.0;
        if (row < fixture.lhs.mynNo) {
            for (auto entry = fixture.row_ptr(0, row); entry <= fixture.row_ptr(1, row); ++entry) {
                const int col = static_cast<int>(fixture.col_ptr(static_cast<int>(entry)));
                for (int c = 0; c < dof; ++c) {
                    expected += block_values(c, static_cast<int>(entry)) * vector_input(c, col);
                }
            }
        }
        EXPECT_NEAR(scalar_output(row), expected, 1e-14) << "VS row " << row;
    }

    spar_mul::fsils_spar_mul_vv(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                dof, vv_values, vector_input, vv_output);
    expectArrayMatchesFlat(vv_output, denseVvReference(fixture, dof, vv_values, vector_input), 1e-14);
}

TEST(FsilsBackendLegacyKernels, SparseMulVectorVectorDynamicDofMatchesReference)
{
    auto fixture = makeDenseFsilsCsr(/*n_nodes=*/3, /*owned_nodes=*/2);
    constexpr int dof = 5;
    Array<Real> values(dof * dof, static_cast<int>(fixture.lhs.nnz));
    Array<Real> input(dof, static_cast<int>(fixture.lhs.nNo));
    Array<Real> output(dof, static_cast<int>(fixture.lhs.nNo));

    for (int entry = 0; entry < static_cast<int>(fixture.lhs.nnz); ++entry) {
        for (int r = 0; r < dof; ++r) {
            for (int c = 0; c < dof; ++c) {
                values(r * dof + c, entry) =
                    static_cast<Real>(0.02 * (entry + 3) + 0.03 * (r + 1) + 0.01 * (c + 2));
            }
        }
    }
    for (int node = 0; node < static_cast<int>(fixture.lhs.nNo); ++node) {
        for (int c = 0; c < dof; ++c) {
            input(c, node) = static_cast<Real>(-1.0 + 0.2 * node + 0.15 * c);
            output(c, node) = 77.0;
        }
    }

    spar_mul::fsils_spar_mul_vv(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                dof, values, input, output);
    expectArrayMatchesFlat(output, denseVvReference(fixture, dof, values, input), 1e-14);
}

// The dof 5-8 kernel (two rows per two-lane register) must give the bits of
// the generic fsils_spar_mul_vv_dyn kernel, serially and with 2 and 4 OpenMP
// threads, on rows of different lengths with ghost rows, signed zeros,
// subnormals and infinities.
TEST(FsilsBackendLegacyKernels, SparseMulVectorVectorDof5To8MatchesDynamicKernelBitwise)
{
    struct ForcedDynamicReset {
        ~ForcedDynamicReset() { spar_mul::test::set_vv_dynamic_kernel_forced(false); }
    } reset_switch;
    OmpThreadCountGuard thread_guard;

    for (const int dof : {5, 6, 7, 8}) {
        SCOPED_TRACE(::testing::Message() << "dof=" << dof);
        auto fixture = makeSparseFsilsCsr(/*n_nodes=*/23, /*owned_nodes=*/19, /*seed=*/100u + static_cast<unsigned>(dof));
        const int nnz = static_cast<int>(fixture.lhs.nnz);
        const int n_nodes = static_cast<int>(fixture.lhs.nNo);
        std::mt19937_64 rng(7u * static_cast<unsigned>(dof));

        Array<Real> values(dof * dof, nnz);
        for (int e = 0; e < values.size(); ++e) {
            values(e) = cornerCaseValue(rng);
        }

        for (int variant = 0; variant < 3; ++variant) {
            SCOPED_TRACE(::testing::Message() << "input variant " << variant);
            Array<Real> input(dof, n_nodes);
            for (int e = 0; e < input.size(); ++e) {
                input(e) = cornerCaseValue(rng);
            }
            if (variant == 2) {
                input(0, 3) = std::numeric_limits<Real>::infinity();
                input(dof - 1, 11) = -std::numeric_limits<Real>::infinity();
            }

            Array<Real> reference(dof, n_nodes);
            reference = 77.0;
            OmpThreadCountGuard::set(1);
            spar_mul::test::set_vv_dynamic_kernel_forced(true);
            spar_mul::fsils_spar_mul_vv(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                        dof, values, input, reference);
            spar_mul::test::set_vv_dynamic_kernel_forced(false);

            for (const int threads : {1, 2, 4}) {
                Array<Real> output(dof, n_nodes);
                output = -55.0;
                OmpThreadCountGuard::set(threads);
                spar_mul::fsils_spar_mul_vv(fixture.lhs, fixture.row_ptr, fixture.col_ptr,
                                            dof, values, input, output);
                expectSameBits(output, reference,
                               "dof " + std::to_string(dof) + " threads " + std::to_string(threads));
            }
        }
    }
}


TEST(FsilsBackendStrategy, SerialStructuredReducedCorrectionsUseExactScalarPath)
{
    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    fe_fsi_linear_solver::distributed_low_rank_correction::Profile profile{};
    profile.distributed = false;
    profile.active_face_corrections = 0;
    profile.active_reduced_corrections = 2;
    profile.active_duplicate_reduced_corrections = 0;
    profile.active_nonduplicate_reduced_corrections = 2;
    profile.has_distinct_multi_reduced_corrections = true;
    profile.reduced_touches_constraint = false;
    profile.grouped_touches_constraint = false;

    const auto selection =
        fe_fsi_linear_solver::BlockSchurStrategySelector::select(lhs, profile, /*con_ncomp=*/1);

    EXPECT_TRUE(selection.require_exact_momentum_low_rank_path);
    EXPECT_FALSE(selection.use_legacy_scalar_schur());
}

TEST(FsilsBackendStrategy, SerialGroupedBorderedCorrectionsUseExactScalarPath)
{
    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    fe_fsi_linear_solver::distributed_low_rank_correction::Profile profile{};
    profile.distributed = false;
    profile.has_grouped_bordered = true;
    profile.active_face_corrections = 0;
    profile.active_reduced_corrections = 2;
    profile.active_duplicate_reduced_corrections = 0;
    profile.active_nonduplicate_reduced_corrections = 2;
    profile.has_distinct_multi_reduced_corrections = true;
    profile.reduced_touches_constraint = false;
    profile.grouped_touches_constraint = false;

    const auto selection =
        fe_fsi_linear_solver::BlockSchurStrategySelector::select(lhs, profile, /*con_ncomp=*/1);

    EXPECT_TRUE(selection.require_exact_momentum_low_rank_path);
    EXPECT_FALSE(selection.use_legacy_scalar_schur());
}

TEST(FsilsBackendStrategy, SingleReducedScalarCorrectionStillUsesLegacyScalarPath)
{
    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    fe_fsi_linear_solver::distributed_low_rank_correction::Profile profile{};
    profile.distributed = false;
    profile.active_face_corrections = 0;
    profile.active_reduced_corrections = 1;
    profile.active_duplicate_reduced_corrections = 0;
    profile.active_nonduplicate_reduced_corrections = 1;
    profile.has_distinct_multi_reduced_corrections = false;
    profile.reduced_touches_constraint = false;
    profile.grouped_touches_constraint = false;

    const auto selection =
        fe_fsi_linear_solver::BlockSchurStrategySelector::select(lhs, profile, /*con_ncomp=*/1);

    EXPECT_FALSE(selection.require_exact_momentum_low_rank_path);
    EXPECT_TRUE(selection.use_momentum_only_low_rank_legacy_scalar_schur);
}

TEST(FsilsBackendStrategy, ForceSchurGmresBypassesLegacyScalarPath)
{
    ScopedEnvVar force_gmres("SVMP_FSILS_BLOCKSCHUR_FORCE_SCHUR_GMRES", "1");
    ScopedUnsetEnvVar force_bicgstab("SVMP_FSILS_BLOCKSCHUR_FORCE_SCHUR_BICGSTAB");

    fe_fsi_linear_solver::FSILS_lhsType lhs{};
    fe_fsi_linear_solver::distributed_low_rank_correction::Profile profile{};
    profile.distributed = true;
    profile.active_face_corrections = 1;
    profile.active_reduced_corrections = 0;
    profile.has_grouped_bordered = false;
    profile.native_face_duplicates_only = true;

    const auto selection =
        fe_fsi_linear_solver::BlockSchurStrategySelector::select(lhs, profile, /*con_ncomp=*/1);

    EXPECT_FALSE(selection.use_legacy_scalar_schur());
    EXPECT_TRUE(selection.prefer_schur_gmres);
}

} // namespace

TEST(FsilsBackend, SerialMatrixUsesExplicitOwnedRowLayout)
{
    const auto pattern = make_2x2_pattern();
    FsilsMatrix matrix(pattern);

    ASSERT_NE(matrix.shared(), nullptr);
    EXPECT_TRUE(matrix.usesOwnedRowOperator());
    EXPECT_TRUE(matrix.shared()->lhs.owned_row_operator);
    EXPECT_EQ(matrix.shared()->lhs.mynNo, matrix.shared()->lhs.nNo);
    EXPECT_EQ(matrix.shared()->owned_node_count, matrix.shared()->lhs.nNo);
}

TEST(FsilsBackend, FactoryCreateVectorWithoutMatrixReturnsStandaloneStorage)
{
    FsilsFactory factory(/*dof_per_node=*/3);

    auto standalone = factory.createVector(/*size=*/5);
    auto* standalone_fsils = dynamic_cast<FsilsVector*>(standalone.get());
    ASSERT_NE(standalone_fsils, nullptr);
    EXPECT_EQ(standalone->backendKind(), BackendKind::FSILS);
    EXPECT_EQ(standalone->size(), 5);
    EXPECT_EQ(standalone_fsils->shared(), nullptr);
    EXPECT_FALSE(standalone_fsils->usesOwnedRowLayout());

    auto overlap_fallback = factory.createVector(/*local_size=*/2, /*global_size=*/7);
    auto* overlap_fallback_fsils = dynamic_cast<FsilsVector*>(overlap_fallback.get());
    ASSERT_NE(overlap_fallback_fsils, nullptr);
    EXPECT_EQ(overlap_fallback->backendKind(), BackendKind::FSILS);
    EXPECT_EQ(overlap_fallback->size(), 7);
    EXPECT_EQ(overlap_fallback_fsils->shared(), nullptr);
    EXPECT_FALSE(overlap_fallback_fsils->usesOwnedRowLayout());
}

TEST(FsilsBackend, FactoryCachesSerialMatrixLayoutForSubsequentVectors)
{
    auto permutation = makeIdentityPermutation(/*size=*/4);
    FsilsFactory factory(/*dof_per_node=*/2, permutation);

    const auto pattern = make_dense_pattern(/*n=*/4);
    auto matrix = factory.createMatrix(pattern);
    auto* fsils_matrix = dynamic_cast<FsilsMatrix*>(matrix.get());
    ASSERT_NE(fsils_matrix, nullptr);

    const auto shared = fsils_matrix->shared();
    ASSERT_NE(shared, nullptr);
    EXPECT_EQ(shared->global_dofs, 4);
    EXPECT_EQ(shared->dof, 2);
    EXPECT_EQ(shared->gnNo, 2);
    EXPECT_EQ(shared->dof_permutation.get(), permutation.get());

    auto vector = factory.createVector(/*size=*/4);
    auto* fsils_vector = dynamic_cast<FsilsVector*>(vector.get());
    ASSERT_NE(fsils_vector, nullptr);
    EXPECT_EQ(fsils_vector->shared(), shared.get());
    EXPECT_TRUE(fsils_vector->usesOwnedRowLayout());
    EXPECT_TRUE(fsils_vector->ownsFeDof(0));
    EXPECT_TRUE(fsils_vector->ownsFeDof(3));
    EXPECT_EQ(fsils_vector->shared()->dof_permutation.get(), permutation.get());

    auto second_vector = factory.createVector(/*size=*/4);
    auto* second_fsils_vector = dynamic_cast<FsilsVector*>(second_vector.get());
    ASSERT_NE(second_fsils_vector, nullptr);
    EXPECT_EQ(second_fsils_vector->shared(), shared.get());

    EXPECT_THROW((void)factory.createVector(/*size=*/3), InvalidArgumentException);
}

TEST(FsilsBackend, DotAcceptsStructurallyEqualLayoutsFromRebuiltMatrices)
{
    // A vector keeps the layout of the matrix that existed when it was
    // created.  Rebuilding the matrix yields a new layout object with the same
    // node layout; dot must accept that pair, as copyFrom does, and still
    // reject a layout with a different global DOF permutation.
    auto permutation = makeIdentityPermutation(/*size=*/4);
    FsilsFactory factory(/*dof_per_node=*/2, permutation);
    const auto pattern = make_dense_pattern(/*n=*/4);

    auto first_matrix = factory.createMatrix(pattern);
    auto first = factory.createVector(/*size=*/4);
    auto second_matrix = factory.createMatrix(pattern);
    auto second = factory.createVector(/*size=*/4);
    auto* first_fsils = dynamic_cast<FsilsVector*>(first.get());
    auto* second_fsils = dynamic_cast<FsilsVector*>(second.get());
    ASSERT_NE(first_fsils, nullptr);
    ASSERT_NE(second_fsils, nullptr);
    ASSERT_NE(first_fsils->shared(), second_fsils->shared());

    auto first_values = first->localSpan();
    auto second_values = second->localSpan();
    ASSERT_EQ(first_values.size(), second_values.size());
    Real expected = 0.0;
    for (std::size_t i = 0; i < first_values.size(); ++i) {
        first_values[i] = static_cast<Real>(i) + 1.0;
        second_values[i] = 2.0 - static_cast<Real>(i);
        expected += first_values[i] * second_values[i];
    }
    EXPECT_DOUBLE_EQ(first->dot(*second), expected);
    EXPECT_DOUBLE_EQ(second->dot(*first), expected);
    EXPECT_NO_THROW(second->copyFrom(*first));

    auto reversed = std::make_shared<DofPermutation>(*permutation);
    std::reverse(reversed->forward.begin(), reversed->forward.end());
    std::reverse(reversed->inverse.begin(), reversed->inverse.end());
    FsilsFactory other_factory(/*dof_per_node=*/2, reversed);
    auto other_matrix = other_factory.createMatrix(pattern);
    auto other = other_factory.createVector(/*size=*/4);
    EXPECT_THROW((void)first->dot(*other), InvalidArgumentException);
    EXPECT_THROW(other->copyFrom(*first), InvalidArgumentException);
}

TEST(FsilsBackend, BackendFactoryCreatesFsilsByKindAndNameAndRejectsInvalidArguments)
{
    auto permutation = makeIdentityPermutation(/*size=*/4);
    BackendFactory::CreateOptions opts{};
    opts.dof_per_node = 2;
    opts.dof_permutation = permutation;

    auto factory_by_kind = BackendFactory::create(BackendKind::FSILS, opts);
    ASSERT_NE(factory_by_kind, nullptr);
    EXPECT_EQ(factory_by_kind->backendKind(), BackendKind::FSILS);

    auto matrix_by_kind = factory_by_kind->createMatrix(make_dense_pattern(/*n=*/4));
    auto* kind_fsils_matrix = dynamic_cast<FsilsMatrix*>(matrix_by_kind.get());
    ASSERT_NE(kind_fsils_matrix, nullptr);
    ASSERT_NE(kind_fsils_matrix->shared(), nullptr);
    EXPECT_EQ(kind_fsils_matrix->shared()->dof, 2);
    EXPECT_EQ(kind_fsils_matrix->shared()->dof_permutation.get(), permutation.get());

    auto vector_by_kind = factory_by_kind->createVector(/*size=*/4);
    auto* kind_fsils_vector = dynamic_cast<FsilsVector*>(vector_by_kind.get());
    ASSERT_NE(kind_fsils_vector, nullptr);
    EXPECT_EQ(kind_fsils_vector->shared(), kind_fsils_matrix->shared().get());

    auto factory_by_name = BackendFactory::create("FSILS", opts);
    ASSERT_NE(factory_by_name, nullptr);
    EXPECT_EQ(factory_by_name->backendKind(), BackendKind::FSILS);

    auto matrix_by_name = factory_by_name->createMatrix(make_dense_pattern(/*n=*/4));
    auto* name_fsils_matrix = dynamic_cast<FsilsMatrix*>(matrix_by_name.get());
    ASSERT_NE(name_fsils_matrix, nullptr);
    ASSERT_NE(name_fsils_matrix->shared(), nullptr);
    EXPECT_EQ(name_fsils_matrix->shared()->dof, 2);
    EXPECT_EQ(name_fsils_matrix->shared()->dof_permutation.get(), permutation.get());

    BackendFactory::CreateOptions invalid_opts{};
    invalid_opts.dof_per_node = 0;
    EXPECT_THROW((void)BackendFactory::create(BackendKind::FSILS, invalid_opts), InvalidArgumentException);
    EXPECT_THROW((void)BackendFactory::create("unknown-backend", opts), InvalidArgumentException);
}

TEST(FsilsBackend, FsilsLegacyStaticsExposeIndependentDefaultStorage)
{
    ScopedVectorLegacyStatics<double> vector_double_scope;
    ScopedVectorLegacyStatics<int> vector_int_scope;
    ScopedArrayLegacyStatics<double> array_double_scope;
    ScopedArrayLegacyStatics<int> array_int_scope;
    ScopedArray3LegacyStatics<double> array3_double_scope;
    ScopedArray3LegacyStatics<int> array3_int_scope;

    resetVectorLegacyStatics<double>();
    resetVectorLegacyStatics<int>();
    resetArrayLegacyStatics<double>();
    resetArrayLegacyStatics<int>();
    resetArray3LegacyStatics<double>();
    resetArray3LegacyStatics<int>();

    EXPECT_TRUE(Vector<double>::show_index_check_message);
    EXPECT_FALSE(Vector<double>::write_enabled);
    EXPECT_EQ(Vector<double>::num_allocated, 0);
    EXPECT_EQ(Vector<double>::active, 0);
    EXPECT_DOUBLE_EQ(Vector<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Vector<double>::memory_returned, 0.0);

    EXPECT_TRUE(Array<double>::show_index_check_message);
    EXPECT_FALSE(Array<double>::write_enabled);
    EXPECT_EQ(Array<double>::id, 0);
    EXPECT_EQ(Array<double>::num_allocated, 0);
    EXPECT_EQ(Array<double>::active, 0);
    EXPECT_DOUBLE_EQ(Array<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Array<double>::memory_returned, 0.0);

    EXPECT_TRUE(Array3<double>::show_index_check_message);
    EXPECT_FALSE(Array3<double>::write_enabled);
    EXPECT_EQ(Array3<double>::num_allocated, 0);
    EXPECT_EQ(Array3<double>::active, 0);
    EXPECT_DOUBLE_EQ(Array3<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Array3<double>::memory_returned, 0.0);

    Vector<double>::num_allocated = 11;
    Vector<double>::write_enabled = true;
    EXPECT_EQ(Vector<int>::num_allocated, 0);
    EXPECT_FALSE(Vector<int>::write_enabled);

    Array<double>::id = 5;
    Array<double>::active = 3;
    EXPECT_EQ(Array<int>::id, 0);
    EXPECT_EQ(Array<int>::active, 0);

    Array3<double>::num_allocated = 7;
    Array3<double>::memory_in_use = 96.0;
    EXPECT_EQ(Array3<int>::num_allocated, 0);
    EXPECT_DOUBLE_EQ(Array3<int>::memory_in_use, 0.0);
}

TEST(FsilsBackend, FsilsLegacyStaticsTrackLegacyContainerLifecycle)
{
    ScopedVectorLegacyStatics<double> vector_scope;
    ScopedArrayLegacyStatics<double> array_scope;
    ScopedArray3LegacyStatics<double> array3_scope;

    resetVectorLegacyStatics<double>();
    resetArrayLegacyStatics<double>();
    resetArray3LegacyStatics<double>();

    {
        Vector<double> values(3);
        EXPECT_EQ(Vector<double>::num_allocated, 1);
        EXPECT_EQ(Vector<double>::active, 1);
        EXPECT_DOUBLE_EQ(Vector<double>::memory_in_use, 3.0 * sizeof(double));
        EXPECT_DOUBLE_EQ(Vector<double>::memory_returned, 0.0);
    }
    EXPECT_EQ(Vector<double>::num_allocated, 1);
    EXPECT_EQ(Vector<double>::active, 0);
    EXPECT_DOUBLE_EQ(Vector<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Vector<double>::memory_returned, 3.0 * sizeof(double));

    {
        Array<double> values;
        EXPECT_EQ(Array<double>::id, 1);
        EXPECT_EQ(Array<double>::num_allocated, 1);
        EXPECT_EQ(Array<double>::active, 1);
        values.resize(2, 3);
    }
    EXPECT_EQ(Array<double>::id, 0);
    EXPECT_EQ(Array<double>::num_allocated, 1);
#if Array_gather_stats
    EXPECT_EQ(Array<double>::active, 0);
    EXPECT_DOUBLE_EQ(Array<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Array<double>::memory_returned, 6.0 * sizeof(double));
#else
    EXPECT_EQ(Array<double>::active, 1);
    EXPECT_DOUBLE_EQ(Array<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Array<double>::memory_returned, 0.0);
#endif

    {
        Array3<double> tensor(2, 2, 2);
        EXPECT_EQ(Array3<double>::num_allocated, 1);
        EXPECT_EQ(Array3<double>::active, 1);
        EXPECT_DOUBLE_EQ(Array3<double>::memory_in_use, 8.0 * sizeof(double));
        EXPECT_DOUBLE_EQ(Array3<double>::memory_returned, 0.0);
    }
    EXPECT_EQ(Array3<double>::num_allocated, 1);
    EXPECT_EQ(Array3<double>::active, 0);
    EXPECT_DOUBLE_EQ(Array3<double>::memory_in_use, 0.0);
    EXPECT_DOUBLE_EQ(Array3<double>::memory_returned, 8.0 * sizeof(double));
}

TEST(FsilsBackend, SolveCG2x2)
{
    FsilsFactory factory;
    const auto pattern = make_2x2_pattern();
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(2);
    auto x = factory.createVector(2);

    // A = [[4,1],[1,3]], b = [1,2] => x = [1/11, 7/11]
    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        1.0, 3.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[2] = {1.0, 2.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::CG;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-12;
    opts.abs_tol = 1e-12;
    opts.max_iter = 200;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);
    EXPECT_EQ(rep.message.find("blockschur"), std::string::npos);
    EXPECT_EQ(rep.message.find("fallback"), std::string::npos);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-8);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-8);
}

TEST(FsilsBackend, CreateLinearSolverNormalizesMetadataDrivenBlockSchurOptions)
{
    FsilsFactory factory(/*dof_per_node=*/3);

    SolverOptions opts{};
    opts.method = SolverMethod::BlockSchur;

    BlockLayout field_layout{};
    field_layout.blocks.push_back({"velocity", 0, 2, BlockRole::PrimaryField});
    field_layout.blocks.push_back({"pressure", 2, 1, BlockRole::ConstraintField});
    field_layout.primary_block = 0;
    field_layout.constraint_block = 1;
    opts.block_layout = field_layout;

    MixedBlockLayout mixed{};
    mixed.field_unknowns = 9;
    mixed.auxiliary_unknowns = 1;
    mixed.total_unknowns = 10;
    mixed.blocks.push_back({"velocity", 0, 8, BlockRole::PrimaryField, MixedBlockKind::Field});
    mixed.blocks.push_back({"pressure", 8, 1, BlockRole::ConstraintField, MixedBlockKind::Field});
    MixedBlockDescriptor stiff_aux{"stiff_aux",
                                   9,
                                   1,
                                   BlockRole::AuxiliaryField,
                                   MixedBlockKind::Auxiliary,
                                   /*block_diagonal_suitable=*/false,
                                   /*special_precondition=*/true};
    stiff_aux.assembly_mode = MixedBlockAssemblyMode::BorderedReduced;
    stiff_aux.row_ownership = MixedRowOwnershipPolicy::SingleOwner;
    stiff_aux.single_owner_rank = 0;
    mixed.blocks.push_back(stiff_aux);
    mixed.primary_block = 0;
    mixed.constraint_block = 1;
    opts.mixed_block_layout = mixed;

    auto solver = factory.createLinearSolver(opts);
    const auto& stored = solver->getOptions();
    EXPECT_TRUE(stored.fsils_use_rcs);
    EXPECT_EQ(stored.fsils_blockschur_schur_preconditioner,
              FsilsBlockSchurSchurPreconditioner::AlgebraicSchur);
    EXPECT_EQ(stored.fsils_blockschur_primary_approximation,
              FsilsBlockSchurPrimaryApproximation::ASM);
}

TEST(FsilsBackend, CreateLinearSolverRejectsInvalidNativeAuxiliaryPartition)
{
    FsilsFactory factory(/*dof_per_node=*/3);

    SolverOptions opts{};
    MixedBlockLayout mixed{};
    mixed.field_unknowns = 2;
    mixed.auxiliary_unknowns = 1;
    mixed.total_unknowns = 3;

    MixedBlockDescriptor velocity{"velocity", 0, 2, BlockRole::PrimaryField,
                                  MixedBlockKind::Field};
    velocity.node_component_start = 0;
    velocity.node_component_count = 2;
    mixed.blocks.push_back(velocity);

    MixedBlockDescriptor aux{"temperature_aux", 2, 1, BlockRole::AuxiliaryField,
                             MixedBlockKind::Auxiliary};
    aux.assembly_mode = MixedBlockAssemblyMode::NativeOwnedRows;
    aux.row_ownership = MixedRowOwnershipPolicy::BackendDofOwner;
    aux.row_owner_ranks = {0};
    mixed.blocks.push_back(aux);
    opts.mixed_block_layout = mixed;

    EXPECT_THROW((void)factory.createLinearSolver(opts), InvalidArgumentException);

    mixed.blocks.back().node_component_start = 2;
    mixed.blocks.back().node_component_count = 1;
    opts.mixed_block_layout = mixed;
    EXPECT_NO_THROW((void)factory.createLinearSolver(opts));
}

TEST(FsilsBackend, SolveCGDof2SingleNode)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(2);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(2);
    auto x = factory.createVector(2);

    // A = [[4,1],[1,3]], b = [1,2] => x = [1/11, 7/11]
    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        1.0, 3.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[2] = {1.0, 2.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::CG;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-12;
    opts.abs_tol = 1e-12;
    opts.max_iter = 200;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-8);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-8);
}

TEST(FsilsBackend, SolveGMRESDof2SingleNode)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(2);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(2);
    auto x = factory.createVector(2);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        1.0, 3.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[2] = {1.0, 2.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::GMRES;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-12;
    opts.abs_tol = 1e-12;
    opts.max_iter = 200;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);
    EXPECT_LE(rep.relative_residual, opts.rel_tol * 10.0);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-8);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-8);

    auto Ax = factory.createVector(2);
    A->mult(*x, *Ax);
    const auto ax = Ax->localSpan();
    const auto bb = b->localSpan();
    Real r2 = 0.0;
    Real b2 = 0.0;
    for (std::size_t i = 0; i < bb.size(); ++i) {
        const Real ri = bb[i] - ax[i];
        r2 += ri * ri;
        b2 += bb[i] * bb[i];
    }
    const Real rel = std::sqrt(r2) / std::max<Real>(std::sqrt(b2), 1e-30);
    EXPECT_LE(rel, opts.rel_tol * 10.0);
}

// The solve timing and backend metrics blocks print under the registered
// timing gate as the matrix layout agreed it at creation, and only then.
TEST(FsilsBackend, GmresTimingBlocksPrintOnlyUnderTheTimingGate)
{
    for (const bool on : {false, true}) {
        ScopedEnvVar gate("SVMP_ASSEMBLY_TIMING", on ? "1" : "0");
        FsilsFactory factory(/*dof_per_node=*/2);
        const auto pattern = make_dense_pattern(2);
        auto A = factory.createMatrix(pattern);
        auto b = factory.createVector(2);
        auto x = factory.createVector(2);

        auto viewA = A->createAssemblyView();
        viewA->beginAssemblyPhase();
        const GlobalIndex dofs[2] = {0, 1};
        const Real Ke[4] = {4.0, 1.0,
                            1.0, 3.0};
        viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
        viewA->finalizeAssembly();
        A->finalizeAssembly();
        auto viewb = b->createAssemblyView();
        viewb->beginAssemblyPhase();
        const Real be[2] = {1.0, 2.0};
        viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
        viewb->finalizeAssembly();

        SolverOptions opts;
        opts.method = SolverMethod::GMRES;
        opts.preconditioner = PreconditionerType::Diagonal;
        opts.rel_tol = 1e-12;
        opts.abs_tol = 1e-12;
        opts.max_iter = 200;
        auto solver = factory.createLinearSolver(opts);
        ::testing::internal::CaptureStderr();
        const auto rep = solver->solve(*A, *x, *b);
        const auto err = ::testing::internal::GetCapturedStderr();
        EXPECT_TRUE(rep.converged);
        EXPECT_EQ(err.find("--- fsils_solve TIMING (rank 0) ---") != std::string::npos, on) << err;
        EXPECT_EQ(err.find("=== FSILS BACKEND METRICS (rank 0) ===") != std::string::npos, on) << err;
    }
}

// The aggregation multigrid's smoother degree and strength threshold are
// numerical overrides that the environment can set: a set name replaces the
// solver option of the same setting, also when the options are set again from
// getOptions(); an unset or empty name keeps it; a value outside the
// setting's range is refused.  The other multigrid settings stay the options'.
TEST(FsilsBackend, EnvironmentReplacesTheMultigridSmootherDegreeAndStrengthThreshold)
{
    constexpr const char* kDegree = "SVMP_FSILS_AMG_SMOOTHER_DEGREE";
    constexpr const char* kThreshold = "SVMP_FSILS_AMG_STRENGTH_THRESHOLD";
    SolverOptions opts;
    opts.method = SolverMethod::GMRES;
    opts.preconditioner = PreconditionerType::RowColumnScaling;
    opts.fsils_use_rcs = true;
    opts.right_preconditioner = RightPreconditionerType::Amg;
    opts.amg_smoother_degree = 3;
    opts.amg_strength_threshold = 0.0;
    opts.amg_coarse_nodes = 40;
    {
        const ScopedUnsetEnvVar no_degree(kDegree);
        const ScopedUnsetEnvVar no_threshold(kThreshold);
        const FsilsLinearSolver solver(opts);
        EXPECT_EQ(solver.getOptions().amg_smoother_degree, 3);
        EXPECT_EQ(solver.getOptions().amg_strength_threshold, 0.0);
    }
    {
        const ScopedEnvVar degree(kDegree, "");
        const ScopedEnvVar threshold(kThreshold, "");
        const FsilsLinearSolver solver(opts);
        EXPECT_EQ(solver.getOptions().amg_smoother_degree, 3);
        EXPECT_EQ(solver.getOptions().amg_strength_threshold, 0.0);
    }
    {
        const ScopedEnvVar degree(kDegree, "1");
        const ScopedEnvVar threshold(kThreshold, "0.08");
        FsilsLinearSolver solver(opts);
        EXPECT_EQ(solver.getOptions().amg_smoother_degree, 1);
        EXPECT_EQ(solver.getOptions().amg_strength_threshold, 0.08);
        EXPECT_EQ(solver.getOptions().amg_coarse_nodes, 40);
        EXPECT_EQ(solver.getOptions().amg_max_levels, opts.amg_max_levels);
        EXPECT_EQ(solver.getOptions().amg_smooth_prolongator, opts.amg_smooth_prolongator);
        EXPECT_EQ(solver.getOptions().amg_lambda_iterations, opts.amg_lambda_iterations);
        solver.setOptions(solver.getOptions());
        EXPECT_EQ(solver.getOptions().amg_smoother_degree, 1);
        EXPECT_EQ(solver.getOptions().amg_strength_threshold, 0.08);
    }
    {
        const ScopedEnvVar degree(kDegree, "2");
        const ScopedUnsetEnvVar no_threshold(kThreshold);
        const FsilsLinearSolver solver(opts);
        EXPECT_EQ(solver.getOptions().amg_smoother_degree, 2);
        EXPECT_EQ(solver.getOptions().amg_strength_threshold, 0.0);
    }
    for (const char* bad : {"0", "-1", "2.5", "two"}) {
        const ScopedEnvVar degree(kDegree, bad);
        const ScopedUnsetEnvVar no_threshold(kThreshold);
        EXPECT_THROW(FsilsLinearSolver{opts}, InvalidArgumentException) << kDegree << "=" << bad;
    }
    for (const char* bad : {"-0.1", "inf", "nan", "strong"}) {
        const ScopedUnsetEnvVar no_degree(kDegree);
        const ScopedEnvVar threshold(kThreshold, bad);
        EXPECT_THROW(FsilsLinearSolver{opts}, InvalidArgumentException) << kThreshold << "=" << bad;
    }
}

TEST(FsilsBackend, SolveBlockSchurDof3SingleNode)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);
    auto x = factory.createVector(3);

    // 2D saddle-point layout per node: (u, v, p), with A = [K D; -G L] and G = -D^T
    // => (-G) = D^T in the assembled matrix.
    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[3] = {1.0, 2.0, 3.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 0.4;
    opts.abs_tol = 0.0;
    opts.max_iter = 10;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 3u);

    // The FSILS NS solver is an iterative saddle-point routine; validate by residual reduction.
    auto Ax = factory.createVector(3);
    A->mult(*x, *Ax);
    const auto ax = Ax->localSpan();
    const auto bb = b->localSpan();
    ASSERT_EQ(ax.size(), bb.size());

    Real r2 = 0.0;
    Real b2 = 0.0;
    for (std::size_t i = 0; i < bb.size(); ++i) {
        const Real ri = bb[i] - ax[i];
        r2 += ri * ri;
        b2 += bb[i] * bb[i];
    }
    const Real denom = std::sqrt(b2);
    const Real rel = std::sqrt(r2) / ((denom > 1e-30) ? denom : 1e-30);
    EXPECT_LE(rel, opts.rel_tol + 1e-12);
}

TEST(FsilsBackend,
     BlockSchurNonfiniteResultForcesOneRetryThenFailsClosed)
{
    // The safety retry is mandatory for a finite RHS followed by backend
    // NaN/Inf state; it must not depend on the opt-in retry for ordinary
    // finite tolerance misses.
    ScopedUnsetEnvVar retry_enable(
        "SVMP_FSILS_ENABLE_BLOCKSCHUR_TRUE_RESIDUAL_RETRY");
    ScopedEnvVar retry_max_iter(
        "SVMP_FSILS_BLOCKSCHUR_TRUE_RESIDUAL_RETRY_MAX_ITER", "4");

    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);
    auto x = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real Ke[9] = {
        nan, 1.0, 1.0,
        1.0, 3.0, 0.0,
        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[3] = {1.0, 2.0, 3.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-10;
    opts.max_iter = 2;
    opts.krylov_dim = 4;
    opts.fsils_blockschur_gm_max_iter = 4;
    opts.fsils_blockschur_cg_max_iter = 4;
    opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::Always;
    BlockLayout layout;
    layout.blocks.push_back(
        {"velocity", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back(
        {"pressure", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    const auto report = solver->solve(*A, *x, *b);

    EXPECT_FALSE(report.converged);
    EXPECT_TRUE(report.numerical_breakdown);
    EXPECT_EQ(report.blockschur_true_residual_retries, 1);
    EXPECT_TRUE(std::isinf(
        static_cast<double>(report.final_residual_norm)));
    EXPECT_TRUE(std::isinf(
        static_cast<double>(report.relative_residual)));
    EXPECT_NE(report.message.find("numerical breakdown"),
              std::string::npos)
        << report.message;
    for (const auto value : x->localSpan()) {
        EXPECT_TRUE(std::isfinite(static_cast<double>(value)));
        EXPECT_EQ(value, Real{0.0});
    }
}

TEST(FsilsBackend,
     BlockSchurNonfiniteRightHandSideFailsClosedWithoutRetry)
{
    // A retry is reserved for a finite caller RHS followed by a backend
    // breakdown.  Invalid input must fail once without repeating the same
    // destructive solve.
    ScopedEnvVar retry_enable(
        "SVMP_FSILS_ENABLE_BLOCKSCHUR_TRUE_RESIDUAL_RETRY", "1");

    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);
    auto x = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {
        4.0, 0.0, 1.0,
        0.0, 3.0, 1.0,
        1.0, 1.0, 0.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real be[3] = {1.0, nan, 2.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-10;
    opts.max_iter = 2;
    opts.krylov_dim = 4;
    opts.fsils_blockschur_gm_max_iter = 4;
    opts.fsils_blockschur_cg_max_iter = 4;
    opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::Always;
    BlockLayout layout;
    layout.blocks.push_back(
        {"velocity", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back(
        {"pressure", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    const auto report = solver->solve(*A, *x, *b);

    EXPECT_FALSE(report.converged);
    EXPECT_TRUE(report.numerical_breakdown);
    EXPECT_EQ(report.blockschur_true_residual_retries, 0);
    EXPECT_TRUE(std::isinf(
        static_cast<double>(report.final_residual_norm)));
    EXPECT_TRUE(std::isinf(
        static_cast<double>(report.relative_residual)));
    for (const auto value : x->localSpan()) {
        EXPECT_TRUE(std::isfinite(static_cast<double>(value)));
        EXPECT_EQ(value, Real{0.0});
    }
}

TEST(FsilsBackend,
     SolveBlockSchurDof8WithAuxiliaryPrimaryAndSparseNativeVelocityFace)
{
    constexpr int dof = 8;
    FsilsFactory factory(/*dof_per_node=*/dof);
    const auto pattern = make_dense_pattern(dof);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(dof);
    auto x = factory.createVector(dof);

    std::array<GlobalIndex, dof> dofs{};
    for (int component = 0; component < dof; ++component) {
        dofs[static_cast<std::size_t>(component)] = component;
    }

    // Computational partition:
    //   K = [Velocity(3), phi(1), extension velocity E(3)]
    //   S = [Pressure(1)]
    // Auxiliary rows have their own diagonal/cross-coupled equations and are
    // deliberately nonzero in the manufactured solution.
    std::array<Real, dof * dof> matrix{};
    for (int component = 0; component < 7; ++component) {
        matrix[static_cast<std::size_t>(component * dof + component)] =
            static_cast<Real>(5.0 + 0.25 * component);
    }
    for (int component = 0; component < 6; ++component) {
        matrix[static_cast<std::size_t>(component * dof + component + 1)] =
            Real(0.1);
        matrix[static_cast<std::size_t>((component + 1) * dof + component)] =
            Real(0.1);
    }
    const std::array<Real, 7> pressure_coupling{
        Real(0.40), Real(-0.30), Real(0.20), Real(0.10),
        Real(-0.08), Real(0.06), Real(-0.04)};
    for (int component = 0; component < 7; ++component) {
        matrix[static_cast<std::size_t>(component * dof + 7)] =
            pressure_coupling[static_cast<std::size_t>(component)];
        matrix[static_cast<std::size_t>(7 * dof + component)] =
            pressure_coupling[static_cast<std::size_t>(component)];
    }
    matrix[static_cast<std::size_t>(7 * dof + 7)] = Real(1.5);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    viewA->addMatrixEntries(dofs, matrix, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    const std::array<Real, dof> exact{
        Real(0.25), Real(-0.50), Real(0.75), Real(0.40),
        Real(-0.30), Real(0.20), Real(-0.10), Real(0.60)};
    std::array<Real, dof> rhs{};
    for (int row = 0; row < dof; ++row) {
        for (int col = 0; col < dof; ++col) {
            rhs[static_cast<std::size_t>(row)] +=
                matrix[static_cast<std::size_t>(row * dof + col)] *
                exact[static_cast<std::size_t>(col)];
        }
    }
    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    viewb->addVectorEntries(dofs, rhs, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    // Exercise the native-face representation at the same 7+1 width used by
    // the coupled free-surface system.  The sparse {0,2} component set must
    // remain on physical Velocity rows 0 and 2; compacting it to rows 0 and 1
    // would corrupt both the face operator and its BlockSchur preconditioner.
    RankOneUpdate update{};
    update.sigma = Real(35.0);
    update.active_components = {0, 2};
    update.prefer_native_face = true;
    update.v = {{0, Real(0.18)}, {2, Real(-0.11)}};
    auto exact_vector = factory.createVector(dof);
    std::copy(exact.begin(), exact.end(), exact_vector->localSpan().begin());
    addRankOneContributionSerial(
        factory, *b, *exact_vector,
        std::span<const RankOneUpdate>(&update, 1));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-10;
    opts.abs_tol = 1e-12;
    opts.max_iter = 50;
    opts.krylov_dim = 80;
    opts.fsils_blockschur_gm_max_iter = 200;
    opts.fsils_blockschur_cg_max_iter = 200;
    opts.fsils_blockschur_gm_rel_tol = 1e-12;
    opts.fsils_blockschur_cg_rel_tol = 1e-12;
    opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::Always;
    BlockLayout layout;
    layout.blocks.push_back({"VelocityAuxiliaryComputationalPrimary", 0, 7,
                             BlockRole::PrimaryField});
    layout.blocks.push_back({"Pressure", 7, 1,
                             BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    solver->setRankOneUpdates(std::span<const RankOneUpdate>(&update, 1));
    const auto report = solver->solve(*A, *x, *b);
    ASSERT_TRUE(report.converged) << report.message;
    EXPECT_GT(report.blockschur_outer_iterations, 0);
    EXPECT_EQ(report.iterations, report.blockschur_outer_iterations);
    EXPECT_EQ(report.message.find("fallback"), std::string::npos)
        << report.message;
    EXPECT_LE(report.relative_residual, opts.rel_tol);

    const Real true_relative_residual =
        fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b,
            std::span<const RankOneUpdate>(&update, 1));
    EXPECT_LE(true_relative_residual, Real(1e-9));

    const auto solution = x->localSpan();
    ASSERT_EQ(solution.size(), exact.size());
    for (std::size_t i = 0; i < exact.size(); ++i) {
        EXPECT_NEAR(solution[i], exact[i], 1e-8);
    }
}

TEST(FsilsBackend, BlockSchurRejectsNonFinalPressureWithoutAuxiliaryGrouping)
{
    constexpr int dof = 8;
    FsilsFactory factory(/*dof_per_node=*/dof);
    const auto pattern = make_dense_pattern(dof);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(dof);
    auto x = factory.createVector(dof);

    std::array<GlobalIndex, dof> dofs{};
    std::array<Real, dof * dof> identity{};
    std::array<Real, dof> rhs{};
    for (int component = 0; component < dof; ++component) {
        dofs[static_cast<std::size_t>(component)] = component;
        identity[static_cast<std::size_t>(component * dof + component)] =
            Real(1.0);
        rhs[static_cast<std::size_t>(component)] = Real(1.0);
    }

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    viewA->addMatrixEntries(dofs, identity, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();
    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    viewb->addVectorEntries(dofs, rhs, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    BlockLayout malformed;
    malformed.blocks.push_back({"Velocity", 0, 3,
                                BlockRole::PrimaryField});
    malformed.blocks.push_back({"Pressure", 3, 1,
                                BlockRole::ConstraintField});
    malformed.blocks.push_back({"phi", 4, 1,
                                BlockRole::AuxiliaryField});
    malformed.blocks.push_back({"LevelSetAdvectionVelocity", 5, 3,
                                BlockRole::AuxiliaryField});
    malformed.primary_block = 0;
    malformed.constraint_block = 1;
    opts.block_layout = malformed;

    auto solver = factory.createLinearSolver(opts);
    EXPECT_THROW((void)solver->solve(*A, *x, *b), NotImplementedException);

    // Component-count equality is insufficient: these blocks overlap at
    // component 6 and leave component 7 uncovered even though 7 + 1 == 8.
    BlockLayout overlapping;
    overlapping.blocks.push_back({"computational_primary", 0, 7,
                                  BlockRole::PrimaryField});
    overlapping.blocks.push_back({"Pressure", 6, 1,
                                  BlockRole::ConstraintField});
    overlapping.primary_block = 0;
    overlapping.constraint_block = 1;
    opts.block_layout = overlapping;
    auto overlapping_solver = factory.createLinearSolver(opts);
    EXPECT_THROW((void)overlapping_solver->solve(*A, *x, *b),
                 NotImplementedException);
}

TEST(FsilsBackend, BlockSchurPreservesWeaklyAnchoredConstraintMean)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    auto A = factory.createMatrix(make_dense_pattern(3));
    auto b = factory.createVector(3);
    auto exact = factory.createVector(3);
    auto x = factory.createVector(3);
    // The third coordinate is uniquely determined. Scaling its units makes
    // shifting it to zero fit inside the relative tolerance on the full RHS.
    constexpr Real scale = 1e-5;
    const GlobalIndex dofs[] = {0, 1, 2};
    const Real values[] = {4, 1, 0, 1, 3, 0, 0, 0, scale};
    auto view = A->createAssemblyView();
    view->beginAssemblyPhase();
    view->addMatrixEntries(dofs, values, assembly::AddMode::Insert);
    view->finalizeAssembly();
    A->finalizeAssembly();

    RankOneUpdate update{};
    update.sigma = 80;
    update.active_components = {0, 1};
    update.v = {{0, 0.20}, {1, -0.10}};
    const std::span<const RankOneUpdate> updates(&update, 1);
    auto xs = exact->localSpan();
    xs[0] = 1;
    xs[1] = -0.5;
    xs[2] = 3;
    A->mult(*exact, *b);
    addRankOneContributionSerial(factory, *b, *exact, updates);

    SolverOptions options;
    options.method = SolverMethod::BlockSchur;
    options.preconditioner = PreconditionerType::Diagonal;
    options.rel_tol = 1e-5;
    options.abs_tol = 1e-14;
    options.fsils_blockschur_gm_rel_tol = 1e-13;
    options.fsils_blockschur_cg_rel_tol = 1e-13;
    options.fsils_residual_check_policy = FsilsResidualCheckPolicy::Always;
    BlockLayout layout;
    layout.blocks = {{"primary", 0, 2, BlockRole::PrimaryField},
                     {"multiplier", 2, 1, BlockRole::ConstraintField}};
    layout.primary_block = 0;
    layout.constraint_block = 1;
    options.block_layout = layout;
    auto solver = factory.createLinearSolver(options);
    solver->setRankOneUpdates(updates);
    const auto report = solver->solve(*A, *x, *b);
    ASSERT_TRUE(report.converged) << report.message;
    EXPECT_NEAR(x->localSpan()[2], xs[2], 1e-7);
    EXPECT_LE(fullOperatorRelativeResidualSerial(factory, *A, *x, *b, updates), options.rel_tol);
}

TEST(FsilsBackend, RankOneUpdateSolversConverge)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    RankOneUpdate upd{};
    upd.sigma = 2000.0;
    upd.active_components = {0, 1};
    upd.v = {
        {0, 0.10},
        {1, 0.05},
    };

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real dot_exact = 0.15;
    const Real scale_exact = upd.sigma * dot_exact;
    const Real be[3] = {
        6.0 + scale_exact * 0.10,
        4.0 + scale_exact * 0.05,
        2.0,
    };
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    const std::array<SolverMethod, 2> methods{
        SolverMethod::BlockSchur,
        SolverMethod::GMRES,
    };

    for (const auto method : methods) {
        SCOPED_TRACE(method == SolverMethod::BlockSchur ? "blockschur" : "gmres");
        auto x = factory.createVector(3);

        SolverOptions opts;
        if (method == SolverMethod::BlockSchur) {
            opts.method = SolverMethod::BlockSchur;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 20;
            opts.krylov_dim = 40;
            opts.fsils_blockschur_gm_max_iter = 120;
            opts.fsils_blockschur_cg_max_iter = 120;
            opts.fsils_blockschur_gm_rel_tol = 1e-10;
            opts.fsils_blockschur_cg_rel_tol = 1e-10;
            BlockLayout layout;
            layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
            layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
            layout.primary_block = 0;
            layout.constraint_block = 1;
            opts.block_layout = layout;
        } else {
            opts.method = SolverMethod::GMRES;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 200;
            opts.krylov_dim = 80;
            opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::RetryOnly;
        }

        auto solver = factory.createLinearSolver(opts);
        ASSERT_TRUE(solver->supportsNativeRankOneUpdates());
        solver->setRankOneUpdates(std::span<const RankOneUpdate>(&upd, 1));

        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);

        auto Ax = factory.createVector(3);
        A->mult(*x, *Ax);
        auto axs = Ax->localSpan();
        const auto xs = x->localSpan();
        const Real dot = static_cast<Real>(0.10) * xs[0] + static_cast<Real>(0.05) * xs[1];
        axs[0] += upd.sigma * dot * static_cast<Real>(0.10);
        axs[1] += upd.sigma * dot * static_cast<Real>(0.05);

        const auto bb = b->localSpan();
        Real r2 = 0.0;
        Real b2 = 0.0;
        for (std::size_t i = 0; i < bb.size(); ++i) {
            const Real ri = bb[i] - axs[i];
            r2 += ri * ri;
            b2 += bb[i] * bb[i];
        }
        const Real rel = std::sqrt(r2) / std::max<Real>(std::sqrt(b2), 1e-30);
        EXPECT_LE(rel, 1e-8);
    }
}

namespace {

/// A scalar (one DOF per node) FSILS system K x = b with a dense low-rank
/// update, K the 1D Laplacian on 5 nodes; b = (K + sigma u w^T) x_exact.
struct ScalarLowRankSystem {
    static constexpr GlobalIndex n = 5;
    std::unique_ptr<GenericMatrix> A;
    std::unique_ptr<GenericVector> b;
    std::array<Real, n> x_exact{1.0, -2.0, 3.0, 0.5, -1.5};
    std::vector<std::pair<GlobalIndex, Real>> u{{0, 0.5}, {1, 0.25}, {2, -0.75}, {3, 0.25}, {4, 0.5}};
    std::vector<std::pair<GlobalIndex, Real>> w{{0, 0.25}, {1, 0.5}, {2, 0.25}, {3, -0.5}, {4, 0.75}};
    Real sigma{3.0};
};

ScalarLowRankSystem makeScalarLowRankSystem(const FsilsFactory& factory, bool symmetric)
{
    ScalarLowRankSystem s;
    if (symmetric) {
        s.w = s.u;
    }
    const auto pattern = make_dense_pattern(ScalarLowRankSystem::n);
    s.A = factory.createMatrix(pattern);
    s.b = factory.createVector(ScalarLowRankSystem::n);
    std::array<GlobalIndex, ScalarLowRankSystem::n> dofs{};
    std::array<Real, ScalarLowRankSystem::n * ScalarLowRankSystem::n> K{};
    for (GlobalIndex i = 0; i < ScalarLowRankSystem::n; ++i) {
        dofs[static_cast<std::size_t>(i)] = i;
        K[static_cast<std::size_t>(i * ScalarLowRankSystem::n + i)] = 2.0;
        if (i > 0) {
            K[static_cast<std::size_t>(i * ScalarLowRankSystem::n + i - 1)] = -1.0;
        }
        if (i + 1 < ScalarLowRankSystem::n) {
            K[static_cast<std::size_t>(i * ScalarLowRankSystem::n + i + 1)] = -1.0;
        }
    }
    auto viewA = s.A->createAssemblyView();
    viewA->beginAssemblyPhase();
    viewA->addMatrixEntries(dofs, K, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    s.A->finalizeAssembly();

    Real wx = 0.0;
    for (const auto& [dof, value] : s.w) {
        wx += value * s.x_exact[static_cast<std::size_t>(dof)];
    }
    std::array<Real, ScalarLowRankSystem::n> rhs{};
    for (GlobalIndex i = 0; i < ScalarLowRankSystem::n; ++i) {
        for (GlobalIndex j = 0; j < ScalarLowRankSystem::n; ++j) {
            rhs[static_cast<std::size_t>(i)] +=
                K[static_cast<std::size_t>(i * ScalarLowRankSystem::n + j)] * s.x_exact[static_cast<std::size_t>(j)];
        }
    }
    for (const auto& [dof, value] : s.u) {
        rhs[static_cast<std::size_t>(dof)] += s.sigma * value * wx;
    }
    auto viewb = s.b->createAssemblyView();
    viewb->beginAssemblyPhase();
    viewb->addVectorEntries(dofs, rhs, assembly::AddMode::Insert);
    viewb->finalizeAssembly();
    return s;
}

SolverOptions scalarLowRankOptions(SolverMethod method)
{
    SolverOptions opts;
    opts.method = method;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-13;
    opts.abs_tol = 1e-15;
    opts.max_iter = 200;
    return opts;
}

} // namespace

// FSILS's scalar GMRES (one DOF per node) applied neither the coupled faces
// nor the native low-rank updates; with them it now takes the vector GMRES.
// The solver checks the true residual of the full operator.
TEST(FsilsBackend, ScalarGmresAppliesNativeLowRankUpdates)
{
    FsilsFactory factory(/*dof_per_node=*/1);
    for (int variant = 0; variant < 3; ++variant) {
        SCOPED_TRACE(variant == 0 ? "rank-one" : variant == 1 ? "rank-one as a native face" : "reduced field update");
        auto s = makeScalarLowRankSystem(factory, /*symmetric=*/variant < 2);
        auto x = factory.createVector(ScalarLowRankSystem::n);
        auto solver = factory.createLinearSolver(scalarLowRankOptions(SolverMethod::GMRES));
        ASSERT_TRUE(solver->supportsNativeRankOneUpdates());
        ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
        RankOneUpdate rank_one;
        ReducedFieldUpdate reduced;
        if (variant < 2) {
            rank_one.sigma = s.sigma;
            rank_one.v = s.u;
            rank_one.prefer_native_face = (variant == 1);
            solver->setRankOneUpdates(std::span<const RankOneUpdate>(&rank_one, 1));
        } else {
            reduced.sigma = s.sigma;
            reduced.left = s.u;
            reduced.right = s.w;
            solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(&reduced, 1));
        }
        const auto report = solver->solve(*s.A, *x, *s.b);
        ASSERT_TRUE(report.converged) << report.message;
        const auto xs = x->localSpan();
        ASSERT_EQ(xs.size(), s.x_exact.size());
        for (std::size_t i = 0; i < xs.size(); ++i) {
            EXPECT_NEAR(xs[i], s.x_exact[i], 1e-11) << i;
        }
    }
}

// CG and BiCGSTAB do not apply native low-rank updates: they report no
// native support and refuse a solve with updates set, naming the remedy;
// without updates they solve as before.
TEST(FsilsBackend, CgAndBiCgstabRefuseNativeLowRankUpdates)
{
    FsilsFactory factory(/*dof_per_node=*/1);
    for (const auto method : {SolverMethod::CG, SolverMethod::BiCGSTAB}) {
        SCOPED_TRACE(method == SolverMethod::CG ? "CG" : "BiCGSTAB");
        auto s = makeScalarLowRankSystem(factory, /*symmetric=*/true);
        auto solver = factory.createLinearSolver(scalarLowRankOptions(method));
        EXPECT_FALSE(solver->supportsNativeRankOneUpdates());
        EXPECT_FALSE(solver->supportsNativeReducedFieldUpdates());
        RankOneUpdate rank_one;
        rank_one.sigma = s.sigma;
        rank_one.v = s.u;
        solver->setRankOneUpdates(std::span<const RankOneUpdate>(&rank_one, 1));
        auto x = factory.createVector(ScalarLowRankSystem::n);
        try {
            (void)solver->solve(*s.A, *x, *s.b);
            ADD_FAILURE() << "the solve with a native update was not refused";
        } catch (const NotImplementedException& e) {
            EXPECT_NE(std::string(e.what()).find("use GMRES or BlockSchur"), std::string::npos) << e.what();
        }
        solver->setRankOneUpdates({});
        auto y = factory.createVector(ScalarLowRankSystem::n);
        const auto report = solver->solve(*s.A, *y, *s.b);
        EXPECT_TRUE(report.converged) << report.message;
    }
}

TEST(FsilsBackend, RankOneUpdateSolversConverge4DOF)
{
    constexpr int dof = 4;
    constexpr GlobalIndex n_nodes = 3;
    constexpr GlobalIndex n_global = n_nodes * dof;

    FsilsFactory factory(/*dof_per_node=*/dof);
    const auto pattern = make_dense_pattern(n_global);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(n_global);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();

    const int edof = 2 * dof;
    std::vector<Real> Ke(edof * edof, 0.0);
    const auto setKe = [&](int r, int c, Real v) {
        Ke[static_cast<std::size_t>(r * edof + c)] = v;
    };

    const Real B[4][4] = {
        {6.0, 1.0, 0.5,  1.0},
        {1.0, 5.0, 0.3, -0.4},
        {0.5, 0.3, 4.5,  0.6},
        {1.0,-0.4, 0.6,  1.2},
    };
    const Real C[4][4] = {
        {-1.5, 0.0,  0.0, -0.2},
        { 0.0,-1.0,  0.0,  0.3},
        { 0.0, 0.0, -1.2, -0.1},
        {-0.2, 0.3, -0.1,  0.2},
    };

    for (int r = 0; r < dof; ++r) {
        for (int c = 0; c < dof; ++c) {
            setKe(r, c, B[r][c]);
            setKe(r, c + dof, C[r][c]);
            setKe(r + dof, c, C[c][r]);
            setKe(r + dof, c + dof, B[r][c]);
        }
    }

    const std::array<GlobalIndex, 8> edofs0 = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<GlobalIndex, 8> edofs1 = {4, 5, 6, 7, 8, 9, 10, 11};
    viewA->addMatrixEntries(edofs0, Ke, assembly::AddMode::Add);
    viewA->addMatrixEntries(edofs1, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    RankOneUpdate upd{};
    upd.sigma = 1600.0;
    upd.active_components = {0, 1, 2};
    upd.v = {
        {8,  0.10},
        {9,  0.05},
        {10, -0.08},
    };

    auto x_exact = factory.createVector(n_global);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addRankOneContributionSerial(factory, *b, *x_exact, std::span<const RankOneUpdate>(&upd, 1));

    const std::array<SolverMethod, 2> methods{
        SolverMethod::BlockSchur,
        SolverMethod::GMRES,
    };

    for (const auto method : methods) {
        SCOPED_TRACE(method == SolverMethod::BlockSchur ? "blockschur_4dof" : "gmres_4dof");
        auto x = factory.createVector(n_global);

        SolverOptions opts;
        if (method == SolverMethod::BlockSchur) {
            opts.method = SolverMethod::BlockSchur;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 30;
            opts.krylov_dim = 40;
            opts.fsils_blockschur_gm_max_iter = 160;
            opts.fsils_blockschur_cg_max_iter = 160;
            opts.fsils_blockschur_gm_rel_tol = 1e-10;
            opts.fsils_blockschur_cg_rel_tol = 1e-10;
            BlockLayout layout;
            layout.blocks.push_back({"u", 0, 3, BlockRole::PrimaryField});
            layout.blocks.push_back({"p", 3, 1, BlockRole::ConstraintField});
            layout.primary_block = 0;
            layout.constraint_block = 1;
            opts.block_layout = layout;
        } else {
            opts.method = SolverMethod::GMRES;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 400;
            opts.krylov_dim = 120;
            opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::RetryOnly;
        }

        auto solver = factory.createLinearSolver(opts);
        ASSERT_TRUE(solver->supportsNativeRankOneUpdates());
        solver->setRankOneUpdates(std::span<const RankOneUpdate>(&upd, 1));

        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);
        EXPECT_EQ(rep.message.find("fallback"), std::string::npos);

        const Real rel = fullOperatorRelativeResidualSerial(factory, *A, *x, *b,
                                                            std::span<const RankOneUpdate>(&upd, 1));
        EXPECT_LE(rel, 1e-8);
    }
}

TEST(FsilsBackend, ReducedFieldUpdateSolversConverge)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    ReducedFieldUpdate upd{};
    upd.sigma = 800.0;
    upd.active_components = {0, 1};
    upd.left = {
        {0, 0.10},
        {1, -0.07},
    };
    upd.right = {
        {0, 0.05},
        {1, 0.12},
    };

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(&upd, 1));

    const std::array<SolverMethod, 2> methods{
        SolverMethod::BlockSchur,
        SolverMethod::GMRES,
    };

    for (const auto method : methods) {
        SCOPED_TRACE(method == SolverMethod::BlockSchur ? "blockschur_reduced" : "gmres_reduced");
        auto x = factory.createVector(3);

        SolverOptions opts;
        if (method == SolverMethod::BlockSchur) {
            opts.method = SolverMethod::BlockSchur;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 20;
            opts.krylov_dim = 40;
            opts.fsils_blockschur_gm_max_iter = 120;
            opts.fsils_blockschur_cg_max_iter = 120;
            opts.fsils_blockschur_gm_rel_tol = 1e-10;
            opts.fsils_blockschur_cg_rel_tol = 1e-10;
            BlockLayout layout;
            layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
            layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
            layout.primary_block = 0;
            layout.constraint_block = 1;
            opts.block_layout = layout;
        } else {
            opts.method = SolverMethod::GMRES;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 200;
            opts.krylov_dim = 80;
            opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::RetryOnly;
        }

        auto solver = factory.createLinearSolver(opts);
        ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
        solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(&upd, 1));

        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);

        const Real rel = fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(&upd, 1));
        EXPECT_LE(rel, 1e-8);
    }
}

TEST(FsilsBackend, ReducedFieldUpdateEmptyActiveComponentsMeansAllComponents)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    ReducedFieldUpdate upd_all{};
    upd_all.sigma = 650.0;
    upd_all.active_components = {0, 1, 2};
    upd_all.left = {
        {0, 0.10},
        {1, -0.07},
        {2, 0.09},
    };
    upd_all.right = {
        {0, 0.05},
        {1, 0.12},
        {2, -0.08},
    };

    ReducedFieldUpdate upd_empty = upd_all;
    upd_empty.active_components.clear();

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(&upd_all, 1));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-12;
    opts.max_iter = 20;
    opts.krylov_dim = 40;
    opts.fsils_blockschur_gm_max_iter = 120;
    opts.fsils_blockschur_cg_max_iter = 120;
    opts.fsils_blockschur_gm_rel_tol = 1e-10;
    opts.fsils_blockschur_cg_rel_tol = 1e-10;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solve_with_update = [&](const ReducedFieldUpdate& upd)
        -> std::pair<std::shared_ptr<GenericVector>, Real> {
        auto solver = factory.createLinearSolver(opts);
        EXPECT_TRUE(solver->supportsNativeReducedFieldUpdates());
        solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(&upd, 1));
        auto x = factory.createVector(3);
        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);
        const Real rel = fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(&upd_all, 1));
        return std::pair<std::shared_ptr<GenericVector>, Real>(std::move(x), rel);
    };

    const auto [x_all, rel_all] = solve_with_update(upd_all);
    const auto [x_empty, rel_empty] = solve_with_update(upd_empty);

    EXPECT_LE(rel_all, 1e-8);
    EXPECT_LE(rel_empty, 1e-8);

    const auto xs_all = x_all->localSpan();
    const auto xs_empty = x_empty->localSpan();
    ASSERT_EQ(xs_all.size(), xs_empty.size());
    for (std::size_t i = 0; i < xs_all.size(); ++i) {
        EXPECT_NEAR(xs_empty[i], xs_all[i], 1e-10);
    }
}

TEST(FsilsBackend, ReducedFieldUpdateFaceCacheAddBcMulMatchesSparse)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    ReducedFieldUpdate upd{};
    upd.sigma = 800.0;
    upd.active_components = {0, 1};
    upd.left = {
        {0, 0.10},
        {1, -0.07},
    };
    upd.right = {
        {0, 0.05},
        {1, 0.12},
    };

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(&upd, 1));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-12;
    opts.max_iter = 20;
    opts.krylov_dim = 40;
    opts.fsils_blockschur_gm_max_iter = 120;
    opts.fsils_blockschur_cg_max_iter = 120;
    opts.fsils_blockschur_gm_rel_tol = 1e-10;
    opts.fsils_blockschur_cg_rel_tol = 1e-10;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    struct SolveCase {
        std::shared_ptr<GenericVector> x;
        Real rel{0.0};
        SolverReport rep{};
    };

    auto solve_with_face_cache = [&](bool disable_face_cache) {
        std::unique_ptr<ScopedEnvVar> face_cache_guard;
        if (disable_face_cache) {
            face_cache_guard = std::make_unique<ScopedEnvVar>(
                "SVMP_DISABLE_REDUCED_FACE_CACHE_ADD_BC_MUL", "1");
        }

        auto solver = factory.createLinearSolver(opts);
        EXPECT_TRUE(solver->supportsNativeReducedFieldUpdates());
        solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(&upd, 1));
        auto x = factory.createVector(3);
        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);
        const Real rel = fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(&upd, 1));
        return SolveCase{std::move(x), rel, rep};
    };

    const auto cached = solve_with_face_cache(/*disable_face_cache=*/false);
    const auto sparse = solve_with_face_cache(/*disable_face_cache=*/true);

    EXPECT_LE(cached.rel, 1e-8);
    EXPECT_LE(sparse.rel, 1e-8);
    EXPECT_EQ(cached.rep.iterations, sparse.rep.iterations);
    EXPECT_EQ(cached.rep.blockschur_outer_iterations, sparse.rep.blockschur_outer_iterations);
    EXPECT_EQ(cached.rep.blockschur_schur_solve_calls, sparse.rep.blockschur_schur_solve_calls);
    EXPECT_EQ(cached.rep.blockschur_schur_iterations, sparse.rep.blockschur_schur_iterations);

    const auto xs_cached = cached.x->localSpan();
    const auto xs_sparse = sparse.x->localSpan();
    ASSERT_EQ(xs_cached.size(), xs_sparse.size());
    for (std::size_t i = 0; i < xs_cached.size(); ++i) {
        EXPECT_NEAR(xs_cached[i], xs_sparse[i], 1e-10);
    }
}

TEST(FsilsBackend, ReducedFieldUpdateDistributedShapeConverges)
{
    constexpr int dof = 3;
    constexpr GlobalIndex n_nodes = 3;
    constexpr GlobalIndex n_global = n_nodes * dof;

    FsilsFactory factory(dof);
    const auto pattern = make_dense_pattern(n_global);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(n_global);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();

    const int edof = 2 * dof;
    std::vector<Real> Ke(edof * edof, 0.0);
    const auto setKe = [&](int r, int c, Real v) {
        Ke[static_cast<std::size_t>(r * edof + c)] = v;
    };

    const Real B[3][3] = {
        {4.0, 1.0, 1.0},
        {1.0, 3.0, 0.0},
        {1.0, 0.0, 1.0},
    };
    const Real C[3][3] = {
        {-1.0, 0.0, 0.0},
        { 0.0,-1.0, 0.0},
        { 0.0, 0.0, 0.0},
    };

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            setKe(r, c, B[r][c]);
            setKe(r, c + 3, C[r][c]);
            setKe(r + 3, c, C[c][r]);
            setKe(r + 3, c + 3, B[r][c]);
        }
    }

    {
        std::vector<GlobalIndex> idx(edof);
        for (int i = 0; i < edof; ++i) idx[static_cast<std::size_t>(i)] = i;
        viewA->addMatrixEntries(std::span<const GlobalIndex>(idx.data(), idx.size()),
                                std::span<const Real>(Ke.data(), Ke.size()),
                                assembly::AddMode::Add);
    }
    {
        std::vector<GlobalIndex> idx(edof);
        for (int i = 0; i < edof; ++i) idx[static_cast<std::size_t>(i)] = 3 + i;
        viewA->addMatrixEntries(std::span<const GlobalIndex>(idx.data(), idx.size()),
                                std::span<const Real>(Ke.data(), Ke.size()),
                                assembly::AddMode::Add);
    }
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    ReducedFieldUpdate upd{};
    upd.sigma = 1500.0;
    upd.active_components = {0, 1};
    upd.left = {
        {0, 0.03},
        {1, -0.02},
        {6, 0.10},
        {7, -0.07},
    };
    upd.right = {
        {0, 0.05},
        {1, 0.12},
        {6, -0.02},
        {7, 0.08},
    };

    auto x_exact = factory.createVector(n_global);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(&upd, 1));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-12;
    opts.max_iter = 20;
    opts.krylov_dim = 40;
    opts.fsils_blockschur_gm_max_iter = 120;
    opts.fsils_blockschur_cg_max_iter = 120;
    opts.fsils_blockschur_gm_rel_tol = 1e-10;
    opts.fsils_blockschur_cg_rel_tol = 1e-10;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
    solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(&upd, 1));
    auto x = factory.createVector(n_global);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);
    const Real rel = fullOperatorRelativeResidualSerial(
        factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(&upd, 1));
    EXPECT_LE(rel, 1e-8);
}

TEST(FsilsBackend, ReducedFieldUpdateDistributedShapeRhsMatchesReference)
{
    constexpr int dof = 3;
    constexpr GlobalIndex n_nodes = 3;
    constexpr GlobalIndex n_global = n_nodes * dof;

    FsilsFactory factory(dof);
    const auto pattern = make_dense_pattern(n_global);
    auto A = factory.createMatrix(pattern);
    auto b_matrix = factory.createVector(n_global);
    auto b_full = factory.createVector(n_global);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();

    const int edof = 2 * dof;
    std::vector<Real> Ke(edof * edof, 0.0);
    const auto setKe = [&](int r, int c, Real v) {
        Ke[static_cast<std::size_t>(r * edof + c)] = v;
    };

    const Real B[3][3] = {
        {4.0, 1.0, 1.0},
        {1.0, 3.0, 0.0},
        {1.0, 0.0, 1.0},
    };
    const Real C[3][3] = {
        {-1.0, 0.0, 0.0},
        { 0.0,-1.0, 0.0},
        { 0.0, 0.0, 0.0},
    };

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            setKe(r, c, B[r][c]);
            setKe(r, c + 3, C[r][c]);
            setKe(r + 3, c, C[c][r]);
            setKe(r + 3, c + 3, B[r][c]);
        }
    }

    {
        std::vector<GlobalIndex> idx(edof);
        for (int i = 0; i < edof; ++i) idx[static_cast<std::size_t>(i)] = i;
        viewA->addMatrixEntries(std::span<const GlobalIndex>(idx.data(), idx.size()),
                                std::span<const Real>(Ke.data(), Ke.size()),
                                assembly::AddMode::Add);
    }
    {
        std::vector<GlobalIndex> idx(edof);
        for (int i = 0; i < edof; ++i) idx[static_cast<std::size_t>(i)] = 3 + i;
        viewA->addMatrixEntries(std::span<const GlobalIndex>(idx.data(), idx.size()),
                                std::span<const Real>(Ke.data(), Ke.size()),
                                assembly::AddMode::Add);
    }
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    ReducedFieldUpdate upd{};
    upd.sigma = 1500.0;
    upd.active_components = {0, 1};
    upd.left = {
        {0, 0.03},
        {1, -0.02},
        {6, 0.10},
        {7, -0.07},
    };
    upd.right = {
        {0, 0.05},
        {1, 0.12},
        {6, -0.02},
        {7, 0.08},
    };

    auto x_exact = factory.createVector(n_global);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }

    A->mult(*x_exact, *b_matrix);
    b_full->copyFrom(*b_matrix);
    addReducedFieldContributionSerial(
        factory, *b_full, *x_exact, std::span<const ReducedFieldUpdate>(&upd, 1));

    static constexpr Real expected_matrix[] = {
        5.0, 3.0, 2.0,
        10.0, 6.0, 4.0,
        5.0, 3.0, 2.0,
    };
    static constexpr Real expected_full[] = {
        15.35, -3.9, 2.0,
        10.0, 6.0, 4.0,
        39.5, -21.15, 2.0,
    };

    expectVectorMatches(b_matrix->localSpan(), expected_matrix);
    expectVectorMatches(b_full->localSpan(), expected_full);
}

TEST(FsilsBackend, ReducedFieldUpdateGroupedWoodburySolversConverge)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    std::array<ReducedFieldUpdate, 2> updates{};
    updates[0].sigma = 650.0;
    updates[0].active_components = {0, 1};
    updates[0].left = {
        {0, 0.08},
        {1, -0.05},
    };
    updates[0].right = {
        {0, 0.05},
        {1, 0.11},
    };

    updates[1].sigma = -420.0;
    updates[1].active_components = {0, 1};
    updates[1].left = {
        {0, -0.04},
        {1, 0.09},
    };
    updates[1].right = {
        {0, 0.07},
        {1, -0.03},
    };

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));

    const std::array<SolverMethod, 2> methods{
        SolverMethod::BlockSchur,
        SolverMethod::GMRES,
    };

    for (const auto method : methods) {
        SCOPED_TRACE(method == SolverMethod::BlockSchur ? "blockschur_reduced_grouped"
                                                        : "gmres_reduced_grouped");
        auto x = factory.createVector(3);

        SolverOptions opts;
        if (method == SolverMethod::BlockSchur) {
            opts.method = SolverMethod::BlockSchur;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 20;
            opts.krylov_dim = 40;
            opts.fsils_blockschur_gm_max_iter = 120;
            opts.fsils_blockschur_cg_max_iter = 120;
            opts.fsils_blockschur_gm_rel_tol = 1e-10;
            opts.fsils_blockschur_cg_rel_tol = 1e-10;
            BlockLayout layout;
            layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
            layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
            layout.primary_block = 0;
            layout.constraint_block = 1;
            opts.block_layout = layout;
        } else {
            opts.method = SolverMethod::GMRES;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 200;
            opts.krylov_dim = 80;
            opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::RetryOnly;
        }

        auto solver = factory.createLinearSolver(opts);
        ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
        solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));

        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);

        const Real rel = fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
        EXPECT_LE(rel, 1e-8);
    }
}

TEST(FsilsBackend, GroupedBorderedFieldCouplingSolversConverge)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    // Condensed bordered coupling:
    //   K_eff = K - B * D^{-1} * C
    // The grouped bordered data keeps B, C, and D separate for the Schur-side
    // correction, while the operator itself still sees the exact condensed
    // reduced updates.
    constexpr Real d00 = 2.0;
    constexpr Real d01 = -0.3;
    constexpr Real d10 = 0.4;
    constexpr Real d11 = 1.5;
    const Real det = d00 * d11 - d01 * d10;
    ASSERT_GT(std::abs(det), Real(1e-12));
    const Real dinv00 = d11 / det;
    const Real dinv01 = -d01 / det;
    const Real dinv10 = -d10 / det;
    const Real dinv11 = d00 / det;

    std::array<ReducedFieldUpdate, 2> updates{};
    updates[0].sigma = -1.0;
    updates[0].active_components = {0, 1};
    updates[0].grouped_coupling_id = 0;
    updates[0].left = {
        {0, 0.08},
        {1, -0.05},
    };
    updates[0].right = {
        {0, dinv00 * 0.05 + dinv01 * 0.07},
        {1, dinv00 * 0.11 + dinv01 * -0.03},
    };

    updates[1].sigma = -1.0;
    updates[1].active_components = {0, 1};
    updates[1].grouped_coupling_id = 0;
    updates[1].left = {
        {0, -0.04},
        {1, 0.09},
    };
    updates[1].right = {
        {0, dinv10 * 0.05 + dinv11 * 0.07},
        {1, dinv10 * 0.11 + dinv11 * -0.03},
    };

    GroupedBorderedFieldCoupling grouped{};
    grouped.grouped_coupling_id = 0;
    grouped.aux_matrix = {d00, d01,
                          d10, d11};
    grouped.modes.resize(2);
    grouped.modes[0].active_components = {0, 1};
    grouped.modes[0].left = {
        {0, 0.08},
        {1, -0.05},
    };
    grouped.modes[0].right = {
        {0, 0.05},
        {1, 0.11},
    };
    grouped.modes[1].active_components = {0, 1};
    grouped.modes[1].left = {
        {0, -0.04},
        {1, 0.09},
    };
    grouped.modes[1].right = {
        {0, 0.07},
        {1, -0.03},
    };

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));

    const std::array<SolverMethod, 2> methods{
        SolverMethod::BlockSchur,
        SolverMethod::GMRES,
    };

    for (const auto method : methods) {
        SCOPED_TRACE(method == SolverMethod::BlockSchur ? "blockschur_grouped_bordered"
                                                        : "gmres_grouped_bordered");
        auto x = factory.createVector(3);

        SolverOptions opts;
        if (method == SolverMethod::BlockSchur) {
            opts.method = SolverMethod::BlockSchur;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 20;
            opts.krylov_dim = 40;
            opts.fsils_blockschur_gm_max_iter = 120;
            opts.fsils_blockschur_cg_max_iter = 120;
            opts.fsils_blockschur_gm_rel_tol = 1e-10;
            opts.fsils_blockschur_cg_rel_tol = 1e-10;
            BlockLayout layout;
            layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
            layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
            layout.primary_block = 0;
            layout.constraint_block = 1;
            opts.block_layout = layout;
        } else {
            opts.method = SolverMethod::GMRES;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 200;
            opts.krylov_dim = 80;
            opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::RetryOnly;
        }

        auto solver = factory.createLinearSolver(opts);
        ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
        solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
        solver->setGroupedBorderedFieldCouplings(std::span<const GroupedBorderedFieldCoupling>(&grouped, 1));

        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);

        const Real rel = fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
        EXPECT_LE(rel, 1e-8);
    }
}

TEST(FsilsBackend, GroupedBorderedFieldCouplingAsmMomentumConverges)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    constexpr Real d00 = 2.0;
    constexpr Real d01 = -0.3;
    constexpr Real d10 = 0.4;
    constexpr Real d11 = 1.5;
    const Real det = d00 * d11 - d01 * d10;
    ASSERT_GT(std::abs(det), Real(1e-12));
    const Real dinv00 = d11 / det;
    const Real dinv01 = -d01 / det;
    const Real dinv10 = -d10 / det;
    const Real dinv11 = d00 / det;

    std::array<ReducedFieldUpdate, 2> updates{};
    updates[0].sigma = -1.0;
    updates[0].active_components = {0, 1};
    updates[0].grouped_coupling_id = 0;
    updates[0].left = {{0, 0.08}, {1, -0.05}};
    updates[0].right = {
        {0, dinv00 * 0.05 + dinv01 * 0.07},
        {1, dinv00 * 0.11 + dinv01 * -0.03},
    };
    updates[1].sigma = -1.0;
    updates[1].active_components = {0, 1};
    updates[1].grouped_coupling_id = 0;
    updates[1].left = {{0, -0.04}, {1, 0.09}};
    updates[1].right = {
        {0, dinv10 * 0.05 + dinv11 * 0.07},
        {1, dinv10 * 0.11 + dinv11 * -0.03},
    };

    GroupedBorderedFieldCoupling grouped{};
    grouped.grouped_coupling_id = 0;
    grouped.aux_matrix = {d00, d01, d10, d11};
    grouped.modes.resize(2);
    grouped.modes[0].active_components = {0, 1};
    grouped.modes[0].left = {{0, 0.08}, {1, -0.05}};
    grouped.modes[0].right = {{0, 0.05}, {1, 0.11}};
    grouped.modes[1].active_components = {0, 1};
    grouped.modes[1].left = {{0, -0.04}, {1, 0.09}};
    grouped.modes[1].right = {{0, 0.07}, {1, -0.03}};

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-12;
    opts.max_iter = 20;
    opts.krylov_dim = 40;
    opts.fsils_blockschur_gm_max_iter = 120;
    opts.fsils_blockschur_cg_max_iter = 120;
    opts.fsils_blockschur_gm_rel_tol = 1e-10;
    opts.fsils_blockschur_cg_rel_tol = 1e-10;
    opts.fsils_blockschur_schur_preconditioner =
        FsilsBlockSchurSchurPreconditioner::AlgebraicSchur;
    opts.fsils_blockschur_primary_approximation =
        FsilsBlockSchurPrimaryApproximation::ASM;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
    solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
    solver->setGroupedBorderedFieldCouplings(std::span<const GroupedBorderedFieldCoupling>(&grouped, 1));

    auto x = factory.createVector(3);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const Real rel = fullOperatorRelativeResidualSerial(
        factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
    EXPECT_LE(rel, 1e-8);
}

TEST(FsilsBackend, GroupedBorderedFieldCouplingReusesSchurSetupAcrossRepeatedSolves)
{
    FsilsFactory factory(/*dof_per_node=*/3);
    const auto pattern = make_dense_pattern(3);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(3);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[3] = {0, 1, 2};
    const Real Ke[9] = {4.0, 1.0, 1.0,
                        1.0, 3.0, 0.0,
                        1.0, 0.0, 1.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    constexpr Real d00 = 2.0;
    constexpr Real d01 = -0.3;
    constexpr Real d10 = 0.4;
    constexpr Real d11 = 1.5;
    const Real det = d00 * d11 - d01 * d10;
    ASSERT_GT(std::abs(det), Real(1e-12));
    const Real dinv00 = d11 / det;
    const Real dinv01 = -d01 / det;
    const Real dinv10 = -d10 / det;
    const Real dinv11 = d00 / det;

    std::array<ReducedFieldUpdate, 2> updates{};
    updates[0].sigma = -1.0;
    updates[0].active_components = {0, 1};
    updates[0].grouped_coupling_id = 0;
    updates[0].left = {{0, 0.08}, {1, -0.05}};
    updates[0].right = {
        {0, dinv00 * 0.05 + dinv01 * 0.07},
        {1, dinv00 * 0.11 + dinv01 * -0.03},
    };
    updates[1].sigma = -1.0;
    updates[1].active_components = {0, 1};
    updates[1].grouped_coupling_id = 0;
    updates[1].left = {{0, -0.04}, {1, 0.09}};
    updates[1].right = {
        {0, dinv10 * 0.05 + dinv11 * 0.07},
        {1, dinv10 * 0.11 + dinv11 * -0.03},
    };

    GroupedBorderedFieldCoupling grouped{};
    grouped.grouped_coupling_id = 0;
    grouped.aux_matrix = {d00, d01, d10, d11};
    grouped.modes.resize(2);
    grouped.modes[0].active_components = {0, 1};
    grouped.modes[0].left = {{0, 0.08}, {1, -0.05}};
    grouped.modes[0].right = {{0, 0.05}, {1, 0.11}};
    grouped.modes[1].active_components = {0, 1};
    grouped.modes[1].left = {{0, -0.04}, {1, 0.09}};
    grouped.modes[1].right = {{0, 0.07}, {1, -0.03}};

    auto x_exact = factory.createVector(3);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));

    SolverOptions opts;
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-8;
    opts.abs_tol = 1e-12;
    opts.max_iter = 20;
    opts.krylov_dim = 40;
    opts.fsils_blockschur_gm_max_iter = 120;
    opts.fsils_blockschur_cg_max_iter = 120;
    opts.fsils_blockschur_gm_rel_tol = 1e-10;
    opts.fsils_blockschur_cg_rel_tol = 1e-10;
    BlockLayout layout;
    layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
    layout.blocks.push_back({"p", 2, 1, BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = layout;

    auto solver = factory.createLinearSolver(opts);
    ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
    solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
    solver->setGroupedBorderedFieldCouplings(std::span<const GroupedBorderedFieldCoupling>(&grouped, 1));

    auto x_first = factory.createVector(3);
    auto x_second = factory.createVector(3);
    const auto rep_first = solver->solve(*A, *x_first, *b);
    const auto rep_second = solver->solve(*A, *x_second, *b);

    EXPECT_TRUE(rep_first.converged);
    EXPECT_TRUE(rep_second.converged);
    EXPECT_GT(rep_first.blockschur_schur_solve_calls, 0);
    EXPECT_GT(rep_second.blockschur_schur_solve_calls, 0);
    EXPECT_LE(rep_second.blockschur_schur_setup_time_seconds,
              rep_first.blockschur_schur_setup_time_seconds + 1e-12);
    EXPECT_DOUBLE_EQ(rep_second.blockschur_schur_setup_time_seconds, 0.0);

    const Real rel_first = fullOperatorRelativeResidualSerial(
        factory, *A, *x_first, *b, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
    const Real rel_second = fullOperatorRelativeResidualSerial(
        factory, *A, *x_second, *b, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
    EXPECT_LE(rel_first, 1e-8);
    EXPECT_LE(rel_second, 1e-8);
}

TEST(FsilsBackend, GroupedBorderedCrossBlockCouplingConverges)
{
    FsilsFactory factory(/*dof_per_node=*/4);
    const auto pattern = make_dense_pattern(4);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(4);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[4] = {0, 1, 2, 3};
    const Real Ke[16] = {
        4.0, 0.6, 0.4, 0.2,
        0.6, 3.7, 0.3, 0.5,
        0.4, 0.3, 1.6, 0.2,
        0.2, 0.5, 0.2, 1.4,
    };
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    constexpr Real d00 = 1.8;
    constexpr Real d01 = -0.25;
    constexpr Real d10 = 0.35;
    constexpr Real d11 = 1.4;
    const Real det = d00 * d11 - d01 * d10;
    ASSERT_GT(std::abs(det), Real(1e-12));
    const Real dinv00 = d11 / det;
    const Real dinv01 = -d01 / det;
    const Real dinv10 = -d10 / det;
    const Real dinv11 = d00 / det;

    const std::array<std::array<Real, 4>, 2> c_rows{{
        {{0.03, -0.02, 0.11, 0.04}},
        {{-0.01, 0.05, 0.02, -0.09}},
    }};
    const std::array<std::array<Real, 4>, 2> b_cols{{
        {{0.07, 0.00, 0.05, 0.00}},
        {{0.00, -0.06, 0.00, 0.08}},
    }};

    std::array<ReducedFieldUpdate, 2> updates{};
    for (int i = 0; i < 2; ++i) {
        updates[static_cast<std::size_t>(i)].sigma = -1.0;
        updates[static_cast<std::size_t>(i)].grouped_coupling_id = 0;
        for (int dof_idx = 0; dof_idx < 4; ++dof_idx) {
            const Real left_val = b_cols[static_cast<std::size_t>(i)][static_cast<std::size_t>(dof_idx)];
            if (std::abs(left_val) > Real(1e-30)) {
                updates[static_cast<std::size_t>(i)].left.emplace_back(dof_idx, left_val);
            }
        }
    }
    for (int dof_idx = 0; dof_idx < 4; ++dof_idx) {
        const Real row0 = dinv00 * c_rows[0][static_cast<std::size_t>(dof_idx)] +
                          dinv01 * c_rows[1][static_cast<std::size_t>(dof_idx)];
        const Real row1 = dinv10 * c_rows[0][static_cast<std::size_t>(dof_idx)] +
                          dinv11 * c_rows[1][static_cast<std::size_t>(dof_idx)];
        if (std::abs(row0) > Real(1e-30)) {
            updates[0].right.emplace_back(dof_idx, row0);
        }
        if (std::abs(row1) > Real(1e-30)) {
            updates[1].right.emplace_back(dof_idx, row1);
        }
    }

    GroupedBorderedFieldCoupling grouped{};
    grouped.grouped_coupling_id = 0;
    grouped.aux_matrix = {d00, d01,
                          d10, d11};
    grouped.modes.resize(2);
    for (int i = 0; i < 2; ++i) {
        for (int dof_idx = 0; dof_idx < 4; ++dof_idx) {
            const Real left_val = b_cols[static_cast<std::size_t>(i)][static_cast<std::size_t>(dof_idx)];
            const Real right_val = c_rows[static_cast<std::size_t>(i)][static_cast<std::size_t>(dof_idx)];
            if (std::abs(left_val) > Real(1e-30)) {
                grouped.modes[static_cast<std::size_t>(i)].left.emplace_back(dof_idx, left_val);
            }
            if (std::abs(right_val) > Real(1e-30)) {
                grouped.modes[static_cast<std::size_t>(i)].right.emplace_back(dof_idx, right_val);
            }
        }
    }

    auto x_exact = factory.createVector(4);
    {
        auto xs = x_exact->localSpan();
        std::fill(xs.begin(), xs.end(), Real(1.0));
    }
    A->mult(*x_exact, *b);
    addReducedFieldContributionSerial(
        factory, *b, *x_exact, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));

    const std::array<SolverMethod, 2> methods{
        SolverMethod::BlockSchur,
        SolverMethod::GMRES,
    };

    for (const auto method : methods) {
        SCOPED_TRACE(method == SolverMethod::BlockSchur ? "blockschur_grouped_crossblock"
                                                        : "gmres_grouped_crossblock");
        SolverOptions opts;
        if (method == SolverMethod::BlockSchur) {
            opts.method = SolverMethod::BlockSchur;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 20;
            opts.krylov_dim = 40;
            opts.fsils_blockschur_gm_max_iter = 120;
            opts.fsils_blockschur_cg_max_iter = 120;
            opts.fsils_blockschur_gm_rel_tol = 1e-10;
            opts.fsils_blockschur_cg_rel_tol = 1e-10;
            BlockLayout layout;
            layout.blocks.push_back({"u", 0, 2, BlockRole::PrimaryField});
            layout.blocks.push_back({"p", 2, 2, BlockRole::ConstraintField});
            layout.primary_block = 0;
            layout.constraint_block = 1;
            opts.block_layout = layout;
        } else {
            opts.method = SolverMethod::GMRES;
            opts.preconditioner = PreconditionerType::Diagonal;
            opts.rel_tol = 1e-8;
            opts.abs_tol = 1e-12;
            opts.max_iter = 200;
            opts.krylov_dim = 80;
            opts.fsils_residual_check_policy = FsilsResidualCheckPolicy::RetryOnly;
        }

        auto solver = factory.createLinearSolver(opts);
        ASSERT_TRUE(solver->supportsNativeReducedFieldUpdates());
        solver->setReducedFieldUpdates(std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
        solver->setGroupedBorderedFieldCouplings(std::span<const GroupedBorderedFieldCoupling>(&grouped, 1));

        auto x = factory.createVector(4);
        const auto rep = solver->solve(*A, *x, *b);
        EXPECT_TRUE(rep.converged);

        const Real rel = fullOperatorRelativeResidualSerial(
            factory, *A, *x, *b, std::span<const ReducedFieldUpdate>(updates.data(), updates.size()));
        EXPECT_LE(rel, 1e-8);
    }
}

TEST(FsilsBackend, SolveRestartedGmresHardMatrix)
{
    ScopedEnvVar gmres_sd("SVMP_FSILS_GMRES_SD", "4");

    constexpr GlobalIndex n = 16;
    FsilsFactory factory;
    const auto pattern = make_dense_pattern(n);
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(n);
    auto x = factory.createVector(n);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    std::array<GlobalIndex, n> dofs{};
    for (GlobalIndex i = 0; i < n; ++i) {
        dofs[static_cast<std::size_t>(i)] = i;
    }

    std::array<Real, n * n> Ke{};
    for (GlobalIndex i = 0; i < n; ++i) {
        Ke[static_cast<std::size_t>(i * n + i)] = 1.0;
        if (i > 0) {
            Ke[static_cast<std::size_t>(i * n + (i - 1))] = -1.0;
        }
        for (GlobalIndex j = i + 1; j <= std::min<GlobalIndex>(n - 1, i + 3); ++j) {
            Ke[static_cast<std::size_t>(i * n + j)] = 1.0;
        }
    }
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    std::array<Real, n> be{};
    for (GlobalIndex i = 0; i < n; ++i) {
        Real sum = 0.0;
        for (GlobalIndex j = 0; j < n; ++j) {
            sum += Ke[static_cast<std::size_t>(i * n + j)];
        }
        be[static_cast<std::size_t>(i)] = sum;
    }
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::GMRES;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-6;
    opts.abs_tol = 1e-10;
    opts.max_iter = 80;
    opts.krylov_dim = 4;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_FALSE(rep.converged);
    EXPECT_EQ(rep.message.find("fallback"), std::string::npos);
    EXPECT_EQ(rep.iterations, opts.max_iter);

    auto Ax = factory.createVector(n);
    A->mult(*x, *Ax);
    const auto ax = Ax->localSpan();
    const auto bb = b->localSpan();
    Real r2 = 0.0;
    Real b2 = 0.0;
    for (std::size_t i = 0; i < bb.size(); ++i) {
        const Real ri = bb[i] - ax[i];
        r2 += ri * ri;
        b2 += bb[i] * bb[i];
    }
    const Real rel = std::sqrt(r2) / std::max<Real>(std::sqrt(b2), 1e-30);
    EXPECT_GT(rel, opts.rel_tol);
}

TEST(FsilsBackend, MatrixMultAddMatchesDenseReferenceAndRejectsLayoutMismatch)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(4);
    auto A = factory.createMatrix(pattern);
    auto x = factory.createVector(4);
    auto y = factory.createVector(4);

    const std::array<Real, 16> local = {
        4.0,  1.0, -2.0,  0.5,
        1.5,  3.0,  0.0, -1.0,
       -2.0,  0.0,  5.0,  2.0,
        0.5, -1.5,  2.5,  6.0,
    };

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    viewA->addMatrixEntries(dofs, local, assembly::AddMode::Insert);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    const std::array<Real, 4> x_init = {1.0, -2.0, 0.5, 3.0};
    const std::array<Real, 4> y_init = {4.0, -1.0, 2.5, 0.75};
    {
        auto xs = x->localSpan();
        auto ys = y->localSpan();
        ASSERT_EQ(xs.size(), x_init.size());
        ASSERT_EQ(ys.size(), y_init.size());
        std::copy(x_init.begin(), x_init.end(), xs.begin());
        std::copy(y_init.begin(), y_init.end(), ys.begin());
    }

    std::array<Real, 4> expected = y_init;
    for (std::size_t row = 0; row < expected.size(); ++row) {
        for (std::size_t col = 0; col < x_init.size(); ++col) {
            expected[row] += local[row * x_init.size() + col] * x_init[col];
        }
    }

    A->multAdd(*x, *y);

    const auto xs_after = x->localSpan();
    const auto ys_after = y->localSpan();
    ASSERT_EQ(xs_after.size(), x_init.size());
    ASSERT_EQ(ys_after.size(), expected.size());
    for (std::size_t i = 0; i < x_init.size(); ++i) {
        EXPECT_DOUBLE_EQ(xs_after[i], x_init[i]) << "x mutated at " << i;
        EXPECT_NEAR(ys_after[i], expected[i], 1e-14) << "y mismatch at " << i;
    }

    FsilsVector standalone(/*global_size=*/4);
    EXPECT_THROW(A->multAdd(standalone, *y), InvalidArgumentException);
}

TEST(FsilsBackend, CachedMatrixEntriesIrregularModesMatchDirectAssembly)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(4);

    auto direct = factory.createMatrix(pattern);
    auto cached = factory.createMatrix(pattern);
    auto* direct_fsils = dynamic_cast<FsilsMatrix*>(direct.get());
    auto* cached_fsils = dynamic_cast<FsilsMatrix*>(cached.get());
    ASSERT_NE(direct_fsils, nullptr);
    ASSERT_NE(cached_fsils, nullptr);

    const std::array<GlobalIndex, 3> row_dofs = {0, 2, 3};
    const std::array<GlobalIndex, 3> col_dofs = {1, 2, 3};
    const std::array<Real, 9> local_add = {
        1.0,  2.0,  3.0,
       -4.0,  5.0,  6.0,
        7.0, -8.0,  9.0,
    };
    const std::array<Real, 9> local_max = {
        0.5, 4.0,  2.5,
       -5.0, 7.5,  1.0,
        3.5, -6.0, 12.0,
    };
    const std::array<Real, 9> local_min = {
        2.0,  3.0, -1.0,
       -6.0, 6.5,  2.0,
        8.0, -9.0, 10.0,
    };

    auto direct_view = direct->createAssemblyView();
    direct_view->beginAssemblyPhase();
    direct_view->addMatrixEntries(row_dofs, col_dofs, local_add, assembly::AddMode::Add);
    direct_view->addMatrixEntries(row_dofs, col_dofs, local_max, assembly::AddMode::Max);
    direct_view->addMatrixEntries(row_dofs, col_dofs, local_min, assembly::AddMode::Min);
    direct_view->finalizeAssembly();
    direct->finalizeAssembly();

    cached_fsils->addMatrixEntriesCached(row_dofs, col_dofs, local_add, assembly::AddMode::Add);
    cached_fsils->addMatrixEntriesCached(row_dofs, col_dofs, local_max, assembly::AddMode::Max);
    cached_fsils->addMatrixEntriesCached(row_dofs, col_dofs, local_min, assembly::AddMode::Min);
    cached->finalizeAssembly();

    for (GlobalIndex row = 0; row < 4; ++row) {
        for (GlobalIndex col = 0; col < 4; ++col) {
            EXPECT_DOUBLE_EQ(cached_fsils->getEntry(row, col),
                             direct_fsils->getEntry(row, col))
                << "row=" << row << " col=" << col;
        }
    }
}

TEST(FsilsBackend, AddBlockModesMatchDirectAssembly)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(4);

    auto direct = factory.createMatrix(pattern);
    auto blocked = factory.createMatrix(pattern);
    auto* direct_fsils = dynamic_cast<FsilsMatrix*>(direct.get());
    auto* blocked_fsils = dynamic_cast<FsilsMatrix*>(blocked.get());
    ASSERT_NE(direct_fsils, nullptr);
    ASSERT_NE(blocked_fsils, nullptr);
    ASSERT_NE(blocked_fsils->shared(), nullptr);

    const std::array<GlobalIndex, 2> row_dofs = {0, 1};
    const std::array<GlobalIndex, 2> col_dofs = {2, 3};
    const std::array<Real, 4> block_add = {
        1.0, 2.0,
        3.0, 4.0,
    };
    const std::array<Real, 4> block_max = {
        0.5, 5.0,
        2.5, 3.5,
    };
    const std::array<Real, 4> block_min = {
        2.0, 4.0,
       -1.0, 6.0,
    };

    auto direct_view = direct->createAssemblyView();
    direct_view->beginAssemblyPhase();
    direct_view->addMatrixEntries(row_dofs, col_dofs, block_add, assembly::AddMode::Add);
    direct_view->addMatrixEntries(row_dofs, col_dofs, block_max, assembly::AddMode::Max);
    direct_view->addMatrixEntries(row_dofs, col_dofs, block_min, assembly::AddMode::Min);
    direct_view->finalizeAssembly();
    direct->finalizeAssembly();

    const auto* shared = blocked_fsils->shared().get();
    ASSERT_NE(shared, nullptr);
    const int row_internal = shared->globalNodeToInternal(/*global_node=*/0);
    const int col_internal = shared->globalNodeToInternal(/*global_node=*/1);
    ASSERT_GE(row_internal, 0);
    ASSERT_GE(col_internal, 0);

    blocked_fsils->addBlock(row_internal, col_internal, block_add.data(), /*dof=*/2, assembly::AddMode::Add);
    blocked_fsils->addBlock(row_internal, col_internal, block_max.data(), /*dof=*/2, assembly::AddMode::Max);
    blocked_fsils->addBlock(row_internal, col_internal, block_min.data(), /*dof=*/2, assembly::AddMode::Min);
    blocked->finalizeAssembly();

    for (GlobalIndex row = 0; row < 4; ++row) {
        for (GlobalIndex col = 0; col < 4; ++col) {
            EXPECT_DOUBLE_EQ(blocked_fsils->getEntry(row, col),
                             direct_fsils->getEntry(row, col))
                << "row=" << row << " col=" << col;
        }
    }

    EXPECT_DOUBLE_EQ(blocked_fsils->getEntry(-1, 0), 0.0);
    EXPECT_DOUBLE_EQ(blocked_fsils->getEntry(0, 8), 0.0);
}

TEST(FsilsBackend, VectorMutationAndCopyBehaveAsExpectedForStandaloneAndSharedLayouts)
{
    FsilsVector standalone(/*global_size=*/5);
    standalone.set(1.25);
    standalone.add(-0.25);
    standalone.scale(2.0);
    {
        const auto vals = standalone.localSpan();
        ASSERT_EQ(vals.size(), 5u);
        for (Real value : vals) {
            EXPECT_DOUBLE_EQ(value, 2.0);
        }
    }
    standalone.zero();
    {
        const auto vals = standalone.localSpan();
        for (Real value : vals) {
            EXPECT_DOUBLE_EQ(value, 0.0);
        }
    }

    FsilsVector standalone_src(/*global_size=*/5);
    {
        auto vals = standalone_src.localSpan();
        for (std::size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<Real>(i + 1) * 0.5;
        }
    }
    standalone.copyFrom(standalone_src);
    {
        const auto vals = standalone.localSpan();
        ASSERT_EQ(vals.size(), 5u);
        for (std::size_t i = 0; i < vals.size(); ++i) {
            EXPECT_DOUBLE_EQ(vals[i], static_cast<Real>(i + 1) * 0.5);
        }
    }

    FsilsFactory factory(/*dof_per_node=*/2);
    auto matrix = factory.createMatrix(make_dense_pattern(4));
    auto shared_dst = factory.createVector(4);
    auto shared_src = factory.createVector(4);
    auto* shared_dst_fsils = dynamic_cast<FsilsVector*>(shared_dst.get());
    ASSERT_NE(shared_dst_fsils, nullptr);
    ASSERT_TRUE(shared_dst_fsils->usesOwnedRowLayout());

    shared_dst->set(3.0);
    shared_dst->add(-0.5);
    shared_dst->scale(-2.0);
    {
        const auto vals = shared_dst->localSpan();
        ASSERT_EQ(vals.size(), 4u);
        for (Real value : vals) {
            EXPECT_DOUBLE_EQ(value, -5.0);
        }
    }

    {
        auto vals = shared_src->localSpan();
        for (std::size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<Real>(10 + i);
        }
    }
    shared_dst->copyFrom(*shared_src);
    {
        const auto vals = shared_dst->localSpan();
        ASSERT_EQ(vals.size(), 4u);
        for (std::size_t i = 0; i < vals.size(); ++i) {
            EXPECT_DOUBLE_EQ(vals[i], static_cast<Real>(10 + i));
        }
    }

    const auto owned_dofs = shared_dst_fsils->ownedFeDofs();
    EXPECT_EQ(owned_dofs, (std::vector<GlobalIndex>{0, 1, 2, 3}));
    EXPECT_EQ(
        shared_dst_fsils->ownedGlobalRows(),
        (std::vector<GlobalIndex>{0, 1, 2, 3}));
}

TEST(FsilsBackend, MatrixGetEntryRespectsPermutationAndSparseStructure)
{
    sparsity::SparsityPattern pattern(4, 4);
    pattern.addEntry(0, 0);
    pattern.addEntry(0, 3);
    pattern.addEntry(1, 1);
    pattern.addEntry(2, 0);
    pattern.addEntry(2, 2);
    pattern.addEntry(3, 3);
    pattern.finalize();

    auto permutation = makePermutation({2, 0, 3, 1});
    FsilsFactory factory(/*dof_per_node=*/1, permutation);
    auto matrix = factory.createMatrix(pattern);
    auto* fsils = dynamic_cast<FsilsMatrix*>(matrix.get());
    ASSERT_NE(fsils, nullptr);

    auto view = matrix->createAssemblyView();
    EXPECT_EQ(view->backendName(), "FSILSMatrix");
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::NotStarted);
    EXPECT_TRUE(view->hasMatrix());
    EXPECT_FALSE(view->hasVector());
    EXPECT_TRUE(view->isDistributed());
    EXPECT_EQ(view->matrixLayoutHandle(), fsils->shared().get());
    const auto capabilities = view->insertionCapabilities();
    EXPECT_TRUE(capabilities.resolved_matrix_entries);
    EXPECT_FALSE(capabilities.resolved_vector_entries);
    EXPECT_TRUE(capabilities.contiguous_combined_matrix_insert);
    EXPECT_FALSE(capabilities.exact_rank_one_updates);

    view->beginAssemblyPhase();
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::Building);
    view->addMatrixEntry(0, 0, 1.25, assembly::AddMode::Insert);
    view->addMatrixEntry(0, 3, -2.5, assembly::AddMode::Insert);
    view->addMatrixEntry(1, 1, 3.75, assembly::AddMode::Insert);
    view->addMatrixEntry(2, 0, 4.5, assembly::AddMode::Insert);
    view->addMatrixEntry(2, 2, -5.25, assembly::AddMode::Insert);
    view->addMatrixEntry(3, 3, 6.0, assembly::AddMode::Insert);
    view->endAssemblyPhase();
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::Flushing);
    view->finalizeAssembly();
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::Finalized);
    matrix->finalizeAssembly();

    EXPECT_DOUBLE_EQ(fsils->getEntry(0, 0), 1.25);
    EXPECT_DOUBLE_EQ(fsils->getEntry(0, 3), -2.5);
    EXPECT_DOUBLE_EQ(fsils->getEntry(1, 1), 3.75);
    EXPECT_DOUBLE_EQ(fsils->getEntry(2, 0), 4.5);
    EXPECT_DOUBLE_EQ(fsils->getEntry(2, 2), -5.25);
    EXPECT_DOUBLE_EQ(fsils->getEntry(3, 3), 6.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(2, 2), -5.25);

    EXPECT_DOUBLE_EQ(fsils->getEntry(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(fsils->getEntry(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(fsils->getEntry(1, 3), 0.0);
    EXPECT_DOUBLE_EQ(fsils->getEntry(3, 2), 0.0);
    EXPECT_DOUBLE_EQ(fsils->getEntry(-1, 0), 0.0);
    EXPECT_DOUBLE_EQ(fsils->getEntry(0, 7), 0.0);
}

TEST(FsilsBackend, ReinitFromPatternPreservesExistingVectorLayoutAndResetsValues)
{
    sparsity::SparsityPattern diagonal_pattern(4, 4);
    for (GlobalIndex dof = 0; dof < 4; ++dof) {
        diagonal_pattern.addEntry(dof, dof);
    }
    diagonal_pattern.finalize();

    sparsity::SparsityPattern coupled_pattern(4, 4);
    for (GlobalIndex dof = 0; dof < 4; ++dof) {
        coupled_pattern.addEntry(dof, dof);
    }
    coupled_pattern.addEntry(0, 1);
    coupled_pattern.addEntry(1, 0);
    coupled_pattern.finalize();

    FsilsFactory factory;
    auto matrix = factory.createMatrix(diagonal_pattern);
    auto* fsils = dynamic_cast<FsilsMatrix*>(matrix.get());
    ASSERT_NE(fsils, nullptr);
    const auto* const original_layout = fsils->shared().get();

    auto x = factory.createVector(4);
    auto y = factory.createVector(4);
    auto* fsils_x = dynamic_cast<FsilsVector*>(x.get());
    auto* fsils_y = dynamic_cast<FsilsVector*>(y.get());
    ASSERT_NE(fsils_x, nullptr);
    ASSERT_NE(fsils_y, nullptr);
    ASSERT_EQ(fsils_x->shared(), original_layout);
    ASSERT_EQ(fsils_y->shared(), original_layout);
    fsils_x->data() = {1.0, 2.0, 3.0, 4.0};

    {
        auto view = matrix->createAssemblyView();
        ASSERT_NE(view, nullptr);
        view->beginAssemblyPhase();
        for (GlobalIndex dof = 0; dof < 4; ++dof) {
            view->addMatrixEntry(dof, dof, 2.0, assembly::AddMode::Insert);
        }
        view->finalizeAssembly();
    }
    matrix->mult(*x, *y);
    EXPECT_EQ(fsils_y->data(), (std::vector<Real>{2.0, 4.0, 6.0, 8.0}));

    ASSERT_TRUE(matrix->reinitFromPattern(coupled_pattern));
    EXPECT_EQ(fsils->shared().get(), original_layout);
    EXPECT_EQ(fsils_x->shared(), original_layout);
    EXPECT_EQ(fsils_y->shared(), original_layout);
    for (GlobalIndex row = 0; row < 4; ++row) {
        for (GlobalIndex col = 0; col < 4; ++col) {
            EXPECT_DOUBLE_EQ(fsils->getEntry(row, col), 0.0);
        }
    }

    {
        auto view = matrix->createAssemblyView();
        ASSERT_NE(view, nullptr);
        view->beginAssemblyPhase();
        for (GlobalIndex dof = 0; dof < 4; ++dof) {
            view->addMatrixEntry(dof, dof, 1.0, assembly::AddMode::Insert);
        }
        view->addMatrixEntry(0, 1, 3.0, assembly::AddMode::Insert);
        view->addMatrixEntry(1, 0, -2.0, assembly::AddMode::Insert);
        view->finalizeAssembly();
    }
    matrix->mult(*x, *y);
    EXPECT_EQ(fsils_y->data(), (std::vector<Real>{7.0, 0.0, 3.0, 4.0}));

    ASSERT_TRUE(matrix->reinitFromPattern(coupled_pattern));
    EXPECT_EQ(fsils->shared().get(), original_layout);
    matrix->mult(*x, *y);
    EXPECT_EQ(fsils_y->data(), (std::vector<Real>{0.0, 0.0, 0.0, 0.0}));
}

TEST(FsilsBackend, PreparedMatrixDiagnosticsRespectMortonNodePermutationAndIdentityRows)
{
    constexpr GlobalIndex nodes_per_axis = 9;
    constexpr GlobalIndex n_nodes = nodes_per_axis * nodes_per_axis;
    constexpr int dof_per_node = 4;
    constexpr GlobalIndex n_dofs = n_nodes * dof_per_node;

    std::vector<GlobalIndex> natural_node_to_backend(
        static_cast<std::size_t>(n_nodes), INVALID_GLOBAL_INDEX);
    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        natural_node_to_backend[static_cast<std::size_t>(node)] = node;
    }

    // Reproduce the application layout: FE DOFs are component-major while FSILS
    // stores node-interleaved point blocks, with an optional Morton node ordering.
    std::vector<std::pair<unsigned int, GlobalIndex>> morton_nodes;
    morton_nodes.reserve(static_cast<std::size_t>(n_nodes));
    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const auto x = static_cast<unsigned int>(node % nodes_per_axis);
        const auto y = static_cast<unsigned int>(node / nodes_per_axis);
        unsigned int code = 0;
        for (unsigned int bit = 0; bit < 4; ++bit) {
            code |= ((x >> bit) & 1u) << (2u * bit);
            code |= ((y >> bit) & 1u) << (2u * bit + 1u);
        }
        morton_nodes.emplace_back(code, node);
    }
    std::sort(morton_nodes.begin(), morton_nodes.end());

    std::vector<GlobalIndex> morton_node_to_backend(static_cast<std::size_t>(n_nodes),
                                                    INVALID_GLOBAL_INDEX);
    for (GlobalIndex backend_node = 0; backend_node < n_nodes; ++backend_node) {
        morton_node_to_backend[static_cast<std::size_t>(
            morton_nodes[static_cast<std::size_t>(backend_node)].second)] = backend_node;
    }

    sparsity::SparsityPattern pattern(n_dofs, n_dofs);
    for (GlobalIndex row = 0; row < n_dofs; ++row) {
        for (GlobalIndex col = 0; col < n_dofs; ++col) {
            pattern.addEntry(row, col);
        }
    }
    pattern.finalize();

    std::vector<GlobalIndex> identity_rows;
    identity_rows.reserve(18u + 9u + 30u);
    for (GlobalIndex node = 0; node < 18; ++node) {
        identity_rows.push_back(n_nodes + node);
    }
    for (GlobalIndex node = 0; node < 9; ++node) {
        identity_rows.push_back(2 * n_nodes + node);
    }
    for (GlobalIndex node = 0; node < 30; ++node) {
        identity_rows.push_back(3 * n_nodes + node);
    }

    SolverOptions options;
    options.method = SolverMethod::GMRES;
    options.preconditioner = PreconditionerType::Diagonal;
    options.rel_tol = 1e-12;
    options.abs_tol = 1e-14;
    options.max_iter = 20;
    options.krylov_dim = 20;

    auto exercise_ordering = [&](const std::vector<GlobalIndex>& node_to_backend) {
        std::vector<GlobalIndex> forward(static_cast<std::size_t>(n_dofs),
                                         INVALID_GLOBAL_INDEX);
        for (int comp = 0; comp < dof_per_node; ++comp) {
            for (GlobalIndex node = 0; node < n_nodes; ++node) {
                const GlobalIndex fe_dof = static_cast<GlobalIndex>(comp) * n_nodes + node;
                forward[static_cast<std::size_t>(fe_dof)] =
                    node_to_backend[static_cast<std::size_t>(node)] * dof_per_node + comp;
            }
        }

        FsilsFactory factory(dof_per_node, makePermutation(std::move(forward)));
        auto matrix = factory.createMatrix(pattern);
        auto* fsils = dynamic_cast<FsilsMatrix*>(matrix.get());
        ASSERT_NE(fsils, nullptr);

        auto view = matrix->createAssemblyView();
        ASSERT_NE(view, nullptr);
        view->beginAssemblyPhase();
        for (GlobalIndex dof = 0; dof < n_dofs; ++dof) {
            view->addMatrixEntry(dof,
                                 dof,
                                 Real(2.0) + Real(0.001) * static_cast<Real>(dof),
                                 assembly::AddMode::Insert);
        }
        view->zeroRows(identity_rows, /*set_diagonal=*/true);
        view->finalizeAssembly();
        matrix->finalizeAssembly();

        for (GlobalIndex dof = 0; dof < n_dofs; ++dof) {
            const bool is_identity =
                std::find(identity_rows.begin(), identity_rows.end(), dof) != identity_rows.end();
            const Real expected =
                is_identity ? Real(1.0) : Real(2.0) + Real(0.001) * static_cast<Real>(dof);
            EXPECT_DOUBLE_EQ(fsils->getEntry(dof, dof), expected) << "dof=" << dof;
        }

        auto rhs = factory.createVector(n_dofs);
        auto solution = factory.createVector(n_dofs);
        auto exact = factory.createVector(n_dofs);
        exact->set(1.0);
        matrix->mult(*exact, *rhs);
        solution->zero();
        auto solver = factory.createLinearSolver(options);
        const auto report = solver->solve(*matrix, *solution, *rhs);
        EXPECT_TRUE(report.converged) << report.message;
    };

    ScopedEnvVar diagnostics("SVMP_FSILS_MATRIX_DIAGNOSTICS", "1");
    ScopedEnvVar max_records("SVMP_FSILS_MATRIX_DIAGNOSTICS_MAX_RECORDS", "2");
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    exercise_ordering(natural_node_to_backend);
    exercise_ordering(morton_node_to_backend);
    auto log_output = testing::internal::GetCapturedStdout();
    log_output += testing::internal::GetCapturedStderr();

    auto occurrence_count = [&](const std::string& needle) {
        std::size_t count = 0;
        for (std::size_t pos = 0;
             (pos = log_output.find(needle, pos)) != std::string::npos;
             pos += needle.size()) {
            ++count;
        }
        return count;
    };
    EXPECT_EQ(occurrence_count(
                  " rows=324 zero_rows=0 missing_diag=0 diag_col_mismatch=0 zero_diag=0 "),
              2u)
        << log_output;
    EXPECT_EQ(occurrence_count(
                  " legacy_scan_zero_diag=0 diag_ptr_legacy_scan_abs_mismatch=0 "
                  "structural_diag_entries=81 duplicate_diag_entries=0 "
                  "duplicate_diag_rows=0 max_diag_entries_per_row=1 "),
              2u)
        << log_output;
    for (int comp = 0; comp < dof_per_node; ++comp) {
        const auto component = std::to_string(comp);
        EXPECT_EQ(occurrence_count(
                      " component" + component + "_rows=81 component" + component +
                      "_zero_rows=0 component" + component +
                      "_missing_diag=0 component" + component +
                      "_diag_col_mismatch=0 component" + component + "_zero_diag=0 "),
                  2u)
            << log_output;
        EXPECT_EQ(occurrence_count(
                      " component" + component + "_legacy_scan_zero_diag=0 component" +
                      component + "_diag_ptr_legacy_scan_abs_mismatch=0 "),
                  2u)
            << log_output;
    }
}

TEST(FsilsBackend, MatrixResolutionCacheIsStableAcrossRepeatedAndReorderedQueries)
{
    auto permutation = makePermutation({2, 0, 3, 1});
    FsilsFactory factory(/*dof_per_node=*/1, permutation);
    auto matrix = factory.createMatrix(make_dense_pattern(4));
    auto* fsils = dynamic_cast<FsilsMatrix*>(matrix.get());
    ASSERT_NE(fsils, nullptr);

    const std::array<GlobalIndex, 3> row_dofs_a = {0, 2, 3};
    const std::array<GlobalIndex, 3> col_dofs_a = {1, 2, 0};
    const std::array<GlobalIndex, 3> row_dofs_b = {3, 0, 2};
    const std::array<GlobalIndex, 3> col_dofs_b = {0, 1, 2};

    std::vector<GlobalIndex> slots_a_1(row_dofs_a.size() * col_dofs_a.size(), INVALID_GLOBAL_INDEX);
    std::vector<GlobalIndex> slots_a_2(row_dofs_a.size() * col_dofs_a.size(), INVALID_GLOBAL_INDEX);
    std::vector<GlobalIndex> slots_b(row_dofs_b.size() * col_dofs_b.size(), INVALID_GLOBAL_INDEX);

    fsils->resolveMatrixEntrySlotsCached(row_dofs_a, col_dofs_a, std::span<GlobalIndex>(slots_a_1));
    fsils->resolveMatrixEntrySlotsCached(row_dofs_b, col_dofs_b, std::span<GlobalIndex>(slots_b));
    fsils->resolveMatrixEntrySlotsCached(row_dofs_a, col_dofs_a, std::span<GlobalIndex>(slots_a_2));

    EXPECT_EQ(slots_a_2, slots_a_1);
    for (GlobalIndex i = 0; i < static_cast<GlobalIndex>(slots_a_1.size()); ++i) {
        EXPECT_GE(slots_a_1[static_cast<std::size_t>(i)], 0);
    }

    for (std::size_t i = 0; i < row_dofs_b.size(); ++i) {
        for (std::size_t j = 0; j < col_dofs_b.size(); ++j) {
            bool found = false;
            for (std::size_t ai = 0; ai < row_dofs_a.size() && !found; ++ai) {
                if (row_dofs_a[ai] != row_dofs_b[i]) {
                    continue;
                }
                for (std::size_t aj = 0; aj < col_dofs_a.size(); ++aj) {
                    if (col_dofs_a[aj] != col_dofs_b[j]) {
                        continue;
                    }
                    EXPECT_EQ(slots_b[i * col_dofs_b.size() + j],
                              slots_a_1[ai * col_dofs_a.size() + aj]);
                    found = true;
                    break;
                }
            }
            EXPECT_TRUE(found) << "Missing pair for row=" << row_dofs_b[i]
                               << " col=" << col_dofs_b[j];
        }
    }
}

TEST(FsilsBackend, VectorEntryResolutionAndResolvedViewAccessAreStable)
{
    auto permutation = makePermutation({2, 0, 3, 1});
    FsilsFactory factory(/*dof_per_node=*/1, permutation);
    auto matrix = factory.createMatrix(make_dense_pattern(4));
    auto vector = factory.createVector(4);
    auto* fsils = dynamic_cast<FsilsVector*>(vector.get());
    ASSERT_NE(fsils, nullptr);
    ASSERT_NE(fsils->shared(), nullptr);
    (void)matrix;

    auto view = vector->createAssemblyView();
    EXPECT_EQ(view->backendName(), "FSILSVector");
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::NotStarted);
    EXPECT_FALSE(view->hasMatrix());
    EXPECT_TRUE(view->hasVector());
    EXPECT_EQ(view->vectorLayoutHandle(), fsils->shared());
    const auto capabilities = view->insertionCapabilities();
    EXPECT_FALSE(capabilities.resolved_matrix_entries);
    EXPECT_TRUE(capabilities.resolved_vector_entries);
    EXPECT_FALSE(capabilities.contiguous_combined_matrix_insert);
    EXPECT_FALSE(capabilities.exact_rank_one_updates);

    const std::array<GlobalIndex, 4> dofs_a = {3, 0, 99, 2};
    const std::array<GlobalIndex, 4> dofs_b = {2, 99, 0, 3};
    std::vector<GlobalIndex> resolved_a_1(dofs_a.size(), INVALID_GLOBAL_INDEX);
    std::vector<GlobalIndex> resolved_a_2(dofs_a.size(), INVALID_GLOBAL_INDEX);
    std::vector<GlobalIndex> resolved_b(dofs_b.size(), INVALID_GLOBAL_INDEX);

    view->beginAssemblyPhase();
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::Building);
    fsils->resolveEntries(dofs_a, std::span<GlobalIndex>(resolved_a_1));
    fsils->resolveEntries(dofs_b, std::span<GlobalIndex>(resolved_b));
    fsils->resolveEntries(dofs_a, std::span<GlobalIndex>(resolved_a_2));
    EXPECT_EQ(resolved_a_2, resolved_a_1);
    EXPECT_EQ(resolved_a_1[2], INVALID_GLOBAL_INDEX);

    for (std::size_t i = 0; i < dofs_b.size(); ++i) {
        bool found = false;
        for (std::size_t j = 0; j < dofs_a.size(); ++j) {
            if (dofs_a[j] != dofs_b[i]) {
                continue;
            }
            EXPECT_EQ(resolved_b[i], resolved_a_1[j]);
            found = true;
            break;
        }
        EXPECT_TRUE(found) << "Missing dof " << dofs_b[i];
    }

    const std::array<Real, 4> values = {10.0, 20.0, 30.0, 40.0};
    view->addVectorEntriesResolved(dofs_a,
                                   std::span<const GlobalIndex>(resolved_a_1),
                                   values,
                                   assembly::AddMode::Insert);

    std::array<Real, 4> gathered_by_resolved = {};
    view->getVectorEntriesResolved(std::span<const GlobalIndex>(resolved_a_1),
                                   std::span<Real>(gathered_by_resolved));
    EXPECT_DOUBLE_EQ(gathered_by_resolved[0], 10.0);
    EXPECT_DOUBLE_EQ(gathered_by_resolved[1], 20.0);
    EXPECT_DOUBLE_EQ(gathered_by_resolved[2], 0.0);
    EXPECT_DOUBLE_EQ(gathered_by_resolved[3], 40.0);

    std::array<Real, 4> gathered_by_dof = {};
    view->getVectorEntries(dofs_a, std::span<Real>(gathered_by_dof));
    EXPECT_EQ(gathered_by_dof, gathered_by_resolved);

    view->endAssemblyPhase();
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::Flushing);
    view->finalizeAssembly();
    EXPECT_EQ(view->getPhase(), assembly::AssemblyPhase::Finalized);
}

TEST(FsilsBackend, VectorEntryResolutionReadsTheLayoutForSpansAndSingleEntries)
{
    // FE DOF d goes to backend DOF forward[d], whose node and component give
    // the old-local storage entry.  Spans, single entries and the view's
    // resolver must all read that layout, in any order and on every call.
    const std::vector<GlobalIndex> forward = {6, 7, 2, 3, 0, 1, 4, 5};
    FsilsFactory factory(/*dof_per_node=*/2, makePermutation(forward));
    auto matrix = factory.createMatrix(make_dense_pattern(/*n=*/8));
    ASSERT_NE(matrix, nullptr);
    auto vector = factory.createVector(/*size=*/8);
    auto* fsils = dynamic_cast<FsilsVector*>(vector.get());
    ASSERT_NE(fsils, nullptr);
    const auto* shared = fsils->shared();
    ASSERT_NE(shared, nullptr);
    ASSERT_EQ(shared->dof, 2);

    std::vector<GlobalIndex> expected(forward.size(), INVALID_GLOBAL_INDEX);
    for (std::size_t d = 0; d < forward.size(); ++d) {
        const auto backend = forward[d];
        const int old_node = shared->globalNodeToOld(static_cast<int>(backend / 2));
        ASSERT_GE(old_node, 0);
        expected[d] = static_cast<GlobalIndex>(old_node) * 2 + backend % 2;
    }

    const std::array<GlobalIndex, 10> dofs = {7, 0, 3, -1, 6, 1, 99, 2, 5, 4};
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::array<GlobalIndex, dofs.size()> resolved{};
        fsils->resolveEntries(dofs, resolved);
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            const auto d = dofs[i];
            const auto want = (d >= 0 && d < 8) ? expected[static_cast<std::size_t>(d)] : INVALID_GLOBAL_INDEX;
            EXPECT_EQ(resolved[i], want) << "dof " << d << " repeat " << repeat;
        }
    }

    auto view = vector->createAssemblyView();
    view->beginAssemblyPhase();
    for (GlobalIndex d = 0; d < 8; ++d) {
        GlobalIndex single = INVALID_GLOBAL_INDEX;
        view->resolveVectorEntries(std::span<const GlobalIndex>(&d, 1), std::span<GlobalIndex>(&single, 1));
        EXPECT_EQ(single, expected[static_cast<std::size_t>(d)]) << "dof " << d;
        view->addVectorEntry(d, Real(10 + d), assembly::AddMode::Insert);
    }
    view->addVectorEntry(/*dof=*/99, Real(1), assembly::AddMode::Add);
    view->finalizeAssembly();

    const auto local = vector->localSpan();
    for (GlobalIndex d = 0; d < 8; ++d) {
        EXPECT_DOUBLE_EQ(local[static_cast<std::size_t>(expected[static_cast<std::size_t>(d)])], Real(10 + d))
            << "dof " << d;
        EXPECT_DOUBLE_EQ(view->getVectorEntry(d), Real(10 + d)) << "dof " << d;
    }
}

TEST(FsilsBackend, ResolvedMatrixEntriesContiguousBlockMatchesDirectAdd)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(4); // two nodes, two components per node

    auto direct = factory.createMatrix(pattern);
    auto resolved = factory.createMatrix(pattern);

    auto* direct_fsils = dynamic_cast<FsilsMatrix*>(direct.get());
    auto* resolved_fsils = dynamic_cast<FsilsMatrix*>(resolved.get());
    ASSERT_NE(direct_fsils, nullptr);
    ASSERT_NE(resolved_fsils, nullptr);

    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    const std::array<Real, 16> local = {
        1.0,  2.0,  3.0,  4.0,
        5.0,  6.0,  7.0,  8.0,
        9.0, 10.0, 11.0, 12.0,
        13.0, 14.0, 15.0, 16.0,
    };

    auto direct_view = direct->createAssemblyView();
    direct_view->beginAssemblyPhase();
    direct_view->addMatrixEntries(dofs, local, assembly::AddMode::Add);
    direct_view->finalizeAssembly();
    direct->finalizeAssembly();

    std::vector<GlobalIndex> slots(local.size(), INVALID_GLOBAL_INDEX);
    resolved_fsils->resolveMatrixEntrySlotsCached(dofs, dofs, std::span<GlobalIndex>(slots));
    resolved_fsils->addResolvedMatrixEntries(
        dofs, dofs, std::span<const GlobalIndex>(slots), local, assembly::AddMode::Add);
    resolved->finalizeAssembly();

    for (GlobalIndex row = 0; row < 4; ++row) {
        for (GlobalIndex col = 0; col < 4; ++col) {
            EXPECT_DOUBLE_EQ(direct_fsils->getEntry(row, col),
                             resolved_fsils->getEntry(row, col))
                << "row=" << row << " col=" << col;
        }
    }
}

TEST(FsilsBackend, NonzeroWritesOutsideOwnedPatternRejectTheBatchBeforeMutation)
{
    sparsity::SparsityPattern diagonal(2, 2);
    diagonal.ensureDiagonal();
    diagonal.finalize();
    FsilsMatrix matrix(diagonal);
    const std::array<GlobalIndex, 2> dofs{0, 1};
    const std::array<Real, 4> local{7.0, 2.5, 0.0, 9.0};
    std::array<GlobalIndex, 4> slots{};
    matrix.resolveMatrixEntrySlotsCached(dofs, dofs, slots);
    auto view = matrix.createAssemblyView();
    for (const auto mode : {assembly::AddMode::Add, assembly::AddMode::Insert,
                            assembly::AddMode::Min, assembly::AddMode::Max}) {
        EXPECT_THROW(view->addMatrixEntry(0, 1, 2.5, mode), FEException);
        EXPECT_THROW(view->addMatrixEntries(dofs, local, mode), FEException);
        EXPECT_THROW(matrix.addMatrixEntriesCached(dofs, dofs, local, mode), FEException);
        EXPECT_THROW(matrix.addResolvedMatrixEntries(dofs, dofs, slots, local, mode), FEException);
        EXPECT_DOUBLE_EQ(matrix.getEntry(0, 0), 0.0);
        EXPECT_DOUBLE_EQ(matrix.getEntry(1, 1), 0.0);
        EXPECT_NO_THROW(view->addMatrixEntry(0, 1, 0.0, mode));
    }
    // Structural zero slots stay legal when other entries in the same element contribute.
    const std::array<Real, 4> supported{7.0, 0.0, -0.0, 9.0};
    matrix.addResolvedMatrixEntries(dofs, dofs, slots, supported, assembly::AddMode::Add);
    EXPECT_DOUBLE_EQ(matrix.getEntry(0, 0), 7.0);
    EXPECT_DOUBLE_EQ(matrix.getEntry(1, 1), 9.0);
}

TEST(FsilsBackend, ParallelWriteReportsTheMissingEntryAfterWorkersJoin)
{
#ifdef _OPENMP
    sparsity::SparsityPattern diagonal(2, 2);
    diagonal.ensureDiagonal();
    diagonal.finalize();
    FsilsMatrix matrix(diagonal);
    auto view = matrix.createAssemblyView();
    for (int team_size : {1, 2}) {
        SCOPED_TRACE(team_size);
        int worker_exceptions = 0;
#pragma omp parallel num_threads(team_size) reduction(+:worker_exceptions)
        {
            try {
                matrix.addValue(0, 1, 2.5, assembly::AddMode::Add);
            } catch (const FEException&) {
                ++worker_exceptions;
            }
        }
        EXPECT_EQ(worker_exceptions, 0);
        EXPECT_THROW(view->finalizeAssembly(), FEException);
        matrix.zero();
        EXPECT_NO_THROW(matrix.finalizeAssembly());
    }
#else
    GTEST_SKIP() << "requires OpenMP";
#endif
}

TEST(FsilsBackend, MatrixViewTraceCountsParallelScalarDenseAndResolvedWrites)
{
    ScopedEnvVar enable_trace("SVMP_FSILS_MATRIX_VIEW_TRACE", "1");
    sparsity::SparsityPattern diagonal(2, 2);
    diagonal.ensureDiagonal();
    diagonal.finalize();
    FsilsMatrix matrix(diagonal);
    auto view = matrix.createAssemblyView();

#ifdef _OPENMP
#pragma omp parallel for num_threads(2)
#endif
    for (int row = 0; row < 2; ++row) {
        const std::array<GlobalIndex, 1> rows{row};
        const std::array<GlobalIndex, 2> columns{row, 1 - row};
        const std::array<Real, 2> dense{-2., 0.}, resolved_values{3., 0.};
        std::array<GlobalIndex, 2> slots{};
        view->resolveMatrixEntries(rows, columns, slots);
        for (int i = 0; i < 2800; ++i) {
            view->addMatrixEntry(row, row, 1.);
            view->addMatrixEntries(rows, columns, dense);
            view->addMatrixEntriesResolved(rows, columns, slots, resolved_values);
        }
    }
    EXPECT_DOUBLE_EQ(matrix.getEntry(0, 0), 5600.);
    EXPECT_DOUBLE_EQ(matrix.getEntry(1, 1), 5600.);
    testing::internal::CaptureStderr();
    view->finalizeAssembly();
    const auto trace = testing::internal::GetCapturedStderr();
    EXPECT_NE(trace.find("requested=28000 valid=16800 invalid=11200 nonzero=16800 "
                         "value_l1=33600 value_l2=280 value_max_abs=3"),
              std::string::npos) << trace;
}

TEST(FsilsBackend, MissingNodalBlockRejectsANonzeroComponent)
{
    sparsity::SparsityPattern diagonal(4, 4);
    diagonal.ensureDiagonal();
    diagonal.finalize();
    FsilsMatrix matrix(diagonal, 2);
    const int row = matrix.operatorShared()->globalNodeToInternal(0);
    const int column = matrix.operatorShared()->globalNodeToInternal(1);
    const std::array<Real, 4> component{0.0, 0.0, 2.5, 0.0};
    const std::array<Real, 4> empty{};
    EXPECT_NO_THROW(matrix.addBlock(row, column, empty.data(), 2, assembly::AddMode::Add));
    EXPECT_THROW(matrix.addBlock(row, column, component.data(), 2, assembly::AddMode::Add), FEException);
}

TEST(FsilsBackend, ActivatedMasterRequiresFillAndMatchesDenseReducedOperatorAfterRebuild)
{
    // The element carries slave 1 and DOF 0. Activating u1 = .5*u2 creates (0,2) and (2,0).
    constraints::AffineConstraints constraints;
    constraints.addLine(1);
    constraints.addEntry(1, 2, .5);
    constraints.close();
    assembly::AssemblyConstraintOptions options;
    options.symmetric_elimination = true;
    assembly::AssemblyConstraintDistributor distribute(constraints, options);
    const std::array<GlobalIndex, 2> active{0, 1};
    const std::array<Real, 4> stiffness{4.0, 5.0, 6.0, 8.0};
    sparsity::SparsityPattern original(3, 3);
    original.ensureDiagonal();
    original.addEntry(0, 1);
    original.addEntry(1, 0);
    original.finalize();
    FsilsMatrix matrix(original);
    auto view = matrix.createAssemblyView();
    EXPECT_THROW(distribute.distributeMatrixToGlobal(stiffness, active, *view), FEException);

    sparsity::SparsityPattern filled(3, 3);
    filled.ensureDiagonal();
    filled.addEntry(0, 2);
    filled.addEntry(2, 0);
    filled.finalize();
    ASSERT_TRUE(matrix.reinitFromPattern(filled));
    matrix.zero();
    assembly::DenseMatrixView dense(3);
    distribute.distributeMatrixToGlobal(stiffness, active, dense);
    distribute.distributeMatrixToGlobal(stiffness, active, *view);
    EXPECT_DOUBLE_EQ(dense.getMatrixEntry(0, 2), 2.5);
    EXPECT_DOUBLE_EQ(dense.getMatrixEntry(2, 0), 3.0);
    EXPECT_DOUBLE_EQ(dense.getMatrixEntry(2, 2), 2.0);
    for (GlobalIndex i = 0; i < 3; ++i) {
        for (GlobalIndex j = 0; j < 3; ++j) {
            EXPECT_DOUBLE_EQ(matrix.getEntry(i, j), dense.getMatrixEntry(i, j));
        }
    }
}

TEST(FsilsBackend, ResolvedMatrixEntriesIrregularInsertMatchesDirectInsert)
{
    FsilsFactory factory(/*dof_per_node=*/2);
    const auto pattern = make_dense_pattern(4);

    auto direct = factory.createMatrix(pattern);
    auto resolved = factory.createMatrix(pattern);

    auto* direct_fsils = dynamic_cast<FsilsMatrix*>(direct.get());
    auto* resolved_fsils = dynamic_cast<FsilsMatrix*>(resolved.get());
    ASSERT_NE(direct_fsils, nullptr);
    ASSERT_NE(resolved_fsils, nullptr);

    const std::array<GlobalIndex, 3> row_dofs = {0, 2, 3};
    const std::array<GlobalIndex, 3> col_dofs = {1, 2, 99}; // invalid final column exercises fallback skipping
    const std::array<Real, 9> local = {
        1.5, 2.5, 3.5,
        4.5, 5.5, 6.5,
        7.5, 8.5, 9.5,
    };

    auto direct_view = direct->createAssemblyView();
    direct_view->beginAssemblyPhase();
    direct_view->addMatrixEntries(row_dofs, col_dofs, local, assembly::AddMode::Insert);
    direct_view->finalizeAssembly();
    direct->finalizeAssembly();

    std::vector<GlobalIndex> slots(local.size(), INVALID_GLOBAL_INDEX);
    resolved_fsils->resolveMatrixEntrySlotsCached(
        row_dofs, col_dofs, std::span<GlobalIndex>(slots));
    resolved_fsils->addResolvedMatrixEntries(
        row_dofs, col_dofs, std::span<const GlobalIndex>(slots), local,
        assembly::AddMode::Insert);
    resolved->finalizeAssembly();

    for (GlobalIndex row = 0; row < 4; ++row) {
        for (GlobalIndex col = 0; col < 4; ++col) {
            EXPECT_DOUBLE_EQ(direct_fsils->getEntry(row, col),
                             resolved_fsils->getEntry(row, col))
                << "row=" << row << " col=" << col;
        }
    }
}

TEST(FsilsBackend, ResolvedVectorEntriesContiguousBlockMatchesDirectAdd)
{
    FsilsFactory factory(/*dof_per_node=*/2);

    auto direct = factory.createVector(4);
    auto resolved = factory.createVector(4);

    auto* resolved_fsils = dynamic_cast<FsilsVector*>(resolved.get());
    ASSERT_NE(resolved_fsils, nullptr);

    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    const std::array<Real, 4> local = {1.0, 2.0, 3.0, 4.0};

    auto direct_view = direct->createAssemblyView();
    direct_view->beginAssemblyPhase();
    direct_view->addVectorEntries(dofs, local, assembly::AddMode::Add);
    direct_view->finalizeAssembly();

    std::vector<GlobalIndex> resolved_slots(dofs.size(), INVALID_GLOBAL_INDEX);
    resolved_fsils->resolveEntries(dofs, std::span<GlobalIndex>(resolved_slots));

    auto resolved_view = resolved->createAssemblyView();
    resolved_view->beginAssemblyPhase();
    resolved_view->addVectorEntriesResolved(
        dofs,
        std::span<const GlobalIndex>(resolved_slots),
        local,
        assembly::AddMode::Add);
    resolved_view->finalizeAssembly();

    const auto direct_vals = direct->localSpan();
    const auto resolved_vals = resolved->localSpan();
    ASSERT_EQ(direct_vals.size(), resolved_vals.size());
    for (std::size_t i = 0; i < direct_vals.size(); ++i) {
        EXPECT_DOUBLE_EQ(resolved_vals[i], direct_vals[i]);
    }
}

TEST(FsilsBackend, ResolvedVectorEntriesIrregularInsertMatchesDirectInsert)
{
    FsilsFactory factory(/*dof_per_node=*/2);

    auto direct = factory.createVector(6);
    auto resolved = factory.createVector(6);

    auto* resolved_fsils = dynamic_cast<FsilsVector*>(resolved.get());
    ASSERT_NE(resolved_fsils, nullptr);

    const std::array<GlobalIndex, 4> dofs = {0, 3, 2, 5};
    const std::array<Real, 4> local = {9.0, 8.0, 7.0, 6.0};

    auto direct_view = direct->createAssemblyView();
    direct_view->beginAssemblyPhase();
    direct_view->addVectorEntries(dofs, local, assembly::AddMode::Insert);
    direct_view->finalizeAssembly();

    std::vector<GlobalIndex> resolved_slots(dofs.size(), INVALID_GLOBAL_INDEX);
    resolved_fsils->resolveEntries(dofs, std::span<GlobalIndex>(resolved_slots));

    auto resolved_view = resolved->createAssemblyView();
    resolved_view->beginAssemblyPhase();
    resolved_view->addVectorEntriesResolved(
        dofs,
        std::span<const GlobalIndex>(resolved_slots),
        local,
        assembly::AddMode::Insert);
    resolved_view->finalizeAssembly();

    const auto direct_vals = direct->localSpan();
    const auto resolved_vals = resolved->localSpan();
    ASSERT_EQ(direct_vals.size(), resolved_vals.size());
    for (std::size_t i = 0; i < direct_vals.size(); ++i) {
        EXPECT_DOUBLE_EQ(resolved_vals[i], direct_vals[i]);
    }
}

TEST(FsilsBackend, LayoutRevisionsNeverRepeatAcrossLayouts)
{
    // Assembly caches resolved insertion slots under (layout handle, layout
    // revision).  The handle is the FsilsShared address, which a later layout
    // may reuse after the first one is destroyed, so the revisions of
    // distinct layouts must never coincide.
    FsilsFactory factory(/*dof_per_node=*/1);

    std::uint64_t first_matrix_revision = 0u;
    std::uint64_t first_vector_revision = 0u;
    {
        sparsity::SparsityPattern diagonal(4, 4);
        for (GlobalIndex i = 0; i < 4; ++i) {
            diagonal.addEntry(i, i);
        }
        diagonal.finalize();
        auto matrix = factory.createMatrix(diagonal);
        auto vector = factory.createVector(4);
        auto* fsils_vector = dynamic_cast<FsilsVector*>(vector.get());
        ASSERT_NE(fsils_vector, nullptr);
        ASSERT_NE(fsils_vector->shared(), nullptr);
        first_matrix_revision = matrix->createAssemblyView()->matrixLayoutRevision();
        first_vector_revision = vector->createAssemblyView()->vectorLayoutRevision();
        EXPECT_NE(first_matrix_revision, 0u);
        EXPECT_EQ(first_vector_revision, fsils_vector->shared()->layout_stamp);
        EXPECT_NE(first_vector_revision, 0u);
    }

    auto matrix = factory.createMatrix(make_dense_pattern(4));
    auto vector = factory.createVector(4);
    const auto second_matrix_revision =
        matrix->createAssemblyView()->matrixLayoutRevision();
    const auto second_vector_revision =
        vector->createAssemblyView()->vectorLayoutRevision();
    EXPECT_GT(second_matrix_revision, first_matrix_revision);
    EXPECT_NE(second_vector_revision, first_vector_revision);

    // A vector built without an FSILS layout names itself as the handle and
    // its entries depend on its size, so its revision is its own as well.
    FsilsVector own_a(/*size=*/4);
    FsilsVector own_b(/*size=*/6);
    const auto own_a_view = own_a.createAssemblyView();
    const auto own_b_view = own_b.createAssemblyView();
    EXPECT_EQ(own_a_view->vectorLayoutHandle(), &own_a);
    EXPECT_NE(own_a_view->vectorLayoutRevision(), 0u);
    EXPECT_NE(own_b_view->vectorLayoutRevision(), 0u);
    EXPECT_NE(own_a_view->vectorLayoutRevision(), own_b_view->vectorLayoutRevision());
    EXPECT_NE(own_a_view->vectorLayoutRevision(), second_vector_revision);
}

namespace {

SolverOptions directOptions()
{
    SolverOptions o;
    o.method = SolverMethod::Direct;
    o.rel_tol = 1e-8;
    o.abs_tol = 1e-10;
    return o;
}

/// Max |x - x_exact| over the operator's DOFs.
Real maxErrorAgainstExact(const direct_test::ChainOptions& o, GenericVector& x)
{
    auto view = x.createGhostedReadView();
    Real err = 0.0;
    for (GlobalIndex dof = 0; dof < o.n_nodes * direct_test::kChainDof; ++dof) {
        err = std::max(err, std::abs(view->getVectorEntry(dof) - direct_test::exactValue(o, dof)));
    }
    return err;
}

} // namespace

TEST(FsilsDirectSolve, SerialSolveEnforcesDirichletAndKeepsAnalysisWhileStructureIsUnchanged)
{
    using namespace direct_test;
    FsilsFactory factory(kChainDof);
    FsilsLinearSolver solver(directOptions());

    ChainOptions o;
    o.n_nodes = 17;
    o.dirichlet = {0, 5 * kChainDof + 2, 16 * kChainDof + 0, 16 * kChainDof + 1, 16 * kChainDof + 2};
    solver.setDirichletDofs(o.dirichlet);

    auto sys = buildSerialChain(factory, o);
    auto rep = solver.solve(*sys.A, *sys.x, *sys.b);
    EXPECT_TRUE(rep.converged) << rep.message;
    EXPECT_FALSE(rep.numerical_breakdown);
    EXPECT_GE(rep.iterations, 1);
    EXPECT_LT(maxErrorAgainstExact(o, *sys.x), 1e-12);
    ASSERT_NE(solver.directSolver(), nullptr);
    EXPECT_EQ(solver.directSolver()->stats().analyses, 1u);
    EXPECT_EQ(solver.directSolver()->stats().factorizations, 1u);

    // New values on the same structure: numeric factorization only.
    o.scale = 1.7;
    sys = buildSerialChain(factory, o);
    rep = solver.solve(*sys.A, *sys.x, *sys.b);
    EXPECT_TRUE(rep.converged) << rep.message;
    EXPECT_LT(maxErrorAgainstExact(o, *sys.x), 1e-12);
    EXPECT_EQ(solver.directSolver()->stats().analyses, 1u);
    EXPECT_EQ(solver.directSolver()->stats().factorizations, 2u);

    // A component pair that was exactly zero becomes nonzero: new analysis.
    o.couple_10 = true;
    sys = buildSerialChain(factory, o);
    rep = solver.solve(*sys.A, *sys.x, *sys.b);
    EXPECT_TRUE(rep.converged) << rep.message;
    EXPECT_LT(maxErrorAgainstExact(o, *sys.x), 1e-12);
    EXPECT_EQ(solver.directSolver()->stats().analyses, 2u);

    // A changed Dirichlet set changes the factored structure: new analysis.
    o.dirichlet.push_back(9 * kChainDof + 1);
    solver.setDirichletDofs(o.dirichlet);
    sys = buildSerialChain(factory, o);
    rep = solver.solve(*sys.A, *sys.x, *sys.b);
    EXPECT_TRUE(rep.converged) << rep.message;
    EXPECT_LT(maxErrorAgainstExact(o, *sys.x), 1e-12);
    EXPECT_EQ(solver.directSolver()->stats().analyses, 3u);
    EXPECT_EQ(solver.directSolver()->stats().factorizations, 4u);
    EXPECT_EQ(solver.directSolver()->stats().failures, 0u);
}

TEST(FsilsDirectSolve, SerialSolveMatchesFsilsGmresWithDirichletFaces)
{
    using namespace direct_test;
    FsilsFactory factory(kChainDof);
    ChainOptions o;
    o.n_nodes = 23;
    o.couple_10 = true;
    o.dirichlet = {1, 7 * kChainDof + 0, 7 * kChainDof + 1, 12 * kChainDof + 2};

    SolverOptions gmres;
    gmres.method = SolverMethod::GMRES;
    gmres.preconditioner = PreconditionerType::RowColumnScaling;
    gmres.fsils_use_rcs = true;
    gmres.rel_tol = 1e-12;
    gmres.abs_tol = 1e-14;
    gmres.max_iter = 500;
    gmres.krylov_dim = 100;
    FsilsLinearSolver krylov(gmres);
    krylov.setDirichletDofs(o.dirichlet);
    auto sys_k = buildSerialChain(factory, o);
    const auto rep_k = krylov.solve(*sys_k.A, *sys_k.x, *sys_k.b);
    EXPECT_TRUE(rep_k.converged) << rep_k.message;

    FsilsLinearSolver direct(directOptions());
    direct.setDirichletDofs(o.dirichlet);
    auto sys_d = buildSerialChain(factory, o);
    const auto rep_d = direct.solve(*sys_d.A, *sys_d.x, *sys_d.b);
    EXPECT_TRUE(rep_d.converged) << rep_d.message;

    EXPECT_LT(maxErrorAgainstExact(o, *sys_k.x), 1e-8);
    EXPECT_LT(maxErrorAgainstExact(o, *sys_d.x), 1e-12);
}

TEST(FsilsDirectSolve, SerialSingularOperatorReportsBreakdownWithZeroCorrection)
{
    using namespace direct_test;
    FsilsFactory factory(kChainDof);
    FsilsLinearSolver solver(directOptions());
    ChainOptions o;
    o.n_nodes = 11;
    o.zero_row = 4 * kChainDof + 1;
    auto sys = buildSerialChain(factory, o);
    const auto rep = solver.solve(*sys.A, *sys.x, *sys.b);
    EXPECT_FALSE(rep.converged);
    EXPECT_TRUE(rep.numerical_breakdown);
    for (const auto v : sys.x->localSpan()) {
        EXPECT_EQ(v, 0.0);
    }
    EXPECT_EQ(solver.directSolver()->stats().failures, 1u);

    // The solver recovers on the next nonsingular operator.
    o.zero_row = -1;
    sys = buildSerialChain(factory, o);
    const auto rep2 = solver.solve(*sys.A, *sys.x, *sys.b);
    EXPECT_TRUE(rep2.converged) << rep2.message;
    EXPECT_LT(maxErrorAgainstExact(o, *sys.x), 1e-12);
}

TEST(FsilsDirectSolve, SerialSolveRefusesLowRankOperatorUpdates)
{
    using namespace direct_test;
    FsilsFactory factory(kChainDof);
    FsilsLinearSolver solver(directOptions());
    ChainOptions o;
    o.n_nodes = 8;
    auto sys = buildSerialChain(factory, o);
    RankOneUpdate update;
    update.sigma = 1.0;
    update.v = {{0, 1.0}, {3, -1.0}};
    solver.setRankOneUpdates(std::span<const RankOneUpdate>(&update, 1));
    EXPECT_THROW((void)solver.solve(*sys.A, *sys.x, *sys.b), NotImplementedException);
}

namespace {

// Scans `matrix` and requires every visited entry to equal getEntry bit for
// bit; returns the number of visited entries.
std::size_t expectScanMatchesGetEntry(const FsilsMatrix& matrix)
{
    const auto source = analysis::makeSparseRowScanSource(matrix);
    EXPECT_NE(source, nullptr);
    if (!source) {
        return 0u;
    }
    std::size_t visited = 0u;
    std::size_t mismatches = 0u;
    source->forEachLocalRow([&](GlobalIndex row,
                                const std::vector<analysis::SparseMatrixRowEntry>& entries,
                                int) {
        for (const auto& entry : entries) {
            const Real reference = matrix.getEntry(row, entry.col);
            if (std::memcmp(&reference, &entry.value, sizeof(Real)) != 0) {
                ++mismatches;
            }
            ++visited;
        }
    });
    EXPECT_EQ(mismatches, 0u);
    return visited;
}

} // namespace

TEST(FsilsBackend, AnalysisScanReadsTheValuesGetEntryReturns)
{
    // dof 3 on 7 nodes, a banded pattern with a few long couplings, a
    // nontrivial DOF permutation and distinct entry values.
    constexpr int dof = 3;
    constexpr GlobalIndex nodes = 7;
    constexpr GlobalIndex n = nodes * dof;
    sparsity::SparsityPattern pattern(n, n);
    const auto couples = [](GlobalIndex a, GlobalIndex b) {
        return std::abs(a - b) <= 1 || (a + b) % 5 == 0;
    };
    for (GlobalIndex r = 0; r < n; ++r) {
        for (GlobalIndex c = 0; c < n; ++c) {
            if (couples(r / dof, c / dof)) {
                pattern.addEntry(r, c);
            }
        }
    }
    pattern.finalize();

    std::vector<GlobalIndex> forward(static_cast<std::size_t>(n));
    for (GlobalIndex fe = 0; fe < n; ++fe) {
        // Node-major backend numbering of a component-major FE numbering.
        const GlobalIndex component = fe / nodes;
        const GlobalIndex node = fe % nodes;
        forward[static_cast<std::size_t>(fe)] = node * dof + component;
    }
    auto permutation = std::make_shared<DofPermutation>();
    permutation->forward = forward;
    permutation->inverse.assign(forward.size(), INVALID_GLOBAL_INDEX);
    permutation->owner_rank.assign(forward.size(), 0);
    for (GlobalIndex fe = 0; fe < n; ++fe) {
        permutation->inverse[static_cast<std::size_t>(
            forward[static_cast<std::size_t>(fe)])] = fe;
    }

    for (const bool permuted : {false, true}) {
        SCOPED_TRACE(permuted ? "permuted" : "identity");
        // The FE pattern couples FE DOFs; with the permutation the same
        // node blocks are coupled in backend numbering.
        sparsity::SparsityPattern fe_pattern(n, n);
        for (GlobalIndex r = 0; r < n; ++r) {
            for (GlobalIndex c = 0; c < n; ++c) {
                const auto br = permuted ? forward[static_cast<std::size_t>(r)] : r;
                const auto bc = permuted ? forward[static_cast<std::size_t>(c)] : c;
                if (couples(br / dof, bc / dof)) {
                    fe_pattern.addEntry(r, c);
                }
            }
        }
        fe_pattern.finalize();
        FsilsMatrix matrix(
            permuted ? fe_pattern : pattern, dof,
            permuted ? std::shared_ptr<const DofPermutation>(permutation)
                     : std::shared_ptr<const DofPermutation>());
        std::mt19937_64 engine(UINT64_C(4711));
        std::uniform_real_distribution<Real> value(-3.0, 3.0);
        const auto& used = permuted ? fe_pattern : pattern;
        for (GlobalIndex r = 0; r < n; ++r) {
            for (GlobalIndex c = 0; c < n; ++c) {
                if (used.hasEntry(r, c)) {
                    matrix.addValue(r, c, value(engine), assembly::AddMode::Insert);
                }
            }
        }
        const auto visited = expectScanMatchesGetEntry(matrix);
        EXPECT_GT(visited, static_cast<std::size_t>(n));
        {
            ScopedEnvVar self_check("SVMP_ANALYSIS_SCAN_SELF_CHECK", "1");
            EXPECT_EQ(expectScanMatchesGetEntry(matrix), visited);
        }
        // The summary of the scan is unchanged by the read path.
        const auto source = analysis::makeSparseRowScanSource(matrix);
        ASSERT_NE(source, nullptr);
        analysis::SparseMatrixScanOptions options;
        const auto first = analysis::scanSparseMatrixSummary(*source, {}, options);
        ScopedEnvVar self_check("SVMP_ANALYSIS_SCAN_SELF_CHECK", "1");
        const auto second = analysis::scanSparseMatrixSummary(*source, {}, options);
        EXPECT_EQ(first.summary.scanned_row_count, second.summary.scanned_row_count);
        EXPECT_EQ(std::memcmp(&first.summary.max_abs_entry,
                              &second.summary.max_abs_entry, sizeof(Real)),
                  0);
    }
}

} // namespace svmp::FE::backends
