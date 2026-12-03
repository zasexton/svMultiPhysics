/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_DistributedLayoutFingerprintMPI.cpp
 * @brief The backend layout of systems whose fields share one node set: the
 *        permutation, the distributed pattern and an FSILS direct solve,
 *        printed as hashes for a before/after comparison of a layout change
 *        at a fixed rank count.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/DofPermutation.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "Sparsity/DistributedSparsityPattern.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FieldBinding.h"
#include "Systems/FormsInstaller.h"
#include "Systems/SystemState.h"
#include "Tests/Unit/Assembly/DistributedLayoutTestHelpers.h"

#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace svmp::FE::test::layout {
namespace {

enum class NodalCase { VectorAndScalar, Scalar, CellLocalOnly };

const char* caseName(NodalCase c)
{
    switch (c) {
        case NodalCase::VectorAndScalar: return "H1-vector+H1-scalar";
        case NodalCase::Scalar: return "H1-scalar";
        case NodalCase::CellLocalOnly: return "L2-vector";
    }
    return "?";
}

/// A linear operator with a mass term (nonsingular without constraints).
std::unique_ptr<systems::FESystem> buildNodalCase(std::shared_ptr<svmp::Mesh> mesh, NodalCase c, int* width)
{
    auto sys = std::make_unique<systems::FESystem>(mesh);
    systems::FieldBinding fields(*sys, "distributed layout fingerprint");
    const auto type = ElementType::Triangle3;
    const auto x = forms::x();
    const auto x0 = forms::component(x, 0);
    const auto x1 = forms::component(x, 1);
    const auto one = forms::FormExpr::constant(1.0);
    const auto f = forms::as_vector({one + x0 * x1, x0 - x1});
    const auto g = one + x0;
    sys->addOperator("op");
    forms::FormExpr residual;
    std::vector<FieldId> ids;
    switch (c) {
        case NodalCase::VectorAndScalar: {
            const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, type, 1, 2));
            const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, type, 1, 1));
            residual = (forms::inner(U.state, U.test) + forms::inner(forms::grad(U.state), forms::grad(U.test)) -
                        forms::inner(f, U.test))
                           .dx() +
                       (P.state * P.test + forms::inner(forms::grad(P.state), forms::grad(P.test)) +
                        forms::FormExpr::constant(0.1) * forms::div(U.state) * P.test - g * P.test)
                           .dx();
            ids = {U.id, P.id};
            *width = 3;
            break;
        }
        case NodalCase::Scalar: {
            const auto Y = fields.unknown("y", spaces::Space(spaces::SpaceType::H1, type, 1, 1));
            residual = (Y.state * Y.test + forms::inner(forms::grad(Y.state), forms::grad(Y.test)) - g * Y.test).dx();
            ids = {Y.id};
            *width = 1;
            break;
        }
        case NodalCase::CellLocalOnly: {
            const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, type, 1, 2));
            residual = (forms::inner(Z.state, Z.test) - forms::inner(f, Z.test)).dx();
            ids = {Z.id};
            *width = 2;
            break;
        }
    }
    (void)systems::installFormulation(*sys, "op", ids, residual);
    return sys;
}

std::string hex(std::uint64_t h)
{
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

TEST(DistributedLayoutFingerprintMPI, NodalSystemsKeepTheirBackendLayout)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (const auto c : {NodalCase::VectorAndScalar, NodalCase::Scalar, NodalCase::CellLocalOnly}) {
        for (const bool backend_rows : {false, true}) {
            auto mesh = buildMesh(squareTri3(6), /*partitioned=*/true);
            int width = 0;
            auto sys = buildNodalCase(mesh, c, &width);
            auto setup = setupOptions(/*partitioned=*/true);
            setup.use_backend_row_ownership_for_assembly = backend_rows;
            sys->setup(setup);
            const auto n = sys->dofHandler().getNumDofs();
            const auto perm = sys->dofPermutation();
            ASSERT_TRUE(perm) << caseName(c);
            ASSERT_EQ(perm->forward.size(), static_cast<std::size_t>(n));
            for (GlobalIndex fe = 0; fe < n; ++fe) {
                ASSERT_EQ(perm->inverse.at(static_cast<std::size_t>(perm->forward[static_cast<std::size_t>(fe)])), fe);
            }
            const auto* dist = sys->distributedSparsityIfAvailable("op");
            if (size > 1 && c != NodalCase::CellLocalOnly) {
                EXPECT_NE(dist, nullptr) << caseName(c);
            }
            std::uint64_t perm_hash = hashVector(perm->forward);
            perm_hash = hashVector(perm->inverse, perm_hash);
            perm_hash = hashVector(perm->owner_rank, perm_hash);
            perm_hash = hashVector(perm->node_key, perm_hash);

            std::vector<long long> pattern_words;
            std::string mode = "None";
            if (dist != nullptr) {
                mode = dist->dofIndexing() == sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved
                           ? "NodalInterleaved"
                           : "Natural";
                for (GlobalIndex r = 0; r < dist->numOwnedRows(); ++r) {
                    pattern_words.push_back(static_cast<long long>(dist->ownedRows().first + r));
                    for (const auto col : dist->getRowDiagCols(r)) {
                        pattern_words.push_back(static_cast<long long>(dist->ownedCols().first + col));
                    }
                    for (const auto ghost : dist->getRowOffdiagCols(r)) {
                        pattern_words.push_back(static_cast<long long>(dist->ghostColToGlobal(ghost)));
                    }
                    pattern_words.push_back(-1);
                }
            }
            const auto pattern_hash = hashVector(gatherWords(pattern_words));

            // One FSILS direct solve of the operator at the zero state.
            backends::BackendFactory::CreateOptions create;
            create.dof_per_node = width;
            create.dof_permutation = perm;
            create.mpi_comm = MPI_COMM_WORLD;
            auto factory = backends::BackendFactory::create(backends::BackendKind::FSILS, create);
            auto matrix = dist != nullptr ? factory->createMatrix(*dist) : factory->createMatrix(sys->sparsity("op"));
            auto state = factory->createVector(n);
            auto rhs = factory->createVector(n);
            auto solution = factory->createVector(n);
            state->zero();
            state->updateGhosts();
            systems::SystemStateView view;
            view.u = state->localSpan();
            view.u_vector = state.get();
            systems::AssemblyRequest request;
            request.op = "op";
            request.want_matrix = true;
            request.want_vector = true;
            request.zero_outputs = true;
            matrix->zero();
            rhs->zero();
            auto matrix_view = matrix->createAssemblyView();
            auto rhs_view = rhs->createAssemblyView();
            const auto result = sys->assemble(request, view, matrix_view.get(), rhs_view.get());
            ASSERT_TRUE(result.success) << result.error_message;
            rhs->scale(Real{-1.0});
            backends::SolverOptions direct;
            direct.method = backends::SolverMethod::Direct;
            auto linear = factory->createLinearSolver(direct);
            solution->zero();
            const auto report = linear->solve(*matrix, *solution, *rhs);
            ASSERT_TRUE(report.converged) << caseName(c);
            std::vector<long long> solution_words;
            auto read = solution->createAssemblyView();
            for (const auto row : solution->ownedGlobalRows()) {
                const double value = static_cast<double>(read->getVectorEntry(row));
                long long bits = 0;
                std::memcpy(&bits, &value, sizeof(bits));
                solution_words.push_back(static_cast<long long>(row));
                solution_words.push_back(bits);
            }
            auto all_solution = gatherWords(solution_words);
            // Sort (row, bits) pairs by row: the hash does not depend on the owners.
            std::vector<std::pair<long long, long long>> pairs;
            for (std::size_t i = 0; i + 1 < all_solution.size(); i += 2) {
                pairs.emplace_back(all_solution[i], all_solution[i + 1]);
            }
            std::sort(pairs.begin(), pairs.end());
            std::vector<long long> sorted;
            for (const auto& [row, bits] : pairs) {
                sorted.push_back(row);
                sorted.push_back(bits);
            }
            if (rank == 0) {
                std::cout << "fingerprint " << caseName(c) << " backend_row_ownership=" << backend_rows
                          << " ranks=" << size << " n=" << n << " mode=" << mode << " perm=" << hex(perm_hash)
                          << " pattern=" << hex(pattern_hash) << " solution=" << hex(hashVector(sorted)) << '\n';
            }
        }
    }
}

}  // namespace
}  // namespace svmp::FE::test::layout

#endif  // SVMP_FE_WITH_MESH
