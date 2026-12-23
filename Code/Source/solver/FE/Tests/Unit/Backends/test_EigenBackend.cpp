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
#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Backends/Utils/BackendOptions.h"
#include "Core/FEException.h"
#include "Sparsity/SparsityPattern.h"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#if defined(FE_HAS_EIGEN)
#include "Backends/Eigen/EigenFactory.h"
#endif

namespace svmp::FE::backends {

namespace {

sparsity::SparsityPattern make_2x2_pattern()
{
    sparsity::SparsityPattern p(2, 2);
    p.addEntry(0, 0);
    p.addEntry(0, 1);
    p.addEntry(1, 0);
    p.addEntry(1, 1);
    p.finalize();
    return p;
}

sparsity::SparsityPattern make_diag_2x2_pattern()
{
    sparsity::SparsityPattern p(2, 2);
    p.addEntry(0, 0);
    p.addEntry(1, 1);
    p.finalize();
    return p;
}

} // namespace

TEST(EigenBackend, MatrixViewInsertion)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
    auto A = factory.createMatrix(pattern);
    auto view = A->createAssemblyView();

    view->beginAssemblyPhase();
    {
        const GlobalIndex dofs[2] = {0, 1};
        const Real Ke[4] = {4.0, 1.0,
                            1.0, 3.0};
        view->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    }
    view->endAssemblyPhase();
    view->finalizeAssembly();
    A->finalizeAssembly();

    EXPECT_DOUBLE_EQ(view->getMatrixEntry(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(0, 1), 1.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(1, 0), 1.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(1, 1), 3.0);

    // Add again, now doubles.
    view->beginAssemblyPhase();
    {
        const GlobalIndex dofs[2] = {0, 1};
        const Real Ke[4] = {4.0, 1.0,
                            1.0, 3.0};
        view->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    }
    view->finalizeAssembly();
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(0, 0), 8.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(1, 1), 6.0);
#endif
}

TEST(EigenBackend, VectorViewAndOps)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    auto v = factory.createVector(3);
    ASSERT_TRUE(v);
    EXPECT_EQ(v->size(), 3);

    v->set(2.0);
    for (const auto value : v->localSpan()) {
        EXPECT_DOUBLE_EQ(value, 2.0);
    }

    v->add(1.0);
    for (const auto value : v->localSpan()) {
        EXPECT_DOUBLE_EQ(value, 3.0);
    }

    v->scale(0.5);
    for (const auto value : v->localSpan()) {
        EXPECT_DOUBLE_EQ(value, 1.5);
    }

    auto w = factory.createVector(3);
    ASSERT_TRUE(w);
    w->set(1.0);
    EXPECT_NEAR(v->dot(*w), 4.5, 1e-14);
    EXPECT_NEAR(v->norm(), std::sqrt(3.0 * 1.5 * 1.5), 1e-14);

    auto view = v->createAssemblyView();
    ASSERT_TRUE(view);
    EXPECT_TRUE(view->hasVector());
    EXPECT_FALSE(view->hasMatrix());
    EXPECT_EQ(view->numRows(), 3);

    view->beginAssemblyPhase();
    {
        const GlobalIndex dofs[3] = {0, 1, 2};
        const Real vals[3] = {1.0, 2.0, 3.0};
        view->addVectorEntries(dofs, vals, assembly::AddMode::Insert);
    }

    view->addVectorEntry(1, 5.0, assembly::AddMode::Add); // 2 + 5 = 7
    view->addVectorEntry(2, 10.0, assembly::AddMode::Max); // max(3, 10) = 10
    view->addVectorEntry(0, -4.0, assembly::AddMode::Min); // min(1, -4) = -4
    view->finalizeAssembly();

    EXPECT_DOUBLE_EQ(view->getVectorEntry(0), -4.0);
    EXPECT_DOUBLE_EQ(view->getVectorEntry(1), 7.0);
    EXPECT_DOUBLE_EQ(view->getVectorEntry(2), 10.0);

    const GlobalIndex to_zero[2] = {0, 2};
    view->zeroVectorEntries(to_zero);
    EXPECT_DOUBLE_EQ(view->getVectorEntry(0), 0.0);
    EXPECT_DOUBLE_EQ(view->getVectorEntry(2), 0.0);
#endif
}

TEST(EigenBackend, VectorReportsCertifiedOwnedRows)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto vector = factory.createVector(4);
    ASSERT_NE(vector, nullptr);
    EXPECT_EQ(
        vector->ownedGlobalRows(),
        (std::vector<GlobalIndex>{0, 1, 2, 3}));
#endif
}

TEST(EigenBackend, VectorValueRevisionTracksMutations)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    auto v = factory.createVector(3);
    ASSERT_TRUE(v);

    const auto initial_revision = v->valueRevision();
    {
        const auto span = static_cast<const GenericVector&>(*v).localSpan();
        EXPECT_EQ(span.size(), 3u);
    }
    EXPECT_EQ(v->valueRevision(), initial_revision);

    v->set(2.0);
    const auto set_revision = v->valueRevision();
    EXPECT_GT(set_revision, initial_revision);

    auto view = v->createAssemblyView();
    ASSERT_TRUE(view);
    const GlobalIndex dofs[2] = {0, 2};
    const Real vals[2] = {4.0, 6.0};
    view->beginAssemblyPhase();
    view->setVectorEntries(dofs, vals);
    view->finalizeAssembly();
    const auto view_revision = v->valueRevision();
    EXPECT_GT(view_revision, set_revision);

    auto span = v->localSpan();
    span[1] = 8.0;
    EXPECT_GT(v->valueRevision(), view_revision);
#endif
}

#if defined(FE_HAS_EIGEN)
/// A vector whose assembly view is null: every other member is the wrapped vector's.
class NullViewVector final : public GenericVector {
public:
    explicit NullViewVector(std::unique_ptr<GenericVector> inner) : inner_(std::move(inner)) {}
    [[nodiscard]] BackendKind backendKind() const noexcept override { return inner_->backendKind(); }
    [[nodiscard]] GlobalIndex size() const noexcept override { return inner_->size(); }
    [[nodiscard]] std::uint64_t valueRevision() const noexcept override { return inner_->valueRevision(); }
    void markModified() noexcept override { inner_->markModified(); }
    void zero() override { inner_->zero(); }
    void set(Real value) override { inner_->set(value); }
    void add(Real value) override { inner_->add(value); }
    void scale(Real alpha) override { inner_->scale(alpha); }
    void copyFrom(const GenericVector& other) override { inner_->copyFrom(other); }
    [[nodiscard]] Real dot(const GenericVector& other) const override { return inner_->dot(other); }
    [[nodiscard]] Real norm() const override { return inner_->norm(); }
    void updateGhosts() override { inner_->updateGhosts(); }
    [[nodiscard]] std::unique_ptr<assembly::GlobalSystemView> createAssemblyView() override { return nullptr; }
    [[nodiscard]] std::span<Real> localSpan() override { return inner_->localSpan(); }
    [[nodiscard]] std::span<const Real> localSpan() const override
    {
        return static_cast<const GenericVector&>(*inner_).localSpan();
    }
    [[nodiscard]] std::vector<GlobalIndex> ownedGlobalRows() const override { return inner_->ownedGlobalRows(); }

private:
    std::unique_ptr<GenericVector> inner_;
};
#endif

TEST(EigenBackend, ZeroVectorEntriesZeroesTheListedRowsInOnePhase)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    auto v = factory.createVector(4);
    ASSERT_TRUE(v);
    {
        auto span = v->localSpan();
        for (std::size_t i = 0; i < span.size(); ++i) {
            span[i] = static_cast<Real>(i + 1);
        }
    }
    const std::array<GlobalIndex, 2> rows{1, 3};
    zeroVectorEntries(rows, *v, "test view");
    EXPECT_EQ(std::vector<Real>(v->localSpan().begin(), v->localSpan().end()),
              (std::vector<Real>{1.0, 0.0, 3.0, 0.0}));

    // A rank with no rows still begins and finalizes the phase, and writes nothing.
    zeroVectorEntries(std::span<const GlobalIndex>{}, *v, "test view");
    EXPECT_EQ(std::vector<Real>(v->localSpan().begin(), v->localSpan().end()),
              (std::vector<Real>{1.0, 0.0, 3.0, 0.0}));

    NullViewVector null_view(factory.createVector(4));
    try {
        zeroVectorEntries(rows, null_view, "test view");
        ADD_FAILURE() << "a null view was accepted";
    } catch (const InvalidArgumentException& error) {
        EXPECT_NE(std::string(error.what()).find("test view is null"), std::string::npos) << error.what();
    }
#endif
}

TEST(EigenBackend, MatrixMult2x2)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
    auto A = factory.createMatrix(pattern);
    auto x = factory.createVector(2);
    auto y = factory.createVector(2);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        1.0, 3.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto xs = x->localSpan();
    xs[0] = 1.0;
    xs[1] = 2.0;

    A->mult(*x, *y);

    const auto ys = y->localSpan();
    ASSERT_EQ(ys.size(), 2u);
    EXPECT_DOUBLE_EQ(ys[0], 6.0);
    EXPECT_DOUBLE_EQ(ys[1], 7.0);
#endif
}

TEST(EigenBackend, SolveDirect2x2)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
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
    opts.method = SolverMethod::Direct;
    opts.rel_tol = 1e-14;
    opts.abs_tol = 1e-14;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);

    EXPECT_TRUE(rep.converged);
    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-10);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-10);
#endif
}

TEST(EigenBackend, SolveCG2x2)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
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
    opts.method = SolverMethod::CG;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-14;
    opts.max_iter = 100;
    opts.use_initial_guess = false;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);
    EXPECT_GT(rep.iterations, 0);
    EXPECT_EQ(rep.message, "iterative");

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-10);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-10);
#endif
}

TEST(EigenBackend, SolveGMRES2x2)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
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
    opts.rel_tol = 1e-14;
    opts.max_iter = 200;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-10);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-10);
#endif
}

TEST(EigenBackend, SolveFGMRES2x2)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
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
    opts.method = SolverMethod::FGMRES;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-14;
    opts.max_iter = 200;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-10);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-10);
#endif
}

TEST(EigenBackend, SolveBlockSchurFallback2x2)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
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
    opts.method = SolverMethod::BlockSchur;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-14;
    opts.max_iter = 200;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 1.0 / 11.0, 1e-10);
    EXPECT_NEAR(xs[1], 7.0 / 11.0, 1e-10);
#endif
}

TEST(EigenBackend, SolveBiCGSTAB2x2NonSym)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(2);
    auto x = factory.createVector(2);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        2.0, 3.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[2] = {1.0, 2.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    auto xs0 = x->localSpan();
    xs0[0] = 100.0;
    xs0[1] = -100.0;

    SolverOptions opts;
    opts.method = SolverMethod::BiCGSTAB;
    opts.preconditioner = PreconditionerType::Diagonal;
    opts.rel_tol = 1e-14;
    opts.max_iter = 100;
    opts.use_initial_guess = true;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);
    EXPECT_GT(rep.iterations, 0);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 0.1, 1e-10);
    EXPECT_NEAR(xs[1], 0.6, 1e-10);
#endif
}

TEST(EigenBackend, SolveBiCGSTABILU2x2NonSym)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
    auto A = factory.createMatrix(pattern);
    auto b = factory.createVector(2);
    auto x = factory.createVector(2);

    auto viewA = A->createAssemblyView();
    viewA->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        2.0, 3.0};
    viewA->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);
    viewA->finalizeAssembly();
    A->finalizeAssembly();

    auto viewb = b->createAssemblyView();
    viewb->beginAssemblyPhase();
    const Real be[2] = {1.0, 2.0};
    viewb->addVectorEntries(dofs, be, assembly::AddMode::Insert);
    viewb->finalizeAssembly();

    SolverOptions opts;
    opts.method = SolverMethod::BiCGSTAB;
    opts.preconditioner = PreconditionerType::ILU;
    opts.rel_tol = 1e-14;
    opts.max_iter = 100;
    opts.use_initial_guess = false;

    auto solver = factory.createLinearSolver(opts);
    const auto rep = solver->solve(*A, *x, *b);
    EXPECT_TRUE(rep.converged);

    const auto xs = x->localSpan();
    ASSERT_EQ(xs.size(), 2u);
    EXPECT_NEAR(xs[0], 0.1, 1e-10);
    EXPECT_NEAR(xs[1], 0.6, 1e-10);
#endif
}

#if defined(FE_HAS_EIGEN)
TEST(EigenBackend, RejectsMissingNonzerosBeforeApplyingAnElementBlock)
{
    EigenFactory factory;
    auto matrix = factory.createMatrix(make_diag_2x2_pattern());
    auto view = matrix->createAssemblyView();
    const std::array<GlobalIndex, 2> dofs{0, 1};
    const std::array<Real, 4> unsupported{1, 2, 0, 4};
    for (const auto mode : {assembly::AddMode::Add, assembly::AddMode::Insert,
                            assembly::AddMode::Max, assembly::AddMode::Min}) {
        EXPECT_THROW(view->addMatrixEntries(dofs, unsupported, mode), FEException);
        EXPECT_THROW(view->addMatrixEntry(-1, 0, 7, mode), FEException);
        EXPECT_THROW(view->addMatrixEntry(1, 2, -3, mode), FEException);
        EXPECT_DOUBLE_EQ(matrix->getEntry(0, 0), 0);
        EXPECT_DOUBLE_EQ(matrix->getEntry(1, 1), 0);
        EXPECT_NO_THROW(view->addMatrixEntry(0, 1, 0, mode));
    }
    view->addMatrixEntries(dofs, std::array<Real, 4>{1, 0, -0.0, 4});
    EXPECT_DOUBLE_EQ(matrix->getEntry(0, 0), 1);
    EXPECT_DOUBLE_EQ(matrix->getEntry(1, 1), 4);
}

TEST(EigenBackend, ConstraintActivatedAfterSetupNeedsMasterCouplings)
{
    EigenFactory factory;
    sparsity::SparsityPattern original(3, 3);
    original.ensureDiagonal();
    original.addEntry(0, 1);
    original.addEntry(1, 0);
    original.finalize();
    auto matrix = factory.createMatrix(original);
    auto view = matrix->createAssemblyView();

    constraints::AffineConstraints constraints;
    constraints.addLine(1);
    constraints.addEntry(1, 2, 0.5);
    constraints.close();
    assembly::AssemblyConstraintOptions options;
    options.symmetric_elimination = true;
    assembly::AssemblyConstraintDistributor distribute(constraints, options);
    const std::array<GlobalIndex, 2> cell{0, 1};
    const std::array<Real, 4> stiffness{4, 5, 6, 8};
    EXPECT_THROW(distribute.distributeMatrixToGlobal(stiffness, cell, *view), FEException);

    sparsity::SparsityPattern filled(3, 3);
    filled.ensureDiagonal();
    filled.addEntry(0, 2);
    filled.addEntry(2, 0);
    filled.finalize();
    ASSERT_TRUE(matrix->reinitFromPattern(filled));
    distribute.distributeMatrixToGlobal(stiffness, cell, *view);
    // The free block is P^T A P. The distributor inserts a unit diagonal on slave 1.
    const std::array<Real, 9> condensed{4, 0, 2.5, 0, 1, 0, 3, 0, 2};
    for (GlobalIndex i = 0; i < 3; ++i) {
        for (GlobalIndex j = 0; j < 3; ++j) {
            EXPECT_DOUBLE_EQ(matrix->getEntry(i, j), condensed[3 * i + j]);
        }
    }
}

#ifdef _OPENMP
TEST(EigenBackend, ReportsParallelErrorsAtFinalizationAndRecoversOnZero)
{
    EigenFactory factory;
    auto matrix = factory.createMatrix(make_diag_2x2_pattern());
    auto view = matrix->createAssemblyView();
    int worker_exceptions = 0;
#pragma omp parallel num_threads(2) reduction(+:worker_exceptions)
    {
        try {
            view->addMatrixEntry(0, 1, 3);
        } catch (const FEException&) {
            ++worker_exceptions;
        }
    }
    EXPECT_EQ(worker_exceptions, 0);
    EXPECT_THROW(view->finalizeAssembly(), FEException);
    EXPECT_THROW(matrix->finalizeAssembly(), FEException);
    matrix->zero();
    EXPECT_NO_THROW(view->finalizeAssembly());
}
#endif
#endif

TEST(EigenBackend, ZeroRowsSetsDiagonal)
{
#if !defined(FE_HAS_EIGEN)
    GTEST_SKIP() << "FE_HAS_EIGEN not enabled";
#else
    EigenFactory factory;
    const auto pattern = make_2x2_pattern();
    auto A = factory.createMatrix(pattern);
    auto view = A->createAssemblyView();

    view->beginAssemblyPhase();
    const GlobalIndex dofs[2] = {0, 1};
    const Real Ke[4] = {4.0, 1.0,
                        1.0, 3.0};
    view->addMatrixEntries(dofs, Ke, assembly::AddMode::Add);

    const GlobalIndex row_to_zero[1] = {1};
    view->zeroRows(row_to_zero, true);
    view->finalizeAssembly();

    EXPECT_DOUBLE_EQ(view->getMatrixEntry(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(0, 1), 1.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(view->getMatrixEntry(1, 1), 1.0);
#endif
}

} // namespace svmp::FE::backends
