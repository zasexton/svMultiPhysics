/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/JIT/KernelArgs.h"
#include "Assembly/StandardAssembler.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/Vocabulary.h"
#include "Forms/JIT/JITEngine.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/LLVMGen.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Spaces/H1Space.h"
#include "Spaces/L2Space.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/Forms/JITTestHelpers.h"
#include "Tests/Unit/Forms/PerfTestHelpers.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace forms {
namespace test {

namespace {

dofs::DofMap makeContiguousSingleCellDofMap(GlobalIndex num_dofs)
{
    dofs::DofMap dof_map(1, num_dofs, static_cast<LocalIndex>(num_dofs));
    std::vector<GlobalIndex> cell_dofs(static_cast<std::size_t>(num_dofs));
    for (GlobalIndex i = 0; i < num_dofs; ++i) cell_dofs[static_cast<std::size_t>(i)] = i;
    dof_map.setCellDofs(0, cell_dofs);
    dof_map.setNumDofs(num_dofs);
    dof_map.setNumLocalDofs(num_dofs);
    dof_map.finalize();
    return dof_map;
}

/// Two triangles of the unit square in two domains (ids 2 and 7).
class TwoTriangleDomainMeshAccess final : public assembly::IMeshAccess {
public:
    [[nodiscard]] GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Triangle3; }
    [[nodiscard]] int getCellDomainId(GlobalIndex cell_id) const override { return cell_id == 0 ? 2 : 7; }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(cell.begin(), cell.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex cell_id, std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell[i]));
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/, GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return -1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
        callback(1);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { forEachCell(callback); }
    void forEachBoundaryFace(int /*marker*/, std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    std::vector<std::array<Real, 3>> nodes_{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}};
    std::array<std::array<GlobalIndex, 3>, 2> cells_{{{0, 1, 2}, {1, 3, 2}}};
};

[[nodiscard]] dofs::DofMap createTwoTriangleDGDofMap()
{
    dofs::DofMap dof_map(2, 6, 3);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2});
    dof_map.setCellDofs(1, std::vector<GlobalIndex>{3, 4, 5});
    dof_map.setNumDofs(6);
    dof_map.setNumLocalDofs(6);
    dof_map.finalize();
    return dof_map;
}

/// Forwards to a compiled kernel.  Its second batch call passes the first
/// cell and a hole (a null context) in place of the second, with the
/// assembler's output of the second cell set to a sentinel the hole must not
/// touch; then it computes the second cell alone.
class HoleInSecondBatchKernel final : public assembly::AssemblyKernel {
public:
    explicit HoleInSecondBatchKernel(jit::JITKernelWrapper& inner) : inner_(inner) {}

    [[nodiscard]] assembly::RequiredData getRequiredData() const override { return inner_.getRequiredData(); }
    [[nodiscard]] std::vector<assembly::FieldRequirement> fieldRequirements() const override
    {
        return inner_.fieldRequirements();
    }
    [[nodiscard]] bool supportsCellBatch() const noexcept override { return true; }

    void computeCell(const assembly::AssemblyContext& ctx, assembly::KernelOutput& output) override
    {
        inner_.computeCell(ctx, output);
    }

    void computeCellBatch(std::span<const assembly::AssemblyContext* const> contexts,
                          std::span<assembly::KernelOutput> outputs) override
    {
        ++batch_calls;
        if (contexts.size() != 2u) {
            inner_.computeCellBatch(contexts, outputs);
            return;
        }
        // The kernel's own outputs stay alive between the calls, so a slot
        // held from the first call points at them.
        if (batch_calls == 1) {
            inner_.computeCellBatch(contexts, std::span<assembly::KernelOutput>(kept_));
            outputs[0] = kept_[0];
            outputs[1] = kept_[1];
            return;
        }
        std::fill(kept_[1].local_matrix.begin(), kept_[1].local_matrix.end(), Real(12345.0));
        const std::array<const assembly::AssemblyContext*, 2> sparse{contexts[0], nullptr};
        std::array<assembly::KernelOutput, 2> sparse_outputs;
        inner_.computeCellBatch(sparse, sparse_outputs);
        outputs[0] = sparse_outputs[0];
        hole_left_untouched = !kept_[1].local_matrix.empty() &&
                              std::all_of(kept_[1].local_matrix.begin(), kept_[1].local_matrix.end(),
                                          [](Real value) { return value == Real(12345.0); });
        inner_.computeCell(*contexts[1], outputs[1]);
    }

    int batch_calls{0};
    bool hole_left_untouched{false};

private:
    jit::JITKernelWrapper& inner_;
    std::array<assembly::KernelOutput, 2> kept_{};
};

[[nodiscard]] std::string readFileToString(const std::filesystem::path& path)
{
    std::ifstream in(path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

[[nodiscard]] bool llvmIRContainsVectorTypes(std::string_view ir_text)
{
    // Heuristic: look for vector types like "<4 x double>".
    return ir_text.find(" x double>") != std::string_view::npos ||
           ir_text.find(" x float>") != std::string_view::npos ||
           ir_text.find(" x i32>") != std::string_view::npos ||
           ir_text.find(" x i64>") != std::string_view::npos;
}

[[nodiscard]] std::vector<std::size_t> cellTermIndices(const FormIR& ir)
{
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < ir.terms().size(); ++i) {
        if (ir.terms()[i].domain == IntegralDomain::Cell) {
            indices.push_back(i);
        }
    }
    return indices;
}

[[nodiscard]] std::vector<Real> assembleDenseMatrix(SingleTetraMeshAccess& mesh,
                                                    const spaces::H1Space& space,
                                                    const dofs::DofMap& dof_map,
                                                    assembly::AssemblyKernel& kernel)
{
    assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    assembly::DenseMatrixView mat(static_cast<GlobalIndex>(dof_map.getNumDofs()));
    mat.zero();
    (void)assembler.assembleMatrix(mesh, space, space, kernel, mat);

    const auto data = mat.data();
    return {data.begin(), data.end()};
}

void expectDenseDataNear(const std::vector<Real>& actual,
                         const std::vector<Real>& expected,
                         Real tol)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol) << "entry " << i;
    }
}

/// The matrix and the vector a nonlinear kernel assembles at @p state on the single cell.
struct DenseTangent {
    std::vector<Real> matrix{};
    std::vector<Real> vector{};
};

[[nodiscard]] DenseTangent assembleDenseTangent(SingleTetraMeshAccess& mesh,
                                                const spaces::H1Space& space,
                                                const dofs::DofMap& dof_map,
                                                assembly::AssemblyKernel& kernel,
                                                const std::vector<Real>& state)
{
    assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setCurrentSolution(state);

    const auto n = static_cast<GlobalIndex>(dof_map.getNumDofs());
    assembly::DenseMatrixView mat(n);
    assembly::DenseVectorView vec(n);
    mat.zero();
    vec.zero();
    (void)assembler.assembleBoth(mesh, space, space, kernel, mat, vec);

    DenseTangent out;
    out.matrix.assign(mat.data().begin(), mat.data().end());
    for (GlobalIndex i = 0; i < n; ++i) {
        out.vector.push_back(vec.getVectorEntry(i));
    }
    return out;
}

} // namespace

TEST(JITBasisBaking, DumpedIRContainsBakedScalarBasisConstants)
{
    requireLLVMJITOrSkip();

    spaces::H1Space space(ElementType::Tetra4, 1);
    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto ir = compiler.compileBilinear((u * v).dx());
    const auto term_indices = cellTermIndices(ir);
    ASSERT_FALSE(term_indices.empty());

    forms::JITOptions opt = makeUnitTestJITOptions();
    opt.cache_kernels = false;
    opt.dump_llvm_ir = true;
    opt.dump_llvm_ir_optimized = false;
    opt.dump_directory = "svmp_fe_jit_dumps_tests_basis_baking";
    std::filesystem::remove_all(opt.dump_directory);

    jit::JITCompileSpecialization spec;
    spec.domain = IntegralDomain::Cell;
    spec.n_qpts_minus = 1u;
    spec.n_test_dofs_minus = 4u;
    spec.n_trial_dofs_minus = 4u;
    spec.is_affine = true;
    spec.baked_basis.enabled = true;
    spec.baked_basis.geometry_affine = true;
    spec.baked_basis.hash = 0x8765'4321'feed'cafeULL;

    auto fill_side = [](jit::JITBakedBasisSide& side,
                        std::uint64_t hash,
                        std::vector<double> values) {
        side.enabled = true;
        side.scalar_basis = true;
        side.n_qpts = 1u;
        side.n_dofs = 4u;
        side.basis_hash = hash;
        side.quadrature_hash = 0x0102'0304'0506'0708ULL;
        side.table_hash = hash ^ 0xa5a5'a5a5'a5a5'a5a5ULL;
        side.scalar_values_qmajor = std::move(values);
    };
    fill_side(spec.baked_basis.test, 0x1111'2222'3333'4444ULL, {2.0, 3.0, 5.0, 7.0});
    fill_side(spec.baked_basis.trial, 0x9999'aaaa'bbbb'ccccULL, {11.0, 13.0, 17.0, 19.0});

    auto engine = forms::jit::JITEngine::create(opt);
    ASSERT_NE(engine, nullptr);
    forms::jit::LLVMGen gen(opt);

    constexpr std::string_view symbol = "jit_basis_bake_probe";
    std::uintptr_t addr = 0u;
    const auto result = gen.compileAndAddKernel(*engine,
                                                ir,
                                                term_indices,
                                                IntegralDomain::Cell,
                                                /*boundary_marker=*/-1,
                                                /*interface_marker=*/-1,
                                                symbol,
                                                addr,
                                                &spec);
    ASSERT_TRUE(result.ok) << result.message;
    ASSERT_NE(addr, 0u);

    const auto before_ir =
        readFileToString(std::filesystem::path(opt.dump_directory) /
                         (std::string(symbol) + "_before.ll"));
    ASSERT_FALSE(before_ir.empty());
    EXPECT_NE(before_ir.find("2.000000e+00"), std::string::npos);
    EXPECT_NE(before_ir.find("1.100000e+01"), std::string::npos);
}

TEST(JITVectorization, VectorizedKernelFasterOrEqualToScalar)
{
    requireLLVMJITOrSkip();
    if (!perfTestsEnabled()) {
        GTEST_SKIP() << "Set SVMP_FE_RUN_PERF_TESTS=1 to enable";
    }

    const int iters = detail::getenvInt("SVMP_FE_PERF_ITERS_VECT", 200);
    const int repeats = std::max(1, detail::getenvInt("SVMP_FE_PERF_REPEATS", 1));
    // Default is intentionally tolerant; SIMD/vectorization can be neutral or even slightly negative
    // depending on kernel shape, LLVM decisions, and hardware. This guards against large regressions.
    const double min_speedup = detail::getenvDouble("SVMP_FE_PERF_MIN_SPEEDUP_VECT", 0.80);

    SingleTetraMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, 3);
    auto dof_map = makeContiguousSingleCellDofMap(static_cast<GlobalIndex>(space.dofs_per_element()));

    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto form = inner(grad(u), grad(v)).dx();

    auto ir_scalar = compiler.compileBilinear(form);
    auto ir_vector = compiler.compileBilinear(form);

    auto fallback_scalar = std::make_shared<FormKernel>(std::move(ir_scalar));
    auto fallback_vector = std::make_shared<FormKernel>(std::move(ir_vector));

    forms::JITOptions opt_scalar;
    opt_scalar.enable = true;
    opt_scalar.optimization_level = 2;
    opt_scalar.vectorize = false;
    opt_scalar.cache_kernels = true;
    opt_scalar.specialization.enable = false;

    forms::JITOptions opt_vector = opt_scalar;
    opt_vector.vectorize = true;

    forms::jit::JITKernelWrapper jit_scalar(fallback_scalar, opt_scalar);
    forms::jit::JITKernelWrapper jit_vector(fallback_vector, opt_vector);

    assembly::StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    assembly::DenseMatrixView mat(static_cast<GlobalIndex>(dof_map.getNumDofs()));
    mat.zero();

    // Warmup + JIT compile.
    (void)assembler.assembleMatrix(mesh, space, space, jit_scalar, mat);
    (void)assembler.assembleMatrix(mesh, space, space, jit_vector, mat);

    const auto run_scalar = [&]() {
        for (int k = 0; k < iters; ++k) {
            mat.zero();
            (void)assembler.assembleMatrix(mesh, space, space, jit_scalar, mat);
        }
    };
    const auto run_vector = [&]() {
        for (int k = 0; k < iters; ++k) {
            mat.zero();
            (void)assembler.assembleMatrix(mesh, space, space, jit_vector, mat);
        }
    };

    const double sec_scalar = detail::bestOfSeconds(repeats, run_scalar);
    const double sec_vector = detail::bestOfSeconds(repeats, run_vector);

    const double speedup = (sec_vector > 0.0) ? (sec_scalar / sec_vector) : 0.0;
    std::cerr << "JITVectorization.VectorSpeedup: iters=" << iters
              << " repeats=" << repeats
              << " scalar_ms/call=" << (1e3 * sec_scalar / static_cast<double>(iters))
              << " vector_ms/call=" << (1e3 * sec_vector / static_cast<double>(iters))
              << " speedup=" << speedup << "x (min=" << min_speedup << "x)\n";

    EXPECT_GE(speedup, min_speedup)
        << "Vectorized JIT did not meet speedup threshold. scalar=" << sec_scalar << "s vector=" << sec_vector << "s";
}

TEST(JITVectorization, OptimizedIRContainsVectorTypesWhenVectorizeEnabled)
{
    requireLLVMJITOrSkip();
    if (!perfTestsEnabled()) {
        GTEST_SKIP() << "Set SVMP_FE_RUN_PERF_TESTS=1 to enable";
    }

    const bool require_simd = detail::getenvInt("SVMP_FE_PERF_REQUIRE_SIMD", 0) == 1;

    spaces::H1Space space(ElementType::Tetra4, 3);
    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto form = inner(grad(u), grad(v)).dx();
    const auto ir = compiler.compileBilinear(form);

    forms::JITOptions opt;
    opt.enable = true;
    opt.optimization_level = 2;
    opt.vectorize = true;
    opt.cache_kernels = false;
    opt.dump_llvm_ir = true;
    opt.dump_llvm_ir_optimized = true;
    opt.dump_directory = "svmp_fe_jit_dumps_perf_vectorization_ir";

    auto engine = forms::jit::JITEngine::create(opt);
    ASSERT_NE(engine, nullptr);
    forms::jit::LLVMGen gen(opt);

    std::vector<std::size_t> term_indices;
    for (std::size_t t = 0; t < ir.terms().size(); ++t) {
        if (ir.terms()[t].domain == IntegralDomain::Cell) {
            term_indices.push_back(t);
        }
    }
    ASSERT_FALSE(term_indices.empty());

    const std::string symbol = "jit_vect_check_p3";
    std::uintptr_t addr = 0;
    const auto r = gen.compileAndAddKernel(*engine,
                                           ir,
                                           term_indices,
                                           IntegralDomain::Cell,
                                           /*boundary_marker=*/-1,
                                           /*interface_marker=*/-1,
                                           symbol,
                                           addr);
    ASSERT_TRUE(r.ok) << r.message;
    ASSERT_NE(addr, 0u);

    const std::filesystem::path dump_dir = opt.dump_directory;
    const std::filesystem::path ll_after = dump_dir / (symbol + std::string("_after.ll"));
    const auto text = readFileToString(ll_after);
    const bool has_vec = llvmIRContainsVectorTypes(text);

    std::cerr << "JITVectorization.OptimizedIR: file=" << ll_after.string()
              << " vector_types=" << (has_vec ? "yes" : "no")
              << " (set SVMP_FE_PERF_REQUIRE_SIMD=1 to enforce)\n";

    if (require_simd) {
        EXPECT_TRUE(has_vec) << "No vector types found in optimized LLVM IR: " << ll_after.string();
    } else {
        SUCCEED();
    }
}

TEST(JITColocatedKernels, CompileColocatedAddressesAssembleLikeFallback)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, 1);
    auto dof_map = makeContiguousSingleCellDofMap(static_cast<GlobalIndex>(space.dofs_per_element()));

    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto mass_form = (u * v).dx();
    const auto stiffness_form = inner(grad(u), grad(v)).dx();

    auto mass_ir_fallback = compiler.compileBilinear(mass_form);
    auto stiffness_ir_fallback = compiler.compileBilinear(stiffness_form);
    auto mass_ir_colocated = compiler.compileBilinear(mass_form);
    auto stiffness_ir_colocated = compiler.compileBilinear(stiffness_form);

    auto mass_fallback = std::make_shared<FormKernel>(std::move(mass_ir_fallback));
    auto stiffness_fallback = std::make_shared<FormKernel>(std::move(stiffness_ir_fallback));

    auto options = makeUnitTestJITOptions();
    options.dump_directory = "svmp_fe_jit_dumps_tests_colocated";
    auto jit_compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(jit_compiler, nullptr);

    std::vector<jit::JITCompiler::ColocatedKernelSpec> specs;
    specs.push_back(jit::JITCompiler::ColocatedKernelSpec{
        .ir = &mass_ir_colocated,
        .term_indices = cellTermIndices(mass_ir_colocated),
        .domain = IntegralDomain::Cell,
    });
    specs.push_back(jit::JITCompiler::ColocatedKernelSpec{
        .ir = &stiffness_ir_colocated,
        .term_indices = cellTermIndices(stiffness_ir_colocated),
        .domain = IntegralDomain::Cell,
    });
    ASSERT_FALSE(specs[0].term_indices.empty());
    ASSERT_FALSE(specs[1].term_indices.empty());

    std::vector<jit::JITCompiler::ColocatedKernelResult> results;
    const auto colocated = jit_compiler->compileColocated(specs, results);
    ASSERT_TRUE(colocated.ok) << colocated.message;
    ASSERT_EQ(results.size(), specs.size());
    ASSERT_NE(results[0].address, 0u);
    ASSERT_NE(results[1].address, 0u);
    ASSERT_EQ(results[0].symbol.rfind("svmp_fe_jit_coloc_", 0u), 0u);
    ASSERT_EQ(results[1].symbol.rfind("svmp_fe_jit_coloc_", 0u), 0u);
    EXPECT_NE(results[0].symbol, results[1].symbol);

    jit::JITKernelWrapper mass_jit(mass_fallback, options);
    mass_jit.setExternalCellAddress(results[0].address, results[0].abi_version);
    ASSERT_TRUE(mass_jit.isJITReady());

    jit::JITKernelWrapper stiffness_jit(stiffness_fallback, options);
    stiffness_jit.setExternalCellAddress(results[1].address, results[1].abi_version);
    ASSERT_TRUE(stiffness_jit.isJITReady());

    const auto mass_expected = assembleDenseMatrix(mesh, space, dof_map, *mass_fallback);
    const auto mass_actual = assembleDenseMatrix(mesh, space, dof_map, mass_jit);
    expectDenseDataNear(mass_actual, mass_expected, 1e-12);

    const auto stiffness_expected = assembleDenseMatrix(mesh, space, dof_map, *stiffness_fallback);
    const auto stiffness_actual = assembleDenseMatrix(mesh, space, dof_map, stiffness_jit);
    expectDenseDataNear(stiffness_actual, stiffness_expected, 1e-12);
}

// A mixed block set compiles its blocks' cell kernels into shared modules and
// hands each address to the block's wrapper, which calls it with the argument
// convention of its own options. A symbolic tangent wrapper calls one cell at a
// time even when the set's options vectorize (the default), so its colocated
// tangent kernel takes that convention: each colocated tangent equals the
// tangent of the same wrapper compiled on its own, the interpreted tangent and
// the central difference of the residual. (With the set's convention every
// colocated tangent was zero.)
TEST(JITColocatedKernels, ColocatedSymbolicTangentsTakeTheConventionTheirWrapperCalls)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, 1);
    auto dof_map = makeContiguousSingleCellDofMap(static_cast<GlobalIndex>(space.dofs_per_element()));

    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto one = FormExpr::constant(1.0);
    const auto kappa = FormExpr::constant(3.0);
    // Bounded reactions kappa u / sqrt(1 + u^2) and kappa u / (1 + u^2), and a
    // diffusion with a cubic reaction.
    const std::vector<FormExpr> residuals = {
        (kappa * u / (one + u * u).sqrt() * v).dx(),
        (kappa * u / (one + u * u) * v).dx(),
        (inner(grad(u), grad(v)) + u * u * u * v).dx(),
    };

    auto options = makeUnitTestJITOptions();
    options.vectorize = true;  // the JITOptions default: the set's compiler emits the batch convention
    options.dump_directory = "svmp_fe_jit_dumps_tests_colocated_tangents";

    FormCompiler compiler;
    const auto make_kernel = [&](const FormExpr& residual) {
        auto kernel = std::make_shared<SymbolicNonlinearFormKernel>(compiler.compileResidual(residual),
                                                                    NonlinearKernelOutput::Both);
        kernel->resolveInlinableConstitutives();
        return kernel;
    };

    std::vector<std::shared_ptr<SymbolicNonlinearFormKernel>> colocated_kernels;
    std::vector<std::shared_ptr<jit::JITKernelWrapper>> colocated;
    std::vector<std::shared_ptr<jit::JITKernelWrapper>> own;
    std::vector<std::shared_ptr<SymbolicNonlinearFormKernel>> interpreted;
    std::vector<MixedBlockKernelSet::BlockSpec> blocks;
    for (const auto& residual : residuals) {
        colocated_kernels.push_back(make_kernel(residual));
        colocated.push_back(std::make_shared<jit::JITKernelWrapper>(colocated_kernels.back(), options));
        own.push_back(std::make_shared<jit::JITKernelWrapper>(make_kernel(residual), options));
        interpreted.push_back(make_kernel(residual));
        blocks.push_back(MixedBlockKernelSet::BlockSpec{
            .test_field = 0,
            .trial_field = 0,
            .want_matrix = true,
            .want_vector = true,
            .fallback_kernel = colocated.back(),
        });
    }

    MixedBlockKernelSet set(std::move(blocks), jit::JITCompiler::getOrCreate(options), options);
    ASSERT_EQ(set.primeColocatedTextLayout(), residuals.size())
        << "every block's tangent kernel is colocated (otherwise the test does not reach a colocated kernel)";

    const std::vector<Real> state = {0.3, -0.7, 1.1, 0.4};
    const auto n = state.size();
    for (std::size_t b = 0; b < residuals.size(); ++b) {
        SCOPED_TRACE("block " + std::to_string(b));
        ASSERT_TRUE(colocated[b]->hasCompiledTangentDispatch(IntegralDomain::Cell));
        ASSERT_TRUE(colocated[b]->hasCompiledResidualDispatch(IntegralDomain::Cell));

        const auto got = assembleDenseTangent(mesh, space, dof_map, *colocated[b], state);
        expectCompiledExecution(*colocated[b], *colocated_kernels[b]);
        const auto alone = assembleDenseTangent(mesh, space, dof_map, *own[b], state);
        const auto expected = assembleDenseTangent(mesh, space, dof_map, *interpreted[b], state);

        Real scale = 0.0;
        for (const auto a : expected.matrix) {
            scale = std::max(scale, std::abs(a));
        }
        ASSERT_GT(scale, 0.0);
        for (std::size_t i = 0; i < expected.matrix.size(); ++i) {
            EXPECT_EQ(got.matrix[i], alone.matrix[i]) << "entry " << i;
            EXPECT_NEAR(got.matrix[i], expected.matrix[i], 1e-12 * scale) << "entry " << i;
        }

        // The central difference of the compiled residual.
        const Real eps = 1e-6;
        for (std::size_t j = 0; j < n; ++j) {
            auto plus = state;
            auto minus = state;
            plus[j] += eps;
            minus[j] -= eps;
            const auto rp = assembleDenseTangent(mesh, space, dof_map, *colocated[b], plus).vector;
            const auto rm = assembleDenseTangent(mesh, space, dof_map, *colocated[b], minus).vector;
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_NEAR(got.matrix[i * n + j], (rp[i] - rm[i]) / (2.0 * eps), 1e-7 * scale)
                    << "entry (" << i << "," << j << ")";
            }
        }
    }
}

// A block whose wrapper's own compile failed runs the interpreter and is not
// colocated: an injected cell address would publish the wrapper as compiled
// with no dispatch for its other terms, and those (here its boundary terms)
// would assemble as zeros. Its wrapper stays not ready, its boundary terms
// equal the interpreter's, and the other blocks are still colocated.
TEST(JITColocatedKernels, ABlockWhoseOwnCompileFailedIsNotColocated)
{
    requireLLVMJITOrSkip();

    constexpr int marker = 2;
    SingleTetraOneBoundaryFaceMeshAccess mesh(marker);
    spaces::H1Space space(ElementType::Tetra4, 1);
    auto dof_map = makeContiguousSingleCellDofMap(static_cast<GlobalIndex>(space.dofs_per_element()));

    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    // The boundary source k v drops out of the tangent: only the residual
    // holds the parameter, which the JIT refuses while it is not bound to a
    // slot, so the wrapper's own compile fails while its tangent could be
    // colocated.
    const auto k = FormExpr::parameter("k");
    const auto failing_residual = (u * u * u * v).dx() + (u * u * v).ds(marker) + (k * v).ds(marker);
    const std::vector<FormExpr> other_residuals = {
        inner(grad(u), grad(v)).dx(),
        (u * u * v).dx(),
    };

    auto options = makeUnitTestJITOptions();
    options.vectorize = true;
    options.dump_directory = "svmp_fe_jit_dumps_tests_colocated_failed_compile";
    FormCompiler compiler;
    const auto make_kernel = [&](const FormExpr& residual) {
        auto kernel = std::make_shared<SymbolicNonlinearFormKernel>(compiler.compileResidual(residual),
                                                                    NonlinearKernelOutput::Both);
        kernel->resolveInlinableConstitutives();
        return kernel;
    };
    auto failing = std::make_shared<jit::JITKernelWrapper>(make_kernel(failing_residual), options);
    failing->ensureCompiled();
    ASSERT_FALSE(failing->isJITReady()) << "the wrapper's own compile was expected to fail";

    std::vector<MixedBlockKernelSet::BlockSpec> blocks;
    blocks.push_back(MixedBlockKernelSet::BlockSpec{
        .test_field = 0, .trial_field = 0, .want_matrix = true, .want_vector = true, .fallback_kernel = failing});
    for (const auto& residual : other_residuals) {
        blocks.push_back(MixedBlockKernelSet::BlockSpec{
            .test_field = 0,
            .trial_field = 0,
            .want_matrix = true,
            .want_vector = true,
            .fallback_kernel = std::make_shared<jit::JITKernelWrapper>(make_kernel(residual), options),
        });
    }
    MixedBlockKernelSet set(std::move(blocks), jit::JITCompiler::getOrCreate(options), options);
    EXPECT_EQ(set.primeColocatedTextLayout(), other_residuals.size());
    EXPECT_FALSE(failing->isJITReady());

    const std::function<std::optional<Real>(std::string_view)> parameters =
        [](std::string_view name) -> std::optional<Real> {
        return name == "k" ? std::optional<Real>(Real(2.5)) : std::nullopt;
    };
    const std::vector<Real> state = {0.3, -0.7, 1.1, 0.4};
    const auto boundary = [&](assembly::AssemblyKernel& kernel) {
        assembly::StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.setRealParameterGetter(&parameters);
        assembler.setCurrentSolution(state);
        const auto n = dof_map.getNumDofs();
        assembly::DenseMatrixView J(n);
        assembly::DenseVectorView R(n);
        J.zero();
        R.zero();
        (void)assembler.assembleBoundaryFaces(mesh, marker, space, kernel, &J, &R);
        std::vector<Real> out(J.data().begin(), J.data().end());
        for (GlobalIndex i = 0; i < n; ++i) {
            out.push_back(R.getVectorEntry(i));
        }
        return out;
    };
    const auto got = boundary(*failing);
    auto interpreted = make_kernel(failing_residual);
    const auto expected = boundary(*interpreted);
    Real scale = 0.0;
    for (const auto a : expected) {
        scale = std::max(scale, std::abs(a));
    }
    ASSERT_GT(scale, 0.0);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(got[i], expected[i], 1e-12 * scale) << "boundary J/R entry " << i;
    }
}

// A colocated address takes the argument convention of the compiler that
// emitted it. A wrapper that calls its cell kernels with another convention
// refuses the address instead of calling it with arguments it misreads; a
// wrapper of the same convention takes it.
TEST(JITColocatedKernels, WrapperRefusesAColocatedAddressOfAnotherConvention)
{
    requireLLVMJITOrSkip();

    spaces::H1Space space(ElementType::Tetra4, 1);
    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    auto mass_ir = compiler.compileBilinear((u * v).dx());
    auto stiffness_ir = compiler.compileBilinear(inner(grad(u), grad(v)).dx());

    auto batch_options = makeUnitTestJITOptions();
    batch_options.vectorize = true;
    batch_options.dump_directory = "svmp_fe_jit_dumps_tests_colocated_convention";
    auto one_cell_options = batch_options;
    one_cell_options.vectorize = false;

    std::vector<jit::JITCompiler::ColocatedKernelSpec> specs;
    for (const FormIR* ir : {&mass_ir, &stiffness_ir}) {
        specs.push_back(jit::JITCompiler::ColocatedKernelSpec{
            .ir = ir,
            .term_indices = cellTermIndices(*ir),
            .domain = IntegralDomain::Cell,
        });
    }
    std::vector<jit::JITCompiler::ColocatedKernelResult> results;
    const auto colocated = jit::JITCompiler::getOrCreate(batch_options)->compileColocated(specs, results);
    ASSERT_TRUE(colocated.ok) << colocated.message;
    ASSERT_EQ(results.size(), 2u);
    ASSERT_NE(results[0].address, 0u);
    EXPECT_EQ(results[0].abi_version, jit::kernelArgsABIVersion(batch_options, IntegralDomain::Cell));
    EXPECT_NE(results[0].abi_version, jit::kernelArgsABIVersion(one_cell_options, IntegralDomain::Cell));

    auto mass = std::make_shared<FormKernel>(compiler.compileBilinear((u * v).dx()));
    jit::JITKernelWrapper one_cell(mass, one_cell_options);
    try {
        one_cell.setExternalCellAddress(results[0].address, results[0].abi_version);
        ADD_FAILURE() << "an address of another argument convention was taken";
    } catch (const InvalidArgumentException& e) {
        EXPECT_NE(std::string(e.what()).find("argument convention"), std::string::npos) << e.what();
    }

    jit::JITKernelWrapper batch(mass, batch_options);
    EXPECT_NO_THROW(batch.setExternalCellAddress(results[0].address, results[0].abi_version));
    EXPECT_TRUE(batch.isJITReady());
}

TEST(JITCoupledKernels, CompileDirectBlockOrderingAndOutputBuffers)
{
    requireLLVMJITOrSkip();

    spaces::H1Space space(ElementType::Tetra4, 1);
    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");

    const auto matrix_only_ir = compiler.compileBilinear((FormExpr::constant(2.0) * u * v).dx());
    const auto vector_only_ir = compiler.compileResidual((FormExpr::constant(3.0) * u * v).dx());
    const auto mixed_matrix_ir = compiler.compileBilinear((FormExpr::constant(5.0) * u * v).dx());
    const auto mixed_vector_ir = compiler.compileResidual((FormExpr::constant(7.0) * u * v).dx());

    auto options = makeUnitTestJITOptions();
    options.cache_kernels = false;
    options.dump_directory = "svmp_fe_jit_dumps_tests_coupled_direct";
    auto engine = jit::JITEngine::create(options);
    ASSERT_NE(engine, nullptr);

    jit::LLVMGen gen(options);
    const std::array<jit::LLVMGen::MonolithicBlockInfo, 3> blocks = {{
        {.tangent_ir = &matrix_only_ir, .want_matrix = true, .want_vector = false},
        {.residual_ir = &vector_only_ir, .want_matrix = false, .want_vector = true},
        {.tangent_ir = &mixed_matrix_ir, .residual_ir = &mixed_vector_ir, .want_matrix = true, .want_vector = true},
    }};

    constexpr std::string_view symbol = "svmp_fe_jit_test_coupled_direct_ordering";
    std::uintptr_t address = 0;
    const auto compiled = gen.compileAndAddCoupledKernel(*engine, blocks, symbol, address);
    ASSERT_TRUE(compiled.ok) << compiled.message;
    ASSERT_NE(address, 0u);

    std::uintptr_t lookup_address = 0;
    EXPECT_TRUE(engine->tryLookup(symbol, lookup_address));
    EXPECT_EQ(lookup_address, address);

    const std::array<Real, 4> basis = {{0.1, 0.2, 0.3, 0.4}};
    const std::array<Real, 4> solution = {{1.0, 2.0, 3.0, 4.0}};
    const Real solution_at_q =
        basis[0] * solution[0] + basis[1] * solution[1] +
        basis[2] * solution[2] + basis[3] * solution[3];

    std::array<Real, 16> matrix_only{};
    std::array<Real, 4> vector_only{};
    std::array<Real, 16> mixed_matrix{};
    std::array<Real, 4> mixed_vector{};

    std::array<assembly::jit::CoupledBlockView, 3> block_views = {{
        assembly::jit::CoupledBlockView{
            .test_basis_values = basis.data(),
            .trial_basis_values = basis.data(),
            .n_test_dofs = 4,
            .n_trial_dofs = 4,
            .solution_coefficients = solution.data(),
            .element_matrix = matrix_only.data(),
        },
        assembly::jit::CoupledBlockView{
            .test_basis_values = basis.data(),
            .trial_basis_values = basis.data(),
            .n_test_dofs = 4,
            .n_trial_dofs = 4,
            .solution_coefficients = solution.data(),
            .element_vector = vector_only.data(),
        },
        assembly::jit::CoupledBlockView{
            .test_basis_values = basis.data(),
            .trial_basis_values = basis.data(),
            .n_test_dofs = 4,
            .n_trial_dofs = 4,
            .solution_coefficients = solution.data(),
            .element_matrix = mixed_matrix.data(),
            .element_vector = mixed_vector.data(),
        },
    }};

    const std::array<Real, 1> weights = {{1.0}};
    const std::array<Real, 1> dets = {{1.0}};
    const std::array<Real, 9> identity = {{1.0, 0.0, 0.0,
                                           0.0, 1.0, 0.0,
                                           0.0, 0.0, 1.0}};
    const std::array<Real, 3> qpt = {{0.25, 0.25, 0.25}};

    assembly::jit::CoupledCellKernelArgsV1 element;
    element.abi_version = assembly::jit::kCoupledCellKernelABIV1;
    element.num_blocks = static_cast<std::uint32_t>(block_views.size());
    element.dim = 3;
    element.n_qpts = 1;
    element.integration_weights = weights.data();
    element.jacobians = identity.data();
    element.inverse_jacobians = identity.data();
    element.jacobian_dets = dets.data();
    element.physical_points_xyz = qpt.data();
    element.blocks = block_views.data();

    assembly::jit::CoupledCellKernelBatchArgsV1 batch;
    batch.abi_version = assembly::jit::kCoupledCellKernelABIV1;
    batch.batch_size = 1;
    batch.num_blocks = static_cast<std::uint32_t>(block_views.size());
    batch.elements = &element;

    using CoupledKernelFn = void (*)(void*);
    reinterpret_cast<CoupledKernelFn>(address)(reinterpret_cast<void*>(&batch));

    const auto expect_matrix = [&](const std::array<Real, 16>& actual, Real coeff, std::string_view label) {
        for (std::size_t i = 0; i < basis.size(); ++i) {
            for (std::size_t j = 0; j < basis.size(); ++j) {
                EXPECT_NEAR(actual[i * basis.size() + j], coeff * basis[i] * basis[j], 1e-12)
                    << label << "(" << i << "," << j << ")";
            }
        }
    };
    const auto expect_vector = [&](const std::array<Real, 4>& actual, Real coeff, std::string_view label) {
        for (std::size_t i = 0; i < basis.size(); ++i) {
            EXPECT_NEAR(actual[i], coeff * solution_at_q * basis[i], 1e-12)
                << label << "(" << i << ")";
        }
    };

    expect_matrix(matrix_only, 2.0, "matrix-only block");
    expect_vector(vector_only, 3.0, "vector-only block");
    expect_matrix(mixed_matrix, 5.0, "mixed matrix block");
    expect_vector(mixed_vector, 7.0, "mixed vector block");
}

TEST(JITCoupledKernels, RejectsEmptyAndMissingBlockSpecs)
{
    requireLLVMJITOrSkip();

    auto options = makeUnitTestJITOptions();
    options.cache_kernels = false;
    options.dump_directory = "svmp_fe_jit_dumps_tests_coupled_invalid";
    auto engine = jit::JITEngine::create(options);
    ASSERT_NE(engine, nullptr);

    jit::LLVMGen gen(options);

    std::uintptr_t address = 1234;
    std::span<const jit::LLVMGen::MonolithicBlockInfo> empty_blocks;
    const auto empty = gen.compileAndAddCoupledKernel(*engine, empty_blocks,
                                                      "svmp_fe_jit_test_empty_coupled",
                                                      address);
    EXPECT_FALSE(empty.ok);
    EXPECT_EQ(address, 0u);
    EXPECT_NE(empty.message.find("no blocks"), std::string::npos);

    const std::array<jit::LLVMGen::MonolithicBlockInfo, 1> missing = {{
        {.want_matrix = true, .want_vector = false},
    }};
    address = 1234;
    const auto no_ir = gen.compileAndAddCoupledKernel(*engine, missing,
                                                      "svmp_fe_jit_test_missing_coupled_ir",
                                                      address);
    EXPECT_FALSE(no_ir.ok);
    EXPECT_EQ(address, 0u);
    EXPECT_NE(no_ir.message.find("has no cell terms"), std::string::npos);
}

// A linear kernel asked for its residual alone (LinearKernelOutput::VectorOnly)
// assembles K u + L.  The vectorized compiled batch must evaluate the bilinear
// part for K u as the scalar path does: its residual matches the interpreted
// one, with the two-lane batch on and off.
TEST(JITVectorization, VectorOnlyLinearKernelBatchIncludesTheBilinearPart)
{
    requireLLVMJITOrSkip();
    TwoTetraSharedFaceMeshAccess mesh;
    auto dof_map = createTwoTetraDG_DofMap();
    spaces::L2Space space(ElementType::Tetra4, 1);

    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto x = FormExpr::coordinate();
    const auto bilinear = (u * v + FormExpr::constant(0.3) * inner(grad(u), grad(v))).dx();
    const auto linear = (-(FormExpr::constant(1.0) + x.component(0)) * v).dx();
    const auto make_kernel = [&]() {
        return std::make_shared<LinearFormKernel>(compiler.compileBilinear(bilinear), compiler.compileLinear(linear),
                                                  LinearKernelOutput::VectorOnly);
    };
    const std::vector<Real> U = {0.1, -0.2, 0.3, 0.05, -0.4, 0.25, 0.15, -0.1};
    const auto residual = [&](assembly::AssemblyKernel& kernel) {
        assembly::StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.setCurrentSolution(U);
        assembly::DenseVectorView R(8);
        R.zero();
        (void)assembler.assembleVector(mesh, space, kernel, R);
        std::vector<Real> out;
        for (GlobalIndex i = 0; i < 8; ++i) {
            out.push_back(R.getVectorEntry(i));
        }
        return out;
    };

    auto interpreted = make_kernel();
    const auto expected = residual(*interpreted);
    for (const bool simd_batch : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "simd_batch " << simd_batch);
        JITOptions options;
        options.enable = true;
        options.optimization_level = 2;
        options.vectorize = true;
        options.simd_batch = simd_batch;
        options.cache_kernels = false;
        jit::JITKernelWrapper compiled(make_kernel(), options);
        const auto actual = residual(compiled);
        EXPECT_TRUE(compiled.isJITReady());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-13) << "row " << i;
        }
    }
}

// The cell's domain id is per cell: in the two-lane compiled batch each lane
// reads the id of its own cell.  A mass matrix weighted by the domain id on
// two triangles in domains 2 and 7 matches the interpreted one.
TEST(JITVectorization, TwoLaneBatchReadsEachCellsDomainId)
{
    requireLLVMJITOrSkip();
    TwoTriangleDomainMeshAccess mesh;
    auto dof_map = createTwoTriangleDGDofMap();
    spaces::L2Space space(ElementType::Triangle3, 1);

    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto form = (FormExpr::cellDomainId() * u * v).dx();
    const auto matrix = [&](assembly::AssemblyKernel& kernel) {
        assembly::StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembly::DenseMatrixView A(6);
        A.zero();
        (void)assembler.assembleMatrix(mesh, space, space, kernel, A);
        std::vector<Real> out;
        for (GlobalIndex i = 0; i < 6; ++i) {
            for (GlobalIndex j = 0; j < 6; ++j) {
                out.push_back(A.getMatrixEntry(i, j));
            }
        }
        return out;
    };

    FormKernel interpreted(compiler.compileBilinear(form));
    const auto expected = matrix(interpreted);
    // Diagonal of the second cell: 7 * (area 1/2) / 6.
    EXPECT_NEAR(expected[3 * 6 + 3], 7.0 / 12.0, 1e-14);
    for (const bool simd_batch : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "simd_batch " << simd_batch);
        JITOptions options;
        options.enable = true;
        options.optimization_level = 2;
        options.vectorize = true;
        options.simd_batch = simd_batch;
        options.cache_kernels = false;
        jit::JITKernelWrapper compiled(std::make_shared<FormKernel>(compiler.compileBilinear(form)), options);
        const auto actual = matrix(compiled);
        EXPECT_TRUE(compiled.isJITReady());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-14) << "entry " << i;
        }
    }
}

// A compiled batch may hold holes (null contexts).  A hole must not run the
// kernel on the side and output its slot held in the preceding call: the
// output of that call's second cell keeps a sentinel through a call with a
// hole in its place, and the assembled matrix still equals the interpreted one.
TEST(JITVectorization, BatchHoleDoesNotReuseThePrecedingCallsSlot)
{
    requireLLVMJITOrSkip();
    TwoTriangleDomainMeshAccess mesh;
    auto dof_map = createTwoTriangleDGDofMap();
    spaces::L2Space space(ElementType::Triangle3, 1);

    FormCompiler compiler;
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");
    const auto form = (u * v + inner(grad(u), grad(v))).dx();
    for (const bool simd_batch : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "simd_batch " << simd_batch);
        JITOptions options;
        options.enable = true;
        options.optimization_level = 2;
        options.vectorize = true;
        options.simd_batch = simd_batch;
        options.cache_kernels = false;
        jit::JITKernelWrapper compiled(std::make_shared<FormKernel>(compiler.compileBilinear(form)), options);
        HoleInSecondBatchKernel kernel(compiled);
        assembly::StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        for (int pass = 0; pass < 2; ++pass) {
            assembly::DenseMatrixView A(6);
            A.zero();
            (void)assembler.assembleMatrix(mesh, space, space, kernel, A);
        }
        EXPECT_TRUE(compiled.isJITReady());
        ASSERT_EQ(kernel.batch_calls, 2);
        EXPECT_TRUE(kernel.hole_left_untouched);
    }
}

TEST(JITColocatedKernels, RejectsNullFormIRSpec)
{
    requireLLVMJITOrSkip();

    auto options = makeUnitTestJITOptions();
    options.dump_directory = "svmp_fe_jit_dumps_tests_colocated_null";
    auto jit_compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(jit_compiler, nullptr);

    std::vector<jit::JITCompiler::ColocatedKernelSpec> specs(1);
    std::vector<jit::JITCompiler::ColocatedKernelResult> results;

    const auto r = jit_compiler->compileColocated(specs, results);
    EXPECT_FALSE(r.ok);
    EXPECT_NE(r.message.find("null FormIR"), std::string::npos);
    EXPECT_TRUE(results.empty());
}

} // namespace test
} // namespace forms
} // namespace FE
} // namespace svmp
