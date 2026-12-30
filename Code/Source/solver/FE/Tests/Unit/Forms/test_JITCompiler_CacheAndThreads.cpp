/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Forms/FormCompiler.h"
#include "Forms/FormExpr.h"
#include "Forms/FormKernels.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/JITEngine.h"
#include "Forms/JIT/JITFunctionalKernelWrapper.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/JIT/JITObjectCacheFile.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/Forms/JITTestHelpers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <unistd.h>

namespace svmp {
namespace FE {
namespace forms {
namespace test {

namespace {

[[nodiscard]] std::string hexString(std::uint64_t value)
{
    std::ostringstream os;
    os << std::hex << value;
    return os.str();
}

[[nodiscard]] bool isLowerHexString(std::string_view text)
{
    return !text.empty() &&
           std::all_of(text.begin(), text.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

[[nodiscard]] std::filesystem::path makeUniqueTempDir(std::string_view label)
{
    static std::atomic<std::uint64_t> counter{0u};
    const auto stamp = static_cast<std::uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const auto id = counter.fetch_add(1u, std::memory_order_relaxed);
    auto dir = std::filesystem::temp_directory_path() /
               ("svmp_fe_" + std::string(label) + "_" + std::to_string(stamp) + "_" + std::to_string(id));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

[[nodiscard]] std::vector<std::filesystem::path> objectCacheFiles(const std::filesystem::path& dir)
{
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec) {
        return files;
    }
    for (std::filesystem::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec) && it->path().extension() == ".objcache") {
            files.push_back(it->path());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

[[nodiscard]] std::filesystem::path objectCacheFileForSymbol(const std::filesystem::path& dir,
                                                             std::string_view symbol)
{
    const auto expected = std::string(symbol) + ".objcache";
    for (const auto& path : objectCacheFiles(dir)) {
        if (path.filename().string() == expected) {
            return path;
        }
    }
    return {};
}

class ScopedTempDir {
public:
    explicit ScopedTempDir(std::string_view label)
        : path_(makeUniqueTempDir(label))
    {
    }

    ~ScopedTempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

// Sets @p key to @p value (unsets it for nullptr) and restores it afterwards.
class ScopedJITCacheEnvVar {
public:
    ScopedJITCacheEnvVar(const char* key, const char* value)
        : key_(key)
    {
        if (const char* current = std::getenv(key); current != nullptr) {
            prior_ = std::string(current);
        }
        if (value != nullptr) {
            ::setenv(key_.c_str(), value, 1);
        } else {
            ::unsetenv(key_.c_str());
        }
    }

    ~ScopedJITCacheEnvVar()
    {
        if (prior_) {
            ::setenv(key_.c_str(), prior_->c_str(), 1);
        } else {
            ::unsetenv(key_.c_str());
        }
    }

    ScopedJITCacheEnvVar(const ScopedJITCacheEnvVar&) = delete;
    ScopedJITCacheEnvVar& operator=(const ScopedJITCacheEnvVar&) = delete;

private:
    std::string key_;
    std::optional<std::string> prior_;
};

// The profilers' map of this process, /tmp/perf-<pid>.map, removed at the end
// of a test that created it.
class ScopedPerfMap {
public:
    ScopedPerfMap()
        : path_("/tmp/perf-" + std::to_string(::getpid()) + ".map")
    {
        std::error_code ec;
        existed_ = std::filesystem::exists(path_, ec);
    }

    ~ScopedPerfMap()
    {
        if (!existed_) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }

    ScopedPerfMap(const ScopedPerfMap&) = delete;
    ScopedPerfMap& operator=(const ScopedPerfMap&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
    bool existed_{false};
};

struct PerfMapLine {
    std::uint64_t start{0u};
    std::uint64_t size{0u};
    std::string name{};
};

// Every line of a perf map is "START SIZE NAME", START and SIZE in lowercase
// hexadecimal without 0x.
[[nodiscard]] std::vector<PerfMapLine> perfMapLines(const std::filesystem::path& path)
{
    std::vector<PerfMapLine> lines;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        const auto first = line.find(' ');
        const auto second = first == std::string::npos ? std::string::npos : line.find(' ', first + 1u);
        const auto start = second == std::string::npos ? std::string() : line.substr(0u, first);
        const auto size = second == std::string::npos ? std::string() : line.substr(first + 1u, second - first - 1u);
        const bool well_formed =
            isLowerHexString(start) && isLowerHexString(size) && second + 1u < line.size();
        EXPECT_TRUE(well_formed) << path.string() << ": " << line;
        if (well_formed) {
            lines.push_back(PerfMapLine{std::stoull(start, nullptr, 16), std::stoull(size, nullptr, 16),
                                        line.substr(second + 1u)});
        }
    }
    return lines;
}

// True when a line names @p symbol (with the object format's global prefix,
// if any) over a range that holds @p address.
[[nodiscard]] bool perfMapNames(const std::vector<PerfMapLine>& lines,
                                std::string_view symbol,
                                std::uintptr_t address)
{
    return std::any_of(lines.begin(), lines.end(), [&](const PerfMapLine& line) {
        const bool named = line.name == symbol || line.name == "_" + std::string(symbol);
        return named && line.start <= address && address - line.start < line.size;
    });
}

[[nodiscard]] std::string readBinaryFile(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void writeBinaryFile(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

[[nodiscard]] bool pathIsWithin(const std::filesystem::path& path, const std::filesystem::path& root)
{
    const auto p = path.lexically_normal().string();
    const auto r = root.lexically_normal().string();
    return p.size() > r.size() && p.compare(0u, r.size(), r) == 0;
}

// The probe of the code-size budget test: a vector-valued bilinear form with
// three terms on Tet4 cells, specialized to four quadrature points and 12 test
// and trial functions. Its 12 x 12 dof loops sit inside the quadrature loop, so
// its text budget decides whether that loop is unrolled and how its terms are
// split into helpers.
struct CodeBudgetProbe {
    std::shared_ptr<spaces::H1Space> scalar_space{std::make_shared<spaces::H1Space>(ElementType::Tetra4, 1)};
    spaces::ProductSpace vector_space{scalar_space, 3};
    FormIR form{};
    jit::JITCompileSpecialization cells{};

    CodeBudgetProbe()
    {
        FormCompiler compiler;
        const auto u = FormExpr::trialFunction(vector_space, "u");
        const auto v = FormExpr::testFunction(vector_space, "v");
        form = compiler.compileBilinear(inner(grad(u), grad(v)).dx() + (div(u) * div(v)).dx() + inner(u, v).dx());
        cells.domain = IntegralDomain::Cell;
        cells.n_qpts_minus = 4u;
        cells.n_test_dofs_minus = 12u;
        cells.n_trial_dofs_minus = 12u;
    }
};

// Options of a compiler of its own (its own engine and object cache) at
// optimization level 2, where the unroll metadata the budget gates takes effect,
// publishing its objects to @p cache_dir.
[[nodiscard]] JITOptions codeBudgetOptions(const std::filesystem::path& cache_dir,
                                           std::string_view dump_tag,
                                           std::uint32_t text_budget_bytes)
{
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    auto options = makeUnitTestJITOptions();
    options.optimization_level = 2;
    options.cache_directory = cache_dir.string();
    options.dump_directory = (cache_dir / ("dump_" + std::string(dump_tag))).string();
    options.specialization.text_budget_bytes = text_budget_bytes;
    return options;
}

// The probe compiled from scratch at @p text_budget_bytes into @p cache_dir, which
// holds no object of it yet: the object bytes the cache published.
[[nodiscard]] std::string compileProbeObject(const CodeBudgetProbe& probe,
                                             const std::filesystem::path& cache_dir,
                                             std::uint32_t text_budget_bytes)
{
    const auto compiler = jit::JITCompiler::getOrCreate(
        codeBudgetOptions(cache_dir, "probe_" + std::to_string(text_budget_bytes), text_budget_bytes));
    if (compiler == nullptr) {
        ADD_FAILURE() << "no JIT compiler";
        return {};
    }
    compiler->resetCacheStats();
    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto r = compiler->compileSpecialized(probe.form, probe.cells, v);
    if (!r.ok || r.kernels.size() != 1u) {
        ADD_FAILURE() << "probe did not compile at budget " << text_budget_bytes << ": " << r.message;
        return {};
    }
    const auto stats = compiler->cacheStats();
    EXPECT_EQ(stats.object.disk_hits, 0u) << "budget " << text_budget_bytes;
    EXPECT_GE(stats.object.notify_compiled, 1u) << "budget " << text_budget_bytes;
    const auto& symbol = r.kernels.front().symbol;
    const auto path = objectCacheFileForSymbol(cache_dir, symbol);
    if (path.empty()) {
        ADD_FAILURE() << "no object published for " << symbol;
        return {};
    }
    const std::string bytes = readBinaryFile(path);
    const auto decoded = jit::objcache::decodeFile(symbol, bytes);
    if (decoded.status != jit::objcache::FileStatus::Valid) {
        ADD_FAILURE() << "object of " << symbol << ": " << jit::objcache::toString(decoded.status);
        return {};
    }
    return std::string(decoded.object);
}

// Two objects with the same bytes; on a difference, their sizes and the first
// differing offset rather than the bytes themselves.
[[nodiscard]] ::testing::AssertionResult sameObject(const std::string& object, const std::string& expected)
{
    if (object == expected) {
        return ::testing::AssertionSuccess();
    }
    const auto end = std::min(object.size(), expected.size());
    std::size_t first = 0;
    while (first < end && object[first] == expected[first]) {
        ++first;
    }
    return ::testing::AssertionFailure() << "objects differ: " << object.size() << " bytes against "
                                         << expected.size() << ", first difference at byte " << first;
}

// Kernels compiled before the probe, of opposite sizes per op: one hundred
// functionals of one parameter each, whose objects are mostly fixed overhead (many
// bytes per op), or three functionals of 150 products of parameters each, whose
// rolled quadrature loop takes few bytes per op. Each has its own key.
enum class Predecessors { ManyBytesPerOp, FewBytesPerOp };

struct PredecessorCompiles {
    std::uint64_t kernels{0};
    std::uint64_t compiled{0};
    std::uint64_t disk_hits{0};
};

// The predecessors of @p kind through one compiler with @p cache_dir.
[[nodiscard]] PredecessorCompiles compilePredecessors(Predecessors kind,
                                                      const std::filesystem::path& cache_dir,
                                                      std::string_view dump_tag)
{
    const auto compiler = jit::JITCompiler::getOrCreate(codeBudgetOptions(cache_dir, dump_tag, 0u));
    if (compiler == nullptr) {
        ADD_FAILURE() << "no JIT compiler";
        return {};
    }
    compiler->resetCacheStats();
    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    std::vector<FormExpr> integrands;
    if (kind == Predecessors::ManyBytesPerOp) {
        for (std::uint32_t k = 0; k < 100u; ++k) {
            integrands.push_back(FormExpr::parameterRef(1000u + k));
        }
    } else {
        for (std::uint32_t g = 0; g < 3u; ++g) {
            auto sum = FormExpr::parameterRef(200u * g) * FormExpr::parameterRef(200u * g + 1u);
            for (std::uint32_t k = 1; k < 150u; ++k) {
                sum = sum + FormExpr::parameterRef(200u * g + k) * FormExpr::parameterRef(200u * g + k + 1u);
            }
            integrands.push_back(sum);
        }
    }
    for (const auto& integrand : integrands) {
        const auto r = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
        EXPECT_TRUE(r.ok && r.kernels.size() == 1u) << r.message;
    }
    const auto stats = compiler->cacheStats();
    return PredecessorCompiles{
        .kernels = integrands.size(), .compiled = stats.object.notify_compiled, .disk_hits = stats.object.disk_hits};
}

// A functional kernel compiled at optimization level 2 through the compiler
// registry (so the environment overrides apply), with its cache key and the
// LLVM IR the generator emitted before optimization.
struct DumpedKernel {
    std::uint64_t cache_key{0};
    std::string ir{};
};

[[nodiscard]] DumpedKernel compileFunctionalWithIR(JITOptions options, const std::filesystem::path& dump_directory)
{
    options.optimization_level = 2;
    options.cache_kernels = false;
    options.dump_llvm_ir = true;
    options.dump_directory = dump_directory.string();

    DumpedKernel dumped;
    const auto compiler = jit::JITCompiler::getOrCreate(options);
    if (compiler == nullptr) {
        ADD_FAILURE() << "no JIT compiler";
        return dumped;
    }
    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto integrand =
        FormExpr::parameterRef(0) * FormExpr::parameterRef(1) + FormExpr::parameterRef(2) * FormExpr::parameterRef(3);
    const auto r = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
    if (!r.ok || r.kernels.size() != 1u) {
        ADD_FAILURE() << "functional kernel did not compile: " << r.message;
        return dumped;
    }
    dumped.cache_key = r.kernels.front().cache_key;
    dumped.ir = readBinaryFile(dump_directory / (r.kernels.front().symbol + "_before.ll"));
    if (dumped.ir.empty()) {
        ADD_FAILURE() << "no IR written for " << r.kernels.front().symbol;
    }
    return dumped;
}

// Floating-point instructions of @p ir that carry LLVM's contraction flag.
[[nodiscard]] std::size_t contractingInstructions(const std::string& ir)
{
    std::size_t count = 0;
    for (std::size_t pos = ir.find(" contract "); pos != std::string::npos; pos = ir.find(" contract ", pos + 1u)) {
        ++count;
    }
    return count;
}

// Floating-point multiplies and adds of @p ir, with or without flags.
[[nodiscard]] std::size_t multipliesAndAdds(const std::string& ir)
{
    std::size_t count = 0;
    for (const std::string_view op : {" fmul ", " fadd ", "@llvm.fmuladd"}) {
        for (std::size_t pos = ir.find(op); pos != std::string::npos; pos = ir.find(op, pos + 1u)) {
            ++count;
        }
    }
    return count;
}

enum class DiskObjectCorruption {
    StoredChecksum,   // header checksum altered; object bytes still a valid ELF
    ObjectByteFlip,   // one bit flipped inside the object bytes
    Truncation,       // tail of the file missing (e.g. interrupted copy)
};

// Compile once to publish an object, corrupt it on disk, and check that a
// fresh compiler rejects it (no disk hit), recompiles, republishes a valid
// object, and that a third compiler then loads the repaired object from disk.
void expectCorruptDiskObjectRejectedAndRecompiled(DiskObjectCorruption corruption,
                                                  std::string_view label,
                                                  std::uint32_t parameter_slot)
{
    ScopedTempDir cache_dir(label);

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto integrand = FormExpr::parameterRef(parameter_slot);

    auto options_first = makeUnitTestJITOptions();
    options_first.cache_directory = cache_dir.path().string();
    options_first.dump_directory = (cache_dir.path() / "dump_first").string();
    auto compiler_first = jit::JITCompiler::getOrCreate(options_first);
    ASSERT_NE(compiler_first, nullptr);
    const auto first = compiler_first->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(first.ok) << first.message;
    ASSERT_EQ(first.kernels.size(), 1u);

    const auto& symbol = first.kernels.front().symbol;
    const auto path = objectCacheFileForSymbol(cache_dir.path(), symbol);
    ASSERT_FALSE(path.empty());
    EXPECT_EQ(path.parent_path().filename().string(), jit::objcache::kFormatSubdirectory);

    std::string bytes = readBinaryFile(path);
    const auto published = jit::objcache::decodeFile(symbol, bytes);
    ASSERT_EQ(published.status, jit::objcache::FileStatus::Valid)
        << jit::objcache::toString(published.status);
    const auto object_offset = static_cast<std::size_t>(published.object.data() - bytes.data());
    const std::size_t object_size = published.object.size();
    ASSERT_GT(object_size, 64u);

    switch (corruption) {
        case DiskObjectCorruption::StoredChecksum:
            bytes[jit::objcache::kChecksumOffset] =
                static_cast<char>(static_cast<unsigned char>(bytes[jit::objcache::kChecksumOffset]) ^ 0x5Au);
            break;
        case DiskObjectCorruption::ObjectByteFlip: {
            const std::size_t pos = object_offset + object_size / 2u;
            bytes[pos] = static_cast<char>(static_cast<unsigned char>(bytes[pos]) ^ 0x01u);
            break;
        }
        case DiskObjectCorruption::Truncation:
            bytes.resize(bytes.size() - 64u);
            break;
    }
    writeBinaryFile(path, bytes);
    ASSERT_NE(jit::objcache::decodeFile(symbol, readBinaryFile(path)).status, jit::objcache::FileStatus::Valid);

    auto options_second = options_first;
    options_second.dump_directory = (cache_dir.path() / "dump_second").string();
    auto compiler_second = jit::JITCompiler::getOrCreate(options_second);
    ASSERT_NE(compiler_second, nullptr);
    compiler_second->resetCacheStats();

    const auto second = compiler_second->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(second.ok) << second.message;
    ASSERT_EQ(second.kernels.size(), 1u);
    EXPECT_NE(second.kernels.front().address, 0u);
    EXPECT_EQ(second.kernels.front().cache_key, first.kernels.front().cache_key);
    EXPECT_EQ(second.kernels.front().symbol, symbol);

    const auto second_stats = compiler_second->cacheStats();
    EXPECT_EQ(second_stats.object.disk_hits, 0u);
    EXPECT_GE(second_stats.object.misses, 1u);
    EXPECT_GE(second_stats.object.notify_compiled, 1u);

    // The recompiled object was republished in the checked format.
    const auto repaired_path = objectCacheFileForSymbol(cache_dir.path(), symbol);
    ASSERT_FALSE(repaired_path.empty());
    const std::string repaired = readBinaryFile(repaired_path);
    EXPECT_EQ(jit::objcache::decodeFile(symbol, repaired).status, jit::objcache::FileStatus::Valid);

    auto options_third = options_first;
    options_third.dump_directory = (cache_dir.path() / "dump_third").string();
    auto compiler_third = jit::JITCompiler::getOrCreate(options_third);
    ASSERT_NE(compiler_third, nullptr);
    compiler_third->resetCacheStats();
    const auto third = compiler_third->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(third.ok) << third.message;
    ASSERT_EQ(third.kernels.size(), 1u);
    EXPECT_NE(third.kernels.front().address, 0u);
    EXPECT_GE(compiler_third->cacheStats().object.disk_hits, 1u);
}

} // namespace

TEST(JITCompilerCache, CacheHitReturnsSameAddress)
{
    requireLLVMJITOrSkip();

    auto options = makeUnitTestJITOptions();
    options.dump_directory = "svmp_fe_jit_dumps_tests_cachehit";
    auto compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(compiler, nullptr);

    compiler->resetCacheStats();

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;

    const auto integrand = FormExpr::parameterRef(123);

    const auto r1 = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(r1.ok) << r1.message;
    ASSERT_FALSE(r1.kernels.empty());
    ASSERT_NE(r1.kernels[0].address, 0u);

    const auto stats1 = compiler->cacheStats();
    EXPECT_EQ(stats1.kernel.misses, 1u);
    EXPECT_EQ(stats1.kernel.stores, 1u);

    const auto r2 = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(r2.ok) << r2.message;
    ASSERT_FALSE(r2.kernels.empty());

    EXPECT_EQ(r2.kernels[0].address, r1.kernels[0].address);

    const auto stats2 = compiler->cacheStats();
    EXPECT_EQ(stats2.kernel.hits, 1u);
    EXPECT_EQ(stats2.kernel.misses, 1u);
    EXPECT_EQ(stats2.kernel.stores, 1u);
}

TEST(JITCompilerCache, RegistryDistinguishesCodeGenerationPolicies)
{
    requireLLVMJITOrSkip();

    auto base = makeUnitTestJITOptions();
    base.dump_directory = "svmp_fe_jit_dumps_tests_registry_key_base";
    base.simd_batch = false;
    base.fast_math_mode = JITFastMathMode::Strict;

    auto simd = base;
    simd.simd_batch = true;

    auto relaxed = base;
    relaxed.fast_math_mode = JITFastMathMode::Relaxed;

    auto helper_budget = base;
    helper_budget.specialization.helper_text_budget_bytes = 12345u;

    const auto compiler_base = jit::JITCompiler::getOrCreate(base);
    const auto compiler_simd = jit::JITCompiler::getOrCreate(simd);
    const auto compiler_relaxed = jit::JITCompiler::getOrCreate(relaxed);
    const auto compiler_helper_budget =
        jit::JITCompiler::getOrCreate(helper_budget);

    ASSERT_NE(compiler_base, nullptr);
    ASSERT_NE(compiler_simd, nullptr);
    ASSERT_NE(compiler_relaxed, nullptr);
    ASSERT_NE(compiler_helper_budget, nullptr);
    EXPECT_NE(compiler_base.get(), compiler_simd.get());
    EXPECT_NE(compiler_base.get(), compiler_relaxed.get());
    EXPECT_NE(compiler_base.get(), compiler_helper_budget.get());
}

TEST(JITFastMath, DefaultKernelsContractAndStrictKernelsKeepTheirOwnKeys)
{
    requireLLVMJITOrSkip();
    ScopedJITCacheEnvVar unset("SVMP_JIT_FP_CONTRACT", nullptr);
    EXPECT_EQ(JITOptions{}.fast_math_mode, JITFastMathMode::ContractOnly);

    ScopedTempDir dumps("jit_fast_math_default");
    const auto contracted = compileFunctionalWithIR(makeUnitTestJITOptions(), dumps.path() / "default");
    auto strict_options = makeUnitTestJITOptions();
    strict_options.fast_math_mode = JITFastMathMode::Strict;
    const auto strict = compileFunctionalWithIR(strict_options, dumps.path() / "strict");

    ASSERT_GT(multipliesAndAdds(contracted.ir), 0u);
    ASSERT_GT(multipliesAndAdds(strict.ir), 0u);
    EXPECT_GT(contractingInstructions(contracted.ir), 0u);
    EXPECT_EQ(contractingInstructions(strict.ir), 0u);
    EXPECT_NE(contracted.cache_key, strict.cache_key);

    // SVMP_JIT_FP_CONTRACT=on promotes a strict request to exactly the default kernel.
    ScopedJITCacheEnvVar on("SVMP_JIT_FP_CONTRACT", "on");
    const auto promoted = compileFunctionalWithIR(strict_options, dumps.path() / "strict-on");
    EXPECT_GT(contractingInstructions(promoted.ir), 0u);
    EXPECT_EQ(promoted.cache_key, contracted.cache_key);
}

TEST(JITFastMath, ContractionOffCompilesStrictInstructions)
{
    requireLLVMJITOrSkip();
    ScopedTempDir dumps("jit_fast_math_off");
    auto strict_options = makeUnitTestJITOptions();
    strict_options.fast_math_mode = JITFastMathMode::Strict;
    DumpedKernel strict;
    {
        ScopedJITCacheEnvVar unset("SVMP_JIT_FP_CONTRACT", nullptr);
        strict = compileFunctionalWithIR(strict_options, dumps.path() / "strict");
    }

    ScopedJITCacheEnvVar off("SVMP_JIT_FP_CONTRACT", "off");
    auto contract_options = makeUnitTestJITOptions();
    contract_options.fast_math_mode = JITFastMathMode::ContractOnly;
    const auto split = compileFunctionalWithIR(contract_options, dumps.path() / "contract-off");
    ASSERT_GT(multipliesAndAdds(split.ir), 0u);
    EXPECT_EQ(contractingInstructions(split.ir), 0u);

    // A contract-only request under "off" is the strict request under "off";
    // the split multiply-adds are a code-generator option, so their key
    // differs from the strict kernel's.
    const auto strict_off = compileFunctionalWithIR(strict_options, dumps.path() / "strict-off");
    EXPECT_EQ(contractingInstructions(strict_off.ir), 0u);
    EXPECT_EQ(split.cache_key, strict_off.cache_key);
    EXPECT_NE(split.cache_key, strict.cache_key);
}

TEST(JITCompilerCache, CacheDisabledCompilesNewInstance)
{
    requireLLVMJITOrSkip();

    auto options = makeUnitTestJITOptions();
    options.cache_kernels = false;
    options.dump_directory = "svmp_fe_jit_dumps_tests_cache_disabled";

    auto compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(compiler, nullptr);

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;

    const auto integrand = FormExpr::parameterRef(124);

    const auto r1 = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(r1.ok) << r1.message;
    ASSERT_FALSE(r1.kernels.empty());
    ASSERT_NE(r1.kernels[0].address, 0u);

    const auto r2 = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(r2.ok) << r2.message;
    ASSERT_FALSE(r2.kernels.empty());
    ASSERT_NE(r2.kernels[0].address, 0u);

    EXPECT_NE(r2.kernels[0].address, r1.kernels[0].address);
}

TEST(JITCompilerThreadSafety, ConcurrentCompileSameFormCompilesOnce)
{
    requireLLVMJITOrSkip();

    auto options = makeUnitTestJITOptions();
    options.dump_directory = "svmp_fe_jit_dumps_tests_concurrent_compile";
    auto compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(compiler, nullptr);

    compiler->resetCacheStats();

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;

    const auto integrand = FormExpr::parameterRef(456);

    struct Result {
        bool ok{false};
        std::string message{};
        std::uintptr_t addr{0u};
    };

    constexpr std::size_t n_threads = 8;
    std::vector<Result> results(n_threads);
    std::vector<std::thread> threads;
    threads.reserve(n_threads);

    for (std::size_t i = 0; i < n_threads; ++i) {
        threads.emplace_back([&, i] {
            const auto r = compiler->compileFunctional(integrand, IntegralDomain::Cell, v);
            results[i].ok = r.ok && !r.kernels.empty() && r.kernels[0].address != 0u;
            results[i].message = r.message;
            results[i].addr = (r.ok && !r.kernels.empty()) ? r.kernels[0].address : 0u;
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    for (std::size_t i = 0; i < n_threads; ++i) {
        ASSERT_TRUE(results[i].ok) << results[i].message;
        ASSERT_NE(results[i].addr, 0u);
        EXPECT_EQ(results[i].addr, results[0].addr);
    }

    const auto stats = compiler->cacheStats();
    EXPECT_EQ(stats.kernel.misses, 1u);
    EXPECT_EQ(stats.kernel.stores, 1u);
    EXPECT_EQ(stats.kernel.hits, static_cast<std::uint64_t>(n_threads - 1u));
}

// A kernel's code-size decisions (its unroll policy and helper splits) read the
// kernel, the options and the target only, so one cache key always gives one
// object: compiled first, after kernels of many or few bytes per op, after such
// kernels came from a warm cache, or while they compile on other threads.
TEST(JITCodeSizeBudget, OneCacheKeyGivesOneObjectWhateverWasCompiledBefore)
{
    requireLLVMJITOrSkip();

    const CodeBudgetProbe probe;
    constexpr std::array<std::uint32_t, 8> budgets{4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u, 524288u};
    const auto expectReference = [&](const std::vector<std::string>& objects,
                                     const std::vector<std::string>& reference,
                                     std::string_view scenario) {
        for (std::size_t i = 0; i < budgets.size(); ++i) {
            EXPECT_TRUE(sameObject(objects[i], reference[i])) << scenario << ", budget " << budgets[i];
        }
    };
    const auto probeObjects = [&](const std::filesystem::path& cache_dir) {
        std::vector<std::string> objects;
        for (const auto budget : budgets) {
            objects.push_back(compileProbeObject(probe, cache_dir, budget));
        }
        return objects;
    };

    ScopedTempDir first("jit_code_budget_first");
    const auto reference = probeObjects(first.path());
    ASSERT_FALSE(::testing::Test::HasFailure());
    // The budget does decide the probe's code: the sweep holds more than one object.
    EXPECT_GT(std::set<std::string>(reference.begin(), reference.end()).size(), 1u);

    ScopedTempDir after("jit_code_budget_after");
    const auto many = compilePredecessors(Predecessors::ManyBytesPerOp, after.path() / "many", "cold");
    EXPECT_EQ(many.compiled, many.kernels);
    expectReference(probeObjects(after.path() / "probe_after_many"), reference,
                    "after kernels of many bytes per op");
    const auto few = compilePredecessors(Predecessors::FewBytesPerOp, after.path() / "few", "cold");
    EXPECT_EQ(few.compiled, few.kernels);
    expectReference(probeObjects(after.path() / "probe_after_few"), reference, "after kernels of few bytes per op");

    ScopedTempDir warm("jit_code_budget_warm");
    for (const auto kind : {Predecessors::ManyBytesPerOp, Predecessors::FewBytesPerOp}) {
        const auto loaded = compilePredecessors(
            kind, after.path() / (kind == Predecessors::ManyBytesPerOp ? "many" : "few"), "warm");
        EXPECT_EQ(loaded.compiled, 0u);
        EXPECT_GE(loaded.disk_hits, loaded.kernels);
    }
    expectReference(probeObjects(warm.path()), reference, "after loading the predecessors from a warm cache");

    ScopedTempDir concurrent("jit_code_budget_concurrent");
    std::vector<std::string> concurrent_objects;
    {
        std::vector<std::thread> threads;
        threads.emplace_back([&] { concurrent_objects = probeObjects(concurrent.path() / "probe"); });
        for (const auto kind : {Predecessors::ManyBytesPerOp, Predecessors::FewBytesPerOp}) {
            threads.emplace_back([&, kind] {
                const auto compiles = compilePredecessors(
                    kind, concurrent.path() / (kind == Predecessors::ManyBytesPerOp ? "many" : "few"), "cold");
                EXPECT_EQ(compiles.compiled, compiles.kernels);
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
    }
    expectReference(concurrent_objects, reference, "while the predecessors compile on other threads");
}

TEST(JITCompilerCache, StableSymbolMatchesCacheKeyAndOptionsAffectKey)
{
    requireLLVMJITOrSkip();

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;

    auto options_o0 = makeUnitTestJITOptions();
    options_o0.optimization_level = 0;
    options_o0.dump_directory = "svmp_fe_jit_dumps_tests_key_o0";
    auto compiler_o0 = jit::JITCompiler::getOrCreate(options_o0);
    ASSERT_NE(compiler_o0, nullptr);

    const auto integrand = FormExpr::parameterRef(777);
    const auto r_o0 = compiler_o0->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(r_o0.ok) << r_o0.message;
    ASSERT_EQ(r_o0.kernels.size(), 1u);

    const auto& k_o0 = r_o0.kernels.front();
    ASSERT_NE(k_o0.cache_key, 0u);
    constexpr std::string_view prefix = "svmp_fe_jit_kernel_";
    ASSERT_EQ(k_o0.symbol.rfind(prefix, 0u), 0u);
    const auto suffix = std::string_view(k_o0.symbol).substr(prefix.size());
    EXPECT_TRUE(isLowerHexString(suffix));
    EXPECT_EQ(k_o0.symbol, std::string(prefix) + hexString(k_o0.cache_key));

    auto options_o2 = makeUnitTestJITOptions();
    options_o2.optimization_level = 2;
    options_o2.dump_directory = "svmp_fe_jit_dumps_tests_key_o2";
    auto compiler_o2 = jit::JITCompiler::getOrCreate(options_o2);
    ASSERT_NE(compiler_o2, nullptr);

    const auto r_o2 = compiler_o2->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(r_o2.ok) << r_o2.message;
    ASSERT_EQ(r_o2.kernels.size(), 1u);

    EXPECT_NE(r_o2.kernels.front().cache_key, k_o0.cache_key);
    EXPECT_NE(r_o2.kernels.front().symbol, k_o0.symbol);
}

TEST(JITCompilerCache, ObjectCacheLoadsFromDiskAcrossCompilerInstances)
{
    requireLLVMJITOrSkip();

    ScopedTempDir cache_dir("jit_objcache_disk");

    auto options_first = makeUnitTestJITOptions();
    options_first.cache_directory = cache_dir.path().string();
    options_first.dump_directory = (cache_dir.path() / "dump_first").string();
    auto compiler_first = jit::JITCompiler::getOrCreate(options_first);
    ASSERT_NE(compiler_first, nullptr);
    compiler_first->resetCacheStats();

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;

    const auto integrand = FormExpr::parameterRef(778);
    const auto first = compiler_first->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(first.ok) << first.message;
    ASSERT_EQ(first.kernels.size(), 1u);
    ASSERT_NE(first.kernels.front().address, 0u);

    const auto first_stats = compiler_first->cacheStats();
    EXPECT_GE(first_stats.object.notify_compiled, 1u);
    EXPECT_GT(first_stats.object.bytes_written, 0u);
    ASSERT_FALSE(objectCacheFiles(cache_dir.path()).empty());

    auto options_second = options_first;
    options_second.dump_directory = (cache_dir.path() / "dump_second").string();
    auto compiler_second = jit::JITCompiler::getOrCreate(options_second);
    ASSERT_NE(compiler_second, nullptr);
    compiler_second->resetCacheStats();

    const auto second = compiler_second->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(second.ok) << second.message;
    ASSERT_EQ(second.kernels.size(), 1u);
    ASSERT_NE(second.kernels.front().address, 0u);

    EXPECT_EQ(second.kernels.front().cache_key, first.kernels.front().cache_key);
    EXPECT_EQ(second.kernels.front().symbol, first.kernels.front().symbol);

    const auto second_stats = compiler_second->cacheStats();
    EXPECT_GE(second_stats.object.disk_hits, 1u);
    EXPECT_GT(second_stats.object.bytes_read, 0u);
}

// A compiled kernel that calls the scalar acos helper is published to the object cache, and a fresh compiler loads it
// from disk; the loaded object resolves the helper through the engine's registered symbols and gives the value.
TEST(JITCompilerCache, ObjectCacheReloadsAKernelThatCallsTheScalarAcosHelper)
{
    requireLLVMJITOrSkip();

    ScopedTempDir cache_dir("jit_objcache_acos");
    SingleTetraMeshAccess mesh;
    auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);
    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);
    const std::array<Real, 1> constants{0.25};
    assembler.setJITConstants(constants);

    const auto integrand = acos(FormExpr::parameterRef(0));
    for (const char* pass : {"compile", "reload"}) {
        SCOPED_TRACE(pass);
        auto options = makeUnitTestJITOptions();
        options.cache_directory = cache_dir.path().string();
        options.dump_directory = (cache_dir.path() / (std::string("dump_") + pass)).string();
        auto compiler = jit::JITCompiler::getOrCreate(options);
        ASSERT_NE(compiler, nullptr);
        compiler->resetCacheStats();

        auto fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
        jit::JITFunctionalKernelWrapper compiled(fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell,
                                                 options);
        EXPECT_NEAR(6 * assembler.assembleScalar(compiled), std::acos(0.25), 1e-14);

        const auto stats = compiler->cacheStats();
        if (std::string_view(pass) == "compile") {
            EXPECT_GE(stats.object.notify_compiled, 1u);
            EXPECT_FALSE(objectCacheFiles(cache_dir.path()).empty());
        } else {
            EXPECT_GE(stats.object.disk_hits, 1u);
            EXPECT_EQ(stats.object.notify_compiled, 0u);
        }
    }
}

TEST(JITCompilerCache, ColocatedObjectCacheLoadsFromDiskAcrossCompilerInstances)
{
    requireLLVMJITOrSkip();

    ScopedTempDir cache_dir("jit_objcache_colocated_disk");

    spaces::H1Space space(ElementType::Tetra4, 1);
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");

    FormCompiler form_compiler;
    auto mass_ir = form_compiler.compileBilinear((u * v).dx());
    auto stiffness_ir = form_compiler.compileBilinear(inner(grad(u), grad(v)).dx());

    std::vector<jit::JITCompiler::ColocatedKernelSpec> specs;
    specs.push_back(jit::JITCompiler::ColocatedKernelSpec{
        .ir = &mass_ir,
        .domain = IntegralDomain::Cell,
    });
    specs.push_back(jit::JITCompiler::ColocatedKernelSpec{
        .ir = &stiffness_ir,
        .domain = IntegralDomain::Cell,
    });

    auto options_first = makeUnitTestJITOptions();
    options_first.cache_directory = cache_dir.path().string();
    options_first.dump_directory = (cache_dir.path() / "dump_first").string();
    auto compiler_first = jit::JITCompiler::getOrCreate(options_first);
    ASSERT_NE(compiler_first, nullptr);
    compiler_first->resetCacheStats();

    std::vector<jit::JITCompiler::ColocatedKernelResult> first_results;
    const auto first = compiler_first->compileColocated(specs, first_results);
    ASSERT_TRUE(first.ok) << first.message;
    ASSERT_EQ(first_results.size(), specs.size());
    ASSERT_NE(first_results[0].address, 0u);
    ASSERT_NE(first_results[1].address, 0u);
    ASSERT_NE(first_results[0].symbol, first_results[1].symbol);
    ASSERT_FALSE(objectCacheFiles(cache_dir.path()).empty());

    const auto first_stats = compiler_first->cacheStats();
    EXPECT_GE(first_stats.object.notify_compiled, 1u);
    EXPECT_GT(first_stats.object.bytes_written, 0u);

    auto options_second = options_first;
    options_second.dump_directory = (cache_dir.path() / "dump_second").string();
    auto compiler_second = jit::JITCompiler::getOrCreate(options_second);
    ASSERT_NE(compiler_second, nullptr);
    compiler_second->resetCacheStats();

    std::vector<jit::JITCompiler::ColocatedKernelResult> second_results;
    const auto second = compiler_second->compileColocated(specs, second_results);
    ASSERT_TRUE(second.ok) << second.message;
    ASSERT_EQ(second_results.size(), specs.size());
    ASSERT_NE(second_results[0].address, 0u);
    ASSERT_NE(second_results[1].address, 0u);
    EXPECT_EQ(second_results[0].symbol, first_results[0].symbol);
    EXPECT_EQ(second_results[1].symbol, first_results[1].symbol);

    const auto second_stats = compiler_second->cacheStats();
    EXPECT_GE(second_stats.object.disk_hits, 1u);
    EXPECT_GT(second_stats.object.bytes_read, 0u);
}

TEST(JITCompilerCache, CorruptDiskObjectFallsBackToRecompile)
{
    requireLLVMJITOrSkip();

    ScopedTempDir cache_dir("jit_objcache_corrupt");

    auto options_first = makeUnitTestJITOptions();
    options_first.cache_directory = cache_dir.path().string();
    options_first.dump_directory = (cache_dir.path() / "dump_first").string();
    auto compiler_first = jit::JITCompiler::getOrCreate(options_first);
    ASSERT_NE(compiler_first, nullptr);

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;

    const auto integrand = FormExpr::parameterRef(779);
    const auto first = compiler_first->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(first.ok) << first.message;
    ASSERT_EQ(first.kernels.size(), 1u);

    const auto files = objectCacheFiles(cache_dir.path());
    ASSERT_FALSE(files.empty());
    {
        std::ofstream out(files.front(), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.good());
        out << "not an object file";
    }

    auto options_second = options_first;
    options_second.dump_directory = (cache_dir.path() / "dump_second").string();
    auto compiler_second = jit::JITCompiler::getOrCreate(options_second);
    ASSERT_NE(compiler_second, nullptr);
    compiler_second->resetCacheStats();

    const auto second = compiler_second->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(second.ok) << second.message;
    ASSERT_EQ(second.kernels.size(), 1u);
    EXPECT_NE(second.kernels.front().address, 0u);
    EXPECT_EQ(second.kernels.front().cache_key, first.kernels.front().cache_key);

    const auto stats = compiler_second->cacheStats();
    EXPECT_GE(stats.object.misses, 1u);
    EXPECT_GE(stats.object.notify_compiled, 1u);
}

TEST(JITCompilerCache, CacheDirectoriesAreIsolated)
{
    requireLLVMJITOrSkip();

    ScopedTempDir cache_a("jit_objcache_isolated_a");
    ScopedTempDir cache_b("jit_objcache_isolated_b");

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto integrand = FormExpr::parameterRef(780);

    auto options_a = makeUnitTestJITOptions();
    options_a.cache_directory = cache_a.path().string();
    options_a.dump_directory = (cache_a.path() / "dump").string();
    auto compiler_a = jit::JITCompiler::getOrCreate(options_a);
    ASSERT_NE(compiler_a, nullptr);
    compiler_a->resetCacheStats();

    const auto first = compiler_a->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(first.ok) << first.message;
    ASSERT_EQ(first.kernels.size(), 1u);
    ASSERT_FALSE(objectCacheFiles(cache_a.path()).empty());

    const auto first_stats = compiler_a->cacheStats();
    EXPECT_GE(first_stats.object.notify_compiled, 1u);
    EXPECT_GT(first_stats.object.bytes_written, 0u);

    auto options_b = makeUnitTestJITOptions();
    options_b.cache_directory = cache_b.path().string();
    options_b.dump_directory = (cache_b.path() / "dump").string();
    auto compiler_b = jit::JITCompiler::getOrCreate(options_b);
    ASSERT_NE(compiler_b, nullptr);
    compiler_b->resetCacheStats();

    const auto second = compiler_b->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(second.ok) << second.message;
    ASSERT_EQ(second.kernels.size(), 1u);
    ASSERT_FALSE(objectCacheFiles(cache_b.path()).empty());

    EXPECT_EQ(second.kernels.front().cache_key, first.kernels.front().cache_key);
    EXPECT_EQ(second.kernels.front().symbol, first.kernels.front().symbol);

    const auto second_stats = compiler_b->cacheStats();
    EXPECT_EQ(second_stats.object.disk_hits, 0u);
    EXPECT_GE(second_stats.object.misses, 1u);
    EXPECT_GE(second_stats.object.notify_compiled, 1u);
    EXPECT_GT(second_stats.object.bytes_written, 0u);
}

TEST(JITCompilerCache, WrongSymbolDiskObjectIsRejectedAndRecompiled)
{
    requireLLVMJITOrSkip();

    ScopedTempDir cache_dir("jit_objcache_wrong_symbol");

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto integrand_a = FormExpr::parameterRef(781);
    const auto integrand_b = FormExpr::parameterRef(782);

    auto options_a = makeUnitTestJITOptions();
    options_a.cache_directory = cache_dir.path().string();
    options_a.dump_directory = (cache_dir.path() / "dump_a").string();
    auto compiler_a = jit::JITCompiler::getOrCreate(options_a);
    ASSERT_NE(compiler_a, nullptr);
    const auto first_a = compiler_a->compileFunctional(integrand_a, IntegralDomain::Cell, v);
    ASSERT_TRUE(first_a.ok) << first_a.message;
    ASSERT_EQ(first_a.kernels.size(), 1u);

    auto options_b_seed = makeUnitTestJITOptions();
    options_b_seed.cache_directory = cache_dir.path().string();
    options_b_seed.dump_directory = (cache_dir.path() / "dump_b_seed").string();
    auto compiler_b_seed = jit::JITCompiler::getOrCreate(options_b_seed);
    ASSERT_NE(compiler_b_seed, nullptr);
    const auto first_b = compiler_b_seed->compileFunctional(integrand_b, IntegralDomain::Cell, v);
    ASSERT_TRUE(first_b.ok) << first_b.message;
    ASSERT_EQ(first_b.kernels.size(), 1u);
    ASSERT_NE(first_a.kernels.front().symbol, first_b.kernels.front().symbol);

    const auto a_path = objectCacheFileForSymbol(cache_dir.path(), first_a.kernels.front().symbol);
    const auto b_path = objectCacheFileForSymbol(cache_dir.path(), first_b.kernels.front().symbol);
    ASSERT_FALSE(a_path.empty());
    ASSERT_FALSE(b_path.empty());
    std::filesystem::copy_file(a_path, b_path, std::filesystem::copy_options::overwrite_existing);

    auto options_probe = makeUnitTestJITOptions();
    options_probe.cache_directory = cache_dir.path().string();
    options_probe.dump_directory = (cache_dir.path() / "dump_b_probe").string();
    auto compiler_probe = jit::JITCompiler::getOrCreate(options_probe);
    ASSERT_NE(compiler_probe, nullptr);
    compiler_probe->resetCacheStats();

    const auto repaired_b = compiler_probe->compileFunctional(integrand_b, IntegralDomain::Cell, v);
    ASSERT_TRUE(repaired_b.ok) << repaired_b.message;
    ASSERT_EQ(repaired_b.kernels.size(), 1u);
    EXPECT_EQ(repaired_b.kernels.front().cache_key, first_b.kernels.front().cache_key);
    EXPECT_EQ(repaired_b.kernels.front().symbol, first_b.kernels.front().symbol);
    EXPECT_NE(repaired_b.kernels.front().address, 0u);

    const auto stats = compiler_probe->cacheStats();
    EXPECT_GE(stats.object.misses, 1u);
    EXPECT_GE(stats.object.notify_compiled, 1u);
}

TEST(JITCompilerCache, DiskObjectWithBadChecksumIsRejectedAndRecompiled)
{
    requireLLVMJITOrSkip();
    expectCorruptDiskObjectRejectedAndRecompiled(
        DiskObjectCorruption::StoredChecksum, "jit_objcache_bad_checksum", 790);
}

TEST(JITCompilerCache, DiskObjectWithFlippedObjectByteIsRejectedAndRecompiled)
{
    requireLLVMJITOrSkip();
    expectCorruptDiskObjectRejectedAndRecompiled(
        DiskObjectCorruption::ObjectByteFlip, "jit_objcache_byte_flip", 791);
}

TEST(JITCompilerCache, TruncatedDiskObjectIsRejectedAndRecompiled)
{
    requireLLVMJITOrSkip();
    expectCorruptDiskObjectRejectedAndRecompiled(
        DiskObjectCorruption::Truncation, "jit_objcache_truncated", 792);
}

TEST(JITCompilerCache, CacheDirectoryEnvironmentVariableSetsDefaultDirectory)
{
    requireLLVMJITOrSkip();

    ScopedTempDir env_dir("jit_objcache_env_dir");
    ScopedTempDir explicit_dir("jit_objcache_env_explicit");
    ScopedJITCacheEnvVar env(jit::objcache::kCacheDirectoryEnvVar, env_dir.path().string().c_str());

    auto options = makeUnitTestJITOptions();
    ASSERT_TRUE(options.cache_directory.empty());
    ASSERT_TRUE(options.cache_kernels);
    options.dump_directory = (env_dir.path() / "dump_engine").string();

    {
        auto engine = jit::JITEngine::create(options);
        ASSERT_NE(engine, nullptr);
        EXPECT_TRUE(pathIsWithin(engine->objectCacheDirectory(), env_dir.path()))
            << engine->objectCacheDirectory();
    }

    // End to end: objects compiled with no explicit directory land under $SVMP_JIT_CACHE_DIR.
    options.dump_directory = (env_dir.path() / "dump_compiler").string();
    auto compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(compiler, nullptr);
    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto result = compiler->compileFunctional(FormExpr::parameterRef(793), IntegralDomain::Cell, v);
    ASSERT_TRUE(result.ok) << result.message;
    ASSERT_EQ(result.kernels.size(), 1u);
    EXPECT_FALSE(objectCacheFileForSymbol(env_dir.path(), result.kernels.front().symbol).empty());

    // An explicit JITOptions::cache_directory still takes precedence.
    auto explicit_options = options;
    explicit_options.cache_directory = explicit_dir.path().string();
    explicit_options.dump_directory = (explicit_dir.path() / "dump_engine").string();
    auto explicit_engine = jit::JITEngine::create(explicit_options);
    ASSERT_NE(explicit_engine, nullptr);
    EXPECT_TRUE(pathIsWithin(explicit_engine->objectCacheDirectory(), explicit_dir.path()))
        << explicit_engine->objectCacheDirectory();
}

// SVMP_JIT_PERF_MAP names every function of every linked object, freshly
// compiled or read from the object cache, at its load address.
TEST(JITPerfMap, NamesCompiledAndCachedKernelsAtTheirLoadAddresses)
{
    requireLLVMJITOrSkip();

    ScopedPerfMap map;
    ScopedJITCacheEnvVar perf_map("SVMP_JIT_PERF_MAP", "1");
    ScopedTempDir cache_dir("jit_perf_map");

    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto integrand = FormExpr::parameterRef(861);

    auto options_first = makeUnitTestJITOptions();
    options_first.cache_directory = cache_dir.path().string();
    options_first.dump_directory = (cache_dir.path() / "dump_first").string();
    auto compiler_first = jit::JITCompiler::getOrCreate(options_first);
    ASSERT_NE(compiler_first, nullptr);
    compiler_first->resetCacheStats();
    const auto first = compiler_first->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(first.ok) << first.message;
    ASSERT_EQ(first.kernels.size(), 1u);
    ASSERT_NE(first.kernels.front().address, 0u);
    EXPECT_GE(compiler_first->cacheStats().object.notify_compiled, 1u);
    EXPECT_TRUE(perfMapNames(perfMapLines(map.path()), first.kernels.front().symbol,
                             first.kernels.front().address))
        << first.kernels.front().symbol << " is not named in " << map.path().string();

    // Another engine reads the same object from the disk cache and links it
    // elsewhere; the map names that copy too.
    auto options_second = options_first;
    options_second.dump_directory = (cache_dir.path() / "dump_second").string();
    auto compiler_second = jit::JITCompiler::getOrCreate(options_second);
    ASSERT_NE(compiler_second, nullptr);
    compiler_second->resetCacheStats();
    const auto second = compiler_second->compileFunctional(integrand, IntegralDomain::Cell, v);
    ASSERT_TRUE(second.ok) << second.message;
    ASSERT_EQ(second.kernels.size(), 1u);
    EXPECT_GE(compiler_second->cacheStats().object.disk_hits, 1u);
    EXPECT_EQ(second.kernels.front().symbol, first.kernels.front().symbol);
    EXPECT_NE(second.kernels.front().address, first.kernels.front().address);
    EXPECT_TRUE(perfMapNames(perfMapLines(map.path()), second.kernels.front().symbol,
                             second.kernels.front().address))
        << "the cached copy of " << second.kernels.front().symbol << " is not named in "
        << map.path().string();
}

TEST(JITPerfMap, NamesNothingWhenTheNameIsUnset)
{
    requireLLVMJITOrSkip();

    ScopedPerfMap map;
    ScopedJITCacheEnvVar perf_map("SVMP_JIT_PERF_MAP", nullptr);
    ScopedTempDir cache_dir("jit_perf_map_unset");

    auto options = makeUnitTestJITOptions();
    options.cache_directory = cache_dir.path().string();
    options.dump_directory = (cache_dir.path() / "dump").string();
    auto compiler = jit::JITCompiler::getOrCreate(options);
    ASSERT_NE(compiler, nullptr);
    jit::ValidationOptions v;
    v.strictness = jit::Strictness::Strict;
    const auto result = compiler->compileFunctional(FormExpr::parameterRef(862), IntegralDomain::Cell, v);
    ASSERT_TRUE(result.ok) << result.message;
    ASSERT_EQ(result.kernels.size(), 1u);
    ASSERT_NE(result.kernels.front().address, 0u);
    EXPECT_FALSE(perfMapNames(perfMapLines(map.path()), result.kernels.front().symbol,
                              result.kernels.front().address));
}

TEST(JITKernelWrapper, EnsureCompiledIsExplicitAndIdempotent)
{
    requireLLVMJITOrSkip();

    spaces::H1Space space(ElementType::Tetra4, 1);
    const auto u = FormExpr::trialFunction(space, "u");
    const auto v = FormExpr::testFunction(space, "v");

    FormCompiler form_compiler;
    auto kernel = std::make_shared<FormKernel>(form_compiler.compileBilinear((u * v).dx()));

    auto options = makeUnitTestJITOptions();
    options.dump_directory = "svmp_fe_jit_dumps_tests_wrapper_ensure";
    jit::JITKernelWrapper wrapper(kernel, options);

    EXPECT_FALSE(wrapper.isJITReady());
    wrapper.ensureCompiled();
    EXPECT_TRUE(wrapper.isJITReady());
    wrapper.ensureCompiled();
    EXPECT_TRUE(wrapper.isJITReady());
}

} // namespace test
} // namespace forms
} // namespace FE
} // namespace svmp
