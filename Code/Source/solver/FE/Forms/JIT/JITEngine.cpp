/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Forms/JIT/JITEngine.h"

#include "Core/FEException.h"
#include "Core/Logger.h"
#include "Forms/JIT/ExternalCalls.h"
#include "Forms/JIT/HardwareProfile.h"
#include "Forms/JIT/JITObjectCacheFile.h"
#include "Forms/JIT/LLVMJITBuildInfo.h"
#include "Forms/Tensor/SpectralEigen.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef SVMP_FE_ENABLE_LLVM_JIT
#define SVMP_FE_ENABLE_LLVM_JIT 0
#endif

#if SVMP_FE_ENABLE_LLVM_JIT
#include <llvm/ADT/StringExtras.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/ExecutionEngine/SectionMemoryManager.h>
#include <llvm/ExecutionEngine/JITEventListener.h>
#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/ExecutionEngine/Orc/CompileUtils.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/IRCompileLayer.h>
#include <llvm/ExecutionEngine/Orc/IRTransformLayer.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/Module.h>
#include <llvm/Object/ObjectFile.h>
#include <llvm/Object/SymbolSize.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Scalar/ADCE.h>
#include <llvm/Transforms/Scalar/EarlyCSE.h>
#include <llvm/Transforms/Scalar/GVN.h>
#include <llvm/Transforms/Scalar/Reassociate.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/Error.h>
#if __has_include(<llvm/TargetParser/Host.h>)
#include <llvm/TargetParser/Host.h>
#else
#include <llvm/Support/Host.h>
#endif
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>

#if __has_include(<llvm/TargetParser/X86TargetParser.h>)
#include <llvm/TargetParser/X86TargetParser.h>
#define SVMP_FE_LLVM_HAS_X86_TARGET_PARSER 1
#elif __has_include(<llvm/Support/X86TargetParser.h>)
#include <llvm/Support/X86TargetParser.h>
#define SVMP_FE_LLVM_HAS_X86_TARGET_PARSER 1
#else
#define SVMP_FE_LLVM_HAS_X86_TARGET_PARSER 0
#endif
#endif

namespace svmp {
namespace FE {
namespace forms {
namespace jit {

namespace {

#if SVMP_FE_ENABLE_LLVM_JIT
struct ObjectCacheCounters {
    std::atomic<std::uint64_t> notify_compiled{0};
    std::atomic<std::uint64_t> get_calls{0};
    std::atomic<std::uint64_t> mem_hits{0};
    std::atomic<std::uint64_t> disk_hits{0};
    std::atomic<std::uint64_t> misses{0};
    std::atomic<std::uint64_t> bytes_written{0};
    std::atomic<std::uint64_t> bytes_read{0};
    std::atomic<std::uint64_t> in_memory_entries{0};
};

[[nodiscard]] JITObjectCacheStats snapshotStats(const ObjectCacheCounters& c) noexcept
{
    JITObjectCacheStats out;
    out.notify_compiled = c.notify_compiled.load(std::memory_order_relaxed);
    out.get_calls = c.get_calls.load(std::memory_order_relaxed);
    out.mem_hits = c.mem_hits.load(std::memory_order_relaxed);
    out.disk_hits = c.disk_hits.load(std::memory_order_relaxed);
    out.misses = c.misses.load(std::memory_order_relaxed);
    out.bytes_written = c.bytes_written.load(std::memory_order_relaxed);
    out.bytes_read = c.bytes_read.load(std::memory_order_relaxed);
    out.in_memory_entries = c.in_memory_entries.load(std::memory_order_relaxed);
    return out;
}

void resetCounters(ObjectCacheCounters& c) noexcept
{
    c.notify_compiled.store(0u, std::memory_order_relaxed);
    c.get_calls.store(0u, std::memory_order_relaxed);
    c.mem_hits.store(0u, std::memory_order_relaxed);
    c.disk_hits.store(0u, std::memory_order_relaxed);
    c.misses.store(0u, std::memory_order_relaxed);
    c.bytes_written.store(0u, std::memory_order_relaxed);
    c.bytes_read.store(0u, std::memory_order_relaxed);
    c.in_memory_entries.store(0u, std::memory_order_relaxed);
}

[[nodiscard]] int sanitizeOptLevel(int level) noexcept
{
    return std::clamp(level, 0, 3);
}

[[nodiscard]] std::string llvmErrorToString(llvm::Error err)
{
    return llvm::toString(std::move(err));
}

[[nodiscard]] llvm::OptimizationLevel toLLVMOptLevel(int opt_level) noexcept
{
    switch (sanitizeOptLevel(opt_level)) {
        case 0:
            return llvm::OptimizationLevel::O0;
        case 1:
            return llvm::OptimizationLevel::O1;
        case 2:
            return llvm::OptimizationLevel::O2;
        case 3:
        default:
            return llvm::OptimizationLevel::O3;
    }
}

class InMemoryObjectCache final : public llvm::ObjectCache {
public:
    explicit InMemoryObjectCache(ObjectCacheCounters* counters)
        : counters_(counters)
    {
    }
    ~InMemoryObjectCache() override = default;

    InMemoryObjectCache(const InMemoryObjectCache&) = delete;
    InMemoryObjectCache& operator=(const InMemoryObjectCache&) = delete;

    void notifyObjectCompiled(const llvm::Module* module, llvm::MemoryBufferRef obj_buffer) override
    {
        if (module == nullptr) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto copy = llvm::MemoryBuffer::getMemBufferCopy(obj_buffer.getBuffer(), obj_buffer.getBufferIdentifier());
        objects_by_module_id_[module->getModuleIdentifier()] = std::move(copy);
        if (counters_ != nullptr) {
            counters_->notify_compiled.fetch_add(1u, std::memory_order_relaxed);
            counters_->bytes_written.fetch_add(static_cast<std::uint64_t>(obj_buffer.getBufferSize()),
                                               std::memory_order_relaxed);
            counters_->in_memory_entries.store(static_cast<std::uint64_t>(objects_by_module_id_.size()),
                                               std::memory_order_relaxed);
        }
    }

    [[nodiscard]] std::unique_ptr<llvm::MemoryBuffer> getObjectById(std::string_view module_id)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (counters_ != nullptr) {
            counters_->get_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        const auto it = objects_by_module_id_.find(std::string(module_id));
        if (it == objects_by_module_id_.end() || !it->second) {
            if (counters_ != nullptr) {
                counters_->misses.fetch_add(1u, std::memory_order_relaxed);
            }
            return nullptr;
        }
        if (counters_ != nullptr) {
            counters_->mem_hits.fetch_add(1u, std::memory_order_relaxed);
        }
        return llvm::MemoryBuffer::getMemBufferCopy(it->second->getBuffer(), it->second->getBufferIdentifier());
    }

    [[nodiscard]] std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module* module) override
    {
        if (module == nullptr) {
            return nullptr;
        }
        return getObjectById(module->getModuleIdentifier());
    }

private:
    std::mutex mutex_{};
    std::unordered_map<std::string, std::unique_ptr<llvm::MemoryBuffer>> objects_by_module_id_{};
    ObjectCacheCounters* counters_{nullptr};
};

class FileSystemObjectCache final : public llvm::ObjectCache {
public:
    FileSystemObjectCache(std::filesystem::path directory,
                          ObjectCacheCounters* counters)
        : directory_(std::move(directory)),
          counters_(counters)
    {
    }

    ~FileSystemObjectCache() override = default;

    FileSystemObjectCache(const FileSystemObjectCache&) = delete;
    FileSystemObjectCache& operator=(const FileSystemObjectCache&) = delete;

    void notifyObjectCompiled(const llvm::Module* module, llvm::MemoryBufferRef obj_buffer) override
    {
        if (module == nullptr) {
            return;
        }

        const std::string module_id = module->getModuleIdentifier();
        auto copy =
            llvm::MemoryBuffer::getMemBufferCopy(obj_buffer.getBuffer(), obj_buffer.getBufferIdentifier());

        {
            std::lock_guard<std::mutex> lock(mutex_);
            objects_by_module_id_[module_id] = std::move(copy);
            if (counters_ != nullptr) {
                counters_->notify_compiled.fetch_add(1u, std::memory_order_relaxed);
                counters_->in_memory_entries.store(static_cast<std::uint64_t>(objects_by_module_id_.size()),
                                                   std::memory_order_relaxed);
            }
        }

        if (directory_.empty()) {
            return;
        }

        std::error_code ec;
        std::filesystem::create_directories(directory_, ec);
        if (ec) {
            return;
        }

        const auto final_path = cachePathForModuleId(module_id);
        if (std::filesystem::exists(final_path, ec) && !ec) {
            return;
        }

        // The directory may be shared by processes on many hosts: publish a
        // checked image (module id, size, checksum) through a uniquely named,
        // exclusively created temporary file and an atomic rename.
        try {
            const std::string image = objcache::encodeFile(
                module_id, std::string_view(obj_buffer.getBufferStart(), obj_buffer.getBufferSize()));
            if (objcache::writeFileAtomically(final_path, image) && counters_ != nullptr) {
                counters_->bytes_written.fetch_add(static_cast<std::uint64_t>(obj_buffer.getBufferSize()),
                                                   std::memory_order_relaxed);
            }
        } catch (...) {
        }
    }

    [[nodiscard]] std::unique_ptr<llvm::MemoryBuffer> getObjectById(
        std::string_view module_id_sv,
        std::span<const std::string> expected_symbols = {})
    {
        const std::string module_id(module_id_sv);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (counters_ != nullptr) {
                counters_->get_calls.fetch_add(1u, std::memory_order_relaxed);
            }
            const auto it = objects_by_module_id_.find(module_id);
            if (it != objects_by_module_id_.end() && it->second) {
                if (counters_ != nullptr) {
                    counters_->mem_hits.fetch_add(1u, std::memory_order_relaxed);
                }
                return llvm::MemoryBuffer::getMemBufferCopy(it->second->getBuffer(), it->second->getBufferIdentifier());
            }
        }

        if (directory_.empty()) {
            return nullptr;
        }

        std::error_code ec;
        const auto path = cachePathForModuleId(module_id);
        if (!std::filesystem::exists(path, ec) || ec) {
            if (counters_ != nullptr) {
                counters_->misses.fetch_add(1u, std::memory_order_relaxed);
            }
            return nullptr;
        }

        // IsVolatile: read into private memory instead of mapping the file,
        // so the bytes validated below are exactly the bytes that get linked.
        auto file_or_err = llvm::MemoryBuffer::getFile(path.string(),
                                                       /*IsText=*/false,
                                                       /*RequiresNullTerminator=*/false,
                                                       /*IsVolatile=*/true);
        if (!file_or_err) {
            if (counters_ != nullptr) {
                counters_->misses.fetch_add(1u, std::memory_order_relaxed);
            }
            return nullptr;
        }

        // Integrity check: a truncated, corrupted or misplaced object must
        // never reach the linker.  Reject it, drop it and let the caller
        // recompile (the fresh object is then republished).
        const auto& file = *file_or_err;
        const auto decoded = objcache::decodeFile(
            module_id, std::string_view(file->getBufferStart(), file->getBufferSize()));
        if (decoded.status != objcache::FileStatus::Valid) {
            if (counters_ != nullptr) {
                counters_->misses.fetch_add(1u, std::memory_order_relaxed);
            }
            FE_LOG_WARNING("LLVM JIT: rejected object cache file " + path.string() + " (" +
                           objcache::toString(decoded.status) + "); recompiling");
            std::filesystem::remove(path, ec);
            return nullptr;
        }

        auto buf = llvm::MemoryBuffer::getMemBufferCopy(
            llvm::StringRef(decoded.object.data(), decoded.object.size()), path.string());
        auto object_or_error = llvm::object::ObjectFile::createObjectFile(buf->getMemBufferRef());
        if (!object_or_error) {
            llvm::consumeError(object_or_error.takeError());
            if (counters_ != nullptr) {
                counters_->misses.fetch_add(1u, std::memory_order_relaxed);
            }
            std::filesystem::remove(path, ec);
            return nullptr;
        }

        if (!objectDefinesSymbols(**object_or_error, module_id, expected_symbols)) {
            if (counters_ != nullptr) {
                counters_->misses.fetch_add(1u, std::memory_order_relaxed);
            }
            std::filesystem::remove(path, ec);
            return nullptr;
        }

        if (counters_ != nullptr) {
            counters_->disk_hits.fetch_add(1u, std::memory_order_relaxed);
            counters_->bytes_read.fetch_add(static_cast<std::uint64_t>(buf->getBufferSize()),
                                            std::memory_order_relaxed);
        }
        return buf;
    }

    [[nodiscard]] std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module* module) override
    {
        if (module == nullptr) {
            return nullptr;
        }
        return getObjectById(module->getModuleIdentifier());
    }

private:
    [[nodiscard]] static bool symbolMatchesExpected(std::string_view name,
                                                    std::string_view expected) noexcept
    {
        if (name == expected) {
            return true;
        }
        return name.size() == expected.size() + 1u &&
               name.front() == '_' &&
               name.substr(1u) == expected;
    }

    [[nodiscard]] static bool objectDefinesSymbol(llvm::object::ObjectFile& object,
                                                  std::string_view expected)
    {
        for (const auto& symbol : object.symbols()) {
            auto name_or_error = symbol.getName();
            if (!name_or_error) {
                llvm::consumeError(name_or_error.takeError());
                continue;
            }
            const auto name = name_or_error->str();
            if (symbolMatchesExpected(name, expected)) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] static bool objectDefinesSymbols(
        llvm::object::ObjectFile& object,
        std::string_view module_id,
        std::span<const std::string> expected_symbols)
    {
        if (expected_symbols.empty()) {
            return objectDefinesSymbol(object, module_id);
        }
        for (const auto& expected : expected_symbols) {
            if (expected.empty()) {
                return false;
            }
            if (!objectDefinesSymbol(object, expected)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] static std::string sanitizeFilename(std::string_view s)
    {
        std::string out;
        out.reserve(s.size());
        for (const char ch : s) {
            const bool ok =
                (ch >= 'a' && ch <= 'z') ||
                (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') ||
                (ch == '_' || ch == '-' || ch == '.');
            out.push_back(ok ? ch : '_');
        }
        return out;
    }

    [[nodiscard]] std::filesystem::path cachePathForModuleId(std::string_view module_id) const
    {
        return directory_ / (sanitizeFilename(module_id) + ".objcache");
    }

    std::filesystem::path directory_{};
    std::mutex mutex_{};
    std::unordered_map<std::string, std::unique_ptr<llvm::MemoryBuffer>> objects_by_module_id_{};
    ObjectCacheCounters* counters_{nullptr};
};

[[nodiscard]] std::string readCacheMarker(const std::filesystem::path& path) noexcept
{
    try {
        std::ifstream is(path);
        if (!is.good()) {
            return {};
        }
        std::string line;
        std::getline(is, line);
        return line;
    } catch (...) {
        return {};
    }
}

void writeCacheMarker(const std::filesystem::path& path, std::string_view marker) noexcept
{
    try {
        std::ofstream os(path, std::ios::trunc);
        if (!os.good()) {
            return;
        }
        os << marker;
        os.flush();
    } catch (...) {
    }
}

[[nodiscard]] std::string sanitizePathComponent(std::string_view s)
{
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        const bool ok =
            (ch >= 'a' && ch <= 'z') ||
            (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') ||
            (ch == '_' || ch == '-' || ch == '.');
        out.push_back(ok ? ch : '_');
    }
    return out;
}

void writeTextFileBestEffort(const std::filesystem::path& path, std::string_view contents) noexcept
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        return;
    }

    try {
        std::ofstream os(path, std::ios::trunc);
        if (!os.good()) {
            return;
        }
        os.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        os.flush();
    } catch (...) {
    }
}

[[nodiscard]] std::filesystem::path dumpIRPath(std::string_view dump_directory,
                                              std::string_view module_id,
                                              std::string_view suffix)
{
    const std::filesystem::path dir =
        dump_directory.empty() ? std::filesystem::path("svmp_fe_jit_dumps")
                               : std::filesystem::path(std::string(dump_directory));
    return dir / (sanitizePathComponent(module_id) + std::string(suffix));
}

void dumpLLVMIRBestEffort(std::string_view dump_directory,
                          const llvm::Module& module,
                          std::string_view suffix) noexcept
{
    try {
        std::string text;
        llvm::raw_string_ostream os(text);
        module.print(os, nullptr);
        os.flush();
        writeTextFileBestEffort(dumpIRPath(dump_directory, module.getModuleIdentifier(), suffix), text);
    } catch (...) {
    }
}

[[nodiscard]] std::filesystem::path validatedObjectCacheDirectory(std::filesystem::path base_directory,
                                                                  std::string_view llvm_version,
                                                                  bool log_mismatch)
{
    if (base_directory.empty()) {
        return {};
    }

    std::error_code ec;
    std::filesystem::create_directories(base_directory, ec);
    if (ec) {
        return base_directory;
    }

    const auto marker_path = base_directory / "svmp_fe_jit_objcache.llvm_version";
    const std::string marker = readCacheMarker(marker_path);
    if (marker.empty()) {
        writeCacheMarker(marker_path, llvm_version);
        return base_directory;
    }

    if (marker == llvm_version) {
        return base_directory;
    }

    if (log_mismatch) {
        FE_LOG_WARNING("LLVM JIT: object cache directory was created for LLVM " + marker +
                       " but this build uses LLVM " + std::string(llvm_version) +
                       " (using versioned subdirectory instead)");
    }

    const auto versioned = base_directory / ("llvm-" + sanitizePathComponent(llvm_version));
    std::filesystem::create_directories(versioned, ec);
    if (ec) {
        return base_directory;
    }

    writeCacheMarker(versioned / "svmp_fe_jit_objcache.llvm_version", llvm_version);
    return versioned;
}

[[nodiscard]] std::string hostCPUName()
{
    return llvm::sys::getHostCPUName().str();
}

[[nodiscard]] llvm::StringMap<bool> hostCPUFeatureMap()
{
#if LLVM_VERSION_MAJOR >= 20
    // LLVM 20+: getHostCPUFeatures() returns StringMap<bool> directly.
    return llvm::sys::getHostCPUFeatures();
#else
    llvm::StringMap<bool> feats;
    if (!llvm::sys::getHostCPUFeatures(feats)) {
        return {};
    }
    return feats;
#endif
}

[[nodiscard]] std::string joinSorted(std::vector<std::string> items)
{
    std::sort(items.begin(), items.end());
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i != 0u) out += ",";
        out += items[i];
    }
    return out;
}

[[nodiscard]] std::string hostCPUFeaturesString()
{
    const auto feats = hostCPUFeatureMap();
    std::vector<std::string> enabled;
    enabled.reserve(feats.size());
    for (const auto& kv : feats) {
        if (kv.getValue()) {
            enabled.emplace_back(kv.getKey().str());
        }
    }
    return joinSorted(std::move(enabled));
}

[[nodiscard]] std::string trimmedEnvironmentValue(const char* name)
{
    const char* raw = environment::value(name);
    if (raw == nullptr) {
        return {};
    }
    std::string value(raw);
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1u);
}

/// Code-generation target of the JIT.
///
/// By default the JIT generates code for the host CPU with every host feature
/// (JITTargetMachineBuilder::detectHost()).  SVMP_JIT_CPU=x86-64, x86-64-v2,
/// x86-64-v3 or x86-64-v4 selects a generic x86-64 micro-architecture level
/// instead, so that one compiled object runs on every node type implementing
/// that level (for example x86-64-v3 on both AVX2 and AVX-512 nodes).  A level
/// using instructions the host lacks is refused with a warning and the host
/// target is used.  The CPU name and feature list are part of every kernel
/// cache key, so objects compiled for different targets never mix.
struct JITTargetSelection {
    std::string cpu_name{};
    std::string cpu_features{};
    bool generic_level{false};
};

[[nodiscard]] JITTargetSelection selectJITTarget(bool log)
{
    JITTargetSelection host{hostCPUName(), hostCPUFeaturesString(), false};
    const std::string requested = trimmedEnvironmentValue("SVMP_JIT_CPU");
    if (requested.empty() || requested == "host") {
        return host;
    }
#if SVMP_FE_LLVM_HAS_X86_TARGET_PARSER
    static constexpr std::string_view kLevels[] = {"x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4"};
    const bool known_level =
        std::find(std::begin(kLevels), std::end(kLevels), std::string_view(requested)) != std::end(kLevels);
    if (!known_level || !llvm::Triple(llvm::sys::getProcessTriple()).isX86()) {
        if (log) {
            FE_LOG_WARNING("LLVM JIT: SVMP_JIT_CPU='" + requested +
                           "' is not host, x86-64, x86-64-v2, x86-64-v3 or x86-64-v4 on an x86-64 host; "
                           "using the host CPU");
        }
        return host;
    }

    llvm::SmallVector<llvm::StringRef, 64> level_features;
    llvm::X86::getFeaturesForCPU(requested, level_features);
    const auto host_features = hostCPUFeatureMap();
    std::vector<std::string> features;
    std::string missing;
    for (const auto feature : level_features) {
        features.emplace_back(feature.str());
        const auto it = host_features.find(feature);
        if (it != host_features.end() && !it->getValue()) {
            missing += (missing.empty() ? "" : ",") + feature.str();
        }
    }
    if (!missing.empty()) {
        if (log) {
            FE_LOG_WARNING("LLVM JIT: SVMP_JIT_CPU=" + requested + " needs CPU features the host lacks (" +
                           missing + "); using the host CPU");
        }
        return host;
    }
    return JITTargetSelection{requested, joinSorted(std::move(features)), true};
#else
    if (log) {
        FE_LOG_WARNING("LLVM JIT: SVMP_JIT_CPU is not supported with this LLVM build; using the host CPU");
    }
    return host;
#endif
}

/// SVMP_JIT_FP_CONTRACT=off: lower llvm.fmuladd to a separate multiply and
/// add.  JITCompiler::getOrCreate also turns a contract-only
/// JITOptions::fast_math_mode into Strict, so no multiply-add fuses anywhere
/// in JIT code.  Unset or "default" keeps LLVM's standard policy (fmuladd and
/// instructions carrying the contraction flag may fuse).  The "on" setting is
/// a fast_math_mode override applied by JITCompiler::getOrCreate.
[[nodiscard]] bool strictFPContractionRequested()
{
    return trimmedEnvironmentValue("SVMP_JIT_FP_CONTRACT") == "off";
}

[[nodiscard]] llvm::orc::JITTargetMachineBuilder makeTargetMachineBuilder(const JITTargetSelection& target,
                                                                          int optimization_level,
                                                                          bool strict_fp_contraction)
{
    auto jtmb_expected = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!jtmb_expected) {
        FE_THROW(FEException, "LLVM JIT: failed to detect host target machine: " +
                                  llvmErrorToString(jtmb_expected.takeError()));
    }

    auto jtmb = std::move(*jtmb_expected);
    if (target.generic_level) {
        jtmb.setCPU(target.cpu_name);
        jtmb.getFeatures() = llvm::SubtargetFeatures();
    }
    if (strict_fp_contraction) {
        jtmb.getOptions().AllowFPOpFusion = llvm::FPOpFusion::Strict;
    }
#if LLVM_VERSION_MAJOR >= 18
    switch (sanitizeOptLevel(optimization_level)) {
        case 0:  jtmb.setCodeGenOptLevel(llvm::CodeGenOptLevel::None);       break;
        case 1:  jtmb.setCodeGenOptLevel(llvm::CodeGenOptLevel::Less);       break;
        case 2:  jtmb.setCodeGenOptLevel(llvm::CodeGenOptLevel::Default);    break;
        case 3:
        default: jtmb.setCodeGenOptLevel(llvm::CodeGenOptLevel::Aggressive); break;
    }
#else
    switch (sanitizeOptLevel(optimization_level)) {
        case 0:  jtmb.setCodeGenOptLevel(llvm::CodeGenOpt::None);       break;
        case 1:  jtmb.setCodeGenOptLevel(llvm::CodeGenOpt::Less);       break;
        case 2:  jtmb.setCodeGenOptLevel(llvm::CodeGenOpt::Default);    break;
        case 3:
        default: jtmb.setCodeGenOptLevel(llvm::CodeGenOpt::Aggressive); break;
    }
#endif
    return jtmb;
}

void initializeLLVMOnce()
{
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        if (llvm::InitializeNativeTarget()) {
            FE_THROW(FEException, "LLVM JIT: InitializeNativeTarget failed");
        }
        if (llvm::InitializeNativeTargetAsmPrinter()) {
            FE_THROW(FEException, "LLVM JIT: InitializeNativeTargetAsmPrinter failed");
        }
        if (llvm::InitializeNativeTargetAsmParser()) {
            FE_THROW(FEException, "LLVM JIT: InitializeNativeTargetAsmParser failed");
        }
    });
}

void configureTransformLayer(llvm::orc::IRTransformLayer& transform_layer,
                             const JITOptions& options,
                             const JITTargetSelection& target,
                             bool strict_fp_contraction)
{
    const int sanitized_opt_level = sanitizeOptLevel(options.optimization_level);
    if (sanitized_opt_level == 0) {
        return;
    }

    const llvm::OptimizationLevel llvm_opt_level = toLLVMOptLevel(sanitized_opt_level);

    // Detect whether to use target-aware optimization pipeline.
    // On AVX-512 / AArch64 (32+ FP registers), target-aware PassBuilder
    // enables register-count-aware vectorization decisions and proper
    // cost modeling.  On mobile x86-64 (16 XMM regs), PassBuilder(nullptr)
    // avoids AVX2 frequency throttling.
    const bool use_target_aware = hardwareProfile().target_aware_pipeline;
    // The optimization pipeline models the same target as code generation.
    std::optional<llvm::orc::JITTargetMachineBuilder> target_machine_builder;
    if (use_target_aware) {
        target_machine_builder =
            makeTargetMachineBuilder(target, sanitized_opt_level, strict_fp_contraction);
    }

    llvm::orc::IRTransformLayer::TransformFunction transform =
        [llvm_opt_level,
         vectorize = options.vectorize,
         enable_loop_unrolling = options.specialization.enable_loop_unroll_metadata,
         dump_optimized = options.dump_llvm_ir_optimized,
         dump_directory = options.dump_directory,
         use_target_aware,
         target_machine_builder](llvm::orc::ThreadSafeModule tsm,
                                                  llvm::orc::MaterializationResponsibility& /*responsibility*/)
            -> llvm::Expected<llvm::orc::ThreadSafeModule> {
        tsm.withModuleDo([&](llvm::Module& module) {
            // Per-module optimization level override via module metadata.
            // Modules can set "svmp.opt_level" to request a different level.
            // Special value -1 = "lite" pipeline (mem2reg + instcombine + EarlyCSE + ADCE)
            // for large coupled kernels where O2 scaling is quadratic.
            int effective_opt_int = -999; // sentinel: use default
            if (auto* md = module.getModuleFlag("svmp.opt_level")) {
                if (auto* ci = llvm::mdconst::dyn_extract<llvm::ConstantInt>(md)) {
                    effective_opt_int = static_cast<int>(ci->getSExtValue());
                }
            }

            llvm::LoopAnalysisManager loop_analysis_manager;
            llvm::FunctionAnalysisManager function_analysis_manager;
            llvm::CGSCCAnalysisManager cgscc_analysis_manager;
            llvm::ModuleAnalysisManager module_analysis_manager;

            llvm::PipelineTuningOptions tuning_options;
            tuning_options.LoopInterleaving = false;
            tuning_options.LoopVectorization = vectorize;
            tuning_options.SLPVectorization = vectorize;
            // LLVM's unroller is enabled only when LLVMGen emits loop metadata;
            // budget-aware codegen suppresses metadata on large DOF/QP loops.
            tuning_options.LoopUnrolling = enable_loop_unrolling;

            // Create target machine for target-aware optimization when enabled.
            // On AVX-512 / AArch64, this enables proper register count awareness,
            // vectorization width selection, and cost-model-based SLP decisions.
            std::unique_ptr<llvm::TargetMachine> opt_tm;
            if (use_target_aware && target_machine_builder) {
                auto builder_copy = *target_machine_builder;
                auto tm = builder_copy.createTargetMachine();
                if (tm) {
                    opt_tm = std::move(*tm);
                } else {
                    llvm::consumeError(tm.takeError());
                }
            }
            llvm::TargetMachine* tm_ptr = opt_tm.get(); // nullptr if not target-aware

            // "Lite" pipeline for large fused kernels: fast O(n) passes only.
            // Promotes allocas to registers, simplifies instructions, eliminates
            // dead code.  Avoids quadratic passes (GVN, LICM) that choke on ~30K IR.
            if (effective_opt_int == -1) {
                llvm::PassBuilder pass_builder(tm_ptr, tuning_options);
                pass_builder.registerModuleAnalyses(module_analysis_manager);
                pass_builder.registerCGSCCAnalyses(cgscc_analysis_manager);
                pass_builder.registerFunctionAnalyses(function_analysis_manager);
                pass_builder.registerLoopAnalyses(loop_analysis_manager);
                pass_builder.crossRegisterProxies(loop_analysis_manager,
                                                 function_analysis_manager,
                                                 cgscc_analysis_manager,
                                                 module_analysis_manager);

                llvm::FunctionPassManager fpm;
                fpm.addPass(llvm::PromotePass());         // mem2reg: alloca → SSA registers
                fpm.addPass(llvm::InstCombinePass());     // algebraic simplification
                fpm.addPass(llvm::EarlyCSEPass(false));   // common subexpression elimination
                fpm.addPass(llvm::ADCEPass());            // aggressive dead code elimination

                llvm::ModulePassManager mpm;
                mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
                mpm.run(module, module_analysis_manager);
                if (dump_optimized) {
                    dumpLLVMIRBestEffort(dump_directory, module, "_after.ll");
                }
            } else {
            llvm::OptimizationLevel effective_opt_level =
                (effective_opt_int >= 0 && effective_opt_int <= 3)
                    ? toLLVMOptLevel(effective_opt_int) : llvm_opt_level;

            if constexpr (requires(llvm::PipelineTuningOptions opts) { llvm::PassBuilder(nullptr, opts); }) {
                llvm::PassBuilder pass_builder(tm_ptr, tuning_options);

                pass_builder.registerModuleAnalyses(module_analysis_manager);
                pass_builder.registerCGSCCAnalyses(cgscc_analysis_manager);
                pass_builder.registerFunctionAnalyses(function_analysis_manager);
                pass_builder.registerLoopAnalyses(loop_analysis_manager);
                pass_builder.crossRegisterProxies(loop_analysis_manager,
                                                 function_analysis_manager,
                                                 cgscc_analysis_manager,
                                                 module_analysis_manager);

                llvm::ModulePassManager module_pass_manager;
                if (effective_opt_level == llvm::OptimizationLevel::O0) {
                    module_pass_manager = pass_builder.buildO0DefaultPipeline(effective_opt_level);
                } else {
                    module_pass_manager = pass_builder.buildPerModuleDefaultPipeline(effective_opt_level);
                }
                module_pass_manager.run(module, module_analysis_manager);
                if (dump_optimized) {
                    dumpLLVMIRBestEffort(dump_directory, module, "_after.ll");
                }
                return;
            }

            llvm::PassBuilder pass_builder(tm_ptr, tuning_options);
            pass_builder.registerModuleAnalyses(module_analysis_manager);
            pass_builder.registerCGSCCAnalyses(cgscc_analysis_manager);
            pass_builder.registerFunctionAnalyses(function_analysis_manager);
            pass_builder.registerLoopAnalyses(loop_analysis_manager);
            pass_builder.crossRegisterProxies(loop_analysis_manager,
                                             function_analysis_manager,
                                             cgscc_analysis_manager,
                                             module_analysis_manager);

            llvm::ModulePassManager module_pass_manager;
            if (effective_opt_level == llvm::OptimizationLevel::O0) {
                module_pass_manager = pass_builder.buildO0DefaultPipeline(effective_opt_level);
            } else {
                module_pass_manager = pass_builder.buildPerModuleDefaultPipeline(effective_opt_level);
            }
            module_pass_manager.run(module, module_analysis_manager);
            if (dump_optimized) {
                dumpLLVMIRBestEffort(dump_directory, module, "_after.ll");
            }
            } // end else (non-lite pipeline)
        });

        return std::move(tsm);
    };

    transform_layer.setTransform(std::move(transform));
}

void configureProcessSymbolResolution(llvm::orc::LLJIT& jit)
{
    auto generator_expected =
        llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(jit.getDataLayout().getGlobalPrefix());

    if (!generator_expected) {
        FE_THROW(FEException, "LLVM JIT: failed to create DynamicLibrarySearchGenerator: " +
                                  llvmErrorToString(generator_expected.takeError()));
    }

    // LLVM 14: addGenerator returns a reference and does not report errors.
    jit.getMainJITDylib().addGenerator(std::move(*generator_expected));
}

void registerExternalCallSymbols(llvm::orc::LLJIT& jit)
{
    llvm::orc::MangleAndInterner mangle(jit.getExecutionSession(), jit.getDataLayout());
    llvm::orc::SymbolMap symbols;

#if LLVM_VERSION_MAJOR >= 16
    auto add = [&](const char* name, auto fn_ptr) {
        symbols[mangle(name)] = {
            llvm::orc::ExecutorAddr::fromPtr(fn_ptr),
            llvm::JITSymbolFlags::Exported};
    };
#else
    auto add = [&](const char* name, auto fn_ptr) {
        symbols[mangle(name)] =
            llvm::JITEvaluatedSymbol(llvm::pointerToJITTargetAddress(fn_ptr),
                                     llvm::JITSymbolFlags::Exported);
    };
#endif

    add("svmp_fe_jit_coeff_eval_scalar_v1", &svmp_fe_jit_coeff_eval_scalar_v1);
    add("svmp_fe_jit_coeff_eval_vector_v1", &svmp_fe_jit_coeff_eval_vector_v1);
    add("svmp_fe_jit_coeff_eval_matrix_v1", &svmp_fe_jit_coeff_eval_matrix_v1);
    add("svmp_fe_jit_coeff_eval_tensor3_v1", &svmp_fe_jit_coeff_eval_tensor3_v1);
    add("svmp_fe_jit_coeff_eval_tensor4_v1", &svmp_fe_jit_coeff_eval_tensor4_v1);
    add("svmp_fe_jit_constitutive_eval_v1", &svmp_fe_jit_constitutive_eval_v1);
    add("svmp_fe_jit_constitutive_eval_batch_v1", &svmp_fe_jit_constitutive_eval_batch_v1);

    // Strict-mode, cacheable spectral helpers.
    add("svmp_fe_sym_eigenvalue_2x2_v1", &svmp_fe_sym_eigenvalue_2x2_v1);
    add("svmp_fe_sym_eigenvalue_3x3_v1", &svmp_fe_sym_eigenvalue_3x3_v1);
    add("svmp_fe_sym_eigenvalue_dd_2x2_v1", &svmp_fe_sym_eigenvalue_dd_2x2_v1);
    add("svmp_fe_sym_eigenvalue_dd_3x3_v1", &svmp_fe_sym_eigenvalue_dd_3x3_v1);
    add("svmp_fe_sym_eigenvalue_ddA_2x2_v1", &svmp_fe_sym_eigenvalue_ddA_2x2_v1);
    add("svmp_fe_sym_eigenvalue_ddA_3x3_v1", &svmp_fe_sym_eigenvalue_ddA_3x3_v1);

    // Strict-mode, cacheable new-physics numeric helpers (Section 10.1).
    add("svmp_fe_jit_eig_sym_2x2_v1", &svmp_fe_jit_eig_sym_2x2_v1);
    add("svmp_fe_jit_eig_sym_3x3_v1", &svmp_fe_jit_eig_sym_3x3_v1);
    add("svmp_fe_jit_matrix_exp_2x2_v1", &svmp_fe_jit_matrix_exp_2x2_v1);
    add("svmp_fe_jit_matrix_exp_3x3_v1", &svmp_fe_jit_matrix_exp_3x3_v1);
    add("svmp_fe_jit_matrix_log_2x2_v1", &svmp_fe_jit_matrix_log_2x2_v1);
    add("svmp_fe_jit_matrix_log_3x3_v1", &svmp_fe_jit_matrix_log_3x3_v1);
    add("svmp_fe_jit_matrix_sqrt_2x2_v1", &svmp_fe_jit_matrix_sqrt_2x2_v1);
    add("svmp_fe_jit_matrix_sqrt_3x3_v1", &svmp_fe_jit_matrix_sqrt_3x3_v1);
    add("svmp_fe_jit_matrix_pow_2x2_v1", &svmp_fe_jit_matrix_pow_2x2_v1);
    add("svmp_fe_jit_matrix_pow_3x3_v1", &svmp_fe_jit_matrix_pow_3x3_v1);
    add("svmp_fe_jit_matrix_exp_dd_2x2_v1", &svmp_fe_jit_matrix_exp_dd_2x2_v1);
    add("svmp_fe_jit_matrix_exp_dd_3x3_v1", &svmp_fe_jit_matrix_exp_dd_3x3_v1);
    add("svmp_fe_jit_matrix_log_dd_2x2_v1", &svmp_fe_jit_matrix_log_dd_2x2_v1);
    add("svmp_fe_jit_matrix_log_dd_3x3_v1", &svmp_fe_jit_matrix_log_dd_3x3_v1);
    add("svmp_fe_jit_matrix_sqrt_dd_2x2_v1", &svmp_fe_jit_matrix_sqrt_dd_2x2_v1);
    add("svmp_fe_jit_matrix_sqrt_dd_3x3_v1", &svmp_fe_jit_matrix_sqrt_dd_3x3_v1);
    add("svmp_fe_jit_matrix_pow_dd_2x2_v1", &svmp_fe_jit_matrix_pow_dd_2x2_v1);
    add("svmp_fe_jit_matrix_pow_dd_3x3_v1", &svmp_fe_jit_matrix_pow_dd_3x3_v1);
    add("svmp_fe_jit_eigvec_sym_dd_2x2_v1", &svmp_fe_jit_eigvec_sym_dd_2x2_v1);
    add("svmp_fe_jit_eigvec_sym_dd_3x3_v1", &svmp_fe_jit_eigvec_sym_dd_3x3_v1);
    add("svmp_fe_jit_spectral_decomp_dd_2x2_v1", &svmp_fe_jit_spectral_decomp_dd_2x2_v1);
    add("svmp_fe_jit_spectral_decomp_dd_3x3_v1", &svmp_fe_jit_spectral_decomp_dd_3x3_v1);

    // Strict-mode, cacheable scalar functions LLVM has no intrinsic for.
    add("svmp_fe_jit_scalar_acos_v1", &svmp_fe_jit_scalar_acos_v1);

    auto err = jit.getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(symbols)));
    if (err) {
        FE_THROW(FEException, "LLVM JIT: failed to register external-call symbols: " +
                                  llvmErrorToString(std::move(err)));
    }
}

/// Names JIT code for sampling profilers that read the perf map convention
/// (Linux perf among them): for every function symbol of every object the JIT
/// links, freshly compiled or read from the object cache, one line
/// "START SIZE NAME" (START and SIZE in hexadecimal without 0x) appended to
/// /tmp/perf-<pid>.map.  It needs nothing from the LLVM build, whose own perf
/// listener exists only where LLVM was built with LLVM_USE_PERF.  A profiler
/// reads the map after the run, so the file is kept, and a line is never
/// removed: an address reused after an engine is destroyed is named again by
/// the object loaded there.
class PerfMapListener final : public llvm::JITEventListener {
public:
    void notifyObjectLoaded(ObjectKey /*key*/,
                            const llvm::object::ObjectFile& object,
                            const llvm::RuntimeDyld::LoadedObjectInfo& loaded) override
    {
        std::string lines;
        for (const auto& [symbol, size] : llvm::object::computeSymbolSizes(object)) {
            if (size == 0u) {
                continue;
            }
            auto type = symbol.getType();
            if (!type) {
                llvm::consumeError(type.takeError());
                continue;
            }
            if (*type != llvm::object::SymbolRef::ST_Function) {
                continue;
            }
            auto name = symbol.getName();
            if (!name) {
                llvm::consumeError(name.takeError());
                continue;
            }
            auto address = symbol.getAddress();
            if (!address) {
                llvm::consumeError(address.takeError());
                continue;
            }
            auto section = symbol.getSection();
            if (!section) {
                llvm::consumeError(section.takeError());
                continue;
            }
            if (*section == object.section_end()) {
                continue;
            }
            // The symbol's offset in its section, placed at the section's
            // load address (the object's own section addresses are those
            // of the unlinked file).
            const std::uint64_t section_start = loaded.getSectionLoadAddress(**section);
            if (section_start == 0u) {
                continue;
            }
            const std::uint64_t start = section_start + (*address - (*section)->getAddress());
            lines += llvm::utohexstr(start, /*LowerCase=*/true) + ' ' +
                     llvm::utohexstr(size, /*LowerCase=*/true) + ' ' + name->str() + '\n';
        }
        if (lines.empty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        const std::string path = "/tmp/perf-" + std::to_string(objcache::processId()) + ".map";
        std::ofstream out(path, std::ios::binary | std::ios::app);
        out << lines;
        out.flush();
        if (!out && !warned_) {
            warned_ = true;
            FE_LOG_WARNING("LLVM JIT: cannot append to " + path + "; JIT code stays unnamed for profilers");
        }
    }

private:
    std::mutex mutex_{};
    bool warned_{false};
};

void configureEventListeners(llvm::orc::RTDyldObjectLinkingLayer& object_layer)
{
    // NOTE: Some LLVM builds are sensitive to the lifetime of JITEventListener
    // instances (notably the GDB registration listener). Keeping listeners alive
    // for the full process lifetime avoids use-after-free / double-delete issues
    // when multiple JITEngine instances are created/destroyed.
    static llvm::JITEventListener* gdb_listener = llvm::JITEventListener::createGDBRegistrationListener();
    if (gdb_listener != nullptr) {
        object_layer.registerJITEventListener(*gdb_listener);
    }

    if (environment::enabled("SVMP_JIT_PERF_MAP")) {
        static llvm::JITEventListener* const perf_map_listener = []() {
            FE_LOG_INFO("LLVM JIT: naming JIT code for profilers in /tmp/perf-" +
                        std::to_string(objcache::processId()) + ".map (SVMP_JIT_PERF_MAP)");
            return new PerfMapListener();
        }();
        object_layer.registerJITEventListener(*perf_map_listener);
    }
}

[[nodiscard]] std::unique_ptr<llvm::orc::LLJIT> createLLJIT(const JITOptions& options,
                                                           const JITTargetSelection& target,
                                                           bool strict_fp_contraction,
                                                           std::string& out_target_triple,
                                                           std::string& out_data_layout,
                                                           llvm::ObjectCache* object_cache)
{
    auto jtmb = makeTargetMachineBuilder(target, options.optimization_level, strict_fp_contraction);
    out_target_triple = jtmb.getTargetTriple().str();

    llvm::orc::LLJITBuilder builder;
    builder.setJITTargetMachineBuilder(std::move(jtmb));
    builder.setObjectLinkingLayerCreator(
        [](llvm::orc::ExecutionSession& session,
           const llvm::Triple& triple)
            -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
            auto memory_manager = []() {
                return std::make_unique<llvm::SectionMemoryManager>();
            };
            auto object_layer =
                std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(
                    session, std::move(memory_manager));
            if (triple.isOSBinFormatCOFF()) {
                object_layer->setOverrideObjectFlagsWithResponsibilityFlags(
                    true);
                object_layer->setAutoClaimResponsibilityForObjectSymbols(true);
            }
            if (triple.isOSBinFormatELF() &&
                (triple.getArch() == llvm::Triple::ppc64 ||
                 triple.getArch() == llvm::Triple::ppc64le)) {
                object_layer->setAutoClaimResponsibilityForObjectSymbols(true);
            }
            configureEventListeners(*object_layer);
            return std::unique_ptr<llvm::orc::ObjectLayer>(
                std::move(object_layer));
        });
    if (object_cache != nullptr) {
        builder.setCompileFunctionCreator(
            [object_cache](llvm::orc::JITTargetMachineBuilder machine_builder)
                -> llvm::Expected<std::unique_ptr<
                    llvm::orc::IRCompileLayer::IRCompiler>> {
                auto target_machine = machine_builder.createTargetMachine();
                if (!target_machine) {
                    return target_machine.takeError();
                }
                return std::unique_ptr<
                    llvm::orc::IRCompileLayer::IRCompiler>(
                    std::make_unique<llvm::orc::TMOwningSimpleCompiler>(
                        std::move(*target_machine), object_cache));
            });
    }

    auto jit_expected = builder.create();
    if (!jit_expected) {
        FE_THROW(FEException, "LLVM JIT: LLJITBuilder::create failed: " +
                                  llvmErrorToString(jit_expected.takeError()));
    }

    auto jit = std::move(*jit_expected);
    out_data_layout = jit->getDataLayout().getStringRepresentation();

    configureProcessSymbolResolution(*jit);
    registerExternalCallSymbols(*jit);

    configureTransformLayer(jit->getIRTransformLayer(), options, target, strict_fp_contraction);

    return jit;
}
#endif

} // namespace

struct JITEngine::Impl {
#if SVMP_FE_ENABLE_LLVM_JIT
    JITOptions options{};
    ObjectCacheCounters object_cache_counters{};
    std::unique_ptr<llvm::ObjectCache> object_cache{};
    FileSystemObjectCache* filesystem_object_cache{nullptr};
    InMemoryObjectCache* in_memory_object_cache{nullptr};
    std::string object_cache_directory{};
    std::unique_ptr<llvm::orc::LLJIT> jit{};
    std::string target_triple{};
    std::string data_layout{};
    std::string cpu_name{};
    std::string cpu_features{};
    std::string codegen_options{};
#endif
};

std::unique_ptr<JITEngine> JITEngine::create(const JITOptions& options)
{
#if SVMP_FE_ENABLE_LLVM_JIT
    try {
        initializeLLVMOnce();

        auto engine = std::unique_ptr<JITEngine>(new JITEngine());
        engine->impl_ = std::make_unique<Impl>();
        engine->impl_->options = options;

        // JIT specialization parameters (max unroll, text budget, bpo,
        // optimization level) are derived automatically from the hardware
        // profile and calibration.  No runtime overrides needed.

        // Resolve the effective cache directory: an explicit
        // JITOptions::cache_directory wins; otherwise, when caching is
        // enabled, $SVMP_JIT_CACHE_DIR or ~/.cache/svMultiPhysics/jit_cache.
        const std::string effective_cache_dir =
            objcache::resolveCacheDirectory(options.cache_directory, options.cache_kernels);

        if (!effective_cache_dir.empty()) {
            const auto cache_dir =
                validatedObjectCacheDirectory(effective_cache_dir,
                                              llvmVersionString(),
                                              options.cache_diagnostics) /
                objcache::kFormatSubdirectory;
            engine->impl_->object_cache_directory = cache_dir.string();
            auto cache = std::make_unique<FileSystemObjectCache>(
                cache_dir, &engine->impl_->object_cache_counters);
            engine->impl_->filesystem_object_cache = cache.get();
            engine->impl_->object_cache = std::move(cache);
        } else if (options.cache_kernels) {
            auto cache = std::make_unique<InMemoryObjectCache>(
                &engine->impl_->object_cache_counters);
            engine->impl_->in_memory_object_cache = cache.get();
            engine->impl_->object_cache = std::move(cache);
        }

        // Log target overrides once per process, not once per engine.
        static std::atomic<bool> target_logged{false};
        const bool log_target = !target_logged.exchange(true);
        const JITTargetSelection target = selectJITTarget(log_target);
        const bool strict_fp_contraction = strictFPContractionRequested();

        std::string triple;
        std::string data_layout;
        auto jit = createLLJIT(options, target, strict_fp_contraction, triple, data_layout,
                               engine->impl_->object_cache.get());

        engine->impl_->jit = std::move(jit);
        engine->impl_->target_triple = std::move(triple);
        engine->impl_->data_layout = std::move(data_layout);
        engine->impl_->cpu_name = target.cpu_name;
        engine->impl_->cpu_features = target.cpu_features;
        engine->impl_->codegen_options = strict_fp_contraction ? "fp-contract=off" : "";

        {
            const auto& hw = hardwareProfile();
            FE_LOG_INFO("LLVM JIT: OrcJIT initialized (LLVM " + llvmVersionString() +
                        ", triple=" + engine->impl_->target_triple +
                        ", opt=" + std::to_string(sanitizeOptLevel(options.optimization_level)) +
                        ", vectorize=" + std::string(options.vectorize ? "true" : "false") +
                        ", fp_regs=" + std::to_string(hw.fp_register_count) +
                        ", simd=" + std::to_string(hw.simd_width_bytes * 8) + "b" +
                        ", target_aware=" + std::string(hw.target_aware_pipeline ? "true" : "false") +
                        ", max_fused_terms=" + std::to_string(hw.maxFusedTerms()) +
                        ", cpu=" + engine->impl_->cpu_name +
                        (target.generic_level ? std::string(" (SVMP_JIT_CPU)") : std::string()) +
                        (strict_fp_contraction ? std::string(", fp_contract=off") : std::string()) + ")");
        }

        return engine;
    } catch (const std::exception& e) {
        FE_LOG_WARNING(std::string("LLVM JIT: failed to initialize OrcJIT: ") + e.what());
        return {};
    }
#else
    (void)options;
    return {};
#endif
}

JITEngine::~JITEngine() = default;

bool JITEngine::available() const noexcept
{
    return impl_ != nullptr;
}

JITObjectCacheStats JITEngine::objectCacheStats() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    if (impl_ == nullptr) {
        return {};
    }
    return snapshotStats(impl_->object_cache_counters);
#else
    return {};
#endif
}

void JITEngine::resetObjectCacheStats()
{
#if SVMP_FE_ENABLE_LLVM_JIT
    if (impl_ == nullptr) {
        return;
    }
    resetCounters(impl_->object_cache_counters);
#endif
}

void JITEngine::addModule(llvm::orc::ThreadSafeModule&& module)
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    FE_THROW_IF(impl_ == nullptr || impl_->jit == nullptr, "JITEngine::addModule: engine is not available");

    auto err = impl_->jit->addIRModule(std::move(module));
    if (err) {
        FE_THROW(FEException, "LLVM JIT: addIRModule failed: " + llvmErrorToString(std::move(err)));
    }
#else
    (void)module;
    FE_THROW(FEException, "JITEngine::addModule: FE was built without LLVM JIT support");
#endif
}

JITEngine::SymbolAddress JITEngine::lookup(std::string_view name)
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    FE_THROW_IF(impl_ == nullptr || impl_->jit == nullptr, "JITEngine::lookup: engine is not available");

    auto sym_expected = impl_->jit->lookup(std::string(name));
    if (!sym_expected) {
        FE_THROW(FEException, "LLVM JIT: symbol lookup failed for '" + std::string(name) + "': " +
                                  llvmErrorToString(sym_expected.takeError()));
    }
#if LLVM_VERSION_MAJOR >= 15
    return static_cast<SymbolAddress>(sym_expected->getValue());
#else
    return static_cast<SymbolAddress>(sym_expected->getAddress());
#endif
#else
    (void)name;
    FE_THROW(FEException, "JITEngine::lookup: FE was built without LLVM JIT support");
#endif
}

bool JITEngine::tryLoadFromObjectCache(std::string_view name)
{
    return tryLoadFromObjectCache(name, std::span<const std::string>{});
}

bool JITEngine::tryLoadFromObjectCache(std::string_view name,
                                       std::span<const std::string> expected_symbols)
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (!impl_ || !impl_->jit || !impl_->object_cache) {
        return false;
    }

    std::unique_ptr<llvm::MemoryBuffer> buf;
    if (impl_->filesystem_object_cache != nullptr) {
        buf = impl_->filesystem_object_cache->getObjectById(
            name, expected_symbols);
    } else if (impl_->in_memory_object_cache != nullptr) {
        buf = impl_->in_memory_object_cache->getObjectById(name);
    }

    if (!buf) {
        return false;
    }

    auto object_or_error = llvm::object::ObjectFile::createObjectFile(buf->getMemBufferRef());
    if (!object_or_error) {
        llvm::consumeError(object_or_error.takeError());
        return false;
    }

    auto err = impl_->jit->getObjLinkingLayer().add(impl_->jit->getMainJITDylib(), std::move(buf));
    if (err) {
        llvm::consumeError(std::move(err));
        return false;
    }
    return true;
#else
    (void)name;
    (void)expected_symbols;
    return false;
#endif
}

bool JITEngine::tryLookup(std::string_view name, SymbolAddress& out) noexcept
{
#if SVMP_FE_ENABLE_LLVM_JIT
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (impl_ == nullptr || impl_->jit == nullptr) {
            return false;
        }

        auto sym_expected = impl_->jit->lookup(std::string(name));
        if (!sym_expected) {
            llvm::consumeError(sym_expected.takeError());
            return false;
        }

#if LLVM_VERSION_MAJOR >= 15
        out = static_cast<SymbolAddress>(sym_expected->getValue());
#else
        out = static_cast<SymbolAddress>(sym_expected->getAddress());
#endif
        return true;
    } catch (...) {
        return false;
    }
#else
    (void)name;
    (void)out;
    return false;
#endif
}

std::string JITEngine::targetTriple() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_ == nullptr) return {};
    return impl_->target_triple;
#else
    return {};
#endif
}

std::string JITEngine::dataLayoutString() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_ == nullptr) return {};
    return impl_->data_layout;
#else
    return {};
#endif
}

std::string JITEngine::cpuName() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_ == nullptr) return {};
    return impl_->cpu_name;
#else
    return {};
#endif
}

std::string JITEngine::objectCacheDirectory() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_ == nullptr) return {};
    return impl_->object_cache_directory;
#else
    return {};
#endif
}

std::string JITEngine::cpuFeaturesString() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_ == nullptr) return {};
    return impl_->cpu_features;
#else
    return {};
#endif
}

std::string JITEngine::codegenOptionsString() const
{
#if SVMP_FE_ENABLE_LLVM_JIT
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_ == nullptr) return {};
    return impl_->codegen_options;
#else
    return {};
#endif
}

} // namespace jit
} // namespace forms
} // namespace FE
} // namespace svmp
