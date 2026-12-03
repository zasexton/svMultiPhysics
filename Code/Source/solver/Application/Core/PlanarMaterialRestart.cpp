/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Application/Core/PlanarMaterialRestart.h"
#include "Application/Core/SimulationBuilder.h"
#include "FE/Assembly/MeshAccess.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialTransport.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace application::core {
namespace {
using namespace svmp;
using namespace svmp::FE;
namespace fs = std::filesystem;
using Words = std::vector<std::uint64_t>;
using View = std::span<const std::uint64_t>;
using Comm = systems::CollectiveCommunicator;
constexpr std::uint64_t first_format = 0x53564d5046525331ull; // SVMPFRS1
constexpr std::uint64_t lexical_format = 0x53564d5046525332ull; // SVMPFRS2
constexpr std::uint64_t current_format = 0x53564d5046525333ull; // SVMPFRS3

template <class F>
void collective(const Comm& comm, const char* operation, F&& work)
{
    std::exception_ptr failure;
    try { work(); } catch (...) { failure = std::current_exception(); }
    systems::requireCollectivePhasePreparation(failure, comm, operation);
}

void append(Words& dst, View values)
{
    dst.push_back(values.size());
    dst.insert(dst.end(), values.begin(), values.end());
}

void append(Words& dst, const std::string& text)
{
    dst.push_back(text.size());
    for (unsigned char c : text) dst.push_back(c);
}

std::uint64_t take(View& words)
{
    if (words.empty()) throw std::invalid_argument("truncated material restart file");
    const auto result = words.front();
    words = words.subspan(1);
    return result;
}

View takeBlock(View& words)
{
    const auto n = take(words);
    if (n > words.size()) throw std::invalid_argument("truncated material restart section");
    const auto result = words.first(n);
    words = words.subspan(n);
    return result;
}

std::string takeString(View& words)
{
    const auto block = takeBlock(words);
    std::string result;
    result.reserve(block.size());
    for (const auto c : block) {
        if (!c || c > 255) throw std::invalid_argument("invalid name in material restart file");
        result.push_back(static_cast<char>(c));
    }
    return result;
}

std::uint64_t bits(double value) { return std::bit_cast<std::uint64_t>(value); }
double number(std::uint64_t value) { return std::bit_cast<double>(value); }

void validate(const PlanarMaterialRestart& s)
{
    if (s.accepted_step < 1 || !std::isfinite(s.map_elapsed) || s.map_elapsed <= 0 ||
        !std::isfinite(s.next_dt) || s.next_dt <= 0 || !std::isfinite(s.spectral_radius) ||
        !std::isfinite(s.density) || s.density <= 0 || s.geometry.empty() ||
        s.history.empty() || s.background.empty())
        throw std::invalid_argument("invalid accepted material restart state");
    for (const auto& [key, volume] : s.initial_wet_volume)
        if (key.empty() || !std::isfinite(volume) || volume < 0)
            throw std::invalid_argument("invalid initial wet volume in material restart");
    for (const auto& output : s.outputs)
        if (!std::isfinite(output.time) || output.file.empty())
            throw std::invalid_argument("invalid time-series entry in material restart");
}

fs::path relativeTo(const fs::path& absolute_path, const fs::path& directory)
{
    const auto target = fs::weakly_canonical(absolute_path);
    const auto relative = target.lexically_relative(fs::weakly_canonical(directory));
    return relative.empty() ? target : relative;
}

Words encode(const PlanarMaterialRestart& s, const fs::path& prefix)
{
    validate(s);
    Words w{current_format, s.scheme, bits(s.spectral_radius), bits(s.density), bits(s.map_elapsed), bits(s.next_dt),
            static_cast<std::uint64_t>(s.accepted_step), s.maintenance_sequence, s.energy_sequence,
            s.energy_history_contiguous};
    for (const auto* block : {&s.geometry, &s.history, &s.background}) append(w, *block);
    w.push_back(s.initial_wet_volume.size());
    for (const auto& [key, volume] : s.initial_wet_volume) {
        append(w, key);
        w.push_back(bits(volume));
    }
    append(w, s.output_directory ? relativeTo(fs::absolute(*s.output_directory), fs::absolute(prefix).parent_path()).generic_string()
                                 : std::string{});
    w.push_back(s.outputs.size());
    for (const auto& output : s.outputs) {
        w.push_back(bits(output.time));
        w.push_back(output.part);
        append(w, output.file);
    }
    w.push_back(systems::planarMaterialWordDigest(w));
    return w;
}

PlanarMaterialRestart decode(View w)
{
    if (w.size() < 16 || w.back() != systems::planarMaterialWordDigest(w.first(w.size() - 1)))
        throw std::invalid_argument("corrupt or incomplete material restart file");
    w = w.first(w.size() - 1);
    const auto format = take(w);
    if (format != first_format && format != lexical_format && format != current_format)
        throw std::invalid_argument("unrecognized material restart format");
    PlanarMaterialRestart s;
    s.scheme = take(w);
    s.spectral_radius = number(take(w));
    s.density = number(take(w));
    s.map_elapsed = number(take(w));
    s.next_dt = number(take(w));
    const auto step = take(w);
    if (step > std::numeric_limits<int>::max()) throw std::invalid_argument("invalid material restart step");
    s.accepted_step = static_cast<int>(step);
    s.maintenance_sequence = take(w);
    s.energy_sequence = take(w);
    const auto contiguous = take(w);
    if (contiguous > 1) throw std::invalid_argument("invalid material energy history flag");
    s.energy_history_contiguous = contiguous != 0;
    for (auto* block : {&s.geometry, &s.history, &s.background}) {
        const auto data = takeBlock(w);
        block->assign(data.begin(), data.end());
    }
    const auto volumes = take(w);
    for (std::uint64_t i = 0; i < volumes; ++i) {
        const auto key = takeString(w);
        if (!s.initial_wet_volume.emplace(key, number(take(w))).second)
            throw std::invalid_argument("duplicate initial wet volume in material restart");
    }
    if (format != first_format) {
        const auto directory = takeString(w);
        if (!directory.empty()) s.output_directory = fs::path(directory);
        s.legacy_lexical_output_directory = format == lexical_format;
    }
    const auto outputs = take(w);
    for (std::uint64_t i = 0; i < outputs; ++i) {
        const auto time = number(take(w));
        const auto part = take(w);
        if (part > std::numeric_limits<unsigned>::max()) throw std::invalid_argument("invalid restart output part");
        s.outputs.push_back({time, takeString(w), static_cast<unsigned>(part)});
    }
    if (!w.empty()) throw std::invalid_argument("trailing data in material restart file");
    validate(s);
    return s;
}

void littleEndian(Words& words)
{
    if constexpr (std::endian::native != std::endian::little)
        for (auto& word : words) {
            auto bytes = std::bit_cast<std::array<unsigned char, 8>>(word);
            std::reverse(bytes.begin(), bytes.end());
            word = std::bit_cast<std::uint64_t>(bytes);
        }
}

Words readFile(const fs::path& path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open material restart file " + path.string());
    const std::streamoff bytes = input.tellg();
    if (bytes <= 0 || bytes % 8 != 0 || bytes / 8 > std::numeric_limits<int>::max())
        throw std::runtime_error("invalid material restart file size");
    Words words(static_cast<std::size_t>(bytes / 8));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(words.data()), bytes);
    if (!input) throw std::runtime_error("cannot read complete material restart file " + path.string());
    littleEndian(words);
    return words;
}

#ifndef _WIN32
void syncPath(const fs::path& path, bool directory)
{
    const int fd = ::open(path.c_str(), O_RDONLY | (directory ? O_DIRECTORY : 0));
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
    int result;
    do { result = ::fsync(fd); } while (result < 0 && errno == EINTR);
    const int sync_error = errno;
    const int closed = ::close(fd);
    if (result < 0) throw std::system_error(sync_error, std::generic_category(), path.string());
    if (closed < 0) throw std::system_error(errno, std::generic_category(), path.string());
}
#endif

void syncFile(const fs::path& path)
{
#ifdef _WIN32
    const auto handle = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) throw std::system_error(GetLastError(), std::system_category(), path.string());
    const bool flushed = FlushFileBuffers(handle);
    const auto error = GetLastError();
    CloseHandle(handle);
    if (!flushed) throw std::system_error(error, std::system_category(), path.string());
#else
    syncPath(path, false);
#endif
}

void publishName(const fs::path& temporary, const fs::path& final)
{
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), final.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::system_error(GetLastError(), std::system_category(), final.string());
#else
    fs::rename(temporary, final);
#endif
}

void createRestartDirectory(const fs::path& directory)
{
    if (directory.empty() || fs::is_directory(directory)) return;
    createRestartDirectory(directory.parent_path());
    fs::create_directory(directory);
#ifndef _WIN32
    syncPath(fs::absolute(directory).parent_path(), true);
#endif
}

void publish(const fs::path& prefix, bool overwrite, int step, Words words)
{
    if (prefix.filename().empty()) throw std::invalid_argument("material restart requires a filename prefix");
    createRestartDirectory(prefix.parent_path());
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path tmp;
    for (std::size_t attempt = 0; ; ++attempt) {
        tmp = prefix.string() + ".tmp-" + std::to_string(stamp) + "-" + std::to_string(attempt);
        if (fs::create_directory(tmp)) break;
    }
    struct Cleanup {
        fs::path own_directory;
        ~Cleanup() { std::error_code ignored; fs::remove_all(own_directory, ignored); }
    } cleanup{tmp};
    const auto data = tmp / "checkpoint";
    littleEndian(words);
    std::ofstream stream(data, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 8));
    stream.close();
    syncFile(data);
    if (!overwrite) {
        std::ostringstream suffix;
        suffix << '_' << std::setfill('0') << std::setw(3) << step << ".bin";
        const auto numbered = tmp / "numbered";
        std::error_code ec;
        fs::create_hard_link(data, numbered, ec);
        if (ec) {
            fs::copy_file(data, numbered);
            syncFile(numbered);
        }
        publishName(numbered, prefix.string() + suffix.str());
    }
    publishName(data, prefix.string() + "_last.bin");
#ifndef _WIN32
    syncPath(fs::absolute(prefix).parent_path(), true);
#endif
}

struct BackgroundVertices {
    std::size_t components{};
    std::vector<std::uint64_t> local;
    std::map<std::uint64_t, GlobalIndex> rows;
};

BackgroundVertices backgroundVertices(const SimulationComponents& sim, FieldId phi, const Comm& comm)
{
    const auto& system = *sim.fe_system;
    const auto& mesh = *sim.primary_mesh;
    BackgroundVertices result;
    Words owned;
    collective(comm, "identify material restart background vertices", [&] {
        const auto& field = system.fieldDofHandler(phi);
        const auto* entities = field.getEntityDofMap();
        const auto& name = system.fieldRecord(phi).name;
        if (!entities) throw std::invalid_argument("material restart requires a background P1 field");
        if (mesh.has_field(EntityKind::Vertex, name)) {
            const auto handle = mesh.field_handle(EntityKind::Vertex, name);
            if (mesh.field_type(handle) != FieldScalarType::Float64)
                throw std::invalid_argument("material restart background field must be Float64");
            result.components = mesh.field_components(handle);
        }
        const assembly::MeshAccess access(mesh);
        for (GlobalIndex i = 0; i < access.numVertices(); ++i) {
            const auto rows = entities->getVertexDofs(i);
            const auto gid = static_cast<std::uint64_t>(access.vertexGlobalId(i));
            if (rows.size() != 1) throw std::invalid_argument("material restart requires one scalar row per vertex");
            result.local.push_back(gid);
            owned.insert(owned.end(), {gid, static_cast<std::uint64_t>(rows.front())});
        }
    });
    const auto [lo, hi] = systems::collectiveMinMaxUint64(result.components, comm);
    if (lo != hi) throw std::invalid_argument("material restart background field width differs across ranks");
    const auto all = systems::collectiveGatherWords(owned, comm, "material restart background numbering");
    collective(comm, "validate material restart background numbering", [&] {
        const auto n = static_cast<std::size_t>(system.fieldDofHandler(phi).getNumDofs());
        std::vector<bool> used(n, false);
        for (std::size_t i = 0; i < all.size(); i += 2) {
            const auto row = all[i + 1];
            if (row >= n) throw std::invalid_argument("material restart background row is out of range");
            const auto [it, fresh] = result.rows.emplace(all[i], static_cast<GlobalIndex>(row));
            if (static_cast<std::uint64_t>(it->second) != row || (fresh && used[row]))
                throw std::invalid_argument("material restart background numbering is inconsistent");
            used[row] = true;
        }
        if (result.rows.size() != n) throw std::invalid_argument("incomplete material restart background numbering");
    });
    return result;
}
} // namespace

void prepareMaterialRestartDirectory(const fs::path& directory, const Comm& comm)
{
    collective(comm, "prepare material restart output directory", [&] {
        if (comm.rank() == 0) createRestartDirectory(directory);
    });
}

void writePlanarMaterialRestart(const std::filesystem::path& prefix, bool overwrite,
                               const PlanarMaterialRestart& state, const Comm& comm)
{
    collective(comm, "publish accepted material restart file", [&] {
        if (comm.rank() == 0) publish(prefix, overwrite, state.accepted_step, encode(state, prefix));
    });
}

PlanarMaterialRestart readPlanarMaterialRestart(const std::filesystem::path& prefix, const Comm& comm)
{
    Words root;
    collective(comm, "read accepted material restart file", [&] {
        if (comm.rank() == 0) root = readFile(prefix.string() + "_last.bin");
    });
    const auto words = systems::collectiveGatherWords(root, comm, "distribute accepted material restart");
    PlanarMaterialRestart state;
    collective(comm, "decode accepted material restart", [&] { state = decode(words); });
    return state;
}

std::size_t restoreMaterialOutputCollection(VtkTimeSeriesCollection& collection, const PlanarMaterialRestart& state,
                                           const fs::path& prefix, const Comm& comm)
{
    std::size_t missing = 0;
    collective(comm, "restore material output references", [&] {
        if (comm.rank() != 0) return;
        const auto destination = fs::absolute(collection.pvd_path).parent_path();
        std::vector<fs::path> directories;
        if (state.output_directory) {
            if (state.legacy_lexical_output_directory)
                directories.push_back((fs::absolute(prefix).parent_path() / *state.output_directory).lexically_normal());
            directories.push_back(fs::canonical(prefix.string() + "_last.bin").parent_path() / *state.output_directory);
        }
        directories.push_back(destination);
        collection.entries.clear();
        for (auto entry : state.outputs) {
            const auto origin = std::ranges::find_if(directories, [&](const auto& directory) {
                return fs::is_regular_file(directory / entry.file);
            });
            if (origin == directories.end()) {
                ++missing;
                continue;
            }
            entry.file = relativeTo(*origin / entry.file, destination).generic_string();
            collection.entries.push_back(std::move(entry));
        }
    });
    return missing;
}

std::vector<std::uint64_t> packMaterialBackgroundField(const SimulationComponents& sim, FieldId phi)
{
    const auto& system = *sim.fe_system;
    const auto& mesh = *sim.primary_mesh;
    const Comm comm(systems::activeMeshCommunicator(system));
    const auto vertices = backgroundVertices(sim, phi, comm);
    const auto width = vertices.components + 2;
    Words local, result;
    collective(comm, "capture material restart background values", [&] {
        const auto& name = system.fieldRecord(phi).name;
        const auto coefficients = system.prescribedFieldCoefficients(phi);
        if (coefficients.size() != vertices.rows.size())
            throw std::invalid_argument("incomplete prescribed background field at material restart");
        const auto* data = vertices.components ? mesh.field_data_as<double>(mesh.field_handle(EntityKind::Vertex, name)) : nullptr;
        for (std::size_t i = 0; i < vertices.local.size(); ++i) {
            const auto id = vertices.local[i];
            local.push_back(id);
            local.push_back(bits(coefficients[vertices.rows.at(id)]));
            for (std::size_t c = 0; c < vertices.components; ++c) local.push_back(bits(data[i * vertices.components + c]));
        }
    });
    const auto all = systems::collectiveGatherWords(local, comm, "material restart vertex values");
    collective(comm, "order material restart background values", [&] {
        std::map<std::uint64_t, View> ordered;
        for (std::size_t i = 0; i < all.size(); i += width) {
            const auto values = View(all).subspan(i, width);
            const auto [it, fresh] = ordered.emplace(values.front(), values);
            if (!fresh && !std::ranges::equal(it->second, values))
                throw std::invalid_argument("material restart background values differ on a shared vertex");
        }
        append(result, system.fieldRecord(phi).name);
        result.push_back(vertices.components);
        for (const auto& [id, values] : ordered) result.insert(result.end(), values.begin(), values.end());
    });
    return result;
}

void restoreMaterialBackgroundField(SimulationComponents& sim, FieldId phi, View words)
{
    auto& system = *sim.fe_system;
    auto& mesh = *sim.primary_mesh;
    const Comm comm(systems::activeMeshCommunicator(system));
    const auto vertices = backgroundVertices(sim, phi, comm);
    const auto& name = system.fieldRecord(phi).name;
    std::vector<Real> coefficients, mesh_values;
    collective(comm, "restore material restart background values", [&] {
        if (takeString(words) != name || take(words) != vertices.components)
            throw std::invalid_argument("material restart background field schema differs");
        const auto width = vertices.components + 2;
        if (words.size() % width || words.size() / width != vertices.rows.size())
            throw std::invalid_argument("material restart background field has a different vertex set");
        std::map<std::uint64_t, View> values;
        coefficients.resize(vertices.rows.size());
        for (const auto& [id, row] : vertices.rows) {
            if (take(words) != id) throw std::invalid_argument("material restart background vertex identity differs");
            coefficients[row] = number(take(words));
            if (!std::isfinite(coefficients[row])) throw std::invalid_argument("nonfinite prescribed material field");
            values[id] = words.first(vertices.components);
            words = words.subspan(vertices.components);
        }
        for (const auto id : vertices.local)
            for (const auto value : values.at(id)) mesh_values.push_back(number(value));
    });
    collective(comm, "install material restart background values", [&] {
        system.setPrescribedFieldCoefficients(phi, coefficients);
        if (!mesh_values.empty()) {
            auto* data = mesh.field_data_as<double>(mesh.field_handle(EntityKind::Vertex, name));
            std::copy(mesh_values.begin(), mesh_values.end(), data);
        }
    });
}
} // namespace application::core
