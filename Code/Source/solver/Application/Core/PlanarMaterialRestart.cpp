/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Application/Core/PlanarMaterialRestart.h"
#include "Application/Core/SimulationBuilder.h"
#include "FE/Assembly/MeshAccess.h"
#include "FE/Core/WordDigest.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/TimeHistoryCheckpoint.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <charconv>
#include <set>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <tuple>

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
constexpr std::uint64_t physical_format = 0x53564d5046525333ull; // SVMPFRS3
constexpr std::uint64_t policy_format = 0x53564d5046525334ull; // SVMPFRS4
constexpr std::uint64_t budget_format = 0x53564d5046525335ull; // SVMPFRS5
constexpr std::uint64_t scalar_endpoint_format = 0x53564d5046525336ull; // SVMPFRS6
constexpr std::uint64_t integrator_identity_format = 0x53564d5046525337ull; // SVMPFRS7
using IdentityWords = std::vector<std::uint64_t>;
using TwoWordIntegrator = PlanarMaterialRestartTwoWordIntegrator;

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

void appendBytes(Words& words, std::string_view bytes)
{
    words.push_back(bytes.size());
    for (std::size_t offset = 0; offset < bytes.size(); offset += 8) {
        std::uint64_t word{};
        for (std::size_t j = 0; j < std::min<std::size_t>(8, bytes.size()-offset); ++j)
            word |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[offset+j])) << (8*j);
        words.push_back(word);
    }
}

std::string takeBytes(View& words)
{
    const auto count = take(words);
    const auto n = count / 8 + (count % 8 != 0);
    if (n > words.size() || (count % 8 && (words[n-1] >> (8*(count%8))) != 0))
        throw std::invalid_argument("invalid packed scalar history in material restart");
    std::string bytes(static_cast<std::size_t>(count), '\0');
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<char>((words[i/8] >> (8*(i%8))) & 255);
    words = words.subspan(n);
    return bytes;
}

std::string_view csvHeader(std::string_view bytes)
{
    const auto end = bytes.find('\n');
    if (end == bytes.npos) throw std::invalid_argument("incomplete scalar history header");
    auto header = bytes.substr(0, end);
    if (header.ends_with('\r')) header.remove_suffix(1);
    return header;
}

std::string_view csvField(std::string_view& row)
{
    const auto comma = row.find(',');
    const auto value = row.substr(0, comma);
    row = comma == row.npos ? std::string_view{} : row.substr(comma+1);
    return value;
}

template<class T> T csvNumber(std::string_view text)
{
    if (text.empty()) throw std::invalid_argument("empty scalar history value");
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data()+text.size(), value);
    if (error != std::errc{} || end != text.data()+text.size())
        throw std::invalid_argument("invalid number in scalar history");
    return value;
}

struct AcceptedCsvPrefix {
    std::size_t size, rows;
    int last_step;
    double last_time;
};

// Keep the original bytes. A live file can contain later steps from an abandoned branch.
AcceptedCsvPrefix acceptedCsvPrefix(std::string_view bytes, int accepted_step, double accepted_time, bool archived)
{
    auto names = csvHeader(bytes);
    if (names.ends_with(',') || csvField(names) != "step" || csvField(names) != "time")
        throw std::invalid_argument("invalid scalar history header");
    std::set<std::string_view> columns{"step", "time"};
    while (!names.empty()) {
        const auto name = csvField(names);
        if (name.find_first_not_of(" \t") == name.npos || name.find_first_of("\"\r\n") != name.npos ||
            name.find('\0') != name.npos || !columns.insert(name).second)
            throw std::invalid_argument("invalid scalar history column");
    }
    std::size_t offset = bytes.find('\n')+1;
    std::size_t rows = 0;
    int last_step = 0;
    double last_time = -std::numeric_limits<double>::infinity();
    while (offset < bytes.size()) {
        const auto end = bytes.find('\n', offset);
        auto row = bytes.substr(offset, end == bytes.npos ? bytes.npos : end-offset);
        if (row.ends_with('\r')) row.remove_suffix(1);
        const auto count = static_cast<std::size_t>(std::count(row.begin(),row.end(),','))+1;
        const auto step = csvNumber<int>(csvField(row));
        if (!archived && step > accepted_step) break;
        if (end == bytes.npos || count != columns.size())
            throw std::invalid_argument("incomplete row or wrong scalar history schema");
        const auto time = csvNumber<double>(csvField(row));
        if (step <= last_step || step > accepted_step || !std::isfinite(time) || time <= last_time ||
            (step == accepted_step ? time != accepted_time : time >= accepted_time))
            throw std::invalid_argument("scalar history step or time disagrees with the material checkpoint");
        for (std::size_t i=2; i<count; ++i) (void)csvNumber<double>(csvField(row));
        last_step = step;
        last_time = time;
        ++rows;
        offset = end+1;
    }
    if (archived && last_step != accepted_step)
        throw std::invalid_argument("archived scalar history does not end at the material checkpoint");
    return {offset, rows, last_step, last_time};
}

double number(std::uint64_t value) { return std::bit_cast<double>(value); }

void validate(const PlanarMaterialRestart& s)
{
    const auto* identity = std::get_if<IdentityWords>(&s.integrator);
    const auto* two_words = std::get_if<TwoWordIntegrator>(&s.integrator);
    if (s.accepted_step < 1 || !std::isfinite(s.map_elapsed) || s.map_elapsed <= 0 ||
        !std::isfinite(s.next_dt) || s.next_dt <= 0 || (identity && identity->empty()) ||
        (two_words && !std::isfinite(two_words->spectral_radius)) ||
        !std::isfinite(s.density) || s.density <= 0 || s.geometry.empty() ||
        s.history.empty() || s.background.empty())
        throw std::invalid_argument("invalid accepted material restart state");
    if (identity && (!s.policy || !s.policy->budget_origin || !s.scalar_endpoint))
        throw std::invalid_argument("material restart identity words require the schedule, step budget origin and "
                                    "retained scalar endpoint");
    if (s.policy && (!(s.policy->nominal_dt > 0) || !std::isfinite(s.policy->nominal_dt) ||
                     !std::isfinite(s.policy->accepted_time) || s.policy->controller.empty()))
        throw std::invalid_argument("invalid material restart schedule");
    if (s.policy && s.policy->budget_origin) {
        const auto& origin = *s.policy->budget_origin;
        if (origin.step < 0 || origin.step > s.accepted_step || !std::isfinite(origin.time) ||
            (origin.step == s.accepted_step ? origin.time != s.policy->accepted_time : origin.time >= s.policy->accepted_time))
            throw std::invalid_argument("invalid material restart step budget origin");
    }
    if (s.scalar_endpoint) {
        const auto [step, time] = *s.scalar_endpoint;
        if (!s.policy || !s.policy->budget_origin || step < 0 || step > s.accepted_step || !std::isfinite(time) ||
            s.scalar_history.has_value() != (step > 0) ||
            (step == 0 ? time != 0. : (step == s.accepted_step ? time != s.policy->accepted_time : time >= s.policy->accepted_time)))
            throw std::invalid_argument("invalid retained scalar endpoint in material restart");
    }
    if (s.scalar_history) {
        if (!s.policy) throw std::invalid_argument("scalar history requires a material restart schedule");
        const auto endpoint = s.scalar_endpoint.value_or(PlanarMaterialStepTime{s.accepted_step, s.policy->accepted_time});
        (void)acceptedCsvPrefix(*s.scalar_history, endpoint.step, endpoint.time, true);
    }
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
    Words w;
    if (const auto* identity = std::get_if<IdentityWords>(&s.integrator)) {
        w.push_back(integrator_identity_format);
        appendCanonicalSequence(w, *identity, appendCanonicalWord);
    } else {
        // The two words keep the format of the sections present.
        auto format = physical_format;
        if (s.policy) format = s.policy->budget_origin ? budget_format : policy_format;
        if (s.scalar_endpoint) format = scalar_endpoint_format;
        const auto& two_words = std::get<TwoWordIntegrator>(s.integrator);
        w.insert(w.end(), {format, two_words.scheme, canonicalRealWord(two_words.spectral_radius)});
    }
    w.insert(w.end(), {canonicalRealWord(s.density), canonicalRealWord(s.map_elapsed), canonicalRealWord(s.next_dt),
                       static_cast<std::uint64_t>(s.accepted_step), s.maintenance_sequence, s.energy_sequence,
                       s.energy_history_contiguous});
    for (const auto* block : {&s.geometry, &s.history, &s.background})
        appendCanonicalSequence(w, *block, appendCanonicalWord);
    w.push_back(s.initial_wet_volume.size());
    for (const auto& [key, volume] : s.initial_wet_volume) {
        appendCanonicalString(w, key);
        w.push_back(canonicalRealWord(volume));
    }
    appendCanonicalString(
        w, s.output_directory
               ? relativeTo(fs::absolute(*s.output_directory), fs::absolute(prefix).parent_path()).generic_string()
               : std::string{});
    w.push_back(s.outputs.size());
    for (const auto& output : s.outputs) {
        w.push_back(canonicalRealWord(output.time));
        w.push_back(output.part);
        appendCanonicalString(w, output.file);
    }
    if (s.policy) {
        w.push_back(canonicalRealWord(s.policy->nominal_dt));
        w.push_back(canonicalRealWord(s.policy->accepted_time));
        appendCanonicalString(w, s.policy->controller);
        w.push_back(s.scalar_history.has_value());
        if (s.scalar_history) appendBytes(w, *s.scalar_history);
        if (s.policy->budget_origin) {
            w.push_back(static_cast<std::uint64_t>(s.policy->budget_origin->step));
            w.push_back(canonicalRealWord(s.policy->budget_origin->time));
        }
        if (s.scalar_endpoint) {
            w.push_back(static_cast<std::uint64_t>(s.scalar_endpoint->step));
            w.push_back(canonicalRealWord(s.scalar_endpoint->time));
        }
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
    if (format < first_format || format > integrator_identity_format)
        throw std::invalid_argument("unrecognized material restart format");
    PlanarMaterialRestart s;
    if (format == integrator_identity_format) {
        const auto identity = takeBlock(w);
        s.integrator = IdentityWords(identity.begin(), identity.end());
    } else {
        const auto scheme = take(w);
        s.integrator = TwoWordIntegrator{scheme, number(take(w))};
    }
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
    if (format >= policy_format) {
        s.policy = PlanarMaterialRestartPolicy{number(take(w)), number(take(w)), takeString(w)};
        const auto has_csv = take(w);
        if (has_csv > 1) throw std::invalid_argument("invalid scalar history flag in material restart");
        if (has_csv) s.scalar_history = takeBytes(w);
        if (format >= budget_format) {
            const auto origin_step = take(w);
            if (origin_step > step) throw std::invalid_argument("invalid material restart step budget origin");
            s.policy->budget_origin = PlanarMaterialScheduleOrigin{static_cast<int>(origin_step), number(take(w))};
        }
        if (format >= scalar_endpoint_format) {
            const auto scalar_step = take(w);
            if (scalar_step > step) throw std::invalid_argument("invalid retained scalar endpoint in material restart");
            s.scalar_endpoint = PlanarMaterialStepTime{static_cast<int>(scalar_step), number(take(w))};
        }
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

struct StagingDirectory {
    fs::path path;
    explicit StagingDirectory(const fs::path& target)
    {
        createRestartDirectory(target.parent_path());
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (std::size_t i = 0; ; ++i) {
            path = target.string() + ".tmp-" + std::to_string(stamp) + "-" + std::to_string(i);
            if (fs::create_directory(path)) break;
        }
    }
    ~StagingDirectory() { std::error_code ignored; fs::remove_all(path, ignored); }
};

std::string readCsv(const fs::path& path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    const std::streamoff size = input.tellg();
    if (size < 0) throw std::runtime_error("cannot read scalar history " + path.string());
    std::string bytes(static_cast<std::size_t>(size), '\0');
    input.seekg(0);
    input.read(bytes.data(), size);
    return bytes;
}

std::vector<fs::path> outputOrigins(const PlanarMaterialRestart& state, const fs::path& prefix)
{
    std::vector<fs::path> origins;
    if (state.output_directory) {
        if (state.legacy_lexical_output_directory)
            origins.push_back((fs::absolute(prefix).parent_path() / *state.output_directory).lexically_normal());
        origins.push_back(fs::canonical(prefix.string() + "_last.bin").parent_path() / *state.output_directory);
    }
    return origins;
}

void publish(const fs::path& prefix, bool overwrite, int step, Words words)
{
    if (prefix.filename().empty()) throw std::invalid_argument("material restart requires a filename prefix");
    const StagingDirectory staging(prefix);
    const auto& tmp = staging.path;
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
    systems::runCollectivePreparation(comm, "identify material restart background vertices", [&] {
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
    systems::runCollectivePreparation(comm, "validate material restart background numbering", [&] {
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
    systems::runCollectivePreparation(comm, "prepare material restart output directory", [&] {
        if (comm.rank() == 0) createRestartDirectory(directory);
    });
}

void writePlanarMaterialRestart(const std::filesystem::path& prefix, bool overwrite,
                               const PlanarMaterialRestart& state, const Comm& comm)
{
    systems::runCollectivePreparation(comm, "publish accepted material restart file", [&] {
        if (comm.rank() == 0) publish(prefix, overwrite, state.accepted_step, encode(state, prefix));
    });
}

bool materialRestartIntegratorMatches(const PlanarMaterialRestart& state, const timestepping::TimeLoopOptions& options)
{
    if (const auto* identity = std::get_if<IdentityWords>(&state.integrator))
        return timestepping::integratorIdentityWordsMatch(options, *identity);
    const auto& two_words = std::get<TwoWordIntegrator>(state.integrator);
    return timestepping::integratorWordsMatch(options, two_words.scheme, two_words.spectral_radius);
}

PlanarMaterialRestart readPlanarMaterialRestart(const std::filesystem::path& prefix, const Comm& comm)
{
    Words root;
    systems::runCollectivePreparation(comm, "read accepted material restart file", [&] {
        if (comm.rank() == 0) root = readFile(prefix.string() + "_last.bin");
    });
    const auto words = systems::collectiveGatherWords(root, comm, "distribute accepted material restart");
    PlanarMaterialRestart state;
    systems::runCollectivePreparation(comm, "decode accepted material restart", [&] { state = decode(words); });
    return state;
}

std::size_t restoreMaterialOutputCollection(VtkTimeSeriesCollection& collection, const PlanarMaterialRestart& state,
                                           const fs::path& prefix, const Comm& comm)
{
    std::size_t missing = 0;
    systems::runCollectivePreparation(comm, "restore material output references", [&] {
        if (comm.rank() != 0) return;
        const auto destination = fs::absolute(collection.pvd_path).parent_path();
        auto directories = outputOrigins(state, prefix);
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

namespace {
RetainedMaterialScalarHistory recoverLegacyScalars(const PlanarMaterialRestart& state, const fs::path& prefix,
    double accepted_time, const fs::path& destination, const std::optional<std::string>& current,
    std::optional<std::string_view> schema)
{
    RetainedMaterialScalarHistory result;
    std::exception_ptr invalid_history;
    std::optional<AcceptedCsvPrefix> best;
    const auto rank = [&](const AcceptedCsvPrefix& p) {
        return std::tuple{p.last_step == state.accepted_step, p.rows, p.last_step};
    };
    const auto consider = [&](const std::string& bytes) {
        try {
            if (schema && csvHeader(bytes) != *schema) return;
            const auto candidate = acceptedCsvPrefix(bytes, state.accepted_step, accepted_time, false);
            if (!best || rank(candidate) > rank(*best)) {
                best = candidate;
                if (candidate.rows != 0) {
                    result.endpoint = {candidate.last_step, candidate.last_time};
                    result.bytes = bytes.substr(0, candidate.size);
                }
            }
        } catch (const std::invalid_argument&) {
            if (!invalid_history) invalid_history = std::current_exception();
        }
    };
    if (!state.policy) {
        auto origins = outputOrigins(state, prefix);
        origins.push_back(fs::canonical(prefix.string() + "_last.bin").parent_path());
        for (const auto& origin : origins) {
            const auto file = origin / "scalar_history.csv";
            if (fs::is_regular_file(file)) consider(readCsv(file));
            // Positive, strictly increasing step indices make this a complete prefix through the checkpoint.
            if (best && best->rows == static_cast<std::size_t>(state.accepted_step)) return result;
        }
    }
    if (current) consider(*current);
    // An active writer already checked the destination's schema before choosing any source.
    else if (!schema && fs::is_regular_file(destination)) consider(readCsv(destination));
    if (!best && invalid_history && schema) std::rethrow_exception(invalid_history);
    return result;
}
} // namespace

RetainedMaterialScalarHistory retainMaterialScalarHistory(const fs::path& destination,
    const PlanarMaterialRestart& state, const fs::path& prefix, double accepted_time, const Comm& comm)
{
    RetainedMaterialScalarHistory result;
    systems::runCollectivePreparation(comm, "retain scalar observations across disabled output", [&] {
        if (comm.rank() != 0) return;
        if (state.scalar_endpoint || state.scalar_history) {
            result.endpoint = state.scalar_endpoint.value_or(PlanarMaterialStepTime{state.accepted_step, accepted_time});
            result.bytes = state.scalar_history;
        } else {
            result = recoverLegacyScalars(state, prefix, accepted_time, destination, std::nullopt, std::nullopt);
        }
    });
    return result;
}

std::string restoreMaterialScalarHistory(const fs::path& destination, const std::string& header,
    const PlanarMaterialRestart& state, const fs::path& prefix, double accepted_time, const Comm& comm,
    bool& new_segment)
{
    std::string restored;
    new_segment = false;
    systems::runCollectivePreparation(comm, "restore accepted scalar history", [&] {
        if (comm.rank() != 0) return;
        const auto schema = csvHeader(header);
        std::optional<std::string> current;
        if (fs::exists(destination)) {
            current = readCsv(destination);
            if (csvHeader(*current) != schema)
                throw std::invalid_argument("incompatible scalar history schema in " + destination.string());
        }
        restored = header;
        new_segment = true;
        if (state.scalar_history) {
            if (csvHeader(*state.scalar_history) == schema) {
                restored = *state.scalar_history;
                new_segment = false;
            } else if (current) {
                throw std::invalid_argument("changed scalar history schema requires a new results directory");
            }
        } else if (!state.scalar_endpoint) {
            auto recovered = recoverLegacyScalars(state, prefix, accepted_time, destination, current, schema);
            if (recovered.bytes) {
                restored = std::move(*recovered.bytes);
                new_segment = false;
            }
        }
        if (current && *current == restored) return;
        const StagingDirectory staging(destination);
        const auto file = staging.path / "history";
        std::ofstream output(file, std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write(restored.data(), static_cast<std::streamsize>(restored.size()));
        output.close();
        syncFile(file);
        publishName(file, destination);
#ifndef _WIN32
        syncPath(fs::absolute(destination).parent_path(), true);
#endif
    });
    return restored;
}

std::vector<std::uint64_t> packMaterialBackgroundField(const SimulationComponents& sim, FieldId phi)
{
    const auto& system = *sim.fe_system;
    const auto& mesh = *sim.primary_mesh;
    const Comm comm(systems::activeMeshCommunicator(system));
    const auto vertices = backgroundVertices(sim, phi, comm);
    const auto width = vertices.components + 2;
    Words local, result;
    systems::runCollectivePreparation(comm, "capture material restart background values", [&] {
        const auto& name = system.fieldRecord(phi).name;
        const auto coefficients = system.prescribedFieldCoefficients(phi);
        if (coefficients.size() != vertices.rows.size())
            throw std::invalid_argument("incomplete prescribed background field at material restart");
        const auto* data = vertices.components ? mesh.field_data_as<double>(mesh.field_handle(EntityKind::Vertex, name)) : nullptr;
        for (std::size_t i = 0; i < vertices.local.size(); ++i) {
            const auto id = vertices.local[i];
            local.push_back(id);
            local.push_back(canonicalRealWord(coefficients[vertices.rows.at(id)]));
            for (std::size_t c = 0; c < vertices.components; ++c)
                local.push_back(canonicalRealWord(data[i * vertices.components + c]));
        }
    });
    const auto all = systems::collectiveGatherWords(local, comm, "material restart vertex values");
    systems::runCollectivePreparation(comm, "order material restart background values", [&] {
        std::map<std::uint64_t, View> ordered;
        for (std::size_t i = 0; i < all.size(); i += width) {
            const auto values = View(all).subspan(i, width);
            const auto [it, fresh] = ordered.emplace(values.front(), values);
            if (!fresh && !std::ranges::equal(it->second, values))
                throw std::invalid_argument("material restart background values differ on a shared vertex");
        }
        appendCanonicalString(result, system.fieldRecord(phi).name);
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
    systems::runCollectivePreparation(comm, "restore material restart background values", [&] {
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
    systems::runCollectivePreparation(comm, "install material restart background values", [&] {
        system.setPrescribedFieldCoefficients(phi, coefficients);
        if (!mesh_values.empty()) {
            auto* data = mesh.field_data_as<double>(mesh.field_handle(EntityKind::Vertex, name));
            std::copy(mesh_values.begin(), mesh_values.end(), data);
        }
    });
}
} // namespace application::core
