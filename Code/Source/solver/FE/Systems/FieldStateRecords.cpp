/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/FieldStateRecords.h"

#include "Assembly/Assembler.h"
#include "Assembly/GlobalSystemView.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Basis/LagrangeBasis.h"
#include "Core/FEException.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Elements/Element.h"
#include "Spaces/FunctionSpace.h"
#include "Spaces/OrientationManager.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace systems {

namespace {

constexpr int kFormatVersion = 1;
constexpr std::array<char, 8> kPartMagic{'S', 'V', 'F', 'E', 'S', 'R', '0', '1'};
constexpr std::uint64_t kEndianMarker = 0x0102030405060708ULL;
constexpr const char* kManifestHeader = "svmp_fe_field_state";

enum class KindCode : std::uint8_t { Vertex = 0, Edge = 1, Face = 2, Cell = 3, Global = 4 };

const char* kindName(std::uint8_t kind)
{
    switch (static_cast<KindCode>(kind)) {
        case KindCode::Vertex: return "vertex";
        case KindCode::Edge: return "edge";
        case KindCode::Face: return "face";
        case KindCode::Cell: return "cell";
        case KindCode::Global: return "global";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Hashing (deterministic, platform independent)
// ---------------------------------------------------------------------------

std::uint64_t splitmix(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t mix(std::uint64_t h, std::uint64_t v)
{
    return splitmix(h ^ splitmix(v));
}

std::uint64_t fnv1a(const void* data, std::size_t size, std::uint64_t h = 0xcbf29ce484222325ULL)
{
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        h ^= bytes[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::string hex64(std::uint64_t v)
{
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(v));
    return buffer;
}

std::uint64_t parseHex64(const std::string& text)
{
    std::size_t used = 0;
    std::uint64_t value = 0;
    try {
        value = static_cast<std::uint64_t>(std::stoull(text, &used, 16));
    } catch (const std::exception&) {
        used = 0;
    }
    FE_THROW_IF(text.empty() || used != text.size(), InvalidArgumentException,
                "the checkpoint manifest has '" + text + "' where a hexadecimal number belongs");
    return value;
}

// ---------------------------------------------------------------------------
// Keys and records
// ---------------------------------------------------------------------------

struct RecordKey {
    std::uint32_t field{0};
    std::uint8_t kind{0};
    std::uint32_t phase{0};
    std::array<std::int64_t, 4> words{-1, -1, -1, -1};

    friend bool operator==(const RecordKey& a, const RecordKey& b)
    {
        return a.field == b.field && a.kind == b.kind && a.phase == b.phase && a.words == b.words;
    }
    friend bool operator<(const RecordKey& a, const RecordKey& b)
    {
        return std::tie(a.field, a.kind, a.words, a.phase) < std::tie(b.field, b.kind, b.words, b.phase);
    }
};

std::uint64_t keyHash(const RecordKey& k)
{
    std::uint64_t h = mix(0x5356464553523031ULL, k.field);
    h = mix(h, k.kind);
    h = mix(h, k.phase);
    for (const auto w : k.words) {
        h = mix(h, static_cast<std::uint64_t>(w));
    }
    return h;
}

struct KeyHasher {
    std::size_t operator()(const RecordKey& k) const noexcept { return static_cast<std::size_t>(keyHash(k)); }
};

std::string describeKey(const RecordKey& k, const std::string& field_name)
{
    std::ostringstream os;
    os << "field '" << field_name << "' " << kindName(k.kind) << " (";
    bool first = true;
    for (const auto w : k.words) {
        if (w < 0) {
            continue;
        }
        os << (first ? "" : ", ") << w;
        first = false;
    }
    os << ")";
    if (k.phase != 0u) {
        os << " phase " << k.phase;
    }
    return os.str();
}

struct Record {
    RecordKey key{};
    std::uint64_t basis_version{0};
    std::vector<std::int64_t> frame{};
    std::vector<std::uint32_t> slots{};
    std::vector<double> values{}; // [level][slot]
};

// ---------------------------------------------------------------------------
// Byte buffers
// ---------------------------------------------------------------------------

class ByteWriter {
public:
    template <typename T>
    void put(const T& v)
    {
        const auto* p = reinterpret_cast<const char*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
    template <typename T>
    void putSpan(std::span<const T> v)
    {
        const auto* p = reinterpret_cast<const char*>(v.data());
        bytes.insert(bytes.end(), p, p + v.size_bytes());
    }
    std::vector<char> bytes;
};

class ByteReader {
public:
    ByteReader(const char* data, std::size_t size) : data_(data), size_(size) {}
    template <typename T>
    T get()
    {
        FE_THROW_IF(pos_ + sizeof(T) > size_, InvalidArgumentException,
                    "FieldStateRecords: truncated record data");
        T v;
        std::memcpy(&v, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    template <typename T>
    void getInto(std::vector<T>& out, std::size_t n)
    {
        FE_THROW_IF(pos_ + n * sizeof(T) > size_, InvalidArgumentException,
                    "FieldStateRecords: truncated record data");
        out.resize(n);
        if (n > 0u) {
            std::memcpy(out.data(), data_ + pos_, n * sizeof(T));
        }
        pos_ += n * sizeof(T);
    }
    [[nodiscard]] bool done() const noexcept { return pos_ >= size_; }

private:
    const char* data_;
    std::size_t size_;
    std::size_t pos_{0};
};

void putKey(ByteWriter& w, const RecordKey& k)
{
    w.put(k.field);
    w.put(k.kind);
    w.put(k.phase);
    for (const auto x : k.words) {
        w.put(x);
    }
}

RecordKey getKey(ByteReader& r)
{
    RecordKey k;
    k.field = r.get<std::uint32_t>();
    k.kind = r.get<std::uint8_t>();
    k.phase = r.get<std::uint32_t>();
    for (auto& x : k.words) {
        x = r.get<std::int64_t>();
    }
    return k;
}

void putRecord(ByteWriter& w, const Record& rec, std::size_t n_levels)
{
    putKey(w, rec.key);
    w.put(rec.basis_version);
    w.put(static_cast<std::uint32_t>(rec.frame.size()));
    w.put(static_cast<std::uint32_t>(rec.slots.size()));
    w.putSpan(std::span<const std::int64_t>(rec.frame));
    w.putSpan(std::span<const std::uint32_t>(rec.slots));
    FE_THROW_IF(rec.values.size() != n_levels * rec.slots.size(), InvalidStateException,
                "FieldStateRecords: record value count mismatch");
    w.putSpan(std::span<const double>(rec.values));
}

Record getRecord(ByteReader& r, std::size_t n_levels)
{
    Record rec;
    rec.key = getKey(r);
    rec.basis_version = r.get<std::uint64_t>();
    const auto n_frame = r.get<std::uint32_t>();
    const auto n_slots = r.get<std::uint32_t>();
    r.getInto(rec.frame, n_frame);
    r.getInto(rec.slots, n_slots);
    r.getInto(rec.values, n_levels * n_slots);
    return rec;
}

// ---------------------------------------------------------------------------
// Collectives
// ---------------------------------------------------------------------------

CollectiveCommunicator systemCommunicator(const FESystem& system)
{
#if FE_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
        return CollectiveCommunicator(system.activeMpiCommunicator());
    }
#endif
    (void)system;
    return CollectiveCommunicator();
}

/// The message of an exception without the location wrapper of FEException.
std::string plainMessage(const std::exception& e)
{
    if (const auto* fe = dynamic_cast<const FEException*>(&e)) {
        return fe->message();
    }
    return e.what();
}

/// Throw the same error on every rank when any rank has one.
void agreeOrThrow(const std::string& local_error, const CollectiveCommunicator& comm)
{
    if (!comm.isParallel()) {
        FE_THROW_IF(!local_error.empty(), InvalidArgumentException, "FieldStateRecords: " + local_error);
        return;
    }
#if FE_HAS_MPI
    int mine = local_error.empty() ? INT_MAX : comm.rank();
    int first = INT_MAX;
    MPI_Allreduce(&mine, &first, 1, MPI_INT, MPI_MIN, comm.native());
    if (first == INT_MAX) {
        return;
    }
    int length = (comm.rank() == first) ? static_cast<int>(local_error.size()) : 0;
    MPI_Bcast(&length, 1, MPI_INT, first, comm.native());
    std::string message(static_cast<std::size_t>(length), '\0');
    if (comm.rank() == first) {
        message = local_error;
    }
    if (length > 0) {
        MPI_Bcast(message.data(), length, MPI_CHAR, first, comm.native());
    }
    FE_THROW(InvalidArgumentException,
             "FieldStateRecords: " + message + " (rank " + std::to_string(first) + ")");
#endif
}

std::uint64_t sumUint64(std::uint64_t local, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
    if (comm.isParallel()) {
        std::uint64_t out = 0;
        MPI_Allreduce(&local, &out, 1, MPI_UINT64_T, MPI_SUM, comm.native());
        return out;
    }
#endif
    (void)comm;
    return local;
}

/// Exchange per-destination byte buffers; chunked so no count exceeds 2^28 bytes.
std::vector<std::vector<char>> exchangeBytes(std::vector<std::vector<char>> send,
                                             const CollectiveCommunicator& comm)
{
    const int p = comm.size();
    if (p == 1) {
        return send;
    }
#if FE_HAS_MPI
    std::vector<std::uint64_t> send_sizes(static_cast<std::size_t>(p));
    for (int r = 0; r < p; ++r) {
        send_sizes[static_cast<std::size_t>(r)] = send[static_cast<std::size_t>(r)].size();
    }
    std::vector<std::uint64_t> recv_sizes(static_cast<std::size_t>(p));
    MPI_Alltoall(send_sizes.data(), 1, MPI_UINT64_T, recv_sizes.data(), 1, MPI_UINT64_T, comm.native());

    constexpr std::uint64_t kChunk = std::uint64_t{1} << 28;
    std::uint64_t local_rounds = 1;
    for (int r = 0; r < p; ++r) {
        const auto idx = static_cast<std::size_t>(r);
        local_rounds = std::max(local_rounds, (send_sizes[idx] + kChunk - 1) / kChunk);
        local_rounds = std::max(local_rounds, (recv_sizes[idx] + kChunk - 1) / kChunk);
    }
    std::uint64_t rounds = local_rounds;
    MPI_Allreduce(&local_rounds, &rounds, 1, MPI_UINT64_T, MPI_MAX, comm.native());

    std::vector<std::vector<char>> recv(static_cast<std::size_t>(p));
    for (int r = 0; r < p; ++r) {
        recv[static_cast<std::size_t>(r)].resize(recv_sizes[static_cast<std::size_t>(r)]);
    }
    std::vector<int> scounts(static_cast<std::size_t>(p));
    std::vector<int> rcounts(static_cast<std::size_t>(p));
    std::vector<int> sdispl(static_cast<std::size_t>(p));
    std::vector<int> rdispl(static_cast<std::size_t>(p));
    std::vector<char> sbuf;
    std::vector<char> rbuf;
    for (std::uint64_t round = 0; round < rounds; ++round) {
        const std::uint64_t begin = round * kChunk;
        sbuf.clear();
        int stotal = 0;
        int rtotal = 0;
        for (int r = 0; r < p; ++r) {
            const auto idx = static_cast<std::size_t>(r);
            const std::uint64_t s0 = std::min(begin, send_sizes[idx]);
            const std::uint64_t s1 = std::min(begin + kChunk, send_sizes[idx]);
            const std::uint64_t r0 = std::min(begin, recv_sizes[idx]);
            const std::uint64_t r1 = std::min(begin + kChunk, recv_sizes[idx]);
            scounts[idx] = static_cast<int>(s1 - s0);
            rcounts[idx] = static_cast<int>(r1 - r0);
            sdispl[idx] = stotal;
            rdispl[idx] = rtotal;
            stotal += scounts[idx];
            rtotal += rcounts[idx];
            sbuf.insert(sbuf.end(), send[idx].begin() + static_cast<std::ptrdiff_t>(s0),
                        send[idx].begin() + static_cast<std::ptrdiff_t>(s1));
        }
        rbuf.resize(static_cast<std::size_t>(rtotal));
        MPI_Alltoallv(sbuf.data(), scounts.data(), sdispl.data(), MPI_CHAR, rbuf.data(), rcounts.data(),
                      rdispl.data(), MPI_CHAR, comm.native());
        for (int r = 0; r < p; ++r) {
            const auto idx = static_cast<std::size_t>(r);
            if (rcounts[idx] > 0) {
                std::memcpy(recv[idx].data() + begin, rbuf.data() + rdispl[idx],
                            static_cast<std::size_t>(rcounts[idx]));
            }
        }
    }
    return recv;
#else
    return send;
#endif
}

// ---------------------------------------------------------------------------
// Fields of the system
// ---------------------------------------------------------------------------

struct FieldInfo {
    FieldId id{INVALID_FIELD_ID};
    std::string name;
    GlobalIndex offset{0};
    GlobalIndex n_dofs{0};
    int components{1};      ///< component blocks of the field's entity DOF lists
    bool global{false};
    bool vector_basis{false}; ///< H(curl)/H(div): oriented moments, one component block
    bool normal_moments{false}; ///< H(div): face moments flip with the face orientation
    const dofs::DofHandler* handler{nullptr};
    const dofs::EntityDofMap* entities{nullptr};
    const basis::LagrangeBasis* nodal{nullptr};
    ElementType element_type{ElementType::Unknown};
    std::uint64_t basis_version{0};
    std::string signature;
};

std::string spaceSignature(const FieldRecord& rec)
{
    const auto& space = *rec.space;
    std::ostringstream os;
    os << "space_type=" << static_cast<int>(space.space_type()) << ";continuity=" << static_cast<int>(space.continuity())
       << ";field_type=" << static_cast<int>(space.field_type()) << ";value_dimension=" << space.value_dimension()
       << ";components=" << rec.components << ";element=" << static_cast<int>(space.element_type())
       << ";order=" << space.polynomial_order() << ";basis=" << space.element().basis().cache_identity();
    auto text = os.str();
    std::replace(text.begin(), text.end(), '\n', ' ');
    return text;
}

/// The unknown fields of @p system in DOF-offset order; @p error names the first one that cannot be keyed.
std::vector<FieldInfo> collectFields(const FESystem& system, std::string& error)
{
    std::vector<FieldInfo> out;
    for (const auto id : system.unknownFieldIdsInDofMapOrder()) {
        const auto& rec = system.fieldRecord(id);
        FieldInfo f;
        f.id = id;
        f.name = rec.name;
        f.offset = system.fieldDofOffset(id);
        f.handler = &system.fieldDofHandler(id);
        f.n_dofs = f.handler->getNumDofs();
        f.global = rec.scope == FieldScope::Global;
        // Component blocks as the DOF layout has them: a vector basis lists its
        // moments in one block whatever its value dimension.
        f.components = std::max(1, rec.space ? rec.space->value_dimension() : 1);
        if (const int index = system.fieldMap().getFieldIndex(rec.name); index >= 0) {
            const auto& descriptor = system.fieldMap().getField(static_cast<std::size_t>(index));
            f.vector_basis = descriptor.component_dof_layout == dofs::FieldComponentDofLayout::VectorBasis;
            f.components = f.vector_basis ? 1 : std::max<int>(1, descriptor.n_components);
        }
        f.normal_moments = f.vector_basis && rec.space && rec.space->continuity() == Continuity::H_div;
        f.entities = f.handler->getEntityDofMap();
        if (error.empty()) {
            if (f.name.empty() || f.name.find_first_of(" \t\r\n") != std::string::npos) {
                error = "field name '" + f.name + "' is empty or contains blanks";
            } else if (rec.scope == FieldScope::InterfaceFace) {
                error = "interface-scoped field '" + f.name + "' cannot be keyed by persistent mesh identity yet";
            } else if (rec.participant_name.has_value() || rec.participant_domain_id.has_value()) {
                error = "participant-scoped field '" + f.name + "' cannot be keyed by persistent mesh identity yet";
            } else if (!rec.space) {
                error = "field '" + f.name + "' has no space";
            } else if (rec.space->is_variable_order()) {
                error = "variable-order field '" + f.name + "' cannot be keyed yet (basis changes, F6)";
            } else if (!f.global && f.entities == nullptr) {
                error = "field '" + f.name + "' has no entity DOF map";
            }
        }
        if (rec.space && f.global) {
            f.signature = "global;space_type=" + std::to_string(static_cast<int>(rec.space->space_type())) +
                          ";value_dimension=" + std::to_string(rec.space->value_dimension()) +
                          ";dofs=" + std::to_string(f.n_dofs);
            f.basis_version = fnv1a(f.signature.data(), f.signature.size());
        } else if (rec.space) {
            f.signature = spaceSignature(rec);
            f.basis_version = fnv1a(f.signature.data(), f.signature.size());
            f.nodal = dynamic_cast<const basis::LagrangeBasis*>(&rec.space->element().basis());
            f.element_type = rec.space->element_type();
        }
        out.push_back(std::move(f));
    }
    std::sort(out.begin(), out.end(), [](const FieldInfo& a, const FieldInfo& b) { return a.offset < b.offset; });
    return out;
}

/// Index of the field holding global row @p row (fields sorted by offset), or -1.
int fieldOfRow(const std::vector<FieldInfo>& fields, GlobalIndex row)
{
    auto it = std::upper_bound(fields.begin(), fields.end(), row,
                               [](GlobalIndex r, const FieldInfo& f) { return r < f.offset; });
    if (it == fields.begin()) {
        return -1;
    }
    --it;
    if (row >= it->offset + it->n_dofs) {
        return -1;
    }
    return static_cast<int>(std::distance(fields.begin(), it));
}

ElementType linearType(ElementType t)
{
    switch (t) {
        case ElementType::Line2:
        case ElementType::Line3: return ElementType::Line2;
        case ElementType::Triangle3:
        case ElementType::Triangle6: return ElementType::Triangle3;
        case ElementType::Quad4:
        case ElementType::Quad8:
        case ElementType::Quad9: return ElementType::Quad4;
        case ElementType::Tetra4:
        case ElementType::Tetra10: return ElementType::Tetra4;
        case ElementType::Hex8:
        case ElementType::Hex20:
        case ElementType::Hex27: return ElementType::Hex8;
        case ElementType::Wedge6:
        case ElementType::Wedge15:
        case ElementType::Wedge18: return ElementType::Wedge6;
        case ElementType::Pyramid5:
        case ElementType::Pyramid13:
        case ElementType::Pyramid14: return ElementType::Pyramid5;
        default: return ElementType::Unknown;
    }
}

int cornerCount(ElementType t)
{
    switch (linearType(t)) {
        case ElementType::Line2: return 2;
        case ElementType::Triangle3: return 3;
        case ElementType::Quad4: return 4;
        case ElementType::Tetra4: return 4;
        case ElementType::Hex8: return 8;
        case ElementType::Wedge6: return 6;
        case ElementType::Pyramid5: return 5;
        default: return 0;
    }
}

/// Corner vertex gids of a local cell, in the cell's vertex order.
std::vector<std::int64_t> cellCornerGids(const FESystem& system, GlobalIndex cell)
{
    const auto& access = system.meshAccess();
    std::vector<GlobalIndex> nodes;
    access.getCellNodes(cell, nodes);
    const int n = cornerCount(access.getCellType(cell));
    if (n > 0 && nodes.size() > static_cast<std::size_t>(n)) {
        nodes.resize(static_cast<std::size_t>(n));
    }
    std::vector<std::int64_t> gids;
    gids.reserve(nodes.size());
    for (const auto v : nodes) {
        gids.push_back(system.persistentVertexId(v));
    }
    return gids;
}

/// The entity of a field DOF and its slot in the entity's DOF list.
struct EntitySlot {
    std::uint8_t kind{0};
    GlobalIndex id{-1};
    std::uint32_t slot{0};
    std::uint32_t list_size{0};
};

bool entitySlotOf(const FieldInfo& f, GlobalIndex field_dof, EntitySlot& out, std::string& error)
{
    if (f.global) {
        out.kind = static_cast<std::uint8_t>(KindCode::Global);
        out.id = 0;
        out.slot = static_cast<std::uint32_t>(field_dof);
        out.list_size = static_cast<std::uint32_t>(f.n_dofs);
        return true;
    }
    const auto entity = f.entities->getDofEntity(field_dof);
    if (!entity) {
        error = "DOF " + std::to_string(field_dof) + " of field '" + f.name + "' belongs to no mesh entity";
        return false;
    }
    const auto list = f.entities->getEntityDofs(entity->kind, entity->id);
    const auto it = std::find(list.begin(), list.end(), field_dof);
    if (it == list.end()) {
        error = "DOF " + std::to_string(field_dof) + " of field '" + f.name + "' is missing from its entity list";
        return false;
    }
    switch (entity->kind) {
        case dofs::EntityKind::Vertex: out.kind = static_cast<std::uint8_t>(KindCode::Vertex); break;
        case dofs::EntityKind::Edge: out.kind = static_cast<std::uint8_t>(KindCode::Edge); break;
        case dofs::EntityKind::Face: out.kind = static_cast<std::uint8_t>(KindCode::Face); break;
        case dofs::EntityKind::Cell: out.kind = static_cast<std::uint8_t>(KindCode::Cell); break;
    }
    out.id = entity->id;
    out.slot = static_cast<std::uint32_t>(std::distance(list.begin(), it));
    out.list_size = static_cast<std::uint32_t>(list.size());
    return true;
}

/// Key words and frame of a local entity; false (with @p error) when it cannot be keyed.
bool entityIdentity(const FESystem& system, const FieldInfo& f, const EntitySlot& e, RecordKey& key,
                    std::vector<std::int64_t>& frame, std::string& error)
{
    key.kind = e.kind;
    key.words = {-1, -1, -1, -1};
    frame.clear();
    const auto modes = e.list_size / static_cast<std::uint32_t>(f.global ? 1 : f.components);
    switch (static_cast<KindCode>(e.kind)) {
        case KindCode::Global:
            key.words[0] = 0;
            return true;
        case KindCode::Vertex:
            key.words[0] = system.persistentVertexId(e.id);
            return true;
        case KindCode::Edge: {
            const auto ids = f.entities->edgeFrame(e.id);
            if (ids.size() != 2u) {
                error = "an edge of field '" + f.name + "' has no recorded vertex identity";
                return false;
            }
            // Oriented moments are signed against the lower-gid-first direction,
            // which needs the canonical orientation even for one mode.
            if ((modes > 1u || f.vector_basis) && !f.entities->edgeFramesOriented()) {
                error = "the edge modes of field '" + f.name + "' have no cell-independent orientation";
                return false;
            }
            key.words[0] = std::min(ids[0], ids[1]);
            key.words[1] = std::max(ids[0], ids[1]);
            return true;
        }
        case KindCode::Face: {
            const auto ids = f.entities->faceFrame(e.id);
            if (ids.size() < 3u || ids.size() > 4u) {
                error = "a face of field '" + f.name + "' has no recorded vertex identity";
                return false;
            }
            std::vector<std::int64_t> sorted(ids.begin(), ids.end());
            std::sort(sorted.begin(), sorted.end());
            std::copy(sorted.begin(), sorted.end(), key.words.begin());
            if (f.vector_basis) {
                // Face moments of a vector basis are oriented against the face's
                // vertex order (the frame), even a single normal moment.
                frame.assign(ids.begin(), ids.end());
            } else if (modes > 1u) {
                if (!f.entities->faceFramesOriented()) {
                    error = "the face modes of field '" + f.name + "' have no cell-independent orientation";
                    return false;
                }
                frame.assign(ids.begin(), ids.end());
            }
            return true;
        }
        case KindCode::Cell:
            key.words[0] = system.persistentCellId(e.id);
            if (modes > 1u || f.vector_basis) {
                frame = cellCornerGids(system, e.id);
            }
            return true;
    }
    error = "unknown entity kind";
    return false;
}

// ---------------------------------------------------------------------------
// Mode maps between two frames of the same entity
// ---------------------------------------------------------------------------

/// +1 when @p reader lists the polygon (face) @p writer in the same cyclic
/// direction, -1 when reversed (the face normal flips); 0 with @p error when
/// the vertex lists are not the same polygon.
int faceFrameOrientation(std::span<const std::int64_t> reader, std::span<const std::int64_t> writer,
                         std::string& error)
{
    const auto n = writer.size();
    const auto it = std::find(writer.begin(), writer.end(), reader.empty() ? -1 : reader[0]);
    if (n == 0u || reader.size() != n || it == writer.end()) {
        error = "has different vertices than in the checkpoint";
        return 0;
    }
    const auto k = static_cast<std::size_t>(std::distance(writer.begin(), it));
    bool forward = true;
    bool backward = true;
    for (std::size_t i = 0; i < n; ++i) {
        forward = forward && reader[i] == writer[(k + i) % n];
        backward = backward && reader[i] == writer[(k + n - i) % n];
    }
    if (forward) {
        return 1;
    }
    if (backward) {
        return -1;
    }
    error = "has different vertices than in the checkpoint";
    return 0;
}

/// For each reader mode of one component, the writer mode at the same node.
bool faceModeMap(std::span<const std::int64_t> reader, std::span<const std::int64_t> writer, int modes,
                 std::vector<int>& map, std::string& error)
{
    const auto n = reader.size();
    std::vector<std::int64_t> sorted(reader.begin(), reader.end());
    std::sort(sorted.begin(), sorted.end());
    auto rank_of = [&](std::int64_t g) {
        return static_cast<int>(std::lower_bound(sorted.begin(), sorted.end(), g) - sorted.begin());
    };
    int p = 0;
    if (n == 3u) {
        for (int q = 3; q < 64; ++q) {
            if ((q - 1) * (q - 2) / 2 == modes) {
                p = q;
                break;
            }
        }
        std::array<int, 3> local{};
        std::array<int, 3> global{};
        for (std::size_t i = 0; i < 3u; ++i) {
            local[i] = rank_of(reader[i]);
            global[i] = rank_of(writer[i]);
        }
        if (p == 0) {
            error = "unexpected number of triangle-face modes " + std::to_string(modes);
            return false;
        }
        const auto orient = spaces::OrientationManager::triangle_face_orientation(local, global);
        map = dofs::faceInteriorModeMap(ElementType::Triangle3, p, orient.vertex_perm);
    } else {
        for (int q = 2; q < 64; ++q) {
            if ((q - 1) * (q - 1) == modes) {
                p = q;
                break;
            }
        }
        std::array<int, 4> local{};
        std::array<int, 4> global{};
        for (std::size_t i = 0; i < 4u; ++i) {
            local[i] = rank_of(reader[i]);
            global[i] = rank_of(writer[i]);
        }
        if (p == 0) {
            error = "unexpected number of quadrilateral-face modes " + std::to_string(modes);
            return false;
        }
        const auto orient = spaces::OrientationManager::quad_face_orientation(local, global);
        map = dofs::faceInteriorModeMap(ElementType::Quad4, p, orient.vertex_perm);
    }
    if (map.size() != static_cast<std::size_t>(modes)) {
        error = "face mode map has the wrong size";
        return false;
    }
    return true;
}

/// Solve the affine map x -> A x + b of reference coordinates (dimension @p dim)
/// taking reader corner i to writer corner perm[i]; false when the permutation is
/// not a symmetry of the reference cell.
bool referenceSymmetry(const std::vector<math::Vector<Real, 3>>& corners, const std::vector<int>& perm, int dim,
                       std::array<std::array<double, 3>, 3>& a, std::array<double, 3>& b)
{
    // Pick dim corners whose differences to corner 0 are independent.
    std::vector<int> basis_corners;
    std::array<std::array<double, 3>, 3> m{};
    for (std::size_t c = 1; c < corners.size() && static_cast<int>(basis_corners.size()) < dim; ++c) {
        std::array<double, 3> d{};
        for (int k = 0; k < 3; ++k) {
            d[static_cast<std::size_t>(k)] = corners[c][static_cast<std::size_t>(k)] - corners[0][static_cast<std::size_t>(k)];
        }
        // Accept when the matrix of chosen differences plus d has full column rank.
        std::vector<std::array<double, 3>> cols;
        for (const auto j : basis_corners) {
            std::array<double, 3> e{};
            for (int k = 0; k < 3; ++k) {
                e[static_cast<std::size_t>(k)] = corners[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] - corners[0][static_cast<std::size_t>(k)];
            }
            cols.push_back(e);
        }
        cols.push_back(d);
        // Rank via Gram determinant.
        const auto ncol = cols.size();
        std::vector<double> g(ncol * ncol);
        for (std::size_t i = 0; i < ncol; ++i) {
            for (std::size_t j = 0; j < ncol; ++j) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) {
                    s += cols[i][static_cast<std::size_t>(k)] * cols[j][static_cast<std::size_t>(k)];
                }
                g[i * ncol + j] = s;
            }
        }
        // Determinant of the Gram matrix by elimination.
        double det = 1.0;
        for (std::size_t i = 0; i < ncol; ++i) {
            std::size_t piv = i;
            for (std::size_t r2 = i + 1; r2 < ncol; ++r2) {
                if (std::abs(g[r2 * ncol + i]) > std::abs(g[piv * ncol + i])) piv = r2;
            }
            if (std::abs(g[piv * ncol + i]) < 1e-14) {
                det = 0.0;
                break;
            }
            if (piv != i) {
                for (std::size_t k = 0; k < ncol; ++k) std::swap(g[i * ncol + k], g[piv * ncol + k]);
                det = -det;
            }
            det *= g[i * ncol + i];
            for (std::size_t r2 = i + 1; r2 < ncol; ++r2) {
                const double f = g[r2 * ncol + i] / g[i * ncol + i];
                for (std::size_t k = i; k < ncol; ++k) g[r2 * ncol + k] -= f * g[i * ncol + k];
            }
        }
        if (std::abs(det) > 1e-14) {
            basis_corners.push_back(static_cast<int>(c));
        }
    }
    if (static_cast<int>(basis_corners.size()) != dim) {
        return false;
    }
    // M (dim x dim): columns = reader corner differences; T: writer corner differences.
    std::array<std::array<double, 3>, 3> t{};
    const auto& w0 = corners[static_cast<std::size_t>(perm[0])];
    for (int j = 0; j < dim; ++j) {
        const auto rc = static_cast<std::size_t>(basis_corners[static_cast<std::size_t>(j)]);
        const auto& wc = corners[static_cast<std::size_t>(perm[rc])];
        for (int i = 0; i < dim; ++i) {
            m[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = corners[rc][static_cast<std::size_t>(i)] - corners[0][static_cast<std::size_t>(i)];
            t[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = wc[static_cast<std::size_t>(i)] - w0[static_cast<std::size_t>(i)];
        }
    }
    // A = T M^{-1}: solve M^T A^T = T^T row by row via Gauss-Jordan on M.
    std::array<std::array<double, 3>, 3> inv{};
    {
        std::array<std::array<double, 6>, 3> aug{};
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = m[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(dim + i)] = 1.0;
        }
        for (int i = 0; i < dim; ++i) {
            int piv = i;
            for (int r2 = i + 1; r2 < dim; ++r2) {
                if (std::abs(aug[static_cast<std::size_t>(r2)][static_cast<std::size_t>(i)]) > std::abs(aug[static_cast<std::size_t>(piv)][static_cast<std::size_t>(i)])) piv = r2;
            }
            if (std::abs(aug[static_cast<std::size_t>(piv)][static_cast<std::size_t>(i)]) < 1e-14) return false;
            std::swap(aug[static_cast<std::size_t>(i)], aug[static_cast<std::size_t>(piv)]);
            const double d = aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            for (int k = 0; k < 2 * dim; ++k) aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] /= d;
            for (int r2 = 0; r2 < dim; ++r2) {
                if (r2 == i) continue;
                const double f = aug[static_cast<std::size_t>(r2)][static_cast<std::size_t>(i)];
                for (int k = 0; k < 2 * dim; ++k) aug[static_cast<std::size_t>(r2)][static_cast<std::size_t>(k)] -= f * aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
            }
        }
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) inv[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(dim + j)];
        }
    }
    a = {};
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            double s = 0.0;
            for (int k = 0; k < dim; ++k) s += t[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] * inv[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
            a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = s;
        }
    }
    b = {};
    for (int i = 0; i < dim; ++i) {
        double s = w0[static_cast<std::size_t>(i)];
        for (int j = 0; j < dim; ++j) s -= a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * corners[0][static_cast<std::size_t>(j)];
        b[static_cast<std::size_t>(i)] = s;
    }
    // Every corner must land on its partner.
    for (std::size_t c = 0; c < corners.size(); ++c) {
        const auto& target = corners[static_cast<std::size_t>(perm[c])];
        for (int i = 0; i < dim; ++i) {
            double y = b[static_cast<std::size_t>(i)];
            for (int j = 0; j < dim; ++j) y += a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * corners[c][static_cast<std::size_t>(j)];
            if (std::abs(y - target[static_cast<std::size_t>(i)]) > 1e-12) {
                return false;
            }
        }
    }
    return true;
}

int referenceDimension(ElementType t)
{
    switch (linearType(t)) {
        case ElementType::Line2: return 1;
        case ElementType::Triangle3:
        case ElementType::Quad4: return 2;
        case ElementType::Tetra4:
        case ElementType::Hex8:
        case ElementType::Wedge6:
        case ElementType::Pyramid5: return 3;
        default: return 0;
    }
}

/// For each reader mode of one component of a cell's interior list, the writer mode at the same node.
bool interiorModeMap(const FieldInfo& f, GlobalIndex cell, std::span<const std::int64_t> reader,
                 std::span<const std::int64_t> writer, int modes, std::vector<int>& map, std::string& error)
{
    const auto n = reader.size();
    std::vector<int> perm(n, -1); // reader corner i is writer corner perm[i]
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < writer.size(); ++j) {
            if (writer[j] == reader[i]) {
                perm[i] = static_cast<int>(j);
            }
        }
        if (perm[i] < 0) {
            error = "has different vertices than in the checkpoint";
            return false;
        }
    }
    if (f.nodal == nullptr) {
        error = "lists its vertices in another order and the modes of its basis cannot be re-framed (not nodal)";
        return false;
    }
    const auto base = linearType(f.element_type);
    const int dim = referenceDimension(base);
    basis::LagrangeBasis corner_basis(base, 1);
    const auto& corners = corner_basis.nodes();
    if (dim == 0 || corners.size() != n) {
        error = "has an unsupported reference cell for re-framing";
        return false;
    }
    std::array<std::array<double, 3>, 3> a{};
    std::array<double, 3> b{};
    if (!referenceSymmetry(corners, perm, dim, a, b)) {
        error = "lists its vertices in an order that is not a symmetry of the reference cell";
        return false;
    }
    // Basis index of each interior mode (component 0 block of the cell's DOF list).
    const auto cell_dofs = f.handler->getCellDofs(cell);
    const auto interior = f.entities->getCellInteriorDofs(cell);
    const auto scalar = cell_dofs.size() / static_cast<std::size_t>(f.components);
    std::vector<int> basis_of_mode(static_cast<std::size_t>(modes), -1);
    std::vector<int> mode_of_basis(scalar, -1);
    for (int d = 0; d < modes; ++d) {
        const auto dof = interior[static_cast<std::size_t>(d)];
        for (std::size_t s = 0; s < scalar; ++s) {
            if (cell_dofs[s] == dof) {
                basis_of_mode[static_cast<std::size_t>(d)] = static_cast<int>(s);
                mode_of_basis[s] = d;
            }
        }
        if (basis_of_mode[static_cast<std::size_t>(d)] < 0) {
            error = "interior mode missing from the cell DOF list";
            return false;
        }
    }
    const auto& nodes = f.nodal->nodes();
    if (nodes.size() != scalar) {
        error = "basis node count differs from the cell DOF count";
        return false;
    }
    map.assign(static_cast<std::size_t>(modes), -1);
    for (int d = 0; d < modes; ++d) {
        const auto& x = nodes[static_cast<std::size_t>(basis_of_mode[static_cast<std::size_t>(d)])];
        std::array<double, 3> y{};
        for (int i = 0; i < dim; ++i) {
            double s = b[static_cast<std::size_t>(i)];
            for (int j = 0; j < dim; ++j) s += a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
            y[static_cast<std::size_t>(i)] = s;
        }
        int match = -1;
        for (std::size_t s = 0; s < scalar; ++s) {
            double dist = 0.0;
            for (int i = 0; i < dim; ++i) dist = std::max(dist, std::abs(nodes[s][static_cast<std::size_t>(i)] - y[static_cast<std::size_t>(i)]));
            if (dist <= 1e-10) {
                match = static_cast<int>(s);
                break;
            }
        }
        if (match < 0 || mode_of_basis[static_cast<std::size_t>(match)] < 0) {
            error = "has basis nodes that do not map onto each other under its vertex permutation";
            return false;
        }
        map[static_cast<std::size_t>(d)] = mode_of_basis[static_cast<std::size_t>(match)];
    }
    return true;
}

// ---------------------------------------------------------------------------
// Uncovered state and fingerprints
// ---------------------------------------------------------------------------

std::string uncoveredState(const FESystem& system)
{
    std::vector<std::string> kinds;
    try {
        if (!system.auxiliaryStateValues().empty()) {
            kinds.emplace_back("auxiliary state");
        }
    } catch (...) {
        kinds.emplace_back("auxiliary state");
    }
    if (system.hasMaterialStateProvider()) {
        kinds.emplace_back("a material-state provider");
    }
    if (system.hasGlobalKernelState()) {
        kinds.emplace_back("global-kernel state");
    }
    if (system.hasBorderedGlobalFields()) {
        kinds.emplace_back("bordered global fields");
    }
    for (const auto role : {MeshMotionFieldRole::Displacement, MeshMotionFieldRole::Velocity,
                            MeshMotionFieldRole::Acceleration, MeshMotionFieldRole::PreviousCoordinates,
                            MeshMotionFieldRole::PreviousDisplacement, MeshMotionFieldRole::PreviousVelocity,
                            MeshMotionFieldRole::PredictedVelocity}) {
        if (system.meshMotionField(role).has_value()) {
            kinds.emplace_back("bound mesh-motion fields");
            break;
        }
    }
    if (system.cutIntegrationContext() != nullptr) {
        kinds.emplace_back("a cut-integration context");
    }
    if (kinds.empty()) {
        return {};
    }
    std::string out = "the system keeps state outside its unknown vector that the field-state records do not hold: ";
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        out += (i ? ", " : "") + kinds[i];
    }
    return out;
}

/// Order-independent sums over owned cells of hashes of (cell id, sorted corner ids) and of the corner coordinates.
std::pair<std::uint64_t, std::uint64_t> meshFingerprints(const FESystem& system, const CollectiveCommunicator& comm)
{
    const auto& access = system.meshAccess();
    std::uint64_t connectivity = 0;
    std::uint64_t geometry = 0;
    std::vector<GlobalIndex> nodes;
    std::vector<std::pair<std::int64_t, GlobalIndex>> corners;
    for (GlobalIndex c = 0; c < access.numCells(); ++c) {
        if (!access.isOwnedCell(c)) {
            continue;
        }
        access.getCellNodes(c, nodes);
        const int n = cornerCount(access.getCellType(c));
        if (n > 0 && nodes.size() > static_cast<std::size_t>(n)) {
            nodes.resize(static_cast<std::size_t>(n));
        }
        corners.clear();
        for (const auto v : nodes) {
            corners.emplace_back(system.persistentVertexId(v), v);
        }
        std::sort(corners.begin(), corners.end());
        std::uint64_t hc = mix(0x434f4e4eULL, static_cast<std::uint64_t>(system.persistentCellId(c)));
        std::uint64_t hg = hc;
        for (const auto& [gid, v] : corners) {
            hc = mix(hc, static_cast<std::uint64_t>(gid));
            const auto x = access.getNodeCoordinates(v);
            for (const double xi : x) {
                std::uint64_t bits = 0;
                std::memcpy(&bits, &xi, sizeof(bits));
                hg = mix(hg, bits);
            }
        }
        connectivity += hc;
        geometry += hg;
    }
    return {sumUint64(connectivity, comm), sumUint64(geometry, comm)};
}

std::filesystem::path partPath(const std::filesystem::path& dir, int rank)
{
    return dir / ("part-" + std::to_string(rank) + ".bin");
}

/// Owned rows shared by every vector, or an error.
std::vector<GlobalIndex> commonOwnedRows(std::span<const backends::GenericVector* const> vectors, GlobalIndex n,
                                         std::string& error)
{
    std::vector<GlobalIndex> rows;
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        if (vectors[i] == nullptr || vectors[i]->size() != n) {
            error = "a level vector is missing or does not have the system's DOF count";
            return {};
        }
        auto r = vectors[i]->ownedGlobalRows();
        if (i == 0) {
            rows = std::move(r);
        } else if (r != rows) {
            error = "the level vectors do not share one owned-row layout";
            return {};
        }
    }
    return rows;
}

/// Owned rows grouped by entity: (field index, kind, local id) -> (slot, row index) pairs.
struct EntityGroup {
    int field{-1};
    EntitySlot entity{};
    std::vector<std::pair<std::uint32_t, std::size_t>> slots{}; // (slot, index into rows)
};

std::vector<EntityGroup> groupRows(const std::vector<FieldInfo>& fields, std::span<const GlobalIndex> rows,
                                   std::string& error)
{
    std::map<std::tuple<int, std::uint8_t, GlobalIndex>, std::size_t> index;
    std::vector<EntityGroup> groups;
    for (std::size_t i = 0; i < rows.size() && error.empty(); ++i) {
        const int fi = fieldOfRow(fields, rows[i]);
        if (fi < 0) {
            error = "row " + std::to_string(rows[i]) + " belongs to no unknown field";
            break;
        }
        const auto& f = fields[static_cast<std::size_t>(fi)];
        EntitySlot e;
        if (!entitySlotOf(f, rows[i] - f.offset, e, error)) {
            break;
        }
        const auto key = std::make_tuple(fi, e.kind, e.id);
        auto it = index.find(key);
        if (it == index.end()) {
            it = index.emplace(key, groups.size()).first;
            EntityGroup g;
            g.field = fi;
            g.entity = e;
            groups.push_back(std::move(g));
        }
        groups[it->second].slots.emplace_back(e.slot, i);
    }
    return groups;
}

} // namespace

// ===========================================================================
// Public helpers
// ===========================================================================

std::string fieldStateDoubleText(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%a", value);
    return buffer;
}

std::uint64_t fieldStateManifestChecksum(std::string_view manifest_body)
{
    return fnv1a(manifest_body.data(), manifest_body.size());
}

double fieldStateDoubleFromText(std::string_view text)
{
    const std::string s(text);
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    FE_THROW_IF(s.empty() || end != s.c_str() + s.size(), InvalidArgumentException,
                "FieldStateRecords: not a number: '" + s + "'");
    return v;
}

const std::string* FieldStateManifest::find(std::string_view key) const
{
    for (const auto& [k, v] : metadata) {
        if (k == key) {
            return &v;
        }
    }
    return nullptr;
}

const std::string& FieldStateManifest::at(std::string_view key) const
{
    const auto* v = find(key);
    FE_THROW_IF(v == nullptr, InvalidArgumentException,
                "FieldStateRecords: the checkpoint has no '" + std::string(key) + "' entry");
    return *v;
}

// ===========================================================================
// Write
// ===========================================================================

namespace {

/// Write the records of @p level_values (each at @p rows) after the common checks.
void writeRecordsAt(const FESystem& system,
                    const std::filesystem::path& directory,
                    const std::vector<GlobalIndex>& rows,
                    const std::vector<std::string>& names,
                    const std::vector<std::vector<double>>& level_values,
                    std::span<const std::pair<std::string, std::string>> metadata,
                    const CollectiveCommunicator& comm)
{
    std::string error = uncoveredState(system);
    if (error.empty() && comm.isParallel() && system.persistentIdSource() == "local") {
        error = "the system's entity ids are local indices, which are not persistent across ranks; set it up "
                "from a native mesh or a topology override with global ids";
    }
    auto fields = collectFields(system, error);
    for (const auto& name : names) {
        if (error.empty() && (name.empty() || name.find_first_of(" \t\r\n") != std::string::npos)) {
            error = "level name '" + name + "' is empty or contains blanks";
        }
    }
    for (const auto& [k, v] : metadata) {
        if (error.empty() &&
            (k.empty() || k.find_first_of(" \t\r\n") != std::string::npos || v.find_first_of("\r\n") != std::string::npos)) {
            error = "metadata key '" + k + "' or its value is not one blank-free key and one line";
        }
    }
    if (error.empty() && names.empty()) {
        error = "no levels to write";
    }
    for (const auto& values : level_values) {
        if (error.empty() && values.size() != rows.size()) {
            error = "a level has another number of values than owned rows";
        }
    }
    agreeOrThrow(error, comm);
    const auto n_levels = names.size();

    // One record per owned entity.
    std::vector<Record> records;
    std::uint64_t slot_count = 0;
    auto groups = groupRows(fields, rows, error);
    for (const auto& g : groups) {
        if (!error.empty()) {
            break;
        }
        const auto& f = fields[static_cast<std::size_t>(g.field)];
        Record rec;
        rec.key.field = static_cast<std::uint32_t>(g.field);
        rec.key.phase = 0;
        if (!entityIdentity(system, f, g.entity, rec.key, rec.frame, error)) {
            break;
        }
        rec.basis_version = f.basis_version;
        auto slots = g.slots;
        std::sort(slots.begin(), slots.end());
        rec.slots.reserve(slots.size());
        rec.values.resize(n_levels * slots.size());
        for (std::size_t s = 0; s < slots.size(); ++s) {
            rec.slots.push_back(slots[s].first);
            for (std::size_t l = 0; l < n_levels; ++l) {
                rec.values[l * slots.size() + s] = level_values[l][slots[s].second];
            }
        }
        slot_count += rec.slots.size();
        records.push_back(std::move(rec));
    }
    std::sort(records.begin(), records.end(), [](const Record& a, const Record& b) { return a.key < b.key; });
    agreeOrThrow(error, comm);

    // The part of this rank: header, record offset table, records.
    ByteWriter data;
    std::vector<std::uint64_t> offsets;
    offsets.reserve(records.size() + 1u);
    for (const auto& rec : records) {
        offsets.push_back(data.bytes.size());
        putRecord(data, rec, n_levels);
    }
    offsets.push_back(data.bytes.size());
    ByteWriter part;
    part.putSpan(std::span<const char>(kPartMagic.data(), kPartMagic.size()));
    part.put(kEndianMarker);
    part.put(static_cast<std::uint32_t>(kFormatVersion));
    part.put(static_cast<std::uint32_t>(n_levels));
    part.put(static_cast<std::uint64_t>(records.size()));
    part.putSpan(std::span<const std::uint64_t>(offsets));
    part.bytes.insert(part.bytes.end(), data.bytes.begin(), data.bytes.end());
    const std::uint64_t checksum = fnv1a(part.bytes.data(), part.bytes.size());

    // Everything goes to "<directory>.partial" first; the finished checkpoint
    // replaces <directory> by renames, so a failed write leaves the previous
    // checkpoint of that directory intact.
    auto target = directory.lexically_normal();
    if (target.filename().empty()) {
        target = target.parent_path();
    }
    auto staging = target;
    staging += ".partial";
    auto previous = target;
    previous += ".previous";
    if (comm.rank() == 0) {
        std::error_code ec;
        std::filesystem::remove_all(staging, ec);
        std::filesystem::create_directories(staging, ec);
        if (ec) {
            error = "cannot create directory '" + staging.string() + "': " + ec.message();
        }
    }
    agreeOrThrow(error, comm);
    {
        std::ofstream os(partPath(staging, comm.rank()), std::ios::binary | std::ios::trunc);
        os.write(part.bytes.data(), static_cast<std::streamsize>(part.bytes.size()));
        os.flush();
        if (!os) {
            error = "cannot write '" + partPath(staging, comm.rank()).string() + "'";
        }
    }
    agreeOrThrow(error, comm);

    const auto [connectivity, geometry] = meshFingerprints(system, comm);
    const auto total_slots = sumUint64(slot_count, comm);
    const std::array<std::uint64_t, 3> mine{records.size(), part.bytes.size(), checksum};
    const auto all = collectiveGatherWords(mine, comm, "field-state part table");

    if (comm.rank() == 0) {
        std::ostringstream m;
        m << kManifestHeader << " " << kFormatVersion << "\n";
        m << "writer_ranks " << comm.size() << "\n";
        m << "id_source " << system.persistentIdSource() << "\n";
        m << "connectivity_fingerprint " << hex64(connectivity) << "\n";
        m << "geometry_fingerprint " << hex64(geometry) << "\n";
        m << "slot_count " << total_slots << "\n";
        m << "levels " << n_levels;
        for (const auto& name : names) {
            m << " " << name;
        }
        m << "\n";
        for (const auto& f : fields) {
            m << "field " << f.name << " " << hex64(f.basis_version) << " " << f.components << " " << f.signature
              << "\n";
        }
        for (std::size_t r = 0; r + 2u < all.size(); r += 3u) {
            m << "part " << all[r] << " " << all[r + 1u] << " " << hex64(all[r + 2u]) << "\n";
        }
        for (const auto& [k, v] : metadata) {
            m << "meta " << k << " " << v << "\n";
        }
        const auto body = m.str();
        m << "checksum " << hex64(fieldStateManifestChecksum(body)) << "\n";
        m << "end\n";
        {
            std::ofstream os(staging / "manifest", std::ios::trunc);
            os << m.str();
            os.flush();
            if (!os) {
                error = "cannot write '" + (staging / "manifest").string() + "'";
            }
        }
        if (error.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(previous, ec);
            ec.clear();
            if (std::filesystem::exists(target)) {
                std::filesystem::rename(target, previous, ec);
            }
            if (!ec) {
                std::filesystem::rename(staging, target, ec);
            }
            if (ec) {
                error = "cannot publish the checkpoint '" + target.string() + "': " + ec.message();
            } else {
                std::filesystem::remove_all(previous, ec);
            }
        }
    }
    agreeOrThrow(error, comm);
}

} // namespace

void writeFieldStateRecords(const FESystem& system,
                            const std::filesystem::path& directory,
                            std::span<const FieldStateLevel> levels,
                            std::span<const std::pair<std::string, std::string>> metadata)
{
    const auto comm = systemCommunicator(system);
    std::string error;
    std::vector<const backends::GenericVector*> vectors;
    std::vector<std::string> names;
    for (const auto& level : levels) {
        vectors.push_back(level.vector);
        names.push_back(level.name);
    }
    const auto rows = commonOwnedRows(vectors, system.dofHandler().getNumDofs(), error);
    agreeOrThrow(error, comm);
    std::vector<std::vector<double>> values(levels.size(), std::vector<double>(rows.size(), 0.0));
    for (std::size_t l = 0; l < levels.size(); ++l) {
        // Read-only use of the backend's ghosted read view.
        auto* vec = const_cast<backends::GenericVector*>(levels[l].vector);
        auto view = vec->createGhostedReadView();
        FE_CHECK_NOT_NULL(view.get(), "FieldStateRecords: read view");
        view->getVectorEntries(rows, values[l]);
    }
    writeRecordsAt(system, directory, rows, names, values, metadata, comm);
}

void writeFieldStateRecords(const FESystem& system,
                            const std::filesystem::path& directory,
                            std::span<const GlobalIndex> owned_rows,
                            std::span<const FieldStateValues> levels,
                            std::span<const std::pair<std::string, std::string>> metadata)
{
    const auto comm = systemCommunicator(system);
    std::vector<std::string> names;
    std::vector<std::vector<double>> values;
    for (const auto& level : levels) {
        names.push_back(level.name);
        values.emplace_back(level.values.begin(), level.values.end());
    }
    writeRecordsAt(system, directory, std::vector<GlobalIndex>(owned_rows.begin(), owned_rows.end()), names, values,
                   metadata, comm);
}

// ===========================================================================
// Manifest
// ===========================================================================

FieldStateManifest readFieldStateManifest(const FESystem& system, const std::filesystem::path& directory)
{
    const auto comm = systemCommunicator(system);
    FieldStateManifest m;
    std::string error;
    try {
        std::ifstream in(directory / "manifest");
        FE_THROW_IF(!in, InvalidArgumentException,
                    "no checkpoint manifest at '" + (directory / "manifest").string() + "'");
        std::string line;
        bool ended = false;
        bool header = false;
        bool checked = false;
        std::string body;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (!checked && tag != "checksum") {
                body += line + "\n";
            }
            if (tag == "checksum") {
                std::string h;
                ls >> h;
                FE_THROW_IF(h.empty() || parseHex64(h) != fieldStateManifestChecksum(body), InvalidArgumentException,
                            "the checkpoint manifest is corrupted (its checksum differs)");
                checked = true;
            } else if (checked && tag != "end") {
                FE_THROW(InvalidArgumentException, "the checkpoint manifest has entries after its checksum");
            } else if (tag == kManifestHeader) {
                ls >> m.format_version;
                header = true;
            } else if (tag == "writer_ranks") {
                ls >> m.writer_ranks;
            } else if (tag == "id_source") {
                ls >> m.id_source;
            } else if (tag == "connectivity_fingerprint") {
                std::string h;
                ls >> h;
                m.connectivity_fingerprint = parseHex64(h);
            } else if (tag == "geometry_fingerprint") {
                std::string h;
                ls >> h;
                m.geometry_fingerprint = parseHex64(h);
            } else if (tag == "slot_count") {
                ls >> m.slot_count;
            } else if (tag == "levels") {
                std::size_t count = 0;
                ls >> count;
                m.levels.resize(count);
                for (auto& name : m.levels) {
                    ls >> name;
                }
            } else if (tag == "field") {
                FieldStateFieldEntry f;
                std::string h;
                ls >> f.name >> h >> f.components;
                f.basis_version = parseHex64(h);
                std::getline(ls >> std::ws, f.signature);
                m.fields.push_back(std::move(f));
            } else if (tag == "part") {
                FieldStatePartEntry p;
                std::string h;
                ls >> p.records >> p.bytes >> h;
                p.checksum = parseHex64(h);
                m.parts.push_back(p);
            } else if (tag == "meta") {
                std::string key;
                std::string value;
                ls >> key;
                std::getline(ls >> std::ws, value);
                m.metadata.emplace_back(std::move(key), std::move(value));
            } else if (tag == "end") {
                ended = true;
            }
        }
        FE_THROW_IF(!header || !ended, InvalidArgumentException,
                    "the checkpoint manifest is incomplete or not a field-state manifest");
        FE_THROW_IF(!checked, InvalidArgumentException, "the checkpoint manifest has no checksum");
        FE_THROW_IF(m.format_version != kFormatVersion, InvalidArgumentException,
                    "checkpoint format version " + std::to_string(m.format_version) + " is not " +
                        std::to_string(kFormatVersion));
        FE_THROW_IF(static_cast<int>(m.parts.size()) != m.writer_ranks, InvalidArgumentException,
                    "the checkpoint manifest lists " + std::to_string(m.parts.size()) + " parts for " +
                        std::to_string(m.writer_ranks) + " writer ranks");
    } catch (const std::exception& e) {
        error = plainMessage(e);
    }
    agreeOrThrow(error, comm);

    // Field set and spaces.
    auto fields = collectFields(system, error);
    if (error.empty()) {
        std::vector<std::string> missing;
        std::vector<std::string> extra;
        for (const auto& f : fields) {
            const auto it = std::find_if(m.fields.begin(), m.fields.end(),
                                         [&](const FieldStateFieldEntry& e) { return e.name == f.name; });
            if (it == m.fields.end()) {
                missing.push_back(f.name);
            } else if (it->basis_version != f.basis_version) {
                error = "field '" + f.name + "' has another space or basis than in the checkpoint: checkpoint {" +
                        it->signature + "}, this system {" + f.signature + "}";
                break;
            }
        }
        for (const auto& e : m.fields) {
            if (std::none_of(fields.begin(), fields.end(), [&](const FieldInfo& f) { return f.name == e.name; })) {
                extra.push_back(e.name);
            }
        }
        if (error.empty() && (!missing.empty() || !extra.empty())) {
            error = "the unknown fields differ from the checkpoint's:";
            if (!missing.empty()) {
                error += " not in the checkpoint:";
                for (const auto& s : missing) error += " '" + s + "'";
            }
            if (!extra.empty()) {
                error += " only in the checkpoint:";
                for (const auto& s : extra) error += " '" + s + "'";
            }
        }
    }
    agreeOrThrow(error, comm);

    if (m.id_source != system.persistentIdSource()) {
        error = "the checkpoint's entity ids come from '" + m.id_source + "', this system's from '" +
                std::string(system.persistentIdSource()) + "'";
    }
    agreeOrThrow(error, comm);

    const auto [connectivity, geometry] = meshFingerprints(system, comm);
    if (connectivity != m.connectivity_fingerprint) {
        error = "the mesh connectivity differs from the checkpoint's (cell or vertex ids, or which vertices a cell "
                "has)";
    } else if (geometry != m.geometry_fingerprint) {
        error = "the mesh coordinates differ from the checkpoint's";
    }
    agreeOrThrow(error, comm);
    return m;
}

// ===========================================================================
// Read
// ===========================================================================

namespace {

/// Restore the named levels at @p rows into @p staged ([level][row]); collective, refuses on any rank's error.
void readRecordsAt(const FESystem& system,
                   const std::filesystem::path& directory,
                   const FieldStateManifest& manifest,
                   const std::vector<GlobalIndex>& rows,
                   const std::vector<std::string>& names,
                   std::vector<std::vector<double>>& staged,
                   const CollectiveCommunicator& comm)
{
    const int p = comm.size();
    const int me = comm.rank();
    std::string error;
    auto fields = collectFields(system, error);
    const auto n_levels = manifest.levels.size();

    // Reader field of each checkpoint field index, and the level of each target.
    std::vector<int> reader_field(manifest.fields.size(), -1);
    for (std::size_t i = 0; i < manifest.fields.size(); ++i) {
        for (std::size_t j = 0; j < fields.size(); ++j) {
            if (fields[j].name == manifest.fields[i].name) {
                reader_field[i] = static_cast<int>(j);
            }
        }
    }
    std::vector<std::size_t> target_level(names.size(), 0);
    for (std::size_t t = 0; t < names.size(); ++t) {
        const auto it = std::find(manifest.levels.begin(), manifest.levels.end(), names[t]);
        if (it == manifest.levels.end() && error.empty()) {
            error = "the checkpoint has no level '" + names[t] + "'";
        }
        target_level[t] = static_cast<std::size_t>(std::distance(manifest.levels.begin(), it));
    }
    agreeOrThrow(error, comm);

    // 1. Read a contiguous range of the global record sequence (independent of the writer count).
    std::uint64_t total = 0;
    std::vector<std::uint64_t> part_first;
    for (const auto& part : manifest.parts) {
        part_first.push_back(total);
        total += part.records;
    }
    const std::uint64_t lo = total * static_cast<std::uint64_t>(me) / static_cast<std::uint64_t>(p);
    const std::uint64_t hi = total * static_cast<std::uint64_t>(me + 1) / static_cast<std::uint64_t>(p);
    std::vector<std::vector<char>> outgoing(static_cast<std::size_t>(p));
    try {
        for (std::size_t part = 0; part < manifest.parts.size(); ++part) {
            const auto first = part_first[part];
            const auto last = first + manifest.parts[part].records;
            const bool verify = static_cast<int>(part % static_cast<std::size_t>(p)) == me;
            if (!verify && (last <= lo || first >= hi)) {
                continue;
            }
            const auto path = partPath(directory, static_cast<int>(part));
            std::ifstream in(path, std::ios::binary);
            FE_THROW_IF(!in, InvalidArgumentException, "cannot open '" + path.string() + "'");
            if (verify) {
                std::uint64_t h = 0xcbf29ce484222325ULL;
                std::uint64_t bytes = 0;
                std::vector<char> buffer(1u << 20);
                while (in) {
                    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                    const auto got = static_cast<std::size_t>(in.gcount());
                    h = fnv1a(buffer.data(), got, h);
                    bytes += got;
                }
                FE_THROW_IF(bytes != manifest.parts[part].bytes || h != manifest.parts[part].checksum,
                            InvalidArgumentException,
                            "checkpoint part '" + path.string() + "' is corrupted (size or checksum differs)");
                in.clear();
                in.seekg(0);
            }
            if (last <= lo || first >= hi) {
                continue;
            }
            std::array<char, 8> magic{};
            in.read(magic.data(), 8);
            std::uint64_t endian = 0;
            std::uint32_t version = 0;
            std::uint32_t levels_in_part = 0;
            std::uint64_t count = 0;
            in.read(reinterpret_cast<char*>(&endian), sizeof(endian));
            in.read(reinterpret_cast<char*>(&version), sizeof(version));
            in.read(reinterpret_cast<char*>(&levels_in_part), sizeof(levels_in_part));
            in.read(reinterpret_cast<char*>(&count), sizeof(count));
            FE_THROW_IF(!in || magic != kPartMagic, InvalidArgumentException,
                        "'" + path.string() + "' is not a field-state part");
            FE_THROW_IF(endian != kEndianMarker, InvalidArgumentException,
                        "'" + path.string() + "' was written with another byte order");
            FE_THROW_IF(version != static_cast<std::uint32_t>(kFormatVersion) || levels_in_part != n_levels ||
                            count != manifest.parts[part].records,
                        InvalidArgumentException, "'" + path.string() + "' does not match the manifest");
            const std::uint64_t i0 = std::max(lo, first) - first;
            const std::uint64_t i1 = std::min(hi, last) - first;
            const std::streamoff table = 8 + 8 + 4 + 4 + 8;
            std::vector<std::uint64_t> offsets(static_cast<std::size_t>(i1 - i0 + 1));
            in.seekg(table + static_cast<std::streamoff>(i0 * 8u));
            in.read(reinterpret_cast<char*>(offsets.data()), static_cast<std::streamsize>(offsets.size() * 8u));
            const std::streamoff data_start = table + static_cast<std::streamoff>((count + 1u) * 8u);
            std::vector<char> data(static_cast<std::size_t>(offsets.back() - offsets.front()));
            in.seekg(data_start + static_cast<std::streamoff>(offsets.front()));
            in.read(data.data(), static_cast<std::streamsize>(data.size()));
            FE_THROW_IF(!in, InvalidArgumentException, "cannot read '" + path.string() + "'");
            ByteReader reader(data.data(), data.size());
            for (std::uint64_t i = i0; i < i1; ++i) {
                auto rec = getRecord(reader, n_levels);
                FE_THROW_IF(rec.key.field >= manifest.fields.size(), InvalidArgumentException,
                            "'" + path.string() + "' names an unknown field");
                ByteWriter w;
                putRecord(w, rec, n_levels);
                auto& dest = outgoing[static_cast<std::size_t>(keyHash(rec.key) % static_cast<std::uint64_t>(p))];
                dest.insert(dest.end(), w.bytes.begin(), w.bytes.end());
            }
        }
    } catch (const std::exception& e) {
        error = plainMessage(e);
    }
    agreeOrThrow(error, comm);

    // 2. Records to their rendezvous rank.
    auto incoming_records = exchangeBytes(std::move(outgoing), comm);
    std::unordered_map<RecordKey, std::vector<Record>, KeyHasher> table;
    try {
        for (const auto& buffer : incoming_records) {
            ByteReader r(buffer.data(), buffer.size());
            while (!r.done()) {
                auto rec = getRecord(r, n_levels);
                table[rec.key].push_back(std::move(rec));
            }
        }
    } catch (const std::exception& e) {
        error = plainMessage(e);
    }
    incoming_records.clear();

    // 3. Requests for the owned entities of this rank.
    auto groups = groupRows(fields, rows, error);
    std::vector<std::vector<char>> requests(static_cast<std::size_t>(p));
    std::vector<std::vector<std::size_t>> request_groups(static_cast<std::size_t>(p));
    std::vector<RecordKey> group_keys(groups.size());
    std::vector<std::vector<std::int64_t>> group_frames(groups.size());
    std::vector<std::uint32_t> manifest_index_of_field(fields.size(), 0);
    for (std::size_t i = 0; i < manifest.fields.size(); ++i) {
        if (reader_field[i] >= 0) {
            manifest_index_of_field[static_cast<std::size_t>(reader_field[i])] = static_cast<std::uint32_t>(i);
        }
    }
    for (std::size_t g = 0; g < groups.size() && error.empty(); ++g) {
        const auto& f = fields[static_cast<std::size_t>(groups[g].field)];
        RecordKey key;
        key.field = manifest_index_of_field[static_cast<std::size_t>(groups[g].field)];
        key.phase = 0;
        if (!entityIdentity(system, f, groups[g].entity, key, group_frames[g], error)) {
            break;
        }
        group_keys[g] = key;
        const auto dest = static_cast<std::size_t>(keyHash(key) % static_cast<std::uint64_t>(p));
        ByteWriter w;
        putKey(w, key);
        requests[dest].insert(requests[dest].end(), w.bytes.begin(), w.bytes.end());
        request_groups[dest].push_back(g);
    }
    agreeOrThrow(error, comm);
    auto incoming_requests = exchangeBytes(std::move(requests), comm);

    // 4. Rendezvous: reply with every record of the key (writer frame, slots, values).
    std::vector<std::vector<char>> replies(static_cast<std::size_t>(p));
    std::uint64_t used_records = 0;
    std::uint64_t held_records = 0;
    std::unordered_map<RecordKey, bool, KeyHasher> used;
    for (const auto& [key, list] : table) {
        held_records += list.size();
    }
    try {
        for (int src = 0; src < p; ++src) {
            const auto& buffer = incoming_requests[static_cast<std::size_t>(src)];
            ByteReader r(buffer.data(), buffer.size());
            ByteWriter w;
            while (!r.done()) {
                const auto key = getKey(r);
                const auto it = table.find(key);
                if (it == table.end()) {
                    w.put(std::uint32_t{0});
                    continue;
                }
                // Several records of one key come from writers that owned different slots.
                std::vector<std::int64_t> frame = it->second.front().frame;
                std::vector<std::uint32_t> slots;
                std::vector<double> values;
                std::vector<char> seen;
                for (const auto& rec : it->second) {
                    if (rec.frame != frame) {
                        throw std::runtime_error("the writers of " +
                                                 describeKey(key, manifest.fields[key.field].name) +
                                                 " disagree on its vertex frame");
                    }
                    if (rec.basis_version != manifest.fields[key.field].basis_version) {
                        throw std::runtime_error(describeKey(key, manifest.fields[key.field].name) +
                                                 " has another basis version than its field (basis changes, F6)");
                    }
                    for (std::size_t s = 0; s < rec.slots.size(); ++s) {
                        const auto slot = rec.slots[s];
                        if (seen.size() <= slot) seen.resize(slot + 1u, 0);
                        if (seen[slot]) {
                            throw std::runtime_error("slot " + std::to_string(slot) + " of " +
                                                     describeKey(key, manifest.fields[key.field].name) +
                                                     " was written twice");
                        }
                        seen[slot] = 1;
                        slots.push_back(slot);
                        for (std::size_t l = 0; l < n_levels; ++l) {
                            values.push_back(rec.values[l * rec.slots.size() + s]);
                        }
                    }
                }
                if (!used[key]) {
                    used[key] = true;
                    used_records += it->second.size();
                }
                w.put(static_cast<std::uint32_t>(it->second.size()));
                w.put(static_cast<std::uint32_t>(frame.size()));
                w.put(static_cast<std::uint32_t>(slots.size()));
                w.putSpan(std::span<const std::int64_t>(frame));
                w.putSpan(std::span<const std::uint32_t>(slots));
                w.putSpan(std::span<const double>(values)); // [slot][level]
            }
            replies[static_cast<std::size_t>(src)] = std::move(w.bytes);
        }
    } catch (const std::exception& e) {
        error = plainMessage(e);
    }
    incoming_requests.clear();
    table.clear();
    agreeOrThrow(error, comm);
    auto incoming_replies = exchangeBytes(std::move(replies), comm);

    // 5. Map writer slots onto this rank's owned slots.
    staged.assign(names.size(), std::vector<double>(rows.size(), 0.0));
    std::vector<char> assigned(rows.size(), 0);
    std::uint64_t assigned_count = 0;
    try {
        for (int src = 0; src < p; ++src) {
            const auto& buffer = incoming_replies[static_cast<std::size_t>(src)];
            ByteReader r(buffer.data(), buffer.size());
            for (const auto g : request_groups[static_cast<std::size_t>(src)]) {
                const auto& group = groups[g];
                const auto& f = fields[static_cast<std::size_t>(group.field)];
                const auto& key = group_keys[g];
                const auto found = r.get<std::uint32_t>();
                if (found == 0u) {
                    throw std::runtime_error(describeKey(key, f.name) +
                                             " has no record in the checkpoint (the mesh or layout differs)");
                }
                const auto n_frame = r.get<std::uint32_t>();
                const auto n_slots = r.get<std::uint32_t>();
                std::vector<std::int64_t> writer_frame;
                std::vector<std::uint32_t> writer_slots;
                std::vector<double> values;
                r.getInto(writer_frame, n_frame);
                r.getInto(writer_slots, n_slots);
                r.getInto(values, static_cast<std::size_t>(n_slots) * n_levels);

                const auto comps = static_cast<std::uint32_t>(f.global ? 1 : f.components);
                const auto list_size = group.entity.list_size;
                const auto modes = list_size / comps;
                // Writer mode of each reader mode (identity unless the frames differ).
                std::vector<int> writer_mode(modes);
                std::iota(writer_mode.begin(), writer_mode.end(), 0);
                const auto& reader_frame = group_frames[g];
                if (writer_frame.size() != reader_frame.size()) {
                    throw std::runtime_error(describeKey(key, f.name) + " has another number of modes than in the checkpoint");
                }
                double sign = 1.0;
                const bool is_face = key.kind == static_cast<std::uint8_t>(KindCode::Face);
                if (f.vector_basis && writer_frame != reader_frame) {
                    // Oriented moments: one normal moment of a face changes sign
                    // with the face orientation; tangential face moments and
                    // cell moments mix under the Piola map and are not re-framed.
                    std::string why;
                    if (!is_face || !f.normal_moments || modes != 1u) {
                        throw std::runtime_error(describeKey(key, f.name) +
                                                 " lists its vertices in another order than in the checkpoint; "
                                                 "re-framing the moments of an H(curl)/H(div) basis on a reflected "
                                                 "or rotated face or cell is not supported");
                    }
                    const auto parity = faceFrameOrientation(reader_frame, writer_frame, why);
                    if (parity == 0) {
                        throw std::runtime_error(describeKey(key, f.name) + " " + why);
                    }
                    sign = static_cast<double>(parity);
                } else if (modes > 1u && writer_frame != reader_frame) {
                    std::string why;
                    std::vector<int> map;
                    const bool ok = is_face
                                        ? faceModeMap(reader_frame, writer_frame, static_cast<int>(modes), map, why)
                                        : interiorModeMap(f, group.entity.id, reader_frame, writer_frame,
                                                      static_cast<int>(modes), map, why);
                    if (!ok) {
                        throw std::runtime_error(describeKey(key, f.name) + " " + why);
                    }
                    writer_mode = std::move(map);
                }
                // Reader slot of each writer slot.
                std::vector<std::int64_t> reader_slot_of_writer(list_size, -1);
                for (std::uint32_t c = 0; c < comps; ++c) {
                    for (std::uint32_t d = 0; d < modes; ++d) {
                        const auto ws = c * modes + static_cast<std::uint32_t>(writer_mode[d]);
                        if (ws < list_size) {
                            reader_slot_of_writer[ws] = c * modes + d;
                        }
                    }
                }
                std::unordered_map<std::uint32_t, std::size_t> owned; // reader slot -> row index
                for (const auto& [slot, row_index] : group.slots) {
                    owned.emplace(slot, row_index);
                }
                for (std::uint32_t s = 0; s < n_slots; ++s) {
                    const auto ws = writer_slots[s];
                    if (ws >= list_size || reader_slot_of_writer[ws] < 0) {
                        throw std::runtime_error(describeKey(key, f.name) + " has a slot outside this layout");
                    }
                    const auto rs = static_cast<std::uint32_t>(reader_slot_of_writer[ws]);
                    const auto it = owned.find(rs);
                    if (it == owned.end()) {
                        continue; // owned by another reader rank
                    }
                    if (assigned[it->second]) {
                        throw std::runtime_error(describeKey(key, f.name) + " received two values for one DOF");
                    }
                    assigned[it->second] = 1;
                    ++assigned_count;
                    for (std::size_t t = 0; t < names.size(); ++t) {
                        staged[t][it->second] = sign * values[static_cast<std::size_t>(s) * n_levels + target_level[t]];
                    }
                }
            }
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (!assigned[i]) {
                throw std::runtime_error("DOF " + std::to_string(rows[i]) +
                                         " received no value from the checkpoint (the layout differs)");
            }
        }
    } catch (const std::exception& e) {
        error = plainMessage(e);
    }
    agreeOrThrow(error, comm);

    // 6. Every record used and every written slot restored exactly once.
    const auto all_used = sumUint64(used_records, comm);
    const auto all_held = sumUint64(held_records, comm);
    const auto all_assigned = sumUint64(assigned_count, comm);
    if (all_used != all_held) {
        error = std::to_string(all_held - all_used) +
                " checkpoint records match no entity of this system (the mesh or layout differs)";
    } else if (all_assigned != manifest.slot_count) {
        error = "restored " + std::to_string(all_assigned) + " DOF values but the checkpoint holds " +
                std::to_string(manifest.slot_count);
    }
    agreeOrThrow(error, comm);

}

} // namespace

void readFieldStateRecords(const FESystem& system,
                           const std::filesystem::path& directory,
                           const FieldStateManifest& manifest,
                           std::span<const FieldStateTarget> targets)
{
    const auto comm = systemCommunicator(system);
    std::string error;
    std::vector<const backends::GenericVector*> vectors;
    std::vector<std::string> names;
    for (const auto& t : targets) {
        vectors.push_back(t.vector);
        names.push_back(t.name);
    }
    const auto rows = commonOwnedRows(vectors, system.dofHandler().getNumDofs(), error);
    agreeOrThrow(error, comm);
    std::vector<std::vector<double>> staged;
    readRecordsAt(system, directory, manifest, rows, names, staged, comm);
    for (std::size_t t = 0; t < targets.size(); ++t) {
        auto view = targets[t].vector->createAssemblyView();
        FE_CHECK_NOT_NULL(view.get(), "FieldStateRecords: assembly view");
        view->beginAssemblyPhase();
        view->setVectorEntries(rows, staged[t]);
        view->finalizeAssembly();
        targets[t].vector->markModified();
        targets[t].vector->updateGhosts();
    }
}

void readFieldStateRecords(const FESystem& system,
                           const std::filesystem::path& directory,
                           const FieldStateManifest& manifest,
                           std::span<const GlobalIndex> owned_rows,
                           std::span<const FieldStateOutput> outputs)
{
    const auto comm = systemCommunicator(system);
    std::string error;
    std::vector<std::string> names;
    for (const auto& o : outputs) {
        names.push_back(o.name);
        if (error.empty() && o.values.size() != owned_rows.size()) {
            error = "an output has another size than the owned rows";
        }
    }
    agreeOrThrow(error, comm);
    std::vector<std::vector<double>> staged;
    readRecordsAt(system, directory, manifest, std::vector<GlobalIndex>(owned_rows.begin(), owned_rows.end()), names,
                  staged, comm);
    for (std::size_t t = 0; t < outputs.size(); ++t) {
        std::copy(staged[t].begin(), staged[t].end(), outputs[t].values.begin());
    }
}

} // namespace systems
} // namespace FE
} // namespace svmp
