/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/PlanarMaterialTransport.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#include "Assembly/Assembler.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

namespace svmp::FE::systems
{
namespace
{
using interfaces::PlanarMaterialTriangle;
using Point = std::array<Real, 3>;
template <class F>
void collectivePreparation(const CollectiveCommunicator& comm, const char* phase, F&& prepare)
{
    std::exception_ptr failure;
    try {
        prepare();
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, phase);
}

#if FE_HAS_MPI
// Count incidences on the owned mesh. Exchanging only each partition's rim
// excludes interior seams and works with zero halo or omitted face tables.
std::optional<interfaces::detail::PlanarMaterialCutBuilder::ExteriorEdges>
physicalExterior(const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm)
{
#if SVMP_FE_WITH_MESH
    using Edges = interfaces::detail::PlanarMaterialCutBuilder::ExteriorEdges;
    const auto* native = dynamic_cast<const assembly::MeshAccess*>(&mesh);
    bool numbered = native != nullptr;
    std::vector<std::uint64_t> rim;
    collectivePreparation(comm, "identify planar background edges", [&] {
        if (!native) return;
        std::map<Edges::value_type, unsigned> incidences;
        std::vector<GlobalIndex> nodes;
        mesh.forEachCell([&](GlobalIndex cell) {
            mesh.getCellNodes(cell, nodes);
            if (nodes.size() != 3)
                throw std::invalid_argument("planar material requires three background vertices");
            std::array<GlobalIndex, 3> ids;
            for (std::size_t i = 0; i < 3; ++i) {
                const auto id = native->assignedVertexGlobalId(nodes[i]);
                if (!id) { numbered = false; return; }
                ids[i] = *id;
            }
            if (mesh.isOwnedCell(cell))
                for (std::size_t i = 0; i < 3; ++i)
                    ++incidences[std::minmax(ids[i], ids[(i + 1) % 3])];
        });
        for (const auto& [edge, count] : incidences) {
            if (count == 1) {
                rim.push_back(static_cast<std::uint64_t>(edge.first));
                rim.push_back(static_cast<std::uint64_t>(edge.second));
            }
        }
    });
    // Adapters with only local vertex numbering retain their face-based path.
    if (collectiveAnyTrue(!numbered, comm))
        return std::nullopt;
    const auto all = collectiveGatherWords(rim, comm, "match planar partition edges");
    Edges exterior;
    collectivePreparation(comm, "resolve planar exterior edges", [&] {
        std::map<Edges::value_type, unsigned> counts;
        for (std::size_t i = 0; i < all.size(); i += 2)
            ++counts[{static_cast<GlobalIndex>(all[i]), static_cast<GlobalIndex>(all[i + 1])}];
        for (const auto& [edge, count] : counts)
            if (count == 1)
                exterior.insert(edge);
    });
    return exterior;
#else
    (void)mesh;
    (void)comm;
    return std::nullopt;
#endif
}

// Every source uses its accepted parent's owner. Destination bounds include
// the rank's halo so both traces of an aligned interface agree.
using Box = std::array<Real, 4>; // xmin, ymin, xmax, ymax
Box emptyBox()
{
    constexpr auto inf = std::numeric_limits<Real>::infinity();
    return {inf, inf, -inf, -inf};
}
void include(Box& box, const Point& x)
{
    for (unsigned d = 0; d < 2; ++d) {
        if (!std::isfinite(x[d]))
            throw std::invalid_argument("nonfinite planar material position");
        box[d] = std::min(box[d], x[d]);
        box[2 + d] = std::max(box[2 + d], x[d]);
    }
}
bool intersects(const Box& a, const Box& b)
{
    return a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
}

constexpr int fixed_words = 34; // source key, 3x3x3 coordinates, three edge ids, exact chart size
void append(std::vector<std::uint64_t>& words, const PlanarMaterialTriangle& t)
{
    interfaces::detail::forEachSourceWord(t, [&](std::uint64_t word) { words.push_back(word); });
}
PlanarMaterialTriangle unpack(std::span<const std::uint64_t>& record)
{
    if (record.size() < fixed_words || record[fixed_words - 1] > record.size() - fixed_words)
        throw std::invalid_argument("truncated planar material trajectory");
    const auto* words = record.data();
    const auto size = fixed_words + static_cast<std::size_t>(record[fixed_words - 1]);
    PlanarMaterialTriangle t;
    t.source_parent_global_id = static_cast<GlobalIndex>(*words++);
    t.source_region = *words++;
    t.source_simplex = static_cast<LocalIndex>(*words++);
    for (auto* chart : {&t.source_coordinates, &t.departure, &t.arrival})
        for (auto& p : *chart)
            for (auto& x : p)
                x = std::bit_cast<Real>(*words++);
    std::copy_n(words, 3, t.interface_edges.begin());
    t.source_chart_words.assign(record.begin() + fixed_words,
                                record.begin() + static_cast<std::ptrdiff_t>(size));
    record = record.subspan(size);
    return t;
}

struct WireBuffer {
    std::vector<int> counts, offsets;
    std::vector<std::uint64_t> words;
    explicit WireBuffer(std::size_t size) : counts(size), offsets(size) {}
    void allocate()
    {
        int total = 0;
        for (std::size_t r = 0; r < counts.size(); ++r) {
            if (counts[r] < 0 || counts[r] > std::numeric_limits<int>::max() - total)
                throw std::length_error("planar material exchange exceeds MPI count range");
            offsets[r] = total;
            total += counts[r];
        }
        words.resize(static_cast<std::size_t>(total));
    }
};
#endif
} // namespace

std::vector<PlanarMaterialTriangle> conformingPlanarMaterialSources(const interfaces::PlanarMaterialCut& cut,
    const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    std::shared_ptr<interfaces::detail::PlanarMaterialSourcePartition> partition;
    std::vector<std::uint64_t> local;
    collectivePreparation(comm, "prepare conforming material sources", [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("planar material mesh and communicator disagree");
        partition = Builder::prepareConformingSources(cut, mesh, local);
    });
    const auto knots = collectiveGatherWords(local, comm, "exchange material source edge knots");
    std::vector<PlanarMaterialTriangle> result;
    collectivePreparation(comm, "split conforming material sources", [&] {
        result = Builder::conformingSources(*partition, knots);
    });
    return result;
}

interfaces::PlanarMaterialCut buildDistributedPlanarMaterialCut(interfaces::CutInterfaceDomainRequest request,
                                                                const assembly::IMeshAccess& mesh,
                                                                std::span<const PlanarMaterialTriangle> owned,
                                                                const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    Builder::SourceSignatures signatures;
    std::uint64_t owned_digest = 0;
    collectivePreparation(comm, "planar material source ownership", [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("planar material mesh and communicator disagree");
        std::set<GlobalIndex> owned_parents;
        mesh.forEachOwnedCell([&](GlobalIndex cell) { owned_parents.insert(mesh.getCellGlobalId(cell)); });
        for (const auto& t : owned) {
            if (!owned_parents.contains(t.source_parent_global_id))
                throw std::invalid_argument("planar material must be sent by its accepted parent owner");
        }
        owned_digest = Builder::sourceDigest(owned, &signatures);
    });
    if (!comm.isParallel())
        return Builder::build(std::move(request), mesh, owned, owned_digest, std::move(signatures));
#if FE_HAS_MPI
    // Reduce original owned sources once, before routing can replicate them or
    // drop an image that misses a receiver. Dry receivers take the same identity.
    std::uint64_t source_digest = 0;
    MPI_Allreduce(&owned_digest, &source_digest, 1, MPI_UINT64_T, MPI_SUM, comm.native());
    Box local = emptyBox();
    std::vector<Box> destinations;
    std::optional<WireBuffer> send, recv;
    collectivePreparation(comm, "planar material destination bounds", [&] {
        destinations.resize(static_cast<std::size_t>(comm.size()));
        send.emplace(destinations.size());
        recv.emplace(destinations.size());
        std::vector<Point> points;
        mesh.forEachCell([&](GlobalIndex cell) {
            mesh.getCellCoordinates(cell, points);
            for (const auto& p : points)
                include(local, p);
        });
    });
    MPI_Allgather(local.data(), 4, MPI_DOUBLE, destinations.data(), 4, MPI_DOUBLE, comm.native());
    collectivePreparation(comm, "route planar material images", [&] {
        std::vector<std::vector<std::uint64_t>> per_rank(destinations.size());
        for (const auto& t : owned) {
            const Box image = t.arrivalBounds();
            bool sent = false;
            for (std::size_t r = 0; r < destinations.size(); ++r) {
                if (intersects(image, destinations[r])) {
                    append(per_rank[r], t);
                    sent = true;
                }
            }
            if (!sent)
                t.validate(); // no receiver will check this map
        }
        for (std::size_t r = 0; r < per_rank.size(); ++r) {
            if (per_rank[r].size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::length_error("planar material destination exceeds MPI count range");
            send->counts[r] = static_cast<int>(per_rank[r].size());
        }
        send->allocate();
        for (std::size_t r = 0; r < per_rank.size(); ++r)
            std::copy(per_rank[r].begin(), per_rank[r].end(), send->words.begin() + send->offsets[r]);
    });
    MPI_Alltoall(send->counts.data(), 1, MPI_INT, recv->counts.data(), 1, MPI_INT, comm.native());
    collectivePreparation(comm, "receive planar material images", [&] { recv->allocate(); });
    MPI_Alltoallv(send->words.data(), send->counts.data(), send->offsets.data(), MPI_UINT64_T,
                  recv->words.data(), recv->counts.data(), recv->offsets.data(), MPI_UINT64_T, comm.native());
    std::optional<interfaces::PlanarMaterialCut> result;
    const auto exterior = physicalExterior(mesh, comm);
    collectivePreparation(comm, "intersect received planar material", [&] {
        std::vector<PlanarMaterialTriangle> visible;
        for (std::size_t r = 0; r < recv->counts.size(); ++r) {
            auto records = std::span<const std::uint64_t>{recv->words}.subspan(
                static_cast<std::size_t>(recv->offsets[r]), static_cast<std::size_t>(recv->counts[r]));
            while (!records.empty())
                visible.push_back(unpack(records));
        }
        result.emplace(Builder::build(std::move(request), mesh, visible, source_digest, std::move(signatures),
                                      exterior ? &*exterior : nullptr));
    });
    return std::move(*result);
#else
    throw std::invalid_argument("parallel planar material transport requires MPI");
#endif
}
} // namespace svmp::FE::systems
