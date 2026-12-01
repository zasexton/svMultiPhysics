/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/PlanarMaterialTransport.h"
#include "Assembly/Assembler.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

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

constexpr int words_per_triangle = 33; // source key, 3x3x3 coordinates, three edge identities
void append(std::vector<std::uint64_t>& words, const PlanarMaterialTriangle& t)
{
    words.push_back(static_cast<std::uint64_t>(t.source_parent_global_id));
    words.push_back(t.source_region);
    words.push_back(t.source_simplex);
    for (auto* chart : {&t.source_coordinates, &t.departure, &t.arrival})
        for (const auto& p : *chart)
            for (const auto x : p)
                words.push_back(std::bit_cast<std::uint64_t>(x));
    words.insert(words.end(), t.interface_edges.begin(), t.interface_edges.end());
}
PlanarMaterialTriangle unpack(const std::uint64_t* words)
{
    PlanarMaterialTriangle t;
    t.source_parent_global_id = static_cast<GlobalIndex>(*words++);
    t.source_region = *words++;
    t.source_simplex = static_cast<LocalIndex>(*words++);
    for (auto* chart : {&t.source_coordinates, &t.departure, &t.arrival})
        for (auto& p : *chart)
            for (auto& x : p)
                x = std::bit_cast<Real>(*words++);
    std::copy_n(words, 3, t.interface_edges.begin());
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
            if (counts[r] < 0 || counts[r] % words_per_triangle ||
                counts[r] > std::numeric_limits<int>::max() - total)
                throw std::length_error("planar material exchange exceeds MPI count range");
            offsets[r] = total;
            total += counts[r];
        }
        words.resize(static_cast<std::size_t>(total));
    }
};
#endif
} // namespace

interfaces::PlanarMaterialCut buildDistributedPlanarMaterialCut(interfaces::CutInterfaceDomainRequest request,
                                                                const assembly::IMeshAccess& mesh,
                                                                std::span<const PlanarMaterialTriangle> owned,
                                                                const CollectiveCommunicator& comm)
{
    std::set<GlobalIndex> owned_parents;
    collectivePreparation(comm, "planar material source ownership", [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("planar material mesh and communicator disagree");
        mesh.forEachOwnedCell([&](GlobalIndex cell) { owned_parents.insert(mesh.getCellGlobalId(cell)); });
        std::set<std::tuple<GlobalIndex, std::uint64_t, LocalIndex>> identities;
        for (const auto& t : owned) {
            if (!owned_parents.contains(t.source_parent_global_id))
                throw std::invalid_argument("planar material must be sent by its accepted parent owner");
            if (!identities.emplace(t.source_parent_global_id, t.source_region, t.source_simplex).second)
                throw std::invalid_argument("duplicate outgoing planar material simplex");
        }
    });
    if (!comm.isParallel())
        return interfaces::buildPlanarMaterialCut(std::move(request), mesh, owned);
#if FE_HAS_MPI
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
            Box image = emptyBox();
            for (const auto& x : t.arrival)
                include(image, x);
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
    collectivePreparation(comm, "intersect received planar material", [&] {
        std::vector<PlanarMaterialTriangle> visible;
        visible.reserve(recv->words.size() / words_per_triangle);
        for (std::size_t pos = 0; pos < recv->words.size(); pos += words_per_triangle)
            visible.push_back(unpack(recv->words.data() + pos));
        result.emplace(interfaces::buildPlanarMaterialCut(std::move(request), mesh, visible));
    });
    return std::move(*result);
#else
    throw std::invalid_argument("parallel planar material transport requires MPI");
#endif
}
} // namespace svmp::FE::systems
