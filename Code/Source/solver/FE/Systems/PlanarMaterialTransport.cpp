/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/PlanarMaterialTransport.h"
#include "Systems/ExactAccumulator.h"
#include "Systems/detail/PlanarMaterialProducerEpoch.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"
#include "Interfaces/detail/PlanarMaterialSweptEdge.h"
#include "Assembly/Assembler.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <new>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>

namespace svmp::FE::systems
{
std::uint64_t planarMaterialWordDigest(std::span<const std::uint64_t> words)
{
    return wordStreamDigest(kBytesStandardAvalanche, words);
}

namespace
{
using interfaces::PlanarMaterialTriangle;
using Point = std::array<Real, 3>;
// Each material phase runs and agrees through runCollectivePreparation.
template <class F>
void collectivePreparation(const CollectiveCommunicator& comm, const char* phase, F&& prepare)
{
    runCollectivePreparation(comm, phase, std::forward<F>(prepare));
}

// The request's mesh revision counters are rank-local. The distributed
// producer registers its complete receiving charts and source trajectories
// before routing, including on receivers with no material.
std::vector<std::uint64_t> sourceEpochWords(const interfaces::PlanarMaterialCut& cut,
                                            std::optional<std::uint64_t> distributed_mesh)
{
    using Word = std::uint64_t;
    const auto& r = cut.domain.request();
    const interfaces::GeneratedInterfaceMarkerKey key{r.source, r.generated_domain_id, r.isovalue, r.interface_marker};
    std::vector<Word> words{
        distributed_mesh.has_value(), distributed_mesh.value_or(0), distributed_mesh ? cut.trajectorySourceDigest() : 0,
        static_cast<Word>(r.interface_marker), r.source.layout_revision, r.source.value_revision,
        r.quadrature_policy_key, static_cast<Word>(r.resolvedInterfaceQuadratureOrder()),
        static_cast<Word>(r.resolvedVolumeQuadratureOrder()), static_cast<Word>(r.resolvedClippedVolumeQuadratureOrder()),
        std::bit_cast<Word>(r.tolerance), static_cast<Word>(r.coefficient_classification_policy),
        static_cast<Word>(r.achieved_interface_quadrature_order), static_cast<Word>(r.achieved_volume_quadrature_order),
        r.keep_degenerate_fragments, std::bit_cast<Word>(r.implicit_cut_root_tolerance),
        std::bit_cast<Word>(r.implicit_cut_root_coordinate_tolerance), static_cast<Word>(r.implicit_cut_root_max_iterations),
        static_cast<Word>(r.implicit_cut_max_subdivision_depth)};
    const auto append = [&](const std::string& value) {
        words.push_back(value.size());
        words.insert(words.end(), value.begin(), value.end());
    };
    append(key.stableKey());
    append(r.implicit_fallback_policy);
    append(r.implicit_fallback_status);
    append(r.required_implicit_cut_backend_qualification);
    append(r.geometry_tangent_policy);
    return words;
}

// Caller-routed cuts can hold different visible subsets. Check matching
// trajectories, then ask one publisher of each partially replicated source
// to provide its exact arrival for the receivers that omitted it.
void validateCallerRoutedSources(const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    using SourceId = interfaces::detail::PlanarMaterialSourceId;
    std::vector<std::uint64_t> local;
    collectivePreparation(comm, "prepare caller-routed material identities", [&] {
        for (const auto& [key, signature] : Builder::ownedSources(cut))
            local.insert(local.end(), {static_cast<std::uint64_t>(key.parent), key.region,
                                       static_cast<std::uint64_t>(key.simplex), signature,
                                       static_cast<std::uint64_t>(comm.rank())});
    });
    const auto all = collectiveGatherWords(local, comm, "exchange caller-routed material identities");
    bool partial = false;
    std::vector<std::uint64_t> images;
    collectivePreparation(comm, "validate caller-routed material identities", [&] {
        struct Registration {
            std::uint64_t signature;
            int publisher, receivers;
        };
        std::map<SourceId, Registration> sources;
        for (std::size_t i = 0; i < all.size(); i += 5) {
            const SourceId key{static_cast<GlobalIndex>(all[i]), all[i + 1], static_cast<LocalIndex>(all[i + 2])};
            const auto signature = all[i + 3];
            auto [it, inserted] = sources.try_emplace(key, Registration{signature, static_cast<int>(all[i + 4]), 0});
            if (!inserted && it->second.signature != signature)
                throw std::invalid_argument("caller-routed material differs between receivers for " + key.description());
            ++it->second.receivers;
        }
        for (const auto& [key, registration] : sources) {
            if (registration.receivers == comm.size()) continue;
            partial = true;
            if (registration.publisher == comm.rank()) Builder::appendCallerRoutedArrival(cut, key, images);
        }
    });
    if (partial) {
        const auto arrivals = collectiveGatherWords(images, comm, "exchange partially registered material arrivals");
        collectivePreparation(comm, "validate caller-routed material visibility", [&] {
            Builder::validateCallerRoutedVisibility(cut, arrivals);
        });
    }
}

#if FE_HAS_MPI
using Builder = interfaces::detail::PlanarMaterialCutBuilder;
#if SVMP_FE_WITH_MESH
using Word = std::uint64_t;
constexpr Word missing_id = std::numeric_limits<Word>::max();
using EdgePoints = std::array<std::array<Word, 3>, 2>;
using EndpointIds = std::array<Word, 2>;

// One parent side, potentially observed in several halo charts. Endpoint
// identities follow the physical endpoints in canonical coordinate order.
struct SideTopology {
    bool has_owner = false;
    Word face = missing_id;
    EndpointIds vertices{missing_id, missing_id};
    std::map<Word, EndpointIds> local_nodes;
};

bool couldShareSide(const SideTopology& a, const SideTopology& b)
{
    bool same = false, distinct = false;
    if (a.face != missing_id && b.face != missing_id) {
        same = a.face == b.face;
        distinct = a.face != b.face;
    }
    same |= a.vertices == b.vertices && a.vertices[0] != missing_id && a.vertices[1] != missing_id;
    for (unsigned k = 0; k < 2; ++k)
        distinct |= a.vertices[k] != missing_id && b.vertices[k] != missing_id && a.vertices[k] != b.vertices[k];
    for (const auto& [rank, nodes] : a.local_nodes) {
        if (const auto it = b.local_nodes.find(rank); it != b.local_nodes.end()) {
            same |= nodes == it->second;
            distinct |= nodes != it->second;
        }
    }
    if (same && distinct)
        throw std::invalid_argument("conflicting planar face and endpoint identities");
    // With no distinguishing evidence a coincident side might be a seam.
    // Checkpoint capture checks this frozen classification on every wet facet.
    return !distinct;
}

// All wire fields are 64-bit words. Publish each vertex once per visible
// triangle; the same parent may have a different corner order in a halo.
struct PartialParent {
    struct Corner {
        EdgePoints::value_type point;
        Word vertex, node;
    };
    Word rank, id, owned;
    std::array<Corner, 3> corners;
    std::array<Word, 3> faces;

    std::array<Corner, 2> side(std::size_t i) const
    {
        const auto& a = corners[i];
        const auto& b = corners[(i + 1) % 3];
        return a.point < b.point ? std::array{a, b} : std::array{b, a};
    }

    EdgePoints points(std::size_t i) const
    {
        const auto [a, b] = side(i);
        return {a.point, b.point};
    }
};
using ParentWords = std::array<Word, 3 + 3 * 5 + 3>;
static_assert(sizeof(PartialParent) == sizeof(ParentWords));

void resolveUnnumberedExterior(const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm,
                               Builder::UnnumberedExterior& exterior)
{
    const auto* native = dynamic_cast<const assembly::MeshAccess*>(&mesh);
    using Facet = Builder::UnnumberedExterior::value_type;
    std::map<Word, GlobalIndex> local_cells;
    std::vector<Word> published;
    collectivePreparation(comm, "identify unnumbered planar mesh coverage", [&] {
        std::map<Facet, Word> faces;
        const auto record_face = [&](GlobalIndex face, GlobalIndex cell) {
            if (const auto id = mesh.assignedFaceGlobalId(face))
                faces.emplace(Facet{cell, mesh.getLocalFaceIndex(face, cell)}, static_cast<Word>(*id));
        };
        mesh.forEachBoundaryFace(-1, record_face);
        if (native) mesh.forEachInteriorFace([&](GlobalIndex face, GlobalIndex a, GlobalIndex b) {
            record_face(face, a);
            record_face(face, b);
        });
        std::vector<Point> x;
        std::vector<GlobalIndex> nodes;
        mesh.forEachCell([&](GlobalIndex cell) {
            mesh.getCellCoordinates(cell, x);
            mesh.getCellNodes(cell, nodes);
            if (x.size() != 3 || nodes.size() != 3)
                throw std::invalid_argument("planar material requires three background vertices");
            PartialParent record{};
            record.rank = static_cast<Word>(comm.rank());
            record.id = static_cast<Word>(mesh.getCellGlobalId(cell));
            record.owned = mesh.isOwnedCell(cell);
            local_cells.emplace(record.id, cell);
            for (LocalIndex k = 0; k < 3; ++k) {
                auto& corner = record.corners[k];
                for (unsigned d = 0; d < 3; ++d)
                    corner.point[d] = std::bit_cast<Word>(x[k][d] == 0 ? Real{0} : x[k][d]);
                const auto id = native ? native->assignedVertexGlobalId(nodes[k]) : std::nullopt;
                corner.vertex = id ? static_cast<Word>(*id) : missing_id;
                corner.node = static_cast<Word>(nodes[k]);
                const auto face = faces.find({cell, k});
                record.faces[k] = face == faces.end() ? missing_id : face->second;
            }
            const auto words = std::bit_cast<ParentWords>(record);
            published.insert(published.end(), words.begin(), words.end());
        });
    });
    const auto all = collectiveGatherWords(published, comm, "match unnumbered planar edges");
    collectivePreparation(comm, "resolve unnumbered planar exterior", [&] {
        std::vector<PartialParent> parents;
        ParentWords words;
        parents.reserve(all.size() / words.size());
        for (std::size_t i = 0; i < all.size(); i += words.size()) {
            std::copy_n(all.data() + i, words.size(), words.begin());
            parents.push_back(std::bit_cast<PartialParent>(words));
        }
        std::map<EdgePoints, std::map<Word, SideTopology>> candidates;
        std::map<Word, EdgePoints> face_points;
        std::map<Word, EdgePoints::value_type> vertex_points;
        const auto merge_id = [](Word& current, Word observation) {
            if (observation == missing_id) return;
            if (current != missing_id && current != observation)
                throw std::invalid_argument("conflicting planar parent side identities across halo copies");
            current = observation;
        };
        for (const auto& parent : parents) {
            for (const auto& corner : parent.corners) {
                if (corner.vertex != missing_id &&
                    vertex_points.emplace(corner.vertex, corner.point).first->second != corner.point)
                    throw std::invalid_argument("conflicting coordinates for planar vertex ID");
            }
            for (unsigned i = 0; i < 3; ++i) {
                const auto [a, b] = parent.side(i);
                const EdgePoints points{a.point, b.point};
                const Word face = parent.faces[i];
                if (face != missing_id && face_points.emplace(face, points).first->second != points)
                    throw std::invalid_argument("conflicting coordinates for planar face ID");
                auto& topology = candidates[points][parent.id];
                if (parent.owned) {
                    if (topology.has_owner) throw std::invalid_argument("multiple owners of planar parent side");
                    topology.has_owner = true;
                }
                merge_id(topology.face, face);
                merge_id(topology.vertices[0], a.vertex);
                merge_id(topology.vertices[1], b.vertex);
                topology.local_nodes.emplace(parent.rank, EndpointIds{a.node, b.node});
            }
        }
        for (const auto& parent : parents) {
            if (parent.rank != static_cast<Word>(comm.rank())) continue;
            for (LocalIndex i = 0; i < 3; ++i) {
                const auto& sides = candidates.at(parent.points(i));
                const auto& topology = sides.at(parent.id);
                if (!topology.has_owner) throw std::invalid_argument("planar halo side has no matching owner chart");
                bool boundary = true;
                for (const auto& [other, evidence] : sides)
                    if (other != parent.id && couldShareSide(topology, evidence)) boundary = false;
                if (boundary) exterior.emplace(local_cells.at(parent.id), i);
            }
        }
    });
}
#endif
// Count incidences on the owned mesh. Exchanging only each partition's rim
// excludes interior seams and works with zero halo or omitted face tables.
std::optional<interfaces::detail::PlanarMaterialCutBuilder::ExteriorEdges>
physicalExterior(const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm,
                 std::optional<Builder::UnnumberedExterior>* fallback = nullptr)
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
    if (collectiveAnyTrue(!numbered, comm)) {
        if (fallback) resolveUnnumberedExterior(mesh, comm, fallback->emplace());
        return std::nullopt;
    }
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
    (void)fallback;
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

#endif

constexpr int fixed_words = 34; // source key, 3x3x3 coordinates, three edge ids, exact chart size
void append(std::vector<std::uint64_t>& words, const PlanarMaterialTriangle& t)
{
    interfaces::detail::forEachSourceWord(t, [&](std::uint64_t word) { words.push_back(word); });
}
std::span<const std::uint64_t> takeRecord(std::span<const std::uint64_t>& records)
{
    if (records.size() < fixed_words || records[fixed_words - 1] > records.size() - fixed_words)
        throw std::invalid_argument("truncated planar material trajectory");
    if (records[0] > static_cast<std::uint64_t>(std::numeric_limits<GlobalIndex>::max()) ||
        records[2] > static_cast<std::uint64_t>(std::numeric_limits<LocalIndex>::max()))
        throw std::invalid_argument("invalid planar material source identity");
    const auto size = fixed_words + static_cast<std::size_t>(records[fixed_words - 1]);
    const auto record = records.first(size);
    records = records.subspan(size);
    return record;
}
PlanarMaterialTriangle unpack(std::span<const std::uint64_t>& records)
{
    const auto record = takeRecord(records);
    const auto* words = record.data();
    PlanarMaterialTriangle t;
    t.source_parent_global_id = static_cast<GlobalIndex>(*words++);
    t.source_region = *words++;
    t.source_simplex = static_cast<LocalIndex>(*words++);
    for (auto* chart : {&t.source_coordinates, &t.departure, &t.arrival})
        for (auto& p : *chart)
            for (auto& x : p)
                x = std::bit_cast<Real>(*words++);
    std::copy_n(words, 3, t.interface_edges.begin());
    t.source_chart_words.assign(record.begin() + fixed_words, record.end());
    return t;
}

#if SVMP_FE_WITH_MESH
constexpr std::uint64_t checkpoint_magic = 0x5356504d43555431ull; // SVPMCUT1

std::uint64_t checkpointDomain(const interfaces::CutInterfaceDomainRequest& request)
{
    WordDigest digest(kBytesStandardAvalanche);
    const auto text = [&](const std::string& value) {
        digest.append(value.size());
        for (const unsigned char c : value) digest.append(c);
    };
    text(request.generated_domain_id);
    text(request.source.identifier());
    digest.append(static_cast<std::uint64_t>(request.source.kind));
    digest.append(static_cast<std::uint64_t>(request.interface_marker));
    digest.append(static_cast<std::uint64_t>(request.frame));
    digest.append(std::bit_cast<std::uint64_t>(request.isovalue == 0 ? Real{0} : request.isovalue));
    digest.append(std::bit_cast<std::uint64_t>(request.tolerance));
    digest.append(static_cast<std::uint64_t>(request.coefficient_classification_policy));
    digest.append(static_cast<std::uint64_t>(request.resolvedInterfaceQuadratureOrder()));
    digest.append(static_cast<std::uint64_t>(request.resolvedVolumeQuadratureOrder()));
    digest.append(static_cast<std::uint64_t>(request.resolvedClippedVolumeQuadratureOrder()));
    digest.append(request.quadrature_policy_key);
    digest.append(request.keep_degenerate_fragments);
    return digest.value();
}

std::uint64_t checkpointMesh(const assembly::MeshAccess& mesh, const CollectiveCommunicator& comm)
{
    std::vector<std::uint64_t> local;
    collectivePreparation(comm, "check material restart mesh", [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("material restart mesh and communicator disagree");
        std::vector<GlobalIndex> nodes;
        std::vector<Point> points;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            mesh.getCellNodes(cell, nodes);
            mesh.getCellCoordinates(cell, points);
            if (mesh.getCellType(cell) != ElementType::Triangle3 || mesh.getCellGeometryOrder(cell) != 1 ||
                nodes.size() != 3 || points.size() != 3)
                throw std::invalid_argument("material restart requires affine Triangle3 parent charts");
            WordDigest chart(kBytesStandardAvalanche);
            for (std::size_t i = 0; i < 3; ++i) {
                chart.append(static_cast<std::uint64_t>(mesh.vertexGlobalId(nodes[i])));
                for (const Real x : points[i])
                    chart.append(std::bit_cast<std::uint64_t>(x == 0 ? Real{0} : x));
            }
            local.push_back(static_cast<std::uint64_t>(mesh.getCellGlobalId(cell)));
            local.push_back(chart.value());
        });
    });
    const auto all = collectiveGatherWords(local, comm, "identify material restart mesh");
    WordDigest digest(kBytesStandardAvalanche);
    collectivePreparation(comm, "order material restart parents", [&] {
        std::map<std::uint64_t, std::uint64_t> parents;
        for (std::size_t i = 0; i < all.size(); i += 2)
            if (!parents.emplace(all[i], all[i + 1]).second)
                throw std::invalid_argument("multiple owners of a material restart parent");
        digest.append(parents.size());
        for (const auto& [parent, chart] : parents) {
            digest.append(parent);
            digest.append(chart);
        }
    });
    return digest.value();
}
#endif

#if FE_HAS_MPI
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

// Caller-routed producers registered only their local mesh views. Reconcile
// shared identities at one rank per key, including the charts of dry parents.
void validateCallerRoutedReceivingCharts(const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
    std::optional<WireBuffer> send, recv;
    collectivePreparation(comm, "prepare caller-routed receiving charts", [&] {
        send.emplace(comm.size());
        recv.emplace(comm.size());
        send->words = Builder::callerRoutedChartWords(cut, send->counts);
        send->allocate();
    });
    MPI_Alltoall(send->counts.data(), 1, MPI_INT, recv->counts.data(), 1, MPI_INT, comm.native());
    collectivePreparation(comm, "allocate caller-routed receiving charts", [&] { recv->allocate(); });
    MPI_Alltoallv(send->words.data(), send->counts.data(), send->offsets.data(), MPI_UINT64_T,
                  recv->words.data(), recv->counts.data(), recv->offsets.data(), MPI_UINT64_T, comm.native());
    collectivePreparation(comm, "reconcile caller-routed receiving charts", [&] {
        Builder::validateCallerRoutedChartWords(recv->words);
    });
#else
    (void)cut;
    (void)comm;
    throw std::invalid_argument("distributed caller-routed receiving charts require MPI");
#endif
}

// The boundary certificate is optional. If any owner cannot represent its
// share of the exchange, all ranks use the existing exhaustive construction.
template <class F>
bool coverageAvailable(const CollectiveCommunicator& comm, F&& prepare)
{
    bool available = true;
    collectivePreparation(comm, "prepare original material coverage", [&] {
        try {
            prepare();
        } catch (const std::bad_alloc&) {
            available = false;
        } catch (const std::length_error&) {
            available = false;
        }
    });
    return !collectiveAnyTrue(!available, comm);
}

bool allSourcesFullyCovered(const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    bool covered = false;
    if (!comm.isParallel()) {
        std::array<int, 1> counts{};
        return coverageAvailable(comm, [&] {
            covered = Builder::ownedSourcesFullyCovered(cut, Builder::sourceCoverageWords(cut, counts));
        }) && covered;
    }
#if FE_HAS_MPI
    std::optional<WireBuffer> send, recv;
    if (!coverageAvailable(comm, [&] {
            send.emplace(comm.size());
            recv.emplace(comm.size());
            send->words = Builder::sourceCoverageWords(cut, send->counts);
            send->allocate();
        })) return false;
    MPI_Alltoall(send->counts.data(), 1, MPI_INT, recv->counts.data(), 1, MPI_INT, comm.native());
    if (!coverageAvailable(comm, [&] { recv->allocate(); })) return false;
    MPI_Alltoallv(send->words.data(), send->counts.data(), send->offsets.data(), MPI_UINT64_T,
                  recv->words.data(), recv->counts.data(), recv->offsets.data(), MPI_UINT64_T, comm.native());
    if (!coverageAvailable(comm, [&] { covered = Builder::ownedSourcesFullyCovered(cut, recv->words); })) return false;
    return !collectiveAnyTrue(!covered, comm);
#else
    throw std::invalid_argument("distributed material coverage requires MPI");
#endif
}
} // namespace

detail::PlanarMaterialProducerEpoch detail::planarMaterialProducerEpoch(
    const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    if (!Builder::matchesProducerPartition(cut, comm.rank(), comm.size()))
        throw std::invalid_argument("material producer and receiving communicator disagree");
    if (!comm.isParallel()) return {};
    const auto mesh = Builder::distributedMeshDigest(cut);
    return {mesh, sourceEpochWords(cut, mesh)};
}

void detail::requirePlanarMaterialProducerAgreement(const interfaces::PlanarMaterialCut& cut,
    const PlanarMaterialProducerEpoch& epoch, const CollectiveCommunicator& comm)
{
    if (!comm.isParallel()) return;
    if (!collectiveCanonicalWordsAgree(epoch.words, comm, "material source producer"))
        throw std::invalid_argument("material sources require the same accepted producer and epoch");
    if (!epoch.distributed_mesh) {
        validateCallerRoutedReceivingCharts(cut, comm);
        validateCallerRoutedSources(cut, comm);
    }
}

std::vector<PlanarMaterialTriangle> conformingPlanarMaterialSources(const interfaces::PlanarMaterialCut& cut,
    const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    std::shared_ptr<interfaces::detail::PlanarMaterialSourcePartition> partition;
    std::vector<std::uint64_t> local;
    detail::PlanarMaterialProducerEpoch epoch;
    bool has_seams = false;
    collectivePreparation(comm, "prepare conforming material sources", [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("planar material mesh and communicator disagree");
        if (!cut.matchesTrajectoryDomain(cut.domain))
            throw std::invalid_argument("conforming sources require the registered material domain");
        epoch = detail::planarMaterialProducerEpoch(cut, comm);
        // Caller-routed parallel cuts can replicate source declarations. Only
        // the distributed producer records an authoritative publishing rank.
        has_seams = (!comm.isParallel() || epoch.distributed_mesh) && Builder::hasSourceInteriorSeams(cut);
        if (!has_seams) partition = Builder::prepareConformingSources(cut, mesh, local);
    });
    detail::requirePlanarMaterialProducerAgreement(cut, epoch, comm);
    if (collectiveSumSize(has_seams, comm) != 0) {
        const bool covered = allSourcesFullyCovered(cut, comm);
        collectivePreparation(comm, "prepare sources from registered boundaries", [&] {
            if (has_seams) partition = Builder::prepareConformingSources(cut, mesh, local, covered);
        });
    }
    // A parent with no representable form asks for its facets to be kept exact on both sides. Those requests
    // travel with the knots, so every rank decides from the same words whether another round follows.
    auto knots = collectiveGatherWords(local, comm, "exchange material source edge knots");
    std::vector<PlanarMaterialTriangle> result;
    for (bool another = true; another;) {
        collectivePreparation(comm, "split conforming material sources", [&] {
            local.clear();
            another = Builder::representWithExactFacets(*partition, knots, local);
            if (!another) result = Builder::conformingSources(*partition, knots);
        });
        if (another) knots = collectiveGatherWords(local, comm, "exchange material source edge knots");
    }
    return result;
}

namespace {
// At an adjoining endpoint, test the material sector on each incident wet
// side. Internal triangle spokes cancel even on opposite owners and when
// one side of a shared edge has an extra vertex. A surviving boundary ray
// inside the wet half-plane separates two arms that only touch at the vertex.
template<class Donor>
void separateMaterialJunctions(std::vector<interfaces::detail::SweptContactFinding>& findings,
                               std::span<const PlanarMaterialTriangle> owned, const Donor& donor,
                               const CollectiveCommunicator& comm)
{
    using XY=interfaces::detail::ExactPlanarPoint;
    using R=interfaces::detail::PlanarRational;
    using Group=std::pair<std::array<std::uint64_t,2>,Real>;
    struct End {std::size_t finding; unsigned side,vertex;};
    struct Joint {XY point; std::vector<End> ends; std::map<XY,std::int64_t> rays;};
    std::vector<Joint> joints;
    std::vector<std::uint64_t> local;
    collectivePreparation(comm,"inspect the accepted material sectors at adjoining swept spans",[&] {
        std::map<std::pair<Group,XY>,std::vector<End>> requests;
        R origin;
        for (std::size_t i=0; i<findings.size(); ++i) {
            const auto& f=findings[i];
            if (!f.event.positive_span || !f.material) continue;
            const auto& w=*f.material;
            origin=w.step_origin;
            for (unsigned side=0; side<2; ++side) for (unsigned end=0; end<2; ++end)
                requests[{{w.donors[side],w.elevation},w.departure[side][end]}].push_back({i,side,end});
        }
        using Coordinate=std::pair<R,std::size_t>;
        std::map<Group,std::array<std::vector<Coordinate>,2>> by_axis;
        for (auto& [vertex,ends] : requests) {
            if (ends.size()<2) continue;
            const auto& [group,point]=vertex;
            auto& axes=by_axis[group];
            for (unsigned d=0; d<2; ++d) axes[d].emplace_back(point[d],joints.size());
            joints.push_back({point,std::move(ends),{}});
        }
        if (joints.empty()) return;
        for (auto& [group,axes] : by_axis)
            for (auto& axis : axes) std::sort(axis.begin(),axis.end());
        for (std::size_t i=0; i<owned.size(); ++i) {
            const auto group=by_axis.find({donor(i),owned[i].departure[0][2]});
            if (group==by_axis.end()) continue;
            auto t=interfaces::detail::materialTriangleAtStepOrigin(owned[i],origin);
            if ((t[1][0]-t[0][0])*(t[2][1]-t[0][1]) < (t[1][1]-t[0][1])*(t[2][0]-t[0][0]))
                std::swap(t[1],t[2]);
            for (unsigned k=0; k<3; ++k) {
                const auto& a=t[k]; const auto& b=t[(k+1)%3];
                const auto range=[&](unsigned d) {
                    const auto& axis=group->second[d];
                    const auto lo=std::lower_bound(axis.begin(),axis.end(),Coordinate{std::min(a[d],b[d]),0});
                    const auto hi=std::upper_bound(lo,axis.end(),Coordinate{std::max(a[d],b[d]),joints.size()});
                    return std::ranges::subrange(lo,hi);
                };
                const auto x=range(0), y=range(1);
                const auto candidates=x.size()<=y.size() ? x : y;
                for (const auto& [coordinate,index] : candidates) {
                    auto& joint=joints[index]; const auto& p=joint.point;
                    if (p[0]<std::min(a[0],b[0]) || p[0]>std::max(a[0],b[0]) ||
                        p[1]<std::min(a[1],b[1]) || p[1]>std::max(a[1],b[1]) ||
                        (p[0]-a[0])*(b[1]-a[1])!=(p[1]-a[1])*(b[0]-a[0])) continue;
                    const auto add=[&](const XY& endpoint,int sign) {
                        if (endpoint==p) return;
                        XY ray{endpoint[0]-p[0],endpoint[1]-p[1]};
                        const R norm=abs(ray[0]!=0 ? ray[0] : ray[1]);
                        ray[0]/=norm; ray[1]/=norm;
                        joint.rays[ray]+=sign;
                    };
                    add(b,1);
                    add(a,-1);
                }
            }
        }
        for (std::size_t i=0; i<joints.size(); ++i) {
            for (const auto& [ray,count] : joints[i].rays) {
                if (!count) continue;
                local.insert(local.end(),{i,std::bit_cast<std::uint64_t>(count)});
                for (const auto& x : ray) interfaces::detail::appendPlanarRational(local,x);
            }
            joints[i].rays.clear();
        }
    });
    if (joints.empty()) return;
    const auto all=collectiveGatherWords(local,comm,"reconcile incident material sectors across owners");
    collectivePreparation(comm,"identify independent wet branches at material vertices",[&] {
        std::span<const std::uint64_t> words=all;
        while (!words.empty()) {
            if (words.size()<2) throw std::invalid_argument("truncated material sector");
            auto& joint=joints.at(words[0]);
            const auto count=std::bit_cast<std::int64_t>(words[1]);
            words=words.subspan(2);
            XY ray;
            for (auto& x : ray) x=interfaces::detail::readPlanarRational(words);
            joint.rays[ray]+=count;
        }
        for (const auto& joint : joints) for (const auto& end : joint.ends) {
            auto& w=*findings[end.finding].material;
            const auto& xy=w.departure[end.side];
            const auto [a,b]=std::minmax(xy[0],xy[1]);
            for (const auto& [ray,count] : joint.rays) {
                if (!count) continue;
                const R side=(b[0]-a[0])*ray[1]-(b[1]-a[1])*ray[0];
                if (side!=0 && (side>0)==w.wet_left[end.side]) {
                    w.junction[end.vertex]=true;
                    break;
                }
            }
        }
    });
}
}

std::optional<interfaces::PlanarMaterialContact> firstDistributedPlanarMaterialContact(
    std::span<const PlanarMaterialTriangle> owned, Real start, Real leg_begin, Real leg_end,
    const CollectiveCommunicator& comm, const std::function<GlobalIndex(GlobalIndex,std::uint64_t)>& component)
{
    return firstDistributedPlanarMaterialContact(owned,start,leg_begin,leg_end,comm,component,{});
}

std::optional<interfaces::PlanarMaterialContact> firstDistributedPlanarMaterialContact(
    std::span<const PlanarMaterialTriangle> owned, Real start, Real leg_begin, Real leg_end,
    const CollectiveCommunicator& comm, const std::function<GlobalIndex(GlobalIndex, std::uint64_t)>& component,
    std::span<const interfaces::PlanarMaterialSourceId> origins)
{
    using Edge = interfaces::detail::PlanarMaterialSweptEdge;
    using Finding = interfaces::detail::SweptContactFinding;
    std::vector<Edge> edges;
    const auto donor_for=[&](std::size_t i) {
        const auto id=origins.empty() ? interfaces::detail::sourceId(owned[i]) : origins[i];
        return component ? std::array<std::uint64_t,2>{std::uint64_t(component(id.parent,id.region)),0}
                         : std::array<std::uint64_t,2>{std::uint64_t(id.parent),id.region};
    };
    collectivePreparation(comm, "prepare material boundary sweep", [&] {
        if (!std::isfinite(start) || !std::isfinite(leg_begin) || !std::isfinite(leg_end) ||
            leg_begin < 0 || leg_end <= leg_begin || !std::isfinite(start+leg_end))
            throw std::invalid_argument("invalid material sweep interval");
        if (!origins.empty() && origins.size() != owned.size())
            throw std::invalid_argument("material sweep origin count differs from the number of source charts");
        for (std::size_t i = 0; i < owned.size(); ++i) {
            const auto first = edges.size();
            interfaces::detail::appendPlanarMaterialSweptEdges(owned[i],leg_end-leg_begin,edges);
            if (first == edges.size()) continue;
            const auto donor=donor_for(i);
            for (std::size_t j = first; j < edges.size(); ++j) edges[j].component = donor;
        }
    });
    if (comm.isParallel()) {
        const std::array<std::uint64_t, 4> clock{std::bit_cast<std::uint64_t>(start),
            std::bit_cast<std::uint64_t>(leg_begin), std::bit_cast<std::uint64_t>(leg_end), bool(component)};
        if (!collectiveCanonicalWordsAgree(clock, comm,"swept material interval"))
            throw std::invalid_argument("owners selected different material sweep clocks or component labels");
    }
    const auto owned_count = edges.size();
#if FE_HAS_MPI
    if (comm.isParallel()) {
        using Word = std::uint64_t;
        auto local = emptyBox();
        std::vector<Box> peers;
        std::optional<WireBuffer> send, recv;
        collectivePreparation(comm, "bound owner material sweeps", [&] {
            peers.resize(comm.size());
            send.emplace(comm.size());
            recv.emplace(comm.size());
            for (const auto& e : edges)
                for (unsigned d = 0; d < 2; ++d) {
                    local[d] = std::min(local[d], e.bounds[d]);
                    local[d+2] = std::max(local[d+2], e.bounds[d+2]);
                }
        });
        MPI_Allgather(local.data(), 4, MPI_DOUBLE, peers.data(), 4, MPI_DOUBLE, comm.native());
        // Each cross-owner pair is tested once, on the higher owner. Exchange
        // only exposed edges whose Bézier hull reaches that owner's sweep.
        collectivePreparation(comm, "route exposed material sweeps", [&] {
            for (int r = comm.rank()+1; r < comm.size(); ++r) {
                if (!intersects(local, peers[r])) continue;
                const auto offset = send->words.size();
                for (const auto& e : edges) {
                    if (!intersects(e.bounds, peers[r])) continue;
                    auto& words = send->words;
                    words.insert(words.end(), {Word(e.source.parent), e.source.region, Word(e.source.simplex),
                        e.component[0], e.component[1], std::bit_cast<Word>(e.elevation), e.edge_id});
                    for (Real x : e.bounds) words.push_back(std::bit_cast<Word>(x));
                    for (const auto& v : e.vertices)
                        for (const auto& coefficient : v)
                            for (const auto& x : coefficient) interfaces::detail::appendPlanarRational(words, x);
                }
                if (send->words.size()-offset > std::numeric_limits<int>::max())
                    throw std::length_error("material sweep exchange exceeds MPI count range");
                send->counts[r] = static_cast<int>(send->words.size()-offset);
            }
            send->allocate();
        });
        MPI_Alltoall(send->counts.data(), 1, MPI_INT, recv->counts.data(), 1, MPI_INT, comm.native());
        collectivePreparation(comm,"allocate incoming material sweeps", [&]{ recv->allocate(); });
        MPI_Alltoallv(send->words.data(), send->counts.data(), send->offsets.data(), MPI_UINT64_T,
            recv->words.data(), recv->counts.data(), recv->offsets.data(), MPI_UINT64_T, comm.native());
        collectivePreparation(comm,"decode incoming material sweeps", [&] {
            std::span<const Word> words = recv->words;
            while (!words.empty()) {
                if (words.size()<11) throw std::invalid_argument("truncated material sweep");
                auto& e = edges.emplace_back();
                e.source = {GlobalIndex(words[0]), words[1], LocalIndex(words[2])};
                e.component = {words[3], words[4]};
                e.elevation = std::bit_cast<Real>(words[5]);
                e.edge_id = words[6];
                for (unsigned i = 0; i < 4; ++i) e.bounds[i] = std::bit_cast<Real>(words[7+i]);
                words = words.subspan(11);
                for (auto& v : e.vertices)
                    for (auto& coefficient : v)
                        for (auto& x : coefficient) x = interfaces::detail::readPlanarRational(words);
            }
        });
    }
#endif
    std::vector<Finding> earliest;
    const auto consider = [&](Finding f) {
        const int cmp = earliest.empty() ? -1 : interfaces::detail::compareSweptContactTime(f, earliest.front());
        if (cmp < 0) earliest.clear();
        if (cmp <= 0) earliest.push_back(std::move(f));
    };
    std::vector<std::uint64_t> report;
    collectivePreparation(comm,"intersect swept material boundaries", [&] {
        std::vector<std::size_t> order(edges.size());
        std::iota(order.begin(), order.end(), 0);
        // Sweep the axis with the smaller typical fractional edge width.
        std::array<Real, 2> width{}, extent{};
        for (unsigned d = 0; d < 2; ++d) {
            Real lo = std::numeric_limits<Real>::infinity(), hi = -lo;
            ExactAccumulator total_width;
            for (const auto& e : edges) {
                lo = std::min(lo, e.bounds[d]); hi = std::max(hi, e.bounds[2+d]);
                total_width.add(e.bounds[2+d]);
                total_width.add(-e.bounds[d]);
            }
            width[d] = total_width.value();
            extent[d] = hi-lo;
        }
        const unsigned d = width[1]*extent[0] < width[0]*extent[1] ? 1 : 0;
        std::sort(order.begin(), order.end(), [&](auto a, auto b) {return edges[a].bounds[d]<edges[b].bounds[d]; });
        for (auto i = order.begin(); i != order.end(); ++i) {
            const auto& a = edges[*i];
            for (auto j = std::next(i); j != order.end() && edges[*j].bounds[d] <= a.bounds[d+2]; ++j) {
                if (*i >= owned_count && *j >= owned_count) continue;
                if (const auto e = interfaces::detail::firstPlanarMaterialEdgeContact(
                        a, edges[*j], start, leg_begin, leg_end)) consider(*e);
            }
        }
        if (comm.isParallel())
            for (const auto& f : earliest) interfaces::detail::appendSweptContact(report, f);
    });
    if (comm.isParallel()) {
        const auto reports = collectiveGatherWords(report, comm,"first material contact");
        collectivePreparation(comm,"reconcile simultaneous material contacts", [&] {
            earliest.clear();
            std::span<const std::uint64_t> words = reports;
            while (!words.empty()) consider(interfaces::detail::readSweptContact(words));
        });
    }
    if (std::count_if(earliest.begin(),earliest.end(),[](const auto& f){ return f.event.positive_span && f.material; })>1)
        separateMaterialJunctions(earliest,owned,donor_for,comm);
    std::optional<interfaces::PlanarMaterialContact> result;
    collectivePreparation(comm,"resolve material contact incidences", [&] {
        if (!earliest.empty()) result = interfaces::detail::resolveSimultaneousContacts(earliest,bool(component));
    });
    return result;
}

bool planarMaterialContactSharesSupport(const interfaces::PlanarMaterialContact& contact,
    const interfaces::PlanarMaterialCut& cut, const dofs::PlanarMaterialP1Layout& layout,
    const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm, interfaces::PlanarMaterialContact* failure,
    interfaces::PlanarMaterialContact* retained)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    if (failure) *failure=contact;
    if (retained) *retained={};
    bool valid=false;
    collectivePreparation(comm,"validate material contact producer",[&] {
        valid=contact.positive_span && contact.evidence && !contact.evidence->spans.empty() && layout.matchesCut(cut);
        try { cut.validateRegisteredOverlaps(); }
        catch (const std::invalid_argument&) { valid=false; }
    });
    if (collectiveAnyTrue(!valid,comm)) return false;
    if (comm.isParallel()) {
        std::vector<std::uint64_t> requested;
        collectivePreparation(comm,"identify all requested contact traces",[&] {
            requested.push_back(contact.evidence->stable_donors);
            for (const auto& w : contact.evidence->spans) {
                for (const auto& donor : w.donors) requested.insert(requested.end(),donor.begin(),donor.end());
                for (const auto& id : w.sources)
                    requested.insert(requested.end(),{std::uint64_t(id.parent),id.region,std::uint64_t(id.simplex)});
                requested.insert(requested.end(),{w.edges[0],w.edges[1],std::bit_cast<std::uint64_t>(w.elevation)});
                const auto append_points = [&](const auto& points) {
                    for (const auto& point : points)
                        for (const auto& x : point) interfaces::detail::appendPlanarRational(requested,x);
                };
                requested.insert(requested.end(),{w.junction[0],w.junction[1],w.wet_left[0],w.wet_left[1]});
                interfaces::detail::appendPlanarRational(requested,w.step_origin);
                append_points(w.location);
                for (const auto& side : w.departure) append_points(side);
            }
        });
        if (!collectiveCanonicalWordsAgree(requested,comm,"material contact witnesses")) return false;
    }
    std::vector<std::uint64_t> local;
    collectivePreparation(comm, "clip each material contact to its registered receiving charts", [&] {
        local=Builder::ownedContactTraces(cut,*contact.evidence,mesh,
            [&](auto parent,auto region){ return layout.volumeRows(parent,region); });
    });
    const auto traces=collectiveGatherWords(local,comm,"verify both wet sides of each material contact");
    bool result=false;
    collectivePreparation(comm,"intersect wet contact traces on common receiving supports",[&] {
        using R=interfaces::detail::PlanarRational;
        using Intervals=std::vector<std::pair<R,R>>;
        using Key=std::array<std::uint64_t,5>; // witness, wet orientation for side 0, support triple
        std::map<Key,std::array<Intervals,2>> groups;
        auto wet = retained ? std::make_shared<interfaces::detail::PlanarMaterialContactEvidence>() : nullptr;
        if (wet) wet->stable_donors=contact.evidence->stable_donors;
        std::vector<bool> joined(contact.evidence->spans.size());
        std::span<const std::uint64_t> words=traces;
        while (!words.empty()) {
            if (words.size()<6 || words[0]>=joined.size() || words[1]>1 || words[2]>1)
                throw std::invalid_argument("invalid received contact trace");
            const auto side=words[1];
            const Key key{words[0],words[2]^side,words[3],words[4],words[5]};
            words=words.subspan(6);
            const R lo=interfaces::detail::readPlanarRational(words), hi=interfaces::detail::readPlanarRational(words);
            groups[key][side].emplace_back(lo,hi);
        }
        for (auto& [key,sides] : groups) {
            for (auto& intervals : sides) std::sort(intervals.begin(),intervals.end());
            auto a=sides[0].begin(), b=sides[1].begin();
            while (a!=sides[0].end() && b!=sides[1].end()) {
                const R lo=std::max(a->first,b->first), hi=std::min(a->second,b->second);
                if (lo<hi) {
                    joined[key[0]]=true;
                    if (!wet) break;
                    wet->appendWetInterval(contact.evidence->spans[key[0]],lo,hi);
                }
                if (a->second<b->second) ++a;
                else ++b;
            }
        }
        const auto missing=contact.evidence->firstUnsupportedSpan(joined);
        result=!missing;
        const auto describe_span = [](auto& output,const auto& span) {
            output.sources=span.sources;
            for (unsigned d=0; d<2; ++d) {
                const auto& a=span.location[0][d];
                const auto& b=span.location[1][d];
                constexpr auto inf=std::numeric_limits<Real>::infinity();
                output.bounds[d]=std::nextafter(Real(std::min(a,b)),-inf);
                output.bounds[d+2]=std::nextafter(Real(std::max(a,b)),inf);
            }
        };
        if (result && retained) {
            *retained=contact;
            describe_span(*retained,wet->spans.front());
            retained->evidence=std::move(wet);
        }
        if (!result && failure) describe_span(*failure,contact.evidence->spans[*missing]);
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
    std::array<std::uint64_t, 2> owned_digests{}; // source trajectories and receiving parent charts
    collectivePreparation(comm, "planar material source ownership", [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("planar material mesh and communicator disagree");
        std::set<GlobalIndex> owned_parents;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            owned_parents.insert(mesh.getCellGlobalId(cell));
            if (comm.isParallel()) owned_digests[1] += Builder::receivingParentDigest(mesh, cell);
        });
        for (const auto& t : owned) {
            if (!owned_parents.contains(t.source_parent_global_id))
                throw std::invalid_argument("planar material must be sent by its accepted parent owner");
        }
        owned_digests[0] = Builder::sourceDigest(owned, &signatures);
    });
    if (!comm.isParallel())
        return Builder::build(std::move(request), mesh, owned, owned_digests[0], std::move(signatures), owned, std::nullopt);
#if FE_HAS_MPI
    // Reduce original owned sources once, before routing can replicate them or
    // drop an image that misses a receiver. Dry receivers take the same identity.
    std::array<std::uint64_t, 2> digests{};
    MPI_Allreduce(owned_digests.data(), digests.data(), 2, MPI_UINT64_T, MPI_SUM, comm.native());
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
    std::optional<Builder::UnnumberedExterior> fallback;
    const auto exterior = physicalExterior(mesh, comm, &fallback);
    std::exception_ptr image_conflict;
    collectivePreparation(comm, "intersect received planar material", [&] {
        std::vector<PlanarMaterialTriangle> visible;
        std::vector<int> publishers;
        for (std::size_t r = 0; r < recv->counts.size(); ++r) {
            auto records = std::span<const std::uint64_t>{recv->words}.subspan(
                static_cast<std::size_t>(recv->offsets[r]), static_cast<std::size_t>(recv->counts[r]));
            while (!records.empty()) {
                visible.push_back(unpack(records));
                publishers.push_back(static_cast<int>(r));
            }
        }
        try {
            result.emplace(Builder::build(std::move(request), mesh, visible, digests[0], std::move(signatures), owned,
                                          digests[1], exterior ? &*exterior : nullptr, fallback ? &*fallback : nullptr,
                                          publishers));
        } catch (const interfaces::PlanarMaterialImageConflict&) {
            image_conflict = std::current_exception();
        }
    });
    if (collectiveAnyTrue(image_conflict != nullptr, comm)) {
        if (image_conflict) std::rethrow_exception(image_conflict);
        throw interfaces::PlanarMaterialImageConflict("material image partition failed on a receiving rank");
    }
    return std::move(*result);
#else
    throw std::invalid_argument("parallel planar material transport requires MPI");
#endif
}

#if SVMP_FE_WITH_MESH
std::vector<std::uint64_t> packPlanarMaterialCheckpoint(const interfaces::PlanarMaterialCut& cut,
    const assembly::MeshAccess& mesh, const CollectiveCommunicator& comm)
{
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    const auto background = checkpointMesh(mesh, comm);
    std::optional<Builder::ExteriorEdges> exterior;
#if FE_HAS_MPI
    if (comm.isParallel()) exterior = physicalExterior(mesh, comm);
#endif
    std::span<const std::uint64_t> owned;
    collectivePreparation(comm, "capture material checkpoint", [&] {
        const auto& req = cut.domain.request();
        if (req.mesh_geometry_revision != mesh.geometryRevision() || req.mesh_topology_revision != mesh.topologyRevision() ||
            req.ownership_revision != mesh.ownershipRevision())
            throw std::invalid_argument("a material checkpoint requires its current receiving mesh");
        owned = Builder::ownedTrajectoryWords(cut, mesh, exterior ? &*exterior : nullptr);
    });
    const auto gathered = collectiveGatherWords(owned, comm, "gather material checkpoint trajectories");
    std::vector<std::uint64_t> result;
    collectivePreparation(comm, "order material checkpoint trajectories", [&] {
        auto records = std::span<const std::uint64_t>(gathered);
        std::map<interfaces::detail::PlanarMaterialSourceId, std::span<const std::uint64_t>> ordered;
        while (!records.empty()) {
            const auto record = takeRecord(records);
            const interfaces::detail::PlanarMaterialSourceId id{static_cast<GlobalIndex>(record[0]),
                record[1], static_cast<LocalIndex>(record[2])};
            if (!ordered.emplace(id, record).second)
                throw std::invalid_argument("duplicate material checkpoint trajectory");
        }
        const auto& req = cut.domain.request();
        // A native field's numbering epoch belongs to its current DOF handler.
        // Its carried geometry and physical source revision survive a renumbering.
        const auto layout = req.source.kind == interfaces::CutInterfaceSourceKind::Field ? 0 : req.source.layout_revision;
        result = {checkpoint_magic, background, checkpointDomain(req), layout,
                  req.source.value_revision, cut.trajectorySourceDigest(), ordered.size()};
        for (const auto& [id, record] : ordered)
            result.insert(result.end(), record.begin(), record.end());
        result.push_back(planarMaterialWordDigest(result));
    });
    if (!collectiveCanonicalWordsAgree(result, comm, "capture material checkpoint"))
        throw std::invalid_argument("different material checkpoint domains on the active ranks");
    return result;
}

interfaces::PlanarMaterialCut restorePlanarMaterialCheckpoint(interfaces::CutInterfaceDomainRequest request,
    const assembly::MeshAccess& mesh, std::span<const std::uint64_t> words, const CollectiveCommunicator& comm)
{
    if (!collectiveCanonicalWordsAgree(words, comm, "read material checkpoint"))
        throw std::invalid_argument("different material checkpoint data on the active ranks");
    const auto background = checkpointMesh(mesh, comm);
    std::vector<PlanarMaterialTriangle> local;
    collectivePreparation(comm, "restore material checkpoint", [&] {
        if (words.size() < 8 || words[0] != checkpoint_magic || words[1] != background ||
            words[2] != checkpointDomain(request) || words.back() != planarMaterialWordDigest(words.first(words.size() - 1)))
            throw std::invalid_argument("material checkpoint is corrupt or belongs to a different mesh or domain");
        if (request.source.kind != interfaces::CutInterfaceSourceKind::Field)
            request.source.layout_revision = words[3];
        request.source.value_revision = words[4];
        request.mesh_geometry_revision = request.mesh_topology_revision = request.ownership_revision = 0;
        std::set<GlobalIndex> parents;
        mesh.forEachOwnedCell([&](GlobalIndex cell) { parents.insert(mesh.getCellGlobalId(cell)); });
        auto records = words.subspan(7, words.size() - 8);
        std::size_t count = 0;
        while (!records.empty()) {
            auto t = unpack(records);
            if (parents.contains(t.source_parent_global_id)) local.push_back(std::move(t));
            ++count;
        }
        if (count != words[6]) throw std::invalid_argument("material checkpoint trajectory count differs");
    });
    auto result = buildDistributedPlanarMaterialCut(std::move(request), mesh, local, comm);
    if (result.trajectorySourceDigest() != words[5] || collectiveSumSize(local.size(), comm) != words[6])
        throw std::invalid_argument("material checkpoint lost a source during repartition");
    return result;
}
#endif
} // namespace svmp::FE::systems
