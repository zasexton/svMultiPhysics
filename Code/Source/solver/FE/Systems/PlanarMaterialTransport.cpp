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
std::uint64_t planarMaterialWordDigest(std::span<const std::uint64_t> words)
{
    interfaces::detail::PlanarMaterialWordDigest digest;
    for (const auto word : words) digest.append(word);
    return digest.value();
}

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
    Word rank, id, ordinal_faces, owned;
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
using ParentWords = std::array<Word, 4 + 3 * 5 + 3>;
static_assert(sizeof(PartialParent) == sizeof(ParentWords));

// MeshBase can initialize face IDs to local ordinals. If such a table
// reuses an ID seen on another physical edge it cannot identify faces.
std::set<Word> ranksWithLocalFaceIds(std::span<const PartialParent> parents)
{
    std::map<Word, EdgePoints> face_points;
    std::set<Word> reused, local_tables;
    for (const auto& parent : parents) {
        for (unsigned i = 0; i < 3; ++i) {
            const Word face = parent.faces[i];
            if (face == missing_id) continue;
            const auto points = parent.points(i);
            if (face_points.emplace(face, points).first->second != points) reused.insert(face);
        }
    }
    for (const auto& parent : parents) {
        if (parent.ordinal_faces && std::ranges::any_of(parent.faces, [&](Word face) { return reused.contains(face); }))
            local_tables.insert(parent.rank);
    }
    return local_tables;
}

void resolveUnnumberedExterior(const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm,
                               Builder::UnnumberedExterior& exterior)
{
    const auto* native = dynamic_cast<const assembly::MeshAccess*>(&mesh);
    using Facet = Builder::UnnumberedExterior::value_type;
    std::map<Word, GlobalIndex> local_cells;
    std::vector<Word> published;
    collectivePreparation(comm, "identify unnumbered planar mesh coverage", [&] {
        std::map<Facet, Word> faces;
        bool ordinal_faces = native != nullptr;
        const auto record_face = [&](GlobalIndex face, GlobalIndex cell) {
            const auto id = mesh.getBoundaryFaceGlobalId(face);
            ordinal_faces &= id == face;
            faces.emplace(Facet{cell, mesh.getLocalFaceIndex(face, cell)}, static_cast<Word>(id));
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
            record.ordinal_faces = ordinal_faces;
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
        const auto local_tables = ranksWithLocalFaceIds(parents);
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
                const Word face = local_tables.contains(parent.rank) ? missing_id : parent.faces[i];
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
using WordDigest = interfaces::detail::PlanarMaterialWordDigest;
constexpr std::uint64_t checkpoint_magic = 0x5356504d43555431ull; // SVPMCUT1

std::uint64_t checkpointDomain(const interfaces::CutInterfaceDomainRequest& request)
{
    WordDigest digest;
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
            WordDigest chart;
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
    WordDigest digest;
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
        return Builder::build(std::move(request), mesh, owned, owned_digest, std::move(signatures), owned);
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
    std::optional<Builder::UnnumberedExterior> fallback;
    const auto exterior = physicalExterior(mesh, comm, &fallback);
    collectivePreparation(comm, "intersect received planar material", [&] {
        std::vector<PlanarMaterialTriangle> visible;
        for (std::size_t r = 0; r < recv->counts.size(); ++r) {
            auto records = std::span<const std::uint64_t>{recv->words}.subspan(
                static_cast<std::size_t>(recv->offsets[r]), static_cast<std::size_t>(recv->counts[r]));
            while (!records.empty())
                visible.push_back(unpack(records));
        }
        result.emplace(Builder::build(std::move(request), mesh, visible, source_digest, std::move(signatures), owned,
                                      exterior ? &*exterior : nullptr, fallback ? &*fallback : nullptr));
    });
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
