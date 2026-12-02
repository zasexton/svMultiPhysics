/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Dofs/PlanarMaterialP1Layout.h"

#include "Assembly/Assembler.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#endif

#include <boost/pending/disjoint_sets.hpp>

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace svmp::FE::dofs
{
namespace
{
using RegionId = std::pair<GlobalIndex, std::uint64_t>;
using FacetInterval = interfaces::PlanarMaterialFacetInterval;
using Vertices = std::array<GlobalIndex, 3>;
using Words = std::vector<std::uint64_t>;

// The marker key encodes the raw source kind and active identifier, the
// logical domain, and the canonical isovalue. Partition revisions are
// checked against the local mesh in visibleRegions().
Words cutIdentity(const interfaces::CutInterfaceDomainRequest& request)
{
    const interfaces::GeneratedInterfaceMarkerKey key{request.source, request.generated_domain_id,
                                                      request.isovalue, request.interface_marker};
    const auto logical_domain = key.stableKey();
    Words words{static_cast<std::uint64_t>(request.interface_marker), request.source.layout_revision,
                request.source.value_revision, request.quadrature_policy_key};
    words.reserve(words.size() + logical_domain.size());
    for (const char byte : logical_domain)
        words.push_back(static_cast<unsigned char>(byte));
    return words;
}

struct Region {
    LocalIndex ordinal;
    int owner;
    Vertices vertices;
    std::vector<std::uint64_t> surfaces;
    std::array<std::vector<FacetInterval>, 3> facets;
};
using Regions = std::map<RegionId, Region>;

Vertices globalVertices(const assembly::IMeshAccess& mesh, MeshIndex cell)
{
    std::vector<GlobalIndex> vertices;
    mesh.getCellNodes(cell, vertices);
    if (vertices.size() != 3 || mesh.getCellType(cell) != ElementType::Triangle3)
        throw std::invalid_argument("planar P1 supports require a Triangle3 background");
#if SVMP_FE_WITH_MESH
    if (const auto* native = dynamic_cast<const assembly::MeshAccess*>(&mesh)) {
        for (auto& vertex : vertices)
            vertex = native->vertexGlobalId(vertex);
    } else
#endif
        if (mesh.parallelSize() > 1)
        throw std::invalid_argument("distributed planar P1 supports require native global vertex IDs");
    if (*std::min_element(vertices.begin(), vertices.end()) < 0 || vertices[0] == vertices[1] ||
        vertices[1] == vertices[2] || vertices[2] == vertices[0])
        throw std::invalid_argument("invalid planar P1 background vertex identity");
    return {vertices[0], vertices[1], vertices[2]};
}

Regions visibleRegions(const interfaces::PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
                       const systems::CollectiveCommunicator& comm)
{
    const auto& request = cut.domain.request();
    if (comm.size() != mesh.parallelSize() || comm.rank() != mesh.parallelRank() ||
        (comm.isParallel() && !mesh.globalEntityIdsAvailable()))
        throw std::invalid_argument("planar P1 layout mesh and communicator disagree");
    if (mesh.revisionTrackingAvailable() && (request.mesh_geometry_revision != mesh.geometryRevision() ||
                                             request.mesh_topology_revision != mesh.topologyRevision() ||
                                             request.ownership_revision != mesh.ownershipRevision()))
        throw std::invalid_argument("stale planar P1 layout mesh revision");

    std::map<MeshIndex, Vertices> parents;
    Regions regions;
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side != geometry::CutIntegrationSide::Negative || !r.active())
            continue;
        if (r.parent_cell_global_id != mesh.getCellGlobalId(r.parent_cell) || r.owner_rank < 0 ||
            r.owner_rank >= comm.size() || r.owner_rank != mesh.getCellOwnerRank(r.parent_cell) ||
            mesh.isOwnedCell(r.parent_cell) != (r.owner_rank == comm.rank()))
            throw std::invalid_argument("invalid planar P1 parent identity or owner");
        auto [parent, first] = parents.try_emplace(r.parent_cell);
        if (first)
            parent->second = globalVertices(mesh, r.parent_cell);
        if (!regions
                 .emplace(RegionId{r.parent_cell_global_id, r.stable_id},
                          Region{r.local_region_index, r.owner_rank, parent->second, {}, {}})
                 .second)
            throw std::invalid_argument("duplicate planar P1 volume incidence");
    }
    for (const auto& [local, vertices] : parents) {
        const auto global = mesh.getCellGlobalId(local);
        for (LocalIndex facet = 0; facet < 3; ++facet) {
            const bool reversed = vertices[facet] > vertices[(facet + 1) % 3];
            for (auto& span : cut.negativeFacetIntervals(local, facet, reversed))
                regions.at({global, span.volume_region}).facets[facet].push_back(std::move(span));
        }
    }
    for (const auto& f : cut.domain.fragments()) {
        if (!f.volume_incidence || !f.volume_incidence->negative)
            throw std::invalid_argument("missing negative region on planar P1 material trace");
        regions.at({f.parent_cell_global_id, f.volume_incidence->negative}).surfaces.push_back(f.stable_id);
    }
    for (auto& entry : regions)
        std::sort(entry.second.surfaces.begin(), entry.second.surfaces.end());
    return regions;
}

// Each rank contributes only its owner records. A length prefix on each
// variable-size list preserves exact endpoint words across partitions with
// or without a local halo of the opposite parent.
Words packOwned(const Regions& visible, int rank, std::uint64_t chart_digest)
{
    Words words{chart_digest, 0};
    for (const auto& [id, region] : visible) {
        if (region.owner != rank)
            continue;
        ++words[1];
        words.insert(words.end(), {static_cast<std::uint64_t>(id.first), id.second, region.ordinal});
        for (auto vertex : region.vertices)
            words.push_back(static_cast<std::uint64_t>(vertex));
        words.push_back(region.surfaces.size());
        words.insert(words.end(), region.surfaces.begin(), region.surfaces.end());
        for (const auto& face : region.facets) {
            words.push_back(face.size());
            for (const auto& span : face) {
                words.push_back(span.endpoint_words.size());
                words.insert(words.end(), span.endpoint_words.begin(), span.endpoint_words.end());
            }
        }
    }
    return words;
}

std::span<const std::uint64_t> take(std::span<const std::uint64_t>& words, std::size_t size)
{
    if (size > words.size())
        throw std::invalid_argument("truncated planar P1 ownership record");
    const auto prefix = words.first(size);
    words = words.subspan(size);
    return prefix;
}

Regions unpackOwned(std::span<const std::uint64_t> words, int size)
{
    Regions regions;
    const auto word = [&] { return take(words, 1).front(); };
    std::map<GlobalIndex, int> owners;
    for (int rank = 0; rank < size; ++rank) {
        (void)word(); // chart digest also binds the replicated receiving layout
        for (auto n = word(); n > 0; --n) {
            const RegionId id{static_cast<GlobalIndex>(word()), word()};
            auto [owner, first] = owners.emplace(id.first, rank);
            if (!first && owner->second != rank)
                throw std::invalid_argument("conflicting planar P1 parent owners");
            Region region{static_cast<LocalIndex>(word()), rank, {}, {}, {}};
            for (auto& v : region.vertices)
                v = static_cast<GlobalIndex>(word());
            const auto surfaces = take(words, word());
            region.surfaces.assign(surfaces.begin(), surfaces.end());
            for (auto& face : region.facets) {
                for (auto m = word(); m > 0; --m) {
                    const auto endpoints = take(words, word());
                    face.push_back({id.second, {endpoints.begin(), endpoints.end()}});
                }
            }
            if (!regions.emplace(id, std::move(region)).second)
                throw std::invalid_argument("duplicate owner for planar P1 volume incidence");
        }
    }
    if (!words.empty())
        throw std::invalid_argument("trailing planar P1 ownership data");
    return regions;
}

struct FacetTrace {
    GlobalIndex parent;
    std::array<std::size_t, 2> basis;
    const FacetInterval* interval;
};

// Union only copies of the same vertex at opposite sides of a common wet
// edge. A path through a cell outside that vertex's star cannot join them.
boost::disjoint_sets_with_storage<> connectedSupports(const Regions& regions, LinearEdgeTraces& topology)
{
    using Edge = std::pair<GlobalIndex, GlobalIndex>;
    std::map<Edge, std::vector<FacetTrace>> traces;
    boost::disjoint_sets_with_storage<> sets(3 * regions.size());
    std::size_t base = 0;
    for (const auto& [id, region] : regions) {
        for (std::size_t facet = 0; facet < 3; ++facet) {
            if (region.facets[facet].empty())
                continue;
            auto lo = facet, hi = (facet + 1) % 3;
            if (region.vertices[lo] > region.vertices[hi])
                std::swap(lo, hi);
            auto& edge = traces[{region.vertices[lo], region.vertices[hi]}];
            for (const auto& span : region.facets[facet]) {
                for (const auto& peer : edge) {
                    if (peer.parent != id.first && span.sharesPositiveLength(*peer.interval)) {
                        sets.union_set(base + lo, peer.basis[0]);
                        sets.union_set(base + hi, peer.basis[1]);
                        // Regions are visited in global parent order.
                        topology.connections[{peer.parent, id.first}].insert(
                            {peer.interval->volume_region, span.volume_region});
                    }
                }
                edge.push_back({id.first, {base + lo, base + hi}, &span});
            }
        }
        base += 3;
    }
    return sets;
}

std::map<RegionId, Vertices> permutedGhostRows(const assembly::IMeshAccess& mesh, const Regions& visible,
                                               const Regions& global,
                                               const std::map<RegionId, Vertices>& owner_rows)
{
    mesh.forEachCell([&](GlobalIndex cell) {
        if (mesh.isOwnedCell(cell))
            return;
        const auto parent = mesh.getCellGlobalId(cell);
        for (auto it = global.lower_bound({parent, 0}); it != global.end() && it->first.first == parent; ++it)
            if (!visible.contains(it->first))
                throw std::invalid_argument("active planar P1 owner region missing from visible ghost");
    });
    std::map<RegionId, Vertices> permutations;
    for (const auto& [id, local] : visible) {
        if (local.owner == mesh.parallelRank())
            continue;
        const auto& owner = global.at(id);
        if (local.owner != owner.owner || local.ordinal != owner.ordinal || local.surfaces != owner.surfaces)
            throw std::invalid_argument("planar P1 ghost disagrees with registered owner incidences");
        std::array<std::size_t, 3> position;
        for (std::size_t j = 0; j < 3; ++j) {
            const auto vertex = std::find(owner.vertices.begin(), owner.vertices.end(), local.vertices[j]);
            if (vertex == owner.vertices.end())
                throw std::invalid_argument("planar P1 ghost disagrees with global vertex topology");
            position[j] = static_cast<std::size_t>(vertex - owner.vertices.begin());
        }
        for (std::size_t j = 0; j < 3; ++j) {
            // The vertices opposite these two facets are the same global vertex.
            const auto peer_facet = (position[(j + 2) % 3] + 1) % 3;
            if (local.facets[j] != owner.facets[peer_facet])
                throw std::invalid_argument("planar P1 ghost disagrees with exact owner facet intervals");
        }
        if (local.vertices != owner.vertices) {
            const auto& rows = owner_rows.at(id);
            permutations.emplace(id, Vertices{rows[position[0]], rows[position[1]], rows[position[2]]});
        }
    }
    return permutations;
}
} // namespace

bool PlanarMaterialP1Layout::matchesCut(const interfaces::PlanarMaterialCut& cut) const
{
    const auto stored = producer_.lock();
    return stored && stored == interfaces::detail::PlanarMaterialCutBuilder::producer(cut) &&
           cut.matchesTrajectoryDomain(cut.domain);
}

PlanarMaterialP1Layout buildPlanarMaterialP1Layout(const interfaces::PlanarMaterialCut& cut,
                                                   const assembly::IMeshAccess& mesh,
                                                   const systems::CollectiveCommunicator& comm)
{
    Regions visible, global;
    Words local, identity;
    std::exception_ptr failure;
    try {
        const auto chart_digest = interfaces::detail::PlanarMaterialCutBuilder::validateLayoutCharts(cut, mesh);
        visible = visibleRegions(cut, mesh, comm);
        if (comm.isParallel()) {
            identity = cutIdentity(cut.domain.request());
            local = packOwned(visible, comm.rank(), chart_digest);
        }
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, "planar P1 support incidence");
    if (!systems::collectiveCanonicalWordsAgree(identity, comm, "planar P1 cut identity"))
        throw std::invalid_argument("planar P1 cut identity differs across ranks");
    const auto gathered = comm.isParallel()
                              ? systems::collectiveGatherWords(local, comm, "planar P1 support ownership")
                              : Words{};
    PlanarMaterialP1Layout layout;
    layout.producer_ = interfaces::detail::PlanarMaterialCutBuilder::producer(cut);
    try {
        if (comm.isParallel()) {
            global = unpackOwned(gathered, comm.size());
            interfaces::detail::PlanarMaterialWordDigest digest;
            for (const auto word : gathered)
                digest.append(word);
            layout.receiving_chart_digest_ = digest.value();
        }
        const auto& regions = comm.isParallel() ? global : visible;
        layout.edge_traces_.interface_marker = cut.domain.marker();
        auto components = connectedSupports(regions, layout.edge_traces_);
        struct Anchor {
            PlanarMaterialP1Key key;
            int owner;
            GlobalIndex row{INVALID_GLOBAL_INDEX};
        };
        std::map<std::size_t, Anchor> anchors;
        std::size_t incidence = 0;
        for (const auto& [id, region] : regions) {
            for (auto vertex : region.vertices) {
                const PlanarMaterialP1Key key{vertex, id.first, region.ordinal};
                const auto component = components.find_set(incidence++);
                const auto [it, first] = anchors.try_emplace(component, Anchor{key, region.owner});
                if (!first && key < it->second.key)
                    it->second = {key, region.owner};
            }
        }
        std::map<PlanarMaterialP1Key, std::size_t> ordered;
        for (const auto& [component, anchor] : anchors)
            if (!ordered.emplace(anchor.key, component).second)
                throw std::invalid_argument("duplicate planar P1 support anchor");
        for (const auto& [key, component] : ordered) {
            auto& anchor = anchors.at(component);
            anchor.row = layout.numRows();
            layout.keys_.push_back(key);
            layout.owners_.push_back(anchor.owner);
        }
        incidence = 0;
        for (const auto& [id, region] : regions) {
            auto& rows = layout.volumes_[id];
            for (auto& row : rows)
                row = anchors.at(components.find_set(incidence++)).row;
            for (auto surface : region.surfaces)
                if (!layout.surfaces_.emplace(RegionId{id.first, surface}, id.second).second)
                    throw std::invalid_argument("ambiguous planar P1 surface incidence");
        }
        for (const auto& [id, region] : visible) {
            for (LocalIndex facet = 0; facet < region.facets.size(); ++facet) {
                if (region.facets[facet].empty())
                    continue;
                // Interval words are oriented from the smaller to the larger
                // global vertex. Field traces follow the local facet instead.
                std::array<long double, 2> moments{};
                for (const auto& interval : region.facets[facet]) {
                    const auto part = interval.linearTraceMoments();
                    moments[0] += part[0];
                    moments[1] += part[1];
                }
                if (region.vertices[facet] > region.vertices[(facet + 1) % 3])
                    std::swap(moments[0], moments[1]);
                layout.edge_traces_.incident[{id.first, facet}].push_back({id.second, moments});
            }
        }
        if (comm.isParallel())
            layout.permuted_ghosts_ = permutedGhostRows(mesh, visible, regions, layout.volumes_);
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, "planar P1 support numbering");
    return layout;
}

std::vector<GlobalIndex> PlanarMaterialP1Layout::componentRows() const
{
    boost::disjoint_sets_with_storage<> sets(keys_.size());
    for (const auto& [id, rows] : volumes_) {
        sets.union_set(rows[0], rows[1]);
        sets.union_set(rows[0], rows[2]);
    }
    std::vector<GlobalIndex> smallest(keys_.size(), numRows()), result(keys_.size());
    for (std::size_t row = 0; row < keys_.size(); ++row) {
        auto& anchor = smallest[sets.find_set(row)];
        anchor = std::min(anchor, static_cast<GlobalIndex>(row));
    }
    for (std::size_t row = 0; row < keys_.size(); ++row)
        result[row] = smallest[sets.find_set(row)];
    return result;
}

std::vector<std::uint64_t> PlanarMaterialP1Layout::canonicalVolumeWords() const
{
    std::vector<std::uint64_t> words;
    words.reserve(2 + 4 * keys_.size() + 5 * volumes_.size());
    words.push_back(keys_.size());
    for (std::size_t i = 0; i < keys_.size(); ++i) {
        const auto& key = keys_[i];
        words.push_back(static_cast<std::uint64_t>(key.vertex_global_id));
        words.push_back(static_cast<std::uint64_t>(key.anchor_parent_global_id));
        words.push_back(key.anchor_region_index);
        words.push_back(static_cast<std::uint64_t>(owners_[i]));
    }
    words.push_back(volumes_.size());
    for (const auto& [region, rows] : volumes_) {
        words.push_back(static_cast<std::uint64_t>(region.first));
        words.push_back(region.second);
        for (const auto row : rows)
            words.push_back(static_cast<std::uint64_t>(row));
    }
    return words;
}

} // namespace svmp::FE::dofs
