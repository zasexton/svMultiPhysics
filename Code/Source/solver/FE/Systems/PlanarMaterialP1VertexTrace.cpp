/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialP1VertexTrace.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Systems/detail/PlanarMaterialProducerEpoch.h"

#include "Assembly/Assembler.h"
#include "Core/WordDigest.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace svmp::FE::systems
{
namespace
{
using Builder = interfaces::detail::PlanarMaterialCutBuilder;
using SourceId = interfaces::PlanarMaterialSourceId;
using Triangle = interfaces::PlanarMaterialTriangle;
using Words = std::vector<std::uint64_t>;
constexpr std::size_t field_limit = 1u << 22;
constexpr std::size_t word_limit = 1u << 23;

struct SourceResult {
    std::size_t position;
    std::array<std::span<const std::uint64_t>, 3> stencils{};
};

// A dry peer also receives the offending simplex and vertex on failure.
template<class F>
void collectively(const CollectiveCommunicator& comm, F&& prepare)
{
    std::exception_ptr failure;
    try {
        prepare();
    } catch (...) {
        failure = std::current_exception();
    }
    if (!comm.isParallel()) {
        if (failure)
            std::rethrow_exception(failure);
        return;
    }
    if (!collectiveAnyTrue(failure != nullptr, comm))
        return;
    const auto reporter = static_cast<std::uint64_t>(failure ? comm.rank() : comm.size());
    const auto first = collectiveMinMaxUint64(reporter, comm).first;
    std::array<std::uint64_t, 384> message;
    std::size_t count = 0;
    if (first == static_cast<std::uint64_t>(comm.rank())) {
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception& e) {
            for (const char* p = e.what(); *p && count < message.size(); ++p)
                message[count++] = static_cast<unsigned char>(*p);
        } catch (...) {
        }
    }
    const auto words = collectiveGatherWords(std::span(message).first(count), comm, "material vertex error");
    throw std::runtime_error("material vertex trace on rank " + std::to_string(first) + ": " +
                             std::string(words.begin(), words.end()));
}

void checkCoefficients(std::span<const Real> field, const CollectiveCommunicator& comm)
{
    if (!comm.isParallel())
        return;
    // The field shape has already been agreed. Compare all coefficient bits,
    // including signed zeros, using bounded scratch independent of the mesh.
    std::array<std::uint64_t, 4096> bits;
    while (!field.empty()) {
        const auto count = std::min(field.size(), bits.size());
        std::ranges::transform(field.first(count), bits.begin(), canonicalRealWord);
        if (!collectiveCanonicalWordsAgree(std::span(bits).first(count), comm, "receiving material field"))
            throw std::invalid_argument("replicated material vertex coefficients differ between ranks");
        field = field.subspan(count);
    }
}

void collectStencils(std::span<const std::uint64_t> records, std::map<SourceId, SourceResult>& sources)
{
    while (!records.empty()) {
        if (records.size() < 5 || records[3] >= 3 || !records[4] || records[4] > records.size() - 5)
            throw std::invalid_argument("invalid receiving material vertex record");
        const SourceId id{static_cast<GlobalIndex>(records[0]), records[1], static_cast<LocalIndex>(records[2])};
        const auto vertex = records[3];
        const auto stencil = records.subspan(5, records[4]);
        const auto source = sources.find(id);
        if (source != sources.end()) {
            auto& stored = source->second.stencils[vertex];
            if (stored.empty())
                stored = stencil;
            else if (!std::ranges::equal(stored, stencil))
                throw std::invalid_argument("ambiguous receiving traces for " + id.description() +
                                            ", vertex " + std::to_string(vertex));
        }
        records = records.subspan(5 + stencil.size());
    }
}
template<class Visit>
void withVertexStencils(
    std::span<const Triangle> owned, const interfaces::PlanarMaterialCut& cut,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, std::size_t channels, const CollectiveCommunicator& comm, Visit visit)
{
    Words identity, local;
    std::map<SourceId, SourceResult> sources;
    collectively(comm, [&] {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("material vertex trace mesh and communicator disagree");
        if (!target.matchesCut(cut))
            throw std::invalid_argument("material vertex layout belongs to a different frozen cut");
        const auto& r = cut.domain.request();
        if (mesh.revisionTrackingAvailable() &&
            (r.mesh_geometry_revision != mesh.geometryRevision() ||
             r.mesh_topology_revision != mesh.topologyRevision() || r.ownership_revision != mesh.ownershipRevision()))
            throw std::invalid_argument("stale material vertex trace mesh revision");
        if (!channels || channels > field_limit)
            throw std::invalid_argument("invalid material vertex trace channel count");
        const auto rows = static_cast<std::size_t>(target.numRows());
        if (rows > field_limit / channels || owned.size() > field_limit / channels / 3)
            throw std::length_error("replicated material vertex trace exceeds its field size limit");
        if (coefficients.size() != rows * channels ||
            !std::ranges::all_of(coefficients, [](Real c) { return std::isfinite(c); }))
            throw std::invalid_argument("invalid replicated receiving material coefficients");
        const auto& registered = Builder::ownedSources(cut);
        for (std::size_t i = 0; i < owned.size(); ++i) {
            const auto id = interfaces::detail::sourceId(owned[i]);
            const auto entry = registered.find(id);
            if (entry == registered.end() || entry->second != Builder::sourceDigest(owned.subspan(i, 1)))
                throw std::invalid_argument("unregistered or stale " + id.description());
            if (!sources.emplace(id, SourceResult{i}).second)
                throw std::invalid_argument("duplicate " + id.description());
        }
        if (sources.size() != registered.size())
            for (const auto& entry : registered)
                if (!sources.contains(entry.first))
                    throw std::invalid_argument("missing " + entry.first.description());
        Builder::validateVertexCharts(cut, mesh, [&](GlobalIndex parent, std::uint64_t region) {
            const auto& basis = target.ownerVolumeRows(parent, region);
            return std::array{target.key(basis[0]).vertex_global_id, target.key(basis[1]).vertex_global_id,
                              target.key(basis[2]).vertex_global_id};
        });
        if (comm.isParallel()) {
            const interfaces::GeneratedInterfaceMarkerKey key{r.source, r.generated_domain_id, r.isovalue,
                                                              r.interface_marker};
            const auto domain = key.stableKey();
            identity = {rows, channels, cut.trajectorySourceDigest(), target.receivingChartDigest(),
                        r.source.layout_revision, r.source.value_revision,
                        r.quadrature_policy_key, static_cast<std::uint64_t>(r.interface_marker),
                        static_cast<std::uint64_t>(r.resolvedInterfaceQuadratureOrder()),
                        static_cast<std::uint64_t>(r.resolvedVolumeQuadratureOrder()),
                        static_cast<std::uint64_t>(r.resolvedClippedVolumeQuadratureOrder())};
            identity.insert(identity.end(), domain.begin(), domain.end());
        }
    });
    if (!collectiveCanonicalWordsAgree(identity, comm, "material vertex trace epoch and shape"))
        throw std::invalid_argument("receiving material vertex trace epoch or field shape differs between ranks");
    if (collectiveSumSize(owned.size() * 3, comm) > field_limit / channels)
        throw std::length_error("material vertex trace exceeds its global result size limit");
    checkCoefficients(coefficients, comm);
    collectively(comm, [&] {
        const auto rows = [&](GlobalIndex parent, std::uint64_t region) {
            return target.ownerVolumeRows(parent, region);
        };
        local = Builder::ownedVertexStencils(cut, rows, word_limit);
    });
    if (collectiveSumSize(local.size(), comm) > word_limit)
        throw std::length_error("replicated material vertex trace exceeds its global stencil limit");
    const auto records = comm.isParallel() ? collectiveGatherWords(local, comm, "material vertex stencils")
                                           : std::move(local);
    collectively(comm, [&] {
        collectStencils(records, sources);
        visit(sources);
    });
}
} // namespace

std::vector<Real> samplePlanarMaterialP1Vertices(
    std::span<const Triangle> owned, const interfaces::PlanarMaterialCut& cut,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, std::size_t channels, const CollectiveCommunicator& comm)
{
    std::vector<Real> result;
    withVertexStencils(owned, cut, target, mesh, coefficients, channels, comm, [&](const auto& sources) {
        result.resize(owned.size() * 3 * channels);
        for (const auto& [id, source] : sources)
            for (std::size_t v = 0; v < 3; ++v) {
                if (source.stencils[v].empty())
                    throw std::invalid_argument("no positive-area receiving trace for " + id.description() +
                                                ", vertex " + std::to_string(v));
                Builder::evaluateVertexStencil(source.stencils[v], coefficients,
                    std::span(result).subspan((3 * source.position + v) * channels, channels));
            }
    });
    return result;
}

std::vector<std::uint64_t> gatherPlanarMaterialSourceFacets(
    const interfaces::PlanarMaterialCut& cut, std::span<const interfaces::PlanarMaterialSourceId> owned,
    const CollectiveCommunicator& comm)
{
    Words local;
    detail::PlanarMaterialProducerEpoch epoch;
    collectively(comm, [&] {
        if (!cut.matchesTrajectoryDomain(cut.domain))
            throw std::invalid_argument("material receiving facets require the registered material domain");
        epoch = detail::planarMaterialProducerEpoch(cut, comm);
        const auto& registered = Builder::ownedSources(cut);
        for (const auto& id : owned) {
            if (!registered.contains(id))
                throw std::invalid_argument("unregistered material receiving-facet request for " + id.description());
            local.insert(local.end(), {static_cast<std::uint64_t>(id.parent), id.region, id.simplex});
        }
    });
    detail::requirePlanarMaterialProducerAgreement(cut, epoch, comm);
    const auto ids = collectiveGatherWords(local, comm, "locate selected material sources");
    if (ids.empty()) return {};
    collectively(comm, [&] { local = Builder::correctionFacets(cut, ids); });
    return collectiveGatherWords(local, comm, "exchange facets crossing selected sources");
}

PlanarMaterialP1Correction correctPlanarMaterialP1Trajectories(
    std::span<const Triangle> owned, const interfaces::PlanarMaterialCut& cut,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, Real elapsed, const CollectiveCommunicator& comm)
{
    return correctPlanarMaterialP1Trajectories(owned, cut, target, mesh, coefficients, elapsed, comm,
                                               PlanarMaterialFoldDetail::CrossingFacets);
}

PlanarMaterialP1Correction correctPlanarMaterialP1Trajectories(
    std::span<const Triangle> owned, const interfaces::PlanarMaterialCut& cut,
    const dofs::PlanarMaterialP1Layout& target, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, Real elapsed, const CollectiveCommunicator& comm, PlanarMaterialFoldDetail detail)
{
    using Status = PlanarMaterialCorrectionStatus;
    if (const auto range = collectiveMinMaxUint64(std::bit_cast<std::uint64_t>(elapsed), comm);
        range.first != range.second || !std::isfinite(elapsed) || elapsed <= 0)
        throw std::invalid_argument("material correction requires one positive finite interval");
    PlanarMaterialP1Correction result;
    bool any_rate_change = false;
    withVertexStencils(owned, cut, target, mesh, coefficients, 2, comm, [&](const auto& sources) {
        result.trajectories.resize(owned.size());
        for (const auto& [id, source] : sources) {
            if (std::ranges::any_of(source.stencils, [](auto stencil) { return stencil.empty(); })) {
                result.status = Status::MissingTrace;
                continue;
            }
            const auto i = source.position;
            if (!Builder::correctVertexTrajectory(owned[i], source.stencils, coefficients, elapsed,
                                                  result.trajectories[i], result.maximum_rate_change, any_rate_change)) {
                if (!std::isfinite(result.maximum_rate_change)) return;
                result.owned_folded_sources.push_back(id);
            }
        }
    });
    result.maximum_rate_change = collectiveMaxDouble(result.maximum_rate_change, comm);
    if (!std::isfinite(result.maximum_rate_change) ||
        (result.maximum_rate_change == 0 && collectiveAnyTrue(any_rate_change, comm)))
        throw std::range_error("unrepresentable material velocity correction");
    const bool missing = collectiveAnyTrue(result.status == Status::MissingTrace, comm);
    const bool folded = collectiveAnyTrue(!result.owned_folded_sources.empty(), comm);
    result.status = missing ? Status::MissingTrace : (folded ? Status::Folded : Status::Ready);
    if (result.status == Status::Folded) {
        const auto mode = collectiveMinMaxUint64(static_cast<std::uint64_t>(detail), comm);
        if (mode.first != mode.second ||
            (detail != PlanarMaterialFoldDetail::SourceIds && detail != PlanarMaterialFoldDetail::CrossingFacets))
            throw std::invalid_argument("inconsistent material fold detail selection");
        if (detail == PlanarMaterialFoldDetail::CrossingFacets)
            result.folded_facet_knots = gatherPlanarMaterialSourceFacets(cut, result.owned_folded_sources, comm);
    }
    if (result.status != Status::Ready) result.trajectories.clear();
    return result;
}

PlanarMaterialTrajectoryRefit refitPlanarMaterialTrajectories(
    std::span<const Triangle> trial, const interfaces::PlanarMaterialCut& arriving,
    const dofs::PlanarMaterialP1Layout& layout, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, Real elapsed, std::vector<std::uint64_t> demand,
    PlanarMaterialP1Correction* vertex_update, const CollectiveCommunicator& comm)
{
    using CorrectionStatus = PlanarMaterialCorrectionStatus;
    using RefitStatus = PlanarMaterialTrajectoryRefit::Status;
    PlanarMaterialTrajectoryRefit result;
    // A proposal must be locally nonfolding throughout the stage
    // and its complete set of images must give a valid partition.
    const auto adopt = [&](PlanarMaterialP1Correction& update) {
        if (update.status != CorrectionStatus::Ready) return false;
        try {
            (void)buildDistributedPlanarMaterialCut(arriving.domain.request(), mesh, update.trajectories, comm);
        } catch (const interfaces::PlanarMaterialImageConflict&) {
            return false;
        }
        result.trajectories = std::move(update.trajectories);
        result.status = RefitStatus::Updated;
        return true;
    };
    // Each restriction uses the same original charts, source IDs and solved
    // field. A generated simplex number belongs only to its own subdivision.
    const auto correctSubdivision = [&]() -> std::optional<PlanarMaterialP1Correction> {
        std::vector<Triangle> children;
        runCollectivePreparation(comm, "subdivide the frozen material map", [&] {
            children = interfaces::refinePlanarMaterialTrajectories(trial, demand);
        });
        if (!collectiveAnyTrue(children.size() > trial.size(), comm)) return std::nullopt;
        const auto frozen = buildDistributedPlanarMaterialCut(arriving.domain.request(), mesh, children, comm);
        const auto frozen_layout = dofs::buildPlanarMaterialP1Layout(frozen, mesh, comm);
        runCollectivePreparation(comm, "bind the lagged regional field after subdivision", [&] {
            if (frozen_layout.canonicalVolumeWords() != layout.canonicalVolumeWords())
                throw std::logic_error("material subdivision changed regional field rows");
        });
        return correctPlanarMaterialP1Trajectories(children, frozen, frozen_layout, mesh, coefficients, elapsed, comm,
                                                   PlanarMaterialFoldDetail::SourceIds);
    };

    try {
        std::optional<PlanarMaterialP1Correction> proposal;
        if (!demand.empty()) {
            proposal = correctSubdivision();
            if (proposal && adopt(*proposal)) return result;
        }
        if (!proposal || proposal->status != CorrectionStatus::Folded) {
            if (!vertex_update)
                return {proposal ? RefitStatus::Rejected : RefitStatus::Unchanged, {}};
            if (adopt(*vertex_update)) return result;
            proposal = std::move(*vertex_update);
        }

        using Group = std::pair<GlobalIndex, std::uint64_t>;
        std::set<Group> fitted;
        while (proposal && proposal->status == CorrectionStatus::Folded) {
            std::vector<SourceId> selected;
            runCollectivePreparation(comm, "select original material groups with folded children", [&] {
                std::set<Group> new_groups;
                for (const auto& id : proposal->owned_folded_sources) {
                    const Group group{id.parent, id.region};
                    if (fitted.insert(group).second) new_groups.insert(group);
                }
                // All original roots of a parent belong to its source owner.
                // Only newly selected roots need to reach the receiving owners.
                if (new_groups.empty()) return;
                for (const auto& root : trial)
                    if (new_groups.contains({root.source_parent_global_id, root.source_region}))
                        selected.push_back({root.source_parent_global_id, root.source_region, root.source_simplex});
            });
            const auto facets = gatherPlanarMaterialSourceFacets(arriving, selected, comm);
            if (facets.empty()) break;
            runCollectivePreparation(comm, "retain all selected original material facets", [&] {
                demand.insert(demand.end(), facets.begin(), facets.end());
            });
            proposal = correctSubdivision();
            if (proposal && adopt(*proposal)) return result;
        }
    } catch (const interfaces::PlanarMaterialImageConflict&) {
        // A frozen restriction must still cover an admissible regional partition.
    }
    result.status = RefitStatus::Rejected;
    return result;
}

PlanarMaterialTrajectoryRefit refitFoldedContinuation(
    std::span<const Triangle> trial, const interfaces::PlanarMaterialCut& arriving,
    const dofs::PlanarMaterialP1Layout& layout, const assembly::IMeshAccess& mesh,
    std::span<const Real> coefficients, Real elapsed, std::span<const SourceId> donors,
    const CollectiveCommunicator& comm)
{
    Words local;
    for (const auto& id : donors)
        local.insert(local.end(), {static_cast<std::uint64_t>(id.parent), id.region, static_cast<std::uint64_t>(id.simplex)});
    const auto named = collectiveGatherWords(local, comm, "exchange folded continued material sources");
    PlanarMaterialP1Correction folded;
    folded.status = PlanarMaterialCorrectionStatus::Folded;
    runCollectivePreparation(comm, "select owned material sources with folded continuations", [&] {
        if (named.size() % 3 != 0) throw std::invalid_argument("invalid folded material source record");
        std::set<SourceId> ids;
        for (std::size_t i = 0; i < named.size(); i += 3)
            ids.insert({static_cast<GlobalIndex>(named[i]), named[i + 1], static_cast<LocalIndex>(named[i + 2])});
        for (const auto& t : trial)
            if (const auto id = interfaces::detail::sourceId(t); ids.contains(id)) folded.owned_folded_sources.push_back(id);
    });
    return refitPlanarMaterialTrajectories(trial, arriving, layout, mesh, coefficients, elapsed, {}, &folded, comm);
}
} // namespace svmp::FE::systems
