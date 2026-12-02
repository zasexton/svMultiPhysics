/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialComponentBalance.h"

#include "Assembly/Assembler.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace svmp::FE::systems
{
namespace
{
using Builder = interfaces::detail::PlanarMaterialCutBuilder;
using Cut = interfaces::PlanarMaterialCut;
using Layout = dofs::PlanarMaterialP1Layout;
using Words = std::vector<std::uint64_t>;
using Moment = std::array<long double, 3>;
using ChartId = interfaces::detail::PlanarMaterialSourceId;

struct Contribution {
    Moment old{}, now{};
    long double area_change{};
};

enum class Kind : std::uint64_t { SourceRegion, TargetRegion, Chart, Overlap };
// The canonical order of owner records is independent of rank, halo and traversal order.
struct Key {
    Kind kind;
    ChartId chart{};
    GlobalIndex target_parent{};
    std::uint64_t target_region{};
    auto operator<=>(const Key&) const = default;
};
using Records = std::map<Key, Contribution>;

Real representable(long double value)
{
    const auto result = static_cast<Real>(value);
    if (!std::isfinite(result) || (result == 0 && value != 0))
        throw std::range_error("unrepresentable planar component balance integral");
    return result;
}

void sample(Moment& m, Real weight, const std::array<Real, 3>& p)
{
    m[0] += weight;
    m[1] += static_cast<long double>(weight) * p[0];
    m[2] += static_cast<long double>(weight) * p[1];
}

void add(Moment& sum, const Moment& partial)
{
    for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += partial[i];
}

PlanarMaterialMoments result(const Moment& m)
{
    return {representable(m[0]), {representable(m[1]), representable(m[2])}};
}

PlanarMaterialMoments difference(Moment whole, const Moment& covered)
{
    for (std::size_t i = 0; i < whole.size(); ++i) whole[i] -= covered[i];
    return result(whole);
}

void measureRegions(Records& records, Kind kind, const Cut& cut, const Layout& layout,
                    const assembly::IMeshAccess& mesh, const CollectiveCommunicator& comm)
{
    if (!layout.matchesCut(cut) || mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
        throw std::invalid_argument("planar component balance layout, cut and communicator disagree");
    const auto& request = cut.domain.request();
    if (mesh.revisionTrackingAvailable() &&
        (request.mesh_geometry_revision != mesh.geometryRevision() ||
         request.mesh_topology_revision != mesh.topologyRevision() || request.ownership_revision != mesh.ownershipRevision()))
        throw std::invalid_argument("stale planar component balance mesh");
    (void)Builder::validateLayoutCharts(cut, mesh);
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side != geometry::CutIntegrationSide::Negative || !r.active() || !mesh.isOwnedCell(r.parent_cell))
            continue;
        auto& integral = records[{kind, {r.parent_cell_global_id, r.stable_id, 0}}].old;
        const auto physical = geometry::mapCutQuadratureRuleToPhysical(mesh, r.toCutQuadratureRule(request));
        for (const auto& point : physical.points)
            sample(integral, point.physical_weight, point.physical_point);
    }
}

Records measureOwned(const Cut& accepted, const Layout& source, const Cut& arriving, const Layout& target,
                     std::span<const interfaces::PlanarMaterialTriangle> motion,
                     const assembly::IMeshAccess& old_mesh, const assembly::IMeshAccess& new_mesh,
                     Real elapsed, const CollectiveCommunicator& comm)
{
    Records records;
    measureRegions(records, Kind::SourceRegion, accepted, source, old_mesh, comm);
    measureRegions(records, Kind::TargetRegion, arriving, target, new_mesh, comm);
    Builder::SourceSignatures signatures;
    (void)Builder::sourceDigest(motion, &signatures);
    if (signatures != Builder::ownedSources(arriving))
        throw std::invalid_argument("component balance motion differs from the published owner trajectories");
    for (const auto& t : motion) {
        const auto m = Builder::chartMeasures(t, elapsed);
        auto& row = records[{Kind::Chart, interfaces::detail::sourceId(t)}];
        std::copy(m.departure.begin(), m.departure.end(), row.old.begin());
        std::copy(m.image.begin(), m.image.end(), row.now.begin());
        row.area_change = m.integrated_area_change;
    }
    for (const auto& rule : arriving.trajectoryQuadrature(elapsed, elapsed)) {
        const auto& target_rule = rule.receiving_rule.provenance;
        for (const auto& p : rule.points) {
            auto& row = records[{Kind::Overlap, {p.source_parent_global_id, p.source_region, p.source_simplex},
                                 target_rule.parent_entity_global_id, target_rule.cut_topology_revision}];
            sample(row.old, p.old_weight, p.old_position);
            sample(row.now, p.new_weight, p.new_position);
        }
    }
    return records;
}

constexpr std::size_t record_words = 13;
Words pack(const Records& records)
{
    Words words;
    words.reserve(record_words * records.size());
    for (const auto& [key, value] : records) {
        words.insert(words.end(), {static_cast<std::uint64_t>(key.kind),
            static_cast<std::uint64_t>(key.chart.parent), key.chart.region, key.chart.simplex,
            static_cast<std::uint64_t>(key.target_parent), key.target_region});
        for (const auto& m : {value.old, value.now})
            for (auto x : m) words.push_back(std::bit_cast<std::uint64_t>(representable(x)));
        words.push_back(std::bit_cast<std::uint64_t>(representable(value.area_change)));
    }
    return words;
}

Records unpack(std::span<const std::uint64_t> words)
{
    Records records;
    for (; !words.empty(); words = words.subspan(record_words)) {
        const Key key{static_cast<Kind>(words[0]), {static_cast<GlobalIndex>(words[1]), words[2],
                      static_cast<LocalIndex>(words[3])}, static_cast<GlobalIndex>(words[4]), words[5]};
        auto [it, first] = records.try_emplace(key);
        if (!first) throw std::invalid_argument("duplicate owner record in planar component balance");
        for (std::size_t j = 0; j < 3; ++j) {
            it->second.old[j] = std::bit_cast<Real>(words[6+j]);
            it->second.now[j] = std::bit_cast<Real>(words[9+j]);
        }
        it->second.area_change = std::bit_cast<Real>(words[12]);
    }
    return records;
}

GlobalIndex component(const Layout& layout, const std::vector<GlobalIndex>& components,
                      GlobalIndex parent, std::uint64_t region)
{
    return components.at(static_cast<std::size_t>(layout.ownerVolumeRows(parent, region)[0]));
}

PlanarMaterialComponentBalance combine(const Records& records, const Layout& source, const Layout& target)
{
    PlanarMaterialComponentBalance ledger;
    ledger.source_component_for_row = source.componentRows();
    ledger.target_component_for_row = target.componentRows();
    struct SourceSums {
        Moment accepted{};
        Contribution full, covered;
    };
    std::map<GlobalIndex, SourceSums> sources;
    std::map<GlobalIndex, Moment> targets;
    std::map<std::pair<GlobalIndex, GlobalIndex>, Contribution> transfers;
    for (const auto& [k, v] : records) {
        if (k.kind == Kind::TargetRegion) {
            add(targets[component(target, ledger.target_component_for_row, k.chart.parent, k.chart.region)], v.old);
            continue;
        }
        const auto from = component(source, ledger.source_component_for_row, k.chart.parent, k.chart.region);
        auto& sums = sources[from];
        if (k.kind == Kind::SourceRegion) {
            add(sums.accepted, v.old);
        } else if (k.kind == Kind::Chart) {
            add(sums.full.old, v.old);
            add(sums.full.now, v.now);
            sums.full.area_change += v.area_change;
        } else {
            const auto to = component(target, ledger.target_component_for_row, k.target_parent, k.target_region);
            auto& pair = transfers[{from, to}];
            add(pair.old, v.old);
            add(pair.now, v.now);
            add(sums.covered.old, v.old);
            add(sums.covered.now, v.now);
            // An affine spatial chart has uniform area stretch at every time. Use
            // the old area fraction of these material labels for its rate integral.
            const auto& chart = records.at({Kind::Chart, k.chart});
            pair.area_change += (v.old[0] / chart.old[0]) * chart.area_change;
        }
    }
    for (const auto& [id, s] : sources)
        ledger.sources.emplace(id, PlanarMaterialSourceBalance{result(s.accepted), result(s.full.old),
            result(s.full.now), difference(s.full.old, s.covered.old), difference(s.full.now, s.covered.now),
            representable(s.full.area_change)});
    for (const auto& [id, m] : targets) ledger.targets.emplace(id, result(m));
    for (const auto& [ids, p] : transfers)
        ledger.transfers.emplace(ids, PlanarMaterialComponentTransfer{result(p.old), result(p.now),
                                                                      representable(p.area_change)});
    return ledger;
}

void appendEpoch(Words& words, const Cut& cut, const Layout& layout)
{
    const auto& r = cut.domain.request();
    const interfaces::GeneratedInterfaceMarkerKey key{r.source, r.generated_domain_id, r.isovalue, r.interface_marker};
    const auto name = key.stableKey();
    words.push_back(name.size());
    words.insert(words.end(), name.begin(), name.end());
    words.insert(words.end(), {r.source.layout_revision, r.source.value_revision, r.quadrature_policy_key,
        static_cast<std::uint64_t>(r.resolvedVolumeQuadratureOrder()),
        static_cast<std::uint64_t>(r.resolvedClippedVolumeQuadratureOrder()), cut.trajectorySourceDigest(),
        layout.receivingChartDigest()});
}
} // namespace

PlanarMaterialComponentBalance measurePlanarMaterialComponentBalance(
    const Cut& accepted, const Layout& source, const Cut& arriving, const Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion, const assembly::IMeshAccess& source_mesh,
    const assembly::IMeshAccess& target_mesh, Real elapsed, const CollectiveCommunicator& comm)
{
    Words identity, words;
    std::exception_ptr failure;
    try {
        if (comm.isParallel()) {
            identity.push_back(std::bit_cast<std::uint64_t>(elapsed));
            appendEpoch(identity, accepted, source);
            appendEpoch(identity, arriving, target);
        }
        words = pack(measureOwned(accepted, source, arriving, target, owned_motion, source_mesh,
                                  target_mesh, elapsed, comm));
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component balance integrations");
    if (!collectiveCanonicalWordsAgree(identity, comm, "planar component balance epochs and elapsed time"))
        throw std::invalid_argument("planar component balance epochs or interval differ between ranks");
    if (comm.isParallel()) words = collectiveGatherWords(words, comm, "planar component balance ownership");
    PlanarMaterialComponentBalance ledger;
    try {
        ledger = combine(unpack(words), source, target);
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component balance lineage");
    return ledger;
}
} // namespace svmp::FE::systems
