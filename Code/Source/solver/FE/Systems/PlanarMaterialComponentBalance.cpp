/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialComponentBalance.h"

#include "Assembly/Assembler.h"
#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"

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
using Moment = interfaces::detail::ExactPlanarMoments;
using Rational = interfaces::detail::PlanarRational;
using interfaces::detail::addMoments;
using ChartId = interfaces::detail::PlanarMaterialSourceId;

struct Contribution {
    Moment old{}, now{};
    Rational area_change{};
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

Real representable(const Rational& value)
{
    const auto result = static_cast<Real>(value);
    if (!std::isfinite(result) || (result == 0 && value != 0))
        throw std::range_error("unrepresentable planar component balance integral");
    return result;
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
    for (auto& r : Builder::ownedRegionMeasures(cut, mesh))
        records[{kind, {r.parent, r.region, 0}}].old = std::move(r.moments);
}

Records measureOwned(const Cut& accepted, const Layout& source, const Cut& arriving, const Layout& target,
                     std::span<const interfaces::PlanarMaterialTriangle> motion,
                     const assembly::IMeshAccess& old_mesh, const assembly::IMeshAccess& new_mesh,
                     Real elapsed, const CollectiveCommunicator& comm, Words& departures)
{
    if (!(elapsed > 0) || !std::isfinite(elapsed))
        throw std::invalid_argument("invalid planar component balance interval");
    Records records;
    measureRegions(records, Kind::SourceRegion, accepted, source, old_mesh, comm);
    measureRegions(records, Kind::TargetRegion, arriving, target, new_mesh, comm);
    Builder::SourceSignatures signatures;
    (void)Builder::sourceDigest(motion, &signatures);
    if (signatures != Builder::ownedSources(arriving))
        throw std::invalid_argument("component balance motion differs from the published owner trajectories");
    std::map<GlobalIndex, GlobalIndex> publisher_parents;
    if (!motion.empty()) {
        new_mesh.forEachOwnedCell([&](GlobalIndex local) {
            publisher_parents.emplace(new_mesh.getCellGlobalId(local), local);
        });
    }
    std::vector<std::array<Real, 3>> publisher_corners;
    for (const auto& t : motion) {
        publisher_corners.clear();
        if (const auto parent = publisher_parents.find(t.source_parent_global_id); parent != publisher_parents.end())
            new_mesh.getCellCoordinates(parent->second, publisher_corners);
        auto m = Builder::chartMeasures(t, elapsed, publisher_corners, departures);
        records[{Kind::Chart, interfaces::detail::sourceId(t)}] =
            {std::move(m.departure), std::move(m.image), std::move(m.integrated_area_change)};
    }
    for (const auto& p : Builder::ownedOverlapMeasures(arriving)) {
        auto& row = records[{Kind::Overlap, p.source, p.target_parent, p.target_region}];
        addMoments(row.old, p.departure);
        addMoments(row.now, p.arrival);
    }
    return records;
}

Words pack(const Records& records)
{
    Words words;
    for (const auto& [key, value] : records) {
        words.insert(words.end(), {static_cast<std::uint64_t>(key.kind),
            static_cast<std::uint64_t>(key.chart.parent), key.chart.region, key.chart.simplex,
            static_cast<std::uint64_t>(key.target_parent), key.target_region});
        for (const auto& x : value.old) interfaces::detail::appendPlanarRational(words, x);
        if (key.kind == Kind::Chart || key.kind == Kind::Overlap)
            for (const auto& x : value.now) interfaces::detail::appendPlanarRational(words, x);
        if (key.kind == Kind::Chart) interfaces::detail::appendPlanarRational(words, value.area_change);
    }
    return words;
}

Records unpack(std::span<const std::uint64_t> words)
{
    Records records;
    while (!words.empty()) {
        if (words.size() < 6 || words[0] > static_cast<std::uint64_t>(Kind::Overlap))
            throw std::invalid_argument("invalid planar component balance record");
        const Key key{static_cast<Kind>(words[0]), {static_cast<GlobalIndex>(words[1]), words[2],
                      static_cast<LocalIndex>(words[3])}, static_cast<GlobalIndex>(words[4]), words[5]};
        words = words.subspan(6);
        auto [it, first] = records.try_emplace(key);
        if (!first) throw std::invalid_argument("duplicate owner record in planar component balance");
        for (auto& x : it->second.old) x = interfaces::detail::readPlanarRational(words);
        if (key.kind == Kind::Chart || key.kind == Kind::Overlap)
            for (auto& x : it->second.now) x = interfaces::detail::readPlanarRational(words);
        if (key.kind == Kind::Chart) it->second.area_change = interfaces::detail::readPlanarRational(words);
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
            addMoments(targets[component(target, ledger.target_component_for_row, k.chart.parent, k.chart.region)], v.old);
            continue;
        }
        const auto from = component(source, ledger.source_component_for_row, k.chart.parent, k.chart.region);
        auto& sums = sources[from];
        if (k.kind == Kind::SourceRegion) {
            addMoments(sums.accepted, v.old);
        } else if (k.kind == Kind::Chart) {
            addMoments(sums.full.old, v.old);
            addMoments(sums.full.now, v.now);
            sums.full.area_change += v.area_change;
        } else {
            const auto to = component(target, ledger.target_component_for_row, k.target_parent, k.target_region);
            auto& pair = transfers[{from, to}];
            addMoments(pair.old, v.old);
            addMoments(pair.now, v.now);
            addMoments(sums.covered.old, v.old);
            addMoments(sums.covered.now, v.now);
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
    Words identity, words, departures;
    std::exception_ptr failure;
    try {
        if (comm.isParallel()) {
            identity.push_back(std::bit_cast<std::uint64_t>(elapsed));
            appendEpoch(identity, accepted, source);
            appendEpoch(identity, arriving, target);
        }
        words = pack(measureOwned(accepted, source, arriving, target, owned_motion, source_mesh,
                                  target_mesh, elapsed, comm, departures));
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component balance integrations");
    if (!collectiveCanonicalWordsAgree(identity, comm, "planar component balance epochs and elapsed time"))
        throw std::invalid_argument("planar component balance epochs or interval differ between ranks");
    if (comm.isParallel()) {
        words = collectiveGatherWords(words, comm, "planar component balance ownership");
        departures = collectiveGatherWords(departures, comm, "planar component balance departure charts");
    }
    PlanarMaterialComponentBalance ledger;
    try {
        Builder::validateBalanceDepartures(accepted, source_mesh, departures);
        ledger = combine(unpack(words), source, target);
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component balance lineage");
    return ledger;
}
} // namespace svmp::FE::systems
