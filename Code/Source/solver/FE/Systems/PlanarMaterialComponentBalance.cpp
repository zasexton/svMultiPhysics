/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialComponentBalance.h"

#include "Assembly/Assembler.h"
#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"

#include <bit>
#include <cmath>
#include <limits>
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
    if (value == 0) return 0;
    auto result = static_cast<Real>(value);
    if (std::abs(result) <= std::numeric_limits<Real>::min()) {
        // Rounding to a full significand and then scaling into the subnormal
        // range can round twice. Divide directly in units of the least Real.
        constexpr int shift = std::numeric_limits<Real>::digits - std::numeric_limits<Real>::min_exponent;
        boost::multiprecision::cpp_int magnitude = abs(numerator(value));
        magnitude <<= shift;
        const auto divisor = denominator(value);
        boost::multiprecision::cpp_int units, remainder;
        divide_qr(magnitude, divisor, units, remainder);
        remainder <<= 1;
        const int midpoint = remainder.compare(divisor);
        if (midpoint > 0 || (midpoint == 0 && bit_test(units, 0))) ++units;
        result = std::ldexp(units.convert_to<Real>(), -shift);
        if (value < 0) result = -result;
    }
    if (!std::isfinite(result) || result == 0)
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

using ComponentPair = std::pair<GlobalIndex, GlobalIndex>;
using FieldSums = std::map<ComponentPair, std::vector<std::array<Rational, 2>>>;

// Each triple is the constant, x and y coefficient in physical coordinates.
// The source and receiving owners may store a parent in different corner orders.
std::vector<Moment> affineFields(const assembly::IMeshAccess& mesh, GlobalIndex local, const Layout::Rows& rows,
                                 std::size_t channels, const PlanarMaterialTransferFields::Value& value)
{
    std::vector<std::array<Real, 3>> vertices;
    mesh.getCellCoordinates(local, vertices);
    if (vertices.size() != 3) throw std::invalid_argument("expected a Triangle3 field parent");
    const Rational x0(vertices[0][0]), y0(vertices[0][1]);
    const Rational dx1 = Rational(vertices[1][0]) - x0, dy1 = Rational(vertices[1][1]) - y0;
    const Rational dx2 = Rational(vertices[2][0]) - x0, dy2 = Rational(vertices[2][1]) - y0;
    const Rational determinant = dx1 * dy2 - dx2 * dy1;
    if (determinant == 0) throw std::invalid_argument("degenerate planar field parent");
    std::vector<Moment> fields(channels);
    for (std::size_t c = 0; c < channels; ++c) {
        Moment nodal;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Real u = value(rows[i], c);
            if (!std::isfinite(u)) throw std::invalid_argument("nonfinite planar P1 coefficient");
            nodal[i] = u;
        }
        auto& [constant, slope_x, slope_y] = fields[c];
        slope_x = ((nodal[1] - nodal[0]) * dy2 - (nodal[2] - nodal[0]) * dy1) / determinant;
        slope_y = (dx1 * (nodal[2] - nodal[0]) - dx2 * (nodal[1] - nodal[0])) / determinant;
        constant = nodal[0] - slope_x * x0 - slope_y * y0;
    }
    return fields;
}

// All ranks have the exact retained overlap records. Only each region's owner
// evaluates its coefficients, once per participating region. No callback is
// needed for material that left the domain or for a rank with no such parent.
FieldSums integrateOwnedFields(const Records& records, const PlanarMaterialComponentBalance& geometry,
                               const Layout& source, const Layout& target, const assembly::IMeshAccess& source_mesh,
                               const assembly::IMeshAccess& target_mesh, const PlanarMaterialTransferFields& fields)
{
    FieldSums sums;
    if (geometry.transfers.empty()) return sums;
    const auto integrate = [&](std::size_t side, const Layout& layout, const assembly::IMeshAccess& mesh,
                               const PlanarMaterialTransferFields::Value& value) {
        std::map<GlobalIndex, GlobalIndex> parents;
        mesh.forEachOwnedCell([&](GlobalIndex local) { parents.emplace(mesh.getCellGlobalId(local), local); });
        std::map<std::pair<GlobalIndex, std::uint64_t>, std::vector<Moment>> coefficients;
        for (const auto& [key, record] : records) {
            if (key.kind != Kind::Overlap) continue;
            const auto id = side == 0 ? std::pair{key.chart.parent, key.chart.region}
                                      : std::pair{key.target_parent, key.target_region};
            const auto owner = parents.find(id.first);
            if (owner == parents.end()) continue;
            auto [found, first] = coefficients.try_emplace(id);
            if (first) found->second = affineFields(mesh, owner->second, layout.ownerVolumeRows(id.first, id.second),
                                                     fields.channels, value);
            const ComponentPair pair{component(source, geometry.source_component_for_row, key.chart.parent, key.chart.region),
                                     component(target, geometry.target_component_for_row, key.target_parent, key.target_region)};
            auto& total = sums.try_emplace(pair, fields.channels).first->second;
            const auto& moment = side == 0 ? record.old : record.now;
            for (std::size_t c = 0; c < fields.channels; ++c)
                for (std::size_t i = 0; i < moment.size(); ++i)
                    total[c][side] += found->second[c][i] * moment[i];
        }
    };
    integrate(0, source, source_mesh, fields.source);
    integrate(1, target, target_mesh, fields.target);
    return sums;
}

Words packFieldSums(const FieldSums& sums)
{
    Words words;
    for (const auto& [ids, channels] : sums) {
        words.insert(words.end(), {static_cast<std::uint64_t>(ids.first), static_cast<std::uint64_t>(ids.second)});
        for (const auto& sides : channels)
            for (const auto& value : sides) interfaces::detail::appendPlanarRational(words, value);
    }
    return words;
}

FieldSums sumFields(std::span<const std::uint64_t> words, std::size_t channels)
{
    FieldSums sums;
    while (!words.empty()) {
        if (words.size() < 2) throw std::invalid_argument("invalid planar field integral record");
        const ComponentPair ids{static_cast<GlobalIndex>(words[0]), static_cast<GlobalIndex>(words[1])};
        words = words.subspan(2);
        auto& total = sums.try_emplace(ids, channels).first->second;
        for (auto& sides : total)
            for (auto& value : sides) value += interfaces::detail::readPlanarRational(words);
    }
    return sums;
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

PlanarMaterialFieldBalance measurePlanarMaterialFieldBalance(
    const Cut& accepted, const Layout& source, const Cut& arriving, const Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion, const assembly::IMeshAccess& source_mesh,
    const assembly::IMeshAccess& target_mesh, Real elapsed, const PlanarMaterialTransferFields& fields,
    const CollectiveCommunicator& comm)
{
    Words identity, words, departures;
    std::exception_ptr failure;
    try {
        if (!std::isfinite(fields.scale)) throw std::invalid_argument("nonfinite planar transfer field scale");
        if (comm.isParallel()) {
            identity.insert(identity.end(), {std::bit_cast<std::uint64_t>(elapsed), fields.channels,
                                             std::bit_cast<std::uint64_t>(fields.scale)});
            appendEpoch(identity, accepted, source);
            appendEpoch(identity, arriving, target);
        }
        words = pack(measureOwned(accepted, source, arriving, target, owned_motion, source_mesh,
                                  target_mesh, elapsed, comm, departures));
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component balance integrations");
    if (!collectiveCanonicalWordsAgree(identity, comm, "planar component balance parameters"))
        throw std::invalid_argument("planar component balance epochs, interval or field parameters differ between ranks");
    if (comm.isParallel()) {
        words = collectiveGatherWords(words, comm, "planar component balance ownership");
        departures = collectiveGatherWords(departures, comm, "planar component balance departure charts");
    }
    PlanarMaterialFieldBalance ledger;
    FieldSums sums;
    Words field_words;
    try {
        Builder::validateBalanceDepartures(accepted, source_mesh, departures);
        const auto records = unpack(words);
        ledger.geometry = combine(records, source, target);
        if (fields.channels) {
            sums = integrateOwnedFields(records, ledger.geometry, source, target, source_mesh, target_mesh, fields);
            if (comm.isParallel()) field_words = packFieldSums(sums);
        }
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component balance lineage");
    if (!fields.channels || ledger.geometry.transfers.empty()) return ledger;
    if (comm.isParallel()) field_words = collectiveGatherWords(field_words, comm, "planar field integral ownership");
    try {
        if (comm.isParallel()) sums = sumFields(field_words, fields.channels);
        const Rational scale(fields.scale);
        for (const auto& [ids, channels] : sums) {
            auto& values = ledger.integrals[ids];
            for (const auto& sides : channels)
                values.push_back({representable(sides[0] * scale), representable(sides[1] * scale)});
        }
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "planar component field integrals");
    return ledger;
}

PlanarMaterialComponentBalance measurePlanarMaterialComponentBalance(
    const Cut& accepted, const Layout& source, const Cut& arriving, const Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion, const assembly::IMeshAccess& source_mesh,
    const assembly::IMeshAccess& target_mesh, Real elapsed, const CollectiveCommunicator& comm)
{
    return measurePlanarMaterialFieldBalance(accepted, source, arriving, target, owned_motion,
                                            source_mesh, target_mesh, elapsed, {}, comm).geometry;
}
} // namespace svmp::FE::systems
