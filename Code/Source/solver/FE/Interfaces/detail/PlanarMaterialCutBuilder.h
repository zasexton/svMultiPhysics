/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_INTERFACES_DETAIL_PLANARMATERIALCUTBUILDER_H
#define SVMP_FE_INTERFACES_DETAIL_PLANARMATERIALCUTBUILDER_H

#include "Interfaces/PlanarMaterialCut.h"
#include "Core/WordDigest.h"
#include <bit>
#include <compare>
#include <map>
#include <optional>
#include <set>
#include <string>

namespace svmp::FE::interfaces::detail
{

// The transport packet and its digest cover exactly the same source record,
// including the retained exact chart when the rounded endpoints lose information.
template <class Emit>
void forEachSourceWord(const PlanarMaterialTriangle& t, Emit emit)
{
    emit(static_cast<std::uint64_t>(t.source_parent_global_id));
    emit(t.source_region);
    emit(static_cast<std::uint64_t>(t.source_simplex));
    for (const auto* chart : {&t.source_coordinates, &t.departure, &t.arrival})
        for (const auto& p : *chart)
            for (const auto x : p)
                emit(std::bit_cast<std::uint64_t>(x));
    for (const auto edge : t.interface_edges)
        emit(edge);
    emit(static_cast<std::uint64_t>(t.source_chart_words.size()));
    for (const auto word : t.source_chart_words)
        emit(word);
}

using interfaces::PlanarMaterialSourceId;

inline PlanarMaterialSourceId sourceId(const PlanarMaterialTriangle& t)
{
    return {t.source_parent_global_id, t.source_region, t.source_simplex};
}

struct PlanarMaterialSourcePartition;
struct PlanarMaterialChartMeasures;
struct PlanarMaterialRegionMeasures;
struct PlanarMaterialOverlapMeasures;

struct PlanarMaterialCutBuilder {
    using SourceSignatures = std::map<PlanarMaterialSourceId, std::uint64_t>;
    using ExteriorEdges = std::set<std::pair<GlobalIndex, GlobalIndex>>;
    using UnnumberedExterior = std::set<std::pair<GlobalIndex, LocalIndex>>;
    using RegionalIndices = std::function<std::array<GlobalIndex, 3>(GlobalIndex, std::uint64_t)>;
    /// Prepare compact owner charts and serialize knots on the partition rim.
    static std::shared_ptr<PlanarMaterialSourcePartition> prepareConformingSources(
        const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh, std::vector<std::uint64_t>& rim_words);
    /// Does an owned partial region contain multiple clipped source polygons?
    static bool hasSourceInteriorSeams(const PlanarMaterialCut& cut);
    /// Fractions of original triangles, grouped by publishing rank for the return exchange.
    static std::vector<std::uint64_t> sourceCoverageWords(const PlanarMaterialCut& cut, std::span<int> counts);
    static bool ownedSourcesFullyCovered(const PlanarMaterialCut& cut, std::span<const std::uint64_t> words);
    static std::shared_ptr<PlanarMaterialSourcePartition> prepareConformingSources(
        const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh, std::vector<std::uint64_t>& rim_words,
        bool all_sources_covered);
    /// One synchronized round of the facets kept exact on both sides. Reads the facet records of the
    /// gathered words; when some are new, represents again the owned parents on those facets and writes the
    /// next round's words. Returns false, leaving the partition final, when no gathered record is new.
    static bool representWithExactFacets(PlanarMaterialSourcePartition& partition,
        std::span<const std::uint64_t> gathered, std::vector<std::uint64_t>& rim_words);
    static std::vector<PlanarMaterialTriangle> conformingSources(
        PlanarMaterialSourcePartition& partition, std::span<const std::uint64_t> rim_words);
    /// Keep balance integrals and departure chart witnesses exact across owners.
    static PlanarMaterialChartMeasures chartMeasures(const PlanarMaterialTriangle& triangle, Real elapsed,
        std::span<const std::array<Real, 3>> publisher_corners, std::vector<std::uint64_t>& departure_words);
    static std::vector<PlanarMaterialRegionMeasures> ownedRegionMeasures(const PlanarMaterialCut& cut,
                                                                        const assembly::IMeshAccess& mesh);
    static std::vector<PlanarMaterialOverlapMeasures> ownedOverlapMeasures(const PlanarMaterialCut& cut);
    /// Each departure lies in its accepted region's exact form, or in the union of that region's
    /// accepted_sources (the representable form the motion departs from), and claims it once.
    static void validateBalanceDepartures(const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
                                         std::span<const std::uint64_t> departure_words,
                                         std::span<const PlanarMaterialTriangle> accepted_sources = {});
    /// Verify the mesh charts used to build this layout and return the signature
    /// of the wet owner charts for the existing layout ownership exchange.
    static std::vector<std::uint64_t> ownedContactTraces(const PlanarMaterialCut& cut,
        const PlanarMaterialContactEvidence& evidence, const assembly::IMeshAccess& mesh,
        const std::function<std::array<GlobalIndex,3>(GlobalIndex,std::uint64_t)>& rows);
    static std::uint64_t validateLayoutCharts(const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh);
    /// A pair of endpoints per owned, registered exposed fragment. Each endpoint is
    /// the caller's tag (local parent and exact facet mask) followed by its exact
    /// physical xy point. readBoundaryPoint consumes that point after exchange.
    static std::vector<std::uint64_t> ownedBoundaryEndpointWords(
        const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
        const std::function<std::uint64_t(MeshIndex, std::uint8_t)>& endpoint_tag);
    /// Bit i is set when the parent edge [i,(i+1)%3] is on the physical exterior.
    static std::uint8_t exteriorFacetMask(const PlanarMaterialCut& cut, MeshIndex parent);
    /// Check only charts with retained owner vertex incidences during sampling.
    static void validateVertexCharts(const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
                                     const RegionalIndices& layout_vertices);
    static std::shared_ptr<const void> producer(const PlanarMaterialCut& cut);
    /// Source-owner records for distributed transport, or the caller's supplied visible set.
    static const SourceSignatures& ownedSources(const PlanarMaterialCut& cut);
    static std::span<const std::uint64_t> ownedTrajectoryWords(const PlanarMaterialCut& cut,
                                                               const assembly::IMeshAccess& mesh,
                                                               const ExteriorEdges* exterior);
    /// Exact image of one published trajectory, used only for unequal caller-routed visibility.
    static void appendCallerRoutedArrival(const PlanarMaterialCut& cut, const PlanarMaterialSourceId& source,
                                          std::vector<std::uint64_t>& words);
    static void validateCallerRoutedVisibility(const PlanarMaterialCut& cut, std::span<const std::uint64_t> arrivals);
    /// Route each registered parent and numbered vertex to one checker by global ID.
    static std::vector<std::uint64_t> callerRoutedChartWords(const PlanarMaterialCut& cut, std::span<int> counts);
    static void validateCallerRoutedChartWords(std::span<const std::uint64_t> words);
    static std::uint64_t receivingParentDigest(const assembly::IMeshAccess& mesh, GlobalIndex cell);
    /// The cut was built for this receiving rank and communicator size.
    static bool matchesProducerPartition(const PlanarMaterialCut& cut, int rank, int size);
    /// Present only when the producer registered charts over all receiving owners.
    static std::optional<std::uint64_t> distributedMeshDigest(const PlanarMaterialCut& cut);
    /// One record per exact original vertex incident on a positive-area owner piece.
    /// Header words are parent, region, simplex, vertex and stencil length.
    /// The stencil encodes just the nonzero rational weights, sorted by global row.
    static std::vector<std::uint64_t> ownedVertexStencils(const PlanarMaterialCut& cut,
                                                         const RegionalIndices& rows, std::size_t word_limit);
    static void evaluateVertexStencil(std::span<const std::uint64_t> stencil, std::span<const Real> field,
                                      std::span<Real> sample);
    /// Accumulate the maximum and whether any exact velocity changed. Return false
    /// for an overflowing maximum or a folded map on this registered source.
    static bool correctVertexTrajectory(const PlanarMaterialTriangle& source,
        const std::array<std::span<const std::uint64_t>, 3>& stencils, std::span<const Real> field,
        Real elapsed, PlanarMaterialTriangle& next, Real& maximum_rate_change, bool& any_rate_change);
    /// Receiving-facet preimages for the given global (parent, region, simplex) triples.
    static std::vector<std::uint64_t> correctionFacets(const PlanarMaterialCut& cut,
                                                       std::span<const std::uint64_t> source_ids);
    /// Unsigned sum of per-record hashes, composable across disjoint source owners.
    static std::uint64_t sourceDigest(std::span<const PlanarMaterialTriangle> owned,
                                      SourceSignatures* signatures = nullptr);
    static PlanarMaterialCut build(CutInterfaceDomainRequest request, const assembly::IMeshAccess& mesh,
                                   std::span<const PlanarMaterialTriangle> visible, std::uint64_t source_digest,
                                   SourceSignatures owned_sources, std::span<const PlanarMaterialTriangle> owned,
                                   std::optional<std::uint64_t> distributed_mesh_digest, const ExteriorEdges* exterior = nullptr, const UnnumberedExterior* fallback = nullptr,
                                   std::span<const int> publishers = {});
};

} // namespace svmp::FE::interfaces::detail

#endif
