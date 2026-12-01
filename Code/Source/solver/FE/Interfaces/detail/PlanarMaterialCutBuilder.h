/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_INTERFACES_DETAIL_PLANARMATERIALCUTBUILDER_H
#define SVMP_FE_INTERFACES_DETAIL_PLANARMATERIALCUTBUILDER_H

#include "Interfaces/PlanarMaterialCut.h"
#include <bit>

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

struct PlanarMaterialCutBuilder {
    /// Unsigned sum of per-record hashes, composable across disjoint source owners.
    static std::uint64_t sourceDigest(std::span<const PlanarMaterialTriangle> owned);
    static PlanarMaterialCut build(CutInterfaceDomainRequest request, const assembly::IMeshAccess& mesh,
                                   std::span<const PlanarMaterialTriangle> visible, std::uint64_t source_digest);
};

} // namespace svmp::FE::interfaces::detail

#endif
