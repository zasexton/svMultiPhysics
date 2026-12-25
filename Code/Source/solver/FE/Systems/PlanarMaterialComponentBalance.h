/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALCOMPONENTBALANCE_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALCOMPONENTBALANCE_H

#include "Dofs/PlanarMaterialP1Layout.h"
#include "Interfaces/PlanarMaterialCut.h"

#include <functional>
#include <map>
#include <string_view>

namespace svmp::FE::systems
{
struct PlanarMaterialMoments {
    Real area{};
    std::array<Real, 2> first{}; // integrals of physical x and y
    bool operator==(const PlanarMaterialMoments&) const = default;
};

struct PlanarMaterialSourceBalance {
    PlanarMaterialMoments accepted;          // entire accepted wet component
    PlanarMaterialMoments departing, image; // all published charts before clipping
    PlanarMaterialMoments outside_departure, outside_image; // signed clipping residuals in each frame
    Real integrated_area_change{}; // time integral of the moving area rate on the full charts
    bool operator==(const PlanarMaterialSourceBalance&) const = default;
};

struct PlanarMaterialComponentTransfer {
    PlanarMaterialMoments departure, arrival; // only material landing in this target component
    Real integrated_area_change{}; // time integral on these same material labels
    bool operator==(const PlanarMaterialComponentTransfer&) const = default;
};

struct PlanarMaterialComponentBalance {
    // Each component is identified by its least scalar P1 row in the corresponding epoch.
    std::vector<GlobalIndex> source_component_for_row, target_component_for_row;
    std::map<GlobalIndex, PlanarMaterialSourceBalance> sources;
    std::map<GlobalIndex, PlanarMaterialMoments> targets; // independently integrated full arriving regions
    std::map<std::pair<GlobalIndex, GlobalIndex>, PlanarMaterialComponentTransfer> transfers;
    bool operator==(const PlanarMaterialComponentBalance&) const = default;
};

/// Owner P1 coefficients for any number of scalar channels on the two layouts.
struct PlanarMaterialTransferFields {
    std::size_t channels{};
    Real scale{1};
    using Value = std::function<Real(GlobalIndex row, std::size_t channel)>;
    Value source, target;
};

struct PlanarMaterialFieldBalance {
    // The interval [start_time, end_time] and the duration of its material map, which can
    // differ from end_time - start_time. Set by the interval overload; zero otherwise.
    Real start_time{}, end_time{}, map_elapsed{};
    PlanarMaterialComponentBalance geometry;
    // Each channel integrates its source and receiving field in the corresponding
    // physical area on the same retained material, in that order.
    std::map<std::pair<GlobalIndex, GlobalIndex>, std::vector<std::array<Real, 2>>> integrals;
};

/// The caller's texts of the interval overload of measurePlanarMaterialFieldBalance.
struct PlanarMaterialFieldBalanceTexts {
    std::string_view agreement;    ///< context of the rank agreement of the interval and scale words
    std::string_view inconsistent; ///< std::invalid_argument: the words differ between ranks or are invalid
};

/// Collective over the fixed planar Triangle3 mesh. Every rank receives the same ledger
/// using its two collective cuts/layouts and the motion registered on the arriving publisher.
/// Source and target can have different partitions of the same physical domain. Motion
/// names the accepted parent and region. Each physical departure triangle must belong
/// entirely to that region in its exact parent chart, or to the union of that region's
/// accepted sources, when the caller supplies them (the conforming sources the motion
/// departs from). Published interiors must be disjoint. The source coordinates must use the accepted owner's corner order or
/// the publisher's actual permutation of the same physical parent.
///
/// Components join across positive-length wet supports. A point contact leaves separate
/// keys. Row keys are epoch-local. Follow transfers across a split, merge or reordering.
///
/// Source and target measures integrate complete wet regions independently of the motion.
/// Departing and image integrate complete published charts. The differences between those
/// and the transfer columns describe geometric clipping in old and new physical measures.
/// Compare accepted with departing to diagnose unpublished source material or, for
/// representable departures, their representation change. Affine
/// spatial moments, area-rate integrals, sums and clipping differences use retained
/// rational geometry. Each public result is converted to Real after summation. A
/// nonzero result that overflows or rounds to zero fails collectively.
/// The caller supplies physical boundary flux, density, tolerances and acceptance.
[[nodiscard]] PlanarMaterialComponentBalance measurePlanarMaterialComponentBalance(
    const interfaces::PlanarMaterialCut& accepted, const dofs::PlanarMaterialP1Layout& source,
    const interfaces::PlanarMaterialCut& arriving, const dofs::PlanarMaterialP1Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion,
    const assembly::IMeshAccess& source_mesh, const assembly::IMeshAccess& target_mesh,
    Real elapsed, const CollectiveCommunicator& comm = {});

/// Compute the same geometric balance and integrate regional P1 fields on each
/// transfer. The affine fields and the supplied scale act on exact physical
/// moments before a completed component integral is rounded to Real. Only a
/// region's owner supplies that region's coefficients in its native row order.
/// accepted_sources are the caller's sources of the accepted cut that the departures
/// may lie in instead of the exact form; empty means the exact form only.
[[nodiscard]] PlanarMaterialFieldBalance measurePlanarMaterialFieldBalance(
    const interfaces::PlanarMaterialCut& accepted, const dofs::PlanarMaterialP1Layout& source,
    const interfaces::PlanarMaterialCut& arriving, const dofs::PlanarMaterialP1Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion,
    const assembly::IMeshAccess& source_mesh, const assembly::IMeshAccess& target_mesh,
    Real elapsed, const PlanarMaterialTransferFields& fields, const CollectiveCommunicator& comm = {},
    std::span<const interfaces::PlanarMaterialTriangle> accepted_sources = {});

/// The same balance of the interval [start, end], stamped with start, end and the
/// map duration elapsed. Every rank first agrees on the bits of start, end, elapsed
/// and fields.scale (texts.agreement names the disagreement report). The interval
/// must be finite and ordered and the scale finite and positive. Otherwise every
/// rank throws std::invalid_argument with texts.inconsistent before measuring.
[[nodiscard]] PlanarMaterialFieldBalance measurePlanarMaterialFieldBalance(
    const interfaces::PlanarMaterialCut& accepted, const dofs::PlanarMaterialP1Layout& source,
    const interfaces::PlanarMaterialCut& arriving, const dofs::PlanarMaterialP1Layout& target,
    std::span<const interfaces::PlanarMaterialTriangle> owned_motion,
    const assembly::IMeshAccess& source_mesh, const assembly::IMeshAccess& target_mesh,
    Real start, Real end, Real elapsed, const PlanarMaterialTransferFields& fields,
    const PlanarMaterialFieldBalanceTexts& texts, const CollectiveCommunicator& comm = {},
    std::span<const interfaces::PlanarMaterialTriangle> accepted_sources = {});
} // namespace svmp::FE::systems
#endif
