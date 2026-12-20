/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#ifndef SVMP_FE_SYSTEMS_PLANARMATERIALP1PROJECTION_H
#define SVMP_FE_SYSTEMS_PLANARMATERIALP1PROJECTION_H

#include "Dofs/PlanarMaterialP1Layout.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Systems/FieldStateRecords.h"
#include "Systems/PlanarMaterialP1Field.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace svmp::FE::backends
{
class BackendFactory;
} // namespace svmp::FE::backends

namespace svmp::FE::systems
{
/// An optional nonnegative weight of the source support at a point of a source
/// region's parent chart: (source parent global id, source region, point).
using PlanarMaterialSourceWeight =
    std::function<Real(GlobalIndex, std::uint64_t, const std::array<Real, 3>&)>;

/// Consistent L2 projection with old physical mass carried by the overlapping
/// material. Both layouts refer to the same fixed Triangle3 background. Source
/// region IDs belong to the accepted epoch. Target IDs belong to the arriving cut.
/// The optional nonnegative weight is evaluated in the source owner's chart,
/// on the receiving rank. Choose a quadrature order for the weight times two P1 factors.
///
/// Collective on the mesh communicator. Use the same collective source and
/// target layout builds on all ranks. Caller supplies identical, finite global
/// source coefficients on every rank; storage index is row * channels + channel.
/// The returned global target coefficients follow the same convention. Each
/// target cell owner contributes once. Dry owners participate in every phase.
///
/// Requires FE_ENABLE_EIGEN. The replicated sparse LDLT limits each global field
/// to 2^22 scalar entries and the combined owner records to 2^23 64-bit words.
/// A distributed implementation can route each assembled test row to target.owner(row)
/// and gather only the source rows referenced by the receiving overlaps.
[[nodiscard]] std::vector<Real> projectPlanarMaterialP1(
    const dofs::PlanarMaterialP1Layout& source, const dofs::PlanarMaterialP1Layout& target,
    const interfaces::PlanarMaterialCut& arriving, const assembly::IMeshAccess& mesh,
    std::span<const Real> accepted, std::size_t channels, int quadrature_order,
    const CollectiveCommunicator& comm = {}, const PlanarMaterialSourceWeight& weight = {});

/**
 * Collective on @p comm. The FE rows of the region's restricted fields on the
 * material layout @p layout of the cut @p cut: one entry per layout row, which
 * holds each field's components in the region's order (component c at the cell
 * vertex v is the cell DOF v + 3 c of the field's map). The fields use the
 * material maps bound in the system's cut context when the first field has
 * one, every field alike, else their background maps; @p require_restricted
 * requires the material maps. Every field other than the region's transport
 * field must be an algebraic endpoint field (systems::EndpointAlgebraicFields).
 * Each row comes from the owner of its anchor region, and every rank receives
 * all rows. Every rank throws with the region's texts (texts.slots) when a
 * check fails on a rank. Like the rest of the planar family it requires the
 * fixed Triangle3 background with componentwise P1 fields.
 */
[[nodiscard]] std::vector<std::vector<GlobalIndex>> planarMaterialRestrictedRows(
    const FESystem& system, const PlanarMaterialRegion& region, const dofs::PlanarMaterialP1Layout& layout,
    const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm, bool require_restricted);

/// The persistent identity of a row of a field outside a region's restricted
/// fields: the field id (the maximum word for the solver's trailing rows), its
/// least incident entity (a cell or face global id; the maximum word for a
/// global field or a trailing row), its basis slot or ordinal, and for an
/// interface field the two ordered vertex ids of the edge (else 0 and 0).
using PlanarMaterialBackgroundKey = std::array<std::uint64_t, 5>;
using PlanarMaterialBackgroundRows = std::map<PlanarMaterialBackgroundKey, GlobalIndex>;

/**
 * Collective on @p comm. The identity of every row of the system outside the
 * region's restricted fields. A volume field's row takes the least key of its
 * owned incident cells, an interface field's row the least key of its faces
 * with an owned parent; global fields and the solver's trailing rows are keyed
 * by ordinal. Interface fields must lie on two-vertex edges, the planar
 * family's restriction. Every rank throws with the region's texts when two rows
 * share a key or a row has no owned incidence.
 */
[[nodiscard]] PlanarMaterialBackgroundRows planarMaterialBackgroundRowKeys(const FESystem& system,
                                                                           const PlanarMaterialRegion& region,
                                                                           const CollectiveCommunicator& comm);

/**
 * The persistent identity of the rows of a history of the region's system on
 * the material support @p layout of @p cut, as a time-history packet takes it
 * (timestepping::writeTimeHistoryPacket, readTimeHistoryPacket):
 *  - restricted_fields: the region's fields in its order, each with whether it
 *    is an algebraic endpoint field: every field but the transport field;
 *  - support: one word, the digest of the cut's checkpoint words
 *    (packPlanarMaterialCheckpoint), after a check that the system is set up on
 *    a mesh access, @p layout is the cut's and the system's cut context holds
 *    the cut's trajectory domain (every rank throws when it fails on a rank,
 *    label texts.slots.support_label);
 *  - restricted_rows: each material row of @p layout under its key (vertex
 *    global id, anchor parent global id, anchor region index) with its FE rows
 *    on the material maps (planarMaterialRestrictedRows): each field's
 *    components in the region's order;
 *  - other_rows: every other row under its planarMaterialBackgroundRowKeys key,
 *    whose first word is the row's field id (the maximum word for a solver row).
 * The providers are collective and refer to the arguments, which must outlive
 * them. Like the rest of the planar family they require the fixed Triangle3
 * background with componentwise P1 fields and two-vertex interface edges.
 */
[[nodiscard]] PersistentRowIdentity planarMaterialHistoryRowIdentity(const FESystem& system,
                                                                     const PlanarMaterialRegion& region,
                                                                     const dofs::PlanarMaterialP1Layout& layout,
                                                                     const interfaces::PlanarMaterialCut& cut);

/// Which slot of a history holds the endpoint that a slot snapshot carries.
enum class PlanarMaterialSourceSlot : std::uint8_t {
    AcceptedEndpoint,  ///< after acceptance: previous slot 1, which also seeds the receiving current slot
    CandidateEndpoint  ///< in an attempt's final gate: the current slot already holds the endpoint
};

/// The clock of a history: its step index, time, step and previous step, and
/// its step intervals with the last accepted first (dt_history[0] == dt_prev).
struct PlanarMaterialHistoryClock {
    int step_index{0};
    double time{0.0};
    double dt{0.0};
    double dt_prev{0.0};
    std::vector<double> dt_history{};
};

/// The slots of one history as a slot snapshot reads them: the vectors in
/// timestepping::TimeHistory::forEachSlot order (the current state, the
/// previous states k = 1..clock.dt_history.size(), then the rate and the
/// second rate when `rates` is set) and the clock. FE/Systems reads no
/// TimeStepping type, so the holder of the history lists them.
struct PlanarMaterialHistorySlots {
    std::vector<const backends::GenericVector*> vectors{};
    bool rates{false};
    PlanarMaterialHistoryClock clock{};
};

/// The receiving history's slot vectors for the snapshot's clock and rate flag,
/// allocated by the history's holder, in timestepping::TimeHistory::forEachSlot order.
using PlanarMaterialSlotAllocation =
    std::function<std::vector<backends::GenericVector*>(const PlanarMaterialHistoryClock&, bool rates)>;

/**
 * The material-row values of every slot of a history on a source support, with
 * the other fields' slots by row identity and the history's clock, captured by
 * capturePlanarMaterialSlots. The same on every rank.
 */
class PlanarMaterialSlotSnapshot
{
  public:
    /// Component @p component of the region's restricted field @p field_index
    /// (its place in the region's list) at material row @p row of the source
    /// slot. Throws std::out_of_range (texts.slots.slot_index) for no such
    /// field, row or component.
    [[nodiscard]] Real value(std::size_t field_index, GlobalIndex row, LocalIndex component) const;

    /// Its carried rate; std::nullopt when the history has no rates or the
    /// field is an algebraic endpoint field. Throws as value().
    [[nodiscard]] std::optional<Real> rate(std::size_t field_index, GlobalIndex row, LocalIndex component) const;

  private:
    struct Data;
    explicit PlanarMaterialSlotSnapshot(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

    std::shared_ptr<const Data> data_;

    friend PlanarMaterialSlotSnapshot capturePlanarMaterialSlots(
        const FESystem&, const PlanarMaterialHistorySlots&, const PlanarMaterialRegion&,
        const dofs::PlanarMaterialP1Layout&, const interfaces::PlanarMaterialCut&, PlanarMaterialSourceSlot);
    friend void restorePlanarMaterialSlots(const PlanarMaterialSlotSnapshot&, const dofs::PlanarMaterialP1Layout&,
                                           const dofs::PlanarMaterialP1Layout&, const interfaces::PlanarMaterialCut&,
                                           const FESystem&, const backends::BackendFactory&,
                                           const PlanarMaterialSlotAllocation&, int,
                                           const PlanarMaterialSourceWeight&);
};

/**
 * Collective on the system's communicator. Capture every slot of a history of
 * the region's system before its DOF layout is replaced: the restricted fields'
 * values on the material rows of @p source_layout (planarMaterialRestrictedRows;
 * material or nodal maps), slot after slot, and, when the history has rates,
 * the rate of each restricted field that is not an algebraic endpoint field;
 * the other fields' whole slots with their row identities
 * (planarMaterialBackgroundRowKeys); and the clock. The material values of the
 * current slot are taken from @p source_slot: previous slot 1 for an accepted
 * endpoint (it seeds a new iterate), the current slot for a candidate
 * endpoint. Requires at least two previous slots, the rate and the second rate
 * together, the system's size for every slot, and a valid clock. The fields,
 * depth, clock, size, the cut's trajectory digest, the source slot, the field
 * names and the source layout must agree across ranks. Every rank throws with
 * the region's texts when a check fails on a rank.
 */
[[nodiscard]] PlanarMaterialSlotSnapshot capturePlanarMaterialSlots(
    const FESystem& system, const PlanarMaterialHistorySlots& history, const PlanarMaterialRegion& region,
    const dofs::PlanarMaterialP1Layout& source_layout, const interfaces::PlanarMaterialCut& source_cut,
    PlanarMaterialSourceSlot source_slot = PlanarMaterialSourceSlot::AcceptedEndpoint);

/**
 * Collective on the receiving system's communicator. Carry a snapshot to the
 * support @p target_layout of the arriving cut, prepared in the receiving
 * system (the source's fixed background, field ids and communicator): every
 * material slot value and carried rate by consistent L2 projection from
 * @p source_layout (projectPlanarMaterialP1, with the optional source weight),
 * the other fields' slots by row identity, and zero on the second rate's
 * material rows. Every rank must select the same snapshot and source layout.
 * After the checks and the projection, @p allocate receives the snapshot's
 * clock and rate flag inside a collective phase and returns the receiving
 * slots, one per captured slot, which are then written. The receiving factory
 * must create vectors on the system's communicator.
 */
void restorePlanarMaterialSlots(const PlanarMaterialSlotSnapshot& snapshot,
                                const dofs::PlanarMaterialP1Layout& source_layout,
                                const dofs::PlanarMaterialP1Layout& target_layout,
                                const interfaces::PlanarMaterialCut& arriving, const FESystem& receiving_system,
                                const backends::BackendFactory& receiving_factory,
                                const PlanarMaterialSlotAllocation& allocate, int quadrature_order,
                                const PlanarMaterialSourceWeight& weight = {});
} // namespace svmp::FE::systems
#endif
