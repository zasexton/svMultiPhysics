/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Basis/BasisFunction.h"
#include "FE/Core/WordDigest.h"
#include "FE/Dofs/DofHandler.h"
#include "FE/Spaces/FunctionSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "FE/Systems/PlanarMaterialP1Projection.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/Systems/StageEndpointMap.h"
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "FE/Assembly/MeshAccess.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace svmp::Physics::formulations::navier_stokes::free_surface
{
using namespace FE;

namespace
{
using Layout = dofs::PlanarMaterialP1Layout;
// The two restricted fields of the packet's region, in the module's order
// (velocity, then pressure), with the module's texts.
systems::PlanarMaterialRegion restrictedFields(FieldId velocity, FieldId pressure)
{
    systems::PlanarMaterialRegion region;
    region.fields = {{velocity, 2}, {pressure, 1}};
    region.transport_field = velocity;
    region.texts = planarMaterialRegionTexts;
    return region;
}
constexpr auto non_volume = std::numeric_limits<std::uint64_t>::max();

using Words = std::vector<std::uint64_t>;
// V1 stores the geometry and basis identity, clock and accepted intervals,
// then one physical-row-ordered payload per native vector, and a checksum.
constexpr std::uint64_t history_magic = 0x5356504d48495331ull; // SVPMHIS1

struct PacketLayout {
    Words identity;
    // Packet coefficient ordinal -> native FE row on the current system.
    std::vector<GlobalIndex> rows;
};

std::map<FieldId, std::size_t> appendFieldSchema(Words& words, const systems::FESystem& system,
                                                 FieldId velocity, FieldId pressure)
{
    const auto* endpoints = system.findAttachment<systems::EndpointAlgebraicFields>();
    if (!endpoints || !endpoints->algebraic_fields.contains(pressure) || endpoints->algebraic_fields.contains(velocity))
        throw std::invalid_argument("material restart requires differential velocity and endpoint pressure");
    auto ids = system.unknownFieldIdsInDofMapOrder();
    std::sort(ids.begin(), ids.end(), [&](FieldId a, FieldId b) {
        return system.fieldRecord(a).name < system.fieldRecord(b).name;
    });
    words.push_back(ids.size());
    std::map<FieldId, std::size_t> ordinals;
    for (const auto id : ids) {
        ordinals.emplace(id, ordinals.size());
        const auto& field = system.fieldRecord(id);
        if (!field.space)
            throw std::invalid_argument("material restart field has no function space");
        const auto& map = system.fieldMap();
        const auto& descriptor = map.getField(map.getFieldIndex(field.name));
        const auto& space = *field.space;
        appendCanonicalString(words, field.name);
        appendCanonicalString(words, field.participant_name.value_or(""));
        appendCanonicalString(words, field.solver_block);
        appendCanonicalSignExtended(words, id == velocity);
        appendCanonicalSignExtended(words, id == pressure);
        appendCanonicalSignExtended(words, endpoints->algebraic_fields.contains(id));
        appendCanonicalSignExtended(words, field.source_kind);
        appendCanonicalSignExtended(words, field.scope);
        appendCanonicalSignExtended(words, field.interface_marker);
        appendCanonicalSignExtended(words, field.participant_domain_id.has_value());
        appendCanonicalSignExtended(words, field.participant_domain_id.value_or(0));
        appendCanonicalSignExtended(words, field.solver_role.value_or(systems::SolverRole::Primary));
        appendCanonicalSignExtended(words, field.components);
        appendCanonicalSignExtended(words, field.max_time_derivative_order);
        appendCanonicalSignExtended(words, descriptor.component_dof_layout);
        appendCanonicalSignExtended(words, descriptor.n_dofs);
        appendCanonicalSignExtended(words, space.space_type());
        appendCanonicalSignExtended(words, space.field_type());
        appendCanonicalSignExtended(words, space.continuity());
        appendCanonicalSignExtended(words, space.element_type());
        appendCanonicalSignExtended(words, space.polynomial_order());
        appendCanonicalSignExtended(words, space.value_dimension());
        appendCanonicalSignExtended(words, space.dofs_per_element());
        appendCanonicalSignExtended(words, space.is_variable_order());
        const auto& basis = space.element().basis();
        appendCanonicalSignExtended(words, basis.basis_type());
        Words basis_key;
        const bool structured = basis.cache_identity_words(basis_key);
        appendCanonicalSignExtended(words, structured);
        if (structured) {
            appendCanonicalSignExtended(words, basis_key.size());
            words.insert(words.end(), basis_key.begin(), basis_key.end());
        } else {
            appendCanonicalString(words, basis.cache_identity());
        }
    }
    return ordinals;
}

PacketLayout packetLayout(const systems::FESystem& system, FieldId velocity, FieldId pressure,
                          const Layout& layout, const interfaces::PlanarMaterialCut& cut,
                          const systems::CollectiveCommunicator& comm)
{
    std::uint64_t geometry = 0;
#if SVMP_FE_WITH_MESH
    const assembly::MeshAccess* mesh{};
    systems::runCollectivePreparation(comm, "identify accepted flow system and geometry", [&] {
        mesh = dynamic_cast<const assembly::MeshAccess*>(&system.meshAccess());
        const auto* context = system.cutIntegrationContext();
        if (!mesh || !system.isSetup() || !layout.matchesCut(cut) || !context ||
            std::none_of(context->levelSetGeometrySnapshots().begin(), context->levelSetGeometrySnapshots().end(),
                         [&](const auto& snapshot) { return snapshot && cut.matchesTrajectoryDomain(snapshot->interfaceDomain()); }))
            throw std::invalid_argument("material restart requires the system's accepted native cut and layout");
    });
    // The geometry packet already binds the complete fixed mesh (including dry
    // parents), domain, revisions and exact owner trajectories across repartition.
    geometry = systems::packPlanarMaterialCheckpoint(cut, *mesh, comm).back();
#else
    throw std::invalid_argument("material flow restart requires native mesh support");
#endif
    const auto region = restrictedFields(velocity, pressure);
    const auto material = systems::planarMaterialRestrictedRows(system, region, layout, cut, comm, true);
    const auto background = systems::planarMaterialBackgroundRowKeys(system, region, comm);
    PacketLayout packet;
    systems::runCollectivePreparation(comm, "identify physical rows of the native flow packet", [&] {
        const auto n = static_cast<std::size_t>(system.dofHandler().getNumDofs());
        auto& words = packet.identity;
        words = {history_magic, geometry, n};
        const auto ordinals = appendFieldSchema(words, system, velocity, pressure);
        std::vector<bool> used(n);
        packet.rows.reserve(n);
        const auto append_row = [&](GlobalIndex row) {
            if (row < 0 || static_cast<std::size_t>(row) >= n || used[row])
                throw std::invalid_argument("material restart has a repeated or out-of-range native row");
            used[row] = true;
            packet.rows.push_back(row);
        };
        // Material rows are ordered by (global vertex, anchor parent, region).
        // Each carries velocity-x, velocity-y, pressure in that order.
        words.push_back(material.size());
        for (std::size_t i = 0; i < material.size(); ++i) {
            const auto& key = layout.key(i);
            words.push_back(static_cast<std::uint64_t>(key.vertex_global_id));
            words.push_back(static_cast<std::uint64_t>(key.anchor_parent_global_id));
            words.push_back(key.anchor_region_index);
            for (const auto row : material[i])
                append_row(row);
        }
        systems::PlanarMaterialBackgroundRows named;
        for (const auto& [key, row] : background) {
            auto physical = key;
            if (key[0] != non_volume)
                physical[0] = ordinals.at(static_cast<FieldId>(key[0]));
            named.emplace(physical, row);
        }
        words.push_back(named.size());
        for (const auto& [key, row] : named) {
            words.insert(words.end(), key.begin(), key.end());
            append_row(row);
        }
        if (packet.rows.size() != n)
            throw std::invalid_argument("material restart does not identify every native vector row");
    });
    return packet;
}

void validatePacketClock(int step, double time, double dt, double previous, std::span<const double> intervals)
{
    const auto interval = [](double value) { return value >= 0 && std::isfinite(value); };
    if (step < 0 || !std::isfinite(time) || !interval(dt) || !interval(previous) || intervals.empty() ||
        !std::all_of(intervals.begin(), intervals.end(), interval) ||
        (intervals.front() > 0 && intervals.front() != previous))
        throw std::invalid_argument("invalid native flow restart clock");
}

void requireReceivingHistoryLayout(timestepping::TimeHistory& history, std::size_t size,
                                   const systems::CollectiveCommunicator& comm)
{
    Words local_rows, communication;
    systems::runCollectivePreparation(comm, "check receiving native flow vector layouts", [&] {
        const auto& current = std::as_const(history).u();
        const auto owned = current.ownedGlobalRows();
        const auto local_size = current.localSpan().size();
        local_rows.reserve(owned.size());
        for (const auto row : owned) {
            if (row < 0 || static_cast<std::uint64_t>(row) >= size ||
                (!local_rows.empty() && static_cast<std::uint64_t>(row) <= local_rows.back()))
                throw std::invalid_argument("native flow restart requires ordered, unique, in-range owned rows");
            local_rows.push_back(static_cast<std::uint64_t>(row));
        }
        // Native time stepping copies local entries between slots on the same layout.
        history.forEachSlot([&](timestepping::TimeHistorySlot, backends::GenericVector& vector) {
            if (vector.size() != static_cast<GlobalIndex>(size) || std::as_const(vector).localSpan().size() != local_size ||
                (&vector != &current && vector.ownedGlobalRows() != owned))
                throw std::invalid_argument("native flow restart vectors have incompatible local layouts");
            const bool has_view = static_cast<bool>(vector.createAssemblyView());
            if (!has_view && local_size != size)
                throw std::invalid_argument("native flow restart requires a receiving assembly view or a complete local span");
            communication.push_back(static_cast<std::uint64_t>(vector.backendKind()));
            communication.push_back(has_view);
            communication.push_back(vector.ghostUpdateRequiresCollectiveParticipation());
        });
    });
    // Assembly finalization and halo exchanges must have matching participants,
    // including ranks whose backend owns no rows.
    if (!systems::collectiveCanonicalWordsAgree(communication, comm, "receiving native flow vector communication"))
        throw std::invalid_argument("native flow restart vectors disagree on backend communication");
    if (systems::collectiveSumSize(local_rows.size(), comm) != size)
        throw std::invalid_argument("native flow restart requires exactly one backend owner for every FE row");
    const auto owners = systems::collectiveGatherWords(local_rows, comm, "receiving native flow vector ownership");
    systems::runCollectivePreparation(comm, "check receiving native flow row coverage", [&] {
        std::vector<bool> seen(size);
        for (const auto row : owners) {
            if (seen[row])
                throw std::invalid_argument("native flow restart FE row has multiple backend owners");
            seen[row] = true;
        }
    });
}
} // namespace

std::vector<std::uint64_t> packPlanarMaterialTimeHistory(
    const systems::FESystem& system, const timestepping::TimeHistory& history,
    FieldId velocity, FieldId pressure, const Layout& layout, const interfaces::PlanarMaterialCut& cut)
{
    const auto comm = systems::activeCollectiveCommunicator(system);
    auto packet = packetLayout(system, velocity, pressure, layout, cut, comm);
    auto words = std::move(packet.identity);
    systems::runCollectivePreparation(comm, "prepare native flow restart slots", [&] {
        const auto depth = history.historyDepth();
        if (depth <= 0 || history.dtHistory().size() != static_cast<std::size_t>(depth) ||
            history.hasUDotState() != history.hasUDDotState())
            throw std::invalid_argument("invalid native flow restart history depth or rate allocation");
        history.forEachSlot([&](timestepping::TimeHistorySlot, const backends::GenericVector& vector) {
            if (vector.size() != static_cast<GlobalIndex>(packet.rows.size()))
                throw std::invalid_argument("native flow restart slot has the wrong vector size");
        });
        validatePacketClock(history.stepIndex(), history.time(), history.dt(), history.dtPrev(), history.dtHistory());
        words.push_back(static_cast<std::uint64_t>(depth));
        words.push_back(history.hasUDotState());
        words.push_back(static_cast<std::uint64_t>(history.stepIndex()));
        for (const auto value : {history.time(), history.dt(), history.dtPrev()})
            words.push_back(std::bit_cast<std::uint64_t>(value));
        for (const auto value : history.dtHistory())
            words.push_back(std::bit_cast<std::uint64_t>(value));
        const auto slots = 1u + static_cast<std::size_t>(depth) + (history.hasUDotState() ? 2u : 0u);
        if (words.size() == words.max_size() || packet.rows.size() > (words.max_size() - words.size() - 1) / slots)
            throw std::length_error("native flow restart packet is too large");
        words.reserve(words.size() + slots * packet.rows.size() + 1);
    });
    // Agree on the clock and slot schedule before entering a collective read
    // for each vector. Local coefficient values belong to their backend owners.
    if (!systems::collectiveCanonicalWordsAgree(words, comm, "pack native flow restart"))
        throw std::invalid_argument("native flow restart fields, support or clocks differ across ranks");
    history.forEachSlot([&](timestepping::TimeHistorySlot, const backends::GenericVector& vector) {
        const auto values = systems::captureFeOrderedVectorCollectively(systems::SystemStateView{.u_vector = &vector}, comm);
        for (const auto row : packet.rows)
            words.push_back(std::bit_cast<std::uint64_t>(values[row]));
    });
    words.push_back(systems::planarMaterialWordDigest(words));
    return words;
}

timestepping::TimeHistory restorePlanarMaterialTimeHistory(
    const systems::FESystem& system, const backends::BackendFactory& factory,
    FieldId velocity, FieldId pressure, const Layout& layout, const interfaces::PlanarMaterialCut& cut,
    std::span<const std::uint64_t> words)
{
    const auto comm = systems::activeCollectiveCommunicator(system);
    if (!systems::collectiveCanonicalWordsAgree(words, comm, "read native flow restart"))
        throw std::invalid_argument("native flow restart packets differ across ranks");
    systems::runCollectivePreparation(comm, "check native flow restart packet", [&] {
        if (words.size() < 2 || words.front() != history_magic ||
            words.back() != systems::planarMaterialWordDigest(words.first(words.size() - 1)))
            throw std::invalid_argument("invalid native flow restart version or checksum");
    });
    const auto packet = packetLayout(system, velocity, pressure, layout, cut, comm);
    int step{};
    bool rates{};
    double time{}, dt{}, previous{};
    std::vector<double> intervals;
    std::vector<Real> values;
    std::span<const std::uint64_t> payload;
    systems::runCollectivePreparation(comm, "validate native flow restart layout and slots", [&] {
        auto body = words.first(words.size() - 1);
        if (body.size() < packet.identity.size() || !std::equal(packet.identity.begin(), packet.identity.end(), body.begin()))
            throw std::invalid_argument("native flow restart belongs to a different geometry, field schema or basis");
        body = body.subspan(packet.identity.size());
        constexpr std::size_t clock_size = 6; // depth, rates, step, time, dt, dtPrev
        constexpr auto max_int = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        if (body.size() < clock_size || body[0] == 0 || body[0] > max_int || body[0] > body.size() - clock_size ||
            body[1] > 1 || body[2] > max_int)
            throw std::invalid_argument("invalid native flow restart clock header");
        const auto depth = static_cast<std::size_t>(body[0]);
        rates = body[1] != 0;
        step = static_cast<int>(body[2]);
        time = std::bit_cast<double>(body[3]);
        dt = std::bit_cast<double>(body[4]);
        previous = std::bit_cast<double>(body[5]);
        const auto slots = 1 + depth + (rates ? 2 : 0);
        payload = body.subspan(clock_size + depth);
        if (payload.size() % slots != 0 || payload.size() / slots != packet.rows.size())
            throw std::invalid_argument("native flow restart coefficient count differs from the receiving layout");
        intervals.reserve(depth);
        for (const auto word : body.subspan(clock_size, depth))
            intervals.push_back(std::bit_cast<double>(word));
        validatePacketClock(step, time, dt, previous, intervals);
        values.resize(packet.rows.size());
    });
    const auto size = static_cast<GlobalIndex>(packet.rows.size());
    const auto& allocator = factory.requireCompatibleVectorCreation(size, comm);
    timestepping::TimeHistory history;
    systems::runCollectivePreparation(comm, "allocate native flow restart vectors", [&] {
        history = timestepping::TimeHistory::allocate(allocator, size, static_cast<int>(intervals.size()), rates);
        history.setStepIndex(step);
        history.setTime(time);
        history.setDt(dt);
        history.setPrevDt(previous);
        history.setDtHistory(intervals);
    });
    requireReceivingHistoryLayout(history, packet.rows.size(), comm);
    history.forEachSlot([&](timestepping::TimeHistorySlot, backends::GenericVector& vector) {
        for (std::size_t i = 0; i < packet.rows.size(); ++i)
            values[packet.rows[i]] = std::bit_cast<Real>(payload[i]);
        payload = payload.subspan(packet.rows.size());
        systems::assignFeOrderedVectorCollectively(vector, values, comm);
    });
    return history;
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
