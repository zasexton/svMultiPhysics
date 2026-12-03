/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"

#include "FE/Assembly/CutFieldDofMaps.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Basis/BasisFunction.h"
#include "FE/Dofs/DofHandler.h"
#include "FE/Spaces/FunctionSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "FE/Assembly/MeshAccess.h"
#include "Mesh/Core/InterfaceMesh.h"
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
using FlowRows = std::array<GlobalIndex, 3>;
constexpr FlowRows invalid_rows{INVALID_GLOBAL_INDEX, INVALID_GLOBAL_INDEX, INVALID_GLOBAL_INDEX};

// Field ID, first incident entity, and local basis slot. For an interface
// edge, also retain its ordered global vertices to validate the basis chart.
// A global field or solver-owned trailing row uses its ordinal in the block.
using BackgroundKey = std::array<std::uint64_t, 5>;
using BackgroundRows = std::map<BackgroundKey, GlobalIndex>;
constexpr auto non_volume = std::numeric_limits<std::uint64_t>::max();

systems::CollectiveCommunicator communicator(const systems::FESystem& system)
{
#if FE_HAS_MPI
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Finalized(&finalized);
    if (initialized && !finalized && system.activeMpiCommunicator() != MPI_COMM_NULL)
        return systems::CollectiveCommunicator(system.activeMpiCommunicator());
#else
    (void)system;
#endif
    return {};
}

template <typename Work>
void collectivelyPrepare(const systems::CollectiveCommunicator& comm, std::string_view phase, Work&& work)
{
    std::exception_ptr failure;
    try {
        work();
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, phase);
}

const dofs::DofMap& flowCellMap(const systems::FESystem& system, FieldId field, int components)
{
    const auto& rec = system.fieldRecord(field);
    if (rec.source_kind != systems::FieldSourceKind::Unknown || rec.scope != systems::FieldScope::VolumeCell ||
        !rec.space || rec.space->element_type() != ElementType::Triangle3 ||
        rec.space->continuity() != Continuity::C0 || rec.space->polynomial_order() != 1 ||
        rec.space->value_dimension() != components || rec.components != components ||
        rec.space->dofs_per_element() != static_cast<std::size_t>(3 * components))
        throw std::invalid_argument("planar flow history requires component-wise Triangle3 P1 unknowns");
    return system.fieldDofHandler(field).getDofMap();
}

std::vector<FlowRows> materialRows(const systems::FESystem& system, FieldId velocity, FieldId pressure,
                                  const Layout& layout, const interfaces::PlanarMaterialCut& cut,
                                  const systems::CollectiveCommunicator& comm, bool require_restricted)
{
    std::vector<FlowRows> local, result;
    std::vector<std::uint64_t> owned;
    bool restricted = false;
    collectivelyPrepare(comm, "identify material flow history rows", [&] {
        if (!system.isSetup() || velocity == pressure)
            throw std::invalid_argument("planar flow history requires a prepared system and two fields");
        const auto* endpoints = system.findAttachment<timestepping::GeneralizedAlphaEndpointFields>();
        if (!endpoints || !endpoints->algebraic_fields.contains(pressure))
            throw std::invalid_argument("planar flow history requires pressure declared as an endpoint field");
        const auto& u = flowCellMap(system, velocity, 2);
        const auto& p = flowCellMap(system, pressure, 1);
        const auto* context = system.cutIntegrationContext();
        const auto* maps = context ? context->fieldDofMaps().get() : nullptr;
        restricted = maps && maps->contains(&u);
        if (restricted != (maps && maps->contains(&p)) || (require_restricted && !restricted) ||
            (restricted && (p.getNumDofs() != layout.numRows() || u.getNumDofs() % 2 != 0 ||
                            u.getNumDofs() / 2 != layout.numRows())))
            throw std::invalid_argument("planar flow history fields do not share the required material support");

        const auto& mesh = system.meshAccess();
        const auto u_offset = system.fieldDofOffset(velocity);
        const auto p_offset = system.fieldDofOffset(pressure);
        local.assign(static_cast<std::size_t>(layout.numRows()), invalid_rows);
        result = local;
        for (const auto& region : cut.domain.volumeRegions()) {
            if (region.side != geometry::CutIntegrationSide::Negative || !region.active() ||
                region.owner_rank != comm.rank())
                continue;
            const auto cell = region.parent_cell;
            const auto parent = region.parent_cell_global_id;
            if (cell < 0 || cell >= mesh.numCells() || mesh.getCellGlobalId(cell) != parent ||
                mesh.getCellOwnerRank(cell) != comm.rank())
                throw std::invalid_argument("planar flow history region does not match its owned parent");
            const auto& rows = layout.ownerVolumeRows(parent, region.stable_id);
            const auto u_dofs = (restricted ? maps->select(&u, region.stable_id) : &u)->getCellDofs(cell);
            const auto p_dofs = (restricted ? maps->select(&p, region.stable_id) : &p)->getCellDofs(cell);
            if (u_dofs.size() != 6u || p_dofs.size() != 3u)
                throw std::invalid_argument("planar flow history region has an invalid P1 cell map");
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto row = rows[i];
                const FlowRows fe{u_offset + u_dofs[i], u_offset + u_dofs[i + 3], p_offset + p_dofs[i]};
                auto& entry = local.at(static_cast<std::size_t>(row));
                if (entry != invalid_rows && entry != fe)
                    throw std::invalid_argument("inconsistent FE coefficients for a shared material support");
                entry = fe;
                const auto& key = layout.key(row);
                if (key.anchor_parent_global_id == parent && key.anchor_region_index == region.local_region_index) {
                    if (layout.owner(row) != comm.rank())
                        throw std::invalid_argument("material history anchor does not match its canonical owner");
                    owned.push_back(static_cast<std::uint64_t>(row));
                    for (const auto coefficient : fe)
                        owned.push_back(static_cast<std::uint64_t>(coefficient));
                }
            }
        }
    });
    const auto records = systems::collectiveGatherWords(owned, comm, "material flow history rows");
    collectivelyPrepare(comm, "validate material flow history rows", [&] {
        const auto n = static_cast<std::uint64_t>(system.dofHandler().getNumDofs());
        if (records.size() % 4u != 0)
            throw std::invalid_argument("incomplete material flow history row record");
        for (std::size_t i = 0; i < records.size(); i += 4) {
            auto& row = result.at(records[i]);
            if (row != invalid_rows || records[i + 1] >= n || records[i + 2] >= n || records[i + 3] >= n)
                throw std::invalid_argument("invalid or repeated material flow history owner row");
            row = {static_cast<GlobalIndex>(records[i + 1]), static_cast<GlobalIndex>(records[i + 2]),
                   static_cast<GlobalIndex>(records[i + 3])};
        }
        std::vector<bool> used;
        if (restricted)
            used.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < result.size(); ++i) {
            if (result[i] == invalid_rows || (local[i] != invalid_rows && local[i] != result[i]))
                throw std::invalid_argument("missing or inconsistent material flow history owner row");
            if (restricted) {
                for (const auto row : result[i]) {
                    if (used[row])
                        throw std::invalid_argument("restricted material supports alias an FE row");
                    used[row] = true;
                }
            }
        }
    });
    return result;
}

BackgroundRows unchangedRows(const systems::FESystem& system, FieldId velocity, FieldId pressure,
                              const systems::CollectiveCommunicator& comm)
{
    std::vector<std::uint64_t> local;
    std::vector<std::optional<BackgroundKey>> keys;
    GlobalIndex expected = 0;
    collectivelyPrepare(comm, "identify unchanged flow history rows", [&] {
        const auto& fields = system.fieldMap();
        const auto n = system.dofHandler().getNumDofs();
        const auto& mesh = system.meshAccess();
        keys.resize(static_cast<std::size_t>(n));
        for (std::size_t f = 0; f < fields.numFields(); ++f) {
            const auto field = system.findFieldByName(fields.getField(f).name);
            if (field == velocity || field == pressure)
                continue;
            const auto [first, last] = fields.getFieldDofRange(f);
            expected += last - first;
            const auto& record = system.fieldRecord(field);
            if (record.scope == systems::FieldScope::Global) {
                for (auto row = first; row < last; ++row)
                    keys.at(row) = BackgroundKey{static_cast<std::uint64_t>(field), non_volume,
                                                 static_cast<std::uint64_t>(row - first)};
                continue;
            }

            const auto& handler = system.fieldDofHandler(field);
            const auto recordIncidence = [&](GlobalIndex cell, std::uint64_t entity,
                                             std::uint64_t v0 = 0, std::uint64_t v1 = 0) {
                const auto dofs = handler.getCellDofs(cell);
                for (std::size_t i = 0; i < dofs.size(); ++i) {
                    const auto row = fields.fieldToGlobal(f, dofs[i]);
                    auto& key = keys.at(row);
                    const BackgroundKey incident{static_cast<std::uint64_t>(field), entity, i, v0, v1};
                    if (!key || incident < *key)
                        key = incident;
                }
            };
            if (record.scope == systems::FieldScope::VolumeCell) {
                mesh.forEachOwnedCell([&](GlobalIndex cell) {
                    recordIncidence(cell, static_cast<std::uint64_t>(mesh.getCellGlobalId(cell)));
                });
                continue;
            }

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
            const auto& interface = system.interfaceMesh(record.interface_marker);
            if (static_cast<GlobalIndex>(interface.n_faces()) != handler.getDofMap().getNumCells())
                throw std::invalid_argument("unchanged interface history has an invalid face DOF map");
            for (std::size_t face_index = 0; face_index < interface.n_faces(); ++face_index) {
                const auto face = static_cast<svmp::index_t>(face_index);
                const auto minus = interface.volume_cell_minus(face);
                const auto parent = minus != svmp::INVALID_INDEX ? minus : interface.volume_cell_plus(face);
                if (parent < 0 || parent >= mesh.numCells())
                    throw std::invalid_argument("unchanged interface history has no incident parent");
                if (mesh.getCellOwnerRank(parent) != comm.rank())
                    continue;
                const auto [vertices, count] = interface.face_vertices_span(face);
                if (count != 2)
                    throw std::invalid_argument("planar flow history requires a fixed edge interface");
                recordIncidence(face, static_cast<std::uint64_t>(interface.face_gids()[face_index]),
                                static_cast<std::uint64_t>(interface.vertex_gids().at(vertices[0])),
                                static_cast<std::uint64_t>(interface.vertex_gids().at(vertices[1])));
            }
#else
            throw std::invalid_argument("unchanged interface history requires native mesh support");
#endif
        }
        expected += n - fields.totalDofs();
        for (auto row = fields.totalDofs(); row < n; ++row)
            keys.at(row) = BackgroundKey{non_volume, non_volume,
                                         static_cast<std::uint64_t>(row - fields.totalDofs())};
        for (std::size_t row = 0; row < keys.size(); ++row) {
            if (!keys[row])
                continue;
            local.push_back(row);
            local.insert(local.end(), keys[row]->begin(), keys[row]->end());
        }
    });

    const auto records = systems::collectiveGatherWords(local, comm, "unchanged flow history rows");
    BackgroundRows unchanged;
    collectivelyPrepare(comm, "validate unchanged flow history rows", [&] {
        keys.assign(keys.size(), std::nullopt);
        constexpr auto record_size = 1 + std::tuple_size_v<BackgroundKey>;
        if (records.size() % record_size != 0)
            throw std::invalid_argument("incomplete unchanged flow history row record");
        for (std::size_t i = 0; i < records.size(); i += record_size) {
            auto& key = keys.at(records[i]);
            BackgroundKey incident{};
            std::copy_n(records.data() + i + 1, incident.size(), incident.begin());
            if (!key || incident < *key)
                key = incident;
        }
        for (std::size_t row = 0; row < keys.size(); ++row)
            if (keys[row] && !unchanged.emplace(*keys[row], static_cast<GlobalIndex>(row)).second)
                throw std::invalid_argument("two unchanged flow history rows use the same basis slot");
        if (unchanged.size() != static_cast<std::size_t>(expected))
            throw std::invalid_argument("an unchanged flow history row has no owned cell incidence");
    });
    return unchanged;
}

std::vector<Real> readVector(const backends::GenericVector& vector, const systems::CollectiveCommunicator& comm)
{
    systems::SystemStateView state;
    state.u_vector = &vector;
    return systems::captureFeOrderedVectorCollectively(state, comm);
}

void requireReceivingCommunicator(const backends::BackendFactory& factory,
                                  const systems::CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Finalized(&finalized);
    if (initialized && !finalized) {
        int relation = MPI_UNEQUAL;
        const auto backend = factory.vectorCommunicator();
        if (backend != MPI_COMM_NULL)
            MPI_Comm_compare(comm.native(), backend, &relation);
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
            throw std::invalid_argument("receiving flow vectors and FE system require the same communicator");
    }
#else
    (void)factory;
    (void)comm;
#endif
}

using Words = std::vector<std::uint64_t>;
// V1 stores the geometry and basis identity, clock and accepted intervals,
// then one physical-row-ordered payload per native vector, and a checksum.
constexpr std::uint64_t history_magic = 0x5356504d48495331ull; // SVPMHIS1

struct PacketLayout {
    Words identity;
    // Packet coefficient ordinal -> native FE row on the current system.
    std::vector<GlobalIndex> rows;
};

void appendString(Words& words, std::string_view text)
{
    words.push_back(text.size());
    for (const unsigned char character : text)
        words.push_back(character);
}

std::map<FieldId, std::size_t> appendFieldSchema(Words& words, const systems::FESystem& system,
                                                 FieldId velocity, FieldId pressure)
{
    const auto* endpoints = system.findAttachment<timestepping::GeneralizedAlphaEndpointFields>();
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
        appendString(words, field.name);
        appendString(words, field.participant_name.value_or(""));
        appendString(words, field.solver_block);
        const auto add = [&](auto value) { words.push_back(static_cast<std::uint64_t>(value)); };
        add(id == velocity);
        add(id == pressure);
        add(endpoints->algebraic_fields.contains(id));
        add(field.source_kind);
        add(field.scope);
        add(field.interface_marker);
        add(field.participant_domain_id.has_value());
        add(field.participant_domain_id.value_or(0));
        add(field.solver_role.value_or(systems::SolverRole::Primary));
        add(field.components);
        add(field.max_time_derivative_order);
        add(descriptor.component_dof_layout);
        add(descriptor.n_dofs);
        add(space.space_type());
        add(space.field_type());
        add(space.continuity());
        add(space.element_type());
        add(space.polynomial_order());
        add(space.value_dimension());
        add(space.dofs_per_element());
        add(space.is_variable_order());
        const auto& basis = space.element().basis();
        add(basis.basis_type());
        Words basis_key;
        const bool structured = basis.cache_identity_words(basis_key);
        add(structured);
        if (structured) {
            add(basis_key.size());
            words.insert(words.end(), basis_key.begin(), basis_key.end());
        } else {
            appendString(words, basis.cache_identity());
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
    collectivelyPrepare(comm, "identify accepted flow system and geometry", [&] {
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
    const auto material = materialRows(system, velocity, pressure, layout, cut, comm, true);
    const auto background = unchangedRows(system, velocity, pressure, comm);
    PacketLayout packet;
    collectivelyPrepare(comm, "identify physical rows of the native flow packet", [&] {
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
        BackgroundRows named;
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

template <typename History, typename Visit>
void forEachHistorySlot(History& history, Visit&& visit)
{
    visit(history.u());
    for (int i = 0; i < history.historyDepth(); ++i)
        visit(history.uPrevK(i + 1));
    if (history.hasUDotState()) visit(history.uDot());
    if (history.hasUDDotState()) visit(history.uDDot());
}

void requireReceivingHistoryLayout(timestepping::TimeHistory& history, std::size_t size,
                                   const systems::CollectiveCommunicator& comm)
{
    Words local_rows, communication;
    collectivelyPrepare(comm, "check receiving native flow vector layouts", [&] {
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
        forEachHistorySlot(history, [&](auto& vector) {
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
    collectivelyPrepare(comm, "check receiving native flow row coverage", [&] {
        std::vector<bool> seen(size);
        for (const auto row : owners) {
            if (seen[row])
                throw std::invalid_argument("native flow restart FE row has multiple backend owners");
            seen[row] = true;
        }
    });
}
} // namespace

struct PlanarMaterialFlowHistory::Data {
    FieldId velocity, pressure;
    std::string velocity_name, pressure_name;
    std::vector<std::uint64_t> metadata, source_layout;
    int step{};
    double time{}, dt{}, dt_prev{};
    std::vector<double> dt_history;
    std::vector<Real> coefficients;
    BackgroundRows unchanged;
    std::vector<std::vector<Real>> solutions;
    std::vector<Real> rate, acceleration;
    bool has_rate{false};

    [[nodiscard]] std::size_t rateOffset() const { return 3 * solutions.size(); }
    [[nodiscard]] std::size_t channels() const { return rateOffset() + (has_rate ? 2 : 0); }

    [[nodiscard]] std::vector<std::uint64_t> receivingWords() const
    {
        auto words = metadata;
        words.insert(words.end(), source_layout.begin(), source_layout.end());
        const auto append = [&](Real value) { words.push_back(std::bit_cast<std::uint64_t>(value)); };
        words.push_back(coefficients.size());
        for (const auto value : coefficients)
            append(value);
        words.push_back(unchanged.size());
        for (const auto& [key, row] : unchanged) {
            words.insert(words.end(), key.begin(), key.end());
            for (const auto& slot : solutions)
                append(slot.at(row));
            if (has_rate) {
                append(rate.at(row));
                append(acceleration.at(row));
            }
        }
        return words;
    }

    [[nodiscard]] std::size_t velocityIndex(GlobalIndex row, LocalIndex component) const
    {
        if (row < 0 || static_cast<std::size_t>(row) >= coefficients.size() / channels() ||
            component >= 2)
            throw std::out_of_range("invalid material velocity row or component");
        return static_cast<std::size_t>(row) * channels() + component;
    }
};

Real PlanarMaterialFlowHistory::velocity(GlobalIndex row, LocalIndex component) const
{
    return data_->coefficients[data_->velocityIndex(row, component)];
}

Real PlanarMaterialFlowHistory::pressure(GlobalIndex row) const
{
    return data_->coefficients[data_->velocityIndex(row, 0) + 2];
}

std::optional<Real> PlanarMaterialFlowHistory::velocityRate(GlobalIndex row, LocalIndex component) const
{
    const auto i = data_->velocityIndex(row, component);
    if (!data_->has_rate)
        return std::nullopt;
    return data_->coefficients[i + data_->rateOffset()];
}

PlanarMaterialFlowHistory capturePlanarMaterialFlowHistory(
    const systems::FESystem& system, const timestepping::TimeHistory& history,
    FieldId velocity, FieldId pressure, const Layout& source_layout,
    const interfaces::PlanarMaterialCut& source_cut)
{
    return capturePlanarMaterialFlowHistory(system, history, velocity, pressure, source_layout, source_cut,
                                            PlanarMaterialFlowTimeLevel::Accepted);
}

PlanarMaterialFlowHistory capturePlanarMaterialFlowHistory(
    const systems::FESystem& system, const timestepping::TimeHistory& history,
    FieldId velocity, FieldId pressure, const Layout& source_layout,
    const interfaces::PlanarMaterialCut& source_cut, PlanarMaterialFlowTimeLevel level)
{
    const auto comm = communicator(system);
    std::shared_ptr<PlanarMaterialFlowHistory::Data> data;
    collectivelyPrepare(comm, "validate native flow history vector sizes", [&] {
        const auto n = system.dofHandler().getNumDofs();
        if (history.historyDepth() < 2 || history.u().size() != n ||
            history.hasUDotState() != history.hasUDDotState() ||
            (history.hasUDotState() && (history.uDot().size() != n || history.uDDot().size() != n)))
            throw std::invalid_argument("invalid native flow history vector sizes");
        for (int k = 1; k <= history.historyDepth(); ++k)
            if (history.uPrevK(k).size() != n)
                throw std::invalid_argument("invalid native flow history vector sizes");
    });
    collectivelyPrepare(comm, "capture native flow history metadata", [&] {
        const auto positive_or_unset = [](double dt) { return std::isfinite(dt) && dt >= 0; };
        const auto n = system.dofHandler().getNumDofs();
        if (history.stepIndex() < 0 || !std::isfinite(history.time()) || !positive_or_unset(history.dt()) ||
            !positive_or_unset(history.dtPrev()) || (history.stepIndex() > 0 && history.dtPrev() == 0) ||
            history.dtHistory()[0] != history.dtPrev() ||
            !std::all_of(history.dtHistory().begin(), history.dtHistory().end(), positive_or_unset))
            throw std::invalid_argument("invalid planar flow TimeHistory clock");
        data = std::make_shared<PlanarMaterialFlowHistory::Data>();
        data->velocity = velocity;
        data->pressure = pressure;
        data->velocity_name = system.fieldRecord(velocity).name;
        data->pressure_name = system.fieldRecord(pressure).name;
        data->source_layout = source_layout.canonicalVolumeWords();
        data->step = history.stepIndex();
        data->time = history.time();
        data->dt = history.dt();
        data->dt_prev = history.dtPrev();
        data->dt_history.assign(history.dtHistory().begin(), history.dtHistory().end());
        data->has_rate = history.hasUDotState();
        data->solutions.reserve(1u + static_cast<std::size_t>(history.historyDepth()));
        auto& metadata = data->metadata;
        metadata = {static_cast<std::uint64_t>(velocity), static_cast<std::uint64_t>(pressure),
                    static_cast<std::uint64_t>(history.historyDepth()), static_cast<std::uint64_t>(data->step),
                    static_cast<std::uint64_t>(data->has_rate), std::bit_cast<std::uint64_t>(data->time),
                    std::bit_cast<std::uint64_t>(data->dt), std::bit_cast<std::uint64_t>(data->dt_prev),
                    static_cast<std::uint64_t>(n), source_cut.trajectorySourceDigest(), static_cast<std::uint64_t>(level)};
        for (const double dt : data->dt_history)
            metadata.push_back(std::bit_cast<std::uint64_t>(dt));
        for (const auto* name : {&data->velocity_name, &data->pressure_name}) {
            metadata.push_back(name->size());
            for (const unsigned char character : *name)
                metadata.push_back(character);
        }
    });
    if (!systems::collectiveCanonicalWordsAgree(data->metadata, comm, "capture native flow history") ||
        !systems::collectiveCanonicalWordsAgree(data->source_layout, comm, "capture source flow layout"))
        throw std::invalid_argument("native flow history fields, source layout or clocks differ across ranks");

    const auto rows = materialRows(system, velocity, pressure, source_layout, source_cut, comm, false);
    data->unchanged = unchangedRows(system, velocity, pressure, comm);
    data->solutions.push_back(readVector(history.u(), comm));
    for (int k = 1; k <= history.historyDepth(); ++k)
        data->solutions.push_back(readVector(history.uPrevK(k), comm));
    if (data->has_rate) {
        data->rate = readVector(history.uDot(), comm);
        data->acceleration = readVector(history.uDDot(), comm);
    }
    collectivelyPrepare(comm, "capture accepted material flow coefficients", [&] {
        data->coefficients.reserve(rows.size() * data->channels());
        for (const auto& row : rows) {
            for (std::size_t k = 0; k < data->solutions.size(); ++k) {
                // The accepted source seeds a new iterate from u_n. At the
                // reversible endpoint gate u() already holds the new value.
                const auto slot = k == 0 && level == PlanarMaterialFlowTimeLevel::Accepted ? 1u : k;
                for (const auto coefficient : row)
                    data->coefficients.push_back(data->solutions[slot].at(coefficient));
            }
            if (data->has_rate) {
                data->coefficients.push_back(data->rate.at(row[0]));
                data->coefficients.push_back(data->rate.at(row[1]));
            }
        }
        if (!std::all_of(data->coefficients.begin(), data->coefficients.end(),
                         [](Real value) { return std::isfinite(value); }))
            throw std::invalid_argument("accepted material flow coefficients must be finite");
    });
    return PlanarMaterialFlowHistory(std::move(data));
}

timestepping::TimeHistory restorePlanarMaterialFlowHistory(
    const PlanarMaterialFlowHistory& captured, const Layout& source_layout, const Layout& target_layout,
    const interfaces::PlanarMaterialCut& arriving, const systems::FESystem& system,
    const backends::BackendFactory& factory, int quadrature_order,
    const systems::PlanarMaterialSourceDensity& density)
{
    const auto comm = communicator(system);
    std::vector<std::uint64_t> words;
    collectivelyPrepare(comm, "select accepted flow history", [&] {
        if (!captured.data_)
            throw std::invalid_argument("receiving flow history requires a captured source");
        const auto& source = *captured.data_;
        if (source_layout.canonicalVolumeWords() != source.source_layout)
            throw std::invalid_argument("source flow layout differs from the captured layout");
        if (system.fieldRecord(source.velocity).name != source.velocity_name ||
            system.fieldRecord(source.pressure).name != source.pressure_name)
            throw std::invalid_argument("receiving flow history changed the registered flow fields");
        if (comm.isParallel())
            words = source.receivingWords();
    });
    if (!systems::collectiveCanonicalWordsAgree(words, comm, "restore selected flow history"))
        throw std::invalid_argument("the selected accepted flow history differs across ranks");

    const auto& source = *captured.data_;
    const auto rows = materialRows(system, source.velocity, source.pressure, target_layout, arriving, comm, true);
    const auto unchanged = unchangedRows(system, source.velocity, source.pressure, comm);
    std::vector<std::pair<GlobalIndex, GlobalIndex>> copies;
    std::vector<Real> values;
    collectivelyPrepare(comm, "prepare receiving flow TimeHistory", [&] {
        if (comm.isParallel()) requireReceivingCommunicator(factory, comm);
        if (source.unchanged.size() != unchanged.size())
            throw std::invalid_argument("receiving flow history changed an unrelated FE field");
        copies.reserve(unchanged.size());
        for (const auto& [key, row] : unchanged)
            copies.emplace_back(row, source.unchanged.at(key));
        values.resize(static_cast<std::size_t>(system.dofHandler().getNumDofs()));
    });

    const auto projected = systems::projectPlanarMaterialP1(
        source_layout, target_layout, arriving, system.meshAccess(), source.coefficients,
        source.channels(), quadrature_order, comm, density);
    timestepping::TimeHistory receiving;
    collectivelyPrepare(comm, "allocate receiving flow TimeHistory", [&] {
        receiving = timestepping::TimeHistory::allocate(
            factory, system.dofHandler().getNumDofs(), static_cast<int>(source.dt_history.size()), source.has_rate);
        receiving.setTime(source.time);
        receiving.setStepIndex(source.step);
        receiving.setDt(source.dt);
        receiving.setDtHistory(source.dt_history);
        receiving.setPrevDt(source.dt_prev);
    });

    const auto write = [&](backends::GenericVector& vector, const std::vector<Real>& old,
                           std::size_t offset, std::size_t material_channels) {
        std::fill(values.begin(), values.end(), Real{0});
        for (const auto& [row, previous] : copies)
            values[row] = old.at(previous);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto first = i * source.channels() + offset;
            for (std::size_t c = 0; c < material_channels; ++c)
                values[rows[i][c]] = projected[first + c];
        }
        systems::assignFeOrderedVectorCollectively(vector, values, comm);
    };
    write(receiving.u(), source.solutions[0], 0, 3);
    for (int k = 1; k <= receiving.historyDepth(); ++k)
        write(receiving.uPrevK(k), source.solutions[k], 3 * static_cast<std::size_t>(k), 3);
    if (source.has_rate) {
        write(receiving.uDot(), source.rate, source.rateOffset(), 2);
        write(receiving.uDDot(), source.acceleration, 0, 0);
    }
    return receiving;
}

std::vector<std::uint64_t> packPlanarMaterialTimeHistory(
    const systems::FESystem& system, const timestepping::TimeHistory& history,
    FieldId velocity, FieldId pressure, const Layout& layout, const interfaces::PlanarMaterialCut& cut)
{
    const auto comm = communicator(system);
    auto packet = packetLayout(system, velocity, pressure, layout, cut, comm);
    auto words = std::move(packet.identity);
    collectivelyPrepare(comm, "prepare native flow restart slots", [&] {
        const auto depth = history.historyDepth();
        if (depth <= 0 || history.dtHistory().size() != static_cast<std::size_t>(depth) ||
            history.hasUDotState() != history.hasUDDotState())
            throw std::invalid_argument("invalid native flow restart history depth or rate allocation");
        forEachHistorySlot(history, [&](const auto& vector) {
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
    forEachHistorySlot(history, [&](const auto& vector) {
        const auto values = readVector(vector, comm);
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
    const auto comm = communicator(system);
    if (!systems::collectiveCanonicalWordsAgree(words, comm, "read native flow restart"))
        throw std::invalid_argument("native flow restart packets differ across ranks");
    collectivelyPrepare(comm, "check native flow restart packet", [&] {
        if (words.size() < 2 || words.front() != history_magic ||
            words.back() != systems::planarMaterialWordDigest(words.first(words.size() - 1)))
            throw std::invalid_argument("invalid native flow restart version or checksum");
        requireReceivingCommunicator(factory, comm);
    });
    const auto [first_backend, last_backend] =
        systems::collectiveMinMaxUint64(static_cast<std::uint64_t>(factory.backendKind()), comm);
    if (first_backend != last_backend)
        throw std::invalid_argument("native flow restart factories use different backends across ranks");
    const auto packet = packetLayout(system, velocity, pressure, layout, cut, comm);
    int step{};
    bool rates{};
    double time{}, dt{}, previous{};
    std::vector<double> intervals;
    std::vector<Real> values;
    std::span<const std::uint64_t> payload;
    collectivelyPrepare(comm, "validate native flow restart layout and slots", [&] {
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
    timestepping::TimeHistory history;
    collectivelyPrepare(comm, "allocate native flow restart vectors", [&] {
        history = timestepping::TimeHistory::allocate(factory, static_cast<GlobalIndex>(packet.rows.size()),
                                                       static_cast<int>(intervals.size()), rates);
        history.setStepIndex(step);
        history.setTime(time);
        history.setDt(dt);
        history.setPrevDt(previous);
        history.setDtHistory(intervals);
    });
    requireReceivingHistoryLayout(history, packet.rows.size(), comm);
    forEachHistorySlot(history, [&](auto& vector) {
        for (std::size_t i = 0; i < packet.rows.size(); ++i)
            values[packet.rows[i]] = std::bit_cast<Real>(payload[i]);
        payload = payload.subspan(packet.rows.size());
        systems::assignFeOrderedVectorCollectively(vector, values, comm);
    });
    return history;
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
