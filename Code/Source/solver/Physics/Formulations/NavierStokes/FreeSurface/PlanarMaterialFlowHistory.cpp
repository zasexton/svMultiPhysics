/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"

#include "FE/Assembly/CutFieldDofMaps.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Dofs/DofHandler.h"
#include "FE/Spaces/FunctionSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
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
#if FE_HAS_MPI
        if (comm.isParallel()) {
            int relationship = MPI_UNEQUAL;
            const auto backend_comm = factory.vectorCommunicator();
            if (backend_comm != MPI_COMM_NULL)
                MPI_Comm_compare(comm.native(), backend_comm, &relationship);
            if (relationship != MPI_IDENT && relationship != MPI_CONGRUENT)
                throw std::invalid_argument("receiving flow vectors and FE system require the same communicator");
        }
#endif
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

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
