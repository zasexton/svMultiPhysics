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

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace svmp::Physics::formulations::navier_stokes::free_surface
{
using namespace FE;

namespace
{
using Layout = dofs::PlanarMaterialP1Layout;
using FlowRows = std::array<GlobalIndex, 3>;
constexpr FlowRows invalid_rows{INVALID_GLOBAL_INDEX, INVALID_GLOBAL_INDEX, INVALID_GLOBAL_INDEX};

// An unchanged volume field's row is identified by its first incident parent
// and element basis slot. For global fields and solver-owned trailing rows,
// the ordinal identifies the corresponding row within that block.
using BackgroundKey = std::array<std::uint64_t, 3>;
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
            if (system.fieldRecord(field).scope != systems::FieldScope::VolumeCell) {
                for (auto row = first; row < last; ++row)
                    keys.at(row) = BackgroundKey{static_cast<std::uint64_t>(field), non_volume,
                                                 static_cast<std::uint64_t>(row - first)};
                continue;
            }
            const auto& handler = system.fieldDofHandler(field);
            mesh.forEachOwnedCell([&](GlobalIndex cell) {
                const auto dofs = handler.getCellDofs(cell);
                const auto parent = static_cast<std::uint64_t>(mesh.getCellGlobalId(cell));
                for (std::size_t i = 0; i < dofs.size(); ++i) {
                    const auto row = fields.fieldToGlobal(f, dofs[i]);
                    auto& key = keys.at(row);
                    const BackgroundKey incident{static_cast<std::uint64_t>(field), parent, i};
                    if (!key || incident < *key)
                        key = incident;
                }
            });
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
        if (records.size() % 4u != 0)
            throw std::invalid_argument("incomplete unchanged flow history row record");
        for (std::size_t i = 0; i < records.size(); i += 4) {
            auto& key = keys.at(records[i]);
            const BackgroundKey incident{records[i + 1], records[i + 2], records[i + 3]};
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
    int step{};
    double time{}, dt{}, dt_prev{};
    std::vector<double> dt_history;
    std::vector<Real> coefficients;
    BackgroundRows unchanged;
    std::vector<std::vector<Real>> solutions;
    std::vector<Real> rate, acceleration;
    bool has_rate{false};

    [[nodiscard]] std::size_t channels() const { return has_rate ? 5u : 3u; }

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

std::optional<Real> PlanarMaterialFlowHistory::velocityRate(GlobalIndex row, LocalIndex component) const
{
    const auto i = data_->velocityIndex(row, component);
    if (!data_->has_rate)
        return std::nullopt;
    return data_->coefficients[i + 3];
}

PlanarMaterialFlowHistory capturePlanarMaterialFlowHistory(
    const systems::FESystem& system, const timestepping::TimeHistory& history,
    FieldId velocity, FieldId pressure, const Layout& source_layout,
    const interfaces::PlanarMaterialCut& source_cut)
{
    const auto comm = communicator(system);
    std::shared_ptr<PlanarMaterialFlowHistory::Data> data;
    std::vector<std::uint64_t> metadata;
    collectivelyPrepare(comm, "capture native flow history metadata", [&] {
        const auto positive_or_unset = [](double dt) { return std::isfinite(dt) && dt >= 0; };
        const auto n = system.dofHandler().getNumDofs();
        if (history.historyDepth() < 2 || history.u().size() != n || history.stepIndex() < 0 ||
            !std::isfinite(history.time()) || !positive_or_unset(history.dt()) ||
            !positive_or_unset(history.dtPrev()) || (history.stepIndex() > 0 && history.dtPrev() == 0) ||
            history.dtHistory()[0] != history.dtPrev() ||
            !std::all_of(history.dtHistory().begin(), history.dtHistory().end(), positive_or_unset) ||
            history.hasUDotState() != history.hasUDDotState())
            throw std::invalid_argument("invalid planar flow TimeHistory layout or clock");
        data = std::make_shared<PlanarMaterialFlowHistory::Data>();
        data->velocity = velocity;
        data->pressure = pressure;
        data->step = history.stepIndex();
        data->time = history.time();
        data->dt = history.dt();
        data->dt_prev = history.dtPrev();
        data->dt_history.assign(history.dtHistory().begin(), history.dtHistory().end());
        data->has_rate = history.hasUDotState();
        data->solutions.reserve(1u + static_cast<std::size_t>(history.historyDepth()));
        metadata = {static_cast<std::uint64_t>(velocity), static_cast<std::uint64_t>(pressure),
                    static_cast<std::uint64_t>(history.historyDepth()), static_cast<std::uint64_t>(data->step),
                    static_cast<std::uint64_t>(data->has_rate), std::bit_cast<std::uint64_t>(data->time),
                    std::bit_cast<std::uint64_t>(data->dt), std::bit_cast<std::uint64_t>(data->dt_prev),
                    static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(source_layout.numRows())};
        for (const double dt : data->dt_history)
            metadata.push_back(std::bit_cast<std::uint64_t>(dt));
    });
    if (!systems::collectiveCanonicalWordsAgree(metadata, comm, "native flow history"))
        throw std::invalid_argument("native flow history fields, sizes or clocks differ across ranks");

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
        const auto& endpoint = data->solutions[1];
        for (const auto& row : rows) {
            for (const auto coefficient : row)
                data->coefficients.push_back(endpoint.at(coefficient));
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

    const auto write = [&](backends::GenericVector& vector, const std::vector<Real>& old, bool solution, bool rate) {
        std::fill(values.begin(), values.end(), Real{0});
        for (const auto& [row, previous] : copies)
            values[row] = old[previous];
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto first = i * source.channels();
            if (solution)
                for (std::size_t c = 0; c < rows[i].size(); ++c)
                    values[rows[i][c]] = projected[first + c];
            if (rate)
                for (std::size_t c = 0; c < 2; ++c)
                    values[rows[i][c]] = projected[first + 3 + c];
        }
        systems::assignFeOrderedVectorCollectively(vector, values, comm);
    };
    write(receiving.u(), source.solutions[0], true, false);
    for (int k = 1; k <= receiving.historyDepth(); ++k)
        write(receiving.uPrevK(k), source.solutions[k], true, false);
    if (source.has_rate) {
        write(receiving.uDot(), source.rate, false, true);
        write(receiving.uDDot(), source.acceleration, false, false);
    }
    return receiving;
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
