/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/CellLocalCondensation.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Core/FEException.h"
#include "Systems/SystemsExceptions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace systems {

CellLocalCondensation::CellLocalCondensation(std::vector<FieldId> fields,
                                             std::vector<std::pair<GlobalIndex, GlobalIndex>> ranges,
                                             const std::vector<std::vector<GlobalIndex>>& cell_dofs,
                                             std::function<bool(GlobalIndex)> owns_row,
                                             std::function<bool(bool)> any_rank)
    : fields_(std::move(fields))
    , ranges_(std::move(ranges))
    , owns_row_(std::move(owns_row))
    , any_rank_(std::move(any_rank))
{
    if (!any_rank_) {
        any_rank_ = [](bool local) { return local; };
    }
    FE_THROW_IF(!owns_row_, InvalidArgumentException, "CellLocalCondensation: no row ownership rule");
    for (std::size_t cell = 0; cell < cell_dofs.size(); ++cell) {
        const auto& dofs = cell_dofs[cell];
        if (dofs.empty()) {
            continue;
        }
        Record rec;
        rec.z = dofs;
        const auto n = rec.z.size();
        rec.owned = owns_row_(rec.z.front());
        const auto index = static_cast<std::uint32_t>(records_.size());
        for (std::size_t k = 0; k < n; ++k) {
            const auto dof = rec.z[k];
            FE_THROW_IF(!isCondensedDof(dof), InvalidArgumentException,
                        "CellLocalCondensation: DOF " + std::to_string(dof) + " of cell " + std::to_string(cell) +
                            " is not in a cell-local field");
            FE_THROW_IF(owns_row_(dof) != rec.owned, InvalidStateException,
                        "CellLocalCondensation: the cell-local DOFs of cell " + std::to_string(cell) +
                            " have different owners");
            const auto [it, inserted] = slots_.emplace(dof, Slot{index, static_cast<std::uint32_t>(k)});
            FE_THROW_IF(!inserted, InvalidArgumentException,
                        "CellLocalCondensation: DOF " + std::to_string(dof) +
                            " belongs to two cells, so it is not cell-local");
            (void)it;
            if (rec.owned) {
                owned_dofs_.push_back(dof);
            }
        }
        rec.H.assign(n * n, Real(0.0));
        rec.pivots.assign(n, 0u);
        if (rec.owned) {
            ++statistics_.owned_cells;
        }
        records_.push_back(std::move(rec));
    }
    statistics_.cells = records_.size();
    std::sort(owned_dofs_.begin(), owned_dofs_.end());
}

CellLocalCondensation::Slot CellLocalCondensation::slot(GlobalIndex dof) const
{
    const auto it = slots_.find(dof);
    FE_THROW_IF(it == slots_.end(), InvalidStateException,
                "CellLocalCondensation: cell-local DOF " + std::to_string(dof) +
                    " is not on a local cell of this rank");
    return it->second;
}

std::size_t CellLocalCondensation::columnPosition(Record& rec, GlobalIndex col)
{
    const auto it = std::find(rec.x_cols.begin(), rec.x_cols.end(), col);
    if (it != rec.x_cols.end()) {
        return static_cast<std::size_t>(it - rec.x_cols.begin());
    }
    rec.x_cols.push_back(col);
    rec.Jzx.resize(rec.Jzx.size() + rec.z.size(), Real(0.0));
    return rec.x_cols.size() - 1u;
}

std::size_t CellLocalCondensation::rowPosition(Record& rec, GlobalIndex row)
{
    const auto it = std::find(rec.x_rows.begin(), rec.x_rows.end(), row);
    if (it != rec.x_rows.end()) {
        return static_cast<std::size_t>(it - rec.x_rows.begin());
    }
    rec.x_rows.push_back(row);
    rec.Jxz.resize(rec.Jxz.size() + rec.z.size(), Real(0.0));
    return rec.x_rows.size() - 1u;
}

void CellLocalCondensation::beginAssembly(bool matrix, bool vector)
{
    if (matrix) {
        for (auto& rec : records_) {
            std::fill(rec.H.begin(), rec.H.end(), Real(0.0));
            std::fill(rec.Jzx.begin(), rec.Jzx.end(), Real(0.0));
            std::fill(rec.Jxz.begin(), rec.Jxz.end(), Real(0.0));
            rec.matrix_touched = false;
            rec.factored = false;
        }
        factored_ = false;
        capturing_matrix_ = true;
        statistics_.forwarded_matrix_entries = 0;
    }
    capturing_vector_ = vector;
}

void CellLocalCondensation::captureMatrix(std::span<const GlobalIndex> rows,
                                          std::span<const GlobalIndex> cols,
                                          std::span<const Real> values,
                                          assembly::GlobalSystemView* forward)
{
    const auto n_r = rows.size();
    const auto n_c = cols.size();
    FE_THROW_IF(values.size() != n_r * n_c, InvalidArgumentException,
                "CellLocalCondensationView: local matrix size mismatch");
    row_is_z_.assign(n_r, 0);
    col_is_z_.assign(n_c, 0);
    bool any_z = false;
    for (std::size_t i = 0; i < n_r; ++i) {
        row_is_z_[i] = rows[i] >= 0 && isCondensedDof(rows[i]) ? 1 : 0;
        any_z = any_z || row_is_z_[i] != 0;
    }
    for (std::size_t j = 0; j < n_c; ++j) {
        col_is_z_[j] = cols[j] >= 0 && isCondensedDof(cols[j]) ? 1 : 0;
        any_z = any_z || col_is_z_[j] != 0;
    }
    if (!any_z) {
        FE_CHECK_NOT_NULL(forward, "CellLocalCondensationView: matrix");
        forward->addMatrixEntries(rows, cols, values, assembly::AddMode::Add);
        statistics_.forwarded_matrix_entries += n_r * n_c;
        return;
    }
    FE_THROW_IF(!capturing_matrix_, InvalidStateException,
                "CellLocalCondensationView: a cell-local matrix entry outside a condensed matrix assembly");

    // The x-x block to the backend.
    fwd_row_index_.clear();
    fwd_col_index_.clear();
    for (std::size_t i = 0; i < n_r; ++i) {
        if (row_is_z_[i] == 0) {
            fwd_row_index_.push_back(i);
        }
    }
    for (std::size_t j = 0; j < n_c; ++j) {
        if (col_is_z_[j] == 0) {
            fwd_col_index_.push_back(j);
        }
    }
    if (!fwd_row_index_.empty() && !fwd_col_index_.empty()) {
        fwd_rows_.resize(fwd_row_index_.size());
        fwd_cols_.resize(fwd_col_index_.size());
        fwd_values_.resize(fwd_row_index_.size() * fwd_col_index_.size());
        for (std::size_t a = 0; a < fwd_row_index_.size(); ++a) {
            fwd_rows_[a] = rows[fwd_row_index_[a]];
        }
        for (std::size_t b = 0; b < fwd_col_index_.size(); ++b) {
            fwd_cols_[b] = cols[fwd_col_index_[b]];
        }
        for (std::size_t a = 0; a < fwd_row_index_.size(); ++a) {
            for (std::size_t b = 0; b < fwd_col_index_.size(); ++b) {
                fwd_values_[a * fwd_col_index_.size() + b] = values[fwd_row_index_[a] * n_c + fwd_col_index_[b]];
            }
        }
        FE_CHECK_NOT_NULL(forward, "CellLocalCondensationView: matrix");
        forward->addMatrixEntries(fwd_rows_, fwd_cols_, fwd_values_, assembly::AddMode::Add);
        statistics_.forwarded_matrix_entries += fwd_values_.size();
    }

    // z rows: H and J_zx.
    for (std::size_t i = 0; i < n_r; ++i) {
        if (row_is_z_[i] == 0) {
            continue;
        }
        const auto s = slot(rows[i]);
        auto& rec = records_[s.record];
        const auto n = rec.z.size();
        rec.matrix_touched = true;
        for (std::size_t j = 0; j < n_c; ++j) {
            const Real v = values[i * n_c + j];
            if (col_is_z_[j] != 0) {
                const auto t = slot(cols[j]);
                FE_THROW_IF(t.record != s.record, InvalidStateException,
                            "CellLocalCondensation: an entry couples the cell-local DOFs " + std::to_string(rows[i]) +
                                " and " + std::to_string(cols[j]) + " of two cells (a face term?)");
                rec.H[s.local * n + t.local] += v;
            } else if (cols[j] >= 0) {
                if (v == Real(0.0)) {
                    continue;
                }
                const auto p = columnPosition(rec, cols[j]);
                rec.Jzx[p * n + s.local] += v;
            }
        }
    }
    // x rows x z columns: J_xz.
    for (std::size_t j = 0; j < n_c; ++j) {
        if (col_is_z_[j] == 0) {
            continue;
        }
        const auto s = slot(cols[j]);
        auto& rec = records_[s.record];
        const auto n = rec.z.size();
        rec.matrix_touched = true;
        for (std::size_t i = 0; i < n_r; ++i) {
            if (row_is_z_[i] != 0 || rows[i] < 0) {
                continue;
            }
            const Real v = values[i * n_c + j];
            if (v == Real(0.0)) {
                continue;
            }
            const auto p = rowPosition(rec, rows[i]);
            rec.Jxz[p * n + s.local] += v;
        }
    }
}

void CellLocalCondensation::captureVector(std::span<const GlobalIndex> dofs,
                                          std::span<const Real> values,
                                          assembly::GlobalSystemView* forward)
{
    FE_THROW_IF(values.size() != dofs.size(), InvalidArgumentException,
                "CellLocalCondensationView: local vector size mismatch");
    bool any_z = false;
    for (const auto dof : dofs) {
        if (dof >= 0 && isCondensedDof(dof)) {
            any_z = true;
            break;
        }
    }
    if (!any_z) {
        FE_CHECK_NOT_NULL(forward, "CellLocalCondensationView: vector");
        forward->addVectorEntries(dofs, values, assembly::AddMode::Add);
        return;
    }
    fwd_rows_.clear();
    fwd_values_.clear();
    // The residual keeps every row (the solver's norms, line search and the
    // condensed right-hand side read the full residual); the cell-local rows
    // of cells this rank computes without owning them are not its rows.
    for (std::size_t i = 0; i < dofs.size(); ++i) {
        if (dofs[i] >= 0 && isCondensedDof(dofs[i]) && !records_[slot(dofs[i]).record].owned) {
            continue;
        }
        fwd_rows_.push_back(dofs[i]);
        fwd_values_.push_back(values[i]);
    }
    if (!fwd_rows_.empty()) {
        FE_CHECK_NOT_NULL(forward, "CellLocalCondensationView: vector");
        forward->addVectorEntries(fwd_rows_, fwd_values_, assembly::AddMode::Add);
    }
}

void CellLocalCondensation::factor(Record& rec) const
{
    const auto n = rec.z.size();
    auto& a = rec.H;
    Real scale = Real(0.0);
    for (const auto v : a) {
        scale = std::max(scale, std::abs(v));
    }
    const Real tolerance = Real(64) * static_cast<Real>(n) * std::numeric_limits<Real>::epsilon() * scale;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        Real best = std::abs(a[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const Real candidate = std::abs(a[i * n + k]);
            if (candidate > best) {
                best = candidate;
                p = i;
            }
        }
        FE_THROW_IF(!(best > tolerance), InvalidStateException,
                    "CellLocalCondensation: the block of the cell-local DOFs " + std::to_string(rec.z.front()) +
                        "... is singular (pivot " + std::to_string(best) + " at column " + std::to_string(k) +
                        " of " + std::to_string(n) + ", scale " + std::to_string(scale) + ")");
        rec.pivots[k] = p;
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(a[k * n + j], a[p * n + j]);
            }
        }
        const Real pivot = a[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            const Real f = a[i * n + k] / pivot;
            a[i * n + k] = f;
            if (f == Real(0.0)) {
                continue;
            }
            for (std::size_t j = k + 1; j < n; ++j) {
                a[i * n + j] -= f * a[k * n + j];
            }
        }
    }
    rec.factored = true;
}

void CellLocalCondensation::solve(const Record& rec, std::span<Real> b) const
{
    const auto n = rec.z.size();
    const auto& a = rec.H;
    for (std::size_t k = 0; k < n; ++k) {
        if (rec.pivots[k] != k) {
            std::swap(b[k], b[rec.pivots[k]]);
        }
    }
    for (std::size_t i = 1; i < n; ++i) {
        Real s = b[i];
        for (std::size_t j = 0; j < i; ++j) {
            s -= a[i * n + j] * b[j];
        }
        b[i] = s;
    }
    for (std::size_t ii = n; ii-- > 0;) {
        Real s = b[ii];
        for (std::size_t j = ii + 1; j < n; ++j) {
            s -= a[ii * n + j] * b[j];
        }
        b[ii] = s / a[ii * n + ii];
    }
}

void CellLocalCondensation::finishMatrix(assembly::GlobalSystemView& matrix)
{
    const auto t0 = std::chrono::steady_clock::now();
    statistics_.factored_cells = 0;
    statistics_.schur_entries = 0;
    std::vector<Real> schur;
    // Factor every block first and refuse a singular one on every rank, so no
    // rank leaves the collective sequence of the solve alone.
    std::string failure;
    for (auto& rec : records_) {
        if (!rec.matrix_touched) {
            if (rec.owned && failure.empty()) {
                failure = "CellLocalCondensation: the owned cell-local DOFs " + std::to_string(rec.z.front()) +
                          "... received no block in a condensed matrix assembly";
            }
            continue;
        }
        try {
            factor(rec);
        } catch (const std::exception& e) {
            if (failure.empty()) {
                failure = e.what();
            }
        }
    }
    if (any_rank_(!failure.empty())) {
        FE_THROW(InvalidStateException, failure.empty()
                                            ? std::string("CellLocalCondensation: a cell block on another rank is "
                                                          "singular or missing")
                                            : failure);
    }
    for (auto& rec : records_) {
        if (!rec.matrix_touched) {
            continue;
        }
        ++statistics_.factored_cells;
        const auto n = rec.z.size();
        const auto n_c = rec.x_cols.size();
        const auto n_r = rec.x_rows.size();
        rec.W = rec.Jzx;
        for (std::size_t c = 0; c < n_c; ++c) {
            solve(rec, std::span<Real>(rec.W.data() + c * n, n));
        }
        if (n_r > 0u && n_c > 0u) {
            schur.assign(n_r * n_c, Real(0.0));
            for (std::size_t i = 0; i < n_r; ++i) {
                const Real* jxz = rec.Jxz.data() + i * n;
                for (std::size_t c = 0; c < n_c; ++c) {
                    const Real* w = rec.W.data() + c * n;
                    Real s = Real(0.0);
                    for (std::size_t k = 0; k < n; ++k) {
                        s += jxz[k] * w[k];
                    }
                    schur[i * n_c + c] = -s;
                }
            }
            matrix.addMatrixEntries(rec.x_rows, rec.x_cols, schur, assembly::AddMode::Add);
            statistics_.schur_entries += schur.size();
        }
        if (rec.owned) {
            for (const auto dof : rec.z) {
                matrix.addMatrixEntry(dof, dof, Real(1.0), assembly::AddMode::Add);
            }
        }
    }
    factored_ = true;
    capturing_matrix_ = false;
    statistics_.condensation_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void CellLocalCondensation::finishVector()
{
    capturing_vector_ = false;
}

void CellLocalCondensation::planGhostExchange(const CollectiveCommunicator& comm,
                                              const std::function<int(GlobalIndex)>& owner_of)
{
    comm_ = comm;
    const int size = comm_.size();
    send_counts_.assign(static_cast<std::size_t>(size), 0);
    recv_counts_.assign(static_cast<std::size_t>(size), 0);
    send_displs_.assign(static_cast<std::size_t>(size), 0);
    recv_displs_.assign(static_cast<std::size_t>(size), 0);
    send_dofs_.clear();
    recv_dofs_.clear();
    if (size <= 1) {
        return;
    }
#if FE_HAS_MPI
    std::vector<std::vector<GlobalIndex>> requests(static_cast<std::size_t>(size));
    for (const auto& rec : records_) {
        if (rec.owned) {
            continue;
        }
        for (const auto dof : rec.z) {
            const int owner = owner_of(dof);
            FE_THROW_IF(owner < 0 || owner >= size || owner == comm_.rank(), InvalidStateException,
                        "CellLocalCondensation: no owner rank for the ghost cell-local DOF " + std::to_string(dof));
            requests[static_cast<std::size_t>(owner)].push_back(dof);
        }
    }
    for (int r = 0; r < size; ++r) {
        recv_counts_[static_cast<std::size_t>(r)] = static_cast<int>(requests[static_cast<std::size_t>(r)].size());
        if (r > 0) {
            recv_displs_[static_cast<std::size_t>(r)] =
                recv_displs_[static_cast<std::size_t>(r - 1)] + recv_counts_[static_cast<std::size_t>(r - 1)];
        }
        recv_dofs_.insert(recv_dofs_.end(), requests[static_cast<std::size_t>(r)].begin(),
                          requests[static_cast<std::size_t>(r)].end());
    }
    MPI_Alltoall(recv_counts_.data(), 1, MPI_INT, send_counts_.data(), 1, MPI_INT, comm_.native());
    for (int r = 1; r < size; ++r) {
        send_displs_[static_cast<std::size_t>(r)] =
            send_displs_[static_cast<std::size_t>(r - 1)] + send_counts_[static_cast<std::size_t>(r - 1)];
    }
    send_dofs_.resize(static_cast<std::size_t>(send_displs_.back() + send_counts_.back()));
    static_assert(sizeof(GlobalIndex) == sizeof(std::int64_t), "GlobalIndex is 64-bit");
    MPI_Alltoallv(recv_dofs_.data(), recv_counts_.data(), recv_displs_.data(), MPI_INT64_T, send_dofs_.data(),
                  send_counts_.data(), send_displs_.data(), MPI_INT64_T, comm_.native());
    for (const auto dof : send_dofs_) {
        FE_THROW_IF(!std::binary_search(owned_dofs_.begin(), owned_dofs_.end(), dof), InvalidStateException,
                    "CellLocalCondensation: another rank requests the cell-local DOF " + std::to_string(dof) +
                        ", which this rank does not own");
    }
#else
    (void)owner_of;
#endif
}

std::unordered_map<GlobalIndex, Real>
CellLocalCondensation::exchangeGhostValues(const std::function<Real(GlobalIndex)>& owned_value) const
{
    std::unordered_map<GlobalIndex, Real> out;
    if (comm_.size() <= 1) {
        return out;
    }
#if FE_HAS_MPI
    std::vector<Real> send(send_dofs_.size());
    for (std::size_t i = 0; i < send_dofs_.size(); ++i) {
        send[i] = owned_value(send_dofs_[i]);
    }
    std::vector<Real> recv(recv_dofs_.size());
    MPI_Alltoallv(send.data(), send_counts_.data(), send_displs_.data(), MPI_DOUBLE, recv.data(),
                  recv_counts_.data(), recv_displs_.data(), MPI_DOUBLE, comm_.native());
    out.reserve(recv_dofs_.size());
    for (std::size_t i = 0; i < recv_dofs_.size(); ++i) {
        out.emplace(recv_dofs_[i], recv[i]);
    }
#else
    (void)owned_value;
#endif
    return out;
}

void CellLocalCondensation::applyToRightHandSide(backends::GenericVector& rhs) const
{
    FE_THROW_IF(!factored_, InvalidStateException,
                "CellLocalCondensation::applyToRightHandSide: no condensed matrix assembly before the solve");
    // r_z of every factored cell: owned rows from the residual, the rows of
    // ghost cells from their owners.
    std::vector<std::vector<Real>> shifts(records_.size());
    {
        auto read = rhs.createAssemblyView();
        FE_CHECK_NOT_NULL(read.get(), "CellLocalCondensation: residual read view");
        const auto ghost = exchangeGhostValues([&](GlobalIndex dof) { return read->getVectorEntry(dof); });
        std::vector<Real> y;
        for (std::size_t r = 0; r < records_.size(); ++r) {
            const auto& rec = records_[r];
            if (!rec.factored || rec.x_rows.empty()) {
                continue;
            }
            const auto n = rec.z.size();
            y.resize(n);
            for (std::size_t k = 0; k < n; ++k) {
                if (rec.owned) {
                    y[k] = read->getVectorEntry(rec.z[k]);
                } else {
                    const auto it = ghost.find(rec.z[k]);
                    FE_THROW_IF(it == ghost.end(), InvalidStateException,
                                "CellLocalCondensation: no value of the ghost cell-local DOF " +
                                    std::to_string(rec.z[k]));
                    y[k] = it->second;
                }
            }
            solve(rec, y);
            auto& shift = shifts[r];
            shift.assign(rec.x_rows.size(), Real(0.0));
            for (std::size_t i = 0; i < rec.x_rows.size(); ++i) {
                const Real* jxz = rec.Jxz.data() + i * n;
                Real s = Real(0.0);
                for (std::size_t k = 0; k < n; ++k) {
                    s += jxz[k] * y[k];
                }
                shift[i] = -s;
            }
        }
    }
    {
        auto view = rhs.createAssemblyView();
        FE_CHECK_NOT_NULL(view.get(), "CellLocalCondensation: right-hand side view");
        view->beginAssemblyPhase();
        view->zeroVectorEntries(owned_dofs_);
        view->finalizeAssembly();
    }
    auto view = rhs.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "CellLocalCondensation: right-hand side view");
    view->beginAssemblyPhase();
    for (std::size_t r = 0; r < records_.size(); ++r) {
        if (!shifts[r].empty()) {
            view->addVectorEntries(records_[r].x_rows, shifts[r], assembly::AddMode::Add);
        }
    }
    view->finalizeAssembly();
    rhs.updateGhosts();
}

std::vector<std::pair<GlobalIndex, Real>>
CellLocalCondensation::recoveredValues(const std::function<Real(GlobalIndex)>& rz,
                                       const std::function<Real(GlobalIndex)>& dx) const
{
    FE_THROW_IF(!factored_, InvalidStateException,
                "CellLocalCondensation::recover: no condensed matrix assembly before the solve");
    std::vector<std::pair<GlobalIndex, Real>> out;
    out.reserve(owned_dofs_.size());
    std::vector<Real> b;
    for (const auto& rec : records_) {
        if (!rec.owned) {
            continue;
        }
        FE_THROW_IF(!rec.factored, InvalidStateException,
                    "CellLocalCondensation::recover: an owned cell was not factored");
        const auto n = rec.z.size();
        b.resize(n);
        for (std::size_t k = 0; k < n; ++k) {
            b[k] = rz(rec.z[k]);
        }
        for (std::size_t c = 0; c < rec.x_cols.size(); ++c) {
            const Real d = dx(rec.x_cols[c]);
            if (d == Real(0.0)) {
                continue;
            }
            const Real* jzx = rec.Jzx.data() + c * n;
            for (std::size_t k = 0; k < n; ++k) {
                b[k] -= jzx[k] * d;
            }
        }
        solve(rec, b);
        for (std::size_t k = 0; k < n; ++k) {
            out.emplace_back(rec.z[k], b[k]);
        }
    }
    return out;
}

void CellLocalCondensation::recover(backends::GenericVector& du, backends::GenericVector& residual) const
{
    du.updateGhosts();
    std::vector<std::pair<GlobalIndex, Real>> values;
    {
        auto read = du.createGhostedReadView();
        auto read_r = residual.createAssemblyView();
        FE_CHECK_NOT_NULL(read.get(), "CellLocalCondensation: correction read view");
        FE_CHECK_NOT_NULL(read_r.get(), "CellLocalCondensation: residual read view");
        values = recoveredValues([&](GlobalIndex dof) { return read_r->getVectorEntry(dof); },
                                 [&](GlobalIndex dof) { return read->getVectorEntry(dof); });
    }
    std::vector<GlobalIndex> dofs;
    std::vector<Real> dz;
    dofs.reserve(values.size());
    dz.reserve(values.size());
    for (const auto& [dof, value] : values) {
        dofs.push_back(dof);
        dz.push_back(value);
    }
    auto view = du.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "CellLocalCondensation: correction view");
    view->beginAssemblyPhase();
    view->addVectorEntries(dofs, dz, assembly::AddMode::Insert);
    view->finalizeAssembly();
    du.updateGhosts();
}

// ---------------------------------------------------------------------------
// CellLocalCondensationView
// ---------------------------------------------------------------------------

CellLocalCondensationView::CellLocalCondensationView(CellLocalCondensation& condensation,
                                                     assembly::GlobalSystemView* matrix,
                                                     assembly::GlobalSystemView* vector)
    : condensation_(&condensation)
    , matrix_(matrix)
    , vector_(vector)
{
}

void CellLocalCondensationView::refuseCondensedRows(std::span<const GlobalIndex> dofs, const char* what) const
{
    for (const auto dof : dofs) {
        FE_THROW_IF(dof >= 0 && condensation_->isCondensedDof(dof), NotImplementedException,
                    std::string("CellLocalCondensationView: ") + what + " of the cell-local row " +
                        std::to_string(dof) + " is not supported in a condensed assembly");
    }
}

void CellLocalCondensationView::addMatrixEntries(std::span<const GlobalIndex> dofs,
                                                 std::span<const Real> local_matrix,
                                                 assembly::AddMode mode)
{
    addMatrixEntries(dofs, dofs, local_matrix, mode);
}

void CellLocalCondensationView::addMatrixEntries(std::span<const GlobalIndex> row_dofs,
                                                 std::span<const GlobalIndex> col_dofs,
                                                 std::span<const Real> local_matrix,
                                                 assembly::AddMode mode)
{
    if (mode != assembly::AddMode::Add) {
        refuseCondensedRows(row_dofs, "a non-additive insertion");
        refuseCondensedRows(col_dofs, "a non-additive insertion");
        FE_CHECK_NOT_NULL(matrix_, "CellLocalCondensationView: matrix");
        matrix_->addMatrixEntries(row_dofs, col_dofs, local_matrix, mode);
        return;
    }
    condensation_->captureMatrix(row_dofs, col_dofs, local_matrix, matrix_);
}

void CellLocalCondensationView::addMatrixEntry(GlobalIndex row, GlobalIndex col, Real value,
                                               assembly::AddMode mode)
{
    const GlobalIndex r[1] = {row};
    const GlobalIndex c[1] = {col};
    const Real v[1] = {value};
    addMatrixEntries(r, c, v, mode);
}

void CellLocalCondensationView::setDiagonal(std::span<const GlobalIndex> dofs, std::span<const Real> values)
{
    refuseCondensedRows(dofs, "setting the diagonal");
    FE_CHECK_NOT_NULL(matrix_, "CellLocalCondensationView: matrix");
    matrix_->setDiagonal(dofs, values);
}

void CellLocalCondensationView::setDiagonal(GlobalIndex dof, Real value)
{
    const GlobalIndex d[1] = {dof};
    refuseCondensedRows(d, "setting the diagonal");
    FE_CHECK_NOT_NULL(matrix_, "CellLocalCondensationView: matrix");
    matrix_->setDiagonal(dof, value);
}

void CellLocalCondensationView::zeroRows(std::span<const GlobalIndex> rows, bool set_diagonal)
{
    refuseCondensedRows(rows, "zeroing");
    FE_CHECK_NOT_NULL(matrix_, "CellLocalCondensationView: matrix");
    matrix_->zeroRows(rows, set_diagonal);
}

void CellLocalCondensationView::addVectorEntries(std::span<const GlobalIndex> dofs,
                                                 std::span<const Real> local_vector,
                                                 assembly::AddMode mode)
{
    if (mode != assembly::AddMode::Add) {
        refuseCondensedRows(dofs, "a non-additive insertion");
        FE_CHECK_NOT_NULL(vector_, "CellLocalCondensationView: vector");
        vector_->addVectorEntries(dofs, local_vector, mode);
        return;
    }
    condensation_->captureVector(dofs, local_vector, vector_);
}

void CellLocalCondensationView::addVectorEntry(GlobalIndex dof, Real value, assembly::AddMode mode)
{
    const GlobalIndex d[1] = {dof};
    const Real v[1] = {value};
    addVectorEntries(d, v, mode);
}

void CellLocalCondensationView::setVectorEntries(std::span<const GlobalIndex> dofs, std::span<const Real> values)
{
    refuseCondensedRows(dofs, "setting");
    FE_CHECK_NOT_NULL(vector_, "CellLocalCondensationView: vector");
    vector_->setVectorEntries(dofs, values);
}

void CellLocalCondensationView::zeroVectorEntries(std::span<const GlobalIndex> dofs)
{
    refuseCondensedRows(dofs, "zeroing");
    FE_CHECK_NOT_NULL(vector_, "CellLocalCondensationView: vector");
    vector_->zeroVectorEntries(dofs);
}

Real CellLocalCondensationView::getVectorEntry(GlobalIndex dof) const
{
    FE_CHECK_NOT_NULL(vector_, "CellLocalCondensationView: vector");
    return vector_->getVectorEntry(dof);
}

void CellLocalCondensationView::beginAssemblyPhase()
{
    if (matrix_ != nullptr && matrix_->getPhase() == assembly::AssemblyPhase::NotStarted) {
        matrix_->beginAssemblyPhase();
    }
    if (vector_ != nullptr && vector_ != matrix_ && vector_->getPhase() == assembly::AssemblyPhase::NotStarted) {
        vector_->beginAssemblyPhase();
    }
}

void CellLocalCondensationView::endAssemblyPhase()
{
    if (matrix_ != nullptr) {
        matrix_->endAssemblyPhase();
    }
    if (vector_ != nullptr && vector_ != matrix_) {
        vector_->endAssemblyPhase();
    }
}

void CellLocalCondensationView::finalizeAssembly()
{
    if (matrix_ != nullptr) {
        matrix_->finalizeAssembly();
    }
    if (vector_ != nullptr && vector_ != matrix_) {
        vector_->finalizeAssembly();
    }
}

assembly::AssemblyPhase CellLocalCondensationView::getPhase() const noexcept
{
    if (matrix_ != nullptr) {
        return matrix_->getPhase();
    }
    return vector_ != nullptr ? vector_->getPhase() : assembly::AssemblyPhase::NotStarted;
}

GlobalIndex CellLocalCondensationView::numRows() const noexcept
{
    return matrix_ != nullptr ? matrix_->numRows() : (vector_ != nullptr ? vector_->numRows() : 0);
}

GlobalIndex CellLocalCondensationView::numCols() const noexcept
{
    return matrix_ != nullptr ? matrix_->numCols() : (vector_ != nullptr ? vector_->numCols() : 0);
}

bool CellLocalCondensationView::isDistributed() const noexcept
{
    return (matrix_ != nullptr && matrix_->isDistributed()) || (vector_ != nullptr && vector_->isDistributed());
}

void CellLocalCondensationView::zero()
{
    FE_THROW(NotImplementedException, "CellLocalCondensationView::zero: zero the backend views before wrapping");
}

} // namespace systems
} // namespace FE
} // namespace svmp
