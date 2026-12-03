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
        rec.cell = cell;
        rec.condensed = true;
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
        routed_matrix_.reset(comm_.size());
    }
    capturing_vector_ = vector;
    if (vector) {
        routed_vector_.reset(comm_.size());
    }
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
    // Retained rows this rank does not own go to their owners.
    fwd_row_index_.clear();
    fwd_col_index_.clear();
    bool all_owned = true;
    for (std::size_t i = 0; i < n_r; ++i) {
        if (row_is_z_[i] != 0) {
            continue;
        }
        if (rows[i] >= 0 && !owns_row_(rows[i])) {
            all_owned = false;
            for (std::size_t j = 0; j < n_c; ++j) {
                if (col_is_z_[j] == 0 && cols[j] >= 0 && values[i * n_c + j] != Real(0.0)) {
                    routeTo(routed_matrix_, rows[i], cols[j], values[i * n_c + j]);
                }
            }
            continue;
        }
        fwd_row_index_.push_back(i);
    }
    if (!any_z && all_owned) {
        FE_CHECK_NOT_NULL(forward, "CellLocalCondensationView: matrix");
        forward->addMatrixEntries(rows, cols, values, assembly::AddMode::Add);
        statistics_.forwarded_matrix_entries += n_r * n_c;
        return;
    }
    FE_THROW_IF(any_z && !capturing_matrix_, InvalidStateException,
                "CellLocalCondensationView: a cell-local matrix entry outside a condensed matrix assembly");

    // The owned x-x block to the backend.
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
        FE_THROW_IF(!rec.condensed, InvalidStateException,
                    "CellLocalCondensation: a condensed assembly computed a cell another rank condenses");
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
    bool all_owned = !any_z;
    if (all_owned) {
        for (const auto dof : dofs) {
            if (dof >= 0 && !owns_row_(dof)) {
                all_owned = false;
                break;
            }
        }
    }
    if (all_owned) {
        FE_CHECK_NOT_NULL(forward, "CellLocalCondensationView: vector");
        forward->addVectorEntries(dofs, values, assembly::AddMode::Add);
        return;
    }
    fwd_rows_.clear();
    fwd_values_.clear();
    // The residual keeps every row (the solver's norms, line search and the
    // condensed right-hand side read the full residual); the cell-local rows
    // of cells this rank computes without owning them are not its rows, and
    // the retained rows other ranks own go to them.
    for (std::size_t i = 0; i < dofs.size(); ++i) {
        if (dofs[i] >= 0 && isCondensedDof(dofs[i]) && !records_[slot(dofs[i]).record].condensed) {
            continue;
        }
        if (dofs[i] >= 0 && !owns_row_(dofs[i])) {
            if (values[i] != Real(0.0)) {
                routeTo(routed_vector_, dofs[i], 0, values[i]);
            }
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
    if (capture_only_) {
        // The blocks stay as assembled; only the routed retained entries
        // reach their owners.
        deliver(routed_matrix_, matrix, /*matrix=*/true);
        factored_ = false;
        capturing_matrix_ = false;
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    statistics_.factored_cells = 0;
    statistics_.schur_entries = 0;
    std::vector<Real> schur;
    // Factor every block first and refuse a singular one on every rank, so no
    // rank leaves the collective sequence of the solve alone.
    std::string failure;
    for (auto& rec : records_) {
        if (!rec.matrix_touched) {
            if (rec.condensed && failure.empty()) {
                failure = "CellLocalCondensation: the owned cell-local DOFs " + std::to_string(rec.z.front()) +
                          "... received no block in a condensed matrix assembly";
            }
            continue;
        }
        rec.H0 = rec.H;
        rec.shift.assign(rec.z.size(), Real(0.0));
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
            schurRows(rec, schur);
            addRows(rec, schur, matrix, routed_matrix_);
            statistics_.schur_entries += schur.size();
        }
        for (const auto dof : rec.z) {
            if (rec.owned) {
                matrix.addMatrixEntry(dof, dof, Real(1.0), assembly::AddMode::Add);
            } else {
                routeTo(routed_matrix_, dof, dof, Real(1.0));
            }
        }
    }
    deliver(routed_matrix_, matrix, /*matrix=*/true);
    factored_ = true;
    capturing_matrix_ = false;
    statistics_.condensation_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void CellLocalCondensation::finishVector(assembly::GlobalSystemView& vector)
{
    deliver(routed_vector_, vector, /*matrix=*/false);
    capturing_vector_ = false;
}

void CellLocalCondensation::Routed::reset(int ranks)
{
    rows.assign(static_cast<std::size_t>(ranks), {});
    cols.assign(static_cast<std::size_t>(ranks), {});
    values.assign(static_cast<std::size_t>(ranks), {});
    failure.clear();
}

bool CellLocalCondensation::Routed::empty() const noexcept
{
    for (const auto& r : rows) {
        if (!r.empty()) {
            return false;
        }
    }
    return true;
}

void CellLocalCondensation::setRouting(const CollectiveCommunicator& comm, std::function<int(GlobalIndex)> owner_of,
                                       const std::function<bool(std::size_t)>& condenses_cell)
{
    comm_ = comm;
    owner_of_ = std::move(owner_of);
    routed_matrix_.reset(comm_.size());
    routed_vector_.reset(comm_.size());
    const int size = comm_.size();
    send_counts_.assign(static_cast<std::size_t>(size), 0);
    recv_counts_.assign(static_cast<std::size_t>(size), 0);
    send_displs_.assign(static_cast<std::size_t>(size), 0);
    recv_displs_.assign(static_cast<std::size_t>(size), 0);
    send_dofs_.clear();
    recv_dofs_.clear();
    statistics_.owned_cells = 0;
    for (auto& rec : records_) {
        rec.condensed = size <= 1 || !condenses_cell || condenses_cell(rec.cell);
        if (rec.condensed) {
            ++statistics_.owned_cells;
        }
    }
    if (size <= 1) {
        return;
    }
#if FE_HAS_MPI
    // The cell-local residual of each cell condensed here whose rows another
    // rank owns is requested from that rank (failures are refused on every
    // rank after the exchange).
    std::string failure;
    std::vector<std::vector<GlobalIndex>> requests(static_cast<std::size_t>(size));
    for (const auto& rec : records_) {
        if (!rec.condensed || rec.owned) {
            continue;
        }
        for (const auto dof : rec.z) {
            const int owner = owner_of_ ? owner_of_(dof) : -1;
            if (owner < 0 || owner >= size || owner == comm_.rank()) {
                if (failure.empty()) {
                    failure = "CellLocalCondensation: rank " + std::to_string(comm_.rank()) +
                              " condenses a cell whose cell-local DOF " + std::to_string(dof) +
                              " has no other owner rank (owner " + std::to_string(owner) + ")";
                }
                continue;
            }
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
        if (failure.empty() && !std::binary_search(owned_dofs_.begin(), owned_dofs_.end(), dof)) {
            failure = "CellLocalCondensation: rank " + std::to_string(comm_.rank()) +
                      " is asked for the cell-local DOF " + std::to_string(dof) + ", which it does not own";
        }
    }
    if (collectiveAnyTrue(!failure.empty(), comm_)) {
        FE_THROW(InvalidStateException,
                 failure.empty() ? std::string("CellLocalCondensation: the cell-local routing failed on another rank")
                                 : failure);
    }
#endif
}

std::unordered_map<GlobalIndex, Real>
CellLocalCondensation::fetchCellLocalValues(const std::function<Real(GlobalIndex)>& owned_value) const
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

void CellLocalCondensation::routeTo(Routed& routed, GlobalIndex row, GlobalIndex col, Real value) const
{
    // A failure here is recorded, not thrown: delivery is collective and
    // refuses it on every rank.
    const int owner = owner_of_ ? owner_of_(row) : -1;
    if (owner < 0 || owner >= comm_.size() || owner == comm_.rank()) {
        if (routed.failure.empty()) {
            routed.failure = "CellLocalCondensation: rank " + std::to_string(comm_.rank()) +
                             " assembled row " + std::to_string(row) + ", which it does not own, and finds no " +
                             "other owner rank for it (owner " + std::to_string(owner) + " of " +
                             std::to_string(comm_.size()) + " ranks)";
        }
        return;
    }
    const auto r = static_cast<std::size_t>(owner);
    if (routed.rows.size() != static_cast<std::size_t>(comm_.size())) {
        const auto failure = routed.failure;
        routed.reset(comm_.size());
        routed.failure = failure;
    }
    routed.rows[r].push_back(row);
    routed.cols[r].push_back(col);
    routed.values[r].push_back(value);
}

void CellLocalCondensation::deliver(Routed& routed, assembly::GlobalSystemView& out, bool matrix,
                                    assembly::AddMode mode) const
{
    const int size = comm_.size();
    if (size <= 1) {
        const auto failure = routed.failure;
        routed.reset(size);
        FE_THROW_IF(!failure.empty(), InvalidStateException, failure);
        return;
    }
    if (collectiveAnyTrue(!routed.failure.empty(), comm_)) {
        const auto failure = routed.failure;
        routed.reset(size);
        FE_THROW(InvalidStateException,
                 failure.empty() ? std::string("CellLocalCondensation: a row without an owner rank on another rank")
                                 : failure);
    }
#if FE_HAS_MPI
    if (routed.rows.size() != static_cast<std::size_t>(size)) {
        routed.reset(size);
    }
    std::vector<int> send_counts(static_cast<std::size_t>(size), 0);
    std::vector<int> recv_counts(static_cast<std::size_t>(size), 0);
    std::vector<int> send_displs(static_cast<std::size_t>(size), 0);
    std::vector<int> recv_displs(static_cast<std::size_t>(size), 0);
    std::vector<GlobalIndex> send_rows, send_cols;
    std::vector<Real> send_values;
    for (int r = 0; r < size; ++r) {
        const auto k = static_cast<std::size_t>(r);
        send_counts[k] = static_cast<int>(routed.rows[k].size());
        send_displs[k] = static_cast<int>(send_rows.size());
        send_rows.insert(send_rows.end(), routed.rows[k].begin(), routed.rows[k].end());
        send_cols.insert(send_cols.end(), routed.cols[k].begin(), routed.cols[k].end());
        send_values.insert(send_values.end(), routed.values[k].begin(), routed.values[k].end());
    }
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm_.native());
    int total = 0;
    for (int r = 0; r < size; ++r) {
        recv_displs[static_cast<std::size_t>(r)] = total;
        total += recv_counts[static_cast<std::size_t>(r)];
    }
    std::vector<GlobalIndex> recv_rows(static_cast<std::size_t>(total)), recv_cols(static_cast<std::size_t>(total));
    std::vector<Real> recv_values(static_cast<std::size_t>(total));
    static_assert(sizeof(GlobalIndex) == sizeof(std::int64_t), "GlobalIndex is 64-bit");
    MPI_Alltoallv(send_rows.data(), send_counts.data(), send_displs.data(), MPI_INT64_T, recv_rows.data(),
                  recv_counts.data(), recv_displs.data(), MPI_INT64_T, comm_.native());
    MPI_Alltoallv(send_cols.data(), send_counts.data(), send_displs.data(), MPI_INT64_T, recv_cols.data(),
                  recv_counts.data(), recv_displs.data(), MPI_INT64_T, comm_.native());
    MPI_Alltoallv(send_values.data(), send_counts.data(), send_displs.data(), MPI_DOUBLE, recv_values.data(),
                  recv_counts.data(), recv_displs.data(), MPI_DOUBLE, comm_.native());
    // Received in rank order, each rank's entries in its insertion order: the
    // sums do not depend on the arrival order of the messages.
    for (std::size_t i = 0; i < recv_rows.size(); ++i) {
        if (matrix) {
            out.addMatrixEntry(recv_rows[i], recv_cols[i], recv_values[i], mode);
        } else {
            out.addVectorEntry(recv_rows[i], recv_values[i], mode);
        }
    }
#else
    (void)out;
    (void)matrix;
    (void)mode;
#endif
    routed.reset(size);
}

void CellLocalCondensation::schurRows(const Record& rec, std::vector<Real>& out) const
{
    const auto n = rec.z.size();
    const auto n_r = rec.x_rows.size();
    const auto n_c = rec.x_cols.size();
    out.assign(n_r * n_c, Real(0.0));
    for (std::size_t i = 0; i < n_r; ++i) {
        const Real* jxz = rec.Jxz.data() + i * n;
        for (std::size_t c = 0; c < n_c; ++c) {
            const Real* w = rec.W.data() + c * n;
            Real s = Real(0.0);
            for (std::size_t k = 0; k < n; ++k) {
                s += jxz[k] * w[k];
            }
            out[i * n_c + c] = -s;
        }
    }
}

void CellLocalCondensation::addRows(const Record& rec, std::span<const Real> values,
                                    assembly::GlobalSystemView& matrix, Routed& routed) const
{
    const auto n_r = rec.x_rows.size();
    const auto n_c = rec.x_cols.size();
    bool rows_owned = true;
    for (const auto row : rec.x_rows) {
        rows_owned = rows_owned && owns_row_(row);
    }
    if (rows_owned) {
        matrix.addMatrixEntries(rec.x_rows, rec.x_cols, values, assembly::AddMode::Add);
        return;
    }
    for (std::size_t i = 0; i < n_r; ++i) {
        const bool owned = owns_row_(rec.x_rows[i]);
        for (std::size_t c = 0; c < n_c; ++c) {
            if (owned) {
                matrix.addMatrixEntry(rec.x_rows[i], rec.x_cols[c], values[i * n_c + c], assembly::AddMode::Add);
            } else {
                routeTo(routed, rec.x_rows[i], rec.x_cols[c], values[i * n_c + c]);
            }
        }
    }
}

void CellLocalCondensation::addCapturedRowSums(backends::GenericVector& out) const
{
    auto view = out.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "CellLocalCondensation: row-sum view");
    view->beginAssemblyPhase();
    Routed routed;
    routed.reset(comm_.size());
    const auto add = [&](GlobalIndex row, Real value) {
        if (owns_row_(row)) {
            view->addVectorEntry(row, value, assembly::AddMode::Add);
        } else if (value != Real(0.0)) {
            routeTo(routed, row, 0, value);
        }
    };
    for (const auto& rec : records_) {
        if (!rec.matrix_touched) {
            continue;
        }
        const auto n = rec.z.size();
        for (std::size_t i = 0; i < rec.x_rows.size(); ++i) {
            Real sum = Real(0.0);
            for (std::size_t k = 0; k < n; ++k) {
                sum += rec.Jxz[i * n + k];
            }
            add(rec.x_rows[i], sum);
        }
        for (std::size_t k = 0; k < n; ++k) {
            Real sum = Real(0.0);
            for (std::size_t c = 0; c < rec.x_cols.size(); ++c) {
                sum += rec.Jzx[c * n + k];
            }
            for (std::size_t l = 0; l < n; ++l) {
                sum += rec.H[k * n + l];
            }
            add(rec.z[k], sum);
        }
    }
    deliver(routed, *view, /*matrix=*/false);
    view->finalizeAssembly();
    out.updateGhosts();
}

void CellLocalCondensation::shiftCellLocalDiagonal(const std::function<Real(GlobalIndex)>& owned_shift,
                                                   assembly::GlobalSystemView& matrix)
{
    FE_THROW_IF(!factored_, InvalidStateException,
                "CellLocalCondensation::shiftCellLocalDiagonal: no condensed matrix assembly");
    // The shift of cell-local rows another rank owns comes from that rank.
    const auto fetched = fetchCellLocalValues(owned_shift);
    std::string failure;
    std::vector<Real> delta, schur_old, schur_new;
    Routed routed;
    routed.reset(comm_.size());
    for (auto& rec : records_) {
        if (!rec.factored) {
            continue;
        }
        const auto n = rec.z.size();
        delta.assign(n, Real(0.0));
        bool any = false;
        for (std::size_t k = 0; k < n; ++k) {
            if (rec.owned) {
                delta[k] = owned_shift(rec.z[k]);
            } else if (const auto it = fetched.find(rec.z[k]); it != fetched.end()) {
                delta[k] = it->second;
            } else if (failure.empty()) {
                failure = "CellLocalCondensation: no shift of the cell-local DOF " + std::to_string(rec.z[k]) +
                          " from its owner";
            }
            any = any || delta[k] != Real(0.0);
        }
        if (!any) {
            continue;
        }
        const bool has_schur = !rec.x_rows.empty() && !rec.x_cols.empty();
        if (has_schur) {
            schurRows(rec, schur_old);
        }
        rec.H = rec.H0;
        for (std::size_t k = 0; k < n; ++k) {
            rec.shift[k] += delta[k];
            rec.H[k * n + k] += rec.shift[k];
        }
        try {
            factor(rec);
        } catch (const std::exception& e) {
            if (failure.empty()) {
                failure = e.what();
            }
            continue;
        }
        rec.W = rec.Jzx;
        for (std::size_t c = 0; c < rec.x_cols.size(); ++c) {
            solve(rec, std::span<Real>(rec.W.data() + c * n, n));
        }
        if (has_schur) {
            schurRows(rec, schur_new);
            for (std::size_t i = 0; i < schur_new.size(); ++i) {
                schur_new[i] -= schur_old[i];
            }
            addRows(rec, schur_new, matrix, routed);
        }
    }
    if (any_rank_(!failure.empty())) {
        FE_THROW(InvalidStateException,
                 failure.empty() ? std::string("CellLocalCondensation: a shifted cell block on another rank failed")
                                 : failure);
    }
    deliver(routed, matrix, /*matrix=*/true);
}

void CellLocalCondensation::applyToRightHandSide(backends::GenericVector& rhs) const
{
    FE_THROW_IF(!factored_, InvalidStateException,
                "CellLocalCondensation::applyToRightHandSide: no condensed matrix assembly before the solve");
    // r_z of every factored cell from the residual (a condensed assembly
    // factors the cells whose cell-local rows this rank owns).
    std::vector<std::vector<Real>> shifts(records_.size());
    {
        auto read = rhs.createAssemblyView();
        FE_CHECK_NOT_NULL(read.get(), "CellLocalCondensation: residual read view");
        const auto fetched = fetchCellLocalValues([&](GlobalIndex dof) { return read->getVectorEntry(dof); });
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
                    const auto it = fetched.find(rec.z[k]);
                    FE_THROW_IF(it == fetched.end(), InvalidStateException,
                                "CellLocalCondensation: no residual of the cell-local DOF " +
                                    std::to_string(rec.z[k]) + " from its owner");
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
    Routed routed;
    routed.reset(comm_.size());
    for (std::size_t r = 0; r < records_.size(); ++r) {
        const auto& rec = records_[r];
        for (std::size_t i = 0; i < shifts[r].size(); ++i) {
            if (owns_row_(rec.x_rows[i])) {
                view->addVectorEntry(rec.x_rows[i], shifts[r][i], assembly::AddMode::Add);
            } else if (shifts[r][i] != Real(0.0)) {
                routeTo(routed, rec.x_rows[i], 0, shifts[r][i]);
            }
        }
    }
    deliver(routed, *view, /*matrix=*/false);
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
        if (!rec.condensed) {
            continue;
        }
        FE_THROW_IF(!rec.factored, InvalidStateException,
                    "CellLocalCondensation::recover: a cell condensed here was not factored");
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
        const auto fetched = fetchCellLocalValues([&](GlobalIndex dof) { return read_r->getVectorEntry(dof); });
        values = recoveredValues(
            [&](GlobalIndex dof) {
                const auto it = fetched.find(dof);
                return it != fetched.end() ? it->second : read_r->getVectorEntry(dof);
            },
            [&](GlobalIndex dof) { return read->getVectorEntry(dof); });
    }
    std::vector<GlobalIndex> dofs;
    std::vector<Real> dz;
    dofs.reserve(values.size());
    dz.reserve(values.size());
    Routed routed;
    routed.reset(comm_.size());
    for (const auto& [dof, value] : values) {
        if (owns_row_(dof)) {
            dofs.push_back(dof);
            dz.push_back(value);
        } else {
            routeTo(routed, dof, 0, value);
        }
    }
    auto view = du.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "CellLocalCondensation: correction view");
    view->beginAssemblyPhase();
    view->addVectorEntries(dofs, dz, assembly::AddMode::Insert);
    deliver(routed, *view, /*matrix=*/false, assembly::AddMode::Insert);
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
