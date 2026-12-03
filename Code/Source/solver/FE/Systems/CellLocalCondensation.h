/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_CELL_LOCAL_CONDENSATION_H
#define SVMP_FE_SYSTEMS_CELL_LOCAL_CONDENSATION_H

/**
 * @file CellLocalCondensation.h
 * @brief Static condensation of cell-local fields at every Newton iterate
 *
 * A cell-local field has DOFs that belong to one cell each and couple only
 * within that cell: a discontinuous space without face terms (a subscale), a
 * bubble, the interior unknowns of a hybridized method.  Order the unknowns of
 * a Newton system J du = r (the solver updates u -= du) as (x, z), z the DOFs
 * of the cell-local fields.  The z rows and columns of each cell K form a
 * block H_K of their own, and the monolithic solution is
 *
 *     (J_xx - J_xz H^-1 J_zx) dx = r_x - J_xz H^-1 r_z,
 *     dz = H^-1 (r_z - J_zx dx)                          (cell by cell).
 *
 * The condensed Newton matrix keeps the layout of the system: its x rows hold
 * J_xx - J_xz H^-1 J_zx, its z rows and columns only a unit diagonal, so the
 * linear solve returns dx and dz = 0, and recover() writes dz.  The solver's
 * correction, line search, convergence tests and history are those of the
 * monolithic solve.
 *
 * Capture.  During an assembly that asks for it (AssemblyRequest::
 * condense_cell_local_fields) every matrix entry with a z row or a z column
 * goes to the record of the cell that holds the z DOF instead of the backend:
 * H_K, J_zx (every x column), J_xz (the x rows the assembler routes to this
 * rank).  The residual goes to the backend in full: the solver's norms and
 * line search read every row, and the condensed right-hand side and the
 * recovery read r_z from the residual the solver holds (with any residual
 * addition of the scheme, e.g. the old spatial residual of a trapezoidal
 * start), never from a cached kernel output.  A condensed assembly computes
 * each cell once, on its owner, and gives that rank every row of the cell: the
 * rank condenses the cell whole and sends every row it does not own (kernel
 * entries, Schur rows, the unit diagonal and residual of cell-local rows
 * another rank owns, right-hand-side shifts, the recovered correction) to its
 * owner point to point (setRouting).  The cell-local residual of a cell whose
 * rows another rank owns comes from that rank.  Recovery reads dx through the
 * ghosted read view of the owned cell.  No global gather and no complete cell
 * star around an owned row is needed; every physical contribution is
 * assembled once.
 *
 * H_K is factored by LU with partial pivoting (no inverse is formed).
 *
 * Not thread-safe: the condensed assembly runs on one assembly thread.
 */

#include "Assembly/GlobalSystemView.h"
#include "Core/Types.h"
#include "Systems/SystemCollectives.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace backends {
class GenericVector;
}
namespace systems {

/// What the last condensed assemblies did (rank-local counts).
struct CellLocalCondensationStatistics {
    std::size_t cells{0};                 ///< local cells holding cell-local DOFs
    std::size_t owned_cells{0};           ///< of those, cells whose cell-local DOFs are owned here
    std::size_t factored_cells{0};        ///< cells factored by the last condensed matrix assembly
    std::size_t schur_entries{0};         ///< Schur entries the last matrix assembly inserted
    std::size_t forwarded_matrix_entries{0}; ///< x-x entries passed to the backend by the last matrix assembly
    double condensation_seconds{0.0};     ///< factor + Schur + insertion time of the last matrix assembly
};

/**
 * @brief Per-cell elimination of cell-local fields (records, algebra, recovery)
 *
 * Built by FESystem::setup for an operator whose cell-local fields were
 * declared with FESystem::condenseCellLocalFields().
 */
class CellLocalCondensation {
public:
    /// @p cell_dofs: for every local cell (owned and ghost, by local cell id),
    /// the global indices of its cell-local DOFs; each DOF in exactly one cell.
    /// @p ranges: the global DOF range [begin, end) of each cell-local field.
    /// @p owns_row: whether this rank owns a global row (the assembler's rule).
    /// @p any_rank: true on every rank when the argument is true on any rank
    /// (collective; a singular cell block is then refused on every rank).
    CellLocalCondensation(std::vector<FieldId> fields,
                          std::vector<std::pair<GlobalIndex, GlobalIndex>> ranges,
                          const std::vector<std::vector<GlobalIndex>>& cell_dofs,
                          std::function<bool(GlobalIndex)> owns_row,
                          std::function<bool(bool)> any_rank = {});

    [[nodiscard]] std::span<const FieldId> fields() const noexcept { return fields_; }

    /**
     * @brief Condense each cell on the rank that computes it, route the rest
     *
     * A distributed condensed assembly computes every cell once, on the rank
     * @p condenses_cell names (its owner), and gives that rank every row of
     * it: the rank condenses the cell whole and sends the rows it does not own
     * (kernel entries, Schur rows, the unit diagonal and residual of cell-local
     * rows another rank owns, right-hand-side shifts) to their owners
     * (@p owner_of) point to point, so no complete cell star around an owned
     * row is needed.  The cell-local residual of a cell condensed here whose
     * cell-local rows another rank owns comes from that rank before a
     * right-hand side or a recovery, and the recovered correction goes back to
     * it.  Collective on @p comm.
     */
    void setRouting(const CollectiveCommunicator& comm, std::function<int(GlobalIndex)> owner_of,
                    const std::function<bool(std::size_t)>& condenses_cell);

    /// Whether @p dof (global) belongs to a cell-local field.
    [[nodiscard]] bool isCondensedDof(GlobalIndex dof) const noexcept
    {
        for (const auto& [begin, end] : ranges_) {
            if (dof >= begin && dof < end) {
                return true;
            }
        }
        return false;
    }

    /// The cell-local DOFs this rank owns (sorted).
    [[nodiscard]] std::span<const GlobalIndex> ownedCondensedDofs() const noexcept { return owned_dofs_; }

    /// Starts a condensed assembly: clears the blocks the request refills.
    void beginAssembly(bool matrix, bool vector);
    /**
     * @brief Capture the next condensed matrix assembly without condensing it
     *
     * The blocks stay as assembled (no factoring, no Schur rows, no unit
     * diagonal), the retained entries go to the matrix: with
     * addCapturedRowSums the row sums of the full matrix of that assembly
     * (e.g. a lumped mass).  A condensed solve needs a regular condensed
     * assembly afterwards.
     */
    void setCaptureOnly(bool capture_only) noexcept { capture_only_ = capture_only; }
    /// Adds to @p out the row sums of the captured blocks of the last
    /// condensed matrix assembly (J_xz on the retained rows, J_zx and H_K on
    /// the cell-local rows; the rows another rank owns go to it).  With the
    /// retained matrix's own row sums, the row sums of the full matrix.
    /// Collective.
    void addCapturedRowSums(backends::GenericVector& out) const;

    /// Factors each H_K and inserts the Schur rows and the unit z diagonal
    /// into @p matrix (still in its assembly phase).  After a matrix assembly.
    /// Collective: a singular cell block on any rank is refused on every rank.
    void finishMatrix(assembly::GlobalSystemView& matrix);

    /// Ends the vector part of a condensed assembly: routes the vector rows
    /// this rank does not own into @p vector of their owners.  Collective.
    void finishVector(assembly::GlobalSystemView& vector);

    /// Whether the records hold the factored blocks of a condensed matrix assembly.
    [[nodiscard]] bool hasFactorization() const noexcept { return factored_; }

    /**
     * @brief The right-hand side of the condensed solve from the residual
     *
     * On entry @p rhs holds the residual r of the solve (constrained rows as
     * the solver set them); on exit its x rows hold r_x - J_xz H^-1 r_z and its
     * owned z rows zero.  The shifts of retained rows other ranks own are
     * routed to them.  Collective (routing, vector assembly phases).
     */
    void applyToRightHandSide(backends::GenericVector& rhs) const;

    /**
     * @brief Write dz = H^-1 (r_z - J_zx dx) into the z rows of @p du
     *
     * @p du holds dx from the condensed solve, @p residual the residual r of
     * that solve.  Each cell is recovered where it was condensed; dz of rows
     * another rank owns goes to that rank.  Collective.
     */
    void recover(backends::GenericVector& du, backends::GenericVector& residual) const;

    /**
     * @brief Shift the diagonal of the cell-local rows of the factored blocks
     *
     * What a diagonal shift of the full Newton matrix does to its cell-local
     * rows (e.g. pseudo-transient continuation): H_K + D is refactored from
     * the assembled block (shifts accumulate until the next condensed matrix
     * assembly) and the Schur rows in @p matrix change by
     * -J_xz [(H_K + D)^-1 - H_K^-1] J_zx, so the condensed matrix, right-hand
     * side and recovery are those of the shifted full matrix.  The shift of
     * the retained rows is the caller's (they are rows of @p matrix).
     * @p owned_shift gives the added shift of a cell-local row this rank owns.
     * Collective.
     */
    void shiftCellLocalDiagonal(const std::function<Real(GlobalIndex)>& owned_shift,
                                assembly::GlobalSystemView& matrix);

    /// dz of every cell condensed here for the given r_z and dx (what
    /// recover() writes or sends to the owner), as (global z DOF, value)
    /// pairs: for checks.
    [[nodiscard]] std::vector<std::pair<GlobalIndex, Real>>
    recoveredValues(const std::function<Real(GlobalIndex)>& rz,
                    const std::function<Real(GlobalIndex)>& dx) const;

    [[nodiscard]] const CellLocalCondensationStatistics& statistics() const noexcept { return statistics_; }

    // ---- capture (CellLocalCondensationView) ----
    void captureMatrix(std::span<const GlobalIndex> rows,
                       std::span<const GlobalIndex> cols,
                       std::span<const Real> values,
                       assembly::GlobalSystemView* forward);
    void captureVector(std::span<const GlobalIndex> dofs,
                       std::span<const Real> values,
                       assembly::GlobalSystemView* forward);

private:
    struct Record {
        std::vector<GlobalIndex> z{};       ///< cell-local DOFs (global)
        std::size_t cell{0};                ///< local cell index
        bool owned{false};                  ///< z rows owned here
        bool condensed{false};              ///< condensed here (this rank computes the cell)
        bool matrix_touched{false};
        bool factored{false};
        std::vector<Real> H{};              ///< n x n row-major; LU in place after factoring
        std::vector<Real> H0{};             ///< H as assembled (the factored block is H0 + diag(shift))
        std::vector<Real> shift{};          ///< diagonal shift of the cell-local rows (shiftCellLocalDiagonal)
        std::vector<std::size_t> pivots{};
        std::vector<GlobalIndex> x_cols{};  ///< columns of J_zx
        std::vector<Real> Jzx{};            ///< column-major, n values per x column
        std::vector<Real> W{};              ///< H^-1 J_zx, column-major
        std::vector<GlobalIndex> x_rows{};  ///< rows of J_xz (as routed here)
        std::vector<Real> Jxz{};            ///< row-major, n values per x row
    };

    struct Slot {
        std::uint32_t record{0};
        std::uint32_t local{0};
    };

    [[nodiscard]] Slot slot(GlobalIndex dof) const;
    [[nodiscard]] std::size_t columnPosition(Record& rec, GlobalIndex col);
    [[nodiscard]] std::size_t rowPosition(Record& rec, GlobalIndex row);
    void factor(Record& rec) const;
    /// The Schur rows -J_xz W of a factored record (row-major, x_rows x x_cols).
    void schurRows(const Record& rec, std::vector<Real>& out) const;

    void solve(const Record& rec, std::span<Real> b) const;

    std::vector<FieldId> fields_{};
    std::vector<std::pair<GlobalIndex, GlobalIndex>> ranges_{};
    std::function<bool(GlobalIndex)> owns_row_{};
    std::function<bool(bool)> any_rank_{};
    std::vector<Record> records_{};
    std::unordered_map<GlobalIndex, Slot> slots_{};
    std::vector<GlobalIndex> owned_dofs_{};
    // Routing of the rows this rank does not own (per destination rank).
    struct Routed {
        std::vector<std::vector<GlobalIndex>> rows{};
        std::vector<std::vector<GlobalIndex>> cols{};
        std::vector<std::vector<Real>> values{};
        std::string failure{}; ///< A row without an owner (refused on every rank at delivery)
        void reset(int ranks);
        [[nodiscard]] bool empty() const noexcept;
    };
    CollectiveCommunicator comm_{};
    std::function<int(GlobalIndex)> owner_of_{};
    Routed routed_matrix_{};
    Routed routed_vector_{};
    void routeTo(Routed& routed, GlobalIndex row, GlobalIndex col, Real value) const;
    /// Adds @p values (rows x_rows, columns x_cols) of @p rec to @p matrix,
    /// routing the rows this rank does not own.
    void addRows(const Record& rec, std::span<const Real> values, assembly::GlobalSystemView& matrix,
                 Routed& routed) const;
    /// Exchanges @p routed (collective) and adds (or inserts) what this rank
    /// receives; a routing failure on any rank is refused on every rank.
    void deliver(Routed& routed, assembly::GlobalSystemView& out, bool matrix,
                 assembly::AddMode mode = assembly::AddMode::Add) const;
    // The cell-local residual of the cells condensed here whose rows another
    // rank owns: what this rank sends to and receives from each rank.
    std::vector<int> send_counts_{}, recv_counts_{}, send_displs_{}, recv_displs_{};
    std::vector<GlobalIndex> send_dofs_{};
    std::vector<GlobalIndex> recv_dofs_{};
    [[nodiscard]] std::unordered_map<GlobalIndex, Real>
    fetchCellLocalValues(const std::function<Real(GlobalIndex)>& owned_value) const;
    bool factored_{false};
    bool capturing_matrix_{false};
    bool capture_only_{false};
    bool capturing_vector_{false};
    CellLocalCondensationStatistics statistics_{};

    // capture scratch
    std::vector<char> row_is_z_{};
    std::vector<char> col_is_z_{};
    std::vector<GlobalIndex> fwd_rows_{};
    std::vector<GlobalIndex> fwd_cols_{};
    std::vector<std::size_t> fwd_row_index_{};
    std::vector<std::size_t> fwd_col_index_{};
    std::vector<Real> fwd_values_{};
};

/**
 * @brief The assembly view of a condensed assembly
 *
 * Entries with a cell-local row or column go to the condensation records; the
 * others to the backend views.  It exposes no resolved-entry layout, so
 * assembly inserts through the plain calls.  Inserting into, zeroing or
 * setting the diagonal of a cell-local row is refused.
 */
class CellLocalCondensationView final : public assembly::GlobalSystemView {
public:
    CellLocalCondensationView(CellLocalCondensation& condensation,
                              assembly::GlobalSystemView* matrix,
                              assembly::GlobalSystemView* vector);

    [[nodiscard]] assembly::InsertionCapabilities insertionCapabilities() const noexcept override
    {
        assembly::InsertionCapabilities caps{};
        caps.keeps_selected_unowned_rows = true;
        return caps;
    }
    [[nodiscard]] bool keepsUnownedRow(GlobalIndex global_row) const noexcept override
    {
        return condensation_->isCondensedDof(global_row);
    }

    void addMatrixEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> local_matrix,
                          assembly::AddMode mode = assembly::AddMode::Add) override;
    void addMatrixEntries(std::span<const GlobalIndex> row_dofs,
                          std::span<const GlobalIndex> col_dofs,
                          std::span<const Real> local_matrix,
                          assembly::AddMode mode = assembly::AddMode::Add) override;
    void addMatrixEntry(GlobalIndex row, GlobalIndex col, Real value,
                        assembly::AddMode mode = assembly::AddMode::Add) override;
    void setDiagonal(std::span<const GlobalIndex> dofs, std::span<const Real> values) override;
    void setDiagonal(GlobalIndex dof, Real value) override;
    void zeroRows(std::span<const GlobalIndex> rows, bool set_diagonal = true) override;

    [[nodiscard]] const void* matrixLayoutHandle() const noexcept override { return nullptr; }
    [[nodiscard]] const void* vectorLayoutHandle() const noexcept override { return nullptr; }

    void addVectorEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> local_vector,
                          assembly::AddMode mode = assembly::AddMode::Add) override;
    void addVectorEntry(GlobalIndex dof, Real value,
                        assembly::AddMode mode = assembly::AddMode::Add) override;
    void setVectorEntries(std::span<const GlobalIndex> dofs, std::span<const Real> values) override;
    void zeroVectorEntries(std::span<const GlobalIndex> dofs) override;
    [[nodiscard]] Real getVectorEntry(GlobalIndex dof) const override;

    void beginAssemblyPhase() override;
    void endAssemblyPhase() override;
    void finalizeAssembly() override;
    [[nodiscard]] assembly::AssemblyPhase getPhase() const noexcept override;
    [[nodiscard]] bool hasMatrix() const noexcept override { return matrix_ != nullptr; }
    [[nodiscard]] bool hasVector() const noexcept override { return vector_ != nullptr; }
    [[nodiscard]] GlobalIndex numRows() const noexcept override;
    [[nodiscard]] GlobalIndex numCols() const noexcept override;
    [[nodiscard]] bool isDistributed() const noexcept override;
    [[nodiscard]] std::string backendName() const override { return "CellLocalCondensationView"; }
    void zero() override;

private:
    void refuseCondensedRows(std::span<const GlobalIndex> dofs, const char* what) const;

    CellLocalCondensation* condensation_{nullptr};
    assembly::GlobalSystemView* matrix_{nullptr};
    assembly::GlobalSystemView* vector_{nullptr};
};

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_CELL_LOCAL_CONDENSATION_H
