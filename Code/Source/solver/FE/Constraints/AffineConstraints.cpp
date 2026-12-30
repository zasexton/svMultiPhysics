/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "AffineConstraints.h"

#include "Backends/Interfaces/GenericVector.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <numeric>
#include <cmath>
#include <sstream>

namespace svmp {
namespace FE {
namespace constraints {

// ============================================================================
// ConstraintLine implementation
// ============================================================================

void ConstraintLine::mergeEntries() {
    if (entries.size() < 2) return;

    // Sort by master DOF
    std::sort(entries.begin(), entries.end());

    // Merge duplicates in place (same summation order as a separate pass)
    std::size_t merged = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (merged > 0 && entries[merged - 1].master_dof == entries[i].master_dof) {
            entries[merged - 1].weight += entries[i].weight;
        } else {
            entries[merged++] = entries[i];
        }
    }
    entries.resize(merged);

    // Remove entries with near-zero weight
    entries.erase(
        std::remove_if(entries.begin(), entries.end(),
                       [](const ConstraintEntry& e) {
                           return std::abs(e.weight) < 1e-15;
                       }),
        entries.end());
}

// ============================================================================
// AffineConstraints construction
// ============================================================================

std::uint64_t AffineConstraints::ContentEpochStamp::next() noexcept
{
    static std::atomic<std::uint64_t> counter{0u};
    return counter.fetch_add(1u, std::memory_order_relaxed) + 1u;
}

AffineConstraints::AffineConstraints() = default;

AffineConstraints::AffineConstraints(const AffineConstraintsOptions& options)
    : options_(options) {}

AffineConstraints::~AffineConstraints() = default;

AffineConstraints::AffineConstraints(AffineConstraints&& other) noexcept
    : options_(other.options_),
      is_closed_(other.is_closed_),
      constraint_layout_revision_(other.constraint_layout_revision_),
      building_lines_(std::move(other.building_lines_)),
      slave_dofs_(std::move(other.slave_dofs_)),
      slave_to_index_(std::move(other.slave_to_index_)),
      constrained_bitset_(std::move(other.constrained_bitset_)),
      constrained_bitset_max_dof_(other.constrained_bitset_max_dof_),
      entry_offsets_(std::move(other.entry_offsets_)),
      entries_(std::move(other.entries_)),
      inhomogeneities_(std::move(other.inhomogeneities_)),
      instantaneous_(std::move(other.instantaneous_)) {
    other.clear();
}

AffineConstraints& AffineConstraints::operator=(AffineConstraints&& other) noexcept {
    if (this == &other) {
        return *this;
    }

    renewContentEpoch();
    options_ = other.options_;
    is_closed_ = other.is_closed_;
    constraint_layout_revision_ = other.constraint_layout_revision_;
    building_lines_ = std::move(other.building_lines_);
    slave_dofs_ = std::move(other.slave_dofs_);
    slave_to_index_ = std::move(other.slave_to_index_);
    constrained_bitset_ = std::move(other.constrained_bitset_);
    constrained_bitset_max_dof_ = other.constrained_bitset_max_dof_;
    entry_offsets_ = std::move(other.entry_offsets_);
    entries_ = std::move(other.entries_);
    inhomogeneities_ = std::move(other.inhomogeneities_);
    instantaneous_ = std::move(other.instantaneous_);

    other.clear();
    return *this;
}

AffineConstraints::AffineConstraints(const AffineConstraints& other) = default;

AffineConstraints& AffineConstraints::operator=(const AffineConstraints& other) = default;

// ============================================================================
// Building phase
// ============================================================================

void AffineConstraints::addLine(GlobalIndex slave_dof) {
    renewContentEpoch();
    checkNotClosed();

    if (slave_dof < 0) {
        CONSTRAINT_THROW_DOF("Invalid negative DOF index", slave_dof);
    }

    auto it = building_lines_.find(slave_dof);
    if (it != building_lines_.end()) {
        if (!options_.allow_overwrite) {
            CONSTRAINT_THROW_DOF("DOF is already constrained", slave_dof);
        }
        // Clear existing entries if overwriting
        it->second.entries.clear();
        it->second.inhomogeneity = 0.0;
        it->second.instantaneous = false;
    } else {
        ConstraintLine line;
        line.slave_dof = slave_dof;
        building_lines_[slave_dof] = std::move(line);
    }
    bumpConstraintLayoutRevision();
}

void AffineConstraints::addLines(std::span<const GlobalIndex> slave_dofs) {
    for (GlobalIndex dof : slave_dofs) {
        addLine(dof);
    }
}

void AffineConstraints::addEntry(GlobalIndex slave_dof, GlobalIndex master_dof, double weight) {
    renewContentEpoch();
    checkNotClosed();

    if (std::abs(weight) < options_.zero_tolerance) {
        return;  // Skip near-zero weights
    }

    auto* line = findLine(slave_dof);
    if (!line) {
        CONSTRAINT_THROW_DOF("Constraint line not found for DOF", slave_dof);
    }

    // Check for self-reference
    if (master_dof == slave_dof) {
        CONSTRAINT_THROW_DOF("Constraint cannot reference itself as master", slave_dof);
    }

    line->entries.push_back({master_dof, weight});
    bumpConstraintLayoutRevision();
}

void AffineConstraints::addEntries(GlobalIndex slave_dof,
                                    std::span<const GlobalIndex> master_dofs,
                                    std::span<const double> weights) {
    if (master_dofs.size() != weights.size()) {
        CONSTRAINT_THROW("Master DOFs and weights arrays must have same size");
    }

    for (std::size_t i = 0; i < master_dofs.size(); ++i) {
        addEntry(slave_dof, master_dofs[i], weights[i]);
    }
}

void AffineConstraints::setInhomogeneity(GlobalIndex slave_dof, double value) {
    renewContentEpoch();
    checkNotClosed();

    auto* line = findLine(slave_dof);
    if (!line) {
        CONSTRAINT_THROW_DOF("Constraint line not found for DOF", slave_dof);
    }

    line->inhomogeneity = value;
}

void AffineConstraints::addInhomogeneity(GlobalIndex slave_dof, double value) {
    renewContentEpoch();
    checkNotClosed();

    auto* line = findLine(slave_dof);
    if (!line) {
        CONSTRAINT_THROW_DOF("Constraint line not found for DOF", slave_dof);
    }

    line->inhomogeneity += value;
}

void AffineConstraints::addConstraintLine(const ConstraintLine& line) {
    addLine(line.slave_dof);
    for (const auto& entry : line.entries) {
        addEntry(line.slave_dof, entry.master_dof, entry.weight);
    }
    setInhomogeneity(line.slave_dof, line.inhomogeneity);
    if (line.instantaneous) {
        setInstantaneous(line.slave_dof);
    }
}

void AffineConstraints::setInstantaneous(GlobalIndex slave_dof) {
    renewContentEpoch();
    checkNotClosed();

    auto* line = findLine(slave_dof);
    if (!line) {
        CONSTRAINT_THROW_DOF("Constraint line not found for DOF", slave_dof);
    }
    line->instantaneous = true;
}

bool AffineConstraints::isInstantaneous(GlobalIndex dof) const noexcept {
    if (!is_closed_) {
        const auto* line = findLine(dof);
        return line != nullptr && line->instantaneous;
    }
    const auto it = slave_to_index_.find(dof);
    return it != slave_to_index_.end() && instantaneous_[it->second];
}

void AffineConstraints::addDirichlet(GlobalIndex dof, double value) {
    renewContentEpoch();
    checkNotClosed();

    if (dof < 0) {
        CONSTRAINT_THROW_DOF("Invalid negative DOF index", dof);
    }

    auto it = building_lines_.find(dof);
    if (it == building_lines_.end()) {
        addLine(dof);
        setInhomogeneity(dof, value);
        return;
    }

    ConstraintLine& line = it->second;
    if (!line.entries.empty()) {
        // Strong Dirichlet data wins over derived master-bearing lines
        // (small-cut aggregation, hanging nodes): the prescribed value is
        // exact where given, and interface-tracking constraints cannot
        // reliably pre-exclude every strong-BC dof across band
        // reapplications (marker coverage, higher-order face nodes, and
        // field-local index permutations have each produced misses).
        line.entries.clear();
        line.inhomogeneity = value;
        bumpConstraintLayoutRevision();
        return;
    }

    const double existing = line.inhomogeneity;
    const double tol = std::max(1e-12, 10.0 * options_.zero_tolerance);
    const double scale = std::max(std::abs(existing), std::abs(value));
    if (std::abs(existing - value) > tol * scale) {
        if (!options_.allow_overwrite) {
            std::ostringstream oss;
            oss << "Conflicting Dirichlet constraints: existing=" << existing << ", new=" << value;
            CONSTRAINT_THROW_DOF(oss.str(), dof);
        }
    }

    // Keep the most recently provided value (useful if difference is only roundoff).
    line.inhomogeneity = value;
}

void AffineConstraints::addDirichlet(std::span<const GlobalIndex> dofs, double value) {
    for (GlobalIndex dof : dofs) {
        addDirichlet(dof, value);
    }
}

void AffineConstraints::addDirichlet(std::span<const GlobalIndex> dofs,
                                      std::span<const double> values) {
    if (dofs.size() != values.size()) {
        CONSTRAINT_THROW("DOFs and values arrays must have same size");
    }

    for (std::size_t i = 0; i < dofs.size(); ++i) {
        addDirichlet(dofs[i], values[i]);
    }
}

void AffineConstraints::addPeriodic(GlobalIndex slave_dof, GlobalIndex master_dof) {
    addLine(slave_dof);
    addEntry(slave_dof, master_dof, 1.0);
}

void AffineConstraints::merge(const AffineConstraints& other, bool overwrite) {
    renewContentEpoch();
    checkNotClosed();
    if (other.is_closed_) {
        CONSTRAINT_THROW("Cannot merge from closed AffineConstraints");
    }

    bool changed = false;
    for (const auto& [slave, line] : other.building_lines_) {
        auto it = building_lines_.find(slave);
        if (it != building_lines_.end()) {
            if (!overwrite) {
                CONSTRAINT_THROW_DOF("Conflict merging constraint for DOF", slave);
            }
        }
        if (overwrite || it == building_lines_.end()) {
            building_lines_[slave] = line;
            changed = true;
        }
    }
    if (changed) {
        bumpConstraintLayoutRevision();
    }
}

void AffineConstraints::clear() {
    renewContentEpoch();
    building_lines_.clear();
    slave_dofs_.clear();
    slave_to_index_.clear();
    constrained_bitset_.clear();
    constrained_bitset_max_dof_ = -1;
    entry_offsets_.clear();
    entries_.clear();
    inhomogeneities_.clear();
    instantaneous_.clear();
    is_closed_ = false;
    bumpConstraintLayoutRevision();
}

// ============================================================================
// Closing
// ============================================================================

void AffineConstraints::close() {
    if (is_closed_) {
        return;  // Already closed, no-op
    }
    renewContentEpoch();

    // Merge duplicates in all lines
    if (options_.merge_duplicates) {
        mergeAllDuplicates();
    }

    // Compute transitive closure
    computeTransitiveClosure();

    // Sort for deterministic results
    if (options_.deterministic_order) {
        sortConstraints();
    }

    // Build CSR storage
    buildCSRStorage();

    is_closed_ = true;
    bumpConstraintLayoutRevision();
}

void AffineConstraints::computeTransitiveClosure() {
    std::unordered_set<GlobalIndex> visiting;
    std::unordered_set<GlobalIndex> closed;

    // Once duplicates are merged, a line none of whose masters is itself
    // constrained is already closed: closeLine() would copy its entries and
    // re-merge an already sorted, duplicate-free list. Such lines can neither
    // close a cycle nor change, so they are skipped (their state is identical
    // either way). Without merge_duplicates, closeLine() is the first merge
    // and every line takes the full path.
    const bool skip_terminal_lines = options_.merge_duplicates;
    for (auto& [slave, line] : building_lines_) {
        if (skip_terminal_lines &&
            std::none_of(line.entries.begin(), line.entries.end(),
                         [this](const ConstraintEntry& entry) {
                             return building_lines_.find(entry.master_dof) !=
                                    building_lines_.end();
                         })) {
            continue;
        }
        if (closed.find(slave) == closed.end()) {
            closeLine(slave, visiting, closed);
        }
    }
}

void AffineConstraints::closeLine(GlobalIndex slave_dof,
                                   std::unordered_set<GlobalIndex>& visiting,
                                   std::unordered_set<GlobalIndex>& closed) {
    if (closed.find(slave_dof) != closed.end()) {
        return;  // Already closed
    }

    if (visiting.find(slave_dof) != visiting.end()) {
        // Cycle detected
        if (options_.detect_cycles) {
            // Build cycle path for error message
            std::vector<GlobalIndex> cycle;
            cycle.push_back(slave_dof);
            throw ConstraintCycleException(cycle, __FILE__, __LINE__);
        }
        return;
    }

    auto it = building_lines_.find(slave_dof);
    if (it == building_lines_.end()) {
        return;  // Not constrained
    }

    ConstraintLine& line = it->second;
    visiting.insert(slave_dof);

    // New entries after closure
    std::vector<ConstraintEntry> new_entries;
    double new_inhomogeneity = line.inhomogeneity;

    for (const auto& entry : line.entries) {
        GlobalIndex master = entry.master_dof;
        double weight = entry.weight;

        // Check if master is also constrained
        auto master_it = building_lines_.find(master);
        if (master_it != building_lines_.end()) {
            // Recursively close the master's constraint
            closeLine(master, visiting, closed);

            // Expand: slave = weight * (master's constraint)
            const ConstraintLine& master_line = master_it->second;

            // Add weighted contributions from master's masters
            for (const auto& master_entry : master_line.entries) {
                new_entries.push_back({
                    master_entry.master_dof,
                    weight * master_entry.weight
                });
            }

            // Add weighted master's inhomogeneity
            new_inhomogeneity += weight * master_line.inhomogeneity;
            line.instantaneous = line.instantaneous || master_line.instantaneous;
        } else {
            // Master is not constrained, keep entry as-is
            new_entries.push_back(entry);
        }
    }

    // Update the line with closed entries
    line.entries = std::move(new_entries);
    line.inhomogeneity = new_inhomogeneity;

    // Merge any duplicates created by expansion
    line.mergeEntries();

    visiting.erase(slave_dof);
    closed.insert(slave_dof);
}

void AffineConstraints::sortConstraints() {
    // Sort building_lines by slave DOF for deterministic iteration
    // (the map itself is unordered, so we sort when building CSR)
}

void AffineConstraints::mergeAllDuplicates() {
    for (auto& [slave, line] : building_lines_) {
        line.mergeEntries();
    }
}

void AffineConstraints::buildCSRStorage() {
    const std::size_t n_constraints = building_lines_.size();

    // Collect and sort slave DOFs
    slave_dofs_.clear();
    slave_dofs_.reserve(n_constraints);
    for (const auto& [slave, line] : building_lines_) {
        slave_dofs_.push_back(slave);
    }

    // Sort for deterministic order
    std::sort(slave_dofs_.begin(), slave_dofs_.end());

    // Build index map
    slave_to_index_.clear();
    slave_to_index_.reserve(slave_dofs_.size());
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        slave_to_index_[slave_dofs_[i]] = i;
    }

    // Count total entries
    std::size_t total_entries = 0;
    for (const auto& [slave, line] : building_lines_) {
        total_entries += line.entries.size();
    }

    // Build CSR storage
    entry_offsets_.clear();
    entry_offsets_.reserve(n_constraints + 1);
    entries_.clear();
    entries_.reserve(total_entries);
    inhomogeneities_.clear();
    inhomogeneities_.reserve(n_constraints);
    instantaneous_.clear();
    instantaneous_.reserve(n_constraints);

    entry_offsets_.push_back(0);
    for (GlobalIndex slave : slave_dofs_) {
        const ConstraintLine& line = building_lines_.at(slave);

        // Sort entries within line for determinism. Merged lines are already
        // strictly increasing, which sorting leaves unchanged; only other
        // lines (which may hold equal masters) need the sorted copy.
        const bool strictly_increasing =
            std::adjacent_find(line.entries.begin(), line.entries.end(),
                               [](const ConstraintEntry& a, const ConstraintEntry& b) {
                                   return !(a.master_dof < b.master_dof);
                               }) == line.entries.end();
        if (strictly_increasing) {
            entries_.insert(entries_.end(), line.entries.begin(), line.entries.end());
        } else {
            std::vector<ConstraintEntry> sorted_entries = line.entries;
            std::sort(sorted_entries.begin(), sorted_entries.end());
            for (const auto& entry : sorted_entries) {
                entries_.push_back(entry);
            }
        }
        entry_offsets_.push_back(static_cast<GlobalIndex>(entries_.size()));
        inhomogeneities_.push_back(line.inhomogeneity);
        instantaneous_.push_back(line.instantaneous);
    }

    // Build dense bitset for O(1) isConstrained() lookup
    if (!slave_dofs_.empty()) {
        constrained_bitset_max_dof_ = *std::max_element(slave_dofs_.begin(), slave_dofs_.end());
        constrained_bitset_.assign(static_cast<std::size_t>(constrained_bitset_max_dof_ + 1), false);
        for (const auto dof : slave_dofs_) {
            constrained_bitset_[static_cast<std::size_t>(dof)] = true;
        }
    } else {
        constrained_bitset_max_dof_ = -1;
        constrained_bitset_.clear();
    }

    // Clear building storage to free memory
    building_lines_.clear();
}

// ============================================================================
// Query
// ============================================================================

bool AffineConstraints::isConstrained(GlobalIndex dof) const noexcept {
    if (is_closed_) {
        if (dof >= 0 && dof <= constrained_bitset_max_dof_) {
            return constrained_bitset_[static_cast<std::size_t>(dof)];
        }
        return false;
    }
    return building_lines_.find(dof) != building_lines_.end();
}

bool AffineConstraints::hasConstrainedDofs(std::span<const GlobalIndex> dofs) const noexcept {
    // Fast path: if no constraints exist at all, skip per-DOF iteration.
    // This is called per-cell in the hot assembly loop; for unconstrained
    // problems (majority of test cases), this avoids ~8 bitset lookups per cell.
    if (slave_to_index_.empty()) return false;
    for (GlobalIndex dof : dofs) {
        if (isConstrained(dof)) {
            return true;
        }
    }
    return false;
}

std::optional<AffineConstraints::ConstraintView>
AffineConstraints::getConstraint(GlobalIndex dof) const {
    if (!is_closed_) {
        // Return view from building storage
        auto it = building_lines_.find(dof);
        if (it == building_lines_.end()) {
            return std::nullopt;
        }
        const ConstraintLine& line = it->second;
        return ConstraintView{
            line.slave_dof,
            std::span<const ConstraintEntry>(line.entries),
            line.inhomogeneity,
            line.instantaneous
        };
    }

    // Bitset pre-check: ~97% of DOFs are unconstrained, so this avoids
    // a hash-map lookup in the common case (O(1) dense bitset vs amortized
    // O(1) unordered_map with hashing overhead).
    if (dof < 0 || dof > constrained_bitset_max_dof_ ||
        !constrained_bitset_[static_cast<std::size_t>(dof)]) {
        return std::nullopt;
    }

    auto it = slave_to_index_.find(dof);
    if (it == slave_to_index_.end()) {
        return std::nullopt;
    }

    std::size_t idx = it->second;
    auto begin_offset = static_cast<std::size_t>(entry_offsets_[idx]);
    auto end_offset = static_cast<std::size_t>(entry_offsets_[idx + 1]);

    return ConstraintView{
        slave_dofs_[idx],
        std::span<const ConstraintEntry>(entries_.data() + begin_offset,
                                          end_offset - begin_offset),
        inhomogeneities_[idx],
        instantaneous_[idx]
    };
}

double AffineConstraints::getInhomogeneity(GlobalIndex dof) const noexcept {
    if (!is_closed_) {
        auto it = building_lines_.find(dof);
        if (it != building_lines_.end()) {
            return it->second.inhomogeneity;
        }
        return 0.0;
    }

    auto it = slave_to_index_.find(dof);
    if (it != slave_to_index_.end()) {
        return inhomogeneities_[it->second];
    }
    return 0.0;
}

std::vector<GlobalIndex> AffineConstraints::getConstrainedDofs() const {
    if (is_closed_) {
        return slave_dofs_;
    }

    std::vector<GlobalIndex> result;
    result.reserve(building_lines_.size());
    for (const auto& [slave, line] : building_lines_) {
        result.push_back(slave);
    }
    std::sort(result.begin(), result.end());
    return result;
}

ConstraintStatistics AffineConstraints::getStatistics() const {
    ConstraintStatistics stats;

    if (is_closed_) {
        stats.n_constraints = static_cast<GlobalIndex>(slave_dofs_.size());
        stats.total_entries = static_cast<GlobalIndex>(entries_.size());

        for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
            auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
            auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);
            std::size_t n_entries = end_offset - begin_offset;

            if (n_entries == 0) {
                ++stats.n_dirichlet;
            } else if (n_entries == 1 && inhomogeneities_[i] == 0.0 &&
                       std::abs(entries_[begin_offset].weight - 1.0) < 1e-15) {
                ++stats.n_simple_periodic;
            } else if (n_entries > 1) {
                ++stats.n_multipoint;
            }

            if (inhomogeneities_[i] != 0.0) {
                ++stats.n_inhomogeneous;
            }
        }
    } else {
        stats.n_constraints = static_cast<GlobalIndex>(building_lines_.size());

        for (const auto& [slave, line] : building_lines_) {
            stats.total_entries += static_cast<GlobalIndex>(line.entries.size());

            if (line.isDirichlet()) {
                ++stats.n_dirichlet;
            } else if (line.isSimplePeriodic()) {
                ++stats.n_simple_periodic;
            } else if (line.entries.size() > 1) {
                ++stats.n_multipoint;
            }

            if (!line.isHomogeneous()) {
                ++stats.n_inhomogeneous;
            }
        }
    }

    if (stats.n_constraints > 0) {
        stats.avg_masters_per_constraint =
            static_cast<double>(stats.total_entries) / static_cast<double>(stats.n_constraints);
    }

    return stats;
}

// ============================================================================
// Constraint application
// ============================================================================

void AffineConstraints::distribute(double* vec, GlobalIndex vec_size) const {
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distribute: constraints not closed");
    }

    // Process constraints in reverse topological order to handle chains
    // (but since we've computed closure, order doesn't matter)
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        GlobalIndex slave = slave_dofs_[i];
        if (slave >= vec_size) continue;

        auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);

        double value = inhomogeneities_[i];
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            GlobalIndex master = entries_[j].master_dof;
            if (master < vec_size) {
                value += entries_[j].weight * vec[master];
            }
        }
        vec[slave] = value;
    }
}

void AffineConstraints::distribute(backends::GenericVector& vec) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distribute: constraints not closed");
    }

    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "AffineConstraints::distribute: vector view");

    view->beginAssemblyPhase();
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave < 0 || slave >= vec.size()) {
            continue;
        }

        const auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        const auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);

        Real value = static_cast<Real>(inhomogeneities_[i]);
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            const GlobalIndex master = entries_[j].master_dof;
            if (master < 0 || master >= vec.size()) {
                continue;
            }
            value += static_cast<Real>(entries_[j].weight) * view->getVectorEntry(master);
        }

        view->addVectorEntry(slave, value, assembly::AddMode::Insert);
    }
    view->finalizeAssembly();
}

void AffineConstraints::updateGhostsAndDistribute(backends::GenericVector& vec) const
{
    vec.updateGhosts();
    if (empty()) {
        return;
    }
    distribute(vec);
}

void AffineConstraints::distributeHomogeneous(double* vec, GlobalIndex vec_size) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distributeHomogeneous: constraints not closed");
    }

    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        GlobalIndex slave = slave_dofs_[i];
        if (slave >= vec_size) continue;

        auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);

        double value = 0.0;
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            GlobalIndex master = entries_[j].master_dof;
            if (master < vec_size) {
                value += entries_[j].weight * vec[master];
            }
        }
        vec[slave] = value;
    }
}

void AffineConstraints::distributeHomogeneous(backends::GenericVector& vec) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distributeHomogeneous: constraints not closed");
    }

    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "AffineConstraints::distributeHomogeneous: vector view");

    view->beginAssemblyPhase();
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave < 0 || slave >= vec.size()) {
            continue;
        }

        const auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        const auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);

        Real value = 0.0;
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            const GlobalIndex master = entries_[j].master_dof;
            if (master < 0 || master >= vec.size()) {
                continue;
            }
            value += static_cast<Real>(entries_[j].weight) * view->getVectorEntry(master);
        }

        view->addVectorEntry(slave, value, assembly::AddMode::Insert);
    }
    view->finalizeAssembly();
}

bool AffineConstraints::hasMasterBearingLines() const noexcept
{
    for (std::size_t i = 0; i + 1 < entry_offsets_.size() && i < slave_dofs_.size(); ++i) {
        if (entry_offsets_[i + 1] > entry_offsets_[i]) {
            return true;
        }
    }
    return false;
}

void AffineConstraints::distributeMasterBearing(double* vec, GlobalIndex vec_size,
                                                MasterBearingLines lines) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distributeMasterBearing: constraints not closed");
    }

    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave >= vec_size) continue;

        const auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        const auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);
        if (begin_offset == end_offset) {
            continue;  // Dirichlet line: no masters, leave untouched.
        }
        if (lines == MasterBearingLines::TimeInvariant && instantaneous_[i]) {
            continue;  // Instantaneous line: the vector keeps its own value.
        }

        double value = inhomogeneities_[i];
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            const GlobalIndex master = entries_[j].master_dof;
            if (master < vec_size) {
                value += entries_[j].weight * vec[master];
            }
        }
        vec[slave] = value;
    }
}

void AffineConstraints::distributeMasterBearing(backends::GenericVector& vec,
                                                MasterBearingLines lines) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distributeMasterBearing: constraints not closed");
    }

    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "AffineConstraints::distributeMasterBearing: vector view");

    view->beginAssemblyPhase();
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave < 0 || slave >= vec.size()) {
            continue;
        }

        const auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        const auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);
        if (begin_offset == end_offset) {
            continue;  // Dirichlet line: no masters, leave untouched.
        }
        if (lines == MasterBearingLines::TimeInvariant && instantaneous_[i]) {
            continue;  // Instantaneous line: the vector keeps its own value.
        }

        Real value = static_cast<Real>(inhomogeneities_[i]);
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            const GlobalIndex master = entries_[j].master_dof;
            if (master < 0 || master >= vec.size()) {
                continue;
            }
            value += static_cast<Real>(entries_[j].weight) * view->getVectorEntry(master);
        }

        view->addVectorEntry(slave, value, assembly::AddMode::Insert);
    }
    view->finalizeAssembly();
}

void AffineConstraints::distributeMasterBearingHomogeneous(double* vec,
                                                           GlobalIndex vec_size) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distributeMasterBearingHomogeneous: constraints not closed");
    }

    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave >= vec_size) continue;

        const auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        const auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);
        if (begin_offset == end_offset) {
            continue;  // Dirichlet line: no masters, leave untouched.
        }
        if (instantaneous_[i]) {
            continue;  // Instantaneous line: the rate also carries W_dot m + g_dot.
        }

        double value = 0.0;
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            const GlobalIndex master = entries_[j].master_dof;
            if (master < vec_size) {
                value += entries_[j].weight * vec[master];
            }
        }
        vec[slave] = value;
    }
}

void AffineConstraints::distributeMasterBearingHomogeneous(backends::GenericVector& vec) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot distributeMasterBearingHomogeneous: constraints not closed");
    }

    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(),
                      "AffineConstraints::distributeMasterBearingHomogeneous: vector view");

    view->beginAssemblyPhase();
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave < 0 || slave >= vec.size()) {
            continue;
        }

        const auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        const auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);
        if (begin_offset == end_offset) {
            continue;  // Dirichlet line: no masters, leave untouched.
        }
        if (instantaneous_[i]) {
            continue;  // Instantaneous line: the rate also carries W_dot m + g_dot.
        }

        Real value = 0.0;
        for (std::size_t j = begin_offset; j < end_offset; ++j) {
            const GlobalIndex master = entries_[j].master_dof;
            if (master < 0 || master >= vec.size()) {
                continue;
            }
            value += static_cast<Real>(entries_[j].weight) * view->getVectorEntry(master);
        }

        view->addVectorEntry(slave, value, assembly::AddMode::Insert);
    }
    view->finalizeAssembly();
}

void AffineConstraints::setConstrainedValues(double* vec, GlobalIndex vec_size) const {
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot set constrained values: constraints not closed");
    }

    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        GlobalIndex slave = slave_dofs_[i];
        if (slave < vec_size) {
            vec[slave] = inhomogeneities_[i];
        }
    }
}

void AffineConstraints::setConstrainedValues(backends::GenericVector& vec) const
{
    if (!is_closed_) {
        CONSTRAINT_THROW("Cannot set constrained values: constraints not closed");
    }

    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "AffineConstraints::setConstrainedValues: vector view");

    view->beginAssemblyPhase();
    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        const GlobalIndex slave = slave_dofs_[i];
        if (slave < 0 || slave >= vec.size()) {
            continue;
        }
        view->addVectorEntry(slave, static_cast<Real>(inhomogeneities_[i]), assembly::AddMode::Insert);
    }
    view->finalizeAssembly();
}

// ============================================================================
// Inhomogeneity updates
// ============================================================================

void AffineConstraints::updateInhomogeneity(GlobalIndex dof, double value) {
    renewContentEpoch();
    if (!is_closed_) {
        auto* line = findLine(dof);
        if (!line) {
            CONSTRAINT_THROW_DOF("Constraint not found for DOF", dof);
        }
        line->inhomogeneity = value;
        return;
    }

    auto it = slave_to_index_.find(dof);
    if (it == slave_to_index_.end()) {
        CONSTRAINT_THROW_DOF("Constraint not found for DOF", dof);
    }
    inhomogeneities_[it->second] = value;
}

void AffineConstraints::updateInhomogeneities(std::span<const GlobalIndex> dofs,
                                               std::span<const double> values) {
    if (dofs.size() != values.size()) {
        CONSTRAINT_THROW("DOFs and values arrays must have same size");
    }

    for (std::size_t i = 0; i < dofs.size(); ++i) {
        updateInhomogeneity(dofs[i], values[i]);
    }
}

void AffineConstraints::clearInhomogeneities() {
    renewContentEpoch();
    if (!is_closed_) {
        for (auto& [slave, line] : building_lines_) {
            line.inhomogeneity = 0.0;
        }
        return;
    }

    std::fill(inhomogeneities_.begin(), inhomogeneities_.end(), 0.0);
}

// ============================================================================
// Validation
// ============================================================================

ValidationResult AffineConstraints::validate() const {
    ValidationResult result;

    // Check for negative DOF indices
    for (const auto& [slave, line] : building_lines_) {
        if (slave < 0) {
            result.valid = false;
            result.error_message = "Negative slave DOF index: " + std::to_string(slave);
            result.problematic_dofs.push_back(slave);
            return result;
        }

        for (const auto& entry : line.entries) {
            if (entry.master_dof < 0) {
                result.valid = false;
                result.error_message = "Negative master DOF index in constraint for DOF " +
                                       std::to_string(slave);
                result.problematic_dofs.push_back(slave);
                return result;
            }
            if (entry.master_dof == slave) {
                result.valid = false;
                result.error_message = "Self-reference in constraint for DOF " +
                                       std::to_string(slave);
                result.problematic_dofs.push_back(slave);
                return result;
            }
        }
    }

    // Check for cycles using DFS
    if (options_.detect_cycles && !is_closed_) {
        std::unordered_set<GlobalIndex> visited;
        std::unordered_set<GlobalIndex> rec_stack;

        std::function<bool(GlobalIndex, std::vector<GlobalIndex>&)> has_cycle =
            [&](GlobalIndex dof, std::vector<GlobalIndex>& path) -> bool {
            visited.insert(dof);
            rec_stack.insert(dof);
            path.push_back(dof);

            auto it = building_lines_.find(dof);
            if (it != building_lines_.end()) {
                for (const auto& entry : it->second.entries) {
                    GlobalIndex master = entry.master_dof;
                    if (building_lines_.find(master) != building_lines_.end()) {
                        if (rec_stack.find(master) != rec_stack.end()) {
                            // Found cycle
                            path.push_back(master);
                            return true;
                        }
                        if (visited.find(master) == visited.end()) {
                            if (has_cycle(master, path)) {
                                return true;
                            }
                        }
                    }
                }
            }

            path.pop_back();
            rec_stack.erase(dof);
            return false;
        };

        for (const auto& [slave, line] : building_lines_) {
            if (visited.find(slave) == visited.end()) {
                std::vector<GlobalIndex> path;
                if (has_cycle(slave, path)) {
                    result.valid = false;
                    result.error_message = "Constraint cycle detected";
                    result.problematic_dofs = path;
                    return result;
                }
            }
        }
    }

    return result;
}

// ============================================================================
// Iteration
// ============================================================================

void AffineConstraints::forEach(std::function<void(const ConstraintView&)> callback) const {
    if (!is_closed_) {
        for (const auto& [slave, line] : building_lines_) {
            ConstraintView view{
                line.slave_dof,
                std::span<const ConstraintEntry>(line.entries),
                line.inhomogeneity,
                line.instantaneous
            };
            callback(view);
        }
        return;
    }

    for (std::size_t i = 0; i < slave_dofs_.size(); ++i) {
        auto begin_offset = static_cast<std::size_t>(entry_offsets_[i]);
        auto end_offset = static_cast<std::size_t>(entry_offsets_[i + 1]);

        ConstraintView view{
            slave_dofs_[i],
            std::span<const ConstraintEntry>(entries_.data() + begin_offset,
                                              end_offset - begin_offset),
            inhomogeneities_[i],
            instantaneous_[i]
        };
        callback(view);
    }
}

// ============================================================================
// Options
// ============================================================================

void AffineConstraints::setOptions(const AffineConstraintsOptions& options) {
    renewContentEpoch();
    checkNotClosed();
    options_ = options;
    bumpConstraintLayoutRevision();
}

// ============================================================================
// Internal helpers
// ============================================================================

void AffineConstraints::checkNotClosed() const {
    if (is_closed_) {
        CONSTRAINT_THROW("Cannot modify closed AffineConstraints");
    }
}

void AffineConstraints::checkClosed() const {
    if (!is_closed_) {
        CONSTRAINT_THROW("AffineConstraints must be closed for this operation");
    }
}

ConstraintLine& AffineConstraints::getOrCreateLine(GlobalIndex slave_dof) {
    auto it = building_lines_.find(slave_dof);
    if (it == building_lines_.end()) {
        ConstraintLine line;
        line.slave_dof = slave_dof;
        building_lines_[slave_dof] = std::move(line);
        bumpConstraintLayoutRevision();
        return building_lines_[slave_dof];
    }
    return it->second;
}

ConstraintLine* AffineConstraints::findLine(GlobalIndex slave_dof) {
    auto it = building_lines_.find(slave_dof);
    if (it != building_lines_.end()) {
        return &it->second;
    }
    return nullptr;
}

const ConstraintLine* AffineConstraints::findLine(GlobalIndex slave_dof) const {
    auto it = building_lines_.find(slave_dof);
    if (it != building_lines_.end()) {
        return &it->second;
    }
    return nullptr;
}

ConstraintSemanticFingerprint constraintSemanticFingerprint(
    const AffineConstraints& affine_constraints)
{
    ConstraintSemanticFingerprint fingerprint;
    WordPairDigest digest(kWordsShortBasis);

    affine_constraints.forEach(
        [&](const AffineConstraints::ConstraintView& line) {
            digest.append(std::uint64_t{0xa0761d6478bd642fULL});
            digest.append(static_cast<std::uint64_t>(line.slave_dof));
            digest.append(static_cast<Real>(line.inhomogeneity));
            digest.append(static_cast<std::uint64_t>(line.entries.size()));
            ++fingerprint.line_count;
            for (const auto& entry : line.entries) {
                digest.append(static_cast<std::uint64_t>(entry.master_dof));
                digest.append(static_cast<Real>(entry.weight));
                ++fingerprint.entry_count;
            }
        });
    digest.append(fingerprint.line_count);
    digest.append(fingerprint.entry_count);
    const auto words = digest.value();
    fingerprint.hash_a = words[0];
    fingerprint.hash_b = words[1];
    return fingerprint;
}

} // namespace constraints
} // namespace FE
} // namespace svmp
