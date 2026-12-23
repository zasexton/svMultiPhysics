/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_BACKENDS_FSILS_VECTOR_H
#define SVMP_FE_BACKENDS_FSILS_VECTOR_H

#include "Backends/Interfaces/GenericVector.h"
#include "Backends/FSILS/FsilsShared.h"

#include <memory>
#include <span>
#include <vector>

namespace svmp {
namespace FE {
namespace backends {

class FsilsVector final : public GenericVector {
public:
    explicit FsilsVector(GlobalIndex global_size);
    explicit FsilsVector(std::shared_ptr<const FsilsShared> shared);

    [[nodiscard]] BackendKind backendKind() const noexcept override { return BackendKind::FSILS; }
    [[nodiscard]] GlobalIndex size() const noexcept override { return global_size_; }
    [[nodiscard]] std::uint64_t valueRevision() const noexcept override { return value_revision_; }
    void markModified() noexcept override { ++value_revision_; }

    void zero() override;
    void set(Real value) override;
    void add(Real value) override;
    void scale(Real alpha) override;

    void copyFrom(const GenericVector& other) override;

    [[nodiscard]] Real dot(const GenericVector& other) const override;
    [[nodiscard]] Real norm() const override;

    void updateGhosts() override;
    [[nodiscard]] bool ghostUpdateRequiresCollectiveParticipation()
        const noexcept override
    {
        return shared_ != nullptr && shared_->lhs.commu.nTasks != 1;
    }

    /**
     * @brief Accumulate a raw contribution buffer and refresh ghost entries.
     *
     * Use this only for buffers that intentionally contain independently
     * assembled contributions on both owned and ghost entries. Ordinary solver
     * vectors should use updateGhosts() instead.
     */
    void accumulateRawContributionsAndUpdateGhosts();

    [[nodiscard]] std::unique_ptr<assembly::GlobalSystemView> createAssemblyView() override;
    [[nodiscard]] std::unique_ptr<assembly::GlobalSystemView>
    createGhostedReadView() override;

    [[nodiscard]] std::span<Real> localSpan() override;
    [[nodiscard]] std::span<const Real> localSpan() const override;
    [[nodiscard]] std::vector<GlobalIndex> ownedGlobalRows() const override;

    [[nodiscard]] const FsilsShared* shared() const noexcept { return shared_.get(); }
    /// Process-unique identity of this vector's own layout, for a vector built
    /// without an FSILS layout (its assembly views name the vector itself).
    [[nodiscard]] std::uint64_t ownLayoutStamp() const noexcept { return own_layout_stamp_; }
    [[nodiscard]] bool usesOwnedRowLayout() const noexcept;
    [[nodiscard]] bool ownsFeDof(GlobalIndex fe_dof) const noexcept;
    [[nodiscard]] std::vector<GlobalIndex> ownedFeDofs() const;

    [[nodiscard]] std::vector<Real>& data() noexcept
    {
        markModified();
        return data_;
    }
    [[nodiscard]] const std::vector<Real>& data() const noexcept { return data_; }

    // Resolve FE DOFs into backend-local vector entries directly from the
    // layout: per DOF a permutation read, a division by the block size and a
    // node-table read (FsilsShared::globalNodeToOld).  Nothing is stored, so
    // a lookup is never dearer than the resolution itself.
    void resolveEntries(std::span<const GlobalIndex> dofs,
                        std::span<GlobalIndex> resolved) const;

private:
    void exchangeOwnedHalo(bool owner_to_ghost_only);

    GlobalIndex global_size_{0};
    std::shared_ptr<const FsilsShared> shared_{};
    std::uint64_t own_layout_stamp_{nextFsilsLayoutStamp()};
    std::vector<Real> data_;
    mutable std::vector<double> halo_internal_work_{};
    std::uint64_t value_revision_{0};
};

} // namespace backends
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_BACKENDS_FSILS_VECTOR_H
