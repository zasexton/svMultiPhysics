/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Backends/FSILS/FsilsFactory.h"

#include "Backends/FSILS/FsilsLinearSolver.h"
#include "Backends/FSILS/FsilsMatrix.h"
#include "Backends/FSILS/FsilsVector.h"

#include "Core/FEException.h"
#include "Sparsity/DistributedSparsityPattern.h"
#include "Systems/SystemCollectives.h"

#include <limits>

namespace svmp {
namespace FE {
namespace backends {

std::unique_ptr<GenericMatrix>
FsilsFactory::createMatrix(const sparsity::SparsityPattern& sparsity) const
{
#if defined(FE_HAS_MPI) && FE_HAS_MPI
    auto mat = std::make_unique<FsilsMatrix>(sparsity, dof_per_node_, dof_permutation_, comm_);
#else
    auto mat = std::make_unique<FsilsMatrix>(sparsity, dof_per_node_, dof_permutation_);
#endif
#if FE_HAS_MPI
    if (mat->shared()->lhs.commu.nTasks > 1) registerVectorCommunicator(mat->shared()->lhs.commu.comm);
#endif
    cached_shared_ = mat->shared();
    return mat;
}

std::unique_ptr<GenericMatrix>
FsilsFactory::createMatrix(const sparsity::DistributedSparsityPattern& sparsity) const
{
#if defined(FE_HAS_MPI) && FE_HAS_MPI
    auto mat = std::make_unique<FsilsMatrix>(sparsity, dof_per_node_, dof_permutation_, comm_);
#else
    auto mat = std::make_unique<FsilsMatrix>(sparsity, dof_per_node_, dof_permutation_);
#endif
#if FE_HAS_MPI
    if (mat->shared()->lhs.commu.nTasks > 1) registerVectorCommunicator(mat->shared()->lhs.commu.comm);
#endif
    cached_shared_ = mat->shared();
    return mat;
}

std::unique_ptr<GenericVector> FsilsFactory::createVector(GlobalIndex size) const
{
    if (cached_shared_) {
        FE_THROW_IF(size != cached_shared_->global_dofs, InvalidArgumentException,
                    "FsilsFactory::createVector: size mismatch with last FSILS matrix");
        return std::make_unique<FsilsVector>(cached_shared_);
    }
    return std::make_unique<FsilsVector>(size);
}

std::unique_ptr<GenericVector>
FsilsFactory::createVector(GlobalIndex local_size, GlobalIndex global_size) const
{
    if (!cached_shared_) {
        // Fall back to a local-only vector when no FSILS layout is known.
        // For distributed FSILS runs, createMatrix(DistributedSparsityPattern) must be called first.
        return std::make_unique<FsilsVector>(global_size);
    }

    FE_THROW_IF(global_size != cached_shared_->global_dofs, InvalidArgumentException,
                "FsilsFactory::createVector: global_size mismatch with last FSILS matrix");
    FE_THROW_IF(local_size != static_cast<GlobalIndex>(cached_shared_->dof) *
                                 static_cast<GlobalIndex>(cached_shared_->lhs.nNo),
                InvalidArgumentException,
                "FsilsFactory::createVector: local_size must equal dof * lhs.nNo for FSILS overlap vectors");
    return std::make_unique<FsilsVector>(cached_shared_);
}

void FsilsFactory::requireCompatibleVectorHalo(const systems::CollectiveCommunicator& comm) const
{
#if FE_HAS_MPI
    struct Rows {
        std::vector<int> counts, offsets;
        std::vector<GlobalIndex> values;
    };
    Rows send, receive;
    std::vector<int> incoming_counts;
    std::vector<GlobalIndex> incoming_rows;
    std::exception_ptr failure;
    try {
        FE_CHECK_NOT_NULL(cached_shared_.get(), "FSILS vector halo layout");
        const auto& layout = *cached_shared_;
        layout.requireCompleteVectorPermutation();
        const auto ranks = static_cast<std::size_t>(comm.size());
        const auto& lhs = layout.lhs;
        const auto& peers = lhs.owned_halo_neighbor_ranks;
        FE_THROW_IF(!lhs.owned_row_operator || lhs.commu.task != comm.rank() || lhs.commu.nTasks != comm.size() ||
                    layout.dof <= 0 || lhs.owned_halo_send_nodes.size() != peers.size() ||
                    lhs.owned_halo_recv_nodes.size() != peers.size(), InvalidArgumentException,
                    "Invalid FSILS owned-to-ghost routing metadata");
        const auto pack = [&](const auto& lists, bool sending) {
            Rows rows;
            rows.counts.assign(ranks, 0);
            rows.offsets.assign(ranks, 0);
            for (std::size_t i = 0; i < peers.size(); ++i) {
                const auto peer = peers[i];
                FE_THROW_IF(peer < 0 || peer >= comm.size() || peer == comm.rank() ||
                            (i && peer <= peers[i - 1]), InvalidArgumentException, "Invalid FSILS halo neighbor");
                const auto rank = static_cast<std::size_t>(peer);
                const auto& nodes = lists[i];
                const std::size_t limit = std::numeric_limits<int>::max();
                FE_THROW_IF(nodes.size() > (limit - rows.values.size()) / static_cast<std::size_t>(layout.dof), InvalidArgumentException,
                            "FSILS halo row count exceeds the MPI range");
                rows.offsets[rank] = static_cast<int>(rows.values.size());
                rows.counts[rank] = static_cast<int>(nodes.size()) * layout.dof;
                // Native halo messages visit internal node, then component, in this order.
                for (const auto internal : nodes) {
                    FE_THROW_IF(internal < 0 || static_cast<std::size_t>(internal) >= layout.old_of_internal.size() ||
                                (internal < lhs.mynNo) != sending, InvalidArgumentException, "Invalid FSILS halo node");
                    const int old = layout.old_of_internal[static_cast<std::size_t>(internal)];
                    for (int c = 0; c < layout.dof; ++c) rows.values.push_back(layout.publicRow(old, c));
                }
            }
            return rows;
        };
        send = pack(lhs.owned_halo_send_nodes, true);
        receive = pack(lhs.owned_halo_recv_nodes, false);
        incoming_counts.resize(ranks);
        incoming_rows.resize(receive.values.size());
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, "prepare FSILS halo FE row identities");
    // Exchange metadata on the trusted caller context. No native halo is entered.
    MPI_Alltoall(send.counts.data(), 1, MPI_INT, incoming_counts.data(), 1, MPI_INT, comm.native());
    if (systems::collectiveAnyTrue(incoming_counts != receive.counts, comm))
        FE_THROW(InvalidArgumentException, "FSILS halo neighbor message sizes differ across ranks");
    MPI_Alltoallv(send.values.data(), send.counts.data(), send.offsets.data(), MPI_INT64_T,
                  incoming_rows.data(), receive.counts.data(), receive.offsets.data(), MPI_INT64_T, comm.native());
    if (systems::collectiveAnyTrue(incoming_rows != receive.values, comm))
        FE_THROW(InvalidArgumentException, "FSILS halo sends and receives identify different global FE rows");
#else
    (void)comm;
#endif
}

std::unique_ptr<LinearSolver>
FsilsFactory::createLinearSolver(const SolverOptions& options) const
{
    if (options.mixed_block_layout.has_value()) {
        const auto contract_error =
            validateFsilsMixedLayoutContract(*options.mixed_block_layout,
                                             dof_per_node_);
        FE_THROW_IF(!contract_error.empty(), InvalidArgumentException,
                    "FsilsFactory::createLinearSolver: " + contract_error);
    }
    return std::make_unique<FsilsLinearSolver>(options);
}

} // namespace backends
} // namespace FE
} // namespace svmp
