/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Backends/Interfaces/BackendFactory.h"

#include "Core/FEException.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <new>
#include <vector>

#include "Backends/Interfaces/BackendKind.h"

#if defined(FE_HAS_EIGEN) && FE_HAS_EIGEN
#include "Backends/Eigen/EigenFactory.h"
#endif

#include "Backends/FSILS/FsilsFactory.h"

#if defined(FE_HAS_PETSC) && FE_HAS_PETSC
#include "Backends/PETSc/PetscFactory.h"
#endif

#if defined(FE_HAS_TRILINOS) && FE_HAS_TRILINOS
#include "Backends/Trilinos/TrilinosFactory.h"
#endif

namespace svmp {
namespace FE {
namespace backends {

#if FE_HAS_MPI
namespace {
int contextKey()
{
    // Duplication creates a new context. MPI releases its own attribute on free.
    static const int key = [] {
        int result;
        MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN,
            [](MPI_Comm, int, void* value, void*) {
                delete static_cast<std::uint64_t*>(value);
                return MPI_SUCCESS;
            }, &result, nullptr);
        return result;
    }();
    return key;
}

const std::uint64_t* registeredContext(MPI_Comm context)
{
    std::uint64_t* stamp = nullptr;
    int present = 0;
    MPI_Comm_get_attr(context, contextKey(), &stamp, &present);
    return present ? stamp : nullptr;
}

std::uint64_t vectorContext(MPI_Comm context, const systems::CollectiveCommunicator& comm,
                            bool fixed_library_context)
{
    int relation = MPI_UNEQUAL;
    if (context != MPI_COMM_NULL) MPI_Comm_compare(context, comm.native(), &relation);
    FE_THROW_IF(relation != MPI_IDENT && relation != MPI_CONGRUENT, InvalidArgumentException,
                "Backend vector communicator has different members or rank order");
    if (relation == MPI_IDENT || !comm.isParallel()) return 0;
    // PETSc and Tpetra choose a library-wide communicator for every factory.
    if (fixed_library_context) return 1;
    MPI_Comm_compare(context, MPI_COMM_WORLD, &relation);
    if (relation == MPI_IDENT) return 2;
    const auto* stamp = registeredContext(context);
    FE_THROW_IF(!stamp, InvalidArgumentException, "Backend vector communicator has no collective setup identity");
    return *stamp;
}
} // namespace

void BackendFactory::registerVectorCommunicator(MPI_Comm context)
{
    int relation;
    MPI_Comm_compare(context, MPI_COMM_WORLD, &relation);
    if (relation == MPI_IDENT || registeredContext(context)) return;
    const systems::CollectiveCommunicator comm(context);
    auto stamp = std::unique_ptr<std::uint64_t>(new (std::nothrow) std::uint64_t{});
    if (systems::collectiveAnyTrue(!stamp, comm)) throw std::bad_alloc();
    // Congruent groups have the same rank zero. Only that process issues the
    // sequence number; other ranks' handles and object creation order can differ.
    static std::atomic<std::uint64_t> next{3};
    if (comm.rank() == 0) *stamp = next.fetch_add(1, std::memory_order_relaxed);
    MPI_Bcast(stamp.get(), 1, MPI_UINT64_T, 0, context);
    const int rc = MPI_Comm_set_attr(context, contextKey(), stamp.get());
    if (rc == MPI_SUCCESS) (void)stamp.release();
    if (systems::collectiveAnyTrue(rc != MPI_SUCCESS, comm)) {
        if (rc == MPI_SUCCESS) MPI_Comm_delete_attr(context, contextKey());
        FE_THROW(InvalidArgumentException, "Failed to register backend communication context");
    }
}
#endif

const BackendFactory& BackendFactory::requireCompatibleVectorCreation(
    GlobalIndex size, const systems::CollectiveCommunicator& comm) const
{
    const BackendFactory* allocator = this;
    const FsilsFactory* fsils = nullptr;
    std::array<std::uint64_t, 4> identity{};
    std::exception_ptr failure;
    try {
        // Resolve locally before any rank can enter a backend collective.
        std::vector<const BackendFactory*> path;
        while (const auto* delegate = dynamic_cast<const VectorAllocationDelegate*>(allocator)) {
            FE_THROW_IF(std::find(path.begin(), path.end(), allocator) != path.end(), InvalidArgumentException,
                        "Cyclic backend vector allocation delegation");
            path.push_back(allocator);
            allocator = &delegate->vectorAllocationFactory();
        }
        fsils = dynamic_cast<const FsilsFactory*>(allocator);
        const auto* layout = fsils ? fsils->vectorLayout() : nullptr;
        bool fixed_context = false;
        std::uint64_t allocation = 0, context = 0;
        if (fsils) {
            FE_THROW_IF(comm.isParallel() && !layout, InvalidArgumentException,
                        "Distributed FSILS vector creation requires a prepared matrix layout");
            if (layout) {
                FE_THROW_IF(layout->global_dofs != size, InvalidArgumentException, "FSILS vector layout size mismatch");
                allocation = static_cast<std::uint64_t>(layout->dof); // Determines the halo message tag.
            }
        }
#if defined(FE_HAS_PETSC) && FE_HAS_PETSC
        if (const auto* petsc = dynamic_cast<const PetscFactory*>(allocator)) {
            fixed_context = true;
            allocation = petsc->createsGhostedVector(size);
        }
#endif
#if defined(FE_HAS_TRILINOS) && FE_HAS_TRILINOS
        if (const auto* trilinos = dynamic_cast<const TrilinosFactory*>(allocator)) {
            fixed_context = true;
            allocation = trilinos->createsGhostedVector(size);
        }
#endif
        // The native distributed factories above own concrete allocation plans.
        // A kind or communicator reported by an opaque factory cannot certify one.
        FE_THROW_IF(comm.isParallel() && !fsils && !fixed_context, InvalidArgumentException,
                    "Distributed vector creation requires a qualified native allocator or an explicit delegate");
#if FE_HAS_MPI
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        if (initialized) MPI_Finalized(&finalized);
        if (initialized && !finalized) {
            const auto native = layout ? layout->lhs.commu.comm : allocator->vectorCommunicator();
            context = vectorContext(native, comm, fixed_context);
        }
#endif
        identity = {static_cast<std::uint64_t>(allocator->backendKind()), fsils || fixed_context, allocation, context};
    } catch (...) {
        failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(failure, comm, "qualify backend vector creation");
    if (!systems::collectiveCanonicalWordsAgree(identity, comm, "backend vector creation"))
        FE_THROW(InvalidArgumentException, "Backend vector allocation, halo width or communication context differs across ranks");
    if (comm.isParallel() && fsils) fsils->requireCompatibleVectorHalo(comm);
    return *allocator;
}

std::unique_ptr<GenericMatrix>
BackendFactory::createMatrix(const sparsity::DistributedSparsityPattern&) const
{
    FE_THROW(NotImplementedException, "BackendFactory: distributed matrix creation not supported by this backend");
}

std::unique_ptr<GenericVector>
BackendFactory::createVector(GlobalIndex, GlobalIndex global_size) const
{
    return createVector(global_size);
}

std::unique_ptr<BackendFactory> BackendFactory::create(BackendKind kind)
{
    return create(kind, CreateOptions{});
}

std::unique_ptr<BackendFactory> BackendFactory::create(std::string_view name)
{
    return create(name, CreateOptions{});
}

std::unique_ptr<BackendFactory> BackendFactory::create(BackendKind kind, const CreateOptions& options)
{
    switch (kind) {
        case BackendKind::Eigen:
        #if defined(FE_HAS_EIGEN) && FE_HAS_EIGEN
            return std::make_unique<EigenFactory>();
        #else
            FE_THROW(NotImplementedException, "BackendFactory: Eigen backend not compiled (enable FE_ENABLE_EIGEN)");
        #endif

        case BackendKind::FSILS:
            FE_THROW_IF(options.dof_per_node <= 0, InvalidArgumentException,
                        "BackendFactory: fsils dof_per_node must be > 0");
#if defined(FE_HAS_MPI) && FE_HAS_MPI
            return std::make_unique<FsilsFactory>(options.dof_per_node, options.dof_permutation, options.mpi_comm);
#else
            return std::make_unique<FsilsFactory>(options.dof_per_node, options.dof_permutation);
#endif

        case BackendKind::PETSc:
        #if defined(FE_HAS_PETSC) && FE_HAS_PETSC
            return std::make_unique<PetscFactory>();
        #else
            FE_THROW(NotImplementedException, "BackendFactory: PETSc backend not compiled (enable FE_ENABLE_PETSC)");
        #endif

        case BackendKind::Trilinos:
        #if defined(FE_HAS_TRILINOS) && FE_HAS_TRILINOS
            return std::make_unique<TrilinosFactory>();
        #else
            FE_THROW(NotImplementedException, "BackendFactory: Trilinos backend not compiled (enable FE_ENABLE_TRILINOS)");
        #endif
        default:
            FE_THROW(InvalidArgumentException, "BackendFactory: unknown backend kind");
    }
}

std::unique_ptr<BackendFactory> BackendFactory::create(std::string_view name, const CreateOptions& options)
{
    const auto kind = backendKindFromString(name);
    FE_THROW_IF(!kind.has_value(), InvalidArgumentException,
                "BackendFactory: unknown backend name '" + std::string(name) + "'");
    return create(*kind, options);
}

} // namespace backends
} // namespace FE
} // namespace svmp
