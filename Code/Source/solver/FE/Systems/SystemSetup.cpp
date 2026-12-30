/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/FESystem.h"
#include "Systems/CellLocalCondensation.h"
#include "Systems/GlobalRowKernel.h"
#include "Systems/SystemCollectives.h"
#include "Systems/GlobalKernelStateProvider.h"
#include "Systems/MaterialStateProvider.h"
#include "Systems/OperatorBackends.h"
#include "Systems/TimeSeries.h"

#include "Backends/Interfaces/DofPermutation.h"
#include "Backends/Utils/BackendOptions.h"

#include "Assembly/Assembler.h"
#include "Assembly/AssemblyKernel.h"
#include "Assembly/AssemblerSelection.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/CutFieldDofMaps.h"
#include "Constraints/BoundaryFieldTrace.h"
#include "Assembly/MatrixFreeAssembler.h"

#include "Basis/BasisCache.h"
#include "Basis/LagrangeBasis.h"
#include "Basis/SerendipityBasis.h"
#include "Basis/SpectralBasis.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Basis/VectorBasis.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Core/InterfaceMesh.h"
#include "Systems/MeshSearchAccess.h"
#endif

#include "Constraints/GaugeDiagnostics.h"
#include "Constraints/GlobalConstraint.h"
#include "Constraints/NormalComponentConstraint.h"
#include "Constraints/ParallelConstraints.h"

#include "Constraints/SupportRestrictionConstraint.h"
#include "Forms/SymbolicDifferentiation.h"
#include "Constraints/SystemConstraints.h"

#include "Analysis/TopologyAnalysisContext.h"

#include "Sparsity/ConstraintSparsityAugmenter.h"
#include "Sparsity/DistributedSparsityPattern.h"

#include "Systems/SystemsExceptions.h"

#include "Spaces/FunctionSpace.h"
#include "Spaces/CompositeSpace.h"
#include "Spaces/MixedSpace.h"
#include "Spaces/GlobalSpace.h"
#include "Spaces/MortarSpace.h"
#include "Spaces/ProductSpace.h"

#include "Dofs/EntityDofMap.h"

#include "Elements/ReferenceElement.h"
#include "Elements/LagrangeElement.h"

#include "Quadrature/QuadratureFactory.h"

#include "Core/FEConfig.h"
#include "Core/HaloDiagnostics.h"
#include "Core/KernelTrace.h"
#include "Core/MpiCollectiveTrace.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/JIT/JITCacheKey.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Core/EnvironmentNames.h"
#include "Core/Logger.h"
#include "Core/LogRecord.h"
#include "Core/WordDigest.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#if FE_HAS_MPI
#  include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace systems {

namespace {

// Return point-evaluation locations in the actual basis order. Modal DOFs
// have no such location and cannot be used as a nodal gauge restriction.
std::span<const math::Vector<Real,3>> gaugeInterpolationNodes(
    const basis::BasisFunction& basis, std::vector<math::Vector<Real,3>>& tensor_nodes)
{
    if (const auto* p = dynamic_cast<const basis::LagrangeBasis*>(&basis)) return p->nodes();
    if (const auto* p = dynamic_cast<const basis::SerendipityBasis*>(&basis)) return p->nodes();
    const auto* spectral = dynamic_cast<const basis::SpectralBasis*>(&basis);
    if (!spectral) return {};
    if (!spectral->interpolation_nodes().empty()) return spectral->interpolation_nodes();
    const auto& axis = spectral->nodes_1d();
    if (axis.empty()) return {};
    tensor_nodes.assign(spectral->size(), {});
    for (std::size_t i = 0; i < tensor_nodes.size(); ++i) {
        auto index = i;
        for (int d = 0; d < spectral->dimension(); ++d) {
            tensor_nodes[i][d] = axis[index % axis.size()];
            index /= axis.size();
        }
    }
    return tensor_nodes;
}

void coordinateConstraintPrepublicationFailure(
    const FESystem& system,
    const std::exception_ptr& local_exception,
    std::string_view phase)
{
    if (!collectiveAnyTrue(local_exception != nullptr, activeCollectiveCommunicator(system),
                           "SystemSetup::coordinateConstraintPrepublicationFailure")) {
        return;
    }
    rethrowLocalOrThrowRemote(local_exception, RemoteRankFailure::Kind::Runtime, [&] {
        return "FESystem: diagnostic=distributed_constraint_phase_failure phase='" +
               std::string(phase) +
               "' another communicator rank rejected its local constraint state";
    });
}

template <typename Callback>
void runCoordinatedConstraintPhase(
    const FESystem& system,
    std::string_view phase,
    Callback&& callback)
{
    std::exception_ptr local_exception;
    try {
        callback();
    } catch (...) {
        local_exception = std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        system, local_exception, phase);
}

template <typename DefinitionContainer>
[[nodiscard]] std::uint64_t constraintCallbackSequenceSignature(
    const DefinitionContainer& definitions,
    std::uint64_t domain) noexcept
{
    constexpr std::uint64_t offset = 14695981039346656037ull;
    constexpr std::uint64_t prime = 1099511628211ull;
    std::uint64_t signature = offset;
    const auto mix = [&](std::uint64_t value) {
        for (unsigned int byte = 0u; byte < 8u; ++byte) {
            signature ^=
                (value >> (byte * 8u)) & std::uint64_t{0xff};
            signature *= prime;
        }
    };
    mix(domain);
    mix(static_cast<std::uint64_t>(definitions.size()));
    for (std::size_t index = 0u;
         index < definitions.size();
         ++index) {
        const auto& definition = definitions[index];
        mix(static_cast<std::uint64_t>(index));
        if (!definition) {
            mix(0u);
            continue;
        }
        mix(1u);
        mix(definition->isTimeDependent() ? 1u : 0u);
        const char* type_name = typeid(*definition).name();
        while (*type_name != '\0') {
            signature ^=
                static_cast<unsigned char>(*type_name++);
            signature *= prime;
        }
        mix(std::uint64_t{0xff});
    }
    return signature;
}

struct ExteriorBoundaryMeasurePolicyTableSignature {
    std::uint64_t count{0u};
    std::uint64_t digest{14695981039346656037ull};
};

// SVMP_INCREMENTAL_REBUILD_SELF_CHECK also checks the kept constraint state:
// a rebuild that would keep its closed constraint state rebuilds it in full
// instead and throws unless the two closed sets agree line for line.
[[nodiscard]] bool constraintStateSelfCheckEnabled()
{
    static const bool enabled =
        environment::enabled("SVMP_INCREMENTAL_REBUILD_SELF_CHECK");
    return enabled;
}

// The first difference of two closed constraint sets, line for line (slave,
// value and flag, then each master and weight, values by their bits), then
// in their semantic fingerprints; empty when they agree.
[[nodiscard]] std::string firstClosedConstraintSetDifference(
    const constraints::AffineConstraints& kept,
    const constraints::AffineConstraints& rebuilt)
{
    struct Line {
        GlobalIndex slave{-1};
        std::uint64_t value{0u};
        bool instantaneous{false};
        std::vector<std::pair<GlobalIndex, std::uint64_t>> entries{};

        [[nodiscard]] bool operator==(const Line&) const = default;
    };
    const auto lines_of = [](const constraints::AffineConstraints& set) {
        std::vector<Line> lines;
        set.forEach([&](const constraints::AffineConstraints::ConstraintView& view) {
            Line line;
            line.slave = view.slave_dof;
            line.value = canonicalRealWord(view.inhomogeneity);
            line.instantaneous = view.instantaneous;
            line.entries.reserve(view.entries.size());
            for (const auto& entry : view.entries) {
                line.entries.emplace_back(entry.master_dof, canonicalRealWord(entry.weight));
            }
            lines.push_back(std::move(line));
        });
        return lines;
    };
    if (!kept.isClosed() || !rebuilt.isClosed()) {
        return "a set is not closed";
    }
    const auto a = lines_of(kept);
    const auto b = lines_of(rebuilt);
    if (a.size() != b.size()) {
        return "line count " + std::to_string(a.size()) + " kept, " +
               std::to_string(b.size()) + " rebuilt";
    }
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (!(a[i] == b[i])) {
            return "line " + std::to_string(i) + " (slave " +
                   std::to_string(a[i].slave) + " kept, " +
                   std::to_string(b[i].slave) + " rebuilt)";
        }
    }
    if (!(constraints::constraintSemanticFingerprint(kept) ==
          constraints::constraintSemanticFingerprint(rebuilt))) {
        return "semantic fingerprint";
    }
    return {};
}

[[nodiscard]] ExteriorBoundaryMeasurePolicyTableSignature
exteriorBoundaryMeasurePolicyTableSignature(
    const FESystem& system)
{
    constexpr std::uint64_t prime = 1099511628211ull;
    auto policies =
        system.exteriorBoundaryMeasurePolicies();
    std::vector<const ExteriorBoundaryMeasurePolicy*> ordered;
    ordered.reserve(policies.size());
    for (const auto& policy : policies) {
        ordered.push_back(&policy);
    }
    std::sort(
        ordered.begin(),
        ordered.end(),
        [](const auto* lhs, const auto* rhs) {
            return std::tie(
                       lhs->op,
                       lhs->intent,
                       lhs->physical_boundary_marker,
                       lhs->generated_active_boundary_marker,
                       lhs->source_formulation_record_index) <
                   std::tie(
                       rhs->op,
                       rhs->intent,
                       rhs->physical_boundary_marker,
                       rhs->generated_active_boundary_marker,
                       rhs->source_formulation_record_index);
        });

    ExteriorBoundaryMeasurePolicyTableSignature signature;
    signature.count =
        static_cast<std::uint64_t>(ordered.size());
    const auto mix_byte = [&](std::uint8_t value) {
        signature.digest ^= value;
        signature.digest *= prime;
    };
    const auto mix_u64 = [&](std::uint64_t value) {
        for (unsigned int byte = 0u; byte < 8u; ++byte) {
            mix_byte(static_cast<std::uint8_t>(
                (value >> (byte * 8u)) &
                std::uint64_t{0xffu}));
        }
    };
    mix_u64(signature.count);
    for (const auto* policy : ordered) {
        mix_u64(static_cast<std::uint64_t>(
            policy->op.size()));
        for (const unsigned char character :
             policy->op) {
            mix_byte(character);
        }
        mix_u64(static_cast<std::uint64_t>(
            policy->intent));
        mix_u64(static_cast<std::uint64_t>(
            static_cast<std::int64_t>(
                policy->physical_boundary_marker)));
        mix_u64(static_cast<std::uint64_t>(
            static_cast<std::int64_t>(
                policy->generated_active_boundary_marker)));
        mix_u64(static_cast<std::uint64_t>(
            policy->source_formulation_record_index));
    }
    return signature;
}

void requireConsistentExteriorBoundaryMeasurePolicyTable(
    const FESystem& system,
    const ExteriorBoundaryMeasurePolicyTableSignature& local)
{
#if FE_HAS_MPI
    const auto comm = activeCollectiveCommunicator(system.dofHandler());
    if (!comm.isParallel()) {
        return;
    }
    const auto communicator = comm.native();

    const std::uint64_t local_shape[2]{
        local.count, local.digest};
    std::uint64_t minimum_shape[2]{};
    std::uint64_t maximum_shape[2]{};
    const auto reduce =
        [&](std::uint64_t* reduced, MPI_Op operation) {
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemSetup::requireConsistentExteriorBoundaryMeasurePolicyTable",
                2,
                MPI_UINT64_T,
                operation,
                communicator);
            MPI_Allreduce(
                local_shape,
                reduced,
                2,
                MPI_UINT64_T,
                operation,
                communicator);
            debug::traceMpiCollective(
                "after",
                sequence,
                "SystemSetup::requireConsistentExteriorBoundaryMeasurePolicyTable",
                2,
                MPI_UINT64_T,
                operation,
                communicator);
        };
    reduce(minimum_shape, MPI_MIN);
    reduce(maximum_shape, MPI_MAX);
    if (!std::equal(
            std::begin(minimum_shape),
            std::end(minimum_shape),
            std::begin(maximum_shape))) {
        throw std::runtime_error(
            "FESystem: exterior-boundary measure policy table differs "
            "across communicator ranks");
    }
#else
    static_cast<void>(system);
    static_cast<void>(local);
#endif
}

void requireConsistentConstraintCallbackShape(
    const FESystem& system,
    std::size_t system_constraint_count,
    std::size_t constraint_count,
    bool has_time_update,
    std::uint64_t system_constraint_signature,
    std::uint64_t constraint_signature,
    std::string_view phase)
{
#if FE_HAS_MPI
    const auto comm = activeCollectiveCommunicator(system.dofHandler());
    if (!comm.isParallel()) {
        return;
    }
    const auto communicator = comm.native();

    const std::uint64_t local_shape[5]{
        static_cast<std::uint64_t>(system_constraint_count),
        static_cast<std::uint64_t>(constraint_count),
        has_time_update ? std::uint64_t{1} : std::uint64_t{0},
        system_constraint_signature,
        constraint_signature};
    std::uint64_t minimum_shape[5]{};
    std::uint64_t maximum_shape[5]{};
    const auto reduce_shape =
        [&](std::uint64_t* reduced_shape, MPI_Op operation) {
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemSetup::requireConsistentConstraintCallbackShape",
                5,
                MPI_UINT64_T,
                operation,
                communicator);
            MPI_Allreduce(local_shape,
                          reduced_shape,
                          5,
                          MPI_UINT64_T,
                          operation,
                          communicator);
            debug::traceMpiCollective(
                "after",
                sequence,
                "SystemSetup::requireConsistentConstraintCallbackShape",
                5,
                MPI_UINT64_T,
                operation,
                communicator);
        };
    reduce_shape(minimum_shape, MPI_MIN);
    reduce_shape(maximum_shape, MPI_MAX);

    if (std::equal(
            std::begin(minimum_shape),
            std::end(minimum_shape),
            std::begin(maximum_shape))) {
        return;
    }

    std::ostringstream message;
    message
        << "FESystem: "
           "diagnostic=distributed_constraint_callback_shape_mismatch "
           "phase='"
        << phase
        << "' local_system_constraint_count="
        << local_shape[0]
        << " local_constraint_count="
        << local_shape[1]
        << " local_has_time_update="
        << local_shape[2]
        << " local_system_constraint_signature="
        << local_shape[3]
        << " local_constraint_signature="
        << local_shape[4]
        << " communicator_min=["
        << minimum_shape[0] << "," << minimum_shape[1] << ","
        << minimum_shape[2] << "," << minimum_shape[3] << ","
        << minimum_shape[4]
        << "] communicator_max=["
        << maximum_shape[0] << "," << maximum_shape[1] << ","
        << maximum_shape[2] << "," << maximum_shape[3] << ","
        << maximum_shape[4] << "]";
    FE_THROW(FEException, message.str());
#else
    static_cast<void>(system);
    static_cast<void>(system_constraint_count);
    static_cast<void>(constraint_count);
    static_cast<void>(has_time_update);
    static_cast<void>(system_constraint_signature);
    static_cast<void>(constraint_signature);
    static_cast<void>(phase);
#endif
}

[[nodiscard]] std::optional<assembly::GhostPolicy> assemblyGhostPolicyOverrideFromEnv()
{
    const char* env = environment::value("SVMP_ASSEMBLY_GHOST_POLICY");
    if (env == nullptr || *env == '\0') {
        return std::nullopt;
    }

    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    value.erase(std::remove_if(value.begin(), value.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0 || ch == '_' || ch == '-';
    }), value.end());

    if (value == "ownedrowsonly" || value == "owned") {
        return assembly::GhostPolicy::OwnedRowsOnly;
    }
    if (value == "reversescatter" || value == "reverse") {
        return assembly::GhostPolicy::ReverseScatter;
    }
    return std::nullopt;
}

[[nodiscard]] bool dofPermutationTraceEnabled() noexcept
{
    const char* env = environment::value("SVMP_TRACE_DOF_PERMUTATION");
    if (env == nullptr || *env == '\0') {
        return false;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return !(value == "0" || value == "false" || value == "off" || value == "no");
}

void insertSortedUniqueIndex(std::vector<GlobalIndex>& values, GlobalIndex value)
{
    const auto it = std::lower_bound(values.begin(), values.end(), value);
    if (it == values.end() || *it != value) {
        values.insert(it, value);
    }
}

[[nodiscard]] std::uint64_t countMasterBearingConstraintLines(
    const constraints::AffineConstraints& constraints)
{
    std::uint64_t n_lines = 0;
    constraints.forEach([&](const constraints::AffineConstraints::ConstraintView& view) {
        if (!view.entries.empty()) {
            ++n_lines;
        }
    });
    return n_lines;
}

[[nodiscard]] const char* distributedDofIndexingName(
    sparsity::DistributedSparsityPattern::DofIndexing indexing) noexcept
{
    switch (indexing) {
    case sparsity::DistributedSparsityPattern::DofIndexing::Natural:
        return "Natural";
    case sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved:
        return "NodalInterleaved";
    }
    return "Unknown";
}

[[nodiscard]] int referenceVertexCount(ElementType type) noexcept;

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
using FaceVertexKey = std::vector<svmp::index_t>;

struct FaceVertexKeyHash {
    [[nodiscard]] std::size_t operator()(const FaceVertexKey& key) const noexcept
    {
        std::size_t seed = key.size();
        for (const auto value : key) {
            seed ^= std::hash<svmp::index_t>{}(value) + 0x9e3779b9u + (seed << 6u) + (seed >> 2u);
        }
        return seed;
    }
};

[[nodiscard]] FaceVertexKey makeFaceVertexKey(const svmp::MeshBase& mesh, svmp::index_t face)
{
    const auto [ptr, count] = mesh.face_vertices_span(face);
    if (count == 0u || ptr == nullptr) {
        return {};
    }

    std::size_t n_vertices = count;
    const auto& shapes = mesh.face_shapes();
    if (static_cast<std::size_t>(face) < shapes.size()) {
        const auto& shape = shapes[static_cast<std::size_t>(face)];
        if (shape.family == svmp::CellFamily::Line && shape.num_corners == 2 && count >= 2u) {
            FaceVertexKey key{ptr[0], ptr[count - 1u]};
            std::sort(key.begin(), key.end());
            return key;
        }

        const auto n_corners = shape.num_corners;
        if (n_corners > 0) {
            n_vertices = std::min(n_vertices, static_cast<std::size_t>(n_corners));
        }
    }

    FaceVertexKey key(ptr, ptr + n_vertices);
    std::sort(key.begin(), key.end());
    return key;
}

void materializeFullCodim1TopologyPreservingFaceMetadata(svmp::MeshBase& mesh,
                                                         MeshFinalizeOptions options)
{
    std::unordered_map<FaceVertexKey, svmp::label_t, FaceVertexKeyHash> labels_by_key;
    std::unordered_map<FaceVertexKey, std::vector<std::string>, FaceVertexKeyHash> sets_by_key;

    for (svmp::index_t face = 0; face < static_cast<svmp::index_t>(mesh.n_faces()); ++face) {
        const auto label = mesh.boundary_label(face);
        if (label != svmp::INVALID_LABEL) {
            labels_by_key.emplace(makeFaceVertexKey(mesh, face), label);
        }
    }

    const auto face_set_names = mesh.list_sets(svmp::EntityKind::Face);
    for (const auto& set_name : face_set_names) {
        for (const auto face : mesh.get_set(svmp::EntityKind::Face, set_name)) {
            if (face < 0 || static_cast<std::size_t>(face) >= mesh.n_faces()) {
                continue;
            }
            sets_by_key[makeFaceVertexKey(mesh, face)].push_back(set_name);
        }
        mesh.remove_set(svmp::EntityKind::Face, set_name);
    }

    options.codim1_storage = MeshCodim1StorageMode::Full;
    mesh.set_faces_from_arrays({}, {0}, {}, {}, MeshCodim1StorageMode::None);
    mesh.finalize(options);

    for (svmp::index_t face = 0; face < static_cast<svmp::index_t>(mesh.n_faces()); ++face) {
        const auto key = makeFaceVertexKey(mesh, face);

        const auto label_it = labels_by_key.find(key);
        if (label_it != labels_by_key.end()) {
            mesh.set_boundary_label(face, label_it->second);
        }

        const auto set_it = sets_by_key.find(key);
        if (set_it != sets_by_key.end()) {
            for (const auto& set_name : set_it->second) {
                mesh.add_to_set(svmp::EntityKind::Face, set_name, face);
            }
        }
    }
}
#endif

void getCellCornerNodes(const assembly::IMeshAccess& access,
                        GlobalIndex cell,
                        std::vector<GlobalIndex>& nodes)
{
    access.getCellNodes(cell, nodes);
    const int n_corners = referenceVertexCount(access.getCellType(cell));
    if (n_corners > 0 && nodes.size() > static_cast<std::size_t>(n_corners)) {
        nodes.resize(static_cast<std::size_t>(n_corners));
    }
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
[[nodiscard]] dofs::MeshTopologyInfo meshTopologyFromAccess(
    const assembly::IMeshAccess& access,
    int owner_rank)
{
    dofs::MeshTopologyInfo topology;
    topology.n_cells = access.numCells();
    topology.n_vertices = access.numVertices();
    topology.dim = access.dimension();

    FE_THROW_IF(topology.n_cells <= 0, InvalidArgumentException,
                "FESystem::setup: meshAccess() has no cells");
    FE_THROW_IF(topology.n_vertices <= 0, InvalidArgumentException,
                "FESystem::setup: meshAccess() has no vertices");
    FE_THROW_IF(topology.dim <= 0, InvalidArgumentException,
                "FESystem::setup: meshAccess() has invalid spatial dimension");

    topology.cell2vertex_offsets.resize(static_cast<std::size_t>(topology.n_cells) + 1u, 0);
    topology.cell_gids.reserve(static_cast<std::size_t>(topology.n_cells));
    topology.cell_owner_ranks.assign(static_cast<std::size_t>(topology.n_cells), owner_rank);

    std::vector<GlobalIndex> nodes;
    for (GlobalIndex cell = 0; cell < topology.n_cells; ++cell) {
        getCellCornerNodes(access, cell, nodes);
        topology.cell_gids.push_back(static_cast<dofs::gid_t>(cell));
        topology.cell2vertex_offsets[static_cast<std::size_t>(cell + 1)] =
            topology.cell2vertex_offsets[static_cast<std::size_t>(cell)] +
            static_cast<MeshOffset>(nodes.size());
        for (const auto node : nodes) {
            topology.cell2vertex_data.push_back(static_cast<MeshIndex>(node));
        }
    }

    topology.vertex_gids.reserve(static_cast<std::size_t>(topology.n_vertices));
    topology.vertex_coords.resize(static_cast<std::size_t>(topology.n_vertices) *
                                  static_cast<std::size_t>(topology.dim));
    for (GlobalIndex vertex = 0; vertex < topology.n_vertices; ++vertex) {
        topology.vertex_gids.push_back(static_cast<dofs::gid_t>(vertex));
        const auto x = access.getNodeCoordinates(vertex);
        for (int d = 0; d < topology.dim; ++d) {
            topology.vertex_coords[static_cast<std::size_t>(vertex) *
                                       static_cast<std::size_t>(topology.dim) +
                                   static_cast<std::size_t>(d)] = x[static_cast<std::size_t>(d)];
        }
    }

    return topology;
}

#endif

[[nodiscard]] dofs::MeshTopologyInfo participantTopologyFromAccess(
    const assembly::IMeshAccess& access,
    const MeshParticipantInfo& participant,
    int owner_rank)
{
    dofs::MeshTopologyInfo topology;
    topology.n_cells = participant.num_cells;
    topology.n_vertices = participant.num_vertices;
    topology.dim = access.dimension();

    FE_THROW_IF(participant.num_cells <= 0, InvalidArgumentException,
                "FESystem::setup: participant-scoped field has no participant cells");
    FE_THROW_IF(participant.num_vertices <= 0, InvalidArgumentException,
                "FESystem::setup: participant-scoped field has no participant vertices");

    topology.cell2vertex_offsets.resize(static_cast<std::size_t>(topology.n_cells) + 1u, 0);
    topology.cell_gids.reserve(static_cast<std::size_t>(topology.n_cells));
    topology.cell_owner_ranks.assign(static_cast<std::size_t>(topology.n_cells), owner_rank);

    std::vector<GlobalIndex> global_nodes;
    for (GlobalIndex local_cell = 0; local_cell < topology.n_cells; ++local_cell) {
        const auto global_cell = participant.cell_offset + local_cell;
        getCellCornerNodes(access, global_cell, global_nodes);
        topology.cell_gids.push_back(static_cast<dofs::gid_t>(global_cell));
        topology.cell2vertex_offsets[static_cast<std::size_t>(local_cell + 1)] =
            topology.cell2vertex_offsets[static_cast<std::size_t>(local_cell)] +
            static_cast<MeshOffset>(global_nodes.size());
        for (const auto global_node : global_nodes) {
            FE_THROW_IF(global_node < participant.vertex_offset ||
                            global_node >= participant.vertex_offset + participant.num_vertices,
                        InvalidArgumentException,
                        "FESystem::setup: participant cell references a vertex outside the participant");
            topology.cell2vertex_data.push_back(
                static_cast<MeshIndex>(global_node - participant.vertex_offset));
        }
    }

    topology.vertex_gids.reserve(static_cast<std::size_t>(topology.n_vertices));
    topology.vertex_coords.resize(static_cast<std::size_t>(topology.n_vertices) *
                                  static_cast<std::size_t>(topology.dim));
    for (GlobalIndex local_vertex = 0; local_vertex < topology.n_vertices; ++local_vertex) {
        const auto global_vertex = participant.vertex_offset + local_vertex;
        topology.vertex_gids.push_back(static_cast<dofs::gid_t>(global_vertex));
        const auto x = access.getNodeCoordinates(global_vertex);
        for (int d = 0; d < topology.dim; ++d) {
            topology.vertex_coords[static_cast<std::size_t>(local_vertex) *
                                       static_cast<std::size_t>(topology.dim) +
                                   static_cast<std::size_t>(d)] = x[static_cast<std::size_t>(d)];
        }
    }

    return topology;
}

[[nodiscard]] dofs::DofHandler remapParticipantDofHandler(
    const dofs::DofHandler& local_handler,
    const MeshParticipantInfo& participant,
    const assembly::IMeshAccess& access,
    const dofs::DofDistributionOptions& options)
{
    dofs::DofMap global_map(access.numCells(),
                            local_handler.getNumDofs(),
                            local_handler.getDofMap().getMaxDofsPerCell());
    global_map.setNumDofs(local_handler.getNumDofs());
    global_map.setNumLocalDofs(local_handler.getPartition().localOwnedSize());
    global_map.setMyRank(options.my_rank);

    std::vector<GlobalIndex> mapped_cell_dofs;
    for (GlobalIndex global_cell = 0; global_cell < access.numCells(); ++global_cell) {
        if (global_cell >= participant.cell_offset &&
            global_cell < participant.cell_offset + participant.num_cells) {
            const auto local_cell = global_cell - participant.cell_offset;
            const auto dofs = local_handler.getDofMap().getCellDofs(local_cell);
            mapped_cell_dofs.assign(dofs.begin(), dofs.end());
        } else {
            mapped_cell_dofs.clear();
        }
        global_map.setCellDofs(global_cell, mapped_cell_dofs);
    }

    std::vector<int> dof_owner_by_local_id(static_cast<std::size_t>(local_handler.getNumDofs()), 0);
    for (GlobalIndex dof = 0; dof < local_handler.getNumDofs(); ++dof) {
        dof_owner_by_local_id[static_cast<std::size_t>(dof)] =
            local_handler.getDofMap().getDofOwner(dof);
    }
    global_map.setDofOwnership(
        [owners = std::move(dof_owner_by_local_id)](GlobalIndex dof) {
            if (dof < 0 || static_cast<std::size_t>(dof) >= owners.size()) {
                return 0;
            }
            return owners[static_cast<std::size_t>(dof)];
        });

    dofs::DofHandler global_handler;
    global_handler.setDofMap(std::move(global_map));

    auto partition = local_handler.getPartition();
    partition.setGlobalSize(local_handler.getNumDofs());
    global_handler.setPartition(std::move(partition));
    global_handler.setRankInfo(options.my_rank, options.world_size);
#if FE_HAS_MPI
    global_handler.setMpiComm(options.mpi_comm);
#endif

    if (const auto* local_entities = local_handler.getEntityDofMap()) {
        auto global_entities = std::make_unique<dofs::EntityDofMap>();
        global_entities->reserve(access.numVertices(), 0, 0, access.numCells());

        std::vector<GlobalIndex> entity_dofs;
        for (GlobalIndex global_vertex = 0; global_vertex < access.numVertices(); ++global_vertex) {
            entity_dofs.clear();
            if (global_vertex >= participant.vertex_offset &&
                global_vertex < participant.vertex_offset + participant.num_vertices) {
                const auto local_vertex = global_vertex - participant.vertex_offset;
                if (local_vertex < local_entities->numVertices()) {
                    const auto dofs = local_entities->getVertexDofs(local_vertex);
                    entity_dofs.assign(dofs.begin(), dofs.end());
                }
            }
            global_entities->setVertexDofs(global_vertex, entity_dofs);
        }

        for (GlobalIndex global_cell = 0; global_cell < access.numCells(); ++global_cell) {
            entity_dofs.clear();
            if (global_cell >= participant.cell_offset &&
                global_cell < participant.cell_offset + participant.num_cells) {
                const auto local_cell = global_cell - participant.cell_offset;
                if (local_cell < local_entities->numCells()) {
                    const auto dofs = local_entities->getCellInteriorDofs(local_cell);
                    entity_dofs.assign(dofs.begin(), dofs.end());
                }
            }
            global_entities->setCellInteriorDofs(global_cell, entity_dofs);
        }

        global_entities->buildReverseMapping();
        global_entities->finalize();
        global_handler.setEntityDofMap(std::move(global_entities));
    }

    global_handler.finalize();
    return global_handler;
}

#if FE_HAS_MPI
constexpr std::uint64_t kConsistencyHashSeed = 1469598103934665603ULL;

[[nodiscard]] std::uint64_t mixConsistencyHash(std::uint64_t hash,
                                               std::uint64_t value) noexcept
{
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
    return hash;
}

template <class T>
void hashConsistencyBytes(std::uint64_t& hash, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        hash = mixConsistencyHash(hash, static_cast<std::uint64_t>(bytes[i]));
    }
}

template <class T>
void hashConsistencySpan(std::uint64_t& hash, std::span<const T> values)
{
    hashConsistencyBytes(hash, values.size());
    for (const auto& value : values) {
        hashConsistencyBytes(hash, value);
    }
}

[[nodiscard]] std::vector<int> gatherGlobalBoundaryMarkers(std::span<const int> local_markers,
                                                           MPI_Comm comm)
{
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (!mpi_initialized) {
        std::vector<int> markers(local_markers.begin(), local_markers.end());
        std::sort(markers.begin(), markers.end());
        markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
        return markers;
    }

    int world_size = 1;
    MPI_Comm_size(comm, &world_size);
    if (world_size <= 1) {
        std::vector<int> markers(local_markers.begin(), local_markers.end());
        std::sort(markers.begin(), markers.end());
        markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
        return markers;
    }

    const int local_n = static_cast<int>(local_markers.size());
    std::vector<int> counts(static_cast<std::size_t>(world_size), 0);
    MPI_Allgather(&local_n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);

    std::vector<int> displs(static_cast<std::size_t>(world_size), 0);
    for (int r = 1; r < world_size; ++r) {
        displs[static_cast<std::size_t>(r)] =
            displs[static_cast<std::size_t>(r - 1)] +
            counts[static_cast<std::size_t>(r - 1)];
    }

    const int total_n = std::accumulate(counts.begin(), counts.end(), 0);
    std::vector<int> gathered(static_cast<std::size_t>(total_n), 0);
    MPI_Allgatherv(local_markers.empty() ? nullptr : local_markers.data(),
                   local_n,
                   MPI_INT,
                   gathered.empty() ? nullptr : gathered.data(),
                   counts.data(),
                   displs.data(),
                   MPI_INT,
                   comm);

    std::sort(gathered.begin(), gathered.end());
    gathered.erase(std::unique(gathered.begin(), gathered.end()), gathered.end());
    return gathered;
}

[[nodiscard]] bool gaugeResolutionConsistentAcrossRanks(const gauge::GaugeRegistry& registry,
                                                        MPI_Comm comm)
{
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (!mpi_initialized) {
        return true;
    }

    int world_size = 1;
    MPI_Comm_size(comm, &world_size);
    if (world_size <= 1) {
        return true;
    }

    struct ResolvedModeKey {
        int field{0};
        int component{0};
        int region{0};
        int family{0};
        int status{0};
        int policy{0};

        [[nodiscard]] bool operator<(const ResolvedModeKey& other) const noexcept
        {
            return std::tie(field, component, region, family, status, policy) <
                   std::tie(other.field, other.component, other.region,
                            other.family, other.status, other.policy);
        }
    };

    std::vector<ResolvedModeKey> keys;
    keys.reserve(registry.resolvedModes().size());
    for (const auto& mode : registry.resolvedModes()) {
        keys.push_back(ResolvedModeKey{
            static_cast<int>(mode.candidate.field),
            mode.candidate.component,
            mode.candidate.region,
            static_cast<int>(mode.candidate.family),
            static_cast<int>(mode.status),
            static_cast<int>(mode.policy)});
    }
    std::sort(keys.begin(), keys.end());

    unsigned long long local_hash = kConsistencyHashSeed;
    local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(keys.size()));
    for (const auto& key : keys) {
        local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(key.field));
        local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(key.component + 4096));
        local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(key.region + 4096));
        local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(key.family));
        local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(key.status));
        local_hash = mixConsistencyHash(local_hash, static_cast<unsigned long long>(key.policy));
    }

    int local_count = static_cast<int>(keys.size());
    int min_count = 0;
    int max_count = 0;
    auto seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::gaugeResolutionConsistent.min_count", 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&local_count, &min_count, 1, MPI_INT, MPI_MIN, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::gaugeResolutionConsistent.min_count", 1, MPI_INT, MPI_MIN, comm);
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::gaugeResolutionConsistent.max_count", 1, MPI_INT, MPI_MAX, comm);
    MPI_Allreduce(&local_count, &max_count, 1, MPI_INT, MPI_MAX, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::gaugeResolutionConsistent.max_count", 1, MPI_INT, MPI_MAX, comm);

    unsigned long long min_hash = 0ULL;
    unsigned long long max_hash = 0ULL;
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::gaugeResolutionConsistent.min_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&local_hash, &min_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::gaugeResolutionConsistent.min_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::gaugeResolutionConsistent.max_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    MPI_Allreduce(&local_hash, &max_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::gaugeResolutionConsistent.max_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);

    return min_count == max_count && min_hash == max_hash;
}

[[nodiscard]] bool gaugeCandidateDeclarationsConsistentAcrossRanks(
    const gauge::GaugeRegistry* registry,
    MPI_Comm comm)
{
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (!mpi_initialized) {
        return true;
    }

    int world_size = 1;
    MPI_Comm_size(comm, &world_size);
    if (world_size <= 1) {
        return true;
    }

    struct CandidateKey {
        int field{0};
        int component{0};
        int region{0};
        int family{0};
        int confidence{0};
        int source{0};

        [[nodiscard]] bool operator<(const CandidateKey& other) const noexcept
        {
            return std::tie(field,
                            component,
                            region,
                            family,
                            confidence,
                            source) <
                   std::tie(other.field,
                            other.component,
                            other.region,
                            other.family,
                            other.confidence,
                            other.source);
        }
    };

    std::vector<CandidateKey> keys;
    if (registry != nullptr) {
        keys.reserve(registry->candidates().size());
        for (const auto& candidate : registry->candidates()) {
            keys.push_back(CandidateKey{
                static_cast<int>(candidate.field),
                candidate.component,
                candidate.region,
                static_cast<int>(candidate.family),
                static_cast<int>(candidate.confidence),
                static_cast<int>(candidate.source)});
        }
    }
    std::sort(keys.begin(), keys.end());

    unsigned long long local_hash = kConsistencyHashSeed;
    local_hash = mixConsistencyHash(
        local_hash, static_cast<unsigned long long>(keys.size()));
    for (const auto& key : keys) {
        local_hash = mixConsistencyHash(
            local_hash, static_cast<unsigned long long>(key.field));
        local_hash = mixConsistencyHash(
            local_hash, static_cast<unsigned long long>(key.component + 4096));
        local_hash = mixConsistencyHash(
            local_hash, static_cast<unsigned long long>(key.region + 4096));
        local_hash = mixConsistencyHash(
            local_hash, static_cast<unsigned long long>(key.family));
        local_hash = mixConsistencyHash(
            local_hash, static_cast<unsigned long long>(key.confidence));
        local_hash = mixConsistencyHash(
            local_hash, static_cast<unsigned long long>(key.source));
    }

    const int local_count = static_cast<int>(keys.size());
    int min_count = 0;
    int max_count = 0;
    auto seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq,
        "SystemSetup::gaugeCandidatesConsistent.min_count",
        1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&local_count, &min_count, 1, MPI_INT, MPI_MIN, comm);
    debug::traceMpiCollective("after", seq,
        "SystemSetup::gaugeCandidatesConsistent.min_count",
        1, MPI_INT, MPI_MIN, comm);
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq,
        "SystemSetup::gaugeCandidatesConsistent.max_count",
        1, MPI_INT, MPI_MAX, comm);
    MPI_Allreduce(&local_count, &max_count, 1, MPI_INT, MPI_MAX, comm);
    debug::traceMpiCollective("after", seq,
        "SystemSetup::gaugeCandidatesConsistent.max_count",
        1, MPI_INT, MPI_MAX, comm);

    unsigned long long min_hash = 0ULL;
    unsigned long long max_hash = 0ULL;
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq,
        "SystemSetup::gaugeCandidatesConsistent.min_hash",
        1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&local_hash, &min_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    debug::traceMpiCollective("after", seq,
        "SystemSetup::gaugeCandidatesConsistent.min_hash",
        1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq,
        "SystemSetup::gaugeCandidatesConsistent.max_hash",
        1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    MPI_Allreduce(&local_hash, &max_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    debug::traceMpiCollective("after", seq,
        "SystemSetup::gaugeCandidatesConsistent.max_hash",
        1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);

    return min_count == max_count && min_hash == max_hash;
}

[[nodiscard]] bool globalConstraintDefinitionsConsistentAcrossRanks(
    std::span<const std::unique_ptr<constraints::Constraint>> constraint_defs,
    MPI_Comm comm)
{
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (!mpi_initialized) {
        return true;
    }

    int world_size = 1;
    MPI_Comm_size(comm, &world_size);
    if (world_size <= 1) {
        return true;
    }

    std::vector<std::uint64_t> constraint_hashes;
    constraint_hashes.reserve(constraint_defs.size());

    for (const auto& constraint : constraint_defs) {
        if (!constraint || constraint->getType() != constraints::ConstraintType::Global) {
            continue;
        }

        const auto* global =
            dynamic_cast<const constraints::GlobalConstraint*>(constraint.get());
        if (global == nullptr) {
            return false;
        }

        std::uint64_t hash = kConsistencyHashSeed;
        hashConsistencyBytes(hash, static_cast<std::uint8_t>(global->getType()));
        hashConsistencyBytes(hash, static_cast<std::uint8_t>(global->getGlobalType()));
        hashConsistencyBytes(hash, static_cast<std::uint8_t>(global->getStrategy()));
        hashConsistencyBytes(hash, global->getPinnedDof());
        hashConsistencyBytes(hash, global->getTargetValue());
        hashConsistencySpan(hash, std::span<const GlobalIndex>(global->getDofs()));
        hashConsistencySpan(hash, std::span<const double>(global->getWeights()));
        constraint_hashes.push_back(hash);
    }

    std::sort(constraint_hashes.begin(), constraint_hashes.end());

    std::uint64_t local_hash = kConsistencyHashSeed;
    hashConsistencySpan(local_hash, std::span<const std::uint64_t>(constraint_hashes));

    const int local_count = static_cast<int>(constraint_hashes.size());
    int min_count = 0;
    int max_count = 0;
    auto seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::globalConstraintDefinitions.min_count", 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&local_count, &min_count, 1, MPI_INT, MPI_MIN, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::globalConstraintDefinitions.min_count", 1, MPI_INT, MPI_MIN, comm);
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::globalConstraintDefinitions.max_count", 1, MPI_INT, MPI_MAX, comm);
    MPI_Allreduce(&local_count, &max_count, 1, MPI_INT, MPI_MAX, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::globalConstraintDefinitions.max_count", 1, MPI_INT, MPI_MAX, comm);

    std::uint64_t min_hash = 0ULL;
    std::uint64_t max_hash = 0ULL;
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::globalConstraintDefinitions.min_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&local_hash, &min_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::globalConstraintDefinitions.min_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    seq = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective("before", seq, "SystemSetup::globalConstraintDefinitions.max_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    MPI_Allreduce(&local_hash, &max_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    debug::traceMpiCollective("after", seq, "SystemSetup::globalConstraintDefinitions.max_hash", 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);

    return min_count == max_count && min_hash == max_hash;
}
#endif

[[nodiscard]] std::vector<int> boundaryMarkersFromMeshAccess(
    const assembly::IMeshAccess& mesh)
{
    std::unordered_set<int> markers;
    mesh.forEachBoundaryFace(/*marker=*/-1,
        [&](GlobalIndex face_id, GlobalIndex /*cell_id*/) {
            const int marker = mesh.getBoundaryFaceMarker(face_id);
            if (marker >= 0) {
                markers.insert(marker);
            }
        });

    std::vector<int> result(markers.begin(), markers.end());
    std::sort(result.begin(), result.end());
    return result;
}

// Each positive wet interval has its own P1 field trace. A dry facet
// contributes no natural-boundary evidence, even if its parent is wet.
[[nodiscard]] std::vector<GlobalIndex> materialBoundaryDofs(
    const assembly::IMeshAccess& mesh, const assembly::CutFieldDofMaps& maps,
    const dofs::DofMap& field, const spaces::FunctionSpace& space, int marker)
{
    const auto& scalar = constraints::detail::scalarBoundarySpace(space);
    constraints::detail::BoundaryFieldTraces restrictions;
    std::vector<GlobalIndex> rows;
    mesh.forEachBoundaryFace(marker, [&](GlobalIndex face, GlobalIndex cell) {
        const auto facet = mesh.getLocalFaceIndex(face, cell);
        const auto& restriction = restrictions.get(scalar, mesh.getCellType(cell));
        const auto indices = restriction.face_dofs(facet);
        constraints::detail::visitBoundaryFieldTraces(&maps, field, mesh.getCellGlobalId(cell), facet, nullptr,
            [&](const dofs::DofMap& layer, const dofs::LinearEdgeTrace*, const constraints::detail::BoundaryRules*) {
                const auto dofs = layer.getCellDofs(cell);
                const auto n = scalar.dofs_per_element();
                if (dofs.size() != space.value_dimension() * n)
                    throw std::invalid_argument("natural-boundary evidence has an invalid material P1 trace");
                for (int c = 0; c < space.value_dimension(); ++c)
                    for (const auto node : indices)
                        rows.push_back(dofs[c * n + node]);
            });
    });
    return rows;
}

[[nodiscard]] std::vector<GlobalIndex> boundaryDofsByMarkerFromMeshAccess(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& dof_handler,
    int marker)
{
    if (!dof_handler.isFinalized()) {
        return {};
    }

    const auto* entity_map = dof_handler.getEntityDofMap();
    if (entity_map == nullptr) {
        return {};
    }

    std::unordered_set<GlobalIndex> visited;
    std::vector<GlobalIndex> dofs;
    auto push_dof = [&](GlobalIndex dof) {
        if (dof >= 0 && visited.insert(dof).second) {
            dofs.push_back(dof);
        }
    };
    auto push_span = [&](std::span<const GlobalIndex> span) {
        for (const auto dof : span) {
            push_dof(dof);
        }
    };

    std::vector<GlobalIndex> cell_nodes;
    mesh.forEachBoundaryFace(marker,
        [&](GlobalIndex face_id, GlobalIndex cell_id) {
            const auto local_face = mesh.getLocalFaceIndex(face_id, cell_id);
            const auto type = mesh.getCellType(cell_id);
            if (local_face < 0 || element_dimension(type) < 0) return;
            const auto& reference = elements::ReferenceElement::shared(type);
            if (static_cast<std::size_t>(local_face) >= reference.num_faces()) return;

            cell_nodes.clear();
            mesh.getCellNodes(cell_id, cell_nodes);

            if (mesh.dimension() >= 3 &&
                face_id >= 0 &&
                face_id < entity_map->numFaces()) {
                push_span(entity_map->getFaceDofs(face_id));
            }

            for (const int local_vertex : reference.face_nodes(static_cast<std::size_t>(local_face))) {
                if (local_vertex < 0 ||
                    static_cast<std::size_t>(local_vertex) >= cell_nodes.size()) {
                    continue;
                }
                push_span(entity_map->getVertexDofs(
                    cell_nodes[static_cast<std::size_t>(local_vertex)]));
            }
        });

    std::sort(dofs.begin(), dofs.end());
    return dofs;
}

[[nodiscard]] int referenceVertexCount(ElementType type) noexcept
{
    switch (type) {
        case ElementType::Point1: return 1;
        case ElementType::Line2:
        case ElementType::Line3: return 2;
        case ElementType::Triangle3:
        case ElementType::Triangle6: return 3;
        case ElementType::Quad4:
        case ElementType::Quad8:
        case ElementType::Quad9: return 4;
        case ElementType::Tetra4:
        case ElementType::Tetra10: return 4;
        case ElementType::Hex8:
        case ElementType::Hex20:
        case ElementType::Hex27: return 8;
        case ElementType::Wedge6:
        case ElementType::Wedge15:
        case ElementType::Wedge18: return 6;
        case ElementType::Pyramid5:
        case ElementType::Pyramid13:
        case ElementType::Pyramid14: return 5;
        case ElementType::Unknown:
        default: return 0;
    }
}

[[nodiscard]] SetupStorageRequirements storageRequirementsForSpace(
    const spaces::FunctionSpace& space,
    const assembly::IMeshAccess* mesh_access = nullptr)
{
    if (space.space_type() == spaces::SpaceType::Mixed) {
        const auto* mixed = dynamic_cast<const spaces::MixedSpace*>(&space);
        FE_THROW_IF(mixed == nullptr, InvalidArgumentException,
                    "FESystem::computeSetupStoragePlan: mixed space does not expose MixedSpace interface");
        FE_THROW_IF(mixed->num_components() == 0u, InvalidArgumentException,
                    "FESystem::computeSetupStoragePlan: mixed space has no component spaces");
        SetupStorageRequirements req;
        for (std::size_t i = 0; i < mixed->num_components(); ++i) {
            const auto& component = mixed->component(i);
            FE_CHECK_NOT_NULL(component.space.get(),
                              "FESystem::computeSetupStoragePlan: mixed component space");
            req.merge(storageRequirementsForSpace(*component.space, mesh_access));
        }
        return req;
    }

    if (space.space_type() == spaces::SpaceType::Composite) {
        const auto* composite = dynamic_cast<const spaces::CompositeSpace*>(&space);
        FE_THROW_IF(composite == nullptr, InvalidArgumentException,
                    "FESystem::computeSetupStoragePlan: composite space does not expose CompositeSpace interface");
        FE_THROW_IF(composite->num_regions() == 0u, InvalidArgumentException,
                    "FESystem::computeSetupStoragePlan: composite space has no region spaces");
        SetupStorageRequirements req;
        for (std::size_t i = 0; i < composite->num_regions(); ++i) {
            const auto& region = composite->region(i);
            FE_CHECK_NOT_NULL(region.space.get(),
                              "FESystem::computeSetupStoragePlan: composite region space");
            req.merge(storageRequirementsForSpace(*region.space, mesh_access));
        }
        return req;
    }

    FE_THROW_IF(space.is_variable_order() && mesh_access == nullptr,
                InvalidArgumentException,
                "FESystem::computeSetupStoragePlan: variable-order storage requirements need mesh access");

    SetupStorageRequirements req;
    req.vertex_topology = true;
    req.cell_topology = true;

    const auto continuity = space.continuity();
    if (continuity == Continuity::C0 || continuity == Continuity::C1) {
        if (mesh_access != nullptr && mesh_access->numCells() > 0) {
            std::vector<GlobalIndex> nodes;
            for (GlobalIndex cell_id = 0; cell_id < mesh_access->numCells(); ++cell_id) {
                getCellCornerNodes(*mesh_access, cell_id, nodes);
                FE_THROW_IF(nodes.empty(), InvalidArgumentException,
                            "FESystem::computeSetupStoragePlan: cell has no vertices");
                const auto layout = dofs::DofLayoutInfo::Lagrange(
                    space.polynomial_order(cell_id),
                    mesh_access->dimension(),
                    static_cast<int>(nodes.size()),
                    space.value_dimension());
                req.edge_topology = req.edge_topology || layout.dofs_per_edge > 0;
                req.interior_face_topology = req.interior_face_topology || layout.has_face_dofs();
            }
        } else {
            const int n_vertices = referenceVertexCount(space.element_type());
            FE_THROW_IF(n_vertices <= 0, InvalidArgumentException,
                        "FESystem::computeSetupStoragePlan: cannot infer reference vertex count for field space");
            const auto layout = dofs::DofLayoutInfo::Lagrange(
                space.polynomial_order(),
                space.topological_dimension(),
                n_vertices,
                space.value_dimension());
            req.edge_topology = layout.dofs_per_edge > 0;
            req.interior_face_topology = layout.has_face_dofs();
        }
        return req;
    }

    if (continuity == Continuity::L2) {
        return req;
    }

    if (continuity == Continuity::H_curl || continuity == Continuity::H_div) {
        const auto& basis = space.element().basis();
        FE_THROW_IF(!basis.is_vector_valued(), InvalidArgumentException,
                    "FESystem::computeSetupStoragePlan: H(curl)/H(div) space must use a vector-valued basis");
        const auto* vb = dynamic_cast<const basis::VectorBasisFunction*>(&basis);
        FE_THROW_IF(vb == nullptr, InvalidArgumentException,
                    "FESystem::computeSetupStoragePlan: vector basis does not expose DOF associations");

        for (const auto& assoc : vb->dof_associations()) {
            switch (assoc.entity_type) {
                case basis::DofEntity::Edge:
                    req.edge_topology = true;
                    break;
                case basis::DofEntity::Face:
                    req.interior_face_topology = true;
                    req.face_gids = true;
                    break;
                case basis::DofEntity::Vertex:
                case basis::DofEntity::Interior:
                    break;
            }
        }
        return req;
    }

    FE_THROW(InvalidArgumentException,
             "FESystem::computeSetupStoragePlan: unsupported field-space continuity for exact storage planning");
}

void mergeKernelDomainRequirements(const assembly::AssemblyKernel* kernel,
                                   SetupStorageRequirements& req)
{
    if (kernel == nullptr) {
        return;
    }
    if (kernel->hasBoundaryFace()) {
        req.boundary_face_topology = true;
    }
    if (kernel->hasInteriorFace()) {
        req.interior_face_topology = true;
    }
    if (kernel->hasSingleSidedInterfaceFace()) {
        req.interface_face_topology = true;
    }
}

void mergeQuantityRequirements(const FEQuantityDefinition& def,
                               SetupStorageRequirements& req)
{
    switch (def.kind) {
        case FEQuantityKind::BoundaryIntegral:
        case FEQuantityKind::BoundaryAverage:
            req.boundary_face_topology = true;
            break;
        case FEQuantityKind::BoundaryNodalSum:
            req.boundary_face_topology = true;
            req.entity_dof_map = true;
            break;
        case FEQuantityKind::SampledField:
            req.entity_dof_map = true;
            req.vertex_topology = true;
            break;
        case FEQuantityKind::DomainIntegral:
        case FEQuantityKind::DomainAverage:
        case FEQuantityKind::RegionIntegral:
        case FEQuantityKind::RegionAverage:
        case FEQuantityKind::FEExpression:
        case FEQuantityKind::DerivedCallback:
        default:
            break;
    }
}

// Non-owning: every query is used only while the referenced constraints are
// alive and unchanged (within one sparsity build), so no copy is taken.
class AffineConstraintsQuery final : public sparsity::IConstraintQuery {
public:
    explicit AffineConstraintsQuery(const constraints::AffineConstraints& constraints)
        : constraints_(constraints)
    {}

    [[nodiscard]] bool isConstrained(GlobalIndex dof) const override
    {
        return constraints_.isConstrained(dof);
    }

    [[nodiscard]] std::vector<GlobalIndex> getMasterDofs(GlobalIndex constrained_dof) const override
    {
        auto view = constraints_.getConstraint(constrained_dof);
        if (!view.has_value()) {
            return {};
        }
        std::vector<GlobalIndex> masters;
        masters.reserve(view->entries.size());
        for (const auto& entry : view->entries) {
            masters.push_back(entry.master_dof);
        }
        return masters;
    }

    [[nodiscard]] std::vector<GlobalIndex> getAllConstrainedDofs() const override
    {
        return constraints_.getConstrainedDofs();
    }

    [[nodiscard]] std::size_t numConstraints() const override
    {
        return constraints_.numConstraints();
    }

private:
    const constraints::AffineConstraints& constraints_;
};

class PermutedAffineConstraintsQuery final : public sparsity::IConstraintQuery {
public:
    PermutedAffineConstraintsQuery(const constraints::AffineConstraints& constraints,
                                   std::span<const GlobalIndex> forward,
                                   std::span<const GlobalIndex> inverse)
        : constraints_(&constraints)
        , forward_(forward)
        , inverse_(inverse)
    {}

    [[nodiscard]] bool isConstrained(GlobalIndex dof) const override
    {
        FE_CHECK_NOT_NULL(constraints_, "PermutedAffineConstraintsQuery::constraints");
        if (dof < 0 || static_cast<std::size_t>(dof) >= inverse_.size()) {
            return false;
        }
        const auto fe = inverse_[static_cast<std::size_t>(dof)];
        if (fe < 0) {
            return false;
        }
        return constraints_->isConstrained(fe);
    }

    [[nodiscard]] std::vector<GlobalIndex> getMasterDofs(GlobalIndex constrained_dof) const override
    {
        FE_CHECK_NOT_NULL(constraints_, "PermutedAffineConstraintsQuery::constraints");
        if (constrained_dof < 0 || static_cast<std::size_t>(constrained_dof) >= inverse_.size()) {
            return {};
        }
        const auto fe_constrained = inverse_[static_cast<std::size_t>(constrained_dof)];
        if (fe_constrained < 0) {
            return {};
        }

        auto view = constraints_->getConstraint(fe_constrained);
        if (!view.has_value()) {
            return {};
        }

        std::vector<GlobalIndex> masters;
        masters.reserve(view->entries.size());
        for (const auto& entry : view->entries) {
            const auto fe_master = entry.master_dof;
            if (fe_master < 0 || static_cast<std::size_t>(fe_master) >= forward_.size()) {
                continue;
            }
            const auto fs_master = forward_[static_cast<std::size_t>(fe_master)];
            if (fs_master < 0) {
                continue;
            }
            masters.push_back(fs_master);
        }
        return masters;
    }

    [[nodiscard]] std::vector<GlobalIndex> getAllConstrainedDofs() const override
    {
        FE_CHECK_NOT_NULL(constraints_, "PermutedAffineConstraintsQuery::constraints");
        const auto fe_dofs = constraints_->getConstrainedDofs();
        std::vector<GlobalIndex> fs_dofs;
        fs_dofs.reserve(fe_dofs.size());
        for (const auto fe : fe_dofs) {
            if (fe < 0 || static_cast<std::size_t>(fe) >= forward_.size()) {
                continue;
            }
            const auto fs = forward_[static_cast<std::size_t>(fe)];
            if (fs < 0) {
                continue;
            }
            fs_dofs.push_back(fs);
        }
        std::sort(fs_dofs.begin(), fs_dofs.end());
        fs_dofs.erase(std::unique(fs_dofs.begin(), fs_dofs.end()), fs_dofs.end());
        return fs_dofs;
    }

    [[nodiscard]] std::size_t numConstraints() const override
    {
        FE_CHECK_NOT_NULL(constraints_, "PermutedAffineConstraintsQuery::constraints");
        return constraints_->numConstraints();
    }

private:
    const constraints::AffineConstraints* constraints_{nullptr};
    std::span<const GlobalIndex> forward_{};
    std::span<const GlobalIndex> inverse_{};
};

struct NodalInterleavedDofMap {
    int dof_per_node{0};
    GlobalIndex n_nodes{0};
    sparsity::IndexRange owned_range{};

    std::vector<GlobalIndex> fe_to_fs{};
    std::vector<GlobalIndex> fs_to_fe{};

    std::vector<int> ghost_nodes{};
    std::vector<unsigned char> node_is_relevant{};
    std::vector<unsigned char> node_is_ghost{};
    std::vector<int> node_owner_rank{};
    // Partition-independent key per backend node (DofPermutation::node_key);
    // empty when a node has no vertex coordinates.
    std::vector<std::uint64_t> node_key{};

    [[nodiscard]] bool isGhostNode(int node) const noexcept
    {
        if (node < 0 || static_cast<std::size_t>(node) >= node_is_ghost.size()) {
            return false;
        }
        return node_is_ghost[static_cast<std::size_t>(node)] != 0;
    }

    [[nodiscard]] bool isRelevantDof(GlobalIndex dof) const noexcept
    {
        if (dof_per_node <= 0 || dof < 0) {
            return false;
        }
        const auto node = static_cast<GlobalIndex>(dof / dof_per_node);
        if (node < 0 || static_cast<std::size_t>(node) >= node_is_relevant.size()) {
            return false;
        }
        return node_is_relevant[static_cast<std::size_t>(node)] != 0;
    }

    [[nodiscard]] GlobalIndex mapFeToFs(GlobalIndex fe_dof) const noexcept
    {
        if (fe_dof < 0 || static_cast<std::size_t>(fe_dof) >= fe_to_fs.size()) {
            return INVALID_GLOBAL_INDEX;
        }
        return fe_to_fs[static_cast<std::size_t>(fe_dof)];
    }

    [[nodiscard]] int ownerRankForDof(GlobalIndex dof) const noexcept
    {
        if (dof_per_node <= 0 || dof < 0) {
            return -1;
        }
        const auto node = static_cast<GlobalIndex>(dof / dof_per_node);
        if (node < 0 || static_cast<std::size_t>(node) >= node_owner_rank.size()) {
            return -1;
        }
        return node_owner_rank[static_cast<std::size_t>(node)];
    }
};

namespace {

constexpr std::uint32_t kSfcBits = 21u;
constexpr std::uint64_t kSfcMaxCoord = (1ULL << kSfcBits) - 1ULL;

[[nodiscard]] std::uint64_t morton3D(std::uint32_t xi, std::uint32_t yi, std::uint32_t zi)
{
    auto spread = [](std::uint64_t v) -> std::uint64_t {
        v = (v | (v << 32)) & 0x1f00000000ffffULL;
        v = (v | (v << 16)) & 0x1f0000ff0000ffULL;
        v = (v | (v << 8)) & 0x100f00f00f00f00fULL;
        v = (v | (v << 4)) & 0x10c30c30c30c30c3ULL;
        v = (v | (v << 2)) & 0x1249249249249249ULL;
        return v;
    };

    const std::uint64_t x = spread(xi);
    const std::uint64_t y = spread(yi);
    const std::uint64_t z = spread(zi);
    return x | (y << 1) | (z << 2);
}

[[nodiscard]] std::uint64_t hilbertIndexND(std::span<const std::uint32_t> coords, std::uint32_t bits)
{
    const int n = static_cast<int>(coords.size());
    if (n <= 0 || bits == 0u) {
        return 0;
    }
    FE_THROW_IF(n > 3, InvalidArgumentException, "hilbertIndexND: only 2D/3D supported");
    FE_THROW_IF(bits > 21u, InvalidArgumentException, "hilbertIndexND: bits must be <= 21 for uint64 index");

    std::array<std::uint32_t, 3> x{0u, 0u, 0u};
    for (int i = 0; i < n; ++i) {
        x[static_cast<std::size_t>(i)] = coords[static_cast<std::size_t>(i)];
    }

    // John Skilling, "Programming the Hilbert curve" (2004): coord -> Hilbert index (transpose form).
    std::uint32_t M = 1u << (bits - 1u);
    for (std::uint32_t Q = M; Q > 1u; Q >>= 1u) {
        const std::uint32_t P = Q - 1u;
        for (int i = 0; i < n; ++i) {
            if ((x[static_cast<std::size_t>(i)] & Q) != 0u) {
                x[0] ^= P;
            } else {
                const std::uint32_t t = (x[0] ^ x[static_cast<std::size_t>(i)]) & P;
                x[0] ^= t;
                x[static_cast<std::size_t>(i)] ^= t;
            }
        }
    }

    for (int i = 1; i < n; ++i) {
        x[static_cast<std::size_t>(i)] ^= x[static_cast<std::size_t>(i - 1)];
    }

    std::uint32_t t = 0u;
    for (std::uint32_t Q = M; Q > 1u; Q >>= 1u) {
        if ((x[static_cast<std::size_t>(n - 1)] & Q) != 0u) {
            t ^= (Q - 1u);
        }
    }
    for (int i = 0; i < n; ++i) {
        x[static_cast<std::size_t>(i)] ^= t;
    }

    // Interleave transpose bits into a single integer.
    std::uint64_t index = 0;
    for (int b = static_cast<int>(bits) - 1; b >= 0; --b) {
        for (int i = 0; i < n; ++i) {
            index <<= 1u;
            index |= static_cast<std::uint64_t>((x[static_cast<std::size_t>(i)] >> static_cast<std::uint32_t>(b)) & 1u);
        }
    }
    return index;
}

[[nodiscard]] std::uint64_t sfcCodeNormalized(double x, double y, double z, dofs::SpatialCurveType curve)
{
    auto normalize = [](double v) -> std::uint32_t {
        v = std::max(0.0, std::min(1.0, v));
        return static_cast<std::uint32_t>(v * static_cast<double>(kSfcMaxCoord));
    };

    const std::uint32_t xi = normalize(x);
    const std::uint32_t yi = normalize(y);
    const std::uint32_t zi = normalize(z);

    if (curve == dofs::SpatialCurveType::Hilbert) {
        const std::array<std::uint32_t, 3> c{xi, yi, zi};
        return hilbertIndexND(std::span<const std::uint32_t>(c.data(), 3), kSfcBits);
    }
    return morton3D(xi, yi, zi);
}

} // namespace

[[nodiscard]] std::optional<NodalInterleavedDofMap> tryBuildNodalInterleavedDofMap(const dofs::DofHandler& dof_handler,
                                                                                   const dofs::FieldDofMap& field_map,
                                                                                   const assembly::IMeshAccess& mesh,
                                                                                   const dofs::DofDistributionOptions& dof_options)
{
    auto fail = [&](const std::string& reason) -> std::optional<NodalInterleavedDofMap> {
        if (dofPermutationTraceEnabled()) {
            std::ostringstream oss;
            oss << "FESystem::setup: nodal dof permutation unavailable: " << reason;
            FE_LOG_INFO(oss.str());
        }
        return std::nullopt;
    };

    const GlobalIndex total_dofs = dof_handler.getNumDofs();
    if (total_dofs <= 0) {
        return fail("total_dofs<=0");
    }

    const std::size_t n_fields = field_map.numFields();
    if (n_fields == 0u) {
        return fail("n_fields==0");
    }

    GlobalIndex n_nodes = -1;
    int dof_per_node = 0;
    for (std::size_t f = 0; f < n_fields; ++f) {
        const auto& field = field_map.getField(f);
        // Vector-basis spaces such as H(div)/H(curl) do not expose a meaningful node-interleaved
        // backend permutation. In that case, simply report that no nodal map is available and let
        // the caller fall back to the natural owner-contiguous FE numbering when possible.
        if (field.component_dof_layout != dofs::FieldComponentDofLayout::ComponentWise) {
            return fail("field component_dof_layout is not ComponentWise");
        }
        FE_THROW_IF(field.n_components <= 0, InvalidStateException,
                    "FESystem::setup: invalid field components for node-interleaved distributed sparsity");
        FE_THROW_IF(field.n_dofs % field.n_components != 0, InvalidStateException,
                    "FESystem::setup: field DOF count must be divisible by components for node-interleaved distributed sparsity");

        const GlobalIndex n_per_component = field.n_dofs / field.n_components;
        if (n_nodes < 0) {
            n_nodes = n_per_component;
        } else if (n_nodes != n_per_component) {
            return fail("fields have different dofs-per-component counts");
        }
        dof_per_node += field.n_components;
    }
    if (n_nodes <= 0 || dof_per_node <= 0) {
        return fail("n_nodes<=0 or dof_per_node<=0");
    }
    if (total_dofs != static_cast<GlobalIndex>(dof_per_node) * n_nodes) {
        return fail("total_dofs != dof_per_node*n_nodes");
    }

#if !FE_HAS_MPI
    (void)dof_handler;
    (void)field_map;
    (void)mesh;
    (void)dof_options;
    return fail("FE_HAS_MPI disabled");
#else
    // In MPI, overlap backends (FSILS) require that owned rows form a contiguous range in the
    // backend (node-interleaved) indexing. When FE global numbering is process-count independent
    // (e.g., DenseGlobalIds), owned nodes are typically non-contiguous in node space. To keep the
    // backend happy without changing FE numbering, build a backend node permutation that groups
    // nodes by owner rank (owner-contiguous), and optionally orders nodes spatially within each
    // owner block (Morton/Hilbert).

    const int my_rank = dof_options.my_rank;
    const int world_size = dof_options.world_size;
    if (my_rank < 0 || world_size <= 0 || my_rank >= world_size) {
        return fail("invalid my_rank/world_size");
    }

    // Spatial ordering within the owner block is optional but default-on (note 18).
    const bool explicit_spatial =
        dof_options.numbering == dofs::DofNumberingStrategy::Morton ||
        dof_options.numbering == dofs::DofNumberingStrategy::Hilbert;
    const bool default_spatial =
        dof_options.enable_spatial_locality_ordering &&
        dof_options.numbering == dofs::DofNumberingStrategy::Sequential;
    const bool want_spatial = explicit_spatial || default_spatial;
    const dofs::SpatialCurveType curve =
        explicit_spatial
            ? (dof_options.numbering == dofs::DofNumberingStrategy::Hilbert ? dofs::SpatialCurveType::Hilbert
                                                                           : dofs::SpatialCurveType::Morton)
            : dof_options.spatial_curve;

    const auto& part = dof_handler.getPartition();
    const auto owned_size = part.localOwnedSize();
    // Representative field/component used to identify node ownership. Prefer the field with the
    // fewest components so mixed systems can use a scalar nodal field (e.g. pressure) instead of a
    // block-numbered vector field whose components may be partitioned separately.
    std::size_t rep_field_idx = 0u;
    LocalIndex rep_components = std::numeric_limits<LocalIndex>::max();
    for (std::size_t f = 0; f < n_fields; ++f) {
        const auto& field = field_map.getField(f);
        if (field.component_dof_layout != dofs::FieldComponentDofLayout::ComponentWise ||
            field.n_components <= 0) {
            continue;
        }
        if (field.n_components < rep_components) {
            rep_components = field.n_components;
            rep_field_idx = f;
        }
    }
    const auto& rep_field = field_map.getField(rep_field_idx);
    if (rep_field.component_dof_layout != dofs::FieldComponentDofLayout::ComponentWise ||
        rep_field.n_components <= 0) {
        return fail("representative field is not component-wise");
    }

    const GlobalIndex rep_n_nodes = rep_field.n_dofs / std::max<GlobalIndex>(1, rep_field.n_components);
    if (rep_n_nodes != n_nodes) {
        return fail("representative field node count mismatch");
    }

    if (n_nodes > static_cast<GlobalIndex>(std::numeric_limits<int>::max())) {
        return fail("n_nodes exceeds MPI int count range");
    }
    std::vector<int> local_node_owner(static_cast<std::size_t>(n_nodes), -1);
    std::vector<int> local_node_owned_count(static_cast<std::size_t>(n_nodes), 0);
    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const GlobalIndex fe0 = field_map.componentToGlobal(rep_field_idx, 0, node);
        if (fe0 < 0 || fe0 >= total_dofs) {
            return fail("representative componentToGlobal(rep_field,0,node) out of range");
        }

        if (dof_handler.getDofMap().isOwnedDof(fe0)) {
            local_node_owner[static_cast<std::size_t>(node)] = my_rank;
            local_node_owned_count[static_cast<std::size_t>(node)] = 1;
        }
    }

    std::vector<int> node_owner(static_cast<std::size_t>(n_nodes), -1);
    std::vector<int> node_owned_count(static_cast<std::size_t>(n_nodes), 0);
    MPI_Allreduce(local_node_owner.data(),
                  node_owner.data(),
                  static_cast<int>(n_nodes),
                  MPI_INT,
                  MPI_MAX,
                  dof_options.mpi_comm);
    MPI_Allreduce(local_node_owned_count.data(),
                  node_owned_count.data(),
                  static_cast<int>(n_nodes),
                  MPI_INT,
                  MPI_SUM,
                  dof_options.mpi_comm);
    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const auto index = static_cast<std::size_t>(node);
        if (node_owned_count[index] != 1) {
            return fail("representative dof does not have exactly one owner");
        }
        if (node_owner[index] < 0 || node_owner[index] >= world_size) {
            return fail("representative dof owner outside [0,world_size)");
        }
    }

    auto decode_node_comp = [&](const dofs::FieldDescriptor& field,
                                GlobalIndex local_dof) -> std::optional<std::pair<GlobalIndex, LocalIndex>> {
        if (local_dof < 0 || local_dof >= field.n_dofs || field.n_components <= 0) {
            return std::nullopt;
        }
        if (field.component_layout.value_or(field_map.layout()) != dofs::FieldLayout::Block) {
            const auto c = static_cast<LocalIndex>(local_dof % field.n_components);
            const auto node = local_dof / field.n_components;
            return std::make_pair(node, c);
        }
        const GlobalIndex n_per_component = field.n_dofs / field.n_components;
        if (n_per_component <= 0) {
            return std::nullopt;
        }
        const auto component = static_cast<LocalIndex>(local_dof / n_per_component);
        return std::make_pair(local_dof % n_per_component, component);
    };

    // Ownership comes from the representative component. Different components
    // of a physical node need not have the same FE owner.
    std::string local_failure;
    const auto relevant_dofs = part.locallyRelevant().toVector();
    std::vector<GlobalIndex> relevant_nodes_fe;
    relevant_nodes_fe.reserve(relevant_dofs.size());
    for (const auto fe : relevant_dofs) {
        const auto fld = field_map.globalToField(fe);
        if (!fld) continue;
        const auto& field = field_map.getField(static_cast<std::size_t>(fld->first));
        const auto decoded = decode_node_comp(field, fld->second);
        if (!decoded || decoded->first < 0 || decoded->first >= n_nodes) {
            local_failure = "locally relevant DOF does not identify a field node";
            break;
        }
        relevant_nodes_fe.push_back(decoded->first);
    }
    std::sort(relevant_nodes_fe.begin(), relevant_nodes_fe.end());
    relevant_nodes_fe.erase(std::unique(relevant_nodes_fe.begin(), relevant_nodes_fe.end()), relevant_nodes_fe.end());

    std::vector<GlobalIndex> owned_nodes_fe;
    std::vector<GlobalIndex> ghost_nodes_fe;
    for (const auto node : relevant_nodes_fe) {
        if (node_owner[static_cast<std::size_t>(node)] == my_rank) {
            owned_nodes_fe.push_back(node);
        } else {
            ghost_nodes_fe.push_back(node);
        }
    }
    if (owned_size != static_cast<GlobalIndex>(owned_nodes_fe.size()) * dof_per_node) {
        local_failure = "owned FE row count does not match the representative nodes";
    }

    // Compute a spatial (Morton/Hilbert) ordering for owned nodes within this rank's owner block.
    struct OwnedNodeRec {
        std::uint64_t code{0};
        GlobalIndex node{-1};
        std::array<double, 3> xyz{0.0, 0.0, 0.0};
    };
    std::vector<OwnedNodeRec> owned_recs;
    owned_recs.reserve(owned_nodes_fe.size());

    const auto* emap = dof_handler.getEntityDofMap();
    const int dim = std::max(2, mesh.dimension());

    std::array<double, 3> min_xyz{std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity()};
    std::array<double, 3> max_xyz{-std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity()};

    for (const auto node : owned_nodes_fe) {
        const GlobalIndex fe0 = field_map.componentToGlobal(0, 0, node);
        if (fe0 < 0 || fe0 >= total_dofs) {
            local_failure = "componentToGlobal(0,0,node) out of range";
            break;
        }

        std::array<double, 3> xyz{static_cast<double>(node), static_cast<double>(node), static_cast<double>(node)};
        bool have_xyz = false;
        if (want_spatial && emap) {
            if (const auto ent = emap->getDofEntity(fe0); ent && ent->kind == dofs::EntityKind::Vertex) {
                const auto p = mesh.getNodeCoordinates(ent->id);
                xyz = {static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2])};
                have_xyz = true;
            }
        }
        (void)have_xyz;

        for (int a = 0; a < dim && a < 3; ++a) {
            const auto ax = static_cast<std::size_t>(a);
            min_xyz[ax] = std::min(min_xyz[ax], xyz[ax]);
            max_xyz[ax] = std::max(max_xyz[ax], xyz[ax]);
        }

        owned_recs.push_back(OwnedNodeRec{0u, node, xyz});
    }

    auto normalize_axis = [&](double v, int axis) -> double {
        const auto ax = static_cast<std::size_t>(axis);
        const double lo = min_xyz[ax];
        const double hi = max_xyz[ax];
        if (!(hi > lo)) {
            return 0.0;
        }
        return (v - lo) / (hi - lo);
    };

    if (want_spatial) {
        for (auto& rec : owned_recs) {
            const double x = normalize_axis(rec.xyz[0], 0);
            const double y = (dim >= 2) ? normalize_axis(rec.xyz[1], 1) : 0.0;
            const double z = (dim >= 3) ? normalize_axis(rec.xyz[2], 2) : 0.0;
            rec.code = sfcCodeNormalized(x, y, z, curve);
        }
    }

    std::sort(owned_recs.begin(), owned_recs.end(), [&](const OwnedNodeRec& a, const OwnedNodeRec& b) {
        if (a.code != b.code) {
            return a.code < b.code;
        }
        return a.node < b.node;
    });

    // The nodal layout is optional, but every rank must make the same
    // decision before any rank enters the following node exchange.
    const std::int64_t owned_count_local =
        local_failure.empty() ? static_cast<std::int64_t>(owned_recs.size()) : -1;
    std::vector<std::int64_t> owned_counts(static_cast<std::size_t>(world_size), 0);
    MPI_Allgather(&owned_count_local, 1, MPI_INT64_T,
                  owned_counts.data(), 1, MPI_INT64_T, dof_options.mpi_comm);
    if (std::find(owned_counts.begin(), owned_counts.end(), -1) != owned_counts.end()) {
        return fail(local_failure.empty() ? "incompatible nodal partition on another rank" : local_failure);
    }

    std::vector<std::int64_t> node_offsets(static_cast<std::size_t>(world_size) + 1u, 0);
    std::int64_t node_total = 0;
    for (int r = 0; r < world_size; ++r) {
        node_offsets[static_cast<std::size_t>(r)] = node_total;
        node_total += owned_counts[static_cast<std::size_t>(r)];
    }
    node_offsets[static_cast<std::size_t>(world_size)] = node_total;
    const std::int64_t node_offset = node_offsets[static_cast<std::size_t>(my_rank)];
    if (node_total != static_cast<std::int64_t>(n_nodes)) {
        std::ostringstream oss;
        oss << "sum owned node counts != n_nodes"
            << " node_total=" << node_total
            << " n_nodes=" << n_nodes;
        return fail(oss.str());
    }

    std::vector<int> owned_counts_int(static_cast<std::size_t>(world_size), 0);
    std::vector<int> owned_displs_int(static_cast<std::size_t>(world_size), 0);
    for (int r = 0; r < world_size; ++r) {
        if (owned_counts[static_cast<std::size_t>(r)] >
            static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            return fail("owned node count exceeds MPI int range");
        }
        if (node_offsets[static_cast<std::size_t>(r)] >
            static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            return fail("owned node displacement exceeds MPI int range");
        }
        owned_counts_int[static_cast<std::size_t>(r)] =
            static_cast<int>(owned_counts[static_cast<std::size_t>(r)]);
        owned_displs_int[static_cast<std::size_t>(r)] =
            static_cast<int>(node_offsets[static_cast<std::size_t>(r)]);
    }

    std::vector<GlobalIndex> local_owned_nodes(owned_recs.size(), INVALID_GLOBAL_INDEX);
    for (std::size_t i = 0; i < owned_recs.size(); ++i) {
        local_owned_nodes[i] = owned_recs[i].node;
    }

    std::vector<GlobalIndex> all_owned_nodes(static_cast<std::size_t>(node_total), INVALID_GLOBAL_INDEX);
    MPI_Allgatherv(local_owned_nodes.data(),
                   static_cast<int>(local_owned_nodes.size()),
                   MPI_INT64_T,
                   all_owned_nodes.data(),
                   owned_counts_int.data(),
                   owned_displs_int.data(),
                   MPI_INT64_T,
                   dof_options.mpi_comm);

    std::unordered_map<GlobalIndex, GlobalIndex> fe_node_to_backend;
    fe_node_to_backend.reserve(static_cast<std::size_t>(n_nodes));
    for (int r = 0; r < world_size; ++r) {
        const auto begin = static_cast<std::size_t>(node_offsets[static_cast<std::size_t>(r)]);
        const auto count = static_cast<std::size_t>(owned_counts[static_cast<std::size_t>(r)]);
        for (std::size_t i = 0; i < count; ++i) {
            const auto node = all_owned_nodes[begin + i];
            if (node < 0 || node >= n_nodes) {
                return fail("gathered owned FE node outside [0,n_nodes)");
            }
            const GlobalIndex backend_node =
                static_cast<GlobalIndex>(node_offsets[static_cast<std::size_t>(r)] +
                                         static_cast<std::int64_t>(i));
            const auto [it, inserted] = fe_node_to_backend.emplace(node, backend_node);
            if (!inserted && it->second != backend_node) {
                return fail("global FE node to backend node map conflict");
            }
        }
    }

    // The gathered owner lists already contain the global FE-to-backend map.
    std::vector<int> ghost_nodes_backend;
    ghost_nodes_backend.reserve(ghost_nodes_fe.size());
    for (const auto node : ghost_nodes_fe) {
        ghost_nodes_backend.push_back(static_cast<int>(fe_node_to_backend.at(node)));
    }

    std::sort(ghost_nodes_backend.begin(), ghost_nodes_backend.end());
    ghost_nodes_backend.erase(std::unique(ghost_nodes_backend.begin(), ghost_nodes_backend.end()),
                              ghost_nodes_backend.end());

    NodalInterleavedDofMap map;
    map.dof_per_node = dof_per_node;
    map.n_nodes = n_nodes;
    map.owned_range.first = static_cast<GlobalIndex>(node_offset) * dof_per_node;
    map.owned_range.last = static_cast<GlobalIndex>(node_offset + owned_count_local) * dof_per_node;
    map.ghost_nodes = std::move(ghost_nodes_backend);
    map.node_is_ghost.assign(static_cast<std::size_t>(n_nodes), 0);
    map.node_is_relevant.assign(static_cast<std::size_t>(n_nodes), 0);
    map.node_owner_rank.assign(static_cast<std::size_t>(n_nodes), -1);

    const GlobalIndex owned_node_start = static_cast<GlobalIndex>(node_offset);
    const GlobalIndex owned_node_end = static_cast<GlobalIndex>(node_offset + owned_count_local);
    for (GlobalIndex node = owned_node_start; node < owned_node_end; ++node) {
        if (node < 0 || node >= n_nodes) {
            return std::nullopt;
        }
        map.node_is_relevant[static_cast<std::size_t>(node)] = 1;
    }
    for (const int node : map.ghost_nodes) {
        if (node < 0 || static_cast<GlobalIndex>(node) >= n_nodes) {
            return fail("ghost backend node outside [0,n_nodes)");
        }
        map.node_is_ghost[static_cast<std::size_t>(node)] = 1;
        map.node_is_relevant[static_cast<std::size_t>(node)] = 1;
    }

    for (GlobalIndex node = 0; node < n_nodes; ++node) {
        const auto it = fe_node_to_backend.find(node);
        if (it == fe_node_to_backend.end()) {
            return fail("FE node missing backend mapping for owner ranks");
        }
        const GlobalIndex backend_node = it->second;
        if (backend_node < 0 || backend_node >= n_nodes) {
            return fail("backend owner node outside [0,n_nodes)");
        }
        const int owner = node_owner[static_cast<std::size_t>(node)];
        if (owner < 0 || owner >= world_size) {
            return fail("backend owner rank outside [0,world_size)");
        }
        map.node_owner_rank[static_cast<std::size_t>(backend_node)] = owner;
    }

	    map.fe_to_fs.assign(static_cast<std::size_t>(total_dofs), INVALID_GLOBAL_INDEX);
	    map.fs_to_fe.assign(static_cast<std::size_t>(total_dofs), INVALID_GLOBAL_INDEX);

	    // Fill a globally complete FE<->backend permutation. The FSILS matrix
        // still stores only owned rows plus the local halo, but PETSc-like
        // remote row insertion can carry arbitrary global FE columns that the
        // receiving rank must be able to map into backend column IDs.
	    for (GlobalIndex node = 0; node < n_nodes; ++node) {
	        const auto it = fe_node_to_backend.find(node);
	        if (it == fe_node_to_backend.end()) {
	            return fail("FE node missing backend mapping");
	        }
        const GlobalIndex backend_node = it->second;
        if (backend_node < 0 || backend_node >= n_nodes) {
            return fail("backend node outside [0,n_nodes)");
        }

        int comp_offset = 0;
        for (std::size_t f = 0; f < n_fields; ++f) {
            const auto& field = field_map.getField(f);
            for (LocalIndex c = 0; c < field.n_components; ++c) {
                const GlobalIndex fe = field_map.componentToGlobal(f, c, node);
                const GlobalIndex fs =
                    backend_node * static_cast<GlobalIndex>(dof_per_node) + static_cast<GlobalIndex>(comp_offset);
                if (fe < 0 || fe >= total_dofs || fs < 0 || fs >= total_dofs) {
                    return fail("fe or fs index outside [0,total_dofs)");
                }
                auto& fwd = map.fe_to_fs[static_cast<std::size_t>(fe)];
                auto& inv = map.fs_to_fe[static_cast<std::size_t>(fs)];
                if (fwd != INVALID_GLOBAL_INDEX && fwd != fs) {
                    return fail("forward permutation conflict");
                }
                if (inv != INVALID_GLOBAL_INDEX && inv != fe) {
                    return fail("inverse permutation conflict");
                }
                fwd = fs;
                inv = fe;
                ++comp_offset;
            }
        }
        if (comp_offset != dof_per_node) {
            return fail("comp_offset != dof_per_node");
        }
    }

    // Partition-independent node keys from the vertex coordinates, for
    // preconditioners whose construction must not depend on the partition.
    {
        std::vector<std::uint64_t> local_keys(static_cast<std::size_t>(n_nodes), 0u);
        int missing = 0;
        for (const auto& rec : owned_recs) {
            const auto it = fe_node_to_backend.find(rec.node);
            const GlobalIndex fe0 = field_map.componentToGlobal(0, 0, rec.node);
            bool found = false;
            if (it != fe_node_to_backend.end() && emap != nullptr && fe0 >= 0) {
                if (const auto ent = emap->getDofEntity(fe0); ent && ent->kind == dofs::EntityKind::Vertex) {
                    const auto p = mesh.getNodeCoordinates(ent->id);
                    std::uint64_t key = backends::nodeKeyFromCoordinates(
                        static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2]));
                    if (key == 0u) {
                        key = 1u;
                    }
                    local_keys[static_cast<std::size_t>(it->second)] = key;
                    found = true;
                }
            }
            missing = missing || !found;
        }
        int any_missing = missing;
        MPI_Allreduce(&missing, &any_missing, 1, MPI_INT, MPI_MAX, dof_options.mpi_comm);
        if (any_missing == 0) {
            map.node_key.assign(static_cast<std::size_t>(n_nodes), 0u);
            MPI_Allreduce(local_keys.data(), map.node_key.data(), static_cast<int>(n_nodes), MPI_UINT64_T, MPI_MAX,
                          dof_options.mpi_comm);
        }
    }

    if (dofPermutationTraceEnabled()) {
        std::ostringstream oss;
        oss << "FESystem::setup: nodal dof permutation built"
            << " total_dofs=" << total_dofs
            << " n_nodes=" << n_nodes
            << " dof_per_node=" << dof_per_node
            << " owned_nodes=" << owned_nodes_fe.size()
            << " ghost_nodes=" << map.ghost_nodes.size()
            << " owned_range=[" << map.owned_range.first << "," << map.owned_range.last << ")";
        FE_LOG_INFO(oss.str());

        const std::size_t sample_nodes =
            std::min<std::size_t>(owned_recs.size(), std::size_t{4});
        for (std::size_t i = 0; i < sample_nodes; ++i) {
            const auto fe_node = owned_recs[i].node;
            const auto backend_it = fe_node_to_backend.find(fe_node);
            if (backend_it == fe_node_to_backend.end()) {
                continue;
            }
            std::ostringstream sample;
            sample << "FESystem::setup: nodal dof permutation sample"
                   << " rank=" << my_rank
                   << " fe_node=" << fe_node
                   << " backend_node=" << backend_it->second;
            int comp_offset = 0;
            for (std::size_t f = 0; f < n_fields; ++f) {
                const auto& field = field_map.getField(f);
                for (LocalIndex c = 0; c < field.n_components; ++c) {
                    const GlobalIndex fe = field_map.componentToGlobal(f, c, fe_node);
                    const GlobalIndex fs =
                        backend_it->second * static_cast<GlobalIndex>(dof_per_node) +
                        static_cast<GlobalIndex>(comp_offset);
                    sample << " [backend_comp=" << comp_offset
                           << " field=" << field.name
                           << " field_comp=" << static_cast<int>(c)
                           << " fe=" << fe
                           << " fs=" << fs << "]";
                    ++comp_offset;
                }
            }
            FE_LOG_INFO(sample.str());
        }
    }
    return map;
#endif // FE_HAS_MPI
}

[[nodiscard]] bool fieldHandlerGroupsComponentsByPoint(const dofs::DofDistributionOptions& dof_options)
{
    // The monolithic DofMap is assembled by offsetting each finalized field
    // DofHandler. FieldDofMap must therefore describe the field handler's actual
    // numbering, not just the requested high-level numbering strategy.
    //
    // Spatial renumbering sorts all component DOFs by their physical coordinate.
    // Component-wise H1/ProductSpace fields assign the same coordinate to each
    // component of a scalar DOF, so the stable (curve, old-dof) ordering groups
    // components adjacent to each other: [u0,v0], [u1,v1], ...
    switch (dof_options.numbering) {
        case dofs::DofNumberingStrategy::Interleaved:
        case dofs::DofNumberingStrategy::Morton:
        case dofs::DofNumberingStrategy::Hilbert:
            return true;
        case dofs::DofNumberingStrategy::Sequential: {
            bool applies_default_spatial =
                dof_options.enable_spatial_locality_ordering;
            if (dof_options.world_size > 1 &&
                (dof_options.global_numbering != dofs::GlobalNumberingMode::OwnerContiguous ||
                 dof_options.reproducible_across_communicators)) {
                applies_default_spatial = false;
            }
            return applies_default_spatial;
        }
        case dofs::DofNumberingStrategy::Block:
        case dofs::DofNumberingStrategy::Hierarchical:
        case dofs::DofNumberingStrategy::CuthillMcKee:
            return false;
    }
    return false;
}

[[nodiscard]] dofs::FieldLayout fieldLayoutForSystem(std::size_t n_fields,
                                                     const dofs::DofDistributionOptions& dof_options)
{
    const bool interleaved = fieldHandlerGroupsComponentsByPoint(dof_options);
    if (n_fields > 1u) {
        return interleaved ? dofs::FieldLayout::FieldBlock : dofs::FieldLayout::Block;
    }
    return interleaved ? dofs::FieldLayout::Interleaved : dofs::FieldLayout::Block;
}

LocalIndex maxCellQuadraturePoints(const assembly::IMeshAccess& mesh,
                                   const spaces::FunctionSpace& test_space,
                                   int minimum_order)
{
    LocalIndex max_qpts = 0;
    mesh.forEachCell([&](GlobalIndex cell_id) {
        const auto cell_type = mesh.getCellType(cell_id);
        const auto& element = test_space.getElement(cell_type, cell_id);
        const auto quad_rule = quadrature::QuadratureFactory::cell_rule(cell_type, element, minimum_order);
        const auto n = static_cast<LocalIndex>(quad_rule->num_points());
        max_qpts = std::max(max_qpts, n);
    });

    return max_qpts;
}

ElementType faceTypeForFace(const assembly::IMeshAccess& mesh,
                            GlobalIndex face_id,
                            GlobalIndex cell_id)
{
    const ElementType cell_type = mesh.getCellType(cell_id);
    const LocalIndex local_face_id = mesh.getLocalFaceIndex(face_id, cell_id);

    elements::ReferenceElement ref = elements::ReferenceElement::create(cell_type);
    const auto& face_nodes = ref.face_nodes(static_cast<std::size_t>(local_face_id));

    switch (face_nodes.size()) {
        case 2:
            return ElementType::Line2;
        case 3:
            return ElementType::Triangle3;
        case 4:
            return ElementType::Quad4;
        default:
            throw FEException("FESystem::setup: unsupported face topology",
                              __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
}

LocalIndex maxBoundaryFaceQuadraturePoints(const assembly::IMeshAccess& mesh,
                                           const spaces::FunctionSpace& test_space,
                                           const spaces::FunctionSpace& trial_space)
{
    LocalIndex max_qpts = 0;
    mesh.forEachBoundaryFace(/*marker=*/-1, [&](GlobalIndex face_id, GlobalIndex cell_id) {
        const ElementType cell_type = mesh.getCellType(cell_id);
        const auto& test_element = test_space.getElement(cell_type, cell_id);
        const auto& trial_element = trial_space.getElement(cell_type, cell_id);

        const int quad_order = quadrature::QuadratureFactory::recommended_order(
            std::max(test_element.polynomial_order(), trial_element.polynomial_order()), false);

        const ElementType face_type = faceTypeForFace(mesh, face_id, cell_id);
        auto quad_rule = quadrature::QuadratureFactory::create(face_type, quad_order);
        max_qpts = std::max(max_qpts, static_cast<LocalIndex>(quad_rule->num_points()));
    });

    return max_qpts;
}

LocalIndex maxInteriorFaceQuadraturePoints(const assembly::IMeshAccess& mesh,
                                           const spaces::FunctionSpace& test_space,
                                           const spaces::FunctionSpace& trial_space)
{
    LocalIndex max_qpts = 0;
    mesh.forEachInteriorFace([&](GlobalIndex face_id, GlobalIndex cell_minus, GlobalIndex cell_plus) {
        const ElementType cell_type_minus = mesh.getCellType(cell_minus);
        const ElementType cell_type_plus = mesh.getCellType(cell_plus);

        const auto& test_element_minus = test_space.getElement(cell_type_minus, cell_minus);
        const auto& trial_element_minus = trial_space.getElement(cell_type_minus, cell_minus);
        const auto& test_element_plus = test_space.getElement(cell_type_plus, cell_plus);
        const auto& trial_element_plus = trial_space.getElement(cell_type_plus, cell_plus);

        const int quad_order = quadrature::QuadratureFactory::recommended_order(
            std::max({test_element_minus.polynomial_order(),
                      trial_element_minus.polynomial_order(),
                      test_element_plus.polynomial_order(),
                      trial_element_plus.polynomial_order()}),
            false);

        const ElementType face_type_minus = faceTypeForFace(mesh, face_id, cell_minus);
        const ElementType face_type_plus = faceTypeForFace(mesh, face_id, cell_plus);
        FE_THROW_IF(face_type_minus != face_type_plus, InvalidStateException,
                    "FESystem::setup: interior face has mismatched face topology between adjacent cells");

        auto quad_rule = quadrature::QuadratureFactory::create(face_type_minus, quad_order);
        max_qpts = std::max(max_qpts, static_cast<LocalIndex>(quad_rule->num_points()));
    });

    return max_qpts;
}


[[nodiscard]] bool sparsityRefreshEnvFlag(const char* name)
{
    const char* env = environment::value(name);
    return env != nullptr && env[0] != '\0' && std::string(env) != "0";
}

// First difference between two finalized distributed patterns (owned rows,
// ghost columns, ghost rows), or an empty string when they are identical.
[[nodiscard]] std::string firstDistributedPatternDifference(
    const sparsity::DistributedSparsityPattern& a,
    const sparsity::DistributedSparsityPattern& b,
    bool compare_ghost_row_columns = true)
{
    if (a.ownedRows().first != b.ownedRows().first || a.ownedRows().last != b.ownedRows().last ||
        a.ownedCols().first != b.ownedCols().first || a.ownedCols().last != b.ownedCols().last ||
        a.globalRows() != b.globalRows() || a.globalCols() != b.globalCols()) {
        return "ownership ranges or global sizes";
    }
    for (GlobalIndex row = a.ownedRows().first; row < a.ownedRows().last; ++row) {
        const auto ca = a.getOwnedRowGlobalCols(row);
        const auto cb = b.getOwnedRowGlobalCols(row);
        if (ca != cb) {
            return "owned row " + std::to_string(row) + " (" + std::to_string(ca.size()) +
                   " vs " + std::to_string(cb.size()) + " columns)";
        }
    }
    const auto ga = a.getGhostColMap();
    const auto gb = b.getGhostColMap();
    if (!std::equal(ga.begin(), ga.end(), gb.begin(), gb.end())) {
        return "ghost column map";
    }
    if (a.numGhostRows() != b.numGhostRows()) {
        return "ghost row count";
    }
    if (a.numGhostRows() > 0) {
        const auto ra = a.getGhostRowMap();
        const auto rb = b.getGhostRowMap();
        if (!std::equal(ra.begin(), ra.end(), rb.begin(), rb.end())) {
            return "ghost row map";
        }
        for (GlobalIndex g = 0; compare_ghost_row_columns && g < a.numGhostRows(); ++g) {
            const auto xa = a.getGhostRowCols(g);
            const auto xb = b.getGhostRowCols(g);
            if (!std::equal(xa.begin(), xa.end(), xb.begin(), xb.end())) {
                return "ghost row " + std::to_string(ra[static_cast<std::size_t>(g)]) + " columns";
            }
        }
    }
    return {};
}

/// Whether StateField(@p field) occurs in @p node outside every derivative.
[[nodiscard]] bool occursUndifferentiatedIn(const forms::FormExprNode& node, FieldId field)
{
    switch (node.type()) {
    case forms::FormExprType::Gradient:
    case forms::FormExprType::Divergence:
    case forms::FormExprType::Curl:
    case forms::FormExprType::Hessian:
    case forms::FormExprType::TimeDerivative:
        return false;
    case forms::FormExprType::StateField:
    case forms::FormExprType::DiscreteField:
        return node.fieldId().has_value() && *node.fieldId() == field;
    default:
        break;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && occursUndifferentiatedIn(*child, field)) {
            return true;
        }
    }
    return false;
}

// Strip literal factors when recognizing a spatially uniform multiplier of
// div(v). A spatially varying coefficient also has a volume term under IBP.
const forms::FormExprNode& withoutConstantFactors(const forms::FormExprNode& node)
{
    using Type = forms::FormExprType;
    const auto children = node.children();
    if (node.type() == Type::Negate) return withoutConstantFactors(*children[0]);
    if (node.type() == Type::Multiply) {
        if (children[0]->type() == Type::Constant) return withoutConstantFactors(*children[1]);
        if (children[1]->type() == Type::Constant) return withoutConstantFactors(*children[0]);
    }
    return node;
}

bool constantShiftOnlyTestsDivergence(const forms::FormExprNode& expr, FieldId scalar,
                                      FieldId test, bool in_cell = false)
{
    using Type = forms::FormExprType;
    const auto& node = withoutConstantFactors(expr);
    if (!occursUndifferentiatedIn(node, scalar)) return true;
    const auto children = node.children();
    if (node.type() == Type::CellIntegral)
        return constantShiftOnlyTestsDivergence(*children[0], scalar, test, true);
    if (node.type() == Type::Add || node.type() == Type::Subtract)
        return constantShiftOnlyTestsDivergence(*children[0], scalar, test, in_cell) &&
               constantShiftOnlyTestsDivergence(*children[1], scalar, test, in_cell);
    if (!in_cell || node.type() != Type::Multiply) return false;
    auto product = [&](const forms::FormExprNode& left, const forms::FormExprNode& right) {
        const auto& field = withoutConstantFactors(left);
        const auto& div = withoutConstantFactors(right);
        if (field.type() != Type::StateField || field.fieldId() != scalar ||
            div.type() != Type::Divergence) return false;
        const auto* v = div.children().front();
        return v->type() == Type::TestFunction && v->fieldId().value_or(test) == test;
    };
    return product(*children[0], *children[1]) || product(*children[1], *children[0]);
}

/**
 * Whether the rows of a test field fix the constant of @p field: @p row is the
 * residual of one test field (its rows); with the test function set to 1 it
 * is the sum of those rows, and a constant shift of @p field changes it
 * through the Jacobian (a frozen copy of @p field is data, as in the tangent).
 * (GlobalRowKernel::anchorsConstantModeOf asks the same of a global row.)
 */
[[nodiscard]] bool rowsFixTheConstantOf(const forms::FormExpr& row, FieldId field)
{
    if (!row.isValid()) {
        return false;
    }
    const auto unit_row = row.transformNodes([](const forms::FormExprNode& node) -> std::optional<forms::FormExpr> {
        if (node.type() == forms::FormExprType::TestFunction) {
            return forms::FormExpr::constant(Real(1.0));
        }
        return std::nullopt;
    });
    if (!unit_row.isValid() || !occursUndifferentiatedIn(*unit_row.node(), field)) {
        return false;
    }
    // The columns of the rows' Jacobian: a frozen copy is data there.
    const auto derivative = forms::simplify(forms::directionalDerivativeWrtField(
        unit_row, field, forms::FormExpr::constant(Real(1.0)), /*discrete_fields_vary=*/false));
    if (!derivative.isValid()) {
        return false;
    }
    const auto value = derivative.node()->constantValue();
    return !(derivative.node()->type() == forms::FormExprType::Constant && value.has_value() &&
             *value == Real(0.0));
}

/// Whether @p rec is a global unknown (a multiplier).  A global field of
/// prescribed data (the previous or lagged value of one) has no DOF in the
/// unknowns, the matrix or the bordered block.
[[nodiscard]] bool isGlobalUnknown(const FieldRecord& rec) noexcept
{
    return rec.scope == FieldScope::Global && rec.source_kind == FieldSourceKind::Unknown;
}

[[nodiscard]] bool hasGlobalFieldRecords(const FieldRegistry& registry) noexcept
{
    return std::any_of(registry.records().begin(), registry.records().end(), isGlobalUnknown);
}

/**
 * The DOFs of a global field: one per scalar, the same for every cell.  The
 * lowest rank owns them (as MixedRowOwnershipPolicy::SingleOwner does for the
 * monolithic auxiliary rows) and the other ranks hold them as ghosts.  They
 * have no mesh entity, so the handler has no EntityDofMap.
 */
[[nodiscard]] dofs::DofHandler makeGlobalFieldDofHandler(const FieldRecord& rec,
                                                         GlobalIndex n_cells,
                                                         const dofs::DofDistributionOptions& options)
{
    constexpr int kOwnerRank = 0;
    const auto n = static_cast<GlobalIndex>(rec.space->value_dimension());
    FE_THROW_IF(n <= 0, InvalidArgumentException,
                "FESystem::setup: global field '" + rec.name + "' has no scalars");
    const bool owner = options.my_rank == kOwnerRank;

    std::vector<GlobalIndex> dofs(static_cast<std::size_t>(n));
    for (GlobalIndex d = 0; d < n; ++d) {
        dofs[static_cast<std::size_t>(d)] = d;
    }
    dofs::DofMap map(n_cells, n, static_cast<LocalIndex>(n));
    for (GlobalIndex cell = 0; cell < n_cells; ++cell) {
        map.setCellDofs(cell, dofs);
    }
    map.setNumDofs(n);
    map.setNumLocalDofs(owner ? n : 0);
    map.setMyRank(options.my_rank);
    map.setDofOwnership([](GlobalIndex) { return kOwnerRank; });

    dofs::DofPartition partition(owner ? dofs::IndexSet(0, n) : dofs::IndexSet(),
                                 owner ? dofs::IndexSet() : dofs::IndexSet(0, n));
    partition.setGlobalSize(n);

    dofs::DofHandler handler;
    handler.setDofMap(std::move(map));
    handler.setPartition(std::move(partition));
    handler.setRankInfo(options.my_rank, options.world_size);
#if FE_HAS_MPI
    handler.setMpiComm(options.mpi_comm);
#endif
    handler.finalize();
    return handler;
}

/**
 * Bind the quadrature of the global rows: the order-0 element of every cell
 * type of the mesh gets the largest quadrature order of the system's volume
 * fields (on any rank), so a global test function's rows use the rule of the
 * highest-order field's rows.
 */
void bindGlobalSpaceQuadrature(const FieldRegistry& registry,
                               const assembly::IMeshAccess& mesh,
                               const dofs::DofDistributionOptions& options)
{
    std::vector<ElementType> cell_types;
    std::vector<GlobalIndex> type_cells;
    mesh.forEachCell([&](GlobalIndex cell) {
        const auto type = mesh.getCellType(cell);
        if (std::find(cell_types.begin(), cell_types.end(), type) == cell_types.end()) {
            cell_types.push_back(type);
            type_cells.push_back(cell);
        }
    });

    int order = 0;
    for (const auto& rec : registry.records()) {
        if (rec.scope != FieldScope::VolumeCell || !rec.space) {
            continue;
        }
        for (std::size_t i = 0; i < cell_types.size(); ++i) {
            const auto& element = rec.space->getElement(cell_types[i], type_cells[i]);
            const auto rule = element.quadrature();
            order = std::max(order,
                             rule ? rule->order()
                                  : quadrature::QuadratureFactory::recommended_order(
                                        element.polynomial_order(), false));
        }
    }
    order = std::max(order, quadrature::QuadratureFactory::recommended_order(0, false));
#if FE_HAS_MPI
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (mpi_initialized && options.world_size > 1) {
        int global_order = order;
        MPI_Allreduce(&order, &global_order, 1, MPI_INT, MPI_MAX, options.mpi_comm);
        order = global_order;
    }
#else
    (void)options;
#endif

    for (const auto& rec : registry.records()) {
        if (rec.scope != FieldScope::Global) {
            continue;
        }
        const auto* space = dynamic_cast<const spaces::GlobalSpace*>(rec.space.get());
        FE_CHECK_NOT_NULL(space, "FESystem::setup: global field space");
        space->bindQuadrature(cell_types, order);
    }
}

/**
 * Assembly paths that cannot carry a global field.  Every cell couples to its
 * DOF: colored or work-stream assembly would give each cell its own color,
 * and OwnedRowsOnly drops the other ranks' contributions to the global rows.
 */
void validateGlobalFieldAssembly(const assembly::AssemblyOptions& options,
                                 std::string_view assembler_name,
                                 int mpi_world_size)
{
    std::string name(assembler_name);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    name.erase(std::remove_if(name.begin(), name.end(),
                              [](unsigned char c) { return std::isspace(c) != 0; }),
               name.end());
    const bool supported_name = name.empty() || name == "auto" || name == "autoassembler" ||
                                name == "standard" || name == "standardassembler" ||
                                name == "parallel" || name == "parallelassembler";
    FE_THROW_IF(!supported_name, NotImplementedException,
                "FESystem::setup: a global field couples every cell to its DOF; assemble it with the "
                "standard or parallel assembler (not '" + std::string(assembler_name) + "')");
    FE_THROW_IF(options.use_coloring, NotImplementedException,
                "FESystem::setup: a global field couples every cell to its DOF, so colored assembly would "
                "give each cell its own color; leave use_coloring off (threads insert in cell order)");
    FE_THROW_IF(mpi_world_size > 1 && options.ghost_policy == assembly::GhostPolicy::OwnedRowsOnly,
                NotImplementedException,
                "FESystem::setup: the rows of a global test function sum over every rank's cells, and "
                "GhostPolicy::OwnedRowsOnly drops the other ranks' contributions; use ReverseScatter");
}

} // namespace

void FESystem::validateGlobalMultiplierConstraints() const
{
    const auto comm = activeCollectiveCommunicator(dof_handler_);
    std::vector<std::pair<GlobalIndex, GlobalIndex>> global_ranges;
    for (const auto& rec : field_registry_.records()) {
        if (!isGlobalUnknown(rec)) {
            continue;
        }
        const auto offset = field_dof_offsets_[static_cast<std::size_t>(rec.id)];
        const auto count = field_dof_handlers_[static_cast<std::size_t>(rec.id)].getNumDofs();
        global_ranges.emplace_back(offset, offset + count);
        // A multiplier is the unknown of its own constraint: no condition,
        // gauge or other constraint may fix it.
        bool constrained = false;
        for (GlobalIndex d = offset; d < offset + count; ++d) {
            constrained = constrained || affine_constraints_.isConstrained(d);
        }
        FE_THROW_IF(collectiveAnyTrue(constrained, comm), InvalidArgumentException,
                    "FESystem::setup: the DOF of the global field '" + rec.name +
                        "' is constrained; a multiplier is the unknown of its own constraint and takes no "
                        "boundary condition, gauge or other constraint");
    }
    const auto is_global_dof = [&](GlobalIndex dof) {
        return std::any_of(global_ranges.begin(), global_ranges.end(),
                           [dof](const auto& range) { return dof >= range.first && dof < range.second; });
    };

    // A global row without a D block whose every coupled DOF is constrained
    // vanishes after the constraints, and so does the multiplier's column:
    // the multiplier and an essential condition fix the same DOFs.
    for (const auto& tag : operator_registry_.list()) {
        const auto pattern_it = sparsity_by_op_.find(tag);
        for (const auto& kernel : operator_registry_.get(tag).global) {
            const auto* row_kernel = dynamic_cast<const GlobalRowKernel*>(kernel.get());
            if (row_kernel == nullptr || !row_kernel->pointTermFields().empty()) {
                continue;
            }
            std::size_t free_columns = 0;
            const auto row = fieldDofOffset(row_kernel->testField());
            if (hasBorderedGlobalFields()) {
                // The bordered global rows are not in the graph; setup kept
                // the field DOFs each of them couples to.
                const auto rows_it = bordered_global_row_columns_.find(tag);
                const auto bordered_row = static_cast<std::size_t>(row - dof_handler_.getNumDofs());
                if (rows_it != bordered_global_row_columns_.end() && bordered_row < rows_it->second.size()) {
                    for (const auto col : rows_it->second[bordered_row]) {
                        if (!affine_constraints_.isConstrained(col)) {
                            ++free_columns;
                        }
                    }
                }
            } else if (pattern_it != sparsity_by_op_.end() && pattern_it->second) {
                for (const auto col : pattern_it->second->getRowIndices(row)) {
                    if (!is_global_dof(col) && !affine_constraints_.isConstrained(col)) {
                        ++free_columns;
                    }
                }
            }
            FE_THROW_IF(collectiveSumSize(free_columns, comm) == 0u, InvalidArgumentException,
                        "FESystem::setup: every DOF the row of the multiplier '" +
                            row_kernel->testFieldName() + "' couples to (operator '" + tag +
                            "') is constrained, so its row and column vanish and the system is singular: "
                            "the multiplier and an essential condition (or another constraint) fix the same "
                            "DOFs; drop one of them");
        }
    }
}

void FESystem::refuseGaugeTypeMultipliersUnderBorderedLowering() const
{
    FE_CHECK_NOT_NULL(gauge_registry_.get(), "FESystem::setup: gauge registry");
    // A multiplier is gauge-type when the row of a global field is the only
    // anchoring of a constant mode: without that row the field block is
    // singular, and the bordered correction solves with the field block.
    for (const auto& mode : gauge_registry_->resolvedModes()) {
        if (mode.status != gauge::GaugeStatus::Anchored) {
            continue;
        }
        FieldId multiplier = INVALID_FIELD_ID;
        bool anchored_otherwise = false;
        for (const auto& evidence : mode.anchoring) {
            if (evidence.verdict != gauge::AnchoringVerdict::Anchored &&
                evidence.verdict != gauge::AnchoringVerdict::PartiallyAnchored) {
                continue;
            }
            if (evidence.multiplier == INVALID_FIELD_ID) {
                anchored_otherwise = true;
                break;
            }
            multiplier = evidence.multiplier;
        }
        if (anchored_otherwise || multiplier == INVALID_FIELD_ID) {
            continue;
        }
        const auto& field = field_registry_.get(mode.candidate.field).name;
        FE_THROW(InvalidArgumentException,
                 "FESystem::setup: the multiplier '" + field_registry_.get(multiplier).name +
                     "' is a gauge: its row alone fixes the constant of field '" + field +
                     "', so the field block is singular without it, and the bordered lowering (a backend "
                     "with a fixed node layout, such as FSILS) solves with the field block; drop the "
                     "multiplier and let the automatic gauge fix the constant, or use the InMatrix lowering "
                     "with a backend that has a variable block layout");
    }
}

void FESystem::validateTraceMultiplierRows() const
{
    const auto comm = activeCollectiveCommunicator(dof_handler_);
    for (const auto& def : system_constraint_defs_) {
        const auto* restriction = dynamic_cast<const constraints::SupportRestrictionConstraint*>(def.get());
        if (restriction == nullptr) {
            continue;
        }
        const auto multiplier = restriction->field();
        // The fields the multiplier's rows hold: the unknowns of its constraint.
        std::vector<FieldId> coupled;
        for (const auto& rec : formulation_records_) {
            for (const auto& [test, trial] : rec.block_couplings) {
                if (test == multiplier && trial != multiplier &&
                    std::find(coupled.begin(), coupled.end(), trial) == coupled.end()) {
                    coupled.push_back(trial);
                }
            }
        }
        const auto dead = restriction->rowsWithoutFreeCoupling(*this, affine_constraints_, coupled);
        const auto total = collectiveSumSize(dead.count, comm);
        if (total == 0u) {
            continue;
        }
        std::string names;
        for (const auto field : coupled) {
            names += (names.empty() ? "'" : ", '") + field_registry_.get(field).name + "'";
        }
        FE_THROW(InvalidArgumentException,
                 "FESystem::setup: " + std::to_string(total) + " degree(s) of freedom of the trace multiplier '" +
                     field_registry_.get(multiplier).name + "' (restricted to " +
                     constraints::supportDomainKindName(restriction->domainKind()) + " " +
                     std::to_string(restriction->marker()) + ") couple only to fixed degrees of freedom of " +
                     names + ": their rows and columns vanish and the system is singular.  An essential "
                     "condition (or another constraint) and the multiplier fix the same degrees of freedom; "
                     "drop one of them");
    }
}

SetupStoragePlan FESystem::computeSetupStoragePlan() const
{
    SetupStoragePlan plan;

    for (const auto& rec : field_registry_.records()) {
        FE_CHECK_NOT_NULL(rec.space.get(), "FESystem::computeSetupStoragePlan: field.space");
        const auto* field_mesh_access =
            (rec.scope == FieldScope::VolumeCell) ? mesh_access_.get() : nullptr;
        auto req = storageRequirementsForSpace(*rec.space, field_mesh_access);
        if (rec.scope == FieldScope::InterfaceFace) {
            req.interface_face_topology = true;
        }
        plan.merge(req, "field:" + rec.name);
    }

    for (const auto& tag : operator_registry_.list()) {
        const auto& def = operator_registry_.get(tag);

        SetupStorageRequirements req;
        forEachTermKernel(
            def,
            [&](OperatorTermKind kind, const assembly::AssemblyKernel* kernel, FieldId) {
                FE_CHECK_NOT_NULL(kernel, "FESystem::computeSetupStoragePlan: null kernel");
                switch (kind) {
                    case OperatorTermKind::Cell:
                    case OperatorTermKind::CutVolume:
                        break;
                    case OperatorTermKind::Boundary:
                        req.boundary_face_topology = true;
                        break;
                    case OperatorTermKind::InteriorFace:
                        req.interior_face_topology = true;
                        break;
                    case OperatorTermKind::InterfaceFace:
                        req.interface_face_topology = true;
                        break;
                }
                mergeKernelDomainRequirements(kernel, req);
            },
            [&](const GlobalKernel*) { req.cell_topology = true; });
        plan.merge(req, "operator:" + tag);
    }

    if (operator_backends_) {
        plan.merge(operator_backends_->storageRequirements(), "operator_backends");
    }

    for (const auto& c : system_constraint_defs_) {
        FE_CHECK_NOT_NULL(c.get(), "FESystem::computeSetupStoragePlan: system constraint");
        plan.merge(c->storageRequirements(), "system_constraint");
    }

    if (fe_quantity_registry_) {
        SetupStorageRequirements req;
        for (const auto& def : fe_quantity_registry_->all()) {
            mergeQuantityRequirements(def, req);
        }
        plan.merge(req, "fe_quantities");
    }

    std::size_t unknown_volume_fields = 0;
    std::size_t unknown_fields = 0;
    for (const auto& rec : field_registry_.records()) {
        if (rec.source_kind != FieldSourceKind::Unknown) {
            continue;
        }
        ++unknown_fields;
        if (rec.scope == FieldScope::VolumeCell) {
            ++unknown_volume_fields;
        }
    }
    const bool single_volume_field =
        unknown_fields == 1u && unknown_volume_fields == 1u;
    plan.can_alias_single_field_dof_map = single_volume_field;

    return plan;
}

bool FESystem::rebindCutFieldLayout()
{
    FE_THROW_IF(!has_last_setup_, InvalidStateException,
                "FESystem::rebindCutFieldLayout requires an initial setup");
    const auto* maps = cut_integration_context_ ? cut_integration_context_->fieldDofMaps().get() : nullptr;
    const bool rebuild = !is_setup_ || !assembly::CutFieldDofMaps::sameFieldLayout(setup_cut_field_maps_.get(), maps);
    const auto comm = activeCollectiveCommunicator(*this);
    if (!collectiveAnyTrue(rebuild, comm))
        return false;
    setup(last_setup_options_, last_setup_inputs_);
    return true;
}

void FESystem::setup(const SetupOptions& user_opts, const SetupInputs& inputs)
{
    SetupOptions opts = user_opts;

    if (cut_integration_context_transaction_backup_)
        cut_integration_context_transaction_backup_->setup_attempted = true;
    invalidateSetup();

    FE_THROW_IF(field_registry_.size() == 0u, InvalidStateException,
                "FESystem::setup: no fields registered");

    // ---------------------------------------------------------------------
    // DOFs (multi-field)
    // ---------------------------------------------------------------------
    dof_handler_ = dofs::DofHandler{};
    field_dof_handlers_.clear();
    field_dof_offsets_.clear();
    const auto cut_maps = cut_integration_context_ ? cut_integration_context_->fieldDofMaps() : nullptr;
    const bool rebind_cut_field_layout =
        !assembly::CutFieldDofMaps::sameFieldLayout(setup_cut_field_maps_.get(), cut_maps.get());
    setup_cut_field_maps_ = cut_maps;

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    if (!mesh_ && inputs.mesh) {
        mesh_ = inputs.mesh;
        coord_cfg_ = inputs.coord_cfg;
        mesh_access_ = std::make_shared<assembly::MeshAccess>(*mesh_, coord_cfg_);
        if (!search_access_) {
            search_access_ = std::make_shared<MeshSearchAccess>(*mesh_, coord_cfg_);
        }
    }

    if (mesh_) {
        opts.dof_options.my_rank = mesh_->rank();
        opts.dof_options.world_size = mesh_->world_size();
#  if FE_HAS_MPI && defined(MESH_HAS_MPI)
        opts.dof_options.mpi_comm = mesh_->mpi_comm();
#  endif
    }
#endif

    last_setup_options_ = user_opts;
    last_setup_inputs_ = inputs;
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    if (!last_setup_inputs_.mesh && mesh_) {
        last_setup_inputs_.mesh = mesh_;
        last_setup_inputs_.coord_cfg = coord_cfg_;
    }
#endif
    has_last_setup_ = true;

    setup_storage_plan_ = computeSetupStoragePlan();

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    if (mesh_) {
        opts.dof_options.topology_completion = dofs::TopologyCompletion::RequireComplete;
        const auto& req = setup_storage_plan_.requirements;
        auto& mutable_mesh = const_cast<svmp::Mesh&>(*mesh_);
        auto& mesh_base = mutable_mesh.base();

        MeshFinalizeOptions mesh_storage{};
        mesh_storage.edge_storage = req.edge_topology;
        if (req.interior_face_topology ||
            (mesh_base.dim() == 2 && req.edge_topology)) {
            mesh_storage.codim1_storage = MeshCodim1StorageMode::Full;
        } else if (req.boundary_face_topology) {
            mesh_storage.codim1_storage = MeshCodim1StorageMode::BoundaryOnly;
        } else {
            mesh_storage.codim1_storage = MeshCodim1StorageMode::None;
        }

        const bool needs_faces =
            mesh_storage.codim1_storage != MeshCodim1StorageMode::None;
        const bool boundary_faces_already_planned =
            mesh_storage.codim1_storage == MeshCodim1StorageMode::BoundaryOnly &&
            mesh_base.codim1_storage_mode() == MeshCodim1StorageMode::BoundaryOnly;
        const bool faces_missing =
            needs_faces && mesh_base.n_faces() == 0u && !boundary_faces_already_planned;
        const bool needs_full_faces =
            mesh_storage.codim1_storage == MeshCodim1StorageMode::Full;

        const bool edges_missing =
            mesh_storage.edge_storage && mesh_base.n_edges() == 0u;
        bool topology_ownership_refresh_required = false;
        if (needs_full_faces &&
            mesh_base.codim1_storage_mode() == MeshCodim1StorageMode::BoundaryOnly) {
            materializeFullCodim1TopologyPreservingFaceMetadata(mesh_base, mesh_storage);
            topology_ownership_refresh_required = true;
        } else if (faces_missing || edges_missing) {
            if (!faces_missing) {
                mesh_storage.codim1_storage = mesh_base.codim1_storage_mode();
            }
            mesh_base.finalize(mesh_storage);
            topology_ownership_refresh_required = true;
        }
        // Rebuilding FE state for a field-layout or field-value change must
        // not masquerade as repartitioning.  Refresh derived face/edge
        // ownership only when this setup invocation materialized topology.
        if (topology_ownership_refresh_required) {
            mutable_mesh.refresh_topology_ownership();
        }
    }
#endif

#if FE_HAS_MPI
    {
        const CollectiveCommunicator options_comm(opts.dof_options.mpi_comm);
        if (opts.dof_options.world_size == 1 &&
            opts.dof_options.my_rank == 0 &&
            options_comm.size() > 1) {
            opts.dof_options.my_rank = options_comm.rank();
            opts.dof_options.world_size = options_comm.size();
        }
    }
#endif

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    std::optional<dofs::MeshTopologyInfo> mesh_access_topology_override;
    if (!mesh_ && !inputs.topology_override.has_value() && mesh_access_) {
        mesh_access_topology_override = meshTopologyFromAccess(*mesh_access_, opts.dof_options.my_rank);
    }
#endif
    const dofs::MeshTopologyInfo* active_topology_override = nullptr;
    if (inputs.topology_override.has_value()) {
        active_topology_override = &*inputs.topology_override;
    }
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    else if (mesh_access_topology_override.has_value()) {
        active_topology_override = &*mesh_access_topology_override;
    }
#endif

    const auto n_fields = field_registry_.size();
    field_dof_handlers_.resize(n_fields);
    field_dof_offsets_.assign(n_fields, 0);
    std::vector<const FieldRecord*> unknown_field_records;
    unknown_field_records.reserve(n_fields);
    for (const auto& rec : field_registry_.records()) {
        if (rec.source_kind == FieldSourceKind::Unknown) {
            unknown_field_records.push_back(&rec);
        }
    }

    auto interface_mesh_for_field = [&](const FieldRecord& rec) -> const svmp::InterfaceMesh* {
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
        if (rec.scope != FieldScope::InterfaceFace) {
            return nullptr;
        }
        auto iface_it = interface_meshes_.find(rec.interface_marker);
        FE_THROW_IF(iface_it == interface_meshes_.end() || !iface_it->second,
                    InvalidArgumentException,
                    "FESystem::setup: missing InterfaceMesh for interface-scoped field '" +
                        rec.name + "' on interface marker " +
                        std::to_string(rec.interface_marker));
        return iface_it->second.get();
#else
        (void)rec;
        return nullptr;
#endif
    };

    if (setup_cut_field_maps_ && !setup_cut_field_maps_->bindings().empty()) {
#if FE_HAS_MPI
        const CollectiveCommunicator comm(opts.dof_options.mpi_comm);
#else
        const CollectiveCommunicator comm;
#endif
        std::exception_ptr failure;
        try {
            for (const auto& [id, binding] : setup_cut_field_maps_->bindings()) {
                const auto& rec = field_registry_.get(id);
                const auto& handler = *binding.handler;
                FE_THROW_IF(
                    rec.scope != FieldScope::VolumeCell || rec.source_kind != FieldSourceKind::Unknown ||
                        fieldMeshParticipant(id) != nullptr || rec.components != binding.components,
                    InvalidArgumentException, "FESystem::setup: incompatible cut field '" + rec.name + "'");
                FE_THROW_IF(handler.getDofMap().getNumCells() != meshAccess().numCells() ||
                                handler.getDofMap().myRank() != comm.rank() ||
                                handler.getPartition().globalSize() != handler.getNumDofs(),
                            InvalidArgumentException,
                            "FESystem::setup: cut field partition differs from the mesh");
#if FE_HAS_MPI
                if (comm.isParallel()) {
                    int relation = MPI_UNEQUAL;
                    MPI_Comm_compare(comm.native(), handler.mpiComm(), &relation);
                    FE_THROW_IF(relation != MPI_IDENT && relation != MPI_CONGRUENT, InvalidArgumentException,
                                "FESystem::setup: cut field communicator differs from the mesh");
                }
#endif
            }
        } catch (...) {
            failure = std::current_exception();
        }
        requireCollectivePhasePreparation(failure, comm, "cut field layout");
    }

    auto distribute_field = [&](const FieldRecord& rec) {
        FE_CHECK_NOT_NULL(rec.space.get(), "FESystem::setup: field.space");

        if (setup_cut_field_maps_) {
            const auto& bindings = setup_cut_field_maps_->bindings();
            if (const auto it = bindings.find(rec.id); it != bindings.end()) {
                dofs::DofHandler dh;
                dh.setReadOnlyAlias(*it->second.handler);
                return dh;
            }
        }

        if (rec.scope == FieldScope::Global) {
            return makeGlobalFieldDofHandler(rec, meshAccess().numCells(), opts.dof_options);
        }

        dofs::DofHandler dh;

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
        if (mesh_) {
            if (rec.space->space_type() == spaces::SpaceType::Mortar) {
                const auto* mortar_space =
                    dynamic_cast<const spaces::MortarSpace*>(rec.space.get());
                FE_CHECK_NOT_NULL(mortar_space,
                                  "FESystem::setup: mortar field must use MortarSpace");
                FE_THROW_IF(rec.scope != FieldScope::InterfaceFace, InvalidArgumentException,
                            "FESystem::setup: mortar field '" + rec.name +
                                "' must be registered as an interface-scoped field");
                const auto* iface = interface_mesh_for_field(rec);
                FE_CHECK_NOT_NULL(iface, "FESystem::setup: mortar field interface mesh");
                dh.distributeDofs(*mesh_, *iface, *rec.space, opts.dof_options);
            } else if (rec.scope == FieldScope::InterfaceFace) {
                const auto* iface = interface_mesh_for_field(rec);
                FE_CHECK_NOT_NULL(iface, "FESystem::setup: interface field interface mesh");
                dh.distributeDofs(*mesh_, *iface, *rec.space, opts.dof_options);
            } else {
                dh.distributeDofs(*mesh_, *rec.space, opts.dof_options);
            }
            dh.finalize();
            return dh;
        }
#endif

        if (rec.participant_name.has_value() || rec.participant_domain_id.has_value()) {
            FE_THROW_IF(rec.scope == FieldScope::InterfaceFace, InvalidArgumentException,
                        "FESystem::setup: participant-scoped interface fields are not supported");
            const auto* participant = fieldMeshParticipant(rec.id);
            FE_CHECK_NOT_NULL(participant, "FESystem::setup: participant-scoped field participant");
            FE_THROW_IF(mesh_access_ == nullptr, InvalidArgumentException,
                        "FESystem::setup: participant-scoped fields require meshAccess()");

            auto participant_topology =
                participantTopologyFromAccess(*mesh_access_, *participant, opts.dof_options.my_rank);

            dofs::DofHandler local_handler;
            local_handler.distributeDofs(participant_topology, *rec.space, opts.dof_options);
            local_handler.finalize();

            return remapParticipantDofHandler(
                local_handler,
                *participant,
                *mesh_access_,
                opts.dof_options);
        }

        if (active_topology_override != nullptr) {
            FE_THROW_IF(rec.scope == FieldScope::InterfaceFace, InvalidArgumentException,
                        "FESystem::setup: interface-scoped field '" + rec.name +
                            "' requires Mesh and InterfaceMesh input; topology_override is volume-only");
            const auto& topology = *active_topology_override;
            FE_THROW_IF(topology.n_cells <= 0, InvalidArgumentException,
                        "FESystem::setup: topology_override has no cells");

            dh.distributeDofs(topology, *rec.space, opts.dof_options);
            dh.finalize();
            return dh;
        }

        FE_THROW(InvalidArgumentException,
                 "FESystem::setup: need Mesh (SVMP_FE_WITH_MESH) or topology_override for DOF distribution");
    };

    for (const auto& rec : field_registry_.records()) {
        if (rec.participant_name.has_value() || rec.participant_domain_id.has_value()) {
            (void)fieldMeshParticipant(rec.id);
        }
    }

    for (const auto& rec : field_registry_.records()) {
        const auto idx = static_cast<std::size_t>(rec.id);
        FE_THROW_IF(rec.id < 0 || idx >= field_dof_handlers_.size(), InvalidStateException,
                    "FESystem::setup: field registry contains invalid FieldId");
        field_dof_handlers_[idx] = distribute_field(rec);
    }
    if (std::any_of(field_registry_.records().begin(), field_registry_.records().end(),
                    [](const FieldRecord& rec) { return rec.scope == FieldScope::Global; })) {
        bindGlobalSpaceQuadrature(field_registry_, meshAccess(), opts.dof_options);
    }
    {
        // The lowering of the global multipliers: a formulation's request
        // overrides Auto; requests that conflict with the options throw.
        auto lowering = opts.multiplier_lowering;
        if (multiplier_lowering_request_.has_value()) {
            const auto requested = multiplier_lowering_request_->first;
            FE_THROW_IF(lowering != MultiplierLowering::Auto && lowering != requested,
                        InvalidArgumentException,
                        std::string("FESystem::setup: SetupOptions::multiplier_lowering is ") +
                            multiplierLoweringName(lowering) + ", but '" +
                            multiplier_lowering_request_->second + "' asks for " +
                            multiplierLoweringName(requested));
            lowering = requested;
        }
        if (hasGlobalFieldRecords(field_registry_)) {
            if (lowering == MultiplierLowering::Auto) {
                lowering = MultiplierLowering::InMatrix;
            }
            if (lowering == MultiplierLowering::Bordered) {
                // The bordered global DOFs take the indices after the field
                // DOFs, as the monolithic auxiliary unknowns do, and Newton
                // solves both through one bordered block.
                const bool monolithic_auxiliaries =
                    std::any_of(deployed_aux_entries_.begin(), deployed_aux_entries_.end(),
                                [](const DeployedAuxEntry& entry) {
                                    return entry.spec.solve_mode == AuxiliarySolveMode::Monolithic;
                                });
                FE_THROW_IF(monolithic_auxiliaries, NotImplementedException,
                            "FESystem::setup: the bordered lowering of global multipliers together with "
                            "monolithic auxiliary unknowns is not supported yet; use InMatrix with a backend "
                            "that has a variable block layout");
            }
        }
        multiplier_lowering_ = lowering;
    }
    // Under the bordered lowering the global fields stay out of the
    // monolithic numbering (and so out of the matrix, the sparsity, the
    // partition and the field map); their DOFs follow the field DOFs.
    const bool bordered_globals =
        multiplier_lowering_ == MultiplierLowering::Bordered && hasGlobalFieldRecords(field_registry_);
    const auto in_unknown_vector = [bordered_globals](const FieldRecord& rec) {
        return rec.source_kind == FieldSourceKind::Unknown &&
               !(bordered_globals && rec.scope == FieldScope::Global);
    };

    // Assign monolithic offsets in field registration order.
    GlobalIndex total_dofs = 0;
    for (const auto& rec : field_registry_.records()) {
        const auto idx = static_cast<std::size_t>(rec.id);
        if (bordered_globals && rec.scope == FieldScope::Global) {
            continue;
        }
        field_dof_offsets_[idx] = total_dofs;
        if (rec.source_kind == FieldSourceKind::Unknown) {
            total_dofs += field_dof_handlers_[idx].getNumDofs();
        }
    }
    {
        // The bordered global DOFs follow the field DOFs, in registration
        // order; their values survive a setup that keeps their count.
        GlobalIndex bordered_dofs = 0;
        if (bordered_globals) {
            for (const auto& rec : field_registry_.records()) {
                if (!isGlobalUnknown(rec)) {
                    continue;
                }
                const auto idx = static_cast<std::size_t>(rec.id);
                field_dof_offsets_[idx] = total_dofs + bordered_dofs;
                bordered_dofs += field_dof_handlers_[idx].getNumDofs();
            }
        }
        if (bordered_global_values_.size() != static_cast<std::size_t>(bordered_dofs)) {
            bordered_global_values_.assign(static_cast<std::size_t>(bordered_dofs), Real(0.0));
            bordered_global_committed_values_ = bordered_global_values_;
            for (auto& slot : bordered_global_older_values_) {
                slot = bordered_global_values_;
            }
            bordered_global_committed_rates_ = bordered_global_values_;
            bordered_global_pending_rates_.reset();
        }
    }

    if (setup_storage_plan_.can_alias_single_field_dof_map) {
        FE_THROW_IF(unknown_field_records.size() != 1u, InvalidStateException,
                    "FESystem::setup: single-field alias expected exactly one unknown field");
        const auto& rec = *unknown_field_records.front();
        const auto idx = static_cast<std::size_t>(rec.id);
        FE_THROW_IF(idx >= field_dof_handlers_.size(), InvalidStateException,
                    "FESystem::setup: single-field alias references invalid FieldId");
        field_dof_offsets_[idx] = 0;
        dof_handler_ = dofs::DofHandler{};
        dof_handler_.setReadOnlyAlias(field_dof_handlers_[idx]);
        setup_storage_plan_.uses_single_field_alias = true;
        bumpDofLayoutRevision();
    } else {
        // Build a monolithic DofMap + EntityDofMap so Systems can expose a single global DofHandler.
        const auto n_cells = meshAccess().numCells();
        LocalIndex approx_dofs_per_cell = 0;
        for (const auto& rec : field_registry_.records()) {
            if (!in_unknown_vector(rec)) {
                continue;
            }
            const auto idx = static_cast<std::size_t>(rec.id);
            approx_dofs_per_cell = static_cast<LocalIndex>(
                approx_dofs_per_cell + field_dof_handlers_[idx].getDofMap().getMaxDofsPerCell());
        }

        dofs::DofMap monolithic_map(n_cells, total_dofs, approx_dofs_per_cell);
        monolithic_map.setNumDofs(total_dofs);
        monolithic_map.setNumLocalDofs(0);

        auto append_field_cell_dofs = [&](const FieldRecord& rec,
                                          GlobalIndex cell,
                                          std::vector<GlobalIndex>& out) {
            const auto idx = static_cast<std::size_t>(rec.id);
            const auto offset = field_dof_offsets_[idx];

            if (rec.scope != FieldScope::InterfaceFace) {
                auto local = field_dof_handlers_[idx].getDofMap().getCellDofs(cell);
                out.reserve(out.size() + local.size());
                for (auto d : local) {
                    out.push_back(d + offset);
                }
                return;
            }

    #if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
            const auto* iface = interface_mesh_for_field(rec);
            FE_CHECK_NOT_NULL(iface, "FESystem::setup: interface field interface mesh");
            for (std::size_t lf = 0; lf < iface->n_faces(); ++lf) {
                const auto local_face = static_cast<svmp::index_t>(lf);
                const auto minus_cell = static_cast<GlobalIndex>(iface->volume_cell_minus(local_face));
                const auto plus_cell = static_cast<GlobalIndex>(iface->volume_cell_plus(local_face));
                if (minus_cell != cell && plus_cell != cell) {
                    continue;
                }
                auto mortar_local =
                    field_dof_handlers_[idx].getDofMap().getCellDofs(static_cast<GlobalIndex>(lf));
                out.reserve(out.size() + mortar_local.size());
                for (auto d : mortar_local) {
                    out.push_back(d + offset);
                }
            }
            return;
    #else
            FE_THROW(InvalidStateException,
                     "FESystem::setup: interface-scoped fields require Mesh support");
    #endif
        };

        std::vector<GlobalIndex> cell_dofs;
        for (GlobalIndex cell = 0; cell < n_cells; ++cell) {
            cell_dofs.clear();
            for (const auto& rec : field_registry_.records()) {
                if (!in_unknown_vector(rec)) {
                    continue;
                }
                append_field_cell_dofs(rec, cell, cell_dofs);
            }
            if (!cell_dofs.empty()) {
                std::vector<GlobalIndex> unique_dofs;
                unique_dofs.reserve(cell_dofs.size());
                std::unordered_set<GlobalIndex> seen;
                seen.reserve(cell_dofs.size());
                for (auto dof : cell_dofs) {
                    if (seen.insert(dof).second) {
                        unique_dofs.push_back(dof);
                    }
                }
                monolithic_map.setCellDofs(cell, unique_dofs);
            } else {
                monolithic_map.setCellDofs(cell, cell_dofs);
            }
        }

        // Merge entity-DOF maps if available (Mesh-driven workflows).
        std::unique_ptr<dofs::EntityDofMap> merged_entity_map;
        {
            bool all_have_maps = true;
            GlobalIndex max_vertices = 0;
            GlobalIndex max_edges = 0;
            GlobalIndex max_faces = 0;
            GlobalIndex max_cells = 0;
            for (const auto& rec : field_registry_.records()) {
                if (!in_unknown_vector(rec)) {
                    continue;
                }
                if ((rec.scope == FieldScope::InterfaceFace &&
                     rec.space->space_type() != spaces::SpaceType::Mortar) ||
                    rec.scope == FieldScope::Global) {
                    continue;
                }
                const auto idx = static_cast<std::size_t>(rec.id);
                auto* map = field_dof_handlers_[idx].getEntityDofMap();
                if (map == nullptr) {
                    all_have_maps = false;
                    break;
                }
                max_vertices = std::max(max_vertices, map->numVertices());
                max_edges = std::max(max_edges, map->numEdges());
                max_faces = std::max(max_faces, map->numFaces());
                max_cells = std::max(max_cells, map->numCells());
            }

            if (all_have_maps) {
                merged_entity_map = std::make_unique<dofs::EntityDofMap>();
                merged_entity_map->reserve(max_vertices, max_edges, max_faces, max_cells);

                std::vector<GlobalIndex> entity_dofs;

                for (GlobalIndex v = 0; v < max_vertices; ++v) {
                    entity_dofs.clear();
                    for (const auto& rec : field_registry_.records()) {
                        if (!in_unknown_vector(rec)) {
                            continue;
                        }
                        if ((rec.scope == FieldScope::InterfaceFace &&
                             rec.space->space_type() != spaces::SpaceType::Mortar) ||
                            rec.scope == FieldScope::Global) {
                            continue;
                        }
                        const auto idx = static_cast<std::size_t>(rec.id);
                        const auto offset = field_dof_offsets_[idx];
                        const auto* emap = field_dof_handlers_[idx].getEntityDofMap();
                        FE_CHECK_NOT_NULL(emap, "FESystem::setup: EntityDofMap");
                        if (v >= emap->numVertices()) {
                            continue;
                        }
                        auto vdofs = emap->getVertexDofs(v);
                        entity_dofs.reserve(entity_dofs.size() + vdofs.size());
                        for (auto d : vdofs) {
                            entity_dofs.push_back(d + offset);
                        }
                    }
                    merged_entity_map->setVertexDofs(v, entity_dofs);
                }

                for (GlobalIndex e = 0; e < max_edges; ++e) {
                    entity_dofs.clear();
                    for (const auto& rec : field_registry_.records()) {
                        if (!in_unknown_vector(rec)) {
                            continue;
                        }
                        if ((rec.scope == FieldScope::InterfaceFace &&
                             rec.space->space_type() != spaces::SpaceType::Mortar) ||
                            rec.scope == FieldScope::Global) {
                            continue;
                        }
                        const auto idx = static_cast<std::size_t>(rec.id);
                        const auto offset = field_dof_offsets_[idx];
                        const auto* emap = field_dof_handlers_[idx].getEntityDofMap();
                        FE_CHECK_NOT_NULL(emap, "FESystem::setup: EntityDofMap");
                        if (e >= emap->numEdges()) {
                            continue;
                        }
                        auto edofs = emap->getEdgeDofs(e);
                        entity_dofs.reserve(entity_dofs.size() + edofs.size());
                        for (auto d : edofs) {
                            entity_dofs.push_back(d + offset);
                        }
                    }
                    merged_entity_map->setEdgeDofs(e, entity_dofs);
                }

                for (GlobalIndex f = 0; f < max_faces; ++f) {
                    entity_dofs.clear();
                    for (const auto& rec : field_registry_.records()) {
                        if (!in_unknown_vector(rec)) {
                            continue;
                        }
                        if ((rec.scope == FieldScope::InterfaceFace &&
                             rec.space->space_type() != spaces::SpaceType::Mortar) ||
                            rec.scope == FieldScope::Global) {
                            continue;
                        }
                        const auto idx = static_cast<std::size_t>(rec.id);
                        const auto offset = field_dof_offsets_[idx];
                        const auto* emap = field_dof_handlers_[idx].getEntityDofMap();
                        FE_CHECK_NOT_NULL(emap, "FESystem::setup: EntityDofMap");
                        if (f >= emap->numFaces()) {
                            continue;
                        }
                        auto fdofs = emap->getFaceDofs(f);
                        entity_dofs.reserve(entity_dofs.size() + fdofs.size());
                        for (auto d : fdofs) {
                            entity_dofs.push_back(d + offset);
                        }
                    }
                    merged_entity_map->setFaceDofs(f, entity_dofs);
                }

                for (GlobalIndex c = 0; c < max_cells; ++c) {
                    entity_dofs.clear();
                    for (const auto& rec : field_registry_.records()) {
                        if (!in_unknown_vector(rec)) {
                            continue;
                        }
                        if ((rec.scope == FieldScope::InterfaceFace &&
                             rec.space->space_type() != spaces::SpaceType::Mortar) ||
                            rec.scope == FieldScope::Global) {
                            continue;
                        }
                        const auto idx = static_cast<std::size_t>(rec.id);
                        const auto offset = field_dof_offsets_[idx];
                        const auto* emap = field_dof_handlers_[idx].getEntityDofMap();
                        FE_CHECK_NOT_NULL(emap, "FESystem::setup: EntityDofMap");
                        if (c >= emap->numCells()) {
                            continue;
                        }
                        auto cdofs = emap->getCellInteriorDofs(c);
                        entity_dofs.reserve(entity_dofs.size() + cdofs.size());
                        for (auto d : cdofs) {
                            entity_dofs.push_back(d + offset);
                        }
                    }
                    merged_entity_map->setCellInteriorDofs(c, entity_dofs);
                }

                merged_entity_map->buildReverseMapping();
                merged_entity_map->finalize();
            }
        }

        dofs::DofPartition part;
        {
            std::vector<dofs::IndexInterval> owned_intervals;
            std::vector<GlobalIndex> owned_explicit;
            std::vector<GlobalIndex> ghost_explicit;

            for (const auto& rec : field_registry_.records()) {
                if (!in_unknown_vector(rec)) {
                    continue;
                }
                const auto idx = static_cast<std::size_t>(rec.id);
                const auto offset = field_dof_offsets_[idx];
                const auto& fpart = field_dof_handlers_[idx].getPartition();

                if (auto range = fpart.locallyOwned().contiguousRange()) {
                    owned_intervals.push_back(dofs::IndexInterval{range->begin + offset, range->end + offset});
                } else {
                    auto vec = fpart.locallyOwned().toVector();
                    owned_explicit.reserve(owned_explicit.size() + vec.size());
                    for (auto d : vec) {
                        owned_explicit.push_back(d + offset);
                    }
                }

                auto ghosts = fpart.ghost().toVector();
                ghost_explicit.reserve(ghost_explicit.size() + ghosts.size());
                for (auto d : ghosts) {
                    ghost_explicit.push_back(d + offset);
                }
            }

            dofs::IndexSet owned;
            if (!owned_intervals.empty()) {
                owned = dofs::IndexSet(std::move(owned_intervals));
            }
            if (!owned_explicit.empty()) {
                owned = owned.unionWith(dofs::IndexSet(std::move(owned_explicit)));
            }

            dofs::IndexSet ghost;
            if (!ghost_explicit.empty()) {
                ghost = dofs::IndexSet(std::move(ghost_explicit));
            }

            part = dofs::DofPartition(std::move(owned), std::move(ghost));
            part.setGlobalSize(total_dofs);
        }

        monolithic_map.setNumLocalDofs(part.localOwnedSize());

        // Systems assembly relies on DOF ownership queries for both OwnedRowsOnly and ReverseScatter
        // ghost policies. The monolithic DofMap is built by offsetting per-field DOF indices, so we
        // re-expose ownership by forwarding to each field's DofMap ownership function.
        monolithic_map.setMyRank(opts.dof_options.my_rank);
        {
            std::vector<GlobalIndex> offsets;
            std::vector<GlobalIndex> sizes;
            std::vector<const dofs::DofMap*> maps;
            offsets.reserve(field_registry_.size());
            sizes.reserve(field_registry_.size());
            maps.reserve(field_registry_.size());

            for (const auto& rec : field_registry_.records()) {
                if (!in_unknown_vector(rec)) {
                    continue;
                }
                const auto idx = static_cast<std::size_t>(rec.id);
                offsets.push_back(field_dof_offsets_[idx]);
                sizes.push_back(field_dof_handlers_[idx].getNumDofs());
                maps.push_back(&field_dof_handlers_[idx].getDofMap());
            }

            monolithic_map.setDofOwnership(
                [offsets = std::move(offsets),
                 sizes = std::move(sizes),
                 maps = std::move(maps)](GlobalIndex global_dof) -> int {
                    if (global_dof < 0 || offsets.empty()) {
                        return 0;
                    }

                    const auto it = std::upper_bound(offsets.begin(), offsets.end(), global_dof);
                    const std::size_t block =
                        (it == offsets.begin()) ? 0u : static_cast<std::size_t>(std::distance(offsets.begin(), it) - 1);
                    if (block >= offsets.size() || block >= sizes.size() || block >= maps.size()) {
                        return 0;
                    }

                    const GlobalIndex local = global_dof - offsets[block];
                    if (local < 0 || local >= sizes[block]) {
                        return 0;
                    }

                    const auto* map = maps[block];
                    if (!map) {
                        return 0;
                    }
                    return map->getDofOwner(local);
                });
        }

        dof_handler_ = dofs::DofHandler{};
        dof_handler_.setDofMap(std::move(monolithic_map));
        dof_handler_.setPartition(std::move(part));
        dof_handler_.setRankInfo(opts.dof_options.my_rank, opts.dof_options.world_size);
#if FE_HAS_MPI
        dof_handler_.setMpiComm(opts.dof_options.mpi_comm);
#endif
        if (merged_entity_map) {
            dof_handler_.setEntityDofMap(std::move(merged_entity_map));
        }
        // Preserve per-cell orientation metadata (H(curl)/H(div)) by copying it from any field handler
        // that computed it during DOF distribution.
        for (const auto& rec : field_registry_.records()) {
            if (!in_unknown_vector(rec)) {
                continue;
            }
            const auto idx = static_cast<std::size_t>(rec.id);
            if (idx < field_dof_handlers_.size() && field_dof_handlers_[idx].hasCellOrientations()) {
                dof_handler_.copyCellOrientationsFrom(field_dof_handlers_[idx]);
                break;
            }
        }
        dof_handler_.finalize();
        bumpDofLayoutRevision();
    }

    runCoordinatedConstraintPhase(
        *this,
        "setup_cut_integration_context_preflight",
        [&] {
            validateExteriorBoundaryMeasurePoliciesAgainstCutContext(
                exterior_boundary_measure_policies_,
                cut_integration_context_.get(),
                /*require_generated_active_context=*/false);
            for (const auto& [field, service] :
                 boundary_reduction_services_) {
                static_cast<void>(field);
                if (service) {
                    service
                        ->validateExteriorBoundaryMeasuresAgainstCutContext(
                            cut_integration_context_.get(),
                            /*require_generated_active_context=*/false);
                }
            }
            if (cut_integration_context_) {
                cut_integration_context_
                    ->assertAllLevelSetGeometrySnapshotsCurrent(
                        meshAccess());
            }
        });
    requireConsistentCutIntegrationContextCandidate(
        cut_integration_context_.get(),
        /*use_dof_handler_communicator=*/true);

    // ---------------------------------------------------------------------
    // Field/block metadata (monolithic across fields)
    // ---------------------------------------------------------------------
    field_map_ = dofs::FieldDofMap{};
    const auto unknown_vector_field_count = static_cast<std::size_t>(
        std::count_if(unknown_field_records.begin(), unknown_field_records.end(),
                      [&](const FieldRecord* rec) { return in_unknown_vector(*rec); }));
    field_map_.setLayout(fieldLayoutForSystem(unknown_vector_field_count, opts.dof_options));

    for (const auto& rec : field_registry_.records()) {
        if (!in_unknown_vector(rec)) {
            continue;
        }
        const auto idx = static_cast<std::size_t>(rec.id);
        const auto n_components = rec.space->value_dimension();
        const auto n_dofs_field = field_dof_handlers_[idx].getNumDofs();

        if (n_components <= 1) {
            field_map_.addScalarField(rec.name, n_dofs_field);
        } else {
            const bool is_vector_basis =
                (rec.space->continuity() == Continuity::H_curl || rec.space->continuity() == Continuity::H_div);
            if (is_vector_basis) {
                field_map_.addVectorBasisField(rec.name,
                                               static_cast<LocalIndex>(n_components),
                                               n_dofs_field);
            } else {
                FE_THROW_IF(n_dofs_field % n_components != 0, InvalidStateException,
                            "FESystem::setup: vector-valued field has non-divisible DOF count");
                field_map_.addVectorField(rec.name, static_cast<LocalIndex>(n_components),
                                          n_dofs_field / n_components);
            }
        }
        if (setup_cut_field_maps_) {
            const auto& bindings = setup_cut_field_maps_->bindings();
            const auto it = bindings.find(rec.id);
            if (it != bindings.end() && it->second.component_layout)
                field_map_.setComponentLayout(field_map_.numFields() - 1, *it->second.component_layout);
        }
    }
    field_map_.finalize();
    block_map_.reset();
    if (unknown_vector_field_count > 1u) {
        auto blocks = std::make_unique<dofs::BlockDofMap>();
        for (const auto& rec : field_registry_.records()) {
            if (!in_unknown_vector(rec)) {
                continue;
            }
            const auto idx = static_cast<std::size_t>(rec.id);
            blocks->addBlock(rec.name, field_dof_handlers_[idx].getNumDofs());
        }
        blocks->finalize();
        block_map_ = std::move(blocks);
    }
    bumpBlockLayoutRevision();

    // ---------------------------------------------------------------------
    // Constraints
    // ---------------------------------------------------------------------
    requireConsistentConstraintCallbackShape(
        *this,
        system_constraint_defs_.size(),
        constraint_defs_.size(),
        has_last_constraint_update_time_,
        constraintCallbackSequenceSignature(
            system_constraint_defs_,
            0x53595354434f4e53ull),
        constraintCallbackSequenceSignature(
            constraint_defs_,
            0x504c41494e434f4eull),
        "setup_constraint_callback_preflight");
    affine_constraints_.clear();
    for (auto& c : system_constraint_defs_) {
        runCoordinatedConstraintPhase(
            *this,
            "setup_system_constraint_apply",
            [&] {
                FE_CHECK_NOT_NULL(
                    c.get(), "FESystem::setup: system constraint");
                c->apply(*this, affine_constraints_);
            });
    }
    for (const auto& c : constraint_defs_) {
        runCoordinatedConstraintPhase(
            *this,
            "setup_constraint_apply",
            [&] {
                FE_CHECK_NOT_NULL(
                    c.get(), "FESystem::setup: constraint");
                c->apply(affine_constraints_);
            });
    }
    if (has_last_constraint_update_time_) {
        (void)updateTimeDependentConstraintValues(last_constraint_update_time_, [&](double time) {
            for (auto& c : system_constraint_defs_) {
                runCoordinatedConstraintPhase(
                    *this,
                    "setup_system_constraint_time_update",
                    [&] {
                        FE_CHECK_NOT_NULL(
                            c.get(),
                            "FESystem::setup: system constraint time update");
                        if (c->isTimeDependent()) {
                            (void)c->updateValues(
                                *this,
                                affine_constraints_,
                                time,
                                last_constraint_update_dt_);
                        }
                    });
            }
            for (const auto& c : constraint_defs_) {
                runCoordinatedConstraintPhase(
                    *this,
                    "setup_constraint_time_update",
                    [&] {
                        FE_CHECK_NOT_NULL(
                            c.get(),
                            "FESystem::setup: constraint time update");
                        if (c->isTimeDependent()) {
                            (void)c->updateValues(
                                affine_constraints_,
                                time);
                        }
                    });
            }
            return true;
        });
    }

#if FE_HAS_MPI
    {
        const auto comm = activeCollectiveCommunicator(dof_handler_);
        if (comm.isParallel() &&
            !globalConstraintDefinitionsConsistentAcrossRanks(constraint_defs_,
                                                              comm.native())) {
            FE_THROW(FEException,
                     "FESystem::setup: explicit GlobalConstraint definitions differ across "
                     "MPI ranks. Global algebraic constraints must be defined identically on "
                     "every rank.");
        }
    }
#endif

    // -----------------------------------------------------------------
    // Gauge / nullspace auto-detection and enforcement
    // -----------------------------------------------------------------
    // Collect contributions from non-Forms kernels via analysisContributions().
    {
        const auto op_tags_gauge = operator_registry_.list();
        for (const auto& tag : op_tags_gauge) {
            const auto& def = operator_registry_.get(tag);

            // Helper: collect contributions from a kernel.
            auto collectContributions = [this](const auto& kernel) {
                auto contribs = kernel->analysisContributions();
                for (auto& c : contribs) {
                    addContribution(std::move(c));
                }
            };

            // Every term kind, cut volumes included, and the global kernels.
            forEachTermKernel(
                def,
                [&](OperatorTermKind, const assembly::AssemblyKernel* kernel, FieldId) {
                    if (kernel) collectContributions(kernel);
                },
                [&](const GlobalKernel* kernel) {
                    if (kernel) collectContributions(kernel);
                });
        }
    }

    // The multipliers that live on a boundary or interface: the trace
    // multipliers (volume fields a SupportRestrictionConstraint restricts,
    // D54 T1) and the interface-owned fields (D54 T2).
    auto trace_multipliers = traceMultiplierFields();
    for (const auto& rec : field_registry_.records()) {
        if (rec.scope == FieldScope::InterfaceFace &&
            std::find(trace_multipliers.begin(), trace_multipliers.end(), rec.id) == trace_multipliers.end()) {
            trace_multipliers.push_back(rec.id);
        }
    }
    const auto add_gauge_candidate =
        [this, &trace_multipliers](FieldId field,
               int component,
               analysis::NullspaceFamily family,
               analysis::AnalysisConfidence confidence,
               gauge::CandidateSource source,
               const std::string& reason) {
            if (field == INVALID_FIELD_ID) {
                return;
            }
            // A global field is a multiplier: an unknown of its own constraint,
            // never a gauge candidate.
            if (field_registry_.has(field) &&
                field_registry_.get(field).scope == FieldScope::Global) {
                return;
            }
            // A trace multiplier lives on its boundary or interface: its
            // constant is not admissible, so it is never a gauge candidate.
            if (std::find(trace_multipliers.begin(), trace_multipliers.end(), field) != trace_multipliers.end()) {
                return;
            }

            gauge::GaugeCandidate c;
            c.field = field;
            c.component = component;
            c.source = source;
            c.reason = reason;

            switch (confidence) {
                case analysis::AnalysisConfidence::High:   c.confidence = gauge::Confidence::High; break;
                case analysis::AnalysisConfidence::Medium: c.confidence = gauge::Confidence::Medium; break;
                case analysis::AnalysisConfidence::Low:    c.confidence = gauge::Confidence::Low; break;
            }
            switch (family) {
                case analysis::NullspaceFamily::ScalarConstant:
                    c.family = gauge::NullspaceModeFamily::ScalarConstant; break;
                case analysis::NullspaceFamily::ComponentwiseConstant:
                    c.family = gauge::NullspaceModeFamily::ComponentwiseConstant; break;
                case analysis::NullspaceFamily::KernelOfSymGrad:
                    c.family = gauge::NullspaceModeFamily::KernelOfSymGrad; break;
                case analysis::NullspaceFamily::UserDefined:
                    c.family = gauge::NullspaceModeFamily::ScalarConstant; break;
            }
            gaugeRegistry().addCandidate(std::move(c));
        };

    // Convert NullspaceHints from contributions into GaugeRegistry candidates.
    // This is the primary path for gauge candidate population via
    // FormContributionLowerer NullspaceHint emission.
    for (const auto& contrib : contributions_) {
        for (const auto& hint : contrib.nullspace_hints) {
            add_gauge_candidate(hint.field,
                                hint.component,
                                hint.family,
                                hint.confidence,
                                gauge::CandidateSource::ExplicitDeclaration,
                                hint.reason);
        }
    }

    // MixedOperatorAnalyzer and other analysis passes can also emit field-level
    // nullspace claims directly into the analysis report. These must feed the
    // GaugeRegistry too; otherwise mixed saddle-point pressure gauges are
    // inferred structurally but never enforced during setup.
    for (const auto& claim : analysisReport().claims) {
        if (claim.kind != analysis::PropertyKind::Nullspace ||
            !claim.nullspace_family.has_value()) {
            continue;
        }
        add_gauge_candidate(claim.field,
                            claim.component,
                            *claim.nullspace_family,
                            claim.confidence,
                            gauge::CandidateSource::FormsInference,
                            !claim.description.empty() ? claim.description : claim.claim_origin);
    }

#if FE_HAS_MPI
    {
        const auto comm = activeCollectiveCommunicator(dof_handler_);
        if (comm.isParallel() &&
            !gaugeCandidateDeclarationsConsistentAcrossRanks(
                gauge_registry_.get(), comm.native())) {
            FE_THROW(FEException,
                     "FESystem::setup: GaugeRegistry candidate declarations differ "
                     "across MPI ranks. Nullspace declarations must be globally "
                     "consistent before communicator-wide anchoring is resolved.");
        }
    }
#endif

    // If the GaugeRegistry has candidates (populated by FormContributionLowerer
    // or by kernel contributions), resolve them
    // against anchoring evidence from the constraints already applied above.
    //
    // StrongDirichlet BCs that constrained any DOF of a field are treated
    // as anchoring evidence for the constant-mode nullspace of that field.
    if (gauge_registry_ && !gauge_registry_->candidates().empty()) {
        // A monolithic numbering policy alone does not identify a physical
        // component after distributed or spatial renumbering. The cell map
        // orders a product space by component regardless of its global IDs.
        std::map<FieldId, std::vector<std::vector<GlobalIndex>>> rigid_dofs;
#if FE_HAS_MPI
        const auto gauge_comm = activeCollectiveCommunicator(dof_handler_);
        auto reduce_gauge_data = [&](auto& data, MPI_Datatype type, MPI_Op operation) {
            for (std::size_t first = 0; gauge_comm.isParallel() && first < data.size();) {
                const int count = static_cast<int>(std::min<std::size_t>(data.size() - first,
                                                                        std::numeric_limits<int>::max()));
                MPI_Allreduce(MPI_IN_PLACE, data.data() + first, count, type, operation, gauge_comm.native());
                first += count;
            }
        };
#endif
        for (const auto& candidate : gauge_registry_->candidates()) {
            const auto f = candidate.field;
            if (candidate.family != gauge::NullspaceModeFamily::KernelOfSymGrad ||
                !field_registry_.has(f) || !in_unknown_vector(field_registry_.get(f))) continue;
            const auto dim = field_registry_.get(f).space->value_dimension();
            if (dim == 2 || dim == 3) rigid_dofs[f].resize(static_cast<std::size_t>(dim));
        }
        // The collective order also holds for differently ordered declarations.
        for (auto& [f, by_component] : rigid_dofs) {
            const auto dim = by_component.size();
            const auto& handler = field_dof_handlers_[f];
            std::vector<int> components(static_cast<std::size_t>(handler.getNumDofs()), -1);
            for (GlobalIndex cell = 0; cell < handler.getDofMap().getNumCells(); ++cell) {
                const auto dofs = handler.getCellDofs(cell);
                const auto n = dofs.size() / static_cast<std::size_t>(dim);
                if (n == 0 || n * dim != dofs.size()) continue;
                for (std::size_t i = 0; i < dofs.size(); ++i) components[dofs[i]] = static_cast<int>(i/n);
            }
#if FE_HAS_MPI
            reduce_gauge_data(components, MPI_INT, MPI_MAX);
#endif
            for (std::size_t i = 0; i < components.size(); ++i) {
                if (components[i] >= 0) by_component[components[i]].push_back(field_dof_offsets_[f] + static_cast<GlobalIndex>(i));
            }
        }
        auto get_field_dofs = [this, &rigid_dofs, in_unknown_vector](FieldId fid, int component)
            -> std::vector<GlobalIndex> {
            if (const auto f = rigid_dofs.find(fid); f != rigid_dofs.end()) {
                if (component >= 0) return f->second.at(static_cast<std::size_t>(component));
                std::vector<GlobalIndex> all;
                for (const auto& dofs : f->second) all.insert(all.end(), dofs.begin(), dofs.end());
                return all;
            }
            const auto idx = static_cast<std::size_t>(fid);
            if (idx >= field_dof_handlers_.size()) return {};

            // When component >= 0, return only DOFs for that component
            const auto& field = field_registry_.get(fid);
            if (component >= 0 && in_unknown_vector(field)) {
                const auto block = field_map_.getFieldIndex(field.name);
                const auto n_comp = field_map_.numComponents(block);
                if (n_comp > 1 && static_cast<LocalIndex>(component) < n_comp) {
                    return field_map_.getComponentDofs(block, static_cast<LocalIndex>(component)).toVector();
                }
            }

            const auto offset = field_dof_offsets_[idx];
            const auto n_dofs = field_dof_handlers_[idx].getNumDofs();

            std::vector<GlobalIndex> dofs;
            dofs.reserve(static_cast<std::size_t>(n_dofs));
            for (GlobalIndex d = offset; d < offset + n_dofs; ++d) {
                dofs.push_back(d);
            }
            return dofs;
        };

        // Build RegionProvider: DOF → connected-component ID.
        // Must be built BEFORE the Dirichlet scan so that Dirichlet evidence
        // can be tagged with the correct region.
        //
        // Limitation: this assumes vertex-based DOF spaces (H1/P1) when mapping
        // a DOF back to a region.  Connectivity itself is mesh-based so mixed or
        // vector-valued field ordering does not distort region detection.
        gauge::GaugeRegistry::RegionProvider region_provider;
        std::vector<int> flux_cell_regions;
        std::shared_ptr<std::map<int, std::vector<int>>> marker_regions;
        bool allow_local_region_scoping = true;
#if FE_HAS_MPI
        if (gauge_comm.isParallel()) {
            allow_local_region_scoping = false;
            if (gauge_comm.rank() == 0) {
                std::fprintf(stderr,
                    "[GaugeRegistry] MPI run: using global gauge scoping; "
                    "per-region gauge scoping requires globally consistent "
                    "connected-component labels.\n");
            }
        }
#endif
        {
            if (mesh_access_ && allow_local_region_scoping) {
                const auto& mesh_ref = meshAccess();
                auto topo = analysis::TopologyAnalysisContext::build(mesh_ref);
                if (topo.numRegions() > 1) {
                    auto vertex_region = std::make_shared<std::vector<int>>();
                    std::vector<GlobalIndex> nodes;
                    mesh_ref.forEachCell([&](GlobalIndex cell_id) {
                        const int region = topo.regionForCell(cell_id);
                        if (region < 0) {
                            return;
                        }
                        nodes.clear();
                        mesh_ref.getCellNodes(cell_id, nodes);
                        for (const auto n : nodes) {
                            if (n < 0) {
                                continue;
                            }
                            const auto idx = static_cast<std::size_t>(n);
                            if (idx >= vertex_region->size()) {
                                vertex_region->resize(idx + 1, -1);
                            }
                            auto& slot = (*vertex_region)[idx];
                            if (slot < 0) {
                                slot = region;
                            }
                        }
                    });

                    const auto* emap = dof_handler_.getEntityDofMap();
                    struct EntityRange {
                        GlobalIndex first, end;
                        const dofs::EntityDofMap* entities;
                    };
                    std::vector<EntityRange> entity_ranges;
                    if (!emap) {
                        // A restricted field suppresses the combined entity map.
                        // Ordinary fields still have their native local maps.
                        for (const auto& rec : field_registry_.records()) {
                            if (!in_unknown_vector(rec)) continue;
                            const auto& handler = field_dof_handlers_[rec.id];
                            if (const auto* entities = handler.getEntityDofMap()) {
                                const auto offset = field_dof_offsets_[rec.id];
                                entity_ranges.push_back({offset, offset + handler.getNumDofs(), entities});
                            }
                        }
                    }
                    if ((emap || !entity_ranges.empty()) && !vertex_region->empty()) {
                        region_provider = [vertex_region, emap, entity_ranges = std::move(entity_ranges)](
                            GlobalIndex dof) -> int {
                            auto row = dof;
                            const auto* entities = emap;
                            if (!entities) {
                                const auto range = std::upper_bound(entity_ranges.begin(), entity_ranges.end(), dof,
                                    [](GlobalIndex d, const EntityRange& r) { return d < r.first; });
                                if (range == entity_ranges.begin() || dof >= std::prev(range)->end) return 0;
                                entities = std::prev(range)->entities;
                                row -= std::prev(range)->first;
                            }
                            const auto ent = entities->getDofEntity(row);
                            if (ent && ent->kind == dofs::EntityKind::Vertex) {
                                const auto vid = static_cast<std::size_t>(ent->id);
                                if (vid < vertex_region->size()) {
                                    const int region = (*vertex_region)[vid];
                                    if (region >= 0) return region;
                                }
                            }
                            return 0;
                        };
                        marker_regions = std::make_shared<std::map<int, std::vector<int>>>(
                            topo.boundary_mapping.marker_to_regions);
                        flux_cell_regions.resize(mesh_ref.numCells());
                        for (const auto& region : topo.components)
                            for (auto cell : region.cell_indices) flux_cell_regions[cell] = region.region_id;
                        std::fprintf(stderr,
                            "[GaugeRegistry] Mesh has %lld connected components — "
                            "enabling per-region gauge scoping\n",
                            static_cast<long long>(topo.numRegions()));
                    }
                }
            }
        }

        // -----------------------------------------------------------------
        // Retag pre-region BC evidence: convert global (region=-1) anchoring
        // evidence from the BC manager into per-region evidence using the
        // boundary_marker → region mapping.  This prevents a Robin/custom BC
        // on one disconnected region from anchoring all regions.
        //
        // Evidence without a boundary_marker (e.g., explicit physics-module
        // anchors like the NS natural-pressure anchor) stays global.  The
        // resolver blocks unresolved global Anchored evidence from matching
        // per-region candidates, so those anchors require the physics module
        // to be updated to emit per-marker evidence for full region support.
        // -----------------------------------------------------------------
        if (region_provider && marker_regions) {
            gauge_registry_->retagEvidenceRegions(
                [marker_regions](int marker) -> std::vector<int> {
                    auto it = marker_regions->find(marker);
                    if (it == marker_regions->end()) {
                        return {};
                    }
                    return it->second;
                });
        }

        // -----------------------------------------------------------------
        // Dirichlet scan: detect which fields/components/regions have
        // Dirichlet-constrained DOFs and record per-region anchoring evidence.
        //
        // When region_provider is active, each constrained DOF is tagged with
        // its region so that a Dirichlet on region 0 does NOT anchor region 1.
        // -----------------------------------------------------------------
        {
            std::vector<FieldId> seen_fields;
            for (const auto& candidate : gauge_registry_->candidates()) {
                bool already = false;
                for (auto f : seen_fields) {
                    if (f == candidate.field) { already = true; break; }
                }
                if (!already) seen_fields.push_back(candidate.field);
            }
            std::sort(seen_fields.begin(), seen_fields.end());

            for (const auto fid : seen_fields) {
                const auto idx = static_cast<std::size_t>(fid);
                if (idx >= field_dof_handlers_.size()) continue;

                // Helper: given a set of DOFs, add per-region Dirichlet evidence
                // when region_provider is active, otherwise add global evidence.
                auto addDirichletEvidence = [&](FieldId field, int comp,
                                                const std::vector<GlobalIndex>& dofs) {
                    if (region_provider) {
                        // Group constrained DOFs by region
                        std::unordered_map<int, bool> region_has_dirichlet;
                        for (const auto d : dofs) {
                            if (affine_constraints_.isConstrained(d)) {
                                region_has_dirichlet[region_provider(d)] = true;
                            }
                        }
                        for (const auto& [region, _] : region_has_dirichlet) {
                            gauge_registry_->addAnchoring(gauge::AnchoringEvidence{
                                field, comp, region,
                                std::nullopt,
                                gauge::AnchoringVerdict::Anchored,
                                "StrongDirichlet constraint (region " +
                                    std::to_string(region) + ")"});
                        }
                    } else {
                        bool has_dirichlet = false;
                        for (const auto d : dofs) {
                            if (affine_constraints_.isConstrained(d)) {
                                has_dirichlet = true;
                                break;
                            }
                        }
#if FE_HAS_MPI
                        has_dirichlet = collectiveAnyTrue(
                            has_dirichlet, gauge_comm,
                            "SystemSetup::global_dirichlet_gauge_anchor");
#endif
                        if (has_dirichlet) {
                            gauge_registry_->addAnchoring(gauge::AnchoringEvidence{
                                field, comp, -1,
                                std::nullopt,
                                gauge::AnchoringVerdict::Anchored,
                                "StrongDirichlet constraint on communicator-global DOFs"});
                        }
                    }
                };

                // Registry IDs also include prescribed fields. The field map
                // uses only the fields that participate in the unknown vector.
                const auto& field = field_registry_.get(fid);
                if (in_unknown_vector(field) && field.space->value_dimension() > 1) {
                    for (int comp = 0; comp < field.space->value_dimension(); ++comp) {
                        addDirichletEvidence(fid, comp, get_field_dofs(fid, comp));
                    }
                    continue;
                }

                // Scalar field: check all DOFs
                const auto offset = field_dof_offsets_[idx];
                const auto n_dofs = field_dof_handlers_[idx].getNumDofs();
                std::vector<GlobalIndex> all_dofs;
                all_dofs.reserve(static_cast<std::size_t>(n_dofs));
                for (GlobalIndex d = offset; d < offset + n_dofs; ++d) {
                    all_dofs.push_back(d);
                }
                addDirichletEvidence(fid, -1, all_dofs);
            }
        }

        // -----------------------------------------------------------------
        // Multiplier evidence: the row of a global test function that changes
        // under a constant shift of a scalar field (a mean-value constraint)
        // fixes that field's constant mode, so no gauge is added for it.  One
        // global constraint fixes one constant: on a mesh of several regions
        // the evidence stays global and per-region modes keep their gauges.
        // -----------------------------------------------------------------
        {
            std::vector<FieldId> scalar_candidates;
            for (const auto& c : gauge_registry_->candidates()) {
                if (c.family == gauge::NullspaceModeFamily::ScalarConstant &&
                    std::find(scalar_candidates.begin(), scalar_candidates.end(), c.field) ==
                        scalar_candidates.end()) {
                    scalar_candidates.push_back(c.field);
                }
            }
            for (const auto& tag : operator_registry_.list()) {
                for (const auto& kernel : operator_registry_.get(tag).global) {
                    const auto* row = dynamic_cast<const GlobalRowKernel*>(kernel.get());
                    if (row == nullptr) {
                        continue;
                    }
                    for (const auto field : scalar_candidates) {
                        if (row->anchorsConstantModeOf(field)) {
                            gauge_registry_->addAnchoring(gauge::AnchoringEvidence{
                                field,
                                -1,
                                -1,
                                gauge::NullspaceModeFamily::ScalarConstant,
                                gauge::AnchoringVerdict::Anchored,
                                "multiplier '" + row->testFieldName() +
                                    "': its row fixes the constant of field " + std::to_string(field),
                                -1,
                                row->testField()});
                        }
                    }
                }
            }
        }

        // -----------------------------------------------------------------
        // Trace-multiplier evidence (D54 T1, T2): the rows of a field
        // restricted to a boundary or interface, or of an interface-owned
        // field, that change under a constant shift of a scalar field (a
        // trace constraint such as (mu * (u - g)).ds or
        // (mu * (u.minus() - g)).dI) fix that field's constant, as an
        // essential condition on the trace would.
        // -----------------------------------------------------------------
        if (const auto& multipliers = trace_multipliers; !multipliers.empty()) {
            std::vector<FieldId> scalar_candidates;
            for (const auto& c : gauge_registry_->candidates()) {
                if (c.family == gauge::NullspaceModeFamily::ScalarConstant &&
                    std::find(scalar_candidates.begin(), scalar_candidates.end(), c.field) ==
                        scalar_candidates.end()) {
                    scalar_candidates.push_back(c.field);
                }
            }
            for (const auto& rec : formulation_records_) {
                if (!rec.contributes_to_problem_analysis) {
                    continue;
                }
                for (const auto& [block, node] : rec.block_residual_exprs) {
                    const auto multiplier = block.first;
                    if (!node ||
                        std::find(multipliers.begin(), multipliers.end(), multiplier) == multipliers.end()) {
                        continue;
                    }
                    const forms::FormExpr row(std::const_pointer_cast<forms::FormExprNode>(node));
                    for (const auto field : scalar_candidates) {
                        if (field != multiplier && rowsFixTheConstantOf(row, field)) {
                            gauge_registry_->addAnchoring(gauge::AnchoringEvidence{
                                field,
                                -1,
                                -1,
                                gauge::NullspaceModeFamily::ScalarConstant,
                                gauge::AnchoringVerdict::Anchored,
                                "trace multiplier '" + field_registry_.get(multiplier).name +
                                    "': its rows fix the constant of field " + std::to_string(field)});
                        }
                    }
                }
            }
        }

        // -----------------------------------------------------------------
        // IBP coupling analysis: detect cross-field nullspace anchoring
        // from integration-by-parts boundary terms.
        //
        // Mathematical argument:
        // If field P has a nullspace candidate and appears undifferentiated
        // (ConstraintPair) in another field V's equation, then IBP produces
        // a boundary integral containing P undifferentiated on faces where
        // V has natural (non-Dirichlet) BCs.  For ScalarConstant nullspace,
        // the constant mode contributes non-trivially to this integral,
        // anchoring the nullspace.
        //
        // Example: incompressible NS has VP block ∫ p div(v) dΩ.  By the
        // divergence theorem, the boundary term ∫ p (v·n) dΓ exists on
        // faces where v is unrestricted.  A constant pressure p=c gives
        // c·∫ v·n dΓ ≠ 0, so the constant mode is anchored.
        //
        // This is physics-agnostic: it works for any saddle-point system
        // where a Lagrange multiplier field enters algebraically into the
        // coupled equation (Stokes, mixed Darcy, electromagnetics, etc.).
        //
        // For a scalar multiplying the divergence of a nodal vector test,
        // resolve the integrated boundary flux on the actual free test space.
        // Other coupling descriptors use the marker-based evidence below.
        // -----------------------------------------------------------------
        if (mesh_access_) {
            // Step 1: Collect nullspace candidate fields and their families.
            std::unordered_map<FieldId, gauge::NullspaceModeFamily> candidate_fields;
            for (const auto& c : gauge_registry_->candidates()) {
                candidate_fields.emplace(c.field, c.family);
            }

            if (!candidate_fields.empty()) {
                // Step 2: Find ConstraintPair couplings: trial field P (nullspace
                // candidate) enters algebraically into test field V's equation.
                // (col_var = trial = P, row_var = test = V)
                struct CouplingPair {
                    FieldId nullspace_field;   // P
                    FieldId coupled_field;     // V
                    gauge::NullspaceModeFamily family;
                    bool constant_divergence;
                };
                std::vector<CouplingPair> couplings;

                for (const auto& contrib : contributions_) {
                    for (const auto& pairing : contrib.pairings) {
                        // The trial field must appear undifferentiated in the
                        // coupling block.  This is true for ConstraintPair (always)
                        // and for FormalAdjointPair when the trial also has an
                        // undifferentiated path (e.g., NS-VMS VP block with both
                        // `p div(v)` and `τ_m grad(v) · grad(p)`).
                        if (!pairing.trial_has_undifferentiated) continue;

                        // col_var is the trial (column) variable — the field that enters
                        // algebraically (undifferentiated) into the test equation.
                        if (pairing.col_var.kind != analysis::VariableKind::FieldComponent) continue;
                        if (pairing.row_var.kind != analysis::VariableKind::FieldComponent) continue;

                        const FieldId trial_fid = pairing.col_var.field_id;
                        const FieldId test_fid  = pairing.row_var.field_id;
                        if (trial_fid == test_fid) continue;  // Skip diagonal
                        // A global row has no integration by parts (its own
                        // evidence is the multiplier evidence above).
                        if (field_registry_.has(test_fid) &&
                            field_registry_.get(test_fid).scope == FieldScope::Global) {
                            continue;
                        }

                        auto it = candidate_fields.find(trial_fid);
                        if (it == candidate_fields.end()) continue;

                        const bool divergence = it->second == gauge::NullspaceModeFamily::ScalarConstant &&
                            contrib.source_expression && constantShiftOnlyTestsDivergence(
                                *contrib.source_expression, trial_fid, test_fid);
                        auto existing = std::find_if(couplings.begin(), couplings.end(), [&](const auto& cp) {
                            return cp.nullspace_field == trial_fid && cp.coupled_field == test_fid;
                        });
                        if (existing == couplings.end()) couplings.push_back({trial_fid, test_fid, it->second, divergence});
                        else existing->constant_divergence &= divergence;
                    }
                }

                // Step 3: For each coupling, find markers where the coupled field V
                // has natural (non-Dirichlet) BCs, and emit anchoring evidence for P.
                if (!couplings.empty()) {
                    // Enumerate boundary markers globally across MPI ranks.
                    // Whether a coupled field has a natural boundary on marker m
                    // is a global property of the problem. Resolving this per-rank
                    // leads to inconsistent pressure-gauge decisions when only a
                    // subset of ranks owns the outlet/inlet faces.
                    std::vector<int> all_markers =
                        boundaryMarkersFromMeshAccess(meshAccess());
#if FE_HAS_MPI
                    if (gauge_comm.isParallel()) {
                        all_markers =
                            gatherGlobalBoundaryMarkers(all_markers, gauge_comm.native());
                    }
#endif

                    std::optional<constraints::AffineConstraints> closed_test_rows;
#if FE_HAS_MPI
                    const bool has_constraints = collectiveAnyTrue(affine_constraints_.numConstraints() != 0, gauge_comm);
#endif
                    for (const auto& cp : couplings) {
                        const auto v_idx = static_cast<std::size_t>(cp.coupled_field);
                        if (v_idx >= field_dof_handlers_.size()) continue;

                        const auto& space = *field_registry_.get(cp.coupled_field).space;
                        const auto* product = dynamic_cast<const spaces::ProductSpace*>(&space);
                        if (cp.constant_divergence && product && meshAccess().dimension() >= 2 &&
                            space.value_dimension() == meshAccess().dimension() &&
                            space.continuity() == Continuity::C0 &&
                            dynamic_cast<const elements::LagrangeElement*>(&product->base_space()->element())) {
                            if (!closed_test_rows) {
                                closed_test_rows.emplace(affine_constraints_);
#if FE_HAS_MPI
                                if (gauge_comm.isParallel() && has_constraints) {
                                    const auto total = dof_handler_.getNumDofs();
                                    const auto& owned = dof_handler_.getPartition().locallyOwned();
                                    dofs::DofPartition all_rows(owned, dofs::IndexSet(0, total).difference(owned));
                                    all_rows.setGlobalSize(total);
                                    constraints::ParallelConstraints(gauge_comm.native(), all_rows).synchronize(*closed_test_rows);
                                }
#endif
                                closed_test_rows->close();
                            }
                            for (int region : constraints::regionsWithFreeNormalFlux(
                                     *this, cp.coupled_field, *closed_test_rows, flux_cell_regions)) {
                                gauge_registry_->addAnchoring({cp.nullspace_field, -1, region, cp.family,
                                    gauge::AnchoringVerdict::Anchored,
                                    "IBP coupling: a free test function has nonzero integrated normal flux"});
                            }
                            continue;
                        }
                        const GlobalIndex v_offset = field_dof_offsets_[v_idx];

                        for (const int marker : all_markers) {
                            // A material field has no volume entity map. Its positive
                            // edge traces supply the rows; regular combined fields
                            // keep the original entity associations and numbering.
                            const bool combined = dof_handler_.getEntityDofMap() != nullptr;
                            const auto& handler = combined ? dof_handler_ : field_dof_handlers_[v_idx];
                            std::vector<GlobalIndex> marker_dofs;
                            if (!combined && cut_maps && cut_maps->edgeTopology(&handler.getDofMap())) {
                                marker_dofs = materialBoundaryDofs(meshAccess(), *cut_maps, handler.getDofMap(),
                                                                 space, marker);
                            } else {
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
                                if (mesh_) {
                                    marker_dofs = constraints::boundaryDofsByMarker(*mesh_, handler, marker);
                                } else
#endif
                                {
                                    marker_dofs = boundaryDofsByMarkerFromMeshAccess(meshAccess(), handler, marker);
                                }
                            }
                            const auto end = v_offset + field_dof_handlers_[v_idx].getNumDofs();
                            bool has_unconstrained_v_dof = false;
                            bool has_any_v_dof = false;
                            for (const auto local : marker_dofs) {
                                const auto row = combined ? local : v_offset + local;
                                if (row >= v_offset && row < end) {
                                    has_any_v_dof = true;
                                    if (!affine_constraints_.isConstrained(row)) {
                                        has_unconstrained_v_dof = true;
                                        break;
                                    }
                                }
                            }

#if FE_HAS_MPI
                            {
                                int mpi_initialized = 0;
                                MPI_Initialized(&mpi_initialized);
                                if (mpi_initialized) {
	                                    const int local_flags[2] = {
	                                        has_any_v_dof ? 1 : 0,
	                                        has_unconstrained_v_dof ? 1 : 0};
	                                    int global_flags[2] = {0, 0};
	                                    const auto seq = debug::nextMpiCollectiveTraceSeq();
	                                    debug::traceMpiCollective("before", seq, "SystemSetup::ibp_boundary_flags", 2, MPI_INT, MPI_MAX, dof_handler_.mpiComm());
	                                    MPI_Allreduce(local_flags,
	                                                  global_flags,
	                                                  2,
	                                                  MPI_INT,
	                                                  MPI_MAX,
	                                                  dof_handler_.mpiComm());
	                                    debug::traceMpiCollective("after", seq, "SystemSetup::ibp_boundary_flags", 2, MPI_INT, MPI_MAX, dof_handler_.mpiComm());
	                                    has_any_v_dof = (global_flags[0] != 0);
                                    has_unconstrained_v_dof = (global_flags[1] != 0);
                                }
                            }
#endif

                            if (has_any_v_dof && has_unconstrained_v_dof) {
                                gauge_registry_->addAnchoring(gauge::AnchoringEvidence{
                                    cp.nullspace_field,
                                    -1,  // all components
                                    -1,  // global (retagEvidenceRegions handles per-region)
                                    cp.family,
                                    gauge::AnchoringVerdict::Anchored,
                                    "IBP coupling: field " + std::to_string(cp.nullspace_field) +
                                        " enters algebraically in field " +
                                        std::to_string(cp.coupled_field) +
                                        "'s equation; natural BC on marker " +
                                        std::to_string(marker) +
                                        " produces anchoring boundary integral",
                                    marker});
                            }
                        }
                    }
                }
            }
        }
        // Retag the newly added IBP evidence for disconnected-region support.
        // The first retagEvidenceRegions() ran before the IBP pass; this second
        // call processes only the new global evidence (existing per-region evidence
        // from the first call is left untouched since its region is already >= 0).
        if (region_provider && marker_regions) {
            gauge_registry_->retagEvidenceRegions(
                [marker_regions](int marker) -> std::vector<int> {
                    auto it = marker_regions->find(marker);
                    if (it == marker_regions->end()) {
                        return {};
                    }
                    return it->second;
                });
        }

        auto global_points = std::make_shared<std::vector<double>>();
        gauge::GaugeRegistry::CoordinateProvider coord_provider;
        if (mesh_access_) {
            coord_provider = [global_points](FieldId, GlobalIndex d) -> std::array<double, 3> {
                const auto k = 3 * static_cast<std::size_t>(d);
                if (k + 2 < global_points->size()) {
                    return {(*global_points)[k], (*global_points)[k + 1], (*global_points)[k + 2]};
                }
                const auto missing = -std::numeric_limits<double>::infinity();
                return {missing, missing, missing};
            };
        }
        gauge_registry_->resolve(get_field_dofs, region_provider, coord_provider);

#if FE_HAS_MPI
        {
            if (gauge_comm.isParallel() &&
                !gaugeResolutionConsistentAcrossRanks(*gauge_registry_, gauge_comm.native())) {
                FE_THROW(FEException,
                         "FESystem::setup: GaugeRegistry resolved modes differ across MPI ranks. "
                         "This would create inconsistent replicated algebraic constraints.");
            }
        }
#endif

        std::set<std::pair<FieldId, int>> point_gauge_components;
        std::set<FieldId> rotation_fields;
        for (const auto& mode : gauge_registry_->resolvedModes()) {
            if (mode.candidate.family == gauge::NullspaceModeFamily::KernelOfSymGrad &&
                mode.candidate.component < -1 && rigid_dofs.contains(mode.candidate.field) &&
                (mode.policy == gauge::EnforcementPolicy::PinDof || mode.policy == gauge::EnforcementPolicy::SolverNullspace)) {
                rotation_fields.insert(mode.candidate.field);
            }
        }
        const auto total = dof_handler_.getNumDofs();
        if (!rotation_fields.empty()) {
            auto& points = *global_points;
            points.assign(3 * static_cast<std::size_t>(total), -std::numeric_limits<double>::infinity());
            std::exception_ptr point_error;
            try {
                if (mesh_access_) {
                    const auto& mesh = meshAccess();
                    // Entity maps also identify vertex point DOFs of spaces whose
                    // other DOFs have no point-evaluation representation.
                    if (const auto* entities = dof_handler_.getEntityDofMap()) {
                        for (GlobalIndex v = 0; v < entities->numVertices(); ++v) {
                            const auto dofs = entities->getVertexDofs(v);
                            if (dofs.empty()) continue;
                            const auto x = mesh.getNodeCoordinates(v);
                            for (auto d : dofs) std::copy(x.begin(), x.end(), points.begin() + 3*d);
                        }
                    }
                    std::vector<math::Vector<Real,3>> tensor_nodes;
                    for (auto f : rotation_fields) {
                        const auto& space = *field_registry_.get(f).space;
                        const auto* product = dynamic_cast<const spaces::ProductSpace*>(&space);
                        const auto& scalar = product ? *product->base_space() : space;
                        const auto components = rigid_dofs.at(f).size();
                        const auto& handler = field_dof_handlers_[f];
                        for (GlobalIndex cell = 0; cell < handler.getDofMap().getNumCells(); ++cell) {
                            const auto dofs = handler.getCellDofs(cell);
                            if (dofs.empty()) continue;
                            const auto& basis = scalar.getElement(mesh.getCellType(cell), cell).basis();
                            const auto nodes = gaugeInterpolationNodes(basis, tensor_nodes);
                            if (nodes.empty()) continue;
                            FE_THROW_IF(nodes.size() * components != dofs.size(), InvalidStateException,
                                        "Rigid gauge interpolation nodes do not match field component layout");
                            const auto offset = field_dof_offsets_[f];
                            if (std::all_of(dofs.begin(), dofs.end(), [&](auto d) {
                                    return std::isfinite(points[3*(offset + d)]);
                                })) continue;
                            const auto mapping = geometry::makeCutCellGeometryMapping(mesh, cell);
                            for (std::size_t a = 0; a < nodes.size(); ++a) {
                                const auto x = mapping->map_to_physical(nodes[a]);
                                for (std::size_t c = 0; c < components; ++c) {
                                    const auto k = 3 * (offset + dofs[c * nodes.size() + a]);
                                    for (int j = 0; j < 3; ++j) points[k+j] = x[j];
                                }
                            }
                        }
                    }
                }
            } catch (...) {
                point_error = std::current_exception();
            }
            coordinateConstraintPrepublicationFailure(*this, point_error, "rigid gauge coordinates");
#if FE_HAS_MPI
            reduce_gauge_data(points, MPI_DOUBLE, MPI_MAX);
#endif
        }
        [[maybe_unused]] bool distributed_rigid_gauge = false;
#if FE_HAS_MPI
        distributed_rigid_gauge = gauge_comm.isParallel() && !rotation_fields.empty();
        if (distributed_rigid_gauge) {
            // Each rank chooses identical pivots, including when an existing
            // affine equation was supplied only on the owner of its slave.
            if (collectiveAnyTrue(affine_constraints_.numConstraints() != 0, gauge_comm)) {
                const auto& owned = dof_handler_.getPartition().locallyOwned();
                dofs::DofPartition all_rows(owned, dofs::IndexSet(0, total).difference(owned));
                all_rows.setGlobalSize(total);
                constraints::ParallelConstraints(gauge_comm.native(), all_rows).synchronize(affine_constraints_);
            }
            // Eliminating a weighted mean couples all DOFs of its component.
            // A local vector and its constraint rows must represent every
            // master. Otherwise use a point gauge for that translation.
            const auto& partition = dof_handler_.getPartition();
            for (const auto& [field, components] : rigid_dofs) {
                for (std::size_t c = 0; c < components.size(); ++c) {
                    const auto& dofs = components[c];
                    const auto local = std::count_if(dofs.begin(), dofs.end(),
                        [&](auto d) { return partition.isRelevant(d); });
                    if (collectiveAnyTrue(local != 0 && static_cast<std::size_t>(local) != dofs.size(), gauge_comm)) {
                        point_gauge_components.emplace(field, static_cast<int>(c));
                    }
                }
            }
        }
#endif

        // Build MassWeightProvider: lumped mass weights w_i = ∫ φ_i dΩ.
        // For P1 Lagrange on simplices, w_i = Σ_{cells touching i} |V_cell| / n_verts.
        // This gives FE-correct mean-zero constraints on non-uniform meshes.
        //
        // Limitation: only Tri3 (3-node) and Tet4 (4-node) cells are supported.
        // Meshes containing Quad4 or higher-order cells produce zero-weight DOFs;
        // the provider returns empty for such fields, causing automatic fallback
        // to uniform weights.  A general solution would use quadrature-based
        // mass assembly (e.g., FESystem::assembleMass()).
        gauge::GaugeRegistry::MassWeightProvider mass_weight_provider;
        if (mesh_access_) {
            const auto& mesh = meshAccess();
            const auto n_cells = mesh.numCells();

            // Pre-compute per-vertex lumped mass in a flat array indexed by vertex ID.
            // We accumulate |V_cell|/n_verts for each vertex.
            std::vector<GlobalIndex> cell_nodes;
            std::vector<std::array<Real, 3>> cell_coords;
            const auto total = dof_handler_.getNumDofs();
            auto vertex_mass = std::make_shared<std::vector<double>>(
                static_cast<std::size_t>(total), 0.0);

            const auto* emap = dof_handler_.getEntityDofMap();
            const int mesh_dim = mesh.dimension();
            bool has_unsupported_cells = !emap && mesh.numOwnedCells() > 0;
            if (emap) {
                for (GlobalIndex c = 0; c < n_cells; ++c) {
                    if (distributed_rigid_gauge && !mesh.isOwnedCell(c)) continue;
                    mesh.getCellNodes(c, cell_nodes);
                    mesh.getCellCoordinates(c, cell_coords);
                    const auto nv = cell_nodes.size();
                    if (nv < 2 || cell_coords.size() != nv) continue;

                    // Compute simplex volume.  Only Tri3 and Tet4 are supported.
                    // Quad4 (nv==4, dim==2) and higher-order cells are skipped.
                    double vol = 0.0;
                    if (nv == 3 && mesh_dim == 2) {
                        // 2D triangle: 0.5 * |cross(v1-v0, v2-v0)|
                        const double ax = cell_coords[1][0] - cell_coords[0][0];
                        const double ay = cell_coords[1][1] - cell_coords[0][1];
                        const double bx = cell_coords[2][0] - cell_coords[0][0];
                        const double by = cell_coords[2][1] - cell_coords[0][1];
                        vol = 0.5 * std::abs(ax * by - ay * bx);
                    } else if (nv == 4 && mesh_dim == 3) {
                        // 3D tetrahedron: (1/6) * |det[v1-v0, v2-v0, v3-v0]|
                        const double ax = cell_coords[1][0] - cell_coords[0][0];
                        const double ay = cell_coords[1][1] - cell_coords[0][1];
                        const double az = cell_coords[1][2] - cell_coords[0][2];
                        const double bx = cell_coords[2][0] - cell_coords[0][0];
                        const double by = cell_coords[2][1] - cell_coords[0][1];
                        const double bz = cell_coords[2][2] - cell_coords[0][2];
                        const double cx = cell_coords[3][0] - cell_coords[0][0];
                        const double cy = cell_coords[3][1] - cell_coords[0][1];
                        const double cz = cell_coords[3][2] - cell_coords[0][2];
                        vol = std::abs(ax*(by*cz-bz*cy) - ay*(bx*cz-bz*cx) + az*(bx*cy-by*cx)) / 6.0;
                    } else {
                        // Unsupported cell type (Quad4, Hex8, higher-order): mark
                        // so we don't build a provider with partial/zero weights.
                        has_unsupported_cells = true;
                        break;
                    }

                    const double w_per_vert = vol / static_cast<double>(nv);
                    for (const auto node : cell_nodes) {
                        // Map mesh vertex → all DOFs at this vertex, accumulate weight
                        auto vdofs = emap->getVertexDofs(node);
                        for (const auto d : vdofs) {
                            if (d >= 0 && static_cast<std::size_t>(d) < vertex_mass->size()) {
                                (*vertex_mass)[static_cast<std::size_t>(d)] += w_per_vert;
                            }
                        }
                    }
                }

            }
#if FE_HAS_MPI
            if (distributed_rigid_gauge) {
                has_unsupported_cells = collectiveAnyTrue(has_unsupported_cells, gauge_comm);
                if (!has_unsupported_cells) reduce_gauge_data(*vertex_mass, MPI_DOUBLE, MPI_SUM);
            }
#endif
            if (!has_unsupported_cells) {
                mass_weight_provider = [vertex_mass, get_field_dofs, &point_gauge_components](FieldId fid, int component) {
                    if (point_gauge_components.contains({fid, component})) return std::vector<double>{};
                    const auto dofs = get_field_dofs(fid, component);
                    // Extract weights and validate: if any DOF has zero weight
                    // (unsupported cell type like Quad4), return empty to trigger
                    // the uniform-weight fallback in applyEnforcement.
                    std::vector<double> weights;
                    weights.reserve(dofs.size());
                    bool all_positive = true;
                    for (const auto d : dofs) {
                        double w = 0.0;
                        if (d >= 0 && static_cast<std::size_t>(d) < vertex_mass->size()) {
                            w = (*vertex_mass)[static_cast<std::size_t>(d)];
                        }
                        if (w <= 0.0) {
                            all_positive = false;
                            break;
                        }
                        weights.push_back(w);
                    }
                    if (!all_positive) return std::vector<double>{};
                    return weights;
                };
            }
        }

        if (hasBorderedGlobalFields()) {
            refuseGaugeTypeMultipliersUnderBorderedLowering();
        }

        // Apply enforcement: auto-create GlobalConstraint objects for
        // resolved exact-nullspace modes.
        const int n_gauge_constraints =
            gauge_registry_->applyEnforcement(affine_constraints_, get_field_dofs,
                                               mass_weight_provider);

        if (n_gauge_constraints > 0) {
            std::fprintf(stderr,
                "[GaugeRegistry] Applied %d automatic gauge constraint(s)\n",
                n_gauge_constraints);
        }

        // Diagnostic report (opt-in via SetupOptions or environment variable)
        if (opts.gauge_diagnostics || gauge::isNullspaceValidationEnabled()) {
            std::fprintf(stderr, "%s", gauge_registry_->diagnosticReport().c_str());
        }
    }

    // Synchronize in MPI before closing.
    //
    // NOTE: The partition-only ParallelConstraints ctor is a serial/no-op helper (world_size=1).
    // In MPI runs we must construct with an MPI communicator so constraints on shared/ghost DOFs
    // are imported from the owning rank before close()/assembly.
#if FE_HAS_MPI
    const auto constraint_comm = activeCollectiveCommunicator(dof_handler_);
    std::optional<constraints::ParallelConstraints> parallel;
    if (constraint_comm.isParallel()) {
        parallel.emplace(constraint_comm.native(), dof_handler_.getPartition());
        // Route constraint lines through the slave owners instead of
        // all-gathering every line (identical canonical lines).
        parallel->setDofOwnerFunction(
            [this](GlobalIndex dof) { return dof_handler_.getDofMap().getDofOwner(dof); });
    } else {
        parallel.emplace(dof_handler_.getPartition());
    }
#else
    std::optional<constraints::ParallelConstraints> parallel;
    parallel.emplace(dof_handler_.getPartition());
#endif
    if (parallel && parallel->isParallel()) {
        runCoordinatedConstraintPhase(
            *this,
            "setup_constraint_synchronize",
            [&] {
                parallel->synchronize(affine_constraints_);
            });
        runCoordinatedConstraintPhase(
            *this,
            "setup_constraint_validate",
            [&] {
                if (!parallel->validateConsistency(
                        affine_constraints_)) {
                    FE_THROW(
                        FEException,
                        "FESystem::setup: algebraic constraints are "
                        "inconsistent across MPI ranks after "
                        "synchronization.");
                }
            });
    }

    std::exception_ptr local_constraint_close_exception;
    try {
        affine_constraints_.close();
    } catch (...) {
        local_constraint_close_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_constraint_close_exception,
        "setup_constraint_close");

    std::exception_ptr local_constraint_snapshot_exception;
    try {
        bumpConstraintLayoutRevision();
        const auto deps = constraintDependencyDeclaration();
        constraint_revision_snapshot_ = captureConstraintRevisionSnapshot(deps);
    } catch (...) {
        local_constraint_snapshot_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_constraint_snapshot_exception,
        "setup_constraint_snapshot");
    publishFinalizedSmallCutAggregationProlongations();

    // ---------------------------------------------------------------------
    // Analysis subsystem: topology + constraint summary
    // ---------------------------------------------------------------------
    if (mesh_access_) {
        buildTopologyContext();
    }
    buildInterfaceTopologyContext();
    buildConstraintSummary();

    // ---------------------------------------------------------------------
    // Sparsity
    // ---------------------------------------------------------------------
    sparsity_by_op_.clear();
    distributed_sparsity_by_op_.clear();
    base_sparsity_by_op_.clear();
    base_distributed_sparsity_by_op_.clear();
    bordered_global_row_columns_.clear();
    distributed_sparsity_dof_per_node_ = 0;
    const auto op_tags = operator_registry_.list();
    const auto n_total_dofs = dof_handler_.getNumDofs();
    const auto n_cells_sparsity = meshAccess().numCells();

    const auto& partition = dof_handler_.getPartition();
    bool mpi_parallel =
        (partition.globalSize() > 0) && (partition.globalSize() > partition.localOwnedSize());
#if FE_HAS_MPI
    {
        const auto comm = activeCollectiveCommunicator(dof_handler_);
        if (comm.isParallel() && partition.globalSize() > 0) {
            mpi_parallel = collectiveAnyTrue(
                partition.globalSize() > partition.localOwnedSize(), comm,
                "SystemSetup::distributed_sparsity_any_partial");
        }
    }
#endif

    enum class DistSparsityMode { None, ContiguousRange, NodalInterleaved };

    DistSparsityMode dist_mode = DistSparsityMode::None;
    sparsity::IndexRange owned_range{};
    // Backend DOF permutation (FSILS overlap) is needed in MPI even when FE owned DOFs are already
    // owner-contiguous. When assembly uses backend row ownership, the distributed sparsity must use
    // that same backend row ownership/indexing; otherwise the symbolic graph and numeric assembly
    // route rows through different owners.
    std::optional<NodalInterleavedDofMap> backend_map{};
    std::optional<NodalInterleavedDofMap> nodal_map{};

#if FE_HAS_MPI
    int mpi_initialized_dof_map = 0;
    MPI_Initialized(&mpi_initialized_dof_map);
    if (mpi_initialized_dof_map) {
        const dofs::FieldDofMap* backend_fields = &field_map_;
        dofs::FieldDofMap scalar_rows;
        if (setup_cut_field_maps_ && !setup_cut_field_maps_->bindings().empty()) {
            const auto& bindings = setup_cut_field_maps_->bindings();
            const auto& support = bindings.begin()->second.scalar_support;
            // A uniform backend block can group u and p when they share the same
            // scalar supports. An additional background field needs different
            // nodes, even when its DOF count happens to match.
            const bool mixed_supports = bindings.size() != field_map_.numFields() || !support ||
                                        std::any_of(bindings.begin(), bindings.end(), [&](const auto& pair) {
                                            return pair.second.scalar_support != support;
                                        });
            if (collectiveAnyTrue(mixed_supports, CollectiveCommunicator(opts.dof_options.mpi_comm))) {
                scalar_rows.addScalarField("algebraic row", dof_handler_.getNumDofs());
                scalar_rows.finalize();
                backend_fields = &scalar_rows;
            }
        }
        // A cell-local field next to a field that is not cell-local shares no
        // node with it, so no block of one size holds both: one backend row
        // per DOF (the backend owner of a cell's DOFs is the cell's owner).
        // A property of the field set, the same on every rank.
        if (backend_fields == &field_map_ && mixesCellLocalFields()) {
            scalar_rows.addScalarField("algebraic row", dof_handler_.getNumDofs());
            scalar_rows.finalize();
            backend_fields = &scalar_rows;
        }
        backend_map =
            tryBuildNodalInterleavedDofMap(dof_handler_, *backend_fields, meshAccess(), opts.dof_options);
    }
#endif

    const auto owned_iv_opt = partition.locallyOwned().contiguousRange();
    // The layout is one decision of all ranks: the pattern entries a rank
    // sends to another are read in the receiver's indexing.  Natural only
    // when every rank's owned DOFs are one range; node-interleaved on every
    // rank otherwise (when every rank has the backend map).
    bool every_rank_contiguous = owned_iv_opt.has_value();
    bool every_rank_backend_map = backend_map.has_value();
#if FE_HAS_MPI
    if (mpi_parallel) {
        const std::array<int, 2> local_flags{every_rank_contiguous ? 1 : 0, every_rank_backend_map ? 1 : 0};
        std::array<int, 2> global_flags{0, 0};
        MPI_Allreduce(local_flags.data(), global_flags.data(), 2, MPI_INT, MPI_MIN, dof_handler_.mpiComm());
        every_rank_contiguous = global_flags[0] != 0;
        every_rank_backend_map = global_flags[1] != 0;
    }
#endif
    if (mpi_parallel && every_rank_backend_map && opts.use_backend_row_ownership_for_assembly) {
        dist_mode = DistSparsityMode::NodalInterleaved;
        owned_range = backend_map->owned_range;
        nodal_map = std::move(backend_map);
    } else if (mpi_parallel && every_rank_contiguous) {
        dist_mode = DistSparsityMode::ContiguousRange;
        owned_range = sparsity::IndexRange{owned_iv_opt->begin, owned_iv_opt->end};
    } else if (mpi_parallel && every_rank_backend_map) {
        dist_mode = DistSparsityMode::NodalInterleaved;
        owned_range = backend_map->owned_range;
        nodal_map = std::move(backend_map);
    }
    if (hasGlobalFieldRecords(field_registry_) && !hasBorderedGlobalFields()) {
        // A global field's DOF follows the field DOFs and belongs to the lowest
        // rank, whose owned rows are then not one range, and no
        // node-interleaved layout exists.  Every rank takes the replicated
        // graph alike (distributed graphs of global rows come with the
        // backends that take them).  Bordered global DOFs are not in the
        // graph at all.
        dist_mode = DistSparsityMode::None;
        owned_range = sparsity::IndexRange{};
        nodal_map.reset();
    }
    distributed_sparsity_dof_per_node_ =
        (dist_mode == DistSparsityMode::NodalInterleaved && nodal_map.has_value())
            ? nodal_map->dof_per_node
            : 0;

    const auto& ghost_set = partition.ghost();
    const auto& relevant_set = partition.locallyRelevant();

    for (const auto& tag : op_tags) {
        const auto& def = operator_registry_.get(tag);
        const bool build_serial_pattern =
            opts.retain_serial_sparsity || dist_mode == DistSparsityMode::None || !def.global.empty();
        const bool keep_active_serial_pattern = build_serial_pattern;
        const bool build_serial_base_pattern =
            build_serial_pattern || dist_mode != DistSparsityMode::None;

        std::unique_ptr<sparsity::SparsityPattern> pattern;
        if (build_serial_base_pattern) {
            pattern = std::make_unique<sparsity::SparsityPattern>(
                n_total_dofs, n_total_dofs);
        }

        std::unique_ptr<sparsity::DistributedSparsityPattern> dist_pattern;
        std::unordered_map<GlobalIndex, std::vector<GlobalIndex>> ghost_row_cols;
        if (dist_mode != DistSparsityMode::None) {
            dist_pattern = std::make_unique<sparsity::DistributedSparsityPattern>(
                owned_range, owned_range, n_total_dofs, n_total_dofs);
            dist_pattern->setDofIndexing(dist_mode == DistSparsityMode::NodalInterleaved
                                             ? sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved
                                             : sparsity::DistributedSparsityPattern::DofIndexing::Natural);
        }

#if FE_HAS_MPI
        // The rank and size are read only when the exchange is enabled.
        const CollectiveCommunicator pattern_comm(opts.dof_options.mpi_comm);
        const int pattern_rank = pattern_comm.rank();
        const int pattern_size = pattern_comm.size();
        const bool remote_pattern_exchange_enabled = dist_pattern && pattern_comm.isParallel();
        using RemotePatternRows = std::unordered_map<GlobalIndex, std::vector<GlobalIndex>>;
        std::vector<RemotePatternRows> remote_pattern_by_rank;
        if (remote_pattern_exchange_enabled) {
            remote_pattern_by_rank.resize(static_cast<std::size_t>(pattern_size));
        }

        auto queue_remote_pattern_entry = [&](int owner_rank, GlobalIndex row, GlobalIndex col) {
            if (!remote_pattern_exchange_enabled || !dist_pattern) {
                return;
            }
            if (row < 0 || row >= n_total_dofs || col < 0 || col >= n_total_dofs) {
                return;
            }
            if (owner_rank < 0 || owner_rank >= pattern_size) {
                return;
            }
            if (owner_rank == pattern_rank) {
                if (owned_range.contains(row)) {
                    dist_pattern->addEntry(row, col);
                }
                return;
            }
            auto& cols_for_row =
                remote_pattern_by_rank[static_cast<std::size_t>(owner_rank)][row];
            insertSortedUniqueIndex(cols_for_row, col);
        };

        auto flush_remote_pattern_entries = [&]() {
            if (!remote_pattern_exchange_enabled || !dist_pattern) {
                return;
            }

            std::vector<int> send_counts(static_cast<std::size_t>(pattern_size), 0);
            std::vector<int> recv_counts(static_cast<std::size_t>(pattern_size), 0);
            std::vector<int> send_displs(static_cast<std::size_t>(pattern_size), 0);
            std::vector<int> recv_displs(static_cast<std::size_t>(pattern_size), 0);
            std::vector<std::vector<GlobalIndex>> sorted_remote_rows(static_cast<std::size_t>(pattern_size));

            int total_send = 0;
            for (int r = 0; r < pattern_size; ++r) {
                const auto& rows = remote_pattern_by_rank[static_cast<std::size_t>(r)];
                auto& sorted_rows = sorted_remote_rows[static_cast<std::size_t>(r)];
                sorted_rows.reserve(rows.size());
                int n_values = 0;
                for (const auto& [row, cols] : rows) {
                    sorted_rows.push_back(row);
                    n_values += static_cast<int>(cols.size() * 2u);
                }
                std::sort(sorted_rows.begin(), sorted_rows.end());

                send_displs[static_cast<std::size_t>(r)] = total_send;
                send_counts[static_cast<std::size_t>(r)] = n_values;
                total_send += n_values;
            }

            std::vector<GlobalIndex> send_data(static_cast<std::size_t>(total_send));
            for (int r = 0; r < pattern_size; ++r) {
                auto offset = send_displs[static_cast<std::size_t>(r)];
                const auto& rows = remote_pattern_by_rank[static_cast<std::size_t>(r)];
                for (const auto row : sorted_remote_rows[static_cast<std::size_t>(r)]) {
                    const auto it = rows.find(row);
                    if (it == rows.end()) {
                        continue;
                    }
                    for (const auto col : it->second) {
                        send_data[static_cast<std::size_t>(offset++)] = row;
                        send_data[static_cast<std::size_t>(offset++)] = col;
                    }
                }
            }

            MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                         recv_counts.data(), 1, MPI_INT,
                         opts.dof_options.mpi_comm);

            int total_recv = 0;
            for (int r = 0; r < pattern_size; ++r) {
                recv_displs[static_cast<std::size_t>(r)] = total_recv;
                total_recv += recv_counts[static_cast<std::size_t>(r)];
            }

            std::vector<GlobalIndex> recv_data(static_cast<std::size_t>(total_recv));
            MPI_Alltoallv(send_data.data(), send_counts.data(), send_displs.data(), MPI_INT64_T,
                          recv_data.data(), recv_counts.data(), recv_displs.data(), MPI_INT64_T,
                          opts.dof_options.mpi_comm);

            FE_THROW_IF((recv_data.size() % 2u) != 0u, InvalidStateException,
                        "FESystem::setup: received malformed remote distributed sparsity payload");
            for (std::size_t i = 0; i < recv_data.size(); i += 2u) {
                const GlobalIndex row = recv_data[i];
                const GlobalIndex col = recv_data[i + 1u];
                if (owned_range.contains(row) && col >= 0 && col < n_total_dofs) {
                    dist_pattern->addEntry(row, col);
                }
            }
            for (auto& rows : remote_pattern_by_rank) {
                rows.clear();
            }
        };
#else
        auto queue_remote_pattern_entry = [](int, GlobalIndex, GlobalIndex) {};
        auto flush_remote_pattern_entries = []() {};
#endif

		        std::vector<std::pair<FieldId, FieldId>> cell_pairs;
		        std::vector<std::tuple<int, FieldId, FieldId>> boundary_pairs;
		        std::vector<std::pair<FieldId, FieldId>> interior_pairs;
		        std::vector<std::tuple<int, FieldId, FieldId>> interface_pairs;

		        cell_pairs.reserve(def.cells.size());
		        boundary_pairs.reserve(def.boundary.size());
		        interior_pairs.reserve(def.interior.size());
		        interface_pairs.reserve(def.interface_faces.size());

	        auto maybe_add_cell_pair =
	            [&](FieldId test, FieldId trial, const std::shared_ptr<assembly::AssemblyKernel>& kernel) {
	                if (!kernel) {
	                    return;
	                }

                    if (kernel->semanticKernelKind() == assembly::SemanticKernelKind::MonolithicCell) {
                        const auto* monolithic =
                            dynamic_cast<const forms::MonolithicCellKernel*>(kernel.get());
                        FE_CHECK_NOT_NULL(monolithic, "FESystem::setup: monolithic cell kernel in sparsity build");
                        for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                            const auto& bs = monolithic->blockSpec(bi);
                            if (!bs.want_matrix) {
                                continue;
                            }
                            cell_pairs.emplace_back(bs.test_field, bs.trial_field);
                        }
                        return;
                    }

                    if (kernel->semanticKernelKind() == assembly::SemanticKernelKind::MixedBlockSet) {
                        const auto* mixed_block =
                            dynamic_cast<const forms::MixedBlockKernelSet*>(kernel.get());
                        FE_CHECK_NOT_NULL(mixed_block, "FESystem::setup: mixed block cell kernel in sparsity build");
                        for (std::size_t bi = 0; bi < mixed_block->numBlocks(); ++bi) {
                            const auto& bs = mixed_block->blockSpec(bi);
                            if (!bs.want_matrix) {
                                continue;
                            }
                            cell_pairs.emplace_back(bs.test_field, bs.trial_field);
                        }
                        return;
                    }

	                if (kernel->isVectorOnly()) {
	                    return;
	                }
	                cell_pairs.emplace_back(test, trial);
	            };

	        auto maybe_add_boundary_pair =
	            [&](int marker,
	                FieldId test,
	                FieldId trial,
	                const std::shared_ptr<assembly::AssemblyKernel>& kernel) {
	                if (!kernel || kernel->isVectorOnly()) {
	                    return;
	                }
	                boundary_pairs.emplace_back(marker, test, trial);
	            };

		        auto maybe_add_interior_pair =
		            [&](FieldId test, FieldId trial, const std::shared_ptr<assembly::AssemblyKernel>& kernel) {
		                if (!kernel || kernel->isVectorOnly()) {
		                    return;
		                }
		                interior_pairs.emplace_back(test, trial);
		            };

		        auto maybe_add_interface_pair =
		            [&](int marker,
		                FieldId test,
		                FieldId trial,
		                const std::shared_ptr<assembly::AssemblyKernel>& kernel) {
		                if (!kernel || kernel->isVectorOnly()) {
		                    return;
		                }
		                interface_pairs.emplace_back(marker, test, trial);
		            };

	        for (const auto& term : def.cells) {
	            maybe_add_cell_pair(term.test_field, term.trial_field, term.kernel);
	        }
	        // Cut-volume terms assemble per-cell blocks over the active side of
	        // the cut topology. The active cell set tracks the interface as it
	        // moves, so conservatively treat them as cell terms covering every
	        // cell; otherwise their writes have no sparsity and backends with
	        // immutable patterns silently drop them (historically masked by the
	        // velocity ghost-penalty interior-face fill).
	        for (const auto& term : def.cut_volumes) {
	            maybe_add_cell_pair(term.test_field, term.trial_field, term.kernel);
	        }
	        // The condensed Newton matrix of an operator with cell-local fields
	        // adds the Schur fill of each cell: rows of the fields coupled into a
	        // cell-local field times the columns of the fields it depends on.
	        if (const auto request = cell_local_condensation_requests_.find(tag);
	            request != cell_local_condensation_requests_.end()) {
	            const auto& condensed = request->second;
	            const auto is_condensed = [&](FieldId f) {
	                return std::binary_search(condensed.begin(), condensed.end(), f);
	            };
	            std::vector<FieldId> fill_rows;
	            std::vector<FieldId> fill_cols;
	            for (const auto& [test, trial] : cell_pairs) {
	                if (!is_condensed(test) && is_condensed(trial)) {
	                    fill_rows.push_back(test);
	                }
	                if (is_condensed(test) && !is_condensed(trial)) {
	                    fill_cols.push_back(trial);
	                }
	            }
	            for (const auto row_field : fill_rows) {
	                for (const auto col_field : fill_cols) {
	                    cell_pairs.emplace_back(row_field, col_field);
	                }
	            }
	        }
	        for (const auto& term : def.boundary) {
	            maybe_add_boundary_pair(term.marker, term.test_field, term.trial_field, term.kernel);
	        }
		        for (const auto& term : def.interior) {
		            maybe_add_interior_pair(term.test_field, term.trial_field, term.kernel);
		        }
		        for (const auto& term : def.interface_faces) {
		            maybe_add_interface_pair(term.marker, term.test_field, term.trial_field, term.kernel);
		        }

	        std::sort(cell_pairs.begin(), cell_pairs.end());
	        cell_pairs.erase(std::unique(cell_pairs.begin(), cell_pairs.end()), cell_pairs.end());

	        std::sort(boundary_pairs.begin(), boundary_pairs.end());
	        boundary_pairs.erase(std::unique(boundary_pairs.begin(), boundary_pairs.end()), boundary_pairs.end());

		        std::sort(interior_pairs.begin(), interior_pairs.end());
		        interior_pairs.erase(std::unique(interior_pairs.begin(), interior_pairs.end()), interior_pairs.end());

		        std::sort(interface_pairs.begin(), interface_pairs.end());
		        interface_pairs.erase(std::unique(interface_pairs.begin(), interface_pairs.end()), interface_pairs.end());

		        std::vector<GlobalIndex> row_dofs;
		        std::vector<GlobalIndex> col_dofs;

				        // Bordered global DOFs (indices >= n_total_dofs) stay out of
				        // the graph; the field DOFs each global row couples to are
				        // kept for the setup checks of the multipliers.
				        std::vector<std::vector<GlobalIndex>> bordered_rows(
				            static_cast<std::size_t>(numBorderedGlobalDofs()));
				        std::vector<GlobalIndex> field_rows_scratch;
				        std::vector<GlobalIndex> field_cols_scratch;
				        auto add_element_couplings = [&](std::span<const GlobalIndex> rows,
				                                         std::span<const GlobalIndex> cols) {
				            if (!bordered_rows.empty()) {
				                field_rows_scratch.clear();
				                field_cols_scratch.clear();
				                for (const auto col : cols) {
				                    if (col < n_total_dofs) {
				                        field_cols_scratch.push_back(col);
				                    }
				                }
				                for (const auto row : rows) {
				                    if (row < n_total_dofs) {
				                        field_rows_scratch.push_back(row);
				                        continue;
				                    }
				                    auto& row_cols = bordered_rows[static_cast<std::size_t>(row - n_total_dofs)];
				                    row_cols.insert(row_cols.end(), field_cols_scratch.begin(), field_cols_scratch.end());
				                }
				                if (field_rows_scratch.size() != rows.size() || field_cols_scratch.size() != cols.size()) {
				                    rows = field_rows_scratch;
				                    cols = field_cols_scratch;
				                }
				                if (rows.empty() || cols.empty()) {
				                    return;
				                }
				            }
				            if (pattern) {
				                pattern->addElementCouplings(rows, cols);
				            }
				            if (!dist_pattern) {
				                return;
			            }

				            if (dist_mode == DistSparsityMode::ContiguousRange) {
				                for (const auto global_row : rows) {
				                    if (owned_range.contains(global_row)) {
				                        dist_pattern->addEntries(global_row, cols);
				                        continue;
				                    }

				                    const int owner = dof_handler_.getDofMap().getDofOwner(global_row);
				                    for (const auto global_col : cols) {
			                        queue_remote_pattern_entry(owner, global_row, global_col);
			                    }

			                    if (!ghost_set.contains(global_row)) {
			                        continue;
			                    }

				                    auto& cols_for_row = ghost_row_cols[global_row];
				                    for (const auto global_col : cols) {
				                        if (relevant_set.contains(global_col)) {
				                            insertSortedUniqueIndex(cols_for_row, global_col);
				                        }
				                    }
				                }
				                return;
				            }

			            FE_THROW_IF(dist_mode != DistSparsityMode::NodalInterleaved || !nodal_map.has_value(),
			                        InvalidStateException,
			                        "FESystem::setup: missing nodal interleaved mapping for distributed sparsity build");

				            const auto& nodal = *nodal_map;
				            const int dof = nodal.dof_per_node;
				            std::vector<GlobalIndex> cols_fs;
				            cols_fs.reserve(cols.size());
				            for (const auto global_col_fe : cols) {
				                const auto global_col_fs = nodal.mapFeToFs(global_col_fe);
				                if (global_col_fs != INVALID_GLOBAL_INDEX) {
				                    insertSortedUniqueIndex(cols_fs, global_col_fs);
				                }
				            }

				            for (const auto global_row_fe : rows) {
				                const auto global_row_fs = nodal.mapFeToFs(global_row_fe);
				                if (global_row_fs == INVALID_GLOBAL_INDEX) {
				                    continue;
				                }

				                if (owned_range.contains(global_row_fs)) {
				                    dist_pattern->addEntries(global_row_fs, cols_fs);
				                    continue;
				                }

				                const int owner = nodal.ownerRankForDof(global_row_fs);
				                for (const auto global_col_fs : cols_fs) {
				                    queue_remote_pattern_entry(owner, global_row_fs, global_col_fs);
				                }

			                const int node = static_cast<int>(global_row_fs / dof);
			                if (node < 0 || static_cast<GlobalIndex>(node) >= nodal.n_nodes) {
			                    continue;
			                }

				                auto& cols_for_row = ghost_row_cols[global_row_fs];
				                for (const auto global_col_fs : cols_fs) {
				                    if (nodal.isRelevantDof(global_col_fs)) {
				                        insertSortedUniqueIndex(cols_for_row, global_col_fs);
				                    }
				                }
				            }
				        };

		        auto add_cell_couplings = [&](GlobalIndex cell_id,
		                                      const dofs::DofMap& row_map,
		                                      const dofs::DofMap& col_map,
	                                      GlobalIndex row_offset,
	                                      GlobalIndex col_offset) {
	            auto row_local = row_map.getCellDofs(cell_id);
	            auto col_local = col_map.getCellDofs(cell_id);

	            row_dofs.resize(row_local.size());
	            for (std::size_t i = 0; i < row_local.size(); ++i) {
	                row_dofs[i] = row_local[i] + row_offset;
	            }

	            col_dofs.resize(col_local.size());
	            for (std::size_t j = 0; j < col_local.size(); ++j) {
	                col_dofs[j] = col_local[j] + col_offset;
	            }

		            add_element_couplings(row_dofs, col_dofs);
		        };

	        // Cell terms: all cells participate.
	        for (const auto& [test_field, trial_field] : cell_pairs) {
	            const auto test_idx = static_cast<std::size_t>(test_field);
	            const auto trial_idx = static_cast<std::size_t>(trial_field);

	            FE_THROW_IF(test_field < 0 || test_idx >= field_dof_handlers_.size(), InvalidStateException,
	                        "FESystem::setup: invalid test field in sparsity build");
	            FE_THROW_IF(trial_field < 0 || trial_idx >= field_dof_handlers_.size(), InvalidStateException,
	                        "FESystem::setup: invalid trial field in sparsity build");

            const auto& row_map = field_dof_handlers_[test_idx].getDofMap();
            const auto& col_map = field_dof_handlers_[trial_idx].getDofMap();
	            const auto row_offset = field_dof_offsets_[test_idx];
	            const auto col_offset = field_dof_offsets_[trial_idx];

		            auto add_sparse_cell = [&](GlobalIndex cell) {
		                add_cell_couplings(cell, row_map, col_map, row_offset, col_offset);
		            };
		            if (dist_pattern) {
		                meshAccess().forEachOwnedCell(add_sparse_cell);
		            } else {
		                for (GlobalIndex cell = 0; cell < n_cells_sparsity; ++cell) {
		                    add_sparse_cell(cell);
		                }
		            }
		        }

	        // Boundary terms: only cells adjacent to the requested marker participate.
	        std::vector<GlobalIndex> marker_cells;
	        for (const auto& [marker, test_field, trial_field] : boundary_pairs) {
	            const auto test_idx = static_cast<std::size_t>(test_field);
	            const auto trial_idx = static_cast<std::size_t>(trial_field);

	            FE_THROW_IF(test_field < 0 || test_idx >= field_dof_handlers_.size(), InvalidStateException,
	                        "FESystem::setup: invalid test field in boundary sparsity build");
	            FE_THROW_IF(trial_field < 0 || trial_idx >= field_dof_handlers_.size(), InvalidStateException,
	                        "FESystem::setup: invalid trial field in boundary sparsity build");

	            const auto& row_map = field_dof_handlers_[test_idx].getDofMap();
	            const auto& col_map = field_dof_handlers_[trial_idx].getDofMap();
	            const auto row_offset = field_dof_offsets_[test_idx];
	            const auto col_offset = field_dof_offsets_[trial_idx];

	            marker_cells.clear();
	            meshAccess().forEachBoundaryFace(marker, [&](GlobalIndex /*face_id*/, GlobalIndex cell_id) {
	                marker_cells.push_back(cell_id);
	            });
	            std::sort(marker_cells.begin(), marker_cells.end());
	            marker_cells.erase(std::unique(marker_cells.begin(), marker_cells.end()), marker_cells.end());

	            for (const auto cell_id : marker_cells) {
	                add_cell_couplings(cell_id, row_map, col_map, row_offset, col_offset);
	            }
	        }

	        // Interior face terms (DG): include both self and cross-cell couplings.
	        std::vector<GlobalIndex> row_dofs_minus, row_dofs_plus;
	        std::vector<GlobalIndex> col_dofs_minus, col_dofs_plus;
	        for (const auto& [test_field, trial_field] : interior_pairs) {
	            const auto test_idx = static_cast<std::size_t>(test_field);
	            const auto trial_idx = static_cast<std::size_t>(trial_field);

	            FE_THROW_IF(test_field < 0 || test_idx >= field_dof_handlers_.size(), InvalidStateException,
	                        "FESystem::setup: invalid test field in interior-face sparsity build");
	            FE_THROW_IF(trial_field < 0 || trial_idx >= field_dof_handlers_.size(), InvalidStateException,
	                        "FESystem::setup: invalid trial field in interior-face sparsity build");

	            const auto& row_map = field_dof_handlers_[test_idx].getDofMap();
	            const auto& col_map = field_dof_handlers_[trial_idx].getDofMap();
	            const auto row_offset = field_dof_offsets_[test_idx];
	            const auto col_offset = field_dof_offsets_[trial_idx];

	            meshAccess().forEachInteriorFace(
	                [&](GlobalIndex /*face_id*/, GlobalIndex cell_minus, GlobalIndex cell_plus) {
	                    auto minus_row_local = row_map.getCellDofs(cell_minus);
	                    auto plus_row_local = row_map.getCellDofs(cell_plus);
	                    auto minus_col_local = col_map.getCellDofs(cell_minus);
	                    auto plus_col_local = col_map.getCellDofs(cell_plus);

	                    row_dofs_minus.resize(minus_row_local.size());
	                    for (std::size_t i = 0; i < minus_row_local.size(); ++i) {
	                        row_dofs_minus[i] = minus_row_local[i] + row_offset;
	                    }
	                    row_dofs_plus.resize(plus_row_local.size());
	                    for (std::size_t i = 0; i < plus_row_local.size(); ++i) {
	                        row_dofs_plus[i] = plus_row_local[i] + row_offset;
	                    }

	                    col_dofs_minus.resize(minus_col_local.size());
	                    for (std::size_t j = 0; j < minus_col_local.size(); ++j) {
	                        col_dofs_minus[j] = minus_col_local[j] + col_offset;
	                    }
	                    col_dofs_plus.resize(plus_col_local.size());
	                    for (std::size_t j = 0; j < plus_col_local.size(); ++j) {
	                        col_dofs_plus[j] = plus_col_local[j] + col_offset;
	                    }

		                    add_element_couplings(row_dofs_minus, col_dofs_minus);
		                    add_element_couplings(row_dofs_plus, col_dofs_plus);
		                    add_element_couplings(row_dofs_minus, col_dofs_plus);
		                    add_element_couplings(row_dofs_plus, col_dofs_minus);
		                });
		        }

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
		        // Interface face terms (InterfaceMesh subset): include both self and cross-cell couplings.
		        std::vector<GlobalIndex> iface_row_dofs_minus, iface_row_dofs_plus;
		        std::vector<GlobalIndex> iface_col_dofs_minus, iface_col_dofs_plus;
		        for (const auto& [marker, test_field, trial_field] : interface_pairs) {
		            const auto test_idx = static_cast<std::size_t>(test_field);
		            const auto trial_idx = static_cast<std::size_t>(trial_field);

		            FE_THROW_IF(test_field < 0 || test_idx >= field_dof_handlers_.size(), InvalidStateException,
		                        "FESystem::setup: invalid test field in interface-face sparsity build");
		            FE_THROW_IF(trial_field < 0 || trial_idx >= field_dof_handlers_.size(), InvalidStateException,
		                        "FESystem::setup: invalid trial field in interface-face sparsity build");

		            const auto& row_map = field_dof_handlers_[test_idx].getDofMap();
		            const auto& col_map = field_dof_handlers_[trial_idx].getDofMap();
		            const auto row_offset = field_dof_offsets_[test_idx];
		            const auto col_offset = field_dof_offsets_[trial_idx];
                    const bool test_is_interface_field =
                        field_registry_.get(test_field).scope == FieldScope::InterfaceFace;
                    const bool trial_is_interface_field =
                        field_registry_.get(trial_field).scope == FieldScope::InterfaceFace;

			            auto add_interface_mesh_couplings = [&](const svmp::InterfaceMesh& iface) {
			                for (std::size_t lf = 0; lf < iface.n_faces(); ++lf) {
		                    const auto local_face = static_cast<svmp::index_t>(lf);
		                    const GlobalIndex cell_minus = static_cast<GlobalIndex>(iface.volume_cell_minus(local_face));
		                    const GlobalIndex cell_plus = static_cast<GlobalIndex>(iface.volume_cell_plus(local_face));

                            iface_row_dofs_minus.clear();
                            iface_row_dofs_plus.clear();
                            iface_col_dofs_minus.clear();
                            iface_col_dofs_plus.clear();

                            if (test_is_interface_field) {
                                auto local_face_row = row_map.getCellDofs(static_cast<GlobalIndex>(lf));
                                iface_row_dofs_minus.resize(local_face_row.size());
                                for (std::size_t i = 0; i < local_face_row.size(); ++i) {
                                    iface_row_dofs_minus[i] = local_face_row[i] + row_offset;
                                }
                            } else {
                                if (cell_minus != INVALID_GLOBAL_INDEX) {
                                    auto minus_row_local = row_map.getCellDofs(cell_minus);
                                    iface_row_dofs_minus.resize(minus_row_local.size());
                                    for (std::size_t i = 0; i < minus_row_local.size(); ++i) {
                                        iface_row_dofs_minus[i] = minus_row_local[i] + row_offset;
                                    }
                                }
                                if (cell_plus != INVALID_GLOBAL_INDEX) {
                                    auto plus_row_local = row_map.getCellDofs(cell_plus);
                                    iface_row_dofs_plus.resize(plus_row_local.size());
                                    for (std::size_t i = 0; i < plus_row_local.size(); ++i) {
                                        iface_row_dofs_plus[i] = plus_row_local[i] + row_offset;
                                    }
                                }
                            }

                            if (trial_is_interface_field) {
                                auto local_face_col = col_map.getCellDofs(static_cast<GlobalIndex>(lf));
                                iface_col_dofs_minus.resize(local_face_col.size());
                                for (std::size_t j = 0; j < local_face_col.size(); ++j) {
                                    iface_col_dofs_minus[j] = local_face_col[j] + col_offset;
                                }
                            } else {
                                if (cell_minus != INVALID_GLOBAL_INDEX) {
                                    auto minus_col_local = col_map.getCellDofs(cell_minus);
                                    iface_col_dofs_minus.resize(minus_col_local.size());
                                    for (std::size_t j = 0; j < minus_col_local.size(); ++j) {
                                        iface_col_dofs_minus[j] = minus_col_local[j] + col_offset;
                                    }
                                }
                                if (cell_plus != INVALID_GLOBAL_INDEX) {
                                    auto plus_col_local = col_map.getCellDofs(cell_plus);
                                    iface_col_dofs_plus.resize(plus_col_local.size());
                                    for (std::size_t j = 0; j < plus_col_local.size(); ++j) {
                                        iface_col_dofs_plus[j] = plus_col_local[j] + col_offset;
                                    }
                                }
                            }

                            if (test_is_interface_field && trial_is_interface_field) {
                                add_element_couplings(iface_row_dofs_minus, iface_col_dofs_minus);
                            } else if (test_is_interface_field) {
                                if (!iface_col_dofs_minus.empty()) {
                                    add_element_couplings(iface_row_dofs_minus, iface_col_dofs_minus);
                                }
                                if (!iface_col_dofs_plus.empty()) {
                                    add_element_couplings(iface_row_dofs_minus, iface_col_dofs_plus);
                                }
                            } else if (trial_is_interface_field) {
                                if (!iface_row_dofs_minus.empty()) {
                                    add_element_couplings(iface_row_dofs_minus, iface_col_dofs_minus);
                                }
                                if (!iface_row_dofs_plus.empty()) {
                                    add_element_couplings(iface_row_dofs_plus, iface_col_dofs_minus);
                                }
                            } else {
                                if (cell_minus == INVALID_GLOBAL_INDEX || cell_plus == INVALID_GLOBAL_INDEX) {
                                    continue;
                                }
                                add_element_couplings(iface_row_dofs_minus, iface_col_dofs_minus);
                                add_element_couplings(iface_row_dofs_plus, iface_col_dofs_plus);
                                add_element_couplings(iface_row_dofs_minus, iface_col_dofs_plus);
                                add_element_couplings(iface_row_dofs_plus, iface_col_dofs_minus);
                            }
			                }
			            };

                        auto add_generated_cut_interface_couplings =
                            [&](int requested_marker) -> bool {
                            const auto* cut_context = cutIntegrationContext();
                            if (cut_context == nullptr) {
                                return false;
                            }
                            cut_context->assertAllLevelSetGeometrySnapshotsCurrent(
                                meshAccess());

                            auto add_for_marker = [&](int active_marker) -> bool {
                                if (!cut_context->hasGeneratedInterfaceMarker(active_marker)) {
                                    return false;
                                }
                                FE_THROW_IF(test_is_interface_field || trial_is_interface_field,
                                            InvalidStateException,
                                            "FESystem::setup: generated cut-interface sparsity supports parent-cell fields only");
                                bool added = false;
                                for (const auto* rule : cut_context->interfaceRulesForMarker(active_marker)) {
                                    if (rule == nullptr ||
                                        rule->kind != geometry::CutQuadratureKind::Interface) {
                                        continue;
                                    }
                                    const auto cell_id =
                                        static_cast<GlobalIndex>(rule->provenance.parent_entity);
                                    FE_THROW_IF(cell_id < 0 || cell_id >= n_cells_sparsity,
                                                InvalidStateException,
                                                "FESystem::setup: generated cut-interface parent cell is out of range");
                                    add_cell_couplings(cell_id,
                                                       row_map,
                                                       col_map,
                                                       row_offset,
                                                       col_offset);
                                    added = true;
                                }
                                return added;
                            };

                            if (requested_marker >= 0) {
                                return add_for_marker(requested_marker);
                            }

                            bool added_any = false;
                            for (const int active_marker : cut_context->generatedInterfaceMarkers()) {
                                added_any = add_for_marker(active_marker) || added_any;
                            }
                            return added_any;
                        };

                        auto add_conservative_parent_cell_interface_couplings = [&]() -> bool {
                            if (test_is_interface_field || trial_is_interface_field) {
                                return false;
                            }
                            auto add_sparse_cell = [&](GlobalIndex cell) {
                                add_cell_couplings(cell,
                                                   row_map,
                                                   col_map,
                                                   row_offset,
                                                   col_offset);
                            };
                            if (dist_pattern) {
                                meshAccess().forEachOwnedCell(add_sparse_cell);
                            } else {
                                for (GlobalIndex cell = 0; cell < n_cells_sparsity; ++cell) {
                                    add_sparse_cell(cell);
                                }
                            }
                            return true;
                        };

			            if (marker < 0) {
                            bool added_any = false;
			                for (const auto& kv : interface_meshes_) {
			                    if (!kv.second) continue;
			                    add_interface_mesh_couplings(*kv.second);
                                added_any = true;
			                }
                            added_any = add_generated_cut_interface_couplings(marker) || added_any;
                            if (!added_any) {
                                added_any = add_conservative_parent_cell_interface_couplings();
                            }
			                FE_THROW_IF(!added_any, InvalidStateException,
			                            "FESystem::setup: interface-face kernels registered for all markers, but no InterfaceMesh, generated cut-interface rules, or parent-cell fallback was available");
			            } else {
			                auto it = interface_meshes_.find(marker);
                            bool added = false;
                            if (it != interface_meshes_.end() && it->second) {
			                    add_interface_mesh_couplings(*it->second);
                                added = true;
                            }
                            added = add_generated_cut_interface_couplings(marker) || added;
                            if (!added) {
                                added = add_conservative_parent_cell_interface_couplings();
                            }
			                FE_THROW_IF(!added, InvalidStateException,
			                            "FESystem::setup: missing InterfaceMesh, generated cut-interface rules, or parent-cell fallback for interface marker " + std::to_string(marker));
			            }
			        }
#endif

	        // Global terms: allow kernels to conservatively augment sparsity.
	        for (const auto& kernel : def.global) {
	            if (kernel) {
	                FE_CHECK_NOT_NULL(pattern.get(), "FESystem::setup: serial sparsity pattern for global kernel");
	                kernel->addSparsityCouplings(*this, *pattern);
	            }
        }

        flush_remote_pattern_entries();

		        if (pattern && opts.sparsity_options.ensure_diagonal) {
		            pattern->ensureDiagonal();
		        }
	        if (pattern && opts.sparsity_options.ensure_non_empty_rows) {
	            pattern->ensureNonEmptyRows();
	        }
	        if (dist_pattern) {
	            if (opts.sparsity_options.ensure_diagonal) {
	                dist_pattern->ensureDiagonal();
	            }
	            if (opts.sparsity_options.ensure_non_empty_rows) {
	                dist_pattern->ensureNonEmptyRows();
	            }
	        }

        std::unique_ptr<sparsity::SparsityPattern> base_pattern;
        if (pattern) {
            base_pattern =
                std::make_unique<sparsity::SparsityPattern>(pattern->cloneFinalized());
        }
        std::unique_ptr<sparsity::DistributedSparsityPattern> base_dist_pattern;
        if (dist_pattern) {
            base_dist_pattern = std::make_unique<sparsity::DistributedSparsityPattern>(
                dist_pattern->cloneFinalized());
        }

		        if (opts.use_constraints_in_assembly && !affine_constraints_.empty()) {
		            if (pattern) {
		                auto query = std::make_shared<AffineConstraintsQuery>(affine_constraints_);
		                sparsity::ConstraintSparsityAugmenter augmenter(std::move(query));
		                augmenter.augment(*pattern, sparsity::AugmentationMode::EliminationFill);
		            }
		            if (dist_pattern) {
		                if (dist_mode == DistSparsityMode::NodalInterleaved) {
		                    FE_THROW_IF(!nodal_map.has_value(), InvalidStateException,
		                                "FESystem::setup: missing nodal mapping for constraint sparsity augmentation");
		                    auto dist_query = std::make_shared<PermutedAffineConstraintsQuery>(
		                        affine_constraints_,
		                        std::span<const GlobalIndex>(nodal_map->fe_to_fs),
		                        std::span<const GlobalIndex>(nodal_map->fs_to_fe));
		                    sparsity::ConstraintSparsityAugmenter dist_augmenter(std::move(dist_query));
		                    dist_augmenter.augment(*dist_pattern, sparsity::AugmentationMode::EliminationFill);
		                } else {
		                    auto dist_query = std::make_shared<AffineConstraintsQuery>(affine_constraints_);
		                    sparsity::ConstraintSparsityAugmenter dist_augmenter(std::move(dist_query));
		                    dist_augmenter.augment(*dist_pattern, sparsity::AugmentationMode::EliminationFill);
		                }
		            }
		        }
#if FE_HAS_MPI
		        if (opts.use_constraints_in_assembly && dist_pattern) {
		            // Collective: a master row owned by another rank than its
		            // slave row receives that row's fill. Constraint sets are
		            // rank-local, so every rank takes part.
		            std::shared_ptr<sparsity::IConstraintQuery> fill_query;
		            if (dist_mode == DistSparsityMode::NodalInterleaved) {
		                FE_THROW_IF(!nodal_map.has_value(), InvalidStateException,
		                            "FESystem::setup: missing nodal mapping for constraint sparsity augmentation");
		                fill_query = std::make_shared<PermutedAffineConstraintsQuery>(
		                    affine_constraints_,
		                    std::span<const GlobalIndex>(nodal_map->fe_to_fs),
		                    std::span<const GlobalIndex>(nodal_map->fs_to_fe));
		            } else {
		                fill_query = std::make_shared<AffineConstraintsQuery>(affine_constraints_);
		            }
		            sparsity::ConstraintSparsityAugmenter fill_augmenter(std::move(fill_query));
		            fill_augmenter.exchangeOffRankSlaveRowFill(*dist_pattern, activeMpiCommunicator());
		        }
#endif

	        if (pattern && opts.sparsity_options.ensure_diagonal) {
	            pattern->ensureDiagonal();
	        }
	        if (pattern && opts.sparsity_options.ensure_non_empty_rows) {
	            pattern->ensureNonEmptyRows();
	        }
	        if (dist_pattern) {
	            if (opts.sparsity_options.ensure_diagonal) {
	                dist_pattern->ensureDiagonal();
	            }
	            if (opts.sparsity_options.ensure_non_empty_rows) {
	                dist_pattern->ensureNonEmptyRows();
	            }
	        }

        const sparsity::SparsityPattern* full_pattern = nullptr;
        if (pattern) {
            pattern->finalize();
            full_pattern = pattern.get();
        }
        const auto* base_full_pattern = base_pattern.get();

        auto set_distributed_ghost_rows =
            [&](sparsity::DistributedSparsityPattern& target,
                const sparsity::SparsityPattern* row_pattern) {
                // Store optional ghost-row sparsity using the locally relevant
                // (owned+ghost) overlap. This is required by overlap-style MPI
                // backends (e.g. FSILS) so all column nodes referenced by
                // owned rows are present locally.
                if (dist_mode == DistSparsityMode::NodalInterleaved) {
                    FE_THROW_IF(!nodal_map.has_value(), InvalidStateException,
                                "FESystem::setup: missing nodal mapping for ghost-row sparsity storage");
                    const auto& nodal = *nodal_map;
                    const int dof = nodal.dof_per_node;

                    std::vector<int> ghost_nodes_closed = nodal.ghost_nodes;
                    for (const auto col_fs : target.getGhostColMap()) {
                        if (col_fs < 0 || col_fs >= n_total_dofs) {
                            continue;
                        }
                        const int node = static_cast<int>(col_fs / dof);
                        if (node < 0 || static_cast<GlobalIndex>(node) >= nodal.n_nodes) {
                            continue;
                        }
                        const GlobalIndex first_dof =
                            static_cast<GlobalIndex>(node) * static_cast<GlobalIndex>(dof);
                        if (owned_range.contains(first_dof)) {
                            continue;
                        }
                        ghost_nodes_closed.push_back(node);
                    }
                    std::sort(ghost_nodes_closed.begin(), ghost_nodes_closed.end());
                    ghost_nodes_closed.erase(std::unique(ghost_nodes_closed.begin(), ghost_nodes_closed.end()),
                                             ghost_nodes_closed.end());

                    std::vector<unsigned char> ghost_node_in_overlap(
                        static_cast<std::size_t>(std::max<GlobalIndex>(0, nodal.n_nodes)), 0u);
                    for (const int node : ghost_nodes_closed) {
                        if (node >= 0 && static_cast<GlobalIndex>(node) < nodal.n_nodes) {
                            ghost_node_in_overlap[static_cast<std::size_t>(node)] = 1u;
                        }
                    }

                    auto col_is_in_overlap = [&](GlobalIndex col_fs) {
                        if (col_fs < 0 || col_fs >= n_total_dofs) {
                            return false;
                        }
                        const auto node = static_cast<GlobalIndex>(col_fs / dof);
                        if (node < 0 || static_cast<std::size_t>(node) >= ghost_node_in_overlap.size()) {
                            return false;
                        }
                        return nodal.isRelevantDof(col_fs) ||
                               ghost_node_in_overlap[static_cast<std::size_t>(node)] != 0u;
                    };

                    std::vector<GlobalIndex> ghost_row_map;
                    ghost_row_map.reserve(ghost_nodes_closed.size() *
                                          static_cast<std::size_t>(std::max(1, dof)));
                    for (const int node : ghost_nodes_closed) {
                        for (int c = 0; c < dof; ++c) {
                            ghost_row_map.push_back(static_cast<GlobalIndex>(node) * dof + c);
                        }
                    }

                    if (!ghost_row_map.empty()) {
                        std::vector<GlobalIndex> ghost_row_ptr;
                        std::vector<GlobalIndex> ghost_row_cols_flat;
                        ghost_row_ptr.reserve(ghost_row_map.size() + 1);
                        ghost_row_ptr.push_back(0);

                        for (const auto row_fs : ghost_row_map) {
                            std::vector<GlobalIndex> cols_vec;
                            cols_vec.reserve(32);

                            if (row_pattern != nullptr && row_fs >= 0 && row_fs < n_total_dofs &&
                                static_cast<std::size_t>(row_fs) < nodal.fs_to_fe.size()) {
                                const auto row_fe = nodal.fs_to_fe[static_cast<std::size_t>(row_fs)];
                                if (row_fe >= 0 && row_fe < n_total_dofs) {
                                    const auto cols_fe = row_pattern->getRowSpan(row_fe);
                                    for (const auto col_fe : cols_fe) {
                                        const auto col_fs = nodal.mapFeToFs(col_fe);
                                        if (col_fs == INVALID_GLOBAL_INDEX) {
                                            continue;
                                        }
                                        if (col_is_in_overlap(col_fs)) {
                                            cols_vec.push_back(col_fs);
                                        }
                                    }
                                }
                            } else {
                                const auto it_cols = ghost_row_cols.find(row_fs);
                                if (it_cols != ghost_row_cols.end()) {
                                    for (const auto col_fs : it_cols->second) {
                                        if (col_is_in_overlap(col_fs)) {
                                            cols_vec.push_back(col_fs);
                                        }
                                    }
                                }
                            }

                            cols_vec.push_back(row_fs);
                            cols_vec.erase(std::remove_if(cols_vec.begin(),
                                                          cols_vec.end(),
                                                          [&](GlobalIndex col) {
                                                              return !col_is_in_overlap(col);
                                                          }),
                                           cols_vec.end());
                            std::sort(cols_vec.begin(), cols_vec.end());
                            cols_vec.erase(std::unique(cols_vec.begin(), cols_vec.end()), cols_vec.end());

                            ghost_row_cols_flat.insert(ghost_row_cols_flat.end(), cols_vec.begin(), cols_vec.end());
                            ghost_row_ptr.push_back(static_cast<GlobalIndex>(ghost_row_cols_flat.size()));
                        }

                        target.setGhostRows(std::move(ghost_row_map),
                                            std::move(ghost_row_ptr),
                                            std::move(ghost_row_cols_flat));
                    } else {
                        target.clearGhostRows();
                    }
                } else {
                    auto ghost_rows_all = ghost_set.toVector();
                    std::vector<GlobalIndex> ghost_row_map;
                    ghost_row_map.reserve(ghost_rows_all.size());
                    for (const auto row : ghost_rows_all) {
                        if (row < 0 || row >= n_total_dofs) {
                            continue;
                        }
                        if (owned_range.contains(row)) {
                            continue;
                        }
                        ghost_row_map.push_back(row);
                    }

                    if (!ghost_row_map.empty()) {
                        std::vector<GlobalIndex> ghost_row_ptr;
                        std::vector<GlobalIndex> ghost_row_cols_flat;
                        ghost_row_ptr.reserve(ghost_row_map.size() + 1);
                        ghost_row_ptr.push_back(0);

                        for (const auto row : ghost_row_map) {
                            std::vector<GlobalIndex> cols_vec;
                            cols_vec.reserve(32);

                            if (row_pattern != nullptr && row >= 0 && row < n_total_dofs) {
                                const auto cols = row_pattern->getRowSpan(row);
                                for (const auto col : cols) {
                                    if (relevant_set.contains(col)) {
                                        cols_vec.push_back(col);
                                    }
                                }
                            } else {
                                const auto it_cols = ghost_row_cols.find(row);
                                if (it_cols != ghost_row_cols.end()) {
                                    for (const auto col : it_cols->second) {
                                        if (relevant_set.contains(col)) {
                                            cols_vec.push_back(col);
                                        }
                                    }
                                }
                            }

                            cols_vec.push_back(row);
                            cols_vec.erase(std::remove_if(cols_vec.begin(),
                                                          cols_vec.end(),
                                                          [&](GlobalIndex col) {
                                                              return (col < 0) ||
                                                                     (col >= n_total_dofs) ||
                                                                     !relevant_set.contains(col);
                                                          }),
                                           cols_vec.end());
                            std::sort(cols_vec.begin(), cols_vec.end());
                            cols_vec.erase(std::unique(cols_vec.begin(), cols_vec.end()), cols_vec.end());

                            ghost_row_cols_flat.insert(ghost_row_cols_flat.end(), cols_vec.begin(), cols_vec.end());
                            ghost_row_ptr.push_back(static_cast<GlobalIndex>(ghost_row_cols_flat.size()));
                        }

                        target.setGhostRows(std::move(ghost_row_map),
                                            std::move(ghost_row_ptr),
                                            std::move(ghost_row_cols_flat));
                    } else {
                        target.clearGhostRows();
                    }
                }
            };

        if (dist_pattern) {
            dist_pattern->finalize();
            set_distributed_ghost_rows(*dist_pattern, full_pattern);
        }
        if (base_dist_pattern) {
            set_distributed_ghost_rows(*base_dist_pattern, base_full_pattern);
        }

        {
            const auto master_lines = countMasterBearingConstraintLines(affine_constraints_);
            std::ostringstream oss;
            oss << "FESystem: sparsity setup"
                << " diagnostic=constraint_sparsity_setup"
                << " operator='" << tag << "'"
                << " master_bearing_lines=" << master_lines
                << " serial_base_nnz=" << (base_pattern ? base_pattern->getNnz() : 0)
                << " serial_active_nnz=" << (pattern ? pattern->getNnz() : 0)
                << " distributed_indexing="
                << (dist_pattern ? distributedDofIndexingName(dist_pattern->dofIndexing()) : "none")
                << " distributed_base_diag_nnz="
                << (base_dist_pattern ? base_dist_pattern->getDiagNnz() : 0)
                << " distributed_base_offdiag_nnz="
                << (base_dist_pattern ? base_dist_pattern->getOffdiagNnz() : 0)
                << " distributed_active_diag_nnz="
                << (dist_pattern ? dist_pattern->getDiagNnz() : 0)
                << " distributed_active_offdiag_nnz="
                << (dist_pattern ? dist_pattern->getOffdiagNnz() : 0);
            FE_LOG_INFO(oss.str());
        }

        if (!bordered_rows.empty()) {
            for (auto& row_cols : bordered_rows) {
                std::sort(row_cols.begin(), row_cols.end());
                row_cols.erase(std::unique(row_cols.begin(), row_cols.end()), row_cols.end());
            }
            bordered_global_row_columns_[tag] = std::move(bordered_rows);
        }
        if (base_pattern) {
            base_sparsity_by_op_.emplace(tag, std::move(base_pattern));
        }
        if (pattern && keep_active_serial_pattern) {
            sparsity_by_op_.emplace(tag, std::move(pattern));
        }
        if (base_dist_pattern) {
            base_distributed_sparsity_by_op_.emplace(tag, std::move(base_dist_pattern));
        }
        if (dist_pattern) {
            distributed_sparsity_by_op_.emplace(tag, std::move(dist_pattern));
        }
			    }

    // Persist a node-interleaved backend permutation for overlap backends (FSILS). This is needed
    // in MPI even when we used Natural indexing for distributed sparsity (owner-contiguous FE IDs).
    if (nodal_map.has_value() || backend_map.has_value()) {
        auto& map = nodal_map.has_value() ? *nodal_map : *backend_map;
        auto perm = std::make_shared<backends::DofPermutation>();
        perm->owner_rank.assign(map.fe_to_fs.size(), -1);
        if (map.dof_per_node > 0) {
            for (GlobalIndex backend_dof = 0;
                 backend_dof < static_cast<GlobalIndex>(perm->owner_rank.size());
                 ++backend_dof) {
                perm->owner_rank[static_cast<std::size_t>(backend_dof)] =
                    map.ownerRankForDof(backend_dof);
            }
        }
        perm->forward = std::move(map.fe_to_fs);
        perm->inverse = std::move(map.fs_to_fe);
        perm->node_key = std::move(map.node_key);
        perm->dof_per_node = map.dof_per_node;
        dof_permutation_ = std::move(perm);
    } else {
        dof_permutation_.reset();
    }

    // ---------------------------------------------------------------------
    // Per-cell material state storage (optional; for RequiredData::MaterialState)
    // ---------------------------------------------------------------------
    const auto requires_material_state_storage = [&]() {
        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);

            for (const auto& term : def.cells) {
                if (!term.kernel) continue;

                if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MonolithicCell) {
                    const auto* monolithic =
                        dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get());
                    FE_CHECK_NOT_NULL(monolithic, "FESystem::setup: monolithic cell kernel");
                    for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                        const auto& bs = monolithic->blockSpec(bi);
                        if (bs.fallback_kernel &&
                            assembly::hasFlag(bs.fallback_kernel->getRequiredData(),
                                              assembly::RequiredData::MaterialState)) {
                            return true;
                        }
                    }
                    continue;
                }

                if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MixedBlockSet) {
                    const auto* mixed =
                        dynamic_cast<const forms::MixedBlockKernelSet*>(term.kernel.get());
                    FE_CHECK_NOT_NULL(mixed, "FESystem::setup: mixed block cell kernel");
                    for (std::size_t bi = 0; bi < mixed->numBlocks(); ++bi) {
                        const auto& bs = mixed->blockSpec(bi);
                        if (bs.fallback_kernel &&
                            assembly::hasFlag(bs.fallback_kernel->getRequiredData(),
                                              assembly::RequiredData::MaterialState)) {
                            return true;
                        }
                    }
                    continue;
                }

                if (assembly::hasFlag(term.kernel->getRequiredData(),
                                      assembly::RequiredData::MaterialState)) {
                    return true;
                }
            }

            for (const auto& term : def.boundary) {
                if (term.kernel &&
                    assembly::hasFlag(term.kernel->getRequiredData(),
                                      assembly::RequiredData::MaterialState)) {
                    return true;
                }
            }
            for (const auto& term : def.interior) {
                if (term.kernel &&
                    assembly::hasFlag(term.kernel->getRequiredData(),
                                      assembly::RequiredData::MaterialState)) {
                    return true;
                }
            }
            for (const auto& term : def.interface_faces) {
                if (term.kernel &&
                    assembly::hasFlag(term.kernel->getRequiredData(),
                                      assembly::RequiredData::MaterialState)) {
                    return true;
                }
            }
        }
        return false;
    };

    // Material state on cut volumes is refused: assembly binds a cut rule's
    // state by its parent cell, so two rules of one kernel on one cell (the
    // two sides of a cut, or two markers) would share that cell's storage.
    for (const auto& tag : operator_registry_.list()) {
        const auto& def = operator_registry_.get(tag);
        for (const auto& term : def.cut_volumes) {
            FE_THROW_IF(term.kernel &&
                            assembly::hasFlag(term.kernel->getRequiredData(),
                                              assembly::RequiredData::MaterialState),
                        InvalidArgumentException,
                        "FESystem::setup: the cut-volume term of operator '" + tag + "' (marker " +
                            std::to_string(term.marker) + ", test field '" +
                            field_registry_.get(term.test_field).name +
                            "') keeps material state, which cut volumes do not support: the state is "
                            "stored per parent cell, so two cut rules of one cell would share it. Per-rule "
                            "storage, and what state means on a moving cut, are a later design decision.");
        }
    }

    material_state_provider_.reset();
    if (requires_material_state_storage()) {
        std::vector<GlobalIndex> boundary_faces;
        meshAccess().forEachBoundaryFace(/*marker=*/-1, [&](GlobalIndex face_id, GlobalIndex /*cell_id*/) {
            boundary_faces.push_back(face_id);
        });

        std::vector<GlobalIndex> interior_faces;
        meshAccess().forEachInteriorFace([&](GlobalIndex face_id, GlobalIndex /*cell_minus*/, GlobalIndex /*cell_plus*/) {
            interior_faces.push_back(face_id);
        });

        std::vector<std::uint64_t> generated_interface_ids;
        if (const auto* cut_context = cutIntegrationContext()) {
            cut_context->assertAllLevelSetGeometrySnapshotsCurrent(
                meshAccess());
            for (const auto& rule : cut_context->interfaceRules()) {
                if (rule.kind != geometry::CutQuadratureKind::Interface ||
                    rule.provenance.cut_topology_revision == 0u) {
                    continue;
                }
                generated_interface_ids.push_back(
                    rule.provenance.cut_topology_revision);
            }
            std::sort(generated_interface_ids.begin(),
                      generated_interface_ids.end());
            generated_interface_ids.erase(
                std::unique(generated_interface_ids.begin(),
                            generated_interface_ids.end()),
                generated_interface_ids.end());
        }

        auto provider = std::make_unique<MaterialStateProvider>(meshAccess().numCells(),
                                                                std::move(boundary_faces),
                                                                std::move(interior_faces),
                                                                std::move(generated_interface_ids));
        bool any = false;

        const auto register_cell_material_kernel =
            [&](const assembly::AssemblyKernel& kernel, FieldId test_field_id) {
                const auto spec = kernel.materialStateSpec();
                FE_THROW_IF(spec.bytes_per_qpt == 0u, InvalidArgumentException,
                            "FESystem::setup: kernel requests MaterialState but bytes_per_qpt == 0");

                const auto& test_field = field_registry_.get(test_field_id);
                FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::setup: test_field.space");
                const auto* rule_space = kernel.cellRuleSpace();
                const auto max_qpts = maxCellQuadraturePoints(
                    meshAccess(), rule_space != nullptr ? *rule_space : *test_field.space,
                    kernel.minimumCellQuadratureOrder());
                FE_THROW_IF(max_qpts <= 0, InvalidStateException,
                            "FESystem::setup: failed to determine max quadrature points for MaterialState allocation");

                provider->addKernel(kernel, spec, max_qpts);
                any = true;
            };

        const auto max_generated_interface_qpts =
            [&](int requested_marker) -> LocalIndex {
            const auto* cut_context = cutIntegrationContext();
            if (cut_context == nullptr) {
                return 0;
            }
            cut_context->assertAllLevelSetGeometrySnapshotsCurrent(
                meshAccess());
            LocalIndex max_qpts = 0;
            const auto consider_rule =
                [&](const geometry::CutQuadratureRule& rule) {
                if (rule.kind != geometry::CutQuadratureKind::Interface) {
                    return;
                }
                const int active_marker = rule.provenance.marker;
                if (requested_marker >= 0 &&
                    active_marker != requested_marker) {
                    return;
                }
                max_qpts = std::max(
                    max_qpts,
                    static_cast<LocalIndex>(rule.points.size()));
            };
            for (const auto& rule : cut_context->interfaceRules()) {
                consider_rule(rule);
            }
            return max_qpts;
        };

        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);

            for (const auto& term : def.cells) {
                if (!term.kernel) continue;

                if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MonolithicCell) {
                    const auto* monolithic =
                        dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get());
                    FE_CHECK_NOT_NULL(monolithic, "FESystem::setup: monolithic cell kernel");
                    for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                        const auto& bs = monolithic->blockSpec(bi);
                        if (!bs.fallback_kernel) {
                            continue;
                        }
                        const auto required = bs.fallback_kernel->getRequiredData();
                        if (!assembly::hasFlag(required, assembly::RequiredData::MaterialState)) {
                            continue;
                        }
                        register_cell_material_kernel(*bs.fallback_kernel, bs.test_field);
                    }
                    continue;
                }

                if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MixedBlockSet) {
                    const auto* mixed =
                        dynamic_cast<const forms::MixedBlockKernelSet*>(term.kernel.get());
                    FE_CHECK_NOT_NULL(mixed, "FESystem::setup: mixed block cell kernel");
                    for (std::size_t bi = 0; bi < mixed->numBlocks(); ++bi) {
                        const auto& bs = mixed->blockSpec(bi);
                        if (!bs.fallback_kernel) {
                            continue;
                        }
                        const auto required = bs.fallback_kernel->getRequiredData();
                        if (!assembly::hasFlag(required, assembly::RequiredData::MaterialState)) {
                            continue;
                        }
                        register_cell_material_kernel(*bs.fallback_kernel, bs.test_field);
                    }
                    continue;
                }

                const auto required = term.kernel->getRequiredData();
                if (!assembly::hasFlag(required, assembly::RequiredData::MaterialState)) {
                    continue;
                }

                register_cell_material_kernel(*term.kernel, term.test_field);
            }

            for (const auto& term : def.boundary) {
                if (!term.kernel) continue;
                const auto required = term.kernel->getRequiredData();
                if (!assembly::hasFlag(required, assembly::RequiredData::MaterialState)) {
                    continue;
                }

                const auto spec = term.kernel->materialStateSpec();
                FE_THROW_IF(spec.bytes_per_qpt == 0u, InvalidArgumentException,
                            "FESystem::setup: kernel requests MaterialState but bytes_per_qpt == 0 (boundary)");

                const auto& test_field = field_registry_.get(term.test_field);
                const auto& trial_field = field_registry_.get(term.trial_field);
                FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::setup: boundary test_field.space");
                FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::setup: boundary trial_field.space");

                const auto max_qpts = maxBoundaryFaceQuadraturePoints(meshAccess(), *test_field.space, *trial_field.space);
                if (max_qpts > 0) {
                    provider->addKernel(*term.kernel, spec,
                                        /*max_cell_qpts=*/0,
                                        /*max_boundary_face_qpts=*/max_qpts,
                                        /*max_interior_face_qpts=*/0);
                    any = true;
                }
            }
            for (const auto& term : def.interior) {
                if (!term.kernel) continue;
                const auto required = term.kernel->getRequiredData();
                if (!assembly::hasFlag(required, assembly::RequiredData::MaterialState)) {
                    continue;
                }

                const auto spec = term.kernel->materialStateSpec();
                FE_THROW_IF(spec.bytes_per_qpt == 0u, InvalidArgumentException,
                            "FESystem::setup: kernel requests MaterialState but bytes_per_qpt == 0 (interior)");

                const auto& test_field = field_registry_.get(term.test_field);
                const auto& trial_field = field_registry_.get(term.trial_field);
                FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::setup: interior test_field.space");
                FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::setup: interior trial_field.space");

                const auto max_qpts = maxInteriorFaceQuadraturePoints(meshAccess(), *test_field.space, *trial_field.space);
                if (max_qpts > 0) {
                    provider->addKernel(*term.kernel, spec,
                                        /*max_cell_qpts=*/0,
                                        /*max_boundary_face_qpts=*/0,
                                        /*max_interior_face_qpts=*/max_qpts);
                    any = true;
                }
            }
            for (const auto& term : def.interface_faces) {
                if (!term.kernel) continue;
                const auto required = term.kernel->getRequiredData();
                if (!assembly::hasFlag(required, assembly::RequiredData::MaterialState)) {
                    continue;
                }

                const auto spec = term.kernel->materialStateSpec();
                FE_THROW_IF(spec.bytes_per_qpt == 0u, InvalidArgumentException,
                            "FESystem::setup: kernel requests MaterialState but bytes_per_qpt == 0 (interface)");

                const auto generated_max_qpts =
                    max_generated_interface_qpts(term.marker);
                if (generated_max_qpts > 0) {
                    provider->addKernel(*term.kernel, spec,
                                        /*max_cell_qpts=*/0,
                                        /*max_boundary_face_qpts=*/0,
                                        /*max_interior_face_qpts=*/0,
                                        /*max_generated_interface_qpts=*/generated_max_qpts);
                    any = true;
                }
            }
        }

        if (any) {
            material_state_provider_ = std::move(provider);
        }
    }

    // ---------------------------------------------------------------------
    // Global-kernel persistent state storage (optional; for GlobalStateSpec)
    // ---------------------------------------------------------------------
    const auto requires_global_kernel_state_storage = [&]() {
        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);
            for (const auto& kernel : def.global) {
                if (kernel && !kernel->globalStateSpec().empty()) {
                    return true;
                }
            }
        }
        return false;
    };

    global_kernel_state_provider_.reset();
    if (requires_global_kernel_state_storage()) {
        std::vector<GlobalIndex> boundary_faces;
        meshAccess().forEachBoundaryFace(/*marker=*/-1, [&](GlobalIndex face_id, GlobalIndex /*cell_id*/) {
            boundary_faces.push_back(face_id);
        });

        std::vector<GlobalIndex> interior_faces;
        meshAccess().forEachInteriorFace([&](GlobalIndex face_id, GlobalIndex /*cell_minus*/, GlobalIndex /*cell_plus*/) {
            interior_faces.push_back(face_id);
        });

        auto provider = std::make_unique<GlobalKernelStateProvider>(meshAccess().numCells(),
                                                                    std::move(boundary_faces),
                                                                    std::move(interior_faces));

        bool any = false;
        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);
            for (const auto& kernel : def.global) {
                if (!kernel) continue;
                const auto spec = kernel->globalStateSpec();
                if (spec.empty()) continue;

                provider->addKernel(*kernel, spec);
                any = true;
            }
        }

        if (any) {
            global_kernel_state_provider_ = std::move(provider);
        }
    }

    // ---------------------------------------------------------------------
    // Parameter requirements (optional)
    // ---------------------------------------------------------------------
    parameter_registry_.clear();
    {
        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);

            for (const auto& term : def.cells) {
                if (!term.kernel) continue;
                parameter_registry_.addAll(term.kernel->parameterSpecs(), term.kernel->name());
            }
            for (const auto& term : def.boundary) {
                if (!term.kernel) continue;
                parameter_registry_.addAll(term.kernel->parameterSpecs(), term.kernel->name());
            }
            for (const auto& term : def.interior) {
                if (!term.kernel) continue;
                parameter_registry_.addAll(term.kernel->parameterSpecs(), term.kernel->name());
            }
            for (const auto& term : def.interface_faces) {
                if (!term.kernel) continue;
                parameter_registry_.addAll(term.kernel->parameterSpecs(), term.kernel->name());
            }
            for (const auto& term : def.cut_volumes) {
                if (!term.kernel) continue;
                parameter_registry_.addAll(term.kernel->parameterSpecs(), term.kernel->name());
            }
            for (const auto& kernel : def.global) {
                if (!kernel) continue;
                parameter_registry_.addAll(kernel->parameterSpecs(), kernel->name());
            }
        }

        // The time functions of the system give their parameters f(state.time).
        for (const auto& declaration : timeFunctions(*this)) {
            parameter_registry_.addTimeFunction(declaration.name, declaration.function, "timeFunction");
        }
	    }

    // ---------------------------------------------------------------------
    // Resolve FE/Forms constitutive calls for JIT-fast mode (setup-time)
    // ---------------------------------------------------------------------
    {
        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);

            for (const auto& term : def.cells) {
                if (term.kernel) {
                    term.kernel->resolveInlinableConstitutives();
                }
            }
            for (const auto& term : def.boundary) {
                if (term.kernel) {
                    term.kernel->resolveInlinableConstitutives();
                }
            }
            for (const auto& term : def.interior) {
                if (term.kernel) {
                    term.kernel->resolveInlinableConstitutives();
                }
            }
            for (const auto& term : def.interface_faces) {
                if (term.kernel) {
                    term.kernel->resolveInlinableConstitutives();
                }
            }
            for (const auto& term : def.cut_volumes) {
                if (term.kernel) {
                    term.kernel->resolveInlinableConstitutives();
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Resolve FE/Forms ParameterSymbol -> ParameterRef(slot) (setup-time)
    // ---------------------------------------------------------------------
    {
        const auto slot_of_real_param = [&](std::string_view key) -> std::optional<std::uint32_t> {
            return parameter_registry_.kernelSlotOf(key);
        };

        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);

            for (const auto& term : def.cells) {
                if (term.kernel) {
                    term.kernel->resolveParameterSlots(slot_of_real_param);
                }
            }
            for (const auto& term : def.boundary) {
                if (term.kernel) {
                    term.kernel->resolveParameterSlots(slot_of_real_param);
                }
            }
            for (const auto& term : def.interior) {
                if (term.kernel) {
                    term.kernel->resolveParameterSlots(slot_of_real_param);
                }
            }
            for (const auto& term : def.interface_faces) {
                if (term.kernel) {
                    term.kernel->resolveParameterSlots(slot_of_real_param);
                }
            }
            for (const auto& term : def.cut_volumes) {
                if (term.kernel) {
                    term.kernel->resolveParameterSlots(slot_of_real_param);
                }
            }
        }

	    }

    // ---------------------------------------------------------------------
    // Assembler configuration
    // ---------------------------------------------------------------------
    assembly::FormCharacteristics form_chars{};
    {
        for (const auto& tag : operator_registry_.list()) {
            const auto& def = operator_registry_.get(tag);

            form_chars.has_cell_terms = form_chars.has_cell_terms ||
                                        !def.cells.empty() ||
                                        !def.cut_volumes.empty();
            form_chars.has_boundary_terms = form_chars.has_boundary_terms || !def.boundary.empty();
            form_chars.has_interior_face_terms = form_chars.has_interior_face_terms || !def.interior.empty();
            form_chars.has_interface_face_terms = form_chars.has_interface_face_terms || !def.interface_faces.empty();
            form_chars.has_global_terms = form_chars.has_global_terms || !def.global.empty();

            const auto mergeKernelMeta = [&](const std::shared_ptr<assembly::AssemblyKernel>& k) {
                if (!k) return;
                form_chars.required_data |= k->getRequiredData();
                form_chars.max_time_derivative_order =
                    std::max(form_chars.max_time_derivative_order, k->maxTemporalDerivativeOrder());
                form_chars.has_explicit_time_dependency =
                    form_chars.has_explicit_time_dependency || k->hasExplicitTimeDependency();
                form_chars.has_field_requirements = form_chars.has_field_requirements || !k->fieldRequirements().empty();
                form_chars.has_parameter_specs = form_chars.has_parameter_specs || !k->parameterSpecs().empty();
            };

            for (const auto& term : def.cells) {
                mergeKernelMeta(term.kernel);
            }
            for (const auto& term : def.boundary) {
                mergeKernelMeta(term.kernel);
            }
            for (const auto& term : def.interior) {
                mergeKernelMeta(term.kernel);
            }
            for (const auto& term : def.interface_faces) {
                mergeKernelMeta(term.kernel);
            }
            for (const auto& term : def.cut_volumes) {
                mergeKernelMeta(term.kernel);
            }
            for (const auto& k : def.global) {
                if (!k) continue;
                form_chars.has_parameter_specs = form_chars.has_parameter_specs || !k->parameterSpecs().empty();
            }
        }
    }

    auto assembly_options = opts.assembly_options;
    const auto ghost_policy_override = assemblyGhostPolicyOverrideFromEnv();
    if (ghost_policy_override.has_value()) {
        assembly_options.ghost_policy = *ghost_policy_override;
    }
    if (opts.use_backend_row_ownership_for_assembly &&
        dof_permutation_ != nullptr &&
        !dof_permutation_->empty() &&
        !dof_permutation_->owner_rank.empty()) {
        auto perm = dof_permutation_;
        const auto* default_owner_map = &dof_handler_.getDofMap();
        assembly_options.row_owner_rank =
            [perm = std::move(perm), default_owner_map](GlobalIndex fe_dof) -> int {
                if (fe_dof < 0 ||
                    static_cast<std::size_t>(fe_dof) >= perm->forward.size()) {
                    return default_owner_map ? default_owner_map->getDofOwner(fe_dof) : 0;
                }
                const GlobalIndex backend_dof = perm->forward[static_cast<std::size_t>(fe_dof)];
                if (backend_dof < 0 ||
                    static_cast<std::size_t>(backend_dof) >= perm->owner_rank.size()) {
                    return default_owner_map ? default_owner_map->getDofOwner(fe_dof) : 0;
                }
                const int owner = perm->owner_rank[static_cast<std::size_t>(backend_dof)];
                return owner >= 0 ? owner
                                  : (default_owner_map ? default_owner_map->getDofOwner(fe_dof) : 0);
            };
        if (!ghost_policy_override.has_value()) {
            // Backend row ownership defines the target owner of each FE row,
            // but numeric element assembly still has to route off-owner rows
            // from owned cells to those owners. ReverseScatter traverses owned
            // cells only and sends off-owner rows, matching the distributed
            // sparsity construction above without double-counting ghost cells.
            assembly_options.ghost_policy = assembly::GhostPolicy::ReverseScatter;
        }
    }

    assembly::SystemCharacteristics sys_chars{};
    sys_chars.num_fields = field_registry_.size();
    sys_chars.num_cells = meshAccess().numCells();
    sys_chars.dimension = meshAccess().dimension();
    sys_chars.num_dofs_total = dof_handler_.getDofMap().getNumDofs();
    sys_chars.max_dofs_per_cell = dof_handler_.getDofMap().getMaxDofsPerCell();

    for (const auto& rec : field_registry_.records()) {
        if (!rec.space) continue;
        sys_chars.max_polynomial_order = std::max(sys_chars.max_polynomial_order, rec.space->polynomial_order());
    }

    // Resolve thread count for reporting/heuristics (0 means "auto").
    sys_chars.num_threads = assembly_options.num_threads;
    if (sys_chars.num_threads <= 0) {
        const auto hw = std::max(1u, std::thread::hardware_concurrency());
        sys_chars.num_threads = static_cast<int>(hw);
    }

    sys_chars.mpi_world_size = activeCollectiveCommunicator(dof_handler_).size();

    if (hasGlobalFieldRecords(field_registry_)) {
        validateGlobalFieldAssembly(assembly_options, opts.assembler_name, sys_chars.mpi_world_size);
    }

    assembler_selection_report_.clear();
    assembler_ = assembly::createAssembler(assembly_options, opts.assembler_name,
                                           form_chars, sys_chars, &assembler_selection_report_);
    FE_CHECK_NOT_NULL(assembler_.get(), "FESystem::setup: assembler");
    assembler_->setDofHandler(dof_handler_);
    use_constraints_in_assembly_ = opts.use_constraints_in_assembly;
    use_backend_row_ownership_for_assembly_ =
        opts.use_backend_row_ownership_for_assembly;

    if (opts.use_constraints_in_assembly) {
        assembler_->setConstraints(&affine_constraints_);
    } else {
        assembler_->setConstraints(nullptr);
    }

    assembler_->setMaterialStateProvider(material_state_provider_.get());
    assembler_->setOptions(assembly_options);
    assembler_->initialize();
    buildCellLocalCondensations_();

    // ---------------------------------------------------------------------
    // Optional: Auto-register matrix-free operators (explicit opt-in)
    // ---------------------------------------------------------------------
    if (opts.auto_register_matrix_free) {
        FE_CHECK_NOT_NULL(operator_backends_.get(), "FESystem::setup: operator_backends");
        FE_THROW_IF(field_registry_.size() != 1u, NotImplementedException,
                    "FESystem::setup: auto_register_matrix_free currently requires a single-field system");

        std::size_t registered = 0;
        for (const auto& tag : operator_registry_.list()) {
            if (operator_backends_->hasMatrixFree(tag)) {
                continue; // Respect explicit user registration.
            }

            const auto& def = operator_registry_.get(tag);
            if (def.cells.empty()) continue;
            if (!def.boundary.empty() || !def.interior.empty() || !def.global.empty()) {
                continue; // Cell-only operators only (initial conservative scope).
            }

            // Build a (possibly composite) cell kernel for this operator.
            std::shared_ptr<assembly::AssemblyKernel> kernel_to_wrap;
            if (def.cells.size() == 1u) {
                kernel_to_wrap = def.cells.front().kernel;
            } else {
                auto composite = std::make_shared<assembly::CompositeKernel>();
                for (const auto& term : def.cells) {
                    if (!term.kernel) continue;
                    composite->addKernel(term.kernel);
                }
                kernel_to_wrap = std::move(composite);
            }

            if (!kernel_to_wrap) continue;

            // Conservative eligibility: linear, steady, cell-only.
            const auto required = kernel_to_wrap->getRequiredData();
            if (assembly::hasFlag(required, assembly::RequiredData::SolutionCoefficients) ||
                assembly::hasFlag(required, assembly::RequiredData::SolutionValues) ||
                assembly::hasFlag(required, assembly::RequiredData::SolutionGradients) ||
                assembly::hasFlag(required, assembly::RequiredData::SolutionHessians) ||
                assembly::hasFlag(required, assembly::RequiredData::SolutionLaplacians) ||
                assembly::hasFlag(required, assembly::RequiredData::MaterialState) ||
                kernel_to_wrap->hasExplicitTimeDependency() ||
                kernel_to_wrap->maxTemporalDerivativeOrder() > 0) {
                continue;
            }

            auto mf_unique = assembly::wrapAsMatrixFreeKernel(kernel_to_wrap);
            std::shared_ptr<assembly::IMatrixFreeKernel> mf_kernel = std::move(mf_unique);
            operator_backends_->registerMatrixFree(tag, std::move(mf_kernel));
            ++registered;
        }

        if (registered > 0u) {
            if (!assembler_selection_report_.empty()) {
                assembler_selection_report_.append("\n");
            }
            assembler_selection_report_.append("Auto-registered matrix-free operators: ");
            assembler_selection_report_.append(std::to_string(registered));
        }
    }

    // ---------------------------------------------------------------------
    // Setup-time JIT priming for cell kernels.
    //
    // Generic residual/tangent kernels are compiled on first use, and the
    // size-specialized cell variants are normally compiled on the first batch
    // that reaches a given (n_qpts, n_test_dofs, n_trial_dofs) signature.
    // Prime those variants here so the transient loop does not pay that cold
    // compile cost on its first nonlinear assemblies.
    // ---------------------------------------------------------------------
    {
        std::vector<std::pair<ElementType, GlobalIndex>> cell_exemplars;
        const auto collect_cell_exemplar = [&](GlobalIndex cell_id) {
            const auto cell_type = meshAccess().getCellType(cell_id);
            const auto it = std::find_if(
                cell_exemplars.begin(), cell_exemplars.end(),
                [&](const auto& entry) { return entry.first == cell_type; });
            if (it == cell_exemplars.end()) {
                cell_exemplars.emplace_back(cell_type, cell_id);
            }
        };

        meshAccess().forEachOwnedCell(collect_cell_exemplar);
        if (cell_exemplars.empty()) {
            meshAccess().forEachCell(collect_cell_exemplar);
        }

        std::vector<std::tuple<int, ElementType, ElementType, GlobalIndex, GlobalIndex>> boundary_exemplars;
        meshAccess().forEachBoundaryFace(/*marker=*/-1, [&](GlobalIndex face_id, GlobalIndex cell_id) {
            const int marker = meshAccess().getBoundaryFaceMarker(face_id);
            if (marker < 0) {
                return;
            }

            const auto cell_type = meshAccess().getCellType(cell_id);
            const auto face_type = faceTypeForFace(meshAccess(), face_id, cell_id);
            const auto it = std::find_if(
                boundary_exemplars.begin(), boundary_exemplars.end(),
                [&](const auto& exemplar) {
                    return std::get<0>(exemplar) == marker &&
                           std::get<1>(exemplar) == cell_type &&
                           std::get<2>(exemplar) == face_type;
                });
            if (it == boundary_exemplars.end()) {
                boundary_exemplars.emplace_back(marker, cell_type, face_type, face_id, cell_id);
            }
        });

        auto resolve_boundary_quadrature =
            [&](const spaces::FunctionSpace& test_space,
                const spaces::FunctionSpace& trial_space,
                GlobalIndex face_id,
                GlobalIndex cell_id) {
                const auto cell_type = meshAccess().getCellType(cell_id);
                const auto& test_element = test_space.getElement(cell_type, cell_id);
                const auto& trial_element = trial_space.getElement(cell_type, cell_id);

                const int quad_order = quadrature::QuadratureFactory::recommended_order(
                    std::max(test_element.polynomial_order(), trial_element.polynomial_order()), false);

                const auto face_type = faceTypeForFace(meshAccess(), face_id, cell_id);
                return quadrature::QuadratureFactory::create(face_type, quad_order);
            };

        auto build_cell_hints =
            [&](const spaces::FunctionSpace& qpt_space,
                const spaces::FunctionSpace& test_space,
                const spaces::FunctionSpace& trial_space,
                const forms::JITBasisBakeOptions* bake_options, int minimum_order) {
                auto mix_double = [](std::uint64_t& h, double value) {
                    std::uint64_t bits = 0;
                    static_assert(sizeof(bits) == sizeof(value));
                    std::memcpy(&bits, &value, sizeof(bits));
                    forms::jit::mixCacheKey(h, bits);
                };

                auto build_baked_side =
                    [&](const spaces::FunctionSpace& space,
                        const elements::Element& element,
                        const quadrature::QuadratureRule& quad_rule,
                        GlobalIndex cell_id,
                        const forms::JITBasisBakeOptions& opt) {
                    forms::jit::JITBakedBasisSide side;
                    const auto& basis = element.basis();
                    if (basis.is_vector_valued()) {
                        return side;
                    }

                    const auto n_qpts = quad_rule.num_points();
                    const auto n_space_dofs = space.dofs_per_element(cell_id);
                    const auto n_basis_dofs = basis.size();
                    if (n_qpts == 0u || n_space_dofs == 0u || n_basis_dofs == 0u) {
                        return side;
                    }
                    if (n_qpts > opt.max_baked_qpts ||
                        n_space_dofs > opt.max_baked_dofs ||
                        n_qpts * n_space_dofs > opt.max_baked_entries) {
                        return side;
                    }
                    if (n_space_dofs != n_basis_dofs) {
                        const bool product_scalar =
                            space.space_type() == spaces::SpaceType::Product &&
                            n_space_dofs % n_basis_dofs == 0u;
                        if (!product_scalar) {
                            return side;
                        }
                    }

                    const auto& entry =
                        basis::BasisCache::instance().get_or_compute(basis, quad_rule,
                                                                      /*gradients=*/true,
                                                                      /*hessians=*/true);
                    if (entry.num_qpts != n_qpts || entry.num_dofs != n_basis_dofs) {
                        return side;
                    }

                    side.enabled = true;
                    side.scalar_basis = true;
                    side.n_qpts = static_cast<std::uint32_t>(n_qpts);
                    side.n_dofs = static_cast<std::uint32_t>(n_space_dofs);
                    side.basis_hash = forms::jit::hashStringForCacheKey(basis.cache_identity());
                    side.quadrature_hash = forms::jit::hashStringForCacheKey(quad_rule.cache_identity());

                    side.scalar_values_qmajor.resize(n_qpts * n_space_dofs);
                    side.ref_gradients_qmajor.resize(n_qpts * n_space_dofs * 3u);
                    side.ref_hessians_qmajor.resize(n_qpts * n_space_dofs * 9u);

                    for (std::size_t q = 0; q < n_qpts; ++q) {
                        for (std::size_t dof = 0; dof < n_space_dofs; ++dof) {
                            const std::size_t scalar_dof = dof % n_basis_dofs;
                            const std::size_t qmajor = q * n_space_dofs + dof;
                            side.scalar_values_qmajor[qmajor] = entry.scalarValue(scalar_dof, q);

                            for (std::size_t d = 0; d < 3u; ++d) {
                                side.ref_gradients_qmajor[qmajor * 3u + d] =
                                    entry.gradientValue(scalar_dof, d, q);
                            }

                            for (std::size_t r = 0; r < 3u; ++r) {
                                for (std::size_t c = 0; c < 3u; ++c) {
                                    side.ref_hessians_qmajor[qmajor * 9u + r * 3u + c] =
                                        entry.hessianValue(scalar_dof, r, c, q);
                                }
                            }
                        }
                    }

                    side.ref_gradients_qp_constant = true;
                    for (std::size_t q = 1; q < n_qpts && side.ref_gradients_qp_constant; ++q) {
                        for (std::size_t dof = 0; dof < n_space_dofs && side.ref_gradients_qp_constant; ++dof) {
                            for (std::size_t d = 0; d < 3u; ++d) {
                                const double first = side.ref_gradients_qmajor[dof * 3u + d];
                                const double current =
                                    side.ref_gradients_qmajor[(q * n_space_dofs + dof) * 3u + d];
                                if (current != first) {
                                    side.ref_gradients_qp_constant = false;
                                    break;
                                }
                            }
                        }
                    }

                    std::uint64_t h = forms::jit::kCacheKeyFNVOffset;
                    forms::jit::mixCacheKey(h, side.basis_hash);
                    forms::jit::mixCacheKey(h, side.quadrature_hash);
                    forms::jit::mixCacheKey(h, side.n_qpts);
                    forms::jit::mixCacheKey(h, side.n_dofs);
                    forms::jit::mixCacheKey(h, static_cast<std::uint64_t>(side.ref_gradients_qp_constant ? 1u : 0u));
                    for (const double value : side.scalar_values_qmajor) {
                        mix_double(h, value);
                    }
                    for (const double value : side.ref_gradients_qmajor) {
                        mix_double(h, value);
                    }
                    for (const double value : side.ref_hessians_qmajor) {
                        mix_double(h, value);
                    }
                    side.table_hash = h;
                    return side;
                };

                auto build_baked_spec =
                    [&](const elements::Element& test_element,
                        const elements::Element& trial_element,
                        const quadrature::QuadratureRule& quad_rule,
                        GlobalIndex cell_id) {
                    forms::jit::JITBakedBasisSpec spec;
                    if (bake_options == nullptr || !bake_options->enable) {
                        return spec;
                    }

                    {
                        // Only straight-sided simplices have a constant inverse Jacobian.
                        const auto cell_type = meshAccess().getCellType(cell_id);
                        spec.geometry_affine = meshAccess().getCellGeometryOrder(cell_id) <= 1 &&
                            (cell_type == ElementType::Line2 || cell_type == ElementType::Triangle3 ||
                             cell_type == ElementType::Tetra4);
                    }
                    spec.test = build_baked_side(test_space, test_element, quad_rule, cell_id, *bake_options);
                    spec.trial = build_baked_side(trial_space, trial_element, quad_rule, cell_id, *bake_options);
                    spec.enabled = spec.test.enabled || spec.trial.enabled;
                    if (!spec.enabled) {
                        return spec;
                    }

                    std::uint64_t h = forms::jit::kCacheKeyFNVOffset;
                    forms::jit::mixCacheKey(h, static_cast<std::uint64_t>(spec.geometry_affine ? 1u : 0u));
                    forms::jit::mixCacheKey(h, static_cast<std::uint64_t>(spec.test.enabled ? 1u : 0u));
                    forms::jit::mixCacheKey(h, spec.test.table_hash);
                    forms::jit::mixCacheKey(h, static_cast<std::uint64_t>(spec.trial.enabled ? 1u : 0u));
                    forms::jit::mixCacheKey(h, spec.trial.table_hash);
                    spec.hash = h;
                    return spec;
                };

                std::vector<forms::jit::JITKernelWrapper::CellSpecializationHint> hints;
                hints.reserve(cell_exemplars.size());
                for (const auto& [cell_type, cell_id] : cell_exemplars) {
                    const auto quad_rule = quadrature::QuadratureFactory::cell_rule(
                        cell_type, qpt_space.getElement(cell_type, cell_id), minimum_order);
                    if (!quad_rule || quad_rule->num_points() == 0u) {
                        continue;
                    }

                    forms::jit::JITKernelWrapper::CellSpecializationHint hint;
                    hint.n_qpts = static_cast<std::uint32_t>(quad_rule->num_points());
                    hint.n_test_dofs = static_cast<std::uint32_t>(test_space.dofs_per_element(cell_id));
                    hint.n_trial_dofs = static_cast<std::uint32_t>(trial_space.dofs_per_element(cell_id));

                    // Detect P1 simplices for QP-constant term hoisting
                    const auto& test_element = test_space.getElement(cell_type, cell_id);
                    const auto& trial_element = trial_space.getElement(cell_type, cell_id);
                    hint.is_affine = (test_element.polynomial_order() <= 1) &&
                        (cell_type == ElementType::Tetra4 || cell_type == ElementType::Triangle3);
                    hint.baked_basis = build_baked_spec(test_element, trial_element, *quad_rule, cell_id);

                    hints.push_back(hint);
                }
                return hints;
            };

        auto build_boundary_hints =
            [&](const spaces::FunctionSpace& test_space,
                const spaces::FunctionSpace& trial_space,
                int boundary_marker) {
                std::vector<forms::jit::JITKernelWrapper::BoundarySpecializationHint> hints;
                hints.reserve(boundary_exemplars.size());
                for (const auto& [marker, cell_type_unused, face_type_unused, face_id, cell_id] : boundary_exemplars) {
                    (void)cell_type_unused;
                    (void)face_type_unused;
                    if (boundary_marker >= 0 && marker != boundary_marker) {
                        continue;
                    }

                    const auto quad_rule = resolve_boundary_quadrature(test_space, trial_space, face_id, cell_id);
                    if (!quad_rule || quad_rule->num_points() == 0u) {
                        continue;
                    }

                    forms::jit::JITKernelWrapper::BoundarySpecializationHint hint;
                    hint.boundary_marker = marker;
                    hint.n_qpts = static_cast<std::uint32_t>(quad_rule->num_points());
                    hint.n_test_dofs = static_cast<std::uint32_t>(test_space.dofs_per_element());
                    hint.n_trial_dofs = static_cast<std::uint32_t>(trial_space.dofs_per_element());
                    hints.push_back(hint);
                }
                return hints;
            };

        std::unordered_set<const assembly::AssemblyKernel*> primed_cell_jit_kernels;
        auto prime_cell_jit_kernel =
            [&](const std::shared_ptr<assembly::AssemblyKernel>& kernel,
                const spaces::FunctionSpace& qpt_space,
                const spaces::FunctionSpace& test_space,
                const spaces::FunctionSpace& trial_space) {
                if (!kernel) {
                    return;
                }

                auto* jit_kernel = dynamic_cast<forms::jit::JITKernelWrapper*>(kernel.get());
                if (!jit_kernel) {
                    return;
                }
                if (!primed_cell_jit_kernels.insert(jit_kernel).second) {
                    return;
                }

                const auto* bake_options =
                    jit_kernel->wantsBasisBakingHints() ? &jit_kernel->basisBakeOptions() : nullptr;
                const auto hints = build_cell_hints(qpt_space, test_space, trial_space, bake_options,
                                                    kernel->minimumCellQuadratureOrder());
                if (!hints.empty()) {
                    jit_kernel->primeCellSpecializations(hints);
                }
            };

        std::vector<std::pair<const assembly::AssemblyKernel*, int>> primed_boundary_jit_kernels;
        auto prime_boundary_jit_kernel =
            [&](const std::shared_ptr<assembly::AssemblyKernel>& kernel,
                const spaces::FunctionSpace& test_space,
                const spaces::FunctionSpace& trial_space,
                int boundary_marker) {
                if (!kernel) {
                    return;
                }

                auto* jit_kernel = dynamic_cast<forms::jit::JITKernelWrapper*>(kernel.get());
                if (!jit_kernel) {
                    return;
                }
                const auto it = std::find(primed_boundary_jit_kernels.begin(),
                                          primed_boundary_jit_kernels.end(),
                                          std::make_pair(static_cast<const assembly::AssemblyKernel*>(jit_kernel),
                                                         boundary_marker));
                if (it != primed_boundary_jit_kernels.end()) {
                    return;
                }
                primed_boundary_jit_kernels.emplace_back(jit_kernel, boundary_marker);

                const auto hints = build_boundary_hints(test_space, trial_space, boundary_marker);
                if (!hints.empty()) {
                    jit_kernel->primeBoundarySpecializations(hints);
                }
            };

        if (!cell_exemplars.empty()) {
            for (const auto& tag : operator_registry_.list()) {
                const auto& def = operator_registry_.get(tag);
                for (const auto& term : def.cells) {
                    if (!term.kernel) {
                        continue;
                    }

                    if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MonolithicCell) {
                        auto* monolithic = dynamic_cast<forms::MonolithicCellKernel*>(term.kernel.get());
                        FE_CHECK_NOT_NULL(monolithic, "FESystem::setup: monolithic cell kernel");
                        for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                            const auto& bs = monolithic->blockSpec(bi);
                            if (!bs.fallback_kernel) {
                                continue;
                            }

                            const auto& test_field = field_registry_.get(bs.test_field);
                            const auto& trial_field = field_registry_.get(bs.trial_field);
                            FE_CHECK_NOT_NULL(test_field.space.get(),
                                              "FESystem::setup: monolithic priming test space");
                            FE_CHECK_NOT_NULL(trial_field.space.get(),
                                              "FESystem::setup: monolithic priming trial space");

                            const auto* rule_space = bs.fallback_kernel->cellRuleSpace();
                            prime_cell_jit_kernel(bs.fallback_kernel,
                                                  rule_space != nullptr ? *rule_space : *test_field.space,
                                                  *test_field.space,
                                                  *trial_field.space);
                        }
                        continue;
                    }

                    if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MixedBlockSet) {
                        auto* mixed_block = dynamic_cast<forms::MixedBlockKernelSet*>(term.kernel.get());
                        FE_CHECK_NOT_NULL(mixed_block, "FESystem::setup: mixed block kernel set");
                        if (mixed_block->numBlocks() == 0u) {
                            continue;
                        }

                        const auto& ref_block = mixed_block->blockSpec(0);
                        const auto& qpt_field = field_registry_.get(ref_block.test_field);
                        FE_CHECK_NOT_NULL(qpt_field.space.get(),
                                          "FESystem::setup: mixed-block priming quadrature space");
                        const auto* rule_space = term.kernel->cellRuleSpace();
                        const auto& qpt_space = rule_space != nullptr ? *rule_space : *qpt_field.space;

                        for (std::size_t bi = 0; bi < mixed_block->numBlocks(); ++bi) {
                            const auto& bs = mixed_block->blockSpec(bi);
                            if (!bs.fallback_kernel) {
                                continue;
                            }

                            const auto& test_field = field_registry_.get(bs.test_field);
                            const auto& trial_field = field_registry_.get(bs.trial_field);
                            FE_CHECK_NOT_NULL(test_field.space.get(),
                                              "FESystem::setup: mixed-block priming test space");
                            FE_CHECK_NOT_NULL(trial_field.space.get(),
                                              "FESystem::setup: mixed-block priming trial space");

                            prime_cell_jit_kernel(bs.fallback_kernel,
                                                  qpt_space,
                                                  *test_field.space,
                                                  *trial_field.space);
                        }

                        mixed_block->primeColocatedTextLayout();

                        continue;
                    }

                    const auto& test_field = field_registry_.get(term.test_field);
                    const auto& trial_field = field_registry_.get(term.trial_field);
                    FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::setup: priming test space");
                    FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::setup: priming trial space");

                    const auto* rule_space = term.kernel->cellRuleSpace();
                    prime_cell_jit_kernel(term.kernel,
                                          rule_space != nullptr ? *rule_space : *test_field.space,
                                          *test_field.space,
                                          *trial_field.space);
                }

                if (!boundary_exemplars.empty()) {
                    for (const auto& term : def.boundary) {
                        if (!term.kernel) {
                            continue;
                        }

                        const auto& test_field = field_registry_.get(term.test_field);
                        const auto& trial_field = field_registry_.get(term.trial_field);
                        FE_CHECK_NOT_NULL(test_field.space.get(),
                                          "FESystem::setup: boundary priming test space");
                        FE_CHECK_NOT_NULL(trial_field.space.get(),
                                          "FESystem::setup: boundary priming trial space");

                        prime_boundary_jit_kernel(term.kernel,
                                                  *test_field.space,
                                                  *trial_field.space,
                                                  term.marker);
                    }
                }
            }
        }
    }

    if (hasGlobalFieldRecords(field_registry_)) {
        validateGlobalMultiplierConstraints();
    }
    if (!traceMultiplierFields().empty()) {
        validateTraceMultiplierRows();
    }

    buildAssemblyPlans(rebind_cut_field_layout);
    constraint_structure_signature_ = computeConstraintStructureSignature(affine_constraints_);
    ++sparsity_pattern_revision_;
    constraint_rebuild_incomplete_ = false;
    // Every rank of the communicator reaches this point: the timing gate is
    // agreed here once, so the timing reductions are entered by all or none.
    timing_output_enabled_ = collectiveAnyTrue(environment::enabled("SVMP_ASSEMBLY_TIMING"),
                                               activeCollectiveCommunicator(dof_handler_));
    is_setup_ = true;
    try {
        refreshGeneratedBoundaryNitscheTraceCertificates(
            cut_integration_context_ == nullptr);
    } catch (...) {
        invalidateGeneratedBoundaryNitscheTraceCertificates();
        generated_boundary_nitsche_trace_policy_shape_validated_ =
            false;
        generated_boundary_nitsche_trace_policy_signature_ = 0u;
        is_setup_ = false;
        throw;
    }
}

std::uint64_t FESystem::computeConstraintStructureSignature(
    const constraints::AffineConstraints& constraints)
{
    // Order-independent hash over the master-bearing constraint lines.
    // Dirichlet (master-less) lines are excluded: they introduce no
    // elimination fill, so their appearance cannot invalidate sparsity.
    auto mix = [](std::uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    };
    std::uint64_t signature = 0;
    std::uint64_t n_lines = 0;
    constraints.forEach([&](const constraints::AffineConstraints::ConstraintView& view) {
        if (view.entries.empty()) {
            return;
        }
        std::uint64_t line_hash = 0;
        for (const auto& entry : view.entries) {
            line_hash += mix(static_cast<std::uint64_t>(entry.master_dof) + 0x9e3779b97f4a7c15ULL);
        }
        line_hash = mix(line_hash ^ mix(static_cast<std::uint64_t>(view.slave_dof)));
        signature += line_hash;
        ++n_lines;
    });
    return mix(signature ^ mix(n_lines));
}

std::unique_ptr<sparsity::SparsityPattern>
FESystem::buildActiveSparsityPatternFromBase(const sparsity::SparsityPattern& base) const
{
    FE_THROW_IF(!base.isFinalized(), InvalidStateException,
                "FESystem::buildActiveSparsityPatternFromBase: base pattern is not finalized");

    auto rebuilt = std::make_unique<sparsity::SparsityPattern>(base.numRows(),
                                                               base.numCols());
    for (GlobalIndex row = 0; row < base.numRows(); ++row) {
        rebuilt->addEntries(row, base.getRowSpan(row));
    }

    if (use_constraints_in_assembly_ && !affine_constraints_.empty()) {
        auto query = std::make_shared<AffineConstraintsQuery>(affine_constraints_);
        sparsity::ConstraintSparsityAugmenter augmenter(std::move(query));
        augmenter.augment(*rebuilt, sparsity::AugmentationMode::EliminationFill);
    }

    if (last_setup_options_.sparsity_options.ensure_diagonal) {
        rebuilt->ensureDiagonal();
    }
    if (last_setup_options_.sparsity_options.ensure_non_empty_rows) {
        rebuilt->ensureNonEmptyRows();
    }
    rebuilt->finalize();
    return rebuilt;
}

std::unique_ptr<sparsity::DistributedSparsityPattern>
FESystem::buildActiveDistributedSparsityPatternFromBase(
    const sparsity::DistributedSparsityPattern& base,
    const sparsity::SparsityPattern* active_serial) const
{
#if FE_HAS_MPI
    const bool replay = !sparsityRefreshEnvFlag("SVMP_SPARSITY_FULL_REBUILD");
#else
    const bool replay = false;
#endif
    auto rebuilt = buildActiveDistributedSparsityPatternFromBaseWith(base, active_serial, replay);
    if (replay && sparsityRefreshEnvFlag("SVMP_SPARSITY_REFRESH_CHECK")) {
        // Self-check: the touched-row replay must reproduce the full rebuild.
        const auto full = buildActiveDistributedSparsityPatternFromBaseWith(base, active_serial, false);
        const auto difference = firstDistributedPatternDifference(*full, *rebuilt);
        FE_THROW_IF(!difference.empty(), InvalidStateException,
                    "FESystem: SVMP_SPARSITY_REFRESH_CHECK: touched-row sparsity replay differs "
                    "from the full rebuild: " + difference);
    }
    return rebuilt;
}

std::unique_ptr<sparsity::DistributedSparsityPattern>
FESystem::buildActiveDistributedSparsityPatternFromBaseWith(
    const sparsity::DistributedSparsityPattern& base,
    const sparsity::SparsityPattern* active_serial,
    bool replay_touched_rows) const
{
    FE_THROW_IF(!base.isFinalized(), InvalidStateException,
                "FESystem::buildActiveDistributedSparsityPatternFromBase: base pattern is not finalized");

    auto rebuilt = std::make_unique<sparsity::DistributedSparsityPattern>(
        base.ownedRows(),
        base.ownedCols(),
        base.globalRows(),
        base.globalCols());
    rebuilt->setDofIndexing(base.dofIndexing());

    const auto owned = base.ownedRows();
    if (!replay_touched_rows) {
        for (GlobalIndex row = owned.first; row < owned.last; ++row) {
            const auto cols = base.getOwnedRowGlobalCols(row);
            rebuilt->addEntries(row, std::span<const GlobalIndex>(cols.data(), cols.size()));
        }
    }

    if (replay_touched_rows) {
#if FE_HAS_MPI
        // Rows the constraints touch come from the replay; every other owned
        // row is its base row (the same rows the full augmentation produces).
        sparsity::ConstraintSparsityAugmenter::TouchedRows touched;
        if (use_constraints_in_assembly_) {
            std::shared_ptr<sparsity::IConstraintQuery> query;
            if (base.dofIndexing() ==
                sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved) {
                FE_THROW_IF(dof_permutation_ == nullptr ||
                                dof_permutation_->forward.empty() ||
                                dof_permutation_->inverse.empty(),
                            InvalidStateException,
                            "FESystem::buildActiveDistributedSparsityPatternFromBase: "
                            "missing nodal-interleaved DOF permutation for constraint sparsity refresh");
                query = std::make_shared<PermutedAffineConstraintsQuery>(
                    affine_constraints_,
                    std::span<const GlobalIndex>(dof_permutation_->forward),
                    std::span<const GlobalIndex>(dof_permutation_->inverse));
            } else {
                query = std::make_shared<AffineConstraintsQuery>(affine_constraints_);
            }
            sparsity::ConstraintSparsityAugmenter augmenter(std::move(query));
            const auto base_ghost_row_list = base.numGhostRows() > 0
                                                 ? base.getGhostRowMap()
                                                 : std::span<const GlobalIndex>{};
            const bool keep_columns_beyond_ghost_rows =
                last_setup_options_.backend_accepts_columns_beyond_ghost_rows;
            touched = augmenter.augmentTouchedRows(
                base,
                activeMpiCommunicator(),
                [&](GlobalIndex col) {
                    return keep_columns_beyond_ghost_rows ||
                           std::binary_search(base_ghost_row_list.begin(),
                                              base_ghost_row_list.end(), col);
                });
            long long unavailable = static_cast<long long>(touched.n_unavailable_fill_columns);
            MPI_Allreduce(MPI_IN_PLACE, &unavailable, 1, MPI_LONG_LONG, MPI_SUM,
                          activeMpiCommunicator());
            diagnostics::recordConstraintFillRejections(
                static_cast<std::uint64_t>(std::max(unavailable, 0LL)));
            if (unavailable > 0) {
                FE_LOG_WARNING(
                    "FESystem: constraint sparsity refresh diagnostic=off_rank_constraint_fill_outside_halo"
                    " rejected_columns=" + std::to_string(unavailable) +
                    " (master rows coupled to off-rank slaves reach beyond the ghost layers;"
                    " increase <Ghost_layers>)");
            }
        }
        std::size_t next_touched = 0;
        for (GlobalIndex row = owned.first; row < owned.last; ++row) {
            if (next_touched < touched.rows.size() && touched.rows[next_touched] == row) {
                rebuilt->setOwnedRowSortedUnique(row, std::move(touched.cols[next_touched]));
                ++next_touched;
            } else {
                rebuilt->setOwnedRowSortedUnique(row, base.getOwnedRowGlobalCols(row));
            }
        }
#endif
    } else if (use_constraints_in_assembly_) {
        std::shared_ptr<sparsity::IConstraintQuery> query;
        if (base.dofIndexing() ==
            sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved) {
            FE_THROW_IF(dof_permutation_ == nullptr ||
                            dof_permutation_->forward.empty() ||
                            dof_permutation_->inverse.empty(),
                        InvalidStateException,
                        "FESystem::buildActiveDistributedSparsityPatternFromBase: "
                        "missing nodal-interleaved DOF permutation for constraint sparsity refresh");
            query = std::make_shared<PermutedAffineConstraintsQuery>(
                affine_constraints_,
                std::span<const GlobalIndex>(dof_permutation_->forward),
                std::span<const GlobalIndex>(dof_permutation_->inverse));
        } else {
            query = std::make_shared<AffineConstraintsQuery>(affine_constraints_);
        }
        sparsity::ConstraintSparsityAugmenter augmenter(std::move(query));
        if (!affine_constraints_.empty()) {
            augmenter.augment(*rebuilt, sparsity::AugmentationMode::EliminationFill);
        }
#if FE_HAS_MPI
        // Collective (constraint sets are rank-local): a master row owned by
        // another rank than its slave row receives that row's fill.  Columns
        // outside the base pattern's node layout are kept when the backend
        // holds them as operator-only ghost nodes; otherwise they would need
        // a wider halo and are rejected.
        std::unordered_set<GlobalIndex> base_ghost_rows;
        if (base.numGhostRows() > 0) {
            const auto ghost_rows = base.getGhostRowMap();
            base_ghost_rows.insert(ghost_rows.begin(), ghost_rows.end());
        }
        const bool keep_columns_beyond_ghost_rows =
            last_setup_options_.backend_accepts_columns_beyond_ghost_rows;
        const auto fill = augmenter.exchangeOffRankSlaveRowFill(
            *rebuilt,
            activeMpiCommunicator(),
            [&](GlobalIndex col) {
                return keep_columns_beyond_ghost_rows || base_ghost_rows.count(col) != 0u;
            });
        long long unavailable = static_cast<long long>(fill.n_unavailable_fill_columns);
        MPI_Allreduce(MPI_IN_PLACE, &unavailable, 1, MPI_LONG_LONG, MPI_SUM,
                      activeMpiCommunicator());
        diagnostics::recordConstraintFillRejections(
            static_cast<std::uint64_t>(std::max(unavailable, 0LL)));
        if (unavailable > 0) {
            FE_LOG_WARNING(
                "FESystem: constraint sparsity refresh diagnostic=off_rank_constraint_fill_outside_halo"
                " rejected_columns=" + std::to_string(unavailable) +
                " (master rows coupled to off-rank slaves reach beyond the ghost layers;"
                " increase <Ghost_layers>)");
        }
#endif
    }

    if (last_setup_options_.sparsity_options.ensure_diagonal) {
        rebuilt->ensureDiagonal();
    }
    if (last_setup_options_.sparsity_options.ensure_non_empty_rows) {
        rebuilt->ensureNonEmptyRows();
    }
    rebuilt->finalize();

    const auto ghost_cols_span = rebuilt->getGhostColMap();
    // Ghost-row storage is optional.  In particular, a valid distributed
    // partition may own every algebraic row on one rank (and therefore have
    // no ghost rows there) while another rank participates with ghost-only
    // mesh work.  getGhostRowMap() deliberately rejects absent storage, so do
    // not query it unless the finalized base pattern actually has rows.
    std::span<const GlobalIndex> base_ghost_rows_span;
    if (base.numGhostRows() > 0) {
        base_ghost_rows_span = base.getGhostRowMap();
    }
    if (!ghost_cols_span.empty() || !base_ghost_rows_span.empty()) {
        const auto owned_cols = rebuilt->ownedCols();
        const bool nodal_interleaved =
            rebuilt->dofIndexing() ==
            sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved;
        const int dof_per_node =
            nodal_interleaved ? distributed_sparsity_dof_per_node_ : 1;
        FE_THROW_IF(nodal_interleaved && dof_per_node <= 0,
                    InvalidStateException,
                    "FESystem::buildActiveDistributedSparsityPatternFromBase: "
                    "missing nodal-interleaved dof_per_node metadata for ghost-row refresh");

        std::vector<GlobalIndex> rows(base_ghost_rows_span.begin(), base_ghost_rows_span.end());
        // Columns beyond the base ghost rows stay columns only (the backend
        // keeps them out of the vector layout).  The base ghost-row map is
        // sorted.
        for (const auto col : ghost_cols_span) {
            if (col < 0 || col >= rebuilt->globalRows() || owned_cols.contains(col)) {
                continue;
            }
            if (last_setup_options_.backend_accepts_columns_beyond_ghost_rows &&
                !std::binary_search(base_ghost_rows_span.begin(), base_ghost_rows_span.end(), col)) {
                continue;
            }
            if (nodal_interleaved) {
                const auto node = col / dof_per_node;
                for (int c = 0; c < dof_per_node; ++c) {
                    rows.push_back(node * dof_per_node + c);
                }
            } else {
                rows.push_back(col);
            }
        }
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        rows.erase(std::remove_if(rows.begin(), rows.end(),
                                  [&](GlobalIndex row) {
                                      return row < 0 || row >= rebuilt->globalRows() ||
                                             rebuilt->ownedRows().contains(row);
                                  }),
                   rows.end());

        // Sorted lookups (the ghost-row map, ghost-column map and `rows` are
        // sorted and unique).
        auto base_ghost_local_row = [&](GlobalIndex row) -> GlobalIndex {
            const auto it = std::lower_bound(base_ghost_rows_span.begin(), base_ghost_rows_span.end(), row);
            if (it == base_ghost_rows_span.end() || *it != row) {
                return -1;
            }
            return static_cast<GlobalIndex>(it - base_ghost_rows_span.begin());
        };

        std::vector<GlobalIndex> locally_present_cols;
        locally_present_cols.reserve(ghost_cols_span.size() + rows.size());
        std::set_union(ghost_cols_span.begin(), ghost_cols_span.end(), rows.begin(), rows.end(),
                       std::back_inserter(locally_present_cols));
        auto locally_present = [&](GlobalIndex col) {
            return col >= 0 && col < rebuilt->globalCols() &&
                   (owned_cols.contains(col) ||
                    std::binary_search(locally_present_cols.begin(), locally_present_cols.end(), col));
        };

        auto to_fe = [&](GlobalIndex backend_dof) -> GlobalIndex {
            if (!nodal_interleaved) {
                return backend_dof;
            }
            if (dof_permutation_ == nullptr ||
                backend_dof < 0 ||
                static_cast<std::size_t>(backend_dof) >= dof_permutation_->inverse.size()) {
                return INVALID_GLOBAL_INDEX;
            }
            return dof_permutation_->inverse[static_cast<std::size_t>(backend_dof)];
        };
        auto to_backend = [&](GlobalIndex fe_dof) -> GlobalIndex {
            if (!nodal_interleaved) {
                return fe_dof;
            }
            if (dof_permutation_ == nullptr ||
                fe_dof < 0 ||
                static_cast<std::size_t>(fe_dof) >= dof_permutation_->forward.size()) {
                return INVALID_GLOBAL_INDEX;
            }
            return dof_permutation_->forward[static_cast<std::size_t>(fe_dof)];
        };

        std::vector<GlobalIndex> ptr;
        std::vector<GlobalIndex> cols_flat;
        ptr.reserve(rows.size() + 1u);
        ptr.push_back(0);
        for (const auto row : rows) {
            std::vector<GlobalIndex> cols;
            cols.reserve(32);

            const auto fe_row = to_fe(row);
            if (active_serial != nullptr &&
                fe_row >= 0 &&
                fe_row < active_serial->numRows()) {
                for (const auto fe_col : active_serial->getRowSpan(fe_row)) {
                    const auto backend_col = to_backend(fe_col);
                    if (locally_present(backend_col)) {
                        cols.push_back(backend_col);
                    }
                }
            }

            if (const auto local = base_ghost_local_row(row); local >= 0) {
                for (const auto col : base.getGhostRowCols(local)) {
                    if (locally_present(col)) {
                        cols.push_back(col);
                    }
                }
            }

            if (locally_present(row)) {
                cols.push_back(row);
            }
            std::sort(cols.begin(), cols.end());
            cols.erase(std::unique(cols.begin(), cols.end()), cols.end());

            cols_flat.insert(cols_flat.end(), cols.begin(), cols.end());
            ptr.push_back(static_cast<GlobalIndex>(cols_flat.size()));
        }

        if (!rows.empty()) {
            rebuilt->setGhostRows(std::move(rows), std::move(ptr), std::move(cols_flat));
        } else {
            rebuilt->clearGhostRows();
        }
    }

    return rebuilt;
}

void FESystem::refreshSparsityForConstraintStructureChange()
{
    const auto signature = computeConstraintStructureSignature(affine_constraints_);
    // The signature covers rank-local lines only, while the rebuild below is
    // collective and a line change on one rank alters the fill of master rows
    // owned by another: rebuild on every rank if any rank changed.
    const bool structure_changed = collectiveAnyTrue(
        signature != constraint_structure_signature_, activeCollectiveCommunicator(*this));
    if (!structure_changed) {
        return;
    }
    const auto old_signature = constraint_structure_signature_;

    if (!use_constraints_in_assembly_) {
        constraint_structure_signature_ = signature;
        return;
    }

    // The setup-time active patterns were augmented for the constraint
    // structure that existed at setup. A different slave/master topology needs
    // different elimination fill. Rebuild active patterns from unaugmented
    // bases so removed constraints do not leave accidental stale fill, and so
    // distributed backends receive the same refreshed structure as serial
    // backends.
    // Distributed FSILS runs keep no active serial pattern; the replicated
    // global one would only supply the distributed pattern's ghost-row
    // columns, which FSILS does not read (its matrices take owned rows and the
    // ghost-row node set).  SVMP_SPARSITY_FULL_REBUILD=1 rebuilds it anyway.
    const bool skip_active_serial =
        last_setup_options_.backend_accepts_columns_beyond_ghost_rows &&
        sparsity_by_op_.empty() && !base_distributed_sparsity_by_op_.empty() &&
        !sparsityRefreshEnvFlag("SVMP_SPARSITY_FULL_REBUILD");
    std::unordered_map<OperatorTag, std::unique_ptr<sparsity::SparsityPattern>>
        rebuilt_serial_by_op;
    rebuilt_serial_by_op.reserve(base_sparsity_by_op_.size());
    for (const auto& [tag, base] : base_sparsity_by_op_) {
        FE_THROW_IF(!base, InvalidStateException,
                    "FESystem::rebuildConstraintState: null base serial sparsity for operator '" +
                        tag + "'");
        if (skip_active_serial) {
            continue;
        }
        rebuilt_serial_by_op.emplace(tag, buildActiveSparsityPatternFromBase(*base));
    }

    for (const auto& [tag, pattern] : sparsity_by_op_) {
        static_cast<void>(pattern);
        const auto it = rebuilt_serial_by_op.find(tag);
        FE_THROW_IF(it == rebuilt_serial_by_op.end() || !it->second,
                    InvalidStateException,
                    "FESystem::rebuildConstraintState: active serial sparsity for operator '" +
                        tag + "' has no base pattern");
    }

    std::unordered_map<OperatorTag, std::unique_ptr<sparsity::DistributedSparsityPattern>>
        rebuilt_distributed_by_op;
    rebuilt_distributed_by_op.reserve(base_distributed_sparsity_by_op_.size());
    for (const auto& [tag, base] : base_distributed_sparsity_by_op_) {
        FE_THROW_IF(!base, InvalidStateException,
                    "FESystem::rebuildConstraintState: null base distributed sparsity for operator '" +
                        tag + "'");
        const auto serial_it = rebuilt_serial_by_op.find(tag);
        const auto* active_serial =
            (serial_it != rebuilt_serial_by_op.end() && serial_it->second)
                ? serial_it->second.get()
                : nullptr;
        auto rebuilt = buildActiveDistributedSparsityPatternFromBase(*base, active_serial);
        if (skip_active_serial && sparsityRefreshEnvFlag("SVMP_SPARSITY_REFRESH_CHECK")) {
            // Self-check: everything an FSILS matrix reads (owned rows, ghost
            // columns, ghost-row node set) matches the build that uses the
            // active serial pattern.
            const auto base_serial = base_sparsity_by_op_.find(tag);
            if (base_serial != base_sparsity_by_op_.end() && base_serial->second) {
                const auto serial = buildActiveSparsityPatternFromBase(*base_serial->second);
                const auto reference = buildActiveDistributedSparsityPatternFromBaseWith(
                    *base, serial.get(), /*replay_touched_rows=*/false);
                const auto difference = firstDistributedPatternDifference(
                    *reference, *rebuilt, /*compare_ghost_row_columns=*/false);
                FE_THROW_IF(!difference.empty(), InvalidStateException,
                            "FESystem: SVMP_SPARSITY_REFRESH_CHECK: sparsity built without the "
                            "active serial pattern differs where FSILS reads it: " + difference);
            }
        }
        rebuilt_distributed_by_op.emplace(tag, std::move(rebuilt));
    }

    for (const auto& [tag, pattern] : distributed_sparsity_by_op_) {
        static_cast<void>(pattern);
        const auto it = rebuilt_distributed_by_op.find(tag);
        FE_THROW_IF(it == rebuilt_distributed_by_op.end() || !it->second,
                    InvalidStateException,
                    "FESystem::rebuildConstraintState: active distributed sparsity for operator '" +
                        tag + "' has no base pattern");
    }

    std::unordered_map<OperatorTag, std::unique_ptr<sparsity::SparsityPattern>>
        replacement_serial_by_op;
    replacement_serial_by_op.reserve(sparsity_by_op_.size());
    for (const auto& [tag, pattern] : sparsity_by_op_) {
        static_cast<void>(pattern);
        auto rebuilt = rebuilt_serial_by_op.find(tag);
        FE_THROW_IF(rebuilt == rebuilt_serial_by_op.end() || !rebuilt->second,
                    InvalidStateException,
                    "FESystem::rebuildConstraintState: replacement serial sparsity for operator '" +
                        tag + "' is unavailable");
        replacement_serial_by_op.emplace(
            tag, std::move(rebuilt->second));
    }

    std::unordered_map<
        OperatorTag,
        std::unique_ptr<sparsity::DistributedSparsityPattern>>
        replacement_distributed_by_op;
    replacement_distributed_by_op.reserve(
        distributed_sparsity_by_op_.size());
    for (const auto& [tag, pattern] : distributed_sparsity_by_op_) {
        static_cast<void>(pattern);
        auto rebuilt = rebuilt_distributed_by_op.find(tag);
        FE_THROW_IF(
            rebuilt == rebuilt_distributed_by_op.end() ||
                !rebuilt->second,
            InvalidStateException,
            "FESystem::rebuildConstraintState: replacement distributed "
            "sparsity for operator '" +
                tag + "' is unavailable");
        replacement_distributed_by_op.emplace(
            tag, std::move(rebuilt->second));
    }

    GlobalIndex active_distributed_diag_nnz = 0;
    GlobalIndex active_distributed_offdiag_nnz = 0;
    for (const auto& [tag, pattern] :
         replacement_distributed_by_op) {
        (void)tag;
        if (pattern) {
            active_distributed_diag_nnz += pattern->getDiagNnz();
            active_distributed_offdiag_nnz += pattern->getOffdiagNnz();
        }
    }
    const auto next_sparsity_pattern_revision =
        sparsity_pattern_revision_ + 1u;
    const auto log_message =
        "FESystem: constraint structure changed post-setup;"
        " diagnostic=constraint_sparsity_refresh"
        " old_constraint_structure_signature=" +
        std::to_string(old_signature) +
        " new_constraint_structure_signature=" +
        std::to_string(signature) +
        " master_bearing_lines=" +
        std::to_string(
            countMasterBearingConstraintLines(
                affine_constraints_)) +
        " re-augmented_serial=" +
        std::to_string(replacement_serial_by_op.size()) +
        " re-augmented_distributed=" +
        std::to_string(
            replacement_distributed_by_op.size()) +
        " active_distributed_diag_nnz=" +
        std::to_string(active_distributed_diag_nnz) +
        " active_distributed_offdiag_nnz=" +
        std::to_string(active_distributed_offdiag_nnz) +
        " sparsity_pattern_revision=" +
        std::to_string(
            next_sparsity_pattern_revision);

    sparsity_by_op_.swap(replacement_serial_by_op);
    distributed_sparsity_by_op_.swap(
        replacement_distributed_by_op);
    constraint_structure_signature_ = signature;
    sparsity_pattern_revision_ =
        next_sparsity_pattern_revision;
    FE_LOG_INFO(log_message);
}

void FESystem::beginCutIntegrationContextTransaction()
{
    FE_THROW_IF(
        cut_integration_context_callback_dispatch_active_,
        InvalidStateException,
        "FESystem::beginCutIntegrationContextTransaction: callback "
        "dispatch is active");
    requireSetup();
    std::unique_ptr<CutIntegrationContextTransactionBackup>
        candidate_backup;
    std::exception_ptr local_backup_exception;
    try {
        if (cut_integration_context_transaction_backup_) {
            throw std::logic_error(
                "FESystem cut-integration-context transaction is already active");
        }
        candidate_backup =
            std::make_unique<CutIntegrationContextTransactionBackup>();
        candidate_backup->setup_options = last_setup_options_;
        candidate_backup->setup_inputs = last_setup_inputs_;
        candidate_backup->has_constraint_clock = has_last_constraint_update_time_;
        candidate_backup->constraint_time = last_constraint_update_time_;
        candidate_backup->constraint_dt = last_constraint_update_dt_;
        candidate_backup->constraint_interpolation = constraint_stage_interpolation_;
        candidate_backup->context = cut_integration_context_;
        candidate_backup->generated_active_boundary_owner_bindings =
            generated_active_boundary_owner_bindings_;
        if (cut_integration_context_) {
            candidate_backup->context_content_revision =
                cut_integration_context_->contentRevision();
            candidate_backup->context_content_snapshot =
                std::make_shared<assembly::CutIntegrationContext>(
                    *cut_integration_context_);
        }
        candidate_backup->affine_constraints = affine_constraints_;
        candidate_backup->fe_layout_revisions = fe_layout_revisions_;
        candidate_backup->constraint_revision_snapshot =
            constraint_revision_snapshot_;
        candidate_backup->constraint_structure_signature =
            constraint_structure_signature_;
        candidate_backup->sparsity_pattern_revision =
            sparsity_pattern_revision_;
        candidate_backup->constraint_summary = constraint_summary_;
        candidate_backup->analysis_report_cache = analysis_report_cache_;
        candidate_backup->analysis_inputs_version =
            analysis_inputs_version_;
        candidate_backup->analysis_report_version =
            analysis_report_version_;
        candidate_backup->closed_small_cut_aggregation_prolongations =
            closed_small_cut_aggregation_prolongations_;
        candidate_backup->generated_boundary_nitsche_trace_certificates =
            generated_boundary_nitsche_trace_certificates_;
        candidate_backup->constraint_rebuild_incomplete =
            constraint_rebuild_incomplete_;
        for (const auto& definition : system_constraint_defs_) {
            const auto* aggregation =
                dynamic_cast<
                    const constraints::SmallCutAggregationConstraint*>(
                    definition.get());
            if (aggregation != nullptr) {
                candidate_backup
                    ->small_cut_aggregation_lifecycle_checkpoints
                    .push_back(
                        aggregation->captureLifecycleCheckpoint());
            }
        }
    } catch (...) {
        local_backup_exception = std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_backup_exception,
        "cut_context_transaction_begin");
    FE_THROW_IF(
        !candidate_backup,
        InvalidStateException,
        "FESystem cut-integration-context transaction backup was not created");
    cut_integration_context_transaction_backup_ =
        std::move(candidate_backup);
}

void FESystem::commitCutIntegrationContextTransaction()
{
    FE_THROW_IF(
        cut_integration_context_callback_dispatch_active_,
        InvalidStateException,
        "FESystem::commitCutIntegrationContextTransaction: callback "
        "dispatch is active");
    std::exception_ptr local_transaction_exception;
    try {
        if (!cut_integration_context_transaction_backup_) {
            throw std::logic_error(
                "FESystem cut-integration-context transaction is not active");
        }
        if (cut_integration_context_transaction_backup_
                ->rollback_started) {
            throw std::logic_error(
                "FESystem cut-integration-context transaction has a "
                "pending rollback and cannot be committed; retry rollback");
        }
    } catch (...) {
        local_transaction_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_transaction_exception,
        "cut_context_transaction_commit");
    cut_integration_context_transaction_backup_.reset();
}

void FESystem::rollbackCutIntegrationContextTransaction()
{
    FE_THROW_IF(
        cut_integration_context_callback_dispatch_active_,
        InvalidStateException,
        "FESystem::rollbackCutIntegrationContextTransaction: callback "
        "dispatch is active");
    std::exception_ptr local_transaction_exception;
    try {
        if (!cut_integration_context_transaction_backup_) {
            throw std::logic_error(
                "FESystem cut-integration-context transaction is not active");
        }
    } catch (...) {
        local_transaction_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_transaction_exception,
        "cut_context_transaction_rollback");
    auto& backup = *cut_integration_context_transaction_backup_;
    backup.rollback_started = true;
    const bool original_context_was_mutated =
        backup.context &&
        backup.context->contentRevision() !=
            backup.context_content_revision;
    const auto rollback_context =
        original_context_was_mutated
            ? backup.context_content_snapshot
            : backup.context;
    requireConsistentCutIntegrationContextCandidate(
        rollback_context.get());
    std::exception_ptr local_restore_exception;
    try {
        cut_integration_context_ =
            rollback_context;
        generated_active_boundary_owner_bindings_ =
            backup
                .generated_active_boundary_owner_bindings;
        // A trial setup may already have replaced the handlers, field offsets
        // and assembly plans, even if that setup subsequently threw.
        has_last_constraint_update_time_ = backup.has_constraint_clock;
        last_constraint_update_time_ = backup.constraint_time;
        last_constraint_update_dt_ = backup.constraint_dt;
        constraint_stage_interpolation_ = backup.constraint_interpolation;
        if (backup.setup_attempted)
            setup(backup.setup_options, backup.setup_inputs);
        affine_constraints_ = backup.affine_constraints;
        refreshSparsityForConstraintStructureChange();
        fe_layout_revisions_ = backup.fe_layout_revisions;
        constraint_revision_snapshot_ =
            backup.constraint_revision_snapshot;
        constraint_structure_signature_ =
            backup.constraint_structure_signature;
        sparsity_pattern_revision_ =
            backup.sparsity_pattern_revision;
        constraint_summary_ = backup.constraint_summary;
        analysis_report_cache_ = backup.analysis_report_cache;
        analysis_inputs_version_ = backup.analysis_inputs_version;
        analysis_report_version_ = backup.analysis_report_version;
        closed_small_cut_aggregation_prolongations_ =
            backup.closed_small_cut_aggregation_prolongations;
        generated_boundary_nitsche_trace_certificates_ =
            backup.generated_boundary_nitsche_trace_certificates;
        constraint_rebuild_incomplete_ =
            backup.constraint_rebuild_incomplete;
        std::size_t aggregation_checkpoint = 0u;
        for (auto& definition : system_constraint_defs_) {
            auto* aggregation =
                dynamic_cast<
                    constraints::SmallCutAggregationConstraint*>(
                    definition.get());
            if (aggregation == nullptr) {
                continue;
            }
            if (aggregation_checkpoint >=
                    backup
                        .small_cut_aggregation_lifecycle_checkpoints
                        .size() ||
                !backup
                     .small_cut_aggregation_lifecycle_checkpoints[
                         aggregation_checkpoint]) {
                throw std::logic_error(
                    "FESystem aggregation lifecycle transaction backup is "
                    "incomplete");
            }
            aggregation->restoreLifecycleCheckpoint(
                *backup
                     .small_cut_aggregation_lifecycle_checkpoints[
                         aggregation_checkpoint]);
            ++aggregation_checkpoint;
        }
        if (aggregation_checkpoint !=
            backup.small_cut_aggregation_lifecycle_checkpoints.size()) {
            throw std::logic_error(
                "FESystem aggregation lifecycle transaction backup has "
                "unexpected entries");
        }
    } catch (...) {
        local_restore_exception = std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_restore_exception,
        "cut_context_rollback_restore");
    runCutIntegrationContextUpdateCallbacks(
        cut_integration_context_.get(),
        /*use_dof_handler_communicator=*/true);
    cut_integration_context_transaction_backup_.reset();
}

void FESystem::rebuildConstraintState()
{
    requireSetup();
    // Cleared only when the rebuild completes: a failure below leaves the
    // affine constraints and the revision snapshot behind the installed
    // cut-integration context (see constraintRebuildIncomplete()).
    constraint_rebuild_incomplete_ = true;

    const auto system_definition_signature = constraintCallbackSequenceSignature(
        system_constraint_defs_,
        0x53595354434f4e53ull);
    const auto plain_definition_signature = constraintCallbackSequenceSignature(
        constraint_defs_,
        0x504c41494e434f4eull);
    requireConsistentConstraintCallbackShape(
        *this,
        system_constraint_defs_.size(),
        constraint_defs_.size(),
        has_last_constraint_update_time_,
        system_definition_signature,
        plain_definition_signature,
        "rebuild_constraint_callback_preflight");

    // The key pass: the key of every constraint, in registration order and
    // before anything is cleared, whatever the decision.  Skipped, with the
    // agreement, on every rank when some class can never state a key (the
    // preflight agreed the class sequence).  What a constraint kept for its
    // apply or hook is released when this rebuild ends, on any path.
    struct InputKeyRelease {
        std::vector<std::unique_ptr<constraints::ISystemConstraint>>& definitions;
        bool armed{false};
        ~InputKeyRelease()
        {
            if (!armed) {
                return;
            }
            for (auto& definition : definitions) {
                if (definition) {
                    definition->releaseInputKey();
                }
            }
        }
    } input_key_release{system_constraint_defs_};
    const auto states_key = [](const auto& definition) {
        return definition && definition->statesInputKey();
    };
    const bool key_pass =
        std::all_of(system_constraint_defs_.begin(), system_constraint_defs_.end(), states_key) &&
        std::all_of(constraint_defs_.begin(), constraint_defs_.end(), states_key);
    std::vector<std::optional<constraints::ConstraintInputKey>> system_keys;
    std::vector<std::optional<constraints::ConstraintInputKey>> plain_keys;
    std::optional<std::vector<std::uint64_t>> keep_words;
    std::string first_miss = "no_key_class";
    bool keep = false;
    if (key_pass) {
        input_key_release.armed = true;
        system_keys.reserve(system_constraint_defs_.size());
        plain_keys.reserve(constraint_defs_.size());
        for (auto& definition : system_constraint_defs_) {
            std::optional<constraints::ConstraintInputKey> key;
            try {
                key = definition->inputKey(*this);
            } catch (...) {
                key.reset();
            }
            system_keys.push_back(key);
        }
        for (const auto& definition : constraint_defs_) {
            std::optional<constraints::ConstraintInputKey> key;
            try {
                key = definition->inputKey();
            } catch (...) {
                key.reset();
            }
            plain_keys.push_back(key);
        }
        keep_words = constraintStateKeepWords(system_definition_signature,
                                              plain_definition_signature);
        // The first reason not to keep, for the self-check's record; empty
        // when every condition holds on this rank.
        first_miss = [&]() -> std::string {
            const auto& memo = constraint_state_memo_;
            const auto key_miss = [](const auto& keys, const auto& memo_keys,
                                     std::string_view kind) -> std::string {
                for (std::size_t index = 0u; index < keys.size(); ++index) {
                    if (!keys[index].has_value()) {
                        return std::string(kind) + "_" + std::to_string(index) + "_states_no_key";
                    }
                    if (!memo_keys[index].has_value() || *memo_keys[index] != *keys[index]) {
                        return std::string(kind) + "_" + std::to_string(index) + "_changed";
                    }
                }
                return {};
            };
            if (!memo.valid) {
                return "no_full_rebuild_since_setup";
            }
            if (memo.system_keys.size() != system_keys.size() ||
                memo.plain_keys.size() != plain_keys.size()) {
                return "definitions_changed";
            }
            if (auto miss = key_miss(system_keys, memo.system_keys, "system_constraint"); !miss.empty()) {
                return miss;
            }
            if (auto miss = key_miss(plain_keys, memo.plain_keys, "constraint"); !miss.empty()) {
                return miss;
            }
            if (!affine_constraints_.isClosed() ||
                affine_constraints_.contentEpoch() != memo.content_epoch) {
                return "constraint_set_modified";
            }
            if (!keep_words.has_value()) {
                return "mesh_revisions_untracked";
            }
            if (*keep_words != memo.system_words) {
                return "system_words_changed";
            }
            return {};
        }();
        keep = !collectiveAnyTrue(!first_miss.empty(), activeCollectiveCommunicator(*this),
                                  "FESystem::rebuildConstraintState keep");
        if (!keep && first_miss.empty()) {
            first_miss = "another_rank_changed";
        }
    } else {
        constraint_state_memo_.reset();
    }

    const bool self_check = constraintStateSelfCheckEnabled();
    if (keep && !self_check) {
        // Kept: every apply would write the lines it wrote in the last full
        // rebuild, so the closed set stands.  Each constraint refreshes what
        // it keeps beside its lines; the memo is withheld until the rebuild
        // completes, so a failure makes the next rebuild full.
        auto kept_memo = std::move(constraint_state_memo_);
        constraint_state_memo_.reset();
        invalidateGeneratedBoundaryNitscheTraceCertificates();
        closed_small_cut_aggregation_prolongations_.clear();
        for (auto& c : system_constraint_defs_) {
            runCoordinatedConstraintPhase(
                *this,
                "rebuild_system_constraint_keep",
                [&] {
                    FE_CHECK_NOT_NULL(
                        c.get(),
                        "FESystem::rebuildConstraintState: system constraint");
                    c->onLinesKept(*this, affine_constraints_);
                });
        }
        for (const auto& c : constraint_defs_) {
            runCoordinatedConstraintPhase(
                *this,
                "rebuild_constraint_keep",
                [&] {
                    FE_CHECK_NOT_NULL(
                        c.get(),
                        "FESystem::rebuildConstraintState: constraint");
                    c->onLinesKept(affine_constraints_);
                });
        }
        std::exception_ptr local_constraint_refresh_exception;
        try {
            bumpConstraintLayoutRevision();
            const auto deps = constraintDependencyDeclaration();
            constraint_revision_snapshot_ = captureConstraintRevisionSnapshot(deps);
        } catch (...) {
            local_constraint_refresh_exception =
                std::current_exception();
        }
        coordinateConstraintPrepublicationFailure(
            *this,
            local_constraint_refresh_exception,
            "rebuild_constraint_refresh");
        publishFinalizedSmallCutAggregationProlongations();
        refreshGeneratedBoundaryNitscheTraceCertificates(
            cut_integration_context_ == nullptr);
        invalidateAnalysisCache();
        constraint_state_memo_ = std::move(kept_memo);
        ++constraint_state_rebuild_statistics_.kept_rebuilds;
        constraint_rebuild_incomplete_ = false;
        return;
    }

    // Full: the memo is written again, whole, only when this rebuild
    // succeeds.
    constraint_state_memo_.reset();
    std::optional<constraints::AffineConstraints> kept_reference;
    if (keep) {
        kept_reference.emplace(affine_constraints_);
    }
    invalidateGeneratedBoundaryNitscheTraceCertificates();
    closed_small_cut_aggregation_prolongations_.clear();
    affine_constraints_.clear();
    for (auto& c : system_constraint_defs_) {
        runCoordinatedConstraintPhase(
            *this,
            "rebuild_system_constraint_apply",
            [&] {
                FE_CHECK_NOT_NULL(
                    c.get(),
                    "FESystem::rebuildConstraintState: system constraint");
                c->apply(*this, affine_constraints_);
            });
    }
    for (const auto& c : constraint_defs_) {
        runCoordinatedConstraintPhase(
            *this,
            "rebuild_constraint_apply",
            [&] {
                FE_CHECK_NOT_NULL(
                    c.get(),
                    "FESystem::rebuildConstraintState: constraint");
                c->apply(affine_constraints_);
            });
    }
    if (has_last_constraint_update_time_) {
        (void)updateTimeDependentConstraintValues(last_constraint_update_time_, [&](double time) {
            for (auto& c : system_constraint_defs_) {
                runCoordinatedConstraintPhase(
                    *this,
                    "rebuild_system_constraint_time_update",
                    [&] {
                        FE_CHECK_NOT_NULL(
                            c.get(),
                            "FESystem::rebuildConstraintState: system "
                            "constraint time update");
                        if (c->isTimeDependent()) {
                            (void)c->updateValues(
                                *this,
                                affine_constraints_,
                                time,
                                last_constraint_update_dt_);
                        }
                    });
            }
            for (const auto& c : constraint_defs_) {
                runCoordinatedConstraintPhase(
                    *this,
                    "rebuild_constraint_time_update",
                    [&] {
                        FE_CHECK_NOT_NULL(
                            c.get(),
                            "FESystem::rebuildConstraintState: constraint "
                            "time update");
                        if (c->isTimeDependent()) {
                            (void)c->updateValues(
                                affine_constraints_,
                                time);
                        }
                    });
            }
            return true;
        });
    }

#if FE_HAS_MPI
    const auto constraint_comm = activeCollectiveCommunicator(dof_handler_);
    std::optional<constraints::ParallelConstraints> parallel;
    if (constraint_comm.isParallel()) {
        parallel.emplace(constraint_comm.native(), dof_handler_.getPartition());
        // Route constraint lines through the slave owners instead of
        // all-gathering every line (identical canonical lines).
        parallel->setDofOwnerFunction(
            [this](GlobalIndex dof) { return dof_handler_.getDofMap().getDofOwner(dof); });
    } else {
        parallel.emplace(dof_handler_.getPartition());
    }
#else
    std::optional<constraints::ParallelConstraints> parallel;
    parallel.emplace(dof_handler_.getPartition());
#endif
    if (parallel && parallel->isParallel()) {
        runCoordinatedConstraintPhase(
            *this,
            "rebuild_constraint_synchronize",
            [&] {
                parallel->synchronize(affine_constraints_);
            });
        runCoordinatedConstraintPhase(
            *this,
            "rebuild_constraint_validate",
            [&] {
                if (!parallel->validateConsistency(
                        affine_constraints_)) {
                    FE_THROW(
                        FEException,
                        "FESystem::rebuildConstraintState: algebraic "
                        "constraints are inconsistent across MPI ranks "
                        "after synchronization.");
                }
            });
    }

    std::exception_ptr local_constraint_close_exception;
    try {
        affine_constraints_.close();
    } catch (...) {
        local_constraint_close_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_constraint_close_exception,
        "rebuild_constraint_close");

    std::exception_ptr local_constraint_refresh_exception;
    try {
        refreshSparsityForConstraintStructureChange();
        bumpConstraintLayoutRevision();
        const auto deps = constraintDependencyDeclaration();
        constraint_revision_snapshot_ = captureConstraintRevisionSnapshot(deps);
    } catch (...) {
        local_constraint_refresh_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        local_constraint_refresh_exception,
        "rebuild_constraint_refresh");
    publishFinalizedSmallCutAggregationProlongations();
    refreshGeneratedBoundaryNitscheTraceCertificates(
        cut_integration_context_ == nullptr);
    buildConstraintSummary();
    invalidateAnalysisCache();

    if (kept_reference.has_value()) {
        const auto difference =
            firstClosedConstraintSetDifference(*kept_reference, affine_constraints_);
        const bool differs = collectiveAnyTrue(
            !difference.empty(), activeCollectiveCommunicator(*this),
            "FESystem::rebuildConstraintState self-check");
        FE_THROW_IF(differs, InvalidStateException,
                    "FESystem::rebuildConstraintState: incremental rebuild self-check: the kept "
                    "constraint state differs from a full rebuild (rank " +
                        std::to_string(activeCollectiveCommunicator(*this).rank()) + "): " +
                        (difference.empty() ? std::string("differs on another rank") : difference));
        ++constraint_state_rebuild_statistics_.self_checked_rebuilds;
    }
    // The detailed decision record, printed (at INFO) only when the logger
    // admits DEBUG (FE_LOG_LEVEL=DEBUG), as the other detailed diagnostics.
    if (self_check && Logger::instance().get_level() <= LogLevel::DEBUG) {
        logRecord(LogRecord("FESystem", "incremental rebuild self-check")
                      .diagnostic("constraint_state_self_check")
                      .text("decision", keep ? "kept_and_verified" : "rebuilt")
                      .text("first_miss", first_miss.empty() ? std::string("none") : first_miss)
                      .value("lines", affine_constraints_.numConstraints())
                      .rootOnly());
    }
    if (key_pass) {
        constraint_state_memo_.system_keys = std::move(system_keys);
        constraint_state_memo_.plain_keys = std::move(plain_keys);
        constraint_state_memo_.content_epoch = affine_constraints_.contentEpoch();
        if (keep_words.has_value()) {
            constraint_state_memo_.system_words = std::move(*keep_words);
            constraint_state_memo_.valid = true;
        }
    }
    ++constraint_state_rebuild_statistics_.full_rebuilds;
    constraint_rebuild_incomplete_ = false;
}

void FESystem::buildAssemblyPlans(bool rebind_cut_field_layout)
{
    std::exception_ptr exterior_measure_exception;
    try {
        validateExteriorBoundaryMeasurePoliciesAgainstCutContext(
            exterior_boundary_measure_policies_,
            cut_integration_context_.get(),
            /*require_generated_active_context=*/false);
    } catch (...) {
        exterior_measure_exception = std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        exterior_measure_exception,
        "exterior_boundary_measure_policy_preflight");
    requireCurrentBoundaryReductionExteriorMeasures(
        /*use_dof_handler_communicator=*/true);
    requireConsistentCutIntegrationContextCandidate(
        cut_integration_context_.get(),
        /*use_dof_handler_communicator=*/true);

    ExteriorBoundaryMeasurePolicyTableSignature
        exterior_policy_signature;
    std::exception_ptr exterior_signature_exception;
    try {
        exterior_policy_signature =
            exteriorBoundaryMeasurePolicyTableSignature(
                *this);
    } catch (...) {
        exterior_signature_exception =
            std::current_exception();
    }
    coordinateConstraintPrepublicationFailure(
        *this,
        exterior_signature_exception,
        "exterior_boundary_measure_policy_signature");
    requireConsistentExteriorBoundaryMeasurePolicyTable(
        *this,
        exterior_policy_signature);

    assembly_plan_by_op_.clear();

    for (const auto& tag : operator_registry_.list()) {
        const auto& def = operator_registry_.get(tag);
        auto& plan = assembly_plan_by_op_[tag];

        auto common_participant_scope =
            [&](const FieldRecord& test_field,
                const FieldRecord& trial_field,
                std::string_view context) -> std::string {
            const auto* test_participant = fieldMeshParticipant(test_field.id);
            const auto* trial_participant = fieldMeshParticipant(trial_field.id);
            if (test_participant != nullptr && trial_participant != nullptr) {
                FE_THROW_IF(test_participant->name != trial_participant->name,
                            InvalidArgumentException,
                            "FESystem::buildAssemblyPlans: " + std::string(context) +
                                " term couples fields on different mesh participants");
                return test_participant->name;
            }
            if (test_participant != nullptr) {
                return test_participant->name;
            }
            if (trial_participant != nullptr) {
                return trial_participant->name;
            }
            return {};
        };

        auto merge_participant_scope =
            [](std::string current,
               std::string next,
               std::string_view context) -> std::string {
            if (next.empty()) {
                return current;
            }
            FE_THROW_IF(!current.empty() && current != next,
                        InvalidArgumentException,
                        "FESystem::buildAssemblyPlans: " + std::string(context) +
                            " term references fields on different mesh participants");
            return next;
        };

        auto field_participant_scope =
            [&](FieldId field) -> std::string {
            if (field == INVALID_FIELD_ID || !field_registry_.has(field)) {
                return {};
            }
            const auto* participant = fieldMeshParticipant(field);
            if (participant == nullptr) {
                return {};
            }
            return participant->name;
        };

        auto kernel_participant_scope =
            [&](const assembly::AssemblyKernel& kernel,
                std::string_view context) -> std::string {
            std::string scope;
            for (const auto& req : kernel.fieldRequirements()) {
                scope = merge_participant_scope(
                    std::move(scope),
                    field_participant_scope(req.field),
                    context);
            }
            return scope;
        };

        auto validate_boundary_scope =
            [&](int marker, std::string_view participant_name) {
            if (participant_name.empty()) {
                return;
            }
            meshAccess().forEachBoundaryFace(marker, [&](GlobalIndex, GlobalIndex cell_id) {
                const auto* owner = meshParticipantForCell(cell_id);
                FE_THROW_IF(owner == nullptr || owner->name != participant_name,
                            InvalidArgumentException,
                            "FESystem::buildAssemblyPlans: boundary marker " +
                                std::to_string(marker) +
                                " does not belong to mesh participant '" +
                                std::string(participant_name) + "'");
            });
        };

        plan.cell_terms.reserve(def.cells.size());
        for (const auto& term : def.cells) {
            FE_CHECK_NOT_NULL(term.kernel.get(), "FESystem::buildAssemblyPlans: cell kernel");

            if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MonolithicCell) {
                auto* monolithic = dynamic_cast<forms::MonolithicCellKernel*>(term.kernel.get());
                FE_CHECK_NOT_NULL(monolithic, "FESystem::buildAssemblyPlans: monolithic cell kernel");

                if (rebind_cut_field_layout || !monolithic->isResolved()) {
                    for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                        auto& bs = monolithic->mutableBlockSpec(bi);
                        const auto& b_test_field = field_registry_.get(bs.test_field);
                        const auto& b_trial_field = field_registry_.get(bs.trial_field);
                        FE_CHECK_NOT_NULL(b_test_field.space.get(),
                                          "FESystem::buildAssemblyPlans: monolithic block test space");
                        FE_CHECK_NOT_NULL(b_trial_field.space.get(),
                                          "FESystem::buildAssemblyPlans: monolithic block trial space");

                        const auto b_test_idx = static_cast<std::size_t>(b_test_field.id);
                        const auto b_trial_idx = static_cast<std::size_t>(b_trial_field.id);
                        FE_THROW_IF(b_test_field.id < 0 || b_test_idx >= field_dof_handlers_.size(),
                                    InvalidStateException,
                                    "FESystem::buildAssemblyPlans: invalid monolithic block test field");
                        FE_THROW_IF(b_trial_field.id < 0 || b_trial_idx >= field_dof_handlers_.size(),
                                    InvalidStateException,
                                    "FESystem::buildAssemblyPlans: invalid monolithic block trial field");

                        bs.test_space = b_test_field.space.get();
                        bs.trial_space = b_trial_field.space.get();
                        bs.row_dof_map = &field_dof_handlers_[b_test_idx].getDofMap();
                        bs.col_dof_map = &field_dof_handlers_[b_trial_idx].getDofMap();
                        bs.row_dof_offset = field_dof_offsets_[b_test_idx];
                        bs.col_dof_offset = field_dof_offsets_[b_trial_idx];
                    }
                    monolithic->setResolved();
                    monolithic->ensureCompiled();
                    if (!monolithic->hasCompiledDispatch() &&
                        !monolithic->compileMessage().empty() &&
                        core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
                        core::kernelTraceLog(
                            core::KernelTraceChannel::Selection,
                            "FESystem::buildAssemblyPlans: monolithic JIT fallback: " +
                                monolithic->compileMessage());
                    }
                }

                bool any_active = false;
                bool matrix_capable = false;
                bool vector_capable = false;
                std::string participant_scope;
                for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                    const auto& bs = monolithic->blockSpec(bi);
                    if (!bs.fallback_kernel || !bs.fallback_kernel->hasCell()) {
                        continue;
                    }
                    const auto& b_test_field = field_registry_.get(bs.test_field);
                    const auto& b_trial_field = field_registry_.get(bs.trial_field);
                    const auto block_scope =
                        common_participant_scope(b_test_field, b_trial_field, "monolithic cell");
                    participant_scope = merge_participant_scope(
                        std::move(participant_scope),
                        block_scope,
                        "monolithic cell");
                    participant_scope = merge_participant_scope(
                        std::move(participant_scope),
                        kernel_participant_scope(*bs.fallback_kernel, "monolithic cell"),
                        "monolithic cell");
                    any_active = true;
                    matrix_capable = matrix_capable || bs.want_matrix;
                    vector_capable = vector_capable || bs.want_vector;
                }
                if (!any_active) {
                    continue;
                }

                // StandardAssembler's semantic MonolithicCell fast path owns
                // the complete cell-term batch and therefore applies only
                // when this is the operator's sole registered cell term.  If
                // another cell term coexists with the semantic parent, the
                // generic multi-term path would invoke MonolithicCellKernel's
                // compatibility computeCell entry point using only the first
                // block's maps.  That silently drops every later mixed block,
                // including cross derivatives.  Expand to the exact fallback
                // blocks in this case, matching the safe MixedBlockSet
                // semantics below; the sole-term case retains coupled JIT.
                // A parent that reads moving-domain data is expanded as well:
                // StandardAssembler assembles such terms one at a time, which
                // reaches the same compatibility entry point.
                if (def.cells.size() > 1u ||
                    assembly::requiresMovingDomainData(monolithic->getRequiredData())) {
                    for (std::size_t bi = 0; bi < monolithic->numBlocks();
                         ++bi) {
                        const auto& bs = monolithic->blockSpec(bi);
                        if (!bs.fallback_kernel ||
                            !bs.fallback_kernel->hasCell()) {
                            continue;
                        }
                        const auto& b_test_field =
                            field_registry_.get(bs.test_field);
                        const auto& b_trial_field =
                            field_registry_.get(bs.trial_field);
                        auto block_participant_scope =
                            common_participant_scope(
                                b_test_field,
                                b_trial_field,
                                "expanded monolithic cell");
                        block_participant_scope = merge_participant_scope(
                            std::move(block_participant_scope),
                            kernel_participant_scope(
                                *bs.fallback_kernel,
                                "expanded monolithic cell"),
                            "expanded monolithic cell");
                        plan.cell_terms.push_back(PlannedCellTerm{
                            bs.test_field,
                            bs.trial_field,
                            bs.test_space,
                            bs.trial_space,
                            bs.fallback_kernel.get(),
                            bs.row_dof_map,
                            bs.col_dof_map,
                            bs.row_dof_offset,
                            bs.col_dof_offset,
                            std::move(block_participant_scope),
                            bs.fallback_kernel->semanticKernelKind(),
                            bs.want_matrix &&
                                !bs.fallback_kernel->isVectorOnly(),
                            bs.want_vector &&
                                !bs.fallback_kernel->isMatrixOnly()});
                    }
                    continue;
                }

                const auto& first_bs = monolithic->blockSpec(0);
                plan.cell_terms.push_back(PlannedCellTerm{
                    term.test_field,
                    term.trial_field,
                    first_bs.test_space,
                    first_bs.trial_space,
                    monolithic,
                    first_bs.row_dof_map,
                    first_bs.col_dof_map,
                    first_bs.row_dof_offset,
                    first_bs.col_dof_offset,
                    participant_scope,
                    assembly::SemanticKernelKind::MonolithicCell,
                    matrix_capable,
                    vector_capable});
                continue;
            }

            if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MixedBlockSet) {
                auto* mixed_block = dynamic_cast<forms::MixedBlockKernelSet*>(term.kernel.get());
                FE_CHECK_NOT_NULL(mixed_block, "FESystem::buildAssemblyPlans: mixed block kernel set");
                if (rebind_cut_field_layout || !mixed_block->isResolved()) {
                    for (std::size_t bi = 0; bi < mixed_block->numBlocks(); ++bi) {
                        auto& bs = mixed_block->mutableBlockSpec(bi);
                        const auto& b_test_field = field_registry_.get(bs.test_field);
                        const auto& b_trial_field = field_registry_.get(bs.trial_field);
                        FE_CHECK_NOT_NULL(b_test_field.space.get(),
                                          "FESystem::buildAssemblyPlans: mixed-block test space");
                        FE_CHECK_NOT_NULL(b_trial_field.space.get(),
                                          "FESystem::buildAssemblyPlans: mixed-block trial space");

                        const auto b_test_idx = static_cast<std::size_t>(b_test_field.id);
                        const auto b_trial_idx = static_cast<std::size_t>(b_trial_field.id);
                        FE_THROW_IF(b_test_field.id < 0 || b_test_idx >= field_dof_handlers_.size(),
                                    InvalidStateException,
                                    "FESystem::buildAssemblyPlans: invalid mixed-block test field");
                        FE_THROW_IF(b_trial_field.id < 0 || b_trial_idx >= field_dof_handlers_.size(),
                                    InvalidStateException,
                                    "FESystem::buildAssemblyPlans: invalid mixed-block trial field");

                        bs.test_space = b_test_field.space.get();
                        bs.trial_space = b_trial_field.space.get();
                        bs.row_dof_map = &field_dof_handlers_[b_test_idx].getDofMap();
                        bs.col_dof_map = &field_dof_handlers_[b_trial_idx].getDofMap();
                        bs.row_dof_offset = field_dof_offsets_[b_test_idx];
                        bs.col_dof_offset = field_dof_offsets_[b_trial_idx];
                    }
                    mixed_block->setResolved();
                }

                bool any_active = false;
                bool matrix_capable = false;
                bool vector_capable = false;
                std::string participant_scope;
                for (std::size_t bi = 0; bi < mixed_block->numBlocks(); ++bi) {
                    const auto& bs = mixed_block->blockSpec(bi);
                    if (!bs.fallback_kernel || !bs.fallback_kernel->hasCell()) {
                        continue;
                    }
                    const auto& b_test_field = field_registry_.get(bs.test_field);
                    const auto& b_trial_field = field_registry_.get(bs.trial_field);
                    const auto block_scope =
                        common_participant_scope(b_test_field, b_trial_field, "mixed-block cell");
                    participant_scope = merge_participant_scope(
                        std::move(participant_scope),
                        block_scope,
                        "mixed-block cell");
                    participant_scope = merge_participant_scope(
                        std::move(participant_scope),
                        kernel_participant_scope(*bs.fallback_kernel, "mixed-block cell"),
                        "mixed-block cell");
                    any_active = true;
                    matrix_capable = matrix_capable || bs.want_matrix;
                    vector_capable = vector_capable || bs.want_vector;
                }
                if (!any_active) {
                    continue;
                }

                // StandardAssembler's semantic MixedBlockSet fast path owns
                // the complete cell-term batch and therefore applies only
                // when this is the operator's sole registered cell term. Passing the
                // semantic parent through the generic multi-term path uses
                // only its first block's row/column maps and silently omits
                // cross blocks such as dR_phi/dE.  Preserve correctness in
                // that case by expanding the semantic set into its exact
                // fallback blocks; the single-term case below retains the
                // fused optimization. A set that reads moving-domain data is
                // expanded as well: StandardAssembler assembles such terms one
                // at a time, which reaches the same compatibility entry point.
                if (def.cells.size() > 1u ||
                    assembly::requiresMovingDomainData(mixed_block->getRequiredData())) {
                    for (std::size_t bi = 0; bi < mixed_block->numBlocks();
                         ++bi) {
                        const auto& bs = mixed_block->blockSpec(bi);
                        if (!bs.fallback_kernel ||
                            !bs.fallback_kernel->hasCell()) {
                            continue;
                        }
                        const auto& b_test_field =
                            field_registry_.get(bs.test_field);
                        const auto& b_trial_field =
                            field_registry_.get(bs.trial_field);
                        auto block_participant_scope =
                            common_participant_scope(
                                b_test_field,
                                b_trial_field,
                                "expanded mixed-block cell");
                        block_participant_scope = merge_participant_scope(
                            std::move(block_participant_scope),
                            kernel_participant_scope(
                                *bs.fallback_kernel,
                                "expanded mixed-block cell"),
                            "expanded mixed-block cell");
                        plan.cell_terms.push_back(PlannedCellTerm{
                            bs.test_field,
                            bs.trial_field,
                            bs.test_space,
                            bs.trial_space,
                            bs.fallback_kernel.get(),
                            bs.row_dof_map,
                            bs.col_dof_map,
                            bs.row_dof_offset,
                            bs.col_dof_offset,
                            std::move(block_participant_scope),
                            bs.fallback_kernel->semanticKernelKind(),
                            bs.want_matrix &&
                                !bs.fallback_kernel->isVectorOnly(),
                            bs.want_vector &&
                                !bs.fallback_kernel->isMatrixOnly()});
                    }
                    continue;
                }

                const auto& first_bs = mixed_block->blockSpec(0);
                plan.cell_terms.push_back(PlannedCellTerm{
                    term.test_field,
                    term.trial_field,
                    first_bs.test_space,
                    first_bs.trial_space,
                    mixed_block,
                    first_bs.row_dof_map,
                    first_bs.col_dof_map,
                    first_bs.row_dof_offset,
                    first_bs.col_dof_offset,
                    participant_scope,
                    assembly::SemanticKernelKind::MixedBlockSet,
                    matrix_capable,
                    vector_capable});
                continue;
            }

            const auto& test_field = field_registry_.get(term.test_field);
            const auto& trial_field = field_registry_.get(term.trial_field);
            FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::buildAssemblyPlans: cell test space");
            FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::buildAssemblyPlans: cell trial space");

            const auto test_idx = static_cast<std::size_t>(test_field.id);
            const auto trial_idx = static_cast<std::size_t>(trial_field.id);
            auto participant_scope =
                common_participant_scope(test_field, trial_field, "cell");
            participant_scope = merge_participant_scope(
                std::move(participant_scope),
                kernel_participant_scope(*term.kernel, "cell"),
                "cell");
            FE_THROW_IF(test_field.id < 0 || test_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid cell test field");
            FE_THROW_IF(trial_field.id < 0 || trial_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid cell trial field");

            plan.cell_terms.push_back(PlannedCellTerm{
                term.test_field,
                term.trial_field,
                test_field.space.get(),
                trial_field.space.get(),
                term.kernel.get(),
                &field_dof_handlers_[test_idx].getDofMap(),
                &field_dof_handlers_[trial_idx].getDofMap(),
                field_dof_offsets_[test_idx],
                field_dof_offsets_[trial_idx],
                participant_scope,
                term.kernel->semanticKernelKind(),
                !term.kernel->isVectorOnly(),
                !term.kernel->isMatrixOnly()});
        }

        plan.boundary_terms.reserve(def.boundary.size());
        for (const auto& term : def.boundary) {
            FE_CHECK_NOT_NULL(term.kernel.get(), "FESystem::buildAssemblyPlans: boundary kernel");
            const auto& test_field = field_registry_.get(term.test_field);
            const auto& trial_field = field_registry_.get(term.trial_field);
            FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::buildAssemblyPlans: boundary test space");
            FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::buildAssemblyPlans: boundary trial space");

            const auto test_idx = static_cast<std::size_t>(test_field.id);
            const auto trial_idx = static_cast<std::size_t>(trial_field.id);
            auto participant_scope =
                common_participant_scope(test_field, trial_field, "boundary");
            participant_scope = merge_participant_scope(
                std::move(participant_scope),
                kernel_participant_scope(*term.kernel, "boundary"),
                "boundary");
            validate_boundary_scope(term.marker, participant_scope);
            FE_THROW_IF(test_field.id < 0 || test_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid boundary test field");
            FE_THROW_IF(trial_field.id < 0 || trial_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid boundary trial field");

            plan.boundary_terms.push_back(PlannedBoundaryTerm{
                term.marker,
                term.test_field,
                term.trial_field,
                test_field.space.get(),
                trial_field.space.get(),
                term.kernel.get(),
                &field_dof_handlers_[test_idx].getDofMap(),
                &field_dof_handlers_[trial_idx].getDofMap(),
                field_dof_offsets_[test_idx],
                field_dof_offsets_[trial_idx],
                participant_scope,
                !term.kernel->isVectorOnly(),
                !term.kernel->isMatrixOnly()});
        }

        plan.interior_terms.reserve(def.interior.size());
        for (const auto& term : def.interior) {
            FE_CHECK_NOT_NULL(term.kernel.get(), "FESystem::buildAssemblyPlans: interior kernel");
            const auto& test_field = field_registry_.get(term.test_field);
            const auto& trial_field = field_registry_.get(term.trial_field);
            FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::buildAssemblyPlans: interior test space");
            FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::buildAssemblyPlans: interior trial space");

            const auto test_idx = static_cast<std::size_t>(test_field.id);
            const auto trial_idx = static_cast<std::size_t>(trial_field.id);
            FE_THROW_IF(test_field.id < 0 || test_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid interior test field");
            FE_THROW_IF(trial_field.id < 0 || trial_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid interior trial field");

            plan.interior_terms.push_back(PlannedInteriorFaceTerm{
                term.marker,
                term.side,
                term.test_field,
                term.trial_field,
                test_field.space.get(),
                trial_field.space.get(),
                term.kernel.get(),
                &field_dof_handlers_[test_idx].getDofMap(),
                &field_dof_handlers_[trial_idx].getDofMap(),
                field_dof_offsets_[test_idx],
                field_dof_offsets_[trial_idx],
                !term.kernel->isVectorOnly(),
                !term.kernel->isMatrixOnly()});
        }

        plan.interface_terms.reserve(def.interface_faces.size());
        for (const auto& term : def.interface_faces) {
            FE_CHECK_NOT_NULL(term.kernel.get(), "FESystem::buildAssemblyPlans: interface kernel");
            const auto& test_field = field_registry_.get(term.test_field);
            const auto& trial_field = field_registry_.get(term.trial_field);
            FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::buildAssemblyPlans: interface test space");
            FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::buildAssemblyPlans: interface trial space");

            const auto test_idx = static_cast<std::size_t>(test_field.id);
            const auto trial_idx = static_cast<std::size_t>(trial_field.id);
            FE_THROW_IF(test_field.id < 0 || test_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid interface test field");
            FE_THROW_IF(trial_field.id < 0 || trial_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid interface trial field");

            plan.interface_terms.push_back(PlannedInterfaceFaceTerm{
                term.marker,
                term.test_field,
                term.trial_field,
                test_field.space.get(),
                trial_field.space.get(),
                term.kernel.get(),
                &field_dof_handlers_[test_idx].getDofMap(),
                &field_dof_handlers_[trial_idx].getDofMap(),
                field_dof_offsets_[test_idx],
                field_dof_offsets_[trial_idx],
                !term.kernel->isVectorOnly(),
                !term.kernel->isMatrixOnly()});
        }

        plan.cut_volume_terms.reserve(def.cut_volumes.size());
        for (const auto& term : def.cut_volumes) {
            FE_CHECK_NOT_NULL(term.kernel.get(), "FESystem::buildAssemblyPlans: cut-volume kernel");
            const auto& test_field = field_registry_.get(term.test_field);
            const auto& trial_field = field_registry_.get(term.trial_field);
            FE_CHECK_NOT_NULL(test_field.space.get(), "FESystem::buildAssemblyPlans: cut-volume test space");
            FE_CHECK_NOT_NULL(trial_field.space.get(), "FESystem::buildAssemblyPlans: cut-volume trial space");

            const auto test_idx = static_cast<std::size_t>(test_field.id);
            const auto trial_idx = static_cast<std::size_t>(trial_field.id);
            FE_THROW_IF(test_field.id < 0 || test_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid cut-volume test field");
            FE_THROW_IF(trial_field.id < 0 || trial_idx >= field_dof_handlers_.size(),
                        InvalidStateException,
                        "FESystem::buildAssemblyPlans: invalid cut-volume trial field");

            plan.cut_volume_terms.push_back(PlannedCutVolumeTerm{
                term.marker,
                term.side,
                term.test_field,
                term.trial_field,
                term.source_component_tag,
                test_field.space.get(),
                trial_field.space.get(),
                term.kernel.get(),
                &field_dof_handlers_[test_idx].getDofMap(),
                &field_dof_handlers_[trial_idx].getDofMap(),
                field_dof_offsets_[test_idx],
                field_dof_offsets_[trial_idx],
                !term.kernel->isVectorOnly(),
                !term.kernel->isMatrixOnly()});
        }

        plan.global_terms.reserve(def.global.size());
        for (const auto& kernel : def.global) {
            FE_CHECK_NOT_NULL(kernel.get(), "FESystem::buildAssemblyPlans: global kernel");
            plan.global_terms.push_back(kernel.get());
        }

        bool has_matrix_terms = false;
        bool matrix_state_independent = true;
        const auto consider_matrix_term =
            [&](const assembly::AssemblyKernel* kernel, bool matrix_capable) {
                if (!matrix_capable) {
                    return;
                }
                has_matrix_terms = true;
                matrix_state_independent =
                    matrix_state_independent &&
                    kernel != nullptr &&
                    kernel->hasStateIndependentMatrix();
            };

        for (const auto& term : plan.cell_terms) {
            consider_matrix_term(term.kernel, term.matrix_capable);
        }
        for (const auto& term : plan.boundary_terms) {
            consider_matrix_term(term.kernel, term.matrix_capable);
        }
        for (const auto& term : plan.interior_terms) {
            consider_matrix_term(term.kernel, term.matrix_capable);
        }
        for (const auto& term : plan.interface_terms) {
            consider_matrix_term(term.kernel, term.matrix_capable);
        }
        for (const auto& term : plan.cut_volume_terms) {
            consider_matrix_term(term.kernel, term.matrix_capable);
        }

        if (!plan.global_terms.empty()) {
            // Global kernels do not yet expose matrix-independence metadata, so
            // any global contribution keeps the operator on the conservative path.
            has_matrix_terms = true;
            matrix_state_independent = false;
        }

        plan.matrix_state_independent = has_matrix_terms && matrix_state_independent;
        if (core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
            core::kernelTraceLog(
                core::KernelTraceChannel::Selection,
                "FESystem::buildAssemblyPlans: operator '" + tag +
                    "' matrix_state_independent=" +
                    (plan.matrix_state_independent ? "true" : "false"));
        }
    }
}

backends::BlockLayout deriveBlockLayout(const FESystem& system, const BlockLayoutRequest& request)
{
    using backends::BlockRole;
    struct Member {
        const FieldRecord* record{nullptr};
        int start{0};
        int components{0};
        bool constraint{false};
    };
    std::vector<Member> members;
    backends::BlockLayout layout{};
    const auto& field_map = system.fieldMap();
    int offset = 0;
    for (std::size_t index = 0; index < field_map.numFields(); ++index) {
        const auto& field = field_map.getField(index);
        const int components = static_cast<int>(field.n_components);
        const auto id = system.findFieldByName(field.name);
        FE_THROW_IF(id == INVALID_FIELD_ID, InvalidStateException,
                    "deriveBlockLayout: field '" + field.name + "' of the DOF map is not registered");
        const auto& record = system.fieldRecord(id);
        members.push_back({&record, offset, components,
                           record.solver_role.value_or(SolverRole::Primary) == SolverRole::Constraint});
        layout.blocks.push_back({field.name, offset, components});
        offset += components;
    }

    // The primary run [0, split) and the constraint run [split, size).
    std::size_t split = 0;
    while (split < members.size() && !members[split].constraint) {
        ++split;
    }
    const bool runs_are_contiguous =
        split > 0 && split < members.size() &&
        std::all_of(members.begin() + static_cast<std::ptrdiff_t>(split), members.end(),
                    [](const Member& m) { return m.constraint; });
    const bool merges = split > 1 || members.size() - split > 1;
    if (request.split_by_role && runs_are_contiguous && merges) {
        const auto merged = [&](std::size_t first, std::size_t last, BlockRole role) {
            std::string name;
            for (std::size_t i = first; i < last && name.empty(); ++i) {
                name = members[i].record->solver_block;
            }
            if (last - first == 1u) {
                name = members[first].record->name;
            } else if (name.empty()) {
                for (std::size_t i = first; i < last; ++i) {
                    name += (i == first ? "" : "+") + members[i].record->name;
                }
            }
            int components = 0;
            for (std::size_t i = first; i < last; ++i) {
                components += members[i].components;
            }
            return backends::BlockDescriptor{std::move(name), members[first].start, components, role};
        };
        backends::BlockLayout grouped{};
        grouped.blocks.push_back(merged(0, split, BlockRole::PrimaryField));
        grouped.blocks.push_back(merged(split, members.size(), BlockRole::ConstraintField));
        grouped.primary_block = 0;
        grouped.constraint_block = 1;
        return grouped;
    }

    if (request.name_saddle_pair) {
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (!members[i].constraint && !layout.primary_block) {
                layout.primary_block = static_cast<int>(i);
            } else if (members[i].constraint && !layout.constraint_block) {
                layout.constraint_block = static_cast<int>(i);
            }
        }
    }
    return layout;
}

bool unknownFieldOrderHolds(const FESystem& system, std::span<const UnknownFieldOrderEntry> order, int dimension)
{
    if (system.registeredFieldCount() != order.size()) {
        return false;
    }
    for (std::size_t index = 0; index < order.size(); ++index) {
        const auto field = static_cast<FieldId>(index);
        const int components = order[index].components == 0 ? dimension : order[index].components;
        if (!system.fieldParticipatesInUnknownVector(field) || system.fieldRecord(field).components != components) {
            return false;
        }
    }
    return true;
}

int unknownFieldOrderComponents(std::span<const UnknownFieldOrderEntry> order, SolverRole role, int dimension) noexcept
{
    int total = 0;
    for (const auto& entry : order) {
        if (entry.role == role) {
            total += entry.components == 0 ? dimension : entry.components;
        }
    }
    return total;
}

namespace {

/// The reason of the lowest rank that has one, on every rank (empty when no
/// rank has one).
std::string collectiveFirstReason(const std::string& local, const CollectiveCommunicator& comm)
{
#if FE_HAS_MPI
    if (comm.size() > 1) {
        const int mine = local.empty() ? comm.size() : comm.rank();
        int first = mine;
        MPI_Allreduce(&mine, &first, 1, MPI_INT, MPI_MIN, comm.native());
        if (first == comm.size()) {
            return {};
        }
        int length = comm.rank() == first ? static_cast<int>(local.size()) : 0;
        MPI_Bcast(&length, 1, MPI_INT, first, comm.native());
        std::string out = comm.rank() == first ? local : std::string(static_cast<std::size_t>(length), ' ');
        MPI_Bcast(out.data(), length, MPI_CHAR, first, comm.native());
        return out;
    }
#endif
    return local;
}

} // namespace

void FESystem::buildCellLocalCondensations_()
{
    cell_local_condensations_.clear();
    cell_local_condensation_fallbacks_.clear();
    for (const auto& [op, fields] : cell_local_condensation_requests_) {
        const std::string where = "FESystem::setup: cell-local condensation of operator '" + op + "'";
        FE_THROW_IF(!operator_registry_.has(op), InvalidArgumentException, where + ": no such operator");
        const auto& def = operator_registry_.get(op);
        const auto is_condensed = [&](FieldId f) { return std::binary_search(fields.begin(), fields.end(), f); };
        const auto field_name = [&](FieldId f) { return field_registry_.get(f).name; };
        for (const auto f : fields) {
            FE_THROW_IF(f < 0 || static_cast<std::size_t>(f) >= field_dof_handlers_.size(), InvalidArgumentException,
                        where + ": invalid field id " + std::to_string(f));
        }
        const auto refuse_coupling = [&](FieldId test, FieldId trial, const char* kind) {
            FE_THROW_IF(is_condensed(test) || is_condensed(trial), NotImplementedException,
                        where + ": the " + kind + " term (test '" + field_name(test) + "', trial '" +
                            field_name(trial) + "') couples a cell-local field across cells");
        };
        for (const auto& term : def.interior) {
            refuse_coupling(term.test_field, term.trial_field, "interior-face");
        }
        for (const auto& term : def.interface_faces) {
            refuse_coupling(term.test_field, term.trial_field, "interface-face");
        }
        for (const auto& term : def.cut_volumes) {
            refuse_coupling(term.test_field, term.trial_field, "cut-volume");
        }
        // What the system as configured keeps the condensed solve from (not a
        // misuse of the field): the request resolves to the monolithic solve.
        std::string structural;
        if (!def.global.empty()) {
            structural = "the operator has global kernels, which may couple every cell";
        } else if (!def.interface_faces.empty() || !def.cut_volumes.empty()) {
            // The owned-cell traversal of a condensed assembly would compute a
            // single-sided interface term on ghost parent cells too.
            structural = "the operator has interface-face or cut-volume terms";
        } else if (hasBorderedGlobalFields() || hasGlobalFieldRecords(field_registry_)) {
            structural = "the system has global fields";
        } else if (!deployed_aux_entries_.empty()) {
            structural = "the system deploys auxiliary state";
        }

        // Every cell-local field holds its diagonal cell block.
        std::vector<std::pair<FieldId, FieldId>> blocks;
        for (const auto& term : def.cells) {
            if (!term.kernel) {
                continue;
            }
            if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MonolithicCell) {
                const auto* monolithic = dynamic_cast<const forms::MonolithicCellKernel*>(term.kernel.get());
                FE_CHECK_NOT_NULL(monolithic, where);
                for (std::size_t bi = 0; bi < monolithic->numBlocks(); ++bi) {
                    const auto& bs = monolithic->blockSpec(bi);
                    if (bs.want_matrix) {
                        blocks.emplace_back(bs.test_field, bs.trial_field);
                    }
                }
            } else if (term.kernel->semanticKernelKind() == assembly::SemanticKernelKind::MixedBlockSet) {
                const auto* mixed = dynamic_cast<const forms::MixedBlockKernelSet*>(term.kernel.get());
                FE_CHECK_NOT_NULL(mixed, where);
                for (std::size_t bi = 0; bi < mixed->numBlocks(); ++bi) {
                    const auto& bs = mixed->blockSpec(bi);
                    if (bs.want_matrix) {
                        blocks.emplace_back(bs.test_field, bs.trial_field);
                    }
                }
            } else if (!term.kernel->isVectorOnly()) {
                blocks.emplace_back(term.test_field, term.trial_field);
            }
        }
        for (const auto f : fields) {
            const bool diagonal = std::any_of(blocks.begin(), blocks.end(), [&](const auto& b) {
                return b.first == f && b.second == f;
            });
            FE_THROW_IF(!diagonal, InvalidArgumentException,
                        where + ": field '" + field_name(f) + "' has no diagonal cell block");
        }

        const auto& options = assembler_->getOptions();

        // The checks below read rank-local data: each is refused on every rank
        // when it fails on any (no rank is left alone in a later collective).
        const auto collective = activeCollectiveCommunicator(dof_handler_);
        auto any_rank = [collective](bool local) { return collectiveAnyTrue(local, collective); };
        const auto refuseOnEveryRank = [&](const std::string& local_failure) {
            if (any_rank(!local_failure.empty())) {
                FE_THROW(NotImplementedException,
                         local_failure.empty() ? where + ": refused on another rank" : local_failure);
            }
        };
        if (structural.empty() && (options.threading != assembly::ThreadingStrategy::Sequential ||
                                   options.num_threads > 1 || options.use_coloring)) {
            structural = "the assembly is threaded (the condensed assembly runs on one assembly thread)";
        }

        std::vector<std::pair<GlobalIndex, GlobalIndex>> ranges;
        std::string constraint_failure;
        for (const auto f : fields) {
            const auto offset = field_dof_offsets_[static_cast<std::size_t>(f)];
            const auto count = field_dof_handlers_[static_cast<std::size_t>(f)].getNumDofs();
            ranges.emplace_back(offset, offset + count);
            for (GlobalIndex dof = offset; dof < offset + count && constraint_failure.empty(); ++dof) {
                if (affine_constraints_.isConstrained(dof)) {
                    constraint_failure = where + ": a constraint holds DOF " + std::to_string(dof) +
                                         " of the cell-local field '" + field_name(f) + "'";
                }
            }
        }
        refuseOnEveryRank(constraint_failure);
        const auto n_cells = meshAccess().numCells();
        std::vector<std::vector<GlobalIndex>> cell_dofs(static_cast<std::size_t>(n_cells));
        for (GlobalIndex cell = 0; cell < n_cells; ++cell) {
            auto& dofs = cell_dofs[static_cast<std::size_t>(cell)];
            for (const auto f : fields) {
                const auto offset = field_dof_offsets_[static_cast<std::size_t>(f)];
                for (const auto local : field_dof_handlers_[static_cast<std::size_t>(f)].getDofMap().getCellDofs(cell)) {
                    dofs.push_back(local + offset);
                }
            }
        }
        const auto row_owner = options.row_owner_rank;
        const auto* dof_map = &dof_handler_.getDofMap();
        auto owner_of = [row_owner, dof_map](GlobalIndex row) {
            if (row_owner) {
                const int owner = row_owner(row);
                if (owner >= 0) {
                    return owner;
                }
            }
            return dof_map->getDofOwner(row);
        };
        auto owns_row = [row_owner, dof_map](GlobalIndex row) {
            if (row_owner) {
                const int owner = row_owner(row);
                if (owner >= 0) {
                    return owner == dof_map->myRank();
                }
            }
            return dof_map->isOwnedDof(row);
        };
        std::shared_ptr<CellLocalCondensation> condensation;
        std::string construction_failure;
        try {
            condensation = std::make_shared<CellLocalCondensation>(fields, std::move(ranges), cell_dofs,
                                                                   std::move(owns_row), any_rank);
        } catch (const std::exception& e) {
            construction_failure = e.what();
        }
        refuseOnEveryRank(construction_failure);
        if (const auto reason = collectiveFirstReason(structural, collective); !reason.empty()) {
            resolveCellLocalCondensationToMonolithic(op, reason);
            continue;
        }
        // Each cell is condensed by the rank that computes it in a condensed
        // assembly (its owner); the rows it does not own go to their owners.
        const auto* mesh = &meshAccess();
        condensation->setRouting(collective, owner_of, [mesh](std::size_t cell) {
            return mesh->isOwnedCell(static_cast<GlobalIndex>(cell));
        });
        cell_local_condensations_[op] = std::move(condensation);
    }
}

} // namespace systems
} // namespace FE
} // namespace svmp
