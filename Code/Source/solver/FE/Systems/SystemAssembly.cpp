/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/SystemAssembly.h"
#include "Systems/CellLocalCondensation.h"
#include "Systems/BorderedGlobalViews.h"

#include "Systems/FESystem.h"
#include "Auxiliary/AuxiliaryStateManager.h"
#include "Auxiliary/AuxiliaryInputRegistry.h"
#include "Auxiliary/AuxiliaryMultirateScheduler.h"
#include "Auxiliary/AuxiliaryOperatorRegistry.h"
#include "Systems/ExactAccumulator.h"
#include "Systems/GlobalKernel.h"
#include "Systems/SystemsExceptions.h"
#include "Systems/TimeSeries.h"

#include "Assembly/Assembler.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/AssemblyKernel.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/TimeIntegrationContext.h"

#include "Forms/FormKernels.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/JIT/ExternalCalls.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Backends/FSILS/FsilsMatrix.h"
#include "Core/KernelTrace.h"
#include "Core/Logger.h"
#include "Core/LogRecord.h"
#include "LevelSet/LevelSetRecordLabels.h"
#include "Core/Alignment.h"
#include "Core/AlignedAllocator.h"
#include "Core/FEConfig.h"
#include "Core/MpiCollectiveTrace.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if FE_HAS_MPI
#  include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace systems {

namespace {

void coordinateAssemblyPreflightFailure(
    const FESystem& system,
    const std::exception_ptr& local_exception,
    std::string_view phase)
{
    static_cast<void>(system);
    bool any_failed = local_exception != nullptr;
#if FE_HAS_MPI
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized != 0) {
        MPI_Finalized(&finalized);
    }
    if (initialized != 0 && finalized == 0) {
        const auto communicator =
            system.activeMpiCommunicator();
        int world_size = 1;
        MPI_Comm_size(communicator, &world_size);
        if (world_size > 1) {
            const int local_ok =
                local_exception == nullptr ? 1 : 0;
            int all_ok = 0;
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemAssembly::coordinateAssemblyPreflightFailure",
                1,
                MPI_INT,
                MPI_MIN,
                communicator);
            MPI_Allreduce(
                &local_ok,
                &all_ok,
                1,
                MPI_INT,
                MPI_MIN,
                communicator);
            debug::traceMpiCollective(
                "after",
                sequence,
                "SystemAssembly::coordinateAssemblyPreflightFailure",
                1,
                MPI_INT,
                MPI_MIN,
                communicator);
            any_failed = all_ok == 0;
        }
    }
#endif
    if (!any_failed) {
        return;
    }
    if (local_exception != nullptr) {
        std::rethrow_exception(local_exception);
    }
    throw std::runtime_error(
        "FESystem: diagnostic=distributed_assembly_preflight_failure phase='" +
        std::string(phase) +
        "' another communicator rank rejected its local assembly state");
}

void requireConsistentAssemblyRequest(
    const FESystem& system,
    const AssemblyRequest& request)
{
    static_cast<void>(system);
    static_cast<void>(request);
#if FE_HAS_MPI
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized != 0) {
        MPI_Finalized(&finalized);
    }
    if (initialized == 0 || finalized != 0) {
        return;
    }

    const auto communicator =
        system.activeMpiCommunicator();
    if (communicator == MPI_COMM_NULL) {
        return;
    }
    int world_size = 1;
    MPI_Comm_size(communicator, &world_size);
    if (world_size <= 1) {
        return;
    }

    constexpr std::uint64_t offset =
        14695981039346656037ull;
    constexpr std::uint64_t prime =
        1099511628211ull;
    std::uint64_t digest = offset;
    const auto mix_byte = [&](std::uint8_t value) {
        digest ^= value;
        digest *= prime;
    };
    const auto mix_u64 = [&](std::uint64_t value) {
        for (unsigned int byte = 0u;
             byte < 8u;
             ++byte) {
            mix_byte(static_cast<std::uint8_t>(
                (value >> (byte * 8u)) &
                std::uint64_t{0xffu}));
        }
    };
    mix_u64(static_cast<std::uint64_t>(
        request.op.size()));
    for (const unsigned char character : request.op) {
        mix_byte(character);
    }
    const std::array<bool, 10> flags{{
        request.want_matrix,
        request.want_vector,
        request.zero_outputs,
        request.assemble_boundary_terms,
        request.assemble_interior_face_terms,
        request.assemble_interface_face_terms,
        request.assemble_global_terms,
        request.suppress_constraint_inhomogeneity,
        request.is_nonlinear_iteration,
        request.suppress_auxiliary_coupling_assembly,
    }};
    for (const bool flag : flags) {
        mix_byte(flag ? std::uint8_t{1u}
                      : std::uint8_t{0u});
    }

    const std::uint64_t local_shape[2]{
        static_cast<std::uint64_t>(
            request.op.size()),
        digest};
    std::uint64_t minimum_shape[2]{};
    std::uint64_t maximum_shape[2]{};
    const auto reduce =
        [&](std::uint64_t* reduced,
            MPI_Op operation) {
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemAssembly::requireConsistentAssemblyRequest",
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
                "SystemAssembly::requireConsistentAssemblyRequest",
                2,
                MPI_UINT64_T,
                operation,
                communicator);
        };
    reduce(minimum_shape, MPI_MIN);
    reduce(maximum_shape, MPI_MAX);
    FE_THROW_IF(
        minimum_shape[0] != maximum_shape[0] ||
            minimum_shape[1] !=
                maximum_shape[1],
        InvalidArgumentException,
        "assembleOperator: assembly request differs across "
        "communicator ranks");
#endif
}

void requireConsistentPartitionedAuxiliaryAdvance(
    const FESystem& system,
    double state_time,
    double state_dt,
    bool has_partitioned_auxiliary,
    bool needs_partitioned_auxiliary_advance,
    std::uint64_t partitioned_auxiliary_count,
    std::uint64_t partitioned_auxiliary_digest)
{
    static_cast<void>(system);
    static_cast<void>(state_time);
    static_cast<void>(state_dt);
    static_cast<void>(
        has_partitioned_auxiliary);
    static_cast<void>(
        needs_partitioned_auxiliary_advance);
    static_cast<void>(
        partitioned_auxiliary_count);
    static_cast<void>(
        partitioned_auxiliary_digest);
#if FE_HAS_MPI
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized != 0) {
        MPI_Finalized(&finalized);
    }
    if (initialized == 0 || finalized != 0) {
        return;
    }

    const auto communicator =
        system.dofHandler().mpiComm();
    int world_size = 1;
    MPI_Comm_size(communicator, &world_size);
    if (world_size <= 1) {
        return;
    }

    const int local_flags[3]{
        std::isfinite(state_time) &&
                std::isfinite(state_dt) &&
                std::isfinite(
                    static_cast<Real>(state_time)) &&
                std::isfinite(
                    static_cast<Real>(state_dt))
            ? 1
            : 0,
        has_partitioned_auxiliary ? 1 : 0,
        needs_partitioned_auxiliary_advance
            ? 1
            : 0};
    int minimum_flags[3]{};
    int maximum_flags[3]{};
    const auto reduce_flags =
        [&](int* reduced,
            MPI_Op operation) {
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemAssembly::requireConsistentPartitionedAuxiliaryAdvanceFlags",
                3,
                MPI_INT,
                operation,
                communicator);
            MPI_Allreduce(
                local_flags,
                reduced,
                3,
                MPI_INT,
                operation,
                communicator);
            debug::traceMpiCollective(
                "after",
                sequence,
                "SystemAssembly::requireConsistentPartitionedAuxiliaryAdvanceFlags",
                3,
                MPI_INT,
                operation,
                communicator);
        };
    reduce_flags(minimum_flags, MPI_MIN);
    reduce_flags(maximum_flags, MPI_MAX);
    FE_THROW_IF(
        minimum_flags[0] == 0,
        InvalidArgumentException,
        "assembleOperator: state time and dt must be finite "
        "on every communicator rank");
    const double local_time_state[2]{
        state_time == 0.0 ? 0.0 : state_time,
        state_dt == 0.0 ? 0.0 : state_dt};
    double minimum_time_state[2]{};
    double maximum_time_state[2]{};
    const auto reduce_time_state =
        [&](double* reduced,
            MPI_Op operation) {
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemAssembly::requireConsistentPartitionedAuxiliaryAdvanceTime",
                2,
                MPI_DOUBLE,
                operation,
                communicator);
            MPI_Allreduce(
                local_time_state,
                reduced,
                2,
                MPI_DOUBLE,
                operation,
                communicator);
            debug::traceMpiCollective(
                "after",
                sequence,
                "SystemAssembly::requireConsistentPartitionedAuxiliaryAdvanceTime",
                2,
                MPI_DOUBLE,
                operation,
                communicator);
        };
    reduce_time_state(
        minimum_time_state, MPI_MIN);
    reduce_time_state(
        maximum_time_state, MPI_MAX);

    const std::uint64_t local_deployment_shape[2]{
        partitioned_auxiliary_count,
        partitioned_auxiliary_digest};
    std::uint64_t minimum_deployment_shape[2]{};
    std::uint64_t maximum_deployment_shape[2]{};
    const auto reduce_deployment_shape =
        [&](std::uint64_t* reduced,
            MPI_Op operation) {
            const auto sequence =
                debug::nextMpiCollectiveTraceSeq();
            debug::traceMpiCollective(
                "before",
                sequence,
                "SystemAssembly::requireConsistentPartitionedAuxiliaryAdvanceDeployment",
                2,
                MPI_UINT64_T,
                operation,
                communicator);
            MPI_Allreduce(
                local_deployment_shape,
                reduced,
                2,
                MPI_UINT64_T,
                operation,
                communicator);
            debug::traceMpiCollective(
                "after",
                sequence,
                "SystemAssembly::requireConsistentPartitionedAuxiliaryAdvanceDeployment",
                2,
                MPI_UINT64_T,
                operation,
                communicator);
        };
    reduce_deployment_shape(
        minimum_deployment_shape, MPI_MIN);
    reduce_deployment_shape(
        maximum_deployment_shape, MPI_MAX);

    FE_THROW_IF(
        minimum_time_state[0] !=
                maximum_time_state[0] ||
            minimum_time_state[1] !=
                maximum_time_state[1],
        InvalidArgumentException,
        "assembleOperator: state time or dt differs across "
        "communicator ranks");
    FE_THROW_IF(
        minimum_flags[1] != maximum_flags[1],
        InvalidStateException,
        "assembleOperator: partitioned auxiliary deployment "
        "differs across communicator ranks");
    FE_THROW_IF(
        minimum_flags[2] != maximum_flags[2],
        InvalidStateException,
        "assembleOperator: partitioned auxiliary advance "
        "decision differs across communicator ranks");
    FE_THROW_IF(
        minimum_deployment_shape[0] !=
                maximum_deployment_shape[0] ||
            minimum_deployment_shape[1] !=
                maximum_deployment_shape[1],
        InvalidStateException,
        "assembleOperator: active partitioned auxiliary deployment "
        "table differs across communicator ranks");
#endif
}

struct ProcessMemorySnapshot {
    long vm_kb{-1};
    long rss_kb{-1};
};

class ScopedAssemblyDiagnosticContext final {
public:
    ScopedAssemblyDiagnosticContext(
        assembly::Assembler& assembler,
        const assembly::AssemblyDiagnosticContext* context) noexcept
        : assembler_(assembler)
    {
        if (context == nullptr) {
            assembler_.clearAssemblyDiagnosticContext();
        } else {
            assembler_.setAssemblyDiagnosticContext(*context);
        }
    }

    ~ScopedAssemblyDiagnosticContext()
    {
        assembler_.clearAssemblyDiagnosticContext();
    }

    ScopedAssemblyDiagnosticContext(const ScopedAssemblyDiagnosticContext&) = delete;
    ScopedAssemblyDiagnosticContext& operator=(
        const ScopedAssemblyDiagnosticContext&) = delete;

private:
    assembly::Assembler& assembler_;
};

ProcessMemorySnapshot readProcessMemorySnapshot()
{
    ProcessMemorySnapshot snapshot;
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        std::istringstream fields(line);
        std::string key;
        long value = -1;
        std::string unit;
        if (!(fields >> key >> value >> unit)) {
            continue;
        }
        if (key == "VmSize:") {
            snapshot.vm_kb = value;
        } else if (key == "VmRSS:") {
            snapshot.rss_kb = value;
        }
    }
    return snapshot;
}

class CompositeCutVolumeCellKernel final : public assembly::AssemblyKernel {
public:
    struct Term {
        assembly::AssemblyKernel* kernel{nullptr};
        bool want_matrix{false};
        bool want_vector{false};
    };

    explicit CompositeCutVolumeCellKernel(std::vector<Term> terms)
        : terms_(std::move(terms))
    {
        for (const auto& term : terms_) {
            FE_CHECK_NOT_NULL(term.kernel, "CompositeCutVolumeCellKernel: kernel");
            want_matrix_ = want_matrix_ || term.want_matrix;
            want_vector_ = want_vector_ || term.want_vector;
            required_data_ |= term.kernel->getRequiredData();
            max_temporal_derivative_order_ =
                std::max(max_temporal_derivative_order_,
                         term.kernel->maxTemporalDerivativeOrder());
            has_explicit_time_dependency_ =
                has_explicit_time_dependency_ ||
                term.kernel->hasExplicitTimeDependency();
            mergeFieldRequirements(term.kernel->fieldRequirements());
        }
    }

    [[nodiscard]] assembly::RequiredData getRequiredData() const override
    {
        return required_data_;
    }

    [[nodiscard]] std::vector<assembly::FieldRequirement> fieldRequirements() const override
    {
        return field_requirements_;
    }

    [[nodiscard]] assembly::MaterialStateSpec materialStateSpec() const noexcept override
    {
        return {};
    }

    [[nodiscard]] std::vector<params::Spec> parameterSpecs() const override
    {
        std::vector<params::Spec> specs;
        for (const auto& term : terms_) {
            auto term_specs = term.kernel->parameterSpecs();
            specs.insert(specs.end(), term_specs.begin(), term_specs.end());
        }
        return specs;
    }

    void resolveParameterSlots(
        const std::function<std::optional<std::uint32_t>(std::string_view)>& slot_of_real_param) override
    {
        for (auto& term : terms_) {
            term.kernel->resolveParameterSlots(slot_of_real_param);
        }
    }

    void resolveInlinableConstitutives() override
    {
        for (auto& term : terms_) {
            term.kernel->resolveInlinableConstitutives();
        }
    }

    [[nodiscard]] bool hasCell() const noexcept override { return true; }

    void computeCell(const assembly::AssemblyContext& ctx,
                     assembly::KernelOutput& output) override
    {
        output.reserve(ctx.numTestDofs(), ctx.numTrialDofs(),
                       want_matrix_, want_vector_);
        output.clear();

        // Per-thread scratch: threaded assembly calls one kernel object from
        // several threads (FE/Docs/ThreadedAssembly.md).
        thread_local assembly::KernelOutput scratch;
        for (const auto& term : terms_) {
            scratch.reserve(ctx.numTestDofs(), ctx.numTrialDofs(),
                            term.want_matrix, term.want_vector);
            scratch.clear();
            term.kernel->computeCell(ctx, scratch);
            accumulateOutput(ctx, output, term, scratch);
        }
    }

    [[nodiscard]] std::string name() const override
    {
        return "CompositeCutVolumeCellKernel";
    }

    [[nodiscard]] int maxTemporalDerivativeOrder() const noexcept override
    {
        return max_temporal_derivative_order_;
    }

    [[nodiscard]] bool hasExplicitTimeDependency() const noexcept override
    {
        return has_explicit_time_dependency_;
    }

    [[nodiscard]] bool isMatrixOnly() const noexcept override
    {
        return want_matrix_ && !want_vector_;
    }

    [[nodiscard]] bool isVectorOnly() const noexcept override
    {
        return want_vector_ && !want_matrix_;
    }

private:
    void mergeFieldRequirements(
        const std::vector<assembly::FieldRequirement>& requirements)
    {
        for (const auto& req : requirements) {
            auto it = std::find_if(
                field_requirements_.begin(),
                field_requirements_.end(),
                [&](const auto& existing) {
                    return existing.field == req.field;
                });
            if (it == field_requirements_.end()) {
                field_requirements_.push_back(req);
            } else {
                it->required |= req.required;
            }
        }
    }

    static void accumulateOutput(const assembly::AssemblyContext& ctx,
                                 assembly::KernelOutput& output,
                                 const Term& term,
                                 const assembly::KernelOutput& term_output)
    {
        if (term.want_matrix && term_output.has_matrix) {
            FE_THROW_IF(term_output.local_matrix.size() != output_matrix_size(ctx),
                        InvalidStateException,
                        "CompositeCutVolumeCellKernel: matrix block size mismatch");
            for (std::size_t i = 0; i < term_output.local_matrix.size(); ++i) {
                output.local_matrix[i] += term_output.local_matrix[i];
            }
        }
        if (term.want_vector && term_output.has_vector) {
            FE_THROW_IF(term_output.local_vector.size() !=
                            static_cast<std::size_t>(ctx.numTestDofs()),
                        InvalidStateException,
                        "CompositeCutVolumeCellKernel: vector block size mismatch");
            for (std::size_t i = 0; i < term_output.local_vector.size(); ++i) {
                output.local_vector[i] += term_output.local_vector[i];
            }
        }
    }

    [[nodiscard]] static std::size_t output_matrix_size(
        const assembly::AssemblyContext& ctx) noexcept
    {
        return static_cast<std::size_t>(ctx.numTestDofs()) *
               static_cast<std::size_t>(ctx.numTrialDofs());
    }

    std::vector<Term> terms_{};
    assembly::RequiredData required_data_{assembly::RequiredData::None};
    std::vector<assembly::FieldRequirement> field_requirements_{};
    int max_temporal_derivative_order_{0};
    bool has_explicit_time_dependency_{false};
    bool want_matrix_{false};
    bool want_vector_{false};
};

class ParticipantFilteredMeshAccess final : public assembly::IMeshAccess {
public:
    ParticipantFilteredMeshAccess(const assembly::IMeshAccess& base,
                                  const MeshParticipantInfo& participant)
        : base_(base), participant_(participant)
    {
    }

    [[nodiscard]] GlobalIndex numCells() const override { return base_.numCells(); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        GlobalIndex count = 0;
        forEachOwnedCell([&](GlobalIndex) { ++count; });
        return count;
    }
    [[nodiscard]] GlobalIndex numVertices() const override { return base_.numVertices(); }
    [[nodiscard]] GlobalIndex numOwnedVertices() const override { return base_.numOwnedVertices(); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return base_.numBoundaryFaces(); }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return base_.numInteriorFaces(); }
    [[nodiscard]] int dimension() const override { return base_.dimension(); }
    [[nodiscard]] bool revisionTrackingAvailable() const override
    {
        return base_.revisionTrackingAvailable();
    }
    [[nodiscard]] std::uint64_t geometryRevision() const override
    {
        return base_.geometryRevision();
    }
    [[nodiscard]] std::uint64_t topologyRevision() const override
    {
        return base_.topologyRevision();
    }
    [[nodiscard]] std::uint64_t ownershipRevision() const override
    {
        return base_.ownershipRevision();
    }
    [[nodiscard]] std::uint64_t numberingRevision() const override
    {
        return base_.numberingRevision();
    }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override
    {
        return base_.fieldLayoutRevision();
    }
    [[nodiscard]] std::uint64_t labelRevision() const override
    {
        return base_.labelRevision();
    }
    [[nodiscard]] std::uint64_t activeConfigurationEpoch() const override
    {
        return base_.activeConfigurationEpoch();
    }
    [[nodiscard]] std::uint64_t coordinateConfigurationKey() const override
    {
        return base_.coordinateConfigurationKey();
    }
    [[nodiscard]] bool cellIdsAreDense() const override { return base_.cellIdsAreDense(); }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override
    {
        return containsCell(cell_id) && base_.isOwnedCell(cell_id);
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex cell_id) const override
    {
        return base_.getCellType(cell_id);
    }
    [[nodiscard]] int getCellGeometryOrder(GlobalIndex cell_id) const override
    {
        return base_.getCellGeometryOrder(cell_id);
    }
    [[nodiscard]] int getCellDomainId(GlobalIndex cell_id) const override
    {
        return base_.getCellDomainId(cell_id);
    }
    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        base_.getCellNodes(cell_id, nodes);
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return base_.getNodeCoordinates(node_id);
    }
    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        base_.getCellCoordinates(cell_id, coords);
    }
    [[nodiscard]] bool supportsCoordinateFrame(assembly::CoordinateFrame frame) const override
    {
        return base_.supportsCoordinateFrame(frame);
    }
    void getCellCoordinates(GlobalIndex cell_id,
                            assembly::CoordinateFrame frame,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        base_.getCellCoordinates(cell_id, frame, coords);
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id,
                                               GlobalIndex cell_id) const override
    {
        return base_.getLocalFaceIndex(face_id, cell_id);
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex face_id) const override
    {
        return base_.getBoundaryFaceMarker(face_id);
    }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex face_id) const override
    {
        return base_.getInteriorFaceCells(face_id);
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex cell = participant_.cell_offset;
             cell < participant_.cell_offset + participant_.num_cells;
             ++cell) {
            callback(cell);
        }
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        base_.forEachOwnedCell([&](GlobalIndex cell_id) {
            if (containsCell(cell_id)) {
                callback(cell_id);
            }
        });
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        base_.forEachBoundaryFace(marker, [&](GlobalIndex face_id, GlobalIndex cell_id) {
            if (containsCell(cell_id)) {
                callback(face_id, cell_id);
            }
        });
    }
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override
    {
        base_.forEachInteriorFace(
            [&](GlobalIndex face_id, GlobalIndex cell_minus, GlobalIndex cell_plus) {
                if (containsCell(cell_minus) && containsCell(cell_plus)) {
                    callback(face_id, cell_minus, cell_plus);
                }
            });
    }

private:
    [[nodiscard]] bool containsCell(GlobalIndex cell_id) const noexcept
    {
        return cell_id >= participant_.cell_offset &&
               cell_id < participant_.cell_offset + participant_.num_cells;
    }

    const assembly::IMeshAccess& base_;
    const MeshParticipantInfo& participant_;
};

[[nodiscard]] const char* cutIntegrationSideName(geometry::CutIntegrationSide side) noexcept
{
    switch (side) {
    case geometry::CutIntegrationSide::Negative:
        return "Negative";
    case geometry::CutIntegrationSide::Positive:
        return "Positive";
    case geometry::CutIntegrationSide::Interface:
        return "Interface";
    }
    return "Unknown";
}

[[nodiscard]] bool cutVolumeRowProvenanceDiagnosticEnabled() noexcept
{
    static const bool enabled =
        environment::enabled("SVMP_FE_CUT_VOLUME_ROW_PROVENANCE_DIAGNOSTIC");
    return enabled;
}

[[nodiscard]] std::string cutVolumeRowProvenanceOperatorFilter()
{
    static const std::string value = []() {
        const char* raw =
            environment::value("SVMP_FE_CUT_VOLUME_ROW_PROVENANCE_OPERATOR");
        return raw == nullptr ? std::string{} : std::string(raw);
    }();
    return value;
}

[[nodiscard]] bool cutVolumeRowProvenanceOperatorMatches(
    const std::string& op,
    const std::string& filter)
{
    if (filter.empty()) {
        return true;
    }
    std::size_t begin = 0u;
    while (begin <= filter.size()) {
        const auto end = filter.find_first_of("|,", begin);
        const auto count =
            end == std::string::npos ? std::string::npos : end - begin;
        const auto token = filter.substr(begin, count);
        if (token == op) {
            return true;
        }
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1u;
    }
    return false;
}

[[nodiscard]] std::size_t cutVolumeRowProvenanceMaxRules() noexcept
{
    static const std::size_t value = []() noexcept {
        const char* raw =
            environment::value("SVMP_FE_CUT_VOLUME_ROW_PROVENANCE_MAX_RULES");
        if (raw == nullptr || raw[0] == '\0') {
            return std::size_t{0};
        }
        char* end = nullptr;
        const auto parsed = std::strtoull(raw, &end, 10);
        if (end == raw) {
            return std::size_t{0};
        }
        return static_cast<std::size_t>(parsed);
    }();
    return value;
}

[[nodiscard]] std::string joinDofsWithOffset(
    std::span<const GlobalIndex> dofs,
    GlobalIndex offset)
{
    if (dofs.empty()) {
        return "none";
    }
    std::ostringstream oss;
    for (std::size_t i = 0; i < dofs.size(); ++i) {
        if (i > 0u) {
            oss << "|";
        }
        oss << (dofs[i] + offset);
    }
    return oss.str();
}

void logCutVolumeRowProvenanceDiagnostics(
    const FESystem& system,
    const assembly::IMeshAccess& mesh,
    const assembly::CutIntegrationContext& cut_context,
    int marker,
    geometry::CutIntegrationSide side,
    const std::string& test_field_name,
    const std::string& trial_field_name,
    const std::string& source_component_tag,
    const dofs::DofMap* row_dof_map,
    const dofs::DofMap* col_dof_map,
    GlobalIndex row_dof_offset,
    GlobalIndex col_dof_offset,
    const std::string& op,
    bool want_matrix,
    bool want_vector)
{
    if (!cutVolumeRowProvenanceDiagnosticEnabled()) {
        return;
    }
    const auto& records = level_set::levelSetRecordLabels(system);
    const auto op_filter = cutVolumeRowProvenanceOperatorFilter();
    if (!cutVolumeRowProvenanceOperatorMatches(op, op_filter)) {
        return;
    }
    if (row_dof_map == nullptr || col_dof_map == nullptr) {
        return;
    }

    const auto& rules = cut_context.volumeRules();
    const auto& metadata = cut_context.metadata();
    const auto indexed_rule_indices =
        cut_context.generatedVolumeRuleIndexSpanForMarkerAndSide(
            marker,
            side);
    const bool use_indexed_rules = !indexed_rule_indices.empty();
    const auto iteration_count =
        use_indexed_rules ? indexed_rule_indices.size() : rules.size();
    const auto max_rules = cutVolumeRowProvenanceMaxRules();
    std::size_t emitted_rules = 0u;
    std::size_t skipped_rules = 0u;

    for (std::size_t ordinal = 0u; ordinal < iteration_count; ++ordinal) {
        if (max_rules > 0u && emitted_rules >= max_rules) {
            break;
        }
        const auto rule_index = use_indexed_rules ? indexed_rule_indices[ordinal]
                                                  : ordinal;
        if (rule_index >= rules.size()) {
            ++skipped_rules;
            continue;
        }
        const auto& rule = rules[rule_index];
        if (!use_indexed_rules &&
            (rule.kind != geometry::CutQuadratureKind::Volume ||
             rule.provenance.marker != marker ||
             rule.side != side)) {
            continue;
        }

        GlobalIndex cell_id =
            static_cast<GlobalIndex>(rule.provenance.parent_entity);
        if (rule_index < metadata.size() &&
            metadata[rule_index].parent_entity >= 0) {
            cell_id =
                static_cast<GlobalIndex>(metadata[rule_index].parent_entity);
        }
        if (cell_id < 0 || cell_id >= mesh.numCells() ||
            cell_id >= row_dof_map->getNumCells() ||
            cell_id >= col_dof_map->getNumCells()) {
            ++skipped_rules;
            continue;
        }

        const auto row_dofs = row_dof_map->getCellDofs(cell_id);
        const auto col_dofs = col_dof_map->getCellDofs(cell_id);
        const auto& rule_metadata =
            rule_index < metadata.size() ? &metadata[rule_index] : nullptr;

        svmp::FE::LogRecord provenance("CutVolumeAssembly", "cut-volume row provenance");
        provenance.diagnostic("cut_volume_row_provenance")
            .text("status", "ok")
            .quoted("op", op)
            .quoted("source_component", source_component_tag)
            .value("marker", marker)
            .value("side", cutIntegrationSideName(side))
            .quoted("test", test_field_name)
            .quoted("trial", trial_field_name)
            .value("want_matrix", (want_matrix ? 1 : 0))
            .value("want_vector", (want_vector ? 1 : 0))
            .value("rule_index", rule_index)
            .value("parent_cell", cell_id)
            .value("full_cell", (rule.full_cell_equivalent ? 1 : 0))
            .value("volume_fraction", rule.volume_fraction)
            .value("measure", rule.measure)
            .value("parent_measure", rule.parent_measure)
            .value("quadrature_points", rule.points.size())
            .value("source_revision", (rule_metadata == nullptr ? 0u : rule_metadata->source_value_revision))
            .value(records.snapshot_revision, (rule_metadata == nullptr ? 0u : rule_metadata->level_set_snapshot_revision_key))
            .value("cut_topology_revision", (rule_metadata == nullptr ? 0u : rule_metadata->cut_topology_revision))
            .value("quadrature_policy_key", (rule_metadata == nullptr ? 0u : rule_metadata->quadrature_policy_key))
            .value("row_dofs", joinDofsWithOffset(row_dofs, row_dof_offset))
            .value("col_dofs", joinDofsWithOffset(col_dofs, col_dof_offset));
        svmp::FE::logRecord(provenance);
        ++emitted_rules;
    }

    svmp::FE::LogRecord summary("CutVolumeAssembly", "cut-volume row provenance summary");
    summary.diagnostic("cut_volume_row_provenance_summary")
        .text("status", "ok")
        .quoted("op", op)
        .quoted("source_component", source_component_tag)
        .value("marker", marker)
        .value("side", cutIntegrationSideName(side))
        .quoted("test", test_field_name)
        .quoted("trial", trial_field_name)
        .value("emitted_rules", emitted_rules)
        .value("skipped_rules", skipped_rules)
        .value("total_rule_slots", iteration_count)
        .value("max_rules", max_rules);
    svmp::FE::logRecord(summary);
}

void logCutVolumeAssemblyDiagnostics(const FESystem& system,
                                     const assembly::CutIntegrationContext& cut_context,
                                     int marker,
                                     geometry::CutIntegrationSide side)
{
    // INFO only: the rule statistics below exist only for this line.
    if (Logger::instance().get_level() > LogLevel::INFO) {
        return;
    }
    const auto& records = level_set::levelSetRecordLabels(system);
    const auto diagnostics =
        cut_context.generatedVolumeDiagnosticsForMarkerAndSide(marker, side);

    svmp::FE::logRecord(
        svmp::FE::LogRecord("CutVolumeAssembly", "cut-volume active-domain diagnostics")
            .diagnostic("cut_volume_assembly")
            .value("marker", marker)
            .value("side", cutIntegrationSideName(side))
            .value(records.active_volume, diagnostics.active_volume)
            .value(records.cut_cell_active_volume, diagnostics.cut_cell_active_volume)
            .value(records.full_cell_active_volume, diagnostics.full_cell_active_volume)
            .value("rules", diagnostics.rule_count)
            .value("cut_cell_rules", diagnostics.cut_cell_rules)
            .value("full_cell_rules", diagnostics.full_cell_rules)
            .value("quadrature_points", diagnostics.quadrature_points)
            .value("null_rules", diagnostics.null_rules)
            .value("zero_quadrature_rules", diagnostics.zero_quadrature_rules)
            .value("nonfinite_measure_rules", diagnostics.nonfinite_measure_rules)
            .value("negative_measure_rules", diagnostics.negative_measure_rules)
            .value("nonfinite_volume_fraction_rules", diagnostics.nonfinite_volume_fraction_rules)
            .value("min_rule_measure", diagnostics.min_rule_measure)
            .value("max_rule_measure", diagnostics.max_rule_measure)
            .value("min_volume_fraction", diagnostics.min_volume_fraction)
            .value("max_volume_fraction", diagnostics.max_volume_fraction)
            .value("min_exact_order", diagnostics.min_exact_order)
            .value("max_exact_order", diagnostics.max_exact_order));
}

#if FE_HAS_MPI
constexpr std::uint64_t kBorderedConsistencyHashSeed = 1469598103934665603ULL;

[[nodiscard]] std::uint64_t mixBorderedConsistencyHash(std::uint64_t hash,
                                                       std::uint64_t value) noexcept
{
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
    return hash;
}

template <class T>
void hashBorderedConsistencyBytes(std::uint64_t& hash, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        hash = mixBorderedConsistencyHash(hash, static_cast<std::uint64_t>(bytes[i]));
    }
}

template <class T>
void hashBorderedConsistencySpan(std::uint64_t& hash, std::span<const T> values)
{
    hashBorderedConsistencyBytes(hash, values.size());
    for (const auto& value : values) {
        hashBorderedConsistencyBytes(hash, value);
    }
}

void hashBorderedConsistencyString(std::uint64_t& hash, const std::string& value)
{
    hashBorderedConsistencyBytes(hash, value.size());
    for (const char ch : value) {
        hashBorderedConsistencyBytes(hash, ch);
    }
}

[[nodiscard]] bool borderedCouplingShapeConsistentAcrossRanks(
    const FESystem::BorderedCouplingData& bc,
    bool sync_matrix_terms,
    bool sync_vector_terms,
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

    std::uint64_t local_hash = kBorderedConsistencyHashSeed;
    hashBorderedConsistencyBytes(local_hash, bc.active);
    hashBorderedConsistencyBytes(local_hash, sync_matrix_terms);
    hashBorderedConsistencyBytes(local_hash, sync_vector_terms);
    hashBorderedConsistencyBytes(local_hash, bc.globally_reduced);
    hashBorderedConsistencyBytes(local_hash, bc.aux_self_terms_replicated);
    hashBorderedConsistencyBytes(local_hash, bc.n_aux);
    hashBorderedConsistencyBytes(local_hash, bc.n_field_dofs);
    hashBorderedConsistencyBytes(local_hash, bc.D.size());
    hashBorderedConsistencyBytes(local_hash, bc.g.size());
    hashBorderedConsistencyBytes(local_hash, bc.B.size());
    hashBorderedConsistencyBytes(local_hash, bc.Ct.size());
    hashBorderedConsistencyBytes(local_hash, bc.dF_dxdot.size());
    hashBorderedConsistencySpan(local_hash, std::span<const int>(bc.aux_row_owner_ranks));
    hashBorderedConsistencySpan(local_hash, std::span<const char>(bc.aux_row_owner_routed));
    hashBorderedConsistencyBytes(local_hash, bc.aux_variable_kinds.size());
    for (const auto kind : bc.aux_variable_kinds) {
        hashBorderedConsistencyBytes(local_hash, static_cast<std::uint8_t>(kind));
    }
    hashBorderedConsistencyBytes(local_hash, bc.aux_blocks.size());
    for (const auto& block : bc.aux_blocks) {
        hashBorderedConsistencyString(local_hash, block.name);
        hashBorderedConsistencyBytes(local_hash, block.dim);
    }

    int local_count = 0;
    local_count += 1;
    local_count += 5;
    local_count += static_cast<int>(bc.aux_row_owner_ranks.size());
    local_count += static_cast<int>(bc.aux_row_owner_routed.size());
    local_count += 2 * static_cast<int>(bc.aux_variable_kinds.size());
    local_count += 2 * static_cast<int>(bc.aux_blocks.size());

    int min_count = 0;
    int max_count = 0;
    MPI_Allreduce(&local_count, &min_count, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&local_count, &max_count, 1, MPI_INT, MPI_MAX, comm);

    std::uint64_t min_hash = 0ULL;
    std::uint64_t max_hash = 0ULL;
    MPI_Allreduce(&local_hash, &min_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&local_hash, &max_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);

    return min_count == max_count && min_hash == max_hash;
}

[[nodiscard]] bool replicatedBorderedCouplingConsistentAcrossRanks(
    const FESystem::BorderedCouplingData& bc,
    bool sync_matrix_terms,
    bool sync_vector_terms,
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

    std::uint64_t local_hash = kBorderedConsistencyHashSeed;
    hashBorderedConsistencyBytes(local_hash, bc.active);
    hashBorderedConsistencyBytes(local_hash, bc.globally_reduced);
    hashBorderedConsistencyBytes(local_hash, bc.aux_self_terms_replicated);
    hashBorderedConsistencyBytes(local_hash, bc.n_aux);
    hashBorderedConsistencyBytes(local_hash, bc.n_field_dofs);
    hashBorderedConsistencySpan(local_hash, std::span<const int>(bc.aux_row_owner_ranks));
    hashBorderedConsistencySpan(local_hash, std::span<const char>(bc.aux_row_owner_routed));
    hashBorderedConsistencySpan(local_hash, std::span<const int>(bc.aux_row_global_contributor_counts));

    hashBorderedConsistencyBytes(local_hash, bc.aux_variable_kinds.size());
    for (const auto kind : bc.aux_variable_kinds) {
        hashBorderedConsistencyBytes(local_hash, static_cast<std::uint8_t>(kind));
    }

    hashBorderedConsistencyBytes(local_hash, bc.aux_blocks.size());
    for (const auto& block : bc.aux_blocks) {
        hashBorderedConsistencyString(local_hash, block.name);
        hashBorderedConsistencyBytes(local_hash, block.dim);
    }

    int local_count = 0;
    local_count += 5;
    local_count += static_cast<int>(bc.aux_row_owner_ranks.size());
    local_count += static_cast<int>(bc.aux_row_owner_routed.size());
    local_count += static_cast<int>(bc.aux_row_global_contributor_counts.size());
    local_count += 2 * static_cast<int>(bc.aux_variable_kinds.size());
    local_count += 2 * static_cast<int>(bc.aux_blocks.size());

    if (sync_matrix_terms) {
        hashBorderedConsistencySpan(local_hash, std::span<const Real>(bc.B));
        hashBorderedConsistencySpan(local_hash, std::span<const Real>(bc.Ct));
        local_count += static_cast<int>(bc.B.size() + bc.Ct.size());
        if (bc.aux_self_terms_replicated || !bc.D.empty() || !bc.dF_dxdot.empty()) {
            hashBorderedConsistencySpan(local_hash, std::span<const Real>(bc.D));
            hashBorderedConsistencySpan(local_hash, std::span<const Real>(bc.dF_dxdot));
            local_count += static_cast<int>(bc.D.size() + bc.dF_dxdot.size());
        }
    }

    if (sync_vector_terms) {
        hashBorderedConsistencySpan(local_hash, std::span<const Real>(bc.g));
        local_count += static_cast<int>(bc.g.size());
    }

    int min_count = 0;
    int max_count = 0;
    MPI_Allreduce(&local_count, &min_count, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&local_count, &max_count, 1, MPI_INT, MPI_MAX, comm);

    std::uint64_t min_hash = 0ULL;
    std::uint64_t max_hash = 0ULL;
    MPI_Allreduce(&local_hash, &min_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&local_hash, &max_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);

    return min_count == max_count && min_hash == max_hash;
}
#endif

std::string summarizeSparsePairsForTrace(std::span<const std::pair<GlobalIndex, Real>> entries,
                                         std::size_t max_items = 8)
{
    long double sq_norm = 0.0L;
    Real max_abs = Real(0.0);
    GlobalIndex max_dof = INVALID_GLOBAL_INDEX;
    for (const auto& [dof, value] : entries) {
        const Real abs_value = std::abs(value);
        sq_norm += static_cast<long double>(value) * static_cast<long double>(value);
        if (abs_value > max_abs) {
            max_abs = abs_value;
            max_dof = dof;
        }
    }

    std::ostringstream oss;
    oss << "nnz=" << entries.size()
        << " l2=" << std::sqrt(static_cast<double>(sq_norm))
        << " max_abs=" << max_abs
        << " max_dof=" << max_dof;

    const auto n_show = std::min(max_items, entries.size());
    if (n_show > 0) {
        oss << " entries=[";
        for (std::size_t i = 0; i < n_show; ++i) {
            if (i > 0) {
                oss << ", ";
            }
            oss << entries[i].first << ":" << entries[i].second;
        }
        if (entries.size() > n_show) {
            oss << ", ...";
        }
        oss << "]";
    }

    return oss.str();
}

[[nodiscard]] bool oopTraceEnabled() noexcept
{
    return core::kernelTraceEnabled(core::KernelTraceChannel::Assembly);
}

[[nodiscard]] bool cutVolumeFusionDisabled() noexcept
{
    static const bool disabled = [] {
        const char* env = environment::value("SVMP_DISABLE_CUT_VOLUME_FUSION");
        return env && std::string_view(env) != "0";
    }();
    return disabled;
}

void traceLog(const std::string& msg)
{
    core::kernelTraceLog(core::KernelTraceChannel::Assembly, msg);
}

void mergeAssemblyResult(assembly::AssemblyResult& total, const assembly::AssemblyResult& part)
{
    if (!part.success && total.success) {
        total.success = false;
        total.error_message = part.error_message;
    } else if (!part.success && !part.error_message.empty()) {
        if (!total.error_message.empty()) {
            total.error_message += "\n";
        }
        total.error_message += part.error_message;
    }

    total.elements_assembled += part.elements_assembled;
    total.boundary_faces_assembled += part.boundary_faces_assembled;
    total.interior_faces_assembled += part.interior_faces_assembled;
    total.interface_faces_assembled += part.interface_faces_assembled;
    total.elapsed_time_seconds += part.elapsed_time_seconds;
    total.matrix_entries_inserted += part.matrix_entries_inserted;
    total.vector_entries_inserted += part.vector_entries_inserted;
}

#if FE_HAS_MPI
MPI_Datatype mpiRealType()
{
    if (sizeof(Real) == sizeof(double)) {
        return MPI_DOUBLE;
    }
    if (sizeof(Real) == sizeof(float)) {
        return MPI_FLOAT;
    }
    return MPI_LONG_DOUBLE;
}

MPI_Datatype mpiGlobalIndexType()
{
    if (sizeof(GlobalIndex) == sizeof(std::int64_t)) {
        return MPI_INT64_T;
    }
    if (sizeof(GlobalIndex) == sizeof(long long)) {
        return MPI_LONG_LONG;
    }
    if (sizeof(GlobalIndex) == sizeof(long)) {
        return MPI_LONG;
    }
    return MPI_LONG_LONG;
}

std::vector<std::pair<GlobalIndex, Real>> allreduceSumSparsePairs(std::vector<std::pair<GlobalIndex, Real>> local,
                                                                  MPI_Comm comm)
{
    int comm_size = 1;
    MPI_Comm_size(comm, &comm_size);
    if (comm_size <= 1) {
        return local;
    }

    const int local_n = static_cast<int>(local.size());
    std::vector<int> counts(static_cast<std::size_t>(comm_size), 0);
    MPI_Allgather(&local_n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);

    std::vector<int> displs(static_cast<std::size_t>(comm_size), 0);
    int total_n = 0;
    for (int r = 0; r < comm_size; ++r) {
        displs[static_cast<std::size_t>(r)] = total_n;
        total_n += counts[static_cast<std::size_t>(r)];
    }

    std::vector<GlobalIndex> idx_local(static_cast<std::size_t>(local_n), GlobalIndex(0));
    std::vector<Real> val_local(static_cast<std::size_t>(local_n), Real(0.0));
    for (int i = 0; i < local_n; ++i) {
        idx_local[static_cast<std::size_t>(i)] = local[static_cast<std::size_t>(i)].first;
        val_local[static_cast<std::size_t>(i)] = local[static_cast<std::size_t>(i)].second;
    }

    std::vector<GlobalIndex> idx_all(static_cast<std::size_t>(total_n), GlobalIndex(0));
    std::vector<Real> val_all(static_cast<std::size_t>(total_n), Real(0.0));
    MPI_Allgatherv(idx_local.data(),
                   local_n,
                   mpiGlobalIndexType(),
                   idx_all.data(),
                   counts.data(),
                   displs.data(),
                   mpiGlobalIndexType(),
                   comm);
    MPI_Allgatherv(val_local.data(),
                   local_n,
                   mpiRealType(),
                   val_all.data(),
                   counts.data(),
                   displs.data(),
                   mpiRealType(),
                   comm);

    std::vector<std::pair<GlobalIndex, Real>> merged;
    merged.reserve(static_cast<std::size_t>(total_n));
    for (int i = 0; i < total_n; ++i) {
        merged.emplace_back(idx_all[static_cast<std::size_t>(i)], val_all[static_cast<std::size_t>(i)]);
    }

    std::sort(merged.begin(), merged.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::pair<GlobalIndex, Real>> out;
    out.reserve(merged.size());
    for (const auto& kv : merged) {
        if (out.empty() || kv.first != out.back().first) {
            out.push_back(kv);
        } else {
            out.back().second += kv.second;
        }
    }
    return out;
}

void allreduceDenseEntries(std::vector<Real>& data, MPI_Comm comm)
{
    if (data.empty()) {
        return;
    }

    std::vector<Real> global(data.size(), Real(0.0));
    MPI_Allreduce(data.data(),
                  global.data(),
                  static_cast<int>(data.size()),
                  mpiRealType(),
                  MPI_SUM,
                  comm);
    data.swap(global);
}

void allreduceIntEntries(std::vector<int>& data, MPI_Comm comm)
{
    if (data.empty()) {
        return;
    }

    std::vector<int> global(data.size(), 0);
    MPI_Allreduce(data.data(),
                  global.data(),
                  static_cast<int>(data.size()),
                  MPI_INT,
                  MPI_SUM,
                  comm);
    data.swap(global);
}
#endif

template <class OwnedPredicate>
std::vector<std::pair<GlobalIndex, Real>>
filterSparsePairsToOwned(std::span<const std::pair<GlobalIndex, Real>> pairs,
                         OwnedPredicate&& is_owned)
{
    std::vector<std::pair<GlobalIndex, Real>> owned_pairs;
    owned_pairs.reserve(pairs.size());
    for (const auto& kv : pairs) {
        if (is_owned(kv.first)) {
            owned_pairs.push_back(kv);
        }
    }
    return owned_pairs;
}

/**
 * Adds the exact sums of the bordered contributions of all ranks to the
 * blocks: every rank gathers every contribution, and each entry is the sum
 * of its contributions rounded once (ExactAccumulator), whatever the
 * partition and the order of assembly.
 */
void addExactBorderedContributions(FESystem::BorderedCouplingData& bc,
                                   std::span<const BorderedGlobalSplitView::Contribution> local,
                                   [[maybe_unused]] MPI_Comm comm)
{
    std::vector<std::int64_t> keys;
    std::vector<Real> values;
    keys.reserve(local.size());
    values.reserve(local.size());
    for (const auto& c : local) {
        keys.push_back(c.key);
        values.push_back(c.value);
    }
#if FE_HAS_MPI
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    int comm_size = 1;
    if (mpi_initialized) {
        MPI_Comm_size(comm, &comm_size);
    }
    if (comm_size > 1) {
        const int local_n = static_cast<int>(keys.size());
        std::vector<int> counts(static_cast<std::size_t>(comm_size), 0);
        MPI_Allgather(&local_n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
        std::vector<int> displs(static_cast<std::size_t>(comm_size), 0);
        int total_n = 0;
        for (int r = 0; r < comm_size; ++r) {
            displs[static_cast<std::size_t>(r)] = total_n;
            total_n += counts[static_cast<std::size_t>(r)];
        }
        std::vector<std::int64_t> all_keys(static_cast<std::size_t>(total_n), 0);
        std::vector<Real> all_values(static_cast<std::size_t>(total_n), Real(0.0));
        MPI_Allgatherv(keys.data(), local_n, MPI_INT64_T, all_keys.data(), counts.data(), displs.data(),
                       MPI_INT64_T, comm);
        MPI_Allgatherv(values.data(), local_n, mpiRealType(), all_values.data(), counts.data(), displs.data(),
                       mpiRealType(), comm);
        keys.swap(all_keys);
        values.swap(all_values);
    }
#endif
    std::vector<std::size_t> order(keys.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&keys](std::size_t a, std::size_t b) { return keys[a] < keys[b]; });
    const auto nf = bc.n_field_dofs;
    const auto na = static_cast<std::size_t>(bc.n_aux);
    for (std::size_t first = 0; first < order.size();) {
        const auto key = keys[order[first]];
        ExactAccumulator sum;
        std::size_t last = first;
        for (; last < order.size() && keys[order[last]] == key; ++last) {
            sum.add(values[order[last]]);
        }
        const auto index = static_cast<std::size_t>(key / 4);
        Real* target = nullptr;
        switch (static_cast<BorderedGlobalSplitView::Block>(key % 4)) {
            case BorderedGlobalSplitView::Block::B:
                target = index < nf * na ? &bc.B[index] : nullptr;
                break;
            case BorderedGlobalSplitView::Block::Ct:
                target = index < nf * na ? &bc.Ct[index] : nullptr;
                break;
            case BorderedGlobalSplitView::Block::D:
                target = index < na * na ? &bc.D[index] : nullptr;
                break;
            case BorderedGlobalSplitView::Block::G:
                target = index < na ? &bc.g[index] : nullptr;
                break;
        }
        FE_THROW_IF(target == nullptr, InvalidStateException,
                    "assembleOperator: a bordered contribution lies outside the bordered blocks");
        *target += sum.value();
        first = last;
    }
}

void synchronizeBorderedCouplingForReplicatedSolve(FESystem::BorderedCouplingData& bc,
                                                   bool sync_matrix_terms,
                                                   bool sync_vector_terms,
                                                   MPI_Comm comm,
                                                   std::span<const BorderedGlobalSplitView::Contribution>
                                                       exact_contributions = {},
                                                   bool exact = false)
{
    if (!bc.active) {
        return;
    }

#if FE_HAS_MPI
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (mpi_initialized) {
        if (!borderedCouplingShapeConsistentAcrossRanks(
                bc, sync_matrix_terms, sync_vector_terms, comm)) {
            FE_THROW(FEException,
                     "assembleOperator: bordered coupling structure differs across MPI ranks "
                     "before replicated dense reduction.");
        }
        if (sync_matrix_terms) {
            allreduceDenseEntries(bc.B, comm);
            allreduceDenseEntries(bc.Ct, comm);
            if (!bc.aux_self_terms_replicated) {
                allreduceDenseEntries(bc.D, comm);
                allreduceDenseEntries(bc.dF_dxdot, comm);
            }
        }
        if (sync_vector_terms) {
            if (!bc.aux_self_terms_replicated) {
                allreduceDenseEntries(bc.g, comm);
            }
        }
        bc.aux_row_global_contributor_counts =
            bc.aux_row_local_contribution_flags;
        allreduceIntEntries(bc.aux_row_global_contributor_counts, comm);
        if (exact) {
            addExactBorderedContributions(bc, exact_contributions, comm);
        }

        bc.globally_reduced = true;
        if (!replicatedBorderedCouplingConsistentAcrossRanks(
                bc, sync_matrix_terms, sync_vector_terms, comm)) {
            FE_THROW(FEException,
                     "assembleOperator: replicated bordered coupling data differs across MPI "
                     "ranks after synchronization.");
        }
        return;
    }
#endif

    if (exact) {
        addExactBorderedContributions(bc, exact_contributions, comm);
    }
    bc.globally_reduced = true;
    bc.aux_row_global_contributor_counts =
        bc.aux_row_local_contribution_flags;
}

class SparseVectorAccumulatorView final : public assembly::GlobalSystemView {
public:
    explicit SparseVectorAccumulatorView(GlobalIndex size)
        : size_(size)
    {
    }

    // Matrix operations: not supported for this view.
    void addMatrixEntries(std::span<const GlobalIndex> /*dofs*/,
                          std::span<const Real> /*local_matrix*/,
                          assembly::AddMode /*mode*/ = assembly::AddMode::Add) override
    {
    }

    void addMatrixEntries(std::span<const GlobalIndex> /*row_dofs*/,
                          std::span<const GlobalIndex> /*col_dofs*/,
                          std::span<const Real> /*local_matrix*/,
                          assembly::AddMode /*mode*/ = assembly::AddMode::Add) override
    {
    }

    void addMatrixEntry(GlobalIndex /*row*/,
                        GlobalIndex /*col*/,
                        Real /*value*/,
                        assembly::AddMode /*mode*/ = assembly::AddMode::Add) override
    {
    }

    void setDiagonal(std::span<const GlobalIndex> /*dofs*/,
                     std::span<const Real> /*values*/) override
    {
    }

    void setDiagonal(GlobalIndex /*dof*/, Real /*value*/) override
    {
    }

    void zeroRows(std::span<const GlobalIndex> /*rows*/,
                  bool /*set_diagonal*/ = true) override
    {
    }

    // Vector operations
    void addVectorEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> local_vector,
                          assembly::AddMode mode = assembly::AddMode::Add) override
    {
        FE_THROW_IF(dofs.size() != local_vector.size(), InvalidArgumentException,
                    "SparseVectorAccumulatorView::addVectorEntries: size mismatch");
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            addVectorEntry(dofs[i], local_vector[i], mode);
        }
    }

    void addVectorEntry(GlobalIndex dof,
                        Real value,
                        assembly::AddMode mode = assembly::AddMode::Add) override
    {
        if (dof < 0 || dof >= size_) {
            return;
        }
        switch (mode) {
            case assembly::AddMode::Add:
                values_[dof] += value;
                break;
            case assembly::AddMode::Insert:
                values_[dof] = value;
                break;
            case assembly::AddMode::Max: {
                auto& v = values_[dof];
                v = std::max(v, value);
                break;
            }
            case assembly::AddMode::Min: {
                auto& v = values_[dof];
                v = std::min(v, value);
                break;
            }
        }
    }

    void setVectorEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> values) override
    {
        FE_THROW_IF(dofs.size() != values.size(), InvalidArgumentException,
                    "SparseVectorAccumulatorView::setVectorEntries: size mismatch");
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            const auto dof = dofs[i];
            if (dof < 0 || dof >= size_) {
                continue;
            }
            values_[dof] = values[i];
        }
    }

    void zeroVectorEntries(std::span<const GlobalIndex> dofs) override
    {
        for (const auto dof : dofs) {
            if (dof < 0 || dof >= size_) continue;
            values_.erase(dof);
        }
    }

    [[nodiscard]] Real getVectorEntry(GlobalIndex dof) const override
    {
        if (dof < 0 || dof >= size_) {
            return 0.0;
        }
        auto it = values_.find(dof);
        if (it == values_.end()) {
            return 0.0;
        }
        return it->second;
    }

    void beginAssemblyPhase() override { phase_ = assembly::AssemblyPhase::Building; }
    void endAssemblyPhase() override { phase_ = assembly::AssemblyPhase::Flushing; }
    void finalizeAssembly() override { phase_ = assembly::AssemblyPhase::Finalized; }
    [[nodiscard]] assembly::AssemblyPhase getPhase() const noexcept override { return phase_; }

    [[nodiscard]] bool hasMatrix() const noexcept override { return false; }
    [[nodiscard]] bool hasVector() const noexcept override { return true; }
    [[nodiscard]] GlobalIndex numRows() const noexcept override { return size_; }
    [[nodiscard]] GlobalIndex numCols() const noexcept override { return 1; }
    [[nodiscard]] std::string backendName() const override { return "SparseVectorAccumulator"; }

    void zero() override { values_.clear(); }

    [[nodiscard]] const std::unordered_map<GlobalIndex, Real>& values() const noexcept { return values_; }

    [[nodiscard]] std::vector<std::pair<GlobalIndex, Real>> entriesSorted(Real abs_tol = 0.0) const
    {
        std::vector<std::pair<GlobalIndex, Real>> out;
        out.reserve(values_.size());
        for (const auto& kv : values_) {
            if (std::abs(kv.second) <= abs_tol) continue;
            out.emplace_back(kv.first, kv.second);
        }
        std::sort(out.begin(), out.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        return out;
    }

private:
    GlobalIndex size_{0};
    std::unordered_map<GlobalIndex, Real> values_{};
    assembly::AssemblyPhase phase_{assembly::AssemblyPhase::NotStarted};
};

} // namespace

assembly::AssemblyResult assembleOperator(
    FESystem& system,
    const AssemblyRequest& request,
    const SystemStateView& state,
    assembly::GlobalSystemView* matrix_out,
    assembly::GlobalSystemView* vector_out)
{
    std::exception_ptr local_request_exception;
    try {
        system.requireSetup();
        FE_THROW_IF(
            request.op.empty(),
            InvalidArgumentException,
            "assembleOperator: empty operator tag");
        FE_THROW_IF(
            !system.operator_registry_.has(request.op),
            InvalidArgumentException,
            "assembleOperator: unknown operator '" +
                request.op + "'");
        FE_THROW_IF(
            request.want_matrix &&
                matrix_out == nullptr,
            InvalidArgumentException,
            "assembleOperator: want_matrix but matrix_out is null");
        FE_THROW_IF(
            request.want_vector &&
                vector_out == nullptr,
            InvalidArgumentException,
            "assembleOperator: want_vector but vector_out is null");
        FE_THROW_IF(
            !request.want_matrix &&
                !request.want_vector,
            InvalidArgumentException,
            "assembleOperator: nothing requested "
            "(want_matrix=false and want_vector=false)");
        FE_CHECK_NOT_NULL(
            system.assembler_.get(),
            "FESystem::assembler");
    } catch (...) {
        local_request_exception =
            std::current_exception();
    }
    coordinateAssemblyPreflightFailure(
        system,
        local_request_exception,
        "assembly_request");
    requireConsistentAssemblyRequest(
        system,
        request);

    std::exception_ptr local_preflight_exception;
    try {
        system.requireCurrentExteriorBoundaryMeasurePolicies(
            request.op);
    } catch (...) {
        local_preflight_exception =
            std::current_exception();
    }
    coordinateAssemblyPreflightFailure(
        system,
        local_preflight_exception,
        "exterior_boundary_measure_policy_preflight");
    system.requireCurrentBoundaryReductionExteriorMeasures();
    system.requireCurrentGeneratedBoundaryNitscheTraceCertificates(
        request.op);

    // Partitioned auxiliary blocks must be stepped from committed state
    // before assembly so their outputs match the current FE iterate. This
    // mirrors the legacy coupled-boundary timing, while monolithic blocks
    // remain part of the assembled global system and are not stepped here.
    constexpr std::uint64_t partitioned_digest_offset =
        14695981039346656037ull;
    constexpr std::uint64_t partitioned_digest_prime =
        1099511628211ull;
    std::uint64_t partitioned_auxiliary_count = 0u;
    std::uint64_t partitioned_auxiliary_digest =
        partitioned_digest_offset;
    const auto mix_partitioned_byte =
        [&](std::uint8_t value) {
            partitioned_auxiliary_digest ^= value;
            partitioned_auxiliary_digest *=
                partitioned_digest_prime;
        };
    const auto mix_partitioned_u64 =
        [&](std::uint64_t value) {
            for (unsigned int byte = 0u;
                 byte < 8u;
                 ++byte) {
                mix_partitioned_byte(
                    static_cast<std::uint8_t>(
                        (value >> (byte * 8u)) &
                        std::uint64_t{0xffu}));
            }
        };
    const auto mix_partitioned_string =
        [&](std::string_view value) {
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    value.size()));
            for (const unsigned char character : value) {
                mix_partitioned_byte(character);
            }
        };
    const auto canonical_double_bits =
        [](double value) noexcept {
            if (value == 0.0) {
                value = 0.0;
            }
            return std::bit_cast<std::uint64_t>(value);
        };
    const auto stable_string_value_digest =
        [&](std::string_view key,
            std::uint64_t value) noexcept {
            std::uint64_t digest =
                partitioned_digest_offset;
            const auto mix_byte =
                [&](std::uint8_t byte) {
                    digest ^= byte;
                    digest *= partitioned_digest_prime;
                };
            for (unsigned int byte = 0u;
                 byte < 8u;
                 ++byte) {
                mix_byte(
                    static_cast<std::uint8_t>(
                        (static_cast<std::uint64_t>(
                             key.size()) >>
                         (byte * 8u)) &
                        std::uint64_t{0xffu}));
            }
            for (const unsigned char character : key) {
                mix_byte(character);
            }
            for (unsigned int byte = 0u;
                 byte < 8u;
                 ++byte) {
                mix_byte(
                    static_cast<std::uint8_t>(
                        (value >> (byte * 8u)) &
                        std::uint64_t{0xffu}));
            }
            return digest;
        };
    const auto stable_string_pair_digest =
        [&](std::string_view first,
            std::string_view second) noexcept {
            std::uint64_t digest =
                partitioned_digest_offset;
            const auto mix_byte =
                [&](std::uint8_t byte) {
                    digest ^= byte;
                    digest *= partitioned_digest_prime;
                };
            const auto mix_u64 =
                [&](std::uint64_t value) {
                    for (unsigned int byte = 0u;
                         byte < 8u;
                         ++byte) {
                        mix_byte(
                            static_cast<std::uint8_t>(
                                (value >>
                                 (byte * 8u)) &
                                std::uint64_t{0xffu}));
                    }
                };
            const auto mix_string =
                [&](std::string_view value) {
                    mix_u64(
                        static_cast<std::uint64_t>(
                            value.size()));
                    for (const unsigned char character :
                         value) {
                        mix_byte(character);
                    }
                };
            mix_string(first);
            mix_string(second);
            return digest;
        };

    const auto is_active_partitioned =
        [](const auto& entry) {
            return entry.materialized &&
                   entry.spec.solve_mode ==
                       AuxiliarySolveMode::Partitioned;
        };
    const bool has_partitioned_deployment =
        std::any_of(
            system.deployed_aux_entries_.begin(),
            system.deployed_aux_entries_.end(),
            is_active_partitioned);
    const bool has_partitioned_multirate =
        std::any_of(
            system.deployed_aux_entries_.begin(),
            system.deployed_aux_entries_.end(),
            [&](const auto& entry) {
                return is_active_partitioned(entry) &&
                       entry.spec.schedule_mode ==
                           AuxiliaryScheduleMode::Multirate;
            });
    if (has_partitioned_deployment) {
        mix_partitioned_byte(
            system.auxiliary_state_manager_
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        if (system.auxiliary_state_manager_) {
            const auto ghost_route =
                system.auxiliary_state_manager_
                    ->ghostSyncRouteSignature();
            mix_partitioned_u64(ghost_route[0]);
            mix_partitioned_u64(ghost_route[1]);
        }
        if (has_partitioned_multirate) {
            mix_partitioned_byte(
                system.aux_scheduler_
                    ? std::uint8_t{1u}
                    : std::uint8_t{0u});
        }
    }
    for (const auto& entry : system.deployed_aux_entries_) {
        if (!is_active_partitioned(entry)) {
            continue;
        }

        ++partitioned_auxiliary_count;
        mix_partitioned_string(entry.instance_name);
        mix_partitioned_byte(
            system.auxiliary_state_manager_ &&
                    system.auxiliary_state_manager_
                        ->hasBlock(entry.instance_name)
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_string(entry.spec.name);
        mix_partitioned_u64(
            static_cast<std::uint64_t>(entry.spec.size));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(entry.spec.scope));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.layout_mode));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.ordering));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.history_mode));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.history_depth));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.history_interpolation));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.sync_policy));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.transfer_policy));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.schedule_mode));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.event_mode));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.n_event_functions));
        mix_partitioned_byte(
            entry.spec.has_nonsmooth
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.spec.has_mass_matrix
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.dae_index_hint));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.constraint_groups.size()));
        for (const auto& group :
             entry.spec.constraint_groups) {
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    group.size()));
            for (const int component : group) {
                mix_partitioned_u64(
                    static_cast<std::uint64_t>(
                        component));
            }
        }
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.nonsmooth_policy
                    .active_set));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.nonsmooth_policy
                    .complementarity));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.nonsmooth_policy
                    .transition));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.nonsmooth_policy
                    .max_active_set_iters));
        mix_partitioned_u64(
            canonical_double_bits(
                entry.spec.nonsmooth_policy
                    .complementarity_tol));
        mix_partitioned_u64(
            canonical_double_bits(
                entry.spec.nonsmooth_policy
                    .blend_width));
        mix_partitioned_u64(
            canonical_double_bits(
                entry.spec.nonsmooth_policy
                    .hysteresis_band));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.derivative_policy
                    .jacobian_source));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.derivative_policy
                    .second_deriv_source));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.derivative_policy
                    .second_deriv_mode));
        mix_partitioned_byte(
            entry.spec.derivative_policy
                    .analytic_override_enabled
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_u64(
            canonical_double_bits(
                entry.spec.derivative_policy
                    .fd_epsilon));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.derivative_policy
                    .ad_seed_dim));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.failure_policy
                    .max_local_retries));
        mix_partitioned_byte(
            entry.spec.failure_policy
                    .reject_timestep_on_failure
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.spec.failure_policy
                    .fatal_on_singular_jacobian
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.spec.failure_policy
                    .fatal_on_event_failure
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.consistent_initialization_done
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.deployment_region.kind));
        mix_partitioned_string(
            entry.spec.deployment_region.identity);
        mix_partitioned_string(
            entry.spec.deployment_region.version);

        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.component_names.size()));
        for (const auto& component :
             entry.spec.component_names) {
            mix_partitioned_string(component);
        }
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.variable_kinds.size()));
        for (const auto kind :
             entry.spec.variable_kinds) {
            mix_partitioned_u64(
                static_cast<std::uint64_t>(kind));
        }
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.spec.mass_diagonal.size()));
        for (const auto value :
             entry.spec.mass_diagonal) {
            mix_partitioned_u64(
                canonical_double_bits(
                    static_cast<double>(value)));
        }

        mix_partitioned_string(
            entry.stepper_spec.method_name);
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.stepper_spec.input_refresh));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.stepper_spec.commit_policy));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.stepper_spec.max_nonlinear_iters));
        mix_partitioned_u64(
            canonical_double_bits(
                entry.stepper_spec.nonlinear_tol_abs));
        mix_partitioned_u64(
            canonical_double_bits(
                entry.stepper_spec.nonlinear_tol_rel));
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.stepper_spec.substep_count));
        std::uint64_t method_option_xor = 0u;
        std::uint64_t method_option_sum = 0u;
        for (const auto& [name, value] :
             entry.stepper_spec.method_options) {
            const auto option_digest =
                stable_string_value_digest(
                    name,
                    canonical_double_bits(value));
            method_option_xor ^= option_digest;
            method_option_sum += option_digest;
        }
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.stepper_spec.method_options.size()));
        mix_partitioned_u64(method_option_xor);
        mix_partitioned_u64(method_option_sum);

        std::uint64_t input_binding_xor = 0u;
        std::uint64_t input_binding_sum = 0u;
        for (const auto& [model_input, registry_input] :
             entry.input_bindings) {
            const auto binding_digest =
                stable_string_pair_digest(
                    model_input,
                    registry_input);
            input_binding_xor ^= binding_digest;
            input_binding_sum += binding_digest;
        }
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.input_bindings.size()));
        mix_partitioned_u64(input_binding_xor);
        mix_partitioned_u64(input_binding_sum);
        std::uint64_t parameter_xor = 0u;
        std::uint64_t parameter_sum = 0u;
        for (const auto& [name, value] :
             entry.param_values) {
            const auto parameter_digest =
                stable_string_value_digest(
                    name,
                    canonical_double_bits(
                        static_cast<double>(value)));
            parameter_xor ^= parameter_digest;
            parameter_sum += parameter_digest;
        }
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.param_values.size()));
        mix_partitioned_u64(parameter_xor);
        mix_partitioned_u64(parameter_sum);

        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.output_ids.size()));
        for (const auto output_id : entry.output_ids) {
            mix_partitioned_u64(output_id);
        }
        mix_partitioned_string(entry.variant_group);
        mix_partitioned_string(entry.variant_key);
        mix_partitioned_u64(
            static_cast<std::uint64_t>(
                entry.activation_mode));
        mix_partitioned_byte(
            entry.selected
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.lower_to_direct_only
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.local_condensed
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.model
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.stepper
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        mix_partitioned_byte(
            entry.deriv_provider
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        const auto* multirate_schedule =
            has_partitioned_multirate &&
                    system.aux_scheduler_
                ? system.aux_scheduler_->getSchedule(
                      entry.instance_name)
                : nullptr;
        mix_partitioned_byte(
            multirate_schedule != nullptr
                ? std::uint8_t{1u}
                : std::uint8_t{0u});
        if (multirate_schedule != nullptr) {
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    multirate_schedule->rate_ratio));
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    multirate_schedule->predictor));
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    multirate_schedule->corrector));
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    multirate_schedule
                        ->error_estimator));
            mix_partitioned_u64(
                canonical_double_bits(
                    static_cast<double>(
                        multirate_schedule
                            ->error_tolerance)));
            mix_partitioned_u64(
                static_cast<std::uint64_t>(
                    multirate_schedule
                        ->max_corrector_iters));
            mix_partitioned_byte(
                multirate_schedule
                        ->checkpoint_before_advance
                    ? std::uint8_t{1u}
                    : std::uint8_t{0u});
        }
    }
    const bool has_partitioned_auxiliary =
        partitioned_auxiliary_count != 0u;

    auto same_partitioned_auxiliary_step = [&](Real time, Real dt) {
        if (!system.partitioned_auxiliary_advance_valid_) {
            return false;
        }
        const auto nearly_equal = [](Real a, Real b) {
            const auto scale = std::max<Real>(
                Real(1.0), std::max(std::abs(a), std::abs(b)));
            return std::abs(a - b) <= Real(1e-12) * scale;
        };
        return nearly_equal(system.partitioned_auxiliary_advance_time_, time) &&
               nearly_equal(system.partitioned_auxiliary_advance_dt_, dt);
    };

    const bool
        needs_partitioned_auxiliary_advance =
            !request
                 .suppress_auxiliary_coupling_assembly &&
            has_partitioned_auxiliary &&
            !same_partitioned_auxiliary_step(
                state.time, state.dt);
    requireConsistentPartitionedAuxiliaryAdvance(
        system,
        state.time,
        state.dt,
        has_partitioned_auxiliary,
        needs_partitioned_auxiliary_advance,
        partitioned_auxiliary_count,
        partitioned_auxiliary_digest);

    if (!request.suppress_auxiliary_coupling_assembly) {
        system.last_rank_one_updates_.clear();
        system.last_reduced_field_updates_.clear();
    }

    if (needs_partitioned_auxiliary_advance) {
        // Advance partitioned auxiliary blocks exactly once for the current
        // nonlinear solve state. The first assembly of a time step is often a
        // Newton iteration, so gating on request.is_nonlinear_iteration would
        // leave the outlet state frozen at its committed value.
        if (oopTraceEnabled()) {
            traceLog("assembleOperator: advanceAuxiliaryState() begin");
        }
        const auto t0 = std::chrono::steady_clock::now();
        system.advanceAuxiliaryState(state, request.is_nonlinear_iteration);
        const auto t1 = std::chrono::steady_clock::now();
        if (oopTraceEnabled()) {
            std::ostringstream oss;
            oss << "assembleOperator: advanceAuxiliaryState() done time="
                << std::chrono::duration<double>(t1 - t0).count();
            traceLog(oss.str());
        }
    }

    // Always refresh inputs and re-evaluate outputs for every assembly
    // pass (including Newton iterations), so P_out = X + Rp*Q uses the
    // latest flow rate Q computed from the current velocity iterate.
    if (!request.suppress_auxiliary_coupling_assembly) {
        system.prepareAuxiliaryForAssembly(
            state, request.is_nonlinear_iteration);
    }
    // Vertex data tabulated in time hold their values at the state time.
    refreshMeshVertexDataFields(system, static_cast<Real>(state.time));

    if (request.zero_outputs) {
        if (request.want_matrix) {
            matrix_out->zero();
        }
        if (request.want_vector && vector_out != matrix_out) {
            vector_out->zero();
        } else if (request.want_vector && vector_out == matrix_out) {
            vector_out->zero();
        }
    }

    // Bordered lowering of the global multipliers: their rows and columns go
    // to the bordered blocks, the field entries to the backend views.
    assembly::GlobalSystemView* const backend_matrix_out = matrix_out;
    assembly::GlobalSystemView* const backend_vector_out = vector_out;
    std::optional<BorderedGlobalSplitView> bordered_global_split;
    FESystem::BorderedCouplingData isolated_bordered_global_coupling;
    auto& bordered_global_coupling = request.suppress_auxiliary_coupling_assembly
                                         ? isolated_bordered_global_coupling
                                         : system.borderedCoupling();
    if (system.hasBorderedGlobalFields()) {
        prepareBorderedGlobalCoupling(system, bordered_global_coupling, request.want_matrix, request.want_vector);
        bordered_global_split.emplace(request.want_matrix ? matrix_out : nullptr,
                                      request.want_vector ? vector_out : nullptr,
                                      bordered_global_coupling,
                                      system.dofHandler().getNumDofs());
        if (request.want_matrix) {
            matrix_out = &*bordered_global_split;
        }
        if (request.want_vector) {
            vector_out = &*bordered_global_split;
        }
    }

    CellLocalCondensation* condensation =
        request.condense_cell_local_fields ? system.cellLocalCondensation(request.op) : nullptr;
    if (request.want_matrix) {
        auto it = system.sparsity_by_op_.find(request.op);
        if (it != system.sparsity_by_op_.end() && it->second) {
            system.assembler_->setSparsityPattern(it->second.get());
        }
    } else {
        system.assembler_->setSparsityPattern(nullptr);
    }

    auto& assembler = *system.assembler_;
    // A condensed assembly computes each owned cell once and gives every row
    // of it to the condensation, which condenses the cell whole and routes the
    // rows this rank does not own to their owners: no complete cell star
    // around an owned row is needed (a face-adjacent ghost layer suffices).
    struct RestoreAssemblerOptions {
        assembly::Assembler* assembler{nullptr};
        std::optional<assembly::AssemblyOptions> saved{};
        ~RestoreAssemblerOptions()
        {
            if (saved.has_value()) {
                assembler->setOptions(*saved);
            }
        }
    } restore_assembler_options{&assembler, {}};
    if (condensation != nullptr && !assembler.getOptions().allow_unowned_row_accumulation) {
        auto options = assembler.getOptions();
        restore_assembler_options.saved = options;
        options.allow_unowned_row_accumulation = true;
        assembler.setOptions(options);
    }
    assembler.setCurrentSolution(state.u);
    // Coefficient DOFs on an owned cell can include entries in the vector halo.
    std::unique_ptr<assembly::GlobalSystemView> current_solution_view =
        makeStateReadView(system, state.u_vector, state.u, /*ghosted=*/true, state.bordered_global_values);
    assembler.setCurrentSolutionView(current_solution_view.get());
    {
        std::vector<assembly::FieldSolutionAccess> access;
        access.reserve(system.field_registry_.size());
        for (const auto& rec : system.field_registry_.records()) {
            FE_CHECK_NOT_NULL(rec.space.get(), "assembleOperator: field space");
            const auto idx = static_cast<std::size_t>(rec.id);
            FE_THROW_IF(idx >= system.field_dof_handlers_.size(), InvalidStateException,
                        "assembleOperator: invalid field DOF handler index for field '" + rec.name + "'");
            FE_THROW_IF(idx >= system.field_dof_offsets_.size(), InvalidStateException,
                        "assembleOperator: invalid field DOF offset index for field '" + rec.name + "'");
            assembly::FieldSolutionAccess binding;
            binding.field = rec.id;
            binding.space = rec.space.get();
            binding.dof_map = &system.field_dof_handlers_[idx].getDofMap();
            if (rec.source_kind == FieldSourceKind::PrescribedData) {
                binding.dof_offset = 0;
                binding.coefficient_source =
                    assembly::FieldSolutionAccess::CoefficientSource::PrescribedData;
                binding.prescribed_coefficients = system.prescribedFieldCoefficients(rec.id);
                binding.prescribed_revision = system.prescribedFieldRevision(rec.id);
            } else if (rec.source_kind == FieldSourceKind::DerivedFromUnknown) {
                FE_THROW_IF(rec.derived.role != DerivedFieldRole::TimeDerivative,
                            InvalidStateException,
                            "assembleOperator: unsupported derived field role for field '" +
                                rec.name + "'");
                const auto src_idx = static_cast<std::size_t>(rec.derived.source_field);
                FE_THROW_IF(src_idx >= system.field_dof_offsets_.size(),
                            InvalidStateException,
                            "assembleOperator: invalid derived source field for field '" +
                                rec.name + "'");
                binding.dof_offset = system.field_dof_offsets_[src_idx];
                binding.coefficient_source =
                    assembly::FieldSolutionAccess::CoefficientSource::DerivedFromUnknown;
                binding.derived_time_derivative_order = rec.derived.derivative_order;
            } else {
                binding.dof_offset = system.field_dof_offsets_[idx];
                binding.coefficient_source =
                    assembly::FieldSolutionAccess::CoefficientSource::GlobalSolution;
            }
            access.push_back(binding);
        }
        assembler.setFieldSolutionAccess(access);
    }
    assembler.setMeshMotionFieldAccess(system.meshMotionFieldAccess());
    assembler.setTimeIntegrationContext(state.time_integration);

    int required_history = 0;
    if (state.time_integration != nullptr) {
        if (state.time_integration->dt1) {
            required_history = std::max(required_history, state.time_integration->dt1->requiredHistoryStates());
        }
        if (state.time_integration->dt2) {
            required_history = std::max(required_history, state.time_integration->dt2->requiredHistoryStates());
        }
        for (const auto& s : state.time_integration->dt_extra) {
            if (s) {
                required_history = std::max(required_history, s->requiredHistoryStates());
            }
        }
    }

    std::unique_ptr<assembly::GlobalSystemView> prev_solution_view;
    std::unique_ptr<assembly::GlobalSystemView> prev2_solution_view;
    std::vector<std::unique_ptr<assembly::GlobalSystemView>> bordered_history_views;

    if (required_history > 0) {
        if (!state.u_history.empty()) {
            FE_THROW_IF(static_cast<int>(state.u_history.size()) < required_history, InvalidArgumentException,
                        "assembleOperator: insufficient solution history (need " + std::to_string(required_history) +
                            ", have " + std::to_string(state.u_history.size()) + ")");
            for (int k = 1; k <= required_history; ++k) {
                assembler.setPreviousSolutionK(k, state.u_history[static_cast<std::size_t>(k - 1)]);
            }
        } else {
            // Backward-compatible path (supports up to 2 history states).
            FE_THROW_IF(required_history > 2, InvalidArgumentException,
                        "assembleOperator: time integration requires more than 2 history states, but state.u_history was not provided");
            assembler.setPreviousSolution(state.u_prev);
            assembler.setPreviousSolution2(state.u_prev2);
        }

        if (system.hasBorderedGlobalFields()) {
            // The bordered global DOFs follow the field DOFs in every history
            // state, from the system's history slots.
            FE_THROW_IF(required_history > system.borderedGlobalHistoryDepth(), NotImplementedException,
                        "assembleOperator: the time integrator reads " + std::to_string(required_history) +
                            " history states and the bordered global DOFs keep " +
                            std::to_string(system.borderedGlobalHistoryDepth()));
            bordered_history_views.clear();
            for (int k = 1; k <= required_history; ++k) {
                const backends::GenericVector* vector =
                    k == 1 ? state.u_prev_vector : (k == 2 ? state.u_prev2_vector : nullptr);
                const auto values = !state.u_history.empty()
                                        ? state.u_history[static_cast<std::size_t>(k - 1)]
                                        : (k == 1 ? state.u_prev : state.u_prev2);
                bordered_history_views.push_back(
                    makeHistoryReadView(system, vector, values, k, /*ghosted=*/true));
                assembler.setPreviousSolutionViewK(k, bordered_history_views.back().get());
            }
        } else {
            // Provide global-indexed views for history states when available (needed by some backends).
            if (required_history >= 1) {
                if (state.u_prev_vector != nullptr) {
                    auto* vec = const_cast<backends::GenericVector*>(state.u_prev_vector);
                    prev_solution_view = vec->createGhostedReadView();
                    assembler.setPreviousSolutionView(prev_solution_view.get());
                } else {
                    assembler.setPreviousSolutionView(nullptr);
                }
            }
            if (required_history >= 2) {
                if (state.u_prev2_vector != nullptr) {
                    auto* vec = const_cast<backends::GenericVector*>(state.u_prev2_vector);
                    prev2_solution_view = vec->createGhostedReadView();
                    assembler.setPreviousSolution2View(prev2_solution_view.get());
                } else {
                    assembler.setPreviousSolution2View(nullptr);
                }
            }
        }
    } else {
        // No dt(...) required by the active time-integration context.
        assembler.setPreviousSolution({});
        assembler.setPreviousSolution2({});
        assembler.setPreviousSolutionView(nullptr);
        assembler.setPreviousSolution2View(nullptr);
    }

    // Optional parameter validation + defaults.
    system.parameter_registry_.validate(state);
    std::function<std::optional<Real>(std::string_view)> get_real_param_wrapped{};
    std::function<std::optional<params::Value>(std::string_view)> get_param_wrapped{};

    const bool have_param_contracts = !system.parameter_registry_.specs().empty();
    if (have_param_contracts) {
        get_real_param_wrapped = system.parameter_registry_.makeRealGetter(state);
        get_param_wrapped = system.parameter_registry_.makeParamGetter(state);
    }

    assembler.setTime(static_cast<Real>(state.time));
    assembler.setTimeStep(static_cast<Real>(state.dt));
    assembler.setRealParameterGetter(have_param_contracts
                                         ? &get_real_param_wrapped
                                         : (state.getRealParam ? &state.getRealParam : nullptr));
    assembler.setParameterGetter(have_param_contracts
                                     ? &get_param_wrapped
                                     : (state.getParam ? &state.getParam : nullptr));
    forms::jit::external::ExternalCallTableV1 jit_table;
    jit_table.context = state.user_data;
    assembler.setUserData(&jit_table);

    // JIT-friendly constant slots (Real-valued parameters resolved to stable indices).
    std::vector<Real, AlignedAllocator<Real, kFEPreferredAlignmentBytes>> jit_constants;
    if (have_param_contracts && system.parameter_registry_.slotCount() > 0u) {
        const auto slots = system.parameter_registry_.evaluateKernelSlots(state);
        jit_constants.assign(slots.begin(), slots.end());
        assembler.setSystemJITConstants(jit_constants, system.parameter_registry_.slotCount());
    } else {
        assembler.setJITConstants({});
    }
    assembler.setCutIntegrationContext(system.cutIntegrationContext());

    assembler.setCoupledValues({}, {});

    // Inject generalized auxiliary values (neutral path).
    // These populate the auxiliary_inputs/auxiliary_state/auxiliary_outputs fields
    // in AssemblyContext, used by AuxiliaryInputRef/AuxiliaryOutputRef terminals.
    if (!request.suppress_auxiliary_coupling_assembly) {
        auto* input_reg = system.auxiliaryInputRegistryIfPresent();
        auto* aux_mgr = system.auxiliaryStateManagerIfPresent();

        std::span<const Real> aux_inputs;
        if (input_reg && input_reg->totalSize() > 0) {
            aux_inputs = input_reg->all();
        }

        std::span<const Real> aux_state_flat;
        if (aux_mgr && aux_mgr->blockCount() > 0) {
            aux_state_flat = system.auxiliaryStateValues();
        }

        auto aux_outputs = system.auxiliaryOutputValues();
        assembler.setAuxiliaryOutputBindings(system.auxiliaryOutputBindings());

        if (!aux_inputs.empty() || !aux_state_flat.empty() || !aux_outputs.empty()) {
            if (oopTraceEnabled() && !aux_outputs.empty()) {
                std::ostringstream oss;
                oss << "assembleOperator: auxiliary outputs=[";
                for (std::size_t i = 0; i < aux_outputs.size(); ++i) {
                    if (i != 0) {
                        oss << ", ";
                    }
                    oss << aux_outputs[i];
                }
                oss << "]";
                traceLog(oss.str());
            }
            assembler.setAuxiliaryValues(aux_inputs, aux_state_flat, aux_outputs);
        }
    } else {
        // Do not flatten mutable auxiliary caches for an isolated diagnostic,
        // and do not leave bindings from the preceding production assembly
        // visible to a diagnostic form that promises no auxiliary terminals.
        assembler.setAuxiliaryOutputBindings({});
        assembler.setAuxiliaryValues({}, {}, {});
    }

    const auto& mesh = system.meshAccess();

    assembler.setSuppressConstraintInhomogeneity(request.suppress_constraint_inhomogeneity);

    const auto& def = system.operator_registry_.get(request.op);
    auto plan_it = system.assembly_plan_by_op_.find(request.op);
    FE_THROW_IF(plan_it == system.assembly_plan_by_op_.end(), InvalidStateException,
                "assembleOperator: missing assembly plan for operator '" + request.op + "'");
    const auto& plan = plan_it->second;

    assembly::AssemblyResult total;

#ifdef SVMP_FE_ASSEMBLY_TIMING
    auto AO_TP = []() {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
#else
    auto AO_TP = []() -> double { return 0.0; };
#endif
    double ao_setup_end = AO_TP();
    double ao_cell_time = 0.0, ao_boundary_time = 0.0, ao_other_time = 0.0;
    double ao_interior_time = 0.0;
    double ao_interface_time = 0.0;
    double ao_cut_volume_time = 0.0;
    double ao_global_time = 0.0;
    double ao0;

    // Cell-local condensation: the entries of cell-local rows and columns go
    // to the operator's cell records; the retained entries to the backend.
    std::optional<CellLocalCondensationView> condensation_view;
    assembly::GlobalSystemView* const condensation_matrix_out = matrix_out;
    assembly::GlobalSystemView* const condensation_vector_out = vector_out;
    if (condensation != nullptr) {
        FE_THROW_IF(system.hasBorderedGlobalFields() || !system.deployed_aux_entries_.empty(),
                    NotImplementedException,
                    "assembleOperator: cell-local condensation with global or auxiliary unknowns");
        condensation->beginAssembly(request.want_matrix, request.want_vector);
        condensation_view.emplace(*condensation,
                                  request.want_matrix ? matrix_out : nullptr,
                                  request.want_vector ? vector_out : nullptr);
        if (request.want_matrix) {
            matrix_out = &*condensation_view;
        }
        if (request.want_vector) {
            vector_out = &*condensation_view;
        }
    }

    // Cell terms — fused multi-term assembly
    ao0 = AO_TP();
    {
        std::vector<assembly::FusedCellTerm> fused_terms;
        std::unordered_map<std::string, std::vector<assembly::FusedCellTerm>> scoped_fused_terms;
        fused_terms.reserve(plan.cell_terms.size());

        for (const auto& term : plan.cell_terms) {
            const bool want_matrix = request.want_matrix && term.matrix_capable;
            const bool want_vector = request.want_vector && term.vector_capable;
            if (!want_matrix && !want_vector) {
                continue;
            }

            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(term.test_field);
                const auto& trial_field = system.field_registry_.get(term.trial_field);
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' cell term test='" << test_field.name
                    << "' trial='" << trial_field.name << "' want_matrix=" << (want_matrix ? 1 : 0)
                    << " want_vector=" << (want_vector ? 1 : 0);
                traceLog(oss.str());
            }

            assembly::FusedCellTerm ft;
            ft.test_space = term.test_space;
            ft.trial_space = term.trial_space;
            ft.kernel = term.kernel;
            ft.row_dof_map = term.row_dof_map;
            ft.col_dof_map = term.col_dof_map;
            ft.row_dof_offset = term.row_dof_offset;
            ft.col_dof_offset = term.col_dof_offset;
            ft.matrix_view = want_matrix ? matrix_out : nullptr;
            ft.vector_view = want_vector ? vector_out : nullptr;
            ft.assemble_matrix = want_matrix;
            ft.assemble_vector = want_vector;
            if (term.participant_scope.empty()) {
                fused_terms.push_back(ft);
            } else {
                scoped_fused_terms[term.participant_scope].push_back(ft);
            }
        }

        auto assemble_fused_group =
            [&](const assembly::IMeshAccess& active_mesh,
                std::span<const assembly::FusedCellTerm> terms) {
            if (terms.empty()) {
                return;
            }
            const auto fused_t0 = std::chrono::steady_clock::now();
            auto r = assembler.assembleCellsFused(active_mesh, terms);
            mergeAssemblyResult(total, r);

            if (oopTraceEnabled()) {
                const auto fused_t1 = std::chrono::steady_clock::now();
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' fused cell terms ("
                    << terms.size() << " terms) time="
                    << std::chrono::duration<double>(fused_t1 - fused_t0).count();
                traceLog(oss.str());
            }
        };

        if (!fused_terms.empty()) {
            assemble_fused_group(
                mesh,
                std::span<const assembly::FusedCellTerm>(fused_terms.data(), fused_terms.size()));
        }

        for (const auto& [participant_name, terms] : scoped_fused_terms) {
            const auto* participant = system.meshParticipantByName(participant_name);
            FE_THROW_IF(participant == nullptr, InvalidStateException,
                        "assembleOperator: missing mesh participant '" + participant_name + "'");
            ParticipantFilteredMeshAccess participant_mesh(mesh, *participant);
            assemble_fused_group(
                participant_mesh,
                std::span<const assembly::FusedCellTerm>(terms.data(), terms.size()));
        }
    }
    ao_cell_time += AO_TP() - ao0;

    // Boundary terms
    ao0 = AO_TP();
    if (request.assemble_boundary_terms) {
        for (const auto& term : plan.boundary_terms) {
            FE_CHECK_NOT_NULL(term.kernel, "assembleOperator: boundary term kernel");
            const bool want_matrix = request.want_matrix && term.matrix_capable;
            const bool want_vector = request.want_vector && term.vector_capable;
            if (!want_matrix && !want_vector) {
                continue;
            }

            assembler.setRowDofMap(*term.row_dof_map, term.row_dof_offset);
            assembler.setColDofMap(*term.col_dof_map, term.col_dof_offset);

            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(term.test_field);
                const auto& trial_field = system.field_registry_.get(term.trial_field);
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' boundary term marker=" << term.marker
                    << " test='" << test_field.name << "' trial='" << trial_field.name << "' want_matrix="
                    << (want_matrix ? 1 : 0) << " want_vector=" << (want_vector ? 1 : 0);
                traceLog(oss.str());
            }
            const auto term_t0 = std::chrono::steady_clock::now();

            std::unique_ptr<ParticipantFilteredMeshAccess> scoped_mesh;
            const assembly::IMeshAccess* active_mesh = &mesh;
            if (!term.participant_scope.empty()) {
                const auto* participant = system.meshParticipantByName(term.participant_scope);
                FE_THROW_IF(participant == nullptr, InvalidStateException,
                            "assembleOperator: missing mesh participant '" +
                                term.participant_scope + "'");
                scoped_mesh =
                    std::make_unique<ParticipantFilteredMeshAccess>(mesh, *participant);
                active_mesh = scoped_mesh.get();
            }

            auto r = assembler.assembleBoundaryFaces(
                *active_mesh, term.marker, *term.test_space, *term.trial_space, *term.kernel,
                want_matrix ? matrix_out : nullptr,
                want_vector ? vector_out : nullptr);
            mergeAssemblyResult(total, r);

            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(term.test_field);
                const auto& trial_field = system.field_registry_.get(term.trial_field);
                const auto term_t1 = std::chrono::steady_clock::now();
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' boundary term done marker=" << term.marker
                    << " test='" << test_field.name << "' trial='" << trial_field.name << "' time="
                    << std::chrono::duration<double>(term_t1 - term_t0).count();
                traceLog(oss.str());
            }
        }
    }
    ao_boundary_time += AO_TP() - ao0;

    ao0 = AO_TP();
    // Interior face terms (DG)
    if (request.assemble_interior_face_terms) {
        for (const auto& term : plan.interior_terms) {
            FE_CHECK_NOT_NULL(term.kernel, "assembleOperator: interior-face term kernel");
            const bool want_matrix = request.want_matrix && term.matrix_capable;
            const bool want_vector = request.want_vector && term.vector_capable;
            if (!want_matrix && !want_vector) {
                continue;
            }

            assembler.setRowDofMap(*term.row_dof_map, term.row_dof_offset);
            assembler.setColDofMap(*term.col_dof_map, term.col_dof_offset);

            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(term.test_field);
                const auto& trial_field = system.field_registry_.get(term.trial_field);
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' interior-face term test='" << test_field.name
                    << "' trial='" << trial_field.name << "' want_matrix=" << (want_matrix ? 1 : 0)
                    << " want_vector=" << (want_vector ? 1 : 0)
                    << " marker=" << term.marker
                    << " side=" << static_cast<int>(term.side);
                traceLog(oss.str());
            }
            const auto term_t0 = std::chrono::steady_clock::now();

            if (want_matrix) {
                auto r = assembler.assembleInteriorFaces(
                    mesh, *term.test_space, *term.trial_space, *term.kernel, *matrix_out,
                    want_vector ? vector_out : nullptr, term.marker, term.side);
                mergeAssemblyResult(total, r);
            } else {
                assembly::DenseVectorView dummy_matrix(0);
                auto r = assembler.assembleInteriorFaces(
                    mesh, *term.test_space, *term.trial_space, *term.kernel, dummy_matrix,
                    vector_out, term.marker, term.side);
                mergeAssemblyResult(total, r);
            }

            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(term.test_field);
                const auto& trial_field = system.field_registry_.get(term.trial_field);
                const auto term_t1 = std::chrono::steady_clock::now();
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' interior-face term done test='"
                    << test_field.name << "' trial='" << trial_field.name << "' time="
                    << std::chrono::duration<double>(term_t1 - term_t0).count()
                    << " marker=" << term.marker
                    << " side=" << static_cast<int>(term.side);
                traceLog(oss.str());
            }
        }
    }
    ao_interior_time += AO_TP() - ao0;

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    // Interface face terms (InterfaceMesh subset)
    ao0 = AO_TP();
    if (request.assemble_interface_face_terms) {
        for (const auto& term : plan.interface_terms) {
            FE_CHECK_NOT_NULL(term.kernel, "assembleOperator: interface-face term kernel");
            const bool want_matrix = request.want_matrix && term.matrix_capable;
            const bool want_vector = request.want_vector && term.vector_capable;
            if (!want_matrix && !want_vector) {
                continue;
            }

            const auto& test_field = system.field_registry_.get(term.test_field);
            const auto& trial_field = system.field_registry_.get(term.trial_field);
            const auto row_scope =
                (test_field.scope == FieldScope::InterfaceFace)
                    ? assembly::DofEntityScope::InterfaceFace
                    : assembly::DofEntityScope::Cell;
            const auto col_scope =
                (trial_field.scope == FieldScope::InterfaceFace)
                    ? assembly::DofEntityScope::InterfaceFace
                    : assembly::DofEntityScope::Cell;

            assembler.setRowDofMap(*term.row_dof_map, term.row_dof_offset, row_scope);
            assembler.setColDofMap(*term.col_dof_map, term.col_dof_offset, col_scope);

            const auto* cut_context = system.cutIntegrationContext();

            std::unordered_set<int> generated_markers_assembled;
            auto assemble_generated_on_marker = [&](int marker) -> bool {
                if (cut_context == nullptr ||
                    !cut_context->hasGeneratedInterfaceMarker(marker)) {
                    return false;
                }
                if (!generated_markers_assembled.insert(marker).second) {
                    return true;
                }
                const auto generated_t0 = AO_TP();
                if (oopTraceEnabled()) {
                    std::ostringstream oss;
                    oss << "assembleOperator: op='" << request.op
                        << "' generated-interface term marker=" << marker
                        << " test='" << test_field.name << "' trial='" << trial_field.name
                        << "' want_matrix=" << (want_matrix ? 1 : 0)
                        << " want_vector=" << (want_vector ? 1 : 0);
                    traceLog(oss.str());
                }
                auto r = assembler.assembleCutInterfaces(
                    mesh,
                    *cut_context,
                    marker,
                    *term.test_space,
                    *term.trial_space,
                    *term.kernel,
                    want_matrix ? matrix_out : nullptr,
                    want_vector ? vector_out : nullptr,
                    want_matrix,
                    want_vector);
                mergeAssemblyResult(total, r);
                if (oopTraceEnabled()) {
                    std::ostringstream oss;
                    oss << "assembleOperator: op='" << request.op
                        << "' generated-interface term done marker=" << marker
                        << " test='" << test_field.name << "' trial='" << trial_field.name
                        << "' time="
                        << std::chrono::duration<double>(AO_TP() - generated_t0).count()
                        << " want_matrix=" << (want_matrix ? 1 : 0)
                        << " want_vector=" << (want_vector ? 1 : 0);
                    traceLog(oss.str());
                }
                return true;
            };

            auto assemble_on_marker = [&](int marker) {
                bool assembled = false;
                auto it = system.interface_meshes_.find(marker);
                if (it != system.interface_meshes_.end() && it->second) {
                    const auto& iface_mesh = *it->second;

                    if (want_matrix) {
                        auto r = assembler.assembleInterfaceFaces(
                            mesh, iface_mesh, marker, *term.test_space, *term.trial_space, *term.kernel, *matrix_out,
                            want_vector ? vector_out : nullptr);
                        mergeAssemblyResult(total, r);
                    } else {
                        assembly::DenseVectorView dummy_matrix(0);
                        auto r = assembler.assembleInterfaceFaces(
                            mesh, iface_mesh, marker, *term.test_space, *term.trial_space, *term.kernel, dummy_matrix,
                            vector_out);
                        mergeAssemblyResult(total, r);
                    }
                    assembled = true;
                }

                assembled = assemble_generated_on_marker(marker) || assembled;
                FE_THROW_IF(!assembled, InvalidArgumentException,
                            "assembleOperator: missing InterfaceMesh or generated cut-interface rules for interface marker " +
                                std::to_string(marker));
            };

            if (term.marker < 0) {
                bool assembled_any = false;
                for (const auto& kv : system.interface_meshes_) {
                    if (!kv.second) {
                        continue;
                    }
                    assemble_on_marker(kv.first);
                    assembled_any = true;
                }
                if (cut_context != nullptr) {
                    for (const int marker : cut_context->generatedInterfaceMarkers()) {
                        assembled_any = assemble_generated_on_marker(marker) || assembled_any;
                    }
                }
                FE_THROW_IF(!assembled_any, InvalidArgumentException,
                            "assembleOperator: interface-face term requested for all interface markers, but no InterfaceMesh or generated cut-interface rules were registered");
            } else {
                assemble_on_marker(term.marker);
            }
        }
    }
    ao_interface_time += AO_TP() - ao0;
#endif

    // Cut-volume terms from generated level-set volume rules
    ao0 = AO_TP();
    if (!plan.cut_volume_terms.empty()) {
        const auto* cut_context = system.cutIntegrationContext();
        FE_THROW_IF(cut_context == nullptr, InvalidArgumentException,
                    "assembleOperator: cut-volume terms require a registered CutIntegrationContext");
        cut_context->assertAllLevelSetGeometrySnapshotsCurrent(mesh);

        struct CutVolumeAssemblyEntry {
            const FESystem::PlannedCutVolumeTerm* term{nullptr};
            bool want_matrix{false};
            bool want_vector{false};
        };

        std::vector<CutVolumeAssemblyEntry> active_terms;
        active_terms.reserve(plan.cut_volume_terms.size());
        for (const auto& term : plan.cut_volume_terms) {
            FE_CHECK_NOT_NULL(term.kernel, "assembleOperator: cut-volume term kernel");
            const bool want_matrix = request.want_matrix && term.matrix_capable;
            const bool want_vector = request.want_vector && term.vector_capable;
            if (!want_matrix && !want_vector) {
                continue;
            }
            active_terms.push_back(CutVolumeAssemblyEntry{&term, want_matrix, want_vector});
        }

        auto can_compose_cut_volume_term = [](const CutVolumeAssemblyEntry& entry) {
            const auto* term = entry.term;
            FE_CHECK_NOT_NULL(term, "assembleOperator: cut-volume group term");
            FE_CHECK_NOT_NULL(term->kernel, "assembleOperator: cut-volume group kernel");
            const auto required_data = term->kernel->getRequiredData();
            if (assembly::hasFlag(required_data, assembly::RequiredData::MaterialState)) {
                return false;
            }
            const auto material_spec = term->kernel->materialStateSpec();
            return material_spec.bytes_per_qpt == 0u;
        };

        auto same_cut_volume_marker_side_key =
            [](const CutVolumeAssemblyEntry& lhs,
               const CutVolumeAssemblyEntry& rhs) {
                const auto& a = *lhs.term;
                const auto& b = *rhs.term;
                return a.marker == b.marker &&
                       a.side == b.side;
            };

        auto same_cut_volume_insertion_key =
            [](const CutVolumeAssemblyEntry& lhs,
               const CutVolumeAssemblyEntry& rhs) {
                const auto& a = *lhs.term;
                const auto& b = *rhs.term;
                return a.test_field == b.test_field &&
                       a.trial_field == b.trial_field &&
                       a.source_component_tag == b.source_component_tag &&
                       a.test_space == b.test_space &&
                       a.trial_space == b.trial_space &&
                       a.row_dof_map == b.row_dof_map &&
                       a.col_dof_map == b.col_dof_map &&
                       a.row_dof_offset == b.row_dof_offset &&
                       a.col_dof_offset == b.col_dof_offset;
            };

        std::vector<std::vector<std::size_t>> cut_volume_groups;
        std::vector<char> grouped(active_terms.size(), 0);
        for (std::size_t i = 0; i < active_terms.size(); ++i) {
            if (grouped[i]) {
                continue;
            }
            grouped[i] = 1;
            std::vector<std::size_t> group;
            group.push_back(i);
            for (std::size_t j = i + 1u; j < active_terms.size(); ++j) {
                if (grouped[j]) {
                    continue;
                }
                if (same_cut_volume_marker_side_key(active_terms[i], active_terms[j])) {
                    grouped[j] = 1;
                    group.push_back(j);
                }
            }
            cut_volume_groups.push_back(std::move(group));
        }

        std::unordered_set<std::string> logged_cut_volume_diagnostics;
        auto make_cut_volume_diagnostic_context =
            [&](const CutVolumeAssemblyEntry& entry) {
                const auto& test_field =
                    system.field_registry_.get(entry.term->test_field);
                const auto& trial_field =
                    system.field_registry_.get(entry.term->trial_field);
                return assembly::AssemblyDiagnosticContext{
                    request.op,
                    entry.term->source_component_tag,
                    test_field.name,
                    trial_field.name};
            };

        for (const auto& group : cut_volume_groups) {
            if (group.empty()) {
                continue;
            }
            const auto& first_entry = active_terms[group.front()];
            const auto& first = *first_entry.term;
            bool want_matrix = false;
            bool want_vector = false;
            for (const auto idx : group) {
                want_matrix = want_matrix || active_terms[idx].want_matrix;
                want_vector = want_vector || active_terms[idx].want_vector;
            }

            const auto diagnostics_key =
                std::to_string(first.marker) + ":" +
                std::to_string(static_cast<int>(first.side));
            if (logged_cut_volume_diagnostics.insert(diagnostics_key).second) {
                logCutVolumeAssemblyDiagnostics(system, *cut_context, first.marker, first.side);
            }

            for (const auto idx : group) {
                const auto& entry = active_terms[idx];
                const auto& provenance_test_field =
                    system.field_registry_.get(entry.term->test_field);
                const auto& provenance_trial_field =
                    system.field_registry_.get(entry.term->trial_field);
                logCutVolumeRowProvenanceDiagnostics(
                    system,
                    mesh,
                    *cut_context,
                    entry.term->marker,
                    entry.term->side,
                    provenance_test_field.name,
                    provenance_trial_field.name,
                    entry.term->source_component_tag,
                    entry.term->row_dof_map,
                    entry.term->col_dof_map,
                    entry.term->row_dof_offset,
                    entry.term->col_dof_offset,
                    request.op,
                    entry.want_matrix,
                    entry.want_vector);
            }

            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(first.test_field);
                const auto& trial_field = system.field_registry_.get(first.trial_field);
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' cut-volume "
                    << (group.size() > 1u ? "fused group" : "term")
                    << " marker=" << first.marker
                    << " side=" << cutIntegrationSideName(first.side)
                    << " source_component='" << first.source_component_tag << "'"
                    << " test='" << test_field.name << "' trial='" << trial_field.name
                    << "' terms=" << group.size()
                    << "' want_matrix=" << (want_matrix ? 1 : 0)
                    << " want_vector=" << (want_vector ? 1 : 0);
                traceLog(oss.str());
            }

            const auto cut_term_t0 = AO_TP();
            assembly::AssemblyResult r;
            if (group.size() == 1u) {
                assembler.setRowDofMap(*first.row_dof_map, first.row_dof_offset);
                assembler.setColDofMap(*first.col_dof_map, first.col_dof_offset);
                const auto diagnostic_context =
                    make_cut_volume_diagnostic_context(first_entry);
                ScopedAssemblyDiagnosticContext scoped_diagnostic_context(
                    assembler,
                    &diagnostic_context);
                r = assembler.assembleCutVolumes(
                    mesh,
                    *cut_context,
                    first.marker,
                    first.side,
                    *first.test_space,
                    *first.trial_space,
                    *first.kernel,
                    first_entry.want_matrix ? matrix_out : nullptr,
                    first_entry.want_vector ? vector_out : nullptr,
                    first_entry.want_matrix,
                    first_entry.want_vector);
            } else {
                std::vector<std::vector<std::size_t>> insertion_groups;
                std::vector<char> insertion_grouped(group.size(), 0);
                for (std::size_t gi = 0; gi < group.size(); ++gi) {
                    if (insertion_grouped[gi]) {
                        continue;
                    }
                    insertion_grouped[gi] = 1;
                    std::vector<std::size_t> insertion_group;
                    insertion_group.push_back(group[gi]);
                    if (can_compose_cut_volume_term(active_terms[group[gi]])) {
                        for (std::size_t gj = gi + 1u; gj < group.size(); ++gj) {
                            if (insertion_grouped[gj]) {
                                continue;
                            }
                            if (can_compose_cut_volume_term(active_terms[group[gj]]) &&
                                same_cut_volume_insertion_key(
                                    active_terms[group[gi]],
                                    active_terms[group[gj]])) {
                                insertion_grouped[gj] = 1;
                                insertion_group.push_back(group[gj]);
                            }
                        }
                    }
                    insertion_groups.push_back(std::move(insertion_group));
                }

                std::vector<assembly::FusedCellTerm> terms;
                std::vector<std::optional<assembly::AssemblyDiagnosticContext>>
                    term_diagnostic_contexts;
                std::vector<std::unique_ptr<CompositeCutVolumeCellKernel>> composite_storage;
                terms.reserve(insertion_groups.size());
                term_diagnostic_contexts.reserve(insertion_groups.size());
                composite_storage.reserve(insertion_groups.size());
                for (const auto& insertion_group : insertion_groups) {
                    const auto first_idx = insertion_group.front();
                    const auto& first_insertion_entry = active_terms[first_idx];
                    const auto& first_insertion = *first_insertion_entry.term;
                    bool group_want_matrix = false;
                    bool group_want_vector = false;
                    for (const auto idx : insertion_group) {
                        group_want_matrix = group_want_matrix || active_terms[idx].want_matrix;
                        group_want_vector = group_want_vector || active_terms[idx].want_vector;
                    }

                    assembly::AssemblyKernel* kernel = first_insertion.kernel;
                    if (insertion_group.size() > 1u) {
                        std::vector<CompositeCutVolumeCellKernel::Term> composite_terms;
                        composite_terms.reserve(insertion_group.size());
                        for (const auto idx : insertion_group) {
                            const auto& entry = active_terms[idx];
                            composite_terms.push_back(CompositeCutVolumeCellKernel::Term{
                                entry.term->kernel,
                                entry.want_matrix,
                                entry.want_vector});
                        }
                        composite_storage.push_back(
                            std::make_unique<CompositeCutVolumeCellKernel>(
                                std::move(composite_terms)));
                        kernel = composite_storage.back().get();
                    }

                    assembly::FusedCellTerm fused_term;
                    fused_term.test_space = first_insertion.test_space;
                    fused_term.trial_space = first_insertion.trial_space;
                    fused_term.kernel = kernel;
                    fused_term.row_dof_map = first_insertion.row_dof_map;
                    fused_term.col_dof_map = first_insertion.col_dof_map;
                    fused_term.row_dof_offset = first_insertion.row_dof_offset;
                    fused_term.col_dof_offset = first_insertion.col_dof_offset;
                    fused_term.matrix_view = group_want_matrix ? matrix_out : nullptr;
                    fused_term.vector_view = group_want_vector ? vector_out : nullptr;
                    fused_term.assemble_matrix = group_want_matrix;
                    fused_term.assemble_vector = group_want_vector;
                    fused_term.source_component_tag =
                        first_insertion.source_component_tag;
                    if (insertion_group.size() == 1u) {
                        auto diagnostic_context =
                            make_cut_volume_diagnostic_context(
                                first_insertion_entry);
                        fused_term.diagnostic_context = diagnostic_context;
                        term_diagnostic_contexts.emplace_back(
                            std::move(diagnostic_context));
                    } else {
                        auto diagnostic_context =
                            make_cut_volume_diagnostic_context(
                                first_insertion_entry);
                        fused_term.diagnostic_context = diagnostic_context;
                        term_diagnostic_contexts.emplace_back(
                            std::move(diagnostic_context));
                    }
                    terms.push_back(std::move(fused_term));
                }

                if (terms.size() == 1u) {
                    const auto& term = terms.front();
                    assembler.setRowDofMap(*term.row_dof_map, term.row_dof_offset);
                    assembler.setColDofMap(*term.col_dof_map, term.col_dof_offset);
                    const auto* diagnostic_context =
                        term_diagnostic_contexts.front()
                            ? &*term_diagnostic_contexts.front()
                            : nullptr;
                    ScopedAssemblyDiagnosticContext scoped_diagnostic_context(
                        assembler,
                        diagnostic_context);
                    r = assembler.assembleCutVolumes(
                        mesh,
                        *cut_context,
                        first.marker,
                        first.side,
                        *term.test_space,
                        *term.trial_space,
                        *term.kernel,
                        term.assemble_matrix ? term.matrix_view : nullptr,
                        term.assemble_vector ? term.vector_view : nullptr,
                        term.assemble_matrix,
                        term.assemble_vector);
                } else if (cutVolumeFusionDisabled()) {
                    for (std::size_t term_index = 0u;
                         term_index < terms.size();
                         ++term_index) {
                        const auto& term = terms[term_index];
                        assembler.setRowDofMap(*term.row_dof_map, term.row_dof_offset);
                        assembler.setColDofMap(*term.col_dof_map, term.col_dof_offset);
                        const auto* diagnostic_context =
                            term_diagnostic_contexts[term_index]
                                ? &*term_diagnostic_contexts[term_index]
                                : nullptr;
                        ScopedAssemblyDiagnosticContext scoped_diagnostic_context(
                            assembler,
                            diagnostic_context);
                        auto part = assembler.assembleCutVolumes(
                            mesh,
                            *cut_context,
                            first.marker,
                            first.side,
                            *term.test_space,
                            *term.trial_space,
                            *term.kernel,
                            term.assemble_matrix ? term.matrix_view : nullptr,
                            term.assemble_vector ? term.vector_view : nullptr,
                            term.assemble_matrix,
                            term.assemble_vector);
                        mergeAssemblyResult(r, part);
                    }
                } else {
                    ScopedAssemblyDiagnosticContext scoped_diagnostic_context(
                        assembler,
                        nullptr);
                    r = assembler.assembleCutVolumesFused(
                        mesh,
                        *cut_context,
                        first.marker,
                        first.side,
                        std::span<const assembly::FusedCellTerm>(terms.data(), terms.size()));
                }
            }
            mergeAssemblyResult(total, r);
            if (oopTraceEnabled()) {
                const auto& test_field = system.field_registry_.get(first.test_field);
                const auto& trial_field = system.field_registry_.get(first.trial_field);
                std::ostringstream oss;
                oss << "assembleOperator: op='" << request.op << "' cut-volume "
                    << (group.size() > 1u ? "fused group" : "term")
                    << " done marker=" << first.marker
                    << " side=" << cutIntegrationSideName(first.side)
                    << " test='" << test_field.name << "' trial='" << trial_field.name
                    << "' terms=" << group.size()
                    << "' time="
                    << std::chrono::duration<double>(AO_TP() - cut_term_t0).count()
                    << " want_matrix=" << (want_matrix ? 1 : 0)
                    << " want_vector=" << (want_vector ? 1 : 0);
                traceLog(oss.str());
            }
        }
    }
    ao_cut_volume_time += AO_TP() - ao0;

    // Global (non-element-local) terms (e.g., contact)
    ao0 = AO_TP();
    if (request.assemble_global_terms) {
        for (auto* kernel : plan.global_terms) {
            FE_CHECK_NOT_NULL(kernel, "assembleOperator: global term kernel");
            auto r = kernel->assemble(system, request, state,
                                      request.want_matrix ? matrix_out : nullptr,
                                      request.want_vector ? vector_out : nullptr);
            mergeAssemblyResult(total, r);
        }
    }
    ao_global_time += AO_TP() - ao0;

    if (condensation != nullptr) {
        if (request.want_matrix) {
            FE_CHECK_NOT_NULL(condensation_matrix_out, "assembleOperator: condensed matrix");
            condensation->finishMatrix(*condensation_matrix_out);
        }
        if (request.want_vector) {
            FE_CHECK_NOT_NULL(condensation_vector_out, "assembleOperator: condensed vector");
            condensation->finishVector(*condensation_vector_out);
        }
        matrix_out = condensation_matrix_out;
        vector_out = condensation_vector_out;
    }

    ao_other_time = ao_interior_time + ao_interface_time + ao_cut_volume_time + ao_global_time;

    assembler.finalize(request.want_matrix ? matrix_out : nullptr,
                       request.want_vector ? vector_out : nullptr);
    if (bordered_global_split.has_value()) {
        // Every rank holds its cells' share of the bordered blocks: sum them.
        synchronizeBorderedCouplingForReplicatedSolve(
            bordered_global_coupling, request.want_matrix, request.want_vector, system.dofHandler().mpiComm(),
            bordered_global_split->contributions(), /*exact=*/true);
        matrix_out = backend_matrix_out;
        vector_out = backend_vector_out;
        bordered_global_split.reset();
    }

#ifdef SVMP_FE_ASSEMBLY_TIMING
    {
        int rank = 0;
        int size = 1;
        const double ao_total = ao_cell_time + ao_boundary_time + ao_other_time;
        std::array<double, 8> local_times{
            ao_total,
            ao_cell_time,
            ao_boundary_time,
            ao_other_time,
            ao_interior_time,
            ao_interface_time,
            ao_cut_volume_time,
            ao_global_time
        };
        std::array<double, 8> min_times = local_times;
        std::array<double, 8> max_times = local_times;
        std::array<double, 8> sum_times = local_times;
#if FE_HAS_MPI
        int mpi_init = 0;
        MPI_Initialized(&mpi_init);
        if (mpi_init) {
            const auto comm = system.dofHandler().mpiComm();
            MPI_Comm_rank(comm, &rank);
            MPI_Comm_size(comm, &size);
            MPI_Allreduce(local_times.data(), min_times.data(),
                          static_cast<int>(local_times.size()),
                          MPI_DOUBLE, MPI_MIN, comm);
            MPI_Allreduce(local_times.data(), max_times.data(),
                          static_cast<int>(local_times.size()),
                          MPI_DOUBLE, MPI_MAX, comm);
            MPI_Allreduce(local_times.data(), sum_times.data(),
                          static_cast<int>(local_times.size()),
                          MPI_DOUBLE, MPI_SUM, comm);
        }
#endif
        if (rank == 0) {
            if (ao_total > 1e-7) {
                std::fprintf(stderr,
                    "  === assembleOperator TIMING (rank 0, op='%s') ===\n"
                        "    Total:              %9.6f s\n"
                        "    Cell terms:         %9.6f s  (%5.1f%%)\n"
                        "    Boundary terms:     %9.6f s  (%5.1f%%)\n"
                        "    Other (DG+global):  %9.6f s  (%5.1f%%)\n"
                        "      Interior faces:   %9.6f s  (%5.1f%%)\n"
                        "      Interface faces:  %9.6f s  (%5.1f%%)\n"
                        "      Cut volumes:      %9.6f s  (%5.1f%%)\n"
                        "      Global terms:     %9.6f s  (%5.1f%%)\n",
                    request.op.c_str(),
                    ao_total,
                    ao_cell_time,     100.0 * ao_cell_time     / ao_total,
                    ao_boundary_time, 100.0 * ao_boundary_time / ao_total,
                    ao_other_time,    100.0 * ao_other_time    / ao_total,
                    ao_interior_time, 100.0 * ao_interior_time / ao_total,
                    ao_interface_time,100.0 * ao_interface_time/ ao_total,
                    ao_cut_volume_time,100.0 * ao_cut_volume_time/ ao_total,
                    ao_global_time,   100.0 * ao_global_time   / ao_total);
                if (size > 1) {
                    std::fprintf(stderr,
                        "    MPI ranks:          %d\n"
                        "    Rank min/mean/max total:    %9.6f / %9.6f / %9.6f s\n"
                        "    Rank min/mean/max cell:     %9.6f / %9.6f / %9.6f s\n"
                        "    Rank min/mean/max boundary: %9.6f / %9.6f / %9.6f s\n"
                        "    Rank min/mean/max other:    %9.6f / %9.6f / %9.6f s\n"
                        "    Rank min/mean/max cut-vol:  %9.6f / %9.6f / %9.6f s\n",
                        size,
                        min_times[0], sum_times[0] / static_cast<double>(size), max_times[0],
                        min_times[1], sum_times[1] / static_cast<double>(size), max_times[1],
                        min_times[2], sum_times[2] / static_cast<double>(size), max_times[2],
                        min_times[3], sum_times[3] / static_cast<double>(size), max_times[3],
                        min_times[6], sum_times[6] / static_cast<double>(size), max_times[6]);
                }
                std::fprintf(stderr,
                    "  ================================================\n");
                const auto memory = readProcessMemorySnapshot();
                // Rank 0 of the system's communicator only (this block).
                logRecord(LogRecord("SystemAssembly", "process memory")
                              .diagnostic("process_memory")
                              .text("phase", "assemble_operator")
                              .value("rank", rank)
                              .quoted("op", request.op)
                              .value("process_vm_kb", memory.vm_kb)
                              .value("process_rss_kb", memory.rss_kb));
            }
        }
    }
#endif

    // Isolated diagnostic operators must leave the production generalized
    // auxiliary state and algebraic recovery data untouched. Their ordinary
    // FE cells/faces/global terms have already been finalized and timed; skip
    // all partitioned-output, mixed auxiliary, reduced, local-condensed, and
    // bordered coupling injection below.
    if (request.suppress_auxiliary_coupling_assembly) {
        return total;
    }

    const bool has_partitioned_output_coupling =
        request.want_matrix &&
        std::any_of(system.deployed_aux_entries_.begin(),
                    system.deployed_aux_entries_.end(),
                    [&](const auto& entry) {
                        if (!entry.materialized ||
                            entry.spec.solve_mode != AuxiliarySolveMode::Partitioned) {
                            return false;
                        }
                        if (!entry.deriv_provider || entry.output_ids.empty()) {
                            return false;
                        }
                        return !system.consumersOfEntry_(entry).empty();
                    });

    if (has_partitioned_output_coupling &&
        system.auxiliaryStateManagerIfPresent() &&
        !system.auxiliaryOperatorRegistryIfPresent()) {
        auto& aux_registry = system.auxiliaryOperatorRegistry();
        if (!aux_registry.isLayoutFinalized()) {
            aux_registry.finalizeLayout();
        }
    }

    // Monolithic auxiliary assembly: inject auxiliary residual/Jacobian
    // contributions.  For entries within PDE DOF range, forward to the
    // FSILS matrix/vector.  For entries involving auxiliary DOFs (outside
    // FSILS bounds), capture into bordered coupling storage for post-solve
    // static condensation. Partitioned FE-coupled outputs also reuse this
    // path to emit exact field-side reduced updates when their outputs are
    // consumed by PDE forms.
    if (system.auxiliaryStateManagerIfPresent() &&
        system.auxiliaryOperatorRegistryIfPresent()) {
        auto* aux_registry = system.auxiliaryOperatorRegistryIfPresent();
        const bool has_monolithic_deployments =
            std::any_of(system.deployed_aux_entries_.begin(),
                        system.deployed_aux_entries_.end(),
                        [](const auto& entry) {
                            return entry.spec.solve_mode == AuxiliarySolveMode::Monolithic;
                        });
        const bool has_auxiliary_operators = !aux_registry->operatorNames().empty();
        if (!has_monolithic_deployments &&
            !has_auxiliary_operators &&
            !has_partitioned_output_coupling) {
            return total;
        }

        std::size_t n_field_dofs = 0;
        if (system.dofHandler().getEntityDofMap()) {
            n_field_dofs = static_cast<std::size_t>(
                system.dofHandler().getNumDofs());
        } else if (!state.u.empty()) {
            n_field_dofs = state.u.size();
        }

        int n_aux = 0;
        if (aux_registry->isLayoutFinalized()) {
            const auto mixed = aux_registry->composeMixedLayout(n_field_dofs);
            n_aux = static_cast<int>(mixed.n_aux_unknowns);
        }

        if (n_aux > 0) {
            auto& bc = system.borderedCoupling();
            const auto mixed_for_bordered =
                aux_registry->composeMixedLayout(n_field_dofs);

            auto layoutBlockFor = [&](std::string_view name)
                -> const AuxiliaryBlockUnknownLayout* {
                for (const auto& block : mixed_for_bordered.aux_layout.blocks) {
                    if (block.name == name) {
                        return &block;
                    }
                }
                return nullptr;
            };

            auto populate_bordered_metadata = [&]() {
                bc.aux_blocks.clear();
                bc.aux_variable_kinds.clear();
                bc.aux_row_owner_ranks.assign(static_cast<std::size_t>(bc.n_aux), -1);
                bc.aux_row_owner_routed.assign(static_cast<std::size_t>(bc.n_aux), char{0});
                bc.aux_row_local_contribution_flags.assign(
                    static_cast<std::size_t>(bc.n_aux), 0);
                bc.aux_row_global_contributor_counts.assign(
                    static_cast<std::size_t>(bc.n_aux), 0);
                bc.aux_self_terms_replicated = true;

                std::size_t aux_row_offset = 0;
                for (const auto& entry : system.deployed_aux_entries_) {
                    if (entry.spec.solve_mode != AuxiliarySolveMode::Monolithic ||
                        entry.lower_to_direct_only ||
                        entry.local_condensed) {
                        continue;
                    }

                    if (entry.spec.scope == AuxiliaryStateScope::Node ||
                        entry.spec.scope == AuxiliaryStateScope::Region) {
                        bc.aux_self_terms_replicated = false;
                    }

                    const AuxiliaryBlockStorage* blk_ptr = nullptr;
                    int block_dim = entry.spec.size;
                    if (auto* mgr = system.auxiliaryStateManagerIfPresent();
                        mgr && mgr->hasBlock(entry.instance_name)) {
                        blk_ptr = &mgr->getBlock(entry.instance_name);
                        block_dim = static_cast<int>(blk_ptr->storageSize());
                    }
                    bc.aux_blocks.push_back({entry.instance_name, block_dim});

                    const auto* layout_block = layoutBlockFor(entry.instance_name);
                    const auto block_rows = static_cast<std::size_t>(
                        std::max(block_dim, 0));
                    const bool owner_routed =
                        layout_block != nullptr &&
                        (layout_block->row_ownership ==
                             backends::MixedRowOwnershipPolicy::BackendDofOwner ||
                         layout_block->row_ownership ==
                             backends::MixedRowOwnershipPolicy::RegionOwner);

                    for (std::size_t local_row = 0; local_row < block_rows; ++local_row) {
                        const auto global_row = aux_row_offset + local_row;
                        if (global_row >= bc.aux_row_owner_ranks.size()) {
                            break;
                        }
                        int owner = -1;
                        if (layout_block != nullptr) {
                            if (local_row < layout_block->row_owner_ranks.size()) {
                                owner = layout_block->row_owner_ranks[local_row];
                            } else if (layout_block->row_ownership ==
                                           backends::MixedRowOwnershipPolicy::SingleOwner) {
                                owner = layout_block->single_owner_rank;
                            }
                        }
                        bc.aux_row_owner_ranks[global_row] = owner;
                        bc.aux_row_owner_routed[global_row] =
                            owner_routed ? char{1} : char{0};
                    }
                    aux_row_offset += block_rows;

                    const auto& meta = entry.model->structuralMetadata();
                    const auto& kinds = meta.variable_kinds;
                    const int stride = entry.spec.size;
                    std::size_t entity_count = entry.explicit_entity_count;
                    auto ordering = entry.spec.ordering;
                    if (blk_ptr != nullptr) {
                        entity_count = blk_ptr->entityCount();
                        ordering = blk_ptr->ordering();
                    } else if (entity_count == 0) {
                        entity_count = 1;
                    }
                    auto kind_at = [&](int component) {
                        const auto idx = static_cast<std::size_t>(component);
                        return (idx < kinds.size())
                            ? kinds[idx]
                            : AuxiliaryVariableKind::Differential;
                    };
                    if (ordering == AuxiliaryEntityOrdering::ByComponentThenEntity) {
                        for (int c = 0; c < stride; ++c) {
                            for (std::size_t e = 0; e < entity_count; ++e) {
                                (void)e;
                                bc.aux_variable_kinds.push_back(kind_at(c));
                            }
                        }
                    } else {
                        for (std::size_t e = 0; e < entity_count; ++e) {
                            (void)e;
                            for (int c = 0; c < stride; ++c) {
                                bc.aux_variable_kinds.push_back(kind_at(c));
                            }
                        }
                    }
                }
            };

            // Only reset bordered blocks when assembling the Jacobian.
            // Residual-only assembly must not clear the Jacobian blocks
            // (D, B, Ct) that were populated during the J+r assembly.
            if (request.want_matrix) {
                bc.resize(n_aux, n_field_dofs);
                populate_bordered_metadata();
            } else if (!bc.active) {
                // First call (residual-only before any J+r): initialize.
                bc.resize(n_aux, n_field_dofs);
                populate_bordered_metadata();
            }
            // Always re-zero g (auxiliary residual) since it changes each assembly.
            std::fill(bc.g.begin(), bc.g.end(), 0.0);

            // Create a wrapper view that routes aux-DOF entries to bordered
            // storage and PDE-range entries to the real FSILS views.
            struct BorderedView final : public assembly::GlobalSystemView {
                assembly::GlobalSystemView* inner_mat;
                assembly::GlobalSystemView* inner_vec;
                FESystem::BorderedCouplingData* bc;
                GlobalIndex nf; // n_field_dofs
                int rank{0};

                [[nodiscard]] bool ownsAuxRow(std::size_t aux_row) const noexcept
                {
                    if (bc == nullptr ||
                        aux_row >= bc->aux_row_owner_routed.size() ||
                        bc->aux_row_owner_routed[aux_row] == char{0}) {
                        return true;
                    }
                    return aux_row < bc->aux_row_owner_ranks.size() &&
                           bc->aux_row_owner_ranks[aux_row] == rank;
                }

                void markAuxRowContribution(std::size_t aux_row) const noexcept
                {
                    if (bc == nullptr ||
                        aux_row >= bc->aux_row_owner_routed.size() ||
                        bc->aux_row_owner_routed[aux_row] == char{0} ||
                        aux_row >= bc->aux_row_local_contribution_flags.size()) {
                        return;
                    }
                    bc->aux_row_local_contribution_flags[aux_row] = 1;
                }

                void addMatrixEntries(std::span<const GlobalIndex> row_dofs,
                    std::span<const GlobalIndex> col_dofs,
                    std::span<const Real> vals, assembly::AddMode mode) override
                {
                    const auto nr = row_dofs.size();
                    const auto nc = col_dofs.size();
                    for (std::size_t i = 0; i < nr; ++i) {
                        const auto r = row_dofs[i];
                        for (std::size_t j = 0; j < nc; ++j) {
                            const auto c = col_dofs[j];
                            const auto v = vals[i * nc + j];
                            if (std::abs(v) < 1e-30) continue;

                            if (r < nf && c < nf) {
                                // PDE×PDE → forward to FSILS
                                if (inner_mat) inner_mat->addMatrixEntry(r, c, v, mode);
                            } else if (r >= nf && c >= nf) {
                                // Aux×Aux → D block
                                const auto aux_row = static_cast<std::size_t>(r - nf);
                                const auto aux_col = static_cast<std::size_t>(c - nf);
                                const auto na = static_cast<std::size_t>(bc->n_aux);
                                if (aux_row < na && aux_col < na && ownsAuxRow(aux_row)) {
                                    bc->D[aux_row * na + aux_col] += v;
                                    markAuxRowContribution(aux_row);
                                }
                            } else if (r < nf && c >= nf) {
                                // PDE×Aux → B block (col-major: B[r + nf*aux_col])
                                const auto aux_col = static_cast<std::size_t>(c - nf);
                                if (aux_col < static_cast<std::size_t>(bc->n_aux))
                                    bc->B[static_cast<std::size_t>(r) + bc->n_field_dofs * aux_col] += v;
                            } else {
                                // Aux×PDE → C^T block (row-major: Ct[aux_row * nf + col])
                                const auto aux_row = static_cast<std::size_t>(r - nf);
                                if (aux_row < static_cast<std::size_t>(bc->n_aux) &&
                                    ownsAuxRow(aux_row)) {
                                    bc->Ct[aux_row * bc->n_field_dofs + static_cast<std::size_t>(c)] += v;
                                    markAuxRowContribution(aux_row);
                                }
                            }
                        }
                    }
                }
                void addMatrixEntries(std::span<const GlobalIndex> dofs,
                    std::span<const Real> vals, assembly::AddMode mode) override
                { addMatrixEntries(dofs, dofs, vals, mode); }
                void addMatrixEntry(GlobalIndex r, GlobalIndex c, Real v, assembly::AddMode mode) override {
                    std::array<GlobalIndex,1> rd{r}, cd{c};
                    std::array<Real,1> vv{v};
                    addMatrixEntries(rd, cd, vv, mode);
                }
                void addVectorEntries(std::span<const GlobalIndex> dofs,
                    std::span<const Real> vals, assembly::AddMode mode) override
                {
                    for (std::size_t i = 0; i < dofs.size(); ++i) {
                        if (dofs[i] < nf) {
                            if (inner_vec) inner_vec->addVectorEntry(dofs[i], vals[i], mode);
                        } else {
                            const auto aux_row = static_cast<std::size_t>(dofs[i] - nf);
                            if (aux_row < static_cast<std::size_t>(bc->n_aux) &&
                                ownsAuxRow(aux_row)) {
                                bc->g[aux_row] += vals[i];
                                if (std::abs(vals[i]) > Real(1e-30)) {
                                    markAuxRowContribution(aux_row);
                                }
                            }
                        }
                    }
                }
                void addVectorEntry(GlobalIndex d, Real v, assembly::AddMode mode) override {
                    std::array<GlobalIndex,1> dd{d};
                    std::array<Real,1> vv{v};
                    addVectorEntries(dd, vv, mode);
                }
                // Pass-through for unused methods.
                void setDiagonal(std::span<const GlobalIndex> d, std::span<const Real> v) override { if (inner_mat) inner_mat->setDiagonal(d, v); }
                void setDiagonal(GlobalIndex d, Real v) override { if (inner_mat) inner_mat->setDiagonal(d, v); }
                void zeroRows(std::span<const GlobalIndex> d, bool b) override { if (inner_mat) inner_mat->zeroRows(d, b); }
                void setVectorEntries(std::span<const GlobalIndex> d, std::span<const Real> v) override { if (inner_vec) inner_vec->setVectorEntries(d, v); }
                void zeroVectorEntries(std::span<const GlobalIndex> d) override { if (inner_vec) inner_vec->zeroVectorEntries(d); }
                [[nodiscard]] Real getVectorEntry(GlobalIndex d) const override { return inner_vec ? inner_vec->getVectorEntry(d) : 0.0; }
                void beginAssemblyPhase() override {}
                void endAssemblyPhase() override {}
                void finalizeAssembly() override {}
                [[nodiscard]] assembly::AssemblyPhase getPhase() const noexcept override { return assembly::AssemblyPhase::Building; }
                [[nodiscard]] bool hasMatrix() const noexcept override { return inner_mat != nullptr; }
                [[nodiscard]] bool hasVector() const noexcept override { return inner_vec != nullptr; }
                [[nodiscard]] GlobalIndex numRows() const noexcept override { return nf + bc->n_aux; }
                [[nodiscard]] GlobalIndex numCols() const noexcept override { return nf + bc->n_aux; }
                [[nodiscard]] std::string backendName() const override { return "BorderedView"; }
                void zero() override {}
            };

            BorderedView bview;
            bview.inner_mat = (request.want_matrix ? matrix_out : nullptr);
            bview.inner_vec = (request.want_vector ? vector_out : nullptr);
            bview.bc = &bc;
            bview.nf = static_cast<GlobalIndex>(n_field_dofs);
            bview.rank = 0;
#if FE_HAS_MPI
            {
                int mpi_initialized = 0;
                MPI_Initialized(&mpi_initialized);
                if (mpi_initialized) {
                    MPI_Comm_rank(system.dofHandler().mpiComm(), &bview.rank);
                }
            }
#endif

            system.assembleMixedAuxiliaryIntoGlobal(
                state, &bview, &bview,
                request.want_matrix, request.want_vector,
                n_field_dofs, request.is_nonlinear_iteration);

            synchronizeBorderedCouplingForReplicatedSolve(
                bc, request.want_matrix, request.want_vector, system.dofHandler().mpiComm());
        } else {
            if (request.want_matrix && !system.hasBorderedGlobalFields()) {
                system.borderedCoupling().clear();
            }
            system.assembleMixedAuxiliaryIntoGlobal(
                state, matrix_out, vector_out,
                request.want_matrix, request.want_vector,
                n_field_dofs, request.is_nonlinear_iteration);
        }
    }

    return total;
}

} // namespace systems
} // namespace FE
} // namespace svmp
