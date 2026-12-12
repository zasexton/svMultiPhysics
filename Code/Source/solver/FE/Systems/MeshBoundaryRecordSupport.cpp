/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/MeshBoundaryRecordSupport.h"

#include "Core/FEException.h"
#include "Core/MpiCollectiveTrace.h"
#include "Core/WordDigest.h"
#include "Forms/FormExpr.h"
#include "Systems/SystemsExceptions.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace svmp {
namespace FE {
namespace systems {
namespace record_support {

namespace {

template <typename T, typename Append>
void appendMeshBoundaryOptional(
    MeshBoundaryConsensusTokens& tokens,
    const std::optional<T>& value,
    Append&& append)
{
    appendMeshBoundaryToken(tokens, value.has_value() ? 1u : 0u);
    if (value.has_value()) {
        append(tokens, *value);
    }
}

void appendMeshBoundarySpaceSignature(
    MeshBoundaryConsensusTokens& tokens,
    const forms::SpaceSignature* signature)
{
    appendMeshBoundaryToken(tokens, signature == nullptr ? 0u : 1u);
    if (signature == nullptr) {
        return;
    }
    appendMeshBoundaryIntegral(tokens, signature->space_type);
    appendMeshBoundaryIntegral(tokens, signature->field_type);
    appendMeshBoundaryIntegral(tokens, signature->continuity);
    appendMeshBoundaryIntegral(tokens, signature->value_dimension);
    appendMeshBoundaryIntegral(
        tokens, signature->topological_dimension);
    appendMeshBoundaryIntegral(tokens, signature->polynomial_order);
    appendMeshBoundaryIntegral(tokens, signature->element_type);
}

void appendMeshBoundaryExpression(
    MeshBoundaryConsensusTokens& tokens,
    const forms::FormExprNode* node,
    bool& contains_opaque_callable)
{
    appendMeshBoundaryToken(tokens, node == nullptr ? 0u : 1u);
    if (node == nullptr) {
        return;
    }
    appendMeshBoundaryIntegral(tokens, node->type());
    appendMeshBoundaryOptional(
        tokens,
        node->constantValue(),
        [](auto& out, Real value) {
            appendMeshBoundaryToken(
                out, generatedBoundaryTraceRealBits(value));
        });
    const auto append_int = [](auto& out, int value) {
        appendMeshBoundaryIntegral(out, value);
    };
    appendMeshBoundaryOptional(tokens, node->identityDim(), append_int);
    appendMeshBoundaryOptional(tokens, node->boundaryMarker(), append_int);
    appendMeshBoundaryOptional(tokens, node->interfaceMarker(), append_int);
    appendMeshBoundaryOptional(
        tokens,
        node->cutVolumeSide(),
        [](auto& out, forms::CutVolumeSide value) {
            appendMeshBoundaryIntegral(out, value);
        });
    appendMeshBoundaryOptional(tokens, node->componentIndex0(), append_int);
    appendMeshBoundaryOptional(tokens, node->componentIndex1(), append_int);
    appendMeshBoundaryOptional(tokens, node->tensorRows(), append_int);
    appendMeshBoundaryOptional(tokens, node->tensorCols(), append_int);
    appendMeshBoundaryOptional(tokens, node->indexRank(), append_int);
    appendMeshBoundaryOptional(
        tokens,
        node->indexIds(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendMeshBoundaryIntegral(out, value);
            }
        });
    appendMeshBoundaryOptional(
        tokens,
        node->indexExtents(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendMeshBoundaryIntegral(out, value);
            }
        });
    appendMeshBoundaryOptional(
        tokens,
        node->indexNames(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendMeshBoundaryString(out, value);
            }
        });
    appendMeshBoundaryOptional(
        tokens,
        node->indexVariances(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendMeshBoundaryIntegral(out, value);
            }
        });
    appendMeshBoundaryOptional(
        tokens, node->constitutiveOutputIndex(), append_int);
    appendMeshBoundarySpaceSignature(tokens, node->spaceSignature());
    appendMeshBoundaryOptional(
        tokens, node->timeDerivativeOrder(), append_int);
    appendMeshBoundaryOptional(
        tokens,
        node->fieldId(),
        [](auto& out, FieldId value) {
            appendMeshBoundaryIntegral(out, value);
        });
    appendMeshBoundaryOptional(
        tokens,
        node->symbolName(),
        [](auto& out, std::string_view value) {
            appendMeshBoundaryString(out, value);
        });
    appendMeshBoundaryOptional(
        tokens,
        node->slotIndex(),
        [](auto& out, std::uint32_t value) {
            appendMeshBoundaryIntegral(out, value);
        });
    appendMeshBoundaryOptional(tokens, node->historyIndex(), append_int);
    appendMeshBoundaryOptional(
        tokens,
        node->stateOffsetBytes(),
        [](auto& out, std::uint32_t value) {
            appendMeshBoundaryIntegral(out, value);
        });
    appendMeshBoundaryOptional(tokens, node->eigenIndex(), append_int);
    appendMeshBoundaryOptional(
        tokens,
        node->fromConfiguration(),
        [](auto& out, forms::GeometryConfiguration value) {
            appendMeshBoundaryIntegral(out, value);
        });
    appendMeshBoundaryOptional(
        tokens,
        node->toConfiguration(),
        [](auto& out, forms::GeometryConfiguration value) {
            appendMeshBoundaryIntegral(out, value);
        });

    const std::array<bool, 7> opaque_payloads{
        node->scalarCoefficient() != nullptr,
        node->timeScalarCoefficient() != nullptr,
        node->vectorCoefficient() != nullptr,
        node->matrixCoefficient() != nullptr,
        node->tensor3Coefficient() != nullptr,
        node->tensor4Coefficient() != nullptr,
        node->constitutiveModel() != nullptr,
    };
    for (const bool present : opaque_payloads) {
        appendMeshBoundaryToken(tokens, present ? 1u : 0u);
        contains_opaque_callable = contains_opaque_callable || present;
    }
    const auto* measure = node->exteriorBoundaryMeasure();
    appendMeshBoundaryToken(tokens, measure == nullptr ? 0u : 1u);
    if (measure != nullptr) {
        appendMeshBoundaryIntegral(tokens, measure->scope());
        appendMeshBoundaryIntegral(
            tokens, measure->physicalBoundaryMarker());
        appendMeshBoundaryIntegral(
            tokens, measure->generatedActiveBoundaryMarker());
    }
    const auto children = node->childrenShared();
    appendMeshBoundaryToken(
        tokens, static_cast<std::uint64_t>(children.size()));
    for (const auto& child : children) {
        appendMeshBoundaryExpression(
            tokens, child.get(), contains_opaque_callable);
    }
}

} // namespace

void appendMeshNormalDeclaration(
    MeshBoundaryConsensusTokens& tokens,
    const MeshNormalBoundaryConstraintDeclaration& declaration,
    bool& contains_opaque_callable)
{
    appendMeshBoundaryIntegral(
        tokens, declaration.mesh_displacement_field);
    appendMeshBoundaryIntegral(tokens, declaration.boundary_marker);
    appendMeshBoundaryIntegral(tokens, declaration.quantity);
    appendMeshBoundaryIntegral(tokens, declaration.target_kind);
    appendMeshBoundaryExpression(
        tokens,
        declaration.target_expression.node(),
        contains_opaque_callable);
    appendMeshBoundaryIntegral(tokens, declaration.enforcement_kind);
    appendMeshBoundaryIntegral(
        tokens, declaration.related_velocity_field);
    appendMeshBoundaryString(tokens, declaration.owner_component);
    appendMeshBoundaryToken(
        tokens, declaration.consumer_binding.has_value() ? 1u : 0u);
    if (!declaration.consumer_binding.has_value()) {
        return;
    }
    const auto& binding = *declaration.consumer_binding;
    appendMeshBoundaryString(tokens, binding.operator_tag);
    appendMeshBoundaryString(tokens, binding.mesh_descriptor_source);
    appendMeshBoundaryToken(
        tokens, binding.related_field.has_value() ? 1u : 0u);
    if (binding.related_field.has_value()) {
        appendMeshBoundaryIntegral(
            tokens, binding.related_field->enforcement_kind);
        appendMeshBoundaryString(
            tokens, binding.related_field->descriptor_source);
    }
}

void appendOperatorStageMeasurementMetadata(
    MeshBoundaryConsensusTokens& tokens,
    const OperatorStageMeasurementMetadata& metadata)
{
    appendMeshBoundaryString(tokens, metadata.scheme_name);
    appendMeshBoundaryIntegral(tokens, metadata.temporal_order);
    appendMeshBoundaryToken(
        tokens, metadata.prospective_accepted_step);
    appendMeshBoundaryToken(tokens, metadata.prospective_attempt);
    appendMeshBoundaryToken(
        tokens,
        generatedBoundaryTraceRealBits(metadata.step_start_time));
    appendMeshBoundaryToken(
        tokens,
        generatedBoundaryTraceRealBits(metadata.step_end_time));
    appendMeshBoundaryToken(
        tokens,
        generatedBoundaryTraceRealBits(metadata.state_time));
    appendMeshBoundaryToken(
        tokens,
        generatedBoundaryTraceRealBits(metadata.rate_time));
    appendMeshBoundaryToken(
        tokens, generatedBoundaryTraceRealBits(metadata.dt));
    // The integrator's parameters as it issued them: their count (the
    // presence word), then each value in the integrator's record order.
    appendMeshBoundaryToken(
        tokens,
        static_cast<std::uint64_t>(metadata.integrator_parameters.size()));
    for (const auto& parameter : metadata.integrator_parameters) {
        appendMeshBoundaryToken(
            tokens, generatedBoundaryTraceRealBits(parameter.second));
    }
    // expected_stage_geometry is a rank-local observation-vector stamp.  It
    // is validated against the live adapter but excluded from MPI consensus.
    appendMeshBoundaryToken(tokens, metadata.state_revision);
    appendMeshBoundaryToken(tokens, metadata.rate_revision);
    appendMeshBoundaryToken(
        tokens,
        static_cast<std::uint64_t>(
            metadata.derivative_fields.size()));
    for (const auto field : metadata.derivative_fields) {
        appendMeshBoundaryIntegral(tokens, field);
    }
}

[[nodiscard]] OperatorStageGeometryMetadata captureOperatorStageGeometry(
    const assembly::IMeshAccess& mesh)
{
    return OperatorStageGeometryMetadata{
        .geometry_revision = mesh.geometryRevision(),
        .topology_revision = mesh.topologyRevision(),
        .ownership_revision = mesh.ownershipRevision(),
        .numbering_revision = mesh.numberingRevision(),
        .field_layout_revision = mesh.fieldLayoutRevision(),
        .label_revision = mesh.labelRevision(),
        .active_configuration_epoch = mesh.activeConfigurationEpoch(),
        .coordinate_configuration_key =
            mesh.coordinateConfigurationKey(),
    };
}

bool operatorStageBaseGeometryMatches(
    const OperatorStageGeometryMetadata& stamp,
    const assembly::IMeshAccess& mesh)
{
    return mesh.revisionTrackingAvailable() &&
           stamp.geometry_revision == mesh.geometryRevision() &&
           stamp.topology_revision == mesh.topologyRevision() &&
           stamp.ownership_revision == mesh.ownershipRevision() &&
           stamp.numbering_revision == mesh.numberingRevision() &&
           stamp.active_configuration_epoch ==
               mesh.activeConfigurationEpoch() &&
           stamp.coordinate_configuration_key ==
               mesh.coordinateConfigurationKey();
}

std::uint64_t boundaryFaceIncidenceFingerprint(
    const assembly::IMeshAccess& mesh,
    std::span<const int> markers,
    std::uint64_t tag,
    const BoundaryIncidenceTexts& texts)
{
    std::vector<int> sorted;
    sorted.reserve(markers.size());
    for (const auto marker : markers) {
        if (marker < 0) {
            throw std::invalid_argument(std::string(texts.invalid_marker));
        }
        sorted.push_back(marker);
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    if (sorted.empty()) {
        throw std::invalid_argument(std::string(texts.empty_set));
    }

    WordDigest fingerprint(kWordsShortBasis);
    fingerprint.append(tag);
    fingerprint.append(static_cast<std::uint64_t>(sorted.size()));
    for (const auto marker : sorted) {
        std::vector<std::pair<GlobalIndex, GlobalIndex>> faces;
        mesh.forEachBoundaryFace(
            marker,
            [&](GlobalIndex face, GlobalIndex parent_cell) {
                if (face < 0 || parent_cell < 0 ||
                    mesh.getBoundaryFaceMarker(face) != marker) {
                    throw std::runtime_error(std::string(texts.invalid_incidence));
                }
                faces.emplace_back(face, parent_cell);
            });
        std::sort(faces.begin(), faces.end());
        fingerprint.append(
            static_cast<std::uint64_t>(static_cast<std::int64_t>(marker)));
        fingerprint.append(static_cast<std::uint64_t>(faces.size()));
        for (const auto& [face, parent_cell] : faces) {
            fingerprint.append(static_cast<std::uint64_t>(face));
            fingerprint.append(static_cast<std::uint64_t>(parent_cell));
        }
    }
    return fingerprint.nonzeroValue();
}

[[nodiscard]] bool coordinateMeshBoundaryLocalFailure(
    const CollectiveCommunicator& comm,
    bool local_failed,
    const char* phase)
{
    return collectiveAnyTrue(local_failed, comm, phase);
}

void requireMeshBoundaryTokenConsensus(
    const CollectiveCommunicator& comm,
    const MeshBoundaryConsensusTokens& local_tokens,
    MeshBoundaryConsensusTokens& minimum_tokens,
    MeshBoundaryConsensusTokens& maximum_tokens,
    const WordConsensusTexts& texts)
{
#if FE_HAS_MPI
    if (comm.size() <= 1) {
        return;
    }
    const std::uint64_t local_count =
        static_cast<std::uint64_t>(local_tokens.size());
    std::uint64_t minimum_count = local_count;
    std::uint64_t maximum_count = local_count;
    auto sequence = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective(
        "before",
        sequence,
        texts.count_minimum_phase,
        1,
        MPI_UINT64_T,
        MPI_MIN,
        comm.native());
    MPI_Allreduce(
        &local_count,
        &minimum_count,
        1,
        MPI_UINT64_T,
        MPI_MIN,
        comm.native());
    debug::traceMpiCollective(
        "after",
        sequence,
        texts.count_minimum_phase,
        1,
        MPI_UINT64_T,
        MPI_MIN,
        comm.native());
    sequence = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective(
        "before",
        sequence,
        texts.count_maximum_phase,
        1,
        MPI_UINT64_T,
        MPI_MAX,
        comm.native());
    MPI_Allreduce(
        &local_count,
        &maximum_count,
        1,
        MPI_UINT64_T,
        MPI_MAX,
        comm.native());
    debug::traceMpiCollective(
        "after",
        sequence,
        texts.count_maximum_phase,
        1,
        MPI_UINT64_T,
        MPI_MAX,
        comm.native());
    FE_THROW_IF(
        minimum_count != maximum_count,
        InvalidArgumentException,
        texts.count_differs);

    const int token_count = static_cast<int>(local_tokens.size());
    if (token_count == 0) {
        return;
    }
    sequence = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective(
        "before",
        sequence,
        texts.minimum_phase,
        token_count,
        MPI_UINT64_T,
        MPI_MIN,
        comm.native());
    MPI_Allreduce(
        local_tokens.data(),
        minimum_tokens.data(),
        token_count,
        MPI_UINT64_T,
        MPI_MIN,
        comm.native());
    debug::traceMpiCollective(
        "after",
        sequence,
        texts.minimum_phase,
        token_count,
        MPI_UINT64_T,
        MPI_MIN,
        comm.native());
    sequence = debug::nextMpiCollectiveTraceSeq();
    debug::traceMpiCollective(
        "before",
        sequence,
        texts.maximum_phase,
        token_count,
        MPI_UINT64_T,
        MPI_MAX,
        comm.native());
    MPI_Allreduce(
        local_tokens.data(),
        maximum_tokens.data(),
        token_count,
        MPI_UINT64_T,
        MPI_MAX,
        comm.native());
    debug::traceMpiCollective(
        "after",
        sequence,
        texts.maximum_phase,
        token_count,
        MPI_UINT64_T,
        MPI_MAX,
        comm.native());
    FE_THROW_IF(
        minimum_tokens != maximum_tokens,
        InvalidArgumentException,
        texts.words_differ);
#else
    static_cast<void>(comm);
    static_cast<void>(local_tokens);
    static_cast<void>(minimum_tokens);
    static_cast<void>(maximum_tokens);
    static_cast<void>(texts);
#endif
}

void requireMeshBoundaryTokenConsensus(
    const CollectiveCommunicator& comm,
    const MeshBoundaryConsensusTokens& local_tokens,
    MeshBoundaryConsensusTokens& minimum_tokens,
    MeshBoundaryConsensusTokens& maximum_tokens,
    const char* phase)
{
    requireMeshBoundaryTokenConsensus(
        comm,
        local_tokens,
        minimum_tokens,
        maximum_tokens,
        wordConsensusTexts(phase));
}

} // namespace record_support
} // namespace systems
} // namespace FE
} // namespace svmp
