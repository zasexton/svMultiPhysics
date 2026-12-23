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

void appendMeshBoundarySpaceSignature(
    CanonicalWords& tokens,
    const forms::SpaceSignature& signature)
{
    appendCanonicalZeroExtended(tokens, signature.space_type);
    appendCanonicalZeroExtended(tokens, signature.field_type);
    appendCanonicalZeroExtended(tokens, signature.continuity);
    appendCanonicalZeroExtended(tokens, signature.value_dimension);
    appendCanonicalZeroExtended(
        tokens, signature.topological_dimension);
    appendCanonicalZeroExtended(tokens, signature.polynomial_order);
    appendCanonicalZeroExtended(tokens, signature.element_type);
}

void appendMeshBoundaryExpression(
    CanonicalWords& tokens,
    const forms::FormExprNode* node,
    bool& contains_opaque_callable)
{
    appendCanonicalWord(tokens, node == nullptr ? 0u : 1u);
    if (node == nullptr) {
        return;
    }
    appendCanonicalZeroExtended(tokens, node->type());
    appendCanonicalOptional(
        tokens,
        node->constantValue(),
        [](auto& out, Real value) {
            appendCanonicalReal(
                out, value);
        });
    const auto append_int = [](auto& out, int value) {
        appendCanonicalZeroExtended(out, value);
    };
    appendCanonicalOptional(tokens, node->identityDim(), append_int);
    appendCanonicalOptional(tokens, node->boundaryMarker(), append_int);
    appendCanonicalOptional(tokens, node->interfaceMarker(), append_int);
    appendCanonicalOptional(
        tokens,
        node->cutVolumeSide(),
        [](auto& out, forms::CutVolumeSide value) {
            appendCanonicalZeroExtended(out, value);
        });
    appendCanonicalOptional(tokens, node->componentIndex0(), append_int);
    appendCanonicalOptional(tokens, node->componentIndex1(), append_int);
    appendCanonicalOptional(tokens, node->tensorRows(), append_int);
    appendCanonicalOptional(tokens, node->tensorCols(), append_int);
    appendCanonicalOptional(tokens, node->indexRank(), append_int);
    appendCanonicalOptional(
        tokens,
        node->indexIds(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendCanonicalZeroExtended(out, value);
            }
        });
    appendCanonicalOptional(
        tokens,
        node->indexExtents(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendCanonicalZeroExtended(out, value);
            }
        });
    appendCanonicalOptional(
        tokens,
        node->indexNames(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendCanonicalString(out, value);
            }
        });
    appendCanonicalOptional(
        tokens,
        node->indexVariances(),
        [](auto& out, const auto& values) {
            for (const auto value : values) {
                appendCanonicalZeroExtended(out, value);
            }
        });
    appendCanonicalOptional(
        tokens, node->constitutiveOutputIndex(), append_int);
    appendCanonicalOptional(
        tokens, node->spaceSignature(), appendMeshBoundarySpaceSignature);
    appendCanonicalOptional(
        tokens, node->timeDerivativeOrder(), append_int);
    appendCanonicalOptional(
        tokens,
        node->fieldId(),
        [](auto& out, FieldId value) {
            appendCanonicalZeroExtended(out, value);
        });
    appendCanonicalOptional(
        tokens,
        node->symbolName(),
        [](auto& out, std::string_view value) {
            appendCanonicalString(out, value);
        });
    appendCanonicalOptional(
        tokens,
        node->slotIndex(),
        [](auto& out, std::uint32_t value) {
            appendCanonicalZeroExtended(out, value);
        });
    appendCanonicalOptional(tokens, node->historyIndex(), append_int);
    appendCanonicalOptional(
        tokens,
        node->stateOffsetBytes(),
        [](auto& out, std::uint32_t value) {
            appendCanonicalZeroExtended(out, value);
        });
    appendCanonicalOptional(tokens, node->eigenIndex(), append_int);
    appendCanonicalOptional(
        tokens,
        node->fromConfiguration(),
        [](auto& out, forms::GeometryConfiguration value) {
            appendCanonicalZeroExtended(out, value);
        });
    appendCanonicalOptional(
        tokens,
        node->toConfiguration(),
        [](auto& out, forms::GeometryConfiguration value) {
            appendCanonicalZeroExtended(out, value);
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
        appendCanonicalWord(tokens, present ? 1u : 0u);
        contains_opaque_callable = contains_opaque_callable || present;
    }
    appendCanonicalOptional(
        tokens,
        node->exteriorBoundaryMeasure(),
        [](CanonicalWords& out, const auto& measure) {
            appendCanonicalZeroExtended(out, measure.scope());
            appendCanonicalZeroExtended(
                out, measure.physicalBoundaryMarker());
            appendCanonicalZeroExtended(
                out, measure.generatedActiveBoundaryMarker());
        });
    const auto children = node->childrenShared();
    appendCanonicalWord(
        tokens, static_cast<std::uint64_t>(children.size()));
    for (const auto& child : children) {
        appendMeshBoundaryExpression(
            tokens, child.get(), contains_opaque_callable);
    }
}

} // namespace

void appendMeshNormalDeclaration(
    CanonicalWords& tokens,
    const MeshNormalBoundaryConstraintDeclaration& declaration,
    bool& contains_opaque_callable)
{
    appendCanonicalZeroExtended(
        tokens, declaration.mesh_displacement_field);
    appendCanonicalZeroExtended(tokens, declaration.boundary_marker);
    appendCanonicalZeroExtended(tokens, declaration.quantity);
    appendCanonicalZeroExtended(tokens, declaration.target_kind);
    appendMeshBoundaryExpression(
        tokens,
        declaration.target_expression.node(),
        contains_opaque_callable);
    appendCanonicalZeroExtended(tokens, declaration.enforcement_kind);
    appendCanonicalZeroExtended(
        tokens, declaration.related_velocity_field);
    appendCanonicalString(tokens, declaration.owner_component);
    appendCanonicalOptional(
        tokens,
        declaration.consumer_binding,
        [](CanonicalWords& out, const auto& binding) {
            appendCanonicalString(out, binding.operator_tag);
            appendCanonicalString(out, binding.mesh_descriptor_source);
            appendCanonicalOptional(
                out,
                binding.related_field,
                [](CanonicalWords& field_words, const auto& field) {
                    appendCanonicalZeroExtended(
                        field_words, field.enforcement_kind);
                    appendCanonicalString(
                        field_words, field.descriptor_source);
                });
        });
}

void appendOperatorStageMeasurementMetadata(
    CanonicalWords& tokens,
    const OperatorStageMeasurementMetadata& metadata)
{
    appendCanonicalString(tokens, metadata.scheme_name);
    appendCanonicalZeroExtended(tokens, metadata.temporal_order);
    appendCanonicalWord(
        tokens, metadata.prospective_accepted_step);
    appendCanonicalWord(tokens, metadata.prospective_attempt);
    appendCanonicalReal(
        tokens,
        metadata.step_start_time);
    appendCanonicalReal(
        tokens,
        metadata.step_end_time);
    appendCanonicalReal(
        tokens,
        metadata.state_time);
    appendCanonicalReal(
        tokens,
        metadata.rate_time);
    appendCanonicalReal(
        tokens, metadata.dt);
    // The integrator's parameters as it issued them: their count (the
    // presence word), then each value in the integrator's record order.
    appendCanonicalSequence(
        tokens,
        metadata.integrator_parameters,
        [](CanonicalWords& out, const auto& parameter) {
            appendCanonicalReal(out, parameter.second);
        });
    // expected_stage_geometry is a rank-local observation-vector stamp.  It
    // is validated against the live adapter but excluded from MPI consensus.
    appendCanonicalWord(tokens, metadata.state_revision);
    appendCanonicalWord(tokens, metadata.rate_revision);
    appendCanonicalSequence(
        tokens,
        metadata.derivative_fields,
        appendCanonicalZeroExtended<FieldId>);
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

namespace {

/// The header of an incidence fingerprint: the tag, then the marker count.
WordDigest boundaryIncidenceDigestHeader(std::uint64_t tag, std::size_t marker_count)
{
    WordDigest fingerprint(kWordsShortBasis);
    fingerprint.append(tag);
    fingerprint.append(static_cast<std::uint64_t>(marker_count));
    return fingerprint;
}

} // namespace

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

    auto fingerprint = boundaryIncidenceDigestHeader(tag, sorted.size());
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

std::uint64_t emptyBoundaryIncidenceFingerprint(std::uint64_t tag)
{
    return boundaryIncidenceDigestHeader(tag, 0u).nonzeroValue();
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
    const CanonicalWords& local_tokens,
    CanonicalWords& minimum_tokens,
    CanonicalWords& maximum_tokens,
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
    const CanonicalWords& local_tokens,
    CanonicalWords& minimum_tokens,
    CanonicalWords& maximum_tokens,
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
