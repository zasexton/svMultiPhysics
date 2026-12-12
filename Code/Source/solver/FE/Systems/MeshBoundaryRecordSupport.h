/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_MESH_BOUNDARY_RECORD_SUPPORT_H
#define SVMP_FE_SYSTEMS_MESH_BOUNDARY_RECORD_SUPPORT_H

/**
 * @file MeshBoundaryRecordSupport.h
 * @brief Collective consensus of accepted-step records: canonical token
 *        sequences, their all-rank agreement, operator-stage metadata and
 *        geometry stamps, and coordinated local failures.
 *
 * The FE system's mesh-boundary records use these helpers, and so do the
 * physics record stores attached to an FE system (FESystem::attachment).
 * Collective functions must be called on every rank of the system's active
 * communicator in the same order.
 */

#include "Core/Types.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace systems {
namespace record_support {

using MeshBoundaryConsensusTokens = std::vector<std::uint64_t>;

[[nodiscard]] inline std::uint64_t
generatedBoundaryTraceRealBits(Real value) noexcept
{
    static_assert(sizeof(Real) == sizeof(std::uint64_t));
    return std::bit_cast<std::uint64_t>(value);
}

inline void appendMeshBoundaryToken(
    MeshBoundaryConsensusTokens& tokens,
    std::uint64_t value)
{
    tokens.push_back(value);
}

inline void appendMeshBoundaryString(
    MeshBoundaryConsensusTokens& tokens,
    std::string_view value)
{
    appendMeshBoundaryToken(
        tokens, static_cast<std::uint64_t>(value.size()));
    for (const unsigned char byte : value) {
        appendMeshBoundaryToken(
            tokens, static_cast<std::uint64_t>(byte));
    }
}

template <typename T>
void appendMeshBoundaryIntegral(
    MeshBoundaryConsensusTokens& tokens,
    T value)
{
    if constexpr (std::is_enum_v<T>) {
        using Underlying = std::underlying_type_t<T>;
        appendMeshBoundaryToken(
            tokens,
            static_cast<std::uint64_t>(
                static_cast<std::make_unsigned_t<Underlying>>(value)));
    } else {
        using Unsigned = std::make_unsigned_t<T>;
        appendMeshBoundaryToken(
            tokens,
            static_cast<std::uint64_t>(static_cast<Unsigned>(value)));
    }
}

/**
 * @brief Append the canonical tokens of an operator-stage time level: its
 * record name, temporal order, step, attempt, times and dt, the count of its
 * integrator parameters followed by their values in the issued order, its
 * state and rate revisions and its derivative fields.
 *
 * The rank-local stage geometry stamp is excluded.
 */
void appendOperatorStageMeasurementMetadata(
    MeshBoundaryConsensusTokens& tokens,
    const OperatorStageMeasurementMetadata& metadata);

/**
 * @brief Append the canonical tokens of a mesh-normal constraint
 * declaration, its symbolic target expression and consumer binding
 * included.
 *
 * Sets @p contains_opaque_callable when the target expression holds a
 * coefficient or model callable, which has no cross-rank identity.
 */
void appendMeshNormalDeclaration(
    MeshBoundaryConsensusTokens& tokens,
    const MeshNormalBoundaryConstraintDeclaration& declaration,
    bool& contains_opaque_callable);

/**
 * @brief Whether @p append writes the same canonical tokens for @p lhs and
 * @p rhs and reports an opaque callable for both or for neither.
 *
 * @p append(tokens, value, contains_opaque_callable) is an encoder of the
 * shape of appendMeshNormalDeclaration: it appends the tokens of a value and
 * sets the flag when the value holds a callable without cross-rank identity.
 * Rank-local: nothing is communicated.
 */
template <class Value, class Append>
[[nodiscard]] bool sameCanonicalWords(
    const Value& lhs,
    const Value& rhs,
    Append&& append)
{
    MeshBoundaryConsensusTokens lhs_tokens;
    MeshBoundaryConsensusTokens rhs_tokens;
    bool lhs_contains_opaque_callable = false;
    bool rhs_contains_opaque_callable = false;
    append(lhs_tokens, lhs, lhs_contains_opaque_callable);
    append(rhs_tokens, rhs, rhs_contains_opaque_callable);
    return lhs_contains_opaque_callable == rhs_contains_opaque_callable &&
           lhs_tokens == rhs_tokens;
}

[[nodiscard]] OperatorStageGeometryMetadata captureOperatorStageGeometry(
    const assembly::IMeshAccess& mesh);

/**
 * @brief The base mesh and coordinate frame of a stage stamp still match the
 * live mesh: revision tracking is available and the geometry, topology,
 * ownership and numbering revisions, the active configuration epoch and the
 * coordinate configuration key are equal.
 *
 * The field-layout and label revisions are not compared: publishing
 * generated data between capture and use may advance them.
 */
[[nodiscard]] bool operatorStageBaseGeometryMatches(
    const OperatorStageGeometryMetadata& stamp,
    const assembly::IMeshAccess& mesh);

/// The texts of boundaryFaceIncidenceFingerprint's refusals (data of the caller).
struct BoundaryIncidenceTexts {
    std::string_view invalid_marker;     ///< std::invalid_argument: a negative marker
    std::string_view empty_set;          ///< std::invalid_argument: no marker
    std::string_view invalid_incidence;  ///< std::runtime_error: a face or parent cell is invalid
};

/**
 * @brief Rank-local fingerprint of the boundary faces of a marker set.
 *
 * Validates @p markers in the given order, then sorts and de-duplicates
 * them.  The digest (whole words from the short basis, never zero) mixes
 * @p tag, the marker count and, per marker in increasing order, the marker,
 * its face count and its (face, parent cell) pairs in increasing order.  A
 * marker with no face on this rank contributes its marker and a zero count.
 * Local face and parent identifiers are stable while the base numbering and
 * ownership revisions are (operatorStageBaseGeometryMatches).
 */
[[nodiscard]] std::uint64_t boundaryFaceIncidenceFingerprint(
    const assembly::IMeshAccess& mesh,
    std::span<const int> markers,
    std::uint64_t tag,
    const BoundaryIncidenceTexts& texts);

[[nodiscard]] bool coordinateMeshBoundaryLocalFailure(
    const CollectiveCommunicator& comm,
    bool local_failed,
    const char* phase);

/// The trace labels and texts of requireMeshBoundaryTokenConsensus (data of
/// the caller).
struct WordConsensusTexts {
    const char* count_minimum_phase;  ///< trace label of the count minimum
    const char* count_maximum_phase;  ///< trace label of the count maximum
    const char* minimum_phase;        ///< trace label of the word minimum
    const char* maximum_phase;        ///< trace label of the word maximum
    const char* count_differs;        ///< thrown when the word counts differ
    const char* words_differ;         ///< thrown when the words differ
};

/// The consensus texts with @p phase as every trace label, and the texts of
/// the overload that takes a phase.
[[nodiscard]] constexpr WordConsensusTexts wordConsensusTexts(
    const char* phase) noexcept
{
    return WordConsensusTexts{
        .count_minimum_phase = phase,
        .count_maximum_phase = phase,
        .minimum_phase = phase,
        .maximum_phase = phase,
        .count_differs =
            "FESystem: fitted-ALE normal measurement consensus shape differs "
            "across active communicator ranks",
        .words_differ =
            "FESystem: fitted-ALE normal declarations, stage metadata, or raw "
            "moments differ across active communicator ranks"};
}

/**
 * @brief Require @p local_tokens to be equal on every rank of @p comm.
 *
 * Agrees on the minimum and the maximum word count (labels
 * texts.count_minimum_phase and texts.count_maximum_phase), then on the
 * elementwise minimum and maximum of the words (texts.minimum_phase and
 * texts.maximum_phase) into @p minimum_tokens and @p maximum_tokens, which
 * hold copies of @p local_tokens.  Throws InvalidArgumentException with
 * texts.count_differs or texts.words_differ on every rank.  Nothing is
 * communicated on one rank, and no word reduction runs for zero words.
 */
void requireMeshBoundaryTokenConsensus(
    const CollectiveCommunicator& comm,
    const MeshBoundaryConsensusTokens& local_tokens,
    MeshBoundaryConsensusTokens& minimum_tokens,
    MeshBoundaryConsensusTokens& maximum_tokens,
    const WordConsensusTexts& texts);

/// requireMeshBoundaryTokenConsensus with wordConsensusTexts(@p phase).
void requireMeshBoundaryTokenConsensus(
    const CollectiveCommunicator& comm,
    const MeshBoundaryConsensusTokens& local_tokens,
    MeshBoundaryConsensusTokens& minimum_tokens,
    MeshBoundaryConsensusTokens& maximum_tokens,
    const char* phase);

/**
 * @brief The number of installed boundary-condition descriptors of
 * @p operator_tag that satisfy @p matches.
 *
 * @p descriptors and @p operator_tags are the system's parallel tables
 * (FESystem::boundaryConditionDescriptors() and
 * boundaryConditionDescriptorOperatorTags()); the largest size_t when their
 * lengths differ.
 */
template <typename Matches>
[[nodiscard]] std::size_t countOperatorBoundBoundaryDescriptors(
    std::span<const analysis::BoundaryConditionDescriptor> descriptors,
    std::span<const std::string> operator_tags,
    std::string_view operator_tag,
    Matches&& matches)
{
    if (descriptors.size() != operator_tags.size()) {
        return std::numeric_limits<std::size_t>::max();
    }
    std::size_t count = 0u;
    for (std::size_t index = 0u; index < descriptors.size(); ++index) {
        if (operator_tags[index] == operator_tag &&
            matches(descriptors[index])) {
            ++count;
        }
    }
    return count;
}

} // namespace record_support
} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_MESH_BOUNDARY_RECORD_SUPPORT_H
