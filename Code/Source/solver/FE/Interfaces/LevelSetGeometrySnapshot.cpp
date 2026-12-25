#include "Interfaces/LevelSetGeometrySnapshot.h"

#include "Core/DeterministicParallel.h"

#include "Assembly/Assembler.h"
#include "Elements/ReferenceElement.h"
#include "Quadrature/QuadratureFactory.h"
#include "Quadrature/ReferenceMonomialIntegrals.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <set>
#include <span>
#include <sstream>
#include <string_view>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace svmp::FE::interfaces {

namespace snapshot_reuse_detail {

// Content-only contribution of the validation of one full-cell volume
// record: everything a rule validation adds to the ledger except the
// represented-phase disagreement statistics, which depend on the level set.
struct FullCellValidationContribution {
    std::size_t represented_phase_point_count{0};
    std::size_t certified_rule_count{0};
    std::size_t parent_cell_moment_certificate_count{0};
    std::size_t centroid_moment_certificate_count{0};
    std::size_t piecewise_affine_moment_certificate_count{0};
    std::size_t backend_reference_moment_certificate_count{0};
    std::size_t stored_generated_moment_certificate_count{0};
    std::size_t validated_rule_polynomial_moment_count{0};
    std::size_t validated_polynomial_moment_count{0};
    Real maximum_constant_moment_error{0.0};
    Real maximum_polynomial_moment_error{0.0};
    Real maximum_polynomial_moment_scaled_error{0.0};
};

// What the snapshot reuse cache keeps for one record of the previous build.
struct FullCellRecordReplay {
    // The record is a full-cell volume record whose validation touched only
    // content-only ledger fields and the represented-phase statistics.
    bool reusable{false};
    // identity_free_digest_state is the digest state after the
    // identity-free content of the record.
    bool has_identity_free_digest_state{false};
    std::size_t point_count{0};
    std::uint64_t identity_free_digest_state{0};
    FullCellValidationContribution contribution{};
    // Index in the snapshot domain's volumeRegions() of the region the record
    // was built from or matched (volume records only).
    std::size_t source_region{std::numeric_limits<std::size_t>::max()};
};

// The records of a snapshot built with a reuse cache are handed back here
// when the last owner releases the snapshot, so that the next build of the
// cache copies its reused records into their storage instead of allocating
// new storage (and freeing the released one).
struct ReleasedRecordStorage {
    std::mutex mutex{};
    std::vector<LevelSetGeometryRuleRecord> records{};
};

} // namespace snapshot_reuse_detail

namespace {

constexpr std::uint64_t kHashOffset = 1469598103934665603ull;
constexpr std::uint64_t kHashPrime = 1099511628211ull;

void mix(std::uint64_t& hash, std::uint64_t value) noexcept
{
    hash ^= value;
    hash *= kHashPrime;
}

void mix(std::uint64_t& hash, std::string_view value) noexcept
{
    for (const char character : value) {
        mix(hash, static_cast<unsigned char>(character));
    }
}

[[nodiscard]] std::uint64_t canonicalRealBits(Real value) noexcept
{
    // IEEE signed zero is numerically identical geometry.  Canonicalize it so
    // rank-local orientation arithmetic cannot give owner and ghost copies
    // different content keys solely through +0 versus -0.
    if (value == Real{0.0}) {
        value = Real{0.0};
    }
    std::uint64_t bits{0};
    static_assert(sizeof(value) <= sizeof(bits));
    std::memcpy(&bits, &value, sizeof(value));
    return bits;
}

void mix(std::uint64_t& hash, Real value) noexcept
{
    mix(hash, canonicalRealBits(value));
}

void mixCoefficientClassificationPolicy(
    std::uint64_t& hash,
    LevelSetCoefficientClassificationPolicy policy,
    Real band) noexcept
{
    // Preserve the historical identity of the implicit default.  Every
    // opt-in policy and every nondefault legacy band receives an explicit,
    // tagged content component.
    if (policy ==
            LevelSetCoefficientClassificationPolicy::LegacyAbsoluteBand &&
        band == Real{1.0e-12}) {
        return;
    }
    mix(hash, std::uint64_t{0x4c53434c41535331ull}); // "LSCLASS1"
    mix(hash, static_cast<std::uint64_t>(policy));
    mix(hash, band);
}

[[nodiscard]] std::uint64_t stringDigest(std::string_view value) noexcept
{
    std::uint64_t hash = kHashOffset;
    mix(hash, value);
    return hash == 0u ? 1u : hash;
}

[[nodiscard]] bool finitePoint(const std::array<Real, 3>& point) noexcept
{
    return std::isfinite(point[0]) && std::isfinite(point[1]) &&
           std::isfinite(point[2]);
}

[[nodiscard]] Real dot(const std::array<Real, 3>& a,
                       const std::array<Real, 3>& b) noexcept
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

[[nodiscard]] std::array<Real, 3> crossProduct(
    const std::array<Real, 3>& a,
    const std::array<Real, 3>& b) noexcept
{
    return {{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    }};
}

[[nodiscard]] Real norm(const std::array<Real, 3>& point) noexcept
{
    return std::sqrt(dot(point, point));
}

[[nodiscard]] std::array<Real, 3> mapReferenceGradient(
    const geometry::CutGeometryJacobian& inverse,
    const std::array<Real, 3>& gradient) noexcept
{
    std::array<Real, 3> result{{0.0, 0.0, 0.0}};
    for (std::size_t i = 0; i < 3u; ++i) {
        for (std::size_t j = 0; j < 3u; ++j) {
            result[i] += inverse[j][i] * gradient[j];
        }
    }
    return result;
}

[[nodiscard]] bool insideReferenceCell(ElementType type,
                                       const std::array<Real, 3>& point,
                                       Real tolerance) noexcept
{
    const auto in = [tolerance](Real value, Real lower, Real upper) {
        return value >= lower - tolerance && value <= upper + tolerance;
    };
    switch (type) {
    case ElementType::Line2:
    case ElementType::Line3:
        return in(point[0], Real{-1.0}, Real{1.0});
    case ElementType::Quad4:
    case ElementType::Quad8:
    case ElementType::Quad9:
        return in(point[0], Real{-1.0}, Real{1.0}) &&
               in(point[1], Real{-1.0}, Real{1.0});
    case ElementType::Hex8:
    case ElementType::Hex20:
    case ElementType::Hex27:
        return in(point[0], Real{-1.0}, Real{1.0}) &&
               in(point[1], Real{-1.0}, Real{1.0}) &&
               in(point[2], Real{-1.0}, Real{1.0});
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        return point[0] >= -tolerance && point[1] >= -tolerance &&
               point[0] + point[1] <= Real{1.0} + tolerance;
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        return point[0] >= -tolerance && point[1] >= -tolerance &&
               point[2] >= -tolerance &&
               point[0] + point[1] + point[2] <= Real{1.0} + tolerance;
    case ElementType::Wedge6:
    case ElementType::Wedge15:
    case ElementType::Wedge18:
        return point[0] >= -tolerance && point[1] >= -tolerance &&
               point[0] + point[1] <= Real{1.0} + tolerance &&
               in(point[2], Real{-1.0}, Real{1.0});
    case ElementType::Pyramid5:
    case ElementType::Pyramid13:
    case ElementType::Pyramid14: {
        if (!in(point[2], Real{0.0}, Real{1.0})) {
            return false;
        }
        const Real width = Real{1.0} - point[2];
        return std::abs(point[0]) <= width + tolerance &&
               std::abs(point[1]) <= width + tolerance;
    }
    default:
        return false;
    }
}

[[nodiscard]] LevelSetGeometryRuleRole roleFor(
    const geometry::CutQuadratureRule& rule,
    LevelSetGeometryRuleRole nonvolume_role)
{
    if (rule.kind != geometry::CutQuadratureKind::Volume) {
        return nonvolume_role;
    }
    if (rule.side == geometry::CutIntegrationSide::Negative) {
        return LevelSetGeometryRuleRole::NegativeVolume;
    }
    if (rule.side == geometry::CutIntegrationSide::Positive) {
        return LevelSetGeometryRuleRole::PositiveVolume;
    }
    throw std::invalid_argument(
        "level-set snapshot volume rule cannot have Interface side");
}

[[nodiscard]] bool negativeRole(LevelSetGeometryRuleRole role) noexcept
{
    return role == LevelSetGeometryRuleRole::NegativeVolume ||
           role == LevelSetGeometryRuleRole::NegativeExteriorBoundary;
}

[[nodiscard]] bool positiveRole(LevelSetGeometryRuleRole role) noexcept
{
    return role == LevelSetGeometryRuleRole::PositiveVolume ||
           role == LevelSetGeometryRuleRole::PositiveExteriorBoundary;
}

[[nodiscard]] bool volumeRole(LevelSetGeometryRuleRole role) noexcept
{
    return role == LevelSetGeometryRuleRole::NegativeVolume ||
           role == LevelSetGeometryRuleRole::PositiveVolume;
}

LevelSetGeometryRuleRecord materializeClassificationOnlyRecord(
    const LevelSetGeometryRuleRecord& record,
    const assembly::IMeshAccess& mesh);

// The record a point-integrating consumer integrates: classification-only
// records are rematerialized exactly from the mesh, and without a mesh the
// consumer fails closed instead of silently skipping their volume.
[[nodiscard]] const LevelSetGeometryRuleRecord& integrationRecord(
    const LevelSetGeometryRuleRecord& record,
    const assembly::IMeshAccess* mesh,
    std::optional<LevelSetGeometryRuleRecord>& rematerialized,
    const char* consumer)
{
    if (!record.classification_only) {
        return record;
    }
    if (mesh == nullptr) {
        throw std::invalid_argument(
            std::string(consumer) +
            " requires volume points that this snapshot stores classification-only");
    }
    rematerialized.emplace(materializeClassificationOnlyRecord(record, *mesh));
    return *rematerialized;
}

using OwnershipRuleIdentity = std::array<std::uint64_t, 5>;

struct OwnedRuleDigest {
    OwnershipRuleIdentity identity{};
    std::uint64_t content_digest{0};
};

[[nodiscard]] OwnershipRuleIdentity ownershipRuleIdentity(
    const LevelSetGeometryRuleRecord& record) noexcept
{
    const auto& provenance = record.reference_rule.provenance;
    return {{
        static_cast<std::uint64_t>(record.role),
        static_cast<std::uint64_t>(provenance.marker),
        provenance.cut_topology_revision,
        static_cast<std::uint64_t>(provenance.parent_entity_global_id),
        static_cast<std::uint64_t>(
            provenance.parent_boundary_entity_global_id)}};
}

// The content digest is the identity-free content (everything below except
// the source identities, which embed the source value revision) followed by
// those identities.  The state after the identity-free part therefore
// depends only on content and can be kept across builds by the snapshot
// reuse cache.
void mixRuleContentWithoutIdentities(
    std::uint64_t& hash,
    const LevelSetGeometryRuleRecord& record) noexcept
{
    mix(hash, static_cast<std::uint64_t>(record.construction_observation));
    mix(hash, static_cast<std::uint64_t>(record.role));
    mix(hash, static_cast<std::uint64_t>(record.retention));
    mix(hash, static_cast<std::uint64_t>(
                  record.physical_boundary_marker + 1));
    mix(hash, record.topology_id);
    mix(hash, record.source_topology_key);
    mix(hash, static_cast<std::uint64_t>(
                  record.reference_rule.provenance.marker));
    mix(hash, static_cast<std::uint64_t>(
                  record.reference_rule.provenance.parent_entity_global_id));
    mix(hash, static_cast<std::uint64_t>(
                  record.reference_rule.provenance
                      .parent_boundary_entity_global_id));
    mix(hash, static_cast<std::uint64_t>(
                  record.reference_rule.provenance.owner_rank + 1));
    mix(hash, record.reference_rule.provenance.cut_topology_id);
    mixCoefficientClassificationPolicy(
        hash,
        record.reference_rule.provenance
            .coefficient_classification_policy,
        record.reference_rule.provenance
            .coefficient_classification_band);
    mix(hash,
        record.reference_rule.provenance
            .selected_implicit_quadrature_backend);
    mix(hash, record.reference_rule.provenance.implicit_fallback_status);
    mix(hash, static_cast<std::uint64_t>(record.reference_rule.kind));
    mix(hash, static_cast<std::uint64_t>(record.reference_rule.side));
    mix(hash, static_cast<std::uint64_t>(
                  record.reference_rule.geometric_dimension + 1));
    mix(hash, record.reference_rule.measure);
    mix(hash, record.reference_rule.parent_measure);
    mix(hash, record.reference_rule.volume_fraction);
    if (const auto& source = record.reference_rule.linear_corner_surface) {
        mix(hash, source->isovalue);
        mix(hash, static_cast<std::uint64_t>(source->count));
        for (const auto& edge : source->edges) {
            mix(hash, static_cast<std::uint64_t>(edge[0]));
            mix(hash, static_cast<std::uint64_t>(edge[1]));
        }
    }
    mix(hash, static_cast<std::uint64_t>(
                  record.reference_rule.exact_polynomial_order + 1));
    for (const auto& point : record.reference_rule.points) {
        for (const auto value : point.parent_coordinate) {
            mix(hash, value);
        }
        for (const auto value : point.normal) {
            mix(hash, value);
        }
        for (const auto value : point.boundary_normal) {
            mix(hash, value);
        }
        for (const auto value : point.tangent) {
            mix(hash, value);
        }
        mix(hash, point.weight);
        mix(hash, point.reference_measure_factor);
        mix(hash, point.level_set_residual);
        mix(hash, point.gradient_norm);
    }
    mix(hash, record.physical_rule.physical_measure);
    for (const auto& point : record.physical_rule.points) {
        for (const auto value : point.reference_point) {
            mix(hash, value);
        }
        for (const auto value : point.physical_point) {
            mix(hash, value);
        }
        for (const auto value : point.normal) {
            mix(hash, value);
        }
        for (const auto value : point.boundary_normal) {
            mix(hash, value);
        }
        for (const auto value : point.tangent) {
            mix(hash, value);
        }
        mix(hash, point.absolute_jacobian_determinant);
        mix(hash, point.reference_weight);
        mix(hash, point.physical_weight);
    }
    mix(hash, static_cast<std::uint64_t>(
                  record.moment_certificate.polynomial_order + 1));
    mix(hash, static_cast<std::uint64_t>(
                  record.moment_certificate.ambient_dimension));
    mix(hash, static_cast<std::uint64_t>(
                  record.moment_certificate.source));
    mix(hash, static_cast<std::uint64_t>(
                  record.moment_certificate.phase_sign_certified));
    for (const auto& moment : record.moment_certificate.moments) {
        for (const auto exponent : moment.exponents) {
            mix(hash, static_cast<std::uint64_t>(exponent));
        }
        mix(hash, moment.value);
    }
}

void mixRuleIdentities(std::uint64_t& hash,
                       const LevelSetGeometryRuleRecord& record) noexcept
{
    mix(hash, static_cast<std::uint64_t>(record.component_id));
    mix(hash, record.reference_rule.provenance.cut_topology_revision);
    for (const auto id : record.source_fragment_stable_ids) {
        mix(hash, id);
    }
}

// Digest state after the identity-free content of a materialized record.
[[nodiscard]] std::uint64_t ruleContentWithoutIdentitiesState(
    const LevelSetGeometryRuleRecord& record) noexcept
{
    std::uint64_t hash = kHashOffset;
    mixRuleContentWithoutIdentities(hash, record);
    return hash;
}

[[nodiscard]] std::uint64_t finishRuleContentDigest(
    std::uint64_t identity_free_state,
    const LevelSetGeometryRuleRecord& record) noexcept
{
    std::uint64_t hash = identity_free_state;
    mixRuleIdentities(hash, record);
    return hash == 0u ? 1u : hash;
}

[[nodiscard]] std::uint64_t ruleContentDigest(
    const LevelSetGeometryRuleRecord& record) noexcept
{
    if (record.classification_only) {
        return record.classification_only_content_digest;
    }
    return finishRuleContentDigest(
        ruleContentWithoutIdentitiesState(record), record);
}

// record_digests, when given, holds ruleContentDigest() of every record.
[[nodiscard]] std::vector<OwnedRuleDigest> validateUniqueRuleOwnership(
    const std::vector<LevelSetGeometryRuleRecord>& records,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometryOwnershipCollective& collective,
    LevelSetGeometryValidationLedger& ledger,
    std::span<const std::uint64_t> record_digests = {})
{
    if (!record_digests.empty() && record_digests.size() != records.size()) {
        throw std::logic_error(
            "level-set snapshot ownership validation received a malformed digest table");
    }
    const auto digest_of = [&records, record_digests](std::size_t index) {
        return record_digests.empty() ? ruleContentDigest(records[index])
                                      : record_digests[index];
    };
    constexpr std::size_t identity_width =
        std::tuple_size_v<OwnershipRuleIdentity>;
    constexpr std::size_t width = identity_width + 1u;
    if (collective.rank != mesh.parallelRank() ||
        collective.size != mesh.parallelSize() || collective.rank < 0 ||
        collective.size < 1 || collective.rank >= collective.size ||
        (collective.size > 1 &&
         !collective.all_gather_owned_rule_identity_values)) {
        throw std::invalid_argument(
            "level-set snapshot ownership collective does not match the mesh communicator");
    }

    std::vector<std::uint64_t> local_owned_values;
    local_owned_values.reserve(ledger.owned_rule_count * width);
    for (std::size_t index = 0; index < records.size(); ++index) {
        const auto& record = records[index];
        if (!record.locally_owned) {
            continue;
        }
        const auto identity = ownershipRuleIdentity(record);
        local_owned_values.insert(local_owned_values.end(),
                                  identity.begin(),
                                  identity.end());
        local_owned_values.push_back(digest_of(index));
    }

    std::vector<std::uint64_t> global_owned_values = local_owned_values;
    if (collective.size > 1) {
        global_owned_values =
            collective.all_gather_owned_rule_identity_values(
                local_owned_values);
    }
    if (global_owned_values.size() % width != 0u) {
        throw std::invalid_argument(
            "level-set snapshot ownership collective returned a malformed identity stream");
    }

    // The global owned rules sorted by identity (the order of the former
    // std::map), identities unique.
    std::vector<OwnedRuleDigest> globally_owned;
    globally_owned.reserve(global_owned_values.size() / width);
    for (std::size_t offset = 0; offset < global_owned_values.size();
         offset += width) {
        // Each record is the identity followed by its content digest; copy
        // only the identity words into the identity array.
        OwnedRuleDigest owned{};
        std::copy_n(global_owned_values.begin() +
                        static_cast<std::ptrdiff_t>(offset),
                    static_cast<std::ptrdiff_t>(identity_width),
                    owned.identity.begin());
        owned.content_digest = global_owned_values[offset + identity_width];
        globally_owned.push_back(owned);
    }
    const auto by_identity = [](const OwnedRuleDigest& a,
                                const OwnedRuleDigest& b) {
        return a.identity < b.identity;
    };
    std::sort(globally_owned.begin(), globally_owned.end(), by_identity);
    for (std::size_t index = 1; index < globally_owned.size(); ++index) {
        if (globally_owned[index].identity ==
            globally_owned[index - 1u].identity) {
            ++ledger.duplicate_rule_identity_count;
            throw std::invalid_argument(
                "level-set snapshot found a rule owned by more than one rank");
        }
    }
    const auto find_owned = [&globally_owned](
                                const OwnershipRuleIdentity& identity)
        -> const OwnedRuleDigest* {
        const auto found = std::lower_bound(
            globally_owned.begin(), globally_owned.end(), identity,
            [](const OwnedRuleDigest& owned,
               const OwnershipRuleIdentity& key) {
                return owned.identity < key;
            });
        return found != globally_owned.end() && found->identity == identity
                   ? &*found
                   : nullptr;
    };
    for (std::size_t index = 0; index < records.size(); ++index) {
        const auto& record = records[index];
        const auto* found = find_owned(ownershipRuleIdentity(record));
        if (found == nullptr) {
            ++ledger.invalid_global_identity_count;
            throw std::invalid_argument(
                "level-set snapshot found a local rule without one global owner");
        }
        if (found->content_digest != digest_of(index)) {
            ++ledger.invalid_global_identity_count;
            throw std::invalid_argument(
                "level-set snapshot found local rule content that differs "
                "from its global owner: rank=" +
                std::to_string(collective.rank) + " role=" +
                std::to_string(static_cast<int>(record.role)) +
                " marker=" +
                std::to_string(record.reference_rule.provenance.marker) +
                " parent_global_id=" +
                std::to_string(
                    record.reference_rule.provenance
                        .parent_entity_global_id) +
                " boundary_parent_global_id=" +
                std::to_string(
                    record.reference_rule.provenance
                        .parent_boundary_entity_global_id) +
                " owner_digest=" + std::to_string(found->content_digest) +
                " local_digest=" +
                std::to_string(digest_of(index)));
        }
    }
    ledger.global_owned_rule_count = globally_owned.size();
    return globally_owned;
}

[[nodiscard]] LevelSetGeometryRevision makeRevision(
    const LevelSetInterfaceDomain& domain,
    const assembly::IMeshAccess& mesh,
    std::string domain_id)
{
    const auto& request = domain.request();
    LevelSetGeometryRevision revision;
    revision.source_id = request.source.identifier();
    revision.domain_id =
        domain_id.empty()
            ? (request.generated_domain_id.empty()
                   ? revision.source_id
                   : request.generated_domain_id)
            : std::move(domain_id);
    revision.interface_marker = request.interface_marker;
    revision.isovalue = request.isovalue;
    revision.source_layout_revision = request.source.layout_revision;
    revision.source_value_revision = request.source.value_revision;
    revision.mesh_geometry_revision = request.mesh_geometry_revision;
    revision.mesh_topology_revision = request.mesh_topology_revision;
    revision.ownership_revision = request.ownership_revision;
    revision.numbering_revision = mesh.numberingRevision();
    revision.quadrature_policy_key = request.quadrature_policy_key;
    revision.coefficient_classification_policy =
        request.coefficient_classification_policy;
    revision.coefficient_classification_band =
        request.resolvedCoefficientClassificationBand();
    return revision;
}

void canonicalizeDistributedRevision(
    LevelSetGeometryRevision& revision,
    const LevelSetGeometrySnapshotPolicy& policy,
    const LevelSetGeometryOwnershipCollective& collective)
{
    if (collective.size == 1) {
        return;
    }
    if (!collective.all_gather_revision_values) {
        throw std::invalid_argument(
            "distributed level-set snapshot requires a revision collective");
    }

    constexpr std::size_t common_value_count = 13u;
    constexpr std::size_t value_count = 17u;
    const std::array<std::uint64_t, value_count> local_values{{
        stringDigest(revision.source_id),
        stringDigest(revision.domain_id),
        static_cast<std::uint64_t>(revision.interface_marker),
        canonicalRealBits(revision.isovalue),
        revision.source_layout_revision,
        revision.source_value_revision,
        revision.quadrature_policy_key,
        static_cast<std::uint64_t>(
            revision.coefficient_classification_policy),
        canonicalRealBits(revision.coefficient_classification_band),
        canonicalRealBits(policy.tolerance),
        canonicalRealBits(policy.minimum_retained_volume_fraction),
        static_cast<std::uint64_t>(
            policy.minimum_achieved_quadrature_order),
        static_cast<std::uint64_t>(
            policy.require_complete_exterior_boundary_partition),
        revision.mesh_geometry_revision,
        revision.mesh_topology_revision,
        revision.ownership_revision,
        revision.numbering_revision,
    }};
    const auto gathered =
        collective.all_gather_revision_values(local_values);
    const auto expected_count =
        static_cast<std::size_t>(collective.size) * value_count;
    if (gathered.size() != expected_count) {
        throw std::invalid_argument(
            "level-set snapshot revision collective returned a malformed value stream");
    }
    for (int rank = 1; rank < collective.size; ++rank) {
        const auto offset = static_cast<std::size_t>(rank) * value_count;
        if (!std::equal(gathered.begin(),
                        gathered.begin() +
                            static_cast<std::ptrdiff_t>(common_value_count),
                        gathered.begin() +
                            static_cast<std::ptrdiff_t>(offset))) {
            throw std::invalid_argument(
                "level-set snapshot source or policy differs across ranks");
        }
    }

    const auto distributed_key = [&](std::size_t field,
                                     std::uint64_t tag) {
        std::uint64_t hash = kHashOffset;
        mix(hash, tag);
        mix(hash, static_cast<std::uint64_t>(collective.size));
        for (int rank = 0; rank < collective.size; ++rank) {
            mix(hash, static_cast<std::uint64_t>(rank));
            mix(hash,
                gathered[static_cast<std::size_t>(rank) * value_count +
                         field]);
        }
        return hash == 0u ? std::uint64_t{1u} : hash;
    };
    revision.mesh_geometry_revision = distributed_key(13u, 1u);
    revision.mesh_topology_revision = distributed_key(14u, 2u);
    revision.ownership_revision = distributed_key(15u, 3u);
    revision.numbering_revision = distributed_key(16u, 4u);
}

void requireContactRevision(
    const GeneratedInterfaceBoundaryIntersectionDomain& contact,
    const LevelSetGeometryRevision& revision)
{
    const auto& request = contact.request();
    if (request.source.identifier() != revision.source_id ||
        request.source.layout_revision != revision.source_layout_revision ||
        request.source_value_revision != revision.source_value_revision ||
        request.interface_marker != revision.interface_marker ||
        request.isovalue != revision.isovalue ||
        request.mesh_geometry_revision != revision.mesh_geometry_revision ||
        request.mesh_topology_revision != revision.mesh_topology_revision ||
        request.ownership_revision != revision.ownership_revision ||
        request.quadrature_policy_key != revision.quadrature_policy_key ||
        request.coefficient_classification_policy !=
            revision.coefficient_classification_policy ||
        request.resolvedCoefficientClassificationBand() !=
            revision.coefficient_classification_band) {
        throw std::invalid_argument(
            "contact domain does not match the level-set snapshot revision");
    }
}

void requireActiveBoundaryRevision(
    const GeneratedActiveBoundaryDomain& active,
    const LevelSetGeometryRevision& revision)
{
    const auto& request = active.request();
    if (request.source.identifier() != revision.source_id ||
        request.source.layout_revision != revision.source_layout_revision ||
        request.source_value_revision != revision.source_value_revision ||
        request.interface_marker != revision.interface_marker ||
        request.isovalue != revision.isovalue ||
        request.mesh_geometry_revision != revision.mesh_geometry_revision ||
        request.mesh_topology_revision != revision.mesh_topology_revision ||
        request.ownership_revision != revision.ownership_revision ||
        request.quadrature_policy_key != revision.quadrature_policy_key ||
        request.coefficient_classification_policy !=
            revision.coefficient_classification_policy ||
        request.resolvedCoefficientClassificationBand() !=
            revision.coefficient_classification_band) {
        throw std::invalid_argument(
            "active-boundary domain does not match the level-set snapshot revision");
    }
}

void validateCompleteContactTrace(
    const GeneratedInterfaceBoundaryIntersectionDomain& contact,
    const LevelSetInterfaceDomain& interface_domain,
    const assembly::IMeshAccess& mesh,
    LevelSetGeometryValidationLedger& ledger)
{
    using TraceIdentity =
        std::tuple<std::uint64_t, GlobalIndex, std::uint8_t>;
    const auto identity = [](const auto& fragment) {
        const auto face =
            fragment.parent_face_global_id != INVALID_GLOBAL_INDEX
                ? fragment.parent_face_global_id
                : static_cast<GlobalIndex>(fragment.parent_face);
        return TraceIdentity{
            fragment.source_interface_stable_id,
            face,
            static_cast<std::uint8_t>(fragment.kind)};
    };

    const auto expected = contact.replayTrace(interface_domain, mesh);
    std::map<TraceIdentity, std::ptrdiff_t> trace_balance;
    for (const auto& fragment : expected.fragments()) {
        if (fragment.active()) {
            ++trace_balance[identity(fragment)];
        }
    }
    for (const auto& fragment : contact.fragments()) {
        if (fragment.active()) {
            --trace_balance[identity(fragment)];
        }
    }
    for (const auto& [key, balance] : trace_balance) {
        (void)key;
        if (balance > 0) {
            ledger.missing_contact_fragment_count +=
                static_cast<std::size_t>(balance);
        } else if (balance < 0) {
            ledger.orphan_contact_fragment_count +=
                static_cast<std::size_t>(-balance);
        }
    }
    if (ledger.missing_contact_fragment_count != 0u ||
        ledger.orphan_contact_fragment_count != 0u) {
        throw std::invalid_argument(
            "level-set snapshot contact rules do not match the complete authoritative surface trace");
    }
}

[[nodiscard]] std::vector<std::uint64_t> sourceIdsForActiveRule(
    const GeneratedActiveBoundaryDomain& domain,
    std::uint64_t stable_id)
{
    for (const auto& fragment : domain.fragments()) {
        if (fragment.stable_id == stable_id) {
            auto ids = fragment.source_interface_stable_ids;
            if (fragment.source_volume_region_stable_id) ids.push_back(fragment.source_volume_region_stable_id);
            ids.insert(ids.end(),
                       fragment.source_contact_stable_ids.begin(),
                       fragment.source_contact_stable_ids.end());
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            return ids;
        }
    }
    return {};
}

[[nodiscard]] std::int64_t stableComponentId(
    std::span<const std::uint64_t> source_ids,
    std::uint64_t fallback_id) noexcept
{
    std::uint64_t stable_id = fallback_id;
    if (!source_ids.empty()) {
        stable_id = *std::min_element(source_ids.begin(), source_ids.end());
    }
    stable_id &= static_cast<std::uint64_t>(
        std::numeric_limits<std::int64_t>::max());
    return static_cast<std::int64_t>(stable_id == 0u ? 1u : stable_id);
}

[[nodiscard]] std::int64_t componentIdForActiveRule(
    const GeneratedActiveBoundaryDomain& domain,
    std::uint64_t stable_id) noexcept
{
    for (const auto& fragment : domain.fragments()) {
        if (fragment.stable_id == stable_id) {
            if (fragment.source_volume_region_stable_id)
                return stableComponentId({}, fragment.source_volume_region_stable_id);
            return stableComponentId(fragment.source_interface_stable_ids, stable_id);
        }
    }
    return stableComponentId({}, stable_id);
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeParentCellMomentCertificate(const assembly::IMeshAccess& mesh,
                                const geometry::CutQuadratureRule& rule);

[[nodiscard]] LevelSetGeometryMomentCertificate
makeVolumeRegionMomentCertificate(
    const CutInterfaceVolumeRegion& region,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension,
    Real tolerance);

[[nodiscard]] LevelSetGeometryMomentCertificate
makeInterfaceFragmentMomentCertificate(
    const CutInterfaceFragment& fragment,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension);

[[nodiscard]] LevelSetGeometryMomentCertificate
makeContactFragmentMomentCertificate(
    const GeneratedInterfaceBoundaryIntersectionFragment& fragment,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension);

[[nodiscard]] LevelSetGeometryMomentCertificate
makeActiveBoundaryFragmentMomentCertificate(
    const GeneratedActiveBoundaryFragment& fragment,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension);

void validateRuleMomentCertificate(
    const LevelSetGeometryRuleRecord& record,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy,
    LevelSetGeometryValidationLedger& ledger);

void completeAndValidateRuleIdentity(
    geometry::CutQuadratureRule& rule,
    const assembly::IMeshAccess& mesh,
    LevelSetGeometryValidationLedger& ledger)
{
    const auto local_cell =
        static_cast<GlobalIndex>(rule.provenance.parent_entity);
    if (local_cell < 0 || local_cell >= mesh.numCells()) {
        ++ledger.invalid_global_identity_count;
        throw std::invalid_argument(
            "retained level-set rule has an invalid local parent cell");
    }
    if (mesh.parallelSize() > 1 && !mesh.globalEntityIdsAvailable()) {
        ++ledger.invalid_global_identity_count;
        throw std::invalid_argument(
            "distributed level-set snapshot requires globally unique mesh entity ids");
    }
    const auto expected_cell_id = mesh.globalEntityIdsAvailable()
                                      ? mesh.getCellGlobalId(local_cell)
                                      : local_cell;
    if (rule.provenance.parent_entity_global_id == INVALID_GLOBAL_INDEX) {
        rule.provenance.parent_entity_global_id = expected_cell_id;
    }
    const bool has_boundary_parent =
        rule.provenance.parent_boundary_entity >= 0;
    GlobalIndex expected_boundary_id = INVALID_GLOBAL_INDEX;
    int expected_owner = mesh.getCellOwnerRank(local_cell);
    if (has_boundary_parent) {
        const auto local_face = static_cast<GlobalIndex>(
            rule.provenance.parent_boundary_entity);
        expected_boundary_id = mesh.globalEntityIdsAvailable()
                                   ? mesh.getBoundaryFaceGlobalId(local_face)
                                   : local_face;
        expected_owner =
            mesh.getBoundaryFaceOwnerRank(local_face, local_cell);
        if (rule.provenance.parent_boundary_entity_global_id ==
            INVALID_GLOBAL_INDEX) {
            rule.provenance.parent_boundary_entity_global_id =
                expected_boundary_id;
        }
    }
    if (rule.provenance.owner_rank < 0 && mesh.parallelSize() == 1) {
        rule.provenance.owner_rank = expected_owner;
    }
    const bool invalid_owner = expected_owner < 0 ||
                               expected_owner >= mesh.parallelSize() ||
                               rule.provenance.owner_rank != expected_owner;
    const bool invalid_boundary =
        has_boundary_parent
            ? rule.provenance.parent_boundary_entity_global_id !=
                  expected_boundary_id
            : rule.provenance.parent_boundary_entity_global_id != INVALID_GLOBAL_INDEX &&
              !rule.hasNonincidentContactEdge();
    if (rule.provenance.parent_entity_global_id != expected_cell_id ||
        invalid_boundary || invalid_owner ||
        (mesh.isOwnedCell(local_cell) !=
         (expected_owner == mesh.parallelRank()))) {
        ++ledger.invalid_global_identity_count;
        throw std::invalid_argument(
            "retained level-set rule has stale global identity or ownership metadata");
    }
}

// Replace the points of an authoritative full-cell volume rule by the parent
// reference-cell rule of order max(p, d * geometry order).  The measure check
// is skipped (null tolerance) when a validated record is rematerialized.
void materializeAuthoritativeFullCellPoints(
    geometry::CutQuadratureRule& rule,
    const assembly::IMeshAccess& mesh,
    std::optional<Real> policy_tolerance)
{
    if (rule.frame != geometry::CutGeometryFrame::Reference) {
        throw std::invalid_argument(
            "authoritative full-cell level-set rules require a reference-frame representation");
    }
    const auto parent =
        static_cast<GlobalIndex>(rule.provenance.parent_entity);
    if (parent < 0 || parent >= mesh.numCells()) {
        throw std::invalid_argument(
            "authoritative full-cell level-set rule has an invalid parent cell");
    }
    const int geometry_order =
        std::max(1, mesh.getCellGeometryOrder(parent));
    const int materialization_order = std::max(
        rule.exact_polynomial_order,
        mesh.dimension() * geometry_order);
    const auto full_rule = quadrature::QuadratureFactory::create_pinned(
        mesh.getCellType(parent), materialization_order);
    rule.points.clear();
    rule.points.reserve(full_rule->num_points());
    Real reference_measure{0.0};
    for (std::size_t q = 0; q < full_rule->num_points(); ++q) {
        const auto point = full_rule->point(q);
        const Real weight = full_rule->weight(q);
        geometry::CutQuadraturePoint cut_point;
        cut_point.point = {{point[0], point[1], point[2]}};
        cut_point.parent_coordinate = cut_point.point;
        cut_point.weight = weight;
        cut_point.reference_measure_factor = weight;
        rule.points.push_back(cut_point);
        reference_measure += weight;
    }
    if (!policy_tolerance.has_value()) {
        return;
    }
    const Real tolerance =
        Real{512.0} * std::numeric_limits<Real>::epsilon() *
            std::max(Real{1.0}, std::abs(rule.parent_measure)) +
        *policy_tolerance;
    if (std::abs(reference_measure - rule.parent_measure) > tolerance ||
        std::abs(rule.measure - rule.parent_measure) > tolerance ||
        std::abs(rule.volume_fraction - Real{1.0}) > tolerance) {
        throw std::invalid_argument(
            "authoritative full-cell level-set rule does not match its parent reference measure");
    }
}

// The record of `rule` (see addRule()).
[[nodiscard]] LevelSetGeometryRuleRecord makeRuleRecord(
    LevelSetGeometryValidationLedger& ledger,
    geometry::CutQuadratureRule rule,
    LevelSetGeometryRuleRole role,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy,
    LevelSetGeometryMomentCertificate moment_certificate,
    std::uint64_t source_topology_key,
    LinearCornerStrictBranch construction_observation,
    int physical_boundary_marker = -1,
    std::vector<std::uint64_t> source_ids = {},
    std::int64_t component_id = -1,
    std::optional<LevelSetGeometryRetention> retention_override =
        std::nullopt)
{
    if (rule.kind == geometry::CutQuadratureKind::Volume &&
        rule.full_cell_equivalent) {
        materializeAuthoritativeFullCellPoints(rule, mesh, policy.tolerance);
    }
    completeAndValidateRuleIdentity(rule, mesh, ledger);
    LevelSetGeometryRuleRecord record;
    record.construction_observation = construction_observation;
    record.role = roleFor(rule, role);
    const bool boundary_rule =
        record.role == LevelSetGeometryRuleRole::Contact ||
        record.role == LevelSetGeometryRuleRole::NegativeExteriorBoundary ||
        record.role == LevelSetGeometryRuleRole::PositiveExteriorBoundary;
    if (boundary_rule != (physical_boundary_marker >= 0)) {
        throw std::invalid_argument(
            "level-set rule has invalid physical-boundary provenance");
    }
    record.physical_boundary_marker = physical_boundary_marker;
    record.retention = retention_override.value_or(LevelSetGeometryRetention::Retained);
    record.locally_owned =
        rule.provenance.owner_rank == mesh.parallelRank();
    record.source_fragment_stable_ids = std::move(source_ids);
    if (record.source_fragment_stable_ids.empty() &&
        rule.provenance.source_stable_id != 0u) {
        record.source_fragment_stable_ids.push_back(
            rule.provenance.source_stable_id);
    }
    record.topology_id = rule.provenance.cut_topology_id;
    record.source_topology_key = source_topology_key;
    record.component_id =
        component_id >= 0
            ? component_id
            : stableComponentId(record.source_fragment_stable_ids,
                                rule.provenance.cut_topology_revision);
    record.moment_certificate = std::move(moment_certificate);
    record.physical_rule =
        geometry::mapCutQuadratureRuleToPhysical(mesh, rule);
    record.reference_rule = std::move(rule);
    ++ledger.rule_count;
    ledger.quadrature_point_count += record.reference_rule.points.size();
    if (record.locally_owned) {
        ++ledger.owned_rule_count;
    }
    if (record.retention == LevelSetGeometryRetention::Retained) {
        ++ledger.retained_rule_count;
    } else {
        ++ledger.pruned_rule_count;
    }
    return record;
}

void addRule(std::vector<LevelSetGeometryRuleRecord>& records,
             LevelSetGeometryValidationLedger& ledger,
             geometry::CutQuadratureRule rule,
             LevelSetGeometryRuleRole role,
             const assembly::IMeshAccess& mesh,
             const LevelSetGeometrySnapshotPolicy& policy,
             LevelSetGeometryMomentCertificate moment_certificate,
             std::uint64_t source_topology_key,
             LinearCornerStrictBranch construction_observation,
             int physical_boundary_marker = -1,
             std::vector<std::uint64_t> source_ids = {},
             std::int64_t component_id = -1,
             std::optional<LevelSetGeometryRetention>
                 retention_override = std::nullopt)
{
    records.push_back(makeRuleRecord(ledger,
                                     std::move(rule),
                                     role,
                                     mesh,
                                     policy,
                                     std::move(moment_certificate),
                                     source_topology_key,
                                     construction_observation,
                                     physical_boundary_marker,
                                     std::move(source_ids),
                                     component_id,
                                     retention_override));
}

struct LinearCornerAffineRepresentation {
    std::array<Real, 3> origin{{0.0, 0.0, 0.0}};
    std::array<Real, 3> reference_gradient{{0.0, 0.0, 0.0}};

    [[nodiscard]] Real value(
        const std::array<Real, 3>& point) const noexcept
    {
        return reference_gradient[0] * (point[0] - origin[0]) +
               reference_gradient[1] * (point[1] - origin[1]) +
               reference_gradient[2] * (point[2] - origin[2]);
    }
};

[[nodiscard]] LinearCornerAffineRepresentation
makeLinearCornerAffineRepresentation(
    const LevelSetGeometryRuleRecord& record,
    const LevelSetInterfaceDomain& interface_domain,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometryScalarEvaluator& scalar,
    Real tolerance)
{
    const auto& rule = record.reference_rule;
    const auto source_id = rule.provenance.source_stable_id;
    const auto source = std::find_if(
        interface_domain.fragments().begin(),
        interface_domain.fragments().end(),
        [source_id](const CutInterfaceFragment& fragment) {
            return fragment.stable_id == source_id;
        });
    if (source_id == 0u || source == interface_domain.fragments().end() ||
        source->parent_cell != rule.provenance.parent_entity ||
        source->vertices.empty()) {
        throw std::invalid_argument(
            "LinearCorner rule has no matching authoritative source fragment");
    }

    std::vector<std::array<Real, 3>> vertices;
    vertices.reserve(source->vertices.size());
    for (const auto& vertex : source->vertices) {
        if (!finitePoint(vertex.parent_coordinate)) {
            throw std::invalid_argument(
                "LinearCorner source fragment has a non-finite reference vertex");
        }
        vertices.push_back(vertex.parent_coordinate);
    }

    const auto difference = [](const auto& a, const auto& b) {
        return std::array<Real, 3>{{
            a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
    };

    LinearCornerAffineRepresentation represented;
    Real direction_norm{0.0};
    if (mesh.dimension() == 2) {
        if (source->kind != CutInterfaceFragmentKind::Segment ||
            vertices.size() < 2u) {
            throw std::invalid_argument(
                "two-dimensional LinearCorner geometry requires a source chord");
        }
        std::pair<std::size_t, std::size_t> endpoints{0u, 1u};
        Real maximum_distance_squared{-1.0};
        for (std::size_t i = 0u; i < vertices.size(); ++i) {
            for (std::size_t j = i + 1u; j < vertices.size(); ++j) {
                const auto edge = difference(vertices[j], vertices[i]);
                const Real distance_squared = dot(edge, edge);
                if (distance_squared > maximum_distance_squared) {
                    maximum_distance_squared = distance_squared;
                    endpoints = {i, j};
                }
            }
        }
        represented.origin = vertices[endpoints.first];
        const auto tangent = difference(vertices[endpoints.second],
                                        represented.origin);
        direction_norm = norm(tangent);
    } else if (mesh.dimension() == 3) {
        if (source->kind != CutInterfaceFragmentKind::Polygon ||
            vertices.size() < 3u) {
            throw std::invalid_argument(
                "three-dimensional LinearCorner geometry requires a source plane");
        }
        std::array<std::size_t, 3> plane_vertices{{0u, 1u, 2u}};
        Real maximum_area_squared{-1.0};
        for (std::size_t i = 0u; i < vertices.size(); ++i) {
            for (std::size_t j = i + 1u; j < vertices.size(); ++j) {
                for (std::size_t k = j + 1u; k < vertices.size(); ++k) {
                    const auto ab = difference(vertices[j], vertices[i]);
                    const auto ac = difference(vertices[k], vertices[i]);
                    const auto candidate = crossProduct(ab, ac);
                    const Real area_squared = dot(candidate, candidate);
                    if (area_squared > maximum_area_squared) {
                        maximum_area_squared = area_squared;
                        plane_vertices = {{i, j, k}};
                    }
                }
            }
        }
        represented.origin = vertices[plane_vertices[0]];
        direction_norm = std::sqrt(maximum_area_squared);
    } else {
        throw std::invalid_argument(
            "LinearCorner affine validation requires a two- or three-dimensional parent mesh");
    }

    constexpr Real minimum_direction_scale =
        Real{64.0} * std::numeric_limits<Real>::min();
    if (!std::isfinite(direction_norm) ||
        !(direction_norm > minimum_direction_scale)) {
        throw std::invalid_argument(
            "LinearCorner source fragment has degenerate affine geometry");
    }

    std::array<Real, 3> centroid{{0.0, 0.0, 0.0}};
    for (const auto& vertex : vertices) {
        for (std::size_t component = 0u; component < 3u; ++component) {
            centroid[component] +=
                vertex[component] / static_cast<Real>(vertices.size());
        }
    }
    if (!scalar.reference_gradient) {
        throw std::invalid_argument(
            "LinearCorner orientation requires an independent scalar gradient evaluator");
    }
    const auto independent_gradient = scalar.reference_gradient(
        static_cast<GlobalIndex>(rule.provenance.parent_entity),
        centroid,
        rule.provenance);
    const Real independent_norm = norm(independent_gradient);
    if (!finitePoint(independent_gradient) ||
        !std::isfinite(independent_norm) ||
        !(independent_norm > minimum_direction_scale)) {
        throw std::invalid_argument(
            "LinearCorner source geometry cannot be oriented by the independent scalar gradient");
    }
    // The represented P1 gradient defines the affine zero-set plane without
    // subtracting nearly coincident source vertices.  Retain the source span
    // and area checks above as independent degeneracy certificates.
    represented.reference_gradient = independent_gradient;
    for (auto& component : represented.reference_gradient) {
        component /= independent_norm;
    }
    const Real source_normal_norm = norm(source->normal);
    const Real source_orientation =
        dot(source->normal, represented.reference_gradient);
    if (!finitePoint(source->normal) ||
        !std::isfinite(source_normal_norm) ||
        !(source_normal_norm > minimum_direction_scale) ||
        !std::isfinite(source_orientation) ||
        !(source_orientation > Real{0.0})) {
        throw std::invalid_argument(
            "LinearCorner source normal disagrees with the independent scalar gradient");
    }

    Real vertex_scale{1.0};
    for (const auto& vertex : vertices) {
        vertex_scale = std::max(
            vertex_scale, norm(difference(vertex, represented.origin)));
        if (std::abs(represented.value(vertex)) >
            Real{128.0} * tolerance * vertex_scale) {
            throw std::invalid_argument(
                "LinearCorner source normal disagrees with the independent scalar gradient");
        }
    }
    return represented;
}

void canonicalizeLinearCornerRuleGeometry(
    LevelSetGeometryRuleRecord& record,
    const LinearCornerAffineRepresentation& represented,
    const assembly::IMeshAccess& mesh)
{
    auto& rule = record.reference_rule;
    if (rule.frame != geometry::CutGeometryFrame::Reference) {
        throw std::invalid_argument(
            "LinearCorner snapshot geometry requires a reference-frame rule");
    }
    const int geometric_dimension =
        rule.geometric_dimension >= 0
            ? rule.geometric_dimension
            : (rule.kind == geometry::CutQuadratureKind::Volume
                   ? mesh.dimension()
                   : mesh.dimension() - 1);
    constexpr Real minimum_direction_scale =
        Real{64.0} * std::numeric_limits<Real>::min();
    for (auto& point : rule.points) {
        point.normal = represented.reference_gradient;
        if (geometric_dimension == mesh.dimension() - 1) {
            point.boundary_normal = represented.reference_gradient;
        } else if (mesh.dimension() == 3 &&
                   geometric_dimension == mesh.dimension() - 2) {
            auto tangent = crossProduct(point.boundary_normal,
                                        represented.reference_gradient);
            const Real tangent_norm = norm(tangent);
            if (!finitePoint(point.boundary_normal) ||
                !std::isfinite(tangent_norm) ||
                !(tangent_norm > minimum_direction_scale)) {
                throw std::invalid_argument(
                    "LinearCorner contact rule has degenerate affine geometry");
            }
            for (auto& component : tangent) {
                component /= tangent_norm;
            }
            if (dot(tangent, point.tangent) < Real{0.0}) {
                for (auto& component : tangent) {
                    component = -component;
                }
            }
            point.tangent = tangent;
        }
    }
    record.physical_rule =
        geometry::mapCutQuadratureRuleToPhysical(mesh, rule);
}

void validateRule(
    LevelSetGeometryRuleRecord& record,
    const LevelSetInterfaceDomain& interface_domain,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometryRevision& revision,
    const LevelSetGeometrySnapshotPolicy& policy,
    const LevelSetGeometryScalarEvaluator& scalar,
    LevelSetGeometryValidationLedger& ledger)
{
    auto& rule = record.reference_rule;
    const bool interface_or_contact =
        record.role == LevelSetGeometryRuleRole::Interface ||
        record.role == LevelSetGeometryRuleRole::Contact;
    std::optional<LinearCornerAffineRepresentation>
        linear_corner_representation;
    if (interface_or_contact &&
        rule.provenance.selected_implicit_quadrature_backend ==
            "LinearCorner") {
        linear_corner_representation =
            makeLinearCornerAffineRepresentation(
                record, interface_domain, mesh, scalar, policy.tolerance);
        canonicalizeLinearCornerRuleGeometry(
            record, *linear_corner_representation, mesh);
    }
    const int geometric_dimension =
        rule.geometric_dimension >= 0
            ? rule.geometric_dimension
            : (rule.kind == geometry::CutQuadratureKind::Volume
                   ? mesh.dimension()
                   : std::max(0, mesh.dimension() - 1));
    // A positive-weight rule that is exact for all quadratic polynomials on a
    // nondegenerate m-dimensional set needs at least m+1 points: its centered
    // second-moment matrix has rank m, while n points have centered rank at
    // most n-1.  This is a necessary (not sufficient) fail-closed check that
    // catches impossible backend order claims before assembly.
    const bool impossible_quadratic_point_count =
        rule.exact_polynomial_order >= 2 && geometric_dimension > 0 &&
        rule.points.size() <
            static_cast<std::size_t>(geometric_dimension + 1);
    if (rule.provenance.implicit_geometry_mode.empty() ||
        rule.provenance.implicit_quadrature_backend.empty() ||
        rule.provenance.selected_implicit_quadrature_backend.empty() ||
        rule.provenance.selected_implicit_quadrature_backend == "Auto" ||
        rule.provenance.selected_implicit_quadrature_backend == "Unknown" ||
        rule.provenance.implicit_quadrature_backend !=
            rule.provenance.selected_implicit_quadrature_backend) {
        throw std::invalid_argument(
            "retained level-set rule has incomplete or ambiguous represented-backend provenance");
    }
    if (rule.provenance.source_value_revision != revision.source_value_revision ||
        rule.provenance.predicate_policy_key != revision.quadrature_policy_key ||
        rule.provenance.coefficient_classification_policy !=
            revision.coefficient_classification_policy ||
        rule.provenance.coefficient_classification_band !=
            revision.coefficient_classification_band) {
        ++ledger.stale_revision_count;
        throw std::invalid_argument(
            "retained level-set rule has a stale source revision");
    }
    if (rule.provenance.achieved_quadrature_order <
            policy.minimum_achieved_quadrature_order ||
        rule.exact_polynomial_order !=
            rule.provenance.achieved_quadrature_order ||
        impossible_quadratic_point_count ||
        (rule.provenance.requested_quadrature_order >= 0 &&
         rule.provenance.achieved_quadrature_order >
             rule.provenance.requested_quadrature_order)) {
        ++ledger.false_achieved_order_count;
        throw std::invalid_argument(
            "retained level-set rule has a false or insufficient achieved order");
    }
    if (rule.points.size() != record.physical_rule.points.size()) {
        throw std::invalid_argument(
            "retained level-set rule lost points during physical mapping");
    }
    Real reference_weight_sum{0.0};
    for (std::size_t q = 0; q < rule.points.size(); ++q) {
        const auto& point = rule.points[q];
        const auto& physical = record.physical_rule.points[q];
        reference_weight_sum += point.weight;
        if (!finitePoint(physical.reference_point) ||
            !finitePoint(physical.physical_point) ||
            !std::isfinite(point.weight) || !(point.weight > Real{0.0}) ||
            !std::isfinite(physical.physical_weight) ||
            !(physical.physical_weight > Real{0.0})) {
            ++ledger.invalid_weight_count;
            throw std::invalid_argument(
                "retained level-set rule has an invalid mapped point or weight");
        }
        const auto parent = static_cast<GlobalIndex>(rule.provenance.parent_entity);
        if (!insideReferenceCell(mesh.getCellType(parent),
                                 physical.reference_point,
                                 Real{64.0} * policy.tolerance)) {
            ++ledger.outside_parent_point_count;
            throw std::invalid_argument(
                "retained level-set point lies outside its parent reference cell");
        }
        if (interface_or_contact) {
            if (!std::isfinite(point.level_set_residual)) {
                throw std::invalid_argument(
                    "retained interface/contact point has a non-finite represented root residual");
            }
            ledger.maximum_root_residual = std::max(
                ledger.maximum_root_residual,
                std::abs(point.level_set_residual));
            if (std::abs(point.level_set_residual) >
                Real{128.0} * policy.tolerance) {
                throw std::invalid_argument(
                    "retained interface/contact point fails its represented-backend root residual");
            }
        }
        if (volumeRole(record.role) &&
            record.moment_certificate.phase_sign_certified) {
            ++ledger.represented_phase_point_count;
        }
        if (!scalar.canEvaluateValue()) {
            continue;
        }
        const Real level_set = linear_corner_representation
                                   ? linear_corner_representation->value(
                                         physical.reference_point)
                                   : scalar.value(parent,
                                                  physical.reference_point,
                                                  rule.provenance) -
                                         revision.isovalue;
        if (!std::isfinite(level_set)) {
            throw std::invalid_argument(
                "level-set snapshot scalar evaluator returned a non-finite value");
        }
        const Real scaled_tolerance = Real{128.0} * policy.tolerance;
        if ((negativeRole(record.role) && level_set > scaled_tolerance) ||
            (positiveRole(record.role) && level_set < -scaled_tolerance)) {
            if (volumeRole(record.role) &&
                record.moment_certificate.phase_sign_certified) {
                ++ledger.represented_phase_disagreement_count;
                ledger.maximum_represented_phase_disagreement =
                    std::max(
                        ledger.maximum_represented_phase_disagreement,
                        std::abs(level_set));
            } else {
                ++ledger.invalid_phase_point_count;
                throw std::invalid_argument(
                    "retained level-set point has the wrong declared phase sign"
                    "; role=" +
                    std::to_string(static_cast<int>(record.role)) +
                    "; topology_id=" + record.topology_id +
                    "; point_index=" + std::to_string(q) +
                    "; xi=(" +
                    std::to_string(physical.reference_point[0]) + "," +
                    std::to_string(physical.reference_point[1]) + "," +
                    std::to_string(physical.reference_point[2]) + ")" +
                    "; level_set=" + std::to_string(level_set) +
                    "; tolerance=" + std::to_string(scaled_tolerance));
            }
        }
        if (interface_or_contact) {
            ledger.maximum_root_residual = std::max(
                ledger.maximum_root_residual, std::abs(level_set));
            if (std::abs(level_set) > scaled_tolerance) {
                throw std::invalid_argument(
                    "retained interface/contact point is off the represented zero set");
            }
            if (scalar.reference_gradient) {
                const auto gradient = linear_corner_representation
                                          ? linear_corner_representation
                                                ->reference_gradient
                                          : scalar.reference_gradient(
                                                parent,
                                                physical.reference_point,
                                                rule.provenance);
                const auto mapped_gradient = mapReferenceGradient(
                    physical.inverse_jacobian, gradient);
                const auto maximum_component = [](const auto& direction) {
                    return std::max({std::abs(direction[0]),
                                     std::abs(direction[1]),
                                     std::abs(direction[2])});
                };
                const Real gradient_scale = maximum_component(mapped_gradient);
                const Real normal_scale = maximum_component(physical.normal);
                constexpr Real minimum_direction_scale =
                    Real{64.0} * std::numeric_limits<Real>::min();
                if (!finitePoint(gradient) || !finitePoint(mapped_gradient) ||
                    !finitePoint(physical.normal) ||
                    !std::isfinite(gradient_scale) ||
                    !std::isfinite(normal_scale) ||
                    !(gradient_scale > minimum_direction_scale) ||
                    !(normal_scale > minimum_direction_scale)) {
                    throw std::invalid_argument(
                        "retained interface/contact point has an invalid represented scalar gradient or physical normal");
                }
                auto unit_gradient = mapped_gradient;
                auto unit_normal = physical.normal;
                for (auto& component : unit_gradient) {
                    component /= gradient_scale;
                }
                for (auto& component : unit_normal) {
                    component /= normal_scale;
                }
                const Real gradient_norm = norm(unit_gradient);
                const Real normal_norm = norm(unit_normal);
                if (!std::isfinite(gradient_norm) ||
                    !std::isfinite(normal_norm) ||
                    !(gradient_norm > Real{0.0}) ||
                    !(normal_norm > Real{0.0})) {
                    throw std::invalid_argument(
                        "retained interface/contact point has an invalid represented scalar gradient or physical normal");
                }
                for (auto& component : unit_gradient) {
                    component /= gradient_norm;
                }
                for (auto& component : unit_normal) {
                    component /= normal_norm;
                }
                const Real cosine = std::clamp(
                    dot(unit_gradient, unit_normal), Real{-1.0}, Real{1.0});
                const Real angle = std::acos(cosine);
                ledger.maximum_normal_angular_error =
                    std::max(ledger.maximum_normal_angular_error, angle);
                if (angle > Real{1.0e-7}) {
                    throw std::invalid_argument(
                        "retained interface/contact normal disagrees with the represented scalar gradient");
                }
            }
        }
    }
    const Real moment_tolerance = Real{512.0} *
                                  std::numeric_limits<Real>::epsilon() *
                                  std::max(Real{1.0}, std::abs(rule.measure));
    const Real moment_error = std::abs(reference_weight_sum - rule.measure);
    ledger.maximum_constant_moment_error =
        std::max(ledger.maximum_constant_moment_error, moment_error);
    if (moment_error > moment_tolerance) {
        throw std::invalid_argument(
            "retained level-set quadrature does not integrate constants to its declared measure");
    }
    validateRuleMomentCertificate(record, mesh, policy, ledger);
}

void accumulateLedger(const LevelSetGeometryRuleRecord& record,
                      LevelSetGeometryValidationLedger& ledger) noexcept
{
    const Real reference = record.reference_rule.measure;
    const Real physical = record.physical_rule.physical_measure;
    if (record.role == LevelSetGeometryRuleRole::NegativeVolume) {
        ledger.unpruned_negative_reference_volume += reference;
        ledger.unpruned_negative_physical_volume += physical;
        if (record.locally_owned) {
            ledger.owned_unpruned_negative_reference_volume += reference;
            ledger.owned_unpruned_negative_physical_volume += physical;
        }
    } else if (record.role == LevelSetGeometryRuleRole::PositiveVolume) {
        ledger.unpruned_positive_reference_volume += reference;
        ledger.unpruned_positive_physical_volume += physical;
        if (record.locally_owned) {
            ledger.owned_unpruned_positive_reference_volume += reference;
            ledger.owned_unpruned_positive_physical_volume += physical;
        }
    }
    if (record.retention != LevelSetGeometryRetention::Retained) {
        return;
    }
    switch (record.role) {
    case LevelSetGeometryRuleRole::NegativeVolume:
        ledger.retained_negative_reference_volume += reference;
        ledger.retained_negative_physical_volume += physical;
        if (record.locally_owned) {
            ledger.owned_retained_negative_reference_volume += reference;
            ledger.owned_retained_negative_physical_volume += physical;
        }
        break;
    case LevelSetGeometryRuleRole::PositiveVolume:
        ledger.retained_positive_reference_volume += reference;
        ledger.retained_positive_physical_volume += physical;
        if (record.locally_owned) {
            ledger.owned_retained_positive_reference_volume += reference;
            ledger.owned_retained_positive_physical_volume += physical;
        }
        break;
    case LevelSetGeometryRuleRole::Interface:
        ledger.interface_reference_measure += reference;
        ledger.interface_physical_measure += physical;
        break;
    case LevelSetGeometryRuleRole::Contact:
        ledger.contact_reference_measure += reference;
        ledger.contact_physical_measure += physical;
        break;
    default:
        break;
    }
}

[[nodiscard]] Real integerPower(Real value, int exponent) noexcept
{
    Real result{1.0};
    for (int i = 0; i < exponent; ++i) {
        result *= value;
    }
    return result;
}

[[nodiscard]] Real factorial(int value) noexcept
{
    Real result{1.0};
    for (int i = 2; i <= value; ++i) {
        result *= static_cast<Real>(i);
    }
    return result;
}

[[nodiscard]] Real referenceCellMonomialMoment(ElementType type,
                                               int px,
                                               int py,
                                               int pz)
{
    using namespace quadrature::reference_integrals;
    switch (type) {
    case ElementType::Line2:
    case ElementType::Line3:
        return integral_monomial_1d(px);
    case ElementType::Quad4:
    case ElementType::Quad8:
    case ElementType::Quad9:
        return integral_monomial_1d(px) * integral_monomial_1d(py);
    case ElementType::Hex8:
    case ElementType::Hex20:
    case ElementType::Hex27:
        return integral_monomial_1d(px) * integral_monomial_1d(py) *
               integral_monomial_1d(pz);
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        return integral_triangle_monomial(px, py);
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        return integral_tetra_monomial(px, py, pz);
    case ElementType::Wedge6:
    case ElementType::Wedge15:
    case ElementType::Wedge18:
        return integral_wedge_monomial(px, py, pz);
    case ElementType::Pyramid5:
    case ElementType::Pyramid13:
    case ElementType::Pyramid14:
        if ((px % 2) != 0 || (py % 2) != 0) {
            return Real{0.0};
        }
        return Real{4.0} * factorial(pz) * factorial(px + py + 2) /
               (static_cast<Real>((px + 1) * (py + 1)) *
                factorial(px + py + pz + 3));
    default:
        throw std::invalid_argument(
            "level-set volume moment validation does not support the parent cell type");
    }
}

struct MomentCertificateSample {
    std::array<Real, 3> point{{0.0, 0.0, 0.0}};
    Real weight{0.0};
};

[[nodiscard]] std::vector<std::array<int, 3>> buildMonomialExponents(
    int ambient_dimension,
    int polynomial_order)
{
    std::vector<std::array<int, 3>> exponents;
    for (int total_order = 0; total_order <= polynomial_order;
         ++total_order) {
        for (int px = 0; px <= total_order; ++px) {
            if (ambient_dimension == 1) {
                if (px == total_order) {
                    exponents.push_back({{px, 0, 0}});
                }
                continue;
            }
            for (int py = 0; py <= total_order - px; ++py) {
                if (ambient_dimension == 2) {
                    if (px + py == total_order) {
                        exponents.push_back({{px, py, 0}});
                    }
                    continue;
                }
                exponents.push_back(
                    {{px, py, total_order - px - py}});
            }
        }
    }
    return exponents;
}

// The monomial exponents of total order <= polynomial_order in a fixed order.
// Every moment certificate and its validation ask for them (several times per
// rule of every geometry rebuild), so the lists of the orders used in
// practice are built once; a higher order is built on each call.  The lists
// are immutable, so concurrent geometry threads may share them.
constexpr int kTabulatedMonomialOrders = 16;

[[nodiscard]] const std::vector<std::array<int, 3>>& monomialExponents(
    int ambient_dimension,
    int polynomial_order,
    std::vector<std::array<int, 3>>& untabulated_storage)
{
    if (ambient_dimension < 1 || ambient_dimension > 3 ||
        polynomial_order < 0) {
        throw std::invalid_argument(
            "level-set moment certificate has an invalid dimension or order");
    }
    if (polynomial_order >= kTabulatedMonomialOrders) {
        untabulated_storage =
            buildMonomialExponents(ambient_dimension, polynomial_order);
        return untabulated_storage;
    }
    static const auto table = [] {
        std::array<std::array<std::vector<std::array<int, 3>>,
                              kTabulatedMonomialOrders>,
                   3>
            exponents;
        for (int dimension = 1; dimension <= 3; ++dimension) {
            for (int order = 0; order < kTabulatedMonomialOrders; ++order) {
                exponents[static_cast<std::size_t>(dimension - 1)]
                         [static_cast<std::size_t>(order)] =
                             buildMonomialExponents(dimension, order);
            }
        }
        return exponents;
    }();
    return table[static_cast<std::size_t>(ambient_dimension - 1)]
                [static_cast<std::size_t>(polynomial_order)];
}

[[nodiscard]] Real evaluateMonomial(const std::array<Real, 3>& point,
                                    const std::array<int, 3>& exponents)
    noexcept
{
    return integerPower(point[0], exponents[0]) *
           integerPower(point[1], exponents[1]) *
           integerPower(point[2], exponents[2]);
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeMomentCertificateFromSamples(
    std::span<const MomentCertificateSample> samples,
    int ambient_dimension,
    int polynomial_order,
    LevelSetGeometryMomentCertificateSource source)
{
    LevelSetGeometryMomentCertificate certificate;
    certificate.polynomial_order = polynomial_order;
    certificate.ambient_dimension = ambient_dimension;
    certificate.source = source;
    std::vector<std::array<int, 3>> untabulated_exponents;
    const auto& all_exponents = monomialExponents(
        ambient_dimension, polynomial_order, untabulated_exponents);
    certificate.moments.reserve(all_exponents.size());
    for (const auto& exponents : all_exponents) {
        Real value{0.0};
        for (const auto& sample : samples) {
            value += sample.weight *
                     evaluateMonomial(sample.point, exponents);
        }
        certificate.moments.push_back(
            LevelSetGeometryMonomialMoment{
                .exponents = exponents,
                .value = value});
    }
    return certificate;
}

[[nodiscard]] std::array<Real, 3> subtractPoint(
    const std::array<Real, 3>& a,
    const std::array<Real, 3>& b) noexcept
{
    return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
}

[[nodiscard]] std::array<Real, 3> crossPoint(
    const std::array<Real, 3>& a,
    const std::array<Real, 3>& b) noexcept
{
    return {{a[1] * b[2] - a[2] * b[1],
             a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0]}};
}

[[nodiscard]] std::array<Real, 3> referenceNodeCoordinate(
    ElementType type,
    LocalIndex node)
{
    const auto coordinate =
        basis::ReferenceNodeLayout::get_node_coords(
            type, static_cast<std::size_t>(node));
    return {{coordinate[0], coordinate[1], coordinate[2]}};
}

[[nodiscard]] std::uint64_t parentBoundaryIncidence(
    const std::array<Real, 3>& point,
    ElementType type,
    const elements::ReferenceElement& reference,
    Real tolerance)
{
    if (!finitePoint(point)) {
        throw std::invalid_argument(
            "level-set source topology has a nonfinite reference vertex");
    }
    const Real incidence_tolerance = std::max(
        Real{64.0} * tolerance,
        Real{512.0} * std::numeric_limits<Real>::epsilon());
    std::uint64_t edge_mask{0u};
    for (std::size_t edge = 0u; edge < reference.num_edges(); ++edge) {
        const auto& nodes = reference.edge_nodes(edge);
        if (nodes.size() < 2u || edge >= 16u) {
            continue;
        }
        const auto a = referenceNodeCoordinate(type, nodes[0]);
        const auto b = referenceNodeCoordinate(type, nodes[1]);
        const auto ab = subtractPoint(b, a);
        const auto ap = subtractPoint(point, a);
        const Real denominator = dot(ab, ab);
        if (!(denominator > Real{0.0})) {
            continue;
        }
        const Real parameter = dot(ap, ab) / denominator;
        const auto projection = std::array<Real, 3>{{
            a[0] + parameter * ab[0],
            a[1] + parameter * ab[1],
            a[2] + parameter * ab[2]}};
        if (parameter >= -incidence_tolerance &&
            parameter <= Real{1.0} + incidence_tolerance &&
            norm(subtractPoint(point, projection)) <=
                incidence_tolerance * std::max(Real{1.0}, norm(ab))) {
            edge_mask |= (std::uint64_t{1} << edge);
        }
    }

    std::uint64_t face_mask{0u};
    if (reference.dimension() == 3 &&
        insideReferenceCell(type, point, incidence_tolerance)) {
        for (std::size_t face = 0u; face < reference.num_faces(); ++face) {
            const auto& nodes = reference.face_nodes(face);
            if (nodes.size() < 3u || face >= 16u) {
                continue;
            }
            const auto a = referenceNodeCoordinate(type, nodes[0]);
            const auto b = referenceNodeCoordinate(type, nodes[1]);
            const auto c = referenceNodeCoordinate(type, nodes[2]);
            const auto face_normal =
                crossPoint(subtractPoint(b, a), subtractPoint(c, a));
            const Real normal_length = norm(face_normal);
            if (!(normal_length > Real{0.0})) {
                continue;
            }
            const Real distance =
                std::abs(dot(subtractPoint(point, a), face_normal)) /
                normal_length;
            if (distance <= incidence_tolerance) {
                face_mask |= (std::uint64_t{1} << face);
            }
        }
    }
    return edge_mask | (face_mask << 16u);
}

[[nodiscard]] std::vector<std::uint64_t> parentBoundaryIncidences(
    std::span<const std::array<Real, 3>> vertices,
    ElementType type,
    Real tolerance)
{
    const auto reference = elements::ReferenceElement::create(type);
    std::vector<std::uint64_t> incidences;
    incidences.reserve(vertices.size());
    for (const auto& vertex : vertices) {
        incidences.push_back(
            parentBoundaryIncidence(vertex, type, reference, tolerance));
    }
    std::sort(incidences.begin(), incidences.end());
    return incidences;
}

[[nodiscard]] std::uint64_t interfaceSourceTopologyKey(
    const CutInterfaceFragment& fragment,
    ElementType parent_element_type,
    Real tolerance)
{
    if (fragment.parent_corner_topology_key == 0u) {
        return 0u;
    }
    std::uint64_t hash = kHashOffset;
    constexpr std::uint64_t contract_tag =
        0x4653494e54545031ull; // "FSINTTP1"
    mix(hash, contract_tag);
    mix(hash, fragment.parent_corner_topology_key);
    mix(hash, static_cast<std::uint64_t>(fragment.kind));
    mix(hash, static_cast<std::uint64_t>(fragment.degeneracy));
    mix(hash, static_cast<std::uint64_t>(fragment.vertices.size()));
    // Branch multiplicity is represented by the rule multiset.  Do not mix
    // branch_id or topology_id here: before domain publication their generated
    // cell prefixes/order are local rather than canonical connectivity IDs.
    std::vector<std::array<Real, 3>> parent_vertices;
    parent_vertices.reserve(fragment.vertices.size());
    for (const auto& vertex : fragment.vertices) {
        parent_vertices.push_back(vertex.parent_coordinate);
    }
    const auto incidences = parentBoundaryIncidences(
        parent_vertices, parent_element_type, tolerance);
    for (const auto incidence : incidences) {
        mix(hash, incidence);
    }
    return hash == 0u ? 1u : hash;
}

[[nodiscard]] std::uint64_t volumeSourceTopologyKey(
    const CutInterfaceVolumeRegion& region)
{
    if (region.parent_corner_topology_key == 0u) {
        return 0u;
    }
    std::uint64_t hash = kHashOffset;
    constexpr std::uint64_t contract_tag =
        0x4653564f4c545031ull; // "FSVOLTP1"
    mix(hash, contract_tag);
    mix(hash, region.parent_corner_topology_key);
    mix(hash, static_cast<std::uint64_t>(region.side));
    mix(hash, static_cast<std::uint64_t>(
                  region.full_cell_equivalent ? 1u : 0u));
    return hash == 0u ? 1u : hash;
}

[[nodiscard]] std::uint64_t contactSourceTopologyKey(
    const GeneratedInterfaceBoundaryIntersectionFragment& fragment,
    ElementType parent_element_type,
    Real tolerance)
{
    std::uint64_t hash = kHashOffset;
    constexpr std::uint64_t contract_tag =
        0x4653434f4e545031ull; // "FSCONTP1"
    mix(hash, contract_tag);
    mix(hash, static_cast<std::uint64_t>(fragment.kind));
    mix(hash, static_cast<std::uint64_t>(fragment.degeneracy));
    mix(hash, static_cast<std::uint64_t>(fragment.vertices.size()));
    const auto incidences = parentBoundaryIncidences(
        fragment.vertices, parent_element_type, tolerance);
    for (const auto incidence : incidences) {
        mix(hash, incidence);
    }
    return hash == 0u ? 1u : hash;
}

[[nodiscard]] std::uint64_t activeBoundarySourceTopologyKey(
    const GeneratedActiveBoundaryFragment& fragment,
    ElementType parent_element_type,
    Real tolerance)
{
    std::uint64_t hash = kHashOffset;
    constexpr std::uint64_t contract_tag =
        0x4653414354565031ull; // "FSACTVP1"
    mix(hash, contract_tag);
    mix(hash, static_cast<std::uint64_t>(fragment.side));
    mix(hash, static_cast<std::uint64_t>(
                  fragment.full_face_equivalent ? 1u : 0u));
    mix(hash, static_cast<std::uint64_t>(fragment.vertices.size()));
    const auto incidences = parentBoundaryIncidences(
        fragment.vertices, parent_element_type, tolerance);
    for (const auto incidence : incidences) {
        mix(hash, incidence);
    }
    return hash == 0u ? 1u : hash;
}

// Double-precision filter of the containment certificate of
// representedSimplexCoordinates(): for `point` and the simplex of the first
// `dimension` + 1 `vertices` (a segment, triangle or tetrahedron with
// three-component vertices), Outside only when that function's
// extended-precision solve (long double) certainly returns false, Inside only
// when the solve with its zero-distance shortcut certainly returns true, and
// Undecided otherwise, so that a caller may skip the solve on a certain
// verdict and must run it on any doubt.  With a verdict come the
// double-precision coordinates w and their radii r, |w_long - w| <= r.
//
// Both computations solve, from the same double inputs (the differences of
// the other vertices and of the point from vertex a), the same Cramer system
// for the barycentric coordinates, with determinant D and numerators N:
//   dimension 3: D = ab.(ac x ad), N_b = ap.(ac x ad), N_c = ab.(ap x ad),
//                N_d = ab.(ac x ap);
//   dimension 2: D = (ab x ac)_k, N_b = (ap x ac)_k, N_c = (ab x ap)_k, on
//                the component k of largest magnitude of the normal ab x ac
//                (the solve on the coordinate plane that drops k);
//   dimension 1: D = ab_k, N_b = ap_k, on the component k of largest
//                magnitude of ab;
// then b = N_b/D, ..., a = 1 - b - ..., and reject when D is zero or
// non-finite or a coordinate lies outside [-t, 1 + t] (t =
// coordinate_tolerance).  In dimensions 1 and 2 the solve also rejects a
// point too far from the segment's line or the triangle's plane, which only
// rejects more.  The solve takes as k the first component of largest
// magnitude; the pre-check goes on only when its k is certainly that one.
//
// Bound.  Let u_D = 2^-53 (double) and u_W the unit roundoff of long double:
// 2^-113 (binary128, arm64), 2^-64 (x87, x86-64) or 2^-53 (long double ==
// double); in every case u_W <= u_D.  A determinant above (a triple product
// x.(y x z), a component x_i y_j - x_j y_i of a cross product, or one
// component x_k) evaluated in floating point, including the rounding of its
// input differences, accumulates at most 8 roundings per term (4 and 1 for
// the last two), so (standard dot-product bound)
//   |T_computed - T_exact| <= gamma_8 * A,  A = the sum over its terms of the
//   magnitudes of their factors' products (the determinant of the absolute
//   values),
// with gamma_8 = 8u/(1 - 8u).  Hence the double and long-double values of D
// and of each N differ by at most 9 (u_D + u_W) A <= 18 u_D A; A computed in
// double from the rounded differences is within a factor 1 + 9u_D of the
// exact one.  E = 32 u_D A + 64 denorm_min bounds that difference; the
// absolute term covers gradual underflow, and every nonzero difference
// component is required to lie in [2^-300, 2^300], so no product of three
// overflows or underflows below the normal range.  For dimensions 1 and 2,
// with n_j the three candidate denominators and E_j their bounds: rounding to
// nearest is monotone, so |n_k| - E_k > |n_j| + E_j computed in double holds
// exactly, and then the long-double |n_k| exceeds every other long-double
// |n_j|: the solve takes the same k.  If |D_double| >= 4 E_D, both D values
// have the same sign, |D_long| >= 0.75 |D_double| > 0 and the long-double
// solve passes its determinant check; then, with w = N/D,
//   |w_long - w_double| <= (4/3)(E_N + |w| E_D)/|D_double| + (u_D + u_W)|w|
//                       <= r = 2 (E_N + |w| E_D)/|D_double| + 4 u_D |w|,
// and for a = 1 - b - ..., r_a = r_b + ... + 8 u_D (1 + |b| + ...) (both
// evaluations of a round at most three times).  A coordinate is certainly
// out of range in long double when w + 4r < -(t + 4u_D) or
// w - 4r > 1 + t + 8u_D: the doubled margins absorb the rounding of these
// comparisons (r >= 4u_D|w|).
//
// Inside.  Every coordinate is certainly in range when w - 4r >= -t/2 and
// w + 4r <= 1 + t/2, both computed in double: rounding to nearest gives
// w_long >= w - 4r >= -(t/2)(1 + 2u_D) >= -t and
// w_long <= w + 4r <= (1 + t/2)(1 + 4u_D) <= (1 + t)(1 - u_D)
// <= fl_long(1 + t) for t >= 11 u_D (the caller's t is at least 2^8 u_D).
// The long-double coordinates are then finite, and so are their roundings
// to double.  A segment's solve also tests the point's distance from its
// line, which the filter does not bound, so a segment is never Inside.  A
// triangle's solve skips that test for a point in its plane; the filter is
// Inside only when the edges and the point's difference all have a zero
// component k (the triangle and the point lie in the coordinate plane
// normal to e_k, which makes k the dominant component of the normal): the
// other two normal components are then +-0 in either precision, and so is
// the point's offset.
enum class ContainmentVerdict : std::uint8_t { Undecided, Outside, Inside };

struct DoubleSimplexContainment {
    ContainmentVerdict verdict{ContainmentVerdict::Undecided};
    std::array<Real, 4> coordinates{};
    std::array<Real, 4> radii{};
};

[[nodiscard]] DoubleSimplexContainment doubleSimplexContainment(
    const std::array<std::array<Real, 3>, 4>& vertices,
    int dimension,
    const std::array<Real, 3>& point,
    Real coordinate_tolerance) noexcept
{
    DoubleSimplexContainment result;
    using Vec = std::array<Real, 3>;
    constexpr Real u = std::numeric_limits<Real>::epsilon() / Real{2};
    constexpr Real tiny = std::numeric_limits<Real>::denorm_min();
    const Real lower_component = std::ldexp(Real{1.0}, -300);
    const Real upper_component = std::ldexp(Real{1.0}, 300);
    if (dimension < 1 || dimension > 3 ||
        !std::isfinite(coordinate_tolerance) ||
        !(coordinate_tolerance >= Real{0.0})) {
        return result;
    }
    const auto edges = static_cast<std::size_t>(dimension);
    const auto subtract = [](const Vec& lhs, const Vec& rhs) {
        return Vec{{lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]}};
    };
    const auto& a = vertices[0];
    // The edges from vertex a, then the point's difference.
    std::array<Vec, 4> differences{};
    for (std::size_t i = 0u; i < edges; ++i) {
        differences[i] = subtract(vertices[i + 1u], a);
    }
    differences[edges] = subtract(point, a);
    for (std::size_t i = 0u; i <= edges; ++i) {
        for (const auto component : differences[i]) {
            const Real magnitude = std::abs(component);
            if (!std::isfinite(component) ||
                (magnitude != Real{0.0} &&
                 (magnitude < lower_component ||
                  magnitude > upper_component))) {
                return result;
            }
        }
    }
    const auto error_bound = [u, tiny](Real absolute_determinant) {
        return Real{32.0} * u * absolute_determinant + Real{64.0} * tiny;
    };
    // The k-th component of x x y and the bound of its error.
    const auto cross_component = [](const Vec& x, const Vec& y,
                                    std::size_t k) {
        const std::size_t i = (k + 1u) % 3u;
        const std::size_t j = (k + 2u) % 3u;
        return x[i] * y[j] - x[j] * y[i];
    };
    const auto cross_component_bound = [&error_bound](const Vec& x,
                                                      const Vec& y,
                                                      std::size_t k) {
        const std::size_t i = (k + 1u) % 3u;
        const std::size_t j = (k + 2u) % 3u;
        return error_bound(std::abs(x[i]) * std::abs(y[j]) +
                           std::abs(x[j]) * std::abs(y[i]));
    };
    // The component the solve divides by, when it is certainly the first of
    // largest magnitude; three otherwise.
    const auto certain_dominant = [](const std::array<Real, 3>& values,
                                     const std::array<Real, 3>& bounds) {
        std::size_t dominant = 0u;
        for (std::size_t component = 1u; component < 3u; ++component) {
            if (std::abs(values[component]) > std::abs(values[dominant])) {
                dominant = component;
            }
        }
        for (std::size_t component = 0u; component < 3u; ++component) {
            if (!std::isfinite(values[component]) ||
                !std::isfinite(bounds[component])) {
                return std::size_t{3u};
            }
            if (component != dominant &&
                !(std::abs(values[dominant]) - bounds[dominant] >
                  std::abs(values[component]) + bounds[component])) {
                return std::size_t{3u};
            }
        }
        return dominant;
    };
    const auto& ab = differences[0];
    const auto& ap = differences[edges];
    Real determinant{0.0};
    Real determinant_bound{0.0};
    std::array<Real, 3> numerators{};
    std::array<Real, 3> numerator_bounds{};
    // Whether the solve's zero-distance shortcut certainly applies.
    bool zero_distance = dimension == 3;
    if (dimension == 3) {
        const auto& ac = differences[1];
        const auto& ad = differences[2];
        const auto triple = [](const Vec& x, const Vec& y, const Vec& z) {
            const Real c0 = y[1] * z[2] - y[2] * z[1];
            const Real c1 = y[2] * z[0] - y[0] * z[2];
            const Real c2 = y[0] * z[1] - y[1] * z[0];
            return x[0] * c0 + x[1] * c1 + x[2] * c2;
        };
        const auto bound = [&error_bound](const Vec& x, const Vec& y,
                                          const Vec& z) {
            return error_bound(
                std::abs(x[0]) * (std::abs(y[1]) * std::abs(z[2]) +
                                  std::abs(y[2]) * std::abs(z[1])) +
                std::abs(x[1]) * (std::abs(y[2]) * std::abs(z[0]) +
                                  std::abs(y[0]) * std::abs(z[2])) +
                std::abs(x[2]) * (std::abs(y[0]) * std::abs(z[1]) +
                                  std::abs(y[1]) * std::abs(z[0])));
        };
        determinant = triple(ab, ac, ad);
        determinant_bound = bound(ab, ac, ad);
        numerators = {{triple(ap, ac, ad), triple(ab, ap, ad),
                       triple(ab, ac, ap)}};
        numerator_bounds = {{bound(ap, ac, ad), bound(ab, ap, ad),
                             bound(ab, ac, ap)}};
    } else if (dimension == 2) {
        const auto& ac = differences[1];
        std::array<Real, 3> normal{};
        std::array<Real, 3> normal_bounds{};
        for (std::size_t k = 0u; k < 3u; ++k) {
            normal[k] = cross_component(ab, ac, k);
            normal_bounds[k] = cross_component_bound(ab, ac, k);
        }
        const std::size_t k = certain_dominant(normal, normal_bounds);
        if (k == 3u) {
            return result;
        }
        zero_distance = ab[k] == Real{0.0} && ac[k] == Real{0.0} &&
                        ap[k] == Real{0.0};
        determinant = normal[k];
        determinant_bound = normal_bounds[k];
        numerators = {{cross_component(ap, ac, k),
                       cross_component(ab, ap, k), Real{0.0}}};
        numerator_bounds = {{cross_component_bound(ap, ac, k),
                             cross_component_bound(ab, ap, k), Real{0.0}}};
    } else {
        std::array<Real, 3> bounds{};
        for (std::size_t k = 0u; k < 3u; ++k) {
            bounds[k] = error_bound(std::abs(ab[k]));
        }
        const std::size_t k = certain_dominant(ab, bounds);
        if (k == 3u) {
            return result;
        }
        determinant = ab[k];
        determinant_bound = bounds[k];
        numerators = {{ap[k], Real{0.0}, Real{0.0}}};
        numerator_bounds = {{error_bound(std::abs(ap[k])), Real{0.0},
                             Real{0.0}}};
    }
    if (!std::isfinite(determinant) || !std::isfinite(determinant_bound) ||
        !(std::abs(determinant) >= Real{4.0} * determinant_bound)) {
        return result;
    }
    auto& coordinate = result.coordinates;
    auto& radius = result.radii;
    coordinate[0] = Real{1.0};
    Real magnitudes = Real{1.0};
    for (std::size_t i = 0u; i < edges; ++i) {
        coordinate[i + 1u] = numerators[i] / determinant;
        radius[i + 1u] =
            Real{2.0} *
                (numerator_bounds[i] +
                 std::abs(coordinate[i + 1u]) * determinant_bound) /
                std::abs(determinant) +
            Real{4.0} * u * std::abs(coordinate[i + 1u]);
        coordinate[0] -= coordinate[i + 1u];
        radius[0] += radius[i + 1u];
        magnitudes += std::abs(coordinate[i + 1u]);
    }
    radius[0] += Real{8.0} * u * magnitudes;
    const Real below = -(coordinate_tolerance + Real{4.0} * u);
    const Real above = Real{1.0} + coordinate_tolerance + Real{8.0} * u;
    for (std::size_t i = 0u; i <= edges; ++i) {
        if (!std::isfinite(coordinate[i]) || !std::isfinite(radius[i])) {
            return result;
        }
    }
    for (std::size_t i = 0u; i <= edges; ++i) {
        if (coordinate[i] + Real{4.0} * radius[i] < below ||
            coordinate[i] - Real{4.0} * radius[i] > above) {
            result.verdict = ContainmentVerdict::Outside;
            return result;
        }
    }
    if (!zero_distance) {
        return result;
    }
    const Real inside_below = -(coordinate_tolerance / Real{2.0});
    const Real inside_above = Real{1.0} + coordinate_tolerance / Real{2.0};
    for (std::size_t i = 0u; i <= edges; ++i) {
        if (!(coordinate[i] - Real{4.0} * radius[i] >= inside_below) ||
            !(coordinate[i] + Real{4.0} * radius[i] <= inside_above)) {
            return result;
        }
    }
    result.verdict = ContainmentVerdict::Inside;
    return result;
}

[[nodiscard]] bool simplexCertainlyRejectsPoint(
    const std::array<std::array<Real, 3>, 4>& vertices,
    int dimension,
    const std::array<Real, 3>& point,
    Real coordinate_tolerance) noexcept
{
    return doubleSimplexContainment(vertices, dimension, point,
                                    coordinate_tolerance)
               .verdict == ContainmentVerdict::Outside;
}

[[nodiscard]] Real containmentCoordinateTolerance(Real tolerance) noexcept
{
    return std::max(tolerance,
                    Real{128.0} * std::numeric_limits<Real>::epsilon());
}

// The extended-precision containment solve of
// representedSimplexCoordinates(), without its double-precision filter;
// `allow_shortcuts` = false (tests only) disables the zero-distance shortcut
// below.
[[nodiscard]] bool extendedSimplexCoordinates(
    const CutInterfaceReferenceSimplex& simplex,
    const std::array<Real, 3>& point,
    int ambient_dimension,
    Real tolerance,
    std::array<Real, 4>& coordinates,
    bool allow_shortcuts) noexcept
{
    if (simplex.vertex_count !=
        static_cast<std::uint8_t>(ambient_dimension + 1)) {
        return false;
    }
    // A source quadrature point is formed from these same vertices.  Recover
    // coordinates on a dominant projection and keep the solve wide so a thin
    // simplex does not square its geometric condition number during the
    // independent containment certificate.
    using Wide = long double;
    using WidePoint = std::array<Wide, 3>;
    const auto widen = [](const std::array<Real, 3>& value) {
        return WidePoint{{static_cast<Wide>(value[0]),
                          static_cast<Wide>(value[1]),
                          static_cast<Wide>(value[2])}};
    };
    const auto subtract_wide = [](const WidePoint& lhs,
                                  const WidePoint& rhs) {
        return WidePoint{{lhs[0] - rhs[0],
                          lhs[1] - rhs[1],
                          lhs[2] - rhs[2]}};
    };
    const auto dot_wide = [](const WidePoint& lhs, const WidePoint& rhs) {
        return lhs[0] * rhs[0] + lhs[1] * rhs[1] +
               lhs[2] * rhs[2];
    };
    const auto cross_wide = [](const WidePoint& lhs,
                               const WidePoint& rhs) {
        return WidePoint{{lhs[1] * rhs[2] - lhs[2] * rhs[1],
                          lhs[2] * rhs[0] - lhs[0] * rhs[2],
                          lhs[0] * rhs[1] - lhs[1] * rhs[0]}};
    };
    const auto norm_wide = [&](const WidePoint& value) {
        return std::sqrt(std::max(Wide{0.0}, dot_wide(value, value)));
    };
    const auto scaled_wide = [](const WidePoint& value, Wide factor) {
        return WidePoint{{factor * value[0],
                          factor * value[1],
                          factor * value[2]}};
    };
    const auto a = widen(simplex.vertices[0]);
    const auto ab = subtract_wide(widen(simplex.vertices[1]), a);
    const auto ap = subtract_wide(widen(point), a);
    const Wide coordinate_tolerance = static_cast<Wide>(std::max(
        tolerance,
        Real{128.0} * std::numeric_limits<Real>::epsilon()));
    std::array<Wide, 4> wide_coordinates{{Wide{0.0},
                                          Wide{0.0},
                                          Wide{0.0},
                                          Wide{0.0}}};
    if (ambient_dimension == 1) {
        std::size_t dominant = 0u;
        for (std::size_t component = 1u; component < 3u; ++component) {
            if (std::abs(ab[component]) > std::abs(ab[dominant])) {
                dominant = component;
            }
        }
        const Wide denominator = ab[dominant];
        if (!(std::abs(denominator) > Wide{0.0}) ||
            !std::isfinite(denominator)) {
            return false;
        }
        const Wide t = ap[dominant] / denominator;
        const auto residual =
            subtract_wide(ap, scaled_wide(ab, t));
        // A zero residual (the point on the segment's line) has norm zero,
        // which does not exceed the tolerance, so the norms are taken only
        // for a nonzero residual.  A NaN residual is not zero and takes the
        // comparison, as before.
        const bool on_line = residual[0] == Wide{0.0} &&
                             residual[1] == Wide{0.0} &&
                             residual[2] == Wide{0.0};
        if ((!on_line || !allow_shortcuts) &&
            norm_wide(residual) >
                coordinate_tolerance * std::max(Wide{1.0}, norm_wide(ab))) {
            return false;
        }
        wide_coordinates =
            {{Wide{1.0} - t, t, Wide{0.0}, Wide{0.0}}};
    } else if (ambient_dimension == 2) {
        const auto ac = subtract_wide(widen(simplex.vertices[2]), a);
        const auto normal = cross_wide(ab, ac);
        std::size_t dominant = 0u;
        for (std::size_t component = 1u; component < 3u; ++component) {
            if (std::abs(normal[component]) >
                std::abs(normal[dominant])) {
                dominant = component;
            }
        }
        const Wide denominator = normal[dominant];
        if (!(std::abs(denominator) > Wide{0.0}) ||
            !std::isfinite(denominator)) {
            return false;
        }
        const auto projected_cross = [dominant](const WidePoint& lhs,
                                                const WidePoint& rhs) {
            if (dominant == 0u) {
                return lhs[1] * rhs[2] - lhs[2] * rhs[1];
            }
            if (dominant == 1u) {
                return lhs[2] * rhs[0] - lhs[0] * rhs[2];
            }
            return lhs[0] * rhs[1] - lhs[1] * rhs[0];
        };
        const Wide b = projected_cross(ap, ac) / denominator;
        const Wide c = projected_cross(ab, ap) / denominator;
        // A point in the triangle's plane (every point of a problem posed in
        // a coordinate plane) has a zero offset.  Its distance is then zero,
        // or NaN where the norm of the normal underflows, and neither exceeds
        // the tolerance, so the norms are taken only off the plane.  A NaN
        // offset is not zero and takes the comparison, as before.
        const Wide offset = dot_wide(normal, ap);
        if (offset != Wide{0.0} || !allow_shortcuts) {
            const Wide distance_from_plane =
                std::abs(offset) / norm_wide(normal);
            if (distance_from_plane >
                coordinate_tolerance *
                    std::max({Wide{1.0}, norm_wide(ab), norm_wide(ac)})) {
                return false;
            }
        }
        wide_coordinates =
            {{Wide{1.0} - b - c, b, c, Wide{0.0}}};
    } else if (ambient_dimension == 3) {
        const auto ac = subtract_wide(widen(simplex.vertices[2]), a);
        const auto ad = subtract_wide(widen(simplex.vertices[3]), a);
        const Wide denominator = dot_wide(ab, cross_wide(ac, ad));
        if (!(std::abs(denominator) > Wide{0.0}) ||
            !std::isfinite(denominator)) {
            return false;
        }
        const Wide b = dot_wide(ap, cross_wide(ac, ad)) / denominator;
        const Wide c = dot_wide(ab, cross_wide(ap, ad)) / denominator;
        const Wide d = dot_wide(ab, cross_wide(ac, ap)) / denominator;
        wide_coordinates = {{Wide{1.0} - b - c - d, b, c, d}};
    } else {
        return false;
    }
    coordinates = {{Real{0.0}, Real{0.0}, Real{0.0}, Real{0.0}}};
    for (std::size_t i = 0u; i < simplex.vertex_count; ++i) {
        if (!std::isfinite(wide_coordinates[i]) ||
            wide_coordinates[i] < -coordinate_tolerance ||
            wide_coordinates[i] > Wide{1.0} + coordinate_tolerance) {
            return false;
        }
        coordinates[i] = static_cast<Real>(wide_coordinates[i]);
        if (!std::isfinite(coordinates[i])) {
            return false;
        }
    }
    return true;
}

// `allow_shortcuts` = false is for tests only: it disables the
// double-precision filter and the zero-distance shortcut, so that a test can
// show the certificate is the same with them.
[[nodiscard]] bool representedSimplexCoordinates(
    const CutInterfaceReferenceSimplex& simplex,
    const std::array<Real, 3>& point,
    int ambient_dimension,
    Real tolerance,
    std::array<Real, 4>& coordinates,
    bool allow_shortcuts = true) noexcept
{
    if (simplex.vertex_count !=
        static_cast<std::uint8_t>(ambient_dimension + 1)) {
        return false;
    }
    // Most (point, subcell) pairs of a containment search are far from
    // containment; reject those without the extended-precision solve (on
    // arm64 long double is software binary128).
    if (allow_shortcuts &&
        simplexCertainlyRejectsPoint(simplex.vertices,
                                     ambient_dimension,
                                     point,
                                     containmentCoordinateTolerance(tolerance))) {
        return false;
    }
    return extendedSimplexCoordinates(simplex, point, ambient_dimension,
                                      tolerance, coordinates, allow_shortcuts);
}

// Which side of the sign tolerance the represented value of a point lies
// on, decided from the double-precision coordinates of an Inside verdict.
// The extended-precision path rounds its coordinates W to doubles c and sums
// rho = sum c_i v_i in double, in vertex order; the filter sums
// rho_D = sum w_i v_i the same way.  With |W - w| <= r and |c - W| <= u|W|,
// |c_i - w_i| <= r_i + u(|w_i| + r_i), and each sum of at most four products
// rounds at most four times, so
//   |rho - rho_D| <= sum |v_i| (r_i (1 + 6u) + 10u |w_i|) + 4 denorm_min
//                 <= R = sum |v_i| (2 r_i + 16u |w_i|) + 8 denorm_min,
// the absolute term covering products in the subnormal range.  rho_D +- 2R
// against the tolerance then decides rho's comparison: R >= 16u |rho_D|
// absorbs the rounding of R and of the comparison.  Non-finite values, or a
// tolerance band within 2R of rho_D, leave the decision to the
// extended-precision path.
enum class RepresentedSide : std::uint8_t { Undecided, Allowed, Wrong };

[[nodiscard]] RepresentedSide certainRepresentedSide(
    const DoubleSimplexContainment& containment,
    const CutInterfaceReferenceSimplex& subcell,
    geometry::CutIntegrationSide side,
    Real sign_tolerance) noexcept
{
    constexpr Real u = std::numeric_limits<Real>::epsilon() / Real{2};
    constexpr Real tiny = std::numeric_limits<Real>::denorm_min();
    Real value{0.0};
    Real bound{0.0};
    for (std::size_t i = 0u; i < subcell.vertex_count; ++i) {
        const Real vertex_value = subcell.represented_signed_values[i];
        if (!std::isfinite(vertex_value)) {
            return RepresentedSide::Undecided;
        }
        value += containment.coordinates[i] * vertex_value;
        bound += std::abs(vertex_value) *
                 (Real{2.0} * containment.radii[i] +
                  Real{16.0} * u * std::abs(containment.coordinates[i]));
    }
    bound += Real{8.0} * tiny;
    if (!std::isfinite(value) || !std::isfinite(bound) ||
        !std::isfinite(sign_tolerance)) {
        return RepresentedSide::Undecided;
    }
    const Real lower = value - Real{2.0} * bound;
    const Real upper = value + Real{2.0} * bound;
    if (side == geometry::CutIntegrationSide::Negative) {
        // The extended path finds the wrong side when rho > tolerance.
        if (upper <= sign_tolerance) {
            return RepresentedSide::Allowed;
        }
        if (lower > sign_tolerance) {
            return RepresentedSide::Wrong;
        }
        return RepresentedSide::Undecided;
    }
    if (side != geometry::CutIntegrationSide::Positive) {
        return RepresentedSide::Allowed;
    }
    // Positive side: wrong when rho < -tolerance.
    if (lower >= -sign_tolerance) {
        return RepresentedSide::Allowed;
    }
    if (upper < -sign_tolerance) {
        return RepresentedSide::Wrong;
    }
    return RepresentedSide::Undecided;
}

// The order of the pinned triangle rule that a decomposition with producer
// determinants (CutInterfaceReferenceSimplex::reference_jacobian) emits once
// per subcell, in decomposition order.
[[nodiscard]] int affineTriangleFanRuleOrder(
    const geometry::CutQuadratureRule& rule) noexcept
{
    return std::max(1, rule.provenance.requested_quadrature_order);
}

// `allow_shortcuts` = false is for tests only (as for
// representedSimplexCoordinates()): every subcell then takes the
// extended-precision solve.
[[nodiscard]] bool certifyRepresentedVolumePhase(
    std::span<const CutInterfaceReferenceSimplex> subcells,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension,
    Real tolerance,
    bool allow_shortcuts = true)
{
    const bool has_signed_values = std::any_of(
        subcells.begin(), subcells.end(), [](const auto& subcell) {
            return subcell.has_represented_signed_values;
        });
    const bool has_unsigned_values = std::any_of(
        subcells.begin(), subcells.end(), [](const auto& subcell) {
            return !subcell.has_represented_signed_values;
        });
    if (has_signed_values && has_unsigned_values) {
        throw std::invalid_argument(
            "volume source decomposition has inconsistent represented phase data");
    }
    if (!has_signed_values) {
        return false;
    }
    const Real sign_tolerance = std::max(
        Real{128.0} * tolerance,
        Real{512.0} * std::numeric_limits<Real>::epsilon());
    const Real containment_tolerance = Real{64.0} * tolerance;
    const Real coordinate_tolerance =
        containmentCoordinateTolerance(containment_tolerance);
    const auto vertex_count = static_cast<std::uint8_t>(ambient_dimension + 1);
    const auto wrong_side_of = [&rule, sign_tolerance](Real represented_value) {
        return (rule.side == geometry::CutIntegrationSide::Negative &&
                represented_value > sign_tolerance) ||
               (rule.side == geometry::CutIntegrationSide::Positive &&
                represented_value < -sign_tolerance);
    };
    // A decomposition with producer determinants emits one pinned triangle
    // rule per subcell, in decomposition order, and the rounded vertices of a
    // subcell can coincide.  Block k of the points then belongs to subcell k,
    // and each point's barycentric weights are those of its pinned rule point,
    // so no point is searched for.  The affine triangle fan certificate made
    // before this one has checked every block against its subcell.
    const bool pinned_blocks = std::any_of(
        subcells.begin(), subcells.end(), [](const auto& subcell) {
            return subcell.reference_jacobian.has_value();
        });
    std::shared_ptr<const quadrature::QuadratureRule> pinned_rule;
    if (pinned_blocks) {
        pinned_rule = quadrature::QuadratureFactory::create_pinned(
            ElementType::Triangle3, affineTriangleFanRuleOrder(rule));
        if (ambient_dimension != 2 ||
            rule.points.size() != subcells.size() * pinned_rule->num_points()) {
            throw std::invalid_argument(
                "affine triangle polynomial-moment certificate has an incomplete quadrature block");
        }
    }
    for (std::size_t q = 0u; q < rule.points.size(); ++q) {
        const auto& point = rule.points[q];
        const auto& coordinate =
            rule.frame == geometry::CutGeometryFrame::Reference
                ? point.point
                : point.parent_coordinate;
        bool found = false;
        bool wrong_side = false;
        if (pinned_rule) {
            const auto block = pinned_rule->num_points();
            const auto& subcell = subcells[q / block];
            const auto xi = pinned_rule->point(q % block);
            const std::array<Real, 3> barycentric{
                {Real{1.0} - xi[0] - xi[1], xi[0], xi[1]}};
            Real represented_value{0.0};
            for (std::size_t i = 0u; i < barycentric.size(); ++i) {
                represented_value +=
                    barycentric[i] * subcell.represented_signed_values[i];
            }
            wrong_side = wrong_side_of(represented_value);
            found = true;
        } else {
            for (const auto& subcell : subcells) {
                if (subcell.vertex_count != vertex_count) {
                    continue;
                }
                // The first subcell, in order, that contains the point
                // decides.  The double-precision filter skips a subcell that
                // certainly does not, and decides a subcell that certainly
                // does when it also decides the side; any doubt takes the
                // extended-precision solve.
                if (allow_shortcuts) {
                    const auto filtered = doubleSimplexContainment(
                        subcell.vertices, ambient_dimension, coordinate,
                        coordinate_tolerance);
                    if (filtered.verdict == ContainmentVerdict::Outside) {
                        continue;
                    }
                    if (filtered.verdict == ContainmentVerdict::Inside) {
                        const auto decided = certainRepresentedSide(
                            filtered, subcell, rule.side, sign_tolerance);
                        if (decided != RepresentedSide::Undecided) {
                            found = true;
                            wrong_side = decided == RepresentedSide::Wrong;
                            break;
                        }
                    }
                }
                std::array<Real, 4> barycentric{};
                if (!extendedSimplexCoordinates(subcell,
                                                coordinate,
                                                ambient_dimension,
                                                containment_tolerance,
                                                barycentric,
                                                allow_shortcuts)) {
                    continue;
                }
                Real represented_value{0.0};
                for (std::size_t i = 0u; i < subcell.vertex_count; ++i) {
                    represented_value +=
                        barycentric[i] * subcell.represented_signed_values[i];
                }
                wrong_side = wrong_side_of(represented_value);
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::invalid_argument(
                "volume quadrature point lies outside its authoritative "
                "source decomposition for parent " +
                std::to_string(rule.provenance.parent_entity) +
                " on side " +
                (rule.side == geometry::CutIntegrationSide::Negative
                     ? "negative"
                     : "positive") +
                " at (" + std::to_string(coordinate[0]) + ", " +
                std::to_string(coordinate[1]) + ", " +
                std::to_string(coordinate[2]) + ")");
        }
        if (wrong_side) {
            throw std::invalid_argument(
                "volume quadrature point has the wrong represented source phase");
        }
    }
    return true;
}

[[nodiscard]] std::vector<MomentCertificateSample>
piecewiseAffineMomentSamples(
    std::span<const std::array<Real, 3>> vertices,
    int geometric_dimension,
    int polynomial_order)
{
    std::vector<MomentCertificateSample> samples;
    if (geometric_dimension == 0) {
        if (vertices.size() != 1u) {
            throw std::invalid_argument(
                "point moment certificate requires exactly one authoritative vertex");
        }
        samples.push_back({.point = vertices.front(), .weight = Real{1.0}});
        return samples;
    }
    if (geometric_dimension == 1) {
        if (vertices.size() < 2u) {
            throw std::invalid_argument(
                "line moment certificate requires authoritative endpoints");
        }
        const auto quadrature = quadrature::QuadratureFactory::create_pinned(
            ElementType::Line2, polynomial_order);
        samples.reserve((vertices.size() - 1u) * quadrature->num_points());
        for (std::size_t segment = 0; segment + 1u < vertices.size();
             ++segment) {
            const auto& a = vertices[segment];
            const auto& b = vertices[segment + 1u];
            const Real length = norm(subtractPoint(b, a));
            if (!(length > Real{0.0}) || !std::isfinite(length)) {
                throw std::invalid_argument(
                    "line moment certificate has a degenerate authoritative segment");
            }
            for (std::size_t q = 0; q < quadrature->num_points(); ++q) {
                const Real coordinate = quadrature->point(q)[0];
                const Real t = Real{0.5} * (coordinate + Real{1.0});
                samples.push_back(MomentCertificateSample{
                    .point = {{
                        (Real{1.0} - t) * a[0] + t * b[0],
                        (Real{1.0} - t) * a[1] + t * b[1],
                        (Real{1.0} - t) * a[2] + t * b[2],
                    }},
                    .weight = Real{0.5} * length * quadrature->weight(q)});
            }
        }
        return samples;
    }
    if (geometric_dimension == 2) {
        if (vertices.size() < 3u) {
            throw std::invalid_argument(
                "surface moment certificate requires an authoritative polygon");
        }
        const auto quadrature = quadrature::QuadratureFactory::create_pinned(
            ElementType::Triangle3, polynomial_order);
        samples.reserve((vertices.size() - 2u) * quadrature->num_points());
        const auto& a = vertices.front();
        for (std::size_t triangle = 1u; triangle + 1u < vertices.size();
             ++triangle) {
            const auto& b = vertices[triangle];
            const auto& c = vertices[triangle + 1u];
            const auto ab = subtractPoint(b, a);
            const auto ac = subtractPoint(c, a);
            const Real jacobian = norm(crossPoint(ab, ac));
            if (!(jacobian > Real{0.0}) || !std::isfinite(jacobian)) {
                throw std::invalid_argument(
                    "surface moment certificate has a degenerate authoritative triangle");
            }
            for (std::size_t q = 0; q < quadrature->num_points(); ++q) {
                const auto point = quadrature->point(q);
                samples.push_back(MomentCertificateSample{
                    .point = {{a[0] + point[0] * ab[0] + point[1] * ac[0],
                               a[1] + point[0] * ab[1] + point[1] * ac[1],
                               a[2] + point[0] * ab[2] + point[1] * ac[2]}},
                    .weight = jacobian * quadrature->weight(q)});
            }
        }
        return samples;
    }
    throw std::invalid_argument(
        "piecewise-affine moment certification supports codimension-zero parent rules and geometric dimensions zero through two");
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makePiecewiseAffineMomentCertificate(
    std::span<const std::array<Real, 3>> vertices,
    int geometric_dimension,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension)
{
    auto samples = piecewiseAffineMomentSamples(
        vertices, geometric_dimension, rule.exact_polynomial_order);
    if (geometric_dimension == 0) {
        samples.front().weight = rule.measure;
    }
    return makeMomentCertificateFromSamples(
        samples,
        ambient_dimension,
        rule.exact_polynomial_order,
        LevelSetGeometryMomentCertificateSource::PiecewiseAffineGeometry);
}

[[nodiscard]] std::vector<MomentCertificateSample>
referenceSubcellMomentSamples(
    std::span<const CutInterfaceReferenceSimplex> subcells,
    int ambient_dimension,
    int polynomial_order,
    std::vector<Real>* triangle_jacobians = nullptr)
{
    if (ambient_dimension < 1 || ambient_dimension > 3 || subcells.empty()) {
        throw std::invalid_argument(
            "volume moment certificate requires a nonempty reference-simplex decomposition");
    }
    std::vector<MomentCertificateSample> samples;
    for (const auto& subcell : subcells) {
        const auto expected_vertex_count =
            static_cast<std::uint8_t>(ambient_dimension + 1);
        if (subcell.vertex_count != expected_vertex_count ||
            !std::isfinite(subcell.measure_scale) ||
            !(subcell.measure_scale > Real{0.0})) {
            throw std::invalid_argument(
                "volume moment certificate has an invalid reference simplex");
        }
        if (subcell.has_represented_signed_values) {
            for (std::size_t i = 0u; i < subcell.vertex_count; ++i) {
                if (!std::isfinite(subcell.represented_signed_values[i])) {
                    throw std::invalid_argument(
                        "volume moment certificate has non-finite represented phase data");
                }
            }
        }
        const ElementType element_type =
            ambient_dimension == 1
                ? ElementType::Line2
                : (ambient_dimension == 2 ? ElementType::Triangle3
                                          : ElementType::Tetra4);
        const auto quadrature = quadrature::QuadratureFactory::create_pinned(
            element_type, polynomial_order);
        const auto& a = subcell.vertices[0];
        const auto ab = subtractPoint(subcell.vertices[1], a);
        const auto ac = ambient_dimension >= 2
                            ? subtractPoint(subcell.vertices[2], a)
                            : std::array<Real, 3>{{0.0, 0.0, 0.0}};
        const auto ad = ambient_dimension == 3
                            ? subtractPoint(subcell.vertices[3], a)
                            : std::array<Real, 3>{{0.0, 0.0, 0.0}};
        if (triangle_jacobians &&
            (ambient_dimension != 2 || !finitePoint(a) ||
             !finitePoint(subcell.vertices[1]) || !finitePoint(subcell.vertices[2]))) {
            throw std::invalid_argument("invalid affine triangle polynomial-moment certificate geometry");
        }
        const Real jacobian = subcell.reference_jacobian ? *subcell.reference_jacobian :
            ambient_dimension == 1
                ? Real{0.5} * norm(ab)
                : (ambient_dimension == 2
                       ? norm(crossPoint(ab, ac))
                       : std::abs(ab[0] * (ac[1] * ad[2] - ac[2] * ad[1]) -
                                  ab[1] * (ac[0] * ad[2] - ac[2] * ad[0]) +
                                  ab[2] * (ac[0] * ad[1] - ac[1] * ad[0])));
        if (!(jacobian > Real{0.0}) || !std::isfinite(jacobian)) {
            throw std::invalid_argument(
                "volume moment certificate has a degenerate reference simplex");
        }
        if (triangle_jacobians) triangle_jacobians->push_back(jacobian);
        samples.reserve(samples.size() + quadrature->num_points());
        for (std::size_t q = 0; q < quadrature->num_points(); ++q) {
            const auto coordinate = quadrature->point(q);
            std::array<Real, 3> point{};
            if (ambient_dimension == 1) {
                const Real t = Real{0.5} * (coordinate[0] + Real{1.0});
                point = {{a[0] + t * ab[0],
                          a[1] + t * ab[1],
                          a[2] + t * ab[2]}};
            } else {
                point = {{a[0] + coordinate[0] * ab[0] +
                                     coordinate[1] * ac[0],
                          a[1] + coordinate[0] * ab[1] +
                                     coordinate[1] * ac[1],
                          a[2] + coordinate[0] * ab[2] +
                                     coordinate[1] * ac[2]}};
                if (ambient_dimension == 3) {
                    point[0] += coordinate[2] * ad[0];
                    point[1] += coordinate[2] * ad[1];
                    point[2] += coordinate[2] * ad[2];
                }
            }
            samples.push_back(MomentCertificateSample{
                .point = point,
                .weight = triangle_jacobians ? quadrature->weight(q) :
                          quadrature->weight(q) * jacobian * subcell.measure_scale});
        }
    }
    return samples;
}

// The producer supplies a geometric determinant and consecutive pinned-rule
// samples for each affine triangle. Check each triangle at its own scale before
// summing it into a region that can be many orders of magnitude larger.
[[nodiscard]] LevelSetGeometryMomentCertificate makeAffineTriangleFanMomentCertificate(
    std::span<const CutInterfaceReferenceSimplex> subcells, const geometry::CutQuadratureRule& rule,
    int dimension, Real tolerance)
{
    using Wide = long double;
    std::vector<Real> jacobians;
    jacobians.reserve(subcells.size());
    const auto samples = referenceSubcellMomentSamples(subcells, dimension,
        affineTriangleFanRuleOrder(rule), &jacobians);
    if (samples.size() != rule.points.size())
        throw std::invalid_argument("affine triangle polynomial-moment certificate has an incomplete quadrature block");
    const auto points_per_triangle = samples.size() / subcells.size();
    const Wide relative_tolerance = tolerance + 4096.L * std::numeric_limits<Real>::epsilon();
    LevelSetGeometryMomentCertificate certificate;
    certificate.ambient_dimension = dimension;
    certificate.polynomial_order = rule.exact_polynomial_order;
    certificate.source = LevelSetGeometryMomentCertificateSource::PiecewiseAffineGeometry;
    std::vector<std::array<int, 3>> untabulated;
    for (const auto& powers : monomialExponents(dimension, certificate.polynomial_order, untabulated)) {
        Wide total = 0;
        for (std::size_t i = 0; i < subcells.size(); ++i) {
            const auto& triangle = subcells[i];
            const Real jacobian = jacobians[i];
            const Wide scale = static_cast<Wide>(jacobian) * triangle.measure_scale;
            Wide geometric = 0, expected = 0, observed = 0;
            for (std::size_t j = 0; j < points_per_triangle; ++j) {
                const auto q = i * points_per_triangle + j;
                const auto& reference = samples[q];
                const auto& emitted = rule.points[q];
                const Real monomial = evaluateMonomial(reference.point, powers);
                geometric += static_cast<Wide>(reference.weight) * monomial;
                // Binary64 subnormal weights can incur appreciable relative
                // rounding. Predict their representation from the geometry.
                const Real representable_weight = jacobian * reference.weight * triangle.measure_scale;
                expected += (static_cast<Wide>(representable_weight) / scale) * monomial;
                observed += (static_cast<Wide>(emitted.weight) / scale) * evaluateMonomial(emitted.point, powers);
            }
            if (!(std::abs(observed - expected) <= relative_tolerance / 2)) {
                std::ostringstream error;
                error.precision(std::numeric_limits<Real>::max_digits10);
                error << "affine triangle quadrature fails its polynomial-moment certificate on parent "
                      << rule.provenance.parent_entity << ", subcell " << i << ", powers (" << powers[0] << ","
                      << powers[1] << "), normalized actual=" << observed << ", expected=" << expected
                      << ", tolerance=" << relative_tolerance / 2;
                throw std::invalid_argument(error.str());
            }
            total += scale * geometric;
        }
        certificate.moments.push_back({powers, static_cast<Real>(total)});
        if (powers == std::array{0, 0, 0}) {
            // The published region area and each determinant were rounded
            // independently. A subnormal determinant contributes at most a
            // quarter binary64 quantum to its triangle area.
            const Wide rounding = (.5L + .25L * subcells.size()) * std::numeric_limits<Real>::denorm_min();
            if (!(std::abs(static_cast<Wide>(rule.measure) - total) <= relative_tolerance * total + rounding))
                throw std::invalid_argument("affine triangle region measure fails its polynomial-moment certificate");
        }
    }
    return certificate;
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeReferenceSubcellMomentCertificate(
    std::span<const CutInterfaceReferenceSimplex> subcells,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension,
    Real tolerance)
{
    const bool supplied_jacobians = std::any_of(subcells.begin(), subcells.end(),
        [](const auto& simplex) { return simplex.reference_jacobian.has_value(); });
    auto certificate = supplied_jacobians
        ? makeAffineTriangleFanMomentCertificate(subcells, rule, ambient_dimension, tolerance)
        : makeMomentCertificateFromSamples(
            referenceSubcellMomentSamples(subcells, ambient_dimension, rule.exact_polynomial_order),
            ambient_dimension, rule.exact_polynomial_order,
            LevelSetGeometryMomentCertificateSource::PiecewiseAffineGeometry);
    certificate.phase_sign_certified = certifyRepresentedVolumePhase(
        subcells, rule, ambient_dimension, tolerance);
    return certificate;
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeBackendReferenceMomentCertificate(
    std::span<const CutInterfaceQuadraturePoint> points,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension)
{
    std::vector<MomentCertificateSample> samples;
    samples.reserve(points.size());
    for (const auto& point : points) {
        samples.push_back(MomentCertificateSample{
            .point = rule.frame == geometry::CutGeometryFrame::Reference
                         ? point.point
                         : point.parent_coordinate,
            .weight = point.weight});
    }
    return makeMomentCertificateFromSamples(
        samples,
        ambient_dimension,
        rule.exact_polynomial_order,
        LevelSetGeometryMomentCertificateSource::BackendReferenceQuadrature);
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeParentCellMomentCertificate(const assembly::IMeshAccess& mesh,
                                const geometry::CutQuadratureRule& rule)
{
    const auto parent =
        static_cast<GlobalIndex>(rule.provenance.parent_entity);
    if (parent < 0 || parent >= mesh.numCells()) {
        throw std::invalid_argument(
            "parent-cell moment certificate has an invalid local cell");
    }
    const auto quadrature = quadrature::QuadratureFactory::create_pinned(
        mesh.getCellType(parent), rule.exact_polynomial_order);
    std::vector<MomentCertificateSample> samples;
    samples.reserve(quadrature->num_points());
    for (std::size_t q = 0; q < quadrature->num_points(); ++q) {
        const auto point = quadrature->point(q);
        samples.push_back(MomentCertificateSample{
            .point = {{point[0], point[1], point[2]}},
            .weight = quadrature->weight(q)});
    }
    return makeMomentCertificateFromSamples(
        samples,
        mesh.dimension(),
        rule.exact_polynomial_order,
        LevelSetGeometryMomentCertificateSource::ParentReferenceCell);
}

void requireUniqueAuthoritativeSourceIds(
    const LevelSetInterfaceDomain& interface_domain)
{
    std::unordered_set<std::uint64_t> volume_source_ids;
    volume_source_ids.reserve(interface_domain.volumeRegions().size());
    for (const auto& region : interface_domain.volumeRegions()) {
        if (region.active() &&
            !volume_source_ids.insert(region.stable_id).second) {
            throw std::invalid_argument(
                "level-set snapshot has duplicate authoritative volume-region stable ids");
        }
    }

    std::unordered_set<std::uint64_t> interface_source_ids;
    interface_source_ids.reserve(interface_domain.fragments().size());
    for (const auto& fragment : interface_domain.fragments()) {
        if (fragment.active() &&
            !interface_source_ids.insert(fragment.stable_id).second) {
            throw std::invalid_argument(
                "level-set snapshot has duplicate authoritative interface-fragment stable ids");
        }
    }
}

// A carried interface may enclose a complete Triangle3 or divide one
// aligned face into several traces. Check each trace against the parent
// directly, since the three corner values can all vanish in this case.
bool onOutwardPlanarMaterialFacet(const CutInterfaceFragment& fragment)
{
    if (fragment.kind != CutInterfaceFragmentKind::Segment || fragment.vertices.size() != 2 ||
        fragment.degeneracy != CutInterfaceDegeneracy::EdgeTouch ||
        fragment.negative_volume_fraction != Real{1} || fragment.positive_volume_fraction != Real{0}) {
        return false;
    }
    const auto& a = fragment.vertices[0].parent_coordinate;
    const auto& b = fragment.vertices[1].parent_coordinate;
    const auto& n = fragment.normal;
    return (a[0] == 0 && b[0] == 0 && n[0] < 0) ||
           (a[1] == 0 && b[1] == 0 && n[1] < 0) ||
           (a[0] + a[1] == 1 && b[0] + b[1] == 1 && n[0] + n[1] > 0);
}

void requireCompleteAuthoritativeCutFamilies(
    const LevelSetInterfaceDomain& interface_domain)
{
    struct ParentVolumeState {
        bool has_negative{false};
        bool has_positive{false};
        bool has_full_negative{false};
        bool has_full_positive{false};
        bool has_aligned_negative_fragment{false};
        bool has_aligned_positive_fragment{false};
        bool all_on_carried_facets{true};
        std::size_t negative_region_count{0u};
        std::size_t positive_region_count{0u};
        std::size_t fragment_count{0u};
        bool present{false};
    };

    // Active sources have a nonnegative parent cell: one state per local
    // cell, visited below in increasing cell order like an ordered map.
    MeshIndex max_parent = static_cast<MeshIndex>(-1);
    for (const auto& fragment : interface_domain.fragments()) {
        if (fragment.active()) {
            max_parent = std::max(max_parent, fragment.parent_cell);
        }
    }
    for (const auto& region : interface_domain.volumeRegions()) {
        if (region.active()) {
            max_parent = std::max(max_parent, region.parent_cell);
        }
    }
    std::vector<ParentVolumeState> volume_state_by_parent(
        static_cast<std::size_t>(max_parent + 1));
    const auto state_of = [&volume_state_by_parent](MeshIndex parent)
        -> ParentVolumeState& {
        auto& state = volume_state_by_parent[static_cast<std::size_t>(parent)];
        state.present = true;
        return state;
    };
    for (const auto& fragment : interface_domain.fragments()) {
        if (!fragment.active()) {
            continue;
        }
        if (fragment.interface_marker != interface_domain.marker()) {
            throw std::invalid_argument(
                "active authoritative level-set fragment has the wrong interface marker");
        }
        auto& state = state_of(fragment.parent_cell);
        ++state.fragment_count;
        state.all_on_carried_facets = state.all_on_carried_facets &&
            interface_domain.request().implicit_quadrature_backend == "PlanarMaterial" &&
            onOutwardPlanarMaterialFacet(fragment);
        const Real tolerance = interface_domain.request().tolerance;
        const Real coefficient_band =
            interface_domain.request()
                .resolvedCoefficientClassificationBand();
        const bool is_edge_aligned =
            fragment.degeneracy == CutInterfaceDegeneracy::EdgeTouch;
        state.has_aligned_negative_fragment =
            state.has_aligned_negative_fragment ||
            (is_edge_aligned &&
             fragment.min_level_set_value < -coefficient_band &&
             fragment.max_level_set_value <= coefficient_band &&
             std::abs(fragment.negative_volume_fraction - Real{1.0}) <=
                 tolerance &&
             std::abs(fragment.positive_volume_fraction) <= tolerance);
        state.has_aligned_positive_fragment =
            state.has_aligned_positive_fragment ||
            (is_edge_aligned &&
             fragment.max_level_set_value > coefficient_band &&
             fragment.min_level_set_value >= -coefficient_band &&
             std::abs(fragment.positive_volume_fraction - Real{1.0}) <=
                 tolerance &&
             std::abs(fragment.negative_volume_fraction) <= tolerance);
    }
    for (const auto& region : interface_domain.volumeRegions()) {
        if (!region.active()) {
            continue;
        }
        if (region.interface_marker != interface_domain.marker()) {
            throw std::invalid_argument(
                "active authoritative level-set volume region has the wrong interface marker");
        }
        auto& state = state_of(region.parent_cell);
        const Real measure_tolerance = std::max(
            interface_domain.request().tolerance,
            interface_domain.request().tolerance * region.parent_measure);
        const bool covers_parent =
            region.full_cell_equivalent &&
            std::abs(region.volume_fraction - Real{1.0}) <=
                interface_domain.request().tolerance &&
            std::abs(region.measure - region.parent_measure) <=
                measure_tolerance;
        if (region.side == geometry::CutIntegrationSide::Negative) {
            state.has_negative = true;
            state.has_full_negative =
                state.has_full_negative || covers_parent;
            ++state.negative_region_count;
        } else if (region.side ==
                   geometry::CutIntegrationSide::Positive) {
            state.has_positive = true;
            state.has_full_positive =
                state.has_full_positive || covers_parent;
            ++state.positive_region_count;
        }
    }

    const auto cut_cells = interface_domain.cutCells();
    const std::set<MeshIndex> cut_cell_set(cut_cells.begin(),
                                          cut_cells.end());
    for (const auto parent : cut_cells) {
        if (parent < static_cast<MeshIndex>(0) ||
            static_cast<std::size_t>(parent) >= volume_state_by_parent.size() ||
            !volume_state_by_parent[static_cast<std::size_t>(parent)].present) {
            throw std::invalid_argument(
                "authoritative level-set cut cell is missing an active negative or positive source volume region");
        }
        const auto& state =
            volume_state_by_parent[static_cast<std::size_t>(parent)];
        const bool has_complete_two_phase_family =
            state.has_negative && state.has_positive;
        const auto aligned_parent_side = interface_domain.request()
                                             .aligned_zero_interface_parent_side;
        const bool has_complete_aligned_negative_family =
            aligned_parent_side ==
                geometry::CutIntegrationSide::Negative &&
            state.has_negative && !state.has_positive &&
            state.has_full_negative && state.negative_region_count == 1u &&
            state.positive_region_count == 0u &&
            ((state.fragment_count == 1u && state.has_aligned_negative_fragment) ||
             (state.fragment_count > 0u && state.all_on_carried_facets));
        const bool has_complete_aligned_positive_family =
            aligned_parent_side ==
                geometry::CutIntegrationSide::Positive &&
            state.has_positive && !state.has_negative &&
            state.has_full_positive && state.positive_region_count == 1u &&
            state.negative_region_count == 0u &&
            state.fragment_count == 1u &&
            state.has_aligned_positive_fragment;
        if (!has_complete_two_phase_family &&
            !has_complete_aligned_negative_family &&
            !has_complete_aligned_positive_family) {
            throw std::invalid_argument(
                "authoritative level-set cut cell is missing an active "
                "negative or positive source volume region: parent=" +
                std::to_string(parent) +
                " negative_regions=" +
                std::to_string(state.negative_region_count) +
                " positive_regions=" +
                std::to_string(state.positive_region_count) +
                " fragments=" +
                std::to_string(state.fragment_count) +
                " full_negative=" +
                std::to_string(state.has_full_negative ? 1 : 0) +
                " full_positive=" +
                std::to_string(state.has_full_positive ? 1 : 0) +
                " aligned_negative=" +
                std::to_string(
                    state.has_aligned_negative_fragment ? 1 : 0) +
                " aligned_positive=" +
                std::to_string(
                    state.has_aligned_positive_fragment ? 1 : 0) +
                " selected_parent_side=" +
                std::to_string(static_cast<unsigned>(
                    aligned_parent_side)));
        }
    }

    for (std::size_t index = 0; index < volume_state_by_parent.size();
         ++index) {
        const auto& state = volume_state_by_parent[index];
        const auto parent = static_cast<MeshIndex>(index);
        if (state.present && state.has_negative && state.has_positive &&
            cut_cell_set.find(parent) == cut_cell_set.end()) {
            throw std::invalid_argument(
                "authoritative two-phase level-set volume family is missing its active interface source fragment");
        }
    }
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeVolumeRegionMomentCertificate(
    const CutInterfaceVolumeRegion& region,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension,
    Real tolerance)
{
    if (rule.full_cell_equivalent) {
        throw std::invalid_argument(
            "full-cell moment certificates require the parent reference element");
    }
    if (!region.boundary_moments.empty()) {
        if (rule.frame != geometry::CutGeometryFrame::Reference || !region.reference_subcells.empty()) {
            throw std::invalid_argument("curved volume boundary moments require one reference geometry");
        }
        LevelSetGeometryMomentCertificate certificate;
        certificate.polynomial_order = rule.exact_polynomial_order;
        certificate.ambient_dimension = ambient_dimension;
        certificate.source = LevelSetGeometryMomentCertificateSource::BackendReferenceQuadrature;
        certificate.moments.assign(region.boundary_moments.begin(), region.boundary_moments.end());
        return certificate;
    }
    if (rule.frame == geometry::CutGeometryFrame::Reference &&
        !region.reference_subcells.empty()) {
        return makeReferenceSubcellMomentCertificate(
            region.reference_subcells, rule, ambient_dimension, tolerance);
    }
    if (rule.frame == geometry::CutGeometryFrame::Reference &&
        rule.exact_polynomial_order <= 1) {
        const std::array<MomentCertificateSample, 1> samples{{
            MomentCertificateSample{
                .point = region.centroid,
                .weight = region.measure}}};
        return makeMomentCertificateFromSamples(
            samples,
            ambient_dimension,
            rule.exact_polynomial_order,
            LevelSetGeometryMomentCertificateSource::RegionMeasureCentroid);
    }
    throw std::invalid_argument(
        "level-set volume rule lacks independent source geometry for its polynomial-moment certificate");
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeInterfaceFragmentMomentCertificate(
    const CutInterfaceFragment& fragment,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension)
{
    if (fragment.moment_certificate_order >= rule.exact_polynomial_order &&
        !fragment.moment_certificate_points.empty()) {
        return makeBackendReferenceMomentCertificate(
            fragment.moment_certificate_points, rule, ambient_dimension);
    }
    if (rule.frame == geometry::CutGeometryFrame::Reference &&
        fragment.kind != CutInterfaceFragmentKind::CurvedPatch) {
        std::vector<std::array<Real, 3>> vertices;
        vertices.reserve(fragment.vertices.size());
        for (const auto& vertex : fragment.vertices) {
            vertices.push_back(vertex.parent_coordinate);
        }
        return makePiecewiseAffineMomentCertificate(
            vertices,
            std::max(0, ambient_dimension - 1),
            rule,
            ambient_dimension);
    }
    throw std::invalid_argument(
        "curved level-set interface rule lacks independent backend reference quadrature");
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeContactFragmentMomentCertificate(
    const GeneratedInterfaceBoundaryIntersectionFragment& fragment,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension)
{
    if (rule.frame == geometry::CutGeometryFrame::Reference &&
        !fragment.vertices.empty()) {
        return makePiecewiseAffineMomentCertificate(
            fragment.vertices,
            fragment.kind ==
                    GeneratedInterfaceBoundaryIntersectionKind::Point
                ? 0
                : 1,
            rule,
            ambient_dimension);
    }
    throw std::invalid_argument(
        "level-set contact rule lacks independent source geometry for its polynomial-moment certificate");
}

[[nodiscard]] LevelSetGeometryMomentCertificate
makeActiveBoundaryFragmentMomentCertificate(
    const GeneratedActiveBoundaryFragment& fragment,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension)
{
    if (rule.frame == geometry::CutGeometryFrame::Reference &&
        !fragment.vertices.empty()) {
        return makePiecewiseAffineMomentCertificate(
            fragment.vertices,
            std::max(0, ambient_dimension - 1),
            rule,
            ambient_dimension);
    }
    throw std::invalid_argument(
        "level-set active-boundary rule lacks independent source geometry for its polynomial-moment certificate");
}

void validateRuleMomentCertificate(
    const LevelSetGeometryRuleRecord& record,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy,
    LevelSetGeometryValidationLedger& ledger)
{
    const auto& rule = record.reference_rule;
    const auto& certificate = record.moment_certificate;
    std::vector<std::array<int, 3>> untabulated_exponents;
    const auto& expected_exponents = monomialExponents(
        mesh.dimension(), rule.exact_polynomial_order, untabulated_exponents);
    if (certificate.polynomial_order != rule.exact_polynomial_order ||
        certificate.ambient_dimension != mesh.dimension() ||
        certificate.moments.size() != expected_exponents.size()) {
        ++ledger.false_achieved_order_count;
        throw std::invalid_argument(
            "retained level-set rule has an incomplete polynomial-moment certificate");
    }
    ++ledger.certified_rule_count;
    switch (certificate.source) {
    case LevelSetGeometryMomentCertificateSource::ParentReferenceCell:
        ++ledger.parent_cell_moment_certificate_count;
        break;
    case LevelSetGeometryMomentCertificateSource::RegionMeasureCentroid:
        ++ledger.centroid_moment_certificate_count;
        break;
    case LevelSetGeometryMomentCertificateSource::PiecewiseAffineGeometry:
        ++ledger.piecewise_affine_moment_certificate_count;
        break;
    case LevelSetGeometryMomentCertificateSource::BackendReferenceQuadrature:
        ++ledger.backend_reference_moment_certificate_count;
        break;
    case LevelSetGeometryMomentCertificateSource::StoredGeneratedGeometry:
        ++ledger.stored_generated_moment_certificate_count;
        break;
    }

    for (std::size_t moment_index = 0u;
         moment_index < certificate.moments.size();
         ++moment_index) {
        const auto& certified = certificate.moments[moment_index];
        if (certified.exponents != expected_exponents[moment_index] ||
            !std::isfinite(certified.value)) {
            ++ledger.false_achieved_order_count;
            throw std::invalid_argument(
                "retained level-set rule has a malformed polynomial-moment certificate");
        }
        Real actual{0.0};
        Real absolute_sum{0.0};
        for (std::size_t q = 0; q < rule.points.size(); ++q) {
            const Real contribution =
                rule.points[q].weight *
                evaluateMonomial(
                    record.physical_rule.points[q].reference_point,
                    certified.exponents);
            actual += contribution;
            absolute_sum += std::abs(contribution);
        }
        const Real error = std::abs(actual - certified.value);
        const Real scale = std::max(
            {Real{1.0}, std::abs(certified.value), absolute_sum});
        const Real tolerance =
            Real{4096.0} * std::numeric_limits<Real>::epsilon() * scale +
            policy.tolerance;
        ++ledger.validated_rule_polynomial_moment_count;
        ++ledger.validated_polynomial_moment_count;
        ledger.maximum_polynomial_moment_error = std::max(
            ledger.maximum_polynomial_moment_error, error);
        ledger.maximum_polynomial_moment_scaled_error = std::max(
            ledger.maximum_polynomial_moment_scaled_error,
            error / tolerance);
        if (error > tolerance) {
            ++ledger.false_achieved_order_count;
            throw std::invalid_argument(
                "retained level-set quadrature does not reproduce its authoritative polynomial-moment certificate"
                "; role=" +
                std::to_string(static_cast<int>(record.role)) +
                "; topology_id=" + record.topology_id +
                "; certificate_source=" +
                std::to_string(static_cast<int>(certificate.source)) +
                "; moment_index=" + std::to_string(moment_index) +
                "; actual=" + std::to_string(actual) +
                "; certified=" + std::to_string(certified.value) +
                "; rule_measure=" + std::to_string(rule.measure) +
                "; error=" + std::to_string(error) +
                "; tolerance=" + std::to_string(tolerance));
        }
    }
}

// Polynomial moments of the volume rules of one parent cell through their
// common claimed order against the parent reference cell.
void validateCellPolynomialMoments(
    std::span<const LevelSetGeometryRuleRecord* const> rules,
    GlobalIndex local_parent,
    int common_exact_order,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy,
    LevelSetGeometryValidationLedger& ledger)
{
    if (local_parent < 0 || local_parent >= mesh.numCells() ||
        common_exact_order < 0) {
        throw std::invalid_argument(
            "level-set volume partition has incomplete polynomial-moment provenance");
    }
    const int dimension = mesh.dimension();
    const auto type = mesh.getCellType(local_parent);
    for (int total_order = 0; total_order <= common_exact_order;
         ++total_order) {
        for (int px = 0; px <= total_order; ++px) {
            const int maximum_py = dimension >= 2 ? total_order - px : 0;
            for (int py = 0; py <= maximum_py; ++py) {
                const int pz = dimension >= 3 ? total_order - px - py : 0;
                if (dimension < 3 && px + py != total_order) {
                    continue;
                }
                Real actual{0.0};
                Real absolute_sum{0.0};
                for (const auto* record : rules) {
                    const auto& rule = record->reference_rule;
                    for (std::size_t q = 0; q < rule.points.size(); ++q) {
                        const auto& point =
                            record->physical_rule.points[q].reference_point;
                        const Real integrand =
                            integerPower(point[0], px) *
                            integerPower(point[1], py) *
                            integerPower(point[2], pz);
                        const Real contribution =
                            rule.points[q].weight * integrand;
                        actual += contribution;
                        absolute_sum += std::abs(contribution);
                    }
                }
                const Real expected =
                    referenceCellMonomialMoment(type, px, py, pz);
                const Real moment_error = std::abs(actual - expected);
                const Real scale =
                    std::max({Real{1.0}, std::abs(expected), absolute_sum});
                const Real moment_tolerance =
                    Real{4096.0} * std::numeric_limits<Real>::epsilon() *
                        scale +
                    policy.tolerance;
                ++ledger.validated_polynomial_moment_count;
                ledger.maximum_polynomial_moment_error = std::max(
                    ledger.maximum_polynomial_moment_error, moment_error);
                ledger.maximum_polynomial_moment_scaled_error = std::max(
                    ledger.maximum_polynomial_moment_scaled_error,
                    moment_error / moment_tolerance);
                if (moment_error > moment_tolerance) {
                    ++ledger.false_achieved_order_count;
                    throw std::invalid_argument(
                        "positive and negative cut rules do not reproduce a parent-cell polynomial moment through their common claimed order");
                }
            }
        }
    }
}

// Cells whose only volume rule is classification-only had their moments
// validated before the points were released.
void validateVolumePartition(
    const std::vector<LevelSetGeometryRuleRecord>& records,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy,
    LevelSetGeometryValidationLedger& ledger)
{
    // The volume records grouped by global parent cell, cells in ascending
    // global id and each cell's records in record order (a stable sort): the
    // visiting order of a std::map keyed by global id filled in record order.
    std::vector<std::pair<GlobalIndex, std::size_t>> by_cell;
    by_cell.reserve(records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        if (!volumeRole(record.role)) {
            continue;
        }
        const GlobalIndex cell =
            record.reference_rule.provenance.parent_entity_global_id;
        by_cell.emplace_back(cell, i);
    }
    std::stable_sort(by_cell.begin(), by_cell.end(),
                     [](const auto& lhs, const auto& rhs) {
                         return lhs.first < rhs.first;
                     });
    const auto group_end = [&](std::size_t begin) {
        std::size_t end = begin + 1;
        while (end < by_cell.size() && by_cell[end].first == by_cell[begin].first) {
            ++end;
        }
        return end;
    };

    // A cell's local parent: the last one its records name.  A record naming
    // another parent than an earlier valid one aliases the cell; that check
    // runs for every cell before any partition check, as the record loop
    // that filled the map did.
    const auto cell_local_parent = [&](std::size_t begin, std::size_t end) {
        GlobalIndex local_parent = INVALID_GLOBAL_INDEX;
        for (std::size_t k = begin; k < end; ++k) {
            const auto parent = static_cast<GlobalIndex>(
                records[by_cell[k].second].reference_rule.provenance.parent_entity);
            if (local_parent != INVALID_GLOBAL_INDEX && local_parent != parent) {
                throw std::invalid_argument(
                    "level-set volume partition aliases one global cell to multiple local parents");
            }
            local_parent = parent;
        }
        return local_parent;
    };
    for (std::size_t begin = 0; begin < by_cell.size();) {
        const std::size_t end = group_end(begin);
        (void)cell_local_parent(begin, end);
        begin = end;
    }

    std::vector<const LevelSetGeometryRuleRecord*> rules;
    for (std::size_t begin = 0; begin < by_cell.size();) {
        const std::size_t end = group_end(begin);
        Real negative{0.0};
        Real positive{0.0};
        Real parent{0.0};
        int common_exact_order{std::numeric_limits<int>::max()};
        rules.clear();
        for (std::size_t k = begin; k < end; ++k) {
            const auto& record = records[by_cell[k].second];
            common_exact_order = std::min(
                common_exact_order,
                record.reference_rule.exact_polynomial_order);
            rules.push_back(&record);
            if (record.role == LevelSetGeometryRuleRole::NegativeVolume) {
                negative += record.reference_rule.measure;
            } else {
                positive += record.reference_rule.measure;
            }
            parent = std::max(parent, record.reference_rule.parent_measure);
        }
        const auto local_parent = cell_local_parent(begin, end);
        begin = end;

        const Real error = std::abs(negative + positive - parent);
        ledger.maximum_volume_partition_error =
            std::max(ledger.maximum_volume_partition_error, error);
        const Real tolerance = Real{512.0} *
                               std::numeric_limits<Real>::epsilon() *
                               std::max(Real{1.0}, parent) +
                               policy.tolerance;
        if (error > tolerance) {
            throw std::invalid_argument(
                "positive and negative cut volumes do not partition their parent cell");
        }
        if (rules.size() == 1u && rules.front()->classification_only) {
            continue;
        }
        validateCellPolynomialMoments(rules,
                                      local_parent,
                                      common_exact_order,
                                      mesh,
                                      policy,
                                      ledger);
    }
}

[[nodiscard]] std::uint64_t finalizeRevisionKey(
    const LevelSetGeometryRevision& revision,
    const LevelSetGeometrySnapshotPolicy& policy,
    std::span<const OwnedRuleDigest> globally_owned_rules) noexcept
{
    std::uint64_t hash = kHashOffset;
    mix(hash, revision.source_id);
    mix(hash, revision.domain_id);
    mix(hash, static_cast<std::uint64_t>(revision.interface_marker));
    mix(hash, revision.isovalue);
    mix(hash, revision.source_layout_revision);
    mix(hash, revision.source_value_revision);
    mix(hash, revision.mesh_geometry_revision);
    mix(hash, revision.mesh_topology_revision);
    mix(hash, revision.ownership_revision);
    mix(hash, revision.numbering_revision);
    mix(hash, revision.quadrature_policy_key);
    mixCoefficientClassificationPolicy(
        hash, revision.coefficient_classification_policy,
        revision.coefficient_classification_band);
    mix(hash, policy.tolerance);
    mix(hash, policy.minimum_retained_volume_fraction);
    mix(hash, static_cast<std::uint64_t>(
                  policy.minimum_achieved_quadrature_order));
    mix(hash, static_cast<std::uint64_t>(
                  policy.require_complete_exterior_boundary_partition));
    for (const auto& rule : globally_owned_rules) {
        for (const auto value : rule.identity) {
            mix(hash, value);
        }
        mix(hash, rule.content_digest);
    }
    return hash == 0u ? 1u : hash;
}

// The first source record carrying each stable id, i.e. the record that a
// front-to-back search of the source list by stable id selects.
template <typename Source>
[[nodiscard]] std::unordered_map<std::uint64_t, const Source*>
firstSourceByStableId(const std::vector<Source>& sources)
{
    std::unordered_map<std::uint64_t, const Source*> index;
    index.reserve(sources.size());
    for (const auto& source : sources) {
        index.emplace(source.stable_id, &source);
    }
    return index;
}

template <typename Source>
[[nodiscard]] const Source* findSourceByStableId(
    const std::unordered_map<std::uint64_t, const Source*>& index,
    std::uint64_t stable_id)
{
    const auto found = index.find(stable_id);
    return found == index.end() ? nullptr : found->second;
}


// ---------------------------------------------------------------------------
// Bitwise comparison of snapshot content
// ---------------------------------------------------------------------------

[[nodiscard]] bool sameRealBits(Real a, Real b) noexcept
{
    return std::memcmp(&a, &b, sizeof(Real)) == 0;
}

template <std::size_t N>
[[nodiscard]] bool sameRealBits(const std::array<Real, N>& a,
                                const std::array<Real, N>& b) noexcept
{
    return std::memcmp(a.data(), b.data(), N * sizeof(Real)) == 0;
}

[[nodiscard]] bool sameRealBits(const geometry::CutGeometryJacobian& a,
                                const geometry::CutGeometryJacobian& b) noexcept
{
    return sameRealBits(a[0], b[0]) && sameRealBits(a[1], b[1]) &&
           sameRealBits(a[2], b[2]);
}

// The comparisons below name every field.  These size checks make a new
// field fail to compile until the comparisons (and the reuse key built on
// them) take it into account.
static_assert(sizeof(geometry::CutQuadraturePoint) == 152u);
static_assert(sizeof(geometry::CutQuadratureProvenance) == 384u);
static_assert(sizeof(geometry::CutQuadratureConstructionPolicy) == 56u);
static_assert(sizeof(geometry::CutQuadratureRule) == 576u);
static_assert(sizeof(geometry::MappedCutQuadraturePoint) == 288u);
static_assert(sizeof(geometry::MappedCutQuadratureRule) == 88u);
static_assert(sizeof(LevelSetGeometryMomentCertificate) == 40u);
static_assert(sizeof(LevelSetGeometryRuleRecord) == 808u);
static_assert(sizeof(LevelSetGeometryValidationLedger) == 440u);
static_assert(sizeof(LevelSetGeometrySnapshotPolicy) == 32u);

[[nodiscard]] bool samePointBits(const geometry::CutQuadraturePoint& a,
                                 const geometry::CutQuadraturePoint& b) noexcept
{
    return sameRealBits(a.point, b.point) &&
           sameRealBits(a.normal, b.normal) &&
           sameRealBits(a.boundary_normal, b.boundary_normal) &&
           sameRealBits(a.tangent, b.tangent) &&
           sameRealBits(a.weight, b.weight) &&
           sameRealBits(a.parent_coordinate, b.parent_coordinate) &&
           sameRealBits(a.reference_measure_factor,
                        b.reference_measure_factor) &&
           sameRealBits(a.level_set_residual, b.level_set_residual) &&
           sameRealBits(a.gradient_norm, b.gradient_norm);
}

[[nodiscard]] bool sameMappedPointBits(
    const geometry::MappedCutQuadraturePoint& a,
    const geometry::MappedCutQuadraturePoint& b) noexcept
{
    return sameRealBits(a.reference_point, b.reference_point) &&
           sameRealBits(a.physical_point, b.physical_point) &&
           sameRealBits(a.jacobian, b.jacobian) &&
           sameRealBits(a.inverse_jacobian, b.inverse_jacobian) &&
           sameRealBits(a.absolute_jacobian_determinant,
                        b.absolute_jacobian_determinant) &&
           sameRealBits(a.reference_weight, b.reference_weight) &&
           sameRealBits(a.physical_weight, b.physical_weight) &&
           sameRealBits(a.normal, b.normal) &&
           sameRealBits(a.boundary_normal, b.boundary_normal) &&
           sameRealBits(a.tangent, b.tangent);
}

// Every provenance field except the four that a source value revision
// re-stamps: the cut-topology revision and source stable id (both the
// region's stable id), the source value revision and the snapshot key.
[[nodiscard]] bool sameProvenanceExceptRevisionStamps(
    const geometry::CutQuadratureProvenance& a,
    const geometry::CutQuadratureProvenance& b) noexcept
{
    return a.embedded_geometry_id == b.embedded_geometry_id &&
           a.cut_topology_id == b.cut_topology_id &&
           a.parent_entity == b.parent_entity &&
           a.parent_boundary_entity == b.parent_boundary_entity &&
           a.parent_entity_global_id == b.parent_entity_global_id &&
           a.parent_boundary_entity_global_id ==
               b.parent_boundary_entity_global_id &&
           a.owner_rank == b.owner_rank && a.marker == b.marker &&
           a.predicate_policy_key == b.predicate_policy_key &&
           a.coefficient_classification_policy ==
               b.coefficient_classification_policy &&
           sameRealBits(a.coefficient_classification_band,
                        b.coefficient_classification_band) &&
           a.construction == b.construction && a.frame == b.frame &&
           a.implicit_geometry_mode == b.implicit_geometry_mode &&
           a.implicit_quadrature_backend == b.implicit_quadrature_backend &&
           a.selected_implicit_quadrature_backend ==
               b.selected_implicit_quadrature_backend &&
           a.implicit_fallback_policy == b.implicit_fallback_policy &&
           a.implicit_fallback_status == b.implicit_fallback_status &&
           a.geometry_tangent_policy == b.geometry_tangent_policy &&
           sameRealBits(a.implicit_cut_root_tolerance,
                        b.implicit_cut_root_tolerance) &&
           sameRealBits(a.implicit_cut_root_coordinate_tolerance,
                        b.implicit_cut_root_coordinate_tolerance) &&
           a.implicit_cut_root_max_iterations ==
               b.implicit_cut_root_max_iterations &&
           a.requested_quadrature_order == b.requested_quadrature_order &&
           a.achieved_quadrature_order == b.achieved_quadrature_order;
}

[[nodiscard]] bool sameProvenanceBits(
    const geometry::CutQuadratureProvenance& a,
    const geometry::CutQuadratureProvenance& b) noexcept
{
    return sameProvenanceExceptRevisionStamps(a, b) &&
           a.cut_topology_revision == b.cut_topology_revision &&
           a.source_stable_id == b.source_stable_id &&
           a.source_value_revision == b.source_value_revision &&
           a.level_set_snapshot_revision_key ==
               b.level_set_snapshot_revision_key;
}

// Every rule field except the points and the revision stamps of its
// provenance.
[[nodiscard]] bool sameRuleExceptPointsAndRevisionStamps(
    const geometry::CutQuadratureRule& a,
    const geometry::CutQuadratureRule& b) noexcept
{
    return a.kind == b.kind && a.side == b.side &&
           a.geometric_dimension == b.geometric_dimension &&
           sameRealBits(a.measure, b.measure) &&
           sameRealBits(a.parent_measure, b.parent_measure) &&
           sameRealBits(a.volume_fraction, b.volume_fraction) &&
           a.exact_for_constants == b.exact_for_constants &&
           a.exact_polynomial_order == b.exact_polynomial_order &&
           a.policy.kind == b.policy.kind &&
           a.policy.polynomial_order == b.policy.polynomial_order &&
           a.policy.moment_fitted == b.policy.moment_fitted &&
           sameRealBits(a.policy.tolerance, b.policy.tolerance) &&
           a.policy.name == b.policy.name &&
           sameProvenanceExceptRevisionStamps(a.provenance, b.provenance) &&
           a.provenance_id == b.provenance_id && a.frame == b.frame &&
           a.curved_geometry == b.curved_geometry &&
           a.full_cell_equivalent == b.full_cell_equivalent &&
           a.released_point_count == b.released_point_count &&
           a.linear_corner_surface == b.linear_corner_surface;
}

[[nodiscard]] std::string firstRecordDifference(
    const LevelSetGeometryRuleRecord& a,
    const LevelSetGeometryRuleRecord& b)
{
    if (a.construction_observation != b.construction_observation) {
        return "construction_observation";
    }
    if (a.role != b.role || a.retention != b.retention ||
        a.physical_boundary_marker != b.physical_boundary_marker ||
        a.locally_owned != b.locally_owned) {
        return "role/retention/boundary marker/ownership";
    }
    if (a.source_fragment_stable_ids != b.source_fragment_stable_ids ||
        a.topology_id != b.topology_id ||
        a.source_topology_key != b.source_topology_key ||
        a.component_id != b.component_id) {
        return "source identities/topology";
    }
    if (a.classification_only != b.classification_only ||
        a.classification_only_content_digest !=
            b.classification_only_content_digest) {
        return "classification-only state";
    }
    const auto& am = a.moment_certificate;
    const auto& bm = b.moment_certificate;
    if (am.polynomial_order != bm.polynomial_order ||
        am.ambient_dimension != bm.ambient_dimension ||
        am.source != bm.source ||
        am.phase_sign_certified != bm.phase_sign_certified ||
        am.moments.size() != bm.moments.size()) {
        return "moment certificate header";
    }
    for (std::size_t i = 0; i < am.moments.size(); ++i) {
        if (am.moments[i].exponents != bm.moments[i].exponents ||
            !sameRealBits(am.moments[i].value, bm.moments[i].value)) {
            return "moment certificate moment " + std::to_string(i);
        }
    }
    const auto& ar = a.reference_rule;
    const auto& br = b.reference_rule;
    if (!sameRuleExceptPointsAndRevisionStamps(ar, br) ||
        !sameProvenanceBits(ar.provenance, br.provenance)) {
        return "reference rule fields";
    }
    if (ar.points.size() != br.points.size()) {
        return "reference point count";
    }
    for (std::size_t q = 0; q < ar.points.size(); ++q) {
        if (!samePointBits(ar.points[q], br.points[q])) {
            return "reference point " + std::to_string(q);
        }
    }
    const auto& ap = a.physical_rule;
    const auto& bp = b.physical_rule;
    if (ap.kind != bp.kind || ap.side != bp.side ||
        ap.geometric_dimension != bp.geometric_dimension ||
        ap.parent_entity != bp.parent_entity || ap.marker != bp.marker ||
        ap.source_stable_id != bp.source_stable_id ||
        ap.cut_topology_revision != bp.cut_topology_revision ||
        ap.source_value_revision != bp.source_value_revision ||
        ap.level_set_snapshot_revision_key !=
            bp.level_set_snapshot_revision_key ||
        !sameRealBits(ap.reference_measure, bp.reference_measure) ||
        !sameRealBits(ap.physical_measure, bp.physical_measure)) {
        return "physical rule fields";
    }
    if (ap.points.size() != bp.points.size()) {
        return "physical point count";
    }
    for (std::size_t q = 0; q < ap.points.size(); ++q) {
        if (!sameMappedPointBits(ap.points[q], bp.points[q])) {
            return "physical point " + std::to_string(q);
        }
    }
    return {};
}

// Visits every ledger field: counts as std::size_t&, the rest as Real&.
template <typename Ledger, typename CountVisitor, typename RealVisitor>
void forEachLedgerField(Ledger& ledger,
                        CountVisitor&& count,
                        RealVisitor&& real)
{
    count("rule_count", ledger.rule_count);
    count("retained_rule_count", ledger.retained_rule_count);
    count("pruned_rule_count", ledger.pruned_rule_count);
    count("quadrature_point_count", ledger.quadrature_point_count);
    count("owned_rule_count", ledger.owned_rule_count);
    count("global_owned_rule_count", ledger.global_owned_rule_count);
    count("contact_fragment_count", ledger.contact_fragment_count);
    count("referenced_surface_fragment_count",
          ledger.referenced_surface_fragment_count);
    count("orphan_contact_fragment_count",
          ledger.orphan_contact_fragment_count);
    count("missing_contact_fragment_count",
          ledger.missing_contact_fragment_count);
    count("stale_revision_count", ledger.stale_revision_count);
    count("invalid_phase_point_count", ledger.invalid_phase_point_count);
    count("represented_phase_point_count",
          ledger.represented_phase_point_count);
    count("represented_phase_disagreement_count",
          ledger.represented_phase_disagreement_count);
    count("outside_parent_point_count", ledger.outside_parent_point_count);
    count("invalid_weight_count", ledger.invalid_weight_count);
    count("false_achieved_order_count", ledger.false_achieved_order_count);
    count("certified_rule_count", ledger.certified_rule_count);
    count("parent_cell_moment_certificate_count",
          ledger.parent_cell_moment_certificate_count);
    count("centroid_moment_certificate_count",
          ledger.centroid_moment_certificate_count);
    count("piecewise_affine_moment_certificate_count",
          ledger.piecewise_affine_moment_certificate_count);
    count("backend_reference_moment_certificate_count",
          ledger.backend_reference_moment_certificate_count);
    count("stored_generated_moment_certificate_count",
          ledger.stored_generated_moment_certificate_count);
    count("validated_rule_polynomial_moment_count",
          ledger.validated_rule_polynomial_moment_count);
    count("validated_polynomial_moment_count",
          ledger.validated_polynomial_moment_count);
    count("invalid_global_identity_count",
          ledger.invalid_global_identity_count);
    count("duplicate_rule_identity_count",
          ledger.duplicate_rule_identity_count);
    real("unpruned_negative_reference_volume",
         ledger.unpruned_negative_reference_volume);
    real("unpruned_positive_reference_volume",
         ledger.unpruned_positive_reference_volume);
    real("unpruned_negative_physical_volume",
         ledger.unpruned_negative_physical_volume);
    real("unpruned_positive_physical_volume",
         ledger.unpruned_positive_physical_volume);
    real("owned_unpruned_negative_reference_volume",
         ledger.owned_unpruned_negative_reference_volume);
    real("owned_unpruned_positive_reference_volume",
         ledger.owned_unpruned_positive_reference_volume);
    real("owned_unpruned_negative_physical_volume",
         ledger.owned_unpruned_negative_physical_volume);
    real("owned_unpruned_positive_physical_volume",
         ledger.owned_unpruned_positive_physical_volume);
    real("retained_negative_reference_volume",
         ledger.retained_negative_reference_volume);
    real("retained_positive_reference_volume",
         ledger.retained_positive_reference_volume);
    real("retained_negative_physical_volume",
         ledger.retained_negative_physical_volume);
    real("retained_positive_physical_volume",
         ledger.retained_positive_physical_volume);
    real("owned_retained_negative_reference_volume",
         ledger.owned_retained_negative_reference_volume);
    real("owned_retained_positive_reference_volume",
         ledger.owned_retained_positive_reference_volume);
    real("owned_retained_negative_physical_volume",
         ledger.owned_retained_negative_physical_volume);
    real("owned_retained_positive_physical_volume",
         ledger.owned_retained_positive_physical_volume);
    real("interface_reference_measure", ledger.interface_reference_measure);
    real("interface_physical_measure", ledger.interface_physical_measure);
    real("contact_reference_measure", ledger.contact_reference_measure);
    real("contact_physical_measure", ledger.contact_physical_measure);
    real("maximum_root_residual", ledger.maximum_root_residual);
    real("maximum_normal_angular_error",
         ledger.maximum_normal_angular_error);
    real("maximum_represented_phase_disagreement",
         ledger.maximum_represented_phase_disagreement);
    real("maximum_constant_moment_error",
         ledger.maximum_constant_moment_error);
    real("maximum_polynomial_moment_error",
         ledger.maximum_polynomial_moment_error);
    real("maximum_polynomial_moment_scaled_error",
         ledger.maximum_polynomial_moment_scaled_error);
    real("maximum_volume_partition_error",
         ledger.maximum_volume_partition_error);
    real("maximum_boundary_partition_error",
         ledger.maximum_boundary_partition_error);
}

[[nodiscard]] std::string firstLedgerDifference(
    const LevelSetGeometryValidationLedger& a,
    const LevelSetGeometryValidationLedger& b)
{
    // Pair the fields of both ledgers through their addresses' offsets.
    std::vector<std::pair<const char*, std::size_t>> counts;
    std::vector<std::pair<const char*, Real>> reals;
    forEachLedgerField(
        a,
        [&counts](const char* name, std::size_t value) {
            counts.emplace_back(name, value);
        },
        [&reals](const char* name, Real value) {
            reals.emplace_back(name, value);
        });
    std::size_t count_index = 0;
    std::size_t real_index = 0;
    std::string difference;
    forEachLedgerField(
        b,
        [&](const char* name, std::size_t value) {
            if (difference.empty() && counts[count_index].second != value) {
                difference = name;
            }
            ++count_index;
        },
        [&](const char* name, Real value) {
            if (difference.empty() &&
                !sameRealBits(reals[real_index].second, value)) {
                difference = name;
            }
            ++real_index;
        });
    return difference;
}

// Fields a single rule validation (validateRule, validateRuleMomentCertificate
// and validateCellPolynomialMoments) may change.
[[nodiscard]] bool isRuleValidationCount(std::string_view name) noexcept
{
    return name == "stale_revision_count" ||
           name == "invalid_phase_point_count" ||
           name == "represented_phase_point_count" ||
           name == "represented_phase_disagreement_count" ||
           name == "outside_parent_point_count" ||
           name == "invalid_weight_count" ||
           name == "false_achieved_order_count" ||
           name == "certified_rule_count" ||
           name == "parent_cell_moment_certificate_count" ||
           name == "centroid_moment_certificate_count" ||
           name == "piecewise_affine_moment_certificate_count" ||
           name == "backend_reference_moment_certificate_count" ||
           name == "stored_generated_moment_certificate_count" ||
           name == "validated_rule_polynomial_moment_count" ||
           name == "validated_polynomial_moment_count";
}

[[nodiscard]] bool isRuleValidationMaximum(std::string_view name) noexcept
{
    return name == "maximum_root_residual" ||
           name == "maximum_normal_angular_error" ||
           name == "maximum_represented_phase_disagreement" ||
           name == "maximum_constant_moment_error" ||
           name == "maximum_polynomial_moment_error" ||
           name == "maximum_polynomial_moment_scaled_error";
}

using snapshot_reuse_detail::FullCellValidationContribution;
using snapshot_reuse_detail::FullCellRecordReplay;

// Field classes of the ledger in forEachLedgerField() order: whether a rule
// validation may change each count (isRuleValidationCount) and each value
// (isRuleValidationMaximum).  The visiting order and the names are fixed, so
// the classes are computed once and the merges below test a field by its
// index instead of comparing its name, and collect a ledger into fixed
// arrays instead of growing vectors (the merges run once per rule record of
// every geometry rebuild).
constexpr std::size_t kMaxLedgerFieldsPerKind = 64u;

struct LedgerFieldClasses {
    std::size_t count_fields{0u};
    std::size_t real_fields{0u};
    std::array<bool, kMaxLedgerFieldsPerKind> rule_validation_count{};
    std::array<bool, kMaxLedgerFieldsPerKind> rule_validation_maximum{};
};

[[nodiscard]] const LedgerFieldClasses& ledgerFieldClasses()
{
    static const LedgerFieldClasses classes = [] {
        LedgerFieldClasses result;
        const LevelSetGeometryValidationLedger probe{};
        forEachLedgerField(
            probe,
            [&result](const char* name, std::size_t) {
                if (result.count_fields >= kMaxLedgerFieldsPerKind) {
                    throw std::logic_error(
                        "level-set validation ledger has more count fields than the merge tables hold");
                }
                result.rule_validation_count[result.count_fields++] =
                    isRuleValidationCount(name);
            },
            [&result](const char* name, Real) {
                if (result.real_fields >= kMaxLedgerFieldsPerKind) {
                    throw std::logic_error(
                        "level-set validation ledger has more value fields than the merge tables hold");
                }
                result.rule_validation_maximum[result.real_fields++] =
                    isRuleValidationMaximum(name);
            });
        return result;
    }();
    return classes;
}

// Merges a scratch ledger (zero-initialized, then filled by the validation
// of one rule) into the build ledger.  Counts add and maxima combine with
// std::max; the maxima are nonnegative magnitudes that start at zero, so the
// result is bitwise the one validating directly into the build ledger.  A
// scratch field outside the rule-validation set is a programming error.
void mergeRuleValidationLedger(LevelSetGeometryValidationLedger& into,
                               const LevelSetGeometryValidationLedger& from)
{
    const auto& classes = ledgerFieldClasses();
    std::array<std::size_t, kMaxLedgerFieldsPerKind> counts{};
    std::array<Real, kMaxLedgerFieldsPerKind> reals{};
    std::size_t count_index = 0;
    std::size_t real_index = 0;
    forEachLedgerField(
        from,
        [&](const char* name, std::size_t value) {
            if (!classes.rule_validation_count[count_index] && value != 0u) {
                throw std::logic_error(
                    std::string("level-set rule validation changed an unexpected ledger count: ") +
                    name);
            }
            counts[count_index++] = value;
        },
        [&](const char* name, Real value) {
            if (!classes.rule_validation_maximum[real_index] &&
                !sameRealBits(value, Real{0.0})) {
                throw std::logic_error(
                    std::string("level-set rule validation changed an unexpected ledger value: ") +
                    name);
            }
            reals[real_index++] = value;
        });
    count_index = 0;
    real_index = 0;
    forEachLedgerField(
        into,
        [&](const char*, std::size_t& value) {
            if (classes.rule_validation_count[count_index]) {
                value += counts[count_index];
            }
            ++count_index;
        },
        [&](const char*, Real& value) {
            if (classes.rule_validation_maximum[real_index]) {
                value = std::max(value, reals[real_index]);
            }
            ++real_index;
        });
}

// Merges a scratch ledger that collected the counts of building rules
// (addRule()) and validating them into the build ledger: every count adds,
// the rule-validation maxima combine with std::max, and no other value may
// have been touched.  The result is bitwise the one accumulating directly.
void mergeScratchLedger(LevelSetGeometryValidationLedger& into,
                        const LevelSetGeometryValidationLedger& from)
{
    const auto& classes = ledgerFieldClasses();
    std::array<std::size_t, kMaxLedgerFieldsPerKind> counts{};
    std::array<Real, kMaxLedgerFieldsPerKind> reals{};
    std::size_t count_index = 0;
    std::size_t real_index = 0;
    forEachLedgerField(
        from,
        [&](const char*, std::size_t value) { counts[count_index++] = value; },
        [&](const char* name, Real value) {
            if (!classes.rule_validation_maximum[real_index] &&
                !sameRealBits(value, Real{0.0})) {
                throw std::logic_error(
                    std::string("level-set rule construction changed an unexpected ledger value: ") +
                    name);
            }
            reals[real_index++] = value;
        });
    count_index = 0;
    real_index = 0;
    forEachLedgerField(
        into,
        [&](const char*, std::size_t& value) {
            value += counts[count_index++];
        },
        [&](const char*, Real& value) {
            if (classes.rule_validation_maximum[real_index]) {
                value = std::max(value, reals[real_index]);
            }
            ++real_index;
        });
}

[[nodiscard]] FullCellValidationContribution fullCellValidationContribution(
    const LevelSetGeometryValidationLedger& scratch) noexcept
{
    FullCellValidationContribution contribution;
    contribution.represented_phase_point_count =
        scratch.represented_phase_point_count;
    contribution.certified_rule_count = scratch.certified_rule_count;
    contribution.parent_cell_moment_certificate_count =
        scratch.parent_cell_moment_certificate_count;
    contribution.centroid_moment_certificate_count =
        scratch.centroid_moment_certificate_count;
    contribution.piecewise_affine_moment_certificate_count =
        scratch.piecewise_affine_moment_certificate_count;
    contribution.backend_reference_moment_certificate_count =
        scratch.backend_reference_moment_certificate_count;
    contribution.stored_generated_moment_certificate_count =
        scratch.stored_generated_moment_certificate_count;
    contribution.validated_rule_polynomial_moment_count =
        scratch.validated_rule_polynomial_moment_count;
    contribution.validated_polynomial_moment_count =
        scratch.validated_polynomial_moment_count;
    contribution.maximum_constant_moment_error =
        scratch.maximum_constant_moment_error;
    contribution.maximum_polynomial_moment_error =
        scratch.maximum_polynomial_moment_error;
    contribution.maximum_polynomial_moment_scaled_error =
        scratch.maximum_polynomial_moment_scaled_error;
    return contribution;
}

// A scratch ledger of a passed full-cell validation holds content-only
// fields and the represented-phase disagreement statistics.  The record is
// a reuse template only when nothing else was touched.
[[nodiscard]] bool onlyContentAndPhaseFieldsChanged(
    const LevelSetGeometryValidationLedger& scratch)
{
    LevelSetGeometryValidationLedger expected{};
    const auto contribution = fullCellValidationContribution(scratch);
    expected.represented_phase_point_count =
        contribution.represented_phase_point_count;
    expected.certified_rule_count = contribution.certified_rule_count;
    expected.parent_cell_moment_certificate_count =
        contribution.parent_cell_moment_certificate_count;
    expected.centroid_moment_certificate_count =
        contribution.centroid_moment_certificate_count;
    expected.piecewise_affine_moment_certificate_count =
        contribution.piecewise_affine_moment_certificate_count;
    expected.backend_reference_moment_certificate_count =
        contribution.backend_reference_moment_certificate_count;
    expected.stored_generated_moment_certificate_count =
        contribution.stored_generated_moment_certificate_count;
    expected.validated_rule_polynomial_moment_count =
        contribution.validated_rule_polynomial_moment_count;
    expected.validated_polynomial_moment_count =
        contribution.validated_polynomial_moment_count;
    expected.maximum_constant_moment_error =
        contribution.maximum_constant_moment_error;
    expected.maximum_polynomial_moment_error =
        contribution.maximum_polynomial_moment_error;
    expected.maximum_polynomial_moment_scaled_error =
        contribution.maximum_polynomial_moment_scaled_error;
    expected.represented_phase_disagreement_count =
        scratch.represented_phase_disagreement_count;
    expected.maximum_represented_phase_disagreement =
        scratch.maximum_represented_phase_disagreement;
    return firstLedgerDifference(expected, scratch).empty();
}

void replayFullCellValidationContribution(
    LevelSetGeometryValidationLedger& ledger,
    const FullCellValidationContribution& contribution) noexcept
{
    ledger.represented_phase_point_count +=
        contribution.represented_phase_point_count;
    ledger.certified_rule_count += contribution.certified_rule_count;
    ledger.parent_cell_moment_certificate_count +=
        contribution.parent_cell_moment_certificate_count;
    ledger.centroid_moment_certificate_count +=
        contribution.centroid_moment_certificate_count;
    ledger.piecewise_affine_moment_certificate_count +=
        contribution.piecewise_affine_moment_certificate_count;
    ledger.backend_reference_moment_certificate_count +=
        contribution.backend_reference_moment_certificate_count;
    ledger.stored_generated_moment_certificate_count +=
        contribution.stored_generated_moment_certificate_count;
    ledger.validated_rule_polynomial_moment_count +=
        contribution.validated_rule_polynomial_moment_count;
    ledger.validated_polynomial_moment_count +=
        contribution.validated_polynomial_moment_count;
    ledger.maximum_constant_moment_error =
        std::max(ledger.maximum_constant_moment_error,
                 contribution.maximum_constant_moment_error);
    ledger.maximum_polynomial_moment_error =
        std::max(ledger.maximum_polynomial_moment_error,
                 contribution.maximum_polynomial_moment_error);
    ledger.maximum_polynomial_moment_scaled_error =
        std::max(ledger.maximum_polynomial_moment_scaled_error,
                 contribution.maximum_polynomial_moment_scaled_error);
}

// The level-set dependent part of validateRule() for a volume record whose
// content checks are known to pass, in the same point order: the
// represented phase of every point.  reference_points[q] is
// physical_rule.points[q].reference_point of the materialized record.
void validateVolumeRecordPhase(
    const LevelSetGeometryRuleRecord& record,
    std::span<const std::array<Real, 3>> reference_points,
    const LevelSetGeometryRevision& revision,
    const LevelSetGeometrySnapshotPolicy& policy,
    const LevelSetGeometryScalarEvaluator& scalar,
    LevelSetGeometryValidationLedger& ledger)
{
    if (!scalar.canEvaluateValue()) {
        return;
    }
    const auto& rule = record.reference_rule;
    const auto parent = static_cast<GlobalIndex>(rule.provenance.parent_entity);
    const Real scaled_tolerance = Real{128.0} * policy.tolerance;
    for (std::size_t q = 0; q < reference_points.size(); ++q) {
        const auto& reference_point = reference_points[q];
        const Real level_set =
            scalar.value(parent, reference_point, rule.provenance) -
            revision.isovalue;
        if (!std::isfinite(level_set)) {
            throw std::invalid_argument(
                "level-set snapshot scalar evaluator returned a non-finite value");
        }
        if ((negativeRole(record.role) && level_set > scaled_tolerance) ||
            (positiveRole(record.role) && level_set < -scaled_tolerance)) {
            if (volumeRole(record.role) &&
                record.moment_certificate.phase_sign_certified) {
                ++ledger.represented_phase_disagreement_count;
                ledger.maximum_represented_phase_disagreement =
                    std::max(ledger.maximum_represented_phase_disagreement,
                             std::abs(level_set));
            } else {
                ++ledger.invalid_phase_point_count;
                throw std::invalid_argument(
                    "retained level-set point has the wrong declared phase sign"
                    "; role=" +
                    std::to_string(static_cast<int>(record.role)) +
                    "; topology_id=" + record.topology_id +
                    "; point_index=" + std::to_string(q) +
                    "; xi=(" + std::to_string(reference_point[0]) + "," +
                    std::to_string(reference_point[1]) + "," +
                    std::to_string(reference_point[2]) + ")" +
                    "; level_set=" + std::to_string(level_set) +
                    "; tolerance=" + std::to_string(scaled_tolerance));
            }
        }
    }
}

// Reference points of the parent-cell rule materializeAuthoritativeFullCellPoints()
// builds, which are the mapped reference points of a full-cell record.
class FullCellReferencePoints {
public:
    [[nodiscard]] std::span<const std::array<Real, 3>> get(
        const assembly::IMeshAccess& mesh,
        const geometry::CutQuadratureRule& rule)
    {
        const auto parent =
            static_cast<GlobalIndex>(rule.provenance.parent_entity);
        const auto type = mesh.getCellType(parent);
        const int geometry_order =
            std::max(1, mesh.getCellGeometryOrder(parent));
        const int order = std::max(rule.exact_polynomial_order,
                                   mesh.dimension() * geometry_order);
        for (const auto& entry : entries_) {
            if (entry.type == type && entry.order == order) {
                return entry.points;
            }
        }
        const auto quadrature = quadrature::QuadratureFactory::create_pinned(type, order);
        Entry entry{type, order, {}};
        entry.points.reserve(quadrature->num_points());
        for (std::size_t q = 0; q < quadrature->num_points(); ++q) {
            const auto point = quadrature->point(q);
            entry.points.push_back({{point[0], point[1], point[2]}});
        }
        entries_.push_back(std::move(entry));
        return entries_.back().points;
    }

private:
    struct Entry {
        ElementType type{};
        int order{0};
        std::vector<std::array<Real, 3>> points{};
    };
    std::vector<Entry> entries_{};
};

} // namespace

void appendLevelSetGeometryRevisionWords(CanonicalWords& words, const LevelSetGeometryRevision& revision)
{
    appendCanonicalString(words, revision.source_id);
    appendCanonicalString(words, revision.domain_id);
    appendCanonicalSignExtended(words, revision.interface_marker);
    appendCanonicalReal(words, revision.isovalue);
    appendCanonicalWord(words, revision.source_layout_revision);
    appendCanonicalWord(words, revision.source_value_revision);
    appendCanonicalWord(words, revision.mesh_geometry_revision);
    appendCanonicalWord(words, revision.mesh_topology_revision);
    appendCanonicalWord(words, revision.ownership_revision);
    appendCanonicalWord(words, revision.numbering_revision);
    appendCanonicalWord(words, revision.quadrature_policy_key);
    appendCanonicalWord(words, revision.snapshot_revision_key);
}

namespace snapshot_detail {

bool representedSimplexCoordinates(
    const CutInterfaceReferenceSimplex& simplex,
    const std::array<Real, 3>& point,
    int ambient_dimension,
    Real tolerance,
    std::array<Real, 4>& coordinates,
    bool allow_shortcuts) noexcept
{
    return interfaces::representedSimplexCoordinates(simplex,
                                                     point,
                                                     ambient_dimension,
                                                     tolerance,
                                                     coordinates,
                                                     allow_shortcuts);
}

bool simplexCertainlyRejectsPoint(
    const std::array<std::array<Real, 3>, 4>& vertices,
    int dimension,
    const std::array<Real, 3>& point,
    Real coordinate_tolerance) noexcept
{
    return interfaces::simplexCertainlyRejectsPoint(
        vertices, dimension, point, coordinate_tolerance);
}

bool simplexCertainlyContainsPoint(
    const std::array<std::array<Real, 3>, 4>& vertices,
    int dimension,
    const std::array<Real, 3>& point,
    Real coordinate_tolerance) noexcept
{
    return interfaces::doubleSimplexContainment(vertices, dimension, point,
                                                coordinate_tolerance)
               .verdict == ContainmentVerdict::Inside;
}

bool certifyRepresentedVolumePhase(
    std::span<const CutInterfaceReferenceSimplex> subcells,
    const geometry::CutQuadratureRule& rule,
    int ambient_dimension,
    Real tolerance,
    bool allow_shortcuts)
{
    return interfaces::certifyRepresentedVolumePhase(
        subcells, rule, ambient_dimension, tolerance, allow_shortcuts);
}

void validateVolumePartition(
    const std::vector<LevelSetGeometryRuleRecord>& records,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy,
    LevelSetGeometryValidationLedger& ledger)
{
    interfaces::validateVolumePartition(records, mesh, policy, ledger);
}

} // namespace snapshot_detail

struct LevelSetGeometrySnapshotReuseCache::State {
    bool valid{false};
    // Context of the previous build.  A record is reused only under the same
    // mesh (object, revisions, communicator) and the same policy.
    const assembly::IMeshAccess* mesh{nullptr};
    int rank{0};
    int size{0};
    int dimension{0};
    GlobalIndex cell_count{0};
    LevelSetGeometryLocalMeshRevision mesh_revision{};
    LevelSetGeometrySnapshotPolicy policy{};
    // The previous snapshot, whose records are the reuse templates.  The
    // cache does not keep it alive: once every owner (typically the
    // installed integration context) has released it, nothing is reused.
    std::weak_ptr<const LevelSetGeometrySnapshot> snapshot{};
    // Parallel to snapshot->rules().
    std::vector<snapshot_reuse_detail::FullCellRecordReplay> replay{};
    // Local cell -> 1 + index of the cell's first volume record (0: none).
    std::vector<std::uint32_t> first_volume_record_by_cell{};
    // The records of the latest released snapshot of this cache (see
    // ReleasedRecordStorage); a snapshot holds it weakly.
    std::shared_ptr<snapshot_reuse_detail::ReleasedRecordStorage>
        released_records{
            std::make_shared<snapshot_reuse_detail::ReleasedRecordStorage>()};
};

LevelSetGeometrySnapshotReuseCache::LevelSetGeometrySnapshotReuseCache()
    : state_(std::make_unique<State>())
{
}

LevelSetGeometrySnapshotReuseCache::~LevelSetGeometrySnapshotReuseCache() =
    default;

LevelSetGeometrySnapshotReuseCache::LevelSetGeometrySnapshotReuseCache(
    LevelSetGeometrySnapshotReuseCache&&) noexcept = default;

LevelSetGeometrySnapshotReuseCache&
LevelSetGeometrySnapshotReuseCache::operator=(
    LevelSetGeometrySnapshotReuseCache&&) noexcept = default;

void LevelSetGeometrySnapshotReuseCache::clear() noexcept
{
    if (!state_) {
        state_ = std::make_unique<State>();
    }
    *state_ = State{};
    last_build_ = Statistics{};
}

bool LevelSetGeometrySnapshotReuseCache::empty() const noexcept
{
    return !state_ || !state_->valid;
}

namespace {

[[nodiscard]] bool samePolicyBits(const LevelSetGeometrySnapshotPolicy& a,
                                  const LevelSetGeometrySnapshotPolicy& b) noexcept
{
    return sameRealBits(a.tolerance, b.tolerance) &&
           sameRealBits(a.minimum_retained_volume_fraction,
                        b.minimum_retained_volume_fraction) &&
           a.minimum_achieved_quadrature_order ==
               b.minimum_achieved_quadrature_order &&
           a.require_complete_exterior_boundary_partition ==
               b.require_complete_exterior_boundary_partition &&
           a.classification_only_full_cell_side ==
               b.classification_only_full_cell_side &&
           a.classification_only_full_cells_on_both_sides ==
               b.classification_only_full_cells_on_both_sides &&
           a.interface_retention_side == b.interface_retention_side;
}

[[nodiscard]] bool reuseContextMatches(
    const LevelSetGeometrySnapshotReuseCache::State& state,
    const LevelSetGeometrySnapshot* templates,
    const assembly::IMeshAccess& mesh,
    const LevelSetGeometrySnapshotPolicy& policy)
{
    return state.valid && templates != nullptr &&
           mesh.revisionTrackingAvailable() && state.mesh == &mesh &&
           state.rank == mesh.parallelRank() &&
           state.size == mesh.parallelSize() &&
           state.dimension == mesh.dimension() &&
           state.cell_count == mesh.numCells() &&
           state.mesh_revision ==
               LevelSetGeometryLocalMeshRevision{
                   .mesh_geometry_revision = mesh.geometryRevision(),
                   .mesh_topology_revision = mesh.topologyRevision(),
                   .ownership_revision = mesh.ownershipRevision(),
                   .numbering_revision = mesh.numberingRevision(),
               } &&
           samePolicyBits(state.policy, policy) &&
           state.replay.size() == templates->rules().size() &&
           state.first_volume_record_by_cell.size() ==
               static_cast<std::size_t>(mesh.numCells());
}

[[nodiscard]] bool isFullCellVolumeRecord(
    const LevelSetGeometryRuleRecord& record) noexcept
{
    return volumeRole(record.role) &&
           record.reference_rule.kind == geometry::CutQuadratureKind::Volume &&
           record.reference_rule.full_cell_equivalent;
}

// The previous build's record of the full-cell volume rule `rule` (whose
// identity addRule() has completed), when every input of addRule() and of
// the content-only validation is the same, otherwise null.
[[nodiscard]] std::size_t findReusableFullCellRecord(
    const LevelSetGeometrySnapshotReuseCache::State& state,
    const std::vector<LevelSetGeometryRuleRecord>& templates,
    const geometry::CutQuadratureRule& rule,
    const CutInterfaceVolumeRegion& region,
    bool classification_only)
{
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    const auto cell = rule.provenance.parent_entity;
    if (cell < 0 ||
        static_cast<std::size_t>(cell) >=
            state.first_volume_record_by_cell.size()) {
        return none;
    }
    const auto first = state.first_volume_record_by_cell[
        static_cast<std::size_t>(cell)];
    if (first == 0u) {
        return none;
    }
    const auto source_topology_key = volumeSourceTopologyKey(region);
    for (std::size_t index = first - 1u; index < templates.size(); ++index) {
        const auto& candidate = templates[index];
        if (!volumeRole(candidate.role) ||
            candidate.reference_rule.provenance.parent_entity != cell) {
            break;
        }
        if (state.replay[index].reusable &&
            isFullCellVolumeRecord(candidate) &&
            candidate.classification_only == classification_only &&
            candidate.retention == LevelSetGeometryRetention::Retained &&
            candidate.construction_observation ==
                region.construction_observation &&
            candidate.source_topology_key == source_topology_key &&
            sameRuleExceptPointsAndRevisionStamps(rule,
                                                  candidate.reference_rule)) {
            return index;
        }
    }
    return none;
}

// The record findReusableFullCellRecord() selects for the full-cell volume
// region `region`, found without its rule, or none.  The scan stops at the
// first record that passes every test of findReusableFullCellRecord() but the
// rule test, and returns it when `region` equals the region that record was
// built from or matched in the previous build (template_regions, the previous
// snapshot's domain) except for the stamps a carried region receives
// (VolumeRegionBits::ExceptCarriedStamps), under the same request except for
// the source value revision (the caller checks it).  Then the rule of
// `region` equals the rule of that region except for the revision stamps, so
// it passes the rule test as the region's rule does: a built record by
// construction, a reused one because the test selected it.  Otherwise
// findReusableFullCellRecord() decides.
[[nodiscard]] std::size_t findCarriedFullCellRecord(
    const LevelSetGeometrySnapshotReuseCache::State& state,
    const std::vector<LevelSetGeometryRuleRecord>& templates,
    const std::vector<CutInterfaceVolumeRegion>& template_regions,
    const CutInterfaceVolumeRegion& region,
    bool classification_only)
{
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    const auto cell = region.parent_cell;
    if (cell < 0 ||
        static_cast<std::size_t>(cell) >=
            state.first_volume_record_by_cell.size()) {
        return none;
    }
    const auto first = state.first_volume_record_by_cell[
        static_cast<std::size_t>(cell)];
    if (first == 0u) {
        return none;
    }
    const auto source_topology_key = volumeSourceTopologyKey(region);
    for (std::size_t index = first - 1u; index < templates.size(); ++index) {
        const auto& candidate = templates[index];
        if (!volumeRole(candidate.role) ||
            candidate.reference_rule.provenance.parent_entity != cell) {
            break;
        }
        const auto& replay = state.replay[index];
        if (replay.reusable && isFullCellVolumeRecord(candidate) &&
            candidate.classification_only == classification_only &&
            candidate.retention == LevelSetGeometryRetention::Retained &&
            candidate.construction_observation ==
                region.construction_observation &&
            candidate.source_topology_key == source_topology_key) {
            return replay.source_region < template_regions.size() &&
                           sameCutInterfaceVolumeRegionBits(
                               region,
                               template_regions[replay.source_region],
                               VolumeRegionBits::ExceptCarriedStamps)
                       ? index
                       : none;
        }
    }
    return none;
}

// The domain requests of two builds agree in everything a volume rule reads
// except the source value revision (Real values by their bits).
[[nodiscard]] bool sameRequestExceptSourceValueRevision(
    const CutInterfaceDomainRequest& a,
    const CutInterfaceDomainRequest& b)
{
    auto a_at_b_revision = a;
    a_at_b_revision.source.value_revision = b.source.value_revision;
    return a_at_b_revision == b && sameRealBits(a.isovalue, b.isovalue) &&
           sameRealBits(a.tolerance, b.tolerance) &&
           sameRealBits(a.implicit_cut_root_tolerance,
                        b.implicit_cut_root_tolerance) &&
           sameRealBits(a.implicit_cut_root_coordinate_tolerance,
                        b.implicit_cut_root_coordinate_tolerance);
}

// Gives a copied full-cell record the revision-dependent identities that
// addRule() derives from a rule with these revision stamps.
void restampReusedFullCellRecord(LevelSetGeometryRuleRecord& record,
                                 std::uint64_t cut_topology_revision,
                                 std::uint64_t source_stable_id,
                                 std::uint64_t source_value_revision,
                                 std::uint64_t level_set_snapshot_revision_key)
{
    auto& provenance = record.reference_rule.provenance;
    provenance.cut_topology_revision = cut_topology_revision;
    provenance.source_stable_id = source_stable_id;
    provenance.source_value_revision = source_value_revision;
    provenance.level_set_snapshot_revision_key =
        level_set_snapshot_revision_key;
    auto& physical = record.physical_rule;
    physical.source_stable_id = provenance.source_stable_id;
    physical.cut_topology_revision = provenance.cut_topology_revision;
    physical.source_value_revision = provenance.source_value_revision;
    physical.level_set_snapshot_revision_key =
        provenance.level_set_snapshot_revision_key;
    record.source_fragment_stable_ids.clear();
    if (provenance.source_stable_id != 0u) {
        record.source_fragment_stable_ids.push_back(
            provenance.source_stable_id);
    }
    record.component_id = stableComponentId(
        record.source_fragment_stable_ids, provenance.cut_topology_revision);
}

// Gives every container of `record` the capacity a copy of the record has:
// a vector its size, a string its length or its local buffer.  A record
// assigned into the storage of a released one keeps that storage's larger
// capacities; fitted, it holds, and reports through
// LevelSetGeometrySnapshot::residentBytes(), the storage of a copy, so nothing
// a build reports depends on the storage it reused.  A container whose
// capacity already fits keeps its storage.  These are the containers
// residentBytes() counts; a container added to the record joins both.
void fitRecordStorageToCopy(LevelSetGeometryRuleRecord& record)
{
    auto& rule = record.reference_rule;
    auto& provenance = rule.provenance;
    rule.points.shrink_to_fit();
    for (auto* text : {&rule.policy.name,
                       &provenance.embedded_geometry_id,
                       &provenance.cut_topology_id,
                       &provenance.implicit_geometry_mode,
                       &provenance.implicit_quadrature_backend,
                       &provenance.selected_implicit_quadrature_backend,
                       &provenance.implicit_fallback_policy,
                       &provenance.implicit_fallback_status,
                       &provenance.geometry_tangent_policy,
                       &rule.provenance_id,
                       &record.topology_id}) {
        text->shrink_to_fit();
    }
    record.physical_rule.points.shrink_to_fit();
    record.source_fragment_stable_ids.shrink_to_fit();
    record.moment_certificate.moments.shrink_to_fit();
}

// The same, with the stamps of `rule`.
void restampReusedFullCellRecord(LevelSetGeometryRuleRecord& record,
                                 const geometry::CutQuadratureRule& rule)
{
    restampReusedFullCellRecord(
        record,
        rule.provenance.cut_topology_revision,
        rule.provenance.source_stable_id,
        rule.provenance.source_value_revision,
        rule.provenance.level_set_snapshot_revision_key);
}

// The same, with the stamps toCutQuadratureRuleWithoutPoints() gives the
// rule of `region` under `request` (the region's stable id as the
// cut-topology revision and the source stable id, the request's source value
// revision, no snapshot key yet).
void restampReusedFullCellRecord(LevelSetGeometryRuleRecord& record,
                                 const CutInterfaceVolumeRegion& region,
                                 const CutInterfaceDomainRequest& request)
{
    restampReusedFullCellRecord(record,
                                region.stable_id,
                                region.stable_id,
                                request.source.value_revision,
                                /*level_set_snapshot_revision_key=*/0u);
}

// interface_domain.volumeQuadratureRules() without the points of
// full-cell-equivalent rules, which addRule() replaces by the parent-cell
// rule before reading them.
[[nodiscard]] std::vector<geometry::CutQuadratureRule> snapshotVolumeRules(
    const LevelSetInterfaceDomain& domain)
{
    return domain.volumeQuadratureRules(
        [](const CutInterfaceVolumeRegion& region) noexcept {
            return region.full_cell_equivalent;
        });
}

} // namespace

std::uint64_t levelSetGeometrySourceTopologyKey(
    const CutInterfaceFragment& fragment,
    ElementType parent_element_type,
    Real tolerance)
{
    return interfaceSourceTopologyKey(
        fragment, parent_element_type, tolerance);
}

bool LevelSetGeometryRevision::complete() const noexcept
{
    return !source_id.empty() && !domain_id.empty() && interface_marker >= 0 &&
           source_value_revision != 0u && snapshot_revision_key != 0u;
}

bool LevelSetGeometryRevision::sameSourceState(
    const LevelSetGeometryRevision& other) const noexcept
{
    return source_id == other.source_id && domain_id == other.domain_id &&
           interface_marker == other.interface_marker &&
           isovalue == other.isovalue &&
           source_layout_revision == other.source_layout_revision &&
           source_value_revision == other.source_value_revision &&
           mesh_geometry_revision == other.mesh_geometry_revision &&
           mesh_topology_revision == other.mesh_topology_revision &&
           ownership_revision == other.ownership_revision &&
           numbering_revision == other.numbering_revision &&
           quadrature_policy_key == other.quadrature_policy_key &&
           coefficient_classification_policy ==
               other.coefficient_classification_policy &&
           coefficient_classification_band ==
               other.coefficient_classification_band;
}

LevelSetGeometrySnapshot::LevelSetGeometrySnapshot(
    LevelSetGeometryRevision revision,
    LevelSetGeometryLocalMeshRevision local_mesh_revision,
    LevelSetGeometrySnapshotPolicy policy,
    LevelSetInterfaceDomain interface_domain,
    std::vector<GeneratedInterfaceBoundaryIntersectionDomain> contact_domains,
    std::vector<GeneratedActiveBoundaryDomain> active_boundary_domains,
    std::vector<LevelSetGeometryRuleRecord> rules,
    LevelSetGeometryValidationLedger ledger)
    : revision_(std::move(revision))
    , local_mesh_revision_(local_mesh_revision)
    , policy_(policy)
    , interface_domain_(std::move(interface_domain))
    , contact_domains_(std::move(contact_domains))
    , active_boundary_domains_(std::move(active_boundary_domains))
    , rules_(std::move(rules))
    , ledger_(ledger)
{
}

const LevelSetGeometryRevision&
LevelSetGeometrySnapshot::revision() const noexcept
{
    return revision_;
}

const LevelSetGeometryLocalMeshRevision&
LevelSetGeometrySnapshot::localMeshRevision() const noexcept
{
    return local_mesh_revision_;
}

const LevelSetGeometrySnapshotPolicy&
LevelSetGeometrySnapshot::policy() const noexcept
{
    return policy_;
}

const LevelSetInterfaceDomain&
LevelSetGeometrySnapshot::interfaceDomain() const noexcept
{
    return interface_domain_;
}

const std::vector<GeneratedInterfaceBoundaryIntersectionDomain>&
LevelSetGeometrySnapshot::contactDomains() const noexcept
{
    return contact_domains_;
}

const std::vector<GeneratedActiveBoundaryDomain>&
LevelSetGeometrySnapshot::activeBoundaryDomains() const noexcept
{
    return active_boundary_domains_;
}

const std::vector<LevelSetGeometryRuleRecord>&
LevelSetGeometrySnapshot::rules() const noexcept
{
    return rules_;
}

const LevelSetGeometryValidationLedger&
LevelSetGeometrySnapshot::ledger() const noexcept
{
    return ledger_;
}

std::size_t ownedSnapshotRulePointCount(
    const LevelSetGeometrySnapshot& snapshot,
    LevelSetGeometryRuleRole role,
    const assembly::IMeshAccess* mesh)
{
    std::size_t count = 0u;
    forEachOwnedRetainedRule(snapshot, [&](const LevelSetGeometryRuleRecord& stored_record) {
        if (stored_record.role != role) {
            return;
        }
        std::optional<LevelSetGeometryRuleRecord> rematerialized;
        const auto& record = integrationRecord(
            stored_record, mesh, rematerialized, "level-set snapshot quadrature-point count");
        if (record.reference_rule.points.size() !=
            record.physical_rule.points.size()) {
            throw std::invalid_argument(
                "level-set snapshot quadrature-point count found mismatched reference and physical rule points");
        }
        count += record.physical_rule.points.size();
    });
    return count;
}

std::vector<int> snapshotBoundaryMarkers(const LevelSetGeometrySnapshot& snapshot)
{
    std::vector<int> markers;
    markers.reserve(snapshot.contactDomains().size() +
                    snapshot.activeBoundaryDomains().size());
    for (const auto& contact : snapshot.contactDomains()) {
        markers.push_back(contact.boundaryMarker());
    }
    for (const auto& active : snapshot.activeBoundaryDomains()) {
        markers.push_back(active.request().boundary_marker);
    }
    std::sort(markers.begin(), markers.end());
    markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
    return markers;
}

std::vector<int> activeSideBoundaryMarkers(
    const LevelSetGeometrySnapshot& snapshot,
    geometry::CutIntegrationSide side,
    std::span<const int> declared,
    const SnapshotMarkerTexts& texts)
{
    std::vector<int> markers = snapshotBoundaryMarkers(snapshot);
    markers.insert(markers.end(), declared.begin(), declared.end());
    const auto exterior_role = activeExteriorBoundaryRole(side);
    forEachOwnedRetainedRule(snapshot, [&](const LevelSetGeometryRuleRecord& record) {
        if (record.role == exterior_role) {
            if (record.physical_boundary_marker < 0) {
                throw std::invalid_argument(
                    std::string(texts.exterior_boundary_rule_without_marker));
            }
            markers.push_back(record.physical_boundary_marker);
        } else if (record.role == LevelSetGeometryRuleRole::Contact) {
            if (record.physical_boundary_marker < 0) {
                throw std::invalid_argument(
                    std::string(texts.contact_rule_without_marker));
            }
            markers.push_back(record.physical_boundary_marker);
        }
    });
    std::sort(markers.begin(), markers.end());
    markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
    return markers;
}

LevelSetGeometryRuleRecord materializeLevelSetGeometryRuleRecord(
    const LevelSetGeometryRuleRecord& record,
    const assembly::IMeshAccess& mesh)
{
    return materializeClassificationOnlyRecord(record, mesh);
}

namespace {

LevelSetGeometryRuleRecord materializeClassificationOnlyRecord(
    const LevelSetGeometryRuleRecord& record,
    const assembly::IMeshAccess& mesh)
{
    if (!record.classification_only) {
        return record;
    }
    if (!volumeRole(record.role) ||
        record.reference_rule.kind != geometry::CutQuadratureKind::Volume ||
        !record.reference_rule.full_cell_equivalent) {
        throw std::invalid_argument(
            "classification-only level-set record is not a full-cell volume rule");
    }
    LevelSetGeometryRuleRecord result = record;
    result.classification_only = false;
    result.classification_only_content_digest = 0u;
    materializeAuthoritativeFullCellPoints(
        result.reference_rule, mesh, std::nullopt);
    result.moment_certificate.moments =
        makeParentCellMomentCertificate(mesh, result.reference_rule).moments;
    result.physical_rule =
        geometry::mapCutQuadratureRuleToPhysical(mesh, result.reference_rule);
    result.physical_rule.level_set_snapshot_revision_key =
        record.physical_rule.level_set_snapshot_revision_key;
    if (result.physical_rule.physical_measure !=
            record.physical_rule.physical_measure ||
        ruleContentDigest(result) !=
            record.classification_only_content_digest) {
        throw std::invalid_argument(
            "classification-only level-set record does not rematerialize on this mesh");
    }
    return result;
}

} // namespace

std::uint64_t levelSetGeometryRuleContentDigest(
    const LevelSetGeometryRuleRecord& record) noexcept
{
    return ruleContentDigest(record);
}

std::vector<const LevelSetGeometryRuleRecord*>
LevelSetGeometrySnapshot::retainedRules(
    LevelSetGeometryRuleRole role) const
{
    std::vector<const LevelSetGeometryRuleRecord*> result;
    for (const auto& rule : rules_) {
        if (rule.role == role &&
            rule.retention == LevelSetGeometryRetention::Retained) {
            result.push_back(&rule);
        }
    }
    return result;
}

std::size_t LevelSetGeometrySnapshot::residentBytes() const noexcept
{
    std::size_t bytes = sizeof(*this);
    bytes += revision_.source_id.capacity() + revision_.domain_id.capacity();
    const auto add_source = [&bytes](const LevelSetInterfaceSource& source) {
        bytes += source.evaluator_id.capacity();
    };
    const auto& interface_request = interface_domain_.request();
    add_source(interface_request.source);
    bytes += interface_request.generated_domain_id.capacity();
    bytes += interface_request.implicit_geometry_mode.capacity();
    bytes += interface_request.implicit_quadrature_backend.capacity();
    bytes += interface_request.implicit_fallback_policy.capacity();
    bytes += interface_request.implicit_fallback_status.capacity();
    bytes += interface_request.required_implicit_cut_backend_qualification.capacity();
    bytes += interface_request.geometry_tangent_policy.capacity();
    bytes += interface_domain_.fragments().capacity() *
             sizeof(CutInterfaceFragment);
    for (const auto& fragment : interface_domain_.fragments()) {
        bytes += fragment.topology_id.capacity();
        bytes += fragment.implicit_quadrature_backend.capacity();
        bytes += fragment.implicit_fallback_status.capacity();
        bytes += fragment.branch_id.capacity();
        bytes += fragment.conditioning_diagnostic.capacity();
        bytes += fragment.vertices.capacity() * sizeof(CutInterfaceVertex);
        bytes += fragment.quadrature_points.capacity() *
                 sizeof(CutInterfaceQuadraturePoint);
        bytes += fragment.moment_certificate_points.capacity() *
                 sizeof(CutInterfaceQuadraturePoint);
    }
    bytes += interface_domain_.volumeRegions().capacity() *
             sizeof(CutInterfaceVolumeRegion);
    for (const auto& region : interface_domain_.volumeRegions()) {
        bytes += region.topology_id.capacity();
        bytes += region.implicit_quadrature_backend.capacity();
        bytes += region.implicit_fallback_status.capacity();
        bytes += region.boundary_moments.capacity() * sizeof(LevelSetGeometryMonomialMoment);
        bytes += region.reference_subcells.capacity() *
                 sizeof(CutInterfaceReferenceSimplex);
        bytes += region.quadrature_points.capacity() *
                 sizeof(geometry::CutQuadraturePoint);
    }
    bytes += interface_domain_.sensitivityRecords().capacity() *
             sizeof(GeneratedInterfaceSensitivityRecord);
    for (const auto& record : interface_domain_.sensitivityRecords()) {
        bytes += record.target_kind.capacity();
        bytes += record.construction_policy.capacity();
        bytes += record.provenance_id.capacity();
        bytes += record.parent_geometry_dofs.capacity() * sizeof(MeshIndex);
        bytes += record.samples.capacity() *
                 sizeof(GeneratedInterfaceSensitivitySample);
        for (const auto& sample : record.samples) {
            bytes += sample.influencing_parent_geometry_dofs.capacity() *
                     sizeof(MeshIndex);
            bytes += sample.shape_values.capacity() * sizeof(Real);
            bytes += sample.shape_gradients.capacity() *
                     sizeof(std::array<Real, 3>);
        }
    }
    bytes += contact_domains_.capacity() *
             sizeof(GeneratedInterfaceBoundaryIntersectionDomain);
    for (const auto& domain : contact_domains_) {
        bytes += domain.vertexTopologyBytes();
        add_source(domain.request().source);
        bytes += domain.request().generated_domain_id.capacity();
        bytes += domain.fragments().capacity() *
                 sizeof(GeneratedInterfaceBoundaryIntersectionFragment);
        for (const auto& fragment : domain.fragments()) {
            bytes += fragment.represented_implicit_geometry_mode.capacity();
            bytes += fragment.represented_implicit_quadrature_backend.capacity();
            bytes += fragment.represented_implicit_fallback_status.capacity();
            bytes += fragment.topology_id.capacity();
            bytes += fragment.diagnostic.capacity();
            bytes += fragment.vertices.capacity() *
                     sizeof(std::array<Real, 3>);
            bytes += fragment.quadrature_points.capacity() *
                     sizeof(GeneratedInterfaceBoundaryIntersectionQuadraturePoint);
        }
    }
    bytes += active_boundary_domains_.capacity() *
             sizeof(GeneratedActiveBoundaryDomain);
    for (const auto& domain : active_boundary_domains_) {
        add_source(domain.request().source);
        bytes += domain.request().generated_domain_id.capacity();
        bytes += domain.fragments().capacity() *
                 sizeof(GeneratedActiveBoundaryFragment);
        for (const auto& fragment : domain.fragments()) {
            bytes += fragment.source_contact_stable_ids.capacity() *
                     sizeof(std::uint64_t);
            bytes += fragment.source_interface_stable_ids.capacity() *
                     sizeof(std::uint64_t);
            bytes += fragment.represented_implicit_geometry_mode.capacity();
            bytes += fragment.represented_implicit_quadrature_backend.capacity();
            bytes += fragment.represented_implicit_fallback_status.capacity();
            bytes += fragment.topology_id.capacity();
            bytes += fragment.vertices.capacity() *
                     sizeof(std::array<Real, 3>);
            bytes += fragment.quadrature_points.capacity() *
                     sizeof(geometry::CutQuadraturePoint);
        }
    }
    bytes += rules_.capacity() * sizeof(LevelSetGeometryRuleRecord);
    // The containers of a record (fitRecordStorageToCopy() fits these).
    for (const auto& rule : rules_) {
        bytes += rule.reference_rule.points.capacity() *
                 sizeof(geometry::CutQuadraturePoint);
        bytes += rule.physical_rule.points.capacity() *
                 sizeof(geometry::MappedCutQuadraturePoint);
        bytes += rule.source_fragment_stable_ids.capacity() *
                 sizeof(std::uint64_t);
        bytes += rule.moment_certificate.moments.capacity() *
                 sizeof(LevelSetGeometryMonomialMoment);
        bytes += rule.topology_id.capacity();
        bytes += rule.reference_rule.policy.name.capacity();
        bytes += rule.reference_rule.provenance.embedded_geometry_id.capacity();
        bytes += rule.reference_rule.provenance.cut_topology_id.capacity();
        bytes += rule.reference_rule.provenance.implicit_geometry_mode.capacity();
        bytes += rule.reference_rule.provenance.implicit_quadrature_backend.capacity();
        bytes += rule.reference_rule.provenance.selected_implicit_quadrature_backend.capacity();
        bytes += rule.reference_rule.provenance.implicit_fallback_policy.capacity();
        bytes += rule.reference_rule.provenance.implicit_fallback_status.capacity();
        bytes += rule.reference_rule.provenance.geometry_tangent_policy.capacity();
        bytes += rule.reference_rule.provenance_id.capacity();
    }
    return bytes;
}

std::shared_ptr<const LevelSetGeometrySnapshot>
buildLevelSetGeometrySnapshot(
    LevelSetInterfaceDomain interface_domain,
    std::vector<GeneratedInterfaceBoundaryIntersectionDomain> contact_domains,
    std::vector<GeneratedActiveBoundaryDomain> active_boundary_domains,
    const assembly::IMeshAccess& mesh,
    LevelSetGeometrySnapshotPolicy policy,
    LevelSetGeometryScalarEvaluator scalar,
    std::string domain_id,
    LevelSetGeometryOwnershipCollective ownership_collective)
{
    return buildLevelSetGeometrySnapshot(std::move(interface_domain),
                                            std::move(contact_domains),
                                            std::move(active_boundary_domains),
                                            mesh,
                                            std::move(policy),
                                            std::move(scalar),
                                            std::move(domain_id),
                                            std::move(ownership_collective),
                                            nullptr,
                                            1);
}

std::shared_ptr<const LevelSetGeometrySnapshot>
buildLevelSetGeometrySnapshot(
    LevelSetInterfaceDomain interface_domain,
    std::vector<GeneratedInterfaceBoundaryIntersectionDomain> contact_domains,
    std::vector<GeneratedActiveBoundaryDomain> active_boundary_domains,
    const assembly::IMeshAccess& mesh,
    LevelSetGeometrySnapshotPolicy policy,
    LevelSetGeometryScalarEvaluator scalar,
    std::string domain_id,
    LevelSetGeometryOwnershipCollective ownership_collective,
    LevelSetGeometrySnapshotReuseCache* reuse_cache,
    int threads)
{
    if (!interface_domain.request().valid() || !(policy.tolerance > Real{0.0}) ||
        !(policy.minimum_retained_volume_fraction > Real{0.0}) ||
        !(policy.minimum_retained_volume_fraction < Real{1.0}) ||
        policy.minimum_achieved_quadrature_order < 0 ||
        policy.classification_only_full_cell_side ==
            geometry::CutIntegrationSide::Interface ||
        policy.interface_retention_side ==
            geometry::CutIntegrationSide::Interface) {
        throw std::invalid_argument(
            "level-set geometry snapshot received an invalid domain or policy");
    }
    if (mesh.parallelSize() < 1 || mesh.parallelRank() < 0 ||
        mesh.parallelRank() >= mesh.parallelSize() ||
        (mesh.parallelSize() > 1 && !mesh.globalEntityIdsAvailable())) {
        throw std::invalid_argument(
            "level-set geometry snapshot requires valid communicator metadata and distributed global entity ids");
    }
    if (mesh.revisionTrackingAvailable() &&
        (interface_domain.request().mesh_geometry_revision !=
             mesh.geometryRevision() ||
         interface_domain.request().mesh_topology_revision !=
             mesh.topologyRevision() ||
         interface_domain.request().ownership_revision !=
             mesh.ownershipRevision())) {
        throw std::invalid_argument(
            "level-set geometry request does not match the current mesh revision");
    }
    auto revision = makeRevision(interface_domain, mesh, std::move(domain_id));
    const LevelSetGeometryLocalMeshRevision local_mesh_revision{
        .mesh_geometry_revision = mesh.geometryRevision(),
        .mesh_topology_revision = mesh.topologyRevision(),
        .ownership_revision = mesh.ownershipRevision(),
        .numbering_revision = mesh.numberingRevision(),
    };
    LevelSetGeometryValidationLedger ledger;
    std::vector<LevelSetGeometryRuleRecord> records;

    requireUniqueAuthoritativeSourceIds(interface_domain);
    requireCompleteAuthoritativeCutFamilies(interface_domain);
    // With a reuse cache, the records of full-cell volume rules whose inputs
    // match the previous build are copied (see
    // LevelSetGeometrySnapshotReuseCache); record_replay keeps what the
    // next build needs to reuse this build's records, and record_reused marks
    // the copied ones.  Without a cache this function runs unchanged.
    const bool reuse = reuse_cache != nullptr;
    const auto reuse_templates =
        reuse ? reuse_cache->state().snapshot.lock()
              : std::shared_ptr<const LevelSetGeometrySnapshot>{};
    const bool reuse_context_matches =
        reuse && reuseContextMatches(reuse_cache->state(),
                                     reuse_templates.get(),
                                     mesh,
                                     policy);
    LevelSetGeometrySnapshotReuseCache::Statistics reuse_statistics;
    // The records of the cache's latest released snapshot: the copy of a
    // reused record is assigned into the released record of the same index
    // (the released snapshot and the template order their records alike),
    // keeping its storage.  The records not taken are freed with this build.
    std::vector<LevelSetGeometryRuleRecord> released_records;
    if (reuse) {
        auto& storage = *reuse_cache->state().released_records;
        const std::lock_guard<std::mutex> lock(storage.mutex);
        released_records.swap(storage.records);
    }
    if (!reuse_context_matches) {
        std::vector<LevelSetGeometryRuleRecord>().swap(released_records);
    }
    const auto released_taken =
        std::make_unique<std::atomic<bool>[]>(released_records.size());
    reuse_statistics.context_matched = reuse_context_matches;
    std::vector<snapshot_reuse_detail::FullCellRecordReplay> record_replay;
    std::vector<unsigned char> record_reused;
    FullCellReferencePoints full_cell_reference_points;
    const auto pruned_phases = interface_domain.prunedVolumePhases(
        policy.minimum_retained_volume_fraction);
    const auto retention_for = [&](MeshIndex parent, geometry::CutIntegrationSide side) {
        return pruned_phases.contains({parent, side})
            ? LevelSetGeometryRetention::PrunedSmallVolume : LevelSetGeometryRetention::Retained;
    };
    // When the reuse context matches, the volume rules are materialized one
    // at a time, as their records need them, in the order
    // volumeQuadratureRules() gives them (volume_rule_regions), so that a
    // region carried unchanged from the previous domain reuses its record
    // without its rule (findCarriedFullCellRecord()).  Every other build
    // materializes them up front, as before; so does a build whose volume
    // order makes materialization throw, so that it throws where it did.
    std::vector<const CutInterfaceVolumeRegion*> volume_rule_regions;
    bool lazy_volume_rules = false;
    if (reuse_context_matches &&
        interface_domain.request().resolvedVolumeQuadratureOrder() >= 0) {
        if (auto order = interface_domain.volumeRuleRegionOrder()) {
            const auto& regions = interface_domain.volumeRegions();
            volume_rule_regions.reserve(order->size());
            for (const auto index : *order) {
                volume_rule_regions.push_back(&regions[index]);
            }
            lazy_volume_rules = true;
        }
    }
    const bool carry_regions =
        lazy_volume_rules &&
        sameRequestExceptSourceValueRevision(
            reuse_templates->interfaceDomain().request(),
            interface_domain.request());
    std::vector<geometry::CutQuadratureRule> volume_rules;
    if (lazy_volume_rules) {
        volume_rules.resize(volume_rule_regions.size());
    } else {
        volume_rules = reuse ? snapshotVolumeRules(interface_domain)
                             : interface_domain.volumeQuadratureRules();
    }
    // The parent cell, side and full-cell flag of volume rule `index`, which
    // its rule copies from its region.
    const auto volume_rule_parent = [&](std::size_t index) {
        return lazy_volume_rules ? volume_rule_regions[index]->parent_cell
                                 : volume_rules[index].provenance.parent_entity;
    };
    const auto volume_rule_side = [&](std::size_t index) {
        return lazy_volume_rules ? volume_rule_regions[index]->side
                                 : volume_rules[index].side;
    };
    const auto volume_rule_full_cell = [&](std::size_t index) {
        return lazy_volume_rules
                   ? volume_rule_regions[index]->full_cell_equivalent
                   : volume_rules[index].full_cell_equivalent;
    };
    auto interface_rules = interface_domain.interfaceQuadratureRules();
    // Reserve every record up front (contact and exterior-boundary domains
    // yield at most one rule per fragment), so the record array carries no
    // growth slack.
    std::size_t record_capacity = volume_rules.size() + interface_rules.size();
    for (const auto& contact : contact_domains) {
        record_capacity += contact.fragments().size();
    }
    for (const auto& active : active_boundary_domains) {
        record_capacity += active.fragments().size();
    }
    records.reserve(record_capacity);
    if (reuse) {
        record_replay.reserve(record_capacity);
        record_reused.reserve(record_capacity);
    }
    // A full-cell rule of the classification-only side that is the only
    // volume rule of its parent is validated (rule checks, cell moments) and
    // digested as soon as it is materialized, and its points are released
    // before the next rule is built.  The ledger sums keep their order.
    const auto classification_only_side =
        [&policy](geometry::CutIntegrationSide side) {
            return policy.classification_only_full_cells_on_both_sides ||
                   policy.classification_only_full_cell_side == side;
        };
    std::unordered_map<MeshIndex, std::size_t> volume_rules_per_parent;
    if (policy.classification_only_full_cell_side.has_value() ||
        policy.classification_only_full_cells_on_both_sides) {
        volume_rules_per_parent.reserve(volume_rules.size());
        for (std::size_t index = 0; index < volume_rules.size(); ++index) {
            ++volume_rules_per_parent[volume_rule_parent(index)];
        }
    }
    const auto region_by_stable_id =
        firstSourceByStableId(interface_domain.volumeRegions());
    // Rules are computed concurrently in chunks (see
    // FE/Core/DeterministicParallel.h) and appended to the record list in
    // rule order.  A participant other than the caller evaluates the level
    // set through its own copy of the scalar evaluator; without a way to
    // copy it the build is serial.
    const int rule_threads =
        threads > 1 && (!scalar.canEvaluateValue() ||
                        static_cast<bool>(scalar.make_concurrent_copy))
            ? threads
            : 1;
    std::vector<LevelSetGeometryScalarEvaluator> participant_scalars;
    participant_scalars.reserve(static_cast<std::size_t>(rule_threads));
    participant_scalars.push_back(scalar);
    for (int participant = 1; participant < rule_threads; ++participant) {
        participant_scalars.push_back(scalar.canEvaluateValue()
                                          ? scalar.make_concurrent_copy()
                                          : scalar);
    }
    std::vector<FullCellReferencePoints> participant_reference_points(
        static_cast<std::size_t>(rule_threads));
    std::vector<unsigned char> rule_classification_only(volume_rules.size(),
                                                        0u);
    for (std::size_t index = 0; index < volume_rules.size(); ++index) {
        rule_classification_only[index] =
            volume_rule_full_cell(index) &&
                    classification_only_side(volume_rule_side(index)) &&
                    volume_rules_per_parent[volume_rule_parent(index)] == 1u
                ? 1u
                : 0u;
    }
    // What one rule adds: its record (built or copied), the ledger counts of
    // building and validating it, and what the next build may reuse.
    struct VolumeRuleOutcome {
        std::exception_ptr error{};
        bool reused{false};
        bool carried{false};
        bool full_cell{false};
        std::optional<LevelSetGeometryRuleRecord> record{};
        LevelSetGeometryValidationLedger counts{};
        snapshot_reuse_detail::FullCellRecordReplay replay{};
    };
    const auto build_volume_rule = [&](std::size_t rule_index,
                                       VolumeRuleOutcome& outcome,
                                       int participant) {
        auto& rule = volume_rules[rule_index];
        auto& counts = outcome.counts;
        const auto& participant_scalar =
            participant_scalars[static_cast<std::size_t>(participant)];
        auto& reference_points = participant_reference_points[
            static_cast<std::size_t>(participant)];
        const CutInterfaceVolumeRegion* region = nullptr;
        if (lazy_volume_rules) {
            region = volume_rule_regions[rule_index];
        } else {
            region = findSourceByStableId(
                region_by_stable_id, rule.provenance.cut_topology_revision);
            if (region == nullptr) {
                throw std::invalid_argument(
                    "level-set volume rule has no authoritative source region");
            }
        }
        const auto source_region = static_cast<std::size_t>(
            region - interface_domain.volumeRegions().data());
        const bool classification_only =
            rule_classification_only[rule_index] != 0u;
        const bool full_cell_volume_rule =
            lazy_volume_rules
                ? region->full_cell_equivalent
                : rule.kind == geometry::CutQuadratureKind::Volume &&
                      rule.full_cell_equivalent;
        outcome.full_cell = full_cell_volume_rule;
        // Copies the previous build's record `template_index`, re-stamps its
        // identities and adds what addRule() and the record's content-only
        // validation would add.
        const auto reuse_template = [&](std::size_t template_index,
                                        const auto& restamp) {
            const auto& replay = reuse_cache->state().replay[template_index];
            const auto& template_record =
                reuse_templates->rules()[template_index];
            if (template_index < released_records.size() &&
                !released_taken[template_index].exchange(
                    true, std::memory_order_relaxed)) {
                auto& kept = released_records[template_index];
                kept = template_record;
                fitRecordStorageToCopy(kept);
                outcome.record.emplace(std::move(kept));
            } else {
                outcome.record.emplace(template_record);
            }
            auto& record = *outcome.record;
            restamp(record);
            // addRule()'s ledger counts.
            ++counts.rule_count;
            counts.quadrature_point_count += replay.point_count;
            if (record.locally_owned) {
                ++counts.owned_rule_count;
            }
            ++counts.retained_rule_count;
            outcome.replay = replay;
            outcome.replay.source_region = source_region;
            outcome.reused = true;
            if (!classification_only) {
                // Validated in the record loop below.
                return;
            }
            if (!record.moment_certificate.phase_sign_certified &&
                !participant_scalar.canEvaluateValue()) {
                throw std::invalid_argument(
                    "level-set snapshot volume validation requires a scalar value evaluator when source geometry does not certify the represented phase");
            }
            replayFullCellValidationContribution(counts, replay.contribution);
            validateVolumeRecordPhase(
                record,
                reference_points.get(mesh, record.reference_rule),
                revision,
                policy,
                participant_scalar,
                counts);
            record.classification_only_content_digest =
                finishRuleContentDigest(replay.identity_free_digest_state,
                                        record);
        };
        constexpr auto none = std::numeric_limits<std::size_t>::max();
        if (carry_regions && full_cell_volume_rule) {
            const auto template_index = findCarriedFullCellRecord(
                reuse_cache->state(),
                reuse_templates->rules(),
                reuse_templates->interfaceDomain().volumeRegions(),
                *region,
                classification_only);
            if (template_index != none) {
                reuse_template(template_index, [&](auto& record) {
                    restampReusedFullCellRecord(
                        record, *region, interface_domain.request());
                });
                outcome.carried = true;
                return;
            }
        }
        if (lazy_volume_rules) {
            rule = region->full_cell_equivalent
                       ? region->toCutQuadratureRuleWithoutPoints(
                             interface_domain.request())
                       : region->toCutQuadratureRule(
                             interface_domain.request());
        }
        if (reuse_context_matches && full_cell_volume_rule) {
            // addRule() completes the identity before it reads it; the
            // previous records carry completed identities.
            completeAndValidateRuleIdentity(rule, mesh, counts);
            const auto template_index = findReusableFullCellRecord(
                reuse_cache->state(),
                reuse_templates->rules(),
                rule,
                *region,
                classification_only);
            if (template_index != none) {
                reuse_template(template_index, [&](auto& record) {
                    restampReusedFullCellRecord(record, rule);
                });
                return;
            }
        }
        if (reuse) {
            outcome.replay.source_region = source_region;
        }
        auto moment_certificate =
            rule.full_cell_equivalent
                ? makeParentCellMomentCertificate(mesh, rule)
                : makeVolumeRegionMomentCertificate(
                      *region, rule, mesh.dimension(), policy.tolerance);
        outcome.record.emplace(makeRuleRecord(
                counts,
                std::move(rule),
                LevelSetGeometryRuleRole::Interface,
                mesh,
                policy,
                std::move(moment_certificate),
                volumeSourceTopologyKey(*region),
                region->construction_observation,
                /*physical_boundary_marker=*/-1, /*source_ids=*/{}, /*component_id=*/-1,
                retention_for(region->parent_cell, region->side)));
        auto& record = *outcome.record;
        if (reuse && full_cell_volume_rule) {
            outcome.replay.point_count = record.reference_rule.points.size();
        }
        if (!classification_only ||
            record.retention != LevelSetGeometryRetention::Retained) {
            return;
        }
        if (!record.moment_certificate.phase_sign_certified &&
            !participant_scalar.canEvaluateValue()) {
            throw std::invalid_argument(
                "level-set snapshot volume validation requires a scalar value evaluator when source geometry does not certify the represented phase");
        }
        const LevelSetGeometryRuleRecord* const cell_rules[] = {&record};
        if (reuse && full_cell_volume_rule) {
            // Validate into a scratch ledger to record the content-only
            // contribution for the next build, then merge it.
            LevelSetGeometryValidationLedger scratch{};
            validateRule(record,
                         interface_domain,
                         mesh,
                         revision,
                         policy,
                         participant_scalar,
                         scratch);
            validateCellPolynomialMoments(
                cell_rules,
                static_cast<GlobalIndex>(
                    record.reference_rule.provenance.parent_entity),
                record.reference_rule.exact_polynomial_order,
                mesh,
                policy,
                scratch);
            mergeRuleValidationLedger(counts, scratch);
            auto& replay = outcome.replay;
            replay.reusable = onlyContentAndPhaseFieldsChanged(scratch);
            replay.contribution = fullCellValidationContribution(scratch);
            replay.identity_free_digest_state =
                ruleContentWithoutIdentitiesState(record);
            replay.has_identity_free_digest_state = true;
            record.classification_only_content_digest =
                finishRuleContentDigest(replay.identity_free_digest_state,
                                        record);
        } else {
            validateRule(record,
                         interface_domain,
                         mesh,
                         revision,
                         policy,
                         participant_scalar,
                         counts);
            validateCellPolynomialMoments(
                cell_rules,
                static_cast<GlobalIndex>(
                    record.reference_rule.provenance.parent_entity),
                record.reference_rule.exact_polynomial_order,
                mesh,
                policy,
                counts);
            record.classification_only_content_digest =
                ruleContentDigest(record);
        }
        std::vector<geometry::CutQuadraturePoint>().swap(
            record.reference_rule.points);
        std::vector<geometry::MappedCutQuadraturePoint>().swap(
            record.physical_rule.points);
        // The parent-cell certificate depends only on the cell type and the
        // claimed order; its scalar fields stay.
        std::vector<LevelSetGeometryMonomialMoment>().swap(
            record.moment_certificate.moments);
        record.classification_only = true;
    };
    constexpr std::size_t rule_chunk = 4096u;
    std::vector<VolumeRuleOutcome> volume_outcomes;
    for (std::size_t chunk_begin = 0; chunk_begin < volume_rules.size();
         chunk_begin += rule_chunk) {
        const auto chunk_size =
            std::min(rule_chunk, volume_rules.size() - chunk_begin);
        volume_outcomes.clear();
        volume_outcomes.resize(chunk_size);
        deterministicParallelFor(
            chunk_size,
            rule_threads,
            [&](std::size_t k, int participant) {
                try {
                    build_volume_rule(
                        chunk_begin + k, volume_outcomes[k], participant);
                } catch (...) {
                    volume_outcomes[k].error = std::current_exception();
                }
            },
            /*block_size=*/32u,
            /*min_parallel_items=*/256u);
        for (auto& outcome : volume_outcomes) {
            if (outcome.error) {
                std::rethrow_exception(outcome.error);
            }
            records.push_back(std::move(*outcome.record));
            mergeScratchLedger(ledger, outcome.counts);
            if (!reuse) {
                continue;
            }
            record_replay.push_back(std::move(outcome.replay));
            record_reused.push_back(outcome.reused ? 1u : 0u);
            if (outcome.reused) {
                ++reuse_statistics.full_cell_records_reused;
                if (outcome.carried) {
                    ++reuse_statistics.full_cell_records_carried;
                }
            } else if (outcome.full_cell) {
                ++reuse_statistics.full_cell_records_built;
            } else {
                ++reuse_statistics.other_records_built;
            }
        }
    }
    const auto phase_retention = [&](const geometry::CutQuadratureRule& rule) {
        return policy.interface_retention_side
            ? retention_for(rule.provenance.parent_entity, *policy.interface_retention_side)
            : LevelSetGeometryRetention::Retained;
    };
    const auto fragment_by_stable_id =
        firstSourceByStableId(interface_domain.fragments());
    struct InterfaceRuleOutcome {
        std::exception_ptr error{};
        std::optional<LevelSetGeometryRuleRecord> record{};
        LevelSetGeometryValidationLedger counts{};
    };
    std::vector<InterfaceRuleOutcome> interface_outcomes;
    for (std::size_t chunk_begin = 0; chunk_begin < interface_rules.size();
         chunk_begin += rule_chunk) {
        const auto chunk_size =
            std::min(rule_chunk, interface_rules.size() - chunk_begin);
        interface_outcomes.clear();
        interface_outcomes.resize(chunk_size);
        deterministicParallelFor(
            chunk_size,
            rule_threads,
            [&](std::size_t k, int) {
                auto& outcome = interface_outcomes[k];
                try {
                    auto& rule = interface_rules[chunk_begin + k];
                    const auto* const fragment = findSourceByStableId(
                        fragment_by_stable_id,
                        rule.provenance.cut_topology_revision);
                    if (fragment == nullptr) {
                        throw std::invalid_argument(
                            "level-set interface rule has no authoritative source fragment");
                    }
                    auto moment_certificate =
                        makeInterfaceFragmentMomentCertificate(
                            *fragment, rule, mesh.dimension());
                    const auto retention = phase_retention(rule);
                    outcome.record.emplace(makeRuleRecord(
                            outcome.counts,
                            std::move(rule),
                            LevelSetGeometryRuleRole::Interface,
                            mesh,
                            policy,
                            std::move(moment_certificate),
                            interfaceSourceTopologyKey(
                                *fragment,
                                mesh.getCellType(fragment->parent_cell),
                                policy.tolerance),
                            fragment->construction_observation,
                            /*physical_boundary_marker=*/-1,
                            /*source_ids=*/{},
                            /*component_id=*/-1,
                            retention));
                } catch (...) {
                    outcome.error = std::current_exception();
                }
            },
            /*block_size=*/8u,
            /*min_parallel_items=*/64u);
        for (auto& outcome : interface_outcomes) {
            if (outcome.error) {
                std::rethrow_exception(outcome.error);
            }
            records.push_back(std::move(*outcome.record));
            mergeScratchLedger(ledger, outcome.counts);
        }
    }

    std::map<int, const GeneratedInterfaceBoundaryIntersectionDomain*>
        contact_by_boundary;
    for (const auto& contact : contact_domains) {
        requireContactRevision(contact, revision);
        const auto [iterator, inserted] = contact_by_boundary.emplace(
            contact.boundaryMarker(), &contact);
        (void)iterator;
        if (!inserted) {
            throw std::invalid_argument(
                "level-set snapshot has duplicate contact domains for one boundary marker");
        }
        const auto provenance =
            validateGeneratedInterfaceBoundaryProvenance(contact,
                                                         interface_domain);
        ledger.contact_fragment_count +=
            provenance.active_contact_fragment_count;
        ledger.referenced_surface_fragment_count +=
            provenance.referenced_source_surface_fragment_count;
        ledger.orphan_contact_fragment_count +=
            provenance.orphan_contact_fragment_count;
        ledger.stale_revision_count += provenance.stale_revision_count;
        validateCompleteContactTrace(
            contact, interface_domain, mesh, ledger);
        auto rules = contact.intersectionQuadratureRules();
        const auto contact_fragment_by_stable_id =
            firstSourceByStableId(contact.fragments());
        for (auto& rule : rules) {
            const auto* const fragment = findSourceByStableId(
                contact_fragment_by_stable_id,
                rule.provenance.cut_topology_revision);
            if (fragment == nullptr) {
                throw std::invalid_argument(
                    "level-set contact rule has no authoritative source fragment");
            }
            auto moment_certificate =
                makeContactFragmentMomentCertificate(
                    *fragment, rule, mesh.dimension());
            const auto retention = phase_retention(rule);
            addRule(records,
                    ledger,
                    std::move(rule),
                    LevelSetGeometryRuleRole::Contact,
                    mesh,
                    policy,
                    std::move(moment_certificate),
                    contactSourceTopologyKey(
                        *fragment,
                        mesh.getCellType(fragment->parent_cell),
                        policy.tolerance),
                    LinearCornerStrictBranch::Unchecked,
                    contact.boundaryMarker(),
                    /*source_ids=*/{},
                    /*component_id=*/-1,
                    retention);
        }
    }
    if (ledger.orphan_contact_fragment_count != 0u ||
        ledger.missing_contact_fragment_count != 0u ||
        ledger.stale_revision_count != 0u) {
        throw std::invalid_argument(
            "level-set snapshot rejected stale or orphan contact geometry");
    }

    struct ActivePair {
        const GeneratedActiveBoundaryDomain* negative{nullptr};
        const GeneratedActiveBoundaryDomain* positive{nullptr};
    };
    std::map<int, ActivePair> active_by_boundary;
    // (role, parent cell global id) of every retained record, extended
    // lazily over the records appended so far.  A lookup is equivalent to
    // searching the full record list.
    std::set<std::pair<LevelSetGeometryRuleRole, GlobalIndex>>
        retained_parents;
    std::size_t retained_parents_scanned = 0u;
    const auto has_retained_record = [&records,
                                      &retained_parents,
                                      &retained_parents_scanned](
                                         LevelSetGeometryRuleRole role,
                                         GlobalIndex parent_cell_global_id) {
        for (; retained_parents_scanned < records.size();
             ++retained_parents_scanned) {
            const auto& record = records[retained_parents_scanned];
            if (record.retention == LevelSetGeometryRetention::Retained) {
                retained_parents.emplace(
                    record.role,
                    record.reference_rule.provenance.parent_entity_global_id);
            }
        }
        return retained_parents.count({role, parent_cell_global_id}) != 0u;
    };
    for (const auto& active : active_boundary_domains) {
        requireActiveBoundaryRevision(active, revision);
        auto& pair = active_by_boundary[active.request().boundary_marker];
        auto*& slot = active.request().side ==
                              geometry::CutIntegrationSide::Negative
                          ? pair.negative
                          : pair.positive;
        if (slot != nullptr) {
            throw std::invalid_argument(
                "level-set snapshot has duplicate active-boundary phase domains");
        }
        slot = &active;
        auto rules = active.boundaryQuadratureRules();
        const auto active_fragment_by_stable_id =
            firstSourceByStableId(active.fragments());
        for (auto& rule : rules) {
            const auto* const fragment = findSourceByStableId(
                active_fragment_by_stable_id,
                rule.provenance.cut_topology_revision);
            if (fragment == nullptr) {
                throw std::invalid_argument(
                    "level-set active-boundary rule has no authoritative source fragment");
            }
            const auto role = activeExteriorBoundaryRole(active.request().side);
            const auto volume_role = activeVolumeRole(active.request().side);
            const auto parent_cell_global_id =
                rule.provenance.parent_entity_global_id;
            bool has_retained_parent_volume;
            if (fragment->source_volume_region_stable_id) {
                const auto* region = findSourceByStableId(region_by_stable_id, fragment->source_volume_region_stable_id);
                if (!region || region->parent_cell != fragment->parent_cell || region->side != fragment->side) {
                    throw std::invalid_argument("active boundary references a different parent or phase volume region");
                }
                has_retained_parent_volume =
                    retention_for(region->parent_cell, region->side) == LevelSetGeometryRetention::Retained;
            } else {
                has_retained_parent_volume = has_retained_record(volume_role, parent_cell_global_id);
            }
            const auto stable_id = rule.provenance.cut_topology_revision;
            auto source_ids = sourceIdsForActiveRule(active, stable_id);
            auto moment_certificate =
                makeActiveBoundaryFragmentMomentCertificate(
                    *fragment, rule, mesh.dimension());
            addRule(records,
                    ledger,
                    std::move(rule),
                    role,
                    mesh,
                    policy,
                    std::move(moment_certificate),
                    activeBoundarySourceTopologyKey(
                        *fragment,
                        mesh.getCellType(fragment->parent_cell),
                        policy.tolerance),
                    fragment->construction_observation,
                    active.request().boundary_marker,
                    std::move(source_ids),
                    componentIdForActiveRule(active, stable_id),
                    has_retained_parent_volume
                        ? LevelSetGeometryRetention::Retained
                        : LevelSetGeometryRetention::PrunedSmallVolume);
        }
    }
    for (const auto& [boundary, contact] : contact_by_boundary) {
        const auto found = active_by_boundary.find(boundary);
        if (found == active_by_boundary.end() ||
            found->second.negative == nullptr ||
            found->second.positive == nullptr) {
            if (policy.require_complete_exterior_boundary_partition) {
                throw std::invalid_argument(
                    "level-set snapshot is missing a positive/negative exterior-boundary partition");
            }
            continue;
        }
        const auto partition = validateGeneratedActiveBoundaryPartition(
            *found->second.negative,
            *found->second.positive,
            interface_domain,
            *contact,
            mesh);
        ledger.maximum_boundary_partition_error = std::max(
            ledger.maximum_boundary_partition_error,
            partition.max_partition_error);
    }
    if (policy.require_complete_exterior_boundary_partition &&
        active_by_boundary.size() != contact_by_boundary.size()) {
        throw std::invalid_argument(
            "level-set snapshot active-boundary/contact marker sets differ");
    }

    const bool has_interface_or_contact_rules =
        std::any_of(records.begin(), records.end(), [](const auto& record) {
            return record.role == LevelSetGeometryRuleRole::Interface ||
                   record.role == LevelSetGeometryRuleRole::Contact;
        });
    const bool has_volume_rule_without_phase_certificate =
        std::any_of(records.begin(), records.end(), [](const auto& record) {
            return volumeRole(record.role) &&
                   !record.moment_certificate.phase_sign_certified;
        });
    if (has_volume_rule_without_phase_certificate &&
        !scalar.canEvaluateValue()) {
        throw std::invalid_argument(
            "level-set snapshot volume validation requires a scalar value evaluator when source geometry does not certify the represented phase");
    }
    if (has_interface_or_contact_rules &&
        (!scalar.canEvaluateValue() || !scalar.reference_gradient)) {
        throw std::invalid_argument(
            "level-set snapshot interface/contact validation requires a represented scalar value and gradient evaluator");
    }

    if (reuse) {
        // Interface, contact and exterior-boundary records are always built.
        reuse_statistics.other_records_built +=
            records.size() - record_replay.size();
        record_replay.resize(records.size());
        record_reused.resize(records.size(), 0u);
    }
    // The rule checks run concurrently, each participant counting into its
    // own scratch ledger (counts and maxima merge exactly); a failing record
    // keeps its exception, which the ordered loop below raises at the record
    // where the serial loop would have raised it.
    std::vector<std::exception_ptr> validation_errors(records.size());
    std::vector<LevelSetGeometryValidationLedger> participant_ledgers(
        static_cast<std::size_t>(rule_threads));
    std::vector<std::vector<std::array<Real, 3>>> participant_points(
        static_cast<std::size_t>(rule_threads));
    deterministicParallelFor(
        records.size(),
        rule_threads,
        [&](std::size_t record_index, int participant) {
            auto& record = records[record_index];
            if (record.classification_only) {
                return;
            }
            auto& participant_ledger =
                participant_ledgers[static_cast<std::size_t>(participant)];
            const auto& participant_scalar =
                participant_scalars[static_cast<std::size_t>(participant)];
            try {
                if (reuse && record_reused[record_index] != 0u) {
                    // A copied record passed every content check when it
                    // was built; replay their ledger contribution and
                    // evaluate the level-set dependent checks.
                    replayFullCellValidationContribution(
                        participant_ledger,
                        record_replay[record_index].contribution);
                    auto& reused_reference_points = participant_points[
                        static_cast<std::size_t>(participant)];
                    reused_reference_points.clear();
                    for (const auto& point : record.physical_rule.points) {
                        reused_reference_points.push_back(
                            point.reference_point);
                    }
                    validateVolumeRecordPhase(record,
                                              reused_reference_points,
                                              revision,
                                              policy,
                                              participant_scalar,
                                              participant_ledger);
                } else if (reuse && isFullCellVolumeRecord(record)) {
                    LevelSetGeometryValidationLedger scratch{};
                    validateRule(record,
                                 interface_domain,
                                 mesh,
                                 revision,
                                 policy,
                                 participant_scalar,
                                 scratch);
                    mergeRuleValidationLedger(participant_ledger, scratch);
                    auto& replay = record_replay[record_index];
                    replay.reusable = onlyContentAndPhaseFieldsChanged(scratch);
                    replay.contribution =
                        fullCellValidationContribution(scratch);
                    replay.identity_free_digest_state =
                        ruleContentWithoutIdentitiesState(record);
                    replay.has_identity_free_digest_state = true;
                } else {
                    validateRule(record,
                                 interface_domain,
                                 mesh,
                                 revision,
                                 policy,
                                 participant_scalar,
                                 participant_ledger);
                }
            } catch (...) {
                validation_errors[record_index] = std::current_exception();
            }
        },
        /*block_size=*/64u,
        /*min_parallel_items=*/256u);
    std::set<std::tuple<LevelSetGeometryRuleRole,
                        int,
                        GlobalIndex,
                        GlobalIndex,
                        std::uint64_t>>
        unique_rules;
    for (std::size_t record_index = 0; record_index < records.size();
         ++record_index) {
        auto& record = records[record_index];
        const auto identity = std::make_tuple(
            record.role,
            record.reference_rule.provenance.marker,
            record.reference_rule.provenance.parent_entity_global_id,
            record.reference_rule.provenance
                .parent_boundary_entity_global_id,
            record.reference_rule.provenance.cut_topology_revision);
        if (!unique_rules.insert(identity).second) {
            ++ledger.duplicate_rule_identity_count;
            throw std::invalid_argument(
                "level-set snapshot contains a duplicate retained rule identity");
        }
        if (validation_errors[record_index]) {
            std::rethrow_exception(validation_errors[record_index]);
        }
        accumulateLedger(record, ledger);
    }
    for (const auto& participant_ledger : participant_ledgers) {
        mergeScratchLedger(ledger, participant_ledger);
    }
    validateVolumePartition(records, mesh, policy, ledger);
    // Content digests of every record, computed concurrently.
    std::vector<std::uint64_t> record_digests(records.size(), 0u);
    deterministicParallelFor(
        records.size(),
        rule_threads,
        [&](std::size_t record_index, int) {
            const auto& record = records[record_index];
            record_digests[record_index] =
                reuse && !record.classification_only &&
                        record_replay[record_index]
                            .has_identity_free_digest_state
                    ? finishRuleContentDigest(
                          record_replay[record_index]
                              .identity_free_digest_state,
                          record)
                    : ruleContentDigest(record);
        },
        /*block_size=*/256u,
        /*min_parallel_items=*/1024u);
    const auto globally_owned_rule_digests = validateUniqueRuleOwnership(
        records, mesh, ownership_collective, ledger, record_digests);
    canonicalizeDistributedRevision(
        revision, policy, ownership_collective);
    revision.snapshot_revision_key =
        finalizeRevisionKey(revision, policy, globally_owned_rule_digests);
    if (!revision.complete()) {
        throw std::invalid_argument(
            "level-set geometry snapshot revision is incomplete");
    }
    for (auto& record : records) {
        record.reference_rule.provenance
            .level_set_snapshot_revision_key =
            revision.snapshot_revision_key;
        record.physical_rule.level_set_snapshot_revision_key =
            revision.snapshot_revision_key;
    }
    std::vector<std::uint32_t> first_volume_record_by_cell;
    if (reuse) {
        first_volume_record_by_cell.assign(
            static_cast<std::size_t>(std::max<GlobalIndex>(mesh.numCells(), 0)),
            0u);
        for (std::size_t record_index = 0; record_index < records.size();
             ++record_index) {
            const auto& record = records[record_index];
            const auto cell = record.reference_rule.provenance.parent_entity;
            if (!volumeRole(record.role) || cell < 0 ||
                static_cast<std::size_t>(cell) >=
                    first_volume_record_by_cell.size() ||
                record_index >= std::numeric_limits<std::uint32_t>::max()) {
                continue;
            }
            auto& first =
                first_volume_record_by_cell[static_cast<std::size_t>(cell)];
            if (first == 0u) {
                first = static_cast<std::uint32_t>(record_index + 1u);
            }
        }
    }
    auto* const built = new LevelSetGeometrySnapshot(
        std::move(revision),
        local_mesh_revision,
        policy,
        std::move(interface_domain),
        std::move(contact_domains),
        std::move(active_boundary_domains),
        std::move(records),
        ledger);
    std::shared_ptr<const LevelSetGeometrySnapshot> snapshot;
    if (reuse) {
        // On release the records go back to the cache (see
        // ReleasedRecordStorage), if it still exists.
        snapshot = std::shared_ptr<const LevelSetGeometrySnapshot>(
            built,
            [storage = std::weak_ptr<snapshot_reuse_detail::ReleasedRecordStorage>(
                 reuse_cache->state().released_records)](
                const LevelSetGeometrySnapshot* released) noexcept {
                if (const auto kept = storage.lock()) {
                    try {
                        const std::lock_guard<std::mutex> lock(kept->mutex);
                        kept->records.swap(
                            const_cast<LevelSetGeometrySnapshot*>(released)
                                ->rules_);
                    } catch (...) {
                        // The records are freed with the snapshot.
                    }
                }
                delete released;
            });
    } else {
        snapshot = std::shared_ptr<const LevelSetGeometrySnapshot>(built);
    }
    if (reuse) {
        auto& state = reuse_cache->state();
        state.valid = true;
        state.mesh = &mesh;
        state.rank = mesh.parallelRank();
        state.size = mesh.parallelSize();
        state.dimension = mesh.dimension();
        state.cell_count = mesh.numCells();
        state.mesh_revision = local_mesh_revision;
        state.policy = snapshot->policy();
        state.snapshot = snapshot;
        state.replay = std::move(record_replay);
        state.first_volume_record_by_cell =
            std::move(first_volume_record_by_cell);
        reuse_cache->setLastBuild(reuse_statistics);
    }
    return snapshot;
}

std::string compareLevelSetGeometrySnapshots(
    const LevelSetGeometrySnapshot& a,
    const LevelSetGeometrySnapshot& b)
{
    const auto& ar = a.revision();
    const auto& br = b.revision();
    if (ar.source_id != br.source_id || ar.domain_id != br.domain_id ||
        ar.interface_marker != br.interface_marker ||
        !sameRealBits(ar.isovalue, br.isovalue) ||
        ar.source_layout_revision != br.source_layout_revision ||
        ar.source_value_revision != br.source_value_revision ||
        ar.mesh_geometry_revision != br.mesh_geometry_revision ||
        ar.mesh_topology_revision != br.mesh_topology_revision ||
        ar.ownership_revision != br.ownership_revision ||
        ar.numbering_revision != br.numbering_revision ||
        ar.quadrature_policy_key != br.quadrature_policy_key ||
        ar.coefficient_classification_policy !=
            br.coefficient_classification_policy ||
        !sameRealBits(ar.coefficient_classification_band,
                      br.coefficient_classification_band)) {
        return "revision";
    }
    if (ar.snapshot_revision_key != br.snapshot_revision_key) {
        return "snapshot revision key " +
               std::to_string(ar.snapshot_revision_key) + " vs " +
               std::to_string(br.snapshot_revision_key);
    }
    if (!(a.localMeshRevision() == b.localMeshRevision())) {
        return "local mesh revision";
    }
    if (!samePolicyBits(a.policy(), b.policy())) {
        return "policy";
    }
    if (const auto difference = firstLedgerDifference(a.ledger(), b.ledger());
        !difference.empty()) {
        return "ledger field " + difference;
    }
    if (a.rules().size() != b.rules().size()) {
        return "rule count " + std::to_string(a.rules().size()) + " vs " +
               std::to_string(b.rules().size());
    }
    for (std::size_t index = 0; index < a.rules().size(); ++index) {
        if (const auto difference =
                firstRecordDifference(a.rules()[index], b.rules()[index]);
            !difference.empty()) {
            return "rule " + std::to_string(index) + " (parent cell " +
                   std::to_string(a.rules()[index]
                                      .reference_rule.provenance
                                      .parent_entity) +
                   "): " + difference;
        }
    }
    return {};
}

std::shared_ptr<const LevelSetGeometrySnapshot>
LevelSetGeometrySnapshotCache::find(std::uint64_t revision_key)
{
    evictExpired();
    const auto found = snapshots_.find(revision_key);
    if (found == snapshots_.end()) {
        ++statistics_.miss_count;
        return {};
    }
    auto snapshot = found->second.snapshot.lock();
    if (!snapshot) {
        snapshots_.erase(found);
        ++statistics_.expired_eviction_count;
        ++statistics_.miss_count;
        return {};
    }
    ++statistics_.hit_count;
    return snapshot;
}

void LevelSetGeometrySnapshotCache::insert(
    std::shared_ptr<const LevelSetGeometrySnapshot> snapshot)
{
    if (!snapshot || !snapshot->revision().complete()) {
        throw std::invalid_argument(
            "level-set snapshot cache requires a complete immutable snapshot");
    }
    evictExpired();
    const auto resident_bytes = snapshot->residentBytes();
    snapshots_[snapshot->revision().snapshot_revision_key] =
        Entry{.snapshot = snapshot, .resident_bytes = resident_bytes};
    (void)statistics();
}

void LevelSetGeometrySnapshotCache::evictExpired()
{
    for (auto iterator = snapshots_.begin(); iterator != snapshots_.end();) {
        if (iterator->second.snapshot.expired()) {
            iterator = snapshots_.erase(iterator);
            ++statistics_.expired_eviction_count;
        } else {
            ++iterator;
        }
    }
}

LevelSetGeometrySnapshotCacheStatistics
LevelSetGeometrySnapshotCache::statistics()
{
    evictExpired();
    statistics_.live_snapshot_count = 0u;
    statistics_.live_resident_bytes = 0u;
    for (const auto& [key, entry] : snapshots_) {
        (void)key;
        if (!entry.snapshot.expired()) {
            ++statistics_.live_snapshot_count;
            statistics_.live_resident_bytes += entry.resident_bytes;
        }
    }
    statistics_.peak_live_snapshot_count = std::max(
        statistics_.peak_live_snapshot_count,
        statistics_.live_snapshot_count);
    statistics_.peak_live_resident_bytes = std::max(
        statistics_.peak_live_resident_bytes,
        statistics_.live_resident_bytes);
    return statistics_;
}

} // namespace svmp::FE::interfaces
