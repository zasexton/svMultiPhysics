/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_INTERFACES_LEVELSETINTERFACEDOMAIN_H
#define SVMP_FE_INTERFACES_LEVELSETINTERFACEDOMAIN_H

/**
 * @file LevelSetInterfaceDomain.h
 * @brief Physics-neutral data model for generated level-set interface domains.
 */

#include "Core/Types.h"
#include "Interfaces/CopyOnWriteVector.h"
#include "Geometry/CutQuadrature.h"
#include "Quadrature/SymmetricTriangleQuadrature.h"
#include "Systems/ExactAccumulator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace interfaces {

enum class CutInterfaceSourceKind : std::uint8_t {
    Field,
    Evaluator
};

enum class CutInterfaceFragmentKind : std::uint8_t {
    Segment,
    Polygon,
    CurvedPatch
};

enum class CutInterfaceSideTag : std::uint8_t {
    Unknown,
    Negative,
    Positive
};

enum class CutInterfaceDegeneracy : std::uint8_t {
    None,
    NoCut,
    /// All classified corners equal the isovalue. The closed negative phase
    /// owns the full cell and there is no codimension-one interface.
    FullZeroCell,
    VertexTouch,
    EdgeTouch,
    NearlyTangent,
    SmallFragment
};

enum class LevelSetCoefficientClassificationPolicy : std::uint8_t {
    LegacyAbsoluteBand,
    ExactRepresentedZero
};

[[nodiscard]] constexpr bool validLevelSetCoefficientClassificationPolicy(
    LevelSetCoefficientClassificationPolicy policy) noexcept {
    return policy ==
               LevelSetCoefficientClassificationPolicy::LegacyAbsoluteBand ||
           policy ==
               LevelSetCoefficientClassificationPolicy::ExactRepresentedZero;
}

[[nodiscard]] constexpr Real resolveLevelSetCoefficientClassificationBand(
    LevelSetCoefficientClassificationPolicy policy,
    Real legacy_absolute_band) noexcept
{
    return policy ==
                   LevelSetCoefficientClassificationPolicy::
                       ExactRepresentedZero
               ? Real{0.0}
               : legacy_absolute_band;
}

/// Fraction from the first vertex to the zero of a linear signed field on
/// a crossing edge. The endpoints are finite and distinct. Halving both
/// values keeps the ratio representable when their difference overflows.
[[nodiscard]] inline Real levelSetEdgeFraction(Real first, Real second) noexcept
{
    const Real difference = first - second;
    if (std::isfinite(difference)) {
        return first / difference;
    }
    const Real half_first = Real{0.5} * first;
    return half_first / (half_first - Real{0.5} * second);
}

struct LevelSetInterfaceSource {
    CutInterfaceSourceKind kind{CutInterfaceSourceKind::Field};
    FieldId field_id{INVALID_FIELD_ID};
    std::string evaluator_id{};
    std::uint64_t layout_revision{0};
    std::uint64_t value_revision{0};

    bool operator==(const LevelSetInterfaceSource&) const = default;

    [[nodiscard]] static LevelSetInterfaceSource fromField(
        FieldId field_id,
        std::uint64_t layout_revision = 0,
        std::uint64_t value_revision = 0) {
        LevelSetInterfaceSource source;
        source.kind = CutInterfaceSourceKind::Field;
        source.field_id = field_id;
        source.layout_revision = layout_revision;
        source.value_revision = value_revision;
        return source;
    }

    [[nodiscard]] static LevelSetInterfaceSource fromEvaluator(
        std::string evaluator_id,
        std::uint64_t layout_revision = 0,
        std::uint64_t value_revision = 0) {
        LevelSetInterfaceSource source;
        source.kind = CutInterfaceSourceKind::Evaluator;
        source.evaluator_id = std::move(evaluator_id);
        source.layout_revision = layout_revision;
        source.value_revision = value_revision;
        return source;
    }

    [[nodiscard]] bool valid() const noexcept {
        if (kind == CutInterfaceSourceKind::Field) {
            return field_id != INVALID_FIELD_ID;
        }
        return !evaluator_id.empty();
    }

    [[nodiscard]] std::string identifier() const {
        if (kind == CutInterfaceSourceKind::Field) {
            return "field:" + std::to_string(field_id);
        }
        return evaluator_id;
    }
};

[[nodiscard]] constexpr int maximumCutVolumeOrderInput(int geometry_order,
                                                       int field_order,
                                                       int form_order) noexcept {
    int order = geometry_order > field_order ? geometry_order : field_order;
    order = order > form_order ? order : form_order;
    return order > 0 ? order : 0;
}

[[nodiscard]] constexpr int minimumLevelSetCutVolumeQuadratureOrder(
    int geometry_order,
    int field_order,
    int form_order) noexcept {
    return maximumCutVolumeOrderInput(geometry_order, field_order, form_order);
}

[[nodiscard]] constexpr int defaultLevelSetCutVolumeQuadratureOrder(
    int geometry_order,
    int field_order,
    int form_order) noexcept {
    return minimumLevelSetCutVolumeQuadratureOrder(geometry_order, field_order, form_order);
}

[[nodiscard]] constexpr int implementedLevelSetCutVolumeExactOrder(
    int requested_order) noexcept {
    return requested_order > 2 ? 2 : (requested_order > 0 ? requested_order : 0);
}

[[nodiscard]] constexpr int implementedPlanarLevelSetCutVolumeExactOrder(
    int requested_order) noexcept {
    return requested_order > 5 ? 5 : (requested_order > 0 ? requested_order : 0);
}

/// Highest volume order of the piecewise-planar cutters.  They split a
/// clipped region into simplices and integrate each with a simplex rule of
/// the requested degree; the bound only keeps a request finite.
inline constexpr int kMaximumSimplexSubdivisionCutVolumeOrder = 30;

[[nodiscard]] constexpr int implementedSimplexSubdivisionCutVolumeExactOrder(
    int requested_order) noexcept {
    return requested_order > kMaximumSimplexSubdivisionCutVolumeOrder
               ? kMaximumSimplexSubdivisionCutVolumeOrder
               : (requested_order > 0 ? requested_order : 0);
}

struct CutInterfaceDomainRequest {
    LevelSetInterfaceSource source{};
    // Durable logical identity for generated domains. Legacy and low-level
    // callers may leave this empty; the generated-interface lifecycle always
    // publishes its configured domain id.
    std::string generated_domain_id{};
    int interface_marker{-1};
    Real isovalue{0.0};
    Real tolerance{1.0e-12};
    LevelSetCoefficientClassificationPolicy coefficient_classification_policy{
        LevelSetCoefficientClassificationPolicy::LegacyAbsoluteBand};
    int quadrature_order{1};
    int interface_quadrature_order{-1};
    int volume_quadrature_order{-1};
    // Total degree to which a clipped volume region of a cell that is not a
    // simplex must be integrated, or -1 for the volume order.  A clipped
    // region is a union of simplices, which match an order-k rule of a
    // tensor-product cell only when exact to its dimension times k.  A
    // region that is the whole cell takes the cell's own rule instead.
    int clipped_volume_quadrature_order{-1};
    geometry::CutGeometryFrame frame{geometry::CutGeometryFrame::Reference};
    std::uint64_t mesh_geometry_revision{0};
    std::uint64_t mesh_topology_revision{0};
    std::uint64_t ownership_revision{0};
    std::uint64_t quadrature_policy_key{0};
    std::string implicit_geometry_mode{};
    std::string implicit_quadrature_backend{};
    std::string implicit_fallback_policy{};
    std::string implicit_fallback_status{};
    std::string required_implicit_cut_backend_qualification{};
    std::string geometry_tangent_policy{};
    Real implicit_cut_root_tolerance{1.0e-10};
    Real implicit_cut_root_coordinate_tolerance{1.0e-12};
    int implicit_cut_root_max_iterations{48};
    int implicit_cut_max_subdivision_depth{16};
    int achieved_interface_quadrature_order{-1};
    int achieved_volume_quadrature_order{-1};
    bool keep_degenerate_fragments{false};
    // When the zero set coincides with a complete cell facet, only cells on
    // this side may publish the positive-measure interface fragment.  The
    // Interface value preserves the legacy touch-only behavior.  One-sided
    // unfitted consumers set this to their retained phase so an aligned
    // interface has exactly one active parent cell.
    geometry::CutIntegrationSide aligned_zero_interface_parent_side{
        geometry::CutIntegrationSide::Interface};

    bool operator==(const CutInterfaceDomainRequest&) const = default;

    [[nodiscard]] int resolvedInterfaceQuadratureOrder() const noexcept {
        return interface_quadrature_order >= 0 ? interface_quadrature_order
                                               : quadrature_order;
    }

    [[nodiscard]] int resolvedVolumeQuadratureOrder() const noexcept {
        return volume_quadrature_order >= 0 ? volume_quadrature_order
                                            : quadrature_order;
    }

    /// The order of a clipped volume region of a cell that is not a simplex.
    [[nodiscard]] int resolvedClippedVolumeQuadratureOrder() const noexcept {
        const int order = resolvedVolumeQuadratureOrder();
        return clipped_volume_quadrature_order > order ? clipped_volume_quadrature_order
                                                       : order;
    }

    [[nodiscard]] Real resolvedCoefficientClassificationBand() const noexcept {
        return resolveLevelSetCoefficientClassificationBand(
            coefficient_classification_policy, tolerance);
    }

    [[nodiscard]] bool valid() const noexcept {
        return interface_marker >= 0 && source.valid() &&
               std::isfinite(isovalue) &&
               std::isfinite(tolerance) &&
               tolerance > Real{0.0} &&
               validLevelSetCoefficientClassificationPolicy(
                   coefficient_classification_policy) &&
               (coefficient_classification_policy !=
                    LevelSetCoefficientClassificationPolicy::
                        ExactRepresentedZero ||
                ((implicit_geometry_mode.empty() ||
                  implicit_geometry_mode == "LinearCorner") &&
                 (implicit_quadrature_backend.empty() ||
                  implicit_quadrature_backend == "LinearCorner")) ||
                (implicit_geometry_mode == "PlanarMaterial" &&
                 implicit_quadrature_backend == "PlanarMaterial")) &&
               quadrature_order >= 0 &&
               resolvedInterfaceQuadratureOrder() >= 0 &&
               resolvedVolumeQuadratureOrder() >= 0 &&
               (aligned_zero_interface_parent_side ==
                    geometry::CutIntegrationSide::Interface ||
                aligned_zero_interface_parent_side ==
                    geometry::CutIntegrationSide::Negative ||
                aligned_zero_interface_parent_side ==
                    geometry::CutIntegrationSide::Positive);
    }
};

struct GeneratedInterfaceMarkerKey {
    LevelSetInterfaceSource source{};
    std::string domain_id{};
    Real isovalue{0.0};
    int requested_marker{-1};

    [[nodiscard]] std::string stableKey() const {
        const Real canonical_isovalue =
            isovalue == Real{0.0}
                ? Real{0.0}
                : isovalue;
        std::ostringstream encoded_isovalue;
        encoded_isovalue.imbue(
            std::locale::classic());
        encoded_isovalue
            << std::scientific
            << std::setprecision(
                   std::numeric_limits<
                       Real>::max_digits10)
            << canonical_isovalue;

        std::string key;
        const auto append_component =
            [&](std::string_view value) {
                key += std::to_string(
                    value.size());
                key.push_back(':');
                key.append(value);
            };
        append_component(
            std::to_string(
                static_cast<int>(
                    source.kind)));
        if (source.kind ==
            CutInterfaceSourceKind::Field) {
            append_component(
                std::to_string(
                    source.field_id));
        } else {
            append_component(
                source.evaluator_id);
        }
        append_component(domain_id);
        append_component(
            encoded_isovalue.str());
        return key;
    }
};

[[nodiscard]] inline std::uint64_t stableMarkerHash(
    const GeneratedInterfaceMarkerKey& key) {
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](std::uint64_t value) noexcept {
        h ^= value;
        h *= 1099511628211ull;
    };
    const auto stable_key = key.stableKey();
    for (const char c : stable_key) {
        mix(static_cast<unsigned char>(c));
    }
    return h;
}

[[nodiscard]] inline int stableGeneratedInterfaceMarker(
    const GeneratedInterfaceMarkerKey& key,
    int marker_base = 1000000,
    int marker_range = 1000000) {
    if (key.requested_marker >= 0) {
        return key.requested_marker;
    }
    if (marker_base < 0 || marker_range <= 0) {
        throw std::invalid_argument("generated interface marker range must be positive");
    }
    const auto offset =
        static_cast<int>(stableMarkerHash(key) % static_cast<std::uint64_t>(marker_range));
    return marker_base + offset;
}

class GeneratedInterfaceMarkerRegistry {
public:
    explicit GeneratedInterfaceMarkerRegistry(int marker_base = 1000000,
                                              int marker_range = 1000000)
        : marker_base_(marker_base)
        , marker_range_(marker_range)
    {
        if (marker_base_ < 0 || marker_range_ <= 0) {
            throw std::invalid_argument("generated interface marker registry requires a positive marker range");
        }
    }

    [[nodiscard]] int assign(const GeneratedInterfaceMarkerKey& key) {
        const auto stable_key = key.stableKey();
        const auto found = key_to_marker_.find(stable_key);
        if (found != key_to_marker_.end()) {
            return found->second;
        }

        int marker = stableGeneratedInterfaceMarker(key, marker_base_, marker_range_);
        const auto owner = marker_to_key_.find(marker);
        if (owner != marker_to_key_.end() && owner->second != stable_key) {
            // Every formulation consumer independently derives the same stable
            // marker from its domain key.  Linear probing here would make the
            // generated quadrature marker disagree with those installed form
            // records, silently coupling unrelated interfaces.  Fail closed
            // and require an explicit, unique marker instead.
            throw std::invalid_argument(
                "generated interface marker collision between domain keys '" +
                owner->second + "' and '" + stable_key +
                "'; assign an explicit unique interface marker");
        }

        key_to_marker_[stable_key] = marker;
        marker_to_key_[marker] = stable_key;
        return marker;
    }

    [[nodiscard]] bool contains(const GeneratedInterfaceMarkerKey& key) const {
        return key_to_marker_.find(key.stableKey()) != key_to_marker_.end();
    }

    [[nodiscard]] bool containsMarker(int marker) const {
        return marker_to_key_.find(marker) != marker_to_key_.end();
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return key_to_marker_.size();
    }

private:
    int marker_base_{1000000};
    int marker_range_{1000000};
    std::unordered_map<std::string, int> key_to_marker_{};
    std::unordered_map<int, std::string> marker_to_key_{};
};

/// A triangle rule as barycentric points and weight fractions that sum to one.
struct PlanarTriangleRule {
    int order{0};
    std::vector<std::array<Real, 3>> barycentric{};
    std::vector<Real> weight_fraction{};
};

/// Highest degree of the planar polygon interface rule.
inline constexpr int kMaximumPlanarPolygonInterfaceOrder =
    quadrature::SymmetricTriangleQuadrature::max_order();

/// The rule applied to each fan triangle of a planar polygon interface fragment
/// for degree `order` (2 .. kMaximumPlanarPolygonInterfaceOrder): degree 2 is the
/// three interior points (2/3, 1/6, 1/6); a higher degree is the tabulated
/// symmetric rule of the lowest degree at or above it whose weights are all
/// positive.  Returns nullptr when no such rule exists.
[[nodiscard]] inline const PlanarTriangleRule* planarPolygonTriangleRule(int order)
{
    static const std::vector<PlanarTriangleRule> rules = [] {
        std::vector<PlanarTriangleRule> table(
            static_cast<std::size_t>(kMaximumPlanarPolygonInterfaceOrder) + 1u);
        for (int degree = 2; degree <= kMaximumPlanarPolygonInterfaceOrder; ++degree) {
            auto& rule = table[static_cast<std::size_t>(degree)];
            if (degree == 2) {
                rule.order = 2;
                rule.barycentric = {
                    {{Real{2.0} / Real{3.0}, Real{1.0} / Real{6.0}, Real{1.0} / Real{6.0}}},
                    {{Real{1.0} / Real{6.0}, Real{2.0} / Real{3.0}, Real{1.0} / Real{6.0}}},
                    {{Real{1.0} / Real{6.0}, Real{1.0} / Real{6.0}, Real{2.0} / Real{3.0}}},
                };
                rule.weight_fraction.assign(3u, Real{1.0} / Real{3.0});
                continue;
            }
            for (int candidate = degree; candidate <= kMaximumPlanarPolygonInterfaceOrder; ++candidate) {
                const quadrature::SymmetricTriangleQuadrature reference(candidate);
                const auto& weights = reference.weights();
                if (std::any_of(weights.begin(), weights.end(),
                                [](Real w) { return !(w > Real{0.0}); })) {
                    continue;
                }
                rule.order = reference.order();
                Real total = Real{0.0};
                for (const Real w : weights) {
                    total += w;
                }
                for (std::size_t q = 0; q < reference.num_points(); ++q) {
                    const auto xi = reference.point(q);
                    rule.barycentric.push_back(
                        {{Real{1.0} - xi[0] - xi[1], xi[0], xi[1]}});
                    rule.weight_fraction.push_back(weights[q] / total);
                }
                break;
            }
        }
        return table;
    }();
    if (order < 2 || order > kMaximumPlanarPolygonInterfaceOrder) {
        return nullptr;
    }
    const auto& rule = rules[static_cast<std::size_t>(order)];
    return rule.barycentric.empty() ? nullptr : &rule;
}

struct CutInterfaceVertex {
    std::array<Real, 3> point{{0.0, 0.0, 0.0}};
    std::array<Real, 3> parent_coordinate{{0.0, 0.0, 0.0}};
    Real level_set_value{0.0};
    std::uint64_t stable_id{0};
    /// PlanarMaterial publishes exact Triangle3 facet incidence before
    /// rounding the parent coordinates. Bit i denotes local facet i.
    std::uint8_t parent_facet_mask{0};
};

struct CutInterfaceQuadraturePoint {
    std::array<Real, 3> point{{0.0, 0.0, 0.0}};
    std::array<Real, 3> parent_coordinate{{0.0, 0.0, 0.0}};
    std::array<Real, 3> normal{{1.0, 0.0, 0.0}};
    Real weight{0.0};
    Real reference_measure_factor{0.0};
    Real level_set_residual{0.0};
    Real gradient_norm{0.0};
};

/**
 * Affine reference simplex retained independently of a generated volume rule.
 *
 * The vertices describe the source-region decomposition used to certify
 * polynomial moments without reusing the rule's quadrature samples.  A
 * segment has two vertices, a triangle three, and a tetrahedron four.
 * measure_scale records an explicit conservative normalization applied by the
 * backend after constructing the geometric decomposition.  When available,
 * the signs of represented_signed_values classify this source simplex
 * independently of a higher-order source field: they are the affine level-set
 * values for a level-set producer, or the sign of its side (-1 or +1) for a
 * producer of exact pieces of one side.
 */
struct CutInterfaceReferenceSimplex {
    std::uint8_t vertex_count{0u};
    std::array<std::array<Real, 3>, 4> vertices{};
    bool has_represented_signed_values{false};
    std::array<Real, 4> represented_signed_values{};
    Real measure_scale{1.0};
    /// Same exact incidence as CutInterfaceVertex, for each live vertex.
    std::array<std::uint8_t, 4> parent_facet_masks{};
    /// Positive affine Triangle3 determinant rounded from the producer's exact
    /// reference geometry. Such a region emits one pinned triangle rule per
    /// simplex, in decomposition order. Rounded vertices alone can coincide,
    /// so the snapshot locates each rule point in its simplex by that order.
    std::optional<Real> reference_jacobian{};
};

// Producer observation, not derivative availability. Stage one never emits
// UnmodifiedResolved; that state is reserved for a fully assessed producer.
enum class LinearCornerStrictBranch : std::uint8_t {
    Unchecked,
    UnmodifiedResolved,
    ModifiedOrUnresolved
};

struct LevelSetGeometryMonomialMoment {
    std::array<int, 3> exponents{{0, 0, 0}};
    Real value{0.0};
};

struct CutInterfaceVolumeRegion {
    LinearCornerStrictBranch construction_observation{LinearCornerStrictBranch::Unchecked};
    int interface_marker{-1};
    MeshIndex parent_cell{static_cast<MeshIndex>(-1)};
    GlobalIndex parent_cell_global_id{INVALID_GLOBAL_INDEX};
    int owner_rank{-1};
    LocalIndex local_region_index{INVALID_LOCAL_INDEX};
    std::uint64_t stable_id{0};
    geometry::CutIntegrationSide side{geometry::CutIntegrationSide::Negative};
    std::array<Real, 3> centroid{{0.0, 0.0, 0.0}};
    std::array<Real, 3> normal{{1.0, 0.0, 0.0}};
    Real parent_measure{0.0};
    Real measure{0.0};
    Real volume_fraction{0.0};
    Real min_level_set_value{0.0};
    Real max_level_set_value{0.0};
    std::string topology_id{};
    // Epoch-free classification of the parent cell's corner signs.  This is
    // deliberately independent of source revisions, rank-local addressing,
    // and level-set magnitudes, and may be used as one component of a bounded
    // LinearCorner structural fingerprint.  It is not an arbitrary
    // high-order connectivity certificate.
    std::uint64_t parent_corner_topology_key{0};
    std::string implicit_quadrature_backend{};
    std::string implicit_fallback_status{};
    bool full_cell_equivalent{false};
    int achieved_quadrature_order{-1};
    std::vector<CutInterfaceReferenceSimplex> reference_subcells{};
    // For a curved graph, these reference moments come from a flux integral
    // over the independent surface rule and the clipped parent-face intervals.
    CopyOnWriteVector<LevelSetGeometryMonomialMoment> boundary_moments{};
    // Shared by every copy of the region (lifecycle caches, returned domains,
    // snapshots) until one copy is modified through mutate().
    CopyOnWriteVector<geometry::CutQuadraturePoint> quadrature_points{};

    [[nodiscard]] bool active() const noexcept {
        return interface_marker >= 0 &&
               parent_cell >= static_cast<MeshIndex>(0) &&
               side != geometry::CutIntegrationSide::Interface &&
               measure > Real{0.0};
    }

    [[nodiscard]] std::size_t quadraturePointCount() const noexcept {
        return quadrature_points.empty() ? 1u : quadrature_points.size();
    }

    [[nodiscard]] geometry::CutQuadratureRule toCutQuadratureRule(
        const CutInterfaceDomainRequest& request) const {
        geometry::CutQuadratureRule rule;
        assignCutQuadratureRule(request, rule);
        return rule;
    }

    /**
     * toCutQuadratureRule(request) with an empty point list.  Consumers that
     * replace the points of a full-cell-equivalent rule by the parent-cell
     * rule use it to skip copying the region's points.
     */
    [[nodiscard]] geometry::CutQuadratureRule toCutQuadratureRuleWithoutPoints(
        const CutInterfaceDomainRequest& request) const {
        geometry::CutQuadratureRule rule;
        assignCutQuadratureRuleWithoutPoints(request, rule);
        return rule;
    }

    /**
     * Gives `rule` the value of toCutQuadratureRule(request) (or, without
     * points, of toCutQuadratureRuleWithoutPoints(request)).  Every field is
     * assigned, so the result does not depend on the previous value of
     * `rule`; its strings and point list keep their storage, so assigning
     * into a rule of an earlier build allocates only where the new value is
     * larger.
     */
    void assignCutQuadratureRule(const CutInterfaceDomainRequest& request,
                                 geometry::CutQuadratureRule& rule) const {
        assignCutQuadratureRuleWithoutPoints(request, rule);
        assignCutQuadratureRulePoints(request, rule.points);
    }

    void assignCutQuadratureRuleWithoutPoints(
        const CutInterfaceDomainRequest& request,
        geometry::CutQuadratureRule& rule) const {
        if (side == geometry::CutIntegrationSide::Interface) {
            throw std::invalid_argument("level-set volume region requires Negative or Positive side");
        }
        const int volume_order = request.resolvedVolumeQuadratureOrder();
        if (volume_order < 0) {
            throw std::invalid_argument("cut-volume quadrature order must be nonnegative");
        }
        // A clipped region of a cell that is not a simplex can be requested
        // at a higher order than the whole cell.
        const int requested_order =
            full_cell_equivalent ? volume_order : request.resolvedClippedVolumeQuadratureOrder();
        int exact_order =
            achieved_quadrature_order >= 0
                ? std::min(requested_order, achieved_quadrature_order)
                : implementedLevelSetCutVolumeExactOrder(volume_order);
        if (quadrature_points.empty() && !full_cell_equivalent) {
            exact_order = std::min(exact_order, 1);
        }

        // Copy-assigning the default values keeps the storage of the strings
        // and of the point list.
        static const geometry::CutQuadratureRule default_rule{};
        rule = default_rule;
        rule.kind = geometry::CutQuadratureKind::Volume;
        rule.side = side;
        rule.measure = measure;
        rule.parent_measure = parent_measure;
        rule.volume_fraction = volume_fraction;
        rule.exact_for_constants = true;
        rule.exact_polynomial_order = exact_order;
        rule.policy.kind = exact_order > 1
                               ? geometry::CutQuadratureConstructionKind::CurvedTopologySubdivision
                               : geometry::CutQuadratureConstructionKind::MomentFittedImplicit;
        rule.policy.polynomial_order = exact_order;
        rule.policy.moment_fitted = exact_order == 1;
        if (exact_order == 0) {
            rule.policy.name = "conservative-level-set-volume";
        } else if (exact_order == 1) {
            rule.policy.name = "linear-moment-fitted-level-set-volume";
        } else if (exact_order <= 2) {
            rule.policy.name = "quadratic-subcell-level-set-volume";
        } else {
            rule.policy.name = "high-order-subcell-level-set-volume";
        }
        rule.provenance.embedded_geometry_id = request.source.identifier();
        rule.provenance.cut_topology_id = topology_id;
        rule.provenance.parent_entity = parent_cell;
        rule.provenance.parent_entity_global_id = parent_cell_global_id;
        rule.provenance.owner_rank = owner_rank;
        rule.provenance.marker = interface_marker;
        rule.provenance.cut_topology_revision = stable_id;
        rule.provenance.source_stable_id = stable_id;
        rule.provenance.predicate_policy_key = request.quadrature_policy_key;
        rule.provenance.coefficient_classification_policy =
            request.coefficient_classification_policy;
        rule.provenance.coefficient_classification_band =
            request.resolvedCoefficientClassificationBand();
        rule.provenance.source_value_revision = request.source.value_revision;
        rule.provenance.construction = rule.policy.kind;
        rule.provenance.frame = request.frame;
        rule.provenance.implicit_geometry_mode =
            request.implicit_geometry_mode;
        const std::string selected_backend =
            implicit_quadrature_backend.empty()
                ? request.implicit_quadrature_backend
                : implicit_quadrature_backend;
        rule.provenance.implicit_quadrature_backend = selected_backend;
        rule.provenance.selected_implicit_quadrature_backend =
            selected_backend;
        rule.provenance.implicit_fallback_policy =
            request.implicit_fallback_policy;
        rule.provenance.implicit_fallback_status =
            implicit_fallback_status.empty()
                ? request.implicit_fallback_status
                : implicit_fallback_status;
        rule.provenance.geometry_tangent_policy =
            request.geometry_tangent_policy;
        rule.provenance.implicit_cut_root_tolerance =
            request.implicit_cut_root_tolerance;
        rule.provenance.implicit_cut_root_coordinate_tolerance =
            request.implicit_cut_root_coordinate_tolerance;
        rule.provenance.implicit_cut_root_max_iterations =
            request.implicit_cut_root_max_iterations;
        rule.provenance.requested_quadrature_order = requested_order;
        rule.provenance.achieved_quadrature_order = exact_order;
        rule.provenance_id = request.source.identifier();
        rule.frame = request.frame;
        rule.full_cell_equivalent = full_cell_equivalent;
    }

    /** The points of toCutQuadratureRule(request), and nothing else. */
    [[nodiscard]] std::vector<geometry::CutQuadraturePoint>
    cutQuadratureRulePoints(const CutInterfaceDomainRequest& request) const {
        std::vector<geometry::CutQuadraturePoint> points;
        assignCutQuadratureRulePoints(request, points);
        return points;
    }

    /// Gives `points` the value of cutQuadratureRulePoints(request), keeping
    /// its storage.
    void assignCutQuadratureRulePoints(
        const CutInterfaceDomainRequest& request,
        std::vector<geometry::CutQuadraturePoint>& points) const {
        points.clear();
        if (quadrature_points.empty()) {
            geometry::CutQuadraturePoint qp;
            qp.point = centroid;
            qp.normal = normal;
            qp.weight = measure;
            qp.parent_coordinate = centroid;
            qp.reference_measure_factor = measure;
            points.push_back(qp);
        } else {
            points.reserve(quadrature_points.size());
            for (auto point : quadrature_points) {
                point.normal = normal;
                if (request.frame == geometry::CutGeometryFrame::Reference) {
                    point.parent_coordinate = point.point;
                }
                if (point.reference_measure_factor <= Real{0.0}) {
                    point.reference_measure_factor = point.weight;
                }
                points.push_back(point);
            }
        }
    }
};

/**
 * Bitwise equality of generated-domain content: Real values compare by their
 * bits.  The comparisons name every field; the size checks make a new field
 * fail to compile until it is compared.  Copies that share one copy-on-write
 * element array compare equal without reading it.
 */
namespace domain_bits {

[[nodiscard]] inline bool same(Real a, Real b) noexcept
{
    return std::memcmp(&a, &b, sizeof(Real)) == 0;
}

template <std::size_t N>
[[nodiscard]] inline bool same(const std::array<Real, N>& a,
                               const std::array<Real, N>& b) noexcept
{
    return std::memcmp(a.data(), b.data(), N * sizeof(Real)) == 0;
}

template <typename Range, typename Same>
[[nodiscard]] bool sameRange(const Range& a, const Range& b, Same&& same)
{
    if (a.size() != b.size()) {
        return false;
    }
    auto ia = a.begin();
    auto ib = b.begin();
    for (; ia != a.end(); ++ia, ++ib) {
        if (!same(*ia, *ib)) {
            return false;
        }
    }
    return true;
}

template <typename T, typename Same>
[[nodiscard]] bool sameRange(const CopyOnWriteVector<T>& a,
                             const CopyOnWriteVector<T>& b,
                             Same&& same)
{
    if (a.size() == b.size() && a.data() == b.data()) {
        return true;
    }
    return sameRange(a.values(), b.values(), std::forward<Same>(same));
}

static_assert(sizeof(geometry::CutQuadraturePoint) == 152u);
static_assert(sizeof(CutInterfaceReferenceSimplex) == 176u);
static_assert(sizeof(LevelSetGeometryMonomialMoment) == 24u);
static_assert(sizeof(CutInterfaceVolumeRegion) == 304u);

[[nodiscard]] inline bool sameCutPoint(
    const geometry::CutQuadraturePoint& a,
    const geometry::CutQuadraturePoint& b) noexcept
{
    return same(a.point, b.point) && same(a.normal, b.normal) &&
           same(a.boundary_normal, b.boundary_normal) &&
           same(a.tangent, b.tangent) && same(a.weight, b.weight) &&
           same(a.parent_coordinate, b.parent_coordinate) &&
           same(a.reference_measure_factor, b.reference_measure_factor) &&
           same(a.level_set_residual, b.level_set_residual) &&
           same(a.gradient_norm, b.gradient_norm);
}

[[nodiscard]] inline bool sameSimplex(
    const CutInterfaceReferenceSimplex& a,
    const CutInterfaceReferenceSimplex& b) noexcept
{
    if (a.vertex_count != b.vertex_count ||
        a.parent_facet_masks != b.parent_facet_masks ||
        a.reference_jacobian.has_value() != b.reference_jacobian.has_value() ||
        (a.reference_jacobian &&
         !same(*a.reference_jacobian, *b.reference_jacobian)) ||
        a.has_represented_signed_values != b.has_represented_signed_values ||
        !same(a.represented_signed_values, b.represented_signed_values) ||
        !same(a.measure_scale, b.measure_scale)) {
        return false;
    }
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (!same(a.vertices[i], b.vertices[i])) {
            return false;
        }
    }
    return true;
}

} // namespace domain_bits

/// The fields sameCutInterfaceVolumeRegionBits compares.
enum class VolumeRegionBits : std::uint8_t {
    /// Every field.
    All,
    /// Every field but those a build re-stamps on a region it carries
    /// unchanged from an earlier build of the same cell: the stable id (it
    /// holds the source value revision) and the level-set extrema (taken from
    /// the current values).  The rule of such a region equals the earlier
    /// one's under the same request except for the stamps the stable id and
    /// the source value revision give it (toCutQuadratureRuleWithoutPoints()
    /// reads no extremum).
    ExceptCarriedStamps
};

/// Bitwise equality of two volume regions (see domain_bits).
[[nodiscard]] inline bool sameCutInterfaceVolumeRegionBits(
    const CutInterfaceVolumeRegion& a,
    const CutInterfaceVolumeRegion& b,
    VolumeRegionBits fields = VolumeRegionBits::All)
{
    using domain_bits::same;
    const bool stamps = fields == VolumeRegionBits::All;
    return a.construction_observation == b.construction_observation &&
           a.interface_marker == b.interface_marker &&
           a.parent_cell == b.parent_cell &&
           a.parent_cell_global_id == b.parent_cell_global_id &&
           a.owner_rank == b.owner_rank &&
           a.local_region_index == b.local_region_index &&
           (!stamps || a.stable_id == b.stable_id) &&
           a.side == b.side && same(a.centroid, b.centroid) &&
           same(a.normal, b.normal) &&
           same(a.parent_measure, b.parent_measure) &&
           same(a.measure, b.measure) &&
           same(a.volume_fraction, b.volume_fraction) &&
           (!stamps || (same(a.min_level_set_value, b.min_level_set_value) &&
                        same(a.max_level_set_value, b.max_level_set_value))) &&
           a.topology_id == b.topology_id &&
           a.parent_corner_topology_key == b.parent_corner_topology_key &&
           a.implicit_quadrature_backend == b.implicit_quadrature_backend &&
           a.implicit_fallback_status == b.implicit_fallback_status &&
           a.full_cell_equivalent == b.full_cell_equivalent &&
           a.achieved_quadrature_order == b.achieved_quadrature_order &&
           domain_bits::sameRange(a.reference_subcells, b.reference_subcells,
                                  domain_bits::sameSimplex) &&
           domain_bits::sameRange(
               a.boundary_moments, b.boundary_moments,
               [](const auto& lhs, const auto& rhs) {
                   return lhs.exponents == rhs.exponents &&
                          same(lhs.value, rhs.value);
               }) &&
           domain_bits::sameRange(a.quadrature_points, b.quadrature_points,
                                  domain_bits::sameCutPoint);
}

/// Exact same-parent incidence of an oriented surface fragment. A zero id
/// denotes a side outside this parent, as on a background-aligned interface.
struct CutInterfaceVolumeIncidence {
    std::uint64_t negative{0};
    std::uint64_t positive{0};
    friend bool operator==(const CutInterfaceVolumeIncidence&,
                           const CutInterfaceVolumeIncidence&) = default;
};

struct CutInterfaceFragment {
    LinearCornerStrictBranch construction_observation{LinearCornerStrictBranch::Unchecked};
    int interface_marker{-1};
    MeshIndex parent_cell{static_cast<MeshIndex>(-1)};
    GlobalIndex parent_cell_global_id{INVALID_GLOBAL_INDEX};
    int owner_rank{-1};
    LocalIndex local_fragment_index{INVALID_LOCAL_INDEX};
    std::uint64_t stable_id{0};
    CutInterfaceFragmentKind kind{CutInterfaceFragmentKind::Segment};
    CutInterfaceDegeneracy degeneracy{CutInterfaceDegeneracy::None};
    CutInterfaceSideTag minus_side{CutInterfaceSideTag::Negative};
    CutInterfaceSideTag plus_side{CutInterfaceSideTag::Positive};
    std::array<Real, 3> normal{{1.0, 0.0, 0.0}};
    Real measure{0.0};
    Real curvature_estimate{0.0};
    Real negative_volume_fraction{0.0};
    Real positive_volume_fraction{0.0};
    Real min_level_set_value{0.0};
    Real max_level_set_value{0.0};
    std::string topology_id{};
    // See CutInterfaceVolumeRegion::parent_corner_topology_key.
    std::uint64_t parent_corner_topology_key{0};
    std::string implicit_quadrature_backend{};
    std::string implicit_fallback_status{};
    std::string branch_id{};
    std::string conditioning_diagnostic{};
    int root_finder_iterations{0};
    Real max_root_residual{0.0};
    Real min_gradient_norm{0.0};
    bool root_polished{false};
    std::vector<CutInterfaceVertex> vertices{};
    std::optional<geometry::LinearCornerSurfaceSource> linear_corner_surface{};
    std::vector<CutInterfaceQuadraturePoint> quadrature_points{};
    int moment_certificate_order{-1};
    std::vector<CutInterfaceQuadraturePoint> moment_certificate_points{};
    std::optional<CutInterfaceVolumeIncidence> volume_incidence{};

    [[nodiscard]] bool active() const noexcept {
        return interface_marker >= 0 &&
               parent_cell >= static_cast<MeshIndex>(0) &&
               measure > Real{0.0} &&
               degeneracy != CutInterfaceDegeneracy::NoCut &&
               degeneracy != CutInterfaceDegeneracy::FullZeroCell;
    }

    [[nodiscard]] std::size_t quadraturePointCount() const noexcept {
        return quadrature_points.size();
    }

    [[nodiscard]] std::size_t quadraturePointCount(
        const CutInterfaceDomainRequest& request) const noexcept {
        if ((kind != CutInterfaceFragmentKind::Segment &&
             kind != CutInterfaceFragmentKind::Polygon &&
             kind != CutInterfaceFragmentKind::CurvedPatch) ||
            measure <= Real{0.0}) {
            return quadraturePointCount();
        }
        const int requested_order = request.resolvedInterfaceQuadratureOrder();
        if (requested_order <= 1) {
            return quadraturePointCount();
        }
        int quadrature_order = requested_order;
        if (request.achieved_interface_quadrature_order >= 0) {
            quadrature_order =
                std::min(quadrature_order, request.achieved_interface_quadrature_order);
        }
        if (quadrature_order <= 1) {
            return quadraturePointCount();
        }
        if (kind == CutInterfaceFragmentKind::Polygon) {
            const auto* triangle_rule = planarPolygonTriangleRule(quadrature_order);
            return triangle_rule != nullptr && vertices.size() >= 3u
                       ? triangle_rule->barycentric.size() * (vertices.size() - 2u)
                       : quadraturePointCount();
        }
        return quadrature_order <= 3 ? 2u : 3u;
    }

    [[nodiscard]] geometry::CutQuadratureRule toCutQuadratureRule(
        const CutInterfaceDomainRequest& request) const {
        const bool has_stored_curved_quadrature =
            kind == CutInterfaceFragmentKind::CurvedPatch &&
            !quadrature_points.empty();
        const bool supports_planar_polygon_rule =
            kind == CutInterfaceFragmentKind::Polygon &&
            vertices.size() >= 3u &&
            std::isfinite(measure) &&
            measure > Real{0.0};
        const int supported_order =
            (kind == CutInterfaceFragmentKind::Segment ||
             has_stored_curved_quadrature)
                ? 5
                : (supports_planar_polygon_rule
                       ? kMaximumPlanarPolygonInterfaceOrder
                       : (kind == CutInterfaceFragmentKind::CurvedPatch ? 0 : 1));
        const int requested_order = request.resolvedInterfaceQuadratureOrder();
        if (requested_order < 0) {
            throw std::invalid_argument("cut-interface quadrature order must be nonnegative");
        }
        int quadrature_order = requested_order;
        if (request.achieved_interface_quadrature_order >= 0) {
            quadrature_order =
                std::min(quadrature_order, request.achieved_interface_quadrature_order);
        }
        const std::size_t requested_point_count =
            quadraturePointCount(request);
        const bool segment_high_order =
            kind == CutInterfaceFragmentKind::Segment && quadrature_order > 1;
        const bool curved_patch_high_order =
            kind == CutInterfaceFragmentKind::CurvedPatch && quadrature_order > 1;
        const bool planar_polygon_high_order =
            kind == CutInterfaceFragmentKind::Polygon && quadrature_order > 1;
        const bool can_generate_segment_quadrature =
            segment_high_order && vertices.size() >= 2u && measure > Real{0.0};
        const PlanarTriangleRule* planar_triangle_rule =
            planar_polygon_high_order ? planarPolygonTriangleRule(quadrature_order) : nullptr;
        const bool can_generate_planar_polygon_quadrature =
            planar_polygon_high_order && supports_planar_polygon_rule &&
            planar_triangle_rule != nullptr;
        const bool use_stored_segment_quadrature =
            segment_high_order &&
            quadrature_points.size() >= requested_point_count;
        const bool use_stored_curved_quadrature =
            curved_patch_high_order &&
            quadrature_points.size() >= requested_point_count;
        if (quadrature_order > supported_order ||
            (segment_high_order &&
             !use_stored_segment_quadrature &&
             !can_generate_segment_quadrature) ||
            (planar_polygon_high_order &&
             !can_generate_planar_polygon_quadrature) ||
            (curved_patch_high_order &&
             !use_stored_curved_quadrature)) {
            throw std::invalid_argument("cut-interface quadrature order is not supported for this fragment");
        }

        geometry::CutQuadratureRule rule;
        rule.kind = geometry::CutQuadratureKind::Interface;
        rule.linear_corner_surface = linear_corner_surface;
        rule.side = geometry::CutIntegrationSide::Interface;
        rule.measure = measure;
        rule.parent_measure = Real{0.0};
        rule.volume_fraction = Real{0.0};
        rule.exact_for_constants = true;
        rule.exact_polynomial_order = quadrature_order;
        rule.policy.kind = kind == CutInterfaceFragmentKind::CurvedPatch ||
                                   use_stored_segment_quadrature
                               ? geometry::CutQuadratureConstructionKind::CurvedTopologySubdivision
                               : geometry::CutQuadratureConstructionKind::TopologySubdivision;
        rule.policy.polynomial_order = quadrature_order;
        rule.policy.name = kind == CutInterfaceFragmentKind::CurvedPatch ||
                                   use_stored_segment_quadrature
                               ? "root-polished-level-set-interface"
                               : (quadrature_order == 0
                                      ? "constant-level-set-interface"
                                      : (quadrature_order == 1
                                             ? "linear-level-set-interface"
                                             : (kind == CutInterfaceFragmentKind::Polygon
                                                    ? (quadrature_order == 2
                                                           ? "quadratic-planar-polygon-level-set-interface"
                                                           : "symmetric-planar-polygon-level-set-interface")
                                                    : "gauss-segment-level-set-interface")));
        // An explicitly supplied planar sample set, with no producer or vertices
        // from which to regenerate it, is independent of the scalar coefficients.
        if (vertices.empty() && !quadrature_points.empty() && !linear_corner_surface &&
            kind != CutInterfaceFragmentKind::CurvedPatch && implicit_quadrature_backend.empty() &&
            request.implicit_geometry_mode.empty() && request.implicit_quadrature_backend.empty()) {
            rule.policy.kind = geometry::CutQuadratureConstructionKind::PrescribedInterfaceSamples;
        }
        rule.provenance.embedded_geometry_id = request.source.identifier();
        rule.provenance.cut_topology_id = topology_id;
        rule.provenance.parent_entity = parent_cell;
        rule.provenance.parent_entity_global_id = parent_cell_global_id;
        rule.provenance.owner_rank = owner_rank;
        rule.provenance.marker = interface_marker;
        rule.provenance.cut_topology_revision = stable_id;
        rule.provenance.source_stable_id = stable_id;
        rule.provenance.predicate_policy_key = request.quadrature_policy_key;
        rule.provenance.coefficient_classification_policy =
            request.coefficient_classification_policy;
        rule.provenance.coefficient_classification_band =
            request.resolvedCoefficientClassificationBand();
        rule.provenance.source_value_revision = request.source.value_revision;
        rule.provenance.construction = rule.policy.kind;
        rule.provenance.frame = request.frame;
        rule.provenance.implicit_geometry_mode =
            request.implicit_geometry_mode;
        const std::string selected_backend =
            implicit_quadrature_backend.empty()
                ? request.implicit_quadrature_backend
                : implicit_quadrature_backend;
        rule.provenance.implicit_quadrature_backend = selected_backend;
        rule.provenance.selected_implicit_quadrature_backend =
            selected_backend;
        rule.provenance.implicit_fallback_policy =
            request.implicit_fallback_policy;
        rule.provenance.implicit_fallback_status =
            implicit_fallback_status.empty()
                ? request.implicit_fallback_status
                : implicit_fallback_status;
        rule.provenance.geometry_tangent_policy =
            request.geometry_tangent_policy;
        rule.provenance.implicit_cut_root_tolerance =
            request.implicit_cut_root_tolerance;
        rule.provenance.implicit_cut_root_coordinate_tolerance =
            request.implicit_cut_root_coordinate_tolerance;
        rule.provenance.implicit_cut_root_max_iterations =
            request.implicit_cut_root_max_iterations;
        rule.provenance.requested_quadrature_order = requested_order;
        rule.provenance.achieved_quadrature_order = quadrature_order;
        rule.provenance_id = request.source.identifier();
        rule.frame = request.frame;
        rule.curved_geometry =
            kind == CutInterfaceFragmentKind::CurvedPatch ||
            use_stored_segment_quadrature;
        if (kind == CutInterfaceFragmentKind::Polygon && planar_triangle_rule != nullptr) {
            // Fan triangles of the planar polygon, each with the triangle rule
            // of the requested degree.
            const auto& barycentric = planar_triangle_rule->barycentric;
            const std::size_t expected_point_count =
                barycentric.size() * (vertices.size() - 2u);
            rule.points.reserve(expected_point_count);
            Real fan_measure = Real{0.0};
            for (std::size_t i = 1u; i + 1u < vertices.size(); ++i) {
                const auto& a = vertices[0];
                const auto& b = vertices[i];
                const auto& c = vertices[i + 1u];
                const std::array<Real, 3> ab{{b.point[0] - a.point[0],
                                               b.point[1] - a.point[1],
                                               b.point[2] - a.point[2]}};
                const std::array<Real, 3> ac{{c.point[0] - a.point[0],
                                               c.point[1] - a.point[1],
                                               c.point[2] - a.point[2]}};
                const std::array<Real, 3> cross{{ab[1] * ac[2] - ab[2] * ac[1],
                                                  ab[2] * ac[0] - ab[0] * ac[2],
                                                  ab[0] * ac[1] - ab[1] * ac[0]}};
                const Real triangle_measure =
                    Real{0.5} * std::sqrt(cross[0] * cross[0] +
                                           cross[1] * cross[1] +
                                           cross[2] * cross[2]);
                if (!std::isfinite(triangle_measure) || triangle_measure <= Real{0.0}) {
                    continue;
                }
                fan_measure += triangle_measure;
                for (std::size_t q = 0u; q < barycentric.size(); ++q) {
                    const auto& lambda = barycentric[q];
                    geometry::CutQuadraturePoint qp;
                    for (std::size_t component = 0u; component < 3u; ++component) {
                        qp.point[component] = lambda[0] * a.point[component] +
                                              lambda[1] * b.point[component] +
                                              lambda[2] * c.point[component];
                        qp.parent_coordinate[component] =
                            lambda[0] * a.parent_coordinate[component] +
                            lambda[1] * b.parent_coordinate[component] +
                            lambda[2] * c.parent_coordinate[component];
                    }
                    qp.normal = normal;
                    // Equal thirds divide, so the degree-2 weights keep their bits.
                    qp.weight = planar_triangle_rule->weight_fraction[q] == Real{1.0} / Real{3.0}
                                    ? triangle_measure / Real{3.0}
                                    : triangle_measure * planar_triangle_rule->weight_fraction[q];
                    qp.reference_measure_factor = Real{2.0} * triangle_measure;
                    rule.points.push_back(qp);
                }
            }
            if (!std::isfinite(fan_measure) || fan_measure <= Real{0.0} ||
                rule.points.size() != expected_point_count) {
                throw std::invalid_argument(
                    "planar polygon cut-interface quadrature fan is degenerate");
            }
            const Real normalization = measure / fan_measure;
            for (auto& point : rule.points) {
                point.weight *= normalization;
                point.reference_measure_factor *= normalization;
            }
        } else if (kind == CutInterfaceFragmentKind::Segment &&
            vertices.size() >= 2u &&
            quadrature_order > 1 &&
            measure > Real{0.0} &&
            !use_stored_segment_quadrature) {
            const auto interpolate_point = [](const std::array<Real, 3>& a,
                                              const std::array<Real, 3>& b,
                                              Real t) {
                return std::array<Real, 3>{{
                    (Real{1.0} - t) * a[0] + t * b[0],
                    (Real{1.0} - t) * a[1] + t * b[1],
                    (Real{1.0} - t) * a[2] + t * b[2],
                }};
            };
            const auto& a = vertices[0].point;
            const auto& b = vertices[1].point;
            const auto add_point = [&](Real t, Real weight_fraction) {
                geometry::CutQuadraturePoint qp;
                qp.point = interpolate_point(a, b, t);
                qp.normal = normal;
                qp.weight = measure * weight_fraction;
                qp.parent_coordinate = qp.point;
                qp.reference_measure_factor = measure;
                rule.points.push_back(qp);
            };
            if (quadrature_order <= 3) {
                constexpr Real offset = Real{0.28867513459481288225};
                add_point(Real{0.5} - offset, Real{0.5});
                add_point(Real{0.5} + offset, Real{0.5});
            } else {
                constexpr Real offset = Real{0.38729833462074168852};
                add_point(Real{0.5} - offset, Real{5.0} / Real{18.0});
                add_point(Real{0.5}, Real{4.0} / Real{9.0});
                add_point(Real{0.5} + offset, Real{5.0} / Real{18.0});
            }
        } else {
            rule.points.reserve(quadrature_points.size());
            for (const auto& point : quadrature_points) {
                geometry::CutQuadraturePoint qp;
                qp.point = point.point;
                qp.normal = point.normal;
                qp.weight = point.weight;
                qp.parent_coordinate = point.parent_coordinate;
                qp.reference_measure_factor =
                    point.reference_measure_factor > Real{0.0}
                        ? point.reference_measure_factor
                        : point.weight;
                qp.level_set_residual = point.level_set_residual;
                qp.gradient_norm = point.gradient_norm;
                rule.points.push_back(qp);
            }
        }
        return rule;
    }
};

struct CutInterfaceDomainSummary {
    int interface_marker{-1};
    std::size_t fragment_count{0};
    std::size_t active_fragment_count{0};
    std::size_t volume_region_count{0};
    std::size_t active_volume_region_count{0};
    // Existing interface-only count kept for API compatibility.
    std::size_t quadrature_point_count{0};
    std::size_t volume_quadrature_point_count{0};
    std::size_t total_quadrature_point_count{0};
    std::size_t degenerate_fragment_count{0};
    Real measure{0.0};
    Real negative_volume_measure{0.0};
    Real positive_volume_measure{0.0};
};

struct GeneratedInterfaceSensitivitySample {
    std::array<Real, 3> parent_parametric_coordinate{{0.0, 0.0, 0.0}};
    std::vector<MeshIndex> influencing_parent_geometry_dofs{};
    std::vector<Real> shape_values{};
    std::vector<std::array<Real, 3>> shape_gradients{};
};

struct GeneratedInterfaceSensitivityRecord {
    MeshIndex parent_cell{static_cast<MeshIndex>(-1)};
    std::string target_kind{};
    std::string construction_policy{};
    std::string provenance_id{};
    std::uint64_t source_stable_id{0};
    std::uint64_t cut_topology_revision{0};
    std::uint64_t quadrature_policy_key{0};
    bool ad_compatible{false};
    bool location_sensitivity_available{false};
    bool jacobian_sensitivity_available{false};
    bool measure_sensitivity_available{false};
    bool normal_sensitivity_available{false};
    bool quadrature_weight_sensitivity_available{false};
    std::vector<MeshIndex> parent_geometry_dofs{};
    std::vector<GeneratedInterfaceSensitivitySample> samples{};
};

struct GeneratedInterfaceTwoSidedBinding {
    int interface_marker{-1};
    MeshIndex parent_cell{static_cast<MeshIndex>(-1)};
    std::uint64_t interface_stable_id{0};
    std::string interface_topology_id{};
    std::array<Real, 3> normal{{1.0, 0.0, 0.0}};
    CutInterfaceSideTag minus_side{CutInterfaceSideTag::Negative};
    CutInterfaceSideTag plus_side{CutInterfaceSideTag::Positive};
    std::vector<std::uint64_t> negative_volume_region_stable_ids{};
    std::vector<std::uint64_t> positive_volume_region_stable_ids{};

    [[nodiscard]] bool hasNegativeSide() const noexcept {
        return !negative_volume_region_stable_ids.empty();
    }

    [[nodiscard]] bool hasPositiveSide() const noexcept {
        return !positive_volume_region_stable_ids.empty();
    }

    [[nodiscard]] bool complete() const noexcept {
        return interface_marker >= 0 &&
               parent_cell >= static_cast<MeshIndex>(0) &&
               interface_stable_id != 0 &&
               hasNegativeSide() &&
               hasPositiveSide();
    }
};

[[nodiscard]] inline std::uint64_t cutInterfaceStableId(
    int interface_marker,
    GlobalIndex parent_cell_identity,
    LocalIndex local_fragment_index,
    std::uint64_t source_revision) noexcept {
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](std::uint64_t value) noexcept {
        h ^= value;
        h *= 1099511628211ull;
    };
    mix(static_cast<std::uint64_t>(interface_marker));
    mix(static_cast<std::uint64_t>(parent_cell_identity));
    mix(static_cast<std::uint64_t>(local_fragment_index));
    mix(source_revision);
    return h;
}

[[nodiscard]] inline std::uint64_t cutVolumeStableId(
    int interface_marker,
    GlobalIndex parent_cell_identity,
    LocalIndex local_region_index,
    geometry::CutIntegrationSide side,
    std::uint64_t source_revision) noexcept {
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](std::uint64_t value) noexcept {
        h ^= value;
        h *= 1099511628211ull;
    };
    mix(static_cast<std::uint64_t>(interface_marker));
    mix(static_cast<std::uint64_t>(parent_cell_identity));
    mix(static_cast<std::uint64_t>(local_region_index));
    mix(static_cast<std::uint64_t>(side));
    mix(source_revision);
    // Zero is reserved for an unavailable identity.
    return h == 0u ? 1u : h;
}

[[nodiscard]] inline std::string canonicalGeneratedCellTopologyId(
    std::string topology_id,
    MeshIndex local_parent_cell,
    GlobalIndex global_parent_cell)
{
    if (topology_id.empty() ||
        global_parent_cell == INVALID_GLOBAL_INDEX ||
        global_parent_cell == static_cast<GlobalIndex>(local_parent_cell)) {
        return topology_id;
    }
    const std::string local_prefix =
        "cell-" + std::to_string(local_parent_cell) + "-";
    if (topology_id.compare(0u, local_prefix.size(), local_prefix) != 0) {
        return topology_id;
    }
    return "cell-" + std::to_string(global_parent_cell) + "-" +
           topology_id.substr(local_prefix.size());
}

[[nodiscard]] inline bool cutQuadratureRuleDeterministicLess(
    const geometry::CutQuadratureRule& a,
    const geometry::CutQuadratureRule& b) noexcept {
    const auto a_parent =
        a.provenance.parent_entity_global_id != INVALID_GLOBAL_INDEX
            ? a.provenance.parent_entity_global_id
            : static_cast<GlobalIndex>(a.provenance.parent_entity);
    const auto b_parent =
        b.provenance.parent_entity_global_id != INVALID_GLOBAL_INDEX
            ? b.provenance.parent_entity_global_id
            : static_cast<GlobalIndex>(b.provenance.parent_entity);
    if (a_parent != b_parent) {
        return a_parent < b_parent;
    }
    const auto a_boundary =
        a.provenance.parent_boundary_entity_global_id != INVALID_GLOBAL_INDEX
            ? a.provenance.parent_boundary_entity_global_id
            : static_cast<GlobalIndex>(a.provenance.parent_boundary_entity);
    const auto b_boundary =
        b.provenance.parent_boundary_entity_global_id != INVALID_GLOBAL_INDEX
            ? b.provenance.parent_boundary_entity_global_id
            : static_cast<GlobalIndex>(b.provenance.parent_boundary_entity);
    if (a_boundary != b_boundary) {
        return a_boundary < b_boundary;
    }
    if (a.side != b.side) {
        return a.side < b.side;
    }
    if (a.provenance.marker != b.provenance.marker) {
        return a.provenance.marker < b.provenance.marker;
    }
    if (a.provenance.cut_topology_id != b.provenance.cut_topology_id) {
        return a.provenance.cut_topology_id < b.provenance.cut_topology_id;
    }
    return a.provenance.cut_topology_revision <
           b.provenance.cut_topology_revision;
}

class LevelSetInterfaceDomain {
public:
    LevelSetInterfaceDomain() = default;

    explicit LevelSetInterfaceDomain(CutInterfaceDomainRequest request)
        : request_(std::move(request))
    {
    }

    [[nodiscard]] const CutInterfaceDomainRequest& request() const noexcept {
        return request_;
    }

    [[nodiscard]] CutInterfaceDomainRequest& mutableRequest() noexcept {
        return request_;
    }

    [[nodiscard]] int marker() const noexcept {
        return request_.interface_marker;
    }

    [[nodiscard]] bool empty() const noexcept {
        return fragments_.empty();
    }

    [[nodiscard]] const std::vector<CutInterfaceFragment>& fragments() const noexcept {
        return fragments_.values();
    }

    [[nodiscard]] const std::vector<CutInterfaceVolumeRegion>& volumeRegions() const noexcept {
        return volume_regions_.values();
    }

    using ParentPhase = std::pair<MeshIndex, geometry::CutIntegrationSide>;

    [[nodiscard]] bool hasExactMaterialGeometry() const noexcept {
        return request_.implicit_geometry_mode == "PlanarMaterial" &&
               request_.implicit_quadrature_backend == "PlanarMaterial";
    }

    /** Apply a nodal cut volume-fraction threshold to each entire phase of a
     * parent, which subdivision may split into many integration regions (the
     * phase's fraction is the exact sum of its regions' fractions, rounded
     * once).  Exact material geometry already supplies positive-measure
     * regions and their incidence, so retain each such region regardless of
     * fraction.
     */
    [[nodiscard]] std::set<ParentPhase> prunedVolumePhases(Real minimum_fraction) const {
        if (hasExactMaterialGeometry()) {
            return {};
        }
        std::map<ParentPhase, systems::ExactAccumulator> candidate_fractions;
        for (const auto& region : volumeRegions()) {
            if (region.active() && !region.full_cell_equivalent &&
                region.volume_fraction > 0 && region.volume_fraction < minimum_fraction) {
                candidate_fractions.try_emplace({region.parent_cell, region.side});
            }
        }
        if (candidate_fractions.empty()) {
            return {};
        }
        for (const auto& region : volumeRegions()) {
            if (region.active()) {
                const auto candidate = candidate_fractions.find({region.parent_cell, region.side});
                if (candidate != candidate_fractions.end()) {
                    candidate->second.add(region.volume_fraction);
                }
            }
        }
        std::set<ParentPhase> pruned;
        for (const auto& [phase, fraction] : candidate_fractions) {
            if (fraction.value() < minimum_fraction) {
                pruned.insert(phase);
            }
        }
        return pruned;
    }

    [[nodiscard]] const std::vector<GeneratedInterfaceSensitivityRecord>&
    sensitivityRecords() const noexcept {
        return sensitivity_records_.values();
    }

    /** Number of domain copies sharing the volume-region array (memory reports). */
    [[nodiscard]] long volumeRegionShareCount() const noexcept {
        return volume_regions_.shareCount();
    }

    [[nodiscard]] std::vector<MeshIndex> cutCells() const {
        std::vector<MeshIndex> cells;
        for (const auto& fragment : fragments_) {
            if (fragment.active()) {
                cells.push_back(fragment.parent_cell);
            }
        }
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        return cells;
    }

    void clearFragments() {
        fragments_.clear();
        volume_regions_.clear();
        sensitivity_records_.clear();
    }

    void addFragment(CutInterfaceFragment fragment) {
        if (fragment.interface_marker < 0) {
            fragment.interface_marker = request_.interface_marker;
        }
        if (fragment.local_fragment_index == INVALID_LOCAL_INDEX) {
            fragment.local_fragment_index = static_cast<LocalIndex>(fragments_.size());
        }
        fragment.topology_id = canonicalGeneratedCellTopologyId(
            std::move(fragment.topology_id),
            fragment.parent_cell,
            fragment.parent_cell_global_id);
        fragment.branch_id = canonicalGeneratedCellTopologyId(
            std::move(fragment.branch_id),
            fragment.parent_cell,
            fragment.parent_cell_global_id);
        if (fragment.stable_id == 0) {
            const auto parent_identity =
                fragment.parent_cell_global_id != INVALID_GLOBAL_INDEX
                    ? fragment.parent_cell_global_id
                    : static_cast<GlobalIndex>(fragment.parent_cell);
            fragment.stable_id =
                cutInterfaceStableId(fragment.interface_marker,
                                     parent_identity,
                                     fragment.local_fragment_index,
                                     request_.source.value_revision);
        }
        fragments_.push_back(std::move(fragment));
    }

    void addVolumeRegion(CutInterfaceVolumeRegion region) {
        if (region.interface_marker < 0) {
            region.interface_marker = request_.interface_marker;
        }
        if (region.local_region_index == INVALID_LOCAL_INDEX) {
            region.local_region_index = static_cast<LocalIndex>(volume_regions_.size());
        }
        region.topology_id = canonicalGeneratedCellTopologyId(
            std::move(region.topology_id),
            region.parent_cell,
            region.parent_cell_global_id);
        if (region.stable_id == 0) {
            const auto parent_identity =
                region.parent_cell_global_id != INVALID_GLOBAL_INDEX
                    ? region.parent_cell_global_id
                    : static_cast<GlobalIndex>(region.parent_cell);
            region.stable_id =
                cutVolumeStableId(region.interface_marker,
                                  parent_identity,
                                  region.local_region_index,
                                  region.side,
                                  request_.source.value_revision);
        }
        volume_regions_.push_back(std::move(region));
    }

    void clearSensitivityRecords() {
        sensitivity_records_.clear();
    }

    void addSensitivityRecord(GeneratedInterfaceSensitivityRecord record) {
        sensitivity_records_.push_back(std::move(record));
    }

    [[nodiscard]] std::vector<geometry::CutQuadratureRule> interfaceQuadratureRules() const {
        std::vector<geometry::CutQuadratureRule> rules;
        rules.reserve(fragments_.size());
        for (const auto& fragment : fragments_) {
            if (fragment.active()) {
                rules.push_back(fragment.toCutQuadratureRule(request_));
            }
        }
        std::sort(rules.begin(), rules.end(), cutQuadratureRuleDeterministicLess);
        return rules;
    }

    [[nodiscard]] std::vector<geometry::CutQuadratureRule> volumeQuadratureRules() const {
        return volumeQuadratureRules(
            [](const CutInterfaceVolumeRegion&) noexcept { return false; });
    }

    /**
     * volumeQuadratureRules(), except that the rule of every region for
     * which skip_points(region) is true has an empty point list
     * (toCutQuadratureRuleWithoutPoints()).
     *
     * The active regions are ordered by volumeRuleRegionOrder() and only
     * then materialized, so no rule is moved while sorting.  When two regions
     * have equal keys, the rules are materialized in region order and sorted
     * as rules, as before, so the result is the same in every case.
     */
    template <typename SkipPoints>
    [[nodiscard]] std::vector<geometry::CutQuadratureRule> volumeQuadratureRules(
        SkipPoints&& skip_points) const {
        std::vector<geometry::CutQuadratureRule> rules;
        assignVolumeQuadratureRules(std::forward<SkipPoints>(skip_points), rules);
        return rules;
    }

    /**
     * Gives `rules` the value of volumeQuadratureRules(skip_points): its first
     * elements are assigned in place (CutInterfaceVolumeRegion::
     * assignCutQuadratureRule()), so rules of an earlier build lend their
     * storage, and it is resized to the number of rules.
     */
    template <typename SkipPoints>
    void assignVolumeQuadratureRules(
        SkipPoints&& skip_points,
        std::vector<geometry::CutQuadratureRule>& rules) const {
        const auto& regions = volume_regions_.values();
        const auto assign = [&](const CutInterfaceVolumeRegion& region,
                                geometry::CutQuadratureRule& rule) {
            if (skip_points(region)) {
                region.assignCutQuadratureRuleWithoutPoints(request_, rule);
            } else {
                region.assignCutQuadratureRule(request_, rule);
            }
        };
        if (const auto order = volumeRuleRegionOrder()) {
            rules.resize(order->size());
            for (std::size_t i = 0; i < order->size(); ++i) {
                assign(regions[(*order)[i]], rules[i]);
            }
            return;
        }
        const auto active = static_cast<std::size_t>(std::count_if(
            regions.begin(), regions.end(),
            [](const CutInterfaceVolumeRegion& region) { return region.active(); }));
        rules.resize(active);
        std::size_t next = 0;
        for (const auto& region : regions) {
            if (region.active()) {
                assign(region, rules[next++]);
            }
        }
        std::sort(rules.begin(), rules.end(), cutQuadratureRuleDeterministicLess);
    }

    /**
     * The indices in volumeRegions() of the active regions, in the order of
     * the rules volumeQuadratureRules() returns, when no two of them have
     * equal keys; otherwise nullopt.  The key is the one
     * cutQuadratureRuleDeterministicLess reads from their rules (parent cell,
     * side, marker, topology id, stable id; a volume rule has no boundary
     * parent), so a consumer can visit the regions in rule order and
     * materialize only the rules it needs.
     */
    [[nodiscard]] std::optional<std::vector<std::size_t>>
    volumeRuleRegionOrder() const {
        const auto& regions = volume_regions_.values();
        std::vector<std::size_t> order;
        order.reserve(regions.size());
        for (std::size_t i = 0; i < regions.size(); ++i) {
            if (regions[i].active()) {
                order.push_back(i);
            }
        }
        const auto region_less = [&regions](std::size_t ia,
                                            std::size_t ib) noexcept {
            const auto& a = regions[ia];
            const auto& b = regions[ib];
            const auto a_parent =
                a.parent_cell_global_id != INVALID_GLOBAL_INDEX
                    ? a.parent_cell_global_id
                    : static_cast<GlobalIndex>(a.parent_cell);
            const auto b_parent =
                b.parent_cell_global_id != INVALID_GLOBAL_INDEX
                    ? b.parent_cell_global_id
                    : static_cast<GlobalIndex>(b.parent_cell);
            if (a_parent != b_parent) {
                return a_parent < b_parent;
            }
            if (a.side != b.side) {
                return a.side < b.side;
            }
            if (a.interface_marker != b.interface_marker) {
                return a.interface_marker < b.interface_marker;
            }
            if (a.topology_id != b.topology_id) {
                return a.topology_id < b.topology_id;
            }
            return a.stable_id < b.stable_id;
        };
        std::sort(order.begin(), order.end(), region_less);
        const bool distinct_keys =
            std::adjacent_find(order.begin(),
                               order.end(),
                               [&region_less](std::size_t a, std::size_t b) {
                                   return !region_less(a, b);
                               }) == order.end();
        if (!distinct_keys) {
            return std::nullopt;
        }
        return order;
    }

    [[nodiscard]] std::vector<GeneratedInterfaceTwoSidedBinding>
    twoSidedParentCellBindings() const {
        return twoSidedBindings(false);
    }

    /// Use the actual incident region when the geometry producer supplies
    /// it. Older producers retain the established parent-cell binding.
    [[nodiscard]] std::vector<GeneratedInterfaceTwoSidedBinding>
    twoSidedIntegrationBindings() const {
        return twoSidedBindings(true);
    }

private:
    [[nodiscard]] std::vector<GeneratedInterfaceTwoSidedBinding>
    twoSidedBindings(bool use_incidence) const {
        // Active volume regions keyed by (parent cell, marker) and, within a
        // key, by region index: each fragment visits exactly the regions a
        // scan over all regions would accept, in the same order.
        struct RegionKey {
            MeshIndex parent_cell;
            int interface_marker;
            std::size_t index;
        };
        const auto same_parent_less = [](const RegionKey& a,
                                         const RegionKey& b) noexcept {
            if (a.parent_cell != b.parent_cell) {
                return a.parent_cell < b.parent_cell;
            }
            return a.interface_marker < b.interface_marker;
        };
        std::vector<RegionKey> region_keys;
        region_keys.reserve(volume_regions_.size());
        for (std::size_t i = 0; i < volume_regions_.size(); ++i) {
            const auto& region = volume_regions_[i];
            if (region.active()) {
                region_keys.push_back(
                    RegionKey{region.parent_cell, region.interface_marker, i});
            }
        }
        std::sort(region_keys.begin(),
                  region_keys.end(),
                  [&same_parent_less](const RegionKey& a,
                                      const RegionKey& b) noexcept {
                      if (same_parent_less(a, b)) {
                          return true;
                      }
                      if (same_parent_less(b, a)) {
                          return false;
                      }
                      return a.index < b.index;
                  });

        std::vector<GeneratedInterfaceTwoSidedBinding> bindings;
        bindings.reserve(fragments_.size());
        for (const auto& fragment : fragments_) {
            if (!fragment.active()) {
                continue;
            }
            GeneratedInterfaceTwoSidedBinding binding;
            binding.interface_marker = fragment.interface_marker;
            binding.parent_cell = fragment.parent_cell;
            binding.interface_stable_id = fragment.stable_id;
            binding.interface_topology_id = fragment.topology_id;
            binding.normal = fragment.normal;
            binding.minus_side = fragment.minus_side;
            binding.plus_side = fragment.plus_side;
            const auto [first, last] = std::equal_range(
                region_keys.begin(),
                region_keys.end(),
                RegionKey{fragment.parent_cell, fragment.interface_marker, 0u},
                same_parent_less);
            for (auto key = first; key != last; ++key) {
                const auto& region = volume_regions_[key->index];
                if (use_incidence && fragment.volume_incidence) {
                    const auto& incidence = *fragment.volume_incidence;
                    const auto incident = region.side == geometry::CutIntegrationSide::Negative
                                              ? incidence.negative : incidence.positive;
                    if (region.stable_id != incident) continue;
                }
                if (region.side == geometry::CutIntegrationSide::Negative) {
                    binding.negative_volume_region_stable_ids.push_back(
                        region.stable_id);
                } else if (region.side == geometry::CutIntegrationSide::Positive) {
                    binding.positive_volume_region_stable_ids.push_back(
                        region.stable_id);
                }
            }
            if (use_incidence && fragment.volume_incidence &&
                (binding.negative_volume_region_stable_ids.size() !=
                     std::size_t(fragment.volume_incidence->negative != 0u) ||
                 binding.positive_volume_region_stable_ids.size() !=
                     std::size_t(fragment.volume_incidence->positive != 0u))) {
                throw std::invalid_argument("interface fragment has inconsistent incident volume identities");
            }
            bindings.push_back(std::move(binding));
        }
        std::sort(bindings.begin(),
                  bindings.end(),
                  [](const GeneratedInterfaceTwoSidedBinding& a,
                     const GeneratedInterfaceTwoSidedBinding& b) noexcept {
                      if (a.parent_cell != b.parent_cell) {
                          return a.parent_cell < b.parent_cell;
                      }
                      if (a.interface_marker != b.interface_marker) {
                          return a.interface_marker < b.interface_marker;
                      }
                      return a.interface_stable_id < b.interface_stable_id;
                  });
        return bindings;
    }

public:
    [[nodiscard]] CutInterfaceDomainSummary summary() const noexcept {
        CutInterfaceDomainSummary s;
        s.interface_marker = request_.interface_marker;
        s.fragment_count = fragments_.size();
        s.volume_region_count = volume_regions_.size();
        for (const auto& fragment : fragments_) {
            if (fragment.degeneracy != CutInterfaceDegeneracy::None) {
                ++s.degenerate_fragment_count;
            }
            if (!fragment.active()) {
                continue;
            }
            ++s.active_fragment_count;
            s.quadrature_point_count += fragment.quadraturePointCount(request_);
            s.measure += fragment.measure;
        }
        for (const auto& region : volume_regions_) {
            if (!region.active()) {
                continue;
            }
            ++s.active_volume_region_count;
            s.volume_quadrature_point_count += region.quadraturePointCount();
            if (region.side == geometry::CutIntegrationSide::Negative) {
                s.negative_volume_measure += region.measure;
            } else if (region.side == geometry::CutIntegrationSide::Positive) {
                s.positive_volume_measure += region.measure;
            }
        }
        s.total_quadrature_point_count =
            s.quadrature_point_count + s.volume_quadrature_point_count;
        return s;
    }

private:
    CutInterfaceDomainRequest request_{};
    // Copies of a domain (lifecycle caches, returned results, snapshots)
    // share these arrays until one copy adds or clears entries.
    CopyOnWriteVector<CutInterfaceFragment> fragments_{};
    CopyOnWriteVector<CutInterfaceVolumeRegion> volume_regions_{};
    CopyOnWriteVector<GeneratedInterfaceSensitivityRecord> sensitivity_records_{};
};

} // namespace interfaces
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_INTERFACES_LEVELSETINTERFACEDOMAIN_H
