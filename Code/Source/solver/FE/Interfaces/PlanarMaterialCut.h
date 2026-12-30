/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_INTERFACES_PLANARMATERIALCUT_H
#define SVMP_FE_INTERFACES_PLANARMATERIALCUT_H

#include "Interfaces/LevelSetGeometrySnapshot.h"

#include <array>
#include <compare>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace svmp::FE::interfaces
{

namespace detail { struct PlanarMaterialCutBuilder; struct PlanarMaterialContactEvidence; }

using PlanarTriangleCoordinates = std::array<std::array<Real, 3>, 3>;

/// Individually valid incoming images overlap or leave an unpaired material seam.
class PlanarMaterialImageConflict : public std::invalid_argument {
  public:
    using std::invalid_argument::invalid_argument;
};

/// Source identity in one registered material partition.
struct PlanarMaterialSourceId {
    GlobalIndex parent;
    std::uint64_t region;
    LocalIndex simplex;
    auto operator<=>(const PlanarMaterialSourceId&) const = default;
    [[nodiscard]] std::string description() const;
};

/// First change at an exposed material boundary. The clock and physical step
/// duration enclosures each contain either one exact Real or adjacent Reals.
/// A point followed by interpenetration has no positive span at its onset.
struct PlanarMaterialContact {
    std::array<Real, 2> time, step_elapsed;
    bool positive_span, at_leg_end;
    std::array<PlanarMaterialSourceId, 2> sources;
    std::array<Real, 4> bounds; // common swept xy bounding box
    std::shared_ptr<const detail::PlanarMaterialContactEvidence> evidence;
    /// True when the corrected contact covers every required pair of material
    /// intervals at the same physical and elapsed clocks.
    [[nodiscard]] bool coversMaterialEvent(const PlanarMaterialContact& required) const;
    /// True when each distinct required material interval intersects this event
    /// in positive length. Used with the actually retained wet traces.
    [[nodiscard]] bool intersectsEachMaterialSpan(const PlanarMaterialContact& required) const;
    /// Equal paired material intervals, independent of their new physical position.
    [[nodiscard]] bool sameMaterialEvent(const PlanarMaterialContact& other) const;
    /// "shared material contact" when the span is positive and both enclosures are
    /// one Real, else "unresolved material contact"; then both sources, the clock and
    /// step-duration enclosures and the swept box, each Real with max_digits10 digits.
    [[nodiscard]] std::string description() const;
};

/// One affine trajectory of a material triangle. The three arrays use the
/// same vertex order. Departure and arrival are physical positions; the
/// source coordinates refer to the accepted background parent. A positive
/// interface_edges[i] identifies the transported interface on edge i -> i+1.
/// Edges inside the material or on a physical wall have identity zero.
struct PlanarMaterialTriangle {
    GlobalIndex source_parent_global_id{INVALID_GLOBAL_INDEX};
    std::uint64_t source_region{0};
    LocalIndex source_simplex{0};
    PlanarTriangleCoordinates source_coordinates{};
    PlanarTriangleCoordinates departure{};
    PlanarTriangleCoordinates arrival{};
    std::array<std::uint64_t, 3> interface_edges{};
    /// Exact chart coordinates retained when their rounded field-evaluation
    /// coordinates lose incidence. An affine field also supplies its exact image. Preserve
    /// these words when migrating or saving a traced triangle. An external
    /// triangle supplied in machine coordinates leaves this empty.
    std::vector<std::uint64_t> source_chart_words{};
    /// Conservative xmin, ymin, xmax, ymax of the material image, including
    /// rounding of the public departure coordinates.
    [[nodiscard]] std::array<Real, 4> arrivalBounds() const;
    /// Reject a non-finite, collapsed or folded chart, including a trajectory
    /// that leaves every visible target parent.
    void validate() const;

    /// Evaluate a parent's planar P1 field at the original material vertices.
    [[nodiscard]] PlanarTriangleCoordinates sourceP1VertexValues(const PlanarTriangleCoordinates& field) const;

    /// Recompute the image from the same exact departure with one physical xy
    /// displacement per original vertex. Source charts and edge identities persist.
    [[nodiscard]] PlanarMaterialTriangle
    withVertexDisplacements(const PlanarTriangleCoordinates& displacements) const;
    /// Follow a trajectory with velocity linear in time at each material
    /// vertex. Both velocity arrays use the original simplex vertex order.
    [[nodiscard]] PlanarMaterialTriangle withLinearRateInTime(
        Real elapsed, const PlanarTriangleCoordinates& initial, const PlanarTriangleCoordinates& final) const;
};

/// A positive-area piece of a source image inside one fixed background
/// triangle. Corresponding vertices give the affine pullback for fields at
/// any receiving quadrature point. jacobian is new physical area / old area.
struct PlanarMaterialOverlap {
    GlobalIndex source_parent_global_id{INVALID_GLOBAL_INDEX};
    std::uint64_t source_region{0};
    LocalIndex source_simplex{0};
    MeshIndex target_parent{-1};
    std::uint64_t target_region{0};
    PlanarTriangleCoordinates source_coordinates{};
    PlanarTriangleCoordinates target_coordinates{};
    Real jacobian{0};
    Real source_measure{0}; // physical area of this piece before transport
    bool operator==(const PlanarMaterialOverlap&) const = default;
};

/// A quadrature sample on a single affine source-to-target chart. The
/// two weights integrate in old and new physical area, respectively. The
/// velocity is the instantaneous material velocity on the receiving chart,
/// evaluated before rounding the two physical positions.
struct PlanarMaterialTrajectoryPoint {
    GlobalIndex source_parent_global_id{INVALID_GLOBAL_INDEX};
    std::uint64_t source_region{0};
    LocalIndex source_simplex{0};
    std::array<Real, 3> source_coordinate{}; // accepted parent reference coordinates
    std::array<Real, 3> old_position{}, new_position{}, velocity{}; // physical
    std::array<std::array<Real, 2>, 2> velocity_gradient{}; // dw_i/dx_new_j
    Real jacobian{0}; // new physical area / old physical area
    Real old_weight{0}, new_weight{0};
};

enum class PlanarMaterialTrajectoryScope { Owned, LocallyVisible };

struct PlanarMaterialTrajectoryRule {
    geometry::CutQuadratureRule receiving_rule; // target parent reference points and weights
    std::vector<PlanarMaterialTrajectoryPoint> points; // in receiving_rule.points order
};

struct PlanarMaterialP1Transfer {
    std::array<Real, 9> receiving_mass{};  // row-major, receiving test/trial
    std::array<Real, 9> source_coupling{}; // receiving test, source trial
};

/// Integrate N_new N_new and N_new N_old with the same old physical
/// measure on an overlap. Scatter by the target/source region and parent
/// of that overlap. The optional weight is evaluated in old parent coordinates.
/// Throws std::range_error if the quadrature products exceed the accumulator's
/// normal range or a nonzero moment cannot be stored with Real relative precision.
[[nodiscard]] PlanarMaterialP1Transfer
planarMaterialP1Transfer(const PlanarMaterialOverlap& overlap, int quadrature_order,
                         const std::function<Real(const std::array<Real, 3>&)>& source_weight = {});

using PlanarMaterialPositionMap = std::function<std::array<Real, 3>(
    const CutInterfaceVolumeRegion&, const std::array<Real, 3>& source_coordinate,
    const std::array<Real, 3>& departure)>;

/// Vector coefficients at the three parent P1 nodes for one connected wet region,
/// in the locally visible parent's basis order.
using PlanarMaterialP1Coefficients =
    std::function<PlanarTriangleCoordinates(const CutInterfaceVolumeRegion&)>;
using PlanarMaterialP1Displacement = PlanarMaterialP1Coefficients;

/// A positive-length wet interval in an oriented background edge chart.
struct PlanarMaterialFacetInterval {
    std::uint64_t volume_region{0};
    /// Lossless endpoint representation for exchanging incidences between owners.
    std::vector<std::uint64_t> endpoint_words;
    bool operator==(const PlanarMaterialFacetInterval&) const = default;
    /// Compare intervals expressed in the same orientation of the same mesh edge.
    [[nodiscard]] bool sharesPositiveLength(const PlanarMaterialFacetInterval& other) const;
    /// Integrals of (1-t, t) on this exact interval in the oriented unit edge.
    [[nodiscard]] std::array<long double, 2> linearTraceMoments() const;
};

class PlanarMaterialCut
{
  public:
    LevelSetInterfaceDomain domain;
    LevelSetGeometryScalarEvaluator evaluator;
    /// Each target owner contributes its volume overlaps once to the transfer.
    /// The domain and its evaluator also cover the locally visible ghost cells.
    std::vector<PlanarMaterialOverlap> overlaps;
    /// Material edge identity in domain.fragments() order. Multiple receiving
    /// parents or exposed intervals may refer to the same incoming edge.
    std::vector<std::uint64_t> interface_edges;

    /// Verify that the owned overlap records match the producer's registered
    /// partition, including both charts and multiplicities, in any traversal order.
    void validateRegisteredOverlaps() const;

    /// Content signature of all original owner trajectories before destination clipping.
    /// Distributed production gives every receiver the same partition-independent value.
    [[nodiscard]] std::uint64_t trajectorySourceDigest() const;

    /// Does this snapshot domain retain the producer's frozen request and regions?
    [[nodiscard]] bool matchesTrajectoryDomain(const LevelSetInterfaceDomain& frozen) const;

    /// Materialize explicit overlap-resolved rules on negative regions.
    /// Owned counts physical integrals once. LocallyVisible includes each halo
    /// parent's own reference coordinates for assembly restricted to owned rows.
    /// The map duration and the time operator's duration must be the same
    /// positive finite interval (for a stage map, both are the stage interval).
    /// Each rule uses the frozen region's requested volume order; a filled
    /// parent retains all its material charts. No source mesh access is needed.
    [[nodiscard]] std::vector<PlanarMaterialTrajectoryRule>
    trajectoryQuadrature(Real map_elapsed, Real assembly_elapsed,
                         PlanarMaterialTrajectoryScope scope = PlanarMaterialTrajectoryScope::Owned) const;

    /// Maximum Euclidean mismatch between a P1 field and instantaneous
    /// trajectory velocity over all the owner's wet overlaps.
    [[nodiscard]] Real maximumP1TrajectoryRateMismatch(
        Real elapsed, const PlanarMaterialP1Coefficients& receiving_velocity) const;

    /// Receiving-facet segments in their source charts and shared departure knots
    /// on poorly resolved owner overlaps, in a stream concatenable across ranks.
    [[nodiscard]] std::vector<std::uint64_t> trajectoryCorrectionKnots(
        Real elapsed, Real velocity_tolerance, const PlanarMaterialP1Coefficients& receiving_velocity) const;

    /// Exact wet intervals along Triangle3 edge facet -> (facet+1)%3.
    /// Set reversed to express both incident cells in a common edge orientation.
    [[nodiscard]] std::vector<PlanarMaterialFacetInterval>
    negativeFacetIntervals(MeshIndex parent, LocalIndex facet, bool reversed) const;

    /// Wet regions whose closure contains each exact parent P1 vertex. Regions
    /// touching only at the vertex retain separate identities.
    [[nodiscard]] std::array<std::vector<std::uint64_t>, 3> negativeCornerRegions(MeshIndex parent) const;

    /// Trace from the retained cut, with its common physical vertices and exact face incidences.
    [[nodiscard]] std::vector<PlanarMaterialTriangle> mapVertices(const assembly::IMeshAccess& mesh,
                                                                  const PlanarMaterialPositionMap& map) const;

    /// Apply the region's affine displacement on its exact accepted chart.
    /// Interior quadrature subdivisions do not enter the new material partition.
    [[nodiscard]] std::vector<PlanarMaterialTriangle>
    mapP1Displacement(const assembly::IMeshAccess& mesh,
                      const PlanarMaterialP1Displacement& displacement) const;

    /// Continue the same vertex trajectories from this operator stage
    /// to the endpoint. Returned sources belong to the stage's connected FE
    /// regions, so endpoint coefficients can be transferred from the solved layout.
    /// Each continued map must keep its orientation over its own interval, by the
    /// exact test the cut applies to an incoming map; otherwise std::invalid_argument.
    [[nodiscard]] std::vector<PlanarMaterialTriangle> continueTrajectory(
        const assembly::IMeshAccess& mesh, Real stage_elapsed, Real endpoint_elapsed) const;
    /// Original IDs identify the pre-stage donor simplex of each emitted chart.
    /// With folded_sources, a continued map that folds is reported instead: nothing
    /// is returned, and folded_sources lists the donors of the folded maps once each,
    /// in order (empty when every map keeps its orientation).
    [[nodiscard]] std::vector<PlanarMaterialTriangle> continueTrajectory(
        const assembly::IMeshAccess& mesh, Real stage_elapsed, Real endpoint_elapsed,
        std::vector<PlanarMaterialSourceId>* original_sources,
        std::vector<PlanarMaterialSourceId>* folded_sources = nullptr) const;

  private:
    Real measureTrajectoryMismatch(Real elapsed, const PlanarMaterialP1Coefficients& receiving_velocity,
                                   Real velocity_tolerance, std::vector<std::uint64_t>* knots) const;
    struct Storage;
    std::shared_ptr<const Storage> geometry_;
    explicit PlanarMaterialCut(CutInterfaceDomainRequest r) : domain(std::move(r)) {}
    friend struct detail::PlanarMaterialCutBuilder;
};

/// Insert exact departure knots into every incident source triangle and fit
/// marked receiving-facet segments within the source that produced them. Supply
/// all the trajectories of each locally owned source parent and a common
/// knot stream across owners. Children preserve the entire space-time map.
[[nodiscard]] std::vector<PlanarMaterialTriangle> refinePlanarMaterialTrajectories(
    std::span<const PlanarMaterialTriangle> trajectories, std::span<const std::uint64_t> knots);

/// Trace the vertices of each owned, accepted negative region with its own
/// one-sided field. An initial nodal cut seeds identities from its published
/// fragments. For subsequent updates use PlanarMaterialCut::mapVertices.
/// Each returned source simplex has a unique key across owners and contains
/// the physical and parent data needed by a receiving rank.
[[nodiscard]] std::vector<PlanarMaterialTriangle>
mapPlanarMaterialVertices(const LevelSetInterfaceDomain& accepted, const assembly::IMeshAccess& mesh,
                          const PlanarMaterialPositionMap& map);

/// Intersect the images with each locally visible fixed Triangle3 parent,
/// forming both phase regions and the exposed oriented interface. Input
/// trajectories include every source whose image reaches a local parent
/// (including arrivals from other owners). Collectives belong to the caller.
/// Negative regions connect only across a common interval of positive length.
/// Clipping also supports distributed wet parents with only local vertex numbering.
[[nodiscard]] PlanarMaterialCut buildPlanarMaterialCut(CutInterfaceDomainRequest request,
                                                       const assembly::IMeshAccess& mesh,
                                                       std::span<const PlanarMaterialTriangle> trajectories);

} // namespace svmp::FE::interfaces

#endif
