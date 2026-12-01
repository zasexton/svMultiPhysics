/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_INTERFACES_PLANARMATERIALCUT_H
#define SVMP_FE_INTERFACES_PLANARMATERIALCUT_H

#include "Interfaces/LevelSetGeometrySnapshot.h"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace svmp::FE::interfaces
{

using PlanarTriangleCoordinates = std::array<std::array<Real, 3>, 3>;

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

/// Displacements at the three parent P1 nodes for one connected wet region,
/// in the locally visible parent's basis order.
using PlanarMaterialP1Displacement =
    std::function<PlanarTriangleCoordinates(const CutInterfaceVolumeRegion&)>;

/// A positive-length wet interval in an oriented background edge chart.
struct PlanarMaterialFacetInterval {
    std::uint64_t volume_region{0};
    /// Lossless endpoint representation for exchanging incidences between owners.
    std::vector<std::uint64_t> endpoint_words;
    bool operator==(const PlanarMaterialFacetInterval&) const = default;
    /// Compare intervals expressed in the same orientation of the same mesh edge.
    [[nodiscard]] bool sharesPositiveLength(const PlanarMaterialFacetInterval& other) const;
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

    /// Exact wet intervals along Triangle3 edge facet -> (facet+1)%3.
    /// Set reversed to express both incident cells in a common edge orientation.
    [[nodiscard]] std::vector<PlanarMaterialFacetInterval>
    negativeFacetIntervals(MeshIndex parent, LocalIndex facet, bool reversed) const;

    /// Trace from the retained cut, with its common physical vertices and exact face incidences.
    [[nodiscard]] std::vector<PlanarMaterialTriangle> mapVertices(const assembly::IMeshAccess& mesh,
                                                                  const PlanarMaterialPositionMap& map) const;

    /// Apply the region's affine displacement on its exact accepted chart.
    /// Interior quadrature subdivisions do not enter the new material partition.
    [[nodiscard]] std::vector<PlanarMaterialTriangle>
    mapP1Displacement(const assembly::IMeshAccess& mesh,
                      const PlanarMaterialP1Displacement& displacement) const;

  private:
    struct Storage;
    std::shared_ptr<const Storage> geometry_;
    explicit PlanarMaterialCut(CutInterfaceDomainRequest r) : domain(std::move(r)) {}
    friend PlanarMaterialCut buildPlanarMaterialCut(CutInterfaceDomainRequest, const assembly::IMeshAccess&,
                                                    std::span<const PlanarMaterialTriangle>);
};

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
[[nodiscard]] PlanarMaterialCut buildPlanarMaterialCut(CutInterfaceDomainRequest request,
                                                       const assembly::IMeshAccess& mesh,
                                                       std::span<const PlanarMaterialTriangle> trajectories);

} // namespace svmp::FE::interfaces

#endif
