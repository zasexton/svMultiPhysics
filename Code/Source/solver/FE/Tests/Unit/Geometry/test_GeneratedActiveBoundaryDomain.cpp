#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Assembly/CutDomainAssembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/StandardAssembler.h"
#include "Basis/NodeOrderingConventions.h"
#include "Dofs/DofMap.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Interfaces/PlanarMaterialCut.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"
#endif
#include "LevelSet/LevelSetImplicitCutQuadratureBackend.h"
#include "Quadrature/QuadratureFactory.h"
#include "Spaces/H1Space.h"
#include "Systems/SystemCollectives.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace interfaces = svmp::FE::interfaces;
using namespace FE::testing::quad_cut;

/// The physical measure of the snapshot's retained, rank-owned rules of
/// @p role (on one physical boundary when @p boundary_marker is set): the
/// geometry the declared measures integrate (D49 E4 retired the pointwise
/// functional evaluators that summed it).

struct ShapeWeights {
    FE::geometry::CutIntegrationSide active_side{FE::geometry::CutIntegrationSide::Negative};
    FE::Real interface_weight{0};
    std::vector<std::pair<int, FE::Real>> boundary_angles;
    FE::Real volume_weight{0};
};

struct ShapeBoundaryValue {
    int boundary_marker{-1};
    std::optional<FE::Real> angle{};
    FE::Real active_boundary_measure{0};
    FE::Real contact_measure{0};
    FE::Real weighted_boundary_measure{0};
};

struct ShapeMeasures {
    std::uint64_t snapshot_revision_key{};
    FE::geometry::CutIntegrationSide active_side{};
    FE::Real interface_weight{};
    FE::Real volume_weight{};
    std::vector<ShapeBoundaryValue> walls;
    FE::Real active_volume{};
    FE::Real interface_measure{};
    FE::Real active_boundary_measure{};
    FE::Real contact_measure{};
    FE::Real weighted_interface_measure{};
    FE::Real weighted_boundary_measure{};
    FE::Real weighted_volume{};
    FE::Real weighted_sum{};
};

ShapeMeasures shapeLayout(const interfaces::LevelSetGeometrySnapshot& snapshot,
                          const ShapeWeights& weights)
{
    ShapeMeasures result{snapshot.revision().snapshot_revision_key, weights.active_side,
                         weights.interface_weight, weights.volume_weight};
    std::map<int, std::optional<FE::Real>> angles;
    for (const auto& [marker, angle] : weights.boundary_angles) {
        angles.emplace(marker, angle);
    }
    for (const auto& contact : snapshot.contactDomains()) {
        angles.try_emplace(contact.boundaryMarker());
    }
    for (const auto& part : snapshot.activeBoundaryDomains()) {
        angles.try_emplace(part.request().boundary_marker);
    }
    for (const auto& [marker, angle] : angles) {
        result.walls.push_back({marker, angle});
    }
    return result;
}

// Test references of the capillary functional and of the interface part of
// its first variation on the snapshot's retained, rank-owned rules: the
// pointwise sums and the surface-divergence identity that D49 E4 retired
// from production (the records evaluate the declared measured 0-forms, which
// state the same integrals, on the same rules).  They are the
// finite-difference reference of the frozen WP-4 and WP-8 first-variation
// evidence, with the arithmetic of the retired evaluators, the wetted-wall
// part included (the outward wetted-footprint flux on the contact rules,
// which the formulation now declares as its wall functionals).
ShapeMeasures referenceDiscreteFunctional(
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    const ShapeWeights& parameters)
{
    auto state = shapeLayout(snapshot, parameters);
    const auto volume_role =
        parameters.active_side == FE::geometry::CutIntegrationSide::Negative
            ? interfaces::LevelSetGeometryRuleRole::NegativeVolume
            : interfaces::LevelSetGeometryRuleRole::PositiveVolume;
    const auto wall_role =
        parameters.active_side == FE::geometry::CutIntegrationSide::Negative
            ? interfaces::LevelSetGeometryRuleRole::NegativeExteriorBoundary
            : interfaces::LevelSetGeometryRuleRole::PositiveExteriorBoundary;
    const auto wall_of = [&state](int boundary_marker) -> ShapeBoundaryValue& {
        for (auto& wall : state.walls) {
            if (wall.boundary_marker == boundary_marker) {
                return wall;
            }
        }
        throw std::logic_error("reference functional: wall outside the layout");
    };
    for (const auto& record : snapshot.rules()) {
        if (!record.locally_owned ||
            record.retention != interfaces::LevelSetGeometryRetention::Retained) {
            continue;
        }
        const FE::Real measure = record.physical_rule.physical_measure;
        if (record.role == volume_role) {
            state.active_volume += measure;
        } else if (record.role == interfaces::LevelSetGeometryRuleRole::Interface) {
            state.interface_measure += measure;
        } else if (record.role == wall_role) {
            state.active_boundary_measure += measure;
            wall_of(record.physical_boundary_marker).active_boundary_measure += measure;
        } else if (record.role == interfaces::LevelSetGeometryRuleRole::Contact) {
            state.contact_measure += measure;
            wall_of(record.physical_boundary_marker).contact_measure += measure;
        }
    }
    state.weighted_interface_measure = parameters.interface_weight * state.interface_measure;
    for (auto& wall : state.walls) {
        if (wall.angle.has_value()) {
            wall.weighted_boundary_measure = -parameters.interface_weight *
                                     std::cos(*wall.angle) *
                                     wall.active_boundary_measure;
            state.weighted_boundary_measure += wall.weighted_boundary_measure;
        }
    }
    state.weighted_volume = parameters.volume_weight * state.active_volume;
    state.weighted_sum =
        state.weighted_interface_measure + state.weighted_boundary_measure + state.weighted_volume;
    return state;
}

ShapeMeasures referenceWallAreaVariation(
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    const ShapeWeights& parameters,
    const interfaces::SnapshotVectorEvaluator& deformation)
{
    auto state = shapeLayout(snapshot, parameters);
    const auto dot = [](const std::array<FE::Real, 3>& a, const std::array<FE::Real, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    const auto unit_direction = [&dot](std::array<FE::Real, 3> direction) {
        const FE::Real magnitude = std::sqrt(dot(direction, direction));
        if (!std::isfinite(magnitude) || !(magnitude > FE::Real{0.0})) {
            throw std::invalid_argument("reference wall variation: degenerate direction");
        }
        for (auto& component : direction) {
            component /= magnitude;
        }
        return direction;
    };
    const auto wall_of = [&state](int boundary_marker)
        -> ShapeBoundaryValue& {
        for (auto& wall : state.walls) {
            if (wall.boundary_marker == boundary_marker) {
                return wall;
            }
        }
        throw std::logic_error("reference wall variation: wall outside the layout");
    };
    const bool positive_liquid = parameters.active_side == FE::geometry::CutIntegrationSide::Positive;
    for (const auto& record : snapshot.rules()) {
        if (!record.locally_owned ||
            record.retention != interfaces::LevelSetGeometryRetention::Retained ||
            record.role != interfaces::LevelSetGeometryRuleRole::Contact) {
            continue;
        }
        const int ambient_dimension = record.physical_rule.geometric_dimension + 2;
        auto& wall = wall_of(record.physical_boundary_marker);
        for (std::size_t point_index = 0; point_index < record.physical_rule.points.size(); ++point_index) {
            const auto& physical = record.physical_rule.points[point_index];
            const auto& reference = record.reference_rule.points[point_index];
            const auto value = deformation.value(record.reference_rule.provenance.parent_entity,
                                                 reference.parent_coordinate,
                                                 record.reference_rule.provenance);
            auto liquid_normal = unit_direction(physical.normal);
            if (positive_liquid) {
                for (auto& component : liquid_normal) {
                    component = -component;
                }
            }
            const auto wall_normal = unit_direction(physical.boundary_normal);
            const FE::Real normal_dot = dot(liquid_normal, wall_normal);
            std::array<FE::Real, 3> footprint_direction{};
            for (int component = 0; component < ambient_dimension; ++component) {
                const auto index = static_cast<std::size_t>(component);
                footprint_direction[index] = liquid_normal[index] - normal_dot * wall_normal[index];
            }
            footprint_direction = unit_direction(footprint_direction);
            const FE::Real wall_area_variation = dot(value, footprint_direction) * physical.physical_weight;
            state.active_boundary_measure += wall_area_variation;
            wall.active_boundary_measure += wall_area_variation;
        }
    }
    for (auto& wall : state.walls) {
        if (!wall.angle.has_value()) {
            continue;
        }
        wall.weighted_boundary_measure = -parameters.interface_weight *
                                           std::cos(*wall.angle) *
                                           wall.active_boundary_measure;
        state.weighted_boundary_measure += wall.weighted_boundary_measure;
    }
    return state;
}

ShapeMeasures referenceFirstVariation(
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    const ShapeWeights& parameters,
    const interfaces::SnapshotVectorEvaluator& deformation)
{
    auto state = referenceWallAreaVariation(snapshot, parameters, deformation);
    const bool positive_liquid = parameters.active_side == FE::geometry::CutIntegrationSide::Positive;
    for (const auto& record : snapshot.rules()) {
        if (!record.locally_owned ||
            record.retention != interfaces::LevelSetGeometryRetention::Retained ||
            record.role != interfaces::LevelSetGeometryRuleRole::Interface) {
            continue;
        }
        const int ambient_dimension = record.physical_rule.geometric_dimension + 1;
        for (std::size_t point_index = 0; point_index < record.physical_rule.points.size(); ++point_index) {
            const auto& physical = record.physical_rule.points[point_index];
            const auto& reference = record.reference_rule.points[point_index];
            const FE::Real weight = physical.physical_weight;
            const auto value = deformation.value(record.reference_rule.provenance.parent_entity,
                                                 reference.parent_coordinate,
                                                 record.reference_rule.provenance);
            auto liquid_normal = physical.normal;
            const FE::Real magnitude =
                std::sqrt(liquid_normal[0] * liquid_normal[0] + liquid_normal[1] * liquid_normal[1] +
                          liquid_normal[2] * liquid_normal[2]);
            for (auto& component : liquid_normal) {
                component /= magnitude;
                if (positive_liquid) {
                    component = -component;
                }
            }
            const auto gradient = deformation.physical_gradient(record.reference_rule.provenance.parent_entity,
                                                                reference.parent_coordinate,
                                                                record.reference_rule.provenance);
            FE::Real surface_divergence{0.0};
            for (int i = 0; i < ambient_dimension; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                surface_divergence += gradient[ui][ui];
                for (int j = 0; j < ambient_dimension; ++j) {
                    const auto uj = static_cast<std::size_t>(j);
                    surface_divergence -= liquid_normal[ui] * gradient[ui][uj] * liquid_normal[uj];
                }
            }
            state.interface_measure += surface_divergence * weight;
            state.active_volume +=
                (value[0] * liquid_normal[0] + value[1] * liquid_normal[1] + value[2] * liquid_normal[2]) * weight;
        }
    }
    state.weighted_interface_measure = parameters.interface_weight * state.interface_measure;
    state.weighted_volume = parameters.volume_weight * state.active_volume;
    state.weighted_sum = state.weighted_interface_measure +
                                      state.weighted_boundary_measure +
                                      state.weighted_volume;
    return state;
}

void record_real(std::ostream& output, FE::Real value)
{
    output << std::bit_cast<std::uint64_t>(value) << '\n';
}

void record_point(std::ostream& output,
                  const std::array<FE::Real, 3>& point)
{
    for (const FE::Real value : point) {
        record_real(output, value);
    }
}

void record_boundary_domain(
    const std::string& name,
    const interfaces::GeneratedActiveBoundaryDomain& domain)
{
    const char* directory = std::getenv("SVMP_PRODUCER_RECORD_DIR");
    if (directory == nullptr) {
        return;
    }
    std::ofstream output(std::string(directory) + "/" + name + ".txt",
                         std::ios::binary);
    ASSERT_TRUE(output.is_open());
    const auto summary = domain.summary();
    output << domain.marker() << '\n'
           << summary.fragment_count << '\n'
           << summary.quadrature_point_count << '\n'
           << summary.full_face_count << '\n'
           << summary.cut_face_count << '\n';
    record_real(output, summary.measure);
    record_real(output, summary.parent_measure);
    output << domain.fragments().size() << '\n';
    for (const auto& fragment : domain.fragments()) {
        output << fragment.interface_marker << '\n'
               << fragment.boundary_marker << '\n'
               << fragment.active_boundary_marker << '\n'
               << fragment.parent_cell << '\n'
               << fragment.parent_face << '\n'
               << fragment.parent_cell_global_id << '\n'
               << fragment.parent_face_global_id << '\n'
               << fragment.owner_rank << '\n'
               << fragment.local_fragment_index << '\n'
               << fragment.stable_id << '\n'
               << static_cast<unsigned>(fragment.side) << '\n';
        record_point(output, fragment.boundary_normal);
        record_real(output, fragment.measure);
        record_real(output, fragment.parent_measure);
        output << fragment.full_face_equivalent << '\n'
               << fragment.achieved_quadrature_order << '\n'
               << fragment.vertices.size() << '\n';
        for (const auto& vertex : fragment.vertices) {
            record_point(output, vertex);
        }
        output << fragment.quadrature_points.size() << '\n';
        for (const auto& point : fragment.quadrature_points) {
            record_point(output, point.point);
            record_point(output, point.normal);
            record_point(output, point.boundary_normal);
            record_point(output, point.tangent);
            record_real(output, point.weight);
            record_point(output, point.parent_coordinate);
            record_real(output, point.reference_measure_factor);
            record_real(output, point.level_set_residual);
            record_real(output, point.gradient_norm);
        }
    }
    ASSERT_TRUE(output.good());
}


class SingleHexBoundaryMesh final : public FE::assembly::IMeshAccess {
public:
    explicit SingleHexBoundaryMesh(int marker = 17)
        : marker_(marker)
    {
        coordinates_.reserve(8u);
        for (std::size_t node = 0u; node < 8u; ++node) {
            const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
                FE::ElementType::Hex8, node);
            coordinates_.push_back({{xi[0], xi[1], xi[2]}});
        }
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex cell) const override {
        return cell == 0;
    }
    [[nodiscard]] FE::ElementType getCellType(
        FE::GlobalIndex) const override {
        return FE::ElementType::Hex8;
    }
    void getCellNodes(FE::GlobalIndex,
                      std::vector<FE::GlobalIndex>& nodes) const override {
        nodes.resize(coordinates_.size());
        std::iota(nodes.begin(), nodes.end(), FE::GlobalIndex{0});
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node) const override {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        FE::GlobalIndex,
        std::vector<std::array<FE::Real, 3>>& coordinates) const override {
        coordinates = coordinates_;
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex face,
        FE::GlobalIndex cell) const override {
        return face == 0 && cell == 0 ? FE::LocalIndex{0}
                                     : FE::INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(
        FE::GlobalIndex face) const override {
        return face == 0 ? marker_ : -1;
    }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex) const override {
        return {-1, -1};
    }
    void forEachCell(
        std::function<void(FE::GlobalIndex)> callback) const override {
        callback(0);
    }
    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override {
        callback(0);
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback)
        const override {
        if (marker < 0 || marker == marker_) {
            callback(0, 0);
        }
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex,
                           FE::GlobalIndex,
                           FE::GlobalIndex)>) const override {
    }

private:
    int marker_{17};
    std::vector<std::array<FE::Real, 3>> coordinates_{};
};

class SingleTetraBoundaryMesh final : public FE::assembly::IMeshAccess {
public:
    explicit SingleTetraBoundaryMesh(
        int marker = 17,
        std::vector<std::array<FE::Real, 3>> coordinates = {})
        : marker_(marker)
        , coordinates_(std::move(coordinates))
    {
        if (coordinates_.empty()) {
            coordinates_.resize(4u);
            for (std::size_t node = 0u; node < coordinates_.size(); ++node) {
                const auto xi =
                    FE::basis::ReferenceNodeLayout::get_node_coords(
                        FE::ElementType::Tetra4, node);
                coordinates_[node] = {{xi[0], xi[1], xi[2]}};
            }
        }
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex cell) const override {
        return cell == 0;
    }
    [[nodiscard]] FE::ElementType getCellType(
        FE::GlobalIndex) const override {
        return FE::ElementType::Tetra4;
    }
    void getCellNodes(FE::GlobalIndex,
                      std::vector<FE::GlobalIndex>& nodes) const override {
        nodes = {0, 1, 2, 3};
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node) const override {
        return coordinates_.at(static_cast<std::size_t>(node));
    }
    void getCellCoordinates(
        FE::GlobalIndex,
        std::vector<std::array<FE::Real, 3>>& coordinates) const override {
        coordinates = coordinates_;
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex face,
        FE::GlobalIndex cell) const override {
        return face == 0 && cell == 0 ? FE::LocalIndex{0}
                                     : FE::INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(
        FE::GlobalIndex face) const override {
        return face == 0 ? marker_ : -1;
    }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex) const override {
        return {-1, -1};
    }
    void forEachCell(
        std::function<void(FE::GlobalIndex)> callback) const override {
        callback(0);
    }
    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override {
        callback(0);
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback)
        const override {
        if (marker < 0 || marker == marker_) {
            callback(0, 0);
        }
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex,
                           FE::GlobalIndex,
                           FE::GlobalIndex)>) const override {
    }

private:
    int marker_{17};
    std::vector<std::array<FE::Real, 3>> coordinates_{};
};



interfaces::LevelSetInterfaceDomain verticalInterfaceAtX(
    int marker,
    FE::Real root)
{
    auto domain = interfaces::LevelSetInterfaceDomain(interfaceRequest(marker));
    interfaces::CutInterfaceFragment fragment;
    fragment.parent_cell = 0;
    fragment.kind = interfaces::CutInterfaceFragmentKind::Segment;
    fragment.measure = 2.0;
    fragment.normal = {{1.0, 0.0, 0.0}};
    fragment.min_gradient_norm = 1.0;
    fragment.vertices = {
        interfaces::CutInterfaceVertex{
            .point = {{root, -1.0, 0.0}},
            .parent_coordinate = {{root, -1.0, 0.0}}},
        interfaces::CutInterfaceVertex{
            .point = {{root, 1.0, 0.0}},
            .parent_coordinate = {{root, 1.0, 0.0}}},
    };
    fragment.quadrature_points = {
        interfaces::CutInterfaceQuadraturePoint{
            .point = {{root, 0.0, 0.0}},
            .parent_coordinate = {{root, 0.0, 0.0}},
            .normal = fragment.normal,
            .weight = 2.0,
            .reference_measure_factor = 2.0,
            .gradient_norm = 1.0},
    };
    domain.addFragment(std::move(fragment));
    return domain;
}

interfaces::LevelSetInterfaceDomain diagonalHexInterface(int marker)
{
    auto domain = interfaces::LevelSetInterfaceDomain(interfaceRequest(marker));
    interfaces::CutInterfaceFragment fragment;
    fragment.parent_cell = 0;
    fragment.kind = interfaces::CutInterfaceFragmentKind::Polygon;
    fragment.measure = FE::Real{4.0} * std::sqrt(FE::Real{2.0});
    const FE::Real inverse_sqrt_two =
        FE::Real{1.0} / std::sqrt(FE::Real{2.0});
    fragment.normal = {{inverse_sqrt_two, inverse_sqrt_two, 0.0}};
    fragment.min_gradient_norm = std::sqrt(FE::Real{2.0});
    fragment.negative_volume_fraction = 0.5;
    fragment.positive_volume_fraction = 0.5;
    fragment.min_level_set_value = -2.0;
    fragment.max_level_set_value = 2.0;
    fragment.vertices = {
        interfaces::CutInterfaceVertex{
            .point = {{-1.0, 1.0, -1.0}},
            .parent_coordinate = {{-1.0, 1.0, -1.0}}},
        interfaces::CutInterfaceVertex{
            .point = {{1.0, -1.0, -1.0}},
            .parent_coordinate = {{1.0, -1.0, -1.0}}},
        interfaces::CutInterfaceVertex{
            .point = {{1.0, -1.0, 1.0}},
            .parent_coordinate = {{1.0, -1.0, 1.0}}},
        interfaces::CutInterfaceVertex{
            .point = {{-1.0, 1.0, 1.0}},
            .parent_coordinate = {{-1.0, 1.0, 1.0}}},
    };
    fragment.quadrature_points = {
        interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.0, 0.0, 0.0}},
            .parent_coordinate = {{0.0, 0.0, 0.0}},
            .normal = fragment.normal,
            .weight = fragment.measure,
            .reference_measure_factor = fragment.measure,
            .gradient_norm = fragment.min_gradient_norm},
    };
    domain.addFragment(std::move(fragment));
    return domain;
}


interfaces::LevelSetInterfaceDomain verticalInterfaceSegment(
    int marker,
    FE::Real lower,
    FE::Real upper)
{
    auto domain = interfaces::LevelSetInterfaceDomain(interfaceRequest(marker));
    interfaces::CutInterfaceFragment fragment;
    fragment.parent_cell = 0;
    fragment.kind = interfaces::CutInterfaceFragmentKind::Segment;
    fragment.measure = upper - lower;
    fragment.normal = {{1.0, 0.0, 0.0}};
    fragment.min_gradient_norm = 1.0;
    fragment.vertices = {
        interfaces::CutInterfaceVertex{
            .point = {{0.0, lower, 0.0}},
            .parent_coordinate = {{0.0, lower, 0.0}}},
        interfaces::CutInterfaceVertex{
            .point = {{0.0, upper, 0.0}},
            .parent_coordinate = {{0.0, upper, 0.0}}},
    };
    constexpr FE::Real gauss_offset =
        FE::Real{0.57735026918962576451};
    const FE::Real midpoint = FE::Real{0.5} * (lower + upper);
    const FE::Real half_length = FE::Real{0.5} * (upper - lower);
    fragment.quadrature_points = {
        interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.0,
                       midpoint - half_length * gauss_offset,
                       0.0}},
            .parent_coordinate = {{0.0,
                                   midpoint - half_length * gauss_offset,
                                   0.0}},
            .normal = fragment.normal,
            .weight = half_length,
            .reference_measure_factor = fragment.measure,
            .gradient_norm = 1.0},
        interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.0,
                       midpoint + half_length * gauss_offset,
                       0.0}},
            .parent_coordinate = {{0.0,
                                   midpoint + half_length * gauss_offset,
                                   0.0}},
            .normal = fragment.normal,
            .weight = half_length,
            .reference_measure_factor = fragment.measure,
            .gradient_norm = 1.0},
    };
    domain.addFragment(std::move(fragment));
    addVerticalHalfVolumes(domain);
    return domain;
}


interfaces::LevelSetInterfaceDomain distributedVerticalInterfaceWithVolumes(
    int marker,
    int owner_rank = 0)
{
    const auto source = verticalInterfaceWithVolumes(marker);
    interfaces::LevelSetInterfaceDomain distributed(source.request());
    for (auto fragment : source.fragments()) {
        fragment.parent_cell_global_id = 7001;
        fragment.owner_rank = owner_rank;
        fragment.stable_id = 0u;
        distributed.addFragment(std::move(fragment));
    }
    for (auto region : source.volumeRegions()) {
        region.parent_cell_global_id = 7001;
        region.owner_rank = owner_rank;
        region.stable_id = 0u;
        distributed.addVolumeRegion(std::move(region));
    }
    return distributed;
}

interfaces::LevelSetInterfaceDomain verticalInterfaceWithTinyNegativeVolume(
    int marker,
    FE::Real negative_fraction)
{
    auto domain = verticalInterface(marker);
    const auto add_volume = [&](FE::geometry::CutIntegrationSide side,
                                FE::Real fraction,
                                FE::Real x,
                                FE::LocalIndex local_index) {
        interfaces::CutInterfaceVolumeRegion region;
        region.parent_cell = 0;
        region.local_region_index = local_index;
        region.side = side;
        region.centroid = {{x, 0.0, 0.0}};
        region.normal = side == FE::geometry::CutIntegrationSide::Negative
                            ? std::array<FE::Real, 3>{{1.0, 0.0, 0.0}}
                            : std::array<FE::Real, 3>{{-1.0, 0.0, 0.0}};
        region.parent_measure = 4.0;
        region.measure = 4.0 * fraction;
        region.volume_fraction = fraction;
        region.min_level_set_value =
            side == FE::geometry::CutIntegrationSide::Negative ? -1.0 : 0.0;
        region.max_level_set_value =
            side == FE::geometry::CutIntegrationSide::Negative ? 0.0 : 1.0;
        region.topology_id =
            side == FE::geometry::CutIntegrationSide::Negative
                ? "tiny-negative"
                : "positive-complement";
        region.achieved_quadrature_order = 0;
        region.quadrature_points = {
            FE::geometry::CutQuadraturePoint{
                .point = {{x, 0.0, 0.0}},
                .normal = region.normal,
                .weight = region.measure,
                .parent_coordinate = {{x, 0.0, 0.0}},
                .reference_measure_factor = region.measure}};
        domain.addVolumeRegion(std::move(region));
    };
    add_volume(FE::geometry::CutIntegrationSide::Negative,
               negative_fraction,
               -0.999,
               0u);
    add_volume(FE::geometry::CutIntegrationSide::Positive,
               1.0 - negative_fraction,
               0.0,
               1u);
    return domain;
}

interfaces::LevelSetInterfaceDomain fullNegativeCell(int marker)
{
    interfaces::LevelSetInterfaceDomain domain(interfaceRequest(marker));
    interfaces::CutInterfaceVolumeRegion region;
    region.parent_cell = 0;
    region.local_region_index = 0u;
    region.side = FE::geometry::CutIntegrationSide::Negative;
    region.centroid = {{0.0, 0.0, 0.0}};
    region.normal = {{1.0, 0.0, 0.0}};
    region.parent_measure = 4.0;
    region.measure = 4.0;
    region.volume_fraction = 1.0;
    region.min_level_set_value = -1.0;
    region.max_level_set_value = -1.0;
    region.topology_id = "full-negative-cell";
    region.full_cell_equivalent = true;
    region.achieved_quadrature_order = 2;
    domain.addVolumeRegion(std::move(region));
    return domain;
}

interfaces::LevelSetInterfaceDomain linearQuadCutDomain(
    int marker,
    const std::array<FE::Real, 4>& level_set_values,
    FE::Real tolerance = 1.0e-12,
    FE::geometry::CutIntegrationSide aligned_parent_side =
        FE::geometry::CutIntegrationSide::Interface)
{
    auto request = interfaceRequest(marker);
    request.tolerance = tolerance;
    request.aligned_zero_interface_parent_side = aligned_parent_side;
    interfaces::LevelSetCellCutInput input;
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Quad4;
    input.node_coordinates = {
        {{-1.0, -1.0, 0.0}},
        {{1.0, -1.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{-1.0, 1.0, 0.0}},
    };
    input.level_set_values.assign(level_set_values.begin(),
                                  level_set_values.end());
    auto cut = interfaces::cutLinearLevelSetCell2D(request, input);
    interfaces::LevelSetInterfaceDomain domain(request);
    for (auto& fragment : cut.fragments) {
        domain.addFragment(std::move(fragment));
    }
    for (auto& region : cut.volume_regions) {
        domain.addVolumeRegion(std::move(region));
    }
    return domain;
}

interfaces::LevelSetInterfaceDomain linearTetraCutDomain(
    int marker,
    const std::array<FE::Real, 4>& level_set_values,
    FE::Real tolerance = 1.0e-12)
{
    auto request = interfaceRequest(marker);
    request.tolerance = tolerance;
    request.interface_quadrature_order = 1;
    interfaces::LevelSetCellCutInput input;
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Tetra4;
    input.node_coordinates.reserve(4u);
    for (std::size_t node = 0u; node < 4u; ++node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Tetra4, node);
        input.node_coordinates.push_back({{xi[0], xi[1], xi[2]}});
    }
    input.level_set_values.assign(level_set_values.begin(),
                                  level_set_values.end());
    auto cut = interfaces::cutLinearLevelSetCell3D(request, input);
    interfaces::LevelSetInterfaceDomain domain(request);
    for (auto& fragment : cut.fragments) {
        domain.addFragment(std::move(fragment));
    }
    for (auto& region : cut.volume_regions) {
        domain.addVolumeRegion(std::move(region));
    }
    return domain;
}

interfaces::LevelSetGeometryScalarEvaluator affineTetraScalar(
    std::array<FE::Real, 4> values)
{
    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value =
        [values](FE::GlobalIndex,
                 const std::array<FE::Real, 3>& point,
                 const FE::geometry::CutQuadratureProvenance&) {
            return values[0] *
                       (FE::Real{1.0} - point[0] - point[1] - point[2]) +
                   values[1] * point[0] + values[2] * point[1] +
                   values[3] * point[2];
        };
    scalar.reference_gradient =
        [values](FE::GlobalIndex,
                 const std::array<FE::Real, 3>&,
                 const FE::geometry::CutQuadratureProvenance&) {
            return std::array<FE::Real, 3>{{
                values[1] - values[0],
                values[2] - values[0],
                values[3] - values[0]}};
        };
    return scalar;
}

std::size_t expectCanonicalToleranceBandValues(
    const interfaces::LevelSetInterfaceDomain& domain,
    FE::Real tolerance)
{
    std::size_t tolerance_band_value_count = 0u;
    for (const auto& region : domain.volumeRegions()) {
        for (const auto& subcell : region.reference_subcells) {
            if (!subcell.has_represented_signed_values) {
                continue;
            }
            for (std::size_t vertex = 0u; vertex < subcell.vertex_count;
                 ++vertex) {
                const FE::Real value =
                    subcell.represented_signed_values[vertex];
                if (std::abs(value) <= tolerance) {
                    EXPECT_EQ(value, FE::Real{0.0});
                    ++tolerance_band_value_count;
                }
            }
        }
    }
    return tolerance_band_value_count;
}

interfaces::LevelSetGeometryScalarEvaluator bilinearQuadScalar(
    std::array<FE::Real, 4> values)
{
    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value =
        [values](FE::GlobalIndex,
                 const std::array<FE::Real, 3>& point,
                 const FE::geometry::CutQuadratureProvenance&) {
            const FE::Real x = point[0];
            const FE::Real y = point[1];
            return FE::Real{0.25} *
                   ((FE::Real{1.0} - x) * (FE::Real{1.0} - y) * values[0] +
                    (FE::Real{1.0} + x) * (FE::Real{1.0} - y) * values[1] +
                    (FE::Real{1.0} + x) * (FE::Real{1.0} + y) * values[2] +
                    (FE::Real{1.0} - x) * (FE::Real{1.0} + y) * values[3]);
        };
    scalar.reference_gradient =
        [values](FE::GlobalIndex,
                 const std::array<FE::Real, 3>& point,
                 const FE::geometry::CutQuadratureProvenance&) {
            const FE::Real x = point[0];
            const FE::Real y = point[1];
            return std::array<FE::Real, 3>{{
                FE::Real{0.25} *
                    (-(FE::Real{1.0} - y) * values[0] +
                     (FE::Real{1.0} - y) * values[1] +
                     (FE::Real{1.0} + y) * values[2] -
                     (FE::Real{1.0} + y) * values[3]),
                FE::Real{0.25} *
                    (-(FE::Real{1.0} - x) * values[0] -
                     (FE::Real{1.0} + x) * values[1] +
                     (FE::Real{1.0} + x) * values[2] +
                     (FE::Real{1.0} - x) * values[3]),
                FE::Real{0.0}}};
        };
    return scalar;
}

interfaces::LevelSetInterfaceDomain verticalHalfCutWithQuadrature(
    int marker,
    FE::ElementType element_type,
    int geometry_order)
{
    auto domain = verticalInterface(marker);
    const auto quadrature = FE::quadrature::QuadratureFactory::create(
        element_type, 2 * geometry_order);
    const auto add_region = [&](FE::geometry::CutIntegrationSide side,
                                FE::LocalIndex local_index) {
        const bool negative =
            side == FE::geometry::CutIntegrationSide::Negative;
        const FE::Real lower = negative ? FE::Real{-1.0} : FE::Real{0.0};
        const FE::Real upper = negative ? FE::Real{0.0} : FE::Real{1.0};
        interfaces::CutInterfaceVolumeRegion region;
        region.parent_cell = 0;
        region.local_region_index = local_index;
        region.side = side;
        region.centroid = {{FE::Real{0.5} * (lower + upper), 0.0, 0.0}};
        region.normal = negative
                            ? std::array<FE::Real, 3>{{1.0, 0.0, 0.0}}
                            : std::array<FE::Real, 3>{{-1.0, 0.0, 0.0}};
        region.parent_measure = 4.0;
        region.measure = 2.0;
        region.volume_fraction = 0.5;
        region.min_level_set_value = lower;
        region.max_level_set_value = upper;
        region.topology_id = negative ? "curved-negative-half"
                                      : "curved-positive-half";
        region.achieved_quadrature_order = 2;

        const auto add_triangle = [&](std::array<FE::Real, 3> a,
                                      std::array<FE::Real, 3> b,
                                      std::array<FE::Real, 3> c) {
            interfaces::CutInterfaceReferenceSimplex triangle;
            triangle.vertex_count = 3u;
            triangle.vertices[0] = a;
            triangle.vertices[1] = b;
            triangle.vertices[2] = c;
            triangle.has_represented_signed_values = true;
            triangle.represented_signed_values[0] = a[0];
            triangle.represented_signed_values[1] = b[0];
            triangle.represented_signed_values[2] = c[0];
            region.reference_subcells.push_back(std::move(triangle));
        };
        add_triangle({{lower, -1.0, 0.0}},
                     {{upper, -1.0, 0.0}},
                     {{upper, 1.0, 0.0}});
        add_triangle({{lower, -1.0, 0.0}},
                     {{upper, 1.0, 0.0}},
                     {{lower, 1.0, 0.0}});

        region.quadrature_points.reserve(quadrature->num_points());
        for (std::size_t q = 0u; q < quadrature->num_points(); ++q) {
            const auto point = quadrature->point(q);
            const FE::Real x = FE::Real{0.5} *
                               ((upper - lower) * point[0] + lower + upper);
            const FE::Real weight =
                FE::Real{0.5} * (upper - lower) * quadrature->weight(q);
            region.quadrature_points.push_back(
                FE::geometry::CutQuadraturePoint{
                    .point = {{x, point[1], point[2]}},
                    .normal = region.normal,
                    .weight = weight,
                    .parent_coordinate = {{x, point[1], point[2]}},
                    .reference_measure_factor = weight});
        }
        domain.addVolumeRegion(std::move(region));
    };
    add_region(FE::geometry::CutIntegrationSide::Negative, 0u);
    add_region(FE::geometry::CutIntegrationSide::Positive, 1u);
    return domain;
}

std::vector<std::array<FE::Real, 3>> curvedQuadCoordinates(int order)
{
    const auto reference_nodes =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Quad4, order);
    std::vector<std::array<FE::Real, 3>> coordinates;
    coordinates.reserve(reference_nodes.size());
    for (const auto& xi : reference_nodes) {
        const FE::Real quadratic_scale =
            FE::Real{0.18} * (FE::Real{1.0} - xi[0] * xi[0]);
        const FE::Real cubic_scale =
            order == 3
                ? FE::Real{0.07} * xi[0] *
                      (FE::Real{1.0} - xi[0] * xi[0])
                : FE::Real{0.0};
        coordinates.push_back(
            {{xi[0], xi[1] * (FE::Real{1.0} + quadratic_scale +
                              cubic_scale), 0.0}});
    }
    return coordinates;
}

FE::dofs::DofMap singleCellDofMap(std::size_t dof_count)
{
    const auto local_count = static_cast<FE::LocalIndex>(dof_count);
    const auto global_count = static_cast<FE::GlobalIndex>(dof_count);
    FE::dofs::DofMap dof_map(1, global_count, local_count);
    std::vector<FE::GlobalIndex> cell_dofs(dof_count);
    std::iota(cell_dofs.begin(), cell_dofs.end(), FE::GlobalIndex{0});
    dof_map.setCellDofs(0, cell_dofs);
    dof_map.setNumDofs(global_count);
    dof_map.setNumLocalDofs(global_count);
    dof_map.finalize();
    return dof_map;
}

class ConstantOneCutVolumeKernel final
    : public FE::assembly::AssemblyKernel {
public:
    [[nodiscard]] FE::assembly::RequiredData getRequiredData() const override
    {
        return FE::assembly::RequiredData::BasisValues |
               FE::assembly::RequiredData::IntegrationWeights;
    }

    void computeCell(const FE::assembly::AssemblyContext& context,
                     FE::assembly::KernelOutput& output) override
    {
        const auto test_dof_count = context.numTestDofs();
        output.reserve(test_dof_count,
                       context.numTrialDofs(),
                       /*need_matrix=*/false,
                       /*need_vector=*/true);
        for (FE::LocalIndex q = 0; q < context.numQuadraturePoints(); ++q) {
            const FE::Real weight = context.integrationWeight(q);
            for (FE::LocalIndex i = 0; i < test_dof_count; ++i) {
                output.vectorEntry(i) +=
                    weight * context.basisValue(i, q);
            }
        }
    }
};

interfaces::LevelSetGeometrySnapshotPolicy snapshotPolicyWithoutBoundary()
{
    interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.require_complete_exterior_boundary_partition = false;
    return policy;
}

interfaces::LevelSetGeometryScalarEvaluator verticalScalar(
    FE::Real sign = 1.0,
    std::array<FE::Real, 3> gradient = {{1.0, 0.0, 0.0}})
{
    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [sign](FE::GlobalIndex,
                          const std::array<FE::Real, 3>& xi,
                          const FE::geometry::CutQuadratureProvenance&) {
        return sign * xi[0];
    };
    scalar.reference_gradient =
        [gradient](FE::GlobalIndex,
                   const std::array<FE::Real, 3>&,
                   const FE::geometry::CutQuadratureProvenance&) {
            return gradient;
        };
    return scalar;
}



TEST(GeneratedActiveBoundaryDomain,
     RejectsNonfiniteRequestScalars)
{
    auto nonfinite_isovalue =
        activeRequest(
            101,
            8,
            FE::geometry::CutIntegrationSide::Negative);
    nonfinite_isovalue.isovalue =
        std::numeric_limits<FE::Real>::quiet_NaN();
    EXPECT_THROW(
        interfaces::GeneratedActiveBoundaryDomain(
            std::move(nonfinite_isovalue)),
        std::invalid_argument);

    auto nonfinite_tolerance =
        activeRequest(
            101,
            8,
            FE::geometry::CutIntegrationSide::Negative);
    nonfinite_tolerance.tolerance =
        std::numeric_limits<FE::Real>::infinity();
    EXPECT_THROW(
        interfaces::GeneratedActiveBoundaryDomain(
            std::move(nonfinite_tolerance)),
        std::invalid_argument);
}

struct ActiveBoundaryMoments {
    FE::Real constant{0.0};
    FE::Real x{0.0};
    FE::Real y{0.0};
    FE::Real x_squared{0.0};
    FE::Real x_y{0.0};
    FE::Real y_squared{0.0};
};

ActiveBoundaryMoments activeBoundaryMoments(
    const interfaces::GeneratedActiveBoundaryDomain& domain)
{
    ActiveBoundaryMoments moments;
    for (const auto& rule : domain.boundaryQuadratureRules()) {
        for (const auto& point : rule.points) {
            const FE::Real x = point.parent_coordinate[0];
            const FE::Real y = point.parent_coordinate[1];
            moments.constant += point.weight;
            moments.x += point.weight * x;
            moments.y += point.weight * y;
            moments.x_squared += point.weight * x * x;
            moments.x_y += point.weight * x * y;
            moments.y_squared += point.weight * y * y;
        }
    }
    return moments;
}

FE::Real intervalMonomialMoment(FE::Real lower,
                                FE::Real upper,
                                int degree)
{
    const int exponent = degree + 1;
    return (std::pow(upper, exponent) - std::pow(lower, exponent)) /
           static_cast<FE::Real>(exponent);
}

// A row of unit Quad4 cells [c, c + 1] x [0, 1].  The bottom edge of cell c
// is boundary face c (local face 0) and carries the wall marker.  Boundary
// faces are visited in reverse cell order, so traversal order differs from
// the source order of the interface records.
class QuadStripBoundaryMesh final : public FE::assembly::IMeshAccess {
public:
    QuadStripBoundaryMesh(FE::GlobalIndex cell_count, int marker)
        : cell_count_(cell_count), marker_(marker)
    {
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override {
        return cell_count_;
    }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override {
        return cell_count_;
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override {
        return cell_count_;
    }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override { return false; }
    [[nodiscard]] FE::GlobalIndex getCellGlobalId(
        FE::GlobalIndex cell) const override {
        return cell;
    }
    [[nodiscard]] FE::GlobalIndex getBoundaryFaceGlobalId(
        FE::GlobalIndex face) const override {
        return face;
    }
    [[nodiscard]] int parallelRank() const override { return 0; }
    [[nodiscard]] int parallelSize() const override { return 1; }
    [[nodiscard]] int getCellOwnerRank(FE::GlobalIndex) const override {
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceOwnerRank(
        FE::GlobalIndex, FE::GlobalIndex) const override {
        return 0;
    }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex cell) const override {
        return cell >= 0 && cell < cell_count_;
    }
    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex) const override {
        return FE::ElementType::Quad4;
    }
    [[nodiscard]] int getCellGeometryOrder(FE::GlobalIndex) const override {
        return 1;
    }
    void getCellNodes(FE::GlobalIndex cell,
                      std::vector<FE::GlobalIndex>& nodes) const override {
        const FE::GlobalIndex top = cell_count_ + 1;
        nodes = {cell, cell + 1, top + cell + 1, top + cell};
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node) const override {
        const FE::GlobalIndex top = cell_count_ + 1;
        return node < top
                   ? std::array<FE::Real, 3>{{static_cast<FE::Real>(node), 0.0, 0.0}}
                   : std::array<FE::Real, 3>{
                         {static_cast<FE::Real>(node - top), 1.0, 0.0}};
    }
    void getCellCoordinates(
        FE::GlobalIndex cell,
        std::vector<std::array<FE::Real, 3>>& coordinates) const override {
        std::vector<FE::GlobalIndex> nodes;
        getCellNodes(cell, nodes);
        coordinates.clear();
        for (const auto node : nodes) {
            coordinates.push_back(getNodeCoordinates(node));
        }
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex face,
        FE::GlobalIndex cell) const override {
        return face == cell ? FE::LocalIndex{0} : FE::INVALID_LOCAL_INDEX;
    }
    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex face) const override {
        return face >= 0 && face < cell_count_ ? marker_ : -1;
    }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex) const override {
        return {-1, -1};
    }
    void forEachCell(
        std::function<void(FE::GlobalIndex)> callback) const override {
        for (FE::GlobalIndex cell = 0; cell < cell_count_; ++cell) {
            callback(cell);
        }
    }
    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override {
        forEachCell(std::move(callback));
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback)
        const override {
        if (marker >= 0 && marker != marker_) {
            return;
        }
        for (FE::GlobalIndex cell = cell_count_ - 1; cell >= 0; --cell) {
            callback(cell, cell);
        }
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex,
                           FE::GlobalIndex,
                           FE::GlobalIndex)>) const override {
    }

private:
    FE::GlobalIndex cell_count_{0};
    int marker_{-1};
};

interfaces::CutInterfaceVolumeRegion stripFullCellRegion(
    FE::MeshIndex cell,
    FE::geometry::CutIntegrationSide side,
    std::string fallback_status)
{
    const FE::Real value =
        side == FE::geometry::CutIntegrationSide::Negative ? -1.0 : 1.0;
    interfaces::CutInterfaceVolumeRegion region;
    region.parent_cell = cell;
    region.side = side;
    region.centroid = {{0.0, 0.0, 0.0}};
    region.normal = {{1.0, 0.0, 0.0}};
    region.parent_measure = 4.0;
    region.measure = 4.0;
    region.volume_fraction = 1.0;
    region.min_level_set_value = value;
    region.max_level_set_value = value;
    region.topology_id = "strip-full-cell";
    region.implicit_quadrature_backend = "LinearCorner";
    region.implicit_fallback_status = std::move(fallback_status);
    region.full_cell_equivalent = true;
    region.achieved_quadrature_order = 2;
    return region;
}

// The vertical segment x = 0 of the reference square, in the given cell.
interfaces::CutInterfaceFragment stripVerticalFragment(FE::MeshIndex cell)
{
    interfaces::CutInterfaceFragment fragment;
    fragment.parent_cell = cell;
    fragment.kind = interfaces::CutInterfaceFragmentKind::Segment;
    fragment.measure = 2.0;
    fragment.normal = {{1.0, 0.0, 0.0}};
    fragment.min_gradient_norm = 1.0;
    fragment.vertices = {
        interfaces::CutInterfaceVertex{
            .point = {{0.0, -1.0, 0.0}},
            .parent_coordinate = {{0.0, -1.0, 0.0}}},
        interfaces::CutInterfaceVertex{
            .point = {{0.0, 1.0, 0.0}},
            .parent_coordinate = {{0.0, 1.0, 0.0}}},
    };
    constexpr FE::Real gauss_offset =
        FE::Real{0.57735026918962576451};
    for (const FE::Real y : {-gauss_offset, gauss_offset}) {
        fragment.quadrature_points.push_back(
            interfaces::CutInterfaceQuadraturePoint{
                .point = {{0.0, y, 0.0}},
                .parent_coordinate = {{0.0, y, 0.0}},
                .normal = fragment.normal,
                .weight = 1.0,
                .reference_measure_factor = 2.0,
                .gradient_norm = 1.0});
    }
    return fragment;
}

std::map<FE::MeshIndex, const interfaces::GeneratedActiveBoundaryFragment*>
activeFragmentsByCell(const interfaces::GeneratedActiveBoundaryDomain& domain)
{
    std::map<FE::MeshIndex, const interfaces::GeneratedActiveBoundaryFragment*>
        by_cell;
    for (const auto& fragment : domain.fragments()) {
        EXPECT_TRUE(by_cell.emplace(fragment.parent_cell, &fragment).second);
    }
    return by_cell;
}

} // namespace

TEST(GeneratedActiveBoundaryDomain,
     HalfWetEdgeUsesAuthoritativeContactAndPartitionsExactly)
{
    constexpr int interface_marker = 101;
    constexpr int wall_marker = 7;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    const auto interface_domain = verticalInterface(interface_marker);
    const auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    ASSERT_EQ(contact_domain.summary().active_fragment_count, 1u);

    const std::array<FE::Real, 4> values{{-1.0, 1.0, 1.0, -1.0}};
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [&values](FE::GlobalIndex node) {
        return values.at(static_cast<std::size_t>(node));
    };
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Negative),
        interface_domain,
        contact_domain,
        mesh,
        field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Positive),
        interface_domain,
        contact_domain,
        mesh,
        field);

    ASSERT_EQ(negative.fragments().size(), 1u);
    ASSERT_EQ(positive.fragments().size(), 1u);
    EXPECT_NEAR(negative.summary().measure, 1.0, 1.0e-14);
    EXPECT_NEAR(positive.summary().measure, 1.0, 1.0e-14);
    EXPECT_EQ(negative.fragments().front().source_contact_stable_ids.size(), 1u);
    EXPECT_EQ(negative.fragments().front().source_interface_stable_ids.size(), 1u);
    const auto negative_rules = negative.boundaryQuadratureRules();
    ASSERT_EQ(negative_rules.size(), 1u);
    EXPECT_EQ(negative_rules.front().provenance.implicit_geometry_mode,
              "LinearCorner");
    EXPECT_EQ(negative_rules.front()
                  .provenance.selected_implicit_quadrature_backend,
              "LinearCorner");
    const auto partition = interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, interface_domain, contact_domain, mesh);
    EXPECT_EQ(partition.boundary_face_count, 1u);
    EXPECT_EQ(partition.orphan_source_reference_count, 0u);
    EXPECT_NEAR(partition.total_boundary_measure, 2.0, 1.0e-14);
    EXPECT_NEAR(partition.negative_boundary_measure, 1.0, 1.0e-14);
    EXPECT_NEAR(partition.positive_boundary_measure, 1.0, 1.0e-14);
    EXPECT_NEAR(partition.max_partition_error, 0.0, 1.0e-14);

    FE::assembly::CutIntegrationContext context;
    context.addGeneratedActiveBoundaryDomain(negative);
    context.addGeneratedActiveBoundaryDomain(positive);
    EXPECT_EQ(context.interfaceRulesForMarker(negative.marker()).size(), 1u);
    EXPECT_EQ(context.interfaceRulesForMarker(positive.marker()).size(), 1u);
}

TEST(GeneratedActiveBoundaryDomain,
     PlanarHalfAndQuarterFacesIntegratePolynomialsForBothSides)
{
    constexpr int wall_marker = 18;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    struct Scenario {
        FE::Real negative_fraction;
        int interface_marker;
    };
    const std::array<Scenario, 2> scenarios{{
        {0.5, 281},
        {0.25, 282},
    }};

    FE::Real maximum_constant_error{0.0};
    FE::Real maximum_polynomial_error{0.0};
    FE::Real maximum_partition_error{0.0};
    std::size_t side_count{0u};
    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(scenario.negative_fraction);
        const FE::Real root =
            -1.0 + 2.0 * scenario.negative_fraction;
        const auto interface_domain =
            verticalInterfaceAtX(scenario.interface_marker, root);
        const auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(scenario.interface_marker, wall_marker),
                interface_domain,
                mesh);
        ASSERT_EQ(contact_domain.summary().active_fragment_count, 1u);

        const std::array<FE::Real, 4> nodal_values{{
            -scenario.negative_fraction,
            1.0 - scenario.negative_fraction,
            1.0 - scenario.negative_fraction,
            -scenario.negative_fraction}};
        interfaces::GeneratedActiveBoundaryScalarField field;
        field.value_at_node = [&nodal_values](FE::GlobalIndex node) {
            return nodal_values.at(static_cast<std::size_t>(node));
        };
        const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(scenario.interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Negative),
            interface_domain,
            contact_domain,
            mesh,
            field);
        const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(scenario.interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            field);

        const auto check_side = [&](const auto& domain,
                                    FE::Real lower,
                                    FE::Real upper) {
            const auto rules = domain.boundaryQuadratureRules();
            ASSERT_EQ(rules.size(), 1u);
            const auto moments = activeBoundaryMoments(domain);
            const FE::Real expected_constant =
                intervalMonomialMoment(lower, upper, 0);
            const FE::Real expected_linear =
                intervalMonomialMoment(lower, upper, 1);
            const FE::Real expected_quadratic =
                intervalMonomialMoment(lower, upper, 2);
            const FE::Real constant_error =
                std::abs(moments.constant - expected_constant);
            const FE::Real polynomial_error = std::max(
                std::abs(moments.x - expected_linear),
                std::abs(moments.x_squared - expected_quadratic));
            EXPECT_NEAR(moments.constant, expected_constant, 1.0e-14);
            EXPECT_NEAR(moments.x, expected_linear, 1.0e-14);
            EXPECT_NEAR(moments.x_squared, expected_quadratic, 1.0e-14);
            maximum_constant_error =
                std::max(maximum_constant_error, constant_error);
            maximum_polynomial_error =
                std::max(maximum_polynomial_error, polynomial_error);
            ++side_count;
        };
        check_side(negative, -1.0, root);
        check_side(positive, root, 1.0);

        const auto partition =
            interfaces::validateGeneratedActiveBoundaryPartition(
                negative,
                positive,
                interface_domain,
                contact_domain,
                mesh);
        EXPECT_NEAR(partition.total_boundary_measure, 2.0, 1.0e-14);
        maximum_partition_error =
            std::max(maximum_partition_error, partition.max_partition_error);
    }

    EXPECT_EQ(side_count, 4u);
    RecordProperty("active_boundary_planar_fraction_case_count",
                   scenarios.size());
    RecordProperty("active_boundary_planar_fraction_side_count", side_count);
    RecordProperty("active_boundary_planar_max_constant_moment_error",
                   ::testing::PrintToString(maximum_constant_error));
    RecordProperty("active_boundary_planar_max_polynomial_moment_error",
                   ::testing::PrintToString(maximum_polynomial_error));
    RecordProperty("active_boundary_planar_max_partition_error",
                   ::testing::PrintToString(maximum_partition_error));
}

TEST(GeneratedActiveBoundaryDomain,
     ObliqueHexFaceIntegratesQuadraticMomentsForBothSides)
{
    constexpr int interface_marker = 283;
    constexpr int wall_marker = 20;
    const SingleHexBoundaryMesh mesh(wall_marker);
    const auto interface_domain = diagonalHexInterface(interface_marker);
    const auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    ASSERT_EQ(contact_domain.summary().active_fragment_count, 1u);
    EXPECT_NEAR(contact_domain.summary().measure,
                2.0 * std::sqrt(2.0),
                1.0e-14);

    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Hex8, static_cast<std::size_t>(node));
        return xi[0] + xi[1];
    };
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Negative),
        interface_domain,
        contact_domain,
        mesh,
        field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Positive),
        interface_domain,
        contact_domain,
        mesh,
        field);
    ASSERT_EQ(negative.fragments().size(), 1u);
    ASSERT_EQ(positive.fragments().size(), 1u);
    EXPECT_EQ(negative.fragments().front().vertices.size(), 3u);
    EXPECT_EQ(positive.fragments().front().vertices.size(), 3u);

    const auto negative_moments = activeBoundaryMoments(negative);
    const auto positive_moments = activeBoundaryMoments(positive);
    struct ExpectedMoments {
        FE::Real constant;
        FE::Real x;
        FE::Real y;
        FE::Real x_squared;
        FE::Real x_y;
        FE::Real y_squared;
    };
    const std::array<ExpectedMoments, 2> expected{{
        {2.0, -2.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0, 0.0, 2.0 / 3.0},
        {2.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.0, 2.0 / 3.0},
    }};
    const std::array<ActiveBoundaryMoments, 2> observed{{
        negative_moments,
        positive_moments,
    }};
    FE::Real maximum_constant_error{0.0};
    FE::Real maximum_polynomial_error{0.0};
    for (std::size_t side = 0u; side < observed.size(); ++side) {
        SCOPED_TRACE(side);
        const auto& actual = observed[side];
        const auto& reference = expected[side];
        maximum_constant_error = std::max(
            maximum_constant_error,
            std::abs(actual.constant - reference.constant));
        maximum_polynomial_error = std::max(
            maximum_polynomial_error,
            std::max({std::abs(actual.x - reference.x),
                      std::abs(actual.y - reference.y),
                      std::abs(actual.x_squared - reference.x_squared),
                      std::abs(actual.x_y - reference.x_y),
                      std::abs(actual.y_squared - reference.y_squared)}));
        EXPECT_NEAR(actual.constant, reference.constant, 1.0e-14);
        EXPECT_NEAR(actual.x, reference.x, 1.0e-14);
        EXPECT_NEAR(actual.y, reference.y, 1.0e-14);
        EXPECT_NEAR(actual.x_squared, reference.x_squared, 1.0e-14);
        EXPECT_NEAR(actual.x_y, reference.x_y, 1.0e-14);
        EXPECT_NEAR(actual.y_squared, reference.y_squared, 1.0e-14);
    }

    const auto partition =
        interfaces::validateGeneratedActiveBoundaryPartition(
            negative,
            positive,
            interface_domain,
            contact_domain,
            mesh);
    EXPECT_EQ(partition.boundary_face_count, 1u);
    EXPECT_EQ(partition.cut_boundary_face_count, 2u);
    EXPECT_NEAR(partition.total_boundary_measure, 4.0, 1.0e-14);
    EXPECT_NEAR(partition.negative_boundary_measure, 2.0, 1.0e-14);
    EXPECT_NEAR(partition.positive_boundary_measure, 2.0, 1.0e-14);

    RecordProperty("active_boundary_oblique_face_spatial_dimension", 3);
    RecordProperty("active_boundary_oblique_face_side_count", observed.size());
    RecordProperty("active_boundary_oblique_face_max_constant_moment_error",
                   ::testing::PrintToString(maximum_constant_error));
    RecordProperty("active_boundary_oblique_face_max_polynomial_moment_error",
                   ::testing::PrintToString(maximum_polynomial_error));
    RecordProperty("active_boundary_oblique_face_max_partition_error",
                   ::testing::PrintToString(partition.max_partition_error));
}

TEST(GeneratedActiveBoundaryDomain, CompletelyDrySideHasExactlyZeroRules)
{
    constexpr int interface_marker = 102;
    constexpr int wall_marker = 8;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    auto source_request = interfaceRequest(interface_marker);
    interfaces::LevelSetInterfaceDomain interface_domain(source_request);
    interfaces::LevelSetCellCutInput input;
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Quad4;
    input.node_coordinates.reserve(4u);
    input.level_set_values.assign(4u, FE::Real{1.0});
    for (std::size_t node = 0u; node < 4u; ++node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Quad4, node);
        input.node_coordinates.push_back({{xi[0], xi[1], xi[2]}});
    }
    interfaces::appendLinearLevelSetCellCut2D(interface_domain, input);
    ASSERT_TRUE(interface_domain.fragments().empty());
    ASSERT_EQ(interface_domain.volumeRegions().size(), 1u);
    EXPECT_TRUE(
        interface_domain.volumeRegions().front().full_cell_equivalent);
    EXPECT_EQ(interface_domain.volumeRegions().front().side,
              FE::geometry::CutIntegrationSide::Positive);
    const auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex) { return FE::Real{1.0}; };

    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Negative),
        interface_domain,
        contact_domain,
        mesh,
        field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Positive),
        interface_domain,
        contact_domain,
        mesh,
        field);
    EXPECT_TRUE(negative.empty());
    EXPECT_TRUE(negative.boundaryQuadratureRules().empty());
    EXPECT_EQ(negative.summary().measure, FE::Real{0.0});
    ASSERT_EQ(positive.fragments().size(), 1u);
    EXPECT_TRUE(positive.fragments().front().full_face_equivalent);
    EXPECT_NEAR(positive.summary().measure, 2.0, 1.0e-14);
    FE::assembly::CutIntegrationContext context;
    const auto revision_before_dry_import = context.contentRevision();
    context.addGeneratedActiveBoundaryDomain(negative);
    EXPECT_GT(context.contentRevision(), revision_before_dry_import);
    EXPECT_TRUE(context.hasGeneratedInterfaceMarker(negative.marker()));
    EXPECT_TRUE(context.interfaceRulesForMarker(negative.marker()).empty());
    EXPECT_NO_THROW(interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, interface_domain, contact_domain, mesh));
    RecordProperty("active_boundary_dry_rule_count",
                   negative.boundaryQuadratureRules().size());
    RecordProperty("active_boundary_dry_measure",
                   ::testing::PrintToString(negative.summary().measure));
    RecordProperty("active_boundary_full_measure",
                   ::testing::PrintToString(positive.summary().measure));
}

TEST(GeneratedActiveBoundaryDomain,
     RejectsBoundaryClippingWithoutAuthoritativeCellPhase)
{
    constexpr int interface_marker = 103;
    constexpr int wall_marker = 8;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    interfaces::LevelSetInterfaceDomain interface_domain(
        interfaceRequest(interface_marker));
    const auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex) { return FE::Real{1.0}; };

    EXPECT_THROW(
        (void)interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            field),
        std::invalid_argument);
}

TEST(GeneratedActiveBoundaryDomain,
     EmptyActiveMarkerCannotBeReusedByContactDomain)
{
    constexpr int interface_marker = 102;
    constexpr int wall_marker = 8;
    constexpr int shared_generated_marker = 3102102;

    auto active_request = activeRequest(
        interface_marker,
        wall_marker,
        FE::geometry::CutIntegrationSide::Negative);
    active_request.active_boundary_marker = shared_generated_marker;
    interfaces::GeneratedActiveBoundaryDomain active_domain(
        std::move(active_request));
    ASSERT_TRUE(active_domain.empty());

    FE::assembly::CutIntegrationContext context;
    context.addGeneratedActiveBoundaryDomain(active_domain);
    const auto revision_before_contact = context.contentRevision();
    const auto interface_rule_count_before_contact =
        context.interfaceRules().size();
    const auto generated_markers_before_contact =
        context.generatedInterfaceMarkers();
    ASSERT_TRUE(
        context.hasGeneratedActiveBoundaryMarker(shared_generated_marker));
    ASSERT_NE(
        context.findGeneratedActiveBoundaryProvenance(
            shared_generated_marker),
        nullptr);
    ASSERT_EQ(
        context.generatedActiveBoundaryMarkersForPhysicalBoundary(
                   wall_marker)
            .size(),
        1u);

    auto contact_request =
        contactRequest(interface_marker, wall_marker);
    contact_request.intersection_marker = shared_generated_marker;
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain
        contact_domain(std::move(contact_request));

    EXPECT_THROW(
        context.addGeneratedInterfaceBoundaryIntersectionDomain(
            contact_domain),
        std::invalid_argument);
    EXPECT_EQ(context.contentRevision(), revision_before_contact);
    EXPECT_EQ(context.interfaceRules().size(),
              interface_rule_count_before_contact);
    EXPECT_EQ(context.generatedInterfaceMarkers(),
              generated_markers_before_contact);
    EXPECT_TRUE(
        context.hasGeneratedActiveBoundaryMarker(shared_generated_marker));
    const auto* provenance =
        context.findGeneratedActiveBoundaryProvenance(
            shared_generated_marker);
    ASSERT_NE(provenance, nullptr);
    EXPECT_EQ(provenance->owner.boundary_marker, wall_marker);
    EXPECT_EQ(
        provenance->clipping_tolerance,
        active_domain.request().tolerance);
    const auto inverse_markers =
        context.generatedActiveBoundaryMarkersForPhysicalBoundary(
            wall_marker);
    ASSERT_EQ(inverse_markers.size(), 1u);
    EXPECT_EQ(inverse_markers.front(), shared_generated_marker);
}

TEST(GeneratedActiveBoundaryDomain,
     VolumeOnlyInterfaceMarkerCannotBeReusedByBoundaryDomains)
{
    constexpr int shared_generated_marker = 104;
    constexpr int wall_marker = 8;

    FE::assembly::CutIntegrationContext context;
    context.addGeneratedInterfaceDomain(
        fullNegativeCell(shared_generated_marker));
    ASSERT_TRUE(
        context.hasGeneratedVolumeMarker(shared_generated_marker));
    // The level-set marker is registered with an empty interface rule set.
    ASSERT_TRUE(
        context.hasGeneratedInterfaceMarker(shared_generated_marker));
    ASSERT_TRUE(
        context.interfaceRulesForMarker(shared_generated_marker).empty());
    const auto revision_before_boundary_domains =
        context.contentRevision();
    const auto volume_rule_count_before_boundary_domains =
        context.volumeRules().size();

    auto contact_request =
        contactRequest(shared_generated_marker, wall_marker);
    contact_request.intersection_marker =
        shared_generated_marker;
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain
        contact_domain(std::move(contact_request));
    EXPECT_THROW(
        context.addGeneratedInterfaceBoundaryIntersectionDomain(
            contact_domain),
        std::invalid_argument);

    auto active_request = activeRequest(
        shared_generated_marker,
        wall_marker,
        FE::geometry::CutIntegrationSide::Negative);
    active_request.active_boundary_marker =
        shared_generated_marker;
    interfaces::GeneratedActiveBoundaryDomain active_domain(
        std::move(active_request));
    EXPECT_THROW(
        context.addGeneratedActiveBoundaryDomain(active_domain),
        std::invalid_argument);

    EXPECT_EQ(context.contentRevision(),
              revision_before_boundary_domains);
    EXPECT_EQ(context.volumeRules().size(),
              volume_rule_count_before_boundary_domains);
    EXPECT_TRUE(
        context.hasGeneratedVolumeMarker(shared_generated_marker));
    EXPECT_TRUE(
        context.hasGeneratedInterfaceMarker(shared_generated_marker));
    EXPECT_TRUE(
        context.interfaceRulesForMarker(shared_generated_marker).empty());
    EXPECT_FALSE(
        context.hasGeneratedActiveBoundaryMarker(
            shared_generated_marker));
}

TEST(GeneratedActiveBoundaryDomain,
     EmptyLevelSetInterfaceMarkerCannotBeReusedByBoundaryDomains)
{
    constexpr int shared_generated_marker = 105;
    constexpr int wall_marker = 8;

    interfaces::LevelSetInterfaceDomain empty_interface(
        interfaceRequest(shared_generated_marker));
    ASSERT_TRUE(empty_interface.empty());

    FE::assembly::CutIntegrationContext context;
    context.addGeneratedInterfaceDomain(empty_interface);
    ASSERT_TRUE(
        context.hasGeneratedLevelSetInterfaceMarker(
            shared_generated_marker));
    ASSERT_FALSE(
        context.hasGeneratedVolumeMarker(shared_generated_marker));
    // The level-set marker is registered with an empty interface rule set.
    ASSERT_TRUE(
        context.hasGeneratedInterfaceMarker(shared_generated_marker));
    ASSERT_TRUE(
        context.interfaceRulesForMarker(shared_generated_marker).empty());
    const auto revision_before_boundary_domains =
        context.contentRevision();

    auto contact_request =
        contactRequest(shared_generated_marker, wall_marker);
    contact_request.intersection_marker =
        shared_generated_marker;
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain
        contact_domain(std::move(contact_request));
    EXPECT_THROW(
        context.addGeneratedInterfaceBoundaryIntersectionDomain(
            contact_domain),
        std::invalid_argument);

    auto active_request = activeRequest(
        shared_generated_marker,
        wall_marker,
        FE::geometry::CutIntegrationSide::Negative);
    active_request.active_boundary_marker =
        shared_generated_marker;
    interfaces::GeneratedActiveBoundaryDomain active_domain(
        std::move(active_request));
    EXPECT_THROW(
        context.addGeneratedActiveBoundaryDomain(active_domain),
        std::invalid_argument);

    EXPECT_EQ(context.contentRevision(),
              revision_before_boundary_domains);
    EXPECT_TRUE(
        context.hasGeneratedLevelSetInterfaceMarker(
            shared_generated_marker));
    EXPECT_FALSE(
        context.hasGeneratedActiveBoundaryMarker(
            shared_generated_marker));
}

TEST(GeneratedActiveBoundaryDomain,
     GeneratedInterfaceMarkerNamespacesControlLaterVolumeRuleReuse)
{
    constexpr int wall_marker = 8;
    FE::assembly::CutIntegrationContext donor;
    donor.addGeneratedInterfaceDomain(
        fullNegativeCell(190));
    ASSERT_FALSE(donor.metadata().empty());
    ASSERT_FALSE(donor.volumeRules().empty());
    const auto metadata =
        donor.metadata().front();
    const auto rule =
        donor.volumeRules().front();

    const auto expect_volume_rejected =
        [&](FE::assembly::CutIntegrationContext&
                context,
            int marker) {
            const auto revision =
                context.contentRevision();
            const auto volume_rule_count =
                context.volumeRules().size();
            auto candidate_rule = rule;
            candidate_rule.provenance.marker =
                marker;
            EXPECT_THROW(
                context.addGeneratedVolumeRule(
                    marker,
                    metadata,
                    std::move(candidate_rule)),
                std::invalid_argument);
            EXPECT_EQ(
                context.contentRevision(),
                revision);
            EXPECT_EQ(
                context.volumeRules().size(),
                volume_rule_count);
        };

    constexpr int base_marker = 191;
    interfaces::LevelSetInterfaceDomain
        empty_interface(
            interfaceRequest(base_marker));
    FE::assembly::CutIntegrationContext
        base_context;
    base_context.addGeneratedInterfaceDomain(
        empty_interface);
    const auto base_revision =
        base_context.contentRevision();
    const auto base_volume_rule_count =
        base_context.volumeRules().size();
    auto base_rule = rule;
    base_rule.provenance.marker = base_marker;
    EXPECT_NO_THROW(
        base_context.addGeneratedVolumeRule(
            base_marker,
            metadata,
            std::move(base_rule)));
    EXPECT_GT(base_context.contentRevision(),
              base_revision);
    EXPECT_EQ(base_context.volumeRules().size(),
              base_volume_rule_count + 1u);
    EXPECT_TRUE(
        base_context.hasGeneratedVolumeMarker(
            base_marker));

    constexpr int contact_marker = 192;
    auto contact_request =
        contactRequest(
            contact_marker, wall_marker);
    contact_request.intersection_marker =
        contact_marker;
    interfaces::
        GeneratedInterfaceBoundaryIntersectionDomain
            contact_domain(
                std::move(contact_request));
    FE::assembly::CutIntegrationContext
        contact_context;
    contact_context
        .addGeneratedInterfaceBoundaryIntersectionDomain(
            contact_domain);
    expect_volume_rejected(
        contact_context, contact_marker);

    constexpr int active_marker = 193;
    auto active_request = activeRequest(
        active_marker,
        wall_marker,
        FE::geometry::CutIntegrationSide::
            Negative);
    active_request.active_boundary_marker =
        active_marker;
    interfaces::GeneratedActiveBoundaryDomain
        active_domain(
            std::move(active_request));
    FE::assembly::CutIntegrationContext
        active_context;
    active_context
        .addGeneratedActiveBoundaryDomain(
            active_domain);
    expect_volume_rejected(
        active_context, active_marker);
}

TEST(GeneratedActiveBoundaryDomain,
     DirectGeneratedVolumeRuleCanonicalizesAndChecksMarker)
{
    FE::assembly::CutIntegrationContext donor;
    donor.addGeneratedInterfaceDomain(
        fullNegativeCell(194));
    ASSERT_FALSE(donor.metadata().empty());
    ASSERT_FALSE(donor.volumeRules().empty());

    auto unbound_rule =
        donor.volumeRules().front();
    unbound_rule.provenance.marker = -1;
    FE::assembly::CutIntegrationContext context;
    context.addGeneratedVolumeRule(
        195,
        donor.metadata().front(),
        std::move(unbound_rule));
    ASSERT_EQ(context.volumeRules().size(), 1u);
    EXPECT_EQ(
        context.volumeRules().front().provenance.marker,
        195);

    auto mismatched_rule =
        donor.volumeRules().front();
    ASSERT_NE(
        mismatched_rule.provenance.marker,
        196);
    const auto revision = context.contentRevision();
    const auto rule_count =
        context.volumeRules().size();
    EXPECT_THROW(
        context.addGeneratedVolumeRule(
            196,
            donor.metadata().front(),
            std::move(mismatched_rule)),
        std::invalid_argument);
    EXPECT_EQ(context.contentRevision(), revision);
    EXPECT_EQ(context.volumeRules().size(), rule_count);
}

TEST(GeneratedActiveBoundaryDomain,
     RejectsScalarRootThatDoesNotMatchAuthoritativeContactTrace)
{
    constexpr int interface_marker = 103;
    constexpr int wall_marker = 9;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    const auto interface_domain = verticalInterface(interface_marker);
    const auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    const std::array<FE::Real, 4> values{{-0.5, 1.5, 1.5, -0.5}};
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [&values](FE::GlobalIndex node) {
        return values.at(static_cast<std::size_t>(node));
    };
    EXPECT_THROW(
        interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Negative),
            interface_domain,
            contact_domain,
            mesh,
            field),
        std::invalid_argument);
}

TEST(GeneratedActiveBoundaryDomain,
     CollapsedTinyTetraCutUsesAuthoritativeFullCellBoundaryPhase)
{
    constexpr int interface_marker = 104;
    constexpr int wall_marker = 10;
    constexpr FE::Real epsilon = FE::Real{1.0e-8};
    const SingleTetraBoundaryMesh mesh(wall_marker);

    for (const FE::Real phase_sign : {FE::Real{1.0}, FE::Real{-1.0}}) {
        SCOPED_TRACE(phase_sign);
        auto request = interfaceRequest(interface_marker);
        FE::interfaces::LevelSetCellCutInput input;
        input.parent_cell = 0;
        input.element_type = FE::ElementType::Tetra4;
        input.node_coordinates.reserve(4u);
        for (std::size_t node = 0u; node < 4u; ++node) {
            const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
                FE::ElementType::Tetra4, node);
            input.node_coordinates.push_back({{xi[0], xi[1], xi[2]}});
        }
        const std::array<FE::Real, 4> values{{
            -phase_sign * epsilon,
            phase_sign * (FE::Real{1.0} - epsilon),
            phase_sign * (FE::Real{1.0} - epsilon),
            phase_sign * (FE::Real{1.0} - epsilon),
        }};
        input.level_set_values.assign(values.begin(), values.end());
        auto cut = interfaces::cutLinearLevelSetCell3D(request, input);
        ASSERT_TRUE(cut.supported);
        EXPECT_TRUE(cut.fragments.empty());
        ASSERT_EQ(cut.volume_regions.size(), 1u);
        EXPECT_TRUE(cut.volume_regions.front().full_cell_equivalent);
        EXPECT_EQ(cut.construction_observation,
                  interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
        EXPECT_EQ(cut.volume_regions.front().construction_observation,
                  interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
        const auto dominant_side =
            phase_sign > FE::Real{0.0}
                ? FE::geometry::CutIntegrationSide::Positive
                : FE::geometry::CutIntegrationSide::Negative;
        EXPECT_EQ(cut.volume_regions.front().side, dominant_side);

        interfaces::LevelSetInterfaceDomain interface_domain(request);
        interface_domain.addVolumeRegion(
            std::move(cut.volume_regions.front()));
        const auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(interface_marker, wall_marker),
                interface_domain,
                mesh);
        EXPECT_TRUE(contact_domain.empty());

        interfaces::GeneratedActiveBoundaryScalarField field;
        field.value_at_node = [values](FE::GlobalIndex node) {
            return values.at(static_cast<std::size_t>(node));
        };
        const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Negative),
            interface_domain,
            contact_domain,
            mesh,
            field);
        const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            field);
        const auto& dominant =
            dominant_side == FE::geometry::CutIntegrationSide::Negative
                ? negative
                : positive;
        const auto& collapsed =
            dominant_side == FE::geometry::CutIntegrationSide::Negative
                ? positive
                : negative;
        ASSERT_EQ(dominant.fragments().size(), 1u);
        EXPECT_TRUE(dominant.fragments().front().full_face_equivalent);
        EXPECT_EQ(dominant.fragments().front().construction_observation,
                  interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
        EXPECT_GT(dominant.summary().measure, FE::Real{0.0});
        EXPECT_EQ(collapsed.summary().measure, FE::Real{0.0});
        const auto partition =
            interfaces::validateGeneratedActiveBoundaryPartition(
                negative,
                positive,
                interface_domain,
                contact_domain,
                mesh);
        EXPECT_EQ(partition.max_partition_error, FE::Real{0.0});
    }

    RecordProperty("collapsed_tiny_tetra_phase_reversal_count", 2);
}

TEST(GeneratedActiveBoundaryDomain,
     SnapshotPrunesBoundaryTraceWithoutRetainedParentVolume)
{
    constexpr int interface_marker = 106;
    constexpr int wall_marker = 12;
    constexpr FE::Real epsilon = FE::Real{1.0e-8};
    const SingleTetraBoundaryMesh mesh(wall_marker);
    auto request = interfaceRequest(interface_marker);
    request.interface_quadrature_order = 1;
    FE::interfaces::LevelSetCellCutInput input;
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Tetra4;
    input.node_coordinates.reserve(4u);
    for (std::size_t node = 0u; node < 4u; ++node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Tetra4, node);
        input.node_coordinates.push_back({{xi[0], xi[1], xi[2]}});
    }
    const std::array<FE::Real, 4> values{{
        -epsilon,
        -epsilon,
        FE::Real{1.0} - epsilon,
        FE::Real{1.0} - epsilon,
    }};
    input.level_set_values.assign(values.begin(), values.end());
    auto cut = interfaces::cutLinearLevelSetCell3D(request, input);
    ASSERT_TRUE(cut.supported);
    ASSERT_EQ(cut.fragments.size(), 1u);
    ASSERT_EQ(cut.volume_regions.size(), 2u);

    interfaces::LevelSetInterfaceDomain interface_domain(request);
    for (auto& fragment : cut.fragments) {
        interface_domain.addFragment(std::move(fragment));
    }
    for (auto& region : cut.volume_regions) {
        interface_domain.addVolumeRegion(std::move(region));
    }
    auto contact =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    ASSERT_EQ(contact.summary().active_fragment_count, 1u);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [values](FE::GlobalIndex node) {
        return values.at(static_cast<std::size_t>(node));
    };
    auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Negative),
        interface_domain,
        contact,
        mesh,
        field);
    auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Positive),
        interface_domain,
        contact,
        mesh,
        field);
    ASSERT_EQ(negative.fragments().size(), 1u);
    ASSERT_EQ(positive.fragments().size(), 1u);
    const int negative_marker = negative.marker();
    const int positive_marker = positive.marker();

    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [epsilon](FE::GlobalIndex,
                            const std::array<FE::Real, 3>& point,
                            const FE::geometry::CutQuadratureProvenance&) {
        return point[1] + point[2] - epsilon;
    };
    scalar.reference_gradient =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>&,
           const FE::geometry::CutQuadratureProvenance&) {
            return std::array<FE::Real, 3>{{0.0, 1.0, 1.0}};
        };
    interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.minimum_retained_volume_fraction =
        FE::assembly::CutIntegrationContext::
            minGeneratedCutVolumeFraction();
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(interface_domain),
        {std::move(contact)},
        {std::move(negative), std::move(positive)},
        mesh,
        policy,
        std::move(scalar),
        "sharp_boundary_test");
    ASSERT_TRUE(snapshot);
    const auto negative_record = std::find_if(
        snapshot->rules().begin(),
        snapshot->rules().end(),
        [](const auto& record) {
            return record.role == interfaces::
                                      LevelSetGeometryRuleRole::
                                          NegativeExteriorBoundary;
        });
    ASSERT_NE(negative_record, snapshot->rules().end());
    EXPECT_EQ(negative_record->retention,
              interfaces::LevelSetGeometryRetention::PrunedSmallVolume);
    const auto positive_record = std::find_if(
        snapshot->rules().begin(),
        snapshot->rules().end(),
        [](const auto& record) {
            return record.role == interfaces::
                                      LevelSetGeometryRuleRole::
                                          PositiveExteriorBoundary;
        });
    ASSERT_NE(positive_record, snapshot->rules().end());
    EXPECT_EQ(positive_record->retention,
              interfaces::LevelSetGeometryRetention::Retained);

    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    EXPECT_TRUE(context.interfaceRulesForMarker(negative_marker).empty());
    EXPECT_EQ(context.interfaceRulesForMarker(positive_marker).size(), 1u);
    RecordProperty("pruned_boundary_parent_volume_case_count", 1);
}

TEST(FreeSurfaceGeometrySnapshot,
     PrunedLiquidTakesItsInterfaceAndContactRulesWithIt)
{
    // The liquid phi = y - 2^-29 < 0 holds the fraction 3.7e-9 of the unit
    // triangle, below the retention threshold. Its pruned volume and wetted
    // walls carry no flux, so the flux of e_y through its retained boundary
    // must be 0, not the 1 - 2^-29 of a retained free surface.
    using Side = FE::geometry::CutIntegrationSide;
    using Role = interfaces::LevelSetGeometryRuleRole;
    using Retention = interfaces::LevelSetGeometryRetention;
    constexpr int interface_marker = 107;
    constexpr int wall_marker = 13;
    const FE::Real delta = std::ldexp(FE::Real{1.0}, -29);
    const SingleQuadBoundaryMesh mesh(
        wall_marker, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}},
        /*expose_opposite_face=*/true);
    const std::array<FE::Real, 3> values{{-delta, -delta, 1.0 - delta}};
    const auto build = [&](std::optional<Side> interface_retention_side) {
        interfaces::LevelSetGeometrySnapshotPolicy policy;
        policy.minimum_retained_volume_fraction =
            FE::assembly::CutIntegrationContext::
                minGeneratedCutVolumeFraction();
        policy.interface_retention_side = interface_retention_side;
        return triangleCutSnapshot(
            mesh, interface_marker, wall_marker, values, policy);
    };
    const auto liquid_flux = [](const auto& snapshot) {
        FE::Real flux{0.0};
        std::size_t contact_rules{0u};
        for (const auto& record : snapshot.rules()) {
            if (record.retention != Retention::Retained) {
                continue;
            }
            contact_rules += record.role == Role::Contact ? 1u : 0u;
            if (record.role != Role::Interface &&
                record.role != Role::NegativeExteriorBoundary) {
                continue;
            }
            for (const auto& point : record.physical_rule.points) {
                flux += point.physical_weight * point.normal[1];
            }
        }
        return std::pair{flux, contact_rules};
    };

    const auto liquid = build(Side::Negative);
    ASSERT_TRUE(liquid);
    std::size_t pruned_liquid_volumes = 0u;
    for (const auto& record : liquid->rules()) {
        if (record.role == Role::NegativeVolume) {
            EXPECT_EQ(record.retention, Retention::PrunedSmallVolume);
            ++pruned_liquid_volumes;
        }
    }
    EXPECT_EQ(pruned_liquid_volumes, 1u);
    const auto [flux, contact_rules] = liquid_flux(*liquid);
    EXPECT_EQ(flux, FE::Real{0.0});
    EXPECT_EQ(contact_rules, 0u);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(liquid, Side::Negative);
    EXPECT_TRUE(context.interfaceRulesForMarker(interface_marker).empty());
    EXPECT_TRUE(context.interfaceRulesForMarker(
                           liquid->contactDomains().front().marker())
                    .empty());

    // A two-phase interface also bounds the retained gas, so it is kept.
    const auto two_phase = build(std::nullopt);
    ASSERT_TRUE(two_phase);
    const auto [two_phase_flux, two_phase_contacts] = liquid_flux(*two_phase);
    EXPECT_NEAR(two_phase_flux, FE::Real{1.0} - delta, 1.0e-15);
    // The free surface meets the wall x = 0 (the hypotenuse is not a wall).
    EXPECT_EQ(two_phase_contacts, 1u);
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsParallelTetrahedralCutsUnderActiveSideReversal)
{
    constexpr int interface_marker = 107;
    constexpr std::array<FE::geometry::CutIntegrationSide, 2>
        active_sides{{
            FE::geometry::CutIntegrationSide::Negative,
            FE::geometry::CutIntegrationSide::Positive,
        }};
    constexpr std::array<FE::Real, 3> interface_heights{{
        FE::Real{1.0e-6}, FE::Real{0.49}, FE::Real{0.5}}};
    const SingleTetraBoundaryMesh mesh;

    for (const auto active_side : active_sides) {
        for (const auto interface_height : interface_heights) {
            SCOPED_TRACE(static_cast<unsigned>(active_side));
            SCOPED_TRACE(interface_height);
            auto request = interfaceRequest(interface_marker);
            request.interface_quadrature_order = 1;
            request.aligned_zero_interface_parent_side = active_side;
            interfaces::LevelSetCellCutInput input;
            input.parent_cell = 0;
            input.element_type = FE::ElementType::Tetra4;
            input.node_coordinates.reserve(4u);
            input.level_set_values.reserve(4u);
            const FE::Real active_sign =
                active_side == FE::geometry::CutIntegrationSide::Negative
                    ? FE::Real{1.0}
                    : FE::Real{-1.0};
            for (std::size_t node = 0u; node < 4u; ++node) {
                const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
                    FE::ElementType::Tetra4, node);
                input.node_coordinates.push_back(
                    {{xi[0], xi[1], xi[2]}});
                input.level_set_values.push_back(
                    active_sign *
                    (FE::Real{0.5} * (xi[0] + xi[1] + xi[2]) -
                     interface_height));
            }
            auto cut =
                interfaces::cutLinearLevelSetCell3D(request, input);
            ASSERT_TRUE(cut.supported);
            ASSERT_EQ(cut.fragments.size(), 1u);
            if (interface_height < FE::Real{0.5}) {
                ASSERT_EQ(cut.volume_regions.size(), 2u);
            } else {
                ASSERT_EQ(cut.volume_regions.size(), 1u);
                EXPECT_TRUE(cut.volume_regions.front().full_cell_equivalent);
                EXPECT_EQ(cut.volume_regions.front().side, active_side);
            }

            interfaces::LevelSetInterfaceDomain interface_domain(request);
            for (auto& fragment : cut.fragments) {
                interface_domain.addFragment(std::move(fragment));
            }
            for (auto& region : cut.volume_regions) {
                interface_domain.addVolumeRegion(std::move(region));
            }
            interfaces::LevelSetGeometryScalarEvaluator scalar;
            scalar.value =
                [active_sign, interface_height](
                    FE::GlobalIndex,
                    const std::array<FE::Real, 3>& point,
                    const FE::geometry::CutQuadratureProvenance&) {
                    return active_sign *
                           (FE::Real{0.5} *
                                (point[0] + point[1] + point[2]) -
                            interface_height);
                };
            scalar.reference_gradient =
                [active_sign](
                    FE::GlobalIndex,
                    const std::array<FE::Real, 3>&,
                    const FE::geometry::CutQuadratureProvenance&) {
                    return std::array<FE::Real, 3>{{
                        FE::Real{0.5} * active_sign,
                        FE::Real{0.5} * active_sign,
                        FE::Real{0.5} * active_sign,
                    }};
                };
            EXPECT_NO_THROW(
                (void)interfaces::buildLevelSetGeometrySnapshot(
                    std::move(interface_domain),
                    {},
                    {},
                    mesh,
                    snapshotPolicyWithoutBoundary(),
                    std::move(scalar),
                    "parallel_tetrahedral_cut"));
        }
    }

    RecordProperty("parallel_tetrahedral_active_side_case_count", 6);
}

namespace {

// On [-1, 1] the two negative intervals are [-1, -0.6] and [0.2, 1].
FE::Real quadraticWallValue(FE::Real x)
{
    return -(x + 0.6) * (x - 0.2);
}

FE::Real quadraticWallReferenceValue(FE::ElementType type, FE::Real x)
{
    return quadraticWallValue(type == FE::ElementType::Triangle6 ? 2 * x - 1 : x);
}

interfaces::LevelSetInterfaceDomain quadraticWallSource(int marker, FE::ElementType type = FE::ElementType::Quad4)
{
    const bool triangle = type == FE::ElementType::Triangle6;
    const auto node_layout = triangle ? FE::ElementType::Triangle6 : FE::ElementType::Quad9;
    const FE::spaces::H1Space space(type, 2);
    FE::dofs::DofHandler dofs;
    dofs.setDofMap(singleCellDofMap(space.dofs_per_element()));
    std::vector<FE::Real> coefficients;
    for (std::size_t i = 0; i < space.dofs_per_element(); ++i) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(node_layout, i);
        coefficients.push_back(quadraticWallReferenceValue(type, xi[0]));
    }
    const FE::level_set::LevelSetCellEvaluator evaluator(space, dofs, coefficients);
    FE::level_set::ImplicitCutQuadratureBackendCellInput input;
    input.evaluator = &evaluator;
    if (!triangle) {
        input.reference_min = {{-1, -1, 0}};
    }
    input.reference_max = {{1, 1, 0}};
    input.linearized_input.parent_cell = 0;
    input.linearized_input.element_type = type;
    const std::size_t corners = triangle ? 3 : 4;
    for (std::size_t i = 0; i < corners; ++i) {
        const auto x = FE::basis::ReferenceNodeLayout::get_node_coords(type, i);
        input.linearized_input.node_coordinates.push_back({x[0], x[1], 0});
        input.linearized_input.level_set_values.push_back(quadraticWallReferenceValue(type, x[0]));
    }
    auto request = interfaceRequest(marker);
    request.implicit_geometry_mode = "HighOrderImplicit";
    using Backend = FE::level_set::ImplicitCutQuadratureBackend;
    const auto& driver = FE::level_set::implicitCutQuadratureBackendDriver(
        triangle ? Backend::HighOrderSubcell : Backend::SayeHyperrectangle);
    request.implicit_quadrature_backend = driver.name();
    request.implicit_cut_max_subdivision_depth = 3;
    auto cut = driver.cut(2, request, input);
    if (!cut.cut.supported) {
        throw std::runtime_error(cut.cut.diagnostic);
    }
    interfaces::LevelSetInterfaceDomain source(request);
    for (auto& fragment : cut.cut.fragments) source.addFragment(std::move(fragment));
    for (auto& region : cut.cut.volume_regions) source.addVolumeRegion(std::move(region));
    return source;
}

interfaces::GeneratedActiveBoundaryScalarField quadraticWallField(const FE::assembly::IMeshAccess& mesh)
{
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [&mesh](FE::GlobalIndex node) {
        const auto x = mesh.getNodeCoordinates(node)[0];
        return quadraticWallValue(2 * std::min(x, FE::Real{1}) - 1);
    };
    field.value_in_cell = [type = mesh.getCellType(0)](FE::MeshIndex cell, const auto& xi) {
        return quadraticWallReferenceValue(type, cell == 0 ? xi[0] : 1.0);
    };
    return field;
}

void expectWallIntervalContacts(
    const interfaces::GeneratedInterfaceBoundaryIntersectionDomain& contacts,
    const interfaces::GeneratedActiveBoundaryFragment& left,
    const interfaces::GeneratedActiveBoundaryFragment& middle,
    const interfaces::GeneratedActiveBoundaryFragment& right,
    FE::Real first_root, FE::Real second_root)
{
    ASSERT_EQ(left.vertices.size(), 2u);
    ASSERT_EQ(right.vertices.size(), 2u);
    ASSERT_EQ(middle.vertices.size(), 2u);
    EXPECT_NE(left.stable_id, right.stable_id);
    EXPECT_NE(left.topology_id, right.topology_id);
    ASSERT_EQ(middle.source_contact_stable_ids.size(), 2u);
    ASSERT_EQ(middle.source_interface_stable_ids.size(), 2u);
    for (const auto& contact : contacts.fragments()) {
        if (!contact.active()) continue;
        ASSERT_EQ(contact.vertices.size(), 1u);
        const auto& root = contact.vertices.front();
        const bool first = root[0] < (first_root + second_root) / 2;
        const auto& outer = first ? left : right;
        EXPECT_NEAR(root[0], first ? first_root : second_root, 1.e-10);
        EXPECT_EQ(outer.vertices[first ? 1 : 0], root);
        EXPECT_EQ(middle.vertices[first ? 0 : 1], root);
        EXPECT_EQ(outer.source_contact_stable_ids, std::vector<std::uint64_t>{contact.stable_id});
        EXPECT_EQ(outer.source_interface_stable_ids, std::vector<std::uint64_t>{contact.source_interface_stable_id});
        EXPECT_TRUE(std::binary_search(middle.source_contact_stable_ids.begin(),
                                       middle.source_contact_stable_ids.end(), contact.stable_id));
        EXPECT_TRUE(std::binary_search(middle.source_interface_stable_ids.begin(),
                                       middle.source_interface_stable_ids.end(), contact.source_interface_stable_id));
    }
}

} // namespace

TEST(GeneratedActiveBoundaryDomain, QuadraticWallRestrictionRetainsDisjointIntervals)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int marker = 175;
    constexpr int wall = 29;
    const SingleQuadBoundaryMesh mesh(wall);
    const auto source = quadraticWallSource(marker);
    const auto contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        contactRequest(marker, wall), source, mesh);
    ASSERT_EQ(contacts.summary().active_fragment_count, 2u);
    const auto field = quadraticWallField(mesh);
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(marker, wall, Side::Negative), source, contacts, mesh, field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(marker, wall, Side::Positive), source, contacts, mesh, field);
    ASSERT_EQ(negative.fragments().size(), 2u);
    ASSERT_EQ(positive.fragments().size(), 1u);
    const auto& left = negative.fragments()[0];
    const auto& right = negative.fragments()[1];
    const auto& middle = positive.fragments()[0];
    const auto check_interval = [](const interfaces::GeneratedActiveBoundaryFragment& fragment,
                                   FE::Real a, FE::Real b, FE::Real length, FE::Real first_moment) {
        constexpr FE::Real tol = 1.e-10;
        ASSERT_EQ(fragment.vertices.size(), 2u);
        EXPECT_NEAR(fragment.vertices[0][0], a, tol);
        EXPECT_NEAR(fragment.vertices[1][0], b, tol);
        FE::Real weight = 0.0, moment = 0.0;
        for (const auto& point : fragment.quadrature_points) {
            EXPECT_GT(point.parent_coordinate[0], a);
            EXPECT_LT(point.parent_coordinate[0], b);
            weight += point.weight;
            moment += point.weight * point.parent_coordinate[0];
        }
        EXPECT_NEAR(weight, length, tol);
        EXPECT_NEAR(moment, first_moment, tol);
    };
    check_interval(left, -1.0, -0.6, 0.4, -0.32);
    check_interval(right, 0.2, 1.0, 0.8, 0.48);
    check_interval(middle, -0.6, 0.2, 0.8, -0.16);
    expectWallIntervalContacts(contacts, left, middle, right, -0.6, 0.2);
    EXPECT_EQ(negative.summary().fragment_count, 2u);
    EXPECT_EQ(negative.summary().cut_face_count, 1u);
    EXPECT_EQ(negative.summary().parent_measure, 2.0);
    const auto partition = interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, source, contacts, mesh);
    EXPECT_EQ(partition.boundary_face_count, 1u);
    EXPECT_EQ(partition.cut_boundary_face_count, 2u);
    EXPECT_EQ(partition.total_boundary_measure, 2.0);
    EXPECT_NEAR(partition.max_partition_error, 0.0, 1.e-14);
    EXPECT_EQ(partition.referenced_contact_fragment_count, 2u);
    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [](FE::GlobalIndex, const auto& xi, const auto&) { return quadraticWallValue(xi[0]); };
    scalar.reference_gradient = [](FE::GlobalIndex, const auto& xi, const auto&) {
        return std::array<FE::Real, 3>{{-2 * xi[0] - 0.4, 0, 0}};
    };
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        source, {contacts}, {negative, positive}, mesh, {}, scalar, "quadratic_wall_intervals");
    ASSERT_TRUE(snapshot);
    std::array<FE::Real, 2> lengths{}, moments{};
    std::array<std::size_t, 2> counts{};
    for (const auto& rule : snapshot->rules()) {
        using Role = interfaces::LevelSetGeometryRuleRole;
        if (rule.role != Role::NegativeExteriorBoundary && rule.role != Role::PositiveExteriorBoundary) continue;
        const std::size_t side = rule.role == Role::NegativeExteriorBoundary ? 0 : 1;
        EXPECT_EQ(rule.retention, interfaces::LevelSetGeometryRetention::Retained);
        ++counts[side];
        const auto& provenance = rule.reference_rule.provenance;
        const auto& fragment = side == 1 ? middle : (provenance.cut_topology_revision == left.stable_id ? left : right);
        EXPECT_EQ(provenance.cut_topology_revision, fragment.stable_id);
        EXPECT_EQ(rule.topology_id, fragment.topology_id);
        auto expected_sources = fragment.source_interface_stable_ids;
        expected_sources.insert(expected_sources.end(),
                                fragment.source_contact_stable_ids.begin(), fragment.source_contact_stable_ids.end());
        std::sort(expected_sources.begin(), expected_sources.end());
        EXPECT_EQ(rule.source_fragment_stable_ids, expected_sources);
        for (const auto& point : rule.physical_rule.points) {
            lengths[side] += point.physical_weight;
            moments[side] += point.physical_weight * point.physical_point[0];
        }
    }
    EXPECT_EQ(counts[0], 2u);
    EXPECT_EQ(counts[1], 1u);
    EXPECT_NEAR(lengths[0], 0.6, 1.e-10);
    EXPECT_NEAR(lengths[1], 0.4, 1.e-10);
    EXPECT_NEAR(moments[0], 0.34, 1.e-10);
    EXPECT_NEAR(moments[1], 0.16, 1.e-10);
}

TEST(GeneratedActiveBoundaryDomain, TriangleP2RegistersDisjointWallIntervalsWithTheirContacts)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int marker = 178;
    constexpr int wall = 32;
    constexpr auto type = FE::ElementType::Triangle6;
    const SingleQuadBoundaryMesh mesh(wall, 0, 1, 0, true, type,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}, {{0.5, 0, 0}}, {{0.5, 0.5, 0}}, {{0, 0.5, 0}}},
        false, 2);
    const auto source = quadraticWallSource(marker, type);
    const auto contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        contactRequest(marker, wall), source, mesh);
    ASSERT_EQ(contacts.summary().active_fragment_count, 2u);
    const auto field = quadraticWallField(mesh);
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(marker, wall, Side::Negative), source, contacts, mesh, field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(marker, wall, Side::Positive), source, contacts, mesh, field);
    ASSERT_EQ(negative.fragments().size(), 2u);
    ASSERT_EQ(positive.fragments().size(), 1u);
    const auto& left = negative.fragments()[0];
    const auto& right = negative.fragments()[1];
    const auto& middle = positive.fragments()[0];
    ASSERT_NO_FATAL_FAILURE(expectWallIntervalContacts(contacts, left, middle, right, 0.2, 0.6));
    EXPECT_EQ(left.vertices.front()[0], 0.0);
    EXPECT_EQ(right.vertices.back()[0], 1.0);
    const auto partition = interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, source, contacts, mesh);
    EXPECT_EQ(partition.referenced_contact_fragment_count, 2u);
    EXPECT_EQ(partition.boundary_face_count, 1u);
    EXPECT_NEAR(partition.max_partition_error, 0.0, 1.e-14);
    FE::assembly::CutIntegrationContext context;
    context.addGeneratedActiveBoundaryDomain(negative);
    context.addGeneratedActiveBoundaryDomain(positive);
    for (const auto* domain : {&negative, &positive}) {
        const bool exterior = domain->request().side == Side::Negative;
        const auto rules = context.interfaceRulesForMarker(domain->marker());
        ASSERT_EQ(rules.size(), exterior ? 2u : 1u);
        FE::Real length = 0.0, moment = 0.0;
        for (const auto* rule : rules) {
            EXPECT_EQ(rule->provenance.selected_implicit_quadrature_backend, "HighOrderSubcell");
            const auto physical = FE::geometry::mapCutQuadratureRuleToPhysical(mesh, *rule);
            for (const auto& point : physical.points) {
                const auto x = point.physical_point[0];
                EXPECT_TRUE(exterior ? (x < 0.2 || x > 0.6) : (x > 0.2 && x < 0.6));
                length += point.physical_weight;
                moment += point.physical_weight * x;
            }
        }
        EXPECT_NEAR(length, exterior ? 0.6 : 0.4, 1.e-10);
        EXPECT_NEAR(moment, exterior ? 0.34 : 0.16, 1.e-10);
    }
}

#if SVMP_FE_WITH_MESH
namespace {

interfaces::PlanarMaterialTriangle wallMaterialTriangle(
    std::uint64_t region, const interfaces::PlanarTriangleCoordinates& vertices,
    std::array<std::uint64_t, 3> free_edges)
{
    interfaces::PlanarMaterialTriangle material;
    material.source_parent_global_id = 0;
    material.source_region = region;
    material.source_coordinates = material.departure = material.arrival = vertices;
    material.interface_edges = free_edges;
    return material;
}

constexpr int carried_marker = 179, carried_wall = 33;

std::shared_ptr<svmp::Mesh> carriedTriangleMesh(const std::vector<svmp::index_t>& cell_nodes,
                                               svmp::index_t opposite_node)
{
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape triangle{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1}, {0, 3}, cell_nodes, {triangle});
    base->finalize();
    for (svmp::index_t face = 0; face < static_cast<svmp::index_t>(base->n_faces()); ++face) {
        const auto nodes = base->face_vertices(face);
        if (std::find(nodes.begin(), nodes.end(), opposite_node) == nodes.end())
            base->set_boundary_label(face, carried_wall);
    }
    return svmp::create_mesh(std::move(base));
}

interfaces::CutInterfaceDomainRequest carriedCutRequest()
{
    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromEvaluator("carried-wall", 5, 17);
    request.generated_domain_id = "carried-wall";
    request.interface_marker = carried_marker;
    request.quadrature_order = 2;
    return request;
}

template<class Request>
Request carriedWallRequest(const interfaces::CutInterfaceDomainRequest& source)
{
    Request req;
    req.generated_domain_id = source.generated_domain_id;
    req.source = source.source;
    req.source_value_revision = source.source.value_revision;
    req.isovalue = source.isovalue;
    req.tolerance = source.tolerance;
    req.coefficient_classification_policy = source.coefficient_classification_policy;
    req.frame = source.frame;
    req.interface_marker = source.interface_marker;
    req.boundary_marker = carried_wall;
    req.mesh_geometry_revision = source.mesh_geometry_revision;
    req.mesh_topology_revision = source.mesh_topology_revision;
    req.ownership_revision = source.ownership_revision;
    req.quadrature_policy_key = source.quadrature_policy_key;
    req.quadrature_order = source.quadrature_order;
    return req;
}

struct CarriedWallFixture {
    using Side = FE::geometry::CutIntegrationSide;

    CarriedWallFixture(std::span<const interfaces::PlanarMaterialTriangle> material,
                       const std::vector<svmp::index_t>& cell_nodes = {0, 1, 2},
                       svmp::index_t opposite_node = 2)
        : native(carriedTriangleMesh(cell_nodes, opposite_node)), mesh(*native),
          cut(interfaces::buildPlanarMaterialCut(carriedCutRequest(), mesh, material)),
          contacts(interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
              carriedWallRequest<interfaces::GeneratedInterfaceBoundaryIntersectionRequest>(cut.domain.request()),
              cut.domain, mesh))
    {
        field.value_at_node = [value = cut.evaluator.value, cell_nodes](FE::GlobalIndex node) {
            const auto local = std::find(cell_nodes.begin(), cell_nodes.end(), node) - cell_nodes.begin();
            const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
                FE::ElementType::Triangle3, static_cast<std::size_t>(local));
            return value(0, {xi[0], xi[1], 0}, {});
        };
        field.value_in_cell = [value = cut.evaluator.value](FE::MeshIndex cell, const auto& xi) {
            return value(cell, xi, {});
        };
    }

    interfaces::GeneratedActiveBoundaryDomain wall(Side side, int threads = 1) const
    {
        auto req = carriedWallRequest<interfaces::GeneratedActiveBoundaryRequest>(cut.domain.request());
        req.side = side;
        return interfaces::buildGeneratedActiveBoundaryDomain(req, cut.domain, contacts, mesh, field, threads);
    }

    std::shared_ptr<svmp::Mesh> native;
    FE::assembly::MeshAccess mesh;
    interfaces::PlanarMaterialCut cut;
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain contacts;
    interfaces::GeneratedActiveBoundaryScalarField field;
};

void expectCarriedWallCut(std::span<const interfaces::PlanarMaterialTriangle> material,
                          const std::vector<FE::Real>& roots, bool first_interval_wet,
                          FE::Real wet_length, FE::Real wet_area, FE::Real free_length,
                          const std::vector<svmp::index_t>& cell_nodes = {0, 1, 2})
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr FE::Real tol = 2.e-13;
    CarriedWallFixture fixture(material, cell_nodes);
    const auto& mesh = fixture.mesh;
    const auto& cut = fixture.cut;
    const auto& contacts = fixture.contacts;
    auto& field = fixture.field;
    const auto& source = cut.domain.request();
    const auto mapping = FE::geometry::makeCutCellGeometryMapping(mesh, 0);
    const auto physical_point = [&](const auto& xi) {
        return mapping->map_to_physical({xi[0], xi[1], xi[2]});
    };
    if (!first_interval_wet) {
        for (FE::GlobalIndex node = 0; node < 3; ++node) EXPECT_GT(field.value_at_node(node), source.isovalue);
    }

    ASSERT_EQ(contacts.fragments().size(), roots.size());
    std::vector<const interfaces::GeneratedInterfaceBoundaryIntersectionFragment*> ordered_contacts;
    for (const auto& contact : contacts.fragments()) {
        ASSERT_TRUE(contact.active());
        ASSERT_EQ(contact.vertices.size(), 1u);
        ordered_contacts.push_back(&contact);
    }
    std::sort(ordered_contacts.begin(), ordered_contacts.end(),
              [&](const auto* l, const auto* r) {
                  return physical_point(l->vertices.front())[0] < physical_point(r->vertices.front())[0];
              });
    std::set<std::uint64_t> contact_ids, wall_ids;
    for (std::size_t i = 0; i < roots.size(); ++i) {
        const auto& contact = *ordered_contacts[i];
        const auto x = physical_point(contact.vertices.front());
        EXPECT_NEAR(x[0], roots[i], tol);
        EXPECT_NEAR(x[1], 0, tol);
        EXPECT_TRUE(contact_ids.insert(contact.stable_id).second);
    }

    const auto wet = fixture.wall(Side::Negative);
    const auto dry = fixture.wall(Side::Positive);
    ASSERT_EQ(wet.fragments().size() + dry.fragments().size(), roots.size() + 1);
    std::size_t wet_index = 0, dry_index = 0;
    bool interval_wet = first_interval_wet;
    for (std::size_t i = 0; i <= roots.size(); ++i, interval_wet = !interval_wet) {
        const auto& fragments = interval_wet ? wet.fragments() : dry.fragments();
        const auto index = interval_wet ? wet_index++ : dry_index++;
        ASSERT_LT(index, fragments.size());
        const auto& fragment = fragments[index];
        EXPECT_TRUE(wall_ids.insert(fragment.stable_id).second);
        ASSERT_EQ(fragment.vertices.size(), 2u);
        EXPECT_NEAR(physical_point(fragment.vertices[0])[0], i ? roots[i - 1] : 0, tol);
        EXPECT_NEAR(physical_point(fragment.vertices[1])[0], i < roots.size() ? roots[i] : 1, tol);
        std::vector<std::uint64_t> interval_contacts, interval_sources;
        const auto expect_endpoint = [&](std::size_t endpoint, std::size_t root) {
            const auto& contact = *ordered_contacts[root];
            EXPECT_EQ(fragment.vertices[endpoint], contact.vertices.front());
            interval_contacts.push_back(contact.stable_id);
            interval_sources.push_back(contact.source_interface_stable_id);
        };
        if (i > 0) expect_endpoint(0, i - 1);
        if (i < roots.size()) expect_endpoint(1, i);
        std::sort(interval_contacts.begin(), interval_contacts.end());
        std::sort(interval_sources.begin(), interval_sources.end());
        EXPECT_EQ(fragment.source_contact_stable_ids, interval_contacts);
        EXPECT_EQ(fragment.source_interface_stable_ids, interval_sources);
    }

    // A cell scalar is optional for the explicit material trace.
    field.value_in_cell = {};
    for (const auto* phase : {&wet, &dry}) {
        const auto from_material = interfaces::buildGeneratedActiveBoundaryDomain(
            phase->request(), cut.domain, contacts, mesh, field);
        EXPECT_EQ(interfaces::compareGeneratedActiveBoundaryDomains(*phase, from_material), "");
    }
    if (!ordered_contacts.empty()) {
        interfaces::GeneratedInterfaceBoundaryIntersectionDomain incomplete(contacts.request());
        for (std::size_t i = 1; i < ordered_contacts.size(); ++i) incomplete.addFragment(*ordered_contacts[i]);
        EXPECT_THROW((void)interfaces::buildGeneratedActiveBoundaryDomain(
                         wet.request(), cut.domain, incomplete, mesh, field), std::invalid_argument);
    }

    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        cut.domain, {contacts}, {wet, dry}, mesh, {}, cut.evaluator);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    const auto measure = [&](const auto& rules) {
        FE::Real sum = 0;
        for (const auto* rule : rules) {
            EXPECT_EQ(rule->provenance.selected_implicit_quadrature_backend, "PlanarMaterial");
            const auto physical = FE::geometry::mapCutQuadratureRuleToPhysical(mesh, *rule);
            for (const auto& point : physical.points) sum += point.physical_weight;
        }
        return sum;
    };
    EXPECT_EQ(context.interfaceRulesForMarker(contacts.marker()).size(), roots.size());
    EXPECT_EQ(context.interfaceRulesForMarker(wet.marker()).size(), wet_index);
    EXPECT_EQ(context.interfaceRulesForMarker(dry.marker()).size(), dry_index);
    EXPECT_NEAR(measure(context.interfaceRulesForMarker(wet.marker())), wet_length, tol);
    EXPECT_NEAR(measure(context.interfaceRulesForMarker(dry.marker())), 1 - wet_length, tol);
    EXPECT_NEAR(measure(context.generatedVolumeRulesForMarkerAndSide(carried_marker, Side::Negative)), wet_area, tol);
    EXPECT_NEAR(measure(context.interfaceRulesForMarker(carried_marker)), free_length, tol);
}

} // namespace

TEST(GeneratedActiveBoundaryDomain, CarriedTriangleRegistersBothWallContactsAndPhaseMeasures)
{
    const auto material = wallMaterialTriangle(1, {{{.2, 0, 0}, {.4, 0, 0}, {.3, .1, 0}}}, {0, 11, 12});
    expectCarriedWallCut({&material, 1}, {.2, .4}, false, .2, .01, .2 * std::sqrt(2.));
}

TEST(GeneratedActiveBoundaryDomain, CarriedTrianglesRetainFourWallContactsAndTheShortWetInterval)
{
    const auto small = wallMaterialTriangle(1, {{{.04, 0, 0}, {.06, 0, 0}, {.05, .01, 0}}}, {0, 11, 12});
    const auto wide = wallMaterialTriangle(2, {{{.2, 0, 0}, {.4, 0, 0}, {.3, .1, 0}}}, {0, 21, 22});
    expectCarriedWallCut(std::array{small, wide}, {.04, .06, .2, .4}, false, .22, .0101, .22 * std::sqrt(2.));
}

TEST(GeneratedActiveBoundaryDomain, CarriedMaterialClassifiesUncutWallsInMixedParents)
{
    const auto enclosed = wallMaterialTriangle(1, {{{.2, .1, 0}, {.4, .1, 0}, {.3, .2, 0}}}, {10, 11, 12});
    expectCarriedWallCut({&enclosed, 1}, {}, false, 0, .01, .2 + .2 * std::sqrt(2.));
    const auto left = wallMaterialTriangle(1, {{{0, 0, 0}, {.5, 0, 0}, {0, .25, 0}}}, {0, 0, 0});
    const auto middle = wallMaterialTriangle(2, {{{.5, 0, 0}, {.75, .25, 0}, {0, .25, 0}}}, {0, 21, 0});
    const auto right = wallMaterialTriangle(3, {{{.5, 0, 0}, {1, 0, 0}, {.75, .25, 0}}}, {0, 0, 0});
    expectCarriedWallCut(std::array{left, middle, right}, {}, true, 1, .21875, .75);
}

TEST(GeneratedActiveBoundaryDomain, TouchingCarriedRegionsKeepIndependentWallIntegralsAndContacts)
{
    using Side = FE::geometry::CutIntegrationSide;
    const auto left = wallMaterialTriangle(1, {{{.125, 0, 0}, {.25, 0, 0}, {.1875, .0625, 0}}}, {0, 11, 12});
    const auto right = wallMaterialTriangle(2, {{{.25, 0, 0}, {.75, 0, 0}, {.5, .25, 0}}}, {0, 21, 22});
    const CarriedWallFixture fixture(std::array{left, right});
    ASSERT_EQ(fixture.contacts.fragments().size(), 4u);
    const auto wet = fixture.wall(Side::Negative), dry = fixture.wall(Side::Positive);
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        fixture.cut.domain, {fixture.contacts}, {wet, dry}, fixture.mesh, {}, fixture.cut.evaluator);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    std::map<std::uint64_t, std::uint64_t> receiving_regions;
    for (const auto& overlap : fixture.cut.overlaps) receiving_regions[overlap.source_region] = overlap.target_region;
    ASSERT_EQ(receiving_regions.size(), 2u);
    const auto rules = context.interfaceRulesForMarker(wet.marker());
    FE::Real sampled_left = 0, bound_left = 0;
    for (const auto* rule : rules) {
        const auto physical = FE::geometry::mapCutQuadratureRuleToPhysical(fixture.mesh, *rule);
        for (const auto& point : physical.points) {
            if (point.physical_point[0] < .25) sampled_left += point.physical_weight;
            if (rule->provenance.source_stable_id == receiving_regions.at(1)) bound_left += point.physical_weight;
        }
    }
    EXPECT_NEAR(sampled_left, .125, 1.e-14);
    EXPECT_NEAR(bound_left, .125, 1.e-14);
    ASSERT_EQ(wet.fragments().size(), 2u);
    ASSERT_EQ(dry.fragments().size(), 2u);
    std::map<std::uint64_t, std::uint64_t> contact_id, surface_id;
    for (const auto& c : fixture.contacts.fragments()) {
        for (std::size_t i = 0; i < fixture.cut.domain.fragments().size(); ++i) {
            if (c.source_interface_stable_id == fixture.cut.domain.fragments()[i].stable_id) {
                const auto tag = fixture.cut.interface_edges[i];
                contact_id[tag] = c.stable_id;
                surface_id[tag] = c.source_interface_stable_id;
            }
        }
    }
    ASSERT_EQ(contact_id.size(), 4u);
    const auto expect_sources = [&](const auto& fragment, std::initializer_list<std::uint64_t> tags) {
        std::vector<std::uint64_t> contacts, surfaces;
        for (const auto tag : tags) {
            contacts.push_back(contact_id.at(tag));
            surfaces.push_back(surface_id.at(tag));
        }
        std::sort(contacts.begin(), contacts.end());
        std::sort(surfaces.begin(), surfaces.end());
        EXPECT_EQ(fragment.source_contact_stable_ids, contacts);
        EXPECT_EQ(fragment.source_interface_stable_ids, surfaces);
    };
    expect_sources(wet.fragments()[0], {11, 12});
    expect_sources(wet.fragments()[1], {21, 22});
    expect_sources(dry.fragments()[0], {12});
    expect_sources(dry.fragments()[1], {21});
}

TEST(GeneratedActiveBoundaryDomain, CarriedWallRejectsAContactProjectedFromAnInteriorVertex)
{
    using Side = FE::geometry::CutIntegrationSide;
    const auto material = wallMaterialTriangle(1, {{{.2, 0, 0}, {.4, 0, 0}, {.3, .1, 0}}}, {0, 11, 12});
    const CarriedWallFixture fixture({&material, 1});
    auto inconsistent = fixture.contacts;
    ASSERT_EQ(inconsistent.fragments().size(), 2u);
    auto spurious = inconsistent.fragments().front();
    spurious.vertices = {{{.3, .1, 0}}};
    spurious.quadrature_points.front().point = spurious.vertices.front();
    spurious.quadrature_points.front().parent_coordinate = spurious.vertices.front();
    spurious.stable_id = 0;
    spurious.local_fragment_index = FE::INVALID_LOCAL_INDEX;
    inconsistent.addFragment(std::move(spurious));
    auto req = carriedWallRequest<interfaces::GeneratedActiveBoundaryRequest>(fixture.cut.domain.request());
    req.side = Side::Negative;
    EXPECT_THROW((void)interfaces::buildGeneratedActiveBoundaryDomain(
                     req, fixture.cut.domain, inconsistent, fixture.mesh, fixture.field), std::invalid_argument);
}

TEST(GeneratedActiveBoundaryDomain, DryRegionsMeetingAtOneWallPointKeepTheirOwnVolumeBindings)
{
    using Side = FE::geometry::CutIntegrationSide;
    const auto material = wallMaterialTriangle(1, {{{.25, 0, 0}, {.75, .25, 0}, {0, .75, 0}}}, {10, 11, 12});
    const CarriedWallFixture fixture({&material, 1});
    ASSERT_EQ(fixture.contacts.fragments().size(), 2u);
    const auto wet = fixture.wall(Side::Negative), dry = fixture.wall(Side::Positive);
    ASSERT_TRUE(wet.empty());
    ASSERT_EQ(dry.fragments().size(), 2u);
    std::map<std::uint64_t, std::uint64_t> dry_region_contact;
    std::uint64_t left_region = 0;
    for (const auto& contact : fixture.contacts.fragments()) {
        const auto& surfaces = fixture.cut.domain.fragments();
        const auto source = std::find_if(surfaces.begin(), surfaces.end(), [&](const auto& f) {
            return f.stable_id == contact.source_interface_stable_id;
        });
        ASSERT_NE(source, surfaces.end());
        ASSERT_TRUE(source->volume_incidence);
        dry_region_contact[source->volume_incidence->positive] = contact.stable_id;
        // Free edge 12 goes from the left side of the triangle to its bottom tip.
        if (fixture.cut.interface_edges[static_cast<std::size_t>(source - surfaces.begin())] == 12)
            left_region = source->volume_incidence->positive;
    }
    ASSERT_NE(left_region, 0u);
    ASSERT_EQ(dry_region_contact.size(), 2u);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(interfaces::buildLevelSetGeometrySnapshot(
        fixture.cut.domain, {fixture.contacts}, {wet, dry}, fixture.mesh, {}, fixture.cut.evaluator));
    FE::Real left_integral = 0;
    for (const auto* rule : context.interfaceRulesForMarker(dry.marker())) {
        const auto id = rule->provenance.source_stable_id;
        ASSERT_TRUE(dry_region_contact.contains(id));
        const auto& intervals = dry.fragments();
        const auto interval = std::find_if(intervals.begin(), intervals.end(), [&](const auto& f) {
            return f.stable_id == rule->provenance.cut_topology_revision;
        });
        ASSERT_NE(interval, intervals.end());
        EXPECT_EQ(interval->source_contact_stable_ids, std::vector<std::uint64_t>{dry_region_contact.at(id)});
        if (id == left_region) left_integral += FE::geometry::physicalCutQuadratureMeasure(fixture.mesh, *rule);
    }
    EXPECT_DOUBLE_EQ(left_integral, .25);
}

TEST(GeneratedActiveBoundaryDomain, SubtoleranceCarriedWallGapPublishesNoContacts)
{
    const FE::Real gap = std::ldexp(FE::Real{1}, -44);
    const auto material = wallMaterialTriangle(1, {{{.25, gap, 0}, {.375, .125, 0}, {.125, .125, 0}}},
                                              {10, 11, 12});
    expectCarriedWallCut({&material, 1}, {}, false, 0, .125 * (.125 - gap),
                         .25 + 2 * std::hypot(.125, .125 - gap));
}

TEST(GeneratedActiveBoundaryDomain, RoundedDiagonalEndpointsDoNotWetTheCarriedWall)
{
    using Side = FE::geometry::CutIntegrationSide;
    const auto material = wallMaterialTriangle(1, {{{.75, std::nextafter(.25, 0.), 0},
                                                     {.875, std::nextafter(.125, 0.), 0}, {.75, .125, 0}}},
                                              {10, 11, 12});
    const CarriedWallFixture fixture({&material, 1}, {0, 1, 2}, 0);
    EXPECT_EQ(fixture.contacts.summary().active_fragment_count, 0u);
    const auto wet = fixture.wall(Side::Negative), dry = fixture.wall(Side::Positive);
    EXPECT_TRUE(wet.empty());
    ASSERT_EQ(dry.fragments().size(), 1u);
    EXPECT_TRUE(dry.fragments().front().source_contact_stable_ids.empty());
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        fixture.cut.domain, {fixture.contacts}, {wet, dry}, fixture.mesh, {}, fixture.cut.evaluator);
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    EXPECT_TRUE(context.interfaceRulesForMarker(wet.marker()).empty());
    const auto rules = context.interfaceRulesForMarker(dry.marker());
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_NEAR(FE::geometry::physicalCutQuadratureMeasure(fixture.mesh, *rules[0]), std::sqrt(2.), 1.e-14);
}

TEST(GeneratedActiveBoundaryDomain, CarriedFullParentClassifiesTheEntireWall)
{
    expectCarriedWallCut({}, {}, false, 0, 0, 0);
    const auto full = wallMaterialTriangle(1, {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, {0, 0, 0});
    expectCarriedWallCut({&full, 1}, {}, true, 1, .5, 0);
}

TEST(GeneratedActiveBoundaryDomain, CarriedWallRegionsAndContactsAreIndependentOfTheWorkerCount)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr svmp::index_t cells = 80;
    auto base = std::make_shared<svmp::MeshBase>();
    std::vector<svmp::real_t> coordinates;
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<interfaces::PlanarMaterialTriangle> material;
    const auto gap = std::ldexp(FE::Real{1}, -44);
    for (svmp::index_t cell = 0; cell < cells; ++cell) {
        const auto x = FE::Real{2} * cell;
        coordinates.insert(coordinates.end(), {x, 0, x + 1, 0, x, 1});
        nodes.insert(nodes.end(), {3 * cell, 3 * cell + 1, 3 * cell + 2});
        offsets.push_back(static_cast<svmp::offset_t>(nodes.size()));
        const auto add = [&](interfaces::PlanarMaterialTriangle triangle) {
            triangle.source_parent_global_id = cell;
            for (auto& p : triangle.departure) p[0] += x;
            triangle.arrival = triangle.departure;
            material.push_back(std::move(triangle));
        };
        if (cell % 2 == 0) {
            add(wallMaterialTriangle(1, {{{.125, 0, 0}, {.25, 0, 0}, {.1875, .0625, 0}}}, {0, 11, 12}));
            add(wallMaterialTriangle(2, {{{.25, 0, 0}, {.75, 0, 0}, {.5, .25, 0}}}, {0, 21, 22}));
        } else {
            add(wallMaterialTriangle(1, {{{.25, gap, 0}, {.375, .125, 0}, {.125, .125, 0}}}, {10, 11, 12}));
        }
    }
    base->build_from_arrays(2, coordinates, offsets, nodes,
                            std::vector<svmp::CellShape>(cells, {svmp::CellFamily::Triangle, 3, 1}));
    base->finalize();
    for (svmp::index_t f = 0; f < static_cast<svmp::index_t>(base->n_faces()); ++f) {
        const auto v = base->face_vertices(f);
        if (v[0] % 3 != 2 && v[1] % 3 != 2) base->set_boundary_label(f, carried_wall);
    }
    const auto native = svmp::create_mesh(std::move(base));
    const FE::assembly::MeshAccess mesh(*native);
    const auto cut = interfaces::buildPlanarMaterialCut(carriedCutRequest(), mesh, material);
    const auto contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        carriedWallRequest<interfaces::GeneratedInterfaceBoundaryIntersectionRequest>(cut.domain.request()),
        cut.domain, mesh);
    ASSERT_EQ(contacts.summary().active_fragment_count, 160u);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [&](FE::GlobalIndex node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Triangle3, static_cast<std::size_t>(node % 3));
        return cut.evaluator.value(node / 3, {xi[0], xi[1], 0}, {});
    };
    auto req = carriedWallRequest<interfaces::GeneratedActiveBoundaryRequest>(cut.domain.request());
    for (auto side : {Side::Negative, Side::Positive}) {
        req.side = side;
        const auto serial = interfaces::buildGeneratedActiveBoundaryDomain(req, cut.domain, contacts, mesh, field, 1);
        const auto parallel = interfaces::buildGeneratedActiveBoundaryDomain(req, cut.domain, contacts, mesh, field, 4);
        EXPECT_EQ(interfaces::compareGeneratedActiveBoundaryDomains(serial, parallel), "");
        EXPECT_EQ(parallel.fragments().size(), side == Side::Negative ? 80u : 120u);
    }
}

TEST(GeneratedActiveBoundaryDomain, CarriedTriangleWallTraceIsIndependentOfTheLocalEdge)
{
    for (const auto& nodes : {std::vector<svmp::index_t>{2, 0, 1}, {1, 2, 0}}) {
        auto material = wallMaterialTriangle(1, {{{.125, 0, 0}, {.25, 0, 0}, {.1875, .0625, 0}}}, {0, 11, 12});
        for (auto& xi : material.source_coordinates) {
            const std::array barycentric{1 - xi[0] - xi[1], xi[0], xi[1]};
            xi = {barycentric[static_cast<std::size_t>(nodes[1])],
                  barycentric[static_cast<std::size_t>(nodes[2])], 0};
        }
        expectCarriedWallCut({&material, 1}, {.125, .25}, false, .125, .00390625, .125 * std::sqrt(2.), nodes);
    }
}
#endif

TEST(GeneratedActiveBoundaryDomain, DisjointIntervalsKeepTheirIdentityAcrossFacesAndThreads)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int marker = 176;
    constexpr int wall = 30;
    const SingleQuadBoundaryMesh single(wall);
    const auto source = quadraticWallSource(marker);
    const auto contact_request = contactRequest(marker, wall);
    const auto contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(contact_request, source, single);
    // The strip visits cell zero last. Its split face runs on a worker in
    // the four-thread build and follows 81 other faces in the output.
    constexpr FE::MeshIndex face_count = 82;
    const QuadStripBoundaryMesh strip(face_count, wall);
    auto strip_source = source;
    for (FE::MeshIndex cell = 1; cell < face_count; ++cell) {
        auto full = stripFullCellRegion(cell, Side::Negative, "None");
        full.implicit_quadrature_backend = source.request().implicit_quadrature_backend;
        full.min_level_set_value = full.max_level_set_value = quadraticWallValue(1.0);
        strip_source.addVolumeRegion(std::move(full));
    }
    const auto strip_contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        contact_request, strip_source, strip);
    for (const auto side : {Side::Negative, Side::Positive}) {
        const auto request = activeRequest(marker, wall, side);
        const auto isolated = interfaces::buildGeneratedActiveBoundaryDomain(
            request, source, contacts, single, quadraticWallField(single));
        const auto strip_field = quadraticWallField(strip);
        const auto serial = interfaces::buildGeneratedActiveBoundaryDomain(
            request, strip_source, strip_contacts, strip, strip_field, 1);
        const auto parallel = interfaces::buildGeneratedActiveBoundaryDomain(
            request, strip_source, strip_contacts, strip, strip_field, 4);
        EXPECT_EQ(interfaces::compareGeneratedActiveBoundaryDomains(serial, parallel), "");
        std::vector<std::uint64_t> isolated_ids, strip_ids;
        for (const auto& f : isolated.fragments()) isolated_ids.push_back(f.stable_id);
        for (const auto& f : parallel.fragments()) {
            if (f.parent_cell == 0) strip_ids.push_back(f.stable_id);
        }
        EXPECT_EQ(strip_ids, isolated_ids);
    }
}

TEST(GeneratedActiveBoundaryDomain, DisjointIntervalsRequireEveryAuthoritativeContact)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int marker = 177;
    constexpr int wall = 31;
    const SingleQuadBoundaryMesh mesh(wall);
    const auto source = quadraticWallSource(marker);
    const auto contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        contactRequest(marker, wall), source, mesh);
    ASSERT_EQ(contacts.summary().active_fragment_count, 2u);
    for (const auto& contact : contacts.fragments()) {
        if (!contact.active()) continue;
        interfaces::GeneratedInterfaceBoundaryIntersectionDomain incomplete(contacts.request());
        incomplete.addFragment(contact);
        EXPECT_THROW((void)interfaces::buildGeneratedActiveBoundaryDomain(
                         activeRequest(marker, wall, Side::Negative), source, incomplete, mesh, quadraticWallField(mesh)),
                     std::invalid_argument);
    }
}

TEST(GeneratedActiveBoundaryDomain,
     RejectsUnimplementedHighOrderImplicitBoundaryRestriction)
{
    constexpr int interface_marker = 105;
    constexpr int wall_marker = 11;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    auto source_request = interfaceRequest(interface_marker);
    source_request.implicit_geometry_mode = "HighOrderImplicit";
    source_request.implicit_quadrature_backend = "SayeHyperrectangle";
    interfaces::LevelSetInterfaceDomain interface_domain(
        std::move(source_request));
    const auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex) { return FE::Real{1.0}; };
    EXPECT_THROW(
        interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            field),
        std::invalid_argument);
}

TEST(GeneratedActiveBoundaryDomain,
     WetFractionSweepIntegratesBoundaryPolynomialsForBothPhases)
{
    constexpr int wall_marker = 12;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    const std::array<FE::Real, 8> fractions{{
        1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 0.25, 0.49, 1.0}};
    int marker = 200;
    for (const FE::Real fraction : fractions) {
        const FE::Real root = -1.0 + 2.0 * fraction;
        auto interface_domain = verticalInterfaceAtX(marker, root);
        auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(marker, wall_marker),
                interface_domain,
                mesh);
        const std::array<FE::Real, 4> values{{
            -fraction,
            1.0 - fraction,
            1.0 - fraction,
            -fraction}};
        interfaces::GeneratedActiveBoundaryScalarField field;
        field.value_at_node = [&values](FE::GlobalIndex node) {
            return values.at(static_cast<std::size_t>(node));
        };
        const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Negative),
            interface_domain,
            contact_domain,
            mesh,
            field);
        const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            field);
        const auto negative_rules = negative.boundaryQuadratureRules();
        ASSERT_EQ(negative_rules.size(), 1u);
        const auto& rule = negative_rules.front();
        FE::Real constant_moment = 0.0;
        FE::Real linear_moment = 0.0;
        FE::Real quadratic_moment = 0.0;
        for (const auto& point : rule.points) {
            constant_moment += point.weight;
            linear_moment += point.weight * point.parent_coordinate[0];
            quadratic_moment += point.weight * point.parent_coordinate[0] *
                                point.parent_coordinate[0];
        }
        const FE::Real a = -1.0;
        const FE::Real b = root;
        EXPECT_NEAR(constant_moment, b - a, 2.0e-13);
        EXPECT_NEAR(linear_moment,
                    (b * b - a * a) / 2.0,
                    2.0e-13);
        EXPECT_NEAR(quadratic_moment,
                    (b * b * b - a * a * a) / 3.0,
                    2.0e-13);
        EXPECT_NEAR(negative.summary().measure,
                    2.0 * fraction,
                    2.0e-13);
        EXPECT_NEAR(positive.summary().measure,
                    2.0 * (1.0 - fraction),
                    2.0e-13);
        const auto partition =
            interfaces::validateGeneratedActiveBoundaryPartition(
                negative,
                positive,
                interface_domain,
                contact_domain,
                mesh);
        EXPECT_NEAR(partition.max_partition_error, 0.0, 2.0e-13);
        ++marker;
    }
}

TEST(GeneratedActiveBoundaryDomain,
     CurvedQuadraticParentUsesPointwisePhysicalBoundaryMapping)
{
    constexpr int interface_marker = 260;
    constexpr int wall_marker = 19;
    std::vector<std::array<FE::Real, 3>> coordinates;
    coordinates.reserve(9u);
    for (std::size_t node = 0u; node < 9u; ++node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Quad9, node);
        const FE::Real x = xi[0];
        const FE::Real y = xi[1] + FE::Real{0.1} *
                                      (FE::Real{1.0} - x * x) *
                                      (FE::Real{1.0} - xi[1]);
        coordinates.push_back({{x, y, 0.0}});
    }
    const SingleQuadBoundaryMesh mesh(
        wall_marker,
        /*rank=*/0,
        /*size=*/1,
        /*owner_rank=*/0,
        /*owned=*/true,
        FE::ElementType::Quad9,
        std::move(coordinates));
    auto interface_domain = verticalInterfaceWithVolumes(interface_marker);
    auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);

    std::array<FE::Real, 9> values{};
    for (std::size_t node = 0u; node < values.size(); ++node) {
        values[node] = FE::basis::ReferenceNodeLayout::get_node_coords(
                           FE::ElementType::Quad9, node)[0];
    }
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [&values](FE::GlobalIndex node) {
        return values.at(static_cast<std::size_t>(node));
    };
    auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Negative),
        interface_domain,
        contact_domain,
        mesh,
        field);
    auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Positive),
        interface_domain,
        contact_domain,
        mesh,
        field);
    EXPECT_NO_THROW(interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, interface_domain, contact_domain, mesh));

    auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(interface_domain),
        {std::move(contact_domain)},
        {std::move(negative), std::move(positive)},
        mesh,
        {},
        verticalScalar(),
        "curved_quadratic_boundary");
    const auto wet_rules = snapshot->retainedRules(
        interfaces::LevelSetGeometryRuleRole::NegativeExteriorBoundary);
    ASSERT_EQ(wet_rules.size(), 1u);
    const FE::Real expected_arc =
        FE::Real{0.5} *
        (std::sqrt(FE::Real{1.16}) +
         std::asinh(FE::Real{0.4}) / FE::Real{0.4});
    EXPECT_GT(wet_rules.front()->physical_rule.physical_measure,
              wet_rules.front()->reference_rule.measure);
    EXPECT_NEAR(wet_rules.front()->physical_rule.physical_measure,
                expected_arc,
                5.0e-5);
    EXPECT_NEAR(snapshot->ledger().maximum_boundary_partition_error,
                0.0,
                1.0e-12);
}

TEST(FreeSurfaceGeometrySnapshot,
     CurvedQ2AndQ3ConstantOneAssemblyMatchesRetainedPhysicalVolume)
{
    struct Scenario {
        int order;
        FE::ElementType element_type;
        int interface_marker;
        const char* property_name;
    };
    const std::array<Scenario, 2> scenarios{{
        {2,
         FE::ElementType::Quad9,
         273,
         "curved_q2_snapshot_constant_one_assembly_error"},
        {3,
         FE::ElementType::Quad4,
         274,
         "curved_q3_snapshot_constant_one_assembly_error"},
    }};

    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(scenario.order);
        auto coordinates = curvedQuadCoordinates(scenario.order);
        ASSERT_EQ(coordinates.size(),
                  static_cast<std::size_t>(
                      (scenario.order + 1) * (scenario.order + 1)));
        const SingleQuadBoundaryMesh mesh(
            /*marker=*/7,
            /*rank=*/0,
            /*size=*/1,
            /*owner_rank=*/0,
            /*owned=*/true,
            scenario.element_type,
            std::move(coordinates),
            /*expose_opposite_face=*/false,
            scenario.order);
        const auto snapshot =
            interfaces::buildLevelSetGeometrySnapshot(
                verticalHalfCutWithQuadrature(
                    scenario.interface_marker,
                    scenario.element_type,
                    scenario.order),
                {},
                {},
                mesh,
                snapshotPolicyWithoutBoundary(),
                verticalScalar(),
                scenario.order == 2 ? "curved_q2_constant_one"
                                    : "curved_q3_constant_one");
        ASSERT_NE(snapshot, nullptr);

        const auto retained = snapshot->retainedRules(
            interfaces::LevelSetGeometryRuleRole::NegativeVolume);
        ASSERT_EQ(retained.size(), 1u);
        ASSERT_NE(retained.front(), nullptr);
        const FE::Real rule_measure =
            retained.front()->physical_rule.physical_measure;
        const FE::Real ledger_measure =
            snapshot->ledger().owned_retained_negative_physical_volume;
        EXPECT_NEAR(ledger_measure, rule_measure, 2.0e-14);
        EXPECT_GT(std::abs(rule_measure - FE::Real{4.0}), FE::Real{0.1});

        FE::assembly::CutIntegrationContext context;
        context.addLevelSetGeometrySnapshot(
            snapshot, FE::geometry::CutIntegrationSide::Negative);
        EXPECT_TRUE(context.hasLevelSetGeometrySnapshotForMarker(
            scenario.interface_marker));

        FE::spaces::H1Space space(scenario.element_type, scenario.order);
        auto dof_map = singleCellDofMap(space.dofs_per_element());
        FE::assembly::StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.initialize();
        FE::assembly::DenseVectorView assembled(
            static_cast<FE::GlobalIndex>(space.dofs_per_element()));
        assembled.zero();
        ConstantOneCutVolumeKernel kernel;
        const auto result = assembler.assembleCutVolumes(
            mesh,
            context,
            scenario.interface_marker,
            FE::geometry::CutIntegrationSide::Negative,
            space,
            space,
            kernel,
            /*matrix_view=*/nullptr,
            &assembled,
            /*assemble_matrix=*/false,
            /*assemble_vector=*/true);
        ASSERT_TRUE(result.success) << result.error_message;
        ASSERT_EQ(result.elements_assembled, FE::GlobalIndex{1});
        const FE::Real assembled_measure = std::accumulate(
            assembled.data().begin(), assembled.data().end(), FE::Real{0.0});
        const FE::Real error = std::abs(assembled_measure - rule_measure);
        EXPECT_NEAR(assembled_measure, rule_measure, 2.0e-13);
        EXPECT_NEAR(assembled_measure, ledger_measure, 2.0e-13);
        RecordProperty(scenario.property_name,
                       ::testing::PrintToString(error));
    }
}

TEST(FreeSurfaceGeometrySnapshot,
     OwnsOneRevisionAndPointwisePhysicalMappingForEveryRuleFamily)
{
    constexpr int interface_marker = 104;
    constexpr int wall_marker = 10;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    const auto snapshot = verticalCutSnapshot(mesh, interface_marker, wall_marker);

    ASSERT_TRUE(snapshot);
    EXPECT_TRUE(snapshot->revision().complete());
    EXPECT_EQ(snapshot->revision().source_value_revision, 9u);
    EXPECT_EQ(snapshot->ledger().rule_count, 6u);
    EXPECT_EQ(snapshot->ledger().retained_rule_count, 6u);
    EXPECT_EQ(snapshot->ledger().certified_rule_count,
              snapshot->ledger().rule_count);
    EXPECT_EQ(snapshot->ledger().parent_cell_moment_certificate_count +
                  snapshot->ledger().centroid_moment_certificate_count +
                  snapshot->ledger()
                      .piecewise_affine_moment_certificate_count +
                  snapshot->ledger()
                      .backend_reference_moment_certificate_count +
                  snapshot->ledger()
                      .stored_generated_moment_certificate_count,
              snapshot->ledger().rule_count);
    EXPECT_EQ(snapshot->ledger().stored_generated_moment_certificate_count,
              0u);
    EXPECT_GT(snapshot->ledger().validated_rule_polynomial_moment_count,
              snapshot->ledger().rule_count);
    EXPECT_LE(snapshot->ledger().maximum_polynomial_moment_scaled_error,
              1.0);
    EXPECT_EQ(snapshot->ledger().global_owned_rule_count,
              snapshot->ledger().owned_rule_count);
    EXPECT_EQ(snapshot->ledger().orphan_contact_fragment_count, 0u);
    EXPECT_NEAR(snapshot->ledger().retained_negative_reference_volume,
                2.0,
                1.0e-14);
    EXPECT_NEAR(snapshot->ledger().retained_positive_reference_volume,
                2.0,
                1.0e-14);
    EXPECT_NEAR(snapshot->ledger().retained_negative_physical_volume,
                0.5,
                1.0e-14);
    EXPECT_NEAR(snapshot->ledger().retained_positive_physical_volume,
                0.5,
                1.0e-14);
    EXPECT_NEAR(
        snapshot->ledger().owned_retained_negative_physical_volume,
        snapshot->ledger().retained_negative_physical_volume,
        1.0e-14);
    EXPECT_NEAR(
        snapshot->ledger().owned_retained_positive_physical_volume,
        snapshot->ledger().retained_positive_physical_volume,
        1.0e-14);
    EXPECT_NEAR(snapshot->ledger().maximum_volume_partition_error,
                0.0,
                1.0e-14);
    EXPECT_NEAR(snapshot->ledger().maximum_boundary_partition_error,
                0.0,
                1.0e-14);

    FE::Real expected_negative_wall_area{0.0};
    FE::Real expected_contact_measure{0.0};
    std::map<std::uint64_t, std::int64_t> surface_component_by_source;
    for (const auto& record : snapshot->rules()) {
        if (record.role == interfaces::LevelSetGeometryRuleRole::Interface) {
            ASSERT_EQ(record.source_fragment_stable_ids.size(), 1u);
            surface_component_by_source.emplace(
                record.source_fragment_stable_ids.front(),
                record.component_id);
        }
    }
    for (const auto& record : snapshot->rules()) {
        EXPECT_GE(record.component_id, 0);
        EXPECT_EQ(record.moment_certificate.polynomial_order,
                  record.reference_rule.exact_polynomial_order);
        EXPECT_EQ(record.moment_certificate.ambient_dimension,
                  mesh.dimension());
        EXPECT_FALSE(record.moment_certificate.moments.empty());
        EXPECT_EQ(record.reference_rule.provenance
                      .level_set_snapshot_revision_key,
                  snapshot->revision().snapshot_revision_key);
        EXPECT_EQ(record.physical_rule.level_set_snapshot_revision_key,
                  snapshot->revision().snapshot_revision_key);
        ASSERT_EQ(record.reference_rule.points.size(),
                  record.physical_rule.points.size());
        EXPECT_GT(record.physical_rule.physical_measure, 0.0);
        if (record.locally_owned &&
            record.retention ==
                interfaces::LevelSetGeometryRetention::Retained) {
            if (record.role == interfaces::LevelSetGeometryRuleRole::
                                   NegativeExteriorBoundary) {
                EXPECT_EQ(record.physical_boundary_marker, 10);
                expected_negative_wall_area +=
                    record.physical_rule.physical_measure;
            } else if (record.role ==
                       interfaces::LevelSetGeometryRuleRole::Contact) {
                EXPECT_EQ(record.physical_boundary_marker, 10);
                ASSERT_EQ(record.source_fragment_stable_ids.size(), 1u);
                const auto source = surface_component_by_source.find(
                    record.source_fragment_stable_ids.front());
                ASSERT_NE(source, surface_component_by_source.end());
                EXPECT_EQ(record.component_id, source->second);
                expected_contact_measure +=
                    record.physical_rule.physical_measure;
            } else if (record.role == interfaces::LevelSetGeometryRuleRole::
                                          PositiveExteriorBoundary) {
                EXPECT_EQ(record.physical_boundary_marker, 10);
            } else {
                EXPECT_EQ(record.physical_boundary_marker, -1);
            }
        }
        for (const auto& point : record.physical_rule.points) {
            EXPECT_GT(point.physical_weight, 0.0);
            EXPECT_GT(point.absolute_jacobian_determinant, 0.0);
        }
    }

    EXPECT_NEAR(expected_negative_wall_area, 0.5, 1.0e-14);
    EXPECT_NEAR(expected_contact_measure, 1.0, 1.0e-14);

    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    EXPECT_EQ(context.levelSetGeometrySnapshots().size(), 1u);
    const auto* interface_publication =
        context
            .findGeneratedLevelSetInterfacePublicationProvenance(
                interface_marker);
    ASSERT_NE(interface_publication, nullptr);
    EXPECT_EQ(
        interface_publication
            ->publication_domain_id,
        snapshot->revision().domain_id);
    for (const auto& contact :
         snapshot->contactDomains()) {
        const auto* contact_publication =
            context
                .findGeneratedInterfaceBoundaryPublicationProvenance(
                    contact.marker());
        ASSERT_NE(contact_publication, nullptr);
        EXPECT_EQ(
            contact_publication
                ->request
                .generated_domain_id,
            contact.request().generated_domain_id);
    }
    EXPECT_EQ(context.levelSetGeometrySnapshotRevisionForMarker(
                  interface_marker),
              snapshot->revision().snapshot_revision_key);
    EXPECT_NO_THROW(
        context.assertLevelSetGeometrySnapshotCurrentForMarker(
            interface_marker));
    for (const auto& rule : context.volumeRules()) {
        EXPECT_EQ(rule.provenance.level_set_snapshot_revision_key,
                  snapshot->revision().snapshot_revision_key);
    }
    for (const auto& rule : context.interfaceRules()) {
        EXPECT_EQ(rule.provenance.level_set_snapshot_revision_key,
                  snapshot->revision().snapshot_revision_key);
    }
    for (const auto& metadata : context.metadata()) {
        EXPECT_EQ(metadata.level_set_snapshot_revision_key,
                  snapshot->revision().snapshot_revision_key);
    }
    for (const auto& binding : context.bindings()) {
        EXPECT_EQ(binding.marker, interface_marker);
        EXPECT_EQ(binding.level_set_snapshot_revision_key,
                  snapshot->revision().snapshot_revision_key);
    }
    for (const auto& active : snapshot->activeBoundaryDomains()) {
        EXPECT_EQ(context.levelSetGeometrySnapshotRevisionForMarker(
                      active.marker()),
                  snapshot->revision().snapshot_revision_key);
        EXPECT_NO_THROW(
            context.assertLevelSetGeometrySnapshotCurrentForMarker(
                active.marker()));
    }
    const auto revision_before_duplicate_domain =
        context.contentRevision();
    EXPECT_THROW(
        context.addGeneratedInterfaceDomain(
            snapshot->interfaceDomain()),
        std::invalid_argument);
    EXPECT_EQ(context.contentRevision(),
              revision_before_duplicate_domain);
    EXPECT_NO_THROW(
        context.assertLevelSetGeometrySnapshotCurrentForMarker(
            interface_marker));
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsDuplicateClosedSnapshotImportWithoutMutation)
{
    constexpr int interface_marker = 125;
    const SingleQuadBoundaryMesh mesh;
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(interface_marker),
        {},
        {},
        mesh,
        {},
        verticalScalar(),
        "duplicate_closed_snapshot_import");
    ASSERT_NE(snapshot, nullptr);

    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    const auto volume_rule_count = context.volumeRules().size();
    const auto interface_rule_count = context.interfaceRules().size();
    const auto metadata_count = context.metadata().size();
    const auto binding_count = context.bindings().size();
    const auto snapshot_count = context.levelSetGeometrySnapshots().size();
    const auto content_revision = context.contentRevision();

    EXPECT_THROW(
        context.addLevelSetGeometrySnapshot(snapshot),
        std::invalid_argument);
    EXPECT_EQ(context.volumeRules().size(), volume_rule_count);
    EXPECT_EQ(context.interfaceRules().size(), interface_rule_count);
    EXPECT_EQ(context.metadata().size(), metadata_count);
    EXPECT_EQ(context.bindings().size(), binding_count);
    EXPECT_EQ(context.levelSetGeometrySnapshots().size(), snapshot_count);
    EXPECT_EQ(context.contentRevision(), content_revision);
    EXPECT_NO_THROW(
        context.assertAllLevelSetGeometrySnapshotsCurrent());
    RecordProperty("duplicate_snapshot_import_rejection_count", 1);
}

TEST(FreeSurfaceGeometrySnapshot,
     CurrencyChecksAreMemoizedPerContentChangeAndStayFailClosed)
{
    constexpr int interface_marker = 131;
    const SingleQuadBoundaryMesh mesh;
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(interface_marker),
        {},
        {},
        mesh,
        {},
        verticalScalar(),
        "snapshot_currency_memo");
    ASSERT_NE(snapshot, nullptr);

    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    const auto expect_current =
        [interface_marker](const FE::assembly::CutIntegrationContext& ctx) {
            EXPECT_NO_THROW(ctx.assertAllLevelSetGeometrySnapshotsCurrent());
            EXPECT_NO_THROW(
                ctx.assertLevelSetGeometrySnapshotCurrentForMarker(
                    interface_marker));
            EXPECT_NO_THROW(
                ctx.assertGeneratedInterfaceRulesCurrentForMarker(
                    interface_marker));
            EXPECT_NO_THROW(
                ctx.assertGeneratedVolumeRulesCurrentForMarkerAndSide(
                    interface_marker,
                    FE::geometry::CutIntegrationSide::Negative));
        };
    const auto expect_stale_source =
        [interface_marker](const FE::assembly::CutIntegrationContext& ctx) {
            const std::string expected =
                "level-set geometry snapshot revision does not match the "
                "current source value revision";
            const auto message_of = [](const auto& check) {
                try {
                    check();
                } catch (const std::invalid_argument& error) {
                    return std::string(error.what());
                }
                return std::string("no exception");
            };
            EXPECT_EQ(message_of([&] {
                          ctx.assertAllLevelSetGeometrySnapshotsCurrent();
                      }),
                      expected);
            EXPECT_EQ(message_of([&] {
                          ctx.assertLevelSetGeometrySnapshotCurrentForMarker(
                              interface_marker);
                      }),
                      expected);
            EXPECT_EQ(message_of([&] {
                          ctx.assertGeneratedInterfaceRulesCurrentForMarker(
                              interface_marker);
                      }),
                      expected);
            EXPECT_EQ(message_of([&] {
                          ctx.assertGeneratedVolumeRulesCurrentForMarkerAndSide(
                              interface_marker,
                              FE::geometry::CutIntegrationSide::Negative);
                      }),
                      expected);
        };

    // Repeated checks of an unchanged context pass (the later calls are
    // served from the memo).
    expect_current(context);
    expect_current(context);
    const FE::assembly::CutIntegrationContext copy = context;
    expect_current(copy);

    // A content change after the checks passed must invalidate every memo
    // entry, and the defect must keep throwing on repeated calls.
    const auto source_revision = snapshot->revision().source_value_revision;
    ASSERT_NE(source_revision, 0u);
    context.setExpectedGeneratedSourceValueRevision(
        interface_marker, source_revision + 1u);
    expect_stale_source(context);
    expect_stale_source(context);
    expect_current(copy);

    // Restoring the consistent revision makes the context current again.
    context.setExpectedGeneratedSourceValueRevision(
        interface_marker, source_revision);
    expect_current(context);

    // A failed mutation that is rolled back leaves the context current.
    EXPECT_THROW(context.addLevelSetGeometrySnapshot(snapshot),
                 std::invalid_argument);
    expect_current(context);

    // Assigning a stale context over a validated one must not reuse the
    // validated state of the assignee.
    FE::assembly::CutIntegrationContext assigned = copy;
    expect_current(assigned);
    FE::assembly::CutIntegrationContext stale = copy;
    stale.setExpectedGeneratedSourceValueRevision(
        interface_marker, source_revision + 2u);
    assigned = stale;
    expect_stale_source(assigned);
}

TEST(FreeSurfaceGeometrySnapshot,
     CompletedSnapshotPublicationRejectsDirectVolumeExtension)
{
    constexpr int interface_marker = 278;
    const SingleQuadBoundaryMesh mesh;
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(interface_marker),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        verticalScalar(),
        "completed_snapshot_direct_volume_extension");
    ASSERT_NE(snapshot, nullptr);

    FE::assembly::CutIntegrationContext context;
    ASSERT_NO_THROW(context.addLevelSetGeometrySnapshot(snapshot));
    ASSERT_TRUE(
        context.hasGeneratedLevelSetInterfaceMarker(interface_marker));
    ASSERT_FALSE(context.volumeRules().empty());
    ASSERT_EQ(context.metadata().size(), context.volumeRules().size());
    EXPECT_NO_THROW(
        context.assertAllLevelSetGeometrySnapshotsCurrent());

    const auto stored_rule = context.volumeRules().front();
    const auto stored_metadata = context.metadata().front();
    const auto content_revision = context.contentRevision();
    const auto volume_rule_count = context.volumeRules().size();
    const auto metadata_count = context.metadata().size();
    const auto binding_count = context.bindings().size();
    const auto volume_markers = context.generatedVolumeMarkers();
    const auto snapshot_revision =
        snapshot->revision().snapshot_revision_key;
    ASSERT_NE(snapshot_revision, 0u);

    const auto expect_rejected =
        [&](std::uint64_t candidate_snapshot_revision) {
            auto rule = stored_rule;
            auto metadata = stored_metadata;
            rule.provenance.level_set_snapshot_revision_key =
                candidate_snapshot_revision;
            metadata.level_set_snapshot_revision_key =
                candidate_snapshot_revision;
            EXPECT_THROW(
                context.addGeneratedVolumeRule(
                    interface_marker,
                    std::move(metadata),
                    std::move(rule)),
                std::invalid_argument);
            EXPECT_EQ(context.contentRevision(), content_revision);
            EXPECT_EQ(context.volumeRules().size(), volume_rule_count);
            EXPECT_EQ(context.metadata().size(), metadata_count);
            EXPECT_EQ(context.bindings().size(), binding_count);
            EXPECT_EQ(context.generatedVolumeMarkers(), volume_markers);
            EXPECT_NO_THROW(
                context.assertAllLevelSetGeometrySnapshotsCurrent());
        };

    expect_rejected(0u);
    expect_rejected(snapshot_revision + 1u);
    expect_rejected(snapshot_revision);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsStaleTrackedMeshAtBuildAndConsumption)
{
    constexpr int interface_marker = 128;
    const auto expect_build_rejection = [&](std::uint64_t geometry_revision,
                                            std::uint64_t topology_revision,
                                            std::uint64_t ownership_revision) {
        SingleQuadBoundaryMesh mesh;
        mesh.enableRevisionTracking(geometry_revision,
                                    topology_revision,
                                    ownership_revision);
        EXPECT_THROW(
            (void)interfaces::buildLevelSetGeometrySnapshot(
                verticalInterfaceWithVolumes(interface_marker),
                {},
                {},
                mesh,
                snapshotPolicyWithoutBoundary(),
                verticalScalar(),
                "stale_mesh_build"),
            std::invalid_argument);
    };
    expect_build_rejection(10u, 12u, 13u);
    expect_build_rejection(11u, 14u, 13u);
    expect_build_rejection(11u, 12u, 15u);

    SingleQuadBoundaryMesh mesh;
    mesh.enableRevisionTracking();
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(interface_marker),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        verticalScalar(),
        "tracked_mesh_consumption");
    FE::assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    EXPECT_TRUE(
        context.levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh));
    EXPECT_NO_THROW(
        context.assertAllLevelSetGeometrySnapshotsCurrent(mesh));

    mesh.enableRevisionTracking(12u, 12u, 13u, 0u);
    EXPECT_FALSE(
        context.levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh));
    try {
        context.assertAllLevelSetGeometrySnapshotsCurrent(mesh);
        ADD_FAILURE() << "stale geometry revision was accepted";
    } catch (const std::invalid_argument& error) {
        const std::string diagnostic = error.what();
        EXPECT_NE(diagnostic.find("snapshot_index=0"), std::string::npos);
        EXPECT_NE(diagnostic.find("snapshot_revision_key="),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("snapshot_geometry_revision=11"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("current_geometry_revision=12"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("snapshot_topology_revision=12"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("current_topology_revision=12"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("snapshot_ownership_revision=13"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("current_ownership_revision=13"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("snapshot_numbering_revision=0"),
                  std::string::npos);
        EXPECT_NE(diagnostic.find("current_numbering_revision=0"),
                  std::string::npos);
    }
    mesh.enableRevisionTracking(11u, 14u, 13u, 0u);
    EXPECT_FALSE(
        context.levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh));
    EXPECT_THROW(context.assertAllLevelSetGeometrySnapshotsCurrent(mesh),
                 std::invalid_argument);
    mesh.enableRevisionTracking(11u, 12u, 15u, 0u);
    EXPECT_FALSE(
        context.levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh));
    EXPECT_THROW(context.assertAllLevelSetGeometrySnapshotsCurrent(mesh),
                 std::invalid_argument);
    mesh.enableRevisionTracking(11u, 12u, 13u, 1u);
    EXPECT_FALSE(
        context.levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh));
    EXPECT_THROW(context.assertAllLevelSetGeometrySnapshotsCurrent(mesh),
                 std::invalid_argument);

    mesh.enableRevisionTracking();
    EXPECT_TRUE(
        context.levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh));
    EXPECT_NO_THROW(
        context.assertAllLevelSetGeometrySnapshotsCurrent(mesh));
    RecordProperty("snapshot_stale_mesh_build_rejection_count", 3);
    RecordProperty("snapshot_stale_mesh_consumption_rejection_count", 4);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsIncompleteAuthoritativeCutFamilies)
{
    constexpr int interface_marker = 131;
    const SingleQuadBoundaryMesh mesh;
    std::uint64_t rejection_count = 0u;
    const auto expect_rejection = [&](interfaces::LevelSetInterfaceDomain domain,
                                      const char* domain_id) {
        try {
            (void)interfaces::buildLevelSetGeometrySnapshot(
                std::move(domain),
                {},
                {},
                mesh,
                snapshotPolicyWithoutBoundary(),
                verticalScalar(),
                domain_id);
            ADD_FAILURE() << "incomplete authoritative cut families were accepted";
        } catch (const std::invalid_argument&) {
            ++rejection_count;
        }
    };

    expect_rejection(verticalInterface(interface_marker),
                     "cut_parent_without_volume_regions");

    const auto complete = verticalInterfaceWithVolumes(interface_marker);
    interfaces::LevelSetInterfaceDomain missing_positive(complete.request());
    for (auto fragment : complete.fragments()) {
        missing_positive.addFragment(std::move(fragment));
    }
    for (auto region : complete.volumeRegions()) {
        if (region.side == FE::geometry::CutIntegrationSide::Negative) {
            missing_positive.addVolumeRegion(std::move(region));
        }
    }
    expect_rejection(std::move(missing_positive),
                     "cut_parent_without_positive_region");

    interfaces::LevelSetInterfaceDomain missing_interface(complete.request());
    for (auto region : complete.volumeRegions()) {
        missing_interface.addVolumeRegion(std::move(region));
    }
    expect_rejection(std::move(missing_interface),
                     "non_full_regions_without_interface");

    EXPECT_EQ(rejection_count, 3u);
    const auto incomplete_family_rejection_count = rejection_count;

    interfaces::LevelSetInterfaceDomain wrong_marker(complete.request());
    for (auto fragment : complete.fragments()) {
        wrong_marker.addFragment(std::move(fragment));
    }
    for (auto region : complete.volumeRegions()) {
        if (region.side == FE::geometry::CutIntegrationSide::Positive) {
            region.interface_marker = interface_marker + 1;
        }
        wrong_marker.addVolumeRegion(std::move(region));
    }
    expect_rejection(std::move(wrong_marker),
                     "cross_family_interface_marker_mismatch");

    EXPECT_EQ(rejection_count, 4u);
    RecordProperty("authoritative_cut_family_incomplete_rejection_count",
                   incomplete_family_rejection_count);
    RecordProperty("authoritative_cross_family_marker_rejection_count", 1);
    RecordProperty("authoritative_cut_family_total_rejection_count",
                   rejection_count);
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsToleranceBandCornerMotionWithoutDegenerateSourceSlivers)
{
    constexpr int interface_marker = 132;
    constexpr FE::Real tolerance = 1.0e-12;
    constexpr std::array<std::array<FE::Real, 3>, 6> value_orderings{{
        {{FE::Real{0.029508497187473726},
          FE::Real{1.0e-17},
          FE::Real{-0.073223304703363107}}},
        {{FE::Real{0.029508497187473726},
          FE::Real{-0.073223304703363107},
          FE::Real{1.0e-17}}},
        {{FE::Real{1.0e-17},
          FE::Real{0.029508497187473726},
          FE::Real{-0.073223304703363107}}},
        {{FE::Real{1.0e-17},
          FE::Real{-0.073223304703363107},
          FE::Real{0.029508497187473726}}},
        {{FE::Real{-0.073223304703363107},
          FE::Real{0.029508497187473726},
          FE::Real{1.0e-17}}},
        {{FE::Real{-0.073223304703363107},
          FE::Real{1.0e-17},
          FE::Real{0.029508497187473726}}},
    }};
    const std::vector<std::array<FE::Real, 3>> coordinates{
        {{0.375, 0.25, 0.0}},
        {{0.5, 0.25, 0.0}},
        {{0.375, 0.375, 0.0}},
    };
    const SingleQuadBoundaryMesh mesh(
        /*marker=*/7,
        /*rank=*/0,
        /*size=*/1,
        /*owner_rank=*/0,
        /*owned=*/true,
        FE::ElementType::Triangle3,
        coordinates);

    std::size_t accepted_sign_reversals = 0u;
    for (std::size_t ordering = 0u; ordering < value_orderings.size();
         ++ordering) {
        SCOPED_TRACE(ordering);
        const auto& values = value_orderings[ordering];
        for (const FE::Real sign : {FE::Real{1.0}, FE::Real{-1.0}}) {
            SCOPED_TRACE(sign);
            std::array<FE::Real, 3> signed_values{};
            std::transform(values.begin(),
                           values.end(),
                           signed_values.begin(),
                           [sign](FE::Real value) { return sign * value; });
            auto domain = linearTriangleCutDomain(
                interface_marker, signed_values, tolerance);
            ASSERT_EQ(domain.fragments().size(), 1u);
            ASSERT_EQ(domain.volumeRegions().size(), 2u);
            EXPECT_GT(
                expectCanonicalToleranceBandValues(domain, tolerance), 0u);

            const auto snapshot =
                interfaces::buildLevelSetGeometrySnapshot(
                    std::move(domain),
                    {},
                    {},
                    mesh,
                    snapshotPolicyWithoutBoundary(),
                    affineTriangleScalar(signed_values),
                    sign > FE::Real{0.0}
                        ? "tolerance_band_corner_positive"
                        : "tolerance_band_corner_negative");
            ASSERT_TRUE(snapshot);
            EXPECT_EQ(
                snapshot->retainedRules(
                            interfaces::LevelSetGeometryRuleRole::
                                NegativeVolume)
                    .size(),
                1u);
            EXPECT_EQ(
                snapshot->retainedRules(
                            interfaces::LevelSetGeometryRuleRole::
                                PositiveVolume)
                    .size(),
                1u);
            ++accepted_sign_reversals;
        }
    }

    EXPECT_EQ(accepted_sign_reversals, 12u);
    RecordProperty("tolerance_band_corner_sign_reversal_count",
                   accepted_sign_reversals);
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsMappedToleranceBandTetraCornerMotionWithoutDegenerateSourceSlivers)
{
    constexpr int interface_marker = 133;
    constexpr FE::Real tolerance = 1.0e-12;
    constexpr std::array<FE::Real, 4> base_values{{
        FE::Real{1.0e-17},
        FE::Real{0.029508497187473726},
        FE::Real{-0.073223304703363107},
        FE::Real{-0.041},
    }};
    const std::vector<std::array<FE::Real, 3>> coordinates{
        {{0.375, 0.25, 0.125}},
        {{0.5, 0.25, 0.125}},
        {{0.375, 0.375, 0.125}},
        {{0.375, 0.25, 0.25}},
    };
    const SingleTetraBoundaryMesh mesh(/*marker=*/7, coordinates);

    std::size_t accepted_sign_reversals = 0u;
    for (std::size_t ordering = 0u; ordering < base_values.size();
         ++ordering) {
        SCOPED_TRACE(ordering);
        auto values = base_values;
        std::rotate(values.begin(),
                    values.begin() + static_cast<std::ptrdiff_t>(ordering),
                    values.end());
        for (const FE::Real sign : {FE::Real{1.0}, FE::Real{-1.0}}) {
            SCOPED_TRACE(sign);
            std::array<FE::Real, 4> signed_values{};
            std::transform(values.begin(),
                           values.end(),
                           signed_values.begin(),
                           [sign](FE::Real value) { return sign * value; });
            auto domain = linearTetraCutDomain(
                interface_marker, signed_values, tolerance);
            ASSERT_EQ(domain.fragments().size(), 1u);
            ASSERT_EQ(domain.volumeRegions().size(), 2u);
            EXPECT_GT(
                expectCanonicalToleranceBandValues(domain, tolerance), 0u);

            const auto snapshot =
                interfaces::buildLevelSetGeometrySnapshot(
                    std::move(domain),
                    {},
                    {},
                    mesh,
                    snapshotPolicyWithoutBoundary(),
                    affineTetraScalar(signed_values),
                    sign > FE::Real{0.0}
                        ? "mapped_tolerance_band_tetra_corner_positive"
                        : "mapped_tolerance_band_tetra_corner_negative");
            ASSERT_TRUE(snapshot);
            EXPECT_EQ(
                snapshot->retainedRules(
                            interfaces::LevelSetGeometryRuleRole::
                                NegativeVolume)
                    .size(),
                1u);
            EXPECT_EQ(
                snapshot->retainedRules(
                            interfaces::LevelSetGeometryRuleRole::
                                PositiveVolume)
                    .size(),
                1u);
            ++accepted_sign_reversals;
        }
    }

    EXPECT_EQ(accepted_sign_reversals, 8u);
    RecordProperty("mapped_tolerance_band_tetra_sign_reversal_count",
                   accepted_sign_reversals);
}

TEST(FreeSurfaceGeometrySnapshot,
     CertifiesQuadraticPointsInsideThinSourceSlivers)
{
    constexpr int interface_marker = 134;
    constexpr std::array<FE::Real, 3> values{{
        FE::Real{2.95084945562583967e-2},
        FE::Real{8.67808552895988977e-10},
        FE::Real{-7.32233045519685224e-2},
    }};
    auto domain = linearTriangleCutDomain(interface_marker, values);
    ASSERT_EQ(domain.fragments().size(), 1u);
    ASSERT_EQ(domain.volumeRegions().size(), 2u);
    const auto positive_region = std::find_if(
        domain.volumeRegions().begin(),
        domain.volumeRegions().end(),
        [](const auto& region) {
            return region.side ==
                   FE::geometry::CutIntegrationSide::Positive;
        });
    ASSERT_NE(positive_region, domain.volumeRegions().end());
    ASSERT_EQ(positive_region->reference_subcells.size(), 2u);

    const std::vector<std::array<FE::Real, 3>> coordinates{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
    };
    const SingleQuadBoundaryMesh mesh(
        /*marker=*/7,
        /*rank=*/0,
        /*size=*/1,
        /*owner_rank=*/0,
        /*owned=*/true,
        FE::ElementType::Triangle3,
        coordinates);

    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(domain),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        affineTriangleScalar(values),
        "thin_source_sliver_containment");
    ASSERT_NE(snapshot, nullptr);
    EXPECT_GT(snapshot->ledger().represented_phase_point_count, 0u);
    EXPECT_EQ(snapshot->ledger().represented_phase_disagreement_count, 0u);
}

TEST(FreeSurfaceGeometrySnapshot,
     CertifiesQuadraticPointsInsideThinSourceTetrahedra)
{
    constexpr int interface_marker = 135;
    constexpr std::array<FE::Real, 4> values{{
        FE::Real{2.95084945562583967e-2},
        FE::Real{8.67808552895988977e-10},
        FE::Real{-7.32233045519685224e-2},
        FE::Real{-4.1e-2},
    }};
    auto domain = linearTetraCutDomain(interface_marker, values);
    ASSERT_EQ(domain.fragments().size(), 1u);
    ASSERT_EQ(domain.volumeRegions().size(), 2u);
    const auto positive_region = std::find_if(
        domain.volumeRegions().begin(),
        domain.volumeRegions().end(),
        [](const auto& region) {
            return region.side ==
                   FE::geometry::CutIntegrationSide::Positive;
        });
    ASSERT_NE(positive_region, domain.volumeRegions().end());
    ASSERT_FALSE(positive_region->reference_subcells.empty());

    const SingleTetraBoundaryMesh mesh;
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(domain),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        affineTetraScalar(values),
        "thin_source_tetrahedron_containment");
    ASSERT_NE(snapshot, nullptr);
    EXPECT_GT(snapshot->ledger().represented_phase_point_count, 0u);
    EXPECT_EQ(snapshot->ledger().represented_phase_disagreement_count, 0u);
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsCompleteAndDegenerateAuthoritativeFamilies)
{
    constexpr int interface_marker = 132;
    const SingleQuadBoundaryMesh mesh;
    std::uint64_t acceptance_count = 0u;
    std::uint64_t two_sided_cut_acceptance_count = 0u;
    std::uint64_t one_sided_full_cell_acceptance_count = 0u;
    std::uint64_t one_sided_aligned_cut_acceptance_count = 0u;

    const auto complete_cut = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(interface_marker),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        verticalScalar(),
        "complete_authoritative_cut_families");
    ASSERT_TRUE(complete_cut);
    ++acceptance_count;
    ++two_sided_cut_acceptance_count;

    interfaces::LevelSetGeometryScalarEvaluator value_only;
    value_only.value = [](FE::GlobalIndex,
                          const std::array<FE::Real, 3>&,
                          const FE::geometry::CutQuadratureProvenance&) {
        return FE::Real{-1.0};
    };
    const auto full_cell = interfaces::buildLevelSetGeometrySnapshot(
        fullNegativeCell(interface_marker),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        std::move(value_only),
        "full_cell_without_interface_family");
    ASSERT_TRUE(full_cell);
    EXPECT_TRUE(full_cell->interfaceDomain().cutCells().empty());
    ++acceptance_count;
    ++one_sided_full_cell_acceptance_count;

    struct Scenario {
        std::array<FE::Real, 4> values;
        const char* domain_id;
        bool expect_active_interface;
        std::size_t expected_volume_region_count;
    };
    const std::array<Scenario, 4> scenarios{{
        {{{-1.0, 1.0, 1.0, -1.0}},
         "aligned_complete_cut_family",
         true,
         2u},
        {{{-1.0e-7, 1.0, 1.0, 1.0}},
         "nearly_tangent_complete_cut_family",
         true,
         2u},
        {{{0.0, 0.0, 1.0, 1.0}},
         "edge_touch_one_sided_full_cell_family",
         false,
         1u},
        {{{0.0, 1.0, 1.0, 1.0}},
         "vertex_touch_one_sided_full_cell_family",
         false,
         1u},
    }};
    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(scenario.domain_id);
        auto domain = linearQuadCutDomain(interface_marker, scenario.values);
        EXPECT_EQ(!domain.cutCells().empty(),
                  scenario.expect_active_interface);
        ASSERT_EQ(domain.volumeRegions().size(),
                  scenario.expected_volume_region_count);
        if (!scenario.expect_active_interface &&
            !domain.volumeRegions().empty()) {
            EXPECT_TRUE(std::all_of(
                domain.volumeRegions().begin(),
                domain.volumeRegions().end(),
                [](const auto& region) {
                    return region.full_cell_equivalent;
                }));
        }
        const auto snapshot =
            interfaces::buildLevelSetGeometrySnapshot(
                std::move(domain),
                {},
                {},
                mesh,
                snapshotPolicyWithoutBoundary(),
                bilinearQuadScalar(scenario.values),
                scenario.domain_id);
        ASSERT_TRUE(snapshot);
        ++acceptance_count;
        if (scenario.expect_active_interface) {
            ++two_sided_cut_acceptance_count;
        } else {
            ++one_sided_full_cell_acceptance_count;
        }
    }

    constexpr std::array<FE::Real, 4> zero_values{};
    auto zero_domain = linearQuadCutDomain(interface_marker, zero_values);
    EXPECT_TRUE(zero_domain.cutCells().empty());
    EXPECT_TRUE(zero_domain.interfaceQuadratureRules().empty());
    ASSERT_EQ(zero_domain.volumeRegions().size(), 1u);
    const auto& zero_region = zero_domain.volumeRegions().front();
    EXPECT_TRUE(zero_region.full_cell_equivalent);
    EXPECT_EQ(zero_region.side, FE::geometry::CutIntegrationSide::Negative);
    EXPECT_DOUBLE_EQ(zero_region.measure, 4.0);
    EXPECT_THROW((void)interfaces::buildLevelSetGeometrySnapshot(
                     zero_domain, {}, {}, mesh, snapshotPolicyWithoutBoundary(), {},
                     "full_zero_without_scalar"),
                 std::invalid_argument);
    const auto zero_snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(zero_domain), {}, {}, mesh, snapshotPolicyWithoutBoundary(),
        bilinearQuadScalar(zero_values), "full_zero_negative_cell");
    ASSERT_TRUE(zero_snapshot);
    EXPECT_NEAR(zero_snapshot->ledger().retained_negative_physical_volume, 1.0, 1.0e-14);
    EXPECT_DOUBLE_EQ(zero_snapshot->ledger().retained_positive_physical_volume, 0.0);
    ++acceptance_count;
    ++one_sided_full_cell_acceptance_count;

    constexpr std::array<FE::geometry::CutIntegrationSide, 2>
        aligned_parent_sides{{
            FE::geometry::CutIntegrationSide::Negative,
            FE::geometry::CutIntegrationSide::Positive,
        }};
    for (const auto parent_side : aligned_parent_sides) {
        const FE::Real parent_value =
            parent_side == FE::geometry::CutIntegrationSide::Negative
                ? FE::Real{-1.0}
                : FE::Real{1.0};
        const std::array<FE::Real, 4> values{{
            FE::Real{0.0},
            FE::Real{0.0},
            parent_value,
            parent_value,
        }};
        auto domain = linearQuadCutDomain(
            interface_marker,
            values,
            FE::Real{1.0e-12},
            parent_side);
        ASSERT_EQ(domain.cutCells().size(), 1u);
        ASSERT_EQ(domain.fragments().size(), 1u);
        ASSERT_EQ(domain.volumeRegions().size(), 1u);
        EXPECT_EQ(domain.volumeRegions().front().side, parent_side);
        EXPECT_NEAR(domain.volumeRegions().front().volume_fraction,
                    FE::Real{1.0},
                    FE::Real{1.0e-14});
        const auto snapshot =
            interfaces::buildLevelSetGeometrySnapshot(
                std::move(domain),
                {},
                {},
                mesh,
                snapshotPolicyWithoutBoundary(),
                bilinearQuadScalar(values),
                parent_side ==
                        FE::geometry::CutIntegrationSide::Negative
                    ? "aligned_negative_parent_family"
                    : "aligned_positive_parent_family");
        ASSERT_TRUE(snapshot);
        ++acceptance_count;
        ++one_sided_aligned_cut_acceptance_count;
    }

    EXPECT_EQ(acceptance_count, 9u);
    EXPECT_EQ(two_sided_cut_acceptance_count, 3u);
    EXPECT_EQ(one_sided_full_cell_acceptance_count, 4u);
    EXPECT_EQ(one_sided_aligned_cut_acceptance_count, 2u);
    RecordProperty("authoritative_cut_family_valid_acceptance_count",
                   acceptance_count);
    RecordProperty("authoritative_two_sided_cut_acceptance_count",
                   two_sided_cut_acceptance_count);
    RecordProperty("authoritative_one_sided_full_cell_acceptance_count",
                   one_sided_full_cell_acceptance_count);
    RecordProperty("authoritative_one_sided_aligned_cut_acceptance_count",
                   one_sided_aligned_cut_acceptance_count);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsUncertifiedVolumeWithoutMatchingScalarValue)
{
    constexpr int interface_marker = 133;
    const SingleQuadBoundaryMesh mesh;
    std::uint64_t missing_value_rejection_count = 0u;
    std::uint64_t wrong_side_rejection_count = 0u;
    try {
        (void)interfaces::buildLevelSetGeometrySnapshot(
            fullNegativeCell(interface_marker),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            {},
            "uncertified_volume_without_scalar_value");
        ADD_FAILURE() << "uncertified volume rule was accepted without a scalar value evaluator";
    } catch (const std::invalid_argument&) {
        ++missing_value_rejection_count;
    }
    interfaces::LevelSetGeometryScalarEvaluator wrong_side;
    wrong_side.value = [](FE::GlobalIndex,
                          const std::array<FE::Real, 3>&,
                          const FE::geometry::CutQuadratureProvenance&) {
        return FE::Real{1.0};
    };
    try {
        (void)interfaces::buildLevelSetGeometrySnapshot(
            fullNegativeCell(interface_marker),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            std::move(wrong_side),
            "uncertified_negative_volume_with_positive_scalar");
        ADD_FAILURE() << "uncertified negative volume rule was accepted with a positive scalar value";
    } catch (const std::invalid_argument&) {
        ++wrong_side_rejection_count;
    }
    EXPECT_EQ(missing_value_rejection_count, 1u);
    EXPECT_EQ(wrong_side_rejection_count, 1u);
    RecordProperty(
        "uncertified_volume_missing_scalar_value_rejection_count",
        missing_value_rejection_count);
    RecordProperty(
        "uncertified_volume_wrong_side_scalar_rejection_count",
        wrong_side_rejection_count);
    RecordProperty("uncertified_volume_scalar_rejection_count",
                   missing_value_rejection_count +
                       wrong_side_rejection_count);
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsVolumeOnlyValueEvaluatorWithoutGradient)
{
    constexpr int interface_marker = 134;
    const SingleQuadBoundaryMesh mesh;
    interfaces::LevelSetGeometryScalarEvaluator value_only;
    value_only.value = [](FE::GlobalIndex,
                          const std::array<FE::Real, 3>&,
                          const FE::geometry::CutQuadratureProvenance&) {
        return FE::Real{-1.0};
    };
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        fullNegativeCell(interface_marker),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        std::move(value_only),
        "volume_value_without_gradient");
    ASSERT_TRUE(snapshot);
    EXPECT_EQ(snapshot->retainedRules(
                  interfaces::LevelSetGeometryRuleRole::NegativeVolume)
                  .size(),
              1u);
    RecordProperty("volume_only_value_without_gradient_acceptance_count", 1);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsIncompleteRevisionKeysAcrossEveryImportedRuleFamily)
{
    constexpr int interface_marker = 126;
    constexpr int wall_marker = 23;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    auto interface_domain = verticalInterfaceWithVolumes(interface_marker);
    auto contact_domain =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker),
            interface_domain,
            mesh);
    const std::array<FE::Real, 4> values{{-1.0, 1.0, 1.0, -1.0}};
    interfaces::GeneratedActiveBoundaryScalarField nodal_field;
    nodal_field.value_at_node = [&values](FE::GlobalIndex node) {
        return values.at(static_cast<std::size_t>(node));
    };
    auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Negative),
        interface_domain,
        contact_domain,
        mesh,
        nodal_field);
    auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker,
                      wall_marker,
                      FE::geometry::CutIntegrationSide::Positive),
        interface_domain,
        contact_domain,
        mesh,
        nodal_field);
    const int contact_marker = contact_domain.marker();
    const std::array<int, 2> active_markers{{negative.marker(),
                                             positive.marker()}};
    auto stale_active_request = negative.request();
    ++stale_active_request.source.value_revision;
    ++stale_active_request.source_value_revision;
    interfaces::GeneratedActiveBoundaryDomain stale_active(
        stale_active_request);
    for (auto fragment : negative.fragments()) {
        stale_active.addFragment(std::move(fragment));
    }
    try {
        (void)interfaces::buildLevelSetGeometrySnapshot(
            interface_domain,
            {contact_domain},
            {std::move(stale_active), positive},
            mesh,
            {},
            verticalScalar(),
            "stale_active_boundary_revision");
        FAIL() << "stale active-boundary source revision was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("revision"),
                  std::string::npos);
    }
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(interface_domain),
        {std::move(contact_domain)},
        {std::move(negative), std::move(positive)},
        mesh,
        {},
        verticalScalar(),
        "complete_revision_contract");
    ASSERT_NE(snapshot, nullptr);
    const auto revision_key = snapshot->revision().snapshot_revision_key;
    ASSERT_NE(revision_key, 0u);
    const auto mismatched_key =
        revision_key == std::numeric_limits<std::uint64_t>::max()
            ? revision_key - 1u
            : revision_key + 1u;
    ASSERT_NE(mismatched_key, 0u);
    ASSERT_NE(mismatched_key, revision_key);

    FE::assembly::CutIntegrationContext pristine;
    pristine.addLevelSetGeometrySnapshot(snapshot);
    ASSERT_FALSE(pristine.volumeRules().empty());
    ASSERT_EQ(pristine.volumeRules().size(), pristine.metadata().size());
    ASSERT_EQ(pristine.volumeRules().size(), pristine.bindings().size());
    EXPECT_NO_THROW(
        pristine.assertAllLevelSetGeometrySnapshotsCurrent());

    auto stale_source_snapshot = pristine;
    stale_source_snapshot.setExpectedGeneratedSourceValueRevision(
        interface_marker,
        snapshot->revision().source_value_revision + 1u);
    EXPECT_THROW(
        stale_source_snapshot.assertLevelSetGeometrySnapshotCurrentForMarker(
            interface_marker),
        std::invalid_argument);
    EXPECT_THROW(
        stale_source_snapshot.assertLevelSetGeometrySnapshotCurrentForMarker(
            contact_marker),
        std::invalid_argument);
    for (const auto marker : active_markers) {
        EXPECT_THROW(
            stale_source_snapshot
                .assertLevelSetGeometrySnapshotCurrentForMarker(marker),
            std::invalid_argument);
    }
    EXPECT_THROW(
        stale_source_snapshot.assertAllLevelSetGeometrySnapshotsCurrent(),
        std::invalid_argument);
    EXPECT_THROW(
        stale_source_snapshot
            .levelSetGeometrySnapshotsMatchCurrentMeshRevision(mesh),
        std::invalid_argument);

    const auto interface_rule_index =
        [&pristine](int marker) {
            const auto& rules = pristine.interfaceRules();
            const auto found = std::find_if(
                rules.begin(), rules.end(), [marker](const auto& rule) {
                    return rule.provenance.marker == marker;
                });
            return static_cast<std::size_t>(
                std::distance(rules.begin(), found));
        };
    const auto base_interface_index = interface_rule_index(interface_marker);
    const auto contact_index = interface_rule_index(contact_marker);
    const auto negative_active_index =
        interface_rule_index(active_markers[0]);
    const auto positive_active_index =
        interface_rule_index(active_markers[1]);
    ASSERT_LT(base_interface_index, pristine.interfaceRules().size());
    ASSERT_LT(contact_index, pristine.interfaceRules().size());
    ASSERT_LT(negative_active_index, pristine.interfaceRules().size());
    ASSERT_LT(positive_active_index, pristine.interfaceRules().size());

    const auto expect_rejected = [](const auto& candidate, int marker) {
        EXPECT_THROW(
            candidate.assertLevelSetGeometrySnapshotCurrentForMarker(
                marker),
            std::invalid_argument);
    };
    const auto mutate_volume_rule =
        [&](std::uint64_t key) {
            auto candidate = pristine;
            auto& rules = const_cast<
                std::vector<FE::geometry::CutQuadratureRule>&>(
                candidate.volumeRules());
            rules.front().provenance.level_set_snapshot_revision_key = key;
            expect_rejected(candidate, interface_marker);
        };
    const auto mutate_metadata =
        [&](std::uint64_t key) {
            auto candidate = pristine;
            auto& metadata = const_cast<std::vector<
                FE::assembly::CutCellAssemblyMetadata>&>(candidate.metadata());
            metadata.front().level_set_snapshot_revision_key = key;
            expect_rejected(candidate, interface_marker);
        };
    const auto mutate_binding =
        [&](std::uint64_t key) {
            auto candidate = pristine;
            auto& bindings = const_cast<std::vector<
                FE::assembly::CutIntegrationBinding>&>(candidate.bindings());
            bindings.front().level_set_snapshot_revision_key = key;
            expect_rejected(candidate, interface_marker);
        };
    const auto mutate_interface_rule =
        [&](std::size_t index, int marker, std::uint64_t key) {
            auto candidate = pristine;
            auto& rules = const_cast<
                std::vector<FE::geometry::CutQuadratureRule>&>(
                candidate.interfaceRules());
            rules[index].provenance.level_set_snapshot_revision_key = key;
            expect_rejected(candidate, marker);
        };

    mutate_volume_rule(0u);
    mutate_volume_rule(mismatched_key);
    mutate_metadata(0u);
    mutate_metadata(mismatched_key);
    mutate_binding(0u);
    mutate_binding(mismatched_key);
    mutate_interface_rule(base_interface_index, interface_marker, 0u);
    mutate_interface_rule(
        base_interface_index, interface_marker, mismatched_key);
    mutate_interface_rule(contact_index, contact_marker, 0u);
    mutate_interface_rule(contact_index, contact_marker, mismatched_key);
    mutate_interface_rule(negative_active_index, active_markers[0], 0u);
    mutate_interface_rule(
        negative_active_index, active_markers[0], mismatched_key);
    mutate_interface_rule(positive_active_index, active_markers[1], 0u);
    mutate_interface_rule(
        positive_active_index, active_markers[1], mismatched_key);

    FE::assembly::CutIntegrationContext orphan_volume;
    orphan_volume.addGeneratedVolumeRule(
        interface_marker,
        pristine.metadata().front(),
        pristine.volumeRules().front());
    EXPECT_THROW(
        (void)orphan_volume.generatedVolumeRulesForMarker(interface_marker),
        std::invalid_argument);

    auto unkeyed_metadata = pristine.metadata().front();
    unkeyed_metadata.level_set_snapshot_revision_key = 0u;
    FE::assembly::CutIntegrationContext orphan_volume_rule;
    orphan_volume_rule.addVolumeRule(
        unkeyed_metadata, pristine.volumeRules().front());
    EXPECT_THROW(
        orphan_volume_rule.assertAllLevelSetGeometrySnapshotsCurrent(),
        std::invalid_argument);

    auto unkeyed_volume_rule = pristine.volumeRules().front();
    unkeyed_volume_rule.provenance.level_set_snapshot_revision_key = 0u;
    FE::assembly::CutIntegrationContext orphan_metadata;
    orphan_metadata.addVolumeRule(
        pristine.metadata().front(), std::move(unkeyed_volume_rule));
    EXPECT_THROW(
        orphan_metadata.assertAllLevelSetGeometrySnapshotsCurrent(),
        std::invalid_argument);

    FE::assembly::CutIntegrationContext orphan_binding;
    orphan_binding.addBinding(pristine.bindings().front());
    EXPECT_THROW(
        orphan_binding.assertAllLevelSetGeometrySnapshotsCurrent(),
        std::invalid_argument);

    FE::assembly::CutIntegrationContext orphan_interface;
    orphan_interface.addInterfaceRule(
        pristine.interfaceRules()[base_interface_index]);
    EXPECT_THROW(
        orphan_interface.assertGeneratedInterfaceRulesCurrentForMarker(
            interface_marker),
        std::invalid_argument);
    EXPECT_THROW(
        orphan_interface.assertAllLevelSetGeometrySnapshotsCurrent(),
        std::invalid_argument);
    class BoundaryKernel final : public FE::assembly::AssemblyKernel {
    public:
        [[nodiscard]] FE::assembly::RequiredData getRequiredData()
            const override {
            return FE::assembly::RequiredData::None;
        }
        void computeCell(const FE::assembly::AssemblyContext&,
                         FE::assembly::KernelOutput&) override {}
        [[nodiscard]] bool hasCell() const noexcept override { return false; }
        void computeBoundaryFace(const FE::assembly::AssemblyContext&,
                                 int,
                                 FE::assembly::KernelOutput&) override {}
        [[nodiscard]] bool hasBoundaryFace() const noexcept override {
            return true;
        }
    } boundary_kernel;
    FE::assembly::CutDomainAssemblyOptions assembly_options;
    assembly_options.include_volume_rules = false;
    assembly_options.interface_marker = interface_marker;
    EXPECT_THROW(
        (void)FE::assembly::assembleCutDomains(
            orphan_interface,
            boundary_kernel,
            [](const FE::assembly::CutRuleAssemblyRequest&,
               FE::assembly::AssemblyContext&) {},
            assembly_options),
        std::invalid_argument);

    RecordProperty("snapshot_revision_negative_case_count", 27);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsStoredOffInterfaceResidual)
{
    constexpr int interface_marker = 105;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterface(interface_marker, 1.0e-4);
    addVerticalHalfVolumes(domain);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "bad_root"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsOffChordPointWithZeroStoredResidual)
{
    constexpr int interface_marker = 130;
    const SingleQuadBoundaryMesh mesh;
    const auto source = verticalInterfaceWithVolumes(interface_marker);
    interfaces::LevelSetInterfaceDomain defect(source.request());
    for (auto fragment : source.fragments()) {
        ASSERT_FALSE(fragment.quadrature_points.empty());
        fragment.quadrature_points.front().point[0] += 1.0e-4;
        fragment.quadrature_points.front().parent_coordinate[0] += 1.0e-4;
        fragment.quadrature_points.front().level_set_residual = 0.0;
        defect.addFragment(std::move(fragment));
    }
    for (auto region : source.volumeRegions()) {
        defect.addVolumeRegion(std::move(region));
    }
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(defect),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "off_chord_zero_stored_residual"),
        std::invalid_argument);
    RecordProperty("off_chord_zero_residual_rejection_count", 1);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsWrongNormalWhenScalarEvaluatorIsMissing)
{
    constexpr int interface_marker = 127;
    const SingleQuadBoundaryMesh mesh;
    const auto source = verticalInterfaceWithVolumes(interface_marker);
    interfaces::LevelSetInterfaceDomain wrong_normal(source.request());
    for (auto fragment : source.fragments()) {
        for (auto& component : fragment.normal) {
            component = -component;
        }
        for (auto& point : fragment.quadrature_points) {
            for (auto& component : point.normal) {
                component = -component;
            }
        }
        wrong_normal.addFragment(std::move(fragment));
    }
    for (auto region : source.volumeRegions()) {
        wrong_normal.addVolumeRegion(std::move(region));
    }

    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(wrong_normal),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            {},
            "missing_normal_evaluator"),
        std::invalid_argument);
    RecordProperty("missing_normal_evaluator_rejection_count", 1);
}

TEST(FreeSurfaceGeometrySnapshot,
     SeparatesUnprunedLifecycleVolumeFromRetainedAssemblyVolume)
{
    constexpr int interface_marker = 119;
    constexpr FE::Real negative_fraction = 1.0e-8;
    const SingleQuadBoundaryMesh mesh;
    auto policy = snapshotPolicyWithoutBoundary();
    policy.minimum_retained_volume_fraction = 1.0e-6;

    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithTinyNegativeVolume(
            interface_marker, negative_fraction),
        {},
        {},
        mesh,
        policy,
        verticalScalar(),
        "unpruned_volume_ledger");
    ASSERT_TRUE(snapshot);
    EXPECT_EQ(snapshot->ledger().pruned_rule_count, 1u);
    EXPECT_NEAR(snapshot->ledger().unpruned_negative_reference_volume,
                4.0 * negative_fraction,
                1.0e-15);
    EXPECT_NEAR(snapshot->ledger().unpruned_positive_reference_volume,
                4.0 * (1.0 - negative_fraction),
                1.0e-14);
    EXPECT_NEAR(snapshot->ledger().unpruned_negative_physical_volume,
                negative_fraction,
                1.0e-15);
    EXPECT_NEAR(snapshot->ledger().unpruned_positive_physical_volume,
                1.0 - negative_fraction,
                1.0e-14);
    EXPECT_EQ(snapshot->ledger().retained_negative_reference_volume, 0.0);
    EXPECT_EQ(snapshot->ledger().retained_negative_physical_volume, 0.0);
    EXPECT_NEAR(
        snapshot->ledger().owned_unpruned_negative_physical_volume,
        snapshot->ledger().unpruned_negative_physical_volume,
        1.0e-15);
    EXPECT_NEAR(
        snapshot->ledger().owned_unpruned_positive_physical_volume,
        snapshot->ledger().unpruned_positive_physical_volume,
        1.0e-14);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsStaleGlobalIdentityAndOwner)
{
    constexpr int interface_marker = 115;
    const SingleQuadBoundaryMesh mesh;
    const auto source = verticalInterfaceWithVolumes(interface_marker);

    auto stale_id_fragment = source.fragments().front();
    stale_id_fragment.parent_cell_global_id = 99;
    stale_id_fragment.stable_id = 0u;
    interfaces::LevelSetInterfaceDomain stale_id_domain(
        interfaceRequest(interface_marker));
    stale_id_domain.addFragment(std::move(stale_id_fragment));
    for (auto region : source.volumeRegions()) {
        stale_id_domain.addVolumeRegion(std::move(region));
    }
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(stale_id_domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            {},
            "stale_global_id"),
        std::invalid_argument);

    auto stale_owner_fragment = source.fragments().front();
    stale_owner_fragment.owner_rank = 1;
    stale_owner_fragment.stable_id = 0u;
    interfaces::LevelSetInterfaceDomain stale_owner_domain(
        interfaceRequest(interface_marker));
    stale_owner_domain.addFragment(std::move(stale_owner_fragment));
    for (auto region : source.volumeRegions()) {
        stale_owner_domain.addVolumeRegion(std::move(region));
    }
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(stale_owner_domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            {},
            "stale_owner"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     CollectiveValidatorRejectsDuplicateAndMissingRuleOwners)
{
    constexpr int interface_marker = 116;
    const SingleQuadBoundaryMesh distributed_mesh(
        /*marker=*/7,
        /*rank=*/0,
        /*size=*/2,
        /*owner_rank=*/0,
        /*owned=*/true);
    const auto build = [&](interfaces::LevelSetGeometryOwnershipCollective
                               collective,
                           std::string domain_id) {
        return interfaces::buildLevelSetGeometrySnapshot(
            distributedVerticalInterfaceWithVolumes(interface_marker),
            {},
            {},
            distributed_mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            std::move(domain_id),
            std::move(collective));
    };

    interfaces::LevelSetGeometryOwnershipCollective valid;
    valid.rank = 0;
    valid.size = 2;
    valid.all_gather_owned_rule_identity_values =
        [](std::span<const std::uint64_t> local) {
            return std::vector<std::uint64_t>(local.begin(), local.end());
        };
    valid.all_gather_revision_values =
        [](std::span<const std::uint64_t> local) {
            std::vector<std::uint64_t> gathered(local.begin(), local.end());
            gathered.insert(gathered.end(), local.begin(), local.end());
            return gathered;
        };
    const auto snapshot = build(valid, "valid_distributed_ownership");
    ASSERT_TRUE(snapshot);
    EXPECT_EQ(snapshot->ledger().global_owned_rule_count,
              snapshot->ledger().owned_rule_count);

    auto duplicate = valid;
    duplicate.all_gather_owned_rule_identity_values =
        [](std::span<const std::uint64_t> local) {
            std::vector<std::uint64_t> gathered(local.begin(), local.end());
            gathered.insert(gathered.end(), local.begin(), local.end());
            return gathered;
        };
    EXPECT_THROW(
        (void)build(std::move(duplicate), "duplicate_distributed_owner"),
        std::invalid_argument);

    auto missing = valid;
    missing.all_gather_owned_rule_identity_values =
        [](std::span<const std::uint64_t>) {
            return std::vector<std::uint64_t>{};
        };
    EXPECT_THROW((void)build(std::move(missing), "missing_distributed_owner"),
                 std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     DiscreteFunctionalFirstVariationMatchesCentralDifference)
{
    constexpr int interface_marker = 118;
    constexpr int wall_marker = 19;
    constexpr FE::Real interface_intercept = 0.40;
    constexpr FE::Real interface_slope = 0.20;
    constexpr FE::Real translation = 0.12;
    constexpr FE::Real deformation_x_gradient = 0.30;
    constexpr FE::Real deformation_y_gradient = 0.10;
    constexpr FE::Real epsilon = 2.0e-6;
    const SingleQuadBoundaryMesh mesh(wall_marker);

    const auto nodal_values = [](FE::Real perturbation) {
        constexpr std::array<std::array<FE::Real, 2>, 4> points{{
            {{0.0, 0.0}},
            {{1.0, 0.0}},
            {{1.0, 1.0}},
            {{0.0, 1.0}},
        }};
        std::array<FE::Real, 4> values{};
        for (std::size_t node = 0u; node < points.size(); ++node) {
            const FE::Real x = points[node][0];
            const FE::Real y = points[node][1];
            const FE::Real moved_interface_x =
                (FE::Real{1.0} +
                 perturbation * deformation_x_gradient) *
                    (interface_intercept + interface_slope * y) +
                perturbation *
                    (deformation_y_gradient * y + translation);
            values[node] = x - moved_interface_x;
        }
        return values;
    };
    const auto build_snapshot = [&](FE::Real perturbation,
                                    std::string domain_id) {
        const auto values = nodal_values(perturbation);
        auto interface_domain =
            linearQuadCutDomain(interface_marker, values);
        auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(interface_marker, wall_marker),
                interface_domain,
                mesh);
        interfaces::GeneratedActiveBoundaryScalarField nodal_field;
        nodal_field.value_at_node = [values](FE::GlobalIndex node) {
            return values.at(static_cast<std::size_t>(node));
        };
        auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Negative),
            interface_domain,
            contact_domain,
            mesh,
            nodal_field);
        auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            nodal_field);
        return interfaces::buildLevelSetGeometrySnapshot(
            std::move(interface_domain),
            {std::move(contact_domain)},
            {std::move(negative), std::move(positive)},
            mesh,
            {},
            bilinearQuadScalar(values),
            std::move(domain_id));
    };

    const auto base_snapshot = build_snapshot(0.0, "functional_fd_base");
    const auto plus_snapshot =
        build_snapshot(epsilon, "functional_fd_plus");
    const auto minus_snapshot =
        build_snapshot(-epsilon, "functional_fd_minus");

    interfaces::SnapshotVectorEvaluator
        deformation;
    deformation.value =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>& xi,
           const FE::geometry::CutQuadratureProvenance&) {
            const FE::Real x = FE::Real{0.5} * (xi[0] + FE::Real{1.0});
            const FE::Real y = FE::Real{0.5} * (xi[1] + FE::Real{1.0});
            return std::array<FE::Real, 3>{{
                translation + deformation_x_gradient * x +
                    deformation_y_gradient * y,
                0.0,
                0.0,
            }};
        };
    deformation.physical_gradient =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>&,
           const FE::geometry::CutQuadratureProvenance&) {
            return interfaces::SnapshotVectorGradient{{
                {{deformation_x_gradient, deformation_y_gradient, 0.0}},
                {{0.0, 0.0, 0.0}},
                {{0.0, 0.0, 0.0}},
            }};
        };

    const auto central_difference = [](FE::Real plus, FE::Real minus) {
        return (plus - minus) / (FE::Real{2.0} * epsilon);
    };
    const auto relative_error = [](FE::Real actual, FE::Real expected) {
        return std::abs(actual - expected) /
               std::max({FE::Real{1.0e-12},
                         std::abs(actual),
                         std::abs(expected)});
    };
    FE::Real maximum_surface_area_error{0.0};
    FE::Real maximum_surface_energy_error{0.0};
    FE::Real maximum_wall_area_error{0.0};
    FE::Real maximum_young_wall_error{0.0};
    FE::Real maximum_volume_error{0.0};
    FE::Real maximum_volume_potential_error{0.0};
    FE::Real maximum_total_error{0.0};
    std::size_t case_count{0u};

    for (const auto active_side : {
             FE::geometry::CutIntegrationSide::Negative,
             FE::geometry::CutIntegrationSide::Positive}) {
        SCOPED_TRACE(static_cast<int>(active_side));
        ShapeWeights parameters;
        parameters.active_side = active_side;
        parameters.interface_weight = FE::Real{1.7};
        parameters.boundary_angles.push_back(
            {wall_marker, std::numbers::pi_v<FE::Real> / FE::Real{3.0}});
        parameters.volume_weight = FE::Real{-0.8};

        const auto base =
            referenceDiscreteFunctional(
                *base_snapshot, parameters);
        const auto plus =
            referenceDiscreteFunctional(
                *plus_snapshot, parameters);
        const auto minus =
            referenceDiscreteFunctional(
                *minus_snapshot, parameters);
        const auto variation =
            referenceFirstVariation(
                *base_snapshot, parameters, deformation);

        EXPECT_EQ(variation.snapshot_revision_key,
                  base.snapshot_revision_key);
        EXPECT_EQ(variation.active_side, active_side);
        EXPECT_DOUBLE_EQ(variation.interface_weight,
                         parameters.interface_weight);
        EXPECT_DOUBLE_EQ(variation.volume_weight,
                         parameters.volume_weight);
        ASSERT_EQ(base.walls.size(), 1u);
        ASSERT_EQ(plus.walls.size(), 1u);
        ASSERT_EQ(minus.walls.size(), 1u);
        ASSERT_EQ(variation.walls.size(), 1u);
        EXPECT_EQ(variation.walls.front().boundary_marker, wall_marker);
        EXPECT_EQ(variation.walls.front()
                      .angle,
                  base.walls.front().angle);

        const FE::Real surface_area_fd = central_difference(
            plus.interface_measure,
            minus.interface_measure);
        const FE::Real surface_energy_fd = central_difference(
            plus.weighted_interface_measure,
            minus.weighted_interface_measure);
        const FE::Real wall_area_fd = central_difference(
            plus.active_boundary_measure,
            minus.active_boundary_measure);
        const FE::Real young_wall_fd = central_difference(
            plus.weighted_boundary_measure,
            minus.weighted_boundary_measure);
        const FE::Real volume_fd = central_difference(
            plus.active_volume,
            minus.active_volume);
        const FE::Real volume_potential_fd = central_difference(
            plus.weighted_volume,
            minus.weighted_volume);
        const FE::Real total_fd = central_difference(
            plus.weighted_sum,
            minus.weighted_sum);

        EXPECT_NEAR(
            variation.walls.front().active_boundary_measure,
            wall_area_fd,
            1.0e-10);
        EXPECT_NEAR(variation.walls.front().weighted_boundary_measure,
                    young_wall_fd,
                    1.0e-10);
        EXPECT_DOUBLE_EQ(
            variation.walls.front().active_boundary_measure,
            variation.active_boundary_measure);
        EXPECT_DOUBLE_EQ(
            variation.walls.front().weighted_boundary_measure,
            variation.weighted_boundary_measure);

        const FE::Real surface_area_error = relative_error(
            variation.interface_measure,
            surface_area_fd);
        const FE::Real surface_energy_error = relative_error(
            variation.weighted_interface_measure,
            surface_energy_fd);
        const FE::Real wall_area_error = relative_error(
            variation.active_boundary_measure,
            wall_area_fd);
        const FE::Real young_wall_error = relative_error(
            variation.weighted_boundary_measure,
            young_wall_fd);
        const FE::Real volume_error = relative_error(
            variation.active_volume,
            volume_fd);
        const FE::Real volume_potential_error = relative_error(
            variation.weighted_volume,
            volume_potential_fd);
        const FE::Real total_error = relative_error(
            variation.weighted_sum,
            total_fd);

        EXPECT_LT(surface_area_error, 2.0e-7);
        EXPECT_LT(surface_energy_error, 2.0e-7);
        EXPECT_LT(wall_area_error, 2.0e-7);
        EXPECT_LT(young_wall_error, 2.0e-7);
        EXPECT_LT(volume_error, 2.0e-7);
        EXPECT_LT(volume_potential_error, 2.0e-7);
        EXPECT_LT(total_error, 2.0e-7);
        EXPECT_NE(variation.active_volume, 0.0);
        EXPECT_NE(variation.interface_measure, 0.0);
        EXPECT_NE(variation.active_boundary_measure, 0.0);
        EXPECT_NE(variation.weighted_sum, 0.0);

        EXPECT_NEAR(
            variation.weighted_interface_measure,
            parameters.interface_weight *
                variation.interface_measure,
            1.0e-14);
        EXPECT_NEAR(
            variation.weighted_volume,
            parameters.volume_weight *
                variation.active_volume,
            1.0e-14);
        EXPECT_NEAR(
            variation.weighted_sum,
            variation.weighted_interface_measure +
                variation.weighted_boundary_measure +
                variation.weighted_volume,
            1.0e-14);

        maximum_surface_area_error =
            std::max(maximum_surface_area_error, surface_area_error);
        maximum_surface_energy_error =
            std::max(maximum_surface_energy_error, surface_energy_error);
        maximum_wall_area_error =
            std::max(maximum_wall_area_error, wall_area_error);
        maximum_young_wall_error =
            std::max(maximum_young_wall_error, young_wall_error);
        maximum_volume_error =
            std::max(maximum_volume_error, volume_error);
        maximum_volume_potential_error =
            std::max(maximum_volume_potential_error,
                     volume_potential_error);
        maximum_total_error =
            std::max(maximum_total_error, total_error);
        ++case_count;
    }

    RecordProperty("functional_first_variation_fd_case_count", case_count);
    RecordProperty("functional_surface_area_fd_max_relative_error",
                   ::testing::PrintToString(maximum_surface_area_error));
    RecordProperty("functional_surface_energy_fd_max_relative_error",
                   ::testing::PrintToString(maximum_surface_energy_error));
    RecordProperty("functional_wetted_wall_area_fd_max_relative_error",
                   ::testing::PrintToString(maximum_wall_area_error));
    RecordProperty("functional_young_wall_fd_max_relative_error",
                   ::testing::PrintToString(maximum_young_wall_error));
    RecordProperty("functional_volume_fd_max_relative_error",
                   ::testing::PrintToString(maximum_volume_error));
    RecordProperty("functional_volume_potential_fd_max_relative_error",
                   ::testing::PrintToString(maximum_volume_potential_error));
    RecordProperty("functional_total_fd_max_relative_error",
                   ::testing::PrintToString(maximum_total_error));
}

TEST(FreeSurfaceGeometrySnapshot,
     GeneralFiniteElementPressureMatchesMaterialDomainVariation)
{
    constexpr int interface_marker = 124;
    constexpr int wall_marker = 21;
    constexpr FE::Real epsilon = FE::Real{1.0e-6};
    constexpr std::array<std::array<FE::Real, 3>, 4> base_coordinates{{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{0.0, 1.0, 0.0}},
    }};

    // Both p_h and V_h are nonconstant Q1 fields.  Pressure coefficients are
    // held fixed in parent coordinates while x_t = x + t V_h(x), which is the
    // material-transport convention for
    //
    //   d/dt integral_{Omega_t} p_h,t dx
    //       = integral_{Omega_h} p_h div(V_h) dx.
    //
    // This is deliberately separate from the constant lambda V_h term in the
    // capillary functional.
    const auto deformation_value =
        [](const std::array<FE::Real, 3>& point) {
            const FE::Real x = point[0];
            const FE::Real y = point[1];
            return std::array<FE::Real, 3>{{
                FE::Real{0.07} + FE::Real{0.20} * x -
                    FE::Real{0.11} * y + FE::Real{0.13} * x * y,
                FE::Real{-0.04} + FE::Real{0.08} * x +
                    FE::Real{0.17} * y - FE::Real{0.09} * x * y,
                FE::Real{0.0},
            }};
        };
    const auto deformation_divergence =
        [](const std::array<FE::Real, 3>& point) {
            return FE::Real{0.37} + FE::Real{0.13} * point[1] -
                   FE::Real{0.09} * point[0];
        };
    const auto reference_to_base_point =
        [](const std::array<FE::Real, 3>& xi) {
            return std::array<FE::Real, 3>{{
                FE::Real{0.5} * (xi[0] + FE::Real{1.0}),
                FE::Real{0.5} * (xi[1] + FE::Real{1.0}),
                FE::Real{0.0},
            }};
        };
    const auto material_pressure =
        [&reference_to_base_point](
            const std::array<FE::Real, 3>& parent_coordinate) {
            const auto point =
                reference_to_base_point(parent_coordinate);
            const FE::Real x = point[0];
            const FE::Real y = point[1];
            return FE::Real{0.60} + FE::Real{0.70} * x -
                   FE::Real{0.40} * y + FE::Real{0.50} * x * y;
        };

    const std::array<FE::Real, 4> level_set_values{{
        FE::Real{-0.42},
        FE::Real{0.58},
        FE::Real{0.40},
        FE::Real{-0.60},
    }};
    const auto build_snapshot =
        [&](FE::Real perturbation, std::string domain_id) {
            std::vector<std::array<FE::Real, 3>> coordinates;
            coordinates.reserve(base_coordinates.size());
            for (const auto& point : base_coordinates) {
                const auto displacement = deformation_value(point);
                coordinates.push_back({{
                    point[0] + perturbation * displacement[0],
                    point[1] + perturbation * displacement[1],
                    FE::Real{0.0},
                }});
            }
            const SingleQuadBoundaryMesh mesh(
                wall_marker,
                /*rank=*/0,
                /*size=*/1,
                /*owner_rank=*/0,
                /*owned=*/true,
                FE::ElementType::Quad4,
                std::move(coordinates));
            auto interface_domain =
                linearQuadCutDomain(interface_marker, level_set_values);
            auto contact_domain =
                interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                    contactRequest(interface_marker, wall_marker),
                    interface_domain,
                    mesh);
            interfaces::GeneratedActiveBoundaryScalarField nodal_field;
            nodal_field.value_at_node =
                [level_set_values](FE::GlobalIndex node) {
                    return level_set_values.at(
                        static_cast<std::size_t>(node));
                };
            auto negative =
                interfaces::buildGeneratedActiveBoundaryDomain(
                    activeRequest(
                        interface_marker,
                        wall_marker,
                        FE::geometry::CutIntegrationSide::Negative),
                    interface_domain,
                    contact_domain,
                    mesh,
                    nodal_field);
            auto positive =
                interfaces::buildGeneratedActiveBoundaryDomain(
                    activeRequest(
                        interface_marker,
                        wall_marker,
                        FE::geometry::CutIntegrationSide::Positive),
                    interface_domain,
                    contact_domain,
                    mesh,
                    nodal_field);
            return interfaces::buildLevelSetGeometrySnapshot(
                std::move(interface_domain),
                {std::move(contact_domain)},
                {std::move(negative), std::move(positive)},
                mesh,
                {},
                bilinearQuadScalar(level_set_values),
                std::move(domain_id));
        };

    const auto base_snapshot =
        build_snapshot(FE::Real{0.0}, "pressure_domain_variation_base");
    const auto plus_snapshot =
        build_snapshot(epsilon, "pressure_domain_variation_plus");
    const auto minus_snapshot =
        build_snapshot(-epsilon, "pressure_domain_variation_minus");

    const auto volume_role =
        [](FE::geometry::CutIntegrationSide side) {
            return side == FE::geometry::CutIntegrationSide::Negative
                ? interfaces::LevelSetGeometryRuleRole::NegativeVolume
                : interfaces::LevelSetGeometryRuleRole::PositiveVolume;
        };
    const auto integrate_owned_pressure =
        [&](const interfaces::LevelSetGeometrySnapshot& snapshot,
            FE::geometry::CutIntegrationSide side) {
            FE::Real integral{0.0};
            for (const auto& record : snapshot.rules()) {
                if (!record.locally_owned ||
                    record.retention !=
                        interfaces::LevelSetGeometryRetention::Retained ||
                    record.role != volume_role(side)) {
                    continue;
                }
                if (record.reference_rule.points.size() !=
                    record.physical_rule.points.size()) {
                    throw std::logic_error(
                        "pressure-domain regression found mismatched quadrature points");
                }
                for (std::size_t q = 0u;
                     q < record.reference_rule.points.size();
                     ++q) {
                    integral +=
                        material_pressure(
                            record.reference_rule.points[q]
                                .parent_coordinate) *
                        record.physical_rule.points[q].physical_weight;
                }
            }
            return integral;
        };
    const auto integrate_owned_pressure_divergence =
        [&](FE::geometry::CutIntegrationSide side) {
            FE::Real integral{0.0};
            for (const auto& record : base_snapshot->rules()) {
                if (!record.locally_owned ||
                    record.retention !=
                        interfaces::LevelSetGeometryRetention::Retained ||
                    record.role != volume_role(side)) {
                    continue;
                }
                for (std::size_t q = 0u;
                     q < record.reference_rule.points.size();
                     ++q) {
                    const auto& parent_coordinate =
                        record.reference_rule.points[q].parent_coordinate;
                    const auto point =
                        reference_to_base_point(parent_coordinate);
                    integral +=
                        material_pressure(parent_coordinate) *
                        deformation_divergence(point) *
                        record.physical_rule.points[q].physical_weight;
                }
            }
            return integral;
        };

    FE::Real maximum_relative_error{0.0};
    std::size_t case_count{0u};
    for (const auto active_side : {
             FE::geometry::CutIntegrationSide::Negative,
             FE::geometry::CutIntegrationSide::Positive}) {
        SCOPED_TRACE(static_cast<int>(active_side));
        const FE::Real domain_variation =
            (integrate_owned_pressure(*plus_snapshot, active_side) -
             integrate_owned_pressure(*minus_snapshot, active_side)) /
            (FE::Real{2.0} * epsilon);
        const FE::Real pressure_divergence =
            integrate_owned_pressure_divergence(active_side);
        const FE::Real scale =
            std::max({FE::Real{1.0e-12},
                      std::abs(domain_variation),
                      std::abs(pressure_divergence)});
        const FE::Real relative_error =
            std::abs(domain_variation - pressure_divergence) / scale;

        EXPECT_GT(std::abs(domain_variation), FE::Real{1.0e-8});
        EXPECT_LT(relative_error, FE::Real{2.0e-8});
        EXPECT_NEAR(-pressure_divergence,
                    -domain_variation,
                    FE::Real{2.0e-8} * scale)
            << "the pressure virtual-work sign is the negative material "
               "domain variation";
        maximum_relative_error =
            std::max(maximum_relative_error, relative_error);
        ++case_count;
    }

    EXPECT_NE(material_pressure({{-1.0, -1.0, 0.0}}),
              material_pressure({{1.0, 1.0, 0.0}}));
    EXPECT_NE(deformation_divergence({{0.0, 0.0, 0.0}}),
              deformation_divergence({{1.0, 1.0, 0.0}}));
    RecordProperty("general_pressure_domain_variation_case_count",
                   case_count);
    RecordProperty(
        "general_pressure_domain_variation_max_relative_error",
        ::testing::PrintToString(maximum_relative_error));
}

TEST(FreeSurfaceGeometrySnapshot,
     DiscreteFunctionalFirstVariationMatchesThreeDimensionalCentralDifference)
{
    constexpr int interface_marker = 125;
    constexpr int wall_marker = 22;
    constexpr FE::Real interface_intercept = 0.35;
    constexpr FE::Real interface_y_slope = -0.30;
    constexpr FE::Real interface_z_slope = -0.20;
    // V = (0.14 * (1 - x - y - z), 0, 0) is wall tangential and has
    // zero normal flux on every non-wall tetrahedral face reached by the cut.
    constexpr FE::Real translation = 0.14;
    constexpr FE::Real deformation_x_gradient = -0.14;
    constexpr FE::Real deformation_y_gradient = -0.14;
    constexpr FE::Real deformation_z_gradient = -0.14;
    constexpr FE::Real epsilon = 2.0e-6;
    const SingleTetraBoundaryMesh mesh(wall_marker);

    const auto moved_interface_x = [](FE::Real y,
                                      FE::Real z,
                                      FE::Real perturbation) {
        return (FE::Real{1.0} +
                perturbation * deformation_x_gradient) *
                   (interface_intercept + interface_y_slope * y +
                    interface_z_slope * z) +
               perturbation *
                   (translation + deformation_y_gradient * y +
                    deformation_z_gradient * z);
    };
    const auto nodal_values = [&](FE::Real perturbation) {
        std::array<FE::Real, 4> values{};
        for (std::size_t node = 0u; node < values.size(); ++node) {
            const auto xi =
                FE::basis::ReferenceNodeLayout::get_node_coords(
                    FE::ElementType::Tetra4, node);
            values[node] =
                xi[0] - moved_interface_x(xi[1], xi[2], perturbation);
        }
        return values;
    };
    const auto scalar_evaluator = [&](FE::Real perturbation) {
        interfaces::LevelSetGeometryScalarEvaluator scalar;
        scalar.value =
            [perturbation, moved_interface_x](
                FE::GlobalIndex,
                const std::array<FE::Real, 3>& point,
                const FE::geometry::CutQuadratureProvenance&) {
                return point[0] -
                       moved_interface_x(
                           point[1], point[2], perturbation);
            };
        scalar.reference_gradient =
            [perturbation](
                FE::GlobalIndex,
                const std::array<FE::Real, 3>&,
                const FE::geometry::CutQuadratureProvenance&) {
                const FE::Real scale =
                    FE::Real{1.0} +
                    perturbation * deformation_x_gradient;
                return std::array<FE::Real, 3>{{
                    FE::Real{1.0},
                    -(scale * interface_y_slope +
                      perturbation * deformation_y_gradient),
                    -(scale * interface_z_slope +
                      perturbation * deformation_z_gradient),
                }};
            };
        return scalar;
    };
    const auto build_snapshot = [&](FE::Real perturbation,
                                    std::string domain_id) {
        const auto values = nodal_values(perturbation);
        auto request = interfaceRequest(interface_marker);
        request.interface_quadrature_order = 1;
        interfaces::LevelSetCellCutInput input;
        input.parent_cell = 0;
        input.element_type = FE::ElementType::Tetra4;
        input.node_coordinates.reserve(values.size());
        for (std::size_t node = 0u; node < values.size(); ++node) {
            const auto xi =
                FE::basis::ReferenceNodeLayout::get_node_coords(
                    FE::ElementType::Tetra4, node);
            input.node_coordinates.push_back({{xi[0], xi[1], xi[2]}});
        }
        input.level_set_values.assign(values.begin(), values.end());
        auto cut = interfaces::cutLinearLevelSetCell3D(request, input);
        if (!cut.supported || cut.fragments.empty() ||
            cut.volume_regions.empty()) {
            throw std::runtime_error(
                "three-dimensional functional regression requires a supported tetrahedral cut");
        }
        interfaces::LevelSetInterfaceDomain interface_domain(request);
        for (auto& fragment : cut.fragments) {
            interface_domain.addFragment(std::move(fragment));
        }
        for (auto& region : cut.volume_regions) {
            interface_domain.addVolumeRegion(std::move(region));
        }

        auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(interface_marker, wall_marker),
                interface_domain,
                mesh);
        interfaces::GeneratedActiveBoundaryScalarField nodal_field;
        nodal_field.value_at_node = [values](FE::GlobalIndex node) {
            return values.at(static_cast<std::size_t>(node));
        };
        auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Negative),
            interface_domain,
            contact_domain,
            mesh,
            nodal_field);
        auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker,
                          wall_marker,
                          FE::geometry::CutIntegrationSide::Positive),
            interface_domain,
            contact_domain,
            mesh,
            nodal_field);
        return interfaces::buildLevelSetGeometrySnapshot(
            std::move(interface_domain),
            {std::move(contact_domain)},
            {std::move(negative), std::move(positive)},
            mesh,
            {},
            scalar_evaluator(perturbation),
            std::move(domain_id));
    };

    const auto base_snapshot =
        build_snapshot(0.0, "functional_fd_3d_base");
    const auto plus_snapshot =
        build_snapshot(epsilon, "functional_fd_3d_plus");
    const auto minus_snapshot =
        build_snapshot(-epsilon, "functional_fd_3d_minus");

    interfaces::SnapshotVectorEvaluator
        deformation;
    deformation.value =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>& xi,
           const FE::geometry::CutQuadratureProvenance&) {
            return std::array<FE::Real, 3>{{
                translation + deformation_x_gradient * xi[0] +
                    deformation_y_gradient * xi[1] +
                    deformation_z_gradient * xi[2],
                0.0,
                0.0,
            }};
        };
    deformation.physical_gradient =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>&,
           const FE::geometry::CutQuadratureProvenance&) {
            return interfaces::SnapshotVectorGradient{{
                {{deformation_x_gradient,
                  deformation_y_gradient,
                  deformation_z_gradient}},
                {{0.0, 0.0, 0.0}},
                {{0.0, 0.0, 0.0}},
            }};
        };

    const auto central_difference = [](FE::Real plus, FE::Real minus) {
        return (plus - minus) / (FE::Real{2.0} * epsilon);
    };
    const auto relative_error = [](FE::Real actual, FE::Real expected) {
        return std::abs(actual - expected) /
               std::max({FE::Real{1.0e-12},
                         std::abs(actual),
                         std::abs(expected)});
    };
    FE::Real maximum_relative_error{0.0};
    std::size_t case_count{0u};

    for (const auto active_side : {
             FE::geometry::CutIntegrationSide::Negative,
             FE::geometry::CutIntegrationSide::Positive}) {
        SCOPED_TRACE(static_cast<int>(active_side));
        ShapeWeights parameters;
        parameters.active_side = active_side;
        parameters.interface_weight = FE::Real{1.6};
        parameters.boundary_angles.push_back(
            {wall_marker, std::numbers::pi_v<FE::Real> / FE::Real{4.0}});
        parameters.volume_weight = FE::Real{-0.7};

        const auto base =
            referenceDiscreteFunctional(
                *base_snapshot, parameters);
        const auto plus =
            referenceDiscreteFunctional(
                *plus_snapshot, parameters);
        const auto minus =
            referenceDiscreteFunctional(
                *minus_snapshot, parameters);
        const auto variation =
            referenceFirstVariation(
                *base_snapshot, parameters, deformation);

        EXPECT_EQ(variation.snapshot_revision_key,
                  base.snapshot_revision_key);
        EXPECT_EQ(variation.active_side, active_side);
        ASSERT_EQ(base.walls.size(), 1u);
        ASSERT_EQ(plus.walls.size(), 1u);
        ASSERT_EQ(minus.walls.size(), 1u);
        ASSERT_EQ(variation.walls.size(), 1u);
        EXPECT_EQ(variation.walls.front().boundary_marker, wall_marker);

        const auto check_central_difference =
            [&](FE::Real actual,
                FE::Real plus_value,
                FE::Real minus_value,
                const char* quantity) {
                const FE::Real expected =
                    central_difference(plus_value, minus_value);
                const FE::Real error = relative_error(actual, expected);
                EXPECT_LT(error, 5.0e-7)
                    << quantity << ": actual=" << actual
                    << ", central_difference=" << expected;
                maximum_relative_error =
                    std::max(maximum_relative_error, error);
            };
        check_central_difference(
            variation.interface_measure,
            plus.interface_measure,
            minus.interface_measure,
            "liquid-gas area");
        check_central_difference(
            variation.weighted_interface_measure,
            plus.weighted_interface_measure,
            minus.weighted_interface_measure,
            "liquid-gas surface energy");
        check_central_difference(
            variation.active_boundary_measure,
            plus.active_boundary_measure,
            minus.active_boundary_measure,
            "wetted-wall area");
        check_central_difference(
            variation.weighted_boundary_measure,
            plus.weighted_boundary_measure,
            minus.weighted_boundary_measure,
            "Young wall energy");
        check_central_difference(
            variation.active_volume,
            plus.active_volume,
            minus.active_volume,
            "liquid volume");
        check_central_difference(
            variation.weighted_volume,
            plus.weighted_volume,
            minus.weighted_volume,
            "volume constraint potential");
        check_central_difference(
            variation.weighted_sum,
            plus.weighted_sum,
            minus.weighted_sum,
            "total potential");

        EXPECT_DOUBLE_EQ(
            variation.walls.front().active_boundary_measure,
            variation.active_boundary_measure);
        EXPECT_DOUBLE_EQ(
            variation.walls.front().weighted_boundary_measure,
            variation.weighted_boundary_measure);
        EXPECT_NE(variation.active_volume, 0.0);
        EXPECT_NE(variation.interface_measure, 0.0);
        EXPECT_NE(variation.active_boundary_measure, 0.0);
        EXPECT_NE(variation.weighted_sum, 0.0);
        EXPECT_NEAR(
            variation.weighted_sum,
            variation.weighted_interface_measure +
                variation.weighted_boundary_measure +
                variation.weighted_volume,
            1.0e-14);
        ++case_count;
    }

    RecordProperty("functional_first_variation_3d_spatial_dimension", 3);
    RecordProperty("functional_first_variation_3d_fd_case_count",
                   case_count);
    RecordProperty(
        "functional_first_variation_3d_fd_max_relative_error",
        ::testing::PrintToString(maximum_relative_error));
}

TEST(FreeSurfaceGeometrySnapshot,
     DiscreteFunctionalExcludesGhostRuleContributions)
{
    constexpr int interface_marker = 117;
    const SingleQuadBoundaryMesh owner_mesh(
        /*marker=*/7,
        /*rank=*/0,
        /*size=*/2,
        /*owner_rank=*/0,
        /*owned=*/true);
    std::vector<std::uint64_t> owned_identities;
    interfaces::LevelSetGeometryOwnershipCollective owner_collective;
    owner_collective.rank = 0;
    owner_collective.size = 2;
    owner_collective.all_gather_owned_rule_identity_values =
        [&owned_identities](std::span<const std::uint64_t> local) {
            owned_identities.assign(local.begin(), local.end());
            return owned_identities;
        };
    owner_collective.all_gather_revision_values =
        [](std::span<const std::uint64_t> local) {
            std::vector<std::uint64_t> gathered(local.begin(), local.end());
            gathered.insert(gathered.end(), local.begin(), local.end());
            return gathered;
        };
    const auto owner_snapshot =
        interfaces::buildLevelSetGeometrySnapshot(
            distributedVerticalInterfaceWithVolumes(interface_marker),
            {},
            {},
            owner_mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "functional_owner",
            std::move(owner_collective));
    ASSERT_FALSE(owned_identities.empty());

    ShapeWeights parameters;
    parameters.interface_weight = 2.0;
    parameters.volume_weight = 3.0;
    interfaces::SnapshotVectorEvaluator
        deformation;
    deformation.value =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>&,
           const FE::geometry::CutQuadratureProvenance&) {
            return std::array<FE::Real, 3>{{0.25, 0.0, 0.0}};
        };
    deformation.physical_gradient =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>&,
           const FE::geometry::CutQuadratureProvenance&) {
            return interfaces::SnapshotVectorGradient{{
                {{0.0, 0.0, 0.0}},
                {{0.0, 0.2, 0.0}},
                {{0.0, 0.0, 0.0}},
            }};
        };
    // The values are declared measured 0-forms (D49 E4); the snapshot
    // supplies the owned rules they integrate, the layout and the counts.
    const auto owner_layout =
        shapeLayout(
            *owner_snapshot, parameters);
    const auto owner_variation =
        referenceWallAreaVariation(
            *owner_snapshot, parameters, deformation);
    EXPECT_EQ(owner_layout.snapshot_revision_key,
              owner_snapshot->revision().snapshot_revision_key);
    EXPECT_EQ(owner_layout.active_volume, 0.0);
    EXPECT_GT(ownedRuleMeasure(
                  *owner_snapshot,
                  interfaces::LevelSetGeometryRuleRole::NegativeVolume),
              0.0);
    EXPECT_GT(ownedRuleMeasure(
                  *owner_snapshot,
                  interfaces::LevelSetGeometryRuleRole::Interface),
              0.0);
    EXPECT_GT(interfaces::ownedSnapshotRulePointCount(
                  *owner_snapshot,
                  interfaces::LevelSetGeometryRuleRole::NegativeVolume),
              0u);
    EXPECT_GT(interfaces::ownedSnapshotRulePointCount(
                  *owner_snapshot,
                  interfaces::LevelSetGeometryRuleRole::Interface),
              0u);
    EXPECT_EQ(owner_variation.active_boundary_measure, 0.0);
    EXPECT_EQ(owner_variation.active_volume, 0.0);
    EXPECT_EQ(owner_variation.interface_measure, 0.0);

    const SingleQuadBoundaryMesh ghost_mesh(
        /*marker=*/7,
        /*rank=*/1,
        /*size=*/2,
        /*owner_rank=*/0,
        /*owned=*/false);
    interfaces::LevelSetGeometryOwnershipCollective ghost_collective;
    ghost_collective.rank = 1;
    ghost_collective.size = 2;
    ghost_collective.all_gather_owned_rule_identity_values =
        [&owned_identities](std::span<const std::uint64_t> local) {
            EXPECT_TRUE(local.empty());
            return owned_identities;
        };
    ghost_collective.all_gather_revision_values =
        [](std::span<const std::uint64_t> local) {
            std::vector<std::uint64_t> gathered(local.begin(), local.end());
            gathered.insert(gathered.end(), local.begin(), local.end());
            return gathered;
        };
    const auto ghost_snapshot =
        interfaces::buildLevelSetGeometrySnapshot(
            distributedVerticalInterfaceWithVolumes(interface_marker),
            {},
            {},
            ghost_mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "functional_owner",
            std::move(ghost_collective));
    const auto ghost_layout =
        shapeLayout(
            *ghost_snapshot, parameters);
    const auto ghost_variation =
        referenceWallAreaVariation(
            *ghost_snapshot, parameters, deformation);
    EXPECT_EQ(ghost_snapshot->revision().snapshot_revision_key,
              owner_snapshot->revision().snapshot_revision_key);
    EXPECT_EQ(ghost_layout.walls.size(), owner_layout.walls.size());
    EXPECT_EQ(ownedRuleMeasure(
                  *ghost_snapshot,
                  interfaces::LevelSetGeometryRuleRole::NegativeVolume),
              0.0);
    EXPECT_EQ(ownedRuleMeasure(
                  *ghost_snapshot,
                  interfaces::LevelSetGeometryRuleRole::Interface),
              0.0);
    EXPECT_EQ(interfaces::ownedSnapshotRulePointCount(
                  *ghost_snapshot,
                  interfaces::LevelSetGeometryRuleRole::NegativeVolume),
              0u);
    EXPECT_EQ(interfaces::ownedSnapshotRulePointCount(
                  *ghost_snapshot,
                  interfaces::LevelSetGeometryRuleRole::Interface),
              0u);
    EXPECT_EQ(ghost_variation.active_boundary_measure, 0.0);
    EXPECT_EQ(ghost_variation.weighted_boundary_measure, 0.0);
    RecordProperty("functional_first_variation_ghost_contribution_count", 0);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsPointOutsideParentReferenceCell)
{
    constexpr int interface_marker = 106;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(
        interface_marker, /*negative_point_x=*/2.0);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "outside_parent"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsQuadraturePointOnWrongPhase)
{
    constexpr int interface_marker = 107;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(interface_marker);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(/*sign=*/-1.0),
            "wrong_phase"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsNormalOpposedToRepresentedGradient)
{
    constexpr int interface_marker = 108;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(interface_marker);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(
                /*sign=*/1.0,
                /*gradient=*/{{-1.0, 0.0, 0.0}}),
            "wrong_normal"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsNearlyOrthogonalNormalToRepresentedGradient)
{
    constexpr int interface_marker = 125;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(interface_marker);
    try {
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(
                /*sign=*/1.0,
                /*gradient=*/{{1.0e-12, 1.0, 0.0}}),
            "nearly_orthogonal_normal");
        FAIL() << "nearly orthogonal represented normal was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("normal disagrees"),
                  std::string::npos);
    }
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsAffineLinearCornerArbitrarilyCloseToParentVertex)
{
    constexpr int interface_marker = 130;
    constexpr FE::Real corner_offset = 1.0e-10;
    const FE::Real y_gradient = std::sqrt(FE::Real{2.0});
    const SingleQuadBoundaryMesh mesh;

    auto request = interfaceRequest(interface_marker);
    interfaces::LevelSetCellCutInput input;
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Quad4;
    input.node_coordinates = {
        {{-1.0, -1.0, 0.0}},
        {{1.0, -1.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{-1.0, 1.0, 0.0}},
    };
    input.level_set_values = {
        -corner_offset,
        FE::Real{2.0} - corner_offset,
        FE::Real{2.0} + FE::Real{2.0} * y_gradient - corner_offset,
        FE::Real{2.0} * y_gradient - corner_offset,
    };
    auto cut = interfaces::cutLinearLevelSetCell2D(request, input);
    ASSERT_EQ(cut.fragments.size(), 1u);
    ASSERT_LT(cut.fragments.front().measure, 1.0e-8);
    ASSERT_GT(cut.fragments.front().measure, 1.0e-12);

    interfaces::LevelSetInterfaceDomain domain(request);
    for (auto& fragment : cut.fragments) {
        domain.addFragment(std::move(fragment));
    }
    for (auto& region : cut.volume_regions) {
        domain.addVolumeRegion(std::move(region));
    }

    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [y_gradient](
                       FE::GlobalIndex,
                       const std::array<FE::Real, 3>& xi,
                       const FE::geometry::CutQuadratureProvenance&) {
        return (xi[0] + FE::Real{1.0}) +
               y_gradient * (xi[1] + FE::Real{1.0}) - corner_offset;
    };
    scalar.reference_gradient = [y_gradient](
                                    FE::GlobalIndex,
                                    const std::array<FE::Real, 3>&,
                                    const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{
            FE::Real{1.0}, y_gradient, FE::Real{0.0}}};
    };

    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(domain),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        std::move(scalar),
        "near_vertex_linear_corner");
    ASSERT_NE(snapshot, nullptr);
    const auto interface_rules = snapshot->retainedRules(
        interfaces::LevelSetGeometryRuleRole::Interface);
    ASSERT_EQ(interface_rules.size(), 1u);
    ASSERT_FALSE(interface_rules.front()->reference_rule.points.empty());
    ASSERT_EQ(interface_rules.front()->reference_rule.points.size(),
              interface_rules.front()->physical_rule.points.size());
    const FE::Real inverse_gradient_norm =
        FE::Real{1.0} / std::sqrt(FE::Real{3.0});
    const std::array<FE::Real, 3> expected_unit_normal{{
        inverse_gradient_norm,
        y_gradient * inverse_gradient_norm,
        FE::Real{0.0},
    }};
    for (std::size_t point = 0u;
         point < interface_rules.front()->reference_rule.points.size();
         ++point) {
        for (std::size_t component = 0u; component < 3u; ++component) {
            EXPECT_NEAR(interface_rules.front()
                            ->reference_rule.points[point].normal[component],
                        expected_unit_normal[component],
                        1.0e-14);
            EXPECT_NEAR(interface_rules.front()
                            ->physical_rule.points[point].normal[component],
                        expected_unit_normal[component],
                        1.0e-14);
        }
    }
    EXPECT_EQ(snapshot->ledger().represented_phase_disagreement_count, 0u);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsDegenerateOrNonFiniteGradientAndNormal)
{
    constexpr int interface_marker = 129;
    const SingleQuadBoundaryMesh mesh;
    const auto expect_gradient_rejection =
        [&](std::array<FE::Real, 3> gradient, const char* domain_id) {
            auto scalar = verticalScalar();
            scalar.reference_gradient =
                [gradient](FE::GlobalIndex,
                           const std::array<FE::Real, 3>&,
                           const FE::geometry::CutQuadratureProvenance&) {
                    return gradient;
                };
            EXPECT_THROW(
                (void)interfaces::buildLevelSetGeometrySnapshot(
                    verticalInterfaceWithVolumes(interface_marker),
                    {},
                    {},
                    mesh,
                    snapshotPolicyWithoutBoundary(),
                    std::move(scalar),
                    domain_id),
                std::invalid_argument);
        };
    expect_gradient_rejection({{0.0, 0.0, 0.0}}, "zero_gradient");
    expect_gradient_rejection(
        {{std::numeric_limits<FE::Real>::quiet_NaN(), 0.0, 0.0}},
        "nonfinite_gradient");

    const auto expect_normal_rejection =
        [&](std::array<FE::Real, 3> normal, const char* domain_id) {
            const auto source = verticalInterfaceWithVolumes(interface_marker);
            interfaces::LevelSetInterfaceDomain defect(source.request());
            for (auto fragment : source.fragments()) {
                fragment.normal = normal;
                for (auto& point : fragment.quadrature_points) {
                    point.normal = normal;
                }
                defect.addFragment(std::move(fragment));
            }
            for (auto region : source.volumeRegions()) {
                defect.addVolumeRegion(std::move(region));
            }
            EXPECT_THROW(
                (void)interfaces::buildLevelSetGeometrySnapshot(
                    std::move(defect),
                    {},
                    {},
                    mesh,
                    snapshotPolicyWithoutBoundary(),
                    verticalScalar(),
                    domain_id),
                std::invalid_argument);
        };
    expect_normal_rejection({{0.0, 0.0, 0.0}}, "zero_normal");
    expect_normal_rejection(
        {{std::numeric_limits<FE::Real>::quiet_NaN(), 0.0, 0.0}},
        "nonfinite_normal");
    RecordProperty("invalid_gradient_normal_rejection_count", 4);
}

TEST(FreeSurfaceGeometrySnapshot,
     AcceptsZeroOneAndMultipleContactsPerSourceAndRecordsLedger)
{
    constexpr int wall_marker = 21;
    const SingleQuadBoundaryMesh mesh(
        wall_marker,
        /*rank=*/0,
        /*size=*/1,
        /*owner_rank=*/0,
        /*owned=*/true,
        FE::ElementType::Quad4,
        {},
        /*expose_opposite_face=*/true);
    struct Scenario {
        int interface_marker;
        FE::Real lower;
        FE::Real upper;
        std::size_t expected_contact_count;
        const char* label;
    };
    const std::array<Scenario, 3> scenarios{{
        {270, -0.5, 0.5, 0u, "zero"},
        {271, -1.0, 0.5, 1u, "one"},
        {272, -1.0, 1.0, 2u, "multiple"},
    }};

    std::size_t total_rule_count{0u};
    std::size_t total_contact_count{0u};
    std::size_t total_orphan_count{0u};
    std::size_t total_missing_count{0u};
    std::size_t total_stale_count{0u};
    FE::Real maximum_root_error{0.0};
    FE::Real maximum_normal_error{0.0};
    FE::Real maximum_constant_error{0.0};
    FE::Real maximum_polynomial_error{0.0};
    FE::Real maximum_scaled_polynomial_error{0.0};

    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(scenario.label);
        auto interface_domain = verticalInterfaceSegment(
            scenario.interface_marker, scenario.lower, scenario.upper);
        ASSERT_EQ(interface_domain.fragments().size(), 1u);
        const auto source_id = interface_domain.fragments().front().stable_id;
        ASSERT_NE(source_id, 0u);
        auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(scenario.interface_marker, wall_marker),
                interface_domain,
                mesh);
        EXPECT_EQ(contact_domain.summary().active_fragment_count,
                  scenario.expected_contact_count);
        for (const auto& contact : contact_domain.fragments()) {
            if (!contact.active()) {
                continue;
            }
            const auto matching_source_count = std::count_if(
                interface_domain.fragments().begin(),
                interface_domain.fragments().end(),
                [&contact](const auto& source) {
                    return source.stable_id ==
                           contact.source_interface_stable_id;
                });
            EXPECT_EQ(matching_source_count, 1);
            EXPECT_EQ(contact.source_interface_stable_id, source_id);
        }

        const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
            std::move(interface_domain),
            {std::move(contact_domain)},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            std::string("contact_cardinality_") + scenario.label);
        ASSERT_NE(snapshot, nullptr);
        const auto& ledger = snapshot->ledger();
        EXPECT_EQ(ledger.rule_count,
                  3u + scenario.expected_contact_count);
        EXPECT_EQ(ledger.contact_fragment_count,
                  scenario.expected_contact_count);
        EXPECT_EQ(ledger.referenced_surface_fragment_count,
                  scenario.expected_contact_count == 0u ? 0u : 1u);
        EXPECT_EQ(ledger.orphan_contact_fragment_count, 0u);
        EXPECT_EQ(ledger.missing_contact_fragment_count, 0u);
        EXPECT_EQ(ledger.stale_revision_count, 0u);
        EXPECT_LE(ledger.maximum_polynomial_moment_scaled_error, 1.0);

        total_rule_count += ledger.rule_count;
        total_contact_count += ledger.contact_fragment_count;
        total_orphan_count += ledger.orphan_contact_fragment_count;
        total_missing_count += ledger.missing_contact_fragment_count;
        total_stale_count += ledger.stale_revision_count;
        maximum_root_error =
            std::max(maximum_root_error, ledger.maximum_root_residual);
        maximum_normal_error = std::max(
            maximum_normal_error, ledger.maximum_normal_angular_error);
        maximum_constant_error = std::max(
            maximum_constant_error, ledger.maximum_constant_moment_error);
        maximum_polynomial_error = std::max(
            maximum_polynomial_error,
            ledger.maximum_polynomial_moment_error);
        maximum_scaled_polynomial_error = std::max(
            maximum_scaled_polynomial_error,
            ledger.maximum_polynomial_moment_scaled_error);
    }

    RecordProperty("source_contact_count_zero", 0);
    RecordProperty("source_contact_count_one", 1);
    RecordProperty("source_contact_count_multiple", 2);
    RecordProperty("geometry_ledger_rule_count",
                   static_cast<int>(total_rule_count));
    RecordProperty("geometry_ledger_contact_fragment_count",
                   static_cast<int>(total_contact_count));
    RecordProperty("geometry_ledger_orphan_contact_count",
                   static_cast<int>(total_orphan_count));
    RecordProperty("geometry_ledger_missing_contact_count",
                   static_cast<int>(total_missing_count));
    RecordProperty("geometry_ledger_stale_revision_count",
                   static_cast<int>(total_stale_count));
    RecordProperty("geometry_ledger_maximum_root_residual",
                   ::testing::PrintToString(maximum_root_error));
    RecordProperty("geometry_ledger_maximum_normal_angular_error",
                   ::testing::PrintToString(maximum_normal_error));
    RecordProperty("geometry_ledger_maximum_constant_moment_error",
                   ::testing::PrintToString(maximum_constant_error));
    RecordProperty("geometry_ledger_maximum_polynomial_moment_error",
                   ::testing::PrintToString(maximum_polynomial_error));
    RecordProperty("geometry_ledger_maximum_scaled_polynomial_moment_error",
                   ::testing::PrintToString(maximum_scaled_polynomial_error));
}

TEST(FreeSurfaceGeometrySnapshot, RejectsIncorrectConstantMoment)
{
    constexpr int interface_marker = 109;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(
        interface_marker,
        /*negative_point_x=*/-0.5,
        /*negative_weight=*/1.5);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "wrong_moment"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsIncorrectLinearPartitionMoment)
{
    constexpr int interface_marker = 120;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(
        interface_marker,
        /*negative_point_x=*/-0.25);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "wrong_linear_partition_moment"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsCompensatingPerPhaseMomentDefects)
{
    constexpr int interface_marker = 122;
    const SingleQuadBoundaryMesh mesh;
    const auto source = verticalInterfaceWithVolumes(interface_marker);
    interfaces::LevelSetInterfaceDomain defect(source.request());
    for (auto fragment : source.fragments()) {
        defect.addFragment(std::move(fragment));
    }
    for (auto region : source.volumeRegions()) {
        ASSERT_EQ(region.quadrature_points.size(), 1u);
        const FE::Real shifted_x =
            region.side == FE::geometry::CutIntegrationSide::Negative
                ? FE::Real{-0.25}
                : FE::Real{0.25};
        auto& shifted_points = region.quadrature_points.mutate();
        shifted_points.front().point[0] = shifted_x;
        shifted_points.front().parent_coordinate[0] = shifted_x;
        defect.addVolumeRegion(std::move(region));
    }
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(defect),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "compensating_phase_moment_defects"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     CertifiesQuadraticVolumeRulesFromSourceSubcells)
{
    constexpr int interface_marker = 124;
    const SingleQuadBoundaryMesh mesh;
    auto make_domain = []() {
        auto request = interfaceRequest(interface_marker);
        request.interface_quadrature_order = 1;
        request.volume_quadrature_order = 2;
        interfaces::LevelSetCellCutInput input;
        input.parent_cell = 0;
        input.element_type = FE::ElementType::Quad4;
        input.node_coordinates = {
            {{-1.0, -1.0, 0.0}},
            {{1.0, -1.0, 0.0}},
            {{1.0, 1.0, 0.0}},
            {{-1.0, 1.0, 0.0}},
        };
        input.level_set_values = {-1.0, 1.0, 1.0, -1.0};
        auto cut = interfaces::cutLinearLevelSetCell2D(request, input);
        interfaces::LevelSetInterfaceDomain domain(request);
        for (auto& fragment : cut.fragments) {
            domain.addFragment(std::move(fragment));
        }
        for (auto& region : cut.volume_regions) {
            domain.addVolumeRegion(std::move(region));
        }
        return domain;
    };

    auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        make_domain(),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        verticalScalar(),
        "source_subcell_quadratic_volume");
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(snapshot->ledger().stored_generated_moment_certificate_count,
              0u);
    EXPECT_GT(snapshot->ledger().represented_phase_point_count, 0u);
    EXPECT_EQ(snapshot->ledger().represented_phase_disagreement_count, 0u);
    std::size_t volume_rule_count = 0u;
    for (const auto& record : snapshot->rules()) {
        if (record.reference_rule.kind !=
            FE::geometry::CutQuadratureKind::Volume) {
            continue;
        }
        ++volume_rule_count;
        EXPECT_EQ(record.reference_rule.exact_polynomial_order, 2);
        EXPECT_EQ(record.moment_certificate.source,
                  interfaces::LevelSetGeometryMomentCertificateSource::
                      PiecewiseAffineGeometry);
        EXPECT_TRUE(record.moment_certificate.phase_sign_certified);
    }
    EXPECT_EQ(volume_rule_count, 2u);

    auto defect = make_domain();
    interfaces::LevelSetInterfaceDomain mutated(defect.request());
    for (auto fragment : defect.fragments()) {
        mutated.addFragment(std::move(fragment));
    }
    bool changed = false;
    for (auto region : defect.volumeRegions()) {
        if (!changed &&
            region.side == FE::geometry::CutIntegrationSide::Negative) {
            ASSERT_GE(region.quadrature_points.size(), 2u);
            ASSERT_NEAR(region.quadrature_points[0].weight,
                        region.quadrature_points[1].weight,
                        1.0e-15);
            auto& moved_points = region.quadrature_points.mutate();
            moved_points[0].point[1] += 0.05;
            moved_points[0].parent_coordinate[1] += 0.05;
            moved_points[1].point[1] -= 0.05;
            moved_points[1].parent_coordinate[1] -= 0.05;
            changed = true;
        }
        mutated.addVolumeRegion(std::move(region));
    }
    ASSERT_TRUE(changed);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(mutated),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "source_subcell_quadratic_volume_defect"),
        std::invalid_argument);

    auto swapped_source = make_domain();
    interfaces::LevelSetInterfaceDomain swapped(swapped_source.request());
    for (auto fragment : swapped_source.fragments()) {
        swapped.addFragment(std::move(fragment));
    }
    std::size_t swapped_phase_count = 0u;
    for (auto region : swapped_source.volumeRegions()) {
        region.side =
            region.side == FE::geometry::CutIntegrationSide::Negative
                ? FE::geometry::CutIntegrationSide::Positive
                : FE::geometry::CutIntegrationSide::Negative;
        ++swapped_phase_count;
        swapped.addVolumeRegion(std::move(region));
    }
    ASSERT_EQ(swapped_phase_count, 2u);
    try {
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(swapped),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "source_subcell_swapped_phase");
        FAIL() << "swapped represented phase was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find(
                      "wrong represented source phase"),
                  std::string::npos);
    }
}

TEST(FreeSurfaceGeometrySnapshot,
     RejectsInterfaceMomentDefectWithValidRootsAndMeasure)
{
    constexpr int interface_marker = 123;
    const SingleQuadBoundaryMesh mesh;
    const auto source = verticalInterfaceWithVolumes(interface_marker);
    interfaces::LevelSetInterfaceDomain defect(source.request());
    for (auto fragment : source.fragments()) {
        for (auto& point : fragment.quadrature_points) {
            point.point[1] += FE::Real{0.125};
            point.parent_coordinate[1] += FE::Real{0.125};
        }
        defect.addFragment(std::move(fragment));
    }
    for (auto region : source.volumeRegions()) {
        defect.addVolumeRegion(std::move(region));
    }
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(defect),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "interface_moment_defect"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot,
     MaterializesFullCurvedCellRuleForMappingAndMomentValidation)
{
    constexpr int interface_marker = 121;
    std::vector<std::array<FE::Real, 3>> coordinates;
    coordinates.reserve(9u);
    for (std::size_t node = 0u; node < 9u; ++node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Quad9, node);
        coordinates.push_back({{
            xi[0],
            xi[1] + FE::Real{0.1} *
                        (FE::Real{1.0} - xi[0] * xi[0]) *
                        (FE::Real{1.0} - xi[1]),
            0.0,
        }});
    }
    const SingleQuadBoundaryMesh mesh(
        /*marker=*/7,
        /*rank=*/0,
        /*size=*/1,
        /*owner_rank=*/0,
        /*owned=*/true,
        FE::ElementType::Quad9,
        std::move(coordinates));
    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [](FE::GlobalIndex,
                      const std::array<FE::Real, 3>&,
                      const FE::geometry::CutQuadratureProvenance&) {
        return FE::Real{-1.0};
    };

    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        fullNegativeCell(interface_marker),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        std::move(scalar),
        "curved_full_cell");
    const auto rules = snapshot->retainedRules(
        interfaces::LevelSetGeometryRuleRole::NegativeVolume);
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_GT(rules.front()->reference_rule.points.size(), 1u);
    EXPECT_NEAR(rules.front()->physical_rule.physical_measure,
                FE::Real{56.0} / FE::Real{15.0},
                1.0e-12);
    EXPECT_NEAR(snapshot->ledger().retained_negative_physical_volume,
                rules.front()->physical_rule.physical_measure,
                1.0e-14);
    EXPECT_EQ(snapshot->ledger().certified_rule_count, 1u);
    EXPECT_EQ(snapshot->ledger().parent_cell_moment_certificate_count, 1u);
    EXPECT_EQ(snapshot->ledger().validated_rule_polynomial_moment_count, 6u);
    EXPECT_EQ(snapshot->ledger().validated_polynomial_moment_count, 12u);
    EXPECT_LE(snapshot->ledger().maximum_polynomial_moment_scaled_error,
              1.0);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsImpossibleClaimedQuadraticOrder)
{
    constexpr int interface_marker = 110;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(
        interface_marker,
        /*negative_point_x=*/-0.5,
        /*negative_weight=*/2.0,
        /*negative_achieved_order=*/2);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "false_order"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsAchievedOrderBelowPolicy)
{
    constexpr int interface_marker = 111;
    const SingleQuadBoundaryMesh mesh;
    auto domain = verticalInterfaceWithVolumes(interface_marker);
    auto policy = snapshotPolicyWithoutBoundary();
    policy.minimum_achieved_quadrature_order = 2;
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {},
            {},
            mesh,
            policy,
            verticalScalar(),
            "insufficient_order"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsStaleAndDuplicateContactDomains)
{
    constexpr int interface_marker = 112;
    constexpr int wall_marker = 11;
    const SingleQuadBoundaryMesh mesh(wall_marker);

    auto stale_request = contactRequest(interface_marker, wall_marker);
    stale_request.source = interfaces::LevelSetInterfaceSource::fromField(
        /*field_id=*/4, /*layout_revision=*/3, /*value_revision=*/8);
    stale_request.source_value_revision = 8;
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain stale_contact(
        std::move(stale_request));
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            verticalInterfaceWithVolumes(interface_marker),
            {std::move(stale_contact)},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "stale_contact"),
        std::invalid_argument);

    auto domain = verticalInterfaceWithVolumes(interface_marker);
    const auto contact =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker), domain, mesh);
    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            std::move(domain),
            {contact, contact},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "duplicate_contact"),
        std::invalid_argument);
}

TEST(FreeSurfaceGeometrySnapshot, RejectsMissingExpectedContactTrace)
{
    constexpr int interface_marker = 118;
    constexpr int wall_marker = 11;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain missing_contact(
        contactRequest(interface_marker, wall_marker));

    EXPECT_THROW(
        (void)interfaces::buildLevelSetGeometrySnapshot(
            verticalInterfaceWithVolumes(interface_marker),
            {std::move(missing_contact)},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "missing_contact_trace"),
        std::invalid_argument);
}

TEST(LevelSetGeometrySnapshotCache,
     HoldsWeakReferencesAndEvictsOnlyAfterConsumersRelease)
{
    constexpr int interface_marker = 113;
    const SingleQuadBoundaryMesh mesh;
    std::shared_ptr<const interfaces::LevelSetGeometrySnapshot> snapshot =
        interfaces::buildLevelSetGeometrySnapshot(
            verticalInterfaceWithVolumes(interface_marker),
            {},
            {},
            mesh,
            snapshotPolicyWithoutBoundary(),
            verticalScalar(),
            "cache_lifetime");
    const auto key = snapshot->revision().snapshot_revision_key;

    interfaces::LevelSetGeometrySnapshotCache cache;
    cache.insert(snapshot);
    EXPECT_EQ(cache.find(key), snapshot);
    auto live = cache.statistics();
    EXPECT_EQ(live.live_snapshot_count, 1u);
    EXPECT_GE(live.live_resident_bytes, snapshot->residentBytes());
    EXPECT_EQ(live.hit_count, 1u);

    snapshot.reset();
    cache.evictExpired();
    EXPECT_FALSE(cache.find(key));
    const auto expired = cache.statistics();
    EXPECT_EQ(expired.live_snapshot_count, 0u);
    EXPECT_GE(expired.expired_eviction_count, 1u);
    EXPECT_EQ(expired.miss_count, 1u);
    EXPECT_GE(expired.peak_live_snapshot_count, 1u);
    RecordProperty("peak_live_snapshot_count",
                   std::to_string(expired.peak_live_snapshot_count));
    RecordProperty("peak_live_resident_bytes",
                   std::to_string(expired.peak_live_resident_bytes));
    RecordProperty("final_live_snapshot_count",
                   std::to_string(expired.live_snapshot_count));
    RecordProperty("expired_eviction_count",
                   std::to_string(expired.expired_eviction_count));
    RecordProperty("snapshot_cache_hit_count",
                   std::to_string(expired.hit_count));
    RecordProperty("snapshot_cache_miss_count",
                   std::to_string(expired.miss_count));
}

TEST(LevelSetGeometrySnapshotCache,
     RevisionKeyIncludesAuthoritativeQuadratureContent)
{
    constexpr int interface_marker = 114;
    const SingleQuadBoundaryMesh mesh;
    const auto first = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(
            interface_marker,
            /*negative_point_x=*/-0.5),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        verticalScalar(),
        "cache_content_key");
    const auto second = interfaces::buildLevelSetGeometrySnapshot(
        verticalInterfaceWithVolumes(
            interface_marker,
            /*negative_point_x=*/-0.25,
            /*negative_weight=*/2.0,
            /*negative_achieved_order=*/1,
            /*positive_point_x=*/0.25),
        {},
        {},
        mesh,
        snapshotPolicyWithoutBoundary(),
        verticalScalar(),
        "cache_content_key");
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    EXPECT_NE(first->revision().snapshot_revision_key,
              second->revision().snapshot_revision_key);
}

TEST(ProducerObservation, SnapshotContentBindsSourceObservationWithoutChangingTopology)
{
    constexpr int marker = 114;
    const SingleQuadBoundaryMesh mesh;
    const auto source = verticalInterfaceWithVolumes(marker);
    const auto baseline = interfaces::buildLevelSetGeometrySnapshot(
        source, {}, {}, mesh, snapshotPolicyWithoutBoundary(), verticalScalar(), "observation_content");
    ASSERT_TRUE(baseline);
    for (const bool change_volume : {false, true}) {
        interfaces::LevelSetInterfaceDomain changed(source.request());
        for (auto fragment : source.fragments()) {
            if (!change_volume) fragment.construction_observation =
                interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved;
            changed.addFragment(std::move(fragment));
        }
        for (auto region : source.volumeRegions()) {
            if (change_volume) region.construction_observation =
                interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved;
            changed.addVolumeRegion(std::move(region));
        }
        // A copied record is changed only to test content sensitivity. No
        // successful construction/derivative certificate is manufactured.
        const auto candidate = interfaces::buildLevelSetGeometrySnapshot(
            changed, {}, {}, mesh, snapshotPolicyWithoutBoundary(), verticalScalar(), "observation_content");
        ASSERT_TRUE(candidate);
        ASSERT_EQ(candidate->rules().size(), baseline->rules().size());
        EXPECT_NE(candidate->revision().snapshot_revision_key,
                  baseline->revision().snapshot_revision_key);
        for (std::size_t i = 0; i < candidate->rules().size(); ++i) {
            const auto& record = candidate->rules()[i];
            EXPECT_EQ(record.source_topology_key, baseline->rules()[i].source_topology_key);
            EXPECT_EQ(record.reference_rule.measure, baseline->rules()[i].reference_rule.measure);
            const bool volume = record.reference_rule.kind == FE::geometry::CutQuadratureKind::Volume;
            EXPECT_EQ(record.construction_observation,
                      volume == change_volume ? interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved
                                              : interfaces::LinearCornerStrictBranch::Unchecked);
        }
    }
}

TEST(ProducerObservation, RealNonDyadicBoundaryTracesUseBoundedArithmetic)
{
    constexpr int triangle_marker = 289, triangle_wall = 7;
    const SingleQuadBoundaryMesh triangle_mesh(
        triangle_wall, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}});
    for (const FE::Real sign : {-1.0, 1.0}) {
        const std::array<FE::Real, 3> values{{sign * 0.25, -sign, sign}};
        const auto source = linearTriangleCutDomain(triangle_marker, values);
        const auto contact =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(triangle_marker, triangle_wall), source,
                triangle_mesh);
        ASSERT_EQ(contact.fragments().size(), 1u);
        for (const auto side : {FE::geometry::CutIntegrationSide::Negative,
                                FE::geometry::CutIntegrationSide::Positive}) {
            std::size_t callback_count = 0u;
            interfaces::GeneratedActiveBoundaryScalarField field;
            field.value_at_node = [&](FE::GlobalIndex i) {
                ++callback_count;
                return values.at(static_cast<std::size_t>(i));
            };
            const auto boundary =
                interfaces::buildGeneratedActiveBoundaryDomain(
                    activeRequest(triangle_marker, triangle_wall, side),
                    source, contact, triangle_mesh, field);
            ASSERT_EQ(callback_count, 2u);
            ASSERT_EQ(boundary.fragments().size(), 1u);
            EXPECT_EQ(boundary.fragments().front().construction_observation,
                      interfaces::LinearCornerStrictBranch::Unchecked);
            record_boundary_domain(
                std::string("boundary-triangle-") +
                    (sign < 0 ? "negative-" : "positive-") +
                    (side == FE::geometry::CutIntegrationSide::Negative
                         ? "negative"
                         : "positive"),
                boundary);
        }
    }

    constexpr int tetra_marker = 290, tetra_wall = 17;
    const SingleTetraBoundaryMesh tetra_mesh(tetra_wall);
    std::size_t case_index = 0u;
    for (const auto& base_values : {
             std::array<FE::Real, 4>{{0.25, -1, -1, -1}},
             std::array<FE::Real, 4>{{0.25, 1, -1, -1}}}) {
        for (const FE::Real sign : {-1.0, 1.0}) {
            std::array<FE::Real, 4> values{};
            std::transform(base_values.begin(), base_values.end(),
                           values.begin(),
                           [sign](FE::Real value) { return sign * value; });
            const auto source = linearTetraCutDomain(tetra_marker, values);
            for (const auto& fragment : source.fragments()) {
                EXPECT_EQ(fragment.construction_observation,
                          interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
            }
            for (const auto& region : source.volumeRegions()) {
                EXPECT_EQ(region.construction_observation,
                          interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
            }
            const auto contact =
                interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                    contactRequest(tetra_marker, tetra_wall), source,
                    tetra_mesh);
            ASSERT_EQ(contact.fragments().size(), 1u);
            for (const auto side : {
                     FE::geometry::CutIntegrationSide::Negative,
                     FE::geometry::CutIntegrationSide::Positive}) {
                std::size_t callback_count = 0u;
                interfaces::GeneratedActiveBoundaryScalarField field;
                field.value_at_node = [&](FE::GlobalIndex i) {
                    ++callback_count;
                    return values.at(static_cast<std::size_t>(i));
                };
                const auto boundary =
                    interfaces::buildGeneratedActiveBoundaryDomain(
                        activeRequest(tetra_marker, tetra_wall, side), source,
                        contact, tetra_mesh, field);
                ASSERT_EQ(callback_count, 3u);
                ASSERT_EQ(boundary.fragments().size(), 1u);
                EXPECT_EQ(
                    boundary.fragments().front().construction_observation,
                    interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
                record_boundary_domain(
                    "boundary-tetra-" + std::to_string(case_index++),
                    boundary);
            }
        }
    }
}

TEST(CoefficientClassificationPolicy, LegacyWallDefaultPreservesRecords)
{
    constexpr int marker = 289, wall = 7;
    const SingleQuadBoundaryMesh mesh(
        wall, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}});
    EXPECT_EQ(interfaceRequest(marker).coefficient_classification_policy,
              interfaces::LevelSetCoefficientClassificationPolicy::
                  LegacyAbsoluteBand);
    EXPECT_EQ(contactRequest(marker, wall).coefficient_classification_policy,
              interfaces::LevelSetCoefficientClassificationPolicy::
                  LegacyAbsoluteBand);
    EXPECT_EQ(activeRequest(marker, wall,
                            FE::geometry::CutIntegrationSide::Negative)
                  .coefficient_classification_policy,
              interfaces::LevelSetCoefficientClassificationPolicy::
                  LegacyAbsoluteBand);

    for (const FE::Real sign : {-1.0, 1.0}) {
        const std::array<FE::Real, 3> values{{sign * 0.25, -sign, sign}};
        const auto source = linearTriangleCutDomain(marker, values);
        const auto contact =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(marker, wall), source, mesh);
        ASSERT_EQ(contact.fragments().size(), 1u);
        for (const auto side : {FE::geometry::CutIntegrationSide::Negative,
                                FE::geometry::CutIntegrationSide::Positive}) {
            std::size_t callback_count = 0u;
            interfaces::GeneratedActiveBoundaryScalarField field;
            field.value_at_node = [&](FE::GlobalIndex i) {
                ++callback_count;
                return values.at(static_cast<std::size_t>(i));
            };
            const auto boundary =
                interfaces::buildGeneratedActiveBoundaryDomain(
                    activeRequest(marker, wall, side), source, contact, mesh,
                    field);
            EXPECT_EQ(callback_count, 2u);
            ASSERT_EQ(boundary.fragments().size(), 1u);
            record_boundary_domain(
                std::string("boundary-triangle-") +
                    (sign < 0 ? "negative-" : "positive-") +
                    (side == FE::geometry::CutIntegrationSide::Negative
                         ? "negative"
                         : "positive"),
                boundary);
        }
    }
}

TEST(CoefficientClassificationPolicy,
     WallCutIsScaleInvariantAndRelabelsSides)
{
    constexpr int marker = 297, wall = 7;
    const auto exact = interfaces::LevelSetCoefficientClassificationPolicy::
        ExactRepresentedZero;
    const SingleQuadBoundaryMesh mesh(
        wall, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}});
    for (const FE::Real scale : {1.0, 1.0e14, 1.0e-14, 1.0e180, 1.0e-180, 1.0e308}) {
        for (const FE::Real sign : {-1.0, 1.0}) {
            SCOPED_TRACE(::testing::Message() << "scale=" << scale
                                              << " sign=" << sign);
            const std::array<FE::Real, 3> values{{sign * scale * 0.25,
                                                   -sign * scale,
                                                   sign * scale}};
            const auto source =
                linearTriangleCutDomain(marker, values, 1.0e-12, exact);
            auto contact_request = contactRequest(marker, wall);
            contact_request.coefficient_classification_policy = exact;
            const auto contact =
                interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                    contact_request, source, mesh);
            ASSERT_EQ(contact.fragments().size(), 1u);
            for (const auto side : {
                     FE::geometry::CutIntegrationSide::Negative,
                     FE::geometry::CutIntegrationSide::Positive}) {
                std::size_t callback_count = 0u;
                interfaces::GeneratedActiveBoundaryScalarField field;
                field.value_at_node = [&](FE::GlobalIndex i) {
                    ++callback_count;
                    return values.at(static_cast<std::size_t>(i));
                };
                auto active_request = activeRequest(marker, wall, side);
                active_request.coefficient_classification_policy = exact;
                const auto boundary =
                    interfaces::buildGeneratedActiveBoundaryDomain(
                        active_request, source, contact, mesh, field);
                EXPECT_EQ(callback_count, 2u);
                ASSERT_EQ(boundary.fragments().size(), 1u);
                const FE::Real expected_measure =
                    side == FE::geometry::CutIntegrationSide::Negative
                        ? (sign > 0 ? 0.8 : 0.2)
                        : (sign > 0 ? 0.2 : 0.8);
                EXPECT_NEAR(boundary.summary().measure, expected_measure,
                            1.0e-14);
            }
        }
    }
}

TEST(CoefficientClassificationPolicy,
     PolicyIdentityChangesAndMixedLinkageIsRejected)
{
    constexpr int marker = 298, wall = 7;
    const auto legacy = interfaces::LevelSetCoefficientClassificationPolicy::
        LegacyAbsoluteBand;
    const auto exact = interfaces::LevelSetCoefficientClassificationPolicy::
        ExactRepresentedZero;
    const std::array<FE::Real, 3> values{{0.25, -1.0, 1.0}};
    const SingleQuadBoundaryMesh mesh(
        wall, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}});

    const auto make_snapshot = [&](auto policy) {
        const auto source =
            linearTriangleCutDomain(marker, values, 1.0e-12, policy);
        return interfaces::buildLevelSetGeometrySnapshot(
            source, {}, {}, mesh, snapshotPolicyWithoutBoundary(),
            affineTriangleScalar(values), "coefficient_policy_identity");
    };
    const auto legacy_snapshot = make_snapshot(legacy);
    const auto exact_snapshot = make_snapshot(exact);
    ASSERT_TRUE(legacy_snapshot);
    ASSERT_TRUE(exact_snapshot);
    ASSERT_EQ(legacy_snapshot->rules().size(), exact_snapshot->rules().size());
    EXPECT_NE(legacy_snapshot->revision().snapshot_revision_key,
              exact_snapshot->revision().snapshot_revision_key);
    for (std::size_t i = 0; i < legacy_snapshot->rules().size(); ++i) {
        EXPECT_EQ(legacy_snapshot->rules()[i].reference_rule.measure,
                  exact_snapshot->rules()[i].reference_rule.measure);
        EXPECT_EQ(legacy_snapshot->rules()[i].source_topology_key,
                  exact_snapshot->rules()[i].source_topology_key);
    }

    const auto exact_source =
        linearTriangleCutDomain(marker, values, 1.0e-12, exact);
    auto exact_contact_request = contactRequest(marker, wall);
    exact_contact_request.coefficient_classification_policy = exact;
    const auto exact_contact =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            exact_contact_request, exact_source, mesh);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [values](FE::GlobalIndex i) {
        return values.at(static_cast<std::size_t>(i));
    };
    auto mixed_active_request = activeRequest(
        marker, wall, FE::geometry::CutIntegrationSide::Negative);
    mixed_active_request.coefficient_classification_policy = legacy;
    EXPECT_THROW(interfaces::buildGeneratedActiveBoundaryDomain(
                     mixed_active_request, exact_source, exact_contact, mesh,
                     field),
                 std::invalid_argument);
}

TEST(ProducerObservation, RealDyadicTriangleBoundaryCopiesRemainUnchecked)
{
    constexpr int marker = 291, wall = 7;
    const SingleQuadBoundaryMesh mesh(wall, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}});
    for (const FE::Real sign : {-1.0, 1.0}) {
        const std::array<FE::Real, 3> values{{-sign, sign, sign}};
        const auto source = linearTriangleCutDomain(marker, values);
        const auto contact = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(marker, wall), source, mesh);
        ASSERT_EQ(contact.fragments().size(), 1u);
        interfaces::GeneratedActiveBoundaryScalarField field;
        field.value_at_node = [values](FE::GlobalIndex i) { return values.at(static_cast<std::size_t>(i)); };
        std::vector<interfaces::GeneratedActiveBoundaryDomain> boundaries;
        for (const auto side : {FE::geometry::CutIntegrationSide::Negative,
                                FE::geometry::CutIntegrationSide::Positive}) {
            boundaries.push_back(interfaces::buildGeneratedActiveBoundaryDomain(
                activeRequest(marker, wall, side), source, contact, mesh, field));
            const auto copy = boundaries.back();
            ASSERT_EQ(copy.fragments().size(), 1u);
            const auto& fragment = copy.fragments().front();
            EXPECT_EQ(fragment.construction_observation, interfaces::LinearCornerStrictBranch::Unchecked);
            EXPECT_EQ(fragment.measure, 0.5);
            EXPECT_EQ(fragment.vertices.size(), 2u);
            ASSERT_EQ(fragment.quadrature_points.size(), 2u);
            EXPECT_EQ(fragment.quadrature_points[0].weight, 0.25);
            EXPECT_EQ(fragment.quadrature_points[1].weight, 0.25);
        }
        const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
            source, {contact}, boundaries, mesh, snapshotPolicyWithoutBoundary(),
            affineTriangleScalar(values), "dyadic_boundary_observation");
        ASSERT_TRUE(snapshot);
        for (const auto& record : snapshot->rules()) {
            EXPECT_EQ(record.construction_observation, interfaces::LinearCornerStrictBranch::Unchecked);
        }
        for (std::size_t selected = 0; selected < boundaries.size(); ++selected) {
            auto changed = boundaries;
            interfaces::GeneratedActiveBoundaryDomain replacement(changed[selected].request());
            for (auto fragment : changed[selected].fragments()) {
                fragment.construction_observation = interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved;
                replacement.addFragment(std::move(fragment));
            }
            changed[selected] = std::move(replacement);
            const auto content_variant = interfaces::buildLevelSetGeometrySnapshot(
                source, {contact}, changed, mesh, snapshotPolicyWithoutBoundary(),
                affineTriangleScalar(values), "dyadic_boundary_observation");
            ASSERT_TRUE(content_variant);
            EXPECT_NE(content_variant->revision().snapshot_revision_key,
                      snapshot->revision().snapshot_revision_key);
            ASSERT_EQ(content_variant->rules().size(), snapshot->rules().size());
            for (std::size_t i = 0; i < snapshot->rules().size(); ++i) {
                EXPECT_EQ(content_variant->rules()[i].source_topology_key,
                          snapshot->rules()[i].source_topology_key);
            }
        }
    }
    EXPECT_EQ(interfaces::GeneratedActiveBoundaryFragment{}.construction_observation,
              interfaces::LinearCornerStrictBranch::Unchecked);
}

TEST(ProducerObservation, RealDyadicTetraBoundaryAndSnapshotRemainUnchecked)
{
    constexpr int marker = 292, wall = 17;
    const SingleTetraBoundaryMesh mesh(wall);
    for (const FE::Real sign : {-1.0, 1.0}) {
        const std::array<FE::Real, 4> values{{-sign, -sign, sign, sign}};
        const auto source = linearTetraCutDomain(marker, values);
        const auto contact = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(marker, wall), source, mesh);
        ASSERT_EQ(contact.fragments().size(), 1u);
        interfaces::GeneratedActiveBoundaryScalarField field;
        field.value_at_node = [values](FE::GlobalIndex i) { return values.at(static_cast<std::size_t>(i)); };
        std::vector<interfaces::GeneratedActiveBoundaryDomain> boundaries;
        for (const auto side : {FE::geometry::CutIntegrationSide::Negative,
                                FE::geometry::CutIntegrationSide::Positive}) {
            boundaries.push_back(interfaces::buildGeneratedActiveBoundaryDomain(
                activeRequest(marker, wall, side), source, contact, mesh, field));
            ASSERT_EQ(boundaries.back().fragments().size(), 1u);
            const auto& fragment = boundaries.back().fragments().front();
            EXPECT_EQ(fragment.construction_observation, interfaces::LinearCornerStrictBranch::Unchecked);
            EXPECT_TRUE(fragment.measure == 0.125 || fragment.measure == 0.375);
        }
        EXPECT_EQ(boundaries[0].summary().measure + boundaries[1].summary().measure, 0.5);
        const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
            source, {contact}, boundaries, mesh, snapshotPolicyWithoutBoundary(),
            affineTetraScalar(values), "dyadic_tetra_observation");
        ASSERT_TRUE(snapshot);
        for (const auto& record : snapshot->rules()) {
            EXPECT_EQ(record.construction_observation, interfaces::LinearCornerStrictBranch::Unchecked);
        }
    }
}

TEST(ProducerObservation, PositivePieceFilteringSnapshotConstructionIsRejected)
{
    constexpr int marker = 293;
    const SingleQuadBoundaryMesh mesh(7, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}});
    for (const FE::Real sign : {-1.0, 1.0}) {
        const std::array<FE::Real, 3> values{{sign * 0.1, -sign * 0.1, sign * 1e6}};
        auto request = interfaceRequest(marker);
        request.tolerance = 0.05;
        request.volume_quadrature_order = 1;
        const interfaces::LevelSetCellCutInput input{
            .parent_cell = 0, .element_type = FE::ElementType::Triangle3,
            .node_coordinates = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}},
            .level_set_values = {values.begin(), values.end()}};
        const auto cut = interfaces::cutLinearLevelSetCell2D(request, input);
        ASSERT_TRUE(cut.supported);
        ASSERT_EQ(cut.fragments.size(), 1u);
        ASSERT_EQ(cut.volume_regions.size(), 2u);
        EXPECT_EQ(cut.construction_observation, interfaces::LinearCornerStrictBranch::ModifiedOrUnresolved);
        interfaces::LevelSetInterfaceDomain source(request);
        for (const auto& fragment : cut.fragments) source.addFragment(fragment);
        for (const auto& region : cut.volume_regions) source.addVolumeRegion(region);
        try {
            const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
                source, {}, {}, mesh, snapshotPolicyWithoutBoundary(), affineTriangleScalar(values),
                "filtered_piece_observation");
            (void)snapshot;
            FAIL() << "filtered geometry unexpectedly passed public snapshot construction";
        } catch (const std::invalid_argument& error) {
            RecordProperty(sign > 0 ? "positive_label_snapshot_rejection" : "negative_label_snapshot_rejection",
                           error.what());
        }
    }
}

TEST(GeneratedActiveBoundaryDomain,
     StripFacesUseOnlyTheirParentCellSources)
{
    using Side = FE::geometry::CutIntegrationSide;
    using Branch = interfaces::LinearCornerStrictBranch;
    constexpr int interface_marker = 151;
    constexpr int wall_marker = 21;
    const QuadStripBoundaryMesh mesh(4, wall_marker);

    // Source records are listed out of cell order, and every cell carries a
    // distinct fallback status so that each face's provenance identifies the
    // records it was built from.
    interfaces::LevelSetInterfaceDomain domain(interfaceRequest(interface_marker));
    domain.addVolumeRegion(stripFullCellRegion(3, Side::Negative, "status-3"));
    domain.addVolumeRegion(stripFullCellRegion(1, Side::Positive, "status-1"));
    auto unresolved = stripFullCellRegion(2, Side::Negative, "status-2");
    unresolved.construction_observation = Branch::ModifiedOrUnresolved;
    domain.addVolumeRegion(std::move(unresolved));
    domain.addVolumeRegion(stripFullCellRegion(0, Side::Negative, "status-0"));
    // An inactive record on cell 3 with a conflicting phase and status takes
    // no part in the phase or backend selection.  Its construction
    // observation still reaches the faces of its own parent cell, exactly as
    // with a scan of the full source list.
    auto inactive = stripFullCellRegion(3, Side::Positive, "conflicting");
    inactive.measure = 0.0;
    inactive.construction_observation = Branch::ModifiedOrUnresolved;
    domain.addVolumeRegion(std::move(inactive));
    ASSERT_FALSE(domain.volumeRegions().back().active());

    const auto contact =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker), domain, mesh);
    EXPECT_EQ(contact.summary().active_fragment_count, 0u);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex) { return FE::Real{-1.0}; };
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, Side::Negative),
        domain, contact, mesh, field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, Side::Positive),
        domain, contact, mesh, field);

    struct Expected {
        FE::MeshIndex cell;
        const char* fallback_status;
        Branch observation;
    };
    const auto check = [](const interfaces::GeneratedActiveBoundaryDomain& active,
                          const std::vector<Expected>& expected) {
        const auto by_cell = activeFragmentsByCell(active);
        ASSERT_EQ(by_cell.size(), expected.size());
        for (const auto& item : expected) {
            SCOPED_TRACE(item.cell);
            const auto found = by_cell.find(item.cell);
            ASSERT_NE(found, by_cell.end());
            const auto& fragment = *found->second;
            EXPECT_EQ(fragment.parent_face, item.cell);
            EXPECT_EQ(fragment.represented_implicit_quadrature_backend,
                      "LinearCorner");
            EXPECT_EQ(fragment.represented_implicit_fallback_status,
                      item.fallback_status);
            EXPECT_EQ(fragment.construction_observation, item.observation);
            EXPECT_TRUE(fragment.full_face_equivalent);
            EXPECT_NEAR(fragment.measure, 2.0, 1.0e-14);
        }
    };
    check(negative, {{0, "status-0", Branch::Unchecked},
                     {2, "status-2", Branch::ModifiedOrUnresolved},
                     {3, "status-3", Branch::ModifiedOrUnresolved}});
    check(positive, {{1, "status-1", Branch::Unchecked}});

    const auto partition = interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, domain, contact, mesh);
    EXPECT_EQ(partition.boundary_face_count, 4u);
    EXPECT_NEAR(partition.negative_boundary_measure, 6.0, 1.0e-14);
    EXPECT_NEAR(partition.positive_boundary_measure, 2.0, 1.0e-14);
    EXPECT_NEAR(partition.max_partition_error, 0.0, 1.0e-14);
}

TEST(GeneratedActiveBoundaryDomain,
     StripRejectsConflictingSourcesWithinOneParentCell)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int interface_marker = 152;
    constexpr int wall_marker = 22;
    const QuadStripBoundaryMesh mesh(3, wall_marker);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex) { return FE::Real{-1.0}; };
    const auto build = [&](const interfaces::LevelSetInterfaceDomain& domain) {
        const auto contact =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                contactRequest(interface_marker, wall_marker), domain, mesh);
        return interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker, wall_marker, Side::Negative),
            domain, contact, mesh, field);
    };

    // The same records spread over different cells are accepted.
    interfaces::LevelSetInterfaceDomain spread(interfaceRequest(interface_marker));
    spread.addVolumeRegion(stripFullCellRegion(0, Side::Negative, "None"));
    spread.addVolumeRegion(stripFullCellRegion(1, Side::Positive, "other"));
    spread.addVolumeRegion(stripFullCellRegion(2, Side::Negative, "None"));
    EXPECT_EQ(build(spread).fragments().size(), 2u);

    // Two fallback states on one parent cell.
    interfaces::LevelSetInterfaceDomain mixed_status(
        interfaceRequest(interface_marker));
    mixed_status.addVolumeRegion(stripFullCellRegion(1, Side::Negative, "None"));
    mixed_status.addVolumeRegion(stripFullCellRegion(0, Side::Negative, "None"));
    mixed_status.addVolumeRegion(stripFullCellRegion(2, Side::Negative, "None"));
    mixed_status.addVolumeRegion(stripFullCellRegion(1, Side::Negative, "other"));
    EXPECT_THROW((void)build(mixed_status), std::invalid_argument);

    // Two authoritative full-cell phases on one parent cell.
    interfaces::LevelSetInterfaceDomain mixed_phase(
        interfaceRequest(interface_marker));
    mixed_phase.addVolumeRegion(stripFullCellRegion(2, Side::Negative, "None"));
    mixed_phase.addVolumeRegion(stripFullCellRegion(0, Side::Negative, "None"));
    mixed_phase.addVolumeRegion(stripFullCellRegion(1, Side::Negative, "None"));
    mixed_phase.addVolumeRegion(stripFullCellRegion(2, Side::Positive, "None"));
    EXPECT_THROW((void)build(mixed_phase), std::invalid_argument);
}

TEST(GeneratedActiveBoundaryDomain,
     StripRebuildFollowsRefreshedGeometry)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int interface_marker = 153;
    constexpr int wall_marker = 23;
    const QuadStripBoundaryMesh mesh(4, wall_marker);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [](FE::GlobalIndex) { return FE::Real{-1.0}; };
    const auto build = [&](std::uint64_t geometry_revision,
                           const std::array<Side, 4>& sides) {
        auto request = interfaceRequest(interface_marker);
        request.mesh_geometry_revision = geometry_revision;
        interfaces::LevelSetInterfaceDomain domain(request);
        for (FE::MeshIndex cell = 0; cell < 4; ++cell) {
            domain.addVolumeRegion(stripFullCellRegion(
                cell, sides[static_cast<std::size_t>(cell)], "None"));
        }
        auto contact_request = contactRequest(interface_marker, wall_marker);
        contact_request.mesh_geometry_revision = geometry_revision;
        const auto contact =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                std::move(contact_request), domain, mesh);
        auto active_request =
            activeRequest(interface_marker, wall_marker, Side::Negative);
        active_request.mesh_geometry_revision = geometry_revision;
        return interfaces::buildGeneratedActiveBoundaryDomain(
            std::move(active_request), domain, contact, mesh, field);
    };
    const auto cells_of = [](const interfaces::GeneratedActiveBoundaryDomain& active) {
        std::vector<FE::MeshIndex> cells;
        for (const auto& [cell, fragment] : activeFragmentsByCell(active)) {
            (void)fragment;
            cells.push_back(cell);
        }
        return cells;
    };

    const auto initial = build(
        11u, {{Side::Negative, Side::Negative, Side::Positive, Side::Positive}});
    EXPECT_EQ(cells_of(initial), (std::vector<FE::MeshIndex>{0, 1}));
    const auto refreshed = build(
        21u, {{Side::Positive, Side::Negative, Side::Positive, Side::Negative}});
    EXPECT_EQ(cells_of(refreshed), (std::vector<FE::MeshIndex>{1, 3}));
    EXPECT_EQ(refreshed.request().mesh_geometry_revision, 21u);
    EXPECT_EQ(cells_of(initial), (std::vector<FE::MeshIndex>{0, 1}));
}

TEST(GeneratedActiveBoundaryDomain,
     StripCutFaceUsesItsOwnAuthoritativeContact)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int interface_marker = 154;
    constexpr int wall_marker = 24;
    const QuadStripBoundaryMesh mesh(3, wall_marker);

    // phi = x - 1.5: cell 0 is wet, cell 1 is cut at its midline, cell 2 is
    // dry.  Only the wall face of cell 1 has a contact point.
    interfaces::LevelSetInterfaceDomain domain(interfaceRequest(interface_marker));
    domain.addVolumeRegion(stripFullCellRegion(2, Side::Positive, "None"));
    domain.addFragment(stripVerticalFragment(1));
    domain.addVolumeRegion(stripFullCellRegion(0, Side::Negative, "None"));
    const auto contact =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker), domain, mesh);
    ASSERT_EQ(contact.summary().active_fragment_count, 1u);
    const auto& contact_fragment = contact.fragments().front();
    EXPECT_EQ(contact_fragment.parent_cell, 1);
    EXPECT_EQ(contact_fragment.parent_face, 1);

    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = [&mesh](FE::GlobalIndex node) {
        return mesh.getNodeCoordinates(node)[0] - FE::Real{1.5};
    };
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, Side::Negative),
        domain, contact, mesh, field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, Side::Positive),
        domain, contact, mesh, field);

    const auto check = [&contact_fragment](
                           const interfaces::GeneratedActiveBoundaryDomain& active,
                           FE::MeshIndex full_cell) {
        const auto by_cell = activeFragmentsByCell(active);
        ASSERT_EQ(by_cell.size(), 2u);
        ASSERT_EQ(by_cell.count(full_cell), 1u);
        ASSERT_EQ(by_cell.count(1), 1u);
        const auto& full = *by_cell.at(full_cell);
        EXPECT_TRUE(full.full_face_equivalent);
        EXPECT_TRUE(full.source_contact_stable_ids.empty());
        EXPECT_NEAR(full.measure, 2.0, 1.0e-14);
        const auto& cut = *by_cell.at(1);
        EXPECT_FALSE(cut.full_face_equivalent);
        EXPECT_NEAR(cut.measure, 1.0, 1.0e-14);
        EXPECT_EQ(cut.source_contact_stable_ids,
                  (std::vector<std::uint64_t>{contact_fragment.stable_id}));
        EXPECT_EQ(cut.source_interface_stable_ids,
                  (std::vector<std::uint64_t>{
                      contact_fragment.source_interface_stable_id}));
    };
    check(negative, 0);
    check(positive, 2);

    const auto partition = interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, domain, contact, mesh);
    EXPECT_EQ(partition.boundary_face_count, 3u);
    EXPECT_EQ(partition.orphan_source_reference_count, 0u);
    EXPECT_NEAR(partition.negative_boundary_measure, 3.0, 1.0e-14);
    EXPECT_NEAR(partition.positive_boundary_measure, 3.0, 1.0e-14);
    EXPECT_NEAR(partition.max_partition_error, 0.0, 1.0e-14);
}

TEST(FreeSurfaceGeometrySnapshot,
     StripRulesBindToTheirOwnSourcesAndParentVolumes)
{
    using Side = FE::geometry::CutIntegrationSide;
    using Role = interfaces::LevelSetGeometryRuleRole;
    using Retention = interfaces::LevelSetGeometryRetention;
    using Branch = interfaces::LinearCornerStrictBranch;
    constexpr int interface_marker = 155;
    constexpr int wall_marker = 25;
    constexpr FE::GlobalIndex cell_count = 3;
    const QuadStripBoundaryMesh mesh(cell_count, wall_marker);

    // phi = x - (1 + delta): cell 0 is wet, cell 1 keeps a wet sliver far
    // below the retained-volume fraction, and cell 2 is dry.
    constexpr FE::Real delta = 1.0e-9;
    const auto phi_at_node = [&mesh](FE::GlobalIndex node) {
        return mesh.getNodeCoordinates(node)[0] - (FE::Real{1.0} + delta);
    };
    const auto request = interfaceRequest(interface_marker);
    interfaces::LevelSetInterfaceDomain domain(request);
    std::vector<interfaces::CutInterfaceVolumeRegion> regions;
    for (FE::GlobalIndex cell = cell_count - 1; cell >= 0; --cell) {
        interfaces::LevelSetCellCutInput input;
        input.parent_cell = static_cast<FE::MeshIndex>(cell);
        input.element_type = FE::ElementType::Quad4;
        input.node_coordinates = {
            {{-1.0, -1.0, 0.0}},
            {{1.0, -1.0, 0.0}},
            {{1.0, 1.0, 0.0}},
            {{-1.0, 1.0, 0.0}},
        };
        std::vector<FE::GlobalIndex> nodes;
        mesh.getCellNodes(cell, nodes);
        for (const auto node : nodes) {
            input.level_set_values.push_back(phi_at_node(node));
        }
        auto cut = interfaces::cutLinearLevelSetCell2D(request, input);
        ASSERT_TRUE(cut.supported);
        for (auto& fragment : cut.fragments) {
            domain.addFragment(std::move(fragment));
        }
        for (auto& region : cut.volume_regions) {
            // Distinct observations show which region each record came from.
            if (cell == 2) {
                region.construction_observation = Branch::ModifiedOrUnresolved;
            }
            regions.push_back(std::move(region));
        }
    }
    // Interleave the sides so that source order differs from rule order.
    std::stable_sort(regions.begin(), regions.end(),
                     [](const auto& a, const auto& b) {
                         return static_cast<int>(a.side) > static_cast<int>(b.side);
                     });
    for (auto& region : regions) {
        domain.addVolumeRegion(std::move(region));
    }
    ASSERT_EQ(domain.cutCells().size(), 1u);
    const interfaces::LevelSetInterfaceDomain source = domain;

    auto contact = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        contactRequest(interface_marker, wall_marker), domain, mesh);
    ASSERT_EQ(contact.summary().active_fragment_count, 1u);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = phi_at_node;
    auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, Side::Negative),
        domain, contact, mesh, field);
    auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, Side::Positive),
        domain, contact, mesh, field);
    ASSERT_EQ(negative.fragments().size(), 2u);
    ASSERT_EQ(positive.fragments().size(), 2u);
    const auto active_negative = negative;
    const auto active_positive = positive;
    const auto contact_source = contact;

    interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [](FE::GlobalIndex cell,
                      const std::array<FE::Real, 3>& point,
                      const FE::geometry::CutQuadratureProvenance&) {
        return static_cast<FE::Real>(cell) +
               FE::Real{0.5} * (point[0] + FE::Real{1.0}) -
               (FE::Real{1.0} + delta);
    };
    scalar.reference_gradient =
        [](FE::GlobalIndex,
           const std::array<FE::Real, 3>&,
           const FE::geometry::CutQuadratureProvenance&) {
            return std::array<FE::Real, 3>{{0.5, 0.0, 0.0}};
        };
    interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.minimum_retained_volume_fraction = FE::Real{1.0e-8};
    const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
        std::move(domain),
        {std::move(contact)},
        {std::move(negative), std::move(positive)},
        mesh,
        policy,
        std::move(scalar),
        "strip_rule_sources");
    ASSERT_TRUE(snapshot);

    // Reference answers from front-to-back searches of the source lists.
    const auto first_with_id = [](const auto& sources, std::uint64_t id) {
        const auto found = std::find_if(
            sources.begin(), sources.end(),
            [id](const auto& candidate) { return candidate.stable_id == id; });
        return found == sources.end() ? nullptr : &*found;
    };
    const auto retained_parent = [&snapshot](Role role, FE::GlobalIndex parent) {
        return std::any_of(
            snapshot->rules().begin(), snapshot->rules().end(),
            [&](const auto& record) {
                return record.role == role &&
                       record.retention == Retention::Retained &&
                       record.reference_rule.provenance.parent_entity_global_id ==
                           parent;
            });
    };
    std::map<std::pair<Role, FE::MeshIndex>, Retention> boundary_retention;
    std::size_t volume_records = 0u;
    for (const auto& record : snapshot->rules()) {
        const auto& provenance = record.reference_rule.provenance;
        const auto id = provenance.cut_topology_revision;
        switch (record.role) {
            case Role::NegativeVolume:
            case Role::PositiveVolume: {
                ++volume_records;
                const auto* region = first_with_id(source.volumeRegions(), id);
                ASSERT_NE(region, nullptr);
                EXPECT_EQ(provenance.parent_entity, region->parent_cell);
                EXPECT_EQ(record.construction_observation,
                          region->construction_observation);
                if (provenance.parent_entity == 2) {
                    EXPECT_EQ(record.construction_observation,
                              Branch::ModifiedOrUnresolved);
                }
                break;
            }
            case Role::Interface: {
                const auto* fragment = first_with_id(source.fragments(), id);
                ASSERT_NE(fragment, nullptr);
                EXPECT_EQ(provenance.parent_entity, fragment->parent_cell);
                EXPECT_EQ(record.construction_observation,
                          fragment->construction_observation);
                EXPECT_EQ(record.source_topology_key,
                          interfaces::levelSetGeometrySourceTopologyKey(
                              *fragment, FE::ElementType::Quad4,
                              policy.tolerance));
                break;
            }
            case Role::Contact: {
                const auto* fragment =
                    first_with_id(contact_source.fragments(), id);
                ASSERT_NE(fragment, nullptr);
                EXPECT_EQ(provenance.parent_entity, fragment->parent_cell);
                break;
            }
            case Role::NegativeExteriorBoundary:
            case Role::PositiveExteriorBoundary: {
                const bool is_negative =
                    record.role == Role::NegativeExteriorBoundary;
                const auto* fragment = first_with_id(
                    is_negative ? active_negative.fragments()
                                : active_positive.fragments(),
                    id);
                ASSERT_NE(fragment, nullptr);
                EXPECT_EQ(provenance.parent_entity, fragment->parent_cell);
                EXPECT_EQ(record.construction_observation,
                          fragment->construction_observation);
                const bool expected_retained = retained_parent(
                    is_negative ? Role::NegativeVolume : Role::PositiveVolume,
                    provenance.parent_entity_global_id);
                EXPECT_EQ(record.retention,
                          expected_retained ? Retention::Retained
                                            : Retention::PrunedSmallVolume);
                boundary_retention.emplace(
                    std::make_pair(record.role, provenance.parent_entity),
                    record.retention);
                break;
            }
        }
    }
    EXPECT_EQ(volume_records, 4u);
    // Only the wet trace of the sliver cell loses its parent volume.
    const std::map<std::pair<Role, FE::MeshIndex>, Retention> expected{
        {{Role::NegativeExteriorBoundary, 0}, Retention::Retained},
        {{Role::NegativeExteriorBoundary, 1}, Retention::PrunedSmallVolume},
        {{Role::PositiveExteriorBoundary, 1}, Retention::Retained},
        {{Role::PositiveExteriorBoundary, 2}, Retention::Retained},
    };
    EXPECT_EQ(boundary_retention, expected);
}

TEST(CutQuadratureMapping, AffineRuleReusesTheJacobianOfEveryPoint)
{
    // A skewed affine tetrahedron: LinearMapping's Jacobian is the same at
    // every reference point, so the mapped rule may compute it once. Every
    // mapped point must equal the pointwise mapping bit for bit.
    const SingleTetraBoundaryMesh mesh(
        17,
        {{{0.1, -0.2, 0.05}},
         {{1.3, 0.1, -0.1}},
         {{0.2, 0.9, 0.3}},
         {{-0.1, 0.25, 1.1}}});
    const auto mapping = FE::geometry::makeCutCellGeometryMapping(mesh, 0);
    ASSERT_TRUE(mapping);
    const auto same_bits = [](FE::Real a, FE::Real b) {
        return std::bit_cast<std::uint64_t>(a) ==
               std::bit_cast<std::uint64_t>(b);
    };
    const std::vector<std::array<FE::Real, 3>> reference_points = {
        {{0.1, 0.2, 0.3}},
        {{0.6, 0.1, 0.05}},
        {{0.05, 0.05, 0.8}},
        {{0.25, 0.25, 0.25}},
    };
    for (const auto kind : {FE::geometry::CutQuadratureKind::Volume,
                            FE::geometry::CutQuadratureKind::Interface}) {
        SCOPED_TRACE(static_cast<int>(kind));
        FE::geometry::CutQuadratureRule rule;
        rule.kind = kind;
        rule.side = kind == FE::geometry::CutQuadratureKind::Volume
                        ? FE::geometry::CutIntegrationSide::Negative
                        : FE::geometry::CutIntegrationSide::Interface;
        rule.frame = FE::geometry::CutGeometryFrame::Reference;
        rule.provenance.parent_entity = 0;
        rule.measure = FE::Real{0.1};
        for (std::size_t q = 0; q < reference_points.size(); ++q) {
            FE::geometry::CutQuadraturePoint point;
            point.point = reference_points[q];
            point.parent_coordinate = reference_points[q];
            point.weight = FE::Real{0.01} * static_cast<FE::Real>(q + 1u);
            point.normal = {{0.3, 0.4, 0.5}};
            rule.points.push_back(point);
        }
        const auto mapped = FE::geometry::mapCutQuadratureRuleToPhysical(mesh, rule);
        ASSERT_EQ(mapped.points.size(), reference_points.size());
        for (std::size_t q = 0; q < reference_points.size(); ++q) {
            SCOPED_TRACE(q);
            const FE::math::Vector<FE::Real, 3> xi{reference_points[q][0],
                                                   reference_points[q][1],
                                                   reference_points[q][2]};
            const auto jacobian = mapping->jacobian(xi);
            const auto inverse = mapping->jacobian_inverse(xi);
            const auto physical = mapping->map_to_physical(xi);
            const auto& out = mapped.points[q];
            for (std::size_t i = 0; i < 3u; ++i) {
                EXPECT_TRUE(same_bits(out.physical_point[i], physical[i]));
                for (std::size_t j = 0; j < 3u; ++j) {
                    EXPECT_TRUE(same_bits(out.jacobian[i][j], jacobian(i, j)));
                    EXPECT_TRUE(same_bits(out.inverse_jacobian[i][j], inverse(i, j)));
                }
            }
            EXPECT_TRUE(same_bits(out.absolute_jacobian_determinant,
                                  std::abs(jacobian.determinant())));
            if (kind == FE::geometry::CutQuadratureKind::Volume) {
                EXPECT_TRUE(same_bits(out.physical_weight,
                                      rule.points[q].weight *
                                          std::abs(jacobian.determinant())));
            }
        }
    }
}

TEST(CutQuadratureMapping, AffineMeasureWithoutAMappingMatchesTheMappedRuleBitwise)
{
    // physicalCutQuadratureMeasure() takes the LinearMapping Jacobian of an
    // affine simplex cell without building the mapping. The measure must equal
    // the mapped rule's, which builds the mapping, bit for bit; other cells
    // keep the mapping, and the cell and node checks throw as before.
    const auto same_bits = [](FE::Real a, FE::Real b) {
        return std::bit_cast<std::uint64_t>(a) ==
               std::bit_cast<std::uint64_t>(b);
    };
    const auto volume_rule = [](const std::vector<std::array<FE::Real, 3>>& points,
                                FE::GlobalIndex parent) {
        FE::geometry::CutQuadratureRule rule;
        rule.kind = FE::geometry::CutQuadratureKind::Volume;
        rule.side = FE::geometry::CutIntegrationSide::Negative;
        rule.frame = FE::geometry::CutGeometryFrame::Reference;
        rule.provenance.parent_entity = parent;
        rule.measure = FE::Real{0.1};
        for (std::size_t q = 0; q < points.size(); ++q) {
            FE::geometry::CutQuadraturePoint point;
            point.point = points[q];
            point.parent_coordinate = points[q];
            point.weight = FE::Real{0.013} * static_cast<FE::Real>(q + 1u) + FE::Real{0.001};
            point.normal = {{0.3, 0.4, 0.5}};
            rule.points.push_back(point);
        }
        return rule;
    };

    const SingleTetraBoundaryMesh tet(
        17,
        {{{0.1, -0.2, 0.05}},
         {{1.3, 0.1, -0.1}},
         {{0.2, 0.9, 0.3}},
         {{-0.1, 0.25, 1.1}}});
    const auto tet_rule = volume_rule(
        {{{0.1, 0.2, 0.3}}, {{0.6, 0.1, 0.05}}, {{0.05, 0.05, 0.8}}, {{0.25, 0.25, 0.25}}}, 0);
    EXPECT_TRUE(same_bits(
        FE::geometry::physicalCutQuadratureMeasure(tet, tet_rule),
        FE::geometry::mapCutQuadratureRuleToPhysical(tet, tet_rule).physical_measure));

    // The point-span overload (classification-only rules) on a subset.
    const std::vector<FE::geometry::CutQuadraturePoint> subset(
        tet_rule.points.begin() + 1, tet_rule.points.end());
    auto subset_rule = tet_rule;
    subset_rule.points = subset;
    EXPECT_TRUE(same_bits(
        FE::geometry::physicalCutQuadratureMeasure(
            tet, tet_rule,
            std::span<const FE::geometry::CutQuadraturePoint>(subset.data(), subset.size())),
        FE::geometry::mapCutQuadratureRuleToPhysical(tet, subset_rule).physical_measure));

    const SingleQuadBoundaryMesh triangle(
        7, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0.1, 0.2, 0.0}}, {{1.4, -0.1, 0.0}}, {{0.3, 0.9, 0.0}}});
    const auto triangle_rule = volume_rule(
        {{{0.1, 0.2, 0.0}}, {{0.6, 0.1, 0.0}}, {{0.3, 0.3, 0.0}}}, 0);
    EXPECT_TRUE(same_bits(
        FE::geometry::physicalCutQuadratureMeasure(triangle, triangle_rule),
        FE::geometry::mapCutQuadratureRuleToPhysical(triangle, triangle_rule).physical_measure));

    // A bilinear quadrilateral keeps its mapping and per-point Jacobians.
    const SingleQuadBoundaryMesh quad(
        7, 0, 1, 0, true, FE::ElementType::Quad4,
        {{{0.0, 0.0, 0.0}}, {{1.2, 0.1, 0.0}}, {{1.4, 1.1, 0.0}}, {{-0.1, 0.9, 0.0}}});
    const auto quad_rule = volume_rule(
        {{{-0.5, -0.3, 0.0}}, {{0.2, 0.6, 0.0}}, {{0.7, -0.8, 0.0}}}, 0);
    EXPECT_TRUE(same_bits(
        FE::geometry::physicalCutQuadratureMeasure(quad, quad_rule),
        FE::geometry::mapCutQuadratureRuleToPhysical(quad, quad_rule).physical_measure));

    // Cell and node checks.
    const SingleTetraBoundaryMesh non_finite(
        17,
        {{{0.1, -0.2, 0.05}},
         {{std::numeric_limits<FE::Real>::quiet_NaN(), 0.1, -0.1}},
         {{0.2, 0.9, 0.3}},
         {{-0.1, 0.25, 1.1}}});
    EXPECT_THROW((void)FE::geometry::physicalCutQuadratureMeasure(non_finite, tet_rule),
                 std::invalid_argument);
    EXPECT_THROW((void)FE::geometry::mapCutQuadratureRuleToPhysical(non_finite, tet_rule),
                 std::invalid_argument);
    auto outside = tet_rule;
    outside.provenance.parent_entity = 3;
    EXPECT_THROW((void)FE::geometry::physicalCutQuadratureMeasure(tet, outside),
                 std::out_of_range);
    EXPECT_THROW((void)FE::geometry::mapCutQuadratureRuleToPhysical(tet, outside),
                 std::out_of_range);
}

TEST(CutQuadratureMapping, RetainedMeasuresScaleWithDimensionAndRejectSingularParents)
{
    FE::geometry::CutQuadratureRule rule;
    rule.kind = FE::geometry::CutQuadratureKind::Volume;
    rule.frame = FE::geometry::CutGeometryFrame::Reference;
    rule.provenance.parent_entity = 0;
    FE::geometry::CutQuadraturePoint point;
    point.point = {0.2, 0.2, 0.};
    point.weight = 1. / 48.;
    point.normal = {1., 0., 0.};
    rule.points = {point};

    const auto check = [&](const FE::assembly::IMeshAccess& mesh, double determinant) {
        const auto expected = point.weight * determinant;
        EXPECT_NEAR(FE::geometry::physicalCutQuadratureMeasure(mesh, rule) / expected, 1., 1.e-13);
        const auto mapped = FE::geometry::mapCutQuadratureRuleToPhysical(mesh, rule);
        EXPECT_NEAR(mapped.physical_measure / expected, 1., 1.e-13);
        const auto& sample = mapped.points.front();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double product = 0.;
                for (int k = 0; k < 3; ++k) {
                    product += sample.jacobian[i][k] * sample.inverse_jacobian[k][j];
                }
                EXPECT_NEAR(product, i == j ? 1. : 0., 1.e-13);
            }
        }
    };
    for (const double h : {1.e-8, 1.e-5, 1., 1.e5}) {
        SCOPED_TRACE(h);
        const SingleTetraBoundaryMesh tet(17, {{0., 0., 0.}, {h, 0., 0.}, {0., h, 0.}, {0., 0., h}});
        check(tet, h * h * h);
        const SingleQuadBoundaryMesh triangle(7, 0, 1, 0, true, FE::ElementType::Triangle3,
            {{0., 0., 0.}, {0., h, 0.}, {0., 0., h}});
        check(triangle, h * h);
    }
    for (const double h : {1.e-40, 1.e40}) {
        auto contact = rule;
        contact.kind = FE::geometry::CutQuadratureKind::Interface;
        contact.geometric_dimension = 1;
        contact.points.front().boundary_normal = {0., 1., 0.};
        contact.points.front().tangent = {0., 0., 1.};
        const SingleTetraBoundaryMesh tet(17, {{0., 0., 0.}, {h, 0., 0.}, {0., h, 0.}, {0., 0., h}});
        const auto mapped = FE::geometry::mapCutQuadratureRuleToPhysical(tet, contact);
        EXPECT_NEAR(mapped.physical_measure / (point.weight * h), 1., 1.e-13);
        EXPECT_DOUBLE_EQ(mapped.points.front().tangent[2], 1.);
    }
    const SingleTetraBoundaryMesh flat(17, {{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {1., 1., 0.}});
    const SingleTetraBoundaryMesh near_flat(17, {{0., 0., 0.}, {1.e8, 0., 0.}, {1.e8, 1.e-8, 0.}, {0., 0., 1.e8}});
    const SingleQuadBoundaryMesh line(7, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{0., 0., 0.}, {1., 0., 0.}, {2., 0., 0.}});
    for (const auto* mesh : std::array<const FE::assembly::IMeshAccess*, 3>{&flat, &near_flat, &line}) {
        EXPECT_THROW(FE::geometry::physicalCutQuadratureMeasure(*mesh, rule), std::invalid_argument);
        EXPECT_THROW(FE::geometry::mapCutQuadratureRuleToPhysical(*mesh, rule), std::invalid_argument);
    }
}

TEST(GeneratedActiveBoundaryDomain, FragmentsAreIndependentOfTheThreadCount)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int interface_marker = 171;
    constexpr int wall_marker = 27;
    constexpr FE::GlobalIndex cell_count = 300;
    const QuadStripBoundaryMesh mesh(cell_count, wall_marker);
    // Two interfaces across the strip: wet in (40.37, 211.81).
    const auto phi_at_node = [&mesh](FE::GlobalIndex node) {
        const FE::Real x = mesh.getNodeCoordinates(node)[0];
        return std::max(FE::Real{40.37} - x, x - FE::Real{211.81});
    };
    const auto request = interfaceRequest(interface_marker);
    interfaces::LevelSetInterfaceDomain domain(request);
    for (FE::GlobalIndex cell = 0; cell < cell_count; ++cell) {
        interfaces::LevelSetCellCutInput input;
        input.parent_cell = static_cast<FE::MeshIndex>(cell);
        input.element_type = FE::ElementType::Quad4;
        input.node_coordinates = {
            {{-1.0, -1.0, 0.0}},
            {{1.0, -1.0, 0.0}},
            {{1.0, 1.0, 0.0}},
            {{-1.0, 1.0, 0.0}},
        };
        std::vector<FE::GlobalIndex> nodes;
        mesh.getCellNodes(cell, nodes);
        for (const auto node : nodes) {
            input.level_set_values.push_back(phi_at_node(node));
        }
        auto cut = interfaces::cutLinearLevelSetCell2D(request, input);
        ASSERT_TRUE(cut.supported);
        for (auto& fragment : cut.fragments) {
            domain.addFragment(std::move(fragment));
        }
        for (auto& region : cut.volume_regions) {
            domain.addVolumeRegion(std::move(region));
        }
    }
    const auto contact =
        interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
            contactRequest(interface_marker, wall_marker), domain, mesh);
    ASSERT_EQ(contact.summary().active_fragment_count, 2u);
    interfaces::GeneratedActiveBoundaryScalarField field;
    field.value_at_node = phi_at_node;
    for (const auto side : {Side::Negative, Side::Positive}) {
        const auto serial = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker, wall_marker, side), domain,
            contact, mesh, field, 1);
        EXPECT_GT(serial.fragments().size(), 64u);
        for (const int threads : {2, 3, 4, 8}) {
            SCOPED_TRACE(threads);
            const auto threaded = interfaces::buildGeneratedActiveBoundaryDomain(
                activeRequest(interface_marker, wall_marker, side), domain,
                contact, mesh, field, threads);
            EXPECT_EQ(interfaces::compareGeneratedActiveBoundaryDomains(
                          threaded, serial),
                      "");
        }
        const auto legacy = interfaces::buildGeneratedActiveBoundaryDomain(
            activeRequest(interface_marker, wall_marker, side), domain,
            contact, mesh, field);
        EXPECT_EQ(interfaces::compareGeneratedActiveBoundaryDomains(legacy, serial),
                  "");
    }
    // A failing face raises the same exception on any thread count: a
    // non-finite level-set value on one late face.
    interfaces::GeneratedActiveBoundaryScalarField broken;
    broken.value_at_node = [&](FE::GlobalIndex node) {
        if (node == 250) {
            return std::numeric_limits<FE::Real>::quiet_NaN();
        }
        return phi_at_node(node);
    };
    for (const int threads : {1, 4}) {
        SCOPED_TRACE(threads);
        try {
            (void)interfaces::buildGeneratedActiveBoundaryDomain(
                activeRequest(interface_marker, wall_marker, Side::Negative),
                domain, contact, mesh, broken, threads);
            ADD_FAILURE() << "expected an exception";
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find("non-finite"),
                      std::string::npos);
        }
    }
}

namespace {

/// The interface and contact domains of the reference tetrahedron (wall:
/// the face z = 0) for vertex level-set @p values, and the level set.
struct TetraWallDomains {
    interfaces::LevelSetInterfaceDomain interface_domain;
    interfaces::GeneratedInterfaceBoundaryIntersectionDomain contact;
    interfaces::GeneratedActiveBoundaryScalarField field;
};

TetraWallDomains tetraWallDomains(const SingleTetraBoundaryMesh& mesh,
                                  int interface_marker,
                                  int wall_marker,
                                  const std::array<FE::Real, 4>& values)
{
    TetraWallDomains out{linearTetraCutDomain(interface_marker, values), {}, {}};
    out.contact = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
        contactRequest(interface_marker, wall_marker), out.interface_domain, mesh);
    out.field.value_at_node = [values](FE::GlobalIndex node) {
        return values.at(static_cast<std::size_t>(node));
    };
    return out;
}

} // namespace

// The wetted part of a 3D wall face is integrated to the requested order
// (free-surface audit A44: the rule was capped at degree two in 3D, so a
// cubic integrand on the wetted face was not integrated exactly).
TEST(GeneratedActiveBoundaryDomain, ThreeDimensionalWettedFaceRuleReachesTheRequestedOrder)
{
    constexpr int interface_marker = 131;
    constexpr int wall_marker = 13;
    const SingleTetraBoundaryMesh mesh(wall_marker);
    // phi = x - 1/2: the wetted part of the face is {x < 1/2, x + y < 1}.
    const auto domains = tetraWallDomains(mesh, interface_marker, wall_marker, {{-0.5, 0.5, -0.5, -0.5}});
    for (const int order : {3, 4, 5}) {
        SCOPED_TRACE(order);
        auto request = activeRequest(interface_marker, wall_marker, FE::geometry::CutIntegrationSide::Negative);
        request.quadrature_order = order;
        const auto wetted = interfaces::buildGeneratedActiveBoundaryDomain(
            request, domains.interface_domain, domains.contact, mesh, domains.field);
        ASSERT_EQ(wetted.fragments().size(), 1u);
        const auto& fragment = wetted.fragments().front();
        EXPECT_EQ(fragment.achieved_quadrature_order, order);
        FE::Real area = 0.0;
        FE::Real cubic = 0.0;
        for (const auto& qp : fragment.quadrature_points) {
            area += qp.weight;
            cubic += qp.weight * qp.point[0] * qp.point[0] * qp.point[1];
        }
        EXPECT_NEAR(area, 3.0 / 8.0, 1e-14);
        EXPECT_NEAR(cubic, 1.0 / 120.0, 1e-14);
    }
}

// A 3D interface that touches the wall face at one vertex has a contact of
// zero length: the intersection records it with a vanishing measure, which
// does not reject the geometry refresh (free-surface audit A44), and the
// wetted part of the face is empty.
TEST(GeneratedActiveBoundaryDomain, SingletonContactHasVanishingMeasureAndDoesNotRejectTheRefresh)
{
    constexpr int interface_marker = 132;
    constexpr int wall_marker = 14;
    const SingleTetraBoundaryMesh mesh(wall_marker);
    // Zero at the wall vertex 0, dry at the wall vertices 1 and 2, liquid at the apex.
    const auto domains = tetraWallDomains(mesh, interface_marker, wall_marker, {{0.0, 0.5, 0.5, -0.5}});
    ASSERT_FALSE(domains.contact.fragments().empty());
    for (const auto& fragment : domains.contact.fragments()) {
        EXPECT_FALSE(fragment.active());
        EXPECT_EQ(fragment.degeneracy,
                  interfaces::GeneratedInterfaceBoundaryIntersectionDegeneracy::VanishingMeasure);
        EXPECT_FALSE(interfaces::rejectsGeneratedContactRefresh(fragment));
    }
    const auto negative = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, FE::geometry::CutIntegrationSide::Negative),
        domains.interface_domain, domains.contact, mesh, domains.field);
    const auto positive = interfaces::buildGeneratedActiveBoundaryDomain(
        activeRequest(interface_marker, wall_marker, FE::geometry::CutIntegrationSide::Positive),
        domains.interface_domain, domains.contact, mesh, domains.field);
    EXPECT_EQ(negative.summary().measure, 0.0);
    EXPECT_GT(positive.summary().measure, 0.0);
    const auto partition = interfaces::validateGeneratedActiveBoundaryPartition(
        negative, positive, domains.interface_domain, domains.contact, mesh);
    EXPECT_LT(partition.max_partition_error, 1e-14);

    // A degenerate contact that carries measure (the interface along the
    // face) still rejects the refresh.
    interfaces::GeneratedInterfaceBoundaryIntersectionFragment tangent;
    tangent.degeneracy = interfaces::GeneratedInterfaceBoundaryIntersectionDegeneracy::TangentIntersection;
    EXPECT_TRUE(interfaces::rejectsGeneratedContactRefresh(tangent));
}

namespace {

using SnapshotPointer = std::shared_ptr<const interfaces::LevelSetGeometrySnapshot>;

/// The registered snapshot that a registry traversal with the two-term
/// predicate (interface marker and revision key) selects, or null.
SnapshotPointer firstSnapshotWithMarkerAndKey(const FE::assembly::CutIntegrationContext& context,
                                              int marker,
                                              std::uint64_t key)
{
    const auto& snapshots = context.levelSetGeometrySnapshots();
    const auto found = std::find_if(snapshots.begin(), snapshots.end(), [&](const auto& candidate) {
        return candidate != nullptr && candidate->revision().interface_marker == marker &&
               candidate->revision().snapshot_revision_key == key;
    });
    return found == snapshots.end() ? nullptr : *found;
}

/// Every lookup of @p context resolves the registered @p snapshot from its own
/// words and refuses each word changed; its contact and active-boundary
/// markers resolve it only through the bound revision.
void expectLookupsResolve(const FE::assembly::CutIntegrationContext& context,
                          const SnapshotPointer& snapshot)
{
    const auto& revision = snapshot->revision();
    const int marker = snapshot->interfaceDomain().marker();
    EXPECT_EQ(revision.interface_marker, marker);
    EXPECT_EQ(context.levelSetGeometrySnapshotForRevision(revision.snapshot_revision_key), snapshot);
    EXPECT_EQ(context.levelSetGeometrySnapshotCountForRevision(revision.snapshot_revision_key), 1u);
    EXPECT_EQ(context.levelSetGeometrySnapshotForMarker(marker), snapshot);
    EXPECT_EQ(context.levelSetGeometrySnapshotForInterfaceMarker(marker), snapshot);
    EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                  marker, revision.domain_id, revision.source_id, revision.isovalue),
              snapshot);
    EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                  marker, revision.domain_id + "_other", revision.source_id, revision.isovalue),
              nullptr);
    EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                  marker, revision.domain_id, revision.source_id + "_other", revision.isovalue),
              nullptr);
    EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                  marker, revision.domain_id, revision.source_id,
                  std::nextafter(revision.isovalue, FE::Real{1.0})),
              nullptr);

    std::vector<int> generated_markers;
    for (const auto& contact : snapshot->contactDomains()) {
        generated_markers.push_back(contact.marker());
    }
    for (const auto& active : snapshot->activeBoundaryDomains()) {
        generated_markers.push_back(active.marker());
    }
    EXPECT_EQ(generated_markers.size(), 3u);
    for (const int generated : generated_markers) {
        SCOPED_TRACE(generated);
        EXPECT_NE(generated, marker);
        EXPECT_TRUE(context.hasLevelSetGeometrySnapshotForMarker(generated));
        EXPECT_EQ(context.levelSetGeometrySnapshotForMarker(generated), snapshot);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterfaceMarker(generated), nullptr);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                      generated, revision.domain_id, revision.source_id, revision.isovalue),
                  nullptr);
    }
}

/// Runs @p check on a reference triangle and on a quadrilateral, each
/// with its snapshot builder for an interface marker.
template <class Check>
void forSimplexAndQuadSnapshots(int wall_marker, const Check& check)
{
    {
        SCOPED_TRACE("Triangle3");
        const SingleQuadBoundaryMesh mesh(
            wall_marker, 0, 1, 0, true, FE::ElementType::Triangle3,
            {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}},
            /*expose_opposite_face=*/true);
        // phi = y - 1/2 meets the wall x = 0.
        check([&](int marker) {
            return triangleCutSnapshot(mesh, marker, wall_marker, {{-0.5, -0.5, 0.5}});
        });
    }
    {
        SCOPED_TRACE("Quad4");
        const SingleQuadBoundaryMesh mesh(wall_marker);
        check([&](int marker) { return verticalCutSnapshot(mesh, marker, wall_marker); });
    }
}

} // namespace

TEST(CutIntegrationSnapshotLookup, ResolvesEveryQueryOnTwoRegisteredSnapshots)
{
    forSimplexAndQuadSnapshots(/*wall_marker=*/17, [](const auto& build) {
        constexpr int first_marker = 151;
        constexpr int second_marker = 152;
        constexpr int unbound_marker = 153;
        const auto first = build(first_marker);
        const auto second = build(second_marker);
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        const auto first_key = first->revision().snapshot_revision_key;
        const auto second_key = second->revision().snapshot_revision_key;
        ASSERT_NE(first_key, second_key);
        std::uint64_t absent_key = 1u;
        while (absent_key == first_key || absent_key == second_key) {
            ++absent_key;
        }

        FE::assembly::CutIntegrationContext context;
        EXPECT_EQ(context.levelSetGeometrySnapshotForRevision(first_key), nullptr);
        EXPECT_EQ(context.levelSetGeometrySnapshotCountForRevision(first_key), 0u);
        EXPECT_EQ(context.levelSetGeometrySnapshotForMarker(first_marker), nullptr);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterfaceMarker(first_marker), nullptr);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                      first_marker, first->revision().domain_id, first->revision().source_id,
                      first->revision().isovalue),
                  nullptr);

        context.addLevelSetGeometrySnapshot(first);
        context.addLevelSetGeometrySnapshot(second);
        ASSERT_EQ(context.levelSetGeometrySnapshots().size(), 2u);
        {
            SCOPED_TRACE("first");
            expectLookupsResolve(context, first);
        }
        {
            SCOPED_TRACE("second");
            expectLookupsResolve(context, second);
        }
        // The two snapshots share the domain, source and isovalue words; the
        // marker alone tells them apart.
        EXPECT_EQ(first->revision().domain_id, second->revision().domain_id);
        EXPECT_EQ(first->revision().source_id, second->revision().source_id);

        EXPECT_EQ(context.levelSetGeometrySnapshotForRevision(absent_key), nullptr);
        EXPECT_EQ(context.levelSetGeometrySnapshotCountForRevision(absent_key), 0u);
        EXPECT_FALSE(context.hasLevelSetGeometrySnapshotForMarker(unbound_marker));
        EXPECT_EQ(context.levelSetGeometrySnapshotForMarker(unbound_marker), nullptr);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterfaceMarker(unbound_marker), nullptr);

        // The interface-marker lookup followed by a key test selects what a
        // traversal with the two-term predicate selects, for every marker and
        // key, including the second snapshot.
        std::vector<int> markers{first_marker, second_marker, unbound_marker};
        for (const auto& snapshot : {first, second}) {
            for (const auto& contact : snapshot->contactDomains()) {
                markers.push_back(contact.marker());
            }
            for (const auto& active : snapshot->activeBoundaryDomains()) {
                markers.push_back(active.marker());
            }
        }
        std::size_t selections = 0u;
        for (const int marker : markers) {
            for (const auto key : {first_key, second_key, absent_key}) {
                SCOPED_TRACE(::testing::Message() << "marker " << marker << " key " << key);
                const auto candidate = context.levelSetGeometrySnapshotForInterfaceMarker(marker);
                const auto selected =
                    candidate != nullptr && candidate->revision().snapshot_revision_key == key
                        ? candidate
                        : nullptr;
                EXPECT_EQ(selected, firstSnapshotWithMarkerAndKey(context, marker, key));
                selections += selected != nullptr ? 1u : 0u;
            }
        }
        EXPECT_EQ(selections, 2u);
        EXPECT_EQ(firstSnapshotWithMarkerAndKey(context, second_marker, second_key), second);

        // A copy of the context resolves the same snapshots.
        const FE::assembly::CutIntegrationContext copy = context;
        EXPECT_EQ(copy.levelSetGeometrySnapshotForRevision(second_key), second);
        EXPECT_EQ(copy.levelSetGeometrySnapshotForInterfaceMarker(first_marker), first);
    });
}

TEST(CutIntegrationSnapshotLookup, RefusesASecondSnapshotOfOneRevisionKeyAndKeepsTheFirst)
{
    // Two builds of one input are two snapshots with one revision key.  The
    // key digests the interface marker and registration refuses a bound
    // marker, so two registered snapshots share a key only if two markers
    // give one 64-bit key: the count stays one and lookups keep the first.
    forSimplexAndQuadSnapshots(/*wall_marker=*/18, [](const auto& build) {
        constexpr int marker = 161;
        const auto first = build(marker);
        const auto rebuilt = build(marker);
        ASSERT_NE(first, nullptr);
        ASSERT_NE(rebuilt, nullptr);
        ASSERT_NE(first, rebuilt);
        const auto key = first->revision().snapshot_revision_key;
        ASSERT_EQ(rebuilt->revision().snapshot_revision_key, key);

        FE::assembly::CutIntegrationContext context;
        context.addLevelSetGeometrySnapshot(first);
        std::string refusal = "no exception";
        try {
            context.addLevelSetGeometrySnapshot(rebuilt);
        } catch (const std::invalid_argument& error) {
            refusal = error.what();
        }
        EXPECT_EQ(refusal, "level-set snapshot marker is already imported");
        ASSERT_EQ(context.levelSetGeometrySnapshots().size(), 1u);
        EXPECT_EQ(context.levelSetGeometrySnapshotCountForRevision(key), 1u);
        EXPECT_EQ(context.levelSetGeometrySnapshotForRevision(key), first);
        EXPECT_EQ(context.levelSetGeometrySnapshotForMarker(marker), first);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterfaceMarker(marker), first);
        EXPECT_EQ(context.levelSetGeometrySnapshotForInterface(
                      marker, first->revision().domain_id, first->revision().source_id,
                      first->revision().isovalue),
                  first);
    });
}

namespace {

using Side = FE::geometry::CutIntegrationSide;
using Role = interfaces::LevelSetGeometryRuleRole;

/// A reference triangle with its two wall faces y = 0 and x = 0 (marker
/// @p wall_marker), cut by phi = y - 1/2, which meets the wall x = 0.
SingleQuadBoundaryMesh triangleWallMesh(int wall_marker)
{
    return SingleQuadBoundaryMesh(
        wall_marker, 0, 1, 0, true, FE::ElementType::Triangle3,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}},
        /*expose_opposite_face=*/true);
}

/// The retained, rank-owned rule records of @p snapshot, by a plain filter.
std::vector<const interfaces::LevelSetGeometryRuleRecord*> ownedRetainedRecords(
    const interfaces::LevelSetGeometrySnapshot& snapshot)
{
    std::vector<const interfaces::LevelSetGeometryRuleRecord*> records;
    for (const auto& record : snapshot.rules()) {
        if (record.locally_owned &&
            record.retention == interfaces::LevelSetGeometryRetention::Retained) {
            records.push_back(&record);
        }
    }
    return records;
}

} // namespace

TEST(SnapshotRuleTraversal, ActiveSideRolesFollowTheSide)
{
    static_assert(interfaces::activeVolumeRole(Side::Negative) == Role::NegativeVolume);
    static_assert(interfaces::activeVolumeRole(Side::Positive) == Role::PositiveVolume);
    static_assert(interfaces::activeExteriorBoundaryRole(Side::Negative) ==
                  Role::NegativeExteriorBoundary);
    static_assert(interfaces::activeExteriorBoundaryRole(Side::Positive) ==
                  Role::PositiveExteriorBoundary);
    // Any side other than Negative selects the positive roles, as every
    // adopted ternary did.
    EXPECT_EQ(interfaces::activeVolumeRole(Side::Interface), Role::PositiveVolume);
    EXPECT_EQ(interfaces::activeExteriorBoundaryRole(Side::Interface),
              Role::PositiveExteriorBoundary);
}

TEST(SnapshotRuleTraversal, VisitsTheOwnedRetainedRulesInRuleOrderOnBothCellKinds)
{
    forSimplexAndQuadSnapshots(/*wall_marker=*/21, [](const auto& build) {
        const auto snapshot = build(171);
        ASSERT_NE(snapshot, nullptr);
        std::vector<const interfaces::LevelSetGeometryRuleRecord*> visited;
        interfaces::forEachOwnedRetainedRule(
            *snapshot,
            [&](const interfaces::LevelSetGeometryRuleRecord& record) { visited.push_back(&record); });
        EXPECT_EQ(visited, ownedRetainedRecords(*snapshot));
        EXPECT_FALSE(visited.empty());
        for (const auto role : {Role::NegativeVolume, Role::PositiveVolume, Role::Interface,
                                Role::NegativeExteriorBoundary, Role::PositiveExteriorBoundary,
                                Role::Contact}) {
            std::size_t points = 0u;
            for (const auto* record : visited) {
                points += record->role == role ? record->physical_rule.points.size() : 0u;
            }
            EXPECT_EQ(interfaces::ownedSnapshotRulePointCount(*snapshot, role), points);
        }
    });

    // Pruned rules are skipped: the liquid phi = y - 2^-29 < 0 of the unit
    // triangle is pruned with its interface, contact and wall rules.
    const SingleQuadBoundaryMesh mesh = triangleWallMesh(13);
    const FE::Real delta = std::ldexp(FE::Real{1.0}, -29);
    interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.minimum_retained_volume_fraction =
        FE::assembly::CutIntegrationContext::minGeneratedCutVolumeFraction();
    policy.interface_retention_side = Side::Negative;
    const auto pruned = triangleCutSnapshot(mesh, 181, 13, {{-delta, -delta, 1.0 - delta}}, policy);
    ASSERT_NE(pruned, nullptr);
    std::size_t pruned_count = 0u;
    for (const auto& record : pruned->rules()) {
        pruned_count +=
            record.retention == interfaces::LevelSetGeometryRetention::PrunedSmallVolume ? 1u : 0u;
    }
    EXPECT_GT(pruned_count, 0u);
    std::vector<const interfaces::LevelSetGeometryRuleRecord*> visited;
    interfaces::forEachOwnedRetainedRule(
        *pruned, [&](const auto& record) { visited.push_back(&record); });
    EXPECT_EQ(visited, ownedRetainedRecords(*pruned));
    EXPECT_EQ(visited.size() + pruned_count, pruned->rules().size());
}

TEST(SnapshotRuleTraversal, ListsTheBoundaryMarkersOfTheActiveSide)
{
    constexpr int wall_marker = 23;
    forSimplexAndQuadSnapshots(wall_marker, [](const auto& build) {
        const auto snapshot = build(173);
        ASSERT_NE(snapshot, nullptr);
        EXPECT_EQ(interfaces::snapshotBoundaryMarkers(*snapshot), std::vector<int>{wall_marker});
        const interfaces::SnapshotMarkerTexts texts{
            .exterior_boundary_rule_without_marker = "exterior rule without marker",
            .contact_rule_without_marker = "contact rule without marker"};
        for (const auto side : {Side::Negative, Side::Positive}) {
            EXPECT_EQ(interfaces::activeSideBoundaryMarkers(*snapshot, side, {}, texts),
                      std::vector<int>{wall_marker});
            const std::vector<int> declared{40, wall_marker, 3, 40};
            EXPECT_EQ(interfaces::activeSideBoundaryMarkers(*snapshot, side, declared, texts),
                      (std::vector<int>{3, wall_marker, 40}));
        }
    });
}

TEST(SnapshotRuleTraversal, InterfaceNormalLengthIsTwiceTheCellOverTheInterfaceMeasure)
{
    // The unit square cut by x = 1/2 (|K| = 1, |G| = 1) and the reference
    // triangle cut by y = 1/2 (|K| = 1/2, |G| = 1/2): h_n = 2 |K| / |G| = 2.
    forSimplexAndQuadSnapshots(/*wall_marker=*/25, [](const auto& build) {
        const auto snapshot = build(175);
        ASSERT_NE(snapshot, nullptr);
        // One cell: its measure is the sum of its two phase volumes.
        const FE::Real cell_measure = snapshot->ledger().unpruned_negative_physical_volume +
                                      snapshot->ledger().unpruned_positive_physical_volume;
        std::size_t interface_rules = 0u;
        interfaces::forEachOwnedRetainedRule(*snapshot, [&](const auto& record) {
            if (record.role != Role::Interface) {
                return;
            }
            ++interface_rules;
            const FE::Real length = interfaces::interfaceNormalLength(cell_measure, record);
            EXPECT_EQ(length, FE::Real{2.0} * cell_measure / record.physical_rule.physical_measure);
            EXPECT_NEAR(length, 2.0, 1.0e-14);
        });
        EXPECT_EQ(interface_rules, 1u);
    });
}

namespace {

// The test law: at a BoundarySubset point coefficient 0 times the conormal
// component; at an ExteriorBoundary point the tag word times |u_t|^2.  It
// counts its calls and checks that the field values are the frame's.
std::size_t g_test_law_calls = 0u;
bool g_test_law_fields_match = true;

void testPointLaw(const interfaces::SnapshotPointFrame& frame,
                  const interfaces::SnapshotLawInputs& inputs,
                  std::span<FE::Real> outputs)
{
    ++g_test_law_calls;
    if (frame.kind == interfaces::SnapshotFrameKind::BoundarySubset) {
        g_test_law_fields_match =
            g_test_law_fields_match && frame.exterior_boundary == nullptr &&
            std::equal(inputs.fields.begin(), inputs.fields.end(),
                       frame.boundary_subset->field_value.begin(),
                       frame.boundary_subset->field_value.end());
        outputs[0] = inputs.coefficients[0] * frame.boundary_subset->conormal_component;
        return;
    }
    g_test_law_fields_match =
        g_test_law_fields_match && frame.boundary_subset == nullptr &&
        std::equal(inputs.fields.begin(), inputs.fields.end(),
                   frame.exterior_boundary->field_value.begin(),
                   frame.exterior_boundary->field_value.end());
    outputs[1] = static_cast<FE::Real>(inputs.tags) * frame.exterior_boundary->tangential_squared;
}

constexpr interfaces::SnapshotSampleTexts kTestSampleTexts{
    .incomplete_revision = "incomplete revision",
    .inactive_side = "inactive side",
    .missing_field = "missing field",
    .mismatched_rule_points = "mismatched rule points",
    .invalid_exterior_boundary_geometry = "invalid exterior geometry",
    .degenerate_exterior_boundary_normal = "degenerate exterior normal",
    .nonfinite_exterior_boundary_field = "nonfinite exterior field",
    .nonfinite_tangential_part = "nonfinite tangential part",
    .invalid_boundary_subset_geometry = "invalid subset geometry",
    .degenerate_boundary_subset_normal = "degenerate subset normal",
    .degenerate_conormal = "degenerate conormal",
    .degenerate_tangent = "degenerate tangent",
    .nonfinite_boundary_subset_field = "nonfinite subset field",
};

/// Every frame quantity of both frames, a squared norm, the law outputs and
/// their absolute value, with the conormal component as census quantity.
interfaces::SnapshotSampleSpec testSampleSpec(Side side,
                                              int wall_marker,
                                              const interfaces::SnapshotVectorEvaluator& field)
{
    using Q = interfaces::SnapshotFrameQuantity;
    using K = interfaces::SampleMomentKind;
    constexpr auto subset = interfaces::SnapshotFrameKind::BoundarySubset;
    constexpr auto exterior = interfaces::SnapshotFrameKind::ExteriorBoundary;
    interfaces::SnapshotSampleSpec spec;
    spec.active_side = side;
    spec.markers = {{.marker = wall_marker - 1, .tags = 5u, .coefficients = {7.0}},
                    {.marker = wall_marker, .tags = 3u, .coefficients = {-2.0}}};
    spec.field = &field;
    for (const auto quantity : {Q::Point, Q::Normal, Q::BoundaryNormal, Q::Cosine,
                                Q::InteriorCosine, Q::InteriorAngle, Q::Conormal, Q::Tangent,
                                Q::FieldValue, Q::ConormalComponent}) {
        spec.moments.push_back({subset, interfaces::frameQuantity(quantity), K::Integral});
    }
    spec.moments.push_back({subset, interfaces::frameQuantity(Q::ConormalComponent), K::SquaredNorm});
    spec.moments.push_back({subset, interfaces::lawOutput(0), K::Integral});
    spec.moments.push_back({subset, interfaces::lawOutput(0), K::AbsoluteIntegral});
    for (const auto quantity : {Q::Point, Q::BoundaryNormal, Q::FieldValue, Q::NormalComponent,
                                Q::TangentialPart, Q::TangentialSquared, Q::TangentialMagnitude}) {
        spec.moments.push_back({exterior, interfaces::frameQuantity(quantity), K::Integral});
    }
    spec.moments.push_back({exterior, interfaces::frameQuantity(Q::FieldValue), K::SquaredNorm});
    spec.moments.push_back({exterior, interfaces::lawOutput(1), K::Integral});
    spec.census_quantity = interfaces::frameQuantity(Q::ConormalComponent);
    spec.law = &testPointLaw;
    spec.law_output_count = 2u;
    spec.texts = kTestSampleTexts;
    return spec;
}

/// The expected means of testSampleSpec at a uniform field: the contact
/// point's frame and the (measure-weighted) exterior-boundary means.
struct ExpectedSampleMeans {
    std::array<FE::Real, 3> point{};
    std::array<FE::Real, 3> normal{};
    std::array<FE::Real, 3> boundary_normal{};
    std::array<FE::Real, 3> tangent{};
    FE::Real conormal_component{0.0};
    FE::Real exterior_measure{0.0};
    std::array<FE::Real, 3> exterior_boundary_normal{};
    FE::Real normal_component{0.0};
    std::array<FE::Real, 3> tangential_part{};
    FE::Real tangential_squared{0.0};
    FE::Real tangential_magnitude{0.0};
    interfaces::SignCensus census{interfaces::SignCensus::Absent};
};

void expectSampleMeans(const interfaces::SnapshotSampleSummary::Marker& marker,
                       const ExpectedSampleMeans& expected,
                       const std::array<FE::Real, 3>& field,
                       std::size_t exterior_points)
{
    constexpr FE::Real tolerance = 1.0e-14;
    std::size_t index = 0u;
    const auto next = [&]() {
        EXPECT_TRUE(marker.means.at(index).has_value()) << "mean " << index;
        return marker.means.at(index++).value_or(std::numeric_limits<FE::Real>::quiet_NaN());
    };
    const auto expect_vector = [&](const std::array<FE::Real, 3>& value) {
        for (const auto component : value) {
            EXPECT_NEAR(next(), component, tolerance) << "mean " << index - 1u;
        }
    };
    EXPECT_EQ(marker.point_counts[0], 1u);
    EXPECT_NEAR(marker.measures[0], 1.0, tolerance);
    EXPECT_EQ(marker.point_counts[1], exterior_points);
    EXPECT_NEAR(marker.measures[1], expected.exterior_measure, tolerance);
    const std::array<FE::Real, 3> conormal = expected.normal;  // c = 0 here
    expect_vector(expected.point);
    expect_vector(expected.normal);
    expect_vector(expected.boundary_normal);
    EXPECT_NEAR(next(), 0.0, tolerance);                       // c
    EXPECT_NEAR(next(), 0.0, tolerance);                       // -c
    EXPECT_NEAR(next(), std::numbers::pi_v<FE::Real> / 2.0, tolerance);
    expect_vector(conormal);
    expect_vector(expected.tangent);
    expect_vector(field);
    EXPECT_NEAR(next(), expected.conormal_component, tolerance);
    EXPECT_NEAR(next(), expected.conormal_component * expected.conormal_component, tolerance);
    EXPECT_NEAR(next(), -2.0 * expected.conormal_component, tolerance);
    EXPECT_NEAR(next(), 2.0 * std::abs(expected.conormal_component), tolerance);
    index += 3u;  // the mean exterior point depends on the quadrature
    expect_vector(expected.exterior_boundary_normal);
    expect_vector(field);
    EXPECT_NEAR(next(), expected.normal_component, tolerance);
    expect_vector(expected.tangential_part);
    EXPECT_NEAR(next(), expected.tangential_squared, tolerance);
    EXPECT_NEAR(next(), expected.tangential_magnitude, tolerance);
    EXPECT_NEAR(next(), field[0] * field[0] + field[1] * field[1], tolerance);
    EXPECT_NEAR(next(), 3.0 * expected.tangential_squared, tolerance);
    EXPECT_EQ(index, marker.means.size());
    EXPECT_EQ(marker.census, expected.census);
}

} // namespace

TEST(SnapshotSampling, BuildsFramesMomentsAndTheCensusOnBothSidesOfBothCellKinds)
{
    constexpr int wall_marker = 27;
    const std::array<FE::Real, 3> u{{0.25, 0.5, 0.0}};
    interfaces::SnapshotVectorEvaluator field;
    field.value = [u](FE::GlobalIndex, const std::array<FE::Real, 3>&,
                      const FE::geometry::CutQuadratureProvenance&) { return u; };
    const SingleQuadBoundaryMesh quad_mesh(wall_marker);
    const SingleQuadBoundaryMesh triangle_mesh = triangleWallMesh(wall_marker);
    const auto quad = verticalCutSnapshot(quad_mesh, 191, wall_marker);
    const auto triangle = triangleCutSnapshot(triangle_mesh, 193, wall_marker, {{-0.5, -0.5, 0.5}});
    ASSERT_NE(quad, nullptr);
    ASSERT_NE(triangle, nullptr);
    const FE::Real third = FE::Real{1.0} / FE::Real{3.0};
    struct Case {
        const char* name;
        const interfaces::LevelSetGeometrySnapshot* snapshot;
        Side side;
        Role exterior_role;
        ExpectedSampleMeans expected;
    };
    // Quad: the bottom wall (n_b = -e_y) of the unit square, the interface
    // x = 1/2 with its normal +e_x.  Triangle: the walls y = 0 and x = 0 of
    // the reference triangle, the interface y = 1/2 with its normal +e_y.
    const std::vector<Case> cases{
        {"Quad4 Negative", quad.get(), Side::Negative, Role::NegativeExteriorBoundary,
         {{{0.5, 0, 0}}, {{1, 0, 0}}, {{0, -1, 0}}, {{0, 0, 1}}, 0.25, 0.5, {{0, -1, 0}}, -0.5,
          {{0.25, 0, 0}}, 0.0625, 0.25, interfaces::SignCensus::Positive}},
        {"Quad4 Positive", quad.get(), Side::Positive, Role::PositiveExteriorBoundary,
         {{{0.5, 0, 0}}, {{-1, 0, 0}}, {{0, -1, 0}}, {{0, 0, -1}}, -0.25, 0.5, {{0, -1, 0}}, -0.5,
          {{0.25, 0, 0}}, 0.0625, 0.25, interfaces::SignCensus::Negative}},
        {"Triangle3 Negative", triangle.get(), Side::Negative, Role::NegativeExteriorBoundary,
         {{{0, 0.5, 0}}, {{0, 1, 0}}, {{-1, 0, 0}}, {{0, 0, -1}}, 0.5, 1.5,
          {{-third, -2.0 * third, 0}}, -0.625 / 1.5, {{0.25 / 1.5, 0.25 / 1.5, 0}},
          0.1875 / 1.5, third, interfaces::SignCensus::Positive}},
        {"Triangle3 Positive", triangle.get(), Side::Positive, Role::PositiveExteriorBoundary,
         {{{0, 0.5, 0}}, {{0, -1, 0}}, {{-1, 0, 0}}, {{0, 0, 1}}, -0.5, 0.5, {{-1, 0, 0}}, -0.25,
          {{0, 0.5, 0}}, 0.25, 0.5, interfaces::SignCensus::Negative}},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        g_test_law_calls = 0u;
        g_test_law_fields_match = true;
        const auto spec = testSampleSpec(c.side, wall_marker, field);
        auto samples = interfaces::sampleSnapshot(*c.snapshot, spec);
        const std::size_t exterior_points =
            interfaces::ownedSnapshotRulePointCount(*c.snapshot, c.exterior_role);
        EXPECT_EQ(g_test_law_calls, 1u + exterior_points);
        EXPECT_TRUE(g_test_law_fields_match);
        ASSERT_EQ(samples.markers.size(), 2u);
        EXPECT_EQ(samples.moments.size(), spec.moments.size());
        ASSERT_TRUE(samples.census_frame.has_value());
        // The marker the snapshot does not touch has empty samples.
        const auto& untouched = samples.markers.front();
        EXPECT_EQ(untouched.marker, wall_marker - 1);
        EXPECT_EQ(untouched.point_counts, (std::array<std::uint64_t, 2>{}));
        EXPECT_TRUE(std::all_of(untouched.sums.begin(), untouched.sums.end(),
                                [](FE::Real sum) { return sum == 0.0; }));
        EXPECT_EQ(samples.markers.back().census_above + samples.markers.back().census_below, 1u);
        // One rank: the reduction changes no bit.
        const auto local = samples;
        interfaces::reduceSnapshotSamples(samples, FE::systems::CollectiveCommunicator{});
        for (std::size_t m = 0u; m < samples.markers.size(); ++m) {
            EXPECT_EQ(samples.markers[m].point_counts, local.markers[m].point_counts);
            EXPECT_EQ(samples.markers[m].census_above, local.markers[m].census_above);
            EXPECT_EQ(samples.markers[m].census_below, local.markers[m].census_below);
            for (std::size_t k = 0u; k < samples.markers[m].sums.size(); ++k) {
                EXPECT_EQ(std::bit_cast<std::uint64_t>(samples.markers[m].sums[k]),
                          std::bit_cast<std::uint64_t>(local.markers[m].sums[k]));
            }
        }
        const auto summary = interfaces::finalizeSnapshotSamples(samples);
        ASSERT_EQ(summary.markers.size(), 2u);
        EXPECT_TRUE(std::all_of(summary.markers.front().means.begin(),
                                summary.markers.front().means.end(),
                                [](const auto& mean) { return !mean.has_value(); }));
        EXPECT_EQ(summary.markers.front().census, interfaces::SignCensus::Absent);
        expectSampleMeans(summary.markers.back(), c.expected, u, exterior_points);

        // A zero field: every conormal component is zero, so no point is
        // above or below and the census is Zero.
        interfaces::SnapshotVectorEvaluator zero;
        zero.value = [](FE::GlobalIndex, const std::array<FE::Real, 3>&,
                        const FE::geometry::CutQuadratureProvenance&) {
            return std::array<FE::Real, 3>{};
        };
        const auto still = interfaces::sampleSnapshot(
            *c.snapshot, testSampleSpec(c.side, wall_marker, zero));
        EXPECT_EQ(still.markers.back().census_above, 0u);
        EXPECT_EQ(still.markers.back().census_below, 0u);
        EXPECT_EQ(interfaces::finalizeSnapshotSamples(still).markers.back().census,
                  interfaces::SignCensus::Zero);
    }
}

TEST(SnapshotSampling, ThrowsTheCallersTextsAndRejectsMalformedSpecifications)
{
    constexpr int wall_marker = 29;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    const auto snapshot = verticalCutSnapshot(mesh, 195, wall_marker);
    ASSERT_NE(snapshot, nullptr);
    interfaces::SnapshotVectorEvaluator field;
    field.value = [](FE::GlobalIndex, const std::array<FE::Real, 3>&,
                     const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{0.25, 0.0, 0.0}};
    };
    const auto text_of = [&](const interfaces::SnapshotSampleSpec& spec) {
        try {
            (void)interfaces::sampleSnapshot(*snapshot, spec);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("no exception");
    };
    auto spec = testSampleSpec(Side::Negative, wall_marker, field);
    EXPECT_EQ(text_of(spec), "no exception");
    spec.active_side = Side::Interface;
    EXPECT_EQ(text_of(spec), "inactive side");
    spec = testSampleSpec(Side::Negative, wall_marker, field);
    spec.field = nullptr;
    EXPECT_EQ(text_of(spec), "missing field");
    const interfaces::SnapshotVectorEvaluator no_value;
    spec.field = &no_value;
    EXPECT_EQ(text_of(spec), "missing field");
    spec.markers.clear();  // no marker needs the field
    EXPECT_EQ(text_of(spec), "no exception");

    interfaces::SnapshotVectorEvaluator nonfinite;
    nonfinite.value = [](FE::GlobalIndex, const std::array<FE::Real, 3>&,
                         const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{std::numeric_limits<FE::Real>::infinity(), 0.0, 0.0}};
    };
    spec = testSampleSpec(Side::Negative, wall_marker, nonfinite);
    const auto first_role = [&]() {
        for (const auto& record : snapshot->rules()) {
            if (record.role == Role::Contact || record.role == Role::NegativeExteriorBoundary) {
                return record.role;
            }
        }
        return Role::Interface;
    }();
    EXPECT_EQ(text_of(spec), first_role == Role::Contact ? "nonfinite subset field"
                                                         : "nonfinite exterior field");

    spec = testSampleSpec(Side::Negative, wall_marker, field);
    std::swap(spec.markers.front(), spec.markers.back());
    EXPECT_THROW((void)interfaces::sampleSnapshot(*snapshot, spec), std::invalid_argument);
    spec = testSampleSpec(Side::Negative, wall_marker, field);
    spec.moments.push_back({interfaces::SnapshotFrameKind::ExteriorBoundary,
                            interfaces::frameQuantity(interfaces::SnapshotFrameQuantity::Conormal),
                            interfaces::SampleMomentKind::Integral});
    EXPECT_THROW((void)interfaces::sampleSnapshot(*snapshot, spec), std::invalid_argument);
    spec = testSampleSpec(Side::Negative, wall_marker, field);
    spec.moments.push_back({interfaces::SnapshotFrameKind::BoundarySubset,
                            interfaces::lawOutput(2), interfaces::SampleMomentKind::Integral});
    EXPECT_THROW((void)interfaces::sampleSnapshot(*snapshot, spec), std::invalid_argument);
    spec = testSampleSpec(Side::Negative, wall_marker, field);
    spec.moments.push_back({interfaces::SnapshotFrameKind::BoundarySubset,
                            interfaces::frameQuantity(interfaces::SnapshotFrameQuantity::Tangent),
                            interfaces::SampleMomentKind::AbsoluteIntegral});
    EXPECT_THROW((void)interfaces::sampleSnapshot(*snapshot, spec), std::invalid_argument);
    spec = testSampleSpec(Side::Negative, wall_marker, field);
    spec.law = nullptr;
    EXPECT_THROW((void)interfaces::sampleSnapshot(*snapshot, spec), std::invalid_argument);
}

TEST(SnapshotSampling, FinalisesMeansWithTheReciprocalMeasureAndEveryCensusOutcome)
{
    using interfaces::SignCensus;
    interfaces::SnapshotSampleAccumulators samples;
    samples.moments = {
        {interfaces::SnapshotFrameKind::BoundarySubset,
         interfaces::frameQuantity(interfaces::SnapshotFrameQuantity::Point),
         interfaces::SampleMomentKind::Integral},
        {interfaces::SnapshotFrameKind::ExteriorBoundary,
         interfaces::frameQuantity(interfaces::SnapshotFrameQuantity::TangentialPart),
         interfaces::SampleMomentKind::SquaredNorm}};
    samples.census_frame = interfaces::SnapshotFrameKind::BoundarySubset;
    // Measures and sums for which the reciprocal product and the quotient
    // differ in the last bit, so the means show which one is taken.
    const FE::Real measure = 0.7;
    ASSERT_NE(std::bit_cast<std::uint64_t>(1.103 * (FE::Real{1.0} / measure)),
              std::bit_cast<std::uint64_t>(1.103 / measure));
    ASSERT_NE(std::bit_cast<std::uint64_t>(0.303 * (FE::Real{1.0} / 1.3)),
              std::bit_cast<std::uint64_t>(0.303 / 1.3));
    const auto marker = [&](int id, FE::Real subset_measure, std::uint64_t above,
                            std::uint64_t below) {
        interfaces::SnapshotSampleAccumulators::Marker entry;
        entry.marker = id;
        entry.point_counts = {{above + below + 2u, 4u}};
        entry.measures = {{subset_measure, 1.3}};
        entry.sums = {1.103, -0.234, 0.164, 0.303};
        entry.census_above = above;
        entry.census_below = below;
        return entry;
    };
    samples.markers = {marker(1, measure, 2, 1), marker(2, measure, 2, 0), marker(3, measure, 0, 3),
                       marker(4, measure, 0, 0), marker(5, 0.0, 2, 1),
                       marker(6, std::numeric_limits<FE::Real>::quiet_NaN(), 2, 0)};
    const auto summary = interfaces::finalizeSnapshotSamples(samples);
    ASSERT_EQ(summary.markers.size(), 6u);
    const std::array<SignCensus, 6> census{{SignCensus::Mixed, SignCensus::Positive,
                                            SignCensus::Negative, SignCensus::Zero,
                                            SignCensus::Absent, SignCensus::Absent}};
    for (std::size_t m = 0u; m < summary.markers.size(); ++m) {
        SCOPED_TRACE(m);
        const auto& entry = summary.markers[m];
        EXPECT_EQ(entry.marker, samples.markers[m].marker);
        EXPECT_EQ(entry.census, census[m]);
        ASSERT_EQ(entry.means.size(), 4u);
        const FE::Real inverse = FE::Real{1.0} / samples.markers[m].measures[0];
        for (std::size_t k = 0u; k < 3u; ++k) {
            if (m < 4u) {
                ASSERT_TRUE(entry.means[k].has_value());
                EXPECT_EQ(std::bit_cast<std::uint64_t>(*entry.means[k]),
                          std::bit_cast<std::uint64_t>(samples.markers[m].sums[k] * inverse));
            } else {
                EXPECT_FALSE(entry.means[k].has_value());
            }
        }
        ASSERT_TRUE(entry.means[3].has_value());
        EXPECT_EQ(*entry.means[3], 0.303 * (FE::Real{1.0} / 1.3));
    }
    // Without a census every marker's census is Absent.
    samples.census_frame.reset();
    for (const auto& entry : interfaces::finalizeSnapshotSamples(samples).markers) {
        EXPECT_EQ(entry.census, SignCensus::Absent);
    }
}

TEST(CentroidSecantKinematics, ProjectsTheCentroidDisplacementOnTheMeanDirectionIn2DAnd3D)
{
    // Values of the function this replaces (the contact-centroid kinematics
    // of the accepted functional records), pinned before its deletion.
    const std::vector<interfaces::CentroidSample> previous_2d{
        {.marker = 5, .measure = 0.5, .mean_position = {{0.25, 0.0, 0.0}},
         .mean_direction = {{0.8, 0.1, 0.0}}, .mean_field_speed = 0.3}};
    const std::vector<interfaces::CentroidSample> current_2d{
        {.marker = 5, .measure = 0.75, .mean_position = {{0.3125, 0.01, 0.0}},
         .mean_direction = {{0.9, -0.05, 0.0}}, .mean_field_speed = 0.35}};
    const interfaces::CentroidSecantEndpoint endpoint_2d{
        .accepted_step = 3, .accepted_time = 0.1, .stage_time = 0.095,
        .stage_state_revision = 11, .snapshot_revision_key = 13, .samples = previous_2d};
    const auto planar = interfaces::deriveCentroidSecantKinematics(endpoint_2d, 4, 0.145, current_2d);
    ASSERT_EQ(planar.size(), 1u);
    EXPECT_EQ(planar.front(),
              (interfaces::CentroidSecantKinematics{
                  .boundary_marker = 5, .previous_accepted_step = 3, .previous_accepted_time = 0.1,
                  .previous_stage_time = 0.095, .previous_stage_state_revision = 11,
                  .previous_snapshot_revision_key = 13, .stage_time_interval = 0.04999999999999999,
                  .previous_mean_position = {{0.25, 0.0, 0.0}},
                  .projection_direction = {{0.9994074065222307, 0.0344214437307393, 0.0}},
                  .projected_centroid_speed = 1.2561435468989366, .mean_field_speed = 0.35,
                  .field_minus_geometric_speed = -0.9061435468989366}));

    const std::vector<interfaces::CentroidSample> previous_3d{
        {.marker = 7, .measure = 2.0, .mean_position = {{0.1, 0.2, 0.3}},
         .mean_direction = {{0.0, 0.6, 0.8}}, .mean_field_speed = -0.2},
        {.marker = 8, .measure = 1.0, .mean_position = {}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = 0.1},
        {.marker = 9, .measure = 1.0, .mean_position = {}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = 0.1}};
    // Marker 9 has no current speed, marker 8 no current measure and marker
    // 10 no earlier sample: only marker 7 has kinematics.
    const std::vector<interfaces::CentroidSample> current_3d{
        {.marker = 9, .measure = 1.0, .mean_position = {}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = std::nullopt},
        {.marker = 8, .measure = 0.0, .mean_position = {}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = 0.2},
        {.marker = 7, .measure = 1.5, .mean_position = {{0.1, 0.18, 0.27}},
         .mean_direction = {{0.1, 0.5, 0.9}}, .mean_field_speed = -0.25},
        {.marker = 10, .measure = 1.0, .mean_position = {}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = 0.3}};
    const interfaces::CentroidSecantEndpoint endpoint_3d{
        .accepted_step = 6, .accepted_time = 1.5, .stage_time = 1.25,
        .stage_state_revision = 21, .snapshot_revision_key = 23, .samples = previous_3d};
    const auto spatial = interfaces::deriveCentroidSecantKinematics(endpoint_3d, 9, 1.3, current_3d);
    ASSERT_EQ(spatial.size(), 1u);
    EXPECT_EQ(spatial.front(),
              (interfaces::CentroidSecantKinematics{
                  .boundary_marker = 7, .previous_accepted_step = 6, .previous_accepted_time = 1.5,
                  .previous_stage_time = 1.25, .previous_stage_state_revision = 21,
                  .previous_snapshot_revision_key = 23, .stage_time_interval = 0.050000000000000044,
                  .previous_mean_position = {{0.1, 0.2, 0.3}},
                  .projection_direction = {{0.04850602702420418, 0.5435802821290523,
                                            0.8379544392285461}},
                  .projected_centroid_speed = -0.7202047763887476, .mean_field_speed = -0.25,
                  .field_minus_geometric_speed = 0.4702047763887476}));
}

TEST(CentroidSecantKinematics, ReturnsNothingForAnInvalidEndpointAndSkipsInvalidSamples)
{
    const std::vector<interfaces::CentroidSample> previous{
        {.marker = 5, .measure = 0.5, .mean_position = {{0.25, 0.0, 0.0}},
         .mean_direction = {{0.8, 0.1, 0.0}}, .mean_field_speed = 0.3}};
    const std::vector<interfaces::CentroidSample> current{
        {.marker = 5, .measure = 0.75, .mean_position = {{0.3125, 0.01, 0.0}},
         .mean_direction = {{0.9, -0.05, 0.0}}, .mean_field_speed = 0.35}};
    const interfaces::CentroidSecantEndpoint valid{
        .accepted_step = 3, .accepted_time = 0.1, .stage_time = 0.095,
        .stage_state_revision = 11, .snapshot_revision_key = 13, .samples = previous};
    ASSERT_EQ(interfaces::deriveCentroidSecantKinematics(valid, 4, 0.145, current).size(), 1u);
    const FE::Real nan = std::numeric_limits<FE::Real>::quiet_NaN();
    const FE::Real inf = std::numeric_limits<FE::Real>::infinity();
    // The endpoint conditions: a later step, finite times, a positive
    // interval, a stage revision and a snapshot key.
    EXPECT_TRUE(interfaces::deriveCentroidSecantKinematics(valid, 3, 0.145, current).empty());
    EXPECT_TRUE(interfaces::deriveCentroidSecantKinematics(valid, 4, 0.095, current).empty());
    EXPECT_TRUE(interfaces::deriveCentroidSecantKinematics(valid, 4, 0.09, current).empty());
    EXPECT_TRUE(interfaces::deriveCentroidSecantKinematics(valid, 4, nan, current).empty());
    EXPECT_TRUE(interfaces::deriveCentroidSecantKinematics(valid, 4, inf, current).empty());
    for (int variant = 0; variant < 4; ++variant) {
        auto endpoint = valid;
        if (variant == 0) endpoint.accepted_time = nan;
        if (variant == 1) endpoint.stage_time = -inf;
        if (variant == 2) endpoint.stage_state_revision = 0u;
        if (variant == 3) endpoint.snapshot_revision_key = 0u;
        EXPECT_TRUE(interfaces::deriveCentroidSecantKinematics(endpoint, 4, 0.145, current).empty())
            << "endpoint variant " << variant;
    }
    // The sample conditions, each on the current and on the earlier sample.
    const auto skipped = [&](const auto& change_current, const auto& change_previous) {
        auto changed_current = current;
        auto changed_previous = previous;
        change_current(changed_current.front());
        change_previous(changed_previous.front());
        auto endpoint = valid;
        endpoint.samples = changed_previous;
        return interfaces::deriveCentroidSecantKinematics(endpoint, 4, 0.145, changed_current).empty();
    };
    const auto keep = [](interfaces::CentroidSample&) {};
    const std::vector<std::function<void(interfaces::CentroidSample&)>> changes{
        [](auto& sample) { sample.marker = 6; },
        [](auto& sample) { sample.measure = 0.0; },
        [&](auto& sample) { sample.measure = nan; },
        [](auto& sample) { sample.mean_field_speed.reset(); },
        [&](auto& sample) { sample.mean_position[1] = inf; },
        [&](auto& sample) { sample.mean_direction[2] = nan; },
        [](auto& sample) { sample.mean_direction = {{1.0e-15, 0.0, 0.0}}; },
        [](auto& sample) { sample.mean_direction = {{-0.8, -0.1, 0.0}}; }};
    for (std::size_t k = 0u; k < changes.size(); ++k) {
        EXPECT_TRUE(skipped(changes[k], keep)) << "current change " << k;
        EXPECT_TRUE(skipped(keep, changes[k])) << "earlier change " << k;
    }
    // A non-finite current speed gives non-finite speeds and is skipped.
    EXPECT_TRUE(skipped([&](auto& sample) { sample.mean_field_speed = inf; }, keep));
    // Opposite unit directions whose sum is not above 64 eps: skipped by
    // the alignment test before the projection test.
    EXPECT_TRUE(skipped([](auto& sample) { sample.mean_direction = {{-0.8, -0.1, 0.0}}; }, keep));
}

// A secant derived from two samples is consistent with the current sample;
// each of the five checks fails on its own, first failing check reported, in
// 2D and 3D.
TEST(CentroidSecantKinematics, TheConsistencyCheckReportsTheFirstFailingIdentity)
{
    const std::vector<interfaces::CentroidSample> previous{
        {.marker = 5, .measure = 0.5, .mean_position = {{0.25, 0.0, 0.0}},
         .mean_direction = {{0.8, 0.1, 0.0}}, .mean_field_speed = 0.3},
        {.marker = 7, .measure = 2.0, .mean_position = {{0.1, 0.2, 0.3}},
         .mean_direction = {{0.0, 0.6, 0.8}}, .mean_field_speed = -0.2}};
    const std::vector<interfaces::CentroidSample> current{
        {.marker = 5, .measure = 0.75, .mean_position = {{0.3125, 0.01, 0.0}},
         .mean_direction = {{0.9, -0.05, 0.0}}, .mean_field_speed = 0.35},
        {.marker = 7, .measure = 1.5, .mean_position = {{0.1, 0.18, 0.27}},
         .mean_direction = {{0.1, 0.5, 0.9}}, .mean_field_speed = -0.25}};
    const interfaces::CentroidSecantEndpoint endpoint{
        .accepted_step = 3, .accepted_time = 0.1, .stage_time = 0.095,
        .stage_state_revision = 11, .snapshot_revision_key = 13, .samples = previous};
    constexpr FE::Real stage_time = 0.145;
    const auto secants = interfaces::deriveCentroidSecantKinematics(endpoint, 4, stage_time, current);
    ASSERT_EQ(secants.size(), 2u);
    const FE::Real eps = std::numeric_limits<FE::Real>::epsilon();
    for (std::size_t s = 0u; s < secants.size(); ++s) {
        SCOPED_TRACE(::testing::Message() << "marker " << secants[s].boundary_marker);
        const auto& sample = current[s];
        EXPECT_FALSE(interfaces::centroidSecantKinematicsFailure(secants[s], sample, stage_time, 512.0).has_value());
        const auto failure = [&](const interfaces::CentroidSecantKinematics& secant,
                                 const interfaces::CentroidSample& at, FE::Real time) {
            return interfaces::centroidSecantKinematicsFailure(secant, at, time, 512.0);
        };
        auto secant = secants[s];
        secant.projection_direction[0] += 1.0e-6;
        EXPECT_EQ(failure(secant, sample, stage_time), std::optional<std::size_t>(0u));
        EXPECT_EQ(failure(secants[s], sample, stage_time + 1.0e-6), std::optional<std::size_t>(1u));
        secant = secants[s];
        secant.projected_centroid_speed += 1.0e-9;
        EXPECT_EQ(failure(secant, sample, stage_time), std::optional<std::size_t>(2u));
        auto moved = sample;
        moved.mean_position[1] += 1.0e-9;
        EXPECT_EQ(failure(secants[s], moved, stage_time), std::optional<std::size_t>(2u));
        moved = sample;
        moved.mean_field_speed = *sample.mean_field_speed + 1.0e-9;
        EXPECT_EQ(failure(secants[s], moved, stage_time), std::optional<std::size_t>(3u));
        moved.mean_field_speed.reset();
        EXPECT_EQ(failure(secants[s], moved, stage_time), std::optional<std::size_t>(3u));
        secant = secants[s];
        secant.field_minus_geometric_speed += 1.0e-9;
        EXPECT_EQ(failure(secant, sample, stage_time), std::optional<std::size_t>(4u));
        // A tolerance factor that is too tight for the rounding of the recomputed values.
        secant = secants[s];
        secant.projected_centroid_speed *= 1.0 + 300.0 * eps;
        EXPECT_FALSE(failure(secant, sample, stage_time).has_value());
        EXPECT_EQ(interfaces::centroidSecantKinematicsFailure(secant, sample, stage_time, 64.0),
                  std::optional<std::size_t>(2u));
    }
}

// The classification finalizeSnapshotSamples makes, on its own.
TEST(SnapshotSampling, TheSignCensusOfCountsUnderAMeasure)
{
    using Census = interfaces::SignCensus;
    EXPECT_EQ(interfaces::signCensusOf(0.0, 1u, 1u), Census::Absent);
    EXPECT_EQ(interfaces::signCensusOf(-1.0, 1u, 0u), Census::Absent);
    EXPECT_EQ(interfaces::signCensusOf(std::numeric_limits<FE::Real>::quiet_NaN(), 1u, 0u), Census::Absent);
    EXPECT_EQ(interfaces::signCensusOf(1.0e-300, 0u, 0u), Census::Zero);
    EXPECT_EQ(interfaces::signCensusOf(1.0, 3u, 0u), Census::Positive);
    EXPECT_EQ(interfaces::signCensusOf(1.0, 0u, 3u), Census::Negative);
    EXPECT_EQ(interfaces::signCensusOf(1.0, 2u, 5u), Census::Mixed);
}
